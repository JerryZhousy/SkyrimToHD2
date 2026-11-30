"""Headless Blender 5.3 worker powered by HD2SDK-CommunityEdition.

Runs inside Blender (`blender.exe --background --python blender_worker.py -- <job.json>`):
1. Loads the existing HD2 mod's `.patch_0` via `hd2sdk_ce` and extracts all LOD0 body meshes
   and the exact HD2 Armature + vertex groups in character world space.
2. Computes a region-partitioned, detail-preserving smooth surface deformation field from the
   posed Skyrim reference body (`Sky_Ref_Body`) onto the extracted HD2 base body (`HD2_Body`),
   followed by `BVHTree` signed-normal anti-clipping clearance.
3. Optionally trims occluded bare-foot faces inside closed Skyrim boots on foot-bearing base Units.
4. Transfers exact HD2 skin weights from `HD2_Body` onto each fitted Skyrim outfit mesh via
   Blender's `DATA_TRANSFER` modifier (`POLYINTERP_NEAREST`, 4-bone normalized limit).
5. Serializes all fitted outfit Units and foot-trimmed body Units back into Stingray `.patch_0`
   format via `hd2sdk_ce` (`AutoLods=True`), preserving target `CustomizationInfo` and updating
   `MeshInfo` culling bounds.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
import sys
import time

import bpy
import mathutils
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import numpy as np

# Region constants shared with hd2_base_mod.py
REG_TORSO = 0
REG_L_ARM = 1
REG_R_ARM = 2
REG_L_LEG = 3
REG_R_LEG = 4

L_ARM_BONES = {
    "l_shoulderarmour", "l_shoulder", "l_shoulder_twist",
    "l_elbow", "l_hand_twist", "l_hand", "attach_hand_l", "hellpad_socket",
    "l_thumb_finger1", "l_thumb_finger2", "l_thumb_finger3",
    "l_index_finger1", "l_index_finger2", "l_index_finger3",
    "l_middle_finger1", "l_middle_finger2", "l_middle_finger3",
    "l_ring_finger1", "l_ring_finger2", "l_ring_finger3",
    "l_pinky_finger1", "l_pinky_finger2", "l_pinky_finger3",
}
R_ARM_BONES = {
    "r_shoulderarmour", "r_shoulder", "r_shoulder_twist",
    "r_elbow", "r_hand_twist", "r_hand", "attach_hand_r",
    "r_thumb_finger1", "r_thumb_finger2", "r_thumb_finger3",
    "r_index_finger1", "r_index_finger2", "r_index_finger3",
    "r_middle_finger1", "r_middle_finger2", "r_middle_finger3",
    "r_ring_finger1", "r_ring_finger2", "r_ring_finger3",
    "r_pinky_finger1", "r_pinky_finger2", "r_pinky_finger3",
}
L_LEG_BONES = {"l_thigh", "l_knee", "l_foot", "l_ball", "l_toe"}
R_LEG_BONES = {"r_thigh", "r_knee", "r_foot", "r_ball", "r_toe"}


class _EmptySearchArchive:
    @staticmethod
    def HasEntry(*_args) -> bool:
        return False


def _classify_hd2_obj_vertex_regions(obj: bpy.types.Object, world_verts: np.ndarray) -> np.ndarray:
    """Classify each vertex of an extracted HD2 body mesh into anatomical region 0..4."""
    n = len(obj.data.vertices)
    reg_scores = np.zeros((n, 5), dtype=np.float32)
    g_to_reg: dict[int, int] = {}
    for g in obj.vertex_groups:
        nm = g.name.lower()
        if nm in L_ARM_BONES or nm.startswith("l_arm") or nm.startswith("l_hand") or nm.startswith("l_elbow") or nm.startswith("l_shoulder"):
            g_to_reg[g.index] = REG_L_ARM
        elif nm in R_ARM_BONES or nm.startswith("r_arm") or nm.startswith("r_hand") or nm.startswith("r_elbow") or nm.startswith("r_shoulder"):
            g_to_reg[g.index] = REG_R_ARM
        elif nm in L_LEG_BONES or nm.startswith("l_leg") or nm.startswith("l_thigh") or nm.startswith("l_knee") or nm.startswith("l_foot"):
            g_to_reg[g.index] = REG_L_LEG
        elif nm in R_LEG_BONES or nm.startswith("r_leg") or nm.startswith("r_thigh") or nm.startswith("r_knee") or nm.startswith("r_foot"):
            g_to_reg[g.index] = REG_R_LEG
        else:
            g_to_reg[g.index] = REG_TORSO

    for vi, v in enumerate(obj.data.vertices):
        for grp in v.groups:
            r = g_to_reg.get(grp.group, REG_TORSO)
            reg_scores[vi, r] += grp.weight

    totals = reg_scores.sum(axis=1)
    regs = np.argmax(reg_scores, axis=1).astype(np.int32)
    # Spatial fallback if any vertex had no weights
    unweighted = totals < 1e-4
    if np.any(unweighted):
        pts = world_verts[unweighted]
        fb = np.zeros(len(pts), dtype=np.int32)
        fb[(pts[:, 2] > 1.05) & (pts[:, 0] < -0.18)] = REG_L_ARM
        fb[(pts[:, 2] > 1.05) & (pts[:, 0] > 0.18)] = REG_R_ARM
        fb[(pts[:, 2] < 0.90) & (pts[:, 0] <= 0.0)] = REG_L_LEG
        fb[(pts[:, 2] < 0.90) & (pts[:, 0] > 0.0)] = REG_R_LEG
        regs[unweighted] = fb
    return regs


def _compute_smooth_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute smooth area-weighted vertex normals, welding duplicate UV-seam vertices by position."""
    if len(verts) == 0 or len(faces) == 0:
        return np.zeros_like(verts)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)

    # Weld normals across UV seams (quantize to 0.1 mm)
    q = np.round(verts * 10000.0).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    welded = np.zeros((int(inv.max()) + 1, 3), dtype=np.float64)
    np.add.at(welded, inv, vn)
    vn = welded[inv]
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(lens > 1e-12, vn / np.maximum(lens, 1e-12), np.array([[0.0, 1.0, 0.0]]))
    return vn.astype(np.float32)


def _laplacian_smooth_welded(verts: np.ndarray, faces: np.ndarray, field: np.ndarray, iterations: int = 16, alpha: float = 0.55) -> np.ndarray:
    """Smooth a 3D vector field across welded mesh connectivity so UV seams never split."""
    if len(verts) == 0 or len(faces) == 0 or iterations <= 0:
        return field.copy()
    q = np.round(verts * 10000.0).astype(np.int64)
    _, first_idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    n_u = len(first_idx)

    # Average initial field onto unique welded vertices
    u_field = np.zeros((n_u, 3), dtype=np.float64)
    u_cnt = np.zeros((n_u, 1), dtype=np.float64)
    np.add.at(u_field, inv, field.astype(np.float64))
    np.add.at(u_cnt, inv, 1.0)
    u_field /= np.maximum(u_cnt, 1.0)

    f_u = inv[faces]
    e01 = f_u[:, [0, 1]]
    e12 = f_u[:, [1, 2]]
    e20 = f_u[:, [2, 0]]
    edges = np.vstack([e01, e12, e20, e01[:, ::-1], e12[:, ::-1], e20[:, ::-1]])
    keep = edges[:, 0] != edges[:, 1]
    edges = edges[keep]
    src = edges[:, 0]
    dst = edges[:, 1]
    deg = np.zeros((n_u, 1), dtype=np.float64)
    np.add.at(deg, src, 1.0)
    has_nb = (deg[:, 0] > 0)

    cur = u_field
    for _ in range(iterations):
        nb_sum = np.zeros_like(cur)
        np.add.at(nb_sum, src, cur[dst])
        avg = cur.copy()
        avg[has_nb] = nb_sum[has_nb] / deg[has_nb]
        cur = (1.0 - alpha) * cur + alpha * avg

    return cur[inv].astype(np.float32)


def _build_region_bvhs(
    hd2_verts: np.ndarray,
    hd2_faces: np.ndarray,
    hd2_normals: np.ndarray,
    hd2_regs: np.ndarray,
) -> dict[int, tuple[BVHTree, np.ndarray, np.ndarray, np.ndarray]]:
    """Build per-region (plus global=-1) BVHTrees for the extracted HD2 base body."""
    out: dict[int, tuple[BVHTree, np.ndarray, np.ndarray, np.ndarray]] = {}
    for r in (-1, REG_TORSO, REG_L_ARM, REG_R_ARM, REG_L_LEG, REG_R_LEG):
        if r == -1:
            sub_f = hd2_faces
        else:
            # Include boundary triangles touching region r so seams have no gaps
            mask = (hd2_regs[hd2_faces[:, 0]] == r) | (hd2_regs[hd2_faces[:, 1]] == r) | (hd2_regs[hd2_faces[:, 2]] == r)
            sub_f = hd2_faces[mask]
        if len(sub_f) == 0:
            continue
        used_v, remapped_f = np.unique(sub_f, return_inverse=True)
        remapped_f = remapped_f.reshape((-1, 3))
        v_list = hd2_verts[used_v].tolist()
        f_list = remapped_f.tolist()
        bvh = BVHTree.FromPolygons(v_list, f_list, all_triangles=True)
        out[r] = (bvh, hd2_verts[used_v], remapped_f, hd2_normals[used_v])
    return out


def _barycentric_normal(
    pt: mathutils.Vector,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    n0: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
) -> np.ndarray:
    p = np.array([pt.x, pt.y, pt.z], dtype=np.float64)
    e0 = v1.astype(np.float64) - v0.astype(np.float64)
    e1 = v2.astype(np.float64) - v0.astype(np.float64)
    vp = p - v0.astype(np.float64)
    d00 = float(np.dot(e0, e0))
    d01 = float(np.dot(e0, e1))
    d11 = float(np.dot(e1, e1))
    d20 = float(np.dot(vp, e0))
    d21 = float(np.dot(vp, e1))
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-14:
        n = n0 + n1 + n2
    else:
        v = np.clip((d11 * d20 - d01 * d21) / denom, 0.0, 1.0)
        w = np.clip((d00 * d21 - d01 * d20) / denom, 0.0, 1.0)
        u = max(0.0, 1.0 - v - w)
        s = u + v + w
        u, v, w = u / s, v / s, w / s
        n = u * n0 + v * n1 + w * n2
    ln = float(np.linalg.norm(n))
    return (n / ln).astype(np.float32) if ln > 1e-9 else np.array([0.0, 1.0, 0.0], dtype=np.float32)


def _compute_sky_to_hd2_cage_delta(
    sky_verts: np.ndarray,
    sky_faces: np.ndarray,
    sky_regs: np.ndarray,
    region_bvhs: dict[int, tuple[BVHTree, np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, BVHTree, np.ndarray]:
    """Compute smooth cross-body displacement field `delta` on `Sky_Ref_Body` -> `HD2_Body`."""
    sky_normals = _compute_smooth_vertex_normals(sky_verts, sky_faces)
    sky_bvh = BVHTree.FromPolygons(sky_verts.tolist(), sky_faces.tolist(), all_triangles=True)
    n_v = len(sky_verts)
    delta = np.zeros((n_v, 3), dtype=np.float32)

    for i in range(n_v):
        r = int(sky_regs[i])
        p = sky_verts[i]
        # Skip extreme fingertips/toes/neck top where open boundaries exist
        if abs(float(p[0])) > 0.63 or float(p[2]) < 0.07 or float(p[2]) > 1.56:
            continue
        pack = region_bvhs.get(r) or region_bvhs.get(-1)
        if pack is None:
            continue
        bvh, bv, bf, bn = pack
        nv = sky_normals[i]
        p_vec = mathutils.Vector((float(p[0]), float(p[1]), float(p[2])))
        n_vec = mathutils.Vector((float(nv[0]), float(nv[1]), float(nv[2])))

        best_loc = None
        best_dist = 1e9
        # Bi-directional normal raycast up to 11.0 cm so full VRC anime bust/underbust/hip curves match!
        for sign in (1.0, -1.0):
            hit_loc, _hit_n, hit_idx, _hit_d = bvh.ray_cast(p_vec - sign * n_vec * 0.008, sign * n_vec, 0.115)
            if hit_loc is not None and hit_idx is not None:
                tri = bf[hit_idx]
                hn = _barycentric_normal(hit_loc, bv[tri[0]], bv[tri[1]], bv[tri[2]], bn[tri[0]], bn[tri[1]], bn[tri[2]])
                if float(np.dot(hn, nv)) > 0.30:
                    d = float((hit_loc - p_vec).length)
                    if d < best_dist:
                        best_dist = d
                        best_loc = hit_loc

        if best_loc is None:
            near_loc, _near_n, near_idx, _near_d = bvh.find_nearest(p_vec, 0.085)
            if near_loc is not None and near_idx is not None:
                tri = bf[near_idx]
                hn = _barycentric_normal(near_loc, bv[tri[0]], bv[tri[1]], bv[tri[2]], bn[tri[0]], bn[tri[1]], bn[tri[2]])
                if float(np.dot(hn, nv)) > 0.38:
                    best_loc = near_loc

        if best_loc is not None:
            dv = np.array([best_loc.x - p[0], best_loc.y - p[1], best_loc.z - p[2]], dtype=np.float32)
            dn = float(np.dot(dv, nv)) * nv
            dt = dv - dn
            dv_clean = dn + 0.60 * dt
            mag = float(np.linalg.norm(dv_clean))
            if mag > 0.105:
                dv_clean *= (0.105 / mag)
            delta[i] = dv_clean

    # Gentle smoothing preserves full breast/underbust/hip volume while keeping cage seamless
    delta_smooth = _laplacian_smooth_welded(sky_verts, sky_faces, delta, iterations=7, alpha=0.38)
    return delta_smooth, sky_bvh, sky_normals


def _fit_outfit_mesh_to_hd2_body(
    verts: np.ndarray,
    faces: np.ndarray,
    regs: np.ndarray,
    sky_verts: np.ndarray,
    sky_faces: np.ndarray,
    sky_normals: np.ndarray,
    sky_bvh: BVHTree,
    sky_kds: dict[int, tuple[KDTree, np.ndarray, np.ndarray]],
    region_bvhs: dict[int, tuple[BVHTree, np.ndarray, np.ndarray, np.ndarray]],
    hd2_verts: np.ndarray,
    hd2_normals: np.ndarray,
    fit_strength: float,
    clearance_m: float,
    is_boot: bool,
    boot_trim_z: float,
    head_w: np.ndarray | None = None,
    phys_tag: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Deform a posed Skyrim outfit mesh onto the HD2 base body while preserving multi-layer garment
    spacing, loose jacket/sleeve drape volume, and rigid head-accessory geometry."""
    out_v = verts.copy().astype(np.float32)
    n_v = len(out_v)

    # Measure original layer height & outward body normal above Sky_Ref_Body so Jacket > Belt > Dress > Bodysuit
    # order never collapses AND loose outer jackets/puffy sleeves retain their full Skyrim drape clearance!
    orig_layer_h = np.zeros(n_v, dtype=np.float32)
    sky_surf_n = np.zeros((n_v, 3), dtype=np.float32)
    for i in range(n_v):
        p = out_v[i]
        p_vec = mathutils.Vector((float(p[0]), float(p[1]), float(p[2])))
        s_loc, _sn, s_idx, _sd = sky_bvh.find_nearest(p_vec, 0.140)
        if s_loc is not None and s_idx is not None:
            st = sky_faces[s_idx]
            sn = _barycentric_normal(s_loc, sky_verts[st[0]], sky_verts[st[1]], sky_verts[st[2]], sky_normals[st[0]], sky_normals[st[1]], sky_normals[st[2]])
            sky_surf_n[i] = sn
            h = float(np.dot(np.array([p[0] - s_loc.x, p[1] - s_loc.y, p[2] - s_loc.z], dtype=np.float32), sn))
            if h > 0.0:
                orig_layer_h[i] = min(h, 0.100)

    # Pass 1: Smooth layer-coherent cage delta transfer from Sky_Ref_Body
    if fit_strength > 1e-4:
        disp = np.zeros_like(out_v)
        for i in range(n_v):
            if head_w is not None and float(head_w[i]) >= 0.85:
                # Rigid head accessories (face masks, cat ears, goggles) follow head — never pull by body cage!
                continue
            ptag = int(phys_tag[i]) if phys_tag is not None else 0
            if ptag in (3, 4):
                # Free-hanging front jacket straps/tapes & tail keep their natural Skyrim drape silhouette!
                continue
            p = out_v[i]
            if is_boot and float(p[2]) < boot_trim_z:
                continue
            r = int(regs[i])
            # Near armpit/shoulder transition (0.14 < |X| < 0.30, Z > 1.24), query unified body KDTree
            # so adjacent Spine2/Clavicle/UpperArm vertices never jump between torso & arm fields!
            in_armpit_band = (0.13 < abs(float(p[0])) < 0.32) and (1.22 < float(p[2]) < 1.54)
            kd_pack = sky_kds.get(-1) if in_armpit_band else (sky_kds.get(r) or sky_kds.get(-1))
            if kd_pack is None:
                continue
            kd, _sv, sdelta = kd_pack
            hits = kd.find_n(mathutils.Vector((float(p[0]), float(p[1]), float(p[2]))), 10)
            if not hits:
                continue
            d_min = hits[0][2]
            if d_min > 0.14:
                continue
            w_sum = 0.0
            acc = np.zeros(3, dtype=np.float64)
            sigma = max(0.022, d_min * 0.75)
            for _co, idx, dist in hits:
                w = math.exp(-0.5 * (dist / sigma) ** 2)
                acc += w * sdelta[idx]
                w_sum += w
            if w_sum > 1e-9:
                # Keep full 1.0 transfer within 7.5 cm of skin so outer layers move identically with inner layers!
                atten = 1.0 if d_min <= 0.075 else math.exp(-0.5 * ((d_min - 0.075) / 0.065) ** 2)
                if is_boot:
                    t_boot = min(1.0, max(0.0, (float(p[2]) - boot_trim_z) / 0.05))
                    atten *= t_boot
                raw_d = (acc / w_sum) * (fit_strength * atten)
                # Preserve loose jacket/puffy-sleeve volume: keep outward expansion, attenuate inward shrinkage!
                sn = sky_surf_n[i]
                if float(np.dot(sn, sn)) > 0.5:
                    n_comp = float(np.dot(raw_d, sn))
                    if n_comp < 0.0:
                        if ptag in (1, 2):
                            inward_keep = 0.0
                        elif d_min > 0.018:
                            t_lo = min(1.0, max(0.0, (d_min - 0.018) / 0.024))
                            inward_keep = 1.0 - (t_lo * t_lo * (3.0 - 2.0 * t_lo))
                        else:
                            inward_keep = 1.0
                        if inward_keep < 1.0:
                            raw_d = raw_d - (1.0 - inward_keep) * n_comp * sn
                disp[i] = raw_d

        disp = _laplacian_smooth_welded(out_v, faces, disp, iterations=4, alpha=0.40)
        if head_w is not None:
            disp[head_w >= 0.85] = 0.0
        if phys_tag is not None:
            disp[(phys_tag == 3) | (phys_tag == 4)] = 0.0
        out_v += disp

    # Pass 2A: Forward signed-normal BVHTree anti-clipping clearance (with normal-alignment guard!)
    pushed_count = 0
    global_pack = region_bvhs.get(-1)
    if global_pack is not None:
        bvh_g, bv_g, bf_g, bn_g = global_pack
        for _pass_idx in range(2):
            out_n = _compute_smooth_vertex_normals(out_v, faces)
            push = np.zeros_like(out_v)
            pass_pushed = 0
            scale_c = 1.0 if _pass_idx == 0 else 0.94
            for i in range(n_v):
                if head_w is not None and float(head_w[i]) >= 0.85:
                    continue
                if phys_tag is not None and int(phys_tag[i]) == 4:
                    continue
                p = out_v[i]
                if is_boot and float(p[2]) < boot_trim_z + 0.008:
                    continue
                req_clear_i = max(clearance_m, min(float(orig_layer_h[i]), 0.055) + clearance_m * 0.75) * scale_c
                p_vec = mathutils.Vector((float(p[0]), float(p[1]), float(p[2])))
                near_loc, _near_n, near_idx, near_d = bvh_g.find_nearest(p_vec, 0.055)
                if near_loc is None or near_idx is None:
                    continue
                tri = bf_g[near_idx]
                hn = _barycentric_normal(near_loc, bv_g[tri[0]], bv_g[tri[1]], bv_g[tri[2]], bn_g[tri[0]], bn_g[tri[1]], bn_g[tri[2]])
                # Normal-alignment guard prevents under-sleeve or inner-thigh faces from snapping across gaps!
                if float(np.dot(out_n[i], hn)) < 0.22:
                    continue
                diff = np.array([p[0] - near_loc.x, p[1] - near_loc.y, p[2] - near_loc.z], dtype=np.float32)
                # Ensure near_loc is roughly normal-collinear with p (not a sideways ribcage jump)
                tang_sq = max(0.0, float(np.dot(diff, diff)) - float(np.dot(diff, hn)) ** 2)
                if tang_sq > 0.018 ** 2:
                    continue
                signed_d = float(np.dot(diff, hn))
                if -0.050 < signed_d < req_clear_i:
                    needed = (req_clear_i - signed_d) + (0.0006 if _pass_idx == 0 else 0.0002)
                    push[i] = hn * needed
                    pass_pushed += 1
            if pass_pushed > 0:
                if _pass_idx == 0:
                    pushed_count = pass_pushed
                    push = _laplacian_smooth_welded(out_v, faces, push, iterations=3, alpha=0.38)
                if head_w is not None:
                    push[head_w >= 0.85] = 0.0
                if phys_tag is not None:
                    push[phys_tag == 4] = 0.0
                out_v += push

    # Pass 2B: Reverse check (`HD2_Body` vertices raycast outward against outfit triangles to eliminate chord-sag poke-through!)
    if len(faces) > 0:
        out_bvh = BVHTree.FromPolygons(out_v.tolist(), faces.tolist(), all_triangles=True)
        out_fn_v0 = out_v[faces[:, 0]]
        out_fn_v1 = out_v[faces[:, 1]]
        out_fn_v2 = out_v[faces[:, 2]]
        out_fn_raw = np.cross(out_fn_v1 - out_fn_v0, out_fn_v2 - out_fn_v0)
        out_fn_len = np.linalg.norm(out_fn_raw, axis=1, keepdims=True)
        out_fn = np.where(out_fn_len > 1e-12, out_fn_raw / np.maximum(out_fn_len, 1e-12), 0.0)

        vert_need = np.zeros(n_v, dtype=np.float32)
        vert_dir = np.zeros_like(out_v)
        max_probe = 0.025 + clearance_m
        for bi in range(len(hd2_verts)):
            bp = hd2_verts[bi]
            if is_boot and float(bp[2]) < boot_trim_z + 0.008:
                continue
            bn_v = hd2_normals[bi]
            b_vec = mathutils.Vector((float(bp[0]), float(bp[1]), float(bp[2])))
            n_vec = mathutils.Vector((float(bn_v[0]), float(bn_v[1]), float(bn_v[2])))
            # Ray starts 2.5cm inside skin and shoots outward to `bp + clearance_m * bn_v`
            hit_loc, _hn, hit_fidx, hit_dist = out_bvh.ray_cast(b_vec - n_vec * 0.025, n_vec, max_probe)
            if hit_loc is not None and hit_fidx is not None:
                if float(np.dot(out_fn[hit_fidx], bn_v)) > 0.25:
                    # Signed height of outfit face relative to skin vertex `bp`
                    s_face = float(hit_dist) - 0.025
                    tri_v = faces[hit_fidx]
                    if head_w is not None and float(head_w[tri_v].max()) >= 0.85:
                        continue
                    if phys_tag is not None and int(phys_tag[tri_v].max()) == 4:
                        continue
                    min_req = max(clearance_m, min(float(orig_layer_h[tri_v].min()), 0.055) + clearance_m * 0.70)
                    if s_face < min_req:
                        deficit = (min_req - s_face) + 0.0008
                        for tv in tri_v:
                            if deficit > vert_need[tv]:
                                vert_need[tv] = deficit
                                vert_dir[tv] = bn_v
        rev_mask = vert_need > 0.0
        if np.any(rev_mask):
            rev_push = vert_dir * vert_need[:, None]
            rev_push = _laplacian_smooth_welded(out_v, faces, rev_push, iterations=2, alpha=0.35)
            # Keep at least the raw deficit on directly hit vertices
            raw_push = vert_dir * vert_need[:, None]
            use_raw = np.linalg.norm(rev_push, axis=1) < vert_need
            rev_push[use_raw] = raw_push[use_raw]
            if head_w is not None:
                rev_push[head_w >= 0.85] = 0.0
            if phys_tag is not None:
                rev_push[phys_tag == 4] = 0.0
            out_v += rev_push
            pushed_count += int(np.count_nonzero(rev_mask))

    return out_v, pushed_count


def _rot_x(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _swing_rot_clamped(u_from: np.ndarray, u_to: np.ndarray, max_deg: float = 8.0) -> np.ndarray:
    a = u_from.astype(np.float64)
    b = u_to.astype(np.float64)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return np.eye(3, dtype=np.float64)
    a /= na
    b /= nb
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    ang = math.acos(dot)
    if ang < 1e-6:
        return np.eye(3, dtype=np.float64)
    axis = np.cross(a, b)
    nax = float(np.linalg.norm(axis))
    if nax < 1e-8:
        return np.eye(3, dtype=np.float64)
    axis /= nax
    ang = min(ang, math.radians(max_deg))
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def _smoothstep01(x: np.ndarray) -> np.ndarray:
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _align_boot_coaxially_to_hd2_legs(
    boot_verts: np.ndarray,
    ref_foot_verts: np.ndarray | None,
    hd2_verts: np.ndarray,
    hd2_regs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Coaxially center & align Left/Right boots (+ embedded `feetShape` reference) onto HD2 legs."""
    bv_out = boot_verts.copy().astype(np.float32)
    rf_out = ref_foot_verts.copy().astype(np.float32) if (ref_foot_verts is not None and len(ref_foot_verts) > 0) else None

    for is_left, reg_id in ((True, REG_L_LEG), (False, REG_R_LEG)):
        b_mask = (bv_out[:, 0] < 0.0) if is_left else (bv_out[:, 0] >= 0.0)
        leg_pts = hd2_verts[hd2_regs == reg_id]
        if not np.any(b_mask) or len(leg_pts) < 30:
            continue
        b_pts = bv_out[b_mask].astype(np.float64)
        z_floor = float(leg_pts[:, 2].min())
        z_top = float(b_pts[:, 2].max())

        # First put sole on z_floor
        b_pts[:, 2] += (z_floor - float(b_pts[:, 2].min()))

        if z_top - z_floor > 0.26:
            z_lo0, z_lo1 = 0.20, 0.26
            z_hi1 = min(0.45, z_top - 0.025)
            z_hi0 = max(0.30, z_hi1 - 0.06)
            b_lo = b_pts[(b_pts[:, 2] >= z_lo0) & (b_pts[:, 2] <= z_lo1)]
            b_hi = b_pts[(b_pts[:, 2] >= z_hi0) & (b_pts[:, 2] <= z_hi1)]
            l_lo = leg_pts[(leg_pts[:, 2] >= z_lo0) & (leg_pts[:, 2] <= z_lo1)]
            l_hi = leg_pts[(leg_pts[:, 2] >= z_hi0) & (leg_pts[:, 2] <= z_hi1)]
            if len(b_lo) >= 8 and len(b_hi) >= 8 and len(l_lo) >= 8 and len(l_hi) >= 8:
                cb_lo, cb_hi = b_lo.mean(axis=0), b_hi.mean(axis=0)
                cl_lo, cl_hi = l_lo.mean(axis=0).astype(np.float64), l_hi.mean(axis=0).astype(np.float64)
                R_tilt = _swing_rot_clamped(cb_hi - cb_lo, cl_hi - cl_lo, max_deg=7.5)
                piv = 0.5 * (cb_lo + cb_hi)
                b_pts = (b_pts - piv) @ R_tilt.T + piv
                # Match mid-calf XY center cleanly, then re-lock sole Z to z_floor
                cb_mid = 0.5 * (
                    b_pts[(b_pts[:, 2] >= z_lo0) & (b_pts[:, 2] <= z_lo1)].mean(axis=0)
                    + b_pts[(b_pts[:, 2] >= z_hi0) & (b_pts[:, 2] <= z_hi1)].mean(axis=0)
                )
                cl_mid = 0.5 * (cl_lo + cl_hi)
                xy_shift = np.array([cl_mid[0] - cb_mid[0], cl_mid[1] - cb_mid[1], 0.0], dtype=np.float64)
                b_pts += xy_shift
                z_re = z_floor - float(b_pts[:, 2].min())
                b_pts[:, 2] += z_re
                bv_out[b_mask] = b_pts.astype(np.float32)

                if rf_out is not None:
                    rf_mask = (rf_out[:, 0] < 0.0) if is_left else (rf_out[:, 0] >= 0.0)
                    if np.any(rf_mask):
                        rf_pts = rf_out[rf_mask].astype(np.float64)
                        rf_pts[:, 2] += (z_floor - float(boot_verts[b_mask, 2].min()))
                        rf_pts = (rf_pts - piv) @ R_tilt.T + piv + xy_shift
                        rf_pts[:, 2] += z_re
                        rf_out[rf_mask] = rf_pts.astype(np.float32)
                continue

        # Fallback for low heels/pumps: align ankle ring XY
        z_ank = min(0.16, z_top - 0.02)
        b_ak = b_pts[(b_pts[:, 2] >= z_ank - 0.03) & (b_pts[:, 2] <= z_ank + 0.03)]
        l_ak = leg_pts[(leg_pts[:, 2] >= z_ank - 0.03) & (leg_pts[:, 2] <= z_ank + 0.03)]
        if len(b_ak) >= 5 and len(l_ak) >= 5:
            dx = float(l_ak[:, 0].mean() - b_ak[:, 0].mean())
            dy = float(l_ak[:, 1].mean() - b_ak[:, 1].mean())
            b_pts[:, 0] += dx
            b_pts[:, 1] += dy
            bv_out[b_mask] = b_pts.astype(np.float32)
            if rf_out is not None:
                rf_mask = (rf_out[:, 0] < 0.0) if is_left else (rf_out[:, 0] >= 0.0)
                if np.any(rf_mask):
                    rf_out[rf_mask, 0] += dx
                    rf_out[rf_mask, 1] += dy

    return bv_out, rf_out


def _pose_hd2_bare_feet_into_boots(
    obj: bpy.types.Object,
    boot_verts: np.ndarray,
    boot_faces: np.ndarray,
    ref_foot_verts: np.ndarray | None,
    ref_foot_faces: np.ndarray | None,
) -> int:
    """Pose & conform an HD2 base mod's bare feet (`l_foot/l_ball/l_toe`, `r_foot/r_ball/r_toe`)
    into high-heel arched boots WITHOUT deleting any foot triangles — keeping peep-toes, open heels,
    and open cross-laces naturally populated with the character's seamless native skin & toenails!
    """
    mw = obj.matrix_world
    mw_inv = mw.inverted()
    rot_inv = mw.to_3x3().inverted().normalized()
    mesh = obj.data
    n_v = len(mesh.vertices)
    if n_v == 0:
        return 0

    pts = np.array([list(mw @ v.co) for v in mesh.vertices], dtype=np.float64)
    tris = np.array([list(p.vertices) for p in mesh.polygons if len(p.vertices) == 3], dtype=np.int32)

    def _vg_weights(names: set[str]) -> np.ndarray:
        g_idxs = {g.index for g in obj.vertex_groups if g.name.lower() in names}
        out = np.zeros(n_v, dtype=np.float64)
        if not g_idxs:
            return out
        for vi, v in enumerate(mesh.vertices):
            for grp in v.groups:
                if grp.group in g_idxs:
                    out[vi] += grp.weight
        return out

    deformed_count = 0

    for is_left, s_pref in ((True, "l"), (False, "r")):
        side_v_mask = (pts[:, 0] < 0.0) if is_left else (pts[:, 0] >= 0.0)
        if int(np.count_nonzero(side_v_mask & (pts[:, 2] < 0.25))) < 30:
            continue

        w_foot = _vg_weights({f"{s_pref}_foot"})
        w_ball = _vg_weights({f"{s_pref}_ball", f"{s_pref}_toe"})
        w_all_foot = np.clip(w_foot + w_ball, 0.0, 1.0)
        foot_mask = side_v_mask & (w_all_foot > 0.20)
        if int(np.count_nonzero(foot_mask)) < 20:
            continue

        # Side boot & reference arched foot (`feetShape`) subsets
        b_side_v_mask = (boot_verts[:, 0] < 0.0) if is_left else (boot_verts[:, 0] >= 0.0)
        b_f_mask = b_side_v_mask[boot_faces[:, 0]] & b_side_v_mask[boot_faces[:, 1]] & b_side_v_mask[boot_faces[:, 2]]
        if not np.any(b_f_mask):
            continue
        b_sub_f = boot_faces[b_f_mask]
        b_used_v, b_remap_f = np.unique(b_sub_f, return_inverse=True)
        b_remap_f = b_remap_f.reshape((-1, 3))
        b_sv = boot_verts[b_used_v].astype(np.float64)
        boot_bvh = BVHTree.FromPolygons(b_sv.tolist(), b_remap_f.tolist(), all_triangles=True)
        bv0, bv1, bv2 = b_sv[b_remap_f[:, 0]], b_sv[b_remap_f[:, 1]], b_sv[b_remap_f[:, 2]]
        bfn_raw = np.cross(bv1 - bv0, bv2 - bv0)
        bfn_len = np.linalg.norm(bfn_raw, axis=1, keepdims=True)
        boot_fn = np.where(bfn_len > 1e-12, bfn_raw / np.maximum(bfn_len, 1e-12), 0.0)
        boot_sole_z = float(b_sv[:, 2].min())
        boot_top_z = float(b_sv[:, 2].max())

        ref_bvh: BVHTree | None = None
        ref_sv: np.ndarray | None = None
        ref_rf: np.ndarray | None = None
        ref_sn: np.ndarray | None = None
        if ref_foot_verts is not None and ref_foot_faces is not None and len(ref_foot_verts) > 20:
            rf_side_m = (ref_foot_verts[:, 0] < 0.0) if is_left else (ref_foot_verts[:, 0] >= 0.0)
            rf_f_m = rf_side_m[ref_foot_faces[:, 0]] & rf_side_m[ref_foot_faces[:, 1]] & rf_side_m[ref_foot_faces[:, 2]]
            if np.any(rf_f_m):
                rf_sub = ref_foot_faces[rf_f_m]
                rf_uv, rf_rem = np.unique(rf_sub, return_inverse=True)
                ref_rf = rf_rem.reshape((-1, 3))
                ref_sv = ref_foot_verts[rf_uv].astype(np.float64)
                ref_sn = _compute_smooth_vertex_normals(ref_sv.astype(np.float32), ref_rf).astype(np.float64)
                ref_bvh = BVHTree.FromPolygons(ref_sv.tolist(), ref_rf.tolist(), all_triangles=True)

        # 1. Measure current bare-foot landmarks & target arched-foot landmarks
        f_pts = pts[foot_mask]
        y_h_cur = float(np.percentile(f_pts[:, 1], 6))
        y_t_cur = float(np.percentile(f_pts[:, 1], 97))
        rear_cur = f_pts[f_pts[:, 1] <= y_h_cur + 0.024]
        front_cur = f_pts[f_pts[:, 1] >= y_t_cur - 0.024]
        H_cur = rear_cur.mean(axis=0)
        T_cur = front_cur.mean(axis=0)
        ball_seam = pts[side_v_mask & (w_foot > 0.12) & (w_ball > 0.12)]
        B_cur = ball_seam.mean(axis=0) if len(ball_seam) >= 5 else (0.38 * H_cur + 0.62 * T_cur)
        ank_slice = pts[side_v_mask & (pts[:, 2] >= 0.095) & (pts[:, 2] <= 0.145)]
        A_cur = ank_slice.mean(axis=0) if len(ank_slice) >= 5 else np.array([H_cur[0], H_cur[1] + 0.035, 0.115])

        last_pts = ref_sv if (ref_sv is not None and len(ref_sv) > 20) else b_sv[b_sv[:, 2] < 0.21]
        y_h_tgt = float(np.percentile(last_pts[:, 1], 6))
        y_t_tgt = float(np.percentile(last_pts[:, 1], 97))
        rear_tgt = last_pts[last_pts[:, 1] <= y_h_tgt + 0.024]
        front_tgt = last_pts[last_pts[:, 1] >= y_t_tgt - 0.024]

        z_h_bot_cur = float(np.percentile(rear_cur[:, 2], 15))
        z_t_bot_cur = float(np.percentile(front_cur[:, 2], 15))
        z_h_bot_tgt = float(np.percentile(rear_tgt[:, 2], 15))
        z_t_bot_tgt = float(np.percentile(front_tgt[:, 2], 15))

        heel_drop_cur = z_h_bot_cur - z_t_bot_cur
        heel_drop_tgt = z_h_bot_tgt - z_t_bot_tgt
        extra_rise = max(0.0, heel_drop_tgt - heel_drop_cur)
        arch_span = max(float(B_cur[1] - H_cur[1]), 0.115)
        sin_th = float(np.clip(extra_rise / arch_span, 0.0, 0.76))
        # Negative rotation around +X pitches front (+Y) DOWN and rear heel (-Y) UP!
        theta_plantar = -math.asin(sin_th)
        R_plantar = _rot_x(theta_plantar)
        R_dorsi = _rot_x(-0.90 * theta_plantar)

        # 2. Apply dual-hinge tiptoe pose (ankle plantarflexion + ball toe-leveling) on foot vertices
        idx_side = np.nonzero(side_v_mask)[0]
        p_side = pts[idx_side].copy()
        wf_s = w_all_foot[idx_side]
        wb_s = np.clip(w_ball[idx_side], 0.0, 1.0)

        # Pitched foot positions (for 100% foot-weighted vertices) before global translation
        p_arch = (p_side - A_cur) @ R_plantar.T + A_cur
        B_arch = (B_cur - A_cur) @ R_plantar.T + A_cur
        # Smooth toe-hinge weight around ball joint so toes level horizontally on peep-toe bed
        y_rel_ball = (p_side[:, 1] - B_cur[1]) / 0.035 + 0.35
        w_toe_hinge = np.clip(wb_s * _smoothstep01(y_rel_ball), 0.0, 1.0)
        p_toes_leveled = (p_arch - B_arch) @ R_dorsi.T + B_arch
        p_foot_posed = (1.0 - w_toe_hinge[:, None]) * p_arch + w_toe_hinge[:, None] * p_toes_leveled

        # Compute exact 3D placement `delta_foot` so front toes sit neatly at peep-toe bed!
        f_local_mask = wf_s > 0.25
        posed_f_only = p_foot_posed[f_local_mask]
        y_t_posed = float(np.percentile(posed_f_only[:, 1], 97))
        front_posed = posed_f_only[posed_f_only[:, 1] >= y_t_posed - 0.024]
        z_t_bot_posed = float(np.percentile(front_posed[:, 2], 15))
        x_t_mid_posed = float(front_posed[:, 0].mean())
        x_t_mid_tgt = float(front_tgt[:, 0].mean())

        # Keep toes 2 mm inside front lip of peep-toe sole and 2 mm above footbed
        delta_foot = np.array([
            x_t_mid_tgt - x_t_mid_posed,
            (y_t_tgt - 0.002) - y_t_posed,
            max(z_t_bot_tgt + 0.002, boot_sole_z + 0.008) - z_t_bot_posed,
        ], dtype=np.float64)
        p_foot_posed += delta_foot

        # Smoothly blend from posed foot (`wf_s == 1`) into lower calf (`Z` tapering to 0 at `Z = 0.40 m`)
        calf_fade = 1.0 - _smoothstep01((p_side[:, 2] - 0.12) / 0.28)
        p_calf_lifted = p_side + calf_fade[:, None] * delta_foot
        p_blended = wf_s[:, None] * p_foot_posed + (1.0 - wf_s[:, None]) * p_calf_lifted
        pts[idx_side] = p_blended

        # 3. Gentle shoe-last conform on heel/arch (preserving individual 5 toes!) + solid-boot leather tuck
        cur_nrms = _compute_smooth_vertex_normals(pts.astype(np.float32), tris).astype(np.float64)
        if ref_bvh is not None and ref_sv is not None and ref_rf is not None and ref_sn is not None:
            last_disp = np.zeros_like(pts)
            for vi in idx_side:
                if pts[vi, 2] > 0.20 or w_ball[vi] > 0.35:
                    # Do NOT squish individual toes/toenails onto merged `feetShape` toe block!
                    continue
                pv = mathutils.Vector((float(pts[vi, 0]), float(pts[vi, 1]), float(pts[vi, 2])))
                n_loc, _nn, n_idx, n_dist = ref_bvh.find_nearest(pv, 0.025)
                if n_loc is not None and n_idx is not None:
                    rt = ref_rf[n_idx]
                    rn = _barycentric_normal(n_loc, ref_sv[rt[0]], ref_sv[rt[1]], ref_sv[rt[2]], ref_sn[rt[0]], ref_sn[rt[1]], ref_sn[rt[2]]).astype(np.float64)
                    if float(np.dot(rn, cur_nrms[vi])) > 0.35:
                        dv = np.array([n_loc.x - pts[vi, 0], n_loc.y - pts[vi, 1], n_loc.z - pts[vi, 2]], dtype=np.float64)
                        last_disp[vi] = 0.45 * float(np.dot(dv, rn)) * rn
            last_disp = _laplacian_smooth_welded(pts.astype(np.float32), tris, last_disp.astype(np.float32), iterations=4, alpha=0.45).astype(np.float64)
            pts[idx_side] += last_disp[idx_side]
            cur_nrms = _compute_smooth_vertex_normals(pts.astype(np.float32), tris).astype(np.float64)

        # Solid-leather containment: tuck ONLY vertices covered by actual boot polygons, leaving
        # open peep-toe, open slingback heel, and open cross-lace cutouts 100% visible!
        tuck = np.zeros_like(pts)
        for vi in idx_side:
            p = pts[vi]
            if p[2] > boot_top_z + 0.005:
                continue
            nv = cur_nrms[vi]
            p_vec = mathutils.Vector((float(p[0]), float(p[1]), float(p[2])))
            n_vec = mathutils.Vector((float(nv[0]), float(nv[1]), float(nv[2])))
            # Probe from 1.6cm outside skin inward along -nv; if a solid outward-facing boot triangle is hit,
            # ensure skin sits >= 1.6mm inside that boot triangle!
            hit_loc, _hn, hit_fidx, hit_dist = boot_bvh.ray_cast(p_vec + n_vec * 0.016, -n_vec, 0.0176)
            if hit_loc is not None and hit_fidx is not None:
                bf_n = boot_fn[hit_fidx]
                if float(np.dot(bf_n, nv)) > 0.28:
                    # Signed depth inside boot along nv: positive = outside boot!
                    s_out = 0.016 - float(hit_dist)
                    if s_out > -0.0016:
                        tuck[vi] = -nv * (s_out + 0.0017)

            # Floor guard so bottom of foot never pokes below thin platform sole
            min_allowed_z = boot_sole_z + 0.0045
            if p[2] + tuck[vi, 2] < min_allowed_z:
                tuck[vi, 2] = min_allowed_z - p[2]

        tuck_sm = _laplacian_smooth_welded(pts.astype(np.float32), tris, tuck.astype(np.float32), iterations=2, alpha=0.30).astype(np.float64)
        # Keep raw inward tuck wherever smoothing reduced needed inward containment
        need_more = np.linalg.norm(tuck_sm, axis=1) < np.linalg.norm(tuck, axis=1)
        tuck_sm[need_more] = tuck[need_more]
        pts[idx_side] += tuck_sm[idx_side]
        deformed_count += int(np.count_nonzero(foot_mask))

    # Write deformed vertices & updated smooth normals back to Blender MESH in local object space
    final_nrms_w = _compute_smooth_vertex_normals(pts.astype(np.float32), tris)
    for vi, p in enumerate(pts):
        mesh.vertices[vi].co = mw_inv @ mathutils.Vector((float(p[0]), float(p[1]), float(p[2])))
    mesh.update()
    loc_nrms = [
        tuple((rot_inv @ mathutils.Vector((float(n[0]), float(n[1]), float(n[2])))).normalized())
        for n in final_nrms_w
    ]
    mesh.shade_smooth()
    mesh.normals_split_custom_set_from_vertices(loc_nrms)
    return deformed_count


def _update_unit_culling_bounds(toc_bytes: bytes, world_or_local_verts: np.ndarray, margin: float = 0.40) -> bytes:
    """Union MeshInfo 7-float culling bounds (`min xyz, max xyz, radius`) so custom outfits never cull."""
    if len(toc_bytes) < 0x70 or len(world_or_local_verts) == 0:
        return toc_bytes
    buf = bytearray(toc_bytes)
    mi_off = struct.unpack_from("<I", buf, 0x64)[0]
    if mi_off == 0 or mi_off + 4 > len(buf):
        return toc_bytes
    count = struct.unpack_from("<I", buf, mi_off)[0]
    mn = world_or_local_verts.min(axis=0) - margin
    mx = world_or_local_verts.max(axis=0) + margin
    for i in range(count):
        rel = struct.unpack_from("<I", buf, mi_off + 4 + i * 4)[0]
        moff = mi_off + rel
        lod = struct.unpack_from("<i", buf, moff + 56)[0]
        if lod < 0 or moff + 36 > len(buf):
            continue
        cur = list(struct.unpack_from("<7f", buf, moff + 8))
        n_mn = [min(cur[0], float(mn[0])), min(cur[1], float(mn[1])), min(cur[2], float(mn[2]))]
        n_mx = [max(cur[3], float(mx[0])), max(cur[4], float(mx[1])), max(cur[5], float(mx[2]))]
        ext_r = math.sqrt(max(n_mn[0] ** 2, n_mx[0] ** 2) + max(n_mn[1] ** 2, n_mx[1] ** 2) + max(n_mn[2] ** 2, n_mx[2] ** 2))
        n_rad = max(cur[6], ext_r, 2.5)
        struct.pack_into("<7f", buf, moff + 8, n_mn[0], n_mn[1], n_mn[2], n_mx[0], n_mx[1], n_mx[2], n_rad)
    return bytes(buf)


def _create_donor_body_object(
    name: str,
    src_objs: list[bpy.types.Object],
    region_filter: set[int] | None,
) -> bpy.types.Object:
    """Create a merged world-space Blender MESH carrying exact HD2 vertex_groups for DATA_TRANSFER."""
    all_v = []
    all_f = []
    group_names: list[str] = []
    group_map: dict[str, int] = {}
    vert_weights: list[list[tuple[int, float]]] = []

    v_offset = 0
    for obj in src_objs:
        mw = obj.matrix_world
        mesh = obj.data
        w_pts = np.array([list(mw @ v.co) for v in mesh.vertices], dtype=np.float32)
        regs = _classify_hd2_obj_vertex_regions(obj, w_pts)
        keep_v = np.ones(len(w_pts), dtype=bool) if region_filter is None else np.isin(regs, list(region_filter))
        if not np.any(keep_v):
            continue

        old_to_new = np.full(len(w_pts), -1, dtype=np.int32)
        kept_indices = np.nonzero(keep_v)[0]
        old_to_new[kept_indices] = np.arange(len(kept_indices), dtype=np.int32) + v_offset

        local_g_to_merged: dict[int, int] = {}
        for g in obj.vertex_groups:
            if g.name not in group_map:
                group_map[g.name] = len(group_names)
                group_names.append(g.name)
            local_g_to_merged[g.index] = group_map[g.name]

        for vi in kept_indices:
            all_v.append(w_pts[vi].tolist())
            vw = []
            for grp in mesh.vertices[int(vi)].groups:
                if grp.weight > 1e-4 and grp.group in local_g_to_merged:
                    vw.append((local_g_to_merged[grp.group], float(grp.weight)))
            vert_weights.append(vw)

        for poly in mesh.polygons:
            if len(poly.vertices) == 3:
                a, b, c = poly.vertices[0], poly.vertices[1], poly.vertices[2]
                na, nb, nc = int(old_to_new[a]), int(old_to_new[b]), int(old_to_new[c])
                if na >= 0 and nb >= 0 and nc >= 0:
                    all_f.append([na, nb, nc])

        v_offset += len(kept_indices)

    m_data = bpy.data.meshes.new(name + "_mesh")
    if all_v and all_f:
        m_data.from_pydata(all_v, [], all_f)
        m_data.update()
    donor_obj = bpy.data.objects.new(name, m_data)
    bpy.context.collection.objects.link(donor_obj)

    for gname in group_names:
        donor_obj.vertex_groups.new(name=gname)
    for vi, vw in enumerate(vert_weights):
        for gi, wval in vw:
            donor_obj.vertex_groups[gi].add([vi], wval, 'REPLACE')
    return donor_obj


def main() -> None:
    t0 = time.time()
    argv = sys.argv
    if "--" not in argv:
        raise SystemExit("Usage: blender.exe --background --python blender_worker.py -- <job.json>")
    job_path = Path(argv[argv.index("--") + 1])
    job = json.loads(job_path.read_text(encoding="utf-8"))

    sdk_parent = job["sdk_parent_dir"]
    if sdk_parent not in sys.path:
        sys.path.insert(0, sdk_parent)

    os.environ["HD2SDK_HEADLESS"] = "1"
    os.environ["HD2SDK_SKIP_SLIM"] = "1"

    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)

    import hd2sdk_ce as sdk  # type: ignore

    sdk.register()
    sdk.Global_TocManager.SearchArchives = [_EmptySearchArchive()]

    base_patch_path = str(job["base_body_patch"])
    sdk.Global_TocManager.LoadArchive(base_patch_path, True, True)
    patch = sdk.Global_TocManager.ActivePatch
    settings = bpy.context.scene.Hd2ToolPanelSettings
    settings.ImportMaterials = False
    settings.LegacyWeightNames = False
    settings.AutoLods = True
    settings.SplitUVIslands = False

    unit_dict = patch.TocDict.get(sdk.UnitID, {})

    # 1. Load visual body Units via HD2SDK-CommunityEdition to extract body & Armature!
    extract_uids: list[int] = [int(x, 16) if isinstance(x, str) else int(x) for x in job["extract_body_unit_ids"]]
    all_visual_body_uids: list[int] = [int(x, 16) if isinstance(x, str) else int(x) for x in job["all_visual_body_unit_ids"]]

    loaded_objs_by_uid: dict[int, list[bpy.types.Object]] = {}
    armature_by_uid: dict[int, bpy.types.Object] = {}

    for uid in all_visual_body_uids:
        before = set(bpy.data.objects)
        ent = unit_dict[uid]
        ent.Load(False, True, True)
        created = [o for o in bpy.data.objects if o not in before]
        lod0_meshes = [o for o in created if o.type == "MESH" and o.get("BoneInfoIndex") == 0]
        rigs = [o for o in created if o.type == "ARMATURE"]
        loaded_objs_by_uid[uid] = lod0_meshes
        if rigs:
            armature_by_uid[uid] = rigs[0]

    # Collect world-space HD2 body surface from the non-overlapping canonical body set (`extract_uids`)
    hd2_v_chunks = []
    hd2_f_chunks = []
    hd2_r_chunks = []
    extract_mesh_objs: list[bpy.types.Object] = []
    v_cursor = 0

    for uid in extract_uids:
        for obj in loaded_objs_by_uid.get(uid, []):
            extract_mesh_objs.append(obj)
            mw = obj.matrix_world
            mesh = obj.data
            pts = np.array([list(mw @ v.co) for v in mesh.vertices], dtype=np.float32)
            tris = np.array([list(p.vertices) for p in mesh.polygons if len(p.vertices) == 3], dtype=np.int32)
            if len(pts) == 0 or len(tris) == 0:
                continue
            regs = _classify_hd2_obj_vertex_regions(obj, pts)
            hd2_v_chunks.append(pts)
            hd2_f_chunks.append(tris + v_cursor)
            hd2_r_chunks.append(regs)
            v_cursor += len(pts)

    if not hd2_v_chunks:
        raise RuntimeError("No LOD0 body geometry was extracted from base HD2 mod patch.")

    hd2_verts = np.vstack(hd2_v_chunks)
    hd2_faces = np.vstack(hd2_f_chunks)
    hd2_regs = np.concatenate(hd2_r_chunks)
    hd2_normals = _compute_smooth_vertex_normals(hd2_verts, hd2_faces)

    # Save extracted HD2 body snapshot for diagnostics / preview
    extracted_npz = Path(job["work_dir"]) / "_extracted_hd2_body.npz"
    np.savez_compressed(extracted_npz, verts=hd2_verts, faces=hd2_faces, normals=hd2_normals, regs=hd2_regs)

    # Build donor weight-transfer meshes BEFORE any bare-foot trimming so boots still get full foot/toe weights!
    donor_all = _create_donor_body_object("HD2_Donor_All", extract_mesh_objs, None)
    donor_by_reg: dict[int, bpy.types.Object] = {
        REG_TORSO: _create_donor_body_object("HD2_Donor_Torso", extract_mesh_objs, {REG_TORSO}),
        REG_L_ARM: _create_donor_body_object("HD2_Donor_LArm", extract_mesh_objs, {REG_L_ARM, REG_TORSO}),
        REG_R_ARM: _create_donor_body_object("HD2_Donor_RArm", extract_mesh_objs, {REG_R_ARM, REG_TORSO}),
        REG_L_LEG: _create_donor_body_object("HD2_Donor_LLeg", extract_mesh_objs, {REG_L_LEG, REG_TORSO}),
        REG_R_LEG: _create_donor_body_object("HD2_Donor_RLeg", extract_mesh_objs, {REG_R_LEG, REG_TORSO}),
    }

    # 2. Build region BVHs & Sky_Ref_Body -> HD2_Body smooth cage delta
    region_bvhs = _build_region_bvhs(hd2_verts, hd2_faces, hd2_normals, hd2_regs)

    bundle = np.load(job["input_bundle_npz"], allow_pickle=False)
    sky_verts = bundle["sky_verts"].astype(np.float32)
    sky_faces = bundle["sky_faces"].astype(np.int32)
    sky_regs = bundle["sky_regs"].astype(np.int32)

    sky_delta, sky_bvh, sky_normals = _compute_sky_to_hd2_cage_delta(sky_verts, sky_faces, sky_regs, region_bvhs)
    sky_kds: dict[int, tuple[KDTree, np.ndarray, np.ndarray]] = {}
    for r in (-1, REG_TORSO, REG_L_ARM, REG_R_ARM, REG_L_LEG, REG_R_LEG):
        mask = np.ones(len(sky_verts), dtype=bool) if r == -1 else (sky_regs == r)
        sv = sky_verts[mask]
        sd = sky_delta[mask]
        if len(sv) == 0:
            continue
        kd = KDTree(len(sv))
        for idx_k, pt in enumerate(sv):
            kd.insert((float(pt[0]), float(pt[1]), float(pt[2])), idx_k)
        kd.balance()
        sky_kds[r] = (kd, sv, sd)

    # 3. Prepare output unit staging & optional high-heel foot reference (`feetShape`)
    has_boots = bool(job.get("has_boots", False))
    boot_trim_z = 0.19 if has_boots else 0.0

    raw_ref_foot_v = bundle["boot_foot_verts"].astype(np.float32) if "boot_foot_verts" in bundle else None
    raw_ref_foot_f = bundle["boot_foot_faces"].astype(np.int32) if "boot_foot_faces" in bundle else None
    aligned_ref_foot_v: np.ndarray | None = raw_ref_foot_v
    fitted_boot_v_list: list[np.ndarray] = []
    fitted_boot_f_list: list[np.ndarray] = []
    fitted_boot_v_off = 0

    modified_units: dict[str, dict[str, str]] = {}
    out_unit_dir = Path(job["work_dir"]) / "blender_units"
    out_unit_dir.mkdir(parents=True, exist_ok=True)

    trimmed_leg_faces_total = 0
    trimmed_body_preview: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    # 4. Fit, weight-transfer, and serialize each Skyrim outfit group into spare HD2 Unit slots!
    fit_strength = float(job.get("surface_fit_strength", 1.0))
    clearance_m = float(job.get("clearance_mm", 3.2)) * 0.001
    template_uids = {k: (int(v, 16) if isinstance(v, str) else int(v)) for k, v in job["template_units"].items()}

    fitted_preview_parts: list[tuple[str, np.ndarray, np.ndarray]] = []
    group_reports: list[dict] = []

    for grp_idx, grp in enumerate(job["outfit_groups"]):
        g_name = grp["name"]
        prefix = f"g{grp_idx}_"
        verts = bundle[prefix + "verts"].astype(np.float32)
        faces = bundle[prefix + "faces"].astype(np.int32)
        uvs = bundle[prefix + "uvs"].astype(np.float32)
        regs = bundle[prefix + "regs"].astype(np.int32)
        mat_idx = bundle[prefix + "mat_idx"].astype(np.int32)
        head_w = bundle[prefix + "head_w"].astype(np.float32) if (prefix + "head_w") in bundle else np.zeros(len(verts), dtype=np.float32)
        phys_tag = bundle[prefix + "phys_tag"].astype(np.int32) if (prefix + "phys_tag") in bundle else np.zeros(len(verts), dtype=np.int32)
        mat_ids_u64 = [int(x) for x in grp["mat_ids_u64"]]
        is_boot = bool(grp.get("is_boot", False))
        dom_reg = int(grp.get("dominant_region", -1))

        if is_boot:
            verts, aligned_ref_foot_v = _align_boot_coaxially_to_hd2_legs(
                verts, raw_ref_foot_v, hd2_verts, hd2_regs,
            )

        # Fit outfit geometry onto extracted HD2 base body
        fitted_v, n_pushed = _fit_outfit_mesh_to_hd2_body(
            verts=verts,
            faces=faces,
            regs=regs,
            sky_verts=sky_verts,
            sky_faces=sky_faces,
            sky_normals=sky_normals,
            sky_bvh=sky_bvh,
            sky_kds=sky_kds,
            region_bvhs=region_bvhs,
            hd2_verts=hd2_verts,
            hd2_normals=hd2_normals,
            fit_strength=fit_strength,
            clearance_m=clearance_m,
            is_boot=is_boot,
            boot_trim_z=boot_trim_z,
            head_w=head_w,
            phys_tag=phys_tag,
        )
        if is_boot:
            fitted_boot_v_list.append(fitted_v.copy())
            fitted_boot_f_list.append(faces.copy() + fitted_boot_v_off)
            fitted_boot_v_off += len(fitted_v)
        fitted_n = _compute_smooth_vertex_normals(fitted_v, faces)
        fitted_preview_parts.append((g_name, fitted_v, faces))

        # Ensure Blender materials exist for every 64-bit Stingray MaterialID used by this group
        bl_mats = []
        for mid in mat_ids_u64:
            m_str = str(mid)
            mat_b = bpy.data.materials.get(m_str)
            if mat_b is None:
                mat_b = bpy.data.materials.new(m_str)
                mat_b.name = m_str
            bl_mats.append(mat_b)

        # Serialize into each target spare Unit ID (e.g. Slim + Stocky pair, or Any singleton)
        for target_spec in grp["targets"]:
            target_uid = int(target_spec["unit_id"], 16) if isinstance(target_spec["unit_id"], str) else int(target_spec["unit_id"])
            variant_key = target_spec["template_key"]
            tmpl_uid = template_uids.get(variant_key) or next(iter(template_uids.values()))

            tmpl_ent = unit_dict[tmpl_uid]
            tmpl_objs = loaded_objs_by_uid[tmpl_uid]
            tmpl_obj = tmpl_objs[0]
            tmpl_rig = armature_by_uid.get(tmpl_uid)
            mw_tmpl = tmpl_obj.matrix_world
            mw_inv = mw_tmpl.inverted()
            rot_inv = mw_tmpl.to_3x3().inverted().normalized()

            # Read target spare Unit's original CustomizationInfo so HD2 binds the exact armor slot/bodyType
            orig_spare = unit_dict[target_uid]
            if not orig_spare.IsLoaded:
                orig_spare.Load(True, False, True)
            cust_bytes = bytearray(orig_spare.LoadedData.UnreversedCustomizationData)

            # Convert world-space fitted vertices & normals into template MeshInfo's DEV_Transform local frame
            loc_pts = np.array([list(mw_inv @ mathutils.Vector((float(p[0]), float(p[1]), float(p[2])))) for p in fitted_v], dtype=np.float32)
            loc_nrms = np.array([list((rot_inv @ mathutils.Vector((float(n[0]), float(n[1]), float(n[2])))).normalized()) for n in fitted_n], dtype=np.float32)

            m_name = f"Outfit_{g_name}_{target_uid:x}"
            bl_mesh = bpy.data.meshes.new(m_name + "_data")
            bl_mesh.from_pydata(loc_pts.tolist(), [], faces.tolist())
            bl_mesh.update()

            for mat_b in bl_mats:
                bl_mesh.materials.append(mat_b)
            for pi, poly in enumerate(bl_mesh.polygons):
                poly.material_index = int(mat_idx[pi])
                poly.use_smooth = True

            # Set smooth custom normals
            bl_mesh.shade_smooth()
            bl_mesh.normals_split_custom_set_from_vertices(loc_nrms.tolist())

            # Create 3 UV layers matching HD2 stream layout (`(u, 1 - v_nif)` for HD2SDK-CE export)
            bl_u = uvs[:, 0].astype(np.float32)
            bl_v = (1.0 - uvs[:, 1]).astype(np.float32)
            n_loops = len(bl_mesh.loops)
            loop_vi = np.empty(n_loops, dtype=np.int32)
            bl_mesh.loops.foreach_get("vertex_index", loop_vi)
            uv_flat = np.empty(n_loops * 2, dtype=np.float32)
            uv_flat[0::2] = bl_u[loop_vi]
            uv_flat[1::2] = bl_v[loop_vi]
            for uv_i in range(3):
                uv_layer = bl_mesh.uv_layers.new(name=f"UVMap_{uv_i}")
                uv_layer.data.foreach_set("uv", uv_flat)
            bl_mesh.uv_layers.active = bl_mesh.uv_layers[0]

            # Create white vertex color layer matching HD2 `color#0:rgba_r8g8b8a8`
            col_layer = bl_mesh.vertex_colors.new()
            col_layer.data.foreach_set("color", np.ones(len(col_layer.data) * 4, dtype=np.float32))

            out_obj = bpy.data.objects.new(m_name, bl_mesh)
            bpy.context.collection.objects.link(out_obj)
            out_obj.matrix_world = mw_tmpl.copy()

            # Transfer exact HD2 skin weights via Blender DATA_TRANSFER modifier in world space!
            donor = donor_by_reg.get(dom_reg, donor_all) if dom_reg in donor_by_reg else donor_all
            # Pre-create all donor vertex groups on out_obj
            for dg in donor.vertex_groups:
                out_obj.vertex_groups.new(name=dg.name)

            bpy.ops.object.select_all(action='DESELECT')
            out_obj.select_set(True)
            bpy.context.view_layer.objects.active = out_obj
            dt_mod = out_obj.modifiers.new(name="HD2_WeightTransfer", type='DATA_TRANSFER')
            dt_mod.object = donor
            dt_mod.use_object_transform = True
            dt_mod.use_vert_data = True
            dt_mod.data_types_verts = {'VGROUP_WEIGHTS'}
            dt_mod.vert_mapping = 'POLYINTERP_NEAREST'
            bpy.ops.object.modifier_apply(modifier=dt_mod.name)

            # Preserve exact Skyrim anatomical bone attachment on head-bound accessories (masks/ears/tubes),
            # free-hanging front jacket straps/tapes (chest, NOT thighs!), and tails (hips, NOT thighs/sockets)!
            rigid_head_vis = np.flatnonzero(head_w >= 0.85).tolist()
            blend_head_vis = np.flatnonzero((head_w > 0.05) & (head_w < 0.85)).tolist()
            tape_vis = np.flatnonzero((phys_tag == 3) & (head_w <= 0.05)).tolist()
            tail_vis = np.flatnonzero((phys_tag == 4) & (head_w <= 0.05)).tolist()
            override_all_vis = rigid_head_vis + blend_head_vis + tape_vis + tail_vis
            if override_all_vis:
                for vg in out_obj.vertex_groups:
                    vg.remove(override_all_vis)

                def _ensure_vg(vname: str):
                    g = out_obj.vertex_groups.get(vname)
                    if g is None:
                        g = out_obj.vertex_groups.new(name=vname)
                    return g

                if rigid_head_vis:
                    _ensure_vg("head").add(rigid_head_vis, 1.0, 'REPLACE')
                if blend_head_vis:
                    vg_head = _ensure_vg("head")
                    vg_chest = _ensure_vg("chest")
                    for vi in blend_head_vis:
                        hw_i = float(np.clip(head_w[vi], 0.0, 1.0))
                        vg_head.add([vi], hw_i, 'REPLACE')
                        vg_chest.add([vi], 1.0 - hw_i, 'REPLACE')
                if tape_vis:
                    _ensure_vg("chest").add(tape_vis, 1.0, 'REPLACE')
                if tail_vis:
                    _ensure_vg("hips").add(tail_vis, 1.0, 'REPLACE')

            # Normalize and clamp to 4 bone influences per vertex
            bpy.ops.object.mode_set(mode='WEIGHT_PAINT')
            try:
                bpy.ops.object.vertex_group_clean(group_select_mode='ALL', limit=0.002)
                bpy.ops.object.vertex_group_limit_total(group_select_mode='ALL', limit=4)
                bpy.ops.object.vertex_group_normalize_all(lock_active=False)
            except Exception:
                pass
            bpy.ops.object.mode_set(mode='OBJECT')

            # Attach Armature modifier & HD2SDK-CE properties from template object
            if tmpl_rig is not None:
                arm_mod = out_obj.modifiers.new(name="Armature", type='ARMATURE')
                arm_mod.object = tmpl_rig

            out_obj["MeshInfoIndex"] = int(tmpl_obj["MeshInfoIndex"])
            out_obj["BoneInfoIndex"] = 0
            out_obj["Z_ObjectID"] = str(tmpl_uid)
            out_obj["Z_SwapID"] = str(target_uid)

            # Serialize via HD2SDK-CommunityEdition into target_uid!
            dest_ent = sdk.Global_TocManager.AddEntryToPatchID(tmpl_ent, target_uid)
            dest_ent.Load(True, False, True)
            dest_ent.LoadedData.UnreversedCustomizationData = cust_bytes
            dest_ent.LoadedData.CustomizationInfoOffset = 1 if len(cust_bytes) > 0 else 0

            bpy.ops.object.select_all(action='DESELECT')
            out_obj.select_set(True)
            bpy.context.view_layer.objects.active = out_obj
            model = sdk.GetObjectsMeshData(sdk.Global_TocManager, sdk.Global_BoneNames)
            opts = settings.get_settings_dict()
            opts["AutoLods"] = True
            for m_idx, m_data in model[str(target_uid)].items():
                dest_ent.LoadedData.RawMeshes[m_idx] = m_data
            dest_ent.Save(BlenderOpts=opts)

            # Expand MeshInfo culling bounds so large coats/dresses/boots never frustum-cull
            updated_toc = _update_unit_culling_bounds(bytes(dest_ent.TocData), loc_pts, margin=0.45)

            hex_id = f"0x{target_uid:016x}"
            t_file = out_unit_dir / f"{hex_id}.toc.bin"
            g_file = out_unit_dir / f"{hex_id}.gpu.bin"
            t_file.write_bytes(updated_toc)
            g_file.write_bytes(bytes(dest_ent.GpuData))
            modified_units[hex_id] = {"toc": str(t_file), "gpu": str(g_file), "role": f"outfit:{g_name}"}

            bpy.data.objects.remove(out_obj, do_unlink=True)

        group_reports.append({
            "name": g_name,
            "vertices": int(len(fitted_v)),
            "triangles": int(len(faces)),
            "anti_clip_pushed_vertices": int(n_pushed),
            "targets": [t["unit_id"] for t in grp["targets"]],
        })

    # 5. Pose & conform base mod's native bare feet into high-heel/cutout boots WITHOUT deleting foot triangles!
    fitted_boot_v_all = np.vstack(fitted_boot_v_list) if fitted_boot_v_list else None
    fitted_boot_f_all = np.vstack(fitted_boot_f_list) if fitted_boot_f_list else None
    if has_boots and job.get("trim_feet_for_boots", True) and fitted_boot_v_all is not None and fitted_boot_f_all is not None:
        foot_uids = [int(x, 16) if isinstance(x, str) else int(x) for x in job.get("foot_bearing_unit_ids", [])]
        for f_uid in foot_uids:
            objs = loaded_objs_by_uid.get(f_uid, [])
            if not objs:
                continue
            obj = objs[0]
            mw = obj.matrix_world
            n_def = _pose_hd2_bare_feet_into_boots(
                obj=obj,
                boot_verts=fitted_boot_v_all,
                boot_faces=fitted_boot_f_all,
                ref_foot_verts=aligned_ref_foot_v,
                ref_foot_faces=raw_ref_foot_f,
            )
            if n_def > 0:
                ent = unit_dict[f_uid]
                bpy.ops.object.select_all(action='DESELECT')
                obj.select_set(True)
                bpy.context.view_layer.objects.active = obj
                model = sdk.GetObjectsMeshData(sdk.Global_TocManager, sdk.Global_BoneNames)
                opts = settings.get_settings_dict()
                opts["AutoLods"] = True
                for m_idx, m_data in model[str(f_uid)].items():
                    ent.LoadedData.RawMeshes[m_idx] = m_data
                ent.Save(BlenderOpts=opts)

                loc_after = np.array([list(v.co) for v in obj.data.vertices], dtype=np.float32)
                updated_leg_toc = _update_unit_culling_bounds(bytes(ent.TocData), loc_after, margin=0.35)

                hex_id = f"0x{f_uid:016x}"
                t_file = out_unit_dir / f"{hex_id}.toc.bin"
                g_file = out_unit_dir / f"{hex_id}.gpu.bin"
                t_file.write_bytes(updated_leg_toc)
                g_file.write_bytes(bytes(ent.GpuData))
                modified_units[hex_id] = {"toc": str(t_file), "gpu": str(g_file), "role": "posed_heeled_leg"}

                if f_uid in extract_uids:
                    pts_after = np.array([list(mw @ v.co) for v in obj.data.vertices], dtype=np.float32)
                    tris_after = np.array([list(p.vertices) for p in obj.data.polygons if len(p.vertices) == 3], dtype=np.int32)
                    trimmed_body_preview[f_uid] = (pts_after, tris_after)

    # Save combined world-space preview bundle (post-trim HD2 body + head + fitted Skyrim outfit)
    preview_body_v = []
    preview_body_f = []
    p_cur = 0
    for uid in extract_uids:
        if uid in trimmed_body_preview:
            pv, pf = trimmed_body_preview[uid]
            preview_body_v.append(pv)
            preview_body_f.append(pf + p_cur)
            p_cur += len(pv)
        else:
            for obj in loaded_objs_by_uid.get(uid, []):
                mw = obj.matrix_world
                pv = np.array([list(mw @ v.co) for v in obj.data.vertices], dtype=np.float32)
                pf = np.array([list(p.vertices) for p in obj.data.polygons if len(p.vertices) == 3], dtype=np.int32)
                if len(pv) and len(pf):
                    preview_body_v.append(pv)
                    preview_body_f.append(pf + p_cur)
                    p_cur += len(pv)

    # Also extract Helmet/Head LOD0 mesh for full-character preview!
    for h_uid_raw in job.get("helmet_unit_ids", []):
        h_uid = int(h_uid_raw, 16) if isinstance(h_uid_raw, str) else int(h_uid_raw)
        if h_uid in unit_dict:
            before = set(bpy.data.objects)
            unit_dict[h_uid].Load(False, True, True)
            for obj in [o for o in bpy.data.objects if o not in before and o.type == "MESH" and o.get("BoneInfoIndex") == 0]:
                mw = obj.matrix_world
                pv = np.array([list(mw @ v.co) for v in obj.data.vertices], dtype=np.float32)
                pf = np.array([list(p.vertices) for p in obj.data.polygons if len(p.vertices) == 3], dtype=np.int32)
                if len(pv) and len(pf):
                    preview_body_v.append(pv)
                    preview_body_f.append(pf + p_cur)
                    p_cur += len(pv)

    save_dict: dict[str, np.ndarray] = {}
    if preview_body_v:
        save_dict["body_verts"] = np.vstack(preview_body_v)
        save_dict["body_faces"] = np.vstack(preview_body_f)
    if fitted_preview_parts:
        ov_all = []
        of_all = []
        oc = 0
        for _nm, fv, ff in fitted_preview_parts:
            ov_all.append(fv)
            of_all.append(ff + oc)
            oc += len(fv)
        save_dict["outfit_verts"] = np.vstack(ov_all)
        save_dict["outfit_faces"] = np.vstack(of_all)
    preview_npz = Path(job["work_dir"]) / "_blender_fitted_preview.npz"
    np.savez_compressed(preview_npz, **save_dict)

    result = {
        "ok": True,
        "elapsed_sec": round(time.time() - t0, 2),
        "extracted_body_vertices": int(len(hd2_verts)),
        "extracted_body_triangles": int(len(hd2_faces)),
        "trimmed_leg_faces": int(trimmed_leg_faces_total),
        "modified_units": modified_units,
        "outfit_groups": group_reports,
        "preview_npz": str(preview_npz),
    }
    Path(job["output_result_json"]).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("BLENDER_WORKER_OK:", json.dumps({"elapsed": result["elapsed_sec"], "units": len(modified_units)}))


if __name__ == "__main__":
    main()
