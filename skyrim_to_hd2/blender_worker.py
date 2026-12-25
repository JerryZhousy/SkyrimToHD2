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
from typing import Any

try:
    import bpy
    import mathutils
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree
except ImportError:  # Allow offline unit tests of pure-numpy helpers without Blender
    bpy = None  # type: ignore[assignment]
    mathutils = None  # type: ignore[assignment]
    BVHTree = None  # type: ignore[assignment]
    KDTree = None  # type: ignore[assignment]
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


HAND_BONE_KEYS = ("hand", "finger")


def _lift_glove_off_hand(
    verts: np.ndarray,
    faces: np.ndarray,
    body_verts: np.ndarray,
    body_bvh: BVHTree,
    strap_shift_m: float = 0.0,
    hug_min_m: float = 0.0004,
    hug_max_m: float = 0.0035,
    reach_m: float = 0.030,
    x_min: float = 0.58,
    z_lo: float = 1.00,
    z_hi: float = 1.42,
) -> tuple[np.ndarray, int]:
    """Shrink-wrap the glove's hand region onto the HD2 base hand (layer-preserving).

    The glove's cuff, back-of-hand strap and its end loop are all authored around the *Skyrim* hand,
    and `_compute_sky_to_hd2_cage_delta` deliberately skips `|x| > 0.63 m`, so that whole region is
    never fitted: it keeps the Skyrim hand's position while the HD2 hand sits ~1-2 cm elsewhere.
    The strap therefore hangs beside the hand and its loop ends up over the fingertips instead of
    sitting at the knuckles — exactly "手套没贴合 / 环没套进去".

    Fixing it needs a *tangential* move as well, not just a normal lift: every hand-region vertex is
    re-seated on its nearest skin point, keeping its original height above the skin clamped into
    `[hug_min_m, hug_max_m]` so the strap still reads as a raised band and never sinks into the hand.

    Returns `(verts, reseated_count)`.
    """
    out = verts.copy()
    if len(out) == 0:
        return out, 0
    sel = np.flatnonzero((np.abs(out[:, 0]) > x_min) & (out[:, 2] > z_lo) & (out[:, 2] < z_hi))
    if len(sel) == 0:
        return out, 0

    Vec = mathutils.Vector
    n_move = 0
    for i in sel:
        hit = body_bvh.find_nearest(Vec(out[i].tolist()), reach_m)
        if hit is None or hit[0] is None:
            continue
        loc, nrm = hit[0], hit[1]
        n = np.array([nrm.x, nrm.y, nrm.z], dtype=np.float64)
        p = np.array([loc.x, loc.y, loc.z], dtype=np.float64)
        signed = float(np.dot(out[i] - p, n))
        target_h = min(max(signed, hug_min_m), hug_max_m)
        out[i] = p + n * target_h
        n_move += 1
    if n_move == 0:
        return out, 0

    # Light smoothing removes the per-vertex stair-stepping of the nearest-point projection while
    # keeping the strap on the skin (the offset is re-applied afterwards).
    smoothed = _laplacian_smooth_welded(out, faces, out - verts, iterations=2, alpha=0.35).astype(np.float64)
    out = verts + smoothed
    return out, n_move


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


def _barycentric_normal_xyz(
    px: float,
    py: float,
    pz: float,
    v0: list[float] | tuple[float, float, float],
    v1: list[float] | tuple[float, float, float],
    v2: list[float] | tuple[float, float, float],
    n0: list[float] | tuple[float, float, float],
    n1: list[float] | tuple[float, float, float],
    n2: list[float] | tuple[float, float, float],
) -> tuple[float, float, float]:
    """Allocation-free scalar barycentric normal interpolation for hot per-vertex loops."""
    v0x, v0y, v0z = v0[0], v0[1], v0[2]
    e0x, e0y, e0z = v1[0] - v0x, v1[1] - v0y, v1[2] - v0z
    e1x, e1y, e1z = v2[0] - v0x, v2[1] - v0y, v2[2] - v0z
    vpx, vpy, vpz = px - v0x, py - v0y, pz - v0z
    d00 = e0x * e0x + e0y * e0y + e0z * e0z
    d01 = e0x * e1x + e0y * e1y + e0z * e1z
    d11 = e1x * e1x + e1y * e1y + e1z * e1z
    d20 = vpx * e0x + vpy * e0y + vpz * e0z
    d21 = vpx * e1x + vpy * e1y + vpz * e1z
    denom = d00 * d11 - d01 * d01
    if -1e-14 < denom < 1e-14:
        nx = n0[0] + n1[0] + n2[0]
        ny = n0[1] + n1[1] + n2[1]
        nz = n0[2] + n1[2] + n2[2]
    else:
        inv_d = 1.0 / denom
        v = (d11 * d20 - d01 * d21) * inv_d
        if v < 0.0:
            v = 0.0
        elif v > 1.0:
            v = 1.0
        w = (d00 * d21 - d01 * d20) * inv_d
        if w < 0.0:
            w = 0.0
        elif w > 1.0:
            w = 1.0
        u = 1.0 - v - w
        if u < 0.0:
            u = 0.0
        s = u + v + w
        if s > 1e-12:
            inv_s = 1.0 / s
            u *= inv_s
            v *= inv_s
            w *= inv_s
        nx = u * n0[0] + v * n1[0] + w * n2[0]
        ny = u * n0[1] + v * n1[1] + w * n2[1]
        nz = u * n0[2] + v * n1[2] + w * n2[2]
    ln = math.sqrt(nx * nx + ny * ny + nz * nz)
    if ln > 1e-9:
        inv_l = 1.0 / ln
        return (nx * inv_l, ny * inv_l, nz * inv_l)
    return (0.0, 1.0, 0.0)


def _barycentric_normal(
    pt: mathutils.Vector,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    n0: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
) -> np.ndarray:
    nx, ny, nz = _barycentric_normal_xyz(
        pt.x, pt.y, pt.z,
        (float(v0[0]), float(v0[1]), float(v0[2])),
        (float(v1[0]), float(v1[1]), float(v1[2])),
        (float(v2[0]), float(v2[1]), float(v2[2])),
        (float(n0[0]), float(n0[1]), float(n0[2])),
        (float(n1[0]), float(n1[1]), float(n1[2])),
        (float(n2[0]), float(n2[1]), float(n2[2])),
    )
    return np.array([nx, ny, nz], dtype=np.float32)


def _compute_sky_to_hd2_cage_delta(
    sky_verts: np.ndarray,
    sky_faces: np.ndarray,
    sky_regs: np.ndarray,
    region_bvhs: dict[int, tuple[BVHTree, np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, BVHTree, np.ndarray]:
    """Compute smooth cross-body displacement field `delta` on `Sky_Ref_Body` -> `HD2_Body`."""
    sky_normals = _compute_smooth_vertex_normals(sky_verts, sky_faces)
    sv_list = sky_verts.tolist()
    sf_list = sky_faces.tolist()
    sn_list = sky_normals.tolist()
    sr_list = sky_regs.tolist()
    sky_bvh = BVHTree.FromPolygons(sv_list, sf_list, all_triangles=True)
    n_v = len(sv_list)
    delta = np.zeros((n_v, 3), dtype=np.float32)

    bvh_py: dict[int, tuple[BVHTree, list, list, list]] = {
        rk: (bvh, bv.tolist(), bf.tolist(), bn.tolist())
        for rk, (bvh, bv, bf, bn) in region_bvhs.items()
    }
    fallback_pack = bvh_py.get(-1)
    Vec = mathutils.Vector

    for i in range(n_v):
        px, py, pz = sv_list[i]
        # Skip extreme fingertips/toes/neck top where open boundaries exist
        if abs(px) > 0.63 or pz < 0.07 or pz > 1.56:
            continue
        pack = bvh_py.get(sr_list[i]) or fallback_pack
        if pack is None:
            continue
        bvh, bv_l, bf_l, bn_l = pack
        nvx, nvy, nvz = sn_list[i]
        p_vec = Vec((px, py, pz))
        n_vec = Vec((nvx, nvy, nvz))

        best_loc = None
        best_dist = 1e9
        # Bi-directional normal raycast up to 11.0 cm so full VRC anime bust/underbust/hip curves match!
        for sign in (1.0, -1.0):
            s_nv = sign * n_vec
            hit_loc, _hit_n, hit_idx, _hit_d = bvh.ray_cast(p_vec - s_nv * 0.008, s_nv, 0.115)
            if hit_loc is not None and hit_idx is not None:
                t0, t1, t2 = bf_l[hit_idx]
                hnx, hny, hnz = _barycentric_normal_xyz(
                    hit_loc.x, hit_loc.y, hit_loc.z,
                    bv_l[t0], bv_l[t1], bv_l[t2], bn_l[t0], bn_l[t1], bn_l[t2],
                )
                if hnx * nvx + hny * nvy + hnz * nvz > 0.30:
                    d = (hit_loc - p_vec).length
                    if d < best_dist:
                        best_dist = d
                        best_loc = hit_loc

        if best_loc is None:
            near_loc, _near_n, near_idx, _near_d = bvh.find_nearest(p_vec, 0.085)
            if near_loc is not None and near_idx is not None:
                t0, t1, t2 = bf_l[near_idx]
                hnx, hny, hnz = _barycentric_normal_xyz(
                    near_loc.x, near_loc.y, near_loc.z,
                    bv_l[t0], bv_l[t1], bv_l[t2], bn_l[t0], bn_l[t1], bn_l[t2],
                )
                if hnx * nvx + hny * nvy + hnz * nvz > 0.38:
                    best_loc = near_loc

        if best_loc is not None:
            dvx, dvy, dvz = best_loc.x - px, best_loc.y - py, best_loc.z - pz
            dn_s = dvx * nvx + dvy * nvy + dvz * nvz
            dnx, dny, dnz = dn_s * nvx, dn_s * nvy, dn_s * nvz
            cx = dnx + 0.60 * (dvx - dnx)
            cy = dny + 0.60 * (dvy - dny)
            cz = dnz + 0.60 * (dvz - dnz)
            mag = math.sqrt(cx * cx + cy * cy + cz * cz)
            if mag > 0.105:
                sc = 0.105 / mag
                cx *= sc
                cy *= sc
                cz *= sc
            delta[i, 0] = cx
            delta[i, 1] = cy
            delta[i, 2] = cz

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
    is_loose_garment: bool = False,
    hd2_face_chin_z: float | None = None,
    hd2_face_nose_y: float | None = None,
    hd2_face_eye_bot_z: float | None = None,
    is_boot_v: np.ndarray | None = None,
    breast_attach_out_deg: float = 0.0,
    breast_attach_down_deg: float = 0.0,
    breast_attach_protrusion_mm: float = 8.0,
    logs: list[str] | None = None,
) -> tuple[np.ndarray, int, list[dict[str, Any]]]:
    """Deform a posed Skyrim outfit mesh onto the HD2 base body while preserving multi-layer garment
    spacing, loose jacket/sleeve drape volume, and rigid head-accessory geometry.

    Returns `(fitted_verts, anti_clip_pushed_count, rigid_breast_capsules)` where the capsule list
    describes every seated rigid breast attachment in HD2 world space so the IAS stage can bind it
    rigidly to the matching breast spring bone.
    """
    out_v = verts.copy().astype(np.float32)
    n_v = len(out_v)

    # Short ankle boots (`height <= 0.28 m`) are already leveled and coaxially centered onto the HD2
    # ankle by `_align_boot_coaxially_to_hd2_legs`; keeping them rigid through Pass 1/2A/2B avoids
    # shearing sculpted collars/buckles relative to the sole (Step 5A/5B handles inner containment).
    if is_boot:
        bv_mask_all = is_boot_v.astype(bool) if is_boot_v is not None else np.ones(n_v, dtype=bool)
        if np.any(bv_mask_all):
            boot_z_vals = out_v[bv_mask_all, 2]
            boot_height = float(boot_z_vals.max() - boot_z_vals.min())
            is_short_boot = boot_height <= 0.28
        else:
            is_short_boot = False
    else:
        bv_mask_all = np.zeros(n_v, dtype=bool)
        is_short_boot = False
    boot_rigid_mask = bv_mask_all if is_short_boot else np.zeros(n_v, dtype=bool)

    # Measure original signed height & outward body normal relative to Sky_Ref_Body
    orig_layer_h = np.zeros(n_v, dtype=np.float32)
    orig_signed_h = np.zeros(n_v, dtype=np.float32)
    sky_surf_n = np.zeros((n_v, 3), dtype=np.float32)

    Vec = mathutils.Vector
    exp_fn = math.exp
    out_v_list = out_v.tolist()
    sky_v_list = sky_verts.tolist()
    sky_f_list = sky_faces.tolist()
    sky_n_list = sky_normals.tolist()
    surf_n_list: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * n_v

    for i in range(n_v):
        px, py, pz = out_v_list[i]
        s_loc, _sn, s_idx, _sd = sky_bvh.find_nearest(Vec((px, py, pz)), 0.140)
        if s_loc is not None and s_idx is not None:
            t0, t1, t2 = sky_f_list[s_idx]
            snx, sny, snz = _barycentric_normal_xyz(
                s_loc.x, s_loc.y, s_loc.z,
                sky_v_list[t0], sky_v_list[t1], sky_v_list[t2],
                sky_n_list[t0], sky_n_list[t1], sky_n_list[t2],
            )
            surf_n_list[i] = (snx, sny, snz)
            sky_surf_n[i, 0] = snx
            sky_surf_n[i, 1] = sny
            sky_surf_n[i, 2] = snz
            h = (px - s_loc.x) * snx + (py - s_loc.y) * sny + (pz - s_loc.z) * snz
            orig_signed_h[i] = h
            if h > 0.0:
                orig_layer_h[i] = 0.100 if h > 0.100 else h

    is_rigid_attach = (phys_tag == 6) | (phys_tag == 7) | (phys_tag == 8) if phys_tag is not None else np.zeros(n_v, dtype=bool)
    is_embedded_v = (orig_signed_h < -0.006) & is_rigid_attach
    skip_anticlip_v = is_embedded_v | is_rigid_attach | boot_rigid_mask
    if phys_tag is not None:
        skip_anticlip_v = skip_anticlip_v | (phys_tag == 4)

    # Pass 1: Smooth layer-coherent cage delta transfer from Sky_Ref_Body
    if fit_strength > 1e-4:
        disp = np.zeros_like(out_v)
        sky_kds_py: dict[int, tuple[KDTree, list]] = {
            rk: (kd, sdelta.tolist())
            for rk, (kd, _sv, sdelta) in sky_kds.items()
        }
        kd_global_pack = sky_kds_py.get(-1)
        hw_list = head_w.tolist() if head_w is not None else None
        pt_list = phys_tag.tolist() if phys_tag is not None else None
        bv_list = is_boot_v.tolist() if is_boot_v is not None else None
        regs_list = regs.tolist()
        for i in range(n_v):
            if hw_list is not None and hw_list[i] >= 0.85:
                continue
            if pt_list is not None and pt_list[i] in (3, 4, 6, 7, 8):
                continue
            ptag = pt_list[i] if pt_list is not None else 0
            px, py, pz = out_v_list[i]
            v_is_boot = bool(bv_list[i]) if bv_list is not None else is_boot
            if v_is_boot and (is_short_boot or pz < boot_trim_z):
                continue
            # Near armpit/shoulder transition (0.14 < |X| < 0.30, Z > 1.24), query unified body KDTree
            if (0.13 < abs(px) < 0.32) and (1.22 < pz < 1.54):
                kd_pack = kd_global_pack
            else:
                kd_pack = sky_kds_py.get(regs_list[i]) or kd_global_pack
            if kd_pack is None:
                continue
            kd, sd_list = kd_pack
            hits = kd.find_n(Vec((px, py, pz)), 10)
            if not hits:
                continue
            d_min = hits[0][2]
            if d_min > 0.14:
                continue
            w_sum = 0.0
            ax = ay = az = 0.0
            sigma = d_min * 0.75
            if sigma < 0.022:
                sigma = 0.022
            inv_2sig2 = -0.5 / (sigma * sigma)
            for _co, idx, dist in hits:
                w = exp_fn(dist * dist * inv_2sig2)
                sdv = sd_list[idx]
                ax += w * sdv[0]
                ay += w * sdv[1]
                az += w * sdv[2]
                w_sum += w
            if w_sum > 1e-9:
                atten = 1.0 if d_min <= 0.075 else exp_fn(-0.5 * ((d_min - 0.075) / 0.065) ** 2)
                mean_dx, mean_dy, mean_dz = ax / w_sum, ay / w_sum, az / w_sum
                if v_is_boot:
                    t_boot = (pz - boot_trim_z) / 0.05
                    if t_boot < 0.0:
                        t_boot = 0.0
                    elif t_boot > 1.0:
                        t_boot = 1.0
                    atten *= t_boot
                gain = fit_strength * atten
                dx, dy, dz = mean_dx * gain, mean_dy * gain, mean_dz * gain
                snx, sny, snz = surf_n_list[i]
                if snx * snx + sny * sny + snz * snz > 0.5:
                    n_comp = dx * snx + dy * sny + dz * snz
                    if n_comp < 0.0:
                        if is_loose_garment or ptag in (1, 2):
                            inward_keep = 0.0
                        elif d_min > 0.018:
                            t_lo = (d_min - 0.018) / 0.024
                            if t_lo > 1.0:
                                t_lo = 1.0
                            inward_keep = 1.0 - (t_lo * t_lo * (3.0 - 2.0 * t_lo))
                        else:
                            inward_keep = 1.0
                        if inward_keep < 1.0:
                            c_rem = (1.0 - inward_keep) * n_comp
                            dx -= c_rem * snx
                            dy -= c_rem * sny
                            dz -= c_rem * snz
                disp[i, 0] = dx
                disp[i, 1] = dy
                disp[i, 2] = dz

        disp = _laplacian_smooth_welded(out_v, faces, disp, iterations=4, alpha=0.40)
        # Re-enforce zero inward collapse after Laplacian smoothing on loose jackets/coats/sleeves!
        if is_loose_garment:
            sn_norm2 = np.sum(sky_surf_n * sky_surf_n, axis=1)
            n_comp_all = np.sum(disp * sky_surf_n, axis=1)
            shrink_m = (sn_norm2 > 0.5) & (n_comp_all < 0.0)
            if np.any(shrink_m):
                disp[shrink_m] -= n_comp_all[shrink_m, None] * sky_surf_n[shrink_m]
        if head_w is not None:
            disp[head_w >= 0.85] = 0.0
        if np.any(boot_rigid_mask):
            disp[boot_rigid_mask] = 0.0
        if phys_tag is not None:
            disp[(phys_tag == 3) | (phys_tag == 4) | (phys_tag == 6) | (phys_tag == 7) | (phys_tag == 8)] = 0.0
            # Keep free-hanging front jacket straps/tapes (tag 3) clearing any fuller HD2 bust
            if is_loose_garment and np.any(phys_tag == 3):
                s_ch = sky_verts[(np.abs(sky_verts[:, 0]) < 0.18) & (sky_verts[:, 2] >= 1.22) & (sky_verts[:, 2] <= 1.44)]
                h_ch = hd2_verts[(np.abs(hd2_verts[:, 0]) < 0.18) & (hd2_verts[:, 2] >= 1.22) & (hd2_verts[:, 2] <= 1.44)]
                if len(s_ch) > 20 and len(h_ch) > 20:
                    bust_dy = max(0.0, float(np.percentile(h_ch[:, 1], 95) - np.percentile(s_ch[:, 1], 95))) * float(fit_strength)
                    if bust_dy > 0.001:
                        disp[phys_tag == 3, 1] = min(bust_dy, 0.025)

        # Rigid translation for pelvic-embedded (tag 7) mechanical attachments in Pass 1;
        # breast-mounted rigid attachments (tag 6) are seated right AFTER Pass 2B onto the exact
        # HD2 nipple apex + fitted bodysuit outer surface so they never sink behind anti-clipped cloth!
        if phys_tag is not None and np.any(phys_tag == 7):
            kd_global = sky_kds.get(-1)
            g_ids = np.flatnonzero(phys_tag == 7)
            ext_ids = g_ids[orig_signed_h[g_ids] >= -0.002]
            if len(ext_ids) < 4:
                thr = float(np.percentile(orig_signed_h[g_ids], 75))
                ext_ids = g_ids[orig_signed_h[g_ids] >= thr]
            if kd_global is not None and len(ext_ids) > 0:
                kd_g, _sv_g, sd_g = kd_global
                sample_deltas = []
                for vi in ext_ids:
                    p = out_v[vi]
                    hits = kd_g.find_n(mathutils.Vector((float(p[0]), float(p[1]), float(p[2]))), 8)
                    if hits:
                        w_s = 0.0
                        acc_s = np.zeros(3, dtype=np.float64)
                        for _co, idx, dist in hits:
                            w = math.exp(-0.5 * (dist / 0.025) ** 2)
                            acc_s += w * sd_g[idx]
                            w_s += w
                        if w_s > 1e-9:
                            sample_deltas.append((acc_s / w_s) * fit_strength)
                if sample_deltas:
                    disp[g_ids] = np.median(np.array(sample_deltas, dtype=np.float64), axis=0).astype(np.float32)

        out_v += disp

    # Pass 2A: Forward signed-normal BVHTree anti-clipping clearance (with normal-alignment guard!)
    pushed_count = 0
    global_pack = region_bvhs.get(-1)
    if global_pack is not None:
        bvh_g, bv_g, bf_g, bn_g = global_pack
        bv_g_l = bv_g.tolist()
        bf_g_l = bf_g.tolist()
        bn_g_l = bn_g.tolist()
        hw_l = head_w.tolist() if head_w is not None else None
        skip_ac_l = skip_anticlip_v.tolist()
        olh_l = orig_layer_h.tolist()
        bv_l_2a = is_boot_v.tolist() if is_boot_v is not None else None
        max_layer_cap = 0.085 if is_loose_garment else 0.055
        for _pass_idx in range(2):
            out_n = _compute_smooth_vertex_normals(out_v, faces)
            out_v_l = out_v.tolist()
            out_n_l = out_n.tolist()
            push = np.zeros_like(out_v)
            pass_pushed = 0
            scale_c = 1.0 if _pass_idx == 0 else 0.94
            extra_c = 0.0006 if _pass_idx == 0 else 0.0002
            for i in range(n_v):
                if hw_l is not None and hw_l[i] >= 0.85:
                    continue
                if skip_ac_l[i]:
                    continue
                px, py, pz = out_v_l[i]
                v_is_boot_a = bool(bv_l_2a[i]) if bv_l_2a is not None else is_boot
                if v_is_boot_a and pz < boot_trim_z + 0.008:
                    continue
                olh_i = olh_l[i]
                if olh_i > max_layer_cap:
                    olh_i = max_layer_cap
                req_clear_i = (olh_i + clearance_m * 0.75)
                if req_clear_i < clearance_m:
                    req_clear_i = clearance_m
                req_clear_i *= scale_c
                near_loc, _near_n, near_idx, _near_d = bvh_g.find_nearest(Vec((px, py, pz)), 0.055)
                if near_loc is None or near_idx is None:
                    continue
                t0, t1, t2 = bf_g_l[near_idx]
                hnx, hny, hnz = _barycentric_normal_xyz(
                    near_loc.x, near_loc.y, near_loc.z,
                    bv_g_l[t0], bv_g_l[t1], bv_g_l[t2], bn_g_l[t0], bn_g_l[t1], bn_g_l[t2],
                )
                onx, ony, onz = out_n_l[i]
                if onx * hnx + ony * hny + onz * hnz < 0.22:
                    continue
                dx, dy, dz = px - near_loc.x, py - near_loc.y, pz - near_loc.z
                signed_d = dx * hnx + dy * hny + dz * hnz
                tang_sq = (dx * dx + dy * dy + dz * dz) - signed_d * signed_d
                max_tang = 0.032 if pz < 0.45 else 0.018
                if tang_sq > max_tang * max_tang:
                    continue
                if -0.055 < signed_d < req_clear_i:
                    needed = (req_clear_i - signed_d) + extra_c
                    push[i, 0] = hnx * needed
                    push[i, 1] = hny * needed
                    push[i, 2] = hnz * needed
                    pass_pushed += 1
            if pass_pushed > 0:
                if _pass_idx == 0:
                    pushed_count = pass_pushed
                    push = _laplacian_smooth_welded(out_v, faces, push, iterations=3, alpha=0.38)
                if head_w is not None:
                    push[head_w >= 0.85] = 0.0
                push[skip_anticlip_v] = 0.0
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
        out_fn_l = out_fn.tolist()
        hd2_v_l = hd2_verts.tolist()
        hd2_n_l = hd2_normals.tolist()
        faces_l = faces.tolist()
        hw_l = head_w.tolist() if head_w is not None else None
        skip_ac_l = skip_anticlip_v.tolist()
        olh_l = orig_layer_h.tolist()
        bv_l_2b = is_boot_v.tolist() if is_boot_v is not None else None
        max_layer_cap_b = 0.085 if is_loose_garment else 0.055

        vert_need = np.zeros(n_v, dtype=np.float32)
        vert_dir = np.zeros_like(out_v)
        for bi in range(len(hd2_v_l)):
            bx, by, bz = hd2_v_l[bi]
            if is_boot and bv_l_2b is None and bz < boot_trim_z + 0.008:
                continue
            bnx, bny, bnz = hd2_n_l[bi]
            b_vec = Vec((bx, by, bz))
            n_vec = Vec((bnx, bny, bnz))
            inward_p = 0.052 if bz < 0.45 else 0.025
            hit_loc, _hn, hit_fidx, hit_dist = out_bvh.ray_cast(b_vec - n_vec * inward_p, n_vec, inward_p + clearance_m)
            if hit_loc is not None and hit_fidx is not None:
                fnx, fny, fnz = out_fn_l[hit_fidx]
                if fnx * bnx + fny * bny + fnz * bnz > 0.25:
                    s_face = hit_dist - inward_p
                    t0, t1, t2 = faces_l[hit_fidx]
                    if bv_l_2b is not None and bz < boot_trim_z + 0.008 and (bv_l_2b[t0] or bv_l_2b[t1] or bv_l_2b[t2]):
                        continue
                    if hw_l is not None and (hw_l[t0] >= 0.85 or hw_l[t1] >= 0.85 or hw_l[t2] >= 0.85):
                        continue
                    if skip_ac_l[t0] or skip_ac_l[t1] or skip_ac_l[t2]:
                        continue
                    min_olh = min(olh_l[t0], olh_l[t1], olh_l[t2])
                    if min_olh > max_layer_cap_b:
                        min_olh = max_layer_cap_b
                    min_req = min_olh + clearance_m * 0.70
                    if min_req < clearance_m:
                        min_req = clearance_m
                    if s_face < min_req:
                        deficit = (min_req - s_face) + 0.0008
                        for tv in (t0, t1, t2):
                            if deficit > vert_need[tv]:
                                vert_need[tv] = deficit
                                vert_dir[tv, 0] = bnx
                                vert_dir[tv, 1] = bny
                                vert_dir[tv, 2] = bnz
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
            rev_push[skip_anticlip_v] = 0.0
            out_v += rev_push
            pushed_count += int(np.count_nonzero(rev_mask))

    # Pass 3: Rigid breast-mounted mechanical attachment placement (phys_tag == 6).
    # Seat each breast side's front exterior cap directly onto HD2_Body's nipple apex (refined with
    # the fitted bodysuit breast apex when present) rather than adding `h_nip - s_nip`, which would
    # double-shift attachments that lacked BodySlide breast sliders! Preserves 100% rigid 3D shape
    # (`edge_max == 1.000`) while seating the cap snugly on the breast center and keeping rear rings inside.
    # Before seating, each side is rigidly re-oriented so its protrusion axis follows the target breast
    # surface normal at the nipple: Skyrim 3BA/CBBE breasts are narrower and set wider apart than an
    # anime HD2 base body, so a rigid nipple cover authored for them keeps its ~30 deg outward splay and
    # ends up sticking sideways off the much rounder, forward-facing HD2 bust.
    rigid_attach_capsules: list[dict[str, Any]] = []
    if phys_tag is not None and np.any(phys_tag == 6):
        m6 = phys_tag == 6
        non_rigid_suit = (phys_tag == 0) & (~is_embedded_v)
        for sign_x in (-1.0, +1.0):
            side_m = m6 & ((out_v[:, 0] < 0.0) if sign_x < 0.0 else (out_v[:, 0] >= 0.0))
            if not np.any(side_m):
                continue
            h_bm = ((hd2_verts[:, 0] < -0.03) if sign_x < 0.0 else (hd2_verts[:, 0] > 0.03)) & (hd2_verts[:, 2] >= 1.22) & (hd2_verts[:, 2] <= 1.46)
            if not np.any(h_bm):
                continue
            h_nip_idx = int(np.argmax(hd2_verts[h_bm, 1]))
            h_nip = hd2_verts[h_bm][h_nip_idx]
            tgt_nrm = None
            if hd2_normals is not None and len(hd2_normals) == len(hd2_verts):
                h_nrm = hd2_normals[h_bm]
                # At the front-most point of a convex bust the surface normal is exactly the viewing
                # (forward) direction, so the apex vertex normal is the true nipple axis. Only fall back
                # to the 1.2 cm cap average when that single normal looks degenerate.
                apex_n = h_nrm[h_nip_idx]
                ln = float(np.linalg.norm(apex_n))
                if ln > 1e-6 and (apex_n / ln)[1] > 0.70:
                    tgt_nrm = apex_n / ln
                else:
                    near_cap = np.linalg.norm(hd2_verts[h_bm] - h_nip, axis=1) < 0.012
                    avg_n = h_nrm[near_cap].mean(axis=0) if np.any(near_cap) else apex_n
                    ln = float(np.linalg.norm(avg_n))
                    tgt_nrm = (avg_n / ln) if ln > 1e-6 else None
            # Optional resting tilt away from that normal: `out` swings the piece toward its own side
            # (away from the sternum), `down` droops it. Both are applied to the target direction, so a
            # configured (60, 30) yields an axis that is 60 deg outward and 30 deg below the horizon.
            if tgt_nrm is not None and (abs(breast_attach_out_deg) > 1e-3 or abs(breast_attach_down_deg) > 1e-3):
                yaw = math.radians(breast_attach_out_deg) * (1.0 if sign_x < 0.0 else -1.0)
                pit = math.radians(breast_attach_down_deg)
                tgt_nrm = np.array([
                    -math.sin(yaw) * math.cos(pit),
                    math.cos(yaw) * math.cos(pit),
                    -math.sin(pit),
                ], dtype=np.float64)
            tgt_x = float(h_nip[0])
            tgt_z = float(h_nip[2])
            tgt_surf_y = float(h_nip[1])
            cap_protrusion = breast_attach_protrusion_mm * 0.001
            if np.any(non_rigid_suit):
                sv_nr = out_v[non_rigid_suit]
                suit_bm = ((sv_nr[:, 0] < -0.03) if sign_x < 0.0 else (sv_nr[:, 0] > 0.03)) & (sv_nr[:, 2] >= 1.22) & (sv_nr[:, 2] <= 1.46)
                if np.any(suit_bm):
                    suit_apex = sv_nr[suit_bm][int(np.argmax(sv_nr[suit_bm, 1]))]
                    # Only blend with suit apex when it is near the HD2 nipple (i.e., actual bodysuit over breast)
                    if float(np.linalg.norm(suit_apex[[0, 2]] - h_nip[[0, 2]])) < 0.045:
                        tgt_x = 0.5 * (tgt_x + float(suit_apex[0]))
                        tgt_z = 0.5 * (tgt_z + float(suit_apex[2]))
                near_nip = (np.abs(sv_nr[:, 0] - tgt_x) < 0.030) & (np.abs(sv_nr[:, 2] - tgt_z) < 0.030) & (sv_nr[:, 1] > h_nip[1] - 0.010)
                if np.any(near_nip):
                    tgt_surf_y = max(tgt_surf_y, float(np.percentile(sv_nr[near_nip, 1], 95)))
                    cap_protrusion = max(breast_attach_protrusion_mm * 0.001 - 0.0015, 0.002)

            # Rigid re-orientation: swing the piece's own protrusion axis onto the target direction
            # (breast normal, optionally tilted outward/down by config). Pivot on the front cap (the part
            # touching the breast) so the long rear piston swings *inward* inside the ribcage instead of
            # sideways through the chest wall. A single rigid rotation is exact, so it is applied once:
            # iterating on the re-measured axis diverges for large tilts because the front/rear sampling
            # bands start slicing the piece obliquely and report a biased axis.
            side_pts = out_v[side_m]
            if tgt_nrm is not None:
                front_y = float(side_pts[:, 1].max())
                cap_pre = side_pts[side_pts[:, 1] >= front_y - 0.018]
                pivot = (cap_pre if len(cap_pre) >= 4 else side_pts).mean(axis=0).astype(np.float64)
                axis_now = _rigid_attachment_axis(side_pts)
                if axis_now is not None:
                    R = _swing_rot_clamped(axis_now, tgt_nrm, max_deg=180.0)
                    if not np.allclose(R, np.eye(3)):
                        side_pts = ((side_pts.astype(np.float64) - pivot) @ R.T + pivot).astype(np.float32)
                        out_v[side_m] = side_pts

            # Seat the attachment face on the nipple: align the cap centre laterally (perpendicular to
            # the piece's own axis) and its front face at `surface + protrusion` along that axis. Using the
            # axis instead of world +Y keeps the contact point correct once the piece is tilted outward.
            seat_ax = tgt_nrm if tgt_nrm is not None else np.array([0.0, 1.0, 0.0])
            side_pts64 = side_pts.astype(np.float64)
            proj_ax = (side_pts64 - side_pts64.mean(axis=0)) @ seat_ax
            cap_pts = side_pts64[proj_ax >= float(proj_ax.max()) - 0.018]
            if len(cap_pts) < 4:
                cap_pts = side_pts64
            cap_c = cap_pts.mean(axis=0)
            cap_front = cap_c + seat_ax * (float(np.percentile((cap_pts - cap_c) @ seat_ax, 98)))
            tgt_center = np.array([tgt_x, tgt_surf_y + cap_protrusion, tgt_z], dtype=np.float64)
            to_target = tgt_center - cap_c
            rigid_d = (to_target - (float(to_target @ seat_ax)) * seat_ax
                       + seat_ax * (float(tgt_center @ seat_ax) - float(cap_front @ seat_ax)))
            out_v[side_m] += (rigid_d * float(fit_strength)).astype(np.float32)

            # Export the seated piece as a world-space capsule so the IAS rig can bind it rigidly to
            # the matching breast spring bone (`phys_breast_l/r`) instead of the static `chest` bone.
            seated = out_v[side_m].astype(np.float64)
            if len(seated) >= 24:
                c = seated.mean(axis=0)
                proj = (seated - c) @ seat_ax
                half_len = float(np.max(np.abs(proj)))
                perp = (seated - c) - np.outer(proj, seat_ax)
                # Tight bound around the real piece (the widest part is usually the rear ring) so the
                # capsule never swallows neighbouring pure-`chest` geometry such as hanging front tapes.
                radius = min(float(np.max(np.linalg.norm(perp, axis=1))) + 0.002, 0.075)
                rigid_attach_capsules.append({
                    "side": int(sign_x),
                    "a": (c - seat_ax * half_len).tolist(),
                    "b": (c + seat_ax * half_len).tolist(),
                    "r": round(radius, 5),
                    "verts": int(len(seated)),
                })

    # Pass 3B: Rigid back/pelvis-mounted wing seating (`phys_tag == 8`).
    # Wings sit behind the torso/glutes where Pass 1's `inward_keep` and RBF falloff leave them
    # floating behind a slimmer/more-forward HD2 body; seat the wing mount rigidly onto the rear body.
    if phys_tag is not None and np.any(phys_tag == 8):
        gp_w = region_bvhs.get(-1)
        out_v = _seat_back_wing_attachments(
            out_v,
            phys_tag,
            hd2_verts,
            hd2_normals,
            bvh_pack=gp_w,
            logs=logs,
        )

    # Pass 4: Face-level rigid head accessory alignment (masks/respirators/lower-face visors).
    # Anime/VRC HD2 base mods often place the chin/mouth 2-4 cm higher than Skyrim's standard head bone;
    # lift lower-face masks cleanly to cup the actual extracted HD2 chin/mouth/nose while leaving
    # crown/ear accessories untouched and smoothly blending collar-attached tubes via `head_w`.
    if hd2_face_chin_z is not None and head_w is not None and np.any(head_w >= 0.85):
        rm = head_w >= 0.85
        front_m = rm & (np.abs(out_v[:, 0]) < 0.050) & (out_v[:, 1] > 0.055)
        if int(np.count_nonzero(front_m)) >= 30:
            fp_z = out_v[front_m, 2]
            f_bot_z = float(np.percentile(fp_z, 5))
            f_top_z = float(np.percentile(fp_z, 95))
            f_mid_z = 0.5 * (f_bot_z + f_top_z)
            if (hd2_face_chin_z - 0.075) <= f_mid_z <= (hd2_face_chin_z + 0.065):
                # Cradle the chin ~14 mm below chin tip so the mask sits squarely across mouth/nose
                # without ever riding up into the lower eyelid line.
                dz_chin = (hd2_face_chin_z - 0.015) - f_bot_z
                if hd2_face_eye_bot_z is not None:
                    dz_eye_cap = (hd2_face_eye_bot_z - 0.008) - f_top_z
                else:
                    dz_eye_cap = (hd2_face_chin_z + 0.068) - f_top_z
                dz_face = float(np.clip(min(dz_chin, dz_eye_cap), 0.0, 0.045))
                dy_face = 0.0
                if hd2_face_nose_y is not None:
                    f_max_y = float(np.percentile(out_v[front_m, 1], 98))
                    if f_max_y < hd2_face_nose_y + 0.012:
                        dy_face = float(np.clip((hd2_face_nose_y + 0.014) - f_max_y, 0.0, 0.020))
                hw_blend = np.clip(head_w, 0.0, 1.0)
                if dz_face > 1e-4:
                    out_v[:, 2] += hw_blend * dz_face
                if dy_face > 1e-4:
                    out_v[:, 1] += hw_blend * dy_face

    return out_v, pushed_count, rigid_attach_capsules


def _rot_x(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _seat_back_wing_attachments(
    verts: np.ndarray,
    phys_tag: np.ndarray,
    hd2_verts: np.ndarray,
    hd2_normals: np.ndarray,
    *,
    bvh_pack: tuple[Any, np.ndarray, np.ndarray, np.ndarray] | None = None,
    surface_inset_m: float = 0.001,
    logs: list[str] | None = None,
) -> np.ndarray:
    """Rigidly translate back/pelvis-mounted wing accessories (`phys_tag == 8`) forward along `+Y`
    so their front-inner mounting brackets sit flush against the HD2 rear body/butt surface.

    Preserves 100% rigid wing geometry and left/right mirror symmetry.
    """
    m8 = phys_tag == 8
    if not np.any(m8) or len(hd2_verts) < 20:
        return verts
    out_v = verts.copy().astype(np.float32)
    pts8 = out_v[m8].astype(np.float64)

    has_lr = int(np.count_nonzero(pts8[:, 0] < -0.01)) >= 20 and int(np.count_nonzero(pts8[:, 0] > 0.01)) >= 20
    side_masks = [m8 & (out_v[:, 0] < 0.0), m8 & (out_v[:, 0] >= 0.0)] if has_lr else [m8]

    rear_body_m = hd2_normals[:, 1] < -0.25 if (hd2_normals is not None and len(hd2_normals) == len(hd2_verts)) else np.ones(len(hd2_verts), dtype=bool)
    rear_body_v = hd2_verts[rear_body_m].astype(np.float64)

    bvh_g = bvh_pack[0] if bvh_pack is not None else None
    bv_g_l = bvh_pack[1].tolist() if bvh_pack is not None else None
    bf_g_l = bvh_pack[2].tolist() if bvh_pack is not None else None
    bn_g_l = bvh_pack[3].tolist() if bvh_pack is not None else None

    side_dys: list[float] = []
    side_hits: list[int] = []
    for sm in side_masks:
        sp = out_v[sm].astype(np.float64)
        if len(sp) < 12:
            continue
        abs_x = np.abs(sp[:, 0])
        x_cut = max(float(np.percentile(abs_x, 35)), float(abs_x.min()) + 0.030)
        inner = sp[abs_x <= x_cut]
        if len(inner) < 8:
            inner = sp
        y_cut = float(np.percentile(inner[:, 1], 88))
        mount = inner[inner[:, 1] >= y_cut]
        if len(mount) < 6:
            mount = inner
        if len(mount) > 160:
            step = max(1, len(mount) // 160)
            mount = mount[::step]

        gaps: list[float] = []
        if bvh_g is not None and bv_g_l is not None and bf_g_l is not None and bn_g_l is not None and mathutils is not None:
            Vec = mathutils.Vector
            fwd = Vec((0.0, 1.0, 0.0))
            for p in mount:
                px, py, pz = float(p[0]), float(p[1]), float(p[2])
                hit_loc, _hn, hit_idx, _hd = bvh_g.ray_cast(Vec((px, py - 0.04, pz)), fwd, 0.36)
                if hit_loc is not None and hit_idx is not None:
                    t0, t1, t2 = bf_g_l[hit_idx]
                    _hnx, hny, _hnz = _barycentric_normal_xyz(
                        hit_loc.x, hit_loc.y, hit_loc.z,
                        bv_g_l[t0], bv_g_l[t1], bv_g_l[t2],
                        bn_g_l[t0], bn_g_l[t1], bn_g_l[t2],
                    )
                    if hny < -0.25:
                        gaps.append(float(hit_loc.y) - py)

        if len(gaps) < 5 and len(rear_body_v) >= 10:
            # Nearest rear-surface fallback (also used by non-Blender regression tests)
            z_lo = float(mount[:, 2].min()) - 0.015
            z_hi = float(mount[:, 2].max()) + 0.015
            side_sign = -1.0 if float(sp[:, 0].mean()) < 0.0 else 1.0
            band = rear_body_v[(rear_body_v[:, 2] >= z_lo) & (rear_body_v[:, 2] <= z_hi)]
            if has_lr:
                same_s = band[(band[:, 0] * side_sign) >= -0.01]
                if len(same_s) >= 8:
                    band = same_s
            if len(band) >= 6:
                for p in mount:
                    d_xz = np.hypot(band[:, 0] - p[0], band[:, 2] - p[2])
                    near = band[d_xz <= 0.045]
                    if len(near) == 0:
                        k_idx = int(np.argmin(d_xz))
                        if float(d_xz[k_idx]) <= 0.10:
                            gaps.append(float(band[k_idx, 1] - p[1]))
                    else:
                        gaps.append(float(np.percentile(near[:, 1], 20)) - float(p[1]))

        side_hits.append(len(gaps))
        if gaps:
            # Seat the closest 15% of the front-inner mount flush onto (1 mm behind) bare rear skin
            # so it nests cleanly into the bodysuit outer surface with zero visible air gap.
            side_dys.append(float(np.percentile(gaps, 15)) - float(surface_inset_m))

    if not side_dys:
        return out_v

    dy_seat = float(np.clip(float(np.mean(side_dys)), -0.04, 0.18))
    if abs(dy_seat) > 1e-4:
        out_v[m8, 1] += dy_seat
    if logs is not None:
        h_str = ",".join(str(h) for h in side_hits)
        logs.append(f"wing-seat: rigid dY={dy_seat * 1000.0:+.1f}mm (hits=[{h_str}])")
    return out_v


def _estimate_forefoot_sole_roll_deg(b_pts: np.ndarray) -> float | None:
    """Estimate medial-to-lateral forefoot sole roll angle (degrees) via strip-wise bottom Z fit.

    Samples only the widest ball-of-foot ground-contact strip (`y ∈ [55%, 80%]`, `z <= z_min + 16 mm`,
    inner contact width `p15..p85`, bottom `p2` per X-bin) so curved toe-cap sidewalls on flat combat
    boots never produce false roll readings.

    Returns ``atan(dz/dx)`` in degrees. For a boot tilted inward (medial edge lower than lateral edge),
    the right boot (X > 0) returns positive degrees and the left boot (X < 0) returns negative degrees.
    Rotating by ``_rot_y(math.radians(roll_deg))`` levels ``dz'/dx == 0``.
    Returns ``None`` when there are too few forefoot points or the sole profile is not planar.
    """
    if len(b_pts) < 40:
        return None
    pts = b_pts.astype(np.float64)
    y_min = float(pts[:, 1].min())
    y_max = float(pts[:, 1].max())
    y_span = y_max - y_min
    if y_span < 0.06:
        return None
    # Isolate forefoot Y slice FIRST so a deeper stiletto heel tip never biases z_fore_min!
    fore_zone = pts[pts[:, 1] >= y_min + 0.45 * y_span]
    if len(fore_zone) < 12:
        return None
    if len(fore_zone) >= 24:
        y_hi_f = float(np.percentile(fore_zone[:, 1], 90))
        fz_trim = fore_zone[fore_zone[:, 1] <= y_hi_f]
        if len(fz_trim) >= 12:
            fore_zone = fz_trim
    z_fore_min = float(fore_zone[:, 2].min())
    fore = fore_zone[fore_zone[:, 2] <= z_fore_min + 0.025]
    if len(fore) < 12:
        return None
    x_lo = float(np.percentile(fore[:, 0], 10))
    x_hi = float(np.percentile(fore[:, 0], 90))
    if x_hi - x_lo < 0.026:
        return None
    edges = np.linspace(x_lo, x_hi, 6)
    xs_l: list[float] = []
    zs_l: list[float] = []
    for k in range(5):
        lo_e, hi_e = float(edges[k]), float(edges[k + 1])
        m = (fore[:, 0] >= lo_e) & (fore[:, 0] <= hi_e)
        if int(np.count_nonzero(m)) >= 2:
            sub = fore[m]
            xs_l.append(float(np.median(sub[:, 0])))
            zs_l.append(float(np.percentile(sub[:, 2], 2)))
    if len(xs_l) < 3:
        return None
    xs = np.array(xs_l, dtype=np.float64)
    zs = np.array(zs_l, dtype=np.float64)
    xm = float(xs.mean())
    zm = float(zs.mean())
    denom = float(np.sum((xs - xm) ** 2))
    if denom < 1e-8:
        return None
    slope = float(np.sum((xs - xm) * (zs - zm)) / denom)
    pred = slope * (xs - xm) + zm
    ss_tot = float(np.sum((zs - zm) ** 2))
    ss_res = float(np.sum((zs - pred) ** 2))
    if abs(slope) > 0.02 and ss_tot > 1e-10 and (1.0 - ss_res / ss_tot) < 0.65:
        return None
    return math.degrees(math.atan(slope))


def _estimate_foot_yaw_deg(pts: np.ndarray | None, z_band_m: float | None = None) -> float | None:
    """Estimate foot pointing yaw angle (degrees from +Y toward +X) from heel-to-forefoot axis.

    Right foot pointing outward (out-toeing) returns positive degrees; left foot pointing outward
    returns negative degrees. Rotating by ``_rot_z(math.radians(yaw_boot - yaw_target))`` aligns
    the boot axis onto the target HD2 bare foot direction.
    """
    if pts is None or len(pts) < 20:
        return None
    p = pts.astype(np.float64)
    if z_band_m is not None:
        z_min = float(p[:, 2].min())
        p = p[p[:, 2] <= z_min + z_band_m]
        if len(p) < 20:
            return None
    y_lo = float(np.percentile(p[:, 1], 20))
    y_hi = float(np.percentile(p[:, 1], 80))
    if y_hi - y_lo < 0.05:
        return None
    rear = p[p[:, 1] <= y_lo]
    fore = p[p[:, 1] >= y_hi]
    if len(rear) < 5 or len(fore) < 5:
        return None
    dx = float(np.median(fore[:, 0]) - np.median(rear[:, 0]))
    dy = float(np.median(fore[:, 1]) - np.median(rear[:, 1]))
    if dy < 0.05:
        return None
    return math.degrees(math.atan2(dx, dy))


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


def _rigid_attachment_axis(pts: np.ndarray) -> np.ndarray | None:
    """Estimate the protrusion axis of a rigid breast-mounted attachment (nipple cover / toy).

    The axis is the rear->front chord of the piece (mean of the front 15% minus mean of the rear 15%
    along `+Y`), which is the direction the piece actually sticks out of the breast. A covariance
    eigenvector is deliberately *not* used here: these pieces are short stubby cups whose widest
    direction is usually the cup's own radial span, not its mounting axis.
    Returns a unit `+Y`-oriented vector, or `None` when the piece is too flat to have an axis.
    """
    if len(pts) < 24:
        return None
    y = pts[:, 1]
    front = pts[y >= float(np.percentile(y, 85))]
    rear = pts[y <= float(np.percentile(y, 15))]
    if len(front) < 8 or len(rear) < 8:
        return None
    chord = front.mean(axis=0) - rear.mean(axis=0)
    chord_len = float(np.linalg.norm(chord))
    if chord_len < 0.004:
        return None
    axis = chord / chord_len
    if axis[1] < 0.0:
        axis = -axis
    return axis / float(np.linalg.norm(axis))


def _align_boot_coaxially_to_hd2_legs(
    boot_verts: np.ndarray,
    ref_foot_verts: np.ndarray | None,
    hd2_verts: np.ndarray,
    hd2_regs: np.ndarray,
    boot_vert_mask: np.ndarray | None = None,
    logs: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Coaxially center & align Left/Right boots (+ embedded `feetShape` reference) onto HD2 legs.

    Also levels symmetric mirrored forefoot sole roll (e.g. ±3.4° inward roll on some Skyrim heels)
    synchronously on both boots and `feetShape` before Step 4/5 fitting so soles sit flat on the floor.
    """
    bv_out = boot_verts.copy().astype(np.float32)
    rf_out = ref_foot_verts.copy().astype(np.float32) if (ref_foot_verts is not None and len(ref_foot_verts) > 0) else None
    base_bm = boot_vert_mask if boot_vert_mask is not None else np.ones(len(bv_out), dtype=bool)

    # Pre-check both boots for symmetric mirrored forefoot sole roll (never triggers on flat soles)
    b_mask_l = base_bm & (bv_out[:, 0] < 0.0)
    b_mask_r = base_bm & (bv_out[:, 0] >= 0.0)
    roll_l = _estimate_forefoot_sole_roll_deg(bv_out[b_mask_l]) if np.any(b_mask_l) else None
    roll_r = _estimate_forefoot_sole_roll_deg(bv_out[b_mask_r]) if np.any(b_mask_r) else None
    if logs is not None:
        rl_s = f"{roll_l:+.2f}deg" if roll_l is not None else "n/a"
        rr_s = f"{roll_r:+.2f}deg" if roll_r is not None else "n/a"
        logs.append(f"sole-probe: raw forefoot roll L={rl_s} R={rr_s}")
    apply_sole_roll: dict[bool, float] = {}
    if (
        roll_l is not None
        and roll_r is not None
        and (roll_l * roll_r < 0.0)
        and 2.0 <= abs(roll_l) <= 11.5
        and 2.0 <= abs(roll_r) <= 11.5
        and abs(abs(roll_l) - abs(roll_r)) <= 2.5
    ):
        apply_sole_roll[True] = float(np.clip(roll_l, -9.5, 9.5))
        apply_sole_roll[False] = float(np.clip(roll_r, -9.5, 9.5))
        if logs is not None:
            logs.append(
                f"sole-level: detected mirrored forefoot roll L={roll_l:+.2f}deg R={roll_r:+.2f}deg -> leveling (applied L={apply_sole_roll[True]:+.2f}deg R={apply_sole_roll[False]:+.2f}deg)"
            )

    # Pre-check symmetric mirrored out-toeing yaw relative to HD2 bare feet (prefer clean `feetShape` axis)
    def _side_boot_yaw(is_left_s: bool) -> float | None:
        if rf_out is not None:
            rf_m = (rf_out[:, 0] < 0.0) if is_left_s else (rf_out[:, 0] >= 0.0)
            y_rf = _estimate_foot_yaw_deg(rf_out[rf_m], z_band_m=0.12) if np.any(rf_m) else None
            if y_rf is not None:
                return y_rf
        bm_s = base_bm & ((bv_out[:, 0] < 0.0) if is_left_s else (bv_out[:, 0] >= 0.0))
        return _estimate_foot_yaw_deg(bv_out[bm_s], z_band_m=0.10) if np.any(bm_s) else None

    boot_yaw_l = _side_boot_yaw(True)
    boot_yaw_r = _side_boot_yaw(False)
    hd2_yaw_l = _estimate_foot_yaw_deg(hd2_verts[hd2_regs == REG_L_LEG], z_band_m=0.10)
    hd2_yaw_r = _estimate_foot_yaw_deg(hd2_verts[hd2_regs == REG_R_LEG], z_band_m=0.10)
    if logs is not None:
        _fmt = lambda v: f"{v:+.2f}deg" if v is not None else "n/a"
        logs.append(
            f"yaw-probe: boot(L={_fmt(boot_yaw_l)}, R={_fmt(boot_yaw_r)}) hd2(L={_fmt(hd2_yaw_l)}, R={_fmt(hd2_yaw_r)})"
        )
    apply_foot_yaw: dict[bool, float] = {}
    if (
        boot_yaw_l is not None
        and boot_yaw_r is not None
        and hd2_yaw_l is not None
        and hd2_yaw_r is not None
    ):
        dyaw_l = boot_yaw_l - hd2_yaw_l
        dyaw_r = boot_yaw_r - hd2_yaw_r
        if (
            (dyaw_l * dyaw_r < 0.0)
            and 4.5 <= abs(dyaw_l) <= 18.0
            and 4.5 <= abs(dyaw_r) <= 18.0
            and abs(abs(dyaw_l) - abs(dyaw_r)) <= 3.5
        ):
            apply_foot_yaw[True] = float(np.clip(dyaw_l, -12.0, 12.0))
            apply_foot_yaw[False] = float(np.clip(dyaw_r, -12.0, 12.0))
            if logs is not None:
                logs.append(
                    f"yaw-level: detected mirrored foot yaw delta L={dyaw_l:+.2f}deg R={dyaw_r:+.2f}deg -> aligning (applied L={apply_foot_yaw[True]:+.2f}deg R={apply_foot_yaw[False]:+.2f}deg)"
                )

    for is_left, reg_id in ((True, REG_L_LEG), (False, REG_R_LEG)):
        b_mask = base_bm & ((bv_out[:, 0] < 0.0) if is_left else (bv_out[:, 0] >= 0.0))
        leg_pts = hd2_verts[hd2_regs == reg_id]
        if not np.any(b_mask) or len(leg_pts) < 30:
            continue
        b_pts = bv_out[b_mask].astype(np.float64)
        z_floor = float(leg_pts[:, 2].min())
        dz_floor0 = z_floor - float(b_pts[:, 2].min())

        rf_mask: np.ndarray | None = None
        rf_pts: np.ndarray | None = None
        if rf_out is not None:
            rf_mask = (rf_out[:, 0] < 0.0) if is_left else (rf_out[:, 0] >= 0.0)
            if np.any(rf_mask):
                rf_pts = rf_out[rf_mask].astype(np.float64)
            else:
                rf_mask = None

        # First put sole on z_floor (and move feetShape by the exact same Z delta!)
        b_pts[:, 2] += dz_floor0
        if rf_pts is not None:
            rf_pts[:, 2] += dz_floor0

        # Apply symmetric forefoot sole roll leveling (first) and foot yaw alignment around ankle pivot
        if (is_left in apply_sole_roll) or (is_left in apply_foot_yaw):
            z_ank_r = min(0.15, float(b_pts[:, 2].max()) - 0.02)
            piv_src = rf_pts if (rf_pts is not None and len(rf_pts) >= 10) else b_pts
            piv_band = piv_src[(piv_src[:, 2] >= z_ank_r - 0.03) & (piv_src[:, 2] <= z_ank_r + 0.03)]
            piv_roll = piv_band.mean(axis=0) if len(piv_band) >= 5 else np.array(
                [float(b_pts[:, 0].mean()), float(b_pts[:, 1].mean()), z_ank_r], dtype=np.float64
            )
            R_comb = np.eye(3, dtype=np.float64)
            if is_left in apply_sole_roll:
                R_comb = _rot_y(math.radians(apply_sole_roll[is_left])) @ R_comb
            if is_left in apply_foot_yaw:
                R_comb = _rot_z(math.radians(apply_foot_yaw[is_left])) @ R_comb
            b_pts = (b_pts - piv_roll) @ R_comb.T + piv_roll
            dz_roll = z_floor - float(b_pts[:, 2].min())
            b_pts[:, 2] += dz_roll
            if rf_pts is not None:
                rf_pts = (rf_pts - piv_roll) @ R_comb.T + piv_roll
                rf_pts[:, 2] += dz_roll

        z_top = float(b_pts[:, 2].max())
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
                dy_shift = max(-0.006, float(cl_mid[1] - cb_mid[1]))
                xy_shift = np.array([cl_mid[0] - cb_mid[0], dy_shift, 0.0], dtype=np.float64)
                b_pts += xy_shift
                z_re = z_floor - float(b_pts[:, 2].min())
                b_pts[:, 2] += z_re
                bv_out[b_mask] = b_pts.astype(np.float32)

                if rf_pts is not None and rf_mask is not None:
                    rf_pts = (rf_pts - piv) @ R_tilt.T + piv + xy_shift
                    rf_pts[:, 2] += z_re
                    rf_out[rf_mask] = rf_pts.astype(np.float32)
                continue

        # Fallback for ankle boots / low heels / pumps: align interior ankle ring XY
        # Prefer `feetShape` ankle slice when available so chunky heel ornaments/buckles never bias Y!
        z_ank = min(0.16, z_top - 0.02)
        ank_src = b_pts
        if rf_pts is not None:
            rf_ak_cand = rf_pts[(rf_pts[:, 2] >= z_ank - 0.035) & (rf_pts[:, 2] <= z_ank + 0.035)]
            if len(rf_ak_cand) >= 5:
                ank_src = rf_pts
        b_ak = ank_src[(ank_src[:, 2] >= z_ank - 0.035) & (ank_src[:, 2] <= z_ank + 0.035)]
        l_ak = leg_pts[(leg_pts[:, 2] >= z_ank - 0.035) & (leg_pts[:, 2] <= z_ank + 0.035)]
        if len(b_ak) >= 5 and len(l_ak) >= 5:
            dx = float(l_ak[:, 0].mean() - b_ak[:, 0].mean())
            dy = float(l_ak[:, 1].mean() - b_ak[:, 1].mean())
            b_pts[:, 0] += dx
            b_pts[:, 1] += dy
            if rf_pts is not None:
                rf_pts[:, 0] += dx
                rf_pts[:, 1] += dy
        bv_out[b_mask] = b_pts.astype(np.float32)
        if rf_pts is not None and rf_mask is not None:
            rf_out[rf_mask] = rf_pts.astype(np.float32)

    return bv_out, rf_out


def _eval_foot_pose_field(
    p_side: np.ndarray,
    wf_s: np.ndarray,
    wb_s: np.ndarray,
    params: dict[str, Any],
) -> np.ndarray:
    """Evaluate the dual-hinge foot pose + smooth calf transition field on one leg side.

    Shared identically by both native bare-foot skin units and leg-covering garments
    (tights/stockings) so they never separate at the boot collar or leave un-posed socks
    dangling beneath the boot arch.
    """
    A_cur = params["A_cur"]
    B_cur = params["B_cur"]
    B_arch = params["B_arch"]
    R_plantar = params["R_plantar"]
    R_dorsi = params["R_dorsi"]
    delta_foot = params["delta_foot"]
    delta_calf = params["delta_calf"]
    calf_lo = float(params["calf_lo"])
    calf_hi = float(params["calf_hi"])
    collar_taper_z0 = params.get("collar_taper_z0")
    collar_taper_span = float(params.get("collar_taper_span", 0.055))

    p_arch = (p_side - A_cur) @ R_plantar.T + A_cur
    y_rel_ball = (p_side[:, 1] - B_cur[1]) / 0.035 + 0.35
    w_toe_hinge = np.clip(wb_s * _smoothstep01(y_rel_ball), 0.0, 1.0)
    p_toes_leveled = (p_arch - B_arch) @ R_dorsi.T + B_arch
    p_foot_posed = (1.0 - w_toe_hinge[:, None]) * p_arch + w_toe_hinge[:, None] * p_toes_leveled + delta_foot

    span = max(calf_hi - calf_lo, 0.03)
    calf_fade = 1.0 - _smoothstep01((p_side[:, 2] - calf_lo) / span)
    p_calf_lifted = p_side + calf_fade[:, None] * delta_calf

    if collar_taper_z0 is not None:
        wf_cap = 1.0 - _smoothstep01((p_side[:, 2] - float(collar_taper_z0)) / max(collar_taper_span, 0.02))
        wf_eff = wf_s * wf_cap
    else:
        wf_eff = wf_s

    return wf_eff[:, None] * p_foot_posed + (1.0 - wf_eff[:, None]) * p_calf_lifted


def _classify_closed_toe_ratios(fwd_ratio: float, diag_ratio: float, top_ratio: float) -> bool:
    """Classify whether a boot has a closed toe box from forward/diagonal/top ray hit ratios."""
    return bool(fwd_ratio >= 0.60 and (diag_ratio >= 0.60 or top_ratio >= 0.60))


def _detect_closed_toe_box(boot_bvh: Any, ref_sv: np.ndarray) -> tuple[bool, float, float, float]:
    """Detect whether a boot shipping `feetShape` has a closed leather toe box vs an open peep-toe.

    Uses forward (+Y), forward-up (+Y/+Z), and downward-from-above (-Z) raycasts from the forefoot
    toe cavity against `boot_bvh` so fragmented UV seams / open boundary edges never fool it.
    """
    if len(ref_sv) < 12:
        return False, 0.0, 0.0, 0.0
    y75 = float(np.percentile(ref_sv[:, 1], 75))
    front = ref_sv[ref_sv[:, 1] >= y75]
    if len(front) < 8:
        return False, 0.0, 0.0, 0.0
    x_lo = float(np.percentile(front[:, 0], 18))
    x_hi = float(np.percentile(front[:, 0], 82))
    y_start = float(np.percentile(front[:, 1], 35))
    y_max_ref = float(np.percentile(front[:, 1], 99))
    z_mid = float(np.percentile(front[:, 2], 45))
    ray_len = max((y_max_ref - y_start) + 0.045, 0.065)

    dir_fwd = mathutils.Vector((0.0, 1.0, 0.0))
    dir_diag = mathutils.Vector((0.0, 0.75, 0.66)).normalized()
    dir_down = mathutils.Vector((0.0, 0.0, -1.0))

    xs = np.linspace(x_lo, x_hi, 5)
    fwd_hits = 0
    diag_hits = 0
    top_hits = 0
    for xp in xs:
        orig = mathutils.Vector((float(xp), y_start, z_mid))
        h_f, _hn, _hi, _hd = boot_bvh.ray_cast(orig, dir_fwd, ray_len)
        if h_f is not None and float(h_f.y) >= y_max_ref - 0.015:
            fwd_hits += 1
        h_d, _hn, _hi, _hd = boot_bvh.ray_cast(orig, dir_diag, ray_len)
        if h_d is not None:
            diag_hits += 1
        orig_top = mathutils.Vector((float(xp), 0.5 * (y_start + y_max_ref), z_mid + 0.075))
        h_t, _hn, _hi, _hd = boot_bvh.ray_cast(orig_top, dir_down, 0.095)
        if h_t is not None and float(h_t.z) > z_mid:
            top_hits += 1

    fwd_r = fwd_hits / 5.0
    diag_r = diag_hits / 5.0
    top_r = top_hits / 5.0
    return _classify_closed_toe_ratios(fwd_r, diag_r, top_r), fwd_r, diag_r, top_r


def _build_side_floor_profile(
    boot_bvh: Any,
    boot_fn: np.ndarray,
    b_low_pts: np.ndarray,
    boot_sole_z: float,
    shoe_cx: float,
    y_rear_shoe: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample per-Y boot underside & elevated high-heel arch floor profile via upward raycasts."""
    y_front_max = float(b_low_pts[:, 1].max())
    y_len = max(y_front_max - y_rear_shoe, 0.08)
    y_arch_cutoff = y_rear_shoe + 0.55 * y_len
    y_floor_grid = np.linspace(y_rear_shoe - 0.02, y_front_max + 0.02, 48)
    z_floor_grid = np.full(len(y_floor_grid), boot_sole_z + 0.008, dtype=np.float64)
    last_fore_z: float | None = None
    for gi, yg in enumerate(y_floor_grid):
        is_forefoot = float(yg) > y_arch_cutoff
        band_x = b_low_pts[np.abs(b_low_pts[:, 1] - float(yg)) <= 0.025, 0]
        x_c = float(np.median(band_x)) if len(band_x) >= 4 else shoe_cx
        hits_z: list[float] = []
        z_ray_cap = boot_sole_z + (0.065 if is_forefoot else 0.095)
        for dx_p in (-0.015, -0.007, 0.0, 0.007, 0.015):
            h_loc, _hn, h_fidx, _hd = boot_bvh.ray_cast(
                mathutils.Vector((x_c + dx_p, float(yg), boot_sole_z - 0.05)),
                mathutils.Vector((0.0, 0.0, 1.0)),
                0.22,
            )
            if (
                h_loc is not None
                and h_fidx is not None
                and float(boot_fn[h_fidx, 2]) < -0.15
                and float(h_loc.z) <= z_ray_cap
            ):
                hits_z.append(float(h_loc.z))
        if hits_z:
            if is_forefoot:
                # Track flat or curved rocker/platform combat soles (up to +60 mm) while rejecting high
                # vamp/buckle overhangs (> +65 mm).
                zf = min(boot_sole_z + 0.060, max(boot_sole_z + 0.008, float(np.percentile(hits_z, 75)) + 0.008))
                z_floor_grid[gi] = zf
                last_fore_z = zf
            else:
                # Rear/arch zone: 75th percentile ignores narrow central stiletto post under the heel seat
                z_floor_grid[gi] = max(boot_sole_z + 0.008, float(np.percentile(hits_z, 75)) + 0.006)
        elif is_forefoot and last_fore_z is not None:
            # Avoid cliff-diving back to boot_sole_z+8mm past the curved front toe tip
            z_floor_grid[gi] = last_fore_z
    # Monotonic smoothing ONLY across the rear/arch zone (<= 55% of shoe length) so a forefoot
    # hit can NEVER flood-fill an elevated floor across the toe box!
    rear_indices = np.nonzero(y_floor_grid <= y_arch_cutoff)[0]
    if len(rear_indices) > 1:
        arch_peak_idx = int(rear_indices[int(np.argmax(z_floor_grid[rear_indices]))])
        if arch_peak_idx > 0 and z_floor_grid[arch_peak_idx] > boot_sole_z + 0.035:
            for gi in range(0, arch_peak_idx):
                z_floor_grid[gi] = max(z_floor_grid[gi], z_floor_grid[arch_peak_idx])
    return y_floor_grid, z_floor_grid


def _vg_weights_for_obj(obj: bpy.types.Object, names: set[str]) -> np.ndarray:
    mesh = obj.data
    n_v = len(mesh.vertices)
    g_idxs = {g.index for g in obj.vertex_groups if g.name.lower() in names}
    out = np.zeros(n_v, dtype=np.float64)
    if not g_idxs:
        return out
    for vi, v in enumerate(mesh.vertices):
        for grp in v.groups:
            if grp.group in g_idxs:
                out[vi] += grp.weight
    return out


def _compute_side_foot_pose_params(
    obj: bpy.types.Object,
    boot_verts: np.ndarray,
    boot_faces: np.ndarray,
    ref_foot_verts: np.ndarray | None,
    ref_foot_faces: np.ndarray | None,
    logs: list[str] | None = None,
) -> dict[bool, dict[str, Any]]:
    """Compute canonical per-side (`is_left: True -> X < 0, False -> X >= 0`) foot pose & boot geometry.

    Computed ONCE from the primary foot-bearing base unit so Slim/Stocky body units and leg-covering
    garments share the exact same transform without duplication or sign inversion.
    """
    mw = obj.matrix_world
    mesh = obj.data
    if len(mesh.vertices) == 0:
        return {}
    pts = np.array([list(mw @ v.co) for v in mesh.vertices], dtype=np.float64)
    out_params: dict[bool, dict[str, Any]] = {}

    for is_left, s_pref in ((True, "l"), (False, "r")):
        side_v_mask = (pts[:, 0] < 0.0) if is_left else (pts[:, 0] >= 0.0)
        if int(np.count_nonzero(side_v_mask & (pts[:, 2] < 0.25))) < 30:
            continue

        w_foot = _vg_weights_for_obj(obj, {f"{s_pref}_foot"})
        w_ball = _vg_weights_for_obj(obj, {f"{s_pref}_ball", f"{s_pref}_toe"})
        w_all_foot = np.clip(w_foot + w_ball, 0.0, 1.0)
        foot_mask = side_v_mask & (w_all_foot > 0.20)
        if int(np.count_nonzero(foot_mask)) < 20:
            continue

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
        z_floor_cur = float(f_pts[:, 2].min())
        y_h_cur = float(np.percentile(f_pts[:, 1], 6))
        y_t_cur = float(np.percentile(f_pts[:, 1], 97))
        rear_cur = f_pts[f_pts[:, 1] <= y_h_cur + 0.024]
        front_cur = f_pts[f_pts[:, 1] >= y_t_cur - 0.024]
        H_cur = rear_cur.mean(axis=0)
        T_cur = front_cur.mean(axis=0)
        ball_seam = pts[side_v_mask & (w_foot > 0.12) & (w_ball > 0.12)]
        B_cur = ball_seam.mean(axis=0) if len(ball_seam) >= 5 else (0.38 * H_cur + 0.62 * T_cur)
        ank_slice = pts[side_v_mask & (pts[:, 2] >= z_floor_cur + 0.095) & (pts[:, 2] <= z_floor_cur + 0.145)]
        A_cur = ank_slice.mean(axis=0) if len(ank_slice) >= 5 else np.array([H_cur[0], H_cur[1] + 0.035, z_floor_cur + 0.115])

        b_low_pts = b_sv[b_sv[:, 2] < boot_sole_z + 0.21]
        if len(b_low_pts) < 20:
            b_low_pts = b_sv
        shoe_cx = float(np.median(b_low_pts[:, 0]))
        b_ank_pts = b_sv[(b_sv[:, 2] >= boot_sole_z + 0.11) & (b_sv[:, 2] <= boot_sole_z + 0.17)]
        y_ank_shoe = float(b_ank_pts[:, 1].mean()) if len(b_ank_pts) >= 10 else float(A_cur[1])
        x_ank_shoe = float(b_ank_pts[:, 0].mean()) if len(b_ank_pts) >= 10 else shoe_cx
        b_toe_zone = b_sv[b_sv[:, 2] < boot_sole_z + 0.085]
        if len(b_toe_zone) < 10:
            b_toe_zone = b_low_pts
        y_shoe_front_max = float(np.percentile(b_toe_zone[:, 1], 99.5))
        y_rear_shoe = float(np.percentile(b_low_pts[:, 1], 1))

        is_closed_toe = True
        if ref_sv is not None and len(ref_sv) > 20:
            is_closed_toe, fwd_r, diag_r, top_r = _detect_closed_toe_box(boot_bvh, ref_sv)
            if logs is not None:
                logs.append(
                    f"toe-box[{s_pref}]: closed={is_closed_toe} (fwd={fwd_r:.2f}, diag={diag_r:.2f}, top={top_r:.2f})"
                )
            last_pts = ref_sv
            y_h_tgt = float(np.percentile(last_pts[:, 1], 6))
            y_t_tgt = float(np.percentile(last_pts[:, 1], 97))
            rear_tgt = last_pts[last_pts[:, 1] <= y_h_tgt + 0.024]
            front_tgt = last_pts[last_pts[:, 1] >= y_t_tgt - 0.024]
            z_h_bot_tgt = float(np.percentile(rear_tgt[:, 2], 15))
            z_t_bot_tgt = float(np.percentile(front_tgt[:, 2], 15))
            x_t_mid_tgt = float(front_tgt[:, 0].mean())
        else:
            y_t_tgt = y_shoe_front_max - 0.010
            front_band = b_toe_zone[b_toe_zone[:, 1] >= y_shoe_front_max - 0.055]
            x_t_mid_tgt = float(front_band[:, 0].mean()) if len(front_band) >= 5 else x_ank_shoe

            arch_z_samples: list[float] = []
            for y_probe in np.linspace(y_ank_shoe - 0.015, y_t_tgt - 0.035, 16):
                for dx_p in (0.0, -0.012, 0.012):
                    h_loc, _hn, h_fidx, _hd = boot_bvh.ray_cast(
                        mathutils.Vector((shoe_cx + dx_p, float(y_probe), boot_sole_z - 0.05)),
                        mathutils.Vector((0.0, 0.0, 1.0)),
                        0.26,
                    )
                    if h_loc is not None and h_fidx is not None and float(boot_fn[h_fidx, 2]) < -0.15:
                        arch_z_samples.append(float(h_loc.z))
            z_arch_peak = float(np.percentile(arch_z_samples, 92)) if arch_z_samples else (boot_sole_z + 0.030)

            fore_top_z = float(np.percentile(front_band[:, 2], 90)) if len(front_band) >= 5 else (boot_sole_z + 0.055)
            z_t_bot_tgt = min(max(boot_sole_z + 0.014, fore_top_z - 0.030), max(boot_sole_z + 0.016, fore_top_z - 0.016))
            z_h_bot_tgt = max(z_arch_peak + 0.035, boot_sole_z + 0.055)
            z_h_bot_tgt = min(z_h_bot_tgt, float(A_cur[2]) - 0.020)

        is_closed_boot = (ref_sv is None) or is_closed_toe

        z_h_bot_cur = float(np.percentile(rear_cur[:, 2], 15))
        z_t_bot_cur = float(np.percentile(front_cur[:, 2], 15))
        heel_drop_cur = z_h_bot_cur - z_t_bot_cur
        heel_drop_tgt = z_h_bot_tgt - z_t_bot_tgt
        extra_rise = max(0.0, heel_drop_tgt - heel_drop_cur)
        arch_span = max(float(B_cur[1] - H_cur[1]), 0.115)
        sin_th = float(np.clip(extra_rise / arch_span, 0.0, 0.78))
        theta_plantar = -math.asin(sin_th)
        R_plantar = _rot_x(theta_plantar)
        R_dorsi = _rot_x(-0.90 * theta_plantar)

        # Preview dual-hinge pose to compute exact `delta_foot`
        idx_side = np.nonzero(side_v_mask)[0]
        p_side = pts[idx_side].copy()
        wf_s = w_all_foot[idx_side]
        wb_s = np.clip(w_ball[idx_side], 0.0, 1.0)
        p_arch = (p_side - A_cur) @ R_plantar.T + A_cur
        B_arch = (B_cur - A_cur) @ R_plantar.T + A_cur
        y_rel_ball = (p_side[:, 1] - B_cur[1]) / 0.035 + 0.35
        w_toe_hinge = np.clip(wb_s * _smoothstep01(y_rel_ball), 0.0, 1.0)
        p_toes_leveled = (p_arch - B_arch) @ R_dorsi.T + B_arch
        p_foot_posed0 = (1.0 - w_toe_hinge[:, None]) * p_arch + w_toe_hinge[:, None] * p_toes_leveled

        f_local_mask = wf_s > 0.25
        posed_f_only = p_foot_posed0[f_local_mask]
        if ref_sv is None:
            y_t_posed = float(np.percentile(posed_f_only[:, 1], 99.8))
            y_h_posed = float(np.percentile(posed_f_only[:, 1], 0.5))
        else:
            y_t_posed = float(np.percentile(posed_f_only[:, 1], 97))
            y_h_posed = float(np.percentile(posed_f_only[:, 1], 3))
        front_posed = posed_f_only[posed_f_only[:, 1] >= y_t_posed - 0.024]
        z_t_bot_posed = float(np.percentile(front_posed[:, 2], 15))
        x_t_mid_posed = float(front_posed[:, 0].mean())

        dy_foot = (y_t_tgt - 0.002) - y_t_posed
        if ref_sv is None:
            dy_ank = y_ank_shoe - float(A_cur[1])
            dy_max_toe = (y_shoe_front_max - 0.009) - float(posed_f_only[:, 1].max())
            dy_min_heel = (y_rear_shoe + 0.010) - y_h_posed
            if dy_min_heel <= dy_max_toe:
                dy_foot = float(np.clip(dy_foot, max(dy_min_heel, dy_ank - 0.025), dy_max_toe))
            else:
                dy_foot = float(dy_max_toe)
            dz_foot = max(z_t_bot_tgt + 0.004, boot_sole_z + 0.012) - z_t_bot_posed
        else:
            if is_closed_toe:
                # Keep closed-toe boots' toes cleanly behind front shell wall as well as aligned to feetShape
                dy_max_toe = (y_shoe_front_max - 0.009) - float(posed_f_only[:, 1].max())
                dy_foot = min(dy_foot, dy_max_toe)
                dz_foot = max(z_t_bot_tgt + 0.003, boot_sole_z + 0.010) - z_t_bot_posed
            else:
                dz_foot = max(z_t_bot_tgt + 0.002, boot_sole_z + 0.008) - z_t_bot_posed

        delta_foot = np.array([x_t_mid_tgt - x_t_mid_posed, dy_foot, dz_foot], dtype=np.float64)

        if ref_sv is None:
            dx_calf = float(np.clip(x_ank_shoe - float(A_cur[0]), -0.008, 0.008))
            dy_calf = float(np.clip(y_ank_shoe - float(A_cur[1]), -0.008, 0.008))
            dz_calf = float(np.clip(delta_foot[2], -0.005, 0.025))
            delta_calf = np.array([dx_calf, dy_calf, dz_calf], dtype=np.float64)
            calf_lo, calf_hi = boot_sole_z + 0.10, boot_sole_z + 0.24
            collar_taper_z0 = None
            collar_taper_span = 0.055
        else:
            # Never propagate toe-box `delta_foot[1]` onto the shin above the ankle: align lower calf to
            # the boot/feetShape ankle center (clamped to +-8 mm) and taper `wf_s` across the ankle collar.
            ref_ank_pts = ref_sv[(ref_sv[:, 2] >= boot_sole_z + 0.10) & (ref_sv[:, 2] <= boot_sole_z + 0.16)]
            if len(ref_ank_pts) >= 5:
                x_ank_tgt = float(ref_ank_pts[:, 0].mean())
                y_ank_tgt = float(ref_ank_pts[:, 1].mean())
            else:
                x_ank_tgt, y_ank_tgt = x_ank_shoe, y_ank_shoe
            dx_calf = float(np.clip(x_ank_tgt - float(A_cur[0]), -0.008, 0.008))
            dy_calf = float(np.clip(y_ank_tgt - float(A_cur[1]), -0.008, 0.008))
            dz_calf = float(np.clip(delta_foot[2], -0.005, 0.018))
            delta_calf = np.array([dx_calf, dy_calf, dz_calf], dtype=np.float64)
            calf_lo = boot_sole_z + 0.11
            calf_hi = max(min(boot_top_z + 0.025, boot_sole_z + 0.24), boot_sole_z + 0.18)
            collar_taper_z0 = float(A_cur[2]) + 0.008
            collar_taper_span = 0.055

        y_floor_grid: np.ndarray | None = None
        z_floor_grid: np.ndarray | None = None
        if is_closed_boot:
            y_floor_grid, z_floor_grid = _build_side_floor_profile(
                boot_bvh, boot_fn, b_low_pts, boot_sole_z, shoe_cx, y_rear_shoe,
            )
            if logs is not None and len(z_floor_grid) > 0:
                mid_gi = len(z_floor_grid) // 2
                logs.append(
                    f"floor-profile[{s_pref}]: rear_max={float(z_floor_grid[:mid_gi].max())*1000.0:.1f}mm "
                    f"fore_max={float(z_floor_grid[mid_gi:].max())*1000.0:.1f}mm"
                )

        out_params[is_left] = {
            "is_left": is_left,
            "s_pref": s_pref,
            "boot_bvh": boot_bvh,
            "boot_fn": boot_fn,
            "boot_sole_z": boot_sole_z,
            "boot_top_z": boot_top_z,
            "ref_bvh": ref_bvh,
            "ref_sv": ref_sv,
            "ref_rf": ref_rf,
            "ref_sn": ref_sn,
            "is_closed_toe": is_closed_toe,
            "is_closed_boot": is_closed_boot,
            "A_cur": A_cur,
            "B_cur": B_cur,
            "B_arch": B_arch,
            "R_plantar": R_plantar,
            "R_dorsi": R_dorsi,
            "delta_foot": delta_foot,
            "delta_calf": delta_calf,
            "calf_lo": calf_lo,
            "calf_hi": calf_hi,
            "collar_taper_z0": collar_taper_z0,
            "collar_taper_span": collar_taper_span,
            "x_ank_shoe": x_ank_shoe,
            "y_ank_shoe": y_ank_shoe,
            "y_rear_shoe": y_rear_shoe,
            "y_shoe_front_max": y_shoe_front_max,
            "y_floor_grid": y_floor_grid,
            "z_floor_grid": z_floor_grid,
        }
    return out_params


def _contain_side_mesh_inside_boot(
    pts: np.ndarray,
    tris: np.ndarray,
    idx_side: np.ndarray,
    foot_mask: np.ndarray,
    params: dict[str, Any],
    *,
    margin_shell: float,
    probe_out: float,
    probe_in: float,
    cover_bvh: Any = None,
    cover_fn: np.ndarray | None = None,
    cover_margin: float = 0.0028,
    ref_margin: float = 0.0010,
    logs: list[str] | None = None,
    diag_tag: str | None = None,
) -> np.ndarray:
    """Compute smoothed inward tuck vector keeping one side's foot/tights cleanly inside boot (+ optional tights)."""
    boot_bvh = params["boot_bvh"]
    boot_fn = params["boot_fn"]
    boot_sole_z = float(params["boot_sole_z"])
    boot_top_z = float(params["boot_top_z"])
    is_closed_boot = bool(params["is_closed_boot"])
    x_ank_shoe = float(params["x_ank_shoe"])
    y_ank_shoe = float(params["y_ank_shoe"])
    y_rear_shoe = float(params["y_rear_shoe"])
    y_shoe_front_max = float(params["y_shoe_front_max"])
    ref_bvh = params.get("ref_bvh")
    ref_sv = params.get("ref_sv")
    ref_rf = params.get("ref_rf")
    ref_sn = params.get("ref_sn")
    y_floor_grid = params["y_floor_grid"]
    z_floor_grid = params["z_floor_grid"]

    cur_nrms = _compute_smooth_vertex_normals(pts.astype(np.float32), tris).astype(np.float64)
    cover_top_z = max(boot_top_z + 0.008, boot_sole_z + 0.45) if cover_bvh is not None else (boot_top_z + 0.006)
    radial_z_max = min(max(boot_top_z - 0.020, boot_sole_z + 0.120), boot_sole_z + 0.175)
    rim_fade_z0 = boot_top_z - 0.018

    tuck = np.zeros_like(pts)
    clamped_down = np.zeros(len(pts), dtype=bool)
    for vi in idx_side:
        p = pts[vi]
        if p[2] > cover_top_z:
            continue
        nv = cur_nrms[vi]
        p_vec = mathutils.Vector((float(p[0]), float(p[1]), float(p[2])))
        n_vec = mathutils.Vector((float(nv[0]), float(nv[1]), float(nv[2])))

        # 1) Direct normal raycast inward against boot shell (feathered smoothly to 0 across top 16 mm rim).
        #    Guard downward-facing sole vertices (`nv[2] < -0.35`) so a ray through a sole seam can NEVER
        #    hit an inner toe-cap lining and shoot a vertex upward through the vamp (Step 5 handles floor lift).
        if p[2] <= boot_top_z + 0.002:
            rim_fade = (
                1.0
                if p[2] <= rim_fade_z0
                else float(1.0 - _smoothstep01(np.array((p[2] - rim_fade_z0) / 0.016, dtype=np.float64)))
            )
            if rim_fade > 1e-4:
                hit_loc, _hn, hit_fidx, hit_dist = boot_bvh.ray_cast(
                    p_vec + n_vec * probe_out,
                    -n_vec,
                    probe_out + probe_in,
                )
                if hit_loc is not None and hit_fidx is not None:
                    bf_n = boot_fn[hit_fidx]
                    if float(np.dot(bf_n, nv)) > 0.25:
                        s_out = float(hit_dist) - probe_out
                        max_s_out = 0.012 if nv[2] < -0.35 else 0.050
                        if s_out > -(margin_shell - 0.0005) and s_out <= max_s_out:
                            tuck[vi] = -nv * (s_out + margin_shell) * rim_fade

        # 2) Closed-boot radial foot-cavity guard (catches oblique toes, pinky/medial edges, arch sides)
        if is_closed_boot and (foot_mask[vi] or p[2] < radial_z_max) and p[2] < radial_z_max:
            p_cur = p + tuck[vi]
            z_arch_here = (
                float(np.interp(p_cur[1], y_floor_grid, z_floor_grid))
                if (y_floor_grid is not None and z_floor_grid is not None)
                else (boot_sole_z + 0.030)
            )
            z_core_hi = z_arch_here + (0.024 if p_cur[1] > y_ank_shoe + 0.025 else 0.044)
            center_pt = mathutils.Vector((
                x_ank_shoe,
                float(np.clip(p_cur[1], y_rear_shoe + 0.032, max(y_rear_shoe + 0.045, y_shoe_front_max - 0.042))),
                float(np.clip(max(p_cur[2], z_arch_here + 0.015), z_arch_here + 0.012, z_core_hi)),
            ))
            p_cur_v = mathutils.Vector((float(p_cur[0]), float(p_cur[1]), float(p_cur[2])))
            d_vec = p_cur_v - center_pt
            d_len = float(d_vec.length)
            if d_len > 0.008:
                d_dir = d_vec / d_len
                rad_out = 0.065
                r_loc, _rn, r_fidx, r_dist = boot_bvh.ray_cast(
                    p_cur_v + d_dir * rad_out,
                    -d_dir,
                    rad_out + max(d_len - 0.005, 0.015),
                )
                if r_loc is not None and r_fidx is not None:
                    d_np = np.array([d_dir.x, d_dir.y, d_dir.z], dtype=np.float64)
                    if float(np.dot(boot_fn[r_fidx], d_np)) > 0.15:
                        r_out = float(r_dist) - rad_out
                        if r_out > -(margin_shell - 0.0005) and r_out <= 0.060:
                            rad_step = -d_np * (r_out + margin_shell + 0.0005)
                            if rad_step[2] > 0.008:
                                rad_step[2] = 0.008
                            tuck[vi] += rad_step

        # 3) Covered lower-leg garment guard (tucks base skin cleanly inside post-pose tights/stockings)
        if cover_bvh is not None and cover_fn is not None and p[2] >= boot_sole_z + 0.06:
            p_cur = p + tuck[vi]
            p_cur_v = mathutils.Vector((float(p_cur[0]), float(p_cur[1]), float(p_cur[2])))
            c_loc, _cn, c_fidx, c_dist = cover_bvh.ray_cast(
                p_cur_v + n_vec * probe_out,
                -n_vec,
                probe_out + 0.038,
            )
            if c_loc is not None and c_fidx is not None:
                if float(np.dot(cover_fn[c_fidx], nv)) > 0.25:
                    c_out = float(c_dist) - probe_out
                    if c_out > -(cover_margin - 0.0005):
                        tuck[vi] -= nv * (c_out + cover_margin)

        # 4) Rear-heel wall guard for closed boots (prevents heel / sock heel poking behind boot!)
        if is_closed_boot and p[2] < boot_sole_z + 0.165 and (p[1] + tuck[vi, 1]) < y_rear_shoe + 0.008:
            rh_loc, _rhn, rh_fidx, _rhd = boot_bvh.ray_cast(
                mathutils.Vector((float(p[0] + tuck[vi, 0]), y_rear_shoe - 0.05, float(max(p[2] + tuck[vi, 2], boot_sole_z + 0.03)))),
                mathutils.Vector((0.0, 1.0, 0.0)),
                0.14,
            )
            if rh_loc is not None and rh_fidx is not None and float(boot_fn[rh_fidx, 1]) < -0.25:
                min_y_heel = float(rh_loc.y) + max(margin_shell, 0.004)
                if (p[1] + tuck[vi, 1]) < min_y_heel:
                    tuck[vi, 1] = min_y_heel - p[1]

        # 5) Exact floor + high-heel arch guard so foot / sock NEVER pokes below sole or arch!
        min_allowed_z = boot_sole_z + (0.0075 if is_closed_boot else 0.0045)
        z_arch_lim = min_allowed_z
        if is_closed_boot and y_floor_grid is not None and z_floor_grid is not None and p[2] < boot_sole_z + 0.165:
            py_eff = float(p[1] + tuck[vi, 1])
            z_arch_lim = float(np.interp(py_eff, y_floor_grid, z_floor_grid))
            min_allowed_z = max(min_allowed_z, z_arch_lim)
            # Restrict upward arch raycast to the arch/heel zone (never the toe box) and cap its height
            # so a ray passing through a sole seam can NEVER hit the inner vamp ceiling and shoot a spike upward!
            if py_eff < y_shoe_front_max - 0.058:
                up_loc, _upn, up_fidx, _upd = boot_bvh.ray_cast(
                    mathutils.Vector((float(p[0] + tuck[vi, 0]), py_eff, boot_sole_z - 0.05)),
                    mathutils.Vector((0.0, 0.0, 1.0)),
                    0.22,
                )
                if (
                    up_loc is not None
                    and up_fidx is not None
                    and float(boot_fn[up_fidx, 2]) < -0.20
                    and float(up_loc.z) <= z_arch_lim + 0.022
                ):
                    min_allowed_z = max(min_allowed_z, float(up_loc.z) + max(margin_shell + 0.0015, 0.0055))
        if p[2] + tuck[vi, 2] < min_allowed_z:
            tuck[vi, 2] = min_allowed_z - p[2]

        # 6) Forefoot / instep upper-vamp roof + front toe-tip clamp for closed boots: prevents any toe or
        #    sock vertex from poking forward past the toe tip or upward through the vamp/toe cap.
        if is_closed_boot and p[2] < boot_top_z - 0.022:
            if ref_bvh is None and p[1] + tuck[vi, 1] > y_shoe_front_max - 0.012:
                tuck[vi, 1] = (y_shoe_front_max - 0.012) - p[1]
            px_eff = float(p[0] + tuck[vi, 0])
            py_eff = float(p[1] + tuck[vi, 1])
            pz_eff = float(p[2] + tuck[vi, 2])
            if py_eff > y_ank_shoe + 0.015:
                dn_loc, _dnn, dn_fidx, _dnd = boot_bvh.ray_cast(
                    mathutils.Vector((px_eff, py_eff, boot_top_z + 0.03)),
                    mathutils.Vector((0.0, 0.0, -1.0)),
                    max((boot_top_z - boot_sole_z) + 0.06, 0.28),
                )
                if (
                    dn_loc is not None
                    and dn_fidx is not None
                    and float(boot_fn[dn_fidx, 2]) > 0.15
                    and float(dn_loc.z) >= boot_sole_z + 0.008
                    and (pz_eff - float(dn_loc.z)) <= 0.120
                ):
                    max_allowed_z = float(dn_loc.z) - max(margin_shell, 0.0035)
                    if pz_eff > max_allowed_z:
                        tuck[vi, 2] = max_allowed_z - p[2]
                        clamped_down[vi] = True

    tuck_sm = _laplacian_smooth_welded(pts.astype(np.float32), tris, tuck.astype(np.float32), iterations=2, alpha=0.30).astype(np.float64)
    need_more = np.linalg.norm(tuck_sm, axis=1) < np.linalg.norm(tuck, axis=1)
    tuck_sm[need_more] = tuck[need_more]
    need_up = (tuck_sm[:, 2] < tuck[:, 2]) & (~clamped_down)
    tuck_sm[need_up, 2] = tuck[need_up, 2]
    if np.any(clamped_down):
        tuck_sm[clamped_down, 2] = np.minimum(tuck_sm[clamped_down, 2], tuck[clamped_down, 2])
    # Final post-smooth closed-boot containment:
    # 1) When embedded `feetShape` (`ref_bvh`) exists inside a closed boot, project any foot/tights
    #    vertex outside `feetShape` smoothly back onto `feetShape + ref_margin` below the ankle collar.
    #    Because `feetShape` is watertight, single-sided, and transformed identically to the boot,
    #    this mathematically eliminates outer-sidewall bulges, vamp hover shelves, and toe spikes.
    n_ref_clamped = 0
    if is_closed_boot and ref_bvh is not None and ref_sv is not None and ref_rf is not None and ref_sn is not None:
        z_clamp_hi = min(boot_top_z - 0.022, float(ref_sv[:, 2].max()) - 0.015)
        z_clamp_full = z_clamp_hi - 0.032
        for vi in idx_side:
            p = pts[vi]
            pe = p + tuck_sm[vi]
            z_check = min(float(p[2]), float(pe[2]))
            is_forefoot_v = (bool(foot_mask[vi]) and float(pe[1]) > y_ank_shoe + 0.015) or (
                float(pe[1]) > y_ank_shoe + 0.042 and float(pe[2]) < boot_top_z - 0.015
            )
            if (not is_forefoot_v) and z_check >= z_clamp_hi:
                continue
            if float(pe[2]) >= boot_top_z - 0.015:
                continue
            pe_v = mathutils.Vector((float(pe[0]), float(pe[1]), float(pe[2])))
            n_loc, _nn, n_idx, _nd = ref_bvh.find_nearest(pe_v, 0.30)
            if n_loc is None or n_idx is None:
                continue
            rt = ref_rf[n_idx]
            rn = _barycentric_normal(
                n_loc,
                ref_sv[rt[0]], ref_sv[rt[1]], ref_sv[rt[2]],
                ref_sn[rt[0]], ref_sn[rt[1]], ref_sn[rt[2]],
            ).astype(np.float64)
            loc_np = np.array([float(n_loc.x), float(n_loc.y), float(n_loc.z)], dtype=np.float64)
            sd = float(np.dot(pe - loc_np, rn))
            if sd > ref_margin:
                if is_forefoot_v or z_check <= z_clamp_full:
                    w_f = 1.0
                else:
                    t_f = float(np.clip((z_check - z_clamp_full) / max(z_clamp_hi - z_clamp_full, 0.015), 0.0, 1.0))
                    w_f = 1.0 - (t_f * t_f * (3.0 - 2.0 * t_f))
                if w_f > 1e-4:
                    target = loc_np + rn * ref_margin
                    tuck_sm[vi] += w_f * (target - pe)
                    n_ref_clamped += 1
    elif is_closed_boot:
        for vi in idx_side:
            p = pts[vi]
            if p[2] >= boot_top_z - 0.022:
                continue
            if p[1] + tuck_sm[vi, 1] > y_shoe_front_max - 0.012:
                tuck_sm[vi, 1] = (y_shoe_front_max - 0.012) - p[1]
            px_eff = float(p[0] + tuck_sm[vi, 0])
            py_eff = float(p[1] + tuck_sm[vi, 1])
            pz_eff = float(p[2] + tuck_sm[vi, 2])
            if py_eff <= y_ank_shoe + 0.015:
                continue
            dn_loc, _dnn, dn_fidx, _dnd = boot_bvh.ray_cast(
                mathutils.Vector((px_eff, py_eff, boot_top_z + 0.03)),
                mathutils.Vector((0.0, 0.0, -1.0)),
                max((boot_top_z - boot_sole_z) + 0.06, 0.28),
            )
            if (
                dn_loc is not None
                and dn_fidx is not None
                and float(boot_fn[dn_fidx, 2]) > 0.15
                and float(dn_loc.z) >= boot_sole_z + 0.008
                and (pz_eff - float(dn_loc.z)) <= 0.120
            ):
                max_allowed_z = float(dn_loc.z) - max(margin_shell, 0.0035)
                if pz_eff > max_allowed_z:
                    tuck_sm[vi, 2] = max_allowed_z - p[2]
    if logs is not None and diag_tag is not None:
        post_s = pts[idx_side] + tuck_sm[idx_side]
        low_m = pts[idx_side, 2] < boot_top_z
        pre_z_s = f"[{float(pts[idx_side[low_m], 2].min())*1000:.1f},{float(pts[idx_side[low_m], 2].max())*1000:.1f}]" if np.any(low_m) else "[]"
        post_z_s = f"[{float(post_s[low_m, 2].min())*1000:.1f},{float(post_s[low_m, 2].max())*1000:.1f}]" if np.any(low_m) else "[]"
        ref_s = (
            f" ref_z=[{float(ref_sv[:, 2].min())*1000:.1f},{float(ref_sv[:, 2].max())*1000:.1f}]mm"
            if ref_sv is not None and len(ref_sv) > 0
            else ""
        )
        logs.append(
            f"{diag_tag}: boot_z=[{boot_sole_z*1000:.1f},{boot_top_z*1000:.1f}]mm{ref_s} "
            f"A_z={float(params['A_cur'][2])*1000:.1f}mm pre_z={pre_z_s}mm post_z={post_z_s}mm ref_clamped={n_ref_clamped}"
        )
    return tuck_sm


def _pose_leg_cover_unit_into_boots(
    g_obj: bpy.types.Object,
    g_world: np.ndarray,
    g_faces: np.ndarray,
    g_mask: np.ndarray,
    side_params: dict[bool, dict[str, Any]],
    logs: list[str] | None = None,
) -> tuple[np.ndarray, bool]:
    """Pose a leg-covering garment (tights/stockings) with the exact same per-side foot pose field
    as the native bare feet, then contain any vertices below the boot collar cleanly inside `boot_bvh`.
    """
    v_new = g_world.astype(np.float64).copy()
    moved = False

    for is_left, params in side_params.items():
        s_pref = str(params["s_pref"])
        side_sel = ((v_new[:, 0] < 0.0) if is_left else (v_new[:, 0] >= 0.0)) & g_mask
        idx_side = np.nonzero(side_sel)[0]
        if len(idx_side) == 0:
            continue

        w_foot_all = _vg_weights_for_obj(g_obj, {f"{s_pref}_foot"})
        w_ball_all = _vg_weights_for_obj(g_obj, {f"{s_pref}_ball", f"{s_pref}_toe"})
        wf_s = np.clip(w_foot_all[idx_side] + w_ball_all[idx_side], 0.0, 1.0)
        wb_s = np.clip(w_ball_all[idx_side], 0.0, 1.0)
        if float(wf_s.max()) < 0.05:
            # Geometric fallback if garment did not inherit foot vertex groups
            z_s = v_new[idx_side, 2]
            y_s = v_new[idx_side, 1]
            wf_s = 1.0 - _smoothstep01((z_s - (float(params["boot_sole_z"]) + 0.085)) / 0.065)
            wb_s = wf_s * _smoothstep01((y_s - float(params["B_cur"][1]) + 0.015) / 0.030)

        p_side = v_new[idx_side].copy()
        v_new[idx_side] = _eval_foot_pose_field(p_side, wf_s, wb_s, params)

        foot_mask_full = np.zeros(len(v_new), dtype=bool)
        foot_mask_full[idx_side] = wf_s > 0.20
        is_closed_boot = bool(params["is_closed_boot"])
        tuck_sm = _contain_side_mesh_inside_boot(
            v_new,
            g_faces,
            idx_side,
            foot_mask_full,
            params,
            margin_shell=0.0030 if is_closed_boot else 0.0018,
            probe_out=0.025,
            probe_in=0.045 if is_closed_boot else 0.015,
            cover_bvh=None,
            cover_fn=None,
            ref_margin=0.0005,
            logs=logs,
            diag_tag=f"tights-fit[{s_pref}]",
        )
        v_new[idx_side] += tuck_sm[idx_side]
        moved = True

    return v_new, moved


def _pose_hd2_bare_feet_into_boots(
    obj: bpy.types.Object,
    boot_verts: np.ndarray,
    boot_faces: np.ndarray,
    ref_foot_verts: np.ndarray | None,
    ref_foot_faces: np.ndarray | None,
    leg_cover_verts: np.ndarray | None = None,
    leg_cover_faces: np.ndarray | None = None,
    side_params: dict[bool, dict[str, Any]] | None = None,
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

    if side_params is None:
        side_params = _compute_side_foot_pose_params(obj, boot_verts, boot_faces, ref_foot_verts, ref_foot_faces)
    if not side_params:
        return 0

    pts = np.array([list(mw @ v.co) for v in mesh.vertices], dtype=np.float64)
    tris = np.array([list(p.vertices) for p in mesh.polygons if len(p.vertices) == 3], dtype=np.int32)
    deformed_count = 0

    for is_left, params in side_params.items():
        s_pref = str(params["s_pref"])
        side_v_mask = (pts[:, 0] < 0.0) if is_left else (pts[:, 0] >= 0.0)
        if int(np.count_nonzero(side_v_mask & (pts[:, 2] < 0.25))) < 30:
            continue

        w_foot = _vg_weights_for_obj(obj, {f"{s_pref}_foot"})
        w_ball = _vg_weights_for_obj(obj, {f"{s_pref}_ball", f"{s_pref}_toe"})
        w_all_foot = np.clip(w_foot + w_ball, 0.0, 1.0)
        foot_mask = side_v_mask & (w_all_foot > 0.20)
        if int(np.count_nonzero(foot_mask)) < 20:
            continue

        idx_side = np.nonzero(side_v_mask)[0]
        p_side = pts[idx_side].copy()
        wf_s = w_all_foot[idx_side]
        wb_s = np.clip(w_ball[idx_side], 0.0, 1.0)
        pts[idx_side] = _eval_foot_pose_field(p_side, wf_s, wb_s, params)

        ref_bvh = params["ref_bvh"]
        ref_sv = params["ref_sv"]
        ref_rf = params["ref_rf"]
        ref_sn = params["ref_sn"]
        is_closed_boot = bool(params["is_closed_boot"])

        # Gentle shoe-last conform on heel/arch (and toes when inside a closed toe box; peep-toe toes stay untouched!).
        # For closed boots, cap Z at `boot_sole_z + 0.125 m` so `feetShape` never pulls bare shin through a front V-collar.
        boot_sole_z = float(params["boot_sole_z"])
        if ref_bvh is not None and ref_sv is not None and ref_rf is not None and ref_sn is not None:
            cur_nrms = _compute_smooth_vertex_normals(pts.astype(np.float32), tris).astype(np.float64)
            last_disp = np.zeros_like(pts)
            z_ref_max = boot_sole_z + (0.125 if is_closed_boot else 0.20)
            for vi in idx_side:
                if pts[vi, 2] > z_ref_max:
                    continue
                if (not is_closed_boot) and w_ball[vi] > 0.35:
                    # Do NOT squish individual exposed toes/toenails onto merged `feetShape` toe block!
                    continue
                pv = mathutils.Vector((float(pts[vi, 0]), float(pts[vi, 1]), float(pts[vi, 2])))
                n_loc, _nn, n_idx, _nd = ref_bvh.find_nearest(pv, 0.025)
                if n_loc is not None and n_idx is not None:
                    rt = ref_rf[n_idx]
                    rn = _barycentric_normal(n_loc, ref_sv[rt[0]], ref_sv[rt[1]], ref_sv[rt[2]], ref_sn[rt[0]], ref_sn[rt[1]], ref_sn[rt[2]]).astype(np.float64)
                    if float(np.dot(rn, cur_nrms[vi])) > 0.35:
                        dv = np.array([n_loc.x - pts[vi, 0], n_loc.y - pts[vi, 1], n_loc.z - pts[vi, 2]], dtype=np.float64)
                        gain = 0.55 if (is_closed_boot and w_ball[vi] > 0.35) else 0.45
                        last_disp[vi] = gain * float(np.dot(dv, rn)) * rn
            last_disp = _laplacian_smooth_welded(pts.astype(np.float32), tris, last_disp.astype(np.float32), iterations=4, alpha=0.45).astype(np.float64)
            pts[idx_side] += last_disp[idx_side]

        # Build post-pose leg-covering garment BVH on this side so base skin stays cleanly inside tights/stockings
        cover_bvh: BVHTree | None = None
        cover_fn: np.ndarray | None = None
        if leg_cover_verts is not None and leg_cover_faces is not None and len(leg_cover_verts) > 10:
            c_side_v = (leg_cover_verts[:, 0] < 0.0) if is_left else (leg_cover_verts[:, 0] >= 0.0)
            c_f_m = c_side_v[leg_cover_faces[:, 0]] & c_side_v[leg_cover_faces[:, 1]] & c_side_v[leg_cover_faces[:, 2]]
            if np.any(c_f_m):
                c_sub_f = leg_cover_faces[c_f_m]
                c_uv, c_rem = np.unique(c_sub_f, return_inverse=True)
                c_rem = c_rem.reshape((-1, 3))
                c_sv = leg_cover_verts[c_uv].astype(np.float64)
                cover_bvh = BVHTree.FromPolygons(c_sv.tolist(), c_rem.tolist(), all_triangles=True)
                cv0, cv1, cv2 = c_sv[c_rem[:, 0]], c_sv[c_rem[:, 1]], c_sv[c_rem[:, 2]]
                cfn_raw = np.cross(cv1 - cv0, cv2 - cv0)
                cfn_len = np.linalg.norm(cfn_raw, axis=1, keepdims=True)
                cover_fn = np.where(cfn_len > 1e-12, cfn_raw / np.maximum(cfn_len, 1e-12), 0.0)

        tuck_sm = _contain_side_mesh_inside_boot(
            pts,
            tris,
            idx_side,
            foot_mask,
            params,
            margin_shell=0.0045 if is_closed_boot else 0.0020,
            probe_out=0.025,
            probe_in=0.045 if is_closed_boot else 0.012,
            cover_bvh=cover_bvh,
            cover_fn=cover_fn,
            cover_margin=0.0030,
            ref_margin=-0.0020,
        )
        pts[idx_side] += tuck_sm[idx_side]

        # Post-smooth tights/stockings containment verification pass: catch any remaining bare-skin sliver
        # around the ankle / front V-collar that smoothed out past the tights surface.
        if cover_bvh is not None and cover_fn is not None:
            post_nrms = _compute_smooth_vertex_normals(pts.astype(np.float32), tris).astype(np.float64)
            cov_fix = np.zeros_like(pts)
            n_cov_fix = 0
            for vi in idx_side:
                pz = float(pts[vi, 2])
                if pz < boot_sole_z + 0.08 or pz > boot_sole_z + 0.44:
                    continue
                nv = post_nrms[vi]
                p_v = mathutils.Vector((float(pts[vi, 0]), float(pts[vi, 1]), pz))
                n_v_vec = mathutils.Vector((float(nv[0]), float(nv[1]), float(nv[2])))
                c_loc, _cn, c_fidx, c_dist = cover_bvh.ray_cast(p_v + n_v_vec * 0.025, -n_v_vec, 0.067)
                if c_loc is not None and c_fidx is not None and float(np.dot(cover_fn[c_fidx], nv)) > 0.20:
                    c_out = float(c_dist) - 0.025
                    if c_out > -0.0026:
                        cov_fix[vi] = -nv * (c_out + 0.0032)
                        n_cov_fix += 1
            if n_cov_fix > 0:
                cov_fix_sm = _laplacian_smooth_welded(
                    pts.astype(np.float32), tris, cov_fix.astype(np.float32), iterations=1, alpha=0.25,
                ).astype(np.float64)
                keep_raw = np.linalg.norm(cov_fix_sm, axis=1) < np.linalg.norm(cov_fix, axis=1)
                cov_fix_sm[keep_raw] = cov_fix[keep_raw]
                pts[idx_side] += cov_fix_sm[idx_side]

        deformed_count += int(np.count_nonzero(foot_mask))

    # Write deformed vertices & updated smooth normals back to Blender MESH in local object space
    final_nrms_w = _compute_smooth_vertex_normals(pts.astype(np.float32), tris)
    mw_inv_np = np.array(mw_inv, dtype=np.float64)
    loc_pts_arr = (pts @ mw_inv_np[:3, :3].T + mw_inv_np[:3, 3]).astype(np.float32)
    mesh.vertices.foreach_set("co", np.ascontiguousarray(loc_pts_arr).ravel())
    mesh.update()
    rot_inv_np = np.array(rot_inv, dtype=np.float64)
    loc_nrms_arr = final_nrms_w.astype(np.float64) @ rot_inv_np.T
    ln_n = np.linalg.norm(loc_nrms_arr, axis=1, keepdims=True)
    loc_nrms_arr = np.where(ln_n > 1e-9, loc_nrms_arr / np.maximum(ln_n, 1e-9), 0.0).astype(np.float32)
    mesh.shade_smooth()
    mesh.normals_split_custom_set_from_vertices(loc_nrms_arr.tolist())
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

    # 1. Load only visual body Units actually needed for extraction, templates, or bare-foot posing!
    extract_uids: list[int] = [int(x, 16) if isinstance(x, str) else int(x) for x in job["extract_body_unit_ids"]]
    all_visual_body_uids: list[int] = [int(x, 16) if isinstance(x, str) else int(x) for x in job["all_visual_body_unit_ids"]]
    template_uids = {k: (int(v, 16) if isinstance(v, str) else int(v)) for k, v in job["template_units"].items()}
    foot_uids_early: list[int] = [int(x, 16) if isinstance(x, str) else int(x) for x in job.get("foot_bearing_unit_ids", [])]
    needed_load_uids = list(dict.fromkeys(extract_uids + list(template_uids.values()) + foot_uids_early))

    loaded_objs_by_uid: dict[int, list[bpy.types.Object]] = {}
    armature_by_uid: dict[int, bpy.types.Object] = {}

    for uid in needed_load_uids:
        if uid not in unit_dict:
            continue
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

    # Output staging / bookkeeping is declared up here because the hand-conform pass below already
    # rewrites (and must save) body Units before the outfit fit runs.
    heel_follow_logs: list[str] = []
    modified_units: dict[str, dict[str, str]] = {}
    out_unit_dir = Path(job["work_dir"]) / "blender_units"
    out_unit_dir.mkdir(parents=True, exist_ok=True)
    trimmed_body_preview: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    bundle = np.load(job["input_bundle_npz"], allow_pickle=False)

    # Measure actual HD2 Helmet face chin/nose/eye landmarks (read-only) so face-level masks align cleanly
    hd2_face_chin_z: float | None = None
    hd2_face_nose_y: float | None = None
    hd2_face_eye_bot_z: float | None = None
    helmet_uids_probe: list[int] = [int(x, 16) if isinstance(x, str) else int(x) for x in job.get("helmet_unit_ids", [])]
    for h_uid in helmet_uids_probe:
        if h_uid not in unit_dict:
            continue
        before_h = set(bpy.data.objects)
        try:
            unit_dict[h_uid].Load(False, True, True)
            created_h = [o for o in bpy.data.objects if o not in before_h]
            for obj_h in created_h:
                if obj_h.type != "MESH" or obj_h.get("BoneInfoIndex") != 0:
                    continue
                mw_h = obj_h.matrix_world
                m_h = obj_h.data
                pts_h = np.array([list(mw_h @ v.co) for v in m_h.vertices], dtype=np.float32)
                if len(pts_h) == 0:
                    continue
                # Inspect per-material-index vertex clouds to isolate face skin & eyes from full-length hair
                by_mi: dict[int, set[int]] = {}
                for poly in m_h.polygons:
                    s_vi = by_mi.setdefault(int(poly.material_index), set())
                    for vi in poly.vertices:
                        s_vi.add(int(vi))
                best_face_pts: np.ndarray | None = None
                for _mi_k, vis_set in by_mi.items():
                    if len(vis_set) < 500:
                        continue
                    sub_p = pts_h[sorted(vis_set)]
                    z_mn, z_mx = float(sub_p[:, 2].min()), float(sub_p[:, 2].max())
                    x_span = float(max(abs(sub_p[:, 0].min()), abs(sub_p[:, 0].max())))
                    if 1.46 <= z_mn <= 1.72 and z_mx <= 1.98 and x_span <= 0.165:
                        if best_face_pts is None or len(sub_p) > len(best_face_pts):
                            best_face_pts = sub_p
                if best_face_pts is not None:
                    cz = float(np.percentile(best_face_pts[:, 2], 1))
                    hd2_face_chin_z = cz
                    nose_sl = best_face_pts[
                        (np.abs(best_face_pts[:, 0]) < 0.030)
                        & (best_face_pts[:, 2] >= cz + 0.030)
                        & (best_face_pts[:, 2] <= cz + 0.110)
                    ]
                    if len(nose_sl) >= 4:
                        hd2_face_nose_y = float(np.percentile(nose_sl[:, 1], 98))
                    # Detect symmetric front eye submeshes (iris/cornea/eyeball) so masks never cover eyes
                    eye_cands: list[float] = []
                    for _mi_k, vis_set in by_mi.items():
                        if not (40 <= len(vis_set) <= 1500):
                            continue
                        sub_p = pts_h[sorted(vis_set)]
                        z_mn, z_mx = float(sub_p[:, 2].min()), float(sub_p[:, 2].max())
                        y_mn = float(sub_p[:, 1].min())
                        x_span = float(max(abs(sub_p[:, 0].min()), abs(sub_p[:, 0].max())))
                        if (cz + 0.055) <= z_mn <= (cz + 0.125) and (z_mx - z_mn) <= 0.065 and y_mn > 0.040 and x_span <= 0.085:
                            eye_cands.append(z_mn)
                    if eye_cands:
                        hd2_face_eye_bot_z = float(min(eye_cands))
                    break
        except Exception:
            pass
        finally:
            for o_rm in [o for o in bpy.data.objects if o not in before_h]:
                bpy.data.objects.remove(o_rm, do_unlink=True)
        if hd2_face_chin_z is not None:
            break

    # Save extracted HD2 body snapshot for diagnostics / preview
    extracted_npz = Path(job["work_dir"]) / "_extracted_hd2_body.npz"
    np.savez_compressed(extracted_npz, verts=hd2_verts, faces=hd2_faces, normals=hd2_normals, regs=hd2_regs)

    # Build only donor weight-transfer meshes actually referenced by outfit_groups!
    needed_donor_regs = {int(grp.get("dominant_region", -1)) for grp in job["outfit_groups"]}
    donor_by_reg: dict[int, bpy.types.Object] = {}
    donor_all = _create_donor_body_object("HD2_Donor_All", extract_mesh_objs, None) if (-1 in needed_donor_regs or any(r not in (REG_TORSO, REG_L_ARM, REG_R_ARM, REG_L_LEG, REG_R_LEG) for r in needed_donor_regs)) else None
    reg_donor_defs = {
        REG_TORSO: ("HD2_Donor_Torso", {REG_TORSO}),
        REG_L_ARM: ("HD2_Donor_LArm", {REG_L_ARM, REG_TORSO}),
        REG_R_ARM: ("HD2_Donor_RArm", {REG_R_ARM, REG_TORSO}),
        REG_L_LEG: ("HD2_Donor_LLeg", {REG_L_LEG, REG_TORSO}),
        REG_R_LEG: ("HD2_Donor_RLeg", {REG_R_LEG, REG_TORSO}),
    }
    for r_id, (d_name, d_set) in reg_donor_defs.items():
        if r_id in needed_donor_regs:
            donor_by_reg[r_id] = _create_donor_body_object(d_name, extract_mesh_objs, d_set)
    if donor_all is None:
        donor_all = next(iter(donor_by_reg.values())) if donor_by_reg else _create_donor_body_object("HD2_Donor_All", extract_mesh_objs, None)

    # 2. Build region BVHs & Sky_Ref_Body -> HD2_Body smooth cage delta
    region_bvhs = _build_region_bvhs(hd2_verts, hd2_faces, hd2_normals, hd2_regs)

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
    boot_trim_z = 0.125 if has_boots else 0.0

    raw_ref_foot_v = bundle["boot_foot_verts"].astype(np.float32) if "boot_foot_verts" in bundle else None
    raw_ref_foot_f = bundle["boot_foot_faces"].astype(np.int32) if "boot_foot_faces" in bundle else None
    aligned_ref_foot_v: np.ndarray | None = raw_ref_foot_v
    fitted_boot_v_list: list[np.ndarray] = []
    fitted_boot_f_list: list[np.ndarray] = []
    fitted_boot_v_off = 0
    fitted_leg_cover_v_list: list[np.ndarray] = []
    fitted_leg_cover_f_list: list[np.ndarray] = []
    fitted_leg_cover_v_off = 0
    leg_cover_units: list[tuple[int, object, object, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, str]] = []
    trimmed_leg_faces_total = 0

    # 4. Fit, weight-transfer, and serialize each Skyrim outfit group into spare HD2 Unit slots!
    fit_strength = float(job.get("surface_fit_strength", 1.0))
    clearance_m = float(job.get("clearance_mm", 3.2)) * 0.001
    breast_attach_out_deg = float(job.get("breast_attach_out_deg", 0.0))
    breast_attach_down_deg = float(job.get("breast_attach_down_deg", 0.0))
    breast_attach_protrusion_mm = float(job.get("breast_attach_protrusion_mm", 8.0))
    strap_shift_m = float(job.get("hand_strap_shift_mm", 0.0)) * 0.001

    fitted_preview_parts: list[tuple[str, np.ndarray, np.ndarray]] = []
    group_reports: list[dict] = []
    hand_push_total = 0
    hand_shift_total = 0

    for grp_idx, grp in enumerate(job["outfit_groups"]):
        g_name = grp["name"]
        group_hand_push = 0
        group_hand_shift = 0
        prefix = f"g{grp_idx}_"
        verts = bundle[prefix + "verts"].astype(np.float32)
        faces = bundle[prefix + "faces"].astype(np.int32)
        uvs = bundle[prefix + "uvs"].astype(np.float32)
        regs = bundle[prefix + "regs"].astype(np.int32)
        mat_idx = bundle[prefix + "mat_idx"].astype(np.int32)
        head_w = bundle[prefix + "head_w"].astype(np.float32) if (prefix + "head_w") in bundle else np.zeros(len(verts), dtype=np.float32)
        phys_tag = bundle[prefix + "phys_tag"].astype(np.int32) if (prefix + "phys_tag") in bundle else np.zeros(len(verts), dtype=np.int32)
        is_boot_v = bundle[prefix + "is_boot_v"].astype(bool) if (prefix + "is_boot_v") in bundle else None
        is_hand_skin_v = bundle[prefix + "is_hand_skin_v"].astype(bool) if (prefix + "is_hand_skin_v") in bundle else None
        mat_ids_u64 = [int(x) for x in grp["mat_ids_u64"]]
        is_boot = bool(grp.get("is_boot", False))
        is_loose_garment = bool(grp.get("is_loose_garment", False))
        dom_reg = int(grp.get("dominant_region", -1))

        if is_boot:
            verts, aligned_ref_foot_v = _align_boot_coaxially_to_hd2_legs(
                verts, raw_ref_foot_v, hd2_verts, hd2_regs,
                boot_vert_mask=is_boot_v,
                logs=heel_follow_logs,
            )

        # Fit outfit geometry onto extracted HD2 base body
        fitted_v, n_pushed, grp_rigid_capsules = _fit_outfit_mesh_to_hd2_body(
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
            is_loose_garment=is_loose_garment,
            hd2_face_chin_z=hd2_face_chin_z,
            hd2_face_nose_y=hd2_face_nose_y,
            hd2_face_eye_bot_z=hd2_face_eye_bot_z,
            is_boot_v=is_boot_v,
            breast_attach_out_deg=breast_attach_out_deg,
            breast_attach_down_deg=breast_attach_down_deg,
            breast_attach_protrusion_mm=breast_attach_protrusion_mm,
            logs=heel_follow_logs,
        )
        # Pull the outfit's embedded bare hands out of the exported Unit: the base body already
        # supplies the hands (see `body_cull.is_hand_skin_shape`), and exporting this copy put two
        # hands on one wrist.
        if is_hand_skin_v is not None:
            hl_f = is_hand_skin_v[faces[:, 0]] & is_hand_skin_v[faces[:, 1]] & is_hand_skin_v[faces[:, 2]]
            if np.any(hl_f):
                keep_f = ~hl_f
                faces = faces[keep_f]
                mat_idx = mat_idx[keep_f]
                used_keep = np.unique(faces)
                remap_keep = np.full(len(fitted_v), -1, dtype=np.int64)
                remap_keep[used_keep] = np.arange(len(used_keep), dtype=np.int64)
                fitted_v = fitted_v[used_keep]
                faces = remap_keep[faces].astype(np.int32)
                uvs = uvs[used_keep]
                regs = regs[used_keep]
                head_w = head_w[used_keep]
                phys_tag = phys_tag[used_keep]
                if is_boot_v is not None:
                    is_boot_v = is_boot_v[used_keep]

        # Lift the hand-region garment (glove back-of-hand strap) onto the base hand: it is authored
        # sunk into the Skyrim hand, and Pass 2A's normal/tangent guards skip it there.
        if not is_boot:
            global_pack = region_bvhs.get(-1)
            if global_pack is not None:
                fitted_v, n_reseat = _lift_glove_off_hand(
                    fitted_v, faces, global_pack[1], global_pack[0],
                )
                if n_reseat:
                    group_hand_push += n_reseat

        if is_boot:
            if is_boot_v is not None:
                bm_f = is_boot_v[faces[:, 0]] & is_boot_v[faces[:, 1]] & is_boot_v[faces[:, 2]]
                if np.any(bm_f):
                    fitted_boot_v_list.append(fitted_v.copy())
                    fitted_boot_f_list.append(faces[bm_f].copy() + fitted_boot_v_off)
                    fitted_boot_v_off += len(fitted_v)
            else:
                fitted_boot_v_list.append(fitted_v.copy())
                fitted_boot_f_list.append(faces.copy() + fitted_boot_v_off)
                fitted_boot_v_off += len(fitted_v)
        # Collect non-tail leg garments below thigh (e.g. stockings) so closed-boot shin blend stays inside them
        leg_cov_v_m = (
            (fitted_v[:, 2] < 0.55)
            & (phys_tag != 4)
            & (phys_tag != 7)
            & ((regs == REG_L_LEG) | (regs == REG_R_LEG))
        )
        leg_cov_f_m = leg_cov_v_m[faces[:, 0]] & leg_cov_v_m[faces[:, 1]] & leg_cov_v_m[faces[:, 2]]
        has_leg_cover = bool(np.any(leg_cov_f_m))
        # Heel-follow mask: leg-covering garment vertices only. Boot shells are excluded because the foot
        # pose already places the native foot inside them — displacing the shell would shear the shoe.
        _boot_v = is_boot_v.astype(bool) if is_boot_v is not None else np.zeros(len(fitted_v), dtype=bool)
        follow_v_m = leg_cov_v_m & ~_boot_v
        if has_leg_cover:
            fitted_leg_cover_v_list.append(fitted_v.copy())
            fitted_leg_cover_f_list.append(faces[leg_cov_f_m].copy() + fitted_leg_cover_v_off)
            fitted_leg_cover_v_off += len(fitted_v)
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
            mw_inv_np = np.array(mw_inv, dtype=np.float64)
            rot_inv_np = np.array(rot_inv, dtype=np.float64)
            loc_pts = (fitted_v.astype(np.float64) @ mw_inv_np[:3, :3].T + mw_inv_np[:3, 3]).astype(np.float32)
            loc_nrms_64 = fitted_n.astype(np.float64) @ rot_inv_np.T
            ln_n = np.linalg.norm(loc_nrms_64, axis=1, keepdims=True)
            loc_nrms = np.where(ln_n > 1e-9, loc_nrms_64 / np.maximum(ln_n, 1e-9), 0.0).astype(np.float32)

            m_name = f"Outfit_{g_name}_{target_uid:x}"
            bl_mesh = bpy.data.meshes.new(m_name + "_data")
            bl_mesh.from_pydata(loc_pts.tolist(), [], faces.tolist())
            bl_mesh.update()

            for mat_b in bl_mats:
                bl_mesh.materials.append(mat_b)
            bl_mesh.polygons.foreach_set("material_index", mat_idx.astype(np.int32))
            bl_mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))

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
            # free-hanging front jacket straps/tapes (chest, NOT thighs!), rigid breast devices (chest, NOT spine/shoulder!),
            # tails / pelvic attachments (hips, NOT thighs/sockets!), and back/pelvis wings (hips/chest, NOT elbows/arms!).
            rigid_head_vis = np.flatnonzero(head_w >= 0.85).tolist()
            blend_head_vis = np.flatnonzero((head_w > 0.05) & (head_w < 0.85)).tolist()
            tape_vis = np.flatnonzero(((phys_tag == 3) | (phys_tag == 6)) & (head_w <= 0.05)).tolist()
            tail_vis = np.flatnonzero(((phys_tag == 4) | (phys_tag == 7)) & (head_w <= 0.05)).tolist()
            wing_vis = np.flatnonzero((phys_tag == 8) & (head_w <= 0.05)).tolist()
            override_all_vis = rigid_head_vis + blend_head_vis + tape_vis + tail_vis + wing_vis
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
                if wing_vis:
                    wing_bone = "hips" if float(np.median(fitted_v[wing_vis, 2])) < 1.15 else "chest"
                    _ensure_vg(wing_bone).add(wing_vis, 1.0, 'REPLACE')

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
            out_obj["HD2_FAST_MESH"] = 1

            # Serialize via HD2SDK-CommunityEdition into target_uid!
            dest_ent = sdk.Global_TocManager.AddEntryToPatchID(tmpl_ent, target_uid, copy_loaded=False)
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
            modified_units[hex_id] = {
                "toc": str(t_file),
                "gpu": str(g_file),
                "role": f"outfit:{g_name}",
                "rigid_breast_capsules": grp_rigid_capsules,
            }

            if has_leg_cover and bool(np.any(follow_v_m)):
                # Keep alive: Step 5 poses both the leg-cover garment and the native bare feet with the
                # exact same per-side dual-hinge + ankle field so tights stay inside the boot and welded to the shin.
                leg_cover_units.append((
                    target_uid,
                    out_obj,
                    dest_ent,
                    mw_inv_np.copy(),
                    rot_inv_np.copy(),
                    fitted_v.copy(),
                    faces.copy(),
                    follow_v_m.copy(),
                    len(fitted_preview_parts) - 1,
                    g_name,
                ))
            else:
                bpy.data.objects.remove(out_obj, do_unlink=True)

        hand_push_total += group_hand_push
        hand_shift_total += group_hand_shift
        group_reports.append({
            "name": g_name,
            "vertices": int(len(fitted_v)),
            "triangles": int(len(faces)),
            "anti_clip_pushed_vertices": int(n_pushed),
            "hand_anti_clip_pushed_vertices": int(group_hand_push),
            "hand_strap_shifted_vertices": int(group_hand_shift),
            "targets": [t["unit_id"] for t in grp["targets"]],
        })

    # 5. Pose & conform leg-covering garments + base mod's native bare feet into high-heel/cutout boots
    #    WITHOUT deleting foot triangles!
    fitted_boot_v_all = np.vstack(fitted_boot_v_list) if fitted_boot_v_list else None
    fitted_boot_f_all = np.vstack(fitted_boot_f_list) if fitted_boot_f_list else None
    fitted_leg_cover_v_all = np.vstack(fitted_leg_cover_v_list) if fitted_leg_cover_v_list else None
    fitted_leg_cover_f_all = np.vstack(fitted_leg_cover_f_list) if fitted_leg_cover_f_list else None
    if has_boots and job.get("trim_feet_for_boots", True) and fitted_boot_v_all is not None and fitted_boot_f_all is not None:
        foot_uids = [int(x, 16) if isinstance(x, str) else int(x) for x in job.get("foot_bearing_unit_ids", [])]

        # Compute canonical per-side foot pose parameters ONCE per side from the primary foot-bearing
        # base unit(s) (preferring `extract_uids`). Supports both shared L+R body units (e.g. DarkDreamDesire)
        # and split per-leg units while still avoiding Slim+Stocky duplicates!
        primary_foot_objs: list[Any] = []
        ordered_foot_uids = [u for u in foot_uids if u in extract_uids] + [u for u in foot_uids if u not in extract_uids]
        side_params: dict[bool, dict[str, Any]] = {}
        for f_uid in ordered_foot_uids:
            objs = loaded_objs_by_uid.get(f_uid, [])
            if not objs:
                continue
            cand = _compute_side_foot_pose_params(
                objs[0],
                fitted_boot_v_all,
                fitted_boot_f_all,
                aligned_ref_foot_v,
                raw_ref_foot_f,
                logs=heel_follow_logs,
            )
            added_any = False
            for s_key, s_val in cand.items():
                if s_key not in side_params:
                    side_params[s_key] = s_val
                    added_any = True
            if added_any:
                primary_foot_objs.append(objs[0])
            if True in side_params and False in side_params:
                break

        # Step 5A: Pose & boot-contain leg-covering garments (tights/stockings) FIRST so Step 5B can
        # contain the native base skin cleanly inside the POST-POSE tights as well as the boot shell!
        reposed_cov_v_list: list[np.ndarray] = []
        reposed_cov_f_list: list[np.ndarray] = []
        reposed_cov_v_off = 0
        seen_preview_idxs: set[int] = set()
        if side_params and leg_cover_units:
            opts_follow = settings.get_settings_dict()
            opts_follow["AutoLods"] = True
            moved_units_count = 0
            for (
                t_uid,
                g_obj,
                g_ent,
                g_mw_inv,
                g_rot_inv,
                g_world,
                g_faces,
                g_mask,
                g_prev_idx,
                g_prev_name,
            ) in leg_cover_units:
                v_new, moved = _pose_leg_cover_unit_into_boots(
                    g_obj,
                    g_world,
                    g_faces,
                    g_mask,
                    side_params,
                    logs=heel_follow_logs if (g_prev_idx not in seen_preview_idxs) else None,
                )
                if not moved:
                    bpy.data.objects.remove(g_obj, do_unlink=True)
                    continue
                moved_units_count += 1
                v_new_32 = v_new.astype(np.float32)
                new_nrms_w = _compute_smooth_vertex_normals(v_new_32, g_faces)
                loc_new = (v_new @ g_mw_inv[:3, :3].T + g_mw_inv[:3, 3]).astype(np.float32)
                loc_nrms_64 = new_nrms_w.astype(np.float64) @ g_rot_inv.T
                ln_n = np.linalg.norm(loc_nrms_64, axis=1, keepdims=True)
                loc_nrms = np.where(ln_n > 1e-9, loc_nrms_64 / np.maximum(ln_n, 1e-9), 0.0).astype(np.float32)

                g_obj.data.vertices.foreach_set("co", np.ascontiguousarray(loc_new).ravel())
                g_obj.data.update()
                g_obj.data.shade_smooth()
                g_obj.data.normals_split_custom_set_from_vertices(loc_nrms.tolist())

                bpy.ops.object.select_all(action='DESELECT')
                g_obj.select_set(True)
                bpy.context.view_layer.objects.active = g_obj
                model = sdk.GetObjectsMeshData(sdk.Global_TocManager, sdk.Global_BoneNames)
                for m_idx, m_data in model[str(t_uid)].items():
                    g_ent.LoadedData.RawMeshes[m_idx] = m_data
                g_ent.Save(BlenderOpts=opts_follow)
                follow_toc = _update_unit_culling_bounds(bytes(g_ent.TocData), loc_new, margin=0.45)
                hex_id = f"0x{t_uid:016x}"
                (out_unit_dir / f"{hex_id}.toc.bin").write_bytes(follow_toc)
                (out_unit_dir / f"{hex_id}.gpu.bin").write_bytes(bytes(g_ent.GpuData))
                if hex_id in modified_units:
                    modified_units[hex_id]["role"] = f"heel_follow:{modified_units[hex_id]['role']}"

                if g_prev_idx not in seen_preview_idxs:
                    seen_preview_idxs.add(g_prev_idx)
                    if 0 <= g_prev_idx < len(fitted_preview_parts):
                        fitted_preview_parts[g_prev_idx] = (g_prev_name, v_new_32.copy(), g_faces)
                    cov_f_m = g_mask[g_faces[:, 0]] & g_mask[g_faces[:, 1]] & g_mask[g_faces[:, 2]]
                    if np.any(cov_f_m):
                        reposed_cov_v_list.append(v_new_32.copy())
                        reposed_cov_f_list.append(g_faces[cov_f_m].copy() + reposed_cov_v_off)
                        reposed_cov_v_off += len(v_new_32)

                bpy.data.objects.remove(g_obj, do_unlink=True)
            if moved_units_count > 0:
                heel_follow_logs.append(
                    f"heel-follow: posed & boot-contained {moved_units_count} leg-cover unit(s) with unified per-side foot field"
                )
        else:
            for _item in leg_cover_units:
                bpy.data.objects.remove(_item[1], do_unlink=True)

        active_leg_cover_v = np.vstack(reposed_cov_v_list) if reposed_cov_v_list else fitted_leg_cover_v_all
        active_leg_cover_f = np.vstack(reposed_cov_f_list) if reposed_cov_f_list else fitted_leg_cover_f_all

        # Step 5B: Pose & contain all foot-bearing base body units using the exact same `side_params`
        # and the POST-POSE leg-cover BVH.
        primary_skin_v_list: list[np.ndarray] = []
        primary_skin_f_list: list[np.ndarray] = []
        primary_skin_v_off = 0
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
                leg_cover_verts=active_leg_cover_v,
                leg_cover_faces=active_leg_cover_f,
                side_params=side_params if side_params else None,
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
                    if obj in primary_foot_objs or not primary_foot_objs:
                        primary_skin_v_list.append(pts_after)
                        primary_skin_f_list.append(tris_after + primary_skin_v_off)
                        primary_skin_v_off += len(pts_after)

        # Step 5C: Quantitative ankle alignment, skin-exposure, and boot-protrusion diagnostics
        if side_params and primary_skin_v_list:
            sk_v = np.vstack(primary_skin_v_list)
            sk_f = np.vstack(primary_skin_f_list)
            sk_n = _compute_smooth_vertex_normals(sk_v, sk_f)
            if active_leg_cover_v is not None and active_leg_cover_f is not None and len(active_leg_cover_f) > 0:
                cov_bvh_diag = BVHTree.FromPolygons(active_leg_cover_v.tolist(), active_leg_cover_f.tolist(), all_triangles=True)
                cv0 = active_leg_cover_v[active_leg_cover_f[:, 0]]
                cv1 = active_leg_cover_v[active_leg_cover_f[:, 1]]
                cv2 = active_leg_cover_v[active_leg_cover_f[:, 2]]
                cfn_r = np.cross(cv1 - cv0, cv2 - cv0)
                cfn_l = np.linalg.norm(cfn_r, axis=1, keepdims=True)
                cov_fn_diag = np.where(cfn_l > 1e-12, cfn_r / np.maximum(cfn_l, 1e-12), 0.0)

                def _skin_outside_pct(z_lo_d: float, z_hi_d: float) -> float:
                    sel_d = np.nonzero((sk_v[:, 2] >= z_lo_d) & (sk_v[:, 2] <= z_hi_d))[0]
                    if len(sel_d) == 0:
                        return 0.0
                    n_out = 0
                    for vi_d in sel_d:
                        pv_d = mathutils.Vector((float(sk_v[vi_d, 0]), float(sk_v[vi_d, 1]), float(sk_v[vi_d, 2])))
                        nv_d = mathutils.Vector((float(sk_n[vi_d, 0]), float(sk_n[vi_d, 1]), float(sk_n[vi_d, 2])))
                        hl, _hn, hf, hd = cov_bvh_diag.ray_cast(pv_d + nv_d * 0.020, -nv_d, 0.055)
                        if hl is not None and hf is not None:
                            if float(np.dot(cov_fn_diag[hf], sk_n[vi_d])) > 0.25 and (float(hd) - 0.020) > 0.0005:
                                n_out += 1
                    return 100.0 * n_out / len(sel_d)

                sk_ank = sk_v[(sk_v[:, 2] >= 0.16) & (sk_v[:, 2] <= 0.24)]
                cov_ank = active_leg_cover_v[(active_leg_cover_v[:, 2] >= 0.16) & (active_leg_cover_v[:, 2] <= 0.24)]
                dy_ank_mm = (
                    (float(sk_ank[:, 1].mean()) - float(cov_ank[:, 1].mean())) * 1000.0
                    if (len(sk_ank) > 5 and len(cov_ank) > 5)
                    else 0.0
                )
                exp_hi = _skin_outside_pct(0.20, 0.42)
                exp_lo = _skin_outside_pct(0.12, 0.24)
                heel_follow_logs.append(
                    f"diag-ankle: dY={dy_ank_mm:+.2f}mm skin_out(0.20..0.42)={exp_hi:.2f}% skin_out(0.12..0.24)={exp_lo:.2f}%"
                )

            # Check remaining sole roll & foot/tights protrusion outside boot shell
            cov_n_diag = (
                _compute_smooth_vertex_normals(active_leg_cover_v, active_leg_cover_f)
                if (active_leg_cover_v is not None and active_leg_cover_f is not None and len(active_leg_cover_f) > 0)
                else None
            )
            for is_left_d, p_d in side_params.items():
                b_side_m = (fitted_boot_v_all[:, 0] < 0.0) if is_left_d else (fitted_boot_v_all[:, 0] >= 0.0)
                r_after = _estimate_forefoot_sole_roll_deg(fitted_boot_v_all[b_side_m])
                b_bvh_d = p_d["boot_bvh"]
                b_fn_d = p_d["boot_fn"]
                b_top_d = float(p_d["boot_top_z"])
                sk_s_idx = np.nonzero(((sk_v[:, 0] < 0.0) if is_left_d else (sk_v[:, 0] >= 0.0)) & (sk_v[:, 2] <= b_top_d - 0.010))[0]
                n_boot_out = 0
                for vi_d in sk_s_idx:
                    pv_d = mathutils.Vector((float(sk_v[vi_d, 0]), float(sk_v[vi_d, 1]), float(sk_v[vi_d, 2])))
                    nv_d = mathutils.Vector((float(sk_n[vi_d, 0]), float(sk_n[vi_d, 1]), float(sk_n[vi_d, 2])))
                    hl, _hn, hf, hd = b_bvh_d.ray_cast(pv_d + nv_d * 0.020, -nv_d, 0.060)
                    if hl is not None and hf is not None:
                        if float(np.dot(b_fn_d[hf], sk_n[vi_d])) > 0.25 and (float(hd) - 0.020) > 0.0005:
                            n_boot_out += 1
                tights_str = ""
                if active_leg_cover_v is not None and cov_n_diag is not None:
                    cov_s_idx = np.nonzero(
                        ((active_leg_cover_v[:, 0] < 0.0) if is_left_d else (active_leg_cover_v[:, 0] >= 0.0))
                        & (active_leg_cover_v[:, 2] <= b_top_d - 0.010)
                    )[0]
                    n_cov_out = 0
                    for vi_d in cov_s_idx:
                        pv_d = mathutils.Vector((float(active_leg_cover_v[vi_d, 0]), float(active_leg_cover_v[vi_d, 1]), float(active_leg_cover_v[vi_d, 2])))
                        nv_d = mathutils.Vector((float(cov_n_diag[vi_d, 0]), float(cov_n_diag[vi_d, 1]), float(cov_n_diag[vi_d, 2])))
                        hl, _hn, hf, hd = b_bvh_d.ray_cast(pv_d + nv_d * 0.020, -nv_d, 0.060)
                        if hl is not None and hf is not None:
                            if float(np.dot(b_fn_d[hf], cov_n_diag[vi_d])) > 0.25 and (float(hd) - 0.020) > 0.0005:
                                n_cov_out += 1
                    tights_str = f" tights_out_boot={n_cov_out}/{len(cov_s_idx)}"
                r_str = f"{r_after:+.2f}deg" if r_after is not None else "n/a"
                heel_follow_logs.append(
                    f"diag-boot[{p_d['s_pref']}]: sole_roll={r_str} skin_out_boot={n_boot_out}/{len(sk_s_idx)}{tights_str}"
                )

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
        "hand_anti_clip_vertices": int(hand_push_total),
        "hand_strap_shifted_vertices": int(hand_shift_total),
        "heel_follow_logs": heel_follow_logs,
        "modified_units": modified_units,
        "outfit_groups": group_reports,
        "preview_npz": str(preview_npz),
    }
    Path(job["output_result_json"]).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("BLENDER_WORKER_OK:", json.dumps({"elapsed": result["elapsed_sec"], "units": len(modified_units)}))


if __name__ == "__main__":
    main()
