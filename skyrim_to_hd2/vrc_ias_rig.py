"""Route C IAS custom rig: VRChat-proportioned 63-bone HD2 skeleton + posed shapes.

Route C's native track conforms the VRChat body to the realistic HD2 skeleton (short anime
torso / long legs get stretched to human proportions). The IAS track instead writes the
avatar's own joint positions into a custom ``.rigbin`` (``IasCustomRigData``), so the model
keeps its original VRC proportions in game:

* :func:`build_vrc_source_bones` builds the Source VPK rig (ValveBiped names, T-pose arms)
  at the VRC skeleton's aligned joint positions, so ``vpk2patch`` and previews are undistorted.
* :func:`build_vrc_ias_custom_rig` poses the arms from VRC T-pose into HD2's relaxed bind
  angles (matching ``hd2mod ias pack`` output), grounds the model, and emits ``IasPosedShape``
  data in HD2 world metres for :func:`skyrim_to_hd2.ias_rig.rewrite_vpk2patch_units_for_ias_rig`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import vrc_skeleton as vs
from .ias_rig import (
    IasCustomRigData,
    IasPosedShape,
    _make_rot_around,
    _min_arc_rot,
    _murmur32_hd2,
    _normalize,
    _parse_source_63_tables,
)
from .skeleton import VALVE_BONES, SourceBoneSpec, _make_bone_world_mat

METERS_TO_INCHES = 39.37007874015748
_FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")


def _canonical_to_vrc() -> dict[str, str]:
    out: dict[str, str] = {}
    for vb, hb, _vc, _hc in vs.VRC_HUMANOID_CHAINS:
        out.setdefault(hb, vb)
    return out


def _vrc_alignment(vrc_bones: dict[str, Any]) -> tuple[float, np.ndarray, np.ndarray]:
    hd2 = vs.load_hd2_reference_positions()
    return vs.fit_similarity_transform(vrc_bones, hd2)


def _valve_child_hints() -> dict[str, str]:
    hints: dict[str, str] = {
        "ValveBiped.Bip01_Pelvis": "ValveBiped.Bip01_Spine",
        "ValveBiped.Bip01_Spine": "ValveBiped.Bip01_Spine1",
        "ValveBiped.Bip01_Spine1": "ValveBiped.Bip01_Spine2",
        "ValveBiped.Bip01_Spine2": "ValveBiped.Bip01_Spine4",
        "ValveBiped.Bip01_Spine4": "ValveBiped.Bip01_Neck1",
        "ValveBiped.Bip01_Neck1": "ValveBiped.Bip01_Head1",
    }
    for side in ("L", "R"):
        hints[f"ValveBiped.Bip01_{side}_Clavicle"] = f"ValveBiped.Bip01_{side}_UpperArm"
        hints[f"ValveBiped.Bip01_{side}_UpperArm"] = f"ValveBiped.Bip01_{side}_Forearm"
        hints[f"ValveBiped.Bip01_{side}_Forearm"] = f"ValveBiped.Bip01_{side}_Hand"
        hints[f"ValveBiped.Bip01_{side}_Hand"] = f"ValveBiped.Bip01_{side}_Finger2"
        hints[f"ValveBiped.Bip01_{side}_Thigh"] = f"ValveBiped.Bip01_{side}_Calf"
        hints[f"ValveBiped.Bip01_{side}_Calf"] = f"ValveBiped.Bip01_{side}_Foot"
        hints[f"ValveBiped.Bip01_{side}_Foot"] = f"ValveBiped.Bip01_{side}_Toe0"
        for f in range(5):
            hints[f"ValveBiped.Bip01_{side}_Finger{f}"] = f"ValveBiped.Bip01_{side}_Finger{f}1"
            hints[f"ValveBiped.Bip01_{side}_Finger{f}1"] = f"ValveBiped.Bip01_{side}_Finger{f}2"
    return hints


def _valve_positions_from_vrc(vrc_bones: dict[str, Any]) -> dict[str, np.ndarray]:
    """Aligned VRC joint positions (HD2 world metres) for every ValveBiped bone."""
    scale, rot, trans = _vrc_alignment(vrc_bones)
    cb = vs.canonical_bone_dict(vrc_bones)
    c2v = _canonical_to_vrc()

    def head(name: str) -> np.ndarray:
        return scale * (rot @ np.asarray(cb[name]["head"], dtype=np.float64)) + trans

    def canon(hb: str) -> np.ndarray:
        return head(c2v[hb])

    hips = canon("hips")
    spine2 = canon("spine2")
    chest = canon("chest")
    neck = canon("neck")
    head_p = canon("head")
    pos: dict[str, np.ndarray] = {
        "ValveBiped.Bip01_Pelvis": hips,
        "ValveBiped.Bip01_Spine": 0.5 * (hips + spine2),
        "ValveBiped.Bip01_Spine1": spine2,
        "ValveBiped.Bip01_Spine2": chest,
        "ValveBiped.Bip01_Spine4": chest + 0.65 * (neck - chest),
        "ValveBiped.Bip01_Neck1": neck,
        "ValveBiped.Bip01_Head1": head_p,
    }
    for side, hp in (("L", "l"), ("R", "r")):
        pos[f"ValveBiped.Bip01_{side}_Clavicle"] = canon(f"{hp}_clavicle")
        pos[f"ValveBiped.Bip01_{side}_UpperArm"] = canon(f"{hp}_shoulder")
        pos[f"ValveBiped.Bip01_{side}_Forearm"] = canon(f"{hp}_elbow")
        pos[f"ValveBiped.Bip01_{side}_Hand"] = canon(f"{hp}_hand")
        for fi, fn in enumerate(_FINGER_NAMES):
            for ji in range(3):
                suf = "" if ji == 0 else str(ji)
                pos[f"ValveBiped.Bip01_{side}_Finger{fi}{suf}"] = canon(f"{hp}_{fn}_finger{ji + 1}")
        pos[f"ValveBiped.Bip01_{side}_Thigh"] = canon(f"{hp}_thigh")
        pos[f"ValveBiped.Bip01_{side}_Calf"] = canon(f"{hp}_knee")
        pos[f"ValveBiped.Bip01_{side}_Foot"] = canon(f"{hp}_foot")
        pos[f"ValveBiped.Bip01_{side}_Toe0"] = canon(f"{hp}_ball")
    return pos


def build_vrc_source_bones(vrc_bones: dict[str, Any]) -> list[SourceBoneSpec]:
    """Build ValveBiped ``SourceBoneSpec`` list at the VRC skeleton's own (aligned) proportions."""
    pos_hd2 = _valve_positions_from_vrc(vrc_bones)
    pos_src = {k: vs.hd2_world_to_source(v) for k, v in pos_hd2.items()}
    hints = _valve_child_hints()
    specs: list[SourceBoneSpec] = []
    idx: dict[str, int] = {}
    for vb_name, parent_name in VALVE_BONES:
        p_idx = idx[parent_name] if parent_name is not None else -1
        orig = pos_src.get(vb_name, np.zeros(3, dtype=np.float64))
        ch_name = hints.get(vb_name)
        if ch_name and ch_name in pos_src:
            axis_x = pos_src[ch_name] - orig
        elif parent_name and parent_name in pos_src:
            axis_x = orig - pos_src[parent_name]
        else:
            axis_x = np.array([0.0, 0.0, 1.0])
        hint_z = (
            np.array([0.0, 0.0, 1.0])
            if ("Arm" in vb_name or "Hand" in vb_name or "Finger" in vb_name or "Clavicle" in vb_name)
            else np.array([0.0, -1.0, 0.0])
        )
        wbind = _make_bone_world_mat(orig, axis_x, hint_z)
        idx[vb_name] = len(specs)
        specs.append(SourceBoneSpec(name=vb_name, parent_idx=p_idx, world_bind=wbind, is_jiggle=False))
    return specs


def _arm_bind_pose(
    vrc_bones: dict[str, Any],
    src_P: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Rotate VRC T-pose arm chains into HD2's relaxed bind angles (keep VRC bone lengths).

    Returns ``(deform_by_valvebone, posed_valve_positions)`` in HD2 world metres.
    """
    scale, rot, trans = _vrc_alignment(vrc_bones)
    cb = vs.canonical_bone_dict(vrc_bones)
    c2v = _canonical_to_vrc()

    def head(hb: str) -> np.ndarray:
        return scale * (rot @ np.asarray(cb[c2v[hb]]["head"], dtype=np.float64)) + trans

    defs: dict[str, np.ndarray] = {}
    posed: dict[str, np.ndarray] = {}
    for side, hp in (("L", "l"), ("R", "r")):
        p_sh = head(f"{hp}_shoulder")
        p_el = head(f"{hp}_elbow")
        p_wr = head(f"{hp}_hand")
        u_ua = _normalize(src_P[f"{hp}_elbow"] - src_P[f"{hp}_shoulder"])
        u_fa = _normalize(src_P[f"{hp}_hand"] - src_P[f"{hp}_elbow"])
        R_sw = _min_arc_rot(_normalize(p_el - p_sh), u_ua)
        D_ua = _make_rot_around(p_sh, R_sw)
        p_el_new = (D_ua @ np.append(p_el, 1.0))[:3]
        p_wr_new = (D_ua @ np.append(p_wr, 1.0))[:3]
        R_el = _min_arc_rot(_normalize(p_wr_new - p_el_new), u_fa)
        D_el = _make_rot_around(p_el_new, R_el) @ D_ua
        p_wr_final = (D_el @ np.append(p_wr, 1.0))[:3]

        defs[f"ValveBiped.Bip01_{side}_UpperArm"] = D_ua
        for vb in (
            f"ValveBiped.Bip01_{side}_Forearm",
            f"ValveBiped.Bip01_{side}_Hand",
        ):
            defs[vb] = D_el
        posed[f"ValveBiped.Bip01_{side}_UpperArm"] = p_sh
        posed[f"ValveBiped.Bip01_{side}_Forearm"] = p_el_new
        posed[f"ValveBiped.Bip01_{side}_Hand"] = p_wr_final
        for fi, fn in enumerate(_FINGER_NAMES):
            for ji in range(3):
                suf = "" if ji == 0 else str(ji)
                vb = f"ValveBiped.Bip01_{side}_Finger{fi}{suf}"
                fp = head(f"{hp}_{fn}_finger{ji + 1}")
                posed[vb] = (D_el @ np.append(fp, 1.0))[:3]
                defs[vb] = D_el
    return defs, posed


def build_vrc_ias_custom_rig(
    cfg: Any,
    vrc_bones: dict[str, Any],
    parts: list[Any],
    bone_names: list[str],
    source_block_63: bytes,
    source_names_63: list[str],
    ground_z: float = 0.002,
) -> IasCustomRigData:
    """Build an IAS custom skeleton (63 canonical bones) at the VRC model's own proportions."""
    src_R, src_P = _parse_source_63_tables(source_block_63, source_names_63)
    arm_defs, arm_posed = _arm_bind_pose(vrc_bones, src_P)
    pos_hd2 = _valve_positions_from_vrc(vrc_bones)
    pos_hd2.update(arm_posed)
    cb = vs.canonical_bone_dict(vrc_bones)
    scale, rot, trans = _vrc_alignment(vrc_bones)

    # ── 1. Canonical 63-bone positions (posed, pre-ground-shift) ──────────
    canon: dict[str, np.ndarray] = {
        "root": np.zeros(3, dtype=np.float64),
        "boss": np.asarray(src_P["boss"], dtype=np.float64).copy(),
    }
    for nm in source_names_63:
        if nm in canon or nm in ("spine1", "support_mg", "attach_intelpad", "attach_samplepouch"):
            continue
        hp = nm[0] if nm[:2] in ("l_", "r_") else ""
        if nm.endswith("_shoulder_twist") and hp:
            sh = pos_hd2[f"ValveBiped.Bip01_{hp.upper()}_UpperArm"]
            el = pos_hd2[f"ValveBiped.Bip01_{hp.upper()}_Forearm"]
            canon[nm] = sh + 0.40 * (el - sh)
        elif nm.endswith("_hand_twist") and hp:
            canon[nm] = pos_hd2[f"ValveBiped.Bip01_{hp.upper()}_Hand"].copy()
        elif nm.endswith("_toe") and hp:
            ball = pos_hd2[f"ValveBiped.Bip01_{hp.upper()}_Toe0"]
            toe_vb = next((vb for vb, hb, _vc, _hc in vs.VRC_HUMANOID_CHAINS if hb == f"{hp}_ball"), None)
            fwd = None
            if toe_vb:
                entry = cb.get(toe_vb) or {}
                tail = entry.get("tail")
                if tail is not None:
                    tail_al = scale * (rot @ np.asarray(tail, dtype=np.float64)) + trans
                    fwd = _normalize(tail_al - ball)
            if fwd is None or float(np.linalg.norm(fwd)) < 1e-6:
                fwd = _normalize(src_P[f"{hp}_toe"] - src_P[f"{hp}_ball"])
            canon[nm] = ball + fwd * 0.055
        elif nm in vs.HD2_TO_VALVEBIPED and vs.HD2_TO_VALVEBIPED[nm] in pos_hd2:
            canon[nm] = pos_hd2[vs.HD2_TO_VALVEBIPED[nm]].copy()
        else:
            canon[nm] = np.asarray(src_P[nm], dtype=np.float64).copy()
    canon["spine1"] = 0.5 * (canon["hips"] + canon["spine2"])
    if "support_mg" in source_names_63:
        canon["support_mg"] = canon["chest"] + (src_P["support_mg"] - src_P["chest"])
    for nm, ref in (("attach_intelpad", "spine1"), ("attach_samplepouch", "spine1")):
        if nm in source_names_63:
            canon[nm] = canon[ref] + (src_P[nm] - src_P[ref])

    # ── 2. Posed shapes: T-pose -> HD2 bind arms, HD2 world metres ────────
    part_verts: list[np.ndarray] = []
    part_nrms: list[np.ndarray] = []
    for part in parts:
        v_src = np.asarray(part.vertices, dtype=np.float64)
        n_src = np.asarray(part.normals, dtype=np.float64)
        v = np.stack([-v_src[:, 0], -v_src[:, 1], v_src[:, 2]], axis=1) * 0.0254
        n = np.stack([-n_src[:, 0], -n_src[:, 1], n_src[:, 2]], axis=1)
        bi = np.asarray(part.bone_indices, dtype=np.int64)
        bw = np.asarray(part.bone_weights, dtype=np.float64)
        if bi.ndim == 1:
            bi = bi[:, None]
            bw = bw[:, None]
        pose_v = np.zeros_like(v)
        pose_n = np.zeros_like(n)
        wsum = np.zeros(len(v), dtype=np.float64)
        for slot in range(bi.shape[1]):
            idxs = bi[:, slot]
            w = bw[:, slot]
            active = w > 0.0
            if not np.any(active):
                continue
            for b_i in np.unique(idxs[active]):
                m = active & (idxs == b_i)
                D = arm_defs.get(bone_names[int(b_i)])
                if D is None:
                    pose_v[m] += w[m, None] * v[m]
                    pose_n[m] += w[m, None] * n[m]
                else:
                    pose_v[m] += w[m, None] * (v[m] @ D[:3, :3].T + D[:3, 3])
                    pose_n[m] += w[m, None] * (n[m] @ D[:3, :3].T)
                wsum[m] += w[m]
        ok = wsum > 1e-9
        pose_v[ok] /= wsum[ok, None]
        pose_n[ok] /= wsum[ok, None]
        pose_v[~ok] = v[~ok]
        pose_n[~ok] = n[~ok]
        nn = np.linalg.norm(pose_n, axis=1, keepdims=True)
        pose_n = np.where(nn > 1e-9, pose_n / np.maximum(nn, 1e-9), np.array([0.0, 1.0, 0.0]))
        part_verts.append(pose_v)
        part_nrms.append(pose_n)

    if not part_verts:
        raise ValueError("Route C IAS rig: no parts to export")
    all_v = np.vstack(part_verts)
    ground_shift = float(ground_z - float(all_v[:, 2].min()))
    shift_vec = np.array([0.0, 0.0, ground_shift], dtype=np.float64)
    for pv in part_verts:
        pv += shift_vec
    for nm in list(canon):
        if nm not in ("root", "boss"):
            canon[nm] = canon[nm] + shift_vec

    # ── 3. Canonical world bind matrices (HD2 rotations + VRC positions) ──
    canonical_world_col: dict[str, np.ndarray] = {}
    for nm in source_names_63:
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = src_R[nm]
        M[:3, 3] = canon.get(nm, src_P[nm])
        canonical_world_col[nm] = M

    # ── 4. Weights -> canonical bone hashes (snapped k/2048) ──────────────
    inv: dict[str, list[str]] = {}
    for cname, vname in vs.HD2_TO_VALVEBIPED.items():
        inv.setdefault(vname, []).append(cname)
    prefer = {
        "ValveBiped.Bip01_L_Forearm": "l_elbow",
        "ValveBiped.Bip01_R_Forearm": "r_elbow",
        "ValveBiped.Bip01_L_Hand": "l_hand",
        "ValveBiped.Bip01_R_Hand": "r_hand",
        "ValveBiped.Bip01_L_Toe0": "l_ball",
        "ValveBiped.Bip01_R_Toe0": "r_ball",
    }
    vb_to_canon = {v: prefer.get(v, names[0]) for v, names in inv.items()}
    local_hash = np.array([_murmur32_hd2(vb_to_canon.get(bn, "hips")) for bn in bone_names], dtype=np.int64)

    posed_shapes: list[IasPosedShape] = []
    head_hash = _murmur32_hd2("head")
    hips_hash = _murmur32_hd2("hips")
    neck_z = float(canon["neck"][2])
    for part, pv, pn in zip(parts, part_verts, part_nrms):
        n_v = len(pv)
        raw_bi = np.asarray(part.bone_indices, dtype=np.int64)
        raw_bw = np.asarray(part.bone_weights, dtype=np.float64)
        if raw_bi.ndim == 1:
            raw_bi = raw_bi[:, None]
            raw_bw = raw_bw[:, None]
        n_slots = raw_bi.shape[1]
        valid = (raw_bi >= 0) & (raw_bi < len(local_hash)) & (raw_bw > 1e-6)
        mapped_h = np.where(valid, local_hash[np.clip(raw_bi, 0, len(local_hash) - 1)], -1)
        mapped_w = np.where(valid, raw_bw, 0.0)
        for s1 in range(n_slots):
            for s2 in range(s1 + 1, n_slots):
                dup = (mapped_h[:, s1] >= 0) & (mapped_h[:, s1] == mapped_h[:, s2])
                if np.any(dup):
                    mapped_w[dup, s1] += mapped_w[dup, s2]
                    mapped_w[dup, s2] = 0.0
                    mapped_h[dup, s2] = -1
        # keep top 4
        order = np.argsort(-mapped_w, axis=1)[:, :4]
        rows = np.arange(n_v)[:, None]
        top_h = mapped_h[rows, order]
        top_w = mapped_w[rows, order]
        if top_h.shape[1] < 4:
            pad = 4 - top_h.shape[1]
            top_h = np.hstack([top_h, np.full((n_v, pad), -1, dtype=np.int64)])
            top_w = np.hstack([top_w, np.zeros((n_v, pad), dtype=np.float64)])
        wsum = top_w.sum(axis=1, keepdims=True)
        unw = wsum[:, 0] < 1e-6
        if np.any(unw):
            fb_h = np.where(pv[unw, 2] >= neck_z - 0.04, head_hash, hips_hash)
            top_h[unw, 0] = fb_h
            top_w[unw, 0] = 1.0
            top_h[unw, 1:] = -1
            top_w[unw, 1:] = 0.0
            wsum = top_w.sum(axis=1, keepdims=True)
        norm_w = top_w / np.maximum(wsum, 1e-9)
        scaled = np.rint(norm_w * 2048.0).astype(np.int32)
        scaled = np.where(top_h >= 0, scaled, 0)
        drift = 2048 - scaled.sum(axis=1)
        scaled[:, 0] += drift
        scaled = np.clip(scaled, 0, 2048)
        out_h = np.where(scaled > 0, np.maximum(top_h, 0), 0).astype(np.uint32)
        out_w = scaled.astype(np.float32) / 2048.0
        posed_shapes.append(IasPosedShape(
            material_name=part.material_key,
            vertices=pv,
            normals=pn,
            uvs=np.asarray(part.uvs, dtype=np.float64),
            triangles=np.asarray(part.triangles, dtype=np.int32),
            inf_hashes=out_h,
            inf_weights=out_w,
        ))

    sh_w = float(abs(canon["l_shoulder"][0]) + abs(canon["r_shoulder"][0]))
    arm_len = float(
        np.linalg.norm(canon["l_elbow"] - canon["l_shoulder"]) + np.linalg.norm(canon["l_hand"] - canon["l_elbow"])
    )
    diagnostics = [
        f"IAS custom VRC skeleton built: shoulder_span={sh_w:.3f}m, arm_len={arm_len:.3f}m, "
        f"head_z={canon['head'][2]:.3f}m, hips_z={canon['hips'][2]:.3f}m, foot_z={canon['l_foot'][2]:.3f}m, "
        f"ground_shift={ground_shift:+.4f}m, shapes={len(posed_shapes)}"
    ]
    return IasCustomRigData(
        canonical_world_col=canonical_world_col,
        extra_bones=[],
        posed_shapes=posed_shapes,
        jiggle_bone_names=[],
        ground_shift_m=ground_shift,
        diagnostics=diagnostics,
    )
