"""True Skyrim custom female skeleton, feminine posture, twist-bone preservation,
3BA breast/butt spring chains, and Stingray Unit rewriter for HD2 Integrated Armor System (IAS).

Instead of warping Skyrim female bodies onto HD2's wide-shouldered, long-armed male Helldiver
skeleton (which `vpk2patch` must do for direct native replacements), IAS (`HD2IndependentRig`)
natively supports custom-proportioned skeletons in `.rigbin` + `.hd2phys`.

Key IAS C++ runtime invariants (verified against `hd2ias_native_bridge_pluginw64_release.dll`
and reference custom-rig bundles):
1. All 63 canonical HD2 mapped target bones (`flags = 0x0421`) keep the exact world rotation
   basis `R_world` of `source_block_63`, while their world origins `P_world` sit at the custom
   Skyrim female skeleton's authentic joint locations (narrow collarbones & shoulders, true
   upper/forearm lengths, feminine lumbar poise, narrow hips & sleek leg stance, real ankle/heel
   heights, and scaled head pivot).
2. Arm, hand, and finger meshes are DQS-posed from Skyrim's raw 65°-down A-pose into HD2's
   relaxed 30°-down bind angles *without* stretching or shifting bone lengths/shoulder widths,
   preserving Skyrim `UpperarmTwist1/2` -> `l/r_shoulder_twist` and `ForearmTwist1/2` ->
   `l/r_hand_twist` weights across all 4 influence slots.
3. 3BA `NPC L/R Breast` (`Breast01`) and `NPC L/R Butt` weights are preserved as custom physics
   chains anchored to `chest` / `hips`, automatically receiving synthetic `_tip` leaf nodes when
   needed so every `HD2PHY1` chain has >= 3 nodes (`anchor + >= 2 simulated joints`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import struct
from typing import Any
import numpy as np
from scipy.spatial import cKDTree

from .config import ProjectConfig, RigConfig
from .nif_reader import NifShape
from .skeleton import (
    SkyrimSkeleton,
    _dqs_skin,
    _lbs_skin,
    _make_rot_around,
    _min_arc_rot,
    _normalize,
    _rot_axis_angle,
)

SKYRIM_TO_METERS = 0.0142875

# Direct mapping from Skyrim bone names -> canonical 63-bone HD2 avatar bone names
SKYRIM_TO_HD2_CANONICAL: dict[str, str] = {
    "NPC Root [Root]": "root",
    "NPC COM [COM ]": "hips",
    "NPC Pelvis [Pelv]": "hips",
    "NPC Spine [Spn0]": "spine1",
    "NPC Spine1 [Spn1]": "spine2",
    "NPC Spine2 [Spn2]": "chest",
    "NPC Neck [Neck]": "neck",
    "NPC Head [Head]": "head",
    # Left arm (twist bones mapped to HD2's animated twist bones when ias_preserve_twist_bones=True)
    "NPC L Clavicle [LClv]": "l_clavicle",
    "NPC L Pauldron": "l_clavicle",
    "NPC L UpperArm [LUar]": "l_shoulder",
    "NPC L UpperarmTwist1 [LUt1]": "l_shoulder_twist",
    "NPC L UpperarmTwist2 [LUt2]": "l_shoulder_twist",
    "NPC L Forearm [LLar]": "l_elbow",
    "NPC L ForearmTwist1 [LLt1]": "l_hand_twist",
    "NPC L ForearmTwist2 [LLt2]": "l_hand_twist",
    "NPC L Hand [LHnd]": "l_hand",
    # Right arm
    "NPC R Clavicle [RClv]": "r_clavicle",
    "NPC R Pauldron": "r_clavicle",
    "NPC R UpperArm [RUar]": "r_shoulder",
    "NPC R UpperarmTwist1 [RUt1]": "r_shoulder_twist",
    "NPC R UpperarmTwist2 [RUt2]": "r_shoulder_twist",
    "NPC R Forearm [RLar]": "r_elbow",
    "NPC R ForearmTwist1 [RLt1]": "r_hand_twist",
    "NPC R ForearmTwist2 [RLt2]": "r_hand_twist",
    "NPC R Hand [RHnd]": "r_hand",
    # Legs & feet
    "NPC L Thigh [LThg]": "l_thigh",
    "NPC L Calf [LClf]": "l_knee",
    "NPC L Foot [Lft ]": "l_foot",
    "NPC L Toe0 [LToe]": "l_toe",
    "NPC R Thigh [RThg]": "r_thigh",
    "NPC R Calf [RClf]": "r_knee",
    "NPC R Foot [Rft ]": "r_foot",
    "NPC R Toe0 [RToe]": "r_toe",
    # Non-simulated torso/leg helpers
    "NPC Belly": "spine1",
    "NPC L PreBreast": "chest",
    "NPC R PreBreast": "chest",
    "NPC L Pussy02": "hips",
    "NPC R Pussy02": "hips",
    "Clitoral1": "hips",
    "Anal": "hips",
    "VaginaB1": "hips",
    "VaginaB2": "hips",
    "NPC L RearThigh": "l_thigh",
    "NPC R RearThigh": "r_thigh",
    "NPC L FrontThigh": "l_thigh",
    "NPC R FrontThigh": "r_thigh",
    "NPC L RearCalf": "l_knee",
    "NPC R RearCalf": "r_knee",
}

_FINGER_PREFIXES = ("thumb", "index", "middle", "ring", "pinky")
for _side, _hp in (("L", "l"), ("R", "r")):
    for _fi, _fname in enumerate(_FINGER_PREFIXES):
        for _ji in range(3):
            SKYRIM_TO_HD2_CANONICAL[f"NPC {_side} Finger{_fi}{_ji} [{_side}F{_fi}{_ji}]"] = (
                f"{_hp}_{_fname}_finger{_ji + 1}"
            )

BREAST_BUTT_BONES: dict[str, tuple[str, tuple[float, float, float]]] = {
    # bone_name -> (hd2_anchor_or_parent_name, rest_tip_offset_meters_in_hd2_world)
    "NPC L Breast": ("chest", (-0.008, +0.065, -0.018)),
    "NPC R Breast": ("chest", (+0.008, +0.065, -0.018)),
    "NPC L Breast01": ("NPC L Breast", (-0.005, +0.055, -0.015)),
    "NPC R Breast01": ("NPC R Breast", (+0.005, +0.055, -0.015)),
    "NPC L Breast1": ("chest", (-0.008, +0.065, -0.018)),
    "NPC R Breast1": ("chest", (+0.008, +0.065, -0.018)),
    "NPC L Breast2": ("NPC L Breast1", (-0.005, +0.050, -0.012)),
    "NPC R Breast2": ("NPC R Breast1", (+0.005, +0.050, -0.012)),
    "NPC L Breast3": ("NPC L Breast2", (-0.004, +0.045, -0.010)),
    "NPC R Breast3": ("NPC R Breast2", (+0.004, +0.045, -0.010)),
    "L_Breast01": ("chest", (-0.008, +0.060, -0.015)),
    "R_Breast01": ("chest", (+0.008, +0.060, -0.015)),
    "L_Breast02": ("L_Breast01", (-0.005, +0.045, -0.012)),
    "R_Breast02": ("R_Breast01", (+0.005, +0.045, -0.012)),
    "L_Breast03": ("L_Breast02", (-0.004, +0.040, -0.010)),
    "R_Breast03": ("R_Breast02", (+0.004, +0.040, -0.010)),
    "NPC L Butt": ("hips", (-0.006, -0.060, -0.025)),
    "NPC R Butt": ("hips", (+0.006, -0.060, -0.025)),
    "L_Butt01": ("hips", (-0.006, -0.060, -0.025)),
    "R_Butt01": ("hips", (+0.006, -0.060, -0.025)),
}


@dataclass
class IasExtraBone:
    name: str
    name_hash: int
    parent_name: str  # either a canonical 63 HD2 bone name OR an earlier IasExtraBone.name
    world_pos: np.ndarray  # (3,) float64 in HD2 meters
    is_synthetic_tip: bool = False
    is_chain_anchor: bool = False  # Non-simulated `*_root` node oriented +Y toward first simulated bone!


@dataclass
class IasPosedShape:
    material_name: str
    vertices: np.ndarray  # (N, 3) float64 in HD2 world meters
    normals: np.ndarray  # (N, 3) float64 unit vectors in HD2 world
    uvs: np.ndarray  # (N, 2) float64
    triangles: np.ndarray  # (M, 3) int32 (Skyrim CCW order)
    inf_hashes: np.ndarray  # (N, 4) uint32 Murmur32 bone hashes
    inf_weights: np.ndarray  # (N, 4) float32 snapped to k/2048 summing to 1.0


@dataclass
class IasCustomRigData:
    canonical_world_col: dict[str, np.ndarray]  # 63 canonical bone_name -> 4x4 column-vector world bind
    extra_bones: list[IasExtraBone]  # parent-before-child ordered custom physics + _tip bones
    posed_shapes: list[IasPosedShape]
    jiggle_bone_names: list[str]
    ground_shift_m: float = 0.0
    diagnostics: list[str] = field(default_factory=list)


def _murmur32_hd2(name: str) -> int:
    data = name.encode("utf-8")
    length = len(data)
    mix = 0xC6A4A7935BD1E995
    mask64 = 0xFFFFFFFFFFFFFFFF
    h = (length * mix) & mask64
    off = 0
    while off + 8 <= length:
        w = struct.unpack_from("<Q", data, off)[0]
        w = (w * mix) & mask64
        w ^= w >> 47
        h ^= (w * mix) & mask64
        h = (h * mix) & mask64
        off += 8
    if off < length:
        tail = 0
        for i in range(length - off):
            tail |= data[off + i] << (i * 8)
        h ^= tail
        h = (h * mix) & mask64
    h ^= h >> 47
    h = (h * mix) & mask64
    h ^= h >> 47
    return (h >> 32) & 0xFFFFFFFF


def _parse_source_63_tables(
    source_block_63: bytes,
    source_names_63: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    src_R: dict[str, np.ndarray] = {}
    src_P: dict[str, np.ndarray] = {}
    for i, nm in enumerate(source_names_63):
        m = np.array(struct.unpack_from("<12f", source_block_63, i * 120 + 72), dtype=np.float64).reshape(3, 4)
        src_R[nm] = m[:, :3].copy()
        src_P[nm] = m[:, 3].copy()
    return src_R, src_P


def _encode_oct_normals_vec(normals: np.ndarray) -> np.ndarray:
    """Vectorized 10:10 octahedral normal encoding matching `hd2unit.encode_oct_normal`."""
    n = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = np.where(n > 1e-9, normals / np.maximum(n, 1e-9), np.array([0.0, 1.0, 0.0]))
    nx, ny, nz = safe[:, 0], safe[:, 1], safe[:, 2]
    l1 = np.maximum(np.abs(nx) + np.abs(ny) + np.abs(nz), 1e-12)
    px = nx / l1
    py = ny / l1
    neg = nz < 0.0
    if np.any(neg):
        ox = px[neg].copy()
        oy = py[neg].copy()
        px[neg] = (1.0 - np.abs(oy)) * np.where(ox >= 0.0, 1.0, -1.0)
        py[neg] = (1.0 - np.abs(ox)) * np.where(oy >= 0.0, 1.0, -1.0)
    qx = np.clip(np.rint((px + 1.0) * 0.5 * 1023.0), 0, 1023).astype(np.uint32)
    qy = np.clip(np.rint((py + 1.0) * 0.5 * 1023.0), 0, 1023).astype(np.uint32)
    return qx | (qy << np.uint32(10))


def _find_hd2_ancestor(
    bone_name: str,
    skel: SkyrimSkeleton,
    extra_parents: dict[str, str | None] | None,
    preserve_twist: bool,
) -> str:
    cur: str | None = bone_name
    visited: set[str] = set()
    while cur and cur not in visited:
        visited.add(cur)
        if cur in SKYRIM_TO_HD2_CANONICAL:
            mapped = SKYRIM_TO_HD2_CANONICAL[cur]
            if not preserve_twist:
                if mapped == "l_shoulder_twist":
                    return "l_shoulder"
                if mapped == "r_shoulder_twist":
                    return "r_shoulder"
                if mapped == "l_hand_twist":
                    return "l_elbow"
                if mapped == "r_hand_twist":
                    return "r_elbow"
            return mapped
        low = cur.lower()
        if any(k in low for k in ("hair", "ponytail", "bang", "ahoge", "ear", "horn", "head", "brow", "eye", "jaw", "cheek")):
            return "head"
        if any(k in low for k in ("skirt", "dress", "tail", "pelvis", "hip", "butt", "belt", "apron", "crotch", "ribbon_b")):
            return "hips"
        if any(k in low for k in ("breast", "boob", "chest", "cape", "cloak", "collar", "scarf", "tie", "wing")):
            return "chest"
        if "forearm" in low or "wrist" in low or "sleeve" in low:
            return "l_elbow" if (" l " in low or "_l" in low or "left" in low) else "r_elbow"
        if "upperarm" in low or "shoulder" in low or "pauldron" in low:
            return "l_shoulder" if (" l " in low or "_l" in low or "left" in low) else "r_shoulder"
        if "thigh" in low:
            return "l_thigh" if (" l " in low or "_l" in low or "left" in low) else "r_thigh"
        if "calf" in low or "shin" in low or "knee" in low:
            return "l_knee" if (" l " in low or "_l" in low or "left" in low) else "r_knee"
        if "foot" in low or "boot" in low or "heel" in low:
            return "l_foot" if (" l " in low or "_l" in low or "left" in low) else "r_foot"
        nxt = skel.parent_names.get(cur)
        if nxt is None and extra_parents:
            nxt = extra_parents.get(cur)
        cur = nxt
    return "hips"


def _is_ias_physics_candidate(bone_name: str, cfg: RigConfig) -> bool:
    if bone_name in BREAST_BUTT_BONES:
        return bool(cfg.ias_breast_butt_physics)
    if bone_name in SKYRIM_TO_HD2_CANONICAL:
        return False
    low = bone_name.lower()
    skip_tokens = (
        "weapon", "shield", "quiver", "camera", "magic", "node", "root", "com ",
        "twist", "pauldron", "clavicle", "collarbone", "genital", "vagina", "anus",
        "clit", "pussy", "labia", "belly", "prebreast", "prebutt", "virtual", "ground",
        "rearcalf", "rearthigh", "frontthigh", "calf", "thigh",
    )
    return not any(t in low for t in skip_tokens)


def compute_ias_skyrim_deforms(
    skel: SkyrimSkeleton,
    cfg: RigConfig,
    src_R: dict[str, np.ndarray],
    src_P: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Compute rigid 4x4 Skyrim-space DQS deformation matrices that:
    1. Apply subtle Skyrim female idle posture (`ias_posture_strength`: gentle lumbar lordosis,
       proud chest poise, level gaze, and sleek feminine leg adduction), AND
    2. Align arm, twist-bone, hand, and 30-finger joint angles to HD2 `source_block_63` bind
       directions while preserving 100% of Skyrim's female bone lengths & narrow shoulder width!
    """
    deforms: dict[str, np.ndarray] = {}
    s_post = float(np.clip(cfg.ias_posture_strength, 0.0, 1.5))

    # ── 1. Torso feminine lumbar lordosis / chest poise & level head ─────────
    D_sp1 = np.eye(4, dtype=np.float64)
    D_sp2 = np.eye(4, dtype=np.float64)
    D_neck = np.eye(4, dtype=np.float64)
    D_head = np.eye(4, dtype=np.float64)

    if s_post > 1e-4:
        x_axis = np.array([1.0, 0.0, 0.0])
        p_sp1 = skel.pos("NPC Spine1 [Spn1]")
        p_sp2 = skel.pos("NPC Spine2 [Spn2]")
        p_neck = skel.pos("NPC Neck [Neck]")
        p_head = skel.pos("NPC Head [Head]")

        if p_sp1 is not None:
            # +1.6 deg around +X gently arches shoulders/ribcage back & lifts chest poise
            R1 = _rot_axis_angle(x_axis, math.radians(1.6 * s_post))
            D_sp1 = _make_rot_around(p_sp1, R1)
            deforms["NPC Spine1 [Spn1]"] = D_sp1

        if p_sp2 is not None:
            p_sp2_now = (D_sp1 @ np.append(p_sp2, 1.0))[:3]
            R2 = _rot_axis_angle(x_axis, math.radians(1.2 * s_post))
            D_sp2 = _make_rot_around(p_sp2_now, R2) @ D_sp1
            deforms["NPC Spine2 [Spn2]"] = D_sp2
        else:
            D_sp2 = D_sp1

        if p_neck is not None:
            p_neck_now = (D_sp2 @ np.append(p_neck, 1.0))[:3]
            Rn = _rot_axis_angle(x_axis, math.radians(-2.2 * s_post))
            D_neck = _make_rot_around(p_neck_now, Rn) @ D_sp2
            deforms["NPC Neck [Neck]"] = D_neck
        else:
            D_neck = D_sp2

        if p_head is not None:
            p_head_now = (D_neck @ np.append(p_head, 1.0))[:3]
            Rh = _rot_axis_angle(x_axis, math.radians(-0.6 * s_post))
            D_head = _make_rot_around(p_head_now, Rh) @ D_neck
            deforms["NPC Head [Head]"] = D_head

        # ── 2. Sleek feminine leg stance (gentle thigh adduction around +Y) ──
        y_axis = np.array([0.0, 1.0, 0.0])
        for side, sgn in (("L", -1.0), ("R", +1.0)):
            p_th = skel.pos(f"NPC {side} Thigh [{side}Thg]")
            if p_th is not None:
                # Left leg (-X, dz<0): negative angle around +Y brings knee/ankle inward (+X)
                # Right leg (+X, dz<0): positive angle around +Y brings knee/ankle inward (-X)
                R_leg = _rot_axis_angle(y_axis, math.radians(sgn * 1.35 * s_post))
                D_leg = _make_rot_around(p_th, R_leg)
                for b_leg in (
                    f"NPC {side} Thigh [{side}Thg]",
                    f"NPC {side} RearThigh",
                    f"NPC {side} FrontThigh",
                    f"NPC {side} Calf [{side}Clf]",
                    f"NPC {side} RearCalf",
                    f"NPC {side} Foot [{side}ft ]",
                    f"NPC {side} Toe0 [{side}Toe]",
                ):
                    deforms[b_leg] = D_leg

    # ── 3. Arms, twist bones, hands & 30 fingers aligned to HD2 bind angles ─
    for side, hp in (("L", "l"), ("R", "r")):
        b_cl = f"NPC {side} Clavicle [{side}Clv]"
        b_pa = f"NPC {side} Pauldron"
        b_ua = f"NPC {side} UpperArm [{side}Uar]"
        b_ut1 = f"NPC {side} UpperarmTwist1 [{side}Ut1]"
        b_ut2 = f"NPC {side} UpperarmTwist2 [{side}Ut2]"
        b_fa = f"NPC {side} Forearm [{side}Lar]"
        b_ft1 = f"NPC {side} ForearmTwist1 [{side}Lt1]"
        b_ft2 = f"NPC {side} ForearmTwist2 [{side}Lt2]"
        b_ha = f"NPC {side} Hand [{side}Hnd]"

        p_sh = skel.pos(b_ua)
        p_el = skel.pos(b_fa)
        p_wr = skel.pos(b_ha)
        if p_sh is None or p_el is None or p_wr is None:
            continue

        # Clavicle inherits chest poise D_sp2 (preserving narrow Skyrim female shoulder width!)
        D_cl = D_sp2.copy()
        deforms[b_cl] = D_cl
        deforms[b_pa] = D_cl

        p_sh_now = (D_cl @ np.append(p_sh, 1.0))[:3]
        p_el_after_cl = (D_cl @ np.append(p_el, 1.0))[:3]
        p_wr_after_cl = (D_cl @ np.append(p_wr, 1.0))[:3]

        # Target upper-arm & forearm unit directions from HD2 canonical 63-bone bind pose
        u_ua_tgt = _normalize(src_P[f"{hp}_elbow"] - src_P[f"{hp}_shoulder"])
        u_fa_tgt = _normalize(src_P[f"{hp}_hand"] - src_P[f"{hp}_elbow"])

        d_ua_now = _normalize(p_el_after_cl - p_sh_now)
        R_sh_swing = _min_arc_rot(d_ua_now, u_ua_tgt)
        D_sh_swing = _make_rot_around(p_sh_now, R_sh_swing) @ D_cl

        # Align natural elbow bend plane with HD2's forearm plane via gentle roll around u_ua_tgt
        d_fa_swung = _normalize(R_sh_swing @ (p_wr_after_cl - p_el_after_cl))
        perp_cur = d_fa_swung - u_ua_tgt * float(np.dot(d_fa_swung, u_ua_tgt))
        perp_tgt = u_fa_tgt - u_ua_tgt * float(np.dot(u_fa_tgt, u_ua_tgt))
        sh_roll_ang = 0.0
        if np.linalg.norm(perp_cur) > 0.05 and np.linalg.norm(perp_tgt) > 0.05:
            pc = _normalize(perp_cur)
            pt = _normalize(perp_tgt)
            sin_a = float(np.dot(u_ua_tgt, np.cross(pc, pt)))
            cos_a = float(np.dot(pc, pt))
            sh_roll_ang = max(-math.radians(50.0), min(math.radians(50.0), math.atan2(sin_a, cos_a)))

        def _ua_with_roll(frac: float) -> np.ndarray:
            Rr = _rot_axis_angle(u_ua_tgt, sh_roll_ang * frac)
            return _make_rot_around(p_sh_now, Rr) @ D_sh_swing

        # Smoothly distribute shoulder roll along UpperArm -> Twist1 -> Twist2
        deforms[b_ua] = _ua_with_roll(0.35)
        deforms[b_ut1] = _ua_with_roll(0.68)
        D_ua_full = _ua_with_roll(1.00)
        deforms[b_ut2] = D_ua_full

        # Elbow swing: point Forearm -> Hand strictly along u_fa_tgt (exact Skyrim forearm length!)
        p_el_new = (D_ua_full @ np.append(p_el, 1.0))[:3]
        p_wr_after_sh = (D_ua_full @ np.append(p_wr, 1.0))[:3]
        d_fa_now = _normalize(p_wr_after_sh - p_el_new)
        R_el_swing = _min_arc_rot(d_fa_now, u_fa_tgt)
        D_el_swing = _make_rot_around(p_el_new, R_el_swing) @ D_ua_full

        # Forearm pronation roll: align pinky->index knuckle axis with HD2's pinky->index axis
        p_f1 = skel.pos(f"NPC {side} Finger10 [{side}F10]")
        p_f2 = skel.pos(f"NPC {side} Finger20 [{side}F20]")
        p_f4 = skel.pos(f"NPC {side} Finger40 [{side}F40]")
        p_wr_new = (D_el_swing @ np.append(p_wr, 1.0))[:3]

        pronation_rad = 0.0
        if p_f1 is not None and p_f4 is not None:
            f1_now = (D_el_swing @ np.append(p_f1, 1.0))[:3]
            f4_now = (D_el_swing @ np.append(p_f4, 1.0))[:3]
            v_cur = f1_now - f4_now
            v_tgt = src_P[f"{hp}_index_finger1"] - src_P[f"{hp}_pinky_finger1"]
            vc_p = v_cur - u_fa_tgt * float(np.dot(v_cur, u_fa_tgt))
            vt_p = v_tgt - u_fa_tgt * float(np.dot(v_tgt, u_fa_tgt))
            if np.linalg.norm(vc_p) > 1e-6 and np.linalg.norm(vt_p) > 1e-6:
                vcn = _normalize(vc_p)
                vtn = _normalize(vt_p)
                sin_r = float(np.dot(u_fa_tgt, np.cross(vcn, vtn)))
                cos_r = float(np.dot(vcn, vtn))
                pronation_rad = math.atan2(sin_r, cos_r)

        def _fa_with_roll(frac: float) -> np.ndarray:
            Rr = _rot_axis_angle(u_fa_tgt, pronation_rad * frac)
            return _make_rot_around(p_el_new, Rr) @ D_el_swing

        deforms[b_fa] = _fa_with_roll(0.18)
        deforms[b_ft1] = _fa_with_roll(0.52)
        deforms[b_ft2] = _fa_with_roll(0.84)
        D_ha_rolled = _fa_with_roll(1.00)

        # Wrist alignment: align wrist->middle knuckle & across-knuckle plane to HD2 hand bind frame
        if p_f2 is not None:
            f2_now = (D_ha_rolled @ np.append(p_f2, 1.0))[:3]
            d_hand_cur = _normalize(f2_now - p_wr_new)
            d_hand_tgt = _normalize(src_P[f"{hp}_middle_finger1"] - src_P[f"{hp}_hand"])
            R_wr = _min_arc_rot(d_hand_cur, d_hand_tgt)
            D_ha = _make_rot_around(p_wr_new, R_wr) @ D_ha_rolled
        else:
            D_ha = D_ha_rolled
        deforms[b_ha] = D_ha

        # Align all 15 finger phalanges per hand to HD2's bind finger directions (keeping Skyrim finger lengths!)
        for f_idx, f_name in enumerate(_FINGER_PREFIXES):
            b0 = f"NPC {side} Finger{f_idx}0 [{side}F{f_idx}0]"
            b1 = f"NPC {side} Finger{f_idx}1 [{side}F{f_idx}1]"
            b2 = f"NPC {side} Finger{f_idx}2 [{side}F{f_idx}2]"
            p0, p1, p2 = skel.pos(b0), skel.pos(b1), skel.pos(b2)
            if p0 is None or p1 is None or p2 is None:
                deforms[b0] = D_ha
                deforms[b1] = D_ha
                deforms[b2] = D_ha
                continue

            pts = [p0, p1, p2]
            bnames = [b0, b1, b2]
            D_cur = D_ha
            for j in range(2):
                pa = (D_cur @ np.append(pts[j], 1.0))[:3]
                pb = (D_cur @ np.append(pts[j + 1], 1.0))[:3]
                seg_cur = _normalize(pb - pa)
                hd2_a = src_P[f"{hp}_{f_name}_finger{j + 1}"]
                hd2_b = src_P[f"{hp}_{f_name}_finger{j + 2}"]
                seg_tgt = _normalize(hd2_b - hd2_a)
                Rf = _min_arc_rot(seg_cur, seg_tgt)
                D_cur = _make_rot_around(pa, Rf) @ D_cur
                deforms[bnames[j]] = D_cur
            deforms[bnames[2]] = D_cur

    return deforms


def build_ias_custom_skeleton_and_shapes(
    cfg: ProjectConfig,
    shapes: list[tuple[NifShape, str, bool]],
    skel: SkyrimSkeleton,
    extra_bone_world: dict[str, np.ndarray] | None,
    extra_bone_parents: dict[str, str | None] | None,
    source_block_63: bytes,
    source_names_63: list[str],
) -> IasCustomRigData:
    """Build genuine Skyrim-proportioned 63-bone HD2 skeleton + custom SMP/Breast/Butt physics chains
    + DQS-posed 4-weight shapes in HD2 world space (meters).
    """
    src_R, src_P = _parse_source_63_tables(source_block_63, source_names_63)
    s2m = SKYRIM_TO_METERS * (cfg.rig.ias_scale if cfg.rig.ias_scale > 0 else 1.0)
    deforms = compute_ias_skyrim_deforms(skel, cfg.rig, src_R, src_P)
    diagnostics: list[str] = []

    full_deforms: dict[str, np.ndarray] = {}

    def get_deform(bname: str) -> np.ndarray:
        if bname in full_deforms:
            return full_deforms[bname]
        if bname in deforms:
            full_deforms[bname] = deforms[bname]
            return deforms[bname]
        p = skel.parent_names.get(bname)
        if p is None and extra_bone_parents:
            p = extra_bone_parents.get(bname)
        dm = get_deform(p) if p is not None else np.eye(4, dtype=np.float64)
        full_deforms[bname] = dm
        return dm

    def posed_skyrim_m(bname: str) -> np.ndarray | None:
        p = skel.pos(bname)
        if p is None and extra_bone_world and bname in extra_bone_world:
            cand = extra_bone_world[bname][:3, 3].copy()
            if float(np.linalg.norm(cand)) > 1.0:
                p = cand
        if p is None:
            return None
        dm = get_deform(bname)
        return ((dm @ np.append(p, 1.0))[:3]) * s2m

    # ── 1. Discover weighted custom physics bones (Hair / Skirt / Breast / Butt) ──
    phys_vert_counts: dict[str, int] = {}
    phys_skyrim_pos: dict[str, np.ndarray] = {}
    for shape, _mkey, _tog in shapes:
        for bi, bname in enumerate(shape.bone_names):
            if not _is_ias_physics_candidate(bname, cfg.rig):
                continue
            mask = (shape.bone_indices == bi) & (shape.bone_weights > 0.03)
            cnt = int(np.any(mask, axis=1).sum())
            if cnt > 0:
                phys_vert_counts[bname] = phys_vert_counts.get(bname, 0) + cnt
                if bname not in phys_skyrim_pos:
                    p_sk = skel.pos(bname)
                    if p_sk is None and extra_bone_world and bname in extra_bone_world:
                        cand = extra_bone_world[bname][:3, 3].copy()
                        if float(np.linalg.norm(cand)) > 1.0:
                            p_sk = cand
                    if p_sk is None or float(np.linalg.norm(p_sk)) < 1.0:
                        p_sk = shape.vertices[np.any(mask, axis=1)].mean(axis=0)
                    phys_skyrim_pos[bname] = p_sk

    selected_phys_raw: list[str] = []
    if cfg.rig.export_jigglebones and cfg.rig.jiggle_max_bones > 0 and phys_vert_counts:
        # Always prioritize 3BA Breast/Butt bones so they are never crowded out by 48 hair strands,
        # while raising IAS custom-rig cap generously (up to max(jiggle_max_bones, 64))
        max_phys = max(int(cfg.rig.jiggle_max_bones), 64)
        ranked = sorted(
            phys_vert_counts.keys(),
            key=lambda b: (1 if b in BREAST_BUTT_BONES else 0, phys_vert_counts[b]),
            reverse=True,
        )[:max_phys]
        chosen_set = set(ranked)
        # Include any weighted/unweighted intermediate Breast/SMP parent in chosen_set if present
        for b in list(chosen_set):
            if b in BREAST_BUTT_BONES:
                anc = BREAST_BUTT_BONES[b][0]
                if anc in phys_skyrim_pos and anc not in chosen_set:
                    chosen_set.add(anc)

        # Infer sequential numbered chains for flattened SMP sibling bones (e.g. Hair_1 -> Hair_2 -> Hair_3)
        inferred_parent: dict[str, str] = {}
        sib_groups: dict[tuple[str, str], list[tuple[int, str]]] = {}
        for jb in chosen_set:
            if jb in BREAST_BUTT_BONES:
                continue
            p_raw = skel.parent_names.get(jb) or (extra_bone_parents.get(jb) if extra_bone_parents else None)
            if p_raw in chosen_set:
                continue
            m = re.match(r"^(.*?)[_\-.]?(\d+)$", jb)
            if m:
                anc_hd2 = _find_hd2_ancestor(jb, skel, extra_bone_parents, cfg.rig.ias_preserve_twist_bones)
                sib_groups.setdefault((anc_hd2, m.group(1)), []).append((int(m.group(2)), jb))
        for _key, items in sib_groups.items():
            if len(items) >= 2:
                items.sort(key=lambda x: x[0])
                for k in range(1, len(items)):
                    inferred_parent[items[k][1]] = items[k - 1][1]

        rem = set(chosen_set)
        while rem:
            progressed = False
            for bn in sorted(rem):
                if bn in BREAST_BUTT_BONES:
                    p_cand = BREAST_BUTT_BONES[bn][0]
                else:
                    p_cand = inferred_parent.get(bn) or skel.parent_names.get(bn) or (
                        extra_bone_parents.get(bn) if extra_bone_parents else None
                    )
                if p_cand not in rem:
                    selected_phys_raw.append(bn)
                    rem.remove(bn)
                    progressed = True
            if not progressed:
                bn = sorted(rem)[0]
                selected_phys_raw.append(bn)
                rem.remove(bn)
    else:
        inferred_parent = {}

    # Assign clean unique names & hashes to custom physics bones
    canonical_name_set = set(source_names_63)
    raw_to_safe_phys: dict[str, str] = {}
    used_names = set(canonical_name_set)
    used_hashes = {_murmur32_hd2(n) for n in canonical_name_set}

    for jb_raw in selected_phys_raw:
        safe = "".join(c if (c.isalnum() or c in "_.-") else "_" for c in jb_raw).strip("_") or "phys"
        while safe in used_names or _murmur32_hd2(safe) in used_hashes or _murmur32_hd2(safe) == 0:
            safe = f"{safe}_p"
        used_names.add(safe)
        used_hashes.add(_murmur32_hd2(safe))
        raw_to_safe_phys[jb_raw] = safe

    # ── 2. Skin all shapes in Skyrim world space -> scale to HD2 meters ─────
    posed_verts_list: list[np.ndarray] = []
    posed_norms_list: list[np.ndarray] = []
    global_min_z = float("inf")

    for shape, _mkey, _tog in shapes:
        if shape.bone_names:
            s_def = np.array([get_deform(bn) for bn in shape.bone_names], dtype=np.float64)
            if cfg.rig.use_dqs:
                vp, np_ = _dqs_skin(shape.vertices, shape.normals, shape.bone_indices, shape.bone_weights, s_def)
            else:
                vp, np_ = _lbs_skin(shape.vertices, shape.normals, shape.bone_indices, shape.bone_weights, s_def)
        else:
            vp = shape.vertices.copy()
            np_ = shape.normals.copy()

        vm = vp * s2m
        zmin = float(vm[:, 2].min()) if len(vm) else 0.0
        if zmin < global_min_z:
            global_min_z = zmin
        posed_verts_list.append(vm)
        posed_norms_list.append(np_)

    # Shift entire character + non-root skeleton uniformly along Z so boot/heel sole rests cleanly at Z = +0.002 m!
    ground_shift_m = (0.002 - global_min_z) if np.isfinite(global_min_z) else 0.0
    ground_vec = np.array([0.0, 0.0, ground_shift_m], dtype=np.float64)
    for vm in posed_verts_list:
        vm[:, 2] += ground_shift_m

    def pos_grounded(bname: str, fallback: np.ndarray) -> np.ndarray:
        pm = posed_skyrim_m(bname)
        return (pm + ground_vec) if pm is not None else fallback.copy()

    # ── 3. Build all 63 canonical HD2 bone positions from Skyrim female skeleton ──
    p_hips = pos_grounded("NPC Pelvis [Pelv]", src_P["hips"])
    p_sp1 = pos_grounded("NPC Spine [Spn0]", p_hips)
    p_sp2 = pos_grounded("NPC Spine1 [Spn1]", src_P["spine2"])
    p_chest = pos_grounded("NPC Spine2 [Spn2]", src_P["chest"])
    p_neck = pos_grounded("NPC Neck [Neck]", src_P["neck"])
    p_head = pos_grounded("NPC Head [Head]", src_P["head"])

    canon_pos: dict[str, np.ndarray] = {
        "root": np.array([0.0, 0.0, 0.0], dtype=np.float64),
        # CRITICAL: `boss` (flg=0x1 in source_block_63) is IAS's avatar world anchor; keeping `boss`
        # at `src_P["boss"]` stores the female hip height offset cleanly inside `hips`'s local transform
        # (matching VRC IAS reference rigs) so the character never sinks or floats at runtime!
        "boss": src_P["boss"].copy(),
        "hips": p_hips,
        "spine1": p_sp1,
        "spine2": p_sp2,
        "chest": p_chest,
        "neck": p_neck,
        "head": p_head,
        # Equipment attachment points follow our custom torso frame
        "support_mg": p_chest + (src_P["support_mg"] - src_P["chest"]),
        "attach_intelpad": p_sp1 + (src_P["attach_intelpad"] - src_P["spine1"]),
        "attach_samplepouch": p_sp1 + (src_P["attach_samplepouch"] - src_P["spine1"]),
    }

    for side, hp in (("L", "l"), ("R", "r")):
        p_cl = pos_grounded(f"NPC {side} Clavicle [{side}Clv]", src_P[f"{hp}_clavicle"])
        p_sh = pos_grounded(f"NPC {side} UpperArm [{side}Uar]", src_P[f"{hp}_shoulder"])
        p_el = pos_grounded(f"NPC {side} Forearm [{side}Lar]", src_P[f"{hp}_elbow"])
        p_ha = pos_grounded(f"NPC {side} Hand [{side}Hnd]", src_P[f"{hp}_hand"])

        # Place shoulder_twist at 40% along shoulder->elbow, and hand_twist at wrist pivot (matching HD2 & VRC IAS rigs!)
        p_sh_tw = p_sh + 0.40 * (p_el - p_sh)
        p_ha_tw = p_ha.copy()

        canon_pos[f"{hp}_clavicle"] = p_cl
        canon_pos[f"{hp}_shoulder"] = p_sh
        canon_pos[f"{hp}_shoulder_twist"] = p_sh_tw
        canon_pos[f"{hp}_elbow"] = p_el
        canon_pos[f"{hp}_hand_twist"] = p_ha_tw
        canon_pos[f"{hp}_hand"] = p_ha

        for f_idx, f_name in enumerate(_FINGER_PREFIXES):
            for j_idx in range(3):
                sk_f = f"NPC {side} Finger{f_idx}{j_idx} [{side}F{f_idx}{j_idx}]"
                hd2_f = f"{hp}_{f_name}_finger{j_idx + 1}"
                canon_pos[hd2_f] = pos_grounded(sk_f, src_P[hd2_f])

        p_th = pos_grounded(f"NPC {side} Thigh [{side}Thg]", src_P[f"{hp}_thigh"])
        p_kn = pos_grounded(f"NPC {side} Calf [{side}Clf]", src_P[f"{hp}_knee"])
        p_ft = pos_grounded(f"NPC {side} Foot [{side}ft ]", src_P[f"{hp}_foot"])
        p_toe_sk = pos_grounded(f"NPC {side} Toe0 [{side}Toe]", src_P[f"{hp}_ball"])
        # Skyrim Toe0 sits at the metatarsal ball; synthesize l_ball at Toe0 and l_toe 5.5 cm forward along toe axis
        toe_fwd = _normalize(src_P[f"{hp}_toe"] - src_P[f"{hp}_ball"])
        p_ball = p_ft + 0.85 * (p_toe_sk - p_ft)
        p_toe = p_ball + toe_fwd * 0.055

        canon_pos[f"{hp}_thigh"] = p_th
        canon_pos[f"{hp}_knee"] = p_kn
        canon_pos[f"{hp}_foot"] = p_ft
        canon_pos[f"{hp}_ball"] = p_ball
        canon_pos[f"{hp}_toe"] = p_toe

    canonical_world_col: dict[str, np.ndarray] = {}
    for nm in source_names_63:
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = src_R[nm]
        M[:3, 3] = canon_pos.get(nm, src_P[nm])
        canonical_world_col[nm] = M

    # ── 4. Build custom physics bones + synthetic _tip leaf nodes for 1-bone roots ──
    extra_bones: list[IasExtraBone] = []
    extra_by_name: dict[str, IasExtraBone] = {}
    children_count: dict[str, int] = {}

    for jb_raw in selected_phys_raw:
        safe = raw_to_safe_phys[jb_raw]
        if jb_raw in BREAST_BUTT_BONES:
            raw_par = BREAST_BUTT_BONES[jb_raw][0]
            if raw_par in raw_to_safe_phys:
                p_name = raw_to_safe_phys[raw_par]
            elif raw_par in canonical_name_set:
                p_name = raw_par
            else:
                p_name = _find_hd2_ancestor(jb_raw, skel, extra_bone_parents, cfg.rig.ias_preserve_twist_bones)
        else:
            cand_p = inferred_parent.get(jb_raw) or skel.parent_names.get(jb_raw) or (
                extra_bone_parents.get(jb_raw) if extra_bone_parents else None
            )
            if cand_p in raw_to_safe_phys:
                p_name = raw_to_safe_phys[cand_p]
            else:
                p_name = _find_hd2_ancestor(jb_raw, skel, extra_bone_parents, cfg.rig.ias_preserve_twist_bones)

        p_sk = phys_skyrim_pos[jb_raw]
        dm = get_deform(jb_raw)
        wpos = ((dm @ np.append(p_sk, 1.0))[:3]) * s2m + ground_vec

        # Guard against zero-length segment from parent (< 8 mm)
        par_pos = extra_by_name[p_name].world_pos if p_name in extra_by_name else canonical_world_col[p_name][:3, 3]
        if float(np.linalg.norm(wpos - par_pos)) < 0.008:
            wpos = par_pos + np.array([0.0, 0.02, -0.02], dtype=np.float64)

        eb = IasExtraBone(
            name=safe,
            name_hash=_murmur32_hd2(safe),
            parent_name=p_name,
            world_pos=wpos,
            is_synthetic_tip=False,
        )
        extra_bones.append(eb)
        extra_by_name[safe] = eb
        children_count[p_name] = children_count.get(p_name, 0) + 1

    # Insert a dedicated non-simulated `<name>_root` anchor bone (`sim=0`, `flags=0x120`) 2.5 cm behind
    # every canonical-parented physics root so Joint[0]'s +Y cone axis points 0.000 deg directly at Joint[1]
    # (matching VRC IAS `Breast_root.L` convention; prevents canonical bone +Y cone snapping!), AND append
    # `<name>_tip` leaf bones to 1-bone roots so every simulated bone has a true outgoing child segment!
    raw_by_safe = {v: k for k, v in raw_to_safe_phys.items()}
    final_extra_bones: list[IasExtraBone] = []
    for eb in extra_bones:
        if eb.parent_name in canonical_name_set:
            par_canon_pos = canonical_world_col[eb.parent_name][:3, 3]
            d_from_par = eb.world_pos - par_canon_pos
            d_len = float(np.linalg.norm(d_from_par))
            u_from_par = (d_from_par / d_len) if d_len > 1e-6 else np.array([0.0, 0.0, -1.0])
            back_step = min(0.025, max(0.010, d_len * 0.25))
            root_pos = eb.world_pos - u_from_par * back_step

            r_nm = f"{eb.name[:52]}_rt"
            while r_nm in used_names or _murmur32_hd2(r_nm) in used_hashes or _murmur32_hd2(r_nm) == 0:
                r_nm = f"{r_nm}_r"
            used_names.add(r_nm)
            used_hashes.add(_murmur32_hd2(r_nm))
            anchor_eb = IasExtraBone(
                name=r_nm,
                name_hash=_murmur32_hd2(r_nm),
                parent_name=eb.parent_name,
                world_pos=root_pos,
                is_synthetic_tip=False,
                is_chain_anchor=True,
            )
            final_extra_bones.append(anchor_eb)
            eb.parent_name = r_nm

        final_extra_bones.append(eb)

        if children_count.get(eb.name, 0) == 0:
            raw_nm = raw_by_safe.get(eb.name, "")
            if raw_nm in BREAST_BUTT_BONES:
                off_vec = np.array(BREAST_BUTT_BONES[raw_nm][1], dtype=np.float64)
            else:
                off_vec = np.array([0.0, 0.0, -0.055], dtype=np.float64)
            tip_nm = f"{eb.name[:52]}_tp"
            while tip_nm in used_names or _murmur32_hd2(tip_nm) in used_hashes or _murmur32_hd2(tip_nm) == 0:
                tip_nm = f"{tip_nm}_t"
            used_names.add(tip_nm)
            used_hashes.add(_murmur32_hd2(tip_nm))
            final_extra_bones.append(IasExtraBone(
                name=tip_nm,
                name_hash=_murmur32_hd2(tip_nm),
                parent_name=eb.name,
                world_pos=eb.world_pos + off_vec,
                is_synthetic_tip=True,
                is_chain_anchor=False,
            ))
    extra_bones = final_extra_bones

    # ── 5. Build 4-influence snapped weights (k/2048) for every shape ───────
    posed_shapes: list[IasPosedShape] = []
    head_hash = _murmur32_hd2("head")
    hips_hash = _murmur32_hd2("hips")
    neck_z = float(canon_pos["neck"][2])

    for idx_s, (shape, mkey, _tog) in enumerate(shapes):
        vm = posed_verts_list[idx_s]
        nm_arr = posed_norms_list[idx_s]
        n_v = len(vm)

        local_hashes: list[int] = []
        for bn in shape.bone_names:
            if bn in raw_to_safe_phys:
                h = extra_by_name[raw_to_safe_phys[bn]].name_hash
            else:
                hd2_nm = _find_hd2_ancestor(bn, skel, extra_bone_parents, cfg.rig.ias_preserve_twist_bones)
                h = _murmur32_hd2(hd2_nm)
            local_hashes.append(h)

        out_h = np.zeros((n_v, 4), dtype=np.uint32)
        out_w = np.zeros((n_v, 4), dtype=np.float32)

        if local_hashes:
            h_arr = np.array(local_hashes, dtype=np.int64)
            raw_bi = shape.bone_indices
            raw_bw = shape.bone_weights.astype(np.float64)
            valid_m = (raw_bi >= 0) & (raw_bi < len(h_arr)) & (raw_bw > 1e-6)
            mapped_h = np.where(valid_m, h_arr[np.clip(raw_bi, 0, len(h_arr) - 1)], -1)
            mapped_w = np.where(valid_m, raw_bw, 0.0)

            # Merge duplicate target bone hashes across the 4 NIF slots
            for s1 in range(4):
                for s2 in range(s1 + 1, 4):
                    dup = (mapped_h[:, s1] >= 0) & (mapped_h[:, s1] == mapped_h[:, s2])
                    if np.any(dup):
                        mapped_w[dup, s1] += mapped_w[dup, s2]
                        mapped_w[dup, s2] = 0.0
                        mapped_h[dup, s2] = -1

            # Sort descending by weight across all 4 slots
            order = np.argsort(-mapped_w, axis=1)
            rows = np.arange(n_v)[:, None]
            top_h = mapped_h[rows, order]
            top_w = mapped_w[rows, order]
            wsum = top_w.sum(axis=1, keepdims=True)

            unw = wsum[:, 0] < 1e-6
            if np.any(unw):
                fb_h = np.where(vm[unw, 2] >= neck_z - 0.04, head_hash, hips_hash)
                top_h[unw, 0] = fb_h
                top_w[unw, 0] = 1.0
                top_h[unw, 1:] = -1
                top_w[unw, 1:] = 0.0
                wsum = top_w.sum(axis=1, keepdims=True)

            # Snap weights to k/2048 so float16 sum is strictly 1.0 (matches RetargetedMeshBuilder.cs)
            norm_w = top_w / np.maximum(wsum, 1e-9)
            scaled = np.rint(norm_w * 2048.0).astype(np.int32)
            scaled = np.where(top_h >= 0, scaled, 0)
            drift = 2048 - scaled.sum(axis=1)
            # Add rounding drift to slot 0 (largest weight)
            scaled[:, 0] += drift
            scaled = np.clip(scaled, 0, 2048)

            out_h = np.where(scaled > 0, np.maximum(top_h, 0), 0).astype(np.uint32)
            out_w = (scaled.astype(np.float32)) / 2048.0
        else:
            fb_h = np.where(vm[:, 2] >= neck_z - 0.04, head_hash, hips_hash).astype(np.uint32)
            out_h[:, 0] = fb_h
            out_w[:, 0] = 1.0

        posed_shapes.append(IasPosedShape(
            material_name=mkey,
            vertices=vm,
            normals=nm_arr,
            uvs=shape.uvs.astype(np.float64),
            triangles=shape.triangles.astype(np.int32),
            inf_hashes=out_h,
            inf_weights=out_w,
        ))

    sh_w = float(abs(canon_pos["l_shoulder"][0]) + abs(canon_pos["r_shoulder"][0]))
    arm_len = float(np.linalg.norm(canon_pos["l_elbow"] - canon_pos["l_shoulder"]) + np.linalg.norm(canon_pos["l_hand"] - canon_pos["l_elbow"]))
    diagnostics.append(
        f"IAS custom Skyrim skeleton built: shoulder_span={sh_w:.3f}m (vanilla=0.420m), "
        f"arm_len={arm_len:.3f}m (vanilla=0.590m), head_z={canon_pos['head'][2]:.3f}m, "
        f"hips_z={canon_pos['hips'][2]:.3f}m, foot_z={canon_pos['l_foot'][2]:.3f}m, "
        f"ground_shift={ground_shift_m:+.4f}m, custom_phys_nodes={len(extra_bones)}"
    )

    return IasCustomRigData(
        canonical_world_col=canonical_world_col,
        extra_bones=extra_bones,
        posed_shapes=posed_shapes,
        jiggle_bone_names=[eb.name for eb in extra_bones],
        ground_shift_m=ground_shift_m,
        diagnostics=diagnostics,
    )


# ── Stingray Unit Binary Rewriter for Custom IAS Skeleton ───────────────────

def _col_to_row16(M_col: np.ndarray) -> tuple[float, ...]:
    """Convert 4x4 column-vector matrix to Stingray 16-float row-vector tuple."""
    R_row = M_col[:3, :3].T
    tx, ty, tz = float(M_col[0, 3]), float(M_col[1, 3]), float(M_col[2, 3])
    return (
        float(R_row[0, 0]), float(R_row[0, 1]), float(R_row[0, 2]), 0.0,
        float(R_row[1, 0]), float(R_row[1, 1]), float(R_row[1, 2]), 0.0,
        float(R_row[2, 0]), float(R_row[2, 1]), float(R_row[2, 2]), 0.0,
        tx, ty, tz, 1.0,
    )


def _local_from_world_col(W_child: np.ndarray, W_parent: np.ndarray | None) -> tuple[tuple[float, ...], tuple[float, float, float]]:
    """Compute Stingray row-vector `(local_rot9, local_pos3)` satisfying `W_row_child = Local_row @ W_row_parent`."""
    if W_parent is None:
        L_col = W_child
    else:
        R_p = W_parent[:3, :3]
        t_p = W_parent[:3, 3]
        L_col = np.eye(4, dtype=np.float64)
        L_col[:3, :3] = R_p.T @ W_child[:3, :3]
        L_col[:3, 3] = R_p.T @ (W_child[:3, 3] - t_p)
    R_row = L_col[:3, :3].T.reshape(-1)
    rot9 = tuple(float(x) for x in R_row)
    pos3 = (float(L_col[0, 3]), float(L_col[1, 3]), float(L_col[2, 3]))
    return rot9, pos3


def _invert_rigid_row16_bytes(w_row16: tuple[float, ...]) -> bytes:
    """Invert a rigid 4x4 row-vector matrix into 64-byte row-vector InverseBindMatrix (`B @ W == I`)."""
    W_row = np.array(w_row16, dtype=np.float64).reshape(4, 4)
    inv_row = np.linalg.inv(W_row).astype(np.float32)
    return inv_row.tobytes()


def _shift_toc_header_offsets(toc: bytearray, header_offsets: tuple[int, ...], threshold: int, delta: int) -> None:
    if delta == 0:
        return
    for ho in header_offsets:
        val = struct.unpack_from("<I", toc, ho)[0]
        if val != 0 and val >= threshold:
            struct.pack_into("<I", toc, ho, int(val + delta))


def rewrite_vpk2patch_units_for_ias_rig(
    vpk2patch_mod_dir: Path,
    unit_by_hex: dict[str, Any],  # hex -> PatchEntryPayload
    rig_data: IasCustomRigData,
    source_names_63: list[str],
) -> tuple[dict[str, Any], list[str]]:
    """Return a new dict `hex -> PatchEntryPayload` where every `vpk2patch` Unit has been upgraded
    in-memory to our genuine Skyrim custom skeleton, 4-slot weights, and un-warped female geometry!
    """
    from .ias_exporter import PatchEntryPayload

    logs: list[str] = []
    secs_path = vpk2patch_mod_dir / "sections.json"
    if not secs_path.is_file():
        raise FileNotFoundError(f"Missing sections.json in {vpk2patch_mod_dir}")
    secs_doc = json.loads(secs_path.read_text(encoding="utf-8"))

    # Pre-index source triangles per material name with UvTileNormalizer-wrapped UVs + 3D centroid!
    mat_to_shapes: dict[str, list[IasPosedShape]] = {}
    for ps in rig_data.posed_shapes:
        mat_to_shapes.setdefault(ps.material_name, []).append(ps)

    def _periodic_uv_only(tri_uv_3x2: np.ndarray) -> np.ndarray:
        """12D periodic UV embedding invariant to any integer UvTileNormalizer shift (u+du, v+dv)."""
        ang = (tri_uv_3x2.reshape(len(tri_uv_3x2), 6)) * (2.0 * math.pi)
        return np.hstack([np.cos(ang), np.sin(ang)]) * (1.0 / (2.0 * math.pi))

    mat_trees: dict[str, tuple[cKDTree, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    claimed_by_mat: dict[str, np.ndarray] = {}
    for mname, pshapes in mat_to_shapes.items():
        all_v = []
        all_n = []
        all_h = []
        all_w = []
        all_uv = []
        all_t = []
        v_off = 0
        for ps in pshapes:
            all_v.append(ps.vertices)
            all_n.append(ps.normals)
            all_h.append(ps.inf_hashes)
            all_w.append(ps.inf_weights)
            all_uv.append(ps.uvs)
            all_t.append(ps.triangles + v_off)
            v_off += len(ps.vertices)
        V = np.vstack(all_v)
        N = np.vstack(all_n)
        H = np.vstack(all_h)
        W = np.vstack(all_w)
        UV = np.vstack(all_uv)
        T = np.vstack(all_t)

        uv_feats = _periodic_uv_only(UV[T])
        tri_cents = V[T].mean(axis=1)
        mat_trees[mname] = (cKDTree(uv_feats), T, V, N, H, W, tri_cents)
        claimed_by_mat[mname] = np.zeros(len(T), dtype=bool)

    canon_hash_to_name = {_murmur32_hd2(nm): nm for nm in source_names_63}
    extra_by_hash = {eb.name_hash: eb for eb in rig_data.extra_bones}
    extra_by_name = {eb.name: eb for eb in rig_data.extra_bones}

    out_units: dict[str, Any] = dict(unit_by_hex)

    for umeta in secs_doc.get("units", []):
        uhex = str(umeta.get("fileId", "")).lower()
        if uhex not in unit_by_hex:
            continue
        orig_ent = unit_by_hex[uhex]
        toc = bytearray(orig_ent.toc_data)
        gpu = bytearray(orig_ent.gpu_data)

        # ── A. Parse Stream#0 & MeshInfo on original Unit ───────────────────
        ver = struct.unpack_from("<I", toc, 0x2C)[0]
        stream_info_off = struct.unpack_from("<I", toc, 0x5C)[0]
        mesh_info_off = struct.unpack_from("<I", toc, 0x64)[0]
        st0_rel = struct.unpack_from("<I", toc, stream_info_off + 4)[0]
        st0_at = stream_info_off + st0_rel

        num_comps = struct.unpack_from("<Q", toc, st0_at + 328)[0]
        st0_verts, st0_stride = struct.unpack_from("<II", toc, st0_at + 352)
        st0_indices, st0_idx_type = struct.unpack_from("<II", toc, st0_at + 392)
        st0_vo, st0_vs, st0_io, st0_isz = struct.unpack_from("<IIII", toc, st0_at + 416)

        fmt_sizes = {0: 4, 1: 8, 2: 12, 3: 16, 4: 4, 24: 16, 28: 4, 29: 4, 30: 4, 33: 4, 35: 8}
        comps: list[tuple[int, int, int, int, int]] = []  # (kind, fmt, idx, byte_off, byte_sz)
        cur_b = 0
        for ci in range(num_comps):
            kind, fmt, cidx, _ = struct.unpack_from("<IIIQ", toc, st0_at + 8 + 20 * ci)
            eff_fmt = (fmt + 4) if (ver in (1, 10800436, 10800437) and fmt > 16) else fmt
            bsz = fmt_sizes[eff_fmt]
            comps.append((kind, eff_fmt, cidx, cur_b, bsz))
            cur_b += bsz

        pos_comp = next(c for c in comps if c[0] == 0 and c[2] == 0)
        nrm_comp = next(c for c in comps if c[0] == 1 and c[2] == 0)
        uv0_comp = next(c for c in comps if c[0] == 4 and c[2] == 0)
        bw_comp = next(c for c in comps if c[0] == 7 and c[2] == 0)
        bi_comps = [c for c in comps if c[0] == 6]

        # Locate visual LOD meshes using Stream#0
        m_cnt = struct.unpack_from("<I", toc, mesh_info_off)[0]
        vis_meshes: list[tuple[int, int, int, list[tuple[int, int]]]] = []  # (mi, v_off, v_cnt, [(i_off, i_cnt), ...])
        for mi in range(m_cnt):
            m_rel = struct.unpack_from("<I", toc, mesh_info_off + 4 + mi * 4)[0]
            m_at = mesh_info_off + m_rel
            st_i = struct.unpack_from("<I", toc, m_at + 60)[0]
            nsec, sec_o = struct.unpack_from("<II", toc, m_at + 120)
            if st_i == 0 and nsec > 0:
                sec_list = []
                v_off0 = 0
                v_cnt0 = 0
                for si in range(nsec):
                    _, vo_s, vc_s, io_s, ic_s, _ = struct.unpack_from("<6I", toc, m_at + sec_o + 24 * si)
                    if si == 0:
                        v_off0, v_cnt0 = vo_s, vc_s
                    sec_list.append((io_s, ic_s))
                vis_meshes.append((mi, v_off0, v_cnt0, sec_list))

        if not vis_meshes:
            continue

        # Pick the visual mesh with full triangle counts (all LODs in vpk2patch are identical)
        _, base_vo, base_vc, base_secs = vis_meshes[0]
        vbuf_all = np.frombuffer(
            gpu, dtype=np.uint8, count=st0_verts * st0_stride, offset=st0_vo
        ).reshape(st0_verts, st0_stride).copy()
        vbuf0 = vbuf_all[base_vo : base_vo + base_vc]

        # Decode existing Unit positions & UV0 for exact triangle correspondence
        u_pos = vbuf0[:, pos_comp[3] : pos_comp[3] + 12].copy().view(np.float32).reshape(base_vc, 3).astype(np.float64)
        if uv0_comp[1] == 1:  # vec2_float
            u_uv0 = vbuf0[:, uv0_comp[3] : uv0_comp[3] + 8].copy().view(np.float32).reshape(base_vc, 2).astype(np.float64)
        else:  # vec2_half (33)
            u_uv0 = vbuf0[:, uv0_comp[3] : uv0_comp[3] + 4].copy().view(np.float16).reshape(base_vc, 2).astype(np.float64)

        idx_dtype = np.uint32 if st0_idx_type == 1 else np.uint16
        ibuf = np.frombuffer(gpu, dtype=idx_dtype, count=st0_indices, offset=st0_io).astype(np.int32)

        # ── B. Map every vertex 0..base_vc-1 to its exact Skyrim custom-rig vertex ──
        new_pos = u_pos.copy()
        new_nrm = np.zeros((base_vc, 3), dtype=np.float64)
        new_nrm[:, 1] = 1.0
        new_h = np.zeros((base_vc, 4), dtype=np.uint32)
        new_w = np.zeros((base_vc, 4), dtype=np.float32)
        matched_mask = np.zeros(base_vc, dtype=bool)

        sec_metas = umeta.get("sections", [])
        for si, (io_s, ic_s) in enumerate(base_secs):
            if ic_s <= 0 or si >= len(sec_metas):
                continue
            src_mat_name = str(sec_metas[si].get("sourceMaterial", ""))
            if src_mat_name not in mat_trees:
                continue
            tree, T_src, V_src, N_src, H_src, W_src, C_src = mat_trees[src_mat_name]
            claimed = claimed_by_mat[src_mat_name]

            # Note: source_writer.py flipped (0,2,1) for Valve CW VTX, and RetargetedMeshBuilder.cs
            # flipped (0,2,1) back to (0,1,2), so `raw_tris` is ALREADY in exact (0,1,2) CCW corner order!
            raw_tris = ibuf[io_s : io_s + ic_s].reshape(-1, 3)

            if len(raw_tris) == len(T_src):
                matched_src_tris = T_src
                claimed[:] = True
            else:
                # Stage 1: Exact periodic UV lookup (never polluted by male->female 3D limb shifts!)
                uv_tol = 2.5e-4 if uv0_comp[1] == 1 else 4.0e-3
                q_uv_feats = _periodic_uv_only(u_uv0[raw_tris])
                k_cand = min(16, len(T_src))
                d_k, i_k = tree.query(q_uv_feats, k=k_cand, workers=-1)
                if k_cand == 1:
                    d_k = d_k[:, None]
                    i_k = i_k[:, None]

                u_cents = u_pos[raw_tris].mean(axis=1)
                chosen_idx = np.empty(len(raw_tris), dtype=np.int64)
                # Fast path for unique exact-UV triangles (second-best UV dist > uv_tol)
                unique_uv = (k_cand == 1) | ((d_k[:, 0] <= uv_tol) & (d_k[:, 1] > uv_tol * 2.0))
                prev_t = -1
                for ti_r in range(len(raw_tris)):
                    if unique_uv[ti_r] and not claimed[i_k[ti_r, 0]]:
                        best_c = int(i_k[ti_r, 0])
                    else:
                        # Ambiguous twin/stud/mirrored UV -> tie-break by unclaimed, L/R sign, monotonic order & 3D proximity!
                        d0 = float(d_k[ti_r, 0])
                        lim = max(uv_tol, d0 + 1e-4)
                        cands = [int(i_k[ti_r, c]) for c in range(k_cand) if float(d_k[ti_r, c]) <= lim]
                        uncl = [c for c in cands if not claimed[c]]
                        if uncl:
                            cands = uncl
                        ux, uy, uz = float(u_cents[ti_r, 0]), float(u_cents[ti_r, 1]), float(u_cents[ti_r, 2])
                        if abs(ux) > 0.025:
                            same_side = [c for c in cands if (C_src[c, 0] * ux) >= -0.005]
                            if same_side:
                                cands = same_side
                        # Prefer monotonic ascending index (`SourceSegmentation.cs` sorted order) when close in 3D
                        best_c = min(
                            cands,
                            key=lambda c: (
                                (0.0 if c > prev_t else 0.08)
                                + float(np.linalg.norm(C_src[c] - u_cents[ti_r]))
                            ),
                        )
                    chosen_idx[ti_r] = best_c
                    claimed[best_c] = True
                    prev_t = best_c

                matched_src_tris = T_src[chosen_idx]

            u_flat = raw_tris.reshape(-1)
            s_flat = matched_src_tris.reshape(-1)
            new_pos[u_flat] = V_src[s_flat]
            new_nrm[u_flat] = N_src[s_flat]
            new_h[u_flat] = H_src[s_flat]
            new_w[u_flat] = W_src[s_flat]
            matched_mask[u_flat] = True

        # Fallback for any unreferenced isolated vertices (if any)
        if not np.all(matched_mask):
            unm = ~matched_mask
            new_h[unm, 0] = _murmur32_hd2("hips")
            new_w[unm, 0] = 1.0

        # ── C. Rebuild TransformInfo (63 custom Skyrim bones + Unit's required physics chains) ──
        t_off = struct.unpack_from("<I", toc, 0x34)[0]
        old_t_cnt, t_res0, t_res1, t_res2 = struct.unpack_from("<4I", toc, t_off)
        old_loc_off = t_off + 16
        old_mat_off = old_loc_off + old_t_cnt * 64
        old_ent_off = old_mat_off + old_t_cnt * 64
        old_hsh_off = old_ent_off + old_t_cnt * 4

        old_hashes = list(struct.unpack_from(f"<{old_t_cnt}I", toc, old_hsh_off))
        old_links = [struct.unpack_from("<HH", toc, old_ent_off + i * 4) for i in range(old_t_cnt)]

        # Collect MeshInfo.TransformIndex values so every mesh transform node (+ its ancestors) is preserved,
        # while ALL old vpk2patch extra jiggle nodes are cleanly stripped before appending our custom physics chains!
        mesh_xf_indices: set[int] = {0}
        for mi in range(m_cnt):
            m_rel = struct.unpack_from("<I", toc, mesh_info_off + 4 + mi * 4)[0]
            xf_i = struct.unpack_from("<I", toc, mesh_info_off + m_rel + 48)[0]
            if xf_i < old_t_cnt:
                mesh_xf_indices.add(int(xf_i))

        keep_old_set: set[int] = set(mesh_xf_indices)
        for i, h in enumerate(old_hashes):
            if h in canon_hash_to_name:
                keep_old_set.add(i)
        # Include all parent ancestors of kept nodes
        for seed_i in list(keep_old_set):
            cur_i = seed_i
            seen_anc: set[int] = set()
            while cur_i not in seen_anc and 0 <= cur_i < old_t_cnt:
                seen_anc.add(cur_i)
                keep_old_set.add(cur_i)
                par_i = old_links[cur_i][1]
                if par_i == cur_i or par_i >= old_t_cnt:
                    break
                cur_i = par_i

        old_to_new_idx: dict[int, int] = {}
        new_locals: list[tuple[tuple[float, ...], tuple[float, float, float], tuple[float, float, float], float]] = []
        new_worlds_col: list[np.ndarray] = []
        new_worlds_row: list[tuple[float, ...]] = []
        new_entries: list[tuple[int, int]] = []
        new_hashes: list[int] = []
        hash_to_node_idx: dict[int, int] = {}

        for i in sorted(keep_old_set):
            wv = struct.unpack_from("<16f", toc, old_mat_off + i * 64)
            inc, old_par = old_links[i]
            nh = old_hashes[i]
            # Deduplicate if donor ever had two identical canonical hashes
            if nh in canon_hash_to_name and nh in hash_to_node_idx:
                old_to_new_idx[i] = hash_to_node_idx[nh]
                continue
            new_i = len(new_hashes)
            old_to_new_idx[i] = new_i
            if new_i == 0:
                inc, par = 0, 0
            elif old_par == i or old_par not in old_to_new_idx:
                inc, par = 1, 0
            else:
                inc, par = 1, old_to_new_idx[old_par]

            if nh in canon_hash_to_name:
                cname = canon_hash_to_name[nh]
                W_col = rig_data.canonical_world_col[cname].copy()
            else:
                W_col = np.array(wv, dtype=np.float64).reshape(4, 4).T

            W_par = new_worlds_col[par] if (new_i > 0 and par < len(new_worlds_col) and par != new_i) else None
            rot9, pos3 = _local_from_world_col(W_col, W_par)
            new_locals.append((rot9, pos3, (1.0, 1.0, 1.0), 0.0))
            new_worlds_col.append(W_col)
            new_worlds_row.append(_col_to_row16(W_col))
            new_entries.append((inc, par))
            new_hashes.append(nh)
            hash_to_node_idx[nh] = new_i

        # Determine which custom physics bones (+ ancestors + synthetic _tip children!) are needed on THIS Unit
        referenced_hashes = set(int(x) for x in np.unique(new_h[new_w > 0.0]))
        needed_extra_names: set[str] = set()
        for h_val in referenced_hashes:
            if h_val in extra_by_hash:
                cur_eb: IasExtraBone | None = extra_by_hash[h_val]
                while cur_eb is not None and cur_eb.name not in needed_extra_names:
                    needed_extra_names.add(cur_eb.name)
                    cur_eb = extra_by_name.get(cur_eb.parent_name)

        # Pull in synthetic _tip children (and direct physics descendants along active chains) so HD2PHY1 gets >=3-node chains!
        changed_extra = True
        while changed_extra:
            changed_extra = False
            for eb in rig_data.extra_bones:
                if eb.parent_name in needed_extra_names and eb.name not in needed_extra_names:
                    if len(new_hashes) + len(needed_extra_names) < 248:
                        needed_extra_names.add(eb.name)
                        changed_extra = True

        # Build child lookup among needed extra physics bones so each physics bone's +Y axis points
        # along its outgoing chain segment (matching VRC/Blender HD2PHY1 convention `(0, 1, 0)`!)
        needed_first_child: dict[str, IasExtraBone] = {}
        for eb in rig_data.extra_bones:
            if eb.name in needed_extra_names and eb.parent_name in needed_extra_names:
                needed_first_child.setdefault(eb.parent_name, eb)

        for eb in rig_data.extra_bones:
            if eb.name not in needed_extra_names:
                continue
            par_h = _murmur32_hd2(eb.parent_name)
            par_idx = hash_to_node_idx[par_h]
            W_par = new_worlds_col[par_idx]

            ch_eb = needed_first_child.get(eb.name)
            if ch_eb is not None:
                d_seg = ch_eb.world_pos - eb.world_pos
            else:
                d_seg = eb.world_pos - W_par[:3, 3]
            seg_len = float(np.linalg.norm(d_seg))
            if seg_len > 1e-6:
                y_ax = d_seg / seg_len
                hint = np.array([0.0, 0.0, 1.0]) if abs(float(y_ax[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
                x_ax = _normalize(np.cross(y_ax, hint))
                z_ax = _normalize(np.cross(x_ax, y_ax))
                W_col = np.eye(4, dtype=np.float64)
                W_col[:3, 0] = x_ax
                W_col[:3, 1] = y_ax
                W_col[:3, 2] = z_ax
                W_col[:3, 3] = eb.world_pos
            else:
                W_col = W_par.copy()
                W_col[:3, 3] = eb.world_pos

            rot9, pos3 = _local_from_world_col(W_col, W_par)
            n_idx = len(new_hashes)
            new_locals.append((rot9, pos3, (1.0, 1.0, 1.0), 0.0))
            new_worlds_col.append(W_col)
            new_worlds_row.append(_col_to_row16(W_col))
            new_entries.append((1, par_idx))
            new_hashes.append(eb.name_hash)
            hash_to_node_idx[eb.name_hash] = n_idx

        # Serialize new TransformInfo & relocate cleanly in `toc` (16-byte aligned)
        new_t_cnt = len(new_hashes)
        t_buf = bytearray(16 + new_t_cnt * 136)
        struct.pack_into("<4I", t_buf, 0, new_t_cnt, t_res0, t_res1, t_res2)
        m_start = 16 + new_t_cnt * 64
        e_start = m_start + new_t_cnt * 64
        h_start = e_start + new_t_cnt * 4
        for i in range(new_t_cnt):
            rot9, pos3, sc3, pad_f = new_locals[i]
            struct.pack_into("<9f3f3ff", t_buf, 16 + i * 64, *rot9, *pos3, *sc3, pad_f)
            struct.pack_into("<16f", t_buf, m_start + i * 64, *new_worlds_row[i])
            struct.pack_into("<HH", t_buf, e_start + i * 4, new_entries[i][0], new_entries[i][1])
            struct.pack_into("<I", t_buf, h_start + i * 4, new_hashes[i])
        while len(t_buf) % 16 != 0:
            t_buf.append(0)

        old_t_end_aligned = ((t_off + 16 + old_t_cnt * 136) + 15) & ~15
        t_delta = len(t_buf) - (old_t_end_aligned - t_off)
        toc = bytearray(bytes(toc[:t_off]) + bytes(t_buf) + bytes(toc[old_t_end_aligned:]))
        _shift_toc_header_offsets(toc, (0x4C, 0x50, 0x54, 0x58, 0x5C, 0x60, 0x64, 0x70), old_t_end_aligned, t_delta)

        # ── D. Rebuild BoneInfo palette + exact InverseBindMatrices & relocate cleanly ──
        # Collect sorted unique bone hashes actually weighted on this Unit
        active_hashes = sorted(set(int(x) for x in np.unique(new_h[new_w > 0.0])) & set(hash_to_node_idx.keys()))
        if not active_hashes:
            active_hashes = [_murmur32_hd2("hips")]
        real_indices = [hash_to_node_idx[h] for h in active_hashes]
        hash_to_pal_slot = {h: slot_i for slot_i, h in enumerate(active_hashes)}
        ibm_bytes_list = [_invert_rigid_row16_bytes(new_worlds_row[ri]) for ri in real_indices]

        bone_info_off = struct.unpack_from("<I", toc, 0x58)[0]
        stream_info_off = struct.unpack_from("<I", toc, 0x5C)[0]
        bi_cnt = struct.unpack_from("<I", toc, bone_info_off)[0]

        # Preserve exact `remap_count` of each BoneInfo record from donor Unit
        remap_counts: list[int] = []
        for bi_i in range(bi_cnt):
            rel = struct.unpack_from("<I", toc, bone_info_off + 4 + bi_i * 4)[0]
            at = bone_info_off + rel
            rmo = struct.unpack_from("<I", toc, at + 12)[0]
            rm_c = struct.unpack_from("<I", toc, at + rmo)[0]
            remap_counts.append(max(1, rm_c))

        nb_pal = len(real_indices)
        pal_identity = list(range(nb_pal))
        bi_payloads: list[bytes] = []
        for rm_c in remap_counts:
            mat_o = 16
            ri_o = mat_o + nb_pal * 64
            rm_o = ri_o + nb_pal * 4
            rm_tbl_sz = 4 + rm_c * 8
            pay = bytearray(rm_o + rm_tbl_sz + rm_c * nb_pal * 4)
            struct.pack_into("<4I", pay, 0, nb_pal, mat_o, ri_o, rm_o)
            for k in range(nb_pal):
                pay[mat_o + k * 64 : mat_o + (k + 1) * 64] = ibm_bytes_list[k]
                struct.pack_into("<I", pay, ri_o + k * 4, real_indices[k])
            struct.pack_into("<I", pay, rm_o, rm_c)
            val_cursor = rm_tbl_sz
            for r_i in range(rm_c):
                struct.pack_into("<II", pay, rm_o + 4 + r_i * 8, val_cursor, nb_pal)
                struct.pack_into(f"<{nb_pal}I", pay, rm_o + val_cursor, *pal_identity)
                val_cursor += nb_pal * 4
            bi_payloads.append(bytes(pay))

        bi_block = bytearray()
        bi_block.extend(struct.pack("<I", len(bi_payloads)))
        rel_cur = 4 + len(bi_payloads) * 4
        for pay in bi_payloads:
            bi_block.extend(struct.pack("<I", rel_cur))
            rel_cur += len(pay)
        for pay in bi_payloads:
            bi_block.extend(pay)
        while len(bi_block) % 16 != 0:
            bi_block.append(0)

        old_bi_len = stream_info_off - bone_info_off
        bi_delta = len(bi_block) - old_bi_len
        toc = bytearray(bytes(toc[:bone_info_off]) + bytes(bi_block) + bytes(toc[stream_info_off:]))
        _shift_toc_header_offsets(toc, (0x5C, 0x60, 0x64, 0x70), stream_info_off, bi_delta)

        # ── E. Encode new vertices into Stream#0 (all LOD slices) & update CullingBounds ──
        pos_f32 = new_pos.astype(np.float32)
        oct_u32 = _encode_oct_normals_vec(new_nrm)
        bw_f16 = new_w.astype(np.float16)

        pal_idx_arr = np.zeros((base_vc, 4), dtype=np.uint32)
        for slot_k in range(4):
            col_h = new_h[:, slot_k]
            col_w = new_w[:, slot_k]
            for h_val, p_slot in hash_to_pal_slot.items():
                m_h = (col_w > 0.0) & (col_h == h_val)
                if np.any(m_h):
                    pal_idx_arr[m_h, slot_k] = p_slot

        updated_slice = vbuf0.copy()
        updated_slice[:, pos_comp[3] : pos_comp[3] + 12] = pos_f32.view(np.uint8).reshape(base_vc, 12)
        updated_slice[:, nrm_comp[3] : nrm_comp[3] + 4] = oct_u32.view(np.uint8).reshape(base_vc, 4)
        updated_slice[:, bw_comp[3] : bw_comp[3] + 8] = bw_f16.view(np.uint8).reshape(base_vc, 8)
        for bic in bi_comps:
            if bic[1] == 28:  # vec4_uint8
                updated_slice[:, bic[3] : bic[3] + 4] = pal_idx_arr.astype(np.uint8)
            elif bic[1] == 24:  # vec4_uint32
                updated_slice[:, bic[3] : bic[3] + 16] = pal_idx_arr.astype(np.uint32).view(np.uint8).reshape(base_vc, 16)

        for _mi, vo_s, vc_s, _ in vis_meshes:
            if vc_s == base_vc:
                vbuf_all[vo_s : vo_s + vc_s] = updated_slice

        gpu[st0_vo : st0_vo + st0_verts * st0_stride] = vbuf_all.tobytes()

        # Update MeshInfo TransformIndex (after TransformInfo compaction) & CullingBounds
        mesh_info_off_new = struct.unpack_from("<I", toc, 0x64)[0]
        for mi_all in range(m_cnt):
            m_rel_a = struct.unpack_from("<I", toc, mesh_info_off_new + 4 + mi_all * 4)[0]
            m_at_a = mesh_info_off_new + m_rel_a
            old_xf_a = struct.unpack_from("<I", toc, m_at_a + 48)[0]
            if old_xf_a in old_to_new_idx:
                struct.pack_into("<I", toc, m_at_a + 48, old_to_new_idx[old_xf_a])

        min_xyz = pos_f32.min(axis=0) - 0.15
        max_xyz = pos_f32.max(axis=0) + 0.15
        max_rad = float(np.sqrt((pos_f32 ** 2).sum(axis=1)).max()) + 0.20
        for mi, _vo, _vc, _ in vis_meshes:
            m_rel = struct.unpack_from("<I", toc, mesh_info_off_new + 4 + mi * 4)[0]
            m_at = mesh_info_off_new + m_rel
            struct.pack_into(
                "<7f", toc, m_at + 8,
                float(min_xyz[0]), float(min_xyz[1]), float(min_xyz[2]),
                float(max_xyz[0]), float(max_xyz[1]), float(max_xyz[2]),
                max_rad,
            )

        out_units[uhex] = PatchEntryPayload(
            file_id=orig_ent.file_id,
            type_id=orig_ent.type_id,
            toc_data=bytes(toc),
            stream_data=orig_ent.stream_data,
            gpu_data=bytes(gpu),
            unk1=orig_ent.unk1,
            unk2=orig_ent.unk2,
            unk3=orig_ent.unk3,
            unk4=orig_ent.unk4,
        )
        logs.append(
            f"Upgraded IAS Unit {uhex} ({umeta.get('slot')}): verts={base_vc}, "
            f"transform_nodes={new_t_cnt}, skin_palette={nb_pal}, extra_phys={len(needed_extra_names)}"
        )

    return out_units, logs


def extract_ias_unique_slot_meshes(
    ias_patch_dir: Path,
    published_units: dict[str, str],  # "domain:slot:src_hex" -> pub_hex
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Read back 1 published IAS Unit per slot directly from `<archive>.patch_0` for visual verification."""
    from .ias_exporter import TYPE_UNIT, parse_patch_toc

    want_pub_to_slot: dict[int, str] = {}
    seen_slots: set[str] = set()
    for key, pub_hex in published_units.items():
        parts = key.split(":")
        if len(parts) < 2:
            continue
        slot_nm = parts[1]
        if slot_nm.startswith("_") or slot_nm in seen_slots:
            continue
        seen_slots.add(slot_nm)
        want_pub_to_slot[int(pub_hex, 16)] = slot_nm

    meshes: list[tuple[str, np.ndarray, np.ndarray]] = []
    for pf in sorted(ias_patch_dir.glob("*.patch_0")):
        if pf.name.lower().startswith("9ba626afa44a3aa3"):
            continue
        _, _, ents = parse_patch_toc(pf)
        for e in ents:
            if e.type_id != TYPE_UNIT or e.file_id not in want_pub_to_slot or len(e.gpu_data) < 1000:
                continue
            slot_nm = want_pub_to_slot[e.file_id]
            toc = e.toc_data
            gpu = e.gpu_data
            ver = struct.unpack_from("<I", toc, 0x2C)[0]
            st_off = struct.unpack_from("<I", toc, 0x5C)[0]
            m_off = struct.unpack_from("<I", toc, 0x64)[0]
            st0_at = st_off + struct.unpack_from("<I", toc, st_off + 4)[0]
            n_comp = struct.unpack_from("<Q", toc, st0_at + 328)[0]
            n_v, stride = struct.unpack_from("<II", toc, st0_at + 352)
            n_i, idx_t = struct.unpack_from("<II", toc, st0_at + 392)
            vo, _vs, io, _isz = struct.unpack_from("<IIII", toc, st0_at + 416)

            fmt_sizes = {0: 4, 1: 8, 2: 12, 3: 16, 4: 4, 24: 16, 28: 4, 29: 4, 30: 4, 33: 4, 35: 8}
            pos_b = 0
            cur_b = 0
            for ci in range(n_comp):
                kind, fmt, cidx, _ = struct.unpack_from("<IIIQ", toc, st0_at + 8 + 20 * ci)
                eff_fmt = (fmt + 4) if (ver in (1, 10800436, 10800437) and fmt > 16) else fmt
                if kind == 0 and cidx == 0:
                    pos_b = cur_b
                cur_b += fmt_sizes[eff_fmt]

            # Read only the LOD0 visual mesh so triangles are not drawn 4x and previews keep full detail!
            m_cnt = struct.unpack_from("<I", toc, m_off)[0]
            for mi in range(m_cnt):
                m_at = m_off + struct.unpack_from("<I", toc, m_off + 4 + mi * 4)[0]
                if struct.unpack_from("<i", toc, m_at + 56)[0] != 0:
                    continue
                if struct.unpack_from("<I", toc, m_at + 60)[0] != 0:
                    continue
                nsec, sec_o = struct.unpack_from("<II", toc, m_at + 120)
                if nsec == 0:
                    continue
                sec_meta = [
                    struct.unpack_from("<6I", toc, m_at + sec_o + 24 * si) for si in range(nsec)
                ]
                v_start = min(s[1] for s in sec_meta)
                v_end = max(s[1] + s[2] for s in sec_meta)
                if v_end <= v_start:
                    continue
                vbuf = np.frombuffer(gpu, dtype=np.uint8, count=n_v * stride, offset=vo).reshape(n_v, stride)
                pos = vbuf[v_start : v_end, pos_b : pos_b + 12].copy().view(np.float32).reshape(v_end - v_start, 3)
                idx_dt = np.uint32 if idx_t == 1 else np.uint16
                ibuf = np.frombuffer(gpu, dtype=idx_dt, count=n_i, offset=io).astype(np.int32)
                t_parts = []
                for _, sv_off, _, i_start, i_cnt, _ in sec_meta:
                    if i_cnt >= 3:
                        t_sec = ibuf[i_start : i_start + (i_cnt // 3) * 3].reshape(-1, 3)
                        offset = int(sv_off - v_start)
                        if offset:
                            t_sec = t_sec + offset
                        t_parts.append(t_sec)
                if t_parts:
                    meshes.append((slot_nm, pos, np.vstack(t_parts)))
                break
    return meshes

