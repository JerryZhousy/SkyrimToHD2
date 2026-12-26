"""Custom female IAS skeleton, posture diffeomorphism, and spring physics chains
(`HD2IRG1` + `HD2PHY1`) for the existing-HD2-mod body + Blender-fitted Skyrim outfit pipeline.

Upgrades all visual Units (Base Mod Head/Helmet, Base Mod Body/Legs, and Blender-fitted Skyrim
Outfit Units) in lockstep from HD2's wide-shouldered male Helldiver skeleton (`source_block_63`)
into an authentic feminine custom IAS skeleton:
- Narrow feminine collarbones & shoulders (`~0.354 m` span vs male `0.420 m`) and proportional arms
- Feminine lumbar poise & proud chest arch (`boss` strictly locked at `source_block_63['boss']`)
- Sleek feminine leg adduction (`±0.128 m` ankle stance vs male `±0.191 m`) with upright heels on `Z=+0.002 m`
  and elevated `l_foot`/`r_foot` joints at the true high-heel ankle pivot
- Shared 3D spatial physics chains (`*_rt` `+Y`-aligned anchors + simulated joints + `*_tp` leaf tips)
  for Breasts, Glutes, Hair locks/ponytail, and Skirt/Holster hems, so skin and multi-layer Skyrim
  garments move and bounce in 100% synchronization without clipping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import struct
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

try:
    import igl as _igl  # type: ignore
except ImportError:
    _igl = None

from .config import ProjectConfig
from .ias_exporter import (
    TYPE_UNIT,
    UNIT_BI_FMT_SUPPORTED,
    UNIT_BONE_INDEX_PALETTE_MAX,
    UNIT_BW_BYTES,
    UNIT_BW_FMT_SUPPORTED,
    UNIT_NRM_FMT_SUPPORTED,
    UNIT_POS_FMT_SUPPORTED,
    PatchEntryPayload,
)
from .ias_rig import (
    IasExtraBone,
    _col_to_row16,
    _encode_oct_normals_vec,
    _invert_rigid_row16_bytes,
    _local_from_world_col,
    _murmur32_hd2,
    _parse_source_63_tables,
    _shift_toc_header_offsets,
)
from .joint_reweight import (
    compute_knee_weight_blend,
    compute_shoulder_reweight,
    compute_shoulder_twist_reweight,
)


@dataclass
class BaseModIasCustomRig:
    canonical_world_col: dict[str, np.ndarray]  # 63 canonical bone_name -> 4x4 column-vector world bind
    extra_bones: list[IasExtraBone]             # topological parent-before-child physics chains (`*_rt`, sim, `*_tp`)
    jiggle_bone_names: list[str]
    z_ground_shift: float
    posture_strength: float
    has_boots: bool
    breast_weight: float = 0.90
    bust_apex: dict[str, np.ndarray] = field(default_factory=dict)
    diagnostics: list[str] = field(default_factory=list)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _measure_bust_apex(
    pts_w: np.ndarray,
    bp: np.ndarray,
    side: float,
    min_verts: int = 400,
) -> np.ndarray | None:
    """Locate the real bust apex of THIS body instead of trusting a fixed offset from `chest`.

    The chain bones are authored at `chest + (±0.076, +0.108, -0.005)` — a modest-bust layout.
    A large HD2 base body (e.g. at weight 100) puts the actual surface
    ~13-16 cm in front of that point, so an ellipsoid centred on the bone reaches only the inner
    chest wall: the bust ends up ~80 % `chest` and never moves. Measuring the apex once from the
    base-skin mesh (units are processed base-skin-first) and re-centring the field fixes that for
    every bust size, and every garment unit reuses the same apex so layers stay welded.
    """
    band = (
        (side * pts_w[:, 0] > 0.02)
        & (side * pts_w[:, 0] < 0.20)
        & (pts_w[:, 1] > bp[1] + 0.02)
        & (np.abs(pts_w[:, 2] - bp[2]) < 0.12)
    )
    q = pts_w[band]
    if len(q) < min_verts:
        return None
    top = float(np.percentile(q[:, 1], 99.5))
    if top - float(bp[1]) < 0.04:
        return None
    front_cap = q[q[:, 1] > top - 0.03]
    return np.array([float(np.median(front_cap[:, 0])), top, float(np.median(front_cap[:, 2]))])


def _bust_field(
    pts_w: np.ndarray,
    apex: np.ndarray,
    bp: np.ndarray,
    cap: float,
) -> np.ndarray:
    """Column-shaped bust footprint: full weight from the chest wall out to the apex.

    A depth-falloff ellipsoid centred on the apex gives the whole cup a gradient — the root keeps
    most of its weight on `chest` while the tip sits on the spring bone, so the bust hinges at the
    areola (root frozen, tip flailing). What we want is a rigid pendulum: the entire mound has to
    ride the joint, with the falloff only at the footprint edges (sternum / flank / collarbone) and
    at the ribcage plane. Hence: lateral + vertical gates for the footprint, one anterior gate for
    the chest wall, and no depth term at all.
    """
    depth = max(float(apex[1] - bp[1]), 0.04)
    k = float(np.clip(depth / 0.131, 0.60, 1.20))
    lat = 1.0 - _smoothstep(0.065 * k, 0.115 * k, np.abs(pts_w[:, 0] - apex[0]))
    ver = 1.0 - _smoothstep(0.080 * k, 0.125 * k, np.abs(pts_w[:, 2] - apex[2]))
    ant = _smoothstep(0.048, 0.088, pts_w[:, 1])
    return float(cap) * lat * ver * ant


def _decode_oct_normals_vec(u32_vals: np.ndarray) -> np.ndarray:
    x = (u32_vals & np.uint32(0x3FF)).astype(np.float64) * (2.0 / 1023.0) - 1.0
    y = ((u32_vals >> np.uint32(10)) & np.uint32(0x3FF)).astype(np.float64) * (2.0 / 1023.0) - 1.0
    z = 1.0 - np.abs(x) - np.abs(y)
    neg = z < 0.0
    if np.any(neg):
        ox = x[neg].copy()
        oy = y[neg].copy()
        x[neg] = (1.0 - np.abs(oy)) * np.where(ox >= 0.0, 1.0, -1.0)
        y[neg] = (1.0 - np.abs(ox)) * np.where(oy >= 0.0, 1.0, -1.0)
    pts = np.stack([x, y, z], axis=1)
    ln = np.linalg.norm(pts, axis=1, keepdims=True)
    return np.where(ln > 1e-9, pts / np.maximum(ln, 1e-9), np.array([[0.0, 1.0, 0.0]]))


def eval_feminine_ias_diffeomorphism(
    pts: np.ndarray,
    z_ground_shift: float,
    posture_strength: float,
) -> np.ndarray:
    """Evaluate the shared C^inf bijective 3D deformation field `F(x, y, z)` mapping native-rig
    world coordinates -> custom feminine IAS world coordinates.

    Because `F` is a pure smooth spatial diffeomorphism:
    - Adjacent Units (Head/Torso, Torso/Arms, Legs/Boots) have 0.000000 mm seam error.
    - Multi-layer garments (Skin < Bodysuit < Panties < Dress < Belt < Jacket) preserve exact clearances.
    - Head/face (`z > 1.59 m`), hands/fingers (`|x| > 0.62 m`), and heeled boots/toes (`z <= 0.18 m`)
      undergo pure rigid translation with zero local distortion.
    """
    p = pts.astype(np.float64)
    x = p[:, 0]
    y = p[:, 1]
    z = p[:, 2]
    s = float(np.clip(posture_strength, 0.0, 1.5))

    if s <= 1e-4:
        out = p.copy()
        out[:, 2] += z_ground_shift
        return out

    ax = np.abs(x)
    sgn_x = np.tanh(x / 0.045)  # smooth odd sign across midline x=0

    # 1. Upper-body narrow feminine shoulders (-3.2 cm/side) & proportional arm length (-2.0 cm/side),
    #    tapering to 0 below z=1.08 m (hips) and above z=1.58 m (head/face/hair crown)!
    w_up_z = _smoothstep(1.08, 1.25, z) * (1.0 - _smoothstep(1.51, 1.59, z))
    # For hanging hair strands extending outward (`|x| < 0.24`), head lock above 1.51 keeps face/bangs rigid
    dx_sh = -0.032 * s * _smoothstep(0.05, 0.21, ax)
    dx_arm = -0.020 * s * _smoothstep(0.21, 0.62, ax)
    # Arms extend out to |x| > 0.26 even when z dips to 1.10..1.48; keep full arm shift for |x| > 0.26 & z > 1.05
    w_arm_ext = _smoothstep(0.23, 0.30, ax) * _smoothstep(1.02, 1.12, z)
    w_upper = np.maximum(w_up_z, w_arm_ext)
    dx_upper = sgn_x * (dx_sh + dx_arm) * w_upper

    # 2. Lower-body sleek feminine leg adduction: 0 at hips (`z >= 0.95 m`), ramping smoothly down
    #    thigh & calf to `-0.056 m * sign(x)` at `z <= 0.19 m`, and CONSTANT below `z = 0.19 m`
    #    so stiletto heels & peep-toe feet translate 100% rigidly upright!
    w_leg_z = 1.0 - _smoothstep(0.19, 0.95, z)
    w_leg_x = _smoothstep(0.02, 0.11, ax) * (1.0 - _smoothstep(0.32, 0.42, ax))
    dx_lower = -0.056 * s * np.sign(x) * w_leg_x * w_leg_z

    # 3. Feminine lumbar poise along Y (proud chest +0.9 cm, gentle hip poise -0.5 cm; depends only on Z!)
    dy_chest = +0.009 * s * np.exp(-(((z - 1.35) / 0.20) ** 2)) * (1.0 - _smoothstep(0.26, 0.36, ax))
    dy_hips = -0.005 * s * np.exp(-(((z - 0.96) / 0.16) ** 2)) * (1.0 - _smoothstep(0.26, 0.36, ax))

    out = np.empty_like(p)
    out[:, 0] = x + dx_upper + dx_lower
    out[:, 1] = y + dy_chest + dy_hips
    out[:, 2] = z + z_ground_shift
    return out


def eval_feminine_ias_normals(
    pts: np.ndarray,
    normals: np.ndarray,
    z_ground_shift: float,
    posture_strength: float,
) -> np.ndarray:
    """Transform unit normals via finite-difference inverse-transpose Jacobian of `F`."""
    s = float(np.clip(posture_strength, 0.0, 1.5))
    if s <= 1e-4 or len(pts) == 0:
        return normals.copy()
    eps = 1e-3
    p0 = eval_feminine_ias_diffeomorphism(pts, z_ground_shift, posture_strength)
    px = eval_feminine_ias_diffeomorphism(pts + np.array([[eps, 0.0, 0.0]]), z_ground_shift, posture_strength)
    py = eval_feminine_ias_diffeomorphism(pts + np.array([[0.0, eps, 0.0]]), z_ground_shift, posture_strength)
    pz = eval_feminine_ias_diffeomorphism(pts + np.array([[0.0, 0.0, eps]]), z_ground_shift, posture_strength)
    # J[:, :, col] = dF / dx_col
    J = np.stack([(px - p0) / eps, (py - p0) / eps, (pz - p0) / eps], axis=2)  # (N, 3, 3)
    inv_T = np.linalg.inv(J).transpose(0, 2, 1)
    n_out = np.einsum("nij,nj->ni", inv_T, normals.astype(np.float64))
    ln = np.linalg.norm(n_out, axis=1, keepdims=True)
    return np.where(ln > 1e-9, n_out / np.maximum(ln, 1e-9), np.array([[0.0, 1.0, 0.0]]))


def build_base_mod_ias_custom_rig(
    cfg: ProjectConfig,
    source_block_63: bytes,
    source_names_63: list[str],
    min_sole_z: float,
    has_boots: bool,
) -> BaseModIasCustomRig:
    """Construct the 63-bone custom feminine IAS skeleton + Breast/Butt/Hair/Skirt physics chains."""
    src_R, src_P = _parse_source_63_tables(source_block_63, source_names_63)
    z_ground = float(0.002 - min_sole_z) if np.isfinite(min_sole_z) else 0.0
    s_post = float(np.clip(cfg.rig.ias_posture_strength, 0.0, 1.5))

    def warp_pt(pt: np.ndarray) -> np.ndarray:
        return eval_feminine_ias_diffeomorphism(pt.reshape(1, 3), z_ground, s_post)[0]

    canonical_world_col: dict[str, np.ndarray] = {}
    for nm in source_names_63:
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = src_R[nm]
        if nm == "root":
            M[:3, 3] = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        elif nm == "boss":
            # Hard IAS contract: `boss` stays anchored at `source_block_63['boss']`!
            M[:3, 3] = src_P["boss"].copy()
        else:
            wp = warp_pt(src_P[nm])
            if has_boots and nm in ("l_foot", "r_foot"):
                # Elevate ankle joint to true high-heel ankle height so knee/ankle bend cleanly
                wp[2] += 0.055
            elif has_boots and nm in ("l_ball", "r_ball", "l_toe", "r_toe"):
                wp[2] = max(wp[2], 0.014)
            M[:3, 3] = wp
        canonical_world_col[nm] = M

    # Build custom spring physics chains (`*_rt` non-simulated anchor + simulated bone(s) + `*_tp` leaf tip)
    extra_bones: list[IasExtraBone] = []
    if cfg.rig.export_jigglebones:
        chest_p = canonical_world_col["chest"][:3, 3]
        hips_p = canonical_world_col["hips"][:3, 3]
        head_p = canonical_world_col["head"][:3, 3]

        def add_chain(
            parent_canon: str,
            base_name: str,
            joint_positions: list[np.ndarray],
            tip_offset: np.ndarray,
            first_joint_bare: bool = False,
        ) -> None:
            par_p = canonical_world_col[parent_canon][:3, 3]
            j0 = joint_positions[0]
            # For multi-joint chains, align `*_rt` behind `j0` along the chain's own outgoing segment
            # (`j1 - j0`) rather than `j0 - par_p`. If `j0` sits behind its parent bone (e.g. a deep
            # ribcage breast pivot behind `chest`), `j0 - par_p` points `-Y` and puts `*_rt` IN FRONT
            # of `j0`, inverting gravity into an upward +4.8 cm lift!
            d0 = (joint_positions[1] - j0) if len(joint_positions) >= 2 else (j0 - par_p)
            l0 = float(np.linalg.norm(d0))
            if l0 <= 1e-6:
                d0 = j0 - par_p
                l0 = float(np.linalg.norm(d0))
            u0 = (d0 / l0) if l0 > 1e-6 else np.array([0.0, 1.0, 0.0])
            rt_nm = f"{base_name}_rt"
            rt_pos = j0 - u0 * 0.022
            extra_bones.append(IasExtraBone(
                name=rt_nm,
                name_hash=_murmur32_hd2(rt_nm),
                parent_name=parent_canon,
                world_pos=rt_pos,
                is_synthetic_tip=False,
                is_chain_anchor=True,
            ))
            prev_nm = rt_nm
            for idx_j, jp in enumerate(joint_positions):
                # Multi-segment chains normally use `_1.._N`; bust chains keep the bare base name on
                # the proximal segment (`phys_breast_l`) so the existing weight/capsule code and the
                # shipped baselines keep resolving it, and only the distal segment gets `_2`.
                if idx_j == 0 and (len(joint_positions) == 1 or first_joint_bare):
                    j_nm = base_name
                else:
                    j_nm = f"{base_name}_{idx_j + 1}"
                extra_bones.append(IasExtraBone(
                    name=j_nm,
                    name_hash=_murmur32_hd2(j_nm),
                    parent_name=prev_nm,
                    world_pos=jp.copy(),
                    is_synthetic_tip=False,
                    is_chain_anchor=False,
                ))
                prev_nm = j_nm
            tp_nm = f"{base_name}_tp"
            extra_bones.append(IasExtraBone(
                name=tp_nm,
                name_hash=_murmur32_hd2(tp_nm),
                parent_name=prev_nm,
                world_pos=joint_positions[-1] + tip_offset,
                is_synthetic_tip=True,
                is_chain_anchor=False,
            ))

        if cfg.rig.ias_breast_butt_physics:
            if cfg.rig.ias_breast_physics and float(cfg.rig.breast_physics_weight) > 0.0:
                # Left & Right Breast chains (shared by Torso skin + Bodysuit + Dress, skipped on Jackets!)
                # The proximal pivot `phys_breast_l/r` sits in the posterior ribcage (`-0.055 m` behind
                # `chest`, `~27 cm` behind the bust apex) so the whole mound moves cohesively (`~0.47x`
                # root-to-apex travel) without back-of-spine yaw overshoot, while `phys_breast_l/r_2` at
                # the anatomical bust centre adds subtle secondary jiggle to the outer dome.
                for sgn, side in ((-1.0, "l"), (+1.0, "r")):
                    b_root = chest_p + np.array([sgn * 0.060, -0.055, -0.010])
                    b_centre = chest_p + np.array([sgn * 0.105, +0.125, -0.005])
                    b_out = np.array([sgn * 0.006, +0.055, -0.015])
                    add_chain(
                        "chest", f"phys_breast_{side}",
                        [b_root, b_centre],
                        b_out * 0.44,
                        first_joint_bare=True,
                    )
            # Left & Right Glute chains (shared by Hips/Legs + Bodysuit + Panties + Dress!)
            add_chain(
                "hips", "phys_butt_l",
                [hips_p + np.array([-0.068, -0.088, -0.025])],
                np.array([-0.005, -0.052, -0.020]),
            )
            add_chain(
                "hips", "phys_butt_r",
                [hips_p + np.array([+0.068, -0.088, -0.025])],
                np.array([+0.005, -0.052, -0.020]),
            )

        # Hair ponytail & side-lock chains for Helmet Unit
        add_chain(
            "head", "phys_hair_back",
            [
                head_p + np.array([+0.060, -0.095, -0.090]),
                head_p + np.array([+0.075, -0.115, -0.260]),
            ],
            np.array([+0.010, -0.020, -0.140]),
        )
        add_chain(
            "head", "phys_hair_side_l",
            [head_p + np.array([-0.090, +0.045, -0.105])],
            np.array([-0.005, +0.010, -0.095]),
        )
        add_chain(
            "head", "phys_hair_side_r",
            [head_p + np.array([+0.090, +0.045, -0.105])],
            np.array([+0.005, +0.010, -0.095]),
        )

        # Skirt / holster hem chains for Dress & Belt Units
        add_chain(
            "hips", "phys_skirt_l",
            [hips_p + np.array([-0.145, +0.010, -0.120])],
            np.array([-0.012, 0.000, -0.085]),
        )
        add_chain(
            "hips", "phys_skirt_r",
            [hips_p + np.array([+0.145, +0.010, -0.120])],
            np.array([+0.012, 0.000, -0.085]),
        )

        # Loose jacket/coat back hem, side flaps, hanging front straps/tapes, puffy sleeves, and tail!
        # Only written into a Unit's TransformInfo / .hd2phys when that Unit's vertices reference them.
        add_chain(
            "chest", "phys_jacket_back",
            [
                chest_p + np.array([0.000, -0.135, -0.075]),
                chest_p + np.array([0.000, -0.150, -0.175]),
            ],
            np.array([0.000, -0.015, -0.090]),
        )
        add_chain(
            "chest", "phys_jacket_l",
            [chest_p + np.array([-0.145, -0.055, -0.110])],
            np.array([-0.018, -0.015, -0.090]),
        )
        add_chain(
            "chest", "phys_jacket_r",
            [chest_p + np.array([+0.145, -0.055, -0.110])],
            np.array([+0.018, -0.015, -0.090]),
        )
        add_chain(
            "chest", "phys_tape_l",
            [
                chest_p + np.array([-0.172, +0.135, -0.060]),
                chest_p + np.array([-0.172, +0.135, -0.215]),
                chest_p + np.array([-0.170, +0.135, -0.370]),
            ],
            np.array([0.000, +0.005, -0.125]),
        )
        add_chain(
            "chest", "phys_tape_r",
            [
                chest_p + np.array([+0.172, +0.135, -0.060]),
                chest_p + np.array([+0.172, +0.135, -0.215]),
                chest_p + np.array([+0.170, +0.135, -0.370]),
            ],
            np.array([0.000, +0.005, -0.125]),
        )
        if "l_elbow" in canonical_world_col and "r_elbow" in canonical_world_col:
            l_elb_p = canonical_world_col["l_elbow"][:3, 3]
            r_elb_p = canonical_world_col["r_elbow"][:3, 3]
            add_chain(
                "l_elbow", "phys_sleeve_l",
                [l_elb_p + np.array([-0.045, 0.000, -0.065])],
                np.array([-0.015, 0.000, -0.085]),
            )
            add_chain(
                "r_elbow", "phys_sleeve_r",
                [r_elb_p + np.array([+0.045, 0.000, -0.065])],
                np.array([+0.015, 0.000, -0.085]),
            )
        add_chain(
            "hips", "phys_tail",
            [
                hips_p + np.array([0.000, -0.150, -0.040]),
                hips_p + np.array([0.000, -0.340, -0.260]),
                hips_p + np.array([0.000, -0.530, -0.500]),
                hips_p + np.array([0.000, -0.720, -0.740]),
            ],
            np.array([0.000, -0.120, -0.130]),
        )

    sh_span = float(abs(canonical_world_col["l_shoulder"][0, 3]) + abs(canonical_world_col["r_shoulder"][0, 3]))
    arm_len = float(
        np.linalg.norm(canonical_world_col["l_elbow"][:3, 3] - canonical_world_col["l_shoulder"][:3, 3])
        + np.linalg.norm(canonical_world_col["l_hand"][:3, 3] - canonical_world_col["l_elbow"][:3, 3])
    )
    leg_span = float(abs(canonical_world_col["l_foot"][0, 3]) + abs(canonical_world_col["r_foot"][0, 3]))
    diags = [
        f"IAS custom female skeleton built for HD2 base mod: "
        f"shoulder_span={sh_span:.3f}m (vanilla=0.420m), arm_len={arm_len:.3f}m (vanilla=0.590m), "
        f"ankle_span={leg_span:.3f}m (vanilla=0.382m), foot_z={canonical_world_col['l_foot'][2, 3]:.3f}m, "
        f"ground_shift={z_ground:+.4f}m, custom_phys_nodes={len(extra_bones)}"
    ]

    return BaseModIasCustomRig(
        canonical_world_col=canonical_world_col,
        extra_bones=extra_bones,
        jiggle_bone_names=[eb.name for eb in extra_bones],
        z_ground_shift=z_ground,
        posture_strength=s_post,
        has_boots=has_boots,
        breast_weight=(
            float(cfg.rig.breast_physics_weight)
            if (cfg.rig.ias_breast_butt_physics and cfg.rig.ias_breast_physics)
            else 0.0
        ),
        diagnostics=diags,
    )


def _synchronize_girdle_and_strip_sockets(
    pts_w: np.ndarray,
    mapped_h: np.ndarray,
    mapped_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """1. Redirect non-anatomical equipment holster sockets (`support_mg -> chest`,
          `attach_intelpad / attach_samplepouch -> spine1`) so backpack/pouch animations
          never yank armpit or waist skin.
       2. Clamp inboard seesaw `l/r_shoulder` weights (`|X| < 0.168 m`, medial to the shoulder
          fulcrum at `~0.178 m`) smoothly onto `chest` so lowering the arm never levers medial
          collarbone/chest vertices `+3.8 cm` upward through garments (without adding synthetic
          `clavicle` weight onto anterior breasts).
    """
    n_v, base_k = mapped_h.shape
    chest_h = _murmur32_hd2("chest")
    spine1_h = _murmur32_hd2("spine1")
    l_sh_h = _murmur32_hd2("l_shoulder")
    r_sh_h = _murmur32_hd2("r_shoulder")
    sup_mg_h = _murmur32_hd2("support_mg")
    intel_h = _murmur32_hd2("attach_intelpad")
    pouch_h = _murmur32_hd2("attach_samplepouch")

    h_clean = mapped_h.copy()
    w_clean = mapped_w.copy()

    # 1. Strip equipment holster sockets onto their anatomical parent bone
    h_clean = np.where(h_clean == sup_mg_h, chest_h, h_clean)
    h_clean = np.where((h_clean == intel_h) | (h_clean == pouch_h), spine1_h, h_clean)

    # 2. Clamp medial seesaw `l/r_shoulder` weight inboard of narrowed shoulder pivot (`|X| < 0.212 m`)
    #    smoothly onto `chest`, reaching 0 clamp before `|X| = 0.220 m` so `Torso <-> Arm` seam stays locked!
    ax = np.abs(pts_w[:, 0])
    z = pts_w[:, 2]
    seesaw_to_chest = (1.0 - _smoothstep(0.158, 0.212, ax)) * _smoothstep(1.18, 1.26, z)

    is_sh = (h_clean == l_sh_h) | (h_clean == r_sh_h)
    sh_sum = np.sum(np.where(is_sh, w_clean, 0.0), axis=1)
    active = (seesaw_to_chest > 0.01) & (sh_sum > 0.005)
    if not np.any(active):
        return h_clean, w_clean

    out_h = np.hstack([h_clean, np.full((n_v, 1), -1, dtype=np.int64)])
    out_w = np.hstack([w_clean, np.zeros((n_v, 1), dtype=np.float64)])

    act_idx = np.flatnonzero(active)
    f_to_ch = seesaw_to_chest[act_idx]
    transferred = sh_sum[act_idx] * f_to_ch
    keep_sh = 1.0 - f_to_ch
    for c in range(base_k):
        mc = is_sh[act_idx, c]
        vals = out_w[act_idx, c]
        out_w[act_idx, c] = np.where(mc, vals * keep_sh, vals)

    out_h[act_idx, base_k] = chest_h
    out_w[act_idx, base_k] = transferred
    return out_h, out_w


def _lock_garment_armpit_weights_to_skin(
    pts_w: np.ndarray,
    nrms_w: np.ndarray | None,
    mapped_h: np.ndarray,
    mapped_w: np.ndarray,
    skin_tree: cKDTree,
    skin_h: np.ndarray,
    skin_w: np.ndarray,
    skin_pts: np.ndarray | None = None,
    skin_tris: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Lock upper-torso / shoulder / armpit garment bone weights (`Z in [1.18..1.60 m], |X| < 0.36 m`)
    onto the underlying base skin surface (queried 1.2 cm inward along the garment normal so puffy
    shoulder pads match the skin directly beneath them).

    Uses exact triangle-surface closest point + barycentric interpolation via libigl when skin
    surface triangles are supplied, falling back to 8-NN Gaussian cKDTree vertex smoothing.
    """
    n_v, base_k = mapped_h.shape
    head_h = _murmur32_hd2("head")
    head_w_sum = np.sum(np.where(mapped_h == head_h, mapped_w, 0.0), axis=1)
    ax = np.abs(pts_w[:, 0])
    z = pts_w[:, 2]
    spatial_gate = (
        _smoothstep(1.18, 1.25, z)
        * (1.0 - _smoothstep(1.54, 1.60, z))
        * (1.0 - _smoothstep(0.30, 0.36, ax))
    )
    # Never overwrite head-bound accessories (masks, goggles, headsets, mask tubes) with body skin!
    cand_mask = (spatial_gate > 0.01) & (head_w_sum < 0.05)
    if not np.any(cand_mask):
        return mapped_h, mapped_w

    cand_idx = np.flatnonzero(cand_mask)
    query_pts = (pts_w[cand_idx] - 0.012 * nrms_w[cand_idx]) if nrms_w is not None else pts_w[cand_idx]

    use_igl_surface = (
        _igl is not None
        and skin_pts is not None
        and skin_tris is not None
        and len(skin_tris) > 0
        and len(skin_pts) == len(skin_h)
    )
    if use_igl_surface:
        sqr_d, f_idx, closest_c = _igl.point_mesh_squared_distance(
            np.ascontiguousarray(query_pts, dtype=np.float64),
            skin_pts,
            skin_tris,
        )
        d_min = np.sqrt(np.maximum(sqr_d, 0.0))
        prox_gate = 1.0 - _smoothstep(0.048, 0.072, d_min)
        alpha = spatial_gate[cand_idx] * prox_gate
        use_m = alpha > 0.01
        if not np.any(use_m):
            return mapped_h, mapped_w

        use_rows = cand_idx[use_m]
        a_sub = alpha[use_m]
        tri_v = skin_tris[f_idx[use_m]]
        bary = _igl.barycentric_coordinates(
            closest_c[use_m],
            skin_pts[tri_v[:, 0]],
            skin_pts[tri_v[:, 1]],
            skin_pts[tri_v[:, 2]],
        )
        bary = np.where(np.isfinite(bary), np.clip(bary, 0.0, 1.0), 0.0)
        bsum = bary.sum(axis=1, keepdims=True)
        bary = np.where(bsum > 1e-12, bary / np.maximum(bsum, 1e-12), 1.0 / 3.0)
        nn_sub = tri_v
        gw = bary
    else:
        k_nn = min(8, len(skin_h))
        dists, nn = skin_tree.query(query_pts, k=k_nn, workers=-1)
        if k_nn == 1:
            dists = dists[:, None]
            nn = nn[:, None]

        d_min = dists[:, 0]
        prox_gate = 1.0 - _smoothstep(0.048, 0.072, d_min)
        alpha = spatial_gate[cand_idx] * prox_gate
        use_m = alpha > 0.01
        if not np.any(use_m):
            return mapped_h, mapped_w

        use_rows = cand_idx[use_m]
        d_sub = dists[use_m]
        nn_sub = nn[use_m]
        a_sub = alpha[use_m]

        sigma = np.maximum(0.015, d_sub[:, 0:1] * 0.65)
        gw = np.exp(-0.5 * ((d_sub / sigma) ** 2))
        gw /= np.maximum(gw.sum(axis=1, keepdims=True), 1e-12)

    # Expand columns by 6 to hold top-6 interpolated skin bone weights before downstream top-4 reduction
    out_h = np.hstack([mapped_h.copy(), np.full((n_v, 6), -1, dtype=np.int64)])
    out_w = np.hstack([mapped_w.copy(), np.zeros((n_v, 6), dtype=np.float64)])

    out_w[use_rows, :base_k] *= (1.0 - a_sub[:, None])

    m_use = len(use_rows)
    cand_h = skin_h[nn_sub].reshape(m_use, -1)
    cand_w = (skin_w[nn_sub] * gw[:, :, None]).reshape(m_use, -1)
    uniq_hashes = np.unique(cand_h[(cand_h >= 0) & (cand_w > 1e-6)])
    if len(uniq_hashes) > 0:
        acc_mat = np.zeros((m_use, len(uniq_hashes)), dtype=np.float64)
        for u_i, uh in enumerate(uniq_hashes):
            acc_mat[:, u_i] = np.sum(np.where(cand_h == uh, cand_w, 0.0), axis=1)
        k_keep = min(6, len(uniq_hashes))
        top_idx = np.argsort(-acc_mat, axis=1)[:, :k_keep]
        rows_u = np.arange(m_use)[:, None]
        top_w = acc_mat[rows_u, top_idx]
        top_h = np.where(top_w > 1e-9, uniq_hashes[top_idx], -1)
        tot_s = top_w.sum(axis=1, keepdims=True)
        ok_tot = tot_s[:, 0] > 1e-9
        if np.any(ok_tot):
            scaled_w = np.where(ok_tot[:, None], top_w * (a_sub[:, None] / np.maximum(tot_s, 1e-9)), 0.0)
            out_h[use_rows, base_k : base_k + k_keep] = np.where(ok_tot[:, None], top_h, -1)
            out_w[use_rows, base_k : base_k + k_keep] = scaled_w

    return out_h, out_w


def _capsule_mask(pts_w: np.ndarray, capsules: list[dict[str, Any]], rig: BaseModIasCustomRig) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return a `(len(pts_w),)` mask of vertices inside any rigid-attachment capsule.

    The capsules are authored by the Blender worker in pre-diffeomorphism HD2 world space, so both
    endpoints are pushed through the same shared $C^\\infty$ posture diffeomorphism before testing.
    """
    mask = np.zeros(len(pts_w), dtype=bool)
    per_side: list[np.ndarray] = []
    for cap in capsules:
        try:
            a = np.asarray(cap["a"], dtype=np.float64).reshape(1, 3)
            b = np.asarray(cap["b"], dtype=np.float64).reshape(1, 3)
            r = float(cap["r"])
        except (KeyError, TypeError, ValueError):
            per_side.append(np.zeros(len(pts_w), dtype=bool))
            continue
        warped = eval_feminine_ias_diffeomorphism(np.vstack([a, b]), rig.z_ground_shift, rig.posture_strength)
        a_w, b_w = warped[0], warped[1]
        ab = b_w - a_w
        ab_len2 = float(ab @ ab)
        if ab_len2 < 1e-12:
            dist = np.linalg.norm(pts_w - a_w, axis=1)
        else:
            t = np.clip(((pts_w - a_w) @ ab) / ab_len2, 0.0, 1.0)
            dist = np.linalg.norm(pts_w - (a_w + np.outer(t, ab)), axis=1)
        side_m = dist <= (r + 0.004)
        per_side.append(side_m)
        mask |= side_m
    return mask, per_side


def _apply_spatial_physics_weights(
    pts_w: np.ndarray,
    mapped_h: np.ndarray,   # (N, K) int64
    mapped_w: np.ndarray,   # (N, K) float64
    is_helmet: bool,
    rig: BaseModIasCustomRig,
    skin_ref: tuple[Any, ...] | None = None,
    nrms_w: np.ndarray | None = None,
    unit_role: str = "",
    shoulder_fix: bool = True,
    knee_blend: bool = True,
    shoulder_twist: bool = False,
    depth_adjusted_knees: set[str] | None = None,
    rigid_capsules: list[dict[str, Any]] | None = None,
    diag: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend smooth 3D spatial spring-bone weights onto breast/butt/hair/skirt/jacket/tail regions
    identically across body skin and Skyrim outfit layers, then snap top-4 influences to `k / 2048`!

    `rigid_capsules` marks mechanically rigid breast attachments (nipple covers / toys). Those pieces
    are exported 100% on `chest` by the Blender worker; every spatial pass below would either smear
    them into a soft skin blend or leave them lagging behind the bust, so they are re-locked rigidly
    onto the matching `phys_breast_l/r` spring bone at the very end (after all stealing).
    """
    low_role = (unit_role or "").lower()
    is_head_accessory = any(k in low_role for k in ("mask", "ear", "hat", "hair", "glasses", "visor", "horn"))
    is_tail_unit = "tail" in low_role
    is_jacket_unit = any(k in low_role for k in ("jacket", "coat", "cloak", "cape", "mantle"))

    chest_h0 = _murmur32_hd2("chest")
    extra_names = {eb.name for eb in rig.extra_bones}
    rigid_mask = np.zeros(len(pts_w), dtype=bool)
    rigid_side_masks: list[tuple[np.ndarray, str]] = []
    if rigid_capsules and len(pts_w) > 0:
        # Only pieces the Blender worker exported as pure `chest` (i.e. `phys_tag == 6` attachments)
        chest_sum = np.sum(np.where(mapped_h == chest_h0, mapped_w, 0.0), axis=1)
        pure_chest = chest_sum >= 0.985
        if np.any(pure_chest):
            cap_mask, per_side = _capsule_mask(pts_w, rigid_capsules, rig)
            cap_mask &= pure_chest
            if np.any(cap_mask):
                for cap, side_m in zip(rigid_capsules, per_side):
                    base_nm = "phys_breast_l" if int(cap.get("side", -1)) < 0 else "phys_breast_r"
                    # Ride the SAME joint the surrounding cup rides (the proximal one). Locking the
                    # piece to `_2` gave it the tip's extra rotation on top of an 8 cm lever, which
                    # is what made the nipple look like it was flailing while the bust stood still.
                    bone_nm = base_nm
                    rigid_side_masks.append((side_m & pure_chest, bone_nm))
                rigid_mask = cap_mask

    if not is_helmet and len(pts_w) > 0:
        mapped_h, mapped_w = _synchronize_girdle_and_strip_sockets(pts_w, mapped_h, mapped_w)
        # Never weight-glue loose off-shoulder jackets/coats/sleeves onto tight skin underneath!
        if skin_ref is not None and not is_head_accessory and not is_tail_unit and not is_jacket_unit:
            s_pts = skin_ref[3] if len(skin_ref) > 3 else None
            s_tris = skin_ref[4] if len(skin_ref) > 4 else None
            mapped_h, mapped_w = _lock_garment_armpit_weights_to_skin(
                pts_w, nrms_w, mapped_h, mapped_w, skin_ref[0], skin_ref[1], skin_ref[2],
                skin_pts=s_pts, skin_tris=s_tris,
            )

    n_v = len(pts_w)
    extra_by_name = {eb.name: eb for eb in rig.extra_bones}

    # Measure the real bust apex once (base-skin units are processed first) so every later
    # garment unit reuses the identical field centre and the layers cannot drift apart.
    if (
        not rig.bust_apex
        and n_v > 0
        and not is_helmet
        and not is_head_accessory
        and not is_tail_unit
    ):
        found: dict[str, np.ndarray] = {}
        for side_key, sgn, b_nm in (("l", -1.0, "phys_breast_l"), ("r", 1.0, "phys_breast_r")):
            eb = extra_by_name.get(b_nm)
            if eb is None:
                continue
            _ref = extra_by_name.get(f"{b_nm}_2")
            apex = _measure_bust_apex(pts_w, _ref.world_pos if _ref is not None else eb.world_pos, sgn)
            if apex is not None:
                found[side_key] = apex
        # Only accept a symmetric pair from one and the same mesh, otherwise keep looking: a
        # one-sided piece (holster / single strap) must never seed a lopsided field.
        if len(found) == 2:
            rig.bust_apex.update(found)
            _msg = "Bust field fitted to measured apex: " + ", ".join(
                f"{k}=({v[0]:+.3f},{v[1]:.3f},{v[2]:.3f})" for k, v in sorted(rig.bust_apex.items())
            )
            rig.diagnostics.append(_msg)
            if diag is not None:
                diag.append(_msg)

    # Expand influence buffer by 20 columns before top-4 reduction (breast/butt/skirt/jacket/tape/sleeve/tail/hair)
    ext_h = np.hstack([mapped_h, np.full((n_v, 20), -1, dtype=np.int64)])
    ext_w = np.hstack([mapped_w, np.zeros((n_v, 20), dtype=np.float64)])
    base_k = mapped_h.shape[1]

    chest_h = _murmur32_hd2("chest")
    spine2_h = _murmur32_hd2("spine2")
    spine1_h = _murmur32_hd2("spine1")
    hips_h = _murmur32_hd2("hips")
    l_thigh_h = _murmur32_hd2("l_thigh")
    r_thigh_h = _murmur32_hd2("r_thigh")
    l_sh_h = _murmur32_hd2("l_shoulder")
    r_sh_h = _murmur32_hd2("r_shoulder")
    l_elb_h = _murmur32_hd2("l_elbow")
    r_elb_h = _murmur32_hd2("r_elbow")
    head_h = _murmur32_hd2("head")

    def _steal_weight(
        donor_hashes: set[int],
        target_hash: int,
        frac: np.ndarray,
        out_col: int,
        max_frac: float = 0.72,
    ) -> None:
        active = frac > 0.015
        if not np.any(active):
            return
        donor_mask = np.isin(ext_h[:, :base_k], list(donor_hashes))
        donor_sum = np.sum(np.where(donor_mask, ext_w[:, :base_k], 0.0), axis=1)
        valid = active & (donor_sum > 0.05)
        if not np.any(valid):
            return
        f_v = np.clip(frac[valid], 0.0, max_frac)
        taken = donor_sum[valid] * f_v
        scale_remain = 1.0 - f_v
        for c in range(base_k):
            m_c = donor_mask[valid, c]
            vals = ext_w[valid, c]
            ext_w[valid, c] = np.where(m_c, vals * scale_remain, vals)
        ext_h[valid, out_col] = target_hash
        ext_w[valid, out_col] = taken

    if is_helmet:
        # Hair physics on Helmet Unit: keep face/eyes/crown locked, animate hanging back ponytail & side locks
        if "phys_hair_back_1" in extra_by_name and "phys_hair_back_2" in extra_by_name:
            p1 = extra_by_name["phys_hair_back_1"].world_pos
            back_mask = (pts_w[:, 1] < -0.025) & (pts_w[:, 2] < p1[2] + 0.06)
            ramp_dn = _smoothstep(0.0, 0.18, p1[2] - pts_w[:, 2])
            w_b2 = np.where(back_mask, 0.70 * ramp_dn, 0.0)
            w_b1 = np.where(back_mask, np.maximum(0.0, 0.65 - 0.60 * ramp_dn), 0.0)
            _steal_weight({head_h}, extra_by_name["phys_hair_back_2"].name_hash, w_b2, base_k + 0)
            _steal_weight({head_h}, extra_by_name["phys_hair_back_1"].name_hash, w_b1, base_k + 1)

        for col_i, s_nm in ((2, "phys_hair_side_l"), (3, "phys_hair_side_r")):
            if s_nm in extra_by_name:
                sp = extra_by_name[s_nm].world_pos
                d2 = ((pts_w[:, 0] - sp[0]) / 0.075) ** 2 + ((pts_w[:, 1] - sp[1]) / 0.085) ** 2
                down_t = np.clip((sp[2] + 0.04 - pts_w[:, 2]) / 0.14, 0.0, 1.0)
                down_w = down_t * down_t * (3.0 - 2.0 * down_t)
                w_side = 0.60 * np.exp(-d2) * down_w
                _steal_weight({head_h}, extra_by_name[s_nm].name_hash, w_side, base_k + col_i)
    else:
        # Body & Outfit shared spatial physics weights (skip head accessories & standalone tails!)
        if not is_head_accessory and not is_tail_unit:
            for col_i, b_nm, side_key in ((0, "phys_breast_l", "l"), (1, "phys_breast_r", "r")):
                # Loose jackets/coats must NOT ride the bust: their chest panel is the largest
                # visible surface, so weighting it made the whole front swing while the bodysuit
                # underneath barely moved. They keep their own hem / sleeve / tape chains instead.
                if is_jacket_unit:
                    continue
                if b_nm in extra_by_name:
                    # `bp` here is the BUST CENTRE (`_2`), not the joint origin: the proximal joint
                    # sits far behind the chest so the bust translates instead of hinging, and the
                    # weight field must stay anchored to the anatomy, not to that virtual pivot.
                    _b2_eb = extra_by_name.get(f"{b_nm}_2")
                    bp = _b2_eb.world_pos if _b2_eb is not None else extra_by_name[b_nm].world_pos
                    # Legacy fixed-offset ellipsoid: fallback for synthetic rigs AND a faint medial
                    # tail, so cleavage / under-bust pieces keep a (weak) chain instead of going
                    # rigid. It is centred on `_2` (the bust centre) rather than on the proximal
                    # joint — that joint now sits at the chest wall, and centring the tail there
                    # would drag the sternum along with the bust.
                    bp_tail = bp
                    d2 = (
                        ((pts_w[:, 0] - bp_tail[0]) / 0.082) ** 2
                        + ((pts_w[:, 1] - (bp_tail[1] + 0.025)) / 0.088) ** 2
                        + ((pts_w[:, 2] - bp_tail[2]) / 0.085) ** 2
                    )
                    front_gate = _smoothstep(bp_tail[1] - 0.065, bp_tail[1] + 0.010, pts_w[:, 1])
                    w_legacy = np.exp(-d2) * front_gate
                    apex = rig.bust_apex.get(side_key)
                    if apex is not None:
                        w_br = np.maximum(
                            _bust_field(pts_w, apex, bp, float(rig.breast_weight)),
                            0.22 * float(rig.breast_weight) * w_legacy,
                        )
                    else:
                        w_br = float(rig.breast_weight) * w_legacy
                    b2 = extra_by_name.get(f"{b_nm}_2")
                    if b2 is None:
                        _steal_weight(
                            {chest_h, spine2_h}, extra_by_name[b_nm].name_hash, w_br,
                            base_k + col_i, max_frac=0.92,
                        )
                    else:
                        # Split the cup along its own base -> apex axis: the outer half rides the
                        # distal `phys_breast_l_2` segment so the bust keeps a real secondary lag.
                        # Use the measured apex when available so the split stays bust-size agnostic.
                        ax = (apex - bp) if apex is not None else (b2.world_pos - bp)
                        ax_len2 = max(float(ax @ ax), 1e-9)
                        t_ax = np.clip(((pts_w - bp[None, :]) @ ax) / ax_len2, 0.0, 1.0)
                        # Keep the main mound on the proximal chest-wall joint (`phys_breast_l/r`) and
                        # blend up to 24% of the outer dome onto `phys_breast_l/r_2` for soft secondary
                        # phase lag without turning the areola into a wooden hinge.
                        dist_gate = 0.24 * _smoothstep(0.25, 0.95, t_ax)
                        w_out = w_br * dist_gate
                        w_in = w_br - w_out
                        _steal_weight(
                            {chest_h, spine2_h}, b2.name_hash, w_out,
                            base_k + 18 + col_i, max_frac=0.92,
                        )
                        # Donors were already scaled by the distal steal, so renormalise the proximal
                        # fraction to still land exactly `w_in` of the ORIGINAL chest/spine2 weight.
                        rem = np.clip(1.0 - w_out, 1e-6, 1.0)
                        _steal_weight(
                            {chest_h, spine2_h}, extra_by_name[b_nm].name_hash, w_in / rem,
                            base_k + col_i, max_frac=0.92,
                        )

            for col_i, g_nm in ((2, "phys_butt_l"), (3, "phys_butt_r")):
                if g_nm in extra_by_name:
                    gp = extra_by_name[g_nm].world_pos
                    d2 = (
                        ((pts_w[:, 0] - gp[0]) / 0.085) ** 2
                        + ((pts_w[:, 1] - (gp[1] - 0.020)) / 0.085) ** 2
                        + ((pts_w[:, 2] - gp[2]) / 0.090) ** 2
                    )
                    rear_gate = 1.0 - _smoothstep(gp[1] - 0.010, gp[1] + 0.050, pts_w[:, 1])
                    w_bt = 0.52 * np.exp(-d2) * rear_gate
                    _steal_weight({hips_h}, extra_by_name[g_nm].name_hash, w_bt, base_k + col_i)

            # Flared skirt / side-holster hem spring chains (strictly lateral outward so inner thighs stay locked!)
            for col_i, sk_nm, sgn, donors in (
                (4, "phys_skirt_l", -1.0, {hips_h, l_thigh_h}),
                (5, "phys_skirt_r", +1.0, {hips_h, r_thigh_h}),
            ):
                if sk_nm in extra_by_name:
                    sp = extra_by_name[sk_nm].world_pos
                    side_x = sgn * pts_w[:, 0]
                    out_gate = _smoothstep(0.115, 0.165, side_x)
                    down_gate = 1.0 - _smoothstep(sp[2] + 0.03, sp[2] + 0.11, pts_w[:, 2])
                    bot_gate = _smoothstep(sp[2] - 0.24, sp[2] - 0.12, pts_w[:, 2])
                    d2 = (
                        ((pts_w[:, 0] - sp[0]) / 0.115) ** 2
                        + ((pts_w[:, 1] - sp[1]) / 0.155) ** 2
                        + ((pts_w[:, 2] - sp[2]) / 0.145) ** 2
                    )
                    w_sk = 0.45 * np.exp(-d2) * out_gate * down_gate * bot_gate
                    _steal_weight(donors, extra_by_name[sk_nm].name_hash, w_sk, base_k + col_i)

        # Loose jacket / coat hem, hanging front straps/tapes & puffy sleeve spring chains!
        if is_jacket_unit and len(pts_w) > 0:
            chest_z = float(rig.canonical_world_col["chest"][2, 3])
            torso_donors = {chest_h, spine2_h, spine1_h, hips_h}
            # Measure actual jacket back/torso Z span so BOTH cropped jackets (Z=1.22..1.52) and
            # long trenchcoats get rich smooth back-hem & side-hem spring drape!
            torso_back_m = (np.abs(pts_w[:, 0]) < 0.22) & (pts_w[:, 1] < 0.02)
            if np.count_nonzero(torso_back_m) >= 20:
                j_z_bot = float(np.percentile(pts_w[torso_back_m, 2], 5))
                j_z_top = float(np.percentile(pts_w[torso_back_m, 2], 95))
            else:
                j_z_bot = chest_z - 0.18
                j_z_top = chest_z + 0.14
            j_span = max(j_z_top - j_z_bot, 0.18)

            # 1. Back hem 2-bone chain (`phys_jacket_back_1/2`)
            if "phys_jacket_back_1" in extra_by_name and "phys_jacket_back_2" in extra_by_name:
                rear_gate = 1.0 - _smoothstep(-0.065, -0.020, pts_w[:, 1])
                mid_x_gate = 1.0 - _smoothstep(0.115, 0.175, np.abs(pts_w[:, 0]))
                down_ramp = 1.0 - _smoothstep(j_z_bot + 0.15 * j_span, j_z_bot + 0.72 * j_span, pts_w[:, 2])
                deep_ramp = 1.0 - _smoothstep(j_z_bot, j_z_bot + 0.42 * j_span, pts_w[:, 2])
                w_jb2 = 0.68 * rear_gate * mid_x_gate * deep_ramp
                w_jb1 = 0.54 * rear_gate * mid_x_gate * np.maximum(0.0, down_ramp - 0.65 * deep_ramp)
                _steal_weight(torso_donors, extra_by_name["phys_jacket_back_2"].name_hash, w_jb2, base_k + 6, max_frac=0.78)
                _steal_weight(torso_donors, extra_by_name["phys_jacket_back_1"].name_hash, w_jb1, base_k + 7, max_frac=0.72)

            # 2. Side hem L/R (`phys_jacket_l/r`)
            for col_i, j_nm, sgn in ((8, "phys_jacket_l", -1.0), (9, "phys_jacket_r", +1.0)):
                if j_nm in extra_by_name:
                    sx = sgn * pts_w[:, 0]
                    side_g = _smoothstep(0.085, 0.130, sx) * (1.0 - _smoothstep(0.205, 0.250, sx))
                    back_g = 1.0 - _smoothstep(0.030, 0.080, pts_w[:, 1])
                    dn_g = 1.0 - _smoothstep(j_z_bot + 0.10 * j_span, j_z_bot + 0.72 * j_span, pts_w[:, 2])
                    w_js = 0.60 * side_g * back_g * dn_g
                    _steal_weight(torso_donors, extra_by_name[j_nm].name_hash, w_js, base_k + col_i, max_frac=0.72)

            # 3. Free-hanging front jacket straps / tapes L/R (3-segment ribbon chain `phys_tape_l/r_1/2/3`)
            for col_a, col_b, col_c, pref_t, sgn in (
                (10, 11, 12, "phys_tape_l", -1.0),
                (13, 14, 15, "phys_tape_r", +1.0),
            ):
                t1_nm, t2_nm, t3_nm = f"{pref_t}_1", f"{pref_t}_2", f"{pref_t}_3"
                if t1_nm in extra_by_name and t2_nm in extra_by_name:
                    sx = sgn * pts_w[:, 0]
                    # Full lateral span of front-hanging jacket straps (covering wide-bust outward drape!)
                    sx_g = _smoothstep(0.085, 0.125, sx) * (1.0 - _smoothstep(0.220, 0.255, sx))
                    front_g = _smoothstep(0.008, 0.055, pts_w[:, 1])
                    dn1 = 1.0 - _smoothstep(chest_z - 0.14, chest_z + 0.03, pts_w[:, 2])
                    dn2 = 1.0 - _smoothstep(chest_z - 0.30, chest_z - 0.10, pts_w[:, 2])
                    if t3_nm in extra_by_name:
                        dn3 = 1.0 - _smoothstep(chest_z - 0.44, chest_z - 0.25, pts_w[:, 2])
                        w_t3 = 0.94 * sx_g * front_g * dn3
                        w_t2 = 0.84 * sx_g * front_g * np.maximum(0.0, dn2 - 0.78 * dn3)
                        w_t1 = 0.68 * sx_g * front_g * np.maximum(0.0, dn1 - 0.75 * dn2)
                        _steal_weight(torso_donors, extra_by_name[t3_nm].name_hash, w_t3, base_k + col_c, max_frac=0.94)
                        _steal_weight(torso_donors, extra_by_name[t2_nm].name_hash, w_t2, base_k + col_b, max_frac=0.86)
                        _steal_weight(torso_donors, extra_by_name[t1_nm].name_hash, w_t1, base_k + col_a, max_frac=0.76)
                    else:
                        w_t2 = 0.88 * sx_g * front_g * dn2
                        w_t1 = 0.66 * sx_g * front_g * np.maximum(0.0, dn1 - 0.72 * dn2)
                        _steal_weight(torso_donors, extra_by_name[t2_nm].name_hash, w_t2, base_k + col_b, max_frac=0.90)
                        _steal_weight(torso_donors, extra_by_name[t1_nm].name_hash, w_t1, base_k + col_a, max_frac=0.78)

            # 4. Loose puffy sleeve underside & flared cuffs L/R (`phys_sleeve_l/r`)
            for col_i, sl_nm, sgn, elb_nm, arm_donors in (
                (16, "phys_sleeve_l", -1.0, "l_elbow", {l_elb_h, l_sh_h}),
                (17, "phys_sleeve_r", +1.0, "r_elbow", {r_elb_h, r_sh_h}),
            ):
                if sl_nm in extra_by_name and elb_nm in rig.canonical_world_col:
                    ep = rig.canonical_world_col[elb_nm][:3, 3]
                    sx = sgn * pts_w[:, 0]
                    out_arm_g = _smoothstep(0.24, 0.32, sx) * (1.0 - _smoothstep(0.62, 0.68, sx))
                    hang_g = 1.0 - _smoothstep(ep[2] - 0.060, ep[2] + 0.045, pts_w[:, 2])
                    w_sl = 0.58 * out_arm_g * hang_g
                    _steal_weight(arm_donors, extra_by_name[sl_nm].name_hash, w_sl, base_k + col_i, max_frac=0.64)

        # Dedicated multi-segment tail spring chain (`phys_tail_1..4`) for Tail Units!
        if is_tail_unit and len(pts_w) > 0 and all(f"phys_tail_{k}" in extra_by_name for k in (1, 2, 3, 4)):
            t_pos = [extra_by_name[f"phys_tail_{k}"].world_pos for k in (1, 2, 3, 4)]
            hips_p_w = rig.canonical_world_col["hips"][:3, 3]
            # Project vertices onto tail root -> tip axis to assign smooth progressive multi-bone weights
            tail_root = hips_p_w + np.array([0.0, -0.09, 0.0])
            tail_tip = t_pos[-1]
            axis = tail_tip - tail_root
            axis_len = max(float(np.linalg.norm(axis)), 1e-4)
            u_ax = axis / axis_len
            s_param = np.clip(np.sum((pts_w - tail_root[None, :]) * u_ax[None, :], axis=1) / axis_len, 0.0, 1.0)
            # Clear non-tail weights and assign clean smooth hips -> phys_tail_1 -> 2 -> 3 -> 4 chain
            centers = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
            bw_chain = np.exp(-0.5 * ((s_param[:, None] - centers[None, :]) / 0.18) ** 2)
            bw_chain /= np.maximum(bw_chain.sum(axis=1, keepdims=True), 1e-9)
            chain_hashes = [hips_h] + [extra_by_name[f"phys_tail_{k}"].name_hash for k in (1, 2, 3, 4)]
            ext_h[:, :] = -1
            ext_w[:, :] = 0.0
            for ci, ch in enumerate(chain_hashes):
                ext_h[:, ci] = ch
                ext_w[:, ci] = bw_chain[:, ci]

    # PR #35 joint reweighting (after spatial physics injection so `known / total_sum` naturally protects
    # breasts, glutes, skirt flaps, jackets & tails, while keeping inboard chest/collarbone seesaw clamped).
    if (not is_helmet) and (not is_head_accessory) and (not is_tail_unit) and len(pts_w) > 0:
        ias_bone_pos = {nm: mat[:3, 3] for nm, mat in rig.canonical_world_col.items()}
        if shoulder_twist:
            ext_h, ext_w = compute_shoulder_twist_reweight(pts_w, ext_h, ext_w, ias_bone_pos)
        if knee_blend:
            ext_h, ext_w = compute_knee_weight_blend(
                pts_w, ext_h, ext_w, ias_bone_pos,
                asymmetric_sides=depth_adjusted_knees,
            )
        if shoulder_fix and not is_jacket_unit:
            ext_h, ext_w = compute_shoulder_reweight(
                pts_w, ext_h, ext_w, ias_bone_pos,
                allow_inboard_arm_gain=False,
            )

    # Rigid breast attachments: overwrite every vertex inside the capsule with identical weights
    # matching the underlying cup apex (`(1 - dist_frac) * cap` on `phys_breast_l/r`, `dist_frac * cap`
    # on `_2`, and `1 - cap` on `chest`) so the piece stays 100% rigid with zero cup slip.
    if np.any(rigid_mask):
        b_cap = float(np.clip(rig.breast_weight, 0.0, 1.0))
        for side_m, bone_nm in rigid_side_masks:
            if bone_nm not in extra_by_name:
                continue
            b_h = extra_by_name[bone_nm].name_hash
            b2_eb = extra_by_name.get(f"{bone_nm}_2")
            m = side_m & rigid_mask
            if not np.any(m):
                continue
            ext_h[m, :] = -1
            ext_w[m, :] = 0.0
            if b2_eb is not None:
                w2_val = b_cap * 0.24
                w1_val = b_cap - w2_val
                wc_val = max(0.0, 1.0 - b_cap)
                ext_h[m, 0] = b_h
                ext_w[m, 0] = w1_val
                ext_h[m, 1] = b2_eb.name_hash
                ext_w[m, 1] = w2_val
                if wc_val > 1e-6:
                    ext_h[m, 2] = chest_h
                    ext_w[m, 2] = wc_val
            else:
                ext_h[m, 0] = b_h
                ext_w[m, 0] = b_cap if b_cap < 0.999 else 1.0
                if b_cap < 0.999:
                    ext_h[m, 1] = chest_h
                    ext_w[m, 1] = 1.0 - b_cap
            if diag is not None:
                diag.append(
                    f"Rigid breast attachment: {int(np.count_nonzero(m))} vertices locked uniformly to `{bone_nm}`"
                )

    # Merge duplicate hashes across columns
    n_cols = ext_h.shape[1]
    for c1 in range(n_cols):
        for c2 in range(c1 + 1, n_cols):
            dup = (ext_h[:, c1] >= 0) & (ext_h[:, c1] == ext_h[:, c2])
            if np.any(dup):
                ext_w[dup, c1] += ext_w[dup, c2]
                ext_w[dup, c2] = 0.0
                ext_h[dup, c2] = -1

    # Select top-4 influences & snap to k / 2048 summing strictly to 1.0!
    order = np.argsort(-ext_w, axis=1)[:, :4]
    rows = np.arange(n_v)[:, None]
    top_h = ext_h[rows, order]
    top_w = ext_w[rows, order]
    wsum = top_w.sum(axis=1, keepdims=True)
    unw = wsum[:, 0] < 1e-6
    if np.any(unw):
        fb = head_h if is_helmet else hips_h
        top_h[unw, 0] = fb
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
    out_w = (scaled.astype(np.float32)) / 2048.0
    return out_h, out_w


def _read_old_bone_infos(toc: bytes, bone_info_off: int, end_off: int) -> list[tuple[list[int], list[list[int]]]]:
    """Parse `(real_indices, remaps)` for every LOD record in `BoneInfo`."""
    if bone_info_off == 0 or bone_info_off + 4 > len(toc):
        return []
    cnt = struct.unpack_from("<I", toc, bone_info_off)[0]
    rels = list(struct.unpack_from(f"<{cnt}I", toc, bone_info_off + 4))
    out: list[tuple[list[int], list[list[int]]]] = []
    for i in range(cnt):
        at = bone_info_off + rels[i]
        nb, _mo, rio, rmo = struct.unpack_from("<4I", toc, at)
        r_indices = list(struct.unpack_from(f"<{nb}I", toc, at + rio))
        rm_start = at + rmo
        rm_cnt = struct.unpack_from("<I", toc, rm_start)[0]
        remaps: list[list[int]] = []
        for r_i in range(rm_cnt):
            vo, vc = struct.unpack_from("<II", toc, rm_start + 4 + r_i * 8)
            remaps.append(list(struct.unpack_from(f"<{vc}I", toc, rm_start + vo)))
        out.append((r_indices, remaps))
    return out


def upgrade_merged_units_to_ias_custom_rig(
    unit_entries_by_hex: dict[str, PatchEntryPayload],
    helmet_hexes: set[str],
    rig: BaseModIasCustomRig,
    source_names_63: list[str],
    base_skin_hexes: set[str] | None = None,
    unit_roles: dict[str, str] | None = None,
    depth_adjusted_knees: set[str] | None = None,
    shoulder_weight_fix: bool = True,
    knee_joint_refit: bool = True,
    shoulder_twist_reweight: bool = False,
    rigid_attach_capsules: dict[str, list[dict[str, Any]]] | None = None,
) -> tuple[dict[str, PatchEntryPayload], list[str]]:
    """Upgrade all visual Units in `unit_entries_by_hex` in-memory to `rig` (custom feminine 63-bone
    proportions, shared C^inf posture diffeomorphism, synchronized shoulder/armpit skin-to-garment
    weights, and synchronized Breast/Butt/Hair/Skirt physics chains).
    """
    logs: list[str] = list(rig.diagnostics)
    canon_hash_to_name = {_murmur32_hd2(nm): nm for nm in source_names_63}
    extra_by_hash = {eb.name_hash: eb for eb in rig.extra_bones}
    extra_by_name = {eb.name: eb for eb in rig.extra_bones}
    fmt_sizes = {0: 4, 1: 8, 2: 12, 3: 16, 4: 4, 24: 16, 28: 4, 29: 4, 30: 4, 33: 4, 35: 8}

    skin_hex_low = {h.lower().removeprefix("0x") for h in (base_skin_hexes or set())}
    roles_low = {k.lower().removeprefix("0x"): v for k, v in (unit_roles or {}).items()}
    rigid_caps_by_hex = {
        k.lower().removeprefix("0x"): v for k, v in (rigid_attach_capsules or {}).items() if v
    }
    # Process base skin Units FIRST so their synchronized canonical weights can anchor puffy garments!
    ordered_items = sorted(
        unit_entries_by_hex.items(),
        key=lambda kv: (0 if kv[0].lower().removeprefix("0x") in skin_hex_low else 1, kv[0]),
    )
    skin_pts_chunks: list[np.ndarray] = []
    skin_h_chunks: list[np.ndarray] = []
    skin_w_chunks: list[np.ndarray] = []
    skin_tris_chunks: list[np.ndarray] = []
    skin_vert_cursor = 0
    skin_ref: tuple[Any, ...] | None = None

    upgraded: dict[str, PatchEntryPayload] = {}

    for uhex, orig_ent in ordered_items:
        is_base_skin = uhex.lower().removeprefix("0x") in skin_hex_low
        if (not is_base_skin) and skin_ref is None and skin_pts_chunks:
            sp_all = np.ascontiguousarray(np.vstack(skin_pts_chunks), dtype=np.float64)
            sh_all = np.vstack(skin_h_chunks)
            sw_all = np.vstack(skin_w_chunks)
            sf_all = np.ascontiguousarray(np.vstack(skin_tris_chunks), dtype=np.int64) if skin_tris_chunks else None
            skin_ref = (cKDTree(sp_all), sh_all, sw_all, sp_all, sf_all)
        if orig_ent.type_id != TYPE_UNIT or len(orig_ent.gpu_data) <= 2000:
            upgraded[uhex] = orig_ent
            continue

        toc = bytearray(orig_ent.toc_data)
        gpu = bytearray(orig_ent.gpu_data)
        is_helmet = uhex.lower() in helmet_hexes

        ver = struct.unpack_from("<I", toc, 0x2C)[0]
        t_off = struct.unpack_from("<I", toc, 0x34)[0]
        bone_info_off = struct.unpack_from("<I", toc, 0x58)[0]
        stream_info_off = struct.unpack_from("<I", toc, 0x5C)[0]
        mesh_info_off = struct.unpack_from("<I", toc, 0x64)[0]
        if t_off == 0 or bone_info_off == 0 or stream_info_off == 0 or mesh_info_off == 0:
            upgraded[uhex] = orig_ent
            continue

        # ── A. Parse old TransformInfo, BoneInfo & Stream#0 layout ───────────
        old_t_cnt, t_res0, t_res1, t_res2 = struct.unpack_from("<4I", toc, t_off)
        old_loc_off = t_off + 16
        old_mat_off = old_loc_off + old_t_cnt * 64
        old_ent_off = old_mat_off + old_t_cnt * 64
        old_hsh_off = old_ent_off + old_t_cnt * 4
        old_hashes = list(struct.unpack_from(f"<{old_t_cnt}I", toc, old_hsh_off))
        old_links = [struct.unpack_from("<HH", toc, old_ent_off + i * 4) for i in range(old_t_cnt)]
        old_worlds = [
            np.array(struct.unpack_from("<16f", toc, old_mat_off + i * 64), dtype=np.float64).reshape(4, 4)
            for i in range(old_t_cnt)
        ]
        old_bone_infos = _read_old_bone_infos(bytes(toc), bone_info_off, stream_info_off)

        # ── A2. Parse ALL skinned streams (`LOD0..LOD3` may live on separate streams `0, 1, ...`) ──
        scount = struct.unpack_from("<I", toc, stream_info_off)[0]
        stream_states: list[dict[str, Any]] = []
        for s_idx in range(scount):
            s_rel = struct.unpack_from("<I", toc, stream_info_off + 4 + s_idx * 4)[0]
            s_at = stream_info_off + s_rel
            n_comp = struct.unpack_from("<Q", toc, s_at + 328)[0]
            st_verts, st_stride = struct.unpack_from("<II", toc, s_at + 352)
            st_idx_cnt, st_idx_t = struct.unpack_from("<II", toc, s_at + 392)
            st_vo, _st_vs, st_io, _st_is = struct.unpack_from("<IIII", toc, s_at + 416)

            pos_off = nrm_off = bw_off = -1
            pos_fmt = nrm_fmt = bw_fmt = -1
            bi_comps: list[tuple[int, int]] = []  # (eff_fmt, byte_offset)
            cur_b = 0
            fmt_ok = True
            for ci in range(n_comp):
                kind, fmt, cidx, _ = struct.unpack_from("<IIIQ", toc, s_at + 8 + 20 * ci)
                eff_fmt = (fmt + 4) if (ver in (1, 10800436, 10800437) and fmt > 16) else fmt
                bsz = fmt_sizes.get(eff_fmt)
                if bsz is None:
                    # Unknown component width: the cursor cannot be advanced safely.
                    fmt_ok = False
                    break
                if kind == 0 and cidx == 0:
                    pos_off, pos_fmt = cur_b, eff_fmt
                elif kind == 1 and cidx == 0:
                    nrm_off, nrm_fmt = cur_b, eff_fmt
                elif kind == 7 and cidx == 0:
                    bw_off, bw_fmt = cur_b, eff_fmt
                elif kind == 6:
                    bi_comps.append((eff_fmt, cur_b))
                cur_b += bsz

            # Only formats we can round-trip at a fixed byte width may be rewritten in place;
            # `fmt 29` (4 B `vec4_1010102`) weights would be clobbered by an 8 B `half4` write.
            fmt_ok = fmt_ok and (
                pos_fmt in UNIT_POS_FMT_SUPPORTED
                and bw_fmt in UNIT_BW_FMT_SUPPORTED
                and (nrm_off < 0 or nrm_fmt in UNIT_NRM_FMT_SUPPORTED)
                and bool(bi_comps)
                and all(f in UNIT_BI_FMT_SUPPORTED for f, _ in bi_comps)
            )
            upgradable = (
                fmt_ok and st_verts > 0 and pos_off >= 0 and nrm_off >= 0 and bw_off >= 0
            )
            if upgradable:
                vbuf_all = np.frombuffer(gpu, dtype=np.uint8, count=st_verts * st_stride, offset=st_vo).reshape(st_verts, st_stride).copy()
                idx_dt = np.uint32 if st_idx_t == 1 else np.uint16
                ibuf_all = np.frombuffer(gpu, dtype=idx_dt, count=st_idx_cnt, offset=st_io).astype(np.int32)
                all_new_pos = vbuf_all[:, pos_off : pos_off + 12].copy().view(np.float32).reshape(st_verts, 3).astype(np.float64)
                stream_states.append({
                    "upgradable": True,
                    "st_verts": st_verts,
                    "st_stride": st_stride,
                    "st_vo": st_vo,
                    "pos_off": pos_off,
                    "nrm_off": nrm_off,
                    "bw_off": bw_off,
                    "bw_fmt": bw_fmt,
                    "bi_comps": bi_comps,
                    "vbuf_all": vbuf_all,
                    "ibuf_all": ibuf_all,
                    "all_new_pos": all_new_pos,
                    "all_new_nrm": np.tile(np.array([[0.0, 1.0, 0.0]]), (st_verts, 1)),
                    "all_new_h": np.zeros((st_verts, 4), dtype=np.uint32),
                    "all_new_w": np.zeros((st_verts, 4), dtype=np.float32),
                    "covered_mask": np.zeros(st_verts, dtype=bool),
                    "slice_done": set(),
                })
            else:
                stream_states.append({"upgradable": False})

        if not any(ss["upgradable"] for ss in stream_states):
            upgraded[uhex] = orig_ent
            continue

        # ── B. Decode every visual LOD mesh slice across ALL skinned streams ──
        m_cnt = struct.unpack_from("<I", toc, mesh_info_off)[0]
        mesh_xf_indices: set[int] = {0}
        # Precompute node -> nearest canonical 63 ancestor hash once per Unit (vectorized remap!)
        fb_canon_h = _murmur32_hd2("head" if is_helmet else "hips")
        node_to_canon_h = np.full(old_t_cnt, fb_canon_h, dtype=np.int64)
        for tn in range(old_t_cnt):
            cur_n = tn
            nh_c = old_hashes[cur_n]
            seen_a: set[int] = set()
            while nh_c not in canon_hash_to_name and cur_n not in seen_a and 0 <= cur_n < len(old_links):
                seen_a.add(cur_n)
                par_n = old_links[cur_n][1]
                if par_n == cur_n or par_n >= len(old_hashes):
                    break
                cur_n = par_n
                nh_c = old_hashes[cur_n]
            if nh_c in canon_hash_to_name:
                node_to_canon_h[tn] = nh_c

        vis_mesh_indices: list[int] = []

        for mi in range(m_cnt):
            m_rel = struct.unpack_from("<I", toc, mesh_info_off + 4 + mi * 4)[0]
            m_at = mesh_info_off + m_rel
            xf_i = struct.unpack_from("<I", toc, m_at + 48)[0]
            lod_i = struct.unpack_from("<i", toc, m_at + 56)[0]
            st_i = struct.unpack_from("<I", toc, m_at + 60)[0]
            nsec, sec_o = struct.unpack_from("<II", toc, m_at + 120)
            if xf_i < old_t_cnt:
                mesh_xf_indices.add(int(xf_i))
            if lod_i < 0 or st_i >= len(stream_states) or not stream_states[st_i]["upgradable"] or nsec == 0:
                continue
            ss = stream_states[st_i]
            vis_mesh_indices.append(mi)

            # Determine full vertex span `[v_min, v_end)` of this LOD mesh across its sections
            secs = [struct.unpack_from("<6I", toc, m_at + sec_o + 24 * si) for si in range(nsec)]
            v_start = min(s[1] for s in secs)
            v_end = max(s[1] + s[2] for s in secs)
            if v_end <= v_start or (v_start, v_end) in ss["slice_done"]:
                continue
            ss["slice_done"].add((v_start, v_end))
            vc = v_end - v_start

            W_mesh = old_worlds[xf_i] if xf_i < len(old_worlds) else np.eye(4)
            vslice = ss["vbuf_all"][v_start:v_end]
            s_pos_off = ss["pos_off"]
            s_nrm_off = ss["nrm_off"]
            s_bw_off = ss["bw_off"]
            s_bi_comps = ss["bi_comps"]
            ibuf_all = ss["ibuf_all"]

            loc_pos = vslice[:, s_pos_off : s_pos_off + 12].copy().view(np.float32).reshape(vc, 3).astype(np.float64)
            loc_oct = vslice[:, s_nrm_off : s_nrm_off + 4].copy().view(np.uint32).reshape(vc)
            loc_nrm = _decode_oct_normals_vec(loc_oct)
            # Decode BONE_WEIGHT at its declared component width (fmt 35 = half4, fmt 3 = float4).
            bw_bytes = UNIT_BW_BYTES[ss["bw_fmt"]]
            if ss["bw_fmt"] == 35:
                raw_bw = vslice[:, s_bw_off : s_bw_off + bw_bytes].copy().view(np.float16).reshape(vc, 4).astype(np.float64)
            else:  # fmt 3: four float32 weights
                raw_bw = vslice[:, s_bw_off : s_bw_off + bw_bytes].copy().view(np.float32).reshape(vc, 4).astype(np.float64)
            bi0_fmt, bi0_off = s_bi_comps[0]
            if bi0_fmt == 28:
                raw_bi = vslice[:, bi0_off : bi0_off + 4].copy().astype(np.int32)
            else:
                raw_bi = vslice[:, bi0_off : bi0_off + 16].copy().view(np.uint32).reshape(vc, 4).astype(np.int32)

            # Convert from old mesh node frame -> native world space
            pts_w_old = loc_pos @ W_mesh[:3, :3] + W_mesh[3, :3]
            nrm_w_old = loc_nrm @ W_mesh[:3, :3]
            n_ln = np.linalg.norm(nrm_w_old, axis=1, keepdims=True)
            nrm_w_old = np.where(n_ln > 1e-9, nrm_w_old / np.maximum(n_ln, 1e-9), np.array([[0.0, 1.0, 0.0]]))

            # Resolve per-vertex group_index from section triangles to decode BoneInfo remaps accurately
            vert_grp = np.zeros(vc, dtype=np.int32)
            unit_tris_local: list[np.ndarray] = []
            for _m_idx_s, sv_off, _sv_cnt, si_off, si_cnt, s_grp in secs:
                if si_cnt >= 3:
                    s_tris = ibuf_all[si_off : si_off + si_cnt] + int(sv_off - v_start)
                    valid_v = s_tris[(s_tris >= 0) & (s_tris < vc)]
                    vert_grp[valid_v] = int(s_grp)
                    if is_base_skin and (not is_helmet) and lod_i == 0:
                        t_cnt = si_cnt // 3
                        t3 = s_tris[: t_cnt * 3].reshape(t_cnt, 3)
                        ok_t = np.all((t3 >= 0) & (t3 < vc), axis=1)
                        if np.any(ok_t):
                            unit_tris_local.append(t3[ok_t])

            bi_rec_idx = min(max(lod_i, 0), len(old_bone_infos) - 1)
            r_indices, remaps = old_bone_infos[bi_rec_idx]

            pal_to_canon_h = np.full(len(r_indices), -1, dtype=np.int64)
            if r_indices:
                r_arr = np.array(r_indices, dtype=np.int32)
                ok_r = (r_arr >= 0) & (r_arr < old_t_cnt)
                pal_to_canon_h[ok_r] = node_to_canon_h[r_arr[ok_r]]

            mapped_h = np.full((vc, 4), -1, dtype=np.int64)
            mapped_w = np.where(raw_bw > 1e-5, raw_bw, 0.0)
            for grp_i in np.unique(vert_grp):
                gmask = vert_grp == grp_i
                rm_tbl = remaps[int(grp_i)] if (remaps and 0 <= int(grp_i) < len(remaps)) else None
                b_sub = raw_bi[gmask]
                w_sub = mapped_w[gmask]
                if rm_tbl is not None and len(rm_tbl) > 0:
                    rm_arr = np.array(rm_tbl, dtype=np.int32)
                    ok_b = (w_sub > 0.0) & (b_sub >= 0) & (b_sub < len(rm_arr))
                    pal_sub = np.where(ok_b, rm_arr[np.clip(b_sub, 0, len(rm_arr) - 1)], -1)
                else:
                    pal_sub = np.where(w_sub > 0.0, b_sub, -1)
                if len(pal_to_canon_h) > 0:
                    ok_p = (pal_sub >= 0) & (pal_sub < len(pal_to_canon_h))
                    mapped_h[gmask] = np.where(ok_p, pal_to_canon_h[np.clip(pal_sub, 0, len(pal_to_canon_h) - 1)], -1)

            # Evaluate shared C^inf feminine IAS posture/proportion diffeomorphism!
            pts_w_new = eval_feminine_ias_diffeomorphism(pts_w_old, rig.z_ground_shift, rig.posture_strength)
            nrm_w_new = eval_feminine_ias_normals(pts_w_old, nrm_w_old, rig.z_ground_shift, rig.posture_strength)

            if is_base_skin and (not is_helmet) and lod_i == 0:
                sh_sync, sw_sync = _synchronize_girdle_and_strip_sockets(pts_w_new, mapped_h, mapped_w)
                ias_bone_pos = {nm: mat[:3, 3] for nm, mat in rig.canonical_world_col.items()}
                if shoulder_twist_reweight:
                    sh_sync, sw_sync = compute_shoulder_twist_reweight(pts_w_new, sh_sync, sw_sync, ias_bone_pos)
                if knee_joint_refit:
                    sh_sync, sw_sync = compute_knee_weight_blend(
                        pts_w_new, sh_sync, sw_sync, ias_bone_pos,
                        asymmetric_sides=depth_adjusted_knees,
                    )
                if shoulder_weight_fix:
                    sh_sync, sw_sync = compute_shoulder_reweight(
                        pts_w_new, sh_sync, sw_sync, ias_bone_pos,
                        allow_inboard_arm_gain=False,
                    )
                # Exclude Torso's inner shoulder-socket stump (`|X| > 0.222 m` when piece spans midline)
                # so `skin_ref` only indexes the true outer skin envelope!
                spans_midline = (float(pts_w_new[:, 0].min()) < -0.05) and (float(pts_w_new[:, 0].max()) > 0.05)
                keep_outer = (np.abs(pts_w_new[:, 0]) <= 0.222) if spans_midline else np.ones(len(pts_w_new), dtype=bool)
                c_w = sh_sync.shape[1]
                if c_w < 5:
                    sh_pad = np.hstack([sh_sync, np.full((len(pts_w_new), 5 - c_w), -1, dtype=np.int64)])
                    sw_pad = np.hstack([sw_sync, np.zeros((len(pts_w_new), 5 - c_w), dtype=np.float64)])
                else:
                    top5_ord = np.argsort(-sw_sync, axis=1)[:, :5]
                    r_idx_s = np.arange(len(pts_w_new))[:, None]
                    sh_pad = sh_sync[r_idx_s, top5_ord]
                    sw_pad = sw_sync[r_idx_s, top5_ord]
                n_kept = int(keep_outer.sum())
                skin_pts_chunks.append(pts_w_new[keep_outer])
                skin_h_chunks.append(sh_pad[keep_outer])
                skin_w_chunks.append(sw_pad[keep_outer])
                if unit_tris_local and n_kept > 0:
                    u_tris = np.vstack(unit_tris_local)
                    tri_keep = keep_outer[u_tris[:, 0]] & keep_outer[u_tris[:, 1]] & keep_outer[u_tris[:, 2]]
                    if np.any(tri_keep):
                        local_remap = np.full(vc, -1, dtype=np.int64)
                        local_remap[keep_outer] = np.arange(n_kept, dtype=np.int64) + skin_vert_cursor
                        skin_tris_chunks.append(local_remap[u_tris[tri_keep]])
                skin_vert_cursor += n_kept

            out_h, out_w = _apply_spatial_physics_weights(
                pts_w_new,
                mapped_h,
                mapped_w,
                is_helmet,
                rig,
                skin_ref=(None if is_base_skin else skin_ref),
                nrms_w=nrm_w_new,
                unit_role=roles_low.get(uhex.lower().removeprefix("0x"), ""),
                shoulder_fix=shoulder_weight_fix,
                knee_blend=knee_joint_refit,
                shoulder_twist=shoulder_twist_reweight,
                depth_adjusted_knees=depth_adjusted_knees,
                rigid_capsules=rigid_caps_by_hex.get(uhex.lower().removeprefix("0x")),
                diag=logs,
            )

            ss["all_new_pos"][v_start:v_end] = pts_w_new
            ss["all_new_nrm"][v_start:v_end] = nrm_w_new
            ss["all_new_h"][v_start:v_end] = out_h
            ss["all_new_w"][v_start:v_end] = out_w
            ss["covered_mask"][v_start:v_end] = True

        # ── C. Rebuild TransformInfo (all 63 custom canonical bones + Unit's active physics chains) ──
        keep_old_set: set[int] = set(mesh_xf_indices)
        for i, h in enumerate(old_hashes):
            if h in canon_hash_to_name:
                keep_old_set.add(i)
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

        # Ensure all 63 canonical bones exist in TransformInfo even if a Helmet/Limb donor omitted some
        old_to_new_idx: dict[int, int] = {}
        new_locals: list[tuple[tuple[float, ...], tuple[float, float, float], tuple[float, float, float], float]] = []
        new_worlds_col: list[np.ndarray] = []
        new_worlds_row: list[tuple[float, ...]] = []
        new_entries: list[tuple[int, int]] = []
        new_hashes: list[int] = []
        hash_to_node_idx: dict[int, int] = {}

        for i in sorted(keep_old_set):
            inc, old_par = old_links[i]
            nh = old_hashes[i]
            if nh in canon_hash_to_name and nh in hash_to_node_idx:
                old_to_new_idx[i] = hash_to_node_idx[nh]
                continue
            new_i = len(new_hashes)
            old_to_new_idx[i] = new_i
            if new_i == 0:
                inc, par = 0, 0
            elif i in mesh_xf_indices and nh not in canon_hash_to_name:
                # Reset mesh transform nodes to root-parented Identity so Stream#0 world coords render 1:1!
                inc, par = 1, 0
            elif old_par == i or old_par not in old_to_new_idx:
                inc, par = 1, 0
            else:
                inc, par = 1, old_to_new_idx[old_par]

            if nh in canon_hash_to_name:
                W_col = rig.canonical_world_col[canon_hash_to_name[nh]].copy()
            else:
                W_col = np.eye(4, dtype=np.float64)

            W_par = new_worlds_col[par] if (new_i > 0 and par < len(new_worlds_col) and par != new_i) else None
            rot9, pos3 = _local_from_world_col(W_col, W_par)
            new_locals.append((rot9, pos3, (1.0, 1.0, 1.0), 0.0))
            new_worlds_col.append(W_col)
            new_worlds_row.append(_col_to_row16(W_col))
            new_entries.append((inc, par))
            new_hashes.append(nh)
            hash_to_node_idx[nh] = new_i

        # Ensure any canonical ancestor needed by synchronized girdle weights or extra physics bones is present
        canon_parent_map = {
            "boss": "root",
            "hips": "boss",
            "spine1": "boss",
            "spine2": "spine1",
            "chest": "spine2",
            "l_clavicle": "chest",
            "r_clavicle": "chest",
            "l_shoulder": "l_clavicle",
            "r_shoulder": "r_clavicle",
            "l_shoulder_twist": "l_shoulder",
            "r_shoulder_twist": "r_shoulder",
            "l_elbow": "l_shoulder",
            "r_elbow": "r_shoulder",
            "neck": "chest",
            "head": "neck",
            "l_thigh": "hips",
            "r_thigh": "hips",
        }
        req_bones_list = [
            "root", "boss", "hips", "spine1", "spine2", "chest",
            "l_clavicle", "r_clavicle", "l_shoulder", "r_shoulder",
            "l_elbow", "r_elbow",
            "neck", "head", "l_thigh", "r_thigh",
        ]
        if shoulder_twist_reweight:
            req_bones_list.extend(["l_shoulder_twist", "r_shoulder_twist"])
        for req_c in req_bones_list:
            rh = _murmur32_hd2(req_c)
            if rh not in hash_to_node_idx and req_c in rig.canonical_world_col:
                p_nm = canon_parent_map.get(req_c)
                p_idx = hash_to_node_idx.get(_murmur32_hd2(p_nm), 0) if p_nm else 0
                W_col = rig.canonical_world_col[req_c].copy()
                W_par = new_worlds_col[p_idx] if len(new_worlds_col) > 0 else None
                rot9, pos3 = _local_from_world_col(W_col, W_par)
                ni = len(new_hashes)
                new_locals.append((rot9, pos3, (1.0, 1.0, 1.0), 0.0))
                new_worlds_col.append(W_col)
                new_worlds_row.append(_col_to_row16(W_col))
                new_entries.append((1 if ni > 0 else 0, p_idx))
                new_hashes.append(rh)
                hash_to_node_idx[rh] = ni

        # Append active custom physics chains (`*_rt` + simulated + `*_tp`) referenced across ALL upgraded streams
        referenced_hashes: set[int] = set()
        for ss in stream_states:
            if ss["upgradable"]:
                referenced_hashes.update(int(x) for x in np.unique(ss["all_new_h"][ss["all_new_w"] > 0.0]))
        needed_extra_names: set[str] = set()
        for hv in referenced_hashes:
            if hv in extra_by_hash:
                cur_eb: IasExtraBone | None = extra_by_hash[hv]
                while cur_eb is not None and cur_eb.name not in needed_extra_names:
                    needed_extra_names.add(cur_eb.name)
                    cur_eb = extra_by_name.get(cur_eb.parent_name)

        changed_ex = True
        while changed_ex:
            changed_ex = False
            for eb in rig.extra_bones:
                if eb.parent_name in needed_extra_names and eb.name not in needed_extra_names:
                    if len(new_hashes) + len(needed_extra_names) < 245:
                        needed_extra_names.add(eb.name)
                        changed_ex = True

        needed_first_child: dict[str, IasExtraBone] = {}
        for eb in rig.extra_bones:
            if eb.name in needed_extra_names and eb.parent_name in needed_extra_names:
                needed_first_child.setdefault(eb.parent_name, eb)

        for eb in rig.extra_bones:
            if eb.name not in needed_extra_names:
                continue
            par_h = _murmur32_hd2(eb.parent_name)
            par_idx = hash_to_node_idx[par_h]
            W_par = new_worlds_col[par_idx]

            ch_eb = needed_first_child.get(eb.name)
            d_seg = (ch_eb.world_pos - eb.world_pos) if ch_eb is not None else (eb.world_pos - W_par[:3, 3])
            seg_len = float(np.linalg.norm(d_seg))
            if seg_len > 1e-6:
                y_ax = d_seg / seg_len
                hint = np.array([0.0, 0.0, 1.0]) if abs(float(y_ax[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
                x_ax = np.cross(y_ax, hint)
                x_ax /= max(float(np.linalg.norm(x_ax)), 1e-12)
                z_ax = np.cross(x_ax, y_ax)
                z_ax /= max(float(np.linalg.norm(z_ax)), 1e-12)
                W_col = np.eye(4, dtype=np.float64)
                W_col[:3, 0] = x_ax
                W_col[:3, 1] = y_ax
                W_col[:3, 2] = z_ax
                W_col[:3, 3] = eb.world_pos
            else:
                W_col = W_par.copy()
                W_col[:3, 3] = eb.world_pos

            rot9, pos3 = _local_from_world_col(W_col, W_par)
            ni = len(new_hashes)
            new_locals.append((rot9, pos3, (1.0, 1.0, 1.0), 0.0))
            new_worlds_col.append(W_col)
            new_worlds_row.append(_col_to_row16(W_col))
            new_entries.append((1, par_idx))
            new_hashes.append(eb.name_hash)
            hash_to_node_idx[eb.name_hash] = ni

        # Serialize new TransformInfo (16-byte aligned) & shift subsequent TOC header offsets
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

        # ── D. Rebuild BoneInfo with unified skin palette & InverseBindMatrices ──
        active_hashes = sorted(referenced_hashes & set(hash_to_node_idx.keys()))
        if not active_hashes:
            active_hashes = [_murmur32_hd2("head" if is_helmet else "hips")]
        real_indices = [hash_to_node_idx[h] for h in active_hashes]
        hash_to_pal_slot = {h: slot_i for slot_i, h in enumerate(active_hashes)}
        # `fmt 28` bone indices spend one byte per slot, so a palette wider than 256 would wrap
        # via `astype(np.uint8)` and silently merge two distinct bones. Observed donor palettes
        # already reach 248 before IAS appends its `phys_*` bones, so fail loudly here instead.
        if len(active_hashes) > UNIT_BONE_INDEX_PALETTE_MAX and any(
            f == 28 for ss in stream_states if ss["upgradable"] for f, _ in ss["bi_comps"]
        ):
            raise ValueError(
                f"Unit {uhex} needs a {len(active_hashes)}-bone skin palette but its bone indices "
                f"are 4-byte (`fmt 28`), which can only address {UNIT_BONE_INDEX_PALETTE_MAX} bones"
            )
        ibm_bytes_list = [_invert_rigid_row16_bytes(new_worlds_row[ri]) for ri in real_indices]

        bone_info_off_new = struct.unpack_from("<I", toc, 0x58)[0]
        stream_info_off_new = struct.unpack_from("<I", toc, 0x5C)[0]
        bi_cnt = struct.unpack_from("<I", toc, bone_info_off_new)[0]
        remap_counts = []
        for bi_i in range(bi_cnt):
            rel = struct.unpack_from("<I", toc, bone_info_off_new + 4 + bi_i * 4)[0]
            at = bone_info_off_new + rel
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

        old_bi_len = stream_info_off_new - bone_info_off_new
        bi_delta = len(bi_block) - old_bi_len
        toc = bytearray(bytes(toc[:bone_info_off_new]) + bytes(bi_block) + bytes(toc[stream_info_off_new:]))
        _shift_toc_header_offsets(toc, (0x5C, 0x60, 0x64, 0x70), stream_info_off_new, bi_delta)

        # ── E. Encode ALL upgraded visual stream vertex buffers & update MeshInfo TransformIndex + CullingBounds ──
        bounds_chunks: list[np.ndarray] = []
        total_up_verts = 0
        for ss in stream_states:
            if not ss["upgradable"]:
                continue
            s_verts = ss["st_verts"]
            s_stride = ss["st_stride"]
            s_vo = ss["st_vo"]
            total_up_verts += s_verts
            pos_f32 = ss["all_new_pos"].astype(np.float32)
            oct_u32 = _encode_oct_normals_vec(ss["all_new_nrm"])
            bw_bytes = UNIT_BW_BYTES[ss["bw_fmt"]]
            bw_pack = ss["all_new_w"].astype(np.float16) if ss["bw_fmt"] == 35 else ss["all_new_w"].astype(np.float32)

            pal_idx_arr = np.zeros((s_verts, 4), dtype=np.uint32)
            s_h = ss["all_new_h"]
            s_w = ss["all_new_w"]
            for slot_k in range(4):
                col_h = s_h[:, slot_k]
                col_w = s_w[:, slot_k]
                for h_val, p_slot in hash_to_pal_slot.items():
                    m_h = (col_w > 0.0) & (col_h == h_val)
                    if np.any(m_h):
                        pal_idx_arr[m_h, slot_k] = p_slot

            vb = ss["vbuf_all"]
            vb[:, ss["pos_off"] : ss["pos_off"] + 12] = pos_f32.view(np.uint8).reshape(s_verts, 12)
            vb[:, ss["nrm_off"] : ss["nrm_off"] + 4] = oct_u32.view(np.uint8).reshape(s_verts, 4)
            vb[:, ss["bw_off"] : ss["bw_off"] + bw_bytes] = (
                np.ascontiguousarray(bw_pack).view(np.uint8).reshape(s_verts, bw_bytes)
            )
            for bic_fmt, bic_off in ss["bi_comps"]:
                if bic_fmt == 28:
                    # Palette width is validated <= 256 above, so this clip can never silently
                    # merge two distinct bones.
                    vb[:, bic_off : bic_off + 4] = np.clip(pal_idx_arr, 0, 255).astype(np.uint8)
                elif bic_fmt == 24:
                    vb[:, bic_off : bic_off + 16] = pal_idx_arr.astype(np.uint32).view(np.uint8).reshape(s_verts, 16)

            gpu[s_vo : s_vo + s_verts * s_stride] = vb.tobytes()
            cov = ss["covered_mask"]
            bounds_chunks.append(pos_f32[cov] if np.any(cov) else pos_f32)

        mesh_info_off_new = struct.unpack_from("<I", toc, 0x64)[0]
        for mi_all in range(m_cnt):
            m_rel_a = struct.unpack_from("<I", toc, mesh_info_off_new + 4 + mi_all * 4)[0]
            m_at_a = mesh_info_off_new + m_rel_a
            old_xf_a = struct.unpack_from("<I", toc, m_at_a + 48)[0]
            if old_xf_a in old_to_new_idx:
                struct.pack_into("<I", toc, m_at_a + 48, old_to_new_idx[old_xf_a])

        bounds_pts = np.vstack(bounds_chunks) if bounds_chunks else np.zeros((1, 3), dtype=np.float32)
        min_xyz = bounds_pts.min(axis=0) - 0.35
        max_xyz = bounds_pts.max(axis=0) + 0.35
        max_rad = max(float(np.sqrt((bounds_pts ** 2).sum(axis=1)).max()) + 0.35, 2.5)
        for mi_v in vis_mesh_indices:
            m_rel_v = struct.unpack_from("<I", toc, mesh_info_off_new + 4 + mi_v * 4)[0]
            m_at_v = mesh_info_off_new + m_rel_v
            struct.pack_into(
                "<7f", toc, m_at_v + 8,
                float(min_xyz[0]), float(min_xyz[1]), float(min_xyz[2]),
                float(max_xyz[0]), float(max_xyz[1]), float(max_xyz[2]),
                max_rad,
            )

        upgraded[uhex] = PatchEntryPayload(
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
            f"Upgraded IAS Unit {uhex} ({'Helmet' if is_helmet else 'Body/Outfit'}): "
            f"verts={total_up_verts}, transform_nodes={new_t_cnt}, skin_palette={nb_pal}, extra_phys={len(needed_extra_names)}"
        )

    return upgraded, logs
