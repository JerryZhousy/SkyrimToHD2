"""Joint geometry & skin-weight refinement ported from HD2ModManager PR #35.

Provides three vectorised, deterministic passes for Route B (`hd2_mod` base-character
pipeline) — and optional option plumbing for Route A (`vpk2patch`):

1. `align_route_b_units_knee_depth`:
   Measures the sagittal (`Y`) knee cross-section on strongly bound leg meshes
   (`thigh + knee >= 0.85`). When a leg's knee section sits behind HD2's knee pivot
   (insufficient anterior knee clearance), shifts leg/boot geometry smoothly forward
   along `+Y` (0 at hips -> smoothstep to `<= 35 mm` at knee -> constant rigid shift
   below knee so high-heeled feet & shoes never distort).

2. `compute_knee_weight_blend`:
   Softens rigid `thigh <-> knee` transitions around the knee axis (`<= 16 cm` axial,
   `<= 18 cm` radial). Knees that received forward depth alignment automatically use
   the asymmetric front-narrow / back-wide `KneeCalfFraction` profile so the patella
   tracks the calf cleanly during deep squats while preserving loose skirt/tail weights.

3. `compute_shoulder_reweight` (plus optional `compute_shoulder_twist_reweight`):
   Continuously redistributes over-concentrated `shoulder` weights (often 60-82% on
   donor bodies) toward `clavicle` / trunk within `9-16 cm` of the shoulder pivot,
   gated by `known / total_sum` and elbow falloff so jiggle/head/hair bones stay intact.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from .ias_exporter import (
    TYPE_UNIT,
    UNIT_BI_FMT_SUPPORTED,
    UNIT_BONE_INDEX_PALETTE_MAX,
    UNIT_BW_BYTES,
    UNIT_BW_FMT_SUPPORTED,
    UNIT_NRM_FMT_SUPPORTED,
    UNIT_POS_FMT_SUPPORTED,
    PatchEntryPayload,
    murmur32_hd2 as _murmur32_hd2,
)


_FMT_SIZES: dict[int, int] = {
    0: 4,
    1: 8,
    2: 12,
    3: 16,
    4: 4,
    24: 16,
    28: 4,
    29: 4,
    30: 4,
    33: 4,
    35: 8,
}


def smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray:
    """Hermite smoothstep clamped to [0, 1]."""
    arr = np.asarray(x, dtype=np.float64)
    if abs(edge1 - edge0) < 1e-12:
        return (arr >= edge1).astype(np.float64)
    t = np.clip((arr - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# Canonical HD2 bone hashes
_H_CHEST = _murmur32_hd2("chest")
_H_SPINE = _murmur32_hd2("spine")
_H_SPINE1 = _murmur32_hd2("spine1")
_H_SPINE2 = _murmur32_hd2("spine2")
_TRUNK_HASHES = (_H_CHEST, _H_SPINE, _H_SPINE1, _H_SPINE2)

_SHOULDER_SIDES = (
    ("l", -1.0),
    ("r", +1.0),
)

_LEG_BONE_NAMES_BY_SIDE = {
    "l": ("l_thigh", "l_knee", "l_foot", "l_ball", "l_toe"),
    "r": ("r_thigh", "r_knee", "r_foot", "r_ball", "r_toe"),
}
_LEG_HASHES_BY_SIDE = {
    side: tuple(_murmur32_hd2(nm) for nm in nms)
    for side, nms in _LEG_BONE_NAMES_BY_SIDE.items()
}


# ── Pure math functions (unit-testable, coordinate-space agnostic) ─────────────


def knee_section_depth(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float | None:
    """Intersect a triangle (relative to knee pivot) with the Y-axis line through (0, 0, 0) in XZ."""
    ab = b - a
    ac = c - a
    det = float(ab[0] * ac[2] - ab[2] * ac[0])
    if abs(det) < 1e-12:
        return None
    u = float((a[2] * ac[0] - a[0] * ac[2]) / det)
    v = float((a[0] * ab[2] - a[2] * ab[0]) / det)
    tol = 1e-8
    if u >= -tol and v >= -tol and (u + v) <= 1.0 + tol:
        return float(a[1] + ab[1] * u + ac[1] * v)
    return None


def knee_section_depths_batch(
    v_rel: np.ndarray,
    tris: np.ndarray,
    tri_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorised version of `knee_section_depth` over triangles `(M, 3)`."""
    if len(tris) == 0:
        return np.empty(0, dtype=np.float64)
    if tri_mask is not None:
        tris = tris[tri_mask]
    if len(tris) == 0:
        return np.empty(0, dtype=np.float64)

    a = v_rel[tris[:, 0]].astype(np.float64)
    b = v_rel[tris[:, 1]].astype(np.float64)
    c = v_rel[tris[:, 2]].astype(np.float64)
    ab = b - a
    ac = c - a

    # Quick XZ bounding-box cull around origin before determinant math
    min_x = np.minimum(np.minimum(a[:, 0], b[:, 0]), c[:, 0])
    max_x = np.maximum(np.maximum(a[:, 0], b[:, 0]), c[:, 0])
    min_z = np.minimum(np.minimum(a[:, 2], b[:, 2]), c[:, 2])
    max_z = np.maximum(np.maximum(a[:, 2], b[:, 2]), c[:, 2])
    cand = (min_x <= 1e-6) & (max_x >= -1e-6) & (min_z <= 1e-6) & (max_z >= -1e-6)
    if not np.any(cand):
        return np.empty(0, dtype=np.float64)

    a = a[cand]
    ab = ab[cand]
    ac = ac[cand]
    det = ab[:, 0] * ac[:, 2] - ab[:, 2] * ac[:, 0]
    ok_det = np.abs(det) >= 1e-12
    if not np.any(ok_det):
        return np.empty(0, dtype=np.float64)

    a = a[ok_det]
    ab = ab[ok_det]
    ac = ac[ok_det]
    det = det[ok_det]

    u = (a[:, 2] * ac[:, 0] - a[:, 0] * ac[:, 2]) / det
    v = (a[:, 0] * ab[:, 2] - a[:, 2] * ab[:, 0]) / det
    tol = 1e-8
    hit = (u >= -tol) & (v >= -tol) & ((u + v) <= 1.0 + tol)
    if not np.any(hit):
        return np.empty(0, dtype=np.float64)

    depths = a[hit, 1] + ab[hit, 1] * u[hit] + ac[hit, 1] * v[hit]
    return depths[(depths >= -0.17) & (depths <= 0.13)]


def knee_depth_correction(back: float, front: float) -> float:
    """Compute +Y forward shift (0..35 mm) when knee cross-section sits behind pivot."""
    if not (np.isfinite(back) and np.isfinite(front)):
        return 0.0
    thickness = float(front - back)
    if thickness < 0.035 or thickness > 0.22:
        return 0.0
    return float(np.clip(-0.015 - 0.5 * (back + front), 0.0, 0.035))


def knee_depth_shift(
    correction: float,
    z: np.ndarray | float,
    hip_z: float,
    knee_z: float,
    influence: np.ndarray | float,
) -> np.ndarray:
    """Smoothstep ramp from 0 at hip_z to `correction` at/below knee_z, weighted by leg influence."""
    if correction <= 0.0 or hip_z <= knee_z:
        return np.zeros_like(np.asarray(z, dtype=np.float64))
    t = np.clip((hip_z - np.asarray(z, dtype=np.float64)) / (hip_z - knee_z), 0.0, 1.0)
    return correction * (t * t * (3.0 - 2.0 * t)) * np.asarray(influence, dtype=np.float64)


def knee_calf_fraction(axial: np.ndarray | float, forward: np.ndarray | float) -> np.ndarray:
    """Asymmetric calf weight fraction: narrow & thigh-shifted at front patella, wider behind knee."""
    front = smoothstep(-0.065, 0.025, forward)
    half_width = 0.115 - 0.035 * front
    center = -0.020 * front
    return np.clip((np.asarray(axial, dtype=np.float64) - center + half_width) / (2.0 * half_width), 0.0, 1.0)


# Shoulder->arm weight hand-off ramp, measured along the outward X offset from the
# shoulder pivot (metres). Hand-off starts 13 cm medial to the pivot and completes
# 19 cm lateral to it.
_SHOULDER_ARM_BLEND_START = -0.13
_SHOULDER_ARM_BLEND_SPAN = 0.32


def shoulder_arm_fraction(outward_dx: np.ndarray | float) -> np.ndarray:
    """Target shoulder->arm blend fraction for a lateral offset from the shoulder pivot.

    Linear ramp: `0` at `_SHOULDER_ARM_BLEND_START` (medial/sternum side of the pivot),
    `1` once the offset reaches `_SHOULDER_ARM_BLEND_START + _SHOULDER_ARM_BLEND_SPAN`.
    """
    dx = np.asarray(outward_dx, dtype=np.float64)
    return np.clip((dx - _SHOULDER_ARM_BLEND_START) / _SHOULDER_ARM_BLEND_SPAN, 0.0, 1.0)


# ── Row/matrix weight helpers ─────────────────────────────────────────────────


def _sum_hash_col_mask(h_mat: np.ndarray, w_mat: np.ndarray, target_hash: int) -> np.ndarray:
    return np.sum(np.where(h_mat == target_hash, w_mat, 0.0), axis=1)


def _sum_hashes_col_mask(h_mat: np.ndarray, w_mat: np.ndarray, hashes: tuple[int, ...]) -> np.ndarray:
    m = np.zeros(h_mat.shape, dtype=bool)
    for th in hashes:
        m |= (h_mat == th)
    return np.sum(np.where(m, w_mat, 0.0), axis=1)


def _rescale_hashes_rows(
    h_mat: np.ndarray,
    w_mat: np.ndarray,
    row_idx: np.ndarray,
    hashes: tuple[int, ...],
    scales: np.ndarray,
) -> None:
    if len(row_idx) == 0:
        return
    sub_h = h_mat[row_idx]
    sub_w = w_mat[row_idx]
    m = np.zeros(sub_h.shape, dtype=bool)
    for th in hashes:
        m |= (sub_h == th)
    sub_w = np.where(m, sub_w * scales[:, None], sub_w)
    w_mat[row_idx] = sub_w


def _add_or_insert_hash_rows(
    h_mat: np.ndarray,
    w_mat: np.ndarray,
    row_idx: np.ndarray,
    target_hash: int,
    add_vals: np.ndarray,
    allow_replace_lowest_if_full: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Add `add_vals` for `target_hash` into `(h_mat, w_mat)` on `row_idx`.

    If a row already holds `target_hash` or has an empty (`w <= 1e-12` or `h < 0`) slot,
    writes into it in-place. Otherwise, if `allow_replace_lowest_if_full` is False,
    appends one extra column to `(h_mat, w_mat)` so no active bone is dropped before
    downstream top-4 reduction.
    """
    if len(row_idx) == 0:
        return h_mat, w_mat

    n_rows, k_cols = h_mat.shape
    sub_h = h_mat[row_idx]
    sub_w = w_mat[row_idx]

    has_target = sub_h == target_hash
    any_target = np.any(has_target, axis=1)
    if np.any(any_target):
        r_hit = row_idx[any_target]
        c_hit = np.argmax(has_target[any_target], axis=1)
        w_mat[r_hit, c_hit] += add_vals[any_target]

    need_new = np.flatnonzero(~any_target)
    if len(need_new) == 0:
        return h_mat, w_mat

    r_miss = row_idx[need_new]
    v_miss = add_vals[need_new]
    sub_h_m = h_mat[r_miss]
    sub_w_m = w_mat[r_miss]
    free_mask = (sub_h_m < 0) | (sub_w_m <= 1e-12)
    any_free = np.any(free_mask, axis=1)

    if np.any(any_free):
        r_f = r_miss[any_free]
        c_f = np.argmax(free_mask[any_free], axis=1)
        h_mat[r_f, c_f] = target_hash
        w_mat[r_f, c_f] = v_miss[any_free]

    still_full = np.flatnonzero(~any_free)
    if len(still_full) == 0:
        return h_mat, w_mat

    r_full = r_miss[still_full]
    v_full = v_miss[still_full]
    if allow_replace_lowest_if_full:
        # Only replace if new weight exceeds smallest active weight (and renormalize row later)
        min_c = np.argmin(w_mat[r_full], axis=1)
        min_w = w_mat[r_full, min_c]
        do_rep = v_full > min_w
        if np.any(do_rep):
            h_mat[r_full[do_rep], min_c[do_rep]] = target_hash
            w_mat[r_full[do_rep], min_c[do_rep]] = v_full[do_rep]
        return h_mat, w_mat

    # Expand columns by 1 so downstream top-4 reduction picks cleanly
    new_h = np.hstack([h_mat, np.full((n_rows, 1), -1, dtype=h_mat.dtype)])
    new_w = np.hstack([w_mat, np.zeros((n_rows, 1), dtype=w_mat.dtype)])
    new_h[r_full, k_cols] = target_hash
    new_w[r_full, k_cols] = v_full
    return new_h, new_w


def _set_hash_weight_rows(
    h_mat: np.ndarray,
    w_mat: np.ndarray,
    row_idx: np.ndarray,
    target_hash: int,
    new_vals: np.ndarray,
    allow_replace_lowest_if_full: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    if len(row_idx) == 0:
        return h_mat, w_mat
    sub_h = h_mat[row_idx]
    has_t = sub_h == target_hash
    any_t = np.any(has_t, axis=1)
    if np.any(any_t):
        r_hit = row_idx[any_t]
        c_hit = np.argmax(has_t[any_t], axis=1)
        w_mat[r_hit, c_hit] = new_vals[any_t]
        # Clear duplicates of same hash if any
        dup_mask = has_t[any_t].copy()
        dup_mask[np.arange(len(r_hit)), c_hit] = False
        if np.any(dup_mask):
            sub_w_hit = w_mat[r_hit]
            sub_h_hit = h_mat[r_hit]
            sub_w_hit[dup_mask] = 0.0
            sub_h_hit[dup_mask] = -1
            w_mat[r_hit] = sub_w_hit
            h_mat[r_hit] = sub_h_hit
        # Remove entries that dropped to 0
        zero_m = new_vals[any_t] <= 1e-12
        if np.any(zero_m):
            h_mat[r_hit[zero_m], c_hit[zero_m]] = -1
            w_mat[r_hit[zero_m], c_hit[zero_m]] = 0.0

    need_ins = (~any_t) & (new_vals > 1e-12)
    if np.any(need_ins):
        h_mat, w_mat = _add_or_insert_hash_rows(
            h_mat, w_mat, row_idx[need_ins], target_hash, new_vals[need_ins],
            allow_replace_lowest_if_full=allow_replace_lowest_if_full,
        )
    return h_mat, w_mat


# ── Public weight refinement algorithms ───────────────────────────────────────


def compute_shoulder_reweight(
    pts_w: np.ndarray,
    h_mat: np.ndarray,
    w_mat: np.ndarray,
    bone_positions: dict[str, np.ndarray],
    *,
    allow_inboard_arm_gain: bool = True,
    inboard_x_guard: float = 0.212,
    fallback_clavicle_to_chest: bool = False,
    available_hashes: set[int] | None = None,
    fixed_slots_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Port of `ShoulderWeights.cs`: smooth continuous handoff between `shoulder` and `clavicle`/trunk.

    When `allow_inboard_arm_gain=False` (used in Route B IAS alongside `_synchronize_girdle_and_strip_sockets`),
    medial chest/collarbone vertices (`|X| < inboard_x_guard` and `Z > 1.18 m`) are forbidden from
    moving `chest` weight back onto `shoulder`, preserving zero inboard seesaw poke-through while still
    relieving over-concentrated `shoulder` weights onto `clavicle`.
    """
    if len(pts_w) == 0:
        return h_mat, w_mat
    h_out = h_mat.copy()
    w_out = w_mat.copy()

    for side, outward in _SHOULDER_SIDES:
        sh_name = f"{side}_shoulder"
        cl_name = f"{side}_clavicle"
        st_name = f"{side}_shoulder_twist"
        el_name = f"{side}_elbow"
        if sh_name not in bone_positions or cl_name not in bone_positions:
            continue

        sh_h = _murmur32_hd2(sh_name)
        cl_h = _murmur32_hd2(cl_name)
        st_h = _murmur32_hd2(st_name)
        el_h = _murmur32_hd2(el_name)
        torso_hashes = (cl_h,) + _TRUNK_HASHES

        sh_head = np.asarray(bone_positions[sh_name], dtype=np.float64).reshape(3)
        rel = pts_w.astype(np.float64) - sh_head[None, :]
        dist = np.linalg.norm(rel, axis=1)
        local = 1.0 - smoothstep(0.09, 0.16, dist)

        cand = local > 1e-4
        if not np.any(cand):
            continue

        arm_w = _sum_hash_col_mask(h_out, w_out, sh_h) + _sum_hash_col_mask(h_out, w_out, st_h)
        torso_w = _sum_hashes_col_mask(h_out, w_out, torso_hashes)
        elbow_w = _sum_hash_col_mask(h_out, w_out, el_h)
        total = arm_w + torso_w
        total_sum = np.maximum(np.sum(np.where(h_out >= 0, w_out, 0.0), axis=1), 1e-9)

        known = total + elbow_w
        known_ratio = np.divide(known, total_sum, out=np.zeros_like(known), where=(total_sum > 1e-9))
        elbow_ratio = np.divide(elbow_w, known, out=np.zeros_like(elbow_w), where=(known > 1e-9))
        blend = (
            0.65
            * local
            * smoothstep(0.70, 0.97, known_ratio)
            * (1.0 - smoothstep(0.03, 0.22, elbow_ratio))
        )

        target_frac = shoulder_arm_fraction(rel[:, 0] * outward)
        move = (total * target_frac - arm_w) * blend

        if not allow_inboard_arm_gain:
            inboard = (np.abs(pts_w[:, 0]) < inboard_x_guard) & (pts_w[:, 2] > 1.18)
            move = np.where(inboard & (move > 0.0), 0.0, move)

        active = cand & (total > 1e-6) & (np.abs(move) > 1e-6)
        if not np.any(active):
            continue

        # Split into move > 0 (torso -> shoulder) and move < 0 (shoulder/twist -> clavicle)
        pos_m = active & (move > 0.0) & (torso_w > 1e-6)
        if np.any(pos_m):
            if available_hashes is None or sh_h in available_hashes:
                idx_p = np.flatnonzero(pos_m)
                if fixed_slots_mode:
                    can_p = np.any(h_out[idx_p] == sh_h, axis=1) | np.any((h_out[idx_p] < 0) | (w_out[idx_p] <= 1e-12), axis=1)
                    idx_p = idx_p[can_p]
                if len(idx_p) > 0:
                    mv = np.minimum(move[idx_p], torso_w[idx_p] * 0.999)
                    sc = np.clip(1.0 - mv / np.maximum(torso_w[idx_p], 1e-9), 0.0, 1.0)
                    _rescale_hashes_rows(h_out, w_out, idx_p, torso_hashes, sc)
                    h_out, w_out = _add_or_insert_hash_rows(h_out, w_out, idx_p, sh_h, mv)

        neg_m = active & (move < 0.0) & (arm_w > 1e-6)
        if np.any(neg_m):
            recv_h = cl_h
            if available_hashes is not None and recv_h not in available_hashes:
                if fallback_clavicle_to_chest and _H_CHEST in available_hashes:
                    recv_h = _H_CHEST
                else:
                    recv_h = -1
            if recv_h >= 0:
                idx_n = np.flatnonzero(neg_m)
                if fixed_slots_mode:
                    can_n = np.any(h_out[idx_n] == recv_h, axis=1) | np.any((h_out[idx_n] < 0) | (w_out[idx_n] <= 1e-12), axis=1)
                    idx_n = idx_n[can_n]
                if len(idx_n) > 0:
                    mv = np.minimum(-move[idx_n], arm_w[idx_n] * 0.999)
                    sc = np.clip(1.0 - mv / np.maximum(arm_w[idx_n], 1e-9), 0.0, 1.0)
                    _rescale_hashes_rows(h_out, w_out, idx_n, (sh_h, st_h), sc)
                    h_out, w_out = _add_or_insert_hash_rows(h_out, w_out, idx_n, recv_h, mv)

    return h_out, w_out


def compute_shoulder_twist_reweight(
    pts_w: np.ndarray,
    h_mat: np.ndarray,
    w_mat: np.ndarray,
    bone_positions: dict[str, np.ndarray],
    *,
    available_hashes: set[int] | None = None,
    fixed_slots_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Optional `JointWeights.cs` shoulder -> shoulder_twist transfer (disabled by default)."""
    if len(pts_w) == 0:
        return h_mat, w_mat
    h_out = h_mat.copy()
    w_out = w_mat.copy()

    for side, _ in _SHOULDER_SIDES:
        sh_name = f"{side}_shoulder"
        st_name = f"{side}_shoulder_twist"
        el_name = f"{side}_elbow"
        if sh_name not in bone_positions or st_name not in bone_positions or el_name not in bone_positions:
            continue
        sh_h = _murmur32_hd2(sh_name)
        st_h = _murmur32_hd2(st_name)
        if available_hashes is not None and st_h not in available_hashes:
            continue

        sh_head = np.asarray(bone_positions[sh_name], dtype=np.float64).reshape(3)
        el_head = np.asarray(bone_positions[el_name], dtype=np.float64).reshape(3)
        axis = el_head - sh_head
        ax_sq = float(np.dot(axis, axis))
        if ax_sq <= 1e-9:
            continue

        orig = _sum_hash_col_mask(h_out, w_out, sh_h)
        rel = pts_w.astype(np.float64) - sh_head[None, :]
        t = (rel @ axis) / ax_sq
        rad = np.linalg.norm(rel - t[:, None] * axis[None, :], axis=1)
        frac = 0.9 * smoothstep(-0.32, 0.24, t) * (1.0 - smoothstep(0.58, 1.0, t)) * (1.0 - smoothstep(0.09, 0.15, rad))
        moved = orig * frac
        act = (orig > 1e-6) & (moved > 1e-6)
        if not np.any(act):
            continue

        idx_a = np.flatnonzero(act)
        if fixed_slots_mode:
            can_a = np.any(h_out[idx_a] == st_h, axis=1) | np.any((h_out[idx_a] < 0) | (w_out[idx_a] <= 1e-12), axis=1)
            idx_a = idx_a[can_a]
        if len(idx_a) == 0:
            continue

        mv = moved[idx_a]
        sc = np.clip(1.0 - mv / np.maximum(orig[idx_a], 1e-9), 0.0, 1.0)
        _rescale_hashes_rows(h_out, w_out, idx_a, (sh_h,), sc)
        h_out, w_out = _add_or_insert_hash_rows(h_out, w_out, idx_a, st_h, mv)

    return h_out, w_out


def compute_knee_weight_blend(
    pts_w: np.ndarray,
    h_mat: np.ndarray,
    w_mat: np.ndarray,
    bone_positions: dict[str, np.ndarray],
    *,
    asymmetric_sides: set[str] | None = None,
    available_hashes: set[int] | None = None,
    fixed_slots_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Port of `JointWeights.cs` knee blending (`thigh <-> knee` smooth band).

    Sides in `asymmetric_sides` (knees shifted forward by `align_route_b_units_knee_depth`)
    receive the front-narrow / back-wide asymmetric `knee_calf_fraction` profile.
    """
    if len(pts_w) == 0:
        return h_mat, w_mat
    asym_set = asymmetric_sides or set()
    h_out = h_mat.copy()
    w_out = w_mat.copy()

    for side in ("l", "r"):
        th_name = f"{side}_thigh"
        kn_name = f"{side}_knee"
        ft_name = f"{side}_foot"
        if th_name not in bone_positions or kn_name not in bone_positions or ft_name not in bone_positions:
            continue

        th_h = _murmur32_hd2(th_name)
        kn_h = _murmur32_hd2(kn_name)
        if available_hashes is not None and (th_h not in available_hashes or kn_h not in available_hashes):
            continue

        hip = np.asarray(bone_positions[th_name], dtype=np.float64).reshape(3)
        kn_head = np.asarray(bone_positions[kn_name], dtype=np.float64).reshape(3)
        ankle = np.asarray(bone_positions[ft_name], dtype=np.float64).reshape(3)
        leg_vec = ankle - hip
        leg_len = float(np.linalg.norm(leg_vec))
        if leg_len <= 1e-6:
            continue
        axis = leg_vec / leg_len
        fwd_raw = np.array([0.0, 1.0, 0.0], dtype=np.float64) - axis * axis[1]
        fwd_len = float(np.linalg.norm(fwd_raw))
        forward = (fwd_raw / fwd_len) if fwd_len > 1e-9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

        thigh_w = _sum_hash_col_mask(h_out, w_out, th_h)
        calf_w = _sum_hash_col_mask(h_out, w_out, kn_h)
        total = thigh_w + calf_w
        if not np.any(total > 1e-6):
            continue

        rel = pts_w.astype(np.float64) - kn_head[None, :]
        axial = rel @ axis
        rad = np.linalg.norm(rel - axial[:, None] * axis[None, :], axis=1)

        sym_half = 0.11
        blend = (1.0 - smoothstep(sym_half, 0.16, np.abs(axial))) * (1.0 - smoothstep(0.13, 0.18, rad))
        is_asym = side in asym_set
        if is_asym:
            blend *= smoothstep(0.70, 0.95, total)

        act = (total > 1e-6) & (blend > 1e-4)
        if not np.any(act):
            continue

        idx_a = np.flatnonzero(act)
        if fixed_slots_mode:
            # Need at least one of thigh/knee already present AND space for the other if inserting
            has_th = np.any(h_out[idx_a] == th_h, axis=1)
            has_kn = np.any(h_out[idx_a] == kn_h, axis=1)
            has_free = np.any((h_out[idx_a] < 0) | (w_out[idx_a] <= 1e-12), axis=1)
            can_a = (has_th & has_kn) | has_free
            idx_a = idx_a[can_a]
        if len(idx_a) == 0:
            continue

        if is_asym:
            fwd_proj = rel[idx_a] @ forward
            target = knee_calf_fraction(axial[idx_a], fwd_proj)
        else:
            target = np.clip((axial[idx_a] + sym_half) / (2.0 * sym_half), 0.0, 1.0)

        tot_a = total[idx_a]
        calf_new = calf_w[idx_a] + ((tot_a * target) - calf_w[idx_a]) * blend[idx_a]
        calf_new = np.clip(calf_new, 0.0, tot_a)
        thigh_new = np.maximum(0.0, tot_a - calf_new)

        h_out, w_out = _set_hash_weight_rows(h_out, w_out, idx_a, th_h, thigh_new)
        h_out, w_out = _set_hash_weight_rows(h_out, w_out, idx_a, kn_h, calf_new)

    return h_out, w_out


# ── Stingray Unit binary codec helpers ────────────────────────────────────────


@dataclass
class _DecodedStream:
    st_i: int
    st_verts: int
    st_stride: int
    st_vo: int
    pos_off: int
    nrm_off: int
    bw_off: int
    bw_fmt: int
    bi_comps: list[tuple[int, int]]
    vbuf_all: np.ndarray
    ibuf_all: np.ndarray
    changed: bool = False


@dataclass
class _DecodedUnitSlice:
    mi: int
    st_i: int
    xf_i: int
    lod_i: int
    v_start: int
    v_end: int
    W_mesh: np.ndarray
    pts_w: np.ndarray
    nrm_w: np.ndarray
    tris_local: np.ndarray
    vert_grp: np.ndarray
    mapped_h: np.ndarray
    mapped_w: np.ndarray
    raw_bi: np.ndarray
    raw_bw: np.ndarray
    r_indices: list[int]
    remaps: list[list[int]]


@dataclass
class _DecodedUnit:
    toc: bytearray
    gpu: bytearray
    ver: int
    old_t_cnt: int
    old_hashes: list[int]
    old_links: list[tuple[int, int]]
    old_worlds: list[np.ndarray]
    streams: list[_DecodedStream | None]
    slices: list[_DecodedUnitSlice]
    bone_pos_by_name: dict[str, np.ndarray]


_QUERY_BONES = (
    "l_clavicle", "r_clavicle",
    "l_shoulder", "r_shoulder",
    "l_shoulder_twist", "r_shoulder_twist",
    "l_elbow", "r_elbow",
    "l_thigh", "r_thigh",
    "l_knee", "r_knee",
    "l_foot", "r_foot",
)
_QUERY_HASH_TO_NAME = {_murmur32_hd2(nm): nm for nm in _QUERY_BONES}


def _read_old_bone_infos(toc: bytes, bone_info_off: int, end_off: int) -> list[tuple[list[int], list[list[int]]]]:
    if bone_info_off == 0 or bone_info_off + 4 > len(toc):
        return []
    cnt = struct.unpack_from("<I", toc, bone_info_off)[0]
    rels = list(struct.unpack_from(f"<{cnt}I", toc, bone_info_off + 4))
    out: list[tuple[list[int], list[list[int]]]] = []
    for i in range(cnt):
        at = bone_info_off + rels[i]
        nb, _mat_o, ri_o, rm_o = struct.unpack_from("<4I", toc, at)
        r_idx = list(struct.unpack_from(f"<{nb}I", toc, at + ri_o))
        rm_c = struct.unpack_from("<I", toc, at + rm_o)[0]
        remaps: list[list[int]] = []
        for r_i in range(rm_c):
            val_o, cnt_r = struct.unpack_from("<II", toc, at + rm_o + 4 + r_i * 8)
            remaps.append(list(struct.unpack_from(f"<{cnt_r}I", toc, at + rm_o + val_o)))
        out.append((r_idx, remaps))
    return out


def _decode_oct_normals(u32_vals: np.ndarray) -> np.ndarray:
    x_raw = (u32_vals & 0xFFFF).astype(np.int32)
    y_raw = ((u32_vals >> 16) & 0xFFFF).astype(np.int32)
    x_raw = np.where(x_raw >= 32768, x_raw - 65536, x_raw)
    y_raw = np.where(y_raw >= 32768, y_raw - 65536, y_raw)
    nx = np.clip(x_raw / 32767.0, -1.0, 1.0)
    ny = np.clip(y_raw / 32767.0, -1.0, 1.0)
    nz = 1.0 - np.abs(nx) - np.abs(ny)
    neg = nz < 0.0
    if np.any(neg):
        ox = nx[neg].copy()
        oy = ny[neg].copy()
        nx[neg] = (1.0 - np.abs(oy)) * np.where(ox >= 0.0, 1.0, -1.0)
        ny[neg] = (1.0 - np.abs(ox)) * np.where(oy >= 0.0, 1.0, -1.0)
    nrm = np.stack([nx, ny, nz], axis=1)
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    return np.where(ln > 1e-9, nrm / np.maximum(ln, 1e-9), np.array([[0.0, 1.0, 0.0]]))


def _decode_unit(ent: PatchEntryPayload) -> _DecodedUnit | None:
    if ent.type_id != TYPE_UNIT or len(ent.gpu_data) <= 2000:
        return None
    toc = bytearray(ent.toc_data)
    gpu = bytearray(ent.gpu_data)
    ver = struct.unpack_from("<I", toc, 0x2C)[0]
    t_off = struct.unpack_from("<I", toc, 0x34)[0]
    bone_info_off = struct.unpack_from("<I", toc, 0x58)[0]
    stream_info_off = struct.unpack_from("<I", toc, 0x5C)[0]
    mesh_info_off = struct.unpack_from("<I", toc, 0x64)[0]
    if t_off == 0 or bone_info_off == 0 or stream_info_off == 0 or mesh_info_off == 0:
        return None

    old_t_cnt = struct.unpack_from("<I", toc, t_off)[0]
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
    if not old_bone_infos:
        return None

    bone_pos_by_name: dict[str, np.ndarray] = {}
    for i, h in enumerate(old_hashes):
        nm = _QUERY_HASH_TO_NAME.get(h)
        if nm is not None and nm not in bone_pos_by_name:
            bone_pos_by_name[nm] = old_worlds[i][3, :3].copy()

    scount = struct.unpack_from("<I", toc, stream_info_off)[0]
    decoded_streams: list[_DecodedStream | None] = []
    for s_idx in range(scount):
        s_rel = struct.unpack_from("<I", toc, stream_info_off + 4 + s_idx * 4)[0]
        s_at = stream_info_off + s_rel
        n_comp = struct.unpack_from("<Q", toc, s_at + 328)[0]
        st_verts, st_stride = struct.unpack_from("<II", toc, s_at + 352)
        st_idx_cnt, st_idx_t = struct.unpack_from("<II", toc, s_at + 392)
        st_vo, _st_vs, st_io, _st_is = struct.unpack_from("<IIII", toc, s_at + 416)
        if st_verts == 0:
            decoded_streams.append(None)
            continue

        pos_off = nrm_off = bw_off = -1
        pos_fmt = nrm_fmt = bw_fmt = -1
        bi_comps: list[tuple[int, int]] = []
        cur_b = 0
        ok_fmt = True
        for ci in range(n_comp):
            kind, fmt, cidx, _ = struct.unpack_from("<IIIQ", toc, s_at + 8 + 20 * ci)
            eff_fmt = (fmt + 4) if (ver in (1, 10800436, 10800437) and fmt > 16) else fmt
            if eff_fmt not in _FMT_SIZES:
                ok_fmt = False
                break
            bsz = _FMT_SIZES[eff_fmt]
            if kind == 0 and cidx == 0:
                pos_off, pos_fmt = cur_b, eff_fmt
            elif kind == 1 and cidx == 0:
                nrm_off, nrm_fmt = cur_b, eff_fmt
            elif kind == 7 and cidx == 0:
                bw_off, bw_fmt = cur_b, eff_fmt
            elif kind == 6:
                bi_comps.append((eff_fmt, cur_b))
            cur_b += bsz

        # Formats must be ones we can round-trip at a fixed byte width; anything else
        # (notably `fmt 29` bone weights) is skipped instead of being mis-decoded.
        if (not ok_fmt) or pos_off < 0 or bw_off < 0 or not bi_comps:
            decoded_streams.append(None)
            continue
        if pos_fmt not in UNIT_POS_FMT_SUPPORTED or bw_fmt not in UNIT_BW_FMT_SUPPORTED:
            decoded_streams.append(None)
            continue
        if nrm_off >= 0 and nrm_fmt not in UNIT_NRM_FMT_SUPPORTED:
            decoded_streams.append(None)
            continue
        if any(f not in UNIT_BI_FMT_SUPPORTED for f, _ in bi_comps):
            decoded_streams.append(None)
            continue

        vbuf_all = np.frombuffer(gpu, dtype=np.uint8, count=st_verts * st_stride, offset=st_vo).reshape(st_verts, st_stride).copy()
        idx_dt = np.uint32 if st_idx_t == 1 else np.uint16
        ibuf_all = np.frombuffer(gpu, dtype=idx_dt, count=st_idx_cnt, offset=st_io).astype(np.int32)
        decoded_streams.append(
            _DecodedStream(
                st_i=s_idx, st_verts=st_verts, st_stride=st_stride, st_vo=st_vo,
                pos_off=pos_off, nrm_off=nrm_off, bw_off=bw_off, bw_fmt=bw_fmt,
                bi_comps=bi_comps, vbuf_all=vbuf_all, ibuf_all=ibuf_all,
            )
        )

    if not any(ds is not None for ds in decoded_streams):
        return None

    # `fmt 28` bone indices spend one byte per slot, so a palette wider than 256 would wrap
    # silently on write-back (observed donor palettes already reach 248 and IAS appends the
    # `phys_*` bones). Refuse the Unit instead of corrupting its skinning.
    if any(f == 28 for ds in decoded_streams if ds is not None for f, _ in ds.bi_comps):
        max_pal = max((len(rm) for _ri, rms in old_bone_infos for rm in rms), default=0)
        if max_pal > UNIT_BONE_INDEX_PALETTE_MAX:
            return None

    m_cnt = struct.unpack_from("<I", toc, mesh_info_off)[0]
    slice_done: set[tuple[int, int, int]] = set()
    slices: list[_DecodedUnitSlice] = []

    for mi in range(m_cnt):
        m_rel = struct.unpack_from("<I", toc, mesh_info_off + 4 + mi * 4)[0]
        m_at = mesh_info_off + m_rel
        xf_i = struct.unpack_from("<I", toc, m_at + 48)[0]
        lod_i = struct.unpack_from("<i", toc, m_at + 56)[0]
        st_i = struct.unpack_from("<I", toc, m_at + 60)[0]
        nsec, sec_o = struct.unpack_from("<II", toc, m_at + 120)
        if lod_i < 0 or st_i >= len(decoded_streams) or decoded_streams[st_i] is None or nsec == 0:
            continue
        ds = decoded_streams[st_i]
        secs = [struct.unpack_from("<6I", toc, m_at + sec_o + 24 * si) for si in range(nsec)]
        v_start = min(s[1] for s in secs)
        v_end = max(s[1] + s[2] for s in secs)
        if v_end <= v_start or (st_i, v_start, v_end) in slice_done:
            continue
        slice_done.add((st_i, v_start, v_end))
        vc = v_end - v_start

        W_mesh = old_worlds[xf_i] if xf_i < len(old_worlds) else np.eye(4)
        vslice = ds.vbuf_all[v_start:v_end]
        loc_pos = vslice[:, ds.pos_off : ds.pos_off + 12].copy().view(np.float32).reshape(vc, 3).astype(np.float64)
        pts_w = loc_pos @ W_mesh[:3, :3] + W_mesh[3, :3]
        if ds.nrm_off >= 0:
            loc_nrm = _decode_oct_normals(vslice[:, ds.nrm_off : ds.nrm_off + 4].copy().view(np.uint32).reshape(vc))
            nrm_w = loc_nrm @ W_mesh[:3, :3]
        else:
            nrm_w = np.tile(np.array([[0.0, 1.0, 0.0]]), (vc, 1))

        # Decode BONE_WEIGHT at its real component width (fmt 35 = half4, fmt 3 = float4);
        # the format was validated against `UNIT_BW_FMT_SUPPORTED` in `_decode_unit`.
        bw_bytes = UNIT_BW_BYTES[ds.bw_fmt]
        if ds.bw_fmt == 35:
            raw_bw = vslice[:, ds.bw_off : ds.bw_off + bw_bytes].copy().view(np.float16).reshape(vc, 4).astype(np.float64)
        else:  # fmt 3: four float32 weights
            raw_bw = vslice[:, ds.bw_off : ds.bw_off + bw_bytes].copy().view(np.float32).reshape(vc, 4).astype(np.float64)
        bi0_fmt, bi0_off = ds.bi_comps[0]
        if bi0_fmt == 28:
            raw_bi = vslice[:, bi0_off : bi0_off + 4].copy().astype(np.int32)
        else:
            raw_bi = vslice[:, bi0_off : bi0_off + 16].copy().view(np.uint32).reshape(vc, 4).astype(np.int32)

        vert_grp = np.zeros(vc, dtype=np.int32)
        tri_chunks: list[np.ndarray] = []
        for _m_idx_s, sv_off, _sv_cnt, si_off, si_cnt, s_grp in secs:
            if si_cnt >= 3:
                s_tris = ds.ibuf_all[si_off : si_off + si_cnt] + int(sv_off - v_start)
                valid_v = s_tris[(s_tris >= 0) & (s_tris < vc)]
                vert_grp[valid_v] = int(s_grp)
                n_tri = len(s_tris) // 3
                if n_tri > 0:
                    t_arr = s_tris[: n_tri * 3].reshape(n_tri, 3)
                    ok_t = np.all((t_arr >= 0) & (t_arr < vc), axis=1)
                    if np.any(ok_t):
                        tri_chunks.append(t_arr[ok_t])
        tris_local = np.vstack(tri_chunks) if tri_chunks else np.empty((0, 3), dtype=np.int32)

        bi_rec_idx = min(max(lod_i, 0), len(old_bone_infos) - 1)
        r_indices, remaps = old_bone_infos[bi_rec_idx]
        hash_arr = np.array(old_hashes, dtype=np.int64)
        r_arr = np.array(r_indices, dtype=np.int32)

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
            if len(r_arr) > 0:
                ok_p = (pal_sub >= 0) & (pal_sub < len(r_arr))
                node_idx = np.where(ok_p, r_arr[np.clip(pal_sub, 0, len(r_arr) - 1)], -1)
                ok_n = (node_idx >= 0) & (node_idx < len(hash_arr))
                mapped_h[gmask] = np.where(ok_n, hash_arr[np.clip(node_idx, 0, len(hash_arr) - 1)], -1)

        slices.append(
            _DecodedUnitSlice(
                mi=mi, st_i=st_i, xf_i=xf_i, lod_i=lod_i, v_start=v_start, v_end=v_end,
                W_mesh=W_mesh, pts_w=pts_w, nrm_w=nrm_w, tris_local=tris_local,
                vert_grp=vert_grp, mapped_h=mapped_h, mapped_w=mapped_w,
                raw_bi=raw_bi, raw_bw=raw_bw, r_indices=r_indices, remaps=remaps,
            )
        )

    if not slices:
        return None
    return _DecodedUnit(
        toc=toc, gpu=gpu, ver=ver, old_t_cnt=old_t_cnt,
        old_hashes=old_hashes, old_links=old_links, old_worlds=old_worlds,
        streams=decoded_streams, slices=slices, bone_pos_by_name=bone_pos_by_name,
    )


def _node_leg_side_mask(du: _DecodedUnit, side: str) -> np.ndarray:
    """Walk TransformInfo parents to tag every node descending from `side` leg (`l_thigh..l_toe`)."""
    leg_set = set(_LEG_HASHES_BY_SIDE[side])
    # Also stop at hips/boss/root so pelvis/skirt chains are never treated as leg!
    stop_set = {
        _murmur32_hd2("hips"), _murmur32_hd2("boss"), _murmur32_hd2("root"),
        _murmur32_hd2("spine1"), _murmur32_hd2("spine2"), _murmur32_hd2("chest"),
    }
    mask = np.zeros(du.old_t_cnt, dtype=bool)
    for tn in range(du.old_t_cnt):
        cur = tn
        seen: set[int] = set()
        while 0 <= cur < du.old_t_cnt and cur not in seen:
            seen.add(cur)
            nh = du.old_hashes[cur]
            if nh in leg_set:
                mask[tn] = True
                break
            if nh in stop_set:
                break
            par = du.old_links[cur][1]
            if par == cur or par >= du.old_t_cnt:
                break
            cur = par
    return mask


# ── Route B Native & Pre-IAS Entry Points ─────────────────────────────────────


def align_route_b_units_knee_depth(
    unit_entries_by_hex: dict[str, PatchEntryPayload],
    *,
    base_skin_hexes: set[str] | None = None,
    helmet_hexes: set[str] | None = None,
) -> tuple[dict[str, PatchEntryPayload], set[str], list[str]]:
    """Measure knee sagittal sections across visual Units and shift legs/boots +Y if recessed.

    Must run BEFORE IAS diffeomorphism and BEFORE writing Native `patch_0` so both
    Native and IAS tracks share identical aligned leg+boot geometry (zero clipping!).
    Returns `(updated_units, adjusted_sides, logs)`.
    """
    logs: list[str] = []
    skin_low = {h.lower().removeprefix("0x") for h in (base_skin_hexes or set())}
    helm_low = {h.lower().removeprefix("0x") for h in (helmet_hexes or set())}

    decoded: dict[str, _DecodedUnit] = {}
    ref_bones: dict[str, np.ndarray] = {}
    for uhex, ent in unit_entries_by_hex.items():
        uk = uhex.lower().removeprefix("0x")
        if uk in helm_low:
            continue
        du = _decode_unit(ent)
        if du is None:
            continue
        decoded[uhex] = du
        # Prefer base-skin Units for canonical hip/knee reference positions
        if uk in skin_low or not ref_bones:
            for k, v in du.bone_pos_by_name.items():
                if k not in ref_bones or uk in skin_low:
                    ref_bones[k] = v

    if not decoded:
        return dict(unit_entries_by_hex), set(), logs

    corrections: dict[str, float] = {}
    for side in ("l", "r"):
        th_name = f"{side}_thigh"
        kn_name = f"{side}_knee"
        if th_name not in ref_bones or kn_name not in ref_bones:
            continue
        hip_z = float(ref_bones[th_name][2])
        kn_center = ref_bones[kn_name]
        if hip_z <= float(kn_center[2]):
            continue
        th_h = _murmur32_hd2(th_name)
        kn_h = _murmur32_hd2(kn_name)

        def _measure_pool(only_skin: bool) -> tuple[float, float, int]:
            b_min = float("inf")
            f_max = float("-inf")
            n_hits = 0
            sgn = -1.0 if side == "l" else +1.0
            # Find true lateral center X of the leg cross-section at knee height so female/wider-stance
            # donor legs whose mesh X differs slightly from vanilla male knee bone X are still bisected cleanly.
            x_samples: list[np.ndarray] = []
            for uhex, du in decoded.items():
                uk = uhex.lower().removeprefix("0x")
                if only_skin and skin_low and uk not in skin_low:
                    continue
                for sl in du.slices:
                    if sl.lod_i != 0:
                        continue
                    sec_inf = _sum_hashes_col_mask(sl.mapped_h, sl.mapped_w, (th_h, kn_h))
                    m_band = (
                        (sec_inf >= 0.85)
                        & ((sl.pts_w[:, 0] * sgn) > 0.02)
                        & (np.abs(sl.pts_w[:, 2] - float(kn_center[2])) < 0.02)
                    )
                    if np.any(m_band):
                        x_samples.append(sl.pts_w[m_band, 0])
            ray_center = kn_center.copy()
            if x_samples:
                ray_center[0] = float(np.median(np.concatenate(x_samples)))

            for uhex, du in decoded.items():
                uk = uhex.lower().removeprefix("0x")
                if only_skin and skin_low and uk not in skin_low:
                    continue
                for sl in du.slices:
                    if sl.lod_i != 0 or len(sl.tris_local) == 0:
                        continue
                    sec_inf = _sum_hashes_col_mask(sl.mapped_h, sl.mapped_w, (th_h, kn_h))
                    v_ok = sec_inf >= 0.85
                    tri_ok = v_ok[sl.tris_local[:, 0]] & v_ok[sl.tris_local[:, 1]] & v_ok[sl.tris_local[:, 2]]
                    if not np.any(tri_ok):
                        continue
                    depths = knee_section_depths_batch(sl.pts_w - ray_center[None, :], sl.tris_local, tri_ok)
                    if len(depths) > 0:
                        b_min = min(b_min, float(depths.min()))
                        f_max = max(f_max, float(depths.max()))
                        n_hits += len(depths)
            return b_min, f_max, n_hits

        back, front, n_hits = _measure_pool(only_skin=True)
        if n_hits == 0:
            back, front, n_hits = _measure_pool(only_skin=False)

        corr = knee_depth_correction(back, front) if n_hits > 0 else 0.0
        if corr > 1e-5:
            corrections[side] = corr
            logs.append(
                f"KneeDepth[{side}]: back={back:+.4f} m, front={front:+.4f} m "
                f"-> forward +Y alignment +{corr * 1000.0:.1f} mm."
            )

    if not corrections:
        return dict(unit_entries_by_hex), set(), logs

    out_units = dict(unit_entries_by_hex)
    adjusted_sides = set(corrections.keys())

    for uhex, du in decoded.items():
        node_l = _node_leg_side_mask(du, "l") if "l" in corrections else None
        node_r = _node_leg_side_mask(du, "r") if "r" in corrections else None
        unit_changed = False
        max_unit_shift = 0.0

        for sl in du.slices:
            vc = sl.v_end - sl.v_start
            shift_y = np.zeros(vc, dtype=np.float64)
            # Determine vertex leg influence using mapped hashes plus direct node ancestry
            for side, n_mask in (("l", node_l), ("r", node_r)):
                if side not in corrections or n_mask is None:
                    continue
                corr = corrections[side]
                hip_z = float(ref_bones[f"{side}_thigh"][2])
                kn_z = float(ref_bones[f"{side}_knee"][2])
                # Compute exact per-vertex leg influence (walking bone ancestry via r_indices/remaps)
                leg_inf = np.zeros(vc, dtype=np.float64)
                for grp_i in np.unique(sl.vert_grp):
                    gmask = sl.vert_grp == grp_i
                    rm_tbl = sl.remaps[int(grp_i)] if (sl.remaps and 0 <= int(grp_i) < len(sl.remaps)) else None
                    b_sub = sl.raw_bi[gmask]
                    w_sub = sl.mapped_w[gmask]
                    if rm_tbl is not None and len(rm_tbl) > 0:
                        rm_arr = np.array(rm_tbl, dtype=np.int32)
                        ok_b = (w_sub > 0.0) & (b_sub >= 0) & (b_sub < len(rm_arr))
                        pal_sub = np.where(ok_b, rm_arr[np.clip(b_sub, 0, len(rm_arr) - 1)], -1)
                    else:
                        pal_sub = np.where(w_sub > 0.0, b_sub, -1)
                    r_arr = np.array(sl.r_indices, dtype=np.int32)
                    ok_p = (pal_sub >= 0) & (pal_sub < len(r_arr))
                    node_idx = np.where(ok_p, r_arr[np.clip(pal_sub, 0, len(r_arr) - 1)], -1)
                    ok_n = (node_idx >= 0) & (node_idx < len(n_mask))
                    is_leg = np.where(ok_n, n_mask[np.clip(node_idx, 0, len(n_mask) - 1)], False)
                    leg_inf[gmask] = np.sum(np.where(is_leg, w_sub, 0.0), axis=1)

                leg_inf = np.clip(leg_inf, 0.0, 1.0)
                s_side = knee_depth_shift(corr, sl.pts_w[:, 2], hip_z, kn_z, leg_inf)
                shift_y += s_side

            if not np.any(shift_y > 1e-6):
                continue

            unit_changed = True
            max_unit_shift = max(max_unit_shift, float(shift_y.max()))
            pts_new = sl.pts_w.copy()
            pts_new[:, 1] += shift_y

            # Inverse transform world -> mesh local space
            R = sl.W_mesh[:3, :3]
            t = sl.W_mesh[3, :3]
            if abs(float(np.linalg.det(R))) > 1e-9:
                loc_new = (pts_new - t[None, :]) @ np.linalg.inv(R)
            else:
                loc_new = pts_new - t[None, :]

            ds = du.streams[sl.st_i]
            assert ds is not None
            ds.vbuf_all[sl.v_start : sl.v_end, ds.pos_off : ds.pos_off + 12] = (
                loc_new.astype(np.float32).view(np.uint8).reshape(vc, 12)
            )
            ds.changed = True

        if unit_changed:
            for ds in du.streams:
                if ds is not None and ds.changed:
                    du.gpu[ds.st_vo : ds.st_vo + ds.st_verts * ds.st_stride] = ds.vbuf_all.tobytes()
            # Expand MeshInfo culling bounds slightly along +Y so shifted boots never clip.
            # MeshInfo layout: +0..7 unk/pad, +8..35 CullingBounds (<7f: minx,miny,minz,maxx,maxy,maxz,rad),
            # +36 (u[9]) is MeshInfo.Flags (0x109 = visible/skinned/shadow) — NEVER overwrite +36!
            mesh_info_off = struct.unpack_from("<I", du.toc, 0x64)[0]
            m_cnt = struct.unpack_from("<I", du.toc, mesh_info_off)[0]
            for mi in range(m_cnt):
                m_rel = struct.unpack_from("<I", du.toc, mesh_info_off + 4 + mi * 4)[0]
                m_at = mesh_info_off + m_rel
                if m_at + 36 <= len(du.toc):
                    cb = list(struct.unpack_from("<7f", du.toc, m_at + 8))
                    cb[4] += max_unit_shift
                    cb[6] += max_unit_shift
                    struct.pack_into("<7f", du.toc, m_at + 8, *cb)

            orig = unit_entries_by_hex[uhex]
            out_units[uhex] = PatchEntryPayload(
                file_id=orig.file_id,
                type_id=orig.type_id,
                toc_data=bytes(du.toc),
                gpu_data=bytes(du.gpu),
                unk1=orig.unk1,
                unk2=orig.unk2,
                unk3=orig.unk3,
                unk4=orig.unk4,
            )

    return out_units, adjusted_sides, logs


def apply_native_joint_weights(
    unit_entries_by_hex: dict[str, PatchEntryPayload],
    *,
    adjusted_knee_sides: set[str] | None = None,
    helmet_hexes: set[str] | None = None,
    skip_shoulder_hexes: set[str] | None = None,
    shoulder_fix: bool = True,
    knee_blend: bool = True,
    shoulder_twist: bool = False,
) -> tuple[dict[str, PatchEntryPayload], list[str]]:
    """Apply PR #35 `ShoulderWeights` and `JointWeights` directly on Native Route B Units.

    Operates strictly within each Unit group's existing `BoneInfo` palette so Native TOC
    tables stay untouched while relieving 60-82% shoulder weight bloat and rigid knee transitions.
    """
    logs: list[str] = []
    if not (shoulder_fix or knee_blend or shoulder_twist):
        return dict(unit_entries_by_hex), logs

    helm_low = {h.lower().removeprefix("0x") for h in (helmet_hexes or set())}
    skip_sh_low = {h.lower().removeprefix("0x") for h in (skip_shoulder_hexes or set())}
    out_units = dict(unit_entries_by_hex)
    asym_sides = adjusted_knee_sides or set()
    modified_count = 0

    for uhex, ent in unit_entries_by_hex.items():
        uhex_clean = uhex.lower().removeprefix("0x")
        if uhex_clean in helm_low:
            continue
        do_shoulder_unit = shoulder_fix and (uhex_clean not in skip_sh_low)
        do_twist_unit = shoulder_twist and (uhex_clean not in skip_sh_low)
        du = _decode_unit(ent)
        if du is None or not du.bone_pos_by_name:
            continue

        unit_changed = False
        for sl in du.slices:
            slice_changed = False
            vc = sl.v_end - sl.v_start
            h_cur = sl.mapped_h.copy()
            w_cur = sl.mapped_w.copy()

            # Process per group_index so available_hashes respects that group's exact BoneInfo remap!
            for grp_i in np.unique(sl.vert_grp):
                gm = sl.vert_grp == grp_i
                g_rows = np.flatnonzero(gm)
                if len(g_rows) == 0:
                    continue

                rm_tbl = sl.remaps[int(grp_i)] if (sl.remaps and 0 <= int(grp_i) < len(sl.remaps)) else None
                if rm_tbl is not None and len(rm_tbl) > 0:
                    pal_indices = rm_tbl
                else:
                    pal_indices = list(range(len(sl.r_indices)))

                # Map canonical bone_hash -> local slot index inside this group's palette
                hash_to_local_slot: dict[int, int] = {}
                for lslot, p_idx in enumerate(pal_indices):
                    if 0 <= p_idx < len(sl.r_indices):
                        n_idx = sl.r_indices[p_idx]
                        if 0 <= n_idx < len(du.old_hashes):
                            bh = du.old_hashes[n_idx]
                            if bh not in hash_to_local_slot:
                                hash_to_local_slot[bh] = lslot
                avail = set(hash_to_local_slot.keys())

                pts_g = sl.pts_w[g_rows]
                hg = h_cur[g_rows]
                wg = w_cur[g_rows]

                if do_twist_unit:
                    hg, wg = compute_shoulder_twist_reweight(
                        pts_g, hg, wg, du.bone_pos_by_name,
                        available_hashes=avail, fixed_slots_mode=True,
                    )
                if knee_blend:
                    hg, wg = compute_knee_weight_blend(
                        pts_g, hg, wg, du.bone_pos_by_name,
                        asymmetric_sides=asym_sides, available_hashes=avail, fixed_slots_mode=True,
                    )
                if do_shoulder_unit:
                    hg, wg = compute_shoulder_reweight(
                        pts_g, hg, wg, du.bone_pos_by_name,
                        allow_inboard_arm_gain=True,
                        fallback_clavicle_to_chest=True,
                        available_hashes=avail,
                        fixed_slots_mode=True,
                    )

                k_cols = wg.shape[1]
                if k_cols == 4:
                    changed_mask = np.any(np.abs(wg - w_cur[g_rows]) > 1e-6, axis=1) | np.any(hg != h_cur[g_rows], axis=1)
                else:
                    changed_mask = (
                        np.any(np.abs(wg[:, :4] - w_cur[g_rows]) > 1e-6, axis=1)
                        | np.any(hg[:, :4] != h_cur[g_rows], axis=1)
                        | np.any(wg[:, 4:] > 1e-6, axis=1)
                    )
                if not np.any(changed_mask):
                    continue

                # Vectorized top-4 renormalization & local palette slot remap (preserving non-canonical helper bones!)
                chg_rows = g_rows[changed_mask]
                h_sub = hg[changed_mask]
                w_sub = wg[changed_mask].astype(np.float64, copy=True)
                m_chg = len(chg_rows)

                ls_mat = np.full((m_chg, k_cols), -1, dtype=np.int32)
                for hk, ls in hash_to_local_slot.items():
                    ls_mat[h_sub == hk] = ls
                orig_bi_sub = sl.raw_bi[chg_rows]
                orig_h_sub = sl.mapped_h[chg_rows]
                for k in range(min(4, k_cols)):
                    fb_m = (ls_mat[:, k] < 0) & (h_sub[:, k] >= 0) & (h_sub[:, k] == orig_h_sub[:, k])
                    if np.any(fb_m):
                        ls_mat[fb_m, k] = orig_bi_sub[fb_m, k]

                w_sub = np.where((ls_mat >= 0) & (w_sub > 1e-6), w_sub, 0.0)
                for c1 in range(k_cols):
                    for c2 in range(c1 + 1, k_cols):
                        dup = (ls_mat[:, c1] >= 0) & (ls_mat[:, c1] == ls_mat[:, c2])
                        if np.any(dup):
                            w_sub[dup, c1] += w_sub[dup, c2]
                            w_sub[dup, c2] = 0.0
                            ls_mat[dup, c2] = -1

                order = np.argsort(-w_sub, axis=1, kind="stable")[:, :4]
                rows_m = np.arange(m_chg)[:, None]
                top_ls = ls_mat[rows_m, order]
                top_w = w_sub[rows_m, order]
                if top_ls.shape[1] < 4:
                    pad_c = 4 - top_ls.shape[1]
                    top_ls = np.hstack([top_ls, np.full((m_chg, pad_c), -1, dtype=np.int32)])
                    top_w = np.hstack([top_w, np.zeros((m_chg, pad_c), dtype=np.float64)])
                tot = top_w.sum(axis=1, keepdims=True)
                valid_r = tot[:, 0] > 1e-9
                if np.any(valid_r):
                    upd_rows = chg_rows[valid_r]
                    new_bi = np.where((top_ls[valid_r] >= 0) & (top_w[valid_r] > 1e-6), top_ls[valid_r], 0).astype(np.int32)
                    new_bw = np.where(top_w[valid_r] > 1e-6, top_w[valid_r] / tot[valid_r], 0.0)
                    sl.raw_bi[upd_rows] = new_bi
                    sl.raw_bw[upd_rows] = new_bw
                    slice_changed = True
                    unit_changed = True

            if slice_changed:
                ds = du.streams[sl.st_i]
                assert ds is not None
                bw_bytes = UNIT_BW_BYTES[ds.bw_fmt]
                bw_pack = sl.raw_bw.astype(np.float16) if ds.bw_fmt == 35 else sl.raw_bw.astype(np.float32)
                ds.vbuf_all[sl.v_start : sl.v_end, ds.bw_off : ds.bw_off + bw_bytes] = (
                    np.ascontiguousarray(bw_pack).view(np.uint8).reshape(vc, bw_bytes)
                )
                for bic_fmt, bic_off in ds.bi_comps:
                    if bic_fmt == 28:
                        # Palette width is validated <= 256 in `_decode_unit`, so this clip can
                        # never silently merge two distinct bones.
                        ds.vbuf_all[sl.v_start : sl.v_end, bic_off : bic_off + 4] = np.clip(
                            sl.raw_bi, 0, 255
                        ).astype(np.uint8)
                    elif bic_fmt == 24:
                        ds.vbuf_all[sl.v_start : sl.v_end, bic_off : bic_off + 16] = (
                            np.clip(sl.raw_bi, 0, None).astype(np.uint32).view(np.uint8).reshape(vc, 16)
                        )
                ds.changed = True

        if unit_changed:
            modified_count += 1
            for ds in du.streams:
                if ds is not None and ds.changed:
                    du.gpu[ds.st_vo : ds.st_vo + ds.st_verts * ds.st_stride] = ds.vbuf_all.tobytes()
            out_units[uhex] = PatchEntryPayload(
                file_id=ent.file_id,
                type_id=ent.type_id,
                toc_data=bytes(du.toc),
                gpu_data=bytes(du.gpu),
                unk1=ent.unk1,
                unk2=ent.unk2,
                unk3=ent.unk3,
                unk4=ent.unk4,
            )

    if modified_count > 0:
        logs.append(
            f"Applied Native PR#35 joint reweights (shoulder_fix={shoulder_fix}, "
            f"knee_blend={knee_blend}, asym={sorted(asym_sides)}) across {modified_count} Unit(s)."
        )
    return out_units, logs
