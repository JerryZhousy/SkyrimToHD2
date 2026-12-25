"""Route C: VRChat humanoid skeleton -> HD2 63-bone reference skeleton mapping & LBS warp.

The VRChat FBX carries a Unity humanoid skeleton (plus PhysBone helper chains) in T-pose at
roughly 1.18 m; HD2 characters use the standard 63-bone avatar skeleton (``data/ias_source_63.json``)
in an A-pose at ~1.9 m.  This module:

1. Decodes the bundled HD2 63-bone reference rest table (no HD2 mod required).
2. Fits a global similarity transform (Umeyama) from VRC torso/leg joints to HD2 joints.
3. Builds one rigid transform per VRC humanoid bone (FK: rotate each bone's axis onto the HD2
   bone axis, translate its head onto the HD2 head), with aliases for fingers / twist / breast /
   butt helper bones.
4. Warps arbitrary skinned vertices with linear blend skinning and reports coverage.

All coordinates are HD2 world space: metres, +Z up, +Y forward, +X right (so ``l_*`` bones sit
at negative X).  Use :func:`hd2_world_to_source` for the inches / -Y-forward Source space used by
``source_writer.compile_source_model``.
"""

from __future__ import annotations

import base64
import json
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np

_DATA_PATH = Path(__file__).resolve().parent / "data" / "ias_source_63.json"
METERS_TO_INCHES = 1.0 / 0.0254


@dataclass(frozen=True)
class Hd2ReferenceBone:
    """One entry of the HD2 63-bone avatar rest table."""

    name: str
    name_hash: int
    parent: int
    flags: int
    matrix: np.ndarray  # (4, 4) world rest matrix, row-major [R|t]

    @property
    def head(self) -> np.ndarray:
        return self.matrix[:3, 3].astype(np.float64, copy=True)


@dataclass(frozen=True)
class BoneWarp:
    """Rigid transform of one VRC bone into HD2 world space, plus its HD2 palette bone name."""

    vrc_bone: str
    hd2_bone: str
    rotation: np.ndarray  # (3, 3) applied in globally aligned VRC space
    src_head: np.ndarray  # (3,) aligned VRC head
    dst_head: np.ndarray  # (3,) HD2 head

    def apply(self, pts_aligned: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_aligned, dtype=np.float64)
        return (pts - self.src_head) @ self.rotation.T + self.dst_head


# ---------------------------------------------------------------------------
# HD2 63-bone reference skeleton
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _load_reference_table_cached(path_str: str) -> dict[str, Hd2ReferenceBone]:
    raw = json.loads(Path(path_str).read_text(encoding="utf-8"))
    names = [str(n) for n in raw["names"]]
    hashes = [int(h) for h in raw["hashes"]]
    block = base64.b64decode(str(raw["source_block_b64"]))
    if len(names) != 63 or len(hashes) != 63 or len(block) != 63 * 120:
        raise ValueError(f"Malformed HD2 63-bone reference table: {path_str}")
    out: dict[str, Hd2ReferenceBone] = {}
    for i, (nm, nh) in enumerate(zip(names, hashes)):
        entry = block[i * 120 : (i + 1) * 120]
        parent, flags = struct.unpack_from("<iI", entry, 64)
        vals = struct.unpack_from("<12f", entry, 72)
        mat = np.eye(4, dtype=np.float64)
        # 3 rows of 4 floats: [R|t] row-major -> t sits at columns 3, 7, 11.
        mat[0, :3] = vals[0:3]
        mat[1, :3] = vals[4:7]
        mat[2, :3] = vals[8:11]
        mat[:3, 3] = (vals[3], vals[7], vals[11])
        out[nm] = Hd2ReferenceBone(name=nm, name_hash=nh, parent=parent, flags=flags, matrix=mat)
    return out


def load_hd2_reference_skeleton(path: str | Path | None = None) -> dict[str, Hd2ReferenceBone]:
    """Return the standard HD2 63-bone rest skeleton keyed by bone name."""
    return _load_reference_table_cached(str(Path(path) if path is not None else _DATA_PATH))


def load_hd2_reference_positions(path: str | Path | None = None) -> dict[str, np.ndarray]:
    """Return ``bone name -> world head position (metres)`` for the HD2 reference skeleton."""
    return {k: v.head for k, v in load_hd2_reference_skeleton(path).items()}


# ---------------------------------------------------------------------------
# VRC bone -> HD2 bone mapping
# ---------------------------------------------------------------------------

# (vrc_bone, hd2_bone, vrc_child_for_axis, hd2_child_for_axis)
# ``None`` child means "inherit rotation from the parent chain entry".
def _leaf_inherit_source(vrc_bone: str) -> str | None:
    """Parent-chain entry whose rotation a leaf bone (no child joint) inherits."""
    if vrc_bone == "Head":
        return "Neck"
    if " Distal_" in vrc_bone:
        return vrc_bone.replace(" Distal_", " Intermediate_")
    return None


def _humanoid_chain_defs() -> list[tuple[str, str, str | None, str | None]]:
    defs: list[tuple[str, str, str | None, str | None]] = [
        ("Hips", "hips", "Spine", "spine2"),
        ("Spine", "spine2", "Chest", "chest"),
        ("Chest", "chest", "Neck", "neck"),
        ("Neck", "neck", "Head", "head"),
        ("Head", "head", None, None),
    ]
    fingers = [
        ("Thumb", "thumb"),
        ("Index", "index"),
        ("Middle", "middle"),
        ("Ring", "ring"),
        ("Little", "pinky"),
    ]
    for sv, sh in (("L", "l"), ("R", "r")):
        defs += [
            (f"Shoulder_{sv}", f"{sh}_clavicle", f"Upper_arm_{sv}", f"{sh}_shoulder"),
            (f"Upper_arm_{sv}", f"{sh}_shoulder", f"Lower_arm_{sv}", f"{sh}_elbow"),
            (f"Lower_arm_{sv}", f"{sh}_elbow", f"Hand_{sv}", f"{sh}_hand"),
            (f"Hand_{sv}", f"{sh}_hand", f"Middle Proximal_{sv}", f"{sh}_middle_finger1"),
        ]
        for vrc_f, hd2_f in fingers:
            defs += [
                (f"{vrc_f} Proximal_{sv}", f"{sh}_{hd2_f}_finger1", f"{vrc_f} Intermediate_{sv}", f"{sh}_{hd2_f}_finger2"),
                (f"{vrc_f} Intermediate_{sv}", f"{sh}_{hd2_f}_finger2", f"{vrc_f} Distal_{sv}", f"{sh}_{hd2_f}_finger3"),
                (f"{vrc_f} Distal_{sv}", f"{sh}_{hd2_f}_finger3", None, None),
            ]
        defs += [
            (f"Upper_leg_{sv}", f"{sh}_thigh", f"lower_leg_{sv}", f"{sh}_knee"),
            (f"lower_leg_{sv}", f"{sh}_knee", f"Foot_{sv}", f"{sh}_foot"),
            (f"Foot_{sv}", f"{sh}_foot", f"Toe_{sv}", f"{sh}_ball"),
            (f"Toe_{sv}", f"{sh}_ball", None, None),
        ]
    return defs


VRC_HUMANOID_CHAINS: list[tuple[str, str, str | None, str | None]] = _humanoid_chain_defs()

# VRC helper bones that do not have their own direction pair:
#   vrc_bone -> (geometry source vrc_bone, hd2 palette bone)
VRC_BONE_ALIASES: dict[str, tuple[str, str]] = {}
for _sv, _sh in (("L", "l"), ("R", "r")):
    VRC_BONE_ALIASES.update({
        f"Upper_arm_Twist_{_sv}": (f"Lower_arm_{_sv}", f"{_sh}_shoulder_twist"),
        f"Lower_arm_Twist_{_sv}": (f"Hand_{_sv}", f"{_sh}_hand_twist"),
        f"Breast_{_sv}": ("Chest", "chest"),
        f"Breast_{_sv}.001": ("Chest", "chest"),
        f"Butt_{_sv}": ("Hips", "hips"),
    })
VRC_BONE_ALIASES.update({"LeftEye": ("Head", "head"), "RightEye": ("Head", "head")})

# VRC bone name -> HD2 palette bone name (for writing skin weights).
VRC_WEIGHT_BONE_MAP: dict[str, str] = {v: h for v, h, _, _ in VRC_HUMANOID_CHAINS}
VRC_WEIGHT_BONE_MAP.update({v: h for v, (_, h) in VRC_BONE_ALIASES.items()})


def _build_bone_name_aliases() -> dict[str, str]:
    """Alternative VRChat rig bone naming -> canonical humanoid bone names.

    Some avatars use descriptive names such as ``Left arm``,
    ``Left elbow``, ``Left leg`` and ``Thumb_Proximal_L`` instead of ``Upper_arm_L`` etc.
    """
    out: dict[str, str] = {
        "Left shoulder": "Shoulder_L",
        "Left arm": "Upper_arm_L",
        "Left elbow": "Lower_arm_L",
        "Left wrist": "Hand_L",
        "Right shoulder": "Shoulder_R",
        "Right arm": "Upper_arm_R",
        "Right elbow": "Lower_arm_R",
        "Right wrist": "Hand_R",
        "Left leg": "Upper_leg_L",
        "Left knee": "lower_leg_L",
        "Left ankle": "Foot_L",
        "Left Toe": "Toe_L",
        "Right leg": "Upper_leg_R",
        "Right knee": "lower_leg_R",
        "Right ankle": "Foot_R",
        "Right Toe": "Toe_R",
        "Twist elbow_L": "Upper_arm_Twist_L",
        "Twist wrist_L": "Lower_arm_Twist_L",
        "Twist elbow_R": "Upper_arm_Twist_R",
        "Twist wrist_R": "Lower_arm_Twist_R",
        "breast_L": "Breast_L",
        "breast_R": "Breast_R",
        "Eye_L": "LeftEye",
        "Eye_R": "RightEye",
    }
    for sv in ("L", "R"):
        for finger in ("Thumb", "Index", "Middle", "Ring", "Little"):
            for joint in ("Proximal", "Intermediate", "Distal"):
                out[f"{finger}_{joint}_{sv}"] = f"{finger} {joint}_{sv}"
    return out


VRC_BONE_NAME_ALIASES: dict[str, str] = _build_bone_name_aliases()


def canonical_vrc_bone_name(name: str) -> str:
    """Map an alternative VRChat bone name onto the canonical humanoid name (identity otherwise)."""
    return VRC_BONE_NAME_ALIASES.get(str(name), str(name))


def canonical_bone_dict(bones: Mapping[str, Any]) -> dict[str, Any]:
    """Copy ``bones`` and add canonical alias keys for non-standard bone names."""
    out: dict[str, Any] = dict(bones)
    for k, v in bones.items():
        ck = canonical_vrc_bone_name(k)
        if ck != k and ck not in out:
            out[ck] = v
    return out

# Torso + leg joints used for the global similarity fit (arms excluded: VRC T-pose vs HD2 A-pose).
DEFAULT_SIMILARITY_PAIRS: list[tuple[str, str]] = [
    ("Hips", "hips"),
    ("Spine", "spine2"),
    ("Chest", "chest"),
    ("Neck", "neck"),
    ("Head", "head"),
    ("Upper_leg_L", "l_thigh"),
    ("Upper_leg_R", "r_thigh"),
    ("lower_leg_L", "l_knee"),
    ("lower_leg_R", "r_knee"),
    ("Foot_L", "l_foot"),
    ("Foot_R", "r_foot"),
    ("Toe_L", "l_ball"),
    ("Toe_R", "r_ball"),
]


# ---------------------------------------------------------------------------
# Skeleton helpers
# ---------------------------------------------------------------------------

def _bone_head(bones: Mapping[str, Any], name: str) -> np.ndarray:
    entry = bones[name]
    if isinstance(entry, Mapping):
        return np.asarray(entry.get("head", entry.get("pos")), dtype=np.float64)
    return np.asarray(entry, dtype=np.float64)


def _bone_tail(bones: Mapping[str, Any], name: str) -> np.ndarray | None:
    entry = bones[name]
    if isinstance(entry, Mapping) and entry.get("tail") is not None:
        return np.asarray(entry["tail"], dtype=np.float64)
    return None


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros_like(v)


def rot_between(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Minimal rotation matrix taking direction ``u`` onto direction ``v``."""
    u = _normalize(np.asarray(u, dtype=np.float64))
    v = _normalize(np.asarray(v, dtype=np.float64))
    if float(np.linalg.norm(u)) < 0.5 or float(np.linalg.norm(v)) < 0.5:
        return np.eye(3, dtype=np.float64)
    c = float(np.clip(u @ v, -1.0, 1.0))
    ax = np.cross(u, v)
    sn = float(np.linalg.norm(ax))
    if sn < 1e-9:
        if c > 0:
            return np.eye(3, dtype=np.float64)
        # 180 degrees: pick any orthogonal axis.
        alt = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ax = _normalize(np.cross(u, alt))
        return 2.0 * np.outer(ax, ax) - np.eye(3, dtype=np.float64)
    ax /= sn
    ang = float(np.arctan2(sn, c))
    k = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + np.sin(ang) * k + (1.0 - np.cos(ang)) * (k @ k)


def umeyama_similarity(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares similarity transform ``dst ~= s * R @ src + t`` (no reflection)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or len(src) < 3:
        raise ValueError("umeyama_similarity expects matching (N, 3) point sets with N >= 3")
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    cov = xd.T @ xs / len(src)
    u, sv, vt = np.linalg.svd(cov)
    d = np.eye(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[2, 2] = -1.0
    rot = u @ d @ vt
    if with_scale:
        var_s = float((xs ** 2).sum() / len(src))
        scale = float(np.trace(np.diag(sv) @ d) / var_s) if var_s > 1e-18 else 1.0
    else:
        scale = 1.0
    trans = mu_d - scale * (rot @ mu_s)
    return scale, rot, trans


def fit_similarity_transform(
    vrc_bones: Mapping[str, Any],
    hd2_bones: Mapping[str, np.ndarray] | None = None,
    pairs: list[tuple[str, str]] | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit the global VRC -> HD2 similarity transform from torso/leg joints."""
    if hd2_bones is None:
        hd2_bones = load_hd2_reference_positions()
    pairs = pairs or DEFAULT_SIMILARITY_PAIRS
    cb = canonical_bone_dict(vrc_bones)
    missing = [vb for vb, _ in pairs if vb not in cb]
    if missing:
        raise KeyError(f"VRC skeleton is missing similarity joints: {missing}")
    src = np.stack([_bone_head(cb, vb) for vb, _ in pairs])
    dst = np.stack([np.asarray(hd2_bones[hb], dtype=np.float64) for _, hb in pairs])
    return umeyama_similarity(src, dst, with_scale=True)


def build_vrc_to_hd2_transforms(
    vrc_bones: Mapping[str, Any],
    hd2_bones: Mapping[str, np.ndarray] | None = None,
    scale: float | None = None,
    rot: np.ndarray | None = None,
    trans: np.ndarray | None = None,
) -> dict[str, BoneWarp]:
    """Build one rigid warp per VRC humanoid / helper bone into HD2 world space.

    ``vrc_bones`` maps bone name -> head position (3,) or dict with ``head`` / optional ``tail``
    (as written by ``vrc_worker`` to ``vrc_bones.json``).  Returns ``vrc_bone -> BoneWarp`` where
    ``BoneWarp.hd2_bone`` is the palette bone name to use when writing skin weights.
    """
    if hd2_bones is None:
        hd2_bones = load_hd2_reference_positions()
    if scale is None or rot is None or trans is None:
        scale, rot, trans = fit_similarity_transform(vrc_bones, hd2_bones)
    cb = canonical_bone_dict(vrc_bones)

    def aligned(v: np.ndarray) -> np.ndarray:
        return scale * (rot @ v) + trans

    warps: dict[str, BoneWarp] = {}
    for vb, hb, vc, hc in VRC_HUMANOID_CHAINS:
        if vb not in cb or hb not in hd2_bones:
            continue
        src_head = aligned(_bone_head(cb, vb))
        dst_head = np.asarray(hd2_bones[hb], dtype=np.float64)
        if vc is not None and hc is not None and vc in cb and hc in hd2_bones:
            u = aligned(_bone_head(cb, vc)) - src_head
            v = np.asarray(hd2_bones[hc], dtype=np.float64) - dst_head
        elif vb.startswith("Toe_"):
            tail = _bone_tail(cb, vb)
            if tail is None:
                r = warps[f"Foot_{vb[-1]}"].rotation
                warps[vb] = BoneWarp(vb, hb, r, src_head, dst_head)
                continue
            u = aligned(tail) - src_head
            v = np.asarray(hd2_bones[f"{hb.replace('_ball', '_toe')}"], dtype=np.float64) - dst_head
        elif vb in warps:
            r = warps[vb].rotation
            warps[vb] = BoneWarp(vb, hb, r, src_head, dst_head)
            continue
        else:
            inherit = _leaf_inherit_source(vb)
            r = warps[inherit].rotation if inherit in warps else np.eye(3, dtype=np.float64)
            warps[vb] = BoneWarp(vb, hb, r, src_head, dst_head)
            continue
        warps[vb] = BoneWarp(vb, hb, rot_between(u, v), src_head, dst_head)

    # Leaf bones inherit the rotation of the previous chain entry.
    for vb, (geom_src, palette_bone) in VRC_BONE_ALIASES.items():
        if geom_src not in warps:
            continue
        gw = warps[geom_src]
        warps[vb] = BoneWarp(vb, palette_bone, gw.rotation, gw.src_head, gw.dst_head)
    # Map original / aliased bone names (e.g. ``Left arm`` -> ``Upper_arm_L``) onto canonical warps.
    for orig in vrc_bones:
        if orig in warps:
            continue
        canon = canonical_vrc_bone_name(orig)
        if canon in warps:
            w = warps[canon]
            warps[orig] = BoneWarp(orig, w.hd2_bone, w.rotation, w.src_head, w.dst_head)
    # Helper / accessory bones without a humanoid counterpart (hair roots, jacket props, ...):
    # ride rigidly with the nearest mapped ancestor bone — same warp and palette bone — so their
    # vertices stay glued to the body part they hang off (e.g. bangs follow the Head warp).
    for orig in vrc_bones:
        if orig in warps:
            continue
        anc = _nearest_mapped_ancestor(vrc_bones, orig, warps)
        if anc is not None:
            warps[orig] = BoneWarp(orig, anc.hd2_bone, anc.rotation, anc.src_head, anc.dst_head)
    return warps


def _nearest_mapped_ancestor(
    bones: Mapping[str, Any],
    name: str,
    warps: Mapping[str, BoneWarp],
) -> BoneWarp | None:
    """Walk ``parent`` links in ``bones`` from ``name`` until hitting a bone present in ``warps``."""
    entry = bones.get(name)
    cur = entry.get("parent") if isinstance(entry, Mapping) else None
    seen: set[str] = set()
    while cur and cur not in seen:
        seen.add(cur)
        if cur in warps:
            return warps[cur]
        canon = canonical_vrc_bone_name(cur)
        if canon in warps:
            return warps[canon]
        pentry = bones.get(cur)
        cur = pentry.get("parent") if isinstance(pentry, Mapping) else None
    return None


def extend_vrc_warps(
    warps: Mapping[str, BoneWarp],
    bones: Mapping[str, Any],
) -> dict[str, BoneWarp]:
    """Extend body-skeleton ``warps`` to cover every bone of another skeleton (e.g. a VRC outfit FBX).

    Standard bones reuse the body's warps (directly or through :func:`canonical_vrc_bone_name`);
    accessory / prop bones without a humanoid counterpart inherit the warp of their nearest mapped
    ancestor so their vertices move rigidly with that body part and their skin weights bind to it.
    """
    out: dict[str, BoneWarp] = dict(warps)
    pending: list[str] = []
    for orig in bones:
        if orig in out:
            continue
        canon = canonical_vrc_bone_name(orig)
        w = out.get(canon)
        if w is not None:
            out[orig] = BoneWarp(orig, w.hd2_bone, w.rotation, w.src_head, w.dst_head)
        else:
            pending.append(orig)
    # Parents must be resolved before children; loop until no progress.
    for _ in range(len(bones) + 1):
        if not pending:
            break
        nxt: list[str] = []
        for orig in pending:
            if orig in out:
                continue
            anc = _nearest_mapped_ancestor(bones, orig, out)
            if anc is not None:
                out[orig] = BoneWarp(orig, anc.hd2_bone, anc.rotation, anc.src_head, anc.dst_head)
            else:
                nxt.append(orig)
        if len(nxt) == len(pending):
            break
        pending = nxt
    return out


# ---------------------------------------------------------------------------
# Vertex warp
# ---------------------------------------------------------------------------

def warp_vertices(
    pts: np.ndarray,
    weight_bones: np.ndarray,
    weights: np.ndarray,
    transforms: Mapping[str, BoneWarp],
    scale: float,
    rot: np.ndarray,
    trans: np.ndarray,
) -> tuple[np.ndarray, float, list[str]]:
    """Warp skinned vertices from VRC rest pose into HD2 world space via LBS.

    ``weight_bones`` is an ``(N, K)`` array of VRC bone names (object/str dtype) and ``weights``
    the matching ``(N, K)`` float weights (need not be normalized).  Vertices without any mapped
    weight fall back to the global similarity transform.

    Returns ``(warped_pts, mapped_fraction, unmapped_bone_names)``.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("warp_vertices expects (N, 3) points")
    n = len(pts)
    if n == 0:
        return pts.copy(), 1.0, []
    wb = np.asarray(weight_bones, dtype=object)
    ww = np.asarray(weights, dtype=np.float64)
    if wb.shape != ww.shape or wb.shape[0] != n:
        raise ValueError("weight_bones and weights must both be (N, K)")

    aligned = (pts @ rot.T) * scale + trans
    out = np.zeros_like(pts)
    wsum = np.zeros(n, dtype=np.float64)
    unmapped: set[str] = set()
    for k in range(wb.shape[1]):
        col_names = wb[:, k]
        col_w = ww[:, k]
        active = col_w > 0.0
        if not active.any():
            continue
        for bn in np.unique(col_names[active]):
            name = str(bn)
            sel = active & (col_names == bn)
            bw = transforms.get(name)
            if bw is None:
                unmapped.add(name)
                continue
            out[sel] += col_w[sel, None] * bw.apply(aligned[sel])
            wsum[sel] += col_w[sel]
    ok = wsum > 1e-9
    out[ok] /= wsum[ok, None]
    out[~ok] = aligned[~ok]
    return out, float(ok.mean()), sorted(unmapped)


# ---------------------------------------------------------------------------
# Space conversion & validation helpers
# ---------------------------------------------------------------------------

def hd2_world_to_source(pts: np.ndarray) -> np.ndarray:
    """HD2 world (metres, +Z up, +Y forward, +X right) -> Source (inches, +X left, -Y forward)."""
    p = np.asarray(pts, dtype=np.float64)
    return np.stack([-p[..., 0], -p[..., 1], p[..., 2]], axis=-1) * METERS_TO_INCHES


def _sample_surface(verts: np.ndarray, tris: np.ndarray, n_per_tri: int = 4, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tri = verts[tris]
    a = rng.random((len(tris), n_per_tri, 2))
    flip = a.sum(axis=-1) > 1.0
    a[flip] = 1.0 - a[flip]
    p = (
        tri[:, None, 0]
        + a[..., :1] * (tri[:, None, 1] - tri[:, None, 0])
        + a[..., 1:] * (tri[:, None, 2] - tri[:, None, 0])
    )
    return np.vstack([verts, p.reshape(-1, 3)])


def measure_surface_distance(
    query_pts: np.ndarray,
    target_pts: np.ndarray,
    target_tris: np.ndarray,
    samples_per_tri: int = 4,
    seed: int = 0,
) -> dict[str, float]:
    """Nearest-surface distance statistics (metres) from ``query_pts`` to a triangle surface."""
    q = np.asarray(query_pts, dtype=np.float64)
    tp = np.asarray(target_pts, dtype=np.float64)
    tt = np.asarray(target_tris, dtype=np.int64)
    surf = _sample_surface(tp, tt, n_per_tri=samples_per_tri, seed=seed)
    try:
        from scipy.spatial import cKDTree  # type: ignore

        d, _ = cKDTree(surf).query(q)
    except Exception:  # pragma: no cover - scipy is a project dependency; chunked fallback
        chunks = []
        for i in range(0, len(q), 256):
            blk = q[i : i + 256]
            diff = blk[:, None, :] - surf[None, :, :]
            chunks.append(np.sqrt((diff ** 2).sum(-1)).min(axis=1))
        d = np.concatenate(chunks) if chunks else np.zeros(0)
    d = np.asarray(d, dtype=np.float64)
    if len(d) == 0:
        return {"count": 0}
    p50, p75, p90, p95, p99 = np.percentile(d, [50, 75, 90, 95, 99])
    return {
        "count": int(len(d)),
        "mean": float(d.mean()),
        "median": float(p50),
        "p75": float(p75),
        "p90": float(p90),
        "p95": float(p95),
        "p99": float(p99),
        "max": float(d.max()),
        "frac_le_10mm": float((d <= 0.010).mean()),
        "frac_le_20mm": float((d <= 0.020).mean()),
        "frac_le_30mm": float((d <= 0.030).mean()),
    }


# ---------------------------------------------------------------------------
# Source / ValveBiped target helpers (route A VPK backend)
# ---------------------------------------------------------------------------

def _valve_finger_name(side: str, hd2_finger: str, joint: int) -> str:
    """HD2 canonical finger name -> ValveBiped finger bone name (route A naming)."""
    table = {
        "thumb": ("Finger0", "Finger01", "Finger02"),
        "index": ("Finger1", "Finger11", "Finger12"),
        "middle": ("Finger2", "Finger21", "Finger22"),
        "ring": ("Finger3", "Finger31", "Finger32"),
        "pinky": ("Finger4", "Finger41", "Finger42"),
    }
    return f"ValveBiped.Bip01_{side}_{table[hd2_finger][joint - 1]}"


def _build_hd2_to_valvebiped() -> dict[str, str]:
    out: dict[str, str] = {
        "hips": "ValveBiped.Bip01_Pelvis",
        "spine2": "ValveBiped.Bip01_Spine1",
        "chest": "ValveBiped.Bip01_Spine2",
        "neck": "ValveBiped.Bip01_Neck1",
        "head": "ValveBiped.Bip01_Head1",
    }
    for sv, sh in (("L", "l"), ("R", "r")):
        out.update({
            f"{sh}_clavicle": f"ValveBiped.Bip01_{sv}_Clavicle",
            f"{sh}_shoulder": f"ValveBiped.Bip01_{sv}_UpperArm",
            f"{sh}_elbow": f"ValveBiped.Bip01_{sv}_Forearm",
            f"{sh}_hand": f"ValveBiped.Bip01_{sv}_Hand",
            f"{sh}_thigh": f"ValveBiped.Bip01_{sv}_Thigh",
            f"{sh}_knee": f"ValveBiped.Bip01_{sv}_Calf",
            f"{sh}_foot": f"ValveBiped.Bip01_{sv}_Foot",
            f"{sh}_ball": f"ValveBiped.Bip01_{sv}_Toe0",
            f"{sh}_toe": f"ValveBiped.Bip01_{sv}_Toe0",
            # ValveBiped has no twist helpers: elbow-area verts ride Forearm, wrist-area verts ride Hand.
            f"{sh}_shoulder_twist": f"ValveBiped.Bip01_{sv}_Forearm",
            f"{sh}_hand_twist": f"ValveBiped.Bip01_{sv}_Hand",
        })
        for hd2_f in ("thumb", "index", "middle", "ring", "pinky"):
            for joint in (1, 2, 3):
                out[f"{sh}_{hd2_f}_finger{joint}"] = _valve_finger_name(sv, hd2_f, joint)
    return out


# HD2 canonical bone name -> ValveBiped bone name (target positions & weight palette).
HD2_TO_VALVEBIPED: dict[str, str] = _build_hd2_to_valvebiped()


def valvebiped_target_positions(bones: Any) -> dict[str, np.ndarray]:
    """Build ``hd2 canonical chain name -> origin (Source space)`` from route A ``SourceBoneSpec`` bones.

    Accepts a list of objects exposing ``.name`` and ``.world_bind`` (4x4), or a mapping
    ``ValveBiped name -> 4x4 matrix / 3-vector``.
    """
    origins: dict[str, np.ndarray] = {}
    if isinstance(bones, Mapping):
        for name, mat in bones.items():
            arr = np.asarray(mat, dtype=np.float64)
            origins[str(name)] = arr[:3, 3].copy() if arr.ndim == 2 else arr[:3].copy()
    else:
        for b in bones:
            name = str(getattr(b, "name"))
            wb = np.asarray(getattr(b, "world_bind"), dtype=np.float64)
            origins[name] = wb[:3, 3].copy()
    out: dict[str, np.ndarray] = {}
    for canon, valve_name in HD2_TO_VALVEBIPED.items():
        if valve_name in origins:
            out[canon] = origins[valve_name].copy()
    return out


def warp_normals(
    normals: np.ndarray,
    weight_bones: np.ndarray,
    weights: np.ndarray,
    transforms: Mapping[str, BoneWarp],
    rot: np.ndarray,
) -> np.ndarray:
    """Rotate normals with the same LBS bone rotations used by :func:`warp_vertices`."""
    nrm = np.asarray(normals, dtype=np.float64)
    if nrm.ndim != 2 or nrm.shape[1] != 3:
        raise ValueError("warp_normals expects (N, 3) normals")
    aligned = nrm @ np.asarray(rot, dtype=np.float64).T
    if len(nrm) == 0:
        return nrm.copy()
    wb = np.asarray(weight_bones, dtype=object)
    ww = np.asarray(weights, dtype=np.float64)
    out = np.zeros_like(nrm)
    wsum = np.zeros(len(nrm), dtype=np.float64)
    for k in range(wb.shape[1]):
        col_names = wb[:, k]
        col_w = ww[:, k]
        active = col_w > 0.0
        if not active.any():
            continue
        for bn in np.unique(col_names[active]):
            bw = transforms.get(str(bn))
            if bw is None:
                continue
            sel = active & (col_names == bn)
            out[sel] += col_w[sel, None] * (aligned[sel] @ bw.rotation.T)
            wsum[sel] += col_w[sel]
    ok = wsum > 1e-9
    out[ok] /= wsum[ok, None]
    out[~ok] = aligned[~ok]
    lens = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(lens > 1e-9, lens, 1.0)
