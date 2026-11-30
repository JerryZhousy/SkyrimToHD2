"""Skyrim skeleton loader, unified bind alignment, Skyrim A-pose -> ValveBiped T-pose DQS reposer,
twist-bone folding, and HDT-SMP jigglebone preservation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np

from .config import RigConfig
from .nif_reader import NifFile, NifShape, read_nif

# 1 Skyrim unit = 1 / 69.99125 m = 0.0142875 m; 1 Source inch = 0.0254 m
SKYRIM_TO_SOURCE_INCHES = 0.0142875 / 0.0254  # ~0.562500

# Canonical 52 ValveBiped bones in strict parent-first topological order
# (20 body + 30 fingers + 2 toes + Spine1) -> 100% match to HD2SourceMigration Retargeter!
VALVE_BONES: list[tuple[str, str | None]] = [
    ("ValveBiped.Bip01_Pelvis", None),
    ("ValveBiped.Bip01_Spine", "ValveBiped.Bip01_Pelvis"),
    ("ValveBiped.Bip01_Spine1", "ValveBiped.Bip01_Spine"),
    ("ValveBiped.Bip01_Spine2", "ValveBiped.Bip01_Spine1"),
    ("ValveBiped.Bip01_Spine4", "ValveBiped.Bip01_Spine2"),
    ("ValveBiped.Bip01_Neck1", "ValveBiped.Bip01_Spine4"),
    ("ValveBiped.Bip01_Head1", "ValveBiped.Bip01_Neck1"),
    # Left arm
    ("ValveBiped.Bip01_L_Clavicle", "ValveBiped.Bip01_Spine4"),
    ("ValveBiped.Bip01_L_UpperArm", "ValveBiped.Bip01_L_Clavicle"),
    ("ValveBiped.Bip01_L_Forearm", "ValveBiped.Bip01_L_UpperArm"),
    ("ValveBiped.Bip01_L_Hand", "ValveBiped.Bip01_L_Forearm"),
    ("ValveBiped.Bip01_L_Finger0", "ValveBiped.Bip01_L_Hand"),
    ("ValveBiped.Bip01_L_Finger01", "ValveBiped.Bip01_L_Finger0"),
    ("ValveBiped.Bip01_L_Finger02", "ValveBiped.Bip01_L_Finger01"),
    ("ValveBiped.Bip01_L_Finger1", "ValveBiped.Bip01_L_Hand"),
    ("ValveBiped.Bip01_L_Finger11", "ValveBiped.Bip01_L_Finger1"),
    ("ValveBiped.Bip01_L_Finger12", "ValveBiped.Bip01_L_Finger11"),
    ("ValveBiped.Bip01_L_Finger2", "ValveBiped.Bip01_L_Hand"),
    ("ValveBiped.Bip01_L_Finger21", "ValveBiped.Bip01_L_Finger2"),
    ("ValveBiped.Bip01_L_Finger22", "ValveBiped.Bip01_L_Finger21"),
    ("ValveBiped.Bip01_L_Finger3", "ValveBiped.Bip01_L_Hand"),
    ("ValveBiped.Bip01_L_Finger31", "ValveBiped.Bip01_L_Finger3"),
    ("ValveBiped.Bip01_L_Finger32", "ValveBiped.Bip01_L_Finger31"),
    ("ValveBiped.Bip01_L_Finger4", "ValveBiped.Bip01_L_Hand"),
    ("ValveBiped.Bip01_L_Finger41", "ValveBiped.Bip01_L_Finger4"),
    ("ValveBiped.Bip01_L_Finger42", "ValveBiped.Bip01_L_Finger41"),
    # Right arm
    ("ValveBiped.Bip01_R_Clavicle", "ValveBiped.Bip01_Spine4"),
    ("ValveBiped.Bip01_R_UpperArm", "ValveBiped.Bip01_R_Clavicle"),
    ("ValveBiped.Bip01_R_Forearm", "ValveBiped.Bip01_R_UpperArm"),
    ("ValveBiped.Bip01_R_Hand", "ValveBiped.Bip01_R_Forearm"),
    ("ValveBiped.Bip01_R_Finger0", "ValveBiped.Bip01_R_Hand"),
    ("ValveBiped.Bip01_R_Finger01", "ValveBiped.Bip01_R_Finger0"),
    ("ValveBiped.Bip01_R_Finger02", "ValveBiped.Bip01_R_Finger01"),
    ("ValveBiped.Bip01_R_Finger1", "ValveBiped.Bip01_R_Hand"),
    ("ValveBiped.Bip01_R_Finger11", "ValveBiped.Bip01_R_Finger1"),
    ("ValveBiped.Bip01_R_Finger12", "ValveBiped.Bip01_R_Finger11"),
    ("ValveBiped.Bip01_R_Finger2", "ValveBiped.Bip01_R_Hand"),
    ("ValveBiped.Bip01_R_Finger21", "ValveBiped.Bip01_R_Finger2"),
    ("ValveBiped.Bip01_R_Finger22", "ValveBiped.Bip01_R_Finger21"),
    ("ValveBiped.Bip01_R_Finger3", "ValveBiped.Bip01_R_Hand"),
    ("ValveBiped.Bip01_R_Finger31", "ValveBiped.Bip01_R_Finger3"),
    ("ValveBiped.Bip01_R_Finger32", "ValveBiped.Bip01_R_Finger31"),
    ("ValveBiped.Bip01_R_Finger4", "ValveBiped.Bip01_R_Hand"),
    ("ValveBiped.Bip01_R_Finger41", "ValveBiped.Bip01_R_Finger4"),
    ("ValveBiped.Bip01_R_Finger42", "ValveBiped.Bip01_R_Finger41"),
    # Left leg
    ("ValveBiped.Bip01_L_Thigh", "ValveBiped.Bip01_Pelvis"),
    ("ValveBiped.Bip01_L_Calf", "ValveBiped.Bip01_L_Thigh"),
    ("ValveBiped.Bip01_L_Foot", "ValveBiped.Bip01_L_Calf"),
    ("ValveBiped.Bip01_L_Toe0", "ValveBiped.Bip01_L_Foot"),
    # Right leg
    ("ValveBiped.Bip01_R_Thigh", "ValveBiped.Bip01_Pelvis"),
    ("ValveBiped.Bip01_R_Calf", "ValveBiped.Bip01_R_Thigh"),
    ("ValveBiped.Bip01_R_Foot", "ValveBiped.Bip01_R_Calf"),
    ("ValveBiped.Bip01_R_Toe0", "ValveBiped.Bip01_R_Foot"),
]

# Primary Skyrim bone name -> ValveBiped bone name
SKYRIM_TO_VALVE: dict[str, str] = {
    "NPC Root [Root]": "ValveBiped.Bip01_Pelvis",
    "NPC COM [COM ]": "ValveBiped.Bip01_Pelvis",
    "NPC Pelvis [Pelv]": "ValveBiped.Bip01_Pelvis",
    "NPC Spine [Spn0]": "ValveBiped.Bip01_Spine",
    "NPC Spine1 [Spn1]": "ValveBiped.Bip01_Spine1",
    "NPC Spine2 [Spn2]": "ValveBiped.Bip01_Spine2",
    "NPC Neck [Neck]": "ValveBiped.Bip01_Neck1",
    "NPC Head [Head]": "ValveBiped.Bip01_Head1",
    "NPC L Clavicle [LClv]": "ValveBiped.Bip01_L_Clavicle",
    "NPC L Pauldron": "ValveBiped.Bip01_L_Clavicle",
    "NPC L UpperArm [LUar]": "ValveBiped.Bip01_L_UpperArm",
    "NPC L UpperarmTwist1 [LUt1]": "ValveBiped.Bip01_L_UpperArm",
    "NPC L UpperarmTwist2 [LUt2]": "ValveBiped.Bip01_L_UpperArm",
    "NPC L Forearm [LLar]": "ValveBiped.Bip01_L_Forearm",
    "NPC L ForearmTwist1 [LLt1]": "ValveBiped.Bip01_L_Forearm",
    "NPC L ForearmTwist2 [LLt2]": "ValveBiped.Bip01_L_Forearm",
    "NPC L Hand [LHnd]": "ValveBiped.Bip01_L_Hand",
    "NPC R Clavicle [RClv]": "ValveBiped.Bip01_R_Clavicle",
    "NPC R Pauldron": "ValveBiped.Bip01_R_Clavicle",
    "NPC R UpperArm [RUar]": "ValveBiped.Bip01_R_UpperArm",
    "NPC R UpperarmTwist1 [RUt1]": "ValveBiped.Bip01_R_UpperArm",
    "NPC R UpperarmTwist2 [RUt2]": "ValveBiped.Bip01_R_UpperArm",
    "NPC R Forearm [RLar]": "ValveBiped.Bip01_R_Forearm",
    "NPC R ForearmTwist1 [RLt1]": "ValveBiped.Bip01_R_Forearm",
    "NPC R ForearmTwist2 [RLt2]": "ValveBiped.Bip01_R_Forearm",
    "NPC R Hand [RHnd]": "ValveBiped.Bip01_R_Hand",
    "NPC L Thigh [LThg]": "ValveBiped.Bip01_L_Thigh",
    "NPC L Calf [LClf]": "ValveBiped.Bip01_L_Calf",
    "NPC L Foot [Lft ]": "ValveBiped.Bip01_L_Foot",
    "NPC L Toe0 [LToe]": "ValveBiped.Bip01_L_Toe0",
    "NPC R Thigh [RThg]": "ValveBiped.Bip01_R_Thigh",
    "NPC R Calf [RClf]": "ValveBiped.Bip01_R_Calf",
    "NPC R Foot [Rft ]": "ValveBiped.Bip01_R_Foot",
    "NPC R Toe0 [RToe]": "ValveBiped.Bip01_R_Toe0",
    # Common 3BA/CBBE non-jiggle structural helpers
    "NPC L PreBreast": "ValveBiped.Bip01_Spine2",
    "NPC R PreBreast": "ValveBiped.Bip01_Spine2",
    "NPC L Breast": "ValveBiped.Bip01_Spine2",
    "NPC R Breast": "ValveBiped.Bip01_Spine2",
    "NPC L Breast01": "ValveBiped.Bip01_Spine2",
    "NPC R Breast01": "ValveBiped.Bip01_Spine2",
    "NPC L Breast1": "ValveBiped.Bip01_Spine2",
    "NPC R Breast1": "ValveBiped.Bip01_Spine2",
    "NPC L Breast2": "ValveBiped.Bip01_Spine2",
    "NPC R Breast2": "ValveBiped.Bip01_Spine2",
    "NPC L Breast3": "ValveBiped.Bip01_Spine2",
    "NPC R Breast3": "ValveBiped.Bip01_Spine2",
    "NPC L Butt": "ValveBiped.Bip01_Pelvis",
    "NPC R Butt": "ValveBiped.Bip01_Pelvis",
    "NPC Belly": "ValveBiped.Bip01_Spine",
    "NPC L Pussy02": "ValveBiped.Bip01_Pelvis",
    "NPC R Pussy02": "ValveBiped.Bip01_Pelvis",
    "Clitoral1": "ValveBiped.Bip01_Pelvis",
    "Anal": "ValveBiped.Bip01_Pelvis",
    "VaginaB1": "ValveBiped.Bip01_Pelvis",
    "VaginaB2": "ValveBiped.Bip01_Pelvis",
    "NPC L RearThigh": "ValveBiped.Bip01_L_Thigh",
    "NPC R RearThigh": "ValveBiped.Bip01_R_Thigh",
    "NPC L FrontThigh": "ValveBiped.Bip01_L_Thigh",
    "NPC R FrontThigh": "ValveBiped.Bip01_R_Thigh",
    "NPC L RearCalf": "ValveBiped.Bip01_L_Calf",
    "NPC R RearCalf": "ValveBiped.Bip01_R_Calf",
}

for _side in ("L", "R"):
    for _f in range(5):
        for _j in range(3):
            _sk = f"NPC {_side} Finger{_f}{_j} [{_side}F{_f}{_j}]"
            _suf = "" if _j == 0 else str(_j)
            _vb = f"ValveBiped.Bip01_{_side}_Finger{_f}{_suf}"
            SKYRIM_TO_VALVE[_sk] = _vb


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros_like(v)


def _rot_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = _normalize(axis)
    if np.linalg.norm(a) < 1e-9 or abs(angle_rad) < 1e-12:
        return np.eye(3, dtype=np.float64)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    t = 1.0 - c
    x, y, z = a
    return np.array([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ], dtype=np.float64)


def _min_arc_rot(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    u = _normalize(src)
    v = _normalize(dst)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 1.0 - 1e-10:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-10:
        # 180 deg around an arbitrary orthogonal axis
        orth = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = _normalize(np.cross(u, orth))
        return _rot_axis_angle(axis, math.pi)
    axis = np.cross(u, v)
    angle = math.acos(dot)
    return _rot_axis_angle(axis, angle)


def _mat3_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [w, x, y, z]."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def _mat4_to_dual_quat(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert rigid 4x4 matrix (R, t) to unit dual quaternion (qr, qd)."""
    qr = _mat3_to_quat(M[:3, :3])
    tx, ty, tz = M[0, 3], M[1, 3], M[2, 3]
    w, x, y, z = qr
    qd = 0.5 * np.array([
        -tx * x - ty * y - tz * z,
        tx * w + ty * z - tz * y,
        -tx * z + ty * w + tz * x,
        tx * y - ty * x + tz * w,
    ], dtype=np.float64)
    return qr, qd


def _quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized quaternion rotation q=(N,4) [w,x,y,z], v=(N,3)."""
    w = q[:, 0:1]
    u = q[:, 1:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _dqs_skin(
    verts: np.ndarray,
    normals: np.ndarray,
    bone_indices: np.ndarray,
    bone_weights: np.ndarray,
    deform_mats: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Dual Quaternion Skinning (volume-preserving at 65° shoulder raise & forearm roll!)."""
    n_b = len(deform_mats)
    qrs = np.zeros((n_b, 4), dtype=np.float64)
    qds = np.zeros((n_b, 4), dtype=np.float64)
    for i in range(n_b):
        qrs[i], qds[i] = _mat4_to_dual_quat(deform_mats[i])

    n_v = len(verts)
    qr_acc = np.zeros((n_v, 4), dtype=np.float64)
    qd_acc = np.zeros((n_v, 4), dtype=np.float64)
    ref_q = np.zeros((n_v, 4), dtype=np.float64)
    has_ref = np.zeros(n_v, dtype=bool)

    for slot in range(bone_indices.shape[1]):
        bi = bone_indices[:, slot]
        w = bone_weights[:, slot].astype(np.float64)
        mask = (bi >= 0) & (bi < n_b) & (w > 1e-6)
        if not np.any(mask):
            continue
        q_r = qrs[bi[mask]]
        q_d = qds[bi[mask]]
        # Hemisphere alignment so opposing quaternions never cancel!
        first = ~has_ref[mask]
        if np.any(first):
            idx_first = np.flatnonzero(mask)[first]
            ref_q[idx_first] = q_r[first]
            has_ref[idx_first] = True
        dots = np.sum(ref_q[mask] * q_r, axis=1, keepdims=True)
        sign = np.where(dots < 0.0, -1.0, 1.0)
        wm = w[mask, None] * sign
        qr_acc[mask] += q_r * wm
        qd_acc[mask] += q_d * wm

    # Unweighted vertices stay untouched
    lens = np.linalg.norm(qr_acc, axis=1, keepdims=True)
    valid = lens[:, 0] > 1e-8
    qr_n = np.where(valid[:, None], qr_acc / np.maximum(lens, 1e-8), np.array([1.0, 0.0, 0.0, 0.0]))
    qd_n = np.where(valid[:, None], qd_acc / np.maximum(lens, 1e-8), 0.0)

    # Extract translation from unit dual quaternion: t = 2 * qd * conj(qr)
    rw, rx, ry, rz = qr_n[:, 0], qr_n[:, 1], qr_n[:, 2], qr_n[:, 3]
    dw, dx, dy, dz = qd_n[:, 0], qd_n[:, 1], qd_n[:, 2], qd_n[:, 3]
    tx = 2.0 * (-dw * rx + dx * rw - dy * rz + dz * ry)
    ty = 2.0 * (-dw * ry + dx * rz + dy * rw - dz * rx)
    tz = 2.0 * (-dw * rz - dx * ry + dy * rx + dz * rw)
    trans = np.stack([tx, ty, tz], axis=1)

    out_v = np.where(valid[:, None], _quat_rotate_vec(qr_n, verts) + trans, verts)
    out_n = np.where(valid[:, None], _quat_rotate_vec(qr_n, normals), normals)
    nl = np.linalg.norm(out_n, axis=1, keepdims=True)
    out_n = np.where(nl > 1e-9, out_n / np.maximum(nl, 1e-9), np.array([0.0, 0.0, 1.0]))
    return out_v, out_n


def _lbs_skin(
    verts: np.ndarray,
    normals: np.ndarray,
    bone_indices: np.ndarray,
    bone_weights: np.ndarray,
    deform_mats: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_v = len(verts)
    n_b = len(deform_mats)
    v_h = np.concatenate([verts, np.ones((n_v, 1), dtype=np.float64)], axis=1)
    out_v = np.zeros((n_v, 3), dtype=np.float64)
    out_n = np.zeros((n_v, 3), dtype=np.float64)
    w_tot = np.zeros(n_v, dtype=np.float64)
    for slot in range(bone_indices.shape[1]):
        bi = bone_indices[:, slot]
        w = bone_weights[:, slot].astype(np.float64)
        mask = (bi >= 0) & (bi < n_b) & (w > 1e-6)
        if not np.any(mask):
            continue
        mats = deform_mats[bi[mask]]
        out_v[mask] += np.einsum("kij,kj->ki", mats[:, :3, :], v_h[mask]) * w[mask, None]
        out_n[mask] += np.einsum("kij,kj->ki", mats[:, :3, :3], normals[mask]) * w[mask, None]
        w_tot[mask] += w[mask]
    valid = w_tot > 1e-6
    out_v = np.where(valid[:, None], out_v / np.maximum(w_tot[:, None], 1e-6), verts)
    out_n = np.where(valid[:, None], out_n / np.maximum(w_tot[:, None], 1e-6), normals)
    nl = np.linalg.norm(out_n, axis=1, keepdims=True)
    out_n = np.where(nl > 1e-9, out_n / np.maximum(nl, 1e-9), np.array([0.0, 0.0, 1.0]))
    return out_v, out_n


@dataclass
class SourceBoneSpec:
    name: str
    parent_idx: int
    world_bind: np.ndarray  # 4x4 in Source space (inches, +X left, -Y front, +Z up)
    is_jiggle: bool = False
    jiggle_stiffness: float = 180.0
    jiggle_damping: float = 12.0
    jiggle_pitch_limit: float = 35.0
    jiggle_yaw_limit: float = 35.0


@dataclass
class SkyrimSkeleton:
    nif: NifFile
    world_mats: dict[str, np.ndarray]  # bone_name -> 4x4 in Skyrim space
    parent_names: dict[str, str | None]

    @classmethod
    def load(cls, path: str | Path) -> SkyrimSkeleton:
        nf = read_nif(path, skeleton_only=True)
        world_mats: dict[str, np.ndarray] = {}
        parent_names: dict[str, str | None] = {}
        for node in nf.nodes.values():
            if not node.name or node.name in world_mats:
                continue
            world_mats[node.name] = node.world_matrix.copy()
            pnode = nf.nodes.get(node.parent)
            parent_names[node.name] = pnode.name if pnode and pnode.name else None
        return cls(nf, world_mats, parent_names)

    def pos(self, name: str) -> np.ndarray | None:
        m = self.world_mats.get(name)
        return m[:3, 3].copy() if m is not None else None

    def find_valve_ancestor(self, bone_name: str, extra_parents: dict[str, str | None] | None = None) -> str:
        """Walk up Skyrim bone hierarchy to find nearest mapped ValveBiped bone."""
        cur: str | None = bone_name
        visited: set[str] = set()
        while cur and cur not in visited:
            visited.add(cur)
            if cur in SKYRIM_TO_VALVE:
                return SKYRIM_TO_VALVE[cur]
            # Fuzzy name heuristics for custom SMP bones not in XPMSSE
            low = cur.lower()
            if any(k in low for k in ("hair", "ponytail", "bang", "ahoge", "ear", "horn", "head", "brow", "eye", "jaw", "cheek")):
                return "ValveBiped.Bip01_Head1"
            if any(k in low for k in ("skirt", "dress", "tail", "pelvis", "hip", "butt", "belt", "apron", "crotch", "ribbon_b")):
                return "ValveBiped.Bip01_Pelvis"
            if any(k in low for k in ("breast", "boob", "chest", "cape", "cloak", "collar", "scarf", "tie", "wing")):
                return "ValveBiped.Bip01_Spine2"
            if "forearm" in low or "wrist" in low or "sleeve" in low:
                return "ValveBiped.Bip01_L_Forearm" if (" l " in low or "_l" in low or "left" in low) else "ValveBiped.Bip01_R_Forearm"
            if "upperarm" in low or "shoulder" in low or "pauldron" in low:
                return "ValveBiped.Bip01_L_UpperArm" if (" l " in low or "_l" in low or "left" in low) else "ValveBiped.Bip01_R_UpperArm"
            if "thigh" in low:
                return "ValveBiped.Bip01_L_Thigh" if (" l " in low or "_l" in low or "left" in low) else "ValveBiped.Bip01_R_Thigh"
            if "calf" in low or "shin" in low or "knee" in low:
                return "ValveBiped.Bip01_L_Calf" if (" l " in low or "_l" in low or "left" in low) else "ValveBiped.Bip01_R_Calf"
            if "foot" in low or "boot" in low or "heel" in low:
                return "ValveBiped.Bip01_L_Foot" if (" l " in low or "_l" in low or "left" in low) else "ValveBiped.Bip01_R_Foot"

            nxt = self.parent_names.get(cur)
            if nxt is None and extra_parents:
                nxt = extra_parents.get(cur)
            cur = nxt
        return "ValveBiped.Bip01_Pelvis"


def align_shape_to_skeleton(shape: NifShape, skel: SkyrimSkeleton) -> NifShape:
    """Align bone-local NIF shapes (such as RaceMenu CharGen Eyes/Brows/Mouth stored near origin)
    into Skyrim skeleton world space using `skeleton_world[b] @ bone_inv_bind[b]`.
    Guards against LE-style CharGen heads whose vertices are already at z~120 despite identity inv_bind.
    """
    if not shape.bone_names or len(shape.bone_inv_binds) != len(shape.bone_names) or len(shape.vertices) == 0:
        return shape

    # Only bone-local shapes (whose vertices sit near local origin, e.g. |mean_z| < 40 while weighted bones sit at z > 60)
    # should receive the full world_mat @ inv_bind shift!
    shape_z_mean = float(shape.vertices[:, 2].mean())
    weighted_bone_z = [
        float(skel.world_mats[bn][2, 3])
        for bn in shape.bone_names
        if bn in skel.world_mats
    ]
    if not weighted_bone_z:
        return shape
    bone_z_mean = float(np.mean(weighted_bone_z))
    if abs(shape_z_mean - bone_z_mean) < 40.0:
        return shape

    align_mats: list[np.ndarray] = []
    max_shift = 0.0
    for bname, inv_b in zip(shape.bone_names, shape.bone_inv_binds):
        wmat = skel.world_mats.get(bname)
        if wmat is not None:
            m = wmat @ inv_b
            shift = float(np.linalg.norm(m[:3, 3]))
            if shift > max_shift:
                max_shift = shift
            align_mats.append(m)
        else:
            align_mats.append(np.eye(4, dtype=np.float64))

    if max_shift < 10.0:
        return shape

    mats_arr = np.array(align_mats, dtype=np.float64)
    new_v, new_n = _lbs_skin(shape.vertices, shape.normals, shape.bone_indices, shape.bone_weights, mats_arr)
    shape.vertices = new_v
    shape.normals = new_n
    return shape


def smooth_armpit_weight_cliffs(
    shape: NifShape,
    skel: SkyrimSkeleton,
    cliff_thresh: float = 0.35,
    rings: int = 3,
    iterations: int = 8,
    alpha: float = 0.55,
) -> int:
    """Feather harsh Outfit Studio A-pose torso<->arm skin weight cliffs around the armpit seam.

    When a loose jacket's underarm gusset was auto-weighted in Skyrim's -65 deg A-pose, adjacent
    vertices ~2 cm apart can jump from ~75% Spine2 to ~87% UpperarmTwist across a single edge.
    Raising the arm to T-pose or HD2 IAS bind pose stretches those triangles 3x-5x (12-18 cm spikes).
    Only vertices within `rings` topological hops of a genuine torso<->arm cliff edge in the
    shoulder/armpit zone are smoothed; clean meshes (0 cliff edges) remain bit-for-bit untouched.
    """
    if not shape.bone_names or len(shape.vertices) == 0 or len(shape.triangles) == 0:
        return 0
    bnames = shape.bone_names
    nb = len(bnames)
    l_arm_b = np.array(
        [any(k in b.lower() for k in ("l upperarm", "l forearm", "l hand", "l finger")) for b in bnames],
        dtype=bool,
    )
    r_arm_b = np.array(
        [any(k in b.lower() for k in ("r upperarm", "r forearm", "r hand", "r finger")) for b in bnames],
        dtype=bool,
    )
    torso_b = np.array(
        [any(k in b.lower() for k in ("spine", "clavicle", "pelvis", "breast", "belly", "pauldron")) for b in bnames],
        dtype=bool,
    )
    if not (np.any(torso_b) and (np.any(l_arm_b) or np.any(r_arm_b))):
        return 0

    bi = shape.bone_indices
    bw = shape.bone_weights.astype(np.float64)
    safe_bi = np.clip(bi, 0, nb - 1)
    valid = (bi >= 0) & (bi < nb) & (bw > 1e-6)
    l_w = np.sum(np.where(valid & l_arm_b[safe_bi], bw, 0.0), axis=1)
    r_w = np.sum(np.where(valid & r_arm_b[safe_bi], bw, 0.0), axis=1)
    t_w = np.sum(np.where(valid & torso_b[safe_bi], bw, 0.0), axis=1)

    # Weld vertices across UV seams (0.05 Skyrim units ~ 0.7 mm) so UV seam partners smooth identically
    q = np.round(shape.vertices * 20.0).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    nu = int(inv.max()) + 1
    u_l = np.zeros(nu, dtype=np.float64)
    u_r = np.zeros(nu, dtype=np.float64)
    u_t = np.zeros(nu, dtype=np.float64)
    u_cnt = np.zeros(nu, dtype=np.float64)
    np.add.at(u_l, inv, l_w)
    np.add.at(u_r, inv, r_w)
    np.add.at(u_t, inv, t_w)
    np.add.at(u_cnt, inv, 1.0)
    u_l /= np.maximum(u_cnt, 1.0)
    u_r /= np.maximum(u_cnt, 1.0)
    u_t /= np.maximum(u_cnt, 1.0)

    fu = inv[shape.triangles]
    edges = np.vstack([fu[:, [0, 1]], fu[:, [1, 2]], fu[:, [2, 0]]])
    edges = edges[edges[:, 0] != edges[:, 1]]
    if len(edges) == 0:
        return 0
    u0, u1 = edges[:, 0], edges[:, 1]

    u_pos = np.zeros((nu, 3), dtype=np.float64)
    np.add.at(u_pos, inv, shape.vertices)
    u_pos /= np.maximum(u_cnt[:, None], 1.0)
    sh_zone = np.zeros(nu, dtype=bool)
    for side in ("L", "R"):
        p_sh = skel.pos(f"NPC {side} UpperArm [{side}Uar]")
        if p_sh is not None:
            sh_zone |= np.linalg.norm(u_pos - p_sh[None, :], axis=1) < 18.0

    dt = np.abs(u_t[u0] - u_t[u1])
    dl = np.abs(u_l[u0] - u_l[u1])
    dr = np.abs(u_r[u0] - u_r[u1])
    cliff = (dt > cliff_thresh) & ((dl > cliff_thresh) | (dr > cliff_thresh)) & (sh_zone[u0] | sh_zone[u1])
    if not np.any(cliff):
        return 0

    active = np.zeros(nu, dtype=bool)
    active[u0[cliff]] = True
    active[u1[cliff]] = True
    dir_edges = np.vstack([edges, edges[:, ::-1]])
    src_e, dst_e = dir_edges[:, 0], dir_edges[:, 1]
    for _ in range(rings):
        nb_hit = active[dst_e]
        active[src_e[nb_hit]] = True
    active &= sh_zone

    W_u = np.zeros((nu, nb), dtype=np.float64)
    for s_k in range(bi.shape[1]):
        m = valid[:, s_k]
        if np.any(m):
            np.add.at(W_u, (inv[m], bi[m, s_k]), bw[m, s_k])
    W_u /= np.maximum(W_u.sum(axis=1, keepdims=True), 1e-9)

    deg = np.zeros(nu, dtype=np.float64)
    np.add.at(deg, src_e, 1.0)
    act_has_nb = active & (deg > 0)

    cur = W_u.copy()
    for _ in range(iterations):
        nb_sum = np.zeros_like(cur)
        np.add.at(nb_sum, src_e, cur[dst_e])
        nxt = cur.copy()
        nxt[act_has_nb] = (1.0 - alpha) * cur[act_has_nb] + alpha * (nb_sum[act_has_nb] / deg[act_has_nb, None])
        cur = nxt

    v_act = active[inv]
    if not np.any(v_act):
        return 0
    W_v = cur[inv[v_act]]
    k_top = min(4, nb)
    order = np.argsort(-W_v, axis=1)[:, :k_top]
    rows = np.arange(len(W_v))[:, None]
    top_w = W_v[rows, order]
    top_w = np.where(top_w > 1e-5, top_w, 0.0)
    wsum = top_w.sum(axis=1, keepdims=True)
    top_w = np.where(wsum > 1e-6, top_w / np.maximum(wsum, 1e-6), 0.0)
    out_bi = np.full((len(W_v), 4), -1, dtype=np.int32)
    out_bw = np.zeros((len(W_v), 4), dtype=np.float32)
    out_bi[:, :k_top] = np.where(top_w > 1e-5, order, -1)
    out_bw[:, :k_top] = top_w.astype(np.float32)
    shape.bone_indices = shape.bone_indices.copy()
    shape.bone_weights = shape.bone_weights.copy()
    shape.bone_indices[v_act] = out_bi
    shape.bone_weights[v_act] = out_bw
    return int(v_act.sum())


def _make_rot_around(pivot: np.ndarray, R: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = R
    m[:3, 3] = pivot - R @ pivot
    return m


def compute_tpose_deforms(skel: SkyrimSkeleton, cfg: RigConfig) -> dict[str, np.ndarray]:
    """Compute world-space rigid deformation matrices D[bone_name] (4x4 in Skyrim space)
    that smoothly repose Skyrim's 65°-down inward-palm A-pose into a textbook horizontal
    ValveBiped T-pose with palms facing -Z and thumbs pointing +Y (matching HD2 Retargeter).
    """
    deforms: dict[str, np.ndarray] = {}
    if not cfg.repose_to_tpose:
        return deforms

    for side in ("L", "R"):
        u_out = np.array([-1.0, 0.0, 0.0]) if side == "L" else np.array([1.0, 0.0, 0.0])
        b_cl = f"NPC {side} Clavicle [{side}Clv]"
        b_pa = f"NPC {side} Pauldron"
        b_ua = f"NPC {side} UpperArm [{side}Uar]"
        b_ut1 = f"NPC {side} UpperarmTwist1 [{side}Ut1]"
        b_ut2 = f"NPC {side} UpperarmTwist2 [{side}Ut2]"
        b_fa = f"NPC {side} Forearm [{side}Lar]"
        b_ft1 = f"NPC {side} ForearmTwist1 [{side}Lt1]"
        b_ft2 = f"NPC {side} ForearmTwist2 [{side}Lt2]"
        b_ha = f"NPC {side} Hand [{side}Hnd]"

        p_cl = skel.pos(b_cl)
        p_sh = skel.pos(b_ua)
        p_el = skel.pos(b_fa)
        p_wr = skel.pos(b_ha)
        if p_sh is None or p_el is None or p_wr is None:
            continue

        # 0. Keep Clavicle at its natural relaxed anatomical height (NO upward lift) and clean 0-deg T-pose arm
        #    so vpk2patch Retargeter gets exact textbook T-pose; subtle post-retarget shoulder_drop_m (0.018 m)
        #    gently balances HD2's male ArmRefit without making shoulders droop too low.
        D_cl = np.eye(4, dtype=np.float64)
        p_sh_now = p_sh.copy()
        p_el_after_cl = p_el.copy()
        p_wr_after_cl = p_wr.copy()

        u_arm_target = u_out

        # 1. Shoulder swing: bring UpperArm -> Forearm to gentle -8 deg T-pose axis
        d_ua = _normalize(p_el_after_cl - p_sh_now)
        R_sh_swing = _min_arc_rot(d_ua, u_arm_target)

        # Gentle shoulder roll so the natural elbow bend lies in horizontal XY (+Y forward)
        d_fa_after = _normalize(R_sh_swing @ (p_wr_after_cl - p_el_after_cl))
        perp = d_fa_after - u_arm_target * float(np.dot(d_fa_after, u_arm_target))
        R_sh_roll = np.eye(3, dtype=np.float64)
        if np.linalg.norm(perp) > 0.05:
            perp_n = _normalize(perp)
            target_perp = np.array([0.0, 1.0, 0.0])
            sin_a = float(np.dot(u_arm_target, np.cross(perp_n, target_perp)))
            cos_a = float(np.dot(perp_n, target_perp))
            ang = math.atan2(sin_a, cos_a)
            ang = max(-math.radians(55.0), min(math.radians(55.0), ang))
            R_sh_roll = _rot_axis_angle(u_arm_target, ang)

        R_sh = R_sh_roll @ R_sh_swing
        D_ua = _make_rot_around(p_sh_now, R_sh) @ D_cl
        deforms[b_ua] = D_ua
        deforms[b_ut1] = D_ua
        deforms[b_ut2] = D_ua

        # New elbow position after shoulder repose
        p_el_new = (D_ua @ np.append(p_el, 1.0))[:3]

        # 2. Elbow swing: straighten Forearm -> Hand along u_out
        p_wr_after_sh = (D_ua @ np.append(p_wr, 1.0))[:3]
        d_fa_now = _normalize(p_wr_after_sh - p_el_new)
        R_el_swing = _min_arc_rot(d_fa_now, u_out)
        D_el_swing = _make_rot_around(p_el_new, R_el_swing) @ D_ua

        # 3. Measure palm orientation after elbow swing -> solve exact pronation roll so:
        #    Index knuckle (Finger10) is toward +Y (front), Pinky knuckle (Finger40) is toward -Y (back),
        #    so palm faces strictly -Z (DOWN) and thumb points +Y (FORWARD)!
        p_f1 = skel.pos(f"NPC {side} Finger10 [{side}F10]")
        p_f2 = skel.pos(f"NPC {side} Finger20 [{side}F20]")
        p_f4 = skel.pos(f"NPC {side} Finger40 [{side}F40]")
        p_wr_new = (D_el_swing @ np.append(p_wr, 1.0))[:3]

        pronation_rad = 0.0
        if cfg.hand_palm_down and p_f1 is not None and p_f4 is not None:
            f1_now = (D_el_swing @ np.append(p_f1, 1.0))[:3]
            f4_now = (D_el_swing @ np.append(p_f4, 1.0))[:3]
            v_across = f1_now - f4_now  # pinky -> index should point strictly +Y!
            v_across_perp = v_across - u_out * float(np.dot(v_across, u_out))
            if np.linalg.norm(v_across_perp) > 1e-6:
                va_n = _normalize(v_across_perp)
                target_y = np.array([0.0, 1.0, 0.0])
                sin_r = float(np.dot(u_out, np.cross(va_n, target_y)))
                cos_r = float(np.dot(va_n, target_y))
                pronation_rad = math.atan2(sin_r, cos_r)

        # Distribute pronation roll smoothly along Forearm -> ForearmTwist1 -> ForearmTwist2 -> Hand
        # to eliminate forearm/wrist candy-wrapper collapse!
        def _with_roll(frac: float) -> np.ndarray:
            R_r = _rot_axis_angle(u_out, pronation_rad * frac)
            return _make_rot_around(p_el_new, R_r) @ D_el_swing

        deforms[b_fa] = _with_roll(0.15)
        deforms[b_ft1] = _with_roll(0.45)
        deforms[b_ft2] = _with_roll(0.80)
        D_ha_rolled = _with_roll(1.0)

        # 4. Wrist swing: align hand axis (wrist -> middle knuckle) horizontally along u_out
        if p_f2 is not None:
            f2_now = (D_ha_rolled @ np.append(p_f2, 1.0))[:3]
            d_hand = _normalize(f2_now - p_wr_new)
            R_wr_swing = _min_arc_rot(d_hand, u_out)
            D_ha = _make_rot_around(p_wr_new, R_wr_swing) @ D_ha_rolled
        else:
            D_ha = D_ha_rolled
        deforms[b_ha] = D_ha

        # 5. Clean finger alignment in T-pose palm plane (fingers 1..4 straight along u_out; thumb natural)
        for f_idx in range(5):
            b0 = f"NPC {side} Finger{f_idx}0 [{side}F{f_idx}0]"
            b1 = f"NPC {side} Finger{f_idx}1 [{side}F{f_idx}1]"
            b2 = f"NPC {side} Finger{f_idx}2 [{side}F{f_idx}2]"
            p0, p1, p2 = skel.pos(b0), skel.pos(b1), skel.pos(b2)
            if p0 is None or p1 is None or p2 is None:
                for bn in (b0, b1, b2):
                    deforms[bn] = D_ha
                continue

            if f_idx == 0:
                # Thumb: inherit hand transform (already rotated so thumb points forward +Y & outward!)
                deforms[b0] = D_ha
                deforms[b1] = D_ha
                deforms[b2] = D_ha
                continue

            # Non-thumb fingers: gently uncurl downward Z bend toward flat horizontal T-pose
            # while keeping natural horizontal finger splay
            D_cur = D_ha
            pts = [p0, p1, p2]
            bnames = [b0, b1, b2]
            for j in range(2):
                pa = (D_cur @ np.append(pts[j], 1.0))[:3]
                pb = (D_cur @ np.append(pts[j + 1], 1.0))[:3]
                seg = _normalize(pb - pa)
                # Flatten Z slightly toward -0.05 (gentle relaxed T-pose, no extreme droop)
                target_seg = _normalize(np.array([seg[0], seg[1], -0.04]))
                # Ensure finger still points outward along u_out
                if float(np.dot(target_seg, u_out)) < 0.7:
                    target_seg = u_out
                R_f = _min_arc_rot(seg, target_seg)
                D_cur = _make_rot_around(pa, R_f) @ D_cur
                deforms[bnames[j]] = D_cur
            deforms[bnames[2]] = D_cur

    return deforms


def _is_jiggle_candidate(bone_name: str) -> bool:
    """Return True if a Skyrim bone is an HDT-SMP / physics bone suitable for STUDIO_PROC_JIGGLE."""
    if bone_name in SKYRIM_TO_VALVE:
        return False
    low = bone_name.lower()
    # Skip known non-physics structural / weapon / camera / root helper bones
    skip_tokens = (
        "weapon", "shield", "quiver", "camera", "magic", "node", "root", "com ",
        "twist", "pauldron", "clavicle", "collarbone", "genital", "vagina", "anus",
        "clit", "pussy", "labia", "belly", "prebreast", "prebutt", "virtual", "ground",
    )
    if any(t in low for t in skip_tokens):
        return False
    return True


def _skyrim_to_source_point(pt: np.ndarray, scale: float) -> np.ndarray:
    """Convert Skyrim world point (+X right, +Y front, +Z up) -> Source L4D2 (+X left, -Y front, +Z up, inches)."""
    return np.array([-pt[0] * scale, -pt[1] * scale, pt[2] * scale], dtype=np.float64)


def _skyrim_to_source_vec(vec: np.ndarray) -> np.ndarray:
    return np.array([-vec[0], -vec[1], vec[2]], dtype=np.float64)


def _make_bone_world_mat(origin: np.ndarray, target_x: np.ndarray, hint_z: np.ndarray) -> np.ndarray:
    """Build an orthonormal right-handed 4x4 bone bind matrix with +X pointing along bone axis."""
    x = _normalize(target_x)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    z = hint_z - x * float(np.dot(hint_z, x))
    if np.linalg.norm(z) < 1e-6:
        alt = np.array([0.0, 1.0, 0.0]) if abs(x[1]) < 0.9 else np.array([0.0, 0.0, 1.0])
        z = alt - x * float(np.dot(alt, x))
    z = _normalize(z)
    y = _normalize(np.cross(z, x))
    z = np.cross(x, y)
    m = np.eye(4, dtype=np.float64)
    m[:3, 0] = x
    m[:3, 1] = y
    m[:3, 2] = z
    m[:3, 3] = origin
    return m


@dataclass
class RetargetedPart:
    name: str
    material_key: str
    vertices: np.ndarray  # (N, 3) float64 in Source space (inches)
    normals: np.ndarray  # (N, 3) float64 in Source space
    uvs: np.ndarray  # (N, 2) float64
    triangles: np.ndarray  # (M, 3) int32
    bone_indices: np.ndarray  # (N, 3) uint8 indices into SourceBoneSpec list
    bone_weights: np.ndarray  # (N, 3) float32 summing to 1.0
    toggleable: bool = False
    source_shape: NifShape | None = None


def build_source_rig_and_retarget(
    shapes: list[tuple[NifShape, str, bool]],  # (shape, material_key, toggleable)
    skel: SkyrimSkeleton,
    cfg: RigConfig,
    extra_bone_world: dict[str, np.ndarray] | None = None,
    extra_bone_parents: dict[str, str | None] | None = None,
) -> tuple[list[SourceBoneSpec], list[RetargetedPart], dict[str, str]]:
    """Repose all assembled Skyrim shapes from Skyrim A-pose -> ValveBiped T-pose,
    map weights to ValveBiped + optional HDT-SMP jigglebones, and convert to Source space.
    """
    scale = cfg.uniform_scale if cfg.uniform_scale > 0 else SKYRIM_TO_SOURCE_INCHES
    deforms = compute_tpose_deforms(skel, cfg)

    # Propagate Skyrim deform matrices down to every child bone in skeleton (including SMP hair/skirt/sleeve chains!)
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
        if p is not None:
            dm = get_deform(p)
        else:
            dm = np.eye(4, dtype=np.float64)
        full_deforms[bname] = dm
        return dm

    # 1. Discover weighted extra jigglebone candidates across all shapes
    jiggle_vert_counts: dict[str, int] = {}
    jiggle_positions: dict[str, np.ndarray] = {}
    for shape, _mkey, _tog in shapes:
        for bi, bname in enumerate(shape.bone_names):
            if not _is_jiggle_candidate(bname):
                continue
            mask = (shape.bone_indices == bi) & (shape.bone_weights > 0.05)
            cnt = int(np.any(mask, axis=1).sum())
            if cnt > 0:
                jiggle_vert_counts[bname] = jiggle_vert_counts.get(bname, 0) + cnt
                if bname not in jiggle_positions:
                    p_sk = skel.pos(bname)
                    if p_sk is None and extra_bone_world and bname in extra_bone_world:
                        cand = extra_bone_world[bname][:3, 3].copy()
                        if float(np.linalg.norm(cand)) > 1.0:
                            p_sk = cand
                    if p_sk is None or float(np.linalg.norm(p_sk)) < 1.0:
                        # Estimate bone pivot from weighted vertex centroid
                        v_mask = np.any(mask, axis=1)
                        p_sk = shape.vertices[v_mask].mean(axis=0)
                    jiggle_positions[bname] = p_sk

    selected_jiggle: list[str] = []
    if cfg.export_jigglebones and cfg.jiggle_max_bones > 0 and jiggle_vert_counts:
        # Keep top N jiggle bones by weighted vertex count, plus their intermediate non-Valve ancestors
        ranked = sorted(jiggle_vert_counts.keys(), key=lambda b: jiggle_vert_counts[b], reverse=True)
        chosen_set: set[str] = set()
        for bn in ranked:
            if len(chosen_set) >= cfg.jiggle_max_bones:
                break
            chosen_set.add(bn)
        # Topological sort of chosen jiggle bones (parent before child)
        remaining = set(chosen_set)
        while remaining:
            progressed = False
            for bn in sorted(remaining):
                p = skel.parent_names.get(bn) or (extra_bone_parents.get(bn) if extra_bone_parents else None)
                if p not in remaining:
                    selected_jiggle.append(bn)
                    remaining.remove(bn)
                    progressed = True
            if not progressed:
                # Cycle fallback
                bn = sorted(remaining)[0]
                selected_jiggle.append(bn)
                remaining.remove(bn)

    # 2. Build ValveBiped bone positions in posed Skyrim space -> Source space (inches)
    # Reverse lookup primary Skyrim bone for each ValveBiped bone
    valve_to_skyrim_primary: dict[str, str] = {
        "ValveBiped.Bip01_Pelvis": "NPC Pelvis [Pelv]",
        "ValveBiped.Bip01_Spine": "NPC Spine [Spn0]",
        "ValveBiped.Bip01_Spine1": "NPC Spine1 [Spn1]",
        "ValveBiped.Bip01_Spine2": "NPC Spine2 [Spn2]",
        "ValveBiped.Bip01_Neck1": "NPC Neck [Neck]",
        "ValveBiped.Bip01_Head1": "NPC Head [Head]",
        "ValveBiped.Bip01_L_Clavicle": "NPC L Clavicle [LClv]",
        "ValveBiped.Bip01_L_UpperArm": "NPC L UpperArm [LUar]",
        "ValveBiped.Bip01_L_Forearm": "NPC L Forearm [LLar]",
        "ValveBiped.Bip01_L_Hand": "NPC L Hand [LHnd]",
        "ValveBiped.Bip01_R_Clavicle": "NPC R Clavicle [RClv]",
        "ValveBiped.Bip01_R_UpperArm": "NPC R UpperArm [RUar]",
        "ValveBiped.Bip01_R_Forearm": "NPC R Forearm [RLar]",
        "ValveBiped.Bip01_R_Hand": "NPC R Hand [RHnd]",
        "ValveBiped.Bip01_L_Thigh": "NPC L Thigh [LThg]",
        "ValveBiped.Bip01_L_Calf": "NPC L Calf [LClf]",
        "ValveBiped.Bip01_L_Foot": "NPC L Foot [Lft ]",
        "ValveBiped.Bip01_L_Toe0": "NPC L Toe0 [LToe]",
        "ValveBiped.Bip01_R_Thigh": "NPC R Thigh [RThg]",
        "ValveBiped.Bip01_R_Calf": "NPC R Calf [RClf]",
        "ValveBiped.Bip01_R_Foot": "NPC R Foot [Rft ]",
        "ValveBiped.Bip01_R_Toe0": "NPC R Toe0 [RToe]",
    }
    for side in ("L", "R"):
        for f in range(5):
            for j in range(3):
                suf = "" if j == 0 else str(j)
                valve_to_skyrim_primary[f"ValveBiped.Bip01_{side}_Finger{f}{suf}"] = f"NPC {side} Finger{f}{j} [{side}F{f}{j}]"

    posed_valve_pos_src: dict[str, np.ndarray] = {}
    for vb_name, _p in VALVE_BONES:
        if vb_name == "ValveBiped.Bip01_Spine4":
            continue
        sk_name = valve_to_skyrim_primary.get(vb_name)
        p_sk = skel.pos(sk_name) if sk_name else None
        if p_sk is None:
            p_sk = np.zeros(3, dtype=np.float64)
        else:
            dm = get_deform(sk_name)
            p_sk = (dm @ np.append(p_sk, 1.0))[:3]
        posed_valve_pos_src[vb_name] = _skyrim_to_source_point(p_sk, scale)

    # Synthesize Spine4 at 65% from Spine2 toward Neck1
    s2 = posed_valve_pos_src["ValveBiped.Bip01_Spine2"]
    nk = posed_valve_pos_src["ValveBiped.Bip01_Neck1"]
    posed_valve_pos_src["ValveBiped.Bip01_Spine4"] = s2 + 0.65 * (nk - s2)

    # Optional: align Source T-pose shoulder & upper/forearm ratios to Ramune/L4D2 gold standard!
    # In Skyrim, L_UpperArm sits 53% wider (nx=0.113 vs 0.074), 2.5 in further back (y=+2.94 vs +0.50),
    # 23% longer (0.200 vs 0.163), while Forearm is 15% shorter (0.140 vs 0.164) — causing vpk2patch's
    # ArmScratchPose to accordion-crush upper jacket sleeves and over-stretch forearms!
    arm_warp_params: dict[str, dict[str, float]] = {}
    if cfg.repose_to_tpose and cfg.align_arms_to_ramune:
        hz = float(posed_valve_pos_src["ValveBiped.Bip01_Head1"][2])
        fz = min(float(posed_valve_pos_src["ValveBiped.Bip01_L_Foot"][2]), float(posed_valve_pos_src["ValveBiped.Bip01_R_Foot"][2]))
        span = max(hz - fz, 20.0)
        neck_y = float(nk[1])

        for side, sgn in (("L", 1.0), ("R", -1.0)):
            p_ua = posed_valve_pos_src[f"ValveBiped.Bip01_{side}_UpperArm"]
            p_fa = posed_valve_pos_src[f"ValveBiped.Bip01_{side}_Forearm"]
            p_ha = posed_valve_pos_src[f"ValveBiped.Bip01_{side}_Hand"]

            x_anchor = 0.042 * span
            x_sh_old = max(x_anchor + 0.5, float(sgn * p_ua[0]))
            x_el_old = max(x_sh_old + 1.0, float(sgn * p_fa[0]))
            x_ha_old = max(x_el_old + 1.0, float(sgn * p_ha[0]))
            y_sh_old = float(p_ua[1])
            z_sh_old = float(p_ua[2])

            # Gold-standard Ramune proportions (nx=0.080, UpperArm=0.165, Forearm=0.162, nz=0.905)
            x_sh_new = 0.080 * span
            x_el_new = x_sh_new + 0.165 * span
            x_ha_new = x_el_new + 0.162 * span
            y_sh_new = neck_y + 0.005 * span
            z_sh_new = fz + 0.905 * span

            arm_warp_params[side] = {
                "sgn": sgn,
                "x_anchor": x_anchor,
                "x_sh_old": x_sh_old,
                "x_el_old": x_el_old,
                "x_ha_old": x_ha_old,
                "x_sh_new": x_sh_new,
                "x_el_new": x_el_new,
                "x_ha_new": x_ha_new,
                "dy": y_sh_new - y_sh_old,
                "dz": z_sh_new - z_sh_old,
            }

            def _warp_arm_pt(pt: np.ndarray, prm: dict[str, float]) -> np.ndarray:
                sg = prm["sgn"]
                ax = float(sg * pt[0])
                xa, xso, xeo, xho = prm["x_anchor"], prm["x_sh_old"], prm["x_el_old"], prm["x_ha_old"]
                xsn, xen, xhn = prm["x_sh_new"], prm["x_el_new"], prm["x_ha_new"]
                if ax <= xa:
                    ax_n = ax
                    ft = 0.0
                elif ax <= xso:
                    u = (ax - xa) / max(xso - xa, 1e-6)
                    ax_n = xa + u * (xsn - xa)
                    ft = u * u * (3.0 - 2.0 * u)
                elif ax <= xeo:
                    u = (ax - xso) / max(xeo - xso, 1e-6)
                    ax_n = xsn + u * (xen - xsn)
                    ft = 1.0
                elif ax <= xho:
                    u = (ax - xeo) / max(xho - xeo, 1e-6)
                    ax_n = xen + u * (xhn - xen)
                    ft = 1.0
                else:
                    # Rigid shift past wrist -> hand & fingers keep exact undistorted shape!
                    ax_n = ax + (xhn - xho)
                    ft = 1.0
                return np.array([sg * ax_n, pt[1] + prm["dy"] * ft, pt[2] + prm["dz"] * ft], dtype=np.float64)

            # Warp UpperArm, Forearm, Hand, and all 15 finger joints cleanly
            arm_bone_keys = [
                f"ValveBiped.Bip01_{side}_UpperArm",
                f"ValveBiped.Bip01_{side}_Forearm",
                f"ValveBiped.Bip01_{side}_Hand",
            ]
            for fi in range(5):
                for ji in range(3):
                    suf = "" if ji == 0 else str(ji)
                    arm_bone_keys.append(f"ValveBiped.Bip01_{side}_Finger{fi}{suf}")
            for bk in arm_bone_keys:
                if bk in posed_valve_pos_src:
                    posed_valve_pos_src[bk] = _warp_arm_pt(posed_valve_pos_src[bk], arm_warp_params[side])

            # Co-planar Clavicle right at half shoulder width (matching Ramune!)
            posed_valve_pos_src[f"ValveBiped.Bip01_{side}_Clavicle"] = np.array(
                [sgn * 0.50 * x_sh_new, y_sh_new, z_sh_new], dtype=np.float64
            )

    # Build child map for ValveBiped to orient bone +X toward primary child
    vb_child_hint: dict[str, str] = {
        "ValveBiped.Bip01_Pelvis": "ValveBiped.Bip01_Spine",
        "ValveBiped.Bip01_Spine": "ValveBiped.Bip01_Spine1",
        "ValveBiped.Bip01_Spine1": "ValveBiped.Bip01_Spine2",
        "ValveBiped.Bip01_Spine2": "ValveBiped.Bip01_Spine4",
        "ValveBiped.Bip01_Spine4": "ValveBiped.Bip01_Neck1",
        "ValveBiped.Bip01_Neck1": "ValveBiped.Bip01_Head1",
        "ValveBiped.Bip01_L_Clavicle": "ValveBiped.Bip01_L_UpperArm",
        "ValveBiped.Bip01_L_UpperArm": "ValveBiped.Bip01_L_Forearm",
        "ValveBiped.Bip01_L_Forearm": "ValveBiped.Bip01_L_Hand",
        "ValveBiped.Bip01_L_Hand": "ValveBiped.Bip01_L_Finger2",
        "ValveBiped.Bip01_R_Clavicle": "ValveBiped.Bip01_R_UpperArm",
        "ValveBiped.Bip01_R_UpperArm": "ValveBiped.Bip01_R_Forearm",
        "ValveBiped.Bip01_R_Forearm": "ValveBiped.Bip01_R_Hand",
        "ValveBiped.Bip01_R_Hand": "ValveBiped.Bip01_R_Finger2",
        "ValveBiped.Bip01_L_Thigh": "ValveBiped.Bip01_L_Calf",
        "ValveBiped.Bip01_L_Calf": "ValveBiped.Bip01_L_Foot",
        "ValveBiped.Bip01_L_Foot": "ValveBiped.Bip01_L_Toe0",
        "ValveBiped.Bip01_R_Thigh": "ValveBiped.Bip01_R_Calf",
        "ValveBiped.Bip01_R_Calf": "ValveBiped.Bip01_R_Foot",
        "ValveBiped.Bip01_R_Foot": "ValveBiped.Bip01_R_Toe0",
    }
    for side in ("L", "R"):
        for f in range(5):
            vb_child_hint[f"ValveBiped.Bip01_{side}_Finger{f}"] = f"ValveBiped.Bip01_{side}_Finger{f}1"
            vb_child_hint[f"ValveBiped.Bip01_{side}_Finger{f}1"] = f"ValveBiped.Bip01_{side}_Finger{f}2"

    bone_specs: list[SourceBoneSpec] = []
    bone_name_to_idx: dict[str, int] = {}

    for vb_name, parent_name in VALVE_BONES:
        p_idx = bone_name_to_idx[parent_name] if parent_name is not None else -1
        orig = posed_valve_pos_src[vb_name]
        ch_name = vb_child_hint.get(vb_name)
        if ch_name and ch_name in posed_valve_pos_src:
            axis_x = posed_valve_pos_src[ch_name] - orig
        elif parent_name and parent_name in posed_valve_pos_src:
            axis_x = orig - posed_valve_pos_src[parent_name]
        else:
            axis_x = np.array([0.0, 0.0, 1.0])
        hint_z = np.array([0.0, 0.0, 1.0]) if ("Arm" in vb_name or "Hand" in vb_name or "Finger" in vb_name or "Clavicle" in vb_name) else np.array([0.0, -1.0, 0.0])
        wbind = _make_bone_world_mat(orig, axis_x, hint_z)
        bone_name_to_idx[vb_name] = len(bone_specs)
        bone_specs.append(SourceBoneSpec(name=vb_name, parent_idx=p_idx, world_bind=wbind, is_jiggle=False))

    # Append selected jiggle bones cleanly (Sanitized ASCII names for SourceModelReader.IsPlausibleBoneName!)
    # Also chain sequentially numbered sibling SMP bones (e.g. Ponytail_1 -> Ponytail_2 -> Ponytail_4 -> Ponytail_5)
    # when the source NIF flattened them directly under their anchor bone!
    import re
    inferred_parent: dict[str, str] = {}
    sib_groups: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for jb_raw in selected_jiggle:
        p_raw = skel.parent_names.get(jb_raw) or (extra_bone_parents.get(jb_raw) if extra_bone_parents else None)
        if p_raw in selected_jiggle:
            continue
        m = re.match(r"^(.*?)[_\-.]?(\d+)$", jb_raw)
        if m:
            vb_anc = skel.find_valve_ancestor(jb_raw, extra_bone_parents)
            sib_groups.setdefault((vb_anc, m.group(1)), []).append((int(m.group(2)), jb_raw))
    for (_anc, _pref), items in sib_groups.items():
        if len(items) >= 2:
            items.sort(key=lambda x: x[0])
            for k in range(1, len(items)):
                inferred_parent[items[k][1]] = items[k - 1][1]

    # Re-sort selected_jiggle topologically respecting inferred sequential chain parents
    ordered_jiggle: list[str] = []
    rem_j = set(selected_jiggle)
    while rem_j:
        progressed = False
        for bn in sorted(rem_j):
            p_raw = inferred_parent.get(bn) or skel.parent_names.get(bn) or (extra_bone_parents.get(bn) if extra_bone_parents else None)
            if p_raw not in rem_j:
                ordered_jiggle.append(bn)
                rem_j.remove(bn)
                progressed = True
        if not progressed:
            bn = sorted(rem_j)[0]
            ordered_jiggle.append(bn)
            rem_j.remove(bn)

    jiggle_src_map: dict[str, int] = {}
    for jb_raw in ordered_jiggle:
        safe = "".join(c if (c.isalnum() or c in "_.-") else "_" for c in jb_raw).strip("_")
        if not safe:
            safe = f"jiggle_{len(bone_specs)}"
        if safe in bone_name_to_idx:
            safe = f"{safe}_{len(bone_specs)}"
        p_raw = inferred_parent.get(jb_raw) or skel.parent_names.get(jb_raw) or (extra_bone_parents.get(jb_raw) if extra_bone_parents else None)
        if p_raw in jiggle_src_map:
            p_idx = jiggle_src_map[p_raw]
        else:
            vb_anc = skel.find_valve_ancestor(jb_raw, extra_bone_parents)
            p_idx = bone_name_to_idx[vb_anc]
        p_sk = jiggle_positions[jb_raw]
        dm = get_deform(jb_raw)
        p_posed = (dm @ np.append(p_sk, 1.0))[:3]
        orig = _skyrim_to_source_point(p_posed, scale)
        wbind = _make_bone_world_mat(orig, np.array([0.0, 0.0, -1.0]), np.array([0.0, -1.0, 0.0]))
        idx = len(bone_specs)
        bone_name_to_idx[safe] = idx
        jiggle_src_map[jb_raw] = idx
        bone_specs.append(SourceBoneSpec(
            name=safe,
            parent_idx=p_idx,
            world_bind=wbind,
            is_jiggle=True,
            jiggle_stiffness=cfg.jiggle_stiffness,
            jiggle_damping=cfg.jiggle_damping,
            jiggle_pitch_limit=cfg.jiggle_pitch_limit,
            jiggle_yaw_limit=cfg.jiggle_yaw_limit,
        ))

    # 3. Repose each shape via DQS (or LBS) on Skyrim skeleton, then remap weights to SourceBoneSpec (top-3 weights)
    bone_map_report: dict[str, str] = {}
    out_parts: list[RetargetedPart] = []

    for shape, mkey, toggleable in shapes:
        n_v = len(shape.vertices)
        # Step 3a: Repose vertices & normals in Skyrim space using full Skyrim bone deform matrices (WITH twist bones!)
        if shape.bone_names:
            shape_deforms = np.array([get_deform(bn) for bn in shape.bone_names], dtype=np.float64)
            if cfg.use_dqs:
                v_posed, n_posed = _dqs_skin(shape.vertices, shape.normals, shape.bone_indices, shape.bone_weights, shape_deforms)
            else:
                v_posed, n_posed = _lbs_skin(shape.vertices, shape.normals, shape.bone_indices, shape.bone_weights, shape_deforms)
        else:
            v_posed = shape.vertices.copy()
            n_posed = shape.normals.copy()

        # Step 3b: Convert Skyrim space (+X right, +Y front, +Z up) -> Source L4D2 space (+X left, -Y front, +Z up, inches)
        v_src = np.empty_like(v_posed)
        v_src[:, 0] = -v_posed[:, 0] * scale
        v_src[:, 1] = -v_posed[:, 1] * scale
        v_src[:, 2] = v_posed[:, 2] * scale

        n_src = np.empty_like(n_posed)
        n_src[:, 0] = -n_posed[:, 0]
        n_src[:, 1] = -n_posed[:, 1]
        n_src[:, 2] = n_posed[:, 2]

        # Step 3c: Map shape local bone indices -> SourceBoneSpec indices, merging duplicate targets (e.g. twist bones!)
        local_to_src: list[int] = []
        for bn in shape.bone_names:
            if bn in jiggle_src_map:
                s_idx = jiggle_src_map[bn]
                bone_map_report[bn] = f"{bone_specs[s_idx].name} [jiggle]"
            else:
                vb = skel.find_valve_ancestor(bn, extra_bone_parents)
                s_idx = bone_name_to_idx[vb]
                bone_map_report[bn] = vb
            local_to_src.append(s_idx)

        out_bi = np.zeros((n_v, 3), dtype=np.uint8)
        out_bw = np.zeros((n_v, 3), dtype=np.float32)

        if local_to_src:
            map_arr = np.array(local_to_src, dtype=np.int32)
            raw_bi = shape.bone_indices
            raw_bw = shape.bone_weights
            # Vectorized merge of up to 4 influences into top-3 Source bones
            mapped_bi = np.where((raw_bi >= 0) & (raw_bi < len(map_arr)), map_arr[np.clip(raw_bi, 0, len(map_arr) - 1)], -1)
            mapped_bw = np.where(mapped_bi >= 0, raw_bw, 0.0)
            # Collapse duplicate bone ids across the 4 slots (e.g. Forearm + ForearmTwist1 -> both map to L_Forearm)
            for s1 in range(4):
                for s2 in range(s1 + 1, 4):
                    dup = (mapped_bi[:, s1] >= 0) & (mapped_bi[:, s1] == mapped_bi[:, s2])
                    if np.any(dup):
                        mapped_bw[dup, s1] += mapped_bw[dup, s2]
                        mapped_bw[dup, s2] = 0.0
                        mapped_bi[dup, s2] = -1
            # Sort descending by weight and keep top 3 (Source VVD stores 3 weights per vertex)
            order = np.argsort(-mapped_bw, axis=1)[:, :3]
            rows = np.arange(n_v)[:, None]
            top_bi = mapped_bi[rows, order]
            top_bw = mapped_bw[rows, order]
            wsum = top_bw.sum(axis=1, keepdims=True)
            # Fallback unweighted vertices -> Pelvis (or Head if high Z)
            unw = wsum[:, 0] < 1e-6
            if np.any(unw):
                head_idx = bone_name_to_idx["ValveBiped.Bip01_Head1"]
                pelvis_idx = bone_name_to_idx["ValveBiped.Bip01_Pelvis"]
                head_z = posed_valve_pos_src["ValveBiped.Bip01_Neck1"][2]
                fb = np.where(v_src[unw, 2] >= head_z - 1.5, head_idx, pelvis_idx)
                top_bi[unw, 0] = fb
                top_bw[unw, 0] = 1.0
                top_bi[unw, 1:] = 0
                top_bw[unw, 1:] = 0.0
                wsum = top_bw.sum(axis=1, keepdims=True)
            top_bw = top_bw / np.maximum(wsum, 1e-6)
            out_bi = np.clip(np.where(top_bw > 1e-6, top_bi, 0), 0, 255).astype(np.uint8)
            out_bw = top_bw.astype(np.float32)
        else:
            out_bi[:, 0] = bone_name_to_idx["ValveBiped.Bip01_Pelvis"]
            out_bw[:, 0] = 1.0

        # Apply the exact same smooth Ramune arm proportion warp to arm-weighted vertices!
        if arm_warp_params:
            for side, prm in arm_warp_params.items():
                arm_ids = {
                    bone_name_to_idx[f"ValveBiped.Bip01_{side}_Clavicle"],
                    bone_name_to_idx[f"ValveBiped.Bip01_{side}_UpperArm"],
                    bone_name_to_idx[f"ValveBiped.Bip01_{side}_Forearm"],
                    bone_name_to_idx[f"ValveBiped.Bip01_{side}_Hand"],
                }
                for fi in range(5):
                    for ji in range(3):
                        suf = "" if ji == 0 else str(ji)
                        arm_ids.add(bone_name_to_idx[f"ValveBiped.Bip01_{side}_Finger{fi}{suf}"])
                arm_w = np.zeros(n_v, dtype=np.float64)
                for sl in range(3):
                    is_arm = np.isin(out_bi[:, sl], list(arm_ids))
                    arm_w += np.where(is_arm, out_bw[:, sl], 0.0)
                mask = arm_w > 1e-4
                if not np.any(mask):
                    continue
                sg = prm["sgn"]
                xa, xso, xeo, xho = prm["x_anchor"], prm["x_sh_old"], prm["x_el_old"], prm["x_ha_old"]
                xsn, xen, xhn = prm["x_sh_new"], prm["x_el_new"], prm["x_ha_new"]
                ax = sg * v_src[mask, 0]
                ax_n = np.empty_like(ax)
                ft = np.zeros_like(ax)

                m0 = ax <= xa
                m1 = (ax > xa) & (ax <= xso)
                m2 = (ax > xso) & (ax <= xeo)
                m3 = (ax > xeo) & (ax <= xho)
                m4 = ax > xho

                ax_n[m0] = ax[m0]
                if np.any(m1):
                    u = (ax[m1] - xa) / max(xso - xa, 1e-6)
                    ax_n[m1] = xa + u * (xsn - xa)
                    ft[m1] = u * u * (3.0 - 2.0 * u)
                if np.any(m2):
                    u = (ax[m2] - xso) / max(xeo - xso, 1e-6)
                    ax_n[m2] = xsn + u * (xen - xsn)
                    ft[m2] = 1.0
                if np.any(m3):
                    u = (ax[m3] - xeo) / max(xho - xeo, 1e-6)
                    ax_n[m3] = xen + u * (xhn - xen)
                    ft[m3] = 1.0
                if np.any(m4):
                    ax_n[m4] = ax[m4] + (xhn - xho)
                    ft[m4] = 1.0

                w_blend = np.clip(arm_w[mask], 0.0, 1.0)
                dx = (sg * ax_n - v_src[mask, 0]) * w_blend
                dy = (prm["dy"] * ft) * w_blend
                dz = (prm["dz"] * ft) * w_blend
                v_src[mask, 0] += dx
                v_src[mask, 1] += dy
                v_src[mask, 2] += dz

        # Source uses standard triangle winding; 180° Z rotation preserves handedness (det = +1)!
        out_parts.append(RetargetedPart(
            name=shape.name,
            material_key=mkey,
            vertices=v_src,
            normals=n_src,
            uvs=shape.uvs.copy(),
            triangles=shape.triangles.copy(),
            bone_indices=out_bi,
            bone_weights=out_bw,
            toggleable=toggleable,
            source_shape=shape,
        ))

    return bone_specs, out_parts, bone_map_report
