"""Pipeline for extracting body + rig from an existing HD2 character mod via Blender
(`HD2SDK-CommunityEdition`) and fitting + rigging a Skyrim outfit onto it.

Preserves 100% of the base HD2 mod's head, hair, face, eyes, skin shaders, and 4K/8K textures,
while compiling the Skyrim outfit's materials via `SourceMaterialConverter` (`vpk2patch`) and
fitting/rigging/serializing the Skyrim outfit meshes in native HD2 space inside headless Blender.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import zipfile
from typing import Any

import numpy as np

from .body_cull import (
    deduplicate_coplanar_overlays_and_glass_sheaths,
    extract_translucent_patterned_net_shells,
    is_body_skin_shape,
    is_hand_skin_shape,
    is_smp_mover_shape,
    split_sheer_uniform_islands,
)
from .bodyslide import (
    DiffCache,
    SliderSetDef,
    build_morphed_sliderset,
    find_body_slidersets,
    find_outfit_slidersets,
    resolve_preset,
)
from .config import ProjectConfig
from .hd2_bridge import (
    _run_hd2mod,
    _try_parse_json,
    import_sources_to_library,
    resolve_import_sources,
    run_vpk2patch,
)
from .ias_exporter import (
    IasExportResult,
    PatchEntryPayload,
    RigTargetSpec,
    TYPE_PACKAGE,
    TYPE_UNIT,
    _build_profile_targets_from_unit,
    _fetch_vanilla_archive_assets,
    _ias_isolation_id,
    _ias_sdk_point_unit_id,
    _load_bone_name_by_hash,
    _load_ias_source_table_63,
    _load_ias_stock_closure_units,
    _make_hidden_dummy_unit,
    _normalize_ias_unit_topology,
    _stable_u64,
    append_free_point_units,
    build_hd2phys_bytes,
    build_rigbin_bytes,
    build_stingray_package_bytes,
    convert_to_ias2_package,
    get_armor_slots_metadata,
    iter_armor_unit_sets,
    murmur32_hd2,
    package_patch_dir_to_zip,
    parse_patch_toc,
    read_unit_transform_info,
    resolve_ias_armor,
    resolve_ias_output_format,
    stabilize_unit_lod_and_culling_bounds,
    validate_irpack_with_ias_dll,
    write_irpack_archive,
    write_patch_triad,
)
from .ias_difference import (
    build_difference_manifest,
    difference_manifest_path,
    free_manifest_id,
    plan_free_parts,
)
from .joint_reweight import (
    align_route_b_units_knee_depth,
    apply_native_joint_weights,
)
from .materials import (
    CompiledMaterial,
    MaterialCompiler,
    TextureDecoder,
    build_hd2_custom_materials_batch,
    build_hd2_custom_materials_batch_with_gpu,
    patch_hd2_material_emissive,
    sanitize_mat_name,
)
from .mo2 import Mo2Vfs
from .native_shader_mat import build_translucent_prerequisite_zip
from .nif_reader import NifFile, NifShader, NifShape, read_nif
from .preview import render_hd2_units_preview_sheet
from .selector import apply_outfit_texture_selection
from .skeleton import (
    SkyrimSkeleton,
    _dqs_skin,
    align_shape_to_skeleton,
    build_source_rig_and_retarget,
    smooth_armpit_weight_cliffs,
)
from .source_writer import compile_source_model, write_vpk

TYPE_MATERIAL = 0xEAC0B497876ADEDF
TYPE_TEXTURE = 0xCD4238C6A0C69E32

REG_TORSO = 0
REG_L_ARM = 1
REG_R_ARM = 2
REG_L_LEG = 3
REG_R_LEG = 4

# Skyrim XPMSSE bone name -> canonical HD2 avatar bone name
SKYRIM_TO_HD2_BONE: dict[str, str] = {
    "NPC Root [Root]": "hips",
    "NPC COM [COM ]": "hips",
    "NPC Pelvis [Pelv]": "hips",
    "NPC L Butt": "hips",
    "NPC R Butt": "hips",
    "NPC L Pussy02": "hips",
    "NPC R Pussy02": "hips",
    "Clitoral1": "hips",
    "Anal": "hips",
    "VaginaB1": "hips",
    "VaginaB2": "hips",
    "NPC Belly": "spine1",
    "NPC Spine [Spn0]": "spine1",
    "NPC Spine1 [Spn1]": "spine2",
    "NPC Spine2 [Spn2]": "chest",
    "NPC L PreBreast": "chest",
    "NPC R PreBreast": "chest",
    "NPC L Breast": "chest",
    "NPC R Breast": "chest",
    "NPC L Breast01": "chest",
    "NPC R Breast01": "chest",
    "NPC L Breast1": "chest",
    "NPC R Breast1": "chest",
    "NPC L Breast2": "chest",
    "NPC R Breast2": "chest",
    "NPC L Breast3": "chest",
    "NPC R Breast3": "chest",
    "NPC Neck [Neck]": "neck",
    "NPC Head [Head]": "head",
    "NPC L Clavicle [LClv]": "l_clavicle",
    "NPC L Pauldron": "l_clavicle",
    "NPC L UpperArm [LUar]": "l_shoulder",
    "NPC L UpperarmTwist1 [LUt1]": "l_shoulder_twist1",
    "NPC L UpperarmTwist2 [LUt2]": "l_shoulder_twist2",
    "NPC L Forearm [LLar]": "l_elbow",
    "NPC L ForearmTwist1 [LLt1]": "l_hand_twist1",
    "NPC L ForearmTwist2 [LLt2]": "l_hand_twist2",
    "NPC L Hand [LHnd]": "l_hand",
    "NPC R Clavicle [RClv]": "r_clavicle",
    "NPC R Pauldron": "r_clavicle",
    "NPC R UpperArm [RUar]": "r_shoulder",
    "NPC R UpperarmTwist1 [RUt1]": "r_shoulder_twist1",
    "NPC R UpperarmTwist2 [RUt2]": "r_shoulder_twist2",
    "NPC R Forearm [RLar]": "r_elbow",
    "NPC R ForearmTwist1 [RLt1]": "r_hand_twist1",
    "NPC R ForearmTwist2 [RLt2]": "r_hand_twist2",
    "NPC R Hand [RHnd]": "r_hand",
    "NPC L Thigh [LThg]": "l_thigh",
    "NPC L RearThigh": "l_thigh",
    "NPC L FrontThigh": "l_thigh",
    "NPC L Calf [LClf]": "l_knee",
    "NPC L RearCalf": "l_knee",
    "NPC L Foot [Lft ]": "l_foot",
    "NPC L Toe0 [LToe]": "l_ball",
    "NPC R Thigh [RThg]": "r_thigh",
    "NPC R RearThigh": "r_thigh",
    "NPC R FrontThigh": "r_thigh",
    "NPC R Calf [RClf]": "r_knee",
    "NPC R RearCalf": "r_knee",
    "NPC R Foot [Rft ]": "r_foot",
    "NPC R Toe0 [RToe]": "r_ball",
}

_FINGER_PREFIX = ["thumb", "index", "middle", "ring", "pinky"]
for _side_sk, _side_hd in (("L", "l"), ("R", "r")):
    for _fi in range(5):
        for _ji in range(3):
            SKYRIM_TO_HD2_BONE[f"NPC {_side_sk} Finger{_fi}{_ji} [{_side_sk}F{_fi}{_ji}]"] = (
                f"{_side_hd}_{_FINGER_PREFIX[_fi]}_finger{_ji + 1}"
            )


@dataclass
class UnitSlotRecord:
    unit_id: int
    unit_hex: str
    slot: str
    body_type: str
    piece_type: str
    num_vertices: int
    total_bones: int
    min_z_world: float = 999.0
    max_z_world: float = -999.0


@dataclass
class ResolvedHd2BaseMod:
    display_name: str
    family_root_name: str
    body_patch_path: Path
    material_patch_paths: list[Path]
    extra_head_patch_path: Path | None
    detected_armor_code: str | None
    units: list[UnitSlotRecord]
    helmet_units: list[UnitSlotRecord]
    visual_body_units: list[UnitSlotRecord]
    spare_units: list[UnitSlotRecord]
    pbx_tail_bytes: bytes = b""


def _extract_pbx_tail(gpu_path: Path) -> bytes:
    """Preserve any trailing HD2PBX01 spring-bone container appended to `.gpu_resources`."""
    if not gpu_path.is_file():
        return b""
    raw = gpu_path.read_bytes()
    idx = raw.rfind(b"HD2PBX01")
    if idx < 0:
        return b""
    return raw[idx:]


_MATERIAL_DIR_SUFFIXES = (
    "-材质包",
    "-材质",
    "-materials",
    "-material",
    "_materials",
    "_material",
)


def _is_material_pack_dir_name(name: str, family_prefix: str = "") -> bool:
    """Return True if folder `name` is a material pack (overall or belonging to `family_prefix`)."""
    low = name.lower()
    if family_prefix:
        fam_low = family_prefix.lower()
        for suf in _MATERIAL_DIR_SUFFIXES:
            if low == fam_low + suf or low.startswith(fam_low + suf + "-") or low.startswith(fam_low + suf + "_"):
                return True
        return False
    return any(low.endswith(suf) or (suf + "-") in low or (suf + "_") in low for suf in _MATERIAL_DIR_SUFFIXES)


def discover_hd2_base_mods(mods_root: Path, filter_str: str = "") -> list[dict[str, Any]]:
    """Scan `HD2ModManager\\mods` for existing character mods suitable as body bases."""
    if not mods_root.is_dir():
        return []
    filt = filter_str.strip().lower()
    dirs = sorted([d for d in mods_root.iterdir() if d.is_dir() and not d.name.startswith(".")], key=lambda p: p.name.lower())

    results: list[dict[str, Any]] = []
    seen_families: set[str] = set()

    for d in dirs:
        nm = d.name
        # Prefer `-本体` modular roots first
        if nm.endswith("-本体"):
            fam = nm[: -len("-本体")]
            if filt and filt not in nm.lower() and filt not in fam.lower():
                continue
            patches = sorted(d.glob("*.patch_0"))
            if not patches:
                continue
            try:
                _, _, ents = parse_patch_toc(patches[0])
            except Exception:
                continue
            units = [e for e in ents if e.type_id == TYPE_UNIT]
            vis = [e for e in units if len(e.gpu_data) > 5000]
            spare = [e for e in units if len(e.gpu_data) <= 5000]
            if not vis:
                continue
            mat_dirs = [
                cand for cand in dirs
                if _is_material_pack_dir_name(cand.name, fam)
            ]
            head_dirs = [cand for cand in dirs if cand.name == fam + "-头"]
            seen_families.add(fam)
            results.append({
                "name": fam,
                "kind": "modular_body",
                "body_dir": str(d),
                "body_patch": str(patches[0]),
                "material_dirs": [str(x) for x in mat_dirs],
                "head_dir": str(head_dirs[0]) if head_dirs else None,
                "total_units": len(units),
                "visual_units": len(vis),
                "spare_units": len(spare),
            })

    # Also include standalone single-folder character mods with >= 5 units and visual meshes
    for d in dirs:
        nm = d.name
        if any(nm.startswith(fam + "-") or nm == fam for fam in seen_families):
            continue
        if _is_material_pack_dir_name(nm):
            continue
        if filt and filt not in nm.lower():
            continue
        patches = sorted(d.glob("*.patch_0"))
        if not patches:
            continue
        try:
            _, _, ents = parse_patch_toc(patches[0])
        except Exception:
            continue
        units = [e for e in ents if e.type_id == TYPE_UNIT]
        vis = [e for e in units if len(e.gpu_data) > 5000]
        spare = [e for e in units if len(e.gpu_data) <= 5000]
        if len(units) >= 7 and len(vis) >= 3 and len(spare) >= 2:
            mat_dirs = [
                cand for cand in dirs
                if cand != d and _is_material_pack_dir_name(cand.name, nm)
            ]
            results.append({
                "name": nm,
                "kind": "standalone",
                "body_dir": str(d),
                "body_patch": str(patches[0]),
                "material_dirs": [str(x) for x in mat_dirs],
                "head_dir": None,
                "total_units": len(units),
                "visual_units": len(vis),
                "spare_units": len(spare),
            })

    return results


def _measure_unit_world_z_bounds(cfg: ProjectConfig, unit_toc: bytes, unit_gpu: bytes) -> tuple[float, float]:
    """Compute world-space Z [min, max] of a Unit's LOD0 mesh using TransformInfo."""
    from . import hd2unit

    nodes = read_unit_transform_info(unit_toc)
    if not nodes or len(unit_gpu) < 2000:
        return (999.0, -999.0)
    u = hd2unit.Unit(unit_toc, unit_gpu)
    mi_base = u.mesh_info_offset
    if mi_base == 0 or mi_base + 4 > len(unit_toc):
        return (999.0, -999.0)
    n_meshes = struct.unpack_from("<I", unit_toc, mi_base)[0]
    z_min, z_max = 999.0, -999.0
    for mi in range(n_meshes):
        rel = struct.unpack_from("<I", unit_toc, mi_base + 4 + mi * 4)[0]
        moff = mi_base + rel
        tr_idx = struct.unpack_from("<I", unit_toc, moff + 48)[0]
        lod_idx = struct.unpack_from("<i", unit_toc, moff + 56)[0]
        st_idx = struct.unpack_from("<I", unit_toc, moff + 60)[0]
        num_sec = struct.unpack_from("<I", unit_toc, moff + 120)[0]
        sec_off = moff + struct.unpack_from("<I", unit_toc, moff + 124)[0]
        if lod_idx != 0 or st_idx >= len(u.streams) or tr_idx >= len(nodes):
            continue
        s = u.streams[st_idx]
        pos_c = s.comp("position", 0)
        if pos_c is None or s.num_vertices == 0:
            continue
        raw = np.frombuffer(u.gpu, dtype=np.uint8, count=s.num_vertices * s.vertex_stride, offset=s.vertex_buffer_offset).reshape(s.num_vertices, s.vertex_stride)
        poff = pos_c["byte_offset"]
        xyz = np.frombuffer(raw[:, poff : poff + 12].tobytes(), dtype=np.float32).reshape(s.num_vertices, 3)
        idx_dtype = np.uint32 if s.index_buffer_type == 1 else np.uint16
        ibuf = np.frombuffer(u.gpu, dtype=idx_dtype, count=s.num_indices, offset=s.index_buffer_offset)
        used_idx = []
        for si in range(num_sec):
            so = sec_off + si * 24
            v_off, _n_v, i_off, n_i = struct.unpack_from("<IIII", unit_toc, so + 4)
            if n_i > 0:
                used_idx.append(ibuf[i_off : i_off + n_i].astype(np.int64) + v_off)
        pts = xyz[np.unique(np.concatenate(used_idx))] if used_idx else xyz
        wmat = np.array(nodes[tr_idx].world_mat16, dtype=np.float64).reshape(4, 4)
        pts_w = pts @ wmat[:3, :3] + wmat[3, :3]
        z_min = min(z_min, float(pts_w[:, 2].min()))
        z_max = max(z_max, float(pts_w[:, 2].max()))
    return (z_min, z_max)


def _detect_armor_code_from_units(cfg: ProjectConfig, unit_hexes: set[str]) -> str | None:
    """Identify which vanilla HD2 armor (e.g. DP-8, SS-15, RS-67, TG-8) a base mod replaces.

    Reads the armor catalog through `iter_armor_unit_sets`, so it works on a clean IAS 2.0 install
    (metadata rebuilt from `Worker.zip`) as well as the legacy `ExternalRuntime/ArmorAssets.zip`.
    """
    try:
        best_code = None
        best_hits = 0
        for code, cand in iter_armor_unit_sets(cfg):
            hits = len(unit_hexes & cand)
            if hits > best_hits:
                best_hits = hits
                best_code = code
        return best_code if best_hits >= 3 else None
    except Exception:
        return None


def _classify_units_via_hd2mod(cfg: ProjectConfig, patch_path: Path) -> list[UnitSlotRecord]:
    """Classify every Unit entry of one patch triad via `hd2mod unit show`."""
    _, _, entries = parse_patch_toc(patch_path)
    unit_entries = {e.file_id: e for e in entries if e.type_id == TYPE_UNIT}
    if not unit_entries:
        return []
    keys_arg = ",".join(f"0x{TYPE_UNIT:016x}:0x{fid:016x}" for fid in unit_entries)

    proc = _run_hd2mod(
        Path(cfg.paths.hd2mod_exe),
        ["unit", "show", str(patch_path), "--keys", keys_arg, "--manager-root", str(cfg.paths.hd2_manager_root), "--json"],
        cwd=Path(cfg.paths.hd2_manager_root),
    )
    info = _try_parse_json(proc.stdout)
    if proc.returncode != 0 or not info or not info.get("units"):
        raise RuntimeError(f"hd2mod unit show failed on {patch_path}: {proc.stderr or proc.stdout}")

    records: list[UnitSlotRecord] = []
    for u in info["units"]:
        ukey = str(u["unitKey"])
        uhex = ukey.split(":")[-1].lower().replace("0x", "").zfill(16)
        uid = int(uhex, 16)
        cust = u.get("customization") or {}
        slot = str(cust.get("slot") or "").replace("HelldiverCustomizationSlot_", "")
        btype = str(cust.get("bodyType") or "").replace("HelldiverCustomizationBodyType_", "")
        ptype = str(cust.get("pieceType") or "").replace("HelldiverCustomizationPieceType_", "")
        s0_verts = int(u["streams"][0]["numVertices"]) if u.get("streams") else 0
        tbones = int(u.get("totalBones") or 0)
        zmin, zmax = (999.0, -999.0)
        if s0_verts > 200 and slot != "Helmet" and uid in unit_entries:
            zmin, zmax = _measure_unit_world_z_bounds(cfg, unit_entries[uid].toc_data, unit_entries[uid].gpu_data)
        records.append(UnitSlotRecord(
            unit_id=uid,
            unit_hex=uhex,
            slot=slot,
            body_type=btype,
            piece_type=ptype,
            num_vertices=s0_verts,
            total_bones=tbones,
            min_z_world=zmin,
            max_z_world=zmax,
        ))
    return records


def resolve_hd2_base_mod(cfg: ProjectConfig, spec: str) -> ResolvedHd2BaseMod:
    """Resolve `spec` (path, folder name, or substring in `hd2_mods_library`) into body + material patches."""
    mods_lib = Path(cfg.paths.hd2_mods_library)
    raw_p = Path(spec)

    body_dir: Path | None = None
    body_patch: Path | None = None
    family_prefix: str = ""

    if raw_p.is_file() and raw_p.name.endswith(".patch_0"):
        body_patch = raw_p
        body_dir = raw_p.parent
    elif raw_p.is_dir():
        # Check if raw_p itself has a body patch or if `<raw_p>-本体` sibling exists
        cand_self = sorted(raw_p.glob("*.patch_0"))
        stem_clean = raw_p.name[:-2] if raw_p.name.endswith("_2") else raw_p.name
        sibling_body = raw_p.parent / f"{stem_clean}-本体"
        if sibling_body.is_dir() and list(sibling_body.glob("*.patch_0")):
            body_dir = sibling_body
            body_patch = sorted(sibling_body.glob("*.patch_0"))[0]
            family_prefix = stem_clean
        elif cand_self:
            body_dir = raw_p
            body_patch = cand_self[0]
    else:
        # Search in mods_lib
        cands = discover_hd2_base_mods(mods_lib, spec)
        if not cands:
            raise FileNotFoundError(f"Could not find base HD2 mod matching '{spec}' in {mods_lib}")
        # Prefer exact match first, then modular_body
        exact = [c for c in cands if c["name"].lower() == spec.strip().lower()]
        chosen = exact[0] if exact else cands[0]
        body_dir = Path(chosen["body_dir"])
        body_patch = Path(chosen["body_patch"])
        family_prefix = chosen["name"]

    assert body_dir is not None and body_patch is not None
    if not family_prefix:
        family_prefix = body_dir.name[: -len("-本体")] if body_dir.name.endswith("-本体") else body_dir.name

    # Discover explicit or sibling `-材质包` / `-material` and `-头` patches automatically
    mat_patches: list[Path] = []
    parent_dir = body_dir.parent
    if cfg.body.base_hd2_material_mod:
        mspec = cfg.body.base_hd2_material_mod.strip()
        mp = Path(mspec)
        if mp.is_file():
            mat_patches.append(mp)
        elif mp.is_dir():
            mat_patches.extend(sorted(mp.glob("*.patch_0")))
        else:
            mspec_low = mspec.lower()
            search_bases = [d for d in (parent_dir, mods_lib) if d and d.is_dir()]
            for sb in search_bases:
                cands = [
                    sib for sib in sorted(sb.iterdir(), key=lambda x: x.name.lower())
                    if sib.is_dir() and mspec_low in sib.name.lower()
                ]
                exact_m = [c for c in cands if c.name.lower() == mspec_low]
                if exact_m:
                    cands = exact_m
                if cands:
                    mat_patches.extend(sorted(cands[0].glob("*.patch_0")))
                    if mat_patches:
                        break

    if not mat_patches and parent_dir.is_dir():
        for sib in sorted(parent_dir.iterdir(), key=lambda x: x.name.lower()):
            if not sib.is_dir():
                continue
            if _is_material_pack_dir_name(sib.name, family_prefix):
                # If a material pack has sub-variants (e.g. `-材质包-白色材质包`), pick the first non-empty patch
                sub_p = sorted(sib.glob("*.patch_0"))
                for sp in sub_p:
                    if sp not in mat_patches:
                        mat_patches.append(sp)
                if mat_patches:
                    break

    # Also check `.patch_1` inside body_dir itself
    for p1 in sorted(body_dir.glob("*.patch_1")):
        if p1 not in mat_patches:
            mat_patches.append(p1)

    extra_head_patch: Path | None = None
    sib_head = parent_dir / f"{family_prefix}-头"
    if sib_head.is_dir():
        hp = sorted(sib_head.glob("*.patch_0"))
        if hp:
            extra_head_patch = hp[0]

    # Inspect all Unit entries via `hd2mod.exe unit show`
    records = _classify_units_via_hd2mod(cfg, body_patch)
    if extra_head_patch and extra_head_patch.is_file():
        # A sibling `-头` patch carries real Helmet Units (e.g. ias-pack VRC head, standalone head
        # options); count them as helmet units so merge/export classify them as Helmet.
        try:
            records.extend(_classify_units_via_hd2mod(cfg, extra_head_patch))
        except Exception:
            pass

    helmet_units = [r for r in records if r.slot == "Helmet"]
    visual_body_units = [r for r in records if r.slot != "Helmet" and r.num_vertices > 200]
    spare_units = [r for r in records if r.slot != "Helmet" and r.num_vertices <= 200]

    detected_armor = _detect_armor_code_from_units(cfg, {r.unit_hex for r in records})
    pbx_tail = _extract_pbx_tail(Path(str(body_patch) + ".gpu_resources"))

    return ResolvedHd2BaseMod(
        display_name=family_prefix,
        family_root_name=family_prefix,
        body_patch_path=body_patch,
        material_patch_paths=mat_patches,
        extra_head_patch_path=extra_head_patch,
        detected_armor_code=detected_armor,
        units=records,
        helmet_units=helmet_units,
        visual_body_units=visual_body_units,
        spare_units=spare_units,
        pbx_tail_bytes=pbx_tail,
    )


# ── Exact Skyrim XPMSSE -> HD2 Base Mod Pose & Limb Retargeting ──────────────

def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _swing_rot(u_from: np.ndarray, u_to: np.ndarray) -> np.ndarray:
    """Shortest-arc 3x3 rotation matrix mapping unit vector `u_from` -> `u_to`."""
    a = _norm(u_from.astype(np.float64))
    b = _norm(u_to.astype(np.float64))
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-10:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-10:
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(a[0]) < 0.8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = _norm(np.cross(a, ortho))
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    v = np.cross(a, b)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) / (1.0 + c)


def _slerp_rot(r0: np.ndarray, r1: np.ndarray, t: float) -> np.ndarray:
    """Interpolate two 3x3 rotation matrices via SVD / axis-angle."""
    rel = r1 @ r0.T
    tr = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    ang = math.acos(tr)
    if ang < 1e-7:
        return r0.copy()
    if ang > math.pi - 1e-4:
        # Near 180 deg the skew part vanishes; `rel + I = 2 u u^T`, so its largest column is the axis.
        m = rel + np.eye(3, dtype=np.float64)
        col = m[:, int(np.argmax(np.linalg.norm(m, axis=0)))]
        axis = _norm(col)
    else:
        axis = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]], dtype=np.float64)
        axis = _norm(axis)
    a_t = ang * t
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]], dtype=np.float64)
    step = np.eye(3, dtype=np.float64) + math.sin(a_t) * K + (1.0 - math.cos(a_t)) * (K @ K)
    return step @ r0


def _extract_hd2_bone_positions(cfg: ProjectConfig, base_mod: ResolvedHd2BaseMod) -> dict[str, np.ndarray]:
    """Read exact world-space bone positions from the base HD2 mod's visual body Units."""
    _, _, entries = parse_patch_toc(base_mod.body_patch_path)
    unit_by_id = {e.file_id: e for e in entries if e.type_id == TYPE_UNIT}
    hash_to_name = _load_bone_name_by_hash(cfg, [])

    pos_by_name: dict[str, np.ndarray] = {}
    for rec in base_mod.visual_body_units:
        ent = unit_by_id.get(rec.unit_id)
        if ent is None:
            continue
        for nd in read_unit_transform_info(ent.toc_data):
            bname = hash_to_name.get(nd.name_hash)
            if bname and bname not in pos_by_name:
                w = np.array(nd.world_mat16, dtype=np.float64).reshape(4, 4)
                pos_by_name[bname] = w[3, :3].copy()
    return pos_by_name


@dataclass
class ConnectedFkWarpContext:
    global_scale: float
    std_deform: dict[str, np.ndarray]   # skyrim_bone -> 4x4 rigid deform in scaled meter space
    boot_deform: dict[str, np.ndarray]  # skyrim_bone -> 4x4 rigid deform (upright high-heel ankle)
    rbf_ctrl_pts: np.ndarray            # (M, 3) posed Skyrim landmark positions
    rbf_weights: np.ndarray             # (M, 3) solved smooth C^inf warp weights
    rbf_sigma: float                    # Gaussian kernel radius in meters
    boot_ankle_shift: dict[str, np.ndarray]  # "l" / "r" -> 3D warp vector at ankle


def _build_skyrim_to_hd2_bone_transforms(
    skel: SkyrimSkeleton,
    hd2_pos: dict[str, np.ndarray],
) -> ConnectedFkWarpContext:
    """Build a 100% connected Forward-Kinematics DQS pose on the Skyrim skeleton (preserving all
    rest bone lengths so adjacent multi-weighted vertices NEVER tear/shear), paired with a smooth
    `C^inf` Gaussian RBF landmark warp that aligns shoulders, elbows, wrists, knuckles, hips, knees,
    and ankles cleanly onto the target HD2 base mod's skeleton!
    """
    def sky_p(name: str) -> np.ndarray:
        return skel.world_mats[name][:3, 3].astype(np.float64)

    z_neck_sky = float(sky_p("NPC Neck [Neck]")[2])
    z_foot_sky = 0.5 * float(sky_p("NPC L Foot [Lft ]")[2] + sky_p("NPC R Foot [Rft ]")[2])
    z_neck_hd2 = float(hd2_pos["neck"][2])
    z_foot_hd2 = 0.5 * float(hd2_pos["l_foot"][2] + hd2_pos["r_foot"][2])
    global_scale = (z_neck_hd2 - z_foot_hd2) / max(z_neck_sky - z_foot_sky, 10.0)

    # Scaled rest world matrices W_rest[b] in meters
    w_rest: dict[str, np.ndarray] = {}
    for nm, m in skel.world_mats.items():
        ms = m.astype(np.float64).copy()
        ms[:3, 3] *= global_scale
        w_rest[nm] = ms

    w_rest_inv: dict[str, np.ndarray] = {nm: np.linalg.inv(m) for nm, m in w_rest.items()}

    # Topological order of Skyrim bones (parent always before child)
    ordered_bones: list[str] = []
    visited: set[str] = set()

    def _visit(b: str) -> None:
        if b in visited or b not in w_rest:
            return
        p = skel.parent_names.get(b)
        if p and p in w_rest:
            _visit(p)
        visited.add(b)
        ordered_bones.append(b)

    for b in w_rest:
        _visit(b)

    l_local: dict[str, np.ndarray] = {}
    for b in ordered_bones:
        p = skel.parent_names.get(b)
        l_local[b] = (w_rest_inv[p] @ w_rest[b]) if (p and p in w_rest) else w_rest[b].copy()

    def _solve_fk_pose(upright_boots: bool) -> dict[str, np.ndarray]:
        w_posed: dict[str, np.ndarray] = {}
        # Root shift locks `NPC Neck [Neck]` onto `hd2_pos["neck"]` (X=0, Y, Z)
        neck_shift = hd2_pos["neck"] - w_rest["NPC Neck [Neck]"][:3, 3]
        neck_shift[0] = 0.0

        # Pre- store per-bone world-space delta rotations R_world_override[b] applied as we descend FK!
        # Because child bones compute `w_posed[parent] @ l_local[child]`, rotating a parent automatically
        # carries and rotates its entire downstream subtree rigidly with ZERO seam shear!
        def _propagate(cur_map: dict[str, np.ndarray], root_rot_bone: str, R_delta: np.ndarray) -> None:
            if root_rot_bone not in cur_map:
                return
            pivot = cur_map[root_rot_bone][:3, 3].copy()
            # Find all descendants of root_rot_bone (including itself)
            desc = {root_rot_bone}
            for cand in ordered_bones:
                p = skel.parent_names.get(cand)
                if p in desc:
                    desc.add(cand)
            for d_b in ordered_bones:
                if d_b in desc:
                    M = cur_map[d_b]
                    M_new = np.eye(4, dtype=np.float64)
                    M_new[:3, :3] = R_delta @ M[:3, :3]
                    M_new[:3, 3] = pivot + R_delta @ (M[:3, 3] - pivot)
                    cur_map[d_b] = M_new

        # Initialize posed = rest + neck_shift
        for b in ordered_bones:
            m = w_rest[b].copy()
            m[:3, 3] += neck_shift
            w_posed[b] = m

        # 1. Pose Left & Right Arms (Clavicle -> UpperArm -> Twist1/2 -> Forearm -> Twist1/2 -> Hand -> Fingers)
        for side_sk, s in (("L", "l"), ("R", "r")):
            b_ua = f"NPC {side_sk} UpperArm [{side_sk}Uar]"
            b_ut1 = f"NPC {side_sk} UpperarmTwist1 [{side_sk}Ut1]"
            b_ut2 = f"NPC {side_sk} UpperarmTwist2 [{side_sk}Ut2]"
            b_fa = f"NPC {side_sk} Forearm [{side_sk}Lar]"
            b_ft1 = f"NPC {side_sk} ForearmTwist1 [{side_sk}Lt1]"
            b_ft2 = f"NPC {side_sk} ForearmTwist2 [{side_sk}Lt2]"
            b_hd = f"NPC {side_sk} Hand [{side_sk}Hnd]"

            # 1a. Swing UpperArm to match HD2 `shoulder -> elbow` direction
            d_ua_cur = w_posed[b_fa][:3, 3] - w_posed[b_ua][:3, 3]
            d_ua_tgt = hd2_pos[f"{s}_elbow"] - hd2_pos[f"{s}_shoulder"]
            R_sh = _swing_rot(d_ua_cur, d_ua_tgt)
            _propagate(w_posed, b_ua, R_sh)

            # 1b. Swing Forearm at elbow to match HD2 `elbow -> hand` direction
            d_fa_cur = w_posed[b_hd][:3, 3] - w_posed[b_fa][:3, 3]
            d_fa_tgt = hd2_pos[f"{s}_hand"] - hd2_pos[f"{s}_elbow"]
            R_el_swing = _swing_rot(d_fa_cur, d_fa_tgt)
            _propagate(w_posed, b_fa, R_el_swing)

            # 1c. Align wrist pronation/supination roll around forearm axis using knuckle vector (Index1 - Pinky1),
            # distributing roll smoothly across ForearmTwist1 (35%), ForearmTwist2 (70%), and Hand (100%)!
            b_idx1 = f"NPC {side_sk} Finger10 [{side_sk}F10]"
            b_pnk1 = f"NPC {side_sk} Finger40 [{side_sk}F40]"
            b_mid1 = f"NPC {side_sk} Finger20 [{side_sk}F20]"
            u_fore = _norm(d_fa_tgt)
            k_cur = w_posed[b_idx1][:3, 3] - w_posed[b_pnk1][:3, 3]
            k_tgt = hd2_pos[f"{s}_index_finger1"] - hd2_pos[f"{s}_pinky_finger1"]
            k_cur_p = k_cur - np.dot(k_cur, u_fore) * u_fore
            k_tgt_p = k_tgt - np.dot(k_tgt, u_fore) * u_fore
            R_roll_full = _swing_rot(k_cur_p, k_tgt_p) if (np.linalg.norm(k_cur_p) > 1e-5 and np.linalg.norm(k_tgt_p) > 1e-5) else np.eye(3)

            # Apply progressive roll to twist bones (twist bones are leaf/sibling helpers under Forearm, NOT ancestors of Hand!)
            for b_tw, frac in ((b_ft1, 0.35), (b_ft2, 0.70)):
                if b_tw in w_posed:
                    R_tw = _slerp_rot(np.eye(3), R_roll_full, frac)
                    piv = w_posed[b_tw][:3, 3].copy()
                    w_posed[b_tw][:3, :3] = R_tw @ w_posed[b_tw][:3, :3]
                    w_posed[b_tw][:3, 3] = piv

            # Apply full roll + fine hand aim at Hand
            _propagate(w_posed, b_hd, R_roll_full)
            dh_cur = w_posed[b_mid1][:3, 3] - w_posed[b_hd][:3, 3]
            dh_tgt = hd2_pos[f"{s}_middle_finger1"] - hd2_pos[f"{s}_hand"]
            R_hd_fine = _swing_rot(dh_cur, dh_tgt)
            _propagate(w_posed, b_hd, R_hd_fine)

            # 1d. Finger phalanges (connected FK along each digit)
            for fi, fpref in enumerate(_FINGER_PREFIX):
                for ji in range(2):
                    sk_fn = f"NPC {side_sk} Finger{fi}{ji} [{side_sk}F{fi}{ji}]"
                    sk_nx = f"NPC {side_sk} Finger{fi}{ji + 1} [{side_sk}F{fi}{ji + 1}]"
                    hd_fn = f"{s}_{fpref}_finger{ji + 1}"
                    hd_nx = f"{s}_{fpref}_finger{ji + 2}"
                    if sk_fn in w_posed and sk_nx in w_posed and hd_fn in hd2_pos and hd_nx in hd2_pos:
                        vf_cur = w_posed[sk_nx][:3, 3] - w_posed[sk_fn][:3, 3]
                        vf_tgt = hd2_pos[hd_nx] - hd2_pos[hd_fn]
                        _propagate(w_posed, sk_fn, _swing_rot(vf_cur, vf_tgt))

        # 2. Pose Left & Right Legs (Thigh -> Calf -> Foot)
        for side_sk, s in (("L", "l"), ("R", "r")):
            b_th = f"NPC {side_sk} Thigh [{side_sk}Thg]"
            b_cf = f"NPC {side_sk} Calf [{side_sk}Clf]"
            b_ft = f"NPC {side_sk} Foot [{side_sk}ft ]"
            b_to = f"NPC {side_sk} Toe0 [{side_sk}Toe]"

            d_th_cur = w_posed[b_cf][:3, 3] - w_posed[b_th][:3, 3]
            d_th_tgt = hd2_pos[f"{s}_knee"] - hd2_pos[f"{s}_thigh"]
            _propagate(w_posed, b_th, _swing_rot(d_th_cur, d_th_tgt))

            d_cf_cur = w_posed[b_ft][:3, 3] - w_posed[b_cf][:3, 3]
            d_cf_tgt = hd2_pos[f"{s}_foot"] - hd2_pos[f"{s}_knee"]
            R_cf = _swing_rot(d_cf_cur, d_cf_tgt)
            _propagate(w_posed, b_cf, R_cf)

            if upright_boots:
                # Undo vertical pitch/roll on the high-heel boot foot below ankle so stiletto heel stays vertical,
                # keeping only horizontal toe yaw alignment!
                # First restore upright Z orientation below ankle, then yaw to match HD2 foot forward XY
                R_undo_tilt = R_cf.T
                _propagate(w_posed, b_ft, R_undo_tilt)
                df_cur_xy = np.array([w_posed[b_to][0, 3] - w_posed[b_ft][0, 3], w_posed[b_to][1, 3] - w_posed[b_ft][1, 3], 0.0])
                toe_hd = hd2_pos.get(f"{s}_toe", hd2_pos[f"{s}_ball"])
                df_tgt_xy = np.array([toe_hd[0] - hd2_pos[f"{s}_foot"][0], toe_hd[1] - hd2_pos[f"{s}_foot"][1], 0.0])
                if np.linalg.norm(df_cur_xy) > 1e-4 and np.linalg.norm(df_tgt_xy) > 1e-4:
                    _propagate(w_posed, b_ft, _swing_rot(df_cur_xy, df_tgt_xy))
            else:
                df_cur = w_posed[b_to][:3, 3] - w_posed[b_ft][:3, 3]
                df_tgt = hd2_pos[f"{s}_ball"] - hd2_pos[f"{s}_foot"]
                _propagate(w_posed, b_ft, _swing_rot(df_cur, df_tgt))

        return w_posed

    w_posed_std = _solve_fk_pose(upright_boots=False)
    w_posed_boot = _solve_fk_pose(upright_boots=True)

    std_deform = {b: (w_posed_std[b] @ w_rest_inv[b]) for b in ordered_bones}
    boot_deform = {b: (w_posed_boot[b] @ w_rest_inv[b]) for b in ordered_bones}

    # Build smooth C^inf Gaussian RBF warp from posed Skyrim joint landmarks -> exact HD2 joint landmarks!
    landmark_pairs = [
        ("NPC Neck [Neck]", "neck"),
        ("NPC Head [Head]", "head"),
        ("NPC Spine2 [Spn2]", "chest"),
        ("NPC Spine1 [Spn1]", "spine2"),
        ("NPC Pelvis [Pelv]", "hips"),
        ("NPC L Clavicle [LClv]", "l_clavicle"),
        ("NPC R Clavicle [RClv]", "r_clavicle"),
        ("NPC L UpperArm [LUar]", "l_shoulder"),
        ("NPC R UpperArm [RUar]", "r_shoulder"),
        ("NPC L Forearm [LLar]", "l_elbow"),
        ("NPC R Forearm [RLar]", "r_elbow"),
        ("NPC L Hand [LHnd]", "l_hand"),
        ("NPC R Hand [RHnd]", "r_hand"),
        ("NPC L Finger21 [LF21]", "l_middle_finger2"),
        ("NPC R Finger21 [RF21]", "r_middle_finger2"),
        ("NPC L Thigh [LThg]", "l_thigh"),
        ("NPC R Thigh [RThg]", "r_thigh"),
        ("NPC L Calf [LClf]", "l_knee"),
        ("NPC R Calf [RClf]", "r_knee"),
        ("NPC L Foot [Lft ]", "l_foot"),
        ("NPC R Foot [Rft ]", "r_foot"),
    ]
    ctrl_src = []
    ctrl_disp = []
    for sk_nm, hd_nm in landmark_pairs:
        if sk_nm in w_posed_std and hd_nm in hd2_pos:
            ps = w_posed_std[sk_nm][:3, 3]
            pt = hd2_pos[hd_nm]
            ctrl_src.append(ps)
            ctrl_disp.append(pt - ps)

    ctrl_pts = np.array(ctrl_src, dtype=np.float64)
    disp_pts = np.array(ctrl_disp, dtype=np.float64)
    sigma = 0.20  # 20 cm smooth Gaussian support radius (zero high-frequency folding!)
    diff_mat = ctrl_pts[:, None, :] - ctrl_pts[None, :, :]
    K = np.exp(-np.sum(diff_mat ** 2, axis=2) / (2.0 * sigma ** 2)) + 0.035 * np.eye(len(ctrl_pts))
    rbf_w = np.linalg.solve(K, disp_pts)

    boot_ankle_shift = {
        "l": hd2_pos["l_foot"] - w_posed_boot["NPC L Foot [Lft ]"][:3, 3],
        "r": hd2_pos["r_foot"] - w_posed_boot["NPC R Foot [Rft ]"][:3, 3],
    }

    return ConnectedFkWarpContext(
        global_scale=global_scale,
        std_deform=std_deform,
        boot_deform=boot_deform,
        rbf_ctrl_pts=ctrl_pts,
        rbf_weights=rbf_w,
        rbf_sigma=sigma,
        boot_ankle_shift=boot_ankle_shift,
    )


def _apply_rbf_warp(pts: np.ndarray, ctx: ConnectedFkWarpContext) -> np.ndarray:
    diff = pts.astype(np.float64)[:, None, :] - ctx.rbf_ctrl_pts[None, :, :]
    phi = np.exp(-np.sum(diff ** 2, axis=2) / (2.0 * ctx.rbf_sigma ** 2))
    return (pts.astype(np.float64) + phi @ ctx.rbf_weights).astype(np.float32)


def _resolve_skyrim_bone_to_hd2(
    bname: str,
    skel: SkyrimSkeleton,
    extra_parents: dict[str, str | None],
) -> str:
    if bname in SKYRIM_TO_HD2_BONE:
        return SKYRIM_TO_HD2_BONE[bname]
    cur: str | None = bname
    seen: set[str] = set()
    while cur and cur not in seen:
        seen.add(cur)
        if cur in SKYRIM_TO_HD2_BONE:
            return SKYRIM_TO_HD2_BONE[cur]
        if cur in skel.parent_names:
            cur = skel.parent_names[cur]
        else:
            cur = extra_parents.get(cur)
    return "hips"


def _find_nearest_skel_bone(bname: str, std_deform: dict[str, np.ndarray], skel: SkyrimSkeleton, extra_parents: dict[str, str | None]) -> str:
    if bname in std_deform:
        return bname
    # Handle strip-"NPC " aliases like "L Breast01" -> "NPC L Breast01" or walk parents
    if ("NPC " + bname) in std_deform:
        return "NPC " + bname
    cur: str | None = bname
    seen: set[str] = set()
    while cur and cur not in seen:
        seen.add(cur)
        if cur in std_deform:
            return cur
        if ("NPC " + cur) in std_deform:
            return "NPC " + cur
        if cur in skel.parent_names:
            cur = skel.parent_names[cur]
        else:
            cur = extra_parents.get(cur)
    low = bname.lower()
    if "breast" in low or "chest" in low:
        return "NPC Spine2 [Spn2]"
    return "NPC Pelvis [Pelv]"


def _deform_nif_shape_to_hd2(
    shape: NifShape,
    skel: SkyrimSkeleton,
    extra_parents: dict[str, str | None],
    ctx: ConnectedFkWarpContext,
    is_boot: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Pose a Skyrim `NifShape` into HD2 world meters via connected FK DQS + smooth C^inf RBF landmark warp."""
    verts_s = shape.vertices.astype(np.float64) * ctx.global_scale
    nrms_s = (
        shape.normals.astype(np.float64)
        if (shape.normals is not None and len(shape.normals) == len(verts_s))
        else np.tile(np.array([[0.0, 1.0, 0.0]]), (len(verts_s), 1))
    )
    n_v = len(verts_s)
    deform_dict = ctx.boot_deform if is_boot else ctx.std_deform

    if shape.bone_weights is None or shape.bone_indices is None or not shape.bone_names:
        M = deform_dict["NPC Pelvis [Pelv]"]
        posed_v = (verts_s @ M[:3, :3].T + M[:3, 3]).astype(np.float32)
        warped_v = _apply_rbf_warp(posed_v, ctx)
        return warped_v, np.full(n_v, REG_TORSO, dtype=np.int32)

    palette_skel = [_find_nearest_skel_bone(bn, deform_dict, skel, extra_parents) for bn in shape.bone_names]
    palette_hd2 = [_resolve_skyrim_bone_to_hd2(bn, skel, extra_parents) for bn in palette_skel]
    palette_reg = []
    for hbn in palette_hd2:
        if hbn.startswith("l_") and ("shoulder" in hbn or "elbow" in hbn or "hand" in hbn or "finger" in hbn):
            palette_reg.append(REG_L_ARM)
        elif hbn.startswith("r_") and ("shoulder" in hbn or "elbow" in hbn or "hand" in hbn or "finger" in hbn):
            palette_reg.append(REG_R_ARM)
        elif hbn.startswith("l_") and ("thigh" in hbn or "knee" in hbn or "foot" in hbn or "ball" in hbn):
            palette_reg.append(REG_L_LEG)
        elif hbn.startswith("r_") and ("thigh" in hbn or "knee" in hbn or "foot" in hbn or "ball" in hbn):
            palette_reg.append(REG_R_LEG)
        else:
            palette_reg.append(REG_TORSO)
    palette_reg_arr = np.array(palette_reg, dtype=np.int32)

    deform_mats = np.stack([deform_dict[bn] for bn in palette_skel], axis=0)
    b_idx = np.clip(shape.bone_indices.astype(np.int32), 0, len(palette_skel) - 1)
    b_w = shape.bone_weights.astype(np.float64).copy()

    # Clean stray Breast/Spine weight leakage ONLY on vertices clearly out along the free forearm/upperarm shaft
    # (`|X_sky| > 18.0` Skyrim units), where Outfit Studio auto-weight accidentally copied ribcage weights in A-pose!
    is_arm_pal = np.isin(palette_reg_arr, [REG_L_ARM, REG_R_ARM])
    is_torso_pal = (palette_reg_arr == REG_TORSO)
    arm_w_sum = np.sum(np.where(is_arm_pal[b_idx], b_w, 0.0), axis=1)
    scrub_mask = (np.abs(shape.vertices[:, 0]) > 18.0) & (arm_w_sum >= 0.30)
    if np.any(scrub_mask):
        for k in range(b_idx.shape[1]):
            kill = scrub_mask & is_torso_pal[b_idx[:, k]]
            b_w[kill, k] = 0.0

    w_sum = b_w.sum(axis=1, keepdims=True)
    unw = (w_sum[:, 0] < 1e-6)
    b_w = np.where(w_sum > 1e-6, b_w / np.maximum(w_sum, 1e-6), 0.0)
    if np.any(unw):
        b_w[unw, 0] = 1.0

    posed_v, _posed_n = _dqs_skin(verts_s, nrms_s, b_idx, b_w, deform_mats)

    reg_votes = np.zeros((n_v, 5), dtype=np.float64)
    for k in range(b_idx.shape[1]):
        np.add.at(reg_votes, (np.arange(n_v), palette_reg_arr[b_idx[:, k]]), b_w[:, k])
    regs = np.argmax(reg_votes, axis=1).astype(np.int32)

    if is_boot:
        # On boots, blend smoothly from rigid ankle shift below Z=0.14m to full RBF warp above Z=0.22m
        # so stiletto heels stay 100% straight and distortion-free!
        rbf_v = _apply_rbf_warp(posed_v, ctx)
        rigid_v = posed_v.copy().astype(np.float32)
        left_m = posed_v[:, 0] <= 0.0
        rigid_v[left_m] += ctx.boot_ankle_shift["l"].astype(np.float32)
        rigid_v[~left_m] += ctx.boot_ankle_shift["r"].astype(np.float32)
        t_b = np.clip((posed_v[:, 2] - 0.13) / 0.10, 0.0, 1.0).astype(np.float32)[:, None]
        warped_v = (1.0 - t_b) * rigid_v + t_b * rbf_v
    else:
        warped_v = _apply_rbf_warp(posed_v, ctx)

    return warped_v.astype(np.float32), regs


def _extract_shape_head_and_phys_hints(
    shape: NifShape,
    skel: SkyrimSkeleton,
    extra_parents: dict[str, str | None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-vertex Skyrim `(head_w, chest_w, phys_tag)` hints so Blender weight transfer
    preserves rigid head accessories (masks/ears/glasses) and loose SMP cloth/tape/sleeve/tail parts
    instead of gluing them onto nearby neck/chest/thigh skin!

    `phys_tag` codes:
      0 = standard body-hugging garment
      1 = loose jacket/coat/cloak torso hem
      2 = loose jacket puffy sleeve
      3 = hanging front jacket tape/strap/ribbon
      4 = tail chain
      5 = hip dress/skirt flap
      6 = rigid breast-mounted mechanical attachment / nipple cover (preserve rigid 3D shape!)
      7 = rigid pelvis/body-embedded attachment (preserve rigid 3D shape, never anti-clip eject!)
      8 = rigid back/pelvis-mounted wing accessory (preserve rigid 3D shape, seat flush onto rear body, bind to hips/chest)
    """
    n_v = len(shape.vertices)
    head_w = np.zeros(n_v, dtype=np.float32)
    chest_w = np.zeros(n_v, dtype=np.float32)
    phys_tag = np.zeros(n_v, dtype=np.int32)
    wing_re = re.compile(r"(?:^|[^a-z])wings?(?:[^a-z]|$)")
    low_shape = (shape.name or "").lower()
    if wing_re.search(low_shape):
        phys_tag[:] = 8
        return head_w, chest_w, phys_tag
    if shape.bone_weights is None or shape.bone_indices is None or not shape.bone_names:
        return head_w, chest_w, phys_tag

    b_idx = np.clip(shape.bone_indices.astype(np.int32), 0, len(shape.bone_names) - 1)
    b_w = shape.bone_weights.astype(np.float32)

    pal_hd2 = [_resolve_skyrim_bone_to_hd2(bn, skel, extra_parents) for bn in shape.bone_names]

    # Whole-shape rigid mechanical attachment detection: shapes exclusively rigged to breast/nipple
    # bones (e.g. `L Breast03` / `R Breast03` / `*BreastToy*`), embedded pelvic toy bones, or
    # back/pelvis-mounted wings must translate rigidly onto their target anchor instead of being
    # sheared, left floating, or distorted by per-vertex cage fitting and anti-clip!
    low_bones = [bn.lower() for bn in shape.bone_names]
    all_breast_rigid = bool(low_bones) and all(
        ("breast" in lb or "nipple" in lb or "pastie" in lb) and ("jacket" not in lb)
        for lb in low_bones
    )
    all_pelvis_rigid = bool(low_bones) and all(
        any(k in lb for k in ("analtoy", "pussytoy", "pelvictoy", "plug"))
        for lb in low_bones
    )
    is_wing_bones = bool(low_bones) and any(wing_re.search(lb) for lb in low_bones)
    if all_breast_rigid:
        phys_tag[:] = 6
        chest_w[:] = 1.0
        return head_w, chest_w, phys_tag
    if all_pelvis_rigid:
        phys_tag[:] = 7
        return head_w, chest_w, phys_tag
    if is_wing_bones:
        phys_tag[:] = 8
        return head_w, chest_w, phys_tag

    pal_tag = []
    for bn in shape.bone_names:
        low = bn.lower()
        if bn in SKYRIM_TO_HD2_BONE or bn in skel.world_mats:
            pal_tag.append(0)
        elif "tail" in low:
            pal_tag.append(4)
        elif any(k in low for k in ("tape", "strap", "ribbon", "jacketbreast")):
            pal_tag.append(3)
        elif "sleeve" in low:
            pal_tag.append(2)
        elif any(k in low for k in ("jacket", "coat", "cloak", "cape")):
            pal_tag.append(1)
        elif any(k in low for k in ("hipdress", "skirt", "dress")):
            pal_tag.append(5)
        else:
            pal_tag.append(0)

    is_head_pal = np.array([h == "head" for h in pal_hd2], dtype=bool)
    is_chest_pal = np.array([h in ("chest", "spine2", "spine1", "neck") for h in pal_hd2], dtype=bool)
    pal_tag_arr = np.array(pal_tag, dtype=np.int32)

    for k in range(b_idx.shape[1]):
        idx_k = b_idx[:, k]
        w_k = b_w[:, k]
        head_w += np.where(is_head_pal[idx_k], w_k, 0.0)
        chest_w += np.where(is_chest_pal[idx_k], w_k, 0.0)

    # Tag each vertex with its dominant custom SMP bone category (custom weight >= 0.15 so loose
    # jacket/sleeve vertices blended with Spine2/UpperArm still preserve their loose drape tag!)
    tag_votes = np.zeros((n_v, 6), dtype=np.float32)
    for k in range(b_idx.shape[1]):
        np.add.at(tag_votes, (np.arange(n_v), pal_tag_arr[b_idx[:, k]]), b_w[:, k])
    best_custom = np.argmax(tag_votes[:, 1:], axis=1) + 1
    best_custom_w = np.max(tag_votes[:, 1:], axis=1)
    phys_tag = np.where(best_custom_w >= 0.15, best_custom, 0).astype(np.int32)

    return np.clip(head_w, 0.0, 1.0), np.clip(chest_w, 0.0, 1.0), phys_tag


def _group_spare_unit_slots(spare_units: list[UnitSlotRecord], visual_units: list[UnitSlotRecord]) -> tuple[list[list[dict[str, Any]]], dict[str, int]]:
    """Group spare hidden armor Units into usable slot targets (`Any` singletons + `(Slim, Stocky)` pairs)."""
    # Pick best full-skeleton template Unit IDs for Slim, Stocky, and Any
    slim_vis = [u for u in visual_units if u.body_type == "Slim"]
    stocky_vis = [u for u in visual_units if u.body_type == "Stocky"]
    any_vis = [u for u in visual_units if u.body_type == "Any"]
    best_slim = max(slim_vis, key=lambda u: u.total_bones, default=max(visual_units, key=lambda u: u.total_bones))
    best_stocky = max(stocky_vis, key=lambda u: u.total_bones, default=best_slim)
    best_any = max(any_vis, key=lambda u: u.total_bones, default=best_stocky)

    template_units = {
        "slim": best_slim.unit_id,
        "stocky": best_stocky.unit_id,
        "any": best_any.unit_id,
    }

    # Group Slim+Stocky pairs by (slot, piece_type), plus Any singletons
    by_pair: dict[tuple[str, str], dict[str, UnitSlotRecord]] = {}
    any_slots: list[UnitSlotRecord] = []
    for u in spare_units:
        if u.body_type == "Any":
            any_slots.append(u)
        elif u.body_type in ("Slim", "Stocky"):
            by_pair.setdefault((u.slot, u.piece_type), {})[u.body_type] = u

    slot_groups: list[list[dict[str, Any]]] = []
    # Prefer paired Torso/Hip/Shoulder Armor slots first, then Any Limb Armor slots
    preferred_order = ["Torso", "Hip", "RightShoulder", "LeftShoulder"]
    paired_items = sorted(
        by_pair.items(),
        key=lambda kv: (preferred_order.index(kv[0][0]) if kv[0][0] in preferred_order else 99, kv[0][0], kv[0][1]),
    )
    for (_s, _p), d in paired_items:
        if "Slim" in d and "Stocky" in d:
            slot_groups.append([
                {"unit_id": f"0x{d['Slim'].unit_hex}", "template_key": "slim", "slot": d["Slim"].slot},
                {"unit_id": f"0x{d['Stocky'].unit_hex}", "template_key": "stocky", "slot": d["Stocky"].slot},
            ])
    for u in any_slots:
        slot_groups.append([
            {"unit_id": f"0x{u.unit_hex}", "template_key": "any", "slot": u.slot},
        ])

    return slot_groups, template_units


def _compile_outfit_materials_to_hd2(
    cfg: ProjectConfig,
    vfs: Mo2Vfs,
    skel: SkyrimSkeleton,
    extra_world: dict[str, np.ndarray],
    extra_parents: dict[str, str | None],
    outfit_nifs_and_shapes: list[tuple[str, list[NifShape]]],
    work_dir: Path,
    warnings: list[str],
    decoder: TextureDecoder | None = None,
) -> tuple[dict[int, str], dict[str, int], list[PatchEntryPayload], int]:
    """Compile Skyrim outfit DDS textures into genuine HD2 Stingray Material + Texture entries via `hd2mod vpk2patch`."""
    tex_cache = work_dir / "_tex_cache"
    model_folder = sanitize_mat_name(cfg.name)
    mat_compiler = MaterialCompiler(
        cfg=cfg,
        vfs=vfs,
        model_folder=model_folder,
        cache_dir=tex_cache,
        decoder=decoder,
    )
    all_shapes = [s for _, shs in outfit_nifs_and_shapes for s in shs]
    mat_compiler.predecode_shapes(all_shapes)

    compiled_materials: list[CompiledMaterial] = []
    seen_cm_names: set[str] = set()
    dummy_tagged_shapes: list[tuple[NifShape, str, bool]] = []
    shape_to_mat_name: dict[int, str] = {}

    # `hd2mod vpk2patch` validates that every required ValveBiped chain bone carries skinned
    # vertices near its real spatial joint position; seed the first dummy shape with one tiny
    # triangle anchored at each core Skyrim bone's world coordinate, and 1 triangle for the rest.
    core_bones = [
        "NPC Pelvis [Pelv]",
        "NPC Spine [Spn0]",
        "NPC Spine1 [Spn1]",
        "NPC Spine2 [Spn2]",
        "NPC Neck [Neck]",
        "NPC Head [Head]",
        "NPC L Clavicle [LClv]",
        "NPC L UpperArm [LUar]",
        "NPC L Forearm [LLar]",
        "NPC L Hand [LHnd]",
        "NPC R Clavicle [RClv]",
        "NPC R UpperArm [RUar]",
        "NPC R Forearm [RLar]",
        "NPC R Hand [RHnd]",
        "NPC L Thigh [LThg]",
        "NPC L Calf [LClf]",
        "NPC L Foot [Lft ]",
        "NPC L Toe0 [LToe]",
        "NPC R Thigh [RThg]",
        "NPC R Calf [RClf]",
        "NPC R Foot [Rft ]",
        "NPC R Toe0 [RToe]",
    ]
    core_bones = [b for b in core_bones if b in skel.world_mats] or ["NPC Pelvis [Pelv]"]

    def _make_skeleton_carrier_shape(mat_name: str) -> NifShape:
        verts_l, nrms_l, uvs_l, tris_l, bi_l, bw_l = [], [], [], [], [], []
        tri_off = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]], dtype=np.float64)
        for bi, bname in enumerate(core_bones):
            origin = skel.world_mats[bname][:3, 3] if bname in skel.world_mats else np.array([0.0, 0.0, 60.0])
            verts_l.append(origin[None, :] + tri_off)
            nrms_l.append(np.array([[0.0, -1.0, 0.0]] * 3, dtype=np.float64))
            uvs_l.append(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64))
            base_v = bi * 3
            tris_l.append(np.array([[base_v, base_v + 1, base_v + 2]], dtype=np.int32))
            bi_arr = np.zeros((3, 4), dtype=np.int32)
            bi_arr[:, 0] = bi
            bi_l.append(bi_arr)
            bw_l.append(np.array([[1.0, 0.0, 0.0, 0.0]] * 3, dtype=np.float32))
        return NifShape(
            name=mat_name,
            source_nif="dummy",
            vertices=np.vstack(verts_l),
            normals=np.vstack(nrms_l),
            uvs=np.vstack(uvs_l),
            triangles=np.vstack(tris_l),
            colors=None,
            bone_names=list(core_bones),
            bone_indices=np.vstack(bi_l),
            bone_weights=np.vstack(bw_l),
            shader=NifShader(),
        )

    dummy_verts = np.array([[0.0, 0.0, 60.0], [1.0, 0.0, 60.0], [0.0, 1.0, 60.0]], dtype=np.float64)
    dummy_nrms = np.array([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    dummy_uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    dummy_tris = np.array([[0, 1, 2]], dtype=np.int32)
    dummy_bi = np.zeros((3, 4), dtype=np.int32)
    dummy_bw = np.array([[1.0, 0.0, 0.0, 0.0]] * 3, dtype=np.float32)

    for part_label, shapes in outfit_nifs_and_shapes:
        role = f"outfit_{_strip_weight_suffix_local(part_label)}"
        for s in shapes:
            cmat = mat_compiler.compile_shape_material(s, role)
            shape_to_mat_name[id(s)] = cmat.name
            if cmat.name not in seen_cm_names:
                is_first = not seen_cm_names
                seen_cm_names.add(cmat.name)
                compiled_materials.append(cmat)
                if is_first:
                    dummy_sh = _make_skeleton_carrier_shape(cmat.name)
                else:
                    dummy_sh = NifShape(
                        name=cmat.name,
                        source_nif="dummy",
                        vertices=dummy_verts,
                        normals=dummy_nrms,
                        uvs=dummy_uvs,
                        triangles=dummy_tris,
                        colors=None,
                        bone_names=["NPC Pelvis [Pelv]"],
                        bone_indices=dummy_bi,
                        bone_weights=dummy_bw,
                        shader=NifShader(),
                    )
                dummy_tagged_shapes.append((dummy_sh, cmat.name, False))

    # Build minimal carrier VPK so `hd2mod vpk2patch` invokes SourceMaterialConverter on every unique outfit material
    bones, retargeted_parts, _bone_map = build_source_rig_and_retarget(
        shapes=dummy_tagged_shapes,
        skel=skel,
        cfg=cfg.rig,
    )
    mat_vpk_dir = work_dir / "_outfit_mat_vpk"
    mat_vpk_dir.mkdir(parents=True, exist_ok=True)
    model_stem = "models/survivors/survivor_namvet"
    internal_mdl_name = "survivors/survivor_namvet.mdl"
    material_dir = f"models/{model_folder}"
    mdl_bytes, vvd_bytes, vtx_bytes = compile_source_model(
        model_internal_name=internal_mdl_name,
        material_folder=material_dir,
        bones=bones,
        parts=retargeted_parts,
        materials=compiled_materials,
    )
    vpk_files: dict[str, bytes] = {
        f"{model_stem}.mdl": mdl_bytes,
        f"{model_stem}.vvd": vvd_bytes,
        f"{model_stem}.dx90.vtx": vtx_bytes,
    }
    for cm in compiled_materials:
        vpk_files[f"materials/{material_dir}/{cm.name}.vmt"] = cm.vmt_text.encode("utf-8")
        for tstem, tbytes in cm.textures.items():
            vpk_files[f"materials/{material_dir}/{tstem}.vtf"] = tbytes

    vpk_path = mat_vpk_dir / f"{model_folder}_outfit_mats.vpk"
    write_vpk(vpk_path, vpk_files)

    # Run vpk2patch with deterministic namespace so outfit Material/Texture IDs never collide with base mod!
    cfg_mat = ProjectConfig.from_dict(cfg.to_dict())
    cfg_mat.hd2.auto_import = False
    cfg_mat.hd2.embed_physbones = False
    cfg_mat.hd2.vpk2patch_extra_args = list(cfg.hd2.vpk2patch_extra_args) + ["--id-namespace", f"{cfg.name}_skyrim_outfit"]
    hd2_res = run_vpk2patch(cfg_mat, vpk_path, mat_vpk_dir)
    if not hd2_res.ok or hd2_res.patch_file is None:
        raise RuntimeError(f"Failed to compile outfit materials via vpk2patch: {hd2_res.logs}")

    vpk_mod_dir = hd2_res.patch_file.parent
    sec_json_path = vpk_mod_dir / "sections.json"
    mat_patch_1 = vpk_mod_dir / "9ba626afa44a3aa3.patch_1"
    if not sec_json_path.is_file() or not mat_patch_1.is_file():
        raise FileNotFoundError(f"vpk2patch did not produce sections.json / patch_1 in {vpk_mod_dir}")

    sec_doc = json.loads(sec_json_path.read_text(encoding="utf-8"))
    mat_name_to_id: dict[str, int] = {}
    for u_item in sec_doc.get("units", []):
        for sec in u_item.get("sections", []):
            src_m = str(sec.get("sourceMaterial") or "").strip()
            mid_hex = str(sec.get("materialId") or "").strip()
            if src_m and mid_hex:
                mat_name_to_id[src_m] = int(mid_hex, 16)

    _, _, mat_entries = parse_patch_toc(mat_patch_1)
    emissive_by_mid: dict[int, tuple[tuple[float, float, float], float]] = {}
    translucent_by_mid: dict[int, dict[str, object]] = {}
    for cm in compiled_materials:
        mid = mat_name_to_id.get(cm.name)
        if mid is None:
            continue
        if cm.translucent_spec is not None:
            translucent_by_mid[mid] = cm.translucent_spec
        elif cm.emissive_intensity > 0.0 and cm.emissive_color is not None:
            emissive_by_mid[mid] = (cm.emissive_color, cm.emissive_intensity)

    texconv_exe = Path(cfg.paths.hd2_manager_root) / "third_party" / "hd2sdk" / "deps" / "texconv.exe"
    game_data_dir = Path(cfg.paths.hd2_game_data) if cfg.paths.hd2_game_data else None
    asset_entries: list[PatchEntryPayload] = []
    extra_tex_entries: list[PatchEntryPayload] = []
    emissive_patched = 0
    translucent_patched = 0
    custom_results = build_hd2_custom_materials_batch_with_gpu(
        translucent_by_mid,
        texconv_exe=texconv_exe if texconv_exe.is_file() else None,
        cache_dir=tex_cache,
        game_data_dir=game_data_dir if (game_data_dir and game_data_dir.is_dir()) else None,
    )
    for e in mat_entries:
        if e.type_id == TYPE_UNIT:
            continue
        if e.type_id == TYPE_MATERIAL and e.file_id in custom_results:
            new_mat_toc, new_mat_gpu, new_tex_list = custom_results[e.file_id]
            translucent_patched += 1
            e = PatchEntryPayload(
                file_id=e.file_id,
                type_id=TYPE_MATERIAL,
                toc_data=new_mat_toc,
                stream_data=b"",
                gpu_data=new_mat_gpu,
                unk1=e.unk1,
                unk2=e.unk2,
                unk3=e.unk3 or 16,
                unk4=e.unk4 or 64,
            )
            for new_tex_id, new_tex_toc, new_tex_gpu in new_tex_list:
                extra_tex_entries.append(PatchEntryPayload(
                    file_id=new_tex_id,
                    type_id=TYPE_TEXTURE,
                    toc_data=new_tex_toc,
                    stream_data=b"",
                    gpu_data=new_tex_gpu,
                ))
        elif e.type_id == TYPE_MATERIAL and e.file_id in emissive_by_mid:
            ec, ei = emissive_by_mid[e.file_id]
            new_toc, ok_p = patch_hd2_material_emissive(e.toc_data, ec, ei)
            if ok_p:
                emissive_patched += 1
                e = PatchEntryPayload(
                    file_id=e.file_id,
                    type_id=e.type_id,
                    toc_data=new_toc,
                    stream_data=e.stream_data,
                    gpu_data=e.gpu_data,
                    unk1=e.unk1,
                    unk2=e.unk2,
                    unk3=e.unk3,
                    unk4=e.unk4,
                )
        asset_entries.append(e)
    asset_entries.extend(extra_tex_entries)
    return shape_to_mat_name, mat_name_to_id, asset_entries, emissive_patched


def _strip_weight_suffix_local(stem: str) -> str:
    low = stem.lower()
    return low[:-2] if (low.endswith("_1") or low.endswith("_0")) else low


def _export_ias_for_merged_base_mod(
    cfg: ProjectConfig,
    armor_code: str,
    unit_entries_by_hex: dict[str, PatchEntryPayload],
    material_patch_entries: list[PatchEntryPayload],
    hdr_prefix: bytes,
    out_dir: Path,
    work_dir: Path,
    preview_png: Path | None,
    helmet_hexes: set[str] | None = None,
    base_skin_hexes: set[str] | None = None,
    unit_roles: dict[str, str] | None = None,
    min_sole_z: float = 0.0,
    has_boots: bool = False,
    depth_adjusted_knees: set[str] | None = None,
    rigid_attach_capsules: dict[str, list[dict[str, Any]]] | None = None,
) -> tuple[IasExportResult, bool, int]:
    """Export IAS dual-package (`*_patch.zip` + `*.hd2irpack.zip`) for an HD2-base-mod + Skyrim-outfit build."""
    res = IasExportResult(ok=False, armor_code=armor_code)
    armor = resolve_ias_armor(cfg, armor_code)
    res.body_archive = armor.body_archive
    res.helmet_archive = armor.helmet_archive

    # Create temporary patch containing one visual unit to generate clean IAS point dummy
    vis_entry = next(e for e in unit_entries_by_hex.values() if len(e.gpu_data) > 5000)
    tmp_p = work_dir / "_ias_point_seed.patch_0"
    write_patch_triad(tmp_p, hdr_prefix, [vis_entry])
    hidden_toc, hidden_gpu = _make_hidden_dummy_unit(cfg, tmp_p, vis_entry.file_id, ias_point=True)

    source_block_63, _src_names, hash_to_src_idx = _load_ias_source_table_63(cfg)

    used_custom_rig = False
    jiggle_bone_names: list[str] = []
    ias_unit_map = dict(unit_entries_by_hex)

    if cfg.rig.ias_custom_skeleton:
        from .hd2_base_ias_rig import build_base_mod_ias_custom_rig, upgrade_merged_units_to_ias_custom_rig
        custom_rig = build_base_mod_ias_custom_rig(
            cfg=cfg,
            source_block_63=source_block_63,
            source_names_63=_src_names,
            min_sole_z=min_sole_z,
            has_boots=has_boots,
        )
        ias_unit_map, upg_logs = upgrade_merged_units_to_ias_custom_rig(
            unit_entries_by_hex=ias_unit_map,
            helmet_hexes=helmet_hexes or set(),
            rig=custom_rig,
            source_names_63=_src_names,
            base_skin_hexes=base_skin_hexes,
            unit_roles=unit_roles,
            depth_adjusted_knees=depth_adjusted_knees,
            shoulder_weight_fix=cfg.rig.shoulder_weight_fix,
            knee_joint_refit=cfg.rig.knee_joint_refit,
            shoulder_twist_reweight=cfg.rig.shoulder_twist_reweight,
            rigid_attach_capsules=rigid_attach_capsules,
        )
        res.logs.extend(upg_logs)
        jiggle_bone_names = list(custom_rig.jiggle_bone_names)
        used_custom_rig = True

    hash_to_name = _load_bone_name_by_hash(cfg, jiggle_bone_names)
    jiggle_hashes = {murmur32_hd2(n) for n in jiggle_bone_names}
    protected_bone_hashes = set(hash_to_src_idx.keys()) | jiggle_hashes

    project_id = hashlib.md5(f"skyrim2hd2_base|{cfg.name}|{armor.code}".encode("utf-8")).hexdigest()
    safe_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in cfg.name).strip("_") or "skyrim_ias"
    safe_armor = "".join(c if (c.isalnum() or c in "_-") else "_" for c in armor.code).strip("_")

    staging_root = out_dir if cfg.hd2.keep_unpacked else work_dir
    ias_patch_dir = staging_root / f"{safe_name}_{safe_armor}_ias_patch"
    ias_patch_dir.mkdir(parents=True, exist_ok=True)
    res.ias_patch_dir = ias_patch_dir

    irpack_files: dict[str, bytes] = {}
    members_meta: list[dict[str, Any]] = []

    def process_domain(domain: str, archive_hex: str, equip_hex: str, slots_map: dict[str, list[str]]) -> None:
        archive_hex = archive_hex.lower()
        equip_hex = equip_hex.lower()
        patch_entries: list[PatchEntryPayload] = []
        iso_unit_lines: list[str] = []
        iso_profile_lines: list[str] = []
        rig_profiles: list[tuple[int, int, list[RigTargetSpec]]] = []
        member_paths: list[str] = []
        extra_unit_ids: list[int] = []
        # source hex -> (published hex, slot) for Units that carry a real rig (difference manifest input)
        toggle_published: dict[str, tuple[str, str]] = {}

        known_src_hexes = {u.lower() for ul in slots_map.values() for u in ul}
        all_closure_units = _load_ias_stock_closure_units(cfg, domain, archive_hex, equip_hex)
        extra_hide_units = [u for u in all_closure_units if u not in known_src_hexes]
        full_slots_map: dict[str, list[str]] = {k: [u.lower() for u in ul] for k, ul in slots_map.items()}
        if extra_hide_units:
            full_slots_map["_VanillaExtraHide"] = extra_hide_units

        used_ids: set[int] = set()
        for _s_name, u_hexes in full_slots_map.items():
            for u_h in u_hexes:
                used_ids.add(int(u_h, 16))
                cand_e = ias_unit_map.get(u_h.lower())
                if cand_e is None or len(cand_e.gpu_data) <= 2000:
                    used_ids.add(_ias_sdk_point_unit_id(project_id, archive_hex, u_h))

        valid_ias_slots = {"Head", "Torso", "Hips", "LeftLeg", "RightLeg", "LeftArm", "RightArm"}

        for slot_name, vanilla_unit_hexes in full_slots_map.items():
            clean_slot = "Head" if domain == "helmet" else (slot_name if slot_name in valid_ias_slots else "Torso")
            for idx_u, src_hex in enumerate(vanilla_unit_hexes):
                cand_e = ias_unit_map.get(src_hex.lower())
                is_visual = cand_e is not None and len(cand_e.gpu_data) > 2000

                if is_visual and cand_e is not None:
                    pub_int = _stable_u64(f"{project_id}|{archive_hex}|{slot_name}|{src_hex}|{idx_u}")
                    while pub_int in used_ids or pub_int == 0:
                        pub_int = (pub_int + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
                    used_ids.add(pub_int)
                else:
                    pub_int = _ias_sdk_point_unit_id(project_id, archive_hex, src_hex)

                pub_hex = f"{pub_int:016x}"
                extra_unit_ids.append(pub_int)
                iso_unit_lines.append(f"unit=0x{src_hex.upper()},0x{pub_hex.upper()}")
                res.published_units[f"{domain}:{slot_name}:{src_hex}"] = pub_hex

                if is_visual and cand_e is not None:
                    norm_toc = _normalize_ias_unit_topology(
                        cand_e.toc_data,
                        unique_mesh_tag=f"ias_{pub_hex}",
                        protected_hashes=protected_bone_hashes,
                        prefer_head=(domain == "helmet" or clean_slot == "Head"),
                    )
                    patch_entries.append(PatchEntryPayload(
                        file_id=pub_int,
                        type_id=TYPE_UNIT,
                        toc_data=norm_toc,
                        stream_data=cand_e.stream_data,
                        gpu_data=cand_e.gpu_data,
                        unk1=cand_e.unk1,
                        unk2=cand_e.unk2,
                        unk3=cand_e.unk3,
                        unk4=cand_e.unk4,
                    ))
                    unit_nodes = read_unit_transform_info(norm_toc)
                    targets, palette_slots = _build_profile_targets_from_unit(
                        unit_nodes, hash_to_src_idx, hash_to_name, jiggle_hashes,
                    )
                    rig_profiles.append((pub_int, palette_slots, targets))
                    iso_profile_lines.append(f"rig_profile=0x{pub_hex.upper()}")
                    toggle_published[src_hex.lower()] = (pub_hex, clean_slot)

                    if cfg.rig.export_jigglebones and jiggle_hashes:
                        phys_bytes = build_hd2phys_bytes(
                            unit_id=pub_int,
                            palette_slots=palette_slots,
                            targets=targets,
                            stiffness=max(1.0, min(12.0, cfg.rig.jiggle_stiffness / 45.0)),
                            drag=max(0.03, min(0.50, cfg.rig.jiggle_damping / 80.0)),
                            limit_angle_deg=cfg.rig.jiggle_pitch_limit,
                            include_body_colliders=bool(cfg.rig.ias_body_colliders),
                            slot_name=clean_slot,
                            breast_stiffness=cfg.rig.breast_physics_stiffness,
                            breast_drag=cfg.rig.breast_physics_damping,
                            breast_gravity=cfg.rig.breast_physics_gravity,
                            breast_limit_deg=cfg.rig.breast_physics_limit_deg,
                            breast_radius=cfg.rig.breast_physics_radius,
                        )
                        if phys_bytes is not None:
                            phys_rel = f"HD2IndependentRig/{project_id}.{archive_hex}.{clean_slot}.{pub_hex}.hd2phys"
                            irpack_files[phys_rel] = phys_bytes
                            member_paths.append(phys_rel)
                            res.physics_files.append(phys_rel)
                else:
                    patch_entries.append(PatchEntryPayload(
                        file_id=pub_int,
                        type_id=TYPE_UNIT,
                        toc_data=hidden_toc,
                        gpu_data=hidden_gpu,
                    ))

        # Plan the difference toggles before writing the patch: each `off` route targets a rig-less
        # SDK point Unit that must be declared in the patch + Stingray package, or `convert2` fails
        # with "IAS 路由在模型中找不到对应部件".
        free_parts = plan_free_parts(
            cfg.outfit.toggleable_parts,
            toggle_published,
            labels_by_source=unit_roles or {},
        )
        appended = append_free_point_units(
            project_id, archive_hex, patch_entries, extra_unit_ids,
            hidden_toc, hidden_gpu, free_parts,
        )
        if appended:
            res.logs.append(
                f"IAS {domain}: declared {len(appended)} rig-less point Unit(s) for difference toggles."
            )

        vanilla_assets = _fetch_vanilla_archive_assets(cfg, archive_hex)
        pkg_bytes = build_stingray_package_bytes(vanilla_assets, extra_unit_ids)
        patch_entries.insert(0, PatchEntryPayload(
            file_id=int(archive_hex, 16),
            type_id=TYPE_PACKAGE,
            toc_data=pkg_bytes,
        ))
        out_patch = ias_patch_dir / f"{archive_hex}.patch_0"
        write_patch_triad(out_patch, hdr_prefix, patch_entries)

        rig_bytes = build_rigbin_bytes(source_block_63, rig_profiles)
        rig_rel = f"HD2IndependentRig/{project_id}.{archive_hex}.rigbin"
        irpack_files[rig_rel] = rig_bytes
        member_paths.append(rig_rel)

        iso_id = _ias_isolation_id(project_id, archive_hex)
        iso_lines = (
            [
                "isolation_version=1",
                f"isolation_id={iso_id}",
                f"domain={domain}",
                f"archive=0x{archive_hex.upper()}",
                f"equipment=0x{equip_hex.upper()}",
            ]
            + sorted(iso_unit_lines)
            + sorted(iso_profile_lines)
        )
        iso_rel = f"HD2IndependentRig/{iso_id}.isolation.ini"
        irpack_files[iso_rel] = ("\n".join(iso_lines) + "\n").encode("utf-8")
        member_paths.append(iso_rel)

        # `hd2free_*.difference.ini`: in-game detach switches for `outfit.toggleable_parts`
        diff_body = build_difference_manifest(
            project_id=project_id,
            archive_hex=archive_hex,
            equip_hex=equip_hex,
            domain=domain,
            parts=free_parts,
        )
        if diff_body:
            diff_rel = difference_manifest_path(free_manifest_id(project_id, archive_hex, domain))
            irpack_files[diff_rel] = diff_body.encode("utf-8")
            member_paths.append(diff_rel)
            res.logs.append(
                f"Wrote IAS {domain} difference manifest: {diff_rel} "
                f"({len(free_parts)} toggle(s): {', '.join(p.display_name for p in free_parts)})"
            )

        members_meta.append({
            "archive": archive_hex,
            "project": project_id,
            "files": [
                {"path": mp, "sha256": hashlib.sha256(irpack_files[mp]).hexdigest()}
                for mp in sorted(member_paths)
            ],
        })

    process_domain("body", armor.body_archive, armor.body_equipment, armor.body_slots)
    process_domain("helmet", armor.helmet_archive, armor.helmet_equipment, armor.helmet_slots)

    # Write combined `9ba626afa44a3aa3.patch_0` (base mod materials + Skyrim outfit materials)
    dst_mat = ias_patch_dir / "9ba626afa44a3aa3.patch_0"
    write_patch_triad(dst_mat, hdr_prefix, material_patch_entries)

    fmt = resolve_ias_output_format(cfg)
    zip_dir = work_dir if (fmt == "v2" and not cfg.hd2.keep_unpacked) else out_dir
    zip_dir.mkdir(parents=True, exist_ok=True)

    if cfg.hd2.package_as_zip:
        patch_zip = zip_dir / f"{safe_name}_{safe_armor}_patch.zip"
        package_patch_dir_to_zip(
            patch_dir=ias_patch_dir,
            output_zip=patch_zip,
            mod_name=f"{cfg.name} (IAS {armor.code})",
            description=f"SkyrimToHD2 ({cfg.body.base_hd2_mod} body + Skyrim outfit) IAS patch package.",
            guid_seed=f"{cfg.name}.{armor.code}.ias_patch",
            preview_png=preview_png,
        )
        res.ias_patch_zip_path = patch_zip

    from datetime import datetime, timezone
    mod_group = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "id": hashlib.md5(f"group|{project_id}".encode()).hexdigest(),
        "members": members_meta,
        "name": f"{cfg.name} ({armor.code})",
        "schema": "HD2RuntimeGroup1",
    }
    mod_group_bytes = (json.dumps(mod_group, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    irpack_path = zip_dir / f"{safe_name}_{safe_armor}.hd2irpack.zip"
    write_irpack_archive(irpack_path, mod_group_bytes, irpack_files, cfg, preview_png)
    res.irpack_zip_path = irpack_path

    val = validate_irpack_with_ias_dll(cfg, irpack_path, ias_patch_dir=ias_patch_dir)
    res.validation = val
    res.ok = bool(val.get("ok") or val.get("skipped"))
    if res.ok and not val.get("skipped"):
        res.logs.append(
            f"IAS C++ DLL & Assembly validation PASSED: profiles={val.get('profiles')}, "
            f"physics={(val.get('status') or {}).get('physics_configs')}, "
            f"live_frame_ok={val.get('live_frame_retarget_ok')}"
        )
    elif val.get("skipped"):
        res.logs.append(f"IAS C++ DLL validation skipped: {val.get('reason')}")
    else:
        res.logs.append(f"IAS C++ DLL validation FAILED: {val.get('error')}")

    if fmt in ("v2", "both"):
        if res.ias_patch_zip_path is None or res.irpack_zip_path is None:
            res.ok = False
            res.logs.append("IAS 2.0 packaging skipped: the 1.x patch/irpack ZIP pair was not produced.")
        else:
            ias2_path = out_dir / f"{safe_name}_{safe_armor}_ias2.zip"
            conv = convert_to_ias2_package(cfg, res.ias_patch_zip_path, res.irpack_zip_path, ias2_path)
            res.ias2_validation = conv
            if conv.get("ok"):
                res.ias2_zip_path = ias2_path
                res.logs.append(f"Compiled IAS 2.0 single package: {ias2_path}")
            else:
                res.ok = False
                res.logs.append(f"IAS 2.0 convert2/inspect2 FAILED: {conv.get('error')}")
    return res, used_custom_rig, len(jiggle_bone_names)


def _read_unit_customization_strs(toc: bytes) -> tuple[str, str, str]:
    """Read `(body_type, slot, piece_type)` directly from Unit TOC CustomizationInfo without spawning `hd2mod.exe`."""
    if len(toc) < 0x50:
        return ("", "", "")
    c_off = struct.unpack_from("<I", toc, 0x4C)[0]
    if c_off <= 0 or c_off + 28 > len(toc):
        return ("", "", "")
    try:
        pos = c_off + 24
        parts: list[str] = []
        for idx_f in range(4):
            if pos + 4 > len(toc):
                break
            ln = struct.unpack_from("<I", toc, pos)[0]
            pos += 4
            if ln > 256 or pos + ln > len(toc):
                break
            s_val = toc[pos : pos + ln].replace(b"\x00", b"").decode("utf-8", errors="ignore")
            parts.append(s_val)
            pos += ln
            if idx_f < 3:
                pos += 12
        if len(parts) >= 4:
            return (parts[0], parts[1], parts[3])
    except Exception:
        pass
    return ("", "", "")


def _extract_lod0_from_unit_entries(entries: list[PatchEntryPayload]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Fast pure-binary LOD0 mesh reader directly from `PatchEntryPayload` list (skips `hd2mod` & `hd2unit`)."""
    vis_units = [e for e in entries if e.type_id == TYPE_UNIT and len(e.gpu_data) > 2000]
    stocky_slots: set[tuple[str, str]] = set()
    cust_by_id: dict[int, tuple[str, str, str]] = {}
    for e in vis_units:
        bt, sl, pt = _read_unit_customization_strs(e.toc_data)
        cust_by_id[e.file_id] = (bt, sl, pt)
        if "Stocky" in bt:
            stocky_slots.add((sl, pt))
    skip_slim_ids = {
        e.file_id for e in vis_units
        if "Slim" in cust_by_id[e.file_id][0] and (cust_by_id[e.file_id][1], cust_by_id[e.file_id][2]) in stocky_slots
    }

    fmt_sizes = {0: 4, 1: 8, 2: 12, 3: 16, 4: 4, 24: 16, 28: 4, 29: 4, 30: 4, 33: 4, 35: 8}
    out: list[tuple[str, np.ndarray, np.ndarray]] = []
    for e in vis_units:
        if e.file_id in skip_slim_ids:
            continue
        toc = e.toc_data
        if len(toc) < 0x68:
            continue
        nodes = read_unit_transform_info(toc)
        if not nodes:
            continue
        ver = struct.unpack_from("<I", toc, 0x2C)[0]
        st_info_off = struct.unpack_from("<I", toc, 0x5C)[0]
        mi_base = struct.unpack_from("<I", toc, 0x64)[0]
        if st_info_off == 0 or mi_base == 0 or st_info_off + 4 > len(toc) or mi_base + 4 > len(toc):
            continue
        n_streams = struct.unpack_from("<I", toc, st_info_off)[0]
        streams_meta: list[tuple[int, int, int, int, int, int]] = []
        for si_s in range(n_streams):
            s_rel = struct.unpack_from("<I", toc, st_info_off + 4 + si_s * 4)[0]
            sat = st_info_off + s_rel
            n_comp = struct.unpack_from("<Q", toc, sat + 328)[0]
            n_verts, stride = struct.unpack_from("<II", toc, sat + 352)
            n_idx, idx_type = struct.unpack_from("<II", toc, sat + 392)
            v_off_b, _v_sz, i_off_b, _i_sz = struct.unpack_from("<IIII", toc, sat + 416)
            pos_off = -1
            cur_b = 0
            for ci in range(n_comp):
                kind, fmt, cidx, _ = struct.unpack_from("<IIIQ", toc, sat + 8 + 20 * ci)
                eff_fmt = (fmt + 4) if (ver in (1, 10800436, 10800437) and fmt > 16) else fmt
                size = fmt_sizes.get(eff_fmt)
                if size is None:
                    # Unknown component width: the cursor cannot be advanced safely, so the
                    # position offset of this stream is unusable.
                    pos_off = -1
                    break
                if kind == 0 and cidx == 0:
                    pos_off = cur_b
                cur_b += size
            streams_meta.append((n_verts, stride, n_idx, idx_type, v_off_b, i_off_b, pos_off))

        n_meshes = struct.unpack_from("<I", toc, mi_base)[0]
        for mi in range(n_meshes):
            rel = struct.unpack_from("<I", toc, mi_base + 4 + mi * 4)[0]
            moff = mi_base + rel
            tr_idx = struct.unpack_from("<I", toc, moff + 48)[0]
            lod_idx = struct.unpack_from("<i", toc, moff + 56)[0]
            st_idx = struct.unpack_from("<I", toc, moff + 60)[0]
            num_sec = struct.unpack_from("<I", toc, moff + 120)[0]
            sec_off = moff + struct.unpack_from("<I", toc, moff + 124)[0]
            if lod_idx != 0 or st_idx >= len(streams_meta) or tr_idx >= len(nodes):
                continue
            n_verts, stride, n_idx, idx_type, v_off_b, i_off_b, pos_off = streams_meta[st_idx]
            if pos_off < 0 or n_verts == 0 or n_idx == 0:
                continue
            raw = np.frombuffer(e.gpu_data, dtype=np.uint8, count=n_verts * stride, offset=v_off_b).reshape(n_verts, stride)
            xyz = raw[:, pos_off : pos_off + 12].copy().view(np.float32).reshape(n_verts, 3)
            wmat = np.array(nodes[tr_idx].world_mat16, dtype=np.float64).reshape(4, 4)
            pts_w = (xyz @ wmat[:3, :3] + wmat[3, :3]).astype(np.float32)

            idx_dtype = np.uint32 if idx_type == 1 else np.uint16
            ibuf = np.frombuffer(e.gpu_data, dtype=idx_dtype, count=n_idx, offset=i_off_b).astype(np.int32)
            sec_tris = []
            for si in range(num_sec):
                so = sec_off + si * 24
                v_off, _n_v, i_off, n_i = struct.unpack_from("<IIII", toc, so + 4)
                if n_i >= 3:
                    nt = n_i // 3
                    sec_tris.append(ibuf[i_off : i_off + nt * 3].reshape(nt, 3) + int(v_off))
            if sec_tris:
                out.append((f"0x{e.file_id:016x}", pts_w, np.vstack(sec_tris)))
    return out


def extract_world_lod0_meshes_from_patch(
    cfg: ProjectConfig,
    patch_file: Path,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Read back LOD0 visual meshes from any HD2 `.patch_0`, transformed into world character space via `TransformInfo`."""
    _, _, entries = parse_patch_toc(patch_file.resolve())
    return _extract_lod0_from_unit_entries(entries)


def _plan_cross_armor_retarget(
    cfg: ProjectConfig,
    base_mod: ResolvedHd2BaseMod,
    target_armor_code: str,
    spare_slot_groups: list[list[dict[str, Any]]],
) -> dict[str, Any]:
    """Map base HD2 mod visual/helmet/spare units onto a different target vanilla HD2 armor."""
    target_armor = resolve_ias_armor(cfg, target_armor_code)
    # slot_name -> list[(hex_id, profile_str)] straight from the catalog (1.x or 2.0 metadata)
    t_slots_meta: dict[str, list[tuple[str, str]]] = get_armor_slots_metadata(cfg, target_armor.code)
    if not t_slots_meta:
        raise ValueError(f"Target armor {target_armor.code!r} has no slot metadata in the IAS catalog")

    src_to_dst: dict[str, list[str]] = {}
    used_dst: set[str] = set()

    # 1. Helmet units
    head_targets = [h for h, _p in t_slots_meta.get("Head", [])]
    if base_mod.helmet_units and head_targets:
        src_to_dst[base_mod.helmet_units[0].unit_hex.lower()] = [head_targets[0]]
        used_dst.add(head_targets[0])

    # 2. Visual body units
    for v_rec in base_mod.visual_body_units:
        norm_slot = "Hips" if v_rec.slot == "Hip" else v_rec.slot
        cands = t_slots_meta.get(norm_slot, [])
        if not cands:
            continue
        matched: list[str] = []
        if v_rec.body_type in ("Slim", "Stocky"):
            matched = [h for h, prof in cands if prof == v_rec.body_type]
            if not matched:
                matched = [h for h, prof in cands if prof == "Shared"]
        else:
            matched = [h for h, _prof in cands]
        if matched:
            src_to_dst.setdefault(v_rec.unit_hex.lower(), []).extend(matched)
            used_dst.update(matched)

    # 3. Remaining unmapped active target slots become target spare groups (paired vs singleton)
    target_paired: list[tuple[str, list[str]]] = []
    target_single: list[tuple[str, list[str]]] = []
    pref_order = ["Torso_Armor", "Hips", "LeftLeg", "RightLeg", "Torso", "LeftArm", "RightArm"]
    ordered_slots = sorted(
        t_slots_meta.keys(),
        key=lambda k: (pref_order.index(k) if k in pref_order else 99, k),
    )
    for s_nm in ordered_slots:
        if s_nm == "Head":
            continue
        rem = [h for h, _p in t_slots_meta[s_nm] if h not in used_dst]
        if not rem:
            continue
        if len(rem) >= 2:
            target_paired.append((s_nm, rem[:2]))
        else:
            target_single.append((s_nm, rem[:1]))

    src_paired = [g for g in spare_slot_groups if len(g) >= 2]
    src_single = [g for g in spare_slot_groups if len(g) == 1]

    chosen_src_groups: list[list[dict[str, Any]]] = []
    chosen_dst_groups: list[tuple[str, list[str]]] = []

    for sg, dg in zip(src_paired, target_paired):
        chosen_src_groups.append(sg[:2])
        chosen_dst_groups.append(dg)
    for sg, dg in zip(src_single, target_single):
        chosen_src_groups.append(sg[:1])
        chosen_dst_groups.append(dg)

    # Fallback if target had extra singletons or pairs without exact cardinality match
    if not chosen_src_groups:
        raise RuntimeError(f"No compatible spare slots when retargeting {base_mod.display_name} -> {target_armor.code}")

    for sg, (_s_nm, d_hexes) in zip(chosen_src_groups, chosen_dst_groups):
        for s_item, d_hex in zip(sg, d_hexes):
            s_hex = str(s_item["unit_id"]).lower().removeprefix("0x")
            src_to_dst.setdefault(s_hex, []).append(d_hex)
            used_dst.add(d_hex)

    body_closure = _load_ias_stock_closure_units(cfg, "body", target_armor.body_archive, target_armor.body_equipment)
    helmet_closure = _load_ias_stock_closure_units(cfg, "helmet", target_armor.helmet_archive, target_armor.helmet_equipment)
    extra_dummy_hexes = [h for h in (body_closure + helmet_closure) if h.lower() not in used_dst]

    return {
        "target_armor": target_armor,
        "src_to_dst": src_to_dst,
        "active_src_groups": chosen_src_groups,
        "active_dst_groups": chosen_dst_groups,
        "extra_dummy_hexes": extra_dummy_hexes,
    }


def _plan_extra_armor_retarget(
    cfg: ProjectConfig,
    base_mod: ResolvedHd2BaseMod,
    primary_plan: dict[str, Any],
    extra_armor_code: str,
    spare_slot_groups: list[list[dict[str, Any]]],
) -> dict[str, Any]:
    """Map the SAME base-mod source Units onto a second vanilla armor's slot closure.

    Runs the standard cross-armor planner for the extra armor, then keeps only the source Units
    that are active in the primary plan (the ones that actually carry the fitted outfit parts),
    so one merged native `9ba626afa44a3aa3.patch_0` replaces both armors with the identical
    appearance. Everything else in the extra armor's closure becomes a hidden dummy.
    """
    primary_armor = primary_plan["target_armor"]
    extra_armor = resolve_ias_armor(cfg, extra_armor_code)
    if extra_armor.code.upper() == primary_armor.code.upper():
        raise ValueError(f"Extra native armor {extra_armor.code!r} duplicates the primary armor")
    full_plan = _plan_cross_armor_retarget(cfg, base_mod, extra_armor.code, spare_slot_groups)
    extra_armor = full_plan["target_armor"]

    primary_src = {str(k).lower() for k in primary_plan["src_to_dst"].keys()}
    src_to_dst: dict[str, list[str]] = {}
    used_dst: set[str] = set()
    for src_h, dst_list in full_plan["src_to_dst"].items():
        sl = str(src_h).lower()
        if sl not in primary_src:
            continue
        dsts = [str(d).lower() for d in dst_list]
        if not dsts:
            continue
        src_to_dst[sl] = dsts
        used_dst.update(dsts)

    warnings: list[str] = []
    missing_src = sorted(primary_src - set(src_to_dst))
    if missing_src:
        warnings.append(
            f"Extra native armor {extra_armor.code}: {len(missing_src)} active source unit(s) have no matching "
            f"slot (e.g. {missing_src[:3]}); those outfit parts stay un-replaced on this armor."
        )

    # Hide the whole extra closure except the Units actually replaced for this armor.
    full_used_dst = {str(d).lower() for dl in full_plan["src_to_dst"].values() for d in dl}
    closure = list(full_plan["extra_dummy_hexes"]) + sorted(full_used_dst - {h.lower() for h in full_plan["extra_dummy_hexes"]})
    extra_dummy_hexes = [h for h in closure if h.lower() not in used_dst]

    return {
        "target_armor": extra_armor,
        "src_to_dst": src_to_dst,
        "extra_dummy_hexes": extra_dummy_hexes,
        "warnings": warnings,
    }


def _bucket_outfit_parts_smart(
    outfit_part_shapes: list[tuple[str, list[NifShape], bool]],
    slot_groups: list[list[dict[str, Any]]],
) -> list[list[tuple[str, list[NifShape], bool]]]:
    """Assign outfit parts to spare slot groups, isolating Tail and loose Jacket parts when bucketing."""
    n_grp = len(slot_groups)
    if len(outfit_part_shapes) <= n_grp:
        return [[p] for p in outfit_part_shapes]

    tail_parts = [p for p in outfit_part_shapes if "tail" in p[0].lower()]
    jacket_parts = [
        p for p in outfit_part_shapes
        if p not in tail_parts and any(k in p[0].lower() for k in ("jacket", "coat", "cloak", "cape", "mantle", "hoodie", "cardigan", "parka", "poncho", "robe"))
    ]
    other_parts = [p for p in outfit_part_shapes if p not in tail_parts and p not in jacket_parts]

    buckets: list[list[tuple[str, list[NifShape], bool]]] = [[] for _ in range(n_grp)]
    used_indices: set[int] = set()

    if jacket_parts and n_grp >= 2:
        buckets[0].extend(jacket_parts)
        used_indices.add(0)

    if tail_parts:
        # Prefer a singleton slot group for Tail so paired slots hold body/armor parts, or slot 1 if none
        tail_idx = next((i for i, g in enumerate(slot_groups) if i not in used_indices and len(g) == 1), None)
        if tail_idx is None:
            tail_idx = next((i for i in range(n_grp) if i not in used_indices), n_grp - 1)
        buckets[tail_idx].extend(tail_parts)
        used_indices.add(tail_idx)

    free_indices = [i for i in range(n_grp) if i not in used_indices]
    if not free_indices:
        free_indices = [n_grp - 1]
    for idx_o, item_o in enumerate(other_parts):
        buckets[free_indices[min(idx_o, len(free_indices) - 1)]].append(item_o)

    return [b for b in buckets if b]


def _load_skyrim_reference_shapes(
    cfg: ProjectConfig,
    skel: SkyrimSkeleton,
    body_bs: Any,
    ref_vfs: Mo2Vfs,
    body_nifs: dict[str, Path],
    body_slidersets: dict[str, Any],
    diff_cache: DiffCache,
    morphed_sets_log: list[dict[str, Any]],
) -> list[NifShape]:
    """Load the Skyrim 3BA/Erin reference body (+ hands/feet) used as the cross-body fit cage."""
    sky_ref_shapes: list[NifShape] = []
    for role in ("body", "hands", "feet"):
        p = body_nifs.get(role)
        if not p or not p.is_file():
            continue
        ss = body_slidersets.get(role)
        nf: NifFile | None = None
        if ss is not None and body_bs is not None:
            nf, st_b = build_morphed_sliderset(ss, body_bs, cfg.body.weight, ref_vfs, diff_cache)
            if nf is not None:
                morphed_sets_log.append({
                    "role": f"ref_body:{role}",
                    "sliderset": ss.name,
                    "preset": body_bs.name,
                    "weight": cfg.body.weight,
                    **st_b,
                })
        if nf is None:
            nf = read_nif(p)
        for s in nf.shapes:
            if len(s.vertices) > 0 and len(s.triangles) > 0:
                align_shape_to_skeleton(s, skel)
                sky_ref_shapes.append(s)
    return sky_ref_shapes


def _load_and_morph_outfit_nifs(
    cfg: ProjectConfig,
    vfs: Mo2Vfs,
    outfit_bs: Any,
    diff_cache: DiffCache,
    morphed_sets_log: list[dict[str, Any]],
) -> tuple[list[tuple[str, NifFile, bool]], bool]:
    """Discover and BodySlide-morph the Skyrim outfit NIFs; returns `(loaded, has_boots)`."""
    from .pipeline import _strip_weight_suffix

    outfit_parts = vfs.discover_outfit_nifs()
    outfit_slidersets = find_outfit_slidersets(Path(cfg.outfit.mod_dir), preferred_zaps=cfg.outfit.zap_sliders) if cfg.outfit.mod_dir else []
    outfit_ss_by_key: dict[str, SliderSetDef] = {}
    for ss in outfit_slidersets:
        outfit_ss_by_key[ss.output_file.lower()] = ss
        outfit_ss_by_key[Path(ss.source_file).stem.lower()] = ss

    outfit_nifs_loaded: list[tuple[str, NifFile, bool]] = []
    has_boots = False
    for op in outfit_parts:
        matched_ss = outfit_ss_by_key.get(_strip_weight_suffix(op.label)) or outfit_ss_by_key.get(op.label.lower())
        nf_o: NifFile | None = None
        if matched_ss is not None and outfit_bs is not None:
            nf_o, st_o = build_morphed_sliderset(
                matched_ss, outfit_bs, cfg.outfit.weight, vfs, diff_cache,
                extra_zaps=cfg.outfit.zap_sliders,
            )
            if nf_o is not None:
                morphed_sets_log.append({
                    "role": f"outfit:{op.label}",
                    "sliderset": matched_ss.name,
                    "preset": outfit_bs.name,
                    "weight": cfg.outfit.weight,
                    **st_o,
                })
        if nf_o is None:
            nf_o = read_nif(op.path)
        is_boot_part = any(37 in s.body_partitions for s in nf_o.shapes) or any(
            kw in op.label.lower() for kw in ("boot", "shoe", "heel", "sandal", "footwear")
        )
        if is_boot_part:
            has_boots = True
        outfit_nifs_loaded.append((op.label, nf_o, is_boot_part))
    return outfit_nifs_loaded, has_boots


def _filter_outfit_shapes(
    cfg: ProjectConfig,
    vfs: Mo2Vfs,
    skel: SkyrimSkeleton,
    outfit_nifs_loaded: list[tuple[str, NifFile, bool]],
    tex_decoder: TextureDecoder,
    morphed_sets_log: list[dict[str, Any]],
    hd2_logs: list[str],
) -> tuple[list[tuple[str, list[NifShape], bool]], list[NifShape], list[NifShape]]:
    """Filter outfit shapes, apply colour/texture variants, dedupe coplanar overlays.

    Returns `(outfit_part_shapes, boot_foot_ref_shapes, hand_skin_shapes)` where the second holds
    the embedded arched high-heel feet (`feetShape`) captured as the exact 3D shoe-last reference,
    and the third holds the outfit's embedded bare hands. Those hands stay inside their outfit group
    (so they are posed and fitted with the glove that was authored around them) purely so the
    Blender worker can find and drop them: the base body supplies the hands, and the worker also
    lifts the glove's hand region onto that base skin (see `blender_worker._lift_glove_off_hand`).
    """
    excl_shapes = [x.lower() for x in cfg.outfit.exclude_shapes]
    outfit_part_shapes: list[tuple[str, list[NifShape], bool]] = []
    boot_foot_ref_shapes: list[NifShape] = []
    hand_skin_shapes: list[NifShape] = []
    for label, nf, is_boot_part in outfit_nifs_loaded:
        kept_s: list[NifShape] = []
        for s in nf.shapes:
            if len(s.vertices) == 0 or len(s.triangles) == 0:
                continue
            if any(ex in s.name.lower() for ex in excl_shapes):
                continue
            if is_smp_mover_shape(s):
                # HDT-SMP collision proxy: invisible in Skyrim, must never reach HD2 (see body_cull).
                hd2_logs.append(f"[{label}] skipped HDT-SMP collision proxy {s.name}")
                continue
            if is_hand_skin_shape(s):
                # Glove NIFs ship the Skyrim 3BA hands (`FemaleHands_1.dds`, slot 33). Exporting this
                # copy next to the HD2 base body's own hands leaves two differently shaped hands in
                # the same glove ("two hands on one wrist"). Flag it so the worker strips it from the
                # Unit it writes.
                align_shape_to_skeleton(s, skel)
                hand_skin_shapes.append(s)
                kept_s.append(s)
                hd2_logs.append(
                    f"[{label}] embedded hand skin shape {s.name} "
                    f"({len(s.vertices)}v/{len(s.triangles)}t) flagged as embedded hand skin — not exported"
                )
                continue
            if is_body_skin_shape(s):
                # If boots embed a high-heel arched foot (`feetShape`, slot 37), capture it as the
                # exact 3D shoe-last reference so Blender poses the HD2 base mod's own native bare
                # feet into the peep-toe / open-heel / lace-up boot openings without deleting feet!
                if is_boot_part and not any(k in s.name.lower() for k in ("vagina", "anus", "clit", "pussy")):
                    align_shape_to_skeleton(s, skel)
                    boot_foot_ref_shapes.append(s)
                continue
            swap_note = apply_outfit_texture_selection(s, label, cfg, vfs)
            if swap_note:
                morphed_sets_log.append({"role": f"texture:{label}", "note": swap_note})
            align_shape_to_skeleton(s, skel)
            n_sm = smooth_armpit_weight_cliffs(s, skel)
            if n_sm > 0:
                hd2_logs.append(f"Smoothed torso<->arm armpit weight cliff on {label}:{s.name} ({n_sm} vertices)")
            kept_s.append(s)
        if kept_s:
            kept_s, dedup_logs = deduplicate_coplanar_overlays_and_glass_sheaths(kept_s)
            for dl in dedup_logs:
                hd2_logs.append(f"[{label}] {dl}")
            if kept_s:
                def _load_sheer_diff(rel_p: str) -> np.ndarray | None:
                    rp = vfs.resolve(rel_p)
                    if rp is None or not rp.is_file():
                        return None
                    try:
                        return tex_decoder.decode(rp, linear=False)
                    except Exception:
                        return None

                kept_s, sheer_logs = split_sheer_uniform_islands(kept_s, _load_sheer_diff)
                for sl in sheer_logs:
                    hd2_logs.append(f"[{label}] {sl}")
                kept_s, net_logs = extract_translucent_patterned_net_shells(kept_s, _load_sheer_diff)
                for nl in net_logs:
                    hd2_logs.append(f"[{label}] {nl}")
            if kept_s:
                outfit_part_shapes.append((label, kept_s, is_boot_part))

    if not outfit_part_shapes:
        raise RuntimeError("No Skyrim outfit shapes remained after filtering.")
    return outfit_part_shapes, boot_foot_ref_shapes, hand_skin_shapes


@dataclass
class _OutfitPayloadStage:
    """Result of packing every bucketed outfit group into the Blender worker npz payload."""

    npz_payload: dict[str, np.ndarray] = field(default_factory=dict)
    outfit_group_specs: list[dict[str, Any]] = field(default_factory=list)
    parts_report: list[dict[str, Any]] = field(default_factory=list)
    boot_max_z: float = 0.0
    boot_shared_z_shift: float | None = None


def _build_outfit_group_payload(
    *,
    bucketed_parts: list[list[tuple[str, list[NifShape], bool]]],
    active_slot_groups: list[Any],
    sky_verts: np.ndarray,
    sky_faces: np.ndarray,
    sky_regs: np.ndarray,
    shape_to_mat_name: dict[int, str],
    mat_name_to_id: dict[str, int],
    base_sole_z: float,
    skel: SkyrimSkeleton,
    extra_parents: dict[str, str],
    fk_ctx: Any,
    boot_foot_ref_shapes: list[NifShape],
    hand_skin_shapes: list[NifShape] | None = None,
) -> _OutfitPayloadStage:
    """Deform every bucketed outfit group into HD2 space and pack the npz arrays the worker consumes."""
    from .pipeline import _strip_weight_suffix

    stage = _OutfitPayloadStage()
    npz_payload: dict[str, np.ndarray] = {
        "sky_verts": sky_verts,
        "sky_faces": sky_faces,
        "sky_regs": sky_regs,
    }
    outfit_group_specs: list[dict[str, Any]] = []
    parts_report: list[dict[str, Any]] = []
    boot_max_z = 0.0
    boot_shared_z_shift: float | None = None

    hand_skin_ids = {id(s) for s in (hand_skin_shapes or [])}

    for gi, bucket in enumerate(bucketed_parts):
        gv_list, gf_list, guv_list, greg_list, gmi_list = [], [], [], [], []
        ghw_list, gcw_list, gpt_list, gbv_list, ghl_list = [], [], [], [], []
        g_mat_ids: list[int] = []
        g_mat_map: dict[int, int] = {}
        vc = 0
        grp_is_boot = any(b_flag for _, _, b_flag in bucket)
        grp_names = []

        for label, shs, is_boot_part in bucket:
            grp_names.append(_strip_weight_suffix(label))
            sh_boot_flags = [
                bool(
                    is_boot_part
                    and len(s.vertices) > 0
                    and float(s.vertices[:, 2].min()) < 25.0
                    and not any(k in s.name.lower() for k in ("knee", "thigh", "knife", "holster", "garter", "stocking"))
                )
                for s in shs
            ]
            deformed_part = [
                _deform_nif_shape_to_hd2(s, skel, extra_parents, fk_ctx, is_boot=sb_flag)
                for s, sb_flag in zip(shs, sh_boot_flags)
            ]
            part_z_shift = 0.0
            if any(sh_boot_flags) and deformed_part:
                # Compute ONE shared sole floor shift across actual foot-bearing boot shapes
                part_min_z = min(
                    float(pv_i[:, 2].min())
                    for (pv_i, _), sb_flag in zip(deformed_part, sh_boot_flags)
                    if sb_flag
                )
                part_z_shift = base_sole_z - part_min_z
                if boot_shared_z_shift is None:
                    boot_shared_z_shift = part_z_shift

            for s, (pv, pr), sb_flag in zip(shs, deformed_part, sh_boot_flags):
                if sb_flag:
                    pv[:, 2] += part_z_shift
                    boot_max_z = max(boot_max_z, float(pv[:, 2].max()))

                m_key = shape_to_mat_name.get(id(s), "")
                mid_u64 = mat_name_to_id.get(m_key)
                if mid_u64 is None:
                    # Hand-last shapes carry no compiled material (their faces are dropped later);
                    # any existing id keeps the per-group material table non-empty.
                    mid_u64 = next(iter(mat_name_to_id.values()), 0)
                if mid_u64 not in g_mat_map:
                    g_mat_map[mid_u64] = len(g_mat_ids)
                    g_mat_ids.append(mid_u64)
                local_mi = g_mat_map[mid_u64]

                s_hw, s_cw, s_pt = _extract_shape_head_and_phys_hints(s, skel, extra_parents)

                gv_list.append(pv)
                gf_list.append(s.triangles.astype(np.int32) + vc)
                guv_list.append(s.uvs.astype(np.float32))
                greg_list.append(pr)
                gmi_list.append(np.full(len(s.triangles), local_mi, dtype=np.int32))
                ghw_list.append(s_hw)
                gcw_list.append(s_cw)
                gpt_list.append(s_pt)
                gbv_list.append(np.full(len(pv), 1 if sb_flag else 0, dtype=np.uint8))
                ghl_list.append(np.full(len(pv), 1 if id(s) in hand_skin_ids else 0, dtype=np.uint8))
                vc += len(pv)

                if id(s) not in hand_skin_ids:
                    # Embedded hand skin never reaches the exported Unit, so it is not a part.
                    parts_report.append({
                        "part": label,
                        "shape": s.name,
                        "material": m_key,
                        "verts": int(len(pv)),
                        "tris": int(len(s.triangles)),
                        "is_boot": sb_flag,
                    })

        gv = np.vstack(gv_list)
        gf = np.vstack(gf_list)
        guv = np.vstack(guv_list)
        greg = np.concatenate(greg_list)
        gmi = np.concatenate(gmi_list)
        ghw = np.concatenate(ghw_list)
        gcw = np.concatenate(gcw_list)
        gpt = np.concatenate(gpt_list)
        gbv = np.concatenate(gbv_list)
        ghl = np.concatenate(ghl_list) if ghl_list else np.zeros(len(gv), dtype=np.uint8)

        # Dominant region (used to pick clean donor weight-transfer object; mixed left+right uses -1 = full body)
        uniq_regs = set(int(x) for x in np.unique(greg))
        dom_reg = next(iter(uniq_regs)) if len(uniq_regs) == 1 else -1

        pref = f"g{gi}_"
        npz_payload[pref + "verts"] = gv
        npz_payload[pref + "faces"] = gf
        npz_payload[pref + "uvs"] = guv
        npz_payload[pref + "regs"] = greg
        npz_payload[pref + "mat_idx"] = gmi
        npz_payload[pref + "head_w"] = ghw
        npz_payload[pref + "chest_w"] = gcw
        npz_payload[pref + "phys_tag"] = gpt
        npz_payload[pref + "is_boot_v"] = gbv
        if np.any(ghl):
            npz_payload[pref + "is_hand_skin_v"] = ghl

        grp_name_joined = "+".join(grp_names)
        low_gn = grp_name_joined.lower()
        grp_is_loose = any(
            k in low_gn for k in ("jacket", "coat", "cloak", "cape", "mantle", "hoodie", "cardigan", "parka", "poncho", "robe")
        )
        outfit_group_specs.append({
            "name": grp_name_joined,
            "mat_ids_u64": [str(x) for x in g_mat_ids],
            "is_boot": grp_is_boot,
            "is_loose_garment": grp_is_loose,
            "dominant_region": dom_reg,
            "targets": active_slot_groups[gi],
            "has_hand_skin": bool(np.any(ghl)),
        })

    # Pose embedded arched boot-foot reference (`feetShape`, if present) in exact lockstep with boots!
    if boot_foot_ref_shapes and boot_shared_z_shift is not None:
        bf_v_list, bf_f_list = [], []
        bfc = 0
        for bfs in boot_foot_ref_shapes:
            bpv, _ = _deform_nif_shape_to_hd2(bfs, skel, extra_parents, fk_ctx, is_boot=True)
            bpv[:, 2] += boot_shared_z_shift
            bf_v_list.append(bpv)
            bf_f_list.append(bfs.triangles.astype(np.int32) + bfc)
            bfc += len(bpv)
        npz_payload["boot_foot_verts"] = np.vstack(bf_v_list)
        npz_payload["boot_foot_faces"] = np.vstack(bf_f_list)

    stage.npz_payload = npz_payload
    stage.outfit_group_specs = outfit_group_specs
    stage.parts_report = parts_report
    stage.boot_max_z = boot_max_z
    stage.boot_shared_z_shift = boot_shared_z_shift
    return stage


@dataclass
class _RouteBBuild:
    """Mutable state of one route-B (existing HD2 body + Skyrim outfit) build."""

    cfg: ProjectConfig
    out_dir: Path
    work_dir: Path
    warnings: list[str] = field(default_factory=list)
    hd2_logs: list[str] = field(default_factory=list)
    morphed_sets_log: list[dict[str, Any]] = field(default_factory=list)

    blender_exe: Path | None = None
    base_mod: Any = None
    effective_armor: str = ""
    is_cross_armor: bool = False

    vfs: Any = None
    skel: Any = None
    body_bs: Any = None
    outfit_bs: Any = None
    sky_ref_shapes: list[Any] = field(default_factory=list)
    outfit_nifs_loaded: list[Any] = field(default_factory=list)
    has_boots: bool = False
    extra_world: Any = None
    extra_parents: Any = None
    outfit_part_shapes: list[Any] = field(default_factory=list)
    boot_foot_ref_shapes: Any = None
    hand_skin_shapes: list[Any] = field(default_factory=list)
    shared_tex_decoder: Any = None

    shape_to_mat_name: dict[str, str] = field(default_factory=dict)
    mat_name_to_id: dict[str, int] = field(default_factory=dict)
    outfit_asset_entries: list[Any] = field(default_factory=list)

    hd2_bone_pos: dict[str, Any] = field(default_factory=dict)
    fk_ctx: Any = None
    base_sole_z: float = 0.0
    sky_verts: Any = None
    sky_faces: Any = None
    sky_regs: Any = None
    slot_groups: Any = None
    template_units: Any = None
    retarget_plan: dict[str, Any] | None = None
    # Extra target armors merged into the SAME native patch_0 (see `hd2.extra_native_armors`).
    extra_armor_plans: list[dict[str, Any]] = field(default_factory=list)
    native_all_units_by_hex: dict[str, Any] = field(default_factory=dict)
    native_all_helmet_hex_set: set[str] = field(default_factory=set)
    native_all_base_skin_hex_set: set[str] = field(default_factory=set)
    native_all_roles_map: dict[str, str] = field(default_factory=dict)
    primary_target_hexes: set[str] = field(default_factory=set)
    armor_tag: str = ""
    active_slot_groups: Any = None
    bucketed_parts: Any = None
    payload_stage: Any = None
    foot_units: list[Any] = field(default_factory=list)
    extract_body_uids: list[str] = field(default_factory=list)
    all_visual_body_uids: list[str] = field(default_factory=list)
    foot_bearing_uids: list[str] = field(default_factory=list)
    boot_trim_z: float = 0.0

    bl_res: dict[str, Any] = field(default_factory=dict)

    hdr_prefix: Any = None
    unit_entries_by_hex: dict[str, Any] = field(default_factory=dict)
    all_asset_entries: list[Any] = field(default_factory=list)
    helmet_hex_set: set[str] = field(default_factory=set)
    base_skin_hex_set: set[str] = field(default_factory=set)
    unit_roles_map: dict[str, str] = field(default_factory=dict)
    rigid_attach_capsules_map: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    adjusted_knee_sides: set[str] = field(default_factory=set)
    loose_jacket_hexes: set[str] = field(default_factory=set)
    native_units_by_hex: dict[str, Any] = field(default_factory=dict)

    native_staging: Path | None = None
    native_patch_file: Path | None = None
    native_patch_dir: Path | None = None
    native_zip_path: Path | None = None
    source_preview_path: str | None = None
    hd2_preview_path: str | None = None
    preview_png_for_zip: Path | None = None

    ias_res: Any = None
    ias_preview_path: str | None = None
    used_ias_custom_rig: bool = False
    ias_jiggle_count: int = 0

    safe_name: str = ""
    safe_armor: str = ""
    mode: str = "both"
    prereq_zip_path: Path | None = None
    import_result: dict[str, Any] | None = None
    compression_results: list[dict[str, Any]] = field(default_factory=list)


def run_hd2_base_mod_pipeline(cfg: ProjectConfig):
    """Execute the full `Existing HD2 Mod Body (Blender Extract) + Skyrim Outfit (Blender Fit)` build."""
    out_dir = Path(cfg.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir if cfg.hd2.keep_unpacked else (out_dir / "_work")
    work_dir.mkdir(parents=True, exist_ok=True)

    build = _RouteBBuild(cfg=cfg, out_dir=out_dir, work_dir=work_dir)

    _prepare_route_b_base_mod(build)
    _load_route_b_skyrim_sources(build)
    _compile_route_b_materials(build)
    _pose_and_bucket_route_b_payload(build)
    _run_blender_worker_stage(build)
    _merge_base_units_stage(build)
    _apply_cross_armor_retarget_stage(build)
    _stabilize_and_reweight_stage(build)
    _write_native_patch_stage(build)
    _render_route_b_previews(build)
    _render_route_b_diagnostics(build)
    _export_route_b_tracks(build)
    _build_route_b_prereq_stage(build)
    _compress_route_b_packages(build)
    _import_route_b_stage(build)
    return _write_route_b_report(build)


def _compress_route_b_packages(build: _RouteBBuild) -> None:
    """Optionally re-encode the emitted packages (see `skyrim_to_hd2/pack.py`).

    Runs after every ZIP exists but before the import stage, so a `zip9` rewrite is what actually
    gets imported. The `.zip` is always kept while auto-import is on — the importer needs it.
    """
    cfg = build.cfg
    method = (cfg.hd2.package_compression or "off").strip().lower()
    if method == "off":
        return
    from .pack import compress_packages

    ias_res = build.ias_res
    targets = [
        p
        for p in (
            build.native_zip_path,
            getattr(ias_res, "ias_patch_zip_path", None) if ias_res else None,
            getattr(ias_res, "ias2_zip_path", None) if ias_res else None,
            getattr(ias_res, "irpack_zip_path", None) if ias_res else None,
            build.prereq_zip_path,
        )
        if p is not None and Path(p).is_file()
    ]
    try:
        build.compression_results = compress_packages(
            targets,
            method=method,
            level=int(cfg.hd2.package_compression_level or 9),
            keep_zip=bool(cfg.hd2.package_compression_keep_zip or cfg.hd2.auto_import),
            lzma_level=int(getattr(cfg.hd2, "package_compression_7z_level", 5) or 5),
            lzma_dict=str(getattr(cfg.hd2, "package_compression_7z_dict", "8m") or "8m"),
        )
    except Exception as exc:
        build.warnings.append(
            f"Post-build package recompression failed ({method}): {exc} — "
            "the original packages are untouched and still importable."
        )
        build.compression_results = []
        return
    for entry in build.compression_results:
        build.hd2_logs.append(
            f"Recompressed {Path(entry['path']).name}: "
            f"{entry['before'] / 1048576:.1f} MB -> {entry['after'] / 1048576:.1f} MB ({entry['method']})"
        )


def _prepare_route_b_base_mod(build: _RouteBBuild) -> None:
    """Resolve the Blender executable and the existing HD2 base mod (body/material patches + spare slots)."""
    cfg = build.cfg
    blender_exe = Path(cfg.paths.blender_exe)
    if not blender_exe.is_file():
        raise FileNotFoundError(f"Blender executable not found at {blender_exe}. Set paths.blender_exe or --blender-exe.")
    build.blender_exe = blender_exe

    # 1. Resolve existing HD2 base mod (body patch + material patch + spare armor slots)
    base_mod = resolve_hd2_base_mod(cfg, cfg.body.base_hd2_mod)
    build.base_mod = base_mod
    build.hd2_logs.append(f"Resolved base HD2 mod: {base_mod.display_name} ({base_mod.body_patch_path})")
    build.hd2_logs.append(
        f"Base mod units: {len(base_mod.visual_body_units)} visual body, "
        f"{len(base_mod.helmet_units)} helmet, {len(base_mod.spare_units)} spare slots; "
        f"detected armor={base_mod.detected_armor_code}"
    )

    effective_armor = cfg.hd2.ias_armor.strip() or base_mod.detected_armor_code or "DP-8"
    is_cross_armor = bool(base_mod.detected_armor_code and effective_armor.upper() != base_mod.detected_armor_code.upper())
    build.effective_armor = effective_armor
    build.is_cross_armor = is_cross_armor
    if is_cross_armor:
        build.hd2_logs.append(
            f"Retargeting base mod ({base_mod.detected_armor_code}) onto target armor {effective_armor}."
        )


def _load_route_b_skyrim_sources(build: _RouteBBuild) -> None:
    """Load the Skyrim reference skeleton/body, morph the outfit NIFs and filter their shapes."""
    from .pipeline import _collect_extra_bone_hierarchy

    cfg = build.cfg

    # 2. Load Skyrim reference skeleton, Skyrim 3BA/Erin reference body, and Skyrim outfit NIFs
    vfs = Mo2Vfs(cfg)
    skel_path = vfs.resolve_skeleton()
    skel = SkyrimSkeleton.load(skel_path)

    diff_cache = DiffCache()
    ref_body_preset = "3ba" if cfg.body.preset.lower() in ("hd2_mod", "none", "") else cfg.body.preset
    body_bs = resolve_preset(cfg.body.bodyslide_preset, vfs)
    outfit_bs_spec = cfg.outfit.bodyslide_preset if cfg.outfit.bodyslide_preset else cfg.body.bodyslide_preset
    outfit_bs = resolve_preset(outfit_bs_spec, vfs)

    # Load Skyrim reference body (`femalebody_1` + `femalehands_1`) as cross-body morph cage
    ref_cfg = ProjectConfig.from_dict(cfg.to_dict())
    ref_cfg.body.preset = ref_body_preset
    ref_vfs = Mo2Vfs(ref_cfg)
    body_nifs = ref_vfs.resolve_body_nifs()
    body_slidersets = find_body_slidersets(ref_body_preset, ref_vfs, cfg.paths.erin_mod, cfg.paths.body_3ba_mod, True, True)

    sky_ref_shapes = _load_skyrim_reference_shapes(
        cfg, skel, body_bs, ref_vfs, body_nifs, body_slidersets, diff_cache, build.morphed_sets_log,
    )

    # Discover & morph Skyrim outfit NIFs (stripping any embedded 3BA body shapes!)
    outfit_nifs_loaded, has_boots = _load_and_morph_outfit_nifs(
        cfg, vfs, outfit_bs, diff_cache, build.morphed_sets_log,
    )

    build.vfs = vfs
    build.skel = skel
    build.body_bs = body_bs
    build.outfit_bs = outfit_bs
    build.sky_ref_shapes = sky_ref_shapes
    build.outfit_nifs_loaded = outfit_nifs_loaded
    build.has_boots = has_boots
    build.extra_world, build.extra_parents = _collect_extra_bone_hierarchy(
        [nf for _, nf, _ in outfit_nifs_loaded]
    )

    # Filter shapes & apply outfit color variant / texture overrides
    build.shared_tex_decoder = TextureDecoder(cfg.paths.texconv, build.work_dir / "_tex_cache")
    build.outfit_part_shapes, build.boot_foot_ref_shapes, build.hand_skin_shapes = _filter_outfit_shapes(
        cfg, vfs, skel, outfit_nifs_loaded, build.shared_tex_decoder, build.morphed_sets_log, build.hd2_logs,
    )


def _compile_route_b_materials(build: _RouteBBuild) -> None:
    """Compile Skyrim outfit materials into genuine HD2 Stingray Material + Texture entries."""
    cfg = build.cfg
    # The embedded hand skin is geometry-only: its faces are dropped from the exported Unit and the
    # visible hand keeps the base body's own skin material, so compiling a `FemaleHands` skin
    # material would only add an unused material + texture to the package.
    hand_ids = {id(s) for s in build.hand_skin_shapes}
    mat_parts = [
        (lbl, [s for s in shs if id(s) not in hand_ids])
        for lbl, shs, _ in build.outfit_part_shapes
    ]
    shape_to_mat_name, mat_name_to_id, outfit_asset_entries, emissive_patched = _compile_outfit_materials_to_hd2(
        cfg, build.vfs, build.skel, build.extra_world, build.extra_parents,
        [(lbl, shs) for lbl, shs in mat_parts if shs],
        build.work_dir, build.warnings,
        decoder=build.shared_tex_decoder,
    )
    build.shape_to_mat_name = shape_to_mat_name
    build.mat_name_to_id = mat_name_to_id
    build.outfit_asset_entries = outfit_asset_entries
    build.hd2_logs.append(
        f"Compiled {len(mat_name_to_id)} Skyrim outfit HD2 materials "
        f"({len(outfit_asset_entries)} asset entries, {emissive_patched} HD2 emissive materials activated)."
    )


def _pose_and_bucket_route_b_payload(build: _RouteBBuild) -> None:
    """Pose the Skyrim reference/outfit onto the HD2 skeleton, bucket the parts and build the Blender payload."""
    cfg = build.cfg
    base_mod = build.base_mod

    # 4. Pose Sky_Ref_Body and Skyrim outfit shapes onto the base HD2 mod's skeleton
    build.hd2_bone_pos = _extract_hd2_bone_positions(cfg, base_mod)
    build.fk_ctx = _build_skyrim_to_hd2_bone_transforms(build.skel, build.hd2_bone_pos)

    # Measure base mod's ground sole Z from foot-bearing visual body units
    foot_units = [u for u in base_mod.visual_body_units if u.min_z_world < 0.12]
    build.foot_units = foot_units
    build.base_sole_z = min((u.min_z_world for u in foot_units), default=0.0)

    sky_v_list, sky_f_list, sky_r_list = [], [], []
    sv_cur = 0
    for s in build.sky_ref_shapes:
        pv, pr = _deform_nif_shape_to_hd2(s, build.skel, build.extra_parents, build.fk_ctx, is_boot=False)
        sky_v_list.append(pv)
        sky_f_list.append(s.triangles.astype(np.int32) + sv_cur)
        sky_r_list.append(pr)
        sv_cur += len(pv)
    build.sky_verts = np.vstack(sky_v_list)
    build.sky_faces = np.vstack(sky_f_list)
    build.sky_regs = np.concatenate(sky_r_list)

    # Group spare HD2 Unit slots & assign outfit parts
    slot_groups, template_units = _group_spare_unit_slots(base_mod.spare_units, base_mod.visual_body_units)
    if not slot_groups:
        raise RuntimeError(f"Base HD2 mod '{base_mod.display_name}' has 0 spare hidden armor Unit slots.")
    build.slot_groups = slot_groups
    build.template_units = template_units

    active_slot_groups = slot_groups
    if build.is_cross_armor:
        build.retarget_plan = _plan_cross_armor_retarget(cfg, base_mod, build.effective_armor, slot_groups)
        active_slot_groups = build.retarget_plan["active_src_groups"]
        build.hd2_logs.append(
            f"Cross-armor slot plan ({base_mod.detected_armor_code} -> {build.effective_armor}): "
            f"{len(active_slot_groups)} active outfit slot groups, "
            f"{len(build.retarget_plan['extra_dummy_hexes'])} hidden closure units."
        )
        extra_codes: list[str] = []
        seen_armors = {build.effective_armor.upper()}
        for raw_code in (cfg.hd2.extra_native_armors or []):
            code = str(raw_code).strip()
            if not code or code.upper() in seen_armors:
                continue
            seen_armors.add(code.upper())
            extra_codes.append(code)
        for code in extra_codes:
            plan = _plan_extra_armor_retarget(cfg, base_mod, build.retarget_plan, code, slot_groups)
            build.extra_armor_plans.append(plan)
            build.hd2_logs.append(
                f"Extra native armor {plan['target_armor'].code}: {len(plan['src_to_dst'])} source units mapped, "
                f"{len(plan['extra_dummy_hexes'])} hidden closure units."
            )
            build.warnings.extend(plan.get("warnings", []))
    elif cfg.hd2.extra_native_armors:
        build.warnings.append(
            "hd2.extra_native_armors is only supported for cross-armor route-B builds "
            f"(base mod armor {base_mod.detected_armor_code!r} == target {build.effective_armor!r}); ignored."
        )

    bucketed_parts = _bucket_outfit_parts_smart(build.outfit_part_shapes, active_slot_groups)
    # Match active_slot_groups length to non-empty buckets
    active_slot_groups = active_slot_groups[: len(bucketed_parts)]
    build.active_slot_groups = active_slot_groups
    build.bucketed_parts = bucketed_parts

    build.payload_stage = _build_outfit_group_payload(
        bucketed_parts=bucketed_parts,
        active_slot_groups=active_slot_groups,
        sky_verts=build.sky_verts,
        sky_faces=build.sky_faces,
        sky_regs=build.sky_regs,
        shape_to_mat_name=build.shape_to_mat_name,
        mat_name_to_id=build.mat_name_to_id,
        base_sole_z=build.base_sole_z,
        skel=build.skel,
        extra_parents=build.extra_parents,
        fk_ctx=build.fk_ctx,
        boot_foot_ref_shapes=build.boot_foot_ref_shapes,
        hand_skin_shapes=build.hand_skin_shapes,
    )

    # Choose canonical non-overlapping visual body units for extraction (`Stocky` + `Any`, or `Slim` if no `Stocky`)
    stocky_slots_seen = {(u.slot, u.piece_type) for u in base_mod.visual_body_units if u.body_type == "Stocky"}
    build.extract_body_uids = [
        f"0x{u.unit_hex}"
        for u in base_mod.visual_body_units
        if not (u.body_type == "Slim" and (u.slot, u.piece_type) in stocky_slots_seen)
    ]
    build.all_visual_body_uids = [f"0x{u.unit_hex}" for u in base_mod.visual_body_units]
    build.foot_bearing_uids = [f"0x{u.unit_hex}" for u in foot_units]

    # Trim bare feet 3.5 cm below top of closed boots (clamped to <= 0.24 m ankle/shin so knees/thighs stay intact)
    boot_max_z = build.payload_stage.boot_max_z
    build.boot_trim_z = (
        min(max(boot_max_z - 0.035, 0.08), 0.24) if (build.has_boots and boot_max_z > 0.10) else 0.0
    )


def _run_blender_worker_stage(build: _RouteBBuild) -> None:
    """Write the Blender job document and run the headless worker."""
    cfg = build.cfg
    work_dir = build.work_dir
    base_mod = build.base_mod
    payload_stage = build.payload_stage

    bundle_npz_path = work_dir / "_blender_outfit_job_input.npz"
    np.savez_compressed(bundle_npz_path, **payload_stage.npz_payload)

    result_json_path = work_dir / "_blender_worker_result.json"
    sdk_parent_dir = Path(__file__).resolve().parent.parent / "third_party"
    worker_py = Path(__file__).resolve().parent / "blender_worker.py"

    job_doc = {
        "sdk_parent_dir": str(sdk_parent_dir),
        "base_body_patch": str(base_mod.body_patch_path),
        "work_dir": str(work_dir),
        "input_bundle_npz": str(bundle_npz_path),
        "output_result_json": str(result_json_path),
        "extract_body_unit_ids": build.extract_body_uids,
        "all_visual_body_unit_ids": build.all_visual_body_uids,
        "helmet_unit_ids": [f"0x{u.unit_hex}" for u in base_mod.helmet_units],
        "foot_bearing_unit_ids": build.foot_bearing_uids,
        "template_units": {k: f"0x{v:016x}" for k, v in build.template_units.items()},
        "has_boots": build.has_boots,
        "trim_feet_for_boots": cfg.body.auto_hide_feet_for_boots,
        "boot_trim_z": round(build.boot_trim_z, 4),
        "surface_fit_strength": cfg.body.surface_fit_strength,
        "clearance_mm": cfg.body.clearance_mm,
        "breast_attach_out_deg": cfg.rig.breast_attach_out_deg,
        "breast_attach_down_deg": cfg.rig.breast_attach_down_deg,
        "breast_attach_protrusion_mm": cfg.rig.breast_attach_protrusion_mm,
        "hand_strap_shift_mm": cfg.rig.hand_strap_shift_mm,
        "outfit_groups": payload_stage.outfit_group_specs,
    }
    job_json_path = work_dir / "_blender_worker_job.json"
    job_json_path.write_text(json.dumps(job_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5. Run headless Blender 5.3 + HD2SDK-CommunityEdition worker!
    build.hd2_logs.append(f"Running Blender 5.3 worker: {build.blender_exe} --background --python {worker_py}")
    bl_proc = subprocess.run(
        [str(build.blender_exe), "--background", "--python", str(worker_py), "--", str(job_json_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if bl_proc.returncode != 0 or not result_json_path.is_file():
        raise RuntimeError(
            f"Blender worker failed (rc={bl_proc.returncode}):\nSTDOUT:\n{bl_proc.stdout[-2000:]}\nSTDERR:\n{bl_proc.stderr[-2000:]}"
        )

    bl_res = json.loads(result_json_path.read_text(encoding="utf-8"))
    build.bl_res = bl_res
    build.hd2_logs.append(
        f"Blender worker finished in {bl_res['elapsed_sec']}s: "
        f"extracted_body={bl_res['extracted_body_vertices']}v/{bl_res['extracted_body_triangles']}t, "
        f"trimmed_leg_faces={bl_res['trimmed_leg_faces']}, modified_units={len(bl_res['modified_units'])}"
    )


def _merge_base_units_stage(build: _RouteBBuild) -> None:
    """Merge base-mod Head/Body/material/texture entries with the Blender-fitted outfit Units."""
    base_mod = build.base_mod
    mod_units_map = build.bl_res["modified_units"]

    hdr_prefix, _toff, base_entries = parse_patch_toc(base_mod.body_patch_path)
    build.hdr_prefix = hdr_prefix

    unit_entries_by_hex: dict[str, PatchEntryPayload] = {}
    base_inline_assets: list[PatchEntryPayload] = []

    for e in base_entries:
        if e.type_id == TYPE_UNIT:
            hex_key = f"0x{e.file_id:016x}"
            if hex_key in mod_units_map:
                m_spec = mod_units_map[hex_key]
                unit_entries_by_hex[e.file_id.to_bytes(8, "big").hex()] = PatchEntryPayload(
                    file_id=e.file_id,
                    type_id=TYPE_UNIT,
                    toc_data=Path(m_spec["toc"]).read_bytes(),
                    gpu_data=Path(m_spec["gpu"]).read_bytes(),
                    unk1=e.unk1,
                    unk2=e.unk2,
                    unk3=e.unk3,
                    unk4=e.unk4,
                )
            else:
                unit_entries_by_hex[f"{e.file_id:016x}"] = e
        else:
            base_inline_assets.append(e)

    # Optional separate `-头` patch override (e.g., modular mods with standalone head option)
    if base_mod.extra_head_patch_path and base_mod.extra_head_patch_path.is_file():
        _, _, head_ents = parse_patch_toc(base_mod.extra_head_patch_path)
        for he in head_ents:
            if he.type_id == TYPE_UNIT:
                unit_entries_by_hex[f"{he.file_id:016x}"] = he
            else:
                base_inline_assets.append(he)

    # Collect all original base-mod Material + Texture entries (preserving 4K/8K character textures lossless!)
    seen_assets: set[tuple[int, int]] = set()
    all_asset_entries: list[PatchEntryPayload] = []
    for ae in base_inline_assets:
        key = (ae.type_id, ae.file_id)
        if key not in seen_assets:
            seen_assets.add(key)
            all_asset_entries.append(ae)

    for mp in base_mod.material_patch_paths:
        if mp.is_file():
            _, _, m_ents = parse_patch_toc(mp)
            for me in m_ents:
                if me.type_id == TYPE_UNIT:
                    continue
                key = (me.type_id, me.file_id)
                if key not in seen_assets:
                    seen_assets.add(key)
                    all_asset_entries.append(me)

    for oe in build.outfit_asset_entries:
        key = (oe.type_id, oe.file_id)
        if key not in seen_assets:
            seen_assets.add(key)
            all_asset_entries.append(oe)

    build.unit_entries_by_hex = unit_entries_by_hex
    build.all_asset_entries = all_asset_entries
    build.helmet_hex_set = {u.unit_hex.lower() for u in base_mod.helmet_units}
    build.base_skin_hex_set = {u.unit_hex.lower() for u in base_mod.visual_body_units}
    build.unit_roles_map = {k.lower().removeprefix("0x"): str(v.get("role", "")) for k, v in mod_units_map.items()}
    # World-space capsules of mechanically rigid breast attachments (nipple toys/covers) so the IAS
    # stage can bind them rigidly onto `phys_breast_l/r` instead of the static `chest` bone.
    build.rigid_attach_capsules_map = {
        k.lower().removeprefix("0x"): v["rigid_breast_capsules"]
        for k, v in mod_units_map.items()
        if v.get("rigid_breast_capsules")
    }


def _apply_cross_armor_retarget_stage(build: _RouteBBuild) -> None:
    """Remap base-mod Unit IDs onto the target armor's slot closure and fill the rest with hidden dummies."""
    if build.retarget_plan is None:
        return

    cfg = build.cfg
    hdr_prefix = build.hdr_prefix
    unit_entries_by_hex = build.unit_entries_by_hex
    helmet_hex_set = build.helmet_hex_set
    base_skin_hex_set = build.base_skin_hex_set
    unit_roles_map = build.unit_roles_map
    rigid_attach_capsules_map = build.rigid_attach_capsules_map
    retarget_plan = build.retarget_plan

    src_to_dst: dict[str, list[str]] = retarget_plan["src_to_dst"]
    new_units: dict[str, PatchEntryPayload] = {}
    new_helmet: set[str] = set()
    new_skin: set[str] = set()
    new_roles: dict[str, str] = {}
    new_rigid_caps: dict[str, list[dict[str, Any]]] = {}
    for src_h, dst_list in src_to_dst.items():
        ent_src = unit_entries_by_hex.get(src_h.lower())
        if ent_src is None:
            continue
        for dst_h in dst_list:
            dl = dst_h.lower()
            new_units[dl] = PatchEntryPayload(
                file_id=int(dl, 16),
                type_id=TYPE_UNIT,
                toc_data=ent_src.toc_data,
                stream_data=ent_src.stream_data,
                gpu_data=ent_src.gpu_data,
                unk1=ent_src.unk1,
                unk2=ent_src.unk2,
                unk3=ent_src.unk3,
                unk4=ent_src.unk4,
            )
            if src_h.lower() in helmet_hex_set:
                new_helmet.add(dl)
            if src_h.lower() in base_skin_hex_set:
                new_skin.add(dl)
            if src_h.lower() in unit_roles_map:
                new_roles[dl] = unit_roles_map[src_h.lower()]
            if src_h.lower() in rigid_attach_capsules_map:
                new_rigid_caps[dl] = rigid_attach_capsules_map[src_h.lower()]
    # Fill remaining target armor closure units with clean hidden dummy units
    dummy_payload: tuple[bytes, bytes] | None = None

    def _hidden_dummy_payload() -> tuple[bytes, bytes]:
        nonlocal dummy_payload
        if dummy_payload is None:
            vis_seed = next(e for e in new_units.values() if len(e.gpu_data) > 5000)
            tmp_seed = build.work_dir / "_retarget_dummy_seed.patch_0"
            write_patch_triad(tmp_seed, hdr_prefix, [vis_seed])
            dummy_payload = _make_hidden_dummy_unit(cfg, tmp_seed, vis_seed.file_id, ias_point=False)
        return dummy_payload

    if retarget_plan["extra_dummy_hexes"]:
        d_toc, d_gpu = _hidden_dummy_payload()
        for dh in retarget_plan["extra_dummy_hexes"]:
            dl = dh.lower()
            if dl not in new_units:
                new_units[dl] = PatchEntryPayload(
                    file_id=int(dl, 16),
                    type_id=TYPE_UNIT,
                    toc_data=d_toc,
                    gpu_data=d_gpu,
                )
    build.unit_entries_by_hex = new_units
    build.helmet_hex_set = new_helmet
    build.base_skin_hex_set = new_skin
    build.unit_roles_map = new_roles
    build.rigid_attach_capsules_map = new_rigid_caps
    build.primary_target_hexes = set(new_units.keys())

    # Single-patch multi-armor native pack: merge each extra armor's replaced Units + hidden dummies
    # into a separate native-only map (IAS keeps the primary armor's map untouched).
    if build.extra_armor_plans:
        primary_dummy_hexes = {
            dh.lower() for dh in retarget_plan["extra_dummy_hexes"] if dh.lower() not in new_units
        }
        merged_units, merged_helmet, merged_skin, merged_roles = _merge_extra_armor_native_units(
            new_units=new_units,
            new_helmet=new_helmet,
            new_skin=new_skin,
            new_roles=new_roles,
            src_units_by_hex=unit_entries_by_hex,
            src_helmet_hexes=helmet_hex_set,
            src_skin_hexes=base_skin_hex_set,
            src_roles_map=unit_roles_map,
            primary_dummy_hexes=primary_dummy_hexes,
            extra_plans=build.extra_armor_plans,
            dummy_payload_fn=_hidden_dummy_payload,
            warnings=build.warnings,
        )
        build.native_all_units_by_hex = merged_units
        build.native_all_helmet_hex_set = merged_helmet
        build.native_all_base_skin_hex_set = merged_skin
        build.native_all_roles_map = merged_roles


def _merge_extra_armor_native_units(
    *,
    new_units: dict[str, PatchEntryPayload],
    new_helmet: set[str],
    new_skin: set[str],
    new_roles: dict[str, str],
    src_units_by_hex: dict[str, PatchEntryPayload],
    src_helmet_hexes: set[str],
    src_skin_hexes: set[str],
    src_roles_map: dict[str, str],
    primary_dummy_hexes: set[str],
    extra_plans: list[dict[str, Any]],
    dummy_payload_fn: Any,
    warnings: list[str],
) -> tuple[dict[str, PatchEntryPayload], set[str], set[str], dict[str, str]]:
    """Merge extra-armor retarget plans into the primary armor's native Unit map.

    Each extra armor's vanilla Unit IDs get the SAME re-keyed source payloads (one shared copy per
    target ID) and its remaining vanilla closure becomes hidden dummies. Vanilla IDs already
    replaced by the primary armor (or an earlier extra armor) win; primary hidden dummies may be
    upgraded to real replacements.
    """
    merged_units: dict[str, PatchEntryPayload] = dict(new_units)
    merged_helmet = set(new_helmet)
    merged_skin = set(new_skin)
    merged_roles = dict(new_roles)
    for plan in extra_plans:
        extra_armor = plan["target_armor"]
        for src_h, dst_list in plan["src_to_dst"].items():
            sl = src_h.lower()
            ent_src = src_units_by_hex.get(sl)
            if ent_src is None:
                continue
            for dst_h in dst_list:
                dl = dst_h.lower()
                if dl in merged_units and dl not in primary_dummy_hexes:
                    warnings.append(
                        f"Extra native armor {extra_armor.code}: vanilla unit {dl} is already replaced by another "
                        "armor mapping; kept the existing entry."
                    )
                    continue
                merged_units[dl] = PatchEntryPayload(
                    file_id=int(dl, 16),
                    type_id=TYPE_UNIT,
                    toc_data=ent_src.toc_data,
                    stream_data=ent_src.stream_data,
                    gpu_data=ent_src.gpu_data,
                    unk1=ent_src.unk1,
                    unk2=ent_src.unk2,
                    unk3=ent_src.unk3,
                    unk4=ent_src.unk4,
                )
                if sl in src_helmet_hexes:
                    merged_helmet.add(dl)
                if sl in src_skin_hexes:
                    merged_skin.add(dl)
                if sl in src_roles_map:
                    merged_roles[dl] = src_roles_map[sl]
        for dh in plan["extra_dummy_hexes"]:
            dl = dh.lower()
            if dl in merged_units:
                continue
            d_toc, d_gpu = dummy_payload_fn()
            merged_units[dl] = PatchEntryPayload(
                file_id=int(dl, 16),
                type_id=TYPE_UNIT,
                toc_data=d_toc,
                gpu_data=d_gpu,
            )
    return merged_units, merged_helmet, merged_skin, merged_roles


def _stabilize_and_reweight_stage(build: _RouteBBuild) -> None:
    """Stabilize LODGroup culling bounds, forward-align knees and apply PR #35 native weight blending."""
    cfg = build.cfg
    helmet_hex_set = build.helmet_hex_set
    unit_entries_by_hex = build.unit_entries_by_hex

    def _stabilize_map(units: dict[str, Any], helmet_set: set[str]) -> None:
        for u_k, u_ent in list(units.items()):
            if len(u_ent.gpu_data) > 2000:
                units[u_k] = PatchEntryPayload(
                    file_id=u_ent.file_id,
                    type_id=u_ent.type_id,
                    toc_data=stabilize_unit_lod_and_culling_bounds(u_ent.toc_data, prefer_head=(u_k.lower() in helmet_set)),
                    stream_data=u_ent.stream_data,
                    gpu_data=u_ent.gpu_data,
                    unk1=u_ent.unk1,
                    unk2=u_ent.unk2,
                    unk3=u_ent.unk3,
                    unk4=u_ent.unk4,
                )

    # Stabilize LODGroup & MeshInfo culling bounds on all visible Units before writing Native & IAS patches!
    _stabilize_map(unit_entries_by_hex, helmet_hex_set)

    # Multi-armor native map: primary Units are shared with the IAS map, extra-armor Units are
    # re-keyed duplicates of the same source payloads and need the identical stabilization.
    native_all_units = build.native_all_units_by_hex
    if native_all_units:
        native_map: dict[str, Any] = {}
        extra_only: dict[str, Any] = {}
        for u_k, u_ent in native_all_units.items():
            if u_k in unit_entries_by_hex:
                native_map[u_k] = unit_entries_by_hex[u_k]
            else:
                extra_only[u_k] = u_ent
        _stabilize_map(extra_only, build.native_all_helmet_hex_set)
        native_map.update(extra_only)
        native_all_units = native_map

    # PR #35: Measure knee depth on base skin / leg meshes and forward-align legs + boots together
    # so both Native and IAS tracks share zero-clipping anterior knee clearance.
    adjusted_knee_sides: set[str] = set()
    if cfg.rig.knee_joint_refit:
        unit_entries_by_hex, adjusted_knee_sides, kd_logs = align_route_b_units_knee_depth(
            unit_entries_by_hex,
            base_skin_hexes=build.base_skin_hex_set,
            helmet_hexes=helmet_hex_set,
        )
        build.hd2_logs.extend(kd_logs)
        if native_all_units:
            native_all_units, _extra_sides, _extra_logs = align_route_b_units_knee_depth(
                native_all_units,
                base_skin_hexes=build.native_all_base_skin_hex_set,
                helmet_hexes=build.native_all_helmet_hex_set,
            )
    build.adjusted_knee_sides = adjusted_knee_sides
    build.unit_entries_by_hex = unit_entries_by_hex

    loose_tokens = ("jacket", "coat", "cloak", "cape", "mantle", "hoodie", "cardigan", "parka")
    build.loose_jacket_hexes = {
        u_h for u_h, u_r in build.unit_roles_map.items()
        if any(k in u_r.lower() for k in loose_tokens)
    }

    # Apply PR #35 Native shoulder/knee weight blending on a separate copy so IAS runs its own
    # weight pass in narrowed IAS feminine bone coordinates without double-blending.
    if native_all_units:
        native_loose_jacket = {
            u_h for u_h, u_r in build.native_all_roles_map.items()
            if any(k in u_r.lower() for k in loose_tokens)
        }
        native_units_by_hex, nw_logs = apply_native_joint_weights(
            native_all_units,
            adjusted_knee_sides=adjusted_knee_sides,
            helmet_hexes=build.native_all_helmet_hex_set,
            skip_shoulder_hexes=native_loose_jacket,
            shoulder_fix=cfg.rig.shoulder_weight_fix,
            knee_blend=cfg.rig.knee_joint_refit,
            shoulder_twist=cfg.rig.shoulder_twist_reweight,
        )
    else:
        native_units_by_hex, nw_logs = apply_native_joint_weights(
            unit_entries_by_hex,
            adjusted_knee_sides=adjusted_knee_sides,
            helmet_hexes=helmet_hex_set,
            skip_shoulder_hexes=build.loose_jacket_hexes,
            shoulder_fix=cfg.rig.shoulder_weight_fix,
            knee_blend=cfg.rig.knee_joint_refit,
            shoulder_twist=cfg.rig.shoulder_twist_reweight,
        )
    build.hd2_logs.extend(nw_logs)
    build.native_units_by_hex = native_units_by_hex


def _write_native_patch_stage(build: _RouteBBuild) -> None:
    """Write the Native single-group `9ba626afa44a3aa3.patch_0` (+ base-mod GPU tail)."""
    cfg = build.cfg
    base_mod = build.base_mod
    safe_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in cfg.name).strip("_") or "skyrim_hd2_mod"
    armor_tag = "+".join(
        [build.effective_armor] + [p["target_armor"].code for p in build.extra_armor_plans]
    )
    safe_armor = "".join(c if (c.isalnum() or c in "_-") else "_" for c in armor_tag).strip("_")
    build.safe_name = safe_name
    build.safe_armor = safe_armor
    build.armor_tag = armor_tag

    mode = cfg.hd2.output_mode.lower().strip()
    if mode not in ("both", "ias", "native"):
        mode = "both"
    build.mode = mode

    combined_native_entries = list(build.native_units_by_hex.values()) + build.all_asset_entries
    native_staging = (build.out_dir if (cfg.hd2.keep_unpacked and mode in ("both", "native")) else build.work_dir) / f"{safe_name}_{safe_armor}_native"
    native_staging.mkdir(parents=True, exist_ok=True)
    native_patch_file = native_staging / "9ba626afa44a3aa3.patch_0"
    write_patch_triad(native_patch_file, build.hdr_prefix, combined_native_entries)
    if base_mod.pbx_tail_bytes:
        gpu_out_p = Path(str(native_patch_file) + ".gpu_resources")
        with gpu_out_p.open("ab") as gf_out:
            gf_out.write(base_mod.pbx_tail_bytes)

    build.native_staging = native_staging
    build.native_patch_file = native_patch_file


def _render_route_b_previews(build: _RouteBBuild) -> None:
    """Render multi-view previews BEFORE zipping so the preview image embeds into the ZIP card."""
    cfg = build.cfg
    if not cfg.preview.enabled:
        return

    prev_npz = Path(build.bl_res["preview_npz"])
    if prev_npz.is_file():
        pdata = np.load(prev_npz, allow_pickle=False)
        fit_meshes: list[tuple[str, np.ndarray, np.ndarray]] = []
        if "body_verts" in pdata:
            fit_meshes.append(("hd2_base_body", pdata["body_verts"], pdata["body_faces"]))
        if "outfit_verts" in pdata:
            fit_meshes.append(("skyrim_outfit_fitted", pdata["outfit_verts"], pdata["outfit_faces"]))
        if fit_meshes:
            sp = build.out_dir / f"{build.safe_name}_preview_source.png"
            render_hd2_units_preview_sheet(fit_meshes, sp, panel_size=cfg.preview.width)
            build.source_preview_path = str(sp)

    if build.native_units_by_hex:
        world_units = _extract_lod0_from_unit_entries(_primary_native_entries(build))
        if world_units:
            hp = build.out_dir / f"{build.safe_name}_preview_hd2.png"
            render_hd2_units_preview_sheet(world_units, hp, panel_size=cfg.preview.width)
            build.hd2_preview_path = str(hp)
            build.preview_png_for_zip = hp


def _unit_lookup_keys(entry: PatchEntryPayload) -> set[str]:
    """Both key spellings used across the route-B maps (big-endian hex and zero-padded file id)."""
    return {f"{entry.file_id:016x}", entry.file_id.to_bytes(8, "big").hex()}


def _primary_native_entries(build: _RouteBBuild) -> list[PatchEntryPayload]:
    """Native Units belonging to the PRIMARY armor (multi-armor extras are identical duplicates)."""
    entries = list(build.native_units_by_hex.values())
    if build.primary_target_hexes and build.extra_armor_plans:
        entries = [e for e in entries if _unit_lookup_keys(e) & build.primary_target_hexes]
    return entries


def _unit_role_of(build: _RouteBBuild, entry: PatchEntryPayload) -> str:
    for key in _unit_lookup_keys(entry):
        role = build.unit_roles_map.get(key)
        if role:
            return role
    return ""


def _merge_unit_meshes(meshes: list[tuple[str, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray] | None:
    """Merge `(name, verts, tris)` meshes into a single `(verts, tris)` pair."""
    vs: list[np.ndarray] = []
    ts: list[np.ndarray] = []
    offset = 0
    for _name, v, t in meshes:
        if len(v) == 0 or len(t) == 0:
            continue
        vs.append(np.asarray(v, dtype=np.float64))
        ts.append(np.asarray(t, dtype=np.int32) + offset)
        offset += len(v)
    if not vs:
        return None
    return np.vstack(vs), np.vstack(ts)


def _render_route_b_diagnostics(build: _RouteBBuild) -> None:
    """Render the optional fit-distance / normal-orientation diagnostic sheets."""
    modes = [m for m in (build.cfg.preview.diagnostics or []) if m in ("fit", "normals")]
    if not modes or not build.native_units_by_hex:
        return

    from .preview import (
        diag_fit_distance_colors,
        diag_normal_orientation_colors,
        render_diagnostics_sheet,
    )

    entries = _primary_native_entries(build)
    panel = max(360, min(build.cfg.preview.width, 720))

    if "normals" in modes:
        merged = _merge_unit_meshes(_extract_lod0_from_unit_entries(entries))
        if merged is not None:
            verts, tris = merged
            cols = diag_normal_orientation_colors(verts, tris)
            out = build.out_dir / f"{build.safe_name}_diag_normals.png"
            render_diagnostics_sheet(verts, tris, cols, out, panel_size=panel, title="Normal Winding (magenta = flipped)")
            build.hd2_logs.append(f"Diagnostic normal-winding sheet: {out}")

    if "fit" in modes:
        skin_entries = [e for e in entries if _unit_lookup_keys(e) & build.base_skin_hex_set]
        garment_entries = [
            e for e in entries
            if e not in skin_entries and _unit_role_of(build, e).lower().startswith("outfit")
        ]
        skin = _merge_unit_meshes(_extract_lod0_from_unit_entries(skin_entries))
        garment = _merge_unit_meshes(_extract_lod0_from_unit_entries(garment_entries))
        if skin is not None and garment is not None:
            gv, gt = garment
            sv, st = skin
            cols = diag_fit_distance_colors(gv, gt, sv, st)
            out = build.out_dir / f"{build.safe_name}_diag_fit.png"
            render_diagnostics_sheet(gv, gt, cols, out, panel_size=panel, title="Fit Distance (red = penetrating)")
            build.hd2_logs.append(f"Diagnostic fit-distance sheet: {out}")


def _package_native_zip(build: _RouteBBuild) -> tuple[Path | None, list[str]]:
    """Package `<name>_<armor>_native.zip` from the staged native patch directory."""
    cfg = build.cfg
    if not cfg.hd2.package_as_zip:
        return None, []

    n_zip = build.out_dir / f"{build.safe_name}_{build.safe_armor}_native.zip"
    armor_tag = build.armor_tag or build.effective_armor
    multi_note = f" Replaces armors {armor_tag} in one patch." if build.extra_armor_plans else ""
    package_patch_dir_to_zip(
        patch_dir=build.native_staging,
        output_zip=n_zip,
        mod_name=f"{cfg.name} ({armor_tag} Native)",
        description=(
            f"Base HD2 mod '{build.base_mod.display_name}' body + Blender-fitted Skyrim outfit "
            f"({cfg.outfit.mod_dir}).{multi_note}"
        ),
        guid_seed=f"{cfg.name}.{armor_tag}.hd2base.native",
        preview_png=build.preview_png_for_zip,
    )
    return n_zip, [f"Packaged Native ZIP: {n_zip}"]


def _export_ias_track(build: _RouteBBuild) -> tuple[Any, bool, int, str | None, list[str]]:
    """Export the IAS dual packages for the merged base mod and render its preview sheet."""
    cfg = build.cfg
    t_logs: list[str] = []
    t_warns: list[str] = []

    t_res, t_rig, t_jig = _export_ias_for_merged_base_mod(
        cfg=cfg,
        armor_code=build.effective_armor,
        unit_entries_by_hex=build.unit_entries_by_hex,
        material_patch_entries=build.all_asset_entries,
        hdr_prefix=build.hdr_prefix,
        out_dir=build.out_dir,
        work_dir=build.work_dir,
        preview_png=build.preview_png_for_zip,
        helmet_hexes=build.helmet_hex_set,
        base_skin_hexes=build.base_skin_hex_set,
        unit_roles=build.unit_roles_map,
        min_sole_z=build.base_sole_z,
        has_boots=build.has_boots,
        depth_adjusted_knees=build.adjusted_knee_sides,
        rigid_attach_capsules=build.rigid_attach_capsules_map,
    )
    t_logs.extend(t_res.logs)
    t_prev: str | None = None
    if not t_res.ok:
        detail = t_res.ias2_validation if (t_res.ias2_validation and not t_res.ias2_validation.get("ok")) else t_res.validation
        t_warns.append(f"IAS export validation reported warning: {detail}")
    elif cfg.preview.enabled and t_res.ias_patch_dir:
        ias_world_meshes: list[tuple[str, np.ndarray, np.ndarray]] = []
        for pf in sorted(t_res.ias_patch_dir.glob("*.patch_0")):
            if pf.name.lower().startswith("9ba626afa44a3aa3"):
                continue
            ias_world_meshes.extend(extract_world_lod0_meshes_from_patch(cfg, pf))
        if ias_world_meshes:
            ip = build.out_dir / f"{build.safe_name}_preview_ias.png"
            render_hd2_units_preview_sheet(ias_world_meshes, ip, panel_size=cfg.preview.width)
            t_prev = str(ip)
    return t_res, t_rig, t_jig, t_prev, t_warns


def _export_route_b_tracks(build: _RouteBBuild) -> None:
    """Run the Native and/or IAS export tracks (both in parallel when mode == 'both')."""
    if build.mode == "both":
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_nat = pool.submit(_package_native_zip, build)
            fut_ias = pool.submit(_export_ias_track, build)
            build.native_zip_path, nat_logs = fut_nat.result()
            build.hd2_logs.extend(nat_logs)
            try:
                ias_res, used_ias_custom_rig, ias_jiggle_count, ias_preview_path, ias_warns = fut_ias.result()
                build.ias_res = ias_res
                build.used_ias_custom_rig = used_ias_custom_rig
                build.ias_jiggle_count = ias_jiggle_count
                build.ias_preview_path = ias_preview_path
                build.hd2_logs.extend(ias_res.logs if ias_res else [])
                build.warnings.extend(ias_warns)
            except Exception as exc:
                build.warnings.append(f"IAS dual-package export skipped/failed for {build.effective_armor}: {exc}")
    elif build.mode == "native":
        build.native_zip_path, nat_logs = _package_native_zip(build)
        build.hd2_logs.extend(nat_logs)
    elif build.mode == "ias":
        try:
            ias_res, used_ias_custom_rig, ias_jiggle_count, ias_preview_path, ias_warns = _export_ias_track(build)
            build.ias_res = ias_res
            build.used_ias_custom_rig = used_ias_custom_rig
            build.ias_jiggle_count = ias_jiggle_count
            build.ias_preview_path = ias_preview_path
            build.hd2_logs.extend(ias_res.logs if ias_res else [])
            build.warnings.extend(ias_warns)
        except Exception as exc:
            build.warnings.append(f"IAS dual-package export skipped/failed for {build.effective_armor}: {exc}")


def _build_translucent_prereq_zip(build: _RouteBBuild) -> Path | None:
    """Build the shared translucent `render_config` prerequisite ZIP when the outfit routes to translucent prereq queues."""
    from .native_shader_mat import QUEUE_WORLD_PREREQ, pass_hash32

    cfg = build.cfg
    world_prereq_tag = struct.pack("<I", pass_hash32(QUEUE_WORLD_PREREQ))
    has_native_latex = any(
        e.type_id == TYPE_MATERIAL and len(e.gpu_data) > 0 and world_prereq_tag in e.gpu_data
        for e in (build.all_asset_entries or build.outfit_asset_entries)
    )
    if not (
        has_native_latex
        and cfg.materials.latex_translucent_prereq_zip
        and cfg.materials.latex_use_prereq_queues
        and cfg.paths.hd2_game_data
    ):
        return None
    try:
        prereq_out = build.out_dir / f"{build.safe_name}_prereq_ee6b1ba7e22d71ed.zip"
        prereq = build_translucent_prerequisite_zip(
            output_zip=prereq_out,
            game_data_dir=Path(cfg.paths.hd2_game_data),
            hd2mod_exe=Path(cfg.paths.hd2mod_exe) if cfg.paths.hd2mod_exe else None,
            cache_dir=build.work_dir / "_tex_cache" / "_carrier_cache",
        )
        build.hd2_logs.append(f"Built shared translucent prerequisite ZIP: {prereq}")
        return prereq
    except Exception as exc:
        build.warnings.append(
            "Translucent render_config prerequisite ZIP export failed: "
            f"{exc} — materials are routed to the s2h_translucent_* queues, so this build must not be "
            "delivered; run `python -m skyrim_to_hd2 refresh-prereq -c <config>` and rebuild."
        )
        return None


def _build_route_b_prereq_stage(build: _RouteBBuild) -> None:
    """Build the shared translucent-renderer prerequisite zip before the import stage needs its path."""
    build.prereq_zip_path = _build_translucent_prereq_zip(build)


def _import_route_b_stage(build: _RouteBBuild) -> None:
    """Import the built packages into the HD2ModManager library (plan-gated, replacing the old copy).

    `hd2mod import apply` only ever ADDS a node, so `hd2.import_replace` (default true) deletes the
    previous build's node with the same manifest `Name` first — that is what makes a rebuild update
    in place instead of piling up `_2` folders.

    `hd2.import_target` picks which armor package goes in: `auto` takes the IAS patch whenever an
    IAS track was produced (the native package is the no-IAS fallback and must not be enabled
    alongside it), `native` / `ias_patch` force one, `all` imports both, `none` skips. The
    translucent prerequisite zip is always appended when present because it never collides with an
    armor slot. The IAS `.hd2irpack.zip` is deliberately NOT imported here: the IAS library has no
    command-line entry point and must be deployed through the IAS manager UI.
    """
    cfg = build.cfg
    if not cfg.hd2.auto_import:
        return
    target = (cfg.hd2.import_target or "auto").strip().lower()
    if target == "none":
        build.hd2_logs.append("Auto-import skipped: hd2.import_target = none")
        return

    ias2_zip = getattr(build.ias_res, "ias2_zip_path", None) if build.ias_res else None
    ias_patch_zip = getattr(build.ias_res, "ias_patch_zip_path", None) if build.ias_res else None
    sources = resolve_import_sources(
        cfg,
        mode=build.mode,
        ias2_zip=ias2_zip,
        ias_patch_zip=ias_patch_zip,
        native_zip=build.native_zip_path,
        prereq_zip=build.prereq_zip_path,
    )
    if not sources:
        build.hd2_logs.append("Auto-import skipped: no importable package was produced")
        return

    summary = import_sources_to_library(cfg, sources, build.out_dir, cfg.hd2.add_to_profile)
    build.import_result = summary
    if summary.get("skipped"):
        build.hd2_logs.append(f"Auto-import skipped: {summary['skipped']}")
        return
    for entry in summary.get("sources", []):
        name = Path(entry.get("source", "?")).name
        if entry.get("error"):
            build.hd2_logs.append(f"Auto-import failed for {name}: {entry['error']}")
        elif entry.get("applied"):
            build.hd2_logs.append(f"Imported into HD2ModManager library: {name}")
        else:
            build.hd2_logs.append(
                f"Import plan validated for {name} (pass --import-apply or set hd2.confirm_import=true to apply)"
            )


def _write_route_b_report(build: _RouteBBuild):
    """Write `build_report.json` for the route-B build."""
    from .pipeline import BuildReport

    cfg = build.cfg
    bl_res = build.bl_res
    ias_res = build.ias_res

    total_outfit_v = sum(g["vertices"] for g in bl_res["outfit_groups"])
    total_outfit_t = sum(g["triangles"] for g in bl_res["outfit_groups"])
    translucent_prereq_zip_path = build.prereq_zip_path

    report = BuildReport(
        name=cfg.name,
        output_dir=str(build.out_dir),
        vpk_path=str(build.base_mod.body_patch_path),
        source_preview_path=build.source_preview_path,
        hd2_preview_path=build.hd2_preview_path,
        ias_preview_path=build.ias_preview_path,
        ias_custom_skeleton=build.used_ias_custom_rig,
        output_mode=build.mode,
        native_patch_dir=str(build.native_staging) if (build.mode in ("both", "native") and build.native_staging) else None,
        native_zip_path=str(build.native_zip_path) if build.native_zip_path else None,
        hd2_patch_path=str(build.native_patch_file),
        translucent_prereq_zip_path=str(translucent_prereq_zip_path) if translucent_prereq_zip_path else None,
        ias_armor=build.effective_armor,
        native_armors=[build.effective_armor] + [p["target_armor"].code for p in build.extra_armor_plans],
        ias_patch_dir=str(ias_res.ias_patch_dir) if (ias_res and ias_res.ias_patch_dir) else None,
        ias_patch_zip_path=str(ias_res.ias_patch_zip_path) if (ias_res and ias_res.ias_patch_zip_path) else None,
        ias_irpack_path=str(ias_res.irpack_zip_path) if (ias_res and ias_res.irpack_zip_path) else None,
        ias2_zip_path=str(ias_res.ias2_zip_path) if (ias_res and ias_res.ias2_zip_path) else None,
        ias_validation=ias_res.validation if ias_res else {},
        ias2_validation=ias_res.ias2_validation if ias_res else {},
        bodyslide_preset_body=build.body_bs.name if build.body_bs else None,
        bodyslide_preset_outfit=build.outfit_bs.name if build.outfit_bs else None,
        bodyslide_morphed_sets=build.morphed_sets_log,
        total_vertices=int(bl_res["extracted_body_vertices"] + total_outfit_v),
        total_triangles=int(bl_res["extracted_body_triangles"] + total_outfit_t),
        bone_count=len(build.hd2_bone_pos) + build.ias_jiggle_count,
        jiggle_bone_count=build.ias_jiggle_count,
        culled_body_triangles=int(bl_res["trimmed_leg_faces"]),
        parts=build.payload_stage.parts_report,
        materials=[{"name": k, "material_id_hex": f"0x{v:016x}"} for k, v in sorted(build.mat_name_to_id.items())],
        hd2_logs=build.hd2_logs,
        import_result=build.import_result,
        package_compression=build.compression_results,
        warnings=build.warnings,
    )
    (build.out_dir / "build_report.json").write_text(
        json.dumps(report.__dict__, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report
