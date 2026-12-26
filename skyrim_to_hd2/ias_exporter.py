"""HD2 Integrated Armor System (IAS) dual-package exporter & native C++ DLL validator.

Produces the two IAS packages directly from our vpk2patch Units while preserving native output:
1. `<out_dir>/<name>_ias_patch/`:
   - `<body_archive>.patch_0` (+ `.gpu_resources`): Stingray `.package` + published body Units + hidden dummies
   - `<helmet_archive>.patch_0` (+ `.gpu_resources`): Stingray `.package` + published head Unit
   - `9ba626afa44a3aa3.patch_0` (+ `.gpu_resources`): All converted textures & materials
2. `<out_dir>/<name>.hd2irpack.zip`:
   - `mod_group.json` (`HD2RuntimeGroup1`, exact SHA256 manifest)
   - `HD2IndependentRig/<project>.<archive>.rigbin` (`HD2IRG1`, CRC32 verified)
   - `HD2IndependentRig/<project>.<archive>.<Slot>.<unit>.hd2phys` (`HD2PHY1`, CRC32 verified)
   - `HD2IndependentRig/owned_<id>.isolation.ini` (body & helmet independent unit isolation routes)

Automatically validates the generated `.hd2irpack.zip` against IAS's own native C++ runtime DLL
(`hd2ias_native_bridge_pluginw64_release.dll` via `Core` + `PanelCatalog`) when available.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Any, Callable
import uuid
import zipfile
import zlib
import numpy as np

from .config import ProjectConfig


TYPE_UNIT = 0xE0A48D0BE9A7453F
TYPE_PACKAGE = 0xAD9C6D9ED1E5E77A

# ── Stingray Unit Stream#0 vertex component formats ───────────────────────────
#
# Only formats this project can read *and* write back at the same byte width may be
# touched in place. Third-party donor mods really do carry `BONE_WEIGHT = fmt 29`
# (`vec4_1010102`, 4 bytes, seen in some custom avatar mods); decoding it as the usual 8-byte
# `half4` reads 4 bytes of the neighbouring `BONE_INDEX` component (negative weights and
# NaNs) and writing it back 8 bytes wide clobbers those bone indices — silent skinning
# corruption that still passes `hd2mod import patch inspect`. Any Unit whose component
# formats fall outside these sets must be left untouched, never mis-decoded.
UNIT_POS_FMT_SUPPORTED = (2,)  # 12 B `float3`
UNIT_NRM_FMT_SUPPORTED = (30,)  # 4 B octahedral
UNIT_BW_FMT_SUPPORTED = (35, 3)  # 8 B `half4` / 16 B `float4`
UNIT_BI_FMT_SUPPORTED = (28, 24)  # 4 B `u8x4` / 16 B `u32x4`
UNIT_BW_BYTES = {35: 8, 3: 16}
# `fmt 28` bone indices spend one byte per slot, so a palette wider than 256 wraps silently.
UNIT_BONE_INDEX_PALETTE_MAX = 256

PATCH_TOC_MAGIC = 4026531857
PATCH_ENTRY_SIZE = 80
PATCH_TYPE_SIZE = 32
PATCH_ALIGN = 64

# Map HD2ModManager custom-model slot index -> IAS part slot name
CUSTOM_MODEL_SLOT_TO_IAS = {
    0: "Head",
    2: "Torso",
    3: "Hips",
    4: "LeftLeg",
    5: "RightLeg",
    6: "LeftArm",
    7: "RightArm",
}


def murmur64_hd2(name: str) -> int:
    """Full 64-bit Stingray MurmurHash64A (matches Hd2NameHash.Hash64)."""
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
    return h


def fnv1a_64(name: str) -> int:
    """Standard 64-bit FNV-1a hash used by IAS HD2PHY1 joint records."""
    h = 0xCBF29CE484222325
    for b in name.encode("utf-8"):
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def murmur32_hd2(name: str) -> int:
    """HD2 / Stingray bone name hash = high 32 bits of Stingray MurmurHash64A (matches Hd2NameHash.Of)."""
    return (murmur64_hd2(name) >> 32) & 0xFFFFFFFF


def _stable_u64(seed: str) -> int:
    d = hashlib.sha256(seed.encode("utf-8")).digest()
    val = struct.unpack_from("<Q", d, 0)[0]
    # Keep non-zero and distinct from low integers
    return val | 0x0100000000000001


# ── Patch TOC Reader & Writer (matches HD2ModManager PatchArchiveWriter.cs) ──

@dataclass
class PatchEntryPayload:
    file_id: int
    type_id: int
    toc_data: bytes
    stream_data: bytes = b""
    gpu_data: bytes = b""
    unk1: int = 0
    unk2: int = 0
    unk3: int = 0
    unk4: int = 0


def parse_patch_toc(patch_path: Path) -> tuple[bytes, int, list[PatchEntryPayload]]:
    """Read an HD2 `.patch_0` triad into (raw_header_prefix, type_offset, entries)."""
    toc = patch_path.read_bytes()
    stream_p = Path(str(patch_path) + ".stream")
    gpu_p = Path(str(patch_path) + ".gpu_resources")
    stream_bytes = stream_p.read_bytes() if stream_p.is_file() else b""
    gpu_bytes = gpu_p.read_bytes() if gpu_p.is_file() else b""

    magic, num_types, num_files = struct.unpack_from("<III", toc, 0)
    if magic != PATCH_TOC_MAGIC:
        raise ValueError(f"Invalid HD2 patch TOC magic in {patch_path}: {magic}")

    def _score(type_off: int) -> int:
        ent_off = type_off + num_types * PATCH_TYPE_SIZE
        if len(toc) < ent_off + num_files * PATCH_ENTRY_SIZE:
            return -(1 << 60)
        declared = 0
        types_seen = set()
        for i in range(num_types):
            o = type_off + i * PATCH_TYPE_SIZE
            types_seen.add(struct.unpack_from("<Q", toc, o + 8)[0])
            declared += struct.unpack_from("<Q", toc, o + 16)[0]
        sc = 1000 if declared == num_files else 0
        for i in range(num_files):
            o = ent_off + i * PATCH_ENTRY_SIZE
            if struct.unpack_from("<Q", toc, o + 8)[0] in types_seen:
                sc += 10
        return sc

    type_off = 72 if (num_types > 0 and _score(72) >= _score(60)) else 60
    ent_off = type_off + num_types * PATCH_TYPE_SIZE

    out: list[PatchEntryPayload] = []
    for i in range(num_files):
        o = ent_off + i * PATCH_ENTRY_SIZE
        fid, tid, toff, soff, goff, u1, u2 = struct.unpack_from("<7Q", toc, o)
        tsz, ssz, gsz, u3, u4, _eidx = struct.unpack_from("<6I", toc, o + 56)
        out.append(PatchEntryPayload(
            file_id=fid,
            type_id=tid,
            toc_data=toc[toff : toff + tsz],
            stream_data=stream_bytes[soff : soff + ssz] if ssz else b"",
            gpu_data=gpu_bytes[goff : goff + gsz] if gsz else b"",
            unk1=u1,
            unk2=u2,
            unk3=u3,
            unk4=u4,
        ))
    return toc[:type_off], type_off, out


def write_patch_triad(
    output_patch_path: Path,
    header_prefix: bytes,
    entries: list[PatchEntryPayload],
    type_template: bytes | None = None,
) -> Path:
    """Write a clean HD2 `.patch_0` (+ `.gpu_resources` / `.stream`) triad matching PatchArchiveWriter.cs."""
    # Group entries by type_id in deterministic order (package first, then sorted)
    type_order: list[int] = []
    seen_t: set[int] = set()
    for e in sorted(entries, key=lambda x: (0 if x.type_id == TYPE_PACKAGE else 1, x.type_id, x.file_id)):
        if e.type_id not in seen_t:
            seen_t.add(e.type_id)
            type_order.append(e.type_id)

    ordered: list[PatchEntryPayload] = []
    for tid in type_order:
        group = [e for e in entries if e.type_id == tid]
        group.sort(key=lambda x: x.file_id)
        ordered.extend(group)

    num_types = len(type_order)
    num_files = len(ordered)
    type_off = len(header_prefix)

    hdr = bytearray(type_off + num_types * PATCH_TYPE_SIZE)
    hdr[:type_off] = header_prefix
    struct.pack_into("<II", hdr, 4, num_types, num_files)

    counts = {tid: sum(1 for e in ordered if e.type_id == tid) for tid in type_order}
    for i, tid in enumerate(type_order):
        trec = bytearray(type_template if (type_template and len(type_template) == PATCH_TYPE_SIZE) else PATCH_TYPE_SIZE)
        struct.pack_into("<QQII", trec, 8, tid, counts[tid], 16, 64)
        hdr[type_off + i * PATCH_TYPE_SIZE : type_off + (i + 1) * PATCH_TYPE_SIZE] = trec

    ent_off = len(hdr)
    toc_buf = bytearray(ent_off + num_files * PATCH_ENTRY_SIZE)
    toc_buf[:ent_off] = hdr

    stream_buf = bytearray()
    gpu_buf = bytearray()
    gpu_dedup: dict[tuple[int, bytes], int] = {}
    gpu_size_counts: dict[int, int] = {}
    for e in ordered:
        if e.gpu_data:
            sz_g = len(e.gpu_data)
            gpu_size_counts[sz_g] = gpu_size_counts.get(sz_g, 0) + 1

    def _pad64(buf: bytearray) -> None:
        rem = len(buf) % PATCH_ALIGN
        if rem:
            buf.extend(b"\x00" * (PATCH_ALIGN - rem))

    for idx, e in enumerate(ordered):
        t_pos = len(toc_buf)
        toc_buf.extend(e.toc_data)

        s_pos = 0
        if e.stream_data:
            _pad64(stream_buf)
            s_pos = len(stream_buf)
            stream_buf.extend(e.stream_data)

        g_pos = 0
        if e.gpu_data:
            sz_g = len(e.gpu_data)
            if gpu_size_counts.get(sz_g, 0) > 1:
                g_key = (sz_g, hashlib.blake2b(e.gpu_data, digest_size=16).digest())
                if g_key in gpu_dedup:
                    g_pos = gpu_dedup[g_key]
                else:
                    _pad64(gpu_buf)
                    g_pos = len(gpu_buf)
                    gpu_buf.extend(e.gpu_data)
                    gpu_dedup[g_key] = g_pos
            else:
                _pad64(gpu_buf)
                g_pos = len(gpu_buf)
                gpu_buf.extend(e.gpu_data)

        eo = ent_off + idx * PATCH_ENTRY_SIZE
        struct.pack_into(
            "<7Q6I",
            toc_buf,
            eo,
            e.file_id,
            e.type_id,
            t_pos,
            s_pos,
            g_pos,
            e.unk1,
            e.unk2,
            len(e.toc_data),
            len(e.stream_data),
            len(e.gpu_data),
            e.unk3,
            e.unk4,
            idx + 1,
        )

    min_toc = num_files * 256
    if len(toc_buf) < min_toc:
        toc_buf.extend(b"\x00" * (min_toc - len(toc_buf)))

    output_patch_path.parent.mkdir(parents=True, exist_ok=True)
    output_patch_path.write_bytes(bytes(toc_buf))

    gpu_path = Path(str(output_patch_path) + ".gpu_resources")
    stream_path = Path(str(output_patch_path) + ".stream")
    if gpu_buf:
        gpu_path.write_bytes(bytes(gpu_buf))
    elif gpu_path.exists():
        gpu_path.unlink()
    if stream_buf:
        stream_path.write_bytes(bytes(stream_buf))
    elif stream_path.exists():
        stream_path.unlink()

    return output_patch_path


def build_stingray_package_bytes(existing_assets: list[tuple[int, int]], extra_unit_ids: list[int]) -> bytes:
    """Build a Stingray `.package` (0xad9c6d9ed1e5e77a) entry appending our published Unit IDs."""
    pairs = list(existing_assets)
    seen = set(pairs)
    for uid in extra_unit_ids:
        key = (TYPE_UNIT, uid)
        if key not in seen:
            seen.add(key)
            pairs.append(key)
    buf = bytearray(16 + len(pairs) * 16)
    struct.pack_into("<IIQ", buf, 0, 1, 0x3D2D9524, len(pairs))
    for i, (tid, fid) in enumerate(pairs):
        struct.pack_into("<QQ", buf, 16 + i * 16, tid, fid)
    return bytes(buf)


# ── Unit TransformInfo Reader (matches UnitMeshReader.cs) ───────────────────

@dataclass
class UnitNodeTransform:
    index: int
    name_hash: int
    parent_idx: int
    local_rot3x3: tuple[float, ...]  # 9 floats (row-major)
    local_pos: tuple[float, float, float]
    world_mat16: tuple[float, ...]   # 16 floats (row-vector, pos at 12,13,14)


def read_unit_transform_info(unit_toc: bytes) -> list[UnitNodeTransform]:
    """Read TransformInfo nodes from an HD2 Stingray Unit `toc.bin`."""
    if len(unit_toc) < 0x38:
        return []
    t_off = struct.unpack_from("<I", unit_toc, 0x34)[0]
    if t_off == 0 or t_off == 0xFFFFFFFF or t_off + 16 > len(unit_toc):
        return []
    count = struct.unpack_from("<I", unit_toc, t_off)[0]
    local_off = t_off + 16
    mat_off = local_off + count * 64
    ent_off = mat_off + count * 64
    hash_off = ent_off + count * 4
    if hash_off + count * 4 > len(unit_toc):
        return []

    nodes: list[UnitNodeTransform] = []
    for i in range(count):
        lo = local_off + i * 64
        lvals = struct.unpack_from("<16f", unit_toc, lo)
        rot9 = lvals[:9]
        pos3 = (lvals[9], lvals[10], lvals[11])
        mo = mat_off + i * 64
        w16 = struct.unpack_from("<16f", unit_toc, mo)
        _inc, parent_idx = struct.unpack_from("<HH", unit_toc, ent_off + i * 4)
        nhash = struct.unpack_from("<I", unit_toc, hash_off + i * 4)[0]
        nodes.append(UnitNodeTransform(
            index=i,
            name_hash=nhash,
            parent_idx=parent_idx,
            local_rot3x3=rot9,
            local_pos=pos3,
            world_mat16=w16,
        ))
    return nodes


# ── IAS Armor Catalog & Reference Source Table ──────────────────────────────

@dataclass
class IasArmorTarget:
    code: str
    body_label: str
    body_archive: str
    body_equipment: str
    helmet_label: str
    helmet_archive: str
    helmet_equipment: str
    body_slots: dict[str, list[str]]   # slot_name -> [vanilla_unit_hex, ...]
    helmet_slots: dict[str, list[str]]  # "Head" -> [vanilla_unit_hex, ...]


def _find_ias_armor_assets_zip(cfg: ProjectConfig) -> Path:
    """Legacy IAS 1.x metadata archive (`ExternalRuntime/ArmorAssets.zip`)."""
    ias_root = Path(cfg.paths.ias_root)
    zp = ias_root / "ExternalRuntime" / "ArmorAssets.zip"
    if not zp.is_file():
        raise FileNotFoundError(f"IAS ArmorAssets.zip not found at {zp}")
    return zp


def _worker_zip_candidates(cfg: ProjectConfig) -> list[Path]:
    """Candidate `Worker.zip` paths across standalone IAS 2.0 and HD2ModManager's bundled worker."""
    cands: list[Path] = []
    ias_raw = str(cfg.paths.ias_root or "").strip()
    if ias_raw:
        cands.append(Path(ias_raw) / "app" / "Assets" / "Patch" / "Worker.zip")
    mgr_raw = str(cfg.paths.hd2_manager_root or "").strip()
    if mgr_raw:
        mgr = Path(mgr_raw)
        cands.extend([
            mgr / "ias" / "worker" / "Worker.zip",
            mgr / "ias" / "Worker.zip",
            mgr / "ias" / "worker" / "app" / "Assets" / "Patch" / "Worker.zip",
        ])
    return cands


def _worker_dir_candidates(cfg: ProjectConfig) -> list[Path]:
    """Candidate unpacked IAS 2.0 worker directories (e.g. `HD2ModManager\\ias\\worker`)."""
    cands: list[Path] = []
    mgr_raw = str(cfg.paths.hd2_manager_root or "").strip()
    if mgr_raw:
        mgr = Path(mgr_raw)
        cands.extend([
            mgr / "ias" / "worker",
            mgr / "ias" / "worker" / "app" / "Assets" / "Patch" / "Worker",
            mgr / "ias",
        ])
    ias_raw = str(cfg.paths.ias_root or "").strip()
    if ias_raw:
        cands.append(Path(ias_raw) / "app" / "Assets" / "Patch" / "Worker")
    return cands


def _find_stock_catalog_in_dir(worker_dir: Path) -> Path | None:
    if not worker_dir.is_dir():
        return None
    for rel in (
        Path("converter") / "examples" / "stock_catalog.json",
        Path("examples") / "stock_catalog.json",
        Path("stock_catalog.json"),
    ):
        cand = worker_dir / rel
        if cand.is_file():
            return cand
    for hit in sorted(worker_dir.rglob("stock_catalog.json")):
        if hit.is_file():
            return hit
    return None


def _find_ias_worker_source(cfg: ProjectConfig) -> tuple[str, Path, Path] | None:
    """Locate IAS 2.0 worker metadata as `("zip", zip_path, zip_path)` or `("dir", stock_catalog_json, worker_dir)`."""
    for zp in _worker_zip_candidates(cfg):
        if zp.is_file():
            return ("zip", zp, zp)
    for wd in _worker_dir_candidates(cfg):
        cat_p = _find_stock_catalog_in_dir(wd)
        if cat_p is not None:
            return ("dir", cat_p, wd)
    return None


def _find_ias_worker_zip(cfg: ProjectConfig) -> Path | None:
    """IAS 2.0 converter toolchain (`Worker.zip`), checking `ias_root` and `hd2_manager_root/ias`."""
    for zp in _worker_zip_candidates(cfg):
        if zp.is_file():
            return zp
    return None


# HD2 equipment cell index -> IAS part slot. Cross-checked against a real `ArmorAssets.zip`
# `metadata/parts.json` (A-9 / DP-8 / B-01 / CE-101 resolve identically): the armor-specific
# cells are 12..17, cell 2 carries the chest armour overlay and cell 0 the helmet.
_IAS2_CELL_TO_SLOT = {
    0: "Head",
    2: "Torso_Armor",
    12: "Torso",
    13: "Hips",
    14: "LeftLeg",
    15: "RightLeg",
    16: "LeftArm",
    17: "RightArm",
}
# `stock_contracts[].recipes[].shape` -> `parts.json` `resource_profile`.
_IAS2_SHAPE_TO_PROFILE = {0: "Stocky", 1: "Slim", 3: "Shared"}

_BUNDLED_SOURCE_TABLE_PATH = Path(__file__).resolve().parent / "data" / "ias_source_63.json"
_bundled_source_table_cache: dict[str, Any] | None = None
_ias_catalog_cache: dict[tuple[Any, ...], "_IasCatalog"] = {}


@dataclass
class _IasCatalog:
    """Armor catalog normalized from either the 1.x metadata ZIP or the 2.0 `Worker.zip`."""

    mode: str  # "assets" | "worker"
    equipment: dict[str, list[dict[str, Any]]]  # "body"/"helmet" -> [{"label","key","archive"}]
    items: dict[str, dict[str, Any]]  # armor code -> {"slots": {slot: [{"unit_id": int, "resource_profile": str}]}}
    stock_source_archives: dict[str, str]  # unit hex -> archive hex
    names: list[str]
    hashes: list[int]
    contracts: list[dict[str, Any]] = field(default_factory=list)


def _load_bundled_source_table_63() -> dict[str, Any] | None:
    """Read the repo-shipped 63-bone reference table (names / hashes / 7,560-byte rest block)."""
    global _bundled_source_table_cache
    if _bundled_source_table_cache is not None:
        return _bundled_source_table_cache
    if not _BUNDLED_SOURCE_TABLE_PATH.is_file():
        return None
    try:
        raw = json.loads(_BUNDLED_SOURCE_TABLE_PATH.read_text(encoding="utf-8"))
        block = base64.b64decode(str(raw["source_block_b64"]))
        names = [str(n) for n in raw["names"]]
        hashes = [int(h) for h in raw["hashes"]]
        if len(names) != 63 or len(hashes) != 63 or len(block) != 63 * 120:
            return None
        _bundled_source_table_cache = {"names": names, "hashes": hashes, "block": block}
        return _bundled_source_table_cache
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _build_catalog_from_stock_catalog(data: dict[str, Any]) -> tuple[dict, dict, dict, list]:
    """Rebuild the 1.x `equipment.json` + `parts.json` view from an IAS 2.0 `stock_catalog.json`.

    `stock_descriptions[]` carries `domain` / `archive` / `appearances` / `display_name` (the
    display name starts with the armor code, e.g. `"DP-8 山峦鳞甲"`), and `stock_contracts[]`
    `recipes[]` carry the `shape` (0 = Stocky, 1 = Slim, 3 = Shared) plus one `cell` per piece.
    """
    descriptions = data.get("stock_descriptions") or []
    contracts = data.get("stock_contracts") or []
    equipment: dict[str, list[dict[str, Any]]] = {"body": [], "helmet": []}
    items: dict[str, dict[str, Any]] = {}
    unit_archive: dict[str, str] = {}

    for desc in descriptions:
        domain = str(desc.get("domain", "")).lower()
        if domain not in ("body", "helmet"):
            continue
        display = str(desc.get("display_name", "")).strip()
        archive = str(desc.get("archive", "")).lower()
        appearances = [str(a).lower() for a in (desc.get("appearances") or [])]
        if not display or not archive or not appearances:
            continue
        code = display.split()[0]
        equipment[domain].append({"label": display, "key": appearances[0], "archive": archive})
        slot_map = items.setdefault(code, {"slots": {}})["slots"]
        seen: dict[str, set[str]] = {}

        for contract in contracts:
            if str(contract.get("domain", "")).lower() != domain:
                continue
            if str(contract.get("archive", "")).lower() != archive:
                continue
            if not {str(a).lower() for a in (contract.get("appearances") or [])} & set(appearances):
                continue
            for unit in contract.get("units") or []:
                src = str(unit.get("source", "")).lower()
                if src:
                    unit_archive.setdefault(src, archive)
            for recipe in contract.get("recipes") or []:
                if str(recipe.get("key", "")).lower() not in appearances:
                    continue
                profile = _IAS2_SHAPE_TO_PROFILE.get(int(recipe.get("shape", 3)), "Shared")
                for part in recipe.get("parts") or []:
                    res = str(part.get("resource", "")).lower()
                    if not res:
                        continue
                    cell = int(part.get("cell", -1))
                    slot = _IAS2_CELL_TO_SLOT.get(cell, f"Extra_{cell}")
                    bucket = seen.setdefault(slot, set())
                    if res in bucket:
                        continue
                    bucket.add(res)
                    slot_map.setdefault(slot, []).append(
                        {"unit_id": int(res, 16), "resource_profile": profile}
                    )
                    unit_archive.setdefault(res, archive)

    return equipment, items, unit_archive, contracts


def _read_stock_catalog_from_zip(worker_zip: Path) -> dict[str, Any]:
    with zipfile.ZipFile(worker_zip) as zf:
        for cand in ("converter/examples/stock_catalog.json", "examples/stock_catalog.json", "stock_catalog.json"):
            if cand in zf.namelist():
                return json.loads(zf.read(cand).decode("utf-8"))
        for name in sorted(zf.namelist()):
            if name.endswith("/stock_catalog.json") or name == "stock_catalog.json":
                return json.loads(zf.read(name).decode("utf-8"))
    raise FileNotFoundError(f"stock_catalog.json not found inside {worker_zip}")


def _load_ias_catalog(cfg: ProjectConfig) -> _IasCatalog:
    """Load the armor catalog, falling back to IAS 2.0's `Worker.zip` or `ias/worker` dir."""
    ias_raw = str(cfg.paths.ias_root or "").strip()
    ias_root = Path(ias_raw) if ias_raw else Path()
    assets_zip = (ias_root / "ExternalRuntime" / "ArmorAssets.zip") if ias_raw else Path()
    worker_src = _find_ias_worker_source(cfg)
    if ias_raw and assets_zip.is_file():
        st = assets_zip.stat()
        key: tuple[Any, ...] = ("assets", str(assets_zip), st.st_mtime_ns, st.st_size)
    elif worker_src is not None:
        wkind, wpath, _wroot = worker_src
        st = wpath.stat()
        key = (f"worker_{wkind}", str(wpath), st.st_mtime_ns, st.st_size)
    else:
        checked: list[str] = []
        if ias_raw:
            checked.append(str(assets_zip))
        checked.extend(str(p) for p in _worker_zip_candidates(cfg))
        checked.extend(str(p) for p in _worker_dir_candidates(cfg))
        raise FileNotFoundError(
            "IAS metadata not found; checked: " + ", ".join(checked or ["(paths.ias_root & paths.hd2_manager_root unset)"])
        )
    cached = _ias_catalog_cache.get(key)
    if cached is not None:
        return cached

    bundled = _load_bundled_source_table_63()
    if key[0] == "assets":
        with zipfile.ZipFile(assets_zip) as zf:
            equipment = json.loads(zf.read("metadata/equipment.json").decode("utf-8"))
            parts = json.loads(zf.read("metadata/parts.json").decode("utf-8"))
            source_catalog = json.loads(zf.read("metadata/source_catalog.json").decode("utf-8"))
        names = [str(n) for n in source_catalog["names"]]
        hashes = [int(h) for h in source_catalog["hashes"]]
        catalog = _IasCatalog(
            mode="assets",
            equipment=equipment,
            items=parts.get("items", {}),
            stock_source_archives={
                str(k).lower(): str(v).lower()
                for k, v in (source_catalog.get("stock_source_archives") or {}).items()
            },
            names=names,
            hashes=hashes,
        )
    else:
        assert worker_src is not None
        wkind, wpath, _wroot = worker_src
        if wkind == "zip":
            stock = _read_stock_catalog_from_zip(wpath)
        else:
            stock = json.loads(wpath.read_text(encoding="utf-8"))
        equipment, items, unit_archive, contracts = _build_catalog_from_stock_catalog(stock)
        names = list(bundled["names"]) if bundled else []
        hashes = list(bundled["hashes"]) if bundled else []
        catalog = _IasCatalog(
            mode="worker",
            equipment=equipment,
            items=items,
            stock_source_archives=unit_archive,
            names=names,
            hashes=hashes,
            contracts=contracts,
        )

    _ias_catalog_cache[key] = catalog
    return catalog


def list_ias_armors(cfg: ProjectConfig) -> list[dict[str, Any]]:
    """List vanilla HD2 armors with clean 1-body-archive + 1-helmet-archive IAS layouts."""
    catalog = _load_ias_catalog(cfg)
    stock_arch = catalog.stock_source_archives
    results = []
    for code, p_item in sorted(catalog.items.items()):
        b_eq = next((x for x in catalog.equipment["body"] if x["label"].startswith(code + " ") or x["label"] == code), None)
        h_eq = next((x for x in catalog.equipment["helmet"] if x["label"].startswith(code + " ") or x["label"] == code), None)
        if not b_eq or not h_eq:
            continue
        b_arch = b_eq["archive"].lower()
        h_arch = h_eq["archive"].lower()
        body_u = []
        head_u = []
        for sname, sents in p_item.get("slots", {}).items():
            for ent in sents:
                uhex = f"{int(ent['unit_id']):016x}"
                a = stock_arch.get(uhex, "").lower()
                if sname == "Head" and a == h_arch:
                    head_u.append(uhex)
                elif sname != "Head" and a == b_arch:
                    body_u.append(uhex)
        if body_u and head_u:
            results.append({
                "code": code,
                "body_label": b_eq["label"],
                "body_archive": b_arch,
                "body_key": b_eq["key"],
                "body_units": len(body_u),
                "helmet_label": h_eq["label"],
                "helmet_archive": h_arch,
                "helmet_key": h_eq["key"],
                "helmet_units": len(head_u),
            })
    return results


def resolve_ias_armor(cfg: ProjectConfig, armor_code: str) -> IasArmorTarget:
    """Resolve a target vanilla armor (e.g., 'DP-8', 'AC-1', 'B-08') into exact IAS archives & unit slots."""
    catalog = _load_ias_catalog(cfg)
    stock_arch = catalog.stock_source_archives
    want = armor_code.strip().upper()
    matched_code = None
    for code in catalog.items:
        if code.upper() == want:
            matched_code = code
            break
    if matched_code is None:
        for code in catalog.items:
            if want in code.upper():
                matched_code = code
                break
    if matched_code is None:
        raise ValueError(f"Unknown IAS target armor code {armor_code!r}. Run `list-ias-armors` to see valid codes.")

    b_eq = next((x for x in catalog.equipment["body"] if x["label"].upper().startswith(matched_code.upper() + " ") or x["label"].upper() == matched_code.upper()), None)
    h_eq = next((x for x in catalog.equipment["helmet"] if x["label"].upper().startswith(matched_code.upper() + " ") or x["label"].upper() == matched_code.upper()), None)
    if not b_eq or not h_eq:
        raise ValueError(f"Armor {matched_code!r} does not have both body and helmet entries in the IAS catalog.")

    b_arch = b_eq["archive"].lower()
    h_arch = h_eq["archive"].lower()
    body_slots: dict[str, list[str]] = {}
    helmet_slots: dict[str, list[str]] = {}

    for sname, sents in catalog.items[matched_code].get("slots", {}).items():
        for ent in sents:
            uhex = f"{int(ent['unit_id']):016x}"
            a = stock_arch.get(uhex, "").lower()
            if sname == "Head":
                if a == h_arch:
                    helmet_slots.setdefault("Head", []).append(uhex)
            else:
                if a == b_arch:
                    body_slots.setdefault(sname, []).append(uhex)

    # Deduplicate unit lists preserving order
    for d in (body_slots, helmet_slots):
        for k in list(d.keys()):
            d[k] = list(dict.fromkeys(d[k]))

    if not body_slots or not helmet_slots:
        raise ValueError(f"Armor {matched_code!r} has missing archive-matched units (body={body_slots}, helmet={helmet_slots}).")

    return IasArmorTarget(
        code=matched_code,
        body_label=b_eq["label"],
        body_archive=b_arch,
        body_equipment=b_eq["key"].lower(),
        helmet_label=h_eq["label"],
        helmet_archive=h_arch,
        helmet_equipment=h_eq["key"].lower(),
        body_slots=body_slots,
        helmet_slots=helmet_slots,
    )


def get_armor_slots_metadata(cfg: ProjectConfig, armor_code: str) -> dict[str, list[tuple[str, str]]]:
    """Return `{slot: [(unit_hex, resource_profile), ...]}` for `armor_code`.

    Works against either IAS 1.x `ArmorAssets.zip` or a clean IAS 2.0 install (metadata rebuilt
    from `Worker.zip`'s `stock_catalog.json`), so callers no longer need to read the 1.x ZIP.
    """
    catalog = _load_ias_catalog(cfg)
    want = armor_code.strip().upper()
    matched = next((code for code in catalog.items if code.upper() == want), None)
    if matched is None:
        matched = next((code for code in catalog.items if want in code.upper()), None)
    if matched is None:
        raise ValueError(
            f"Unknown IAS target armor code {armor_code!r}. Run `list-ias-armors` to see valid codes."
        )
    slots: dict[str, list[tuple[str, str]]] = {}
    for slot_name, ents in catalog.items[matched].get("slots", {}).items():
        slots[slot_name] = [
            (f"{int(e['unit_id']):016x}", str(e.get("resource_profile") or "Shared"))
            for e in ents
        ]
    return slots


def iter_armor_unit_sets(cfg: ProjectConfig) -> list[tuple[str, set[str]]]:
    """Yield `(armor_code, {unit_hex, ...})` for every catalog armor (1.x or 2.0 metadata)."""
    catalog = _load_ias_catalog(cfg)
    out: list[tuple[str, set[str]]] = []
    for code, item in sorted(catalog.items.items()):
        hexes = {
            f"{int(ent['unit_id']):016x}"
            for ents in item.get("slots", {}).values()
            for ent in ents
        }
        out.append((code, hexes))
    return out


def _load_ias_source_table_63(cfg: ProjectConfig) -> tuple[bytes, list[str], dict[int, int]]:
    """Load the authoritative 63-bone HD2 avatar source table (63 x 120 bytes) & hash->source_idx map.

    Prefers the canonical 7,560-byte source block of any `HD2IRG1` `.rigbin` under `IAS/Runtime/`,
    then the repo-shipped `data/ias_source_63.json` reference table (a clean IAS 2.0 install has
    no `Runtime/`), and only then a synthetic identity block.
    """
    catalog = _load_ias_catalog(cfg)
    bundled = _load_bundled_source_table_63()
    names: list[str] = list(catalog.names) or (list(bundled["names"]) if bundled else [])
    hashes: list[int] = list(catalog.hashes) or (list(bundled["hashes"]) if bundled else [])
    hash_to_src_idx = {h: i for i, h in enumerate(hashes)}

    # Locate any valid HD2IRG1 .rigbin in IAS Runtime to copy the exact 63 x 120B avatar rest table
    ias_root = Path(cfg.paths.ias_root)
    for rb in sorted((ias_root / "Runtime").rglob("*.rigbin")):
        try:
            raw = rb.read_bytes()
            if len(raw) >= 32 + 63 * 120 and raw[:8] == b"HD2IRG1\x00":
                n_src = struct.unpack_from("<I", raw, 16)[0]
                if n_src == 63:
                    return raw[32 : 32 + 63 * 120], names, hash_to_src_idx
        except OSError:
            continue

    # Bundled reference table: the real HD2 avatar rest pose, so a clean IAS 2.0 install still
    # gets the exact 63 canonical joints instead of degenerate identity matrices.
    if bundled and list(bundled["names"]) == names:
        return bytes(bundled["block"]), names, hash_to_src_idx

    # Last resort: construct 63 x 120B source block with identity matrices
    buf = bytearray()
    for i, nm in enumerate(names):
        nb = nm.encode("ascii")[:63]
        entry = bytearray(120)
        entry[: len(nb)] = nb
        struct.pack_into("<iI", entry, 64, -1, 1 if i == 0 else 0)
        struct.pack_into("<12f", entry, 72, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0)
        buf.extend(entry)
    return bytes(buf), names, hash_to_src_idx


def _load_bone_name_by_hash(cfg: ProjectConfig, extra_names: list[str]) -> dict[int, str]:
    out: dict[int, str] = {}
    # 1. IAS 63 canonical source names (1.x metadata ZIP, else the bundled 2.0 table)
    catalog = _load_ias_catalog(cfg)
    for nm, h in zip(catalog.names, catalog.hashes):
        out[int(h)] = str(nm)

    # 2. HD2ModManager bonehash.txt
    bh = Path(cfg.paths.hd2_manager_root) / "data" / "resources" / "bonehash.txt"
    if bh.is_file():
        for line in bh.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2:
                try:
                    hv = int(parts[0], 16)
                    out.setdefault(hv, parts[1])
                except ValueError:
                    pass

    # 2.5. IAS 2.0 Worker.zip / unpacked worker dir bones.json (4,900+ engine bone hash -> name mappings)
    worker_zip = _find_ias_worker_zip(cfg)
    if worker_zip is not None:
        try:
            with zipfile.ZipFile(worker_zip) as zf:
                bone_member = "bones.json" if "bones.json" in zf.namelist() else next(
                    (n for n in sorted(zf.namelist()) if n.endswith("/bones.json")), None
                )
                if bone_member is not None:
                    bones_map = json.loads(zf.read(bone_member).decode("utf-8"))
                    for hk, bname in bones_map.items():
                        out.setdefault(int(hk), str(bname))
        except Exception:
            pass
    else:
        for wd in _worker_dir_candidates(cfg):
            if not wd.is_dir():
                continue
            bp = wd / "bones.json"
            if not bp.is_file():
                bp = next((p for p in sorted(wd.rglob("bones.json")) if p.is_file()), Path())
            if bp.is_file():
                try:
                    bones_map = json.loads(bp.read_text(encoding="utf-8"))
                    for hk, bname in bones_map.items():
                        out.setdefault(int(hk), str(bname))
                    break
                except Exception:
                    pass

    # 3. Our generated custom/jigglebone names
    for nm in extra_names:
        out[murmur32_hd2(nm)] = nm
    return out


# ── Binary Builders for HD2IRG1 (.rigbin) & HD2PHY1 (.hd2phys) ──────────────

@dataclass
class RigTargetSpec:
    name: str
    parent_target_idx: int
    source_idx: int
    unit_node_idx: int
    flags: int
    local_3x4: tuple[float, ...]  # 12 floats (column-vector 3x4 matching HD2IRG1!)
    world_pos: tuple[float, float, float]
    name_hash: int
    is_custom_physics: bool


def _build_profile_targets_from_unit(
    unit_nodes: list[UnitNodeTransform],
    hash_to_src_idx: dict[int, int],
    hash_to_name: dict[int, str],
    custom_jiggle_hashes: set[int],
) -> tuple[list[RigTargetSpec], int]:
    """Build topological HD2IRG1 targets from a Unit's TransformInfo.

    Includes:
    - All 63-source-mapped bones present in the Unit's TransformInfo (flags=0x0421)
    - All custom jigglebones present in the Unit's TransformInfo (flags=0x0120, source=nearest mapped ancestor!)
    """
    palette_slots = len(unit_nodes)
    node_by_idx = {n.index: n for n in unit_nodes}

    def find_source_ancestor(n_idx: int) -> int:
        cur = n_idx
        seen = set()
        while cur not in seen and cur in node_by_idx:
            seen.add(cur)
            nd = node_by_idx[cur]
            if nd.name_hash in hash_to_src_idx:
                return hash_to_src_idx[nd.name_hash]
            if nd.parent_idx == cur or nd.parent_idx >= len(unit_nodes):
                break
            cur = nd.parent_idx
        return 0  # boss

    # Collect included node indices: every node that is a known source bone OR a custom jigglebone, plus ancestors!
    included: set[int] = set()
    for nd in unit_nodes:
        if nd.name_hash in hash_to_src_idx or nd.name_hash in custom_jiggle_hashes:
            cur = nd.index
            seen = set()
            while cur not in seen and cur in node_by_idx:
                seen.add(cur)
                if node_by_idx[cur].name_hash in hash_to_src_idx or node_by_idx[cur].name_hash in custom_jiggle_hashes:
                    included.add(cur)
                p = node_by_idx[cur].parent_idx
                if p == cur or p >= len(unit_nodes):
                    break
                cur = p

    # Topological order (parent before child; TransformInfo is already parent-before-child)
    ordered_nodes = [nd for nd in unit_nodes if nd.index in included]
    unit_idx_to_tgt_idx: dict[int, int] = {}
    targets: list[RigTargetSpec] = []

    for nd in ordered_nodes:
        # Walk up to nearest included parent
        p_tgt = -1
        cur_p = nd.parent_idx
        seen = {nd.index}
        while cur_p not in seen and cur_p in node_by_idx:
            seen.add(cur_p)
            if cur_p in unit_idx_to_tgt_idx:
                p_tgt = unit_idx_to_tgt_idx[cur_p]
                break
            nxt = node_by_idx[cur_p].parent_idx
            if nxt == cur_p:
                break
            cur_p = nxt

        is_src = nd.name_hash in hash_to_src_idx
        src_idx = hash_to_src_idx[nd.name_hash] if is_src else find_source_ancestor(nd.index)
        is_custom = (not is_src) and (nd.name_hash in custom_jiggle_hashes)
        flags = 0x0421 if is_src else 0x0120
        name = hash_to_name.get(nd.name_hash, f"node_{nd.index}")

        # Convert row-vector local (rot9, pos3) -> column-vector 3x4 for HD2IRG1:
        # Note: HD2 Unit LocalTransform stores row-vector rot3x3 R_row (v' = v * R_row + t),
        # whereas HD2IRG1 stores column-vector 3x4 (R_col = R_row^T, translation in column 3)!
        r = nd.local_rot3x3
        tx, ty, tz = nd.local_pos
        local_3x4 = (
            r[0], r[3], r[6], tx,
            r[1], r[4], r[7], ty,
            r[2], r[5], r[8], tz,
        )
        w16 = nd.world_mat16
        wpos = (w16[12], w16[13], w16[14])

        tgt_idx = len(targets)
        unit_idx_to_tgt_idx[nd.index] = tgt_idx
        targets.append(RigTargetSpec(
            name=name,
            parent_target_idx=p_tgt,
            source_idx=src_idx,
            unit_node_idx=nd.index,
            flags=flags,
            local_3x4=local_3x4,
            world_pos=wpos,
            name_hash=nd.name_hash,
            is_custom_physics=is_custom,
        ))

    return targets, palette_slots


def build_rigbin_bytes(
    source_block_63: bytes,
    profiles: list[tuple[int, int, list[RigTargetSpec]]],  # (published_unit_id, palette_slots, targets)
) -> bytes:
    """Serialize a standalone HD2IRG1 `.rigbin` binary with CRC32."""
    body = bytearray(source_block_63)
    for unit_id, palette_slots, targets in profiles:
        # Profile header (28 bytes)
        body.extend(struct.pack("<QIIIII", unit_id, len(targets), 16, 0, palette_slots, 8))
        # Targets (132 bytes each)
        for t in targets:
            rec = bytearray(132)
            nb = t.name.encode("utf-8")[:63]
            rec[: len(nb)] = nb
            struct.pack_into("<iiIIf", rec, 64, t.parent_target_idx, t.source_idx, t.unit_node_idx, t.flags, 1.0)
            struct.pack_into("<12f", rec, 84, *t.local_3x4)
            body.extend(rec)
        # Profile trailer (16 zero bytes)
        body.extend(b"\x00" * 16)

    crc = zlib.crc32(body) & 0xFFFFFFFF
    hdr = b"HD2IRG1\x00" + struct.pack("<6I", 1, 32, 63, len(profiles), crc, 2)
    return hdr + bytes(body)


def compute_skeleton_fingerprint(palette_slots: int, targets: list[RigTargetSpec]) -> int:
    """Compute the exact 64-bit IAS HD2PHY1 skeleton fingerprint matching hd2ias_native_bridge_plugin."""
    rows: list[tuple[int, int, bytes]] = []
    for t in targets:
        pnode = targets[t.parent_target_idx].unit_node_idx if t.parent_target_idx >= 0 else 0xFFFFFFFF
        rows.append((t.unit_node_idx, pnode, t.name.encode("utf-8")))
    rows.sort(key=lambda r: (r[0], r[1]))

    prime = 0x100000001B3
    mask = 0xFFFFFFFFFFFFFFFF
    h = 0xFD5E31BFADC838A7

    def feed(data: bytes) -> None:
        nonlocal h
        for b in data:
            h = ((h ^ b) * prime) & mask

    feed(struct.pack("<II", palette_slots, len(rows)))
    for node, pnode, nm in rows:
        feed(struct.pack("<II", node, pnode))
        feed(nm)
        h = (h * prime) & mask
    return h


def build_hd2phys_bytes(
    unit_id: int,
    palette_slots: int,
    targets: list[RigTargetSpec],
    stiffness: float = 4.0,
    drag: float = 0.15,
    limit_angle_deg: float = 30.0,
    include_body_colliders: bool = True,
    slot_name: str = "",
    breast_stiffness: float = 14.0,
    breast_drag: float = 0.48,
    breast_gravity: float = -0.45,
    breast_limit_deg: float = 10.0,
    breast_radius: float = 0.035,
) -> bytes | None:
    """Serialize an HD2PHY1 `.hd2phys` file from custom physics chains (+ optional body sphere colliders) inside `targets`.

    Returns None if this unit has no custom physics bones.
    """
    custom_idxs = [i for i, t in enumerate(targets) if t.is_custom_physics]
    if not custom_idxs:
        return None

    # Group custom bones into linear chains rooted at their non-custom parent anchor
    children_of: dict[int, list[int]] = {}
    for i in custom_idxs:
        p = targets[i].parent_target_idx
        if p >= 0:
            children_of.setdefault(p, []).append(i)

    # Chain roots: if dedicated `*_rt` custom anchor bones exist, each `*_rt` is Joint[0] (`sim=0`)
    # and its child is Joint[1] (`sim=1`), matching VRC IAS `Breast_root.L`! Otherwise fall back to
    # custom bones whose parent is canonical.
    anchor_roots = [i for i in custom_idxs if targets[i].name.endswith("_rt") and i in children_of]
    if anchor_roots:
        chains_nodes_list: list[tuple[str, list[int]]] = []
        claimed_sim: set[int] = set()
        for anc_i in anchor_roots:
            for first_sim in children_of.get(anc_i, []):
                def _walk_rt(cur: int, path: list[int]) -> None:
                    ch = [c for c in children_of.get(cur, []) if c not in claimed_sim]
                    if not ch:
                        if len(path) >= 3:
                            sim_part = path[1:]
                            if not any(x in claimed_sim for x in sim_part):
                                claimed_sim.update(sim_part)
                                chains_nodes_list.append((f"{targets[path[1]].name}_chain", path))
                    else:
                        _walk_rt(ch[0], path + [ch[0]])
                _walk_rt(first_sim, [anc_i, first_sim])
        chains_nodes = chains_nodes_list
    else:
        chain_roots = [i for i in custom_idxs if targets[i].parent_target_idx >= 0 and not targets[targets[i].parent_target_idx].is_custom_physics]
        if not chain_roots:
            return None
        chains_nodes = []
        claimed_sim = set()
        for root_i in chain_roots:
            anchor_i = targets[root_i].parent_target_idx

            def walk_branch(cur: int, path: list[int]) -> None:
                ch = [c for c in children_of.get(cur, []) if c not in claimed_sim]
                if not ch:
                    if len(path) >= 3:
                        sim_part = path[1:]
                        if not any(x in claimed_sim for x in sim_part):
                            claimed_sim.update(sim_part)
                            chains_nodes.append((f"{targets[path[1]].name}_chain", path))
                else:
                    walk_branch(ch[0], path + [ch[0]])
            walk_branch(root_i, [anchor_i, root_i])

    # IAS HD2PHY1 requires chains to be strictly sorted by name (UTF-8 lexicographical order)
    chains_nodes.sort(key=lambda item: item[0].encode("utf-8"))
    # Cap to avoid giant configs if a model has dozens of chains
    chains_nodes = chains_nodes[:32]
    if not chains_nodes:
        return None

    base_limit_deg = max(5.0, min(85.0, float(limit_angle_deg)))
    body = bytearray()

    # Precompute exact world rotation matrix for every target bone (column-vector 3x3)
    target_world_R: list[np.ndarray] = [np.eye(3, dtype=np.float64) for _ in targets]
    for idx_t, t_spec in enumerate(targets):
        m34 = np.array(t_spec.local_3x4, dtype=np.float64).reshape(3, 4)
        p_i = t_spec.parent_target_idx
        if 0 <= p_i < idx_t:
            target_world_R[idx_t] = target_world_R[p_i] @ m34[:, :3]
        else:
            target_world_R[idx_t] = m34[:, :3].copy()

    # Build chain table (120 bytes each) and node table (164 bytes each)
    chain_recs = bytearray()
    node_recs = bytearray()
    node_cursor = 0
    sim_joint_spheres: list[tuple[np.ndarray, float]] = []

    for cname, t_indices in chains_nodes:
        low_cn = cname.lower()
        # Only the project-generated bust chains (`phys_breast_l/r`) get the dedicated 乳摇 tuning;
        # route A's real 3BA bones (`L_Breast01`) keep the generic soft-body block below so its
        # already-validated baseline is untouched.
        is_breast = "phys_breast" in low_cn
        is_soft_body = any(k in low_cn for k in ("breast", "boob", "butt"))
        is_tail = "tail" in low_cn
        is_tape = "tape" in low_cn or "strap" in low_cn or "ribbon" in low_cn
        is_jacket_cloth = any(k in low_cn for k in ("jacket", "sleeve", "cloak", "cape"))
        is_loose_cloth = "skirt" in low_cn
        # Per-joint cone ramp as a fraction of the chain half-angle. Shipped VRChat-PhysBone IAS
        # busts ramp 1.00 / 0.183 / 0.363 / 0.547 across root -> Breast_1 -> Breast_2 -> tip, but
        # their mesh rides the OUTER segment. Ours rides the proximal joint (pivot deep in the
        # chest = long lever), so the ramp is inverted: the first simulated joint gets the most
        # travel and the tip only a little, otherwise the bust hinges at the areola instead of
        # swinging as a whole. The generic ramp stays 1.00/0.25/0.75.
        limit_factors: tuple[float, ...] = (1.0, 0.25, 0.75)
        if is_breast:
            c_stiff = max(0.5, min(16.0, float(breast_stiffness)))
            c_drag = max(0.02, min(0.90, float(breast_drag)))
            c_grav_z = float(breast_gravity)
            c_lim_rad = float(np.radians(max(5.0, min(85.0, float(breast_limit_deg)))))
            j_radius = max(0.008, min(0.080, float(breast_radius)))
            limit_factors = (1.0, 0.68, 0.42, 0.12)
        elif is_soft_body:
            c_stiff = max(6.5, float(stiffness) * 1.50)
            c_drag = max(0.22, float(drag) * 1.40)
            c_grav_z = -0.85
            c_lim_rad = float(np.radians(min(base_limit_deg, 18.0)))
            j_radius = 0.022
        elif is_tape:
            # Controlled free-hanging jacket straps/ribbons: toned down from 50.8 deg / k=1.8
            # to 24 deg / k=3.6 / d=0.20 so straps sway naturally without wild whipping.
            c_stiff = max(3.6, float(stiffness) * 0.90)
            c_drag = max(0.20, float(drag) * 1.33)
            c_grav_z = -2.40
            c_lim_rad = float(np.radians(min(24.0, base_limit_deg * 0.70)))
            j_radius = 0.020
        elif is_tail:
            c_stiff = max(2.2, float(stiffness) * 0.65)
            c_drag = max(0.10, float(drag) * 0.85)
            c_grav_z = -1.25
            c_lim_rad = float(np.radians(min(48.0, base_limit_deg * 1.25)))
            j_radius = 0.024
        elif is_jacket_cloth:
            # Gentle jacket hem & sleeve physics (20 deg cone / k=4.8 / d=0.24 vs old 43.8 deg / k=2.8)
            c_stiff = max(4.8, float(stiffness) * 1.20)
            c_drag = max(0.24, float(drag) * 1.60)
            c_grav_z = -2.00
            c_lim_rad = float(np.radians(min(20.0, base_limit_deg * 0.58)))
            j_radius = 0.026
        elif is_loose_cloth:
            c_stiff = max(2.0, float(stiffness) * 0.70)
            c_drag = max(0.10, float(drag) * 0.85)
            c_grav_z = -2.30
            c_lim_rad = float(np.radians(min(45.0, base_limit_deg * 1.25)))
            j_radius = 0.026
        else:
            c_stiff = float(stiffness)
            c_drag = float(drag)
            c_grav_z = -1.80
            c_lim_rad = float(np.radians(base_limit_deg))
            j_radius = 0.028

        crec = bytearray(120)
        cb = cname.encode("utf-8")[:63]
        crec[: len(cb)] = cb
        struct.pack_into(
            "<IIff3f3fIIII",
            crec,
            64,
            node_cursor,
            len(t_indices),
            c_stiff,
            c_drag,
            0.0, 0.0, c_grav_z,
            0.0, 0.0, 0.0,
            1,
            0x7FFFFFFF,
            8,  # solver substeps per frame — 0 silently disables the spring (see caps 0x081)
            0,
        )
        chain_recs.extend(crec)

        for pos_in_chain, ti in enumerate(t_indices):
            t = targets[ti]
            cur_pos = np.array(t.world_pos, dtype=np.float64)
            if pos_in_chain > 0:
                sim_joint_spheres.append((cur_pos, j_radius))
            # Outgoing rest direction in `t`'s local frame for ALL joints (including anchor pos_in_chain == 0
            # so canonical anchors like hips/chest/head orient their cone limit strictly toward Joint[1]!)
            if pos_in_chain + 1 < len(t_indices):
                nxt_pos = np.array(targets[t_indices[pos_in_chain + 1]].world_pos, dtype=np.float64)
                d_world = nxt_pos - cur_pos
            elif pos_in_chain > 0:
                prv_pos = np.array(targets[t_indices[pos_in_chain - 1]].world_pos, dtype=np.float64)
                d_world = cur_pos - prv_pos
            else:
                d_world = np.zeros(3, dtype=np.float64)
            n = float(np.linalg.norm(d_world))
            if n > 1e-6:
                rdir = target_world_R[ti].T @ (d_world / n)
            else:
                rdir = np.array([0.0, 1.0, 0.0])

            nrec = bytearray(164)
            nb = t.name.encode("utf-8")[:63]
            nrec[: len(nb)] = nb
            is_sim = 0 if pos_in_chain == 0 else 1
            f_lim = limit_factors[pos_in_chain] if pos_in_chain < len(limit_factors) else limit_factors[-1]
            stiff_lo = c_lim_rad * f_lim
            wx, wy, wz = t.world_pos
            h64 = fnv1a_64(t.name)
            struct.pack_into(
                "<QIfIff5f3fII3f3ffI",
                nrec,
                64,
                h64,
                t.unit_node_idx,
                j_radius,
                is_sim,
                stiff_lo,
                c_lim_rad,
                1.0, 0.0, 0.0, 1.0, 1.0,
                wx, wy, wz,
                0,
                2 if is_sim else 0,
                float(rdir[0]), float(rdir[1]), float(rdir[2]),
                0.0, 0.0, 0.0,
                1.0,
                0,
            )
            node_recs.extend(nrec)
            node_cursor += 1

    # Optional 188-byte sphere body guard colliders, automatically shrunk/clamped against rest-pose
    # simulated joints so zero joints start inside a collider sphere at frame 0!
    collider_recs = bytearray()
    collider_count = 0
    if include_body_colliders and sim_joint_spheres:
        fixed_by_name = {
            (idx_t, t.name): (idx_t, t)
            for idx_t, t in enumerate(targets)
            if (not t.is_custom_physics) and (t.flags & 0x400) and t.name != "root"
        }
        by_nm = {nm: (idx_t, t) for (idx_t, nm), (_, t) in fixed_by_name.items()}
        if slot_name == "Head":
            want_cols = [
                ("col_01_head", "head", (0.07, 0.0, 0.02), 0.075),
                ("col_02_chest", "chest", (0.05, 0.0, 0.02), 0.085),
            ]
        else:
            want_cols = [
                ("col_01_l_thigh", "l_thigh", (0.18, 0.0, 0.0), 0.072),
                ("col_02_r_thigh", "r_thigh", (0.18, 0.0, 0.0), 0.072),
            ]

        for col_nm, bone_nm, (ox, oy, oz), max_rad in want_cols:
            pair = by_nm.get(bone_nm)
            if pair is None:
                continue
            bt_idx, bt = pair
            col_world = np.array(bt.world_pos, dtype=np.float64) + target_world_R[bt_idx] @ np.array([ox, oy, oz], dtype=np.float64)
            # Ensure strictly positive clearance vs every rest-pose simulated joint!
            safe_rad = float(max_rad)
            for j_pos, j_rad in sim_joint_spheres:
                clearance = float(np.linalg.norm(col_world - j_pos)) - j_rad - 0.008
                if clearance < safe_rad:
                    safe_rad = clearance
            if safe_rad < 0.025:
                continue
            crec_col = bytearray(188)
            cnb = col_nm.encode("utf-8")[:63]
            bnb = bone_nm.encode("utf-8")[:63]
            crec_col[: len(cnb)] = cnb
            crec_col[64 : 64 + len(bnb)] = bnb
            struct.pack_into(
                "<QIIIII3f3fff",
                crec_col,
                128,
                fnv1a_64(bone_nm),
                bt.unit_node_idx,
                0,
                1,
                0x7FFFFFFF,
                0,
                float(ox), float(oy), float(oz),
                0.0, 0.0, 1.0,
                float(safe_rad),
                0.0,
            )
            collider_recs.extend(crec_col)
            collider_count += 1

    body.extend(chain_recs)
    body.extend(node_recs)
    body.extend(collider_recs)

    total_size = 80 + len(body)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    prof_hash = compute_skeleton_fingerprint(palette_slots, targets)
    hdr = bytearray(80)
    hdr[:8] = b"HD2PHY1\x00"
    struct.pack_into(
        "<IIIIQQIIIIIIIfII",
        hdr,
        8,
        1,
        80,
        total_size,
        crc,
        unit_id,
        prof_hash,
        palette_slots,
        len(targets),
        len(chains_nodes),
        node_cursor,
        collider_count,
        0,
        0,
        1.0 / 60.0,
        # capabilities: 0x001 = standard chains, 0x080 = chains carry a substep count. Both are
        # mandatory: with 0x001 alone the DLL rejects `substeps = 8`, and with substeps left at 0
        # it accepts the file but the solver barely moves (measured 0.76 deg of joint deflection
        # under a 16 deg root swing, versus 4.62 deg with 8 substeps).
        0x081,
        0,
    )
    return bytes(hdr) + bytes(body)


def _fetch_vanilla_archive_assets(cfg: ProjectConfig, archive_hex: str) -> list[tuple[int, int]]:
    """Query `hd2mod gamedata extract list all <archive>` for vanilla (typeId, fileId) pairs."""
    hd2mod_exe = Path(cfg.paths.hd2mod_exe)
    manager_root = Path(cfg.paths.hd2_manager_root)
    game_data = _resolve_game_data_dir(cfg)
    if not hd2mod_exe.is_file() or not game_data:
        return []
    pairs: list[tuple[int, int]] = []
    offset = 0
    while True:
        cmd = [
            str(hd2mod_exe), "gamedata", "extract", "list", "all", archive_hex,
            "--game-data", str(game_data),
            "--manager-root", str(manager_root),
            "--limit", "500",
            "--json",
        ]
        if offset > 0:
            cmd += ["--cursor", str(offset)]
        proc = subprocess.run(
            cmd,
            cwd=str(manager_root) if manager_root.is_dir() else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        s = proc.stdout
        i = s.find("{")
        if proc.returncode != 0 or i < 0:
            break
        data = json.loads(s[i:])
        ext = data.get("extraction") or {}
        items = ext.get("items") or []
        for it in items:
            tid = int(str(it["typeId"]), 16)
            fid = int(str(it["fileId"]), 16)
            pairs.append((tid, fid))
        nxt = ext.get("nextCursor")
        if not nxt or not items:
            break
        offset = int(nxt)
    return pairs


def _resolve_game_data_dir(cfg: ProjectConfig) -> Path | None:
    if cfg.paths.hd2_game_data and Path(cfg.paths.hd2_game_data).is_dir():
        return Path(cfg.paths.hd2_game_data)
    # Read from HD2ModManager settings.json
    mgr_raw = str(cfg.paths.hd2_manager_root or "").strip()
    settings_p = (Path(mgr_raw) / "settings.json") if mgr_raw else None
    if settings_p is not None and settings_p.is_file():
        try:
            st = json.loads(settings_p.read_text(encoding="utf-8-sig"))
            for k in ("GameDataPath", "Helldivers2DataPath", "GamePath", "gameDataPath"):
                v = st.get(k)
                if v and Path(v).is_dir():
                    cand = Path(v)
                    if (cand / "data").is_dir():
                        return cand / "data"
                    return cand
        except Exception:
            pass
    env_gd = os.environ.get("SKYRIM_TO_HD2_HD2_GAME_DATA", "").strip()
    if env_gd and Path(env_gd).is_dir():
        return Path(env_gd)
    default_gd = Path(r"C:\Program Files (x86)\Steam\steamapps\common\Helldivers 2\data")
    return default_gd if default_gd.is_dir() else None


def _ias_isolation_id(project_id: str, archive_hex: str) -> str:
    """Compute the exact IAS `owned_<24hex>` isolation ID required by `declared_assembly.py`."""
    arch = archive_hex.lower()
    digest = hashlib.blake2s(f"{project_id}\0{arch}".encode("utf-8"), digest_size=12).hexdigest()
    return f"owned_{digest}"


def _ias_sdk_point_unit_id(project_id: str, archive_hex: str, source_hex: str) -> int:
    """Compute the deterministic 64-bit FileId required by IAS `declared_assembly.py` for non-rig SDK point Units."""
    arch = archive_hex.lower()
    src_dec = str(int(source_hex, 16))
    payload = f"HD2ArmorPoint1\0{project_id}\0{arch}\0{src_dec}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8, person=b"HD2Point").digest()
    return int.from_bytes(digest, "little")


def append_free_point_units(
    project_id: str,
    archive_hex: str,
    patch_entries: list["PatchEntryPayload"],
    extra_unit_ids: list[int],
    hidden_toc: bytes | None,
    hidden_gpu: bytes,
    free_parts: list[Any],
) -> list[int]:
    """Declare every `off`-route SDK point Unit of `free_parts` in the patch & Stingray package.

    `hd2free_*.difference.ini` routes a toggled part to its rig-less point id when switched off,
    and `hd2mod ias convert2` resolves each `free_route` TARGET against the model's declared Units
    ("IAS 路由在模型中找不到对应部件" otherwise). The point Units must therefore exist in
    `<archive>.patch_0` *and* its `0xad9c6d9ed1e5e77a` package before the patch is written.

    Returns the point Unit ids that were newly appended (already-present ids are skipped).
    """
    if not free_parts or not hidden_toc:
        return []
    existing = set(extra_unit_ids)
    appended: list[int] = []
    for part in free_parts:
        for route in part.routes:
            pid = _ias_sdk_point_unit_id(project_id, archive_hex, route.source_hex)
            if pid in existing:
                continue
            existing.add(pid)
            appended.append(pid)
            extra_unit_ids.append(pid)
            patch_entries.append(PatchEntryPayload(
                file_id=pid,
                type_id=TYPE_UNIT,
                toc_data=hidden_toc,
                gpu_data=hidden_gpu,
            ))
    return appended


def stabilize_unit_lod_and_culling_bounds(
    unit_toc: bytes,
    prefer_head: bool = False,
) -> bytes:
    """Re-anchor Stingray `LODGroup` (`0x30`) bounding volumes onto an animated skeleton bone
    (`head` for helmets, `hips` for body/garments), raise LOD0 `max_screen_height` to `10000.0`,
    and expand `LODGroup` + `MeshInfo` culling bounds to an isotropic full-body guard cube.

    Fixes the in-game bug where looking from the side or upward from below pushes the floor
    origin `(0, 0, 0)` out of the camera frustum (or pushes screen projection ratio > 1.0),
    causing Stingray to frustum-cull Head, Torso, Jacket, or Arms whose `LODGroup` bounding
    volume was left attached to a reset `(0, 0, 0)` mesh/culling node!
    """
    if len(unit_toc) < 160:
        return unit_toc
    out = bytearray(unit_toc)
    t_at = struct.unpack_from("<I", out, 0x34)[0]
    if t_at < 0x38 or t_at + 16 > len(out):
        return unit_toc
    ncnt = struct.unpack_from("<I", out, t_at)[0]
    if not (2 <= ncnt <= 256) or t_at + 16 + ncnt * 136 > len(out):
        return unit_toc

    names_off = t_at + 16 + ncnt * 132
    node_hashes = struct.unpack_from(f"<{ncnt}I", out, names_off)
    hash_to_idx = {h: i for i, h in enumerate(node_hashes)}

    preferred_bones = (
        ("head", "neck", "chest", "hips", "boss")
        if prefer_head
        else ("hips", "spine1", "chest", "boss", "head")
    )
    anchor_idx = 0
    for bnm in preferred_bones:
        bh = murmur32_hd2(bnm)
        if bh in hash_to_idx:
            anchor_idx = hash_to_idx[bh]
            break

    half_ext = 1.65
    guard_rad = 2.86  # >= sqrt(3 * 1.65^2) = 2.8579

    # 1. Update `UnreversedLODGroupListData` (`0x30`): LODStep[0] max_screen & BoundingVolume anchor/box
    lod_off = struct.unpack_from("<I", out, 0x30)[0]
    following = [
        struct.unpack_from("<I", out, ho)[0]
        for ho in (0x34, 0x4C, 0x50, 0x54, 0x58, 0x5C, 0x64, 0x70)
    ]
    lod_end = min((x for x in following if x > lod_off and x <= len(out)), default=len(out))
    if 0x40 <= lod_off < lod_end and (lod_end - lod_off) >= 40:
        g_cnt = struct.unpack_from("<I", out, lod_off)[0]
        if 1 <= g_cnt <= 8 and lod_off + 4 + 4 * g_cnt <= lod_end:
            for gi in range(g_cnt):
                g_rel = struct.unpack_from("<I", out, lod_off + 4 + 4 * gi)[0]
                g_at = lod_off + g_rel
                if g_at + 20 > lod_end:
                    continue
                n_bv, n_steps = struct.unpack_from("<II", out, g_at + 12)
                if not (1 <= n_bv <= 16 and 1 <= n_steps <= 16):
                    continue
                if g_at + 20 + 4 * (n_steps + n_bv) > lod_end:
                    continue
                step_offs = struct.unpack_from(f"<{n_steps}I", out, g_at + 20)
                bv_offs = struct.unpack_from(f"<{n_bv}I", out, g_at + 20 + 4 * n_steps)

                for si, so in enumerate(step_offs):
                    s_at = g_at + so
                    if s_at + 16 <= lod_end:
                        s_max, s_min = struct.unpack_from("<ff", out, s_at)
                        if si == 0 and np.isfinite(s_max):
                            struct.pack_into("<f", out, s_at, max(float(s_max), 10000.0))
                        if si == n_steps - 1 and np.isfinite(s_min):
                            struct.pack_into("<f", out, s_at + 4, 0.0)

                for bo in bv_offs:
                    bv_at = g_at + bo
                    if bv_at + 44 <= lod_end:
                        cur_bscale = struct.unpack_from("<f", out, bv_at + 32)[0]
                        safe_bscale = float(cur_bscale) if (np.isfinite(cur_bscale) and 0.5 <= cur_bscale <= 10.0) else 1.0
                        struct.pack_into(
                            "<7fIf",
                            out,
                            bv_at,
                            -half_ext, -half_ext, -half_ext,
                            +half_ext, +half_ext, +half_ext,
                            guard_rad,
                            int(anchor_idx),
                            safe_bscale,
                        )

    # 2. Conservatively union all `MeshInfo.CullingBounds` (both visual LODs & lod=-1 culling proxies)
    mesh_at = struct.unpack_from("<I", out, 0x64)[0]
    if 128 <= mesh_at <= len(out) - 12:
        mcount = struct.unpack_from("<I", out, mesh_at)[0]
        if 1 <= mcount <= 4096 and mesh_at + 4 + mcount * 8 <= len(out):
            for mi in range(mcount):
                moff = struct.unpack_from("<I", out, mesh_at + 4 + mi * 4)[0]
                m_pos = mesh_at + moff
                if m_pos + 64 <= len(out):
                    cb = struct.unpack_from("<7f", out, m_pos + 8)
                    if all(np.isfinite(v) for v in cb):
                        nx0 = min(float(cb[0]), -half_ext)
                        ny0 = min(float(cb[1]), -half_ext)
                        nz0 = min(float(cb[2]), -half_ext)
                        nx1 = max(float(cb[3]), +half_ext)
                        ny1 = max(float(cb[4]), +half_ext)
                        nz1 = max(float(cb[5]), +2.55)
                        nrad = max(float(cb[6]), 3.40)
                    else:
                        nx0, ny0, nz0 = -half_ext, -half_ext, -half_ext
                        nx1, ny1, nz1, nrad = +half_ext, +half_ext, +2.55, 3.40
                    struct.pack_into("<7f", out, m_pos + 8, nx0, ny0, nz0, nx1, ny1, nz1, nrad)

    return bytes(out)


def _normalize_ias_unit_topology(
    unit_toc: bytes,
    unique_mesh_tag: str | None = None,
    protected_hashes: set[int] | None = None,
    stabilize_culling: bool = True,
    prefer_head: bool = False,
) -> bytes:
    """Normalize Stingray Unit TransformInfo links for IAS `scene_catalog.unit_schema` & `unit_geometry.inspect`.

    - Ensures root node 0 (`StingrayEntityRoot`) has `link = 0` (`inc=0, parent=0`).
    - Re-parents any self-linked mesh transform node (`i > 0` with `inc=1, parent=i` emitted by `vpk2patch`)
      to root node 0 (`link = 1`, `inc=1, parent=0`, Identity world transform).
    - Optionally stamps a unique non-zero Murmur32 hash onto the first non-skeleton mesh transform node
      when multiple slots (`Stocky` + `Slim`) share one `vpk2patch` Unit so `visual_assets.compile_assets`
      produces distinct copied Unit aliases.
    - When `stabilize_culling=True`, re-anchors `LODGroup` bounding volumes onto `head`/`hips` and
      expands culling bounds so camera angle/distance changes never cull visible body parts.
    """
    if len(unit_toc) < 128:
        return unit_toc
    t_at = struct.unpack_from("<I", unit_toc, 0x34)[0]
    if t_at < 0x38 or t_at + 16 > len(unit_toc):
        return unit_toc
    ncnt = struct.unpack_from("<I", unit_toc, t_at)[0]
    if not (2 <= ncnt <= 256) or t_at + 16 + ncnt * 136 > len(unit_toc):
        return unit_toc

    out = bytearray(unit_toc)
    links_off = t_at + 16 + ncnt * 128
    names_off = t_at + 16 + ncnt * 132

    struct.pack_into("<I", out, links_off, 0)
    for i in range(1, ncnt):
        lnk = struct.unpack_from("<I", out, links_off + i * 4)[0]
        inc = lnk & 0xFFFF
        par = lnk >> 16
        if inc > 1 or (inc == 1 and (par >= ncnt or par == i)):
            struct.pack_into("<I", out, links_off + i * 4, 1)

    if unique_mesh_tag:
        mesh_at = struct.unpack_from("<I", out, 100)[0]
        if 128 <= mesh_at <= len(out) - 12:
            mcount = struct.unpack_from("<I", out, mesh_at)[0]
            if 1 <= mcount <= 4096 and mesh_at + 4 + mcount * 8 <= len(out):
                protected = protected_hashes or set()
                for mi in range(mcount):
                    moff = struct.unpack_from("<I", out, mesh_at + 4 + mi * 4)[0]
                    mat_pos = mesh_at + moff
                    if mat_pos + 64 <= len(out):
                        xf = struct.unpack_from("<I", out, mat_pos + 48)[0]
                        if 0 < xf < ncnt:
                            cur_h = struct.unpack_from("<I", out, names_off + xf * 4)[0]
                            if cur_h not in protected:
                                new_h = murmur32_hd2(f"{unique_mesh_tag}_m{mi}") or 1
                                while new_h in protected:
                                    new_h = (new_h + 1) & 0xFFFFFFFF or 1
                                struct.pack_into("<I", out, names_off + xf * 4, new_h)
                                break
    res_bytes = bytes(out)
    if stabilize_culling:
        res_bytes = stabilize_unit_lod_and_culling_bounds(res_bytes, prefer_head=prefer_head)
    return res_bytes


def _convert_unit_to_ias_point(unit_toc: bytes, unit_gpu: bytes) -> tuple[bytes, bytes]:
    """Convert a hidden dummy Unit into a strict IAS `validated_point` Unit (`actual=1, face_count=1, all_zero=True`)."""
    toc = bytearray(_normalize_ias_unit_topology(unit_toc, stabilize_culling=False))
    gpu = bytearray(unit_gpu)
    if len(toc) < 128 or not gpu:
        return bytes(toc), bytes(gpu)

    ver = struct.unpack_from("<I", toc, 44)[0]
    stream_at = struct.unpack_from("<I", toc, 92)[0]
    mesh_at = struct.unpack_from("<I", toc, 100)[0]
    fmt_sizes = {0: 4, 1: 8, 2: 12, 3: 16, 4: 4, 24: 16, 28: 4, 29: 4, 30: 4, 33: 4, 35: 8}

    scount = struct.unpack_from("<I", toc, stream_at)[0]
    soffs = struct.unpack_from(f"<{scount}I", toc, stream_at + 4)
    streams_info: list[tuple[int, int, int, int, int, int]] = []
    for so in soffs:
        at = stream_at + so
        cnt = struct.unpack_from("<Q", toc, at + 328)[0]
        verts, stride = struct.unpack_from("<II", toc, at + 352)
        vo, vs, io, isz = struct.unpack_from("<IIII", toc, at + 416)
        cursor = 0
        pos_off = 0
        pos_sz = 12
        for k in range(cnt):
            kind, fmt, _idx, _ = struct.unpack_from("<IIIQ", toc, at + 8 + 20 * k)
            if ver in (1, 10800436, 10800437) and fmt > 16:
                fmt += 4
            sz = fmt_sizes.get(fmt, 4)
            if kind == 0:
                pos_off = cursor
                pos_sz = sz
            cursor += sz
        # Zero EVERY vertex position across EVERY stream (not just vertex 0 of section 0!)
        # so multi-stream / culling-cube placeholder vertices never report a non-zero extent.
        for vi in range(verts):
            p_start = vo + vi * stride + pos_off
            if 0 <= p_start <= len(gpu) - pos_sz:
                gpu[p_start : p_start + pos_sz] = b"\x00" * pos_sz
        # Zero all index bytes so every triangle references local vertex 0 `(0, 0, 0)` (`highest=0 -> actual=1`)
        if 0 <= io <= len(gpu) - isz and isz > 0:
            gpu[io : io + isz] = b"\x00" * isz
        streams_info.append((stride, vo, vs, pos_off, pos_sz, isz))

    # Shrink every mesh section to 1 vertex / 1 degenerate face and tighten CullingBounds
    mcount = struct.unpack_from("<I", toc, mesh_at)[0]
    moffs = struct.unpack_from(f"<{mcount}I", toc, mesh_at + 4)
    for mo in moffs:
        at = mesh_at + mo
        if at + 36 <= len(toc):
            struct.pack_into("<7f", toc, at + 8, -0.0001, -0.0001, -0.0001, 0.0001, 0.0001, 0.0001, 0.0002)
        slot = struct.unpack_from("<I", toc, at + 60)[0]
        secs, sec_off = struct.unpack_from("<II", toc, at + 120)
        if slot < len(streams_info) and secs >= 1:
            # Force section 0 vertex_count=1 & index_count=3 (1 face) and remaining sections 0
            for si in range(secs):
                s_at = at + sec_off + 24 * si
                mat_i, sv_off, _sv_cnt, si_off, _s_cnt, s_unk = struct.unpack_from("<6I", toc, s_at)
                if si == 0:
                    struct.pack_into("<6I", toc, s_at, mat_i, sv_off, 1, si_off, 3, s_unk)
                else:
                    struct.pack_into("<6I", toc, s_at, mat_i, sv_off, 0, 0, 0, s_unk)

    return bytes(toc), bytes(gpu)


def _load_ias_stock_closure_units(
    cfg: ProjectConfig,
    domain: str,
    archive_hex: str,
    equip_hex: str,
) -> list[str]:
    """Return authoritative stock Unit hex IDs for `(domain, archive_hex, equip_hex)`.

    Uses IAS 1.x `ArmorAssets.zip` (`bindings.json` closure ∩ `stock-assembly.json` contracts) and
    falls back to the 2.0 `Worker.zip` `stock_catalog.json` contracts on a clean 2.0 install.
    """
    arch = archive_hex.lower()
    eq_key = equip_hex.lower()
    try:
        zp = _find_ias_armor_assets_zip(cfg)
        with zipfile.ZipFile(zp) as zf:
            bindings = json.loads(zf.read("metadata/bindings.json").decode("utf-8"))
            stock_asm = json.loads(zf.read("metadata/stock-assembly.json").decode("utf-8"))

        closure: set[str] | None = None
        tgt = bindings.get("targets", {}).get(arch)
        if tgt:
            eq_rows = [e for e in tgt.get("equipment", []) if str(e.get("key", "")).lower() == eq_key]
            if eq_rows:
                closure = set.intersection(*({u.lower() for u in e.get("unit_ids", [])} for e in eq_rows))

        contract_units: list[str] = []
        for c in stock_asm.get("stock_contracts", []):
            if (
                str(c.get("domain", "")).lower() == domain.lower()
                and str(c.get("archive", "")).lower() == arch
                and eq_key in {str(a).lower() for a in c.get("appearances", [])}
            ):
                for u in c.get("units", []):
                    src = str(u.get("source", "")).lower()
                    if src and (closure is None or src in closure):
                        contract_units.append(src)
        if contract_units:
            return list(dict.fromkeys(contract_units))
    except Exception:
        pass

    # 2.0 fallback: `stock_catalog.json` contracts carry the appearance's visible pieces under
    # `recipes[].parts[].resource` (the sibling `units[].source` list also carries shared
    # undergarment Units that are NOT part of this armor's own resource closure).
    try:
        catalog = _load_ias_catalog(cfg)
        if catalog.mode == "worker":
            units: list[str] = []
            for c in catalog.contracts:
                if str(c.get("domain", "")).lower() != domain.lower():
                    continue
                if str(c.get("archive", "")).lower() != arch:
                    continue
                if eq_key not in {str(a).lower() for a in c.get("appearances", [])}:
                    continue
                for recipe in c.get("recipes") or []:
                    if str(recipe.get("key", "")).lower() != eq_key:
                        continue
                    for part in recipe.get("parts") or []:
                        res = str(part.get("resource", "")).lower()
                        if res:
                            units.append(res)
            if units:
                return list(dict.fromkeys(units))
    except Exception:
        pass
    return _fetch_vanilla_archive_units(cfg, archive_hex)


def _make_hidden_dummy_unit(
    cfg: ProjectConfig,
    donor_patch: Path,
    donor_unit_id: int,
    ias_point: bool = False,
) -> tuple[bytes, bytes]:
    """Use `hd2mod patch hide-unit` on one donor Unit to obtain a clean, engine-valid hidden dummy Unit."""
    hd2mod_exe = Path(cfg.paths.hd2mod_exe)
    manager_root = Path(cfg.paths.hd2_manager_root)
    with tempfile.TemporaryDirectory(prefix="hd2_hidden_dummy_") as tmp:
        out_dir = Path(tmp)
        key = f"0x{TYPE_UNIT:016x}:0x{donor_unit_id:016x}"
        proc = subprocess.run(
            [
                str(hd2mod_exe), "patch", "hide-unit", str(donor_patch),
                "--keys", key,
                "--output", str(out_dir), "--overwrite",
                "--manager-root", str(manager_root), "--json",
            ],
            cwd=str(manager_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode == 0:
            patches = list(out_dir.glob("*.patch_*"))
            patches = [p for p in patches if not str(p).endswith((".gpu_resources", ".stream"))]
            if patches:
                _, _, ents = parse_patch_toc(patches[0])
                for e in ents:
                    if e.type_id == TYPE_UNIT and e.file_id == donor_unit_id:
                        if ias_point:
                            return _convert_unit_to_ias_point(e.toc_data, e.gpu_data)
                        return e.toc_data, e.gpu_data
    return b"", b""


# ── Native IAS C++ & Companion Metadata Validator ───────────────────────────

def validate_irpack_with_ias_dll(
    cfg: ProjectConfig,
    irpack_zip: Path,
    ias_patch_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate `.hd2irpack.zip` (+ optional `ias_patch_dir`) end-to-end against IAS's native C++ DLL
    AND IAS's full companion assembly/metadata/geometry compiler (`library_catalog` + `declared_assembly`
    + `scene_catalog` + `runtime_bundle` + `unit_geometry`).
    """
    ias_root = Path(cfg.paths.ias_root)
    gen_zip = ias_root / "ExternalRuntime" / "Generator.zip"
    assets_zip = ias_root / "ExternalRuntime" / "ArmorAssets.zip"
    dll_cands = list((ias_root / "Runtime").rglob("hd2ias_native_bridge_pluginw64_release.dll"))
    if not gen_zip.is_file() or not dll_cands:
        # IAS 2.0 ships as plain patches; its runtime (and therefore the C++ frame validator) is not
        # installed, so there is nothing to validate against. Report it as not applicable rather than
        # a failure: the structural gates (`ias inspect2` + `import inspect`) still run on the package.
        return {
            "ok": True,
            "skipped": True,
            "notApplicable": True,
            "reason": "IAS 2.0 packages are plain patches; no offline C++ frame validator to run against",
        }

    dll_path = dll_cands[0]
    dll_sha = hashlib.sha256(dll_path.read_bytes()).hexdigest()

    has_assets_meta = assets_zip.is_file()
    gen_st = gen_zip.stat()
    assets_sig = f"{assets_zip.stat().st_mtime_ns}_{assets_zip.stat().st_size}" if has_assets_meta else "none"
    rt_cache_key = hashlib.sha1(f"{gen_st.st_mtime_ns}_{gen_st.st_size}|{assets_sig}".encode()).hexdigest()[:16]
    rt_cache_dir = Path(tempfile.gettempdir()) / f"skyrim_to_hd2_ias_rt_{rt_cache_key}"
    gen_dir = rt_cache_dir / "gen"
    meta_dir = rt_cache_dir / "meta"
    ready_marker = rt_cache_dir / ".ready"
    if not ready_marker.is_file():
        gen_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(gen_zip) as zf:
            for fn in zf.namelist():
                if fn.startswith("runtime/"):
                    zf.extract(fn, gen_dir)
        meta_dir.mkdir(parents=True, exist_ok=True)
        if has_assets_meta:
            with zipfile.ZipFile(assets_zip) as azf:
                for fn in (
                    "assets.json",
                    "metadata/equipment.json",
                    "metadata/parts.json",
                    "metadata/bindings.json",
                    "metadata/source_catalog.json",
                    "metadata/stock-assembly.json",
                ):
                    if fn in azf.namelist():
                        out_p = meta_dir / Path(fn).name
                        out_p.write_bytes(azf.read(fn))
        ready_marker.write_text("ok", encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="ias_validate_") as tmp:
        td = Path(tmp)

        # Materialize a clean CAS library matching IAS ManagerData/Library layout
        lib_dir = td / "library"
        blobs_dir = lib_dir / "blobs"
        blobs_dir.mkdir(parents=True)
        rig_check_dir = td / "rig_raw"
        rig_check_dir.mkdir()

        bundle_files: list[dict[str, str]] = []
        with zipfile.ZipFile(irpack_zip) as zf:
            mg = json.loads(zf.read("mod_group.json").decode("utf-8"))
            for n in sorted(zf.namelist()):
                if n.startswith("HD2IndependentRig/") and not n.endswith("/"):
                    raw = zf.read(n)
                    fname = Path(n).name
                    (rig_check_dir / fname).write_bytes(raw)
                    bsha = hashlib.sha256(raw).hexdigest()
                    (blobs_dir / bsha).write_bytes(raw)
                    bundle_files.append({"path": f"bin/HD2IndependentRig/{fname}", "sha256": bsha})

        # Verify mod_group.json SHA256 integrity
        for mem in mg.get("members", []):
            for frow in mem.get("files", []):
                fp = rig_check_dir / Path(frow["path"]).name
                if not fp.is_file():
                    return {"ok": False, "error": f"Missing member file {frow['path']} in irpack"}
                actual = hashlib.sha256(fp.read_bytes()).hexdigest()
                if actual != frow["sha256"]:
                    return {"ok": False, "error": f"SHA256 mismatch for {frow['path']}"}

        mod_lib = {
            "schema": "HD2ModLibrary1",
            "entries": [{
                "id": f"sdkgroup.{mg.get('id', 'validate')}",
                "enabled": True,
                "error": None,
                "bundle": {
                    "schema": "HD2ManagedBundle1",
                    "id": f"sdkgroup.{mg.get('id', 'validate')}",
                    "name": mg.get("name", "validate"),
                    "files": bundle_files,
                    "icon_sha256": None,
                },
            }],
        }
        idx_path = td / "mod_library.json"
        idx_path.write_text(json.dumps(mod_lib, ensure_ascii=False, indent=2), encoding="utf-8")
        core_cfg_path = td / "core.json"
        core_cfg_path.write_text(json.dumps({"dll": {"path": str(dll_path), "sha256": dll_sha}}), encoding="utf-8")

        patch_dir_str = str(ias_patch_dir.resolve()) if (ias_patch_dir and ias_patch_dir.is_dir()) else ""
        comp_root_str = str((gen_dir / "runtime" / "companion").resolve())

        # Run IAS native C++ validator + companion declared_assembly & unit_geometry in a clean subprocess
        check_script = td / "_run_check.py"
        check_script.write_text(
            "import ctypes, hashlib, json, sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {comp_root_str!r})\n"
            "from core import Core, Catalog\n"
            "from selection import Selection\n"
            "import library_catalog, assembly_catalog, declared_assembly, scene_catalog, runtime_bundle, unit_geometry, archive_payloads\n"
            f"td = Path({str(td)!r})\n"
            f"meta_dir = Path({str(meta_dir)!r})\n"
            f"dll_path = {str(dll_path)!r}\n"
            f"dll_sha = {dll_sha!r}\n"
            f"has_meta = {bool(has_assets_meta)!r}\n"
            f"patch_dir = {patch_dir_str!r}\n"
            "out_lib = td / 'out_lib'\n"
            "sc = json.loads((meta_dir / 'source_catalog.json').read_text(encoding='utf-8')) if has_meta else None\n"
            "lib_rep = library_catalog.materialize(td / 'mod_library.json', td / 'library', out_lib, td / 'core.json', sc['names'] if sc else None)\n"
            "catalog = json.loads((out_lib / 'catalog.json').read_text(encoding='utf-8'))\n"
            "profiles = json.loads((out_lib / 'profiles.json').read_text(encoding='utf-8'))\n"
            "core = Core(dll_path, out_lib / 'rig', dll_sha)\n"
            "live_frame_ok = False\n"
            "try:\n"
            "    selections = assembly_catalog.enumerate_selections(catalog, out_lib / 'rig', Selection(core))\n"
            "    rb_files = sorted((out_lib / 'rig').glob('*.rigbin'))\n"
            "    if rb_files and core.profiles:\n"
            "        import struct as _st\n"
            "        rb_raw = rb_files[0].read_bytes()\n"
            "        src_rest = []\n"
            "        for _bi in range(63):\n"
            "            src_rest.extend(_st.unpack_from('<12f', rb_raw, 32 + _bi * 120 + 72))\n"
            "        ident12 = [1.,0.,0.,0., 0.,1.,0.,0., 0.,0.,1.,0.]\n"
            "        pkeys = sorted(core.profiles.keys())[:64]\n"
            "        f1 = core.frame(1, [{'instance': 1, 'incarnation': 1, 'actor_class': 1, 'gait_weight': 0.0, 'root': ident12, 'bones': src_rest}], [{'resource': k, 'instance': idx + 10, 'avatar': 1, 'root': ident12, 'animation': src_rest} for idx, k in enumerate(pkeys)])\n"
            "        if not all(r['ok'] for r in f1):\n"
            "            bad = next(r for r in f1 if not r['ok'])\n"
            "            raise ValueError(f'IAS live rest frame retarget failed: {bad}')\n"
            "        name_idx = {nm: i for i, nm in enumerate(core.names)}\n"
            "        rh = list(src_rest[name_idx['r_hand'] * 12 : (name_idx['r_hand'] + 1) * 12])\n"
            "        lh = list(src_rest[name_idx['l_hand'] * 12 : (name_idx['l_hand'] + 1) * 12])\n"
            "        rh[3], rh[7], rh[11] = +0.12, +0.32, 1.32\n"
            "        lh[3], lh[7], lh[11] = -0.05, +0.52, 1.34\n"
            "        f2 = core.frame(2, [{'instance': 1, 'incarnation': 1, 'actor_class': 1, 'gait_weight': 0.85, 'root': ident12, 'bones': src_rest}], [{'resource': k, 'instance': idx + 10, 'avatar': 1, 'root': ident12, 'animation': src_rest, 'action': 1, 'contacts': {0: rh, 1: lh}} for idx, k in enumerate(pkeys)])\n"
            "        if not all(r['ok'] for r in f2):\n"
            "            bad = next(r for r in f2 if not r['ok'])\n"
            "            raise ValueError(f'IAS live gait+rifle IK frame retarget failed: {bad}')\n"
            "        live_frame_ok = True\n"
            "    status = core.status()\n"
            "finally:\n"
            "    core.close()\n"
            "assemblies_cnt = 0\n"
            "checked_units = 0\n"
            "if has_meta:\n"
            "    assets_req = json.loads((meta_dir / 'assets.json').read_text(encoding='utf-8'))['request']\n"
            "    equipment_bytes = (meta_dir / 'equipment.json').read_bytes()\n"
            "    parts = json.loads((meta_dir / 'parts.json').read_text(encoding='utf-8'))\n"
            "    bindings = json.loads((meta_dir / 'bindings.json').read_text(encoding='utf-8'))\n"
            "    stock = json.loads((meta_dir / 'stock-assembly.json').read_text(encoding='utf-8'))\n"
            "    assembly = declared_assembly.compile(catalog, profiles, selections, stock['stock_contracts'], bindings, parts, stock['host'], out_lib / 'rig')\n"
            "    assemblies_cnt = len(assembly['contracts'])\n"
            "    claimed = {(o['domain'], k) for o in catalog['ownership'] for k in o['appearances']}\n"
            "    stock_rows = []\n"
            "    for row in stock['stock_contracts']:\n"
            "        keys = [k for k in row['appearances'] if (row['domain'], k) not in claimed]\n"
            "        if keys:\n"
            "            stock_rows.append(dict(row, appearances=keys, recipes=[r for r in row['recipes'] if r['key'] in keys]))\n"
            "    assembly.update(host=stock['host'], selections=selections, stock_contracts=stock_rows, stock_descriptions=stock['stock_descriptions'], source_fallbacks=stock.get('source_fallbacks', []))\n"
            "    catalog['stock_descriptions'] = stock['stock_descriptions']\n"
            "    cat_bytes = (json.dumps(catalog, ensure_ascii=False, separators=(',', ':')) + '\\n').encode('utf-8')\n"
            "    domains = {r: o['domain'] for o in catalog['ownership'] for r in o.get('required_profiles', [])}\n"
            "    for o in catalog['ownership']:\n"
            "        for row in o['units']:\n"
            "            if row['published'] in profiles:\n"
            "                domains[row['published']] = o['domain']\n"
            "    prof_filtered = {k: profiles[k] for k in domains}\n"
            "    mapping = {'mapping': {k: k for k in prof_filtered}, 'profiles': prof_filtered, 'dependencies': [{'kind': 'unit', 'hash': k} for k in prof_filtered], 'direct_models': True}\n"
            "    map_sha = hashlib.sha256((json.dumps(mapping, ensure_ascii=False, separators=(',', ':')) + '\\n').encode('utf-8')).hexdigest()\n"
            "    scene_catalog.compile_catalog(sc['hashes'], [{'shadow': k, 'original': k, 'domain': 0 if domains[k] == 'body' else 1, 'profile': prof_filtered[k]} for k in sorted(prof_filtered)], direct=True)\n"
            "    runtime_bundle.metadata_files(cat_bytes, equipment_bytes, prof_filtered, assembly, mapping, map_sha, {'schema': 1, 'icons': {}}, str(assets_req.get('build', '1')))\n"
            "    if patch_dir:\n"
            "        UNIT_KIND = 0xe0a48d0be9a7453f\n"
            "        payloads = {}\n"
            "        for pf in sorted(Path(patch_dir).glob('*.patch_0')):\n"
            "            payloads.update(archive_payloads.read(pf))\n"
            "        direct_false_rows = []\n"
            "        seen_visual_aliases = set()\n"
            "        for o in catalog['ownership']:\n"
            "            for row in o['units']:\n"
            "                pub = row['published']\n"
            "                ukey = (int(pub, 16), UNIT_KIND)\n"
            "                if ukey not in payloads:\n"
            "                    raise ValueError(f'Published Unit {pub} missing from IAS patch archive')\n"
            "                m_b, g_b, s_b = payloads[ukey]\n"
            "                prof = profiles.get(pub)\n"
            "                insp = unit_geometry.inspect(m_b, g_b, s_b, prof)\n"
            "                expected_kind = 'rig' if prof is not None else 'validated_point'\n"
            "                if insp['kind'] != expected_kind:\n"
            "                    raise ValueError(f'Unit {pub} geometry kind={insp[\"kind\"]} != {expected_kind}')\n"
            "                checked_units += 1\n"
            "                if prof is not None:\n"
            "                    alias = int.from_bytes(hashlib.sha256(b'hd2ias-copy-unit-v1' + m_b).digest()[:8], 'little')\n"
            "                    if alias in seen_visual_aliases:\n"
            "                        raise ValueError(f'Duplicate visual Unit copy alias for {pub}')\n"
            "                    seen_visual_aliases.add(alias)\n"
            "                    fake_sh = f'{(int(pub, 16) ^ 0x1111111111111111):016x}'\n"
            "                    direct_false_rows.append({'shadow': fake_sh, 'original': pub, 'domain': 0 if o['domain'] == 'body' else 1, 'unit': m_b, 'profile': prof})\n"
            "        if direct_false_rows:\n"
            "            scene_catalog.compile_catalog(sc['hashes'], sorted(direct_false_rows, key=lambda r: r['original']), direct=False)\n"
            "print(json.dumps({'ok': True, 'status': status, 'live_frame_retarget_ok': live_frame_ok, 'profiles': len(profiles), 'assemblies': assemblies_cnt, 'checked_units': checked_units, 'owned_domains': [o['domain'] for o in catalog['ownership']]}))\n",
            encoding="utf-8",
        )
        proc = subprocess.run([sys.executable, str(check_script)], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            return {"ok": False, "error": (proc.stderr or proc.stdout).strip()[:1600]}
        s = proc.stdout.strip()
        idx = s.find("{")
        return json.loads(s[idx:]) if idx >= 0 else {"ok": True, "raw": s}


# ── Main IAS Dual-Package Export Orchestrator ───────────────────────────────

def resolve_ias_output_format(cfg: ProjectConfig) -> str:
    """Resolve `hd2.ias_format` into the effective package format: `"v1"` or `"v2"`.

    `"both"` is returned unchanged (the caller emits the 1.x pair *and* the 2.0 single ZIP).
    `"auto"` prefers IAS 2.0 only when both `hd2mod.exe` and the 2.0 toolchain `Worker.zip`
    are present; a clean 1.x install therefore keeps producing the legacy pair.
    """
    raw = (cfg.hd2.ias_format or "auto").strip().lower()
    if raw in ("v2", "v1", "both"):
        return raw
    if Path(cfg.paths.hd2mod_exe).is_file() and (
        _find_ias_worker_source(cfg) is not None
        or (
            bool(str(cfg.paths.hd2_manager_root or "").strip())
            and (Path(cfg.paths.hd2_manager_root) / "ias" / "worker").is_dir()
        )
    ):
        return "v2"
    return "v1"


def _parse_cli_json(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object (or first dict element of a JSON array) from `hd2mod` CLI output."""
    s = (text or "").strip()
    if not s:
        return None
    idx_obj = s.find("{")
    idx_arr = s.find("[")
    starts = [i for i in (idx_obj, idx_arr) if i >= 0]
    if not starts:
        return None
    decoder = json.JSONDecoder()
    # Try every `{` / `[` candidate in order: bracketed log prefixes (e.g. `[INFO] {...}`)
    # are not JSON, so the first bracket in the output is not necessarily the payload.
    for start in range(min(starts), len(s)):
        if s[start] not in "{[":
            continue
        try:
            data, _ = decoder.raw_decode(s[start:])
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    return item
            continue
        if isinstance(data, dict):
            return data
    return None


def _contains_blocking_flag(obj: Any) -> bool:
    """True when any nested `isBlocking` is literally `True`."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "isBlocking" and value is True:
                return True
            if _contains_blocking_flag(value):
                return True
    elif isinstance(obj, list):
        return any(_contains_blocking_flag(item) for item in obj)
    return False


_CLI_OPTION_ERROR_TOKENS = (
    "unknownoption",
    "unknown option",
    "unrecognized option",
    "unrecognized argument",
    "unexpected argument",
    "missingoption",
    "missing option",
    "missingargument",
    "invalidoption",
    "toomanyarguments",
    "too many arguments",
    "不支持的参数",
    "未知参数",
    "未知选项",
    "不支持的选项",
    "无效参数",
    "多余参数",
)

_REJECTED_OPTION_PATTERNS = (
    re.compile(r"(?:不支持的参数|未知参数|未知选项|不支持的选项)\s*[:：]\s*['\"]?(--?[A-Za-z0-9][A-Za-z0-9_-]*)"),
    re.compile(
        r"(?:unknown|unrecognized|unexpected)\s+(?:option|argument|flag)\s*[:：\s]+['\"]?(--?[A-Za-z0-9][A-Za-z0-9_-]*)",
        re.IGNORECASE,
    ),
)

_LONG_OPT_RE = re.compile(r"(?<![A-Za-z0-9_-])(--[A-Za-z][A-Za-z0-9_-]*)")

_NON_RIG_OPTION_NAMES = {
    "output", "out", "out-file", "out-path", "dest", "destination",
    "manager-root", "root", "game-data", "gamedata",
    "client", "client-dir", "client-root", "ias-root", "ias-dir", "ias-client", "ias-path",
    "worker", "worker-zip", "python",
    "json", "help", "h", "version", "v",
    "overwrite", "force", "quiet", "verbose", "debug", "dry-run",
    "confirm", "plan", "add-to-profile", "profile",
    "name", "author", "icon", "preview", "cover", "id", "title", "mod-name",
    "format", "mode", "work-dir", "temp-dir", "tmp-dir", "keep-temp",
    "strict", "legacy", "no-cover", "no-credits", "no-validate", "skip-validate",
    "model", "patch", "mod", "base",
}

_FALLBACK_RIG_FLAGS = (
    "--irpack",
    "--rig-pack",
    "--rigpack",
    "--rig-zip",
    "--companion",
    "--pack",
    "--extra",
)


def _is_cli_option_error(proc: subprocess.CompletedProcess[str]) -> bool:
    """True when `hd2mod.exe` rejected CLI options/arguments rather than failing mid-conversion."""
    if proc.returncode == 0:
        return False
    combined = f"{proc.stderr or ''}\n{proc.stdout or ''}".lower()
    return any(tok in combined for tok in _CLI_OPTION_ERROR_TOKENS)


def _extract_rejected_option(proc: subprocess.CompletedProcess[str]) -> str | None:
    """Return the specific `--flag` named in an `UnknownOption` error, if any."""
    combined = f"{proc.stderr or ''}\n{proc.stdout or ''}"
    for pat in _REJECTED_OPTION_PATTERNS:
        m = pat.search(combined)
        if m:
            return m.group(1).strip()
    return None


def _probe_hd2mod_help(
    run_fn: Callable[[list[str]], subprocess.CompletedProcess[str]],
    subcommand: list[str],
) -> str:
    """Query `hd2mod` help text for `subcommand` (e.g. `["ias", "convert2"]`)."""
    probes: list[list[str]] = [
        [*subcommand, "--help"],
        [*subcommand, "-h"],
        ["help", *subcommand],
    ]
    if len(subcommand) > 1:
        probes.append([*subcommand[:-1], "--help"])
    best = ""
    for args in probes:
        try:
            proc = run_fn(args)
        except OSError:
            continue
        text = f"{proc.stdout or ''}\n{proc.stderr or ''}".strip()
        if not text:
            continue
        low = text.lower()
        if any(
            tok in low
            for tok in (
                "unknownoption",
                "不支持的参数：--help",
                "不支持的参数:--help",
                "不支持的参数：-h",
                "不支持的参数:-h",
            )
        ):
            continue
        if "--" in text or "usage" in low or "用法" in text:
            return text
        if not best:
            best = text
    return best


def _parse_hd2mod_help(help_text: str, subcommand_name: str = "") -> dict[str, Any]:
    """Extract `--option` names, descriptions, and usage lines from `hd2mod` help text."""
    options: dict[str, str] = {}
    usage_lines: list[str] = []
    if not help_text:
        return {"options": options, "usage_lines": usage_lines}

    lines = help_text.splitlines()
    sub_low = subcommand_name.lower()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        low = stripped.lower()
        if low.startswith(("usage", "用法")) or (sub_low and sub_low in low and "<" in stripped):
            usage_lines.append(stripped)
        found = _LONG_OPT_RE.findall(line)
        if not found:
            continue
        is_dedicated_def = stripped.startswith("-") and len(found) == 1
        desc = stripped if is_dedicated_def else ""
        if is_dedicated_def and idx + 1 < len(lines):
            nxt = lines[idx + 1]
            if nxt.startswith((" ", "\t")) and nxt.strip() and not nxt.strip().startswith("-"):
                desc = f"{stripped} {nxt.strip()}"
        for opt in found:
            key = opt.lower()
            # Prefer a dedicated option definition line over a brief usage synopsis mention.
            if key not in options or (is_dedicated_def and not options[key]):
                options[key] = desc
    return {"options": options, "usage_lines": usage_lines}


def _score_rig_option(flag: str, desc: str, rejected_flags: set[str]) -> int:
    """Rank how likely a `--help` option is to accept the `.hd2irpack.zip` rig package."""
    f_low = flag.lower()
    if f_low in rejected_flags:
        return 0
    name = f_low.lstrip("-")
    if name in _NON_RIG_OPTION_NAMES:
        return 0
    d_low = desc.lower()
    if d_low and any(k in d_low for k in ("客户端", "client", "管理器", "manager", "输出", "output", "封面", "cover", "作者", "author")):
        if not any(k in d_low for k in ("irpack", "hd2irpack", "rig", "companion", "骨骼", "骨架", "伴随")):
            return 0

    score = 0
    if any(k in name for k in ("irpack", "ir-pack", "ir_pack", "hd2irpack")):
        score += 120
    elif "rig" in name:
        score += 100
    elif any(k in name for k in ("companion", "skeleton", "bones", "phys")):
        score += 80
    elif name in ("ir", "pack", "extra", "addon", "attach", "group", "mod-group", "runtime-pack", "ias-pack"):
        score += 60

    if any(k in d_low for k in ("hd2irpack", "irpack", "独立骨骼", "骨骼包", "伴随包", "companion")):
        score += 90
    elif any(k in d_low for k in ("rig", "骨骼", "骨架", "mod_group")):
        score += 50

    if score > 0 and name.endswith(("-dir", "_dir", "dir", "-folder")):
        score = max(1, score - 20)
    return score


def _pick_help_option(
    help_options: dict[str, str],
    preferred: tuple[str, ...],
    rejected_flags: set[str],
    default: str | None = None,
) -> str | None:
    for opt in preferred:
        if opt in help_options and opt not in rejected_flags:
            return opt
    if default and default not in rejected_flags:
        return default
    return None


_CLIENT_OPTION_NAMES = (
    "--client",
    "--ias-root",
    "--ias-dir",
    "--ias-client",
    "--client-root",
    "--client-dir",
    "--ias-path",
    "--worker-zip",
    "--worker",
)


def _is_stock_mismatch_error(proc: subprocess.CompletedProcess[str]) -> bool:
    """Return True when an external `--client` fails `PrepareStock` against current game data."""
    msg = f"{proc.stderr or ''}\n{proc.stdout or ''}"
    return (
        "游戏内的原版装备与转换器参考版本不同" in msg
        or ("PrepareStock" in msg and "InvalidDataException" in msg)
    )


def _strip_client_flag(args: list[str]) -> list[str] | None:
    """Return a copy of `args` without the `--client` (or equivalent) flag and its value."""
    client_set = set(_CLIENT_OPTION_NAMES) | {"--ias"}
    out: list[str] = []
    removed = False
    i = 0
    while i < len(args):
        tok = args[i]
        if tok.lower() in client_set:
            removed = True
            i += 2 if i + 1 < len(args) and not args[i + 1].startswith("-") else 1
            continue
        out.append(tok)
        i += 1
    return out if removed else None


def _pick_client_option(
    help_options: dict[str, str],
    rejected_flags: set[str],
) -> str | None:
    picked = _pick_help_option(help_options, _CLIENT_OPTION_NAMES, rejected_flags, default=None)
    if picked is not None:
        return picked
    if "--ias" in help_options and "--ias" not in rejected_flags:
        desc = help_options["--ias"].lower()
        if any(k in desc for k in ("dir", "root", "client", "目录", "客户端", "安装")) and "irpack" not in desc:
            return "--ias"
    return "--client" if "--client" not in rejected_flags else None


def _build_convert2_candidates(
    cfg: ProjectConfig,
    raw_patch_zip: Path,
    irpack_zip: Path,
    tmp_zip: Path,
    manager_root: Path,
    ias_root: Path | None,
    help_info: dict[str, Any],
    rejected_flags: set[str],
    staging_dir: Path | None = None,
) -> list[list[str]]:
    """Build ordered `hd2mod ias convert2` argument lists adapted to the probed CLI help."""
    help_options: dict[str, str] = help_info.get("options") or {}
    usage_lines: list[str] = help_info.get("usage_lines") or []

    out_flag = _pick_help_option(
        help_options,
        ("--output", "--out", "--out-file", "--out-path", "--dest"),
        rejected_flags,
        default="--output",
    )
    mgr_flag = _pick_help_option(
        help_options,
        ("--manager-root",),
        rejected_flags,
        default="--manager-root",
    )
    client_flag = _pick_client_option(help_options, rejected_flags) if ias_root is not None else None
    client_val: Path | None = ias_root
    if client_flag in ("--worker-zip", "--worker"):
        wz = _find_ias_worker_zip(cfg)
        if wz is not None:
            client_val = wz

    tail: list[str] = []
    if out_flag:
        tail.extend([out_flag, str(tmp_zip)])
    if mgr_flag:
        tail.extend([mgr_flag, str(manager_root)])
    if client_flag and client_val is not None:
        tail.extend([client_flag, str(client_val)])

    # Rank help-discovered rig flags.
    scored_rig: list[tuple[int, str]] = []
    for opt, desc in help_options.items():
        sc = _score_rig_option(opt, desc, rejected_flags)
        if sc > 0:
            scored_rig.append((sc, opt))
    scored_rig.sort(key=lambda item: (-item[0], item[1]))
    rig_flags = [opt for _, opt in scored_rig[:4]]

    model_flag = _pick_help_option(
        help_options,
        ("--model", "--patch", "--mod", "--input", "--source", "--file", "--archive"),
        rejected_flags,
        default=None,
    )
    usage_has_positional = (not usage_lines) or any(
        re.search(r"convert2\s+(?:\[[^\]]*\]\s*)*<", ln, re.IGNORECASE) for ln in usage_lines
    )

    candidates: list[list[str]] = []

    def _add(args: list[str]) -> None:
        if args not in candidates:
            candidates.append(args)

    # 1. Explicit rig flag discovered in `--help`.
    for rf in rig_flags:
        if model_flag and not usage_has_positional:
            _add(["ias", "convert2", model_flag, str(raw_patch_zip), rf, str(irpack_zip), *tail])
        _add(["ias", "convert2", str(raw_patch_zip), rf, str(irpack_zip), *tail])

    # 2. Two positional inputs (`<patch.zip> <irpack.zip>`), standard when `--rig` is removed.
    _add(["ias", "convert2", str(raw_patch_zip), str(irpack_zip), *tail])

    # 3. Repeatable input flag (`--input <patch> --input <irpack>`), if shown in `--help`.
    for inp_flag in ("--input", "--source", "--file", "--archive", "--package"):
        if inp_flag in help_options and inp_flag not in rejected_flags:
            _add(["ias", "convert2", inp_flag, str(raw_patch_zip), inp_flag, str(irpack_zip), *tail])

    # 4. If `--help` yielded no options at all, try common renamed rig flags.
    if not help_options:
        for rf in _FALLBACK_RIG_FLAGS:
            if rf not in rejected_flags:
                _add(["ias", "convert2", str(raw_patch_zip), rf, str(irpack_zip), *tail])

    # 5. Last resort: a clean directory holding both zips (if convert2 takes a single folder).
    if staging_dir is not None and not rig_flags:
        _add(["ias", "convert2", str(staging_dir), *tail])

    return candidates


def _resolve_convert2_output_zip(tmp_zip: Path) -> Path | None:
    """Locate the ZIP produced at `tmp_zip` (supporting either a file or an output folder)."""
    if tmp_zip.is_file():
        return tmp_zip
    if tmp_zip.is_dir():
        zips = sorted(tmp_zip.glob("*.zip"))
        if len(zips) == 1 and zips[0].is_file():
            return zips[0]
    return None


def _run_inspect2_with_fallback(
    run_fn: Callable[[list[str]], subprocess.CompletedProcess[str]],
    output_zip: Path,
    manager_root: Path,
    ias_root: Path | None,
    cfg: ProjectConfig,
    omit_client: bool = False,
) -> tuple[subprocess.CompletedProcess[str], str]:
    """Run `hd2mod ias inspect2`, adapting options via `--help` if a flag is rejected."""
    use_client = ias_root is not None and not omit_client
    initial_args = [
        "ias", "inspect2", str(output_zip),
        "--manager-root", str(manager_root),
    ]
    if use_client:
        initial_args.extend(["--client", str(ias_root)])
    initial_args.append("--json")
    insp = run_fn(initial_args)
    if insp.returncode == 0 or not _is_cli_option_error(insp):
        return insp, ""

    rejected: set[str] = set()
    bad = _extract_rejected_option(insp)
    if bad:
        rejected.add(bad.lower())
    help_text = _probe_hd2mod_help(run_fn, ["ias", "inspect2"])
    help_options = _parse_hd2mod_help(help_text, "inspect2").get("options") or {}
    tried: set[tuple[str, ...]] = {tuple(initial_args)}

    for _ in range(3):
        mgr_flag = _pick_help_option(help_options, ("--manager-root",), rejected, default="--manager-root")
        client_flag = _pick_client_option(help_options, rejected) if use_client else None
        client_val: Path | None = ias_root if use_client else None
        if client_flag in ("--worker-zip", "--worker"):
            wz = _find_ias_worker_zip(cfg)
            if wz is not None:
                client_val = wz
        args = ["ias", "inspect2", str(output_zip)]
        if mgr_flag:
            args.extend([mgr_flag, str(manager_root)])
        if client_flag and client_val is not None:
            args.extend([client_flag, str(client_val)])
        if "--json" not in rejected:
            args.append("--json")
        key = tuple(args)
        if key in tried:
            break
        tried.add(key)
        insp = run_fn(args)
        if insp.returncode == 0 or not _is_cli_option_error(insp):
            return insp, help_text
        bad = _extract_rejected_option(insp)
        if bad and bad.lower() not in rejected:
            rejected.add(bad.lower())
        else:
            break
    return insp, help_text


def convert_to_ias2_package(
    cfg: ProjectConfig,
    raw_patch_zip: Path,
    irpack_zip: Path,
    output_zip: Path,
) -> dict[str, Any]:
    """Compile the 1.x patch + `.hd2irpack.zip` pair into an IAS 2.0 single package.

    Runs `hd2mod ias convert2` into a same-directory temporary file first (`convert2` refuses an
    existing target with `FileExistsError`) and atomically replaces `output_zip`, then validates
    the result with `hd2mod ias inspect2` (`kind == "ready"`) and `hd2mod import inspect`
    (`mode == "manifeststrict"`, no `isBlocking`).

    If the installed `hd2mod.exe` rejects `--rig` (or another CLI flag) with `UnknownOption`,
    probes `hd2mod ias convert2 --help` and automatically retries with the matching option name
    or multi-positional invocation while recording the `--help` output for diagnostics.
    """
    hd2mod_exe = Path(cfg.paths.hd2mod_exe)
    manager_root = Path(cfg.paths.hd2_manager_root)
    ias_root_raw = str(cfg.paths.ias_root or "").strip()
    has_builtin_worker = bool(str(cfg.paths.hd2_manager_root or "").strip()) and (manager_root / "ias" / "worker").is_dir()
    ias_root = Path(ias_root_raw) if (ias_root_raw and (Path(ias_root_raw).is_dir() or not has_builtin_worker)) else None
    result: dict[str, Any] = {"ok": False, "output": str(output_zip)}
    if not hd2mod_exe.is_file():
        result["error"] = f"hd2mod.exe not found at {hd2mod_exe}"
        return result
    for label, p in (("patch", raw_patch_zip), ("irpack", irpack_zip)):
        if not Path(p).is_file():
            result["error"] = f"{label} package not found: {p}"
            return result

    raw_patch_zip = Path(raw_patch_zip)
    irpack_zip = Path(irpack_zip)
    output_zip = Path(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = output_zip.parent / f"{output_zip.stem}.{uuid.uuid4().hex}.tmp.zip"
    staging_dir: Path | None = None

    def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(hd2mod_exe), *args],
            cwd=str(manager_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def _cleanup_tmp() -> None:
        if tmp_zip.is_dir():
            shutil.rmtree(tmp_zip, ignore_errors=True)
        elif tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass

    def _ensure_staging_dir() -> Path:
        nonlocal staging_dir
        if staging_dir is None:
            staging_dir = output_zip.parent / f".ias2_stage_{uuid.uuid4().hex[:8]}"
            staging_dir.mkdir(parents=True, exist_ok=True)
            for src in (raw_patch_zip, irpack_zip):
                shutil.copy2(src, staging_dir / src.name)
        return staging_dir

    try:
        initial_args = [
            "ias", "convert2", str(raw_patch_zip),
            "--rig", str(irpack_zip),
            "--output", str(tmp_zip),
            "--manager-root", str(manager_root),
        ]
        if ias_root is not None:
            initial_args.extend(["--client", str(ias_root)])
        used_args = initial_args
        conv = _run(initial_args)
        produced = _resolve_convert2_output_zip(tmp_zip) if conv.returncode == 0 else None
        attempts: list[dict[str, Any]] = []

        if (conv.returncode != 0 or produced is None) and _is_cli_option_error(conv):
            rejected_flags: set[str] = set()
            first_bad = _extract_rejected_option(conv)
            if first_bad:
                rejected_flags.add(first_bad.lower())
            attempts.append(
                {
                    "args": initial_args,
                    "returncode": conv.returncode,
                    "error": (conv.stderr or conv.stdout).strip()[:400],
                }
            )
            help_text = _probe_hd2mod_help(_run, ["ias", "convert2"])
            if help_text:
                result["convert_help"] = help_text[:2000]
            help_info = _parse_hd2mod_help(help_text, "convert2")

            tried: set[tuple[str, ...]] = {tuple(initial_args)}
            max_retries = 8
            retries = 0
            staged_tried = False
            while retries < max_retries:
                candidates = _build_convert2_candidates(
                    cfg,
                    raw_patch_zip,
                    irpack_zip,
                    tmp_zip,
                    manager_root,
                    ias_root,
                    help_info,
                    rejected_flags,
                    staging_dir=staging_dir,
                )
                next_args = next((c for c in candidates if tuple(c) not in tried), None)
                if next_args is None and not staged_tried and not any(
                    _score_rig_option(opt, desc, rejected_flags) > 0
                    for opt, desc in (help_info.get("options") or {}).items()
                ):
                    staged_tried = True
                    _ensure_staging_dir()
                    candidates = _build_convert2_candidates(
                        cfg,
                        raw_patch_zip,
                        irpack_zip,
                        tmp_zip,
                        manager_root,
                        ias_root,
                        help_info,
                        rejected_flags,
                        staging_dir=staging_dir,
                    )
                    next_args = next((c for c in candidates if tuple(c) not in tried), None)
                if next_args is None:
                    break

                tried.add(tuple(next_args))
                retries += 1
                _cleanup_tmp()
                used_args = next_args
                conv = _run(next_args)
                produced = _resolve_convert2_output_zip(tmp_zip) if conv.returncode == 0 else None
                attempts.append(
                    {
                        "args": next_args,
                        "returncode": conv.returncode,
                        "error": "" if (conv.returncode == 0 and produced is not None) else (conv.stderr or conv.stdout).strip()[:400],
                    }
                )
                if conv.returncode == 0 and produced is not None:
                    break
                if not _is_cli_option_error(conv):
                    # CLI syntax was accepted; stop retrying so the real conversion error surfaces.
                    break
                bad_opt = _extract_rejected_option(conv)
                if bad_opt:
                    rejected_flags.add(bad_opt.lower())

        # If an explicit external `--client` points at an outdated standalone IAS install whose
        # `Worker.zip` mismatches current game data, fall back once without `--client` so
        # `hd2mod.exe` can use HD2ModManager's built-in / auto-discovered IAS worker.
        if (conv.returncode != 0 or produced is None) and _is_stock_mismatch_error(conv):
            stripped_args = _strip_client_flag(used_args)
            if stripped_args is not None:
                if not attempts:
                    attempts.append(
                        {
                            "args": used_args,
                            "returncode": conv.returncode,
                            "error": (conv.stderr or conv.stdout).strip()[:400],
                        }
                    )
                _cleanup_tmp()
                used_args = stripped_args
                conv = _run(stripped_args)
                produced = _resolve_convert2_output_zip(tmp_zip) if conv.returncode == 0 else None
                attempts.append(
                    {
                        "args": stripped_args,
                        "returncode": conv.returncode,
                        "error": "" if (conv.returncode == 0 and produced is not None) else (conv.stderr or conv.stdout).strip()[:400],
                    }
                )

        if attempts:
            result["convert_attempts"] = attempts

        result["convert"] = {
            "returncode": conv.returncode,
            "stdout": conv.stdout[-1500:],
            "stderr": conv.stderr[-1500:],
            "args": used_args,
        }
        if conv.returncode != 0 or produced is None:
            err_msg = (conv.stderr or conv.stdout).strip()[:1200] or "convert2 produced no output"
            if result.get("convert_help"):
                err_msg = f"{err_msg}\n[hd2mod ias convert2 --help]\n{str(result['convert_help'])[:800]}"
            result["error"] = err_msg
            return result
        produced.replace(output_zip)
    finally:
        _cleanup_tmp()
        if staging_dir is not None and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    omit_client = _strip_client_flag(used_args) is None
    insp, insp_help = _run_inspect2_with_fallback(
        _run, output_zip, manager_root, ias_root, cfg, omit_client=omit_client
    )
    if insp_help:
        result["inspect2_help"] = insp_help[:2000]
    insp_json = _parse_cli_json(insp.stdout) or {}
    result["inspect2"] = insp_json
    kind = str(insp_json.get("kind", "")).strip().lower()
    if insp.returncode != 0 or kind != "ready":
        detail = (insp.stderr or insp.stdout).strip()[:400]
        err = f"inspect2 rejected the package (kind={kind or 'unknown'})"
        if detail:
            err = f"{err}: {detail}"
        if insp_help:
            err = f"{err}\n[hd2mod ias inspect2 --help]\n{insp_help[:600]}"
        result["error"] = err
        return result

    imp = _run([
        "import", "inspect", str(output_zip),
        "--manager-root", str(manager_root),
        "--json",
    ])
    imp_json = _parse_cli_json(imp.stdout) or {}
    result["import_inspect"] = imp_json
    imp_inner = imp_json.get("import") if isinstance(imp_json.get("import"), dict) else {}
    mode = str(imp_inner.get("mode") or imp_json.get("mode") or "").strip().lower()
    if imp.returncode != 0 or mode != "manifeststrict" or _contains_blocking_flag(imp_json):
        result["error"] = f"import inspect failed (mode={mode or 'unknown'}, blocking={_contains_blocking_flag(imp_json)})"
        return result

    result["ok"] = True
    return result


def _preview_png_bytes(preview_png: Path | None) -> bytes | None:
    """Return PNG bytes for `preview_png` (verbatim when already PNG, else Pillow re-encode)."""
    if preview_png is None:
        return None
    p = Path(preview_png)
    if not p.is_file():
        return None
    if p.suffix.lower() == ".png":
        try:
            return p.read_bytes()
        except OSError:
            return None
    try:
        from PIL import Image

        with Image.open(p) as im:
            buf = io.BytesIO()
            im.convert("RGBA").save(buf, format="PNG")
            return buf.getvalue()
    except Exception:
        return None


def build_irpack_root_extras(cfg: ProjectConfig, preview_png: Path | None) -> dict[str, bytes]:
    """Root-level `.hd2irpack.zip` entries required by IAS 2.0: `mod_info.json` (+ `icon.png`).

    Both live at the archive root (never inside `HD2IndependentRig/` and never referenced from
    `mod_group.json`) so IAS 2.0's `credits.py` / library browser can read the author and icon.
    """
    author = (cfg.hd2.author or "SkyrimToHD2").strip() or "SkyrimToHD2"
    extras: dict[str, bytes] = {
        "mod_info.json": (
            json.dumps({"schema": "HD2ModInfo1", "author": author}, ensure_ascii=False, indent=2) + "\n"
        ).encode("utf-8"),
    }
    icon = _preview_png_bytes(preview_png)
    if icon:
        extras["icon.png"] = icon
    return extras


def write_irpack_archive(
    irpack_path: Path,
    mod_group_bytes: bytes,
    irpack_files: dict[str, bytes],
    cfg: ProjectConfig,
    preview_png: Path | None = None,
) -> dict[str, bytes]:
    """Write a `.hd2irpack.zip` with `mod_group.json`, every member, and the root extras."""
    extras = build_irpack_root_extras(cfg, preview_png)
    irpack_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(irpack_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mod_group.json", mod_group_bytes)
        for rel_p in sorted(irpack_files.keys()):
            zf.writestr(rel_p, irpack_files[rel_p])
        for name, data in extras.items():
            zf.writestr(name, data)
    return extras


def package_patch_dir_to_zip(
    patch_dir: Path,
    output_zip: Path,
    mod_name: str,
    description: str,
    guid_seed: str,
    preview_png: Path | None = None,
) -> Path:
    """Package an HD2 patch directory into a directly-importable HD2ModManager .zip with manifest.json."""
    manifest: dict[str, Any] = {
        "Version": 1,
        "Guid": str(uuid.uuid5(uuid.NAMESPACE_DNS, f"skyrim2hd2.{guid_seed}")),
        "Name": mod_name,
        "Description": description,
    }
    has_icon = preview_png is not None and preview_png.is_file()
    if has_icon:
        manifest["IconPath"] = "preview.png"

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        if has_icon and preview_png is not None:
            zf.write(preview_png, "preview.png")
        for f in sorted(patch_dir.rglob("*")):
            if f.is_file() and f.name.lower() != "manifest.json":
                rel = f.relative_to(patch_dir).as_posix()
                zf.write(f, rel)
    return output_zip


def _fetch_vanilla_archive_units(cfg: ProjectConfig, archive_hex: str) -> list[str]:
    """Return ALL vanilla unit FileIds (16-char lowercase hex) belonging to `archive_hex`."""
    assets = _fetch_vanilla_archive_assets(cfg, archive_hex)
    return [f"{fid:016x}" for tid, fid in assets if tid == TYPE_UNIT]


def export_native_armor_patch(
    cfg: ProjectConfig,
    vpk2patch_mod_dir: Path,
    out_dir: Path,
    work_dir: Path | None = None,
    preview_png: Path | None = None,
) -> tuple[Path, Path | None, list[str]]:
    """Rekey vpk2patch's 7 custom-model Units directly onto a vanilla armor's exact Unit FileIds
    (default DP-8) + hide all remaining vanilla armor/pauldron/pouch units + merge textures/materials
    into ONE single `9ba626afa44a3aa3.patch_0` so installing the ZIP immediately replaces the armor
    in-game without needing IAS or manual Armor Registry mapping!
    """
    logs: list[str] = []
    armor = resolve_ias_armor(cfg, cfg.hd2.ias_armor)
    cm_path = vpk2patch_mod_dir / "custom-model.json"
    unit_patch_path = vpk2patch_mod_dir / "9ba626afa44a3aa3.patch_0"
    mat_patch_path = vpk2patch_mod_dir / "9ba626afa44a3aa3.patch_1"
    if not cm_path.is_file() or not unit_patch_path.is_file():
        raise FileNotFoundError(f"Missing vpk2patch outputs in {vpk2patch_mod_dir}")

    cm = json.loads(cm_path.read_text(encoding="utf-8"))
    slot_to_vpk_unit_hex: dict[str, str] = {}
    for piece in cm.get("pieces", []):
        slot_name = CUSTOM_MODEL_SLOT_TO_IAS.get(int(piece.get("slot", -1)))
        uhex = str(piece.get("unit", "")).lower()
        if slot_name and uhex and slot_name not in slot_to_vpk_unit_hex:
            slot_to_vpk_unit_hex[slot_name] = uhex

    hdr_prefix, _toff, vpk_entries = parse_patch_toc(unit_patch_path)
    vpk_unit_by_hex: dict[str, PatchEntryPayload] = {
        f"{e.file_id:016x}": e for e in vpk_entries if e.type_id == TYPE_UNIT
    }
    first_vpk_unit = next(iter(vpk_unit_by_hex.values()))
    hidden_toc, hidden_gpu = _make_hidden_dummy_unit(cfg, unit_patch_path, first_vpk_unit.file_id)

    # Collect ALL vanilla units of body_archive and helmet_archive from GameData so zero pauldrons/pouches remain!
    all_body_units = _fetch_vanilla_archive_units(cfg, armor.body_archive)
    all_helmet_units = _fetch_vanilla_archive_units(cfg, armor.helmet_archive)

    # Map known visible vanilla unit hex -> our corresponding vpk2patch Unit
    vanilla_to_slot: dict[str, str] = {}
    for sname, ulist in armor.body_slots.items():
        if sname in slot_to_vpk_unit_hex:
            for uhex in ulist:
                vanilla_to_slot[uhex.lower()] = sname
    for sname, ulist in armor.helmet_slots.items():
        if sname in slot_to_vpk_unit_hex:
            for uhex in ulist:
                vanilla_to_slot[uhex.lower()] = sname

    # Union of all vanilla units (GameData complete list + parts.json slots)
    target_unit_hexes = list(dict.fromkeys(
        all_body_units
        + all_helmet_units
        + [u.lower() for ul in armor.body_slots.values() for u in ul]
        + [u.lower() for ul in armor.helmet_slots.values() for u in ul]
    ))

    merged_entries: list[PatchEntryPayload] = []
    replaced_count = 0
    hidden_count = 0

    for uhex in target_unit_hexes:
        uid_int = int(uhex, 16)
        slot_name = vanilla_to_slot.get(uhex)
        vpk_entry = vpk_unit_by_hex.get(slot_to_vpk_unit_hex[slot_name]) if (slot_name and slot_name in slot_to_vpk_unit_hex) else None
        if vpk_entry is not None:
            stab_toc = stabilize_unit_lod_and_culling_bounds(
                vpk_entry.toc_data,
                prefer_head=(slot_name == "Head"),
            )
            merged_entries.append(PatchEntryPayload(
                file_id=uid_int,
                type_id=TYPE_UNIT,
                toc_data=stab_toc,
                stream_data=vpk_entry.stream_data,
                gpu_data=vpk_entry.gpu_data,
                unk1=vpk_entry.unk1,
                unk2=vpk_entry.unk2,
                unk3=vpk_entry.unk3,
                unk4=vpk_entry.unk4,
            ))
            replaced_count += 1
        elif hidden_toc:
            merged_entries.append(PatchEntryPayload(
                file_id=uid_int,
                type_id=TYPE_UNIT,
                toc_data=hidden_toc,
                gpu_data=hidden_gpu,
            ))
            hidden_count += 1

    # Merge all materials & textures from 9ba626afa44a3aa3.patch_1 into the SAME single 9ba626afa44a3aa3.patch_0!
    mat_count = 0
    if mat_patch_path.is_file():
        _, _, mat_entries = parse_patch_toc(mat_patch_path)
        seen_keys = {(e.type_id, e.file_id) for e in merged_entries}
        for me in mat_entries:
            k = (me.type_id, me.file_id)
            if k not in seen_keys:
                seen_keys.add(k)
                merged_entries.append(me)
                mat_count += 1

    safe_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in cfg.name).strip("_") or "skyrim_native"
    safe_armor = "".join(c if (c.isalnum() or c in "_-") else "_" for c in armor.code).strip("_")
    staging_root = out_dir if cfg.hd2.keep_unpacked else (work_dir or (out_dir / "_work"))
    native_dir = staging_root / f"{safe_name}_{safe_armor}_native"
    native_dir.mkdir(parents=True, exist_ok=True)

    out_patch = native_dir / "9ba626afa44a3aa3.patch_0"
    write_patch_triad(out_patch, hdr_prefix, merged_entries)
    logs.append(
        f"Built direct-replacement native patch for {armor.code}: {out_patch} "
        f"(replaced={replaced_count} units, hidden={hidden_count} vanilla armor parts, materials/textures={mat_count})"
    )

    # Carry physbone-rig.bin & embed HD2PBX01 container into the rekeyed patch if present
    rig_bin = vpk2patch_mod_dir / "physbone-rig.bin"
    if cfg.hd2.embed_physbones and rig_bin.is_file():
        shutil.copy2(rig_bin, native_dir / "physbone-rig.bin")
        hd2mod_exe = Path(cfg.paths.hd2mod_exe)
        manager_root = Path(cfg.paths.hd2_manager_root)
        p_emb = subprocess.run(
            [str(hd2mod_exe), "physbone", "embed-mod", str(native_dir), "--manager-root", str(manager_root), "--json"],
            cwd=str(manager_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if p_emb.returncode == 0:
            logs.append("Embedded HD2PBX01 physbone spring rig into native armor patch.")

    zip_path: Path | None = None
    if cfg.hd2.package_as_zip:
        zip_path = out_dir / f"{safe_name}_{safe_armor}_native.zip"
        package_patch_dir_to_zip(
            patch_dir=native_dir,
            output_zip=zip_path,
            mod_name=f"{cfg.name} (替换 {armor.code} 原生骨架)",
            description=f"SkyrimToHD2 native-skeleton direct replacement for {armor.body_label} + {armor.helmet_label}. Install and equip {armor.code} in-game.",
            guid_seed=f"{cfg.name}.{armor.code}.native_direct",
            preview_png=preview_png,
        )
        logs.append(f"Packaged directly-importable native armor ZIP: {zip_path}")

    return native_dir, zip_path, logs


@dataclass
class IasExportResult:
    ok: bool
    armor_code: str
    ias_patch_dir: Path | None = None
    ias_patch_zip_path: Path | None = None
    irpack_zip_path: Path | None = None
    ias2_zip_path: Path | None = None
    body_archive: str = ""
    helmet_archive: str = ""
    published_units: dict[str, str] = field(default_factory=dict)
    physics_files: list[str] = field(default_factory=list)
    validation: dict[str, Any] = field(default_factory=dict)
    ias2_validation: dict[str, Any] = field(default_factory=dict)
    logs: list[str] = field(default_factory=list)


def export_ias_dual_packages(
    cfg: ProjectConfig,
    vpk2patch_mod_dir: Path,
    out_dir: Path,
    jiggle_bone_names: list[str],
    work_dir: Path | None = None,
    preview_png: Path | None = None,
    custom_rig_data: Any | None = None,
) -> IasExportResult:
    """Export both IAS packages (`<name>_<armor>_patch.zip` + `<name>_<armor>.hd2irpack.zip`) from vpk2patch output."""
    armor = resolve_ias_armor(cfg, cfg.hd2.ias_armor)
    res = IasExportResult(
        ok=False,
        armor_code=armor.code,
        body_archive=armor.body_archive,
        helmet_archive=armor.helmet_archive,
    )

    inp = _load_vpk2patch_export_inputs(
        cfg=cfg,
        res=res,
        armor=armor,
        vpk2patch_mod_dir=vpk2patch_mod_dir,
        out_dir=out_dir,
        jiggle_bone_names=jiggle_bone_names,
        work_dir=work_dir,
        custom_rig_data=custom_rig_data,
    )
    if inp is None:
        return res

    ctx = _IasExportContext(
        cfg=cfg,
        res=res,
        armor=armor,
        project_id=inp.project_id,
        safe_name=inp.safe_name,
        safe_armor=inp.safe_armor,
        ias_patch_dir=inp.ias_patch_dir,
        mat_patch_path=inp.mat_patch_path,
        hdr_prefix=inp.hdr_prefix,
        hidden_toc=inp.hidden_toc,
        hidden_gpu=inp.hidden_gpu,
        slot_to_vpk_unit_hex=inp.slot_to_vpk_unit_hex,
        vpk_unit_by_hex=inp.vpk_unit_by_hex,
        source_block_63=inp.source_block_63,
        hash_to_src_idx=inp.hash_to_src_idx,
        hash_to_name=inp.hash_to_name,
        jiggle_hashes=inp.jiggle_hashes,
        protected_bone_hashes=inp.protected_bone_hashes,
        irpack_files={},
        members_meta=[],
        work_dir=work_dir,
    )

    # ── 2. Build Body & Helmet published units, patches, rigbins, hd2phys, isolation.ini ──
    _process_ias_domain(ctx, "body", armor.body_archive, armor.body_equipment, armor.body_slots)
    _process_ias_domain(ctx, "helmet", armor.helmet_archive, armor.helmet_equipment, armor.helmet_slots)

    _finalize_ias_export(ctx, out_dir=out_dir, preview_png=preview_png)
    return res


@dataclass
class _Vpk2PatchInputs:
    """Everything read from a vpk2patch output directory before IAS packaging starts."""

    mat_patch_path: Path
    slot_to_vpk_unit_hex: dict[str, str]
    hdr_prefix: Any
    vpk_unit_by_hex: dict[str, "PatchEntryPayload"]
    hidden_toc: Any
    hidden_gpu: bytes
    source_block_63: Any
    hash_to_src_idx: dict[int, int]
    hash_to_name: dict[int, str]
    jiggle_hashes: set[int]
    protected_bone_hashes: set[int]
    project_id: str
    safe_name: str
    safe_armor: str
    ias_patch_dir: Path


def _load_vpk2patch_export_inputs(
    cfg: ProjectConfig,
    res: "IasExportResult",
    armor: Any,
    vpk2patch_mod_dir: Path,
    out_dir: Path,
    jiggle_bone_names: list[str],
    work_dir: Path | None,
    custom_rig_data: Any | None,
) -> _Vpk2PatchInputs | None:
    """Read `custom-model.json` + `9ba626afa44a3aa3.patch_0/1` and prepare the IAS rig context."""
    # 1. Read vpk2patch custom-model.json & 9ba626afa44a3aa3.patch_0 (+ patch_1 materials)
    cm_path = vpk2patch_mod_dir / "custom-model.json"
    unit_patch_path = vpk2patch_mod_dir / "9ba626afa44a3aa3.patch_0"
    mat_patch_path = vpk2patch_mod_dir / "9ba626afa44a3aa3.patch_1"
    if not cm_path.is_file() or not unit_patch_path.is_file():
        res.logs.append(f"Missing custom-model.json or 9ba626afa44a3aa3.patch_0 in {vpk2patch_mod_dir}")
        return None

    cm = json.loads(cm_path.read_text(encoding="utf-8"))
    slot_to_vpk_unit_hex: dict[str, str] = {}
    for piece in cm.get("pieces", []):
        slot_name = CUSTOM_MODEL_SLOT_TO_IAS.get(int(piece.get("slot", -1)))
        uhex = str(piece.get("unit", "")).lower()
        if slot_name and uhex and slot_name not in slot_to_vpk_unit_hex:
            slot_to_vpk_unit_hex[slot_name] = uhex

    hdr_prefix, _toff, vpk_entries = parse_patch_toc(unit_patch_path)
    vpk_unit_by_hex: dict[str, PatchEntryPayload] = {
        f"{e.file_id:016x}": e for e in vpk_entries if e.type_id == TYPE_UNIT
    }

    # Prepare one clean IAS-validated point Unit for unused vanilla slots (e.g., Torso_Armor)
    first_vpk_unit = next(iter(vpk_unit_by_hex.values()))
    hidden_toc, hidden_gpu = _make_hidden_dummy_unit(cfg, unit_patch_path, first_vpk_unit.file_id, ias_point=True)

    # Load IAS 63-bone source table & bone name hash lookup
    source_block_63, _src_names, hash_to_src_idx = _load_ias_source_table_63(cfg)

    # Upgrade IAS Units in-memory to genuine Skyrim female custom skeleton & posture when enabled!
    if custom_rig_data is not None:
        from .ias_rig import rewrite_vpk2patch_units_for_ias_rig
        vpk_unit_by_hex, rig_logs = rewrite_vpk2patch_units_for_ias_rig(
            vpk2patch_mod_dir=vpk2patch_mod_dir,
            unit_by_hex=vpk_unit_by_hex,
            rig_data=custom_rig_data,
            source_names_63=_src_names,
        )
        res.logs.extend(custom_rig_data.diagnostics)
        res.logs.extend(rig_logs)
        jiggle_bone_names = list(custom_rig_data.jiggle_bone_names)

    hash_to_name = _load_bone_name_by_hash(cfg, jiggle_bone_names)
    jiggle_hashes = {murmur32_hd2(n) for n in jiggle_bone_names}
    protected_bone_hashes = set(hash_to_src_idx.keys()) | jiggle_hashes

    project_id = hashlib.md5(f"skyrim2hd2|{cfg.name}|{armor.code}".encode("utf-8")).hexdigest()
    safe_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in cfg.name).strip("_") or "skyrim_ias"
    safe_armor = "".join(c if (c.isalnum() or c in "_-") else "_" for c in armor.code).strip("_")

    staging_root = (out_dir if cfg.hd2.keep_unpacked else (work_dir or (out_dir / "_work")))
    ias_patch_dir = staging_root / f"{safe_name}_{safe_armor}_ias_patch"
    ias_patch_dir.mkdir(parents=True, exist_ok=True)
    res.ias_patch_dir = ias_patch_dir

    return _Vpk2PatchInputs(
        mat_patch_path=mat_patch_path,
        slot_to_vpk_unit_hex=slot_to_vpk_unit_hex,
        hdr_prefix=hdr_prefix,
        vpk_unit_by_hex=vpk_unit_by_hex,
        hidden_toc=hidden_toc,
        hidden_gpu=hidden_gpu,
        source_block_63=source_block_63,
        hash_to_src_idx=hash_to_src_idx,
        hash_to_name=hash_to_name,
        jiggle_hashes=jiggle_hashes,
        protected_bone_hashes=protected_bone_hashes,
        project_id=project_id,
        safe_name=safe_name,
        safe_armor=safe_armor,
        ias_patch_dir=ias_patch_dir,
    )


@dataclass
class _IasExportContext:
    """Mutable state shared by every IAS export stage of a single build."""

    cfg: ProjectConfig
    res: "IasExportResult"
    armor: Any
    project_id: str
    safe_name: str
    safe_armor: str
    ias_patch_dir: Path
    mat_patch_path: Path
    hdr_prefix: Any
    hidden_toc: Any
    hidden_gpu: bytes
    slot_to_vpk_unit_hex: dict[str, str]
    vpk_unit_by_hex: dict[str, "PatchEntryPayload"]
    source_block_63: Any
    hash_to_src_idx: dict[int, int]
    hash_to_name: dict[int, str]
    jiggle_hashes: set[int]
    protected_bone_hashes: set[int]
    irpack_files: dict[str, bytes]
    members_meta: list[dict[str, Any]]
    work_dir: Path | None = None


@dataclass
class _DomainEmitResult:
    """Everything produced by the per-slot Unit emission pass of one IAS domain."""

    patch_entries: list["PatchEntryPayload"] = field(default_factory=list)
    iso_unit_lines: list[str] = field(default_factory=list)
    iso_profile_lines: list[str] = field(default_factory=list)
    rig_profiles: list[tuple[int, int, list["RigTargetSpec"]]] = field(default_factory=list)
    member_paths: list[str] = field(default_factory=list)
    extra_unit_ids: list[int] = field(default_factory=list)
    # source hex -> (published hex, slot) for Units with a real rig (difference manifest input)
    toggle_published: dict[str, tuple[str, str]] = field(default_factory=dict)


def _merge_domain_closure_slots(
    ctx: _IasExportContext,
    domain: str,
    archive_hex: str,
    equip_hex: str,
    slots_map: dict[str, list[str]],
) -> dict[str, list[str]]:
    """Append the stock-assembly closure Units that the target armor still needs hidden."""
    known_src_hexes = {u.lower() for ul in slots_map.values() for u in ul}
    all_closure_units = _load_ias_stock_closure_units(ctx.cfg, domain, archive_hex, equip_hex)
    extra_hide_units = [u for u in all_closure_units if u not in known_src_hexes]
    full_slots_map: dict[str, list[str]] = {k: [u.lower() for u in ul] for k, ul in slots_map.items()}
    if extra_hide_units:
        full_slots_map["_VanillaExtraHide"] = extra_hide_units
    return full_slots_map


def _reserve_domain_unit_ids(ctx: _IasExportContext, full_slots_map: dict[str, list[str]], archive_hex: str) -> set[int]:
    """Reserve all source IDs and deterministic SDK point IDs upfront to prevent collisions."""
    used_ids: set[int] = set()
    for s_name, u_hexes in full_slots_map.items():
        has_rig = ctx.slot_to_vpk_unit_hex.get(s_name) in ctx.vpk_unit_by_hex
        for u_h in u_hexes:
            used_ids.add(int(u_h, 16))
            if not has_rig:
                used_ids.add(_ias_sdk_point_unit_id(ctx.project_id, archive_hex, u_h))
    return used_ids


def _allocate_published_unit_id(
    ctx: _IasExportContext,
    archive_hex: str,
    slot_name: str,
    src_hex: str,
    idx_u: int,
    has_rig: bool,
    used_ids: set[int],
) -> int:
    """Pick the published Unit ID: stable hash for rigged slots, IAS SDK point identity otherwise."""
    if not has_rig:
        # Non-rig route MUST use IAS's deterministic blake2b SDK point identity (`declared_assembly.py`)
        return _ias_sdk_point_unit_id(ctx.project_id, archive_hex, src_hex)

    pub_int = _stable_u64(f"{ctx.project_id}|{archive_hex}|{slot_name}|{src_hex}|{idx_u}")
    while pub_int in used_ids or pub_int == 0:
        pub_int = (pub_int ^ 0x5A5A5A5A5A5A5A5A) & 0xFFFFFFFFFFFFFFFF
        if pub_int in used_ids or pub_int == 0:
            pub_int = (pub_int + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    used_ids.add(pub_int)
    return pub_int


def _emit_visible_domain_unit(
    ctx: _IasExportContext,
    domain: str,
    archive_hex: str,
    slot_name: str,
    idx_u: int,
    pub_int: int,
    pub_hex: str,
    vpk_entry: "PatchEntryPayload",
    emit: _DomainEmitResult,
) -> None:
    """Publish one visible slot Unit plus its rig profile and (optional) jiggle physics chain."""
    # Visible slot: normalize TransformInfo topology (+ distinct mesh node hash on secondary variant)
    norm_toc = _normalize_ias_unit_topology(
        vpk_entry.toc_data,
        unique_mesh_tag=(f"ias_{pub_hex}" if idx_u > 0 else None),
        protected_hashes=ctx.protected_bone_hashes,
        prefer_head=(domain == "helmet" or slot_name == "Head"),
    )
    emit.patch_entries.append(PatchEntryPayload(
        file_id=pub_int,
        type_id=TYPE_UNIT,
        toc_data=norm_toc,
        stream_data=vpk_entry.stream_data,
        gpu_data=vpk_entry.gpu_data,
        unk1=vpk_entry.unk1,
        unk2=vpk_entry.unk2,
        unk3=vpk_entry.unk3,
        unk4=vpk_entry.unk4,
    ))
    unit_nodes = read_unit_transform_info(norm_toc)
    targets, pal_slots = _build_profile_targets_from_unit(
        unit_nodes, ctx.hash_to_src_idx, ctx.hash_to_name, ctx.jiggle_hashes
    )
    emit.rig_profiles.append((pub_int, pal_slots, targets))
    emit.iso_profile_lines.append(f"rig_profile=0x{pub_hex.upper()}")

    if not (ctx.cfg.rig.export_jigglebones and ctx.jiggle_hashes):
        return
    phys_bytes = build_hd2phys_bytes(
        unit_id=pub_int,
        palette_slots=pal_slots,
        targets=targets,
        stiffness=max(1.0, min(12.0, ctx.cfg.rig.jiggle_stiffness / 45.0)),
        drag=max(0.03, min(0.50, ctx.cfg.rig.jiggle_damping / 80.0)),
        limit_angle_deg=ctx.cfg.rig.jiggle_pitch_limit,
        include_body_colliders=bool(ctx.cfg.rig.ias_body_colliders),
        slot_name=slot_name,
        breast_stiffness=ctx.cfg.rig.breast_physics_stiffness,
        breast_drag=ctx.cfg.rig.breast_physics_damping,
        breast_gravity=ctx.cfg.rig.breast_physics_gravity,
        breast_limit_deg=ctx.cfg.rig.breast_physics_limit_deg,
        breast_radius=ctx.cfg.rig.breast_physics_radius,
    )
    if phys_bytes is None:
        return
    phys_rel = f"HD2IndependentRig/{ctx.project_id}.{archive_hex}.{slot_name}.{pub_hex}.hd2phys"
    ctx.irpack_files[phys_rel] = phys_bytes
    emit.member_paths.append(phys_rel)
    ctx.res.physics_files.append(phys_rel)


def _emit_domain_unit_entries(
    ctx: _IasExportContext,
    domain: str,
    archive_hex: str,
    full_slots_map: dict[str, list[str]],
    used_ids: set[int],
) -> _DomainEmitResult:
    """Walk every slot of one domain and emit visible / hidden Unit entries."""
    emit = _DomainEmitResult()

    for slot_name, vanilla_unit_hexes in full_slots_map.items():
        vpk_uhex = ctx.slot_to_vpk_unit_hex.get(slot_name)
        vpk_entry = ctx.vpk_unit_by_hex.get(vpk_uhex) if vpk_uhex else None

        for idx_u, src_hex in enumerate(vanilla_unit_hexes):
            pub_int = _allocate_published_unit_id(
                ctx, archive_hex, slot_name, src_hex, idx_u, vpk_entry is not None, used_ids
            )
            pub_hex = f"{pub_int:016x}"
            emit.extra_unit_ids.append(pub_int)
            emit.iso_unit_lines.append(f"unit=0x{src_hex.upper()},0x{pub_hex.upper()}")
            ctx.res.published_units[f"{domain}:{slot_name}:{src_hex}"] = pub_hex

            if vpk_entry is not None:
                _emit_visible_domain_unit(
                    ctx, domain, archive_hex, slot_name, idx_u, pub_int, pub_hex, vpk_entry, emit
                )
                emit.toggle_published[src_hex.lower()] = (pub_hex, slot_name)
            elif ctx.hidden_toc:
                # Unused vanilla slot (e.g. Torso_Armor): hide cleanly with IAS validated_point Unit!
                emit.patch_entries.append(PatchEntryPayload(
                    file_id=pub_int,
                    type_id=TYPE_UNIT,
                    toc_data=ctx.hidden_toc,
                    gpu_data=ctx.hidden_gpu,
                ))

    return emit


def _write_domain_patch(ctx: _IasExportContext, domain: str, archive_hex: str, emit: _DomainEmitResult) -> None:
    """Write `<archive_hex>.patch_0` with the Stingray package entry prepended."""
    vanilla_assets = _fetch_vanilla_archive_assets(ctx.cfg, archive_hex)
    pkg_bytes = build_stingray_package_bytes(vanilla_assets, emit.extra_unit_ids)
    emit.patch_entries.insert(0, PatchEntryPayload(
        file_id=int(archive_hex, 16),
        type_id=TYPE_PACKAGE,
        toc_data=pkg_bytes,
    ))

    out_patch = ctx.ias_patch_dir / f"{archive_hex}.patch_0"
    write_patch_triad(out_patch, ctx.hdr_prefix, emit.patch_entries)
    ctx.res.logs.append(f"Wrote IAS {domain} patch: {out_patch} ({len(emit.patch_entries)} entries)")


def _write_domain_rigbin(ctx: _IasExportContext, archive_hex: str, emit: _DomainEmitResult) -> None:
    """Write `<project>.<archive>.rigbin` and register it as an IRPack member."""
    rig_bytes = build_rigbin_bytes(ctx.source_block_63, emit.rig_profiles)
    rig_rel = f"HD2IndependentRig/{ctx.project_id}.{archive_hex}.rigbin"
    ctx.irpack_files[rig_rel] = rig_bytes
    emit.member_paths.append(rig_rel)


def _write_isolation_manifest(
    ctx: _IasExportContext,
    domain: str,
    archive_hex: str,
    equip_hex: str,
    emit: _DomainEmitResult,
) -> None:
    """Write `owned_<iso_id>.isolation.ini` using IAS blake2s(project_id + '\\0' + archive) identity."""
    iso_id = _ias_isolation_id(ctx.project_id, archive_hex)
    iso_lines = (
        [
            "isolation_version=1",
            f"isolation_id={iso_id}",
            f"domain={domain}",
            f"archive=0x{archive_hex.upper()}",
            f"equipment=0x{equip_hex.upper()}",
        ]
        + sorted(emit.iso_unit_lines)
        + sorted(emit.iso_profile_lines)
    )
    iso_rel = f"HD2IndependentRig/{iso_id}.isolation.ini"
    ctx.irpack_files[iso_rel] = ("\n".join(iso_lines) + "\n").encode("utf-8")
    emit.member_paths.append(iso_rel)


def _record_domain_members(ctx: _IasExportContext, archive_hex: str, emit: _DomainEmitResult) -> None:
    """Append the domain's SHA256 member manifest used by `mod_group.json`."""
    ctx.members_meta.append({
        "archive": archive_hex,
        "project": ctx.project_id,
        "files": [
            {
                "path": mp,
                "sha256": hashlib.sha256(ctx.irpack_files[mp]).hexdigest(),
            }
            for mp in sorted(emit.member_paths)
        ],
    })


def _write_difference_manifest(
    ctx: _IasExportContext,
    domain: str,
    archive_hex: str,
    equip_hex: str,
    emit: _DomainEmitResult,
    free_parts: list[Any] | None = None,
) -> None:
    """Write `hd2free_<id>.difference.ini` so `outfit.toggleable_parts` can be switched in game."""
    from .ias_difference import (
        build_difference_manifest,
        difference_manifest_path,
        free_manifest_id,
        plan_free_parts,
    )

    if free_parts is None:
        free_parts = plan_free_parts(ctx.cfg.outfit.toggleable_parts, emit.toggle_published)
    body = build_difference_manifest(
        project_id=ctx.project_id,
        archive_hex=archive_hex,
        equip_hex=equip_hex,
        domain=domain,
        parts=free_parts,
    )
    if not body:
        return

    rel = difference_manifest_path(free_manifest_id(ctx.project_id, archive_hex, domain))
    ctx.irpack_files[rel] = body.encode("utf-8")
    emit.member_paths.append(rel)
    ctx.res.logs.append(
        f"Wrote IAS {domain} difference manifest: {rel} "
        f"({len(free_parts)} toggle(s): {', '.join(p.display_name for p in free_parts)})"
    )


def _process_ias_domain(
    ctx: _IasExportContext,
    domain: str,
    archive_hex: str,
    equip_hex: str,
    slots_map: dict[str, list[str]],
) -> None:
    """Build all published Units, patches, rigbins, hd2phys and the isolation manifest of one domain."""
    archive_hex = archive_hex.lower()
    equip_hex = equip_hex.lower()

    # Include all remaining stock equipment closure units of this archive (e.g., shoulder pads/pouches/collar)
    # using IAS's authoritative stock-assembly.json + bindings.json closure so zero vanilla armor parts poke through!
    full_slots_map = _merge_domain_closure_slots(ctx, domain, archive_hex, equip_hex, slots_map)
    used_ids = _reserve_domain_unit_ids(ctx, full_slots_map, archive_hex)
    emit = _emit_domain_unit_entries(ctx, domain, archive_hex, full_slots_map, used_ids)

    # Plan the difference toggles *before* writing the patch: every `off` route targets a rig-less
    # SDK point Unit that must be declared in `<archive>.patch_0` + its Stingray package, otherwise
    # `hd2mod ias convert2` cannot resolve the TARGET ("找不到对应部件").
    from .ias_difference import plan_free_parts

    free_parts = plan_free_parts(ctx.cfg.outfit.toggleable_parts, emit.toggle_published)
    appended = append_free_point_units(
        ctx.project_id, archive_hex, emit.patch_entries, emit.extra_unit_ids,
        ctx.hidden_toc, ctx.hidden_gpu, free_parts,
    )
    if appended:
        ctx.res.logs.append(
            f"IAS {domain}: declared {len(appended)} rig-less point Unit(s) for difference toggles."
        )

    _write_domain_patch(ctx, domain, archive_hex, emit)
    _write_domain_rigbin(ctx, archive_hex, emit)
    _write_isolation_manifest(ctx, domain, archive_hex, equip_hex, emit)
    _write_difference_manifest(ctx, domain, archive_hex, equip_hex, emit, free_parts=free_parts)
    _record_domain_members(ctx, archive_hex, emit)


def _finalize_ias_export(ctx: _IasExportContext, out_dir: Path, preview_png: Path | None) -> None:
    """Copy the shared material patch, package both ZIPs and self-validate against the IAS DLL."""
    cfg, res, armor = ctx.cfg, ctx.res, ctx.armor
    fmt = resolve_ias_output_format(cfg)

    # ── 3. Copy shared material & texture patch (`9ba626afa44a3aa3.patch_1` -> `.patch_0`) ──
    if ctx.mat_patch_path.is_file():
        dst_mat = ctx.ias_patch_dir / "9ba626afa44a3aa3.patch_0"
        shutil.copy2(ctx.mat_patch_path, dst_mat)
        for ext in (".gpu_resources", ".stream"):
            src_ext = Path(str(ctx.mat_patch_path) + ext)
            if src_ext.is_file():
                shutil.copy2(src_ext, Path(str(dst_mat) + ext))
        res.logs.append(f"Wrote IAS material/texture patch: {dst_mat}")

    # ── 4. Package IAS Patch ZIP (`<name>_<armor>_patch.zip`) & IRPack (`<name>_<armor>.hd2irpack.zip`) ──
    # When only the IAS 2.0 single ZIP is requested, the 1.x pair is just an intermediate build
    # product and belongs in `_work/` (unless `keep_unpacked`).
    zip_dir = out_dir
    if fmt == "v2" and not cfg.hd2.keep_unpacked and ctx.work_dir is not None:
        zip_dir = ctx.work_dir
    zip_dir.mkdir(parents=True, exist_ok=True)

    if cfg.hd2.package_as_zip:
        patch_zip = zip_dir / f"{ctx.safe_name}_{ctx.safe_armor}_patch.zip"
        package_patch_dir_to_zip(
            patch_dir=ctx.ias_patch_dir,
            output_zip=patch_zip,
            mod_name=f"{cfg.name} (IAS {armor.code})",
            description=f"SkyrimToHD2 IAS patch package replacing {armor.body_label} + {armor.helmet_label}. Pair with {ctx.safe_name}_{ctx.safe_armor}.hd2irpack.zip.",
            guid_seed=f"{cfg.name}.{armor.code}.ias_patch",
            preview_png=preview_png,
        )
        res.ias_patch_zip_path = patch_zip
        res.logs.append(f"Packaged directly-importable IAS patch zip: {patch_zip}")

    mod_group = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "id": hashlib.md5(f"group|{ctx.project_id}".encode()).hexdigest(),
        "members": ctx.members_meta,
        "name": f"{cfg.name} ({armor.code})",
        "schema": "HD2RuntimeGroup1",
    }
    mod_group_bytes = (json.dumps(mod_group, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    irpack_path = zip_dir / f"{ctx.safe_name}_{ctx.safe_armor}.hd2irpack.zip"
    write_irpack_archive(irpack_path, mod_group_bytes, ctx.irpack_files, cfg, preview_png)

    res.irpack_zip_path = irpack_path
    res.logs.append(f"Wrote IAS companion package: {irpack_path} ({len(ctx.irpack_files) + 1} files)")

    # ── 5. Self-validate with IAS's own native C++ validator DLL & companion assembly compiler! ──
    val = validate_irpack_with_ias_dll(cfg, irpack_path, ias_patch_dir=ctx.ias_patch_dir)
    res.validation = val
    if val.get("ok"):
        res.ok = True
        res.logs.append(
            f"IAS C++ DLL & Assembly validation PASSED: profiles={val.get('profiles')}, "
            f"assemblies={val.get('assemblies')}, checked_units={val.get('checked_units')}, "
            f"domains={val.get('owned_domains')}, physics={val.get('status', {}).get('physics_configs')}"
        )
    elif val.get("skipped"):
        res.ok = True
        res.logs.append(f"IAS C++ DLL validation skipped: {val.get('reason')}")
    else:
        res.ok = False
        res.logs.append(f"IAS C++ DLL validation FAILED: {val.get('error')}")

    # ── 6. Compile the IAS 2.0 single package when requested ──
    if fmt in ("v2", "both"):
        if res.ias_patch_zip_path is None or res.irpack_zip_path is None:
            res.ok = False
            res.logs.append("IAS 2.0 packaging skipped: the 1.x patch/irpack ZIP pair was not produced.")
            return
        ias2_path = out_dir / f"{ctx.safe_name}_{ctx.safe_armor}_ias2.zip"
        conv = convert_to_ias2_package(cfg, res.ias_patch_zip_path, res.irpack_zip_path, ias2_path)
        res.ias2_validation = conv
        if conv.get("ok"):
            res.ias2_zip_path = ias2_path
            res.logs.append(f"Compiled IAS 2.0 single package: {ias2_path}")
        else:
            res.ok = False
            res.logs.append(f"IAS 2.0 convert2/inspect2 FAILED: {conv.get('error')}")
