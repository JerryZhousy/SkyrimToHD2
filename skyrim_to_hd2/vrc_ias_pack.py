"""Route D: `hd2mod ias pack source` VRC body + Route B Skyrim outfit hybrid.

`body.preset = "vrc_ias_pack"` runs:

1. Resolve the VRChat source (zip / fbx / folder) and import a mesh manifest with Blender.
2. Pick body / head / hair meshes (``body.vrc_mesh_map``; hair auto-detected when empty).
3. Strip the FBX down to those meshes (Blender headless) and copy their PNGs beside it.
4. Run ``hd2mod ias pack source <fbx>`` with the target armor's body/helmet archive keys
   (``hd2.ias_armor`` -> ``list_ias_armors``) to convert the VRC body/head/hair into native
   HD2 Units (body patch + ``-头`` helmet patch + a material patch with placeholder textures).
5. Compile genuine HD2 materials for the VRC body / face / hair PNGs with the Route C
   ``MaterialCompiler`` + ``hd2mod vpk2patch`` chain, then rewrite the placeholder material
   bindings of the ias-pack Units onto those compiled materials.
6. Stage the result as a Route B base mod (``-本体`` / ``-头`` / ``-材质包``) and hand it to
   :func:`skyrim_to_hd2.hd2_base_mod.run_hd2_base_mod_pipeline` so the Skyrim outfit is
   fitted/rigged/exported by the mature Route B pipeline.

Why this route: ``ias pack`` converts the VRC model to HD2 Units without Blender-side rig
math (shorter than Route C's Umeyama + LBS body warp), while Route B reuses the Skyrim outfit
fitting, native patch writer and IAS exporter. The CLI's only weakness is that its material
patch ships 16-byte placeholder textures; step 5 replaces them with real compiled textures.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time
import zipfile
from typing import Any

import numpy as np

from .config import ProjectConfig
from .hd2_bridge import run_vpk2patch
from .ias_exporter import (
    TYPE_PACKAGE,
    TYPE_UNIT,
    PatchEntryPayload,
    list_ias_armors,
    parse_patch_toc,
    write_patch_triad,
)
from .mo2 import Mo2Vfs
from .skeleton import SkyrimSkeleton

TYPE_MATERIAL = 0xEAC0B497876ADEDF
TYPE_TEXTURE = 0xCD4238C6A0C69E32
_MAT_PACK_ARCHIVE = "9ba626afa44a3aa3"


# ---------------------------------------------------------------------------
# External tool discovery
# ---------------------------------------------------------------------------

def _find_assimp_dir() -> Path | None:
    """Newest `%LOCALAPPDATA%\\Temp\\.net\\hd2mod\\*` folder carrying assimp.dll (needed on PATH)."""
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("TEMP") or ""
    if not base:
        return None
    root = Path(base) / "Temp" / ".net" / "hd2mod"
    if not root.is_dir():
        alt = Path(base) / ".net" / "hd2mod"
        root = alt if alt.is_dir() else root
    if not root.is_dir():
        return None
    hits = sorted(root.rglob("assimp.dll"), key=lambda p: p.stat().st_mtime, reverse=True)
    return hits[0].parent if hits else None


def _ensure_generator_dir(cfg: ProjectConfig, work_dir: Path, logs: list[str]) -> Path | None:
    """Return an extracted Generator.zip / IAS worker dir for `--ias`, or None to use built-in worker."""
    override = (cfg.body.vrc_ias_generator_dir or "").strip()
    if override:
        p = Path(override)
        if (p / "python" / "python.exe").is_file() or (p / "generator.json").is_file():
            return p
        raise FileNotFoundError(f"body.vrc_ias_generator_dir is not an extracted Generator.zip dir: {p}")

    mgr_raw = str(cfg.paths.hd2_manager_root or "").strip()
    mgr = Path(mgr_raw) if mgr_raw else None
    ias_raw = str(cfg.paths.ias_root or "").strip()

    zip_cands: list[Path] = []
    if ias_raw:
        zip_cands.append(Path(ias_raw) / "ExternalRuntime" / "Generator.zip")
    if mgr is not None:
        zip_cands.extend([mgr / "ias" / "Generator.zip", mgr / "ias" / "generator" / "Generator.zip"])

    gen_zip = next((z for z in zip_cands if z.is_file()), None)
    if gen_zip is not None:
        gen_dir = work_dir / "_ias_generator"
        marker = gen_dir / "generator.json"
        if marker.is_file() and (gen_dir / "python" / "python.exe").is_file():
            return gen_dir
        if gen_dir.exists():
            shutil.rmtree(gen_dir)
        t0 = time.time()
        gen_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(gen_zip) as zf:
            zf.extractall(gen_dir)
        logs.append(f"Extracted {gen_zip.name} -> {gen_dir} in {time.time() - t0:.1f}s")
        return gen_dir

    if mgr is not None:
        for cand in (mgr / "ias" / "generator", mgr / "ias" / "worker"):
            if (cand / "python" / "python.exe").is_file() or (cand / "generator.json").is_file():
                return cand
        if (mgr / "ias" / "worker").is_dir():
            return None

    raise FileNotFoundError(
        "Generator.zip not found; checked: "
        + ", ".join(str(p) for p in zip_cands)
        + "; set paths.ias_root or body.vrc_ias_generator_dir"
    )


def _find_aqsdk_dir(cfg: ProjectConfig) -> Path:
    deps = Path(cfg.paths.hd2_manager_root) / "ias" / "dependencies"
    cands = sorted(p for p in deps.glob("aqsdk-*") if p.is_dir()) if deps.is_dir() else []
    if cands:
        return cands[0]
    if deps.is_dir() and any(deps.iterdir()):
        return deps
    raise FileNotFoundError(f"aqsdk directory not found under {deps}")


def _find_texconv(cfg: ProjectConfig) -> Path:
    p = Path(cfg.paths.texconv) if cfg.paths.texconv else Path()
    if cfg.paths.texconv and p.is_file():
        return p
    alt = Path(cfg.paths.hd2_manager_root) / "third_party" / "hd2sdk" / "deps" / "texconv.exe"
    if alt.is_file():
        return alt
    raise FileNotFoundError(f"texconv.exe not found at {cfg.paths.texconv!r} or {alt}")


def _parse_trailing_json(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(s):
        if ch != "{":
            continue
        try:
            data, _ = decoder.raw_decode(s, idx)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(data, dict):
            return data
    return None


# ---------------------------------------------------------------------------
# Mesh selection + FBX strip
# ---------------------------------------------------------------------------

def select_vrc_meshes_for_ias(manifest: dict[str, Any], cfg: ProjectConfig) -> dict[str, list[str]]:
    """Resolve body / head / hair meshes; auto-detect hair meshes when `vrc_mesh_map.hair` is empty."""
    from .vrc_pipeline import _select_vrc_meshes

    sel = _select_vrc_meshes(manifest, cfg)
    if not sel.get("hair"):
        taken = {n.lower() for n in (sel.get("body") or []) + (sel.get("head") or [])}
        name_hits: list[str] = []
        mat_hits: list[str] = []
        for m in manifest.get("meshes", []):
            nm = str(m.get("name") or "")
            if not nm or nm.lower() in taken:
                continue
            mats = [str(x).lower() for x in (m.get("materials") or [])]
            if "hair" in nm.lower():
                name_hits.append(nm)
            elif any("hair" in x for x in mats):
                mat_hits.append(nm)
        # Prefer meshes named *hair* (excludes accessories that merely reuse the hair material).
        sel["hair"] = sorted(name_hits or mat_hits)
    return sel


# ---------------------------------------------------------------------------
# Unit TOC material-table helpers
# ---------------------------------------------------------------------------

def unit_material_table(toc: bytes) -> list[int]:
    """Read the material ID binding table of a HD2 Unit TOC (count at 0x70 pointer)."""
    if len(toc) < 0x74:
        return []
    off = struct.unpack_from("<I", toc, 0x70)[0]
    if off < 0x74 or off + 4 > len(toc):
        return []
    cnt = struct.unpack_from("<I", toc, off)[0]
    if cnt > 65536:
        return []
    ids_at = off + 4 + 4 * cnt
    if ids_at + 8 * cnt > len(toc):
        return []
    return list(struct.unpack_from(f"<{cnt}Q", toc, ids_at))


def _unit_lod0_sections(toc: bytes, gpu: bytes) -> list[dict[str, Any]]:
    """Decode LOD0 visual mesh sections (material slot index, triangle count, local bbox)."""
    if len(toc) < 0x70 or len(gpu) < 64:
        return []
    try:
        ver = struct.unpack_from("<I", toc, 0x2C)[0]
        st_info_off = struct.unpack_from("<I", toc, 0x5C)[0]
        if st_info_off == 0 or st_info_off + 8 > len(toc):
            return []
        n_streams = struct.unpack_from("<I", toc, st_info_off)[0]
        if n_streams == 0:
            return []
        s_rel = struct.unpack_from("<I", toc, st_info_off + 4)[0]
        sat = st_info_off + s_rel
        if sat + 432 > len(toc):
            return []
        n_comp = struct.unpack_from("<Q", toc, sat + 328)[0]
        n_verts, stride = struct.unpack_from("<II", toc, sat + 352)
        n_idx, idx_type = struct.unpack_from("<II", toc, sat + 392)
        v_off_b, _v_sz, i_off_b, _i_sz = struct.unpack_from("<IIII", toc, sat + 416)
        fmt_sizes = {0: 4, 1: 8, 2: 12, 3: 16, 4: 4, 24: 16, 28: 4, 29: 4, 30: 4, 33: 4, 35: 8}
        pos_off = -1
        cur_b = 0
        for ci in range(n_comp):
            kind, fmt, cidx, _ = struct.unpack_from("<IIIQ", toc, sat + 8 + 20 * ci)
            eff = (fmt + 4) if (ver in (1, 10800436, 10800437) and fmt > 16) else fmt
            size = fmt_sizes.get(eff)
            if size is None:
                return []
            if kind == 0 and cidx == 0:
                pos_off = cur_b
            cur_b += size
        idx_bytes = 4 if idx_type == 1 else 2
        if pos_off < 0 or n_verts == 0 or n_idx == 0:
            return []
        if v_off_b + n_verts * stride > len(gpu) or i_off_b + n_idx * idx_bytes > len(gpu):
            return []
        raw = np.frombuffer(gpu, dtype=np.uint8, count=n_verts * stride, offset=v_off_b).reshape(n_verts, stride)
        pos = raw[:, pos_off : pos_off + 12].copy().view(np.float32).reshape(n_verts, 3)
        idx_dt = np.uint32 if idx_type == 1 else np.uint16
        idx = np.frombuffer(gpu, dtype=idx_dt, count=n_idx, offset=i_off_b).astype(np.int64)

        mesh_at = struct.unpack_from("<I", toc, 0x64)[0]
        if mesh_at + 4 > len(toc):
            return []
        m_cnt = struct.unpack_from("<I", toc, mesh_at)[0]
        if m_cnt > 4096 or mesh_at + 4 + 4 * m_cnt > len(toc):
            return []
        out: list[dict[str, Any]] = []
        for mi in range(m_cnt):
            m_rel = struct.unpack_from("<I", toc, mesh_at + 4 + mi * 4)[0]
            m_at = mesh_at + m_rel
            if m_at + 128 > len(toc):
                continue
            lod_i = struct.unpack_from("<i", toc, m_at + 56)[0]
            st_i = struct.unpack_from("<I", toc, m_at + 60)[0]
            if lod_i != 0 or st_i != 0:
                continue
            nsec, sec_o = struct.unpack_from("<II", toc, m_at + 120)
            if nsec == 0 or nsec > 4096 or m_at + sec_o + 24 * nsec > len(toc):
                continue
            for si in range(nsec):
                m_slot, sv_off, _sv_cnt, si_off, si_cnt, _grp = struct.unpack_from(
                    "<6I", toc, m_at + sec_o + 24 * si
                )
                if si_cnt < 3 or si_off + si_cnt > n_idx:
                    continue
                t = idx[si_off : si_off + si_cnt]
                if sv_off:
                    t = t + int(sv_off)
                v = np.unique(t)
                v = v[(v >= 0) & (v < n_verts)]
                if len(v) == 0:
                    continue
                p = pos[v]
                out.append({
                    "mat_slot": int(m_slot),
                    "tris": int(len(t) // 3),
                    "bbox_min": [float(x) for x in p.min(axis=0)],
                    "bbox_max": [float(x) for x in p.max(axis=0)],
                })
        return out
    except Exception:
        return []


def _rewrite_unit_material_ids(toc_data: bytes, id_map: dict[int, int]) -> tuple[bytes, int]:
    """Replace material IDs inside a Unit TOC's binding table in place (same byte length)."""
    if not id_map or len(toc_data) < 0x74:
        return toc_data, 0
    off = struct.unpack_from("<I", toc_data, 0x70)[0]
    if off < 0x74 or off + 4 > len(toc_data):
        return toc_data, 0
    cnt = struct.unpack_from("<I", toc_data, off)[0]
    ids_at = off + 4 + 4 * cnt
    if cnt > 65536 or ids_at + 8 * cnt > len(toc_data):
        return toc_data, 0
    out = bytearray(toc_data)
    changed = 0
    for i in range(cnt):
        pos = ids_at + 8 * i
        old = struct.unpack_from("<Q", out, pos)[0]
        new = id_map.get(old)
        if new is not None and new != old:
            struct.pack_into("<Q", out, pos, new)
            changed += 1
    return bytes(out), changed


def _source_material_tri_candidates(
    data: dict[str, Any], selection: dict[str, list[str]]
) -> list[dict[str, Any]]:
    """Per-(mesh, material) and aggregated per-material triangle counts for head + hair meshes."""
    per_mesh: dict[tuple[str, str], int] = defaultdict(int)
    per_mat: dict[str, int] = defaultdict(int)
    roles: dict[str, str] = {}
    for role in ("head", "hair"):
        out_role = "face" if role == "head" else "hair"
        for mesh_name in selection.get(role, []):
            mesh = data["meshes"].get(mesh_name)
            if mesh is None:
                continue
            mats = [str(x) for x in np.asarray(mesh.get("mats", [])).tolist()]
            tri_mat = np.asarray(mesh.get("tri_mat", []), dtype=np.int64)
            for i, mat in enumerate(mats):
                n = int((tri_mat == i).sum()) if tri_mat.size else 0
                if n <= 0:
                    continue
                per_mesh[(mesh_name, mat)] += n
                per_mat[mat] += n
                roles.setdefault(mat, out_role)
    cands: list[dict[str, Any]] = []
    for (mesh_name, mat), n in per_mesh.items():
        cands.append({"role": roles.get(mat, "face"), "tris": n, "label": f"{mesh_name}:{mat}"})
    for mat, n in per_mat.items():
        cands.append({"role": roles.get(mat, "face"), "tris": n, "label": mat})
    return cands


def _classify_head_slots(
    head_units: list[tuple[str, bytes, bytes]],
    mat_patch_ids: set[int],
    body_old_ids: set[int],
    src_cands: list[dict[str, Any]],
    logs: list[str],
    warnings: list[str],
) -> dict[int, str]:
    """Map old ias-pack material IDs in the helmet patch to roles: body / face / hair."""
    slot_tris: dict[int, int] = defaultdict(int)
    slot_bbox: dict[int, list[float]] = {}
    fallback_ids: list[int] = []
    for uhex, toc, gpu in head_units:
        ids = unit_material_table(toc)
        if not ids:
            continue
        secs = _unit_lod0_sections(toc, gpu)
        if not secs:
            fallback_ids.extend([x for x in ids if x in mat_patch_ids])
            continue
        for sec in secs:
            slot = sec["mat_slot"]
            if slot < 0 or slot >= len(ids):
                continue
            old = ids[slot]
            if old not in mat_patch_ids:
                continue
            slot_tris[old] += sec["tris"]
            bb = slot_bbox.get(old)
            if bb is None:
                slot_bbox[old] = [sec["bbox_min"][0], sec["bbox_max"][0]]
            else:
                bb[0] = min(bb[0], sec["bbox_min"][0])
                bb[1] = max(bb[1], sec["bbox_max"][0])
        for x in ids:
            if x in mat_patch_ids and x not in slot_tris:
                fallback_ids.append(x)

    role_of: dict[int, str] = {}
    for old_id, tris in slot_tris.items():
        exact = [c for c in src_cands if c["tris"] == tris]
        role = ""
        if exact:
            exact_roles = {c["role"] for c in exact}
            role = exact[0]["role"] if len(exact_roles) == 1 else ("face" if "face" in exact_roles else exact[0]["role"])
            logs.append(
                f"VRC head material 0x{old_id:016x}: {tris} tris -> {role} "
                f"(match {exact[0]['label']})"
            )
        else:
            near = sorted(src_cands, key=lambda c: abs(c["tris"] - tris))
            if near and abs(near[0]["tris"] - tris) <= max(4, int(0.02 * near[0]["tris"])):
                role = near[0]["role"]
                warnings.append(
                    f"VRC head material 0x{old_id:016x}: {tris} tris approximated to {role} "
                    f"({near[0]['label']} {near[0]['tris']} tris)"
                )
                logs.append(f"VRC head material 0x{old_id:016x}: {tris} tris ~ {role} ({near[0]['label']})")
            elif old_id in body_old_ids:
                role = "body"
                logs.append(f"VRC head material 0x{old_id:016x}: {tris} tris -> body (shared with body Units)")
            else:
                bb = slot_bbox.get(old_id, [0.0, 0.0])
                role = "hair" if (bb[1] - bb[0]) > 0.22 else "face"
                warnings.append(
                    f"VRC head material 0x{old_id:016x}: {tris} tris unmatched -> fallback {role}"
                )
                logs.append(f"VRC head material 0x{old_id:016x}: {tris} tris -> {role} (bbox fallback)")
        role_of[old_id] = role
    for old_id in fallback_ids:
        if old_id in role_of:
            continue
        role_of[old_id] = "body" if old_id in body_old_ids else "face"
        logs.append(f"VRC head material 0x{old_id:016x}: undecoded slot -> {role_of[old_id]}")
    return role_of


# ---------------------------------------------------------------------------
# VRC role material compilation (Route C MaterialCompiler + vpk2patch chain)
# ---------------------------------------------------------------------------

def _carrier_shapes(skel: SkyrimSkeleton, compiled: list[Any]) -> list[tuple[Any, str, bool]]:
    """Minimal dummy shapes that carry each compiled material through `vpk2patch`."""
    from .nif_reader import NifShader, NifShape

    core_bones = [
        "NPC Pelvis [Pelv]", "NPC Spine [Spn0]", "NPC Spine1 [Spn1]", "NPC Spine2 [Spn2]",
        "NPC Neck [Neck]", "NPC Head [Head]",
        "NPC L Clavicle [LClv]", "NPC L UpperArm [LUar]", "NPC L Forearm [LLar]", "NPC L Hand [LHnd]",
        "NPC R Clavicle [RClv]", "NPC R UpperArm [RUar]", "NPC R Forearm [RLar]", "NPC R Hand [RHnd]",
        "NPC L Thigh [LThg]", "NPC L Calf [LClf]", "NPC L Foot [Lft ]", "NPC L Toe0 [LToe]",
        "NPC R Thigh [RThg]", "NPC R Calf [RClf]", "NPC R Foot [Rft ]", "NPC R Toe0 [RToe]",
    ]
    core_bones = [b for b in core_bones if b in skel.world_mats] or ["NPC Pelvis [Pelv]"]

    def _skeleton_carrier(mat_name: str) -> Any:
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
            name=mat_name, source_nif="dummy",
            vertices=np.vstack(verts_l), normals=np.vstack(nrms_l), uvs=np.vstack(uvs_l),
            triangles=np.vstack(tris_l), colors=None, bone_names=list(core_bones),
            bone_indices=np.vstack(bi_l), bone_weights=np.vstack(bw_l), shader=NifShader(),
        )

    dummy_verts = np.array([[0.0, 0.0, 60.0], [1.0, 0.0, 60.0], [0.0, 1.0, 60.0]], dtype=np.float64)
    dummy_nrms = np.array([[0.0, -1.0, 0.0]] * 3, dtype=np.float64)
    dummy_uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    dummy_tris = np.array([[0, 1, 2]], dtype=np.int32)
    dummy_bi = np.zeros((3, 4), dtype=np.int32)
    dummy_bw = np.array([[1.0, 0.0, 0.0, 0.0]] * 3, dtype=np.float32)

    tagged: list[tuple[Any, str, bool]] = []
    for i, cm in enumerate(compiled):
        if i == 0:
            sh = _skeleton_carrier(cm.name)
        else:
            sh = NifShape(
                name=cm.name, source_nif="dummy", vertices=dummy_verts, normals=dummy_nrms,
                uvs=dummy_uvs, triangles=dummy_tris, colors=None, bone_names=["NPC Pelvis [Pelv]"],
                bone_indices=dummy_bi, bone_weights=dummy_bw, shader=NifShader(),
            )
        tagged.append((sh, cm.name, False))
    return tagged


def compile_vrc_role_materials(
    cfg: ProjectConfig,
    vfs: Mo2Vfs,
    skel: SkyrimSkeleton,
    role_shapes: list[tuple[str, Any]],
    work_dir: Path,
    warnings: list[str],
    decoder: Any = None,
) -> dict[str, Any]:
    """Compile genuine HD2 Material + Texture entries for the VRC body/face/hair roles."""
    from .materials import MaterialCompiler, sanitize_mat_name
    from .skeleton import build_source_rig_and_retarget
    from .source_writer import compile_source_model, write_vpk
    from .vrc_pipeline import _VrcVfs

    tex_cache = work_dir / "_tex_cache"
    vrc_tex_dir = work_dir / "vrc_tex"
    model_folder = sanitize_mat_name(cfg.name)
    vrc_cfg = replace(
        cfg,
        materials=replace(
            cfg.materials,
            auto_material_presets=False,
            bake_facetint=False,
        ),
    )
    vrc_vfs = _VrcVfs(vfs, vrc_tex_dir)
    compiler = MaterialCompiler(
        cfg=vrc_cfg, vfs=vrc_vfs, model_folder=model_folder, cache_dir=tex_cache, decoder=decoder
    )
    compiler.predecode_shapes([s for _, s in role_shapes])

    compiled: list[Any] = []
    role_materials: dict[str, str] = {}
    seen_names: set[str] = set()
    for role, shape in role_shapes:
        cm = compiler.compile_shape_material(shape, f"vrc_{role}")
        if cm.name in seen_names:
            raise RuntimeError(f"VRC role material name collision: {cm.name}")
        seen_names.add(cm.name)
        compiled.append(cm)
        role_materials[role] = cm.name

    dummy_tagged = _carrier_shapes(skel, compiled)
    bones, retargeted_parts, _bone_map = build_source_rig_and_retarget(
        shapes=dummy_tagged, skel=skel, cfg=cfg.rig
    )
    mat_vpk_dir = work_dir / "_vrc_mat_vpk"
    mat_vpk_dir.mkdir(parents=True, exist_ok=True)
    model_stem = "models/survivors/survivor_namvet"
    internal_mdl_name = "survivors/survivor_namvet.mdl"
    material_dir = f"models/{model_folder}"
    mdl_bytes, vvd_bytes, vtx_bytes = compile_source_model(
        model_internal_name=internal_mdl_name,
        material_folder=material_dir,
        bones=bones,
        parts=retargeted_parts,
        materials=compiled,
    )
    vpk_files: dict[str, bytes] = {
        f"{model_stem}.mdl": mdl_bytes,
        f"{model_stem}.vvd": vvd_bytes,
        f"{model_stem}.dx90.vtx": vtx_bytes,
    }
    for cm in compiled:
        vpk_files[f"materials/{material_dir}/{cm.name}.vmt"] = cm.vmt_text.encode("utf-8")
        for tstem, tbytes in cm.textures.items():
            vpk_files[f"materials/{material_dir}/{tstem}.vtf"] = tbytes
    vpk_path = mat_vpk_dir / f"{model_folder}_vrc_mats.vpk"
    write_vpk(vpk_path, vpk_files)

    cfg_mat = ProjectConfig.from_dict(cfg.to_dict())
    cfg_mat.hd2.auto_import = False
    cfg_mat.hd2.embed_physbones = False
    cfg_mat.hd2.vpk2patch_extra_args = list(cfg.hd2.vpk2patch_extra_args) + [
        "--id-namespace", f"{cfg.name}_vrc_body"
    ]
    hd2_res = run_vpk2patch(cfg_mat, vpk_path, mat_vpk_dir)
    if not hd2_res.ok or hd2_res.patch_file is None:
        raise RuntimeError(f"Failed to compile VRC body materials via vpk2patch: {hd2_res.logs}")
    try:
        from .pipeline import _activate_emissive_and_translucent_materials

        _activate_emissive_and_translucent_materials(cfg_mat, hd2_res, compiled, mat_vpk_dir, warnings)
    except Exception as exc:  # pragma: no cover - optional shader upgrade
        warnings.append(f"VRC material emissive/translucent activation skipped: {exc}")

    mod_dir = hd2_res.patch_file.parent
    sec_path = mod_dir / "sections.json"
    mat_patch = mod_dir / f"{_MAT_PACK_ARCHIVE}.patch_1"
    if not sec_path.is_file() or not mat_patch.is_file():
        raise FileNotFoundError(f"vpk2patch did not produce sections.json / patch_1 in {mod_dir}")
    sec_doc = json.loads(sec_path.read_text(encoding="utf-8"))
    mat_name_to_id: dict[str, int] = {}
    for u_item in sec_doc.get("units", []):
        for sec in u_item.get("sections", []):
            src_m = str(sec.get("sourceMaterial") or "").strip()
            mid_hex = str(sec.get("materialId") or "").strip()
            if src_m and mid_hex:
                mat_name_to_id[src_m] = int(mid_hex, 16)

    mat_hdr, _toff, mat_entries = parse_patch_toc(mat_patch)
    entries = [e for e in mat_entries if e.type_id in (TYPE_MATERIAL, TYPE_TEXTURE)]
    return {
        "role_materials": role_materials,
        "mat_name_to_id": mat_name_to_id,
        "entries": entries,
        "header": mat_hdr,
        "compiled": compiled,
    }


# ---------------------------------------------------------------------------
# ias pack invocation + base-mod staging
# ---------------------------------------------------------------------------

def _run_ias_pack(
    cfg: ProjectConfig,
    fbx_path: Path,
    body_archive: str,
    helmet_archive: str,
    work_dir: Path,
    logs: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    """Invoke `hd2mod ias pack source` and return its parsed JSON result."""
    exe = Path(cfg.paths.hd2mod_exe)
    if not exe.is_file():
        raise FileNotFoundError(f"hd2mod.exe not found: {exe}")
    gen_dir = _ensure_generator_dir(cfg, work_dir, logs)
    aqsdk_dir = _find_aqsdk_dir(cfg)
    texconv = _find_texconv(cfg)
    out_dir = work_dir / "ias_pack"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(exe), "ias", "pack", "source", str(fbx_path),
        "--manager-root", str(cfg.paths.hd2_manager_root),
        "--game-data", str(cfg.paths.hd2_game_data),
        "--output", str(out_dir),
        *(["--ias", str(gen_dir)] if gen_dir is not None else []),
        "--aqsdk", str(aqsdk_dir),
        "--texconv", str(texconv),
        "--body-archive", body_archive,
        "--helmet-archive", helmet_archive,
        "--name", cfg.name,
        "--rig-gender", (cfg.body.vrc_ias_rig_gender or "female"),
        "--json",
    ]
    env = os.environ.copy()
    assimp_dir = _find_assimp_dir()
    if assimp_dir is not None:
        env["PATH"] = f"{assimp_dir}{os.pathsep}{env.get('PATH', '')}"
    else:
        warnings.append("assimp.dll directory not found under %LOCALAPPDATA%\\Temp\\.net\\hd2mod; ias pack may fail.")
    logs.append(f"Running hd2mod ias pack source ({body_archive}/{helmet_archive}) -> {out_dir}")
    t0 = time.time()
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=900, env=env, cwd=str(cfg.paths.hd2_manager_root),
    )
    if gen_dir is None and proc.returncode != 0:
        worker_fallback = Path(cfg.paths.hd2_manager_root) / "ias" / "worker"
        combined = f"{proc.stdout or ''}\n{proc.stderr or ''}".lower()
        if worker_fallback.is_dir() and ("--ias" in combined or "missing" in combined or "缺少" in combined):
            cmd_fb = [*cmd[:-1], "--ias", str(worker_fallback), "--json"]
            if out_dir.exists():
                shutil.rmtree(out_dir)
            proc = subprocess.run(
                cmd_fb, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=900, env=env, cwd=str(cfg.paths.hd2_manager_root),
            )
            cmd = cmd_fb
    elapsed = time.time() - t0
    (work_dir / "ias_pack.log").write_text(
        f"CMD: {cmd}\nRC: {proc.returncode}\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
        encoding="utf-8",
    )
    result = _parse_trailing_json(proc.stdout) or {}
    if proc.returncode != 0 or not result.get("isSuccess") or not result.get("mainModZip"):
        errs = result.get("errors") or []
        detail = "; ".join(str(e) for e in errs) or (proc.stderr or proc.stdout)[-1500:]
        raise RuntimeError(f"hd2mod ias pack source failed (rc={proc.returncode}): {detail}")
    for w in result.get("warnings") or []:
        warnings.append(f"ias pack: {w}")
    logs.append(
        f"ias pack finished in {elapsed:.1f}s: modelId={result.get('modelId')} "
        f"main={Path(result['mainModZip']).name}"
    )
    (work_dir / "ias_pack_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def _locate_ias_outputs(extracted_files: Path, body_archive: str, helmet_archive: str) -> dict[str, Path]:
    """Find the body / helmet / material patches inside the extracted IAS_MainMod.zip."""
    def _patch(stem: str) -> Path:
        p = extracted_files / f"{stem}.patch_0"
        if not p.is_file():
            raise FileNotFoundError(f"ias pack output missing {p.name} in {extracted_files}")
        return p

    body_patch = _patch(body_archive.lower())
    head_patch = _patch(helmet_archive.lower())
    mat_cands = sorted(
        p for p in extracted_files.glob(f"{_MAT_PACK_ARCHIVE}.patch_*")
        if ".gpu_resources" not in p.name and ".stream" not in p.name
    )
    if not mat_cands:
        raise FileNotFoundError(f"ias pack output missing {_MAT_PACK_ARCHIVE}.patch_* in {extracted_files}")
    return {"body": body_patch, "head": head_patch, "material": mat_cands[0]}


def _stage_base_mod(
    cfg: ProjectConfig,
    work_dir: Path,
    patches: dict[str, Path],
    id_map: dict[int, int],
    mat_entries: list[PatchEntryPayload],
    mat_hdr: bytes,
    logs: list[str],
) -> dict[str, Path]:
    """Write the rewritten ias-pack patches as a Route B base mod (`-本体` / `-头` / `-材质包`)."""
    safe = "".join(c if (c.isalnum() or c in "_-") else "_" for c in cfg.name).strip("_") or "vrc_body"
    root = work_dir / "vrc_ias_base"
    fam = f"{safe}_VRC"
    if root.exists():
        shutil.rmtree(root)
    body_dir = root / f"{fam}-本体"
    head_dir = root / f"{fam}-头"
    mat_dir = root / f"{fam}-材质包"
    for d in (body_dir, head_dir, mat_dir):
        d.mkdir(parents=True, exist_ok=True)

    def _rewrite(src: Path, dst: Path) -> int:
        hdr, _toff, entries = parse_patch_toc(src)
        new_entries: list[PatchEntryPayload] = []
        changed = 0
        for e in entries:
            if e.type_id == TYPE_UNIT:
                ntoc, n = _rewrite_unit_material_ids(e.toc_data, id_map)
                changed += n
                if n:
                    e = PatchEntryPayload(
                        file_id=e.file_id, type_id=e.type_id, toc_data=ntoc,
                        stream_data=e.stream_data, gpu_data=e.gpu_data,
                        unk1=e.unk1, unk2=e.unk2, unk3=e.unk3, unk4=e.unk4,
                    )
            new_entries.append(e)
        write_patch_triad(dst, hdr, new_entries)
        return changed

    body_changed = _rewrite(patches["body"], body_dir / patches["body"].name)
    head_changed = _rewrite(patches["head"], head_dir / patches["head"].name)
    out_mat = mat_dir / f"{_MAT_PACK_ARCHIVE}.patch_0"
    write_patch_triad(out_mat, mat_hdr, mat_entries)
    logs.append(
        f"Staged VRC base mod: {fam} (rewrote {body_changed} body + {head_changed} head material bindings, "
        f"{len(mat_entries)} compiled material/texture entries)"
    )
    return {"root": root, "family": fam, "body": body_dir / patches["body"].name,
            "head": head_dir / patches["head"].name, "material": out_mat}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _prepare_vrc_ias_base(
    cfg: ProjectConfig,
    out_dir: Path,
    work_dir: Path,
    logs: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    """Route D front half: VRC source -> ias pack body -> real VRC materials -> rewritten base mod.

    Steps 1-5 shared by the full Route D build and the base-only (spare body base) mode.
    """
    from . import vrc_worker as vw
    from .materials import TextureDecoder, sanitize_mat_name
    from .vrc_pipeline import _build_vrc_synth_shape

    vrc_fbx = (cfg.body.vrc_fbx or "").strip()
    if not vrc_fbx:
        raise ValueError("Route D (vrc_ias_pack) requires body.vrc_fbx (FBX, 7z/zip archive or folder path)")
    if not cfg.paths.blender_exe or not Path(cfg.paths.blender_exe).is_file():
        raise FileNotFoundError(f"Blender executable not found: {cfg.paths.blender_exe}")
    armor_code = (cfg.hd2.ias_armor or "").strip()
    if not armor_code:
        raise ValueError("Route D requires an explicit hd2.ias_armor (e.g. 'UF-16' or 'DP-8')")
    armors = list_ias_armors(cfg)
    armor = next((a for a in armors if str(a.get("code", "")).upper() == armor_code.upper()), None)
    if armor is None:
        raise ValueError(f"Unknown hd2.ias_armor {armor_code!r}; known: {[a.get('code') for a in armors]}")
    body_archive = str(armor["body_archive"]).lower()
    helmet_archive = str(armor["helmet_archive"]).lower()

    # 1. Resolve VRC source + import manifest
    t0 = time.time()
    res = vw.resolve_vrc_source(
        vrc_fbx, work_dir=work_dir, texture_dir=cfg.body.vrc_texture_dir or None,
        archive_password=cfg.body.vrc_archive_password or "",
    )
    logs.append(f"VRC source: {res['fbx_path']} (textures: {len(res['textures'])} PNG in {res['texture_dir'] or 'none'})")
    manifest = vw.run_vrc_import(
        res["fbx_path"], work_dir, blender_exe=cfg.paths.blender_exe, meshes=None, shape_keys={}
    )
    selection = select_vrc_meshes_for_ias(manifest, cfg)
    selected_names = selection["body"] + selection["head"] + selection["hair"]
    if not selection["body"] and not selection["head"]:
        raise RuntimeError("No VRC body/head mesh selected; set body.vrc_mesh_map")
    logs.append(
        "VRC selection: " + ", ".join(f"{r}={selection[r]}" for r in ("body", "head", "hair"))
        + f" ({len(selected_names)} meshes, import {time.time() - t0:.1f}s)"
    )
    data = vw.load_vrc_import(work_dir)

    # 2. Strip FBX to body/head/hair (+ copy role PNGs beside it)
    t0 = time.time()
    strip_dir = work_dir / "vrc_body_fbx"
    if strip_dir.exists():
        shutil.rmtree(strip_dir)
    strip_dir.mkdir(parents=True, exist_ok=True)
    src_stem = Path(res["fbx_path"]).stem
    stripped_fbx = strip_dir / f"{src_stem}_body_only.fbx"
    strip_res = vw.strip_vrc_fbx(
        res["fbx_path"], selected_names, stripped_fbx, blender_exe=cfg.paths.blender_exe,
        bone_rename=cfg.body.vrc_bone_rename or None,
        shape_keys=cfg.body.vrc_shape_keys or None,
    )
    logs.append(
        f"Stripped FBX: kept {len(strip_res.get('kept', []))} meshes, removed {len(strip_res.get('removed', []))}, "
        f"renamed {strip_res.get('renamed_bones', 0)} bones -> {stripped_fbx.name} ({time.time() - t0:.1f}s)"
    )
    if strip_res.get("shape_keys_applied"):
        logs.append(
            "Applied VRC shape keys: "
            + ", ".join(f"{k}={v:g}" for k, v in strip_res["shape_keys_applied"].items())
        )

    vrc_tex_dir = work_dir / "vrc_tex"
    vrc_tex_dir.mkdir(parents=True, exist_ok=True)
    enable_liltoon = bool(getattr(cfg.body, "vrc_liltoon_shaders", True))
    role_shapes: list[tuple[str, Any]] = []
    role_pngs: dict[str, str] = {}
    role_mat_names: dict[str, str] = {}
    for role in ("body", "head", "hair"):
        names = selection.get(role, [])
        if not names:
            continue
        mesh = data["meshes"][names[0]]
        mats = [str(m) for m in np.asarray(mesh.get("mats", [])).tolist() if str(m)]
        mat_name = mats[0] if mats else f"vrc_{role}"
        info = vw.resolve_vrc_base_material(res, mat_name, role, work_dir)
        if info is None or info.get("skip") or not info.get("png"):
            tex_map = res.get("textures") or {}
            sample = ", ".join(sorted(tex_map.keys())[:10]) or "<none>"
            raise FileNotFoundError(
                f"No PNG texture matched VRC material {mat_name!r} (role={role}); set body.vrc_texture_dir "
                f"[source={res.get('source')!r}, texture_dir={res.get('texture_dir')!r}, "
                f"textures={len(tex_map)} ({sample})]"
            )
        png = str(info["png"])
        shutil.copy2(png, strip_dir / Path(png).name)
        for aux_key in ("normal_png", "emission_png"):
            aux = info.get(aux_key)
            if aux and Path(aux).is_file():
                dst_aux = strip_dir / Path(aux).name
                if not dst_aux.exists():
                    shutil.copy2(aux, dst_aux)
        shader_type = {"body": 5, "head": 0, "hair": 6}.get(role, 0)
        default_alpha = None if role == "body" else 0x0200
        shape, meta = _build_vrc_synth_shape(
            f"VRC_{role.capitalize()}",
            info,
            texconv=Path(cfg.paths.texconv),
            vrc_tex_dir=vrc_tex_dir,
            shader_type=shader_type,
            default_alpha_flags=default_alpha,
            enable_liltoon=enable_liltoon,
            role=role,
            tex_slug=f"{role}_{sanitize_mat_name(mat_name)}",
        )
        role_shapes.append((role, shape))
        role_pngs[role] = png
        role_mat_names[role] = mat_name
        logs.append(
            f"VRC material {role}: {mat_name} -> {Path(png).name} -> {Path(meta['dds_path']).name}"
            f" ({meta['surface_mode']}"
            f"{', +N' if meta['has_normal'] else ''}"
            f"{', +E' if meta['has_emission'] else ''})"
        )

    # 3. ias pack source
    ias_res = _run_ias_pack(cfg, stripped_fbx, body_archive, helmet_archive, work_dir, logs, warnings)
    extract_dir = work_dir / "ias_pack" / "extracted"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    with zipfile.ZipFile(ias_res["mainModZip"]) as zf:
        zf.extractall(extract_dir)
    patches = _locate_ias_outputs(extract_dir / "Files", body_archive, helmet_archive)

    # 4. Compile real VRC role materials
    t0 = time.time()
    vfs = Mo2Vfs(cfg)
    skel = SkyrimSkeleton.load(vfs.resolve_skeleton())
    decoder = TextureDecoder(cfg.paths.texconv, work_dir / "_tex_cache")
    mat_res = compile_vrc_role_materials(cfg, vfs, skel, role_shapes, work_dir, warnings, decoder=decoder)
    role_materials: dict[str, str] = mat_res["role_materials"]
    mat_name_to_id: dict[str, int] = mat_res["mat_name_to_id"]
    logs.append(
        f"Compiled VRC role materials in {time.time() - t0:.1f}s: "
        + ", ".join(f"{r}={n}(0x{mat_name_to_id.get(n, 0):016x})" for r, n in role_materials.items())
    )
    role_target_ids: dict[str, int] = {}
    for role, mname in role_materials.items():
        mid = mat_name_to_id.get(mname)
        if mid is None:
            warnings.append(f"VRC role material {role} ({mname}) missing from vpk2patch sections.json")
        else:
            role_target_ids[role] = mid

    # 5. Classify old ias-pack material IDs and build the rewrite map
    _hdr, _toff, body_ents = parse_patch_toc(patches["body"])
    _hhdr, _htoff, head_ents = parse_patch_toc(patches["head"])
    _mhdr, _mtoff, mat_ents = parse_patch_toc(patches["material"])
    mat_patch_ids = {e.file_id for e in mat_ents if e.type_id in (TYPE_MATERIAL, TYPE_TEXTURE)}
    body_old_ids: set[int] = set()
    for e in body_ents:
        if e.type_id == TYPE_UNIT:
            body_old_ids.update(x for x in unit_material_table(e.toc_data) if x in mat_patch_ids)
    head_units = [
        (f"{e.file_id:016x}", e.toc_data, e.gpu_data)
        for e in head_ents if e.type_id == TYPE_UNIT and len(e.gpu_data) > 1000
    ]
    src_cands = _source_material_tri_candidates(data, selection)
    role_of_old = _classify_head_slots(head_units, mat_patch_ids, body_old_ids, src_cands, logs, warnings)
    for old_id in body_old_ids:
        role_of_old.setdefault(old_id, "body")
    # Any remaining placeholder material not bound to a decoded slot -> body material
    for old_id in mat_patch_ids - set(role_of_old):
        if old_id in body_old_ids:
            role_of_old[old_id] = "body"
    id_map: dict[int, int] = {}
    role_map_log: list[dict[str, Any]] = []
    for old_id, role in sorted(role_of_old.items()):
        # Classified roles use "face" (head patch sections); compiled role keys use "head".
        target = role_target_ids.get("head" if role == "face" else role)
        if target is None:
            warnings.append(f"No compiled VRC material for role {role!r}; placeholder 0x{old_id:016x} left as is")
            role_map_log.append({"old": f"0x{old_id:016x}", "role": role, "new": None})
            continue
        id_map[old_id] = target
        role_map_log.append({"old": f"0x{old_id:016x}", "role": role, "new": f"0x{target:016x}"})
    logs.append(
        "VRC material rewrite: " + ", ".join(
            f"{m['old']}->{m['role']}({m['new']})" for m in role_map_log
        )
    )

    staged = _stage_base_mod(cfg, work_dir, patches, id_map, mat_res["entries"], mat_res["header"], logs)
    return {
        "res": res,
        "selection": selection,
        "stripped_fbx": stripped_fbx,
        "ias_res": ias_res,
        "patches": patches,
        "role_materials": role_materials,
        "mat_name_to_id": mat_name_to_id,
        "role_target_ids": role_target_ids,
        "role_map_log": role_map_log,
        "role_pngs": role_pngs,
        "role_mat_names": role_mat_names,
        "compiled_materials": mat_res["compiled"],
        "armor_code": armor_code,
        "body_archive": body_archive,
        "helmet_archive": helmet_archive,
        "staged": staged,
    }


def _route_d_material_doc(prep: dict[str, Any]) -> dict[str, Any]:
    role_materials = prep["role_materials"]
    role_target_ids = prep["role_target_ids"]
    role_mat_names = prep["role_mat_names"]
    role_pngs = prep["role_pngs"]
    return {
        "roles": {
            r: {
                "source_material": role_mat_names.get(r),
                "png": role_pngs.get(r),
                "compiled_name": role_materials.get(r),
                "compiled_id": f"0x{role_target_ids[r]:016x}" if r in role_target_ids else None,
            }
            for r in role_materials
        },
        "rewrite": prep["role_map_log"],
    }


def _route_d_ias_doc(prep: dict[str, Any]) -> dict[str, Any]:
    ias_res = prep["ias_res"]
    return {
        "model_id": ias_res.get("modelId"),
        "main_mod_zip": ias_res.get("mainModZip"),
        "companion_zip": ias_res.get("companionZip"),
        "warnings": ias_res.get("warnings") or [],
    }


def run_vrc_ias_pack_pipeline(cfg: ProjectConfig):
    """Route D: VRC FBX -> `hd2mod ias pack` body -> real VRC materials -> Route B outfit build."""
    t_all = time.time()
    out_dir = Path(cfg.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir if cfg.hd2.keep_unpacked else (out_dir / "_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    logs: list[str] = []
    warnings: list[str] = []

    from .hd2_base_mod import run_hd2_base_mod_pipeline

    prep = _prepare_vrc_ias_base(cfg, out_dir, work_dir, logs, warnings)
    staged = prep["staged"]

    # 6. Hand the staged base mod to Route B
    rb_cfg = ProjectConfig.from_dict(cfg.to_dict())
    rb_cfg.body.preset = "hd2_mod"
    rb_cfg.body.base_hd2_mod = str(staged["body"])
    rb_cfg.body.base_hd2_material_mod = str(staged["material"])
    rb_cfg.hd2.ias_armor = prep["armor_code"]
    report = run_hd2_base_mod_pipeline(rb_cfg)

    report.hd2_logs = logs + list(report.hd2_logs)
    report.warnings = warnings + list(report.warnings)
    (out_dir / "build_report.json").write_text(
        json.dumps(report.__dict__, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    route_doc = {
        "route": "vrc_ias_pack",
        "elapsed_sec": round(time.time() - t_all, 1),
        "vrc_archive": (cfg.body.vrc_fbx or "").strip(),
        "vrc_source": prep["res"]["fbx_path"],
        "selection": prep["selection"],
        "stripped_fbx": str(prep["stripped_fbx"]),
        "ias_pack": _route_d_ias_doc(prep),
        "armor": {
            "code": prep["armor_code"],
            "body_archive": prep["body_archive"],
            "helmet_archive": prep["helmet_archive"],
        },
        "vrc_materials": _route_d_material_doc(prep),
        "staged_base_mod": {k: str(v) for k, v in staged.items() if k != "family"},
        "logs": logs,
        "warnings": warnings,
    }
    (out_dir / "vrc_ias_pack_report.json").write_text(
        json.dumps(route_doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def run_vrc_ias_base_pipeline(cfg: ProjectConfig):
    """Route D base-only: stage the VRC `-本体/-头/-材质包` base mod as a spare body base.

    Skips the Route B outfit build; copies the staged base into ``body.vrc_base_out_dir/<name>/``
    (or ``<output_dir>/vrc_ias_base`` when unset) and writes ``vrc_base_report.json``.
    """
    from .pipeline import BuildReport

    t_all = time.time()
    out_dir = Path(cfg.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir if cfg.hd2.keep_unpacked else (out_dir / "_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    logs: list[str] = []
    warnings: list[str] = []

    prep = _prepare_vrc_ias_base(cfg, out_dir, work_dir, logs, warnings)
    staged = prep["staged"]

    lib_root = (cfg.body.vrc_base_out_dir or "").strip()
    dest_root = (Path(lib_root).resolve() / cfg.name) if lib_root else (out_dir / "vrc_ias_base")
    if dest_root.exists():
        shutil.rmtree(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    copied: dict[str, str] = {}
    for key in ("body", "head", "material"):
        src_patch = Path(staged[key])
        dst_dir = dest_root / src_patch.parent.name
        shutil.copytree(src_patch.parent, dst_dir)
        copied[key] = str(dst_dir / src_patch.name)
    logs.append(f"VRC base stored: {dest_root}")

    prereq_zip_path: Path | None = None
    has_native_latex = any(
        getattr(cm, "translucent_spec", None) is not None
        and cm.translucent_spec.get("kind") in ("native_latex", "native_cutout_emissive")
        for cm in (prep.get("compiled_materials") or [])
    )
    if (
        has_native_latex
        and cfg.materials.latex_translucent_prereq_zip
        and cfg.materials.latex_use_prereq_queues
        and cfg.paths.hd2_game_data
    ):
        try:
            from .native_shader_mat import build_translucent_prerequisite_zip

            prereq_out = dest_root / f"{cfg.name}_prereq_ee6b1ba7e22d71ed.zip"
            prereq_zip_path = build_translucent_prerequisite_zip(
                output_zip=prereq_out,
                game_data_dir=Path(cfg.paths.hd2_game_data),
                hd2mod_exe=Path(cfg.paths.hd2mod_exe) if cfg.paths.hd2mod_exe else None,
                cache_dir=work_dir / "_tex_cache" / "_carrier_cache",
            )
            logs.append(f"Built shared translucent prerequisite ZIP: {prereq_zip_path}")
        except Exception as exc:
            warnings.append(f"VRC base translucent prerequisite ZIP export failed: {exc}")

    base_doc = {
        "route": "vrc_ias_pack_base",
        "elapsed_sec": round(time.time() - t_all, 1),
        "name": cfg.name,
        "vrc_archive": (cfg.body.vrc_fbx or "").strip(),
        "vrc_source": prep["res"]["fbx_path"],
        "selection": prep["selection"],
        "stripped_fbx": str(prep["stripped_fbx"]),
        "ias_pack": _route_d_ias_doc(prep),
        "armor": {
            "code": prep["armor_code"],
            "body_archive": prep["body_archive"],
            "helmet_archive": prep["helmet_archive"],
        },
        "vrc_materials": _route_d_material_doc(prep),
        "base_dir": str(dest_root),
        "base_files": copied,
        "translucent_prereq_zip_path": str(prereq_zip_path) if prereq_zip_path else None,
        "staged_base_mod": {k: str(v) for k, v in staged.items() if k != "family"},
        "logs": logs,
        "warnings": warnings,
    }
    doc_text = json.dumps(base_doc, ensure_ascii=False, indent=2)
    (dest_root / "vrc_base_report.json").write_text(doc_text, encoding="utf-8")
    (out_dir / "vrc_base_report.json").write_text(doc_text, encoding="utf-8")

    report = BuildReport(
        name=cfg.name,
        output_dir=str(dest_root),
        vpk_path="",
        translucent_prereq_zip_path=str(prereq_zip_path) if prereq_zip_path else None,
        ias_armor=prep["armor_code"],
        hd2_logs=logs,
        warnings=warnings,
        materials=[
            {"name": m.get("compiled_name") or r, "material_id_hex": m.get("compiled_id") or ""}
            for r, m in _route_d_material_doc(prep)["roles"].items()
        ],
    )
    report_dict = dict(report.__dict__)
    report_dict["vrc_base_dir"] = str(dest_root)
    report_dict["vrc_base_files"] = copied
    (out_dir / "build_report.json").write_text(
        json.dumps(report_dict, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
