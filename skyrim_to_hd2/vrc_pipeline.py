"""Route C: VRChat FBX base body -> HD2 package pipeline (M1: native track).

`body.preset = "vrc_fbx"` dispatches here from :func:`skyrim_to_hd2.pipeline.run_pipeline`.
The route reuses route A's Source VPK backend (``source_writer`` -> ``vpk2patch`` ->
``export_native_armor_patch``) and swaps the Skyrim body/head for VRChat meshes:

1. Load the Skyrim skeleton + outfit NIFs (BodySlide morphed) exactly like route A.
2. Import the VRC FBX/zip via :mod:`skyrim_to_hd2.vrc_worker` (body / head / optional hair).
3. Convert VRC PNGs to DDS, build synthetic ``NifShape``s and compile them through
   ``MaterialCompiler`` with a tiny path adapter for ``vrc/*`` textures.
4. Warp VRC meshes from VRC rest pose onto the route A ValveBiped Source skeleton
   (:mod:`skyrim_to_hd2.vrc_skeleton`) so VRC parts and outfit parts share one rig.
5. Compile MDL/VVD/VTX + VMT/VTF into a VPK, run ``vpk2patch`` and export the native
   replacement ZIP for the configured target armor.

M1 intentionally leaves hair physics and the IAS custom-rig track out; those land in M2/M3.
"""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import numpy as np

from . import vrc_ias_rig as via
from . import vrc_skeleton as vs
from . import vrc_worker as vw
from .bodyslide import DiffCache, resolve_preset
from .config import ProjectConfig
from .hd2_bridge import import_sources_to_library, patch_section_material_names, resolve_import_sources, run_vpk2patch
from .ias_exporter import IasExportResult, _load_ias_source_table_63
from .materials import CompiledMaterial, MaterialCompiler, TextureDecoder, sanitize_mat_name
from .mo2 import Mo2Vfs
from .native_shader_mat import build_translucent_prerequisite_zip
from .nif_reader import NifShape, NifShader, SLSF2_DOUBLE_SIDED
from .pipeline import (
    BuildReport,
    _activate_emissive_and_translucent_materials,
    _collect_extra_bone_hierarchy,
    _compile_all_materials,
    _export_native_track,
    _export_tracks,
    _load_body_shapes,
    _load_outfit_shapes,
    _postprocess_patch_geometry,
    _render_hd2_post_retarget_preview,
)
from .preview import render_source_preview_sheet
from .skeleton import RetargetedPart, SkyrimSkeleton, build_source_rig_and_retarget
from .source_writer import compile_source_model, write_vpk

_MODEL_STEM = "models/survivors/survivor_namvet"
_INTERNAL_MDL = "survivors/survivor_namvet.mdl"


# ---------------------------------------------------------------------------
# Mesh helpers
# ---------------------------------------------------------------------------

def expand_mesh_by_uv(mesh: dict[str, np.ndarray], flip_v: bool = True) -> dict[str, np.ndarray]:
    """Split a worker mesh by unique (vertex, u, v) corners so per-corner UVs survive.

    Blender imports Unity/FBX UVs bottom-left origin; Source/VTF expect DirectX top-left origin,
    so ``flip_v`` (default on) writes ``v' = 1 - v`` for VRC meshes.
    """
    pts = np.asarray(mesh["pts"], dtype=np.float64)
    normals = np.asarray(mesh["normals"], dtype=np.float64)
    tris = np.asarray(mesh["tris"], dtype=np.int64)
    tri_uv = np.asarray(mesh["tri_uv"], dtype=np.float64)
    weights = np.asarray(mesh["weights"], dtype=np.float64)
    weight_bones = np.asarray(mesh["weight_bones"], dtype=object)

    n_tri = len(tris)
    corner_map: dict[tuple[int, float, float], int] = {}
    new_tris = np.zeros((n_tri, 3), dtype=np.int32)
    uvs_list: list[tuple[float, float]] = []
    src_list: list[int] = []
    for ti in range(n_tri):
        for c in range(3):
            vi = int(tris[ti, c])
            u = float(tri_uv[ti, c, 0])
            v = float(tri_uv[ti, c, 1])
            if flip_v:
                v = 1.0 - v
            key = (vi, round(u, 6), round(v, 6))
            idx = corner_map.get(key)
            if idx is None:
                idx = len(uvs_list)
                corner_map[key] = idx
                uvs_list.append((u, v))
                src_list.append(vi)
            new_tris[ti, c] = idx
    src = np.asarray(src_list, dtype=np.int64)
    return {
        "pts": pts[src],
        "normals": normals[src],
        "uvs": np.asarray(uvs_list, dtype=np.float64),
        "tris": new_tris,
        "weights": weights[src],
        "weight_bones": weight_bones[src],
        "src_index": src,
    }


def _select_vrc_meshes(manifest: dict[str, Any], cfg: ProjectConfig) -> dict[str, list[str]]:
    """Resolve which imported VRC meshes play body / head / hair roles."""
    names = [str(m["name"]) for m in manifest.get("meshes", [])]
    lower = {n.lower(): n for n in names}
    mm = cfg.body.vrc_mesh_map or {}

    def _pick(key: str, default: list[str]) -> list[str]:
        raw = mm.get(key)
        if raw is None or raw == "":
            raw = default
        if isinstance(raw, str):
            raw = [raw]
        out: list[str] = []
        for item in raw:
            hit = lower.get(str(item).lower())
            if hit is None:
                raise KeyError(f"VRC mesh_map['{key}'] references unknown mesh {item!r}; available: {names}")
            out.append(hit)
        return out

    body = _pick("body", ["Milltina_body"] if "milltina_body" in lower else [])
    head = _pick("head", ["Body"] if "body" in lower else [])
    hair = _pick("hair", [])
    if not body and not head:
        raise RuntimeError(
            "No VRC body/head mesh selected. Set body.vrc_mesh_map = {'body': [...], 'head': [...]} "
            f"or use the default names; available meshes: {names}"
        )
    return {"body": body, "head": head, "hair": hair}


def _convert_png_to_dds(
    texconv: Path,
    png: Path,
    out_dir: Path,
    out_stem: str | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target_stem = out_stem or png.stem
    dds = out_dir / f"{target_stem}.dds"
    if dds.is_file() and dds.stat().st_mtime >= png.stat().st_mtime:
        return dds
    stage_dir = (out_dir / "_tmp_dds" / target_stem) if out_stem else out_dir
    stage_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(texconv), "-nologo", "-y", "-f", "BC7_UNORM", "-o", str(stage_dir), str(png)]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    built = stage_dir / f"{png.stem}.dds"
    if proc.returncode != 0 or not built.is_file():
        raise RuntimeError(f"texconv PNG->DDS failed for {png.name}: {(proc.stderr or proc.stdout)[-800:]}")
    if built != dds:
        shutil.move(str(built), str(dds))
    return dds


class _VrcVfs:
    """Minimal VFS adapter that serves converted ``vrc/<name>.dds`` textures and delegates the rest."""

    def __init__(self, base: Mo2Vfs, tex_dir: Path) -> None:
        self._base = base
        self._tex_dir = tex_dir

    def resolve(self, rel: str) -> Path | None:
        r = (rel or "").replace("\\", "/")
        if r.lower().startswith("vrc/"):
            cand = self._tex_dir / r[4:]
            return cand if cand.is_file() else None
        return self._base.resolve(rel)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def _make_vrc_shape(
    name: str,
    expanded: dict[str, np.ndarray],
    diffuse_rel: str,
    shader_type: int,
    alpha_flags: int | None,
    *,
    normal_rel: str | None = None,
    glow_rel: str | None = None,
    emissive_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
    emissive_mult: float = 0.0,
    double_sided: bool = False,
    alpha_threshold: int = 128,
    liltoon_props: dict[str, Any] | None = None,
) -> NifShape:
    n = len(expanded["pts"])
    textures = [diffuse_rel, normal_rel or "", glow_rel or ""] if (normal_rel or glow_rel) else [diffuse_rel]
    return NifShape(
        name=name,
        source_nif="vrc_fbx",
        vertices=expanded["pts"].astype(np.float64),
        normals=expanded["normals"].astype(np.float64),
        uvs=expanded["uvs"].astype(np.float64),
        triangles=expanded["tris"].astype(np.int32),
        colors=None,
        bone_names=[],
        bone_indices=np.zeros((n, 4), dtype=np.int32),
        bone_weights=np.zeros((n, 4), dtype=np.float32),
        shader=NifShader(
            block_type="BSLightingShaderProperty",
            shader_type=shader_type,
            flags2=SLSF2_DOUBLE_SIDED if double_sided else 0,
            textures=textures,
            emissive_color=emissive_color,
            emissive_mult=emissive_mult,
            alpha_flags=alpha_flags,
            alpha_threshold=alpha_threshold,
            liltoon_props=liltoon_props,
        ),
        body_partitions=[],
    )


def _default_vrc_liltoon_profile(role: str, alpha_flags: int | None) -> dict[str, Any]:
    """Synthesize a balanced lilToon anime shading profile for VRC assets lacking a `.mat` file."""
    has_cutout = alpha_flags == 0x0200
    is_blend = alpha_flags is not None and bool(alpha_flags & 0x0001) and not has_cutout
    surf = "CUTOUT" if has_cutout else ("BLEND" if is_blend else "OPAQUE")
    is_skin_or_face = role in ("body", "head")
    return {
        "surface_mode": surf,
        "cutoff": 0.5,
        "double_sided": bool(has_cutout or is_blend),
        "use_shadow": True,
        "shadow_strength": 0.30 if is_skin_or_face else 0.38,
        "shadow_border": 0.52 if is_skin_or_face else 0.50,
        "shadow_blur": 0.22 if is_skin_or_face else 0.14,
        "shadow_color": (0.86, 0.78, 0.80) if is_skin_or_face else (0.78, 0.76, 0.84),
        "shadow2_strength": 0.0,
        "as_unlit": 0.08 if is_skin_or_face else 0.04,
        "use_rim": not is_skin_or_face,
        "rim_strength": 0.20 if not is_skin_or_face else 0.0,
        "rim_border": 0.84,
        "rim_blur": 0.28,
        "use_reflection": role == "hair",
        "smoothness": 0.55 if role == "hair" else 0.25,
        "metallic": 0.0,
        "use_emission": False,
    }


def _mini_triangle_mesh() -> dict[str, np.ndarray]:
    return {
        "pts": np.zeros((3, 3), dtype=np.float64),
        "normals": np.tile(np.array([[0.0, 0.0, 1.0]]), (3, 1)),
        "uvs": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
        "tris": np.array([[0, 1, 2]], dtype=np.int32),
    }


def _build_vrc_synth_shape(
    shape_name: str,
    info: dict[str, Any],
    *,
    texconv: Path,
    vrc_tex_dir: Path,
    shader_type: int = 0,
    default_alpha_flags: int | None = None,
    enable_liltoon: bool = True,
    role: str = "",
    tex_slug: str = "",
    expanded_mesh: dict[str, np.ndarray] | None = None,
) -> tuple[NifShape, dict[str, Any]]:
    """Convert resolved VRC texture(s) -> DDS and build a synthetic ``NifShape`` carrying lilToon metadata."""
    png = info.get("png")
    if not png or not Path(png).is_file():
        raise FileNotFoundError(f"VRC material {shape_name!r} has no PNG texture (got {png!r})")
    png_path = Path(png)
    slug = sanitize_mat_name(tex_slug or shape_name)
    diff_dds = _convert_png_to_dds(texconv, png_path, vrc_tex_dir, out_stem=f"{slug}_d")

    normal_rel: str | None = None
    nrm_png = info.get("normal_png")
    if nrm_png and Path(nrm_png).is_file():
        nrm_dds = _convert_png_to_dds(texconv, Path(nrm_png), vrc_tex_dir, out_stem=f"{slug}_n")
        normal_rel = f"vrc/{nrm_dds.name}"

    glow_rel: str | None = None
    emissive_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    emissive_mult: float = 0.0
    ems_png = info.get("emission_png")
    if ems_png and Path(ems_png).is_file():
        ems_dds = _convert_png_to_dds(texconv, Path(ems_png), vrc_tex_dir, out_stem=f"{slug}_e")
        glow_rel = f"vrc/{ems_dds.name}"
        ec = info.get("emission_color") or (1.0, 1.0, 1.0)
        emissive_color = (float(ec[0]), float(ec[1]), float(ec[2]))
        emissive_mult = max(0.3, float(info.get("emission_intensity") or 1.0))
    elif isinstance(info.get("liltoon"), dict) and bool(info["liltoon"].get("use_emission")):
        ec = info["liltoon"].get("emission_color") or (1.0, 1.0, 1.0, 1.0)
        eb = float(info["liltoon"].get("emission_blend", 1.0))
        em_val = max(float(ec[0]), float(ec[1]), float(ec[2])) * eb
        if em_val > 0.05:
            emissive_color = (float(ec[0]), float(ec[1]), float(ec[2]))
            emissive_mult = float(em_val)

    surf_mode = str(info.get("surface_mode") or "").upper()
    cutoff = max(0.0, min(1.0, float(info.get("cutoff", 0.5))))
    alpha_threshold = int(round(cutoff * 255))
    if surf_mode == "BLEND":
        alpha_flags: int | None = 0x0001
    elif surf_mode == "CUTOUT":
        alpha_flags = 0x0200
    elif surf_mode == "OPAQUE":
        alpha_flags = None
    elif default_alpha_flags is not None:
        alpha_flags = default_alpha_flags
    else:
        alpha_flags = 0x0200 if _png_has_alpha(png_path) else None

    double_sided = bool(info.get("double_sided", False) or surf_mode in ("BLEND", "CUTOUT"))
    liltoon_props: dict[str, Any] | None = None
    if enable_liltoon:
        if isinstance(info.get("liltoon"), dict):
            liltoon_props = dict(info["liltoon"])
        else:
            liltoon_props = _default_vrc_liltoon_profile(role or "outfit", alpha_flags)

    shape = _make_vrc_shape(
        shape_name,
        expanded_mesh if expanded_mesh is not None else _mini_triangle_mesh(),
        f"vrc/{diff_dds.name}",
        shader_type,
        alpha_flags,
        normal_rel=normal_rel,
        glow_rel=glow_rel,
        emissive_color=emissive_color,
        emissive_mult=emissive_mult,
        double_sided=double_sided,
        alpha_threshold=alpha_threshold,
        liltoon_props=liltoon_props,
    )
    meta = {
        "dds_path": str(diff_dds),
        "surface_mode": surf_mode or (
            "BLEND" if (alpha_flags is not None and (alpha_flags & 0x0001) and alpha_flags != 0x0200)
            else ("CUTOUT" if alpha_flags == 0x0200 else "OPAQUE")
        ),
        "double_sided": double_sided,
        "has_normal": normal_rel is not None,
        "has_emission": glow_rel is not None or emissive_mult > 0.05,
    }
    return shape, meta


def _resolve_vrc_mesh_slot_materials(
    res: dict[str, Any],
    mesh_name: str,
    role: str,
    slot_entries: list[tuple[int, str]],
    work_dir: str | Path,
    warnings: list[str],
) -> list[tuple[int, str, dict[str, Any]]]:
    """Resolve every material slot on a VRC base mesh, falling back unmatched secondary slots to mesh name/primary slot."""
    slot_infos: list[tuple[int, str, dict[str, Any] | None]] = []
    mesh_primary_info: dict[str, Any] | None = None
    for mi, mat_name in slot_entries:
        info = vw.resolve_vrc_base_material(res, mat_name, role, work_dir)
        if (info is None or (not info.get("skip") and not info.get("png"))) and mesh_name and mesh_name.lower() != mat_name.lower():
            mesh_info = vw.resolve_vrc_base_material(res, mesh_name, role, work_dir)
            if mesh_info is not None and not mesh_info.get("skip") and mesh_info.get("png"):
                info = dict(mesh_info, mat=mat_name)
                warnings.append(
                    f"VRC material {role}/{mat_name} on mesh {mesh_name}: no dedicated PNG matched; using mesh name fallback {Path(mesh_info['png']).name}."
                )
        if info is not None and not info.get("skip") and info.get("png") and mesh_primary_info is None:
            mesh_primary_info = info
        slot_infos.append((mi, mat_name, info))

    resolved: list[tuple[int, str, dict[str, Any]]] = []
    for mi, mat_name, info in slot_infos:
        if info is not None and info.get("skip"):
            continue
        if info is None or not info.get("png"):
            if mesh_primary_info is not None:
                info = dict(mesh_primary_info, mat=mat_name)
                warnings.append(
                    f"VRC material {role}/{mat_name} on mesh {mesh_name}: no dedicated PNG matched; reusing {Path(mesh_primary_info['png']).name}."
                )
            else:
                tex_map = res.get("textures") or {}
                sample = ", ".join(sorted(tex_map.keys())[:10]) or "<none>"
                raise FileNotFoundError(
                    f"No PNG texture matched VRC material {mat_name!r} (role={role}, mesh={mesh_name}); set body.vrc_texture_dir "
                    f"[source={res.get('source')!r}, texture_dir={res.get('texture_dir')!r}, "
                    f"textures={len(tex_map)} ({sample})]"
                )
        resolved.append((mi, mat_name, info))
    return resolved


def _weights_to_palette(
    weight_bones: np.ndarray,
    weights: np.ndarray,
    bone_name_to_idx: dict[str, int],
    warps: dict[str, vs.BoneWarp] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Map VRC top-4 weights to ValveBiped bone indices (top-3, normalized)."""
    n = len(weight_bones)
    out_idx = np.zeros((n, 3), dtype=np.uint8)
    out_w = np.zeros((n, 3), dtype=np.float32)
    mapped = 0
    for vi in range(n):
        acc: dict[int, float] = {}
        for k in range(weight_bones.shape[1]):
            w = float(weights[vi, k])
            if w <= 0.0:
                continue
            bn = str(weight_bones[vi, k])
            if not bn:
                continue
            canon = warps[bn].hd2_bone if (warps is not None and bn in warps) else None
            if canon is None:
                canon = vs.VRC_WEIGHT_BONE_MAP.get(bn)
            if canon is None:
                canon = vs.VRC_WEIGHT_BONE_MAP.get(vs.canonical_vrc_bone_name(bn))
            if canon is None:
                continue
            valve = vs.HD2_TO_VALVEBIPED.get(canon)
            if valve is None:
                continue
            bi = bone_name_to_idx.get(valve)
            if bi is None:
                continue
            acc[bi] = acc.get(bi, 0.0) + w
        if not acc:
            continue
        top = sorted(acc.items(), key=lambda kv: -kv[1])[:3]
        total = sum(w for _, w in top)
        if total <= 0.0:
            continue
        mapped += 1
        for j, (bi, w) in enumerate(top):
            out_idx[vi, j] = bi
            out_w[vi, j] = w / total
    return out_idx, out_w, (mapped / n if n else 0.0)


def _compute_vrc_warp_ctx(
    vrc_bones: dict[str, Any],
    bones: list[Any],
) -> tuple[float, np.ndarray, np.ndarray, dict[str, vs.BoneWarp]]:
    """Fit the VRC -> Source similarity transform and build per-bone warps."""
    target_pos = vs.valvebiped_target_positions(bones)
    missing = [k for k in ("hips", "head", "l_foot", "r_foot", "l_hand", "r_hand") if k not in target_pos]
    if missing:
        raise RuntimeError(f"Route A ValveBiped skeleton is missing expected bones: {missing}")
    scale, rot, trans = vs.fit_similarity_transform(vrc_bones, target_pos)
    warps = vs.build_vrc_to_hd2_transforms(vrc_bones, target_pos, scale, rot, trans)
    return float(scale), rot, trans, warps


def _build_vrc_parts(
    cfg: ProjectConfig,
    data: dict[str, Any],
    selection: dict[str, list[str]],
    role_materials: dict[str, str],
    role_dsds: dict[str, str],
    bones: list[Any],
    warnings: list[str],
    warp_ctx: tuple[float, np.ndarray, np.ndarray, dict[str, vs.BoneWarp]] | None = None,
    slot_materials: dict[tuple[str, int], tuple[str, dict[str, Any]]] | None = None,
    role_meta: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[RetargetedPart], dict[str, Any]]:
    """Warp VRC body/head/hair into route A Source space and build ``RetargetedPart``s."""
    vrc_bones = data["bones"]
    if warp_ctx is None:
        scale, rot, trans, warps = _compute_vrc_warp_ctx(vrc_bones, bones)
    else:
        scale, rot, trans, warps = warp_ctx
    bone_name_to_idx = {str(getattr(b, "name")): i for i, b in enumerate(bones)}

    parts: list[RetargetedPart] = []
    stats: dict[str, Any] = {"scale": float(scale), "parts": {}}
    reported_unmapped: set[str] = set()
    for role in ("body", "head", "hair"):
        role_meshes = selection.get(role, [])
        for mesh_name in role_meshes:
            mesh = data["meshes"][mesh_name]
            mats = [str(m) for m in np.asarray(mesh.get("mats", [])).tolist()]
            tri_mat = np.asarray(mesh.get("tri_mat", []), dtype=np.int64)
            tris_all = np.asarray(mesh["tris"], dtype=np.int64)
            tri_uv_all = np.asarray(mesh["tri_uv"], dtype=np.float64)

            active_slots: list[tuple[int, str]] = []
            if slot_materials and len(mats) > 1 and tri_mat.size:
                for mi, mname in enumerate(mats):
                    if (mesh_name, mi) in slot_materials and np.any(tri_mat == mi):
                        active_slots.append((mi, mname or f"slot{mi}"))
            elif slot_materials and mats:
                for mi, mname in enumerate(mats):
                    if (mesh_name, mi) in slot_materials and (not tri_mat.size or np.any(tri_mat == mi)):
                        active_slots.append((mi, mname or f"slot{mi}"))

            multi_slot = len(active_slots) > 1
            if not active_slots:
                active_slots = [(-1, "")]

            for mi, mat_name in active_slots:
                if mi >= 0 and tri_mat.size and len(mats) > 1:
                    sel = tri_mat == mi
                    if not np.any(sel):
                        continue
                    sub_mesh = {
                        "pts": mesh["pts"],
                        "normals": mesh["normals"],
                        "tris": tris_all[sel],
                        "tri_uv": tri_uv_all[sel],
                        "weights": mesh["weights"],
                        "weight_bones": mesh["weight_bones"],
                    }
                else:
                    sub_mesh = mesh

                expanded = expand_mesh_by_uv(sub_mesh)
                warped_pts, coverage, unmapped = vs.warp_vertices(
                    expanded["pts"], expanded["weight_bones"], expanded["weights"], warps, scale, rot, trans
                )
                warped_nrm = vs.warp_normals(expanded["normals"], expanded["weight_bones"], expanded["weights"], warps, rot)
                b_idx, b_w, w_cov = _weights_to_palette(
                    expanded["weight_bones"], expanded["weights"], bone_name_to_idx, warps=warps
                )
                new_unmapped = sorted(set(unmapped) - reported_unmapped)
                if new_unmapped:
                    reported_unmapped.update(new_unmapped)
                    warnings.append(f"VRC mesh {mesh_name} has unmapped bones (global fallback): {new_unmapped[:8]}")
                if w_cov < 0.999:
                    warnings.append(f"VRC mesh {mesh_name}: {100.0 * (1.0 - w_cov):.1f}% vertices have no mapped skin weight")

                if slot_materials and (mesh_name, mi) in slot_materials:
                    mat_key, m_info = slot_materials[(mesh_name, mi)]
                else:
                    mat_key = role_materials[role]
                    m_info = (role_meta or {}).get(role, {})

                tris_out = expanded["tris"].astype(np.int32)
                if m_info.get("surface_mode") == "BLEND" or m_info.get("double_sided"):
                    tris_out, _order_st = vw.reorder_translucent_triangles(warped_pts, tris_out)
                    tris_out = np.asarray(tris_out, dtype=np.int32)

                if multi_slot:
                    base_tag = f"VRC_{role.capitalize()}" if len(role_meshes) == 1 else f"VRC_{role.capitalize()}_{mesh_name}"
                    part_name = f"{base_tag}_{sanitize_mat_name(mat_name)}"[:60]
                else:
                    part_name = (
                        f"VRC_{role.capitalize()}"
                        if len(role_meshes) == 1
                        else f"VRC_{role.capitalize()}_{mesh_name}"[:60]
                    )

                part = RetargetedPart(
                    name=part_name[:60],
                    material_key=mat_key,
                    vertices=warped_pts.astype(np.float64),
                    normals=warped_nrm.astype(np.float64),
                    uvs=expanded["uvs"].astype(np.float64),
                    triangles=tris_out,
                    bone_indices=b_idx,
                    bone_weights=b_w,
                    toggleable=False,
                )
                parts.append(part)
                stats["parts"][part_name[:60]] = {
                    "vrc_mesh": mesh_name,
                    "role": role,
                    "material_slot": mat_name or role,
                    "vertices": int(len(part.vertices)),
                    "triangles": int(len(part.triangles)),
                    "weight_coverage": round(float(w_cov), 4),
                    "vertex_coverage": round(float(coverage), 4),
                    "material": mat_key,
                    "texture": str(m_info.get("dds_path") or role_dsds.get(role, "")),
                }
    return parts, stats


def _png_has_alpha(path: Path) -> bool:
    try:
        from PIL import Image

        with Image.open(path) as im:
            if im.mode not in ("RGBA", "LA", "PA") and "transparency" not in im.info:
                return False
            a = np.asarray(im.convert("RGBA").getchannel("A"))
            return bool(a.size and int(a.min()) < 250)
    except Exception:
        return False


def _build_vrc_outfit_parts(
    cfg: ProjectConfig,
    work_dir: Path,
    vrc_tex_dir: Path,
    vrc_compiler: MaterialCompiler,
    compiled_materials: list[CompiledMaterial],
    bones: list[Any],
    warp_ctx: tuple[float, np.ndarray, np.ndarray, dict[str, vs.BoneWarp]],
    warnings: list[str],
    logs: list[str],
) -> tuple[list[RetargetedPart], dict[str, Any]]:
    """Import a VRChat outfit package, compile its materials and warp its meshes onto the Source rig."""
    src = (cfg.body.vrc_outfit_fbx or "").strip()
    scale, rot, trans, warps = warp_ctx
    bone_name_to_idx = {str(getattr(b, "name")): i for i, b in enumerate(bones)}
    out_res = vw.resolve_vrc_outfit_source(
        src, work_dir=work_dir, avatar=cfg.body.vrc_outfit_avatar or "",
    )
    out_import_dir = work_dir / "vrc_outfit"
    out_manifest = vw.run_vrc_import(
        out_res["fbx_path"], out_import_dir, blender_exe=cfg.paths.blender_exe, meshes=None, shape_keys={},
    )
    out_data = vw.load_vrc_import(out_import_dir)
    out_warps = vs.extend_vrc_warps(warps, out_data.get("bones") or {})
    all_names = [str(m["name"]) for m in out_manifest.get("meshes", [])]
    keep = {str(n).lower() for n in (cfg.body.vrc_outfit_meshes or [])}
    drop = {str(n).lower() for n in (cfg.body.vrc_outfit_exclude_meshes or [])}
    mesh_names = [
        n for n in all_names
        if (not keep or n.lower() in keep) and n.lower() not in drop
    ]
    if not mesh_names:
        raise RuntimeError(
            f"No VRC outfit meshes selected from {out_res['fbx_path']}; available: {all_names}"
        )

    mesh_slots: list[tuple[str, list[str]]] = [
        (n, [str(m) for m in np.asarray(out_data["meshes"][n].get("mats", [])).tolist()])
        for n in mesh_names
    ]
    renderer_mats = vw.resolve_vrc_outfit_renderer_materials(
        out_res, mesh_slots, color=cfg.body.vrc_outfit_color or "White", work_dir=work_dir,
    )
    overrides = cfg.body.vrc_outfit_materials or {}
    for mesh_name, slots in mesh_slots:
        for mi, slot in enumerate(slots):
            key = (mesh_name, mi, slot)
            for cand_key in (f"{mesh_name}:{slot}", slot):
                if cand_key in overrides:
                    val = overrides[cand_key]
                    if isinstance(val, dict):
                        renderer_mats[key] = dict(val)
                    elif str(val).lower() in ("", "skip", "none", "transparent"):
                        renderer_mats[key] = {"skip": True}
                    else:
                        renderer_mats[key] = {"png": str(val), "override": True}
                    break

    enable_liltoon = bool(getattr(cfg.body, "vrc_liltoon_shaders", True))
    seen_mat_names = {cm.name for cm in compiled_materials}
    slot_compiled: dict[tuple[str, int], tuple[str, dict[str, Any]]] = {}
    dedup_compiled: dict[tuple[Any, ...], tuple[str, dict[str, Any]]] = {}

    for mesh_name, slots in mesh_slots:
        for mi, slot in enumerate(slots):
            info = renderer_mats.get((mesh_name, mi, slot)) or {}
            if info.get("skip"):
                logs.append(f"VRC outfit material {mesh_name}/{slot}: skipped ({info.get('reason') or 'transparent'})")
                continue
            png = info.get("png")
            if not png or not Path(png).is_file():
                raise FileNotFoundError(f"VRC outfit material {mesh_name}/{slot!r} has no PNG texture (got {png!r})")
            mat_tag = str(info.get("mat") or slot or f"{mesh_name}_s{mi}")
            sig = (
                mat_tag.lower(),
                str(Path(png).resolve()).lower(),
                str(info.get("normal_png") or "").lower(),
                str(info.get("emission_png") or "").lower(),
                str(info.get("surface_mode") or "").upper(),
                round(float(info.get("cutoff", 0.5)), 4),
                bool(info.get("double_sided", False)),
                enable_liltoon,
            )
            if sig in dedup_compiled:
                slot_compiled[(mesh_name, mi)] = dedup_compiled[sig]
                continue
            idx_suffix = len(dedup_compiled)
            synth, meta = _build_vrc_synth_shape(
                sanitize_mat_name(f"outfit_{slot}"),
                info,
                texconv=Path(cfg.paths.texconv),
                vrc_tex_dir=vrc_tex_dir,
                shader_type=0,
                default_alpha_flags=None,
                enable_liltoon=enable_liltoon,
                role="outfit",
                tex_slug=f"outfit_{slot}_{idx_suffix}",
            )
            cm = vrc_compiler.compile_shape_material(synth, "vrc_outfit")
            if cm.name in seen_mat_names:
                cm = vrc_compiler.compile_shape_material(synth, f"vrc_outfit_{idx_suffix}")
            seen_mat_names.add(cm.name)
            compiled_materials.append(cm)
            entry_val = (cm.name, meta)
            dedup_compiled[sig] = entry_val
            slot_compiled[(mesh_name, mi)] = entry_val
            logs.append(
                f"VRC outfit material {mesh_name}/{slot}: {Path(png).name} -> {Path(meta['dds_path']).name} -> {cm.name}"
                f" ({meta['surface_mode']}"
                f"{', +N' if meta['has_normal'] else ''}"
                f"{', +E' if meta['has_emission'] else ''})"
            )

    parts: list[RetargetedPart] = []
    stats: dict[str, Any] = {"source": out_res["source"], "fbx": out_res["fbx_path"], "meshes": mesh_names, "parts": {}}
    reported_unmapped: set[str] = set()
    for mesh_name in mesh_names:
        mesh = out_data["meshes"][mesh_name]
        mats = [str(m) for m in np.asarray(mesh.get("mats", [])).tolist()]
        tri_mat = np.asarray(mesh.get("tri_mat", []), dtype=np.int64)
        tris_all = np.asarray(mesh["tris"], dtype=np.int64)
        tri_uv_all = np.asarray(mesh["tri_uv"], dtype=np.float64)
        for mi, mat_name in enumerate(mats):
            if (mesh_name, mi) not in slot_compiled:
                continue
            mat_key, mat_meta = slot_compiled[(mesh_name, mi)]
            sel = tri_mat == mi if tri_mat.size else np.ones(len(tris_all), dtype=bool)
            if not np.any(sel):
                continue
            sub = {
                "pts": mesh["pts"],
                "normals": mesh["normals"],
                "tris": tris_all[sel],
                "tri_uv": tri_uv_all[sel],
                "weights": mesh["weights"],
                "weight_bones": mesh["weight_bones"],
            }
            expanded = expand_mesh_by_uv(sub)
            warped_pts, coverage, unmapped = vs.warp_vertices(
                expanded["pts"], expanded["weight_bones"], expanded["weights"], out_warps, scale, rot, trans
            )
            warped_nrm = vs.warp_normals(
                expanded["normals"], expanded["weight_bones"], expanded["weights"], out_warps, rot
            )
            b_idx, b_w, w_cov = _weights_to_palette(
                expanded["weight_bones"], expanded["weights"], bone_name_to_idx, warps=out_warps
            )
            new_unmapped = sorted(set(unmapped) - reported_unmapped)
            if new_unmapped:
                reported_unmapped.update(new_unmapped)
                warnings.append(f"VRC outfit mesh {mesh_name} has unmapped bones (global fallback): {new_unmapped[:8]}")
            if w_cov < 0.999:
                warnings.append(f"VRC outfit mesh {mesh_name}/{mat_name}: {100.0 * (1.0 - w_cov):.1f}% vertices have no mapped skin weight")
            tris_out = expanded["tris"].astype(np.int32)
            if mat_meta.get("surface_mode") == "BLEND" or mat_meta.get("double_sided"):
                tris_out, _order_st = vw.reorder_translucent_triangles(warped_pts, tris_out)
                tris_out = np.asarray(tris_out, dtype=np.int32)
            part_name = f"VRC_Outfit_{mesh_name}_{mat_name}"[:60]
            part = RetargetedPart(
                name=part_name,
                material_key=mat_key,
                vertices=warped_pts.astype(np.float64),
                normals=warped_nrm.astype(np.float64),
                uvs=expanded["uvs"].astype(np.float64),
                triangles=tris_out,
                bone_indices=b_idx,
                bone_weights=b_w,
                toggleable=False,
            )
            parts.append(part)
            stats["parts"][part_name] = {
                "mesh": mesh_name,
                "material_slot": mat_name,
                "material": mat_key,
                "vertices": int(len(part.vertices)),
                "triangles": int(len(part.triangles)),
                "weight_coverage": round(float(w_cov), 4),
            }
    return parts, stats




# ---------------------------------------------------------------------------
# M2: shrink-wrap the VRC body onto the route A reference body surface
# ---------------------------------------------------------------------------

def _vertex_normals_from_tris(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64)
    fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, t[:, k], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(ln, 1e-12)


def sample_surface_with_normals(
    verts: np.ndarray,
    tris: np.ndarray,
    n_per_tri: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Dense surface samples (verts + barycentric samples) with interpolated outward normals."""
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64)
    vn = _vertex_normals_from_tris(v, t)
    if len(t) == 0:
        return v.copy(), vn.copy()
    rng = np.random.default_rng(seed)
    a = rng.random((len(t), n_per_tri, 2))
    flip = a.sum(axis=-1) > 1.0
    a[flip] = 1.0 - a[flip]
    b0 = 1.0 - a[..., 0] - a[..., 1]
    b1 = a[..., 0]
    b2 = a[..., 1]
    tri = v[t]
    p = tri[:, None, 0] * b0[..., None] + tri[:, None, 1] * b1[..., None] + tri[:, None, 2] * b2[..., None]
    n = (
        vn[t[:, 0]][:, None, :] * b0[..., None]
        + vn[t[:, 1]][:, None, :] * b1[..., None]
        + vn[t[:, 2]][:, None, :] * b2[..., None]
    )
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    return np.vstack([v, p.reshape(-1, 3)]), np.vstack([vn, n.reshape(-1, 3)])


def _mesh_neighbor_arrays(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build (dst, src) index arrays for one-ring Laplacian smoothing."""
    t = np.asarray(tris, dtype=np.int64)
    dst = np.concatenate([t[:, 0], t[:, 0], t[:, 1], t[:, 1], t[:, 2], t[:, 2]])
    src = np.concatenate([t[:, 1], t[:, 2], t[:, 0], t[:, 2], t[:, 0], t[:, 1]])
    return dst, src


def _laplacian_smooth_field(
    field: np.ndarray, dst: np.ndarray, src: np.ndarray, n_verts: int, iters: int, lam: float = 0.5
) -> np.ndarray:
    if iters <= 0 or len(dst) == 0:
        return field
    out = np.asarray(field, dtype=np.float64).copy()
    cnt = np.bincount(dst, minlength=n_verts).astype(np.float64)
    cnt[cnt == 0] = 1.0
    for _ in range(iters):
        acc = np.zeros_like(out)
        np.add.at(acc, dst, out[src])
        mean = acc / cnt[:, None]
        out = (1.0 - lam) * out + lam * mean
    return out


def fit_body_to_reference(
    pts: np.ndarray,
    tris: np.ndarray,
    ref_pts: np.ndarray,
    ref_tris: np.ndarray,
    protect: np.ndarray,
    clearance_mm: float = 2.5,
    smooth_iters: int = 12,
    max_move_mm: float = 160.0,
) -> np.ndarray:
    """Shrink-wrap ``pts`` onto the reference surface with inward clearance (all in Source inches).

    Three projection passes (coarse smooth -> medium -> fine) keep the VRC body shape while
    pulling every vertex just inside the reference body that the outfit was morphed for.
    ``protect`` in [0, 1] scales displacement per vertex (0 = frozen, e.g. neck seam).
    """
    from scipy.spatial import cKDTree  # type: ignore

    v = np.asarray(pts, dtype=np.float64).copy()
    if len(v) == 0 or len(ref_tris) == 0:
        return v
    surf_p, surf_n = sample_surface_with_normals(ref_pts, ref_tris, n_per_tri=5)
    tree = cKDTree(surf_p)
    dst, src = _mesh_neighbor_arrays(tris)
    n = len(v)
    prot = np.clip(np.asarray(protect, dtype=np.float64), 0.0, 1.0)
    mm_to_in = 1.0 / 25.4
    passes = [
        (clearance_mm + 1.5, smooth_iters, 0.5, 1.0),
        (clearance_mm + 0.8, max(2, smooth_iters // 2), 0.5, 1.0),
        (clearance_mm + 0.3, max(1, smooth_iters // 4), 0.5, 1.0),
        (clearance_mm, 0, 0.5, 1.0),
        (clearance_mm, 0, 0.5, 1.0),
        (clearance_mm, 0, 0.5, 1.0),
    ]
    max_move = max_move_mm * mm_to_in
    for margin_mm, s_iters, lam, alpha in passes:
        _d, idx = tree.query(v)
        q = surf_p[idx]
        nrm = surf_n[idx]
        target = q - nrm * (margin_mm * mm_to_in)
        delta = (target - v) * prot[:, None]
        delta = _laplacian_smooth_field(delta, dst, src, n, s_iters, lam)
        delta *= prot[:, None]
        mag = np.linalg.norm(delta, axis=1)
        scale = np.minimum(1.0, max_move / np.maximum(mag, 1e-9))
        v = v + alpha * delta * scale[:, None]
    return v


def fit_body_inside_outfit(
    pts: np.ndarray,
    tris: np.ndarray,
    outfit_parts: list[RetargetedPart],
    protect: np.ndarray,
    clearance_mm: float = 2.5,
    near_mm: float = 25.0,
    iters: int = 25,
    smooth_iters: int = 1,
) -> np.ndarray:
    """Push body vertices that poke outside any outfit shell back inside (Source inches).

    Outfit shells morphed for the reference body can still sit a few mm inside that reference
    surface (body-only BodySlide sliders); this pass iteratively pulls the body inward along the
    nearest outfit normal with a tapered, Laplacian-smoothed displacement field.
    """
    from scipy.spatial import cKDTree  # type: ignore

    v = np.asarray(pts, dtype=np.float64).copy()
    if len(v) == 0 or not outfit_parts:
        return v
    ps, ns = [], []
    for part in outfit_parts:
        if len(part.triangles) == 0:
            continue
        p, n = sample_surface_with_normals(part.vertices, part.triangles, n_per_tri=4)
        ps.append(p)
        ns.append(n)
    if not ps:
        return v
    sp = np.vstack(ps)
    sn = np.vstack(ns)
    tree = cKDTree(sp)
    dst, src = _mesh_neighbor_arrays(tris)
    n_v = len(v)
    mm = 1.0 / 25.4
    prot = np.clip(np.asarray(protect, dtype=np.float64), 0.0, 1.0)
    taper_lo = min(6.0, near_mm * 0.5)
    for _ in range(max(1, iters)):
        dist, idx = tree.query(v)
        q = sp[idx]
        nrm = sn[idx]
        signed_mm = np.einsum("ij,ij->i", v - q, nrm) / mm
        dist_mm = dist / mm
        need = (dist_mm <= near_mm) & (signed_mm > -clearance_mm)
        w = np.clip((near_mm - dist_mm) / max(near_mm - taper_lo, 1e-6), 0.0, 1.0)
        push_mm = np.where(need, -(signed_mm + clearance_mm) * w, 0.0)
        disp = (push_mm * mm)[:, None] * nrm * prot[:, None]
        disp = _laplacian_smooth_field(disp, dst, src, n_v, smooth_iters, 0.5) * prot[:, None]
        v = v + disp
    return v


def measure_body_outside_outfit(
    body_pts: np.ndarray,
    outfit_parts: list[RetargetedPart],
    threshold_mm: float = 1.0,
    n_per_tri: int = 4,
    near_mm: float = 25.0,
) -> dict[str, float]:
    """Clipping metrics between the body and the outfit shells (Source inches).

    Only body vertices whose nearest outfit sample is within ``near_mm`` are judged: a vertex
    counts as *outside* when it lies on the outward side of that outfit surface by more than
    ``threshold_mm``.  Vertices far from any clothing (bare thighs, neck) are reported as
    ``uncovered`` instead of clipping.
    """
    from scipy.spatial import cKDTree  # type: ignore

    bp = np.asarray(body_pts, dtype=np.float64)
    if len(bp) == 0 or not outfit_parts:
        return {"near_frac": 0.0, "outside_frac": 0.0, "outside_of_near": 0.0, "uncovered_frac": 0.0}
    ps, ns = [], []
    for part in outfit_parts:
        if len(part.triangles) == 0:
            continue
        p, n = sample_surface_with_normals(part.vertices, part.triangles, n_per_tri=n_per_tri)
        ps.append(p)
        ns.append(n)
    if not ps:
        return {"near_frac": 0.0, "outside_frac": 0.0, "outside_of_near": 0.0, "uncovered_frac": 0.0}
    sp = np.vstack(ps)
    sn = np.vstack(ns)
    tree = cKDTree(sp)
    dist, idx = tree.query(bp)
    q = sp[idx]
    nrm = sn[idx]
    near = dist <= (near_mm / 25.4)
    outside = near & (np.einsum("ij,ij->i", bp - q, nrm) > (threshold_mm / 25.4))
    n_near = int(near.sum())
    return {
        "near_frac": float(near.mean()),
        "outside_frac": float(outside.mean()),
        "outside_of_near": float(outside.sum() / max(n_near, 1)),
        "uncovered_frac": float((~near).mean()),
    }


def strip_foot_triangles(
    part: RetargetedPart,
    bones: list[Any],
    foot_bone_names: tuple[str, ...] = (
        "ValveBiped.Bip01_L_Foot",
        "ValveBiped.Bip01_R_Foot",
        "ValveBiped.Bip01_L_Toe0",
        "ValveBiped.Bip01_R_Toe0",
    ),
) -> tuple[RetargetedPart, int, int]:
    """Remove bare-foot triangles (vertices mostly weighted to Foot/Toe bones) and compact vertices."""
    names = [str(getattr(b, "name")) for b in bones]
    foot_ids = {names.index(n) for n in foot_bone_names if n in names}
    if not foot_ids or len(part.triangles) == 0:
        return part, 0, 0
    n = len(part.vertices)
    foot_w = np.zeros(n, dtype=np.float64)
    for j in range(part.bone_indices.shape[1]):
        bi = part.bone_indices[:, j].astype(np.int64)
        w = part.bone_weights[:, j].astype(np.float64)
        is_foot = np.isin(bi, list(foot_ids))
        foot_w[is_foot] += w[is_foot]
    is_foot_v = foot_w > 0.5
    tri = part.triangles
    keep_tri = ~np.any(is_foot_v[tri], axis=1)
    removed_tris = int((~keep_tri).sum())
    if removed_tris == 0:
        return part, 0, 0
    tris = tri[keep_tri]
    used = np.zeros(n, dtype=bool)
    used[tris.ravel()] = True
    remap = np.full(n, -1, dtype=np.int64)
    remap[used] = np.arange(int(used.sum()), dtype=np.int64)
    new_part = RetargetedPart(
        name=part.name,
        material_key=part.material_key,
        vertices=part.vertices[used],
        normals=part.normals[used],
        uvs=part.uvs[used],
        triangles=remap[tris].astype(np.int32),
        bone_indices=part.bone_indices[used],
        bone_weights=part.bone_weights[used],
        toggleable=part.toggleable,
    )
    removed_verts = int(n - int(used.sum()))
    return new_part, removed_tris, removed_verts


def _reference_body_source_parts(
    cfg: ProjectConfig,
    vfs: Mo2Vfs,
    skel: SkyrimSkeleton,
    diff_cache: DiffCache,
    exc_shapes_low: list[str],
    warnings: list[str],
) -> list[RetargetedPart]:
    """Load route A's 3BA reference body (morphed with the outfit BodySlide preset) in Source T-pose."""
    body_bs = resolve_preset(cfg.body.bodyslide_preset, vfs)
    if body_bs is None:
        warnings.append(
            f"VRC body fit skipped: BodySlide preset {cfg.body.bodyslide_preset!r} not found; cannot build reference body."
        )
        return []
    ref_cfg = replace(
        cfg,
        body=replace(
            cfg.body,
            preset="3ba",
            auto_hide_feet_for_boots=False,
            include_feet=True,
            include_hands=True,
        ),
    )
    ref_shapes = _load_body_shapes(
        ref_cfg, vfs, skel, body_bs, False, diff_cache, exc_shapes_low, [], []
    )
    if not ref_shapes:
        warnings.append("VRC body fit skipped: route A 3BA reference body shapes are empty.")
        return []
    ref_rig_cfg = replace(cfg.rig, export_jigglebones=False, jiggle_max_bones=0)
    _bones, ref_parts, _ = build_source_rig_and_retarget(
        shapes=[(s, "ref_body", False) for s, _ in ref_shapes],
        skel=skel,
        cfg=ref_rig_cfg,
    )
    return ref_parts


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_vrc_fbx_pipeline(cfg: ProjectConfig) -> BuildReport:
    """Execute route C (VRChat FBX base body) end-to-end; M1 exports the native track."""
    t_start = time.time()
    out_dir = Path(cfg.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir if cfg.hd2.keep_unpacked else (out_dir / "_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    tex_cache = work_dir / "_tex_cache"
    warnings: list[str] = []
    logs: list[str] = []

    vrc_fbx = (cfg.body.vrc_fbx or "").strip()
    if not vrc_fbx:
        raise ValueError("Route C requires body.vrc_fbx (FBX, zip or folder path)")
    if not cfg.paths.blender_exe or not Path(cfg.paths.blender_exe).is_file():
        raise FileNotFoundError(f"Blender executable not found: {cfg.paths.blender_exe}")

    vfs = Mo2Vfs(cfg)
    skel_path = vfs.resolve_skeleton()
    skel = SkyrimSkeleton.load(skel_path)
    diff_cache = DiffCache()
    shared_tex_decoder = TextureDecoder(cfg.paths.texconv, tex_cache)

    vrc_outfit_src = (cfg.body.vrc_outfit_fbx or "").strip()

    # ── 1. Outfit: Skyrim NIFs (BodySlide morphed) or a VRChat outfit package ─
    outfit_bs = None
    has_boots = False
    morphed_sets_log: list[dict[str, Any]] = []
    loaded_nifs: list[Any] = []
    exc_shapes_low = [x.lower() for x in cfg.outfit.exclude_shapes]
    outfit_shapes: list[Any] = []
    if vrc_outfit_src:
        logs.append(
            f"VRC outfit source: {vrc_outfit_src} "
            f"(avatar={cfg.body.vrc_outfit_avatar or 'auto'}, color={cfg.body.vrc_outfit_color or 'White'})"
        )
    else:
        outfit_bs_spec = cfg.outfit.bodyslide_preset if cfg.outfit.bodyslide_preset else cfg.body.bodyslide_preset
        outfit_bs = resolve_preset(outfit_bs_spec, vfs)
        if outfit_bs_spec and outfit_bs_spec.lower() not in ("none", "off", "false") and outfit_bs is None:
            warnings.append(f"Outfit BodySlide preset {outfit_bs_spec!r} not found in MO2; falling back to unmorphed outfit NIFs.")
        outfit_stage = _load_outfit_shapes(
            cfg, vfs, skel, outfit_bs, shared_tex_decoder, diff_cache,
            exc_shapes_low, morphed_sets_log, loaded_nifs,
        )
        outfit_shapes = outfit_stage.shapes
        if not outfit_shapes:
            raise RuntimeError("No Skyrim outfit shapes loaded; check outfit.mod_dir / outfit.include_nifs.")
        logs.extend(outfit_stage.diag_logs)
        has_boots = bool(getattr(outfit_stage, "has_boots", False))

    # ── 2. VRC asset import (body / head / optional hair) ────────────────
    res = vw.resolve_vrc_source(
        vrc_fbx, work_dir=work_dir, texture_dir=cfg.body.vrc_texture_dir or None,
        archive_password=cfg.body.vrc_archive_password or "",
    )
    logs.append(f"VRC source: {res['fbx_path']} (textures: {len(res['textures'])} PNG in {res['texture_dir'] or 'none'})")
    probe_manifest = vw.run_vrc_import(
        res["fbx_path"], work_dir, blender_exe=cfg.paths.blender_exe, meshes=None, shape_keys={}
    )
    selection = _select_vrc_meshes(probe_manifest, cfg)
    selected_names = selection["body"] + selection["head"] + selection["hair"]
    if cfg.body.vrc_shape_keys:
        manifest = vw.run_vrc_import(
            res["fbx_path"], work_dir, blender_exe=cfg.paths.blender_exe,
            meshes=selected_names, shape_keys=cfg.body.vrc_shape_keys,
        )
    else:
        manifest = probe_manifest
    data = vw.load_vrc_import(work_dir)
    logs.append(
        "VRC import: " + ", ".join(
            f"{role}={selection[role]}" for role in ("body", "head", "hair")
        )
    )

    # ── 3. Materials: outfit via route A, VRC PNG->DDS via MaterialCompiler ─
    if vrc_outfit_src:
        model_folder = sanitize_mat_name(cfg.name)
        compiled_materials: list[CompiledMaterial] = []
        outfit_tagged_shapes: list[Any] = []
    else:
        model_folder, compiled_materials, outfit_tagged_shapes = _compile_all_materials(
            cfg, vfs, tex_cache, shared_tex_decoder, None, [], [], outfit_shapes,
        )
    vrc_tex_dir = work_dir / "vrc_tex"
    vrc_cfg = replace(
        cfg,
        materials=replace(
            cfg.materials,
            auto_material_presets=False,
            bake_facetint=False,
        ),
    )
    vrc_vfs = _VrcVfs(vfs, vrc_tex_dir)
    vrc_compiler = MaterialCompiler(
        cfg=vrc_cfg, vfs=vrc_vfs, model_folder=model_folder, cache_dir=tex_cache, decoder=shared_tex_decoder
    )
    enable_liltoon = bool(getattr(cfg.body, "vrc_liltoon_shaders", True))
    role_shapes: list[tuple[str, NifShape, dict[str, Any]]] = []
    role_dsds: dict[str, str] = {}
    role_meta: dict[str, dict[str, Any]] = {}
    pending_slots: list[tuple[str, str, int, str, NifShape, dict[str, Any]]] = []
    compiled_slot_sig: dict[tuple[Any, ...], tuple[str, dict[str, Any]]] = {}

    for role in ("body", "head", "hair"):
        names = selection.get(role, [])
        if not names:
            continue
        shader_type = {"body": 5, "head": 0, "hair": 6}.get(role, 0)
        default_alpha = None if role == "body" else 0x0200
        for mesh_name in names:
            mesh = data["meshes"][mesh_name]
            mats = [str(m) for m in np.asarray(mesh.get("mats", [])).tolist()]
            tri_mat = np.asarray(mesh.get("tri_mat", []), dtype=np.int64)
            slot_entries: list[tuple[int, str]] = []
            if len(mats) > 1 and tri_mat.size:
                for mi, mname in enumerate(mats):
                    if np.any(tri_mat == mi):
                        slot_entries.append((mi, mname or f"vrc_{role}_{mi}"))
            if not slot_entries:
                slot_entries = [(0, mats[0] if (mats and mats[0]) else f"vrc_{role}")]

            for mi, mat_name, info in _resolve_vrc_mesh_slot_materials(
                res, mesh_name, role, slot_entries, work_dir, warnings
            ):
                shape_nm = (
                    f"VRC_{role.capitalize()}"
                    if (len(role_shapes) == 0 and len(slot_entries) == 1)
                    else f"VRC_{role.capitalize()}_{sanitize_mat_name(mat_name)}"[:48]
                )
                synth_idx = len(pending_slots)
                shape, meta = _build_vrc_synth_shape(
                    shape_nm,
                    info,
                    texconv=Path(cfg.paths.texconv),
                    vrc_tex_dir=vrc_tex_dir,
                    shader_type=shader_type,
                    default_alpha_flags=default_alpha,
                    enable_liltoon=enable_liltoon,
                    role=role,
                    tex_slug=f"{role}_{mat_name}_{synth_idx}",
                )
                role_shapes.append((role, shape, meta))
                pending_slots.append((role, mesh_name, mi, mat_name, shape, meta))
                if role not in role_dsds:
                    role_dsds[role] = meta["dds_path"]
                    role_meta[role] = meta
                logs.append(
                    f"VRC material {role}/{mat_name}: {Path(info['png']).name} -> {Path(meta['dds_path']).name}"
                    f" ({meta['surface_mode']}"
                    f"{', +N' if meta['has_normal'] else ''}"
                    f"{', +E' if meta['has_emission'] else ''})"
                )

    vrc_compiler.predecode_shapes([s for _, s, _ in role_shapes])
    role_materials: dict[str, str] = {}
    slot_materials: dict[tuple[str, int], tuple[str, dict[str, Any]]] = {}
    seen_mat_names = {cm.name for cm in compiled_materials}
    for role, mesh_name, mi, mat_name, shape, meta in pending_slots:
        sig = (
            role,
            mat_name.lower(),
            shape.shader.diffuse_path.lower(),
            shape.shader.normal_path.lower(),
            shape.shader.glow_or_sk_path.lower(),
            meta["surface_mode"],
            bool(enable_liltoon),
        )
        if sig in compiled_slot_sig:
            slot_materials[(mesh_name, mi)] = compiled_slot_sig[sig]
            role_materials.setdefault(role, compiled_slot_sig[sig][0])
            continue
        cm = vrc_compiler.compile_shape_material(shape, f"vrc_{role}")
        if cm.name in seen_mat_names:
            cm = vrc_compiler.compile_shape_material(shape, f"vrc_{role}_{len(slot_materials)}")
        seen_mat_names.add(cm.name)
        compiled_materials.append(cm)
        entry_pair = (cm.name, meta)
        compiled_slot_sig[sig] = entry_pair
        slot_materials[(mesh_name, mi)] = entry_pair
        role_materials.setdefault(role, cm.name)
        for d in cm.diagnostics:
            logs.append(f"VRC material {role}/{mat_name}: {d}")

    # ── 4. Rig: ValveBiped skeleton + VRC parts warped onto it ────────────
    # Route C's native track conforms VRC meshes to HD2's realistic skeleton inside vpk2patch.
    # The IAS track instead keeps the VRC model's own proportions: Source rig bones are placed at
    # the aligned VRC joints and a matching 63-bone custom `.rigbin` is written by ias_exporter.
    output_mode = (cfg.hd2.output_mode or "both").lower()
    want_ias_vrc = bool(
        vrc_outfit_src
        and cfg.hd2.run_vpk2patch
        and output_mode in ("both", "ias")
        and cfg.rig.ias_custom_skeleton
    )
    if not want_ias_vrc:
        if output_mode != "native":
            warnings.append(
                f"Route C IAS custom VRC skeleton requires a VRC outfit (body.vrc_outfit_fbx) and "
                f"ias_custom_skeleton=true; output_mode {output_mode!r} falls back to 'native'."
            )
        output_mode = "native"
    extra_world, extra_parents = _collect_extra_bone_hierarchy(loaded_nifs)
    if want_ias_vrc:
        bones = via.build_vrc_source_bones(data["bones"])
        outfit_parts = []
        logs.append(
            f"VRC IAS rig: ValveBiped Source skeleton placed at VRC joint proportions ({len(bones)} bones, output_mode={output_mode})"
        )
    else:
        bones, outfit_parts, _bone_map = build_source_rig_and_retarget(
            shapes=outfit_tagged_shapes,
            skel=skel,
            cfg=cfg.rig,
            extra_bone_world=extra_world,
            extra_bone_parents=extra_parents,
        )
    warp_ctx = _compute_vrc_warp_ctx(data["bones"], bones)
    vrc_parts, vrc_stats = _build_vrc_parts(
        cfg, data, selection, role_materials, role_dsds, bones, warnings,
        warp_ctx=warp_ctx, slot_materials=slot_materials, role_meta=role_meta,
    )
    if vrc_outfit_src:
        outfit_vrc_parts, outfit_vrc_stats = _build_vrc_outfit_parts(
            cfg, work_dir, vrc_tex_dir, vrc_compiler, compiled_materials, bones, warp_ctx, warnings, logs
        )
        outfit_parts = outfit_parts + outfit_vrc_parts
        logs.append(
            "VRC outfit: "
            + ", ".join(
                f"{k}({v['vertices']}v/{v['triangles']}t, {v['material_slot']}->{v['material']}, w={v['weight_coverage']:.3f})"
                for k, v in outfit_vrc_stats["parts"].items()
            )
        )
    # M2: shrink-wrap the VRC body onto route A's reference body (the shape the outfit was morphed for)
    body_idx = next((i for i, p in enumerate(vrc_parts) if p.name.startswith("VRC_Body")), None)
    if cfg.body.vrc_hide_feet_in_boots and has_boots:
        total_rm_t, total_rm_v = 0, 0
        for i, vp_part in enumerate(vrc_parts):
            if vp_part.name.startswith("VRC_Body"):
                stripped, rm_tris, rm_verts = strip_foot_triangles(vp_part, bones)
                if rm_tris > 0:
                    vrc_parts[i] = stripped
                    total_rm_t += rm_tris
                    total_rm_v += rm_verts
        if total_rm_t > 0:
            vrc_stats["feet_stripped"] = {"triangles": total_rm_t, "vertices": total_rm_v}
            logs.append(f"VRC body: stripped {total_rm_t} bare-foot triangles / {total_rm_v} verts inside closed boots")
    if cfg.body.vrc_fit_body and selection.get("body") and vrc_parts and not vrc_outfit_src:
        body_part = vrc_parts[body_idx] if body_idx is not None else None
        if body_part is not None:
            before_m = measure_body_outside_outfit(body_part.vertices, outfit_parts)
            ref_parts = _reference_body_source_parts(cfg, vfs, skel, diff_cache, exc_shapes_low, warnings)
            if ref_parts:
                ref_v = np.vstack([p.vertices for p in ref_parts])
                ref_t = np.vstack([
                    p.triangles.astype(np.int64) + off
                    for p, off in zip(ref_parts, np.cumsum([0] + [len(q.vertices) for q in ref_parts[:-1]]))
                ])
                bone_names = [str(getattr(b, "name")) for b in bones]
                protect = np.ones(len(body_part.vertices), dtype=np.float64)
                for j in range(body_part.bone_indices.shape[1]):
                    for bi_name, fac in (("ValveBiped.Bip01_Head1", 1.0), ("ValveBiped.Bip01_Neck1", 0.7)):
                        if bi_name in bone_names:
                            bi = bone_names.index(bi_name)
                            mask = (body_part.bone_indices[:, j] == bi) & (body_part.bone_weights[:, j] > 0.0)
                            protect[mask] -= fac * body_part.bone_weights[mask, j]
                protect = np.clip(protect, 0.0, 1.0)
                d2, s2 = _mesh_neighbor_arrays(body_part.triangles)
                protect = _laplacian_smooth_field(protect[:, None], d2, s2, len(protect), 3, 0.5)[:, 0]
                if os.environ.get("SKYRIM_TO_HD2_VRC_DEBUG"):
                    ov = np.vstack([p.vertices for p in outfit_parts])
                    ot = np.vstack([
                        p.triangles.astype(np.int64) + off
                        for p, off in zip(outfit_parts, np.cumsum([0] + [len(q.vertices) for q in outfit_parts[:-1]]))
                    ])
                    np.savez_compressed(
                        work_dir / "vrc_fit_debug.npz",
                        body_pts=body_part.vertices,
                        body_tris=body_part.triangles,
                        body_bone_idx=body_part.bone_indices,
                        body_bone_w=body_part.bone_weights,
                        bone_names=np.array(bone_names, dtype=object),
                        outfit_pts=ov,
                        outfit_tris=ot,
                        outfit_names=np.array([p.name for p in outfit_parts], dtype=object),
                        outfit_offsets=np.cumsum([0] + [len(q.vertices) for q in outfit_parts]),
                        outfit_tri_offsets=np.cumsum([0] + [len(q.triangles) for q in outfit_parts]),
                        ref_pts=ref_v,
                        ref_tris=ref_t,
                        protect=protect,
                    )
                fitted = fit_body_to_reference(
                    body_part.vertices,
                    body_part.triangles,
                    ref_v,
                    ref_t,
                    protect,
                    clearance_mm=float(cfg.body.vrc_fit_clearance_mm),
                    smooth_iters=int(cfg.body.vrc_fit_smooth_iters),
                )
                fitted = fit_body_inside_outfit(
                    fitted,
                    body_part.triangles,
                    outfit_parts,
                    protect,
                    clearance_mm=float(cfg.body.vrc_fit_clearance_mm),
                )
                disp = np.linalg.norm(fitted - body_part.vertices, axis=1) * 25.4
                body_part = RetargetedPart(
                    name=body_part.name,
                    material_key=body_part.material_key,
                    vertices=fitted,
                    normals=_vertex_normals_from_tris(fitted, body_part.triangles),
                    uvs=body_part.uvs,
                    triangles=body_part.triangles,
                    bone_indices=body_part.bone_indices,
                    bone_weights=body_part.bone_weights,
                    toggleable=body_part.toggleable,
                )
                vrc_parts[body_idx] = body_part
                after_m = measure_body_outside_outfit(body_part.vertices, outfit_parts)
                vrc_stats["body_fit"] = {
                    "reference_parts": len(ref_parts),
                    "reference_vertices": int(len(ref_v)),
                    "before": {k: round(v, 4) for k, v in before_m.items()},
                    "after": {k: round(v, 4) for k, v in after_m.items()},
                    "displacement_mm_mean": round(float(disp.mean()), 2),
                    "displacement_mm_p90": round(float(np.percentile(disp, 90)), 2),
                    "displacement_mm_max": round(float(disp.max()), 2),
                }
                logs.append(
                    "VRC body fit: clipping outside/near {:.1f}% -> {:.1f}% (all-verts outside {:.1f}% -> {:.1f}%; disp mean {:.1f} / p90 {:.1f} / max {:.1f} mm)".format(
                        100.0 * before_m["outside_of_near"], 100.0 * after_m["outside_of_near"],
                        100.0 * before_m["outside_frac"], 100.0 * after_m["outside_frac"],
                        float(disp.mean()), float(np.percentile(disp, 90)), float(disp.max()),
                    )
                )
            else:
                vrc_stats["body_fit"] = {"skipped": True}
    parts = outfit_parts + vrc_parts
    logs.append(
        f"VRC warp: scale={vrc_stats['scale']:.4f} (Source inches); parts="
        + ", ".join(f"{k}({v['vertices']}v/{v['triangles']}t, w={v['weight_coverage']:.3f})" for k, v in vrc_stats["parts"].items())
    )

    # ── 4b. IAS custom rig at VRC proportions (route C IAS track) ─────────
    ias_custom_rig = None
    if want_ias_vrc:
        try:
            src_block_63, src_names_63, _ = _load_ias_source_table_63(cfg)
            ias_custom_rig = via.build_vrc_ias_custom_rig(
                cfg=cfg,
                vrc_bones=data["bones"],
                parts=parts,
                bone_names=[str(getattr(b, "name")) for b in bones],
                source_block_63=src_block_63,
                source_names_63=src_names_63,
            )
            logs.extend(ias_custom_rig.diagnostics)
        except Exception as exc:
            warnings.append(f"IAS custom VRC skeleton build failed: {exc}")
            ias_custom_rig = None

    # ── 5. VPK compile + preview + vpk2patch ─────────────────────────────
    material_dir = f"models/{model_folder}"
    mdl_bytes, vvd_bytes, vtx_bytes = compile_source_model(
        model_internal_name=_INTERNAL_MDL,
        material_folder=material_dir,
        bones=bones,
        parts=parts,
        materials=compiled_materials,
    )
    vpk_files: dict[str, bytes] = {
        f"{_MODEL_STEM}.mdl": mdl_bytes,
        f"{_MODEL_STEM}.vvd": vvd_bytes,
        f"{_MODEL_STEM}.dx90.vtx": vtx_bytes,
    }
    for cm in compiled_materials:
        vpk_files[f"materials/{material_dir}/{cm.name}.vmt"] = cm.vmt_text.encode("utf-8")
        for tstem, tbytes in cm.textures.items():
            vpk_files[f"materials/{material_dir}/{tstem}.vtf"] = tbytes
    vpk_path = work_dir / f"{model_folder}.vpk"
    write_vpk(vpk_path, vpk_files)

    source_preview_path: str | None = None
    if cfg.preview.enabled and cfg.preview.render_source_pose:
        prev_file = out_dir / f"{model_folder}_preview_source.png"
        render_source_preview_sheet(
            parts=parts,
            materials=compiled_materials,
            bones=bones,
            output_path=prev_file,
            panel_size=max(360, min(cfg.preview.width, 720)),
        )
        source_preview_path = str(prev_file)

    hd2_res = run_vpk2patch(cfg, vpk_path, work_dir, skip_import=True) if cfg.hd2.run_vpk2patch else None
    hd2_preview_path: str | None = None
    ias_preview_path: str | None = None
    native_out_dir: Path | None = None
    native_zip_path: Path | None = None
    ias_res: IasExportResult | None = None
    ias_textured_materials: dict[int, CompiledMaterial | None] | None = None
    if hd2_res is not None:
        if not hd2_res.ok:
            warnings.append("hd2mod.exe vpk2patch reported an error; inspect hd2_logs in build_report.json.")
        else:
            try:
                _activate_emissive_and_translucent_materials(cfg, hd2_res, compiled_materials, work_dir, warnings)
            except Exception as exc:
                warnings.append(f"Route C material activation skipped: {exc}")
            _postprocess_patch_geometry(cfg, hd2_res)
            if (
                cfg.preview.enabled
                and cfg.preview.render_hd2_post_retarget
                and hd2_res.patch_file
                and output_mode in ("both", "native")
            ):
                try:
                    hd2_preview_path = _render_hd2_post_retarget_preview(
                        cfg, hd2_res, out_dir, model_folder, compiled_materials=compiled_materials
                    )
                except Exception as exc:
                    warnings.append(f"Post-vpk2patch preview render skipped: {exc}")
            if want_ias_vrc and hd2_res.patch_file is not None:
                try:
                    sec_names = patch_section_material_names(hd2_res.patch_file)
                    by_name = {m.name: m for m in compiled_materials}
                    ias_textured_materials = {mid: by_name.get(nm) for mid, nm in sec_names.items()}
                except Exception:
                    ias_textured_materials = None
            preview_icon = Path(source_preview_path) if source_preview_path else (Path(hd2_preview_path) if hd2_preview_path else None)
            if hd2_res.patch_file is not None:
                if output_mode == "native":
                    try:
                        native_out_dir, native_zip_path, native_logs = _export_native_track(
                            cfg, hd2_res.patch_file.parent, out_dir, work_dir, preview_icon
                        )
                        hd2_res.logs.extend(native_logs)
                    except Exception as exc:
                        warnings.append(f"Native direct-replacement armor export failed: {exc}")
                else:
                    exports = _export_tracks(
                        cfg,
                        hd2_res,
                        out_dir=out_dir,
                        work_dir=work_dir,
                        output_mode=output_mode,
                        jiggle_names=[],
                        ias_custom_rig=ias_custom_rig,
                        preview_icon=preview_icon,
                        model_folder=model_folder,
                        warnings=warnings,
                        textured_materials=ias_textured_materials,
                    )
                    native_out_dir = exports.native_out_dir
                    native_zip_path = exports.native_zip_path
                    ias_res = exports.ias_res
                    ias_preview_path = exports.ias_preview_path

    translucent_prereq_zip_path: Path | None = None
    has_native_latex = any(
        cm.translucent_spec is not None and cm.translucent_spec.get("kind") in ("native_latex", "native_cutout_emissive")
        for cm in compiled_materials
    )
    if (
        has_native_latex
        and cfg.materials.latex_translucent_prereq_zip
        and cfg.materials.latex_use_prereq_queues
        and cfg.paths.hd2_game_data
    ):
        try:
            prereq_out = out_dir / f"{model_folder}_prereq_ee6b1ba7e22d71ed.zip"
            translucent_prereq_zip_path = build_translucent_prerequisite_zip(
                output_zip=prereq_out,
                game_data_dir=Path(cfg.paths.hd2_game_data),
                hd2mod_exe=Path(cfg.paths.hd2mod_exe) if cfg.paths.hd2mod_exe else None,
                cache_dir=work_dir / "_tex_cache" / "_carrier_cache",
            )
            if hd2_res is not None:
                hd2_res.logs.append(f"Built shared translucent prerequisite ZIP: {translucent_prereq_zip_path}")
        except Exception as exc:
            warnings.append(
                "Translucent render_config prerequisite ZIP export failed: "
                f"{exc} — materials are routed to the s2h_translucent_* queues, so this build must not be "
                "delivered; run `python -m skyrim_to_hd2 refresh-prereq -c <config>` and rebuild."
            )

    compression_results: list[dict[str, Any]] = []
    if cfg.hd2.package_compression and cfg.hd2.package_compression != "off":
        from .pack import compress_packages

        pkg_targets = [
            p
            for p in (
                native_zip_path,
                ias_res.ias_patch_zip_path if ias_res else None,
                ias_res.ias2_zip_path if ias_res else None,
                ias_res.irpack_zip_path if ias_res else None,
                translucent_prereq_zip_path,
            )
            if p is not None and Path(p).is_file()
        ]
        try:
            compression_results = compress_packages(
                pkg_targets,
                method=cfg.hd2.package_compression,
                level=int(cfg.hd2.package_compression_level or 9),
                keep_zip=bool(cfg.hd2.package_compression_keep_zip or cfg.hd2.auto_import),
                lzma_level=int(getattr(cfg.hd2, "package_compression_7z_level", 5) or 5),
                lzma_dict=str(getattr(cfg.hd2, "package_compression_7z_dict", "8m") or "8m"),
            )
            for entry in compression_results:
                msg = (
                    f"Recompressed {Path(entry['path']).name}: "
                    f"{entry['before'] / 1048576:.1f} MB -> {entry['after'] / 1048576:.1f} MB "
                    f"({entry['method']})"
                )
                if hd2_res is not None:
                    hd2_res.logs.append(msg)
        except Exception as exc:
            warnings.append(
                f"Post-build package recompression failed ({cfg.hd2.package_compression}): {exc} — "
                "the original packages are untouched and still importable."
            )
            compression_results = []

    import_result: dict[str, Any] | None = None
    if cfg.hd2.auto_import:
        sources = resolve_import_sources(
            cfg,
            mode=output_mode,
            ias2_zip=ias_res.ias2_zip_path if ias_res else None,
            ias_patch_zip=ias_res.ias_patch_zip_path if ias_res else None,
            native_zip=native_zip_path,
            prereq_zip=translucent_prereq_zip_path,
        )
        if not sources:
            if hd2_res is not None:
                hd2_res.logs.append("Auto-import skipped: no importable package was produced")
        else:
            import_result = import_sources_to_library(cfg, sources, out_dir, cfg.hd2.add_to_profile)
            if hd2_res is not None:
                if import_result.get("skipped"):
                    hd2_res.logs.append(f"Auto-import skipped: {import_result['skipped']}")
                else:
                    for entry in import_result.get("sources", []):
                        nm = Path(entry.get("source", "?")).name
                        if entry.get("error"):
                            hd2_res.logs.append(f"Auto-import failed for {nm}: {entry['error']}")
                        elif entry.get("applied"):
                            hd2_res.logs.append(f"Imported into HD2ModManager library: {nm}")
                        else:
                            hd2_res.logs.append(
                                f"Import plan validated for {nm} (pass --import-apply or set hd2.confirm_import=true to apply)"
                            )

    all_logs = logs + list(hd2_res.logs if hd2_res else [])
    if ias_res:
        all_logs.extend(ias_res.logs)
    report = BuildReport(
        name=cfg.name,
        output_dir=str(out_dir),
        vpk_path=str(vpk_path),
        source_preview_path=source_preview_path,
        hd2_preview_path=hd2_preview_path,
        ias_preview_path=ias_preview_path,
        ias_custom_skeleton=(ias_custom_rig is not None),
        output_mode=output_mode,
        native_patch_dir=(
            str(native_out_dir)
            if native_out_dir
            else (
                str(hd2_res.patch_file.parent)
                if (hd2_res and hd2_res.patch_file and output_mode in ("both", "native"))
                else None
            )
        ),
        native_zip_path=str(native_zip_path) if native_zip_path else None,
        hd2_patch_path=str(hd2_res.patch_file) if (hd2_res and hd2_res.patch_file) else None,
        translucent_prereq_zip_path=str(translucent_prereq_zip_path) if translucent_prereq_zip_path else None,
        ias_armor=ias_res.armor_code if ias_res else None,
        ias_patch_dir=str(ias_res.ias_patch_dir) if (ias_res and ias_res.ias_patch_dir) else None,
        ias_patch_zip_path=str(ias_res.ias_patch_zip_path) if (ias_res and ias_res.ias_patch_zip_path) else None,
        ias_irpack_path=str(ias_res.irpack_zip_path) if (ias_res and ias_res.irpack_zip_path) else None,
        ias2_zip_path=str(ias_res.ias2_zip_path) if (ias_res and ias_res.ias2_zip_path) else None,
        ias_validation=ias_res.validation if ias_res else {},
        ias2_validation=ias_res.ias2_validation if ias_res else {},
        bodyslide_preset_body=cfg.body.bodyslide_preset or None,
        bodyslide_preset_outfit=outfit_bs.name if outfit_bs else None,
        bodyslide_morphed_sets=morphed_sets_log,
        total_vertices=sum(len(p.vertices) for p in parts),
        total_triangles=sum(len(p.triangles) for p in parts),
        bone_count=len(bones),
        jiggle_bone_count=sum(1 for b in bones if getattr(b, "is_jiggle", False)),
        parts=[
            {
                "name": p.name,
                "material": p.material_key,
                "vertices": len(p.vertices),
                "triangles": len(p.triangles),
                "toggleable": p.toggleable,
                "source": (
                    "vrc_outfit" if p.name.startswith("VRC_Outfit")
                    else ("vrc" if p.name.startswith("VRC_") else "skyrim_outfit")
                ),
            }
            for p in parts
        ],
        materials=[
            {"name": m.name, "textures": sorted(m.textures.keys()), "diagnostics": m.diagnostics}
            for m in compiled_materials
        ],
        hd2_logs=all_logs,
        import_result=import_result,
        package_compression=compression_results,
        warnings=warnings,
    )
    report_path = out_dir / "build_report.json"
    report_path.write_text(json.dumps(report.__dict__, ensure_ascii=False, indent=2), encoding="utf-8")
    logs.append(f"Route C build finished in {time.time() - t_start:.1f}s")
    return report
