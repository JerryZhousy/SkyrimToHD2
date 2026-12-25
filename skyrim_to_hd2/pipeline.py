"""Shared pipeline helpers and route dispatcher for SkyrimToHD2.

Routes:
- Route 1 (VRChat): `body.preset = "vrc_ias_pack"` or `"vrc_fbx"`
- Route 2 (HD2 Base Mod): `body.preset = "hd2_mod"` (default)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any
import numpy as np

from .body_cull import (
    deduplicate_coplanar_overlays_and_glass_sheaths,
    extract_translucent_patterned_net_shells,
    is_body_skin_shape,
    is_hand_skin_shape,
    split_sheer_uniform_islands,
)
from .bodyslide import (
    BodySlidePreset,
    DiffCache,
    SliderSetDef,
    build_morphed_sliderset,
    find_body_slidersets,
    find_outfit_slidersets,
    resolve_preset,
)
from .config import ProjectConfig
from .hd2_bridge import (
    Hd2RunResult,
    extract_hd2_patch_unit_meshes,
    lift_patch_sole_to_ground,
    relax_patch_shoulder_hump,
)
from .ias_exporter import (
    IasExportResult,
    PatchEntryPayload,
    TYPE_UNIT,
    export_ias_dual_packages,
    export_native_armor_patch,
    parse_patch_toc,
    write_patch_triad,
)
from .ias_rig import IasCustomRigData, extract_ias_unique_slot_meshes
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
from .nif_reader import NifFile, NifShape, read_nif
from .preview import render_hd2_units_preview_sheet
from .selector import apply_outfit_texture_selection
from .skeleton import SkyrimSkeleton, align_shape_to_skeleton, smooth_armpit_weight_cliffs


@dataclass
class BuildReport:
    name: str
    output_dir: str
    vpk_path: str
    source_preview_path: str | None = None
    hd2_preview_path: str | None = None
    ias_preview_path: str | None = None
    ias_custom_skeleton: bool = False
    output_mode: str = "both"
    native_patch_dir: str | None = None
    native_zip_path: str | None = None
    hd2_patch_path: str | None = None
    translucent_prereq_zip_path: str | None = None
    ias_armor: str | None = None
    native_armors: list[str] = field(default_factory=list)
    ias_patch_dir: str | None = None
    ias_patch_zip_path: str | None = None
    ias_irpack_path: str | None = None
    ias2_zip_path: str | None = None
    ias_validation: dict[str, Any] = field(default_factory=dict)
    ias2_validation: dict[str, Any] = field(default_factory=dict)
    bodyslide_preset_body: str | None = None
    bodyslide_preset_outfit: str | None = None
    bodyslide_morphed_sets: list[dict[str, Any]] = field(default_factory=list)
    total_vertices: int = 0
    total_triangles: int = 0
    bone_count: int = 0
    jiggle_bone_count: int = 0
    culled_body_triangles: int = 0
    neck_align_delta: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    parts: list[dict[str, Any]] = field(default_factory=list)
    materials: list[dict[str, Any]] = field(default_factory=list)
    hd2_logs: list[str] = field(default_factory=list)
    import_result: dict[str, Any] | None = None
    package_compression: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _collect_extra_bone_hierarchy(nifs: list[NifFile]) -> tuple[dict[str, np.ndarray], dict[str, str | None]]:
    world: dict[str, np.ndarray] = {}
    parents: dict[str, str | None] = {}
    for nf in nifs:
        for node in nf.nodes.values():
            if not node.name:
                continue
            if node.name not in world:
                world[node.name] = node.world_matrix.copy()
            pnode = nf.nodes.get(node.parent)
            if node.name not in parents and pnode and pnode.name:
                parents[node.name] = pnode.name
    return world, parents


def _strip_weight_suffix(stem: str) -> str:
    low = stem.lower()
    if low.endswith("_1") or low.endswith("_0"):
        return low[:-2]
    return low


def inspect_project(cfg: ProjectConfig) -> dict[str, Any]:
    """Inspect MO2 outfit mod, body preset, BodySlide preset, skeleton, and CharGen head without building."""
    vfs = Mo2Vfs(cfg)
    skel_path = vfs.resolve_skeleton()
    body_nifs = vfs.resolve_body_nifs()
    outfit_parts = vfs.discover_outfit_nifs()

    body_bs = resolve_preset(cfg.body.bodyslide_preset, vfs)
    outfit_bs_spec = cfg.outfit.bodyslide_preset if cfg.outfit.bodyslide_preset else cfg.body.bodyslide_preset
    outfit_bs = resolve_preset(outfit_bs_spec, vfs)
    body_ss = (
        find_body_slidersets(
            cfg.body.preset, vfs, cfg.paths.erin_mod, cfg.paths.body_3ba_mod,
            cfg.body.include_hands, cfg.body.include_feet,
        )
        if cfg.body.preset.lower() != "none"
        else {}
    )
    outfit_ss = find_outfit_slidersets(Path(cfg.outfit.mod_dir)) if cfg.outfit.mod_dir else []
    ss_by_key: dict[str, SliderSetDef] = {}
    for ss in outfit_ss:
        ss_by_key[ss.output_file.lower()] = ss
        ss_by_key[Path(ss.source_file).stem.lower()] = ss

    outfit_info = []
    for op in outfit_parts:
        nf = read_nif(op.path)
        matched_ss = ss_by_key.get(_strip_weight_suffix(op.label)) or ss_by_key.get(op.label.lower())
        outfit_info.append({
            "label": op.label,
            "source": op.source,
            "path": str(op.path),
            "bodyslide_sliderset": matched_ss.name if matched_ss else None,
            "shapes": [
                {
                    "name": s.name,
                    "verts": len(s.vertices),
                    "tris": len(s.triangles),
                    "diffuse": s.shader.diffuse_path,
                    "normal": s.shader.normal_path,
                    "msn": s.shader.is_model_space_normal,
                    "alpha_test": s.shader.has_alpha_test,
                    "alpha_blend": s.shader.has_alpha_blend,
                    "embedded_body": is_body_skin_shape(s),
                }
                for s in nf.shapes
            ],
        })

    head_info = None
    hd2_base_info = None
    if cfg.body.preset.lower() == "hd2_mod" and cfg.body.base_hd2_mod.strip():
        try:
            from .hd2_base_mod import resolve_hd2_base_mod
            bm = resolve_hd2_base_mod(cfg, cfg.body.base_hd2_mod)
            hd2_base_info = {
                "display_name": bm.display_name,
                "body_patch": str(bm.body_patch_path),
                "material_patches": [str(p) for p in bm.material_patch_paths],
                "extra_head_patch": str(bm.extra_head_patch_path) if bm.extra_head_patch_path else None,
                "detected_armor": bm.detected_armor_code,
                "visual_body_units": len(bm.visual_body_units),
                "helmet_units": len(bm.helmet_units),
                "spare_units": len(bm.spare_units),
            }
        except Exception as exc:
            hd2_base_info = {"spec": cfg.body.base_hd2_mod, "error": str(exc)}

    return {
        "mo2_roots": len(vfs.search_roots),
        "skeleton": str(skel_path),
        "body_preset": cfg.body.preset,
        "base_hd2_mod": hd2_base_info,
        "bodyslide_preset_body": {"name": body_bs.name, "xml": str(body_bs.source_xml), "sliders": len(body_bs.big)} if body_bs else None,
        "bodyslide_preset_outfit": {"name": outfit_bs.name, "xml": str(outfit_bs.source_xml), "sliders": len(outfit_bs.big)} if outfit_bs else None,
        "body_slidersets": {k: v.name for k, v in body_ss.items()},
        "body_nifs": {k: str(v) for k, v in body_nifs.items()},
        "outfit_mod": cfg.outfit.mod_dir,
        "outfit_parts": outfit_info,
        "head": head_info,
    }


@dataclass
class _TrackExportResult:
    """Outcome of the Native / IAS export stage (route A)."""

    native_out_dir: Path | None = None
    native_zip_path: Path | None = None
    ias_res: IasExportResult | None = None
    ias_preview_path: str | None = None


def _activate_emissive_and_translucent_materials(
    cfg: ProjectConfig,
    hd2_res: Hd2RunResult,
    compiled_materials: list[CompiledMaterial],
    work_dir: Path,
    warnings: list[str],
) -> None:
    """Rewrite `9ba626afa44a3aa3.patch_1` in place to switch on HD2 emissive / translucent shaders."""
    if not hd2_res.patch_file:
        return
    if not any((cm.emissive_intensity > 0.0 or cm.translucent_spec is not None) for cm in compiled_materials):
        return

    mod_d = hd2_res.patch_file.parent
    sec_p = mod_d / "sections.json"
    mat_p1 = mod_d / "9ba626afa44a3aa3.patch_1"
    if not (sec_p.is_file() and mat_p1.is_file()):
        return

    try:
        sec_doc = json.loads(sec_p.read_text(encoding="utf-8"))
        mname_to_id: dict[str, int] = {}
        for u_item in sec_doc.get("units", []):
            for sec in u_item.get("sections", []):
                sm = str(sec.get("sourceMaterial") or "").strip()
                mh = str(sec.get("materialId") or "").strip()
                if sm and mh:
                    mname_to_id[sm] = int(mh, 16)
        em_by_mid = {
            mname_to_id[cm.name]: (cm.emissive_color, cm.emissive_intensity)
            for cm in compiled_materials
            if cm.translucent_spec is None and cm.emissive_intensity > 0.0 and cm.emissive_color is not None and cm.name in mname_to_id
        }
        tr_by_mid = {
            mname_to_id[cm.name]: cm.translucent_spec
            for cm in compiled_materials
            if cm.translucent_spec is not None and cm.name in mname_to_id
        }
        if not (em_by_mid or tr_by_mid):
            return

        m_hdr, _, m_ents = parse_patch_toc(mat_p1)
        patched_n = 0
        tr_patched_n = 0
        new_m_ents: list[PatchEntryPayload] = []
        extra_tex_ents: list[PatchEntryPayload] = []
        texconv_exe = Path(cfg.paths.hd2_manager_root) / "third_party" / "hd2sdk" / "deps" / "texconv.exe"
        game_data_dir = Path(cfg.paths.hd2_game_data) if cfg.paths.hd2_game_data else None
        type_mat = 0xEAC0B497876ADEDF
        type_tex = 0xCD4238C6A0C69E32
        custom_results = build_hd2_custom_materials_batch_with_gpu(
            tr_by_mid,
            texconv_exe=texconv_exe if texconv_exe.is_file() else None,
            cache_dir=work_dir / "_tex_cache",
            game_data_dir=game_data_dir if (game_data_dir and game_data_dir.is_dir()) else None,
        )
        for e in m_ents:
            if e.type_id == type_mat and e.file_id in custom_results:
                n_mtoc, n_mgpu, n_tex_list = custom_results[e.file_id]
                tr_patched_n += 1
                e = PatchEntryPayload(
                    file_id=e.file_id, type_id=type_mat,
                    toc_data=n_mtoc, stream_data=b"", gpu_data=n_mgpu,
                    unk1=e.unk1, unk2=e.unk2, unk3=e.unk3 or 16, unk4=e.unk4 or 64,
                )
                for n_tid, n_ttoc, n_tgpu in n_tex_list:
                    extra_tex_ents.append(PatchEntryPayload(
                        file_id=n_tid, type_id=type_tex,
                        toc_data=n_ttoc, stream_data=b"", gpu_data=n_tgpu,
                    ))
            elif e.type_id != TYPE_UNIT and e.file_id in em_by_mid:
                ec, ei = em_by_mid[e.file_id]
                ntoc, ok_p = patch_hd2_material_emissive(e.toc_data, ec, ei)
                if ok_p:
                    patched_n += 1
                    e = PatchEntryPayload(
                        file_id=e.file_id, type_id=e.type_id,
                        toc_data=ntoc, stream_data=e.stream_data, gpu_data=e.gpu_data,
                        unk1=e.unk1, unk2=e.unk2, unk3=e.unk3, unk4=e.unk4,
                    )
            new_m_ents.append(e)
        new_m_ents.extend(extra_tex_ents)
        if patched_n > 0 or tr_patched_n > 0:
            write_patch_triad(mat_p1, m_hdr, new_m_ents)
            if patched_n > 0:
                hd2_res.logs.append(f"Activated HD2 EmissiveColor/EmissiveIntensity on {patched_n} glowing material(s).")
            if tr_patched_n > 0:
                hd2_res.logs.append(f"Upgraded {tr_patched_n} semi-transparent PVC/glass material(s) to HD2 translucent shader.")
    except Exception as exc:
        warnings.append(f"Route A HD2 emissive/translucent material activation skipped: {exc}")


def _postprocess_patch_geometry(cfg: ProjectConfig, hd2_res: Hd2RunResult) -> None:
    """Lift high-heels onto the floor and relax the male ArmRefit deltoid hump."""
    if not hd2_res.patch_file:
        return
    if cfg.hd2.lift_sole_to_ground:
        lifted_m = lift_patch_sole_to_ground(cfg, hd2_res.patch_file)
        if lifted_m > 0.0:
            hd2_res.logs.append(f"Lifted lower body/heels by +{lifted_m:.4f} m so sole rests cleanly on ground (Z>=0).")
    if cfg.hd2.shoulder_drop_m > 0.0:
        dropped_m = relax_patch_shoulder_hump(cfg, hd2_res.patch_file, drop_m=cfg.hd2.shoulder_drop_m)
        if dropped_m > 0.0:
            hd2_res.logs.append(f"Relaxed shoulder deltoid cap by -{dropped_m:.4f} m (hands/wrists unchanged).")


def _render_hd2_post_retarget_preview(
    cfg: ProjectConfig,
    hd2_res: Hd2RunResult,
    out_dir: Path,
    model_folder: str,
    compiled_materials: list[CompiledMaterial] | None = None,
) -> str | None:
    """Render the post-`vpk2patch` multi-view sheet; returns its path (or None).

    When ``compiled_materials`` are supplied and the sibling ``sections.json`` maps Unit material
    IDs back to compiled material names, the sheet is rendered with the real albedo textures
    (colored preview); otherwise it falls back to the flat per-Unit palette sheet.
    """
    if not hd2_res.patch_file:
        return None
    unit_meshes = extract_hd2_patch_unit_meshes(cfg, hd2_res.patch_file)
    if not unit_meshes:
        return None
    hd2_prev = out_dir / f"{model_folder}_preview_hd2.png"
    panel = max(360, min(cfg.preview.width, 720))
    rendered_textured = False
    if compiled_materials:
        try:
            from .hd2_bridge import extract_hd2_patch_unit_sections, patch_section_material_names
            from .preview import render_hd2_textured_preview_sheet

            sections = extract_hd2_patch_unit_sections(cfg, hd2_res.patch_file)
            names = patch_section_material_names(hd2_res.patch_file)
            by_name = {m.name: m for m in compiled_materials}
            mats_by_id = {mid: by_name.get(nm) for mid, nm in names.items()}
            if sections and any(m is not None for m in mats_by_id.values()):
                render_hd2_textured_preview_sheet(sections, mats_by_id, hd2_prev, panel_size=panel)
                rendered_textured = True
        except Exception:
            rendered_textured = False
    if not rendered_textured:
        render_hd2_units_preview_sheet(
            unit_meshes=unit_meshes,
            output_path=hd2_prev,
            panel_size=panel,
        )

    if "normals" in (cfg.preview.diagnostics or []):
        _render_normal_winding_diagnostic(cfg, unit_meshes, out_dir, model_folder)

    return str(hd2_prev)


def _render_normal_winding_diagnostic(
    cfg: ProjectConfig,
    unit_meshes: list[tuple[str, np.ndarray, np.ndarray]],
    out_dir: Path,
    model_folder: str,
) -> str | None:
    """Render the winding/flipped-normal diagnostic sheet (route A has no skin reference for fit)."""
    from .preview import diag_normal_orientation_colors, render_diagnostics_sheet

    vs: list[np.ndarray] = []
    ts: list[np.ndarray] = []
    offset = 0
    for _name, v, t in unit_meshes:
        if len(v) == 0 or len(t) == 0:
            continue
        vs.append(np.asarray(v, dtype=np.float64))
        ts.append(np.asarray(t, dtype=np.int32) + offset)
        offset += len(v)
    if not vs:
        return None

    verts = np.vstack(vs)
    tris = np.vstack(ts)
    cols = diag_normal_orientation_colors(verts, tris)
    out = out_dir / f"{model_folder}_diag_normals.png"
    render_diagnostics_sheet(
        verts,
        tris,
        cols,
        out,
        panel_size=max(360, min(cfg.preview.width, 720)),
        coord_mode="hd2",
        title="Normal Winding (magenta = flipped)",
    )
    return str(out)


def _export_native_track(
    cfg: ProjectConfig,
    vpk2patch_mod_dir: Path,
    out_dir: Path,
    work_dir: Path,
    preview_icon: Path | None,
) -> tuple[Path, Path | None, list[str]]:
    return export_native_armor_patch(
        cfg,
        vpk2patch_mod_dir,
        out_dir,
        work_dir=work_dir,
        preview_png=preview_icon,
    )


def _export_ias_track(
    cfg: ProjectConfig,
    vpk2patch_mod_dir: Path,
    out_dir: Path,
    work_dir: Path,
    jiggle_names: list[str],
    ias_custom_rig: IasCustomRigData | None,
    preview_icon: Path | None,
    model_folder: str,
    textured_materials: dict[int, CompiledMaterial | None] | None = None,
) -> tuple[IasExportResult, str | None, list[str]]:
    """Export the IAS dual package and render its preview sheet.

    When ``textured_materials`` (materialId -> CompiledMaterial, usually from the sibling
    ``sections.json``) is supplied and the exported IAS Units still carry those material IDs,
    the preview is rendered with real albedo textures; otherwise it falls back to the flat
    per-Unit palette sheet.
    """
    t_res = export_ias_dual_packages(
        cfg,
        vpk2patch_mod_dir,
        out_dir,
        jiggle_names,
        work_dir=work_dir,
        preview_png=preview_icon,
        custom_rig_data=ias_custom_rig,
    )
    t_warns: list[str] = []
    t_prev: str | None = None
    if not t_res.ok:
        detail = t_res.ias2_validation if (t_res.ias2_validation and not t_res.ias2_validation.get("ok")) else t_res.validation
        t_warns.append(f"IAS export validation reported an issue: {detail}")
    elif cfg.preview.enabled and t_res.ias_patch_dir:
        try:
            ias_prev = out_dir / f"{model_folder}_preview_ias.png"
            panel = max(360, min(cfg.preview.width, 720))
            rendered = False
            if textured_materials and any(m is not None for m in textured_materials.values()):
                from .hd2_bridge import extract_hd2_patch_unit_sections
                from .preview import render_hd2_textured_preview_sheet

                sections: list[dict[str, Any]] = []
                for pf in sorted(t_res.ias_patch_dir.glob("*.patch_0")):
                    if pf.name.lower().startswith("9ba626afa44a3aa3"):
                        continue
                    sections.extend(extract_hd2_patch_unit_sections(cfg, pf))
                if sections:
                    render_hd2_textured_preview_sheet(
                        sections, textured_materials, ias_prev, panel_size=panel, title_prefix="IAS Colored",
                    )
                    rendered = True
            if not rendered:
                ias_meshes = extract_ias_unique_slot_meshes(t_res.ias_patch_dir, t_res.published_units)
                if ias_meshes:
                    render_hd2_units_preview_sheet(
                        unit_meshes=ias_meshes,
                        output_path=ias_prev,
                        panel_size=panel,
                    )
                    rendered = True
            if rendered:
                t_prev = str(ias_prev)
        except Exception as exc_prev:
            t_warns.append(f"IAS custom-skeleton preview render skipped: {exc_prev}")
    return t_res, t_prev, t_warns


def _export_tracks(
    cfg: ProjectConfig,
    hd2_res: Hd2RunResult,
    *,
    out_dir: Path,
    work_dir: Path,
    output_mode: str,
    jiggle_names: list[str],
    ias_custom_rig: IasCustomRigData | None,
    preview_icon: Path | None,
    model_folder: str,
    warnings: list[str],
    textured_materials: dict[int, CompiledMaterial | None] | None = None,
) -> _TrackExportResult:
    """Run the Native and/or IAS export track(s) selected by `output_mode`."""
    result = _TrackExportResult()
    vpk2patch_mod_dir = hd2_res.patch_file.parent if hd2_res.patch_file else None
    if vpk2patch_mod_dir is None:
        return result

    def _native() -> tuple[Path, Path | None, list[str]]:
        return _export_native_track(cfg, vpk2patch_mod_dir, out_dir, work_dir, preview_icon)

    def _ias() -> tuple[IasExportResult, str | None, list[str]]:
        return _export_ias_track(
            cfg, vpk2patch_mod_dir, out_dir, work_dir,
            jiggle_names, ias_custom_rig, preview_icon, model_folder,
            textured_materials=textured_materials,
        )

    def _take_native(payload: tuple[Path, Path | None, list[str]]) -> None:
        result.native_out_dir, result.native_zip_path, native_logs = payload
        hd2_res.logs.extend(native_logs)

    def _take_ias(payload: tuple[IasExportResult, str | None, list[str]]) -> None:
        result.ias_res, result.ias_preview_path, ias_warns = payload
        warnings.extend(ias_warns)

    if output_mode == "both":
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_nat = pool.submit(_native)
            fut_ias = pool.submit(_ias)
            try:
                _take_native(fut_nat.result())
            except Exception as exc:
                warnings.append(f"Native direct-replacement armor export failed: {exc}")
            try:
                _take_ias(fut_ias.result())
            except Exception as exc:
                warnings.append(f"IAS dual-package export failed: {exc}")
    elif output_mode == "native":
        try:
            _take_native(_native())
        except Exception as exc:
            warnings.append(f"Native direct-replacement armor export failed: {exc}")
    elif output_mode == "ias":
        try:
            _take_ias(_ias())
        except Exception as exc:
            warnings.append(f"IAS dual-package export failed: {exc}")
    return result


@dataclass
class _OutfitStage:
    """Result of stage 1 (outfit NIF loading)."""

    shapes: list[tuple[NifShape, str]] = field(default_factory=list)
    has_boots: bool = False
    diag_logs: list[str] = field(default_factory=list)


def _load_outfit_shapes(
    cfg: ProjectConfig,
    vfs: Mo2Vfs,
    skel: SkyrimSkeleton,
    outfit_bs: BodySlidePreset | None,
    tex_decoder: TextureDecoder,
    diff_cache: DiffCache,
    exc_shapes_low: list[str],
    morphed_sets_log: list[dict[str, Any]],
    loaded_nifs: list[NifFile],
) -> _OutfitStage:
    """Stage 1: load (and BodySlide-morph) every outfit NIF, dedupe coplanar overlays.

    Splits each NIF into cloth shapes and kept embedded-body shapes (slot 37 high-heel
    feet stay embedded so the arch is preserved), applies per-shape texture swaps and
    feathers armpit weight cliffs. Appends morph/texture notes to `morphed_sets_log`.
    """
    stage = _OutfitStage()
    outfit_parts = vfs.discover_outfit_nifs()
    outfit_ss_list = find_outfit_slidersets(Path(cfg.outfit.mod_dir), preferred_zaps=cfg.outfit.zap_sliders) if cfg.outfit.mod_dir else []
    ss_by_key: dict[str, SliderSetDef] = {}
    for ss in outfit_ss_list:
        ss_by_key[ss.output_file.lower()] = ss
        ss_by_key[Path(ss.source_file).stem.lower()] = ss

    for op in outfit_parts:
        nf: NifFile | None = None
        if outfit_bs is not None:
            matched_ss = ss_by_key.get(_strip_weight_suffix(op.label)) or ss_by_key.get(op.label.lower())
            if matched_ss is not None:
                nf_m, stats = build_morphed_sliderset(
                    matched_ss, outfit_bs, cfg.outfit.weight, vfs, diff_cache,
                    extra_zaps=cfg.outfit.zap_sliders,
                )
                if nf_m is not None:
                    nf = nf_m
                    morphed_sets_log.append({
                        "role": f"outfit:{op.label}",
                        "sliderset": matched_ss.name,
                        "preset": outfit_bs.name,
                        "weight": cfg.outfit.weight,
                        **stats,
                    })
        if nf is None:
            nf = read_nif(op.path)

        loaded_nifs.append(nf)
        part_non_skin, part_kept_skin = _split_outfit_part_shapes(
            cfg, nf, op.label, skel, exc_shapes_low, stage,
        )

        if part_non_skin:
            part_non_skin, dedup_logs = deduplicate_coplanar_overlays_and_glass_sheaths(part_non_skin)
            for dl in dedup_logs:
                stage.diag_logs.append(f"[{op.label}] {dl}")
            if part_non_skin:
                def _load_sheer_diff(rel_p: str) -> np.ndarray | None:
                    rp = vfs.resolve(rel_p)
                    if rp is None or not rp.is_file():
                        return None
                    try:
                        return tex_decoder.decode(rp, linear=False)
                    except Exception:
                        return None

                part_non_skin, sheer_logs = split_sheer_uniform_islands(part_non_skin, _load_sheer_diff)
                for sl in sheer_logs:
                    stage.diag_logs.append(f"[{op.label}] {sl}")
                part_non_skin, net_logs = extract_translucent_patterned_net_shells(part_non_skin, _load_sheer_diff)
                for nl in net_logs:
                    stage.diag_logs.append(f"[{op.label}] {nl}")

        for s in part_non_skin + part_kept_skin:
            if not is_body_skin_shape(s):
                n_sm = smooth_armpit_weight_cliffs(s, skel)
                if n_sm > 0:
                    stage.diag_logs.append(f"Smoothed torso<->arm armpit weight cliff on {op.label}:{s.name} ({n_sm} vertices)")
            swap_note = apply_outfit_texture_selection(s, op.label, cfg, vfs)
            if swap_note:
                morphed_sets_log.append({"role": f"texture:{op.label}", "note": swap_note})
            stage.shapes.append((s, f"outfit_{sanitize_mat_name(op.label)}"))
    return stage


def _split_outfit_part_shapes(
    cfg: ProjectConfig,
    nf: NifFile,
    part_label: str,
    skel: SkyrimSkeleton,
    exc_shapes_low: list[str],
    stage: _OutfitStage,
) -> tuple[list[NifShape], list[NifShape]]:
    """Split one outfit NIF into (cloth shapes, kept embedded-body shapes)."""
    part_non_skin: list[NifShape] = []
    part_kept_skin: list[NifShape] = []
    for s in nf.shapes:
        if any(ex in s.name.lower() for ex in exc_shapes_low):
            continue
        align_shape_to_skeleton(s, skel)
        # Detect boots / footwear (Skyrim BSDismember slot 37 = SBP_37_FEET)
        if 37 in s.body_partitions or any(k in part_label.lower() for k in ("boot", "shoe", "heel")):
            stage.has_boots = True
        if is_body_skin_shape(s):
            if any(k in s.name.lower() for k in ("vagina", "anus", "clit", "pussy")):
                continue
            if is_hand_skin_shape(s) and not cfg.body.include_hands:
                # The outfit is the only hand source in this build (`--no-hands`); keep it.
                part_non_skin.append(s)
                continue
            # Keep arched high-heel feet embedded inside boots (slot 37), deduplicate torso body!
            if 37 not in s.body_partitions and cfg.outfit.deduplicate_embedded_body and cfg.body.preset.lower() != "none":
                if is_hand_skin_shape(s):
                    stage.diag_logs.append(
                        f"[{part_label}] dropped embedded hand skin shape {s.name} "
                        f"({len(s.vertices)}v/{len(s.triangles)}t) — the base body supplies the hands"
                    )
                continue
            part_kept_skin.append(s)
        else:
            part_non_skin.append(s)
    return part_non_skin, part_kept_skin


def _load_body_shapes(
    cfg: ProjectConfig,
    vfs: Mo2Vfs,
    skel: SkyrimSkeleton,
    body_bs: BodySlidePreset | None,
    outfit_has_boots: bool,
    diff_cache: DiffCache,
    exc_shapes_low: list[str],
    morphed_sets_log: list[dict[str, Any]],
    loaded_nifs: list[NifFile],
) -> list[tuple[NifShape, str]]:
    """Stage 2: load the base body / hands / feet NIFs (BodySlide-morphed when a preset is active).

    Feet are skipped entirely when the outfit ships boots and `auto_hide_feet_for_boots` is on,
    so the bare foot never fights the boot mesh for the same space.
    """
    body_nifs = vfs.resolve_body_nifs()
    if cfg.body.auto_hide_feet_for_boots and outfit_has_boots:
        body_nifs.pop("feet", None)
    body_ss_map = (
        find_body_slidersets(
            cfg.body.preset, vfs, cfg.paths.erin_mod, cfg.paths.body_3ba_mod,
            cfg.body.include_hands,
            cfg.body.include_feet and not (cfg.body.auto_hide_feet_for_boots and outfit_has_boots),
        )
        if (body_bs is not None and cfg.body.preset.lower() != "none")
        else {}
    )
    custom_overrides = {
        "body": cfg.body.custom_body_nif,
        "hands": cfg.body.custom_hands_nif,
        "feet": cfg.body.custom_feet_nif,
    }
    body_shapes: list[tuple[NifShape, str]] = []
    roles_ordered = [r for r in ("body", "hands", "feet") if r in body_nifs or r in body_ss_map]
    for role in roles_ordered:
        if role == "feet" and cfg.body.auto_hide_feet_for_boots and outfit_has_boots:
            continue
        nf = None
        if body_bs is not None and not custom_overrides.get(role) and role in body_ss_map:
            ss = body_ss_map[role]
            nf_m, stats = build_morphed_sliderset(ss, body_bs, cfg.body.weight, vfs, diff_cache)
            if nf_m is not None:
                nf = nf_m
                morphed_sets_log.append({
                    "role": f"body:{role}",
                    "sliderset": ss.name,
                    "preset": body_bs.name,
                    "weight": cfg.body.weight,
                    **stats,
                })
        if nf is None and role in body_nifs:
            nf = read_nif(body_nifs[role])
        if nf is None:
            continue
        loaded_nifs.append(nf)
        for s in nf.shapes:
            if any(k in s.name.lower() for k in ("vagina", "anus", "clit", "pussy")):
                continue
            if any(ex in s.name.lower() for ex in exc_shapes_low):
                continue
            align_shape_to_skeleton(s, skel)
            body_shapes.append((s, f"body_{role}"))
    return body_shapes


def _compile_all_materials(
    cfg: ProjectConfig,
    vfs: Mo2Vfs,
    tex_cache: Path,
    tex_decoder: TextureDecoder,
    facetint_path: Path | None,
    head_shapes: list[tuple[NifShape, str]],
    body_shapes: list[tuple[NifShape, str]],
    outfit_shapes: list[tuple[NifShape, str]],
) -> tuple[str, list[CompiledMaterial], list[tuple[NifShape, str, bool]]]:
    """Compile every shape's DDS material set (VTF + VMT).

    Returns `(model_folder, compiled_materials, all_tagged_shapes)` where each tagged shape is
    `(shape, material_name, is_toggleable)`.
    """
    model_folder = sanitize_mat_name(cfg.name)
    mat_compiler = MaterialCompiler(
        cfg=cfg,
        vfs=vfs,
        model_folder=model_folder,
        cache_dir=tex_cache,
        facetint_path=facetint_path,
        skin_tone_lift=None,
        use_erin_skin=False,
        decoder=tex_decoder,
    )

    toggle_tokens = [t.lower() for t in cfg.outfit.toggleable_parts]
    all_tagged_shapes: list[tuple[NifShape, str, bool]] = []
    compiled_materials: list[CompiledMaterial] = []
    seen_compiled_names: set[str] = set()

    compile_items: list[tuple[NifShape, str, bool]] = []
    for s, role in body_shapes + head_shapes + outfit_shapes:
        if len(s.triangles) == 0 or len(s.vertices) == 0:
            continue
        is_tog = any(tok in s.name.lower() or tok in role.lower() for tok in toggle_tokens)
        compile_items.append((s, role, is_tog))

    mat_compiler.predecode_shapes([s for s, _, _ in compile_items])

    for s, role, is_tog in compile_items:
        cm = mat_compiler.compile_shape_material(s, role, dedup_extra=is_tog)
        if cm.name not in seen_compiled_names:
            seen_compiled_names.add(cm.name)
            compiled_materials.append(cm)
        is_tog_final = is_tog or any(tok in cm.name.lower() for tok in toggle_tokens)
        all_tagged_shapes.append((s, cm.name, is_tog_final))

    if not all_tagged_shapes:
        raise RuntimeError("No geometry shapes found to convert! Check outfit.mod_dir, body.preset, and head.chargen_nif.")
    return model_folder, compiled_materials, all_tagged_shapes


def run_pipeline(cfg: ProjectConfig) -> BuildReport:
    """Dispatch conversion to Route 1 (VRChat) or Route 2 (HD2 Base Mod).

    - Route 1A (`body.preset = "vrc_ias_pack"` + `body.vrc_fbx`): VRChat FBX -> IAS pack body -> Route 2 outfit fitting.
    - Route 1B (`body.preset = "vrc_fbx"` + `body.vrc_fbx`): VRChat FBX standalone export (supports VRC outfits & lilToon).
    - Route 2  (`body.preset = "hd2_mod"` + `body.base_hd2_mod`): existing HD2 character mod base + Skyrim outfit fitting.
    """
    preset_low = (cfg.body.preset or "").strip().lower()

    if preset_low == "vrc_fbx":
        if not cfg.body.vrc_fbx.strip():
            raise ValueError("Route 1B (`vrc_fbx`) requires `body.vrc_fbx` to be set to a VRChat FBX/archive path.")
        from .vrc_pipeline import run_vrc_fbx_pipeline
        return run_vrc_fbx_pipeline(cfg)

    if preset_low == "vrc_ias_pack":
        if not cfg.body.vrc_fbx.strip():
            raise ValueError("Route 1A (`vrc_ias_pack`) requires `body.vrc_fbx` to be set to a VRChat FBX/archive path.")
        from .vrc_ias_pack import run_vrc_ias_base_pipeline, run_vrc_ias_pack_pipeline

        if getattr(cfg.body, "vrc_base_only", False):
            return run_vrc_ias_base_pipeline(cfg)
        return run_vrc_ias_pack_pipeline(cfg)

    if preset_low == "hd2_mod":
        if not cfg.body.base_hd2_mod.strip():
            raise ValueError(
                "Route 2 (`hd2_mod`) requires `body.base_hd2_mod` to be set "
                "(existing HD2 character mod name, substring, or directory path; run `list-hd2-mods` to inspect)."
            )
        from .hd2_base_mod import run_hd2_base_mod_pipeline
        return run_hd2_base_mod_pipeline(cfg)

    raise ValueError(
        f"Unsupported body.preset {cfg.body.preset!r}. The standalone Skyrim Erin/3BA body route has been removed. "
        "Use Route 1 (`vrc_ias_pack` / `vrc_fbx` with `body.vrc_fbx`) or Route 2 (`hd2_mod` with `body.base_hd2_mod`)."
    )
