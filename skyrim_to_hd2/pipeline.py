"""End-to-end Skyrim Outfit + Erin/3BA Body + CharGen Head -> HD2 VPK / Patch pipeline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any
import numpy as np

from .body_cull import (
    align_head_to_body_neck,
    cull_hidden_body_triangles,
    deduplicate_coplanar_overlays_and_glass_sheaths,
    extract_translucent_patterned_net_shells,
    is_body_skin_shape,
    is_eye_overlay_or_helper_head_shape,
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
    import_sources_to_library,
    lift_patch_sole_to_ground,
    relax_patch_shoulder_hump,
    resolve_import_sources,
    run_vpk2patch,
)
from .ias_exporter import (
    IasExportResult,
    PatchEntryPayload,
    TYPE_UNIT,
    _load_ias_source_table_63,
    export_ias_dual_packages,
    export_native_armor_patch,
    parse_patch_toc,
    write_patch_triad,
)
from .ias_rig import IasCustomRigData, build_ias_custom_skeleton_and_shapes, extract_ias_unique_slot_meshes
from .jslot_head import (
    apply_skin_weighted_head_scale,
    extract_jslot_head_scale,
    extract_jslot_skin_tone,
    load_head_from_jslot,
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
from .nif_reader import NifFile, NifShape, read_nif
from .preview import render_hd2_units_preview_sheet, render_source_preview_sheet
from .selector import apply_outfit_texture_selection
from .skeleton import SkyrimSkeleton, align_shape_to_skeleton, build_source_rig_and_retarget, smooth_armpit_weight_cliffs
from .source_writer import compile_source_model, write_vpk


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
    if cfg.head.jslot:
        jp = Path(cfg.head.jslot)
        if jp.is_file():
            try:
                jdata = json.loads(jp.read_text(encoding="utf-8-sig"))
                head_info = {
                    "kind": "jslot",
                    "jslot": str(jp),
                    "head_parts": len(jdata.get("headParts") or []),
                    "sculpt_blocks": len((jdata.get("morphs") or {}).get("sculpt") or []),
                    "tint_layers": len(jdata.get("tintInfo") or []),
                    "hair_override_jslot": cfg.head.hair_override_jslot or None,
                    "head_scale": cfg.head.head_scale,
                }
            except Exception as exc:
                head_info = {"kind": "jslot", "jslot": str(jp), "error": str(exc)}
        else:
            head_info = {"kind": "jslot", "jslot": str(jp), "exists": False}
    elif cfg.head.chargen_nif and Path(cfg.head.chargen_nif).is_file():
        hnf = read_nif(cfg.head.chargen_nif)
        ft = cfg.head.chargen_facetint_dds or str(Path(cfg.head.chargen_nif).with_suffix(".dds"))
        head_info = {
            "kind": "chargen_nif",
            "nif": str(Path(cfg.head.chargen_nif)),
            "facetint_dds": ft if Path(ft).is_file() else None,
            "shapes": [
                {
                    "name": s.name,
                    "verts": len(s.vertices),
                    "tris": len(s.triangles),
                    "diffuse": s.shader.diffuse_path,
                    "skipped_overlay": is_eye_overlay_or_helper_head_shape(s),
                }
                for s in hnf.shapes
            ],
        }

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
) -> str | None:
    """Render the post-`vpk2patch` multi-view sheet; returns its path (or None)."""
    if not hd2_res.patch_file:
        return None
    unit_meshes = extract_hd2_patch_unit_meshes(cfg, hd2_res.patch_file)
    if not unit_meshes:
        return None
    hd2_prev = out_dir / f"{model_folder}_preview_hd2.png"
    render_hd2_units_preview_sheet(
        unit_meshes=unit_meshes,
        output_path=hd2_prev,
        panel_size=max(360, min(cfg.preview.width, 720)),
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
) -> tuple[IasExportResult, str | None, list[str]]:
    """Export the IAS dual package and render its preview sheet."""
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
            ias_meshes = extract_ias_unique_slot_meshes(t_res.ias_patch_dir, t_res.published_units)
            if ias_meshes:
                ias_prev = out_dir / f"{model_folder}_preview_ias.png"
                render_hd2_units_preview_sheet(
                    unit_meshes=ias_meshes,
                    output_path=ias_prev,
                    panel_size=max(360, min(cfg.preview.width, 720)),
                )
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


@dataclass
class _HeadStage:
    """Result of stage 3 (head loading + head scale)."""

    shapes: list[tuple[NifShape, str]] = field(default_factory=list)
    nifs: list[NifFile] = field(default_factory=list)
    facetint_path: Path | None = None
    diag_logs: list[str] = field(default_factory=list)


def _load_head_shapes(
    cfg: ProjectConfig,
    vfs: Mo2Vfs,
    skel: SkyrimSkeleton,
    exc_shapes_low: list[str],
    loaded_nifs: list[NifFile],
    work_dir: Path,
    warnings: list[str],
) -> _HeadStage:
    """Stage 3: load the head from a RaceMenu `.jslot` or a CharGen `.nif`, plus extra head NIFs."""
    stage = _HeadStage()
    bsa_cache_dir = work_dir / "_bsa_cache"

    if cfg.head.jslot:
        j_nifs, j_shapes, j_logs = load_head_from_jslot(cfg.head.jslot, cfg, vfs, bsa_cache_dir)
        loaded_nifs.extend(j_nifs)
        stage.nifs.extend(j_nifs)
        for s, role_pref in j_shapes:
            if cfg.head.skip_eye_overlay and is_eye_overlay_or_helper_head_shape(s):
                continue
            if any(ex in s.name.lower() for ex in exc_shapes_low):
                continue
            align_shape_to_skeleton(s, skel)
            stage.shapes.append((s, role_pref))
        for jl in j_logs:
            if "missing" in jl.lower():
                warnings.append(jl)
        # Keep jslot logs for build_report
        stage.diag_logs = list(j_logs)
    elif cfg.head.chargen_nif:
        hp = Path(cfg.head.chargen_nif)
        if not hp.is_file():
            raise FileNotFoundError(f"CharGen head NIF not found: {hp}")
        if cfg.head.chargen_facetint_dds and Path(cfg.head.chargen_facetint_dds).is_file():
            stage.facetint_path = Path(cfg.head.chargen_facetint_dds)
        else:
            sib = hp.with_suffix(".dds")
            if sib.is_file():
                stage.facetint_path = sib
        hnf = read_nif(hp)
        loaded_nifs.append(hnf)
        stage.nifs.append(hnf)
        for s in hnf.shapes:
            if cfg.head.skip_eye_overlay and is_eye_overlay_or_helper_head_shape(s):
                continue
            if cfg.head.skip_mouth_interior and "mouth" in s.name.lower():
                continue
            if any(ex in s.name.lower() for ex in exc_shapes_low):
                continue
            align_shape_to_skeleton(s, skel)
            stage.shapes.append((s, "head"))

    for extra_p in cfg.head.extra_head_nifs:
        ep = Path(extra_p)
        if not ep.is_file():
            resolved = vfs.resolve(extra_p)
            ep = resolved if resolved else ep
        if ep.is_file():
            enf = read_nif(ep)
            loaded_nifs.append(enf)
            stage.nifs.append(enf)
            for s in enf.shapes:
                align_shape_to_skeleton(s, skel)
                stage.shapes.append((s, f"head_{sanitize_mat_name(ep.stem)}"))

    _apply_head_scale(cfg, skel, stage.shapes, stage.nifs, stage.diag_logs)
    return stage


def _apply_head_scale(
    cfg: ProjectConfig,
    skel: SkyrimSkeleton,
    head_shapes: list[tuple[NifShape, str]],
    head_nifs: list[NifFile],
    diag_logs: list[str],
) -> None:
    """Scale the head around the `NPC Head [Head]` pivot with skin weights so the neck ring stays locked.

    Head/hair SMP extra bone origins are scaled around the same pivot so jiggle chains stay
    aligned with the hair.
    """
    jslot_hscale = extract_jslot_head_scale(cfg.head.jslot) if cfg.head.jslot else 1.0
    eff_head_scale = float(cfg.head.head_scale) * float(jslot_hscale)
    if abs(eff_head_scale - 1.0) <= 1e-4 or not head_shapes:
        return
    hpiv = skel.pos("NPC Head [Head]")
    if hpiv is None:
        return
    apply_skin_weighted_head_scale([s for s, _ in head_shapes], hpiv, eff_head_scale)
    non_head_b = ("spine", "clavicle", "pelvis", "com", "root", "neck", "breast", "butt", "thigh", "calf")
    for hnf_item in head_nifs:
        for node in hnf_item.nodes.values():
            if not node.name or skel.pos(node.name) is not None:
                continue
            if any(tok in node.name.lower() for tok in non_head_b) and "head" not in node.name.lower():
                continue
            pos3 = node.world_matrix[:3, 3]
            if float(pos3[2]) > float(hpiv[2]) - 15.0:
                node.world_matrix = node.world_matrix.copy()
                node.world_matrix[:3, 3] = hpiv + (pos3 - hpiv) * eff_head_scale
    if cfg.head.jslot and abs(jslot_hscale - 1.0) > 1e-4:
        diag_logs.append(f"jslot applied skin-weighted NPC Head scale={jslot_hscale:.3f} (effective={eff_head_scale:.3f})")


def _align_neck_seam(
    cfg: ProjectConfig,
    head_shapes: list[tuple[NifShape, str]],
    body_shapes: list[tuple[NifShape, str]],
) -> np.ndarray:
    """Shift the head so its neck ring welds onto the body neck ring; returns the applied delta."""
    if not (cfg.head.align_neck_seam and head_shapes and body_shapes):
        return np.zeros(3, dtype=np.float64)
    return align_head_to_body_neck(
        [s for s, _ in head_shapes],
        [s for s, _ in body_shapes],
    )


def _cull_hidden_body_shapes(
    cfg: ProjectConfig,
    body_shapes: list[tuple[NifShape, str]],
    outfit_shapes: list[tuple[NifShape, str]],
) -> tuple[list[tuple[NifShape, str]], int]:
    """Stage 4: drop body skin triangles fully hidden behind opaque outfit cloth (never hands/feet)."""
    if not (cfg.body.cull_hidden_triangles and body_shapes and outfit_shapes):
        return body_shapes, 0
    cloth_only = [s for s, _ in outfit_shapes]
    culled_total = 0
    culled_body_shapes: list[tuple[NifShape, str]] = []
    for s, role in body_shapes:
        if role in ("body_hands", "body_feet"):
            culled_body_shapes.append((s, role))
            continue
        s_out, n_rem = cull_hidden_body_triangles(s, cloth_only, margin=cfg.body.cull_margin)
        culled_total += n_rem
        if len(s_out.triangles) > 0:
            culled_body_shapes.append((s_out, role))
    return culled_body_shapes, culled_total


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
    """Stage 5: compile every shape's DDS material set (VTF + VMT).

    Returns `(model_folder, compiled_materials, all_tagged_shapes)` where each tagged shape is
    `(shape, material_name, is_toggleable)`.
    """
    model_folder = sanitize_mat_name(cfg.name)
    skin_tone_lift = extract_jslot_skin_tone(cfg.head.jslot) if cfg.head.jslot else None
    has_erin_head = any("erin" in s.name.lower() or "erin" in (s.shader.diffuse_path or "").lower() for s, _ in head_shapes)
    mat_compiler = MaterialCompiler(
        cfg=cfg,
        vfs=vfs,
        model_folder=model_folder,
        cache_dir=tex_cache,
        facetint_path=facetint_path,
        skin_tone_lift=skin_tone_lift,
        use_erin_skin=(cfg.body.preset.lower() == "erin" or has_erin_head),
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


def _build_rig_and_vpk(
    cfg: ProjectConfig,
    skel: SkyrimSkeleton,
    loaded_nifs: list[NifFile],
    all_tagged_shapes: list[tuple[NifShape, str, bool]],
    compiled_materials: list[CompiledMaterial],
    out_dir: Path,
    work_dir: Path,
    model_folder: str,
) -> tuple[list[Any], list[Any], dict[str, Any], dict[str, Any], Path]:
    """Stages 6-7: repose A-pose -> ValveBiped T-pose, then compile MDL/VVD/VTX + VMT/VTF into a VPK."""
    extra_world, extra_parents = _collect_extra_bone_hierarchy(loaded_nifs)
    bones, retargeted_parts, _bone_map = build_source_rig_and_retarget(
        shapes=all_tagged_shapes,
        skel=skel,
        cfg=cfg.rig,
        extra_bone_world=extra_world,
        extra_bone_parents=extra_parents,
    )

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

    vpk_path = (work_dir if cfg.hd2.package_as_zip and not cfg.hd2.keep_unpacked else out_dir) / f"{model_folder}.vpk"
    write_vpk(vpk_path, vpk_files)
    return bones, retargeted_parts, extra_world, extra_parents, vpk_path


def run_pipeline(cfg: ProjectConfig) -> BuildReport:
    """Execute full Skyrim -> BodySlide Morph -> Source VPK -> HD2 vpk2patch (+ previews) pipeline,
    or the Blender + HD2SDK-CommunityEdition existing-HD2-mod body extraction + Skyrim outfit pipeline
    when `cfg.body.base_hd2_mod` is configured.
    """
    if cfg.body.preset.lower() == "hd2_mod" and cfg.body.base_hd2_mod.strip():
        from .hd2_base_mod import run_hd2_base_mod_pipeline
        return run_hd2_base_mod_pipeline(cfg)

    out_dir = Path(cfg.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir if cfg.hd2.keep_unpacked else (out_dir / "_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    tex_cache = work_dir / "_tex_cache"
    warnings: list[str] = []

    vfs = Mo2Vfs(cfg)
    skel_path = vfs.resolve_skeleton()
    skel = SkyrimSkeleton.load(skel_path)
    diff_cache = DiffCache()
    shared_tex_decoder = TextureDecoder(cfg.paths.texconv, tex_cache)

    # Resolve BodySlide presets (default: "Vanta Luxe")
    body_bs: BodySlidePreset | None = resolve_preset(cfg.body.bodyslide_preset, vfs)
    if cfg.body.bodyslide_preset and cfg.body.bodyslide_preset.lower() not in ("none", "off", "false") and body_bs is None:
        warnings.append(f"BodySlide preset {cfg.body.bodyslide_preset!r} not found in MO2; falling back to unmorphed NIFs.")

    outfit_bs_spec = cfg.outfit.bodyslide_preset if cfg.outfit.bodyslide_preset else cfg.body.bodyslide_preset
    outfit_bs: BodySlidePreset | None = resolve_preset(outfit_bs_spec, vfs)
    if outfit_bs_spec and outfit_bs_spec.lower() not in ("none", "off", "false") and outfit_bs is None and outfit_bs_spec != cfg.body.bodyslide_preset:
        warnings.append(f"Outfit BodySlide preset {outfit_bs_spec!r} not found in MO2; falling back to unmorphed outfit NIFs.")

    morphed_sets_log: list[dict[str, Any]] = []
    loaded_nifs: list[NifFile] = []

    exc_shapes_low = [x.lower() for x in cfg.outfit.exclude_shapes]

    # ── 1. Load Outfit NIFs (with live BodySlide morphing when preset active!) ──
    outfit_stage = _load_outfit_shapes(
        cfg, vfs, skel, outfit_bs, shared_tex_decoder, diff_cache,
        exc_shapes_low, morphed_sets_log, loaded_nifs,
    )
    outfit_shapes = outfit_stage.shapes
    outfit_has_boots = outfit_stage.has_boots
    armpit_diag_logs = outfit_stage.diag_logs

    # ── 2. Load Body NIFs (3BA or Erin, morphed with BodySlide preset!) ──
    body_shapes = _load_body_shapes(
        cfg, vfs, skel, body_bs, outfit_has_boots, diff_cache,
        exc_shapes_low, morphed_sets_log, loaded_nifs,
    )

    # ── 3. Load Head from RaceMenu `.jslot` OR CharGen `.nif` (+ optional extra ears/tail/hair) ──
    head_stage = _load_head_shapes(cfg, vfs, skel, exc_shapes_low, loaded_nifs, work_dir, warnings)
    head_shapes = head_stage.shapes
    facetint_path = head_stage.facetint_path
    jslot_diag_logs = head_stage.diag_logs

    # Align head neck seam cleanly onto body neck seam
    neck_delta = _align_neck_seam(cfg, head_shapes, body_shapes)

    # ── 4. Cull hidden body skin triangles covered by opaque outfit (never cull hands/feet!) ──
    body_shapes, culled_total = _cull_hidden_body_shapes(cfg, body_shapes, outfit_shapes)

    # ── 5. Compile Materials (DDS -> VTF + VMT) ──────────────────────────
    model_folder, compiled_materials, all_tagged_shapes = _compile_all_materials(
        cfg, vfs, tex_cache, shared_tex_decoder, facetint_path,
        head_shapes, body_shapes, outfit_shapes,
    )

    # ── 6 & 7. Repose Skyrim A-pose -> ValveBiped T-pose, then compile MDL/VVD/VTX -> VPK ──
    bones, retargeted_parts, extra_world, extra_parents, vpk_path = _build_rig_and_vpk(
        cfg, skel, loaded_nifs, all_tagged_shapes, compiled_materials,
        out_dir, work_dir, model_folder,
    )

    # ── 8 & 9a. Overlap Source preview + IAS custom skeleton with external vpk2patch subprocess
    source_preview_path: str | None = None
    hd2_res: Hd2RunResult | None = None
    ias_res: IasExportResult | None = None
    ias_custom_rig: IasCustomRigData | None = None
    hd2_preview_path: str | None = None
    ias_preview_path: str | None = None
    native_out_dir: Path | None = None
    native_zip_path: Path | None = None
    output_mode = (cfg.hd2.output_mode or "both").lower()

    def _build_source_prev() -> str | None:
        if cfg.preview.enabled and cfg.preview.render_source_pose:
            prev_file = out_dir / f"{model_folder}_preview_source.png"
            render_source_preview_sheet(
                parts=retargeted_parts,
                materials=compiled_materials,
                bones=bones,
                output_path=prev_file,
                panel_size=max(360, min(cfg.preview.width, 720)),
            )
            return str(prev_file)
        return None

    def _build_ias_rig() -> IasCustomRigData | None:
        src_block_63, src_names_63, _ = _load_ias_source_table_63(cfg)
        return build_ias_custom_skeleton_and_shapes(
            cfg=cfg,
            shapes=all_tagged_shapes,
            skel=skel,
            extra_bone_world=extra_world,
            extra_bone_parents=extra_parents,
            source_block_63=src_block_63,
            source_names_63=src_names_63,
        )

    want_ias_rig = bool(cfg.hd2.run_vpk2patch and output_mode in ("both", "ias") and cfg.rig.ias_custom_skeleton)
    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_prev = pool.submit(_build_source_prev)
        fut_rig = pool.submit(_build_ias_rig) if want_ias_rig else None
        fut_vpk = pool.submit(run_vpk2patch, cfg, vpk_path, work_dir, skip_import=True) if cfg.hd2.run_vpk2patch else None

        source_preview_path = fut_prev.result()
        if fut_rig is not None:
            try:
                ias_custom_rig = fut_rig.result()
            except Exception as exc:
                warnings.append(f"IAS custom skeleton build failed, falling back to vpk2patch skeleton: {exc}")
                ias_custom_rig = None
        if fut_vpk is not None:
            hd2_res = fut_vpk.result()

    if hd2_res is not None:
        if not hd2_res.ok:
            warnings.append("hd2mod.exe vpk2patch reported an error; inspect hd2_logs in build_report.json.")
        else:
            _activate_emissive_and_translucent_materials(cfg, hd2_res, compiled_materials, work_dir, warnings)
            _postprocess_patch_geometry(cfg, hd2_res)

            if cfg.preview.enabled and cfg.preview.render_hd2_post_retarget and hd2_res.patch_file:
                try:
                    hd2_preview_path = _render_hd2_post_retarget_preview(cfg, hd2_res, out_dir, model_folder)
                except Exception as exc:
                    warnings.append(f"Post-vpk2patch preview render skipped: {exc}")

            preview_icon = Path(source_preview_path) if source_preview_path else (Path(hd2_preview_path) if hd2_preview_path else None)
            exports = _export_tracks(
                cfg,
                hd2_res,
                out_dir=out_dir,
                work_dir=work_dir,
                output_mode=output_mode,
                jiggle_names=[b.name for b in bones if b.is_jiggle],
                ias_custom_rig=ias_custom_rig,
                preview_icon=preview_icon,
                model_folder=model_folder,
                warnings=warnings,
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

    import_result: dict[str, Any] | None = None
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

    # ── 10. Save Build Report ────────────────────────────────────────────
    all_hd2_logs = list(armpit_diag_logs) + list(jslot_diag_logs) + list(hd2_res.logs if hd2_res else [])
    if ias_res:
        all_hd2_logs.extend(ias_res.logs)

    report = BuildReport(
        name=cfg.name,
        output_dir=str(out_dir),
        vpk_path=str(vpk_path),
        source_preview_path=source_preview_path,
        hd2_preview_path=hd2_preview_path,
        ias_preview_path=ias_preview_path,
        ias_custom_skeleton=(ias_custom_rig is not None),
        output_mode=output_mode,
        native_patch_dir=str(native_out_dir) if native_out_dir else (str(hd2_res.patch_file.parent) if (hd2_res and hd2_res.patch_file and output_mode in ("both", "native")) else None),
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
        bodyslide_preset_body=body_bs.name if body_bs else None,
        bodyslide_preset_outfit=outfit_bs.name if outfit_bs else None,
        bodyslide_morphed_sets=morphed_sets_log,
        total_vertices=sum(len(p.vertices) for p in retargeted_parts),
        total_triangles=sum(len(p.triangles) for p in retargeted_parts),
        bone_count=len(bones),
        jiggle_bone_count=sum(1 for b in bones if b.is_jiggle),
        culled_body_triangles=culled_total,
        neck_align_delta=[round(float(x), 3) for x in neck_delta],
        parts=[
            {
                "name": p.name,
                "material": p.material_key,
                "vertices": len(p.vertices),
                "triangles": len(p.triangles),
                "toggleable": p.toggleable,
            }
            for p in retargeted_parts
        ],
        materials=[
            {
                "name": m.name,
                "textures": sorted(m.textures.keys()),
                "diagnostics": m.diagnostics,
            }
            for m in compiled_materials
        ],
        hd2_logs=all_hd2_logs,
        import_result=import_result,
        package_compression=compression_results,
        warnings=warnings,
    )

    report_path = out_dir / "build_report.json"
    report_path.write_text(json.dumps(report.__dict__, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
