"""CLI entry point for SkyrimToHD2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .bodyslide import discover_all_presets
from .config import ProjectConfig
from .hd2_anim import (
    TYPE_ANIMATION,
    TYPE_BONES,
    StingrayAnimation,
    animation_bone_count,
    bones_bone_count,
    extract_vanilla_animation,
    remap_animation,
    repack_patch,
    scan_animation_patches,
    validate_animation,
)
from .hd2_base_mod import discover_hd2_base_mods
from .ias_exporter import list_ias_armors
from .mo2 import Mo2Vfs, discover_jslot_presets, discover_outfit_mods
from .native_shader_mat import build_translucent_prerequisite_zip, game_build_fingerprint
from .pipeline import inspect_project, run_pipeline
from .selector import run_interactive_selector, scan_outfit_catalog
from .wizard import run_interactive_wizard


def _add_pipeline_args(p: argparse.ArgumentParser, *, is_init: bool = False) -> None:
    """Register full step-by-step pipeline configuration flags on a subparser."""
    # Step 1: Body & Base HD2 Mod
    p.add_argument(
        "--body",
        choices=["3ba", "erin", "hd2_mod", "none"],
        default="hd2_mod" if is_init else "",
        help="Base body mesh preset (hd2_mod / 3ba / erin / none)",
    )
    p.add_argument("--base-hd2-mod", default="", help="Existing HD2 character mod name/substring/path for hd2_mod route")
    p.add_argument("--base-hd2-material-mod", default="", help="Optional explicit -材质包 / -material pack path or name")
    p.add_argument("--surface-fit-strength", type=float, default=None, help="Blender cage fitting strength (0.0..1.5)")
    p.add_argument("--clearance-mm", type=float, default=None, help="Minimum skin anti-clipping clearance in mm (default: 3.2)")
    p.add_argument("--no-hands", dest="include_hands", action="store_const", const=False, default=None, help="Exclude base hands mesh")
    p.add_argument("--no-feet", dest="include_feet", action="store_const", const=False, default=None, help="Exclude base feet mesh")
    p.add_argument("--no-auto-hide-feet", dest="auto_hide_feet_for_boots", action="store_const", const=False, default=None, help="Keep flat femalefeet even when boots are present")
    p.add_argument("--cull-hidden-body", dest="cull_hidden_triangles", action="store_const", const=True, default=None, help="Enable hidden body triangle culling")
    p.add_argument("--no-cull-hidden-body", dest="cull_hidden_triangles", action="store_const", const=False, default=None, help="Disable hidden body triangle culling")

    # Step 2: BodySlide & Weight
    p.add_argument(
        "--bodyslide-preset",
        default="Milltina Lune Eclipse" if is_init else "",
        help="BodySlide shape preset name or .xml path (default: 'Milltina Lune Eclipse'; 'none' to disable)",
    )
    p.add_argument("--outfit-bodyslide-preset", default="", help="Optional separate BodySlide preset for outfit only")
    p.add_argument(
        "--weight",
        default="100" if is_init else "",
        help="Character weight: 100 (or 1, big), 0 (small), or 0..100 continuous interpolation",
    )

    # Step 3: Head, Hair & Eyes
    p.add_argument("--head-jslot", default="", help="RaceMenu .jslot preset path (e.g. my_preset.jslot)")
    p.add_argument("--hair-override-jslot", default="", help="Optional .jslot path to transplant hair & hairColor")
    p.add_argument("--eye-texture", default="", help="Optional DDS path to override eye iris texture")
    p.add_argument("--head-nif", default="", help="RaceMenu CharGen exported .nif path")
    p.add_argument("--head-facetint", default="", help="Optional CharGen facetint .dds path")
    p.add_argument("--head-scale", type=float, default=None, help="Head scale factor around NPC Head [Head]")
    p.add_argument("--skip-mouth", dest="skip_mouth_interior", action="store_const", const=True, default=None, help="Skip mouth/teeth interior meshes")
    p.add_argument("--keep-mouth", dest="skip_mouth_interior", action="store_const", const=False, default=None, help="Keep mouth/teeth interior meshes")
    p.add_argument("--keep-eye-overlay", dest="skip_eye_overlay", action="store_const", const=False, default=None, help="Keep eye cornea/wet overlay shells")
    p.add_argument("--no-neck-align", dest="align_neck_seam", action="store_const", const=False, default=None, help="Disable 360-degree neck seam welding")
    p.add_argument("--extra-head-nif", action="append", default=None, help="Extra head accessory NIF (ears/tail/hair; repeatable)")

    # Step 4: Outfit Mod, Parts & Colors
    p.add_argument("--outfit-mod", default="", help="MO2 outfit mod directory path")
    p.add_argument("--color-variant", default="", help="Outfit global color/ESP variant (e.g. BrownBlackRed, BlackLatex)")
    p.add_argument("--include-nifs", nargs="+", default=None, help="Include only matching outfit NIF substrings/paths")
    p.add_argument("--exclude-nifs", nargs="+", default=None, help="Exclude matching outfit NIF substrings/labels")
    p.add_argument("--exclude-shapes", nargs="+", default=None, help="Exclude matching NIF shape name substrings")
    p.add_argument("--no-dedup-body", dest="deduplicate_embedded_body", action="store_const", const=False, default=None, help="Keep embedded body shapes inside outfit NIFs")
    p.add_argument(
        "--toggleable-parts",
        nargs="+",
        default=None,
        help="Part/shape substrings exported as toggleable bodygroups and, for IAS packages, as in-game "
             "hd2free_*.difference.ini switches (one two-state switch per equipment slot)",
    )
    p.add_argument("--texture-override", action="append", default=None, metavar="PART=TEX", help="Per-part override: PART=DDS_PATH or PART=esp:ARMA_EDID (repeatable)")

    # Step 5: Rig, Posture & Physics
    p.add_argument("--no-ias-custom-skeleton", dest="ias_custom_skeleton", action="store_const", const=False, default=None, help="Use vanilla male skeleton proportions for IAS")
    p.add_argument("--ias-custom-skeleton", dest="ias_custom_skeleton", action="store_const", const=True, default=None, help="Enable true Skyrim female skeleton for IAS")
    p.add_argument("--ias-posture", type=float, default=None, help="IAS feminine posture strength (0.0..1.5, default: 1.0)")
    p.add_argument("--ias-scale", type=float, default=None, help="IAS custom skeleton metric scale multiplier (default: 1.0)")
    p.add_argument("--no-twist-bones", dest="ias_preserve_twist_bones", action="store_const", const=False, default=None, help="Disable Twist bone mapping in IAS")
    p.add_argument("--no-jiggle", dest="export_jigglebones", action="store_const", const=False, default=None, help="Disable physics/jiggle bones")
    p.add_argument("--no-breast-butt-physics", dest="ias_breast_butt_physics", action="store_const", const=False, default=None, help="Disable breast/butt spring physics in IAS")
    p.add_argument("--no-body-colliders", dest="ias_body_colliders", action="store_const", const=False, default=None, help="Disable spherical body colliders in IAS")
    p.add_argument("--no-dqs", dest="use_dqs", action="store_const", const=False, default=None, help="Disable Dual Quaternion Skinning repose")
    p.add_argument("--jiggle-max-bones", type=int, default=None, help="Max extra jiggle bones (default: 48)")
    p.add_argument("--jiggle-stiffness", type=float, default=None, help="Physics spring stiffness (default: 180.0)")
    p.add_argument("--jiggle-damping", type=float, default=None, help="Physics spring damping (default: 12.0)")
    p.add_argument("--jiggle-pitch-limit", type=float, default=None, help="Physics pitch angle limit in degrees")
    p.add_argument("--jiggle-yaw-limit", type=float, default=None, help="Physics yaw angle limit in degrees")

    # Step 6: Materials & Textures
    p.add_argument("--max-texture-size", type=int, default=None, help="Max texture dimension (e.g. 1024, 2048, 4096)")
    p.add_argument("--no-convert-msn", dest="convert_msn_to_tsn", action="store_const", const=False, default=None, help="Do not convert _msn.dds to tangent normal map")
    p.add_argument("--no-normal-maps", dest="include_normal_maps", action="store_const", const=False, default=None, help="Skip clothing normal maps")
    p.add_argument("--flip-normal-green", dest="flip_normal_green", action="store_const", const=True, default=None, help="Flip normal map green channel Y")
    p.add_argument("--no-alpha-dither", dest="semi_transparent_dither", action="store_const", const=False, default=None, help="Disable alpha_test dithering for translucent parts")
    p.add_argument("--alpha-test-threshold", type=float, default=None, help="Alpha test threshold (default: 0.45)")
    p.add_argument("--no-native-latex", dest="native_translucent_latex", action="store_const", const=False, default=None, help="Fallback to legacy WBOIT translucent.material instead of native DXBC latex")
    p.add_argument("--no-anim-emissive", dest="native_animated_emissive", action="store_const", const=False, default=None, help="Fallback to static emissive instead of native animated emissive shaders")
    p.add_argument("--emissive-gain", type=float, default=None, help="Global multiplier on computed emissive intensity (default 1.0; lower it when the game brightens emissive)")
    p.add_argument("--emissive-gain-uniform", type=float, default=None, help="Extra multiplier for whole-surface self-illum (no glow mask); 0 keeps the surface unlit")
    p.add_argument("--emissive-toc-intensity", type=float, default=None, help="Value written into the material TOC emissive variable (default 1.0 = neutral)")
    p.add_argument("--latex-shapes", nargs="+", default=None, help="Explicit shape/material substrings to render as semi-transparent native latex")
    p.add_argument("--latex-alpha-scale", type=float, default=None, help="Base alpha multiplier for translucent latex [0..1] (default: 1.0)")
    p.add_argument("--latex-edge-alpha", type=float, default=None, help="Grazing-angle Fresnel edge opacity ceiling [0..1] (default: 0.85)")
    p.add_argument("--no-translucent-prereq", dest="latex_translucent_prereq_zip", action="store_const", const=False, default=None, help="Skip exporting shared render_config prerequisite ZIP")

    # Step 7: Export, Paths & Preview
    p.add_argument("--name", default="skyrim_erin_outfit" if is_init else "", help="Output mod name")
    p.add_argument("--out-dir", default="", help="Build output directory")
    p.add_argument("--blender-exe", default="", help="Override Blender executable path")
    p.add_argument(
        "--mode",
        choices=["both", "ias", "native"],
        default="both" if is_init else "",
        help="Output mode: both | ias | native",
    )
    p.add_argument(
        "--ias-armor",
        default="DP-8" if is_init else "",
        help="Target vanilla armor code for IAS/native output (e.g. DP-8, AC-1, B-08)",
    )
    p.add_argument(
        "--ias-format",
        choices=["auto", "v2", "v1", "both"],
        default="",
        help="IAS package format: auto | v2 (single IAS 2.0 ZIP) | v1 (legacy pair) | both",
    )
    p.add_argument("--author", default="", help="Author name embedded into IAS 2.0 mod_info.json")
    p.add_argument("--no-lift-sole", dest="lift_sole_to_ground", action="store_const", const=False, default=None, help="Disable boot sole ground-lift post-retarget")
    p.add_argument("--no-preview", dest="preview_enabled", action="store_const", const=False, default=None, help="Skip preview image rendering")
    p.add_argument("--preview-size", type=int, default=None, help="Square preview render resolution (width=height)")
    p.add_argument(
        "--preview-diagnostics",
        nargs="*",
        default=None,
        choices=["fit", "normals"],
        help="Extra diagnostic sheets: fit = garment/skin distance heat map, normals = winding check",
    )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="skyrim-to-hd2",
        description="Convert Skyrim clothing/armor MO2 mods + Erin/3BA/HD2-mod base body + BodySlide + RaceMenu head into HD2 IAS dual-packages and/or native-skeleton mods.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # list-presets
    p_lp = sub.add_parser("list-presets", help="List all BodySlide SliderPresets discovered in MO2")
    p_lp.add_argument("--config", "-c", help="Optional config for custom MO2 paths")
    p_lp.add_argument("--filter", default="", help="Case-insensitive substring filter")

    # list-ias-armors
    p_la = sub.add_parser("list-ias-armors", help="List supported Helldivers 2 vanilla armors for IAS dual-package output")
    p_la.add_argument("--config", "-c", help="Optional config for custom IAS paths")
    p_la.add_argument("--filter", default="", help="Case-insensitive substring filter (e.g. DP-8, AC-1, B-08)")

    # list-hd2-mods
    p_lm = sub.add_parser("list-hd2-mods", help="List existing HD2 character mods in HD2ModManager\\mods usable as base bodies")
    p_lm.add_argument("--config", "-c", help="Optional config for custom hd2_mods_library path")
    p_lm.add_argument("--filter", default="", help="Case-insensitive substring filter (e.g. milltina, shinano, dp-8)")

    # list-outfits
    p_lo = sub.add_parser("list-outfits", help="List candidate Skyrim outfit mods discovered in MO2/mods")
    p_lo.add_argument("--config", "-c", help="Optional config for custom MO2 paths")
    p_lo.add_argument("--filter", default="", help="Case-insensitive substring filter")

    # list-jslots
    p_lj = sub.add_parser("list-jslots", help="List RaceMenu .jslot presets discovered in configs/, MO2 overwrite, and MO2 mods")
    p_lj.add_argument("--config", "-c", help="Optional config for custom MO2 paths")
    p_lj.add_argument("--filter", default="", help="Case-insensitive substring filter")

    # select (outfit parts & color variants selector, or --full 7-step wizard)
    p_sel = sub.add_parser("select", help="Interactively select outfit parts, conflicts, and color/ESP variants (or --full for 7-step wizard)")
    p_sel.add_argument("--config", "-c", help="Optional existing config to refine")
    p_sel.add_argument("--output", "-o", default="", help="Save updated config JSON path (required unless --list-only)")
    p_sel.add_argument("--list-only", action="store_true", help="Print JSON catalog of parts, conflicts, and color/ESP variants without prompting")
    p_sel.add_argument("--full", action="store_true", help="Run the full 7-step interactive wizard instead of outfit-only selector")
    p_sel.add_argument("--build", action="store_true", help="Immediately run build after saving selection")
    _add_pipeline_args(p_sel)

    # wizard / interactive (full 7-step interactive configurator)
    p_wiz = sub.add_parser("wizard", aliases=["interactive"], help="Run full 7-step interactive configuration wizard (body, BodySlide, head, outfit, rig, materials, export)")
    p_wiz.add_argument("--config", "-c", help="Optional existing config to use as starting defaults")
    p_wiz.add_argument("--output", "-o", default="", help="Save generated config JSON path (prompted if omitted)")
    p_wiz.add_argument("--build", action="store_true", help="Immediately run build after completing the wizard")
    _add_pipeline_args(p_wiz)

    # init-config
    p_init = sub.add_parser("init-config", help="Generate a JSON config template with full CLI options")
    p_init.add_argument("--output", "-o", required=True, help="Output config JSON path")
    _add_pipeline_args(p_init, is_init=True)

    # inspect
    p_insp = sub.add_parser("inspect", help="Inspect discovered outfit NIFs, ESP variants, BodySlide preset, body, and head")
    p_insp.add_argument("--config", "-c", help="Path to JSON/YAML config")
    _add_pipeline_args(p_insp)

    # build
    p_build = sub.add_parser("build", help="Run full conversion pipeline from a config or CLI flags")
    p_build.add_argument("--config", "-c", help="Path to JSON/YAML config file")
    _add_pipeline_args(p_build)
    p_build.add_argument("--no-zip", action="store_true", help="Do not package patch directories as .zip archives")
    p_build.add_argument("--keep-unpacked", action="store_true", help="Place unpacked patch folders and VPK at output_dir top level instead of _work/")
    p_build.add_argument("--no-vpk2patch", action="store_true", help="Only build .vpk + source preview; skip hd2mod vpk2patch & IAS export")
    p_build.add_argument("--import-plan", action="store_true", help="Run hd2mod import inspect/plan/validate after vpk2patch")
    p_build.add_argument("--import-apply", action="store_true", help="Apply validated import plan to HD2ModManager library (requires Manager closed)")
    p_build.add_argument("--add-to-profile", default="", help="Profile name (e.g. active) when importing")
    p_build.add_argument(
        "--compress",
        choices=["off", "zip9", "lzma2", "both"],
        default=None,
        help="Post-build recompression: zip9 = rewrite *.zip at zlib level 9, lzma2 = also emit a *.7z sibling (LZMA2)",
    )
    p_build.add_argument("--compress-level", type=int, default=None, help="zlib level for --compress zip9 (default 9)")
    p_build.add_argument(
        "--compress-7z-level",
        type=int,
        default=None,
        help="LZMA2 -mx for the .7z sibling (default 5; 3 = faster, 9 = smallest)",
    )
    p_build.add_argument("--compress-7z-dict", default=None, help="LZMA2 dictionary for the .7z sibling (default 8m)")
    p_build.add_argument(
        "--compress-remove-zip",
        action="store_true",
        help="With --compress lzma2/both: delete the *.zip once the verified *.7z exists (auto-import keeps it)",
    )

    # compress (standalone post-build recompression of existing packages)
    p_cmp = sub.add_parser(
        "compress",
        help="Recompress already-built *.zip packages (zip9 in place, or LZMA2 .7z siblings the manager imports directly)",
    )
    p_cmp.add_argument("targets", nargs="+", help="*.zip files or directories to scan recursively")
    p_cmp.add_argument(
        "--method",
        choices=["zip9", "lzma2", "both"],
        default="zip9",
        help="zip9 = deflate level 9 in place (same ZIP container) | lzma2 = emit *.7z | both",
    )
    p_cmp.add_argument("--level", type=int, default=9, help="zlib level for zip9 (default 9)")
    p_cmp.add_argument("--7z-level", dest="lzma_level", type=int, default=5, help="LZMA2 -mx for the .7z sibling (default 5)")
    p_cmp.add_argument("--7z-dict", dest="lzma_dict", default="8m", help="LZMA2 dictionary for the .7z sibling (default 8m)")
    p_cmp.add_argument("--remove-zip", action="store_true", help="With --method lzma2/both: delete the *.zip after a verified *.7z")
    p_cmp.add_argument("--config", "-c", help="Optional config (locates HD2ModManager's bundled 7z.exe)")
    p_cmp.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    # refresh-prereq
    p_rp = sub.add_parser(
        "refresh-prereq",
        help="Rebuild the shared translucent render_config prerequisite ZIP against the installed game build",
    )
    p_rp.add_argument("--config", "-c", help="Path to JSON/YAML config (supplies paths and output name)")
    p_rp.add_argument("--out-dir", default="", help="Override output directory for the prerequisite ZIP")

    # scan-anim-mods
    p_scan = sub.add_parser(
        "scan-anim-mods",
        help="Scan a mod library for animation patches authored on an older player-skeleton layout",
    )
    p_scan.add_argument("--config", "-c", help="Path to JSON/YAML config (for paths.hd2_mods_library)")
    p_scan.add_argument("--library", default="", help="Mod library root (defaults to paths.hd2_mods_library)")
    p_scan.add_argument(
        "--expect-bones",
        type=int,
        default=91,
        help="Bone count of the installed player skeleton (HD2 2026-12-08 build ships 91)",
    )
    p_scan.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    # repair-anim-patch
    p_fix = sub.add_parser(
        "repair-anim-patch",
        help="Re-index animation clips in a patch_0 onto the current player skeleton using a bone map",
    )
    p_fix.add_argument("--patch", required=True, help="Path to the mod's *.patch_0 file")
    p_fix.add_argument(
        "--mapping",
        default="",
        help="Bone map JSON (defaults to the packaged 90->91 map for the 2026-12-08 build)",
    )
    p_fix.add_argument("--output", required=True, help="Directory to write the repaired patch into")
    p_fix.add_argument("--expect-bones", type=int, default=0, help="Target bone count (defaults to the map's)")
    p_fix.add_argument("--game-data", default="", help="Game data dir, used to borrow rest states from vanilla clips")
    p_fix.add_argument("--hd2mod-exe", default="", help="hd2mod.exe path (needed with --game-data)")

    return p


def _load_or_make_config(args: argparse.Namespace) -> ProjectConfig:
    if getattr(args, "config", None):
        cfg = ProjectConfig.load(args.config)
    else:
        cfg = ProjectConfig()

    # Step 1: Body
    if getattr(args, "body", ""):
        cfg.body.preset = args.body
        if args.body != "hd2_mod" and not getattr(args, "base_hd2_mod", ""):
            cfg.body.base_hd2_mod = ""
        elif args.body == "hd2_mod" and not cfg.body.base_hd2_mod and not getattr(args, "base_hd2_mod", ""):
            cfg.body.base_hd2_mod = ProjectConfig().body.base_hd2_mod
    if getattr(args, "base_hd2_mod", ""):
        cfg.body.base_hd2_mod = args.base_hd2_mod
        cfg.body.preset = "hd2_mod"
    if getattr(args, "base_hd2_material_mod", ""):
        cfg.body.base_hd2_material_mod = args.base_hd2_material_mod
    if getattr(args, "surface_fit_strength", None) is not None:
        cfg.body.surface_fit_strength = float(args.surface_fit_strength)
    if getattr(args, "clearance_mm", None) is not None:
        cfg.body.clearance_mm = float(args.clearance_mm)
    if getattr(args, "include_hands", None) is not None:
        cfg.body.include_hands = args.include_hands
    if getattr(args, "include_feet", None) is not None:
        cfg.body.include_feet = args.include_feet
    if getattr(args, "auto_hide_feet_for_boots", None) is not None:
        cfg.body.auto_hide_feet_for_boots = args.auto_hide_feet_for_boots
    if getattr(args, "cull_hidden_triangles", None) is not None:
        cfg.body.cull_hidden_triangles = args.cull_hidden_triangles

    # Step 2: BodySlide & Weight
    if getattr(args, "bodyslide_preset", ""):
        cfg.body.bodyslide_preset = args.bodyslide_preset
    if getattr(args, "outfit_bodyslide_preset", ""):
        cfg.outfit.bodyslide_preset = args.outfit_bodyslide_preset
    if getattr(args, "weight", ""):
        cfg.body.weight = args.weight
        cfg.outfit.weight = args.weight

    # Step 3: Head
    if getattr(args, "head_jslot", ""):
        cfg.head.jslot = args.head_jslot
    if getattr(args, "hair_override_jslot", ""):
        cfg.head.hair_override_jslot = args.hair_override_jslot
    if getattr(args, "eye_texture", ""):
        cfg.head.eye_diffuse_override = args.eye_texture
    if getattr(args, "head_nif", ""):
        cfg.head.chargen_nif = args.head_nif
    if getattr(args, "head_facetint", ""):
        cfg.head.chargen_facetint_dds = args.head_facetint
    if getattr(args, "head_scale", None) is not None:
        cfg.head.head_scale = float(args.head_scale)
    if getattr(args, "skip_mouth_interior", None) is not None:
        cfg.head.skip_mouth_interior = args.skip_mouth_interior
    if getattr(args, "skip_eye_overlay", None) is not None:
        cfg.head.skip_eye_overlay = args.skip_eye_overlay
    if getattr(args, "align_neck_seam", None) is not None:
        cfg.head.align_neck_seam = args.align_neck_seam
    if getattr(args, "extra_head_nif", None):
        cfg.head.extra_head_nifs = list(args.extra_head_nif)

    # Step 4: Outfit
    if getattr(args, "outfit_mod", ""):
        cfg.outfit.mod_dir = args.outfit_mod
    if getattr(args, "color_variant", ""):
        cfg.outfit.color_variant = args.color_variant
    if getattr(args, "include_nifs", None) is not None:
        cfg.outfit.include_nifs = list(args.include_nifs)
    if getattr(args, "exclude_nifs", None) is not None:
        cfg.outfit.exclude_nifs = list(args.exclude_nifs)
    if getattr(args, "exclude_shapes", None) is not None:
        cfg.outfit.exclude_shapes = list(args.exclude_shapes)
    if getattr(args, "deduplicate_embedded_body", None) is not None:
        cfg.outfit.deduplicate_embedded_body = args.deduplicate_embedded_body
    if getattr(args, "toggleable_parts", None) is not None:
        cfg.outfit.toggleable_parts = list(args.toggleable_parts)
    if getattr(args, "texture_override", None):
        for item in args.texture_override:
            if "=" in item:
                k, v = item.split("=", 1)
                if k.strip():
                    cfg.outfit.texture_overrides[k.strip()] = v.strip()

    # Step 5: Rig & Physics
    if getattr(args, "ias_custom_skeleton", None) is not None:
        cfg.rig.ias_custom_skeleton = args.ias_custom_skeleton
    if getattr(args, "ias_posture", None) is not None:
        cfg.rig.ias_posture_strength = float(args.ias_posture)
    if getattr(args, "ias_scale", None) is not None:
        cfg.rig.ias_scale = float(args.ias_scale)
    if getattr(args, "ias_preserve_twist_bones", None) is not None:
        cfg.rig.ias_preserve_twist_bones = args.ias_preserve_twist_bones
    if getattr(args, "export_jigglebones", None) is not None:
        cfg.rig.export_jigglebones = args.export_jigglebones
    if getattr(args, "ias_breast_butt_physics", None) is not None:
        cfg.rig.ias_breast_butt_physics = args.ias_breast_butt_physics
    if getattr(args, "ias_body_colliders", None) is not None:
        cfg.rig.ias_body_colliders = args.ias_body_colliders
    if getattr(args, "use_dqs", None) is not None:
        cfg.rig.use_dqs = args.use_dqs
    if getattr(args, "jiggle_max_bones", None) is not None:
        cfg.rig.jiggle_max_bones = int(args.jiggle_max_bones)
    if getattr(args, "jiggle_stiffness", None) is not None:
        cfg.rig.jiggle_stiffness = float(args.jiggle_stiffness)
    if getattr(args, "jiggle_damping", None) is not None:
        cfg.rig.jiggle_damping = float(args.jiggle_damping)
    if getattr(args, "jiggle_pitch_limit", None) is not None:
        cfg.rig.jiggle_pitch_limit = float(args.jiggle_pitch_limit)
    if getattr(args, "jiggle_yaw_limit", None) is not None:
        cfg.rig.jiggle_yaw_limit = float(args.jiggle_yaw_limit)

    # Step 6: Materials
    if getattr(args, "max_texture_size", None) is not None:
        cfg.materials.max_texture_size = int(args.max_texture_size)
    if getattr(args, "convert_msn_to_tsn", None) is not None:
        cfg.materials.convert_msn_to_tsn = args.convert_msn_to_tsn
    if getattr(args, "include_normal_maps", None) is not None:
        cfg.materials.include_normal_maps = args.include_normal_maps
    if getattr(args, "flip_normal_green", None) is not None:
        cfg.materials.flip_normal_green = args.flip_normal_green
    if getattr(args, "semi_transparent_dither", None) is not None:
        cfg.materials.semi_transparent_dither = args.semi_transparent_dither
    if getattr(args, "alpha_test_threshold", None) is not None:
        cfg.materials.alpha_test_threshold = float(args.alpha_test_threshold)
    if getattr(args, "native_translucent_latex", None) is not None:
        cfg.materials.native_translucent_latex = args.native_translucent_latex
    if getattr(args, "native_animated_emissive", None) is not None:
        cfg.materials.native_animated_emissive = args.native_animated_emissive
    if getattr(args, "emissive_gain", None) is not None:
        cfg.materials.emissive_gain = float(args.emissive_gain)
    if getattr(args, "emissive_gain_uniform", None) is not None:
        cfg.materials.emissive_gain_uniform = float(args.emissive_gain_uniform)
    if getattr(args, "emissive_toc_intensity", None) is not None:
        cfg.materials.emissive_toc_intensity = float(args.emissive_toc_intensity)
    if getattr(args, "latex_shapes", None) is not None:
        cfg.materials.latex_shapes = list(args.latex_shapes)
    if getattr(args, "latex_alpha_scale", None) is not None:
        cfg.materials.latex_base_alpha_scale = float(args.latex_alpha_scale)
    if getattr(args, "latex_edge_alpha", None) is not None:
        cfg.materials.latex_edge_alpha = float(args.latex_edge_alpha)
    if getattr(args, "latex_translucent_prereq_zip", None) is not None:
        cfg.materials.latex_translucent_prereq_zip = args.latex_translucent_prereq_zip

    # Step 7: Export & Paths
    if getattr(args, "name", ""):
        cfg.name = args.name
    if getattr(args, "blender_exe", ""):
        cfg.paths.blender_exe = args.blender_exe
    if getattr(args, "mode", ""):
        cfg.hd2.output_mode = args.mode
    if getattr(args, "ias_armor", ""):
        cfg.hd2.ias_armor = args.ias_armor
    if getattr(args, "ias_format", ""):
        cfg.hd2.ias_format = args.ias_format
    if getattr(args, "author", ""):
        cfg.hd2.author = args.author
    if getattr(args, "lift_sole_to_ground", None) is not None:
        cfg.hd2.lift_sole_to_ground = args.lift_sole_to_ground
    if getattr(args, "preview_enabled", None) is not None:
        cfg.preview.enabled = args.preview_enabled
    if getattr(args, "preview_size", None) is not None:
        sz = int(args.preview_size)
        cfg.preview.width = sz
        cfg.preview.height = sz
    if getattr(args, "preview_diagnostics", None) is not None:
        cfg.preview.diagnostics = list(args.preview_diagnostics)
    if getattr(args, "out_dir", ""):
        cfg.output_dir = args.out_dir
    elif not getattr(args, "config", None):
        cfg.output_dir = str(Path(__file__).resolve().parent.parent / "out" / cfg.name)

    return cfg


def _print_build_report(report) -> None:
    print(f"[OK] Output dir: {report.output_dir}")
    if report.bodyslide_preset_body or report.bodyslide_preset_outfit:
        print(f"     BodySlide preset: body={report.bodyslide_preset_body!r} | outfit={report.bodyslide_preset_outfit!r} | morphed sets={len(report.bodyslide_morphed_sets)}")
    print(f"     Vertices: {report.total_vertices:,} | Triangles: {report.total_triangles:,} | Bones: {report.bone_count} (jiggle: {report.jiggle_bone_count})")
    print(f"     Culled hidden body tris: {report.culled_body_triangles:,} | Neck seam align delta: {report.neck_align_delta}")
    if getattr(report, "ias2_zip_path", None):
        v2 = getattr(report, "ias2_validation", None) or {}
        insp2_kind = (v2.get("inspect2") or {}).get("kind")
        imp_raw = v2.get("import_inspect") or {}
        imp_inner = imp_raw.get("import") if isinstance(imp_raw.get("import"), dict) else {}
        imp_mode = imp_inner.get("mode") or imp_raw.get("mode")
        print(
            f"     [IAS 2.0 ZIP] Standalone HD2MM model: {report.ias2_zip_path} "
            f"(ok={v2.get('ok')}, inspect2={insp2_kind}, import={imp_mode}, "
            f"custom_skyrim_rig={report.ias_custom_skeleton})"
        )
    if report.ias_patch_zip_path:
        print(f"     [IAS #1 ZIP] HD2ModManager importable patch: {report.ias_patch_zip_path}")
    elif report.ias_patch_dir:
        print(f"     [IAS #1 DIR] Normal patch dir ({report.ias_armor}): {report.ias_patch_dir}")
    if report.ias_irpack_path:
        if report.ias_validation.get("notApplicable"):
            val_ok = "n/a"
        else:
            val_ok = "skipped" if report.ias_validation.get("skipped") else report.ias_validation.get("ok")
        val_prof = report.ias_validation.get("profiles")
        val_phys = (report.ias_validation.get("status") or {}).get("physics_configs")
        val_live = report.ias_validation.get("live_frame_retarget_ok")
        print(
            f"     [IAS #2 ZIP] IAS companion irpack: {report.ias_irpack_path} "
            f"(IAS DLL validated={val_ok}, profiles={val_prof}, physics={val_phys}, "
            f"custom_skyrim_rig={report.ias_custom_skeleton}, live_frame_ok={val_live})"
        )
    if report.native_zip_path:
        print(f"     [Native ZIP] HD2ModManager importable native: {report.native_zip_path}")
    elif report.native_patch_dir:
        print(f"     [Native DIR] HD2ModManager patch dir: {report.native_patch_dir}")
    if getattr(report, "translucent_prereq_zip_path", None):
        print(f"     [Prereq ZIP] Shared translucent renderer prerequisite: {report.translucent_prereq_zip_path}")
    if report.source_preview_path:
        print(f"     Source T-pose preview: {report.source_preview_path}")
    if report.hd2_preview_path:
        print(f"     HD2 post-retarget preview: {report.hd2_preview_path}")
    if report.ias_preview_path:
        print(f"     IAS custom-skeleton preview: {report.ias_preview_path}")
    if report.warnings:
        for w in report.warnings:
            print(f"[WARN] {w}")


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "list-presets":
        cfg = ProjectConfig.load(args.config) if args.config else ProjectConfig()
        vfs = Mo2Vfs(cfg)
        presets = discover_all_presets(vfs)
        flt = args.filter.lower()
        items = [p for p in presets.values() if not flt or flt in p.name.lower()]
        items.sort(key=lambda p: p.name.lower())
        print(f"Found {len(items)} BodySlide presets in MO2:")
        for pr in items:
            print(f"  - {pr.name:36s} (big={len(pr.big):3d}, small={len(pr.small):3d})  {pr.source_xml}")
        return 0

    if args.cmd == "list-ias-armors":
        cfg = ProjectConfig.load(args.config) if args.config else ProjectConfig()
        armors = list_ias_armors(cfg)
        flt = args.filter.lower()
        items = [a for a in armors if not flt or flt in a["code"].lower() or flt in a["body_label"].lower()]
        print(f"Found {len(items)} IAS-compatible vanilla armors:")
        for a in items:
            print(f"  - {a['code']:8s} | {a['body_label']:22s} | body={a['body_archive']} ({a['body_units']:2d}u) | helmet={a['helmet_archive']} ({a['helmet_units']}u)")
        return 0

    if args.cmd == "list-hd2-mods":
        cfg = ProjectConfig.load(args.config) if args.config else ProjectConfig()
        mods = discover_hd2_base_mods(Path(cfg.paths.hd2_mods_library), args.filter)
        print(f"Found {len(mods)} candidate base HD2 character mods in {cfg.paths.hd2_mods_library}:")
        for m in mods:
            mats = ", ".join(Path(x).name for x in m["material_dirs"]) if m["material_dirs"] else "none"
            print(
                f"  - [{m['kind']:12s}] {m['name']}  "
                f"(visual_units={m['visual_units']}, spare_slots={m['spare_units']}, mat_packs={len(m['material_dirs'])} [{mats}])"
            )
        return 0

    if args.cmd == "list-outfits":
        cfg = ProjectConfig.load(args.config) if args.config else ProjectConfig()
        mods = discover_outfit_mods(cfg, args.filter)
        print(f"Found {len(mods)} Skyrim outfit mods in {cfg.paths.mo2_root}\\mods:")
        for m in mods:
            flags = []
            if m["enabled"]:
                flags.append("enabled")
            if m["has_osp"]:
                flags.append("OSP")
            if m["has_esp"]:
                flags.append("ESP")
            print(f"  - {m['name']:44s} [{', '.join(flags) or 'NIF'}]  {m['path']}")
        return 0

    if args.cmd == "list-jslots":
        cfg = ProjectConfig.load(args.config) if args.config else ProjectConfig()
        jslots = discover_jslot_presets(cfg, args.filter)
        print(f"Found {len(jslots)} RaceMenu .jslot presets:")
        for j in jslots:
            print(f"  - {j['filename']:28s} [{j['source']}]  {j['path']}")
        return 0

    if args.cmd == "select":
        cfg = _load_or_make_config(args)
        if args.list_only:
            print(json.dumps(scan_outfit_catalog(cfg), ensure_ascii=False, indent=2))
            return 0
        out_cfg = args.output or args.config
        if not out_cfg and not args.full:
            print("Error: provide --output <config.json> (or --list-only / --full).", file=sys.stderr)
            return 2
        if args.full:
            saved = run_interactive_wizard(cfg, out_cfg)
        else:
            saved = run_interactive_selector(cfg, out_cfg)
        if args.build:
            cfg2 = ProjectConfig.load(saved)
            report = run_pipeline(cfg2)
            _print_build_report(report)
        return 0

    if args.cmd in ("wizard", "interactive"):
        cfg = _load_or_make_config(args)
        out_cfg = args.output or args.config or ""
        saved = run_interactive_wizard(cfg, out_cfg)
        if args.build:
            cfg2 = ProjectConfig.load(saved)
            report = run_pipeline(cfg2)
            _print_build_report(report)
        else:
            try:
                next_act = input("\n下一步操作: [i] 运行 inspect 只读预检 / [b] 立即执行 build 构建 / [回车] 保存并退出: ").strip().lower()
            except EOFError:
                next_act = ""
            if next_act == "i":
                cfg2 = ProjectConfig.load(saved)
                print(json.dumps(inspect_project(cfg2), ensure_ascii=False, indent=2))
            elif next_act == "b":
                cfg2 = ProjectConfig.load(saved)
                report = run_pipeline(cfg2)
                _print_build_report(report)
        return 0

    if args.cmd == "init-config":
        cfg = _load_or_make_config(args)
        saved = cfg.save(args.output)
        print(f"Saved config template -> {saved}")
        return 0

    if args.cmd == "inspect":
        cfg = _load_or_make_config(args)
        info = inspect_project(cfg)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "repair-anim-patch":
        import tempfile

        from .ias_exporter import parse_patch_toc

        patch = Path(args.patch)
        if not patch.is_file():
            print(f"Error: patch not found: {patch}", file=sys.stderr)
            return 2
        map_path = Path(args.mapping) if args.mapping else (
            Path(__file__).resolve().parent / "data" / "bone_map_hd2_90_to_91_20261208.json"
        )
        if not map_path.is_file():
            print(f"Error: bone map not found: {map_path}", file=sys.stderr)
            return 2
        spec = json.loads(map_path.read_text("utf-8"))
        mapping = {int(k): int(v) for k, v in spec["mapping"].items()}
        confidence = spec.get("confidence") or {}
        target_bones = args.expect_bones or int(spec.get("targetBoneCount") or 91)
        _hdr, _off, payloads = parse_patch_toc(patch)

        donor_dir: Path | None = None
        if args.game_data and args.hd2mod_exe:
            donor_dir = Path(tempfile.mkdtemp(prefix="s2h_anim_donor_"))
        replacements: dict[int, bytes] = {}
        report = []
        for entry in payloads:
            if entry.type_id != TYPE_ANIMATION:
                continue
            anim = StingrayAnimation.from_bytes(entry.toc_data)
            donor = None
            if donor_dir is not None:
                donor = extract_vanilla_animation(Path(args.hd2mod_exe), Path(args.game_data), entry.file_id, donor_dir)
            fixed = remap_animation(anim, mapping, target_bones, donor=donor)
            data = fixed.to_bytes()
            problems = validate_animation(data, expect_bones=target_bones)
            if problems:
                print(f"Error: repaired clip {entry.file_id:#018x} failed validation: "
                      + "; ".join(problems), file=sys.stderr)
                return 3
            replacements[entry.file_id] = data
            uncertain = sum(1 for i in range(anim.bone_count)
                            if confidence.get(str(i), "unknown") not in ("anchor", "offset-unique"))
            report.append((entry.file_id, anim.bone_count, fixed.bone_count, len(anim.entries),
                           len(fixed.entries), uncertain))

        out_dir = Path(args.output)
        out_patch = repack_patch(patch, replacements, out_dir)
        print(f"[OK] Repaired patch: {out_patch}")
        for fid, old_n, new_n, old_e, new_e, uncertain in report:
            print(f"     {fid:#018x}: bones {old_n} -> {new_n}, entries {old_e} -> {new_e}, "
                  f"{uncertain} bone(s) mapped from an ambiguous guess")
        if any(r[5] for r in report):
            print("[WARN] Bones counted above have more than one plausible target (identical rest offsets); "
                  "verify the pose in game before shipping.")
        return 0

    if args.cmd == "scan-anim-mods":
        cfg = ProjectConfig.load(args.config) if args.config else ProjectConfig()
        library = Path(args.library or cfg.paths.hd2_mods_library)
        if not library.is_dir():
            print(f"Error: mod library not found: {library}", file=sys.stderr)
            return 2
        rows = scan_animation_patches(library, expect_bones=args.expect_bones)
        clips = [r for r in rows if r.get("kind") == "animation"]
        outdated = [r for r in clips if r.get("outdated")]
        if args.json:
            print(json.dumps({"library": str(library), "expectBones": args.expect_bones, "rows": rows},
                             ensure_ascii=False, indent=2))
            return 0
        print(f"Library: {library}")
        print(f"Player skeleton: {args.expect_bones} bones | animation clips found: {len(clips)}")
        if not clips:
            print("  (no animation patches in this library)")
            return 0
        by_mod: dict[str, list[dict]] = {}
        for row in clips:
            by_mod.setdefault(row["mod"], []).append(row)
        print("  (only mods that are NOT self-consistent are listed; custom-rig character mods carry their own skeleton)")
        for mod, items in sorted(by_mod.items()):
            bad = [r for r in items if r.get("outdated")]
            if not bad:
                continue
            print(f"  - {mod}  [BROKEN: {len(bad)}/{len(items)} clips]")
            for row in bad:
                extra = row.get("error") or f"{row['duration']}s, {row['entries']} entries"
                print(f"      {row['fileId']:#018x} bones={row['boneCount']} ({extra})")
        if outdated:
            mods = sorted({r["mod"] for r in outdated})
            print()
            print(f"[WARN] {len(outdated)} clip(s) in {len(mods)} mod(s) target a skeleton layout that no longer "
                  "exists; bone indices address the wrong bones, so the pose/animation plays mangled.")
            print("       Fix requires the pre-update skeleton layout (or the author's re-export); disabling the "
                  "mod is the safe interim step.")
        else:
            print("  all animation clips match a skeleton this game build still uses")
        return 0

    if args.cmd == "refresh-prereq":
        cfg = _load_or_make_config(args)
        if not cfg.paths.hd2_game_data:
            print("Error: paths.hd2_game_data is required to rebuild the render_config prerequisite.", file=sys.stderr)
            return 2
        game_data = Path(cfg.paths.hd2_game_data)
        out_dir = Path(cfg.output_dir)
        fingerprint = game_build_fingerprint(game_data)
        built = build_translucent_prerequisite_zip(
            output_zip=out_dir / f"{cfg.name}_prereq_ee6b1ba7e22d71ed.zip",
            game_data_dir=game_data,
            hd2mod_exe=Path(cfg.paths.hd2mod_exe) if cfg.paths.hd2mod_exe else None,
            cache_dir=out_dir / "_work" / "_tex_cache" / "_carrier_cache",
        )
        print(f"[OK] Rebuilt prerequisite ZIP: {built} ({built.stat().st_size:,} bytes)")
        print(
            "     Vanilla render_config re-extracted and re-validated against game build "
            f"{fingerprint.get('build_id') or 'unknown'}; every vanilla pass/queue preserved."
        )
        return 0

    if args.cmd == "build":
        cfg = _load_or_make_config(args)
        if args.no_vpk2patch:
            cfg.hd2.run_vpk2patch = False
        if args.no_zip:
            cfg.hd2.package_as_zip = False
            cfg.hd2.keep_unpacked = True
        if args.keep_unpacked:
            cfg.hd2.keep_unpacked = True
        if args.import_plan or args.import_apply:
            cfg.hd2.auto_import = True
        if args.import_apply:
            cfg.hd2.confirm_import = True
        if args.add_to_profile:
            cfg.hd2.add_to_profile = args.add_to_profile
        if args.compress:
            cfg.hd2.package_compression = args.compress
        if args.compress_level:
            cfg.hd2.package_compression_level = args.compress_level
        if args.compress_7z_level:
            cfg.hd2.package_compression_7z_level = args.compress_7z_level
        if args.compress_7z_dict:
            cfg.hd2.package_compression_7z_dict = args.compress_7z_dict
        if args.compress_remove_zip:
            cfg.hd2.package_compression_keep_zip = False

        report = run_pipeline(cfg)
        _print_build_report(report)
        return 0

    if args.cmd == "compress":
        from .pack import compress_packages, format_report, resolve_7z_exe, results_to_json

        cfg = ProjectConfig.load(args.config) if args.config else ProjectConfig()
        if args.method in ("lzma2", "both") and resolve_7z_exe(cfg) is None:
            print("Error: 7z.exe not found (HD2ModManager bundled 7-Zip or Program Files).", file=sys.stderr)
            return 2
        results = compress_packages(
            args.targets,
            method=args.method,
            level=args.level,
            keep_zip=not args.remove_zip,
            sevenzip_exe=resolve_7z_exe(cfg),
            lzma_level=args.lzma_level,
            lzma_dict=args.lzma_dict,
        )
        if args.json:
            print(results_to_json(results))
        else:
            print(format_report(results))
            saved = sum(r["saved"] for r in results)
            print(f"Total saved: {saved / 1048576:.1f} MB across {len(results)} artifact(s)")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
