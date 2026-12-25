"""CLI entry point for SkyrimToHD2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from .bodyslide import discover_all_presets
from .config import ProjectConfig, ValidationIssue
from .disclaimer import (
    DISCLAIMER_VERSION,
    format_cli_disclaimer,
    is_disclaimer_accepted,
    is_disclaimer_accepted_answer,
    record_disclaimer_acceptance,
)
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
from .material_advisor import (
    apply_material_recommendations_to_config,
    format_material_recommendations,
    inspect_config_materials,
)
from .material_presets import (
    list_material_presets,
    list_outfit_material_profiles,
    parse_material_preset_cli_args,
    resolve_profile_name,
)
from .mo2 import Mo2Vfs, discover_outfit_mods
from .native_shader_mat import build_translucent_prerequisite_zip, game_build_fingerprint
from .pipeline import inspect_project, run_pipeline
from .selector import run_interactive_selector, scan_outfit_catalog
from .vrc_worker import (
    load_vrc_import,
    match_texture_for_material,
    resolve_vrc_source,
    run_vrc_import,
)
from .wizard import run_interactive_wizard


def _add_pipeline_args(p: argparse.ArgumentParser, *, is_init: bool = False) -> None:
    """Register full step-by-step pipeline configuration flags on a subparser."""
    # Step 1: Body & Base HD2 Mod
    p.add_argument(
        "--body",
        choices=["hd2_mod", "vrc_ias_pack", "vrc_fbx"],
        default="hd2_mod" if is_init else "",
        help="Pipeline route / body preset: Route 1 (vrc_ias_pack / vrc_fbx) or Route 2 (hd2_mod, default)",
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
        default="Default Curvy 3BA" if is_init else "",
        help="BodySlide shape preset name or .xml path (default: 'Default Curvy 3BA'; 'none' to disable)",
    )
    p.add_argument("--outfit-bodyslide-preset", default="", help="Optional separate BodySlide preset for outfit only")
    p.add_argument(
        "--weight",
        default="100" if is_init else "",
        help="Character weight: 100 (or 1, big), 0 (small), or 0..100 continuous interpolation",
    )

    # Route 1 (VRChat)
    p.add_argument("--vrc-fbx", default="", help="VRChat avatar source (.fbx / .zip / .7z / directory) for Route 1")
    p.add_argument("--vrc-outfit-fbx", default="", help="Optional VRChat outfit source for Route 1B (vrc_fbx)")
    p.add_argument("--vrc-base-only", dest="vrc_base_only", action="store_const", const=True, default=None, help="Route 1A: stage reusable VRC base mod only")
    p.add_argument("--no-vrc-base-only", dest="vrc_base_only", action="store_const", const=False, default=None, help="Route 1A: run full outfit build after staging base")

    # Step 3: Outfit Mod, Parts & Colors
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
    p.add_argument("--no-breast-physics", dest="ias_breast_physics", action="store_const", const=False, default=None, help="Disable breast spring chains only (keep butt physics)")
    p.add_argument("--breast-physics", dest="ias_breast_physics", action="store_const", const=True, default=None, help="Enable breast spring chains in IAS")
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
    p.add_argument(
        "--emissive-anim-mode",
        choices=["none", "pulse", "wave", "pulse_wave", "scanline", "flicker", "rainbow"],
        default=None,
        help="GPU animated emissive waveform mode",
    )
    p.add_argument("--emissive-gain", type=float, default=None, help="Global multiplier on computed emissive intensity (default 1.0; lower it when the game brightens emissive)")
    p.add_argument("--emissive-gain-uniform", type=float, default=None, help="Extra multiplier for whole-surface self-illum (no glow mask); 0 keeps the surface unlit")
    p.add_argument("--emissive-toc-intensity", type=float, default=None, help="Value written into the material TOC emissive variable (default 0.0)")
    p.add_argument("--latex-shapes", nargs="+", default=None, help="Explicit shape/material substrings to render as semi-transparent native latex")
    p.add_argument("--latex-alpha-scale", type=float, default=None, help="Base alpha multiplier for translucent latex [0..1] (default: 1.0)")
    p.add_argument("--latex-edge-alpha", type=float, default=None, help="Grazing-angle Fresnel edge opacity ceiling [0..1] (default: 0.90)")
    p.add_argument("--no-translucent-prereq", dest="latex_translucent_prereq_zip", action="store_const", const=False, default=None, help="Skip exporting shared render_config prerequisite ZIP")
    p.add_argument(
        "--material-profile",
        default="",
        metavar="NAME",
        help="Apply a curated outfit material upgrade profile (e.g. cat_walker, dark_rebel, nightveil_trancer, evilfall_re, evilfall_re_cyber; see list-material-profiles)",
    )
    p.add_argument(
        "--zero-prereq-presets",
        dest="zero_prereq_presets",
        action="store_const",
        const=True,
        default=None,
        help="Force material presets to stay zero-prereq opaque PBR (never promote shapes to translucent render_config prereq)",
    )
    p.add_argument(
        "--no-zero-prereq-presets",
        dest="zero_prereq_presets",
        action="store_const",
        const=False,
        default=None,
        help="Allow translucent presets to use the shared render_config prerequisite when applicable",
    )
    p.add_argument(
        "--material-preset",
        action="append",
        default=None,
        metavar="PART=PRESET",
        help="Assign a curated HD2 material preset to matching shapes (repeatable; e.g. stocking=stocking, jacket=iridescent_pvc, armor=chrome_metal; see list-material-presets)",
    )
    p.add_argument(
        "--auto-material-presets",
        dest="auto_material_presets",
        action="store_const",
        const=True,
        default=None,
        help="Automatically infer curated HD2 material finishes from Skyrim NIF shader flags, masks & names",
    )
    p.add_argument(
        "--no-auto-material-presets",
        dest="auto_material_presets",
        action="store_const",
        const=False,
        default=None,
        help="Disable automatic material preset classification",
    )

    # Step 7: Export, Paths & Preview
    p.add_argument("--name", default="skyrim_to_hd2_outfit" if is_init else "", help="Output mod name")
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
        "--extra-native-armors",
        nargs="+",
        default=None,
        help="Extra vanilla armor codes also replaced inside the SAME native patch_0 (e.g. O-3 DS-191); "
        "the IAS track and package naming still follow --ias-armor",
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
        description="Convert VRChat avatars/outfits (Route 1: vrc_ias_pack / vrc_fbx) or Skyrim SE MO2 outfits onto existing HD2 character mod bodies (Route 2: hd2_mod) into HD2 IAS 2.0 and/or native-skeleton packages.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # doctor / check-env
    p_doc = sub.add_parser(
        "doctor",
        aliases=["check-env"],
        help="Read-only environment check for Python, packages, .env, and external tool paths",
    )
    p_doc.add_argument("--config", "-c", help="Optional config JSON/YAML to check configured paths")
    p_doc.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    # validate
    p_val = sub.add_parser(
        "validate",
        help="Validate a config JSON/YAML (enums, numeric ranges, route fields, and optional paths)",
    )
    p_val.add_argument("--config", "-c", required=True, help="Path to JSON/YAML config")
    p_val.add_argument("--no-path-check", action="store_true", help="Skip checking whether configured files/directories exist")
    p_val.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    # list-presets
    p_lp = sub.add_parser("list-presets", help="List all BodySlide SliderPresets discovered in MO2")
    p_lp.add_argument("--config", "-c", help="Optional config for custom MO2 paths")
    p_lp.add_argument("--filter", default="", help="Case-insensitive substring filter")
    p_lp.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    # list-material-presets
    p_lmp = sub.add_parser("list-material-presets", help="List all curated HD2 material presets (translucent workshop, PBR, animated emissive)")
    p_lmp.add_argument("--category", choices=["translucent", "pbr", "emissive"], default="", help="Filter by material category")
    p_lmp.add_argument("--filter", default="", help="Case-insensitive substring filter")
    p_lmp.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    # list-material-profiles
    p_lmpr = sub.add_parser("list-material-profiles", help="List built-in curated outfit-level material upgrade profiles")
    p_lmpr.add_argument("--filter", default="", help="Case-insensitive substring filter")
    p_lmpr.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    # recommend-materials
    p_rm = sub.add_parser(
        "recommend-materials",
        help="Inspect a local config's MO2 outfit NIFs and preview (or optionally write) curated HD2 material upgrades",
    )
    p_rm.add_argument("--config", "-c", required=True, help="Path to local project config JSON")
    p_rm.add_argument("--profile", default="", help="Curated material profile to evaluate (auto-suggested if omitted)")
    p_rm.add_argument("--zero-prereq", dest="zero_prereq", action="store_const", const=True, default=None, help="Enforce zero-prereq opaque-only recommendations")
    p_rm.add_argument("--allow-prereq", dest="zero_prereq", action="store_const", const=False, default=None, help="Allow translucent presets requiring the shared render_config prereq")
    p_rm.add_argument("--no-auto", action="store_true", help="Only evaluate profile & explicit mappings (disable NIF heuristic fallback)")
    p_rm.add_argument("--auto", dest="force_auto", action="store_true", help="Force the NIF heuristic fallback even when the config leaves `auto_material_presets` off")
    p_rm.add_argument("--write", action="store_true", help="Write the recommended upgrade back into the local config JSON (read-only by default)")
    p_rm.add_argument(
        "--write-mode",
        choices=["profile", "presets"],
        default="profile",
        help="When --write is passed, write `material_profile` (default) or expanded per-shape `material_presets`",
    )
    p_rm.add_argument("--json", action="store_true", help="Output machine-readable JSON recommendation report")

    # list-ias-armors
    p_la = sub.add_parser("list-ias-armors", help="List supported Helldivers 2 vanilla armors for IAS dual-package output")
    p_la.add_argument("--config", "-c", help="Optional config for custom IAS paths")
    p_la.add_argument("--filter", default="", help="Case-insensitive substring filter (e.g. DP-8, AC-1, B-08)")
    p_la.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    # list-hd2-mods
    p_lm = sub.add_parser("list-hd2-mods", help="List existing HD2 character mods in HD2ModManager\\mods usable as base bodies")
    p_lm.add_argument("--config", "-c", help="Optional config for custom hd2_mods_library path")
    p_lm.add_argument("--filter", default="", help="Case-insensitive substring filter (e.g. avatar name or armor code like dp-8)")
    p_lm.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    # list-vrc-meshes
    p_lv = sub.add_parser("list-vrc-meshes", help="Inspect a VRChat FBX / zip (Route 1): meshes, bones, shape keys, materials")
    p_lv.add_argument("source", help="Path to a .fbx, a .zip containing FBX+PNG, or a folder")
    p_lv.add_argument("--config", "-c", help="Optional config for custom Blender path")
    p_lv.add_argument("--work-dir", default="_work/vrc_probe", help="Scratch dir for extraction/import output")
    p_lv.add_argument("--fbx-hint", default="", help="Substring to disambiguate which FBX to pick from a zip")
    p_lv.add_argument("--json", action="store_true", help="Print machine-readable JSON instead of a table")

    # list-outfits
    p_lo = sub.add_parser("list-outfits", help="List candidate Skyrim outfit mods discovered in MO2/mods")
    p_lo.add_argument("--config", "-c", help="Optional config for custom MO2 paths")
    p_lo.add_argument("--filter", default="", help="Case-insensitive substring filter")
    p_lo.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    # select (outfit parts & color variants selector, or --full interactive wizard)
    p_sel = sub.add_parser("select", help="Interactively select outfit parts, conflicts, and color/ESP variants (or --full for interactive wizard)")
    p_sel.add_argument("--config", "-c", help="Optional existing config to refine")
    p_sel.add_argument("--output", "-o", default="", help="Save updated config JSON path (required unless --list-only)")
    p_sel.add_argument("--list-only", action="store_true", help="Print JSON catalog of parts, conflicts, and color/ESP variants without prompting")
    p_sel.add_argument("--full", action="store_true", help="Run the full interactive wizard instead of outfit-only selector")
    p_sel.add_argument("--build", action="store_true", help="Immediately run build after saving selection")
    p_sel.add_argument("--accept-disclaimer", action="store_true", help="Acknowledge the permission/liability disclaimer non-interactively when building")
    _add_pipeline_args(p_sel)

    # gui (desktop graphical interface)
    p_gui = sub.add_parser("gui", help="Launch the desktop GUI (includes first-run popup disclaimer before building)")
    p_gui.add_argument("--config", "-c", help="Optional JSON/YAML config file to load on startup")

    # wizard / interactive (full interactive configurator)
    p_wiz = sub.add_parser("wizard", aliases=["interactive"], help="Run full interactive configuration wizard (route, BodySlide, outfit, rig, materials, export)")
    p_wiz.add_argument("--config", "-c", help="Optional existing config to use as starting defaults")
    p_wiz.add_argument("--output", "-o", default="", help="Save generated config JSON path (prompted if omitted)")
    p_wiz.add_argument("--build", action="store_true", help="Immediately run build after completing the wizard")
    p_wiz.add_argument("--accept-disclaimer", action="store_true", help="Acknowledge the permission/liability disclaimer non-interactively when building")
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
    p_build.add_argument("--import-target", choices=["auto", "ias", "ias2", "ias_patch", "native", "all", "none"], default="", help="Override which built package is imported into HD2ModManager")
    p_build.add_argument("--no-import-replace", dest="import_replace", action="store_const", const=False, default=None, help="Do not delete existing same-name mod before importing")
    p_build.add_argument("--no-restart-manager", dest="import_restart_manager", action="store_const", const=False, default=None, help="Skip import when HD2ModManager is running instead of restarting it")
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
    p_build.add_argument(
        "--accept-disclaimer",
        action="store_true",
        help="Accept and remember the first-run permission/liability disclaimer non-interactively",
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
    p_rp.add_argument("--accept-disclaimer", action="store_true", help="Acknowledge the permission/liability disclaimer non-interactively")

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
    p_fix.add_argument("--accept-disclaimer", action="store_true", help="Acknowledge the permission/liability disclaimer non-interactively")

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

    # Route 1 (VRChat)
    if getattr(args, "vrc_fbx", ""):
        cfg.body.vrc_fbx = args.vrc_fbx
    if getattr(args, "vrc_outfit_fbx", ""):
        cfg.body.vrc_outfit_fbx = args.vrc_outfit_fbx
    if getattr(args, "vrc_base_only", None) is not None:
        cfg.body.vrc_base_only = bool(args.vrc_base_only)

    # Step 3: Outfit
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
    if getattr(args, "ias_breast_physics", None) is not None:
        cfg.rig.ias_breast_physics = args.ias_breast_physics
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
    if getattr(args, "emissive_anim_mode", None) is not None:
        cfg.materials.emissive_anim_mode = str(args.emissive_anim_mode)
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
    if getattr(args, "material_profile", ""):
        raw_mp_prof = str(args.material_profile).strip()
        if raw_mp_prof.lower() in ("none", "off", "clear"):
            cfg.materials.material_profile = ""
        else:
            canon_prof = resolve_profile_name(raw_mp_prof)
            if canon_prof is None:
                valid_profs = ", ".join(p.name for p in list_outfit_material_profiles())
                raise ValueError(f"Unknown material profile '{raw_mp_prof}'. Available: {valid_profs}")
            cfg.materials.material_profile = canon_prof
    if getattr(args, "zero_prereq_presets", None) is not None:
        cfg.materials.zero_prereq_presets = bool(args.zero_prereq_presets)
    if getattr(args, "auto_material_presets", None) is not None:
        cfg.materials.auto_material_presets = bool(args.auto_material_presets)
    if getattr(args, "material_preset", None):
        parsed_mp = parse_material_preset_cli_args(args.material_preset)
        cfg.materials.material_presets = {**cfg.materials.material_presets, **parsed_mp}

    # Step 7: Export & Paths
    if getattr(args, "name", ""):
        cfg.name = args.name
    if getattr(args, "blender_exe", ""):
        cfg.paths.blender_exe = args.blender_exe
    if getattr(args, "mode", ""):
        cfg.hd2.output_mode = args.mode
    if getattr(args, "ias_armor", ""):
        cfg.hd2.ias_armor = args.ias_armor
    if getattr(args, "extra_native_armors", None):
        cfg.hd2.extra_native_armors = [str(a).strip() for a in args.extra_native_armors if str(a).strip()]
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
        armors_note = f" [armors={'+'.join(report.native_armors)}]" if len(report.native_armors) > 1 else ""
        print(f"     [Native ZIP] HD2ModManager importable native{armors_note}: {report.native_zip_path}")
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


def _confirm_disclaimer(args: argparse.Namespace, action: str = "build") -> bool:
    """Require one-time confirmation of the permission & liability disclaimer (saved locally)."""
    if is_disclaimer_accepted():
        return True
    print(format_cli_disclaimer(action))
    if getattr(args, "accept_disclaimer", False):
        saved = record_disclaimer_acceptance("cli-flag")
        print(f"[Disclaimer] Confirmed via --accept-disclaimer (v{DISCLAIMER_VERSION}, saved to {saved}).\n")
        return True
    if not sys.stdin.isatty():
        print(
            "Error: first-run disclaimer confirmation is required before producing mod files. "
            "Run in an interactive terminal once or pass --accept-disclaimer to confirm and remember.",
            file=sys.stderr,
        )
        return False
    try:
        answer = input("请输入 YES（或 同意）确认已阅读并遵守上述声明（后续不再重复提示）/ Type YES to continue: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n[Cancelled] 未确认免责声明，已中止操作。", file=sys.stderr)
        return False
    if is_disclaimer_accepted_answer(answer):
        saved = record_disclaimer_acceptance("cli-prompt")
        print(f"[Disclaimer] 已记录首次确认状态 (v{DISCLAIMER_VERSION}): {saved}，后续运行不再重复提示。\n")
        return True
    print("[Cancelled] 未输入 YES 或 同意，已中止操作。", file=sys.stderr)
    return False


def _print_validation_issues(issues: list[ValidationIssue]) -> bool:
    """Print config validation issues. Returns True when at least one error exists."""
    has_err = False
    for iss in issues:
        tag = "[ERROR]" if iss.level == "error" else "[WARN] "
        stream = sys.stderr if iss.level == "error" else sys.stdout
        print(f"{tag} {iss.field}: {iss.message}", file=stream)
        if iss.level == "error":
            has_err = True
    return has_err


def _prompt_quick_menu() -> list[str] | None:
    """Show a concise interactive launcher when invoked without arguments in a TTY."""
    print("\nSkyrimToHD2 交互入口（也可以直接传子命令，如 --help）:")
    print("  [1] 启动桌面 GUI (gui)")
    print("  [2] 运行 6 步终端配置向导 (wizard)")
    print("  [3] 环境只读自检 (doctor)")
    print("  [4] 查看完整 CLI 帮助 (--help)")
    print("  [回车] 退出")
    try:
        choice = input("请选择: ").strip()
    except (EOFError, KeyboardInterrupt):
        return []
    return {
        "1": ["gui"],
        "2": ["wizard"],
        "3": ["doctor"],
        "4": ["--help"],
    }.get(choice, [])


def _collect_doctor_report(cfg: ProjectConfig) -> dict[str, Any]:
    """Build a read-only environment readiness report for users and AI agents."""
    import importlib.util

    from . import __version__

    def _has_mod(name: str) -> bool:
        return importlib.util.find_spec(name) is not None

    repo_root = Path(__file__).resolve().parent.parent
    dotenv_candidates = [Path.cwd() / ".env", repo_root / ".env"]
    found_env = next((str(p) for p in dotenv_candidates if p.is_file()), None)

    def _path_status(val: str, kind: str) -> dict[str, Any]:
        if not val:
            return {"value": "", "exists": False, "status": "unset"}
        p = Path(val)
        ok = p.is_dir() if kind == "dir" else p.is_file()
        return {"value": val, "exists": ok, "status": "ok" if ok else "missing"}

    core_deps = {m: _has_mod(m) for m in ("numpy", "scipy", "PIL")}
    opt_deps = {m: _has_mod(m) for m in ("imagecodecs", "bethkit", "moderngl", "meshopt", "libigl", "pytest")}
    paths = {
        "mo2_root": _path_status(cfg.paths.mo2_root, "dir"),
        "hd2_manager_root": _path_status(cfg.paths.hd2_manager_root, "dir"),
        "hd2_mods_library": _path_status(cfg.paths.hd2_mods_library, "dir"),
        "hd2_game_data": _path_status(cfg.paths.hd2_game_data, "dir"),
        "blender_exe": _path_status(cfg.paths.blender_exe, "file"),
        "ias_root": _path_status(cfg.paths.ias_root, "dir"),
        "texconv": _path_status(cfg.paths.texconv, "file"),
        "hd2mod_exe": _path_status(cfg.paths.hd2mod_exe, "file"),
    }
    bundled_sdk = (repo_root / "third_party" / "hd2sdk_ce" / "__init__.py").is_file()
    core_ok = all(core_deps.values()) and sys.version_info >= (3, 10)
    return {
        "name": "SkyrimToHD2",
        "version": __version__,
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "tkinter": _has_mod("tkinter"),
        "dotenv": found_env,
        "bundled_hd2sdk_ce": bundled_sdk,
        "core_deps": core_deps,
        "optional_deps": opt_deps,
        "paths": paths,
        "core_ok": core_ok,
    }


def main(argv: list[str] | None = None) -> int:
    if argv is None and len(sys.argv) == 1:
        if sys.stdin.isatty():
            picked = _prompt_quick_menu()
            if not picked:
                return 0
            argv = picked
        else:
            argv = ["--help"]

    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.cmd in ("doctor", "check-env"):
        cfg = ProjectConfig.load(args.config) if args.config else ProjectConfig()
        rep = _collect_doctor_report(cfg)
        if args.json:
            print(json.dumps(rep, ensure_ascii=False, indent=2))
        else:
            print(f"SkyrimToHD2 v{rep['version']} | Python {rep['python']} ({rep['platform']})")
            print(f"  .env:              {rep['dotenv'] or 'NOT FOUND (copy .env.example -> .env)'}")
            print(f"  tkinter (GUI):     {'OK' if rep['tkinter'] else 'MISSING'}")
            print(f"  hd2sdk_ce bundle:  {'OK' if rep['bundled_hd2sdk_ce'] else 'MISSING'}")
            print("  Core deps:         " + ", ".join(f"{k}={'OK' if v else 'MISSING'}" for k, v in rep["core_deps"].items()))
            print("  Optional deps:     " + ", ".join(f"{k}={'OK' if v else '-'}" for k, v in rep["optional_deps"].items()))
            print("  External paths:")
            for k, info in rep["paths"].items():
                print(f"    {k:18s} [{info['status']:7s}] {info['value'] or '-'}")
        return 0 if rep["core_ok"] else 1

    if args.cmd == "validate":
        cfg = ProjectConfig.load(args.config)
        issues = cfg.validate(check_paths=not args.no_path_check)
        has_err = any(i.level == "error" for i in issues)
        if args.json:
            print(
                json.dumps(
                    {
                        "config": str(args.config),
                        "ok": not has_err,
                        "error_count": sum(1 for i in issues if i.level == "error"),
                        "warning_count": sum(1 for i in issues if i.level == "warning"),
                        "issues": [i.to_dict() for i in issues],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            if not issues:
                print(f"[OK] Config validation passed: {args.config}")
            else:
                print(f"Validation results for {args.config}:")
                _print_validation_issues(issues)
                print(f"Summary: {'FAILED' if has_err else 'PASSED'} ({sum(1 for i in issues if i.level == 'error')} error(s), {sum(1 for i in issues if i.level == 'warning')} warning(s))")
        return 1 if has_err else 0

    if args.cmd == "list-presets":
        cfg = ProjectConfig.load(args.config) if args.config else ProjectConfig()
        vfs = Mo2Vfs(cfg)
        presets = discover_all_presets(vfs)
        flt = args.filter.lower()
        items = [p for p in presets.values() if not flt or flt in p.name.lower()]
        items.sort(key=lambda p: p.name.lower())
        if args.json:
            print(
                json.dumps(
                    [
                        {
                            "name": pr.name,
                            "big_sliders": len(pr.big),
                            "small_sliders": len(pr.small),
                            "source_xml": str(pr.source_xml),
                        }
                        for pr in items
                    ],
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        print(f"Found {len(items)} BodySlide presets in MO2:")
        for pr in items:
            print(f"  - {pr.name:36s} (big={len(pr.big):3d}, small={len(pr.small):3d})  {pr.source_xml}")
        return 0

    if args.cmd == "list-material-presets":
        flt = (args.filter or "").strip().lower()
        presets = list_material_presets(args.category or None)
        if flt:
            presets = [
                pr
                for pr in presets
                if flt in pr.name.lower()
                or flt in pr.label_zh.lower()
                or flt in pr.description_zh.lower()
                or any(flt in al.lower() for al in pr.aliases)
            ]
        if args.json:
            print(
                json.dumps(
                    [
                        {
                            "name": pr.name,
                            "category": pr.category,
                            "requires_prereq": bool(pr.requires_prereq),
                            "label_zh": pr.label_zh,
                            "description_zh": pr.description_zh,
                            "aliases": list(pr.aliases),
                        }
                        for pr in presets
                    ],
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        print(f"Found {len(presets)} HD2 material presets:")
        for pr in presets:
            prereq_tag = "prereq" if pr.requires_prereq else "0-prereq"
            alias_str = f" (aliases: {', '.join(pr.aliases)})" if pr.aliases else ""
            print(f"  - {pr.name:16s} [{pr.category:11s} | {prereq_tag:8s}] {pr.label_zh} — {pr.description_zh}{alias_str}")
        return 0

    if args.cmd == "list-material-profiles":
        flt = (args.filter or "").strip().lower()
        profiles = list_outfit_material_profiles()
        if flt:
            profiles = [
                pr
                for pr in profiles
                if flt in pr.name.lower()
                or flt in pr.label_zh.lower()
                or flt in pr.description_zh.lower()
                or any(flt in h.lower() for h in pr.outfit_hints)
                or any(flt in al.lower() for al in pr.aliases)
            ]
        if args.json:
            print(
                json.dumps(
                    [
                        {
                            "name": pr.name,
                            "zero_prereq": bool(pr.zero_prereq),
                            "emissive_anim_mode": pr.emissive_anim_mode,
                            "label_zh": pr.label_zh,
                            "description_zh": pr.description_zh,
                            "aliases": list(pr.aliases),
                            "outfit_hints": list(pr.outfit_hints),
                            "presets_used": sorted(set(pr.preset_map.values())),
                            "rule_count": len(pr.preset_map),
                        }
                        for pr in profiles
                    ],
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        print(f"Found {len(profiles)} curated outfit material profiles:")
        for pr in profiles:
            prereq_tag = "0-prereq" if pr.zero_prereq else "prereq"
            used_presets = sorted(set(pr.preset_map.values()))
            alias_str = f" (aliases: {', '.join(pr.aliases)})" if pr.aliases else ""
            em_str = f" | emissive={pr.emissive_anim_mode}" if pr.emissive_anim_mode else ""
            print(f"  - {pr.name:18s} [{prereq_tag:8s}{em_str}] {pr.label_zh}{alias_str}")
            print(f"      {pr.description_zh}")
            print(f"      Presets used ({len(pr.preset_map)} rules): {', '.join(used_presets)}")
        return 0

    if args.cmd == "recommend-materials":
        cfg = ProjectConfig.load(args.config)
        # Preview exactly what `build` would apply: the heuristic tier only runs when the config
        # enables `auto_material_presets` (off by default), unless the user forces it with `--auto`.
        eff_auto = bool(getattr(args, "force_auto", False)) or bool(cfg.materials.auto_material_presets)
        if args.no_auto:
            eff_auto = False
        report = inspect_config_materials(
            cfg,
            profile_override=args.profile,
            zero_prereq_override=args.zero_prereq,
            auto_presets=eff_auto,
        )
        if args.write:
            saved = apply_material_recommendations_to_config(
                args.config,
                report,
                write_mode=args.write_mode,
            )
            report["written_config"] = str(saved)
            report["write_mode"] = args.write_mode
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(format_material_recommendations(report))
            if args.write:
                print(f"\n[OK] Updated local config ({args.write_mode}): {args.config}")
            elif report.get("upgraded_count", 0) > 0:
                prof_hint = f" --profile {report['profile']}" if report.get("profile") else ""
                print(
                    f"\n[TIP] Dry-run only. To apply to this config run:\n"
                    f"      python -m skyrim_to_hd2 recommend-materials -c \"{args.config}\"{prof_hint} --write"
                )
        return 0

    if args.cmd == "list-ias-armors":
        cfg = ProjectConfig.load(args.config) if args.config else ProjectConfig()
        armors = list_ias_armors(cfg)
        flt = args.filter.lower()
        items = [a for a in armors if not flt or flt in a["code"].lower() or flt in a["body_label"].lower()]
        if args.json:
            print(json.dumps(items, ensure_ascii=False, indent=2))
            return 0
        print(f"Found {len(items)} IAS-compatible vanilla armors:")
        for a in items:
            print(f"  - {a['code']:8s} | {a['body_label']:22s} | body={a['body_archive']} ({a['body_units']:2d}u) | helmet={a['helmet_archive']} ({a['helmet_units']}u)")
        return 0

    if args.cmd == "list-vrc-meshes":
        cfg = ProjectConfig.load(args.config) if args.config else ProjectConfig()
        work = Path(args.work_dir)
        res = resolve_vrc_source(args.source, work_dir=work, fbx_hint=args.fbx_hint)
        man = run_vrc_import(
            res["fbx_path"],
            work,
            blender_exe=cfg.paths.blender_exe,
        )
        tex_map = {
            m: match_texture_for_material(m, res["textures"].values())
            for mesh in man["meshes"]
            for m in mesh["materials"]
            if m
        }
        if args.json:
            print(json.dumps({"source": res, "manifest": man, "texture_map": tex_map}, ensure_ascii=False, indent=2))
            return 0
        print(f"VRC source: {res['fbx_path']}  (bones={man['bone_count']}, armature={man['armature']})")
        print(f"Textures: {len(res['textures'])} PNG in {res['texture_dir'] or '(none)'}")
        print(f"Meshes ({len(man['meshes'])}):")
        for m in man["meshes"]:
            sk = ""
            if m["shape_keys"]:
                names = m.get("shape_key_names") or []
                shown = ", ".join(names[:8]) + (f" …(+{len(names) - 8})" if len(names) > 8 else "")
                sk = f" shape_keys={m['shape_keys']}" + (f"[{shown}]" if shown else "")
            wt = f" weights={m['weight_bone_count']}" if m["has_weights"] else " weights=0"
            print(f"  - {m['name']:28s} {m['n_verts']:6d}v / {m['n_tris']:6d}t{sk}{wt}  mats={m['materials']}")
        if tex_map:
            print("Material -> texture:")
            for mat_name, tex in sorted(tex_map.items()):
                print(f"  - {mat_name:24s} -> {Path(tex).name if tex else '(unmatched)'}")
        return 0

    if args.cmd == "list-hd2-mods":
        cfg = ProjectConfig.load(args.config) if args.config else ProjectConfig()
        mods = discover_hd2_base_mods(Path(cfg.paths.hd2_mods_library), args.filter)
        if args.json:
            print(json.dumps(mods, ensure_ascii=False, indent=2))
            return 0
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
        if args.json:
            print(json.dumps(mods, ensure_ascii=False, indent=2))
            return 0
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

    if args.cmd == "gui":
        from .gui import launch_gui
        return launch_gui(args.config)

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
            if _print_validation_issues(cfg2.validate(check_paths=True)):
                return 2
            if not _confirm_disclaimer(args, "select --build"):
                return 2
            report = run_pipeline(cfg2)
            _print_build_report(report)
        return 0

    if args.cmd in ("wizard", "interactive"):
        cfg = _load_or_make_config(args)
        out_cfg = args.output or args.config or ""
        saved = run_interactive_wizard(cfg, out_cfg)
        if args.build:
            cfg2 = ProjectConfig.load(saved)
            if _print_validation_issues(cfg2.validate(check_paths=True)):
                return 2
            if not _confirm_disclaimer(args, "wizard --build"):
                return 2
            report = run_pipeline(cfg2)
            _print_build_report(report)
        else:
            try:
                next_act = input("\n下一步操作: [i] 运行 inspect 只读预检 / [b] 立即执行 build 构建 / [回车] 保存并退出: ").strip().lower()
            except EOFError:
                next_act = ""
            if next_act == "i":
                cfg2 = ProjectConfig.load(saved)
                info = inspect_project(cfg2)
                info["validation"] = [i.to_dict() for i in cfg2.validate(check_paths=True)]
                print(json.dumps(info, ensure_ascii=False, indent=2))
            elif next_act == "b":
                cfg2 = ProjectConfig.load(saved)
                if _print_validation_issues(cfg2.validate(check_paths=True)):
                    return 2
                if not _confirm_disclaimer(args, "wizard build"):
                    return 2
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
        info["validation"] = [i.to_dict() for i in cfg.validate(check_paths=True)]
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "repair-anim-patch":
        import tempfile

        from .ias_exporter import parse_patch_toc

        patch = Path(args.patch)
        if not patch.is_file():
            print(f"Error: patch not found: {patch}", file=sys.stderr)
            return 2
        if not _confirm_disclaimer(args, "repair-anim-patch"):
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
        if not _confirm_disclaimer(args, "refresh-prereq"):
            return 2
        game_data = Path(cfg.paths.hd2_game_data)
        out_dir = Path(cfg.output_dir)
        fingerprint = game_build_fingerprint(game_data)
        built = build_translucent_prerequisite_zip(
            output_zip=out_dir / f"{cfg.name}_prereq_ee6b1ba7e22d71ed.zip",
            game_data_dir=game_data,
            hd2mod_exe=Path(cfg.paths.hd2mod_exe) if cfg.paths.hd2mod_exe else None,
            cache_dir=out_dir / "_work" / "_tex_cache" / "_carrier_cache",
            force_refresh_render_config=True,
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
        if args.import_target:
            cfg.hd2.import_target = args.import_target
        if args.import_replace is not None:
            cfg.hd2.import_replace = args.import_replace
        if args.import_restart_manager is not None:
            cfg.hd2.import_restart_manager = args.import_restart_manager
        if args.add_to_profile:
            cfg.hd2.add_to_profile = args.add_to_profile
        if args.compress:
            cfg.hd2.package_compression = args.compress
        if args.compress_level is not None:
            cfg.hd2.package_compression_level = args.compress_level
        if args.compress_7z_level is not None:
            cfg.hd2.package_compression_7z_level = args.compress_7z_level
        if args.compress_7z_dict:
            cfg.hd2.package_compression_7z_dict = args.compress_7z_dict
        if args.compress_remove_zip:
            cfg.hd2.package_compression_keep_zip = False

        issues = cfg.validate(check_paths=True)
        if _print_validation_issues(issues):
            return 2

        if not _confirm_disclaimer(args, "build"):
            return 2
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
