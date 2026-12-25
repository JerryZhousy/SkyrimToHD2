"""Configuration schema and defaults for SkyrimToHD2."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json
import os
from pathlib import Path
import shutil
from typing import Any

_DOTENV_LOADED = False


def _load_dotenv() -> None:
    """Load key=value pairs from `.env` in CWD or repo root without overriding existing env vars."""
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True
    candidates = [Path.cwd() / ".env", Path(__file__).resolve().parent.parent / ".env"]
    for env_path in candidates:
        if not env_path.is_file():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
        except OSError:
            pass
        break


def _env_str(key: str, default: str = "") -> str:
    _load_dotenv()
    val = os.environ.get(key, "").strip()
    return val if val else default


def _detect_dir(env_key: str, *candidates: str) -> str:
    val = _env_str(env_key)
    if val:
        return val
    for c in candidates:
        if c and Path(c).is_dir():
            return c
    return ""


def _detect_exe(env_key: str, exe_name: str, *candidates: str) -> str:
    val = _env_str(env_key)
    if val:
        return val
    found = shutil.which(exe_name) if exe_name else None
    if found:
        return found
    for c in candidates:
        if c and Path(c).is_file():
            return c
    return ""


def _detect_blender() -> str:
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    blender_root = Path(pf) / "Blender Foundation"
    candidates: list[str] = []
    if blender_root.is_dir():
        for sub in sorted(blender_root.glob("Blender*"), reverse=True):
            candidates.append(str(sub / "blender.exe"))
    return _detect_exe("SKYRIM_TO_HD2_BLENDER_EXE", "blender", *candidates)


@dataclass
class PathsConfig:
    mo2_root: str = field(default_factory=lambda: _env_str("SKYRIM_TO_HD2_MO2_ROOT"))
    mo2_profile: str = field(default_factory=lambda: _env_str("SKYRIM_TO_HD2_MO2_PROFILE"))  # empty = auto-detect latest/default profile
    skyrim_data: str = field(default_factory=lambda: _env_str("SKYRIM_TO_HD2_SKYRIM_DATA"))  # optional base Skyrim Data folder for BSA fallback
    hd2_manager_root: str = field(default_factory=lambda: _env_str("SKYRIM_TO_HD2_HD2_MANAGER_ROOT"))
    hd2_game_data: str = field(
        default_factory=lambda: _detect_dir(
            "SKYRIM_TO_HD2_HD2_GAME_DATA",
            r"C:\Program Files (x86)\Steam\steamapps\common\Helldivers 2\data",
        )
    )
    ias_root: str = field(default_factory=lambda: _env_str("SKYRIM_TO_HD2_IAS_ROOT"))
    texconv: str = field(default_factory=lambda: _detect_exe("SKYRIM_TO_HD2_TEXCONV", "texconv"))
    hd2mod_exe: str = field(default_factory=lambda: _detect_exe("SKYRIM_TO_HD2_HD2MOD_EXE", "hd2mod"))
    erin_mod: str = field(default_factory=lambda: _env_str("SKYRIM_TO_HD2_ERIN_MOD"))
    body_3ba_mod: str = field(default_factory=lambda: _env_str("SKYRIM_TO_HD2_BODY_3BA_MOD"))
    xpmsse_mod: str = field(default_factory=lambda: _env_str("SKYRIM_TO_HD2_XPMSSE_MOD"))
    hd2_mods_library: str = field(
        default_factory=lambda: _detect_dir(
            "SKYRIM_TO_HD2_HD2_MODS_LIBRARY",
            r"C:\Program Files (x86)\Steam\steamapps\common\HD2ModManager\mods",
        )
    )
    blender_exe: str = field(default_factory=_detect_blender)


@dataclass
class BodyConfig:
    preset: str = "hd2_mod"  # Route 1: "vrc_ias_pack" | "vrc_fbx"  |  Route 2: "hd2_mod" (default)
    base_hd2_mod: str = ""  # Route 2: existing HD2 character mod name/substring/path in hd2_mods_library (empty = must be specified)
    base_hd2_material_mod: str = ""  # Optional explicit `-材质包` path (auto-detected when empty)
    surface_fit_strength: float = 1.0  # Cross-body smooth cage fitting strength in Blender (0.0..1.5)
    clearance_mm: float = 3.2  # Minimum skin anti-clipping clearance in millimeters during Blender fit
    bodyslide_preset: str = "Default Curvy 3BA"  # BodySlide SliderPreset name or .xml path; "" / "none" disables morphing
    weight: str = "100"  # "100" (="1", big) | "0" (small) | or "0".."100" continuous weight
    include_hands: bool = True
    include_feet: bool = True
    auto_hide_feet_for_boots: bool = True  # Auto-skip bare flat femalefeet when outfit includes boots (slot 37)
    cull_hidden_triangles: bool = False  # Default False: keeps bare skin under lace/cutout clothes & fingerless gloves intact!
    cull_margin: float = 0.15  # Tight clearance when cull_hidden_triangles=True
    skin_tint_rgb: list[float] | None = None  # optional override [r, g, b] in 0..1; None = auto match head
    custom_body_nif: str = ""
    custom_hands_nif: str = ""
    custom_feet_nif: str = ""
    custom_skeleton_nif: str = ""
    # Route 1B (body.preset = "vrc_fbx"): VRChat FBX / zip as standalone base-body source.
    vrc_fbx: str = ""  # Path to a .fbx, a .zip containing FBX+PNG, or a folder
    vrc_texture_dir: str = ""  # Optional PNG folder override (auto: zip PNG/, else FBX sibling)
    vrc_mesh_map: dict = field(default_factory=dict)  # {"body": [...], "head": [...], "hair": [...]}
    vrc_shape_keys: dict = field(default_factory=dict)  # {shape_key_name: value} baked before export; e.g. {"Breasts_Big": 1.0}
    vrc_physbones: str = "basic"  # "none" | "basic" | "full"
    vrc_texture_scale: int = 2048  # Max texture edge length when compiling HD2 materials
    vrc_fit_body: bool = True  # Shrink-wrap VRC body onto a 3BA reference body (outfit's intended shape)
    vrc_fit_clearance_mm: float = 2.5  # Inward clearance below the reference body surface (mm)
    vrc_fit_smooth_iters: int = 12  # Laplacian smoothing iterations on the fit displacement field
    vrc_hide_feet_in_boots: bool = True  # Drop VRC bare-foot triangles when the outfit ships closed boots
    # Route 1A (body.preset = "vrc_ias_pack"): VRC FBX -> `hd2mod ias pack source` body -> Route 2 outfit fitting.
    vrc_ias_generator_dir: str = ""  # Optional extracted Generator.zip dir (--ias); auto-extracted when empty
    vrc_ias_rig_gender: str = "female"  # --rig-gender for `hd2mod ias pack source`
    vrc_base_only: bool = False  # Base-only mode: stop after staging the `-本体/-头/-材质包` base mod (no outfit build)
    vrc_base_out_dir: str = ""  # Destination library dir for base-only mode (e.g. <repo>/source/vrc_bases); empty = output_dir/vrc_ias_base
    vrc_archive_password: str = ""  # Optional password for encrypted .7z VRC archives
    vrc_bone_rename: dict = field(default_factory=dict)  # {old_bone_name: new_bone_name} applied when stripping the FBX for ias pack (e.g. "Left elbow" -> "ValveBiped.Bip01_L_Forearm")
    # Route 1B VRC outfit (body.preset = "vrc_fbx" + vrc_outfit_fbx): use a VRChat outfit instead of a Skyrim outfit.
    vrc_outfit_fbx: str = ""  # .rar / .zip / .7z / folder / .unitypackage / .fbx
    vrc_outfit_avatar: str = ""  # Avatar variant inside multi-avatar outfit archives
    vrc_outfit_color: str = "White"  # Color / prefab / material variant inside the outfit package
    vrc_outfit_meshes: list[str] = field(default_factory=list)  # Optional mesh whitelist (empty = every FBX mesh)
    vrc_outfit_exclude_meshes: list[str] = field(default_factory=list)  # Mesh names to skip
    vrc_outfit_materials: dict = field(default_factory=dict)  # Optional {material_slot: png_path} override
    vrc_liltoon_shaders: bool = True  # Compile VRC .mat lilToon shader properties (toon/rim/backlight/matcap/cutout) natively in HD2


@dataclass
class HeadConfig:
    jslot: str = ""  # Path to RaceMenu .jslot preset (e.g. my_preset.jslot) — loads exact head/hair/eyes/brows/sculpt!
    hair_override_jslot: str = ""  # Optional .jslot path whose hairstyle (type=3) & hairColor override the base preset's hair
    eye_diffuse_override: str = ""  # Optional eye iris DDS path override (e.g. Erin New3DEyeColors blue eyes)
    chargen_nif: str = ""  # Path to RaceMenu CharGen exported .nif (used if jslot is empty)
    chargen_facetint_dds: str = ""  # Auto-detected sibling .dds if empty
    fallback_eye_dds: str = field(default_factory=lambda: _env_str("SKYRIM_TO_HD2_FALLBACK_EYE_DDS"))
    skip_eye_overlay: bool = True  # Skip wet/cornea transparent shells that turn opaque in HD2
    skip_mouth_interior: bool = False  # Keep teeth/mouth by default or skip to save tris
    align_neck_seam: bool = True  # Weld & smooth head neck boundary cleanly onto body neck ring
    head_scale: float = 1.0  # Additional head scale factor
    hair_tint_rgb: list[float] | None = None  # Override hair tint [r, g, b] 0..1 if needed
    extra_head_nifs: list[str] = field(default_factory=list)  # Optional ears / tail / hair NIFs


@dataclass
class OutfitConfig:
    mod_dir: str = ""  # Path to MO2 outfit mod directory
    bodyslide_preset: str = ""  # Empty = inherit body.bodyslide_preset; e.g. "Default Curvy 3BA" or "none"
    weight: str = "100"  # "100" (="1", big) | "0" (small) | or "0".."100"
    color_variant: str = ""  # Optional color variant suffix/name (e.g. "BrownBlackRed", "BlackLatex", "ScifiBlack")
    texture_overrides: dict[str, str] = field(default_factory=dict)  # Optional per-part/shape diffuse DDS override
    include_nifs: list[str] = field(default_factory=list)  # Optional explicit list / glob substrings
    exclude_nifs: list[str] = field(default_factory=list)  # Substrings to exclude
    exclude_shapes: list[str] = field(default_factory=list)  # Shape names to exclude (e.g. duplicate 3BA body inside outfit)
    deduplicate_embedded_body: bool = True  # If outfit embeds a body mesh, prefer outfit's or base body cleanly
    toggleable_parts: list[str] = field(default_factory=list)  # Part/shape name substrings exported as toggleable VPK bodygroups
    zap_sliders: list[str] = field(default_factory=list)  # Optional BodySlide zap slider names to force-enable (e.g. ["Hide Straps"])


@dataclass
class RigConfig:
    repose_to_tpose: bool = True  # Critical fix for Skyrim A-pose -> ValveBiped T-pose
    align_arms_to_ramune: bool = True  # Match Ramune/L4D2 gold-standard shoulder & 50/50 upper/forearm ratios so vpk2patch never crushes sleeves
    use_dqs: bool = True  # Dual Quaternion Skinning for smooth shoulder/elbow/wrist repose
    shoulder_weight_fix: bool = True  # PR #35: redistribute bloated shoulder weight toward clavicle/trunk
    knee_joint_refit: bool = True  # PR #35: forward +Y knee depth alignment & asymmetric knee weight blend
    shoulder_twist_reweight: bool = False  # PR #35 experimental: split shoulder weight onto shoulder_twist
    leg_refit: bool = False  # Route A vpk2patch optional `--leg-refit on` (compress legs to lift sole)
    ias_custom_skeleton: bool = True  # Write genuine Skyrim female skeleton proportions & posture directly into IAS Units & .rigbin
    ias_scale: float = 1.0  # Metric scale multiplier on Skyrim skeleton for IAS custom rig (1.0 = exact Skyrim female height)
    ias_posture_strength: float = 1.0  # Strength (0.0..1.5) of Skyrim feminine lumbar poise & sleek leg stance in IAS custom rig
    ias_preserve_twist_bones: bool = True  # Map Skyrim UpperarmTwist1/2 & ForearmTwist1/2 to HD2 shoulder_twist & hand_twist in IAS
    ias_breast_butt_physics: bool = True  # Preserve Breast & Butt bones as simulated .hd2phys spring chains in IAS
    ias_breast_physics: bool = True  # Enable `phys_breast_l/r` chains when `ias_breast_butt_physics` is True
    ias_body_colliders: bool = True  # Emit head/chest/hips/thigh sphere colliders in IAS .hd2phys to prevent hair/skirt clipping
    export_jigglebones: bool = True  # Export HDT-SMP / physics bones as STUDIO_PROC_JIGGLE for HD2IntegratedArmorSystem
    jiggle_max_bones: int = 48  # Max extra jiggle bones (keeps HD2 unit palette safe)
    jiggle_stiffness: float = 180.0
    jiggle_damping: float = 12.0
    jiggle_pitch_limit: float = 35.0
    jiggle_yaw_limit: float = 35.0
    # Dedicated breast (乳摇) spring chain, decoupled from the generic `jiggle_*` values above
    # (those stay in charge of hair / skirt / straps / sleeves). Tuned against the IAS C++ solver
    # for the posterior-ribcage pivot (`~27 cm` lever to apex): light gravity preserves the
    # pre-sculpted resting silhouette (`~0.7 cm` settle), while `k=14.0 / d=0.48 / 10 deg`
    # separates gentle walking from vigorous sprinting and settles in 2-3 soft bounces.
    breast_physics_stiffness: float = 14.0  # Spring stiffness of `phys_breast_l/r` chains
    breast_physics_damping: float = 0.48  # Damping (0.48 separates walk vs sprint without ringing)
    breast_physics_gravity: float = -0.45  # Subtle downward settle (m/s^2 in chain space)
    breast_physics_limit_deg: float = 10.0  # Cone half-angle of the root anchor joint
    breast_physics_radius: float = 0.035  # Self-collision sphere radius of each bust joint
    breast_physics_weight: float = 0.90  # Max weight fraction stolen from chest/spine2 per vertex
    uniform_scale: float = 0.0  # 0 = standard Skyrim-to-Source inches (0.5625); HD2 vpk2patch auto-scales height
    hand_palm_down: bool = True  # Align palms facing -Z and thumbs +Y in T-pose for HD2 Retargeter
    # Rigid breast attachment (nipple toy/cover, `phys_tag == 6`) resting orientation. 0/0 keeps the
    # piece aligned with the target breast surface normal; non-zero tilts it away from that normal,
    # which is what Skyrim 3BA-authored cups usually need on a rounder, forward-facing HD2 bust.
    breast_attach_out_deg: float = 0.0  # Swing each side outward (away from the sternum) in degrees
    breast_attach_down_deg: float = 0.0  # Pitch each side downward in degrees
    breast_attach_protrusion_mm: float = 8.0  # How far the attachment face stands off the breast skin
    # Slide the glove's distal strap end (the small loop at the finger base) along the hand axis so it
    # actually encircles the base hand's fingers. Gloves are authored around the Skyrim hand; over a
    # shorter/differently spread HD2 hand the loop stops above the finger roots and reads as "the ring
    # never slipped onto the fingers". Positive = toward the fingertips.
    hand_strap_shift_mm: float = 0.0


@dataclass
class MaterialConfig:
    max_texture_size: int = 2048  # Cap texture resolution (e.g., 1024 or 2048)
    convert_msn_to_tsn: bool = True  # Convert face _msn.dds into high-pass tangent-space normal map for crisp features
    include_normal_maps: bool = True  # Include tangent-space _n.dds normal maps for clothing
    flip_normal_green: bool = False  # Skyrim SE _n.dds is DirectX (-Y); HD2 SourceMaterialConverter handles normal orientation
    semi_transparent_dither: bool = True  # Emit $alphatest 1 + $allowalphatocoverage 1 for alpha-blended garments
    alpha_test_threshold: float = 0.45
    bake_vertex_colors: bool = True
    bake_hair_tint: bool = True
    bake_facetint: bool = True
    # Native DXBC premultiplied-alpha translucent latex renderer
    native_translucent_latex: bool = True  # Auto-upgrade continuous alpha_blend latex/PVC parts to native premultiplied shader
    latex_translucent_prereq_zip: bool = True  # Export shared render_config (0xee6b1ba7e22d71ed) prerequisite ZIP when native_latex is built
    latex_use_prereq_queues: bool = True  # Route to s2h_translucent_{world,ui,thumb} (False -> zero-prereq fallback queues)
    latex_shapes: list[str] = field(default_factory=list)  # Explicit shape/material substrings to force native_latex
    latex_base_alpha_scale: float = 1.0  # Multiplier on continuous alpha texture [0..1]
    latex_edge_alpha: float = 0.90  # Grazing-angle Fresnel optical thickness ceiling
    latex_fresnel_power: float = 2.6  # Fresnel edge rolloff exponent
    latex_fresnel_strength: float = 1.0  # Strength of grazing-angle opaquing [0..1]
    latex_specular_boost: float = 0.90  # Un-attenuated dielectric clearcoat specular intensity
    latex_specular_preserve: float = 0.92  # How strongly bright reflections resist alpha darkening [0..1]
    latex_clearcoat_roughness: float = 0.10  # Clearcoat highlight tightness (~0.06 wet .. 0.25 satin)
    latex_rim_boost: float = 0.05  # Grazing rim sheen intensity
    latex_rim_power: float = 3.2  # Grazing rim sheen exponent
    latex_double_sided: bool = True  # Disable backface culling for semi-transparent latex shells
    # Native GPU realtime emissive animation (breathing pulse + flowing wave + scanline/flicker/rainbow)
    # evaluated inside the DXBC pixel shaders, so world / armory-UI / thumbnail all read live `global_viewport.time`.
    native_animated_emissive: bool = True  # Upgrade emissive decals & tech patterns to animated native shaders
    emissive_anim_mode: str = "pulse_wave"  # "none" | "pulse" | "wave" | "pulse_wave" | "scanline" | "flicker" | "rainbow"
    emissive_pulse_speed: float = 2.2  # rad/s breathing frequency
    emissive_pulse_min: float = 0.28  # Breathing floor as a fraction of full emissive [0..1]
    emissive_wave_speed: float = 0.75  # cycles/s flowing wave speed
    emissive_wave_freq: float = 4.5  # Spatial ripple frequency along `emissive_wave_dir`
    emissive_wave_dir: list[float] = field(default_factory=lambda: [0.25, 1.0])  # UV-space wave direction
    emissive_wave_strength: float = 0.65  # Flowing wave blend strength [0..1]
    emissive_gain: float = 1.0  # Global multiplier on computed emissive intensity (tune down when the game brightens emissive)
    emissive_gain_uniform: float = 1.0  # Extra multiplier for whole-surface self-illum (no glow mask); 0 keeps the surface unlit
    emissive_toc_intensity: float = 0.0  # Value written into the material TOC emissive variable (0.0 matches vanilla carrier; animated PS writes r7 directly)
    # Material diversity preset system:
    # - `material_profile`: optional curated outfit-level profile name (see `list-material-profiles`),
    #   e.g. `cat_walker`, `dark_rebel`, `nightveil_trancer`, `evilfall_re`, `evilfall_re_cyber`.
    #   Empty string keeps existing builds 100% unchanged.
    # - `zero_prereq_presets`: enforce opaque-only resolution (never promote shapes to `native_latex` /
    #   `prereq_ee6b1ba7e22d71ed.zip`). Automatically enabled by zero-prereq profiles like `cat_walker` / `dark_rebel`.
    # - `material_presets`: explicit substring/shape (or "*") -> preset name (see `list-material-presets`),
    #   spanning translucent workshop shaders (`latex`, `black_latex`, `stocking`, `silk_sheer`, `lace_sheer`,
    #   `iridescent_pvc`, `crystal_glass`, `hologram`), zero-prereq opaque PBR (`patent_leather`, `leather`,
    #   `velvet`, `satin`, `chrome_metal`, `brushed_metal`, `porcelain`, `cyber_glitch`), and GPU-animated
    #   emissive (`neon_pulse`, `neon_wave`, `neon_rainbow`, `neon_flicker`).
    # - `material_preset_params`: optional per-part / per-preset parameter fine-tuning dict.
    # - `auto_material_presets`: automatically infer surface finishes from Skyrim NIF shader flags, masks & names.
    material_profile: str = ""
    zero_prereq_presets: bool = False
    auto_material_presets: bool = False
    material_presets: dict[str, str] = field(default_factory=dict)
    material_preset_params: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class Hd2Config:
    output_mode: str = "both"  # "both" (IAS dual-package + native) | "ias" (IAS patch + .hd2irpack.zip) | "native" (native skeleton only)
    ias_armor: str = "DP-8"  # Target vanilla armor code for IAS dual-package (e.g. DP-8, AC-1, B-08, CE-101, TG-8)
    # Extra target vanilla armor codes (e.g. ["O-3"]) whose vanilla Units are ALSO replaced inside the
    # SAME single native `9ba626afa44a3aa3.patch_0` (multi-armor native pack). `ias_armor` stays the
    # primary armor for the IAS track, previews, naming and report; these only widen the `native` track.
    # Only supported on cross-armor route-B builds; duplicate/primary codes are ignored.
    extra_native_armors: list[str] = field(default_factory=list)
    package_as_zip: bool = True  # Default: package outputs as directly importable .zip archives (with HD2ModManager manifest.json)
    keep_unpacked: bool = False  # If False (default), keep intermediate unpacked files neatly under _work/
    lift_sole_to_ground: bool = True  # Feather-lift legs/feet after vpk2patch so heels stand on Z=0 instead of sinking -9cm underground
    shoulder_drop_m: float = 0.0  # Source skeleton now aligns directly to Ramune shoulder/arm ratios (set >0 only for fine manual drop)
    run_vpk2patch: bool = True
    embed_physbones: bool = True
    auto_import: bool = False  # If True, run hd2mod import inspect/plan/validate (and apply if confirm_import=True)
    confirm_import: bool = False
    add_to_profile: str = ""  # e.g. "active"
    # Which built package goes into the HD2ModManager library when auto-import runs:
    # "auto" = the IAS package (IAS 2.0 single ZIP when produced, else the 1.x patch) when an IAS
    # track exists, otherwise the native package; the translucent prerequisite zip is always added
    # on top because it never collides with an armor slot.
    import_target: str = "auto"  # "auto" | "ias" | "ias2" | "ias_patch" | "native" | "all" | "none"
    # IAS package format:
    # "auto"  = IAS 2.0 single ZIP when `hd2mod.exe` + `<ias_root>/app/Assets/Patch/Worker.zip`
    #           are both present, otherwise fall back to the 1.x patch + .hd2irpack.zip pair.
    # "v2"    = force the IAS 2.0 single ZIP (a failed `convert2` marks the build as failed).
    # "v1"    = keep only the 1.x pair.
    # "both"  = emit the 1.x pair AND the IAS 2.0 single ZIP.
    ias_format: str = "auto"  # "auto" | "v2" | "v1" | "both"
    # Author name embedded into the .hd2irpack.zip root `mod_info.json` (IAS 2.0 `credits.py`).
    author: str = "SkyrimToHD2"
    # `hd2mod import apply` only ever ADDS a library node, so a rebuild would pile up `_2`
    # copies. When true, any existing Mod whose display name equals the incoming manifest
    # `Name` is deleted (plan-gated) right before the new package is imported.
    import_replace: bool = True
    # `hd2mod import apply` refuses to write while HD2ModManager is running. When true the
    # importer closes every manager instance, imports, then starts it again (only if it was
    # open in the first place). The game is never touched — a running helldivers2.exe still
    # aborts the import instead of being killed.
    import_restart_manager: bool = True
    # Post-build recompression of the emitted *.zip packages (see skyrim_to_hd2/pack.py):
    # "off"   = keep exactly what the writers produced (default, deflate level 1 for speed)
    # "zip9"  = rewrite every *.zip in place at zlib level 9 (same ZIP container, ~5-9% smaller)
    # "lzma2" = additionally emit a sibling *.7z (LZMA2, solid); HD2ModManager imports .7z directly
    # "both"  = zip9 first, then the .7z sibling
    package_compression: str = "off"  # "off" | "zip9" | "lzma2" | "both"
    package_compression_level: int = 9  # zlib level for "zip9"
    # LZMA2 preset for the "lzma2" sibling. Defaults sit on the knee of the curve measured on
    # Sample 320.9 MB payload: -mx=5 + 8 MB dict = 6.6 s / 45.6 MB, versus
    # -mx=9 (128 MB dict) = 30.6 s / 42.8 MB. -mx=3 is 4.8 s / 50.7 MB if even that is too slow.
    package_compression_7z_level: int = 5
    package_compression_7z_dict: str = "8m"
    # "lzma2"/"both" keep the .zip next to the .7z so auto-import still has a .zip to apply.
    package_compression_keep_zip: bool = True
    vpk2patch_extra_args: list[str] = field(default_factory=list)


@dataclass
class PreviewConfig:
    enabled: bool = True
    width: int = 720
    height: int = 720
    render_source_pose: bool = True
    render_hd2_post_retarget: bool = True
    # Extra diagnostic sheets: "fit" (garment/skin distance heat map) and "normals" (winding check).
    diagnostics: list[str] = field(default_factory=list)


_VALID_ROUTES = ("hd2_mod", "vrc_ias_pack", "vrc_fbx")
_VALID_OUTPUT_MODES = ("both", "ias", "native")
_VALID_IAS_FORMATS = ("auto", "v2", "v1", "both")
_VALID_IMPORT_TARGETS = ("auto", "ias", "ias2", "ias_patch", "native", "all", "none")
_VALID_COMPRESSIONS = ("off", "zip9", "lzma2", "both")
_VALID_EMISSIVE_MODES = ("none", "pulse", "wave", "pulse_wave", "scanline", "flicker", "rainbow")


@dataclass
class ValidationIssue:
    """A single config validation diagnostic emitted by `ProjectConfig.validate()`."""

    level: str  # "error" | "warning"
    field: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"level": self.level, "field": self.field, "message": self.message}


@dataclass
class ProjectConfig:
    name: str = "skyrim_to_hd2_outfit"
    output_dir: str = field(default_factory=lambda: _env_str("SKYRIM_TO_HD2_OUTPUT_DIR", "out/skyrim_to_hd2_outfit"))
    paths: PathsConfig = field(default_factory=PathsConfig)
    body: BodyConfig = field(default_factory=BodyConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    outfit: OutfitConfig = field(default_factory=OutfitConfig)
    rig: RigConfig = field(default_factory=RigConfig)
    materials: MaterialConfig = field(default_factory=MaterialConfig)
    hd2: Hd2Config = field(default_factory=Hd2Config)
    preview: PreviewConfig = field(default_factory=PreviewConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self, *, check_paths: bool = False) -> list[ValidationIssue]:
        """Validate schema enums, numeric ranges, route prerequisites, and optionally filesystem paths."""
        issues: list[ValidationIssue] = []

        def _err(fld: str, msg: str) -> None:
            issues.append(ValidationIssue("error", fld, msg))

        def _warn(fld: str, msg: str) -> None:
            issues.append(ValidationIssue("warning", fld, msg))

        preset = (self.body.preset or "").strip().lower()
        if preset not in _VALID_ROUTES:
            _err("body.preset", f"不支持的路线 '{self.body.preset}'，可选: {', '.join(_VALID_ROUTES)}")

        if self.hd2.output_mode not in _VALID_OUTPUT_MODES:
            _err("hd2.output_mode", f"不支持的输出模式 '{self.hd2.output_mode}'，可选: {', '.join(_VALID_OUTPUT_MODES)}")
        if self.hd2.ias_format not in _VALID_IAS_FORMATS:
            _err("hd2.ias_format", f"不支持的 IAS 格式 '{self.hd2.ias_format}'，可选: {', '.join(_VALID_IAS_FORMATS)}")
        if self.hd2.import_target not in _VALID_IMPORT_TARGETS:
            _err("hd2.import_target", f"不支持的入库目标 '{self.hd2.import_target}'，可选: {', '.join(_VALID_IMPORT_TARGETS)}")
        if self.hd2.package_compression not in _VALID_COMPRESSIONS:
            _err("hd2.package_compression", f"不支持的压缩方式 '{self.hd2.package_compression}'，可选: {', '.join(_VALID_COMPRESSIONS)}")
        if self.materials.emissive_anim_mode not in _VALID_EMISSIVE_MODES:
            _err(
                "materials.emissive_anim_mode",
                f"不支持的自发光动画模式 '{self.materials.emissive_anim_mode}'，可选: {', '.join(_VALID_EMISSIVE_MODES)}",
            )

        if not (0.0 <= float(self.body.surface_fit_strength) <= 1.5):
            _warn("body.surface_fit_strength", f"建议范围 0.0..1.5（当前: {self.body.surface_fit_strength}）")
        if not (0.0 <= float(self.body.clearance_mm) <= 50.0):
            _err("body.clearance_mm", f"间隙需在 0.0..50.0 mm 之间（当前: {self.body.clearance_mm}）")
        if not (0.0 <= float(self.rig.ias_posture_strength) <= 1.5):
            _warn("rig.ias_posture_strength", f"建议范围 0.0..1.5（当前: {self.rig.ias_posture_strength}）")
        if not (0.5 <= float(self.rig.ias_scale) <= 2.0):
            _warn("rig.ias_scale", f"建议范围 0.5..2.0（当前: {self.rig.ias_scale}）")
        if int(self.materials.max_texture_size) < 64:
            _err("materials.max_texture_size", f"贴图最大尺寸过小（当前: {self.materials.max_texture_size}）")
        if not (0.0 <= float(self.materials.alpha_test_threshold) <= 1.0):
            _err("materials.alpha_test_threshold", f"阈值需在 0.0..1.0（当前: {self.materials.alpha_test_threshold}）")
        if not (0.0 <= float(self.materials.latex_base_alpha_scale) <= 1.0):
            _err("materials.latex_base_alpha_scale", f"需在 0.0..1.0（当前: {self.materials.latex_base_alpha_scale}）")
        if not (0.0 <= float(self.materials.latex_edge_alpha) <= 1.0):
            _err("materials.latex_edge_alpha", f"需在 0.0..1.0（当前: {self.materials.latex_edge_alpha}）")
        if not (1 <= int(self.hd2.package_compression_level) <= 9):
            _err("hd2.package_compression_level", f"zlib 等级需在 1..9（当前: {self.hd2.package_compression_level}）")
        if not (1 <= int(self.hd2.package_compression_7z_level) <= 9):
            _err("hd2.package_compression_7z_level", f"7z 等级需在 1..9（当前: {self.hd2.package_compression_7z_level}）")
        if self.preview.enabled and (int(self.preview.width) < 64 or int(self.preview.height) < 64):
            _err("preview.width", f"预览图分辨率过小（当前: {self.preview.width}x{self.preview.height}）")

        bad_diag = [d for d in (self.preview.diagnostics or []) if d not in ("fit", "normals")]
        if bad_diag:
            _err("preview.diagnostics", f"未知诊断图选项: {', '.join(bad_diag)}（可选: fit, normals）")

        if self.materials.material_profile.strip():
            from .material_presets import list_outfit_material_profiles, resolve_profile_name

            if resolve_profile_name(self.materials.material_profile) is None:
                avail = ", ".join(p.name for p in list_outfit_material_profiles())
                _err("materials.material_profile", f"未知材质方案 '{self.materials.material_profile}'，可选: {avail}")

        if preset == "hd2_mod":
            if not self.body.base_hd2_mod.strip():
                _err("body.base_hd2_mod", "路线 hd2_mod 必须指定基底角色 Mod（body.base_hd2_mod）")
            if not self.outfit.mod_dir.strip():
                _warn("outfit.mod_dir", "未指定天际服装 Mod 目录（outfit.mod_dir）")
        elif preset in ("vrc_ias_pack", "vrc_fbx"):
            if not self.body.vrc_fbx.strip():
                _err("body.vrc_fbx", f"路线 {preset} 必须指定 VRChat 源模型路径（body.vrc_fbx）")
            if preset == "vrc_ias_pack" and not self.body.vrc_base_only and not self.outfit.mod_dir.strip():
                _warn("outfit.mod_dir", "非仅素体模式下未指定天际服装 Mod 目录（outfit.mod_dir）")
            if preset == "vrc_fbx" and not self.body.vrc_outfit_fbx.strip() and not self.outfit.mod_dir.strip():
                _warn("outfit.mod_dir", "未指定 VRC 服装包或天际服装 Mod 目录")

        if self.hd2.auto_import and self.hd2.confirm_import and not self.hd2.package_as_zip:
            _warn("hd2.package_as_zip", "自动入库需要 .zip 归档，建议开启 package_as_zip")

        if check_paths:
            if self.outfit.mod_dir.strip() and not Path(self.outfit.mod_dir).is_dir():
                _err("outfit.mod_dir", f"服装目录不存在: {self.outfit.mod_dir}")
            if preset in ("vrc_ias_pack", "vrc_fbx") and self.body.vrc_fbx.strip():
                vp = Path(self.body.vrc_fbx)
                if not vp.exists():
                    _err("body.vrc_fbx", f"VRC 源路径不存在: {self.body.vrc_fbx}")
            if preset == "vrc_fbx" and self.body.vrc_outfit_fbx.strip():
                op = Path(self.body.vrc_outfit_fbx)
                if not op.exists():
                    _err("body.vrc_outfit_fbx", f"VRC 服装路径不存在: {self.body.vrc_outfit_fbx}")
            if preset == "hd2_mod":
                if self.paths.hd2_mods_library and not Path(self.paths.hd2_mods_library).is_dir():
                    _err("paths.hd2_mods_library", f"HD2 角色模组库目录不存在: {self.paths.hd2_mods_library}")
                elif not self.paths.hd2_mods_library:
                    _err("paths.hd2_mods_library", "未配置 paths.hd2_mods_library")
            if self.paths.blender_exe and not Path(self.paths.blender_exe).is_file():
                _err("paths.blender_exe", f"Blender 可执行文件不存在: {self.paths.blender_exe}")
            elif not self.paths.blender_exe:
                _err("paths.blender_exe", "未配置 paths.blender_exe")
            if self.outfit.mod_dir.strip() and self.paths.mo2_root and not Path(self.paths.mo2_root).is_dir():
                _warn("paths.mo2_root", f"MO2 根目录不存在: {self.paths.mo2_root}")
            if self.paths.hd2_game_data and not Path(self.paths.hd2_game_data).is_dir():
                _warn("paths.hd2_game_data", f"HD2 游戏数据目录不存在: {self.paths.hd2_game_data}")

        return issues

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_dict(), ensure_ascii=False, indent=2)
        p.write_text(text, encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> ProjectConfig:
        p = Path(path)
        raw_text = p.read_text(encoding="utf-8-sig")
        if p.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml  # type: ignore
                data = yaml.safe_load(raw_text) or {}
            except ImportError as exc:
                raise RuntimeError("PyYAML is not installed; use .json config or pip install pyyaml.") from exc
        else:
            data = json.loads(raw_text)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProjectConfig:
        cfg = cls()
        if "name" in data:
            cfg.name = str(data["name"])
        if "output_dir" in data:
            cfg.output_dir = str(data["output_dir"])

        def _merge(obj: Any, sub: dict[str, Any] | None) -> None:
            if not sub:
                return
            for k, v in sub.items():
                if hasattr(obj, k):
                    setattr(obj, k, v)

        _merge(cfg.paths, data.get("paths"))
        _merge(cfg.body, data.get("body"))
        body_data = data.get("body") or {}
        if "preset" in body_data and cfg.body.preset.lower() != "hd2_mod" and "base_hd2_mod" not in body_data:
            cfg.body.base_hd2_mod = ""
        _merge(cfg.head, data.get("head"))
        _merge(cfg.outfit, data.get("outfit"))
        _merge(cfg.rig, data.get("rig"))
        _merge(cfg.materials, data.get("materials"))
        _merge(cfg.hd2, data.get("hd2"))
        extra_armors = (data.get("hd2") or {}).get("extra_native_armors")
        if isinstance(extra_armors, str):
            cfg.hd2.extra_native_armors = [a.strip() for a in extra_armors.split(",") if a.strip()]
        elif isinstance(extra_armors, list):
            cfg.hd2.extra_native_armors = [str(a).strip() for a in extra_armors if str(a).strip()]
        _merge(cfg.preview, data.get("preview"))
        return cfg
