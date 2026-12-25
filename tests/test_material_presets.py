"""Pure-stdlib unit tests for the HD2 material preset library, auto-classifier, config, and binary var IDs."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest

from skyrim_to_hd2.config import ProjectConfig
from skyrim_to_hd2.material_advisor import (
    apply_material_recommendations_to_config,
    format_material_recommendations,
)
from skyrim_to_hd2.material_presets import (
    MATERIAL_PRESETS,
    OUTFIT_MATERIAL_PROFILES,
    SLSF1_ENVIRONMENT_MAPPING,
    SLSF1_SPECULAR,
    SLSF2_RIM_LIGHTING,
    SLSF2_SOFT_LIGHTING,
    demote_preset_for_zero_prereq,
    evaluate_shape_material_recommendations,
    get_material_preset,
    get_outfit_material_profile,
    infer_material_preset,
    is_organic_body_shape,
    liltoon_profile_to_shader_params,
    list_material_presets,
    list_outfit_material_profiles,
    match_material_param_overrides,
    match_material_preset_override,
    parse_material_preset_cli_args,
    resolve_effective_material_preset,
    resolve_effective_param_overrides,
    resolve_preset_name,
    resolve_profile_name,
    suggest_outfit_material_profile,
)


class TestMaterialPresets(unittest.TestCase):
    def test_preset_registry_completeness_and_aliases(self) -> None:
        self.assertGreaterEqual(len(MATERIAL_PRESETS), 20)
        categories = {p.category for p in MATERIAL_PRESETS.values()}
        self.assertEqual(categories, {"translucent", "pbr", "emissive"})

        for name, preset in MATERIAL_PRESETS.items():
            self.assertEqual(preset.name, name)
            self.assertIn(preset.kind, ("native_latex", "advanced_pbr", "native_anim_emissive"))
            self.assertTrue(preset.label_zh)
            self.assertTrue(preset.description_zh)
            self.assertEqual(resolve_preset_name(name), name)
            self.assertEqual(resolve_preset_name(name.upper().replace("_", "-")), name)
            self.assertIs(get_material_preset(name), preset)
            # Prereq invariant: only translucent native_latex presets require the render_config prereq
            self.assertEqual(preset.requires_prereq, preset.kind == "native_latex")
            for alias in preset.aliases:
                self.assertEqual(resolve_preset_name(alias), name)
                self.assertIs(get_material_preset(alias), preset)

        self.assertIsNone(resolve_preset_name("nonexistent_material_xyz"))
        self.assertEqual(resolve_preset_name("pantyhose"), "stocking")
        self.assertEqual(resolve_preset_name("laser_pvc"), "iridescent_pvc")
        self.assertEqual(resolve_preset_name("ceramic"), "porcelain")
        self.assertEqual(resolve_preset_name("rgb_glow"), "neon_rainbow")

        self.assertEqual(len(list_material_presets()), len(MATERIAL_PRESETS))
        self.assertTrue(all(p.category == "translucent" for p in list_material_presets("translucent")))
        self.assertTrue(all(p.category == "pbr" for p in list_material_presets("pbr")))
        self.assertTrue(all(p.category == "emissive" for p in list_material_presets("emissive")))

    def test_cli_preset_argument_parsing(self) -> None:
        parsed = parse_material_preset_cli_args([
            "stockings=pantyhose",
            "Jacket=iridescent-pvc",
            "chrome",
        ])
        self.assertEqual(parsed, {
            "stockings": "stocking",
            "Jacket": "iridescent_pvc",
            "*": "chrome_metal",
        })
        with self.assertRaises(ValueError):
            parse_material_preset_cli_args(["Jacket=not_a_real_preset"])

    def test_override_matching_specificity_and_param_merging(self) -> None:
        overrides = {
            "*": "leather",
            "dress": "satin",
            "dress_sheer": "silk_sheer",
        }
        p_wild = match_material_preset_override(overrides, shape_name="Boot_Left")
        assert p_wild is not None
        self.assertEqual(p_wild.name, "leather")

        p_short = match_material_preset_override(overrides, shape_name="Dress_Main")
        assert p_short is not None
        self.assertEqual(p_short.name, "satin")

        p_long = match_material_preset_override(overrides, shape_name="Dress_Sheer_Hem")
        assert p_long is not None
        self.assertEqual(p_long.name, "silk_sheer")

        params = match_material_param_overrides(
            {
                "*": {"roughness": 0.4, "clearcoat_intensity": 0.2},
                "dress": {"roughness": 0.25},
                "dress_sheer": {"base_alpha_scale": 0.30, "roughness": 0.18},
            },
            shape_name="Dress_Sheer_Hem",
            preset_name="silk_sheer",
        )
        self.assertEqual(params["clearcoat_intensity"], 0.2)
        self.assertEqual(params["base_alpha_scale"], 0.30)
        self.assertEqual(params["roughness"], 0.18)

    def test_infer_material_preset_translucent_opaque_and_skin_skip(self) -> None:
        # Organic skin/body/head/hair meshes must never be auto-restyled when opaque
        self.assertIsNone(infer_material_preset(shape_name="3BA_Body", shader_type=5))
        self.assertIsNone(infer_material_preset(shape_name="FemaleHead", shader_type=6))
        self.assertIsNone(infer_material_preset(shape_name="Hair_Bangs", shader_type=16))
        self.assertIsNone(infer_material_preset(shape_name="Hands", shader_type=0))

        # Translucent auto-classification
        for shape, expected in [
            ("Sheer_Stockings_01", "stocking"),
            ("Chiffon_Veil_Skirt", "lace_sheer"),
            ("Silk_Organza_Sleeves", "silk_sheer"),
            ("Iridescent_Jacket_PVC", "iridescent_pvc"),
            ("Visor_Crystal_Glass", "crystal_glass"),
            ("Holo_Shield_Projector", "hologram"),
            ("Generic_Translucent_Top", "latex"),
        ]:
            p = infer_material_preset(shape_name=shape, is_translucent=True)
            assert p is not None
            self.assertEqual(p.name, expected, f"shape={shape}")

        # Opaque keyword classification
        for shape, kwargs, expected in [
            ("Cyber_Glitch_Trim", {}, "cyber_glitch"),
            ("Rainbow_Neon_Strip", {"has_emissive": True}, "neon_rainbow"),
            ("Spark_Lamp_Core", {"has_emissive": True}, "neon_flicker"),
            ("Chrome_Buckle", {}, "chrome_metal"),
            ("Armor_Plate", {"glossiness": 80.0}, "brushed_metal"),
            ("Armor_Plate", {"glossiness": 160.0}, "chrome_metal"),
            ("Patent_Boots", {}, "patent_leather"),
            ("Porcelain_Mask", {}, "porcelain"),
            ("Leather_Harness", {}, "leather"),
            ("Velvet_Cape", {}, "velvet"),
            ("Satin_Ribbon", {}, "satin"),
        ]:
            p = infer_material_preset(shape_name=shape, **kwargs)
            assert p is not None
            self.assertEqual(p.name, expected, f"shape={shape}")

        # Pure NIF shader property inference on generic shape names
        p_env = infer_material_preset(
            shape_name="Part_A",
            shader_type=1,
            flags1=SLSF1_ENVIRONMENT_MAPPING,
            glossiness=160.0,
            has_env_mask=True,
        )
        assert p_env is not None
        self.assertEqual(p_env.name, "chrome_metal")

        p_spec = infer_material_preset(
            shape_name="Part_B",
            flags1=SLSF1_SPECULAR,
            glossiness=150.0,
            specular_strength=1.8,
        )
        assert p_spec is not None
        self.assertEqual(p_spec.name, "patent_leather")

        p_soft = infer_material_preset(
            shape_name="Part_C",
            flags2=SLSF2_SOFT_LIGHTING,
            glossiness=30.0,
        )
        assert p_soft is not None
        self.assertEqual(p_soft.name, "velvet")

        p_rim = infer_material_preset(
            shape_name="Part_D",
            flags2=SLSF2_RIM_LIGHTING,
            glossiness=75.0,
        )
        assert p_rim is not None
        self.assertEqual(p_rim.name, "satin")

        # Plain generic opaque shape with default shader stays untouched (None)
        self.assertIsNone(infer_material_preset(shape_name="Generic_Shirt_01"))

    def test_config_roundtrip_for_material_presets(self) -> None:
        cfg = ProjectConfig.from_dict({
            "materials": {
                "auto_material_presets": True,
                "material_presets": {"stocking": "stocking", "jacket": "iridescent_pvc"},
                "material_preset_params": {"jacket": {"iridescence_strength": 0.9, "base_alpha_scale": 0.45}},
                "emissive_anim_mode": "rainbow",
            }
        })
        raw = cfg.to_dict()
        cfg2 = ProjectConfig.from_dict(raw)
        self.assertTrue(cfg2.materials.auto_material_presets)
        self.assertEqual(cfg2.materials.material_presets, {"stocking": "stocking", "jacket": "iridescent_pvc"})
        self.assertEqual(
            cfg2.materials.material_preset_params,
            {"jacket": {"iridescence_strength": 0.9, "base_alpha_scale": 0.45}},
        )
        self.assertEqual(cfg2.materials.emissive_anim_mode, "rainbow")

        # Default stays False so existing builds remain 100% backward-compatible
        self.assertFalse(ProjectConfig().materials.auto_material_presets)

    def test_advanced_material_binary_variable_ids_verified(self) -> None:
        """Verify every HD2 `advanced.material` shader variable ID patched in materials.py exists with expected type."""
        tmpl = Path(__file__).resolve().parent.parent / "third_party" / "hd2sdk_ce" / "materials" / "advanced.material"
        self.assertTrue(tmpl.is_file(), f"Missing template: {tmpl}")
        buf = tmpl.read_bytes()
        t_cnt = struct.unpack_from("<I", buf, 64)[0]
        v_cnt = struct.unpack_from("<I", buf, 104)[0]
        self.assertGreater(t_cnt, 5)
        self.assertGreater(v_cnt, 25)

        var_table_start = 136 + 12 * t_cnt
        value_area_start = var_table_start + 20 * v_cnt
        vars_by_id: dict[int, tuple[int, int, int]] = {}
        for i in range(v_cnt):
            cls, elems, vid, off, stride = struct.unpack_from("<5I", buf, var_table_start + 20 * i)
            vars_by_id[vid] = (cls, elems, value_area_start + off)

        expected_scalars = {
            0xB132B95E: "ClearcoatIntensity",
            0x868E1F43: "ClearcoatRoughness",
            0x92607599: "ClearcoatNormalMix",
            0x77CE49FA: "DetailNormClearcoatIntensity",
            0x38DAE7BD: "SubsurfaceIntensity",
            0xD43CFC8B: "SubsurfaceDiffusion",
            0x2C9D0736: "SubsurfaceWrap",
            0x15E00526: "SubsurfaceThickness",
            0x11855634: "DetailNormIntensityLeather",
            0xCFF8242B: "DetailNormTilerLeather",
            0x6E8E2D58: "DetailCurvIntensityLeather",
            0x4C5D8840: "DetailNormIntensityPorcelain",
            0x8DE83B3E: "DetailNormTilerPorcelain",
            0x02325C30: "DetailCurvIntensityPorcelain",
            0x6A0B8014: "MicroAOIntensity",
            0x02F6DC5B: "EmissiveIntensity",
            0x7415AB88: "EmissiveAnimation",
            0x14F7CEAC: "EmissiveWaveSpeed",
            0xD0A0E0FC: "EmissiveWaveSize",
            0x3DE979AC: "EmissiveWaveGradient",
            0x4408549C: "GlitchAmount",
            0x6FD56A28: "GlitchGridsize",
            0x88B1A3E2: "GlitchSpeed",
        }
        expected_vec3s = {
            0xC985395A: "EmissiveColor",
            0x80B10F6D: "GlitchColor",
            0xC3BEFBFF: "TintMaskColor",
        }

        for vid, label in expected_scalars.items():
            self.assertIn(vid, vars_by_id, f"Scalar var {label} (0x{vid:08X}) missing from advanced.material")
            cls, _elems, at = vars_by_id[vid]
            self.assertEqual(cls, 0, f"{label} expected scalar cls=0, got {cls}")
            self.assertLessEqual(at + 4, len(buf))

        for vid, label in expected_vec3s.items():
            self.assertIn(vid, vars_by_id, f"Vec3 var {label} (0x{vid:08X}) missing from advanced.material")
            cls, _elems, at = vars_by_id[vid]
            self.assertGreaterEqual(cls, 2, f"{label} expected vec3 cls>=2, got {cls}")
            self.assertLessEqual(at + 12, len(buf))

    def test_curated_outfit_profiles_invariants_and_auto_suggestion(self) -> None:
        expected_profiles = {
            "cat_walker",
            "dark_rebel",
            "nightveil_trancer",
            "evilfall_re",
            "evilfall_re_cyber",
        }
        self.assertTrue(expected_profiles.issubset(set(OUTFIT_MATERIAL_PROFILES.keys())))
        self.assertEqual(len(list_outfit_material_profiles()), len(OUTFIT_MATERIAL_PROFILES))

        for name, prof in OUTFIT_MATERIAL_PROFILES.items():
            self.assertEqual(prof.name, name)
            self.assertTrue(prof.label_zh)
            self.assertTrue(prof.description_zh)
            self.assertEqual(resolve_profile_name(name), name)
            self.assertEqual(resolve_profile_name(name.upper().replace("_", "-")), name)
            self.assertIs(get_outfit_material_profile(name), prof)
            for al in prof.aliases:
                self.assertEqual(resolve_profile_name(al), name)
            self.assertGreater(len(prof.preset_map), 0)
            for key, p_name in prof.preset_map.items():
                self.assertIn(p_name, MATERIAL_PRESETS, f"Profile {name} rule {key!r} -> unknown preset {p_name!r}")
                if prof.zero_prereq:
                    self.assertFalse(
                        MATERIAL_PRESETS[p_name].requires_prereq,
                        f"Zero-prereq profile {name} must not reference prereq preset {p_name!r}",
                    )

        # Zero-prereq invariants for opaque flagship mods
        self.assertTrue(OUTFIT_MATERIAL_PROFILES["cat_walker"].zero_prereq)
        self.assertTrue(OUTFIT_MATERIAL_PROFILES["dark_rebel"].zero_prereq)
        self.assertFalse(OUTFIT_MATERIAL_PROFILES["nightveil_trancer"].zero_prereq)
        self.assertFalse(OUTFIT_MATERIAL_PROFILES["evilfall_re"].zero_prereq)
        self.assertFalse(OUTFIT_MATERIAL_PROFILES["evilfall_re_cyber"].zero_prereq)

        # Auto-suggestion by config name or MO2 mod directory
        self.assertEqual(
            suggest_outfit_material_profile(config_name="example_cat_walker_milltina_hd2mod").name,  # type: ignore[union-attr]
            "cat_walker",
        )
        self.assertEqual(
            suggest_outfit_material_profile(outfit_mod_dir=r"D:\MO2\mods\[SSE] Dark Rebel 3BA").name,  # type: ignore[union-attr]
            "dark_rebel",
        )
        self.assertEqual(
            suggest_outfit_material_profile(outfit_mod_dir=r"D:\MO2\mods\NightveilTrancer 夜幕幻舞").name,  # type: ignore[union-attr]
            "nightveil_trancer",
        )
        self.assertEqual(
            suggest_outfit_material_profile(config_name="evilfall_re_b_milltina").name,  # type: ignore[union-attr]
            "evilfall_re",
        )
        self.assertIsNone(suggest_outfit_material_profile(config_name="unknown_custom_outfit"))

    def test_precedence_organic_skip_and_zero_prereq_guardrail(self) -> None:
        # Accessory exception vs organic body skip
        self.assertTrue(is_organic_body_shape("3BA_Body", 5))
        self.assertTrue(is_organic_body_shape("FemaleHead", 0))
        self.assertTrue(is_organic_body_shape("Hands", 0))
        self.assertFalse(is_organic_body_shape("Head_Horn", 0))
        self.assertFalse(is_organic_body_shape("HeadPhone", 0))

        # Precedence: explicit > profile > auto
        p_exp, src_exp = resolve_effective_material_preset(
            shape_name="EFR_Jacket.j",
            explicit_presets={"EFR_Jacket.j": "crystal_glass"},
            profile_name="evilfall_re_cyber",
            auto_presets=True,
            is_translucent=True,
        )
        assert p_exp is not None
        self.assertEqual(p_exp.name, "crystal_glass")
        self.assertEqual(src_exp, "explicit")

        p_prof, src_prof = resolve_effective_material_preset(
            shape_name="EFR_Jacket.j",
            profile_name="evilfall_re_cyber",
            auto_presets=True,
            is_translucent=True,
        )
        assert p_prof is not None
        self.assertEqual(p_prof.name, "latex")
        self.assertEqual(src_prof, "profile")

        # Cyber keeps iridescent PVC only on the glove translucent shell
        p_glove, src_glove = resolve_effective_material_preset(
            shape_name="EFR_Glove.t",
            profile_name="evilfall_re_cyber",
            auto_presets=True,
            is_translucent=True,
        )
        assert p_glove is not None
        self.assertEqual(p_glove.name, "iridescent_pvc")
        self.assertEqual(src_glove, "profile")

        # Companion mesh-net and cutout decals must stay untouched by profile/auto
        p_net, src_net = resolve_effective_material_preset(
            shape_name="EFR_Jacket.j__net",
            profile_name="evilfall_re_cyber",
            auto_presets=True,
            is_translucent_net=True,
        )
        self.assertIsNone(p_net)
        self.assertEqual(src_net, "none")

        p_cut, src_cut = resolve_effective_material_preset(
            shape_name="EFR_Jacket.j2",
            profile_name="evilfall_re_cyber",
            auto_presets=True,
            is_cutout_decal=True,
        )
        self.assertIsNone(p_cut)
        self.assertEqual(src_cut, "none")

        # NightveilTrancer: inner_t -> stocking, Head_Horn -> porcelain, Boots -> patent_leather
        for sname, is_tr, expect in (
            ("Inner_t", True, "stocking"),
            ("Head_Horn", False, "porcelain"),
            ("Wings", False, "porcelain"),
            ("Jacket_Details", False, "porcelain"),
            ("Boots", False, "patent_leather"),
            ("Jacket", False, "satin"),
        ):
            p, src = resolve_effective_material_preset(
                shape_name=sname,
                profile_name="nightveil_trancer",
                is_translucent=is_tr,
            )
            assert p is not None, f"Expected preset for {sname}"
            self.assertEqual(p.name, expect, f"NightveilTrancer {sname}")
            self.assertEqual(src, "profile")

        # Zero-prereq guardrail demotes translucent presets & disables translucent auto-promotion
        self.assertEqual(demote_preset_for_zero_prereq(MATERIAL_PRESETS["stocking"]).name, "satin")  # type: ignore[union-attr]
        self.assertEqual(demote_preset_for_zero_prereq(MATERIAL_PRESETS["iridescent_pvc"]).name, "patent_leather")  # type: ignore[union-attr]
        self.assertEqual(demote_preset_for_zero_prereq(MATERIAL_PRESETS["hologram"]).name, "cyber_glitch")  # type: ignore[union-attr]
        self.assertIsNone(
            infer_material_preset(shape_name="Sheer_Stocking", is_translucent=True, allow_translucent=False)
        )
        p_demoted, _ = resolve_effective_material_preset(
            shape_name="EFR_Jacket.j",
            profile_name="evilfall_re_cyber",
            zero_prereq=True,
            is_translucent=True,
        )
        assert p_demoted is not None
        self.assertFalse(p_demoted.requires_prereq)
        self.assertEqual(p_demoted.name, "patent_leather")

        # Layered param overrides: profile < user material_preset_params
        merged = resolve_effective_param_overrides(
            profile_name="cat_walker",
            user_param_overrides={"jacket": {"roughness": 0.30}},
            shape_name="CatWalker_Jacket",
            preset_name="satin",
        )
        self.assertEqual(merged["roughness"], 0.30)  # user overrides profile 0.44
        self.assertEqual(merged["subsurface_intensity"], 0.14)  # inherited from profile

    def test_advisor_evaluator_formatter_and_config_writeback(self) -> None:
        shapes = [
            {"shape_name": "CatWalker_Boots", "source_nif": "boots_1.nif", "diffuse_path": "boots.dds"},
            {"shape_name": "CatWalker_Buckle", "source_nif": "belt_1.nif", "diffuse_path": "metal.dds"},
            {"shape_name": "CatWalker_HeadPhone", "source_nif": "hp_1.nif", "diffuse_path": "hp_pink.dds"},
            {"shape_name": "CatWalker_Tights", "source_nif": "tights_1.nif", "diffuse_path": "tights.dds"},
            {"shape_name": "3BA_Body", "source_nif": "body_1.nif", "shader_type": 5},
        ]
        rep = evaluate_shape_material_recommendations(shapes, profile_name="cat_walker")
        self.assertEqual(rep["profile"], "cat_walker")
        self.assertTrue(rep["zero_prereq"])
        self.assertFalse(rep["requires_prereq"])
        self.assertEqual(rep["upgraded_count"], 4)
        self.assertEqual(rep["skipped_organic_count"], 1)
        self.assertEqual(
            rep["recommended_presets"],
            {
                "CatWalker_Boots": "leather",
                "CatWalker_Buckle": "brushed_metal",
                "CatWalker_HeadPhone": "porcelain",
                "CatWalker_Tights": "satin",
            },
        )
        txt = format_material_recommendations(rep)
        self.assertIn("cat_walker", txt)
        self.assertIn("ZERO-PREREQ", txt)
        self.assertIn("CatWalker_HeadPhone", txt)

        # Safe JSON config write-back in both `profile` and `presets` modes
        with tempfile.TemporaryDirectory() as td:
            cfg_p = Path(td) / "local_mod.json"
            cfg_p.write_text(
                json.dumps({"name": "my_cat_walker", "outfit": {"mod_dir": "D:/MO2/mods/CatWalker"}}, indent=2),
                encoding="utf-8",
            )
            apply_material_recommendations_to_config(cfg_p, rep, write_mode="profile")
            loaded = ProjectConfig.load(cfg_p)
            self.assertEqual(loaded.name, "my_cat_walker")
            self.assertEqual(loaded.materials.material_profile, "cat_walker")
            self.assertTrue(loaded.materials.zero_prereq_presets)

            cfg_p2 = Path(td) / "local_mod_presets.json"
            cfg_p2.write_text(
                json.dumps({"name": "my_cat_walker", "materials": {"material_presets": {"Custom": "chrome_metal"}}}, indent=2),
                encoding="utf-8",
            )
            apply_material_recommendations_to_config(cfg_p2, rep, write_mode="presets")
            loaded2 = ProjectConfig.load(cfg_p2)
            self.assertEqual(loaded2.materials.material_presets["Custom"], "chrome_metal")
            self.assertEqual(loaded2.materials.material_presets["CatWalker_Boots"], "leather")
            self.assertTrue(loaded2.materials.zero_prereq_presets)

        # Default ProjectConfig keeps profile empty and zero_prereq False
        dcfg = ProjectConfig()
        self.assertEqual(dcfg.materials.material_profile, "")
        self.assertFalse(dcfg.materials.zero_prereq_presets)

    def test_texture_driven_cutout_verdict_overrides_alpha_test_flag(self) -> None:
        """A shape flagged `SLSF1_Alpha_Test` but opaque on disk must still take the curated preset.

        Dark Rebel leaves that flag set on every garment; deriving "cutout decal" from the flag alone
        made `material_profile=dark_rebel` a silent 0/17 no-op.
        """
        opaque_flagged = {
            "shape_name": "Jacket",
            "source_nif": "Jacket_1.nif",
            "diffuse_path": "dr jacket_blackarmy_d.dds",
            "has_alpha_test": True,
            "has_alpha_blend": False,
            "is_cutout_decal": False,  # decoded diffuse alpha is 255 everywhere
        }
        truly_cutout = {
            "shape_name": "skirt",
            "source_nif": "Dress_1.nif",
            "diffuse_path": "dr dress_brownblackred_d.dds",
            "has_alpha_test": True,
            "has_alpha_blend": False,
            "is_cutout_decal": True,  # 11.9% of UV-sampled texels are a < 64
        }
        rep = evaluate_shape_material_recommendations(
            [opaque_flagged, truly_cutout], profile_name="dark_rebel"
        )
        by_name = {row["shape_name"]: row for row in rep["shapes"]}
        self.assertEqual(by_name["Jacket"]["recommended_preset"], "satin")
        self.assertEqual(by_name["Jacket"]["source"], "profile")
        self.assertEqual(by_name["skirt"]["recommended_preset"], "")
        self.assertEqual(rep["upgraded_count"], 1)

        # Callers that do not decode textures keep the old flag-derived semantics.
        flag_only = evaluate_shape_material_recommendations(
            [{k: v for k, v in opaque_flagged.items() if k != "is_cutout_decal"}],
            profile_name="dark_rebel",
        )
        self.assertEqual(flag_only["shapes"][0]["recommended_preset"], "")

    def test_profile_rules_cover_real_outfit_part_names(self) -> None:
        """Guard the curated maps against drift from the outfits' actual shape names."""
        cases = [
            # Cat Walker: Pants/Chest Rig/Knives/Necklace live in NIFs whose names also match
            # shorter keys ("top", "boot"); the longer keys must win.
            ("cat_walker", "UV1_Pants", "Pants_1.nif", "satin"),
            ("cat_walker", "UV2_Chest rig", "Chest Rig_1.nif", "leather"),
            ("cat_walker", "UV3_Knife leg", "Boots_1.nif", "brushed_metal"),
            ("cat_walker", "UV2_Necklace", "Top_1.nif", "brushed_metal"),
            ("dark_rebel", "Jacket", "Jacket_1.nif", "satin"),
            ("dark_rebel", "Boot L", "Boots_1.nif", "patent_leather"),
            ("nightveil_trancer", "tail.m", "NightveilTrancer Tail.nif", "patent_leather"),
            ("evilfall_re", "EFR_Shoes.m", "EvilFall Re Shoes B_1.nif", "patent_leather"),
            ("evilfall_re", "EFR_Mask_Main.m", "EvilFall Re Mask B.nif", "patent_leather"),
            ("evilfall_re_cyber", "EFR_Mask_Main.m", "EvilFall Re Mask B.nif", "porcelain"),
            ("evilfall_re_cyber", "EFR_Shoes.m", "EvilFall Re Shoes B_1.nif", "patent_leather"),
            # Cyber keeps iridescent PVC on the glove only; the jacket shell stays translucent latex.
            ("evilfall_re_cyber", "EFR_Glove.t", "EvilFall Re Gloves B_1.nif", "iridescent_pvc"),
            ("evilfall_re_cyber", "EFR_Jacket.j", "EvilFall Re Jacket B_1.nif", "latex"),
        ]
        for prof, sname, snif, expect in cases:
            preset, src = resolve_effective_material_preset(
                shape_name=sname,
                source_nif=snif,
                diffuse_path="",
                profile_name=prof,
            )
            assert preset is not None, f"{prof}: no preset for {sname}"
            self.assertEqual(preset.name, expect, f"{prof} {sname}")
            self.assertEqual(src, "profile")

    def test_liltoon_presets_vrc_profile_and_profile_translation(self) -> None:
        liltoon_names = (
            "liltoon_skin",
            "liltoon_face",
            "liltoon_hair",
            "liltoon_cloth",
            "liltoon_metal",
            "liltoon_sheer",
        )
        for name in liltoon_names:
            p = get_material_preset(name)
            assert p is not None, f"missing preset {name}"
            self.assertEqual(p.kind, "native_latex")
            self.assertTrue(p.requires_prereq)
            self.assertEqual(p.category, "translucent" if name == "liltoon_sheer" else "pbr")

        # Zero-prereq demotions
        self.assertEqual(demote_preset_for_zero_prereq(get_material_preset("liltoon_sheer")).name, "satin")  # type: ignore[union-attr]
        self.assertEqual(demote_preset_for_zero_prereq(get_material_preset("liltoon_metal")).name, "chrome_metal")  # type: ignore[union-attr]
        self.assertEqual(demote_preset_for_zero_prereq(get_material_preset("liltoon_cloth")).name, "satin")  # type: ignore[union-attr]

        # vrc_liltoon curated profile
        prof = get_outfit_material_profile("vrc_liltoon")
        assert prof is not None
        self.assertFalse(prof.zero_prereq)
        for sname, expect in (
            ("VRC_Head", "liltoon_face"),
            ("VRC_Body", "liltoon_skin"),
            ("VRC_Hair_Bangs", "liltoon_hair"),
            ("VRC_Outfit_Buckle", "liltoon_metal"),
            ("VRC_Outfit_Stocking", "liltoon_sheer"),
            ("VRC_Outfit_Dress", "liltoon_cloth"),
        ):
            res_p, src = resolve_effective_material_preset(
                shape_name=sname,
                profile_name="vrc_liltoon",
                explicit_presets=None,
                is_face=("head" in sname.lower()),
            )
            if any(tok in sname.lower() for tok in ("head", "body", "hair")):
                # Organic head/body/hair require explicit overrides or direct profile matching
                self.assertIsNone(res_p)
                self.assertEqual(src, "none")
                mapped = match_material_preset_override(prof.preset_map, shape_name=sname)
                assert mapped is not None
                self.assertEqual(mapped.name, expect)
            else:
                assert res_p is not None
                self.assertEqual(res_p.name, expect)
                self.assertEqual(src, "profile")

        # Explicit zero_prereq=True demotes vrc_liltoon profile presets
        demoted_sheer, _ = resolve_effective_material_preset(
            shape_name="VRC_Outfit_Stocking",
            profile_name="vrc_liltoon",
            zero_prereq=True,
        )
        assert demoted_sheer is not None
        self.assertEqual(demoted_sheer.name, "satin")
        self.assertFalse(demoted_sheer.requires_prereq)

        # liltoon_profile_to_shader_params translation
        sample_prof = {
            "surface_mode": "OPAQUE",
            "cutoff": 0.42,
            "double_sided": True,
            "color": (1.0, 1.0, 1.0, 1.0),
            "use_reflection": True,
            "smoothness": 0.8,
            "metallic": 0.3,
            "use_emission": True,
            "emission_color": (0.2, 0.9, 1.0, 1.0),
            "emission_blend": 1.0,
            "use_shadow": True,
            "shadow_strength": 0.85,
            "shadow_border": 0.48,
            "shadow_blur": 0.12,
            "shadow_color": (0.8, 0.75, 0.85),
            "shadow2_strength": 0.4,
            "as_unlit": 0.15,
            "use_rim": True,
            "rim_strength": 0.5,
            "use_matcap": True,
            "matcap_strength": 0.6,
            "matcap_blend": 0.5,
        }
        out_native = liltoon_profile_to_shader_params(sample_prof, zero_prereq=False)
        self.assertEqual(out_native["kind"], "native_latex")
        sd = out_native["shader_defaults"]
        self.assertTrue(sd["opaque_mode"])
        self.assertAlmostEqual(sd["toon_strength"], 0.85, places=3)
        self.assertAlmostEqual(sd["toon_matcap_strength"], 0.30, places=3)
        self.assertGreater(sd["emissive_intensity"], 0.0)

        out_blend = liltoon_profile_to_shader_params({**sample_prof, "surface_mode": "BLEND"}, zero_prereq=False)
        self.assertFalse(out_blend["shader_defaults"]["opaque_mode"])

        out_zero_pbr = liltoon_profile_to_shader_params(sample_prof, zero_prereq=True)
        self.assertEqual(out_zero_pbr["kind"], "advanced_pbr")

        out_zero_cut = liltoon_profile_to_shader_params({**sample_prof, "surface_mode": "CUTOUT"}, zero_prereq=True)
        self.assertEqual(out_zero_cut["kind"], "alphaclip")
        self.assertAlmostEqual(out_zero_cut["opacity_threshold"], 0.42, places=3)


if __name__ == "__main__":
    unittest.main()
