"""Pure-stdlib unit tests for Unity lilToon parser, config toggles, and HLSL shader generation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from skyrim_to_hd2.config import ProjectConfig
from skyrim_to_hd2.liltoon_mat import (
    ParsedUnityMaterial,
    classify_surface_mode,
    extract_liltoon_shader_profile,
    parse_prefab_material_bindings,
    parse_unity_material_yaml,
    parse_unity_tex_meta,
    resolve_unity_material_chain,
)


_SAMPLE_LILTOON_MAT = """%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!21 &2100000
Material:
  serializedVersion: 8
  m_ObjectHideFlags: 0
  m_Name: Dress_LilToon
  m_Shader: {fileID: 4800000, guid: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa, type: 3}
  m_Parent: {fileID: 0}
  m_ValidKeywords:
  - _ALPHABLEND_ON
  m_CustomRenderQueue: 3000
  stringTagMap:
    RenderType: Transparent
  m_SavedProperties:
    serializedVersion: 3
    m_TexEnvs:
    - _MainTex:
        m_Texture: {fileID: 2800000, guid: 11111111111111111111111111111111, type: 3}
        m_Scale: {x: 1.5, y: 2}
        m_Offset: {x: 0.25, y: -0.1}
    - _Main2ndTex:
        m_Texture: {fileID: 2800000, guid: 22222222222222222222222222222222, type: 3}
        m_Scale: {x: 2, y: 2}
        m_Offset: {x: 0.1, y: 0.2}
    - _BumpMap:
        m_Texture: {fileID: 2800000, guid: 33333333333333333333333333333333, type: 3}
        m_Scale: {x: 1, y: 1}
        m_Offset: {x: 0, y: 0}
    - _EmissionMap:
        m_Texture: {fileID: 2800000, guid: 44444444444444444444444444444444, type: 3}
        m_Scale: {x: 1, y: 1}
        m_Offset: {x: 0, y: 0}
    - _AlphaMask:
        m_Texture: {fileID: 2800000, guid: 55555555555555555555555555555555, type: 3}
        m_Scale: {x: 1, y: 1}
        m_Offset: {x: 0, y: 0}
    m_Ints:
    - _Cull: 0
    - _Main2ndTex_UVMode: 1
    - _Main2ndTexBlendMode: 2
    - _AlphaMaskMode: 1
    m_Floats:
    - _Cutoff: 0.42
    - _UseMain2ndTex: 1
    - _Main2ndTexIsDecal: 1
    - _UseBumpMap: 1
    - _BumpScale: 0.85
    - _UseReflection: 1
    - _Smoothness: 0.72
    - _Metallic: 0.18
    - _UseEmission: 1
    - _EmissionBlend: 0.9
    - _UseShadow: 1
    - _ShadowStrength: 0.78
    - _ShadowBorder: 0.48
    - _ShadowBlur: 0.12
    - _UseRimShade: 1
    - _UseBacklight: 1
    - _UseRim: 1
    - _UseMatCap: 1
    - _MatCapBlend: 0.65
    - _AsUnlit: 0.15
    m_Colors:
    - _Color: {r: 0.9, g: 0.85, b: 0.95, a: 0.8}
    - _MainTexHSVG: {r: 0.25, g: 1.1, b: 0.95, a: 1}
    - _Color2nd: {r: 0.4, g: 0.6, b: 1, a: 0.9}
    - _ShadowColor: {r: 0.75, g: 0.7, b: 0.82, a: 1}
    - _Shadow2ndColor: {r: 0.55, g: 0.5, b: 0.68, a: 0.45}
    - _RimShadeColor: {r: 0.6, g: 0.55, b: 0.65, a: 0.4}
    - _BacklightColor: {r: 1, g: 0.92, b: 0.85, a: 0.5}
    - _RimColor: {r: 0.95, g: 0.98, b: 1, a: 0.7}
    - _MatCapColor: {r: 1, g: 0.95, b: 0.9, a: 0.6}
    - _EmissionColor: {r: 0.2, g: 0.9, b: 1, a: 1}
"""


class TestLiltoonMatParser(unittest.TestCase):
    def test_parse_unity_material_yaml_fields(self) -> None:
        mat = parse_unity_material_yaml(_SAMPLE_LILTOON_MAT, mat_path=Path("Dress_LilToon.mat"))
        self.assertEqual(mat.name, "Dress_LilToon")
        self.assertEqual(mat.shader_guid, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        self.assertEqual(mat.custom_render_queue, 3000)
        self.assertEqual(mat.string_tags.get("RenderType"), "Transparent")
        self.assertIn("_ALPHABLEND_ON", mat.keywords)
        self.assertEqual(mat.get_tex_guid("_MainTex"), "11111111111111111111111111111111")
        self.assertEqual(mat.get_tex_transform("_MainTex"), ((1.5, 2.0), (0.25, -0.1)))
        self.assertEqual(mat.get_int("_Cull"), 0)
        self.assertEqual(mat.get_int("_Main2ndTex_UVMode"), 1)
        self.assertAlmostEqual(mat.get_float("_Cutoff"), 0.42, places=4)
        self.assertEqual(mat.get_color("_Color"), (0.9, 0.85, 0.95, 0.8))

    def test_resolve_unity_material_chain_inheritance_and_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_guid = "p0000000000000000000000000000001"
            c_guid = "c0000000000000000000000000000002"
            parent_p = td_p / "Parent.mat"
            child_p = td_p / "ChildVariant.mat"
            parent_p.write_text(
                "%YAML 1.1\n--- !u!21 &2100000\nMaterial:\n"
                "  m_Name: ParentMat\n"
                f"  m_Parent: {{fileID: 2100000, guid: {c_guid}, type: 3}}\n"
                "  m_CustomRenderQueue: 2450\n"
                "  m_SavedProperties:\n"
                "    m_TexEnvs:\n"
                "    - _MainTex:\n"
                "        m_Texture: {fileID: 2800000, guid: 11111111111111111111111111111111, type: 3}\n"
                "    m_Floats:\n"
                "    - _Cutoff: 0.35\n"
                "    - _Smoothness: 0.8\n"
                "    m_Colors:\n"
                "    - _Color: {r: 1, g: 1, b: 1, a: 1}\n",
                encoding="utf-8",
            )
            child_p.write_text(
                "%YAML 1.1\n--- !u!21 &2100000\nMaterial:\n"
                "  m_Name: ChildVariant\n"
                f"  m_Parent: {{fileID: 2100000, guid: {p_guid}, type: 3}}\n"
                "  m_SavedProperties:\n"
                "    m_Floats:\n"
                "    - _Smoothness: 0.25\n"
                "    m_Colors:\n"
                "    - _Color: {r: 0.2, g: 0.3, b: 0.4, a: 1}\n",
                encoding="utf-8",
            )
            gmap = {p_guid: str(parent_p), c_guid: str(child_p)}
            resolved = resolve_unity_material_chain(child_p, gmap)
            self.assertEqual(resolved.name, "ChildVariant")
            # Inherited from parent (cycle breaks cleanly)
            self.assertEqual(resolved.custom_render_queue, 2450)
            self.assertEqual(resolved.get_tex_guid("_MainTex"), "11111111111111111111111111111111")
            self.assertAlmostEqual(resolved.get_float("_Cutoff"), 0.35, places=4)
            # Overridden in child
            self.assertAlmostEqual(resolved.get_float("_Smoothness"), 0.25, places=4)
            self.assertEqual(resolved.get_color("_Color"), (0.2, 0.3, 0.4, 1.0))

    def test_classify_surface_mode_variants(self) -> None:
        gmap = {
            "00000000000000000000000000000001": "lilToonCutout.shader",
            "00000000000000000000000000000002": "lilToonTransparent.shader",
            "00000000000000000000000000000003": "lilToonMulti.shader",
        }
        m_cut = ParsedUnityMaterial(
            shader_guid="00000000000000000000000000000001",
            floats={"_Cutoff": 0.6},
            ints={"_Cull": 0},
        )
        s_cut = classify_surface_mode(m_cut, gmap)
        self.assertEqual(s_cut["surface_mode"], "CUTOUT")
        self.assertAlmostEqual(s_cut["cutoff"], 0.6, places=4)
        self.assertTrue(s_cut["double_sided"])
        self.assertFalse(s_cut["invisible"])

        m_tr = ParsedUnityMaterial(shader_guid="00000000000000000000000000000002")
        self.assertEqual(classify_surface_mode(m_tr, gmap)["surface_mode"], "BLEND")

        m_multi_blend = ParsedUnityMaterial(
            shader_guid="00000000000000000000000000000003",
            ints={"_TransparentMode": 2},
        )
        self.assertEqual(classify_surface_mode(m_multi_blend, gmap)["surface_mode"], "BLEND")

        m_invis = ParsedUnityMaterial(colors={"_BaseColor": (1.0, 1.0, 1.0, 0.02)})
        self.assertTrue(classify_surface_mode(m_invis, gmap)["invisible"])

        m_inv_flag = ParsedUnityMaterial(floats={"_Invisible": 1.0})
        self.assertTrue(classify_surface_mode(m_inv_flag, gmap)["invisible"])

    def test_parse_unity_tex_meta(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tex = Path(td) / "skirt_n.png"
            tex.write_bytes(b"png")
            self.assertFalse(parse_unity_tex_meta(tex)["exists"])

            meta = Path(str(tex) + ".meta")
            meta.write_text(
                "fileFormatVersion: 2\n"
                "TextureImporter:\n"
                "  flipGreenChannel: 1\n"
                "  textureType: 8\n"
                "  sRGBTexture: 0\n"
                "  alphaIsTransparency: 1\n",
                encoding="utf-8",
            )
            parsed = parse_unity_tex_meta(tex)
            self.assertTrue(parsed["exists"])
            self.assertTrue(parsed["flip_green_channel"])
            self.assertTrue(parsed["is_normal_map"])
            self.assertFalse(parsed["srgb"])
            self.assertTrue(parsed["alpha_is_transparency"])

    def test_parse_prefab_material_bindings_and_instance_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            m_a = td_p / "UV5_Base.mat"
            m_b = td_p / "UV5_Sax.mat"
            m_a.write_text("m_Name: UV5_Base\n", encoding="utf-8")
            m_b.write_text("m_Name: UV5_Sax\n", encoding="utf-8")
            ga = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1"
            gb = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb2"
            prefab = td_p / "Outfit.prefab"
            prefab.write_text(
                "%YAML 1.1\n"
                "--- !u!1 &10\nGameObject:\n  m_Name: Dress\n"
                "--- !u!137 &20\nSkinnedMeshRenderer:\n"
                "  m_GameObject: {fileID: 10}\n"
                "  m_Materials:\n"
                f"  - {{fileID: 2100000, guid: {ga}, type: 2}}\n"
                f"  - {{fileID: 2100000, guid: {gb}, type: 2}}\n"
                "--- !u!1001 &30\nPrefabInstance:\n"
                "  m_Modification:\n"
                "    m_Modifications:\n"
                "    - target: {fileID: 10, guid: ccccccccccccccccccccccccccccccc3, type: 3}\n"
                "      propertyPath: m_Name\n"
                "      value: Dress\n"
                "    - target: {fileID: 10, guid: ccccccccccccccccccccccccccccccc3, type: 3}\n"
                "      propertyPath: m_Materials.Array.data[1]\n"
                f"      objectReference: {{fileID: 2100000, guid: {ga}, type: 2}}\n",
                encoding="utf-8",
            )
            res = parse_prefab_material_bindings(prefab, {ga: str(m_a), gb: str(m_b)})
            self.assertEqual(res["by_renderer"]["Dress"], [str(m_a), str(m_a)])
            self.assertEqual(res["instance_slot_overrides"]["10"][1], str(m_a))

    def test_extract_liltoon_shader_profile(self) -> None:
        mat = parse_unity_material_yaml(_SAMPLE_LILTOON_MAT, mat_path=Path("Dress_LilToon.mat"))
        prof = extract_liltoon_shader_profile(mat)
        self.assertEqual(prof["surface_mode"], "BLEND")
        self.assertTrue(prof["double_sided"])
        self.assertAlmostEqual(prof["cutoff"], 0.42, places=4)
        self.assertEqual(prof["hsvg"], (0.25, 1.1, 0.95, 1.0))
        self.assertTrue(prof["main2nd"]["enabled"])
        self.assertTrue(prof["main2nd"]["is_decal"])
        self.assertEqual(prof["main2nd"]["uv_mode"], 1)
        self.assertEqual(prof["main2nd"]["blend_mode"], 2)
        self.assertEqual(prof["alpha_mask_mode"], 1)
        self.assertTrue(prof["use_reflection"])
        self.assertAlmostEqual(prof["smoothness"], 0.72, places=4)
        self.assertAlmostEqual(prof["metallic"], 0.18, places=4)
        self.assertTrue(prof["use_shadow"])
        self.assertAlmostEqual(prof["shadow_strength"], 0.78, places=4)
        self.assertAlmostEqual(prof["shadow2_strength"], 0.45, places=4)
        self.assertTrue(prof["use_rim_shade"])
        self.assertTrue(prof["use_backlight"])
        self.assertTrue(prof["use_rim"])
        self.assertTrue(prof["use_matcap"])
        self.assertAlmostEqual(prof["matcap_blend"], 0.65, places=4)


class TestLiltoonNativeHlslAndConfig(unittest.TestCase):
    def test_body_config_vrc_liltoon_shaders_roundtrip(self) -> None:
        cfg = ProjectConfig()
        self.assertTrue(cfg.body.vrc_liltoon_shaders)
        cfg2 = ProjectConfig.from_dict({"body": {"vrc_liltoon_shaders": False}})
        self.assertFalse(cfg2.body.vrc_liltoon_shaders)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.json"
            cfg2.save(p)
            loaded = json.loads(p.read_text(encoding="utf-8"))
            self.assertFalse(loaded["body"]["vrc_liltoon_shaders"])
            self.assertFalse(ProjectConfig.load(p).body.vrc_liltoon_shaders)

    def test_latex_shader_params_defaults_vs_opaque_liltoon_hlsl(self) -> None:
        try:
            from skyrim_to_hd2.native_shader_mat import (
                EmissiveAnimParams,
                LatexShaderParams,
                _build_latex_exit_hlsl,
            )
        except ImportError as exc:
            self.skipTest(f"Optional dependency missing for native_shader_mat HLSL test: {exc}")

        base = LatexShaderParams()
        self.assertFalse(base.opaque_mode)
        self.assertEqual(base.toon_strength, 0.0)
        self.assertFalse(base.wants_anim_inputs())
        hlsl_base = _build_latex_exit_hlsl(base)
        self.assertNotIn("lit_toon", hlsl_base)
        self.assertIn("saturate(alpha_tex * 16.0)", hlsl_base)

        toon = LatexShaderParams(
            opaque_mode=True,
            double_sided=True,
            toon_strength=0.88,
            toon_shadow2_strength=0.4,
            toon_as_unlit=0.15,
            toon_rim_shade_strength=0.3,
            toon_backlight_strength=0.25,
            toon_rim_strength=0.35,
            toon_matcap_strength=0.4,
            toon_matcap_blend_mode=1,
            emissive_anim=EmissiveAnimParams(mode="none", emissive_intensity=1.0, has_emissive_tex=False),
        )
        # Static uniform glow without texture or scanline stays 0-extra-input compatible
        self.assertFalse(toon.wants_anim_inputs())
        hlsl_toon = _build_latex_exit_hlsl(toon)
        self.assertIn("float hole_mask = 1.0;", hlsl_toon)
        self.assertIn("alpha_eff = 1.0;", hlsl_toon)
        self.assertIn("lit_toon", hlsl_toon)
        self.assertIn("smoothstep(", hlsl_toon)
        self.assertIn("toon_bl", hlsl_toon)
        self.assertIn("toon_rm", hlsl_toon)
        self.assertIn("toon_mc", hlsl_toon)

        for mc_mode, expect_snip in (
            (0, "lerp(out_rgb, toon_mc"),
            (2, "1.0 - (1.0 - saturate(out_rgb))"),
            (3, "out_rgb *= lerp("),
        ):
            p_mc = LatexShaderParams(opaque_mode=True, toon_strength=0.8, toon_matcap_strength=0.5, toon_matcap_blend_mode=mc_mode)
            self.assertIn(expect_snip, _build_latex_exit_hlsl(p_mc))
            self.assertNotEqual(p_mc.cache_key(), base.cache_key())


if __name__ == "__main__":
    unittest.main()
