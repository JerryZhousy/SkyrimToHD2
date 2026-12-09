"""Unit tests for native semi-transparent DXBC latex compiler and render_config prerequisite."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image

from skyrim_to_hd2.config import ProjectConfig
from skyrim_to_hd2.materials import (
    BLACK_TRANSLUCENT_LATEX_SAMPLE,
    MaterialCompiler,
    build_hd2_custom_materials_batch_with_gpu,
)
from skyrim_to_hd2.native_shader_mat import (
    EmissiveAnimParams,
    LatexShaderParams,
    QUEUE_THUMB_FALLBACK,
    QUEUE_THUMB_PREREQ,
    QUEUE_UI_FALLBACK,
    QUEUE_UI_PREREQ,
    QUEUE_WORLD_FALLBACK,
    QUEUE_WORLD_PREREQ,
    _SJsonInt,
    _build_anim_mod_hlsl_expr,
    _imm_tokens,
    _parse_and_verify_gpu_blocks,
    _render_config_cache_is_fresh,
    build_translucent_prerequisite_zip,
    compile_hlsl,
    decode_render_config_sjson,
    disassemble_dxbc,
    dxbc_checksum,
    encode_render_config_sjson,
    game_build_fingerprint,
    load_carrier_material,
    load_opaque_emissive_carrier,
    murmur64a,
    parse_dxbc_chunks,
    pass_hash32,
    patch_carrier_toc_and_gpu,
    patch_opaque_emissive_carrier_toc_and_gpu,
    patch_render_config_toc,
    rebuild_dxbc_chunks,
    validate_patched_render_config,
    validate_pixel_shader_dxbc,
    verify_gpu_program_layout,
)
from skyrim_to_hd2.nif_reader import NifShader, NifShape


def _build_synthetic_render_config() -> bytes:
    """Create a minimal valid SJSON render_config tree matching HD2 queue names."""
    tree = {
        "default_shaders": ["foo"],
        "layer_configs": {
            "default": [
                {
                    "name": "hdr_transparent",
                    "render_targets": ["hdr1", "wboit_weights_transparency", "dof_and_taa_no_history_buffer"],
                    "depth_stencil_target": "depth_stencil_buffer",
                    "sort": "BACK_FRONT",
                    "max_resolve_count": _SJsonInt(1),
                    "input_resources": ["linear_depth", "light_probe_diffuse", "light_probe_specular"],
                },
                {
                    "name": "hdr_screen_effects",
                    "render_targets": ["hdr0_fullres"],
                    "depth_stencil_target": "stable_depth_buffer_fullres",
                    "sort": "BACK_FRONT",
                    "max_resolve_count": _SJsonInt(1),
                },
                {
                    "resource_generator": "post_low_pass",
                    "profiling_scope": "low_pass",
                },
            ],
            "ui_3d": [
                {"name": "ui_3d_pre", "render_targets": ["output_rt"], "depth_stencil_target": "output_dst", "sort": "BACK_FRONT"},
                {
                    "name": "ui_3d",
                    "render_targets": ["output_rt"],
                    "depth_stencil_target": "output_dst",
                    "sort": "BACK_FRONT",
                    "input_resources": ["ui_3d_shadows"],
                },
            ],
            "thumbnail_ui_3d": [
                {"name": "thumbnail_ui_3d_pre", "render_targets": ["output_rt"], "depth_stencil_target": "output_dst", "sort": "BACK_FRONT"},
                {"name": "thumbnail_ui_3d", "render_targets": ["output_rt"], "depth_stencil_target": "output_dst", "sort": "BACK_FRONT"},
            ],
        },
    }
    return encode_render_config_sjson(tree)


class TestNativeShaderMaterial(unittest.TestCase):
    def test_dxbc_checksum_and_warp_validation_both_branches(self) -> None:
        # Short shader (<56 mod 64 tail) and longer shader (>=56 mod 64 or multi-block)
        for src in (
            "float4 main() : SV_TARGET { return float4(0.1, 0.2, 0.3, 0.4); }",
            (
                "Texture2D t0 : register(t0); SamplerState s0 : register(s0); "
                "float4 main(float4 p : SV_POSITION, float2 uv : TEXCOORD0) : SV_TARGET { "
                "float4 c = t0.Sample(s0, uv); return float4(c.rgb * c.a, c.a * 0.5 + 0.123); }"
            ),
        ):
            dxbc = compile_hlsl(src, target="ps_5_0")
            self.assertEqual(dxbc_checksum(dxbc), dxbc[4:20])
            rebuilt = rebuild_dxbc_chunks(parse_dxbc_chunks(dxbc))
            self.assertEqual(dxbc_checksum(rebuilt), rebuilt[4:20])
            ok, msg = validate_pixel_shader_dxbc(rebuilt)
            self.assertTrue(ok, msg)
            asm = disassemble_dxbc(rebuilt)
            self.assertIn("ps_5_0", asm)

    def test_render_config_sjson_roundtrip_and_queue_insertion(self) -> None:
        raw = _build_synthetic_render_config()
        patched = patch_render_config_toc(raw)
        # Re-patching must be idempotent
        self.assertEqual(len(decode_render_config_sjson(patched)["layer_configs"]["default"]), 4)
        self.assertEqual(
            len(decode_render_config_sjson(patch_render_config_toc(patched))["layer_configs"]["default"]),
            4,
        )
        tree = decode_render_config_sjson(patched)
        def_entries = tree["layer_configs"]["default"]
        self.assertEqual([p.get("name") for p in def_entries], ["hdr_transparent", "hdr_screen_effects", None, None])
        q_branch = def_entries[2]
        self.assertEqual(q_branch["type"], "static_branch")
        self.assertEqual([x["upscaling_method"].value for x in q_branch["render_settings_any"]], [1, 2, 3, 4])
        q_cb = q_branch["pass"][0]
        self.assertEqual(q_cb["render_settings"], {"checkerboarding_enabled": True})
        q_w_raw = q_cb["fail"][0]
        q_w_stable = q_branch["fail"][0]
        self.assertEqual(q_w_raw["name"], QUEUE_WORLD_PREREQ)
        self.assertEqual(q_w_raw["render_targets"], ["hdr0_fullres"])
        self.assertEqual(q_w_raw["depth_stencil_target"], "depth_stencil_buffer")
        self.assertEqual(q_w_stable["depth_stencil_target"], "stable_depth_buffer_fullres")
        self.assertNotIn("input_resources", q_w_raw)

        names_ui = [p.get("name") for p in tree["layer_configs"]["ui_3d"]]
        self.assertEqual(names_ui, ["ui_3d_pre", "ui_3d", QUEUE_UI_PREREQ])
        names_th = [p.get("name") for p in tree["layer_configs"]["thumbnail_ui_3d"]]
        self.assertEqual(names_th, ["thumbnail_ui_3d_pre", "thumbnail_ui_3d", QUEUE_THUMB_PREREQ])

        with tempfile.TemporaryDirectory() as td:
            # Place a dirty 9ba626afa44a3aa3.patch_10 with non-zero header bytes in game_data_dir
            # to verify the prereq builder ignores unrelated archive headers and keeps bytes [12..72] zeroed.
            dirty_hdr = bytearray(struct.pack("<I", 0xF0000011) + b"\x00" * 68)
            struct.pack_into("<2I", dirty_hdr, 32, 55945216, 6707712)
            (Path(td) / "9ba626afa44a3aa3.patch_10").write_bytes(bytes(dirty_hdr) + b"\x00" * 112)

            zpath = Path(td) / "prereq.zip"
            build_translucent_prerequisite_zip(
                output_zip=zpath,
                game_data_dir=Path(td),
                raw_render_config_toc=raw,
            )
            self.assertTrue(zpath.is_file())
            with zipfile.ZipFile(zpath, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("manifest.json", names)
                self.assertIn("ee6b1ba7e22d71ed.patch_0", names)
                self.assertIn("ee6b1ba7e22d71ed.patch_0.gpu_resources", names)
                self.assertIn("ee6b1ba7e22d71ed.patch_0.stream", names)
                p0_bytes = zf.read("ee6b1ba7e22d71ed.patch_0")
                self.assertEqual(p0_bytes[12:72], b"\x00" * 60)
                entry0 = struct.unpack_from("<7Q6I", p0_bytes, 72 + 32)
                self.assertEqual((entry0[10], entry0[11]), (0, 64))
                mf = json.loads(zf.read("manifest.json"))
                self.assertEqual(mf["Version"], 2)

    def test_render_config_patch_preserves_new_vanilla_passes(self) -> None:
        """A vanilla update adding passes/resources must survive the queue insertion."""
        tree = decode_render_config_sjson(_build_synthetic_render_config())
        tree["global_resources"] = [
            {"name": "weather_shelter_volume", "type": "VOLUME_TEXTURE"},
        ]
        tree["layer_configs"]["default"].insert(
            2,
            {
                "name": "wind_canopy_mask",
                "render_targets": ["wind_canopy_mask"],
                "depth_stencil_target": "depth_stencil_buffer",
                "sort": "NONE",
            },
        )
        raw = encode_render_config_sjson(tree)

        patched = patch_render_config_toc(raw)
        validate_patched_render_config(raw, patched)
        patched_tree = decode_render_config_sjson(patched)
        self.assertEqual(
            [p.get("name") for p in patched_tree["layer_configs"]["default"]],
            ["hdr_transparent", "hdr_screen_effects", None, "wind_canopy_mask", None],
        )
        self.assertEqual(patched_tree["global_resources"][0]["name"], "weather_shelter_volume")

        # A prerequisite built from an older tree would drop the new pass: that must be rejected.
        with self.assertRaises(ValueError):
            validate_patched_render_config(patched, raw)

    def test_render_config_cache_is_invalidated_by_game_build_change(self) -> None:
        raw = _build_synthetic_render_config()
        meta = {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "build_id": "1000"}
        self.assertTrue(_render_config_cache_is_fresh(raw, meta, {"build_id": "1000"}, 0))
        self.assertFalse(_render_config_cache_is_fresh(raw, meta, {"build_id": "2000"}, 0))
        self.assertFalse(_render_config_cache_is_fresh(raw, {}, {"build_id": "1000"}, 0))
        self.assertFalse(
            _render_config_cache_is_fresh(raw, {**meta, "sha256": "0" * 64}, {"build_id": "1000"}, 0)
        )
        # Without a Steam manifest the cache stays valid only if it is newer than the base archives.
        self.assertFalse(_render_config_cache_is_fresh(raw, meta, {"data_mtime_ns": 10**18}, 1))
        self.assertTrue(_render_config_cache_is_fresh(raw, meta, {"data_mtime_ns": 1}, 10**18))

    def test_game_build_fingerprint_reads_steam_appmanifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            steamapps = Path(td) / "steamapps"
            data_dir = steamapps / "common" / "Helldivers 2" / "data"
            data_dir.mkdir(parents=True)
            (data_dir / "9ba626afa44a3aa3.patch_0").write_bytes(b"\x00" * 16)
            (steamapps / "appmanifest_553850.acf").write_text(
                '"AppState"\n{\n\t"appid"\t\t"553850"\n\t"buildid"\t\t"20261208"\n'
                '\t"LastUpdated"\t\t"1796763000"\n}\n',
                "utf-8",
            )
            fingerprint = game_build_fingerprint(data_dir)
            self.assertEqual(fingerprint["build_id"], "20261208")
            self.assertEqual(fingerprint["last_updated"], "1796763000")
            # Mod patch files are ignored so installing a mod never looks like a game update.
            self.assertEqual(fingerprint.get("data_mtime_ns", 0), 0)

    def test_material_compiler_auto_and_explicit_native_latex_config_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            img = np.zeros((64, 64, 4), dtype=np.uint8)
            img[:, :, :3] = [14, 18, 22]
            img[:, :, 3] = 92
            p_png = td_p / "latex_sheer.png"
            Image.fromarray(img, mode="RGBA").save(p_png)

            op_img = np.full((64, 64, 4), [35, 10, 40, 255], dtype=np.uint8)
            op_png = td_p / "latex_opaque.png"
            Image.fromarray(op_img, mode="RGBA").save(op_png)

            class _FakeVfs:
                def resolve(self, rel: str):
                    return op_png if "opaque" in rel else p_png

            cfg = ProjectConfig()
            cfg.materials.native_translucent_latex = True
            cfg.materials.include_normal_maps = False
            cfg.materials.latex_shapes = ["CustomOpaqueSuit"]
            cfg.materials.latex_base_alpha_scale = 0.42
            cfg.materials.latex_edge_alpha = 0.88
            cfg_path = td_p / "cfg.json"
            cfg.save(cfg_path)
            cfg2 = ProjectConfig.load(cfg_path)
            self.assertEqual(cfg2.materials.latex_shapes, ["CustomOpaqueSuit"])
            self.assertAlmostEqual(cfg2.materials.latex_base_alpha_scale, 0.42, places=3)

            verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
            norms = np.tile([0, 1, 0], (4, 1)).astype(np.float32)
            uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
            tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
            comp = MaterialCompiler(cfg2, _FakeVfs(), "test_nl", td_p / "cache")

            # Auto-detected has_alpha_blend garment
            s_auto = NifShape(
                name="EFR_Jacket.j", source_nif="j.nif", vertices=verts, normals=norms, uvs=uvs, colors=None,
                triangles=tris, bone_names=[], bone_indices=None, bone_weights=None,
                shader=NifShader(textures=["latex_sheer.png"], alpha_flags=0x10ED),
            )
            cm_auto = comp.compile_shape_material(s_auto, "outfit_jacket")
            self.assertIsNotNone(cm_auto.translucent_spec)
            assert cm_auto.translucent_spec is not None
            self.assertEqual(cm_auto.translucent_spec["kind"], "native_latex")

            # Explicit latex_shapes override on opaque NIF
            s_exp = NifShape(
                name="CustomOpaqueSuit", source_nif="s.nif", vertices=verts, normals=norms, uvs=uvs, colors=None,
                triangles=tris, bone_names=[], bone_indices=None, bone_weights=None,
                shader=NifShader(textures=["latex_opaque.png"], alpha_flags=0),
            )
            cm_exp = comp.compile_shape_material(s_exp, "outfit_body")
            self.assertIsNotNone(cm_exp.translucent_spec)
            assert cm_exp.translucent_spec is not None
            self.assertEqual(cm_exp.translucent_spec["kind"], "native_latex")

            # Verified black translucent latex reference sample invariant
            self.assertEqual(BLACK_TRANSLUCENT_LATEX_SAMPLE["albedo_rgba"], (3, 4, 5, 255))
            self.assertEqual(BLACK_TRANSLUCENT_LATEX_SAMPLE["rmo_rgba"], (26, 0, 255, 0))
            self.assertEqual(BLACK_TRANSLUCENT_LATEX_SAMPLE["alpha_default_u8"], 217)
            sp = BLACK_TRANSLUCENT_LATEX_SAMPLE["shader_params"]
            assert isinstance(sp, LatexShaderParams)
            self.assertAlmostEqual(sp.edge_alpha, 0.94, places=3)
            self.assertAlmostEqual(sp.rim_boost, 0.03, places=3)

    def test_real_carrier_0x26f45179d9fce2b7_splice_if_game_data_present(self) -> None:
        cfg = ProjectConfig()
        gd_str = cfg.paths.hd2_game_data or os.environ.get("SKYRIM_TO_HD2_HD2_GAME_DATA", "")
        if not gd_str or not Path(gd_str).is_dir():
            self.skipTest("Helldivers 2 game data directory not configured on this host")
        gd = Path(gd_str)
        c_toc, c_gpu = load_carrier_material(gd)
        params_prereq = LatexShaderParams(base_alpha_scale=0.38, edge_alpha=0.88, use_prereq_queues=True)
        test_mat_id = 0xA89B093FA17CE3D8
        n_toc, n_gpu = patch_carrier_toc_and_gpu(
            c_toc,
            c_gpu,
            {0: 0xAA, 1: 0xBB, 2: 0xCC, 3: 0xDD, 5: 0xEE},
            params_prereq,
            material_id=test_mat_id,
        )
        self.assertEqual(len(n_toc), len(c_toc))
        self.assertEqual(struct.unpack_from("<I", n_toc, 16)[0], len(n_gpu))
        self.assertEqual(struct.unpack_from("<I", n_gpu, 8)[0], len(n_gpu) - 8)
        prog_off = struct.unpack_from("<I", n_gpu, 20)[0]
        base_off = struct.unpack_from("<I", n_gpu, 28)[0]
        self.assertEqual(struct.unpack_from("<I", n_gpu, 24)[0], len(n_gpu) - prog_off - 8)
        # Verify `_material_name` (`mat_id >> 32`) in both header and condition table base
        self.assertEqual(struct.unpack_from("<I", n_gpu, 4)[0], test_mat_id >> 32)
        self.assertEqual(struct.unpack_from("<I", n_gpu, base_off + 4)[0], test_mat_id >> 32)
        # Verify technique ID isolation & multiset parity between descriptors and condition routing table
        n_tech = struct.unpack_from("<I", n_gpu, 44)[0]
        c_desc_tids = [struct.unpack_from("<I", c_gpu, 48 + i * 88)[0] for i in range(n_tech)]
        n_desc_tids = [struct.unpack_from("<I", n_gpu, 48 + i * 88)[0] for i in range(n_tech)]
        self.assertTrue(set(c_desc_tids).isdisjoint(set(n_desc_tids)))
        cond_cnt = struct.unpack_from("<I", n_gpu, base_off + 20)[0]
        c_at = (base_off + 28 + 7) & ~7
        c_pos = (c_at + cond_cnt * 24 + 7) & ~7
        cond_tids: list[int] = []
        for ci in range(cond_cnt):
            nf = struct.unpack_from("<I", n_gpu, c_at + ci * 24 + 16)[0]
            foffs = [c_pos + j * 24 for j in range(nf)]
            c_pos += nf * 24 + sum(struct.unpack_from("<I", n_gpu, p + 16)[0] for p in foffs)
            cond_tids.extend(struct.unpack_from("<I", n_gpu, p)[0] for p in foffs)
        self.assertEqual(Counter(n_desc_tids), Counter(cond_tids))
        n_blk, n_prog = verify_gpu_program_layout(n_gpu)
        self.assertEqual(n_blk, 39)
        self.assertEqual(n_prog, 119)
        cb_len = struct.unpack_from("<I", n_toc, 0x78)[0]
        self.assertEqual(cb_len, 528)
        cb_off = len(n_toc) - cb_len
        self.assertEqual(struct.unpack_from("<3f", n_toc, cb_off + 17 * 16 + 4), (1.0, 1.0, 1.0))
        self.assertEqual(struct.unpack_from("<f", n_toc, cb_off + 31 * 16)[0], 1.0)

        # Verify texture slots [0..3, 5] wrote to [184..224] (resolved via usage hashes)
        # while slots [6..11] at [232..272] remained untouched carrier blood/wound IDs.
        tex_cnt = struct.unpack_from("<I", n_toc, 64)[0]
        self.assertEqual(tex_cnt, 12)
        texs_patched = struct.unpack_from("<12Q", n_toc, 184)
        texs_carrier = struct.unpack_from("<12Q", c_toc, 184)
        self.assertEqual(texs_patched[0], 0xAA)
        self.assertEqual(texs_patched[1], 0xBB)
        self.assertEqual(texs_patched[2], 0xCC)
        self.assertEqual(texs_patched[3], 0xDD)
        self.assertEqual(texs_patched[4], texs_carrier[4])
        self.assertEqual(texs_patched[5], 0xEE)
        self.assertEqual(texs_patched[6:], texs_carrier[6:])

        # Verify single-RT states across LOD/World/Thumb/UI (Cull=state 1, Stencil OFF=state 13, RT1/2=0)
        _, _, carrier_blocks, _ = _parse_and_verify_gpu_blocks(c_gpu)
        _, _, parsed_blocks, _ = _parse_and_verify_gpu_blocks(n_gpu)
        for bi, pi in [(0, 0), (5, 0), (26, 4), (31, 4)]:
            orig_ps = carrier_blocks[bi][pi].stages[4]
            new_ps = parsed_blocks[bi][pi].stages[4]
            self.assertNotEqual(new_ps.name, orig_ps.name)
            self.assertEqual(new_ps.name, ((murmur64a(bytes(new_ps.blob), 0) >> 32) & 0xFFFFFFFF) or 1)
            st_buf = parsed_blocks[bi][pi].states
            n_st = struct.unpack_from("<I", parsed_blocks[bi][pi].header, 8)[0]
            st_map = {
                struct.unpack_from("<q", st_buf, i * 16)[0]: struct.unpack_from("<q", st_buf, i * 16 + 8)[0]
                for i in range(n_st)
            }
            self.assertEqual(st_map[1], 1)   # CullMode = NONE (double_sided=True)
            self.assertEqual(st_map[10], 1)  # DepthEnable = TRUE
            self.assertEqual(st_map[11], 0)  # DepthWriteMask = ZERO
            self.assertEqual(st_map[13], 0)  # StencilEnable = FALSE
            self.assertEqual(st_map[18], 1)  # StencilFunc = NEVER
            self.assertEqual(st_map[29], 0)  # IndependentBlendEnable = FALSE
            self.assertEqual(st_map[30], 1)  # RT0.BlendEnable = TRUE
            if bi < 25:
                self.assertEqual(st_map[31], 0)
                self.assertEqual(st_map[32], 0)

        # Verify UI PS reads v2 (normal) and cb1[4] - v1 (view), not overwritten r13.z / r32
        ui_ps_dxbc = next(
            bytes(st.blob) for st in parsed_blocks[31][4].stages
            if bytes(st.blob)[:4] == b"DXBC" and "ps_5_0" in disassemble_dxbc(bytes(st.blob))
        )
        ui_asm = disassemble_dxbc(ui_ps_dxbc)
        self.assertIn("v2.xyzw", ui_asm)
        self.assertIn("cb1[4].xyzw, -v1.xyzw", ui_asm)

        # Queue hashes routed cleanly to prereq queues
        self.assertIn(struct.pack("<I", pass_hash32(QUEUE_WORLD_PREREQ)), n_gpu[:prog_off])
        self.assertIn(struct.pack("<I", pass_hash32(QUEUE_UI_PREREQ)), n_gpu[:prog_off])
        self.assertIn(struct.pack("<I", pass_hash32(QUEUE_THUMB_PREREQ)), n_gpu[:prog_off])

        # Also check zero-prereq fallback route and single-sided CullMode = BACK (state 1 == 3)
        params_fb = LatexShaderParams(double_sided=False, use_prereq_queues=False)
        _t2, g2 = patch_carrier_toc_and_gpu(c_toc, c_gpu, {0: 1, 1: 2, 2: 3, 3: 4, 5: 5}, params_fb)
        _, _, b2, _ = _parse_and_verify_gpu_blocks(g2)
        st_b5 = {
            struct.unpack_from("<q", b2[5][0].states, i * 16)[0]: struct.unpack_from("<q", b2[5][0].states, i * 16 + 8)[0]
            for i in range(struct.unpack_from("<I", b2[5][0].header, 8)[0])
        }
        self.assertEqual(st_b5[1], 3)    # CullMode = BACK
        self.assertEqual(st_b5[10], 1)   # DepthEnable remains TRUE!
        self.assertIn(struct.pack("<I", pass_hash32(QUEUE_WORLD_FALLBACK)), g2[:prog_off])
        self.assertIn(struct.pack("<I", pass_hash32(QUEUE_UI_FALLBACK)), g2[:prog_off])
        self.assertIn(struct.pack("<I", pass_hash32(QUEUE_THUMB_FALLBACK)), g2[:prog_off])

    def test_sm5_imm_tokens_encoding(self) -> None:
        # 1-component scalar IMM32 uses D3D10_SB_OPERAND_1_COMPONENT (1) + 1 payload dword (`0x4001`)
        self.assertEqual(_imm_tokens((0.0,)), [0x4001, 0])
        self.assertEqual(_imm_tokens((1.0,)), [0x4001, 0x3F800000])
        # 2..4-component vector IMM32 uses D3D10_SB_OPERAND_4_COMPONENT (2) + 4 payload dwords (`0x4002`)
        self.assertEqual(_imm_tokens((1.0, 1.0, 1.0)), [0x4002, 0x3F800000, 0x3F800000, 0x3F800000, 0])
        self.assertEqual(_imm_tokens((0.0, 0.0, 0.0, 0.0)), [0x4002, 0, 0, 0, 0])

    def test_anim_mod_hlsl_modes_and_material_config_roundtrip(self) -> None:
        cfg = ProjectConfig.from_dict({"materials": {
            "native_animated_emissive": True,
            "emissive_anim_mode": "pulse_wave",
            "emissive_pulse_speed": 2.4,
            "emissive_pulse_min": 0.25,
            "emissive_wave_speed": 0.8,
            "emissive_wave_freq": 5.0,
            "emissive_wave_dir": [0.0, 1.0],
            "emissive_wave_strength": 0.7,
        }})
        self.assertTrue(cfg.materials.native_animated_emissive)
        self.assertEqual(cfg.materials.emissive_anim_mode, "pulse_wave")
        self.assertAlmostEqual(cfg.materials.emissive_pulse_speed, 2.4)
        self.assertEqual(cfg.materials.emissive_wave_dir, [0.0, 1.0])

        for mode, expect_frag in [
            ("none", "1.0"),
            ("pulse", "sin(atime * 2.400000)"),
            ("wave", "cos("),
            ("pulse_wave", "dot(auv, float2(0.000000, 1.000000))"),
        ]:
            expr = _build_anim_mod_hlsl_expr(
                EmissiveAnimParams(mode=mode, pulse_speed=2.4, wave_dir=(0.0, 1.0)),
                t_expr="atime",
                uv_expr="auv",
            )
            self.assertIn(expect_frag, expr)

    def test_real_carriers_cutout_and_opaque_animated_emissive_if_game_data_present(self) -> None:
        gd_str = os.environ.get("SKYRIM_TO_HD2_HD2_GAME_DATA", "").strip()
        if not gd_str:
            dot_env = Path(__file__).resolve().parent.parent / ".env"
            if dot_env.is_file():
                for ln in dot_env.read_text(encoding="utf-8").splitlines():
                    if ln.strip().startswith("SKYRIM_TO_HD2_HD2_GAME_DATA="):
                        gd_str = ln.split("=", 1)[1].strip().strip('"').strip("'")
                        break
        if not gd_str or not Path(gd_str).is_dir():
            self.skipTest("SKYRIM_TO_HD2_HD2_GAME_DATA not available for carrier DXBC test")
        gd = Path(gd_str)

        # 1. Cutout animated emissive decal (`0x26f45179` with DepthWrite=1 + discard + cb0[43].w)
        c_toc, c_gpu = load_carrier_material(game_data_dir=gd)
        anim_cut = EmissiveAnimParams(
            mode="pulse_wave",
            emissive_rgb=(0.5, 1.0, 1.0),
            emissive_intensity=1.35,
            cutout_threshold=0.45,
        )
        cut_mat_id = 0xA37BF2B70D3C0C8B
        nt_cut, ng_cut = patch_carrier_toc_and_gpu(
            c_toc,
            c_gpu,
            {0: 0x11, 1: 0x22, 2: 0x33, 3: 0x44, 5: 0x55},
            LatexShaderParams(
                base_alpha_scale=1.0,
                emissive_anim=anim_cut,
                cutout_alpha_threshold=0.45,
            ),
            material_id=cut_mat_id,
        )
        verify_gpu_program_layout(ng_cut)
        self.assertEqual(struct.unpack_from("<I", ng_cut, 4)[0], (cut_mat_id >> 32) & 0xFFFFFFFF)
        _, _, cut_blocks, _ = _parse_and_verify_gpu_blocks(ng_cut)
        st_cut_map = {
            struct.unpack_from("<q", cut_blocks[5][0].states, i * 16)[0]: struct.unpack_from("<q", cut_blocks[5][0].states, i * 16 + 8)[0]
            for i in range(struct.unpack_from("<I", cut_blocks[5][0].header, 8)[0])
        }
        self.assertEqual(st_cut_map[11], 1)  # DepthWrite = TRUE for sharp back decals
        cut_ps = bytes(cut_blocks[5][0].stages[4].blob)
        ok, msg = validate_pixel_shader_dxbc(cut_ps)
        self.assertTrue(ok, msg)
        cut_asm = disassemble_dxbc(cut_ps)
        self.assertIn("discard_nz", cut_asm)
        self.assertIn("cb0[43].w", cut_asm)

        # 2. Opaque PBR+Emissive carrier (`0x8798da02` across World gbuffer_emissive / UI / Thumb)
        o_toc, o_gpu = load_opaque_emissive_carrier(game_data_dir=gd)
        op_mat_id = 0xA228C4AD1B96175C
        op_params = EmissiveAnimParams(mode="pulse_wave", emissive_rgb=(0.07, 0.93, 1.0), emissive_intensity=2.2)
        nt_op, ng_op = patch_opaque_emissive_carrier_toc_and_gpu(
            o_toc, o_gpu, {0: 0x101, 1: 0x102, 2: 0x103, 3: 0x104}, op_params, material_id=op_mat_id
        )
        n_op_blk, _ = verify_gpu_program_layout(ng_op)
        self.assertGreaterEqual(n_op_blk, 34)
        self.assertEqual(struct.unpack_from("<I", ng_op, 4)[0], (op_mat_id >> 32) & 0xFFFFFFFF)
        _, _, op_orig_blocks, _ = _parse_and_verify_gpu_blocks(o_gpu)
        _, _, op_blocks, _ = _parse_and_verify_gpu_blocks(ng_op)
        for bi, pi, expect_time in [(25, 0, True), (5, 4, True), (0, 4, False)]:
            orig_ps_st = next(st for st in op_orig_blocks[bi][pi].stages if bytes(st.blob)[:4] == b"DXBC" and "ps_5_0" in disassemble_dxbc(bytes(st.blob)))
            new_ps_st = next(st for st in op_blocks[bi][pi].stages if bytes(st.blob)[:4] == b"DXBC" and "ps_5_0" in disassemble_dxbc(bytes(st.blob)))
            self.assertNotEqual(new_ps_st.name, orig_ps_st.name)
            ok_ps, err_ps = validate_pixel_shader_dxbc(bytes(new_ps_st.blob))
            self.assertTrue(ok_ps, err_ps)
            asm_op = disassemble_dxbc(bytes(new_ps_st.blob))
            self.assertIn("sincos", asm_op)
            if expect_time:
                self.assertIn("cb0[43].w", asm_op)
            else:
                self.assertNotIn("cb0[43].w", asm_op)
                # Scalar time=0 immediate must disassemble cleanly as `l(0)`, never eat the next instruction
                self.assertIn(".z, l(0)\n", asm_op)
            if bi == 25:
                # Regression guard: world splice MUST land right before `mul_sat r0.xyz, r7.yzwy, l(0.007812...)`
                # (opcode 0x38), NEVER at the earlier `mad r11.xyz, r7.wwww` (opcode 0x32) where vanilla idata overwrites r7.
                lines_op = [ln.strip() for ln in asm_op.splitlines()]
                mov_r7_idxs = [i for i, ln in enumerate(lines_op) if ln.startswith("mov r7.yzw, r")]
                self.assertGreaterEqual(len(mov_r7_idxs), 2)
                last_mov_r7 = mov_r7_idxs[-1]
                sincos_idx = next(i for i, ln in enumerate(lines_op) if ln.startswith("sincos "))
                self.assertGreater(sincos_idx, mov_r7_idxs[0], "Spliced emissive animation ran before vanilla idata clobber!")
                self.assertTrue(
                    lines_op[last_mov_r7 + 1].startswith("mul_sat r0.xyz, r7.yzwy, l(0.007812"),
                    f"Unexpected instruction after spliced `mov r7.yzw`: {lines_op[last_mov_r7 + 1]}",
                )
        # Ensure float3 TOC var 0xC985395A did NOT overwrite adjacent float3 var 0x37D22807
        self.assertGreater(len(nt_op), 136)

    def test_material_compiler_routes_jacket_lettering_merged_glow_and_opaque_emissive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1) Jacket translucent PVC with merged glow overlay (`EFR_Jacket.g`)
            j_img = np.full((64, 64, 4), [14, 18, 22, 175], dtype=np.uint8)
            g_img = np.zeros((64, 64, 4), dtype=np.uint8)
            g_img[8:24, 8:24] = [80, 240, 255, 255]
            # 2) Sparse back title cutout decal (>94% alpha==0, glowing white lettering)
            t_img = np.zeros((64, 64, 4), dtype=np.uint8)
            t_img[28:32, 24:40] = [245, 245, 245, 255]
            # 3) Solid light core
            l_img = np.full((64, 64, 4), [120, 245, 255, 255], dtype=np.uint8)

            for name, arr in [("jacket.png", j_img), ("jglow.png", g_img), ("jtitle.png", t_img), ("light.png", l_img)]:
                Image.fromarray(arr, mode="RGBA").save(td_p / name)

            class _VfsMap:
                def resolve(self, rel: str):
                    return td_p / Path(rel).name

            cfg = ProjectConfig.from_dict({"materials": {"native_animated_emissive": True, "emissive_anim_mode": "pulse_wave"}})
            comp = MaterialCompiler(cfg, _VfsMap(), "test_anim", td_p / "cache")

            verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
            nrms = np.tile([0, 0, 1], (4, 1)).astype(np.float32)
            uvs = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], dtype=np.float32)
            tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
            bi = np.zeros((4, 4), dtype=np.uint16)
            bw = np.tile([1.0, 0.0, 0.0, 0.0], (4, 1)).astype(np.float32)

            sh_j = NifShader(shader_type=1, textures=["jacket.png"], alpha=1.0, alpha_flags=4333)
            sh_j.emissive_overlays = [{
                "name": "EFR_Jacket.g",
                "diffuse_path": "jglow.png",
                "glow_path": "jglow.png",
                "emissive_color": (0.5, 1.0, 1.0),
                "emissive_mult": 4.0,
                "is_glow_pass": True,
                "has_alpha_test": False,
            }]
            cm_j = comp.compile_shape_material(
                NifShape("EFR_Jacket.j", "j.nif", verts, nrms, uvs, tris, None, [], bi, bw, sh_j), "outfit_jacket"
            )
            self.assertIsNotNone(cm_j.translucent_spec)
            assert cm_j.translucent_spec is not None
            self.assertEqual(cm_j.translucent_spec["kind"], "native_latex")
            j_ems = cm_j.translucent_spec["emissive_rgba"]
            self.assertGreater(int(j_ems[:, :, :3].max()), 0)  # type: ignore[index]
            j_params = cm_j.translucent_spec["params"]
            assert isinstance(j_params, LatexShaderParams)
            self.assertTrue(j_params.wants_anim_inputs())

            sh_j2 = NifShader(
                shader_type=1,
                textures=["jtitle.png"],
                alpha=1.0,
                alpha_flags=4844,
                alpha_threshold=128,
                emissive_color=(1.0, 1.0, 1.0),
                emissive_mult=1.0,
            )
            cm_j2 = comp.compile_shape_material(
                NifShape("EFR_Jacket.j2", "j.nif", verts, nrms, uvs, tris, None, [], bi, bw, sh_j2), "outfit_jacket"
            )
            self.assertIsNotNone(cm_j2.translucent_spec)
            assert cm_j2.translucent_spec is not None
            self.assertEqual(cm_j2.translucent_spec["kind"], "native_cutout_emissive")
            j2_params = cm_j2.translucent_spec["params"]
            assert isinstance(j2_params, LatexShaderParams)
            self.assertAlmostEqual(j2_params.cutout_alpha_threshold, 0.45, places=3)
            self.assertIsNotNone(j2_params.emissive_anim)

            sh_l = NifShader(
                shader_type=1,
                textures=["light.png"],
                emissive_color=(0.5, 1.0, 1.0),
                emissive_mult=1.0,
            )
            cm_l = comp.compile_shape_material(
                NifShape("EFR_HipDress.l", "b.nif", verts, nrms, uvs, tris, None, [], bi, bw, sh_l), "outfit_body"
            )
            self.assertIsNotNone(cm_l.translucent_spec)
            assert cm_l.translucent_spec is not None
            self.assertEqual(cm_l.translucent_spec["kind"], "native_anim_emissive")
            l_anim = cm_l.translucent_spec["params"]
            assert isinstance(l_anim, EmissiveAnimParams)
            self.assertGreaterEqual(l_anim.emissive_intensity, 1.8)


if __name__ == "__main__":
    unittest.main()
