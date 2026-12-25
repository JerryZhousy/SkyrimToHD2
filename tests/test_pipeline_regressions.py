"""Regression tests for MO2 discovery, BodySlide, skeleton/armpit smoothing, IAS diffeomorphism, preview Z-buffer, and CLI/config."""

from __future__ import annotations

from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from skyrim_to_hd2.bodyslide import DiffCache, _parse_weight_fraction, find_outfit_slidersets
from skyrim_to_hd2.cli import _build_parser, _load_or_make_config
from skyrim_to_hd2.config import ProjectConfig
from skyrim_to_hd2.hd2_base_mod import _is_material_pack_dir_name
from skyrim_to_hd2.hd2_base_ias_rig import (
    _apply_spatial_physics_weights,
    _lock_garment_armpit_weights_to_skin,
    _synchronize_girdle_and_strip_sockets,
    build_base_mod_ias_custom_rig,
    eval_feminine_ias_diffeomorphism,
    eval_feminine_ias_normals,
)
from skyrim_to_hd2.ias_exporter import murmur32_hd2, stabilize_unit_lod_and_culling_bounds
from skyrim_to_hd2.mo2 import _apply_weight_variant, _is_ignored_nif, _nif_weight_suffix, parse_esp_outfit_variants
from skyrim_to_hd2.nif_reader import NifFile, NifShader, NifShape
from skyrim_to_hd2.preview import _render_panel
from skyrim_to_hd2.selector import apply_outfit_texture_selection, find_sibling_texture_variants
from skyrim_to_hd2.skeleton import (
    SkyrimSkeleton,
    _dqs_skin,
    align_shape_to_skeleton,
    smooth_armpit_weight_cliffs,
)


def _dummy_skeleton() -> SkyrimSkeleton:
    mats: dict[str, np.ndarray] = {}
    parents: dict[str, str | None] = {}
    positions = {
        "NPC Pelvis [Pelv]": [0.0, 0.0, 68.0],
        "NPC Spine2 [Spn2]": [0.0, -5.0, 92.0],
        "NPC Head [Head]": [0.0, 0.0, 120.0],
        "NPC L Clavicle [LClv]": [-2.0, 0.0, 108.0],
        "NPC L UpperArm [LUar]": [-13.0, -5.0, 106.0],
        "NPC L UpperarmTwist1 [LUt1]": [-13.0, -5.0, 106.0],
        "NPC R Clavicle [RClv]": [2.0, 0.0, 108.0],
        "NPC R UpperArm [RUar]": [13.0, -5.0, 106.0],
    }
    for name, pos in positions.items():
        m = np.eye(4, dtype=np.float64)
        m[:3, 3] = pos
        mats[name] = m
        parents[name] = None
    nf = NifFile("dummy.nif", 12, 100, {}, {}, [])
    return SkyrimSkeleton(nf, mats, parents)


class TestMo2AndBodySlideRegressions(unittest.TestCase):
    def test_is_ignored_nif_does_not_exclude_female_folder(self) -> None:
        self.assertFalse(_is_ignored_nif(Path(r"C:\MO2\mods\Test\meshes\armor\set\female\jacket_1.nif")))
        self.assertFalse(_is_ignored_nif(Path("meshes/armor/set/female/dress_1.nif")))
        self.assertTrue(_is_ignored_nif(Path(r"C:\MO2\mods\Test\meshes\armor\set\male\jacket_1.nif")))
        self.assertTrue(_is_ignored_nif(Path("meshes/armor/set/male/jacket_1.nif")))
        self.assertTrue(_is_ignored_nif(Path(r"meshes\armor\set\jacket_gnd.nif")))
        self.assertTrue(_is_ignored_nif(Path(r"meshes\armor\set\1stpersonjacket.nif")))

    def test_continuous_weight_nif_suffix_normalization(self) -> None:
        self.assertEqual(_nif_weight_suffix("0"), "0")
        self.assertEqual(_nif_weight_suffix("1"), "1")
        self.assertEqual(_nif_weight_suffix("100"), "1")
        self.assertEqual(_nif_weight_suffix("50"), "1")
        self.assertEqual(_nif_weight_suffix("20"), "0")
        self.assertEqual(_nif_weight_suffix("0.25"), "0")
        self.assertEqual(_nif_weight_suffix("0.75"), "1")
        self.assertEqual(_apply_weight_variant("meshes\\armor\\jacket_1.nif", "20")[0], "meshes\\armor\\jacket_0.nif")
        self.assertAlmostEqual(_parse_weight_fraction("50"), 0.5)
        self.assertAlmostEqual(_parse_weight_fraction("1"), 1.0)
        self.assertAlmostEqual(_parse_weight_fraction("0"), 0.0)

    def test_find_outfit_slidersets_keeps_female_output_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "CalienteTools" / "BodySlide" / "SliderSets"
            sdir.mkdir(parents=True)
            osp = sdir / "test.osp"
            osp.write_text(
                "<SliderSetInfo version='1'>"
                "<SliderSet name='FemaleDress'><DataFolder>D</DataFolder><SourceFile>d.nif</SourceFile>"
                "<OutputPath>meshes\\armor\\mod\\female</OutputPath><OutputFile>dress</OutputFile></SliderSet>"
                "<SliderSet name='MaleArmor'><DataFolder>M</DataFolder><SourceFile>m.nif</SourceFile>"
                "<OutputPath>meshes\\armor\\mod\\male</OutputPath><OutputFile>cuirass</OutputFile></SliderSet>"
                "</SliderSetInfo>",
                encoding="utf-8",
            )
            sets = find_outfit_slidersets(Path(tmp))
            names = [s.name for s in sets]
            self.assertIn("FemaleDress", names)
            self.assertNotIn("MaleArmor", names)

    def test_osd_and_bsd_binary_diff_loading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            osd_p = Path(tmp) / "test.osd"
            block_nm = b"TestMorph"
            rec = struct.pack("<Hfff", 3, 1.5, -2.0, 0.25)
            osd_p.write_bytes(b"\x00DSO" + struct.pack("<II", 1, 1) + bytes([len(block_nm)]) + block_nm + struct.pack("<H", 1) + rec)

            bsd_p = Path(tmp) / "test.bsd"
            bsd_p.write_bytes(b"BSD\x00" + struct.pack("<II", 1, 1) + rec)

            dc = DiffCache()
            blocks = dc.load_osd(osd_p)
            self.assertIn("TestMorph", blocks)
            self.assertEqual(int(blocks["TestMorph"]["i"][0]), 3)
            self.assertAlmostEqual(float(blocks["TestMorph"]["dx"][0]), 1.5, places=5)

            bsd_arr = dc.load_bsd(bsd_p)
            self.assertEqual(len(bsd_arr), 1)
            self.assertAlmostEqual(float(bsd_arr["dy"][0]), -2.0, places=5)


class TestSkeletonAndArmpitSmoothing(unittest.TestCase):
    def test_align_shape_to_skeleton_keeps_40_unit_guard(self) -> None:
        skel = _dummy_skeleton()
        # LE-style head already at z=120 with identity inv_bind MUST NOT be lifted to z=240
        verts_world = np.array([[0.0, 0.0, 118.0], [1.0, 0.0, 122.0]], dtype=np.float64)
        sh = NifShape(
            name="HeadLE",
            source_nif="head.nif",
            vertices=verts_world.copy(),
            normals=np.tile([[0.0, 1.0, 0.0]], (2, 1)),
            uvs=np.zeros((2, 2)),
            triangles=np.zeros((0, 3), dtype=np.int32),
            colors=None,
            bone_names=["NPC Head [Head]"],
            bone_indices=np.array([[0, -1, -1, -1], [0, -1, -1, -1]], dtype=np.int32),
            bone_weights=np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            shader=NifShader(),
            bone_inv_binds=[np.eye(4, dtype=np.float64)],
        )
        align_shape_to_skeleton(sh, skel)
        np.testing.assert_allclose(sh.vertices, verts_world, atol=1e-6)

        # CharGen bone-local eyes near z=0 SHOULD be lifted to z=120
        sh_local = NifShape(
            name="EyesLocal",
            source_nif="eyes.nif",
            vertices=np.array([[0.0, 2.0, 0.0], [1.0, 2.0, 0.5]], dtype=np.float64),
            normals=np.tile([[0.0, 1.0, 0.0]], (2, 1)),
            uvs=np.zeros((2, 2)),
            triangles=np.zeros((0, 3), dtype=np.int32),
            colors=None,
            bone_names=["NPC Head [Head]"],
            bone_indices=np.array([[0, -1, -1, -1], [0, -1, -1, -1]], dtype=np.int32),
            bone_weights=np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            shader=NifShader(),
            bone_inv_binds=[np.eye(4, dtype=np.float64)],
        )
        align_shape_to_skeleton(sh_local, skel)
        self.assertAlmostEqual(float(sh_local.vertices[:, 2].mean()), 120.25, places=4)

    def test_smooth_armpit_weight_cliffs_feathers_jump_and_leaves_clean_mesh_untouched(self) -> None:
        skel = _dummy_skeleton()
        # 5-vertex strip right under left armpit (near [-13, -5, 106]) with a sharp 0.90 Spine2 -> 0.90 UpperArm cliff
        verts = np.array([
            [-11.0, -3.0, 97.0],
            [-11.5, -3.0, 97.0],
            [-12.0, -3.5, 96.5],
            [-12.5, -4.0, 96.0],
            [-13.0, -4.5, 95.5],
            [-11.5, -2.0, 98.0],
        ], dtype=np.float64)
        tris = np.array([[0, 1, 5], [1, 2, 5], [2, 3, 5], [3, 4, 5]], dtype=np.int32)
        bi = np.tile(np.array([[0, 1, -1, -1]], dtype=np.int32), (6, 1))
        bw_cliff = np.array([
            [0.95, 0.05, 0.0, 0.0],
            [0.90, 0.10, 0.0, 0.0],
            [0.10, 0.90, 0.0, 0.0],
            [0.05, 0.95, 0.0, 0.0],
            [0.05, 0.95, 0.0, 0.0],
            [0.85, 0.15, 0.0, 0.0],
        ], dtype=np.float32)
        sh = NifShape(
            name="JacketTest",
            source_nif="jacket.nif",
            vertices=verts,
            normals=np.tile([[0.0, 1.0, 0.0]], (6, 1)),
            uvs=np.zeros((6, 2)),
            triangles=tris,
            colors=None,
            bone_names=["NPC Spine2 [Spn2]", "NPC L UpperarmTwist1 [LUt1]"],
            bone_indices=bi.copy(),
            bone_weights=bw_cliff.copy(),
            shader=NifShader(),
        )
        n_mod = smooth_armpit_weight_cliffs(sh, skel)
        self.assertGreater(n_mod, 0)
        # Edge (1, 2) originally jumped by 0.80; after feathering it must be far smoother
        arm_w = np.where(sh.bone_indices == 1, sh.bone_weights, 0.0).sum(axis=1)
        self.assertLess(abs(float(arm_w[1] - arm_w[2])), 0.45)
        # Weights still normalized to 1.0
        np.testing.assert_allclose(sh.bone_weights.sum(axis=1), 1.0, atol=1e-4)

        # Clean smooth mesh (every edge has |delta_w| <= 0.25 < 0.35) MUST remain untouched
        bw_smooth = np.array([
            [0.80, 0.20, 0.0, 0.0],
            [0.70, 0.30, 0.0, 0.0],
            [0.60, 0.40, 0.0, 0.0],
            [0.50, 0.50, 0.0, 0.0],
            [0.40, 0.60, 0.0, 0.0],
            [0.60, 0.40, 0.0, 0.0],
        ], dtype=np.float32)
        sh_clean = NifShape(
            name="CleanMesh",
            source_nif="clean.nif",
            vertices=verts,
            normals=np.tile([[0.0, 1.0, 0.0]], (6, 1)),
            uvs=np.zeros((6, 2)),
            triangles=tris,
            colors=None,
            bone_names=["NPC Spine2 [Spn2]", "NPC L UpperarmTwist1 [LUt1]"],
            bone_indices=bi.copy(),
            bone_weights=bw_smooth.copy(),
            shader=NifShader(),
        )
        self.assertEqual(smooth_armpit_weight_cliffs(sh_clean, skel), 0)
        np.testing.assert_array_equal(sh_clean.bone_weights, bw_smooth)

    def test_dqs_skin_rigid_translation_and_rotation(self) -> None:
        v = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
        n = np.array([[0.0, 1.0, 0.0]], dtype=np.float64)
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        M[:3, 3] = [10.0, -5.0, 2.0]
        vp, np_ = _dqs_skin(v, n, np.array([[0, -1, -1, -1]]), np.array([[1.0, 0.0, 0.0, 0.0]]), np.array([M]))
        np.testing.assert_allclose(vp[0], [8.0, -4.0, 5.0], atol=1e-6)
        np.testing.assert_allclose(np_[0], [-1.0, 0.0, 0.0], atol=1e-6)


class TestBaseModIasRigAndPreview(unittest.TestCase):
    def test_diffeomorphism_rigid_regions_and_skirt_physics_weights(self) -> None:
        # Head (z>1.59) and boot sole (z<=0.18) must translate rigidly without local distortion
        head_pts = np.array([[0.0, 0.0, 1.65], [0.05, 0.03, 1.72]], dtype=np.float64)
        head_out = eval_feminine_ias_diffeomorphism(head_pts, z_ground_shift=0.05, posture_strength=1.0)
        np.testing.assert_allclose(head_out[:, 0], head_pts[:, 0], atol=1e-4)
        np.testing.assert_allclose(head_out[:, 2], head_pts[:, 2] + 0.05, atol=1e-6)

        sole_pts = np.array([[-0.18, 0.0, 0.05], [-0.18, 0.10, 0.12]], dtype=np.float64)
        sole_out = eval_feminine_ias_diffeomorphism(sole_pts, z_ground_shift=0.02, posture_strength=1.0)
        # Rigid distance preserved inside sole zone
        self.assertAlmostEqual(
            float(np.linalg.norm(sole_out[1] - sole_out[0])),
            float(np.linalg.norm(sole_pts[1] - sole_pts[0])),
            places=5,
        )

        nrms = eval_feminine_ias_normals(head_pts, np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]), 0.05, 1.0)
        np.testing.assert_allclose(np.linalg.norm(nrms, axis=1), 1.0, atol=1e-5)

        # Build synthetic 63-bone source block and verify skirt chains receive real non-zero weights!
        names = [
            "root", "boss", "hips", "spine1", "spine2", "chest", "neck", "head",
            "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_hand", "r_hand",
            "l_thigh", "r_thigh", "l_knee", "r_knee", "l_foot", "r_foot",
        ] + [f"extra_{i}" for i in range(43)]
        pos_map = {
            "root": (0, 0, 0), "boss": (0, -0.02, 0.97), "hips": (0, 0, 0.98),
            "spine1": (0, 0, 1.08), "spine2": (0, 0, 1.20), "chest": (0, 0, 1.32),
            "neck": (0, 0, 1.50), "head": (0, 0, 1.62),
            "l_shoulder": (-0.21, 0, 1.44), "r_shoulder": (0.21, 0, 1.44),
            "l_elbow": (-0.48, 0, 1.32), "r_elbow": (0.48, 0, 1.32),
            "l_hand": (-0.74, 0, 1.20), "r_hand": (0.74, 0, 1.20),
            "l_thigh": (-0.11, 0, 0.92), "r_thigh": (0.11, 0, 0.92),
            "l_knee": (-0.15, 0, 0.50), "r_knee": (0.15, 0, 0.50),
            "l_foot": (-0.19, 0, 0.10), "r_foot": (0.19, 0, 0.10),
        }
        buf = bytearray(63 * 120)
        for idx, nm in enumerate(names):
            px, py, pz = pos_map.get(nm, (0.0, 0.0, 0.0))
            struct.pack_into("<12f", buf, idx * 120 + 72, 1, 0, 0, px, 0, 1, 0, py, 0, 0, 1, pz)

        cfg = ProjectConfig()
        rig = build_base_mod_ias_custom_rig(cfg, bytes(buf), names, min_sole_z=0.0, has_boots=True)
        hips_h = murmur32_hd2("hips")
        chest_h = murmur32_hd2("chest")
        extra_by_name = {eb.name: eb for eb in rig.extra_bones}

        pts_test = np.array([
            # `phys_breast_l` now sits at the chest wall (the pivot), so sample the bust itself
            extra_by_name["phys_breast_l_2"].world_pos + np.array([0.0, 0.02, 0.0]),
            extra_by_name["phys_butt_r"].world_pos + np.array([0.0, -0.02, 0.0]),
            extra_by_name["phys_skirt_l"].world_pos + np.array([-0.03, 0.0, -0.02]),
            extra_by_name["phys_skirt_r"].world_pos + np.array([+0.03, 0.0, -0.02]),
        ], dtype=np.float64)
        mh = np.array([
            [chest_h, -1, -1, -1],
            [hips_h, -1, -1, -1],
            [hips_h, -1, -1, -1],
            [hips_h, -1, -1, -1],
        ], dtype=np.int64)
        mw = np.array([[1.0, 0.0, 0.0, 0.0]] * 4, dtype=np.float64)
        out_h, out_w = _apply_spatial_physics_weights(pts_test, mh, mw, is_helmet=False, rig=rig)
        # Every vertex's quantized k/2048 weights must sum strictly to 1.0
        np.testing.assert_allclose(out_w.sum(axis=1), 1.0, atol=1e-6)
        # Verify breast, butt, AND skirt L/R all received non-zero physics weights!
        self.assertIn(extra_by_name["phys_breast_l"].name_hash, out_h[0])
        self.assertIn(extra_by_name["phys_butt_r"].name_hash, out_h[1])
        self.assertIn(extra_by_name["phys_skirt_l"].name_hash, out_h[2])
        self.assertIn(extra_by_name["phys_skirt_r"].name_hash, out_h[3])

    def test_preview_zbuffer_exact_occlusion(self) -> None:
        # Two overlapping triangles: RED in front (y=-1 in source coords), BLUE behind (y=+1),
        # deliberately ordered RED first so naive painter's without Z-buffer would fail if unsorted.
        verts = np.array([
            [-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [0.0, -1.0, 1.0],  # front (closer to -Y camera)
            [-1.0, +1.0, -1.0], [1.0, +1.0, -1.0], [0.0, +1.0, 1.0],  # back
        ], dtype=np.float64)
        tris = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
        cols = np.array([[255.0, 0.0, 0.0], [0.0, 0.0, 255.0]], dtype=np.float32)
        img = _render_panel(verts, tris, cols, "front", 120, 120, coord_mode="source")
        self.assertIsInstance(img, Image.Image)
        arr = np.array(img)
        center_px = arr[65, 60]
        # Front red triangle must cleanly occlude back blue triangle
        self.assertGreater(int(center_px[0]), 150)
        self.assertLess(int(center_px[2]), 20)


class TestConfigAndCli(unittest.TestCase):
    def test_config_json_roundtrip(self) -> None:
        cfg = ProjectConfig()
        cfg.name = "unit_test_mod"
        cfg.body.preset = "hd2_mod"
        cfg.body.base_hd2_mod = "sample_avatar_mod"
        cfg.rig.ias_posture_strength = 1.25
        with tempfile.TemporaryDirectory() as tmp:
            p = cfg.save(Path(tmp) / "cfg.json")
            loaded = ProjectConfig.load(p)
        self.assertEqual(loaded.name, "unit_test_mod")
        self.assertEqual(loaded.body.preset, "hd2_mod")
        self.assertEqual(loaded.body.base_hd2_mod, "sample_avatar_mod")
        self.assertAlmostEqual(loaded.rig.ias_posture_strength, 1.25)

    def test_cli_inspect_preserves_config_body_preset_and_accepts_hd2_mod(self) -> None:
        parser = _build_parser()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ProjectConfig()
            cfg.body.preset = "vrc_ias_pack"
            cfg_p = cfg.save(Path(tmp) / "vrc.json")
            args = parser.parse_args(["inspect", "-c", str(cfg_p)])
            loaded = _load_or_make_config(args)
            self.assertEqual(loaded.body.preset, "vrc_ias_pack")

        args_init = parser.parse_args([
            "init-config", "-o", "dummy.json", "--body", "hd2_mod", "--base-hd2-mod", "sample_avatar_mod",
        ])
        cfg_init = _load_or_make_config(args_init)
        self.assertEqual(cfg_init.body.preset, "hd2_mod")
        self.assertEqual(cfg_init.body.base_hd2_mod, "sample_avatar_mod")
        self.assertEqual(cfg_init.body.weight, "100")
        self.assertEqual(cfg_init.outfit.weight, "100")

    def test_default_weight_is_100_and_material_pack_suffixes(self) -> None:
        from skyrim_to_hd2.bodyslide import resolve_preset
        from skyrim_to_hd2.mo2 import Mo2Vfs
        from skyrim_to_hd2.pipeline import run_pipeline

        cfg = ProjectConfig()
        self.assertEqual(cfg.body.preset, "hd2_mod")
        self.assertEqual(cfg.body.base_hd2_mod, "")
        self.assertEqual(cfg.body.bodyslide_preset, "Default Curvy 3BA")
        self.assertEqual(cfg.body.weight, "100")
        self.assertEqual(cfg.outfit.weight, "100")
        self.assertEqual(cfg.preview.width, 720)
        self.assertEqual(cfg.preview.height, 720)
        self.assertEqual(_nif_weight_suffix("100"), "1")
        self.assertAlmostEqual(_parse_weight_fraction("100"), 1.0)
        # Removed standalone Erin/3BA body route must fail loudly
        with self.assertRaises(ValueError):
            run_pipeline(ProjectConfig.from_dict({"body": {"preset": "erin"}}))
        # Empty base_hd2_mod on Route 2 must fail loudly instead of silently using a third-party mod name
        with self.assertRaises(ValueError):
            run_pipeline(ProjectConfig())
        # Repo built-in preset must resolve even with an empty MO2 root
        from skyrim_to_hd2 import bodyslide as bs_mod

        cfg_nomo2 = ProjectConfig()
        cfg_nomo2.paths.mo2_root = ""
        with tempfile.TemporaryDirectory() as tmp_cfg:
            sample_xml = Path(tmp_cfg) / "Default Curvy 3BA.xml"
            sample_xml.write_text(
                '<SliderPresets><Preset name="Default Curvy 3BA" set="CBBE 3BBB">'
                '<SetSlider name="BreastsFantasy" size="big" value="100"/>'
                '</Preset></SliderPresets>',
                encoding="utf-8",
            )
            with mock.patch.object(bs_mod, "_repo_configs_dir", return_value=Path(tmp_cfg)):
                pr_mill = resolve_preset("Default Curvy 3BA", Mo2Vfs(cfg_nomo2))
        self.assertIsNotNone(pr_mill)
        assert pr_mill is not None
        self.assertIn("BreastsFantasy", pr_mill.big)

        if (bs_mod._repo_configs_dir() / "Default Curvy 3BA.xml").is_file():
            pr_real = resolve_preset("Default Curvy 3BA", Mo2Vfs(cfg_nomo2))
            self.assertIsNotNone(pr_real)
            assert pr_real is not None
            self.assertIn("BreastsFantasy", pr_real.big)

        # Loading a non-hd2_mod preset without base_hd2_mod must keep base_hd2_mod empty
        vrc_cfg = ProjectConfig.from_dict({"body": {"preset": "vrc_fbx"}})
        self.assertEqual(vrc_cfg.body.preset, "vrc_fbx")
        self.assertEqual(vrc_cfg.body.base_hd2_mod, "")

        self.assertTrue(_is_material_pack_dir_name("MyMod-材质包", "MyMod"))
        self.assertTrue(_is_material_pack_dir_name("MyMod-material", "MyMod"))
        self.assertTrue(_is_material_pack_dir_name("MyMod-materials", "MyMod"))
        self.assertTrue(_is_material_pack_dir_name("MyMod_material", "MyMod"))
        self.assertTrue(_is_material_pack_dir_name("MyMod-material-white", "MyMod"))
        self.assertFalse(_is_material_pack_dir_name("OtherMod-material", "MyMod"))

    def test_cli_full_step_flags_and_preserves_config_when_omitted(self) -> None:
        parser = _build_parser()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ProjectConfig()
            cfg.body.include_hands = False
            cfg.head.head_scale = 1.19
            cfg.materials.max_texture_size = 1024
            cfg.rig.ias_breast_butt_physics = False
            cfg_p = cfg.save(Path(tmp) / "custom.json")

            # Omitting optional flags must NOT clobber config.json values
            args_min = parser.parse_args(["build", "-c", str(cfg_p)])
            loaded_min = _load_or_make_config(args_min)
            self.assertFalse(loaded_min.body.include_hands)
            self.assertAlmostEqual(loaded_min.head.head_scale, 1.19)
            self.assertEqual(loaded_min.materials.max_texture_size, 1024)
            self.assertFalse(loaded_min.rig.ias_breast_butt_physics)

        # Explicit step overrides across Routes 1/2
        args_full = parser.parse_args([
            "build",
            "--body", "vrc_fbx",
            "--vrc-fbx", "avatar.zip",
            "--no-hands",
            "--no-feet",
            "--cull-hidden-body",
            "--weight", "50",
            "--exclude-nifs", "Overlay_1", "Cloak_1",
            "--toggleable-parts", "jacket", "belt",
            "--texture-override", "Top_1=esp:AltTopAA",
            "--ias-scale", "1.05",
            "--no-twist-bones",
            "--no-breast-physics",
            "--max-texture-size", "4096",
            "--flip-normal-green",
            "--no-lift-sole",
            "--preview-size", "640",
        ])
        cfg_full = _load_or_make_config(args_full)
        self.assertEqual(cfg_full.body.preset, "vrc_fbx")
        self.assertEqual(cfg_full.body.vrc_fbx, "avatar.zip")
        self.assertEqual(cfg_full.body.base_hd2_mod, "")
        self.assertFalse(cfg_full.body.include_hands)
        self.assertFalse(cfg_full.body.include_feet)
        self.assertTrue(cfg_full.body.cull_hidden_triangles)
        self.assertEqual(cfg_full.body.weight, "50")
        self.assertEqual(cfg_full.outfit.exclude_nifs, ["Overlay_1", "Cloak_1"])
        self.assertEqual(cfg_full.outfit.toggleable_parts, ["jacket", "belt"])
        self.assertEqual(cfg_full.outfit.texture_overrides, {"Top_1": "esp:AltTopAA"})
        self.assertAlmostEqual(cfg_full.rig.ias_scale, 1.05)
        self.assertFalse(cfg_full.rig.ias_preserve_twist_bones)
        self.assertFalse(cfg_full.rig.ias_breast_physics)
        self.assertEqual(cfg_full.materials.max_texture_size, 4096)
        self.assertTrue(cfg_full.materials.flip_normal_green)
        self.assertFalse(cfg_full.hd2.lift_sole_to_ground)
        self.assertEqual(cfg_full.preview.width, 640)
        self.assertEqual(cfg_full.preview.height, 640)

        # New query & wizard commands parse cleanly
        for cmd_argv in (
            ["validate", "-c", "a.json", "--json"],
            ["list-presets", "--json"],
            ["list-material-presets", "--json"],
            ["list-material-profiles", "--json"],
            ["list-ias-armors", "--json"],
            ["list-hd2-mods", "--json"],
            ["list-outfits", "--filter", "dark", "--json"],
            ["list-vrc-meshes", "dummy.zip"],
            ["select", "--full", "-o", "out.json"],
            ["wizard", "-o", "out.json"],
            ["interactive", "-o", "out.json"],
            ["build", "--accept-disclaimer", "--import-target", "ias2", "--no-import-replace", "--no-restart-manager"],
            ["refresh-prereq", "--accept-disclaimer"],
            ["repair-anim-patch", "--patch", "a.patch_0", "--output", "out", "--accept-disclaimer"],
        ):
            self.assertIsNotNone(parser.parse_args(cmd_argv))

        # Removed erin/jslot subcommand and legacy head flags must no longer parse
        for retired_argv in (
            ["list-jslots"],
            ["build", "--head-jslot", "a.jslot"],
            ["build", "--hair-override-jslot", "a.jslot"],
            ["build", "--eye-texture", "eye.dds"],
            ["build", "--head-nif", "head.nif"],
            ["build", "--head-facetint", "face.dds"],
            ["build", "--head-scale", "1.15"],
            ["build", "--skip-mouth"],
            ["build", "--keep-mouth"],
            ["build", "--keep-eye-overlay"],
            ["build", "--no-neck-align"],
            ["build", "--extra-head-nif", "ears.nif"],
        ):
            with self.assertRaises(SystemExit):
                parser.parse_args(retired_argv)

    def test_cli_disclaimer_confirmation_gate(self) -> None:
        from skyrim_to_hd2.cli import _confirm_disclaimer
        from skyrim_to_hd2.disclaimer import is_disclaimer_accepted, reset_disclaimer_acceptance
        import io
        import os
        from contextlib import redirect_stdout, redirect_stderr

        parser = _build_parser()
        args_no = parser.parse_args(["build"])
        args_ok = parser.parse_args(["build", "--accept-disclaimer"])

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"SKYRIM_TO_HD2_STATE_DIR": tmp}):
                # Non-interactive first run without --accept-disclaimer must refuse
                with mock.patch("sys.stdin.isatty", return_value=False), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    self.assertFalse(_confirm_disclaimer(args_no, "build"))
                self.assertFalse(is_disclaimer_accepted())

                # Explicit --accept-disclaimer succeeds and persists acceptance
                with mock.patch("sys.stdin.isatty", return_value=False), redirect_stdout(io.StringIO()):
                    self.assertTrue(_confirm_disclaimer(args_ok, "build"))
                self.assertTrue(is_disclaimer_accepted())

                # Subsequent non-interactive run WITHOUT flag passes silently without re-prompting
                buf_skip = io.StringIO()
                with mock.patch("sys.stdin.isatty", return_value=False), redirect_stdout(buf_skip):
                    self.assertTrue(_confirm_disclaimer(args_no, "build"))
                self.assertEqual(buf_skip.getvalue(), "")

                # Interactive mode requires exact YES or 同意 (rejects empty / single 'y')
                for bad_ans in ("", "n", "y", "maybe"):
                    reset_disclaimer_acceptance()
                    with (
                        mock.patch("sys.stdin.isatty", return_value=True),
                        mock.patch("builtins.input", return_value=bad_ans),
                        redirect_stdout(io.StringIO()),
                        redirect_stderr(io.StringIO()),
                    ):
                        self.assertFalse(_confirm_disclaimer(args_no, "build"))
                    self.assertFalse(is_disclaimer_accepted())

                for good_ans in ("YES", "yes", "  Yes  ", "同意"):
                    reset_disclaimer_acceptance()
                    with (
                        mock.patch("sys.stdin.isatty", return_value=True),
                        mock.patch("builtins.input", return_value=good_ans),
                        redirect_stdout(io.StringIO()),
                    ):
                        self.assertTrue(_confirm_disclaimer(args_no, "build"))
                    self.assertTrue(is_disclaimer_accepted())

    def test_esp_txst_and_subfolder_same_nif_variants(self) -> None:
        from skyrim_to_hd2.mo2 import Mo2Vfs

        def _sub(tag: str, payload: bytes) -> bytes:
            return tag.encode("ascii") + struct.pack("<H", len(payload)) + payload

        def _rec(sig: str, fid: int, subs: list[bytes]) -> bytes:
            body = b"".join(subs)
            return sig.encode("ascii") + struct.pack("<IIIII", len(body), 0, fid, 0, 0) + body

        with tempfile.TemporaryDirectory() as tmp:
            mod = Path(tmp) / "TestOutfitMod"
            tex_root = mod / "textures" / "TestOutfit"
            (tex_root / "2").mkdir(parents=True)
            def_diff = tex_root / "top.dds"
            alt_diff = tex_root / "2" / "top.dds"
            alt_nrm = tex_root / "2" / "top_n.dds"
            other_garment = tex_root / "shoes01.dds"
            for p in (def_diff, alt_diff, alt_nrm, other_garment):
                p.write_bytes(b"DDS ")

            # Mixed folder must NOT treat unrelated shoes01.dds as variant of top.dds,
            # while subfolder 2/top.dds MUST be discovered.
            sib_vars = find_sibling_texture_variants(def_diff)
            self.assertIn("2/top", sib_vars)
            self.assertNotIn("shoes01", sib_vars)

            # Build synthetic ESP with TXST + ARMA sharing the same Top_1.nif
            txst_rec = _rec(
                "TXST",
                0x00001001,
                [
                    _sub("EDID", b"TestTopAltTXST\x00"),
                    _sub("TX00", b"TestOutfit\\2\\top.dds\x00"),
                    _sub("TX01", b"TestOutfit\\2\\top_n.dds\x00"),
                ],
            )
            sname = b"TopShape"
            mo3s = struct.pack("<II", 1, len(sname)) + sname + struct.pack("<II", 0x00001001, 0)
            arma_rec = _rec(
                "ARMA",
                0x00002001,
                [
                    _sub("EDID", b"TestTopAltAA\x00"),
                    _sub("MOD3", b"Armor\\TestOutfit\\Top_1.nif\x00"),
                    _sub("MO3S", mo3s),
                ],
            )
            esp_path = mod / "TestOutfit.esp"
            esp_path.write_bytes(txst_rec + arma_rec)

            esp_vars = parse_esp_outfit_variants(esp_path)
            self.assertEqual(len(esp_vars), 1)
            self.assertEqual(esp_vars[0].arma_edid, "TestTopAltAA")
            self.assertEqual(esp_vars[0].shape_textures["TopShape"][0], "textures\\TestOutfit\\2\\top.dds")

            cfg = ProjectConfig()
            cfg.paths.mo2_root = tmp
            cfg.outfit.mod_dir = str(mod)
            cfg.outfit.texture_overrides = {"Top_1": "esp:TestTopAltAA"}
            vfs = Mo2Vfs(cfg)
            sh = NifShape(
                name="TopShape",
                source_nif="Armor\\TestOutfit\\Top_1.nif",
                vertices=np.zeros((3, 3)),
                normals=np.zeros((3, 3)),
                uvs=np.zeros((3, 2)),
                triangles=np.array([[0, 1, 2]], dtype=np.int32),
                colors=None,
                bone_names=[],
                bone_indices=np.zeros((3, 4), dtype=np.int32),
                bone_weights=np.zeros((3, 4), dtype=np.float32),
                shader=NifShader(textures=[str(def_diff), ""]),
            )
            note = apply_outfit_texture_selection(sh, "Top_1", cfg, vfs)
            self.assertIsNotNone(note)
            self.assertTrue(sh.shader.textures[0].replace("\\", "/").lower().endswith("2/top.dds"))
            self.assertTrue(sh.shader.textures[1].replace("\\", "/").lower().endswith("2/top_n.dds"))

    def test_stabilize_unit_lod_and_culling_bounds_reanchors_floor_bvs(self) -> None:
        # Build a minimal Stingray Unit TOC with a 144B LODGroup (step0_max=1.0, tiny floor BV at node 2)
        # + 4 TransformInfo nodes (0: root, 1: hips, 2: floor_cull, 3: head) + 1 MeshInfo record
        lod_off = 160
        lg = bytearray(144)
        struct.pack_into("<II", lg, 0, 1, 8)
        struct.pack_into("<IIIIII", lg, 8, 257, 207339792, 0, 1, 1, 28)
        struct.pack_into("<I", lg, 32, 44)  # bv_rel_off = 44 -> lg + 52
        struct.pack_into("<ffII", lg, 36, 1.0, 0.0, 1, 0)  # step0_max = 1.0
        struct.pack_into("<7fIfII", lg, 52, -0.17, -0.13, -0.19, 0.17, 0.13, 0.19, 0.24, 2, 1.0, 0, 0xFFFFFFFF)

        t_off = lod_off + len(lg)
        ncnt = 4
        t_buf = bytearray(16 + ncnt * 136)
        struct.pack_into("<4I", t_buf, 0, ncnt, 0, 0, 0)
        hashes = [1, murmur32_hd2("hips"), 0x800B8EA2, murmur32_hd2("head")]
        for i, h in enumerate(hashes):
            struct.pack_into("<9f3f3ff", t_buf, 16 + i * 64, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0)
            struct.pack_into("<16f", t_buf, 16 + ncnt * 64 + i * 64, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
            struct.pack_into("<HH", t_buf, 16 + ncnt * 128 + i * 4, 0 if i == 0 else 1, 0)
            struct.pack_into("<I", t_buf, 16 + ncnt * 132 + i * 4, h)

        m_off = t_off + len(t_buf)
        m_buf = bytearray(8 + 64)
        struct.pack_into("<II", m_buf, 0, 1, 8)
        struct.pack_into("<7f", m_buf, 8 + 8, -0.1, -0.1, -0.1, 0.1, 0.1, 0.1, 0.2)

        toc = bytearray(lod_off) + lg + t_buf + m_buf
        struct.pack_into("<I", toc, 0x2C, 10800438)
        struct.pack_into("<I", toc, 0x30, lod_off)
        struct.pack_into("<I", toc, 0x34, t_off)
        struct.pack_into("<I", toc, 0x64, m_off)

        fixed_body = stabilize_unit_lod_and_culling_bounds(bytes(toc), prefer_head=False)
        self.assertEqual(len(fixed_body), len(toc))
        self.assertGreaterEqual(struct.unpack_from("<f", fixed_body, lod_off + 36)[0], 10000.0)
        bv_body = struct.unpack_from("<7fIf", fixed_body, lod_off + 52)
        self.assertEqual(bv_body[7], 1)  # re-anchored onto `hips` (node 1)
        self.assertLessEqual(bv_body[2], -1.60)
        self.assertGreaterEqual(bv_body[5], 1.60)
        cb_body = struct.unpack_from("<7f", fixed_body, m_off + 16)
        self.assertGreaterEqual(cb_body[5], 2.50)

        fixed_head = stabilize_unit_lod_and_culling_bounds(bytes(toc), prefer_head=True)
        bv_head = struct.unpack_from("<7fIf", fixed_head, lod_off + 52)
        self.assertEqual(bv_head[7], 3)  # re-anchored onto `head` (node 3)

    def test_synchronize_girdle_and_strip_sockets_eliminates_seesaw_and_matches_layers(self) -> None:
        chest_h = murmur32_hd2("chest")
        spine1_h = murmur32_hd2("spine1")
        l_sh_h = murmur32_hd2("l_shoulder")
        sup_mg_h = murmur32_hd2("support_mg")
        intel_h = murmur32_hd2("attach_intelpad")

        # Point 0: skin at (-0.115, -0.02, 1.46) originally weighted to `chest + support_mg`
        # Point 1: puffy jacket directly above (-0.118, -0.04, 1.46) originally mis-weighted 95% to `l_shoulder`!
        # Point 2: arm-body seam (-0.220, -0.03, 1.40) weighted 100% to `l_shoulder`
        # Point 3: waist point (0.10, -0.14, 1.12) weighted to `attach_intelpad`
        pts = np.array([
            [-0.115, -0.02, 1.46],
            [-0.118, -0.04, 1.46],
            [-0.220, -0.03, 1.40],
            [+0.100, -0.14, 1.12],
        ], dtype=np.float64)
        mh = np.array([
            [chest_h, sup_mg_h, -1, -1],
            [l_sh_h, chest_h, -1, -1],
            [l_sh_h, -1, -1, -1],
            [intel_h, -1, -1, -1],
        ], dtype=np.int64)
        mw = np.array([
            [0.55, 0.45, 0.0, 0.0],
            [0.95, 0.05, 0.0, 0.0],
            [1.00, 0.00, 0.0, 0.0],
            [1.00, 0.00, 0.0, 0.0],
        ], dtype=np.float64)

        oh, ow = _synchronize_girdle_and_strip_sockets(pts, mh, mw)
        # Zero equipment socket hashes remain anywhere
        self.assertFalse(np.any((oh == sup_mg_h) & (ow > 0)))
        self.assertFalse(np.any((oh == intel_h) & (ow > 0)))
        self.assertTrue(np.any((oh[3] == spine1_h) & (ow[3] > 0.99)))

        # Medial points 0 & 1 (`|X| < 0.125 m`) have ZERO `l_shoulder` seesaw weight and closely matched chest weights
        sh_w0 = float(np.sum(ow[0][oh[0] == l_sh_h]))
        sh_w1 = float(np.sum(ow[1][oh[1] == l_sh_h]))
        self.assertAlmostEqual(sh_w0, 0.0, places=5)
        self.assertAlmostEqual(sh_w1, 0.0, places=5)
        ch_w0 = float(np.sum(ow[0][oh[0] == chest_h]))
        ch_w1 = float(np.sum(ow[1][oh[1] == chest_h]))
        self.assertLess(abs(ch_w0 - ch_w1), 0.05)

        # Seam point 2 (`|X| = 0.220 m`) stays 100% `l_shoulder`
        sh_w2 = float(np.sum(ow[2][oh[2] == l_sh_h]))
        self.assertAlmostEqual(sh_w2, 1.0, places=5)

        # Skin-to-garment lock locks puffy jacket at (-0.175, -0.04, 1.40) onto underlying skin weights
        from scipy.spatial import cKDTree
        s_pts = np.array([[-0.175, -0.02, 1.40]], dtype=np.float64)
        s_h = np.array([[chest_h, l_sh_h]], dtype=np.int64)
        s_w = np.array([[0.35, 0.65]], dtype=np.float64)
        g_pts = np.array([[-0.175, -0.045, 1.40]], dtype=np.float64)
        g_h = np.array([[l_sh_h, -1]], dtype=np.int64)
        g_w = np.array([[1.00, 0.0]], dtype=np.float64)
        lh, lw = _lock_garment_armpit_weights_to_skin(g_pts, None, g_h, g_w, cKDTree(s_pts), s_h, s_w)
        locked_ch = float(np.sum(lw[0][lh[0] == chest_h]))
        self.assertAlmostEqual(locked_ch, 0.35, places=3)

        # Head-weighted rigid mask vertices at Z=1.52 must NEVER be overwritten by neck/chest skin weights!
        head_h = murmur32_hd2("head")
        m_pts = np.array([[0.0, 0.06, 1.52]], dtype=np.float64)
        m_h = np.array([[head_h, -1]], dtype=np.int64)
        m_w = np.array([[1.0, 0.0]], dtype=np.float64)
        s_neck_pts = np.array([[0.0, 0.02, 1.50]], dtype=np.float64)
        mlh, mlw = _lock_garment_armpit_weights_to_skin(m_pts, None, m_h, m_w, cKDTree(s_neck_pts), s_h, s_w)
        self.assertAlmostEqual(float(np.sum(mlw[0][mlh[0] == head_h])), 1.0, places=4)

    def test_deduplicate_coplanar_overlays_and_glass_sheaths(self) -> None:
        from skyrim_to_hd2.body_cull import deduplicate_coplanar_overlays_and_glass_sheaths
        from skyrim_to_hd2.nif_reader import NifShader, NifShape

        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        v_suit = np.array([[0, 0, 90], [5, 0, 90], [5, 0, 95], [0, 0, 95]], dtype=np.float64)
        v_tube = np.array([[2, 5, 92], [3, 5, 92], [3, 5, 94], [2, 5, 94]], dtype=np.float64)
        # Distinct vertex count & 0.18u (~2.6 mm) concentric outer glass sheath so Step B exercises independently
        v_sheath = np.vstack([v_tube + np.array([0.0, 0.18, 0.0]), [[2.5, 5.18, 93.0]]])
        v_panel = v_tube + np.array([0.0, 3.0, 0.0])    # ~43 mm standalone translucent panel

        def _mk(name: str, verts: np.ndarray, shader: NifShader) -> NifShape:
            return NifShape(
                name=name,
                source_nif="test.nif",
                vertices=verts.copy(),
                normals=np.tile(np.array([[0.0, 1.0, 0.0]]), (len(verts), 1)),
                uvs=np.zeros((len(verts), 2), dtype=np.float32),
                colors=None,
                triangles=tris.copy(),
                bone_names=[],
                bone_indices=None,
                bone_weights=None,
                shader=shader,
            )

        s_m = _mk("Suit.m", v_suit, NifShader(shader_type=1, textures=["suit_d.dds"]))
        s_mg = _mk("Suit.mg", v_suit, NifShader(
            shader_type=2, textures=["suit_glow.dds", "", "suit_em.dds"],
            emissive_color=(0.5, 1.0, 1.0), emissive_mult=4.0, alpha_flags=4333,
        ))
        s_l = _mk("Tube.l", v_tube, NifShader(
            shader_type=1, textures=["light_b.dds"],
            emissive_color=(0.5, 1.0, 1.0), emissive_mult=1.0,
        ))
        s_lg = _mk("Tube.lg", v_tube, NifShader(
            shader_type=2, textures=["glow_b.dds", "", "noise.dds"],
            emissive_color=(0.5, 1.0, 1.0), emissive_mult=1.0, alpha_flags=4333,
        ))
        s_sheath = _mk("Tube.t", v_sheath, NifShader(
            shader_type=1, textures=["trans_b.dds"], alpha=0.85, alpha_flags=4333,
        ))
        s_panel = _mk("Panel.t", v_panel, NifShader(
            shader_type=1, textures=["trans_b.dds"], alpha=0.85, alpha_flags=4333,
        ))

        kept, logs = deduplicate_coplanar_overlays_and_glass_sheaths([s_m, s_mg, s_l, s_lg, s_sheath, s_panel])
        kept_names = [s.name for s in kept]
        self.assertEqual(kept_names, ["Suit.m", "Tube.l", "Panel.t"])
        self.assertEqual(len(s_m.shader.emissive_overlays), 1)
        self.assertEqual(s_m.shader.emissive_overlays[0]["glow_path"], "suit_em.dds")
        # Uniform glowing tube core should NOT attach noise overlay
        self.assertEqual(len(s_l.shader.emissive_overlays), 0)
        self.assertGreaterEqual(len(logs), 2)

        # Cross-atlas coplanar overlay (mismatched UVs) must be dropped without polluting base's overlays
        s_base_a = _mk("BaseA.m", v_suit, NifShader(shader_type=1, textures=["atlas_a.dds"]))
        s_base_a.uvs = np.array([[0.1, 0.1], [0.2, 0.1], [0.2, 0.2], [0.1, 0.2]], dtype=np.float32)
        s_ov_b = _mk("OverlayB.tg", v_suit, NifShader(
            shader_type=2, textures=["atlas_b_glow.dds", "", "atlas_b_em.dds"],
            emissive_color=(0.0, 1.0, 1.0), emissive_mult=4.0, alpha_flags=4333,
        ))
        s_ov_b.uvs = np.array([[0.7, 0.7], [0.8, 0.7], [0.8, 0.8], [0.7, 0.8]], dtype=np.float32)
        kept2, _ = deduplicate_coplanar_overlays_and_glass_sheaths([s_base_a, s_ov_b])
        self.assertEqual([s.name for s in kept2], ["BaseA.m"])
        self.assertEqual(len(s_base_a.shader.emissive_overlays), 0)

    def test_uv_sampled_alpha_blend_and_balanced_emissive(self) -> None:
        from PIL import Image
        from skyrim_to_hd2.config import MaterialConfig, ProjectConfig
        from skyrim_to_hd2.materials import MaterialCompiler
        from skyrim_to_hd2.nif_reader import NifShader, NifShape

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Atlas where left half (u < 0.5) is translucent latex (a=180), right half is empty UV gutter (a=0)
            tex_rgba = np.zeros((64, 64, 4), dtype=np.uint8)
            tex_rgba[:, :32, :3] = [30, 38, 40]
            tex_rgba[:, :32, 3] = 180
            tex_path = td_p / "trans_atlas.png"
            Image.fromarray(tex_rgba, mode="RGBA").save(tex_path)

            # Uniform glowing tube texture (cyan)
            tube_rgba = np.full((32, 32, 4), [0, 214, 255, 255], dtype=np.uint8)
            tube_path = td_p / "light_b.png"
            Image.fromarray(tube_rgba, mode="RGBA").save(tube_path)

            class _FakeVfs:
                def resolve(self, rel: str):
                    p = td_p / Path(rel).name
                    return p if p.exists() else None

            class _FakeDec:
                def decode(self, path: Path, linear: bool = False):
                    return np.array(Image.open(path).convert("RGBA"), dtype=np.uint8)

            cfg = ProjectConfig()
            cfg.materials = MaterialConfig(include_normal_maps=False, semi_transparent_dither=True)
            comp = MaterialCompiler(cfg, _FakeVfs(), "test_model", td_p)
            comp.decoder = _FakeDec()

            verts = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], dtype=np.float32)
            tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
            norms = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (4, 1))

            # Case 1: UV lands strictly inside latex island (a=180) -> must NOT enter $alphatest / Bayer dither!
            s_latex = NifShape(
                name="Suit.t", source_nif="t.nif", vertices=verts, normals=norms,
                uvs=np.array([[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]], dtype=np.float32),
                colors=None, triangles=tris, bone_names=[], bone_indices=None, bone_weights=None,
                shader=NifShader(shader_type=1, textures=["trans_atlas.png"], alpha=0.85, alpha_flags=4333),
            )
            m_latex = comp.compile_shape_material(s_latex, "outfit")
            self.assertNotIn("$alphatest", m_latex.vmt_text)
            self.assertNotIn("$allowalphatocoverage", m_latex.vmt_text)

            # Case 2: UV spans into real a=0 cutout region -> MUST enter $alphatest!
            s_cutout = NifShape(
                name="Lace.t", source_nif="t.nif", vertices=verts, normals=norms,
                uvs=np.array([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]], dtype=np.float32),
                colors=None, triangles=tris, bone_names=[], bone_indices=None, bone_weights=None,
                shader=NifShader(shader_type=1, textures=["trans_atlas.png"], alpha=0.85, alpha_flags=4333),
            )
            m_cutout = comp.compile_shape_material(s_cutout, "outfit")
            self.assertIn('"$alphatest" "1"', m_cutout.vmt_text)

            # Case 3: Uniform glowing tube gets balanced moderate emissive intensity (not blinding 10.0)
            s_tube = NifShape(
                name="Tube.l", source_nif="t.nif", vertices=verts, normals=norms,
                uvs=np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], dtype=np.float32),
                colors=None, triangles=tris, bone_names=[], bone_indices=None, bone_weights=None,
                shader=NifShader(shader_type=1, textures=["light_b.png"], emissive_color=(0.5, 1.0, 1.0), emissive_mult=1.0),
            )
            m_tube = comp.compile_shape_material(s_tube, "outfit")
            self.assertIn('"$selfillum" "1"', m_tube.vmt_text)
            self.assertGreaterEqual(m_tube.emissive_intensity, 1.8)
            self.assertLessEqual(m_tube.emissive_intensity, 4.0)

    def test_patch_hd2_material_emissive_in_place(self) -> None:
        from skyrim_to_hd2.materials import (
            _HD2_VAR_EMISSIVE_COLOR,
            _HD2_VAR_EMISSIVE_INTENSITY,
            patch_hd2_material_emissive,
        )

        hdr = bytearray(136)
        struct.pack_into("<I", hdr, 64, 1)   # 1 texture slot
        struct.pack_into("<I", hdr, 104, 2)  # 2 shader variables
        struct.pack_into("<I", hdr, 120, 16) # 16 bytes value area
        tex_sec = struct.pack("<IQ", 0xE67AC0C7, 0x1122334455667788)
        var_sec = (
            struct.pack("<5I", 2, 0, _HD2_VAR_EMISSIVE_COLOR, 0, 0)
            + struct.pack("<5I", 0, 0, _HD2_VAR_EMISSIVE_INTENSITY, 12, 0)
        )
        val_sec = struct.pack("<4f", 1.0, 1.0, 1.0, 0.0)
        orig = bytes(hdr) + tex_sec + var_sec + val_sec

        patched, ok = patch_hd2_material_emissive(orig, (0.0, 0.85, 1.0), 10.0)
        self.assertTrue(ok)
        self.assertEqual(len(patched), len(orig))
        val_off = 136 + 12 + 40
        r, g, b, intensity = struct.unpack_from("<4f", patched, val_off)
        self.assertAlmostEqual(r, 0.0, places=5)
        self.assertAlmostEqual(g, 0.85, places=5)
        self.assertAlmostEqual(b, 1.0, places=5)
        self.assertAlmostEqual(intensity, 10.0, places=5)

        # Material lacking EmissiveIntensity variable returns untouched & False
        var_sec_no_em = struct.pack("<5I", 0, 0, 0x12345678, 0, 0) + struct.pack("<5I", 0, 0, 0x87654321, 4, 0)
        no_em = bytes(hdr) + tex_sec + var_sec_no_em + val_sec
        out_no_em, ok_no_em = patch_hd2_material_emissive(no_em, (0.0, 0.85, 1.0), 10.0)
        self.assertFalse(ok_no_em)
        self.assertEqual(out_no_em, no_em)

    def test_jacket_and_tail_spatial_physics_chains(self) -> None:
        from skyrim_to_hd2.hd2_base_ias_rig import (
            BaseModIasCustomRig,
            IasExtraBone,
            _apply_spatial_physics_weights,
            _murmur32_hd2,
        )

        canon = {
            "chest": np.eye(4),
            "hips": np.eye(4),
            "l_elbow": np.eye(4),
            "r_elbow": np.eye(4),
        }
        canon["chest"][:3, 3] = [0.0, 0.0, 1.38]
        canon["hips"][:3, 3] = [0.0, 0.0, 1.00]
        canon["l_elbow"][:3, 3] = [-0.42, 0.0, 1.44]
        canon["r_elbow"][:3, 3] = [+0.42, 0.0, 1.44]

        def _eb(nm: str, par: str, pos: list[float]) -> IasExtraBone:
            return IasExtraBone(name=nm, name_hash=_murmur32_hd2(nm), parent_name=par, world_pos=np.array(pos, dtype=np.float64))

        extras = [
            _eb("phys_jacket_back_1", "chest", [0.0, -0.14, 1.30]),
            _eb("phys_jacket_back_2", "phys_jacket_back_1", [0.0, -0.15, 1.20]),
            _eb("phys_tape_l_1", "chest", [-0.12, 0.12, 1.28]),
            _eb("phys_tape_l_2", "phys_tape_l_1", [-0.12, 0.12, 1.08]),
            _eb("phys_sleeve_l", "l_elbow", [-0.46, 0.0, 1.37]),
            _eb("phys_tail_1", "hips", [0.0, -0.15, 0.96]),
            _eb("phys_tail_2", "phys_tail_1", [0.0, -0.34, 0.74]),
            _eb("phys_tail_3", "phys_tail_2", [0.0, -0.53, 0.50]),
            _eb("phys_tail_4", "phys_tail_3", [0.0, -0.72, 0.26]),
        ]
        rig = BaseModIasCustomRig(
            canonical_world_col=canon,
            extra_bones=extras,
            jiggle_bone_names=[e.name for e in extras],
            z_ground_shift=0.0,
            posture_strength=1.0,
            has_boots=False,
        )

        chest_h = _murmur32_hd2("chest")
        l_elb_h = _murmur32_hd2("l_elbow")
        hips_h = _murmur32_hd2("hips")

        j_pts = np.array([
            [0.0, -0.14, 1.18],   # jacket back hem
            [-0.12, 0.13, 1.00],  # hanging front tape tip
            [-0.45, 0.0, 1.35],   # puffy sleeve underside
        ], dtype=np.float64)
        j_h = np.array([[chest_h, -1], [chest_h, -1], [l_elb_h, -1]], dtype=np.int64)
        j_w = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float64)

        out_h, out_w = _apply_spatial_physics_weights(j_pts, j_h, j_w, is_helmet=False, rig=rig, unit_role="outfit:evilfall re jacket b")
        self.assertGreater(float(out_w[0][out_h[0] == _murmur32_hd2("phys_jacket_back_2")].sum()), 0.3)
        self.assertGreater(float(out_w[1][out_h[1] == _murmur32_hd2("phys_tape_l_2")].sum()), 0.5)
        self.assertGreater(float(out_w[2][out_h[2] == _murmur32_hd2("phys_sleeve_l")].sum()), 0.3)

        # Base skin (empty role) must NOT receive jacket physics!
        skin_h, skin_w = _apply_spatial_physics_weights(j_pts, j_h, j_w, is_helmet=False, rig=rig, unit_role="")
        self.assertEqual(float(skin_w[0][skin_h[0] == _murmur32_hd2("phys_jacket_back_2")].sum()), 0.0)

        # Tail unit gets smooth hips -> phys_tail_1..4 weights
        t_pts = np.array([[0.0, -0.10, 0.99], [0.0, -0.72, 0.26]], dtype=np.float64)
        t_h = np.array([[hips_h, -1], [hips_h, -1]], dtype=np.int64)
        t_w = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        th, tw = _apply_spatial_physics_weights(t_pts, t_h, t_w, is_helmet=False, rig=rig, unit_role="outfit:evilfall re tail b")
        self.assertGreater(float(tw[1][th[1] == _murmur32_hd2("phys_tail_4")].sum()), 0.5)

    def test_pr35_shoulder_reweight_and_inboard_protection(self) -> None:
        from skyrim_to_hd2.joint_reweight import _murmur32_hd2, compute_shoulder_reweight

        l_sh_h = _murmur32_hd2("l_shoulder")
        l_cl_h = _murmur32_hd2("l_clavicle")
        chest_h = _murmur32_hd2("chest")
        phys_h = _murmur32_hd2("phys_breast_l")
        bones = {
            "l_shoulder": np.array([-0.178, -0.06, 1.50]),
            "l_clavicle": np.array([-0.080, -0.04, 1.51]),
            "l_elbow": np.array([-0.420, -0.06, 1.48]),
        }
        pts = np.array([
            [-0.180, -0.06, 1.50],  # shoulder cap: 85% l_shoulder -> must hand off part to l_clavicle
            [-0.120, -0.04, 1.45],  # inboard chest: 100% chest -> with allow_inboard_arm_gain=False must stay 0 shoulder
            [-0.178, -0.06, 1.46],  # high jiggle influence (80% phys_breast_l) -> known/total < 0.70, must stay untouched
        ], dtype=np.float64)
        h_mat = np.array([
            [l_sh_h, chest_h, -1],
            [chest_h, -1, -1],
            [l_sh_h, phys_h, -1],
        ], dtype=np.int64)
        w_mat = np.array([
            [0.85, 0.15, 0.0],
            [1.00, 0.00, 0.0],
            [0.20, 0.80, 0.0],
        ], dtype=np.float64)

        oh, ow = compute_shoulder_reweight(pts, h_mat, w_mat, bones, allow_inboard_arm_gain=False)
        sh0 = float(ow[0][oh[0] == l_sh_h].sum())
        cl0 = float(ow[0][oh[0] == l_cl_h].sum())
        self.assertLess(sh0, 0.80)
        self.assertGreater(cl0, 0.15)
        self.assertAlmostEqual(float(ow[0].sum()), 1.0, places=5)
        # Inboard chest vertex must NOT gain shoulder weight when allow_inboard_arm_gain=False
        self.assertEqual(float(ow[1][oh[1] == l_sh_h].sum()), 0.0)
        # High jiggle vertex must stay untouched
        self.assertAlmostEqual(float(ow[2][oh[2] == phys_h].sum()), 0.80, places=5)

    def test_pr35_knee_depth_and_asymmetric_weight_blend(self) -> None:
        from skyrim_to_hd2.joint_reweight import (
            _murmur32_hd2,
            compute_knee_weight_blend,
            knee_calf_fraction,
            knee_depth_correction,
            knee_depth_shift,
            knee_section_depths_batch,
        )

        # Recessed knee cross-section: back=-0.130, front=+0.056 -> center=-0.037 -> corr=+0.022 m
        tris = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
        v_rel = np.array([
            [-0.05, -0.130, -0.05], [0.05, -0.130, -0.05], [0.0, -0.130, 0.05],
            [-0.05, 0.056, -0.05], [0.05, 0.056, -0.05], [0.0, 0.056, 0.05],
        ], dtype=np.float64)
        depths = knee_section_depths_batch(v_rel, tris)
        self.assertEqual(len(depths), 2)
        corr = knee_depth_correction(float(depths.min()), float(depths.max()))
        self.assertAlmostEqual(corr, 0.022, places=4)
        self.assertAlmostEqual(float(knee_depth_shift(corr, 0.90, 0.90, 0.50, 1.0)), 0.0, places=6)
        self.assertAlmostEqual(float(knee_depth_shift(corr, 0.10, 0.90, 0.50, 1.0)), corr, places=6)
        self.assertAlmostEqual(float(knee_depth_shift(corr, 0.50, 0.90, 0.50, 0.0)), 0.0, places=6)

        # Asymmetric patella profile gives higher calf weight in front than behind at z = knee_z
        self.assertGreater(float(knee_calf_fraction(0.0, 0.05)), float(knee_calf_fraction(0.0, -0.08)))

        l_th_h = _murmur32_hd2("l_thigh")
        l_kn_h = _murmur32_hd2("l_knee")
        bones = {
            "l_thigh": np.array([-0.10, -0.02, 0.90]),
            "l_knee": np.array([-0.10, -0.02, 0.50]),
            "l_foot": np.array([-0.10, -0.02, 0.10]),
        }
        k_pts = np.array([[-0.10, 0.03, 0.50]], dtype=np.float64)  # front of knee at pivot height
        k_h = np.array([[l_th_h, l_kn_h]], dtype=np.int64)
        k_w = np.array([[0.05, 0.95]], dtype=np.float64)
        kh, kw = compute_knee_weight_blend(k_pts, k_h, k_w, bones, asymmetric_sides={"l"})
        th_out = float(kw[0][kh[0] == l_th_h].sum())
        kn_out = float(kw[0][kh[0] == l_kn_h].sum())
        self.assertGreater(th_out, 0.25)
        self.assertLess(kn_out, 0.75)
        self.assertAlmostEqual(th_out + kn_out, 1.0, places=5)

    def test_rigid_breast_and_pelvis_attachment_phys_tags(self) -> None:
        from skyrim_to_hd2.hd2_base_mod import _extract_shape_head_and_phys_hints
        from skyrim_to_hd2.nif_reader import NifShader, NifShape
        from skyrim_to_hd2.skeleton import SkyrimSkeleton

        class _FakeSkel:
            world_mats = {"NPC Spine2 [Spn2]": np.eye(4), "NPC Pelvis [Pelv]": np.eye(4)}
            parent_names: dict[str, str | None] = {}

        skel = _FakeSkel()
        verts = np.zeros((4, 3), dtype=np.float32)
        norms = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (4, 1))
        uvs = np.zeros((4, 2), dtype=np.float32)
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        bi = np.zeros((4, 4), dtype=np.int32)
        bw = np.array([[1.0, 0.0, 0.0, 0.0]] * 4, dtype=np.float32)

        # Breast-only rigid device -> phys_tag == 6
        s_toy = NifShape(
            name="EFR_BreastToy.m", source_nif="b.nif", vertices=verts, normals=norms, uvs=uvs, colors=None,
            triangles=tris, bone_names=["L Breast03", "R Breast03"], bone_indices=bi, bone_weights=bw, shader=NifShader(),
        )
        _hw, _cw, ptag = _extract_shape_head_and_phys_hints(s_toy, skel, {})
        self.assertTrue(np.all(ptag == 6))

        # Breast-to-spine flexible tube -> must NOT be tagged rigid 6 (has Spine2)
        s_tube = NifShape(
            name="EFR_BreastTube.m", source_nif="b.nif", vertices=verts, normals=norms, uvs=uvs, colors=None,
            triangles=tris, bone_names=["L Breast03", "NPC Spine2 [Spn2]"], bone_indices=bi, bone_weights=bw, shader=NifShader(),
        )
        _hw2, _cw2, ptag2 = _extract_shape_head_and_phys_hints(s_tube, skel, {})
        self.assertTrue(np.all(ptag2 == 0))

        # Pelvic-embedded attachment -> phys_tag == 7
        s_pelv = NifShape(
            name="EFR_AnalToy.m", source_nif="a.nif", vertices=verts, normals=norms, uvs=uvs, colors=None,
            triangles=tris, bone_names=["EFR_AnalToyBoneRE_SKSE"], bone_indices=bi, bone_weights=bw, shader=NifShader(),
        )
        _hw3, _cw3, ptag3 = _extract_shape_head_and_phys_hints(s_pelv, skel, {})
        self.assertTrue(np.all(ptag3 == 7))

        # Verify MeshInfo+0x24 flags layout contract: CullingBounds is at +8 (<7f), Flags is at +36 (u32)
        mock_mesh_info = bytearray(64)
        struct.pack_into("<7f", mock_mesh_info, 8, -0.3, -0.2, -0.5, 0.3, 0.2, 0.5, 0.6)
        struct.pack_into("<I", mock_mesh_info, 36, 0x109)
        cb = list(struct.unpack_from("<7f", mock_mesh_info, 8))
        cb[4] += 0.002
        cb[6] += 0.002
        struct.pack_into("<7f", mock_mesh_info, 8, *cb)
        self.assertEqual(struct.unpack_from("<I", mock_mesh_info, 36)[0], 0x109)

    def test_smp_mover_collision_proxy_is_never_exported(self) -> None:
        from skyrim_to_hd2.body_cull import is_smp_mover_shape

        def _shape(name: str) -> NifShape:
            return NifShape(
                name=name, source_nif="b.nif",
                vertices=np.zeros((3, 3), dtype=np.float32),
                normals=np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (3, 1)),
                uvs=np.zeros((3, 2), dtype=np.float32), colors=None,
                triangles=np.array([[0, 1, 2]], dtype=np.int32),
                bone_names=["EFR_LBreastToyBoneRE_SKSE"], bone_indices=np.zeros((3, 4), dtype=np.int32),
                bone_weights=np.array([[1.0, 0.0, 0.0, 0.0]] * 3, dtype=np.float32), shader=NifShader(),
            )

        # HDT-SMP collision proxies are hidden at runtime and must be dropped before HD2 export
        self.assertTrue(is_smp_mover_shape(_shape("EFR_BreastToy.m.mover")))
        self.assertTrue(is_smp_mover_shape(_shape("EFR_BreastToy.t.MOVER")))
        self.assertFalse(is_smp_mover_shape(_shape("EFR_BreastToy.m")))
        self.assertFalse(is_smp_mover_shape(_shape("EFR_BreastTube.l")))

    def test_embedded_outfit_hands_are_body_skin_not_cloth(self) -> None:
        """A glove NIF's own `Hands` shape must be treated as embedded body skin.

        EvilFall RE ships `FemaleHands_1.dds` on `SBP_33_HANDS` inside the Gloves NIF; exporting it
        next to the HD2 base body's hands left two different hands inside the same translucent
        glove. The gloves themselves sit on the same slot 33 but use envmap/glow shaders, so the
        classifier must keep them as cloth.
        """
        from skyrim_to_hd2.body_cull import is_body_skin_shape, is_hand_skin_shape

        def _shape(name: str, *, shader_type: int, diffuse: str, slot: int) -> NifShape:
            shader = NifShader()
            shader.shader_type = shader_type
            shader.textures = [diffuse]
            return NifShape(
                name=name, source_nif="gloves.nif",
                vertices=np.zeros((3, 3), dtype=np.float32),
                normals=np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (3, 1)),
                uvs=np.zeros((3, 2), dtype=np.float32), colors=None,
                triangles=np.array([[0, 1, 2]], dtype=np.int32),
                bone_names=["NPC L Hand [LHnd]"], bone_indices=np.zeros((3, 4), dtype=np.int32),
                bone_weights=np.array([[1.0, 0.0, 0.0, 0.0]] * 3, dtype=np.float32),
                shader=shader, body_partitions=[slot],
            )

        hands = _shape(
            "Hands", shader_type=5,
            diffuse=r"textures\actors\character\female\FemaleHands_1.dds", slot=33,
        )
        self.assertTrue(is_hand_skin_shape(hands))
        self.assertTrue(is_body_skin_shape(hands))

        # Slot 33 alone is not enough: the glove shell is envmap-shaded leather.
        glove = _shape(
            "EFR_Glove.m", shader_type=1,
            diffuse=r"Textures\EvilFall Re\MainBlack.UV_Base_color B.dds", slot=33,
        )
        self.assertFalse(is_hand_skin_shape(glove))
        self.assertFalse(is_body_skin_shape(glove))

        # Skin shader without the hand texture/slot is still not a hand (e.g. face/neck shells).
        skin_shell = _shape("Neck", shader_type=5, diffuse=r"textures\actors\character\female\FemaleBody_1.dds", slot=32)
        self.assertFalse(is_hand_skin_shape(skin_shell))

    def test_rigid_breast_capsule_locks_piece_onto_breast_spring_bone(self) -> None:
        """A `phys_tag == 6` nipple toy exported 100% on `chest` must be re-locked rigidly onto
        `phys_breast_l/r` inside its capsule, and only there."""
        names = [
            "root", "boss", "hips", "spine1", "spine2", "chest", "neck", "head",
            "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_hand", "r_hand",
            "l_thigh", "r_thigh", "l_knee", "r_knee", "l_foot", "r_foot",
        ] + [f"extra_{i}" for i in range(43)]
        pos_map = {
            "root": (0, 0, 0), "boss": (0, -0.02, 0.97), "hips": (0, 0, 0.98),
            "spine1": (0, 0, 1.08), "spine2": (0, 0, 1.20), "chest": (0, 0, 1.32),
            "neck": (0, 0, 1.50), "head": (0, 0, 1.62),
        }
        buf = bytearray(63 * 120)
        for idx, nm in enumerate(names):
            px, py, pz = pos_map.get(nm, (0.0, 0.0, 0.0))
            struct.pack_into("<12f", buf, idx * 120 + 72, 1, 0, 0, px, 0, 1, 0, py, 0, 0, 1, pz)

        cfg = ProjectConfig()
        rig = build_base_mod_ias_custom_rig(cfg, bytes(buf), names, min_sole_z=0.0, has_boots=False)
        extra_by_name = {eb.name: eb for eb in rig.extra_bones}
        chest_h = murmur32_hd2("chest")

        # Capsule authored by the Blender worker in PRE-diffeomorphism world space
        a_pre = np.array([-0.150, 0.150, 1.325], dtype=np.float64)
        b_pre = np.array([-0.150, 0.230, 1.325], dtype=np.float64)
        capsules = [{"side": -1, "a": a_pre.tolist(), "b": b_pre.tolist(), "r": 0.030}]

        inside_pre = np.array([[-0.150, 0.210, 1.325], [-0.148, 0.180, 1.320]], dtype=np.float64)
        outside_pre = np.array([[-0.150, 0.110, 1.325], [-0.150, 0.400, 1.325]], dtype=np.float64)
        pts = eval_feminine_ias_diffeomorphism(
            np.vstack([inside_pre, outside_pre]), rig.z_ground_shift, rig.posture_strength
        )
        # Slot 0 = 100% chest (Blender `phys_tag == 6` signature); slot 1 = soft chest+spine2 blend
        mh = np.array([[chest_h, -1, -1, -1]] * len(pts), dtype=np.int64)
        mw = np.array([[1.0, 0.0, 0.0, 0.0]] * len(pts), dtype=np.float64)
        mw[2] = [0.55, 0.0, 0.0, 0.0]
        mh[2, 1] = murmur32_hd2("spine2")
        mw[2, 1] = 0.45

        out_h, out_w = _apply_spatial_physics_weights(
            pts, mh, mw, is_helmet=False, rig=rig, rigid_capsules=capsules,
        )
        np.testing.assert_allclose(out_w.sum(axis=1), 1.0, atol=1e-6)
        breast_l_h = extra_by_name["phys_breast_l"].name_hash
        # A nipple-mounted rigid piece rides the SAME joint as the surrounding cup (the proximal
        # one). Locking it to `_2` gave it the tip's extra rotation on an 8 cm lever, which is what
        # made the nipple flail while the bust itself stood still.
        self.assertIn("phys_breast_l_2", extra_by_name)
        breast_l2_h = extra_by_name["phys_breast_l_2"].name_hash

        def _breast_weight(row: int, bone_h: int) -> float:
            return float(np.sum(np.where(out_h[row] == bone_h, out_w[row], 0.0)))

        def _breast_l_weight(row: int) -> float:
            return _breast_weight(row, breast_l_h)

        # Verify `phys_breast_l_rt -> phys_breast_l -> phys_breast_l_2` is collinear (not inverted!)
        p_rt = np.array(extra_by_name["phys_breast_l_rt"].world_pos)
        p_b1 = np.array(extra_by_name["phys_breast_l"].world_pos)
        p_b2 = np.array(extra_by_name["phys_breast_l_2"].world_pos)
        v0 = (p_b1 - p_rt) / np.linalg.norm(p_b1 - p_rt)
        v1 = (p_b2 - p_b1) / np.linalg.norm(p_b2 - p_b1)
        self.assertGreater(float(v0 @ v1), 0.999)

        # Inside the capsule & pure chest -> locked uniformly to the cup-apex spring blend (0.90 total)
        # with identical weights across every vertex so the rigid piece moves 1:1 with the cup tip.
        for row in (0, 1):
            w_b1 = _breast_l_weight(row)
            w_b2 = _breast_weight(row, breast_l2_h)
            self.assertAlmostEqual(w_b1 + w_b2, float(cfg.rig.breast_physics_weight), delta=0.002)
            self.assertAlmostEqual(w_b2, float(cfg.rig.breast_physics_weight) * 0.24, delta=0.002)
        np.testing.assert_allclose(out_w[0], out_w[1], atol=1e-6)
        # Pure-chest vertex far outside the capsule keeps the smooth spatial blend, never the rigid lock
        self.assertLess(_breast_l_weight(3) + _breast_weight(3, breast_l2_h), 0.899)
        # Soft-blended (non-pure-chest) vertex inside the capsule is left alone by the rigid lock
        self.assertLess(_breast_l_weight(2) + _breast_weight(2, breast_l2_h), 0.899)

        # Disabling `ias_breast_physics` removes `phys_breast_*` while preserving `phys_butt_*`
        cfg_no_bust = ProjectConfig()
        cfg_no_bust.rig.ias_breast_physics = False
        rig_no_bust = build_base_mod_ias_custom_rig(cfg_no_bust, bytes(buf), names, min_sole_z=0.0, has_boots=False)
        eb_names = {eb.name for eb in rig_no_bust.extra_bones}
        self.assertNotIn("phys_breast_l", eb_names)
        self.assertNotIn("phys_breast_r", eb_names)
        self.assertIn("phys_butt_l", eb_names)
        out_h_nb, out_w_nb = _apply_spatial_physics_weights(
            pts[:2], mh[:2], mw[:2], is_helmet=False, rig=rig_no_bust, rigid_capsules=capsules,
        )
        self.assertAlmostEqual(float(np.sum(np.where(out_h_nb[0] == chest_h, out_w_nb[0], 0.0))), 1.0, places=6)

    def test_translucent_material_synthesis_and_cutout_decal_preservation(self) -> None:
        from PIL import Image
        from skyrim_to_hd2.body_cull import deduplicate_coplanar_overlays_and_glass_sheaths
        from skyrim_to_hd2.config import ProjectConfig
        from skyrim_to_hd2.materials import MaterialCompiler, build_hd2_translucent_material_and_texture
        from skyrim_to_hd2.nif_reader import NifShader, NifShape

        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        norms = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (4, 1))
        uvs = np.array([[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]], dtype=np.float32)
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)

        # 1. Cutout alpha-test decal (`j2`) on translucent PVC base (`j`) must be preserved & offset outward,
        # while pure blended glow pass (`g`) is still deduplicated!
        s_j = NifShape(
            name="EFR_Jacket.j", source_nif="j.nif", vertices=verts.copy(), normals=norms.copy(), uvs=uvs.copy(),
            colors=None, triangles=tris.copy(), bone_names=[], bone_indices=None, bone_weights=None,
            shader=NifShader(textures=["jacket.dds"], alpha_flags=0x10ED, alpha_threshold=128),
        )
        s_j2 = NifShape(
            name="EFR_Jacket.j2", source_nif="j.nif", vertices=verts.copy(), normals=norms.copy(), uvs=uvs.copy(),
            colors=None, triangles=tris.copy(), bone_names=[], bone_indices=None, bone_weights=None,
            shader=NifShader(textures=["jacket_title.dds"], alpha_flags=0x0200, alpha_threshold=128),
        )
        s_g = NifShape(
            name="EFR_Jacket.g", source_nif="j.nif", vertices=verts.copy(), normals=norms.copy(), uvs=uvs.copy(),
            colors=None, triangles=tris.copy(), bone_names=[], bone_indices=None, bone_weights=None,
            shader=NifShader(textures=["jacket_glow.dds"], shader_type=2, alpha_flags=0x10ED, emissive_color=(0.1, 0.8, 1.0), emissive_mult=2.0),
        )
        kept, _logs = deduplicate_coplanar_overlays_and_glass_sheaths([s_j, s_j2, s_g])
        kept_names = [s.name for s in kept]
        self.assertEqual(kept_names, ["EFR_Jacket.j", "EFR_Jacket.j2"])
        self.assertAlmostEqual(float(kept[1].vertices[0, 1] - kept[0].vertices[0, 1]), 0.055, places=4)

        # 2. Translucent PVC (p50=137) queues `translucent_spec`; opaque-leaning latex (p50=232) stays `advanced`
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            pvc_png = td_p / "pvc.png"
            arr_pvc = np.zeros((32, 32, 4), dtype=np.uint8)
            arr_pvc[4:28, 4:28] = [14, 24, 24, 137]
            Image.fromarray(arr_pvc, mode="RGBA").save(pvc_png)

            latex_png = td_p / "latex.png"
            arr_lat = np.zeros((32, 32, 4), dtype=np.uint8)
            arr_lat[4:28, 4:28] = [25, 32, 36, 232]
            Image.fromarray(arr_lat, mode="RGBA").save(latex_png)

            class _FakeVfs:
                def resolve(self, rel: str):
                    return pvc_png if "pvc" in rel else latex_png

            cfg = ProjectConfig()
            cfg.materials.include_normal_maps = False
            cfg.materials.native_translucent_latex = False
            comp = MaterialCompiler(cfg, _FakeVfs(), "test_tr", td_p / "cache")

            s_pvc = NifShape(
                name="EFR_Jacket.j", source_nif="j.nif", vertices=verts, normals=norms, uvs=uvs, colors=None,
                triangles=tris, bone_names=[], bone_indices=None, bone_weights=None,
                shader=NifShader(textures=["pvc.png"], alpha_flags=0x10ED),
            )
            cm_pvc = comp.compile_shape_material(s_pvc, "outfit_jacket")
            self.assertIsNotNone(cm_pvc.translucent_spec)

            s_lat = NifShape(
                name="EFR_MainSuit.t", source_nif="b.nif", vertices=verts, normals=norms, uvs=uvs, colors=None,
                triangles=tris, bone_names=[], bone_indices=None, bone_weights=None,
                shader=NifShader(textures=["latex.png"], alpha_flags=0x10ED),
            )
            cm_lat = comp.compile_shape_material(s_lat, "outfit_body")
            self.assertIsNone(cm_lat.translucent_spec)

            mat_toc, tex_id, tex_toc, tex_gpu = build_hd2_translucent_material_and_texture(
                mat_id=0x1122334455667788,
                spec=cm_pvc.translucent_spec,
                texconv_exe=None,
                cache_dir=td_p / "cache",
            )
            self.assertEqual(struct.unpack_from("<Q", mat_toc, 24)[0], 0x84E5DE1CC6B74ADA)
            self.assertEqual(struct.unpack_from("<Q", mat_toc, 140)[0], tex_id)
            self.assertEqual(len(tex_toc), 340)
            self.assertEqual(tex_toc[192:196], b"DDS ")
            self.assertEqual(tex_toc[192 + 84 : 192 + 88], b"DX10")
            self.assertGreater(len(tex_gpu), 0)

    def test_loose_jacket_skips_skin_lock_and_activates_cropped_physics(self) -> None:
        from scipy.spatial import cKDTree
        from skyrim_to_hd2.hd2_base_ias_rig import BaseModIasCustomRig, IasExtraBone, _apply_spatial_physics_weights
        from skyrim_to_hd2.ias_exporter import murmur32_hd2

        canon_pos = {
            "hips": np.array([0.0, 0.0, 1.00]),
            "spine1": np.array([0.0, 0.0, 1.05]),
            "spine2": np.array([0.0, 0.0, 1.20]),
            "chest": np.array([0.0, -0.02, 1.38]),
            "l_clavicle": np.array([-0.07, 0.0, 1.50]),
            "r_clavicle": np.array([0.07, 0.0, 1.50]),
            "l_shoulder": np.array([-0.18, -0.05, 1.50]),
            "r_shoulder": np.array([0.18, -0.05, 1.50]),
            "l_elbow": np.array([-0.42, -0.05, 1.36]),
            "r_elbow": np.array([0.42, -0.05, 1.36]),
        }
        canon_mats = {}
        for k, p in canon_pos.items():
            m = np.eye(4, dtype=np.float64)
            m[:3, 3] = p
            canon_mats[k] = m

        extras = []
        for nm, par, pos in [
            ("phys_jacket_back_1", "chest", np.array([0.0, -0.15, 1.30])),
            ("phys_jacket_back_2", "phys_jacket_back_1", np.array([0.0, -0.17, 1.22])),
            ("phys_jacket_l", "chest", np.array([-0.15, -0.08, 1.27])),
            ("phys_jacket_r", "chest", np.array([0.15, -0.08, 1.27])),
            ("phys_sleeve_l", "l_elbow", np.array([-0.47, -0.05, 1.29])),
            ("phys_sleeve_r", "r_elbow", np.array([0.47, -0.05, 1.29])),
        ]:
            extras.append(IasExtraBone(name=nm, name_hash=murmur32_hd2(nm), parent_name=par, world_pos=pos))

        rig = BaseModIasCustomRig(
            canonical_world_col=canon_mats,
            extra_bones=extras,
            jiggle_bone_names=[e.name for e in extras],
            z_ground_shift=0.0,
            has_boots=False,
            posture_strength=1.0,
            diagnostics=[],
        )

        # Cropped jacket back/side/sleeve cloud (Z in 1.23..1.50 m)
        pts_back = np.column_stack([
            np.linspace(-0.10, 0.10, 30),
            np.full(30, -0.14),
            np.linspace(1.23, 1.50, 30),
        ])
        pts_slv = np.column_stack([
            np.linspace(-0.52, -0.28, 20),
            np.full(20, -0.06),
            np.full(20, 1.28),
        ])
        pts = np.vstack([pts_back, pts_slv])
        chest_h = murmur32_hd2("chest")
        l_elb_h = murmur32_hd2("l_elbow")
        l_sh_h = murmur32_hd2("l_shoulder")
        mapped_h = np.full((len(pts), 4), -1, dtype=np.int64)
        mapped_w = np.zeros((len(pts), 4), dtype=np.float64)
        mapped_h[:30, 0] = chest_h
        mapped_w[:30, 0] = 1.0
        mapped_h[30:, 0] = l_elb_h
        mapped_w[30:, 0] = 1.0

        # Underlying skin with totally different bone (`l_shoulder=1.0`) right next to the jacket:
        # jacket MUST NOT inherit skin weights!
        skin_pts = pts.copy()
        skin_h = np.full((len(pts), 4), -1, dtype=np.int64)
        skin_w = np.zeros((len(pts), 4), dtype=np.float64)
        skin_h[:, 0] = l_sh_h
        skin_w[:, 0] = 1.0
        skin_ref = (cKDTree(skin_pts), skin_h, skin_w)

        out_h, out_w = _apply_spatial_physics_weights(
            pts, mapped_h, mapped_w, is_helmet=False, rig=rig,
            skin_ref=skin_ref, unit_role="outfit:evilfall re jacket b",
            shoulder_fix=True, knee_blend=False,
        )
        # Jacket back must NOT have stolen `l_shoulder` from skin_ref!
        self.assertFalse(np.any((out_h[:30] == l_sh_h) & (out_w[:30] > 0.01)))
        # Cropped jacket back & puffy sleeve must activate phys_jacket_back_1/2 and phys_sleeve_l!
        self.assertTrue(np.any((out_h[:30] == murmur32_hd2("phys_jacket_back_2")) & (out_w[:30] > 0.10)))
        self.assertTrue(np.any((out_h[30:] == murmur32_hd2("phys_sleeve_l")) & (out_w[30:] > 0.10)))

    def test_build_hd2_alphaclip_material_and_textures_layout(self) -> None:
        from skyrim_to_hd2.materials import (
            _HD2_VAR_DIRT_GLOBAL_AMOUNT,
            _HD2_VAR_OPACITY_THRESHOLD,
            build_hd2_custom_material_and_textures,
        )

        col = np.full((16, 16, 4), [250, 250, 250, 255], dtype=np.uint8)
        opc = np.zeros((16, 16, 4), dtype=np.uint8)
        opc[4:12, 4:12] = 255
        nrm = np.full((16, 16, 4), [128, 128, 255, 110], dtype=np.uint8)
        spec = {
            "kind": "alphaclip",
            "base_color_rgba": col,
            "opacity_mask_rgba": opc,
            "normal_rough_rgba": nrm,
            "opacity_threshold": 0.5,
        }
        mat_toc, tex_list = build_hd2_custom_material_and_textures(0xAABBCCDD11223344, spec)
        self.assertEqual(len(tex_list), 3)
        t_cnt = struct.unpack_from("<I", mat_toc, 64)[0]
        v_cnt = struct.unpack_from("<I", mat_toc, 104)[0]
        self.assertGreaterEqual(t_cnt, 3)
        tex_ids_off = 136 + 4 * t_cnt
        for idx, (tid, ttoc, tgpu) in enumerate(tex_list):
            self.assertEqual(struct.unpack_from("<Q", mat_toc, tex_ids_off + 8 * idx)[0], tid)
            self.assertEqual(len(ttoc), 340)
            self.assertGreater(len(tgpu), 0)
        # BaseColor fallback DXGI format must be sRGB (29), normal/opacity linear (28)
        self.assertEqual(struct.unpack_from("<I", tex_list[0][1], 192 + 128)[0], 28)
        self.assertEqual(struct.unpack_from("<I", tex_list[1][1], 192 + 128)[0], 28)
        self.assertEqual(struct.unpack_from("<I", tex_list[2][1], 192 + 128)[0], 29)
        vt = 136 + 12 * t_cnt
        va = vt + 20 * v_cnt
        vals = {}
        for i in range(v_cnt):
            _c, _e, vid, off, _s = struct.unpack_from("<5I", mat_toc, vt + 20 * i)
            if vid in (_HD2_VAR_DIRT_GLOBAL_AMOUNT, _HD2_VAR_OPACITY_THRESHOLD):
                vals[vid] = struct.unpack_from("<f", mat_toc, va + off)[0]
        self.assertAlmostEqual(vals[_HD2_VAR_DIRT_GLOBAL_AMOUNT], 0.0, places=5)
        self.assertAlmostEqual(vals[_HD2_VAR_OPACITY_THRESHOLD], 0.5, places=5)

    def test_split_sheer_uniform_islands_separates_breast_cup_from_patterned_belly(self) -> None:
        from skyrim_to_hd2.body_cull import split_sheer_uniform_islands
        from skyrim_to_hd2.nif_reader import NifShader, NifShape

        # Build an atlas where u in [0.5..1.0] is uniform dark sheer (RGB=20, A=232)
        # and u in [0.0..0.5] has high-contrast graphic pattern (white stripes on black)
        atlas = np.full((64, 64, 4), [20, 20, 20, 232], dtype=np.uint8)
        atlas[:, :32, :3] = 10
        atlas[::4, :32, :3] = 240

        # Island A (sheer cup, 320 verts = 16x20 grid), Island B (patterned belly, 320 verts)
        def _make_grid(n_x: int, n_y: int, u0: float, u1: float, x_off: float):
            xs = np.linspace(x_off, x_off + 1.0, n_x)
            ys = np.linspace(0.0, 1.0, n_y)
            us = np.linspace(u0, u1, n_x)
            vs = np.linspace(0.1, 0.9, n_y)
            verts, uvs = [], []
            for j in range(n_y):
                for i in range(n_x):
                    verts.append([xs[i], ys[j], 0.0])
                    uvs.append([us[i], vs[j]])
            tris = []
            for j in range(n_y - 1):
                for i in range(n_x - 1):
                    a = j * n_x + i
                    tris.append([a, a + 1, a + n_x + 1])
                    tris.append([a, a + n_x + 1, a + n_x])
            return np.array(verts, dtype=np.float32), np.array(uvs, dtype=np.float32), np.array(tris, dtype=np.int32)

        v_a, uv_a, t_a = _make_grid(20, 16, 0.60, 0.95, 0.0)
        v_b, uv_b, t_b = _make_grid(20, 16, 0.05, 0.45, 5.0)
        verts = np.vstack([v_a, v_b])
        uvs = np.vstack([uv_a, uv_b])
        tris = np.vstack([t_a, t_b + len(v_a)])
        nrms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(verts), 1))
        bi = np.zeros((len(verts), 4), dtype=np.int32)
        bw = np.zeros((len(verts), 4), dtype=np.float32)
        bw[:, 0] = 1.0
        sh = NifShader(
            shader_type=1,
            textures=["TransB_Base_color B.dds"],
            alpha=0.85,
            alpha_flags=4333,
            emissive_overlays=[{"diffuse_path": "TransB_Base_color_glow B.dds", "emissive_mult": 4.0}],
        )
        shape = NifShape(
            name="EFR_MainSuit.t", source_nif="body.nif",
            vertices=verts, normals=nrms, uvs=uvs, triangles=tris, colors=None,
            bone_names=["NPC Spine2 [Spn2]"], bone_indices=bi, bone_weights=bw, shader=sh,
        )
        out_shapes, logs = split_sheer_uniform_islands([shape], lambda _p: atlas)
        self.assertEqual(len(out_shapes), 2)
        by_name = {s.name: s for s in out_shapes}
        self.assertIn("EFR_MainSuit.t", by_name)
        self.assertIn("EFR_MainSuit.t__sheer", by_name)
        self.assertEqual(len(by_name["EFR_MainSuit.t__sheer"].vertices), len(v_a))
        self.assertEqual(by_name["EFR_MainSuit.t__sheer"].shader.emissive_overlays, [])
        self.assertEqual(len(by_name["EFR_MainSuit.t"].shader.emissive_overlays), 1)
        self.assertTrue(any("Split uniform sheer island" in ln for ln in logs))

    def test_staggered_decal_offsets_on_translucent_base(self) -> None:
        from skyrim_to_hd2.body_cull import deduplicate_coplanar_overlays_and_glass_sheaths
        from skyrim_to_hd2.nif_reader import NifShader, NifShape

        verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
        nrms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))
        uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        bi = np.zeros((4, 4), dtype=np.int32)
        bw = np.zeros((4, 4), dtype=np.float32)
        bw[:, 0] = 1.0

        s_base = NifShape("Jacket.j", "j.nif", verts.copy(), nrms.copy(), uvs.copy(), tris.copy(), None, [], bi, bw,
                          NifShader(shader_type=1, textures=["j.dds"], alpha_flags=4333))
        s_d1 = NifShape("Jacket.j2", "j.nif", verts.copy(), nrms.copy(), uvs.copy(), tris.copy(), None, [], bi, bw,
                        NifShader(shader_type=1, textures=["j2.dds"], alpha_flags=4844))
        s_d2 = NifShape("Jacket.g2", "j.nif", verts.copy(), nrms.copy(), uvs.copy(), tris.copy(), None, [], bi, bw,
                        NifShader(shader_type=1, textures=["g2.dds"], alpha_flags=4844))
        kept, _ = deduplicate_coplanar_overlays_and_glass_sheaths([s_base, s_d1, s_d2])
        self.assertEqual([s.name for s in kept], ["Jacket.j", "Jacket.j2", "Jacket.g2"])
        z_base = float(kept[0].vertices[:, 2].mean())
        z_d1 = float(kept[1].vertices[:, 2].mean())
        z_d2 = float(kept[2].vertices[:, 2].mean())
        self.assertGreater(z_d1, z_base + 0.04)
        self.assertGreater(z_d2, z_d1 + 0.02)

    def test_patterned_net_shell_and_visible_micro_weave_sheer_cup(self) -> None:
        from PIL import Image
        from skyrim_to_hd2.body_cull import extract_translucent_patterned_net_shells
        from skyrim_to_hd2.config import ProjectConfig
        from skyrim_to_hd2.materials import MaterialCompiler
        from skyrim_to_hd2.nif_reader import NifShader, NifShape

        # Create a 64x64 PVC jacket texture: dark translucent holes (RGB=0, A=137) + cyan hex lines (RGB=15,100,95, A=137)
        # + opaque black diamond patch (RGB=8,8,8, A=255)
        img = np.full((64, 64, 4), [0, 0, 0, 137], dtype=np.uint8)
        img[::6, :, :3] = [15, 100, 95]
        img[:, ::6, :3] = [15, 100, 95]
        img[24:40, 24:40] = [8, 8, 8, 255]

        verts = np.tile(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32), (30, 1))
        nrms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(verts), 1))
        uvs = np.tile(np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], dtype=np.float32), (30, 1))
        tris = np.array([[4 * i, 4 * i + 1, 4 * i + 2] for i in range(30)], dtype=np.int32)
        bi = np.zeros((len(verts), 4), dtype=np.int32)
        bw = np.zeros((len(verts), 4), dtype=np.float32)
        bw[:, 0] = 1.0

        s_j = NifShape(
            "EFR_Jacket.j", "j.nif", verts.copy(), nrms.copy(), uvs.copy(), tris.copy(), None, [], bi, bw,
            NifShader(shader_type=1, textures=["jacket.png"], alpha_flags=4333),
        )
        out_s, logs = extract_translucent_patterned_net_shells([s_j], lambda _p: img)
        self.assertEqual([s.name for s in out_s], ["EFR_Jacket.j", "EFR_Jacket.j__net"])
        self.assertGreater(float(out_s[1].vertices[:, 2].mean() - out_s[0].vertices[:, 2].mean()), 0.03)
        self.assertTrue(any("mesh-net shell" in ln for ln in logs))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            j_png = td_p / "jacket.png"
            Image.fromarray(img, mode="RGBA").save(j_png)

            class _Vfs:
                def resolve(self, _rel: str):
                    return j_png

            cfg = ProjectConfig()
            cfg.materials.include_normal_maps = True
            cfg.materials.native_translucent_latex = False
            comp = MaterialCompiler(cfg, _Vfs(), "test_net", td_p / "cache")

            cm_base = comp.compile_shape_material(out_s[0], "outfit_jacket")
            self.assertIsNotNone(cm_base.translucent_spec)
            self.assertEqual(cm_base.translucent_spec.get("kind"), "translucent")

            cm_net = comp.compile_shape_material(out_s[1], "outfit_jacket")
            self.assertIsNotNone(cm_net.translucent_spec)
            self.assertEqual(cm_net.translucent_spec.get("kind"), "alphaclip")

            # Split sheer bodysuit cup (`__sheer`) MUST compile to smooth pattern-free glossy black wet-latex
            # `advanced.material` (`kind == "glossy_latex"` — NOT invisible translucent, and ZERO hexagons!)
            s_cup = NifShape(
                "EFR_MainSuit.t__sheer", "b.nif", verts[:4].copy(), nrms[:4].copy(), uvs[:4].copy(), tris[:1].copy(),
                None, [], bi[:4], bw[:4], NifShader(shader_type=1, textures=["jacket.png"], alpha=0.85, alpha_flags=4333),
            )
            cm_cup = comp.compile_shape_material(s_cup, "outfit_body")
            self.assertIsNotNone(cm_cup.translucent_spec)
            assert cm_cup.translucent_spec is not None
            self.assertEqual(cm_cup.translucent_spec.get("kind"), "glossy_latex")
            self.assertTrue(any("glossy black latex" in d for d in cm_cup.diagnostics))

            from skyrim_to_hd2.materials import build_hd2_custom_material_and_textures
            mat_toc, tex_list = build_hd2_custom_material_and_textures(
                mat_id=0xCAFEBABE12345678, spec=cm_cup.translucent_spec
            )
            self.assertEqual(len(tex_list), 3)
            t_cnt = struct.unpack_from("<I", mat_toc, 64)[0]
            v_cnt = struct.unpack_from("<I", mat_toc, 104)[0]
            tid_base = 136 + 4 * t_cnt
            self.assertEqual(struct.unpack_from("<Q", mat_toc, tid_base + 8 * 2)[0], tex_list[0][0])
            self.assertEqual(struct.unpack_from("<Q", mat_toc, tid_base + 8 * 3)[0], tex_list[1][0])
            self.assertEqual(struct.unpack_from("<Q", mat_toc, tid_base + 8 * 5)[0], tex_list[2][0])
            vt = 136 + 12 * t_cnt
            va = vt + 20 * v_cnt
            var_vals = {}
            for i in range(v_cnt):
                _cls, _el, vid, off, _st = struct.unpack_from("<5I", mat_toc, vt + 20 * i)
                var_vals[vid] = struct.unpack_from("<f", mat_toc, va + off)[0]
            self.assertAlmostEqual(var_vals[0xB132B95E], 0.85, places=3)  # ClearcoatIntensity
            self.assertAlmostEqual(var_vals[0x868E1F43], 0.10, places=3)  # ClearcoatRoughness
            self.assertAlmostEqual(var_vals[0x38DAE7BD], 0.0, places=3)   # SubsurfaceIntensity
            self.assertAlmostEqual(var_vals[0x02F6DC5B], 0.0, places=3)   # EmissiveIntensity

            # Merged colored glow overlay (belly/glove hexagons) must stay subdued (0.40..0.75) below HDR bloom!
            gl_img = np.zeros((64, 64, 4), dtype=np.uint8)
            gl_img[20:32, 20:32] = [40, 230, 255, 255]
            gl_png = td_p / "glow_hex.png"
            Image.fromarray(gl_img, mode="RGBA").save(gl_png)

            class _VfsGlow:
                def resolve(self, rel: str):
                    return gl_png if "glow" in rel else j_png

            comp_g = MaterialCompiler(cfg, _VfsGlow(), "test_glow", td_p / "cache2")
            sh_belly = NifShader(shader_type=1, textures=["jacket.png"], alpha=1.0, alpha_flags=0)
            sh_belly.emissive_overlays = [{
                "name": "EFR_MainSuit.tg",
                "diffuse_path": "glow_hex.png",
                "glow_path": "glow_hex.png",
                "emissive_color": (0.5, 1.0, 1.0),
                "emissive_mult": 4.0,
                "is_glow_pass": True,
                "has_alpha_test": False,
            }]
            s_belly = NifShape("EFR_MainSuit.t", "b.nif", verts[:4].copy(), nrms[:4].copy(), uvs[:4].copy(), tris[:1].copy(), None, [], bi[:4], bw[:4], sh_belly)
            cm_belly = comp_g.compile_shape_material(s_belly, "outfit_body")
            self.assertGreaterEqual(cm_belly.emissive_intensity, 0.40)
            self.assertLessEqual(cm_belly.emissive_intensity, 0.75)

    def test_hex_micro_weave_closed_six_walls_and_lscm_conformal_uvs(self) -> None:
        from skyrim_to_hd2.body_cull import _compute_lscm_conformal_uvs
        from skyrim_to_hd2.materials import _build_hex_micro_weave_textures

        # 1. Verify `_build_hex_micro_weave_textures` draws ALL 6 closed hexagon walls (including
        # vertical walls between horizontally adjacent cells — NOT open sawtooth zigzags!).
        cols = 20
        size = 512
        diff, nrm = _build_hex_micro_weave_textures(size=size, cols=cols)
        self.assertEqual(diff.shape, (size, size, 4))
        self.assertEqual(nrm.shape, (size, size, 4))
        # Row 0 passes straight through sub-grid A hex centers (y = 0) and vertical walls at x = (i + 0.5) / cols!
        row0 = diff[0, :, 2].astype(np.float32)  # blue channel
        cell_interior_b = float(row0[0])
        wall_px = int(round(0.5 / cols * size))
        vert_wall_b = float(row0[wall_px])
        self.assertGreater(vert_wall_b - cell_interior_b, 12.0, "Vertical hex walls missing (sawtooth zigzag regression!)")
        # Also verify diagonal walls are present (mid-row between A and B centers)
        diag_row = diff[size // 8, :, 2].astype(np.float32)
        self.assertGreater(float(diag_row.max() - diag_row.min()), 12.0)

        # 2. Verify `_compute_lscm_conformal_uvs` unwraps a curved hemisphere dome with near-1.0x anisotropy
        # and zero folded triangles (unlike cylindrical Z projection which stretches upper slopes 15-30x!).
        nu, nv = 14, 14
        us = np.linspace(-1.0, 1.0, nu)
        vs = np.linspace(-1.0, 1.0, nv)
        uu, vv = np.meshgrid(us, vs)
        rr2 = np.clip(uu * uu + vv * vv, 0.0, 1.6)
        dome_y = -np.sqrt(np.maximum(2.0 - rr2, 0.1))  # strong forward breast-like dome bulge
        V = np.stack([uu.ravel() * 10.0, dome_y.ravel() * 8.0, vv.ravel() * 10.0], axis=1).astype(np.float32)
        tris = []
        for j in range(nv - 1):
            for i in range(nu - 1):
                a = j * nu + i
                tris.append([a, a + 1, a + nu + 1])
                tris.append([a, a + nu + 1, a + nu])
        F = np.asarray(tris, dtype=np.int32)
        uv = _compute_lscm_conformal_uvs(V, F)
        self.assertIsNotNone(uv)
        assert uv is not None
        self.assertEqual(uv.shape, (len(V), 2))
        ua, ub, uc = uv[F[:, 0]], uv[F[:, 1]], uv[F[:, 2]]
        du1, du2 = ub - ua, uc - ua
        sarea = 0.5 * (du1[:, 0] * du2[:, 1] - du1[:, 1] * du2[:, 0])
        # Zero folded triangles (all same orientation)
        self.assertEqual(min(int((sarea > 0).sum()), int((sarea < 0).sum())), 0)
        # Measure median UV anisotropy across dome triangles
        aniso = []
        for i in range(len(F)):
            e1 = V[F[i, 1]] - V[F[i, 0]]
            e2 = V[F[i, 2]] - V[F[i, 0]]
            t1 = e1 / np.linalg.norm(e1)
            n = np.cross(e1, e2)
            n /= np.linalg.norm(n)
            t2 = np.cross(n, t1)
            P = np.array([[np.dot(e1, t1), np.dot(e2, t1)], [np.dot(e1, t2), np.dot(e2, t2)]])
            U = np.array([[du1[i, 0], du2[i, 0]], [du1[i, 1], du2[i, 1]]])
            sv = np.linalg.svd(U @ np.linalg.inv(P), compute_uv=False)
            aniso.append(float(sv[0] / sv[1]))
        self.assertLess(float(np.percentile(aniso, 95)), 1.25)

    def test_dxt5_dds_header_unpack_and_zap_sliderset_selection(self) -> None:
        import tempfile
        from skyrim_to_hd2.bodyslide import find_outfit_slidersets
        from skyrim_to_hd2.hd2_base_mod import _bucket_outfit_parts_smart
        from skyrim_to_hd2.materials import _read_uncompressed_dds_rgba

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            # 1. Non-DX10 DXT5 DDS header must cleanly return None (not raise struct ValueError!)
            dds_buf = bytearray(128)
            dds_buf[0:4] = b"DDS "
            struct.pack_into("<II", dds_buf, 12, 4, 4)
            struct.pack_into("<I4s5I", dds_buf, 80, 0x4, b"DXT5", 0, 0, 0, 0, 0)
            dds_p = tp / "test_dxt5.dds"
            dds_p.write_bytes(bytes(dds_buf))
            self.assertIsNone(_read_uncompressed_dds_rgba(dds_p))

            # 2. find_outfit_slidersets(..., preferred_zaps=["Hide Straps"]) picks Strap Zap variant
            sdir = tp / "CalienteTools" / "BodySlide" / "SliderSets"
            sdir.mkdir(parents=True)
            osp_xml = """<SliderSets>
  <SliderSet name="Test Jacket">
    <DataFolder>Test</DataFolder>
    <SourceFile>Jacket.nif</SourceFile>
    <OutputPath>meshes\\Test</OutputPath>
    <OutputFile>Jacket</OutputFile>
  </SliderSet>
  <SliderSet name="Test Jacket - Strap Zap">
    <DataFolder>Test</DataFolder>
    <SourceFile>Jacket.nif</SourceFile>
    <OutputPath>meshes\\Test</OutputPath>
    <OutputFile>Jacket</OutputFile>
    <Slider name="Hide Straps" zap="true" small="0" big="0" />
  </SliderSet>
</SliderSets>"""
            (sdir / "Test.osp").write_text(osp_xml, encoding="utf-8")
            plain = find_outfit_slidersets(tp)
            self.assertEqual(plain[0].name, "Test Jacket")
            zapped = find_outfit_slidersets(tp, preferred_zaps=["Hide Straps"])
            self.assertEqual(zapped[0].name, "Test Jacket - Strap Zap")

        # 3. _bucket_outfit_parts_smart keeps Jacket and Tail isolated when bucketing into 3 groups
        fake_parts = [
            ("Top_1", [], False),
            ("Pants_1", [], False),
            ("Jacket_1", [], False),
            ("Boots_1", [], True),
            ("Tail_1", [], False),
        ]
        slot_groups = [[{"unit_id": "0x1"}, {"unit_id": "0x2"}], [{"unit_id": "0x3"}, {"unit_id": "0x4"}], [{"unit_id": "0x5"}]]
        buckets = _bucket_outfit_parts_smart(fake_parts, slot_groups)
        self.assertEqual(len(buckets), 3)
        self.assertEqual([p[0] for p in buckets[0]], ["Jacket_1"])
        self.assertEqual([p[0] for p in buckets[2]], ["Tail_1"])
        self.assertEqual([p[0] for p in buckets[1]], ["Top_1", "Pants_1", "Boots_1"])

    def test_imagecodecs_dds_decoder_shapes_and_srgb_guard(self) -> None:
        import tempfile
        from skyrim_to_hd2 import materials as mat_mod

        if mat_mod._imagecodecs is None:
            self.skipTest("imagecodecs optional dependency not installed")

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            # 1. Synthetic ATI2 (BC5 2-channel) -> (H, W, 4) with [R, G, 0, 255]
            bc5_hdr = bytearray(128)
            bc5_hdr[0:4] = b"DDS "
            struct.pack_into("<IIIIII", bc5_hdr, 4, 124, 0x1007, 4, 4, 16, 0)
            struct.pack_into("<II4s5I", bc5_hdr, 76, 32, 0x4, b"ATI2", 0, 0, 0, 0, 0)
            bc5_p = tp / "test_bc5.dds"
            bc5_p.write_bytes(bytes(bc5_hdr) + b"\x80\x80" + b"\x00" * 14 + b"\x80\x80" + b"\x00" * 14)
            arr_bc5 = mat_mod._decode_dds_imagecodecs(bc5_p)
            self.assertIsNotNone(arr_bc5)
            self.assertEqual(arr_bc5.shape, (4, 4, 4))
            self.assertEqual(arr_bc5.dtype, np.uint8)
            self.assertEqual(arr_bc5[0, 0].tolist(), [128, 0, 0, 255])

            # 2. Synthetic BC4U (1-channel) -> (H, W, 4) with [R, R, R, 255]
            bc4_hdr = bytearray(128)
            bc4_hdr[0:4] = b"DDS "
            struct.pack_into("<IIIIII", bc4_hdr, 4, 124, 0x1007, 4, 4, 8, 0)
            struct.pack_into("<II4s5I", bc4_hdr, 76, 32, 0x4, b"BC4U", 0, 0, 0, 0, 0)
            bc4_p = tp / "test_bc4.dds"
            bc4_p.write_bytes(bytes(bc4_hdr) + b"\x40\x40" + b"\x00" * 6)
            arr_bc4 = mat_mod._decode_dds_imagecodecs(bc4_p)
            self.assertIsNotNone(arr_bc4)
            self.assertEqual(arr_bc4.shape, (4, 4, 4))
            self.assertTrue(np.array_equal(arr_bc4[:, :, 0], arr_bc4[:, :, 1]))
            self.assertTrue(np.array_equal(arr_bc4[:, :, 0], arr_bc4[:, :, 2]))
            self.assertTrue(np.all(arr_bc4[:, :, 3] == 255))

            # 3. linear=True + DXGI _SRGB must bypass imagecodecs fast-path so texconv/fallback handles sRGB->linear
            srgb_hdr = bytearray(148)
            srgb_hdr[0:4] = b"DDS "
            struct.pack_into("<IIIIII", srgb_hdr, 4, 124, 0x1007, 4, 4, 16, 0)
            struct.pack_into("<II4s5I", srgb_hdr, 76, 32, 0x4, b"DX10", 0, 0, 0, 0, 0)
            struct.pack_into("<IIIII", srgb_hdr, 128, 99, 3, 0, 1, 0)  # DXGI_FORMAT_BC7_UNORM_SRGB = 99
            srgb_p = tp / "test_srgb.dds"
            srgb_p.write_bytes(bytes(srgb_hdr) + b"\x00" * 16)
            dec = mat_mod.TextureDecoder(tp / "missing_texconv.exe", tp / "cache")
            called_ic = False
            orig_ic = mat_mod._decode_dds_imagecodecs
            try:
                def _spy(p: Path):
                    nonlocal called_ic
                    called_ic = True
                    return orig_ic(p)
                mat_mod._decode_dds_imagecodecs = _spy
                try:
                    arr_fb = dec.decode(srgb_p, linear=True)
                    self.assertEqual(arr_fb.shape, (4, 4, 4))
                except Exception:
                    pass
                self.assertFalse(called_ic)
            finally:
                mat_mod._decode_dds_imagecodecs = orig_ic

    def test_bethkit_bsa_and_esp_fallback_integration(self) -> None:
        import tempfile
        from skyrim_to_hd2 import mo2 as mo2_mod

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            # Non-existent or invalid BSA safely returns None
            bad_bsa = tp / "broken.bsa"
            bad_bsa.write_bytes(b"not a bsa")
            self.assertIsNone(mo2_mod.open_bsa_archive(bad_bsa))

    def test_bundled_bsa_extractor_and_hd2unit_standalone(self) -> None:
        import struct
        import tempfile
        from skyrim_to_hd2 import bsa_extractor, hd2unit, mo2 as mo2_mod

        # 1. Verify bundled hd2unit oct normal roundtrip works without external HD2ModManager/tools
        enc = hd2unit.encode_oct_normal(0.0, 0.0, 1.0)
        dx, dy, dz = hd2unit.decode_oct_normal(enc)
        self.assertAlmostEqual(dz, 1.0, places=2)
        self.assertAlmostEqual(dx * dx + dy * dy + dz * dz, 1.0, places=5)

        # 2. Verify bundled bsa_extractor opens and extracts a synthetic uncompressed BSA v105
        #    without bethkit or an external <mo2_root>/tools/bsa_extractor.py
        folder_name = b"meshes\\test"
        file_name = b"sample.nif"
        payload = b"Gamebryo File Format, Version 20.2.0.7\n"
        fhash = bsa_extractor._folder_hash(folder_name.decode("ascii"))
        nhash = bsa_extractor._file_hash(file_name.decode("ascii"))

        names_blob = file_name + b"\x00"
        folder_block = struct.pack("<B", len(folder_name) + 1) + folder_name + b"\x00"
        # Header (4 magic + 32 fields = 36) + folder_record (24) + folder_block + file_record (16) + names_blob
        data_offset = 36 + 24 + len(folder_block) + 16 + len(names_blob)
        bsa_bytes = bytearray()
        bsa_bytes += b"BSA\x00"
        bsa_bytes += struct.pack(
            "<8I",
            105,  # version
            36,   # folder offset
            0x3,  # archive_flags (dir names + file names, uncompressed default)
            1,    # folder_count
            1,    # file_count
            len(folder_block),
            len(names_blob),
            0,    # file_flags
        )
        bsa_bytes += struct.pack("<QIIQ", fhash, 1, 0, 36 + 24)
        bsa_bytes += folder_block
        bsa_bytes += struct.pack("<QII", nhash, len(payload), data_offset)
        bsa_bytes += names_blob
        bsa_bytes += payload

        with tempfile.TemporaryDirectory() as td:
            bsa_p = Path(td) / "test.bsa"
            bsa_p.write_bytes(bytes(bsa_bytes))
            orig_bk = mo2_mod._bethkit
            try:
                mo2_mod._bethkit = None
                with mo2_mod.open_bsa_archive(bsa_p) as arc:
                    self.assertIsNotNone(arc)
                    self.assertIn("meshes/test/sample.nif", arc)
                    self.assertEqual(arc.read("meshes/test/sample.nif"), payload)
            finally:
                mo2_mod._bethkit = orig_bk

    def test_moderngl_gpu_preview_matches_cpu(self) -> None:
        from skyrim_to_hd2 import preview as prev_mod

        if prev_mod._moderngl is None:
            self.skipTest("moderngl optional dependency not installed")

        verts = np.array([
            [-0.8, -0.5, -0.6], [0.8, -0.5, -0.6], [0.0, -0.5, 0.8],
            [-0.8, +0.5, -0.6], [0.8, +0.5, -0.6], [0.0, +0.5, 0.8],
        ], dtype=np.float64)
        tris = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
        cols = np.array([[220.0, 50.0, 40.0], [40.0, 80.0, 230.0]], dtype=np.float32)

        with prev_mod._ModernglSheetRenderer(verts, tris, cols, 160, 160) as ren:
            gpu_img = ren.render_panel("front", coord_mode="hd2", title="GPU")
        cpu_img = prev_mod._render_panel_cpu(verts, tris, cols, "front", 160, 160, coord_mode="hd2", title="GPU")
        diff = np.abs(np.array(gpu_img, dtype=np.int16) - np.array(cpu_img, dtype=np.int16))
        self.assertLessEqual(float(diff.mean()), 1.0)
        self.assertLess(float((diff.max(axis=2) > 2).mean()), 0.01)

    def test_libigl_cull_hidden_body_triangles_surface_exact(self) -> None:
        from skyrim_to_hd2 import body_cull as bc_mod
        from skyrim_to_hd2.nif_reader import NifShader, NifShape

        if bc_mod._igl is None:
            self.skipTest("libigl optional dependency not installed")

        # Coarse opaque cloth triangle covering body triangles far from any cloth vertex/centroid
        cloth_v = np.array([[-10.0, 0.2, -10.0], [10.0, 0.2, -10.0], [0.0, 0.2, 10.0]], dtype=np.float64)
        cloth_n = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float64), (3, 1))
        cloth_s = NifShape(
            name="OpaqueCloth", source_nif="c.nif", vertices=cloth_v, normals=cloth_n,
            uvs=np.zeros((3, 2)), triangles=np.array([[0, 2, 1]], dtype=np.int32),
            colors=None, bone_names=[], bone_indices=np.zeros((3, 4), dtype=np.int32),
            bone_weights=np.zeros((3, 4), dtype=np.float32), shader=NifShader(),
        )
        # Body patch at Z=[-5..-4] (well below z_max - 3.5 = 6.5 and near Y=0.0, covered by Y=0.2 cloth)
        body_v = np.array([
            [-0.5, 0.0, -5.0], [0.5, 0.0, -5.0], [0.0, 0.0, -4.0],
            [-0.5, 0.0, 10.0], [0.5, 0.0, 10.0], [0.0, 0.0, 11.0],
        ], dtype=np.float64)
        body_n = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float64), (6, 1))
        body_s = NifShape(
            name="CBBE", source_nif="b.nif", vertices=body_v, normals=body_n,
            uvs=np.zeros((6, 2)), triangles=np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32),
            colors=None, bone_names=[], bone_indices=np.zeros((6, 4), dtype=np.int32),
            bone_weights=np.zeros((6, 4), dtype=np.float32), shader=NifShader(shader_type=5, textures=["femalebody.dds"]),
        )
        culled_s, n_culled = bc_mod.cull_hidden_body_triangles(body_s, [cloth_s], margin=0.15)
        self.assertEqual(n_culled, 1)
        self.assertEqual(len(culled_s.triangles), 1)

    def test_libigl_surface_barycentric_skin_weight_locking(self) -> None:
        from scipy.spatial import cKDTree
        from skyrim_to_hd2 import hd2_base_ias_rig as ias_mod

        if ias_mod._igl is None:
            self.skipTest("libigl optional dependency not installed")

        chest_h = murmur32_hd2("chest")
        l_sh_h = murmur32_hd2("l_shoulder")
        skin_pts = np.array([
            [-0.12, 0.0, 1.40],
            [-0.22, 0.0, 1.40],
            [-0.17, 0.0, 1.50],
        ], dtype=np.float64)
        skin_tris = np.array([[0, 1, 2]], dtype=np.int64)
        skin_h = np.array([
            [chest_h, -1, -1, -1],
            [l_sh_h, -1, -1, -1],
            [chest_h, l_sh_h, -1, -1],
        ], dtype=np.int64)
        skin_w = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
        ], dtype=np.float64)

        # Garment vertex above midpoint between vertex 0 and vertex 1 (x=-0.17, z=1.40, y=-0.01)
        g_pts = np.array([[-0.17, -0.01, 1.40]], dtype=np.float64)
        g_nrm = np.array([[0.0, -1.0, 0.0]], dtype=np.float64)
        g_h = np.array([[l_sh_h, -1, -1, -1]], dtype=np.int64)
        g_w = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)

        out_h, out_w = ias_mod._lock_garment_armpit_weights_to_skin(
            g_pts, g_nrm, g_h, g_w, cKDTree(skin_pts), skin_h, skin_w,
            skin_pts=skin_pts, skin_tris=skin_tris,
        )
        ch_sum = float(np.sum(out_w[0][out_h[0] == chest_h]))
        sh_sum = float(np.sum(out_w[0][out_h[0] == l_sh_h]))
        self.assertAlmostEqual(ch_sum, 0.5, places=2)
        self.assertAlmostEqual(sh_sum, 0.5, places=2)


# ── Synthetic Stingray Unit builder for binary round-trip tests ───────────────

_SYN_NODES: list[tuple[str, tuple[float, float, float]]] = [
    ("root", (0.0, 0.0, 0.0)),
    ("hips", (0.0, 0.0, 1.05)),
    ("chest", (0.0, 0.0, 1.30)),
    ("l_clavicle", (-0.05, 0.0, 1.42)),
    ("l_shoulder", (-0.16, 0.0, 1.40)),
    ("l_elbow", (-0.45, 0.0, 1.38)),
    ("l_thigh", (-0.09, 0.0, 0.95)),
    ("l_knee", (-0.09, 0.0, 0.55)),
    ("l_foot", (-0.09, 0.0, 0.10)),
]

# (position, [(palette slot, weight), ...]) — slot == node index (identity remap).
_SYN_VERTS: list[tuple[tuple[float, float, float], list[tuple[int, float]]]] = [
    ((-0.12, 0.0, 1.40), [(4, 1.0)]),  # 100% l_shoulder, medial -> should hand off to clavicle
    ((-0.10, 0.0, 1.41), [(4, 1.0)]),
    ((-0.08, 0.0, 1.39), [(4, 1.0)]),
    ((-0.09, 0.0, 0.56), [(6, 0.5), (7, 0.5)]),  # thigh/knee band
    ((-0.09, 0.0, 0.54), [(6, 0.5), (7, 0.5)]),
    ((0.0, 0.0, 1.30), [(2, 1.0)]),  # far from the shoulder pivot -> untouched
    ((0.0, 0.05, 1.25), [(2, 1.0)]),
    ((-0.09, 0.0, 0.20), [(8, 1.0)]),
]


def _make_synthetic_unit(
    *,
    bw_fmt: int = 35,
    bi_fmt: int = 28,
    remap_len: int | None = None,
) -> tuple["PatchEntryPayload", dict[str, int]]:
    """Build a minimal but structurally valid Stingray Unit (Stream#0 only).

    Component order is POSITION(12B) / NORMAL(4B) / BONE_WEIGHT / BONE_INDEX, mirroring the
    real fmt-29 donor Units where a too-wide weight write would run into the bone indices.
    """
    from skyrim_to_hd2.ias_exporter import TYPE_UNIT, PatchEntryPayload

    bw_size = {35: 8, 3: 16, 29: 4}[bw_fmt]
    bi_size = {28: 4, 24: 16}[bi_fmt]
    pos_off, nrm_off = 0, 12
    bw_off = nrm_off + 4
    bi_off = bw_off + bw_size
    stride = bi_off + bi_size
    n_v = len(_SYN_VERTS)
    n_nodes = len(_SYN_NODES)

    # ── vertex + index buffers ────────────────────────────────────────────────
    vbuf = np.zeros((n_v, stride), dtype=np.uint8)
    for vi, (pos, wts) in enumerate(_SYN_VERTS):
        vbuf[vi, pos_off : pos_off + 12] = np.asarray(pos, dtype=np.float32).view(np.uint8)
        vbuf[vi, nrm_off : nrm_off + 4] = np.array([512 | (512 << 10)], dtype=np.uint32).view(np.uint8)
        bw = np.zeros((1, 4), dtype=np.float16 if bw_fmt == 35 else np.float32)
        bi = np.zeros((1, 4), dtype=np.uint8 if bi_fmt == 28 else np.uint32)
        for slot, w in enumerate([x[1] for x in wts]):
            bw[0, slot] = w
            bi[0, slot] = wts[slot][0]
        if bw_fmt == 29:
            # 4x u8 normalized, as emitted by some third-party donor mods
            packed = np.zeros((1, 4), dtype=np.uint8)
            for slot, w in enumerate([x[1] for x in wts]):
                packed[0, slot] = int(round(w * 255.0))
            vbuf[vi, bw_off : bw_off + bw_size] = packed.view(np.uint8)
        else:
            vbuf[vi, bw_off : bw_off + bw_size] = bw.view(np.uint8)
        vbuf[vi, bi_off : bi_off + bi_size] = bi.view(np.uint8)

    tris = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint16)
    ibuf = tris.reshape(-1).astype(np.uint16).tobytes()

    gpu = bytearray()
    gpu += vbuf.tobytes()
    while len(gpu) % 4:
        gpu.append(0)
    i_off = len(gpu)
    gpu += ibuf
    gpu += b"\x00" * max(0, 2048 - len(gpu))  # `_decode_unit` ignores Units with tiny gpu blobs

    # ── TransformInfo block ───────────────────────────────────────────────────
    t_off = 0x100
    t_buf = bytearray(16 + n_nodes * 136)
    struct.pack_into("<4I", t_buf, 0, n_nodes, 0, 0, 0)
    loc_off = 16
    mat_off = loc_off + n_nodes * 64
    ent_off = mat_off + n_nodes * 64
    hsh_off = ent_off + n_nodes * 4
    for i, (name, pos) in enumerate(_SYN_NODES):
        struct.pack_into("<9f3f3ff", t_buf, loc_off + i * 64, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0)
        world = np.eye(4, dtype=np.float64)
        world[3, :3] = pos  # bone head position (row-vector convention)
        struct.pack_into("<16f", t_buf, mat_off + i * 64, *world.reshape(-1).tolist())
        struct.pack_into("<HH", t_buf, ent_off + i * 4, 0 if i == 0 else 1, 0)
        struct.pack_into("<I", t_buf, hsh_off + i * 4, murmur32_hd2(name))

    # ── BoneInfo block (one LOD record, identity remap) ───────────────────────
    nb = n_nodes
    rm_len = nb if remap_len is None else remap_len
    mat_o, ri_o = 16, 16 + nb * 64
    rm_o = ri_o + nb * 4
    rm_tbl_sz = 4 + 8 + rm_len * 4
    rec = bytearray(rm_o + rm_tbl_sz)
    struct.pack_into("<4I", rec, 0, nb, mat_o, ri_o, rm_o)
    for k in range(nb):
        struct.pack_into("<16f", rec, mat_o + k * 64, *np.eye(4, dtype=np.float64).reshape(-1).tolist())
        struct.pack_into("<I", rec, ri_o + k * 4, k)
    struct.pack_into("<I", rec, rm_o, 1)
    struct.pack_into("<II", rec, rm_o + 4, 12, rm_len)
    for k in range(rm_len):
        struct.pack_into("<I", rec, rm_o + 12 + k * 4, k % nb)
    bi_block = bytearray(struct.pack("<I", 1) + struct.pack("<I", 8) + bytes(rec))

    # ── StreamInfo (Stream#0) ─────────────────────────────────────────────────
    st_off = t_off + len(t_buf) + len(bi_block)
    st_buf = bytearray(16 + 432)
    struct.pack_into("<II", st_buf, 0, 1, 16)
    st0 = 16
    comps = [
        (0, 2, 0),  # POSITION  12B float3
        (1, 30, 0),  # NORMAL     4B oct
        (7, bw_fmt, 0),  # BONE_WEIGHT
        (6, bi_fmt, 0),  # BONE_INDEX
    ]
    for ci, (kind, fmt, cidx) in enumerate(comps):
        struct.pack_into("<IIIQ", st_buf, st0 + 8 + 20 * ci, kind, fmt, cidx, 0)
    struct.pack_into("<Q", st_buf, st0 + 328, len(comps))
    struct.pack_into("<II", st_buf, st0 + 352, n_v, stride)
    struct.pack_into("<II", st_buf, st0 + 392, len(tris) * 3, 0)
    struct.pack_into("<IIII", st_buf, st0 + 416, 0, len(vbuf), i_off, len(ibuf))

    # ── MeshInfo block (one mesh, one section) ────────────────────────────────
    m_off = st_off + len(st_buf)
    m_buf = bytearray(8 + 160)
    struct.pack_into("<II", m_buf, 0, 1, 8)
    m_at = 8
    struct.pack_into("<I", m_buf, m_at + 48, 0)  # TransformInfo index (mesh world = identity)
    struct.pack_into("<i", m_buf, m_at + 56, 0)  # LOD index
    struct.pack_into("<I", m_buf, m_at + 60, 0)  # Stream index
    struct.pack_into("<II", m_buf, m_at + 120, 1, 128)
    struct.pack_into("<6I", m_buf, m_at + 128, 0, 0, n_v, 0, len(tris) * 3, 0)

    toc = bytearray(m_off + len(m_buf))
    toc[t_off : t_off + len(t_buf)] = t_buf
    toc[t_off + len(t_buf) : t_off + len(t_buf) + len(bi_block)] = bi_block
    toc[st_off : st_off + len(st_buf)] = st_buf
    toc[m_off:] = m_buf
    struct.pack_into("<I", toc, 0x2C, 10800438)
    struct.pack_into("<I", toc, 0x34, t_off)
    struct.pack_into("<I", toc, 0x58, t_off + len(t_buf))
    struct.pack_into("<I", toc, 0x5C, st_off)
    struct.pack_into("<I", toc, 0x64, m_off)

    ent = PatchEntryPayload(file_id=0x1234, type_id=TYPE_UNIT, toc_data=bytes(toc), gpu_data=bytes(gpu))
    return ent, {
        "stride": stride,
        "bw_off": bw_off,
        "bi_off": bi_off,
        "bw_size": bw_size,
        "bi_size": bi_size,
        "n_v": n_v,
    }


class TestUnitBinaryRoundTrip(unittest.TestCase):
    """Guards the `joint_reweight` decode/encode path against silent vertex-buffer corruption."""

    def test_decode_rejects_unsupported_weight_format(self) -> None:
        from skyrim_to_hd2.joint_reweight import _decode_unit, apply_native_joint_weights

        ent, _layout = _make_synthetic_unit(bw_fmt=29)
        self.assertIsNone(
            _decode_unit(ent),
            "fmt 29 (vec4_1010102) weights must be rejected, not mis-decoded as half4",
        )

        out, logs = apply_native_joint_weights({f"0x{ent.file_id:016x}": ent}, shoulder_fix=True, knee_blend=True)
        self.assertEqual(out[f"0x{ent.file_id:016x}"].gpu_data, ent.gpu_data, "unsupported Unit must stay byte-identical")
        self.assertEqual(logs, [])

    def test_decode_rejects_unknown_component_format(self) -> None:
        from skyrim_to_hd2.joint_reweight import _decode_unit

        ent, _layout = _make_synthetic_unit()
        toc = bytearray(ent.toc_data)
        st_off = struct.unpack_from("<I", toc, 0x5C)[0]
        st0 = st_off + struct.unpack_from("<I", toc, st_off + 4)[0]
        struct.pack_into("<I", toc, st0 + 8 + 20 * 1 + 4, 77)  # unknown NORMAL format
        bad = type(ent)(file_id=ent.file_id, type_id=ent.type_id, toc_data=bytes(toc), gpu_data=ent.gpu_data)
        self.assertIsNone(_decode_unit(bad))

    def test_native_joint_weights_roundtrip_preserves_neighbour_components(self) -> None:
        from skyrim_to_hd2.joint_reweight import _decode_unit, apply_native_joint_weights

        ent, layout = _make_synthetic_unit(bw_fmt=35, bi_fmt=28)
        before = _decode_unit(ent)
        self.assertIsNotNone(before)
        self.assertEqual(before.streams[0].bw_fmt, 35)

        key = f"0x{ent.file_id:016x}"
        out, logs = apply_native_joint_weights({key: ent}, shoulder_fix=True, knee_blend=True)
        after_gpu = out[key].gpu_data
        self.assertEqual(len(after_gpu), len(ent.gpu_data), "vertex buffer length must not change")
        self.assertTrue(logs, "reweight should have run")

        n_v, stride = layout["n_v"], layout["stride"]
        bw0, bws = layout["bw_off"], layout["bw_size"]
        bi0, bis = layout["bi_off"], layout["bi_size"]
        vb_before = np.frombuffer(ent.gpu_data[: n_v * stride], dtype=np.uint8).reshape(n_v, stride)
        vb_after = np.frombuffer(after_gpu[: n_v * stride], dtype=np.uint8).reshape(n_v, stride)

        touched = np.zeros(stride, dtype=bool)
        touched[bw0 : bw0 + bws] = True
        touched[bi0 : bi0 + bis] = True
        untouched = ~touched
        self.assertTrue(
            np.array_equal(vb_before[:, untouched], vb_after[:, untouched]),
            "positions/normals must not be clobbered by the weight write-back",
        )

        bw_after = vb_after[:, bw0 : bw0 + bws].copy().view(np.float16).reshape(n_v, 4).astype(np.float64)
        bi_after = vb_after[:, bi0 : bi0 + bis].copy().astype(np.int32)
        # Every written bone index must address a real palette slot (no uint8 wraparound).
        self.assertTrue(np.all(bi_after >= 0) and np.all(bi_after < len(_SYN_NODES)), bi_after.tolist())
        # Active vertices must still be normalised and finite.
        active = bw_after.sum(axis=1) > 1e-6
        self.assertTrue(active.any(), "at least one vertex should have been reweighted")
        self.assertTrue(np.all(np.isfinite(bw_after[active])))
        self.assertTrue(np.allclose(bw_after[active].sum(axis=1), 1.0, atol=2e-3))

        # Vertex 0 started at 100% l_shoulder (slot 4) and must hand part of it to l_clavicle (slot 3).
        per_slot = dict(zip(bi_after[0].tolist(), bw_after[0].tolist()))
        self.assertLess(per_slot.get(4, 0.0), 0.90, "shoulder weight must be relieved")
        self.assertGreater(per_slot.get(3, 0.0), 0.10, "clavicle must receive the relieved weight")

    def test_palette_above_256_bones_is_rejected(self) -> None:
        from skyrim_to_hd2.joint_reweight import _decode_unit

        # A 300-entry remap table cannot be addressed by the 1-byte `fmt 28` bone indices.
        ent, _layout = _make_synthetic_unit(remap_len=300)
        self.assertIsNone(_decode_unit(ent), "a >256-bone palette must be skipped, not wrapped")

        # The same Unit with an addressable palette still decodes, so the guard is not blanket.
        ok_ent, _ok_layout = _make_synthetic_unit()
        self.assertIsNotNone(_decode_unit(ok_ent))


class TestBootSoleAndHeelFollowRegressions(unittest.TestCase):
    def test_forefoot_sole_roll_estimation_and_symmetric_leveling(self) -> None:
        from skyrim_to_hd2.blender_worker import (
            REG_L_LEG,
            REG_R_LEG,
            _align_boot_coaxially_to_hd2_legs,
            _estimate_forefoot_sole_roll_deg,
            _rot_y,
        )

        # Build synthetic mirrored left/right ankle boots tilted inward by 3.6 deg (+3.6 on R, -3.6 on L)
        xs = np.linspace(-0.04, 0.04, 12)
        ys = np.linspace(-0.08, 0.14, 14)
        gx, gy = np.meshgrid(xs, ys)
        sole_local = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)
        # Add ankle ring at z=0.14..0.18
        ang = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
        ank_ring = np.stack([0.04 * np.cos(ang), 0.04 * np.sin(ang), np.full_like(ang, 0.15)], axis=1)
        boot_base = np.vstack([sole_local, ank_ring])

        # Tilt right boot (+X) inward (medial edge lower => dz/dx > 0 => roll = +3.6 deg)
        # and left boot (-X) mirrored (dz/dx < 0 => roll = -3.6 deg), then shift up by +0.03 m
        R_in_r = _rot_y(np.radians(-3.6))
        R_in_l = _rot_y(np.radians(+3.6))
        boot_r = boot_base @ R_in_r.T + np.array([+0.12, 0.0, 0.03])
        boot_l = boot_base @ R_in_l.T + np.array([-0.12, 0.0, 0.03])
        boot_v = np.vstack([boot_l, boot_r]).astype(np.float32)

        # Embedded feetShape shifted in Y by -0.02 relative to HD2 leg, plus same +0.03 Z offset
        rf_r = ank_ring @ R_in_r.T + np.array([+0.12, -0.02, 0.03])
        rf_l = ank_ring @ R_in_l.T + np.array([-0.12, -0.02, 0.03])
        rf_v = np.vstack([rf_l, rf_r]).astype(np.float32)

        # Target HD2 legs standing on z_floor = 0.0 at x = +-0.13, y = +0.01
        zs_leg = np.linspace(0.0, 0.30, 40)
        leg_l = np.stack([np.full_like(zs_leg, -0.13), np.full_like(zs_leg, 0.01), zs_leg], axis=1)
        leg_r = np.stack([np.full_like(zs_leg, +0.13), np.full_like(zs_leg, 0.01), zs_leg], axis=1)
        hd2_v = np.vstack([leg_l, leg_r]).astype(np.float32)
        hd2_regs = np.array([REG_L_LEG] * len(leg_l) + [REG_R_LEG] * len(leg_r), dtype=np.int32)

        roll_l_before = _estimate_forefoot_sole_roll_deg(boot_l)
        roll_r_before = _estimate_forefoot_sole_roll_deg(boot_r)
        self.assertIsNotNone(roll_l_before)
        self.assertIsNotNone(roll_r_before)
        self.assertAlmostEqual(roll_l_before, -3.6, delta=0.35)
        self.assertAlmostEqual(roll_r_before, +3.6, delta=0.35)

        logs: list[str] = []
        aligned_b, aligned_rf = _align_boot_coaxially_to_hd2_legs(boot_v, rf_v, hd2_v, hd2_regs, logs=logs)
        self.assertTrue(any("sole-level:" in ln for ln in logs))
        self.assertIsNotNone(aligned_rf)

        # After leveling, both soles must sit within +-0.4 deg of horizontal on z_floor=0.0
        roll_l_after = _estimate_forefoot_sole_roll_deg(aligned_b[aligned_b[:, 0] < 0.0])
        roll_r_after = _estimate_forefoot_sole_roll_deg(aligned_b[aligned_b[:, 0] >= 0.0])
        self.assertIsNotNone(roll_l_after)
        self.assertIsNotNone(roll_r_after)
        self.assertLess(abs(roll_l_after), 0.4)
        self.assertLess(abs(roll_r_after), 0.4)
        self.assertAlmostEqual(float(aligned_b[:, 2].min()), 0.0, places=4)

        # Fallback ankle-boot branch MUST also shift feetShape in Z and align feetShape ankle XY onto HD2 leg!
        rf_l_out = aligned_rf[aligned_rf[:, 0] < 0.0]
        rf_r_out = aligned_rf[aligned_rf[:, 0] >= 0.0]
        self.assertAlmostEqual(float(rf_l_out[:, 0].mean()), -0.13, delta=0.005)
        self.assertAlmostEqual(float(rf_r_out[:, 0].mean()), +0.13, delta=0.005)
        self.assertAlmostEqual(float(rf_l_out[:, 1].mean()), +0.01, delta=0.005)
        self.assertAlmostEqual(float(rf_r_out[:, 1].mean()), +0.01, delta=0.005)
        self.assertAlmostEqual(float(rf_r_out[:, 2].mean()), 0.15, delta=0.010)

        # Flat soles (< 2.0 deg), even with curved upward outer toe sidewalls, must NOT trigger sole leveling
        flat_l = boot_base + np.array([-0.12, 0.0, 0.0])
        flat_r = boot_base + np.array([+0.12, 0.0, 0.0])
        # Add upward-beveled outer lateral toe sidewall (simulating combat boot bevel that previously caused false 6 deg roll)
        bevel_y = np.linspace(0.06, 0.14, 10)
        bevel_r = np.stack([np.full_like(bevel_y, +0.12 + 0.042), bevel_y, np.full_like(bevel_y, 0.018)], axis=1)
        bevel_l = np.stack([np.full_like(bevel_y, -0.12 - 0.042), bevel_y, np.full_like(bevel_y, 0.018)], axis=1)
        logs_flat: list[str] = []
        _align_boot_coaxially_to_hd2_legs(
            np.vstack([flat_l, bevel_l, flat_r, bevel_r]).astype(np.float32),
            None,
            hd2_v,
            hd2_regs,
            logs=logs_flat,
        )
        self.assertTrue(any("sole-probe:" in ln for ln in logs_flat))
        self.assertFalse(any("sole-level:" in ln for ln in logs_flat))

        # Mirrored out-toeing yaw (+-8 deg) relative to straight HD2 bare feet must align onto HD2 foot axis
        from skyrim_to_hd2.blender_worker import _estimate_foot_yaw_deg, _rot_z

        R_yaw_r = _rot_z(np.radians(-8.0))  # toe (+Y) points +X outward (yaw = +8 deg)
        R_yaw_l = _rot_z(np.radians(+8.0))  # toe (+Y) points -X outward (yaw = -8 deg)
        yaw_boot_r = boot_base @ R_yaw_r.T + np.array([+0.12, 0.0, 0.0])
        yaw_boot_l = boot_base @ R_yaw_l.T + np.array([-0.12, 0.0, 0.0])
        # Build HD2 legs with straight forward-pointing feet (0 deg yaw)
        ys_foot = np.linspace(-0.04, 0.14, 30)
        foot_l = np.stack([np.full_like(ys_foot, -0.13), ys_foot, np.full_like(ys_foot, 0.01)], axis=1)
        foot_r = np.stack([np.full_like(ys_foot, +0.13), ys_foot, np.full_like(ys_foot, 0.01)], axis=1)
        hd2_v_yaw = np.vstack([leg_l, foot_l, leg_r, foot_r]).astype(np.float32)
        hd2_regs_yaw = np.array(
            [REG_L_LEG] * (len(leg_l) + len(foot_l)) + [REG_R_LEG] * (len(leg_r) + len(foot_r)),
            dtype=np.int32,
        )
        logs_yaw: list[str] = []
        aligned_yaw, _ = _align_boot_coaxially_to_hd2_legs(
            np.vstack([yaw_boot_l, yaw_boot_r]).astype(np.float32),
            None,
            hd2_v_yaw,
            hd2_regs_yaw,
            logs=logs_yaw,
        )
        self.assertTrue(any("yaw-level:" in ln for ln in logs_yaw))
        yaw_l_after = _estimate_foot_yaw_deg(aligned_yaw[aligned_yaw[:, 0] < 0.0], z_band_m=0.10)
        yaw_r_after = _estimate_foot_yaw_deg(aligned_yaw[aligned_yaw[:, 0] >= 0.0], z_band_m=0.10)
        self.assertIsNotNone(yaw_l_after)
        self.assertIsNotNone(yaw_r_after)
        self.assertLess(abs(yaw_l_after), 0.6)
        self.assertLess(abs(yaw_r_after), 0.6)

    def test_back_wing_detection_and_rigid_surface_seating(self) -> None:
        from types import SimpleNamespace
        from skyrim_to_hd2.blender_worker import _seat_back_wing_attachments
        from skyrim_to_hd2.hd2_base_mod import _extract_shape_head_and_phys_hints

        empty_skel = SimpleNamespace(world_mats={}, parent_names={})
        dummy_v = np.zeros((4, 3), dtype=np.float32)

        wing_sh = SimpleNamespace(name="wing.me", vertices=dummy_v, bone_names=[], bone_indices=None, bone_weights=None)
        _, _, pt_wing = _extract_shape_head_and_phys_hints(wing_sh, empty_skel, {})
        self.assertTrue(np.all(pt_wing == 8))

        # Word boundary prevents false matches on "flowing" / "swing"
        false_sh = SimpleNamespace(
            name="flowing_swing_dress", vertices=dummy_v, bone_names=[], bone_indices=None, bone_weights=None
        )
        _, _, pt_false = _extract_shape_head_and_phys_hints(false_sh, empty_skel, {})
        self.assertTrue(np.all(pt_false == 0))

        # Build synthetic HD2 rear buttocks surface at y = -0.10, x in [-0.16, +0.16], z in [0.85, 1.08]
        bx, bz = np.meshgrid(np.linspace(-0.16, 0.16, 17), np.linspace(0.85, 1.08, 13))
        hd2_v = np.stack([bx.ravel(), np.full(bx.size, -0.10), bz.ravel()], axis=1).astype(np.float32)
        hd2_n = np.tile(np.array([[0.0, -1.0, 0.0]], dtype=np.float32), (len(hd2_v), 1))

        # Build symmetric L/R mechanical wings floating 90 mm behind the butt (front mount at y = -0.19)
        wx, wz = np.meshgrid(np.linspace(0.08, 0.36, 10), np.linspace(0.90, 1.12, 8))
        wy_r = -0.19 - 0.35 * (wx - 0.08)
        wing_r = np.stack([wx.ravel(), wy_r.ravel(), wz.ravel()], axis=1)
        wing_l = np.stack([-wx.ravel(), wy_r.ravel(), wz.ravel()], axis=1)
        wings_v = np.vstack([wing_l, wing_r]).astype(np.float32)
        pt = np.full(len(wings_v), 8, dtype=np.int32)

        logs: list[str] = []
        seated_v = _seat_back_wing_attachments(wings_v, pt, hd2_v, hd2_n, logs=logs)
        self.assertTrue(any("wing-seat:" in ln for ln in logs))
        # Rigid translation only: X and Z unchanged, uniform +Y shift across all wing vertices
        np.testing.assert_allclose(seated_v[:, [0, 2]], wings_v[:, [0, 2]], atol=1e-6)
        dy_all = seated_v[:, 1] - wings_v[:, 1]
        self.assertLess(float(dy_all.max() - dy_all.min()), 1e-5)
        # Front-inner mount sits flush against y=-0.10 (around y=-0.101, zero 90 mm air gap!)
        self.assertAlmostEqual(float(seated_v[:, 1].max()), -0.101, delta=0.005)

    def test_eval_foot_pose_field_keeps_ankle_welded_and_tapers_collar(self) -> None:
        from skyrim_to_hd2.blender_worker import _classify_closed_toe_ratios, _eval_foot_pose_field, _rot_x

        A_cur = np.array([-0.12, 0.0, 0.115], dtype=np.float64)
        B_cur = np.array([-0.12, 0.10, 0.025], dtype=np.float64)
        R_p = _rot_x(-0.45)
        R_d = _rot_x(+0.405)
        B_arch = (B_cur - A_cur) @ R_p.T + A_cur
        params = {
            "A_cur": A_cur,
            "B_cur": B_cur,
            "B_arch": B_arch,
            "R_plantar": R_p,
            "R_dorsi": R_d,
            "delta_foot": np.array([0.002, 0.032, 0.025], dtype=np.float64),
            "delta_calf": np.array([0.001, 0.003, 0.012], dtype=np.float64),
            "calf_lo": 0.11,
            "calf_hi": 0.22,
            "collar_taper_z0": float(A_cur[2]) + 0.008,
            "collar_taper_span": 0.055,
        }

        # Skin and tights vertices at ankle collar (z=0.19) with residual wf_s=0.6 must NOT inherit
        # toe-box delta_foot[1]=+32 mm, and tights offset by 3.2 mm in Y must preserve that exact offset!
        skin_pts = np.array([[-0.12, 0.030, 0.190], [-0.12, 0.110, 0.030]], dtype=np.float64)
        tights_pts = skin_pts + np.array([[0.0, 0.0032, 0.0], [0.0, 0.0032, 0.0]], dtype=np.float64)
        wf = np.array([0.60, 1.00], dtype=np.float64)
        wb = np.array([0.00, 0.90], dtype=np.float64)

        skin_out = _eval_foot_pose_field(skin_pts, wf, wb, params)
        tights_out = _eval_foot_pose_field(tights_pts, wf, wb, params)

        # At boot collar (row 0, z=0.19): toe-box +32 mm shift is fully tapered out (< 4 mm shift!)
        self.assertLess(abs(float(skin_out[0, 1] - skin_pts[0, 1])), 0.004)
        # Skin and tights keep exact 3.2 mm clearance (0.00 mm relative drift!)
        self.assertAlmostEqual(float(tights_out[0, 1] - skin_out[0, 1]), 0.0032, places=6)
        # At forefoot toe box (row 1, z=0.03): full dual-hinge + delta_foot pose applies
        # (plantarflexion _rot_x(-0.45) pitches forefoot down & arcs Y back before +delta_foot shifts it)
        skin_no_delta = _eval_foot_pose_field(
            skin_pts, wf, wb, {**params, "delta_foot": np.zeros(3, dtype=np.float64)}
        )
        np.testing.assert_allclose(skin_out[1] - skin_no_delta[1], params["delta_foot"], atol=1e-6)
        self.assertLess(float(skin_no_delta[1, 2] - skin_pts[1, 2]), -0.030)

        # Closed-toe raycast classifier cleanly separates closed boots from open peep-toes
        self.assertTrue(_classify_closed_toe_ratios(1.0, 0.8, 1.0))
        self.assertTrue(_classify_closed_toe_ratios(0.6, 0.6, 0.2))
        self.assertFalse(_classify_closed_toe_ratios(0.2, 0.8, 0.8))  # peep-toe open front
        self.assertFalse(_classify_closed_toe_ratios(0.0, 0.0, 0.4))  # open sandal

        # _build_side_floor_profile must NEVER let a forefoot overhang/ceiling hit at z=0.09 m flood-fill
        # the forefoot floor grid (which would otherwise lift tights/feet out through the vamp!)
        from types import SimpleNamespace
        from skyrim_to_hd2 import blender_worker as bw

        class _FakeBootBvh:
            def ray_cast(self, origin, _direction, _dist):
                y = float(origin.y)
                # Arch underside at y in [0.00, 0.05] -> z=0.055; forefoot sole at y in [0.06, 0.14] -> z=0.004;
                # decorative downward-facing buckle/overhang near front toe tip y > 0.145 -> z=0.090!
                if y < 0.05:
                    return SimpleNamespace(z=0.055), None, 0, 0.105
                if y <= 0.14:
                    return SimpleNamespace(z=0.004), None, 0, 0.054
                return SimpleNamespace(z=0.090), None, 0, 0.140

        fake_fn = np.array([[0.0, 0.0, -1.0]], dtype=np.float64)
        fake_pts = np.array([[0.12, 0.00, 0.0], [0.12, 0.16, 0.0]], dtype=np.float64)
        orig_mu = bw.mathutils
        try:
            if bw.mathutils is None:
                bw.mathutils = SimpleNamespace(Vector=lambda t: SimpleNamespace(x=t[0], y=t[1], z=t[2]))
            yg, zg = bw._build_side_floor_profile(_FakeBootBvh(), fake_fn, fake_pts, 0.0, 0.12, 0.0)
        finally:
            bw.mathutils = orig_mu
        fore_mask = yg >= 0.095
        self.assertLess(float(zg[fore_mask].max()), 0.030)
        rear_mask = yg <= 0.04
        self.assertGreater(float(zg[rear_mask].min()), 0.055)

        # Curved combat-boot rocker sole (toe lifts +38 mm above heel lug) MUST be tracked cleanly
        # so bare toes never sink below the rocker sole!
        class _FakeRockerBootBvh:
            def ray_cast(self, origin, _direction, _dist):
                y = float(origin.y)
                if y < 0.08:
                    return SimpleNamespace(z=0.004), None, 0, 0.054
                if y <= 0.16:
                    return SimpleNamespace(z=0.038), None, 0, 0.088
                return None, None, None, None

        orig_mu2 = bw.mathutils
        try:
            if bw.mathutils is None:
                bw.mathutils = SimpleNamespace(Vector=lambda t: SimpleNamespace(x=t[0], y=t[1], z=t[2]))
            yg_r, zg_r = bw._build_side_floor_profile(_FakeRockerBootBvh(), fake_fn, fake_pts, 0.0, 0.12, 0.0)
        finally:
            bw.mathutils = orig_mu2
        rocker_tip = yg_r >= 0.11
        self.assertGreater(float(zg_r[rocker_tip].min()), 0.040)


if __name__ == "__main__":
    unittest.main()
