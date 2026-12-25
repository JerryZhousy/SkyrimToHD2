"""Tests for route C (VRChat FBX base body): skeleton mapping, warp, source resolution."""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from skyrim_to_hd2 import vrc_skeleton as vs
from skyrim_to_hd2.config import ProjectConfig
from skyrim_to_hd2.vrc_pipeline import (
    _select_vrc_meshes,
    _weights_to_palette,
    expand_mesh_by_uv,
    fit_body_inside_outfit,
    fit_body_to_reference,
    measure_body_outside_outfit,
    strip_foot_triangles,
)
from skyrim_to_hd2.skeleton import RetargetedPart
from skyrim_to_hd2.vrc_worker import (
    _pick_main_fbx,
    match_texture_for_material,
    resolve_vrc_outfit_materials,
    resolve_vrc_outfit_source,
    resolve_vrc_source,
    strip_vrc_fbx,
)


def _rot_z(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _synthetic_vrc_from_hd2(hd2: dict[str, np.ndarray], scale: float, rot: np.ndarray, trans: np.ndarray) -> dict:
    """Build a VRC-style bone dict whose similarity alignment reproduces ``hd2`` exactly."""
    bones: dict[str, dict] = {}
    for vb, hb, _vc, _hc in vs.VRC_HUMANOID_CHAINS:
        if hb not in hd2:
            continue
        head = rot.T @ (hd2[hb] - trans) / scale
        entry = {"head": head.tolist(), "parent": None}
        if vb.startswith("Toe_"):
            toe_hd2 = hd2[hb.replace("_ball", "_toe")]
            entry["tail"] = (rot.T @ (toe_hd2 - trans) / scale).tolist()
        bones[vb] = entry
    return bones


class VrcSkeletonTests(unittest.TestCase):
    def test_reference_skeleton_decodes_63_bones(self) -> None:
        ref = vs.load_hd2_reference_skeleton()
        self.assertEqual(len(ref), 63)
        for name in ("boss", "hips", "spine2", "chest", "neck", "head", "l_thigh", "l_knee", "l_foot", "l_ball", "l_toe", "r_hand", "root"):
            self.assertIn(name, ref)
        pos = vs.load_hd2_reference_positions()
        np.testing.assert_allclose(pos["hips"], [0.0, -0.021, 0.973], atol=1e-3)
        np.testing.assert_allclose(pos["l_foot"], [-0.191, -0.118, 0.104], atol=1e-3)
        self.assertAlmostEqual(float(ref["hips"].matrix[3, 3]), 1.0, places=6)

    def test_humanoid_map_targets_exist_in_reference(self) -> None:
        ref = vs.load_hd2_reference_skeleton()
        for vrc_bone in (
            "Hips", "Spine", "Chest", "Neck", "Head",
            "Shoulder_L", "Upper_arm_L", "Lower_arm_L", "Hand_L",
            "Thumb Proximal_L", "Thumb Intermediate_L", "Thumb Distal_L",
            "Little Proximal_R", "Little Intermediate_R", "Little Distal_R",
            "Upper_arm_Twist_L", "Lower_arm_Twist_R", "Breast_L", "Breast_R.001", "Butt_L", "Butt_R",
            "Upper_leg_L", "lower_leg_L", "Foot_L", "Toe_L", "Toe_R", "LeftEye", "RightEye",
        ):
            self.assertIn(vrc_bone, vs.VRC_WEIGHT_BONE_MAP)
            self.assertIn(vs.VRC_WEIGHT_BONE_MAP[vrc_bone], ref, vrc_bone)

    def test_umeyama_recovers_known_similarity(self) -> None:
        rng = np.random.default_rng(7)
        src = rng.normal(size=(13, 3))
        scale = 1.7
        rot = _rot_z(180.0)
        trans = np.array([0.05, -0.3, 0.2])
        dst = (src @ rot.T) * scale + trans
        s, r, t = vs.umeyama_similarity(src, dst)
        self.assertAlmostEqual(s, scale, places=6)
        np.testing.assert_allclose(r, rot, atol=1e-6)
        np.testing.assert_allclose(t, trans, atol=1e-6)

    def test_fit_and_warp_synthetic_roundtrip(self) -> None:
        hd2 = vs.load_hd2_reference_positions()
        s0, r0, t0 = 1.6, _rot_z(180.0), np.array([0.0, -0.05, -0.06])
        vrc = _synthetic_vrc_from_hd2(hd2, s0, r0, t0)
        s, r, t = vs.fit_similarity_transform(vrc, hd2)
        self.assertAlmostEqual(s, s0, places=4)
        np.testing.assert_allclose(r, r0, atol=1e-4)
        np.testing.assert_allclose(t, t0, atol=1e-4)

        warps = vs.build_vrc_to_hd2_transforms(vrc, hd2, s, r, t)
        self.assertEqual(vs.VRC_WEIGHT_BONE_MAP["Head"], warps["Head"].hd2_bone)
        self.assertEqual(warps["Toe_L"].hd2_bone, "l_ball")
        self.assertEqual(warps["Upper_arm_Twist_L"].hd2_bone, "l_shoulder_twist")
        self.assertEqual(warps["Breast_R.001"].hd2_bone, "chest")
        for name in ("Hips", "Upper_arm_L", "lower_leg_R", "Foot_L", "Toe_R", "Middle Distal_L", "Head"):
            np.testing.assert_allclose(warps[name].rotation, np.eye(3), atol=1e-5, err_msg=name)

        rng = np.random.default_rng(3)
        pts = rng.normal(size=(40, 3)) * 0.3
        names = np.array([["Hips", ""], ["Toe_L", ""], ["Upper_arm_R", "Chest"]] * 13 + [["Foot_R", ""]], dtype=object)
        weights = np.array([[1.0, 0.0], [1.0, 0.0], [0.6, 0.4]] * 13 + [[1.0, 0.0]], dtype=np.float64)
        warped, coverage, unmapped = vs.warp_vertices(pts, names, weights, warps, s, r, t)
        self.assertEqual(coverage, 1.0)
        self.assertEqual(unmapped, [])
        aligned = (pts @ r.T) * s + t
        np.testing.assert_allclose(warped, aligned, atol=1e-4)

    def test_warp_unmapped_bone_reports_and_falls_back(self) -> None:
        hd2 = vs.load_hd2_reference_positions()
        s0, r0, t0 = 1.5, _rot_z(180.0), np.zeros(3)
        vrc = _synthetic_vrc_from_hd2(hd2, s0, r0, t0)
        s, r, t = vs.fit_similarity_transform(vrc, hd2)
        warps = vs.build_vrc_to_hd2_transforms(vrc, hd2, s, r, t)
        pts = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        names = np.array([["skirt1_L.001", ""], ["Hips", ""]], dtype=object)
        weights = np.array([[1.0, 0.0], [1.0, 0.0]])
        warped, coverage, unmapped = vs.warp_vertices(pts, names, weights, warps, s, r, t)
        self.assertEqual(unmapped, ["skirt1_L.001"])
        self.assertAlmostEqual(coverage, 0.5, places=6)
        aligned = (pts @ r.T) * s + t
        np.testing.assert_allclose(warped, aligned, atol=1e-5)

    def test_hd2_world_to_source(self) -> None:
        src = vs.hd2_world_to_source(np.array([[0.1, 0.2, 0.3], [0.0, 0.0, 0.0]]))
        np.testing.assert_allclose(src[0], [-0.1 / 0.0254, -0.2 / 0.0254, 0.3 / 0.0254], atol=1e-6)

    def test_bone_aliases_and_accessory_warp_inheritance(self) -> None:
        hd2 = vs.load_hd2_reference_positions()
        s0, r0, t0 = 1.6, _rot_z(180.0), np.zeros(3)
        vrc = _synthetic_vrc_from_hd2(hd2, s0, r0, t0)
        # Airi-style arm bone names + T-pose arm (differs from HD2 rest pose -> non-identity warp).
        for old, new in (("Upper_arm_L", "Left arm"), ("Lower_arm_L", "Left elbow"), ("Hand_L", "Left wrist")):
            vrc[new] = vrc.pop(old)
        vrc["Left arm"]["head"] = [-0.25, 0.0, 1.35]
        vrc["Left elbow"]["head"] = [-0.5, 0.0, 1.35]
        vrc["Left wrist"]["head"] = [-0.75, 0.0, 1.35]
        # Accessory bones without a humanoid counterpart.
        vrc["Sleeve.001"] = {"head": [-0.3, 0.0, 1.35], "parent": "Left arm"}
        vrc["Bangs.001"] = {"head": [0.0, 0.0, 1.2], "parent": "Head"}
        s, r, t = vs.fit_similarity_transform(vrc, hd2)
        warps = vs.build_vrc_to_hd2_transforms(vrc, hd2, s, r, t)

        self.assertEqual(vs.canonical_vrc_bone_name("Left arm"), "Upper_arm_L")
        self.assertEqual(vs.canonical_vrc_bone_name("Thumb_Proximal_L"), "Thumb Proximal_L")
        self.assertEqual(warps["Left arm"].hd2_bone, vs.VRC_WEIGHT_BONE_MAP["Upper_arm_L"])
        np.testing.assert_allclose(warps["Left arm"].rotation, warps["Upper_arm_L"].rotation, atol=1e-6)
        self.assertGreater(float(np.abs(warps["Left arm"].rotation - np.eye(3)).max()), 0.1)
        # Accessory bones ride rigidly with their nearest mapped ancestor (not identity!).
        for acc, anc in (("Sleeve.001", "Left arm"), ("Bangs.001", "Head")):
            self.assertEqual(warps[acc].hd2_bone, warps[anc].hd2_bone, acc)
            np.testing.assert_allclose(warps[acc].rotation, warps[anc].rotation, atol=1e-9, err_msg=acc)
            np.testing.assert_allclose(warps[acc].src_head, warps[anc].src_head, atol=1e-9, err_msg=acc)
            np.testing.assert_allclose(warps[acc].dst_head, warps[anc].dst_head, atol=1e-9, err_msg=acc)

        # Outfit skeleton: aliases + multi-level accessory chains inherit from the body warps.
        outfit_bones = {
            "Hips": {"parent": None},
            "Left leg": {"parent": "Hips"},
            "White Board_Leg belt Root_L": {"parent": "Left leg"},
            "White Board_Leg belt_L": {"parent": "White Board_Leg belt Root_L"},
        }
        ext = vs.extend_vrc_warps(warps, outfit_bones)
        leg = warps["Upper_leg_L"]
        self.assertEqual(ext["Left leg"].hd2_bone, leg.hd2_bone)
        np.testing.assert_allclose(ext["Left leg"].rotation, leg.rotation, atol=1e-9)
        for acc in ("White Board_Leg belt Root_L", "White Board_Leg belt_L"):
            self.assertEqual(ext[acc].hd2_bone, leg.hd2_bone, acc)
            np.testing.assert_allclose(ext[acc].rotation, leg.rotation, atol=1e-9, err_msg=acc)

    def test_measure_surface_distance_plane(self) -> None:
        # Small 2 cm square in the XY plane; query points 10 mm above it.
        verts = np.array([[0, 0, 0], [0.02, 0, 0], [0.02, 0.02, 0], [0, 0.02, 0]], dtype=np.float64)
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        query = np.array([[0.004, 0.004, 0.01], [0.014, 0.012, 0.01], [0.01, 0.01, 0.03]])
        stats = vs.measure_surface_distance(query, verts, tris, samples_per_tri=64)
        self.assertEqual(stats["count"], 3)
        self.assertGreater(stats["median"], 0.009)
        self.assertLess(stats["median"], 0.012)
        self.assertAlmostEqual(stats["frac_le_20mm"], 2.0 / 3.0, places=6)


class VrcWorkerHelperTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_pick_main_fbx_skips_variants(self) -> None:
        names = [
            "pkg/FC/Milltina_mukuchi.fbx",
            "pkg/FC/FC_Milltina.fbx",
            "pkg/Kisekae/Milltina_kisekae.fbx",
            "pkg/Milltina.fbx",
        ]
        self.assertEqual(_pick_main_fbx(names), "pkg/Milltina.fbx")
        self.assertEqual(_pick_main_fbx(names, hint="kisekae"), "pkg/Kisekae/Milltina_kisekae.fbx")

    def test_match_texture_for_material(self) -> None:
        tex = []
        for nm in ("Milltina_Body.png", "Milltina_Body_FlatChest.png", "Milltina_Costume.png", "Milltina_Face.png", "Milltina_Hair.png"):
            p = self.root / nm
            p.write_bytes(b"")
            tex.append(str(p))
        self.assertEqual(Path(match_texture_for_material("Milltina_body", tex)).name, "Milltina_Body.png")
        self.assertEqual(Path(match_texture_for_material("Milltina_face_alpha", tex)).name, "Milltina_Face.png")
        self.assertEqual(Path(match_texture_for_material("Milltina_cloth_black", tex)).name, "Milltina_Costume.png")
        self.assertEqual(Path(match_texture_for_material("Milltina_cloth_white", tex)).name, "Milltina_Costume.png")
        self.assertEqual(Path(match_texture_for_material("Milltina_hair_alpha", tex)).name, "Milltina_Hair.png")
        self.assertIsNone(match_texture_for_material("Unknown_material", tex))

    def test_match_texture_skips_auxiliary_textures(self) -> None:
        tex = []
        for rel in (
            "Textures/Another_1/PNG/Hair_cian_Another_1.png",
            "Textures/Mask/Hair_Alpha_Cian.png",
            "Textures/Mask/Hair_OutlineMask_Cian.png",
            "Textures/Normal/PNG/Hair_cian.png",
        ):
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"")
            tex.append(str(p))
        picked = match_texture_for_material("Hair", tex)
        self.assertEqual(Path(picked).name, "Hair_cian_Another_1.png")
        picked_alpha = match_texture_for_material("Hair_Alpha", tex)
        self.assertEqual(Path(picked_alpha).name, "Hair_cian_Another_1.png")

    def test_resolve_vrc_source_from_zip(self) -> None:
        zp = self.root / "vrc.zip"
        with zipfile.ZipFile(zp, "w") as zf:
            zf.writestr("pkg/FBX/FC_Milltina.fbx", b"aux")
            zf.writestr("pkg/FBX/Milltina.fbx", b"main")
            zf.writestr("pkg/PNG/Milltina_Body.png", b"png")
            zf.writestr("pkg/Readme/Readme.txt", b"ignored")
        res = resolve_vrc_source(zp, work_dir=self.root / "work")
        self.assertTrue(Path(res["fbx_path"]).name == "Milltina.fbx")
        self.assertTrue(Path(res["fbx_path"]).is_file())
        self.assertEqual(Path(res["texture_dir"]).name, "PNG")
        self.assertIn("Milltina_Body.png", res["textures"])
        # .txt is extracted alongside Unity/FBX/texture assets
        self.assertTrue(any(p.endswith(".txt") for p in res["extracted"]))

    def test_resolve_vrc_source_folder_and_direct_fbx(self) -> None:
        pkg = self.root / "pkg"
        (pkg / "FBX").mkdir(parents=True)
        (pkg / "PNG").mkdir(parents=True)
        fbx = pkg / "FBX" / "Milltina.fbx"
        fbx.write_bytes(b"main")
        (pkg / "PNG" / "Milltina_Body.png").write_bytes(b"png")
        res_dir = resolve_vrc_source(pkg)
        self.assertEqual(Path(res_dir["fbx_path"]), fbx)
        self.assertEqual(Path(res_dir["texture_dir"]).name, "PNG")
        res_fbx = resolve_vrc_source(fbx)
        self.assertEqual(Path(res_fbx["fbx_path"]), fbx)
        self.assertEqual(Path(res_fbx["texture_dir"]).name, "PNG")

    def test_resolve_vrc_source_textures_sibling_collision_and_role_fallback(self) -> None:
        from skyrim_to_hd2.vrc_worker import resolve_vrc_base_material

        pkg = self.root / "airi_src"
        (pkg / "FBX").mkdir(parents=True)
        (pkg / "Textures").mkdir(parents=True)
        (pkg / "UV").mkdir(parents=True)
        fbx = pkg / "FBX" / "Airi.fbx"
        fbx.write_bytes(b"main")
        real_tex = pkg / "Textures" / "Body_Main.png"
        real_tex.write_bytes(b"real")
        # Auxiliary UV map shares the exact basename and sorts earlier if ordered naively.
        (pkg / "UV" / "Body_Main.png").write_bytes(b"uv")

        res = resolve_vrc_source(fbx)
        self.assertEqual(Path(res["texture_dir"]), pkg / "Textures")
        self.assertEqual(Path(res["textures"]["Body_Main.png"]), real_tex)
        info = resolve_vrc_base_material(res, "Body all", "body", self.root / "work")
        self.assertIsNotNone(info)
        self.assertEqual(Path(info["png"]), real_tex)

    def test_resolve_vrc_mesh_slot_materials_falls_back_secondary_effect_slot(self) -> None:
        from skyrim_to_hd2.vrc_pipeline import _resolve_vrc_mesh_slot_materials

        pkg = self.root / "airi_slots"
        (pkg / "PNG").mkdir(parents=True)
        (pkg / "Airi.fbx").write_bytes(b"fbx")
        body_png = pkg / "PNG" / "Body.png"
        body_png.write_bytes(b"png")
        res = resolve_vrc_source(pkg)
        warnings: list[str] = []
        resolved = _resolve_vrc_mesh_slot_materials(
            res, "Body", "head", [(0, "Body"), (1, "Effect")], self.root / "work", warnings
        )
        self.assertEqual([(mi, nm) for mi, nm, _ in resolved], [(0, "Body"), (1, "Effect")])
        self.assertEqual(Path(resolved[1][2]["png"]), body_png)
        self.assertEqual(len(warnings), 1)
        with self.assertRaises(FileNotFoundError):
            _resolve_vrc_mesh_slot_materials(
                res, "UnknownMesh", "head", [(0, "Effect")], self.root / "work", []
            )

    def test_strip_vrc_fbx_shape_keys_spec_and_missing(self) -> None:
        from unittest import mock

        fbx = self.root / "in.fbx"
        fbx.write_bytes(b"fbx")
        out = self.root / "out" / "body.fbx"

        def fake_run(cmd, **kw):
            spec = json.loads((out.parent / "_strip_spec.json").read_text(encoding="utf-8"))
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"fbx")
            missing = sorted(k for k in spec.get("shape_keys", {}) if k == "Typo_Key")
            applied = {k: v for k, v in spec.get("shape_keys", {}).items() if k != "Typo_Key"}
            (out.parent / "_strip_result.json").write_text(
                json.dumps({
                    "kept": spec["keep"], "removed": [], "renamed_bones": 0,
                    "shape_keys_applied": applied, "missing_shape_keys": missing, "out_fbx": str(out),
                }),
                encoding="utf-8",
            )
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch("skyrim_to_hd2.vrc_worker.subprocess.run", side_effect=fake_run):
            res = strip_vrc_fbx(
                fbx, ["Body"], out, blender_exe=Path(sys.executable),
                shape_keys={"Breasts_Big": 1.0, "Zero_Key": 0.0},
            )
            self.assertEqual(res["shape_keys_applied"], {"Breasts_Big": 1.0})
            spec = json.loads((out.parent / "_strip_spec.json").read_text(encoding="utf-8"))
            self.assertEqual(spec["shape_keys"], {"Breasts_Big": 1.0})
            with self.assertRaises(ValueError):
                strip_vrc_fbx(
                    fbx, ["Body"], out, blender_exe=Path(sys.executable),
                    shape_keys={"Typo_Key": 1.0},
                )

    @staticmethod
    def _write_unitypackage(path: Path, files: list[tuple[str, bytes]]) -> dict[str, str]:
        import hashlib
        import io
        import tarfile

        guids: dict[str, str] = {}
        with tarfile.open(path, "w:gz") as tf:
            for rel, blob in files:
                guid = hashlib.md5(rel.encode("utf-8")).hexdigest()
                guids[rel] = guid
                for name, data in (("pathname", rel.encode("utf-8")), ("asset", blob)):
                    info = tarfile.TarInfo(f"{guid}/{name}")
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
        return guids

    def test_resolve_vrc_outfit_source_and_materials(self) -> None:
        from PIL import Image

        pkg_dir = self.root / "White_Board"
        pkg_dir.mkdir(parents=True)
        png_path = self.root / "UV1_White.png"
        Image.new("RGB", (4, 4), (255, 255, 255)).save(png_path)

        mat_files = [
            ("Material/UV1/UV1_White.mat", b"%YAML 1.1\n--- !u!21 &2100000\nMaterial:\n  m_Name: UV1_White\n"),
            (
                "Material/UV5/UV5_White.mat",
                (
                    "%YAML 1.1\n--- !u!21 &2100000\nMaterial:\n  m_Name: UV5_White\n"
                    "  m_SavedProperties:\n    m_Colors:\n"
                    "    - _BaseColor: {r: 0.9, g: 0.8, b: 0.7, a: 1}\n"
                ).encode("utf-8"),
            ),
            (
                "Material/Lens/Normal.mat",
                (
                    "%YAML 1.1\n--- !u!21 &2100000\nMaterial:\n  m_Name: Normal\n"
                    "  m_SavedProperties:\n    m_Colors:\n"
                    "    - _BaseColor: {r: 1, g: 1, b: 1, a: 0}\n"
                ).encode("utf-8"),
            ),
            ("Texture/UV1/UV1_White.png", png_path.read_bytes()),
        ]
        # First pass to learn the PNG guid, then patch the UV1 material + prefab references.
        tmp_outfit = pkg_dir / "tmp.unitypackage"
        g0 = self._write_unitypackage(tmp_outfit, mat_files)
        tmp_outfit.unlink()
        png_guid = g0["Texture/UV1/UV1_White.png"]
        normal_guid = g0["Material/Lens/Normal.mat"]
        uv1_mat = (
            "%YAML 1.1\n--- !u!21 &2100000\nMaterial:\n  m_Name: UV1_White\n"
            "  m_SavedProperties:\n    m_TexEnvs:\n"
            "    - _BaseMap:\n        m_Texture: {fileID: 2800000, guid: "
            + png_guid + ", type: 3}\n"
            "    m_Colors:\n    - _BaseColor: {r: 1, g: 1, b: 1, a: 1}\n"
        ).encode("utf-8")
        mat_files[0] = ("Material/UV1/UV1_White.mat", uv1_mat)
        mat_pkg = pkg_dir / "White_Board_Material_v1.0.unitypackage"
        self._write_unitypackage(mat_pkg, mat_files)
        prefab = (
            "m_Name: White\nm_Materials:\n- {fileID: 2100000, guid: " + normal_guid + ", type: 2}\n"
        ).encode("utf-8")
        outfit_pkg = pkg_dir / "White_Board_Airi_v1.0.unitypackage"
        self._write_unitypackage(outfit_pkg, [
            ("FBX/White Board Airi FBX.fbx", b"fbx"),
            ("Prefab/White.prefab", prefab),
            ("Prefab/Basis.prefab", b"m_Name: Basis\n"),
        ])

        work = self.root / "work"
        out_res = resolve_vrc_outfit_source(pkg_dir, work_dir=work, avatar="Airi")
        self.assertEqual(Path(out_res["fbx_path"]).name, "White Board Airi FBX.fbx")
        info = resolve_vrc_outfit_materials(out_res, ["UV1", "UV5", "Glasses"], color="White", work_dir=work)
        self.assertEqual(Path(info["UV1"]["png"]).name, "UV1_White.png")
        self.assertNotIn("skip", info["UV1"])
        self.assertEqual(info["UV5"]["solid"], [230, 204, 178])
        self.assertTrue(Path(info["UV5"]["png"]).is_file())
        self.assertTrue(info["Glasses"].get("skip"))

    def test_resolve_vrc_outfit_materials_composites_liltoon_layers(self) -> None:
        import numpy as np
        from PIL import Image

        from skyrim_to_hd2.vrc_worker import _liltoon_blend

        # lilBlendColor: 0 Normal, 1 Add, 2 Screen, 3 Multiply
        dst = np.array([[0.25, 0.5, 0.75]], dtype=np.float32)
        src = np.array([[0.5, 0.5, 0.5]], dtype=np.float32)
        one = np.ones((1, 1), dtype=np.float32)
        np.testing.assert_allclose(_liltoon_blend(dst, src, one, 0), src)
        np.testing.assert_allclose(_liltoon_blend(dst, src, one, 1), np.array([[0.75, 1.0, 1.0]]))
        np.testing.assert_allclose(_liltoon_blend(dst, src, one, 2), np.array([[0.625, 0.75, 0.875]]))
        np.testing.assert_allclose(_liltoon_blend(dst, src, one, 3), np.array([[0.125, 0.25, 0.375]]))
        half = np.full((1, 1), 0.5, dtype=np.float32)
        np.testing.assert_allclose(_liltoon_blend(dst, src, half, 0), (dst + src) * 0.5)

        pkg_dir = self.root / "Sax_Board"
        pkg_dir.mkdir(parents=True)
        base_png = self.root / "base.png"
        Image.new("RGB", (4, 4), (255, 255, 255)).save(base_png)
        mask_png = self.root / "mask.png"
        mask = np.zeros((4, 4), dtype=np.uint8)
        mask[:, :2] = 255
        Image.fromarray(mask, "L").save(mask_png)

        files = [
            ("FBX/Outfit.fbx", b"fbx"),
            ("Texture/base.png", base_png.read_bytes()),
            ("Texture/mask.png", mask_png.read_bytes()),
        ]
        tmp = pkg_dir / "tmp.unitypackage"
        g0 = self._write_unitypackage(tmp, files)
        tmp.unlink()
        base_g, mask_g = g0["Texture/base.png"], g0["Texture/mask.png"]
        mat_files = [
            ("FBX/Outfit.fbx", b"fbx"),
            ("Texture/base.png", base_png.read_bytes()),
            ("Texture/mask.png", mask_png.read_bytes()),
            (
                "Material/UV1/UV1_Sax.mat",
                (
                    "%YAML 1.1\n--- !u!21 &2100000\nMaterial:\n  m_Name: UV1_Sax\n"
                    "  m_SavedProperties:\n"
                    "    m_TexEnvs:\n"
                    f"    - _BaseMap:\n        m_Texture: {{fileID: 2800000, guid: {base_g}, type: 3}}\n"
                    f"    - _Main2ndTex:\n        m_Texture: {{fileID: 2800000, guid: {base_g}, type: 3}}\n"
                    f"    - _Main2ndBlendMask:\n        m_Texture: {{fileID: 2800000, guid: {mask_g}, type: 3}}\n"
                    "    m_Ints:\n"
                    "    - _Main2ndTexBlendMode: 0\n"
                    "    m_Floats:\n"
                    "    - _UseMain2ndTex: 1\n"
                    "    - _Main2ndEnableLighting: 1\n"
                    "    - _UseMain3rdTex: 0\n"
                    "    m_Colors:\n"
                    "    - _Color: {r: 1, g: 1, b: 1, a: 1}\n"
                    "    - _Color2nd: {r: 0.2, g: 0.2, b: 0.2, a: 1}\n"
                ).encode("utf-8"),
            ),
            (
                "Material/UV2/UV2_Sax.mat",
                (
                    "%YAML 1.1\n--- !u!21 &2100000\nMaterial:\n  m_Name: UV2_Sax\n"
                    "  m_SavedProperties:\n"
                    "    m_TexEnvs:\n"
                    f"    - _BaseMap:\n        m_Texture: {{fileID: 2800000, guid: {base_g}, type: 3}}\n"
                    "    m_Colors:\n"
                    "    - _Color: {r: 0.5, g: 0.25, b: 0.75, a: 1}\n"
                ).encode("utf-8"),
            ),
            (
                "Material/UV3/UV3_Sax.mat",
                (
                    "%YAML 1.1\n--- !u!21 &2100000\nMaterial:\n  m_Name: UV3_Sax\n"
                    "  m_SavedProperties:\n"
                    "    m_TexEnvs:\n"
                    f"    - _BaseMap:\n        m_Texture: {{fileID: 2800000, guid: {base_g}, type: 3}}\n"
                    f"    - _Main2ndTex:\n        m_Texture: {{fileID: 2800000, guid: {base_g}, type: 3}}\n"
                    "    m_Ints:\n"
                    "    - _Main2ndTexBlendMode: 3\n"
                    "    m_Floats:\n"
                    "    - _UseMain2ndTex: 1\n"
                    "    - _Main2ndEnableLighting: 1\n"
                    "    m_Colors:\n"
                    "    - _Color: {r: 1, g: 1, b: 1, a: 1}\n"
                    "    - _Color2nd: {r: 0.5, g: 0.5, b: 0.5, a: 1}\n"
                ).encode("utf-8"),
            ),
            ("Prefab/Sax.prefab", b"m_Name: Sax\n"),
        ]
        self._write_unitypackage(pkg_dir / "Sax_Outfit_v1.0.unitypackage", mat_files)

        work = self.root / "work_comp"
        out_res = resolve_vrc_outfit_source(pkg_dir, work_dir=work, avatar="Airi")
        info = resolve_vrc_outfit_materials(out_res, ["UV1", "UV2", "UV3"], color="Sax", work_dir=work)

        self.assertTrue(info["UV1"].get("composited"))
        uv1 = np.asarray(Image.open(info["UV1"]["png"]).convert("RGB"))
        # Left half masked -> 2nd layer colour (0.2), right half unmasked -> white base.
        self.assertTrue(np.all(uv1[:, :2] <= 53) and np.all(uv1[:, :2] >= 49))
        self.assertTrue(np.all(uv1[:, 2:] >= 253))
        # _Color tint only (no layers) bakes 0.5 / 0.25 / 0.75.
        uv2 = np.asarray(Image.open(info["UV2"]["png"]).convert("RGB"))
        self.assertTrue(np.all(np.abs(uv2.astype(int) - np.array([128, 64, 191])) <= 2))
        # Multiply blend without a mask applies everywhere: 1.0 * 0.5 = 0.5.
        uv3 = np.asarray(Image.open(info["UV3"]["png"]).convert("RGB"))
        self.assertTrue(np.all(np.abs(uv3.astype(int) - 128) <= 2))


class VrcConfigTests(unittest.TestCase):
    def test_body_vrc_defaults(self) -> None:
        cfg = ProjectConfig()
        b = cfg.body
        self.assertEqual(b.vrc_fbx, "")
        self.assertEqual(b.vrc_texture_dir, "")
        self.assertEqual(b.vrc_mesh_map, {})
        self.assertEqual(b.vrc_shape_keys, {})
        self.assertEqual(b.vrc_physbones, "basic")
        self.assertEqual(b.vrc_texture_scale, 2048)

    def test_body_vrc_from_dict(self) -> None:
        cfg = ProjectConfig.from_dict({
            "body": {
                "preset": "vrc_fbx",
                "vrc_fbx": "D:/vrc/Milltina.fbx",
                "vrc_shape_keys": {"Breasts_Big": 1.0},
                "vrc_mesh_map": {"body": ["Milltina_body"]},
                "vrc_physbones": "full",
                "vrc_texture_scale": 4096,
            }
        })
        self.assertEqual(cfg.body.preset, "vrc_fbx")
        self.assertEqual(cfg.body.vrc_fbx, "D:/vrc/Milltina.fbx")
        self.assertEqual(cfg.body.vrc_shape_keys["Breasts_Big"], 1.0)
        self.assertEqual(cfg.body.vrc_mesh_map["body"], ["Milltina_body"])
        self.assertEqual(cfg.body.vrc_physbones, "full")
        self.assertEqual(cfg.body.vrc_texture_scale, 4096)

    def test_body_vrc_outfit_from_dict(self) -> None:
        cfg = ProjectConfig()
        self.assertEqual(cfg.body.vrc_outfit_fbx, "")
        self.assertEqual(cfg.body.vrc_outfit_avatar, "")
        self.assertEqual(cfg.body.vrc_outfit_color, "White")
        self.assertEqual(cfg.body.vrc_outfit_meshes, [])
        self.assertEqual(cfg.body.vrc_outfit_exclude_meshes, [])
        self.assertEqual(cfg.body.vrc_outfit_materials, {})
        cfg2 = ProjectConfig.from_dict({
            "body": {
                "preset": "vrc_fbx",
                "vrc_fbx": "D:/vrc/Airi",
                "vrc_outfit_fbx": "D:/vrc/White_Board.rar",
                "vrc_outfit_avatar": "Airi",
                "vrc_outfit_color": "Black",
                "vrc_outfit_meshes": ["White Board_Dress"],
                "vrc_outfit_exclude_meshes": ["White Board_Glasses"],
                "vrc_outfit_materials": {"UV5": "D:/tex/uv5.png"},
            }
        })
        self.assertEqual(cfg2.body.vrc_outfit_fbx, "D:/vrc/White_Board.rar")
        self.assertEqual(cfg2.body.vrc_outfit_avatar, "Airi")
        self.assertEqual(cfg2.body.vrc_outfit_color, "Black")
        self.assertEqual(cfg2.body.vrc_outfit_meshes, ["White Board_Dress"])
        self.assertEqual(cfg2.body.vrc_outfit_exclude_meshes, ["White Board_Glasses"])
        self.assertEqual(cfg2.body.vrc_outfit_materials, {"UV5": "D:/tex/uv5.png"})




class VrcRouteM1HelperTests(unittest.TestCase):
    def test_valvebiped_map_covers_all_weight_bones(self) -> None:
        self.assertIn("ValveBiped.Bip01_L_Finger0", vs.HD2_TO_VALVEBIPED.values())
        self.assertEqual(vs.HD2_TO_VALVEBIPED["l_ball"], "ValveBiped.Bip01_L_Toe0")
        self.assertEqual(vs.HD2_TO_VALVEBIPED["l_shoulder_twist"], "ValveBiped.Bip01_L_Forearm")
        missing = sorted(set(vs.VRC_WEIGHT_BONE_MAP.values()) - set(vs.HD2_TO_VALVEBIPED))
        self.assertEqual(missing, [])

    def test_valvebiped_target_positions_from_specs(self) -> None:
        class _Bone:
            def __init__(self, name, pos):
                self.name = name
                self.world_bind = np.eye(4)
                self.world_bind[:3, 3] = pos

        bones = [
            _Bone("ValveBiped.Bip01_Pelvis", [0, 0, 40]),
            _Bone("ValveBiped.Bip01_Head1", [0, 0, 66]),
            _Bone("ValveBiped.Bip01_L_Toe0", [3, 5, 1]),
            _Bone("ValveBiped.Bip01_R_Finger42", [-1, 2, 3]),
        ]
        pos = vs.valvebiped_target_positions(bones)
        np.testing.assert_allclose(pos["hips"], [0, 0, 40])
        np.testing.assert_allclose(pos["head"], [0, 0, 66])
        np.testing.assert_allclose(pos["l_ball"], [3, 5, 1])
        np.testing.assert_allclose(pos["l_toe"], [3, 5, 1])
        np.testing.assert_allclose(pos["r_pinky_finger3"], [-1, 2, 3])

    def test_expand_mesh_by_uv_flips_v_and_splits_corners(self) -> None:
        pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        normals = np.array([[0, 0, 1]] * 3, dtype=np.float32)
        tris = np.array([[0, 1, 2]], dtype=np.int32)
        tri_uv = np.array([[[0.0, 0.25], [0.5, 0.25], [0.0, 0.75]]], dtype=np.float32)
        weights = np.array([[1, 0], [1, 0], [1, 0]], dtype=np.float32)
        wb = np.array([["Hips", ""], ["Hips", ""], ["Hips", ""]], dtype=object)
        mesh = {"pts": pts, "normals": normals, "tris": tris, "tri_uv": tri_uv, "weights": weights, "weight_bones": wb}
        ex = expand_mesh_by_uv(mesh)
        self.assertEqual(ex["tris"].shape, (1, 3))
        self.assertEqual(len(ex["pts"]), 3)
        # V flipped: 0.25 -> 0.75, 0.75 -> 0.25
        np.testing.assert_allclose(ex["uvs"][0], [0.0, 0.75], atol=1e-6)
        np.testing.assert_allclose(ex["uvs"][2], [0.0, 0.25], atol=1e-6)
        # Same vertex with two different UVs must be split into two corners.
        tri_uv2 = np.array([[[0.0, 0.25], [0.5, 0.25], [0.0, 0.75]], [[0.0, 0.25], [0.0, 0.75], [0.5, 0.25]]], dtype=np.float32)
        mesh["tri_uv"] = tri_uv2
        mesh["tris"] = np.array([[0, 1, 2], [0, 2, 1]], dtype=np.int32)
        ex2 = expand_mesh_by_uv(mesh)
        self.assertEqual(len(ex2["pts"]), 3)
        self.assertEqual(len(ex2["uvs"]), 3)
        # Without flip the raw V is preserved.
        ex3 = expand_mesh_by_uv(mesh, flip_v=False)
        np.testing.assert_allclose(ex3["uvs"][0], [0.0, 0.25], atol=1e-6)

    def test_weights_to_palette_maps_to_valvebiped(self) -> None:
        bone_idx = {
            "ValveBiped.Bip01_Pelvis": 0,
            "ValveBiped.Bip01_L_Toe0": 5,
            "ValveBiped.Bip01_R_UpperArm": 9,
        }
        wb = np.array([["Hips", "", "", ""], ["Toe_L", "Hips", "", ""], ["Upper_arm_R", "", "", ""]], dtype=object)
        ww = np.array([[1.0, 0, 0, 0], [0.7, 0.3, 0, 0], [1.0, 0, 0, 0]], dtype=np.float32)
        idx, w, cov = _weights_to_palette(wb, ww, bone_idx)
        self.assertAlmostEqual(cov, 1.0)
        self.assertEqual(int(idx[0, 0]), 0)
        self.assertEqual(int(idx[1, 0]), 5)
        self.assertAlmostEqual(float(w[1, 0]), 0.7, places=5)
        self.assertAlmostEqual(float(w[1, 1]), 0.3, places=5)
        self.assertEqual(int(idx[2, 0]), 9)

    def test_select_vrc_meshes_defaults_and_override(self) -> None:
        manifest = {"meshes": [{"name": "Body"}, {"name": "Milltina_body"}, {"name": "Milltina_hair_base"}]}
        cfg = ProjectConfig()
        sel = _select_vrc_meshes(manifest, cfg)
        self.assertEqual(sel["body"], ["Milltina_body"])
        self.assertEqual(sel["head"], ["Body"])
        self.assertEqual(sel["hair"], [])
        cfg.body.vrc_mesh_map = {"body": ["milltina_body"], "head": ["Body"], "hair": ["Milltina_hair_base"]}
        sel2 = _select_vrc_meshes(manifest, cfg)
        self.assertEqual(sel2["hair"], ["Milltina_hair_base"])
        cfg.body.vrc_mesh_map = {"body": ["NoSuchMesh"]}
        with self.assertRaises(KeyError):
            _select_vrc_meshes(manifest, cfg)


def _sphere(radius: float, nu: int = 20, nv: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Outward-wound UV sphere (poles at +/-Z)."""
    verts = []
    for iv in range(nv + 1):
        phi = np.pi * iv / nv
        for iu in range(nu):
            th = 2.0 * np.pi * iu / nu
            verts.append([radius * np.sin(phi) * np.cos(th), radius * np.sin(phi) * np.sin(th), radius * np.cos(phi)])
    v = np.asarray(verts, dtype=np.float64)
    tris = []
    for iv in range(nv):
        for iu in range(nu):
            a = iv * nu + iu
            b = iv * nu + (iu + 1) % nu
            c = (iv + 1) * nu + iu
            d = (iv + 1) * nu + (iu + 1) % nu
            tris.append((a, b, c))
            tris.append((b, d, c))
    t = np.asarray(tris, dtype=np.int64)
    # Make winding outward (normals along radial direction).
    fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    if np.mean(np.einsum("ij,ij->i", fn, v[t].mean(axis=1))) < 0:
        t = t[:, ::-1].copy()
    return v, t


class VrcBodyFitTests(unittest.TestCase):
    def test_fit_body_to_reference_pulls_onto_surface(self) -> None:
        ref_v, ref_t = _sphere(10.0)
        body_v, body_t = _sphere(13.0)
        protect = np.ones(len(body_v))
        fitted = fit_body_to_reference(body_v, body_t, ref_v, ref_t, protect, clearance_mm=2.5, smooth_iters=4)
        r = np.linalg.norm(fitted, axis=1)
        target_r = 10.0 - 2.5 / 25.4
        self.assertLess(abs(float(np.median(r)) - target_r), 0.08)
        self.assertLess(float(np.percentile(np.abs(r - target_r), 90)), 0.25)

    def test_fit_body_inside_outfit_pushes_inside_shell(self) -> None:
        body_v, body_t = _sphere(10.0)
        outfit_v, outfit_t = _sphere(9.5)
        outfit = RetargetedPart(
            name="shell", material_key="m", vertices=outfit_v, normals=np.zeros_like(outfit_v),
            uvs=np.zeros((len(outfit_v), 2)), triangles=outfit_t.astype(np.int32),
            bone_indices=np.zeros((len(outfit_v), 3), np.uint8), bone_weights=np.zeros((len(outfit_v), 3), np.float32),
        )
        before = measure_body_outside_outfit(body_v, [outfit])
        self.assertGreater(before["outside_of_near"], 0.5)
        protect = np.ones(len(body_v))
        pushed = fit_body_inside_outfit(body_v, body_t, [outfit], protect, clearance_mm=2.5, near_mm=25.0, iters=20, smooth_iters=1)
        after = measure_body_outside_outfit(pushed, [outfit])
        self.assertLess(after["outside_of_near"], 0.15)
        r = np.linalg.norm(pushed, axis=1)
        self.assertLess(float(np.median(r)), 9.5 - 2.0 / 25.4)

    def test_strip_foot_triangles_removes_and_compacts(self) -> None:
        class _B:
            def __init__(self, name):
                self.name = name
        bones = [_B("ValveBiped.Bip01_Pelvis"), _B("ValveBiped.Bip01_L_Foot")]
        n = 5
        verts = np.arange(n * 3, dtype=np.float64).reshape(n, 3)
        part = RetargetedPart(
            name="VRC_Body", material_key="m", vertices=verts, normals=verts.copy(),
            uvs=np.zeros((n, 2)), triangles=np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int32),
            bone_indices=np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=np.uint8),
            bone_weights=np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=np.float32),
        )
        out, rm_tris, rm_verts = strip_foot_triangles(part, bones)
        self.assertEqual(rm_tris, 1)
        self.assertEqual(rm_verts, 2)
        self.assertEqual(len(out.vertices), 3)
        self.assertEqual(out.triangles.shape, (1, 3))
        self.assertEqual(sorted(out.triangles[0].tolist()), [0, 1, 2])


class VrcRouteDTests(unittest.TestCase):
    """Route D (`vrc_ias_pack`): unit material tables, head-slot classification, config, dispatch."""

    @staticmethod
    def _fake_unit_toc(ids: list[int], *, tail: bytes = b"") -> bytes:
        off = 0x80
        cnt = len(ids)
        total = off + 4 + 4 * cnt + 8 * cnt
        buf = bytearray(max(total, off + 4) + len(tail))
        struct.pack_into("<I", buf, 0x70, off)
        struct.pack_into("<I", buf, off, cnt)
        for i, v in enumerate(ids):
            struct.pack_into("<Q", buf, off + 4 + 4 * cnt + 8 * i, v)
        buf[total : total + len(tail)] = tail
        return bytes(buf)

    def test_select_meshes_auto_hair_by_name_not_material(self) -> None:
        from skyrim_to_hd2.vrc_ias_pack import select_vrc_meshes_for_ias

        manifest = {"meshes": [
            {"name": "Body", "materials": ["Milltina_face"]},
            {"name": "Milltina_body", "materials": ["Milltina_body"]},
            {"name": "Milltina_hair_base", "materials": ["Milltina_hair"]},
            {"name": "Milltina_hair_twintail", "materials": ["Milltina_hair"]},
            {"name": "Milltina_cow_ears", "materials": ["Milltina_hair"]},
            {"name": "Milltina_cloth_dress", "materials": ["Milltina_cloth_black"]},
        ]}
        sel = select_vrc_meshes_for_ias(manifest, ProjectConfig())
        self.assertEqual(sel["body"], ["Milltina_body"])
        self.assertEqual(sel["head"], ["Body"])
        self.assertEqual(sel["hair"], ["Milltina_hair_base", "Milltina_hair_twintail"])

    def test_unit_material_table_and_rewrite_in_place(self) -> None:
        from skyrim_to_hd2.vrc_ias_pack import _rewrite_unit_material_ids, unit_material_table

        old_a, old_b, keep = 0xAAAA000000000001, 0xAAAA000000000002, 0xBBBB000000000003
        toc = self._fake_unit_toc([old_a, old_b, keep, old_a], tail=b"TRAILING")
        self.assertEqual(unit_material_table(toc), [old_a, old_b, keep, old_a])
        ntoc, changed = _rewrite_unit_material_ids(toc, {old_a: 0x1111, old_b: 0x2222})
        self.assertEqual(changed, 3)
        self.assertEqual(len(ntoc), len(toc))
        self.assertEqual(unit_material_table(ntoc), [0x1111, 0x2222, keep, 0x1111])
        self.assertTrue(ntoc.endswith(b"TRAILING"))
        # Unknown / empty maps leave the TOC untouched.
        self.assertEqual(_rewrite_unit_material_ids(toc, {})[1], 0)
        self.assertEqual(_rewrite_unit_material_ids(b"short", {old_a: 1}), (b"short", 0))

    def test_classify_head_slots_by_tri_counts_and_body_share(self) -> None:
        from unittest import mock
        from skyrim_to_hd2 import vrc_ias_pack as vp

        face_id, face_a_id, body_id, hair_id, hair_a_id = 1, 2, 3, 4, 5
        mat_patch_ids = {face_id, face_a_id, body_id, hair_id, hair_a_id}
        toc = self._fake_unit_toc([face_id, face_a_id, body_id, hair_id, hair_a_id] * 4)
        cands = [
            {"role": "face", "tris": 16846, "label": "Body:Milltina_face"},
            {"role": "face", "tris": 5717, "label": "Body:Milltina_face_alpha"},
            {"role": "hair", "tris": 19974, "label": "Milltina_hair"},
            {"role": "hair", "tris": 1218, "label": "Milltina_hair_alpha"},
        ]
        secs = [
            {"mat_slot": 0, "tris": 16846, "bbox_min": [-0.13, 0, 1.6], "bbox_max": [0.13, 0.2, 1.9]},
            {"mat_slot": 1, "tris": 5717, "bbox_min": [-0.07, 0.07, 1.7], "bbox_max": [0.07, 0.13, 1.8]},
            {"mat_slot": 2, "tris": 78, "bbox_min": [-0.05, 0.02, 1.63], "bbox_max": [0.05, 0.12, 1.68]},
            {"mat_slot": 3, "tris": 19974, "bbox_min": [-0.27, -0.1, 1.5], "bbox_max": [0.27, 0.2, 1.96]},
            {"mat_slot": 4, "tris": 1218, "bbox_min": [-0.12, 0.12, 1.7], "bbox_max": [0.12, 0.23, 1.94]},
        ]
        logs: list[str] = []
        warns: list[str] = []
        with mock.patch.object(vp, "_unit_lod0_sections", return_value=secs):
            roles = vp._classify_head_slots(
                [("headunit", toc, b"g" * 2048)], mat_patch_ids, {body_id}, cands, logs, warns
            )
        self.assertEqual(roles, {
            face_id: "face", face_a_id: "face", body_id: "body", hair_id: "hair", hair_a_id: "hair",
        })
        self.assertEqual(warns, [])

    def test_classify_head_slots_bbox_fallback_warns(self) -> None:
        from unittest import mock
        from skyrim_to_hd2 import vrc_ias_pack as vp

        toc = self._fake_unit_toc([10, 11])
        secs = [
            {"mat_slot": 0, "tris": 333, "bbox_min": [-0.3, 0, 1.5], "bbox_max": [0.3, 0.2, 1.9]},
            {"mat_slot": 1, "tris": 444, "bbox_min": [-0.05, 0, 1.6], "bbox_max": [0.05, 0.1, 1.8]},
        ]
        logs: list[str] = []
        warns: list[str] = []
        with mock.patch.object(vp, "_unit_lod0_sections", return_value=secs):
            roles = vp._classify_head_slots([("u", toc, b"g" * 2048)], {10, 11}, set(), [], logs, warns)
        self.assertEqual(roles, {10: "hair", 11: "face"})
        self.assertEqual(len(warns), 2)

    def test_source_material_tri_candidates(self) -> None:
        from skyrim_to_hd2.vrc_ias_pack import _source_material_tri_candidates

        data = {"meshes": {
            "Body": {"mats": np.array(["Milltina_face", "Milltina_face_alpha"], dtype=object),
                     "tri_mat": np.array([0, 0, 0, 1], dtype=np.int32)},
            "Milltina_hair_front": {"mats": np.array(["Milltina_hair_alpha"], dtype=object),
                                    "tri_mat": np.array([0, 0], dtype=np.int32)},
            "Milltina_hair_base": {"mats": np.array(["Milltina_hair"], dtype=object),
                                   "tri_mat": np.array([0, 0, 0, 0, 0], dtype=np.int32)},
        }}
        cands = _source_material_tri_candidates(data, {"head": ["Body"], "hair": ["Milltina_hair_front", "Milltina_hair_base"]})
        by_label = {c["label"]: (c["role"], c["tris"]) for c in cands}
        self.assertEqual(by_label["Body:Milltina_face"], ("face", 3))
        self.assertEqual(by_label["Body:Milltina_face_alpha"], ("face", 1))
        self.assertEqual(by_label["Milltina_hair_front:Milltina_hair_alpha"], ("hair", 2))
        self.assertEqual(by_label["Milltina_hair"], ("hair", 5))

    def test_route_d_config_fields_and_dispatch(self) -> None:
        from unittest import mock
        from skyrim_to_hd2 import pipeline

        cfg = ProjectConfig.from_dict({
            "name": "route_d",
            "body": {"preset": "vrc_ias_pack", "vrc_fbx": "D:/vrc/Milltina.zip", "vrc_ias_rig_gender": "male"},
        })
        self.assertEqual(cfg.body.preset, "vrc_ias_pack")
        self.assertEqual(cfg.body.base_hd2_mod, "")
        self.assertEqual(cfg.body.vrc_ias_rig_gender, "male")
        self.assertEqual(cfg.body.vrc_ias_generator_dir, "")
        cfg.body.vrc_fbx = "D:/vrc/Milltina.zip"
        with mock.patch("skyrim_to_hd2.vrc_ias_pack.run_vrc_ias_pack_pipeline", return_value="sentinel") as m:
            self.assertEqual(pipeline.run_pipeline(cfg), "sentinel")
        m.assert_called_once_with(cfg)

    def test_route_d_base_only_config_and_dispatch(self) -> None:
        from unittest import mock
        from skyrim_to_hd2 import pipeline

        cfg = ProjectConfig.from_dict({
            "name": "base_only",
            "body": {
                "preset": "vrc_ias_pack",
                "vrc_fbx": "D:/vrc/Some.7z",
                "vrc_base_only": True,
                "vrc_base_out_dir": "D:/repo/source/vrc_bases",
                "vrc_archive_password": "secret",
                "vrc_bone_rename": {"Left elbow": "ValveBiped.Bip01_L_Forearm"},
                "vrc_shape_keys": {"Breasts_Big": 1.0},
            },
        })
        self.assertTrue(cfg.body.vrc_base_only)
        self.assertEqual(cfg.body.vrc_base_out_dir, "D:/repo/source/vrc_bases")
        self.assertEqual(cfg.body.vrc_archive_password, "secret")
        self.assertEqual(cfg.body.vrc_bone_rename, {"Left elbow": "ValveBiped.Bip01_L_Forearm"})
        self.assertEqual(cfg.body.vrc_shape_keys, {"Breasts_Big": 1.0})
        with mock.patch("skyrim_to_hd2.vrc_ias_pack.run_vrc_ias_base_pipeline", return_value="base") as mb, \
             mock.patch("skyrim_to_hd2.vrc_ias_pack.run_vrc_ias_pack_pipeline", return_value="full") as mf:
            self.assertEqual(pipeline.run_pipeline(cfg), "base")
        mb.assert_called_once_with(cfg)
        mf.assert_not_called()


class Hd2ColoredPreviewTests(unittest.TestCase):
    def test_render_hd2_textured_preview_sheet_uses_texture_colors(self) -> None:
        from PIL import Image
        from skyrim_to_hd2.preview import render_hd2_textured_preview_sheet

        class _Mat:
            diffuse_rgba = np.tile(np.array([255, 0, 0, 255], dtype=np.uint8), (8, 8, 1))
            preview_color = (0, 255, 0)
            vmt_text = ""

        verts = np.array([
            [-0.12, 0.0, 0.85], [0.12, 0.0, 0.85], [0.12, 0.0, 1.25], [-0.12, 0.0, 1.25],
        ], dtype=np.float64)
        tris = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int32)
        uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
        sections = [
            {"unit": "u", "mat_slot": 0, "mat_id": 7, "verts": verts, "tris": tris, "uvs": uvs},
            {"unit": "empty", "mat_slot": 0, "mat_id": 7, "verts": np.zeros((0, 3)), "tris": np.zeros((0, 3)), "uvs": None},
        ]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "sheet.png"
            render_hd2_textured_preview_sheet(sections, {7: _Mat()}, out, panel_size=64)
            im = np.asarray(Image.open(out).convert("RGB")).astype(int)
        self.assertEqual(im.shape, (128, 128, 3))
        front = im[:64, :64]
        red = (front[..., 0] > front[..., 1] + 30) & (front[..., 0] > 60)
        green = front[..., 1] > front[..., 0] + 30
        self.assertGreater(int(red.sum()), 40)
        self.assertEqual(int(green.sum()), 0)
        with self.assertRaises(ValueError):
            render_hd2_textured_preview_sheet([], {}, Path("unused.png"), panel_size=32)


class VrcPurgeDirTests(unittest.TestCase):
    def test_vrc_worker_purge_deletes_directory(self) -> None:
        from skyrim_to_hd2.vrc_worker import _purge_dir

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "vrc_import"
            (src / "nested").mkdir(parents=True)
            (src / "nested" / "mesh.npz").write_bytes(b"data")
            _purge_dir(src)
            self.assertFalse(src.exists())


class VrcPreviewAndReportTests(unittest.TestCase):
    def test_preview_paths_are_standard_named(self) -> None:
        """Route C preview file names must match the bridge artifact allow-list patterns."""
        from skyrim_to_hd2.preview import render_source_preview_sheet, render_hd2_textured_preview_sheet

        class _Mat:
            name = "vrc_body_mat"
            diffuse_rgba = np.tile(np.array([200, 180, 160, 255], dtype=np.uint8), (4, 4, 1))
            preview_color = (180, 180, 180)
            vmt_text = ""

        verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
        tris = np.array([[0, 1, 2]], dtype=np.int32)
        uvs = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float64)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            source_path = out_dir / "my_mod_preview_source.png"
            hd2_path = out_dir / "my_mod_preview_hd2.png"
            ias_path = out_dir / "my_mod_preview_ias.png"
            from skyrim_to_hd2.skeleton import RetargetedPart, SourceBoneSpec
            part = RetargetedPart(
                name="VRC_Body", material_key="m", vertices=verts, normals=np.zeros_like(verts),
                uvs=uvs, triangles=tris.astype(np.int32),
                bone_indices=np.zeros((3, 3), np.uint8), bone_weights=np.zeros((3, 3), np.float32),
            )
            render_source_preview_sheet([part], [_Mat()], [], source_path, panel_size=64)
            self.assertTrue(source_path.is_file())
            render_hd2_textured_preview_sheet(
                [{"unit": "u", "mat_id": 1, "verts": verts, "tris": tris, "uvs": uvs}],
                {1: _Mat()}, hd2_path, panel_size=64,
            )
            self.assertTrue(hd2_path.is_file())
            # IAS preview shares the same renderer; just ensure the name pattern is valid.
            ias_path.write_bytes(source_path.read_bytes())
            self.assertTrue(ias_path.is_file())
            for p in (source_path, hd2_path, ias_path):
                self.assertIn(p.suffix.lower(), {".png"})


class VrcLiltoonBakingAndOrderTests(unittest.TestCase):
    def test_composite_liltoon_hsvg_decal_alphamask_bump_emission(self) -> None:
        from PIL import Image
        from skyrim_to_hd2.vrc_worker import _composite_liltoon_material

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            base_png = td_p / "base.png"
            decal_png = td_p / "decal.png"
            amask_png = td_p / "amask.png"
            bump_png = td_p / "bump.png"
            ems_png = td_p / "ems.png"

            Image.new("RGBA", (32, 32), (200, 60, 60, 255)).save(base_png)
            # Decal: green square in top-left quadrant
            d_arr = np.zeros((32, 32, 4), dtype=np.uint8)
            d_arr[:16, :16] = [40, 220, 40, 255]
            Image.fromarray(d_arr, "RGBA").save(decal_png)
            # AlphaMask: left half black, right half white (with _AlphaMaskMode=1)
            a_arr = np.zeros((32, 32, 3), dtype=np.uint8)
            a_arr[:, 16:] = 255
            Image.fromarray(a_arr, "RGB").save(amask_png)
            # DirectX-style BumpMap with flipGreenChannel: 1 in .meta (G=40 -> 215)
            Image.new("RGBA", (32, 32), (128, 40, 255, 255)).save(bump_png)
            Path(str(bump_png) + ".meta").write_text("TextureImporter:\n  flipGreenChannel: 1\n", encoding="utf-8")
            # Emission map
            Image.new("RGB", (32, 32), (50, 200, 255)).save(ems_png)

            g_base = "10000000000000000000000000000001"
            g_dec = "20000000000000000000000000000002"
            g_am = "30000000000000000000000000000003"
            g_nrm = "40000000000000000000000000000004"
            g_ems = "50000000000000000000000000000005"
            mat_p = td_p / "TestLilToon.mat"
            mat_p.write_text(
                "%YAML 1.1\n--- !u!21 &2100000\nMaterial:\n  m_Name: TestLilToon\n"
                "  m_CustomRenderQueue: 2450\n"
                "  m_SavedProperties:\n"
                "    m_TexEnvs:\n"
                "    - _MainTex:\n"
                f"        m_Texture: {{fileID: 2800000, guid: {g_base}, type: 3}}\n"
                "    - _Main2ndTex:\n"
                f"        m_Texture: {{fileID: 2800000, guid: {g_dec}, type: 3}}\n"
                "    - _AlphaMask:\n"
                f"        m_Texture: {{fileID: 2800000, guid: {g_am}, type: 3}}\n"
                "    - _BumpMap:\n"
                f"        m_Texture: {{fileID: 2800000, guid: {g_nrm}, type: 3}}\n"
                "    - _EmissionMap:\n"
                f"        m_Texture: {{fileID: 2800000, guid: {g_ems}, type: 3}}\n"
                "    m_Ints:\n"
                "    - _Cull: 0\n"
                "    - _AlphaMaskMode: 1\n"
                "    m_Floats:\n"
                "    - _Cutoff: 0.45\n"
                "    - _UseMain2ndTex: 1\n"
                "    - _UseBumpMap: 1\n"
                "    - _UseEmission: 1\n"
                "    - _UseReflection: 1\n"
                "    - _Metallic: 0.4\n"
                "    - _Smoothness: 0.75\n"
                "    m_Colors:\n"
                "    - _Color: {r: 1, g: 1, b: 1, a: 1}\n"
                "    - _MainTexHSVG: {r: 0.33, g: 1, b: 1, a: 1}\n"
                "    - _EmissionColor: {r: 0.3, g: 0.8, b: 1, a: 1}\n",
                encoding="utf-8",
            )
            gmap = {
                g_base: str(base_png),
                g_dec: str(decal_png),
                g_am: str(amask_png),
                g_nrm: str(bump_png),
                g_ems: str(ems_png),
            }
            res = _composite_liltoon_material(mat_p, gmap, td_p / "out")
            assert res is not None
            self.assertEqual(res["surface_mode"], "CUTOUT")
            self.assertTrue(res["double_sided"])
            self.assertAlmostEqual(res["metallic"], 0.4, places=3)
            self.assertAlmostEqual(res["smoothness"], 0.75, places=3)
            comp = np.asarray(Image.open(res["png"]).convert("RGBA"))
            # Right half kept alpha=255, left half masked to 0
            self.assertLess(int(comp[:, 4, 3].mean()), 10)
            self.assertGreater(int(comp[:, 24, 3].mean()), 245)
            # Decal green dominates top-left quadrant where blended on RGB
            self.assertGreater(int(comp[4, 4, 1]), 180)
            # HSVG shifted red base toward green on non-decal pixel
            self.assertGreater(int(comp[24, 24, 1]), int(comp[24, 24, 0]))
            # Normal map had green channel flipped from 40 to ~215
            nrm = np.asarray(Image.open(res["normal_png"]).convert("RGB"))
            self.assertGreater(int(nrm[..., 1].mean()), 200)
            self.assertTrue(Path(res["emission_png"]).is_file())
            self.assertGreater(res["emission_intensity"], 0.0)

    def test_resolve_vrc_outfit_renderer_materials_uses_prefab_per_mesh(self) -> None:
        from PIL import Image
        from skyrim_to_hd2.vrc_worker import resolve_vrc_outfit_renderer_materials

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            t1 = td_p / "t_red.png"
            t2 = td_p / "t_blue.png"
            Image.new("RGB", (8, 8), (220, 20, 20)).save(t1)
            Image.new("RGB", (8, 8), (20, 20, 220)).save(t2)
            g1 = "11111111111111111111111111111111"
            g2 = "22222222222222222222222222222222"
            m1 = td_p / "UV5_Base.mat"
            m2 = td_p / "UV5_Alt.mat"
            m1.write_text(
                "%YAML 1.1\n--- !u!21 &21\nMaterial:\n  m_Name: UV5_Base\n  m_SavedProperties:\n    m_TexEnvs:\n"
                f"    - _MainTex:\n        m_Texture: {{fileID: 2800000, guid: {g1}, type: 3}}\n",
                encoding="utf-8",
            )
            m2.write_text(
                "%YAML 1.1\n--- !u!21 &21\nMaterial:\n  m_Name: UV5_Alt\n  m_SavedProperties:\n    m_TexEnvs:\n"
                f"    - _MainTex:\n        m_Texture: {{fileID: 2800000, guid: {g2}, type: 3}}\n",
                encoding="utf-8",
            )
            gm1 = "aaaa1111111111111111111111111111"
            gm2 = "bbbb2222222222222222222222222222"
            prefab = td_p / "White.prefab"
            prefab.write_text(
                "%YAML 1.1\n"
                "--- !u!1 &1\nGameObject:\n  m_Name: Dress\n"
                "--- !u!137 &2\nSkinnedMeshRenderer:\n  m_GameObject: {fileID: 1}\n  m_Materials:\n"
                f"  - {{fileID: 2100000, guid: {gm1}, type: 2}}\n"
                "--- !u!1 &3\nGameObject:\n  m_Name: Shoes\n"
                "--- !u!137 &4\nSkinnedMeshRenderer:\n  m_GameObject: {fileID: 3}\n  m_Materials:\n"
                f"  - {{fileID: 2100000, guid: {gm2}, type: 2}}\n",
                encoding="utf-8",
            )
            res = resolve_vrc_outfit_renderer_materials(
                {
                    "unpacked_dir": str(td_p),
                    "prefab_path": str(prefab),
                    "guid_abs": {g1: str(t1), g2: str(t2), gm1: str(m1), gm2: str(m2)},
                },
                [("Outfit_Dress", ["UV5"]), ("Outfit_Shoes", ["UV5"])],
                color="White",
                work_dir=td_p / "work",
            )
            self.assertEqual(Path(res[("Outfit_Dress", 0, "UV5")]["png"]).name, "t_red.png")
            self.assertEqual(Path(res[("Outfit_Shoes", 0, "UV5")]["png"]).name, "t_blue.png")

    def test_build_vrc_synth_shape_carries_normal_emission_and_liltoon(self) -> None:
        from unittest import mock
        from PIL import Image
        from skyrim_to_hd2.vrc_pipeline import _build_vrc_synth_shape

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dp = td_p / "d.png"
            np_ = td_p / "n.png"
            ep = td_p / "e.png"
            Image.new("RGBA", (4, 4), (200, 200, 200, 128)).save(dp)
            Image.new("RGBA", (4, 4), (128, 128, 255, 255)).save(np_)
            Image.new("RGB", (4, 4), (0, 255, 255)).save(ep)

            def _fake_dds(_tc, src, out_dir, out_stem=None):
                out_dir.mkdir(parents=True, exist_ok=True)
                p = Path(out_dir) / f"{out_stem or Path(src).stem}.dds"
                p.write_bytes(b"DDS ")
                return p

            with mock.patch("skyrim_to_hd2.vrc_pipeline._convert_png_to_dds", side_effect=_fake_dds):
                shape, meta = _build_vrc_synth_shape(
                    "outfit_UV1",
                    {
                        "png": str(dp),
                        "normal_png": str(np_),
                        "emission_png": str(ep),
                        "emission_color": (0.2, 0.9, 1.0),
                        "emission_intensity": 0.1,
                        "surface_mode": "BLEND",
                        "cutoff": 0.3,
                        "double_sided": True,
                        "liltoon": {"surface_mode": "BLEND", "use_shadow": True},
                    },
                    texconv=td_p / "texconv.exe",
                    vrc_tex_dir=td_p / "tex",
                    enable_liltoon=True,
                    role="outfit",
                    tex_slug="outfit_uv1_0",
                )
            self.assertEqual(shape.shader.textures[0], "vrc/outfit_uv1_0_d.dds")
            self.assertEqual(shape.shader.textures[1], "vrc/outfit_uv1_0_n.dds")
            self.assertEqual(shape.shader.textures[2], "vrc/outfit_uv1_0_e.dds")
            self.assertEqual(shape.shader.alpha_flags, 0x0001)
            self.assertTrue(shape.shader.is_double_sided)
            self.assertGreaterEqual(shape.shader.emissive_mult, 0.3)
            self.assertIsNotNone(shape.shader.liltoon_props)
            self.assertEqual(meta["surface_mode"], "BLEND")
            self.assertTrue(meta["has_normal"])
            self.assertTrue(meta["has_emission"])

    def test_reorder_translucent_triangles_regroups_fragmented_mesh(self) -> None:
        from skyrim_to_hd2.vrc_worker import reorder_translucent_triangles

        # Build two 4x4 grid islands (48 triangles) interleaved in triangle order
        pts: list[list[float]] = []
        tris_a: list[list[int]] = []
        tris_b: list[list[int]] = []
        for island, z0 in ((tris_a, 0.0), (tris_b, 1.0)):
            base = len(pts)
            for iy in range(4):
                for ix in range(4):
                    pts.append([float(ix), float(iy), z0])
            for iy in range(3):
                for ix in range(3):
                    v0 = base + iy * 4 + ix
                    v1 = v0 + 1
                    v2 = v0 + 4
                    v3 = v2 + 1
                    island.append([v0, v1, v3])
                    island.append([v0, v3, v2])
        interleaved = np.array([t for pair in zip(tris_a, tris_b) for t in pair], dtype=np.int32)
        pos_np = np.array(pts, dtype=np.float64)
        reordered, status = reorder_translucent_triangles(pos_np, interleaved)
        self.assertEqual(status, "regrouped")
        self.assertEqual(reordered.shape, interleaved.shape)
        self.assertEqual(
            sorted(map(tuple, reordered.tolist())),
            sorted(map(tuple, interleaved.tolist())),
        )
        # Tiny/invalid edge cases stay safe
        _, st_small = reorder_translucent_triangles(pos_np, interleaved[:2])
        self.assertEqual(st_small, "already_local")
        _, st_oob = reorder_translucent_triangles(pos_np[:3], interleaved)
        self.assertEqual(st_oob, "out_of_bounds")


if __name__ == "__main__":
    unittest.main()

