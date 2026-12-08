"""Tests for IAS 2.0 packaging, metadata fallback, difference point Units, and import selection."""

from __future__ import annotations

import io
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image

from skyrim_to_hd2.config import ProjectConfig
from skyrim_to_hd2.hd2_base_mod import _detect_armor_code_from_units
from skyrim_to_hd2.hd2_bridge import resolve_import_sources
from skyrim_to_hd2.ias_difference import plan_free_parts
from skyrim_to_hd2.ias_exporter import (
    PatchEntryPayload,
    TYPE_UNIT,
    _ias_catalog_cache,
    _ias_sdk_point_unit_id,
    _load_bone_name_by_hash,
    _load_ias_source_table_63,
    _load_ias_stock_closure_units,
    _parse_cli_json,
    append_free_point_units,
    convert_to_ias2_package,
    get_armor_slots_metadata,
    iter_armor_unit_sets,
    list_ias_armors,
    resolve_ias_armor,
    resolve_ias_output_format,
    write_irpack_archive,
)


def _make_worker_zip(ias_root: Path) -> Path:
    wz = ias_root / "app" / "Assets" / "Patch" / "Worker.zip"
    wz.parent.mkdir(parents=True, exist_ok=True)
    stock_catalog = {
        "stock_descriptions": [
            {
                "schema": 1,
                "id": "HD2STOCK_body_a9a71fe7",
                "domain": "body",
                "archive": "d2fde496226be96f",
                "appearances": ["a9a71fe7"],
                "mode": "BASE",
                "controls": [],
                "display_name": "DP-8 山峦鳞甲",
            },
            {
                "schema": 1,
                "id": "HD2STOCK_helmet_b19d6c0a",
                "domain": "helmet",
                "archive": "59d238094a164c88",
                "appearances": ["b19d6c0a"],
                "mode": "BASE",
                "controls": [],
                "display_name": "DP-8 山峦鳞甲头盔",
            },
        ],
        "stock_contracts": [
            {
                "schema": 1,
                "library": "stock",
                "id": "HD2STOCK_body_a9a71fe7",
                "domain": "body",
                "archive": "d2fde496226be96f",
                "appearances": ["a9a71fe7"],
                "recipes": [
                    {
                        "key": "a9a71fe7",
                        "domain": "body",
                        "shape": 0,
                        "parts": [
                            {"resource": "e3c2ff7999bd66ad", "cell": 12},
                            {"resource": "d6c5c1ee4539731b", "cell": 2},
                            {"resource": "06f38b0d9d35bc43", "cell": 13},
                        ],
                    },
                    {
                        "key": "a9a71fe7",
                        "domain": "body",
                        "shape": 1,
                        "parts": [
                            {"resource": "d438f72d512e082e", "cell": 12},
                            {"resource": "837bff315fd8ebbb", "cell": 2},
                            {"resource": "dcca64e0589fdc5a", "cell": 13},
                        ],
                    },
                ],
            },
            {
                "schema": 1,
                "library": "stock",
                "id": "HD2STOCK_helmet_b19d6c0a",
                "domain": "helmet",
                "archive": "59d238094a164c88",
                "appearances": ["b19d6c0a"],
                "recipes": [
                    {
                        "key": "b19d6c0a",
                        "domain": "helmet",
                        "shape": 3,
                        "parts": [{"resource": "510291bd9b94c994", "cell": 0}],
                    }
                ],
            },
        ],
    }
    bones = {"2601604451": "boss", "123456": "extra_cape_01"}
    with zipfile.ZipFile(wz, "w") as zf:
        zf.writestr("converter/examples/stock_catalog.json", json.dumps(stock_catalog))
        zf.writestr("bones.json", json.dumps(bones))
    return wz


class TestIas2Packaging(unittest.TestCase):
    def test_config_roundtrip_and_format_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cfg = ProjectConfig()
            cfg.hd2.ias_format = "both"
            cfg.hd2.author = "Tester"
            cfg_path = td / "cfg.json"
            cfg.save(cfg_path)
            loaded = ProjectConfig.load(cfg_path)
            self.assertEqual(loaded.hd2.ias_format, "both")
            self.assertEqual(loaded.hd2.author, "Tester")

            # auto resolves to v1 without Worker.zip / hd2mod.exe, and v2 when both exist
            loaded.hd2.ias_format = "auto"
            loaded.paths.ias_root = str(td / "ias")
            fake_exe = td / "hd2mod.exe"
            loaded.paths.hd2mod_exe = str(fake_exe)
            self.assertEqual(resolve_ias_output_format(loaded), "v1")
            fake_exe.write_bytes(b"")
            _make_worker_zip(td / "ias")
            self.assertEqual(resolve_ias_output_format(loaded), "v2")

    def test_worker_zip_metadata_fallback_without_external_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ias_root = td / "ias2_clean"
            _make_worker_zip(ias_root)

            cfg = ProjectConfig()
            cfg.paths.ias_root = str(ias_root)
            cfg.paths.hd2_manager_root = str(td / "mgr")
            _ias_catalog_cache.clear()

            armors = list_ias_armors(cfg)
            self.assertEqual(len(armors), 1)
            self.assertEqual(armors[0]["code"], "DP-8")

            target = resolve_ias_armor(cfg, "DP-8")
            self.assertEqual(target.body_archive, "d2fde496226be96f")
            self.assertEqual(target.helmet_archive, "59d238094a164c88")
            self.assertIn("Torso", target.body_slots)
            self.assertIn("Head", target.helmet_slots)

            slots_meta = get_armor_slots_metadata(cfg, "DP-8")
            self.assertIn(("e3c2ff7999bd66ad", "Stocky"), slots_meta["Torso"])
            self.assertIn(("d438f72d512e082e", "Slim"), slots_meta["Torso"])

            unit_sets = dict(iter_armor_unit_sets(cfg))
            self.assertEqual(
                _detect_armor_code_from_units(
                    cfg, {"e3c2ff7999bd66ad", "d6c5c1ee4539731b", "06f38b0d9d35bc43"}
                ),
                "DP-8",
            )
            self.assertIn("510291bd9b94c994", unit_sets["DP-8"])

            closure = _load_ias_stock_closure_units(cfg, "body", "d2fde496226be96f", "a9a71fe7")
            self.assertEqual(
                set(closure),
                {
                    "e3c2ff7999bd66ad",
                    "d6c5c1ee4539731b",
                    "06f38b0d9d35bc43",
                    "d438f72d512e082e",
                    "837bff315fd8ebbb",
                    "dcca64e0589fdc5a",
                },
            )

            block_63, names_63, _ = _load_ias_source_table_63(cfg)
            self.assertEqual(len(block_63), 63 * 120)
            self.assertEqual(len(names_63), 63)
            # Bundled reference table carries real non-zero boss translation (unlike zeroed identity)
            boss_idx = names_63.index("boss")
            boss_xyz = struct.unpack_from("<12f", block_63, boss_idx * 120 + 72)
            self.assertNotEqual((boss_xyz[3], boss_xyz[7], boss_xyz[11]), (0.0, 0.0, 0.0))

            bone_names = _load_bone_name_by_hash(cfg, ["custom_hair_1"])
            self.assertEqual(bone_names[123456], "extra_cape_01")
            self.assertIn("custom_hair_1", bone_names.values())

    def test_append_free_point_units_adds_unique_off_targets(self) -> None:
        published = {
            "4a2023061dc5feb2": ("935e9248ac49c8c9", "Hips"),
            "e6b1a265acdc64f4": ("8285a0e155055f05", "Hips"),
        }
        roles = {"4a2023061dc5feb2": "outfit_skirt", "e6b1a265acdc64f4": "outfit_skirt"}
        free_parts = plan_free_parts(["skirt"], published, labels_by_source=roles)
        patch_entries: list[PatchEntryPayload] = []
        extra_ids = [0x1111111111111111]
        appended = append_free_point_units(
            "0123456789abcdef0123456789abcdef",
            "1434ec7cf0edf1bc",
            patch_entries,
            extra_ids,
            b"POINT_TOC",
            b"POINT_GPU",
            free_parts,
        )
        self.assertEqual(len(appended), 2)
        self.assertEqual(len(patch_entries), 2)
        self.assertTrue(all(e.type_id == TYPE_UNIT and e.toc_data == b"POINT_TOC" for e in patch_entries))
        expected_p0 = _ias_sdk_point_unit_id("0123456789abcdef0123456789abcdef", "1434ec7cf0edf1bc", "4a2023061dc5feb2")
        self.assertIn(expected_p0, extra_ids)
        # Re-running is idempotent
        self.assertEqual(
            append_free_point_units(
                "0123456789abcdef0123456789abcdef",
                "1434ec7cf0edf1bc",
                patch_entries,
                extra_ids,
                b"POINT_TOC",
                b"POINT_GPU",
                free_parts,
            ),
            [],
        )

    def test_write_irpack_archive_includes_root_icon_and_mod_info(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            jpg_icon = td / "prev.jpg"
            Image.new("RGB", (16, 16), (255, 0, 0)).save(jpg_icon, format="JPEG")
            cfg = ProjectConfig()
            cfg.hd2.author = "Alice"
            irpack = td / "out.hd2irpack.zip"
            mg = json.dumps({"schema": "HD2RuntimeGroup1", "members": []}).encode("utf-8")
            write_irpack_archive(irpack, mg, {"HD2IndependentRig/a.rigbin": b"RIG"}, cfg, jpg_icon)

            with zipfile.ZipFile(irpack) as zf:
                names = set(zf.namelist())
                self.assertIn("mod_info.json", names)
                self.assertIn("icon.png", names)
                self.assertNotIn("HD2IndependentRig/icon.png", names)
                info = json.loads(zf.read("mod_info.json").decode("utf-8"))
                self.assertEqual(info, {"schema": "HD2ModInfo1", "author": "Alice"})
                self.assertTrue(zf.read("icon.png").startswith(b"\x89PNG"))

    def test_parse_cli_json_and_convert_to_ias2_package(self) -> None:
        self.assertEqual(_parse_cli_json('log line\n[{"kind": "ready"}]'), {"kind": "ready"})
        self.assertEqual(_parse_cli_json('log\n{"mode": "manifeststrict"}'), {"mode": "manifeststrict"})

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            exe = td / "hd2mod.exe"
            exe.write_bytes(b"")
            raw_patch = td / "raw_patch.zip"
            irpack = td / "raw.hd2irpack.zip"
            raw_patch.write_bytes(b"patch")
            irpack.write_bytes(b"rig")
            out_zip = td / "final_ias2.zip"
            out_zip.write_bytes(b"stale")  # Must be atomically replaced via temp output

            cfg = ProjectConfig()
            cfg.paths.hd2mod_exe = str(exe)
            cfg.paths.hd2_manager_root = str(td / "mgr")
            cfg.paths.ias_root = str(td / "ias")

            calls: list[list[str]] = []

            def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
                calls.append(cmd)
                if cmd[1:3] == ["ias", "convert2"]:
                    out_arg = Path(cmd[cmd.index("--output") + 1])
                    self.assertFalse(out_arg.exists())
                    out_arg.write_bytes(b"IAS2_ZIP")
                    return subprocess.CompletedProcess(cmd, 0, "转换完成\n", "")
                if cmd[1:3] == ["ias", "inspect2"]:
                    return subprocess.CompletedProcess(cmd, 0, json.dumps([{"path": str(out_zip), "kind": "ready"}]), "")
                if cmd[1:3] == ["import", "inspect"]:
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        json.dumps({"import": {"mode": "manifeststrict", "diagnostics": [{"isBlocking": False}]}}),
                        "",
                    )
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with patch("skyrim_to_hd2.ias_exporter.subprocess.run", side_effect=fake_run):
                res = convert_to_ias2_package(cfg, raw_patch, irpack, out_zip)

            self.assertTrue(res["ok"])
            self.assertEqual(out_zip.read_bytes(), b"IAS2_ZIP")
            self.assertEqual(len(calls), 3)

    def test_resolve_import_sources_prefers_ias2(self) -> None:
        cfg = ProjectConfig()
        cfg.hd2.import_target = "auto"
        picks = resolve_import_sources(
            cfg,
            mode="both",
            ias2_zip="out/a_ias2.zip",
            ias_patch_zip="out/a_patch.zip",
            native_zip="out/a_native.zip",
            prereq_zip="out/a_prereq.zip",
        )
        self.assertEqual([p.as_posix() for p in picks], ["out/a_ias2.zip", "out/a_prereq.zip"])

        cfg.hd2.import_target = "all"
        picks_all = resolve_import_sources(
            cfg,
            mode="both",
            ias2_zip="out/a_ias2.zip",
            ias_patch_zip="out/a_patch.zip",
            native_zip="out/a_native.zip",
        )
        self.assertEqual([p.as_posix() for p in picks_all], ["out/a_native.zip", "out/a_ias2.zip"])


if __name__ == "__main__":
    unittest.main()
