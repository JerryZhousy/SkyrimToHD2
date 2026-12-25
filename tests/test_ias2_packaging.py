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
from skyrim_to_hd2.hd2_bridge import (
    _is_ias2_ready_zip,
    _ias_role_notes,
    backfill_ias2_role_tags,
    resolve_import_sources,
    tag_ias2_role_nodes,
)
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

    def test_convert2_adapts_renamed_rig_and_client_flags_from_help(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            exe = td / "hd2mod.exe"
            exe.write_bytes(b"")
            raw_patch = td / "raw_patch.zip"
            irpack = td / "raw.hd2irpack.zip"
            raw_patch.write_bytes(b"patch")
            irpack.write_bytes(b"rig")
            out_zip = td / "final_ias2.zip"

            cfg = ProjectConfig()
            cfg.paths.hd2mod_exe = str(exe)
            cfg.paths.hd2_manager_root = str(td / "mgr")
            cfg.paths.ias_root = str(td / "ias")

            calls: list[list[str]] = []

            def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
                calls.append(cmd)
                if cmd[1:4] == ["ias", "convert2", "--help"]:
                    help_out = (
                        "用法: hd2mod ias convert2 <model> [选项]\n"
                        "  --irpack <path>       独立骨骼包 (.hd2irpack.zip)\n"
                        "  --output <path>       输出文件路径\n"
                        "  --ias-root <dir>      IAS 客户端目录\n"
                        "  --manager-root <dir>  管理器根目录\n"
                    )
                    return subprocess.CompletedProcess(cmd, 0, help_out, "")
                if cmd[1:3] == ["ias", "convert2"]:
                    if "--rig" in cmd:
                        return subprocess.CompletedProcess(cmd, 2, "", "错误 [UnknownOption]：不支持的参数：--rig\n")
                    self.assertIn("--irpack", cmd)
                    self.assertIn("--ias-root", cmd)
                    self.assertNotIn("--client", cmd)
                    out_arg = Path(cmd[cmd.index("--output") + 1])
                    out_arg.write_bytes(b"IAS2_RENAMED")
                    return subprocess.CompletedProcess(cmd, 0, "ok\n", "")
                if cmd[1:3] == ["ias", "inspect2"]:
                    if "--client" in cmd:
                        return subprocess.CompletedProcess(cmd, 2, "", "错误 [UnknownOption]：不支持的参数：--client\n")
                    if "--help" in cmd:
                        return subprocess.CompletedProcess(
                            cmd, 0, "用法: hd2mod ias inspect2 <zip> --ias-root <dir> --manager-root <dir> --json\n", ""
                        )
                    self.assertIn("--ias-root", cmd)
                    return subprocess.CompletedProcess(cmd, 0, json.dumps([{"kind": "ready"}]), "")
                if cmd[1:3] == ["import", "inspect"]:
                    return subprocess.CompletedProcess(
                        cmd, 0, json.dumps({"import": {"mode": "manifeststrict", "diagnostics": []}}), ""
                    )
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with patch("skyrim_to_hd2.ias_exporter.subprocess.run", side_effect=fake_run):
                res = convert_to_ias2_package(cfg, raw_patch, irpack, out_zip)

            self.assertTrue(res["ok"], res)
            self.assertEqual(out_zip.read_bytes(), b"IAS2_RENAMED")
            self.assertIn("--irpack", res["convert"]["args"])
            self.assertIn("convert_help", res)
            self.assertEqual(len(res["convert_attempts"]), 2)

    def test_convert2_falls_back_to_two_positionals_and_drops_unknown_client(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            exe = td / "hd2mod.exe"
            exe.write_bytes(b"")
            raw_patch = td / "raw_patch.zip"
            irpack = td / "raw.hd2irpack.zip"
            raw_patch.write_bytes(b"patch")
            irpack.write_bytes(b"rig")
            out_zip = td / "final_ias2.zip"

            cfg = ProjectConfig()
            cfg.paths.hd2mod_exe = str(exe)
            cfg.paths.hd2_manager_root = str(td / "mgr")
            cfg.paths.ias_root = str(td / "ias")

            def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
                if "--help" in cmd or "-h" in cmd or (len(cmd) > 1 and cmd[1] == "help"):
                    return subprocess.CompletedProcess(cmd, 2, "", "错误 [UnknownOption]：不支持的参数：--help\n")
                if cmd[1:3] == ["ias", "convert2"]:
                    if "--rig" in cmd:
                        return subprocess.CompletedProcess(cmd, 2, "", "错误 [UnknownOption]：不支持的参数：--rig\n")
                    if "--client" in cmd:
                        return subprocess.CompletedProcess(cmd, 2, "", "错误 [UnknownOption]：不支持的参数：--client\n")
                    self.assertEqual(cmd[3:5], [str(raw_patch), str(irpack)])
                    out_arg = Path(cmd[cmd.index("--output") + 1])
                    out_arg.write_bytes(b"IAS2_POS2")
                    return subprocess.CompletedProcess(cmd, 0, "ok\n", "")
                if cmd[1:3] == ["ias", "inspect2"]:
                    if "--client" in cmd:
                        return subprocess.CompletedProcess(cmd, 2, "", "错误 [UnknownOption]：不支持的参数：--client\n")
                    return subprocess.CompletedProcess(cmd, 0, json.dumps([{"kind": "ready"}]), "")
                if cmd[1:3] == ["import", "inspect"]:
                    return subprocess.CompletedProcess(
                        cmd, 0, json.dumps({"import": {"mode": "manifeststrict"}}), ""
                    )
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with patch("skyrim_to_hd2.ias_exporter.subprocess.run", side_effect=fake_run):
                res = convert_to_ias2_package(cfg, raw_patch, irpack, out_zip)

            self.assertTrue(res["ok"], res)
            self.assertEqual(out_zip.read_bytes(), b"IAS2_POS2")
            self.assertNotIn("--client", res["convert"]["args"])

    def test_convert2_stops_on_real_conversion_error_and_records_help(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            exe = td / "hd2mod.exe"
            exe.write_bytes(b"")
            raw_patch = td / "raw_patch.zip"
            irpack = td / "raw.hd2irpack.zip"
            raw_patch.write_bytes(b"patch")
            irpack.write_bytes(b"rig")
            out_zip = td / "final_ias2.zip"

            cfg = ProjectConfig()
            cfg.paths.hd2mod_exe = str(exe)
            cfg.paths.hd2_manager_root = str(td / "mgr")
            cfg.paths.ias_root = str(td / "ias")

            convert_calls = 0

            def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
                nonlocal convert_calls
                if cmd[1:4] == ["ias", "convert2", "--help"]:
                    return subprocess.CompletedProcess(
                        cmd, 0, "用法: hd2mod ias convert2 <model> --rig-pack <irpack> --output <zip>\n", ""
                    )
                if cmd[1:3] == ["ias", "convert2"]:
                    convert_calls += 1
                    if "--rig" in cmd:
                        return subprocess.CompletedProcess(cmd, 2, "", "错误 [UnknownOption]：不支持的参数：--rig\n")
                    return subprocess.CompletedProcess(cmd, 1, "", "KeyError: IAS 路由在模型中找不到对应部件\n")
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with patch("skyrim_to_hd2.ias_exporter.subprocess.run", side_effect=fake_run):
                res = convert_to_ias2_package(cfg, raw_patch, irpack, out_zip)

            self.assertFalse(res["ok"])
            self.assertEqual(convert_calls, 2)
            self.assertIn("KeyError", res["error"])
            self.assertIn("--rig-pack", res["error"])
            self.assertIn("--rig-pack", res["convert_help"])

    def test_convert2_retries_without_client_on_stock_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            exe = td / "hd2mod.exe"
            exe.write_bytes(b"")
            raw_patch = td / "raw_patch.zip"
            irpack = td / "raw.hd2irpack.zip"
            raw_patch.write_bytes(b"patch")
            irpack.write_bytes(b"rig")
            out_zip = td / "final_ias2.zip"

            cfg = ProjectConfig()
            cfg.paths.hd2mod_exe = str(exe)
            cfg.paths.hd2_manager_root = str(td / "mgr")
            cfg.paths.ias_root = str(td / "old_ias")

            calls: list[list[str]] = []

            def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
                calls.append(cmd)
                if cmd[1:3] == ["ias", "convert2"]:
                    if "--client" in cmd:
                        return subprocess.CompletedProcess(
                            cmd,
                            2,
                            "",
                            "System.IO.InvalidDataException: 游戏内的原版装备与转换器参考版本不同，请选择配套离线装备库。\n",
                        )
                    out_arg = Path(cmd[cmd.index("--output") + 1])
                    out_arg.write_bytes(b"IAS2_BUILTIN")
                    return subprocess.CompletedProcess(cmd, 0, "ok\n", "")
                if cmd[1:3] == ["ias", "inspect2"]:
                    self.assertNotIn("--client", cmd)
                    return subprocess.CompletedProcess(cmd, 0, json.dumps([{"kind": "ready"}]), "")
                if cmd[1:3] == ["import", "inspect"]:
                    return subprocess.CompletedProcess(
                        cmd, 0, json.dumps({"import": {"mode": "manifeststrict"}}), ""
                    )
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with patch("skyrim_to_hd2.ias_exporter.subprocess.run", side_effect=fake_run):
                res = convert_to_ias2_package(cfg, raw_patch, irpack, out_zip)

            self.assertTrue(res["ok"], res)
            self.assertEqual(out_zip.read_bytes(), b"IAS2_BUILTIN")
            self.assertNotIn("--client", res["convert"]["args"])
            self.assertEqual(len(res["convert_attempts"]), 2)

    def test_builtin_unpacked_ias_worker_fallback_and_stale_ias_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            exe = td / "hd2mod.exe"
            exe.write_bytes(b"")
            mgr = td / "mgr"
            wz = _make_worker_zip(td / "tmp_src")
            unpacked = mgr / "ias" / "worker"
            unpacked.mkdir(parents=True)
            with zipfile.ZipFile(wz) as zf:
                zf.extractall(unpacked)

            cfg = ProjectConfig()
            cfg.paths.hd2mod_exe = str(exe)
            cfg.paths.hd2_manager_root = str(mgr)
            # Simulate legacy ias_root removed from disk while HD2ModManager\ias\worker exists.
            cfg.paths.ias_root = str(td / "deleted_standalone_ias")
            _ias_catalog_cache.clear()

            self.assertEqual(resolve_ias_output_format(cfg), "v2")
            armors = list_ias_armors(cfg)
            self.assertEqual([a["code"] for a in armors], ["DP-8"])
            target = resolve_ias_armor(cfg, "DP-8")
            self.assertEqual(target.body_archive, "d2fde496226be96f")
            bone_names = _load_bone_name_by_hash(cfg, ["custom_hair_1"])
            self.assertEqual(bone_names[123456], "extra_cape_01")

            raw_patch = td / "raw_patch.zip"
            irpack = td / "raw.hd2irpack.zip"
            raw_patch.write_bytes(b"patch")
            irpack.write_bytes(b"rig")
            out_zip = td / "final_ias2.zip"

            def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
                self.assertNotIn("--client", cmd)
                if cmd[1:3] == ["ias", "convert2"]:
                    Path(cmd[cmd.index("--output") + 1]).write_bytes(b"IAS2_UNPACKED")
                    return subprocess.CompletedProcess(cmd, 0, "ok\n", "")
                if cmd[1:3] == ["ias", "inspect2"]:
                    return subprocess.CompletedProcess(cmd, 0, json.dumps([{"kind": "ready"}]), "")
                if cmd[1:3] == ["import", "inspect"]:
                    return subprocess.CompletedProcess(
                        cmd, 0, json.dumps({"import": {"mode": "manifeststrict"}}), ""
                    )
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with patch("skyrim_to_hd2.ias_exporter.subprocess.run", side_effect=fake_run):
                res = convert_to_ias2_package(cfg, raw_patch, irpack, out_zip)
            self.assertTrue(res["ok"], res)
            self.assertEqual(out_zip.read_bytes(), b"IAS2_UNPACKED")


class TestIas2RoleTagging(unittest.TestCase):
    """A ready `*_ias2.zip` imported through `hd2mod import apply` must be tagged as an IAS role.

    HD2ModManager's IAS page only lists nodes whose notes start with `[IAS 2.0 角色 <node-id:N>]`
    (or roles registered with a companion pack); the plain import path writes neither, so the
    build has to add the prefix itself right after a successful apply.
    """

    def _make_zip(self, path: Path, manifest: dict, extra: tuple[str, ...] = ()) -> Path:
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False))
            for name in extra:
                zf.writestr(name, b"x")
        return path

    def test_role_notes_prefix_is_idempotent(self) -> None:
        node_id = "f0c36642-2906-498d-8b8e-bd70082c3186"
        notes = _ias_role_notes("配合 IAS Patch 前置与物理解算 RC3.7.20 以上使用。", node_id)
        self.assertEqual(
            notes,
            "[IAS 2.0 角色 f0c366422906498d8b8ebd70082c3186] 配合 IAS Patch 前置与物理解算 RC3.7.20 以上使用。",
        )
        self.assertEqual(_ias_role_notes(notes, node_id), notes)
        self.assertEqual(_ias_role_notes("", node_id), "[IAS 2.0 角色 f0c366422906498d8b8ebd70082c3186]")
        self.assertEqual(_ias_role_notes(None, node_id), "[IAS 2.0 角色 f0c366422906498d8b8ebd70082c3186]")

    def test_ready_package_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ready_manifest = {
                "Version": 1,
                "Guid": "087f7ada-2fd6-5191-b3be-c06a4e185164",
                "Name": "evilfall_re_b_milltina_cyber (DP-8) Patch",
                "Options": [{"Name": "启用", "Include": ["Addon"]}],
                "Description": "配合 IAS Patch 前置与物理解算 RC3.7.20 以上使用。",
            }
            native_manifest = {
                "Version": 1,
                "Guid": "12a8511c-2b38-5e4e-813b-0adaca4f5ce8",
                "Name": "evilfall_re_b_milltina_cyber (DP-8 Native)",
            }
            ready = self._make_zip(root / "x.zip", ready_manifest, ("Addon/9ba626afa44a3aa3.patch_0",))
            native = self._make_zip(root / "x_native.zip", native_manifest, ("9ba626afa44a3aa3.patch_0",))
            named = self._make_zip(root / "x_ias2.zip", native_manifest)
            self.assertTrue(_is_ias2_ready_zip(ready))
            self.assertFalse(_is_ias2_ready_zip(native))
            self.assertTrue(_is_ias2_ready_zip(named))

    def test_tags_imported_root_node_and_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lib = root / "mods"
            node_dir = lib / "my_outfit_UF-16_ias2"
            node_dir.mkdir(parents=True)
            root_id = "f0c36642-2906-498d-8b8e-bd70082c3186"
            opt_id = "75eb750e-a941-4a61-ae13-7c4793e34026"
            guid = "be5b2efa-29c5-5bb2-8cf3-64c91b91eeda"
            desc = "配合 IAS Patch 前置与物理解算 RC3.7.20 以上使用。"
            library = {
                "version": 1,
                "savedUtc": "2026-12-17T20:00:00+00:00",
                "nodes": {
                    root_id: {
                        "id": root_id,
                        "relativePath": "my_outfit_UF-16_ias2",
                        "metadata": {
                            "name": "my_outfit (UF-16) Patch",
                            "notes": desc,
                            "createdUtc": "2026-12-14T20:46:29+00:00",
                            "kind": "standard",
                            "sourcePackageGuid": guid,
                            "sourcePackagePath": None,
                        },
                        "children": [],
                    },
                    opt_id: {
                        "id": opt_id,
                        "relativePath": "my_outfit_UF-16_ias2-Addon",
                        "metadata": {
                            "name": "启用",
                            "notes": "",
                            "createdUtc": "2026-12-14T20:46:29+00:00",
                            "kind": "option",
                            "sourcePackageGuid": guid,
                            "sourcePackagePath": "option:0",
                        },
                        "children": [],
                    },
                },
            }
            (lib / "library.json").write_text(json.dumps(library, ensure_ascii=False, indent=2), encoding="utf-8")
            sidecar = node_dir / ".hd2modmanager-mod.json"
            sidecar.write_text(
                json.dumps({"schema": "hd2mod.mod/1", "id": root_id.replace("-", ""), "name": "my_outfit (UF-16) Patch", "notes": desc}),
                encoding="utf-8",
            )
            z = self._make_zip(
                root / "my_outfit_UF-16_ias2.zip",
                {
                    "Version": 1,
                    "Guid": guid,
                    "Name": "my_outfit (UF-16) Patch",
                    "Options": [{"Name": "启用", "Include": ["Addon"]}],
                    "Description": desc,
                },
                ("Addon/9ba626afa44a3aa3.patch_0",),
            )
            apply_json = {"ok": True, "applied": {"libraryRoot": str(lib), "importedNodeIds": [root_id, opt_id]}}
            cfg = ProjectConfig()
            info = tag_ias2_role_nodes(cfg, z, apply_json)
            self.assertEqual(info["error"], None, info)
            self.assertEqual([t["id"] for t in info["tagged"]], [root_id])
            saved = json.loads((lib / "library.json").read_text(encoding="utf-8"))
            self.assertEqual(
                saved["nodes"][root_id]["metadata"]["notes"],
                f"[IAS 2.0 角色 {root_id.replace('-', '')}] {desc}",
            )
            self.assertEqual(saved["nodes"][opt_id]["metadata"]["notes"], "")
            side = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(side["notes"], saved["nodes"][root_id]["metadata"]["notes"])

            # Second run on the same node is a no-op (already tagged).
            again = tag_ias2_role_nodes(cfg, z, apply_json)
            self.assertEqual(again["tagged"], [])

    def test_skips_non_ias2_and_duplicate_role_sibling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lib = root / "mods"
            lib.mkdir()
            guid = "be5b2efa-29c5-5bb2-8cf3-64c91b91eeda"
            old_role = "be5b2efa-29c5-5bb2-8cf3-64c91b91eeda"
            new_plain = "f0c36642-2906-498d-8b8e-bd70082c3186"
            desc = "配合 IAS Patch 前置与物理解算 RC3.7.20 以上使用。"
            library = {
                "version": 1,
                "savedUtc": "2026-12-17T20:00:00+00:00",
                "nodes": {
                    old_role: {
                        "id": old_role,
                        "relativePath": "old_role",
                        "metadata": {
                            "name": "my_outfit (UF-16) Patch",
                            "notes": f"[IAS 2.0 角色 {old_role.replace('-', '')}] {desc}",
                            "createdUtc": "2026-12-08T16:04:48+00:00",
                            "kind": "standard",
                            "sourcePackageGuid": guid,
                            "sourcePackagePath": None,
                        },
                        "children": [],
                    },
                    new_plain: {
                        "id": new_plain,
                        "relativePath": "new_plain",
                        "metadata": {
                            "name": "my_outfit (UF-16) Patch",
                            "notes": desc,
                            "createdUtc": "2026-12-14T20:46:29+00:00",
                            "kind": "standard",
                            "sourcePackageGuid": guid,
                            "sourcePackagePath": None,
                        },
                        "children": [],
                    },
                },
            }
            (lib / "library.json").write_text(json.dumps(library, ensure_ascii=False, indent=2), encoding="utf-8")
            ready = self._make_zip(
                root / "my_outfit_UF-16_ias2.zip",
                {
                    "Version": 1,
                    "Guid": guid,
                    "Name": "my_outfit (UF-16) Patch",
                    "Options": [{"Name": "启用", "Include": ["Addon"]}],
                    "Description": desc,
                },
                ("Addon/9ba626afa44a3aa3.patch_0",),
            )
            native = self._make_zip(
                root / "my_outfit_UF-16_native.zip",
                {"Version": 1, "Guid": guid, "Name": "my_outfit (UF-16) Native"},
                ("9ba626afa44a3aa3.patch_0",),
            )
            apply_json = {"ok": True, "applied": {"libraryRoot": str(lib), "importedNodeIds": [new_plain]}}
            cfg = ProjectConfig()
            self.assertIn("not an IAS 2.0", tag_ias2_role_nodes(cfg, native, apply_json)["skipped"])
            dup = tag_ias2_role_nodes(cfg, ready, apply_json)
            self.assertEqual(dup["tagged"], [])
            self.assertIn(old_role, dup["skipped"])
            saved = json.loads((lib / "library.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["nodes"][new_plain]["metadata"]["notes"], desc)

    def _library_with_plain_node(self, lib: Path) -> tuple[str, str, str]:
        root_id = "f0c36642-2906-498d-8b8e-bd70082c3186"
        opt_id = "75eb750e-a941-4a61-ae13-7c4793e34026"
        guid = "be5b2efa-29c5-5bb2-8cf3-64c91b91eeda"
        desc = "配合 IAS Patch 前置与物理解算 RC3.7.20 以上使用。"
        node_dir = lib / "my_outfit_UF-16_ias2"
        node_dir.mkdir(parents=True, exist_ok=True)
        library = {
            "version": 1,
            "savedUtc": "2026-12-17T20:00:00+00:00",
            "nodes": {
                root_id: {
                    "id": root_id,
                    "relativePath": "my_outfit_UF-16_ias2",
                    "metadata": {
                        "name": "my_outfit (UF-16) Patch",
                        "notes": desc,
                        "createdUtc": "2026-12-14T20:46:29+00:00",
                        "kind": "standard",
                        "sourcePackageGuid": guid,
                        "sourcePackagePath": None,
                    },
                    "children": [],
                },
                opt_id: {
                    "id": opt_id,
                    "relativePath": "my_outfit_UF-16_ias2-Addon",
                    "metadata": {
                        "name": "启用",
                        "notes": "",
                        "createdUtc": "2026-12-14T20:46:29+00:00",
                        "kind": "option",
                        "sourcePackageGuid": guid,
                        "sourcePackagePath": "option:0",
                    },
                    "children": [],
                },
            },
        }
        (lib / "library.json").write_text(json.dumps(library, ensure_ascii=False, indent=2), encoding="utf-8")
        (node_dir / ".hd2modmanager-mod.json").write_text(
            json.dumps({"schema": "hd2mod.mod/1", "id": root_id.replace("-", ""), "name": "my_outfit (UF-16) Patch", "notes": desc}),
            encoding="utf-8",
        )
        return root_id, opt_id, guid

    def test_import_flow_tags_ias2_after_apply(self) -> None:
        from skyrim_to_hd2 import hd2_bridge

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lib = root / "mods"
            root_id, opt_id, guid = self._library_with_plain_node(lib)
            desc = "配合 IAS Patch 前置与物理解算 RC3.7.20 以上使用。"
            z = self._make_zip(
                root / "my_outfit_UF-16_ias2.zip",
                {
                    "Version": 1,
                    "Guid": guid,
                    "Name": "my_outfit (UF-16) Patch",
                    "Options": [{"Name": "启用", "Include": ["Addon"]}],
                    "Description": desc,
                },
                ("Addon/9ba626afa44a3aa3.patch_0",),
            )
            out_dir = root / "out"
            out_dir.mkdir()
            cfg = ProjectConfig()
            cfg.paths.hd2mod_exe = str(root / "hd2mod.exe")
            (root / "hd2mod.exe").write_bytes(b"")
            cfg.paths.hd2_manager_root = str(root / "mgr")
            cfg.hd2.import_replace = False
            cfg.hd2.confirm_import = True
            apply_proj = {"ok": True, "applied": {"libraryRoot": str(lib), "importedNodeIds": [root_id, opt_id]}}

            def fake_run(_exe: Path, args: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
                if args[:2] == ["import", "inspect"]:
                    return subprocess.CompletedProcess(args, 0, json.dumps({"import": {"mode": "manifeststrict"}}), "")
                if args[:2] == ["import", "plan"]:
                    Path(args[args.index("--output") + 1]).write_text("{}", encoding="utf-8")
                    return subprocess.CompletedProcess(args, 0, "{}", "")
                if args[:2] == ["import", "validate"]:
                    return subprocess.CompletedProcess(args, 0, json.dumps({"ok": True}), "")
                if args[:2] == ["import", "apply"]:
                    return subprocess.CompletedProcess(args, 0, json.dumps(apply_proj), "")
                raise AssertionError(args)

            summary: dict[str, object] = {"sources": [], "applied": False, "skipped": None}
            with patch.object(hd2_bridge, "_run_hd2mod", side_effect=fake_run):
                hd2_bridge._import_into_library(cfg, [z], out_dir, "", summary)

            self.assertTrue(summary["applied"])
            self.assertEqual([r["id"] for r in summary["ias_roles"]], [root_id])
            saved = json.loads((lib / "library.json").read_text(encoding="utf-8"))
            self.assertEqual(
                saved["nodes"][root_id]["metadata"]["notes"],
                f"[IAS 2.0 角色 {root_id.replace('-', '')}] {desc}",
            )

    def test_backfill_tags_plain_nodes_and_skips_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lib = root / "mods"
            root_id, _opt_id, _guid = self._library_with_plain_node(lib)
            cfg = ProjectConfig()
            cfg.paths.hd2_mods_library = str(lib)
            info = backfill_ias2_role_tags(cfg)
            self.assertEqual(info["error"], None, info)
            self.assertEqual([t["id"] for t in info["tagged"]], [root_id])
            saved = json.loads((lib / "library.json").read_text(encoding="utf-8"))
            self.assertTrue(saved["nodes"][root_id]["metadata"]["notes"].startswith("[IAS 2.0 角色 "))
            # Re-running is a no-op because the node is tagged now.
            self.assertEqual(backfill_ias2_role_tags(cfg)["tagged"], [])


if __name__ == "__main__":
    unittest.main()
