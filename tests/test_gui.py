"""Unit tests for GUI helpers, disclaimer dialog contract, and CLI entry point."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from skyrim_to_hd2.cli import _build_parser
from skyrim_to_hd2.config import ProjectConfig
from skyrim_to_hd2.gui import (
    DISCLAIMER_BODY,
    DISCLAIMER_TITLE,
    _safe_float,
    _safe_int,
    _split_csv,
    discover_config_files,
    find_preview_images,
    update_dotenv_file,
)
from skyrim_to_hd2.selector import apply_part_selection


class TestGuiHelpers(unittest.TestCase):
    def test_disclaimer_content_mentions_permission_credit_and_liability(self) -> None:
        self.assertIn("免责声明", DISCLAIMER_TITLE)
        self.assertIn("首次", DISCLAIMER_TITLE)
        self.assertIn("不再重复", DISCLAIMER_BODY)
        self.assertIn("征得原作者明确同意", DISCLAIMER_BODY)
        self.assertIn("Obtain explicit permission", DISCLAIMER_BODY)
        self.assertIn("SkyrimToHD2", DISCLAIMER_BODY)
        self.assertIn("https://github.com/JerryZhousy/SkyrimToHD2", DISCLAIMER_BODY)
        self.assertIn("自行承担", DISCLAIMER_BODY)

    def test_disclaimer_acceptance_persists_per_version(self) -> None:
        import os
        from unittest import mock
        from skyrim_to_hd2.disclaimer import (
            DISCLAIMER_VERSION,
            is_disclaimer_accepted,
            record_disclaimer_acceptance,
            reset_disclaimer_acceptance,
        )

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"SKYRIM_TO_HD2_STATE_DIR": tmp}):
                self.assertFalse(is_disclaimer_accepted())
                saved = record_disclaimer_acceptance("test")
                self.assertTrue(saved.is_file())
                self.assertTrue(is_disclaimer_accepted())
                self.assertFalse(is_disclaimer_accepted(version="9999-01-01"))
                self.assertTrue(is_disclaimer_accepted(version=DISCLAIMER_VERSION))
                self.assertTrue(reset_disclaimer_acceptance())
                self.assertFalse(is_disclaimer_accepted())

    def test_cli_gui_subcommand_parses(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["gui"])
        self.assertEqual(args.cmd, "gui")
        self.assertIsNone(args.config)
        args_cfg = parser.parse_args(["gui", "-c", "configs/example_hd2mod.example.json"])
        self.assertEqual(args_cfg.cmd, "gui")
        self.assertEqual(args_cfg.config, "configs/example_hd2mod.example.json")

    def test_update_dotenv_preserves_comments_and_other_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_text("# comment\nKEEP_ME=123\nSKYRIM_TO_HD2_MO2_ROOT=old\n", encoding="utf-8")
            update_dotenv_file(
                env,
                {
                    "SKYRIM_TO_HD2_MO2_ROOT": "E:/MO2",
                    "SKYRIM_TO_HD2_BLENDER_EXE": "E:/Blender/blender.exe",
                },
            )
            content = env.read_text(encoding="utf-8")
        self.assertIn("# comment", content)
        self.assertIn("KEEP_ME=123", content)
        self.assertIn("SKYRIM_TO_HD2_MO2_ROOT=E:/MO2", content)
        self.assertIn("SKYRIM_TO_HD2_BLENDER_EXE=E:/Blender/blender.exe", content)
        self.assertNotIn("=old", content)

    def test_parsing_helpers(self) -> None:
        self.assertEqual(_split_csv(" jacket , belt , ,"), ["jacket", "belt"])
        self.assertAlmostEqual(_safe_float("1.25", 0.0), 1.25)
        self.assertAlmostEqual(_safe_float("bad", 3.2), 3.2)
        self.assertEqual(_safe_int("2048", 1024), 2048)
        self.assertEqual(_safe_int("nope", 720), 720)

    def test_cli_doctor_command_and_json_report(self) -> None:
        import io
        import json
        from contextlib import redirect_stdout
        from skyrim_to_hd2.cli import main

        parser = _build_parser()
        self.assertEqual(parser.parse_args(["doctor", "--json"]).cmd, "doctor")
        self.assertEqual(parser.parse_args(["check-env"]).cmd, "check-env")
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["doctor", "--json"])
        self.assertEqual(rc, 0)
        rep = json.loads(buf.getvalue())
        self.assertEqual(rep["name"], "SkyrimToHD2")
        self.assertTrue(rep["core_ok"])
        self.assertIn("paths", rep)
        self.assertTrue(rep["bundled_hd2sdk_ce"])

    def test_config_validation_and_cli_validate(self) -> None:
        import io
        import json
        from contextlib import redirect_stdout
        from skyrim_to_hd2.cli import main

        cfg = ProjectConfig()
        cfg.body.preset = "hd2_mod"
        cfg.body.base_hd2_mod = ""
        cfg.materials.emissive_anim_mode = "invalid_mode"
        issues = cfg.validate(check_paths=False)
        fields = {i.field for i in issues if i.level == "error"}
        self.assertIn("body.base_hd2_mod", fields)
        self.assertIn("materials.emissive_anim_mode", fields)

        cfg_ok = ProjectConfig()
        cfg_ok.body.preset = "hd2_mod"
        cfg_ok.body.base_hd2_mod = "dummy_mod"
        cfg_ok.outfit.mod_dir = "dummy_outfit"
        self.assertFalse(any(i.level == "error" for i in cfg_ok.validate(check_paths=False)))

        with tempfile.TemporaryDirectory() as tmp:
            p = cfg_ok.save(Path(tmp) / "ok.json")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["validate", "-c", str(p), "--no-path-check", "--json"])
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
            self.assertTrue(rep["ok"])

    def test_selector_avoids_substring_collision(self) -> None:
        parts = [
            {"index": 1, "label": "Ear B", "path": "E:/mods/Ear B.nif"},
            {"index": 2, "label": "Ear BH", "path": "E:/mods/Ear BH.nif"},
            {"index": 3, "label": "Skirt", "path": "E:/mods/Skirt.nif"},
        ]
        # Colliding exclusion ("Ear B" is substring of "Ear BH") -> exact include_nifs
        cfg1 = ProjectConfig()
        kept1 = apply_part_selection(cfg1, parts, {1})
        self.assertEqual([p["label"] for p in kept1], ["Ear BH", "Skirt"])
        self.assertEqual(cfg1.outfit.exclude_nifs, [])
        self.assertEqual(cfg1.outfit.include_nifs, ["E:/mods/Ear BH.nif", "E:/mods/Skirt.nif"])

        # Non-colliding exclusion -> compact exclude_nifs
        cfg2 = ProjectConfig()
        kept2 = apply_part_selection(cfg2, parts, {3})
        self.assertEqual([p["label"] for p in kept2], ["Ear B", "Ear BH"])
        self.assertEqual(cfg2.outfit.exclude_nifs, ["Skirt"])
        self.assertEqual(cfg2.outfit.include_nifs, [])

    def test_gui_discovery_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "b.example.json").write_text("{}", encoding="utf-8")
            (root / "a.json").write_text("{}", encoding="utf-8")
            (root / "out_preview_hd2.png").write_bytes(b"png")
            (root / "out_diag_fit.png").write_bytes(b"png")
            (root / "other.png").write_bytes(b"png")
            cfgs = discover_config_files(root)
            self.assertEqual([p.name for p in cfgs], ["a.json", "b.example.json"])
            imgs = find_preview_images(root)
            self.assertEqual([p.name for p in imgs], ["out_preview_hd2.png", "out_diag_fit.png"])


if __name__ == "__main__":
    unittest.main()
