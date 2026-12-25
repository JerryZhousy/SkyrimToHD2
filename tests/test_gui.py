"""Unit tests for GUI helpers, disclaimer dialog contract, and CLI entry point."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from skyrim_to_hd2.cli import _build_parser
from skyrim_to_hd2.gui import (
    DISCLAIMER_BODY,
    DISCLAIMER_TITLE,
    _safe_float,
    _safe_int,
    _split_csv,
    update_dotenv_file,
)


class TestGuiHelpers(unittest.TestCase):
    def test_disclaimer_content_mentions_permission_credit_and_liability(self) -> None:
        self.assertIn("免责声明", DISCLAIMER_TITLE)
        self.assertIn("征得原作者明确同意", DISCLAIMER_BODY)
        self.assertIn("Obtain explicit permission", DISCLAIMER_BODY)
        self.assertIn("SkyrimToHD2", DISCLAIMER_BODY)
        self.assertIn("https://github.com/JerryZhousy/SkyrimToHD2", DISCLAIMER_BODY)
        self.assertIn("自行承担", DISCLAIMER_BODY)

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


if __name__ == "__main__":
    unittest.main()
