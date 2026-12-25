"""Tests for single-patch multi-armor native export (`hd2.extra_native_armors`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from skyrim_to_hd2 import hd2_base_mod
from skyrim_to_hd2.config import ProjectConfig
from skyrim_to_hd2.hd2_base_mod import (
    _RouteBBuild,
    _apply_cross_armor_retarget_stage,
    _merge_extra_armor_native_units,
    _plan_extra_armor_retarget,
    _primary_native_entries,
    _write_native_patch_stage,
)
from skyrim_to_hd2.ias_exporter import TYPE_UNIT, PatchEntryPayload


def _unit(hex_id: str) -> PatchEntryPayload:
    return PatchEntryPayload(file_id=int(hex_id, 16), type_id=TYPE_UNIT, toc_data=b"toc", gpu_data=b"gpu")


class TestExtraNativeArmorsConfig(unittest.TestCase):
    def test_list_and_comma_string_normalization(self) -> None:
        cfg = ProjectConfig.from_dict({"name": "x", "hd2": {"ias_armor": "UF-16", "extra_native_armors": ["O-3", " DS-191 "]}})
        self.assertEqual(cfg.hd2.extra_native_armors, ["O-3", "DS-191"])
        cfg2 = ProjectConfig.from_dict({"name": "x", "hd2": {"extra_native_armors": "O-3, DS-191,"}})
        self.assertEqual(cfg2.hd2.extra_native_armors, ["O-3", "DS-191"])
        # Default stays an empty list and survives a dict round-trip.
        cfg3 = ProjectConfig.from_dict(cfg.to_dict())
        self.assertEqual(cfg3.hd2.extra_native_armors, ["O-3", "DS-191"])
        self.assertEqual(ProjectConfig().hd2.extra_native_armors, [])


class TestPlanExtraArmorRetarget(unittest.TestCase):
    def _primary_plan(self):
        return {
            "target_armor": SimpleNamespace(code="UF-16"),
            "src_to_dst": {"s1": ["a1"], "s2": ["a2"], "s3": ["a3"]},
        }

    def _full_extra_plan(self):
        return {
            "target_armor": SimpleNamespace(code="O-3"),
            "src_to_dst": {
                "s1": ["e1"],
                "s2": ["e2"],
                "s3": ["e3"],
                "s4": ["e4"],  # not active in the primary plan -> dropped
                "s5": ["e5"],
            },
            "active_src_groups": [],
            "active_dst_groups": [],
            "extra_dummy_hexes": ["d1", "d2"],
        }

    def test_restricts_to_primary_active_sources_and_hides_the_rest(self) -> None:
        with (
            patch.object(hd2_base_mod, "resolve_ias_armor", return_value=SimpleNamespace(code="O-3")),
            patch.object(hd2_base_mod, "_plan_cross_armor_retarget", return_value=self._full_extra_plan()),
        ):
            plan = _plan_extra_armor_retarget(ProjectConfig(), object(), self._primary_plan(), "O-3", [])
        self.assertEqual(plan["target_armor"].code, "O-3")
        self.assertEqual(plan["src_to_dst"], {"s1": ["e1"], "s2": ["e2"], "s3": ["e3"]})
        # Replaced targets (e1-e3) stay visible; original closure dummies + unused targets (e4, e5) are hidden.
        self.assertEqual(sorted(plan["extra_dummy_hexes"]), ["d1", "d2", "e4", "e5"])
        self.assertEqual(plan["warnings"], [])

    def test_missing_active_source_warns(self) -> None:
        full = {"target_armor": SimpleNamespace(code="O-3"), "src_to_dst": {"s1": ["e1"]}, "extra_dummy_hexes": []}
        with (
            patch.object(hd2_base_mod, "resolve_ias_armor", return_value=SimpleNamespace(code="O-3")),
            patch.object(hd2_base_mod, "_plan_cross_armor_retarget", return_value=full),
        ):
            plan = _plan_extra_armor_retarget(ProjectConfig(), object(), self._primary_plan(), "O-3", [])
        self.assertEqual(plan["src_to_dst"], {"s1": ["e1"]})
        self.assertEqual(plan["extra_dummy_hexes"], [])
        self.assertEqual(len(plan["warnings"]), 1)
        self.assertIn("2 active source unit", plan["warnings"][0])

    def test_duplicate_primary_armor_is_rejected(self) -> None:
        with patch.object(hd2_base_mod, "resolve_ias_armor", return_value=SimpleNamespace(code="UF-16")):
            with self.assertRaises(ValueError):
                _plan_extra_armor_retarget(ProjectConfig(), object(), self._primary_plan(), "uf-16", [])


class TestMergeExtraArmorNativeUnits(unittest.TestCase):
    def test_merges_replacements_dummies_and_resolves_collisions(self) -> None:
        src = "1111111111111111"
        primary_units = {"aaaa000000000001": _unit("aaaa000000000001"), "dddd000000000001": _unit("dddd000000000001")}
        primary_dummy = {"dddd000000000001"}
        extra_plan = {
            "target_armor": SimpleNamespace(code="O-3"),
            "src_to_dst": {
                src: ["bbbb000000000001", "aaaa000000000001", "dddd000000000001"],
                "2222222222222222": ["cccc000000000001"],  # src missing -> skipped
            },
            "extra_dummy_hexes": ["eeee000000000001", "bbbb000000000001"],
        }
        warnings: list[str] = []
        merged, helmet, skin, roles = _merge_extra_armor_native_units(
            new_units=primary_units,
            new_helmet=set(),
            new_skin=set(),
            new_roles={"aaaa000000000001": "outfit"},
            src_units_by_hex={src: _unit(src)},
            src_helmet_hexes=set(),
            src_skin_hexes={src},
            src_roles_map={src: "outfit_jacket"},
            primary_dummy_hexes=primary_dummy,
            extra_plans=[extra_plan],
            dummy_payload_fn=lambda: (b"dummy_toc", b"dummy_gpu"),
            warnings=warnings,
        )
        # New extra replacement + upgraded primary dummy + new dummy; primary replaced unit kept.
        self.assertEqual(merged["bbbb000000000001"].gpu_data, b"gpu")
        self.assertEqual(merged["dddd000000000001"].gpu_data, b"gpu")
        self.assertEqual(merged["aaaa000000000001"].toc_data, b"toc")
        self.assertEqual(merged["eeee000000000001"].gpu_data, b"dummy_gpu")
        self.assertNotIn("cccc000000000001", merged)
        self.assertEqual(skin, {"bbbb000000000001", "dddd000000000001"})
        self.assertEqual(roles, {"aaaa000000000001": "outfit", "bbbb000000000001": "outfit_jacket", "dddd000000000001": "outfit_jacket"})
        self.assertEqual(helmet, set())
        self.assertTrue(any("aaaa000000000001" in w for w in warnings))
        # Primary-only map is not mutated.
        self.assertNotIn("bbbb000000000001", primary_units)


class TestRouteBMultiArmorStages(unittest.TestCase):
    def _make_build(self, tmp: Path, with_extra: bool) -> _RouteBBuild:
        cfg = ProjectConfig(name="multi_test", output_dir=str(tmp))
        cfg.hd2.output_mode = "native"
        build = _RouteBBuild(cfg=cfg, out_dir=tmp, work_dir=tmp)
        build.effective_armor = "UF-16"
        build.hdr_prefix = b""
        build.base_mod = SimpleNamespace(pbx_tail_bytes=b"", display_name="BaseMod")
        build.unit_entries_by_hex = {
            "1111111111111111": PatchEntryPayload(file_id=int("1111111111111111", 16), type_id=TYPE_UNIT, toc_data=b"t1", gpu_data=b"g1" * 3000),
            "2222222222222222": PatchEntryPayload(file_id=int("2222222222222222", 16), type_id=TYPE_UNIT, toc_data=b"t2", gpu_data=b"g2" * 10),
        }
        build.base_skin_hex_set = {"1111111111111111"}
        build.unit_roles_map = {"1111111111111111": "outfit_jacket"}
        build.retarget_plan = {
            "target_armor": SimpleNamespace(code="UF-16"),
            "src_to_dst": {"1111111111111111": ["aaaaaaaaaaaaaaa1"], "2222222222222222": ["bbbbbbbbbbbbbbb2"]},
            "active_src_groups": [],
            "active_dst_groups": [],
            "extra_dummy_hexes": ["ddddddddddddddd4"],
        }
        build.extra_armor_plans = (
            [
                {
                    "target_armor": SimpleNamespace(code="O-3"),
                    "src_to_dst": {"1111111111111111": ["eeeeeeeeeeeeeee5"]},
                    "extra_dummy_hexes": ["fffffffffffffff6"],
                }
            ]
            if with_extra
            else []
        )
        return build

    def test_apply_stage_keeps_primary_map_and_builds_merged_native_map(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            build = self._make_build(Path(td), with_extra=True)
            with (
                patch.object(hd2_base_mod, "write_patch_triad"),
                patch.object(hd2_base_mod, "_make_hidden_dummy_unit", return_value=(b"dummy_toc", b"dummy_gpu")),
            ):
                _apply_cross_armor_retarget_stage(build)

            self.assertEqual(set(build.unit_entries_by_hex), {"aaaaaaaaaaaaaaa1", "bbbbbbbbbbbbbbb2", "ddddddddddddddd4"})
            self.assertEqual(build.unit_entries_by_hex["ddddddddddddddd4"].gpu_data, b"dummy_gpu")
            merged = build.native_all_units_by_hex
            self.assertEqual(
                set(merged),
                {"aaaaaaaaaaaaaaa1", "bbbbbbbbbbbbbbb2", "ddddddddddddddd4", "eeeeeeeeeeeeeee5", "fffffffffffffff6"},
            )
            self.assertEqual(merged["eeeeeeeeeeeeeee5"].gpu_data, b"g1" * 3000)
            self.assertEqual(merged["fffffffffffffff6"].gpu_data, b"dummy_gpu")
            self.assertIn("eeeeeeeeeeeeeee5", build.native_all_base_skin_hex_set)
            self.assertEqual(build.native_all_roles_map["eeeeeeeeeeeeeee5"], "outfit_jacket")
            self.assertNotIn("eeeeeeeeeeeeeee5", build.unit_roles_map)

    def test_write_stage_packages_both_armors_into_one_patch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            build = self._make_build(Path(td), with_extra=True)
            with (
                patch.object(hd2_base_mod, "write_patch_triad") as wpt,
                patch.object(hd2_base_mod, "_make_hidden_dummy_unit", return_value=(b"dummy_toc", b"dummy_gpu")),
            ):
                _apply_cross_armor_retarget_stage(build)
                build.native_units_by_hex = build.native_all_units_by_hex
                _write_native_patch_stage(build)

            self.assertEqual(build.armor_tag, "UF-16+O-3")
            self.assertEqual(build.safe_armor, "UF-16_O-3")
            self.assertTrue(build.native_staging.name.endswith("_UF-16_O-3_native"))
            entries = wpt.call_args[0][2]
            unit_hexes = {f"{e.file_id:016x}" for e in entries}
            self.assertEqual(
                unit_hexes,
                {"aaaaaaaaaaaaaaa1", "bbbbbbbbbbbbbbb2", "ddddddddddddddd4", "eeeeeeeeeeeeeee5", "fffffffffffffff6"},
            )
            # Preview/diagnostic entries stay limited to the primary armor's Units.
            primary = {f"{e.file_id:016x}" for e in _primary_native_entries(build)}
            self.assertEqual(primary, {"aaaaaaaaaaaaaaa1", "bbbbbbbbbbbbbbb2", "ddddddddddddddd4"})

    def test_write_stage_single_armor_naming_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            build = self._make_build(Path(td), with_extra=False)
            with (
                patch.object(hd2_base_mod, "write_patch_triad") as wpt,
                patch.object(hd2_base_mod, "_make_hidden_dummy_unit", return_value=(b"dummy_toc", b"dummy_gpu")),
            ):
                _apply_cross_armor_retarget_stage(build)
                build.native_units_by_hex = build.unit_entries_by_hex
                _write_native_patch_stage(build)
            self.assertEqual(build.armor_tag, "UF-16")
            self.assertEqual(build.safe_armor, "UF-16")
            self.assertTrue(build.native_staging.name.endswith("_UF-16_native"))
            self.assertEqual(len(wpt.call_args[0][2]), 3)


if __name__ == "__main__":
    unittest.main()
