"""Contract tests for `hd2free_*.difference.ini` free-part toggle manifests.

The grammar asserted here is the one enforced by IAS's own `declared_assembly.compile()`
(`ExternalRuntime/Generator.zip`), cross-checked against the real manifests shipped in
`HD2ArmorSystem/.../Runtime/<id>/armor/rig/` and in the `milltina kaihua ... 物理加差分` package.
"""

from __future__ import annotations

import unittest

from skyrim_to_hd2.ias_difference import (
    build_difference_manifest,
    difference_manifest_path,
    free_manifest_id,
    plan_free_parts,
)
from skyrim_to_hd2.ias_exporter import _ias_sdk_point_unit_id

PROJECT = "0123456789abcdef0123456789abcdef"
ARCHIVE = "1434ec7cf0edf1bc"
EQUIP = "5d0d8002"


def _parse(body: str) -> list[tuple[str, list[str]]]:
    rows: list[tuple[str, list[str]]] = []
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        key, _, value = line.partition("=")
        rows.append((key, value.split(",")))
    return rows


class TestDifferenceManifest(unittest.TestCase):
    def setUp(self) -> None:
        self.published = {
            "4a2023061dc5feb2": ("935e9248ac49c8c9", "Hips"),
            "e6b1a265acdc64f4": ("8285a0e155055f05", "Hips"),
        }
        self.roles = {"4a2023061dc5feb2": "outfit_skirt", "e6b1a265acdc64f4": "outfit_skirt"}

    def test_plan_groups_units_per_token_and_slot(self) -> None:
        parts = plan_free_parts(["skirt"], self.published, labels_by_source=self.roles)
        self.assertEqual(len(parts), 1)
        self.assertEqual(parts[0].slot, "Hips")
        self.assertEqual(len(parts[0].routes), 2)

    def test_plan_ignores_unmatched_tokens(self) -> None:
        parts = plan_free_parts(["boots"], self.published, labels_by_source=self.roles)
        self.assertEqual(parts, [])

    def test_empty_toggle_list_produces_no_manifest(self) -> None:
        self.assertIsNone(build_difference_manifest(PROJECT, ARCHIVE, EQUIP, "body", []))

    def test_manifest_header_and_route_grammar(self) -> None:
        parts = plan_free_parts(["skirt"], self.published, labels_by_source=self.roles)
        body = build_difference_manifest(PROJECT, ARCHIVE, EQUIP, "body", parts)
        assert body is not None
        rows = _parse(body)

        header = {k: v for k, v in rows if len(v) == 1}
        self.assertEqual(header["manifest_version"], ["6"])
        self.assertEqual(header["difference_logic"], ["free_parts"])
        self.assertEqual(header["domain"], ["body"])
        self.assertEqual(header["archive"], [f"0x{ARCHIVE.upper()}"])
        self.assertEqual(header["equipment"], [f"0x{EQUIP.upper()}"])
        self.assertTrue(header["manifest_id"][0].startswith("hd2free_"))
        self.assertEqual(len(header["manifest_id"][0]), len("hd2free_") + 16)

        routes = [v for k, v in rows if k == "free_route"]
        self.assertEqual(len(routes), 4)  # 2 Units x (on, off)
        for route in routes:
            self.assertEqual(len(route), 5, f"free_route must carry 5 fields: {route}")

    def test_on_option_is_a_no_op_and_off_option_hides_via_sdk_point(self) -> None:
        parts = plan_free_parts(["skirt"], self.published, labels_by_source=self.roles)
        body = build_difference_manifest(PROJECT, ARCHIVE, EQUIP, "body", parts)
        assert body is not None
        rows = _parse(body)

        on_opt = next(v for k, v in rows if k == "free_option" and v[2] == "0")
        off_opt = next(v for k, v in rows if k == "free_option" and v[2] == "1")
        part_id, on_id = on_opt[0], on_opt[1]
        off_id = off_opt[1]
        self.assertEqual(off_opt[0], part_id)

        # The default option declared on `free_part` must be the "on" option
        free_part = next(v for k, v in rows if k == "free_part")
        self.assertEqual(free_part, [part_id, "Hips", on_id])

        for source, (published, _slot) in self.published.items():
            on_route = next(v for k, v in rows if k == "free_route" and v[1] == on_id and v[2].lower() == f"0x{source}")
            off_route = next(v for k, v in rows if k == "free_route" and v[1] == off_id and v[2].lower() == f"0x{source}")
            # "on": target == base == the published Unit's own rig (IAS validates base against isolation)
            self.assertEqual(on_route[3], on_route[4])
            self.assertEqual(on_route[3].lower(), f"0x{published}")
            # "off": target is the deterministic rig-less SDK point id
            expected = _ias_sdk_point_unit_id(PROJECT, ARCHIVE, source)
            self.assertEqual(int(off_route[4], 16), expected)
            self.assertNotEqual(off_route[4].lower(), off_route[3].lower())

    def test_manifest_ids_are_deterministic(self) -> None:
        a = plan_free_parts(["skirt"], self.published, labels_by_source=self.roles)
        b = plan_free_parts(["skirt"], dict(reversed(list(self.published.items()))), labels_by_source=self.roles)
        self.assertEqual([p.part_id for p in a], [p.part_id for p in b])
        self.assertEqual(
            free_manifest_id(PROJECT, ARCHIVE, "body"),
            free_manifest_id(PROJECT, ARCHIVE.upper(), "body"),
        )
        self.assertEqual(
            difference_manifest_path(free_manifest_id(PROJECT, ARCHIVE, "body")),
            f"HD2IndependentRig/{free_manifest_id(PROJECT, ARCHIVE, 'body')}.difference.ini",
        )

    def test_tokens_sharing_a_slot_merge_into_one_switch(self) -> None:
        """IAS keys `free_part` by slot and demands distinct targets per option, so a slot
        can only carry a single two-state switch: same-slot tokens must merge."""
        published = {
            "aaaaaaaaaaaaaaaa": ("1111111111111111", "Torso"),
            "bbbbbbbbbbbbbbbb": ("2222222222222222", "Torso"),
        }
        roles = {"aaaaaaaaaaaaaaaa": "outfit_dress", "bbbbbbbbbbbbbbbb": "outfit_jacket"}
        parts = plan_free_parts(["dress", "jacket"], published, labels_by_source=roles)
        self.assertEqual(len(parts), 1)
        self.assertEqual(parts[0].slot, "Torso")
        self.assertEqual(parts[0].display_name, "dress+jacket")
        self.assertEqual(len(parts[0].routes), 2)

    def test_route_a_slot_tokens_match_without_roles(self) -> None:
        published = {"0387a158d04848f4": ("2f64b74a301b9977", "Torso_Armor")}
        parts = plan_free_parts(["torso_armor"], published)
        self.assertEqual(len(parts), 1)
        self.assertEqual(parts[0].slot, "Torso_Armor")


if __name__ == "__main__":
    unittest.main()
