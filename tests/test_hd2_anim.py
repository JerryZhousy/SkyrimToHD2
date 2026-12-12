"""Unit tests for the Stingray animation / bones codec and the 12-08 skeleton re-index helpers."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from skyrim_to_hd2.hd2_anim import (
    TYPE_ANIMATION,
    TYPE_BONES,
    AnimationEntry,
    BoneState,
    StingrayAnimation,
    animation_bone_count,
    animation_mask_is_uniform,
    bones_bone_count,
    parse_bones,
    remap_animation,
    validate_animation,
)


def _state(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), scale=(1.0, 1.0, 1.0), compress=False):
    return BoneState(compress, compress, compress, list(pos), list(rot), list(scale))


def _build_animation(bone_count: int = 3, compressed: bool = False) -> StingrayAnimation:
    states = [_state(pos=(0.1 * i, 0.0, 0.0), compress=compressed) for i in range(bone_count)]
    entries = []
    for bone in range(bone_count):
        entries.append(AnimationEntry(0, 4, bone, 0.0, [0.1 * bone, 0.0, 0.0]))
        entries.append(AnimationEntry(0, 5, bone, 0.0, [0.0, 0.0, 0.0, 1.0]))
        entries.append(AnimationEntry(0, 4, bone, 33.0, [0.1 * bone, 0.0, 0.01]))
    return StingrayAnimation(unk=0, length=1.0, unk2=1, states=states, entries=entries)


class TestHd2Animation(unittest.TestCase):
    def test_roundtrip_is_byte_exact_for_raw_tracks(self) -> None:
        anim = _build_animation(4)
        data = anim.to_bytes()
        again = StingrayAnimation.from_bytes(data)
        self.assertEqual(again.bone_count, 4)
        self.assertEqual(len(again.entries), 12)
        self.assertEqual(again.to_bytes(), data)
        self.assertEqual(animation_bone_count(data), 4)

    def test_roundtrip_keeps_compressed_states(self) -> None:
        anim = _build_animation(3, compressed=True)
        data = anim.to_bytes()
        again = StingrayAnimation.from_bytes(data)
        self.assertTrue(all(s.compress_position and s.compress_rotation for s in again.states))
        for before, after in zip(anim.states, again.states):
            for a, b in zip(before.position, after.position):
                self.assertAlmostEqual(a, b, delta=1e-3)  # u16 quantization of 10 m / 32767
            for a, b in zip(before.rotation, after.rotation):
                self.assertAlmostEqual(a, b, delta=2e-3)

    def test_mixed_mask_does_not_desync_tracks(self) -> None:
        """One compressed bone among raw ones must not shift the following states (12-08 bug class)."""
        anim = _build_animation(3)
        anim.states[1] = _state(pos=(0.5, 0.0, 0.0), compress=True)
        again = StingrayAnimation.from_bytes(anim.to_bytes())
        self.assertTrue(again.states[1].compress_position)
        self.assertFalse(again.states[2].compress_position)
        self.assertAlmostEqual(again.states[2].position[0], 0.2, places=4)

    def test_remap_animation_moves_tracks_and_keeps_new_bone_at_rest(self) -> None:
        anim = _build_animation(3)  # 90-bone clip stand-in: bones 0,1,2
        donor = _build_animation(4)
        donor.states[3] = _state(pos=(9.0, 9.0, 9.0))
        mapping = {0: 0, 1: 2, 2: 3}
        fixed = remap_animation(anim, mapping, 4, donor=donor)
        self.assertEqual(fixed.bone_count, 4)
        self.assertEqual(fixed.animated_bones(), {0, 2, 3})
        self.assertAlmostEqual(fixed.states[2].position[0], 0.1, places=5)
        self.assertAlmostEqual(fixed.states[3].position[0], 0.2, places=5)
        # target 1 is not claimed by any source bone -> donor rest state survives
        self.assertAlmostEqual(fixed.states[1].position[0], 0.1, places=5)
        self.assertEqual(fixed.to_bytes()[:4], anim.to_bytes()[:4])

    def test_remap_never_mixes_compression_flags(self) -> None:
        """Donor states are re-emitted raw: a mixed mask is a load-time failure class.

        No shipped asset mixes compressed and raw states, and the previous in-game attempt at this
        repair was the only file in existence that did (the reserved bone came from a vanilla donor
        clip, whose states are all compressed). Keep the mask uniform.
        """
        anim = _build_animation(3)
        donor = _build_animation(4, compressed=True)
        fixed = remap_animation(anim, {0: 0, 1: 2, 2: 3}, 4, donor=donor)
        data = fixed.to_bytes()
        self.assertTrue(animation_mask_is_uniform(data))
        self.assertFalse(any(s.compress_position or s.compress_rotation or s.compress_scale
                             for s in fixed.states))
        self.assertEqual(validate_animation(data, expect_bones=4), [])

    def test_validate_animation_rejects_mixed_mask_and_bad_bone_count(self) -> None:
        anim = _build_animation(3)
        anim.states[1] = _state(pos=(0.5, 0.0, 0.0), compress=True)
        data = anim.to_bytes()
        self.assertFalse(animation_mask_is_uniform(data))
        problems = validate_animation(data, expect_bones=3)
        self.assertTrue(any("mixed compression mask" in p for p in problems))
        problems = validate_animation(anim.to_bytes(), expect_bones=91)
        self.assertTrue(any("bone_count" in p for p in problems))

    def test_remap_preserves_entry_order(self) -> None:
        """The Blender exporter writes time-sorted tracks; remapping must not re-order them."""
        anim = _build_animation(3)
        fixed = remap_animation(anim, {0: 0, 1: 1, 2: 2}, 3)
        self.assertEqual([(e.bone, e.time_ms) for e in fixed.entries],
                         [(e.bone, e.time_ms) for e in anim.entries])

    def test_parse_bones_reads_names_and_lod_levels(self) -> None:
        names = [b"StingrayEntityRoot", b"boss", b"hips"]
        payload = struct.pack("<II", len(names), 2)
        payload += struct.pack("<2f", 0.25, 0.1)
        payload += struct.pack(f"<{len(names)}I", 1, 2, 3)
        payload += struct.pack("<2I", 3, 2)
        payload += b"\x00".join(names) + b"\x00"
        parsed = parse_bones(payload)
        self.assertEqual(parsed.names, ["StingrayEntityRoot", "boss", "hips"])
        self.assertEqual(parsed.lod_levels, [3, 2])
        self.assertEqual(bones_bone_count(payload), 3)

    def test_scan_flags_old_skeleton_but_accepts_custom_rig(self) -> None:
        from skyrim_to_hd2.hd2_anim import scan_animation_patches
        from skyrim_to_hd2.ias_exporter import PatchEntryPayload, write_patch_triad

        header = struct.pack("<I", 0xF0000011) + b"\x00" * 68
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            old_mod = root / "old_pose_mod"
            custom_mod = root / "custom_body"
            for folder, bones in ((old_mod, 90), (custom_mod, 69)):
                folder.mkdir()
                payloads = [
                    PatchEntryPayload(
                        file_id=0x1111111111111111 + bones,
                        type_id=TYPE_ANIMATION,
                        toc_data=_build_animation(bones).to_bytes(),
                        stream_data=b"",
                        gpu_data=b"",
                        unk1=0, unk2=0, unk3=16, unk4=64,
                    )
                ]
                write_patch_triad(folder / "9ba626afa44a3aa3.patch_0", header, payloads)
            # custom rig ships its own 69-bone skeleton, so its 69-bone clips are fine
            bones_payload = struct.pack("<II", 69, 0) + struct.pack("<69I", *range(69)) + b"bone\x00" * 69
            write_patch_triad(
                custom_mod / "9ba626afa44a3aa3.patch_1",
                header,
                [PatchEntryPayload(file_id=0x2222222222222222, type_id=TYPE_BONES, toc_data=bones_payload,
                                   stream_data=b"", gpu_data=b"", unk1=0, unk2=0, unk3=16, unk4=64)],
            )
            rows = scan_animation_patches(root, expect_bones=91)
            by_mod = {}
            for row in rows:
                if row["kind"] == "animation":
                    by_mod.setdefault(row["mod"], []).append(row)
            self.assertEqual(by_mod["old_pose_mod"][0]["status"], "outdated")
            self.assertEqual(by_mod["custom_body"][0]["status"], "custom-rig")


if __name__ == "__main__":
    unittest.main()
