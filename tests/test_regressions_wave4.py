"""Wave-4 offline regression tests for pure-Python core defects."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import pytest

from skyrim_to_hd2 import bsa_extractor, hd2unit
from skyrim_to_hd2.hd2_anim import (
    AnimationEntry,
    BoneState,
    StingrayAnimation,
    animation_mask_is_uniform,
    remap_animation,
    validate_animation,
)


def _state(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), scale=(1.0, 1.0, 1.0), compress=False):
    return BoneState(compress, compress, compress, list(pos), list(rot), list(scale))


def _build_animation(bone_count: int, *, compressed: bool) -> StingrayAnimation:
    states = [_state(pos=(0.1 * i, 0.0, 0.0), compress=compressed) for i in range(bone_count)]
    entries = [
        AnimationEntry(0, 4, bone, 0.0, [0.1 * bone, 0.0, 0.0])
        for bone in range(bone_count)
    ]
    return StingrayAnimation(unk=0, length=1.0, unk2=1, states=states, entries=entries)


def test_remap_animation_keeps_uniform_mask_for_compressed_source() -> None:
    anim = _build_animation(3, compressed=True)
    donor = _build_animation(4, compressed=True)
    fixed = remap_animation(anim, {0: 0, 1: 2, 2: 3}, 4, donor=donor)

    flags = [(s.compress_position, s.compress_rotation, s.compress_scale) for s in fixed.states]
    assert len(set(flags)) == 1
    assert flags[0] == (True, True, True)

    data = fixed.to_bytes()
    assert animation_mask_is_uniform(data)
    assert validate_animation(data, expect_bones=4) == []


def _bsa_v103_104_single_file(
    folder_name: str,
    file_name: str,
    payload: bytes,
    size_field: int,
    archive_flags: int = 0,
) -> bytes:
    folder_bytes = folder_name.encode("ascii")
    file_bytes = file_name.encode("ascii")
    fhash = bsa_extractor._folder_hash(folder_name)
    fname_blob = folder_bytes + b"\x00"
    # BSA v103/v104 file records use bzstrings: the length byte includes the trailing NUL.
    name_len = len(file_bytes) + 1
    header_size = 36
    folder_rec_size = 16
    fname_blob_off = header_size + folder_rec_size
    file_rec_off = fname_blob_off + len(fname_blob)
    file_rec_size = 1 + name_len + 8
    data_off = file_rec_off + file_rec_size

    out = bytearray()
    out += b"BSA\x00"
    out += struct.pack(
        "<8I", 104, 36, archive_flags, 1, 1, len(fname_blob), 0, 0
    )
    out += struct.pack("<QII", fhash, 1, file_rec_off)
    out += fname_blob
    out += struct.pack("<B", name_len) + file_bytes + b"\x00"
    out += struct.pack("<II", size_field, data_off)
    out += payload
    return bytes(out)


def test_bsa_v103_104_strips_trailing_nul_from_file_names(tmp_path: Path) -> None:
    payload = b"legacy payload"
    bsa_path = tmp_path / "legacy.bsa"
    bsa_path.write_bytes(
        _bsa_v103_104_single_file(
            "meshes\\test", "sample.nif", payload, len(payload)
        )
    )
    archive = bsa_extractor.open_archive(str(bsa_path))
    assert archive.entries[0]["path"] == "meshes/test/sample.nif"
    with open(bsa_path, "rb") as fp:
        assert archive.read_data(fp, archive.entries[0]) == payload


def test_bsa_v103_104_compressed_entry_uses_30_bit_size_mask(tmp_path: Path) -> None:
    payload = b"compressed legacy payload"
    stored = struct.pack(">I", len(payload)) + zlib.compress(payload)
    bsa_path = tmp_path / "legacy_comp.bsa"
    bsa_path.write_bytes(
        _bsa_v103_104_single_file(
            "meshes\\test",
            "sample.nif",
            stored,
            0x40000000 | len(stored),
            archive_flags=0,
        )
    )
    archive = bsa_extractor.open_archive(str(bsa_path))
    entry = archive.entries[0]
    assert archive._is_compressed(entry["_size_field"])
    with open(bsa_path, "rb") as fp:
        assert archive.read_data(fp, entry) == payload


def test_lz4_frame_skips_per_block_checksum_bytes() -> None:
    first = b"AAAA"
    second = b"BBBB"
    # FLG 0x70 = version 01 + block independence + per-block checksum flag.
    frame = b"\x04\x22\x4d\x18" + bytes([0x70, 0x40, 0x00])
    frame += struct.pack("<I", 0x80000000 | len(first)) + first + struct.pack("<I", 0xDEADBEEF)
    frame += struct.pack("<I", 0x80000000 | len(second)) + second + struct.pack("<I", 0xCAFEBABE)
    frame += struct.pack("<I", 0)
    assert bsa_extractor._lz4_frame(frame) == first + second


def _synthetic_unit(
    weight_fmt: int,
    weight_bytes: bytes,
    weight_size: int,
    bi_fmt: int,
    bi_bytes: bytes,
    bi_size: int,
) -> hd2unit.Unit:
    stride = 12 + 4 + weight_size + bi_size
    stream_info_off = 0x80
    toc = bytearray(stream_info_off + 0x400)
    struct.pack_into("<I", toc, 0x2C, hd2unit.CURRENT_UNIT_VERSION)
    struct.pack_into("<I", toc, 0x5C, stream_info_off)
    struct.pack_into("<I", toc, 0x64, 0)

    base = stream_info_off
    struct.pack_into("<I", toc, base, 1)
    struct.pack_into("<I", toc, base + 4, 16)
    stream_off = base + 16
    comp_off = stream_off + 8
    comps = [
        (0, 2, 0),    # position: vec3_float (12 B)
        (1, 30, 0),   # normal: unk_normal oct (4 B)
        (7, weight_fmt, 0),
        (6, bi_fmt, 0),
    ]
    for i, (ctype, fmt, idx) in enumerate(comps):
        struct.pack_into("<IIIQ", toc, comp_off + i * 20, ctype, fmt, idx, 0)

    cur = comp_off + 320
    struct.pack_into("<Q", toc, cur, len(comps)); cur += 8
    struct.pack_into("<Q", toc, cur, 0); cur += 8
    cur += 8
    struct.pack_into("<I", toc, cur, 1); cur += 4
    struct.pack_into("<I", toc, cur, stride); cur += 4
    cur += 16
    struct.pack_into("<Q", toc, cur, 0); cur += 8
    cur += 8
    struct.pack_into("<I", toc, cur, 0); cur += 4
    struct.pack_into("<I", toc, cur, 0); cur += 4
    cur += 16
    struct.pack_into("<IIII", toc, cur, 0, stride, 0, 0)

    row = bytearray(stride)
    struct.pack_into("<3f", row, 0, 1.0, 2.0, 3.0)
    struct.pack_into("<I", row, 12, hd2unit.encode_oct_normal(0.0, 0.0, 1.0))
    row[16:16 + weight_size] = weight_bytes
    row[16 + weight_size:16 + weight_size + bi_size] = bi_bytes
    return hd2unit.Unit(bytes(toc), bytes(row) + b"\x00" * 64)


@pytest.mark.parametrize(
    "weight_fmt, weight_bytes, weight_size, bi_fmt, bi_bytes, bi_size, exp_w, exp_bi",
    [
        (
            3,
            struct.pack("<4f", 0.25, 0.5, 0.75, 1.0),
            16,
            24,
            struct.pack("<4I", 5, 6, 7, 8),
            16,
            (0.25, 0.5, 0.75, 1.0),
            (5, 6, 7, 8),
        ),
        (
            29,
            struct.pack("<I", 1023 | (0 << 10) | (512 << 20) | (3 << 30)),
            4,
            28,
            bytes([9, 10, 11, 12]),
            4,
            (1.0, 0.0, 512 / 1023.0, 1.0),
            (9, 10, 11, 12),
        ),
    ],
)
def test_hd2unit_vertices_decodes_declared_component_formats(
    weight_fmt: int,
    weight_bytes: bytes,
    weight_size: int,
    bi_fmt: int,
    bi_bytes: bytes,
    bi_size: int,
    exp_w: tuple[float, float, float, float],
    exp_bi: tuple[int, int, int, int],
) -> None:
    unit = _synthetic_unit(
        weight_fmt, weight_bytes, weight_size, bi_fmt, bi_bytes, bi_size
    )
    stream = unit.streams[0]
    assert stream.computed_stride == stream.vertex_stride
    (v, pos, normal, weights, bone_indices) = unit.vertices(stream)[0]
    assert v == 0
    assert pos == pytest.approx((1.0, 2.0, 3.0))
    assert normal[2] == pytest.approx(1.0, abs=2e-3)
    assert weights == pytest.approx(exp_w, abs=1e-4)
    assert bone_indices == exp_bi
