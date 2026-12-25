"""Wave-6 offline regression tests for pure-Python core defects."""

from __future__ import annotations

import struct
import zipfile
from pathlib import Path

import pytest

from skyrim_to_hd2 import bsa_extractor, hd2unit, pack
from skyrim_to_hd2.hd2_anim import (
    AnimationEntry,
    BoneState,
    StingrayAnimation,
    remap_animation,
    validate_animation,
)
from skyrim_to_hd2.mo2 import _parse_osp_outputs


# ── hd2unit: vec4_uint8 bone weights ────────────────────────────────────────
def _synthetic_unit(
    version: int,
    normal_fmt: int,
    weight_fmt: int,
    bi_fmt: int,
    weight_bytes: bytes,
    bi_bytes: bytes,
) -> hd2unit.Unit:
    stride = 12 + 4 + len(weight_bytes) + len(bi_bytes)
    stream_info_off = 0x80
    toc = bytearray(stream_info_off + 0x400)
    struct.pack_into("<I", toc, 0x2C, version)
    struct.pack_into("<I", toc, 0x5C, stream_info_off)
    struct.pack_into("<I", toc, 0x64, 0)

    base = stream_info_off
    struct.pack_into("<I", toc, base, 1)
    struct.pack_into("<I", toc, base + 4, 16)
    stream_off = base + 16
    comp_off = stream_off + 8
    comps = [
        (0, 2, 0),          # position: vec3_float
        (1, normal_fmt, 0), # normal: oct
        (7, weight_fmt, 0), # bone_weight
        (6, bi_fmt, 0),     # bone_index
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
    row[16:16 + len(weight_bytes)] = weight_bytes
    row[16 + len(weight_bytes):16 + len(weight_bytes) + len(bi_bytes)] = bi_bytes
    return hd2unit.Unit(bytes(toc), bytes(row) + b"\x00" * 64)


@pytest.mark.parametrize(
    "version, normal_fmt, weight_fmt, bi_fmt",
    [
        (hd2unit.CURRENT_UNIT_VERSION, 30, 28, 28),
        (hd2unit.CURRENT_UNIT_VERSION - 1, 26, 24, 24),
    ],
)
def test_hd2unit_vertices_decodes_vec4_uint8_bone_weights(
    version: int, normal_fmt: int, weight_fmt: int, bi_fmt: int
) -> None:
    unit = _synthetic_unit(
        version,
        normal_fmt,
        weight_fmt,
        bi_fmt,
        bytes([255, 128, 0, 51]),
        bytes([1, 2, 3, 4]),
    )
    stream = unit.streams[0]
    assert stream.comp("bone_weight")["format_name"] == "vec4_uint8"
    (_v, pos, _normal, weights, bone_indices) = unit.vertices(stream)[0]
    assert pos == pytest.approx((1.0, 2.0, 3.0))
    assert weights == pytest.approx((1.0, 128 / 255.0, 0.0, 51 / 255.0), abs=1e-6)
    assert bone_indices == (1, 2, 3, 4)


# ── hd2_anim: remap entries outside target skeleton ─────────────────────────
def test_remap_animation_drops_entries_mapped_outside_target_bones() -> None:
    states = [
        BoneState(False, False, False, [0.1 * i, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0])
        for i in range(3)
    ]
    entries = [
        AnimationEntry(0, 4, bone, 0.0, [0.1 * bone, 0.0, 0.0]) for bone in range(3)
    ]
    anim = StingrayAnimation(unk=0, length=1.0, unk2=1, states=states, entries=entries)

    fixed = remap_animation(anim, {0: 0, 1: 5, 2: 1}, target_bone_count=2)
    assert all(0 <= e.bone < 2 for e in fixed.entries)
    assert {e.bone for e in fixed.entries} == {0, 1}
    assert validate_animation(fixed.to_bytes(), expect_bones=2) == []


# ── pack: recompress keeps non-empty ZIP_STORED members stored ──────────────
def test_recompress_zip_inplace_preserves_nonempty_stored_members(tmp_path: Path) -> None:
    zpath = tmp_path / "stored.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        info = zipfile.ZipInfo("manifest.json", date_time=(2024, 1, 2, 3, 4, 6))
        zf.writestr(info, b'{"Version": 2}\n', compress_type=zipfile.ZIP_STORED)
        zf.writestr("blob.bin", b"payload " * 64, compress_type=zipfile.ZIP_DEFLATED)

    pack.recompress_zip_inplace(zpath, level=9)

    with zipfile.ZipFile(zpath) as zf:
        infos = {i.filename: i for i in zf.infolist()}
        assert infos["manifest.json"].compress_type == zipfile.ZIP_STORED
        assert infos["blob.bin"].compress_type == zipfile.ZIP_DEFLATED
        assert zf.read("manifest.json") == b'{"Version": 2}\n'


# ── bsa_extractor: v105 folder record offsets ───────────────────────────────
def test_bsa_v105_honors_out_of_order_folder_offsets(tmp_path: Path) -> None:
    folder_a, file_a, payload_a = "meshes\\a", "one.nif", b"AAAAA"
    folder_b, file_b, payload_b = "textures\\b", "two.dds", b"BBBBB"
    fb_a = bytes([len(folder_a) + 1]) + folder_a.encode("ascii") + b"\x00"
    fb_b = bytes([len(folder_b) + 1]) + folder_b.encode("ascii") + b"\x00"
    names_blob = file_a.encode("ascii") + b"\x00" + file_b.encode("ascii") + b"\x00"

    rec_start = 36
    block_b_off = rec_start + 48
    block_a_off = block_b_off + len(fb_b) + 16
    names_off = block_a_off + len(fb_a) + 16
    data_a_off = names_off + len(names_blob)
    data_b_off = data_a_off + len(payload_a)

    out = bytearray()
    out += b"BSA\x00"
    out += struct.pack(
        "<8I", 105, 36, 0, 2, 2, len(fb_a) + len(fb_b), len(names_blob), 0
    )
    # Folder records are ordered A, B, but their data blocks are written B first.
    out += struct.pack(
        "<QIIQ", bsa_extractor._folder_hash(folder_a), 1, 0, block_a_off
    )
    out += struct.pack(
        "<QIIQ", bsa_extractor._folder_hash(folder_b), 1, 0, block_b_off
    )
    out += fb_b + struct.pack("<QII", bsa_extractor._file_hash(file_b), len(payload_b), data_b_off)
    out += fb_a + struct.pack("<QII", bsa_extractor._file_hash(file_a), len(payload_a), data_a_off)
    out += names_blob
    out += payload_a + payload_b

    bsa_path = tmp_path / "ordered.bsa"
    bsa_path.write_bytes(bytes(out))
    archive = bsa_extractor.open_archive(str(bsa_path))
    assert [e["path"] for e in archive.entries] == ["meshes/a/one.nif", "textures/b/two.dds"]
    with open(bsa_path, "rb") as fp:
        assert archive.read_data(fp, archive.entries[0]) == payload_a
        assert archive.read_data(fp, archive.entries[1]) == payload_b


# ── mo2: OSP discovery skips male SliderSet outputs ─────────────────────────
def test_osp_outputs_skip_male_slidersets(tmp_path: Path) -> None:
    mod = tmp_path / "Outfit"
    sdir = mod / "CalienteTools" / "BodySlide" / "SliderSets"
    sdir.mkdir(parents=True)
    (sdir / "test.osp").write_text(
        "<SliderSetInfo version='1'>"
        "<SliderSet name='FemaleDress'>"
        "<OutputPath>meshes\\armor\\mod\\female</OutputPath><OutputFile>dress</OutputFile>"
        "</SliderSet>"
        "<SliderSet name='MaleArmor'>"
        "<OutputPath>meshes\\armor\\mod\\male</OutputPath><OutputFile>cuirass</OutputFile>"
        "</SliderSet>"
        "<SliderSet name='FirstPerson'>"
        "<OutputPath>meshes\\armor\\mod\\female</OutputPath><OutputFile>dress_1stperson</OutputFile>"
        "</SliderSet>"
        "</SliderSetInfo>",
        encoding="utf-8",
    )
    outs = [rel.replace("/", "\\").lower() for rel, _fallback in _parse_osp_outputs(mod)]
    assert any(rel.endswith("female\\dress") for rel in outs)
    assert all("\\male\\" not in rel and "cuirass" not in rel for rel in outs)
    assert all("1stperson" not in rel for rel in outs)
