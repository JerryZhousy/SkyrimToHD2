"""Wave-2 offline regression tests for pure-Python core defects."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from skyrim_to_hd2 import bsa_extractor
from skyrim_to_hd2.config import ProjectConfig
from skyrim_to_hd2.hd2_anim import (
    _compress_rotation,
    _decompress_rotation,
    validate_animation,
)
from skyrim_to_hd2.liltoon_mat import parse_unity_material_yaml


def test_compress_rotation_handles_negative_largest_component_at_index_zero() -> None:
    raw = [-0.9, 0.1, 0.2, 0.3]
    norm = sum(v * v for v in raw) ** 0.5
    quat = [v / norm for v in raw]  # unit quaternion, largest magnitude is quat[0] < 0
    decoded = _decompress_rotation(_compress_rotation(quat))
    err_same = max(abs(a - b) for a, b in zip(decoded, quat))
    err_neg = max(abs(a + b) for a, b in zip(decoded, quat))
    assert min(err_same, err_neg) <= 3e-3
    # The decompressor always emits the representative with a positive largest component.
    assert decoded[0] > 0.0


@pytest.mark.parametrize("payload", [b"", b"\x01\x02", b"\x00" * 7])
def test_validate_animation_reports_truncated_payload_instead_of_raising(payload: bytes) -> None:
    problems = validate_animation(payload, expect_bones=91)
    assert problems
    assert any("decode failed" in p for p in problems)


def _lz4_raw_frame(payload: bytes) -> bytes:
    # Minimal LZ4 frame with one uncompressed block and an EndMark.
    header = b"\x04\x22\x4d\x18" + bytes([0x00, 0x00, 0x00])
    block = struct.pack("<I", 0x80000000 | len(payload)) + payload
    return header + block + struct.pack("<I", 0)


def _bsa_v105_single_file(
    folder_name: str,
    file_name: str,
    payload: bytes,
    size_field: int,
    archive_flags: int = 0,
) -> bytes:
    folder_bytes = folder_name.encode("ascii")
    file_bytes = file_name.encode("ascii")
    fhash = bsa_extractor._folder_hash(folder_name)
    nhash = bsa_extractor._file_hash(file_name)
    names_blob = file_bytes + b"\x00"
    folder_block = struct.pack("<B", len(folder_bytes) + 1) + folder_bytes + b"\x00"
    data_offset = 36 + 24 + len(folder_block) + 16 + len(names_blob)
    out = bytearray()
    out += b"BSA\x00"
    out += struct.pack(
        "<8I", 105, 36, archive_flags, 1, 1, len(folder_block), len(names_blob), 0
    )
    out += struct.pack("<QIIQ", fhash, 1, 0, 36 + 24)
    out += folder_block
    out += struct.pack("<QII", nhash, size_field, data_offset)
    out += names_blob
    out += payload
    return bytes(out)


def test_bsa_read_data_handles_direct_lz4_frame(tmp_path: Path) -> None:
    payload = b"compressed lz4 payload bytes"
    frame = _lz4_raw_frame(payload)
    bsa_path = tmp_path / "lz4.bsa"
    bsa_path.write_bytes(
        _bsa_v105_single_file(
            "meshes\\test",
            "sample.nif",
            frame,
            # archive_flags has no default-compression bit, so bit 30 marks this entry compressed.
            0x40000000 | len(frame),
        )
    )
    archive = bsa_extractor.open_archive(str(bsa_path))
    assert isinstance(archive, bsa_extractor.BSA)
    with open(bsa_path, "rb") as fp:
        assert archive.read_data(fp, archive.entries[0]) == payload


def test_project_config_load_accepts_utf8_bom_json(tmp_path: Path) -> None:
    cfg_path = tmp_path / "bom.json"
    cfg_path.write_text(
        json.dumps({"name": "bom_config", "body": {"preset": "vrc_fbx"}}),
        encoding="utf-8-sig",
    )
    loaded = ProjectConfig.load(cfg_path)
    assert loaded.name == "bom_config"
    assert loaded.body.preset == "vrc_fbx"


def test_parse_unity_material_yaml_ignores_empty_shader_keywords_list() -> None:
    text = (
        "%YAML 1.1\n--- !u!21 &2100000\nMaterial:\n"
        "  m_Name: EmptyKeywords\n"
        "  m_ShaderKeywords: []\n"
        "  m_ValidKeywords: []\n"
        "  m_SavedProperties:\n"
        "    m_Floats:\n"
        "    - _Cutoff: 0.5\n"
    )
    mat = parse_unity_material_yaml(text)
    assert mat.keywords == []
