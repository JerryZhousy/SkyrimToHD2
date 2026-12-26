"""Wave-11 offline regression tests for pure-Python core defects."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from skyrim_to_hd2 import bsa_extractor


def _roll_bytes(data: bytes) -> int:
    h = 0
    for c in data:
        h = (h * 0x1003F + c) & 0xFFFFFFFF
    return h


def _reference_file_hash_cp1252(name: str) -> int:
    raw = name.lower().encode("cp1252")
    dot = raw.rfind(b".")
    base, ext = (raw[:dot], raw[dot:]) if dot > 0 else (raw, b"")
    length = len(base)
    last = base[length - 1] if length >= 1 else 0
    second_last = base[length - 2] if length >= 2 else 0
    first = base[0] if length >= 1 else 0
    if length > 2:
        h1 = last | (second_last << 8) | (length << 16) | (first << 24)
    elif length == 2:
        h1 = last | (second_last << 8) | (length << 16)
    elif length == 1:
        h1 = last | (length << 16)
    else:
        h1 = 0
    if ext == b".kf":
        h1 |= 0x80
    elif ext == b".nif":
        h1 |= 0x8000
    elif ext == b".dds":
        h1 |= 0x8080
    elif ext == b".wav":
        h1 |= 0x80000000
    mid = base[1 : length - 2] if length >= 3 else b""
    h2 = (_roll_bytes(mid) + _roll_bytes(ext)) & 0xFFFFFFFF
    return ((h2 << 32) | (h1 & 0xFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF


def _reference_folder_hash_cp1252(name: str) -> int:
    raw = name.lower().strip("\\").encode("cp1252")
    length = len(raw)
    last = raw[length - 1] if length >= 1 else 0
    second_last = raw[length - 2] if length >= 2 else 0
    first = raw[0] if length >= 1 else 0
    if length > 2:
        h1 = last | (second_last << 8) | (length << 16) | (first << 24)
    elif length == 2:
        h1 = last | (second_last << 8) | (length << 16)
    elif length == 1:
        h1 = last | (length << 16)
    else:
        h1 = 0
    mid = raw[1 : length - 2] if length >= 3 else b""
    h2 = _roll_bytes(mid) & 0xFFFFFFFF
    return ((h2 << 32) | (h1 & 0xFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF


def test_wave11_bsa_hashes_encode_names_as_cp1252(tmp_path: Path) -> None:
    folder_name = "textures/c\u0153ur"
    file_name = "c\u0153ur.dds"
    payload = b"cp1252 payload"

    folder_bytes = folder_name.encode("cp1252")
    file_bytes = file_name.encode("cp1252")
    folder_block = struct.pack("<B", len(folder_bytes) + 1) + folder_bytes + b"\x00"
    names_blob = file_bytes + b"\x00"
    data_offset = 36 + 24 + len(folder_block) + 16 + len(names_blob)

    out = bytearray()
    out += b"BSA\x00"
    out += struct.pack(
        "<8I", 105, 36, 0, 1, 1, len(folder_block), len(names_blob), 0
    )
    out += struct.pack(
        "<QIIQ",
        _reference_folder_hash_cp1252(folder_name),
        1,
        0,
        36 + 24,
    )
    out += folder_block
    out += struct.pack(
        "<QII",
        _reference_file_hash_cp1252(file_name),
        len(payload),
        data_offset,
    )
    out += names_blob
    out += payload

    assert bsa_extractor._file_hash(file_name) == _reference_file_hash_cp1252(file_name)
    assert bsa_extractor._folder_hash(folder_name) == _reference_folder_hash_cp1252(folder_name)

    bsa_path = tmp_path / "cp1252.bsa"
    bsa_path.write_bytes(bytes(out))
    archive = bsa_extractor.open_archive(str(bsa_path))
    assert archive.entries[0]["path"] == "textures/c\u0153ur/c\u0153ur.dds"
    with open(bsa_path, "rb") as fp:
        assert archive.read_data(fp, archive.entries[0]) == payload


def test_wave11_parse_cli_json_skips_bracket_log_prefix() -> None:
    pytest.importorskip("numpy")
    from skyrim_to_hd2.ias_exporter import _parse_cli_json

    assert _parse_cli_json('[INFO] convert2 {"ok": true}') == {"ok": True}
    assert _parse_cli_json('[progress 1/2]\n[{"kind": "ready"}]') == {"kind": "ready"}
    assert _parse_cli_json('log line\n{"mode": "manifeststrict"}') == {"mode": "manifeststrict"}


def test_wave11_sjson_homogeneous_none_array_roundtrips() -> None:
    pytest.importorskip("numpy")
    from skyrim_to_hd2.native_shader_mat import (
        _SJsonInt,
        decode_render_config_sjson,
        encode_render_config_sjson,
    )

    tree = {"items": [None, None], "mixed": [None, _SJsonInt(7)], "empty": []}
    encoded = encode_render_config_sjson(tree)
    assert decode_render_config_sjson(encoded) == tree


def test_wave11_advisor_alpha_blend_probe_matches_pipeline_sampling() -> None:
    np = pytest.importorskip("numpy")
    from types import SimpleNamespace

    from skyrim_to_hd2.material_advisor import _DiffuseAlphaProbe

    probe = _DiffuseAlphaProbe(SimpleNamespace(paths=SimpleNamespace(texconv="")), None)
    shader = SimpleNamespace(has_alpha_test=False, has_alpha_blend=True, diffuse_path="cloth.dds")

    # All three UV vertices land on opaque texels, but the triangle centroid lands in a cutout hole.
    alpha = np.full((8, 8), 255, dtype=np.uint8)
    alpha[2, 2] = 0
    shape = SimpleNamespace(
        uvs=np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], dtype=np.float64),
        triangles=np.array([[0, 1, 2]], dtype=np.int32),
    )
    probe._alpha_u8 = lambda rel: alpha  # type: ignore[method-assign]
    assert probe.wants_alpha(shape, shader) is True

    # No UVs: pipeline tests the whole diffuse for genuine cutout holes (a<64) and >2% coverage.
    sparse = np.full((8, 8), 255, dtype=np.uint8)
    sparse[0, 0] = 0
    probe._alpha_u8 = lambda rel: sparse  # type: ignore[method-assign]
    assert probe.wants_alpha(SimpleNamespace(uvs=None, triangles=None), shader) is False


def test_wave11_parse_unity_material_yaml_flow_style_keyword_lists() -> None:
    from skyrim_to_hd2.liltoon_mat import parse_unity_material_yaml

    text = (
        "%YAML 1.1\n--- !u!21 &2100000\nMaterial:\n"
        "  m_Name: FlowKeywords\n"
        "  m_ShaderKeywords: [_ALPHATEST_ON, _ALPHABLEND_ON]\n"
        "  m_ValidKeywords: [_FOO, _BAR]\n"
        "  m_SavedProperties:\n"
        "    m_Floats:\n"
        "    - _Cutoff: 0.5\n"
    )
    mat = parse_unity_material_yaml(text)
    assert mat.keywords == ["_ALPHATEST_ON", "_ALPHABLEND_ON", "_FOO", "_BAR"]
