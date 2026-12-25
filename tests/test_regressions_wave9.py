"""Wave-9 offline regression tests for pure-Python core defects."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from skyrim_to_hd2 import bsa_extractor
from skyrim_to_hd2.config import ProjectConfig
from skyrim_to_hd2.liltoon_mat import parse_prefab_material_bindings
from skyrim_to_hd2.mo2 import Mo2Vfs, parse_esp_outfit_variants


def _isolated_config() -> ProjectConfig:
    cfg = ProjectConfig()
    cfg.paths.mo2_root = ""
    cfg.paths.erin_mod = ""
    cfg.paths.body_3ba_mod = ""
    cfg.paths.xpmsse_mod = ""
    cfg.paths.skyrim_data = ""
    cfg.outfit.mod_dir = ""
    cfg.head.chargen_nif = ""
    return cfg


def _esp_sub(tag: str, payload: bytes) -> bytes:
    return tag.encode("ascii") + struct.pack("<H", len(payload)) + payload


def _esp_rec(sig: str, fid: int, subs: list[bytes]) -> bytes:
    body = b"".join(subs)
    return sig.encode("ascii") + struct.pack("<IIIII", len(body), 0, fid, 0, 0) + body


def test_wave9_esp_decodes_cp1252_strings_instead_of_replacement_chars(tmp_path: Path) -> None:
    shape_name = b"EpeeShape"
    mo3s = struct.pack("<II", 1, len(shape_name)) + shape_name + struct.pack("<II", 0x00001001, 0)
    txst_rec = _esp_rec(
        "TXST",
        0x00001001,
        [
            _esp_sub("EDID", b"EpeeAltTXST\x00"),
            _esp_sub("TX00", "Armor\\armure_\u00e9.dds\x00".encode("cp1252")),
        ],
    )
    arma_rec = _esp_rec(
        "ARMA",
        0x00002001,
        [
            _esp_sub("EDID", b"EpeeAltAA\x00"),
            _esp_sub("MOD3", "Armor\\armure_\u00e9_1.nif\x00".encode("cp1252")),
            _esp_sub("MO3S", mo3s),
        ],
    )
    esp_path = tmp_path / "Epee.esp"
    esp_path.write_bytes(txst_rec + arma_rec)

    variants = parse_esp_outfit_variants(esp_path)
    assert len(variants) == 1
    assert variants[0].model_rel == "meshes\\Armor\\armure_\u00e9_1.nif"
    assert variants[0].shape_textures["EpeeShape"][0] == "textures\\Armor\\armure_\u00e9.dds"


def _bsa_v105_single_file(folder_name: str, file_name: str, payload: bytes) -> bytes:
    folder_bytes = folder_name.encode("ascii")
    file_bytes = file_name.encode("ascii")
    fhash = bsa_extractor._folder_hash(folder_name)
    nhash = bsa_extractor._file_hash(file_name)
    folder_block = struct.pack("<B", len(folder_bytes) + 1) + folder_bytes + b"\x00"
    names_blob = file_bytes + b"\x00"
    data_offset = 36 + 24 + len(folder_block) + 16 + len(names_blob)
    out = bytearray()
    out += b"BSA\x00"
    out += struct.pack("<8I", 105, 36, 0, 1, 1, len(folder_block), len(names_blob), 0)
    out += struct.pack("<QIIQ", fhash, 1, 0, 36 + 24)
    out += folder_block
    out += struct.pack("<QII", nhash, len(payload), data_offset)
    out += names_blob
    out += payload
    return bytes(out)


def test_wave9_resolve_from_bsa_rejects_cache_path_traversal(tmp_path: Path) -> None:
    mod_dir = tmp_path / "mod"
    mod_dir.mkdir()
    (mod_dir / "evil.bsa").write_bytes(
        _bsa_v105_single_file("textures\\..\\..\\escape", "pwn.dds", b"pwned")
    )
    (mod_dir / "safe.bsa").write_bytes(
        _bsa_v105_single_file("textures\\ok", "fine.dds", b"fine")
    )
    cache_dir = tmp_path / "cache"
    vfs = Mo2Vfs(_isolated_config())

    evil = vfs.resolve_from_bsa(
        r"textures\..\..\escape\pwn.dds",
        extra_bsa_dirs=[mod_dir],
        cache_dir=cache_dir,
    )
    assert evil is None
    assert not (tmp_path / "escape" / "pwn.dds").exists()

    safe = vfs.resolve_from_bsa(
        r"textures\ok\fine.dds",
        extra_bsa_dirs=[mod_dir],
        cache_dir=cache_dir,
    )
    assert safe is not None
    assert safe.resolve() == (cache_dir / "textures" / "ok" / "fine.dds").resolve()
    assert safe.read_bytes() == b"fine"


def test_wave9_prefab_instance_override_targets_renderer_component_id(tmp_path: Path) -> None:
    m_a = tmp_path / "UV5_Base.mat"
    m_b = tmp_path / "UV5_Alt.mat"
    m_a.write_text("m_Name: UV5_Base\n", encoding="utf-8")
    m_b.write_text("m_Name: UV5_Alt\n", encoding="utf-8")
    ga = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1"
    gb = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb2"
    prefab = tmp_path / "White.prefab"
    prefab.write_text(
        "%YAML 1.1\n"
        "--- !u!1 &10\nGameObject:\n  m_Name: Dress\n"
        "--- !u!137 &20\nSkinnedMeshRenderer:\n"
        "  m_GameObject: {fileID: 10}\n"
        "  m_Materials:\n"
        f"  - {{fileID: 2100000, guid: {ga}, type: 2}}\n"
        "--- !u!1001 &30\nPrefabInstance:\n"
        "  m_Modification:\n"
        "    m_Modifications:\n"
        "    - target: {fileID: 20, guid: ccccccccccccccccccccccccccccccc3, type: 3}\n"
        "      propertyPath: m_Materials.Array.data[0]\n"
        f"      objectReference: {{fileID: 2100000, guid: {gb}, type: 2}}\n",
        encoding="utf-8",
    )

    res = parse_prefab_material_bindings(prefab, {ga: str(m_a), gb: str(m_b)})
    assert res["by_renderer"]["Dress"] == [str(m_b)]
    assert res["instance_slot_overrides"]["20"][0] == str(m_b)


def test_wave9_joint_reweight_oct_normal_decoder_matches_hd2unit_layout() -> None:
    np = pytest.importorskip("numpy")
    from skyrim_to_hd2.hd2unit import decode_oct_normal, encode_oct_normal
    from skyrim_to_hd2.joint_reweight import _decode_oct_normals

    vectors = [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.5773502691896257, 0.5773502691896257, 0.5773502691896257),
        (-0.6, 0.8, 0.0),
        (0.1, 0.2, -0.97),
    ]
    encoded = [encode_oct_normal(*v) for v in vectors]
    got = _decode_oct_normals(np.asarray(encoded, dtype=np.uint32))
    for vec, enc, row in zip(vectors, encoded, got):
        expected = np.asarray(decode_oct_normal(enc), dtype=np.float64)
        assert np.allclose(row, expected, atol=2e-3), (vec, row, expected)


def test_wave9_pow2_fit_keeps_power_of_two_for_non_pow2_cap() -> None:
    pytest.importorskip("numpy")
    from skyrim_to_hd2.materials import _pow2_fit

    assert _pow2_fit(4096, 2048, 2048) == (2048, 1024)
    assert _pow2_fit(300, 300, 1024) == (256, 256)
    for args in ((1000, 1000, 1000), (1000, 500, 1000), (1023, 1023, 1023), (3000, 1000, 1000)):
        w, h = _pow2_fit(*args)
        cap = max(64, args[2])
        for dim in (w, h):
            assert 4 <= dim <= cap
            assert dim & (dim - 1) == 0, (args, w, h)
