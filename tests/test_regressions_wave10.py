"""Wave-10 offline regression tests for pure-Python core defects."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from skyrim_to_hd2 import bsa_extractor, pack
from skyrim_to_hd2.material_presets import evaluate_shape_material_recommendations
from skyrim_to_hd2.mo2 import parse_esp_outfit_variants


def _esp_sub(tag: str, payload: bytes) -> bytes:
    return tag.encode("ascii") + struct.pack("<H", len(payload)) + payload


def _esp_rec(sig: str, fid: int, subs: list[bytes]) -> bytes:
    body = b"".join(subs)
    return sig.encode("ascii") + struct.pack("<IIIII", len(body), 0, fid, 0, 0) + body


def test_wave10_mo3s_shape_name_decodes_cp1252(tmp_path: Path) -> None:
    shape_name = "ÉpéeShape"
    shape_bytes = shape_name.encode("cp1252")
    mo3s = (
        struct.pack("<II", 1, len(shape_bytes))
        + shape_bytes
        + struct.pack("<II", 0x00001001, 0)
    )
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
    assert variants[0].shape_textures == {
        shape_name: {0: "textures\\Armor\\armure_\u00e9.dds"}
    }


def test_wave10_evaluate_honors_explicit_opaque_translucent_verdict() -> None:
    records = [
        {
            "shape_name": "3BA_Body",
            "source_nif": "body_1.nif",
            "diffuse_path": "body.dds",
            "has_alpha_blend": True,
            "has_alpha_test": False,
            "is_translucent": False,
            "is_cutout_decal": False,
        },
        {
            "shape_name": "Generic_Cloth",
            "source_nif": "cloth_1.nif",
            "diffuse_path": "cloth.dds",
            "has_alpha_blend": True,
            "has_alpha_test": False,
            "is_translucent": False,
            "is_cutout_decal": False,
        },
    ]

    report = evaluate_shape_material_recommendations(records, auto_presets=True)
    body_row, cloth_row = report["shapes"]

    assert report["skipped_organic_count"] == 1
    assert body_row["is_organic"] is True
    assert body_row["current_path"] == "skin_or_body"
    assert body_row["recommended_preset"] == ""
    assert cloth_row["current_path"] == "standard_vmt_pbr"
    assert cloth_row["recommended_preset"] == ""


@pytest.mark.parametrize("member", [".. /evil.txt", ".../evil.txt", "a/.. /evil.txt"])
def test_wave10_bsa_extract_rejects_trailing_space_dotdot_segments(
    tmp_path: Path, member: str
) -> None:
    with pytest.raises(bsa_extractor.ArchiveError):
        bsa_extractor._safe_extract_path(tmp_path / "out", member)


@pytest.mark.parametrize("member", ["dir/file:stream", "file:ads", ".", "./"])
def test_wave10_safe_zip_target_rejects_colon_and_empty_segments(
    tmp_path: Path, member: str
) -> None:
    dest = tmp_path / "dest"
    dest.mkdir()
    with pytest.raises(ValueError):
        pack._safe_zip_target(dest.resolve(), member)


def test_wave10_bsa_embedded_path_accepts_cp1252_accents(tmp_path: Path) -> None:
    folder = "textures"
    file_name = "armure_fran\u00e7aise.dds"
    payload = b"payload-bytes"
    folder_bytes = folder.encode("ascii")
    file_bytes = file_name.encode("cp1252")
    folder_block = struct.pack("<B", len(folder_bytes) + 1) + folder_bytes + b"\x00"
    names_blob = file_bytes + b"\x00"
    embedded_path = (folder + "\\" + file_name).encode("cp1252")
    embedded = bytes([len(embedded_path) + 1]) + embedded_path + b"\x00" + payload

    data_offset = 36 + 24 + len(folder_block) + 16 + len(names_blob)
    out = bytearray()
    out += b"BSA\x00"
    out += struct.pack("<8I", 105, 36, 0x100, 1, 1, len(folder_block), len(names_blob), 0)
    out += struct.pack(
        "<QIIQ", bsa_extractor._folder_hash(folder), 1, 0, 36 + 24
    )
    out += folder_block
    out += struct.pack(
        "<QII", bsa_extractor._file_hash(file_name), len(embedded), data_offset
    )
    out += names_blob
    out += embedded

    bsa_path = tmp_path / "embedded.bsa"
    bsa_path.write_bytes(bytes(out))
    archive = bsa_extractor.open_archive(str(bsa_path))
    assert archive.entries[0]["path"] == "textures/armure_fran\u00e7aise.dds"
    with open(bsa_path, "rb") as fp:
        assert archive.read_data(fp, archive.entries[0]) == payload
