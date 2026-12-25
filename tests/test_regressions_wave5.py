"""Wave-5 offline regression tests for pure-Python core defects."""

from __future__ import annotations

import struct
import zipfile
from pathlib import Path

from skyrim_to_hd2 import bsa_extractor, pack
from skyrim_to_hd2.config import ProjectConfig
from skyrim_to_hd2.mo2 import Mo2Vfs


def _bsa_v105_single_file(
    folder_name: str,
    file_name: str,
    payload: bytes,
    *,
    file_hash: int | None = None,
) -> bytes:
    folder_bytes = folder_name.encode("ascii")
    file_bytes = file_name.encode("ascii")
    fhash = bsa_extractor._folder_hash(folder_name)
    nhash = bsa_extractor._file_hash(file_name) if file_hash is None else file_hash
    folder_block = struct.pack("<B", len(folder_bytes) + 1) + folder_bytes + b"\x00"
    names_blob = file_bytes + b"\x00"
    data_offset = 36 + 24 + len(folder_block) + 16 + len(names_blob)
    out = bytearray()
    out += b"BSA\x00"
    out += struct.pack(
        "<8I", 105, 36, 0, 1, 1, len(folder_block), len(names_blob), 0
    )
    out += struct.pack("<QIIQ", fhash, 1, 0, 36 + 24)
    out += folder_block
    out += struct.pack("<QII", nhash, len(payload), data_offset)
    out += names_blob
    out += payload
    return bytes(out)


def _ba2_gnrl(files: list[tuple[str, bytes]]) -> bytes:
    n = len(files)
    header_size = 24
    record_size = 36
    name_table_off = header_size + record_size * n

    offsets: list[int] = []
    names_blob = bytearray()
    for path, _payload in files:
        offsets.append(4 * n + len(names_blob))
        names_blob += path.encode("ascii") + b"\x00"
    name_table = struct.pack(f"<{n}I", *offsets) + bytes(names_blob)
    data_off = name_table_off + len(name_table)

    records = bytearray()
    payloads = bytearray()
    for i, (path, payload) in enumerate(files):
        ext = path.rsplit(".", 1)[1] if "." in path else ""
        ext4 = ext.encode("ascii").ljust(4, b"\x00")[:4]
        records += struct.pack(
            "<I4sIIQIII",
            i + 1,
            ext4,
            i + 2,
            0,
            data_off + len(payloads),
            len(payload),
            0,
            0,
        )
        payloads += payload

    out = bytearray()
    out += b"BTDX"
    out += struct.pack("<I", 1)
    out += b"GNRL"
    out += struct.pack("<I", n)
    out += struct.pack("<Q", name_table_off)
    out += records
    out += name_table
    out += payloads
    return bytes(out)


def test_ba2_gnrl_record_layout_and_extraction(tmp_path: Path) -> None:
    files = [
        ("test/a.bin", b"alpha payload"),
        ("test/b.bin", b"beta payload " * 8),
    ]
    ba2_path = tmp_path / "sample.ba2"
    ba2_path.write_bytes(_ba2_gnrl(files))

    archive = bsa_extractor.open_archive(str(ba2_path))
    assert isinstance(archive, bsa_extractor.BA2)
    assert [e["path"] for e in archive.entries] == [p for p, _ in files]
    with open(ba2_path, "rb") as fp:
        for entry, (_path, payload) in zip(archive.entries, files):
            assert entry["_size_field"] == len(payload)
            assert archive.read_data(fp, entry) == payload


def test_bsa_v105_short_filename_hash_matches_name_table(tmp_path: Path) -> None:
    # Canonical Bethesda BSA hashes for base names of length 1/2 (longer names were already right).
    assert bsa_extractor._file_hash("a.nif") == 0x92CD45FD00018061
    assert bsa_extractor._file_hash("ui.dds") == 0x8DDBA9C50002F5E9
    assert bsa_extractor._file_hash("ab.dds") == 0x8DDBA9C50002E1E2
    assert bsa_extractor._file_hash("foo.nif") == 0x92CD45FD6603EF6F
    assert bsa_extractor._folder_hash("ab") == 0x0000000000026162

    payload = b"short name payload"
    bsa_path = tmp_path / "short.bsa"
    bsa_path.write_bytes(
        _bsa_v105_single_file(
            "meshes\\test",
            "ui.dds",
            payload,
            file_hash=0x8DDBA9C50002F5E9,
        )
    )
    archive = bsa_extractor.open_archive(str(bsa_path))
    assert archive.entries[0]["path"] == "meshes/test/ui.dds"
    with open(bsa_path, "rb") as fp:
        assert archive.read_data(fp, archive.entries[0]) == payload


def test_bsa_extract_rejects_path_traversal_entries(tmp_path: Path) -> None:
    evil_bsa = tmp_path / "evil.bsa"
    evil_bsa.write_bytes(_bsa_v105_single_file("..", "evil.txt", b"pwned"))
    outdir = tmp_path / "out"

    rc = bsa_extractor.main(["extract", str(evil_bsa), str(outdir), "--json"])
    assert rc != 0
    assert not (tmp_path / "evil.txt").exists()
    assert not (outdir / "evil.txt").exists()

    safe_bsa = tmp_path / "safe.bsa"
    safe_bsa.write_bytes(_bsa_v105_single_file("meshes\\test", "sample.nif", b"ok"))
    rc = bsa_extractor.main(["extract", str(safe_bsa), str(outdir), "--json"])
    assert rc == 0
    assert (outdir / "meshes" / "test" / "sample.nif").read_bytes() == b"ok"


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


def test_mo2_scan_keeps_same_stem_nifs_in_different_folders(tmp_path: Path) -> None:
    mod = tmp_path / "Outfit"
    (mod / "meshes" / "a").mkdir(parents=True)
    (mod / "meshes" / "b").mkdir(parents=True)
    first = mod / "meshes" / "a" / "top.nif"
    second = mod / "meshes" / "b" / "top.nif"
    first.write_bytes(b"first")
    second.write_bytes(b"second")

    cfg = _isolated_config()
    cfg.outfit.mod_dir = str(mod)
    parts = Mo2Vfs(cfg).discover_outfit_nifs()
    assert {p.path.resolve() for p in parts} == {first.resolve(), second.resolve()}


def test_collect_zip_targets_skips_non_zip_files(tmp_path: Path) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text("not a zip", encoding="utf-8")
    zpath = tmp_path / "pkg.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", "{}")

    found = pack.collect_zip_targets([notes, zpath])
    assert [p.resolve() for p in found] == [zpath.resolve()]
    assert pack.compress_packages([notes], method="zip9") == []
