"""Wave-15 offline regression tests for core parser/path/material defects."""

from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest


def _isolated_config():
    from skyrim_to_hd2.config import ProjectConfig

    cfg = ProjectConfig()
    cfg.paths.mo2_root = ""
    cfg.paths.erin_mod = ""
    cfg.paths.body_3ba_mod = ""
    cfg.paths.xpmsse_mod = ""
    cfg.paths.skyrim_data = ""
    cfg.outfit.mod_dir = ""
    cfg.head.chargen_nif = ""
    return cfg


def _bsa_v104_single_file(folder_name: str, file_name: str, payload: bytes, froff: int) -> bytes:
    from skyrim_to_hd2 import bsa_extractor as be

    folder_bytes = folder_name.encode("ascii")
    file_bytes = file_name.encode("ascii")
    fname_blob = folder_bytes + b"\x00"
    name_len = len(file_bytes) + 1
    header_size = 36
    padding = b"\x00" * max(0, froff - header_size)
    folder_rec_size = 16
    fname_blob_off = froff + folder_rec_size
    file_rec_off = fname_blob_off + len(fname_blob)
    file_rec_size = 1 + name_len + 8
    data_off = file_rec_off + file_rec_size

    out = bytearray()
    out += b"BSA\x00"
    out += struct.pack("<8I", 104, froff, 0, 1, 1, len(fname_blob), 0, 0)
    out += padding
    out += struct.pack("<QII", be._folder_hash(folder_name), 1, file_rec_off)
    out += fname_blob
    out += struct.pack("<B", name_len) + file_bytes + b"\x00"
    out += struct.pack("<II", len(payload), data_off)
    out += payload
    return bytes(out)


def test_wave15_mo2_resolve_rejects_traversal_and_absolute_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skyrim_to_hd2.mo2 import Mo2Vfs

    mod = tmp_path / "mods" / "Outfit"
    textures = mod / "textures"
    textures.mkdir(parents=True)
    legit = textures / "ok.dds"
    legit.write_bytes(b"OK")
    outside = tmp_path / "secret.dds"
    outside.write_bytes(b"SECRET")

    cfg = _isolated_config()
    cfg.outfit.mod_dir = str(mod)
    vfs = Mo2Vfs(cfg)

    assert vfs.resolve(str(legit), allow_direct_path=False) is None
    assert vfs.resolve(r"..\..\secret.dds", allow_direct_path=False) is None
    assert vfs.resolve(r"textures\..\..\..\secret.dds", allow_direct_path=False) is None
    assert vfs.resolve(str(outside), allow_direct_path=False) is None

    monkeypatch.chdir(textures)
    rel_to_outside = os.path.relpath(outside, textures)
    assert vfs.resolve(rel_to_outside) is None
    assert vfs.resolve(r"..\..\secret.dds") is None

    found = vfs.resolve(r"textures\ok.dds")
    assert found is not None and found.resolve() == legit.resolve()


def test_wave15_bsa_v103_104_honors_header_folder_offset(tmp_path: Path) -> None:
    from skyrim_to_hd2 import bsa_extractor as be

    payload = b"legacy payload at non-default folder offset"
    bsa_path = tmp_path / "offset.bsa"
    bsa_path.write_bytes(_bsa_v104_single_file("meshes\\test", "sample.nif", payload, 40))

    archive = be.open_archive(str(bsa_path))
    assert isinstance(archive, be.BSA)
    assert archive.entries[0]["path"] == "meshes/test/sample.nif"
    with open(bsa_path, "rb") as fp:
        assert archive.read_data(fp, archive.entries[0]) == payload


def test_wave15_liltoon_explicit_bump_toggle_off_beats_texture_presence() -> None:
    from skyrim_to_hd2.liltoon_mat import extract_liltoon_shader_profile, parse_unity_material_yaml

    def _mat_yaml(extra_float: str) -> str:
        return (
            "%YAML 1.1\n--- !u!21 &2100000\nMaterial:\n"
            "  m_Name: BumpToggle\n"
            "  m_SavedProperties:\n"
            "    m_TexEnvs:\n"
            "    - _BumpMap:\n"
            "        m_Texture: {fileID: 2800000, guid: 33333333333333333333333333333333, type: 3}\n"
            "    m_Floats:\n"
            "    - _Cutoff: 0.5\n"
            f"{extra_float}"
        )

    disabled = parse_unity_material_yaml(_mat_yaml("    - _UseBumpMap: 0\n"))
    assert extract_liltoon_shader_profile(disabled)["use_bump"] is False

    # Legacy materials without the toggle still infer bump from an assigned texture.
    legacy = parse_unity_material_yaml(_mat_yaml(""))
    assert extract_liltoon_shader_profile(legacy)["use_bump"] is True


def _make_two_section_unit_payload():
    pytest.importorskip("numpy")
    from skyrim_to_hd2.ias_exporter import TYPE_UNIT, PatchEntryPayload

    n_v = 6
    stride = 12
    gpu = bytearray()
    for x in (0.0, 0.0, 0.0, 10.0, 10.0, 10.0):
        gpu += struct.pack("<3f", x, 0.0, 0.0)
    while len(gpu) % 4:
        gpu.append(0)
    i_off = len(gpu)
    gpu += struct.pack("<6H", 0, 1, 2, 0, 1, 2)
    gpu += b"\x00" * max(0, 2048 - len(gpu))

    stream_info_off = 0x80
    st_buf = bytearray(16 + 432)
    struct.pack_into("<II", st_buf, 0, 1, 16)
    st0 = 16
    struct.pack_into("<IIIQ", st_buf, st0 + 8, 0, 2, 0, 0)
    struct.pack_into("<Q", st_buf, st0 + 328, 1)
    struct.pack_into("<II", st_buf, st0 + 352, n_v, stride)
    struct.pack_into("<II", st_buf, st0 + 392, 6, 0)
    struct.pack_into("<IIII", st_buf, st0 + 416, 0, n_v * stride, i_off, 12)

    mesh_info_off = stream_info_off + len(st_buf)
    m_buf = bytearray(8 + 128 + 2 * 24)
    struct.pack_into("<I", m_buf, 0, 1)
    struct.pack_into("<I", m_buf, 4, 8)
    m_at = 8
    struct.pack_into("<I", m_buf, m_at + 48, 0)
    struct.pack_into("<i", m_buf, m_at + 56, 0)
    struct.pack_into("<I", m_buf, m_at + 60, 0)
    struct.pack_into("<II", m_buf, m_at + 120, 2, 128)
    struct.pack_into("<6I", m_buf, m_at + 128, 0, 0, 3, 0, 3, 0)
    struct.pack_into("<6I", m_buf, m_at + 152, 1, 3, 3, 3, 3, 1)

    toc = bytearray(mesh_info_off + len(m_buf))
    toc[stream_info_off : stream_info_off + len(st_buf)] = st_buf
    toc[mesh_info_off:] = m_buf
    struct.pack_into("<I", toc, 0x2C, 10800438)
    struct.pack_into("<I", toc, 0x5C, stream_info_off)
    struct.pack_into("<I", toc, 0x64, mesh_info_off)
    return PatchEntryPayload(
        file_id=0x1234,
        type_id=TYPE_UNIT,
        toc_data=bytes(toc),
        gpu_data=bytes(gpu),
    )


def _write_two_section_patch(tmp_path: Path, name: str = "abc.patch_0") -> Path:
    from skyrim_to_hd2.ias_exporter import PATCH_TOC_MAGIC, write_patch_triad

    payload = _make_two_section_unit_payload()
    patch_path = tmp_path / name
    header = struct.pack("<I", PATCH_TOC_MAGIC) + b"\x00" * 68
    write_patch_triad(patch_path, header, [payload])
    return patch_path


def test_wave15_patch_unit_meshes_honor_section_vertex_offset(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    from skyrim_to_hd2.hd2_bridge import extract_hd2_patch_unit_meshes

    patch_path = _write_two_section_patch(tmp_path)
    meshes = extract_hd2_patch_unit_meshes(None, patch_path)  # type: ignore[arg-type]
    assert len(meshes) == 1
    _name, verts, tris = meshes[0]
    assert verts.shape == (6, 3)
    assert tris.tolist() == [[0, 1, 2], [3, 4, 5]]
    assert float(verts[3:, 0].min()) == pytest.approx(10.0)


def test_wave15_vrc_source_accepts_7z_001_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("numpy")
    from skyrim_to_hd2 import vrc_worker

    src = tmp_path / "Avatar.7z.001"
    src.write_bytes(b"7z")
    calls: list[Path] = []

    def fake_extract(src_path: Path, out_root: Path, password: str = "") -> list[str]:
        calls.append(Path(src_path))
        out_root.mkdir(parents=True, exist_ok=True)
        fbx = out_root / "Avatar.fbx"
        fbx.write_bytes(b"fbx")
        return [str(fbx)]

    monkeypatch.setattr(vrc_worker, "_extract_7z_archive", fake_extract)
    res = vrc_worker.resolve_vrc_source(src, work_dir=tmp_path / "work")
    assert calls == [src]
    assert Path(res["fbx_path"]).name == "Avatar.fbx"
