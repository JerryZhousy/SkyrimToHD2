"""Wave-14 offline regression tests for pure-Python / offline core defects."""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path

import pytest


def _make_two_section_unit_payload():
    """Minimal Unit with two material sections: section 1 has vertex offset 3 and local indices 0..2."""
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
    struct.pack_into("<IIIQ", st_buf, st0 + 8, 0, 2, 0, 0)  # position: vec3_float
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
    # (mat_slot, vertex_offset, vertex_count, index_offset, index_count, group)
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


def test_wave14_tag_ias2_role_nodes_does_not_use_cwd_when_library_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("numpy")
    from skyrim_to_hd2.config import ProjectConfig
    from skyrim_to_hd2.hd2_bridge import tag_ias2_role_nodes

    guid = "be5b2efa-29c5-5bb2-8cf3-64c91b91eeda"
    node_id = "f0c36642-2906-498d-8b8e-bd70082c3186"
    library = {
        "nodes": {
            node_id: {
                "id": node_id,
                "relativePath": "mod",
                "metadata": {
                    "name": "TestMod",
                    "notes": "orig",
                    "createdUtc": "2026-12-17T20:00:00+00:00",
                    "kind": "standard",
                    "sourcePackageGuid": guid,
                    "sourcePackagePath": None,
                },
            }
        }
    }
    (tmp_path / "library.json").write_text(json.dumps(library), encoding="utf-8")
    zip_path = tmp_path / "TestMod_ias2.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "Version": 1,
                    "Guid": guid,
                    "Name": "TestMod",
                    "Options": [{"Name": "启用", "Include": ["Addon"]}],
                }
            ),
        )
        zf.writestr("Addon/9ba626afa44a3aa3.patch_0", b"x")

    cfg = ProjectConfig()
    cfg.paths.hd2_mods_library = ""
    monkeypatch.chdir(tmp_path)
    info = tag_ias2_role_nodes(
        cfg, zip_path, {"ok": True, "applied": {"libraryRoot": "", "importedNodeIds": [node_id]}}
    )
    assert info["tagged"] == []
    assert info["error"]
    saved = json.loads((tmp_path / "library.json").read_text(encoding="utf-8"))
    assert saved["nodes"][node_id]["metadata"]["notes"] == "orig"


def test_wave14_resolve_game_data_dir_does_not_read_cwd_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("numpy")
    from skyrim_to_hd2.config import ProjectConfig
    from skyrim_to_hd2.ias_exporter import _resolve_game_data_dir

    game_dir = tmp_path / "game"
    (game_dir / "data").mkdir(parents=True)
    (tmp_path / "settings.json").write_text(
        json.dumps({"GameDataPath": str(game_dir)}), encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SKYRIM_TO_HD2_HD2_GAME_DATA", raising=False)
    cfg = ProjectConfig()
    cfg.paths.hd2_game_data = ""
    cfg.paths.hd2_manager_root = ""
    resolved = _resolve_game_data_dir(cfg)
    if resolved is not None:
        assert resolved.resolve() != (game_dir / "data").resolve()


def test_wave14_patch_unit_sections_honor_section_vertex_offset(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    from skyrim_to_hd2.hd2_bridge import extract_hd2_patch_unit_sections

    patch_path = _write_two_section_patch(tmp_path)
    sections = extract_hd2_patch_unit_sections(None, patch_path)  # type: ignore[arg-type]
    assert len(sections) == 2
    assert sections[0]["verts"].shape == (3, 3)
    assert float(sections[0]["verts"][:, 0].max()) == pytest.approx(0.0)
    assert sections[1]["verts"].shape == (3, 3)
    assert float(sections[1]["verts"][:, 0].min()) == pytest.approx(10.0)


def test_wave14_ias_slot_mesh_reader_and_lod0_bbox_honor_section_vertex_offset(
    tmp_path: Path,
) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from skyrim_to_hd2.ias_exporter import PATCH_TOC_MAGIC, write_patch_triad
    from skyrim_to_hd2.ias_rig import extract_ias_unique_slot_meshes
    from skyrim_to_hd2.vrc_ias_pack import _unit_lod0_sections

    patch_path = _write_two_section_patch(tmp_path)
    meshes = extract_ias_unique_slot_meshes(tmp_path, {"body:Torso:1111": f"{0x1234:016x}"})
    assert len(meshes) == 1
    slot, verts, tris = meshes[0]
    assert slot == "Torso"
    assert verts.shape == (6, 3)
    assert tris.tolist() == [[0, 1, 2], [3, 4, 5]]
    assert float(verts[3:, 0].min()) == pytest.approx(10.0)

    payload = _make_two_section_unit_payload()
    sections = _unit_lod0_sections(payload.toc_data, payload.gpu_data)
    assert len(sections) == 2
    assert float(sections[0]["bbox_max"][0]) == pytest.approx(0.0)
    assert float(sections[1]["bbox_min"][0]) == pytest.approx(10.0)


def test_wave14_slerp_rot_uses_real_axis_for_half_turn() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from skyrim_to_hd2.hd2_base_mod import _slerp_rot

    r0 = np.eye(3, dtype=np.float64)
    r1 = np.diag([1.0, -1.0, -1.0])  # 180 degrees around +X
    mid = _slerp_rot(r0, r1, 0.5)
    expected = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    assert np.allclose(mid, expected, atol=1e-6)


def test_wave14_composite_preserves_palette_png_alpha(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")
    from skyrim_to_hd2.vrc_worker import _composite_liltoon_material

    png_path = tmp_path / "pal.png"
    idx = np.zeros((8, 8), dtype=np.uint8)
    idx[:, 4:] = 1
    im = Image.fromarray(idx, mode="P")
    palette = [0, 0, 0, 255, 0, 0] + [0] * (256 * 3 - 6)
    im.putpalette(palette)
    im.save(png_path, transparency=0)

    guid = "1" * 32
    mat_path = tmp_path / "PaletteTest.mat"
    mat_path.write_text(
        "%YAML 1.1\n--- !u!21 &2100000\nMaterial:\n"
        "  m_Name: PaletteTest\n"
        "  m_SavedProperties:\n"
        "    m_TexEnvs:\n"
        "    - _MainTex:\n"
        f"        m_Texture: {{fileID: 2800000, guid: {guid}, type: 3}}\n"
        "    m_Colors:\n"
        "    - _Color: {r: 0.5, g: 1, b: 1, a: 1}\n",
        encoding="utf-8",
    )
    res = _composite_liltoon_material(mat_path, {guid: str(png_path)}, tmp_path / "out")
    assert res is not None and res.get("png")
    with Image.open(res["png"]) as out:
        assert out.mode == "RGBA"
        rgba = np.asarray(out.convert("RGBA"))
    assert int(rgba[:, :4, 3].max()) == 0
    assert int(rgba[:, 4:, 3].min()) == 255


def test_wave14_png_has_alpha_detects_palette_transparency(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")
    pytest.importorskip("scipy")
    from skyrim_to_hd2.vrc_pipeline import _png_has_alpha

    idx = np.zeros((8, 8), dtype=np.uint8)
    idx[:, 4:] = 1
    palette = [0, 0, 0, 255, 0, 0] + [0] * (256 * 3 - 6)

    transparent = tmp_path / "transparent_p.png"
    im = Image.fromarray(idx, mode="P")
    im.putpalette(palette)
    im.save(transparent, transparency=0)
    assert _png_has_alpha(transparent) is True

    opaque = tmp_path / "opaque_p.png"
    im2 = Image.fromarray(idx, mode="P")
    im2.putpalette(palette)
    im2.save(opaque)
    assert _png_has_alpha(opaque) is False
