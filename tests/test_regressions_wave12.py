"""Wave-12 offline regression tests for pure-Python and offline core defects."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

from skyrim_to_hd2 import hd2_anim, mo2
from skyrim_to_hd2.config import ProjectConfig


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


def test_wave12_empty_skyrim_paths_do_not_resolve_against_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd_skel = (
        tmp_path
        / "meshes"
        / "actors"
        / "character"
        / "character assets female"
        / "skeleton_female.nif"
    )
    cwd_skel.parent.mkdir(parents=True)
    cwd_skel.write_bytes(b"skel")

    cwd_erin_body = tmp_path / "Meshes" / "actors" / "Erin" / "femalebody_1.nif"
    cwd_erin_body.parent.mkdir(parents=True)
    cwd_erin_body.write_bytes(b"body")

    cwd_3ba_body = (
        tmp_path
        / "meshes"
        / "actors"
        / "character"
        / "character assets"
        / "femalebody_1.nif"
    )
    cwd_3ba_body.parent.mkdir(parents=True)
    cwd_3ba_body.write_bytes(b"body")

    monkeypatch.chdir(tmp_path)
    cfg = _isolated_config()

    cfg.body.preset = "3ba"
    cfg.body.weight = "1"
    vfs = mo2.Mo2Vfs(cfg)
    with pytest.raises(FileNotFoundError):
        vfs.resolve_skeleton()
    assert vfs.resolve_body_nifs() == {}

    cfg.body.preset = "erin"
    cfg.body.weight = "1"
    vfs = mo2.Mo2Vfs(cfg)
    assert vfs.resolve_body_nifs() == {}


def test_wave12_scan_animation_patches_reports_malformed_payloads_without_aborting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Entry:
        def __init__(self, type_id: int, file_id: int, toc_data: bytes) -> None:
            self.type_id = type_id
            self.file_id = file_id
            self.toc_data = toc_data
            self.stream_data = b""
            self.gpu_data = b""

    valid_anim = hd2_anim.StingrayAnimation(
        states=[
            hd2_anim.BoneState(False, False, False, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0])
        ],
        entries=[],
    ).to_bytes()
    entries = [
        _Entry(hd2_anim.TYPE_BONES, 0x1111, b"\x01\x02"),
        _Entry(hd2_anim.TYPE_ANIMATION, 0x2222, b"\x01"),
        _Entry(hd2_anim.TYPE_ANIMATION, 0x3333, valid_anim),
    ]

    fake_ias = types.ModuleType("skyrim_to_hd2.ias_exporter")
    fake_ias.parse_patch_toc = lambda _path: (b"", 0, entries)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "skyrim_to_hd2.ias_exporter", fake_ias)
    import skyrim_to_hd2

    monkeypatch.setattr(skyrim_to_hd2, "ias_exporter", fake_ias, raising=False)

    root = tmp_path / "mod"
    root.mkdir()
    (root / "9ba626afa44a3aa3.patch_0").write_bytes(b"patch")

    rows = hd2_anim.scan_animation_patches(tmp_path, expect_bones=1)
    by_id = {row["fileId"]: row for row in rows if "fileId" in row}
    assert set(by_id) == {0x1111, 0x2222, 0x3333}
    assert by_id[0x1111]["kind"] == "bones"
    assert "error" in by_id[0x1111]
    assert by_id[0x2222]["kind"] == "animation"
    assert "error" in by_id[0x2222]
    assert by_id[0x3333]["status"] == "player"
    assert by_id[0x3333]["boneCount"] == 1


def test_wave12_vrc_outfit_source_accepts_7z_001_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("numpy")
    from skyrim_to_hd2 import vrc_worker

    src = tmp_path / "Outfit.7z.001"
    src.write_bytes(b"7z")
    calls: list[Path] = []
    monkeypatch.setattr(
        vrc_worker,
        "_list_archive_members",
        lambda p: calls.append(p) or [],
    )
    with pytest.raises(FileNotFoundError, match="No outfit package found"):
        vrc_worker.resolve_vrc_outfit_source(src, work_dir=tmp_path / "work")
    assert calls == [src]


def test_wave12_vrc_composite_cache_invalidates_auxiliary_normal_map(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")
    from skyrim_to_hd2.vrc_worker import _composite_liltoon_material

    base_png = tmp_path / "base.png"
    bump_png = tmp_path / "bump.png"
    Image.new("RGBA", (32, 32), (200, 60, 60, 255)).save(base_png)
    Image.new("RGBA", (32, 32), (128, 40, 255, 255)).save(bump_png)

    g_base = "10000000000000000000000000000001"
    g_bump = "20000000000000000000000000000002"
    mat_path = tmp_path / "CacheTest.mat"
    mat_path.write_text(
        "%YAML 1.1\n--- !u!21 &2100000\nMaterial:\n"
        "  m_Name: CacheTest\n"
        "  m_SavedProperties:\n"
        "    m_TexEnvs:\n"
        "    - _MainTex:\n"
        f"        m_Texture: {{fileID: 2800000, guid: {g_base}, type: 3}}\n"
        "    - _BumpMap:\n"
        f"        m_Texture: {{fileID: 2800000, guid: {g_bump}, type: 3}}\n"
        "    m_Floats:\n"
        "    - _UseBumpMap: 1\n"
        "    m_Colors:\n"
        "    - _Color: {r: 1, g: 1, b: 1, a: 1}\n",
        encoding="utf-8",
    )
    gmap = {g_base: str(base_png), g_bump: str(bump_png)}
    out_dir = tmp_path / "out"

    res1 = _composite_liltoon_material(mat_path, gmap, out_dir)
    assert res1 is not None and res1.get("normal_png")
    n1 = np.asarray(Image.open(res1["normal_png"]).convert("RGB"))
    assert float(n1[..., 1].mean()) > 200.0

    Image.new("RGBA", (32, 32), (128, 200, 255, 255)).save(bump_png)
    st = bump_png.stat()
    os.utime(bump_png, (st.st_atime + 2, st.st_mtime + 2))

    res2 = _composite_liltoon_material(mat_path, gmap, out_dir)
    assert res2 is not None and res2.get("normal_png")
    n2 = np.asarray(Image.open(res2["normal_png"]).convert("RGB"))
    assert float(n2[..., 1].mean()) < 100.0


def test_wave12_hd2_bridge_try_parse_json_skips_log_noise_and_trailing_text() -> None:
    pytest.importorskip("numpy")
    from skyrim_to_hd2.hd2_bridge import _try_parse_json

    assert _try_parse_json('log {not json}\n{"ok": true}\ndone') == {"ok": True}
    assert _try_parse_json('{"a": {"b": 1}} trailing') == {"a": {"b": 1}}
    assert _try_parse_json("no json here") is None
