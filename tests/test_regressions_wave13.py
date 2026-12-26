"""Wave-13 offline regression tests for pure-Python / offline core defects."""

from __future__ import annotations

import io
import json
import struct
import tarfile
import zipfile
from pathlib import Path

import pytest


def test_wave13_import_target_ias_patch_uses_patch_zip_even_when_ias2_exists() -> None:
    pytest.importorskip("numpy")
    from skyrim_to_hd2.config import ProjectConfig
    from skyrim_to_hd2.hd2_bridge import resolve_import_sources

    cfg = ProjectConfig()
    cfg.hd2.import_target = "ias_patch"
    picks = resolve_import_sources(
        cfg,
        mode="both",
        ias2_zip="out/a_ias2.zip",
        ias_patch_zip="out/a_patch.zip",
        native_zip="out/a_native.zip",
    )
    assert [p.as_posix() for p in picks] == ["out/a_patch.zip"]


def test_wave13_parse_trailing_json_skips_log_braces_and_trailing_noise() -> None:
    pytest.importorskip("numpy")
    from skyrim_to_hd2.vrc_ias_pack import _parse_trailing_json

    text = (
        "[INFO] build {phase 1}\n"
        '{"isSuccess": true, "mainModZip": "out/Main.zip"}\n'
        "done {extra}"
    )
    assert _parse_trailing_json(text) == {
        "isSuccess": True,
        "mainModZip": "out/Main.zip",
    }
    assert _parse_trailing_json("no json {oops}") is None


def test_wave13_vrc_archive_extraction_rejects_drive_qualified_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("numpy")
    from skyrim_to_hd2 import vrc_worker

    anchor = (Path(tmp_path).drive or "C:").rstrip(":").upper()
    evil_drive = "Z" if anchor != "Z" else "Y"
    root_resolved = tmp_path.resolve()
    escaped: list[str] = []
    real_write = Path.write_bytes
    real_mkdir = Path.mkdir

    def _inside(p: Path) -> bool:
        try:
            rp = p.resolve()
        except OSError:
            return False
        return rp == root_resolved or root_resolved in rp.parents

    def guarded_write(self: Path, data: bytes) -> int:
        if not _inside(self):
            escaped.append(str(self))
            return len(data)
        return real_write(self, data)

    def guarded_mkdir(self: Path, *args: object, **kwargs: object) -> None:
        if not _inside(self):
            escaped.append(str(self))
            return None
        return real_mkdir(self, *args, **kwargs)

    work = tmp_path / "work"
    work.mkdir()
    src_zip = tmp_path / "src.zip"
    with zipfile.ZipFile(src_zip, "w") as zf:
        zf.writestr(f"{evil_drive}:/evil.txt", b"pwned")
        zf.writestr("Avatar.fbx", b"fbx")

    pkg = tmp_path / "evil.unitypackage"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in (
            ("bad/pathname", f"{evil_drive}:/evil2.txt".encode("utf-8")),
            ("bad/asset", b"pwned"),
            ("safe/pathname", b"Safe.txt"),
            ("safe/asset", b"ok"),
        ):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    pkg.write_bytes(buf.getvalue())

    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w") as zf:
        zf.writestr(f"{evil_drive}:/evil3.txt", b"pwned")
        zf.writestr("Outfit.fbx", b"fbx")
    outfit_zip = tmp_path / "outfit.zip"
    with zipfile.ZipFile(outfit_zip, "w") as zf:
        zf.writestr("inner.zip", inner_buf.getvalue())

    monkeypatch.setattr(Path, "write_bytes", guarded_write)
    monkeypatch.setattr(Path, "mkdir", guarded_mkdir)

    res = vrc_worker.resolve_vrc_source(src_zip, work_dir=work)
    assert Path(res["fbx_path"]).name == "Avatar.fbx"

    unpacked = vrc_worker._unpack_unitypackage(pkg, work / "unpacked")
    assert (work / "unpacked" / "Safe.txt").is_file()
    assert len(unpacked) == 1

    outfit_res = vrc_worker.resolve_vrc_outfit_source(outfit_zip, work_dir=work)
    assert Path(outfit_res["fbx_path"]).name == "Outfit.fbx"
    assert escaped == []


def _make_lod_order_unit() -> tuple[bytes, bytes]:
    """Unit whose mesh table lists LOD1 before LOD0 (real vpk2patch layout is LOD3..LOD0)."""
    n_v = 6
    stride = 12
    gpu = bytearray()
    for z in (0.0, 0.0, 0.0, 1.0, 1.0, 1.0):
        gpu += struct.pack("<3f", 0.0, 0.0, z)
    while len(gpu) % 4:
        gpu.append(0)
    i_off = len(gpu)
    gpu += struct.pack("<6H", 0, 1, 2, 0, 1, 2)
    gpu += b"\x00" * max(0, 2048 - len(gpu))

    stream_info_off = 0x80
    stream_buf = bytearray(16 + 432)
    struct.pack_into("<II", stream_buf, 0, 1, 16)
    st0 = 16
    struct.pack_into("<IIIQ", stream_buf, st0 + 8, 0, 2, 0, 0)  # position vec3_float
    struct.pack_into("<Q", stream_buf, st0 + 328, 1)
    struct.pack_into("<II", stream_buf, st0 + 352, n_v, stride)
    struct.pack_into("<II", stream_buf, st0 + 392, 6, 0)
    struct.pack_into("<IIII", stream_buf, st0 + 416, 0, n_v * stride, i_off, 12)

    mesh_info_off = stream_info_off + len(stream_buf)
    mesh_buf = bytearray(12 + 2 * 160)
    struct.pack_into("<I", mesh_buf, 0, 2)
    struct.pack_into("<II", mesh_buf, 4, 12, 12 + 160)
    for i, (lod, voff, ioff) in enumerate(((1, 3, 0), (0, 0, 3))):
        m_at = 12 + i * 160
        struct.pack_into("<I", mesh_buf, m_at + 48, 0)
        struct.pack_into("<i", mesh_buf, m_at + 56, lod)
        struct.pack_into("<I", mesh_buf, m_at + 60, 0)
        struct.pack_into("<II", mesh_buf, m_at + 120, 1, 128)
        struct.pack_into("<6I", mesh_buf, m_at + 128, 0, voff, 3, ioff, 3, 0)

    toc = bytearray(mesh_info_off + len(mesh_buf))
    toc[stream_info_off : stream_info_off + len(stream_buf)] = stream_buf
    toc[mesh_info_off:] = mesh_buf
    struct.pack_into("<I", toc, 0x2C, 10800438)
    struct.pack_into("<I", toc, 0x5C, stream_info_off)
    struct.pack_into("<I", toc, 0x64, mesh_info_off)
    return bytes(toc), bytes(gpu)


def test_wave13_ias_preview_mesh_reader_selects_lod0_not_first_lod(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    from skyrim_to_hd2.ias_exporter import (
        PATCH_TOC_MAGIC,
        TYPE_UNIT,
        PatchEntryPayload,
        write_patch_triad,
    )
    from skyrim_to_hd2.ias_rig import extract_ias_unique_slot_meshes

    toc, gpu = _make_lod_order_unit()
    patch_path = tmp_path / "abc.patch_0"
    header = struct.pack("<I", PATCH_TOC_MAGIC) + b"\x00" * 68
    write_patch_triad(
        patch_path,
        header,
        [PatchEntryPayload(file_id=0x1234, type_id=TYPE_UNIT, toc_data=toc, gpu_data=gpu)],
    )
    meshes = extract_ias_unique_slot_meshes(tmp_path, {"body:Torso:1111": f"{0x1234:016x}"})
    assert len(meshes) == 1
    slot, verts, tris = meshes[0]
    assert slot == "Torso"
    assert verts.shape == (3, 3)
    assert tris.shape == (1, 3)
    assert float(verts[:, 2].max()) == pytest.approx(0.0)


def _make_fmt3_weight_unit(names63: list[str]) -> object:
    """Minimal valid Unit with fmt-3 (float4) skin weights: v0 = 100% node 2 (hips)."""
    import numpy as np

    from skyrim_to_hd2.ias_exporter import TYPE_UNIT, PatchEntryPayload, murmur32_hd2

    node_names = ["root", "boss", "hips", "chest", "head"]
    node_pos = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.3), (0.0, 0.0, 1.7)]
    n_nodes = len(node_names)
    stride = 36
    n_v = 3
    vbuf = np.zeros((n_v, stride), dtype=np.uint8)
    for vi in range(n_v):
        vbuf[vi, 0:12] = np.array([0.0, 0.0, 1.0], dtype=np.float32).view(np.uint8)
        vbuf[vi, 12:16] = np.array([512 | (512 << 10)], dtype=np.uint32).view(np.uint8)
        vbuf[vi, 16:32] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32).view(np.uint8)
        vbuf[vi, 32:36] = np.array([2, 3, 3, 3], dtype=np.uint8)
    tris = np.array([[0, 1, 2]], dtype=np.uint16)
    gpu = bytearray(vbuf.tobytes())
    while len(gpu) % 4:
        gpu.append(0)
    i_off = len(gpu)
    gpu += tris.tobytes()
    gpu += b"\x00" * max(0, 4096 - len(gpu))

    t_off = 0x100
    t_buf = bytearray(16 + n_nodes * 136)
    struct.pack_into("<4I", t_buf, 0, n_nodes, 0, 0, 0)
    loc_off = 16
    mat_off = loc_off + n_nodes * 64
    ent_off = mat_off + n_nodes * 64
    hsh_off = ent_off + n_nodes * 4
    for i, (nm, pos) in enumerate(zip(node_names, node_pos)):
        struct.pack_into(
            "<9f3f3ff", t_buf, loc_off + i * 64,
            1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0,
        )
        world = np.eye(4, dtype=np.float64)
        world[3, :3] = pos
        struct.pack_into("<16f", t_buf, mat_off + i * 64, *world.reshape(-1).tolist())
        struct.pack_into("<HH", t_buf, ent_off + i * 4, 0 if i == 0 else 1, 0 if i == 0 else i - 1)
        struct.pack_into("<I", t_buf, hsh_off + i * 4, murmur32_hd2(nm))
    while len(t_buf) % 16:
        t_buf.append(0)

    nb = n_nodes
    mat_o, ri_o = 16, 16 + nb * 64
    rm_o = ri_o + nb * 4
    rec = bytearray(rm_o + 4 + 8 + nb * 4)
    struct.pack_into("<4I", rec, 0, nb, mat_o, ri_o, rm_o)
    for k in range(nb):
        struct.pack_into("<16f", rec, mat_o + k * 64, *np.eye(4).reshape(-1).tolist())
        struct.pack_into("<I", rec, ri_o + k * 4, k)
    struct.pack_into("<I", rec, rm_o, 1)
    struct.pack_into("<II", rec, rm_o + 4, 12, nb)
    for k in range(nb):
        struct.pack_into("<I", rec, rm_o + 12 + k * 4, k)
    bi_block = bytearray(struct.pack("<I", 1) + struct.pack("<I", 8) + bytes(rec))

    st_off = t_off + len(t_buf) + len(bi_block)
    st_buf = bytearray(16 + 432)
    struct.pack_into("<II", st_buf, 0, 1, 16)
    st0 = 16
    for ci, (kind, fmt, cidx) in enumerate([(0, 2, 0), (1, 30, 0), (7, 3, 0), (6, 28, 0)]):
        struct.pack_into("<IIIQ", st_buf, st0 + 8 + 20 * ci, kind, fmt, cidx, 0)
    struct.pack_into("<Q", st_buf, st0 + 328, 4)
    struct.pack_into("<II", st_buf, st0 + 352, n_v, stride)
    struct.pack_into("<II", st_buf, st0 + 392, 3, 0)
    struct.pack_into("<IIII", st_buf, st0 + 416, 0, len(vbuf), i_off, 6)

    m_off = st_off + len(st_buf)
    m_buf = bytearray(8 + 160)
    struct.pack_into("<II", m_buf, 0, 1, 8)
    m_at = 8
    struct.pack_into("<I", m_buf, m_at + 48, 0)
    struct.pack_into("<i", m_buf, m_at + 56, 0)
    struct.pack_into("<I", m_buf, m_at + 60, 0)
    struct.pack_into("<II", m_buf, m_at + 120, 1, 128)
    struct.pack_into("<6I", m_buf, m_at + 128, 0, 0, n_v, 0, 3, 0)

    toc = bytearray(m_off + len(m_buf))
    toc[t_off : t_off + len(t_buf)] = t_buf
    toc[t_off + len(t_buf) : t_off + len(t_buf) + len(bi_block)] = bi_block
    toc[st_off : st_off + len(st_buf)] = st_buf
    toc[m_off:] = m_buf
    for off, val in (
        (0x2C, 10800438),
        (0x34, t_off),
        (0x58, t_off + len(t_buf)),
        (0x5C, st_off),
        (0x64, m_off),
    ):
        struct.pack_into("<I", toc, off, val)
    return PatchEntryPayload(file_id=0x1234, type_id=TYPE_UNIT, toc_data=bytes(toc), gpu_data=bytes(gpu))


def test_wave13_ias_custom_rig_decodes_float4_bone_weights() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from skyrim_to_hd2 import hd2unit
    from skyrim_to_hd2.hd2_base_ias_rig import (
        BaseModIasCustomRig,
        upgrade_merged_units_to_ias_custom_rig,
    )
    from skyrim_to_hd2.ias_exporter import murmur32_hd2

    data_path = Path(__file__).resolve().parents[1] / "skyrim_to_hd2" / "data" / "ias_source_63.json"
    names63 = json.loads(data_path.read_text(encoding="utf-8"))["names"]
    ent = _make_fmt3_weight_unit(names63)
    rig = BaseModIasCustomRig(
        canonical_world_col={nm: np.eye(4, dtype=np.float64) for nm in names63},
        extra_bones=[],
        jiggle_bone_names=[],
        z_ground_shift=0.0,
        posture_strength=0.0,
        has_boots=False,
        breast_weight=0.0,
    )
    upgraded, _logs = upgrade_merged_units_to_ias_custom_rig(
        {"abcdef": ent},
        {"abcdef"},
        rig,
        names63,
        base_skin_hexes=set(),
        unit_roles={},
        shoulder_weight_fix=False,
        knee_joint_refit=False,
    )
    out = upgraded["abcdef"]
    toc = out.toc_data
    toff = struct.unpack_from("<I", toc, 0x34)[0]
    ncnt = struct.unpack_from("<I", toc, toff)[0]
    hsh = toff + 16 + ncnt * 132
    hash_to_name = {murmur32_hd2(nm): nm for nm in names63}
    node_names = [hash_to_name.get(struct.unpack_from("<I", toc, hsh + i * 4)[0], "") for i in range(ncnt)]

    boff = struct.unpack_from("<I", toc, 0x58)[0]
    rel = struct.unpack_from("<I", toc, boff + 4)[0]
    at = boff + rel
    nb, _mo, rio, _rmo = struct.unpack_from("<4I", toc, at)
    r_idx = struct.unpack_from(f"<{nb}I", toc, at + rio)

    unit = hd2unit.Unit(toc, bytearray(out.gpu_data))
    v0 = unit.vertices(unit.streams[0])[0]
    assert v0[3] == pytest.approx((1.0, 0.0, 0.0, 0.0), abs=1e-4)
    assert v0[4][0] == 0
    assert node_names[r_idx[0]] == "hips"
