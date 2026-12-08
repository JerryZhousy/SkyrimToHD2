"""Unit tests for Source Engine, VTF, Patch TOC, and IAS binary format contracts."""

from __future__ import annotations

import hashlib
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

import numpy as np

from skyrim_to_hd2.ias_exporter import (
    PATCH_TOC_MAGIC,
    RigTargetSpec,
    TYPE_PACKAGE,
    TYPE_UNIT,
    PatchEntryPayload,
    _convert_unit_to_ias_point,
    _ias_isolation_id,
    _ias_sdk_point_unit_id,
    build_hd2phys_bytes,
    build_rigbin_bytes,
    build_stingray_package_bytes,
    compute_skeleton_fingerprint,
    fnv1a_64,
    murmur32_hd2,
    murmur64_hd2,
    parse_patch_toc,
    write_patch_triad,
)
from skyrim_to_hd2.materials import (
    CompiledMaterial,
    _pow2_fit,
    _prepare_tangent_normal,
    apply_skintone_lift,
    encode_vtf_rgba8888,
)
from skyrim_to_hd2.skeleton import RetargetedPart, SourceBoneSpec
from skyrim_to_hd2.source_writer import compile_source_model, write_vpk


class TestVtfAndMaterials(unittest.TestCase):
    def test_vtf_v72_header_layout(self) -> None:
        rgba = np.full((16, 32, 4), [10, 20, 30, 255], dtype=np.uint8)
        raw = encode_vtf_rgba8888(rgba)
        self.assertEqual(len(raw), 80 + 16 * 32 * 4)
        self.assertEqual(raw[:4], b"VTF\x00")
        major, minor, hdr_sz, w, h = struct.unpack_from("<IIIHH", raw, 4)
        self.assertEqual((major, minor, hdr_sz, w, h), (7, 2, 80, 32, 16))
        flags, frames, first_frame = struct.unpack_from("<IHH", raw, 20)
        self.assertEqual((flags, frames, first_frame), (0x2000, 1, 0))
        fmt = struct.unpack_from("<I", raw, 52)[0]
        self.assertEqual(fmt, 0)
        self.assertEqual(raw[56], 1)     # mipCount
        self.assertEqual(raw[57], 0xFF)  # lowResFormat = none
        self.assertEqual(struct.unpack_from("<H", raw, 63)[0], 1)  # depth = 1

    def test_prepare_tangent_normal_reconstructs_bc5_z_and_rejects_msn(self) -> None:
        # BC5-like flat tangent normal with empty B channel (0)
        bc5 = np.full((16, 16, 4), [128, 128, 0, 128], dtype=np.uint8)
        cleaned, rej = _prepare_tangent_normal(bc5, flip_green=False)
        self.assertIsNone(rej)
        self.assertIsNotNone(cleaned)
        assert cleaned is not None
        self.assertGreaterEqual(int(cleaned[:, :, 2].mean()), 250)
        self.assertTrue(np.all(cleaned[:, :, 3] == 255))

        # Model-space normal with strong directional bias must be rejected
        msn = np.full((16, 16, 4), [230, 40, 180, 255], dtype=np.uint8)
        cleaned_msn, rej_msn = _prepare_tangent_normal(msn, flip_green=False)
        self.assertIsNone(cleaned_msn)
        self.assertIsNotNone(rej_msn)

    def test_skintone_lift_neutral_identity_and_porcelain_lift(self) -> None:
        base = np.full((4, 4, 3), 0.55, dtype=np.float32)
        neutral = apply_skintone_lift(base, (0.5, 0.5, 0.5), 1.0)
        np.testing.assert_allclose(neutral, base, atol=1e-5)

        lifted = apply_skintone_lift(base, (1.0, 1.0, 1.0), 1.0)
        self.assertGreater(float(lifted.mean()), float(base.mean()) + 0.10)
        self.assertLessEqual(float(lifted.max()), 0.92)

    def test_pow2_fit(self) -> None:
        self.assertEqual(_pow2_fit(4096, 2048, 2048), (2048, 1024))
        self.assertEqual(_pow2_fit(300, 300, 1024), (256, 256))


class TestSourceBinaryCompiler(unittest.TestCase):
    def test_compile_source_model_flips_vtx_winding_to_cw_and_writes_vpk(self) -> None:
        bones = [
            SourceBoneSpec("ValveBiped.Bip01_Pelvis", -1, np.eye(4, dtype=np.float64), is_jiggle=False),
            SourceBoneSpec("Hair_1", 0, np.eye(4, dtype=np.float64), is_jiggle=True),
        ]
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        norms = np.array([[0.0, 0.0, 1.0]] * 3, dtype=np.float64)
        uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        tris_ccw = np.array([[0, 1, 2]], dtype=np.int32)
        bi = np.zeros((3, 3), dtype=np.uint8)
        bw = np.array([[1.0, 0.0, 0.0]] * 3, dtype=np.float32)
        part = RetargetedPart("test_part", "mat_0", verts, norms, uvs, tris_ccw, bi, bw, toggleable=True)
        mat = CompiledMaterial(name="mat_0", vmt_text='"VertexLitGeneric" {}\n')

        mdl, vvd, vtx = compile_source_model("survivors/test.mdl", "models/test", bones, [part], [mat])

        self.assertEqual(mdl[:4], b"IDST")
        self.assertEqual(struct.unpack_from("<i", mdl, 4)[0], 49)
        self.assertEqual(vvd[:4], b"IDSV")
        self.assertEqual(struct.unpack_from("<i", vvd, 4)[0], 4)
        self.assertEqual(len(vvd), 64 + 3 * 48)

        # Verify VTX v7 header and CW triangle flip (0, 1, 2) -> (0, 2, 1)
        vtx_ver, _, _, _, _, _, _, n_bp, bp_off = struct.unpack_from("<9i", vtx, 0)
        self.assertEqual(vtx_ver, 7)
        self.assertEqual(n_bp, 1)
        n_mods, mod_rel = struct.unpack_from("<ii", vtx, bp_off)
        self.assertEqual(n_mods, 2)  # toggleable emits [main, blank]
        mod0_pos = bp_off + mod_rel
        _n_lods, lod_rel = struct.unpack_from("<ii", vtx, mod0_pos)
        lod0_pos = mod0_pos + lod_rel
        _n_meshes, mesh_rel, _sp = struct.unpack_from("<iif", vtx, lod0_pos)
        mesh0_pos = lod0_pos + mesh_rel
        _n_sg, sg_rel, _fl = struct.unpack_from("<iiB", vtx, mesh0_pos)
        sg0_pos = mesh0_pos + sg_rel
        nv, _v_rel, ni, i_rel = struct.unpack_from("<iiii", vtx, sg0_pos)
        self.assertEqual((nv, ni), (3, 3))
        written_idx = struct.unpack_from("<3H", vtx, sg0_pos + i_rel)
        self.assertEqual(written_idx, (0, 2, 1))

        with tempfile.TemporaryDirectory() as tmp:
            vpk_p = write_vpk(Path(tmp) / "test.vpk", {"models/test.mdl": mdl, "models/test.vvd": vvd})
            raw_vpk = vpk_p.read_bytes()
            sig, ver, tree_sz = struct.unpack_from("<III", raw_vpk, 0)
            self.assertEqual((sig, ver), (0x55AA1234, 1))
            self.assertEqual(len(raw_vpk), 12 + tree_sz + len(mdl) + len(vvd))

    def test_meshopt_reorder_preserves_geometry_and_prunes_dead_verts(self) -> None:
        from skyrim_to_hd2 import source_writer as sw_mod

        if sw_mod._meshopt is None:
            self.skipTest("meshopt optional dependency not installed")

        # 5 vertices where vertex 2 is unused/dead, and triangles reference out-of-order vertices
        verts = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [99.0, 99.0, 99.0],  # dead vertex
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ], dtype=np.float64)
        norms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (5, 1))
        uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.5], [0.0, 1.0], [1.0, 1.0]], dtype=np.float64)
        tris = np.array([[3, 4, 1], [0, 1, 3]], dtype=np.int32)
        bi = np.zeros((5, 3), dtype=np.uint8)
        bw = np.array([[1.0, 0.0, 0.0]] * 5, dtype=np.float32)
        part = RetargetedPart("p", "m", verts, norms, uvs, tris, bi, bw)

        opt = sw_mod._optimize_part_mesh_cache(part)
        self.assertEqual(len(opt.vertices), 4)  # dead vertex removed
        self.assertEqual(len(opt.triangles), 2)
        orig_tri_verts = {tuple(map(tuple, verts[t])) for t in tris}
        opt_tri_verts = {tuple(map(tuple, opt.vertices[t])) for t in opt.triangles}
        self.assertEqual(orig_tri_verts, opt_tri_verts)


class TestIasBinaryContracts(unittest.TestCase):
    def test_isolation_id_uses_blake2s_12_bytes(self) -> None:
        pid = "0123456789abcdef0123456789abcdef"
        arch = "D2FDE496226BE96F"
        expected = "owned_" + hashlib.blake2s(f"{pid}\0{arch.lower()}".encode("utf-8"), digest_size=12).hexdigest()
        got = _ias_isolation_id(pid, arch)
        self.assertEqual(got, expected)
        self.assertEqual(len(got), 6 + 24)

    def test_sdk_point_unit_id_uses_blake2b_hd2point_little_endian(self) -> None:
        pid = "proj_test"
        arch = "59D238094A164C88"
        src = "0000000000001234"
        payload = f"HD2ArmorPoint1\0{pid}\0{arch.lower()}\0{int(src, 16)}".encode("utf-8")
        expected = int.from_bytes(hashlib.blake2b(payload, digest_size=8, person=b"HD2Point").digest(), "little")
        self.assertEqual(_ias_sdk_point_unit_id(pid, arch, src), expected)

    def test_hashes_deterministic(self) -> None:
        h64 = murmur64_hd2("hips")
        h32 = murmur32_hd2("hips")
        self.assertEqual(h32, (h64 >> 32) & 0xFFFFFFFF)
        self.assertNotEqual(h32, 0)
        self.assertNotEqual(fnv1a_64("hips"), 0)

    def test_patch_toc_write_parse_roundtrip_and_gpu_dedup(self) -> None:
        hdr_prefix = bytearray(72)
        struct.pack_into("<III", hdr_prefix, 0, PATCH_TOC_MAGIC, 0, 0)
        shared_gpu = b"\xAB" * 2048
        entries = [
            PatchEntryPayload(file_id=0x1111, type_id=TYPE_PACKAGE, toc_data=build_stingray_package_bytes([], [0x2222, 0x3333])),
            PatchEntryPayload(file_id=0x2222, type_id=TYPE_UNIT, toc_data=b"T" * 128, gpu_data=shared_gpu),
            PatchEntryPayload(file_id=0x3333, type_id=TYPE_UNIT, toc_data=b"U" * 128, gpu_data=shared_gpu),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p0 = Path(tmp) / "test.patch_0"
            write_patch_triad(p0, bytes(hdr_prefix), entries)
            gpu_file = Path(str(p0) + ".gpu_resources")
            # Deduplicated GPU blob should store shared_gpu only once
            self.assertEqual(gpu_file.stat().st_size, len(shared_gpu))
            _hp, _toff, parsed = parse_patch_toc(p0)
            self.assertEqual(len(parsed), 3)
            by_id = {e.file_id: e for e in parsed}
            self.assertEqual(by_id[0x2222].gpu_data, shared_gpu)
            self.assertEqual(by_id[0x3333].gpu_data, shared_gpu)

    def test_rigbin_and_hd2phys_crc_and_structure(self) -> None:
        ident_3x4 = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        source_block = b"\x00" * (63 * 120)
        targets = [
            RigTargetSpec("hips", -1, 1, 0, 0x0421, ident_3x4, (0.0, 0.0, 1.0), murmur32_hd2("hips"), False),
            RigTargetSpec("chest", 0, 4, 1, 0x0421, (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0.3), (0.0, 0.0, 1.3), murmur32_hd2("chest"), False),
            RigTargetSpec("l_thigh", 0, 50, 2, 0x0421, (1, 0, 0, -0.1, 0, 1, 0, 0, 0, 0, 1, -0.05), (-0.1, 0.0, 0.95), murmur32_hd2("l_thigh"), False),
            # Dedicated *_rt anchor + simulated bone + *_tp tip (3-node chain)
            RigTargetSpec("phys_z_rt", 1, 4, 3, 0x0120, (1, 0, 0, 0, 0, 1, 0, 0.05, 0, 0, 1, 0), (0.0, 0.05, 1.3), murmur32_hd2("phys_z_rt"), True),
            RigTargetSpec("phys_z", 3, 4, 4, 0x0120, (1, 0, 0, 0, 0, 1, 0, 0.03, 0, 0, 1, 0), (0.0, 0.08, 1.3), murmur32_hd2("phys_z"), True),
            RigTargetSpec("phys_z_tp", 4, 4, 5, 0x0120, (1, 0, 0, 0, 0, 1, 0, 0.05, 0, 0, 1, 0), (0.0, 0.13, 1.3), murmur32_hd2("phys_z_tp"), True),
            RigTargetSpec("phys_a_rt", 1, 4, 6, 0x0120, (1, 0, 0, 0, 0, 1, 0, 0.05, 0, 0, 1, 0), (0.08, 0.05, 1.3), murmur32_hd2("phys_a_rt"), True),
            RigTargetSpec("phys_a", 6, 4, 7, 0x0120, (1, 0, 0, 0, 0, 1, 0, 0.03, 0, 0, 1, 0), (0.08, 0.08, 1.3), murmur32_hd2("phys_a"), True),
            RigTargetSpec("phys_a_tp", 7, 4, 8, 0x0120, (1, 0, 0, 0, 0, 1, 0, 0.05, 0, 0, 1, 0), (0.08, 0.13, 1.3), murmur32_hd2("phys_a_tp"), True),
        ]

        rig_bytes = build_rigbin_bytes(source_block, [(0x123456789ABCDEF0, 9, targets)])
        self.assertEqual(rig_bytes[:8], b"HD2IRG1\x00")
        ver, hdr_sz, n_src, n_prof, crc, _unk = struct.unpack_from("<6I", rig_bytes, 8)
        self.assertEqual((ver, hdr_sz, n_src, n_prof), (1, 32, 63, 1))
        self.assertEqual(crc, zlib.crc32(rig_bytes[32:]) & 0xFFFFFFFF)
        # Check female gait profile_flags == 8
        prof_flags = struct.unpack_from("<I", rig_bytes, 32 + 63 * 120 + 24)[0]
        self.assertEqual(prof_flags, 8)

        phys_bytes = build_hd2phys_bytes(0x123456789ABCDEF0, 9, targets, include_body_colliders=True, slot_name="Torso")
        self.assertIsNotNone(phys_bytes)
        assert phys_bytes is not None
        self.assertEqual(phys_bytes[:8], b"HD2PHY1\x00")
        p_ver, p_hdr, p_tot, p_crc, p_uid, p_fp, p_pal, p_nt, p_nc, p_nn, p_ncol, _, _, _dt, p_caps, _ = struct.unpack_from(
            "<IIIIQQIIIIIIIfII", phys_bytes, 8
        )
        self.assertEqual((p_ver, p_hdr, p_tot), (1, 80, len(phys_bytes)))
        self.assertEqual(p_crc, zlib.crc32(phys_bytes[80:]) & 0xFFFFFFFF)
        self.assertEqual(p_fp, compute_skeleton_fingerprint(9, targets))
        # 0x081 = 0x001 standard chains | 0x080 "chains carry a substep count"; the DLL rejects
        # substeps=8 under 0x001, and accepts-but-freezes the chain when substeps are 0.
        self.assertEqual(p_caps, 0x081)
        self.assertEqual((p_nc, p_nn), (2, 6))
        # Verify chains are strictly sorted in UTF-8 ascending order (phys_a_chain before phys_z_chain)
        c0_name = phys_bytes[80 : 80 + 64].split(b"\x00", 1)[0].decode("utf-8")
        c1_name = phys_bytes[80 + 120 : 80 + 120 + 64].split(b"\x00", 1)[0].decode("utf-8")
        self.assertEqual((c0_name, c1_name), ("phys_a_chain", "phys_z_chain"))

    def test_breast_chain_tuning_is_scoped_to_phys_breast_names(self) -> None:
        """`phys_breast_*` chains get the dedicated 乳摇 block (two simulated segments + VRChat
        PhysBone parameters), while route A's real 3BA bust bones keep the legacy soft-body block
        so that already-validated baseline never shifts."""

        def _spec(name: str, parent: int, node: int, pos: tuple[float, float, float], custom: bool = True):
            return RigTargetSpec(
                name, parent, 4, node, 0x0120 if custom else 0x0421,
                (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, pos[1]), pos,
                murmur32_hd2(name), custom,
            )

        targets = [
            _spec("chest", -1, 0, (0.0, 0.000, 1.300), custom=False),
            _spec("phys_breast_l_rt", 0, 1, (-0.076, 0.050, 1.300)),
            _spec("phys_breast_l", 1, 2, (-0.076, 0.088, 1.300)),
            _spec("phys_breast_l_2", 2, 3, (-0.082, 0.143, 1.285)),
            _spec("phys_breast_l_tp", 3, 4, (-0.085, 0.168, 1.278)),
            _spec("L_Breast01_rt", 0, 5, (0.076, 0.050, 1.300)),
            _spec("L_Breast01", 5, 6, (0.076, 0.088, 1.300)),
            _spec("L_Breast01_tp", 6, 7, (0.082, 0.143, 1.285)),
        ]
        phys = build_hd2phys_bytes(0x1234, 8, targets, include_body_colliders=False, slot_name="Torso")
        self.assertIsNotNone(phys)
        assert phys is not None

        n_ch = struct.unpack_from("<I", phys, 8 + 40)[0]
        chains: dict[str, tuple[int, float, float, float]] = {}
        p = 80
        for _ in range(n_ch):
            nm = phys[p : p + 63].split(b"\x00")[0].decode()
            _cur, cnt, k, dr, _gx, _gy, gz = struct.unpack_from("<IIff3f", phys, p + 64)
            chains[nm] = (cnt, k, dr, gz)
            p += 120

        # Two simulated segments (`_rt` -> `phys_breast_l` -> `phys_breast_l_2` -> `_tp`)
        self.assertEqual(chains["phys_breast_l_chain"][0], 4)
        self.assertAlmostEqual(chains["phys_breast_l_chain"][1], 14.0, places=4)
        self.assertAlmostEqual(chains["phys_breast_l_chain"][2], 0.48, places=4)
        self.assertAlmostEqual(chains["phys_breast_l_chain"][3], -0.45, places=4)
        # Route A real bone name keeps the legacy 6.5 / 0.22 / -0.85 / 18 deg block
        self.assertEqual(chains["L_Breast01_chain"][0], 3)
        self.assertAlmostEqual(chains["L_Breast01_chain"][1], 6.5, places=4)
        self.assertAlmostEqual(chains["L_Breast01_chain"][2], 0.22, places=4)
        self.assertAlmostEqual(chains["L_Breast01_chain"][3], -0.85, places=4)

        joints: dict[str, tuple[float, float, float]] = {}
        jp = 80 + n_ch * 120
        n_nodes = struct.unpack_from("<I", phys, 8 + 44)[0]
        for j in range(n_nodes):
            nm = phys[jp + j * 164 : jp + j * 164 + 63].split(b"\x00")[0].decode()
            _h, _n, rad, _sim, lo, lim = struct.unpack_from("<QIfIff", phys, jp + j * 164 + 64)
            joints[nm] = (lo * 57.29577951308232, lim * 57.29577951308232, rad)

        # Cone ramp 1.00 / 0.68 / 0.42 / 0.12 of the 10 deg half-angle (chest-wall pivot +
        # controlled secondary lag on `_2`), joint radius 35 mm
        self.assertAlmostEqual(joints["phys_breast_l_rt"][0], 10.0, places=2)
        self.assertAlmostEqual(joints["phys_breast_l"][0], 6.8, places=1)
        self.assertAlmostEqual(joints["phys_breast_l_2"][0], 4.2, places=1)
        self.assertAlmostEqual(joints["phys_breast_l_tp"][0], 1.2, places=1)
        self.assertAlmostEqual(joints["phys_breast_l_2"][1], 10.0, places=2)
        self.assertAlmostEqual(joints["phys_breast_l_2"][2], 0.035, places=4)
        # Legacy route A chain untouched: 18 deg half-angle, 22 mm radius, 4.5 deg first joint
        self.assertAlmostEqual(joints["L_Breast01_rt"][0], 18.0, places=2)
        self.assertAlmostEqual(joints["L_Breast01"][0], 4.5, places=2)
        self.assertAlmostEqual(joints["L_Breast01"][2], 0.022, places=4)

    def test_convert_unit_to_ias_point_zeroes_all_streams_and_sections(self) -> None:
        """Multi-stream hidden point Units (e.g. Route B culling cube on stream 1) must zero
        EVERY vertex in EVERY stream and clamp section vertex/index counts to (1, 3) so IAS2
        never misclassifies a placeholder as a visible model needing a rigbin profile."""
        ver = 10800438
        # Build minimal 2-stream, 2-mesh TOC + GPU buffer
        stream0_off = 128
        stream_hdr_sz = 440
        stream1_off = stream0_off + stream_hdr_sz
        mesh_tbl_off = stream1_off + stream_hdr_sz
        mesh0_off = mesh_tbl_off + 12  # count(4) + 2*u32(8)
        sec_sz = 24
        mesh_hdr_sz = 128
        mesh1_off = mesh0_off + mesh_hdr_sz + sec_sz
        toc_len = mesh1_off + mesh_hdr_sz + 2 * sec_sz

        toc = bytearray(toc_len)
        struct.pack_into("<I", toc, 44, ver)
        struct.pack_into("<I", toc, 92, stream0_off - 12)  # stream_at
        stream_at = 128
        stream_hdr0 = stream_at + 12
        stream_hdr1 = stream_hdr0 + stream_hdr_sz
        mesh_at = stream_hdr1 + stream_hdr_sz
        mesh_0 = mesh_at + 12
        mesh_1 = mesh_0 + mesh_hdr_sz + sec_sz
        toc = bytearray(mesh_1 + mesh_hdr_sz + 2 * sec_sz)
        struct.pack_into("<I", toc, 44, ver)
        struct.pack_into("<I", toc, 92, stream_at)
        struct.pack_into("<I", toc, 100, mesh_at)

        # Stream list header: 2 streams
        struct.pack_into("<3I", toc, stream_at, 2, stream_hdr0 - stream_at, stream_hdr1 - stream_at)
        # Stream 0: 3 verts * 12B at vo=0, isz=6 at io=36
        # Stream 1: 4 verts * 12B at vo=48, isz=12 at io=96
        for sh_off, nv, vo, vs, io, isz in (
            (stream_hdr0, 3, 0, 36, 36, 6),
            (stream_hdr1, 4, 48, 48, 96, 12),
        ):
            struct.pack_into("<IIIQ", toc, sh_off + 8, 0, 2, 0, 0)  # pos vec3_float
            struct.pack_into("<Q", toc, sh_off + 328, 1)
            struct.pack_into("<II", toc, sh_off + 352, nv, 12)
            struct.pack_into("<IIII", toc, sh_off + 416, vo, vs, io, isz)

        # Mesh list header: 2 meshes (mesh0 -> stream 1 with 4 verts; mesh1 -> stream 0 with 3 verts & 2 secs)
        struct.pack_into("<3I", toc, mesh_at, 2, mesh_0 - mesh_at, mesh_1 - mesh_at)
        struct.pack_into("<7f", toc, mesh_0 + 8, -0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.9)
        struct.pack_into("<I", toc, mesh_0 + 60, 1)
        struct.pack_into("<II", toc, mesh_0 + 120, 1, mesh_hdr_sz)
        struct.pack_into("<6I", toc, mesh_0 + mesh_hdr_sz, 0, 0, 4, 0, 12, 0)

        struct.pack_into("<7f", toc, mesh_1 + 8, -1.65, -1.65, -1.65, 1.65, 1.65, 2.55, 3.4)
        struct.pack_into("<I", toc, mesh_1 + 60, 0)
        struct.pack_into("<II", toc, mesh_1 + 120, 2, mesh_hdr_sz)
        struct.pack_into("<6I", toc, mesh_1 + mesh_hdr_sz, 0, 0, 3, 0, 6, 0)
        struct.pack_into("<6I", toc, mesh_1 + mesh_hdr_sz + 24, 1, 0, 3, 0, 6, 1)

        gpu = bytearray(128)
        for vi in range(3):
            struct.pack_into("<3f", gpu, vi * 12, 0.1 * (vi + 1), 0.2, 0.3)
        for vi in range(4):
            struct.pack_into("<3f", gpu, 48 + vi * 12, -0.2 * (vi + 1), 0.15, -0.25)
        gpu[36:42] = b"\x01\x00\x02\x00\x00\x00"
        gpu[96:108] = b"\x01\x00\x02\x00\x03\x00\x00\x00\x01\x00\x02\x00"

        out_toc, out_gpu = _convert_unit_to_ias_point(bytes(toc), bytes(gpu))

        # All vertex positions across BOTH streams and all indices must be zero
        self.assertEqual(out_gpu[0:36], b"\x00" * 36)
        self.assertEqual(out_gpu[36:42], b"\x00" * 6)
        self.assertEqual(out_gpu[48:96], b"\x00" * 48)
        self.assertEqual(out_gpu[96:108], b"\x00" * 12)
        # Every mesh section 0 must report (sv_cnt=1, s_cnt=3) and section >= 1 (0, 0)
        self.assertEqual(struct.unpack_from("<6I", out_toc, mesh_0 + mesh_hdr_sz), (0, 0, 1, 0, 3, 0))
        self.assertEqual(struct.unpack_from("<6I", out_toc, mesh_1 + mesh_hdr_sz), (0, 0, 1, 0, 3, 0))
        self.assertEqual(struct.unpack_from("<6I", out_toc, mesh_1 + mesh_hdr_sz + 24), (1, 0, 0, 0, 0, 1))
        # Culling bounds tightly collapsed
        cb0 = struct.unpack_from("<7f", out_toc, mesh_0 + 8)
        self.assertLess(cb0[3] - cb0[0], 0.001)


if __name__ == "__main__":
    unittest.main()
