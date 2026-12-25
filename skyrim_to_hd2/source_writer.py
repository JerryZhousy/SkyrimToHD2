"""Pure-Python Source Engine binary compiler (.mdl v49, .vvd v4, .dx90.vtx v7, .vpk v1).

Byte-exact compatibility with HD2ModManager's HD2SourceModel readers:
- SourceModelReader.cs (MDL v49, 216-byte mstudiobone_t, STUDIO_PROC_JIGGLE = 5, 120-byte mstudiojigglebone_t)
- SourceVertexReader.cs (VVD v4, 48-byte mstudiovertex_t, no fixups required)
- SourceIndexReader.cs (VTX v7, 33-byte StripGroupHeader, automatic >60k vertex chunk splitting)
- VpkArchive.cs (VPK v1 with 18-byte entries, inline archive 0x7FFF, CRC32)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct
import zlib
import numpy as np

from .materials import CompiledMaterial
from .skeleton import RetargetedPart, SourceBoneSpec

try:
    import meshopt as _meshopt  # type: ignore
except ImportError:
    _meshopt = None

_MAX_CHUNK_VERTS = 60000


def _optimize_part_mesh_cache(part: RetargetedPart) -> RetargetedPart:
    """Reorder triangles & vertices for GPU vertex-cache / fetch locality via meshopt (no winding flip)."""
    if _meshopt is None or len(part.triangles) == 0 or len(part.vertices) == 0:
        return part
    try:
        tris_u32 = np.ascontiguousarray(part.triangles, dtype=np.uint32)
        new_tris, remap, used = _meshopt.reorder_mesh(tris_u32, triangles=True, optsize=False)
        if used <= 0 or len(new_tris) != len(part.triangles) * 3:
            return part
        used_mask = remap < used
        inv = np.empty(used, dtype=np.int64)
        inv[remap[used_mask]] = np.flatnonzero(used_mask)
        return RetargetedPart(
            name=part.name,
            material_key=part.material_key,
            vertices=part.vertices[inv],
            normals=part.normals[inv],
            uvs=part.uvs[inv],
            triangles=np.asarray(new_tris, dtype=np.int32).reshape(-1, 3),
            bone_indices=part.bone_indices[inv],
            bone_weights=part.bone_weights[inv],
            toggleable=part.toggleable,
            source_shape=part.source_shape,
        )
    except Exception:
        return part


def _split_part_chunks(part: RetargetedPart) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Ensure each Source mesh/strip-group has <= 60,000 vertices (VTX uses uint16 indices)."""
    part = _optimize_part_mesh_cache(part)
    n_v = len(part.vertices)
    if n_v <= _MAX_CHUNK_VERTS:
        return [(part.vertices, part.normals, part.uvs, part.triangles, part.bone_indices, part.bone_weights)]

    chunks = []
    # Partition triangles into batches whose unique vertex count stays <= _MAX_CHUNK_VERTS
    tris = part.triangles
    start = 0
    step = 20000
    while start < len(tris):
        end = min(len(tris), start + step)
        sub_t = tris[start:end]
        uniq, inv = np.unique(sub_t, return_inverse=True)
        while len(uniq) > _MAX_CHUNK_VERTS and (end - start) > 1000:
            end = start + (end - start) // 2
            sub_t = tris[start:end]
            uniq, inv = np.unique(sub_t, return_inverse=True)
        remapped_t = inv.reshape(-1, 3).astype(np.int32)
        chunks.append((
            part.vertices[uniq],
            part.normals[uniq],
            part.uvs[uniq],
            remapped_t,
            part.bone_indices[uniq],
            part.bone_weights[uniq],
        ))
        start = end
    return chunks


@dataclass
class _CompiledMesh:
    material_idx: int
    vertex_start_in_model: int
    vertex_count: int
    triangles: np.ndarray  # (M, 3) uint16 local to this mesh


@dataclass
class _CompiledModel:
    name: str
    vertex_offset_global: int
    vertex_count: int
    meshes: list[_CompiledMesh]


@dataclass
class _CompiledBodyPart:
    name: str
    models: list[_CompiledModel]


def _pack_jiggle_block(bone: SourceBoneSpec) -> bytes:
    """Pack 120-byte mstudiojigglebone_t (flags + 29 floats) matching SourceModel.cs."""
    # Flexible (0x01) | YawConstrained (0x04) | PitchConstrained (0x08) | AngleConstrained (0x10)
    flags = 0x01 | 0x04 | 0x08 | 0x10
    pitch_lim = math.radians(bone.jiggle_pitch_limit)
    yaw_lim = math.radians(bone.jiggle_yaw_limit)
    ang_lim = max(pitch_lim, yaw_lim)
    vals = [
        8.0,                   # 0: Length (inches)
        10.0,                  # 1: TipMass
        bone.jiggle_stiffness, # 2: YawStiffness
        bone.jiggle_damping,   # 3: YawDamping
        bone.jiggle_stiffness, # 4: PitchStiffness
        bone.jiggle_damping,   # 5: PitchDamping
        100.0,                 # 6: AlongStiffness
        10.0,                  # 7: AlongDamping
        ang_lim,               # 8: AngleLimit (radians)
        -yaw_lim,              # 9: MinYaw
        yaw_lim,               # 10: MaxYaw
        0.0,                   # 11: YawFriction
        0.0,                   # 12: YawBounce
        -pitch_lim,            # 13: MinPitch
        pitch_lim,             # 14: MaxPitch
        0.0,                   # 15: PitchFriction
        0.0,                   # 16: PitchBounce
        0.0,                   # 17: BaseMass
        0.0,                   # 18: BaseStiffness
        0.0,                   # 19: BaseDamping
        0.0,                   # 20: BaseMinLeft
        0.0,                   # 21: BaseMaxLeft
        0.0,                   # 22: BaseLeftFriction
        0.0,                   # 23: BaseMinUp
        0.0,                   # 24: BaseMaxUp
        0.0,                   # 25: BaseUpFriction
        0.0,                   # 26: BaseMinForward
        0.0,                   # 27: BaseMaxForward
        0.0,                   # 28: BaseForwardFriction
    ]
    return struct.pack("<i29f", flags, *vals)


def compile_source_model(
    model_internal_name: str,  # e.g. "survivors/survivor_namvet.mdl"
    material_folder: str,      # e.g. "models/skyrim_to_hd2_outfit"
    bones: list[SourceBoneSpec],
    parts: list[RetargetedPart],
    materials: list[CompiledMaterial],
) -> tuple[bytes, bytes, bytes]:
    """Compile bones + parts + materials into (.mdl, .vvd, .dx90.vtx) bytes."""
    mat_idx_by_name = {m.name: i for i, m in enumerate(materials)}

    # Gather all VVD vertex arrays and build BodyPart -> Model -> Mesh hierarchy
    vvd_pos: list[np.ndarray] = []
    vvd_nrm: list[np.ndarray] = []
    vvd_uv: list[np.ndarray] = []
    vvd_bi: list[np.ndarray] = []
    vvd_bw: list[np.ndarray] = []

    compiled_bodyparts: list[_CompiledBodyPart] = []
    global_vert_cursor = 0

    for part in parts:
        mat_idx = mat_idx_by_name[part.material_key]
        chunks = _split_part_chunks(part)

        model_start_global = global_vert_cursor
        model_meshes: list[_CompiledMesh] = []
        model_vert_cursor = 0

        for v, n, uv, t, bi, bw in chunks:
            nv = len(v)
            vvd_pos.append(v.astype(np.float32))
            vvd_nrm.append(n.astype(np.float32))
            vvd_uv.append(uv.astype(np.float32))
            vvd_bi.append(bi.astype(np.uint8))
            vvd_bw.append(bw.astype(np.float32))

            model_meshes.append(_CompiledMesh(
                material_idx=mat_idx,
                vertex_start_in_model=model_vert_cursor,
                vertex_count=nv,
                triangles=t.astype(np.uint16),
            ))
            model_vert_cursor += nv
            global_vert_cursor += nv

        main_model = _CompiledModel(
            name=part.name[:60],
            vertex_offset_global=model_start_global,
            vertex_count=model_vert_cursor,
            meshes=model_meshes,
        )
        models = [main_model]
        if part.toggleable:
            # Blank 0-vertex variant signals HD2ModManager's SourceSegmentation that this part is toggleable!
            models.append(_CompiledModel(
                name="blank",
                vertex_offset_global=0,
                vertex_count=0,
                meshes=[],
            ))
        compiled_bodyparts.append(_CompiledBodyPart(name=part.name[:60], models=models))

    total_verts = global_vert_cursor
    if total_verts == 0:
        raise ValueError("Cannot compile Source model with 0 vertices.")

    # Compute deterministic checksum
    checksum = zlib.crc32(f"{model_internal_name}|{total_verts}|{len(bones)}|{len(materials)}".encode("utf-8")) & 0x7FFFFFFF

    # ── 1. Build VVD (v4, 64-byte header + N * 48-byte vertices) ──────────
    all_pos = np.vstack(vvd_pos)
    all_nrm = np.vstack(vvd_nrm)
    all_uv = np.vstack(vvd_uv)
    all_bi = np.vstack(vvd_bi)
    all_bw = np.vstack(vvd_bw)

    vvd_dtype = np.dtype([
        ("w", "<3f4"),
        ("b", "3u1"),
        ("nb", "u1"),
        ("pos", "<3f4"),
        ("nrm", "<3f4"),
        ("uv", "<2f4"),
    ])
    assert vvd_dtype.itemsize == 48
    vvd_arr = np.empty(total_verts, dtype=vvd_dtype)
    vvd_arr["w"] = all_bw
    vvd_arr["b"] = all_bi
    vvd_arr["nb"] = np.clip((all_bw > 1e-6).sum(axis=1), 1, 3).astype(np.uint8)
    vvd_arr["pos"] = all_pos
    vvd_arr["nrm"] = all_nrm
    vvd_arr["uv"] = all_uv

    vvd_hdr = bytearray(64)
    vvd_hdr[0:4] = b"IDSV"
    struct.pack_into("<iii", vvd_hdr, 4, 4, checksum, 1)  # version=4, checksum, numLODs=1
    struct.pack_into("<i", vvd_hdr, 16, total_verts)       # numLODVertexes[0]
    struct.pack_into("<iiii", vvd_hdr, 48, 0, 64, 64, 64 + total_verts * 48)
    vvd_bytes = bytes(vvd_hdr) + vvd_arr.tobytes()

    # ── 2. Build MDL (v49) ────────────────────────────────────────────────
    mdl = bytearray(408)
    str_pool = bytearray()
    str_cache: dict[str, int] = {}

    def alloc_str(s: str) -> int:
        if s in str_cache:
            return str_cache[s]
        off = len(str_pool)
        str_pool.extend(s.encode("utf-8") + b"\x00")
        str_cache[s] = off
        return off

    def pad4(buf: bytearray) -> None:
        rem = len(buf) & 3
        if rem:
            buf.extend(b"\x00" * (4 - rem))

    # Bones (216 bytes each)
    bone_offset = len(mdl)
    bone_entries_pos = [bone_offset + i * 216 for i in range(len(bones))]
    mdl.extend(b"\x00" * (len(bones) * 216))

    # Jigglebone parameter blocks right after bones
    jiggle_offsets: dict[int, int] = {}
    for i, b in enumerate(bones):
        if b.is_jiggle:
            pad4(mdl)
            jiggle_offsets[i] = len(mdl)
            mdl.extend(_pack_jiggle_block(b))

    # Textures (64 bytes each)
    pad4(mdl)
    tex_offset = len(mdl)
    tex_entries_pos = [tex_offset + i * 64 for i in range(len(materials))]
    mdl.extend(b"\x00" * (len(materials) * 64))

    # CdTextures (1 folder entry -> 4-byte absolute offset to string)
    pad4(mdl)
    cdtex_offset = len(mdl)
    cdtex_folder = material_folder.strip("/").replace("/", "\\") + "\\"
    mdl.extend(b"\x00" * 4)

    # BodyParts (16 bytes each) + Models (148 bytes each) + Meshes (116 bytes each)
    pad4(mdl)
    bp_offset = len(mdl)
    bp_entries_pos = [bp_offset + i * 16 for i in range(len(compiled_bodyparts))]
    mdl.extend(b"\x00" * (len(compiled_bodyparts) * 16))

    bp_name_str_offs: list[int] = []
    for bp_i, bp in enumerate(compiled_bodyparts):
        bp_pos = bp_entries_pos[bp_i]
        bp_name_str_offs.append(alloc_str(bp.name))
        pad4(mdl)
        models_pos = len(mdl)
        mdl.extend(b"\x00" * (len(bp.models) * 148))
        # Write bodypart header (sznameindex patched after string pool placed)
        struct.pack_into("<iii", mdl, bp_pos + 4, len(bp.models), 1, models_pos - bp_pos)

        for m_i, mod in enumerate(bp.models):
            m_pos = models_pos + m_i * 148
            m_name_b = mod.name.encode("utf-8")[:63]
            mdl[m_pos : m_pos + len(m_name_b)] = m_name_b
            meshes_pos = 0
            if mod.meshes:
                pad4(mdl)
                meshes_pos = len(mdl)
                mdl.extend(b"\x00" * (len(mod.meshes) * 116))
                for ms_i, ms in enumerate(mod.meshes):
                    ms_pos = meshes_pos + ms_i * 116
                    struct.pack_into(
                        "<iiii",
                        mdl,
                        ms_pos,
                        ms.material_idx,
                        m_pos - ms_pos,
                        ms.vertex_count,
                        ms.vertex_start_in_model,
                    )
            struct.pack_into(
                "<iiii",
                mdl,
                m_pos + 72,
                len(mod.meshes),
                (meshes_pos - m_pos) if mod.meshes else 0,
                mod.vertex_count,
                mod.vertex_offset_global * 48,
            )

    # Allocate strings for bones, textures, cdtextures
    bone_name_str_offs = [alloc_str(b.name) for b in bones]
    tex_name_str_offs = [alloc_str(m.name) for m in materials]
    cdtex_str_off = alloc_str(cdtex_folder)

    # Append string pool
    pad4(mdl)
    str_pool_base = len(mdl)
    mdl.extend(str_pool)
    pad4(mdl)

    # Patch bone entries
    for i, b in enumerate(bones):
        ep = bone_entries_pos[i]
        struct.pack_into("<ii", mdl, ep, (str_pool_base + bone_name_str_offs[i]) - ep, b.parent_idx)
        # poseToBone = inv(world_bind), stored as 3x4 row-major (12 floats at +96)
        p2b = np.linalg.inv(b.world_bind)
        flat12 = [
            float(p2b[0, 0]), float(p2b[0, 1]), float(p2b[0, 2]), float(p2b[0, 3]),
            float(p2b[1, 0]), float(p2b[1, 1]), float(p2b[1, 2]), float(p2b[1, 3]),
            float(p2b[2, 0]), float(p2b[2, 1]), float(p2b[2, 2]), float(p2b[2, 3]),
        ]
        struct.pack_into("<12f", mdl, ep + 96, *flat12)
        if i in jiggle_offsets:
            struct.pack_into("<ii", mdl, ep + 164, 5, jiggle_offsets[i] - ep)

    # Patch texture entries
    for i in range(len(materials)):
        ep = tex_entries_pos[i]
        struct.pack_into("<i", mdl, ep, (str_pool_base + tex_name_str_offs[i]) - ep)

    # Patch cdtexture (ABSOLUTE offset from file start per SourceModelReader.cs:148!)
    struct.pack_into("<i", mdl, cdtex_offset, str_pool_base + cdtex_str_off)

    # Patch bodypart name offsets
    for i in range(len(compiled_bodyparts)):
        ep = bp_entries_pos[i]
        struct.pack_into("<i", mdl, ep, (str_pool_base + bp_name_str_offs[i]) - ep)

    # Patch MDL header
    mdl[0:4] = b"IDST"
    struct.pack_into("<ii", mdl, 4, 49, checksum)
    name_b = model_internal_name.encode("utf-8")[:63]
    mdl[12 : 12 + len(name_b)] = name_b
    struct.pack_into("<i", mdl, 76, len(mdl))
    struct.pack_into("<ii", mdl, 156, len(bones), bone_offset)
    struct.pack_into("<ii", mdl, 204, len(materials), tex_offset)
    struct.pack_into("<ii", mdl, 212, 1, cdtex_offset)
    struct.pack_into("<ii", mdl, 232, len(compiled_bodyparts), bp_offset)
    mdl_bytes = bytes(mdl)

    # ── 3. Build DX90.VTX (v7, 33-byte StripGroupHeader) ──────────────────
    vtx = bytearray(36)
    bp_vtx_off = len(vtx)
    bp_vtx_pos = [bp_vtx_off + i * 8 for i in range(len(compiled_bodyparts))]
    vtx.extend(b"\x00" * (len(compiled_bodyparts) * 8))

    for bp_i, bp in enumerate(compiled_bodyparts):
        bpp = bp_vtx_pos[bp_i]
        mods_pos = len(vtx)
        vtx.extend(b"\x00" * (len(bp.models) * 8))
        struct.pack_into("<ii", vtx, bpp, len(bp.models), mods_pos - bpp)

        for m_i, mod in enumerate(bp.models):
            mp = mods_pos + m_i * 8
            # 1 LOD per model (even empty models get 1 empty LOD so VTX stays consistent)
            lod_pos = len(vtx)
            vtx.extend(b"\x00" * 12)  # ModelLODHeader = 12 bytes
            struct.pack_into("<ii", vtx, mp, 1, lod_pos - mp)

            if not mod.meshes:
                struct.pack_into("<iif", vtx, lod_pos, 0, 0, 0.0)
                continue

            meshes_pos = len(vtx)
            vtx.extend(b"\x00" * (len(mod.meshes) * 9))  # MeshHeader = 9 bytes
            struct.pack_into("<iif", vtx, lod_pos, len(mod.meshes), meshes_pos - lod_pos, 0.0)

            for ms_i, ms in enumerate(mod.meshes):
                msp = meshes_pos + ms_i * 9
                # 1 StripGroup (v7 = 33 bytes)
                sg_pos = len(vtx)
                vtx.extend(b"\x00" * 33)
                struct.pack_into("<iiB", vtx, msp, 1, sg_pos - msp, 0)

                nv = ms.vertex_count
                # Source Engine (.dx90.vtx) stores clockwise (inward-wound) triangles;
                # HD2ModManager's RetargetedMeshBuilder flips (a, b, c) -> (a, c, b) for Stingray CCW front faces!
                tris_cw = ms.triangles[:, [0, 2, 1]].astype(np.uint16)
                idx_flat = tris_cw.reshape(-1)
                ni = len(idx_flat)

                # VTX vertices: 9 bytes each, OriginalVertex uint16 at +4
                verts_pos = len(vtx)
                vtx_v_dtype = np.dtype([("pad0", "4u1"), ("orig", "<u2"), ("pad1", "3u1")])
                assert vtx_v_dtype.itemsize == 9
                v_arr = np.zeros(nv, dtype=vtx_v_dtype)
                v_arr["orig"] = np.arange(nv, dtype=np.uint16)
                vtx.extend(v_arr.tobytes())

                # VTX indices: uint16[ni]
                idxs_pos = len(vtx)
                vtx.extend(idx_flat.tobytes())

                # StripGroupHeader (33 bytes): numVerts, vertOffset, numIndices, indexOffset, numStrips, stripOffset, flags, numTopo, topoOffset
                struct.pack_into(
                    "<iiiiiiBii",
                    vtx,
                    sg_pos,
                    nv,
                    verts_pos - sg_pos,
                    ni,
                    idxs_pos - sg_pos,
                    0,
                    0,
                    0,
                    0,
                    0,
                )

    # Patch VTX header (36 bytes)
    struct.pack_into("<iiiiiiiii", vtx, 0, 7, 0, 0, 0, checksum, 1, 0, len(compiled_bodyparts), bp_vtx_off)
    vtx_bytes = bytes(vtx)

    return mdl_bytes, vvd_bytes, vtx_bytes


def write_vpk(output_path: str | Path, files: dict[str, bytes]) -> Path:
    """Write a Source VPK v1 archive with 18-byte inline directory entries (0x7FFF).

    Verified against HD2ModManager's VpkArchive.cs (EntrySizeV2 = 18 bytes, version = 1).
    """
    # Group by (ext -> dir -> [(stem, data)])
    tree_map: dict[str, dict[str, list[tuple[str, bytes]]]] = {}
    for raw_path, payload in sorted(files.items()):
        norm = raw_path.replace("\\", "/").lstrip("/")
        if "/" in norm:
            dir_part, fname = norm.rsplit("/", 1)
        else:
            dir_part, fname = " ", norm
        if "." in fname:
            stem, ext = fname.rsplit(".", 1)
        else:
            stem, ext = fname, " "
        tree_map.setdefault(ext.lower(), {}).setdefault(dir_part.lower(), []).append((stem.lower(), payload))

    # Build directory tree & data blob simultaneously
    tree = bytearray()
    data_blob = bytearray()
    for ext, dirs in sorted(tree_map.items()):
        tree.extend(ext.encode("utf-8") + b"\x00")
        for dir_part, entries in sorted(dirs.items()):
            tree.extend(dir_part.encode("utf-8") + b"\x00")
            for stem, payload in sorted(entries, key=lambda x: x[0]):
                tree.extend(stem.encode("utf-8") + b"\x00")
                crc = zlib.crc32(payload) & 0xFFFFFFFF
                entry_offset = len(data_blob)
                entry_len = len(payload)
                data_blob.extend(payload)
                # 18-byte VPK entry: crc(u32), preload(u16=0), archiveIndex(u16=0x7FFF), offset(u32), length(u32), terminator(u16=0xFFFF)
                tree.extend(struct.pack("<IHHIIH", crc, 0, 0x7FFF, entry_offset, entry_len, 0xFFFF))
            tree.append(0)  # end of files in dir
        tree.append(0)      # end of dirs for ext
    tree.append(0)          # end of extensions

    header = struct.pack("<III", 0x55AA1234, 1, len(tree))
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(header + bytes(tree) + bytes(data_blob))
    return out
