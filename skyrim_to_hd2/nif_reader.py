"""Pure-Python Skyrim SE/LE NIF reader.

Supports:
- NiNode / BSFadeNode hierarchy & world bind transforms
- BSTriShape / BSDynamicTriShape (SSE stream=100)
- NiTriShape + NiTriShapeData (LE stream=83 fallback)
- NiSkinInstance / BSDismemberSkinInstance + NiSkinData + NiSkinPartition
- BSLightingShaderProperty / BSEffectShaderProperty + BSShaderTextureSet
- NiAlphaProperty
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import struct
from typing import Any
import numpy as np


# BSVertexDesc flags (bits 44..55 -> shifted >> 44)
VF_VERTEX = 0x001
VF_UV = 0x002
VF_UV_2 = 0x004
VF_NORMAL = 0x008
VF_TANGENT = 0x010
VF_COLORS = 0x020
VF_SKINNED = 0x040
VF_LANDDATA = 0x080
VF_EYEDATA = 0x100
VF_INSTANCE = 0x200
VF_FULLPREC = 0x400

# BSLightingShaderProperty ShaderFlags1
SLSF1_SPECULAR = 1 << 0
SLSF1_SKINNED = 1 << 1
SLSF1_ENVIRONMENT_MAPPING = 1 << 7
SLSF1_MODEL_SPACE_NORMALS = 1 << 12
SLSF1_HAIR_SOFT_LIGHTING = 1 << 24
SLSF1_FACEGEN_RGB_TINT = 1 << 18

# BSLightingShaderProperty ShaderFlags2
SLSF2_DOUBLE_SIDED = 1 << 4
SLSF2_VERTEX_COLORS = 1 << 5
SLSF2_GLOW_MAP = 1 << 6
SLSF2_SOFT_LIGHTING = 1 << 19
SLSF2_RIM_LIGHTING = 1 << 20
SLSF2_BACK_LIGHTING = 1 << 21


@dataclass
class NifNode:
    block_idx: int
    name: str
    translation: np.ndarray  # (3,) float64
    rotation: np.ndarray  # (3, 3) float64
    scale: float
    children: list[int] = field(default_factory=list)
    parent: int = -1
    world_matrix: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))


@dataclass
class NifShader:
    block_type: str = "BSLightingShaderProperty"
    shader_type: int = 0  # 0=default, 1=envmap, 2=glow, 5=skin, 6=hair, 16=eye
    flags1: int = 0
    flags2: int = 0
    textures: list[str] = field(default_factory=list)  # slots 0..8
    emissive_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    emissive_mult: float = 0.0
    alpha: float = 1.0
    glossiness: float = 30.0
    specular_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    specular_strength: float = 1.0
    skin_tint: tuple[float, float, float] | None = None
    hair_tint: tuple[float, float, float] | None = None
    alpha_flags: int | None = None  # NiAlphaProperty flags
    alpha_threshold: int = 128
    emissive_overlays: list[dict[str, Any]] = field(default_factory=list)

    @property
    def is_model_space_normal(self) -> bool:
        return bool(self.flags1 & SLSF1_MODEL_SPACE_NORMALS)

    @property
    def is_double_sided(self) -> bool:
        return bool(self.flags2 & SLSF2_DOUBLE_SIDED)

    @property
    def has_vertex_colors(self) -> bool:
        return bool(self.flags2 & SLSF2_VERTEX_COLORS)

    @property
    def has_alpha_blend(self) -> bool:
        return self.alpha_flags is not None and bool(self.alpha_flags & 0x0001)

    @property
    def has_alpha_test(self) -> bool:
        return self.alpha_flags is not None and bool(self.alpha_flags & 0x0200)

    @property
    def diffuse_path(self) -> str:
        return self.textures[0] if len(self.textures) > 0 else ""

    @property
    def normal_path(self) -> str:
        return self.textures[1] if len(self.textures) > 1 else ""

    @property
    def glow_or_sk_path(self) -> str:
        return self.textures[2] if len(self.textures) > 2 else ""

    @property
    def env_mask_or_specular_path(self) -> str:
        # Slot 5 = env mask (_m), Slot 7 = specular (_s)
        if len(self.textures) > 7 and self.textures[7]:
            return self.textures[7]
        if len(self.textures) > 5 and self.textures[5]:
            return self.textures[5]
        return ""


@dataclass
class NifShape:
    name: str
    source_nif: str
    vertices: np.ndarray  # (N, 3) float64 in NIF vertex/bind space
    normals: np.ndarray  # (N, 3) float64
    uvs: np.ndarray  # (N, 2) float64
    triangles: np.ndarray  # (M, 3) int32
    colors: np.ndarray | None  # (N, 4) float32 0..1 or None
    bone_names: list[str]  # local bone palette
    bone_indices: np.ndarray  # (N, 4) int32 indices into bone_names (-1 unused)
    bone_weights: np.ndarray  # (N, 4) float32
    shader: NifShader
    bone_inv_binds: list[np.ndarray] = field(default_factory=list)  # NiSkinData bone_mats (mesh -> bone local)
    skin_overall_mat: np.ndarray | None = None
    body_partitions: list[int] = field(default_factory=list)  # BSDismember body part IDs
    is_dynamic_head: bool = False


@dataclass
class NifFile:
    path: str
    user_ver: int
    stream_ver: int
    nodes: dict[int, NifNode]
    nodes_by_name: dict[str, NifNode]
    shapes: list[NifShape]


class _Reader:
    __slots__ = ("data", "pos", "end")

    def __init__(self, data: bytes, start: int, size: int) -> None:
        self.data = data
        self.pos = start
        self.end = start + size

    def skip(self, n: int) -> None:
        self.pos += n

    def read(self, fmt: str) -> tuple[Any, ...]:
        s = struct.calcsize(fmt)
        out = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += s
        return out

    def u8(self) -> int:
        v = self.data[self.pos]
        self.pos += 1
        return v

    def u16(self) -> int:
        v = struct.unpack_from("<H", self.data, self.pos)[0]
        self.pos += 2
        return v

    def i32(self) -> int:
        v = struct.unpack_from("<i", self.data, self.pos)[0]
        self.pos += 4
        return v

    def u32(self) -> int:
        v = struct.unpack_from("<I", self.data, self.pos)[0]
        self.pos += 4
        return v

    def u64(self) -> int:
        v = struct.unpack_from("<Q", self.data, self.pos)[0]
        self.pos += 8
        return v

    def f32(self) -> float:
        v = struct.unpack_from("<f", self.data, self.pos)[0]
        self.pos += 4
        return v

    def sized_str(self) -> str:
        n = self.u32()
        raw = self.data[self.pos : self.pos + n]
        self.pos += n
        return raw.decode("utf-8", errors="replace").rstrip("\x00")


def _transform_to_mat4(t: np.ndarray, r: np.ndarray, s: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = r * float(s)
    m[:3, 3] = t
    return m


def _decode_vertex_buffer(
    buf: memoryview,
    num_verts: int,
    vertex_desc: int,
    stream_ver: int = 100,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Decode Skyrim SE BSTriShape/NiSkinPartition packed vertex buffer."""
    stride = (vertex_desc & 0xF) * 4
    vflags = (vertex_desc >> 44) & 0xFFFF
    has_vert = bool(vflags & VF_VERTEX)
    has_uv = bool(vflags & VF_UV)
    has_norm = bool(vflags & VF_NORMAL)
    has_tang = bool(vflags & VF_TANGENT)
    has_col = bool(vflags & VF_COLORS)
    has_skin = bool(vflags & VF_SKINNED)
    # In Skyrim SE (stream == 100), VF_VERTEX is always float32[4] (16 bytes).
    # Only FO4 (stream >= 130) uses float16[4] unless VF_FULLPREC is set.
    full_prec = (stream_ver < 130) or bool(vflags & VF_FULLPREC)

    if stride <= 0 or len(buf) < num_verts * stride:
        raise ValueError(f"Invalid BSTriShape vertex buffer: stride={stride}, verts={num_verts}, bytes={len(buf)}")

    raw = np.frombuffer(buf[: num_verts * stride], dtype=np.uint8).reshape(num_verts, stride)
    off = 0

    verts: np.ndarray | None = None
    if has_vert:
        if full_prec:
            f = raw[:, off : off + 16].copy().view(np.float32).reshape(num_verts, 4)
            verts = f[:, :3].astype(np.float64)
            off += 16
        else:
            h = raw[:, off : off + 8].copy().view(np.float16).reshape(num_verts, 4)
            verts = h[:, :3].astype(np.float64)
            off += 8

    uvs = np.zeros((num_verts, 2), dtype=np.float64)
    if has_uv:
        uv_h = raw[:, off : off + 4].copy().view(np.float16).reshape(num_verts, 2)
        uvs = uv_h.astype(np.float64)
        off += 4

    normals: np.ndarray | None = None
    if has_norm:
        nb = raw[:, off : off + 4].astype(np.float64)
        normals = (nb[:, :3] / 255.0) * 2.0 - 1.0
        nlen = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.where(nlen > 1e-6, normals / np.maximum(nlen, 1e-6), np.array([0.0, 0.0, 1.0]))
        off += 4
        if has_tang:
            off += 4

    colors: np.ndarray | None = None
    if has_col:
        colors = raw[:, off : off + 4].astype(np.float32) / 255.0
        off += 4

    bone_weights: np.ndarray | None = None
    bone_indices: np.ndarray | None = None
    if has_skin:
        bw = raw[:, off : off + 8].copy().view(np.float16).reshape(num_verts, 4).astype(np.float32)
        bi = raw[:, off + 8 : off + 12].astype(np.int32)
        bone_weights = bw
        bone_indices = bi
        off += 12

    if vflags & VF_EYEDATA:
        off += 4

    return verts, normals, uvs, colors, bone_indices, bone_weights


def _compute_vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(verts, dtype=np.float64)
    if len(tris) == 0:
        normals[:, 2] = 1.0
        return normals
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, tris[:, 0], fn)
    np.add.at(normals, tris[:, 1], fn)
    np.add.at(normals, tris[:, 2], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.where(lens > 1e-9, normals / np.maximum(lens, 1e-9), np.array([0.0, 0.0, 1.0]))


_SKIN_VW_DTYPE = np.dtype([("vi", "<u2"), ("w", "<f4")])


def _strips_to_triangles(strips: list[np.ndarray]) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for strip in strips:
        if len(strip) < 3:
            continue
        s = np.asarray(strip, dtype=np.int32)
        a = s[:-2]
        b = s[1:-1]
        c = s[2:]
        valid = (a != b) & (b != c) & (a != c)
        if not np.any(valid):
            continue
        idx = np.flatnonzero(valid)
        odd = (idx & 1) != 0
        va = a[idx]
        vb = np.where(odd, c[idx], b[idx])
        vc = np.where(odd, b[idx], c[idx])
        chunks.append(np.stack([va, vb, vc], axis=1))
    if not chunks:
        return np.zeros((0, 3), dtype=np.int32)
    return np.vstack(chunks).astype(np.int32, copy=False)


@dataclass
class _NifHeader:
    user_ver: int
    stream_ver: int
    strings: list[str]
    block_offsets: list[tuple[str, int, int]]


@dataclass
class _ParsedNifBlocks:
    nodes: dict[int, NifNode]
    tex_sets: dict[int, list[str]]
    shaders: dict[int, dict[str, Any]]
    alphas: dict[int, tuple[int, int]]
    skin_instances: dict[int, dict[str, Any]]
    skin_data_map: dict[int, dict[str, Any]]
    skin_parts_map: dict[int, dict[str, Any]]
    raw_shapes: list[tuple[int, str, dict[str, Any]]]
    ni_trishape_data: dict[int, dict[str, Any]]


def _parse_nif_header(data: bytes, path: Path) -> _NifHeader:
    nl = data.index(b"\n")
    pos = nl + 1
    ver, _endian, user_ver, num_blocks, stream_ver = struct.unpack_from("<IBIII", data, pos)
    pos += 17
    if ver != 0x14020007:
        raise ValueError(f"Unsupported NIF version 0x{ver:08X} in {path} (expected Skyrim 20.2.0.7)")

    # 3 short export info strings (1-byte length prefix)
    for _ in range(3):
        pos += 1 + data[pos]

    num_types = struct.unpack_from("<H", data, pos)[0]
    pos += 2
    block_types: list[str] = []
    for _ in range(num_types):
        ln = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        block_types.append(data[pos : pos + ln].decode("ascii", errors="replace"))
        pos += ln

    type_indices = struct.unpack_from(f"<{num_blocks}H", data, pos)
    pos += 2 * num_blocks
    block_sizes = struct.unpack_from(f"<{num_blocks}I", data, pos)
    pos += 4 * num_blocks

    num_strings, _max_str = struct.unpack_from("<II", data, pos)
    pos += 8
    strings: list[str] = []
    for _ in range(num_strings):
        ln = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        strings.append(data[pos : pos + ln].decode("utf-8", errors="replace"))
        pos += ln

    num_groups = struct.unpack_from("<I", data, pos)[0]
    pos += 4 + 4 * num_groups

    block_offsets: list[tuple[str, int, int]] = []
    for bi in range(num_blocks):
        bt = block_types[type_indices[bi]]
        sz = block_sizes[bi]
        block_offsets.append((bt, pos, sz))
        pos += sz

    return _NifHeader(
        user_ver=user_ver,
        stream_ver=stream_ver,
        strings=strings,
        block_offsets=block_offsets,
    )


def _read_ni_av_object(
    r: _Reader,
    strings: list[str],
    stream_ver: int,
) -> tuple[str, np.ndarray, np.ndarray, float]:
    name_idx = r.i32()
    name = strings[name_idx] if 0 <= name_idx < len(strings) else ""
    n_extra = r.u32()
    r.skip(4 * n_extra)
    r.skip(4)  # controller
    if stream_ver >= 26:
        r.u32()  # LE (sv=83) has u16 flags + u16 unk = 4 bytes; SSE (sv=100) has u32 flags
    else:
        r.u16()
    tx, ty, tz = r.read("<3f")
    rot = np.array(r.read("<9f"), dtype=np.float64).reshape(3, 3)
    scale = r.f32()
    if stream_ver < 83:
        n_props = r.u32()
        r.skip(4 * n_props)
    r.skip(4)  # collision
    return name, np.array([tx, ty, tz], dtype=np.float64), rot, scale


def _parse_bs_lighting_shader_block(r: _Reader) -> dict[str, Any]:
    shader_type = r.u32()
    r.i32()  # name
    n_extra = r.u32()
    r.skip(4 * n_extra)
    r.skip(4)  # controller
    flags1 = r.u32()
    flags2 = r.u32()
    r.skip(8)  # uv offset
    r.skip(8)  # uv scale
    tex_set_ref = r.i32()
    em_r, em_g, em_b = r.read("<3f")
    em_mult = r.f32()
    r.u32()  # tex clamp mode
    alpha_val = r.f32()
    r.f32()  # refraction strength
    gloss = r.f32()
    sp_r, sp_g, sp_b = r.read("<3f")
    sp_str = r.f32()
    r.f32()  # lighting effect 1
    r.f32()  # lighting effect 2
    skin_tint = None
    hair_tint = None
    # Shader-type specific trailing fields
    if shader_type == 1:  # EnvMap
        if r.pos + 4 <= r.end:
            r.f32()
    elif shader_type == 5:  # Skin tint
        if r.pos + 12 <= r.end:
            skin_tint = r.read("<3f")
    elif shader_type == 6:  # Hair tint
        if r.pos + 12 <= r.end:
            hair_tint = r.read("<3f")
    return {
        "block_type": "BSLightingShaderProperty",
        "shader_type": shader_type,
        "flags1": flags1,
        "flags2": flags2,
        "tex_set_ref": tex_set_ref,
        "emissive_color": (em_r, em_g, em_b),
        "emissive_mult": em_mult,
        "alpha": alpha_val,
        "glossiness": gloss,
        "specular_color": (sp_r, sp_g, sp_b),
        "specular_strength": sp_str,
        "skin_tint": skin_tint,
        "hair_tint": hair_tint,
    }


def _parse_bs_effect_shader_block(r: _Reader) -> dict[str, Any]:
    r.i32()  # name
    n_extra = r.u32()
    r.skip(4 * n_extra)
    r.skip(4)  # controller
    flags1 = r.u32()
    flags2 = r.u32()
    r.skip(16)  # uv offset + scale
    src_tex = r.sized_str()
    r.u8()  # tex clamp
    r.u8()  # lighting influence
    r.u8()  # env map min lod
    r.u8()  # unknown byte
    r.skip(16)  # falloff start/stop angle/opacity
    em_r, em_g, em_b, em_a = r.read("<4f")
    em_mult = r.f32()
    return {
        "block_type": "BSEffectShaderProperty",
        "shader_type": 99,
        "flags1": flags1,
        "flags2": flags2,
        "tex_set_ref": -1,
        "inline_textures": [src_tex],
        "emissive_color": (em_r, em_g, em_b),
        "emissive_mult": em_mult,
        "alpha": em_a,
        "glossiness": 30.0,
        "specular_color": (1.0, 1.0, 1.0),
        "specular_strength": 0.0,
        "skin_tint": None,
        "hair_tint": None,
    }


def _parse_skin_data_block(data: bytes, r: _Reader) -> dict[str, Any]:
    rot = np.array(r.read("<9f"), dtype=np.float64).reshape(3, 3)
    trans = np.array(r.read("<3f"), dtype=np.float64)
    scale = r.f32()
    skin_mat = _transform_to_mat4(trans, rot, scale)
    n_bones = r.u32()
    has_vw = r.u8()
    bone_mats: list[np.ndarray] = []
    bone_vweights: list[np.ndarray] = []
    empty_vw = np.empty(0, dtype=_SKIN_VW_DTYPE)
    for _ in range(n_bones):
        brot = np.array(r.read("<9f"), dtype=np.float64).reshape(3, 3)
        btrans = np.array(r.read("<3f"), dtype=np.float64)
        bscale = r.f32()
        bone_mats.append(_transform_to_mat4(btrans, brot, bscale))
        r.skip(16)  # bounding sphere
        n_vw = r.u16()
        if has_vw and n_vw > 0:
            vw_arr = np.frombuffer(data, dtype=_SKIN_VW_DTYPE, count=n_vw, offset=r.pos).copy()
            r.skip(n_vw * _SKIN_VW_DTYPE.itemsize)
            bone_vweights.append(vw_arr)
        else:
            bone_vweights.append(empty_vw)
    return {
        "skin_mat": skin_mat,
        "bone_mats": bone_mats,
        "bone_vweights": bone_vweights,
        "has_vw": bool(has_vw),
    }


def _parse_skin_partition_block(data: bytes, r: _Reader, stream_ver: int) -> dict[str, Any]:
    n_parts = r.u32()
    sse_verts = sse_norms = sse_uvs = sse_cols = sse_bi = sse_bw = None
    if stream_ver >= 100:
        data_size = r.u32()
        vert_size = r.u32()
        vdesc = r.u64()
        if data_size > 0 and vert_size > 0:
            n_verts = data_size // vert_size
            buf = memoryview(data)[r.pos : r.pos + data_size]
            sse_verts, sse_norms, sse_uvs, sse_cols, sse_bi, sse_bw = _decode_vertex_buffer(
                buf, n_verts, vdesc, stream_ver=stream_ver
            )
            r.skip(data_size)

    partitions: list[dict[str, Any]] = []
    for _ in range(n_parts):
        p_nverts = r.u16()
        p_ntris = r.u16()
        p_nbones = r.u16()
        p_nstrips = r.u16()
        p_nwpv = r.u16()
        p_bones = list(r.read(f"<{p_nbones}H")) if p_nbones else []
        has_vmap = r.u8()
        vmap = np.array(r.read(f"<{p_nverts}H"), dtype=np.int32) if has_vmap else None
        has_vw = r.u8()
        vw = None
        if has_vw:
            vw = np.frombuffer(data, dtype=np.float32, count=p_nverts * p_nwpv, offset=r.pos).reshape(p_nverts, p_nwpv).copy()
            r.skip(p_nverts * p_nwpv * 4)
        strip_lens = list(r.read(f"<{p_nstrips}H")) if p_nstrips else []
        has_faces = r.u8()
        tris_local: np.ndarray | None = None
        if has_faces:
            if p_nstrips > 0:
                strips: list[np.ndarray] = []
                for sl in strip_lens:
                    arr = np.frombuffer(data, dtype=np.uint16, count=sl, offset=r.pos).astype(np.int32)
                    r.skip(sl * 2)
                    strips.append(arr)
                tris_local = _strips_to_triangles(strips)
            elif p_ntris > 0:
                tris_local = np.frombuffer(data, dtype=np.uint16, count=p_ntris * 3, offset=r.pos).reshape(p_ntris, 3).astype(np.int32)
                r.skip(p_ntris * 6)
        has_bi = r.u8()
        bi_local = None
        if has_bi:
            bi_local = np.frombuffer(data, dtype=np.uint8, count=p_nverts * p_nwpv, offset=r.pos).reshape(p_nverts, p_nwpv).astype(np.int32)
            r.skip(p_nverts * p_nwpv)
        true_tris = None
        if stream_ver >= 100 and r.pos + 10 <= r.end:
            _unk_s = r.u16()
            _p_vdesc = r.u64()
            if p_nstrips == 0 and p_ntris > 0 and r.pos + p_ntris * 6 <= r.end:
                true_tris = np.frombuffer(data, dtype=np.uint16, count=p_ntris * 3, offset=r.pos).reshape(p_ntris, 3).astype(np.int32)
                r.skip(p_ntris * 6)
            elif p_nstrips > 0:
                tstrips = []
                for sl in strip_lens:
                    arr = np.frombuffer(data, dtype=np.uint16, count=sl, offset=r.pos).astype(np.int32)
                    r.skip(sl * 2)
                    tstrips.append(arr)
                true_tris = _strips_to_triangles(tstrips)
        partitions.append({
            "bones": p_bones,
            "vmap": vmap,
            "vw": vw,
            "bi": bi_local,
            "tris_local": tris_local,
            "true_tris": true_tris,
        })
    return {
        "sse_verts": sse_verts,
        "sse_norms": sse_norms,
        "sse_uvs": sse_uvs,
        "sse_cols": sse_cols,
        "sse_bi": sse_bi,
        "sse_bw": sse_bw,
        "partitions": partitions,
    }


def _parse_bs_trishape_block(
    data: bytes,
    r: _Reader,
    bt: str,
    strings: list[str],
    stream_ver: int,
) -> dict[str, Any]:
    name, t, rot, sc = _read_ni_av_object(r, strings, stream_ver)
    r.skip(16)  # bounding sphere
    skin_ref = r.i32()
    shader_ref = r.i32()
    alpha_ref = r.i32()
    vdesc = r.u64()
    n_tris = r.u32() if stream_ver >= 130 else r.u16()
    n_verts = r.u16()
    data_size = r.u32()

    verts = norms = uvs = cols = bi_arr = bw_arr = None
    tris = np.zeros((0, 3), dtype=np.int32)
    if data_size > 0 and n_verts > 0:
        stride = (vdesc & 0xF) * 4
        vbytes = n_verts * stride
        vbuf = memoryview(data)[r.pos : r.pos + vbytes]
        verts, norms, uvs, cols, bi_arr, bw_arr = _decode_vertex_buffer(
            vbuf, n_verts, vdesc, stream_ver=stream_ver
        )
        r.skip(vbytes)
        if n_tris > 0 and r.pos + n_tris * 6 <= r.end:
            tris = np.frombuffer(data, dtype=np.uint16, count=n_tris * 3, offset=r.pos).reshape(n_tris, 3).astype(np.int32)
            r.skip(n_tris * 6)
    dyn_verts = None
    if bt == "BSDynamicTriShape" and n_verts > 0:
        expected_dyn = n_verts * 16
        dyn_start = r.end - expected_dyn
        if dyn_start >= r.pos + 4:
            dyn_size = struct.unpack_from("<I", data, dyn_start - 4)[0]
            if dyn_size == expected_dyn:
                dv = np.frombuffer(data, dtype=np.float32, count=n_verts * 4, offset=dyn_start).reshape(n_verts, 4)
                dyn_verts = dv[:, :3].astype(np.float64).copy()
    return {
        "name": name,
        "local_mat": _transform_to_mat4(t, rot, sc),
        "skin_ref": skin_ref,
        "shader_ref": shader_ref,
        "alpha_ref": alpha_ref,
        "n_verts": n_verts,
        "n_tris": n_tris,
        "verts": dyn_verts if dyn_verts is not None else verts,
        "norms": norms,
        "uvs": uvs,
        "cols": cols,
        "bi": bi_arr,
        "bw": bw_arr,
        "tris": tris,
        "is_dynamic": bt == "BSDynamicTriShape",
    }


def _parse_ni_trishape_data_block(data: bytes, r: _Reader) -> dict[str, Any]:
    r.i32()  # group_id
    n_verts = r.u16()
    r.u8()  # keep_flags
    r.u8()  # compress_flags
    has_verts = r.u8()
    verts = None
    if has_verts:
        verts = np.frombuffer(data, dtype=np.float32, count=n_verts * 3, offset=r.pos).reshape(n_verts, 3).astype(np.float64).copy()
        r.skip(n_verts * 12)
    bs_vflags = r.u16()
    r.u32()  # material crc
    has_norms = r.u8()
    norms = None
    if has_norms:
        norms = np.frombuffer(data, dtype=np.float32, count=n_verts * 3, offset=r.pos).reshape(n_verts, 3).astype(np.float64).copy()
        r.skip(n_verts * 12)
        if bs_vflags & 0x1000:  # has tangents + bitangents
            r.skip(n_verts * 24)
    r.skip(16)  # center + radius
    has_cols = r.u8()
    cols = None
    if has_cols:
        cols = np.frombuffer(data, dtype=np.float32, count=n_verts * 4, offset=r.pos).reshape(n_verts, 4).copy()
        r.skip(n_verts * 16)
    n_uv_sets = bs_vflags & 0x3F
    uvs = np.zeros((n_verts, 2), dtype=np.float64)
    if n_uv_sets > 0:
        uvs = np.frombuffer(data, dtype=np.float32, count=n_verts * 2, offset=r.pos).reshape(n_verts, 2).astype(np.float64).copy()
        r.skip(n_verts * 8 * n_uv_sets)
    r.u16()  # consistency_flags
    r.i32()  # additional_data
    n_tris = r.u16()
    _n_tri_pts = r.u32()
    has_tris = r.u8()
    tris = np.zeros((0, 3), dtype=np.int32)
    if has_tris and n_tris > 0:
        tris = np.frombuffer(data, dtype=np.uint16, count=n_tris * 3, offset=r.pos).reshape(n_tris, 3).astype(np.int32).copy()
    return {
        "verts": verts,
        "norms": norms,
        "uvs": uvs,
        "cols": cols,
        "tris": tris,
    }


def _parse_nif_blocks(data: bytes, hdr: _NifHeader, skeleton_only: bool) -> _ParsedNifBlocks:
    nodes: dict[int, NifNode] = {}
    tex_sets: dict[int, list[str]] = {}
    shaders: dict[int, dict[str, Any]] = {}
    alphas: dict[int, tuple[int, int]] = {}
    skin_instances: dict[int, dict[str, Any]] = {}
    skin_data_map: dict[int, dict[str, Any]] = {}
    skin_parts_map: dict[int, dict[str, Any]] = {}
    raw_shapes: list[tuple[int, str, dict[str, Any]]] = []
    ni_trishape_data: dict[int, dict[str, Any]] = {}

    for bi, (bt, bstart, bsize) in enumerate(hdr.block_offsets):
        if bt in ("NiNode", "BSFadeNode", "BSLeafAnimNode", "BSMultiBoundNode", "BSTreeNode"):
            r = _Reader(data, bstart, bsize)
            name, t, rot, sc = _read_ni_av_object(r, hdr.strings, hdr.stream_ver)
            n_ch = r.u32()
            ch = list(r.read(f"<{n_ch}i")) if n_ch else []
            nodes[bi] = NifNode(bi, name, t, rot, sc, ch)
            continue

        if skeleton_only:
            continue

        if bt == "BSShaderTextureSet":
            r = _Reader(data, bstart, bsize)
            n_tex = r.u32()
            tex_sets[bi] = [r.sized_str() for _ in range(n_tex)]

        elif bt == "NiAlphaProperty":
            r = _Reader(data, bstart, bsize)
            r.i32()  # name
            n_extra = r.u32()
            r.skip(4 * n_extra)
            r.skip(4)  # controller
            alphas[bi] = (r.u16(), r.u8())

        elif bt == "BSLightingShaderProperty":
            shaders[bi] = _parse_bs_lighting_shader_block(_Reader(data, bstart, bsize))

        elif bt == "BSEffectShaderProperty":
            shaders[bi] = _parse_bs_effect_shader_block(_Reader(data, bstart, bsize))

        elif bt in ("NiSkinInstance", "BSDismemberSkinInstance"):
            r = _Reader(data, bstart, bsize)
            data_ref = r.i32()
            part_ref = r.i32()
            root_ref = r.i32()
            n_bones = r.u32()
            bones = list(r.read(f"<{n_bones}i")) if n_bones else []
            body_parts: list[int] = []
            if bt == "BSDismemberSkinInstance" and r.pos + 4 <= r.end:
                n_bp = r.u32()
                for _ in range(n_bp):
                    _pf = r.u16()
                    body_parts.append(r.u16())
            skin_instances[bi] = {
                "data_ref": data_ref,
                "part_ref": part_ref,
                "root_ref": root_ref,
                "bones": bones,
                "body_parts": body_parts,
            }

        elif bt == "NiSkinData":
            skin_data_map[bi] = _parse_skin_data_block(data, _Reader(data, bstart, bsize))

        elif bt == "NiSkinPartition":
            skin_parts_map[bi] = _parse_skin_partition_block(data, _Reader(data, bstart, bsize), hdr.stream_ver)

        elif bt in ("BSTriShape", "BSDynamicTriShape"):
            r = _Reader(data, bstart, bsize)
            raw_shapes.append((bi, bt, _parse_bs_trishape_block(data, r, bt, hdr.strings, hdr.stream_ver)))

        elif bt == "NiTriShape":
            r = _Reader(data, bstart, bsize)
            name, t, rot, sc = _read_ni_av_object(r, hdr.strings, hdr.stream_ver)
            data_ref = r.i32()
            skin_ref = r.i32()
            shader_ref = -1
            alpha_ref = -1
            if r.pos + 8 <= r.end:
                # bs_properties[2] are the LAST 8 bytes of NiTriShape in Skyrim LE (stream 83)
                shader_ref, alpha_ref = struct.unpack_from("<ii", data, bstart + bsize - 8)
            raw_shapes.append((bi, bt, {
                "name": name,
                "local_mat": _transform_to_mat4(t, rot, sc),
                "data_ref": data_ref,
                "skin_ref": skin_ref,
                "shader_ref": shader_ref,
                "alpha_ref": alpha_ref,
            }))

        elif bt == "NiTriShapeData":
            ni_trishape_data[bi] = _parse_ni_trishape_data_block(data, _Reader(data, bstart, bsize))

    return _ParsedNifBlocks(
        nodes=nodes,
        tex_sets=tex_sets,
        shaders=shaders,
        alphas=alphas,
        skin_instances=skin_instances,
        skin_data_map=skin_data_map,
        skin_parts_map=skin_parts_map,
        raw_shapes=raw_shapes,
        ni_trishape_data=ni_trishape_data,
    )


def _build_node_hierarchy(nodes: dict[int, NifNode]) -> tuple[dict[int, int], dict[str, NifNode]]:
    shape_parent: dict[int, int] = {}
    for bi, node in nodes.items():
        for ch in node.children:
            if ch in nodes:
                nodes[ch].parent = bi
            elif ch >= 0:
                shape_parent[ch] = bi

    roots = [bi for bi, n in nodes.items() if n.parent < 0]
    visited: set[int] = set()

    def _walk(bi: int, parent_m: np.ndarray) -> None:
        if bi in visited or bi not in nodes:
            return
        visited.add(bi)
        n = nodes[bi]
        local = _transform_to_mat4(n.translation, n.rotation, n.scale)
        n.world_matrix = parent_m @ local
        for ch in n.children:
            if ch in nodes:
                _walk(ch, n.world_matrix)

    for rt in roots:
        _walk(rt, np.eye(4, dtype=np.float64))

    nodes_by_name: dict[str, NifNode] = {}
    for n in nodes.values():
        if n.name and n.name not in nodes_by_name:
            nodes_by_name[n.name] = n
    return shape_parent, nodes_by_name


def _resolve_shape_skinning(
    skin_ref: int,
    blocks: _ParsedNifBlocks,
    verts: np.ndarray | None,
    norms: np.ndarray | None,
    uvs: np.ndarray | None,
    cols: np.ndarray | None,
    tris: np.ndarray,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray,
    list[str],
    list[np.ndarray],
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    list[int],
    bool,
]:
    bone_names: list[str] = []
    bone_inv_binds: list[np.ndarray] = []
    skin_overall_mat: np.ndarray | None = None
    body_parts: list[int] = []

    if skin_ref not in blocks.skin_instances:
        if verts is None:
            return None, norms, uvs, cols, tris, bone_names, bone_inv_binds, skin_overall_mat, None, None, body_parts, True
        n_v = len(verts)
        return (
            verts,
            norms,
            uvs,
            cols,
            tris,
            bone_names,
            bone_inv_binds,
            skin_overall_mat,
            np.full((n_v, 4), -1, dtype=np.int32),
            np.zeros((n_v, 4), dtype=np.float32),
            body_parts,
            True,
        )

    si = blocks.skin_instances[skin_ref]
    body_parts = si["body_parts"]
    bone_names = [
        blocks.nodes[bref].name if bref in blocks.nodes else f"bone_{i}"
        for i, bref in enumerate(si["bones"])
    ]
    sp = blocks.skin_parts_map.get(si["part_ref"])
    sd = blocks.skin_data_map.get(si["data_ref"])
    if sd is not None:
        bone_inv_binds = list(sd["bone_mats"])
        skin_overall_mat = sd["skin_mat"]

    if sp is not None:
        if verts is None and sp["sse_verts"] is not None:
            verts = sp["sse_verts"]
        if norms is None and sp["sse_norms"] is not None:
            norms = sp["sse_norms"]
        if (uvs is None or len(uvs) == 0) and sp["sse_uvs"] is not None:
            uvs = sp["sse_uvs"]
        if cols is None and sp["sse_cols"] is not None:
            cols = sp["sse_cols"]

    if verts is None:
        return None, norms, uvs, cols, tris, bone_names, bone_inv_binds, skin_overall_mat, None, None, body_parts, False

    n_v = len(verts)
    if len(tris) == 0 and sp is not None:
        tri_chunks = []
        for part in sp["partitions"]:
            if part["true_tris"] is not None and len(part["true_tris"]) > 0:
                tri_chunks.append(part["true_tris"])
            elif part["tris_local"] is not None and len(part["tris_local"]) > 0:
                if part["vmap"] is not None:
                    tri_chunks.append(part["vmap"][part["tris_local"]])
                else:
                    tri_chunks.append(part["tris_local"])
        if tri_chunks:
            tris = np.vstack(tri_chunks).astype(np.int32)

    bone_indices = np.full((n_v, 4), -1, dtype=np.int32)
    bone_weights = np.zeros((n_v, 4), dtype=np.float32)

    if sp is not None and sp["partitions"]:
        filled = np.zeros(n_v, dtype=bool)
        for part in sp["partitions"]:
            p_bones = part["bones"]
            vmap = part["vmap"]
            if vmap is not None and part["bi"] is not None and part["vw"] is not None:
                p_bi = part["bi"]
                p_vw = part["vw"]
                k = min(4, p_bi.shape[1])
                p_bone_arr = np.array(p_bones, dtype=np.int32)
                valid_idx = np.clip(p_bi[:, :k], 0, max(len(p_bone_arr) - 1, 0))
                mapped_bi = p_bone_arr[valid_idx] if len(p_bone_arr) > 0 else np.full_like(valid_idx, -1)
                w_slice = p_vw[:, :k]
                mapped_bi = np.where(w_slice > 1e-6, mapped_bi, -1)
                bone_indices[vmap, :k] = mapped_bi
                bone_weights[vmap, :k] = w_slice
                filled[vmap] = True
        if not np.all(filled) and sp["sse_bi"] is not None and sp["sse_bw"] is not None:
            for part in sp["partitions"]:
                p_bones = part["bones"]
                vmap = part["vmap"]
                if vmap is None or not p_bones:
                    continue
                p_bone_arr = np.array(p_bones, dtype=np.int32)
                raw_bi = sp["sse_bi"][vmap]
                raw_bw = sp["sse_bw"][vmap]
                valid_idx = np.clip(raw_bi, 0, len(p_bone_arr) - 1)
                mapped_bi = np.where(raw_bw > 1e-6, p_bone_arr[valid_idx], -1)
                bone_indices[vmap] = mapped_bi
                bone_weights[vmap] = raw_bw
                filled[vmap] = True

    # Vectorized fallback to NiSkinData per-bone vertex weights if still unfilled
    if sd is not None and sd["has_vw"] and (bone_weights.sum(axis=1) < 1e-5).any():
        unfilled = bone_weights.sum(axis=1) <= 1e-5
        vi_chunks: list[np.ndarray] = []
        w_chunks: list[np.ndarray] = []
        b_chunks: list[np.ndarray] = []
        for b_i, vw_arr in enumerate(sd["bone_vweights"]):
            if len(vw_arr) == 0:
                continue
            vis = vw_arr["vi"].astype(np.int32)
            ws = vw_arr["w"].astype(np.float32)
            ok = (vis >= 0) & (vis < n_v) & (ws > 1e-6)
            if np.any(ok):
                vis = vis[ok]
                ws = ws[ok]
                keep = unfilled[vis]
                if np.any(keep):
                    vi_chunks.append(vis[keep])
                    w_chunks.append(ws[keep])
                    b_chunks.append(np.full(int(keep.sum()), b_i, dtype=np.int32))
        if vi_chunks:
            all_vi = np.concatenate(vi_chunks)
            all_w = np.concatenate(w_chunks)
            all_b = np.concatenate(b_chunks)
            order = np.lexsort((-all_w, all_vi))
            all_vi, all_w, all_b = all_vi[order], all_w[order], all_b[order]
            uniq_v, first_idx, counts = np.unique(all_vi, return_index=True, return_counts=True)
            for slot in range(4):
                has_slot = counts > slot
                if not np.any(has_slot):
                    break
                sel = first_idx[has_slot] + slot
                v_dst = uniq_v[has_slot]
                bone_indices[v_dst, slot] = all_b[sel]
                bone_weights[v_dst, slot] = all_w[sel]

    if sd is not None:
        try:
            inv_skin = np.linalg.inv(sd["skin_mat"])
        except np.linalg.LinAlgError:
            inv_skin = np.eye(4, dtype=np.float64)
        if not np.allclose(inv_skin, np.eye(4), atol=1e-4):
            v_h = np.concatenate([verts, np.ones((n_v, 1), dtype=np.float64)], axis=1)
            verts = (v_h @ inv_skin.T)[:, :3]
            if norms is not None:
                norms = norms @ inv_skin[:3, :3].T
                nlens = np.linalg.norm(norms, axis=1, keepdims=True)
                norms = np.where(nlens > 1e-6, norms / np.maximum(nlens, 1e-6), np.array([0.0, 0.0, 1.0]))

    return (
        verts,
        norms,
        uvs,
        cols,
        tris,
        bone_names,
        bone_inv_binds,
        skin_overall_mat,
        bone_indices,
        bone_weights,
        body_parts,
        False,
    )


def _assemble_nif_shapes(
    path: Path,
    blocks: _ParsedNifBlocks,
    shape_parent: dict[int, int],
) -> list[NifShape]:
    out_shapes: list[NifShape] = []
    for bi, bt, info in blocks.raw_shapes:
        # Skip invisible HDT-SMP / physics collision proxy meshes that have no shader at all
        if info["shader_ref"] < 0 or info["shader_ref"] not in blocks.shaders:
            continue

        parent_mat = (
            blocks.nodes[shape_parent[bi]].world_matrix
            if bi in shape_parent and shape_parent[bi] in blocks.nodes
            else np.eye(4, dtype=np.float64)
        )
        world_mat = parent_mat @ info["local_mat"]

        if bt == "NiTriShape":
            td = blocks.ni_trishape_data.get(info["data_ref"])
            if td is None or td["verts"] is None:
                continue
            verts, norms, uvs, cols, tris = td["verts"], td["norms"], td["uvs"], td["cols"], td["tris"]
            is_dyn = False
        else:
            verts, norms, uvs, cols, tris = info["verts"], info["norms"], info["uvs"], info["cols"], info["tris"]
            is_dyn = info["is_dynamic"]

        (
            verts,
            norms,
            uvs,
            cols,
            tris,
            bone_names,
            bone_inv_binds,
            skin_overall_mat,
            bone_indices,
            bone_weights,
            body_parts,
            apply_world,
        ) = _resolve_shape_skinning(info["skin_ref"], blocks, verts, norms, uvs, cols, tris)
        if verts is None or bone_indices is None or bone_weights is None:
            continue

        if apply_world:
            v_h = np.concatenate([verts, np.ones((len(verts), 1), dtype=np.float64)], axis=1)
            verts = (v_h @ world_mat.T)[:, :3]
            if norms is not None:
                norms = norms @ world_mat[:3, :3].T
                nlens = np.linalg.norm(norms, axis=1, keepdims=True)
                norms = np.where(nlens > 1e-6, norms / np.maximum(nlens, 1e-6), np.array([0.0, 0.0, 1.0]))

        if len(tris) == 0 or len(verts) == 0:
            continue

        if norms is None:
            norms = _compute_vertex_normals(verts, tris)
        if uvs is None:
            uvs = np.zeros((len(verts), 2), dtype=np.float64)

        w_sum = bone_weights.sum(axis=1, keepdims=True)
        bone_weights = np.where(w_sum > 1e-6, bone_weights / np.maximum(w_sum, 1e-6), 0.0).astype(np.float32)

        sh_dict = blocks.shaders.get(info["shader_ref"], {})
        textures: list[str] = []
        if "inline_textures" in sh_dict:
            textures = list(sh_dict["inline_textures"])
        elif sh_dict.get("tex_set_ref", -1) in blocks.tex_sets:
            textures = list(blocks.tex_sets[sh_dict["tex_set_ref"]])

        a_flags, a_thresh = blocks.alphas.get(info["alpha_ref"], (None, 128))
        shader = NifShader(
            block_type=sh_dict.get("block_type", "BSLightingShaderProperty"),
            shader_type=sh_dict.get("shader_type", 0),
            flags1=sh_dict.get("flags1", 0),
            flags2=sh_dict.get("flags2", 0),
            textures=textures,
            emissive_color=sh_dict.get("emissive_color", (0.0, 0.0, 0.0)),
            emissive_mult=sh_dict.get("emissive_mult", 0.0),
            alpha=sh_dict.get("alpha", 1.0),
            glossiness=sh_dict.get("glossiness", 30.0),
            specular_color=sh_dict.get("specular_color", (1.0, 1.0, 1.0)),
            specular_strength=sh_dict.get("specular_strength", 1.0),
            skin_tint=sh_dict.get("skin_tint"),
            hair_tint=sh_dict.get("hair_tint"),
            alpha_flags=a_flags,
            alpha_threshold=a_thresh,
        )

        out_shapes.append(NifShape(
            name=info["name"] or f"shape_{bi}",
            source_nif=str(path),
            vertices=verts,
            normals=norms,
            uvs=uvs,
            triangles=tris,
            colors=cols,
            bone_names=bone_names,
            bone_indices=bone_indices,
            bone_weights=bone_weights,
            shader=shader,
            bone_inv_binds=bone_inv_binds,
            skin_overall_mat=skin_overall_mat,
            body_partitions=body_parts,
            is_dynamic_head=is_dyn,
        ))
    return out_shapes


def read_nif(path: str | Path, skeleton_only: bool = False) -> NifFile:
    """Parse a Skyrim SE/LE .nif file."""
    p = Path(path)
    data = p.read_bytes()
    hdr = _parse_nif_header(data, p)
    blocks = _parse_nif_blocks(data, hdr, skeleton_only=skeleton_only)
    shape_parent, nodes_by_name = _build_node_hierarchy(blocks.nodes)
    if skeleton_only:
        return NifFile(str(p), hdr.user_ver, hdr.stream_ver, blocks.nodes, nodes_by_name, [])
    out_shapes = _assemble_nif_shapes(p, blocks, shape_parent)
    return NifFile(str(p), hdr.user_ver, hdr.stream_ver, blocks.nodes, nodes_by_name, out_shapes)

