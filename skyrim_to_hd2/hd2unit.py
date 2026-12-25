"""HD2 Unit (Stingray) 网格读写 —— 从 patch 导出的 toc.bin / gpu_resources.bin 直接解析顶点流。

布局依据 HD2ModAdaptation/PatchReconstruction/UnitMesh/UnitMeshReader.cs。
只处理不改结构的原地编辑：顶点数量、stride、buffer 大小都不变，所以 toc 不需要重写。
"""
from __future__ import annotations

import struct

# ---- 顶点组件：type -> 名字（UnitMeshReader.GetComponentTypeName） ----
COMPONENT_TYPE_NAMES = {
    0: "position",
    1: "normal",
    2: "tangent",
    3: "bitangent",
    4: "uv",
    5: "color",
    6: "bone_index",
    7: "bone_weight",
}

# ---- 顶点组件：format -> (名字, 字节数) ----
FORMAT_SIZES = {
    "float": 4,
    "vec2_float": 8,
    "vec3_float": 12,
    "vec4_float": 16,
    "rgba_r8g8b8a8": 4,
    "vec4_uint32": 16,
    "vec4_uint8": 4,
    "vec4_1010102": 4,
    "unk_normal": 4,
    "vec2_half": 4,
    "vec4_half": 8,
}

# format 数值 -> 名字。两套 ABI 档案，按 unit version 选（UnitStreamAbiProfiles.cs）
_PROFILE_COMMON = {
    0: "float",
    1: "vec2_float",
    2: "vec3_float",
    3: "vec4_float",
    4: "rgba_r8g8b8a8",
}
PROFILE_LEGACY = dict(list(_PROFILE_COMMON.items()) + [
    (20, "vec4_uint32"), (24, "vec4_uint8"), (25, "vec4_1010102"),
    (26, "unk_normal"), (29, "vec2_half"), (31, "vec4_half"),
])
PROFILE_CURRENT = dict(list(_PROFILE_COMMON.items()) + [
    (24, "vec4_uint32"), (28, "vec4_uint8"), (29, "vec4_1010102"),
    (30, "unk_normal"), (33, "vec2_half"), (35, "vec4_half"),
])
FORMAT_NAMES = PROFILE_CURRENT
CURRENT_UNIT_VERSION = 10800438

STREAM_COMPONENT_BLOCK = 320


def u32(buf, off):
    return struct.unpack_from("<I", buf, off)[0]


def i32(buf, off):
    return struct.unpack_from("<i", buf, off)[0]


def u64(buf, off):
    return struct.unpack_from("<Q", buf, off)[0]


def f32(buf, off):
    return struct.unpack_from("<f", buf, off)[0]


def decode_oct_normal(value):
    """八面体编码法线：2×10 位存 (x,y)，z 由 1-|x|-|y| 还原（与 UnitMeshReader 同算法）。"""
    x = (value & 0x3FF) * (2.0 / 1023.0) - 1.0
    y = ((value >> 10) & 0x3FF) * (2.0 / 1023.0) - 1.0
    z = 1.0 - abs(x) - abs(y)
    if z < 0.0:
        ox = x
        x = (1.0 - abs(y)) * (1.0 if ox >= 0 else -1.0)
        y = (1.0 - abs(ox)) * (1.0 if y >= 0 else -1.0)
    n = (x * x + y * y + z * z) ** 0.5
    if n < 1e-9:
        return (0.0, 1.0, 0.0)
    return (x / n, y / n, z / n)


def encode_oct_normal(nx, ny, nz):
    """单位向量 -> 八面体编码 u32（10:10）。decode 的逆运算。"""
    n = (nx * nx + ny * ny + nz * nz) ** 0.5
    if n < 1e-9:
        return 0
    nx, ny, nz = nx / n, ny / n, nz / n
    l1 = abs(nx) + abs(ny) + abs(nz)
    px, py = nx / l1, ny / l1
    if nz < 0.0:
        ox = px
        px = (1.0 - abs(py)) * (1.0 if ox >= 0 else -1.0)
        py = (1.0 - abs(ox)) * (1.0 if py >= 0 else -1.0)
    qx = int(round((px + 1.0) * 0.5 * 1023.0))
    qy = int(round((py + 1.0) * 0.5 * 1023.0))
    qx = max(0, min(1023, qx))
    qy = max(0, min(1023, qy))
    return qx | (qy << 10)


class Stream:
    def __init__(self, index, off, toc, format_table=None):
        self.index = index
        self.offset = off
        self.format_table = format_table or FORMAT_NAMES
        self.component_info_id = u64(toc, off)
        comp_off = off + 8
        cur = comp_off + STREAM_COMPONENT_BLOCK
        self.num_components = u64(toc, cur); cur += 8
        self.vertex_buffer_id = u64(toc, cur); cur += 8
        cur += 8
        self.num_vertices = u32(toc, cur); cur += 4
        self.vertex_stride = u32(toc, cur); cur += 4
        cur += 16
        self.index_buffer_id = u64(toc, cur); cur += 8
        cur += 8
        self.num_indices = u32(toc, cur); cur += 4
        self.index_buffer_type = u32(toc, cur); cur += 4
        cur += 16
        self.vertex_buffer_offset = u32(toc, cur); cur += 4
        self.vertex_buffer_size = u32(toc, cur); cur += 4
        self.index_buffer_offset = u32(toc, cur); cur += 4
        self.index_buffer_size = u32(toc, cur)

        self.components = []
        for i in range(self.num_components):
            c = comp_off + i * 20
            ctype = u32(toc, c)
            cfmt = u32(toc, c + 4)
            cidx = u32(toc, c + 8)
            self.components.append({
                "type": ctype,
                "type_name": COMPONENT_TYPE_NAMES.get(ctype, f"unknown{ctype}"),
                "format": cfmt,
                "format_name": self.format_table.get(cfmt, f"fmt{cfmt}"),
                "index": cidx,
            })
        # 依次排布，累加得到每个组件的字节偏移
        cursor = 0
        for comp in self.components:
            comp["byte_offset"] = cursor
            comp["byte_size"] = FORMAT_SIZES.get(comp["format_name"], 0)
            cursor += comp["byte_size"]
        self.computed_stride = cursor

    def comp(self, type_name, index=0):
        for c in self.components:
            if c["type_name"] == type_name and c["index"] == index:
                return c
        return None

    def describe(self):
        rows = [f"stream#{self.index}  verts={self.num_vertices} stride={self.vertex_stride} "
                f"indices={self.num_indices} idxType={self.index_buffer_type}"]
        rows.append(f"  顶点缓冲 offset={self.vertex_buffer_offset} size={self.vertex_buffer_size} "
                    f"(应等于 {self.num_vertices * self.vertex_stride})")
        rows.append(f"  索引缓冲 offset={self.index_buffer_offset} size={self.index_buffer_size}")
        rows.append(f"  组件合计字节={self.computed_stride} (stride={self.vertex_stride})")
        for c in self.components:
            rows.append(f"    +{c['byte_offset']:>3}  {c['type_name']}#{c['index']}  {c['format_name']} ({c['byte_size']}B)")
        return "\n".join(rows)


class Unit:
    """一个 Unit 的 TocData + GPU sidecar。"""

    def __init__(self, toc_bytes, gpu_bytes):
        self.toc = toc_bytes
        self.gpu = bytearray(gpu_bytes)
        self.version = u32(self.toc, 0x2C)
        self.name_hash = u64(self.toc, 0)
        self.bones_ref = u64(self.toc, 8)
        self.composite_ref = u64(self.toc, 16)
        self.stream_info_offset = u32(self.toc, 0x5C)
        self.mesh_info_offset = u32(self.toc, 0x64)
        self.bone_info_offset = u32(self.toc, 0x58)
        self.format_table = (PROFILE_CURRENT if self.version >= CURRENT_UNIT_VERSION
                             else PROFILE_LEGACY)
        self.streams = self._read_streams()

    def _read_streams(self):
        base = self.stream_info_offset
        count = u32(self.toc, base)
        table = base + 4
        out = []
        for i in range(count):
            rel = u32(self.toc, table + i * 4)
            out.append(Stream(i, base + rel, self.toc, self.format_table))
        return out

    def vertices(self, stream, lod_slice=None):
        """返回 [(vindex, pos, normal, weights, bone_indices)]。"""
        s = stream
        pos_c = s.comp("position")
        nrm_c = s.comp("normal")
        bw_c = s.comp("bone_weight")
        bi_c = s.comp("bone_index")
        stride = s.vertex_stride
        base = s.vertex_buffer_offset
        gpu = self.gpu
        out = []
        for v in range(s.num_vertices):
            o = base + v * stride
            if pos_c:
                poff = o + pos_c["byte_offset"]
                pfmt = pos_c["format_name"]
                if pfmt == "vec4_half":
                    px, py, pz, _ = struct.unpack_from("<4e", gpu, poff)
                elif pfmt == "vec4_float":
                    px, py, pz, _ = struct.unpack_from("<4f", gpu, poff)
                else:
                    px, py, pz = struct.unpack_from("<3f", gpu, poff)
            else:
                px, py, pz = (0, 0, 0)
            if nrm_c:
                noff = o + nrm_c["byte_offset"]
                nfmt = nrm_c["format_name"]
                if nfmt == "vec3_float":
                    nx, ny, nz = struct.unpack_from("<3f", gpu, noff)
                    ln = (nx * nx + ny * ny + nz * nz) ** 0.5
                    n = (nx / ln, ny / ln, nz / ln) if ln > 1e-9 else (0.0, 0.0, 0.0)
                elif nfmt == "vec4_float":
                    nx, ny, nz, _ = struct.unpack_from("<4f", gpu, noff)
                    ln = (nx * nx + ny * ny + nz * nz) ** 0.5
                    n = (nx / ln, ny / ln, nz / ln) if ln > 1e-9 else (0.0, 0.0, 0.0)
                elif nfmt == "vec4_half":
                    nx, ny, nz, _ = struct.unpack_from("<4e", gpu, noff)
                    ln = (nx * nx + ny * ny + nz * nz) ** 0.5
                    n = (nx / ln, ny / ln, nz / ln) if ln > 1e-9 else (0.0, 0.0, 0.0)
                else:
                    n = decode_oct_normal(u32(gpu, noff))
            else:
                n = (0.0, 0.0, 0.0)
            if bw_c:
                woff = o + bw_c["byte_offset"]
                wfmt = bw_c["format_name"]
                if wfmt == "vec4_float":
                    w = struct.unpack_from("<4f", gpu, woff)
                elif wfmt in ("rgba_r8g8b8a8", "vec4_uint8"):
                    w = tuple(b / 255.0 for b in gpu[woff:woff + 4])
                elif wfmt == "vec4_1010102":
                    packed_w = u32(gpu, woff)
                    w = (
                        (packed_w & 0x3FF) / 1023.0,
                        ((packed_w >> 10) & 0x3FF) / 1023.0,
                        ((packed_w >> 20) & 0x3FF) / 1023.0,
                        (packed_w >> 30) / 3.0,
                    )
                else:
                    w = struct.unpack_from("<4e", gpu, woff)
            else:
                w = (0.0, 0.0, 0.0, 0.0)
            if bi_c:
                bioff = o + bi_c["byte_offset"]
                bifmt = bi_c["format_name"]
                if bifmt == "vec4_uint32":
                    bi = struct.unpack_from("<4I", gpu, bioff)
                else:
                    bi = tuple(gpu[bioff:bioff + 4])
            else:
                bi = (0, 0, 0, 0)
            out.append((v, (px, py, pz), n, w, bi))
        return out

    def triangles(self, stream):
        """按 index_buffer_type 解三角形索引（2 字节或 4 字节）。"""
        s = stream
        base = s.index_buffer_offset
        step = 4 if s.index_buffer_type == 1 else 2
        fmt = "<I" if step == 4 else "<H"
        idx = [struct.unpack_from(fmt, self.gpu, base + i * step)[0] for i in range(s.num_indices)]
        return [(idx[i], idx[i + 1], idx[i + 2]) for i in range(0, len(idx) - 2, 3)]


def load_export(export_dir):
    """读取 patch entry export 出的 toc.bin / gpu_resources.bin。"""
    import os
    toc = open(os.path.join(export_dir, "toc.bin"), "rb").read()
    gpu = open(os.path.join(export_dir, "gpu_resources.bin"), "rb").read()
    return Unit(toc, gpu)
