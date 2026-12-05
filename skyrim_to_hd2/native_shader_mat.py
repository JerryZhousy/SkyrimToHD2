"""Clean-room native Stingray material & SM5.0 HLSL->DXBC pixel shader compiler for HD2.

Compiles true continuous semi-transparent / translucent latex materials natively on
Helldivers 2 using vanilla multi-pass material carrier `0x26f45179d9fce2b7`
(`World` + `Thumbnail` + `Armory UI`), `d3dcompiler_47.dll` (`ps_5_0`), premultiplied
alpha blending (`ONE / INV_SRC_ALPHA`, depth-write OFF), and optional `render_config`
(`0xee6b1ba7e22d71ed`) 1-RT full-res back-to-front transparent queue insertion.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import struct
import subprocess
import tempfile
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .ias_exporter import (
    PatchEntryPayload,
    parse_patch_toc,
    write_patch_triad,
)

# ── Stingray Type / File IDs ─────────────────────────────────────────────────
TYPE_MATERIAL = 0xEAC0B497876ADEDF
TYPE_RENDER_CONFIG = 0x27862FE24795319C

CARRIER_MATERIAL_FILE_ID = 0x26F45179D9FCE2B7
CARRIER_SOURCE_ARCHIVE = "9ba626afa44a3aa3"
RENDER_CONFIG_FILE_ID = 0xEE6B1BA7E22D71ED

# Prerequisite custom queue names inserted into render_config
QUEUE_WORLD_PREREQ = "s2h_translucent_world"
QUEUE_UI_PREREQ = "s2h_translucent_ui"
QUEUE_THUMB_PREREQ = "s2h_translucent_thumb"

# Zero-prerequisite fallback queues already present in vanilla render_config
QUEUE_WORLD_FALLBACK = "hdr_screen_effects"
QUEUE_UI_FALLBACK = "ui_3d"
QUEUE_THUMB_FALLBACK = "thumbnail_ui_3d"

# ── Hashing (Murmur64A + Modified DXBC MD5 Checksum) ─────────────────────────
_MD5_SHIFTS = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
]
_MD5_K = [int(abs(math.sin(i + 1)) * (1 << 32)) & 0xFFFFFFFF for i in range(64)]


def murmur64a(data: bytes, seed: int = 0) -> int:
    """Compute Stingray 64-bit MurmurHash64A."""
    m = 0xC6A4A7935BD1E995
    h = (seed ^ ((len(data) * m) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
    n = len(data) // 8
    for i in range(n):
        k = struct.unpack_from("<Q", data, i * 8)[0]
        k = (k * m) & 0xFFFFFFFFFFFFFFFF
        k ^= k >> 47
        k = (k * m) & 0xFFFFFFFFFFFFFFFF
        h ^= k
        h = (h * m) & 0xFFFFFFFFFFFFFFFF
    tail = data[n * 8 :]
    for j in range(len(tail) - 1, -1, -1):
        h ^= tail[j] << (j * 8)
    if tail:
        h = (h * m) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 47
    h = (h * m) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 47
    return h


def pass_hash32(name: str) -> int:
    """Upper 32 bits of Murmur64A(name, 0), used by Stingray shader pass routing."""
    return (murmur64a(name.encode("ascii"), 0) >> 32) & 0xFFFFFFFF


def dxbc_checksum(dxbc: bytes) -> bytes:
    """Compute Microsoft/DXBC 128-bit modified-MD5 header checksum over `dxbc[20:]`."""
    if len(dxbc) < 20 or dxbc[:4] != b"DXBC":
        raise ValueError("Invalid DXBC container header")
    body = dxbc[20:]
    nb = len(body)
    bits = (nb * 8) & 0xFFFFFFFF
    full_sz = nb & ~63
    tail = body[full_sz:]
    rem = len(tail)

    blocks = bytearray(body[:full_sz])
    if rem >= 56:
        b1 = bytearray(64)
        b1[:rem] = tail
        b1[rem] = 0x80
        b2 = bytearray(64)
        struct.pack_into("<I", b2, 0, bits)
        struct.pack_into("<I", b2, 60, ((bits >> 2) | 1) & 0xFFFFFFFF)
        blocks += b1 + b2
    else:
        b1 = bytearray(64)
        struct.pack_into("<I", b1, 0, bits)
        b1[4 : 4 + rem] = tail
        b1[4 + rem] = 0x80
        struct.pack_into("<I", b1, 60, ((bits >> 2) | 1) & 0xFFFFFFFF)
        blocks += b1

    a0, b0, c0, d0 = 0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476
    for off in range(0, len(blocks), 64):
        m_blk = struct.unpack_from("<16I", blocks, off)
        a, b, c, d = a0, b0, c0, d0
        for i in range(64):
            if i < 16:
                f_val, g_idx = (b & c) | ((~b) & d), i
            elif i < 32:
                f_val, g_idx = (d & b) | ((~d) & c), (5 * i + 1) % 16
            elif i < 48:
                f_val, g_idx = b ^ c ^ d, (3 * i + 5) % 16
            else:
                f_val, g_idx = c ^ (b | (~d)), (7 * i) % 16
            f_val = (f_val + a + _MD5_K[i] + m_blk[g_idx]) & 0xFFFFFFFF
            a, d, c = d, c, b
            s = _MD5_SHIFTS[i]
            b = (b + (((f_val << s) | (f_val >> (32 - s))) & 0xFFFFFFFF)) & 0xFFFFFFFF
        a0 = (a0 + a) & 0xFFFFFFFF
        b0 = (b0 + b) & 0xFFFFFFFF
        c0 = (c0 + c) & 0xFFFFFFFF
        d0 = (d0 + d) & 0xFFFFFFFF
    return struct.pack("<4I", a0, b0, c0, d0)


# ── D3DCompiler & D3D11 WARP Shader Validation ───────────────────────────────
_D3DC_DLL: ctypes.WinDLL | None = None
_WARP_DEVICE: ctypes.c_void_p | None = None


def _get_d3dcompiler() -> ctypes.WinDLL:
    global _D3DC_DLL
    if _D3DC_DLL is not None:
        return _D3DC_DLL
    candidates = [
        "d3dcompiler_47.dll",
        r"C:\Windows\System32\d3dcompiler_47.dll",
    ]
    for c in candidates:
        try:
            _D3DC_DLL = ctypes.WinDLL(c)
            return _D3DC_DLL
        except OSError:
            continue
    raise RuntimeError("d3dcompiler_47.dll is unavailable on this host")


def _read_d3d_blob(blob_ptr: ctypes.c_void_p) -> bytes:
    if not blob_ptr or not blob_ptr.value:
        return b""
    vt = ctypes.cast(blob_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    get_ptr = ctypes.WINFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)(vt[3])
    get_sz = ctypes.WINFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p)(vt[4])
    release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vt[2])
    try:
        sz = int(get_sz(blob_ptr))
        ptr = get_ptr(blob_ptr)
        return ctypes.string_at(ptr, sz) if (ptr and sz) else b""
    finally:
        release(blob_ptr)


class _D3D_SHADER_MACRO(ctypes.Structure):
    _fields_ = [("Name", ctypes.c_char_p), ("Definition", ctypes.c_char_p)]


def compile_hlsl(
    source: str,
    entry: str = "main",
    target: str = "ps_5_0",
    defines: dict[str, str] | None = None,
    flags1: int = (1 << 15),  # D3DCOMPILE_OPTIMIZATION_LEVEL3
) -> bytes:
    """Compile HLSL source text into a signed DXBC container using `d3dcompiler_47.dll`."""
    d3dc = _get_d3dcompiler()
    src_b = source.encode("utf-8")
    macros_arg = None
    if defines:
        arr = (_D3D_SHADER_MACRO * (len(defines) + 1))()
        for idx, (k, v) in enumerate(defines.items()):
            arr[idx].Name = str(k).encode("ascii")
            arr[idx].Definition = str(v).encode("ascii")
        arr[len(defines)].Name = None
        arr[len(defines)].Definition = None
        macros_arg = arr
    code_blob = ctypes.c_void_p()
    err_blob = ctypes.c_void_p()
    hr = d3dc.D3DCompile(
        src_b,
        len(src_b),
        b"s2h_latex.hlsl",
        macros_arg,
        None,
        entry.encode("ascii"),
        target.encode("ascii"),
        flags1,
        0,
        ctypes.byref(code_blob),
        ctypes.byref(err_blob),
    )
    err_txt = _read_d3d_blob(err_blob).decode("utf-8", errors="replace").strip()
    if hr != 0:
        _ = _read_d3d_blob(code_blob)
        raise RuntimeError(f"D3DCompile failed (0x{hr & 0xFFFFFFFF:08x}): {err_txt}")
    return _read_d3d_blob(code_blob)


def disassemble_dxbc(dxbc: bytes) -> str:
    """Disassemble a DXBC bytecode blob via `D3DDisassemble`."""
    d3dc = _get_d3dcompiler()
    blob = ctypes.c_void_p()
    hr = d3dc.D3DDisassemble(dxbc, len(dxbc), 0, None, ctypes.byref(blob))
    if hr != 0:
        raise RuntimeError(f"D3DDisassemble failed (0x{hr & 0xFFFFFFFF:08x})")
    return _read_d3d_blob(blob).decode("utf-8", errors="replace")


def _get_warp_device() -> ctypes.c_void_p:
    global _WARP_DEVICE
    if _WARP_DEVICE is not None and _WARP_DEVICE.value:
        return _WARP_DEVICE
    d3d11 = ctypes.WinDLL("d3d11.dll")
    dev = ctypes.c_void_p()
    fl = ctypes.c_uint(0)
    ctx = ctypes.c_void_p()
    levels = (ctypes.c_uint * 1)(0xB000)  # D3D_FEATURE_LEVEL_11_0
    hr = d3d11.D3D11CreateDevice(
        None,
        5,  # D3D_DRIVER_TYPE_WARP
        None,
        0,
        levels,
        1,
        7,  # D3D11_SDK_VERSION
        ctypes.byref(dev),
        ctypes.byref(fl),
        ctypes.byref(ctx),
    )
    if hr != 0 or not dev.value:
        raise RuntimeError(f"D3D11CreateDevice(WARP) failed: 0x{hr & 0xFFFFFFFF:08x}")
    if ctx.value:
        cvt = ctypes.cast(ctx, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(cvt[2])(ctx)
    _WARP_DEVICE = dev
    return dev


def validate_pixel_shader_dxbc(dxbc: bytes) -> tuple[bool, str]:
    """Validate DXBC container & SM5.0 instructions via real `ID3D11Device::CreatePixelShader` on WARP."""
    try:
        dev = _get_warp_device()
        vt = ctypes.cast(dev, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        create_ps = ctypes.WINFUNCTYPE(
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(vt[15])  # ID3D11Device::CreatePixelShader
        ps = ctypes.c_void_p()
        hr = create_ps(dev, dxbc, len(dxbc), None, ctypes.byref(ps))
        if hr != 0:
            return False, f"CreatePixelShader failed hr=0x{hr & 0xFFFFFFFF:08x}"
        if ps.value:
            pvt = ctypes.cast(ps, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(pvt[2])(ps)
        return True, "ok"
    except Exception as exc:
        return False, str(exc)


# ── DXBC Chunk Parser & Rebuilder ────────────────────────────────────────────
def parse_dxbc_chunks(dxbc: bytes) -> list[tuple[bytes, bytes]]:
    """Parse `(fourcc_bytes, payload_bytes)` chunks from a DXBC container."""
    if len(dxbc) < 32 or dxbc[:4] != b"DXBC":
        raise ValueError("Not a valid DXBC container")
    n_chunks = struct.unpack_from("<I", dxbc, 28)[0]
    offs = struct.unpack_from(f"<{n_chunks}I", dxbc, 32)
    out: list[tuple[bytes, bytes]] = []
    for off in offs:
        fourcc = dxbc[off : off + 4]
        sz = struct.unpack_from("<I", dxbc, off + 4)[0]
        out.append((fourcc, dxbc[off + 8 : off + 8 + sz]))
    return out


def rebuild_dxbc_chunks(chunks: list[tuple[bytes, bytes]]) -> bytes:
    """Serialize `(fourcc, payload)` chunks into a valid signed DXBC container."""
    n = len(chunks)
    hdr_sz = 32 + 4 * n
    body = bytearray()
    offs: list[int] = []
    cur = hdr_sz
    for fourcc, payload in chunks:
        if len(fourcc) != 4:
            raise ValueError(f"Invalid chunk FourCC: {fourcc!r}")
        offs.append(cur)
        body += fourcc
        body += struct.pack("<I", len(payload))
        body += payload
        cur += 8 + len(payload)
    total_sz = hdr_sz + len(body)
    hdr = bytearray(hdr_sz)
    hdr[:4] = b"DXBC"
    struct.pack_into("<III", hdr, 20, 1, total_sz, n)
    struct.pack_into(f"<{n}I", hdr, 32, *offs)
    out = bytes(hdr) + bytes(body)
    sig = dxbc_checksum(out)
    return out[:4] + sig + out[20:]


# ── SM5.0 Token Stream Walker & Operand Remapper ─────────────────────────────
_OP_CUSTOMDATA = 0x0B
_OP_DCL_TEMPS = 0x68
_OP_RET = 0x3E

_OP_TYPE_TEMP = 0
_OP_TYPE_INPUT = 1
_OP_TYPE_OUTPUT = 2
_OP_TYPE_IMM32 = 4
_OP_TYPE_IMM64 = 5

# D3D10/11 declaration opcodes that appear before executable instructions
_DCL_OPCODES = set(range(0x58, 0x70)) | {0x8C, 0x8D, 0x94, 0x95, 0x96, 0x97, 0x98, 0x9B, 0x9C, 0x9D, 0x9E}


def _decode_shex_tokens(chunk: bytes) -> list[int]:
    n = len(chunk) // 4
    return list(struct.unpack_from(f"<{n}I", chunk, 0))


def _encode_shex_tokens(tokens: list[int]) -> bytes:
    tokens = list(tokens)
    tokens[1] = len(tokens)
    return struct.pack(f"<{len(tokens)}I", *tokens)


def _walk_sm5_instructions(tokens: list[int]) -> list[tuple[int, int]]:
    """Return list of `(start_dword_idx, end_dword_idx)` for each instruction after the 2-dword header."""
    spans: list[tuple[int, int]] = []
    i = 2
    n = len(tokens)
    while i < n:
        tok0 = tokens[i]
        op = tok0 & 0x7FF
        if op == _OP_CUSTOMDATA:
            if i + 1 >= n:
                raise ValueError("Truncated SM5 customdata")
            length = max(2, tokens[i + 1])
        else:
            length = (tok0 >> 24) & 0x7F
            if length <= 0:
                raise ValueError(f"Zero-length SM5 opcode 0x{op:x} at dword {i}")
        nxt = i + length
        spans.append((i, nxt))
        i = nxt
    return spans


def _encode_temp_reg_operand(swizzle_or_mask_tok: int, new_temp_idx: int) -> list[int]:
    """Build a 2-dword TEMP (`rN`) operand preserving components/sel bits from `swizzle_or_mask_tok`."""
    # Preserve bits [0..11] (num_comp + sel_mode + mask/swizzle) and bits [20..21] (index_dim=1 -> 1<<20), clear extended
    op0 = (swizzle_or_mask_tok & 0x0FF0) | (1 << 20) | (_OP_TYPE_TEMP << 12)
    return [op0, new_temp_idx]


def _make_mov_instr(dst_temp: int, dst_mask: int, src_tokens: list[int]) -> list[int]:
    """Assemble `mov r{dst_temp}.{mask}, <src>` in SM5.0 tokens."""
    # mov opcode = 0x36; dst operand = [temp tok (write mask in bits 4..7), dst_temp]
    dst_op0 = 2 | (0 << 2) | (dst_mask << 4) | (_OP_TYPE_TEMP << 12) | (1 << 20)
    total_len = 1 + 2 + len(src_tokens)
    op0 = 0x36 | (total_len << 24)
    return [op0, dst_op0, dst_temp] + src_tokens


def _make_sub_cb_minus_input_instr(
    dst_temp: int,
    dst_mask: int,
    cb_slot: int,
    cb_vec: int,
    in_reg: int,
) -> list[int]:
    """Assemble `add r{dst_temp}.{mask}, cb{cb_slot}[{cb_vec}].xyzx, -v{in_reg}.xyzx` in SM5.0 tokens."""
    # add opcode = 0x00; dst = TEMP; src0 = CONSTANT_BUFFER; src1 = extended(-1) INPUT
    dst_op0 = 2 | (0 << 2) | (dst_mask << 4) | (_OP_TYPE_TEMP << 12) | (1 << 20)
    src0_tokens = _src_cb_reg_xyz(cb_slot, cb_vec)
    # Bit 31 enables extended operand modifier dword: type=1 (bits 0..5), neg=1 (bits 6..13) => 0x41
    src1_op0 = 2 | (1 << 2) | (0xE4 << 4) | (_OP_TYPE_INPUT << 12) | (1 << 20) | (1 << 31)
    src1_ext = 0x41
    src1_tokens = [src1_op0, src1_ext, in_reg]
    total_len = 1 + 2 + len(src0_tokens) + len(src1_tokens)
    op0 = 0x00 | (total_len << 24)
    return [op0, dst_op0, dst_temp] + src0_tokens + src1_tokens


def _make_mov_out_from_temp(out_idx: int, src_temp: int, mask: int = 0xF) -> list[int]:
    """Assemble `mov o{out_idx}.{mask}, r{src_temp}.xyzw` in SM5.0 tokens."""
    dst_op0 = 2 | (0 << 2) | (mask << 4) | (_OP_TYPE_OUTPUT << 12) | (1 << 20)
    # src swizzle xyzw = 0xE4 shifted by 4 => 0xE40, sel_mode=swizzle(1)<<2 => 4
    src_op0 = 2 | (1 << 2) | (0xE4 << 4) | (_OP_TYPE_TEMP << 12) | (1 << 20)
    total_len = 1 + 2 + 2
    op0 = 0x36 | (total_len << 24)
    return [op0, dst_op0, out_idx, src_op0, src_temp]


def _remap_compiled_helper_body(
    helper_dxbc: bytes,
    temp_base: int,
    out_temp_idx: int,
) -> tuple[list[int], int]:
    """Extract executable SM5.0 instructions from `helper_dxbc`, remapping:
      - INPUT  `vK` -> TEMP `r{temp_base + K}`
      - TEMP   `rJ` -> TEMP `r{temp_base + 8 + J}`
      - OUTPUT `o0` -> TEMP `r{out_temp_idx}`
    Returns `(remapped_instruction_dwords, max_temp_used_inclusive)`.
    """
    chunks = parse_dxbc_chunks(helper_dxbc)
    shex = next((p for c, p in chunks if c in (b"SHEX", b"SHDR")), None)
    if shex is None:
        raise ValueError("Compiled helper DXBC missing SHEX/SHDR chunk")
    tokens = _decode_shex_tokens(shex)
    spans = _walk_sm5_instructions(tokens)

    helper_temps = 0
    for s, e in spans:
        if (tokens[s] & 0x7FF) == _OP_DCL_TEMPS and s + 1 < e:
            helper_temps = max(helper_temps, tokens[s + 1])

    def _remap_operand_stream(dwords: list[int], pos: int, n_end: int) -> tuple[list[int], int]:
        op0 = dwords[pos]
        p = pos + 1
        out_op0 = op0
        if op0 & (1 << 31):
            # Extended operand token (e.g. neg/abs modifier)
            ext = dwords[p]
            p += 1
        else:
            ext = None

        num_comp = op0 & 0x3
        op_type = (op0 >> 12) & 0xFF
        idx_dim = (op0 >> 20) & 0x3
        rep_0 = (op0 >> 22) & 0x3
        rep_1 = (op0 >> 24) & 0x3
        rep_2 = (op0 >> 26) & 0x3

        if op_type == _OP_TYPE_IMM32:
            cnt = 1 if num_comp == 1 else 4
            raw = dwords[pos : p + cnt]
            return raw, p + cnt
        if op_type == _OP_TYPE_IMM64:
            cnt = 2 if num_comp == 1 else 8
            raw = dwords[pos : p + cnt]
            return raw, p + cnt

        idx_reps = [rep_0, rep_1, rep_2][:idx_dim]
        indices: list[list[int]] = []
        for rep in idx_reps:
            if rep == 0:  # IMM32
                indices.append([dwords[p]])
                p += 1
            elif rep == 1:  # IMM64
                indices.append(dwords[p : p + 2])
                p += 2
            elif rep == 2:  # RELATIVE
                sub_op, p2 = _remap_operand_stream(dwords, p, n_end)
                indices.append(sub_op)
                p = p2
            else:  # BOTH (IMM32 + RELATIVE)
                imm = dwords[p]
                sub_op, p2 = _remap_operand_stream(dwords, p + 1, n_end)
                indices.append([imm] + sub_op)
                p = p2

        if op_type == _OP_TYPE_TEMP and idx_dim == 1 and len(indices[0]) == 1:
            indices[0] = [temp_base + 8 + indices[0][0]]
        elif op_type == _OP_TYPE_INPUT and idx_dim == 1 and len(indices[0]) == 1:
            out_op0 = (out_op0 & ~(0xFF << 12)) | (_OP_TYPE_TEMP << 12)
            indices[0] = [temp_base + indices[0][0]]
        elif op_type == _OP_TYPE_OUTPUT and idx_dim == 1 and len(indices[0]) == 1 and indices[0][0] == 0:
            out_op0 = (out_op0 & ~(0xFF << 12)) | (_OP_TYPE_TEMP << 12)
            indices[0] = [out_temp_idx]

        res = [out_op0]
        if ext is not None:
            res.append(ext)
        for idx_toks in indices:
            res.extend(idx_toks)
        return res, p

    out_body: list[int] = []
    for s, e in spans:
        op0 = tokens[s]
        op = op0 & 0x7FF
        if op in _DCL_OPCODES or op == _OP_CUSTOMDATA:
            continue
        if op == _OP_RET:
            continue
        # Decode opcode + optional extended opcode tokens
        cur = s + 1
        new_instr = [op0]
        cur_ext = op0
        while cur_ext & (1 << 31):
            cur_ext = tokens[cur]
            new_instr.append(cur_ext)
            cur += 1
        while cur < e:
            remapped_op, cur = _remap_operand_stream(tokens, cur, e)
            new_instr.extend(remapped_op)
        # Recompute opcode length field in case widths changed
        new_instr[0] = (new_instr[0] & ~(0x7F << 24)) | ((len(new_instr) & 0x7F) << 24)
        out_body.extend(new_instr)

    max_temp = temp_base + 8 + helper_temps
    return out_body, max_temp


def _src_reg_xyz(op_type: int, reg_idx: int) -> list[int]:
    """2-dword SM5.0 source operand `rN.xyzx` / `cbN[M].xyzx` etc. (1D)."""
    # swizzle xyzw = 0xE4 (0,1,2,3 -> bits [0..1][2..3][4..5][6..7] = 0b11_10_01_00 = 0xE4)
    op0 = 2 | (1 << 2) | (0xE4 << 4) | (op_type << 12) | (1 << 20)
    return [op0, reg_idx]


def _src_cb_reg_xyz(cb_slot: int, cb_vec: int) -> list[int]:
    """3-dword SM5.0 source operand `cb{cb_slot}[{cb_vec}].xyzx`."""
    op0 = 2 | (1 << 2) | (0xE4 << 4) | (8 << 12) | (2 << 20)  # OP_TYPE_CONSTANT_BUFFER = 8, 2D
    return [op0, cb_slot, cb_vec]


def _src_reg_w_broadcast(op_type: int, reg_idx: int) -> list[int]:
    """2-dword SM5.0 source operand `rN.wwww`."""
    op0 = 2 | (1 << 2) | (0xFF << 4) | (op_type << 12) | (1 << 20)
    return [op0, reg_idx]


# ── Parameterized Latex HLSL Exit Shader ─────────────────────────────────────
@dataclass(frozen=True)
class LatexShaderParams:
    """Parameters baked into compiled native semi-transparent latex HLSL."""

    base_alpha_scale: float = 1.0
    edge_alpha: float = 0.90
    fresnel_power: float = 2.6
    fresnel_strength: float = 1.0
    specular_boost: float = 0.90
    specular_preserve: float = 0.92
    clearcoat_roughness: float = 0.10
    rim_boost: float = 0.05
    rim_power: float = 3.2
    double_sided: bool = True
    use_prereq_queues: bool = True

    def cache_key(self) -> tuple[Any, ...]:
        return (
            round(self.base_alpha_scale, 4),
            round(self.edge_alpha, 4),
            round(self.fresnel_power, 4),
            round(self.fresnel_strength, 4),
            round(self.specular_boost, 4),
            round(self.specular_preserve, 4),
            round(self.clearcoat_roughness, 4),
            round(self.rim_boost, 4),
            round(self.rim_power, 4),
            bool(self.double_sided),
            bool(self.use_prereq_queues),
        )


def _build_latex_exit_hlsl(params: LatexShaderParams, has_ndv_direct: bool = False) -> str:
    """Generate SM5.0 HLSL pixel-shader post-lit exit helper.

    Expected input semantics mapped via register remap before execution:
      v0.xyz = lit radiance (linear HDR in World/LOD, post-tonemap LDR in Thumb/UI if pre-scaled,
               actually ALWAYS passed in linear HDR before tonemap when has_tonemap=False, or raw HDR)
      v0.w   = base alpha sampled from texture [0..1]
      v1.xyz = surface world normal N (or if `has_ndv_direct`, `v1.x = saturate(abs(dot(N, V)))`)
      v2.xyz = world view direction V = cam_pos - world_pos (normalized inside shader)
      v3.xyz = key light direction L
      v4.xyz = key light radiance L_col
    Outputs:
      o0.xyz = premultiplied radiance (`lit * alpha_or_spec + clearcoat + rim`)
      o0.w   = effective edge-fresnel alpha
    """
    ndv_expr = (
        "saturate(v1.x)"
        if has_ndv_direct
        else "saturate(abs(dot(Nn, Vn)))"
    )
    coat_expr = (
        f"""
    float ndh = saturate(v1.x);
    float coat_ndl = saturate(v1.x);
    """
        if has_ndv_direct
        else f"""
    float3 L_len_sq = dot(v3.xyz, v3.xyz);
    float3 Ln = (L_len_sq.x > 1e-6) ? normalize(v3.xyz) : Vn;
    float3 H = normalize(Vn + Ln);
    float ndh = saturate(abs(dot(Nn, H)));
    float coat_ndl = saturate(abs(dot(Nn, Ln)));
    """
    )
    return f"""
struct PSIn {{
    float4 lit_alpha : TEXCOORD0;
    float3 n_or_ndv  : TEXCOORD1;
    float3 v_dir     : TEXCOORD2;
    float3 l_dir     : TEXCOORD3;
    float3 l_col     : TEXCOORD4;
}};

float4 main(
    float4 lit_alpha : TEXCOORD0,
    float3 v1 : TEXCOORD1,
    float3 v2 : TEXCOORD2,
    float3 v3 : TEXCOORD3,
    float3 v4 : TEXCOORD4
) : SV_TARGET {{
    float3 lit_color = max(lit_alpha.xyz, float3(0.0, 0.0, 0.0));
    float alpha_tex = saturate(lit_alpha.w);
    float hole_mask = saturate(alpha_tex * 16.0);

    float3 Nn = (dot(v1, v1) > 1e-6) ? normalize(v1) : float3(0.0, 0.0, 1.0);
    float3 Vn = (dot(v2, v2) > 1e-6) ? normalize(v2) : float3(0.0, 0.0, 1.0);
    float ndv = {ndv_expr};
    float one_m_ndv = saturate(1.0 - ndv);

    float f_edge = pow(one_m_ndv, {max(0.25, params.fresnel_power):.6f});
    float alpha_base = saturate(alpha_tex * {max(0.0, params.base_alpha_scale):.6f});
    float edge_a = saturate({max(0.0, min(1.0, params.edge_alpha)):.6f});
    float alpha_eff = lerp(alpha_base, max(alpha_base, edge_a), saturate(f_edge * {max(0.0, params.fresnel_strength):.6f}));
    alpha_eff *= hole_mask;

    float lum = dot(lit_color, float3(0.2126, 0.7152, 0.0722));
    {coat_expr}
    float r2 = max(0.012, {max(0.04, min(0.95, params.clearcoat_roughness)):.6f} * {max(0.04, min(0.95, params.clearcoat_roughness)):.6f});
    float a2 = r2 * r2;
    float d_den = ndh * ndh * (a2 - 1.0) + 1.0;
    float ggx_d = a2 / (3.14159265 * d_den * d_den + 1e-5);
    float coat_f = 0.04 + 0.96 * pow(saturate(1.0 - ndh), 5.0);
    float3 coat_spec = v4.xyz * (ggx_d * coat_f * coat_ndl * {max(0.0, params.specular_boost):.6f} * 0.22 * hole_mask);

    float rim_s = pow(one_m_ndv, {max(0.25, params.rim_power):.6f}) * {max(0.0, params.rim_boost):.6f} * (0.015 + 0.985 * clamp(lum, 0.0, 1.50)) * hole_mask;
    float spec_preserve = saturate((lum - 0.14) * 1.15) * {max(0.0, min(1.0, params.specular_preserve)):.6f};

    float3 out_rgb = lit_color * lerp(alpha_eff, 1.0, spec_preserve)
                   + coat_spec
                   + float3(rim_s, rim_s, rim_s);
    out_rgb *= hole_mask;
    out_rgb = clamp(out_rgb, float3(0.0, 0.0, 0.0), float3(65504.0, 65504.0, 65504.0));
    return float4(out_rgb, alpha_eff);
}}
"""


def _splice_world_or_lod_ps(dxbc: bytes, helper_dxbc: bytes, variant_kind: str) -> bytes:
    """Splice premultiplied HLSL latex exit into World (`W*`) or LOD (`LOD*`) PS DXBC.

    Original shader computes lit HDR PBR + alpha in `r1.xyzw` right before WBOIT output:
      World: `add r6.xyz, r48.xyzx, r38.xyzx` ... `min r1.xyzw, r1.xyzw, l(65504...)` -> WBOIT `exp` .. `ret`
             with `N = r39`, `V = r47` (`cb0[2].xyz - v3.xyz`), `L = cb2[0]`, `Lcol = cb3[0]`.
      LOD:   `add r5.xyz, r39.xyzx, r29.xyzx` ... `min r1.xyzw, r1.xyzw, l(65504...)` -> WBOIT `exp` .. `ret`
             with `N = r30`, `V = r38` (`cb0[2].xyz - v3.xyz`), `L = cb2[0]`, `Lcol = cb3[0]`.
    Replaces the WBOIT tail with helper instructions and single-RT `mov o0.xyzw, r{out}`.
    """
    chunks = parse_dxbc_chunks(dxbc)
    shex_idx = next((i for i, (c, _) in enumerate(chunks) if c in (b"SHEX", b"SHDR")), -1)
    if shex_idx < 0:
        raise ValueError("Missing SHEX/SHDR chunk")
    fourcc, shex = chunks[shex_idx]
    tokens = _decode_shex_tokens(shex)
    spans = _walk_sm5_instructions(tokens)

    dcl_temp_span = None
    orig_temps = 0
    cut_span_idx = None
    for idx, (s, e) in enumerate(spans):
        op = tokens[s] & 0x7FF
        if op == _OP_DCL_TEMPS:
            dcl_temp_span = (s, e)
            orig_temps = tokens[s + 1]
        # Cut right BEFORE `exp` (0x19) near tail (`idx > len(spans) - 45`), right after `min r1.xyzw`!
        if idx > len(spans) - 55 and op == 0x19:
            # Verify preceding instruction writes TEMP r1 (`min r1.xyzw` or `max r1.xyzw`)
            if idx > 0:
                ps, pe = spans[idx - 1]
                if (tokens[ps + 1] >> 12 & 0xFF) == _OP_TYPE_TEMP and tokens[ps + 2] == 1:
                    cut_span_idx = idx
                    break
    if dcl_temp_span is None or cut_span_idx is None:
        raise ValueError(f"Could not find WBOIT exit point in {variant_kind} shader")

    if variant_kind == "world":
        n_reg, v_reg = 39, 47
    elif variant_kind == "lod":
        n_reg, v_reg = 30, 38
    else:
        raise ValueError(f"Unknown world/lod kind: {variant_kind}")

    temp_base = orig_temps
    out_temp = temp_base + 5
    # Map helper body with scratch starting after `out_temp` (`temp_base + 8`)
    body_toks, max_temp = _remap_compiled_helper_body(helper_dxbc, temp_base, out_temp)

    # Preamble copying target registers into v0..v4 aliases (`r{temp_base + 0..4}`)
    preamble: list[int] = []
    preamble += _make_mov_instr(temp_base + 0, 0xF, _src_reg_xyz(_OP_TYPE_TEMP, 1))
    preamble += _make_mov_instr(temp_base + 1, 0xF, _src_reg_xyz(_OP_TYPE_TEMP, n_reg))
    preamble += _make_mov_instr(temp_base + 2, 0xF, _src_reg_xyz(_OP_TYPE_TEMP, v_reg))
    preamble += _make_mov_instr(temp_base + 3, 0xF, _src_cb_reg_xyz(2, 0))
    preamble += _make_mov_instr(temp_base + 4, 0xF, _src_cb_reg_xyz(3, 0))

    # Epilogue: output premultiplied RGBA to o0 (`ret` terminates shader)
    epilogue = _make_mov_out_from_temp(0, out_temp, mask=0xF) + [(_OP_RET | (1 << 24))]

    prefix_end = spans[cut_span_idx][0]
    new_tokens = list(tokens[:prefix_end])
    new_tokens[dcl_temp_span[0] + 1] = max_temp + 2
    new_tokens.extend(preamble)
    new_tokens.extend(body_toks)
    new_tokens.extend(epilogue)

    new_chunks = list(chunks)
    new_chunks[shex_idx] = (fourcc, _encode_shex_tokens(new_tokens))
    return rebuild_dxbc_chunks(new_chunks)


def _splice_thumb_or_ui_ps(dxbc: bytes, helper_dxbc: bytes, variant_kind: str) -> bytes:
    """Splice premultiplied HLSL latex exit into Thumbnail (`thumb`) or Armory (`ui`) PS DXBC.

    Thumb (`b=26..30, p=4`):
      Before `mad r1.xyz, cb1[0].xxxx, r0.xyzx, cb1[0].yyyy` -> `div_sat o0.xyz` -> `mov o0.w, r28.w` -> `ret`
      `r0.xyz` = lit HDR, `r28.w` = alpha, `r37` = N, `r38` = V, `cb0[6]` = key_L, `cb0[10]` = key_Lcol.
      Notice we compute premultiplied & coated HDR -> let original tonemap map `r0.xyz` to `o0.xyz`,
      AND wait: since `output_rt` is LDR, we instead run the latex formula on HDR -> store final alpha
      in `r{alpha_out}.w`, run tonemap on coated HDR `r0.xyz`, AND multiply `o0.xyz` by alpha preservation?
      Actually simpler: run helper BEFORE tonemap producing `lit_coated_hdr` (with clearcoat + rim added!),
      tonemap `r0.xyz` into `o0.xyz` via the exact game tonemap instructions, then blend `o0.xyz` cleanly by
      preserving coated highlight brightness while premultiplying dark diffuse -> write `o0.w = alpha_eff`!
    """
    asm_txt = disassemble_dxbc(dxbc)
    chunks = parse_dxbc_chunks(dxbc)
    shex_idx = next((i for i, (c, _) in enumerate(chunks) if c in (b"SHEX", b"SHDR")), -1)
    if shex_idx < 0:
        raise ValueError("Missing SHEX/SHDR chunk")
    fourcc, shex = chunks[shex_idx]
    tokens = _decode_shex_tokens(shex)
    spans = _walk_sm5_instructions(tokens)

    dcl_temp_span = None
    orig_temps = 0
    tonemap_idx = None
    ret_idx = None
    # Locate tonemap start (`div_sat o0.xyz` precedes `mov o0.w` / `sample ... t20` + `ret`)
    # In disassembled/opcode stream: look for `div_sat` (`0x16` + `_sat` bit) writing `o0` near end!
    div_sat_idx = None
    for idx, (s, e) in enumerate(spans):
        op = tokens[s] & 0x7FF
        if op == _OP_DCL_TEMPS:
            dcl_temp_span = (s, e)
            orig_temps = tokens[s + 1]
        if idx > len(spans) - 18 and op == 0x0E:  # div opcode = 0x0E (`div_sat` has bit 13)
            if (tokens[s + 1] >> 12 & 0xFF) == _OP_TYPE_OUTPUT and tokens[s + 2] == 0:
                div_sat_idx = idx
        if op == _OP_RET:
            ret_idx = idx

    if dcl_temp_span is None or div_sat_idx is None or ret_idx is None:
        raise ValueError(f"Could not find tonemap `div_sat` in {variant_kind} shader")

    # In both Thumb and UI, the 4 instructions BEFORE `div_sat o0.xyz` are the ACES/Filmic tonemap:
    #   mad r1.xyz, cbK[0].xxxx, r0.xyzx, cbK[0].yyyy
    #   mul r1.xyz, r0.xyzx, r1.xyzx
    #   mad r2.xyz, cbK[0].zzzz, r0.xyzx, cbK[0].wwww
    #   mad r0.xyz, r0.xyzx, r2.xyzx, cbK[1].xxxx
    tonemap_idx = div_sat_idx - 4
    if variant_kind == "thumb":
        # alpha is in r28.w, N = r37, V = r38, L = cb0[6], Lcol = cb0[10]
        # Before tonemap: capture alpha_eff -> r{alpha_save}.x, compute premult_coated HDR -> wait!
        alpha_op_tokens = _src_reg_w_broadcast(_OP_TYPE_TEMP, 28)
        n_src = _src_reg_xyz(_OP_TYPE_TEMP, 37)
        v_src = _src_reg_xyz(_OP_TYPE_TEMP, 38)
        l_src = _src_cb_reg_xyz(0, 6)
        lcol_src = _src_cb_reg_xyz(0, 10)
    elif variant_kind == "ui":
        # Look up `t20, s7` sample instruction after div_sat (`sample r27.x, v3.xyxx, t20, s7`)!
        # We run `sample` BEFORE our helper so alpha is ready, write helper output, then run tonemap!
        # In UI31..35 (`b=31..35`), `v2.xyz` is untouched world normal `N` and `cb1[4].xyz - v1.xyz`
        # is exact view vector `V` (earlier temporaries `r1`/`r2`/`r3`/`r13.z` are overwritten by lights).
        alpha_op_tokens = _src_reg_w_broadcast(_OP_TYPE_TEMP, 27)
        n_src = _src_reg_xyz(_OP_TYPE_INPUT, 2)
        v_src = None
        l_src = _src_cb_reg_xyz(1, 6)
        lcol_src = _src_cb_reg_xyz(1, 10)
    else:
        raise ValueError(f"Unknown thumb/ui kind: {variant_kind}")

    temp_base = orig_temps
    out_temp = temp_base + 5
    body_toks, max_temp = _remap_compiled_helper_body(helper_dxbc, temp_base, out_temp)

    # Also grab any sample instruction between div_sat and ret (UI's `sample r27.x, v3.xy, t20, s7`)
    # so it executes BEFORE helper reads r27.w/r27.x!
    ui_sample_toks: list[int] = []
    if variant_kind == "ui":
        for si in range(div_sat_idx + 1, ret_idx):
            s_i, e_i = spans[si]
            if (tokens[s_i] & 0x7FF) == 0x45:  # sample opcode
                ui_sample_toks.extend(tokens[s_i:e_i])
                # In UI sample puts alpha into r27.x; broadcast .xxxx instead of .wwww
                alpha_op_tokens = [2 | (1 << 2) | (0x00 << 4) | (_OP_TYPE_TEMP << 12) | (1 << 20), 27]
                break

    # In Thumb & UI, `r0.xyz` is input linear HDR before tonemap!
    # Copy r0.xyz into `r{temp_base+0}.xyz`, alpha into `r{temp_base+0}.w`:
    preamble: list[int] = []
    if ui_sample_toks:
        preamble.extend(ui_sample_toks)
    preamble += _make_mov_instr(temp_base + 0, 0x7, _src_reg_xyz(_OP_TYPE_TEMP, 0))
    preamble += _make_mov_instr(temp_base + 0, 0x8, alpha_op_tokens)
    preamble += _make_mov_instr(temp_base + 1, 0xF, n_src)
    if v_src is None:
        preamble += _make_sub_cb_minus_input_instr(temp_base + 2, 0x7, 1, 4, 1)
    else:
        preamble += _make_mov_instr(temp_base + 2, 0xF, v_src)
    preamble += _make_mov_instr(temp_base + 3, 0xF, l_src)
    preamble += _make_mov_instr(temp_base + 4, 0xF, lcol_src)

    # Copy `r{out_temp}.xyz` (which already contains premultiplied+coated HDR!) back into `r0.xyz` for tonemapping!
    # Wait: tonemap(premultiplied_hdr) keeps highlights bright while darkening diffuse cleanly into LDR output_rt!
    post_helper: list[int] = _make_mov_instr(0, 0x7, _src_reg_xyz(_OP_TYPE_TEMP, out_temp))

    # Preserve the 4 original tonemap instructions, then redirect `div_sat o0.xyz` -> `div_sat o0.xyz` + `mov o0.w, r{out_temp}.w` + `ret`
    tonemap_toks: list[int] = []
    for ti in range(tonemap_idx, div_sat_idx + 1):
        s_i, e_i = spans[ti]
        tonemap_toks.extend(tokens[s_i:e_i])

    # `mov_sat o0.w, r{out_temp}.wwww` (just `mov o0.w, r{out_temp}.w`)
    epilogue = _make_mov_out_from_temp(0, out_temp, mask=0x8) + [(_OP_RET | (1 << 24))]

    prefix_end = spans[tonemap_idx][0]
    new_tokens = list(tokens[:prefix_end])
    new_tokens[dcl_temp_span[0] + 1] = max_temp + 2
    new_tokens.extend(preamble)
    new_tokens.extend(body_toks)
    new_tokens.extend(post_helper)
    new_tokens.extend(tonemap_toks)
    new_tokens.extend(epilogue)

    new_chunks = list(chunks)
    new_chunks[shex_idx] = (fourcc, _encode_shex_tokens(new_tokens))
    return rebuild_dxbc_chunks(new_chunks)


_SPLICED_PS_CACHE: dict[tuple[bytes, str, tuple[Any, ...]], bytes] = {}


def splice_latex_ps(orig_dxbc: bytes, variant_kind: str, params: LatexShaderParams) -> bytes:
    """Compile parameterized latex HLSL once and splice into `orig_dxbc` (`world`/`lod`/`thumb`/`ui`).

    Validates the resulting DXBC against real D3D11 WARP `CreatePixelShader` when available.
    """
    ck = (orig_dxbc[:32], variant_kind, params.cache_key())
    cached = _SPLICED_PS_CACHE.get(ck)
    if cached is not None:
        return cached

    hlsl_src = _build_latex_exit_hlsl(params, has_ndv_direct=False)
    helper_dxbc = compile_hlsl(hlsl_src, entry="main", target="ps_5_0")

    if variant_kind in ("world", "lod"):
        out_dxbc = _splice_world_or_lod_ps(orig_dxbc, helper_dxbc, variant_kind)
    elif variant_kind in ("thumb", "ui"):
        out_dxbc = _splice_thumb_or_ui_ps(orig_dxbc, helper_dxbc, variant_kind)
    else:
        raise ValueError(f"Unsupported shader variant_kind: {variant_kind}")

    ok, msg = validate_pixel_shader_dxbc(out_dxbc)
    if not ok:
        raise RuntimeError(f"Spliced {variant_kind} pixel shader failed D3D11 WARP validation: {msg}")
    _SPLICED_PS_CACHE[ck] = out_dxbc
    return out_dxbc


# ── Stingray SJSON (`render_config` `0xee6b1ba7e22d71ed`) Codec ─────────────────
_SJSON_NIL = 0
_SJSON_BOOL = 1
_SJSON_INT = 2
_SJSON_FLOAT = 3
_SJSON_STR = 4
_SJSON_ARR = 5
_SJSON_DICT = 6


@dataclass(frozen=True)
class _SJsonInt:
    """Tagged integer wrapper distinguishing SJSON tag=2 ints from Python bools/floats."""
    value: int


@dataclass(frozen=True)
class _SJsonRaw:
    """Generic tag/data node fallback if unknown scalar."""
    tag: int
    data: int


def _cstr(buf: bytes, off: int) -> str:
    end = buf.index(0, off)
    return buf[off:end].decode("utf-8")


def decode_render_config_sjson(buf: bytes) -> Any:
    """Decode Stingray binary SJSON (`render_config` `0xee6b1ba7e22d71ed`) preserving exact node tags."""

    def _dec(tag: int, data: int) -> Any:
        if tag == _SJSON_NIL:
            return None
        if tag == _SJSON_BOOL:
            return bool(data)
        if tag == _SJSON_INT:
            return _SJsonInt(int(data))
        if tag == _SJSON_FLOAT:
            return struct.unpack("<f", struct.pack("<I", data))[0]
        if tag == _SJSON_STR:
            return _cstr(buf, data)
        if tag == _SJSON_ARR:
            etag, cnt = struct.unpack_from("<2I", buf, data)
            if etag == 0:
                return [
                    _dec(*struct.unpack_from("<2I", buf, data + 8 + i * 8))
                    for i in range(cnt)
                ]
            return [
                _dec(etag, struct.unpack_from("<I", buf, data + 8 + i * 4)[0])
                for i in range(cnt)
            ]
        if tag == _SJSON_DICT:
            cnt = struct.unpack_from("<I", buf, data)[0]
            out: dict[str, Any] = {}
            for i in range(cnt):
                k_off, t, d = struct.unpack_from("<3I", buf, data + 4 + i * 12)
                out[_cstr(buf, k_off)] = _dec(t, d)
            return out
        return _SJsonRaw(tag, data)

    r_tag, r_off = struct.unpack_from("<2I", buf, 0)
    return _dec(r_tag, r_off)


def _infer_sjson_tag(val: Any) -> int:
    if val is None:
        return _SJSON_NIL
    if isinstance(val, bool):
        return _SJSON_BOOL
    if isinstance(val, _SJsonInt):
        return _SJSON_INT
    if isinstance(val, int):
        return _SJSON_INT
    if isinstance(val, float):
        return _SJSON_FLOAT
    if isinstance(val, str):
        return _SJSON_STR
    if isinstance(val, list):
        return _SJSON_ARR
    if isinstance(val, dict):
        return _SJSON_DICT
    if isinstance(val, _SJsonRaw):
        return val.tag
    raise TypeError(f"Unsupported SJSON value type: {type(val)}")


def encode_render_config_sjson(tree: dict[str, Any]) -> bytes:
    """Encode Python tree back into 4-byte aligned Stingray binary SJSON."""
    out = bytearray(8)  # root (tag, off) filled at end
    str_pool: dict[str, int] = {}

    def _align4() -> None:
        rem = len(out) & 3
        if rem:
            out.extend(b"\x00" * (4 - rem))

    def _emit_str(s: str) -> int:
        if s in str_pool:
            return str_pool[s]
        _align4()
        off = len(out)
        out.extend(s.encode("utf-8") + b"\x00")
        _align4()
        str_pool[s] = off
        return off

    def _emit_val(val: Any) -> tuple[int, int]:
        if val is None:
            return (_SJSON_NIL, 0)
        if isinstance(val, bool):
            return (_SJSON_BOOL, 1 if val else 0)
        if isinstance(val, _SJsonInt):
            return (_SJSON_INT, val.value & 0xFFFFFFFF)
        if isinstance(val, int):
            return (_SJSON_INT, val & 0xFFFFFFFF)
        if isinstance(val, float):
            return (_SJSON_FLOAT, struct.unpack("<I", struct.pack("<f", val))[0])
        if isinstance(val, _SJsonRaw):
            return (val.tag, val.data)
        if isinstance(val, str):
            return (_SJSON_STR, _emit_str(val))
        if isinstance(val, list):
            if not val:
                _align4()
                off = len(out)
                out.extend(struct.pack("<2I", 0, 0))
                return (_SJSON_ARR, off)
            tags = {_infer_sjson_tag(x) for x in val}
            _align4()
            off = len(out)
            if len(tags) == 1:
                etag = next(iter(tags))
                # Pre-allocate array header + u32 slots so nested data follows sequentially
                out.extend(struct.pack("<2I", etag, len(val)))
                slots_off = len(out)
                out.extend(b"\x00" * (4 * len(val)))
                for i, elem in enumerate(val):
                    _, edata = _emit_val(elem)
                    struct.pack_into("<I", out, slots_off + i * 4, edata)
            else:
                out.extend(struct.pack("<2I", 0, len(val)))
                slots_off = len(out)
                out.extend(b"\x00" * (8 * len(val)))
                for i, elem in enumerate(val):
                    et, ed = _emit_val(elem)
                    struct.pack_into("<2I", out, slots_off + i * 8, et, ed)
            return (_SJSON_ARR, off)
        if isinstance(val, dict):
            _align4()
            off = len(out)
            out.extend(struct.pack("<I", len(val)))
            slots_off = len(out)
            out.extend(b"\x00" * (12 * len(val)))
            for i, (k, v) in enumerate(val.items()):
                k_off = _emit_str(str(k))
                vt, vd = _emit_val(v)
                struct.pack_into("<3I", out, slots_off + i * 12, k_off, vt, vd)
            return (_SJSON_DICT, off)
        raise TypeError(f"Unsupported SJSON value: {type(val)}")

    r_tag, r_off = _emit_val(tree)
    struct.pack_into("<2I", out, 0, r_tag, r_off)
    return bytes(out)


def _render_config_has_queue(node: Any, queue_name: str) -> bool:
    if isinstance(node, dict):
        if node.get("name") == queue_name:
            return True
        for key in ("pass", "fail"):
            branch = node.get(key)
            if isinstance(branch, list) and any(_render_config_has_queue(item, queue_name) for item in branch):
                return True
    return False


def patch_render_config_toc(raw_toc: bytes) -> bytes:
    """Insert single-RT back-to-front translucent queues into `render_config`:
      - `s2h_translucent_world` right after `hdr_screen_effects` in `default`
        (binding raw `depth_stencil_buffer` when TAA/FSR/DLSS/XeSS upscaling is active
        and checkerboarding is disabled so world depth testing matches opaque character passes)
      - `s2h_translucent_ui`    right after `ui_3d`              in `ui_3d`
      - `s2h_translucent_thumb` right after `thumbnail_ui_3d`    in `thumbnail_ui_3d`
    """
    tree = decode_render_config_sjson(raw_toc)
    lc = tree["layer_configs"]

    default_passes: list[Any] = lc["default"]
    if not any(_render_config_has_queue(p, QUEUE_WORLD_PREREQ) for p in default_passes):
        idx_hse = next(
            (i for i, p in enumerate(default_passes) if isinstance(p, dict) and p.get("name") == "hdr_screen_effects"),
            None,
        )
        if idx_hse is None:
            raise ValueError("Vanilla render_config missing default.hdr_screen_effects")
        # Clone `hdr_screen_effects` cleanly: it executes post-`checkerboard_resolve`
        # on `hdr0_fullres` and MUST NOT inherit pre-resolve `hdr_transparent`
        # `input_resources` (`linear_depth`, `dynamic_dof_lookup`, etc.), which cause
        # DXGI_ERROR_DEVICE_REMOVED at boot/shader initialization.
        world_pass_stable = dict(default_passes[idx_hse])
        world_pass_stable["name"] = QUEUE_WORLD_PREREQ
        world_pass_stable["profiling_scope"] = QUEUE_WORLD_PREREQ
        world_pass_stable["sort"] = "BACK_FRONT"

        # Under upscaling_method in (1..4) with checkerboarding disabled (standard PC DLSS/FSR/XeSS/TAA),
        # `stable_depth_buffer_fullres` is a separate SHADOW_MAP TAA-depth target rather than an alias
        # of `depth_stencil_buffer`; switch cleanly to `depth_stencil_buffer` so world geometry passes Z-test.
        world_pass_raw_depth = dict(world_pass_stable)
        world_pass_raw_depth["depth_stencil_target"] = "depth_stencil_buffer"

        world_branch = {
            "type": "static_branch",
            "render_settings_any": [
                {"upscaling_method": _SJsonInt(1)},
                {"upscaling_method": _SJsonInt(2)},
                {"upscaling_method": _SJsonInt(3)},
                {"upscaling_method": _SJsonInt(4)},
            ],
            "pass": [
                {
                    "type": "static_branch",
                    "render_settings": {"checkerboarding_enabled": True},
                    "pass": [world_pass_stable],
                    "fail": [world_pass_raw_depth],
                }
            ],
            "fail": [world_pass_stable],
        }
        default_passes.insert(idx_hse + 1, world_branch)

    for layer_key, base_name, custom_name in (
        ("ui_3d", "ui_3d", QUEUE_UI_PREREQ),
        ("thumbnail_ui_3d", "thumbnail_ui_3d", QUEUE_THUMB_PREREQ),
    ):
        passes: list[Any] = lc[layer_key]
        if not any(isinstance(p, dict) and p.get("name") == custom_name for p in passes):
            idx_base = next(
                (i for i, p in enumerate(passes) if isinstance(p, dict) and p.get("name") == base_name),
                None,
            )
            if idx_base is None:
                raise ValueError(f"Vanilla render_config missing {layer_key}.{base_name}")
            src_pass = dict(passes[idx_base])
            src_pass["name"] = custom_name
            src_pass["profiling_scope"] = custom_name
            src_pass["sort"] = "BACK_FRONT"
            passes.insert(idx_base + 1, src_pass)

    return encode_render_config_sjson(tree)


def _extract_vanilla_render_config(
    game_data_dir: Path,
    hd2mod_exe: Path | None,
    cache_dir: Path | None = None,
) -> bytes:
    """Load vanilla `render_config` `0xee6b1ba7e22d71ed` (cached after first extraction)."""
    if cache_dir is not None:
        cpath = cache_dir / "render_config_0xee6b1ba7e22d71ed.toc"
        if cpath.is_file() and cpath.stat().st_size > 1000:
            return cpath.read_bytes()

    if hd2mod_exe is None or not hd2mod_exe.is_file():
        raise FileNotFoundError("hd2mod.exe is required to extract vanilla render_config 0xee6b1ba7e22d71ed")
    with tempfile.TemporaryDirectory(prefix="s2h_rc_") as td:
        cmd = [
            str(hd2mod_exe),
            "gamedata",
            "extract",
            "asset",
            f"{TYPE_RENDER_CONFIG:016x}",
            f"{RENDER_CONFIG_FILE_ID:016x}",
            "--game-data",
            str(game_data_dir),
            "--output",
            td,
            "--overwrite",
            "--json",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"hd2mod gamedata extract failed for render_config: {proc.stderr or proc.stdout}")
        toc_file = Path(td) / f"render_config_0x{RENDER_CONFIG_FILE_ID:016x}.toc"
        if not toc_file.is_file():
            matches = list(Path(td).glob("*.toc"))
            if not matches:
                raise FileNotFoundError("Extracted render_config .toc not found")
            toc_file = matches[0]
        raw = toc_file.read_bytes()
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "render_config_0xee6b1ba7e22d71ed.toc").write_bytes(raw)
    return raw


def _find_clean_header_prefix(game_data_dir: Path) -> bytes:
    """Return a clean zeroed 72-byte Stingray `.patch_0` TOC header prefix."""
    del game_data_dir
    # Standalone single-asset patches (`ee6b1ba7e22d71ed.patch_0`) must NOT inherit
    # another archive's stream/gpu byte sizes or hashes in bytes [12..72].
    return struct.pack("<I", 0xF0000011) + b"\x00" * 68


def build_translucent_prerequisite_zip(
    output_zip: Path,
    game_data_dir: Path,
    hd2mod_exe: Path | None = None,
    cache_dir: Path | None = None,
    raw_render_config_toc: bytes | None = None,
    header_prefix: bytes | None = None,
) -> Path:
    """Create shared HD2ModManager prerequisite ZIP enabling 1-RT semi-transparent rendering."""
    raw_rc = raw_render_config_toc or _extract_vanilla_render_config(game_data_dir, hd2mod_exe, cache_dir=cache_dir)
    patched_rc = patch_render_config_toc(raw_rc)
    hdr = header_prefix if header_prefix is not None else _find_clean_header_prefix(game_data_dir)

    with tempfile.TemporaryDirectory(prefix="s2h_prereq_") as td:
        patch_dir = Path(td)
        p0 = patch_dir / f"{RENDER_CONFIG_FILE_ID:016x}.patch_0"
        write_patch_triad(
            p0,
            hdr,
            [
                PatchEntryPayload(
                    file_id=RENDER_CONFIG_FILE_ID,
                    type_id=TYPE_RENDER_CONFIG,
                    toc_data=patched_rc,
                    stream_data=b"",
                    gpu_data=b"",
                    unk1=0,
                    unk2=0,
                    unk3=0,
                    unk4=64,
                )
            ],
        )
        # Ensure empty .gpu_resources and .stream triad sidecars are present
        for suffix in (".gpu_resources", ".stream"):
            sidecar = patch_dir / f"{p0.name}{suffix}"
            if not sidecar.exists():
                sidecar.write_bytes(b"")
        manifest = {
            "Version": 1,
            "Guid": str(uuid.uuid5(uuid.NAMESPACE_DNS, "skyrim2hd2.prereq.translucent_render_config")),
            "Name": "[Prereq] SkyrimToHD2 Semi-Transparent Latex Renderer",
            "Description": (
                "Shared render_config (0xee6b1ba7e22d71ed) prerequisite adding single-RT "
                "hdr0_fullres + ui_3d + thumbnail_ui_3d back-to-front translucent queues."
            ),
        }
        output_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
            for f in sorted(patch_dir.iterdir()):
                if f.is_file():
                    zf.write(f, f.name)
    return output_zip


# ── Vanilla Carrier `0x26f45179d9fce2b7` Loader & GPU Stream Patcher ─────────
def load_carrier_material(
    game_data_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> tuple[bytes, bytes]:
    """Load vanilla Stingray transparent PBR carrier `0x26f45179d9fce2b7` `(toc, gpu)`."""
    if cache_dir is not None:
        tpath = cache_dir / f"material_0x{CARRIER_MATERIAL_FILE_ID:016x}.toc"
        gpath = cache_dir / f"material_0x{CARRIER_MATERIAL_FILE_ID:016x}.gpu_resources"
        if tpath.is_file() and gpath.is_file() and tpath.stat().st_size > 500 and gpath.stat().st_size > 10000:
            return tpath.read_bytes(), gpath.read_bytes()

    if game_data_dir is None:
        raise FileNotFoundError("game_data_dir required when carrier 0x26f45179d9fce2b7 is not cached")

    patches = sorted(game_data_dir.glob(f"{CARRIER_SOURCE_ARCHIVE}.patch_*"))
    # Prefer patch_55 first where carrier normally lives
    patches.sort(key=lambda p: (0 if p.name.endswith(".patch_55") else 1, p.name))
    for p in patches:
        if p.name.endswith((".gpu_resources", ".stream")):
            continue
        try:
            _hdr, _toff, entries = parse_patch_toc(p)
        except Exception:
            continue
        for e in entries:
            if e.file_id == CARRIER_MATERIAL_FILE_ID and e.type_id == TYPE_MATERIAL:
                if cache_dir is not None:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    (cache_dir / f"material_0x{CARRIER_MATERIAL_FILE_ID:016x}.toc").write_bytes(e.toc_data)
                    (cache_dir / f"material_0x{CARRIER_MATERIAL_FILE_ID:016x}.gpu_resources").write_bytes(e.gpu_data)
                return e.toc_data, e.gpu_data

    raise FileNotFoundError(
        f"Carrier material 0x{CARRIER_MATERIAL_FILE_ID:016x} not found in {game_data_dir}\\{CARRIER_SOURCE_ARCHIVE}.patch_*"
    )


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) // align * align


def _pad_to(buf: bytearray, align: int) -> None:
    rem = len(buf) % align
    if rem:
        buf.extend(b"\x00" * (align - rem))


@dataclass
class _ParsedStage:
    size: int
    name: int
    blob: bytes
    meta: list[bytes]


@dataclass
class _ParsedProgram:
    header: bytearray
    states: bytearray
    attrs: bytes
    samplers: list[bytes]
    stages: list[_ParsedStage]
    vertex: bytes


def _parse_and_verify_gpu_blocks(gpu: bytes) -> tuple[int, int, list[list[_ParsedProgram]], int]:
    """Parse Stingray `.gpu_resources` (`version == 179`) strictly by cursor & alignment.

    Returns `(prog_off, table_off, blocks, tail_end)`.
    Raises `ValueError` if any count, stage marker, DXBC length, or cursor alignment mismatches.
    """
    if len(gpu) < 48 or struct.unpack_from("<I", gpu, 0)[0] != 179:
        raise ValueError("Unsupported Stingray GPU material version (expected 179)")
    start = struct.unpack_from("<I", gpu, 20)[0]
    num_blocks = struct.unpack_from("<I", gpu, start + 8)[0]
    if not (0 < num_blocks <= 256):
        raise ValueError(f"Invalid GPU block count: {num_blocks}")

    table_off = _align_up(start + 96, 8)
    counts = [struct.unpack_from("<I", gpu, table_off + i * 16 + 8)[0] for i in range(num_blocks)]
    if any(n > 256 for n in counts):
        raise ValueError(f"Invalid GPU program count in block table: {counts}")

    pos = table_off + num_blocks * 16
    blocks: list[list[_ParsedProgram]] = []
    for bi, n_prog in enumerate(counts):
        pos = _align_up(pos, 8)
        hdrs_at = pos
        pos += n_prog * 544
        if pos > len(gpu):
            raise ValueError(f"GPU block {bi} headers out of bounds: {pos:#x} > {len(gpu):#x}")
        progs: list[_ParsedProgram] = []
        for pi in range(n_prog):
            hdr = bytearray(gpu[hdrs_at + pi * 544 : hdrs_at + (pi + 1) * 544])
            pos = _align_up(pos, 8)
            n_states = struct.unpack_from("<I", hdr, 8)[0]
            if n_states > 4096 or pos + n_states * 16 > len(gpu):
                raise ValueError(f"Invalid state table in block {bi} prog {pi}")
            states = bytearray(gpu[pos : pos + n_states * 16])
            pos += n_states * 16

            pos = _align_up(pos, 8)
            n_attrs = struct.unpack_from("<I", hdr, 24)[0]
            if n_attrs > 1024 or pos + n_attrs * 24 > len(gpu):
                raise ValueError(f"Invalid attr table in block {bi} prog {pi}")
            attrs = gpu[pos : pos + n_attrs * 24]
            pos += n_attrs * 24

            samplers: list[bytes] = []
            for ai in range(n_attrs):
                pos = _align_up(pos, 8)
                n_samp = struct.unpack_from("<I", attrs, ai * 24 + 8)[0]
                if n_samp > 1024 or pos + n_samp * 16 > len(gpu):
                    raise ValueError(f"Invalid sampler table in block {bi} prog {pi} attr {ai}")
                samplers.append(gpu[pos : pos + n_samp * 16])
                pos += n_samp * 16

            pos = _align_up(pos, 8)
            stages: list[_ParsedStage] = []
            for s in range(6):
                desc = 32 + s * 80
                st_sz, st_name = struct.unpack_from("<2I", hdr, desc + 8)
                if pos + st_sz > len(gpu):
                    raise ValueError(f"Stage {s} blob out of bounds in block {bi} prog {pi}: {pos + st_sz:#x}")
                blob = gpu[pos : pos + st_sz]
                pos = _align_up(pos + st_sz, 4)
                if pos + 4 > len(gpu) or struct.unpack_from("<I", gpu, pos)[0] != st_name:
                    raise ValueError(
                        f"GPU stage {s} trailer marker mismatch in block {bi} prog {pi} at {pos:#x}"
                    )
                pos = _align_up(pos + 4, 8)

                meta: list[bytes] = []
                counts4 = [struct.unpack_from("<I", hdr, desc + field)[0] for field in (24, 40, 56, 72)]
                for cnt, stride in zip(counts4, (16, 16, 16, 12)):
                    if cnt > 1024 or pos + cnt * stride > len(gpu):
                        raise ValueError(f"Stage {s} metadata out of bounds in block {bi} prog {pi}")
                    meta.append(gpu[pos : pos + cnt * stride])
                    pos = _align_up(pos + cnt * stride, 8)
                if st_sz:
                    if blob[:4] != b"DXBC" or struct.unpack_from("<I", blob, 24)[0] != st_sz:
                        raise ValueError(f"Invalid DXBC header/size in block {bi} prog {pi} stage {s}")
                stages.append(_ParsedStage(size=st_sz, name=st_name, blob=blob, meta=meta))

            n_vtx = struct.unpack_from("<I", hdr, 536)[0]
            if n_vtx > 1024 or pos + n_vtx * 20 > len(gpu):
                raise ValueError(f"Vertex input table out of bounds in block {bi} prog {pi}")
            vertex = gpu[pos : pos + n_vtx * 20]
            pos += n_vtx * 20
            progs.append(_ParsedProgram(header=hdr, states=states, attrs=attrs, samplers=samplers, stages=stages, vertex=vertex))
        blocks.append(progs)

    if len(gpu) - pos > 16 or any(gpu[pos:]):
        raise ValueError(f"Unparsed trailing non-zero GPU bytes at {pos:#x}..{len(gpu):#x}")
    return start, table_off, blocks, pos


def verify_gpu_program_layout(gpu: bytes) -> tuple[int, int]:
    """Verify full Stingray `.gpu_resources` cursor, stage markers, and DXBC lengths.

    Returns `(num_blocks, total_programs)`.
    """
    _start, _table_off, blocks, _tail = _parse_and_verify_gpu_blocks(gpu)
    return len(blocks), sum(len(b) for b in blocks)


def _variant_kind_for_block(block_idx: int, pass_idx: int) -> str | None:
    if 0 <= block_idx <= 3 and pass_idx == 0:
        return "lod"
    if 5 <= block_idx <= 24 and pass_idx == 0:
        return "world"
    if 26 <= block_idx <= 30 and pass_idx == 4:
        return "thumb"
    if 31 <= block_idx <= 35 and pass_idx == 4:
        return "ui"
    return None


def _isolate_carrier_gpu_identity(out: bytearray, prog_off: int, material_id: int) -> None:
    """Bind `_material_name` (`file_id >> 32`) and isolate technique IDs per material.

    Stingray requires `gpu+4 == gpu[base+4] == material_id >> 32`, and caches compiled
    techniques/pipelines by 32-bit technique ID across descriptors (`48 + 88*i`) and the
    condition routing table (`[base..prog_off]`). Leaving vanilla `0x26f45179` IDs causes
    custom materials to resolve to or be rejected against the vanilla carrier cache.
    """
    mat_name32 = (material_id >> 32) & 0xFFFFFFFF
    base = struct.unpack_from("<I", out, 28)[0]
    if base + 28 > prog_off:
        raise ValueError(f"Carrier GPU condition table header out of bounds: {base:#x} vs {prog_off:#x}")
    struct.pack_into("<I", out, 4, mat_name32)
    struct.pack_into("<I", out, base + 4, mat_name32)

    n_tech = struct.unpack_from("<I", out, 44)[0]
    if 48 + n_tech * 88 > prog_off:
        raise ValueError(f"Carrier GPU technique table out of bounds: n_tech={n_tech}, prog_off={prog_off:#x}")

    tech_remap: dict[int, int] = {}
    used_tids: set[int] = set()
    for i in range(n_tech):
        desc_off = 48 + i * 88
        old_tid = struct.unpack_from("<I", out, desc_off)[0]
        if old_tid not in tech_remap:
            cand = ((murmur64a(struct.pack("<QI", material_id, old_tid), 0) >> 32) & 0xFFFFFFFF) or 1
            while cand == old_tid or cand in used_tids:
                cand = ((cand + 1) & 0xFFFFFFFF) or 1
            used_tids.add(cand)
            tech_remap[old_tid] = cand
        struct.pack_into("<I", out, desc_off, tech_remap[old_tid])

    cond_count = struct.unpack_from("<I", out, base + 20)[0]
    at = (base + 28 + 7) & ~7
    pos = (at + cond_count * 24 + 7) & ~7
    if pos > prog_off:
        raise ValueError(f"Carrier GPU condition array out of bounds: {pos:#x} > {prog_off:#x}")
    for ci in range(cond_count):
        n_fields = struct.unpack_from("<I", out, at + ci * 24 + 16)[0]
        field_offs = [pos + j * 24 for j in range(n_fields)]
        pos += n_fields * 24
        if pos > prog_off:
            raise ValueError(f"Carrier GPU condition fields out of bounds at entry {ci}")
        pos += sum(struct.unpack_from("<I", out, p + 16)[0] for p in field_offs)
        if pos > prog_off:
            raise ValueError(f"Carrier GPU condition payload out of bounds at entry {ci}: {pos:#x} > {prog_off:#x}")
        for p in field_offs:
            old_tid = struct.unpack_from("<I", out, p)[0]
            if old_tid in tech_remap:
                struct.pack_into("<I", out, p, tech_remap[old_tid])


def patch_carrier_toc_and_gpu(
    carrier_toc: bytes,
    carrier_gpu: bytes,
    tex_ids: dict[int, int],
    params: LatexShaderParams,
    material_id: int | None = None,
) -> tuple[bytes, bytes]:
    """Patch `0x26f45179d9fce2b7` TOC texture slots + GPU pass queues, blend/depth states, and PS shaders.

    Rebuilds all GPU program blocks using Stingray's exact `align4`/`align8` cursor layout
    so modified DXBC payloads never misalign stage markers or subsequent block headers.

    `tex_ids` maps slot index (`0..5`) -> 64-bit HD2 texture `FileID`:
      - 0: Albedo (`0xe67ac0c7`)
      - 1: RMO (`0xfe1b13e1`)
      - 2: Normal/NAR (`0x6daf643a`)
      - 3: Emissive (`0xd9a8ed0b`)
      - 4: Aux/Detail (`0x89bbcec2`, optional)
      - 5: Alpha (`0x2738ffea`)
    """
    prog_off, table_off, blocks, _tail = _parse_and_verify_gpu_blocks(carrier_gpu)
    if len(blocks) < 36:
        raise ValueError(f"Expected >=36 shader block groups in carrier GPU, got {len(blocks)}")

    # 1. Re-route pass queue hashes in `gpu_prefix` (`m64hi`)
    w_q = QUEUE_WORLD_PREREQ if params.use_prereq_queues else QUEUE_WORLD_FALLBACK
    u_q = QUEUE_UI_PREREQ if params.use_prereq_queues else QUEUE_UI_FALLBACK
    t_q = QUEUE_THUMB_PREREQ if params.use_prereq_queues else QUEUE_THUMB_FALLBACK

    route_map = [
        (pass_hash32("hdr_transparent"), pass_hash32(w_q)),
        (pass_hash32("ui_3d_pre"), pass_hash32(u_q)),
        (pass_hash32("thumbnail_ui_3d_pre"), pass_hash32(t_q)),
    ]

    out = bytearray(carrier_gpu[: table_off + len(blocks) * 16])
    for old_h, new_h in route_map:
        old_b = struct.pack("<I", old_h)
        new_b = struct.pack("<I", new_h)
        idx = 48
        while idx <= prog_off - 4:
            hit = out.find(old_b, idx, prog_off)
            if hit < 0:
                break
            if (hit & 3) == 0:
                out[hit : hit + 4] = new_b
            idx = hit + 4

    # 2. Patch states + PS DXBCs per target program and re-emit with exact alignment

    desired_states = {
        1: 1 if params.double_sided else 3,  # D3D11 CullMode: 1=NONE, 3=BACK (state 10 is DepthEnable!)
        10: 1,   # DepthEnable = TRUE
        11: 0,   # DepthWriteMask = ZERO
        13: 0,   # StencilEnable = FALSE (disable WBOIT GBuffer 0x78 EQUAL stencil for single-RT)
        14: 255, # StencilReadMask = 0xFF
        15: 255, # StencilWriteMask = 0xFF
        18: 1,   # FrontFace.StencilFunc = NEVER (matches vanilla single-RT UI3D/Thumb)
        24: 1,   # Single-RT pass flag (matches UI3D/Thumb, clears WBOIT 0)
        29: 0,   # IndependentBlendEnable = FALSE (single-RT)
        30: 1,   # RT0.BlendEnable = TRUE
        31: 0,   # RT1.BlendEnable = FALSE (disable WBOIT RT1)
        32: 0,   # RT2.BlendEnable = FALSE (disable WBOIT RT2)
        38: 2,   # RT0.SrcBlend = ONE (premultiplied!)
        46: 6,   # RT0.DestBlend = INV_SRC_ALPHA
        54: 1,   # RT0.BlendOp = ADD
        70: 2,   # RT0.SrcBlendAlpha = ONE
        78: 6,   # RT0.DestBlendAlpha = INV_SRC_ALPHA
        86: 1,   # RT0.BlendOpAlpha = ADD
        94: 15,  # WriteMask = RGBA
    }

    if material_id is not None:
        _isolate_carrier_gpu_identity(out, prog_off, material_id)

    for bi, block in enumerate(blocks):
        _pad_to(out, 8)
        hdrs_at = len(out)
        for prog in block:
            out.extend(prog.header)

        for pi, prog in enumerate(block):
            hdr_at = hdrs_at + pi * 544
            target_kind = _variant_kind_for_block(bi, pi)
            if target_kind is not None:
                n_states = struct.unpack_from("<I", prog.header, 8)[0]
                for si in range(n_states):
                    so = si * 16
                    sk, _sv = struct.unpack_from("<2q", prog.states, so)
                    if sk in desired_states:
                        struct.pack_into("<q", prog.states, so + 8, desired_states[sk])

            _pad_to(out, 8)
            out.extend(prog.states)
            _pad_to(out, 8)
            out.extend(prog.attrs)
            for samp in prog.samplers:
                _pad_to(out, 8)
                out.extend(samp)
            _pad_to(out, 8)

            for st_idx, st in enumerate(prog.stages):
                blob = st.blob
                st_name = st.name
                if st_idx == 4 and target_kind is not None and blob:
                    blob = splice_latex_ps(blob, target_kind, params)
                    st_name = ((murmur64a(blob, 0) >> 32) & 0xFFFFFFFF) or 1
                    struct.pack_into("<2I", out, hdr_at + 32 + st_idx * 80 + 8, len(blob), st_name)
                out.extend(blob)
                _pad_to(out, 4)
                out.extend(struct.pack("<I", st_name))
                _pad_to(out, 8)
                for meta_bytes in st.meta:
                    out.extend(meta_bytes)
                    _pad_to(out, 8)

            out.extend(prog.vertex)

    _pad_to(out, 8)
    # Keep 8-byte trailing alignment matching vanilla Stingray buffer sizing rules
    struct.pack_into("<I", out, 8, len(out) - 8)
    struct.pack_into("<I", out, 24, len(out) - prog_off - 8)
    new_gpu = bytes(out)
    verify_gpu_program_layout(new_gpu)

    # 3. Patch carrier Material TOC:
    #    - Scalar block (`cb8`, 528B): neutralize `cb8[17].yzw` red tint -> `(1, 1, 1)` and enable normal maps `cb8[31].x = 1.0`.
    #    - Texture slots: resolve `usage_hash` table at `toc+136` (12 entries -> `tex_ids_off = 136 + 12*4 = 184`)
    #      so slots `0..5` write to `[184..224]` instead of corrupting blood/wound slots `6..11` at `[232..272]`.
    slot_usage_hashes = {
        0: 0xE67AC0C7,  # Albedo (`__tex_ultra_albedo` / `__tex_albedo_emissive`)
        1: 0xFE1B13E1,  # RMO (`__tex_ultra_rmo` / `__tex_illuminate_data`)
        2: 0x6DAF643A,  # Normal (`__tex_ultra_nsv` / `__tex_nar`)
        3: 0xD9A8ED0B,  # Emissive (`__tex_ultra_multicolor`)
        4: 0x89BBCEC2,  # Cutout (`__tex_lens_cutout_texture`)
        5: 0x2738FFEA,  # Alpha (`__tex_ultra_alpha`)
    }
    new_toc = bytearray(carrier_toc)
    if len(new_toc) >= 0x80:
        cb_len = struct.unpack_from("<I", new_toc, 0x78)[0]
        if cb_len == 528 and len(new_toc) >= cb_len:
            cb_off = len(new_toc) - cb_len
            struct.pack_into("<3f", new_toc, cb_off + 17 * 16 + 4, 1.0, 1.0, 1.0)
            struct.pack_into("<f", new_toc, cb_off + 31 * 16, 1.0)

    tex_cnt = struct.unpack_from("<I", new_toc, 64)[0] if len(new_toc) >= 136 else 0
    if tex_cnt > 0 and 136 + tex_cnt * 12 <= len(new_toc):
        usages = struct.unpack_from(f"<{tex_cnt}I", new_toc, 136)
        tex_ids_off = 136 + tex_cnt * 4
        usage_to_idx = {u: idx for idx, u in enumerate(usages)}
        for slot_idx, tex_fid in tex_ids.items():
            if slot_idx not in slot_usage_hashes:
                raise ValueError(f"Texture slot index out of range 0..5: {slot_idx}")
            uhash = slot_usage_hashes[slot_idx]
            if uhash not in usage_to_idx:
                raise ValueError(f"Carrier TOC missing texture usage hash 0x{uhash:08x} for slot {slot_idx}")
            struct.pack_into("<Q", new_toc, tex_ids_off + usage_to_idx[uhash] * 8, tex_fid)
    else:
        for slot_idx, tex_fid in tex_ids.items():
            if not (0 <= slot_idx <= 5):
                raise ValueError(f"Texture slot index out of range 0..5: {slot_idx}")
            struct.pack_into("<Q", new_toc, 184 + slot_idx * 8, tex_fid)
    struct.pack_into("<I", new_toc, 16, len(new_gpu))

    return bytes(new_toc), new_gpu
