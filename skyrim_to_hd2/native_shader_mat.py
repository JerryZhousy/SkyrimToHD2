"""Clean-room native Stingray material & SM5.0 HLSL->DXBC pixel shader compiler for HD2.

Compiles true continuous semi-transparent / translucent latex materials natively on
Helldivers 2 using vanilla multi-pass material carrier `0x26f45179d9fce2b7`
(`World` + `Thumbnail` + `Armory UI`), `d3dcompiler_47.dll` (`ps_5_0`), premultiplied
alpha blending (`ONE / INV_SRC_ALPHA`, depth-write OFF), and optional `render_config`
(`0xee6b1ba7e22d71ed`) 1-RT full-res back-to-front transparent queue insertion.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import tempfile
import uuid
import zipfile
from collections import Counter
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
OPAQUE_EMISSIVE_CARRIER_FILE_ID = 0x8798DA02F15CEB89
OPAQUE_EMISSIVE_CARRIER_ARCHIVE = "9ba626afa44a3aa3"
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
    if not hasattr(ctypes, "WinDLL"):
        raise RuntimeError("d3dcompiler_47.dll is unavailable on non-Windows hosts")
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
    if not hasattr(ctypes, "WinDLL"):
        raise RuntimeError("d3d11.dll is unavailable on non-Windows hosts")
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


def _src_reg_swizzle(
    op_type: int,
    reg_idx: int,
    s0: int = 0,
    s1: int = 1,
    s2: int = 2,
    s3: int = 3,
) -> list[int]:
    """2-dword SM5.0 source operand `rN.<s0><s1><s2><s3>` (component ids: x=0, y=1, z=2, w=3)."""
    swz = (s0 & 3) | ((s1 & 3) << 2) | ((s2 & 3) << 4) | ((s3 & 3) << 6)
    op0 = 2 | (1 << 2) | (swz << 4) | (op_type << 12) | (1 << 20)
    return [op0, reg_idx]


def _src_cb_reg_w(cb_slot: int, cb_vec: int) -> list[int]:
    """3-dword SM5.0 source operand `cb{cb_slot}[{cb_vec}].wwww`."""
    op0 = 2 | (1 << 2) | (0xFF << 4) | (8 << 12) | (2 << 20)
    return [op0, cb_slot, cb_vec]


def _imm_tokens(values: tuple[float, ...]) -> list[int]:
    """SM5.0 IMM32 operand tokens: 1-component scalar (`0x4001`) or 4-component vector (`0x4002`)."""
    vals = list(values)[:4] or [0.0]
    if len(vals) == 1:
        op0 = 1 | (_OP_TYPE_IMM32 << 12)
        return [op0, struct.unpack("<I", struct.pack("<f", float(vals[0])))[0]]
    op0 = 2 | (_OP_TYPE_IMM32 << 12)
    packed = [struct.unpack("<I", struct.pack("<f", float(v)))[0] for v in vals]
    while len(packed) < 4:
        packed.append(0)
    return [op0] + packed


def _find_sample_span(
    tokens: list[int],
    spans: list[tuple[int, int]],
    res_reg: int,
) -> tuple[int, int] | None:
    """Locate a `sample`/`sample_l` instruction reading resource register `res_reg`.

    Prefers an instruction whose destination write-mask covers all of `.xyz` so the sampled
    emissive texel is a full RGB triple rather than a single-channel auxiliary fetch.
    """
    fallback: tuple[int, int] | None = None
    for s, e in spans:
        if (tokens[s] & 0x7FF) != 0x45:  # D3D11_SB_OPCODE_SAMPLE
            continue
        dwords = tokens[s:e]
        hit = False
        for k in range(len(dwords) - 1):
            if ((dwords[k] >> 12) & 0xFF) == 7 and dwords[k + 1] == res_reg:  # RESOURCE operand
                hit = True
                break
        if not hit:
            continue
        if fallback is None:
            fallback = (s, e)
        for k in range(1, len(dwords) - 1):
            if (
                ((dwords[k] >> 12) & 0xFF) == _OP_TYPE_TEMP
                and ((dwords[k] >> 20) & 0x3) == 1
                and ((dwords[k] >> 4) & 0xF) == 0x7
            ):
                return (s, e)
    return fallback


def _retarget_sample_dst(dwords: list[int], new_temp: int) -> list[int]:
    """Copy a sampled instruction, redirecting its TEMP destination to `new_temp` (`.xyz`)."""
    out = list(dwords)
    for k in range(1, len(out) - 1):
        if ((out[k] >> 12) & 0xFF) == _OP_TYPE_TEMP and ((out[k] >> 20) & 0x3) == 1:
            out[k] = (out[k] & ~(0xF << 4)) | (0x7 << 4)  # force `.xyz` write mask
            out[k + 1] = new_temp
            return out
    return out


# Carrier register layouts already verified in-game for the emissive slot-3 texture
# (`__tex_ultra_multicolor`, usage hash `0xd9a8ed0b`) and UV0:
#   latex `0x26f45179d9fce2b7`: World `t20/s9` + `v7.xy` + `cb0[43].w`;
#                               LOD   `t19/s8` + `v7.xy` + `cb0[43].w`;
#                               UI31  `t19/s8` + `v3.xy` + `cb0[43].w`;
#                               Thumb has no `global_viewport` (`CB0[36]`) -> static peak `t = 0`.
#   opaque `0x8798da02f15ceb89`: gbuffer_emissive `t16/s3` + `v3.xy` + `cb0[43].w`;
#                                ui_3d/thumbnail `t19/s7` + `v3.xy` + `cb0[43].w`.
_LATEX_ANIM_BINDINGS: dict[str, tuple[int | None, int | None, bool]] = {
    "world": (20, 7, True),
    "lod": (19, 7, True),
    "ui": (19, 3, True),
    "thumb": (None, None, False),
}
_OPAQUE_ANIM_BINDINGS: dict[str, tuple[int | None, int | None, bool]] = {
    "world": (16, 3, True),
    "ui": (19, 3, True),
    "thumb": (19, 3, False),
}


def _extract_sample_uv_input_reg(dwords: list[int]) -> int | None:
    """Return the `INPUT` register index (`vN`) used as UV coordinate in a `sample` instruction."""
    if not dwords:
        return None
    cur = 1
    cur_ext = dwords[0]
    while (cur_ext & (1 << 31)) and cur < len(dwords):
        cur_ext = dwords[cur]
        cur += 1
    # Check operands after skipping extended opcode tokens; coordinate is the first `INPUT` source.
    while cur < len(dwords):
        op0 = dwords[cur]
        op_type = (op0 >> 12) & 0xFF
        idx_dim = (op0 >> 20) & 0x3
        sel_mode = (op0 >> 2) & 0x3
        if op_type == _OP_TYPE_INPUT and idx_dim == 1 and sel_mode == 1:
            idx_pos = cur + 2 if (op0 & (1 << 31)) else cur + 1
            if idx_pos < len(dwords):
                return int(dwords[idx_pos])
            return None
        cur += 1
    return None


def _make_anim_inputs_instr(
    tokens: list[int],
    spans: list[tuple[int, int]],
    variant_kind: str,
    temp_base: int,
    family: str = "latex",
) -> list[int]:
    """Fill the helper's extra `em_rgb` (v5) and `uv_time` (v6) input aliases.

    The emissive texel is fetched by cloning the carrier's own `sample` instruction (so the exact
    resource/sampler pair, LOD controls and swizzles stay byte-identical) and only retargeting its
    destination temp. When present, the UV input register (`vN`) is also read directly from that
    cloned `sample` instruction because carrier permutations remap UV0 (e.g. `0x26f45179` uses
    `v7` in most world/LOD blocks but `v5` in `b=1, 3, 9, 14, 19, 24`). Variants without a bound
    emissive texture or without `global_viewport` fall back to `l(1, 1, 1)` / `t = 0.0`, which
    yields the static brightest wave crest.
    """
    table = _OPAQUE_ANIM_BINDINGS if family == "opaque" else _LATEX_ANIM_BINDINGS
    if variant_kind not in table:
        raise ValueError(f"Unknown anim carrier variant: {variant_kind}")
    em_res, uv_reg, has_time = table[variant_kind]

    out: list[int] = []
    span = _find_sample_span(tokens, spans, em_res) if em_res is not None else None
    if span is not None:
        sample_dwords = tokens[span[0] : span[1]]
        out += _retarget_sample_dst(sample_dwords, temp_base + 5)
        detected_uv = _extract_sample_uv_input_reg(sample_dwords)
        if detected_uv is not None:
            uv_reg = detected_uv
    else:
        out += _make_mov_instr(temp_base + 5, 0x7, _imm_tokens((1.0, 1.0, 1.0)))
    if uv_reg is not None:
        out += _make_mov_instr(temp_base + 6, 0x3, _src_reg_swizzle(_OP_TYPE_INPUT, uv_reg, 0, 1, 0, 0))
        if has_time:
            out += _make_mov_instr(temp_base + 6, 0x4, _src_cb_reg_w(0, 43))
        else:
            out += _make_mov_instr(temp_base + 6, 0x4, _imm_tokens((0.0,)))
    else:
        out += _make_mov_instr(temp_base + 6, 0xF, _imm_tokens((0.0, 0.0, 0.0, 0.0)))
    return out


# ── Realtime Emissive Animation (breathing pulse + flowing wave + scanline/flicker/rainbow) ──
_EMISSIVE_ANIM_MODES = ("none", "pulse", "wave", "pulse_wave", "scanline", "flicker", "rainbow")


@dataclass(frozen=True)
class EmissiveAnimParams:
    """Parameters baked into the realtime self-emissive animation HLSL.

    The waveform is evaluated per-pixel from `global_viewport.time` (`cb0[43].w`) and the
    interpolated UV0, so the effect runs entirely on the GPU with zero CPU per-frame cost.
    Thumbnail/static cards pass `t = 0.0`, which lands exactly on the brightest wave crest.
    """

    mode: str = "pulse_wave"
    pulse_speed: float = 2.2  # rad/s breathing frequency
    pulse_min: float = 0.28  # Breathing floor as a fraction of full emissive [0..1]
    wave_speed: float = 0.75  # cycles/s flowing wave speed
    wave_freq: float = 4.5  # Spatial ripple frequency along `wave_dir`
    wave_dir: tuple[float, float] = (0.25, 1.0)  # UV-space wave direction
    wave_strength: float = 0.65  # Flowing wave blend strength [0..1]
    emissive_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)  # Multiplied into the sampled emissive texel
    emissive_intensity: float = 0.0  # Additive HDR scale (0.0 keeps the carrier's own emissive untouched)
    has_emissive_tex: bool = True  # False -> treat the emissive texel as `l(1, 1, 1)`
    cutout_threshold: float = 0.0  # > 0 discards alpha below this threshold (sharp decal silhouette)
    toc_intensity: float | None = None  # Written into the TOC `0x02f6dc5b` variable; None reuses `emissive_intensity`

    def normalized_mode(self) -> str:
        mode = str(self.mode or "none").strip().lower()
        return mode if mode in _EMISSIVE_ANIM_MODES else "pulse_wave"

    def animated(self) -> bool:
        return self.normalized_mode() != "none"

    def cache_key(self) -> tuple[Any, ...]:
        return (
            self.normalized_mode(),
            round(float(self.pulse_speed), 4),
            round(float(self.pulse_min), 4),
            round(float(self.wave_speed), 4),
            round(float(self.wave_freq), 4),
            round(float(self.wave_dir[0]), 4) if len(self.wave_dir) > 0 else 0.25,
            round(float(self.wave_dir[1]), 4) if len(self.wave_dir) > 1 else 1.0,
            round(float(self.wave_strength), 4),
            tuple(round(float(c), 4) for c in self.emissive_rgb),
            round(float(self.emissive_intensity), 4),
            bool(self.has_emissive_tex),
            round(float(self.cutout_threshold), 4),
        )


def _build_anim_mod_hlsl_expr(
    anim: EmissiveAnimParams,
    t_expr: str = "t",
    uv_expr: str = "uv",
) -> str:
    """Generate the SM5.0 HLSL multiplier expression for one emissive animation mode.

    `pulse`      : pure radial breathing (`breath * 1.15`)
    `wave`       : flowing UV ripple (`lerp(pulse_min, 1.35, band)`)
    `pulse_wave` : breathing carrier modulated by the flowing ripple
    `scanline`   : sharp scrolling holographic energy scanline bands
    `flicker`    : multi-harmonic cyberpunk neon flicker
    `rainbow`    : scalar envelope (use `_build_anim_rgb_hlsl_expr` for full RGB chromatic cycling)
    """
    mode = anim.normalized_mode()
    if mode == "none":
        return "1.0"
    pmin = max(0.0, min(1.0, float(anim.pulse_min)))
    pulse_speed = max(1e-4, float(anim.pulse_speed))
    wave_speed = max(1e-4, float(anim.wave_speed))
    wave_freq = max(0.0, float(anim.wave_freq))
    strength = max(0.0, min(1.0, float(anim.wave_strength)))
    dir_x = float(anim.wave_dir[0]) if len(anim.wave_dir) > 0 else 0.25
    dir_y = float(anim.wave_dir[1]) if len(anim.wave_dir) > 1 else 1.0

    breath = f"lerp({pmin:.6f}, 1.0, 0.5 + 0.5 * sin({t_expr} * {pulse_speed:.6f}))"
    if mode == "pulse":
        return f"({breath} * 1.15)"
    phase = (
        f"(dot({uv_expr}, float2({dir_x:.6f}, {dir_y:.6f})) * {wave_freq:.6f}"
        f" - {t_expr} * {wave_speed:.6f} * 6.2831853)"
    )
    if mode == "scanline":
        sharp = f"pow(0.5 + 0.5 * sin({phase} * 3.0), 6.0)"
        return f"lerp({pmin:.6f}, 1.45, {sharp})"
    if mode == "flicker":
        jitter = (
            f"saturate(0.58 + 0.24 * sin({t_expr} * {pulse_speed * 2.7:.6f})"
            f" + 0.22 * sin({t_expr} * {pulse_speed * 8.3:.6f} + {phase} * 0.5)"
            f" * cos({t_expr} * {pulse_speed * 5.1:.6f}))"
        )
        return f"lerp({pmin:.6f}, 1.38, {jitter})"
    band = f"pow(0.5 + 0.5 * cos({phase}), 3.0)"
    if mode in ("wave", "rainbow"):
        return f"lerp({pmin:.6f}, 1.35, {band})"
    return f"({breath} * lerp(0.70, 1.45, {band} * {strength:.6f}))"


def _build_anim_rgb_hlsl_expr(
    anim: EmissiveAnimParams,
    t_expr: str = "t",
    uv_expr: str = "uv",
) -> tuple[str, bool]:
    """Return `(hlsl_expr, is_vec3)` for emissive animation modulation.

    Scalar modes return `(scalar_expr, False)` so existing modes keep identical HLSL;
    `rainbow` returns a `float3` RGB phase-cycling expression `(vec3_expr, True)`.
    """
    mode = anim.normalized_mode()
    if mode != "rainbow":
        return _build_anim_mod_hlsl_expr(anim, t_expr=t_expr, uv_expr=uv_expr), False
    pmin = max(0.0, min(1.0, float(anim.pulse_min)))
    wave_speed = max(1e-4, float(anim.wave_speed))
    wave_freq = max(0.0, float(anim.wave_freq))
    dir_x = float(anim.wave_dir[0]) if len(anim.wave_dir) > 0 else 0.25
    dir_y = float(anim.wave_dir[1]) if len(anim.wave_dir) > 1 else 1.0
    phase = (
        f"(dot({uv_expr}, float2({dir_x:.6f}, {dir_y:.6f})) * {wave_freq:.6f}"
        f" - {t_expr} * {wave_speed:.6f} * 6.2831853)"
    )
    rgb = f"(0.5 + 0.5 * cos({phase} + float3(0.0, 2.094395, 4.188790)))"
    return f"lerp(float3({pmin:.6f}, {pmin:.6f}, {pmin:.6f}), float3(1.35, 1.35, 1.35), {rgb})", True


# ── Parameterized Translucent / Special HLSL Exit Shader ─────────────────────
@dataclass(frozen=True)
class LatexShaderParams:
    """Parameters baked into compiled native semi-transparent / special HLSL shaders.

    Supports glossy latex/PVC, sheer microfiber stockings/silk/lace, thin-film iridescent
    laser PVC, crystal/glass, and holographic scanline surfaces on carrier `0x26f45179d9fce2b7`.
    All newly added optical parameters default to inert values so legacy calls stay byte-identical.
    """

    base_alpha_scale: float = 1.0
    edge_alpha: float = 0.94
    fresnel_power: float = 2.6
    fresnel_strength: float = 1.0
    specular_boost: float = 0.90
    specular_preserve: float = 0.85
    clearcoat_roughness: float = 0.10
    rim_boost: float = 0.03
    rim_power: float = 3.2
    double_sided: bool = True
    use_prereq_queues: bool = True
    # Realtime emissive animation (None keeps the legacy pure-latex behaviour byte-for-byte).
    emissive_anim: EmissiveAnimParams | None = None
    # > 0 turns the material into a depth-writing cutout decal (back lettering / tech decals):
    # alpha below the threshold is discarded and every surviving pixel becomes fully opaque.
    cutout_alpha_threshold: float = 0.0
    # Thin-film interference (iridescent laser PVC / aurora sheer / prismatic crystal)
    iridescence_strength: float = 0.0
    iridescence_thickness: float = 1.6
    iridescence_shift: float = 0.0
    # Tinted grazing rim & microfiber velvet/nylon scatter (stockings, silk, velvet, crystal)
    sheen_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    velvet_scatter: float = 0.0
    # Colored optical transmission tint multiplier on lit radiance (stained crystal / jelly PVC)
    transmission_tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    # Holographic scrolling scanlines along UV0.y (uses `cb0[43].w` time when density > 0)
    scanline_density: float = 0.0
    scanline_speed: float = 0.0
    scanline_contrast: float = 0.55
    # Optional effective alpha clamp range
    alpha_min: float = 0.0
    alpha_max: float = 1.0
    # Opaque/Cutout Z-write mode (disables alpha blending and enables depth writes on 0x26f45179)
    opaque_mode: bool = False
    # Anime lilToon shading extensions (adapted from hd2-material-workshop / lilToon, AGPL-3.0)
    toon_strength: float = 0.0
    toon_shadow_border: float = 0.5
    toon_shadow_blur: float = 0.1
    toon_shadow_color: tuple[float, float, float] = (0.82, 0.76, 0.85)
    toon_shadow2_strength: float = 0.0
    toon_shadow2_border: float = 0.35
    toon_shadow2_blur: float = 0.15
    toon_shadow2_color: tuple[float, float, float] = (0.68, 0.62, 0.74)
    toon_as_unlit: float = 0.0
    toon_rim_shade_strength: float = 0.0
    toon_rim_shade_border: float = 0.5
    toon_rim_shade_blur: float = 0.3
    toon_rim_shade_color: tuple[float, float, float] = (0.75, 0.70, 0.80)
    toon_backlight_strength: float = 0.0
    toon_backlight_border: float = 0.35
    toon_backlight_color: tuple[float, float, float] = (1.0, 0.96, 0.92)
    toon_rim_strength: float = 0.0
    toon_rim_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    toon_rim_border: float = 0.85
    toon_rim_blur: float = 0.25
    toon_rim_fresnel_power: float = 3.0
    toon_rim_dir_strength: float = 0.5
    toon_matcap_strength: float = 0.0
    toon_matcap_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    toon_matcap_blend_mode: int = 1  # 0=replace, 1=add, 2=screen, 3=multiply
    toon_matcap_power: float = 10.0
    camera_cull_distance_m: float = 0.0  # > 0 discards world/LOD pixels closer than this distance (meters) from camera

    def wants_anim_inputs(self) -> bool:
        """True when the compiled helper needs the `em_rgb` + `uv_time` extra inputs."""
        if float(self.cutout_alpha_threshold) > 0.0:
            return True
        if float(self.scanline_density) > 0.0:
            return True
        if self.emissive_anim is not None:
            if self.emissive_anim.animated():
                return True
            if float(self.emissive_anim.emissive_intensity) > 0.0 and self.emissive_anim.has_emissive_tex:
                return True
        return False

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
            self.emissive_anim.cache_key() if self.emissive_anim is not None else None,
            round(float(self.cutout_alpha_threshold), 4),
            round(float(self.iridescence_strength), 4),
            round(float(self.iridescence_thickness), 4),
            round(float(self.iridescence_shift), 4),
            tuple(round(float(c), 4) for c in self.sheen_color),
            round(float(self.velvet_scatter), 4),
            tuple(round(float(c), 4) for c in self.transmission_tint),
            round(float(self.scanline_density), 4),
            round(float(self.scanline_speed), 4),
            round(float(self.scanline_contrast), 4),
            round(float(self.alpha_min), 4),
            round(float(self.alpha_max), 4),
            bool(self.opaque_mode),
            round(float(self.toon_strength), 4),
            round(float(self.toon_shadow_border), 4),
            round(float(self.toon_shadow_blur), 4),
            tuple(round(float(c), 4) for c in self.toon_shadow_color),
            round(float(self.toon_shadow2_strength), 4),
            round(float(self.toon_shadow2_border), 4),
            round(float(self.toon_shadow2_blur), 4),
            tuple(round(float(c), 4) for c in self.toon_shadow2_color),
            round(float(self.toon_as_unlit), 4),
            round(float(self.toon_rim_shade_strength), 4),
            round(float(self.toon_rim_shade_border), 4),
            round(float(self.toon_rim_shade_blur), 4),
            tuple(round(float(c), 4) for c in self.toon_rim_shade_color),
            round(float(self.toon_backlight_strength), 4),
            round(float(self.toon_backlight_border), 4),
            tuple(round(float(c), 4) for c in self.toon_backlight_color),
            round(float(self.toon_rim_strength), 4),
            tuple(round(float(c), 4) for c in self.toon_rim_color),
            round(float(self.toon_rim_border), 4),
            round(float(self.toon_rim_blur), 4),
            round(float(self.toon_rim_fresnel_power), 4),
            round(float(self.toon_rim_dir_strength), 4),
            round(float(self.toon_matcap_strength), 4),
            tuple(round(float(c), 4) for c in self.toon_matcap_color),
            int(self.toon_matcap_blend_mode),
            round(float(self.toon_matcap_power), 4),
            round(max(0.0, float(self.camera_cull_distance_m)), 4),
        )


def _is_unit_rgb(rgb: tuple[float, float, float]) -> bool:
    return (
        len(rgb) >= 3
        and abs(float(rgb[0]) - 1.0) < 1e-4
        and abs(float(rgb[1]) - 1.0) < 1e-4
        and abs(float(rgb[2]) - 1.0) < 1e-4
    )


def _build_latex_exit_hlsl(
    params: LatexShaderParams,
    has_ndv_direct: bool = False,
    *,
    allow_camera_cull: bool = False,
) -> str:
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
      o0.xyz = premultiplied radiance (`lit * alpha_or_spec + clearcoat + rim [+ velvet + irid + em]`)
      o0.w   = effective edge-fresnel alpha

    When `params.wants_anim_inputs()` is true two extra inputs are appended (filled by the
    splice preamble from the carrier's already-declared registers):
      v5.xyz = emissive texel sampled from texture slot 3 (`__tex_ultra_multicolor`, t20/t19)
      v6.xyz = (UV0.xy, global_viewport.time, 0)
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

    want_anim = params.wants_anim_inputs()
    cutout = max(0.0, min(1.0, float(params.cutout_alpha_threshold)))
    opaque_mode = bool(params.opaque_mode)
    toon_str = max(0.0, min(1.0, float(params.toon_strength)))
    anim = params.emissive_anim
    irid_str = max(0.0, float(params.iridescence_strength))
    irid_thick = max(0.05, float(params.iridescence_thickness))
    irid_shift = float(params.iridescence_shift)
    velvet_sc = max(0.0, float(params.velvet_scatter))
    sl_dens = max(0.0, float(params.scanline_density))
    sl_speed = float(params.scanline_speed)
    sl_contrast = max(0.0, min(0.95, float(params.scanline_contrast)))
    a_min = max(0.0, min(1.0, float(params.alpha_min)))
    a_max = max(a_min, min(1.0, float(params.alpha_max)))

    extra_params = (
        ",\n    float3 em_rgb : TEXCOORD5,\n    float3 uv_t   : TEXCOORD6"
        if want_anim
        else ""
    )
    # `clip()` compiles to a branchless `discard_nz`, which `_remap_compiled_helper_body` can remap
    # (opcode 0x0D is not a declaration opcode and its TEMP operand is rewritten like any other).
    cutout_clip = f"    clip(alpha_tex - {cutout:.6f});\n" if cutout > 0.0 else ""
    cam_cull_m = max(0.0, float(params.camera_cull_distance_m)) if allow_camera_cull else 0.0
    cam_cull_clip = (
        f"    clip(dot(v2, v2) - {cam_cull_m * cam_cull_m:.6f});\n"
        if cam_cull_m > 0.0
        else ""
    )

    tint_stmt = ""
    if not _is_unit_rgb(params.transmission_tint):
        tr, tg, tb = (float(params.transmission_tint[0]), float(params.transmission_tint[1]), float(params.transmission_tint[2]))
        tint_stmt = f"    lit_color *= float3({tr:.6f}, {tg:.6f}, {tb:.6f});\n"

    alpha_clamp_stmt = ""
    if not opaque_mode and cutout <= 0.0 and (a_min > 1e-5 or a_max < 1.0 - 1e-5):
        alpha_clamp_stmt = f"    alpha_eff = clamp(alpha_eff, {a_min:.6f}, {a_max:.6f}) * hole_mask;\n"

    em_block = ""
    em_add = ""
    em_alpha_lift = ""
    em_active = anim is not None and (anim.animated() or float(anim.emissive_intensity) > 0.0)
    if em_active:
        assert anim is not None
        mod_expr, is_vec3 = _build_anim_rgb_hlsl_expr(anim, t_expr="atime", uv_expr="auv")
        em_src = "em_rgb" if (anim.has_emissive_tex and want_anim) else "float3(1.0, 1.0, 1.0)"
        er, eg, eb = (float(anim.emissive_rgb[0]), float(anim.emissive_rgb[1]), float(anim.emissive_rgb[2]))
        ei = max(0.0, float(anim.emissive_intensity))
        mod_decl = f"    float3 anim_mod = {mod_expr};\n" if is_vec3 else f"    float anim_mod = {mod_expr};\n"
        uv_t_decl = (
            f"\n    float2 auv = uv_t.xy;\n    float atime = uv_t.z;\n"
            if want_anim
            else "\n    float2 auv = float2(0.0, 0.0);\n    float atime = 0.0;\n"
        )
        em_block = (
            f"{uv_t_decl}"
            f"{mod_decl}"
            f"    float3 em_glow = {em_src} * float3({er:.6f}, {eg:.6f}, {eb:.6f})"
            f" * {ei:.6f} * anim_mod * hole_mask;\n"
        )
        # Premultiplied additive glow; never attenuated by the translucent `base_alpha`.
        em_add = "                   + em_glow\n"
        if cutout <= 0.0 and not opaque_mode:
            em_alpha_lift = (
                "    alpha_eff = max(alpha_eff, saturate(max(em_glow.x, max(em_glow.y, em_glow.z)) * 0.85));\n"
            )

    cutout_alpha = "    alpha_eff = 1.0;\n" if (cutout > 0.0 or opaque_mode) else ""
    hole_expr = "1.0" if opaque_mode else "saturate(alpha_tex * 16.0)"

    sr, sg, sb = (float(params.sheen_color[0]), float(params.sheen_color[1]), float(params.sheen_color[2]))
    rim_term = (
        f"float3({sr:.6f}, {sg:.6f}, {sb:.6f}) * rim_s"
        if not _is_unit_rgb(params.sheen_color)
        else "float3(rim_s, rim_s, rim_s)"
    )

    velvet_block = ""
    velvet_add = ""
    if velvet_sc > 1e-5:
        velvet_block = (
            f"    float3 velvet_col = float3({sr:.6f}, {sg:.6f}, {sb:.6f})"
            f" * (pow(one_m_ndv, 1.800000) * {velvet_sc:.6f}"
            f" * (0.20 + 0.80 * saturate(ndh)) * (0.18 + 0.82 * v4.xyz) * hole_mask);\n"
        )
        velvet_add = "                   + velvet_col\n"

    irid_block = ""
    irid_add = ""
    if irid_str > 1e-5:
        irid_block = (
            f"    float irid_phase = 6.2831853 * ({irid_thick:.6f} * one_m_ndv + {irid_shift:.6f});\n"
            f"    float3 irid_rgb = 0.5 + 0.5 * cos(irid_phase + float3(0.0, 2.094395, 4.188790));\n"
            f"    float irid_w = (0.18 + 0.82 * f_edge) * (0.35 + 0.65 * coat_ndl) * {irid_str:.6f} * hole_mask;\n"
            f"    float3 irid_col = irid_rgb * (0.22 + 0.78 * v4.xyz) * irid_w;\n"
        )
        irid_add = "                   + irid_col\n"

    toon_block = ""
    toon_add = ""
    toon_post = ""
    if toon_str > 1e-5:
        sh1_r, sh1_g, sh1_b = (float(c) for c in params.toon_shadow_color)
        sh1_min = max(0.0, min(1.0, float(params.toon_shadow_border) - float(params.toon_shadow_blur) * 0.5))
        sh1_max = max(sh1_min + 1e-4, min(1.0, float(params.toon_shadow_border) + float(params.toon_shadow_blur) * 0.5))
        sh2_str = max(0.0, min(1.0, float(params.toon_shadow2_strength)))
        sh2_r, sh2_g, sh2_b = (float(c) for c in params.toon_shadow2_color)
        sh2_min = max(0.0, min(1.0, float(params.toon_shadow2_border) - float(params.toon_shadow2_blur) * 0.5))
        sh2_max = max(sh2_min + 1e-4, min(1.0, float(params.toon_shadow2_border) + float(params.toon_shadow2_blur) * 0.5))
        as_unlit = max(0.0, min(1.0, float(params.toon_as_unlit)))

        if has_ndv_direct:
            t_ndl_code = "    float t_ndl = saturate(v1.x * 0.5 + 0.5);\n    float t_bl_cos = one_m_ndv;\n"
        else:
            flip_code = (
                "    float3 Nn_toon = (dot(Nn, Vn) < 0.0) ? -Nn : Nn;\n"
                if params.double_sided
                else "    float3 Nn_toon = Nn;\n"
            )
            t_ndl_code = (
                f"{flip_code}"
                f"    float t_ndl = saturate(dot(Nn_toon, Ln) * 0.5 + 0.5);\n"
                f"    float t_bl_cos = saturate(dot(Ln, -Vn) * 0.5 + 0.5);\n"
            )

        sh2_code = ""
        if sh2_str > 1e-5:
            sh2_code = (
                f"    float t_w2 = smoothstep({sh2_min:.6f}, {sh2_max:.6f}, t_ndl);\n"
                f"    lit_toon = lerp(lit_toon, lerp(lit_toon * float3({sh2_r:.6f}, {sh2_g:.6f}, {sh2_b:.6f}), lit_toon, t_w2), {sh2_str:.6f});\n"
            )

        rs_str = max(0.0, min(1.0, float(params.toon_rim_shade_strength)))
        rs_code = ""
        if rs_str > 1e-5:
            rs_r, rs_g, rs_b = (float(c) for c in params.toon_rim_shade_color)
            rs_min = max(0.0, min(1.0, float(params.toon_rim_shade_border) - float(params.toon_rim_shade_blur) * 0.5))
            rs_max = max(rs_min + 1e-4, min(1.0, float(params.toon_rim_shade_border) + float(params.toon_rim_shade_blur) * 0.5))
            rs_code = (
                f"    float t_rsw = smoothstep({rs_min:.6f}, {rs_max:.6f}, ndv);\n"
                f"    lit_toon *= lerp(float3({rs_r:.6f}, {rs_g:.6f}, {rs_b:.6f}), float3(1.0, 1.0, 1.0), lerp(1.0, t_rsw, {rs_str:.6f}));\n"
            )

        unlit_code = ""
        if as_unlit > 1e-5:
            unlit_code = (
                f"    lit_toon = max(lit_toon, lit_color * {0.35 + 0.65 * as_unlit:.6f} + float3(0.035, 0.035, 0.04) * {as_unlit:.6f});\n"
            )

        bl_str = max(0.0, min(2.0, float(params.toon_backlight_strength)))
        bl_code = ""
        bl_add_var = False
        if bl_str > 1e-5:
            bl_r, bl_g, bl_b = (float(c) for c in params.toon_backlight_color)
            bl_b_min = max(0.0, min(1.0, float(params.toon_backlight_border) - 0.18))
            bl_b_max = max(bl_b_min + 1e-4, min(1.0, float(params.toon_backlight_border) + 0.18))
            bl_code = (
                f"    float t_blw = smoothstep({bl_b_min:.6f}, {bl_b_max:.6f}, t_bl_cos) * one_m_ndv;\n"
                f"    float3 toon_bl = float3({bl_r:.6f}, {bl_g:.6f}, {bl_b:.6f}) * (v4.xyz * (t_blw * {bl_str:.6f} * 0.65 * hole_mask));\n"
            )
            bl_add_var = True

        rm_str = max(0.0, min(2.0, float(params.toon_rim_strength)))
        rm_code = ""
        rm_add_var = False
        if rm_str > 1e-5:
            rm_r, rm_g, rm_b = (float(c) for c in params.toon_rim_color)
            rm_min = max(0.0, min(1.0, float(params.toon_rim_border) - float(params.toon_rim_blur) * 0.5))
            rm_max = max(rm_min + 1e-4, min(1.0, float(params.toon_rim_border) + float(params.toon_rim_blur) * 0.5))
            rm_pow = max(0.25, float(params.toon_rim_fresnel_power))
            rm_dstr = max(0.0, min(1.0, float(params.toon_rim_dir_strength)))
            rm_code = (
                f"    float t_rf = pow(one_m_ndv, {rm_pow:.6f}) * ({1.0 - rm_dstr:.6f} + {rm_dstr:.6f} * t_ndl);\n"
                f"    float t_rw = smoothstep({rm_min:.6f}, {rm_max:.6f}, t_rf);\n"
                f"    float3 toon_rm = float3({rm_r:.6f}, {rm_g:.6f}, {rm_b:.6f}) * (t_rw * {rm_str:.6f} * 0.45 * (0.25 + 0.75 * saturate(lum)) * hole_mask);\n"
            )
            rm_add_var = True

        mc_str = max(0.0, min(2.0, float(params.toon_matcap_strength)))
        mc_code = ""
        if mc_str > 1e-5:
            mc_r, mc_g, mc_b = (float(c) for c in params.toon_matcap_color)
            mc_pow = max(1.0, float(params.toon_matcap_power))
            mc_mode = int(params.toon_matcap_blend_mode)
            mc_base = (
                f"    float t_mcv = pow(saturate(ndh), {mc_pow:.6f}) * (0.35 + 0.65 * ndv) * hole_mask;\n"
                f"    float3 toon_mc = float3({mc_r:.6f}, {mc_g:.6f}, {mc_b:.6f}) * (t_mcv * {mc_str:.6f} * (0.30 + 0.70 * saturate(lum)));\n"
            )
            if mc_mode == 0:
                toon_post = f"{mc_base}    out_rgb = lerp(out_rgb, toon_mc, saturate({mc_str:.6f} * t_mcv));\n"
            elif mc_mode == 2:
                toon_post = f"{mc_base}    out_rgb = 1.0 - (1.0 - saturate(out_rgb)) * (1.0 - saturate(toon_mc));\n"
            elif mc_mode == 3:
                toon_post = f"{mc_base}    out_rgb *= lerp(float3(1.0, 1.0, 1.0), float3({mc_r:.6f}, {mc_g:.6f}, {mc_b:.6f}), saturate({mc_str:.6f} * t_mcv));\n"
            else:
                mc_code = mc_base
                toon_add += "                   + toon_mc\n"

        if bl_add_var:
            toon_add = "                   + toon_bl\n" + toon_add
        if rm_add_var:
            toon_add = "                   + toon_rm\n" + toon_add

        toon_block = (
            f"{t_ndl_code}"
            f"    float t_w1 = smoothstep({sh1_min:.6f}, {sh1_max:.6f}, t_ndl);\n"
            f"    float3 lit_toon = lerp(lit_color * float3({sh1_r:.6f}, {sh1_g:.6f}, {sh1_b:.6f}), lit_color, t_w1);\n"
            f"{sh2_code}{rs_code}{unlit_code}"
            f"    lit_color = lerp(lit_color, lit_toon, {toon_str:.6f});\n"
            f"{bl_code}{rm_code}{mc_code}"
        )

    scanline_block = ""
    if sl_dens > 1e-5:
        scanline_block = (
            f"    float sl_wave = 0.5 + 0.5 * sin(6.2831853 * (uv_t.y * {sl_dens:.6f} - uv_t.z * {sl_speed:.6f}));\n"
            f"    float sl_mod = lerp({1.0 - sl_contrast:.6f}, 1.0, sl_wave);\n"
            f"    out_rgb *= sl_mod;\n"
            f"    alpha_eff *= lerp(0.65, 1.0, sl_mod);\n"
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
    float3 v4 : TEXCOORD4{extra_params}
) : SV_TARGET {{
    float3 lit_color = max(lit_alpha.xyz, float3(0.0, 0.0, 0.0));
{tint_stmt}    float alpha_tex = saturate(lit_alpha.w);
    float hole_mask = {hole_expr};
{cam_cull_clip}{cutout_clip}
    float3 Nn = (dot(v1, v1) > 1e-6) ? normalize(v1) : float3(0.0, 0.0, 1.0);
    float3 Vn = (dot(v2, v2) > 1e-6) ? normalize(v2) : float3(0.0, 0.0, 1.0);
    float ndv = {ndv_expr};
    float one_m_ndv = saturate(1.0 - ndv);

    float f_edge = pow(one_m_ndv, {max(0.25, params.fresnel_power):.6f});
    float alpha_base = saturate(alpha_tex * {max(0.0, params.base_alpha_scale):.6f});
    float edge_a = saturate({max(0.0, min(1.0, params.edge_alpha)):.6f});
    float alpha_eff = lerp(alpha_base, max(alpha_base, edge_a), saturate(f_edge * {max(0.0, params.fresnel_strength):.6f}));
    alpha_eff *= hole_mask;
{alpha_clamp_stmt}{cutout_alpha}{em_block}{em_alpha_lift}
    float lum = dot(lit_color, float3(0.2126, 0.7152, 0.0722));
    {coat_expr}
    float r2 = max(0.012, {max(0.04, min(0.95, params.clearcoat_roughness)):.6f} * {max(0.04, min(0.95, params.clearcoat_roughness)):.6f});
    float a2 = r2 * r2;
    float d_den = ndh * ndh * (a2 - 1.0) + 1.0;
    float ggx_d = a2 / (3.14159265 * d_den * d_den + 1e-5);
    float coat_f = 0.04 + 0.96 * pow(saturate(1.0 - ndh), 5.0);
    float3 coat_spec = v4.xyz * (ggx_d * coat_f * coat_ndl * {max(0.0, params.specular_boost):.6f} * 0.22 * hole_mask);

    float rim_s = pow(one_m_ndv, {max(0.25, params.rim_power):.6f}) * {max(0.0, params.rim_boost):.6f} * (0.015 + 0.985 * clamp(lum, 0.0, 1.50)) * hole_mask;
    float spec_preserve = saturate((lum - 0.38) * 1.35) * {max(0.0, min(1.0, params.specular_preserve)):.6f};
{toon_block}{velvet_block}{irid_block}
    float3 out_rgb = lit_color * lerp(alpha_eff, 1.0, spec_preserve)
                   + coat_spec
                   + {rim_term}
{toon_add}{velvet_add}{irid_add}{em_add}                   ;
{toon_post}{scanline_block}    out_rgb *= hole_mask;
    out_rgb = clamp(out_rgb, float3(0.0, 0.0, 0.0), float3(65504.0, 65504.0, 65504.0));
    return float4(out_rgb, alpha_eff);
}}
"""


def _splice_world_or_lod_ps(
    dxbc: bytes,
    helper_dxbc: bytes,
    variant_kind: str,
    params: LatexShaderParams | None = None,
) -> bytes:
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
    want_anim = bool(params is not None and params.wants_anim_inputs())
    # Inputs occupy `temp_base + 0..6` (v0..v6) when animation is compiled in, so the helper
    # output temp must move above them; scratch always starts at `temp_base + 8`.
    out_temp = temp_base + 7 if want_anim else temp_base + 5
    # Map helper body with scratch starting after `out_temp` (`temp_base + 8`)
    body_toks, max_temp = _remap_compiled_helper_body(helper_dxbc, temp_base, out_temp)

    # Preamble copying target registers into v0..v4 aliases (`r{temp_base + 0..4}`)
    preamble: list[int] = []
    preamble += _make_mov_instr(temp_base + 0, 0xF, _src_reg_xyz(_OP_TYPE_TEMP, 1))
    preamble += _make_mov_instr(temp_base + 1, 0xF, _src_reg_xyz(_OP_TYPE_TEMP, n_reg))
    preamble += _make_mov_instr(temp_base + 2, 0xF, _src_reg_xyz(_OP_TYPE_TEMP, v_reg))
    preamble += _make_mov_instr(temp_base + 3, 0xF, _src_cb_reg_xyz(2, 0))
    preamble += _make_mov_instr(temp_base + 4, 0xF, _src_cb_reg_xyz(3, 0))
    if want_anim:
        preamble += _make_anim_inputs_instr(tokens, spans, variant_kind, temp_base, "latex")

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


def _splice_thumb_or_ui_ps(
    dxbc: bytes,
    helper_dxbc: bytes,
    variant_kind: str,
    params: LatexShaderParams | None = None,
) -> bytes:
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
    want_anim = bool(params is not None and params.wants_anim_inputs())
    out_temp = temp_base + 7 if want_anim else temp_base + 5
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
    preamble += _make_mov_instr(temp_base + 1, 0x7 if variant_kind == "ui" else 0xF, n_src)
    if v_src is None:
        preamble += _make_sub_cb_minus_input_instr(temp_base + 2, 0x7, 1, 4, 1)
    else:
        preamble += _make_mov_instr(temp_base + 2, 0xF, v_src)
    preamble += _make_mov_instr(temp_base + 3, 0xF, l_src)
    preamble += _make_mov_instr(temp_base + 4, 0xF, lcol_src)
    if want_anim:
        preamble += _make_anim_inputs_instr(tokens, spans, variant_kind, temp_base, "latex")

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

    hlsl_src = _build_latex_exit_hlsl(
        params,
        has_ndv_direct=False,
        allow_camera_cull=(variant_kind in ("world", "lod")),
    )
    helper_dxbc = compile_hlsl(hlsl_src, entry="main", target="ps_5_0")

    if variant_kind in ("world", "lod"):
        out_dxbc = _splice_world_or_lod_ps(orig_dxbc, helper_dxbc, variant_kind, params)
    elif variant_kind in ("thumb", "ui"):
        out_dxbc = _splice_thumb_or_ui_ps(orig_dxbc, helper_dxbc, variant_kind, params)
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
            # `etag == 0` is the heterogeneous (tag, data) pair marker; a homogeneous array
            # of NIL (tag 0) values must therefore use the pair layout too.
            if len(tags) == 1 and next(iter(tags)) != _SJSON_NIL:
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


def _collect_named_entries(node: Any, counter: Counter) -> None:
    """Count every `name` field in a decoded `render_config` tree (passes hide inside branches)."""
    if isinstance(node, dict):
        name = node.get("name")
        if isinstance(name, str):
            counter[name] += 1
        for value in node.values():
            _collect_named_entries(value, counter)
    elif isinstance(node, list):
        for value in node:
            _collect_named_entries(value, counter)


def validate_patched_render_config(raw_vanilla: bytes, patched: bytes) -> None:
    """Assert the patched `render_config` is a strict superset of the vanilla tree.

    A game patch that reshapes `render_config` (new passes such as `wind_canopy_mask`, new input
    resources such as `weather_shelter_volume`) silently breaks a prerequisite ZIP built from an
    older tree: the whole TOC is replaced, so every vanilla addition disappears and the game falls
    back to wrong UI/particle state (the 2026-12-08 Arrowhead UI + particle rework made rendering
    presets scale the HUD by 400%). Refuse to ship such a package instead of corrupting the game.
    """
    vanilla = decode_render_config_sjson(raw_vanilla)
    result = decode_render_config_sjson(patched)
    if not isinstance(vanilla, dict) or not isinstance(result, dict):
        raise ValueError("render_config root is not a dictionary")

    missing_sections = sorted(set(vanilla) - set(result))
    if missing_sections:
        raise ValueError(f"patched render_config dropped root sections: {missing_sections}")

    vanilla_layers = set(vanilla.get("layer_configs") or {})
    patched_layers = set(result.get("layer_configs") or {})
    missing_layers = sorted(vanilla_layers - patched_layers)
    if missing_layers:
        raise ValueError(f"patched render_config dropped layers: {missing_layers}")

    vanilla_names: Counter = Counter()
    patched_names: Counter = Counter()
    _collect_named_entries(vanilla, vanilla_names)
    _collect_named_entries(result, patched_names)
    lost = sorted(name for name, count in vanilla_names.items() if patched_names[name] < count)
    if lost:
        raise ValueError(f"patched render_config dropped vanilla passes: {lost}")

    for queue in (QUEUE_WORLD_PREREQ, QUEUE_UI_PREREQ, QUEUE_THUMB_PREREQ):
        if not patched_names[queue]:
            raise ValueError(f"patched render_config missing inserted queue {queue}")


HD2_STEAM_APP_ID = 553850
_RENDER_CONFIG_CACHE_STEM = f"render_config_0x{RENDER_CONFIG_FILE_ID:016x}"


def _render_config_cache_paths(cache_dir: Path) -> tuple[Path, Path]:
    return (
        cache_dir / f"{_RENDER_CONFIG_CACHE_STEM}.toc",
        cache_dir / f"{_RENDER_CONFIG_CACHE_STEM}.meta.json",
    )


def _read_render_config_cache_meta(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def game_build_fingerprint(game_data_dir: Path) -> dict[str, Any]:
    """Fingerprint the installed HD2 build so cached vanilla assets can be invalidated.

    The primary signal is Steam's `appmanifest_553850.acf` (`buildid`): a game patch rewrites it,
    while HD2ModManager imports only add `*.patch_*` files to `data/` and never touch it. When the
    manifest is unavailable, fall back to the newest mtime among the game's base archives (mod
    patch files are excluded so installing a mod does not look like a game update).
    """
    root = Path(game_data_dir)
    manifest: Path | None = None
    for parent in (root, *list(root.parents)[:4]):
        for candidate in (
            parent / "steamapps" / f"appmanifest_{HD2_STEAM_APP_ID}.acf",
            parent / f"appmanifest_{HD2_STEAM_APP_ID}.acf",
        ):
            if candidate.is_file():
                manifest = candidate
                break
        if manifest is not None:
            break

    info: dict[str, Any] = {}
    if manifest is not None:
        try:
            text = manifest.read_text("utf-8", errors="ignore")
        except OSError:
            text = ""
        build_id = re.search(r'"buildid"\s+"(\d+)"', text)
        if build_id:
            info["build_id"] = build_id.group(1)
        last_updated = re.search(r'"LastUpdated"\s+"(\d+)"', text)
        if last_updated:
            info["last_updated"] = last_updated.group(1)
        info["manifest"] = str(manifest)

    newest_ns = 0
    try:
        with os.scandir(root) as entries:
            for entry in entries:
                if ".patch_" in entry.name or entry.name.endswith(".tmp"):
                    continue
                try:
                    if entry.is_file():
                        newest_ns = max(newest_ns, entry.stat().st_mtime_ns)
                except OSError:
                    continue
    except OSError:
        pass
    if newest_ns:
        info["data_mtime_ns"] = newest_ns
    return info


def _render_config_cache_is_fresh(
    raw: bytes,
    meta: dict[str, Any],
    fingerprint: dict[str, Any],
    toc_mtime_ns: int,
) -> bool:
    """Decide whether a cached vanilla `render_config` still matches the installed game build."""
    if not meta:
        return False
    size = meta.get("size")
    if isinstance(size, int) and size != len(raw):
        return False
    digest = meta.get("sha256")
    if isinstance(digest, str) and digest and hashlib.sha256(raw).hexdigest() != digest:
        return False
    build_id = fingerprint.get("build_id")
    if build_id:
        return str(meta.get("build_id") or "") == build_id
    if os.environ.get("S2H_TRUST_RENDER_CONFIG_CACHE") == "1":
        return True
    data_mtime_ns = fingerprint.get("data_mtime_ns")
    if isinstance(data_mtime_ns, int) and data_mtime_ns:
        return toc_mtime_ns >= data_mtime_ns
    return False


def _extract_vanilla_render_config(
    game_data_dir: Path,
    hd2mod_exe: Path | None,
    cache_dir: Path | None = None,
    *,
    force_refresh: bool = False,
) -> bytes:
    """Load vanilla `render_config` `0xee6b1ba7e22d71ed`, re-extracting when the game build changes."""
    fingerprint = game_build_fingerprint(Path(game_data_dir))
    toc_path: Path | None = None
    meta_path: Path | None = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        toc_path, meta_path = _render_config_cache_paths(cache_dir)
        if not force_refresh and toc_path.is_file() and toc_path.stat().st_size > 1000:
            raw = toc_path.read_bytes()
            if _render_config_cache_is_fresh(
                raw,
                _read_render_config_cache_meta(meta_path),
                fingerprint,
                toc_path.stat().st_mtime_ns,
            ):
                return raw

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
    if cache_dir is not None and toc_path is not None and meta_path is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        toc_path.write_bytes(raw)
        meta_path.write_text(
            json.dumps(
                {
                    "size": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "build_id": fingerprint.get("build_id"),
                    "last_updated": fingerprint.get("last_updated"),
                    "manifest": fingerprint.get("manifest"),
                    "game_data_dir": str(game_data_dir),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            "utf-8",
        )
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
    *,
    force_refresh_render_config: bool = False,
) -> Path:
    """Create shared HD2ModManager prerequisite ZIP enabling 1-RT semi-transparent rendering."""
    fingerprint = game_build_fingerprint(Path(game_data_dir))
    raw_rc = raw_render_config_toc or _extract_vanilla_render_config(
        game_data_dir,
        hd2mod_exe,
        cache_dir=cache_dir,
        force_refresh=force_refresh_render_config,
    )
    patched_rc = patch_render_config_toc(raw_rc)
    validate_patched_render_config(raw_rc, patched_rc)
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
            "Version": 2,
            "Guid": str(uuid.uuid5(uuid.NAMESPACE_DNS, "skyrim2hd2.prereq.translucent_render_config")),
            "Name": "[Prereq] SkyrimToHD2 Semi-Transparent Latex Renderer",
            "Description": (
                "Shared render_config (0xee6b1ba7e22d71ed) prerequisite adding single-RT "
                "hdr0_fullres + ui_3d + thumbnail_ui_3d back-to-front translucent queues "
                f"(rebuilt from vanilla {len(raw_rc)} B / sha256 "
                f"{hashlib.sha256(raw_rc).hexdigest()[:16]} / game build "
                f"{fingerprint.get('build_id') or 'unknown'})."
            ),
        }
        output_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
            for f in sorted(patch_dir.iterdir()):
                if f.is_file():
                    zf.write(f, f.name)
    return output_zip


# ── Vanilla Carriers (`0x26f45179` & `0x8798da02`) Loader & GPU Stream Patchers ─
def _load_material_carrier_pair(
    material_file_id: int,
    source_archive: str,
    preferred_patch_suffix: str,
    game_data_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> tuple[bytes, bytes]:
    """Load `(toc, gpu_resources)` for a vanilla compiled Stingray carrier material."""
    if cache_dir is not None:
        tpath = cache_dir / f"material_0x{material_file_id:016x}.toc"
        gpath = cache_dir / f"material_0x{material_file_id:016x}.gpu_resources"
        if tpath.is_file() and gpath.is_file() and tpath.stat().st_size > 500 and gpath.stat().st_size > 10000:
            return tpath.read_bytes(), gpath.read_bytes()

    if game_data_dir is None:
        raise FileNotFoundError(
            f"game_data_dir required when carrier 0x{material_file_id:016x} is not cached"
        )

    patches = sorted(game_data_dir.glob(f"{source_archive}.patch_*"))
    patches.sort(key=lambda p: (0 if p.name.endswith(preferred_patch_suffix) else 1, p.name))
    for p in patches:
        if p.name.endswith((".gpu_resources", ".stream")):
            continue
        try:
            _hdr, _toff, entries = parse_patch_toc(p)
        except Exception:
            continue
        for e in entries:
            if e.file_id == material_file_id and e.type_id == TYPE_MATERIAL:
                if cache_dir is not None:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    (cache_dir / f"material_0x{material_file_id:016x}.toc").write_bytes(e.toc_data)
                    (cache_dir / f"material_0x{material_file_id:016x}.gpu_resources").write_bytes(e.gpu_data)
                return e.toc_data, e.gpu_data

    raise FileNotFoundError(
        f"Carrier material 0x{material_file_id:016x} not found in {game_data_dir}\\{source_archive}.patch_*"
    )


def load_carrier_material(
    game_data_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> tuple[bytes, bytes]:
    """Load vanilla Stingray transparent PBR carrier `0x26f45179d9fce2b7` `(toc, gpu)`."""
    return _load_material_carrier_pair(
        CARRIER_MATERIAL_FILE_ID,
        CARRIER_SOURCE_ARCHIVE,
        ".patch_55",
        game_data_dir=game_data_dir,
        cache_dir=cache_dir,
    )


def load_opaque_emissive_carrier(
    game_data_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> tuple[bytes, bytes]:
    """Load vanilla Stingray opaque PBR+Emissive carrier `0x8798da02f15ceb89` `(toc, gpu)`."""
    return _load_material_carrier_pair(
        OPAQUE_EMISSIVE_CARRIER_FILE_ID,
        OPAQUE_EMISSIVE_CARRIER_ARCHIVE,
        ".patch_93",
        game_data_dir=game_data_dir,
        cache_dir=cache_dir,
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


def _patch_carrier_toc_slots(
    new_toc: bytearray,
    tex_ids: dict[int, int],
    new_gpu_len: int,
) -> bytes:
    """Resolve `usage_hash` table (`toc+136`) and write slots `0..5` plus `gpu_data_size`."""
    slot_usage_hashes = {
        0: 0xE67AC0C7,  # Albedo (`__tex_ultra_albedo` / `__tex_albedo_emissive`)
        1: 0xFE1B13E1,  # RMO (`__tex_ultra_rmo` / `__tex_illuminate_data`)
        2: 0x6DAF643A,  # Normal (`__tex_ultra_nsv` / `__tex_nar`)
        3: 0xD9A8ED0B,  # Emissive (`__tex_ultra_multicolor`)
        4: 0x89BBCEC2,  # Cutout (`__tex_lens_cutout_texture`)
        5: 0x2738FFEA,  # Alpha (`__tex_ultra_alpha`)
    }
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
    struct.pack_into("<I", new_toc, 16, new_gpu_len)
    return bytes(new_toc)


def _rebuild_gpu_stream(
    out: bytearray,
    prog_off: int,
    blocks: list[list[_ParsedProgram]],
    splice_fn: Any,
    desired_states_fn: Any,
) -> bytes:
    """Re-serialize all GPU program blocks with strict `align4`/`align8` offsets and validate."""
    for bi, block in enumerate(blocks):
        _pad_to(out, 8)
        hdrs_at = len(out)
        for prog in block:
            out.extend(prog.header)

        for pi, prog in enumerate(block):
            hdr_at = hdrs_at + pi * 544
            desired_states = desired_states_fn(bi, pi)
            if desired_states:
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
                if st_idx == 4 and blob:
                    new_blob = splice_fn(bi, pi, blob)
                    if new_blob is not None:
                        blob = new_blob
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
    struct.pack_into("<I", out, 8, len(out) - 8)
    struct.pack_into("<I", out, 24, len(out) - prog_off - 8)
    new_gpu = bytes(out)
    verify_gpu_program_layout(new_gpu)
    return new_gpu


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
        11: 1 if (float(params.cutout_alpha_threshold) > 0.0 or params.opaque_mode) else 0,  # DepthWrite TRUE for cutout/opaque
        13: 0,   # StencilEnable = FALSE (disable WBOIT GBuffer 0x78 EQUAL stencil for single-RT)
        14: 255, # StencilReadMask = 0xFF
        15: 255, # StencilWriteMask = 0xFF
        18: 1,   # FrontFace.StencilFunc = NEVER (matches vanilla single-RT UI3D/Thumb)
        24: 1,   # Single-RT pass flag (matches UI3D/Thumb, clears WBOIT 0)
        29: 0,   # IndependentBlendEnable = FALSE (single-RT)
        30: 0 if params.opaque_mode else 1,   # RT0.BlendEnable = FALSE for opaque/cutout, TRUE for translucent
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

    new_gpu = _rebuild_gpu_stream(
        out,
        prog_off,
        blocks,
        splice_fn=lambda bi, pi, blob: (
            splice_latex_ps(blob, kind, params)
            if (kind := _variant_kind_for_block(bi, pi)) is not None
            else None
        ),
        desired_states_fn=lambda bi, pi: desired_states if _variant_kind_for_block(bi, pi) is not None else None,
    )

    # 3. Patch carrier Material TOC (`cb8[17].yzw` -> (1,1,1), `cb8[31].x` -> 1.0, slots `0..5`)
    new_toc = bytearray(carrier_toc)
    if len(new_toc) >= 0x80:
        cb_len = struct.unpack_from("<I", new_toc, 0x78)[0]
        if cb_len == 528 and len(new_toc) >= cb_len:
            cb_off = len(new_toc) - cb_len
            struct.pack_into("<3f", new_toc, cb_off + 17 * 16 + 4, 1.0, 1.0, 1.0)
            struct.pack_into("<f", new_toc, cb_off + 31 * 16, 1.0)

    return _patch_carrier_toc_slots(new_toc, tex_ids, len(new_gpu)), new_gpu


# ── Opaque Carrier `0x8798da02f15ceb89` Realtime Animated Emissive Patcher ───
_SPLICED_OPAQUE_PS_CACHE: dict[tuple[bytes, str, tuple[Any, ...]], bytes] = {}


def _build_opaque_anim_emissive_hlsl(params: EmissiveAnimParams) -> str:
    """Compile animated glowing emissive helper for `0x8798da02f15ceb89` (World + UI/Thumb)."""
    mod_expr, is_vec3 = _build_anim_rgb_hlsl_expr(params, t_expr="uv_t.z", uv_expr="uv_t.xy")
    em_src = "em_rgb" if params.has_emissive_tex else "float3(1.0, 1.0, 1.0)"
    er, eg, eb = (float(params.emissive_rgb[0]), float(params.emissive_rgb[1]), float(params.emissive_rgb[2]))
    ei = max(0.0, float(params.emissive_intensity))
    mod_decl = f"    float3 anim_mod = {mod_expr};" if is_vec3 else f"    float anim_mod = {mod_expr};"
    return f"""
float4 main(
    float3 uv_t   : TEXCOORD0,
    float3 em_rgb : TEXCOORD1
) : SV_TARGET {{
{mod_decl}
    float3 glow = {em_src} * float3({er:.6f}, {eg:.6f}, {eb:.6f}) * {ei:.6f} * anim_mod;
    glow = clamp(glow, float3(0.0, 0.0, 0.0), float3(65504.0, 65504.0, 65504.0));
    return float4(glow, 1.0);
}}
"""


def _opaque_variant_kind(block_idx: int, pass_idx: int) -> str | None:
    if 0 <= block_idx <= 4 and pass_idx == 4:
        return "thumb"
    if 5 <= block_idx <= 9 and pass_idx == 4:
        return "ui"
    if 25 <= block_idx <= 33 and pass_idx == 0:
        return "world"
    return None


def _operand_reads_temp(op0: int, operand_dwords: list[int], reg_idx: int) -> bool:
    return ((op0 >> 12) & 0xFF) == _OP_TYPE_TEMP and ((op0 >> 20) & 0x3) == 1 and len(operand_dwords) >= 2 and operand_dwords[1] == reg_idx


def _find_opaque_emissive_hook_span(
    tokens: list[int],
    spans: list[tuple[int, int]],
    variant_kind: str,
) -> int:
    """Locate the exact vanilla instruction consuming `r7` emissive in `0x8798da02f15ceb89`:
      - `world` (`b=25..33, p=0`): `mul_sat r0.xyz, r7.yzwy, l(0.007812...)` (`opcode 0x38` + `_sat` before `exp o5`)
      - `ui`/`thumb` (`b=0..9, p=4`): `add r0.xyz, r7.xywx, r0.xyzx` (`opcode 0x00` before `mad r1.xyz, cb3[0]...` tonemap)
    """
    target_op = 0x38 if variant_kind == "world" else 0x00
    for idx in range(len(spans) - 1, -1, -1):
        s, e = spans[idx]
        if (tokens[s] & 0x7FF) != target_op:
            continue
        if variant_kind == "world":
            # Require `_sat` modifier (bit 13), `dst == r0`, and `exp o5` (`0x19`) within 3 instructions
            if not (tokens[s] & (1 << 13)):
                continue
            if e - s < 6 or not _operand_reads_temp(tokens[s + 1], tokens[s + 1 : s + 3], 0):
                continue
            if idx + 3 >= len(spans) or (tokens[spans[idx + 3][0]] & 0x7FF) != 0x19:
                continue
        else:
            if e - s < 6 or not _operand_reads_temp(tokens[s + 1], tokens[s + 1 : s + 3], 0):
                continue
        # Search for 2-dword TEMP r7 operand anywhere in source tail of instruction
        for off in range(s + 3, e - 1):
            if _operand_reads_temp(tokens[off], tokens[off : off + 2], 7):
                return idx
    raise ValueError(f"Could not find opaque emissive hook instruction in {variant_kind} shader")


def splice_opaque_anim_emissive_ps(
    orig_dxbc: bytes,
    variant_kind: str,
    params: EmissiveAnimParams,
) -> bytes:
    """Inject animated emissive sampling & modulation into `0x8798da02f15ceb89` (`world`/`ui`/`thumb`)."""
    ck = (orig_dxbc[:32], variant_kind, params.cache_key())
    cached = _SPLICED_OPAQUE_PS_CACHE.get(ck)
    if cached is not None:
        return cached

    helper_dxbc = compile_hlsl(_build_opaque_anim_emissive_hlsl(params), entry="main", target="ps_5_0")
    chunks = parse_dxbc_chunks(orig_dxbc)
    shex_idx = next((i for i, (c, _) in enumerate(chunks) if c in (b"SHEX", b"SHDR")), -1)
    if shex_idx < 0:
        raise ValueError("Missing SHEX/SHDR chunk")
    fourcc, shex = chunks[shex_idx]
    tokens = _decode_shex_tokens(shex)
    spans = _walk_sm5_instructions(tokens)

    dcl_temp_span: tuple[int, int] | None = None
    orig_temps = 0
    for s, e in spans:
        if (tokens[s] & 0x7FF) == _OP_DCL_TEMPS and s + 1 < e:
            dcl_temp_span = (s, e)
            orig_temps = tokens[s + 1]
            break
    if dcl_temp_span is None:
        raise ValueError("Missing dcl_temps in opaque carrier PS")

    hook_span_idx = _find_opaque_emissive_hook_span(tokens, spans, variant_kind)
    temp_base = orig_temps
    out_temp = temp_base + 2
    body_toks, max_temp = _remap_compiled_helper_body(helper_dxbc, temp_base, out_temp)

    # Populate helper inputs `v0` (`uv_t` = `r{temp_base+6}`) and `v1` (`em_rgb` = `r{temp_base+5}`)
    preamble = _make_anim_inputs_instr(tokens, spans, variant_kind, temp_base, family="opaque")
    preamble += _make_mov_instr(temp_base + 0, 0x7, _src_reg_xyz(_OP_TYPE_TEMP, temp_base + 6))
    preamble += _make_mov_instr(temp_base + 1, 0x7, _src_reg_xyz(_OP_TYPE_TEMP, temp_base + 5))

    if variant_kind == "world":
        # `b=25..33, p=0` reads `r7.yzw` -> write `out_temp.xyz` into `r7.yzw` via `.xxyz`
        epilogue = _make_mov_instr(7, 0xE, _src_reg_swizzle(_OP_TYPE_TEMP, out_temp, 0, 0, 1, 2))
    else:
        # `b=0..9, p=4` reads `r7.xyw` -> write `r7.xy` and `r7.w` without clobbering `r7.z`
        epilogue = _make_mov_instr(7, 0x3, _src_reg_swizzle(_OP_TYPE_TEMP, out_temp, 0, 1, 0, 0))
        epilogue += _make_mov_instr(7, 0x8, _src_reg_swizzle(_OP_TYPE_TEMP, out_temp, 2, 2, 2, 2))

    insert_at = spans[hook_span_idx][0]
    new_tokens = list(tokens[:insert_at])
    new_tokens[dcl_temp_span[0] + 1] = max_temp + 2
    new_tokens.extend(preamble)
    new_tokens.extend(body_toks)
    new_tokens.extend(epilogue)
    new_tokens.extend(tokens[insert_at:])

    new_chunks = list(chunks)
    new_chunks[shex_idx] = (fourcc, _encode_shex_tokens(new_tokens))
    out_dxbc = rebuild_dxbc_chunks(new_chunks)

    ok, msg = validate_pixel_shader_dxbc(out_dxbc)
    if not ok:
        raise RuntimeError(f"Spliced opaque {variant_kind} pixel shader failed D3D11 WARP validation: {msg}")
    _SPLICED_OPAQUE_PS_CACHE[ck] = out_dxbc
    return out_dxbc


def patch_opaque_emissive_carrier_toc_and_gpu(
    carrier_toc: bytes,
    carrier_gpu: bytes,
    tex_ids: dict[int, int],
    params: EmissiveAnimParams,
    material_id: int | None = None,
) -> tuple[bytes, bytes]:
    """Patch opaque PBR+Emissive carrier `0x8798da02f15ceb89` for animated glowing patterns.

    Renders inside vanilla `gbuffer`/`gbuffer_emissive`/`ui_3d`/`thumbnail_ui_3d` (writes depth,
    requires zero `render_config` prerequisites, emits HDR `o5` bloom + `cb0[43].w` animation).
    """
    prog_off, table_off, blocks, _tail = _parse_and_verify_gpu_blocks(carrier_gpu)
    if len(blocks) < 34:
        raise ValueError(f"Expected >=34 shader block groups in opaque carrier GPU, got {len(blocks)}")

    out = bytearray(carrier_gpu[: table_off + len(blocks) * 16])
    if material_id is not None:
        _isolate_carrier_gpu_identity(out, prog_off, material_id)

    new_gpu = _rebuild_gpu_stream(
        out,
        prog_off,
        blocks,
        splice_fn=lambda bi, pi, blob: (
            splice_opaque_anim_emissive_ps(blob, kind, params)
            if (kind := _opaque_variant_kind(bi, pi)) is not None
            else None
        ),
        desired_states_fn=lambda _bi, _pi: None,
    )

    # Sync emissive variable metadata (`0xc985395a` emissive_color, `0x02f6dc5b` emissive_intensity) in TOC
    new_toc = bytearray(carrier_toc)
    if len(new_toc) >= 136:
        t_cnt = struct.unpack_from("<I", new_toc, 64)[0]
        v_cnt = struct.unpack_from("<I", new_toc, 104)[0]
        vt = 136 + 12 * t_cnt
        va = vt + 20 * v_cnt
        if va <= len(new_toc):
            for i in range(v_cnt):
                _cls, _elems, vid, off, _stride = struct.unpack_from("<5I", new_toc, vt + 20 * i)
                at = va + off
                if vid == 0xC985395A and at + 12 <= len(new_toc):
                    struct.pack_into(
                        "<3f",
                        new_toc,
                        at,
                        float(params.emissive_rgb[0]),
                        float(params.emissive_rgb[1]),
                        float(params.emissive_rgb[2]),
                    )
                elif vid == 0x02F6DC5B and at + 4 <= len(new_toc):
                    toc_value = params.toc_intensity if params.toc_intensity is not None else params.emissive_intensity
                    struct.pack_into("<f", new_toc, at, float(toc_value))

    return _patch_carrier_toc_slots(new_toc, tex_ids, len(new_gpu)), new_gpu
