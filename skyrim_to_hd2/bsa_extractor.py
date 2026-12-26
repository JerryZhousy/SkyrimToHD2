#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BSA/BA2 解压器 (Bethesda Archive Extractor)

供 AI / 脚本调用的命令行工具。纯 Python 标准库实现, 无第三方依赖。

用法:
  python bsa_extractor.py info    <archive> [--json]
  python bsa_extractor.py list    <archive> [--pattern GLOB] [--json]
  python bsa_extractor.py extract <archive> [outdir] [--pattern GLOB] [--file PATH ...] [--overwrite] [--json]

支持格式:
  BSA v105 (Skyrim SE/AE)     — 64 位目录布局 + zlib/LZ4 解压
  BSA v104/v103 (Skyrim LE / Fallout3/NV / Oblivion) — zlib
  BA2 GNRL (Fallout 4/76 普通文件) — zlib
  BA2 DX10 (Fallout 4 纹理)   — 仅 list; extract 导出原始数据(非标准 DDS)

约定:
  - 出错信息写 stderr, 退出码: 0 成功, 1 运行错误(部分文件失败也算), 2 用法/文件错误
  - --json 时结果输出到 stdout (机器可读), 进度/日志走 stderr
  - 归档内路径统一用 "/" 表示; 解压时转换为系统路径分隔符
  - 文件名通过 BSA 哈希匹配到记录, 对打包工具写坏的名称表也稳健
"""

import argparse
import fnmatch
import json
import os
import re
import struct
import sys
import zlib

MAGIC_BSA = b"BSA\x00"
MAGIC_BA2 = b"BTDX"
LZ4_FRAME_MAGIC = b"\x04\x22\x4d\x18"

BSA_VERSION_NAMES = {
    103: "Oblivion",
    104: "Fallout 3/NV, Skyrim LE",
    105: "Skyrim SE/AE",
}


class ArchiveError(Exception):
    pass


def warn(msg):
    sys.stderr.write("警告: %s\n" % msg)


def _read_exact(f, n, what):
    data = f.read(n)
    if len(data) != n:
        raise ArchiveError("文件意外结束: 读取 %s 需要 %d 字节, 只读到 %d" % (what, n, len(data)))
    return data


def _normalize(path):
    return path.replace("\\", "/").lstrip("/")


# ---------------------------------------------------------------- BSA 哈希
def _roll(data):
    h = 0
    for c in data:
        h = (h * 0x1003F + c) & 0xFFFFFFFF
    return h


def _file_hash(name):
    """BSA 文件哈希 (u64), 输入须为小写文件名 (不含路径)。"""
    name = name.lower()
    dot = name.rfind(".")
    base, ext = (name[:dot], name[dot:]) if dot > 0 else (name, "")
    b = base.encode("cp1252", "replace")
    e = ext.encode("cp1252", "replace")
    l = len(b)
    last = b[l - 1] if l >= 1 else 0
    second_last = b[l - 2] if l >= 2 else 0
    first = b[0] if l >= 1 else 0
    if l > 2:
        h1 = last | (second_last << 8) | ((l & 0xFFFFFFFF) << 16) | (first << 24)
    elif l == 2:
        h1 = last | (second_last << 8) | ((l & 0xFFFFFFFF) << 16)
    elif l == 1:
        h1 = last | ((l & 0xFFFFFFFF) << 16)
    else:
        h1 = 0
    if ext == ".kf":
        h1 |= 0x80
    elif ext == ".nif":
        h1 |= 0x8000
    elif ext == ".dds":
        h1 |= 0x8080
    elif ext == ".wav":
        h1 |= 0x80000000
    mid = b[1:l - 2] if l >= 3 else b""
    h2 = (_roll(mid) + _roll(e)) & 0xFFFFFFFF
    return ((h2 << 32) | (h1 & 0xFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF


def _folder_hash(name):
    """BSA 文件夹哈希 (u64), 输入须为小写完整路径。"""
    name = name.lower().strip("\\")
    b = name.encode("cp1252", "replace")
    l = len(b)
    last = b[l - 1] if l >= 1 else 0
    second_last = b[l - 2] if l >= 2 else 0
    first = b[0] if l >= 1 else 0
    if l > 2:
        h1 = last | (second_last << 8) | ((l & 0xFFFFFFFF) << 16) | (first << 24)
    elif l == 2:
        h1 = last | (second_last << 8) | ((l & 0xFFFFFFFF) << 16)
    elif l == 1:
        h1 = last | ((l & 0xFFFFFFFF) << 16)
    else:
        h1 = 0
    mid = b[1:l - 2] if l >= 3 else b""
    h2 = _roll(mid) & 0xFFFFFFFF
    return ((h2 << 32) | (h1 & 0xFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF


# ---------------------------------------------------------------- 解压辅助
def _lz4_block(src, out):
    """解码单个 LZ4 块并追加到共享输出缓冲 out (支持跨块回溯引用)。"""
    i, n = 0, len(src)
    while i < n:
        token = src[i]
        i += 1
        lit = token >> 4
        if lit == 15:
            while True:
                b = src[i]
                i += 1
                lit += b
                if b != 255:
                    break
        out += src[i:i + lit]
        i += lit
        if i >= n:
            break
        offset = src[i] | (src[i + 1] << 8)
        i += 2
        ml = token & 0xF
        if ml == 15:
            while True:
                b = src[i]
                i += 1
                ml += b
                if b != 255:
                    break
        ml += 4
        start = len(out) - offset
        if start < 0:
            raise ArchiveError("LZ4 数据损坏 (非法回溯距离)")
        for k in range(ml):
            out.append(out[start + k])


def _lz4_frame(data, expected_size=0):
    if data[:4] != LZ4_FRAME_MAGIC:
        raise ArchiveError("不是 LZ4 帧数据")
    flg = data[4]
    block_checksum = bool(flg & 0x10)
    pos = 6
    if flg & 0x08:  # content size
        pos += 8
    if flg & 0x01:  # dict id
        pos += 4
    pos += 1  # header checksum
    out = bytearray()
    while pos + 4 <= len(data):
        bsize = struct.unpack("<I", data[pos:pos + 4])[0]
        pos += 4
        if bsize == 0:  # EndMark
            break
        raw = bsize & 0x80000000
        bsize &= 0x7FFFFFFF
        if pos + bsize > len(data):
            break  # 剩余是内容校验和等尾部数据, 不是块
        chunk = data[pos:pos + bsize]
        pos += bsize
        if raw:
            out += chunk
        else:
            _lz4_block(chunk, out)
        if block_checksum:
            pos += 4  # skip per-block xxhash32 checksum
        if expected_size and len(out) >= expected_size:
            break
    if expected_size and len(out) != expected_size:
        if len(out) > expected_size:
            del out[expected_size:]
        else:
            raise ArchiveError("LZ4 解压后大小 %d != 声明 %d" % (len(out), expected_size))
    return bytes(out)


def _strip_vanilla_ae_path(data):
    """原版 1.6 AE 升级补丁原地改写的文件: [u8 长度][路径][\\0] + 少量字节 + LZ4 帧
    (路径可能带 "/" 前缀)。返回 LZ4 帧起点; 结构不符则原样返回。
    """
    candidates = []
    idx = data.find(b"\x00", 1, 1024)
    if data[:1] == b"/" and idx > 1:
        candidates.append(data[1:idx])
    n = data[0]
    if 4 < n < 1024 and 1 + n < len(data) and data[1 + n:2 + n] == b"\x00":
        candidates.append(data[1:1 + n])
    for raw in candidates:
        cand = raw.decode("cp1252", "replace").lower()
        if "\\" not in cand and "/" not in cand:
            continue
        if not re.search(r"\.[a-z0-9]{2,4}$", cand):
            continue
        rest = data[idx + 1:]
        m = rest.find(LZ4_FRAME_MAGIC)
        if m == -1 or m > 8:
            continue
        return rest[m:]
    return data


def _strip_embedded_path(data, expected_path=None):
    """若数据以 [u8/u16 长度][完整路径] 开头则剥离之, 否则原样返回。

    归档标志 0x100 时文件数据以嵌入路径开头。注意: 打包工具常让多条记录
    共享同一数据块, 嵌入路径未必等于本记录的路径, 因此只做结构性校验
    (可打印 + 含路径分隔符 + 以 2~4 位扩展名结尾), 不做全文比对。
    """
    for size in (1, 2):
        if len(data) < size + 4:
            continue
        if size == 1:
            n = data[0]
        else:
            n = struct.unpack("<H", data[:2])[0]
        if not (4 < n < 1024) or size + n > len(data):
            continue
        raw = data[size:size + n]
        cand = raw.decode("cp1252", "replace")
        core = cand.rstrip("\x00")
        if not core or "\ufffd" in core or not all(c.isprintable() for c in core):
            continue
        if "\\" not in core and "/" not in core:
            continue
        if not re.search(r"\.[a-z0-9]{2,4}$", core.lower()):
            continue
        if core != cand:  # 长度字段已包含结尾 null
            return data[size + n:]
        if size + n < len(data) and data[size + n:size + n + 1] == b"\x00":
            return data[size + n + 1:]
        return data[size + n:]
    return data


# ---------------------------------------------------------------- BSA
class BSA:
    """BSA v103/104/105 读取器。"""

    def __init__(self, filepath):
        self.filepath = filepath
        self.entries = []
        self._parse()

    @property
    def type_name(self):
        return "BSA v%d (%s)" % (self.version, BSA_VERSION_NAMES.get(self.version, "未知版本"))

    @property
    def format_kind(self):
        return "bsa"

    def _parse(self):
        with open(self.filepath, "rb") as f:
            if f.read(4) != MAGIC_BSA:
                raise ArchiveError("不是有效的 BSA 文件 (magic 不符): %s" % self.filepath)
            (self.version, _froff, self.archive_flags, self.folder_count,
             self.file_count, _tfl, _tfnl, self.file_flags) = struct.unpack(
                "<8I", _read_exact(f, 32, "BSA 头"))
            if self.version not in (103, 104, 105):
                raise ArchiveError("不支持的 BSA 版本: %d (支持 103/104/105)" % self.version)
            if self.version >= 105:
                self._parse_v105(f, _tfnl, _froff)
            else:
                self._parse_v103_104(f, _tfl, _froff)
        self.compressed_default = bool(self.archive_flags & 0x4)

    def _parse_v105(self, f, tfnl, froff=36):
        # 目录记录 24 字节: [hash u64][count u32][unknown u32][offset u64]
        records = []
        f.seek(froff)
        for _ in range(self.folder_count):
            r = _read_exact(f, 24, "folder record")
            fhash = struct.unpack("<Q", r[:8])[0]
            cnt, = struct.unpack("<I", r[8:12])
            off = struct.unpack("<Q", r[16:24])[0]
            records.append((fhash, cnt, off))

        # 目录块: 依次为 [u8 L][名称][\0] + count 个文件记录
        # 文件记录: [hash u64][size u32][offset u32] 共 16 字节
        # 注意: L 的语义随打包工具而异 (可能含/不含长度字节自身),
        # 因此名称一律按 null 终止符读取, L 仅作提示。
        folders = []  # (folder_name, [records])
        max_end = f.tell()
        for fhash, cnt, off in records:
            if off:
                f.seek(off)
            _L = _read_exact(f, 1, "folder name length")[0]
            name = _read_terminated(f).decode("cp1252", "replace")
            frecords = []
            for _ in range(cnt):
                e = _read_exact(f, 16, "file record")
                fh = struct.unpack("<Q", e[:8])[0]
                size, doff = struct.unpack("<II", e[8:16])
                frecords.append((fh, size, doff))
            folders.append((name, frecords))
            max_end = max(max_end, f.tell())

        # 文件名表: null 结尾字符串流 (顺序与目录块一致; 个别打包工具会多写孤儿名)
        f.seek(max_end)
        names_blob = f.read(tfnl)
        all_names = [s.decode("cp1252", "replace") for s in names_blob.split(b"\x00") if s]
        hash_to_name = {}
        for nm in all_names:
            hash_to_name.setdefault(_file_hash(nm), nm)

        entries = []
        unmatched = 0
        for fname, frecords in folders:
            prefix = fname + "\\"
            for fh, size, off in frecords:
                name = hash_to_name.get(fh)
                if name is None:
                    unmatched += 1
                    name = "%08x%08x.bsa-unknown" % (fh >> 32, fh & 0xFFFFFFFF)
                entries.append({
                    "path": _normalize(prefix + name),
                    "offset": off,
                    "_size_field": size,
                })
        if unmatched:
            warn("%d 个文件记录未能在名称表中按哈希匹配到名字" % unmatched)
        self.entries = entries

    def _parse_v103_104(self, f, tfl, froff=36):
        # 目录记录: [hash u64][count u32][offset u32] 共 16 字节
        f.seek(froff)
        records = [struct.unpack("<QII", _read_exact(f, 16, "folder record"))
                   for _ in range(self.folder_count)]
        blob = _read_exact(f, tfl, "folder name block")
        fnames = [s.decode("cp1252", "replace") for s in blob.split(b"\x00") if s]
        if len(fnames) < len(records):
            raise ArchiveError("目录名数量不符: %d < %d" % (len(fnames), len(records)))

        entries = []
        for (fhash, cnt, off), fname in zip(records, fnames):
            f.seek(off)
            for _ in range(cnt):
                nl = _read_exact(f, 1, "file name length")[0]
                nm = _read_exact(f, nl, "file name").decode("cp1252", "replace").rstrip("\x00")
                size, doff = struct.unpack("<II", _read_exact(f, 8, "file record"))
                entries.append({
                    "path": _normalize(fname + "\\" + nm),
                    "offset": doff,
                    "_size_field": size,
                })
        self.entries = entries

    def _is_compressed(self, size_field):
        # bit30 与归档默认压缩标志取反: 默认压缩时 bit 置位 = 未压缩
        return bool(self.compressed_default) != bool(size_field & 0x40000000)

    def read_data(self, f, entry):
        size_field = entry["_size_field"]
        raw_size = size_field & 0x3FFFFFFF
        f.seek(entry["offset"])
        data = _read_exact(f, raw_size, "文件数据 %s" % entry["path"])
        # 原版 AE 升级补丁变体: [u8 长度][路径][\0] + 少量字节 + LZ4 帧
        if self._is_compressed(size_field):
            stripped = _strip_vanilla_ae_path(data)
            if stripped is not data:
                return _lz4_frame(stripped)
        # 标志 0x100: 存储数据以嵌入的完整路径开头, 需先剥离再解压
        if self.archive_flags & 0x100:
            data = _strip_embedded_path(data, entry["path"])
        if self._is_compressed(size_field):
            if len(data) < 4:
                raise ArchiveError("压缩文件数据过短: %s" % entry["path"])
            usize = 0
            if data[:4] == LZ4_FRAME_MAGIC:
                # AE 补丁变体剥离后: LZ4 帧从数据起点开始
                data = _lz4_frame(data)
            elif data[4:8] == LZ4_FRAME_MAGIC:
                # Starfield 风格: 小端原始大小前缀 + LZ4 帧
                usize = struct.unpack("<I", data[:4])[0]
                data = _lz4_frame(data[4:], usize)
            else:
                usize = struct.unpack(">I", data[:4])[0]  # 大端原始大小前缀 + zlib
                try:
                    data = zlib.decompress(data[4:])
                except zlib.error:
                    raise ArchiveError("zlib 解压失败: %s" % entry["path"])
            if usize and len(data) != usize:
                warn("%s 解压后大小 %d != 声明 %d" % (entry["path"], len(data), usize))
        return data


# ---------------------------------------------------------------- BA2
class BA2:
    """BA2 (BTDX) 读取器。GNRL 可完整解压; DX10 仅列出/导出原始数据。"""

    def __init__(self, filepath):
        self.filepath = filepath
        self.entries = []
        self._parse()

    @property
    def type_name(self):
        return "BA2 %s (Fallout 4/76)" % self.ba2_type

    @property
    def format_kind(self):
        return "ba2"

    def _parse(self):
        with open(self.filepath, "rb") as f:
            if f.read(4) != MAGIC_BA2:
                raise ArchiveError("不是有效的 BA2 文件 (magic 不符): %s" % self.filepath)
            version, ba2_type = struct.unpack("<I4s", _read_exact(f, 8, "BA2 头"))
            if version >= 2:
                raise ArchiveError("不支持的 BA2 版本: %d (可能是 Starfield/新 FO76 格式)" % version)
            self.ba2_type = ba2_type.decode("ascii", "replace")
            if self.ba2_type not in ("GNRL", "DX10"):
                raise ArchiveError("不支持的 BA2 类型: %s" % self.ba2_type)
            (self.file_count,) = struct.unpack("<I", _read_exact(f, 4, "file count"))
            if self.ba2_type == "GNRL":
                (name_table_offset,) = struct.unpack("<Q", _read_exact(f, 8, "name table offset"))
            else:
                _read_exact(f, 8, "DX10 头部保留字段")

            self.entries = []
            for _ in range(self.file_count):
                _hash = _read_exact(f, 4, "hash")
                ext = _read_exact(f, 4, "ext").decode("ascii", "replace").rstrip("\x00")
                _dir_hash = _read_exact(f, 4, "dir hash")
                if self.ba2_type == "GNRL":
                    # GNRL records are 36 bytes: [unk u32][offset u64][packedSize u32][unpackedSize u32][align u32]
                    _read_exact(f, 4, "gnrl entry unknown")
                    offset, size_field, _unpacked_size, _align = struct.unpack(
                        "<QIII", _read_exact(f, 20, "gnrl entry")
                    )
                else:
                    # DX10 records are 24 bytes (chunk metadata in the remaining 12 bytes)
                    size_field, offset = struct.unpack("<IQ", _read_exact(f, 12, "entry"))
                self.entries.append({
                    "path": None,
                    "ext": ext,
                    "offset": offset,
                    "_size_field": size_field,
                })

            if self.ba2_type == "GNRL":
                # 名称表: u32 偏移数组 + null 结尾完整路径
                f.seek(name_table_offset)
                offsets = struct.unpack("<%dI" % self.file_count,
                                        _read_exact(f, 4 * self.file_count, "name offsets"))
                for e, off in zip(self.entries, offsets):
                    f.seek(name_table_offset + off)
                    e["path"] = _read_terminated(f).decode("cp1252", "replace")
            else:
                # DX10 条目不带完整路径, 用序号+扩展名占位导出
                for i, e in enumerate(self.entries):
                    e["path"] = "dx10_unnamed/%06d.%s" % (i, e["ext"] or "bin")
                f.seek(0, 2)

    def _is_compressed(self, size_field):
        return bool(size_field & 0x40000000)

    def read_data(self, f, entry):
        size_field = entry["_size_field"]
        stored = size_field & 0x3FFFFFFF
        f.seek(entry["offset"])
        data = _read_exact(f, stored, "文件数据 %s" % entry["path"])
        if self.ba2_type == "GNRL" and self._is_compressed(size_field):
            if len(data) < 8:
                raise ArchiveError("压缩文件数据过短: %s" % entry["path"])
            usize, csize = struct.unpack("<II", data[:8])
            data = zlib.decompress(data[8:8 + csize])
            if usize and len(data) != usize:
                warn("%s 解压后大小 %d != 声明 %d" % (entry["path"], len(data), usize))
        return data


def _read_terminated(f):
    chunks = []
    while True:
        b = f.read(1)
        if not b:
            raise ArchiveError("文件意外结束: 未找到字符串结尾")
        if b == b"\x00":
            break
        chunks.append(b)
    return b"".join(chunks)


def open_archive(path):
    with open(path, "rb") as fh:
        magic = fh.read(4)
    if magic == MAGIC_BSA:
        return BSA(path)
    if magic == MAGIC_BA2:
        return BA2(path)
    raise ArchiveError("无法识别的归档格式 (magic=%r): %s" % (magic, path))


def _match(path, pattern):
    if not pattern:
        return True
    return fnmatch.fnmatch(path.lower(), pattern.lower())


def _safe_extract_path(outdir, rel_path):
    """Resolve an archive member under outdir, rejecting traversal/absolute/drive paths."""
    parts = [p for p in rel_path.replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts or any(p.rstrip(" .") in ("", "..") or ":" in p for p in parts):
        raise ArchiveError("非法归档路径: %s" % rel_path)
    root = os.path.abspath(outdir)
    dest = os.path.abspath(os.path.join(root, *parts))
    try:
        if os.path.commonpath([root, dest]) != root:
            raise ArchiveError("归档路径越界: %s" % rel_path)
    except ValueError:
        raise ArchiveError("归档路径越界: %s" % rel_path)
    return dest


# ---------------------------------------------------------------- 命令
def cmd_info(args):
    arch = open_archive(args.archive)
    compressed = sum(1 for e in arch.entries if arch._is_compressed(e["_size_field"]))
    info = {
        "archive": os.path.abspath(args.archive),
        "type": arch.type_name,
        "file_count": len(arch.entries),
        "compressed_files": compressed,
    }
    if isinstance(arch, BSA):
        info["archive_flags"] = "0x%08x" % arch.archive_flags
        info["file_flags"] = "0x%08x" % arch.file_flags
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        for k, v in info.items():
            print("%s: %s" % (k, v))
    return 0


def cmd_list(args):
    arch = open_archive(args.archive)
    files = [{"path": e["path"],
              "size": e["_size_field"] & 0x3FFFFFFF,
              "compressed": arch._is_compressed(e["_size_field"])}
             for e in arch.entries if e["path"] and _match(e["path"], args.pattern)]
    if args.json:
        print(json.dumps({"archive": os.path.abspath(args.archive),
                          "type": arch.type_name,
                          "match_count": len(files),
                          "files": files}, ensure_ascii=False, indent=2))
    else:
        for e in files:
            print("%10d  %s  %s" % (e["size"], "z" if e["compressed"] else " ", e["path"]))
        sys.stderr.write("共 %d 个文件\n" % len(files))
    return 0


def cmd_extract(args):
    arch = open_archive(args.archive)
    outdir = args.outdir or os.path.splitext(args.archive)[0] + "_extracted"
    want = {os.path.normcase(x.replace("\\", "/")) for x in args.file} if args.file else None
    selected = [e for e in arch.entries
                if e["path"] and _match(e["path"], args.pattern)
                and (want is None or os.path.normcase(e["path"]) in want)]
    if not selected:
        msg = "没有匹配的文件 (pattern=%r, files=%r)" % (args.pattern, args.file)
        if args.json:
            print(json.dumps({"archive": os.path.abspath(args.archive),
                              "output": outdir, "extracted": 0, "skipped": 0,
                              "errors": [msg]}, ensure_ascii=False, indent=2))
        else:
            sys.stderr.write(msg + "\n")
        return 1

    extracted = skipped = 0
    errors = []
    with open(args.archive, "rb") as f:
        for i, e in enumerate(selected):
            try:
                dest = _safe_extract_path(outdir, e["path"])
            except ArchiveError as exc:
                errors.append({"path": e["path"], "error": str(exc)})
                continue
            if os.path.exists(dest) and not args.overwrite:
                skipped += 1
                continue
            try:
                data = arch.read_data(f, e)
            except Exception as exc:
                errors.append({"path": e["path"], "error": str(exc)})
                continue
            os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
            with open(dest, "wb") as out:
                out.write(data)
            extracted += 1
            if not args.json and (i % 500 == 0 or i == len(selected) - 1):
                sys.stderr.write("[%d/%d] %s\n" % (i + 1, len(selected), e["path"]))
    result = {"archive": os.path.abspath(args.archive),
              "output": os.path.abspath(outdir),
              "extracted": extracted, "skipped": skipped, "errors": errors}
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        sys.stderr.write("完成: 解压 %d, 跳过 %d, 失败 %d -> %s\n"
                         % (extracted, skipped, len(errors), outdir))
    return 0 if not errors else 1


def cmd_verify(args):
    """流式校验: 逐文件读取并解压, 检查声明大小, 不写磁盘。"""
    arch = open_archive(args.archive)
    failed = 0
    errors = []
    with open(args.archive, "rb") as f:
        for i, e in enumerate(arch.entries):
            if not e["path"]:
                continue
            try:
                data = arch.read_data(f, e)
                if not args.quick and not data:
                    raise ArchiveError("解压结果为空")
            except Exception as exc:
                failed += 1
                errors.append({"path": e["path"], "error": str(exc)})
            if not args.json and (i % 1000 == 0 or i == len(arch.entries) - 1):
                sys.stderr.write("[%d/%d] 失败=%d\n" % (i + 1, len(arch.entries), failed))
    result = {"archive": os.path.abspath(args.archive),
              "type": arch.type_name,
              "checked": len(arch.entries), "failed": failed, "errors": errors[:50]}
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        sys.stderr.write("校验完成: %d 个文件, %d 失败\n" % (len(arch.entries), failed))
    return 0 if not failed else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="bsa_extractor.py",
        description="Bethesda BSA/BA2 归档解压器 (纯 Python, 供 AI/脚本调用)")
    sub = parser.add_subparsers(dest="command")
    sub.required = True

    p = sub.add_parser("info", help="显示归档信息")
    p.add_argument("archive")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("list", help="列出归档内文件")
    p.add_argument("archive")
    p.add_argument("--pattern", default="", help="glob 过滤, 如 '*.pex' 或 'textures/*'")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("verify", help="流式校验全部文件可读可解压 (不写磁盘)")
    p.add_argument("archive")
    p.add_argument("--quick", action="store_true", help="跳过空文件检查")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("extract", help="解压文件")
    p.add_argument("archive")
    p.add_argument("outdir", nargs="?", default=None, help="输出目录 (默认 <归档名>_extracted)")
    p.add_argument("--pattern", default="", help="glob 过滤")
    p.add_argument("--file", nargs="*", default=None, help="只解压指定路径 (可多个)")
    p.add_argument("--overwrite", action="store_true", help="覆盖已存在文件")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_extract)

    args = parser.parse_args(argv)

    if not os.path.isfile(args.archive):
        sys.stderr.write("归档不存在: %s\n" % args.archive)
        return 2

    try:
        return args.func(args)
    except ArchiveError as exc:
        sys.stderr.write("错误: %s\n" % exc)
        return 1
    except OSError as exc:
        sys.stderr.write("IO 错误: %s\n" % exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
