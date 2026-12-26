"""Stingray `animation` (`0x931e336d7646cc26`) and `bones` (`0x18dead01056b72e9`) codecs.

HD2 stores every skeletal clip as a flat array of per-bone tracks addressed by **bone index**
(`animation` carries no names), so a clip is only valid for the exact skeleton layout it was
authored against. The 2026-12-08 Arrowhead patch replaced the 90-bone player skeleton with a
91-bone one (`attach_utility_slot` inserted at index 22) *and* reshuffled the remaining indices,
which is why every pre-update animation patch now drives the wrong bones ("动作排序全乱",
body parts scaling differently). This module exists to measure that mismatch and to rewrite
clips onto a different bone count/layout when the correct mapping is known.

Layout (all little-endian):

    u32 unk; u32 bone_count; f32 length_seconds; u32 file_size;
    u32 hashes_count; u32 hashes2_count; u64 hashes[hashes_count]; u64 hashes2[hashes2_count];
    u16 unk2; u8 bitmask[ceil(3*bone_count/8) rounded up to even];
    per bone: position + rotation + scale (compressed u16/u32 or raw f32 per bitmask bit);
    f32 hashes_floats[hashes_count];
    entries until a u16 terminator == 3;
    u32 copy_size; then the whole block is repeated once more followed by u32 copy_size again.

The bitmask is stored MSB-first per byte but the SDK reverses each byte before walking it, so the
effective flag order is LSB-first: `flags[3*i + 0/1/2]` = position/rotation/scale compressed.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

TYPE_ANIMATION = 0x931E336D7646CC26
TYPE_BONES = 0x18DEAD01056B72E9

_ENTRY_TERMINATOR = 3


def _decompress_position(values: list[int]) -> list[float]:
    return [(v - 32767.0) * (10.0 / 32767.0) for v in values]


def _decompress_rotation(packed: int) -> list[float]:
    first = (((packed & 0xFFC) >> 2) - 512.0) / 512.0 * 0.75
    second = (((packed & 0x3FF000) >> 12) - 512.0) / 512.0 * 0.75
    third = (((packed & 0xFFC00000) >> 22) - 512.0) / 512.0 * 0.75
    index = packed & 0x3
    largest = math.sqrt(max(0.0, 1.0 - third ** 2 - second ** 2 - first ** 2))
    if index == 0:
        return [largest, first, second, third]
    if index == 1:
        return [third, largest, first, second]
    if index == 2:
        return [second, third, largest, first]
    return [first, second, third, largest]


def _compress_position(values: list[float]) -> list[int]:
    return [max(0, min(0xFFFF, int(v * 3276.7 + 32767.0))) for v in values]


def _compress_rotation(quat: list[float]) -> int:
    """Quantize a quaternion; the largest component is implicit (decompress assumes it is positive)."""
    q = list(quat)
    index = max(range(4), key=lambda i: abs(q[i]))
    if q[index] < 0:
        q = [-x for x in q]
    packed = index & 0x3
    for slot, shift in ((1, 2), (2, 12), (3, 22)):
        value = q[(index + slot) % 4]
        quantized = max(0, min(0x3FF, int(((value / 0.75) * 512.0) + 512.0)))
        packed |= (quantized & 0x3FF) << shift
    return packed


@dataclass
class BoneState:
    compress_position: bool
    compress_rotation: bool
    compress_scale: bool
    position: list[float]
    rotation: list[float]
    scale: list[float]


@dataclass
class AnimationEntry:
    type: int  # 0 = explicit subtype block, 1/2/3 = packed scale/position/rotation
    subtype: int  # only meaningful when type == 0 (2 = sound trigger, 4/5/6 = raw pos/rot/scale)
    bone: int
    time_ms: float
    values: list[float] | None = None


@dataclass
class StingrayAnimation:
    unk: int = 0
    length: float = 0.0
    hashes: list[int] = field(default_factory=list)
    hashes2: list[int] = field(default_factory=list)
    unk2: int = 1
    states: list[BoneState] = field(default_factory=list)
    hashes_floats: list[float] = field(default_factory=list)
    entries: list[AnimationEntry] = field(default_factory=list)

    @property
    def bone_count(self) -> int:
        return len(self.states)

    def animated_bones(self) -> set[int]:
        return {e.bone for e in self.entries if e.bone >= 0}

    # ── decode ──────────────────────────────────────────────────────────────
    @classmethod
    def from_bytes(cls, buf: bytes) -> "StingrayAnimation":
        off = 0

        def take(fmt: str):
            nonlocal off
            size = struct.calcsize(fmt)
            values = struct.unpack_from(fmt, buf, off)
            off += size
            return values

        unk, bone_count, length, _file_size, hashes_count, hashes2_count = take("<IIfIII")
        hashes = list(take(f"<{hashes_count}Q")) if hashes_count else []
        hashes2 = list(take(f"<{hashes2_count}Q")) if hashes2_count else []
        (unk2,) = take("<H")

        mask_bytes = math.ceil(3 * bone_count / 8)
        if mask_bytes % 2:
            mask_bytes += 1
        mask = buf[off:off + mask_bytes]
        off += mask_bytes
        flags = [(byte >> bit) & 1 for byte in mask for bit in range(8)]

        states: list[BoneState] = []
        for i in range(bone_count):
            cp, cr, cs = flags[3 * i], flags[3 * i + 1], flags[3 * i + 2]
            if cp:
                position = _decompress_position(list(take("<3H")))
            else:
                position = list(take("<3f"))
            if cr:
                (packed,) = take("<I")
                rotation = _decompress_rotation(packed)
            else:
                rotation = list(take("<4f"))
            if cs:
                scale = _decompress_position(list(take("<3H")))
            else:
                scale = list(take("<3f"))
            states.append(BoneState(bool(cp), bool(cr), bool(cs), position, rotation, scale))

        hashes_floats = list(take(f"<{hashes_count}f")) if hashes_count else []

        entries: list[AnimationEntry] = []
        while True:
            (peek,) = struct.unpack_from("<H", buf, off)
            if peek == _ENTRY_TERMINATOR:
                off += 2
                break
            start = off
            b0, b1, b2, b3 = struct.unpack_from("<4B", buf, off)
            off += 4
            etype = (b1 & 0xC0) >> 6
            if etype == 0:
                off = start
                (subtype,) = take("<H")
                if subtype != 3:
                    (bone,) = take("<I")
                    (time_s,) = take("<f")
                    time_ms = time_s * 1000.0
                else:
                    bone, time_ms = -1, 0.0
            else:
                bone = ((b0 & 0xF0) >> 4) | ((b1 & 0x3F) << 4)
                time_ms = float(((b0 & 0x0F) << 16) | (b3 << 8) | b2)
                subtype = -1

            if etype == 3:
                (packed,) = take("<I")
                values = _decompress_rotation(packed)
            elif etype in (1, 2):
                values = _decompress_position(list(take("<3H")))
            elif subtype == 4:
                values = list(take("<3f"))
            elif subtype == 5:
                values = list(take("<4f"))
            elif subtype == 6:
                values = list(take("<3f"))
            elif subtype == 2:
                values = None
            else:
                raise ValueError(f"unsupported animation entry type/subtype {etype}/{subtype} at {start}")
            entries.append(AnimationEntry(etype, subtype, bone, time_ms, values))

        return cls(unk, length, hashes, hashes2, unk2, states, hashes_floats, entries)

    @classmethod
    def load(cls, path: str | Path) -> "StingrayAnimation":
        return cls.from_bytes(Path(path).read_bytes())

    # ── encode ──────────────────────────────────────────────────────────────
    def to_bytes(self) -> bytes:
        mask_bits = []
        for state in self.states:
            mask_bits += [state.compress_position, state.compress_rotation, state.compress_scale]
        while len(mask_bits) % 8:
            mask_bits.append(0)
        mask = bytearray()
        for i in range(0, len(mask_bits), 8):
            byte = 0
            for bit_index, flag in enumerate(mask_bits[i:i + 8]):
                if flag:
                    byte |= 1 << bit_index  # LSB-first, matching the decoder / shipped assets
            mask.append(byte)
        while len(mask) % 2:
            mask.append(0)

        body = bytearray()
        body += struct.pack("<IIf", self.unk, len(self.states), self.length)
        body += struct.pack("<I", 0)  # file_size placeholder
        body += struct.pack("<II", len(self.hashes), len(self.hashes2))
        for value in self.hashes:
            body += struct.pack("<Q", value)
        for value in self.hashes2:
            body += struct.pack("<Q", value)
        body += struct.pack("<H", self.unk2)
        body += mask

        for state in self.states:
            if state.compress_position:
                body += struct.pack("<3H", *_compress_position(state.position))
            else:
                body += struct.pack("<3f", *state.position)
            if state.compress_rotation:
                body += struct.pack("<I", _compress_rotation(state.rotation))
            else:
                body += struct.pack("<4f", *state.rotation)
            if state.compress_scale:
                body += struct.pack("<3H", *_compress_position(state.scale))
            else:
                body += struct.pack("<3f", *state.scale)

        for value in self.hashes_floats:
            body += struct.pack("<f", value)

        for entry in self.entries:
            if entry.type == 0:
                body += struct.pack("<H", entry.subtype)
                if entry.subtype != 3:
                    body += struct.pack("<If", entry.bone, entry.time_ms / 1000.0)
            else:
                packed_bone = entry.bone
                time = int(round(entry.time_ms))
                header = bytearray(4)
                header[1] |= (entry.type << 6) & 0xC0
                header[0] |= (packed_bone << 4) & 0xF0
                header[1] |= (packed_bone >> 4) & 0x3F
                header[0] |= (time >> 16) & 0x0F
                header[3] = (time >> 8) & 0xFF
                header[2] = time & 0xFF
                body += bytes(header)

            values = entry.values or []
            if entry.type == 3:
                body += struct.pack("<I", _compress_rotation(values))
            elif entry.type in (1, 2):
                body += struct.pack("<3H", *_compress_position(values))
            elif entry.subtype == 4:
                body += struct.pack("<3f", *values)
            elif entry.subtype == 5:
                body += struct.pack("<4f", *values)
            elif entry.subtype == 6:
                body += struct.pack("<3f", *values)

        body += struct.pack("<H", _ENTRY_TERMINATOR)
        copy_size = len(body)
        struct.pack_into("<I", body, 12, copy_size * 2 + 8)  # file_size (both copies + two u32)
        # The trailing copy leaves its own `file_size` field zeroed (matches shipped assets).
        tail = bytearray(body)
        struct.pack_into("<I", tail, 12, 0)
        return bytes(body) + struct.pack("<I", copy_size) + bytes(tail) + struct.pack("<I", copy_size)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.write_bytes(self.to_bytes())
        return target


@dataclass
class BoneList:
    names: list[str]
    hashes: list[int] = field(default_factory=list)
    lod_levels: list[int] = field(default_factory=list)
    unk_levels: list[float] = field(default_factory=list)

    @property
    def bone_count(self) -> int:
        return len(self.names)


def parse_bones(buf: bytes) -> BoneList:
    """Decode a `bones` asset (`u32 count; u32 lod_count; f32[lod]; u32 hashes[]; u32 lod[]; names`)."""
    count, lod_count = struct.unpack_from("<II", buf, 0)
    off = 8
    unk_levels = list(struct.unpack_from(f"<{lod_count}f", buf, off)) if lod_count else []
    off += 4 * lod_count
    hashes = list(struct.unpack_from(f"<{count}I", buf, off)) if count else []
    off += 4 * count
    lod_levels = list(struct.unpack_from(f"<{lod_count}I", buf, off)) if lod_count else []
    off += 4 * lod_count
    names = [part.decode("utf-8", "replace") for part in buf[off:].split(b"\x00") if part]
    return BoneList(names, hashes, lod_levels, unk_levels)


def animation_bone_count(buf: bytes) -> int:
    """Bone count from an `animation` header (cheap, no full decode)."""
    return struct.unpack_from("<I", buf, 4)[0]


def animation_mask_is_uniform(buf: bytes) -> bool:
    """True when every state in the clip uses the same compression flags.

    Shipping content is always uniform (vanilla clips are all-compressed, Blender-exported mod clips
    are all-raw), so this is the cheapest "will the engine load it" smell test we have.
    """
    bone_count = animation_bone_count(buf)
    hashes_count, hashes2_count = struct.unpack_from("<II", buf, 16)
    off = 24 + 8 * (hashes_count + hashes2_count) + 2
    size = math.ceil(3 * bone_count / 8)
    if size % 2:
        size += 1
    mask = buf[off:off + size]
    used_bits = 3 * bone_count
    bits = [((mask[i] >> b) & 1) for i in range(len(mask)) for b in range(8) if i * 8 + b < used_bits]
    return not (any(bits) and not all(bits))


def validate_animation(data: bytes, expect_bones: int | None = None) -> list[str]:
    """Structural checks a clip must pass before it is packed into a patch. Returns problem strings."""
    problems: list[str] = []
    try:
        bone_count = animation_bone_count(data)
    except Exception as exc:  # noqa: BLE001 - report, never raise from a validator
        return [f"decode failed: {type(exc).__name__}: {exc}"]
    if expect_bones is not None and bone_count != expect_bones:
        problems.append(f"bone_count {bone_count} != skeleton {expect_bones}")
    try:
        anim = StingrayAnimation.from_bytes(data)
    except Exception as exc:  # noqa: BLE001 - report, never raise from a validator
        return problems + [f"decode failed: {type(exc).__name__}: {exc}"]
    if len(anim.states) != bone_count:
        problems.append(f"decoded {len(anim.states)} states for bone_count {bone_count}")
    if not animation_mask_is_uniform(data):
        problems.append("mixed compression mask (no shipped asset mixes compressed and raw states)")
    for entry in anim.entries:
        if entry.bone >= bone_count:
            problems.append(f"entry bone {entry.bone} out of range ({bone_count})")
            break
    if anim.to_bytes() != data:
        problems.append("encode/decode round-trip is not byte-exact")
    return problems


def bones_bone_count(buf: bytes) -> int:
    return struct.unpack_from("<I", buf, 0)[0]


def remap_animation(
    anim: StingrayAnimation,
    mapping: dict[int, int],
    target_bone_count: int,
    donor: StingrayAnimation | None = None,
) -> StingrayAnimation:
    """Rewrite a clip onto a different bone layout.

    `mapping` translates the clip's bone indices into the target skeleton; bones without an entry
    keep the donor clip's state (the shipped rest pose) and lose their tracks, so they stay static
    instead of driving a wrong bone.

    Two invariants keep the result loadable by the engine, both learned from shipping content:

    * **Every state must use one uniform compression flag triple.** No shipped asset
      (vanilla or mod) ever mixes compressed and raw states — the flag bitmask is only ever
      all-zero or all-ones. The remapped clip keeps the source clip's triple (or falls back to
      all-raw when the source itself is mixed); donor and default states are emitted under that
      same triple. A single compressed bone among raw ones produces a mixed mask whose bit order
      the engine has never been observed to accept; the resource then fails to load and the emote
      plays nothing.
    * **Entry order is preserved verbatim.** The engine accepts the game's own type-grouped layout
      and the 30 fps time-sorted layout the Blender exporter writes, so there is nothing to gain
      from re-sorting and everything to lose: re-ordering is a deviation from a file that is known
      to load.
    """
    flags: tuple[bool, bool, bool] | None = None
    if anim.states:
        first = (
            anim.states[0].compress_position,
            anim.states[0].compress_rotation,
            anim.states[0].compress_scale,
        )
        if all(
            (s.compress_position, s.compress_rotation, s.compress_scale) == first
            for s in anim.states
        ):
            flags = first
    if flags is None:
        flags = (False, False, False)
    cp, cr, cs = flags

    states: list[BoneState | None] = [None] * target_bone_count
    for old_index, state in enumerate(anim.states):
        new_index = mapping.get(old_index)
        if new_index is None or not 0 <= new_index < target_bone_count:
            continue
        states[new_index] = BoneState(
            cp, cr, cs,
            list(state.position),
            list(state.rotation),
            list(state.scale),
        )
    for index in range(target_bone_count):
        if states[index] is not None:
            continue
        if donor is not None and index < len(donor.states):
            src = donor.states[index]
            states[index] = BoneState(
                cp, cr, cs,
                list(src.position), list(src.rotation), list(src.scale),
            )
        else:
            states[index] = BoneState(cp, cr, cs, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0])

    entries: list[AnimationEntry] = []
    for entry in anim.entries:
        new_index = mapping.get(entry.bone)
        if new_index is None or not 0 <= new_index < target_bone_count:
            continue
        entries.append(AnimationEntry(entry.type, entry.subtype, new_index, entry.time_ms,
                                      list(entry.values) if entry.values else None))

    return StingrayAnimation(
        unk=anim.unk,
        length=anim.length,
        hashes=list(anim.hashes),
        hashes2=list(anim.hashes2),
        unk2=anim.unk2,
        states=states,  # type: ignore[arg-type]
        hashes_floats=list(anim.hashes_floats),
        entries=entries,
    )


def extract_vanilla_animation(
    hd2mod_exe: str | Path,
    game_data_dir: str | Path,
    file_id: int,
    out_dir: str | Path,
) -> StingrayAnimation | None:
    """Pull the shipped clip with `file_id` out of the game data (donor rest states / comparison)."""
    import subprocess

    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            str(hd2mod_exe), "gamedata", "extract", "asset",
            f"{TYPE_ANIMATION:016x}", f"{file_id:016x}",
            "--game-data", str(game_data_dir), "--output", str(target),
            "--overwrite", "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    path = target / f"animation_0x{file_id:016x}.toc"
    if not path.is_file():
        return None
    try:
        return StingrayAnimation.from_bytes(path.read_bytes())
    except Exception:
        return None


def repack_patch(patch_path: str | Path, replacements: dict[int, bytes], output_dir: str | Path) -> Path:
    """Copy a `.patch_N` and swap the payload of selected file ids, keeping header/entry flags."""
    from .ias_exporter import PatchEntryPayload, parse_patch_toc, write_patch_triad

    source = Path(patch_path)
    header, _offset, payloads = parse_patch_toc(source)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / source.name
    write_patch_triad(
        target,
        header,
        [
            PatchEntryPayload(
                file_id=p.file_id,
                type_id=p.type_id,
                toc_data=replacements.get(p.file_id, p.toc_data),
                stream_data=p.stream_data,
                gpu_data=p.gpu_data,
                unk1=p.unk1,
                unk2=p.unk2,
                unk3=p.unk3,
                unk4=p.unk4,
            )
            for p in payloads
        ],
    )
    for suffix in (".gpu_resources", ".stream"):
        sidecar = source.parent / f"{source.name}{suffix}"
        if sidecar.is_file():
            (out_dir / f"{source.name}{suffix}").write_bytes(sidecar.read_bytes())
    return target


def scan_animation_patches(library_root: str | Path, expect_bones: int = 91) -> list[dict]:
    """Walk a mod library and report every `animation` / `bones` payload with its bone count.

    A clip is only usable when its bone count matches a skeleton the game will actually use: either
    the installed player skeleton (`expect_bones`) or a skeleton the same mod ships itself (custom
    character replacements carry their own `bones` asset and stay self-consistent). Anything else
    addresses the wrong bones — exactly what the 2026-12-08 90 -> 91 bone re-sort did to every
    pre-update pose/animation mod.
    """
    from .ias_exporter import parse_patch_toc

    root = Path(library_root)
    rows: list[dict] = []
    for patch_path in sorted(root.rglob("*.patch_*")):
        if not patch_path.is_file() or patch_path.name.endswith((".gpu_resources", ".stream")):
            continue
        mod = patch_path.parent.name
        try:
            _header, _offset, payloads = parse_patch_toc(patch_path)
        except Exception as exc:  # malformed / unsupported patch: report, do not abort the scan
            rows.append({"mod": mod, "patch": patch_path.name, "kind": "patch",
                         "error": f"{type(exc).__name__}: {exc}"})
            continue
        for entry in payloads:
            if entry.type_id not in (TYPE_ANIMATION, TYPE_BONES):
                continue
            data = entry.toc_data
            if entry.type_id == TYPE_BONES:
                try:
                    bcount = bones_bone_count(data)
                except Exception as exc:
                    rows.append({"mod": mod, "patch": patch_path.name, "kind": "bones",
                                 "fileId": entry.file_id,
                                 "error": f"{type(exc).__name__}: {exc}"})
                    continue
                rows.append({"mod": mod, "patch": patch_path.name, "kind": "bones",
                             "fileId": entry.file_id, "boneCount": bcount})
                continue
            try:
                anim = StingrayAnimation.from_bytes(data)
            except Exception as exc:
                try:
                    bcount = animation_bone_count(data)
                except Exception:
                    bcount = -1
                rows.append({"mod": mod, "patch": patch_path.name, "kind": "animation",
                             "fileId": entry.file_id, "boneCount": bcount,
                             "error": f"{type(exc).__name__}: {exc}"})
                continue
            rows.append({"mod": mod, "patch": patch_path.name, "kind": "animation",
                         "fileId": entry.file_id, "boneCount": anim.bone_count,
                         "duration": round(anim.length, 3), "entries": len(anim.entries),
                         "animatedBones": len(anim.animated_bones())})

    own_skeletons: dict[str, set[int]] = {}
    for row in rows:
        if row["kind"] == "bones" and "boneCount" in row:
            own_skeletons.setdefault(row["mod"], set()).add(row["boneCount"])
    for row in rows:
        if row["kind"] != "animation":
            continue
        count = row["boneCount"]
        if count == expect_bones:
            row["status"] = "player"
        elif count in own_skeletons.get(row["mod"], set()):
            row["status"] = "custom-rig"
        else:
            row["status"] = "outdated"
        row["outdated"] = row["status"] == "outdated"
    return rows

