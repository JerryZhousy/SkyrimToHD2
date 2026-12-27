"""MO2 virtual filesystem resolver, ESP ARMA / BodySlide OSP outfit discovery, and BSA lookup."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import struct
from typing import Any
import xml.etree.ElementTree as ET
import zlib

from .config import ProjectConfig

try:
    import bethkit as _bethkit  # type: ignore
except ImportError:
    _bethkit = None


def _norm_rel(path: str) -> str:
    s = path.strip().replace("/", "\\").lstrip("\\")
    while s.lower().startswith("data\\"):
        s = s[5:]
    return s


def _strip_nif_weight(rel_path: str) -> str:
    """Normalize a Skyrim mesh path to lowercase stem without _0/_1 suffix for matching."""
    s = _norm_rel(rel_path).lower()
    if s.endswith(".nif"):
        s = s[:-4]
    if s.endswith("_0") or s.endswith("_1"):
        s = s[:-2]
    return s


@dataclass
class EspOutfitVariant:
    """Alternate texture binding from Skyrim ESP ARMA/TXST sharing the same NIF."""
    arma_edid: str
    armo_name: str
    model_rel: str
    model_stem_key: str
    txst_edids: list[str]
    shape_textures: dict[str, dict[int, str]]  # shape_name -> {slot_idx: tex_rel_path}

    @property
    def preview_diffuse(self) -> str:
        for slots in self.shape_textures.values():
            if 0 in slots and slots[0]:
                return slots[0]
        return ""


def _iter_esp_records_fallback(esp_path: Path):
    """Pure-Python fallback yielding (sig, flags, form_id, subrecords) from ESP/ESL/ESM or headerless blobs."""
    data = esp_path.read_bytes()
    n = len(data)

    def walk(start: int, end: int):
        p = start
        while p + 24 <= end:
            sig = data[p : p + 4]
            size = struct.unpack_from("<I", data, p + 4)[0]
            if sig == b"GRUP":
                if size < 24 or p + size > end:
                    break
                yield from walk(p + 24, p + size)
                p += size
                continue
            flags, form_id = struct.unpack_from("<II", data, p + 8)
            rec_start = p + 24
            rec_end = rec_start + size
            if rec_end > end:
                break
            payload = data[rec_start:rec_end]
            if flags & 0x00040000:  # compressed record
                if len(payload) >= 4:
                    try:
                        payload = zlib.decompress(payload[4:])
                    except zlib.error:
                        payload = b""
                else:
                    payload = b""
            subs: list[tuple[bytes, bytes]] = []
            sp = 0
            pn = len(payload)
            while sp + 6 <= pn:
                ssig = payload[sp : sp + 4]
                slen = struct.unpack_from("<H", payload, sp + 4)[0]
                sp += 6
                if ssig == b"XXXX" and slen == 4 and sp + 4 <= pn:
                    ext_len = struct.unpack_from("<I", payload, sp)[0]
                    sp += 4
                    if sp + 6 <= pn:
                        ssig = payload[sp : sp + 4]
                        sp += 6
                        slen = ext_len
                subs.append((ssig, payload[sp : sp + slen]))
                sp += slen
            yield sig, flags, form_id, subs
            p = rec_end

    yield from walk(0, n)


def _iter_esp_records(esp_path: Path):
    """Yield (sig, flags, form_id, subrecords) from a Skyrim ESP/ESL/ESM file via bethkit or fallback."""
    if _bethkit is not None:
        try:
            with open(esp_path, "rb") as fp:
                magic = fp.read(4)
        except OSError:
            magic = b""
        if magic == b"TES4":
            for game in (_bethkit.Game.SKYRIM_SE, _bethkit.Game.SKYRIM_LE):
                try:
                    with _bethkit.Plugin.open(esp_path, game) as plugin:
                        def walk_groups(groups):
                            for g in groups:
                                for i in range(g.child_count):
                                    if g.child_is_record(i):
                                        r = g.child_as_record(i)
                                        subs = [
                                            (r.subrecord_at(j).signature, r.subrecord_at(j).raw_bytes)
                                            for j in range(r.subrecord_count())
                                        ]
                                        yield r.signature, r.flags, r.form_id, subs
                                    else:
                                        yield from walk_groups([g.child_as_group(i)])

                        yield from walk_groups(plugin.groups)
                    return
                except Exception:
                    continue
    yield from _iter_esp_records_fallback(esp_path)


def _decode_cstr(raw: bytes) -> str:
    payload = raw.split(b"\x00", 1)[0]
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError:
        text = payload.decode("cp1252", errors="replace")
    return text.strip()


def _parse_alt_textures_subrecord(raw: bytes) -> list[tuple[str, int, int]]:
    """Parse MO3S/MO2S alternate texture array -> list of (shape_name, txst_form_id, 3d_index)."""
    if not raw or len(raw) < 4:
        return []
    cnt = struct.unpack_from("<I", raw, 0)[0]
    off = 4
    out: list[tuple[str, int, int]] = []
    for _ in range(cnt):
        if off + 4 > len(raw):
            break
        nlen = struct.unpack_from("<I", raw, off)[0]
        off += 4
        if off + nlen + 8 > len(raw):
            break
        sname = _decode_cstr(raw[off : off + nlen])
        off += nlen
        tfid, tidx = struct.unpack_from("<II", raw, off)
        off += 8
        out.append((sname, tfid, tidx))
    return out


def parse_esp_outfit_variants(esp_path: Path) -> list[EspOutfitVariant]:
    """Parse TXST, ARMA (MOD3/MO3S), and ARMO FULL names to discover same-NIF color/texture variants."""
    txst_map: dict[int, tuple[str, dict[int, str]]] = {}
    arma_recs: list[tuple[int, str, str, list[tuple[str, int, int]]]] = []
    arma_to_armo_name: dict[int, str] = {}

    for sig, _flags, fid, subs in _iter_esp_records(esp_path):
        if sig == b"TXST":
            edid = ""
            slots: dict[int, str] = {}
            for ssig, sub in subs:
                if ssig == b"EDID":
                    edid = _decode_cstr(sub)
                elif len(ssig) == 4 and ssig.startswith(b"TX0") and ssig[3:4].isdigit():
                    tex = _norm_rel(_decode_cstr(sub))
                    if tex:
                        if not tex.lower().startswith("textures\\"):
                            tex = "textures\\" + tex
                        slots[int(ssig[3:4].decode("ascii"))] = tex
            txst_map[fid] = (edid, slots)
        elif sig == b"ARMA":
            edid = ""
            mod3 = ""
            mod2 = ""
            mo3s = b""
            mo2s = b""
            for ssig, sub in subs:
                if ssig == b"EDID":
                    edid = _decode_cstr(sub)
                elif ssig == b"MOD3":
                    mod3 = _decode_cstr(sub)
                elif ssig == b"MOD2":
                    mod2 = _decode_cstr(sub)
                elif ssig == b"MO3S":
                    mo3s = sub
                elif ssig == b"MO2S":
                    mo2s = sub
            chosen = mod3 or mod2
            if chosen:
                rel = _norm_rel(chosen)
                if not rel.lower().startswith("meshes\\"):
                    rel = "meshes\\" + rel
                alts = _parse_alt_textures_subrecord(mo3s if mod3 else mo2s)
                arma_recs.append((fid, edid, rel, alts))
        elif sig == b"ARMO":
            full_name = ""
            modls: list[int] = []
            for ssig, sub in subs:
                if ssig == b"FULL" and len(sub) > 1:
                    cand = _decode_cstr(sub)
                    if cand and not all(ord(c) < 32 for c in cand):
                        full_name = cand
                elif ssig == b"MODL" and len(sub) == 4:
                    modls.append(struct.unpack_from("<I", sub, 0)[0])
            if full_name:
                for afid in modls:
                    arma_to_armo_name.setdefault(afid, full_name)

    variants: list[EspOutfitVariant] = []
    for afid, edid, rel, alts in arma_recs:
        if not alts:
            continue
        shape_textures: dict[str, dict[int, str]] = {}
        tx_edids: list[str] = []
        for sname, tfid, _tidx in alts:
            tx_info = txst_map.get(tfid)
            if not tx_info:
                continue
            tx_edid, slots = tx_info
            if not slots:
                continue
            if tx_edid and tx_edid not in tx_edids:
                tx_edids.append(tx_edid)
            shape_textures[sname] = dict(slots)
        if shape_textures:
            variants.append(EspOutfitVariant(
                arma_edid=edid or f"ARMA_{afid:08X}",
                armo_name=arma_to_armo_name.get(afid, ""),
                model_rel=rel,
                model_stem_key=_strip_nif_weight(rel),
                txst_edids=tx_edids,
                shape_textures=shape_textures,
            ))
    return variants


def _parse_esp_arma_female_models(esp_path: Path) -> list[str]:
    """Extract female worn model paths (ARMA -> MOD3, fallback MOD2) from a Skyrim ESP/ESL/ESM."""
    results: list[str] = []
    for sig, _flags, _fid, subs in _iter_esp_records(esp_path):
        if sig != b"ARMA":
            continue
        mod3 = ""
        mod2 = ""
        for ssig, sub in subs:
            if ssig == b"MOD3":
                mod3 = _decode_cstr(sub)
            elif ssig == b"MOD2":
                mod2 = _decode_cstr(sub)
        chosen = mod3 or mod2
        if chosen:
            rel = _norm_rel(chosen)
            if not rel.lower().startswith("meshes\\"):
                rel = "meshes\\" + rel
            results.append(rel)

    seen: set[str] = set()
    unique: list[str] = []
    for r in results:
        k = r.lower()
        if k not in seen:
            seen.add(k)
            unique.append(r)
    return unique


def _parse_osp_outputs(mod_dir: Path) -> list[tuple[str, Path | None]]:
    """Parse BodySlide .osp XML files to find (expected_rel_nif_stem, shapedata_fallback_path)."""
    out: list[tuple[str, Path | None]] = []
    seen: set[str] = set()
    slider_dir = mod_dir / "CalienteTools" / "BodySlide" / "SliderSets"
    if not slider_dir.is_dir():
        return out
    shapedata_root = mod_dir / "CalienteTools" / "BodySlide" / "ShapeData"
    for osp in sorted(slider_dir.glob("*.osp")):
        try:
            tree = ET.parse(osp)
            root = tree.getroot()
        except ET.ParseError:
            continue
        for sset in root.findall(".//SliderSet"):
            data_folder = (sset.findtext("DataFolder") or "").strip()
            src_file = (sset.findtext("SourceFile") or "").strip()
            out_path = (sset.findtext("OutputPath") or "").strip()
            out_file = (sset.findtext("OutputFile") or "").strip()
            if not out_path or not out_file:
                continue
            # Skip male/1stperson sets if female equivalent exists
            low_name = (sset.attrib.get("name", "") + " " + out_file + " " + out_path).lower()
            out_path_norm = "\\" + out_path.replace("/", "\\").strip("\\").lower() + "\\"
            if any(k in low_name for k in ("1stperson", "firstperson", "_m.nif")) or "\\male\\" in out_path_norm:
                continue
            rel_stem = _norm_rel(f"{out_path}\\{out_file}")
            if not rel_stem.lower().startswith("meshes\\"):
                rel_stem = "meshes\\" + rel_stem
            fallback = None
            if data_folder and src_file:
                cand = shapedata_root / data_folder / src_file
                if cand.is_file():
                    fallback = cand
            k = rel_stem.lower()
            if k not in seen:
                seen.add(k)
                out.append((rel_stem, fallback))
    return out


def _nif_weight_suffix(weight: str | float | int) -> str:
    """Normalize a weight spec ('0', '1', or continuous '0'..'100') to Skyrim NIF suffix '0' or '1'."""
    s = str(weight).strip()
    if s in ("0", "1"):
        return s
    try:
        v = float(s)
        frac = (v / 100.0) if v > 1.0 else v
        return "0" if frac < 0.5 else "1"
    except ValueError:
        return "1"


def _apply_weight_variant(rel_path: str, weight: str) -> list[str]:
    """Return candidate relative paths preferring requested weight (_1.nif or _0.nif)."""
    w = _nif_weight_suffix(weight)
    low = rel_path.lower()
    if low.endswith(".nif"):
        stem = rel_path[:-4]
    else:
        stem = rel_path
    if stem.endswith("_0") or stem.endswith("_1"):
        base = stem[:-2]
        other = "0" if w == "1" else "1"
        return [f"{base}_{w}.nif", f"{base}_{other}.nif", f"{base}.nif"]
    other = "0" if w == "1" else "1"
    return [f"{stem}_{w}.nif", f"{stem}.nif", f"{stem}_{other}.nif"]


def _is_ignored_nif(path: Path) -> bool:
    s = str(path).replace("\\", "/").lower()
    name = s.rsplit("/", 1)[-1]
    if "bodyslide" in s or "shapedata" in s:
        return True
    if "/gnd/" in s or name.endswith("_gnd.nif") or name.endswith("_go.nif") or name.endswith("gnd.nif"):
        return True
    if "1stperson" in s or "firstperson" in s or "/male/" in s:
        return True
    return False


@dataclass
class DiscoveredOutfitPart:
    label: str
    path: Path
    source: str  # "esp" | "osp" | "scan" | "explicit"


class BsaArchiveReader:
    """Unified BSA archive reader backed by bethkit (primary) or bundled bsa_extractor.py (fallback)."""

    def __init__(self, bsa_path: Path, mo2_root: Path | None = None) -> None:
        self.bsa_path = bsa_path
        self._beth_arc: Any = None
        self._legacy_arc: Any = None
        self._entry_map: dict[str, Any] = {}

        if _bethkit is not None:
            try:
                arc = _bethkit.Archive.open(bsa_path)
                self._beth_arc = arc
                self._entry_map = {
                    e.path.replace("\\", "/").lower(): e.path for e in arc.entries()
                }
                return
            except Exception:
                self._beth_arc = None
                self._entry_map = {}

        from . import bsa_extractor as be

        arc = be.open_archive(str(bsa_path))
        self._legacy_arc = arc
        self._entry_map = {
            e["path"].replace("\\", "/").lower(): e for e in arc.entries
        }

    @property
    def is_open(self) -> bool:
        return self._beth_arc is not None or self._legacy_arc is not None

    def keys(self):
        return self._entry_map.keys()

    def __contains__(self, norm_rel_lower: str) -> bool:
        return norm_rel_lower in self._entry_map

    def read(self, norm_rel_lower: str) -> bytes:
        entry = self._entry_map[norm_rel_lower]
        if self._beth_arc is not None:
            return self._beth_arc.extract(entry)
        with open(self.bsa_path, "rb") as bfp:
            return self._legacy_arc.read_data(bfp, entry)

    def close(self) -> None:
        if self._beth_arc is not None:
            try:
                self._beth_arc.close()
            except Exception:
                pass
            self._beth_arc = None
        self._legacy_arc = None

    def __enter__(self) -> "BsaArchiveReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def open_bsa_archive(bsa_path: Path, mo2_root: Path | None = None) -> BsaArchiveReader | None:
    """Open a `.bsa` archive via bethkit or bundled `bsa_extractor.py` fallback."""
    try:
        reader = BsaArchiveReader(bsa_path, mo2_root=mo2_root)
        if reader.is_open:
            return reader
        reader.close()
    except Exception:
        pass
    return None


class Mo2Vfs:
    """Case-insensitive MO2 VFS resolver honoring overwrite + outfit mod + active modlist.txt."""

    def __init__(self, cfg: ProjectConfig) -> None:
        self.cfg = cfg
        self.mo2_root = Path(cfg.paths.mo2_root) if cfg.paths.mo2_root else Path()
        self.search_roots: list[Path] = []
        self._dir_cache: dict[Path, dict[str, Path]] = {}
        self._build_roots()

    def _build_roots(self) -> None:
        roots: list[Path] = []
        seen: set[str] = set()

        def add_root(p: Path) -> None:
            if not p or not p.is_dir():
                return
            k = str(p.resolve()).lower()
            if k not in seen:
                seen.add(k)
                roots.append(p)

        # 1. Overwrite has highest priority in MO2 (where BodySlide writes built _1.nif!)
        if self.cfg.paths.mo2_root and self.mo2_root.is_dir():
            add_root(self.mo2_root / "overwrite")

        # 2. Target outfit mod (always high priority even if not currently enabled in MO2!)
        if self.cfg.outfit.mod_dir:
            add_root(Path(self.cfg.outfit.mod_dir))

        # 3. CharGen head's parent mod if inside MO2
        if self.cfg.head.chargen_nif:
            hp = Path(self.cfg.head.chargen_nif)
            for parent in hp.parents:
                if (parent / "Textures").is_dir() or (parent / "textures").is_dir():
                    add_root(parent)
                    break

        # 4. Active MO2 profile modlist.txt (highest priority first — top of modlist.txt wins in MO2!)
        modlist = self._find_modlist()
        if modlist and modlist.is_file():
            mods_dir = self.mo2_root / "mods"
            for line in modlist.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if line.startswith("+"):
                    mname = line[1:]
                    add_root(mods_dir / mname)

        # 5. Erin Race, 3BA body, XPMSSE fallbacks (if not already enabled higher in modlist.txt)
        for p_str in (self.cfg.paths.erin_mod, self.cfg.paths.body_3ba_mod, self.cfg.paths.xpmsse_mod):
            if p_str:
                add_root(Path(p_str))

        # 6. Skyrim Data folder fallback if configured or auto-detected
        if self.cfg.paths.skyrim_data:
            add_root(Path(self.cfg.paths.skyrim_data))

        self.search_roots = roots

    def _find_modlist(self) -> Path | None:
        if not self.cfg.paths.mo2_root:
            return None
        profiles_dir = self.mo2_root / "profiles"
        if not profiles_dir.is_dir():
            return None
        if self.cfg.paths.mo2_profile:
            cand = profiles_dir / self.cfg.paths.mo2_profile / "modlist.txt"
            if cand.is_file():
                return cand
        # Check ModOrganizer.ini for selected_profile
        ini = self.mo2_root / "ModOrganizer.ini"
        if ini.is_file():
            for line in ini.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip().startswith("selected_profile="):
                    raw = line.split("=", 1)[1].strip()
                    # May look like @ByteArray(...)
                    if raw.startswith("@ByteArray(") and raw.endswith(")"):
                        raw = raw[11:-1]
                    cand = profiles_dir / raw / "modlist.txt"
                    if cand.is_file():
                        return cand
        # Fallback: largest modlist.txt
        cands = list(profiles_dir.glob("*/modlist.txt"))
        if cands:
            return max(cands, key=lambda p: p.stat().st_size)
        return None

    def resolve(
        self,
        rel_path: str,
        extra_roots: list[Path] | None = None,
        allow_basename_fallback: bool = True,
        *,
        allow_direct_path: bool = True,
    ) -> Path | None:
        """Resolve a Skyrim relative path (e.g. textures\\... or meshes\\...) through MO2 VFS."""
        if not rel_path:
            return None
        # Handle direct absolute or workspace-relative file path (e.g. baked face PNG or BSA cache)
        if allow_direct_path:
            p_abs = Path(rel_path)
            if p_abs.is_file() and not any(
                part not in ("", ".")
                and part.rstrip(" .") in ("", "..")
                for part in str(rel_path).replace("\\", "/").split("/")
            ):
                return p_abs.resolve()

        raw_slash = rel_path.strip().replace("\\", "/")
        if raw_slash.startswith("/") or re.match(r"^[A-Za-z]:", raw_slash):
            return None
        rel = _norm_rel(rel_path)
        rel_slash = rel.replace("\\", "/")
        rel_parts = [p for p in rel_slash.split("/") if p not in ("", ".")]
        if (
            not rel_parts
            or any(p.rstrip(" .") in ("", "..") or ":" in p for p in rel_parts)
        ):
            return None
        rel_variants = [rel]
        low = rel.lower()
        if not low.startswith("textures\\") and low.endswith(".dds"):
            rel_variants.append("textures\\" + rel)
        if not low.startswith("meshes\\") and low.endswith(".nif"):
            rel_variants.append("meshes\\" + rel)

        roots = list(extra_roots or []) + self.search_roots
        for root in roots:
            for rv in rel_variants:
                cand = root / rv.replace("\\", "/")
                if cand.is_file():
                    return cand

        # Basename fallback for relocated eye/hair/skin DDS textures across MO2 mods
        if allow_basename_fallback and low.endswith(".dds"):
            hit = self._resolve_dds_by_basename(Path(rel.replace("\\", "/")).name.lower(), low)
            if hit is not None:
                return hit
        return None

    def _resolve_dds_by_basename(self, fname_low: str, full_rel_low: str) -> Path | None:
        """Lazily index eye/head/common DDS filenames when exact folder moved between Skyrim mod packs."""
        # Prioritize mods whose folder name hints at eyes/character/face/hair before full scan
        is_eye = "eye" in full_rel_low or "eye" in fname_low
        cache_key = (fname_low, is_eye)
        if not hasattr(self, "_dds_basename_cache"):
            self._dds_basename_cache: dict[tuple[str, bool], Path | None] = {}
        if cache_key in self._dds_basename_cache:
            return self._dds_basename_cache[cache_key]
        best: Path | None = None
        # Search in priority roots that have a textures dir
        priority_roots = []
        other_roots = []
        for r in self.search_roots:
            td = r / "textures"
            if not td.is_dir():
                continue
            rn = r.name.lower()
            if is_eye and any(k in rn for k in ("eye", "眼", "erin", "艾琳", "美化", "vigilant", "head", "npc", "mikan", "kala")):
                priority_roots.append(td)
            else:
                other_roots.append(td)

        for td in priority_roots + other_roots[:120]:
            try:
                for cand in td.rglob(fname_low):
                    if cand.is_file():
                        best = cand
                        break
            except OSError:
                continue
            if best is not None:
                break

        self._dds_basename_cache[cache_key] = best
        return best

    def resolve_from_bsa(
        self,
        rel_path: str,
        extra_bsa_dirs: list[Path] | None = None,
        cache_dir: Path | None = None,
    ) -> Path | None:
        """Extract a Skyrim asset from `.bsa` archives in MO2 via bethkit (or `bsa_extractor.py` fallback)."""
        if not rel_path:
            return None
        rel = _norm_rel(rel_path).replace("\\", "/").lower()
        if not rel.startswith(("meshes/", "textures/")):
            if rel.endswith(".dds"):
                rel = "textures/" + rel
            elif rel.endswith(".nif"):
                rel = "meshes/" + rel
        if any(
            p.rstrip(" .") in ("", "..") or ":" in p
            for p in rel.split("/")
        ):
            return None

        if cache_dir is not None:
            cached = cache_dir / Path(rel)
            if cached.is_file():
                return cached

        if not hasattr(self, "_bsa_index_cache"):
            self._bsa_index_cache: dict[str, BsaArchiveReader | None] = {}

        dirs_to_check = list(extra_bsa_dirs or []) + self.search_roots
        seen_bsas: set[str] = set()
        for d in dirs_to_check:
            if not d.is_dir():
                continue
            for bsa in sorted(d.glob("*.bsa")):
                k = str(bsa.resolve()).lower()
                if k in seen_bsas:
                    continue
                seen_bsas.add(k)
                if k not in self._bsa_index_cache:
                    self._bsa_index_cache[k] = open_bsa_archive(bsa, mo2_root=self.mo2_root)
                arc = self._bsa_index_cache[k]
                if arc is not None and rel in arc:
                    raw = arc.read(rel)
                    out_dir = cache_dir or (Path.cwd() / "_bsa_cache")
                    out_p = out_dir / Path(rel)
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_bytes(raw)
                    return out_p
        return None

    def resolve_skeleton(self) -> Path:
        if self.cfg.body.custom_skeleton_nif:
            p = Path(self.cfg.body.custom_skeleton_nif)
            if p.is_file():
                return p
        if self.cfg.body.preset.lower() == "erin" and self.cfg.paths.erin_mod:
            erin_skel = Path(self.cfg.paths.erin_mod) / "Meshes" / "actors" / "Erin" / "skeletonbeast_female.nif"
            if erin_skel.is_file():
                return erin_skel
        if self.cfg.paths.xpmsse_mod:
            xp = Path(self.cfg.paths.xpmsse_mod) / "meshes" / "actors" / "character" / "character assets female" / "skeleton_female.nif"
            if xp.is_file():
                return xp
        found = self.resolve(
            r"meshes\actors\character\character assets female\skeleton_female.nif",
            allow_direct_path=False,
        )
        if found:
            return found
        raise FileNotFoundError("Cannot locate skeleton_female.nif in XPMSSE / MO2.")

    def resolve_body_nifs(self) -> dict[str, Path]:
        """Return dict of {'body': Path, 'hands': Path, 'feet': Path} per preset (3ba / erin / none)."""
        preset = self.cfg.body.preset.lower()
        w = _nif_weight_suffix(self.cfg.body.weight)
        if preset == "none":
            return {}

        out: dict[str, Path] = {}
        if preset == "erin":
            erin_dir = (Path(self.cfg.paths.erin_mod) / "Meshes" / "actors" / "Erin") if self.cfg.paths.erin_mod else None
            body = Path(self.cfg.body.custom_body_nif) if self.cfg.body.custom_body_nif else (erin_dir / f"femalebody_{w}.nif" if erin_dir else None)
            hands = Path(self.cfg.body.custom_hands_nif) if self.cfg.body.custom_hands_nif else (erin_dir / f"FemaleHands_{w}.nif" if erin_dir else None)
            feet = Path(self.cfg.body.custom_feet_nif) if self.cfg.body.custom_feet_nif else (erin_dir / f"FemaleFeet_{w}.nif" if erin_dir else None)
            if body is not None and body.is_file():
                out["body"] = body
            if self.cfg.body.include_hands and hands is not None and hands.is_file():
                out["hands"] = hands
            if self.cfg.body.include_feet and feet is not None and feet.is_file():
                out["feet"] = feet
            return out

        # Default: 3BA (prefer overwrite BodySlide output first, then 3BA mod)
        if self.cfg.body.custom_body_nif and Path(self.cfg.body.custom_body_nif).is_file():
            out["body"] = Path(self.cfg.body.custom_body_nif)
        else:
            b = self.resolve(rf"meshes\actors\character\character assets\femalebody_{w}.nif", allow_direct_path=False)
            if b:
                out["body"] = b
        if self.cfg.body.include_hands:
            if self.cfg.body.custom_hands_nif and Path(self.cfg.body.custom_hands_nif).is_file():
                out["hands"] = Path(self.cfg.body.custom_hands_nif)
            else:
                h = self.resolve(rf"meshes\actors\character\character assets\femalehands_{w}.nif", allow_direct_path=False)
                if h:
                    out["hands"] = h
        if self.cfg.body.include_feet:
            if self.cfg.body.custom_feet_nif and Path(self.cfg.body.custom_feet_nif).is_file():
                out["feet"] = Path(self.cfg.body.custom_feet_nif)
            else:
                f = self.resolve(rf"meshes\actors\character\character assets\femalefeet_{w}.nif", allow_direct_path=False)
                if f:
                    out["feet"] = f
        return out

    def discover_outfit_nifs(self) -> list[DiscoveredOutfitPart]:
        """Discover worn outfit NIFs from an MO2 outfit mod directory (ESP ARMA -> OSP BodySlide -> folder scan)."""
        if not self.cfg.outfit.mod_dir:
            return []
        mod_dir = Path(self.cfg.outfit.mod_dir)
        if not mod_dir.is_dir():
            raise FileNotFoundError(f"Outfit mod directory not found: {mod_dir}")

        w = _nif_weight_suffix(self.cfg.outfit.weight)
        found: list[DiscoveredOutfitPart] = []
        seen_paths: set[str] = set()

        def add_part(label: str, path: Path, source: str) -> None:
            k = str(path.resolve()).lower()
            if k in seen_paths or not path.is_file():
                return
            seen_paths.add(k)
            found.append(DiscoveredOutfitPart(label=label, path=path, source=source))

        # 0. Explicit NIF paths if provided
        if self.cfg.outfit.include_nifs:
            explicit_abs = [Path(x) for x in self.cfg.outfit.include_nifs if Path(x).is_absolute() and Path(x).is_file()]
            if explicit_abs:
                for p in explicit_abs:
                    add_part(p.stem, p, "explicit")
                if self.cfg.outfit.exclude_nifs:
                    exc = [s.lower() for s in self.cfg.outfit.exclude_nifs]
                    found = [f for f in found if not any(s in str(f.path).lower() or s in f.label.lower() for s in exc)]
                return found

        # 1. ESP / ESL / ESM ARMA MOD3 discovery (resolves built _1.nif in overwrite or mod_dir!)
        for ext in ("*.esp", "*.esl", "*.esm"):
            for esp in sorted(mod_dir.glob(ext)):
                for rel in _parse_esp_arma_female_models(esp):
                    for cand_rel in _apply_weight_variant(rel, w):
                        p = self.resolve(cand_rel, extra_roots=[mod_dir], allow_direct_path=False)
                        if p and not _is_ignored_nif(p):
                            add_part(p.stem, p, "esp")
                            break

        # 2. BodySlide .osp SliderSets (finds overwrite built _1.nif, or falls back to ShapeData .nif)
        if not found:
            for rel_stem, fallback in _parse_osp_outputs(mod_dir):
                matched = None
                for cand_rel in _apply_weight_variant(rel_stem, w):
                    p = self.resolve(cand_rel, extra_roots=[mod_dir], allow_direct_path=False)
                    if p and not _is_ignored_nif(p):
                        matched = p
                        break
                if matched:
                    add_part(matched.stem, matched, "osp")
                elif fallback and fallback.is_file():
                    add_part(fallback.stem, fallback, "osp-shapedata")

        # 3. Direct folder scan inside mod_dir/meshes
        if not found:
            all_nifs = [p for p in mod_dir.rglob("*.nif") if not _is_ignored_nif(p)]
            # Prefer _1.nif (or _0.nif) if paired
            by_base: dict[str, dict[str, Path]] = {}
            for p in sorted(all_nifs):
                stem = p.stem
                low = stem.lower()
                folder_key = p.parent.as_posix().lower()
                if low.endswith("_1"):
                    by_base.setdefault(f"{folder_key}/{low[:-2]}", {})["1"] = p
                elif low.endswith("_0"):
                    by_base.setdefault(f"{folder_key}/{low[:-2]}", {})["0"] = p
                else:
                    by_base.setdefault(f"{folder_key}/{low}", {})["single"] = p
            for _base, variants in by_base.items():
                chosen = variants.get(w) or variants.get("single") or variants.get("1") or variants.get("0")
                if chosen:
                    add_part(chosen.stem, chosen, "scan")

        # Apply include/exclude substring filters
        if self.cfg.outfit.include_nifs:
            inc = [s.lower() for s in self.cfg.outfit.include_nifs]
            found = [f for f in found if any(s in str(f.path).lower() or s in f.label.lower() for s in inc)]
        if self.cfg.outfit.exclude_nifs:
            exc = [s.lower() for s in self.cfg.outfit.exclude_nifs]
            found = [f for f in found if not any(s in str(f.path).lower() or s in f.label.lower() for s in exc)]

        return found

    def discover_esp_variants(self) -> list[EspOutfitVariant]:
        """Parse and cache ESP ARMA/TXST alternate texture variants for the configured outfit mod."""
        if hasattr(self, "_esp_variants_cache"):
            return self._esp_variants_cache  # type: ignore[return-value]
        out: list[EspOutfitVariant] = []
        if self.cfg.outfit.mod_dir:
            mod_dir = Path(self.cfg.outfit.mod_dir)
            if mod_dir.is_dir():
                for ext in ("*.esp", "*.esl", "*.esm"):
                    for esp in sorted(mod_dir.glob(ext)):
                        try:
                            out.extend(parse_esp_outfit_variants(esp))
                        except Exception:
                            continue
        self._esp_variants_cache = out
        return out


def discover_outfit_mods(cfg: ProjectConfig, filter_str: str = "") -> list[dict[str, Any]]:
    """Discover candidate Skyrim outfit mods in MO2/mods (mods containing SliderSets/*.osp or armor/outfit meshes)."""
    if not cfg.paths.mo2_root:
        return []
    mo2_root = Path(cfg.paths.mo2_root)
    mods_dir = mo2_root / "mods"
    if not mods_dir.is_dir():
        return []

    vfs = Mo2Vfs(cfg)
    enabled_mods: set[str] = set()
    modlist = vfs._find_modlist()
    if modlist and modlist.is_file():
        for line in modlist.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line.startswith("+"):
                enabled_mods.add(line[1:].lower())

    filt = filter_str.strip().lower()
    results: list[dict[str, Any]] = []
    for d in sorted(mods_dir.iterdir(), key=lambda p: p.name.lower()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        if filt and filt not in d.name.lower():
            continue
        osp_dir = d / "CalienteTools" / "BodySlide" / "SliderSets"
        osps = list(osp_dir.glob("*.osp")) if osp_dir.is_dir() else []
        esps = [p for ext in ("*.esp", "*.esl") for p in d.glob(ext)]
        meshes_dir = d / "meshes"
        has_meshes = meshes_dir.is_dir() and next(meshes_dir.rglob("*.nif"), None) is not None
        if not osps and not (esps and has_meshes):
            continue
        # Skip pure body/skeleton/preset utility mods that carry no outfit ESP/meshes
        low = d.name.lower()
        if any(k in low for k in ("cbbe-3ba", "maximum skeleton", "xp32", "bodyslide and outfit studio", "racemenu", "high poly head")):
            continue
        results.append({
            "name": d.name,
            "path": str(d),
            "has_osp": len(osps) > 0,
            "has_esp": len(esps) > 0,
            "enabled": d.name.lower() in enabled_mods,
        })
    return results


def discover_jslot_presets(cfg: ProjectConfig, filter_str: str = "") -> list[dict[str, Any]]:
    """Discover RaceMenu .jslot presets from repo configs/, MO2 overwrite, and MO2 mods."""
    filt = filter_str.strip().lower()
    candidates: list[tuple[str, Path]] = []

    repo_cfg = Path(__file__).resolve().parent.parent / "configs"
    if repo_cfg.is_dir():
        for p in sorted(repo_cfg.glob("*.jslot")):
            candidates.append(("configs", p))

    mo2_root = Path(cfg.paths.mo2_root) if cfg.paths.mo2_root else None
    if mo2_root is not None and mo2_root.is_dir():
        ow_presets = mo2_root / "overwrite" / "SKSE" / "Plugins" / "CharGen" / "Presets"
        if ow_presets.is_dir():
            for p in sorted(ow_presets.glob("*.jslot")):
                candidates.append(("overwrite", p))
        mods_dir = mo2_root / "mods"
        if mods_dir.is_dir():
            for d in sorted(mods_dir.iterdir(), key=lambda x: x.name.lower()):
                pdir = d / "SKSE" / "Plugins" / "CharGen" / "Presets"
                if pdir.is_dir():
                    for p in sorted(pdir.glob("*.jslot")):
                        candidates.append((d.name, p))

    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for src, p in candidates:
        k = str(p.resolve()).lower()
        if k in seen:
            continue
        seen.add(k)
        if filt and filt not in p.name.lower() and filt not in src.lower():
            continue
        out.append({
            "name": p.stem,
            "filename": p.name,
            "source": src,
            "path": str(p),
        })
    return out
