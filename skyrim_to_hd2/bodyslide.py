"""Pure-Python BodySlide preset & Outfit Studio morph engine (.xml SliderPresets + .osp SliderSets + .osd/.bsd diffs).

Applies BodySlide presets (such as "Default Curvy 3BA") directly to ShapeData base NIFs for both
body (3BA / Erin / Hands / Feet) and BodySlide-enabled outfit mods, ensuring 100% matching
proportions, proper zap triangle removal, UV morphs (e.g., AreolaSize), and recomputed smooth normals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import numpy as np

from .mo2 import Mo2Vfs
from .nif_reader import NifFile, NifShape, _compute_vertex_normals, read_nif


@dataclass
class BodySlidePreset:
    name: str
    source_xml: Path
    big: dict[str, float] = field(default_factory=dict)    # slider_name -> value (0..100 scale, may be negative or >100)
    small: dict[str, float] = field(default_factory=dict)  # slider_name -> value
    groups: list[str] = field(default_factory=list)


@dataclass
class SliderDataRef:
    name: str       # diff block name inside .osd (or filename for .bsd)
    target: str     # target shape key in SliderSet
    local: bool     # True -> ShapeData/<DataFolder>/<path>, False -> ShapeData/<path>
    raw_path: str   # e.g. "SE 3BBB Body Amazing v2.osd\\3BABreasts"


@dataclass
class SliderDef:
    name: str
    invert: bool = False
    small: float = 0.0
    big: float = 0.0
    zap: bool = False
    uv: bool = False
    clamp: bool = False
    data_refs: list[SliderDataRef] = field(default_factory=list)


@dataclass
class SliderSetDef:
    name: str
    osp_path: Path
    data_folder: str
    source_file: str
    output_path: str
    output_file: str
    shapes: dict[str, str] = field(default_factory=dict)  # nif_shape_name -> target_name
    sliders: list[SliderDef] = field(default_factory=list)


def parse_preset_xml(xml_path: Path) -> list[BodySlidePreset]:
    """Parse one BodySlide SliderPresets .xml file (may contain multiple <Preset> entries)."""
    presets: list[BodySlidePreset] = []
    try:
        raw = xml_path.read_text(encoding="utf-8-sig", errors="replace")
        root = ET.fromstring(raw)
    except Exception:
        return presets

    for pe in root.findall(".//Preset"):
        pname = (pe.attrib.get("name") or "").strip()
        if not pname:
            continue
        p = BodySlidePreset(name=pname, source_xml=xml_path)
        for ge in pe.findall("Group"):
            gn = (ge.attrib.get("name") or "").strip()
            if gn:
                p.groups.append(gn)
        for se in pe.findall("SetSlider"):
            sname = (se.attrib.get("name") or "").strip()
            sz = (se.attrib.get("size") or "big").strip().lower()
            try:
                val = float(se.attrib.get("value", "0"))
            except ValueError:
                continue
            if not sname:
                continue
            if sz == "small":
                p.small[sname] = val
            else:
                p.big[sname] = val
        presets.append(p)
    return presets


def _repo_configs_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "configs"


def discover_all_presets(vfs: Mo2Vfs) -> dict[str, BodySlidePreset]:
    """Scan repo configs/*.xml and all MO2 VFS search roots for CalienteTools/BodySlide/SliderPresets/*.xml.
    Repo built-in presets and higher-priority MO2 roots win on duplicate preset names.
    """
    found: dict[str, BodySlidePreset] = {}
    repo_cfg_dir = _repo_configs_dir()
    if repo_cfg_dir.is_dir():
        for xml_file in sorted(repo_cfg_dir.glob("*.xml")):
            for preset in parse_preset_xml(xml_file):
                key = preset.name.lower()
                if key not in found:
                    found[key] = preset
    for root in vfs.search_roots:
        pdir = root / "CalienteTools" / "BodySlide" / "SliderPresets"
        if not pdir.is_dir():
            continue
        for xml_file in sorted(pdir.glob("*.xml")):
            for preset in parse_preset_xml(xml_file):
                key = preset.name.lower()
                if key not in found:
                    found[key] = preset
    return found


def resolve_preset(preset_spec: str, vfs: Mo2Vfs) -> BodySlidePreset | None:
    """Resolve a BodySlide preset by name (e.g. 'Default Curvy 3BA') or direct .xml file path."""
    spec = (preset_spec or "").strip()
    if not spec or spec.lower() in ("none", "off", "false"):
        return None

    # Direct XML path
    p = Path(spec)
    if p.is_file() and p.suffix.lower() == ".xml":
        plist = parse_preset_xml(p)
        return plist[0] if plist else None

    all_presets = discover_all_presets(vfs)
    low = spec.lower()
    if low in all_presets:
        return all_presets[low]

    # Case-insensitive partial match (prefer shortest exact-prefix match, avoid "(Clothes)" unless asked)
    cands = [pr for k, pr in all_presets.items() if low in k]
    if cands:
        if "cloth" not in low:
            non_cloth = [pr for pr in cands if "cloth" not in pr.name.lower()]
            if non_cloth:
                cands = non_cloth
        cands.sort(key=lambda pr: len(pr.name))
        return cands[0]

    return None


def parse_osp(osp_path: Path) -> list[SliderSetDef]:
    """Parse all <SliderSet> entries from a BodySlide .osp XML file."""
    sets: list[SliderSetDef] = []
    try:
        raw = osp_path.read_text(encoding="utf-8-sig", errors="replace")
        root = ET.fromstring(raw)
    except Exception:
        return sets

    for ss in root.findall(".//SliderSet"):
        name = (ss.attrib.get("name") or "").strip()
        data_folder = (ss.findtext("DataFolder") or "").strip()
        source_file = (ss.findtext("SourceFile") or "").strip()
        output_path = (ss.findtext("OutputPath") or "").strip()
        output_file = (ss.findtext("OutputFile") or "").strip()
        if not source_file:
            continue

        shapes: dict[str, str] = {}
        for sh in ss.findall("Shape"):
            sh_name = (sh.text or "").strip()
            target = (sh.attrib.get("target") or sh_name).strip()
            if sh_name:
                shapes[sh_name] = target

        sliders: list[SliderDef] = []
        for sl in ss.findall("Slider"):
            sl_name = (sl.attrib.get("name") or "").strip()
            if not sl_name:
                continue
            invert = (sl.attrib.get("invert", "false").lower() == "true")
            zap = (sl.attrib.get("zap", "false").lower() == "true")
            uv = (sl.attrib.get("uv", "false").lower() == "true")
            clamp = (sl.attrib.get("clamp", "false").lower() == "true")
            try:
                small = float(sl.attrib.get("small", sl.attrib.get("default", "0")))
            except ValueError:
                small = 0.0
            try:
                big = float(sl.attrib.get("big", sl.attrib.get("default", "0")))
            except ValueError:
                big = 0.0

            drefs: list[SliderDataRef] = []
            for de in sl.findall("Data"):
                d_name = (de.attrib.get("name") or "").strip()
                d_target = (de.attrib.get("target") or "").strip()
                d_local = (de.attrib.get("local", "false").lower() == "true")
                d_raw = (de.text or "").strip()
                if d_raw:
                    drefs.append(SliderDataRef(name=d_name, target=d_target, local=d_local, raw_path=d_raw))

            sliders.append(SliderDef(
                name=sl_name,
                invert=invert,
                small=small,
                big=big,
                zap=zap,
                uv=uv,
                clamp=clamp,
                data_refs=drefs,
            ))

        sets.append(SliderSetDef(
            name=name,
            osp_path=osp_path,
            data_folder=data_folder,
            source_file=source_file,
            output_path=output_path,
            output_file=output_file,
            shapes=shapes,
            sliders=sliders,
        ))
    return sets


_DIFF_DTYPE = np.dtype([("i", "<u2"), ("dx", "<f4"), ("dy", "<f4"), ("dz", "<f4")])


class DiffCache:
    """Caches parsed .osd and .bsd binary diff files for fast morphing."""

    def __init__(self) -> None:
        self._osd_cache: dict[str, dict[str, np.ndarray]] = {}
        self._bsd_cache: dict[str, np.ndarray] = {}

    def load_osd(self, path: Path) -> dict[str, np.ndarray]:
        key = str(path.resolve()).lower()
        if key in self._osd_cache:
            return self._osd_cache[key]
        data = path.read_bytes()
        blocks: dict[str, np.ndarray] = {}
        if len(data) < 12 or data[:4] != b"\x00DSO":
            self._osd_cache[key] = blocks
            return blocks
        _ver, n_blocks = struct.unpack_from("<II", data, 4)
        pos = 12
        n_len = len(data)
        for _ in range(n_blocks):
            if pos >= n_len:
                break
            slen = data[pos]
            pos += 1
            bname = data[pos : pos + slen].decode("utf-8", errors="replace")
            pos += slen
            if pos + 2 > n_len:
                break
            nd = struct.unpack_from("<H", data, pos)[0]
            pos += 2
            byte_len = nd * 14
            if pos + byte_len > n_len:
                break
            arr = np.frombuffer(data, dtype=_DIFF_DTYPE, count=nd, offset=pos).copy()
            pos += byte_len
            blocks[bname] = arr
        self._osd_cache[key] = blocks
        return blocks

    def load_bsd(self, path: Path) -> np.ndarray:
        key = str(path.resolve()).lower()
        if key in self._bsd_cache:
            return self._bsd_cache[key]
        data = path.read_bytes()
        if len(data) < 12 or data[:4] != b"BSD\x00":
            arr = np.zeros(0, dtype=_DIFF_DTYPE)
            self._bsd_cache[key] = arr
            return arr
        _ver, nd = struct.unpack_from("<II", data, 4)
        if 12 + nd * 14 > len(data):
            nd = max(0, (len(data) - 12) // 14)
        arr = np.frombuffer(data, dtype=_DIFF_DTYPE, count=nd, offset=12).copy()
        self._bsd_cache[key] = arr
        return arr


def _resolve_shapedata_file(
    rel_file: str,
    data_folder: str,
    local: bool,
    osp_path: Path,
    vfs: Mo2Vfs,
) -> Path | None:
    rel_norm = rel_file.replace("/", "\\").lstrip("\\")
    candidates: list[str] = []
    if local and data_folder:
        candidates.append(f"CalienteTools\\BodySlide\\ShapeData\\{data_folder}\\{rel_norm}")
    candidates.append(f"CalienteTools\\BodySlide\\ShapeData\\{rel_norm}")
    if not local and data_folder:
        candidates.append(f"CalienteTools\\BodySlide\\ShapeData\\{data_folder}\\{rel_norm}")

    # Prefer the OSP's own mod root first
    osp_mod_root = None
    for parent in osp_path.parents:
        if (parent / "CalienteTools").is_dir():
            osp_mod_root = parent
            break

    extra = [osp_mod_root] if osp_mod_root else []
    for cand in candidates:
        p = vfs.resolve(cand, extra_roots=extra)
        if p and p.is_file():
            return p
    return None


def _parse_weight_fraction(weight: str | float | int) -> float:
    """Convert weight ('1', '0', or '0'..'100' / 0.0..1.0) into interpolation t in [0.0, 1.0]."""
    if isinstance(weight, (int, float)):
        w = float(weight)
        return max(0.0, min(1.0, w / 100.0 if w > 1.0 else w))
    s = str(weight).strip()
    if s == "1":
        return 1.0
    if s == "0":
        return 0.0
    try:
        w = float(s)
        return max(0.0, min(1.0, w / 100.0 if w > 1.0 else w))
    except ValueError:
        return 1.0


def build_morphed_sliderset(
    ss: SliderSetDef,
    preset: BodySlidePreset,
    weight: str | float | int,
    vfs: Mo2Vfs,
    diff_cache: DiffCache,
    extra_zaps: list[str] | tuple[str, ...] = (),
) -> tuple[NifFile | None, dict[str, int]]:
    """Load SliderSet's base ShapeData NIF and apply BodySlide preset morphs + zaps + UV morphs.

    Returns (morphed_nif, stats_dict).
    """
    src_nif = _resolve_shapedata_file(ss.source_file, ss.data_folder, True, ss.osp_path, vfs)
    if src_nif is None:
        return None, {"error_missing_source": 1}

    nf = read_nif(src_nif)
    t_weight = _parse_weight_fraction(weight)

    # Map target_name -> list of NifShape in nf
    shapes_by_target: dict[str, list[NifShape]] = {}
    for sh in nf.shapes:
        target = ss.shapes.get(sh.name, sh.name)
        shapes_by_target.setdefault(target, []).append(sh)
        # Also allow matching directly by shape name
        if target != sh.name:
            shapes_by_target.setdefault(sh.name, []).append(sh)

    applied_sliders = 0
    zapped_tris_total = 0
    zapped_verts_by_shape: dict[int, set[int]] = {}
    modified_shapes: set[int] = set()

    extra_zaps_low = {z.strip().lower() for z in extra_zaps if z and z.strip()}

    for sl in ss.sliders:
        val_big = preset.big.get(sl.name, sl.big) / 100.0
        val_small = preset.small.get(sl.name, sl.small) / 100.0
        val = (1.0 - t_weight) * val_small + t_weight * val_big

        if sl.clamp:
            val = max(0.0, min(1.0, val))

        if sl.zap:
            # Zap slider: remove triangles touching zapped vertices when active
            active = (sl.name.strip().lower() in extra_zaps_low) or ((val <= 0.5) if sl.invert else (val > 0.5))
            if not active:
                continue
            for dref in sl.data_refs:
                targets = shapes_by_target.get(dref.target, [])
                if not targets:
                    continue
                arr = _load_diff_ref(dref, ss, vfs, diff_cache)
                if arr is None or len(arr) == 0:
                    continue
                z_indices = arr["i"].tolist()
                for sh in targets:
                    zapped_verts_by_shape.setdefault(id(sh), set()).update(z_indices)
            applied_sliders += 1
            continue

        factor = (1.0 - val) if sl.invert else val
        if abs(factor) < 1e-5:
            continue

        slider_hit = False
        for dref in sl.data_refs:
            targets = shapes_by_target.get(dref.target, [])
            if not targets:
                continue
            arr = _load_diff_ref(dref, ss, vfs, diff_cache)
            if arr is None or len(arr) == 0:
                continue
            idx = arr["i"].astype(np.int32)
            dx = arr["dx"].astype(np.float64) * factor
            dy = arr["dy"].astype(np.float64) * factor
            dz = arr["dz"].astype(np.float64) * factor
            for sh in targets:
                valid = idx < len(sh.vertices)
                if not np.any(valid):
                    continue
                vi = idx[valid]
                if sl.uv:
                    sh.uvs[vi, 0] += dx[valid]
                    sh.uvs[vi, 1] += dy[valid]
                else:
                    sh.vertices[vi, 0] += dx[valid]
                    sh.vertices[vi, 1] += dy[valid]
                    sh.vertices[vi, 2] += dz[valid]
                    modified_shapes.add(id(sh))
                slider_hit = True
        if slider_hit:
            applied_sliders += 1

    # Apply zap triangle deletions and recompute smooth normals on morphed shapes
    for sh in nf.shapes:
        zset = zapped_verts_by_shape.get(id(sh))
        if zset and len(sh.triangles) > 0:
            zmask = np.zeros(len(sh.vertices), dtype=bool)
            z_arr = np.array([v for v in zset if v < len(sh.vertices)], dtype=np.int32)
            if len(z_arr) > 0:
                zmask[z_arr] = True
                drop_tri = zmask[sh.triangles[:, 0]] | zmask[sh.triangles[:, 1]] | zmask[sh.triangles[:, 2]]
                zapped_tris_total += int(drop_tri.sum())
                sh.triangles = sh.triangles[~drop_tri]
                modified_shapes.add(id(sh))
        if id(sh) in modified_shapes and len(sh.triangles) > 0:
            sh.normals = _compute_vertex_normals(sh.vertices, sh.triangles)

    return nf, {
        "applied_sliders": applied_sliders,
        "zapped_triangles": zapped_tris_total,
    }


def _load_diff_ref(
    dref: SliderDataRef,
    ss: SliderSetDef,
    vfs: Mo2Vfs,
    diff_cache: DiffCache,
) -> np.ndarray | None:
    raw = dref.raw_path.replace("/", "\\")
    low = raw.lower()
    if ".osd\\" in low:
        split_at = low.index(".osd\\") + 4
        osd_rel = raw[:split_at]
        block_name = raw[split_at + 1 :]
        osd_path = _resolve_shapedata_file(osd_rel, ss.data_folder, dref.local, ss.osp_path, vfs)
        if osd_path is None:
            return None
        blocks = diff_cache.load_osd(osd_path)
        res = blocks.get(block_name)
        if res is not None:
            return res
        return blocks.get(dref.name)
    if low.endswith(".bsd"):
        bsd_path = _resolve_shapedata_file(raw, ss.data_folder, dref.local, ss.osp_path, vfs)
        if bsd_path is None:
            return None
        return diff_cache.load_bsd(bsd_path)
    return None


def find_body_slidersets(
    body_preset_kind: str,  # "3ba" | "erin"
    vfs: Mo2Vfs,
    erin_mod: str,
    body_3ba_mod: str,
    include_hands: bool = True,
    include_feet: bool = True,
) -> dict[str, SliderSetDef]:
    """Locate BodySlide SliderSets for body, hands, and feet matching 3ba or erin preset."""
    out: dict[str, SliderSetDef] = {}
    kind = body_preset_kind.lower()

    # 1. Main body SliderSet
    if kind == "erin":
        erin_osp = Path(erin_mod) / "CalienteTools" / "BodySlide" / "SliderSets" / "[Erin] CBBE 3BA.osp"
        if erin_osp.is_file():
            for ss in parse_osp(erin_osp):
                if "femalebody" in ss.output_file.lower() or "body amazing" in ss.name.lower():
                    out["body"] = ss
                    break

    # 3BA main body + hands + feet (Erin also uses 3BA/CBBE hands & feet SliderSets!)
    osp_3ba = Path(body_3ba_mod) / "CalienteTools" / "BodySlide" / "SliderSets" / "SE 3BBB Amazing.osp"
    if not osp_3ba.is_file():
        found = vfs.resolve(r"CalienteTools\BodySlide\SliderSets\SE 3BBB Amazing.osp")
        if found:
            osp_3ba = found

    if osp_3ba.is_file():
        for ss in parse_osp(osp_3ba):
            of = ss.output_file.lower()
            nm = ss.name.lower()
            if "body" not in out and of == "femalebody" and "1st" not in nm:
                out["body"] = ss
            elif include_hands and "hands" not in out and of == "femalehands" and "beast" not in nm and "1st" not in nm:
                out["hands"] = ss
            elif include_feet and "feet" not in out and of == "femalefeet" and "1st" not in nm:
                out["feet"] = ss

    return out


def find_outfit_slidersets(mod_dir: Path, preferred_zaps: list[str] | tuple[str, ...] = ()) -> list[SliderSetDef]:
    """Find all worn female BodySlide SliderSets inside an MO2 outfit mod directory."""
    sdir = mod_dir / "CalienteTools" / "BodySlide" / "SliderSets"
    if not sdir.is_dir():
        return []
    pref_low = {z.strip().lower() for z in preferred_zaps if z and z.strip()}
    by_key: dict[str, SliderSetDef] = {}
    order: list[str] = []
    for osp in sorted(sdir.glob("*.osp")):
        for ss in parse_osp(osp):
            low_nm = (ss.name + " " + ss.output_file + " " + ss.output_path).lower()
            out_path_norm = "\\" + ss.output_path.replace("/", "\\").strip("\\").lower() + "\\"
            if any(k in low_nm for k in ("1stperson", "firstperson", "_m.nif")) or "\\male\\" in out_path_norm:
                continue
            key = f"{ss.output_path}\\{ss.output_file}".lower()
            if key not in by_key:
                by_key[key] = ss
                order.append(key)
            elif pref_low:
                has_pref = any(sl.zap and sl.name.strip().lower() in pref_low for sl in ss.sliders)
                prev_pref = any(sl.zap and sl.name.strip().lower() in pref_low for sl in by_key[key].sliders)
                if has_pref and not prev_pref:
                    by_key[key] = ss
    return [by_key[k] for k in order]
