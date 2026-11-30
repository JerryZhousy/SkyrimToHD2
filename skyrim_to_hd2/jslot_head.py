"""RaceMenu `.jslot` preset head/hair/eye/brow/mouth assembler with full `.tri` morph + sculpt + makeup support.

Reconstructs the exact in-game sculpted RaceMenu face from any `.jslot` preset:
1. Parses referenced `.esp`/`.esm` `HDPT`, `TXST`, and `HNAM` extra parts (loose or `.bsa`).
2. Loads all FaceGenMorphs `sliders/*.ini` (RaceMenu, EFM, Erin, LDD, etc.) and `morphs.ini` `.tri` extensions.
3. Applies vanilla `morphs.default.presets` + `morphs.default.morphs` + all `morphs.custom` bipolar/preset sliders
   from `FRTRI003` `.tri` files onto Head, Eyes, Brows, and Mouth!
4. Applies `morphs.sculpt` per-vertex deltas (`sculptDivisor`).
5. Composites `tintInfo` makeup masks (eyeshadow, cheeks, lips, beauty mark) onto the face diffuse texture,
   and bakes `actor.hairColor` onto hair & brows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import pickle
import struct
import zlib
import numpy as np
from PIL import Image

from .config import ProjectConfig
from .materials import TextureDecoder, apply_skintone_lift
from .mo2 import Mo2Vfs
from .nif_reader import NifFile, NifShape, _compute_vertex_normals, read_nif


# Standard Skyrim Creation Engine default.morphs[0..17] -> (negative_morph, positive_morph)
VANILLA_CHARGEN_MORPHS: list[tuple[str, str]] = [
    ("NoseShort", "NoseLong"),       # 0
    ("NoseDown", "NoseUp"),          # 1
    ("JawUp", "JawDown"),            # 2
    ("JawNarrow", "JawWide"),        # 3
    ("JawBack", "JawForward"),       # 4
    ("CheeksDown", "CheeksUp"),      # 5
    ("CheeksIn", "CheeksOut"),       # 6
    ("EyesMoveDown", "EyesMoveUp"),  # 7
    ("EyesMoveOut", "EyesMoveIn"),   # 8
    ("BrowDown", "BrowUp"),          # 9
    ("BrowOut", "BrowIn"),           # 10
    ("BrowBack", "BrowForward"),     # 11
    ("LipMoveDown", "LipMoveUp"),    # 12 (in femaleheadchargen.tri: lipmovedown / lipmoveup)
    ("LipMoveIn", "LipMoveOut"),     # 13 (in femaleheadchargen.tri: lipmovein / lipmoveout)
    ("ChinThin", "ChinWide"),        # 14
    ("ChinMoveDown", "ChinMoveUp"),  # 15
    ("Overbite", "Underbite"),       # 16
    ("EyesBack", "EyesForward"),     # 17
]

# Standard Creation Engine default.presets[0..3] (0-based in .jslot -> 1-based in .tri!)
VANILLA_CHARGEN_PRESETS: list[str] = [
    "NoseType",   # 0
    "BrowType",   # 1
    "LipType",    # 2 (in femaleheadchargen.tri: liptype1..liptype30)
    "EyesType",   # 3
]

MORPH_ALIASES: dict[str, str] = {
    "lipmovedown": "lipsdown",
    "lipmoveup": "lipsup",
    "lipmovein": "lipsin",
    "lipmoveout": "lipsout",
}


@dataclass
class _HdptRec:
    form_id: int
    edid: str = ""
    model: str = ""
    txst_ref: int = 0
    extra_parts: list[int] = field(default_factory=list)


@dataclass
class _TxstRec:
    form_id: int
    textures: dict[int, str] = field(default_factory=dict)


@dataclass
class _SliderSpec:
    kind: str  # "slider" | "preset"
    lower: str  # LowerMorph (negative) or PresetPrefix
    upper: str  # UpperMorph (positive) or PresetCount


def _parse_esp_hdpt_txst(esp_path: Path) -> tuple[dict[int, _HdptRec], dict[int, _TxstRec]]:
    data = esp_path.read_bytes()
    n = len(data)
    hdpt: dict[int, _HdptRec] = {}
    txst: dict[int, _TxstRec] = {}

    def walk(start: int, end: int) -> None:
        p = start
        while p + 24 <= end:
            sig = data[p : p + 4]
            sz = struct.unpack_from("<I", data, p + 4)[0]
            if sig == b"GRUP":
                if sz < 24 or p + sz > end:
                    break
                walk(p + 24, p + sz)
                p += sz
                continue
            flags = struct.unpack_from("<I", data, p + 8)[0]
            fid = struct.unpack_from("<I", data, p + 12)[0]
            r0, r1 = p + 24, p + 24 + sz
            if r1 > end:
                break
            if sig in (b"HDPT", b"TXST"):
                pay = data[r0:r1]
                if (flags & 0x00040000) and len(pay) >= 4:
                    try:
                        pay = zlib.decompress(pay[4:])
                    except zlib.error:
                        pay = b""
                sp = 0
                pn = len(pay)
                edid = ""
                model = ""
                txst_ref = 0
                extra_parts: list[int] = []
                textures: dict[int, str] = {}
                while sp + 6 <= pn:
                    ssig = pay[sp : sp + 4]
                    slen = struct.unpack_from("<H", pay, sp + 4)[0]
                    sp += 6
                    if ssig == b"XXXX" and slen == 4 and sp + 4 <= pn:
                        ext = struct.unpack_from("<I", pay, sp)[0]
                        sp += 4
                        if sp + 6 <= pn:
                            ssig = pay[sp : sp + 4]
                            sp += 6
                            slen = ext
                    sub = pay[sp : sp + slen]
                    sp += slen
                    if ssig == b"EDID":
                        edid = sub.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
                    elif ssig == b"MODL":
                        model = sub.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
                    elif ssig == b"TNAM" and len(sub) >= 4:
                        txst_ref = struct.unpack_from("<I", sub, 0)[0]
                    elif ssig == b"HNAM" and len(sub) >= 4:
                        extra_parts.append(struct.unpack_from("<I", sub, 0)[0])
                    elif ssig.startswith(b"TX0") and len(ssig) == 4 and ssig[3:4].isdigit():
                        textures[int(ssig[3:4])] = sub.split(b"\x00", 1)[0].decode("utf-8", errors="replace")

                local24 = fid & 0x00FFFFFF
                local12 = fid & 0xFFF
                if sig == b"HDPT":
                    rec = _HdptRec(fid, edid, model, txst_ref, extra_parts)
                    hdpt[local24] = rec
                    hdpt.setdefault(local12, rec)
                else:
                    trec = _TxstRec(fid, textures)
                    txst[local24] = trec
                    txst.setdefault(local12, trec)
            p = r1

    walk(0, n)
    return hdpt, txst


def _parse_tri_file(data: bytes) -> tuple[int, dict[str, tuple[float, np.ndarray]]] | None:
    """Parse a Skyrim FRTRI003 `.tri` morph file into (num_verts, {morph_name_lower: (scale, int16[N,3])})."""
    if len(data) < 64 or data[:8] != b"FRTRI003":
        return None
    (
        n_verts, n_tris, n_quads, _u1, _u2, n_uv, _flags,
        n_diff_morphs, _n_stat_morphs, n_stat_verts, _u3, _u4, _u5, _u6,
    ) = struct.unpack_from("<14I", data, 8)
    pos = 64 + n_verts * 12 + n_stat_verts * 12 + n_tris * 12 + n_quads * 16
    if n_uv > 0:
        pos += n_uv * 8 + n_tris * 12 + n_quads * 16

    morphs: dict[str, tuple[float, np.ndarray]] = {}
    dlen = len(data)
    for _ in range(n_diff_morphs):
        if pos + 4 > dlen:
            break
        slen = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        if pos + slen + 4 + n_verts * 6 > dlen:
            break
        mname = data[pos : pos + slen].rstrip(b"\x00").decode("utf-8", errors="replace")
        pos += slen
        scale = struct.unpack_from("<f", data, pos)[0]
        pos += 4
        arr = np.frombuffer(data, dtype=np.int16, count=n_verts * 3, offset=pos).reshape(n_verts, 3).copy()
        pos += n_verts * 6
        if mname:
            morphs[mname.lower()] = (scale, arr)
    return n_verts, morphs


def _classify_tri_role(rel_path: str) -> str | None:
    """Classify a Skyrim `.tri` relative path strictly into ('face' | 'eyes' | 'brows' | 'mouth' | None).
    Prevents same-vertex-count collisions (e.g. `humanbeardlong14chargen.tri` = 176 verts colliding with `EyesFemale` = 176 verts!).
    """
    rel_low = rel_path.replace("\\", "/").lower()
    fname = rel_low.rsplit("/", 1)[-1]
    if fname.startswith("male") or "/male/" in rel_low:
        return None
    if any(
        k in rel_low
        for k in (
            "beard",
            "eyesmale",
            "mouthorc",
            "femaleorc",
            "orcrace",
            "khajiit",
            "argonian",
            "_expr",
            "expr_",
            "/expressions/",
            "estrustri",
            "ldd_femalelashes",
            "ldd_femalemisc",
            "/hair/",
            "/hairs/",
        )
    ):
        return None
    if "brows" in fname:
        return "brows" if "female" in fname else None
    if "eyesfemale" in fname or "femaleeyes" in fname:
        if "left" in fname or "right" in fname:
            return None
        return "eyes"
    if "mouthhumanf" in fname:
        return "mouth"
    if "femalehead" in fname and "mask" not in fname and "brows" not in fname:
        return "face"
    return None


def _infer_race_morph_from_edid(edid: str, model: str = "") -> str | None:
    """Map face HDPT EditorID / model path (e.g. `00KLH_FemaleHeadNord`, `FemaleHeadErin`) to its `*races.tri` morph."""
    low = f"{edid or ''} {model or ''}".lower()
    if "erin" in low:
        return "erinrace"
    if "breton" in low:
        return "bretonrace"
    if "imperial" in low:
        return "imperialrace"
    if "highelf" in low:
        return "highelfrace"
    if "woodelf" in low:
        return "woodelfrace"
    if "darkelf" in low:
        return "darkelfrace"
    if "redguard" in low:
        return "redguardrace"
    if "elder" in low:
        return "elderrace"
    if "dremora" in low:
        return "dremorarace"
    if "nord" in low or "hpbodychange" in low:
        return "nordrace"
    return None


def extract_jslot_skin_tone(jslot_path: str | Path) -> tuple[tuple[float, float, float], float] | None:
    """Extract the `SkinTone` `(rgb_01, alpha_01)` entry from a RaceMenu `.jslot` so body/hands/feet match face skin."""
    jp = Path(jslot_path)
    if not jp.is_file():
        return None
    try:
        data = json.loads(jp.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    for t in data.get("tintInfo") or []:
        tex_rel = str(t.get("texture") or "").lower()
        if "skintone" not in tex_rel:
            continue
        col_u32 = int(t.get("color", 0))
        a = ((col_u32 >> 24) & 0xFF) / 255.0
        if a <= 0.01:
            continue
        r = ((col_u32 >> 16) & 0xFF) / 255.0
        g = ((col_u32 >> 8) & 0xFF) / 255.0
        b = (col_u32 & 0xFF) / 255.0
        return ((r, g, b), a)
    return None


def extract_jslot_head_scale(jslot_path: str | Path) -> float:
    """Extract RaceMenu `NPC Head [Head]` uniform scale override (e.g. `RSMPlugin` 0.97), clamped to adult proportions."""
    jp = Path(jslot_path)
    if not jp.is_file():
        return 1.0
    try:
        data = json.loads(jp.read_text(encoding="utf-8-sig"))
    except Exception:
        return 1.0
    scale = 1.0
    for tr in data.get("transforms") or []:
        if tr.get("firstPerson"):
            continue
        if str(tr.get("node") or "").strip() != "NPC Head [Head]":
            continue
        for k in tr.get("keys") or []:
            for v in k.get("values") or []:
                if int(v.get("key", -1)) == 30 and int(v.get("index", -1)) == 0:
                    val = float(v.get("data", 1.0))
                    if 0.75 <= val <= 1.45:
                        scale *= val
    return float(np.clip(scale, 0.85, 1.35))


def apply_skin_weighted_head_scale(shapes: list[NifShape], head_pivot: np.ndarray, scale: float) -> None:
    """Scale head shapes around `NPC Head [Head]` proportional to head-bone skin weights so lower-neck boundary
    vertices weighted to `Spine2`/`Neck` remain locked at 1.0x and weld cleanly onto the body neck seam.
    """
    if abs(scale - 1.0) <= 1e-4 or not shapes:
        return
    non_head_tokens = ("spine", "clavicle", "pelvis", "com", "root", "neck")
    for s in shapes:
        nv = len(s.vertices)
        if nv == 0:
            continue
        if s.bone_names and len(s.bone_weights) == nv and len(s.bone_indices) == nv:
            is_non_head = np.array(
                [any(tok in bn.lower() for tok in non_head_tokens) and "head" not in bn.lower() for bn in s.bone_names],
                dtype=bool,
            )
            if np.any(is_non_head):
                safe_idx = np.clip(s.bone_indices, 0, len(s.bone_names) - 1)
                non_head_w = np.sum(s.bone_weights * is_non_head[safe_idx], axis=1, keepdims=True)
                head_w = np.clip(1.0 - non_head_w, 0.0, 1.0)
                eff = 1.0 + (scale - 1.0) * head_w
                s.vertices = head_pivot[None, :] + (s.vertices - head_pivot[None, :]) * eff
                continue
        s.vertices = head_pivot[None, :] + (s.vertices - head_pivot[None, :]) * scale


def _norm_tri_mesh_stem(rel_path: str) -> str | None:
    """Normalize a `.tri` or `.nif` path to its canonical mesh key (e.g. `actors/erin/femalehead`, `actors/erin/faceparts/3deyes`)."""
    s = rel_path.replace("\\", "/").strip("/").lower()
    while s.startswith("data/"):
        s = s[5:]
    if s.startswith("meshes/"):
        s = s[7:]
    if "/male/" in f"/{s}" or s.startswith("male"):
        return None
    for suf in ("chargen.tri", "races.tri", "_extra.tri", ".tri", ".nif"):
        if s.endswith(suf):
            s = s[: -len(suf)]
            break
    return s.strip() or None


def _load_facegen_sliders_and_tris(
    vfs: Mo2Vfs,
    extra_bsa_dirs: list[Path],
    cache_dir: Path | None = None,
) -> tuple[
    dict[str, _SliderSpec],
    dict[tuple[str, int], dict[str, tuple[float, np.ndarray]]],
    dict[str, dict[str, tuple[float, np.ndarray]]],
]:
    """Scan MO2 loose files and RaceMenu/EFM/HighPolyHead/Erin BSAs in strict VFS priority order for:
    1. All female `sliders/*.ini` bipolar/preset slider definitions
    2. Role-separated female `.tri` morph banks keyed by `(role, vertex_count)`
    3. Exact per-NIF `.tri` morph banks (including `morphs.ini` extensions & Erin Race Chargen/Races/Expressions `.tri`s)
    Caches parsed banks to disk keyed by file mtimes for <0.5s subsequent builds.
    """
    loose_inis: list[Path] = []
    loose_morph_inis: list[tuple[Path, Path]] = []  # (root, morphs.ini)
    loose_tris: list[tuple[str | None, str | None, Path]] = []  # (role, mesh_stem, path)
    seen_files: set[str] = set()

    for root in vfs.search_roots:
        fgm = root / "meshes" / "actors" / "character" / "facegenmorphs"
        if fgm.is_dir():
            for ini in sorted(fgm.rglob("*.ini")):
                fk = str(ini.resolve()).lower()
                if "sliders" in str(ini.parent).lower():
                    if fk not in seen_files:
                        seen_files.add(fk)
                        loose_inis.append(ini)
                elif ini.name.lower() == "morphs.ini":
                    if fk not in seen_files:
                        seen_files.add(fk)
                        loose_morph_inis.append((root, ini))
        for sub_rel in (
            "meshes/actors/character/facegenmorphs",
            "meshes/KL/High Poly Head",
            "meshes/actors/character/character assets",
            "meshes/actors/Erin",
        ):
            sd = root / sub_rel
            if not sd.is_dir():
                continue
            for tri in sorted(sd.rglob("*.tri")):
                rel_s = str(tri.relative_to(root))
                role = _classify_tri_role(rel_s)
                mstem = _norm_tri_mesh_stem(rel_s) if "erin" in rel_s.lower() else None
                if not role and not mstem:
                    continue
                fk = str(tri.resolve()).lower()
                if fk not in seen_files:
                    seen_files.add(fk)
                    loose_tris.append((role, mstem, tri))

    bsa_paths: list[Path] = []
    seen_bsa: set[str] = set()
    for root in vfs.search_roots + list(extra_bsa_dirs):
        rn = root.name.lower()
        is_relevant = (root in extra_bsa_dirs) or any(
            k in rn for k in ("high poly", "racemenu", "efm", "expressive", "高模", "捏脸", "eyes", "眼", "erin", "艾琳")
        )
        if not is_relevant or not root.is_dir():
            continue
        for bsa in sorted(root.glob("*.bsa")):
            bn_low = bsa.name.lower()
            if "follower" in bn_low:
                continue
            k = str(bsa.resolve()).lower()
            if k not in seen_bsa:
                seen_bsa.add(k)
                bsa_paths.append(bsa)

    sig_hasher = hashlib.sha256(b"skyrim_to_hd2_tri_bank_v4\n")
    for p in loose_inis:
        try:
            st = p.stat()
            sig_hasher.update(f"INI|{p}|{st.st_mtime_ns}|{st.st_size}\n".encode())
        except OSError:
            pass
    for _r, p in loose_morph_inis:
        try:
            st = p.stat()
            sig_hasher.update(f"MINI|{p}|{st.st_mtime_ns}|{st.st_size}\n".encode())
        except OSError:
            pass
    for role, mstem, p in loose_tris:
        try:
            st = p.stat()
            sig_hasher.update(f"TRI|{role}|{mstem}|{p}|{st.st_mtime_ns}|{st.st_size}\n".encode())
        except OSError:
            pass
    for p in bsa_paths:
        try:
            st = p.stat()
            sig_hasher.update(f"BSA|{p}|{st.st_mtime_ns}|{st.st_size}\n".encode())
        except OSError:
            pass
    cache_key = sig_hasher.hexdigest()[:20]
    cache_file = (cache_dir.parent / "_tri_slider_cache_v4.pkl") if cache_dir is not None else None
    if cache_file is not None and cache_file.is_file():
        try:
            with open(cache_file, "rb") as cfp:
                saved_key, cached_sliders, cached_banks, cached_nif_banks = pickle.load(cfp)
            if saved_key == cache_key:
                return cached_sliders, cached_banks, cached_nif_banks
        except Exception:
            pass

    sliders: dict[str, _SliderSpec] = {}
    tri_banks: dict[tuple[str, int], dict[str, tuple[float, np.ndarray]]] = {}
    nif_tri_banks: dict[str, dict[str, tuple[float, np.ndarray]]] = {}

    def parse_slider_ini_text(text: str) -> None:
        section = "all"
        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].split(";", 1)[0].strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1].strip().lower()
                continue
            if section not in ("female", "all", ""):
                continue
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            sname = k.strip().lower()
            parts = [x.strip() for x in v.split(",")]
            if len(parts) < 4:
                continue
            stype = parts[1].lower()
            if stype == "slider":
                sliders.setdefault(sname, _SliderSpec("slider", parts[2].lower(), parts[3].lower()))
            elif stype == "preset":
                sliders.setdefault(sname, _SliderSpec("preset", parts[2].lower(), parts[3].lower()))

    def ingest_tri(role: str | None, mstem: str | None, raw: bytes) -> None:
        parsed = _parse_tri_file(raw)
        if parsed is None:
            return
        nv, morphs = parsed
        if role:
            bank = tri_banks.setdefault((role, nv), {})
            for mk, mv in morphs.items():
                bank.setdefault(mk, mv)
        if mstem:
            nbank = nif_tri_banks.setdefault(mstem, {})
            for mk, mv in morphs.items():
                nbank.setdefault(mk, mv)

    for ini in loose_inis:
        try:
            parse_slider_ini_text(ini.read_text(encoding="utf-8-sig", errors="replace"))
        except OSError:
            pass

    # First ingest explicit `morphs.ini` extensions (e.g. ErinRace.esm\morphs.ini mapping Actors\Erin\*.tri -> Erin\DE_*.tri + expressions\*.tri)
    for root, mini in loose_morph_inis:
        try:
            txt = mini.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        for raw_line in txt.splitlines():
            line = raw_line.split("#", 1)[0].split(";", 1)[0].strip()
            if not line or "=" not in line:
                continue
            lhs, rhs = line.split("=", 1)
            if lhs.strip().lower() != "extension":
                continue
            items = [x.strip() for x in rhs.split(",") if x.strip()]
            if not items:
                continue
            target_stem = _norm_tri_mesh_stem(items[0])
            if not target_stem:
                continue
            # Also load sibling *Races.tri and base *Chargen.tri alongside extensions
            src_rel = "meshes\\" + items[0].lstrip("\\/")
            races_rel = src_rel[:-11] + "Races.tri" if src_rel.lower().endswith("chargen.tri") else ""
            cand_rels = ([races_rel, src_rel] if races_rel else [src_rel]) + [
                "meshes\\actors\\character\\facegenmorphs\\morphs\\" + ext.lstrip("\\/") for ext in items[1:]
            ]
            for crel in cand_rels:
                cp = vfs.resolve(crel, extra_roots=[root], allow_basename_fallback=False)
                if cp is not None and cp.is_file():
                    try:
                        ingest_tri(None, target_stem, cp.read_bytes())
                    except OSError:
                        pass

    for role, mstem, tri in loose_tris:
        try:
            ingest_tri(role, mstem, tri.read_bytes())
        except OSError:
            pass

    tools_dir = vfs.mo2_root / "tools"
    if (tools_dir / "bsa_extractor.py").is_file():
        import sys
        if str(tools_dir) not in sys.path:
            sys.path.insert(0, str(tools_dir))
        import bsa_extractor as be  # type: ignore

        for bsa in bsa_paths:
            try:
                arc = be.open_archive(str(bsa))
            except Exception:
                continue
            with open(bsa, "rb") as bfp:
                for entry in arc.entries:
                    ep = entry["path"].replace("\\", "/").lower()
                    if ep.endswith(".ini") and "facegenmorphs" in ep and "/sliders/" in ep:
                        if "beast" in ep or "argonian" in ep:
                            continue
                        try:
                            txt = arc.read_data(bfp, entry).decode("utf-8-sig", errors="replace")
                            parse_slider_ini_text(txt)
                        except Exception:
                            pass
                    elif ep.endswith(".tri"):
                        role = _classify_tri_role(ep)
                        if not role:
                            continue
                        try:
                            ingest_tri(role, None, arc.read_data(bfp, entry))
                        except Exception:
                            pass

    if cache_file is not None:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_file, "wb") as cfp:
                pickle.dump((cache_key, sliders, tri_banks, nif_tri_banks), cfp, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            pass

    return sliders, tri_banks, nif_tri_banks


def _bake_tintinfo_onto_face_texture(
    base_diffuse_path: Path,
    tint_info: list[dict],
    cfg: ProjectConfig,
    vfs: Mo2Vfs,
    bsa_dirs: list[Path],
    bsa_cache_dir: Path,
    work_dir: Path,
) -> Path | None:
    """Composite RaceMenu `tintInfo` makeup layers (`SkinTone` porcelain lift, eyeshadow, blush, lipstick, beauty mark)
    onto `FemaleHead.dds` / Erin `face*.dds` and save as a PNG file for MaterialCompiler.
    """
    if not tint_info or not base_diffuse_path.is_file():
        return None
    dec = TextureDecoder(cfg.paths.texconv, work_dir / "_tex_cache")
    try:
        base_rgba = dec.decode(base_diffuse_path, linear=False)
    except Exception:
        return None

    h, w, _ = base_rgba.shape
    canvas = base_rgba[:, :, :3].astype(np.float32) / 255.0
    applied_any = False

    # Ensure RaceMenu, High Poly Head & Erin BSAs/dirs are available for TintMasks / Overlays
    tint_bsa_dirs = list(bsa_dirs)
    for r in vfs.search_roots:
        rn = r.name.lower()
        if any(k in rn for k in ("racemenu", "high poly", "高模", "捏脸", "erin", "艾琳")) and r not in tint_bsa_dirs:
            tint_bsa_dirs.append(r)

    for t in tint_info:
        tex_rel = str(t.get("texture") or "").strip()
        col_u32 = int(t.get("color", 0))
        a = ((col_u32 >> 24) & 0xFF) / 255.0
        r = ((col_u32 >> 16) & 0xFF) / 255.0
        g = ((col_u32 >> 8) & 0xFF) / 255.0
        b = (col_u32 & 0xFF) / 255.0
        if not tex_rel or a <= 0.01:
            continue
        low_t = tex_rel.lower()
        if "skintone" in low_t:
            # Creation Engine SkinTone: 0.5 gray is neutral; 0xFFFFFFFF lifts warm/dark raw base skin to fair porcelain!
            canvas = apply_skintone_lift(canvas, (r, g, b), a)
            applied_any = True
            continue
        mp = vfs.resolve(tex_rel, extra_roots=tint_bsa_dirs, allow_basename_fallback=False)
        if mp is None:
            mp = vfs.resolve_from_bsa(tex_rel, extra_bsa_dirs=tint_bsa_dirs, cache_dir=bsa_cache_dir)
        if mp is None and "lip" in low_t:
            fb_lip = r"Actors\Character\Character Assets\TintMasks\FemaleHeadNord_Lips.dds"
            mp = vfs.resolve(fb_lip, extra_roots=tint_bsa_dirs, allow_basename_fallback=False)
            if mp is None:
                mp = vfs.resolve_from_bsa(fb_lip, extra_bsa_dirs=tint_bsa_dirs, cache_dir=bsa_cache_dir)
            a *= 0.70
        if mp is None or not mp.is_file():
            continue
        try:
            m_rgba = dec.decode(mp, linear=False)
        except Exception:
            continue
        if m_rgba.shape[0] != h or m_rgba.shape[1] != w:
            m_img = Image.fromarray(m_rgba, mode="RGBA").resize((w, h), Image.Resampling.BILINEAR)
            m_rgba = np.array(m_img, dtype=np.uint8)

        a_ch = m_rgba[:, :, 3]
        rgb_ch = m_rgba[:, :, :3]
        is_sparse_alpha = (float((a_ch < 128).mean()) > 0.50) and (int(a_ch.max()) > 10)
        if is_sparse_alpha:
            mask_shape = a_ch.astype(np.float32) / 255.0
        else:
            mask_shape = rgb_ch.mean(axis=2).astype(np.float32) / 255.0

        if float((mask_shape > 0.25).mean()) > 0.65:
            continue
        raw_mask = mask_shape * a
        if float(raw_mask.max()) < 0.01:
            continue

        tint_rgb = np.array([r, g, b], dtype=np.float32)[None, None, :]
        tmax = float(tint_rgb.max())
        is_liner = any(k in low_t for k in ("eyeline", "lash"))
        if is_liner and tmax < 0.30:
            eff = np.clip(raw_mask * 0.90, 0.0, 0.95)[:, :, None]
            canvas = canvas * (1.0 - eff) + (canvas * tint_rgb) * eff
        elif "beautymark" in low_t and tmax < 0.30:
            eff = np.clip(raw_mask * 0.50, 0.0, 0.85)[:, :, None]
            canvas = canvas * (1.0 - eff) + (canvas * tint_rgb) * eff
        elif "eyesocket" in low_t:
            # Creation Engine eye-socket tintmasks multiply/shade softly (prevents panda rings or neon purple)
            eff = np.clip(raw_mask * 0.20, 0.0, 0.30)[:, :, None]
            socket_target = np.clip(canvas * (0.45 + 0.55 * tint_rgb), 0.0, 1.0)
            canvas = canvas * (1.0 - eff) + socket_target * eff
        elif any(k in low_t for k in ("frownlines", "dirt", "neck", "forehead", "chin", "nose")):
            eff = np.clip(raw_mask * 0.16, 0.0, 0.28)[:, :, None]
            canvas = canvas * (1.0 - eff) + (0.42 * tint_rgb + 0.60 * canvas) * eff
        elif "lip" in low_t:
            # Soft gamma expansion on Erin's narrow inner-lip gradient so upper/lower lips have natural rose warmth
            lip_shape = np.power(np.clip(mask_shape, 0.0, 1.0), 0.52) * a if "erin" in low_t else raw_mask
            eff = np.clip(lip_shape * 0.78, 0.0, 0.85)[:, :, None]
            warm_lip = np.array([0.88, 0.44, 0.48], dtype=np.float32)[None, None, :] if "erin" in low_t else tint_rgb
            lip_target = np.clip(0.62 * warm_lip + 0.40 * canvas, 0.0, 1.0)
            canvas = canvas * (1.0 - eff) + lip_target * eff
        else:
            # Cheek blush / subtle eyeliner tint
            eff = np.clip(raw_mask * 0.42, 0.0, 0.65)[:, :, None]
            blush_target = np.clip(0.48 * tint_rgb + 0.56 * canvas, 0.0, 1.0)
            canvas = canvas * (1.0 - eff) + blush_target * eff
        applied_any = True

    if not applied_any:
        return None
    out_rgba = base_rgba.copy()
    out_rgba[:, :, :3] = np.clip(np.round(canvas * 255.0), 0, 255).astype(np.uint8)
    out_png = work_dir / "_jslot_baked_face.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img_out = Image.fromarray(out_rgba, mode="RGBA")
    img_out.save(out_png)
    img_out.resize((512, 512), Image.Resampling.LANCZOS).save(work_dir / "_jslot_baked_face_512.png")
    return out_png


def _is_redundant_hair_layer(model_rel: str, edid: str) -> bool:
    low = (model_rel + " " + edid).lower()
    if any(k in low for k in ("virtualground", "virtualbody", "virtualhead", "colhead", "colhmid", "collision", "colbody")):
        return True
    stem = Path(model_rel).stem.lower()
    if stem in ("vg", "vb", "vh") or stem.endswith(("_inv", "_45", "_hl", "_fhl", "_hl1", "_f_hl1")):
        return True
    return False


def _is_hidden_erin_extra_part(model_rel: str, edid: str) -> bool:
    """Filter MuErinRace runtime-hidden emotion overlays/icons & inverted-hull cel-nose cap."""
    low = (model_rel + " " + edid).replace("\\", "/").lower()
    if any(k in low for k in ("emoeye", "erinicon", "elinicon", "animenose", "/icon/", "whisker")):
        return True
    return False


def _load_erin_preset_sidecar(
    jslot_path: Path,
    cfg: ProjectConfig,
    vfs: Mo2Vfs,
) -> dict[str, object]:
    """Parse `SKSE\\Plugins\\ErinRace\\Preset\\<PresetStem>.ini` (+ `Headpart\\*.ini` & `Complexion\\Female\\*.ec`)
    so MuErinRace runtime 3D eyes (`3DEyes.nif` + `3DEyeBase.nif`), eyelash tint (`4_0.ini` `#2F1717`), and `.ec`
    complexion textures are faithfully reconstructed without running SKSE.
    """
    info: dict[str, object] = {
        "eyelash_tint": (0x2F / 255.0, 0x17 / 255.0, 0x17 / 255.0),  # 4_0.ini InitialColor_Alpha = FF2F1717
        "eye_iris_dds": "",
        "eye_mesh": r"Actors\Erin\FaceParts\3DEyes.nif",
        "eyebase_mesh": r"Actors\Erin\FaceParts\3DEyeBase.nif",
        "eyebase_dds": r"Textures\actors\Erin\3DEyeColors\EyeBase.dds",
        "face_textures": {},
    }
    erin_root = Path(cfg.paths.erin_mod) if cfg.paths.erin_mod else Path()
    sidecar = vfs.resolve(rf"SKSE\Plugins\ErinRace\Preset\{jslot_path.stem}.ini", extra_roots=[erin_root] if erin_root.is_dir() else None, allow_basename_fallback=False)
    if sidecar is None or not sidecar.is_file():
        return info

    try:
        lines = sidecar.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except OSError:
        return info

    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if "=" not in line:
            continue
        k, v = [x.strip() for x in line.split("=", 1)]
        kl = k.lower()
        if kl == "headpartuniqueid" and ".ini_" in v:
            # e.g. 2|ErinEyesF_erin3deyecolorset.ini_Li_ne_Eyes_5
            after_ini = v.split(".ini_", 1)[1].strip()
            ini_part = v.split("|", 1)[-1].split(".ini_", 1)[0]
            ini_fname = ini_part.split("_", 1)[-1] + ".ini"
            hp_ini = vfs.resolve(
                rf"SKSE\Plugins\ErinRace\Headpart\{ini_fname}",
                extra_roots=[erin_root] if erin_root.is_dir() else None,
                allow_basename_fallback=False,
            )
            tex_folder = r"Erin\New3DEyeColors"
            if hp_ini and hp_ini.is_file():
                for hl in hp_ini.read_text(encoding="utf-8-sig", errors="replace").splitlines():
                    hs = hl.split("#", 1)[0].strip()
                    if "=" in hs:
                        hk, hv = [x.strip() for x in hs.split("=", 1)]
                        if hk.lower() == "folder":
                            tex_folder = hv
            folder_dir = vfs.resolve(f"Textures\\Actors\\{tex_folder}", extra_roots=[erin_root] if erin_root.is_dir() else None, allow_basename_fallback=False)
            if folder_dir is None and erin_root.is_dir():
                cand_d = erin_root / "Textures" / "actors" / tex_folder
                if cand_d.is_dir():
                    folder_dir = cand_d
            if folder_dir and folder_dir.is_dir():
                folder_leaf = folder_dir.name.lower()
                suf_low = after_ini.lower()
                matched_dds: Path | None = None
                for dds in folder_dir.rglob("*.dds"):
                    rel_sub = dds.relative_to(folder_dir).with_suffix("")
                    key_sub = str(rel_sub).replace("\\", "_").replace("/", "_").lower()
                    key_with_leaf = f"{folder_leaf}_{key_sub}"
                    if suf_low in (key_sub, key_with_leaf):
                        matched_dds = dds
                        break
                if matched_dds is not None:
                    info["eye_iris_dds"] = str(matched_dds)

        elif kl == "extratintcolor":
            for item in v.split(","):
                item = item.strip()
                if "|" not in item:
                    continue
                tag, hex_col = item.split("|", 1)
                if "eyelash" in tag.lower():
                    try:
                        cu = int(hex_col.strip(), 16)
                        ca = ((cu >> 24) & 0xFF) / 255.0
                        if ca > 0.05:
                            info["eyelash_tint"] = (
                                ((cu >> 16) & 0xFF) / 255.0,
                                ((cu >> 8) & 0xFF) / 255.0,
                                (cu & 0xFF) / 255.0,
                            )
                    except ValueError:
                        pass

        elif kl == "skinid" and v.lower().endswith(".ec"):
            ec_p = vfs.resolve(
                rf"SKSE\Plugins\ErinRace\Complexion\Female\{v}",
                extra_roots=[erin_root] if erin_root.is_dir() else None,
                allow_basename_fallback=False,
            )
            if ec_p and ec_p.is_file():
                sec = ""
                ft_ec: dict[int, str] = {}
                for el in ec_p.read_text(encoding="utf-8-sig", errors="replace").splitlines():
                    es = el.split("#", 1)[0].strip()
                    if es.startswith("[") and es.endswith("]"):
                        sec = es[1:-1].strip().lower()
                    elif sec == "head" and "=" in es:
                        ek, ev = [x.strip() for x in es.split("=", 1)]
                        ev_clean = ev.lstrip("\\/")
                        rel_ev = f"Textures\\actors\\Erin\\{ev_clean}"
                        if ek.lower() == "diffuse":
                            ft_ec[0] = rel_ev
                        elif ek.lower() == "normal":
                            ft_ec[1] = rel_ev
                        elif ek.lower() == "subsurface":
                            ft_ec[2] = rel_ev
                        elif ek.lower() == "specular":
                            ft_ec[7] = rel_ev
                if ft_ec:
                    info["face_textures"] = ft_ec

    return info


def _hair_color_int_to_rgb(color_int: int) -> tuple[float, float, float]:
    r = ((color_int >> 16) & 0xFF) / 255.0
    g = ((color_int >> 8) & 0xFF) / 255.0
    b = (color_int & 0xFF) / 255.0
    # 1.55x keeps cool silver/ash/blonde hair tone faithful to Skyrim without clipping to pure white in HD2 PBR
    return (min(1.8, r * 1.55), min(1.8, g * 1.55), min(1.8, b * 1.55))


def load_head_from_jslot(
    jslot_path: str | Path,
    cfg: ProjectConfig,
    vfs: Mo2Vfs,
    bsa_cache_dir: Path,
) -> tuple[list[NifFile], list[tuple[NifShape, str]], list[str]]:
    """Load complete morphed & sculpted head, hair, eyes, brows, and mouth from a RaceMenu `.jslot` preset."""
    jp = Path(jslot_path)
    if not jp.is_file():
        raise FileNotFoundError(f"RaceMenu .jslot preset not found: {jp}")

    data = json.loads(jp.read_text(encoding="utf-8-sig"))
    logs: list[str] = []
    loaded_nifs: list[NifFile] = []
    out_shapes: list[tuple[NifShape, str]] = []

    actor = data.get("actor") or {}
    erin_sidecar = _load_erin_preset_sidecar(jp, cfg, vfs)
    eyelash_tint: tuple[float, float, float] | None = erin_sidecar.get("eyelash_tint")  # type: ignore[assignment]

    # Optional hair transplant from another .jslot (e.g. keeping user's silver BDOR Myriad hair on Erin Race's face!)
    hair_override_parts: list[dict] = []
    if cfg.head.hair_override_jslot:
        hop = Path(cfg.head.hair_override_jslot)
        if not hop.is_file():
            resolved_hop = vfs.resolve(cfg.head.hair_override_jslot)
            if resolved_hop is not None:
                hop = resolved_hop
        if hop.is_file():
            try:
                hdata = json.loads(hop.read_text(encoding="utf-8-sig"))
                hactor = hdata.get("actor") or {}
                if cfg.head.hair_tint_rgb is None and "hairColor" in hactor:
                    actor = dict(actor)
                    actor["hairColor"] = hactor["hairColor"]
                hair_override_parts = list(hdata.get("headParts") or [])
                logs.append(f"jslot hair override loaded from {hop.name}")
            except Exception as exc:
                logs.append(f"jslot hair override skipped ({hop.name}: {exc})")

    hair_tint: tuple[float, float, float] | None = None
    if cfg.head.hair_tint_rgb is not None:
        ht = cfg.head.hair_tint_rgb
        hair_tint = (float(ht[0]), float(ht[1]), float(ht[2]))
    elif "hairColor" in actor:
        hair_tint = _hair_color_int_to_rgb(int(actor["hairColor"]))
        logs.append(f"jslot hairColor=0x{int(actor['hairColor']):06X} -> tint={tuple(round(x, 2) for x in hair_tint)}")

    face_tex_map: dict[int, str] = {}
    for ft in data.get("faceTextures") or []:
        idx = int(ft.get("index", -1))
        tex = str(ft.get("texture") or "").strip()
        if idx >= 0 and tex:
            face_tex_map[idx] = tex
    if not face_tex_map and erin_sidecar.get("face_textures"):
        face_tex_map.update(erin_sidecar["face_textures"])  # type: ignore[arg-type]

    # Pre-scan plugins referenced in headParts so their BSAs are included when loading `.tri` & `sliders/*.ini`
    plugin_cache: dict[str, tuple[Path | None, dict[int, _HdptRec], dict[int, _TxstRec]]] = {}
    bsa_dirs: list[Path] = []
    if cfg.paths.erin_mod and Path(cfg.paths.erin_mod).is_dir():
        bsa_dirs.append(Path(cfg.paths.erin_mod))

    def get_plugin(pl_name: str) -> tuple[Path | None, dict[int, _HdptRec], dict[int, _TxstRec]]:
        if pl_name in plugin_cache:
            return plugin_cache[pl_name]
        hit = next((r / pl_name for r in vfs.search_roots if (r / pl_name).is_file()), None)
        if hit is None and cfg.paths.erin_mod and (Path(cfg.paths.erin_mod) / pl_name).is_file():
            hit = Path(cfg.paths.erin_mod) / pl_name
        if hit is not None:
            if hit.parent not in bsa_dirs:
                bsa_dirs.append(hit.parent)
            hd, tx = _parse_esp_hdpt_txst(hit)
            plugin_cache[pl_name] = (hit, hd, tx)
        else:
            plugin_cache[pl_name] = (None, {}, {})
        return plugin_cache[pl_name]

    def _is_hair_headpart(hp_item: dict) -> bool:
        fi_s = str(hp_item.get("formIdentifier") or "")
        if "|" not in fi_s:
            return False
        pl_s, fh_s = fi_s.split("|", 1)
        _p, hds, _tx = get_plugin(pl_s)
        fn = int(fh_s, 16)
        r = hds.get(fn & 0x00FFFFFF) or hds.get(fn & 0xFFF)
        if r is not None:
            lm = (r.model + " " + r.edid).lower()
            if "hair" in lm and "brow" not in lm and "eyelash" not in lm:
                return True
            if any(k in lm for k in ("femalehead", "mouth", "eye", "brow", "ear", "tail", "horn", "mark", "scar")):
                return False
        return int(hp_item.get("type", -1)) == 3

    head_parts_list: list[dict] = list(data.get("headParts") or [])
    if hair_override_parts:
        override_hairs = [hp_i for hp_i in hair_override_parts if _is_hair_headpart(hp_i)]
        if override_hairs:
            head_parts_list = [hp_i for hp_i in head_parts_list if not _is_hair_headpart(hp_i)] + override_hairs

    detected_race_morph: str | None = None
    is_erin_preset = False
    for hp in head_parts_list:
        fi = str(hp.get("formIdentifier") or "")
        if "|" not in fi:
            continue
        pl_name, fhex = fi.split("|", 1)
        if "erin" in pl_name.lower():
            is_erin_preset = True
        _pl_p, hdpts, _txs = get_plugin(pl_name)
        fnum = int(fhex, 16)
        rec = hdpts.get(fnum & 0x00FFFFFF) or hdpts.get(fnum & 0xFFF)
        if rec is not None and (int(hp.get("type", -1)) == 1 or ("femalehead" in rec.model.lower() and "brow" not in rec.model.lower())):
            detected_race_morph = _infer_race_morph_from_edid(rec.edid, rec.model) or detected_race_morph

    # Load ALL RaceMenu/EFM/HighPolyHead/Erin slider INIs, role-separated banks & per-NIF `.tri` banks!
    sliders, tri_banks, nif_tri_banks = _load_facegen_sliders_and_tris(vfs, bsa_dirs, cache_dir=bsa_cache_dir)
    logs.append(
        f"jslot loaded {len(sliders)} FaceGen slider definitions, {len(tri_banks)} role .tri banks, {len(nif_tri_banks)} per-NIF .tri banks"
        + (f" (race={detected_race_morph})" if detected_race_morph else "")
    )

    morphs = data.get("morphs") or {}
    sculpt_div = float(morphs.get("sculptDivisor") or 10000.0)
    sculpt_entries: list[dict] = list(morphs.get("sculpt") or [])
    default_block = morphs.get("default") or {}
    default_vals: list[float] = list(default_block.get("morphs") or [])
    default_presets: list[int] = list(default_block.get("presets") or [])
    custom_sliders: list[dict] = list(morphs.get("custom") or [])

    active_tri_morphs: list[tuple[str, float]] = []
    if detected_race_morph:
        active_tri_morphs.append((detected_race_morph, 1.0))

    for p_idx, p_val in enumerate(default_presets):
        if p_idx < len(VANILLA_CHARGEN_PRESETS) and 0 <= int(p_val) < 1000:
            active_tri_morphs.append((f"{VANILLA_CHARGEN_PRESETS[p_idx]}{int(p_val) + 1}".lower(), 1.0))

    for m_idx, raw_v in enumerate(default_vals):
        if m_idx >= len(VANILLA_CHARGEN_MORPHS):
            break
        v = float(raw_v)
        if abs(v) < 1e-4 or abs(v) > 10.0:
            continue
        lo_m, hi_m = VANILLA_CHARGEN_MORPHS[m_idx]
        if v < 0:
            active_tri_morphs.append((lo_m.lower(), -v))
        else:
            active_tri_morphs.append((hi_m.lower(), v))

    for cs in custom_sliders:
        sname = str(cs.get("name") or "").strip().lower()
        val = float(cs.get("value", 0.0))
        if not sname or abs(val) < 1e-4 or abs(val) > 20.0:
            continue
        # Skip transient lip-sync dialogue morphs (e.g. EXPR_DialogueHappy) so the exported rest face stays calm
        if sname.startswith("expr_dialogue"):
            continue
        spec = sliders.get(sname)
        if spec is not None:
            if spec.kind == "slider":
                if val < 0 and spec.lower and spec.lower != "none":
                    active_tri_morphs.append((spec.lower, -val))
                elif val > 0 and spec.upper and spec.upper != "none":
                    active_tri_morphs.append((spec.upper, val))
            elif spec.kind == "preset" and val > 0:
                idx = int(round(val))
                if idx > 0:
                    active_tri_morphs.append((f"{spec.lower}{idx}", 1.0))
        else:
            active_tri_morphs.append((sname, val))

    def _apply_tri_morphs_and_sculpt(shape: NifShape, role_hint: str, model_rel: str) -> tuple[int, int]:
        nv = len(shape.vertices)
        tri_hits = 0
        mstem = _norm_tri_mesh_stem(model_rel)
        bank = nif_tri_banks.get(mstem) if mstem else None
        if bank is None:
            bank = tri_banks.get((role_hint, nv))
        if bank:
            delta_acc = np.zeros((nv, 3), dtype=np.float64)
            for mname, weight in active_tri_morphs:
                entry = bank.get(mname)
                if entry is None and mname in MORPH_ALIASES:
                    entry = bank.get(MORPH_ALIASES[mname])
                if entry is None and mname.startswith("rm_"):
                    stripped = mname[3:]
                    entry = bank.get(stripped) or (bank.get(MORPH_ALIASES[stripped]) if stripped in MORPH_ALIASES else None)
                if entry is None:
                    continue
                scale, arr_i16 = entry
                if len(arr_i16) != nv:
                    continue
                delta_acc += arr_i16.astype(np.float64) * (float(scale) * float(weight))
                tri_hits += 1
            if tri_hits > 0:
                shape.vertices = shape.vertices + delta_acc

        # Apply sculpt deltas on top of .tri morphs!
        sculpt_hits = 0
        best_sc = None
        mstem_leaf = Path(mstem).name.lower() if mstem else ""
        for sc in sculpt_entries:
            if int(sc.get("vertices", -1)) != nv:
                continue
            host = str(sc.get("host") or "").replace("\\", "/").lower()
            if mstem_leaf and mstem_leaf in host:
                best_sc = sc
                break
            if role_hint == "face" and "head" in host and "brow" not in host:
                best_sc = sc
                break
            if role_hint == "eyelash" and "eyelash" in host:
                best_sc = sc
                break
            if role_hint == "eyes" and "eye" in host and "eyelash" not in host and "emoeye" not in host:
                best_sc = sc
                break
            if role_hint == "brows" and "brow" in host:
                best_sc = sc
                break
            if role_hint == "mouth" and "mouth" in host:
                best_sc = sc
                break
        if best_sc is None:
            cands = [sc for sc in sculpt_entries if int(sc.get("vertices", -1)) == nv]
            if len(cands) == 1:
                best_sc = cands[0]
        if best_sc is not None:
            for row in best_sc.get("data") or []:
                if len(row) < 4:
                    continue
                vi = int(row[0])
                if 0 <= vi < nv:
                    shape.vertices[vi, 0] += float(row[1]) / sculpt_div
                    shape.vertices[vi, 1] += float(row[2]) / sculpt_div
                    shape.vertices[vi, 2] += float(row[3]) / sculpt_div
                    sculpt_hits += 1

        if (tri_hits > 0 or sculpt_hits > 0) and len(shape.triangles) > 0:
            shape.normals = _compute_vertex_normals(shape.vertices, shape.triangles)
        return tri_hits, sculpt_hits

    # Pre-bake RaceMenu tintInfo makeup onto FemaleHead.dds / Erin face*.dds if available
    baked_face_png: Path | None = None
    if data.get("tintInfo") and face_tex_map.get(0):
        base_face_p = vfs.resolve(face_tex_map[0], extra_roots=bsa_dirs)
        if base_face_p is None:
            base_face_p = vfs.resolve_from_bsa(face_tex_map[0], extra_bsa_dirs=bsa_dirs, cache_dir=bsa_cache_dir)
        if base_face_p is not None:
            baked_face_png = _bake_tintinfo_onto_face_texture(
                base_face_p, data["tintInfo"], cfg, vfs, bsa_dirs, bsa_cache_dir, bsa_cache_dir.parent
            )
            if baked_face_png:
                logs.append(f"jslot baked tintInfo makeup -> {baked_face_png.name}")

    eye_override_path: Path | None = None
    if cfg.head.eye_diffuse_override:
        cand_eye = vfs.resolve(cfg.head.eye_diffuse_override, extra_roots=bsa_dirs)
        if cand_eye is not None and cand_eye.is_file():
            eye_override_path = cand_eye

    def resolve_asset(rel: str) -> Path | None:
        if not rel:
            return None
        p = vfs.resolve(rel, extra_roots=bsa_dirs)
        if p is not None:
            return p
        return vfs.resolve_from_bsa(rel, extra_bsa_dirs=bsa_dirs, cache_dir=bsa_cache_dir)

    seen_nifs: set[str] = set()

    def load_hdpt_model(
        model_rel: str,
        role_hint: str,
        role_prefix: str,
        tx_override: dict[int, str] | None,
        is_hair: bool,
        is_face: bool,
        edid_hint: str = "",
    ) -> None:
        if not model_rel:
            return
        # Erin's 648-strand BrowsHighpoly.nif relies on true alpha blending and breaks into dashed clumps under
        # HD2's binary alphaclip; swap to Erin's continuous UV-identical Brows.nif card mesh for crisp arches!
        if role_hint == "brows" and "browshighpoly.nif" in model_rel.lower():
            card_cand = model_rel[:-17] + "Brows.nif"
            if resolve_asset("meshes\\" + card_cand.lstrip("\\/")) is not None:
                model_rel = card_cand
        rel = model_rel if model_rel.lower().startswith("meshes\\") else ("meshes\\" + model_rel.lstrip("\\/"))
        k = rel.lower()
        if k in seen_nifs:
            return
        seen_nifs.add(k)

        p = resolve_asset(rel)
        if p is None:
            logs.append(f"jslot part missing NIF: {rel}")
            return
        nf = read_nif(p)
        loaded_nifs.append(nf)
        for s in nf.shapes:
            # Skip non-Erin scalp hairline shadow cap (`Hl`/`Hairline`) on Erin's rounder anime forehead to prevent Z-fighting
            if is_hair and is_erin_preset and "erin" not in k and s.name.lower() in ("hl", "hairline"):
                continue
            if is_face:
                s.is_dynamic_head = True
                s._unmorphed_vertices = s.vertices.copy()  # type: ignore[attr-defined]
            if tx_override:
                max_slot = max(max(tx_override.keys()) + 1, len(s.shader.textures))
                texs = list(s.shader.textures) + [""] * (max_slot - len(s.shader.textures))
                for slot_i, tpath in tx_override.items():
                    if tpath:
                        texs[slot_i] = tpath
                s.shader.textures = texs
            if is_face and baked_face_png is not None and s.shader.textures:
                s.shader.textures[0] = str(baked_face_png)

            # Optional eye iris override (never overwrite 3DEyeBase sclera!)
            if role_hint == "eyes" and eye_override_path is not None and "base" not in s.name.lower() and "base" not in rel.lower():
                if s.shader.textures:
                    s.shader.textures[0] = str(eye_override_path)

            # Pre-extract any BSA-only textures referenced by this shape
            for ti, tpath in enumerate(list(s.shader.textures)):
                if tpath and vfs.resolve(tpath, extra_roots=bsa_dirs) is None:
                    ext_p = vfs.resolve_from_bsa(tpath, extra_bsa_dirs=bsa_dirs, cache_dir=bsa_cache_dir)
                    if ext_p is not None:
                        s.shader.textures[ti] = str(ext_p)

            if is_hair and hair_tint is not None:
                s.shader.shader_type = 6
                s.shader.hair_tint = hair_tint
            elif role_hint == "eyelash" and eyelash_tint is not None:
                # MuErinRace 4_0.ini tints white Neweyelash_*.dds geometry to dark espresso/black (#2F1717)
                low_tex0 = (s.shader.diffuse_path or "").lower()
                if "neweyelash" in low_tex0 or "neweyelash" in edid_hint.lower():
                    s.shader.shader_type = 6
                    s.shader.hair_tint = eyelash_tint
            elif role_hint == "brows" and hair_tint is not None:
                if max(hair_tint) < 0.70:
                    s.shader.shader_type = 6
                    s.shader.hair_tint = hair_tint
                else:
                    s.shader.hair_tint = None

            if role_hint in ("face", "eyes", "eyelash", "brows", "mouth", "extra"):
                n_tri, n_sc = _apply_tri_morphs_and_sculpt(s, role_hint, rel)
                if role_hint == "brows" and n_sc == 0 and any(int(sc.get("vertices", 0)) > 1500 for sc in sculpt_entries):
                    # Keep unsculpted brow card cleanly in front of sculpted forehead skin (+Y is forward in Skyrim)
                    s.vertices = s.vertices.copy()
                    s.vertices[:, 1] += 0.22
                if n_tri > 0 or n_sc > 0:
                    logs.append(f"jslot {s.name} ({role_hint}): applied {n_tri} .tri morphs + {n_sc} sculpt deltas")
            elif is_hair and is_erin_preset and "erin" not in k:
                # Non-Erin hairstyles (e.g. BDOR Myriad) are modeled on flatter vanilla/HPH foreheads; give a modest
                # forward (+Y) clearance without lifting the hairline up (+Z), keeping forehead proportions compact!
                s.vertices = s.vertices.copy()
                s.vertices[:, 1] += 0.42

            out_shapes.append((s, role_prefix))

    loaded_erin_3deyes = False
    for hp in head_parts_list:
        fi = str(hp.get("formIdentifier") or "")
        if "|" not in fi:
            continue
        pl_name, fhex = fi.split("|", 1)
        fnum = int(fhex, 16)
        hp_type = int(hp.get("type", -1))

        _pl_path, hdpts, txsts = get_plugin(pl_name)
        rec = hdpts.get(fnum & 0x00FFFFFF) or hdpts.get(fnum & 0xFFF)
        if rec is None:
            # Handle MuErinRace virtual heap FormIDs (0xC7FFxx) for runtime-generated 3D Eyes!
            if "erin" in pl_name.lower() and (fnum & 0x00FF0000) >= 0x00C00000 and not loaded_erin_3deyes:
                iris_dds = str(erin_sidecar.get("eye_iris_dds") or "") or cfg.head.eye_diffuse_override or cfg.head.fallback_eye_dds
                load_hdpt_model(
                    str(erin_sidecar["eye_mesh"]),
                    "eyes",
                    "head_eyes",
                    {0: iris_dds, 1: r"Textures\actors\Erin\3DEyeColors\Eye_n.dds"},
                    is_hair=False,
                    is_face=False,
                    edid_hint="Erin3DEyes",
                )
                load_hdpt_model(
                    str(erin_sidecar["eyebase_mesh"]),
                    "eyes",
                    "head_eyebase",
                    {0: str(erin_sidecar["eyebase_dds"]), 1: r"Textures\actors\Erin\3DEyeColors\Eye_n.dds"},
                    is_hair=False,
                    is_face=False,
                    edid_hint="Erin3DEyeBase",
                )
                loaded_erin_3deyes = True
                logs.append(f"jslot resolved MuErinRace dynamic 3DEyes ({fi}) -> {Path(iris_dds).name if iris_dds else 'default'}")
                continue
            logs.append(f"jslot HDPT not found: {fi}")
            continue

        low_mod = rec.model.lower()
        low_ed = rec.edid.lower()
        if _is_hidden_erin_extra_part(low_mod, low_ed):
            continue
        if "eyelash" in low_mod or "eyelash" in low_ed:
            role_hint, role_prefix = "eyelash", "head_lash"
        elif "mouth" in low_mod or "mouth" in low_ed:
            role_hint, role_prefix = "mouth", "head_mouth"
        elif "brow" in low_mod or "brow" in low_ed or hp_type == 23:
            role_hint, role_prefix = "brows", "head_brows"
        elif ("femalehead" in low_mod or "femalehead" in low_ed) and "brow" not in low_mod and "mask" not in low_mod:
            role_hint, role_prefix = "face", "head_face"
        elif ("hair" in low_mod or "hair" in low_ed) and "ear" not in low_mod and "tail" not in low_mod:
            role_hint, role_prefix = "hair", "head_hair"
        elif "eye" in low_mod or "eye" in low_ed or hp_type in (2, 22):
            role_hint, role_prefix = "eyes", "head_eyes"
        elif hp_type == 1 and ("head" in low_mod or "face" in low_ed):
            role_hint, role_prefix = "face", "head_face"
        elif hp_type == 3:
            role_hint, role_prefix = "hair", "head_hair"
        elif hp_type == 0 and not is_erin_preset:
            role_hint, role_prefix = "mouth", "head_mouth"
        else:
            role_hint, role_prefix = "extra", "head_extra"

        # Skip full-face gloom/scar masks unless explicitly desired (e.g. Nunna Scar11 gloom shadow)
        if role_hint == "extra" and "maskfullface" in low_mod:
            continue
        if role_hint == "mouth" and cfg.head.skip_mouth_interior:
            continue

        tx_ov: dict[int, str] | None = None
        if role_hint == "face" and face_tex_map:
            tx_ov = dict(face_tex_map)
        elif rec.txst_ref:
            trec = txsts.get(rec.txst_ref & 0x00FFFFFF) or txsts.get(rec.txst_ref & 0xFFF)
            if trec:
                tx_ov = dict(trec.textures)

        if rec.model and not _is_redundant_hair_layer(rec.model, rec.edid):
            load_hdpt_model(
                rec.model,
                role_hint,
                role_prefix,
                tx_ov,
                is_hair=(role_hint == "hair"),
                is_face=(role_hint == "face"),
                edid_hint=rec.edid,
            )

        for ep_id in rec.extra_parts:
            erec = hdpts.get(ep_id & 0x00FFFFFF) or hdpts.get(ep_id & 0xFFF)
            if erec is None or not erec.model:
                continue
            if _is_redundant_hair_layer(erec.model, erec.edid) or _is_hidden_erin_extra_part(erec.model, erec.edid):
                continue
            etx = None
            if erec.txst_ref:
                etrec = txsts.get(erec.txst_ref & 0x00FFFFFF) or txsts.get(erec.txst_ref & 0xFFF)
                if etrec:
                    etx = dict(etrec.textures)
            load_hdpt_model(
                erec.model,
                role_hint,
                role_prefix,
                etx,
                is_hair=(role_hint == "hair"),
                is_face=False,
                edid_hint=erec.edid,
            )

    return loaded_nifs, out_shapes, logs
