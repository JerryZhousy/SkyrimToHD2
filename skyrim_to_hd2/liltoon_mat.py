"""Pure-stdlib Unity ``.mat`` / ``.prefab`` / ``.meta`` and lilToon property parser.

Designed cleanly from Unity YAML serialization formats and public lilToon property
semantics (no third-party runtime dependencies). Supports:
- Unity ``Material`` YAML parsing (``m_Shader``, ``m_Parent``, ``m_CustomRenderQueue``,
  ``stringTagMap``, ``m_ValidKeywords`` / ``m_ShaderKeywords``, ``m_TexEnvs``,
  ``m_Floats``, ``m_Ints``, ``m_Colors``)
- Recursive Unity Material Variant inheritance resolution (cycle-safe)
- Surface mode classification (``OPAQUE`` / ``CUTOUT`` / ``BLEND``), ``_Cutoff``,
  double-sidedness (``_Cull == 0``), and ``_Invisible`` skipping
- Unity ``.meta`` normal-map orientation parsing (``flipGreenChannel`` / ``textureType``)
- Unity ``.prefab`` per-renderer ``m_Materials`` and ``PrefabInstance`` override extraction
- Structured lilToon lighting / PBR / layer profile extraction for VRC texture baking
  and Helldivers 2 native DXBC shader mapping
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any


# Canonical Unity standard / lilToon shader property -> surface hints.
_CUTOUT_SHADER_HINTS = ("cutout",)
_TRANSPARENT_SHADER_HINTS = ("transparent", "twopass", "two_pass", "fade", "overlay", "refraction", "gem")
_MULTI_SHADER_HINTS = ("multi",)


def _strip_yaml_quotes(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and ((s[0] == "'" and s[-1] == "'") or (s[0] == '"' and s[-1] == '"')):
        return s[1:-1]
    return s


def _parse_yaml_keyword_tokens(rest: str) -> list[str]:
    s = rest.strip()
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_strip_yaml_quotes(part.strip()) for part in inner.split(",") if part.strip()]
    return [_strip_yaml_quotes(tok) for tok in s.split() if tok]


def _parse_inline_brace_dict(inner: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in inner.split(","):
        if ":" not in part:
            continue
        k, v = part.split(":", 1)
        out[k.strip()] = _strip_yaml_quotes(v.strip())
    return out


def _parse_file_ref(val: str) -> tuple[int, str, int]:
    """Parse ``{fileID: 2800000, guid: <32hex>, type: 3}`` -> ``(file_id, guid, type)``."""
    s = val.strip()
    if s.startswith("{") and s.endswith("}"):
        d = _parse_inline_brace_dict(s[1:-1])
        try:
            fid = int(d.get("fileID", "0"))
        except ValueError:
            fid = 0
        guid = d.get("guid", "").strip().lower()
        try:
            tp = int(d.get("type", "0"))
        except ValueError:
            tp = 0
        return fid, guid, tp
    return 0, "", 0


def _parse_float_pair(val: str, default: tuple[float, float]) -> tuple[float, float]:
    s = val.strip()
    if s.startswith("{") and s.endswith("}"):
        d = _parse_inline_brace_dict(s[1:-1])
        try:
            return (float(d.get("x", default[0])), float(d.get("y", default[1])))
        except ValueError:
            return default
    return default


def _parse_color_rgba(val: str) -> tuple[float, float, float, float] | None:
    s = val.strip()
    if s.startswith("{") and s.endswith("}"):
        d = _parse_inline_brace_dict(s[1:-1])
        if all(k in d for k in ("r", "g", "b", "a")):
            try:
                return (float(d["r"]), float(d["g"]), float(d["b"]), float(d["a"]))
            except ValueError:
                return None
    return None


@dataclass
class ParsedUnityMaterial:
    """Structured representation of a Unity ``Material`` asset (pre- or post-inheritance)."""

    name: str = ""
    mat_path: Path | None = None
    shader_guid: str = ""
    parent_guid: str = ""
    custom_render_queue: int = -1
    string_tags: dict[str, str] = field(default_factory=dict)
    keywords: list[str] = field(default_factory=list)
    tex_envs: dict[str, dict[str, Any]] = field(default_factory=dict)
    floats: dict[str, float] = field(default_factory=dict)
    ints: dict[str, int] = field(default_factory=dict)
    colors: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)
    modified_props: set[str] = field(default_factory=set)

    def get_float(self, key: str, default: float = 0.0) -> float:
        if key in self.floats:
            return float(self.floats[key])
        if key in self.ints:
            return float(self.ints[key])
        return float(default)

    def get_int(self, key: str, default: int = 0) -> int:
        if key in self.ints:
            return int(self.ints[key])
        if key in self.floats:
            return int(round(self.floats[key]))
        return int(default)

    def get_color(self, key: str, default: tuple[float, float, float, float] | None = None) -> tuple[float, float, float, float] | None:
        return self.colors.get(key, default)

    def get_tex_guid(self, *keys: str) -> str:
        for k in keys:
            entry = self.tex_envs.get(k)
            if isinstance(entry, dict):
                fid = int(entry.get("file_id", 0) or 0)
                guid = str(entry.get("guid") or "").strip().lower()
                if fid != 0 and len(guid) == 32:
                    return guid
        return ""

    def get_tex_transform(self, key: str) -> tuple[tuple[float, float], tuple[float, float]]:
        entry = self.tex_envs.get(key)
        if isinstance(entry, dict):
            sc = entry.get("scale", (1.0, 1.0))
            of = entry.get("offset", (0.0, 0.0))
            return (float(sc[0]), float(sc[1])), (float(of[0]), float(of[1]))
        return (1.0, 1.0), (0.0, 0.0)


def parse_unity_material_yaml(text: str, *, mat_path: Path | None = None) -> ParsedUnityMaterial:
    """Parse Unity YAML ``.mat`` text without requiring PyYAML."""
    mat = ParsedUnityMaterial(name=mat_path.stem if mat_path is not None else "", mat_path=mat_path)
    section = ""
    sub_section = ""
    cur_tex_key = ""
    lines = text.splitlines()
    for raw in lines:
        if not raw.strip() or raw.lstrip().startswith("#") or raw.startswith("%") or raw.startswith("---"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        stripped = raw.strip()

        if indent <= 2 and not stripped.startswith("- "):
            sub_section = ""
            cur_tex_key = ""
            if stripped.startswith("m_Name:"):
                val = _strip_yaml_quotes(stripped.split(":", 1)[1])
                if val:
                    mat.name = val
                section = ""
            elif stripped.startswith("m_Shader:"):
                _, guid, _ = _parse_file_ref(stripped.split(":", 1)[1])
                mat.shader_guid = guid
                section = ""
            elif stripped.startswith("m_Parent:"):
                fid, guid, _ = _parse_file_ref(stripped.split(":", 1)[1])
                if fid != 0 and guid:
                    mat.parent_guid = guid
                section = ""
            elif stripped.startswith("m_ShaderKeywords:"):
                rest = stripped.split(":", 1)[1].strip()
                if rest and rest != "[]":
                    for kw in _parse_yaml_keyword_tokens(rest):
                        if kw and kw not in mat.keywords:
                            mat.keywords.append(kw)
                section = "m_ShaderKeywords" if not rest else ""
            elif stripped.startswith("m_ValidKeywords:"):
                rest = stripped.split(":", 1)[1].strip()
                if rest and rest != "[]" and rest.startswith("["):
                    for kw in _parse_yaml_keyword_tokens(rest):
                        if kw and kw not in mat.keywords:
                            mat.keywords.append(kw)
                    section = ""
                else:
                    section = "m_ValidKeywords" if rest != "[]" else ""
            elif stripped.startswith("m_CustomRenderQueue:"):
                try:
                    mat.custom_render_queue = int(stripped.split(":", 1)[1].strip())
                except ValueError:
                    pass
                section = ""
            elif stripped.startswith("stringTagMap:"):
                rest = stripped.split(":", 1)[1].strip()
                if rest.startswith("{") and rest.endswith("}"):
                    mat.string_tags.update(_parse_inline_brace_dict(rest[1:-1]))
                    section = ""
                else:
                    section = "stringTagMap"
            elif stripped.startswith("m_ModifiedSerializedProperties:"):
                rest = stripped.split(":", 1)[1].strip()
                section = "m_ModifiedSerializedProperties" if not rest else ""
            elif stripped.startswith("m_SavedProperties:"):
                section = "m_SavedProperties"
            else:
                if ":" in stripped:
                    section = ""
            continue

        if section == "stringTagMap":
            if ":" in stripped:
                k, v = stripped.split(":", 1)
                mat.string_tags[k.strip()] = _strip_yaml_quotes(v.strip())
            continue

        if section in ("m_ValidKeywords", "m_ShaderKeywords"):
            if stripped.startswith("- "):
                kw = _strip_yaml_quotes(stripped[2:])
                if kw and kw not in mat.keywords:
                    mat.keywords.append(kw)
            continue

        if section == "m_ModifiedSerializedProperties":
            if stripped.startswith("- "):
                prop_name = _strip_yaml_quotes(stripped[2:])
                if prop_name:
                    mat.modified_props.add(prop_name)
            continue

        if section == "m_SavedProperties":
            if indent <= 4 and stripped.endswith(":") and not stripped.startswith("- "):
                sub_section = stripped[:-1].strip()
                cur_tex_key = ""
                continue

            if sub_section == "m_TexEnvs":
                if stripped.startswith("- ") and stripped.endswith(":"):
                    cur_tex_key = stripped[2:-1].strip()
                    mat.tex_envs.setdefault(
                        cur_tex_key,
                        {"file_id": 0, "guid": "", "scale": (1.0, 1.0), "offset": (0.0, 0.0)},
                    )
                elif cur_tex_key:
                    if stripped.startswith("m_Texture:"):
                        fid, guid, _ = _parse_file_ref(stripped.split(":", 1)[1])
                        mat.tex_envs[cur_tex_key]["file_id"] = fid
                        mat.tex_envs[cur_tex_key]["guid"] = guid
                    elif stripped.startswith("m_Scale:"):
                        mat.tex_envs[cur_tex_key]["scale"] = _parse_float_pair(stripped.split(":", 1)[1], (1.0, 1.0))
                    elif stripped.startswith("m_Offset:"):
                        mat.tex_envs[cur_tex_key]["offset"] = _parse_float_pair(stripped.split(":", 1)[1], (0.0, 0.0))
            elif sub_section in ("m_Floats", "m_Ints"):
                if stripped.startswith("- ") and ":" in stripped:
                    k, v = stripped[2:].split(":", 1)
                    k = k.strip()
                    try:
                        if sub_section == "m_Ints":
                            mat.ints[k] = int(round(float(v.strip())))
                        else:
                            mat.floats[k] = float(v.strip())
                    except ValueError:
                        pass
            elif sub_section == "m_Colors":
                if stripped.startswith("- ") and ":" in stripped:
                    k, v = stripped[2:].split(":", 1)
                    c = _parse_color_rgba(v)
                    if c is not None:
                        mat.colors[k.strip()] = c

    return mat


def resolve_unity_material_chain(
    mat_path: Path,
    guid_abs: dict[str, str] | None = None,
    *,
    _seen: set[str] | None = None,
) -> ParsedUnityMaterial:
    """Resolve Material Variant ``m_Parent`` inheritance chain (child overrides parent)."""
    key = str(mat_path.resolve()).lower() if mat_path.exists() else str(mat_path).lower()
    seen = set(_seen or ())
    if key in seen or not mat_path.is_file():
        return ParsedUnityMaterial(name=mat_path.stem, mat_path=mat_path)
    seen.add(key)

    child = parse_unity_material_yaml(mat_path.read_text(encoding="utf-8", errors="replace"), mat_path=mat_path)
    pguid = child.parent_guid.lower()
    if not pguid or not guid_abs or pguid not in guid_abs:
        return child

    parent_path = Path(guid_abs[pguid])
    if not parent_path.is_file():
        return child
    parent = resolve_unity_material_chain(parent_path, guid_abs, _seen=seen)

    merged = ParsedUnityMaterial(
        name=child.name or parent.name,
        mat_path=child.mat_path,
        shader_guid=child.shader_guid if (child.shader_guid and child.shader_guid != "0" * 32) else parent.shader_guid,
        parent_guid=child.parent_guid,
        custom_render_queue=child.custom_render_queue if child.custom_render_queue >= 0 else parent.custom_render_queue,
        string_tags={**parent.string_tags, **child.string_tags},
        keywords=list(dict.fromkeys(list(parent.keywords) + list(child.keywords))),
        tex_envs={k: dict(v) for k, v in parent.tex_envs.items()},
        floats=dict(parent.floats),
        ints=dict(parent.ints),
        colors=dict(parent.colors),
        modified_props=set(parent.modified_props) | set(child.modified_props),
    )
    for k, v in child.tex_envs.items():
        merged.tex_envs[k] = dict(v)
    merged.floats.update(child.floats)
    merged.ints.update(child.ints)
    merged.colors.update(child.colors)
    return merged


def classify_surface_mode(
    mat: ParsedUnityMaterial,
    guid_abs: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Determine ``OPAQUE`` / ``CUTOUT`` / ``BLEND``, cutoff, double-sidedness, and invisibility."""
    invisible = mat.get_float("_Invisible", 0.0) >= 0.5
    cull_mode = mat.get_int("_Cull", 2)
    double_sided = cull_mode == 0
    cutoff = max(0.0, min(1.0, mat.get_float("_Cutoff", 0.5)))

    shader_name = ""
    if mat.shader_guid and guid_abs and mat.shader_guid in guid_abs:
        shader_name = Path(guid_abs[mat.shader_guid]).stem
    s_low = shader_name.lower()

    render_type = str(mat.string_tags.get("RenderType") or "").strip().lower()
    rq = int(mat.custom_render_queue)
    kw_set = {k.upper() for k in mat.keywords}
    has_trans_mode = ("_TransparentMode" in mat.floats) or ("_TransparentMode" in mat.ints)
    t_mode = mat.get_int("_TransparentMode", 0)

    shader_kind = "opaque"
    surface_mode = "OPAQUE"

    if any(tok in s_low for tok in _MULTI_SHADER_HINTS) or has_trans_mode:
        shader_kind = "multi"
        if t_mode >= 2:
            surface_mode = "BLEND"
        elif t_mode == 1:
            surface_mode = "CUTOUT"
        else:
            surface_mode = "OPAQUE"
    elif any(tok in s_low for tok in _CUTOUT_SHADER_HINTS):
        shader_kind = "cutout"
        surface_mode = "CUTOUT"
    elif any(tok in s_low for tok in _TRANSPARENT_SHADER_HINTS):
        shader_kind = "transparent"
        surface_mode = "BLEND"
    elif render_type == "transparentcutout" or "_ALPHATEST_ON" in kw_set:
        shader_kind = "cutout"
        surface_mode = "CUTOUT"
    elif render_type == "transparent" or "_ALPHABLEND_ON" in kw_set or "_ALPHAPREMULTIPLY_ON" in kw_set:
        shader_kind = "transparent"
        surface_mode = "BLEND"
    elif rq >= 2900:
        shader_kind = "transparent"
        surface_mode = "BLEND"
    elif 2400 <= rq < 2900:
        shader_kind = "cutout"
        surface_mode = "CUTOUT"

    # Explicit `_Color.a <= 0.05` transparent lenses
    base_col = mat.get_color("_BaseColor") or mat.get_color("_Color")
    if base_col is not None and base_col[3] <= 0.05:
        invisible = True

    return {
        "surface_mode": surface_mode,
        "cutoff": float(cutoff),
        "double_sided": bool(double_sided),
        "cull_mode": int(cull_mode),
        "invisible": bool(invisible),
        "shader_kind": shader_kind,
        "shader_name": shader_name,
    }


def parse_unity_tex_meta(tex_path: str | Path) -> dict[str, Any]:
    """Read sibling ``<tex>.meta`` for Unity ``TextureImporter`` settings."""
    p = Path(tex_path)
    meta_p = Path(str(p) + ".meta")
    info: dict[str, Any] = {
        "exists": meta_p.is_file(),
        "flip_green_channel": False,
        "is_normal_map": False,
        "srgb": True,
        "alpha_is_transparency": False,
    }
    if not meta_p.is_file():
        return info
    try:
        txt = meta_p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return info
    m_flip = re.search(r"^\s*flipGreenChannel:\s*(\d+)\s*$", txt, re.M)
    if m_flip:
        info["flip_green_channel"] = int(m_flip.group(1)) != 0
    m_type = re.search(r"^\s*textureType:\s*(\d+)\s*$", txt, re.M)
    if m_type:
        info["is_normal_map"] = int(m_type.group(1)) == 8
    m_srgb = re.search(r"^\s*sRGBTexture:\s*(\d+)\s*$", txt, re.M)
    if m_srgb:
        info["srgb"] = int(m_srgb.group(1)) != 0
    m_ait = re.search(r"^\s*alphaIsTransparency:\s*(\d+)\s*$", txt, re.M)
    if m_ait:
        info["alpha_is_transparency"] = int(m_ait.group(1)) != 0
    return info


def parse_prefab_material_bindings(
    prefab_path: str | Path,
    guid_abs: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Parse Unity ``.prefab`` per-renderer ``m_Materials`` and ``PrefabInstance`` overrides.

    Returns ``{
        "by_renderer": {renderer_go_name: [mat_abs_or_guid, ...]},
        "instance_slot_overrides": {target_file_id: {slot_idx: mat_abs_or_guid}},
        "all_materials": [mat_abs_path, ...],
    }``.
    """
    p = Path(prefab_path)
    if not p.is_file():
        return {"by_renderer": {}, "instance_slot_overrides": {}, "all_materials": []}
    txt = p.read_text(encoding="utf-8", errors="replace")
    gmap = {k.lower(): v for k, v in (guid_abs or {}).items()}

    def _resolve_mat_ref(guid: str) -> str:
        g = (guid or "").lower()
        if not g:
            return ""
        ap = gmap.get(g, "")
        if ap and ap.lower().endswith(".mat"):
            return ap
        return ""

    go_names: dict[str, str] = {}
    renderers: list[tuple[str, list[str]]] = []
    renderer_go_fid: dict[str, str] = {}
    inst_overrides: dict[str, dict[int, str]] = {}
    inst_names: dict[str, str] = {}
    all_mats: list[str] = []
    seen_mats: set[str] = set()

    def _push_mat(mpath: str) -> None:
        if mpath and mpath not in seen_mats:
            seen_mats.add(mpath)
            all_mats.append(mpath)

    docs = re.split(r"^--- !u!(\d+)\s+&(-?\d+).*$", txt, flags=re.M)
    # docs = [header, class_id_0, file_id_0, body_0, class_id_1, ...]
    for i in range(1, len(docs) - 2, 3):
        cls_id = docs[i]
        fid = docs[i + 1]
        body = docs[i + 2]
        if cls_id == "1":
            m_name = re.search(r"^\s+m_Name:\s*(.+?)\s*$", body, re.M)
            if m_name:
                go_names[fid] = _strip_yaml_quotes(m_name.group(1))
        elif cls_id in ("23", "137"):
            m_go = re.search(r"^\s+m_GameObject:\s*\{fileID:\s*(-?\d+)\}", body, re.M)
            go_fid = m_go.group(1) if m_go else ""
            m_block = re.search(r"^\s+m_Materials:\s*\n((?:\s+-\s*\{[^}]*\}\s*\n?)*)", body, re.M)
            mats_list: list[str] = []
            if m_block:
                for line in m_block.group(1).splitlines():
                    _mfid, mguid, _mtp = _parse_file_ref(line.lstrip()[2:] if line.lstrip().startswith("- ") else line)
                    resolved = _resolve_mat_ref(mguid)
                    _push_mat(resolved)
                    mats_list.append(resolved or mguid)
            if go_fid:
                renderer_go_fid[fid] = go_fid
            if go_fid and mats_list:
                renderers.append((go_fid, mats_list))
        elif cls_id == "1001":
            # PrefabInstance m_Modification.m_Modifications entries
            mod_blocks = re.split(r"^\s+- target:\s*", body, flags=re.M)
            for mb in mod_blocks[1:]:
                first_line = mb.splitlines()[0]
                t_fid_int, _tguid, _ = _parse_file_ref(first_line)
                tfid = str(t_fid_int)
                m_pp = re.search(r"^\s+propertyPath:\s*(.+?)\s*$", mb, re.M)
                if not m_pp:
                    continue
                pp = _strip_yaml_quotes(m_pp.group(1))
                m_slot = re.match(r"m_Materials\.Array\.data\[(\d+)\]$", pp)
                if m_slot:
                    slot_idx = int(m_slot.group(1))
                    m_obj = re.search(r"^\s+objectReference:\s*(\{[^}]*\})", mb, re.M)
                    if m_obj:
                        _, mguid, _ = _parse_file_ref(m_obj.group(1))
                        resolved = _resolve_mat_ref(mguid)
                        _push_mat(resolved)
                        inst_overrides.setdefault(tfid, {})[slot_idx] = resolved or mguid
                elif pp == "m_Name":
                    m_val = re.search(r"^\s+value:\s*(.*?)\s*$", mb, re.M)
                    if m_val:
                        inst_names[tfid] = _strip_yaml_quotes(m_val.group(1))

    by_renderer: dict[str, list[str]] = {}
    for go_fid, mats_list in renderers:
        gname = go_names.get(go_fid, "")
        if gname:
            by_renderer[gname] = mats_list
    for tfid, slot_map in inst_overrides.items():
        go_fid = renderer_go_fid.get(tfid, "")
        gname = (
            inst_names.get(tfid)
            or inst_names.get(go_fid)
            or go_names.get(go_fid)
            or go_names.get(tfid, "")
        )
        if gname and slot_map:
            max_idx = max(slot_map)
            arr = list(by_renderer.get(gname, []))
            if len(arr) <= max_idx:
                arr.extend([""] * (max_idx + 1 - len(arr)))
            for idx_s, val_s in slot_map.items():
                arr[idx_s] = val_s
            by_renderer[gname] = arr

    return {
        "by_renderer": by_renderer,
        "instance_slot_overrides": inst_overrides,
        "all_materials": all_mats,
    }


def _layer_spec(mat: ParsedUnityMaterial, prefix: str) -> dict[str, Any]:
    enabled = mat.get_float(f"_Use{prefix}Tex", 0.0) >= 0.5
    tex_key = f"_{prefix}Tex"
    mask_key = f"_{prefix}BlendMask"
    col_key = "_Color2nd" if prefix == "Main2nd" else "_Color3rd"
    scale, offset = mat.get_tex_transform(tex_key)
    m_scale, m_offset = mat.get_tex_transform(mask_key)
    decal_key = f"_{prefix}TexDecalAnimation"
    return {
        "enabled": enabled,
        "tex_guid": mat.get_tex_guid(tex_key),
        "mask_guid": mat.get_tex_guid(mask_key),
        "scale": scale,
        "offset": offset,
        "mask_scale": m_scale,
        "mask_offset": m_offset,
        "color": mat.get_color(col_key, (1.0, 1.0, 1.0, 1.0)),
        "blend_mode": mat.get_int(f"_{prefix}TexBlendMode", 0),
        "alpha_mode": mat.get_int(f"_{prefix}TexAlphaMode", 0),
        "uv_mode": mat.get_int(f"_{prefix}Tex_UVMode", 0),
        "angle": mat.get_float(f"_{prefix}Tex_Angle", 0.0),
        "is_decal": mat.get_float(f"_{prefix}TexIsDecal", 0.0) >= 0.5,
        "decal_copy": mat.get_float(f"_{prefix}TexShouldCopy", 0.0) >= 0.5,
        "decal_flip_copy": mat.get_float(f"_{prefix}TexShouldFlipCopy", 0.0) >= 0.5,
        "decal_flip_mirror": mat.get_float(f"_{prefix}TexShouldFlipMirror", 0.0) >= 0.5,
        "decal_left_only": mat.get_float(f"_{prefix}TexIsLeftOnly", 0.0) >= 0.5,
        "decal_right_only": mat.get_float(f"_{prefix}TexIsRightOnly", 0.0) >= 0.5,
        "enable_lighting": max(0.0, min(1.0, mat.get_float(f"_{prefix}EnableLighting", 1.0))),
        "decal_anim": mat.get_float(decal_key, 0.0),
    }


def extract_liltoon_shader_profile(
    mat: ParsedUnityMaterial,
    guid_abs: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Extract normalized lilToon material/shader properties for baking and HD2 shading."""
    surf = classify_surface_mode(mat, guid_abs)
    color = mat.get_color("_BaseColor") or mat.get_color("_Color") or (1.0, 1.0, 1.0, 1.0)
    hsvg = mat.get_color("_MainTexHSVG", (0.0, 1.0, 1.0, 1.0)) or (0.0, 1.0, 1.0, 1.0)
    main_uv = mat.get_tex_transform("_MainTex") if "_MainTex" in mat.tex_envs else mat.get_tex_transform("_BaseMap")

    use_shadow = mat.get_float("_UseShadow", 0.0) >= 0.5
    shadow_strength = max(0.0, min(1.0, mat.get_float("_ShadowStrength", 0.5 if use_shadow else 0.0)))
    shadow_col = mat.get_color("_ShadowColor", (0.82, 0.76, 0.85, 1.0)) or (0.82, 0.76, 0.85, 1.0)
    shadow2_col = mat.get_color("_Shadow2ndColor", (0.68, 0.62, 0.74, 0.0)) or (0.68, 0.62, 0.74, 0.0)

    use_rim_shade = mat.get_float("_UseRimShade", 0.0) >= 0.5
    rim_shade_col = mat.get_color("_RimShadeColor", (0.5, 0.5, 0.5, 1.0)) or (0.5, 0.5, 0.5, 1.0)

    use_backlight = mat.get_float("_UseBacklight", 0.0) >= 0.5
    backlight_col = mat.get_color("_BacklightColor", (0.85, 0.80, 0.80, 1.0)) or (0.85, 0.80, 0.80, 1.0)

    use_rim = mat.get_float("_UseRim", 0.0) >= 0.5
    rim_col = mat.get_color("_RimColor", (1.0, 1.0, 1.0, 1.0)) or (1.0, 1.0, 1.0, 1.0)

    use_matcap = mat.get_float("_UseMatCap", 0.0) >= 0.5
    matcap_col = mat.get_color("_MatCapColor", (1.0, 1.0, 1.0, 1.0)) or (1.0, 1.0, 1.0, 1.0)

    use_refl = mat.get_float("_UseReflection", 0.0) >= 0.5
    smoothness = max(0.0, min(1.0, mat.get_float("_Smoothness", 0.0)))
    metallic = max(0.0, min(1.0, mat.get_float("_Metallic", 0.0)))

    use_em = mat.get_float("_UseEmission", 0.0) >= 0.5
    em_col = mat.get_color("_EmissionColor", (1.0, 1.0, 1.0, 1.0)) or (1.0, 1.0, 1.0, 1.0)
    use_em2 = mat.get_float("_UseEmission2nd", 0.0) >= 0.5
    em2_col = mat.get_color("_Emission2ndColor", (1.0, 1.0, 1.0, 1.0)) or (1.0, 1.0, 1.0, 1.0)
    has_bump_toggle = ("_UseBumpMap" in mat.floats) or ("_UseBumpMap" in mat.ints)

    return {
        "name": mat.name,
        **surf,
        "color": tuple(float(c) for c in color),
        "main_guid": mat.get_tex_guid("_MainTex", "_BaseMap", "_BaseColorMap", "_BaseColorTex"),
        "main_uv": main_uv,
        "hsvg": tuple(float(c) for c in hsvg),
        "color_adjust_mask_guid": mat.get_tex_guid("_MainColorAdjustMask"),
        "main2nd": _layer_spec(mat, "Main2nd"),
        "main3rd": _layer_spec(mat, "Main3rd"),
        "alpha_mask_guid": mat.get_tex_guid("_AlphaMask"),
        "alpha_mask_mode": mat.get_int("_AlphaMaskMode", 0),
        "alpha_mask_scale": mat.get_float("_AlphaMaskScale", 1.0),
        "alpha_mask_value": mat.get_float("_AlphaMaskValue", 0.0),
        "use_bump": (
            mat.get_float("_UseBumpMap", 0.0) >= 0.5
            if has_bump_toggle
            else bool(mat.get_tex_guid("_BumpMap"))
        ),
        "bump_guid": mat.get_tex_guid("_BumpMap"),
        "bump_scale": mat.get_float("_BumpScale", 1.0),
        "use_bump2nd": mat.get_float("_UseBump2ndMap", 0.0) >= 0.5,
        "bump2nd_guid": mat.get_tex_guid("_Bump2ndMap"),
        "bump2nd_scale": mat.get_float("_Bump2ndScale", 1.0),
        "bump2nd_mask_guid": mat.get_tex_guid("_Bump2ndScaleMask"),
        "use_reflection": use_refl,
        "smoothness": smoothness,
        "metallic": metallic,
        "smoothness_tex_guid": mat.get_tex_guid("_SmoothnessTex"),
        "metallic_gloss_guid": mat.get_tex_guid("_MetallicGlossMap"),
        "use_emission": use_em,
        "emission_guid": mat.get_tex_guid("_EmissionMap"),
        "emission_mask_guid": mat.get_tex_guid("_EmissionBlendMask"),
        "emission_color": tuple(float(c) for c in em_col),
        "emission_blend": max(0.0, min(1.0, mat.get_float("_EmissionBlend", 1.0))),
        "emission_main_strength": max(0.0, min(1.0, mat.get_float("_EmissionMainStrength", 0.0))),
        "use_emission2nd": use_em2,
        "emission2nd_guid": mat.get_tex_guid("_Emission2ndMap"),
        "emission2nd_mask_guid": mat.get_tex_guid("_Emission2ndBlendMask"),
        "emission2nd_color": tuple(float(c) for c in em2_col),
        "emission2nd_blend": max(0.0, min(1.0, mat.get_float("_Emission2ndBlend", 1.0))),
        "emission2nd_main_strength": max(0.0, min(1.0, mat.get_float("_Emission2ndMainStrength", 0.0))),
        "as_unlit": max(0.0, min(1.0, mat.get_float("_AsUnlit", 0.0))),
        "use_shadow": use_shadow,
        "shadow_strength": shadow_strength if use_shadow else 0.0,
        "shadow_border": max(0.0, min(1.0, mat.get_float("_ShadowBorder", 0.5))),
        "shadow_blur": max(0.01, min(1.0, mat.get_float("_ShadowBlur", 0.1))),
        "shadow_color": tuple(float(c) for c in shadow_col[:3]),
        "shadow_mask_guid": mat.get_tex_guid("_ShadowStrengthMask"),
        "shadow2_strength": max(0.0, min(1.0, float(shadow2_col[3]))) if use_shadow else 0.0,
        "shadow2_border": max(0.0, min(1.0, mat.get_float("_Shadow2ndBorder", 0.35))),
        "shadow2_blur": max(0.01, min(1.0, mat.get_float("_Shadow2ndBlur", 0.15))),
        "shadow2_color": tuple(float(c) for c in shadow2_col[:3]),
        "use_rim_shade": use_rim_shade,
        "rim_shade_color": tuple(float(c) for c in rim_shade_col[:3]),
        "rim_shade_strength": max(0.0, min(1.0, float(rim_shade_col[3]))) if use_rim_shade else 0.0,
        "rim_shade_border": max(0.0, min(1.0, mat.get_float("_RimShadeBorder", 0.5))),
        "rim_shade_blur": max(0.01, min(1.0, mat.get_float("_RimShadeBlur", 0.3))),
        "use_backlight": use_backlight,
        "backlight_color": tuple(float(c) for c in backlight_col[:3]),
        "backlight_strength": max(0.0, min(1.0, float(backlight_col[3]))) if use_backlight else 0.0,
        "backlight_border": max(0.0, min(1.0, mat.get_float("_BacklightBorder", 0.35))),
        "backlight_view_strength": max(0.0, min(1.0, mat.get_float("_BacklightViewStrength", 1.0))),
        "use_rim": use_rim,
        "rim_color": tuple(float(c) for c in rim_col[:3]),
        "rim_strength": max(0.0, min(1.0, float(rim_col[3]))) if use_rim else 0.0,
        "rim_border": max(0.0, min(1.0, mat.get_float("_RimBorder", 0.85))),
        "rim_blur": max(0.01, min(1.0, mat.get_float("_RimBlur", 0.25))),
        "rim_fresnel_power": max(0.25, float(mat.get_float("_RimFresnelPower", 3.0))),
        "rim_dir_strength": max(0.0, min(1.0, mat.get_float("_RimDirStrength", 0.5))),
        "use_matcap": use_matcap,
        "matcap_color": tuple(float(c) for c in matcap_col[:3]),
        "matcap_strength": max(0.0, min(1.0, float(matcap_col[3]))) if use_matcap else 0.0,
        "matcap_blend": max(0.0, min(1.0, mat.get_float("_MatCapBlend", 1.0))),
        "matcap_blend_mode": mat.get_int("_MatCapBlendMode", 1),
        "matcap_guid": mat.get_tex_guid("_MatCapTex"),
        "matcap_mask_guid": mat.get_tex_guid("_MatCapBlendMask"),
        "matcap_main_strength": max(0.0, min(1.0, mat.get_float("_MatCapMainStrength", 0.0))),
    }
