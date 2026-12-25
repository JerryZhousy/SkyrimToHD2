"""Outfit part conflict detector, color/texture variant resolver, and interactive CLI selector."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

from .body_cull import is_body_skin_shape
from .config import ProjectConfig
from .mo2 import EspOutfitVariant, Mo2Vfs, _strip_nif_weight
from .nif_reader import NifShape, read_nif


_DIFFUSE_SUFFIX_RE = re.compile(r"(?:_d|_col|_color|_diff|_diffuse|_albedo|_basecolor)$", re.IGNORECASE)
_NON_DIFFUSE_RE = re.compile(r"(?:_n|_nrm|_nrml|_msn|_s|_spec|_m|_em|_g|_glow|_sk|_rough|_metal|_ao|_env|_mask)$", re.IGNORECASE)
_SKIN_TEX_HINTS = ("femalebody", "femalehands", "femalefeet")


def _is_skin_diffuse(path_str: str) -> bool:
    low = (path_str or "").lower()
    return any(h in low for h in _SKIN_TEX_HINTS)


def _extract_variant_token(stem: str, prefix: str) -> str:
    """Extract clean color variant token from a texture filename given its common folder prefix."""
    clean = _DIFFUSE_SUFFIX_RE.sub("", stem)
    if prefix and clean.lower().startswith(prefix.lower()):
        tok = clean[len(prefix) :].lstrip(" _-.")
        if tok:
            return tok
    if "_" in clean:
        return clean.rsplit("_", 1)[-1]
    return clean


def _common_prefix_before_variant(stems: list[str]) -> str:
    cleaned = [_DIFFUSE_SUFFIX_RE.sub("", s) for s in stems]
    if len(cleaned) < 2:
        return ""
    # Find longest prefix ending at an underscore or space
    pref = cleaned[0]
    for s in cleaned[1:]:
        i = 0
        lim = min(len(pref), len(s))
        while i < lim and pref[i].lower() == s[i].lower():
            i += 1
        pref = pref[:i]
    # Trim back to last separator so we don't split a variant word like "Black..."
    m = re.match(r"^(.*[_ \-])", pref)
    return m.group(1) if m else ""


def find_sibling_texture_variants(diffuse_path: Path) -> dict[str, Path]:
    """Scan the folder (and numbered/named variant subfolders) of `diffuse_path` for diffuse color variants."""
    if not diffuse_path or not diffuse_path.is_file():
        return {}
    parent = diffuse_path.parent
    cands = [
        f for f in sorted(parent.glob("*.dds"))
        if f.is_file() and not _NON_DIFFUSE_RE.search(f.stem)
    ]
    # Prefer files sharing explicit diffuse suffix if the reference file has one
    if _DIFFUSE_SUFFIX_RE.search(diffuse_path.stem):
        diff_only = [f for f in cands if _DIFFUSE_SUFFIX_RE.search(f.stem)]
        if diff_only:
            cands = diff_only

    variants: dict[str, Path] = {}
    prefix = _common_prefix_before_variant([f.stem for f in cands]) if len(cands) >= 2 else ""
    ref_clean = _DIFFUSE_SUFFIX_RE.sub("", diffuse_path.stem)
    ref_alpha = re.sub(r"\d+$", "", ref_clean).rstrip(" _-.")

    if len(prefix) >= 3 and ref_clean.lower().startswith(prefix.lower()):
        for f in cands:
            tok = _extract_variant_token(f.stem, prefix)
            if tok:
                variants[tok] = f
    elif len(ref_alpha) >= 3:
        # Mixed folder (e.g. skirt.dds, skirt1.dds, top.dds, shoes01.dds): only match siblings sharing stem
        pat = re.compile(rf"^{re.escape(ref_alpha)}(?:[_\-\s]?\d+|[_ \-].+)$", re.IGNORECASE)
        same_family = [
            f for f in cands
            if _DIFFUSE_SUFFIX_RE.sub("", f.stem).lower() == ref_clean.lower()
            or pat.match(_DIFFUSE_SUFFIX_RE.sub("", f.stem))
        ]
        if len(same_family) >= 2:
            fam_pref = _common_prefix_before_variant([f.stem for f in same_family])
            for f in same_family:
                tok = _extract_variant_token(f.stem, fam_pref) if fam_pref else _DIFFUSE_SUFFIX_RE.sub("", f.stem)
                if tok:
                    variants[tok] = f

    # Subfolder color variants sharing the exact same texture filename (e.g. Lolita01/2/top.dds)
    ref_name_low = diffuse_path.name.lower()
    for sub in sorted(parent.iterdir(), key=lambda x: x.name.lower()):
        if not sub.is_dir():
            continue
        cand = next((f for f in sub.glob("*.dds") if f.name.lower() == ref_name_low), None)
        if cand is not None:
            variants.setdefault(f"{sub.name}/{diffuse_path.stem}", cand)
    if parent.parent.is_dir() and parent != parent.parent:
        for sib in sorted(parent.parent.iterdir(), key=lambda x: x.name.lower()):
            if not sib.is_dir() or sib == parent:
                continue
            cand = next((f for f in sib.glob("*.dds") if f.name.lower() == ref_name_low), None)
            if cand is not None and len(variants) > 0:
                variants.setdefault(f"{sib.name}/{diffuse_path.stem}", cand)

    return variants


def find_matching_normal_for_diffuse(diffuse_path: Path) -> Path | None:
    """Find a sibling normal map matching a swapped diffuse texture (e.g. *_D.dds -> *_Nrm.dds / *_N.dds)."""
    base = _DIFFUSE_SUFFIX_RE.sub("", diffuse_path.stem)
    parent = diffuse_path.parent
    for suf in ("_nrm", "_n", "_nrml", "_normal"):
        for cand in parent.glob("*.dds"):
            if cand.stem.lower() == (base + suf).lower():
                return cand
    return None


def _esp_variants_for_part(part_label: str, part_path_or_rel: str, all_esp: list[EspOutfitVariant]) -> list[EspOutfitVariant]:
    """Match ESP ARMA/TXST variants targeting the same NIF (ignoring _0/_1 weight suffix)."""
    if not all_esp:
        return []
    part_key = _strip_nif_weight(part_path_or_rel)
    part_stem = _strip_nif_weight(part_label)
    matched: list[EspOutfitVariant] = []
    for ev in all_esp:
        ev_key = ev.model_stem_key
        ev_stem = _strip_nif_weight(Path(ev.model_rel.replace("\\", "/")).name)
        if part_key and ev_key and (part_key.endswith(ev_key) or ev_key.endswith(part_key)):
            matched.append(ev)
        elif part_stem and ev_stem and part_stem == ev_stem:
            matched.append(ev)
    return matched


def _esp_variant_token(ev: EspOutfitVariant, all_for_part: list[EspOutfitVariant]) -> str:
    """Extract a readable short variant label from an ESP ARMA/TXST record."""
    if len(all_for_part) >= 2:
        pref = _common_prefix_before_variant([x.arma_edid for x in all_for_part])
        if pref and ev.arma_edid.lower().startswith(pref.lower()):
            tok = ev.arma_edid[len(pref) :].lstrip(" _-.")
            if tok:
                return tok
    if ev.preview_diffuse:
        p = Path(ev.preview_diffuse.replace("\\", "/"))
        stem = _DIFFUSE_SUFFIX_RE.sub("", p.stem)
        parent_name = p.parent.name
        if parent_name and parent_name.isdigit():
            return f"{parent_name}/{stem}"
    return ev.arma_edid


def _apply_txst_slots_to_shape(shape: NifShape, slots: dict[int, str], vfs: Mo2Vfs) -> Path | None:
    """Apply TXST texture slot map {0: diff, 1: nrm, ...} to `shape.shader.textures`. Returns resolved diffuse."""
    resolved_diff: Path | None = None
    needed_len = max([len(shape.shader.textures), max(slots.keys(), default=0) + 1])
    while len(shape.shader.textures) < needed_len:
        shape.shader.textures.append("")
    for idx, rel in slots.items():
        res = vfs.resolve(rel)
        if res is not None:
            shape.shader.textures[idx] = str(res)
            if idx == 0:
                resolved_diff = res
    if resolved_diff is not None and 1 not in slots and len(shape.shader.textures) > 1:
        nrm = find_matching_normal_for_diffuse(resolved_diff)
        if nrm is not None:
            shape.shader.textures[1] = str(nrm)
    return resolved_diff


def _pick_slots_for_shape(ev: EspOutfitVariant, shape_name: str) -> dict[int, str] | None:
    sn_low = shape_name.lower()
    for k, slots in ev.shape_textures.items():
        if k.lower() == sn_low:
            return slots
    for k, slots in ev.shape_textures.items():
        if k.lower() in sn_low or sn_low in k.lower():
            return slots
    if len(ev.shape_textures) == 1:
        return next(iter(ev.shape_textures.values()))
    return None


def apply_outfit_texture_selection(
    shape: NifShape,
    part_label: str,
    cfg: ProjectConfig,
    vfs: Mo2Vfs,
) -> str | None:
    """Apply `outfit.texture_overrides` or `outfit.color_variant` to an outfit shape.
    Supports direct DDS paths, subfolder variants, and Skyrim ESP ARMA/TXST alternate textures.
    Returns a short log note if a texture swap occurred.
    """
    if is_body_skin_shape(shape) or _is_skin_diffuse(shape.shader.diffuse_path):
        return None
    if not shape.shader.textures:
        return None

    esp_vars = _esp_variants_for_part(part_label, shape.source_nif or part_label, vfs.discover_esp_variants())

    # 1. Explicit per-part / per-shape override takes highest priority
    if cfg.outfit.texture_overrides:
        part_shape_key = f"{part_label}:{shape.name}".lower()
        chosen_override: str | None = None
        for k, val in cfg.outfit.texture_overrides.items():
            kl = k.lower()
            if kl == part_shape_key or kl == part_label.lower() or kl == shape.name.lower():
                chosen_override = val
                break
        if chosen_override is None:
            for k, val in cfg.outfit.texture_overrides.items():
                kl = k.lower()
                if kl in shape.name.lower() or kl in part_label.lower():
                    chosen_override = val
                    break

        if chosen_override:
            ov_low = chosen_override.strip().lower()
            if ov_low.startswith("esp:") or ov_low.startswith("txst:"):
                tok = chosen_override.split(":", 1)[1].strip().lower()
                for ev in esp_vars:
                    if ev.arma_edid.lower() == tok or any(t.lower() == tok for t in ev.txst_edids):
                        slots = _pick_slots_for_shape(ev, shape.name)
                        if slots:
                            rd = _apply_txst_slots_to_shape(shape, slots, vfs)
                            if rd is not None:
                                return f"esp-override '{ev.arma_edid}': {shape.name} -> {rd.name}"
            resolved = vfs.resolve(chosen_override)
            if resolved is not None:
                shape.shader.textures[0] = str(resolved)
                nrm = find_matching_normal_for_diffuse(resolved)
                if nrm is not None and len(shape.shader.textures) > 1:
                    shape.shader.textures[1] = str(nrm)
                return f"override {shape.name} -> {resolved.name}"

    # 2. Global color variant match (e.g. "BrownBlackRed", "BlackLatex", "ScifiBlack", or ESP ARMA/TXST)
    want = (cfg.outfit.color_variant or "").strip()
    if not want:
        return None

    cur_diff = vfs.resolve(shape.shader.diffuse_path) if shape.shader.diffuse_path else None
    wl = want.lower()

    if cur_diff is not None:
        variants = find_sibling_texture_variants(cur_diff)
        chosen_name = None
        chosen_path = None
        for vname, vpath in variants.items():
            if vname.lower() == wl:
                chosen_name, chosen_path = vname, vpath
                break
        if chosen_path is None:
            cands = [(vn, vp) for vn, vp in variants.items() if wl in vn.lower()]
            if cands:
                cands.sort(key=lambda item: len(item[0]))
                chosen_name, chosen_path = cands[0]
        if chosen_path is not None and chosen_path.resolve() != cur_diff.resolve():
            shape.shader.textures[0] = str(chosen_path)
            nrm = find_matching_normal_for_diffuse(chosen_path)
            if nrm is not None and len(shape.shader.textures) > 1:
                shape.shader.textures[1] = str(nrm)
            return f"variant '{chosen_name}': {shape.name} ({cur_diff.name} -> {chosen_path.name})"

    # Fallback / ESP TXST match for same-NIF multi-texture mods (e.g. Lolita, Cat Walker, Dark Rebel ESP)
    if esp_vars:
        esp_exact: EspOutfitVariant | None = None
        esp_sub: list[tuple[int, EspOutfitVariant]] = []
        for ev in esp_vars:
            tok = _esp_variant_token(ev, esp_vars).lower()
            fields = [tok, ev.arma_edid.lower(), ev.armo_name.lower(), *(t.lower() for t in ev.txst_edids)]
            if any(f == wl for f in fields if f):
                esp_exact = ev
                break
            for f in fields:
                if f and wl in f:
                    esp_sub.append((len(f), ev))
                    break
            else:
                if ev.preview_diffuse and wl in ev.preview_diffuse.lower():
                    esp_sub.append((len(ev.preview_diffuse), ev))
        chosen_ev = esp_exact or (min(esp_sub, key=lambda x: x[0])[1] if esp_sub else None)
        if chosen_ev is not None:
            slots = _pick_slots_for_shape(chosen_ev, shape.name)
            if slots:
                rd = _apply_txst_slots_to_shape(shape, slots, vfs)
                if rd is not None:
                    return f"esp-variant '{chosen_ev.arma_edid}': {shape.name} -> {rd.name}"

    return None


@dataclass
class OutfitPartCatalogItem:
    index: int
    label: str
    path: str
    source: str
    shape_names: list[str]
    triangles: int
    slots: list[int]
    default_diffuse: str
    variants: dict[str, str] = field(default_factory=dict)  # variant_name -> path or esp:<ARMA_EDID>
    esp_variants: list[dict[str, Any]] = field(default_factory=list)
    conflicts_with: list[str] = field(default_factory=list)


def scan_outfit_catalog(cfg: ProjectConfig) -> dict[str, Any]:
    """Inspect all discovered outfit parts, detect slot/mesh conflicts, and enumerate all color/ESP variants."""
    vfs = Mo2Vfs(cfg)
    # Temporarily clear include/exclude filters to show the full catalog
    saved_inc = list(cfg.outfit.include_nifs)
    saved_exc = list(cfg.outfit.exclude_nifs)
    cfg.outfit.include_nifs = []
    cfg.outfit.exclude_nifs = []
    try:
        parts = vfs.discover_outfit_nifs()
    finally:
        cfg.outfit.include_nifs = saved_inc
        cfg.outfit.exclude_nifs = saved_exc

    all_esp = vfs.discover_esp_variants()
    items: list[OutfitPartCatalogItem] = []
    variant_coverage: dict[str, list[str]] = {}

    for idx, op in enumerate(parts):
        nf = read_nif(op.path)
        cloth_shapes = [
            s for s in nf.shapes
            if not is_body_skin_shape(s) and not _is_skin_diffuse(s.shader.diffuse_path)
        ]
        if not cloth_shapes:
            cloth_shapes = [s for s in nf.shapes if not is_body_skin_shape(s)] or nf.shapes
        snames = [s.name for s in cloth_shapes]
        tris = sum(len(s.triangles) for s in cloth_shapes)
        slots = sorted({bp for s in cloth_shapes for bp in s.body_partitions})
        def_diff = cloth_shapes[0].shader.diffuse_path if cloth_shapes else ""
        dp = vfs.resolve(def_diff) if def_diff else None
        vars_map: dict[str, str] = {k: str(v) for k, v in (find_sibling_texture_variants(dp) if dp else {}).items()}

        part_esp = _esp_variants_for_part(op.label, str(op.path), all_esp)
        esp_list: list[dict[str, Any]] = []
        for ev in part_esp:
            tok = _esp_variant_token(ev, part_esp)
            esp_key = f"esp:{ev.arma_edid}"
            preview_resolved = vfs.resolve(ev.preview_diffuse) if ev.preview_diffuse else None
            esp_list.append({
                "key": esp_key,
                "token": tok,
                "arma_edid": ev.arma_edid,
                "armo_name": ev.armo_name,
                "txst_edids": ev.txst_edids,
                "preview_diffuse": preview_resolved.name if preview_resolved else Path(ev.preview_diffuse).name,
                "shapes": sorted(ev.shape_textures.keys()),
            })
            if tok not in vars_map:
                vars_map[tok] = esp_key

        for vname in vars_map:
            variant_coverage.setdefault(vname, []).append(op.label)

        items.append(OutfitPartCatalogItem(
            index=idx + 1,
            label=op.label,
            path=str(op.path),
            source=op.source,
            shape_names=snames,
            triangles=tris,
            slots=slots,
            default_diffuse=Path(def_diff).name if def_diff else "",
            variants=vars_map,
            esp_variants=esp_list,
        ))

    # Detect conflicts: identical shape name + triangle count, OR identical non-empty Skyrim slot
    for i, a in enumerate(items):
        for j, b in enumerate(items):
            if i == j:
                continue
            same_geom = bool(set(a.shape_names) & set(b.shape_names)) and a.triangles == b.triangles and a.triangles > 0
            # Same Skyrim armor slot (excluding generic slot 32 body which coats/underwear share safely unless identical geom)
            shared_slots = (set(a.slots) & set(b.slots)) - {32}
            if same_geom or shared_slots:
                reason = "同网格重叠" if same_geom else f"同槽位{sorted(shared_slots)}"
                tag = f"{b.label}({reason})"
                if tag not in a.conflicts_with:
                    a.conflicts_with.append(tag)

    sorted_variants = sorted(
        variant_coverage.items(),
        key=lambda kv: (-len(kv[1]), kv[0].lower()),
    )
    # Keep global list focused on multi-part themes when available (single-part ESP variants stay in per-part list)
    has_multipart = any(len(pl) >= 2 for _, pl in sorted_variants)
    if len(items) >= 3 and has_multipart:
        filtered_global = [
            (vn, pl) for vn, pl in sorted_variants
            if len(pl) >= 2 or not any(
                it.variants.get(vn, "").startswith("esp:") for it in items if it.label in pl
            )
        ]
        if filtered_global:
            sorted_variants = filtered_global

    return {
        "outfit_mod": cfg.outfit.mod_dir,
        "part_count": len(items),
        "parts": [it.__dict__ for it in items],
        "color_variants": [
            {"name": vn, "covered_parts": len(pl), "parts": pl}
            for vn, pl in sorted_variants
        ],
    }


def apply_part_selection(
    cfg: ProjectConfig,
    all_parts: list[dict[str, Any]],
    excluded_indices: set[int],
) -> list[dict[str, Any]]:
    """Apply excluded part indices to `cfg.outfit`, avoiding substring collisions automatically.

    When every excluded label is collision-free against the kept parts, stores compact `exclude_nifs`
    labels; if any excluded label is a substring of a kept part's label or path (e.g. `Ear B` vs
    `Ear BH`), writes exact absolute paths into `include_nifs` instead so kept parts are never lost.
    """
    kept_parts = [p for p in all_parts if p["index"] not in excluded_indices]
    excl_parts = [p for p in all_parts if p["index"] in excluded_indices]

    has_collision = False
    for ep in excl_parts:
        tok = ep["label"].lower()
        for kp in kept_parts:
            if tok in kp["label"].lower() or tok in kp["path"].lower():
                has_collision = True
                break
        if has_collision:
            break

    if has_collision and kept_parts:
        cfg.outfit.include_nifs = [p["path"] for p in kept_parts]
        cfg.outfit.exclude_nifs = []
    else:
        cfg.outfit.exclude_nifs = [p["label"] for p in excl_parts]
        cfg.outfit.include_nifs = []
    return kept_parts


def select_outfit_parts_and_colors(cfg: ProjectConfig, ask_toggleable: bool = False) -> list[dict[str, Any]]:
    """Interactively select outfit parts, resolve conflicts, pick global/per-part color or ESP TXST variants."""
    cat = scan_outfit_catalog(cfg)
    parts = cat["parts"]
    variants = cat["color_variants"]

    print(f"\n=== 服装包部件与变种选择器: {Path(cfg.outfit.mod_dir).name} ===")
    print(f"共发现 {len(parts)} 个服装部件：\n")
    for p in parts:
        conflict_str = f"  [冲突: {', '.join(p['conflicts_with'])}]" if p["conflicts_with"] else ""
        vcount = len(p["variants"])
        esp_hint = f"(含{len(p['esp_variants'])}个ESP同NIF配色)" if p.get("esp_variants") else ""
        print(
            f"  [{p['index']:2d}] {p['label']:22s} | 面数={p['triangles']:6d} | 槽位={str(p['slots']):10s} "
            f"| 默认贴图={p['default_diffuse'] or '无':28s} | 变种={vcount}{esp_hint}{conflict_str}"
        )

    # Recommend auto-excluding duplicate-geometry overlays (or keep existing exclude_nifs / include_nifs)
    cur_exc_low = [x.lower() for x in cfg.outfit.exclude_nifs]
    cur_inc_low = [x.lower() for x in cfg.outfit.include_nifs]
    existing_excl: list[int] = []
    if cur_exc_low:
        existing_excl = [
            p["index"] for p in parts
            if any(ex in p["label"].lower() or ex in p["path"].lower() for ex in cur_exc_low)
        ]
    elif cur_inc_low:
        existing_excl = [
            p["index"] for p in parts
            if not any(inc in p["label"].lower() or inc in p["path"].lower() for inc in cur_inc_low)
        ]
    default_excl: list[int] = list(existing_excl)
    if not default_excl:
        seen_geom: set[tuple[tuple[str, ...], int]] = set()
        for p in parts:
            sig = (tuple(p["shape_names"]), p["triangles"])
            if sig in seen_geom and p["triangles"] > 0:
                default_excl.append(p["index"])
            else:
                seen_geom.add(sig)

    valid_idxs = {p["index"] for p in parts}
    hint_excl = ",".join(str(x) for x in default_excl)
    excl_mode_label = "当前/推荐排除" if existing_excl else "推荐排除"
    while True:
        raw_excl = input(
            f"\n输入要【排除】的部件编号（逗号分隔，回车使用{excl_mode_label} [{hint_excl or '无'}]；输入 none 全部保留）: "
        ).strip()
        if raw_excl.lower() == "none":
            excluded_idxs: set[int] = set()
            break
        if raw_excl == "":
            excluded_idxs = set(default_excl)
            break
        parsed_idxs: set[int] = set()
        bad_tokens: list[str] = []
        for tok in raw_excl.split(","):
            t = tok.strip()
            if not t:
                continue
            if t.isdigit() and int(t) in valid_idxs:
                parsed_idxs.add(int(t))
            else:
                bad_tokens.append(t)
        if bad_tokens:
            print(f"  [!] 无法识别或越界的编号: {', '.join(bad_tokens)}（有效范围 1..{len(parts)}），请重新输入。")
            continue
        excluded_idxs = parsed_idxs
        break

    kept_parts = apply_part_selection(cfg, parts, excluded_idxs)
    if cfg.outfit.include_nifs:
        print("  [提示] 检测到排除部件名与其他保留部件存在子串重叠，已自动切换为精确 include_nifs 路径列表。")

    if variants:
        print("\n可用颜色/材质变种：")
        print("  [ 0] 保持各部件 NIF 默认贴图")
        for idx, v in enumerate(variants, 1):
            print(f"  [{idx:2d}] {v['name']:26s} (覆盖 {v['covered_parts']}/{len(parts)} 个部件: {', '.join(v['parts'][:6])})")
        cur_v = (cfg.outfit.color_variant or "").strip()
        prompt_v = (
            f"\n选择全局颜色变种编号（回车保持当前 [{cur_v}]，或输入 0 恢复默认）: "
            if cur_v
            else "\n选择全局颜色变种编号（回车选 1，或输入 0 保持默认）: "
        )
        raw_v = input(prompt_v).strip()
        if raw_v == "":
            chosen_v = cur_v if cur_v else variants[0]["name"]
        elif raw_v == "0":
            chosen_v = ""
        elif raw_v.isdigit() and 1 <= int(raw_v) <= len(variants):
            chosen_v = variants[int(raw_v) - 1]["name"]
        else:
            chosen_v = raw_v
        cfg.outfit.color_variant = chosen_v

    # Optional per-part override check (supports both sibling textures and ESP same-NIF TXST variants)
    per_part = input("\n是否需要给单个部件单独指定颜色贴图/ESP同NIF配色？(y/N): ").strip().lower()
    if per_part == "y":
        overrides: dict[str, str] = dict(cfg.outfit.texture_overrides)
        for p in kept_parts:
            if not p["variants"]:
                continue
            esp_by_key = {ev["key"]: ev for ev in p.get("esp_variants", [])}
            vlist = sorted(p["variants"].items())
            print(f"\n  部件 [{p['label']}]（默认: {p['default_diffuse'] or '无'}）可选变种：")
            for vi, (vn, vp) in enumerate(vlist, 1):
                if vp.startswith("esp:"):
                    ev = esp_by_key.get(vp, {})
                    armo = f" [{ev['armo_name']}]" if ev.get("armo_name") else ""
                    diff = ev.get("preview_diffuse") or ""
                    print(f"    ({vi}) {vn:24s} -> [ESP] {ev.get('arma_edid', vp)}{armo} ({diff})")
                else:
                    print(f"    ({vi}) {vn:24s} -> {Path(vp).name}")
            ans = input("  输入编号（回车跳过，输入 0 清除该部件覆盖）: ").strip()
            if ans == "0":
                overrides.pop(p["label"], None)
            elif ans.isdigit() and 1 <= int(ans) <= len(vlist):
                overrides[p["label"]] = vlist[int(ans) - 1][1]
        cfg.outfit.texture_overrides = overrides

    if ask_toggleable and kept_parts:
        cur_tog = ",".join(cfg.outfit.toggleable_parts)
        raw_tog = input(
            f"\n输入要标为可切换分组的部件名子串（逗号分隔，回车保持 [{cur_tog or '无'}]，输入 none 清空）: "
        ).strip()
        if raw_tog.lower() == "none":
            cfg.outfit.toggleable_parts = []
        elif raw_tog:
            cfg.outfit.toggleable_parts = [x.strip() for x in raw_tog.split(",") if x.strip()]

    return kept_parts


def run_interactive_selector(cfg: ProjectConfig, output_config_path: str | Path) -> Path:
    """Interactive terminal selector for choosing outfit parts, resolving conflicts, and picking color variants."""
    kept_parts = select_outfit_parts_and_colors(cfg, ask_toggleable=False)
    saved = cfg.save(output_config_path)
    print(f"\n[OK] 已保存选择结果到配置: {saved}")
    print(f"     保留部件: {[p['label'] for p in kept_parts]}")
    print(f"     排除部件: {cfg.outfit.exclude_nifs}")
    print(f"     颜色变种: {cfg.outfit.color_variant or '(默认)'}")
    if cfg.outfit.texture_overrides:
        print(f"     单件覆盖: {cfg.outfit.texture_overrides}")
    return saved
