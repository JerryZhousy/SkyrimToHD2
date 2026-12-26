"""Read-only-by-default material advisor for inspecting local Skyrim outfit configs and recommending HD2 upgrades."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import ProjectConfig
from .material_presets import (
    evaluate_shape_material_recommendations,
    get_outfit_material_profile,
    resolve_profile_name,
    suggest_outfit_material_profile,
)


def _shape_matches_exclude(shape_name: str, exclude_shapes: list[str]) -> bool:
    low = (shape_name or "").strip().lower()
    if not low or not exclude_shapes:
        return False
    return any(pat.strip().lower() in low for pat in exclude_shapes if pat and pat.strip())


class _DiffuseAlphaProbe:
    """Texture-driven alpha probe so the advisor predicts the pipeline's alphaclip gating.

    The pipeline decides "this shape needs alphaclip" from the *diffuse pixels* (`wants_alpha`),
    not from the raw `SLSF1_Alpha_Test` flag — SSE outfits routinely leave that flag set on fully
    opaque cloth. Mirroring it here keeps `recommend-materials` from reporting a curated profile as
    a no-op when the build would actually apply it (and vice versa).
    """

    def __init__(self, cfg: ProjectConfig, vfs: Any) -> None:
        self._vfs = vfs
        self._texconv = getattr(cfg.paths, "texconv", "") or ""
        self._decoder: Any = None
        self._decoder_failed = False
        self._cache: dict[str, Any] = {}

    def _alpha_u8(self, diffuse_rel: str) -> Any:
        rel = (diffuse_rel or "").strip()
        if not rel:
            return None
        if rel in self._cache:
            return self._cache[rel]
        alpha = None
        if not self._decoder_failed:
            try:
                if self._decoder is None:
                    from .materials import TextureDecoder

                    self._decoder = TextureDecoder(self._texconv, Path("_work") / "_tex_cache")
                resolved = self._vfs.resolve(rel)
                if resolved is not None:
                    import numpy as np

                    img = self._decoder.decode(resolved, linear=True)
                    if img.ndim >= 3 and img.shape[2] >= 4:
                        # `TextureDecoder` returns float32 in [0,1] for imagecodecs/texconv paths but
                        # uint8 for the uncompressed fast path — mixing them up turns every alpha into
                        # 255 (0..255 * 255 then clipped), which silently disables cutout detection.
                        alpha_ch = img[:, :, 3]
                        if alpha_ch.dtype == np.uint8:
                            alpha = alpha_ch
                        else:
                            alpha = np.clip(np.round(alpha_ch * 255.0), 0, 255).astype(np.uint8)
            except Exception:
                self._decoder_failed = True
                alpha = None
        self._cache[rel] = alpha
        return alpha

    def wants_alpha(self, shape: Any, shader: Any) -> bool:
        """Return True when the shape really renders transparent pixels (pipeline `wants_alpha`)."""
        has_at = bool(getattr(shader, "has_alpha_test", False))
        has_ab = bool(getattr(shader, "has_alpha_blend", False))
        if not (has_at or has_ab):
            return False
        alpha = self._alpha_u8(getattr(shader, "diffuse_path", "") or "")
        if alpha is None:
            # No texture available: fall back to the conservative flag-only reading.
            return bool(has_at and not has_ab)
        import numpy as np

        min_a = int(alpha.min())
        low_frac = float((alpha < 128).mean())
        mid_frac = float(((alpha >= 13) & (alpha <= 242)).mean())
        if has_at:
            return bool(min_a < 245 and (low_frac > 0.002 or mid_frac > 0.01))
        # alpha_blend without alpha_test: sample alpha only on the shape's own UV triangles so empty
        # atlas gutters do not masquerade as garment holes (same rule as `materials.py`).
        uvs = getattr(shape, "uvs", None)
        if uvs is None or len(uvs) == 0:
            return bool((min_a < 64) and (float((alpha < 64).mean()) > 0.02))
        uv_pts = uvs
        tris = getattr(shape, "triangles", None)
        if tris is not None and len(tris) > 0:
            uv_pts = np.vstack([uv_pts, uvs[tris].mean(axis=1)])
        ah, aw = alpha.shape[:2]
        px = np.clip((np.mod(uv_pts[:, 0], 1.0) * (aw - 1)).astype(np.int32), 0, aw - 1)
        py = np.clip((np.mod(uv_pts[:, 1], 1.0) * (ah - 1)).astype(np.int32), 0, ah - 1)
        samp = alpha[py, px]
        return bool((int(samp.min()) < 64) and (float((samp < 64).mean()) > 0.02))


def inspect_config_materials(
    cfg: ProjectConfig,
    *,
    profile_override: str = "",
    zero_prereq_override: bool | None = None,
    auto_presets: bool = True,
) -> dict[str, Any]:
    """Scan a project's real MO2 outfit NIFs and evaluate per-shape HD2 material upgrade recommendations."""
    from .body_cull import is_body_skin_shape
    from .mo2 import Mo2Vfs
    from .nif_reader import read_nif

    vfs = Mo2Vfs(cfg)
    outfit_parts = vfs.discover_outfit_nifs()
    alpha_probe = _DiffuseAlphaProbe(cfg, vfs)

    chosen_profile_name = ""
    profile_source = "none"
    if profile_override:
        canon = resolve_profile_name(profile_override)
        if canon is None:
            raise ValueError(f"Unknown material profile '{profile_override}'. Run `list-material-profiles` to see valid names.")
        chosen_profile_name = canon
        profile_source = "cli"
    elif cfg.materials.material_profile:
        canon = resolve_profile_name(cfg.materials.material_profile)
        if canon is None:
            raise ValueError(
                f"Unknown material_profile '{cfg.materials.material_profile}' in config. "
                "Run `list-material-profiles` to see valid names."
            )
        chosen_profile_name = canon
        profile_source = "config"
    else:
        suggested = suggest_outfit_material_profile(
            config_name=cfg.name,
            outfit_mod_dir=cfg.outfit.mod_dir,
        )
        if suggested is not None:
            chosen_profile_name = suggested.name
            profile_source = "auto_suggested"

    active_profile = get_outfit_material_profile(chosen_profile_name) if chosen_profile_name else None
    if zero_prereq_override is not None:
        eff_zero_prereq = bool(zero_prereq_override)
    else:
        eff_zero_prereq = bool(
            cfg.materials.zero_prereq_presets
            or (active_profile is not None and active_profile.zero_prereq)
        )

    shape_records: list[dict[str, Any]] = []
    nif_errors: list[str] = []
    for part in outfit_parts:
        try:
            nf = read_nif(part.path)
        except Exception as exc:
            nif_errors.append(f"{part.path.name}: {exc}")
            continue

        for sh_obj in nf.shapes:
            if _shape_matches_exclude(sh_obj.name, cfg.outfit.exclude_shapes):
                continue
            shader = sh_obj.shader
            env_rel = (shader.env_mask_or_specular_path or "").strip()
            env_low = env_rel.lower()
            has_env_mask = bool(
                env_rel
                and not any(k in env_low for k in ("cubemap", "_e.dds", "cube_"))
            )
            glow_rel = (shader.glow_or_sk_path or "").strip()
            glow_low = glow_rel.lower()
            has_glow_tex = bool(
                glow_rel
                and not any(k in glow_low for k in ("_sk.", "envmask", "environmentmask", "cubemap"))
            )
            has_emissive = bool(
                shader.emissive_mult > 0.25
                and (has_glow_tex or max(shader.emissive_color) > 0.15)
            )
            is_embedded_body = bool(is_body_skin_shape(sh_obj))
            wants_alpha = alpha_probe.wants_alpha(sh_obj, shader)
            shape_records.append(
                {
                    "shape_name": sh_obj.name,
                    "source_nif": part.path.name,
                    "diffuse_path": shader.diffuse_path,
                    "normal_path": shader.normal_path,
                    "shader_type": int(shader.shader_type),
                    "flags1": int(shader.flags1),
                    "flags2": int(shader.flags2),
                    "glossiness": float(shader.glossiness),
                    "specular_strength": float(shader.specular_strength),
                    "has_alpha_blend": bool(shader.has_alpha_blend),
                    "has_alpha_test": bool(shader.has_alpha_test),
                    "has_env_mask": has_env_mask,
                    "has_emissive": has_emissive,
                    "is_translucent": bool(
                        shader.has_alpha_blend and not shader.has_alpha_test and not wants_alpha
                    ),
                    "is_translucent_net": sh_obj.name.lower().endswith("__net"),
                    "is_cutout_decal": bool(wants_alpha),
                    "is_sheer_cup": sh_obj.name.lower().endswith("__sheer"),
                    "is_face": is_embedded_body,
                }
            )

    report = evaluate_shape_material_recommendations(
        shape_records,
        profile_name=chosen_profile_name,
        explicit_presets=cfg.materials.material_presets,
        auto_presets=auto_presets,
        zero_prereq=eff_zero_prereq,
    )
    report["config_name"] = cfg.name
    report["outfit_mod_dir"] = cfg.outfit.mod_dir
    report["nifs_scanned"] = len(outfit_parts)
    report["profile_source"] = profile_source
    report["nif_errors"] = nif_errors
    return report


def format_material_recommendations(report: dict[str, Any]) -> str:
    """Format a recommendation report into a clean human-readable CLI table."""
    lines: list[str] = []
    cfg_name = report.get("config_name") or "(unnamed)"
    prof = report.get("profile") or "(none)"
    prof_label = report.get("profile_label") or ""
    prof_src = report.get("profile_source") or "none"
    prereq_badge = "REQUIRES prereq_ee6b1ba7e22d71ed.zip" if report.get("requires_prereq") else "ZERO-PREREQ (single ZIP)"

    lines.append(f"=== Material Upgrade Advisor: {cfg_name} ===")
    if report.get("outfit_mod_dir"):
        lines.append(f"  Outfit mod : {report['outfit_mod_dir']}")
    lines.append(
        f"  Profile    : {prof}"
        + (f" — {prof_label}" if prof_label else "")
        + f" [{prof_src}]"
    )
    if report.get("emissive_anim_mode"):
        lines.append(f"  Emissive   : {report['emissive_anim_mode']}")
    lines.append(
        f"  Guardrail  : zero_prereq={bool(report.get('zero_prereq'))} | Output impact: {prereq_badge}"
    )
    lines.append(
        f"  Scanned    : {report.get('nifs_scanned', 0)} NIF(s), "
        f"{report.get('total_shapes', 0)} shape(s) "
        f"({report.get('upgraded_count', 0)} upgraded, "
        f"{report.get('skipped_organic_count', 0)} skin/body skipped)"
    )
    lines.append("")

    shapes = report.get("shapes") or []
    if not shapes:
        lines.append("  (No outfit shapes found. Verify outfit.mod_dir and MO2 paths.)")
    else:
        header = f"  {'Shape':28s} {'NIF':22s} {'Signals':22s} {'Current':20s} -> {'Recommended':16s} {'Src':8s}"
        lines.append(header)
        lines.append("  " + "-" * (len(header) - 2))
        for row in shapes:
            sn = str(row.get("shape_name") or "")[:28]
            nf = str(row.get("source_nif") or "")[:22]
            sigs = ",".join(row.get("signals") or [])[:22] or "-"
            cur = str(row.get("current_path") or "")[:20]
            rec = str(row.get("recommended_preset") or "(unchanged)")[:16]
            src = str(row.get("source") or "none")[:8]
            tag = " [prereq]" if row.get("requires_prereq") else ""
            lines.append(f"  {sn:28s} {nf:22s} {sigs:22s} {cur:20s} -> {rec:16s} {src:8s}{tag}")

    errs = report.get("nif_errors") or []
    if errs:
        lines.append("")
        for e in errs:
            lines.append(f"  [WARN] Failed to parse NIF: {e}")
    return "\n".join(lines)


def apply_material_recommendations_to_config(
    config_path: str | Path,
    report: dict[str, Any],
    *,
    write_mode: str = "profile",
) -> Path:
    """Safely patch a local JSON config file with the advised material profile or per-shape presets."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config JSON root must be an object: {path}")

    mats = raw.get("materials")
    if not isinstance(mats, dict):
        mats = {}
        raw["materials"] = mats

    mode = (write_mode or "profile").strip().lower()
    if mode not in ("profile", "presets"):
        raise ValueError(f"Invalid write_mode '{write_mode}' (expected 'profile' or 'presets').")

    prof_name = str(report.get("profile") or "").strip()
    if mode == "profile" and prof_name:
        mats["material_profile"] = prof_name
    else:
        existing_mp = mats.get("material_presets")
        merged_mp = dict(existing_mp) if isinstance(existing_mp, dict) else {}
        for k, v in (report.get("recommended_presets") or {}).items():
            merged_mp[str(k)] = str(v)
        mats["material_presets"] = merged_mp
        em_mode = str(report.get("emissive_anim_mode") or "").strip()
        if em_mode and mats.get("emissive_anim_mode", "pulse_wave") == "pulse_wave":
            mats["emissive_anim_mode"] = em_mode
    if "zero_prereq" in report:
        mats["zero_prereq_presets"] = bool(report.get("zero_prereq"))

    path.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
