"""Fast multi-view preview renderer (Front/Back/Left/Right + Zoomed Head & Hands + Skeleton Overlay).

Works with pure numpy + Pillow (no OpenGL/Blender required) so every build produces visual
verification images of BOTH the Source T-pose model and the post-vpk2patch HD2 Unit!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from .materials import CompiledMaterial
from .skeleton import RetargetedPart, SourceBoneSpec


def _render_panel(
    verts: np.ndarray,
    tris: np.ndarray,
    tri_colors: np.ndarray,
    view: str,
    width: int,
    height: int,
    bounds: tuple[float, float, float, float] | None = None,
    bones: list[SourceBoneSpec] | None = None,
    title: str = "",
    coord_mode: str = "source",  # "source": +X left, -Y front, +Z up | "hd2": -X left, +Y front, +Z up
) -> Image.Image:
    """Render a shaded orthographic view using painter's algorithm."""
    img = Image.new("RGB", (width, height), (28, 32, 40))
    draw = ImageDraw.Draw(img)

    if len(verts) == 0 or len(tris) == 0:
        draw.text((12, 12), f"{title} (empty)", fill=(220, 220, 220))
        return img

    # Project 3D -> (u, v_up, depth) depending on view & coordinate system
    # Source: +X = char left (viewer right when facing front -Y), -Y = front, +Z = up
    # HD2:    -X = char left (viewer right when facing front +Y), +Y = front, +Z = up
    s = 1.0 if coord_mode == "source" else -1.0

    def project(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        if view == "front":
            # Looking at front of character: viewer right = char left
            return s * x, z, -s * y
        if view == "back":
            return -s * x, z, s * y
        if view == "left":
            # Looking at character's left side
            return s * y, z, s * x
        if view == "right":
            return -s * y, z, -s * x
        if view == "top":
            return s * x, -s * y, z
        return s * x, z, -s * y

    u, v_up, depth = project(verts)

    if bounds is None:
        umin, umax = float(u.min()), float(u.max())
        vmin, vmax = float(v_up.min()), float(v_up.max())
        pad_u = max(1e-3, (umax - umin) * 0.08)
        pad_v = max(1e-3, (vmax - vmin) * 0.06)
        umin -= pad_u
        umax += pad_u
        vmin -= pad_v
        vmax += pad_v
    else:
        umin, umax, vmin, vmax = bounds

    span_u = max(1e-5, umax - umin)
    span_v = max(1e-5, vmax - vmin)
    scale = min((width - 24) / span_u, (height - 40) / span_v)
    cx = 0.5 * (umin + umax)
    cy = 0.5 * (vmin + vmax)

    def to_px(uu: np.ndarray, vv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        px = (uu - cx) * scale + width * 0.5
        py = height * 0.5 + 10 - (vv - cy) * scale
        return px, py

    px, py = to_px(u, v_up)

    # Filter triangles inside viewport
    t0, t1, t2 = tris[:, 0], tris[:, 1], tris[:, 2]
    in_x = (np.maximum.reduce([px[t0], px[t1], px[t2]]) >= 0) & (np.minimum.reduce([px[t0], px[t1], px[t2]]) <= width)
    in_y = (np.maximum.reduce([py[t0], py[t1], py[t2]]) >= 0) & (np.minimum.reduce([py[t0], py[t1], py[t2]]) <= height)
    vis = in_x & in_y
    if not np.any(vis):
        draw.text((12, 12), f"{title} (out of frame)", fill=(220, 220, 220))
        return img

    vt = tris[vis]
    vc = tri_colors[vis]

    # Triangle depth & face normals for directional shading
    p0 = verts[vt[:, 0]]
    p1 = verts[vt[:, 1]]
    p2 = verts[vt[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.where(fl > 1e-12, fn / np.maximum(fl, 1e-12), np.array([0.0, 0.0, 1.0]))

    # Key light from viewer-front-top-right
    if view == "front":
        l_dir = np.array([0.25 * s, -0.85 * s, 0.45])
    elif view == "back":
        l_dir = np.array([-0.25 * s, 0.85 * s, 0.45])
    elif view == "left":
        l_dir = np.array([0.85 * s, -0.25 * s, 0.45])
    elif view == "right":
        l_dir = np.array([-0.85 * s, -0.25 * s, 0.45])
    else:
        l_dir = np.array([0.2 * s, -0.3 * s, 0.93])
    l_dir = l_dir / np.linalg.norm(l_dir)

    ndotl = np.abs(np.sum(fn * l_dir[None, :], axis=1))
    shade = np.clip(0.32 + 0.68 * ndotl, 0.25, 1.0)
    shaded = np.clip(vc * shade[:, None], 0, 255).astype(np.uint8)

    # Exact per-pixel vectorized Z-buffer rasterizer (zero dropped triangles, zero Swiss-cheese holes!)
    x0, y0 = px[vt[:, 0]], py[vt[:, 0]]
    x1, y1 = px[vt[:, 1]], py[vt[:, 1]]
    x2, y2 = px[vt[:, 2]], py[vt[:, 2]]
    z0, z1, z2 = depth[vt[:, 0]], depth[vt[:, 1]], depth[vt[:, 2]]

    zmin = float(min(z0.min(), z1.min(), z2.min()))
    zmax = float(max(z0.max(), z1.max(), z2.max()))
    zspan = max(zmax - zmin, 1e-6)

    ix0 = np.clip(np.ceil(np.minimum(np.minimum(x0, x1), x2) - 0.5).astype(np.int32), 0, width - 1)
    ix1 = np.clip(np.floor(np.maximum(np.maximum(x0, x1), x2) - 0.5).astype(np.int32), 0, width - 1)
    iy0 = np.clip(np.ceil(np.minimum(np.minimum(y0, y1), y2) - 0.5).astype(np.int32), 0, height - 1)
    iy1 = np.clip(np.floor(np.maximum(np.maximum(y0, y1), y2) - 0.5).astype(np.int32), 0, height - 1)

    bw = ix1 - ix0 + 1
    bh = iy1 - iy0 + 1
    is_subpx = (ix0 > ix1) | (iy0 > iy1)
    area_bb = np.where(is_subpx, 0, bw * bh)

    packed = np.zeros(height * width, dtype=np.uint64)

    def _emit(pidx: np.ndarray, zvals: np.ndarray, tids: np.ndarray) -> None:
        zu = np.clip(np.rint(((zvals - zmin) / zspan) * 4294967290.0) + 1.0, 1.0, 4294967294.0).astype(np.uint64)
        keys = (zu << np.uint64(32)) | tids.astype(np.uint64)
        np.maximum.at(packed, pidx, keys)

    # 1. Sub-pixel or 1x1 triangles: stamp centroid pixel so ultra-dense meshes never leave pinholes
    tiny = np.flatnonzero(is_subpx | (area_bb == 1))
    if len(tiny) > 0:
        cx_p = np.clip(np.rint((x0[tiny] + x1[tiny] + x2[tiny]) / 3.0 - 0.5).astype(np.int32), 0, width - 1)
        cy_p = np.clip(np.rint((y0[tiny] + y1[tiny] + y2[tiny]) / 3.0 - 0.5).astype(np.int32), 0, height - 1)
        cz_p = (z0[tiny] + z1[tiny] + z2[tiny]) / 3.0
        _emit(cy_p * width + cx_p, cz_p, tiny)

    # 2. Small/medium triangles (2 <= area_bb <= 256): chunked vectorized barycentric scan
    med = np.flatnonzero((area_bb >= 2) & (area_bb <= 256))
    if len(med) > 0:
        x0_f = x0.astype(np.float32)
        y0_f = y0.astype(np.float32)
        x1_f = x1.astype(np.float32)
        y1_f = y1.astype(np.float32)
        x2_f = x2.astype(np.float32)
        y2_f = y2.astype(np.float32)
        chunk = 16384
        for s_idx in range(0, len(med), chunk):
            sub = med[s_idx : s_idx + chunk]
            counts = area_bb[sub]
            rep_t = np.repeat(sub, counts)
            starts = np.cumsum(counts) - counts
            local = np.arange(len(rep_t), dtype=np.int32) - np.repeat(starts, counts)
            bw_r = np.repeat(bw[sub], counts)
            px_s = np.repeat(ix0[sub], counts) + (local % bw_r)
            py_s = np.repeat(iy0[sub], counts) + (local // bw_r)

            sx = px_s.astype(np.float32) + np.float32(0.5)
            sy = py_s.astype(np.float32) + np.float32(0.5)
            ax, ay = x0_f[rep_t], y0_f[rep_t]
            bx, by = x1_f[rep_t], y1_f[rep_t]
            cx_, cy_ = x2_f[rep_t], y2_f[rep_t]
            # Degenerate-triangle test stays in float64 (float32 epsilon is ~1e-7, i.e. the same
            # order as the 1e-8 threshold) so sliver triangles are dropped exactly as before.
            denom64 = (
                (y1[rep_t] - y2[rep_t]) * (x0[rep_t] - x2[rep_t])
                + (x2[rep_t] - x1[rep_t]) * (y0[rep_t] - y2[rep_t])
            )
            ok_d = np.abs(denom64) > 1e-8
            safe_d = np.where(ok_d, denom64, 1.0).astype(np.float32)
            w0 = ((by - cy_) * (sx - cx_) + (cx_ - bx) * (sy - cy_)) / safe_d
            w1 = ((cy_ - ay) * (sx - cx_) + (ax - cx_) * (sy - cy_)) / safe_d
            w2 = np.float32(1.0) - w0 - w1
            inside = ok_d & (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if np.any(inside):
                rt_in = rep_t[inside]
                pidx = py_s[inside] * width + px_s[inside]
                zv = w0[inside] * z0[rt_in] + w1[inside] * z1[rt_in] + w2[inside] * z2[rt_in]
                _emit(pidx, zv, rt_in)

    # 3. Large triangles (area_bb > 256): separable float32 barycentric scan with direct 2D Z-buffer max
    big = np.flatnonzero(area_bb > 256)
    if len(big) > 0:
        packed_2d = packed.reshape(height, width)
        for ti in big:
            ax, ay = float(x0[ti]), float(y0[ti])
            bx, by = float(x1[ti]), float(y1[ti])
            cx_, cy_ = float(x2[ti]), float(y2[ti])
            denom = (by - cy_) * (ax - cx_) + (cx_ - bx) * (ay - cy_)
            if abs(denom) < 1e-8:
                continue
            x_start, x_end = int(ix0[ti]), int(ix1[ti]) + 1
            y_start, y_end = int(iy0[ti]), int(iy1[ti]) + 1
            xs = np.arange(x_start, x_end, dtype=np.float32) + np.float32(0.5)
            ys = np.arange(y_start, y_end, dtype=np.float32) + np.float32(0.5)
            inv_d = 1.0 / denom
            dx_c = xs - np.float32(cx_)
            dy_c = ys - np.float32(cy_)
            w0 = (np.float32((by - cy_) * inv_d) * dx_c)[None, :] + (np.float32((cx_ - bx) * inv_d) * dy_c)[:, None]
            w1 = (np.float32((cy_ - ay) * inv_d) * dx_c)[None, :] + (np.float32((ax - cx_) * inv_d) * dy_c)[:, None]
            w2 = np.float32(1.0) - w0 - w1
            m = (w0 >= np.float32(-1e-4)) & (w1 >= np.float32(-1e-4)) & (w2 >= np.float32(-1e-4))
            if np.any(m):
                zv = w0 * np.float32(z0[ti]) + w1 * np.float32(z1[ti]) + w2 * np.float32(z2[ti])
                # Same expression as `_emit` so big and small triangles quantise depth identically.
                zu = np.clip(
                    np.rint(((zv.astype(np.float64) - zmin) / zspan) * 4294967290.0) + 1.0,
                    1.0,
                    4294967294.0,
                ).astype(np.uint64)
                keys = np.where(m, (zu << np.uint64(32)) | np.uint64(int(ti)), np.uint64(0))
                sub_pack = packed_2d[y_start:y_end, x_start:x_end]
                np.maximum(sub_pack, keys, out=sub_pack)

    fb = np.full((height * width, 3), (28, 32, 40), dtype=np.uint8)
    hit = packed > 0
    if np.any(hit):
        win_tri = (packed[hit] & np.uint64(0xFFFFFFFF)).astype(np.int32)
        fb[hit] = shaded[win_tri]
    img = Image.fromarray(fb.reshape(height, width, 3), mode="RGB")
    draw = ImageDraw.Draw(img)

    # Draw skeleton overlay if provided
    if bones:
        b_pts = np.array([b.world_bind[:3, 3] for b in bones], dtype=np.float64)
        bu, bv, _ = project(b_pts)
        bpx, bpy = to_px(bu, bv)
        for i, b in enumerate(bones):
            if b.parent_idx >= 0:
                p = b.parent_idx
                col = (255, 180, 60) if b.is_jiggle else (80, 235, 255)
                draw.line([(float(bpx[p]), float(bpy[p])), (float(bpx[i]), float(bpy[i]))], fill=col, width=2)
        for i, b in enumerate(bones):
            col = (255, 120, 40) if b.is_jiggle else (255, 255, 80)
            r = 2 if ("Finger" in b.name or b.is_jiggle) else 3
            draw.ellipse([float(bpx[i]) - r, float(bpy[i]) - r, float(bpx[i]) + r, float(bpy[i]) + r], fill=col)

    if title:
        draw.rectangle([0, 0, width, 24], fill=(16, 18, 24))
        draw.text((10, 5), title, fill=(235, 240, 245))
    return img


def _subdivide_for_uv_preview(
    v: np.ndarray,
    uv: np.ndarray,
    t: np.ndarray,
    levels: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Midpoint-subdivide low-poly UV-mapped face/brow/eye meshes for crisp preview rasterization only."""
    cv = v
    cuv = uv
    ct = t
    for _ in range(levels):
        p0, p1, p2 = cv[ct[:, 0]], cv[ct[:, 1]], cv[ct[:, 2]]
        u0, u1, u2 = cuv[ct[:, 0]], cuv[ct[:, 1]], cuv[ct[:, 2]]
        m01, m12, m20 = 0.5 * (p0 + p1), 0.5 * (p1 + p2), 0.5 * (p2 + p0)
        mu01, mu12, mu20 = 0.5 * (u0 + u1), 0.5 * (u1 + u2), 0.5 * (u2 + u0)
        n = len(cv)
        m = len(ct)
        cv = np.vstack([cv, m01, m12, m20])
        cuv = np.vstack([cuv, mu01, mu12, mu20])
        i0, i1, i2 = ct[:, 0], ct[:, 1], ct[:, 2]
        a = np.arange(n, n + m, dtype=np.int32)
        b = np.arange(n + m, n + 2 * m, dtype=np.int32)
        c = np.arange(n + 2 * m, n + 3 * m, dtype=np.int32)
        ct = np.vstack([
            np.stack([i0, a, c], axis=1),
            np.stack([a, i1, b], axis=1),
            np.stack([c, b, i2], axis=1),
            np.stack([a, b, c], axis=1),
        ])
    return cv, cuv, ct


def _sample_part_tri_colors(
    v: np.ndarray,
    uv: np.ndarray | None,
    t: np.ndarray,
    mat: CompiledMaterial | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample per-triangle RGB + alpha from UV centroid on `mat.diffuse_rgba` (falls back to `preview_color`).
    Returns `(tri_colors_f32[T, 3], keep_mask[T])` discarding fully transparent cutout triangles.
    """
    n_t = len(t)
    keep = np.ones(n_t, dtype=bool)
    fallback = np.array(mat.preview_color if mat else (180, 180, 180), dtype=np.float32)
    if mat is None or mat.diffuse_rgba is None or uv is None or len(uv) != len(v) or n_t == 0:
        return np.tile(fallback, (n_t, 1)), keep

    rgba = mat.diffuse_rgba
    h, w, _ = rgba.shape
    uv_c = (uv[t[:, 0]] + uv[t[:, 1]] + uv[t[:, 2]]) / 3.0
    px = np.clip(((uv_c[:, 0] % 1.0) * w).astype(np.int32), 0, w - 1)
    py = np.clip(((uv_c[:, 1] % 1.0) * h).astype(np.int32), 0, h - 1)
    samp = rgba[py, px]
    if "$alphatest" in mat.vmt_text:
        keep = samp[:, 3] >= 56
    return samp[:, :3].astype(np.float32), keep


def render_source_preview_sheet(
    parts: list[RetargetedPart],
    materials: list[CompiledMaterial],
    bones: list[SourceBoneSpec],
    output_path: str | Path,
    panel_size: int = 520,
) -> Path:
    """Render a 2x3 diagnostic sheet of the Source T-pose model:
    Row 1: Front (+skeleton) | Back | Left Side
    Row 2: Zoomed Face & Neck (UV-textured, rig-free) | Zoomed Left Arm & Hand (Front) | Zoomed Left Hand (Top)
    """
    mat_by_name = {m.name: m for m in materials}
    all_v = []
    all_t = []
    all_c = []
    v_off = 0
    for p in parts:
        pv, puv, pt = p.vertices, p.uvs, p.triangles
        if p.material_key.startswith("head_") and puv is not None and 0 < len(pt) <= 5000:
            lvl = 3 if len(pt) <= 400 else 1
            pv, puv, pt = _subdivide_for_uv_preview(pv, puv, pt, levels=lvl)
        tri_c, keep = _sample_part_tri_colors(pv, puv, pt, mat_by_name.get(p.material_key))
        if not np.any(keep):
            continue
        all_v.append(pv)
        all_t.append(pt[keep] + v_off)
        all_c.append(tri_c[keep])
        v_off += len(pv)

    verts = np.vstack(all_v)
    tris = np.vstack(all_t)
    tri_cols = np.vstack(all_c)

    # Locate key bone origins for zoomed crops
    bmap = {b.name: b.world_bind[:3, 3] for b in bones}
    head_p = bmap.get("ValveBiped.Bip01_Head1", np.array([0.0, 0.0, 65.0]))
    l_sh = bmap.get("ValveBiped.Bip01_L_UpperArm", np.array([7.0, 0.0, 60.0]))
    l_ha = bmap.get("ValveBiped.Bip01_L_Hand", np.array([28.0, 0.0, 60.0]))
    l_f2 = bmap.get("ValveBiped.Bip01_L_Finger22", l_ha + np.array([6.0, 0.0, 0.0]))

    w = panel_size
    h = panel_size
    head_bounds = (head_p[0] - 6.8, head_p[0] + 6.8, head_p[2] - 4.2, head_p[2] + 9.4)
    arm_umin = min(l_sh[0], l_ha[0]) - 4.0
    arm_umax = max(l_sh[0], l_f2[0]) + 4.0
    arm_z = 0.5 * (l_sh[2] + l_ha[2])
    arm_bounds = (arm_umin, arm_umax, arm_z - 14.0, arm_z + 14.0)
    hand_cx = 0.5 * (l_ha[0] + l_f2[0])
    hand_cy = -0.5 * (l_ha[1] + l_f2[1])
    hand_bounds = (hand_cx - 7.5, hand_cx + 7.5, hand_cy - 7.5, hand_cy + 7.5)

    panel_specs = [
        ("front", None, bones, "Source T-Pose: Front + Rig"),
        ("back", None, None, "Source T-Pose: Back"),
        ("left", None, bones, "Source T-Pose: Side + Rig"),
        ("front", head_bounds, None, "Zoom: Face, Makeup & Neck Seam"),
        ("front", arm_bounds, bones, "Zoom: Left Arm & Hand (Front)"),
        ("top", hand_bounds, bones, "Zoom: Left Hand (Top / Palm-Down Check)"),
    ]
    with ThreadPoolExecutor(max_workers=min(6, len(panel_specs))) as ex:
        panels = list(ex.map(
            lambda sp: _render_panel(verts, tris, tri_cols, sp[0], w, h, bounds=sp[1], bones=sp[2], title=sp[3]),
            panel_specs,
        ))
    p_front, p_back, p_left, p_head, p_arm, p_hand_top = panels

    sheet = Image.new("RGB", (w * 3, h * 2), (16, 18, 24))
    sheet.paste(p_front, (0, 0))
    sheet.paste(p_back, (w, 0))
    sheet.paste(p_left, (w * 2, 0))
    sheet.paste(p_head, (0, h))
    sheet.paste(p_arm, (w, h))
    sheet.paste(p_hand_top, (w * 2, h))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def render_hd2_units_preview_sheet(
    unit_meshes: list[tuple[str, np.ndarray, np.ndarray]],  # (name, verts_m, tris) in HD2 space
    output_path: str | Path,
    panel_size: int = 520,
) -> Path:
    """Render a 1x4 diagnostic sheet of the post-vpk2patch HD2 retargeted character:
    Front | Back | Side | Zoomed Arms & Hands (Front)
    """
    palette = [
        (225, 195, 175),
        (135, 165, 225),
        (210, 140, 170),
        (150, 210, 165),
        (225, 200, 130),
        (170, 150, 220),
        (140, 205, 215),
    ]
    all_v = []
    all_t = []
    all_c = []
    v_off = 0
    for idx, (_name, v, t) in enumerate(unit_meshes):
        if len(v) == 0 or len(t) == 0:
            continue
        all_v.append(v.astype(np.float64))
        all_t.append(t.astype(np.int32) + v_off)
        col = np.array(palette[idx % len(palette)], dtype=np.float32)
        all_c.append(np.tile(col, (len(t), 1)))
        v_off += len(v)

    if not all_v:
        raise ValueError("No non-empty HD2 unit meshes to render.")

    verts = np.vstack(all_v)
    tris = np.vstack(all_t)
    tri_cols = np.vstack(all_c)

    w = panel_size
    h = panel_size
    zmax = float(verts[:, 2].max())
    zmin = float(verts[:, 2].min())
    zh = zmax - zmin
    arm_bounds = (-0.65, 0.65, zmin + zh * 0.42, zmax + 0.05)

    panel_specs = [
        ("front", None, "HD2 Post-Retarget: Front"),
        ("back", None, "HD2 Post-Retarget: Back"),
        ("left", None, "HD2 Post-Retarget: Side"),
        ("front", arm_bounds, "HD2 Post-Retarget: Upper Body & Hands"),
    ]
    with ThreadPoolExecutor(max_workers=4) as ex:
        panels = list(ex.map(
            lambda sp: _render_panel(verts, tris, tri_cols, sp[0], w, h, bounds=sp[1], coord_mode="hd2", title=sp[2]),
            panel_specs,
        ))
    p_front, p_back, p_side, p_arms = panels

    sheet = Image.new("RGB", (w * 2, h * 2), (16, 18, 24))
    sheet.paste(p_front, (0, 0))
    sheet.paste(p_back, (w, 0))
    sheet.paste(p_side, (0, h))
    sheet.paste(p_arms, (w, h))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out
