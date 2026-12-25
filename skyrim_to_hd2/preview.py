"""Fast multi-view preview renderer (Front/Back/Left/Right + Zoomed Head & Hands + Skeleton Overlay).

Uses headless ModernGL GPU rasterization when available (with automatic fallback to pure numpy + Pillow
CPU Z-buffer) so every build produces fast visual verification images of BOTH Source and HD2 models.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from .materials import CompiledMaterial
from .skeleton import RetargetedPart, SourceBoneSpec

try:
    import moderngl as _moderngl  # type: ignore
except ImportError:
    _moderngl = None

_GL_VERT_SRC = """
#version 330
in vec3 in_pos;
in vec3 in_norm;
in vec3 in_col;
out vec3 v_norm;
out vec3 v_col;
uniform int u_view;
uniform float u_s;
uniform float u_cx;
uniform float u_cy;
uniform float u_scale_x;
uniform float u_scale_y;
uniform float u_y_bias;
uniform float u_zmin;
uniform float u_zspan;
void main() {
    float x = in_pos.x;
    float y = in_pos.y;
    float z = in_pos.z;
    float u;
    float v_up;
    float depth;
    if (u_view == 0) {
        u = u_s * x; v_up = z; depth = -u_s * y;
    } else if (u_view == 1) {
        u = -u_s * x; v_up = z; depth = u_s * y;
    } else if (u_view == 2) {
        u = u_s * y; v_up = z; depth = u_s * x;
    } else if (u_view == 3) {
        u = -u_s * y; v_up = z; depth = -u_s * x;
    } else {
        u = u_s * x; v_up = -u_s * y; depth = z;
    }
    float ndc_x = (u - u_cx) * u_scale_x;
    float ndc_y = (v_up - u_cy) * u_scale_y - u_y_bias;
    float t = clamp((depth - u_zmin) / u_zspan, 0.0, 1.0);
    float ndc_z = (1.0 - 2.0 * t) * 0.98;
    gl_Position = vec4(ndc_x, ndc_y, ndc_z, 1.0);
    v_norm = in_norm;
    v_col = in_col;
}
"""

_GL_FRAG_SRC = """
#version 330
in vec3 v_norm;
in vec3 v_col;
out vec4 fragColor;
uniform vec3 u_light_dir;
void main() {
    float ndotl = abs(dot(normalize(v_norm), u_light_dir));
    float shade = clamp(0.32 + 0.68 * ndotl, 0.25, 1.0);
    fragColor = vec4(clamp(v_col * shade, 0.0, 1.0), 1.0);
}
"""

_VIEW_ID_MAP = {"front": 0, "back": 1, "left": 2, "right": 3, "top": 4}


def _project_points(pts: np.ndarray, view: str, coord_mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = 1.0 if coord_mode == "source" else -1.0
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    if view == "front":
        return s * x, z, -s * y
    if view == "back":
        return -s * x, z, s * y
    if view == "left":
        return s * y, z, s * x
    if view == "right":
        return -s * y, z, -s * x
    if view == "top":
        return s * x, -s * y, z
    return s * x, z, -s * y


def _panel_light_dir(view: str, coord_mode: str) -> tuple[float, float, float]:
    s = 1.0 if coord_mode == "source" else -1.0
    if view == "front":
        l_dir = np.array([0.25 * s, -0.85 * s, 0.45], dtype=np.float64)
    elif view == "back":
        l_dir = np.array([-0.25 * s, 0.85 * s, 0.45], dtype=np.float64)
    elif view == "left":
        l_dir = np.array([0.85 * s, -0.25 * s, 0.45], dtype=np.float64)
    elif view == "right":
        l_dir = np.array([-0.85 * s, -0.25 * s, 0.45], dtype=np.float64)
    else:
        l_dir = np.array([0.2 * s, -0.3 * s, 0.93], dtype=np.float64)
    l_dir = l_dir / np.linalg.norm(l_dir)
    return float(l_dir[0]), float(l_dir[1]), float(l_dir[2])


def _draw_overlay(
    img: Image.Image,
    view: str,
    width: int,
    height: int,
    cx: float,
    cy: float,
    scale: float,
    bones: list[SourceBoneSpec] | None,
    title: str,
    coord_mode: str,
) -> Image.Image:
    if not bones and not title:
        return img
    draw = ImageDraw.Draw(img)
    if bones:
        b_pts = np.array([b.world_bind[:3, 3] for b in bones], dtype=np.float64)
        bu, bv, _ = _project_points(b_pts, view, coord_mode)
        bpx = (bu - cx) * scale + width * 0.5
        bpy = height * 0.5 + 10 - (bv - cy) * scale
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


class _ModernglSheetRenderer:
    """Uploads mesh buffers once to GPU via ModernGL and renders multiple orthographic panels in milliseconds."""

    def __init__(self, verts: np.ndarray, tris: np.ndarray, tri_colors: np.ndarray, width: int, height: int) -> None:
        if _moderngl is None:
            raise RuntimeError("moderngl is not installed")
        self.verts = verts
        self.width = width
        self.height = height
        self.ctx = _moderngl.create_standalone_context()
        self.fbo = None
        self.vbo = None
        self.vao = None
        self.prog = None
        try:
            self.ctx.enable(_moderngl.DEPTH_TEST)
            self.ctx.disable(_moderngl.CULL_FACE)
            self.ctx.depth_func = "<"
            self.prog = self.ctx.program(vertex_shader=_GL_VERT_SRC, fragment_shader=_GL_FRAG_SRC)

            p0 = verts[tris[:, 0]]
            p1 = verts[tris[:, 1]]
            p2 = verts[tris[:, 2]]
            fn = np.cross(p1 - p0, p2 - p0)
            fl = np.linalg.norm(fn, axis=1, keepdims=True)
            fn = np.where(fl > 1e-12, fn / np.maximum(fl, 1e-12), np.array([0.0, 0.0, 1.0]))

            pos_exp = verts[tris].reshape(-1, 3).astype(np.float32)
            norm_exp = np.repeat(fn.astype(np.float32), 3, axis=0)
            col_exp = np.repeat(np.clip(tri_colors.astype(np.float32) / 255.0, 0.0, 1.0), 3, axis=0)
            self.n_verts = len(pos_exp)
            interleaved = np.empty((self.n_verts, 9), dtype=np.float32)
            interleaved[:, 0:3] = pos_exp
            interleaved[:, 3:6] = norm_exp
            interleaved[:, 6:9] = col_exp
            self.vbo = self.ctx.buffer(interleaved.tobytes())
            self.vao = self.ctx.vertex_array(self.prog, [(self.vbo, "3f 3f 3f", "in_pos", "in_norm", "in_col")])

            color_rb = self.ctx.renderbuffer((width, height), components=4, dtype="f1")
            depth_rb = self.ctx.depth_renderbuffer((width, height))
            self.fbo = self.ctx.framebuffer(color_attachments=[color_rb], depth_attachment=depth_rb)
        except Exception:
            self.close()
            raise

    def render_panel(
        self,
        view: str,
        bounds: tuple[float, float, float, float] | None = None,
        bones: list[SourceBoneSpec] | None = None,
        title: str = "",
        coord_mode: str = "source",
    ) -> Image.Image:
        u, v_up, depth = _project_points(self.verts, view, coord_mode)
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
        scale = min((self.width - 24) / span_u, (self.height - 40) / span_v)
        cx = 0.5 * (umin + umax)
        cy = 0.5 * (vmin + vmax)

        zmin = float(depth.min())
        zmax = float(depth.max())
        zspan = max(zmax - zmin, 1e-6)

        self.fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.fbo.clear(28.0 / 255.0, 32.0 / 255.0, 40.0 / 255.0, 1.0, depth=1.0)
        self.prog["u_view"].value = _VIEW_ID_MAP.get(view, 0)
        self.prog["u_s"].value = 1.0 if coord_mode == "source" else -1.0
        self.prog["u_cx"].value = cx
        self.prog["u_cy"].value = cy
        self.prog["u_scale_x"].value = 2.0 * scale / self.width
        self.prog["u_scale_y"].value = 2.0 * scale / self.height
        self.prog["u_y_bias"].value = 20.0 / self.height
        self.prog["u_zmin"].value = zmin
        self.prog["u_zspan"].value = zspan
        self.prog["u_light_dir"].value = _panel_light_dir(view, coord_mode)
        self.vao.render(_moderngl.TRIANGLES, vertices=self.n_verts)

        raw = self.fbo.read(components=3, alignment=1)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3)[::-1].copy()
        img = Image.fromarray(arr, mode="RGB")
        return _draw_overlay(img, view, self.width, self.height, cx, cy, scale, bones, title, coord_mode)

    def close(self) -> None:
        for obj in (self.vao, self.vbo, self.fbo, self.prog, self.ctx):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
        self.vao = None
        self.vbo = None
        self.fbo = None
        self.prog = None
        self.ctx = None

    def __enter__(self) -> "_ModernglSheetRenderer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _render_panel_cpu(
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
            ax, ay = x0[rep_t].astype(np.float32), y0[rep_t].astype(np.float32)
            bx, by = x1[rep_t].astype(np.float32), y1[rep_t].astype(np.float32)
            cx_, cy_ = x2[rep_t].astype(np.float32), y2[rep_t].astype(np.float32)
            denom = (by - cy_) * (ax - cx_) + (cx_ - bx) * (ay - cy_)
            ok_d = np.abs(denom) > 1e-6
            safe_d = np.where(ok_d, denom, np.float32(1.0))
            w0 = ((by - cy_) * (sx - cx_) + (cx_ - bx) * (sy - cy_)) / safe_d
            w1 = ((cy_ - ay) * (sx - cx_) + (ax - cx_) * (sy - cy_)) / safe_d
            w2 = np.float32(1.0) - w0 - w1
            inside = ok_d & (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if np.any(inside):
                pidx = py_s[inside] * width + px_s[inside]
                zv = w0[inside] * z0[rep_t[inside]] + w1[inside] * z1[rep_t[inside]] + w2[inside] * z2[rep_t[inside]]
                _emit(pidx, zv, rep_t[inside])

    # 3. Large triangles (area_bb > 256): exact per-triangle NumPy bounding-box scan
    big = np.flatnonzero(area_bb > 256)
    for ti in big:
        ax, ay, bx, by, cx_, cy_ = x0[ti], y0[ti], x1[ti], y1[ti], x2[ti], y2[ti]
        denom = (by - cy_) * (ax - cx_) + (cx_ - bx) * (ay - cy_)
        if abs(denom) < 1e-8:
            continue
        xs = np.arange(ix0[ti], ix1[ti] + 1, dtype=np.float64)[None, :] + 0.5
        ys = np.arange(iy0[ti], iy1[ti] + 1, dtype=np.float64)[:, None] + 0.5
        inv_d = 1.0 / denom
        w0 = ((by - cy_) * (xs - cx_) + (cx_ - bx) * (ys - cy_)) * inv_d
        w1 = ((cy_ - ay) * (xs - cx_) + (ax - cx_) * (ys - cy_)) * inv_d
        w2 = 1.0 - w0 - w1
        m = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if np.any(m):
            iy_g, ix_g = np.nonzero(m)
            pidx = (iy0[ti] + iy_g) * width + (ix0[ti] + ix_g)
            zv = w0[m] * z0[ti] + w1[m] * z1[ti] + w2[m] * z2[ti]
            _emit(pidx, zv, np.full(len(pidx), ti, dtype=np.int64))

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
    coord_mode: str = "source",
) -> Image.Image:
    """Render a shaded orthographic view via headless ModernGL GPU (fallback to CPU Z-buffer)."""
    if _moderngl is not None and len(verts) > 0 and len(tris) > 0:
        try:
            with _ModernglSheetRenderer(verts, tris, tri_colors, width, height) as gl_ren:
                return gl_ren.render_panel(view, bounds=bounds, bones=bones, title=title, coord_mode=coord_mode)
        except Exception:
            pass
    return _render_panel_cpu(verts, tris, tri_colors, view, width, height, bounds=bounds, bones=bones, title=title, coord_mode=coord_mode)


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
    panels: list[Image.Image] | None = None
    if _moderngl is not None and len(verts) > 0 and len(tris) > 0:
        try:
            with _ModernglSheetRenderer(verts, tris, tri_cols, w, h) as gl_ren:
                panels = [
                    gl_ren.render_panel(sp[0], bounds=sp[1], bones=sp[2], title=sp[3])
                    for sp in panel_specs
                ]
        except Exception:
            panels = None
    if panels is None:
        with ThreadPoolExecutor(max_workers=min(6, len(panel_specs))) as ex:
            panels = list(ex.map(
                lambda sp: _render_panel_cpu(verts, tris, tri_cols, sp[0], w, h, bounds=sp[1], bones=sp[2], title=sp[3]),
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
    panels: list[Image.Image] | None = None
    if _moderngl is not None and len(verts) > 0 and len(tris) > 0:
        try:
            with _ModernglSheetRenderer(verts, tris, tri_cols, w, h) as gl_ren:
                panels = [
                    gl_ren.render_panel(sp[0], bounds=sp[1], coord_mode="hd2", title=sp[2])
                    for sp in panel_specs
                ]
        except Exception:
            panels = None
    if panels is None:
        with ThreadPoolExecutor(max_workers=4) as ex:
            panels = list(ex.map(
                lambda sp: _render_panel_cpu(verts, tris, tri_cols, sp[0], w, h, bounds=sp[1], coord_mode="hd2", title=sp[2]),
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


def render_hd2_textured_preview_sheet(
    sections: list[dict],
    materials_by_id: dict[int, CompiledMaterial | None],
    output_path: str | Path,
    panel_size: int = 520,
    title_prefix: str = "HD2 Colored",
    flip_v: bool = False,
) -> Path:
    """Render a 2x2 colored preview of post-vpk2patch HD2 Units using real albedo textures.

    ``sections`` items carry ``verts`` (HD2 world), ``tris``, ``uvs`` (per-vertex or None) and
    ``mat_id``. Per-triangle colours are sampled from ``materials_by_id[mat_id].diffuse_rgba``
    (same sampler as the textured Source preview); sections without a matching material fall
    back to a flat palette colour. Output layout matches ``render_hd2_units_preview_sheet``:
    Front | Back / Side | Upper Body & Hands.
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
    sec_idx = 0
    for sec in sections:
        v = np.asarray(sec.get("verts"), dtype=np.float64)
        t = np.asarray(sec.get("tris"), dtype=np.int32)
        uv = sec.get("uvs")
        if v.size == 0 or t.size == 0:
            continue
        mat = materials_by_id.get(int(sec.get("mat_id") or 0))
        if uv is not None and len(uv) == len(v):
            uv_arr = np.asarray(uv, dtype=np.float64)
            if flip_v:
                uv_arr = uv_arr.copy()
                uv_arr[:, 1] = 1.0 - uv_arr[:, 1]
            tri_c, keep = _sample_part_tri_colors(v, uv_arr, t, mat)
            # Also drop fully transparent triangles from textures without an alphatest flag.
            if mat is not None and mat.diffuse_rgba is not None:
                alpha = mat.diffuse_rgba
                h, w, _ = alpha.shape
                uv_c = (uv_arr[t[:, 0]] + uv_arr[t[:, 1]] + uv_arr[t[:, 2]]) / 3.0
                px = np.clip(((uv_c[:, 0] % 1.0) * w).astype(np.int32), 0, w - 1)
                py = np.clip(((uv_c[:, 1] % 1.0) * h).astype(np.int32), 0, h - 1)
                keep = keep & (alpha[py, px, 3] >= 16)
        else:
            col = np.array(mat.preview_color if mat else palette[sec_idx % len(palette)], dtype=np.float32)
            tri_c = np.tile(col, (len(t), 1))
            keep = np.ones(len(t), dtype=bool)
        if not np.any(keep):
            sec_idx += 1
            continue
        all_v.append(v)
        all_t.append(t[keep].astype(np.int32) + v_off)
        all_c.append(tri_c[keep].astype(np.float32))
        v_off += len(v)
        sec_idx += 1

    if not all_v:
        raise ValueError("No non-empty textured HD2 sections to render.")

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
        ("front", None, f"{title_prefix}: Front"),
        ("back", None, f"{title_prefix}: Back"),
        ("left", None, f"{title_prefix}: Side"),
        ("front", arm_bounds, f"{title_prefix}: Upper Body & Hands"),
    ]
    panels: list[Image.Image] | None = None
    if _moderngl is not None and len(verts) > 0 and len(tris) > 0:
        try:
            with _ModernglSheetRenderer(verts, tris, tri_cols, w, h) as gl_ren:
                panels = [
                    gl_ren.render_panel(sp[0], bounds=sp[1], title=sp[2], coord_mode="hd2")
                    for sp in panel_specs
                ]
        except Exception:
            panels = None
    if panels is None:
        with ThreadPoolExecutor(max_workers=4) as ex:
            panels = list(ex.map(
                lambda sp: _render_panel_cpu(verts, tris, tri_cols, sp[0], w, h, bounds=sp[1], coord_mode="hd2", title=sp[2]),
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


# ──────────────────────────────────────────────────────────────────────────────────────────────
# Diagnostic previews: fit-distance heat map, normal-orientation colours, weight-cliff highlight.
# These render the same 4-panel HD2 sheet but replace the flat part palette with a per-triangle
# diagnostic colour, so clipping / flipped normals / shoulder-armpit weight cliffs become visible
# without booting the game.
# ──────────────────────────────────────────────────────────────────────────────────────────────

DIAGNOSTIC_MODES = ("fit", "normals", "weights")

# Diagnostic palettes (theme independent: the sheet is a rendered artefact, not UI chrome)
_COL_CLEAR = np.array([64, 74, 86], dtype=np.float32)       # no issue
_COL_WARN = np.array([228, 190, 60], dtype=np.float32)      # marginal
_COL_BAD = np.array([222, 48, 48], dtype=np.float32)        # penetrating / folded
_COL_FLIP = np.array([220, 60, 220], dtype=np.float32)      # flipped normal


def _closest_point_on_triangles_batch(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Closest point on a batch of triangles for a batch of points (Ericson's method).

    `p` is `(n, 1, 3)`, `a`/`b`/`c` are `(n, m, 3)`; returns `(dist2, closest)` shaped `(n, m)`
    and `(n, m, 3)`. Padding slots are expected to be degenerate and are masked by the caller.
    """
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.einsum("nmj,nmj->nm", ab, ap)
    d2 = np.einsum("nmj,nmj->nm", ac, ap)
    bp = p - b
    d3 = np.einsum("nmj,nmj->nm", ab, bp)
    d4 = np.einsum("nmj,nmj->nm", ac, bp)
    cp = p - c
    d5 = np.einsum("nmj,nmj->nm", ab, cp)
    d6 = np.einsum("nmj,nmj->nm", ac, cp)

    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    safe = np.abs(denom) > 1e-20
    v = np.where(safe, vb / np.where(safe, denom, 1.0), 0.0)
    w = np.where(safe, vc / np.where(safe, denom, 1.0), 0.0)
    u = 1.0 - v - w

    closest = a + ab * v[..., None] + ac * w[..., None]

    # Edge / vertex region fallbacks (applied only where the barycentric solution escaped)
    inside = (u >= 0.0) & (v >= 0.0) & (w >= 0.0)
    denom_ab = d1 - d3
    denom_ac = d2 - d6
    denom_bc = (d4 - d3) + (d5 - d6)
    t_ab = np.clip(
        np.where(np.abs(denom_ab) > 1e-20, d1 / np.where(np.abs(denom_ab) > 1e-20, denom_ab, 1.0), 0.0),
        0.0,
        1.0,
    )
    t_ac = np.clip(
        np.where(np.abs(denom_ac) > 1e-20, d2 / np.where(np.abs(denom_ac) > 1e-20, denom_ac, 1.0), 0.0),
        0.0,
        1.0,
    )
    t_bc = np.clip(
        np.where(
            np.abs(denom_bc) > 1e-20,
            (d4 - d3) / np.where(np.abs(denom_bc) > 1e-20, denom_bc, 1.0),
            0.0,
        ),
        0.0,
        1.0,
    )
    on_ab = a + ab * t_ab[..., None]
    on_ac = a + ac * t_ac[..., None]
    on_bc = b + (c - b) * t_bc[..., None]

    region_a = (d1 <= 0.0) & (d2 <= 0.0)
    region_b = (d3 >= 0.0) & (d4 <= d3)
    region_c = (d6 >= 0.0) & (d5 <= d6)
    edge_ab = (~inside) & (~region_a) & (~region_b) & (~region_c) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    edge_ac = (~inside) & (~region_a) & (~region_b) & (~region_c) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    edge_bc = (
        (~inside) & (~region_a) & (~region_b) & (~region_c)
        & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    )

    closest = np.where(edge_ab[..., None], on_ab, closest)
    closest = np.where(edge_ac[..., None], on_ac, closest)
    closest = np.where(edge_bc[..., None], on_bc, closest)
    closest = np.where(region_c[..., None], c, closest)
    closest = np.where(region_b[..., None], b, closest)
    closest = np.where(region_a[..., None], a, closest)

    diff = p - closest
    return np.einsum("nmj,nmj->nm", diff, diff), closest


def signed_distance_to_surface(
    points: np.ndarray,
    skin_verts: np.ndarray,
    skin_tris: np.ndarray,
    cell: float = 0.02,  # kept for call-site compatibility; the KD-tree replaces the voxel grid
    ring: int = 2,       # kept for call-site compatibility; unused
    neighbours: int = 8,
    chunk: int = 200_000,
) -> np.ndarray:
    """Signed distance (metres) from `points` to the `skin` surface; negative means penetrating.

    Candidates come from a `cKDTree` over triangle centroids (`neighbours` per point), then the
    exact closest point is solved on those triangles. The sign comes from the winning triangle's
    geometric normal, auto-oriented by majority vote so the result is independent of the file's
    winding convention. Processing is chunked to keep peak memory bounded on full characters.
    """
    from scipy.spatial import cKDTree

    sv = np.asarray(skin_verts, dtype=np.float64)
    st = np.asarray(skin_tris, dtype=np.int64)
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0 or len(st) == 0:
        return np.zeros((len(pts),), dtype=np.float64)

    a_all, b_all, c_all = sv[st[:, 0]], sv[st[:, 1]], sv[st[:, 2]]
    tri_normal = np.cross(b_all - a_all, c_all - a_all)
    nlen = np.linalg.norm(tri_normal, axis=1)
    tri_normal = tri_normal / np.maximum(nlen, 1e-12)[:, None]

    # HD2 unit triangles may be stored clockwise, so orient the surface by majority vote against
    # the mesh centroid instead of trusting the winding (a garment vertex outside the body must
    # come out positive regardless of the file's winding convention).
    tri_center = (a_all + b_all + c_all) / 3.0
    outward = np.einsum("ij,ij->i", tri_normal, tri_center - sv.mean(axis=0))
    if float(np.sum(outward)) < 0.0:
        tri_normal = -tri_normal

    tree = cKDTree(tri_center)
    k = int(max(1, min(neighbours, len(st))))
    out = np.empty((len(pts),), dtype=np.float64)
    for lo in range(0, len(pts), chunk):
        block = pts[lo : lo + chunk]
        _d, near_t = tree.query(block, k=k)
        near_t = np.asarray(near_t, dtype=np.int64)
        if k == 1:
            near_t = near_t[:, None]
        p3 = block[:, None, :]
        dist2, closest = _closest_point_on_triangles_batch(
            p3, a_all[near_t], b_all[near_t], c_all[near_t]
        )
        best = np.argmin(dist2, axis=1)
        rows = np.arange(len(block))
        best_tri = near_t[rows, best]
        diff = block - closest[rows, best]
        sign = np.where(np.einsum("ij,ij->i", diff, tri_normal[best_tri]) >= 0.0, 1.0, -1.0)
        out[lo : lo + chunk] = sign * np.sqrt(np.maximum(dist2[rows, best], 0.0))
    return out


def diag_fit_distance_colors(
    garment_verts: np.ndarray,
    garment_tris: np.ndarray,
    skin_verts: np.ndarray,
    skin_tris: np.ndarray,
    tolerance_m: float = 0.0015,
    cell: float = 0.02,
) -> np.ndarray:
    """Per-triangle RGB colours: red = penetrating, yellow = within tolerance, grey = clear."""
    v = np.asarray(garment_verts, dtype=np.float64)
    t = np.asarray(garment_tris, dtype=np.int64)
    sd = signed_distance_to_surface(v, skin_verts, skin_tris, cell=cell)
    tri_d = sd[t].mean(axis=1)
    cols = np.tile(_COL_CLEAR, (len(t), 1))
    warn = (tri_d >= -tolerance_m) & (tri_d < tolerance_m)
    bad = tri_d < -tolerance_m
    cols[warn] = _COL_WARN
    cols[bad] = _COL_BAD
    return cols.astype(np.float32)


def diag_normal_orientation_colors(
    verts: np.ndarray,
    tris: np.ndarray,
    vert_normals: np.ndarray | None = None,
) -> np.ndarray:
    """Per-triangle RGB colours: the dominant normal axis as a bright/dark signed channel.

    `+X/+Y/+Z` render as bright red/green/blue, `-X/-Y/-Z` as the same channel darkened, so an
    inward-facing patch shows up as the dark twin of its bright neighbours. When explicit vertex
    normals are supplied, triangles whose winding contradicts them are painted magenta (exact
    flip test); without them the sheet stays a pure signed-axis map, because a centroid heuristic
    is unreliable on limbs.
    """
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64)
    if len(t) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    geo = np.cross(b - a, c - a)
    glen = np.linalg.norm(geo, axis=1)
    geo_n = geo / np.maximum(glen, 1e-12)[:, None]

    axis = np.abs(geo_n)
    dominant = np.argmax(axis, axis=1)
    rows = np.arange(len(t))
    positive = geo_n[rows, dominant] >= 0.0
    cols = np.full((len(t), 3), 25.0, dtype=np.float32)
    cols[rows, dominant] = np.where(positive, 235.0, 80.0)

    if vert_normals is not None:
        vn = np.asarray(vert_normals, dtype=np.float64)
        ref = vn[t[:, 0]] + vn[t[:, 1]] + vn[t[:, 2]]
        rlen = np.linalg.norm(ref, axis=1)
        ref_n = ref / np.maximum(rlen, 1e-12)[:, None]
        flipped = np.einsum("ij,ij->i", geo_n, ref_n) < 0.0
        cols[flipped] = _COL_FLIP

    return cols.astype(np.float32)


def diag_weight_cliff_colors(
    verts: np.ndarray,
    tris: np.ndarray,
    bone_indices: np.ndarray,
    bone_weights: np.ndarray,
    focus_hashes: set[int] | None = None,
    threshold: float = 0.35,
) -> np.ndarray:
    """Per-triangle RGB colours: yellow->red where neighbouring vertices' weights jump.

    A cliff is `max(|w_i - w_j|)` over the three edges of the triangle, measured on the summed
    weight of `focus_hashes` (e.g. the armpit `chest` / `l_upperarm` set). Values at or above
    `threshold` are exactly the discontinuity that tears the shoulder/armpit region when posing.
    """
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64)
    bi = np.asarray(bone_indices, dtype=np.int64)
    bw = np.asarray(bone_weights, dtype=np.float64)
    if len(t) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    if focus_hashes:
        mask = np.isin(bi, np.asarray(sorted(focus_hashes), dtype=np.int64))
        w = (bw * mask).sum(axis=1)
    else:
        w = bw.max(axis=1)

    e01 = np.abs(w[t[:, 0]] - w[t[:, 1]])
    e12 = np.abs(w[t[:, 1]] - w[t[:, 2]])
    e20 = np.abs(w[t[:, 2]] - w[t[:, 0]])
    cliff = np.maximum(np.maximum(e01, e12), e20)

    ratio = np.clip((cliff - threshold) / max(1e-6, 1.0 - threshold), 0.0, 1.0)
    cols = _COL_CLEAR[None, :] * (1.0 - ratio[:, None]) + _COL_BAD[None, :] * ratio[:, None]
    return cols.astype(np.float32)


def render_diagnostics_sheet(
    verts: np.ndarray,
    tris: np.ndarray,
    tri_colors: np.ndarray,
    output_path: str | Path,
    panel_size: int = 520,
    coord_mode: str = "hd2",
    title: str = "Diagnostics",
) -> Path:
    """Render the standard 4-panel diagnostic sheet (Front / Back / Side / Upper body)."""
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int32)
    cols = np.asarray(tri_colors, dtype=np.float32)
    if len(v) == 0 or len(t) == 0:
        raise ValueError("No geometry to render for diagnostics.")

    w = h = panel_size
    zmax, zmin = float(v[:, 2].max()), float(v[:, 2].min())
    zh = max(1e-6, zmax - zmin)
    arm_bounds = (-0.65, 0.65, zmin + zh * 0.42, zmax + 0.05)

    panel_specs = [
        ("front", None, f"{title}: Front"),
        ("back", None, f"{title}: Back"),
        ("left", None, f"{title}: Side"),
        ("front", arm_bounds, f"{title}: Upper Body"),
    ]

    panels: list[Image.Image] | None = None
    if _moderngl is not None:
        try:
            with _ModernglSheetRenderer(v, t, cols, w, h) as gl_ren:
                panels = [
                    gl_ren.render_panel(sp[0], bounds=sp[1], coord_mode=coord_mode, title=sp[2])
                    for sp in panel_specs
                ]
        except Exception:
            panels = None
    if panels is None:
        with ThreadPoolExecutor(max_workers=4) as ex:
            panels = list(ex.map(
                lambda sp: _render_panel_cpu(
                    v, t, cols, sp[0], w, h, bounds=sp[1], coord_mode=coord_mode, title=sp[2]
                ),
                panel_specs,
            ))

    sheet = Image.new("RGB", (w * 2, h * 2), (16, 18, 24))
    for idx, img in enumerate(panels):
        sheet.paste(img, ((idx % 2) * w, (idx // 2) * h))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out
