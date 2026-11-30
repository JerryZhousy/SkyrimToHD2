"""Skyrim DDS -> Source VTF (v7.2 RGBA8888) & VMT material pipeline tailored for HD2ModManager vpk2patch.

Prevents the classic Skyrim->HD2 material bugs:
- Decodes any Skyrim SE DDS (BC7/BC5/BC3/BC1/RGBA) cleanly via texconv.exe (separating sRGB diffuse vs linear normals)
- Composites RaceMenu CharGen FaceGen facetint DDS onto face skin diffuse
- Bakes HairTintColor / SkinTintColor / vertex colors into diffuse
- Detects and rejects Model-Space Normals (_msn.dds / SLSF1_Model_Space_Normals) from $bumpmap (prevents dark blotches!)
- Validates tangent-space normal maps with the same (meanX, meanY, sigma) check as HD2 SourceMaterialConverter
- Maps Skyrim alpha modes cleanly: opaque -> alpha=255; cutout -> $alphatest; semi-transparent -> $alphatest + $allowalphatocoverage (dithered)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import struct
import subprocess
import numpy as np
from PIL import Image, ImageFilter

from .config import ProjectConfig
from .mo2 import Mo2Vfs
from .nif_reader import NifShape, _compute_vertex_normals

# DXGI formats carrying explicit sRGB transfer function (preserve stored sRGB bytes when linear=False)
_SRGB_DXGI_FORMATS: frozenset[int] = frozenset({29, 72, 75, 78, 91, 93, 99})


def _next_pow2_capped(val: int, cap: int) -> int:
    if val <= 0:
        return 64
    p = 1
    while p < val and p < cap:
        p <<= 1
    return min(p, cap)


def _pow2_fit(w: int, h: int, max_size: int) -> tuple[int, int]:
    """Fit (w, h) to power-of-two dimensions <= max_size (required by VTF)."""
    cap = max(64, max_size)
    # Downscale preserving aspect if larger than cap
    if w > cap or h > cap:
        ratio = min(cap / float(w), cap / float(h))
        w = max(4, int(round(w * ratio)))
        h = max(4, int(round(h * ratio)))
    # Round to nearest power of 2
    def nearest_p2(x: int) -> int:
        p = 1
        while (p << 1) <= x:
            p <<= 1
        if p < cap and (x - p) > ((p << 1) - x):
            p <<= 1
        return min(max(4, p), cap)
    return nearest_p2(w), nearest_p2(h)


def encode_vtf_rgba8888(rgba: np.ndarray) -> bytes:
    """Encode a uint8 (H, W, 4) RGBA image as a VTF v7.2 RGBA8888 (format 0, 1 mip, no thumbnail).

    Exact layout verified against HD2ModManager's VtfFile.cs:
    - Header size = 80 bytes (v7.2)
    - +0..3   'VTF\\0'
    - +4..7   major = 7
    - +8..11  minor = 2
    - +12..15 headerSize = 80
    - +16..17 width (u16)
    - +18..19 height (u16)
    - +20..23 flags = 0x2000 (NOMIP)
    - +24..25 frames = 1
    - +26..27 firstFrame = 0
    - +28..31 padding (4 bytes)
    - +32..47 reflectivity float[4] (0.5, 0.5, 0.5, 0.0)
    - +48..51 bumpScale = 1.0
    - +52..55 highResFormat = 0 (RGBA8888)
    - +56     mipCount = 1
    - +57     lowResFormat = 0xFF (IMAGE_FORMAT_NONE)
    - +58..60 padding (3 bytes)
    - +61     lowResWidth = 0
    - +62     lowResHeight = 0
    - +63..64 depth = 1 (u16)
    - +65..79 padding (15 bytes -> total 80)
    - +80..   H * W * 4 raw RGBA bytes
    """
    if rgba.dtype != np.uint8 or rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"Expected uint8 (H, W, 4) RGBA array, got {rgba.shape} {rgba.dtype}")
    h, w, _ = rgba.shape
    hdr = bytearray(80)
    hdr[0:4] = b"VTF\x00"
    struct.pack_into("<IIIHH", hdr, 4, 7, 2, 80, w, h)
    struct.pack_into("<IHH", hdr, 20, 0x2000, 1, 0)
    struct.pack_into("<4ffI", hdr, 32, 0.5, 0.5, 0.5, 0.0, 1.0, 0)
    hdr[56] = 1     # mipCount
    hdr[57] = 0xFF  # lowResFormat = none
    hdr[61] = 0     # lowResWidth
    hdr[62] = 0     # lowResHeight
    struct.pack_into("<H", hdr, 63, 1)  # depth = 1
    return bytes(hdr) + np.ascontiguousarray(rgba).tobytes()


@dataclass
class CompiledMaterial:
    name: str  # VMT stem (e.g., "outfit_jacket_01")
    vmt_text: str
    textures: dict[str, bytes] = field(default_factory=dict)  # rel_stem (without .vtf) -> vtf bytes
    diagnostics: list[str] = field(default_factory=list)
    preview_color: tuple[int, int, int] = (180, 180, 180)
    diffuse_rgba: np.ndarray | None = field(default=None, repr=False)
    emissive_color: tuple[float, float, float] | None = None
    emissive_intensity: float = 0.0


def _is_dds_srgb_dxgi(path: Path) -> bool:
    try:
        with open(path, "rb") as fp:
            hdr = fp.read(148)
        if len(hdr) >= 132 and hdr[:4] == b"DDS " and hdr[84:88] == b"DX10":
            dxgi = int.from_bytes(hdr[128:132], "little")
            return dxgi in _SRGB_DXGI_FORMATS
    except OSError:
        pass
    return False


class TextureDecoder:
    """Decodes Skyrim DDS textures (including BC7/BC5/DX10) to RGBA8 numpy arrays via texconv.exe."""

    def __init__(self, texconv_exe: str | Path, cache_dir: Path) -> None:
        self.texconv = Path(texconv_exe)
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem_cache: dict[tuple[str, bool], np.ndarray] = {}

    def decode(self, path: Path, linear: bool = False) -> np.ndarray:
        key = (str(path.resolve()).lower(), linear)
        if key in self._mem_cache:
            return self._mem_cache[key].copy()

        ext = path.suffix.lower()
        if ext in (".png", ".tga", ".bmp", ".jpg", ".jpeg", ".webp"):
            img = Image.open(path).convert("RGBA")
            arr = np.array(img, dtype=np.uint8)
            self._mem_cache[key] = arr
            return arr.copy()

        # DDS: use texconv.exe for bulletproof BC7/BC5/DX10/sRGB support!
        if self.texconv.is_file():
            is_srgb_dds = (not linear) and _is_dds_srgb_dxgi(path)
            digest = hashlib.sha1(f"{path.resolve()}|{path.stat().st_mtime_ns}|{linear}|{is_srgb_dds}".encode()).hexdigest()[:16]
            sub = self.cache_dir / digest
            sub.mkdir(parents=True, exist_ok=True)
            out_png = sub / (path.stem + ".png")
            if not out_png.is_file():
                cmd = [
                    str(self.texconv),
                    "-nologo",
                    "-y",
                    "-ft", "png",
                    "-o", str(sub),
                ]
                if is_srgb_dds:
                    # Keep exact sRGB bytes instead of applying x^2.2 sRGB->linear darkening!
                    cmd += ["-f", "R8G8B8A8_UNORM_SRGB"]
                else:
                    cmd += ["-f", "R8G8B8A8_UNORM"]
                cmd.append(str(path))
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0 or not out_png.is_file():
                    # Retry without -f override in case of exotic format
                    cmd2 = [str(self.texconv), "-nologo", "-y", "-ft", "png", "-o", str(sub), str(path)]
                    subprocess.run(cmd2, capture_output=True, text=True)
            if out_png.is_file():
                img = Image.open(out_png).convert("RGBA")
                arr = np.array(img, dtype=np.uint8)
                self._mem_cache[key] = arr
                return arr.copy()

        # Fallback: Pillow native DDS reader (works for DXT1/DXT3/DXT5/uncompressed)
        img = Image.open(path).convert("RGBA")
        arr = np.array(img, dtype=np.uint8)
        self._mem_cache[key] = arr
        return arr.copy()


def _resize_rgba(rgba: np.ndarray, max_size: int) -> np.ndarray:
    h, w, _ = rgba.shape
    tw, th = _pow2_fit(w, h, max_size)
    if tw == w and th == h:
        return rgba
    img = Image.fromarray(rgba, mode="RGBA").resize((tw, th), Image.Resampling.LANCZOS)
    return np.array(img, dtype=np.uint8)


def _measure_normal_stats(rgba: np.ndarray) -> tuple[float, float, float, float]:
    """Same normal sanity metric as HD2ModManager's SourceMaterialConverter.MeasureNormal."""
    x = (rgba[:, :, 0].astype(np.float64) / 255.0) * 2.0 - 1.0
    y = (rgba[:, :, 1].astype(np.float64) / 255.0) * 2.0 - 1.0
    mx = float(x.mean())
    my = float(y.mean())
    sx = float(x.std())
    sy = float(y.std())
    return mx, my, sx, sy


def _prepare_tangent_normal(rgba: np.ndarray, flip_green: bool = False) -> tuple[np.ndarray | None, str | None]:
    """Validate and normalize a Skyrim tangent-space _n.dds normal map.
    Reconstructs Z for 2-channel BC5/ATI2N normals, checks centering, and rejects MSN/bad maps.
    """
    out = rgba.copy()
    x = (out[:, :, 0].astype(np.float64) / 255.0) * 2.0 - 1.0
    y = (out[:, :, 1].astype(np.float64) / 255.0) * 2.0 - 1.0
    z = (out[:, :, 2].astype(np.float64) / 255.0) * 2.0 - 1.0

    # Check if BC5/ATI2N decoded with empty B channel (all ~0 or all ~1) -> reconstruct unit Z!
    if float(out[:, :, 2].mean()) < 40.0 or float(out[:, :, 2].std()) < 1.0:
        z_sq = np.clip(1.0 - x * x - y * y, 0.0, 1.0)
        z = np.sqrt(z_sq)
        out[:, :, 2] = np.clip(np.round((z * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

    if flip_green:
        out[:, :, 1] = (255 - out[:, :, 1]).astype(np.uint8)
        y = -y

    # Sanity check: reject model-space normals or non-normal maps (which have large meanX/meanY or huge sigma)
    mx, my, sx, sy = _measure_normal_stats(out)
    if abs(mx) > 0.25 or abs(my) > 0.25 or sx > 0.60 or sy > 0.60:
        return None, f"rejected non-tangent normal (mean=({mx:+.2f},{my:+.2f}), std=({sx:.2f},{sy:.2f}))"

    # Force alpha = 255 (Skyrim stores specular in _n.dds alpha; Source/HD2 reads RGB normal)
    out[:, :, 3] = 255
    return out, None


def _convert_face_msn_to_highpass_tsn(
    msn_rgba: np.ndarray,
    shape: NifShape,
    target_size: int = 1024,
    flip_green: bool = False,
) -> np.ndarray | None:
    """Project Skyrim object-space `FemaleHead_msn.dds` (`X=+R, Y=+B, Z=+G`) into the unmorphed
    base head's UV tangent space, then high-pass filter `(tx, ty)` so macro low-frequency shape
    comes 100% from the sculpted RaceMenu geometry while crisp lip/nostril/eyelid/pore micro-detail
    is preserved in a centered tangent-space normal map.
    """
    if len(shape.vertices) == 0 or len(shape.triangles) == 0 or shape.uvs is None or len(shape.uvs) != len(shape.vertices):
        return None
    base_v = getattr(shape, "_unmorphed_vertices", shape.vertices).astype(np.float64)
    uv = shape.uvs.astype(np.float64)
    tris = shape.triangles

    p0, p1, p2 = base_v[tris[:, 0]], base_v[tris[:, 1]], base_v[tris[:, 2]]
    uv0, uv1, uv2 = uv[tris[:, 0]], uv[tris[:, 1]], uv[tris[:, 2]]
    dp1, dp2 = p1 - p0, p2 - p0
    du1, dv1 = uv1[:, 0:1] - uv0[:, 0:1], uv1[:, 1:2] - uv0[:, 1:2]
    du2, dv2 = uv2[:, 0:1] - uv0[:, 0:1], uv2[:, 1:2] - uv0[:, 1:2]
    det = du1 * dv2 - dv1 * du2
    inv_det = np.where(np.abs(det) > 1e-10, 1.0 / np.where(np.abs(det) > 1e-10, det, 1.0), 0.0)
    t_tri = (dp1 * dv2 - dp2 * dv1) * inv_det
    b_tri = (dp2 * du1 - dp1 * du2) * inv_det

    v_tan = np.zeros_like(base_v)
    v_bit = np.zeros_like(base_v)
    for c in range(3):
        np.add.at(v_tan, tris[:, c], t_tri)
        np.add.at(v_bit, tris[:, c], b_tri)

    v_nrm = _compute_vertex_normals(base_v, tris).astype(np.float64)
    v_tan = v_tan - np.sum(v_tan * v_nrm, axis=1, keepdims=True) * v_nrm
    tl = np.linalg.norm(v_tan, axis=1, keepdims=True)
    v_tan = np.where(tl > 1e-8, v_tan / np.maximum(tl, 1e-8), np.array([1.0, 0.0, 0.0]))
    v_bit = v_bit - np.sum(v_bit * v_nrm, axis=1, keepdims=True) * v_nrm - np.sum(v_bit * v_tan, axis=1, keepdims=True) * v_tan
    bl = np.linalg.norm(v_bit, axis=1, keepdims=True)
    v_bit = np.where(bl > 1e-8, v_bit / np.maximum(bl, 1e-8), np.cross(v_nrm, v_tan))

    s = _pow2_fit(target_size, target_size, target_size)[0]
    msn_s = np.array(Image.fromarray(msn_rgba, mode="RGBA").resize((s, s), Image.Resampling.BILINEAR), dtype=np.uint8)
    raw = (msn_s[:, :, :3].astype(np.float32) / 255.0) * 2.0 - 1.0
    # Skyrim object-space MSN stores X=+R, Y=+B (forward), Z=+G (up)
    n_msn = np.stack([raw[:, :, 0], raw[:, :, 2], raw[:, :, 1]], axis=2)
    nl = np.linalg.norm(n_msn, axis=2, keepdims=True)
    n_msn = np.where(nl > 1e-6, n_msn / np.maximum(nl, 1e-6), np.array([0.0, 1.0, 0.0], dtype=np.float32))

    T_buf = np.zeros((s, s, 3), dtype=np.float32)
    B_buf = np.zeros((s, s, 3), dtype=np.float32)
    N_buf = np.zeros((s, s, 3), dtype=np.float32)
    mask_buf = np.zeros((s, s), dtype=bool)

    u_mod = uv[tris] % 1.0
    span_uv = u_mod.max(axis=1) - u_mod.min(axis=1)
    valid_f = np.flatnonzero((span_uv[:, 0] < 0.35) & (span_uv[:, 1] < 0.35))
    px_uv = u_mod * s

    for fi in valid_f:
        (x0, y0), (x1, y1), (x2, y2) = px_uv[fi]
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-6:
            continue
        ix0 = max(0, int(np.floor(min(x0, x1, x2))))
        ix1 = min(s - 1, int(np.ceil(max(x0, x1, x2))))
        iy0 = max(0, int(np.floor(min(y0, y1, y2))))
        iy1 = min(s - 1, int(np.ceil(max(y0, y1, y2))))
        if ix0 > ix1 or iy0 > iy1:
            continue
        xs = np.arange(ix0, ix1 + 1, dtype=np.float32)[None, :] + 0.5
        ys = np.arange(iy0, iy1 + 1, dtype=np.float32)[:, None] + 0.5
        inv_d = 1.0 / denom
        w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) * inv_d
        w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) * inv_d
        w2 = 1.0 - w0 - w1
        m = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not m.any():
            continue
        i0, i1, i2 = tris[fi]
        T_sub = w0[:, :, None] * v_tan[i0] + w1[:, :, None] * v_tan[i1] + w2[:, :, None] * v_tan[i2]
        B_sub = w0[:, :, None] * v_bit[i0] + w1[:, :, None] * v_bit[i1] + w2[:, :, None] * v_bit[i2]
        N_sub = w0[:, :, None] * v_nrm[i0] + w1[:, :, None] * v_nrm[i1] + w2[:, :, None] * v_nrm[i2]
        T_buf[iy0 : iy1 + 1, ix0 : ix1 + 1][m] = T_sub[m]
        B_buf[iy0 : iy1 + 1, ix0 : ix1 + 1][m] = B_sub[m]
        N_buf[iy0 : iy1 + 1, ix0 : ix1 + 1][m] = N_sub[m]
        mask_buf[iy0 : iy1 + 1, ix0 : ix1 + 1][m] = True

    tx = np.zeros((s, s), dtype=np.float32)
    ty = np.zeros((s, s), dtype=np.float32)
    tx[mask_buf] = np.sum(n_msn[mask_buf] * T_buf[mask_buf], axis=1)
    ty[mask_buf] = np.sum(n_msn[mask_buf] * B_buf[mask_buf], axis=1)

    # High-pass filter (subtract macro low-frequency differences between vanilla MSN and High Poly Head)
    rad = max(8, s // 48)
    tx_u8 = np.clip(np.round((tx * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    ty_u8 = np.clip(np.round((ty * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    tx_low = (np.array(Image.fromarray(tx_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=rad)), dtype=np.float32) / 255.0) * 2.0 - 1.0
    ty_low = (np.array(Image.fromarray(ty_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=rad)), dtype=np.float32) / 255.0) * 2.0 - 1.0

    detail_gain = 0.65
    hx = np.where(mask_buf, (tx - tx_low) * detail_gain, 0.0)
    hy = np.where(mask_buf, (ty - ty_low) * detail_gain, 0.0)
    if flip_green:
        hy = -hy
    hz = np.sqrt(np.clip(1.0 - hx * hx - hy * hy, 0.04, 1.0))

    out = np.full((s, s, 4), [128, 128, 255, 255], dtype=np.uint8)
    out[:, :, 0] = np.clip(np.round((hx * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    out[:, :, 1] = np.clip(np.round((hy * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    out[:, :, 2] = np.clip(np.round((hz * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    return out


def _composite_facetint(base_rgba: np.ndarray, tint_rgba: np.ndarray) -> np.ndarray:
    """Composite Skyrim RaceMenu FaceGen tint map onto base femalehead diffuse.
    Skyrim's FaceGen tint uses neutral gray (~128) as identity (2x multiply / soft blend).
    If the RaceMenu DDS is already a full painted face diffuse (high contrast skin tones),
    detect and blend appropriately.
    """
    h, w, _ = base_rgba.shape
    if tint_rgba.shape[0] != h or tint_rgba.shape[1] != w:
        t_img = Image.fromarray(tint_rgba, mode="RGBA").resize((w, h), Image.Resampling.LANCZOS)
        tint_rgba = np.array(t_img, dtype=np.uint8)

    base = base_rgba[:, :, :3].astype(np.float32) / 255.0
    tint = tint_rgba[:, :, :3].astype(np.float32) / 255.0

    nz = tint.max(axis=2) > 0.05
    p50 = float(np.median(tint[nz])) if np.any(nz) else float(tint.mean())
    if 0.35 <= p50 <= 0.72:
        blended = np.where(nz[:, :, None], np.clip(base * (tint * 2.0), 0.0, 1.0), base)
    elif p50 > 0.72:
        # Fair SkinTone RaceMenu export (e.g. p50 ~ 0.90..1.00): apply Creation Engine soft-screen porcelain lift!
        mean_t = tuple(float(x) for x in np.median(tint[nz], axis=0)) if np.any(nz) else (1.0, 1.0, 1.0)
        lifted = apply_skintone_lift(base, mean_t, 1.0)
        # Preserve localized makeup details in tint relative to median skin tone
        rel_detail = np.clip(tint / np.maximum(np.array(mean_t, dtype=np.float32)[None, None, :], 0.15), 0.0, 1.25)
        blended = np.where(nz[:, :, None], np.clip(lifted * rel_detail, 0.0, 1.0), base)
    else:
        blended = np.where(nz[:, :, None], np.clip(base * tint, 0.0, 1.0), base)

    out = base_rgba.copy()
    out[:, :, :3] = np.clip(np.round(blended * 255.0), 0, 255).astype(np.uint8)
    return out


def apply_skintone_lift(
    rgb_01: np.ndarray,
    tint_rgb: tuple[float, float, float],
    alpha: float = 1.0,
) -> np.ndarray:
    """Apply Skyrim Creation Engine's `SkinTone` tint (`0.5` gray = neutral no-op, `1.0` white = fair porcelain lift).

    Balances warm/dark raw diffuse maps (e.g. Erin `[180,124,115]` or Diamond `[118,97,89]`) into fair anime/Skyrim
    porcelain skin (`~[209,189,186]`) while keeping ~45/255 HDR headroom so Helldivers 2 spotlights never clip features.
    """
    t = np.array(tint_rgb, dtype=np.float32).reshape(1, 1, 3) if rgb_01.ndim == 3 else np.array(tint_rgb, dtype=np.float32)
    lift = np.clip((t - 0.50) * 2.0, -1.0, 1.0) * float(np.clip(alpha, 0.0, 1.0))
    target = np.clip(0.90 * np.maximum(t, 0.55), 0.0, 0.92)
    pos = rgb_01 + (target - rgb_01) * (0.58 * np.maximum(lift, 0.0))
    neg = rgb_01 * np.clip(1.0 + 0.70 * np.minimum(lift, 0.0), 0.15, 1.0)
    return np.clip(np.where(lift >= 0.0, pos, neg), 0.0, 1.0)


def sanitize_mat_name(name: str) -> str:
    s = "".join(c.lower() if (c.isalnum() or c == "_") else "_" for c in name)
    while "__" in s:
        s = s.replace("__", "_")
    s = s.strip("_")
    return s[:48] if s else "mat"


class MaterialCompiler:
    """Compiles Skyrim NifShape shaders into Source VMT + VTF pairs inside `materials/models/<model>/`."""

    def __init__(
        self,
        cfg: ProjectConfig,
        vfs: Mo2Vfs,
        model_folder: str,
        cache_dir: Path,
        facetint_path: Path | None = None,
        skin_tone_lift: tuple[tuple[float, float, float], float] | None = None,
        use_erin_skin: bool = False,
    ) -> None:
        self.cfg = cfg
        self.vfs = vfs
        self.model_folder = model_folder.strip("/").replace("\\", "/")
        self.decoder = TextureDecoder(cfg.paths.texconv, cache_dir)
        self.facetint_path = facetint_path
        self.skin_tone_lift = skin_tone_lift
        self.use_erin_skin = use_erin_skin or (cfg.body.preset.lower() == "erin")
        self._facetint_rgba: np.ndarray | None = None
        if facetint_path and facetint_path.is_file() and cfg.materials.bake_facetint:
            try:
                self._facetint_rgba = self.decoder.decode(facetint_path, linear=False)
            except Exception:
                self._facetint_rgba = None
        self._used_names: set[str] = set()

    def _unique_name(self, base: str) -> str:
        stem = sanitize_mat_name(base)
        if stem not in self._used_names:
            self._used_names.add(stem)
            return stem
        i = 2
        while f"{stem}_{i}" in self._used_names:
            i += 1
        out = f"{stem}_{i}"
        self._used_names.add(out)
        return out

    def compile_shape_material(self, shape: NifShape, role_prefix: str) -> CompiledMaterial:
        mat_name = self._unique_name(f"{role_prefix}_{shape.name}")
        diag: list[str] = []
        textures: dict[str, bytes] = {}
        sh = shape.shader
        mcfg = self.cfg.materials

        # 1. Resolve & decode diffuse texture (with Erin skin override for Erin body/hands/feet & eye fallback!)
        raw_diff_rel = sh.diffuse_path
        low_diff_rel = (raw_diff_rel or "").lower()
        erin_root = Path(self.cfg.paths.erin_mod) if self.cfg.paths.erin_mod else Path()
        if self.use_erin_skin and sh.shader_type == 5 and erin_root.is_dir():
            if "femalehands" in low_diff_rel or role_prefix == "body_hands":
                cand_eh = erin_root / "Textures" / "actors" / "Erin" / "femalehands.dds"
                if cand_eh.is_file():
                    raw_diff_rel = str(cand_eh)
                    diag.append("mapped hand skin -> Erin femalehands.dds")
            elif "femalebody" in low_diff_rel or role_prefix in ("body_body", "body_feet"):
                cand_eb = erin_root / "Textures" / "actors" / "Erin" / "femalebody.dds"
                if cand_eb.is_file():
                    raw_diff_rel = str(cand_eb)
                    diag.append("mapped body/foot skin -> Erin femalebody.dds")

        diff_path = self.vfs.resolve(raw_diff_rel) if raw_diff_rel else None
        is_lash_shape = "lash" in shape.name.lower() or "lash" in role_prefix.lower()
        is_eye_shape = (
            ("eye" in shape.name.lower() or sh.shader_type == 16)
            and "brow" not in shape.name.lower()
            and not is_lash_shape
            and "eyebase" not in role_prefix.lower()
            and "eyebase" not in shape.name.lower()
        )
        if diff_path is None and is_eye_shape and self.cfg.head.fallback_eye_dds:
            fb_eye = Path(self.cfg.head.fallback_eye_dds)
            if fb_eye.is_file():
                diff_path = fb_eye
                diag.append(f"eye diffuse missing ({sh.diffuse_path!r}), using fallback eye texture ({fb_eye.name})")
        if diff_path is None:
            diag.append(f"diffuse missing ({sh.diffuse_path!r}), using solid neutral gray")
            diff_rgba = np.full((64, 64, 4), [190, 190, 190, 255], dtype=np.uint8)
        else:
            try:
                diff_rgba = self.decoder.decode(diff_path, linear=False)
            except Exception as exc:
                diag.append(f"diffuse decode failed ({diff_path.name}: {exc}), using gray fallback")
                diff_rgba = np.full((64, 64, 4), [190, 190, 190, 255], dtype=np.uint8)

        diff_rgba = _resize_rgba(diff_rgba, mcfg.max_texture_size)

        # 2. Apply FaceGen facetint onto dynamic head face mesh
        is_face = (
            shape.is_dynamic_head
            and (sh.shader_type in (4, 5) or "head" in shape.name.lower())
            and "hair" not in shape.name.lower()
            and "brow" not in shape.name.lower()
            and "eye" not in shape.name.lower()
        )
        if is_face and self._facetint_rgba is not None:
            diff_rgba = _composite_facetint(diff_rgba, self._facetint_rgba)
            diag.append(f"baked FaceGen facetint ({self.facetint_path.name if self.facetint_path else ''})")

        # 3. Apply HairTintColor (shader_type == 6)
        if mcfg.bake_hair_tint and sh.shader_type == 6:
            ht = self.cfg.head.hair_tint_rgb if (not is_lash_shape and self.cfg.head.hair_tint_rgb) else sh.hair_tint
            if ht is not None:
                tint = np.array(ht, dtype=np.float32)
                rgb = diff_rgba[:, :, :3].astype(np.float32) / 255.0
                if not np.allclose(tint, [1.0, 1.0, 1.0], atol=0.05):
                    rgb = np.clip(rgb * tint[None, None, :], 0.0, 1.0)
                    diff_rgba[:, :, :3] = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
                    diag.append(f"baked hair_tint={tuple(round(float(x), 2) for x in tint)}")

        # 4. Apply SkinTintColor / Creation Engine SkinTone porcelain lift (body / hands / feet match face 1:1!)
        if sh.shader_type == 5 and self.cfg.body.skin_tint_rgb is not None:
            st = np.array(self.cfg.body.skin_tint_rgb, dtype=np.float32)
            rgb = np.clip((diff_rgba[:, :, :3].astype(np.float32) / 255.0) * st[None, None, :], 0.0, 1.0)
            diff_rgba[:, :, :3] = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
        elif sh.shader_type == 5 and not is_face and self.skin_tone_lift is not None:
            st_rgb, st_a = self.skin_tone_lift
            rgb = apply_skintone_lift(diff_rgba[:, :, :3].astype(np.float32) / 255.0, st_rgb, st_a)
            diff_rgba[:, :, :3] = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
            diag.append(f"applied SkinTone porcelain lift {tuple(round(float(x), 2) for x in st_rgb)}")

        # 5. Bake uniform non-white vertex color tint if present
        if mcfg.bake_vertex_colors and sh.has_vertex_colors and shape.colors is not None and len(shape.colors) > 0:
            mean_vc = shape.colors[:, :3].mean(axis=0)
            if not np.allclose(mean_vc, [1.0, 1.0, 1.0], atol=0.08) and float(mean_vc.max()) > 0.05:
                rgb = np.clip((diff_rgba[:, :, :3].astype(np.float32) / 255.0) * mean_vc[None, None, :], 0.0, 1.0)
                diff_rgba[:, :, :3] = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
                diag.append(f"baked vertex color mean={tuple(round(float(x), 2) for x in mean_vc)}")

        # 6. Determine alpha mode cleanly from BOTH NiAlphaProperty AND actual alpha pixels!
        is_brow_shape = ("brow" in role_prefix.lower() or "brow" in shape.name.lower()) and not is_eye_shape
        is_hairline_cap = shape.name.lower() in ("hl", "hairline") or (
            "_hair_" in role_prefix.lower() and shape.name.lower().startswith("hl")
        )

        alpha_ch = diff_rgba[:, :, 3]
        if is_brow_shape and (sh.has_alpha_blend or sh.has_alpha_test) and int(alpha_ch.min()) < 220:
            nz_a = alpha_ch[alpha_ch > 8]
            p90_a = float(np.percentile(nz_a, 90)) if len(nz_a) > 0 else 255.0
            brow_gain = 2.35 if p90_a < 200.0 else 1.35
            diff_rgba[:, :, 3] = np.clip(np.round(alpha_ch.astype(np.float32) * brow_gain), 0, 255).astype(np.uint8)
            alpha_ch = diff_rgba[:, :, 3]

        min_a = int(alpha_ch.min())
        mid_frac = float(((alpha_ch >= 13) & (alpha_ch <= 242)).mean())
        low_frac = float((alpha_ch < 128).mean())

        # HD2 `alphaclip` cannot do continuous translucency: if a Skyrim mesh only sets alpha_blend
        # with uniform/tinted vinyl alpha (zero pixels < 128, e.g. a_min=132..180), switching to
        # `alphaclip` loses PBR/emissive and hides the piece in armory screens without true blending.
        is_special_alpha = is_eye_shape or is_lash_shape or is_brow_shape or is_hairline_cap
        if is_special_alpha or sh.has_alpha_test:
            wants_alpha = (sh.has_alpha_test or sh.has_alpha_blend) and (min_a < 245) and (low_frac > 0.002 or mid_frac > 0.01)
        else:
            wants_alpha = sh.has_alpha_blend and (min_a < 128) and (low_frac > 0.005)
        is_semi_transparent = False
        alpha_ref = mcfg.alpha_test_threshold

        if wants_alpha:
            if is_eye_shape or is_lash_shape:
                diff_rgba[:, :, 3] = np.where(alpha_ch >= 56, 255, 0).astype(np.uint8)
                alpha_ref = 0.22
                is_semi_transparent = True
            elif is_brow_shape:
                alpha_ref = 0.22
                is_semi_transparent = mcfg.semi_transparent_dither
            elif is_hairline_cap:
                alpha_ref = 0.35
                is_semi_transparent = mcfg.semi_transparent_dither
            else:
                if sh.has_alpha_test:
                    alpha_ref = max(0.08, min(0.85, sh.alpha_threshold / 255.0))
                if sh.has_alpha_blend and (not sh.has_alpha_test or mid_frac > 0.12 or sh.alpha_threshold <= 20 or sh.alpha_threshold >= 240):
                    is_semi_transparent = mcfg.semi_transparent_dither
        else:
            diff_rgba[:, :, 3] = 255

        # 6B. Composite merged coplanar decal / emissive overlays (deduplicated from Z-fighting shells!)
        merged_glow_mask: np.ndarray | None = None
        merged_emissive_rgb: tuple[float, float, float] | None = None
        merged_emissive_mult: float = 0.0
        if (not is_eye_shape) and (not wants_alpha) and sh.emissive_overlays:
            dh, dw = diff_rgba.shape[:2]
            for ov in sh.emissive_overlays:
                ov_diff_rel = ov.get("diffuse_path") or ""
                ov_glow_rel = ov.get("glow_path") or ""
                ov_is_glow = bool(ov.get("is_glow_pass", False))
                ov_has_at = bool(ov.get("has_alpha_test", False))
                ov_em_col = tuple(float(c) for c in ov.get("emissive_color", (0.0, 0.0, 0.0)))
                ov_em_mult = float(ov.get("emissive_mult", 0.0))

                ov_diff_rgba: np.ndarray | None = None
                if ov_diff_rel:
                    ov_dp = self.vfs.resolve(ov_diff_rel)
                    if ov_dp is not None:
                        try:
                            ov_diff_rgba = self.decoder.decode(ov_dp, linear=False)
                            if ov_diff_rgba.shape[0] != dh or ov_diff_rgba.shape[1] != dw:
                                ov_diff_rgba = np.array(
                                    Image.fromarray(ov_diff_rgba, mode="RGBA").resize((dw, dh), Image.Resampling.LANCZOS),
                                    dtype=np.uint8,
                                )
                        except Exception:
                            ov_diff_rgba = None

                ov_glow_rgba: np.ndarray | None = None
                if ov_glow_rel and ov_glow_rel.lower() != ov_diff_rel.lower():
                    ov_gp = self.vfs.resolve(ov_glow_rel)
                    if ov_gp is not None:
                        try:
                            ov_glow_rgba = self.decoder.decode(ov_gp, linear=False)
                            if ov_glow_rgba.shape[0] != dh or ov_glow_rgba.shape[1] != dw:
                                ov_glow_rgba = np.array(
                                    Image.fromarray(ov_glow_rgba, mode="RGBA").resize((dw, dh), Image.Resampling.LANCZOS),
                                    dtype=np.uint8,
                                )
                        except Exception:
                            ov_glow_rgba = None

                if ov_diff_rgba is None and ov_glow_rgba is None:
                    continue

                # Determine sparse mask (alpha for diffuse decals/glow overlays; luminance for dedicated glow maps)
                ov_a = (ov_diff_rgba[:, :, 3].astype(np.float32) / 255.0) if ov_diff_rgba is not None else np.zeros((dh, dw), dtype=np.float32)
                if ov_glow_rgba is not None:
                    ov_glum = (
                        0.299 * ov_glow_rgba[:, :, 0].astype(np.float32)
                        + 0.587 * ov_glow_rgba[:, :, 1].astype(np.float32)
                        + 0.114 * ov_glow_rgba[:, :, 2].astype(np.float32)
                    ) / 255.0
                    mask = np.maximum(ov_glum, ov_a) if (ov_a > 0.25).mean() < 0.30 else ov_glum
                else:
                    mask = ov_a

                cov = float((mask > 0.25).mean())
                if cov <= 1e-5 or cov > 0.35:
                    # Skip empty or full-frame noise/gradient masks that would wash out the base texture
                    continue

                # Composite sparse decal/glow RGB onto base diffuse so lettering & neon accents stay crisp
                if ov_diff_rgba is not None:
                    ov_rgb = ov_diff_rgba[:, :, :3].astype(np.float32) / 255.0
                    base_rgb = diff_rgba[:, :, :3].astype(np.float32) / 255.0
                    blend_m = np.clip(ov_a if ov_has_at else mask, 0.0, 1.0)[:, :, None]
                    comp_rgb = base_rgb * (1.0 - blend_m) + ov_rgb * blend_m
                    diff_rgba[:, :, :3] = np.clip(np.round(comp_rgb * 255.0), 0, 255).astype(np.uint8)
                    diag.append(f"composited coplanar overlay {ov.get('name', '')} (cov={cov * 100:.2f}%)")

                # Accumulate emissive mask for genuine glow passes (skip subtle white mask passes if colored glow exists)
                is_colored_glow = (max(ov_em_col) - min(ov_em_col)) > 0.10
                if ov_is_glow and ov_em_mult > 0.25 and max(ov_em_col) > 0.15 and (is_colored_glow or ov_em_mult >= 1.5 or ov_glow_rgba is not None):
                    if merged_glow_mask is None:
                        merged_glow_mask = mask.copy()
                    else:
                        merged_glow_mask = np.maximum(merged_glow_mask, mask)
                    if ov_em_mult >= merged_emissive_mult:
                        merged_emissive_mult = ov_em_mult
                        if ov_diff_rgba is not None and np.any(mask > 0.25):
                            glow_px = ov_diff_rgba[mask > 0.25, :3].astype(np.float32).mean(axis=0) / 255.0
                            tinted = glow_px * np.array(ov_em_col, dtype=np.float32)
                        else:
                            tinted = np.array(ov_em_col, dtype=np.float32)
                        pk = float(tinted.max())
                        if pk > 1e-4:
                            tinted /= pk
                            merged_emissive_rgb = (float(tinted[0]), float(tinted[1]), float(tinted[2]))

        # Preview average color (weighted by visible pixels)
        vis = diff_rgba[:, :, 3] > 32
        if np.any(vis):
            pcol = tuple(int(x) for x in diff_rgba[vis, :3].mean(axis=0))
        else:
            pcol = (180, 180, 180)

        # Pack diffuse VTF
        diff_stem = f"{mat_name}_d"
        textures[diff_stem] = encode_vtf_rgba8888(diff_rgba)

        # 7. Tangent-space normal map (skip _msn on anime Erin faces so shading uses clean smooth vertex normals!)
        bump_stem: str | None = None
        norm_rel = sh.normal_path
        is_msn = sh.is_model_space_normal or ("_msn." in norm_rel.lower())
        is_anime_erin_face = is_face and (
            "erin" in shape.name.lower()
            or "erin" in (norm_rel or "").lower()
            or "erin" in (sh.diffuse_path or "").lower()
            or self.use_erin_skin
        )
        if mcfg.include_normal_maps and norm_rel and not is_msn and not (is_lash_shape or is_eye_shape):
            norm_path = self.vfs.resolve(norm_rel)
            if norm_path is not None:
                try:
                    norm_rgba = self.decoder.decode(norm_path, linear=True)
                    norm_rgba = _resize_rgba(norm_rgba, mcfg.max_texture_size)
                    norm_clean, rej = _prepare_tangent_normal(norm_rgba, flip_green=mcfg.flip_normal_green)
                    if norm_clean is not None:
                        bump_stem = f"{mat_name}_n"
                        textures[bump_stem] = encode_vtf_rgba8888(norm_clean)
                    elif rej:
                        diag.append(f"normal skipped ({norm_path.name}): {rej}")
                except Exception as exc:
                    diag.append(f"normal decode failed ({norm_path.name}: {exc})")
        elif is_msn and is_face and not is_anime_erin_face and mcfg.include_normal_maps and mcfg.convert_msn_to_tsn and norm_rel:
            norm_path = self.vfs.resolve(norm_rel)
            if norm_path is not None:
                try:
                    msn_rgba = self.decoder.decode(norm_path, linear=True)
                    tsn_rgba = _convert_face_msn_to_highpass_tsn(
                        msn_rgba, shape, target_size=min(mcfg.max_texture_size, 1024), flip_green=mcfg.flip_normal_green
                    )
                    if tsn_rgba is not None:
                        norm_clean, rej = _prepare_tangent_normal(tsn_rgba, flip_green=False)
                        if norm_clean is not None:
                            bump_stem = f"{mat_name}_n"
                            textures[bump_stem] = encode_vtf_rgba8888(norm_clean)
                            diag.append(f"baked high-pass tangent normal from {norm_path.name}")
                        elif rej:
                            diag.append(f"converted face TSN skipped: {rej}")
                except Exception as exc:
                    diag.append(f"MSN->TSN conversion skipped ({norm_path.name}: {exc})")
        elif is_msn:
            diag.append(f"skipped model-space normal ({Path(norm_rel).name if norm_rel else 'MSN'}) for smooth anime/skin shading")

        # 8. Optional glow / emissive map (_g.dds), uniform emissive tubes, or merged coplanar glow accents!
        glow_stem: str | None = None
        use_uniform_selfillum = False
        emissive_color_out: tuple[float, float, float] | None = None
        emissive_intensity_out: float = 0.0
        low_glow = (sh.glow_or_sk_path or "").lower()
        if (
            not is_eye_shape
            and not wants_alpha
            and sh.emissive_mult > 0.25
            and sh.glow_or_sk_path
            and not any(k in low_glow for k in ("_sk.", "envmask", "environmentmask", "cubemap"))
        ):
            glow_path = self.vfs.resolve(sh.glow_or_sk_path)
            if glow_path is not None:
                try:
                    glow_rgba = self.decoder.decode(glow_path, linear=False)
                    glow_rgba = _resize_rgba(glow_rgba, min(mcfg.max_texture_size, 1024))
                    if float(glow_rgba[:, :, :3].max()) > 20:
                        glow_stem = f"{mat_name}_g"
                        textures[glow_stem] = encode_vtf_rgba8888(glow_rgba)
                        ec = np.array(sh.emissive_color, dtype=np.float32)
                        if float(ec.max()) <= 0.05:
                            nz_g = glow_rgba[:, :, :3].max(axis=2) > 20
                            ec = (glow_rgba[nz_g, :3].astype(np.float32).mean(axis=0) / 255.0) if np.any(nz_g) else np.ones(3, dtype=np.float32)
                        pk = float(ec.max())
                        if pk > 1e-4:
                            ec /= pk
                        emissive_color_out = (float(ec[0]), float(ec[1]), float(ec[2]))
                        emissive_intensity_out = float(np.clip(sh.emissive_mult * 8.0, 5.0, 14.0))
                except Exception:
                    pass
        elif (
            not is_eye_shape
            and not wants_alpha
            and sh.emissive_mult > 0.25
            and max(sh.emissive_color) > 0.15
            and not sh.glow_or_sk_path
        ):
            # Whole-surface glowing tube/neon core (e.g. EvilFall `*.l` using `Light B.dds` + emissive_color)
            use_uniform_selfillum = True
            diff_rgb_01 = np.array(pcol, dtype=np.float32) / 255.0
            em_vec = np.array(sh.emissive_color, dtype=np.float32)
            tinted = diff_rgb_01 * em_vec if float(diff_rgb_01.max()) > 0.08 else em_vec
            pk = float(tinted.max())
            if pk > 1e-4:
                tinted /= pk
            emissive_color_out = (float(tinted[0]), float(tinted[1]), float(tinted[2]))
            emissive_intensity_out = float(np.clip(sh.emissive_mult * 10.0, 6.0, 16.0))
            diag.append(
                f"uniform HD2 emissive enabled color={tuple(round(c, 2) for c in emissive_color_out)} "
                f"intensity={emissive_intensity_out:.1f}"
            )
        elif merged_glow_mask is not None and not wants_alpha and not is_eye_shape:
            # Sparse emissive accents merged from coplanar glow overlay shell (e.g. `.mg` / `.g`)
            g_u8 = np.clip(np.round(merged_glow_mask * 255.0), 0, 255).astype(np.uint8)
            g_rgba = np.stack([g_u8, g_u8, g_u8, np.full_like(g_u8, 255)], axis=-1)
            g_rgba = _resize_rgba(g_rgba, min(mcfg.max_texture_size, 1024))
            glow_stem = f"{mat_name}_g"
            textures[glow_stem] = encode_vtf_rgba8888(g_rgba)
            emissive_color_out = merged_emissive_rgb or (0.2, 0.85, 1.0)
            emissive_intensity_out = float(np.clip(max(merged_emissive_mult, 2.0) * 2.5, 6.0, 12.0))
            diag.append(
                f"merged overlay HD2 emissive enabled color={tuple(round(c, 2) for c in emissive_color_out)} "
                f"intensity={emissive_intensity_out:.1f}"
            )

        # 9. Build VMT text tailored to HD2ModManager's SourceMaterialConverter & VmtDocument!
        base_vtf_ref = f"models/{self.model_folder}/{diff_stem}"
        lines = [
            '"VertexLitGeneric"',
            "{",
            f'    "$basetexture" "{base_vtf_ref}"',
        ]
        if bump_stem is not None:
            lines.append(f'    "$bumpmap" "models/{self.model_folder}/{bump_stem}"')
        if wants_alpha:
            lines.append('    "$alphatest" "1"')
            lines.append(f'    "$alphatestreference" "{alpha_ref:.3f}"')
            if is_semi_transparent:
                lines.append('    "$allowalphatocoverage" "1"')
            lines.append('    "$nocull" "1"')
        elif sh.is_double_sided:
            lines.append('    "$nocull" "1"')
        if glow_stem is not None:
            lines.append('    "$selfillum" "1"')
            lines.append(f'    "$selfillummask" "models/{self.model_folder}/{glow_stem}"')
        elif use_uniform_selfillum:
            lines.append('    "$selfillum" "1"')
        lines.append("}")
        vmt_text = "\n".join(lines) + "\n"

        return CompiledMaterial(
            name=mat_name,
            vmt_text=vmt_text,
            textures=textures,
            diagnostics=diag,
            preview_color=pcol,
            diffuse_rgba=diff_rgba,
            emissive_color=emissive_color_out,
            emissive_intensity=emissive_intensity_out,
        )


# Stingray HD2 `advanced` Material shader variable IDs (verified against HD2ModManager Hd2MaterialAsset.cs)
_HD2_VAR_EMISSIVE_INTENSITY = 0x02F6DC5B
_HD2_VAR_EMISSIVE_COLOR = 0xC985395A


def patch_hd2_material_emissive(
    toc_data: bytes,
    emissive_color: tuple[float, float, float],
    emissive_intensity: float,
) -> tuple[bytes, bool]:
    """Patch `EmissiveColor` (`0xc985395a`, float3) and `EmissiveIntensity` (`0x02f6dc5b`, float1)
    in-place inside a compiled HD2 Stingray `advanced` Material TOC binary.

    Returns `(updated_bytes, patched)`. Non-advanced materials (e.g. `alphaclip` lacking these
    shader variables) are returned unmodified with `patched=False`.
    """
    if len(toc_data) < 136 or emissive_intensity <= 0.0:
        return toc_data, False
    t_cnt = struct.unpack_from("<I", toc_data, 64)[0]
    v_cnt = struct.unpack_from("<I", toc_data, 104)[0]
    if t_cnt > 64 or v_cnt == 0 or v_cnt > 256:
        return toc_data, False
    var_table_start = 136 + 12 * t_cnt
    value_area_start = var_table_start + 20 * v_cnt
    if value_area_start > len(toc_data):
        return toc_data, False

    buf = bytearray(toc_data)
    wrote_int = False
    wrote_col = False
    for i in range(v_cnt):
        cls, _elems, vid, off, _stride = struct.unpack_from("<5I", buf, var_table_start + 20 * i)
        if vid == _HD2_VAR_EMISSIVE_INTENSITY and value_area_start + off + 4 <= len(buf):
            struct.pack_into("<f", buf, value_area_start + off, float(emissive_intensity))
            wrote_int = True
        elif vid == _HD2_VAR_EMISSIVE_COLOR and cls >= 2 and value_area_start + off + 12 <= len(buf):
            struct.pack_into(
                "<3f",
                buf,
                value_area_start + off,
                float(emissive_color[0]),
                float(emissive_color[1]),
                float(emissive_color[2]),
            )
            wrote_col = True

    if wrote_int:
        return bytes(buf), True
    return toc_data, False
