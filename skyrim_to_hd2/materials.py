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

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import hashlib
import math
import os
from pathlib import Path
import struct
import subprocess
import threading
import numpy as np
from PIL import Image, ImageFilter

try:
    import imagecodecs as _imagecodecs  # type: ignore
except ImportError:
    _imagecodecs = None

from .config import MaterialConfig, ProjectConfig
from .material_presets import (
    MaterialPreset,
    get_outfit_material_profile,
    liltoon_profile_to_shader_params,
    resolve_effective_material_preset,
    resolve_effective_param_overrides,
)
from .mo2 import Mo2Vfs
from .native_shader_mat import (
    EmissiveAnimParams,
    LatexShaderParams,
    load_carrier_material,
    load_opaque_emissive_carrier,
    patch_carrier_toc_and_gpu,
    patch_opaque_emissive_carrier_toc_and_gpu,
)
from .nif_reader import NifShape, NifShader, _compute_vertex_normals

# DXGI formats carrying explicit sRGB transfer function (preserve stored sRGB bytes when linear=False)
_SRGB_DXGI_FORMATS: frozenset[int] = frozenset({29, 72, 75, 78, 91, 93, 99})

# In-game verified (Helldivers 2 Ship + Armory, EvilFall Re EFR_MainSuit.t__sheer 2026-12-06)
# dark carbon-black semi-transparent latex reference sample (retains depth under bright lighting).
BLACK_TRANSLUCENT_LATEX_SAMPLE: dict[str, object] = {
    "name": "black_translucent_latex",
    "albedo_rgba": (3, 4, 5, 255),
    "rmo_rgba": (26, 0, 255, 0),
    "normal_rgba": (128, 128, 255, 255),
    "emissive_rgba": (0, 0, 0, 255),
    "alpha_scale": 1.42,
    "alpha_min_u8": 128,
    "alpha_max_u8": 232,
    "alpha_default_u8": 217,
    "shader_params": LatexShaderParams(
        base_alpha_scale=1.0,
        edge_alpha=0.94,
        fresnel_power=2.6,
        fresnel_strength=1.0,
        specular_boost=0.90,
        specular_preserve=0.82,
        clearcoat_roughness=0.10,
        rim_boost=0.03,
        rim_power=3.2,
        double_sided=True,
        use_prereq_queues=True,
    ),
}


def _pow2_fit(w: int, h: int, max_size: int) -> tuple[int, int]:
    """Fit (w, h) to power-of-two dimensions <= max_size (required by VTF)."""
    cap = max(64, int(max_size))
    if cap & (cap - 1):
        p = 1
        while (p << 1) <= cap:
            p <<= 1
        cap = p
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
class _DiffuseStage:
    """Output of stages 1-5 (diffuse decode + facetint + all tints)."""

    diff_rgba: np.ndarray | None = None
    diff_path: Path | None = None
    is_eye_shape: bool = False
    is_lash_shape: bool = False
    is_face: bool = False
    skin_tint_key: object = None
    hair_tint_key: object = None
    vc_tint_key: object = None
    diag: list[str] = field(default_factory=list)


@dataclass
class _AlphaStage:
    """Output of stage 6 (alpha mode resolution)."""

    diff_rgba: np.ndarray | None = None
    orig_alpha_u8: np.ndarray | None = None
    is_brow_shape: bool = False
    is_hairline_cap: bool = False
    is_special_alpha: bool = False
    wants_alpha: bool = False
    is_semi_transparent: bool = False
    alpha_ref: float = 0.5
    low_frac: float = 0.0
    samp_min_a: int = 255
    samp_p50_a: float = 255.0
    samp_rgb_mean: tuple[float, float, float] | None = None
    samp_rgb_std: float = 255.0
    diag: list[str] = field(default_factory=list)


@dataclass
class _OverlayStage:
    """Output of stage 6B (coplanar decal / emissive overlay compositing)."""

    diff_rgba: np.ndarray | None = None
    merged_glow_mask: np.ndarray | None = None
    merged_emissive_rgb: tuple[float, float, float] | None = None
    merged_emissive_mult: float = 0.0
    diag: list[str] = field(default_factory=list)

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
    translucent_spec: dict[str, object] | None = field(default=None, repr=False)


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


def _read_uncompressed_dds_rgba(path: Path) -> np.ndarray | None:
    """Fast-path zero-PIL reader for uncompressed R8G8B8A8 DDS (DXGI 28/29 or standard 32bpp RGBA)."""
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if len(raw) < 128 or raw[:4] != b"DDS ":
        return None
    h, w = struct.unpack_from("<II", raw, 12)
    fourcc = raw[84:88]
    if fourcc == b"DX10":
        if len(raw) < 148:
            return None
        dxgi = struct.unpack_from("<I", raw, 128)[0]
        if dxgi not in (28, 29):
            return None
        off = 148
    else:
        pf_flags, _fcc, bpp, r_m, g_m, b_m, a_m = struct.unpack_from("<I4s5I", raw, 80)
        # DDPF_RGB (0x40) | DDPF_ALPHAPIXELS (0x1)
        if not (pf_flags & 0x40) or bpp != 32 or (r_m, g_m, b_m, a_m) != (0xFF, 0xFF00, 0xFF0000, 0xFF000000):
            return None
        off = 128
    need = h * w * 4
    if h <= 0 or w <= 0 or len(raw) < off + need:
        return None
    return np.frombuffer(raw, dtype=np.uint8, count=need, offset=off).reshape(h, w, 4).copy()


def _decode_dds_imagecodecs(path: Path) -> np.ndarray | None:
    """In-memory DDS decoder via imagecodecs (bcdec), returning uint8 (H, W, 4) RGBA or None on fallback."""
    if _imagecodecs is None or not hasattr(_imagecodecs, "dds_decode"):
        return None
    try:
        arr = _imagecodecs.dds_decode(path.read_bytes())
    except Exception:
        return None
    if arr is None or arr.dtype != np.uint8:
        return None
    if arr.ndim == 4 and arr.shape[0] >= 1:
        arr = arr[0]
    if arr.ndim == 2:
        # 1-channel formats such as BC4U -> expand grayscale to (R, R, R, 255) matching texconv
        alpha = np.full(arr.shape, 255, dtype=np.uint8)
        return np.stack([arr, arr, arr, alpha], axis=2)
    if arr.ndim == 3:
        ch = arr.shape[2]
        if ch == 4:
            return np.array(arr, dtype=np.uint8, copy=True)
        if ch == 3:
            alpha = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
            return np.concatenate([arr, alpha], axis=2)
        if ch == 2:
            # 2-channel BC5/ATI2 -> (R, G, 0, 255); downstream _prepare_tangent_normal reconstructs Z
            zeros = np.zeros(arr.shape[:2] + (1,), dtype=np.uint8)
            alpha = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
            return np.concatenate([arr, zeros, alpha], axis=2)
    return None


class TextureDecoder:
    """Decodes Skyrim DDS textures (including BC7/BC5/DX10) to RGBA8 numpy arrays via imagecodecs / texconv.exe."""

    def __init__(self, texconv_exe: str | Path, cache_dir: Path) -> None:
        self.texconv = Path(texconv_exe)
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem_cache: dict[tuple[str, bool], np.ndarray] = {}
        self._mem_lock = threading.Lock()
        self._key_locks: dict[tuple[str, bool], threading.Lock] = {}

    def _get_key_lock(self, key: tuple[str, bool]) -> threading.Lock:
        with self._mem_lock:
            lk = self._key_locks.get(key)
            if lk is None:
                lk = threading.Lock()
                self._key_locks[key] = lk
            return lk

    def decode(self, path: Path, linear: bool = False) -> np.ndarray:
        key = (str(path.resolve()).lower(), linear)
        with self._mem_lock:
            cached = self._mem_cache.get(key)
        if cached is not None:
            return cached.copy()

        with self._get_key_lock(key):
            with self._mem_lock:
                cached = self._mem_cache.get(key)
            if cached is not None:
                return cached.copy()

            ext = path.suffix.lower()
            if ext in (".png", ".tga", ".bmp", ".jpg", ".jpeg", ".webp"):
                img = Image.open(path).convert("RGBA")
                arr = np.array(img, dtype=np.uint8)
                with self._mem_lock:
                    self._mem_cache[key] = arr
                return arr.copy()

            # Fast-path uncompressed RGBA8 DDS and in-memory BC1-BC7 decoding without spawning texconv
            if ext == ".dds":
                arr_raw = _read_uncompressed_dds_rgba(path)
                if arr_raw is not None:
                    with self._mem_lock:
                        self._mem_cache[key] = arr_raw
                    return arr_raw.copy()
                if not (linear and _is_dds_srgb_dxgi(path)):
                    arr_ic = _decode_dds_imagecodecs(path)
                    if arr_ic is not None:
                        with self._mem_lock:
                            self._mem_cache[key] = arr_ic
                        return arr_ic.copy()

            # DDS: use texconv.exe for bulletproof BC7/BC5/DX10/sRGB support!
            # Output uncompressed DX10 RGBA8 DDS (zero zlib compression & zero PIL decode overhead!)
            if self.texconv.is_file():
                is_srgb_dds = (not linear) and _is_dds_srgb_dxgi(path)
                digest = hashlib.sha1(f"{path.resolve()}|{path.stat().st_mtime_ns}|{linear}|{is_srgb_dds}".encode()).hexdigest()[:16]
                sub = self.cache_dir / digest
                sub.mkdir(parents=True, exist_ok=True)
                out_dds = sub / (path.stem + ".dds")
                out_png = sub / (path.stem + ".png")
                if not out_dds.is_file() and not out_png.is_file():
                    fmt = "R8G8B8A8_UNORM_SRGB" if is_srgb_dds else "R8G8B8A8_UNORM"
                    cmd = [
                        str(self.texconv),
                        "-nologo",
                        "-y",
                        "-m", "1",
                        "-dx10",
                        "-ft", "dds",
                        "-f", fmt,
                        "-o", str(sub),
                        str(path),
                    ]
                    proc = subprocess.run(cmd, capture_output=True, text=True)
                    if proc.returncode != 0 or not out_dds.is_file():
                        # Fallback to PNG without -f override in case of exotic format
                        cmd2 = [str(self.texconv), "-nologo", "-y", "-ft", "png", "-o", str(sub), str(path)]
                        subprocess.run(cmd2, capture_output=True, text=True)
                if out_dds.is_file():
                    arr = _read_uncompressed_dds_rgba(out_dds)
                    if arr is not None:
                        with self._mem_lock:
                            self._mem_cache[key] = arr
                        return arr.copy()
                if out_png.is_file():
                    img = Image.open(out_png).convert("RGBA")
                    arr = np.array(img, dtype=np.uint8)
                    with self._mem_lock:
                        self._mem_cache[key] = arr
                    return arr.copy()

            # Fallback: Pillow native DDS reader (works for DXT1/DXT3/DXT5/uncompressed)
            img = Image.open(path).convert("RGBA")
            arr = np.array(img, dtype=np.uint8)
            with self._mem_lock:
                self._mem_cache[key] = arr
            return arr.copy()

    def predecode_batch(self, items: list[tuple[Path, bool]], max_workers: int | None = None) -> None:
        """Decode unique `(path, linear)` textures concurrently using `texconv.exe`."""
        uniq: dict[tuple[str, bool], tuple[Path, bool]] = {}
        for p, lin in items:
            if not p or not p.is_file():
                continue
            k = (str(p.resolve()).lower(), lin)
            with self._mem_lock:
                if k in self._mem_cache:
                    continue
            uniq.setdefault(k, (p, lin))
        if len(uniq) <= 1:
            for p, lin in uniq.values():
                try:
                    self.decode(p, linear=lin)
                except Exception:
                    pass
            return
        workers = max_workers or min(8, os.cpu_count() or 4, len(uniq))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(self.decode, p, lin) for p, lin in uniq.values()]
            for f in futs:
                try:
                    f.result()
                except Exception:
                    pass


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


def _build_hex_micro_weave_textures(size: int = 1024, cols: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize seamless `(diffuse_rgba, tangent_normal_rgba)` dark tactical carbon-hexagonal
    micro-weave textures for uniform featureless sheer-bodysuit islands (e.g. `EFR_MainSuit.t__sheer`),
    giving crisp visible dark tech-mesh relief on HD2 `advanced` PBR with zero invisibility."""
    # Exact seamless regular pointy-top hexagonal tiling:
    # horizontal center pitch = 1.0, double-row vertical pitch = sqrt(3).
    sqrt3 = math.sqrt(3.0)
    rows = max(4, int(round(cols / sqrt3)))
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    hx = xx * float(cols)
    hy = yy * float(rows) * sqrt3

    # Nearest hex center in sub-grid A: (i, j * sqrt(3))
    ax = np.round(hx)
    ay = np.round(hy / sqrt3) * sqrt3
    dx1 = hx - ax
    dy1 = hy - ay
    d1_sq = dx1 * dx1 + dy1 * dy1

    # Nearest hex center in sub-grid B: (i + 0.5, (j + 0.5) * sqrt(3))
    bx = np.floor(hx) + 0.5
    by = (np.floor(hy / sqrt3) + 0.5) * sqrt3
    dx2 = hx - bx
    dy2 = hy - by
    d2_sq = dx2 * dx2 + dy2 * dy2

    use_a = d1_sq <= d2_sq
    rx = np.where(use_a, dx1, dx2)
    ry = np.where(use_a, dy1, dy2)

    # Exact Euclidean perpendicular distance to ALL 6 regular hexagon walls (inradius = 0.5):
    # vertical walls |rx| = 0.5 AND all four 60-degree diagonal walls 0.5*|rx| + (sqrt(3)/2)*|ry| = 0.5.
    arx = np.abs(rx)
    ary = np.abs(ry)
    hex_r = np.maximum(arx, 0.5 * arx + (0.5 * sqrt3) * ary)
    wall_d = np.maximum(0.5 - hex_r, 0.0)

    # Smoothstep anti-aliased fine hexagonal wall mask (1.0 on wall, 0.0 in cell interior)
    t = np.clip((0.085 - wall_d) / 0.045, 0.0, 1.0)
    line_w = t * t * (3.0 - 2.0 * t)

    # Sleek dark charcoal-black spandex with refined subtle cool-slate hexagonal ridges
    diff = np.empty((size, size, 4), dtype=np.uint8)
    base_r = 18.0 + 12.0 * line_w
    base_g = 20.0 + 18.0 * line_w
    base_b = 23.0 + 22.0 * line_w
    diff[:, :, 0] = np.clip(np.round(base_r), 0, 255).astype(np.uint8)
    diff[:, :, 1] = np.clip(np.round(base_g), 0, 255).astype(np.uint8)
    diff[:, :, 2] = np.clip(np.round(base_b), 0, 255).astype(np.uint8)
    diff[:, :, 3] = 255

    # Smooth embossed tangent-space normal from heightfield `line_w`
    gx = (np.roll(line_w, -1, axis=1) - np.roll(line_w, 1, axis=1)) * 0.5
    gy = (np.roll(line_w, -1, axis=0) - np.roll(line_w, 1, axis=0)) * 0.5
    strength = 0.95
    nx = -gx * strength
    ny = -gy * strength
    nz = np.ones_like(nx)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm = np.empty((size, size, 4), dtype=np.uint8)
    nrm[:, :, 0] = np.clip(np.round((nx * inv_l * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    nrm[:, :, 1] = np.clip(np.round((ny * inv_l * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    nrm[:, :, 2] = np.clip(np.round((nz * inv_l * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    nrm[:, :, 3] = 255
    return diff, nrm


def _dilate_visible_rgb(rgb: np.ndarray, vis_mask: np.ndarray, passes: int = 3) -> np.ndarray:
    """Flood visible RGB colors outward into transparent pixels so BC7/mips never bleed black halos."""
    out = rgb.copy()
    if not np.any(vis_mask):
        out[:] = 240
        return out
    fallback = np.clip(np.round(out[vis_mask].astype(np.float32).mean(axis=0)), 140, 255).astype(np.uint8)
    cur_m = vis_mask.copy()
    for _ in range(passes):
        dil_rgb = out.copy()
        dil_m = cur_m.copy()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sm = np.roll(cur_m, (dy, dx), axis=(0, 1))
            sr = np.roll(out, (dy, dx), axis=(0, 1))
            fill = (~dil_m) & sm
            if np.any(fill):
                dil_rgb[fill] = sr[fill]
                dil_m[fill] = True
        out = dil_rgb
        cur_m = dil_m
    out[~cur_m] = fallback
    return out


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
        decoder: TextureDecoder | None = None,
    ) -> None:
        self.cfg = cfg
        self.vfs = vfs
        self.model_folder = model_folder.strip("/").replace("\\", "/")
        self.decoder = decoder or TextureDecoder(cfg.paths.texconv, cache_dir)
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
        self._resize_cache: dict[tuple[str, bool, int], np.ndarray] = {}
        self._normal_cache: dict[tuple[str, int, bool], tuple[np.ndarray | None, str | None]] = {}
        self._compiled_cache: dict[tuple[object, ...], CompiledMaterial] = {}

    def predecode_shapes(self, shapes: list[NifShape]) -> None:
        """Decode all unique diffuse/normal/glow/overlay DDS textures concurrently."""
        items: list[tuple[Path, bool]] = []
        mcfg = self.cfg.materials
        for s in shapes:
            sh = s.shader
            for rel, lin in (
                (sh.diffuse_path, False),
                (sh.normal_path, True) if mcfg.include_normal_maps else ("", True),
                (sh.glow_or_sk_path, False),
            ):
                if rel:
                    rp = self.vfs.resolve(rel)
                    if rp is not None:
                        items.append((rp, lin))
            for ov in sh.emissive_overlays:
                for rel in (ov.get("diffuse_path") or "", ov.get("glow_path") or ""):
                    if rel:
                        rp = self.vfs.resolve(rel)
                        if rp is not None:
                            items.append((rp, False))
        if items:
            self.decoder.predecode_batch(items)

    def _decode_resized(self, path: Path, linear: bool, max_size: int) -> np.ndarray:
        ck = (str(path.resolve()).lower(), linear, int(max_size))
        cached = self._resize_cache.get(ck)
        if cached is not None:
            return cached.copy()
        arr = self.decoder.decode(path, linear=linear)
        res = _resize_rgba(arr, max_size)
        self._resize_cache[ck] = res
        return res.copy()

    def _get_prepared_normal(self, norm_path: Path, max_size: int, flip_green: bool) -> tuple[np.ndarray | None, str | None]:
        nk = (str(norm_path.resolve()).lower(), int(max_size), bool(flip_green))
        if nk in self._normal_cache:
            nc, rej = self._normal_cache[nk]
            return (nc.copy() if nc is not None else None), rej
        norm_rgba = self._decode_resized(norm_path, linear=True, max_size=max_size)
        norm_clean, rej = _prepare_tangent_normal(norm_rgba, flip_green=flip_green)
        self._normal_cache[nk] = (norm_clean, rej)
        return (norm_clean.copy() if norm_clean is not None else None), rej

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

    def _resolve_diffuse_and_tints(self, shape: NifShape, role_prefix: str, sh: NifShader) -> _DiffuseStage:
        """Stages 1-5: resolve and decode the diffuse map, then bake facetint and every tint into it."""
        mcfg = self.cfg.materials
        stage = _DiffuseStage()
        diag = stage.diag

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
                diff_rgba = self._decode_resized(diff_path, linear=False, max_size=mcfg.max_texture_size)
            except Exception as exc:
                diag.append(f"diffuse decode failed ({diff_path.name}: {exc}), using gray fallback")
                diff_rgba = np.full((64, 64, 4), [190, 190, 190, 255], dtype=np.uint8)

        # 2. Apply FaceGen facetint onto dynamic head face mesh
        is_face = (
            shape.is_dynamic_head
            and (sh.shader_type in (4, 5) or "head" in shape.name.lower())
            and "hair" not in shape.name.lower()
            and "brow" not in shape.name.lower()
            and "eye" not in shape.name.lower()
        )
        skin_tint_key: object = None
        hair_tint_key: object = None
        vc_tint_key: object = None
        if is_face and self._facetint_rgba is not None:
            diff_rgba = _composite_facetint(diff_rgba, self._facetint_rgba)
            diag.append(f"baked FaceGen facetint ({self.facetint_path.name if self.facetint_path else ''})")

        # 3. Apply HairTintColor (shader_type == 6)
        if mcfg.bake_hair_tint and sh.shader_type == 6:
            ht = self.cfg.head.hair_tint_rgb if (not is_lash_shape and self.cfg.head.hair_tint_rgb) else sh.hair_tint
            if ht is not None:
                tint = np.array(ht, dtype=np.float32)
                if not np.allclose(tint, [1.0, 1.0, 1.0], atol=0.05):
                    hair_tint_key = tuple(round(float(x), 3) for x in tint)
                    rgb = diff_rgba[:, :, :3].astype(np.float32) / 255.0
                    rgb = np.clip(rgb * tint[None, None, :], 0.0, 1.0)
                    diff_rgba[:, :, :3] = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
                    diag.append(f"baked hair_tint={tuple(round(float(x), 2) for x in tint)}")

        # 4. Apply SkinTintColor / Creation Engine SkinTone porcelain lift (body / hands / feet match face 1:1!)
        if sh.shader_type == 5 and self.cfg.body.skin_tint_rgb is not None:
            st = np.array(self.cfg.body.skin_tint_rgb, dtype=np.float32)
            skin_tint_key = ("rgb", tuple(round(float(x), 3) for x in st))
            rgb = np.clip((diff_rgba[:, :, :3].astype(np.float32) / 255.0) * st[None, None, :], 0.0, 1.0)
            diff_rgba[:, :, :3] = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
        elif sh.shader_type == 5 and not is_face and self.skin_tone_lift is not None:
            st_rgb, st_a = self.skin_tone_lift
            skin_tint_key = ("lift", tuple(round(float(x), 3) for x in st_rgb), round(float(st_a), 3))
            rgb = apply_skintone_lift(diff_rgba[:, :, :3].astype(np.float32) / 255.0, st_rgb, st_a)
            diff_rgba[:, :, :3] = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
            diag.append(f"applied SkinTone porcelain lift {tuple(round(float(x), 2) for x in st_rgb)}")

        # 5. Bake uniform non-white vertex color tint if present
        if mcfg.bake_vertex_colors and sh.has_vertex_colors and shape.colors is not None and len(shape.colors) > 0:
            mean_vc = shape.colors[:, :3].mean(axis=0)
            if not np.allclose(mean_vc, [1.0, 1.0, 1.0], atol=0.08) and float(mean_vc.max()) > 0.05:
                vc_tint_key = tuple(round(float(x), 3) for x in mean_vc)
                rgb = np.clip((diff_rgba[:, :, :3].astype(np.float32) / 255.0) * mean_vc[None, None, :], 0.0, 1.0)
                diff_rgba[:, :, :3] = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
                diag.append(f"baked vertex color mean={tuple(round(float(x), 2) for x in mean_vc)}")

        stage.diff_rgba = diff_rgba
        stage.diff_path = diff_path
        stage.is_eye_shape = is_eye_shape
        stage.is_lash_shape = is_lash_shape
        stage.is_face = is_face
        stage.skin_tint_key = skin_tint_key
        stage.hair_tint_key = hair_tint_key
        stage.vc_tint_key = vc_tint_key
        return stage

    def _resolve_alpha_mode(
        self,
        shape: NifShape,
        role_prefix: str,
        sh: NifShader,
        diff_rgba: np.ndarray,
        *,
        is_eye_shape: bool,
        is_lash_shape: bool,
        is_face: bool,
    ) -> _AlphaStage:
        """Stage 6: decide opaque / alpha-test / semi-transparent from NiAlphaProperty plus real pixels."""
        mcfg = self.cfg.materials
        stage = _AlphaStage()
        diag = stage.diag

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

        # HD2 `alphaclip` cannot do continuous translucency: it Bayer-dithers semi-transparent
        # latex/PVC/glass into a coarse pixel dot-grid and strips PBR/emissive. For non-alpha-test
        # `has_alpha_blend` meshes, sample alpha ONLY inside the shape's actual UV triangles
        # (ignoring empty a=0 UV atlas gutters!) and enter `alphaclip` only when genuine transparent
        # cutout holes (a < 64) exist on the rendered surface.
        is_special_alpha = is_eye_shape or is_lash_shape or is_brow_shape or is_hairline_cap
        samp_min_a = min_a
        samp_p50_a = float(np.median(alpha_ch))
        samp_rgb_mean: tuple[float, float, float] | None = None
        samp_rgb_std: float = 255.0
        if is_special_alpha or sh.has_alpha_test:
            wants_alpha = (sh.has_alpha_test or sh.has_alpha_blend) and (min_a < 245) and (low_frac > 0.002 or mid_frac > 0.01)
        elif sh.has_alpha_blend:
            samp_cutout_frac = float((alpha_ch < 64).mean())
            if len(shape.uvs) > 0:
                ah, aw = alpha_ch.shape[:2]
                uv_pts = shape.uvs
                if len(shape.triangles) > 0:
                    uv_pts = np.vstack([uv_pts, shape.uvs[shape.triangles].mean(axis=1)])
                px = np.clip((np.mod(uv_pts[:, 0], 1.0) * (aw - 1)).astype(np.int32), 0, aw - 1)
                py = np.clip((np.mod(uv_pts[:, 1], 1.0) * (ah - 1)).astype(np.int32), 0, ah - 1)
                samp_a = alpha_ch[py, px]
                samp_min_a = int(samp_a.min())
                samp_p50_a = float(np.median(samp_a))
                samp_cutout_frac = float((samp_a < 64).mean())
                vis_s = samp_a >= 32
                if np.any(vis_s):
                    vis_rgb_u8 = diff_rgba[py[vis_s], px[vis_s], :3].astype(np.float32)
                    rgb_m = vis_rgb_u8.mean(axis=0) / 255.0
                    samp_rgb_mean = (float(rgb_m[0]), float(rgb_m[1]), float(rgb_m[2]))
                    samp_rgb_std = float(vis_rgb_u8.std())
            wants_alpha = (samp_min_a < 64) and (samp_cutout_frac > 0.02)
        else:
            wants_alpha = False
        is_semi_transparent = False
        alpha_ref = mcfg.alpha_test_threshold
        orig_alpha_u8 = alpha_ch.copy()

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

        stage.diff_rgba = diff_rgba
        stage.orig_alpha_u8 = orig_alpha_u8
        stage.is_brow_shape = is_brow_shape
        stage.is_hairline_cap = is_hairline_cap
        stage.is_special_alpha = is_special_alpha
        stage.wants_alpha = wants_alpha
        stage.is_semi_transparent = is_semi_transparent
        stage.alpha_ref = float(alpha_ref)
        stage.low_frac = low_frac
        stage.samp_min_a = samp_min_a
        stage.samp_p50_a = samp_p50_a
        stage.samp_rgb_mean = samp_rgb_mean
        stage.samp_rgb_std = samp_rgb_std
        return stage

    def _composite_coplanar_overlays(
        self,
        sh: NifShader,
        diff_rgba: np.ndarray,
        *,
        is_eye_shape: bool,
        wants_alpha: bool,
        is_translucent_net: bool,
    ) -> _OverlayStage:
        """Stage 6B: composite merged coplanar decal / emissive overlays onto the base diffuse."""
        stage = _OverlayStage(diff_rgba=diff_rgba)
        diag = stage.diag

        merged_glow_mask: np.ndarray | None = None
        merged_emissive_rgb: tuple[float, float, float] | None = None
        merged_emissive_mult: float = 0.0
        if (not is_eye_shape) and (not wants_alpha) and (not is_translucent_net) and sh.emissive_overlays:
            dh, dw = diff_rgba.shape[:2]
            for ov in sh.emissive_overlays:
                if isinstance(ov, dict) and ov.get("kind") == "translucent_net":
                    continue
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

                # Accumulate emissive mask for genuine colored/high-mult glow passes (skip subtle white
                # mask decals like `.tg2`/`.mg2` with em<=1.25 so crisp white prints don't bloom out!)
                is_colored_glow = (max(ov_em_col) - min(ov_em_col)) > 0.10
                is_emissive_accent = bool(
                    ov_is_glow
                    and ov_em_mult > 0.25
                    and max(ov_em_col) > 0.15
                    and (is_colored_glow or ov_em_mult >= 1.5)
                )

                # Composite sparse decal/glow RGB onto base diffuse so lettering & neon accents stay crisp
                # (subdue additive colored glow passes so belly/glove cyan hexagons stay moody dark-teal
                # rather than neon-washed white!)
                if ov_diff_rgba is not None:
                    ov_rgb = ov_diff_rgba[:, :, :3].astype(np.float32) / 255.0
                    base_rgb = diff_rgba[:, :, :3].astype(np.float32) / 255.0
                    if is_emissive_accent and not ov_has_at:
                        m3 = np.clip(mask, 0.0, 1.0)[:, :, None]
                        comp_rgb = base_rgb * (1.0 - 0.50 * m3) + (ov_rgb * 0.45) * m3
                    else:
                        blend_m = np.clip(ov_a if ov_has_at else mask, 0.0, 1.0)[:, :, None]
                        comp_rgb = base_rgb * (1.0 - blend_m) + ov_rgb * blend_m
                    diff_rgba[:, :, :3] = np.clip(np.round(comp_rgb * 255.0), 0, 255).astype(np.uint8)
                    diag.append(f"composited coplanar overlay {ov.get('name', '')} (cov={cov * 100:.2f}%)")

                if is_emissive_accent:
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

        stage.merged_glow_mask = merged_glow_mask
        stage.merged_emissive_rgb = merged_emissive_rgb
        stage.merged_emissive_mult = merged_emissive_mult
        return stage

    def _build_vmt_text(
        self,
        *,
        diff_stem: str,
        bump_stem: str | None,
        glow_stem: str | None,
        wants_alpha: bool,
        alpha_ref: float,
        is_semi_transparent: bool,
        is_double_sided: bool,
        use_uniform_selfillum: bool,
    ) -> str:
        """Stage 9: build VMT text tailored to HD2ModManager's SourceMaterialConverter & VmtDocument."""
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
        elif is_double_sided:
            lines.append('    "$nocull" "1"')
        if glow_stem is not None:
            lines.append('    "$selfillum" "1"')
            lines.append(f'    "$selfillummask" "models/{self.model_folder}/{glow_stem}"')
        elif use_uniform_selfillum:
            lines.append('    "$selfillum" "1"')
        lines.append("}")
        return "\n".join(lines) + "\n"

    def compile_shape_material(
        self,
        shape: NifShape,
        role_prefix: str,
        dedup_extra: object = None,
    ) -> CompiledMaterial:
        diag: list[str] = []
        textures: dict[str, bytes] = {}
        sh = shape.shader
        mcfg = self.cfg.materials
        emissive_gain = float(getattr(mcfg, "emissive_gain", 1.0) or 1.0)

        # 1-5. Resolve/decode diffuse, bake FaceGen facetint, then hair/skin/vertex-color tints
        diffuse_stage = self._resolve_diffuse_and_tints(shape, role_prefix, sh)
        diff_rgba = diffuse_stage.diff_rgba
        diff_path = diffuse_stage.diff_path
        is_eye_shape = diffuse_stage.is_eye_shape
        is_lash_shape = diffuse_stage.is_lash_shape
        is_face = diffuse_stage.is_face
        skin_tint_key = diffuse_stage.skin_tint_key
        hair_tint_key = diffuse_stage.hair_tint_key
        vc_tint_key = diffuse_stage.vc_tint_key
        diag.extend(diffuse_stage.diag)
        # 6. Determine alpha mode cleanly from BOTH NiAlphaProperty AND actual alpha pixels!
        alpha_stage = self._resolve_alpha_mode(
            shape, role_prefix, sh, diff_rgba,
            is_eye_shape=is_eye_shape,
            is_lash_shape=is_lash_shape,
            is_face=is_face,
        )
        diff_rgba = alpha_stage.diff_rgba
        diag.extend(alpha_stage.diag)
        orig_alpha_u8 = alpha_stage.orig_alpha_u8
        is_brow_shape = alpha_stage.is_brow_shape
        is_hairline_cap = alpha_stage.is_hairline_cap
        is_special_alpha = alpha_stage.is_special_alpha
        wants_alpha = alpha_stage.wants_alpha
        is_semi_transparent = alpha_stage.is_semi_transparent
        alpha_ref = alpha_stage.alpha_ref
        low_frac = alpha_stage.low_frac
        samp_min_a = alpha_stage.samp_min_a
        samp_p50_a = alpha_stage.samp_p50_a
        samp_rgb_mean = alpha_stage.samp_rgb_mean
        samp_rgb_std = alpha_stage.samp_rgb_std
        # Check compiled-material deduplication cache before running overlays, VTF packing, and normal stats!
        norm_rel = sh.normal_path
        is_msn = sh.is_model_space_normal or ("_msn." in norm_rel.lower())
        is_anime_erin_face = is_face and (
            "erin" in shape.name.lower()
            or "erin" in (norm_rel or "").lower()
            or "erin" in (sh.diffuse_path or "").lower()
            or self.use_erin_skin
        )
        norm_path_resolved = self.vfs.resolve(norm_rel) if norm_rel else None
        glow_path_resolved = self.vfs.resolve(sh.glow_or_sk_path) if sh.glow_or_sk_path else None
        env_mask_rel = sh.env_mask_or_specular_path or ""
        low_env_mask = env_mask_rel.lower()
        if any(k in low_env_mask for k in ("cubemap", "_e.dds", "cube_")):
            env_mask_rel = ""
        env_mask_path_resolved = self.vfs.resolve(env_mask_rel) if env_mask_rel else None

        provisional_mat_name = f"{role_prefix}_{shape.name}"
        profile_name_cfg = str(getattr(mcfg, "material_profile", "") or "").strip()
        active_profile = get_outfit_material_profile(profile_name_cfg) if profile_name_cfg else None
        eff_zero_prereq = bool(
            getattr(mcfg, "zero_prereq_presets", False)
            or (active_profile is not None and active_profile.zero_prereq)
        )
        eff_emissive_anim_mode = str(mcfg.emissive_anim_mode or "pulse_wave")
        if (
            active_profile is not None
            and active_profile.emissive_anim_mode
            and eff_emissive_anim_mode == "pulse_wave"
        ):
            eff_emissive_anim_mode = active_profile.emissive_anim_mode
        mcfg_eff = (
            replace(mcfg, emissive_anim_mode=eff_emissive_anim_mode)
            if eff_emissive_anim_mode != mcfg.emissive_anim_mode
            else mcfg
        )

        auto_preset_enabled = bool(getattr(mcfg, "auto_material_presets", False))
        is_translucent_net_early = shape.name.endswith("__net") or any(
            isinstance(ov, dict) and ov.get("kind") == "translucent_net" for ov in (sh.emissive_overlays or [])
        )
        # Alpha-cutout detection for material-preset gating must follow the *texture*, not the raw
        # `SLSF1_Alpha_Test` flag: most SSE outfits leave that flag set on fully opaque cloth, and
        # treating it as a cutout decal silently no-ops curated `material_profile` upgrades
        # (Dark Rebel: 17/17 shapes blocked). `wants_alpha` already encodes "the diffuse really has
        # transparent pixels", which is the same condition that drives the alphaclip material path.
        is_cutout_decal_early = bool(wants_alpha)
        is_cont_translucent_early = bool(
            sh.has_alpha_blend
            and not sh.has_alpha_test
            and not wants_alpha
            and not is_special_alpha
            and not is_translucent_net_early
            and samp_min_a < 245
            and samp_p50_a <= 225.0
        )
        resolved_preset_dedup, resolved_preset_source_dedup = resolve_effective_material_preset(
            shape_name=shape.name,
            material_name=provisional_mat_name,
            diffuse_path=sh.diffuse_path,
            source_nif=shape.source_nif,
            explicit_presets=getattr(mcfg, "material_presets", None),
            profile_name=active_profile.name if active_profile is not None else "",
            auto_presets=auto_preset_enabled,
            zero_prereq=eff_zero_prereq,
            is_translucent=is_cont_translucent_early,
            is_translucent_net=is_translucent_net_early,
            is_cutout_decal=is_cutout_decal_early,
            is_face=is_face,
            shader_type=int(sh.shader_type),
            flags1=int(sh.flags1),
            flags2=int(sh.flags2),
            glossiness=float(sh.glossiness),
            specular_strength=float(sh.specular_strength),
            has_env_mask=env_mask_path_resolved is not None,
            has_emissive=bool(sh.emissive_mult > 0.0 or glow_path_resolved is not None or sh.emissive_overlays),
        )
        preset_param_overrides = resolve_effective_param_overrides(
            profile_name=active_profile.name if active_profile is not None else "",
            user_param_overrides=getattr(mcfg, "material_preset_params", None),
            shape_name=shape.name,
            material_name=provisional_mat_name,
            diffuse_path=sh.diffuse_path,
            source_nif=shape.source_nif,
            preset_name=resolved_preset_dedup.name if resolved_preset_dedup is not None else "",
        )
        preset_params_key = tuple(
            (str(k), repr(v)) for k, v in sorted(preset_param_overrides.items())
        )
        overlays_key = tuple(
            (
                str(ov.get("diffuse_path") or "").lower(),
                str(ov.get("glow_path") or "").lower(),
                bool(ov.get("is_glow_pass", False)),
                bool(ov.get("has_alpha_test", False)),
                tuple(round(float(c), 3) for c in ov.get("emissive_color", (0.0, 0.0, 0.0))),
                round(float(ov.get("emissive_mult", 0.0)), 3),
            )
            for ov in sh.emissive_overlays
        )
        liltoon_key = (
            tuple((str(k), repr(v)) for k, v in sorted(sh.liltoon_props.items()))
            if isinstance(getattr(sh, "liltoon_props", None), dict)
            else None
        )
        dedup_key = (
            str(diff_path.resolve()).lower() if diff_path else None,
            str(norm_path_resolved.resolve()).lower() if norm_path_resolved else None,
            str(glow_path_resolved.resolve()).lower() if glow_path_resolved else None,
            str(env_mask_path_resolved.resolve()).lower() if env_mask_path_resolved else None,
            sh.shader_type,
            int(sh.flags1),
            int(sh.flags2),
            round(float(sh.glossiness), 1),
            round(float(sh.specular_strength), 2),
            bool(sh.has_alpha_test),
            bool(sh.has_alpha_blend),
            int(sh.alpha_threshold),
            round(float(sh.alpha), 3),
            bool(sh.is_double_sided),
            bool(is_msn),
            bool(is_face),
            bool(is_anime_erin_face),
            bool(is_eye_shape),
            bool(is_lash_shape),
            bool(is_brow_shape),
            bool(is_hairline_cap),
            skin_tint_key,
            hair_tint_key,
            vc_tint_key,
            bool(wants_alpha),
            bool(is_semi_transparent),
            round(float(alpha_ref), 4),
            int(samp_min_a),
            round(float(samp_p50_a), 1),
            tuple(round(x, 3) for x in samp_rgb_mean) if samp_rgb_mean is not None else None,
            round(float(samp_rgb_std), 2),
            round(float(sh.emissive_mult), 3),
            tuple(round(float(c), 3) for c in sh.emissive_color),
            active_profile.name if active_profile is not None else "",
            eff_zero_prereq,
            eff_emissive_anim_mode,
            resolved_preset_dedup.name if resolved_preset_dedup is not None else None,
            resolved_preset_source_dedup,
            auto_preset_enabled,
            preset_params_key,
            overlays_key,
            liltoon_key,
            dedup_extra,
        )
        # Never dedup MSN-to-TSN face meshes because per-shape vertex normals bake into TSN
        can_dedup = not (is_msn and is_face and not is_anime_erin_face and mcfg.include_normal_maps and mcfg.convert_msn_to_tsn)
        if can_dedup:
            cached_cm = self._compiled_cache.get(dedup_key)
            if cached_cm is not None:
                return cached_cm

        mat_name = self._unique_name(f"{role_prefix}_{shape.name}")

        is_translucent_net = shape.name.endswith("__net") or any(
            isinstance(ov, dict) and ov.get("kind") == "translucent_net" for ov in (sh.emissive_overlays or [])
        )
        is_sheer_weave_cup = shape.name.endswith("__sheer")
        # 6B. Composite merged coplanar decal / emissive overlays (deduplicated from Z-fighting shells!)
        overlay_stage = self._composite_coplanar_overlays(
            sh, diff_rgba,
            is_eye_shape=is_eye_shape,
            wants_alpha=wants_alpha,
            is_translucent_net=is_translucent_net,
        )
        diff_rgba = overlay_stage.diff_rgba
        diag.extend(overlay_stage.diag)
        merged_glow_mask = overlay_stage.merged_glow_mask
        merged_emissive_rgb = overlay_stage.merged_emissive_rgb
        merged_emissive_mult = overlay_stage.merged_emissive_mult
        # For split uniform dark sheer-bodysuit islands (`__sheer`, e.g. `EFR_MainSuit.t__sheer`),
        # HD2's glass-visor `translucent.material` makes near-black fabric 100% invisible! Synthesize
        # a completely smooth, pattern-free glossy jet-black wet-latex `advanced.material` (low roughness
        # + dual-lobe Clearcoat specular, zero hexagons) matching the smooth glossy latex bodysuit silhouette!
        synth_weave_norm: np.ndarray | None = None
        if is_sheer_weave_cup:
            diff_rgba = np.full((64, 64, 4), [10, 11, 13, 255], dtype=np.uint8)
            synth_weave_norm = np.full((64, 64, 4), [128, 128, 255, 255], dtype=np.uint8)
            wants_alpha = False
            diag.append("synthesized smooth glossy black latex PBR for uniform sheer cup (zero pattern)")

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
        norm_clean_for_translucent: np.ndarray | None = None
        if synth_weave_norm is not None and mcfg.include_normal_maps:
            bump_stem = f"{mat_name}_n"
            norm_clean_for_translucent = synth_weave_norm
            textures[bump_stem] = encode_vtf_rgba8888(synth_weave_norm)
        elif mcfg.include_normal_maps and norm_rel and not is_msn and not (is_lash_shape or is_eye_shape):
            norm_path = norm_path_resolved
            if norm_path is not None:
                try:
                    norm_clean, rej = self._get_prepared_normal(norm_path, mcfg.max_texture_size, mcfg.flip_normal_green)
                    if norm_clean is not None:
                        bump_stem = f"{mat_name}_n"
                        norm_clean_for_translucent = norm_clean
                        textures[bump_stem] = encode_vtf_rgba8888(norm_clean)
                    elif rej:
                        diag.append(f"normal skipped ({norm_path.name}): {rej}")
                except Exception as exc:
                    diag.append(f"normal decode failed ({norm_path.name}: {exc})")
        elif is_msn and is_face and not is_anime_erin_face and mcfg.include_normal_maps and mcfg.convert_msn_to_tsn and norm_rel:
            norm_path = norm_path_resolved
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
        glow_rgba_for_native: np.ndarray | None = None
        glow_is_precolored: bool = False
        low_glow = (sh.glow_or_sk_path or "").lower()
        has_liltoon_props = isinstance(getattr(sh, "liltoon_props", None), dict)
        allow_glow_for_mat = not is_eye_shape and (not wants_alpha or has_liltoon_props)
        if (
            allow_glow_for_mat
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
                        glow_rgba_for_native = glow_rgba
                        glow_stem = f"{mat_name}_g"
                        textures[glow_stem] = encode_vtf_rgba8888(glow_rgba)
                        ec = np.array(sh.emissive_color, dtype=np.float32)
                        nz_g = glow_rgba[:, :, :3].max(axis=2) > 20
                        if np.any(nz_g):
                            g_spread = float((glow_rgba[nz_g, :3].max(axis=1) - glow_rgba[nz_g, :3].min(axis=1)).mean())
                            glow_is_precolored = g_spread > 18.0
                        if float(ec.max()) <= 0.05:
                            ec = (glow_rgba[nz_g, :3].astype(np.float32).mean(axis=0) / 255.0) if np.any(nz_g) else np.ones(3, dtype=np.float32)
                        pk = float(ec.max())
                        if pk > 1e-4:
                            ec /= pk
                        emissive_color_out = (float(ec[0]), float(ec[1]), float(ec[2]))
                        emissive_intensity_out = float(np.clip(sh.emissive_mult * 2.5, 1.8, 4.5)) * emissive_gain
                except Exception:
                    pass
        elif (
            allow_glow_for_mat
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
            emissive_intensity_out = float(np.clip(sh.emissive_mult * 2.5, 1.8, 4.0)) * emissive_gain * float(getattr(mcfg, "emissive_gain_uniform", 1.0) or 0.0)
            diag.append(
                f"uniform HD2 emissive enabled color={tuple(round(c, 2) for c in emissive_color_out)} "
                f"intensity={emissive_intensity_out:.1f}"
            )
        elif merged_glow_mask is not None and not wants_alpha and not is_eye_shape:
            # Sparse emissive accents merged from coplanar glow overlay shell (e.g. `.mg` / `.tg` / `.g`
            # belly, glove & jacket honeycomb glow): keep subdued (0.40..0.75) below HDR white-out bloom!
            g_u8 = np.clip(np.round(merged_glow_mask * 255.0), 0, 255).astype(np.uint8)
            g_rgba = np.stack([g_u8, g_u8, g_u8, np.full_like(g_u8, 255)], axis=-1)
            g_rgba = _resize_rgba(g_rgba, min(mcfg.max_texture_size, 1024))
            glow_rgba_for_native = g_rgba
            glow_stem = f"{mat_name}_g"
            textures[glow_stem] = encode_vtf_rgba8888(g_rgba)
            emissive_color_out = merged_emissive_rgb or (0.2, 0.85, 1.0)
            emissive_intensity_out = float(np.clip(max(merged_emissive_mult, 1.0) * 0.16, 0.40, 0.75)) * emissive_gain
            diag.append(
                f"merged overlay HD2 emissive enabled color={tuple(round(c, 2) for c in emissive_color_out)} "
                f"intensity={emissive_intensity_out:.2f}"
            )

        # 8B. Custom HD2 shader upgrades:
        #   0) Smooth glossy black latex (`__sheer`, e.g. `EFR_MainSuit.t__sheer`) -> custom
        #      `advanced.material` with low roughness (`0.15`) + dual-lobe Clearcoat specular, zero hexagons!
        #   1) Companion patterned mesh-net shells (`__net`, e.g. `EFR_Jacket.j__net`) -> 2048px crisp
        #      depth-writing full-RGB `alphaclip.material` preserving fine cyan-blue hexagonal mesh lines
        #      & solid opaque patches over the translucent PVC base!
        #   2) Continuous semi-transparent PVC/glass (`samp_p50_a <= 185`) -> `translucent.material`
        #      with balanced smoky-frosted PVC sheen visible cleanly through the honeycomb holes!
        #   3) Ultra-sparse binary cutout decals (`low_frac >= 0.94`, e.g. `EFR_Jacket.j2`/`g2`) ->
        #      full-RGB depth-writing zero-dirt `alphaclip.material` sitting cleanly above the jacket!
        #   4) Native DXBC premultiplied-alpha translucent latex (`native_latex`):
        #      continuous semi-transparent albedo + sharp un-attenuated clearcoat/specular + edge Fresnel!
        translucent_spec: dict[str, object] | None = None
        shape_low = (shape.name or "").lower()
        mat_low = mat_name.lower()
        matches_latex_cfg = bool(
            mcfg.latex_shapes
            and any(pat.strip().lower() in shape_low or pat.strip().lower() in mat_low for pat in mcfg.latex_shapes if pat.strip())
        )
        can_native_latex = bool(
            mcfg.native_translucent_latex
            and not eff_zero_prereq
            and not is_face
            and sh.shader_type != 5
        )
        is_continuous_translucent = bool(
            sh.has_alpha_blend
            and not sh.has_alpha_test
            and not wants_alpha
            and not is_special_alpha
            and not is_translucent_net
            and samp_min_a < 245
            and samp_p50_a <= 225.0
        )

        # Resolve curated material preset (explicit `material_presets` > `material_profile` > `auto_material_presets`)
        active_preset, active_preset_source = resolve_effective_material_preset(
            shape_name=shape.name,
            material_name=mat_name,
            diffuse_path=sh.diffuse_path,
            source_nif=shape.source_nif,
            explicit_presets=getattr(mcfg, "material_presets", None),
            profile_name=active_profile.name if active_profile is not None else "",
            auto_presets=auto_preset_enabled,
            zero_prereq=eff_zero_prereq,
            is_translucent=is_continuous_translucent,
            is_translucent_net=is_translucent_net,
            is_cutout_decal=bool(wants_alpha),
            is_face=is_face,
            shader_type=int(sh.shader_type),
            flags1=int(sh.flags1),
            flags2=int(sh.flags2),
            glossiness=float(sh.glossiness),
            specular_strength=float(sh.specular_strength),
            has_env_mask=env_mask_path_resolved is not None,
            has_emissive=emissive_intensity_out > 0.0,
        )
        preset_param_overrides = resolve_effective_param_overrides(
            profile_name=active_profile.name if active_profile is not None else "",
            user_param_overrides=getattr(mcfg, "material_preset_params", None),
            shape_name=shape.name,
            material_name=mat_name,
            diffuse_path=sh.diffuse_path,
            source_nif=shape.source_nif,
            preset_name=active_preset.name if active_preset is not None else "",
        )

        def _load_spec_mask_u8(target_w: int, target_h: int) -> np.ndarray | None:
            """Extract per-pixel Skyrim specular/env mask from `_m`/`_s` or `_n.dds` alpha."""
            if env_mask_path_resolved is not None:
                try:
                    m_rgba = self.decoder.decode(env_mask_path_resolved, linear=True)
                    m_gray = (
                        0.299 * m_rgba[:, :, 0].astype(np.float32)
                        + 0.587 * m_rgba[:, :, 1].astype(np.float32)
                        + 0.114 * m_rgba[:, :, 2].astype(np.float32)
                    )
                    m_u8 = np.clip(np.round(m_gray), 0, 255).astype(np.uint8)
                    if (m_u8.shape[1], m_u8.shape[0]) != (target_w, target_h):
                        m_u8 = np.array(
                            Image.fromarray(m_u8, mode="L").resize((target_w, target_h), Image.Resampling.LANCZOS),
                            dtype=np.uint8,
                        )
                    return m_u8
                except Exception:
                    pass
            if norm_path_resolved is not None and not is_msn:
                try:
                    n_raw = self.decoder.decode(norm_path_resolved, linear=True)
                    na = n_raw[:, :, 3]
                    if float(na.std()) > 4.0:
                        if (na.shape[1], na.shape[0]) != (target_w, target_h):
                            na = np.array(
                                Image.fromarray(na, mode="L").resize((target_w, target_h), Image.Resampling.LANCZOS),
                                dtype=np.uint8,
                            )
                        return na
                except Exception:
                    pass
            return None

        preset_params: dict[str, object] = (
            {**active_preset.shader_defaults, **preset_param_overrides}
            if active_preset is not None
            else {}
        )
        preset_wants_native_latex = bool(
            active_preset is not None
            and active_preset.kind == "native_latex"
            and not eff_zero_prereq
            and (active_preset_source == "explicit" or can_native_latex or active_preset.name.startswith("liltoon_"))
        )
        liltoon_spec_raw = getattr(sh, "liltoon_props", None)

        if isinstance(liltoon_spec_raw, dict) and active_preset_source != "explicit":
            lt_plan = liltoon_profile_to_shader_params(
                liltoon_spec_raw,
                zero_prereq=bool(eff_zero_prereq or not mcfg.native_translucent_latex),
            )
            lt_kind = str(lt_plan.get("kind") or "native_latex")
            if lt_kind == "native_latex":
                sd: dict[str, object] = dict(lt_plan.get("shader_defaults") or {})
                if preset_param_overrides:
                    sd.update(preset_param_overrides)
                is_opaque_lt = bool(sd.get("opaque_mode", True))
                cutout_thr_lt = float(sd.get("cutout_alpha_threshold", 0.0))

                t_cap = min(mcfg.max_texture_size, 2048)
                th, tw = diff_rgba.shape[:2]
                tw2, th2 = _pow2_fit(tw, th, t_cap)
                alb_res = (
                    np.array(
                        Image.fromarray(diff_rgba, mode="RGBA").resize((tw2, th2), Image.Resampling.LANCZOS),
                        dtype=np.uint8,
                    )
                    if (tw2, th2) != (tw, th)
                    else diff_rgba.copy()
                )
                ah, aw = orig_alpha_u8.shape[:2]
                if (aw, ah) != (tw2, th2):
                    a_res = np.array(
                        Image.fromarray(orig_alpha_u8, mode="L").resize((tw2, th2), Image.Resampling.LANCZOS),
                        dtype=np.uint8,
                    )
                else:
                    a_res = orig_alpha_u8.copy()

                if cutout_thr_lt > 0.0:
                    thr_u8 = int(np.clip(round(cutout_thr_lt * 255.0), 8, 250))
                    vis_m = a_res >= thr_u8
                    alb_res[:, :, :3] = _dilate_visible_rgb(alb_res[:, :, :3], vis_m, passes=3)
                alb_res[:, :, 3] = 255

                if is_opaque_lt and cutout_thr_lt <= 0.0:
                    alpha_rgba = np.full((64, 64, 4), [255, 255, 255, 255], dtype=np.uint8)
                else:
                    if not is_opaque_lt and samp_min_a >= 245:
                        def_a = int(np.clip(int(sd.get("alpha_default_u8", 200)), 16, 255))
                        a_out = np.full((th2, tw2), def_a, dtype=np.uint8)
                    else:
                        a_out = a_res
                    alpha_rgba = np.empty((th2, tw2, 4), dtype=np.uint8)
                    alpha_rgba[:, :, 0] = a_out
                    alpha_rgba[:, :, 1] = a_out
                    alpha_rgba[:, :, 2] = a_out
                    alpha_rgba[:, :, 3] = a_out

                if norm_clean_for_translucent is not None:
                    nh, nw = norm_clean_for_translucent.shape[:2]
                    ntw, nth = _pow2_fit(nw, nh, min(mcfg.max_texture_size, 1024))
                    n_res = (
                        np.array(
                            Image.fromarray(norm_clean_for_translucent, mode="RGBA").resize((ntw, nth), Image.Resampling.LANCZOS),
                            dtype=np.uint8,
                        )
                        if (ntw, nth) != (nw, nh)
                        else norm_clean_for_translucent.copy()
                    )
                    n_res[:, :, 3] = 255
                else:
                    n_res = np.full((64, 64, 4), [128, 128, 255, 255], dtype=np.uint8)

                rmo_r = int(np.clip(int(sd.get("rmo_roughness_u8", 180)), 8, 248))
                rmo_m = int(np.clip(int(sd.get("rmo_metallic_u8", 0)), 0, 255))
                rmo_rgba = np.full((64, 64, 4), [rmo_r, rmo_m, 255, 0], dtype=np.uint8)

                em_int_lt = float(sd.get("emissive_intensity", 0.0))
                em_rgb_lt = _rgb3(sd.get("emissive_rgb"), (1.0, 1.0, 1.0))
                latex_em_lt: EmissiveAnimParams | None = None
                if glow_rgba_for_native is not None:
                    gh, gw = glow_rgba_for_native.shape[:2]
                    gtw, gth = _pow2_fit(gw, gh, 1024)
                    em_rgba = (
                        np.array(
                            Image.fromarray(glow_rgba_for_native, mode="RGBA").resize((gtw, gth), Image.Resampling.LANCZOS),
                            dtype=np.uint8,
                        )
                        if (gtw, gth) != (gw, gh)
                        else glow_rgba_for_native.copy()
                    )
                    em_rgba[:, :, 3] = 255
                    latex_em_lt = EmissiveAnimParams(
                        mode="none",
                        emissive_rgb=(1.0, 1.0, 1.0) if glow_is_precolored else em_rgb_lt,
                        emissive_intensity=max(0.4, float(emissive_intensity_out or em_int_lt or 1.2)) * emissive_gain,
                        has_emissive_tex=True,
                        cutout_threshold=cutout_thr_lt,
                        toc_intensity=float(getattr(mcfg, "emissive_toc_intensity", 0.0)),
                    )
                elif em_int_lt > 0.05:
                    em_rgba = np.full((64, 64, 4), [255, 255, 255, 255], dtype=np.uint8)
                    latex_em_lt = EmissiveAnimParams(
                        mode="none",
                        emissive_rgb=em_rgb_lt,
                        emissive_intensity=em_int_lt * emissive_gain,
                        has_emissive_tex=True,
                        cutout_threshold=cutout_thr_lt,
                        toc_intensity=float(getattr(mcfg, "emissive_toc_intensity", 0.0)),
                    )
                else:
                    em_rgba = np.full((64, 64, 4), [0, 0, 0, 255], dtype=np.uint8)
                    if cutout_thr_lt > 0.0:
                        latex_em_lt = EmissiveAnimParams(
                            mode="none",
                            emissive_rgb=(0.0, 0.0, 0.0),
                            emissive_intensity=0.0,
                            has_emissive_tex=False,
                            cutout_threshold=cutout_thr_lt,
                        )

                lt_params = _make_latex_params_from_preset(
                    mcfg,
                    sd,
                    base_alpha_override=float(sd.get("base_alpha_scale", 1.0)),
                    emissive_anim=latex_em_lt,
                    cutout_alpha_threshold=cutout_thr_lt,
                )
                surf_lbl = str(lt_plan.get("surface_mode") or "OPAQUE").lower()
                translucent_spec = {
                    "kind": "native_latex",
                    "preset": f"liltoon_{surf_lbl}",
                    "albedo_rgba": alb_res,
                    "rmo_rgba": rmo_rgba,
                    "normal_rgba": n_res,
                    "emissive_rgba": em_rgba,
                    "alpha_rgba": alpha_rgba,
                    "params": lt_params,
                }
                emissive_color_out = None
                emissive_intensity_out = 0.0
                glow_stem = None
                use_uniform_selfillum = False
                diag.append(
                    f"HD2 native lilToon shader queued (mode={surf_lbl}, opaque={is_opaque_lt}, "
                    f"toon={lt_params.toon_strength:.2f}, unlit={lt_params.toon_as_unlit:.2f}, "
                    f"rim={lt_params.toon_rim_strength:.2f}, matcap={lt_params.toon_matcap_strength:.2f})"
                )
            elif lt_kind == "alphaclip":
                t_max = min(mcfg.max_texture_size, 2048)
                th, tw = orig_alpha_u8.shape[:2]
                tw2, th2 = _pow2_fit(tw, th, t_max)
                thr = float(lt_plan.get("opacity_threshold", 0.5))
                thr_u8 = int(np.clip(round(thr * 255.0), 8, 250))
                vis_m = orig_alpha_u8 >= thr_u8
                rgb_work = _dilate_visible_rgb(diff_rgba[:, :, :3], vis_m, passes=3)
                a_bin = np.where(vis_m, 255, 0).astype(np.uint8)
                if (tw2, th2) != (tw, th):
                    rgb_res = np.array(Image.fromarray(rgb_work, mode="RGB").resize((tw2, th2), Image.Resampling.LANCZOS), dtype=np.uint8)
                    a_res = np.array(Image.fromarray(a_bin, mode="L").resize((tw2, th2), Image.Resampling.BILINEAR), dtype=np.uint8)
                    a_res = np.where(a_res >= 96, 255, 0).astype(np.uint8)
                else:
                    rgb_res = rgb_work
                    a_res = a_bin
                base_col_rgba = np.empty((th2, tw2, 4), dtype=np.uint8)
                base_col_rgba[:, :, :3] = rgb_res
                base_col_rgba[:, :, 3] = 255
                opac_rgba = np.stack([a_res, a_res, a_res, a_res], axis=-1)
                rough_u8 = int(np.clip(round(float(lt_plan.get("roughness", 0.55)) * 255.0), 16, 245))
                if norm_clean_for_translucent is not None:
                    nh, nw = norm_clean_for_translucent.shape[:2]
                    ntw, nth = _pow2_fit(nw, nh, min(mcfg.max_texture_size, 1024))
                    n_arr = (
                        np.array(Image.fromarray(norm_clean_for_translucent, mode="RGBA").resize((ntw, nth), Image.Resampling.LANCZOS), dtype=np.uint8)
                        if (ntw, nth) != (nw, nh)
                        else norm_clean_for_translucent.copy()
                    )
                    n_arr[:, :, 3] = rough_u8
                else:
                    n_arr = np.full((64, 64, 4), [128, 128, 255, rough_u8], dtype=np.uint8)
                translucent_spec = {
                    "kind": "alphaclip",
                    "base_color_rgba": base_col_rgba,
                    "opacity_mask_rgba": opac_rgba,
                    "normal_rough_rgba": n_arr,
                    "opacity_threshold": thr,
                }
                emissive_color_out = None
                emissive_intensity_out = 0.0
                glow_stem = None
                use_uniform_selfillum = False
                diag.append(f"HD2 zero-prereq lilToon cutout alphaclip queued (thr={thr:.2f})")
            else:
                t_cap = min(mcfg.max_texture_size, 2048)
                th, tw = diff_rgba.shape[:2]
                tw2, th2 = _pow2_fit(tw, th, t_cap)
                alb_res = (
                    np.array(Image.fromarray(diff_rgba, mode="RGBA").resize((tw2, th2), Image.Resampling.LANCZOS), dtype=np.uint8)
                    if (tw2, th2) != (tw, th)
                    else diff_rgba.copy()
                )
                em_int_z = float(lt_plan.get("emissive_intensity", 0.0))
                if glow_rgba_for_native is not None:
                    em_m = (
                        np.array(
                            Image.fromarray(glow_rgba_for_native[:, :, :3].max(axis=2), mode="L").resize((tw2, th2), Image.Resampling.LANCZOS),
                            dtype=np.uint8,
                        )
                        if (glow_rgba_for_native.shape[1], glow_rgba_for_native.shape[0]) != (tw2, th2)
                        else glow_rgba_for_native[:, :, :3].max(axis=2)
                    )
                    alb_res[:, :, 3] = em_m
                elif em_int_z > 0.0:
                    alb_res[:, :, 3] = 255
                else:
                    alb_res[:, :, 3] = 0
                rough_u8 = int(np.clip(round(float(lt_plan.get("roughness", 0.5)) * 255.0), 12, 248))
                ntw, nth = _pow2_fit(tw2, th2, min(mcfg.max_texture_size, 1024))
                if norm_clean_for_translucent is not None:
                    nar_res = (
                        np.array(Image.fromarray(norm_clean_for_translucent, mode="RGBA").resize((ntw, nth), Image.Resampling.LANCZOS), dtype=np.uint8)
                        if (norm_clean_for_translucent.shape[1], norm_clean_for_translucent.shape[0]) != (ntw, nth)
                        else norm_clean_for_translucent.copy()
                    )
                else:
                    nar_res = np.full((64, 64, 4), [128, 128, 255, 255], dtype=np.uint8)
                nar_res[:, :, 2] = 255
                nar_res[:, :, 3] = rough_u8
                m_u8 = int(np.clip(round(float(lt_plan.get("metallic", 0.0)) * 255.0), 0, 255))
                met_res = np.full((64, 64, 4), [m_u8, m_u8, m_u8, 255], dtype=np.uint8)
                pbr_vars = {
                    "clearcoat_intensity": float(lt_plan.get("clearcoat_intensity", 0.0)),
                    "clearcoat_roughness": float(lt_plan.get("clearcoat_roughness", 0.3)),
                    "clearcoat_normal_mix": 0.0,
                    "subsurface_intensity": float(lt_plan.get("subsurface_intensity", 0.35)),
                    "subsurface_wrap": float(lt_plan.get("subsurface_wrap", 0.45)),
                    "subsurface_diffusion": float(lt_plan.get("subsurface_diffusion", 0.72)),
                    "subsurface_thickness": float(lt_plan.get("subsurface_thickness", 0.30)),
                    "micro_ao_intensity": float(lt_plan.get("micro_ao_intensity", 0.12)),
                    "emissive_color": _rgb3(emissive_color_out or lt_plan.get("emissive_color"), (1.0, 1.0, 1.0)),
                    "emissive_intensity": float(emissive_intensity_out or em_int_z) * emissive_gain if (emissive_intensity_out > 0.0 or em_int_z > 0.0) else 0.0,
                }
                translucent_spec = {
                    "kind": "advanced_pbr",
                    "preset": "liltoon_zero_prereq",
                    "nar_rgba": nar_res,
                    "met_rgba": met_res,
                    "alb_rgba": alb_res,
                    "vars": pbr_vars,
                }
                emissive_color_out = None
                emissive_intensity_out = 0.0
                glow_stem = None
                use_uniform_selfillum = False
                diag.append(f"HD2 zero-prereq lilToon advanced_pbr queued (sss={pbr_vars['subsurface_intensity']:.2f})")

        elif can_native_latex and is_sheer_weave_cup and active_preset is None:
            # Split smooth dark sheer panels (`__sheer`, e.g. EFR_MainSuit.t__sheer):
            # Apply the verified `BLACK_TRANSLUCENT_LATEX_SAMPLE` preset over skin.
            bsamp = BLACK_TRANSLUCENT_LATEX_SAMPLE
            if samp_p50_a < 245:
                sh_a_u8 = int(
                    np.clip(
                        round(samp_p50_a * float(bsamp["alpha_scale"])),  # type: ignore[arg-type]
                        int(bsamp["alpha_min_u8"]),  # type: ignore[arg-type]
                        int(bsamp["alpha_max_u8"]),  # type: ignore[arg-type]
                    )
                )
            else:
                sh_a_u8 = int(bsamp["alpha_default_u8"])  # type: ignore[arg-type]
            albedo_64 = np.full((64, 64, 4), list(bsamp["albedo_rgba"]), dtype=np.uint8)  # type: ignore[arg-type]
            rmo_64 = np.full((64, 64, 4), list(bsamp["rmo_rgba"]), dtype=np.uint8)  # type: ignore[arg-type]
            norm_64 = np.full((64, 64, 4), list(bsamp["normal_rgba"]), dtype=np.uint8)  # type: ignore[arg-type]
            em_64 = np.full((64, 64, 4), list(bsamp["emissive_rgba"]), dtype=np.uint8)  # type: ignore[arg-type]
            alpha_64 = np.full((64, 64, 4), [sh_a_u8, sh_a_u8, sh_a_u8, sh_a_u8], dtype=np.uint8)
            sample_sp = bsamp["shader_params"]
            assert isinstance(sample_sp, LatexShaderParams)
            sheer_params = replace(
                sample_sp,
                base_alpha_scale=float(mcfg.latex_base_alpha_scale),
                double_sided=bool(mcfg.latex_double_sided),
                use_prereq_queues=bool(mcfg.latex_use_prereq_queues),
            )
            translucent_spec = {
                "kind": "native_latex",
                "preset": "black_latex",
                "albedo_rgba": albedo_64,
                "rmo_rgba": rmo_64,
                "normal_rgba": norm_64,
                "emissive_rgba": em_64,
                "alpha_rgba": alpha_64,
                "params": sheer_params,
            }
            emissive_color_out = None
            emissive_intensity_out = 0.0
            glow_stem = None
            use_uniform_selfillum = False
            diag.append(
                f"HD2 native_latex premultiplied shader queued (sheer_cup, alpha_u8={sh_a_u8}, "
                f"edge={sheer_params.edge_alpha:.2f}, coat_r={sheer_params.clearcoat_roughness:.2f})"
            )
        elif (
            preset_wants_native_latex
            or (can_native_latex and not is_translucent_net and (matches_latex_cfg or is_continuous_translucent))
        ):
            if bool(preset_params.get("use_black_latex_sample")):
                bsamp = BLACK_TRANSLUCENT_LATEX_SAMPLE
                sh_a_u8 = int(
                    np.clip(
                        round(samp_p50_a * float(bsamp["alpha_scale"])) if samp_p50_a < 245 else int(preset_params.get("alpha_default_u8", bsamp["alpha_default_u8"])),  # type: ignore[arg-type]
                        int(bsamp["alpha_min_u8"]),  # type: ignore[arg-type]
                        int(bsamp["alpha_max_u8"]),  # type: ignore[arg-type]
                    )
                )
                albedo_64 = np.full((64, 64, 4), list(bsamp["albedo_rgba"]), dtype=np.uint8)  # type: ignore[arg-type]
                rmo_64 = np.full((64, 64, 4), list(bsamp["rmo_rgba"]), dtype=np.uint8)  # type: ignore[arg-type]
                norm_64 = np.full((64, 64, 4), list(bsamp["normal_rgba"]), dtype=np.uint8)  # type: ignore[arg-type]
                em_64 = np.full((64, 64, 4), list(bsamp["emissive_rgba"]), dtype=np.uint8)  # type: ignore[arg-type]
                alpha_64 = np.full((64, 64, 4), [sh_a_u8, sh_a_u8, sh_a_u8, sh_a_u8], dtype=np.uint8)
                l_params = _make_latex_params_from_preset(mcfg, preset_params)
                translucent_spec = {
                    "kind": "native_latex",
                    "preset": active_preset.name if active_preset else "black_latex",
                    "albedo_rgba": albedo_64,
                    "rmo_rgba": rmo_64,
                    "normal_rgba": norm_64,
                    "emissive_rgba": em_64,
                    "alpha_rgba": alpha_64,
                    "params": l_params,
                }
                emissive_color_out = None
                emissive_intensity_out = 0.0
                glow_stem = None
                use_uniform_selfillum = False
                diag.append(
                    f"HD2 native_latex preset '{active_preset.name if active_preset else 'black_latex'}' queued "
                    f"(alpha_u8={sh_a_u8}, edge={l_params.edge_alpha:.2f}, coat_r={l_params.clearcoat_roughness:.2f})"
                )
            else:
                raw_alb = diff_rgba
                if diff_path is not None and not is_sheer_weave_cup:
                    try:
                        raw_alb = self.decoder.decode(diff_path, linear=False)
                    except Exception:
                        raw_alb = diff_rgba
                t_cap = min(mcfg.max_texture_size, 2048)
                th, tw = raw_alb.shape[:2]
                tw2, th2 = _pow2_fit(tw, th, t_cap)
                if (tw2, th2) != (tw, th):
                    alb_res = np.array(
                        Image.fromarray(raw_alb, mode="RGBA").resize((tw2, th2), Image.Resampling.LANCZOS),
                        dtype=np.uint8,
                    )
                else:
                    alb_res = raw_alb.copy()
                alb_res[:, :, 3] = 255

                is_opaque_preset = bool(preset_params.get("opaque_mode", False))
                cutout_thr_preset = float(preset_params.get("cutout_alpha_threshold", 0.0))
                if is_opaque_preset and cutout_thr_preset <= 0.0:
                    alpha_rgba = np.full((64, 64, 4), [255, 255, 255, 255], dtype=np.uint8)
                else:
                    if samp_min_a < 245:
                        a_src = orig_alpha_u8
                    elif preset_wants_native_latex:
                        default_a = int(np.clip(int(preset_params.get("alpha_default_u8", 145)), 16, 255))
                        a_src = np.full((th2, tw2), default_a, dtype=np.uint8)
                    elif matches_latex_cfg:
                        # Explicit latex_shapes override on an opaque texture -> smooth semi-transparent coat
                        default_a = 90 if mcfg.latex_base_alpha_scale >= 0.99 else int(np.clip(round(255.0 * mcfg.latex_base_alpha_scale), 16, 255))
                        a_src = np.full((th2, tw2), default_a, dtype=np.uint8)
                    else:
                        a_src = orig_alpha_u8

                    ah, aw = a_src.shape[:2]
                    if (aw, ah) != (tw2, th2):
                        a_res = np.array(
                            Image.fromarray(a_src, mode="L").resize((tw2, th2), Image.Resampling.LANCZOS),
                            dtype=np.uint8,
                        )
                    else:
                        a_res = a_src

                    alpha_rgba = np.empty((th2, tw2, 4), dtype=np.uint8)
                    alpha_rgba[:, :, 0] = a_res
                    alpha_rgba[:, :, 1] = a_res
                    alpha_rgba[:, :, 2] = a_res
                    alpha_rgba[:, :, 3] = a_res

                if norm_clean_for_translucent is not None:
                    nh, nw = norm_clean_for_translucent.shape[:2]
                    ntw, nth = _pow2_fit(nw, nh, min(mcfg.max_texture_size, 1024))
                    n_res = (
                        np.array(
                            Image.fromarray(norm_clean_for_translucent, mode="RGBA").resize((ntw, nth), Image.Resampling.LANCZOS),
                            dtype=np.uint8,
                        )
                        if (ntw, nth) != (nw, nh)
                        else norm_clean_for_translucent.copy()
                    )
                    n_res[:, :, 3] = 255
                else:
                    n_res = np.full((64, 64, 4), [128, 128, 255, 255], dtype=np.uint8)

                if preset_wants_native_latex:
                    rmo_r = int(np.clip(int(preset_params.get("rmo_roughness_u8", 42)), 8, 248))
                    rmo_m = int(np.clip(int(preset_params.get("rmo_metallic_u8", 0)), 0, 255))
                    smask = _load_spec_mask_u8(min(tw2, 512), min(th2, 512))
                    if smask is not None:
                        sh_m, sw_m = smask.shape
                        rmo_rgba = np.empty((sh_m, sw_m, 4), dtype=np.uint8)
                        # Higher specular mask -> tighter roughness around preset target
                        s01 = smask.astype(np.float32) / 255.0
                        r_mod = np.clip(rmo_r * (1.28 - 0.52 * s01), 10.0, 248.0).astype(np.uint8)
                        rmo_rgba[:, :, 0] = r_mod
                        rmo_rgba[:, :, 1] = rmo_m
                        rmo_rgba[:, :, 2] = 255
                        rmo_rgba[:, :, 3] = 0
                    else:
                        rmo_rgba = np.full((64, 64, 4), [rmo_r, rmo_m, 255, 0], dtype=np.uint8)
                else:
                    rmo_rgba = np.full((64, 64, 4), [42, 0, 255, 255], dtype=np.uint8)

                preset_em_def = preset_params.get("emissive_anim_defaults") if preset_wants_native_latex else None
                if glow_rgba_for_native is not None:
                    gh, gw = glow_rgba_for_native.shape[:2]
                    gtw, gth = _pow2_fit(gw, gh, 1024)
                    em_rgba = (
                        np.array(
                            Image.fromarray(glow_rgba_for_native, mode="RGBA").resize((gtw, gth), Image.Resampling.LANCZOS),
                            dtype=np.uint8,
                        )
                        if (gtw, gth) != (gw, gh)
                        else glow_rgba_for_native.copy()
                    )
                    em_rgba[:, :, 3] = 255
                elif isinstance(preset_em_def, dict):
                    em_rgba = np.full((64, 64, 4), [255, 255, 255, 255], dtype=np.uint8)
                else:
                    em_rgba = np.full((64, 64, 4), [0, 0, 0, 255], dtype=np.uint8)

                eff_scale = (
                    float(preset_params.get("base_alpha_scale", mcfg.latex_base_alpha_scale))
                    if preset_wants_native_latex
                    else (1.0 if (matches_latex_cfg and samp_min_a >= 245 and mcfg.latex_base_alpha_scale >= 0.99) else mcfg.latex_base_alpha_scale)
                )
                latex_em_anim: EmissiveAnimParams | None = None
                if glow_rgba_for_native is not None:
                    latex_em_anim = _make_emissive_anim_params(
                        mcfg_eff,
                        emissive_rgb=(1.0, 1.0, 1.0) if glow_is_precolored else (emissive_color_out or (0.2, 0.9, 1.0)),
                        emissive_intensity=max(1.25, float(emissive_intensity_out or 0.65) * 1.8),
                        has_emissive_tex=True,
                    )
                elif isinstance(preset_em_def, dict):
                    fb_rgb = preset_em_def.get("fallback_emissive_rgb", (0.25, 0.9, 1.0))
                    wdir = preset_em_def.get("wave_dir", (0.25, 1.0))
                    latex_em_anim = EmissiveAnimParams(
                        mode=str(preset_em_def.get("mode", "pulse_wave")),
                        pulse_speed=float(preset_em_def.get("pulse_speed", 2.4)),
                        pulse_min=float(preset_em_def.get("pulse_min", 0.35)),
                        wave_speed=float(preset_em_def.get("wave_speed", 0.85)),
                        wave_freq=float(preset_em_def.get("wave_freq", 4.5)),
                        wave_dir=(float(wdir[0]), float(wdir[1])),
                        wave_strength=float(preset_em_def.get("wave_strength", 0.65)),
                        emissive_rgb=(float(fb_rgb[0]), float(fb_rgb[1]), float(fb_rgb[2])),
                        emissive_intensity=float(preset_em_def.get("emissive_intensity", 1.25)) * emissive_gain,
                        has_emissive_tex=False,
                        toc_intensity=float(getattr(mcfg, "emissive_toc_intensity", 0.0)),
                    )

                final_l_params = (
                    _make_latex_params_from_preset(
                        mcfg,
                        preset_params,
                        base_alpha_override=eff_scale,
                        emissive_anim=latex_em_anim,
                    )
                    if preset_wants_native_latex
                    else _make_latex_params(mcfg, base_alpha_override=eff_scale, emissive_anim=latex_em_anim)
                )
                translucent_spec = {
                    "kind": "native_latex",
                    "preset": active_preset.name if preset_wants_native_latex and active_preset else "latex",
                    "albedo_rgba": alb_res,
                    "rmo_rgba": rmo_rgba,
                    "normal_rgba": n_res,
                    "emissive_rgba": em_rgba,
                    "alpha_rgba": alpha_rgba,
                    "params": final_l_params,
                }
                emissive_color_out = None
                emissive_intensity_out = 0.0
                glow_stem = None
                use_uniform_selfillum = False
                diag.append(
                    f"HD2 native_latex premultiplied shader queued "
                    f"(preset={translucent_spec['preset']}, {tw2}x{th2}, p50_a={samp_p50_a:.0f}, "
                    f"min_a={samp_min_a}, edge={final_l_params.edge_alpha:.2f}, coat_r={final_l_params.clearcoat_roughness:.2f}"
                    + (f", irid={final_l_params.iridescence_strength:.2f}" if final_l_params.iridescence_strength > 0 else "")
                    + (f", velvet={final_l_params.velvet_scatter:.2f}" if final_l_params.velvet_scatter > 0 else "")
                    + (f", scanlines={final_l_params.scanline_density:.0f}" if final_l_params.scanline_density > 0 else "")
                    + (f", anim={latex_em_anim.normalized_mode()}" if latex_em_anim else "")
                    + (f", cam_cull={final_l_params.camera_cull_distance_m:.2f}m" if final_l_params.camera_cull_distance_m > 0.0 else "")
                    + ")"
                )
        elif active_preset is not None and active_preset.kind == "advanced_pbr" and not wants_alpha:
            # Zero-prereq HD2 `advanced.material` PBR upgrade (patent_leather, leather, velvet, satin,
            # chrome_metal, brushed_metal, porcelain, cyber_glitch) with real Skyrim diffuse + tangent normal
            # + per-pixel `_m`/`_s`/`_n.alpha` specular/metallic modulation!
            t_cap = min(mcfg.max_texture_size, 2048)
            th, tw = diff_rgba.shape[:2]
            tw2, th2 = _pow2_fit(tw, th, t_cap)
            alb_res = (
                np.array(Image.fromarray(diff_rgba, mode="RGBA").resize((tw2, th2), Image.Resampling.LANCZOS), dtype=np.uint8)
                if (tw2, th2) != (tw, th)
                else diff_rgba.copy()
            )
            alb_gain = float(preset_params.get("albedo_gain", 1.0))
            if abs(alb_gain - 1.0) > 1e-3:
                alb_res[:, :, :3] = np.clip(alb_res[:, :, :3].astype(np.float32) * alb_gain, 0.0, 255.0).astype(np.uint8)

            # Emissive mask goes into AlbedoEmissive alpha channel (`slot 5`)
            has_pbr_em = bool(
                emissive_intensity_out > 0.0
                or float(preset_params.get("emissive_intensity", 0.0)) > 0.0
            )
            if glow_rgba_for_native is not None:
                em_m = (
                    np.array(
                        Image.fromarray(glow_rgba_for_native[:, :, :3].max(axis=2), mode="L").resize((tw2, th2), Image.Resampling.LANCZOS),
                        dtype=np.uint8,
                    )
                    if (glow_rgba_for_native.shape[1], glow_rgba_for_native.shape[0]) != (tw2, th2)
                    else glow_rgba_for_native[:, :, :3].max(axis=2)
                )
                alb_res[:, :, 3] = em_m
            elif float(preset_params.get("glitch_amount", 0.0)) > 0.0:
                # Subtle luminance-driven emissive mask so cyber_glitch lights up trim lines without blowing out whole garment
                luma = (
                    0.299 * alb_res[:, :, 0].astype(np.float32)
                    + 0.587 * alb_res[:, :, 1].astype(np.float32)
                    + 0.114 * alb_res[:, :, 2].astype(np.float32)
                )
                alb_res[:, :, 3] = np.clip((luma - 90.0) * 1.4, 24.0, 220.0).astype(np.uint8)
            elif use_uniform_selfillum and emissive_intensity_out > 0.0:
                alb_res[:, :, 3] = 255
            else:
                alb_res[:, :, 3] = 0

            # NAR (`slot 2`): [Nx, Ny, AO=255, Roughness_u8]
            ntw, nth = _pow2_fit(tw2, th2, min(mcfg.max_texture_size, 1024))
            smask = _load_spec_mask_u8(ntw, nth)
            base_rough = float(np.clip(float(preset_params.get("roughness", 0.35)), 0.04, 0.96))
            if smask is not None and bool(preset_params.get("roughness_from_mask", True)):
                s01 = smask.astype(np.float32) / 255.0
                # Bright specular mask -> lower roughness; dark mask -> slightly higher roughness
                r_map = np.clip(base_rough * (1.30 - 0.58 * s01), 0.04, 0.96)
                rough_u8_map = np.clip(np.round(r_map * 255.0), 10, 250).astype(np.uint8)
            else:
                rough_u8_map = np.full((nth, ntw), int(np.clip(round(base_rough * 255.0), 10, 250)), dtype=np.uint8)

            if norm_clean_for_translucent is not None:
                nar_res = (
                    np.array(
                        Image.fromarray(norm_clean_for_translucent, mode="RGBA").resize((ntw, nth), Image.Resampling.LANCZOS),
                        dtype=np.uint8,
                    )
                    if (norm_clean_for_translucent.shape[1], norm_clean_for_translucent.shape[0]) != (ntw, nth)
                    else norm_clean_for_translucent.copy()
                )
            else:
                nar_res = np.full((nth, ntw, 4), [128, 128, 255, 255], dtype=np.uint8)
            nar_res[:, :, 2] = 255  # Clean AO
            nar_res[:, :, 3] = rough_u8_map

            # IlluminateData / Metallic (`slot 3`)
            base_metal = float(np.clip(float(preset_params.get("metallic", 0.0)), 0.0, 1.0))
            if smask is not None and bool(preset_params.get("metallic_from_mask", False)) and base_metal > 0.05:
                s01 = smask.astype(np.float32) / 255.0
                m_map = np.clip(base_metal * (0.45 + 0.55 * s01), 0.0, 1.0)
                met_u8_map = np.clip(np.round(m_map * 255.0), 0, 255).astype(np.uint8)
                met_res = np.empty((nth, ntw, 4), dtype=np.uint8)
                met_res[:, :, 0] = met_u8_map
                met_res[:, :, 1] = met_u8_map
                met_res[:, :, 2] = met_u8_map
                met_res[:, :, 3] = 255
            else:
                m_u8 = int(np.clip(round(base_metal * 255.0), 0, 255))
                met_res = np.full((64, 64, 4), [m_u8, m_u8, m_u8, 255], dtype=np.uint8)

            pbr_vars = {
                "clearcoat_intensity": float(preset_params.get("clearcoat_intensity", 0.0)),
                "clearcoat_roughness": float(preset_params.get("clearcoat_roughness", 0.15)),
                "clearcoat_normal_mix": float(preset_params.get("clearcoat_normal_mix", 0.0)),
                "subsurface_intensity": float(preset_params.get("subsurface_intensity", 0.0)),
                "subsurface_wrap": float(preset_params.get("subsurface_wrap", 0.0)),
                "subsurface_diffusion": float(preset_params.get("subsurface_diffusion", 0.7)),
                "subsurface_thickness": float(preset_params.get("subsurface_thickness", 0.0)),
                "detail_leather_intensity": float(preset_params.get("detail_leather_intensity", 0.0)),
                "detail_leather_tiler": float(preset_params.get("detail_leather_tiler", 0.0)),
                "detail_leather_curv": float(preset_params.get("detail_leather_curv", 0.0)),
                "detail_porcelain_intensity": float(preset_params.get("detail_porcelain_intensity", 0.0)),
                "detail_porcelain_tiler": float(preset_params.get("detail_porcelain_tiler", 0.0)),
                "detail_porcelain_curv": float(preset_params.get("detail_porcelain_curv", 0.0)),
                "micro_ao_intensity": float(preset_params.get("micro_ao_intensity", 0.25)),
                "glitch_amount": float(preset_params.get("glitch_amount", 0.0)),
                "glitch_speed": float(preset_params.get("glitch_speed", 0.0)),
                "glitch_gridsize": float(preset_params.get("glitch_gridsize", 0.0)),
                "glitch_color": tuple(float(c) for c in preset_params.get("glitch_color", (0.0, 0.0, 0.0))),  # type: ignore[arg-type]
                "emissive_animation": float(preset_params.get("emissive_animation", 0.0)),
                "emissive_wave_speed": float(preset_params.get("emissive_wave_speed", 1.0)),
                "emissive_wave_size": float(preset_params.get("emissive_wave_size", 1.0)),
                "emissive_wave_gradient": float(preset_params.get("emissive_wave_gradient", 0.5)),
                "emissive_color": tuple(
                    float(c)
                    for c in (
                        emissive_color_out
                        if emissive_color_out is not None
                        else preset_params.get("emissive_color", (1.0, 1.0, 1.0))  # type: ignore[arg-type]
                    )
                ),
                "emissive_intensity": (
                    float(emissive_intensity_out)
                    if emissive_intensity_out > 0.0
                    else (float(preset_params.get("emissive_intensity", 0.0)) * emissive_gain if has_pbr_em else 0.0)
                ),
                "tint_color": tuple(float(c) for c in preset_params.get("tint_color", (1.0, 1.0, 1.0))),  # type: ignore[arg-type]
            }
            translucent_spec = {
                "kind": "advanced_pbr",
                "preset": active_preset.name,
                "nar_rgba": nar_res,
                "met_rgba": met_res,
                "alb_rgba": alb_res,
                "vars": pbr_vars,
            }
            emissive_color_out = None
            emissive_intensity_out = 0.0
            glow_stem = None
            use_uniform_selfillum = False
            diag.append(
                f"HD2 advanced_pbr preset '{active_preset.name}' queued "
                f"({tw2}x{th2}, rough={base_rough:.2f}, metal={base_metal:.2f}, "
                f"cc={pbr_vars['clearcoat_intensity']:.2f}, sss={pbr_vars['subsurface_intensity']:.2f}"
                + (", spec_mask=yes" if smask is not None else "")
                + (f", glitch={pbr_vars['glitch_amount']:.2f}" if float(pbr_vars["glitch_amount"]) > 0 else "")  # type: ignore[arg-type]
                + ")"
            )
        elif active_preset is not None and active_preset.kind == "native_anim_emissive" and not wants_alpha:
            # Explicit or inferred opaque GPU-animated neon preset (`neon_pulse`, `neon_wave`, `neon_rainbow`, `neon_flicker`)
            op_alb = _resize_rgba(diff_rgba, min(mcfg.max_texture_size, 1024)).copy()
            op_alb[:, :, 3] = 255
            rough_u8 = int(np.clip(int(preset_params.get("roughness_u8", 54)), 10, 248))
            metal_u8 = int(np.clip(int(preset_params.get("metallic_u8", 20)), 0, 255))
            op_rmo = np.full((64, 64, 4), [metal_u8, rough_u8, 255, 0], dtype=np.uint8)
            if norm_clean_for_translucent is not None:
                op_nrm = _resize_rgba(norm_clean_for_translucent, min(mcfg.max_texture_size, 1024)).copy()
                op_nrm[:, :, 2] = rough_u8
                op_nrm[:, :, 3] = 255
            else:
                op_nrm = np.full((64, 64, 4), [128, 128, rough_u8, 255], dtype=np.uint8)
            if glow_rgba_for_native is not None:
                op_ems = glow_rgba_for_native.copy()
                op_ems[:, :, 3] = 255
                op_em_rgb = (1.0, 1.0, 1.0) if glow_is_precolored else (emissive_color_out or (1.0, 1.0, 1.0))
            else:
                # Derive glowing accents from bright/saturated areas of diffuse when source NIF has no _g.dds
                op_ems = op_alb.copy()
                op_em_rgb = emissive_color_out or tuple(float(c) for c in preset_params.get("fallback_emissive_rgb", (1.0, 1.0, 1.0)))  # type: ignore[arg-type]
            wdir = preset_params.get("wave_dir", (0.25, 1.0))
            op_anim = EmissiveAnimParams(
                mode=str(preset_params.get("anim_mode", "pulse_wave")),
                pulse_speed=float(preset_params.get("pulse_speed", mcfg.emissive_pulse_speed)),
                pulse_min=float(preset_params.get("pulse_min", mcfg.emissive_pulse_min)),
                wave_speed=float(preset_params.get("wave_speed", mcfg.emissive_wave_speed)),
                wave_freq=float(preset_params.get("wave_freq", mcfg.emissive_wave_freq)),
                wave_dir=(float(wdir[0]), float(wdir[1])),  # type: ignore[index]
                wave_strength=float(preset_params.get("wave_strength", mcfg.emissive_wave_strength)),
                emissive_rgb=(float(op_em_rgb[0]), float(op_em_rgb[1]), float(op_em_rgb[2])),
                emissive_intensity=float(
                    emissive_intensity_out
                    if emissive_intensity_out > 0.0
                    else float(preset_params.get("emissive_intensity", 2.2)) * emissive_gain
                ),
                has_emissive_tex=True,
                toc_intensity=float(getattr(mcfg, "emissive_toc_intensity", 0.0)),
            )
            translucent_spec = {
                "kind": "native_anim_emissive",
                "preset": active_preset.name,
                "albedo_rgba": op_alb,
                "rmo_rgba": op_rmo,
                "normal_rgba": op_nrm,
                "emissive_rgba": op_ems,
                "params": op_anim,
            }
            diag.append(
                f"HD2 native_anim_emissive preset '{active_preset.name}' queued "
                f"(mode={op_anim.normalized_mode()}, em={op_anim.emissive_intensity:.2f})"
            )
        elif is_sheer_weave_cup and not is_face and sh.shader_type != 5:
            translucent_spec = {
                "kind": "glossy_latex",
                "base_color_rgb": (10, 11, 13),
                "roughness_u8": 38,
                "metallic_u8": 0,
                "clearcoat_intensity": 0.85,
                "clearcoat_roughness": 0.10,
            }
            emissive_color_out = None
            emissive_intensity_out = 0.0
            glow_stem = None
            use_uniform_selfillum = False
            diag.append("HD2 custom glossy_latex advanced.material queued (rough=0.15, clearcoat=0.85, zero pattern)")
        elif is_translucent_net and not is_face and sh.shader_type != 5:
            # Decode full-res diffuse (up to 2048px) so thin 2px honeycomb lines stay razor-sharp!
            raw_net_rgba = diff_rgba
            if diff_path is not None:
                try:
                    raw_net_rgba = self.decoder.decode(diff_path, linear=False)
                except Exception:
                    raw_net_rgba = diff_rgba
            th, tw = raw_net_rgba.shape[:2]
            tw2, th2 = _pow2_fit(tw, th, 2048)
            rgb_src = raw_net_rgba[:, :, :3].astype(np.float32)
            a_src = raw_net_rgba[:, :, 3]
            mx_src = raw_net_rgba[:, :, :3].max(axis=2)
            vis_m = (mx_src >= 22) | (a_src >= 200)
            is_fine_line = (mx_src >= 22) & (a_src < 200)
            # Gently lift dark-teal/cyan honeycomb lines so they pop cleanly as crisp blue mesh
            rgb_boost = rgb_src.copy()
            rgb_boost[is_fine_line] = np.clip(rgb_boost[is_fine_line] * 1.85 + np.array([8.0, 30.0, 34.0], dtype=np.float32), 0.0, 255.0)
            rgb_u8 = _dilate_visible_rgb(np.clip(np.round(rgb_boost), 0, 255).astype(np.uint8), vis_m, passes=3)
            a_bin = np.where(vis_m, 255, 0).astype(np.uint8)
            if (tw2, th2) != (tw, th):
                rgb_res = np.array(Image.fromarray(rgb_u8, mode="RGB").resize((tw2, th2), Image.Resampling.LANCZOS), dtype=np.uint8)
                a_res = np.array(Image.fromarray(a_bin, mode="L").resize((tw2, th2), Image.Resampling.BILINEAR), dtype=np.uint8)
                # Use 64 threshold after downscale so thin 2px honeycomb lines remain 100% continuous
                a_res = np.where(a_res >= 64, 255, 0).astype(np.uint8)
            else:
                rgb_res = rgb_u8
                a_res = a_bin

            base_col_rgba = np.empty((th2, tw2, 4), dtype=np.uint8)
            base_col_rgba[:, :, :3] = rgb_res
            base_col_rgba[:, :, 3] = 255

            opac_rgba = np.empty((th2, tw2, 4), dtype=np.uint8)
            opac_rgba[:, :, 0] = a_res
            opac_rgba[:, :, 1] = a_res
            opac_rgba[:, :, 2] = a_res
            opac_rgba[:, :, 3] = a_res

            # Use the garment's real tangent normal map (with satin roughness ~0.32) so wrinkles match PVC base
            if norm_clean_for_translucent is not None:
                nh, nw = norm_clean_for_translucent.shape[:2]
                ntw, nth = _pow2_fit(nw, nh, 1024)
                n_arr = (
                    np.array(Image.fromarray(norm_clean_for_translucent, mode="RGBA").resize((ntw, nth), Image.Resampling.LANCZOS), dtype=np.uint8)
                    if (ntw, nth) != (nw, nh)
                    else norm_clean_for_translucent.copy()
                )
                n_arr[:, :, 3] = 82  # Satin PVC-mesh roughness (~0.32)
            else:
                n_arr = np.full((64, 64, 4), [128, 128, 255, 82], dtype=np.uint8)

            translucent_spec = {
                "kind": "alphaclip",
                "base_color_rgba": base_col_rgba,
                "opacity_mask_rgba": opac_rgba,
                "normal_rough_rgba": n_arr,
                "opacity_threshold": 0.5,
            }
            emissive_color_out = None
            emissive_intensity_out = 0.0
            glow_stem = None
            use_uniform_selfillum = False
            diag.append(
                f"HD2 patterned mesh-net shell upgraded to {tw2}x{th2} full-RGB alphaclip "
                f"(cov={float((a_res >= 128).mean()) * 100:.1f}%, Dirt=0)"
            )
        elif (
            sh.has_alpha_blend
            and not sh.has_alpha_test
            and not wants_alpha
            and not is_special_alpha
            and not is_face
            and not is_sheer_weave_cup
            and sh.shader_type != 5
            and samp_min_a >= 64
            and samp_p50_a <= 185.0
        ):
            t_max = min(mcfg.max_texture_size, 1024)
            a_img = Image.fromarray(orig_alpha_u8, mode="L")
            th, tw = orig_alpha_u8.shape[:2]
            tw2, th2 = _pow2_fit(tw, th, t_max)
            if (tw2, th2) != (tw, th):
                a_res = np.array(a_img.resize((tw2, th2), Image.Resampling.LANCZOS), dtype=np.uint8)
            else:
                a_res = orig_alpha_u8
            nro = np.empty((th2, tw2, 4), dtype=np.uint8)
            if norm_clean_for_translucent is not None:
                nh, nw = norm_clean_for_translucent.shape[:2]
                if (nw, nh) != (tw2, th2):
                    n_res = np.array(
                        Image.fromarray(norm_clean_for_translucent, mode="RGBA").resize((tw2, th2), Image.Resampling.LANCZOS),
                        dtype=np.uint8,
                    )
                else:
                    n_res = norm_clean_for_translucent
                nro[:, :, 0] = n_res[:, :, 0]
                nro[:, :, 1] = n_res[:, :, 1]
            else:
                nro[:, :, 0] = 128
                nro[:, :, 1] = 128
            nro[:, :, 2] = 64  # Glossy-satin smoky PVC film roughness (~0.25)
            nro[:, :, 3] = a_res

            raw_rgb = samp_rgb_mean if samp_rgb_mean is not None else (pcol[0] / 255.0, pcol[1] / 255.0, pcol[2] / 255.0)
            rgb_arr = np.array(raw_rgb, dtype=np.float32)
            # Keep smoky cool slate/charcoal tint visible inside HD2's translucent glass shader
            # (near-zero BaseColor vanishes; 0.045..0.075 renders crisp cool smoked translucent vinyl!)
            tint_lin = np.power(np.clip(rgb_arr, 0.0, 1.0), 1.5)
            if float(rgb_arr.max()) < 0.32:
                luma = float(0.299 * tint_lin[0] + 0.587 * tint_lin[1] + 0.114 * tint_lin[2])
                tint_lin = 0.65 * np.array([luma, luma, luma], dtype=np.float32) + 0.35 * tint_lin
                if float(tint_lin.max()) < 0.055:
                    tint_lin = np.array([0.042, 0.058, 0.064], dtype=np.float32)
            elif float(tint_lin.max()) > 0.55:
                # Subdue neon-bright cyan translucent accents (e.g. `EFR_Glove.t`) so they don't glare
                tint_lin = tint_lin * 0.50
            base_col = (
                float(np.clip(tint_lin[0], 0.030, 1.0)),
                float(np.clip(tint_lin[1], 0.036, 1.0)),
                float(np.clip(tint_lin[2], 0.040, 1.0)),
            )
            med_a_01 = max(samp_p50_a / 255.0, 0.25)
            opacity_base = float(np.clip(0.38 / med_a_01, 0.42, 0.72))
            rough_base = 0.22
            spec_base = 0.30
            translucent_spec = {
                "kind": "translucent",
                "base_color_rgb": base_col,
                "opacity_base": opacity_base,
                "roughness_base": rough_base,
                "specular_base": spec_base,
                "normal_rough_opacity_rgba": nro,
            }
            emissive_color_out = None
            emissive_intensity_out = 0.0
            glow_stem = None
            use_uniform_selfillum = False
            diag.append(
                f"HD2 translucent shader queued (smoky_pvc, p50_a={samp_p50_a:.0f}, "
                f"opacity_base={opacity_base:.2f}, rough={rough_base:.2f}, spec={spec_base:.2f}, "
                f"base_color={tuple(round(c, 3) for c in base_col)})"
            )
        elif (
            sh.has_alpha_test
            and not sh.has_alpha_blend
            and wants_alpha
            and not is_special_alpha
            and not is_face
            and sh.shader_type != 5
            and low_frac >= 0.94
        ):
            # Ultra-sparse alpha-test cutout decals (>94% transparent, e.g. printed jacket lettering `j2`/`g2`):
            # Synthesize a true depth-writing, full-RGB, zero-dirt `alphaclip.material` with dilated visible RGB!
            t_max = min(mcfg.max_texture_size, 1024)
            th, tw = orig_alpha_u8.shape[:2]
            tw2, th2 = _pow2_fit(tw, th, t_max)
            a_thr = max(sh.alpha_threshold, 64)
            vis_m = orig_alpha_u8 >= a_thr
            rgb_work = _dilate_visible_rgb(diff_rgba[:, :, :3], vis_m, passes=3)

            a_bin = np.where(vis_m, 255, 0).astype(np.uint8)
            if (tw2, th2) != (tw, th):
                rgb_res = np.array(Image.fromarray(rgb_work, mode="RGB").resize((tw2, th2), Image.Resampling.LANCZOS), dtype=np.uint8)
                a_res = np.array(Image.fromarray(a_bin, mode="L").resize((tw2, th2), Image.Resampling.BILINEAR), dtype=np.uint8)
                a_res = np.where(a_res >= 96, 255, 0).astype(np.uint8)
            else:
                rgb_res = rgb_work
                a_res = a_bin

            base_col_rgba = np.empty((th2, tw2, 4), dtype=np.uint8)
            base_col_rgba[:, :, :3] = rgb_res
            base_col_rgba[:, :, 3] = 255

            opac_rgba = np.empty((th2, tw2, 4), dtype=np.uint8)
            opac_rgba[:, :, 0] = a_res
            opac_rgba[:, :, 1] = a_res
            opac_rgba[:, :, 2] = a_res
            opac_rgba[:, :, 3] = a_res

            # Small 64x64 flat satin normal/roughness map (128,128,255, roughness=110 ~0.43)
            flat_nrm_rgba = np.empty((64, 64, 4), dtype=np.uint8)
            flat_nrm_rgba[:, :, 0] = 128
            flat_nrm_rgba[:, :, 1] = 128
            flat_nrm_rgba[:, :, 2] = 255
            flat_nrm_rgba[:, :, 3] = 110

            cutout_tex_low = (sh.diffuse_path or "").lower()
            cutout_wants_emissive = bool(
                mcfg_eff.native_animated_emissive
                and str(mcfg_eff.emissive_anim_mode or "none").strip().lower() != "none"
                and (
                    (sh.emissive_mult > 0.25 and max(sh.emissive_color) > 0.15)
                    or any(k in cutout_tex_low for k in ("glow", "title", "emissive", "neon"))
                )
            )
            if cutout_wants_emissive:
                ec_raw = np.array(sh.emissive_color, dtype=np.float32)
                pk = float(ec_raw.max())
                ec_norm = (
                    (float(ec_raw[0] / pk), float(ec_raw[1] / pk), float(ec_raw[2] / pk))
                    if pk > 0.15
                    else (1.0, 1.0, 1.0)
                )
                cutout_em_int = float(np.clip(max(sh.emissive_mult, 1.0) * 1.35, 1.20, 2.40))
                cutout_anim = _make_emissive_anim_params(
                    mcfg_eff,
                    emissive_rgb=ec_norm,
                    emissive_intensity=cutout_em_int,
                    has_emissive_tex=True,
                    cutout_threshold=0.45,
                )
                cutout_nrm = np.full((64, 64, 4), [128, 128, 255, 255], dtype=np.uint8)
                cutout_rmo = np.full((64, 64, 4), [96, 0, 255, 255], dtype=np.uint8)
                translucent_spec = {
                    "kind": "native_cutout_emissive",
                    "albedo_rgba": base_col_rgba,
                    "rmo_rgba": cutout_rmo,
                    "normal_rgba": cutout_nrm,
                    "emissive_rgba": base_col_rgba,
                    "alpha_rgba": opac_rgba,
                    "params": _make_latex_params(
                        mcfg_eff,
                        base_alpha_override=1.0,
                        emissive_anim=cutout_anim,
                        cutout_alpha_threshold=0.45,
                    ),
                }
                diag.append(
                    f"HD2 sparse cutout decal upgraded to animated native_cutout_emissive "
                    f"(cov={(1.0 - low_frac) * 100:.2f}%, em={cutout_em_int:.2f}, anim={cutout_anim.normalized_mode() if cutout_anim else 'none'})"
                )
            else:
                translucent_spec = {
                    "kind": "alphaclip",
                    "base_color_rgba": base_col_rgba,
                    "opacity_mask_rgba": opac_rgba,
                    "normal_rough_rgba": flat_nrm_rgba,
                    "opacity_threshold": 0.5,
                }
                diag.append(
                    f"HD2 sparse cutout decal upgraded to full-RGB depth-writing alphaclip "
                    f"(cov={(1.0 - low_frac) * 100:.2f}%, Dirt=0)"
                )

        # 8C. Upgrade opaque glowing cyber/tech materials (`advanced` with emissive > 0) to
        # native DXBC opaque carrier `0x8798da02f15ceb89` for GPU realtime pulse/wave animation.
        if (
            translucent_spec is None
            and mcfg_eff.native_animated_emissive
            and str(mcfg_eff.emissive_anim_mode or "none").strip().lower() != "none"
            and emissive_intensity_out > 0.0
            and emissive_color_out is not None
            and not is_face
            and sh.shader_type != 5
        ):
            op_alb = _resize_rgba(diff_rgba, min(mcfg.max_texture_size, 1024)).copy()
            op_alb[:, :, 3] = 255
            rough_u8 = 58 if use_uniform_selfillum else 90
            op_rmo = np.full((64, 64, 4), [0, rough_u8, 255, 0], dtype=np.uint8)
            if norm_clean_for_translucent is not None:
                op_nrm = _resize_rgba(norm_clean_for_translucent, min(mcfg.max_texture_size, 1024)).copy()
                op_nrm[:, :, 2] = rough_u8
                op_nrm[:, :, 3] = 255
            else:
                op_nrm = np.full((64, 64, 4), [128, 128, rough_u8, 255], dtype=np.uint8)
            if glow_rgba_for_native is not None:
                op_ems = glow_rgba_for_native.copy()
                op_ems[:, :, 3] = 255
                op_em_rgb = (1.0, 1.0, 1.0) if glow_is_precolored else emissive_color_out
            else:
                op_ems = np.full((64, 64, 4), [255, 255, 255, 255], dtype=np.uint8)
                op_em_rgb = emissive_color_out
            op_anim = _make_emissive_anim_params(
                mcfg_eff,
                emissive_rgb=op_em_rgb,
                emissive_intensity=float(emissive_intensity_out),
                has_emissive_tex=True,
            )
            translucent_spec = {
                "kind": "native_anim_emissive",
                "albedo_rgba": op_alb,
                "rmo_rgba": op_rmo,
                "normal_rgba": op_nrm,
                "emissive_rgba": op_ems,
                "params": op_anim,
            }
            diag.append(
                f"HD2 opaque emissive upgraded to native_anim_emissive "
                f"(em={emissive_intensity_out:.2f}, anim={op_anim.normalized_mode() if op_anim else 'none'})"
            )

        # 9. Build VMT text tailored to HD2ModManager's SourceMaterialConverter & VmtDocument!
        vmt_text = self._build_vmt_text(
            diff_stem=diff_stem,
            bump_stem=bump_stem,
            glow_stem=glow_stem,
            wants_alpha=wants_alpha,
            alpha_ref=alpha_ref,
            is_semi_transparent=is_semi_transparent,
            is_double_sided=sh.is_double_sided,
            use_uniform_selfillum=use_uniform_selfillum,
        )
        compiled_out = CompiledMaterial(
            name=mat_name,
            vmt_text=vmt_text,
            textures=textures,
            diagnostics=diag,
            preview_color=pcol,
            diffuse_rgba=diff_rgba,
            emissive_color=emissive_color_out,
            emissive_intensity=emissive_intensity_out,
            translucent_spec=translucent_spec,
        )
        if can_dedup:
            self._compiled_cache[dedup_key] = compiled_out
        return compiled_out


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


# Stingray HD2 `translucent` Material (`Parent=0x84e5de1cc6b74ada`) shader variable IDs
_HD2_VAR_DIRT_GLOBAL_AMOUNT = 0xA3351311
_HD2_VAR_OPACITY_BASE = 0xAB58E70D
_HD2_VAR_ROUGHNESS_BASE = 0x4DEC56F9
_HD2_VAR_SPECULAR_BASE = 0x393CF79E
_HD2_VAR_TRANSLUCENT_BASE_COLOR = 0xCB577B8F


def _build_dx10_rgba8_dds(rgba: np.ndarray) -> bytes:
    """Build a minimal valid 148-byte DX10 DDS (`R8G8B8A8_UNORM`, dxgi=28, 1 mip) + pixel bytes."""
    h, w, _ = rgba.shape
    hdr = bytearray(148)
    hdr[0:4] = b"DDS "
    # dwSize=124, dwFlags=CAPS|HEIGHT|WIDTH|PIXELFORMAT|PITCH (0x100F), height, width, pitch=w*4, depth=1, mipCount=1
    struct.pack_into("<7I", hdr, 4, 124, 0x100F, h, w, w * 4, 1, 1)
    # DDS_PIXELFORMAT at offset 76: dwSize=32, dwFlags=DDPF_FOURCC(4), dwFourCC='DX10'
    struct.pack_into("<II4s", hdr, 76, 32, 4, b"DX10")
    # dwCaps at offset 108: DDSCAPS_TEXTURE (0x1000)
    struct.pack_into("<I", hdr, 108, 0x1000)
    # DX10 header at offset 128: dxgiFormat=28 (R8G8B8A8_UNORM), dim=TEXTURE2D(3), miscFlag=0, arraySize=1, miscFlags2=0
    struct.pack_into("<5I", hdr, 128, 28, 3, 0, 1, 0)
    return bytes(hdr) + np.ascontiguousarray(rgba, dtype=np.uint8).tobytes()


def _encode_rgba_to_hd2_texture(
    rgba: np.ndarray,
    texconv_exe: Path | None,
    cache_dir: Path | None,
    tag: str,
    srgb: bool = False,
) -> tuple[bytes, bytes]:
    """Encode `(H, W, 4)` uint8 RGBA into Stingray `(toc_340B, gpu_bytes)`.

    Uses `texconv.exe -f BC7_UNORM(_SRGB) -m 1 -dx10 -y` when available (matching HD2ModManager
    `Hd2TextureAsset.WriteToc()`), falling back to uncompressed DX10 `R8G8B8A8_UNORM(_SRGB)`.
    """
    dds_bytes: bytes | None = None
    bc7_fmt = "BC7_UNORM_SRGB" if srgb else "BC7_UNORM"
    if texconv_exe is not None and texconv_exe.is_file() and cache_dir is not None:
        src_dir = cache_dir / "_bc7_src"
        src_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        raw_src = bytearray(_build_dx10_rgba8_dds(rgba))
        if srgb:
            struct.pack_into("<I", raw_src, 128, 29)  # DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        src_dds = src_dir / f"{tag}.dds"
        out_dds = cache_dir / f"{tag}.dds"
        src_dds.write_bytes(raw_src)
        cmd = [
            str(texconv_exe),
            "-f", bc7_fmt,
            "-m", "1",
            "-dx10",
            "-y",
            "-nologo",
            "-o", str(cache_dir),
            str(src_dds),
        ]
        if srgb:
            cmd.insert(1, "-srgb")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode == 0 and out_dds.is_file():
            raw = out_dds.read_bytes()
            if len(raw) > 148 and raw[0:4] == b"DDS " and raw[84:88] == b"DX10":
                dds_bytes = raw
    if dds_bytes is None:
        raw_fb = bytearray(_build_dx10_rgba8_dds(rgba))
        if srgb:
            struct.pack_into("<I", raw_fb, 128, 29)  # DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        dds_bytes = bytes(raw_fb)

    # Exact 340-byte Stingray Texture TOC layout (`Hd2TextureAsset.WriteToc`):
    # u32 UnkId(0), u32 Unk1(0), u32 Unk2(0xFFFFFFFF), 15*12B zeroed mip table, 148B DX10 DDS header
    toc = bytearray(340)
    struct.pack_into("<III", toc, 0, 0, 0, 0xFFFFFFFF)
    toc[192:340] = dds_bytes[:148]
    return bytes(toc), dds_bytes[148:]


def _encode_normal_rough_opacity_to_hd2_texture(
    rgba: np.ndarray,
    texconv_exe: Path | None,
    cache_dir: Path | None,
    tag: str,
) -> tuple[bytes, bytes]:
    return _encode_rgba_to_hd2_texture(rgba, texconv_exe=texconv_exe, cache_dir=cache_dir, tag=f"{tag}_nro", srgb=False)


def build_hd2_translucent_material_and_texture(
    mat_id: int,
    spec: dict[str, object],
    texconv_exe: Path | None = None,
    cache_dir: Path | None = None,
    template_path: Path | None = None,
) -> tuple[bytes, int, bytes, bytes]:
    """Synthesize a genuine HD2 Stingray `translucent.material` (`Parent=0x84e5de1cc6b74ada`)
    plus its paired `NormalXyRoughnessOpacity` (`TYPE_TEXTURE`) asset.

    Returns `(mat_toc_bytes, tex_id_u64, tex_toc_340b, tex_gpu_bytes)`.
    """
    tmpl = template_path or (
        Path(__file__).resolve().parent.parent / "third_party" / "hd2sdk_ce" / "materials" / "translucent.material"
    )
    if not tmpl.is_file():
        raise FileNotFoundError(f"HD2 translucent.material template not found at {tmpl}")

    buf = bytearray(tmpl.read_bytes())
    t_cnt = struct.unpack_from("<I", buf, 64)[0]
    v_cnt = struct.unpack_from("<I", buf, 104)[0]
    if t_cnt < 1 or len(buf) < 136 + 12 * t_cnt + 20 * v_cnt:
        raise ValueError(f"Invalid translucent.material template ({len(buf)} bytes)")

    # Deterministic unique 64-bit Stingray Texture ID derived from Material ID
    tex_digest = hashlib.blake2b(f"hd2_translucent_nro|{mat_id:016x}".encode("utf-8"), digest_size=8).digest()
    tex_id = int.from_bytes(tex_digest, "little")

    rgba = np.asarray(spec["normal_rough_opacity_rgba"], dtype=np.uint8)
    tex_toc, tex_gpu = _encode_normal_rough_opacity_to_hd2_texture(
        rgba, texconv_exe=texconv_exe, cache_dir=cache_dir, tag=f"tr_{mat_id:016x}"
    )

    # Bind TexIDs[0] (`NormalXyRoughnessOpacity`, offset 136 + 4*t_cnt)
    struct.pack_into("<Q", buf, 136 + 4 * t_cnt, tex_id)

    base_col = tuple(float(c) for c in spec["base_color_rgb"])  # type: ignore[arg-type]
    opacity_base = float(spec.get("opacity_base", 0.55))
    roughness_base = float(spec.get("roughness_base", 0.08))
    specular_base = float(spec.get("specular_base", 0.55))

    var_table_start = 136 + 12 * t_cnt
    value_area_start = var_table_start + 20 * v_cnt
    for i in range(v_cnt):
        cls, _elems, vid, off, _stride = struct.unpack_from("<5I", buf, var_table_start + 20 * i)
        at = value_area_start + off
        if vid == _HD2_VAR_DIRT_GLOBAL_AMOUNT and at + 4 <= len(buf):
            struct.pack_into("<f", buf, at, 0.0)
        elif vid == _HD2_VAR_OPACITY_BASE and at + 4 <= len(buf):
            struct.pack_into("<f", buf, at, opacity_base)
        elif vid == _HD2_VAR_ROUGHNESS_BASE and at + 4 <= len(buf):
            struct.pack_into("<f", buf, at, roughness_base)
        elif vid == _HD2_VAR_SPECULAR_BASE and at + 4 <= len(buf):
            struct.pack_into("<f", buf, at, specular_base)
        elif vid == _HD2_VAR_TRANSLUCENT_BASE_COLOR and cls >= 2 and at + 12 <= len(buf):
            struct.pack_into("<3f", buf, at, base_col[0], base_col[1], base_col[2])

    return bytes(buf), tex_id, tex_toc, tex_gpu


_HD2_VAR_OPACITY_THRESHOLD = 0x529A4AAF


def build_hd2_alphaclip_material_and_textures(
    mat_id: int,
    spec: dict[str, object],
    texconv_exe: Path | None = None,
    cache_dir: Path | None = None,
    template_path: Path | None = None,
) -> tuple[bytes, list[tuple[int, bytes, bytes]]]:
    """Synthesize a genuine HD2 Stingray `alphaclip.material` (`DirtGlobalAmount=0.0`)
    plus its 3 paired `TYPE_TEXTURE` assets:
      - slot 0: NormalXyAoRoughMap (`BC7_UNORM`)
      - slot 1: OpacityMask (`BC7_UNORM`, binary 0/255)
      - slot 2: BaseColor (`BC7_UNORM_SRGB`, color-dilated full RGB)
    """
    tmpl = template_path or (
        Path(__file__).resolve().parent.parent / "third_party" / "hd2sdk_ce" / "materials" / "alphaclip.material"
    )
    if not tmpl.is_file():
        raise FileNotFoundError(f"HD2 alphaclip.material template not found at {tmpl}")

    buf = bytearray(tmpl.read_bytes())
    t_cnt = struct.unpack_from("<I", buf, 64)[0]
    v_cnt = struct.unpack_from("<I", buf, 104)[0]
    if t_cnt < 3 or len(buf) < 136 + 12 * t_cnt + 20 * v_cnt:
        raise ValueError(f"Invalid alphaclip.material template ({len(buf)} bytes)")

    def _tid(suffix: str) -> int:
        return int.from_bytes(
            hashlib.blake2b(f"hd2_alphaclip_{suffix}|{mat_id:016x}".encode("utf-8"), digest_size=8).digest(),
            "little",
        )

    nrm_id = _tid("nrm")
    opc_id = _tid("opc")
    col_id = _tid("col")

    nrm_toc, nrm_gpu = _encode_rgba_to_hd2_texture(
        np.asarray(spec["normal_rough_rgba"], dtype=np.uint8),
        texconv_exe=texconv_exe, cache_dir=cache_dir, tag=f"ac_{mat_id:016x}_nrm", srgb=False,
    )
    opc_toc, opc_gpu = _encode_rgba_to_hd2_texture(
        np.asarray(spec["opacity_mask_rgba"], dtype=np.uint8),
        texconv_exe=texconv_exe, cache_dir=cache_dir, tag=f"ac_{mat_id:016x}_opc", srgb=False,
    )
    col_toc, col_gpu = _encode_rgba_to_hd2_texture(
        np.asarray(spec["base_color_rgba"], dtype=np.uint8),
        texconv_exe=texconv_exe, cache_dir=cache_dir, tag=f"ac_{mat_id:016x}_col", srgb=True,
    )

    tex_ids_off = 136 + 4 * t_cnt
    struct.pack_into("<Q", buf, tex_ids_off + 0, nrm_id)
    struct.pack_into("<Q", buf, tex_ids_off + 8, opc_id)
    struct.pack_into("<Q", buf, tex_ids_off + 16, col_id)

    opac_thr = float(spec.get("opacity_threshold", 0.5))
    var_table_start = 136 + 12 * t_cnt
    value_area_start = var_table_start + 20 * v_cnt
    for i in range(v_cnt):
        _cls, _elems, vid, off, _stride = struct.unpack_from("<5I", buf, var_table_start + 20 * i)
        at = value_area_start + off
        if vid == _HD2_VAR_DIRT_GLOBAL_AMOUNT and at + 4 <= len(buf):
            struct.pack_into("<f", buf, at, 0.0)
        elif vid == _HD2_VAR_OPACITY_THRESHOLD and at + 4 <= len(buf):
            struct.pack_into("<f", buf, at, opac_thr)

    return bytes(buf), [
        (nrm_id, nrm_toc, nrm_gpu),
        (opc_id, opc_toc, opc_gpu),
        (col_id, col_toc, col_gpu),
    ]


_HD2_VAR_CLEARCOAT_INTENSITY = 0xB132B95E
_HD2_VAR_CLEARCOAT_ROUGHNESS = 0x868E1F43
_HD2_VAR_CLEARCOAT_NORMAL_MIX = 0x92607599
_HD2_VAR_DETAIL_NORM_CLEARCOAT_INTENSITY = 0x77CE49FA
_HD2_VAR_SUBSURFACE_INTENSITY = 0x38DAE7BD
_HD2_VAR_SUBSURFACE_DIFFUSION = 0xD43CFC8B
_HD2_VAR_SUBSURFACE_WRAP = 0x2C9D0736
_HD2_VAR_SUBSURFACE_THICKNESS = 0x15E00526
_HD2_VAR_DETAIL_NORM_INTENSITY_LEATHER = 0x11855634
_HD2_VAR_DETAIL_NORM_TILER_LEATHER = 0xCFF8242B
_HD2_VAR_DETAIL_CURV_INTENSITY_LEATHER = 0x6E8E2D58
_HD2_VAR_DETAIL_NORM_INTENSITY_PORCELAIN = 0x4C5D8840
_HD2_VAR_DETAIL_NORM_TILER_PORCELAIN = 0x8DE83B3E
_HD2_VAR_DETAIL_CURV_INTENSITY_PORCELAIN = 0x02325C30
_HD2_VAR_MICRO_AO_INTENSITY = 0x6A0B8014
_HD2_VAR_EMISSIVE_ANIMATION = 0x7415AB88
_HD2_VAR_EMISSIVE_WAVE_SPEED = 0x14F7CEAC
_HD2_VAR_EMISSIVE_WAVE_SIZE = 0xD0A0E0FC
_HD2_VAR_EMISSIVE_WAVE_GRADIENT = 0x3DE979AC
_HD2_VAR_GLITCH_AMOUNT = 0x4408549C
_HD2_VAR_GLITCH_GRIDSIZE = 0x6FD56A28
_HD2_VAR_GLITCH_SPEED = 0x88B1A3E2
_HD2_VAR_GLITCH_COLOR = 0x80B10F6D
_HD2_VAR_TINT_MASK_COLOR = 0xC3BEFBFF


def build_hd2_glossy_latex_material_and_textures(
    mat_id: int,
    spec: dict[str, object],
    texconv_exe: Path | None = None,
    cache_dir: Path | None = None,
    template_path: Path | None = None,
) -> tuple[bytes, list[tuple[int, bytes, bytes]]]:
    """Synthesize a smooth, pattern-free glossy black wet-latex HD2 `advanced.material`
    with low NAR roughness (`~0.15`), dielectric metallic (`0`), and dual-lobe Clearcoat specular.
      - slot 2 (`Nar`): smooth normal `(128, 128, 255)` + low roughness alpha (`BC7_UNORM`)
      - slot 3 (`IlluminateData`): pure dielectric `0` (`BC7_UNORM`)
      - slot 5 (`AlbedoEmissive`): sleek obsidian base color + alpha `0` (`BC7_UNORM_SRGB`)
    """
    tmpl = template_path or (
        Path(__file__).resolve().parent.parent / "third_party" / "hd2sdk_ce" / "materials" / "advanced.material"
    )
    if not tmpl.is_file():
        raise FileNotFoundError(f"HD2 advanced.material template not found at {tmpl}")

    buf = bytearray(tmpl.read_bytes())
    t_cnt = struct.unpack_from("<I", buf, 64)[0]
    v_cnt = struct.unpack_from("<I", buf, 104)[0]
    if t_cnt <= 5 or len(buf) < 136 + 12 * t_cnt + 20 * v_cnt:
        raise ValueError(f"Invalid advanced.material template ({len(buf)} bytes)")

    def _tid(suffix: str) -> int:
        return int.from_bytes(
            hashlib.blake2b(f"hd2_glossy_latex_{suffix}|{mat_id:016x}".encode("utf-8"), digest_size=8).digest(),
            "little",
        )

    rgb = tuple(int(c) for c in spec.get("base_color_rgb", (10, 11, 13)))  # type: ignore[arg-type]
    rough_u8 = int(np.clip(int(spec.get("roughness_u8", 38)), 10, 255))
    metal_u8 = int(np.clip(int(spec.get("metallic_u8", 0)), 0, 255))
    cc_int = float(spec.get("clearcoat_intensity", 0.85))
    cc_rough = float(spec.get("clearcoat_roughness", 0.10))

    nar_rgba = np.full((64, 64, 4), [128, 128, 255, rough_u8], dtype=np.uint8)
    met_rgba = np.full((64, 64, 4), [metal_u8, metal_u8, metal_u8, 255], dtype=np.uint8)
    alb_rgba = np.full((64, 64, 4), [rgb[0], rgb[1], rgb[2], 0], dtype=np.uint8)

    nar_id, met_id, alb_id = _tid("nar"), _tid("met"), _tid("alb")
    nar_toc, nar_gpu = _encode_rgba_to_hd2_texture(nar_rgba, texconv_exe, cache_dir, f"gl_{mat_id:016x}_nar", srgb=False)
    met_toc, met_gpu = _encode_rgba_to_hd2_texture(met_rgba, texconv_exe, cache_dir, f"gl_{mat_id:016x}_met", srgb=False)
    alb_toc, alb_gpu = _encode_rgba_to_hd2_texture(alb_rgba, texconv_exe, cache_dir, f"gl_{mat_id:016x}_alb", srgb=True)

    # Bind slot 2 (Nar), slot 3 (IlluminateData/Metallic), slot 5 (AlbedoEmissive)
    tid_base = 136 + 4 * t_cnt
    struct.pack_into("<Q", buf, tid_base + 8 * 2, nar_id)
    struct.pack_into("<Q", buf, tid_base + 8 * 3, met_id)
    struct.pack_into("<Q", buf, tid_base + 8 * 5, alb_id)

    var_table_start = 136 + 12 * t_cnt
    value_area_start = var_table_start + 20 * v_cnt
    for i in range(v_cnt):
        _cls, _elems, vid, off, _stride = struct.unpack_from("<5I", buf, var_table_start + 20 * i)
        at = value_area_start + off
        if at + 4 > len(buf):
            continue
        if vid == _HD2_VAR_CLEARCOAT_INTENSITY:
            struct.pack_into("<f", buf, at, cc_int)
        elif vid == _HD2_VAR_CLEARCOAT_ROUGHNESS:
            struct.pack_into("<f", buf, at, cc_rough)
        elif vid == _HD2_VAR_SUBSURFACE_INTENSITY:
            struct.pack_into("<f", buf, at, 0.0)
        elif vid == _HD2_VAR_MICRO_AO_INTENSITY:
            struct.pack_into("<f", buf, at, 0.0)
        elif vid == _HD2_VAR_EMISSIVE_INTENSITY:
            struct.pack_into("<f", buf, at, 0.0)

    return bytes(buf), [
        (nar_id, nar_toc, nar_gpu),
        (met_id, met_toc, met_gpu),
        (alb_id, alb_toc, alb_gpu),
    ]


def build_hd2_advanced_pbr_material_and_textures(
    mat_id: int,
    spec: dict[str, object],
    texconv_exe: Path | None = None,
    cache_dir: Path | None = None,
    template_path: Path | None = None,
) -> tuple[bytes, list[tuple[int, bytes, bytes]]]:
    """Synthesize a full-texture zero-prereq HD2 `advanced.material` PBR surface.

    Supports Clearcoat (patent leather / porcelain), Subsurface wrap (velvet / satin),
    metallic maps (chrome / brushed metal), native HD2 leather/porcelain micro-detail normals,
    and native Glitch / Emissive wave shader variables without needing any `render_config` prereq.
    """
    tmpl = template_path or (
        Path(__file__).resolve().parent.parent / "third_party" / "hd2sdk_ce" / "materials" / "advanced.material"
    )
    if not tmpl.is_file():
        raise FileNotFoundError(f"HD2 advanced.material template not found at {tmpl}")

    buf = bytearray(tmpl.read_bytes())
    t_cnt = struct.unpack_from("<I", buf, 64)[0]
    v_cnt = struct.unpack_from("<I", buf, 104)[0]
    if t_cnt <= 5 or len(buf) < 136 + 12 * t_cnt + 20 * v_cnt:
        raise ValueError(f"Invalid advanced.material template ({len(buf)} bytes)")

    def _tid(suffix: str) -> int:
        return int.from_bytes(
            hashlib.blake2b(f"hd2_adv_pbr_{suffix}|{mat_id:016x}".encode("utf-8"), digest_size=8).digest(),
            "little",
        )

    nar_rgba = spec["nar_rgba"]  # type: ignore[assignment]
    met_rgba = spec["met_rgba"]  # type: ignore[assignment]
    alb_rgba = spec["alb_rgba"]  # type: ignore[assignment]
    vmap = spec.get("vars")
    vdict: dict[str, object] = vmap if isinstance(vmap, dict) else {}

    nar_id, met_id, alb_id = _tid("nar"), _tid("met"), _tid("alb")
    nar_toc, nar_gpu = _encode_rgba_to_hd2_texture(nar_rgba, texconv_exe, cache_dir, f"pbr_{mat_id:016x}_nar", srgb=False)  # type: ignore[arg-type]
    met_toc, met_gpu = _encode_rgba_to_hd2_texture(met_rgba, texconv_exe, cache_dir, f"pbr_{mat_id:016x}_met", srgb=False)  # type: ignore[arg-type]
    alb_toc, alb_gpu = _encode_rgba_to_hd2_texture(alb_rgba, texconv_exe, cache_dir, f"pbr_{mat_id:016x}_alb", srgb=True)  # type: ignore[arg-type]

    tid_base = 136 + 4 * t_cnt
    struct.pack_into("<Q", buf, tid_base + 8 * 2, nar_id)
    struct.pack_into("<Q", buf, tid_base + 8 * 3, met_id)
    struct.pack_into("<Q", buf, tid_base + 8 * 5, alb_id)

    scalar_patches: dict[int, float] = {
        _HD2_VAR_CLEARCOAT_INTENSITY: float(vdict.get("clearcoat_intensity", 0.0)),
        _HD2_VAR_CLEARCOAT_ROUGHNESS: float(vdict.get("clearcoat_roughness", 0.15)),
        _HD2_VAR_CLEARCOAT_NORMAL_MIX: float(vdict.get("clearcoat_normal_mix", 0.0)),
        _HD2_VAR_DETAIL_NORM_CLEARCOAT_INTENSITY: float(vdict.get("detail_norm_clearcoat_intensity", 0.0)),
        _HD2_VAR_SUBSURFACE_INTENSITY: float(vdict.get("subsurface_intensity", 0.0)),
        _HD2_VAR_SUBSURFACE_DIFFUSION: float(vdict.get("subsurface_diffusion", 0.7)),
        _HD2_VAR_SUBSURFACE_WRAP: float(vdict.get("subsurface_wrap", 0.0)),
        _HD2_VAR_SUBSURFACE_THICKNESS: float(vdict.get("subsurface_thickness", 0.0)),
        _HD2_VAR_DETAIL_NORM_INTENSITY_LEATHER: float(vdict.get("detail_leather_intensity", 0.0)),
        _HD2_VAR_DETAIL_NORM_TILER_LEATHER: float(vdict.get("detail_leather_tiler", 0.0)),
        _HD2_VAR_DETAIL_CURV_INTENSITY_LEATHER: float(vdict.get("detail_leather_curv", 0.0)),
        _HD2_VAR_DETAIL_NORM_INTENSITY_PORCELAIN: float(vdict.get("detail_porcelain_intensity", 0.0)),
        _HD2_VAR_DETAIL_NORM_TILER_PORCELAIN: float(vdict.get("detail_porcelain_tiler", 0.0)),
        _HD2_VAR_DETAIL_CURV_INTENSITY_PORCELAIN: float(vdict.get("detail_porcelain_curv", 0.0)),
        _HD2_VAR_MICRO_AO_INTENSITY: float(vdict.get("micro_ao_intensity", 0.25)),
        _HD2_VAR_EMISSIVE_ANIMATION: float(vdict.get("emissive_animation", 0.0)),
        _HD2_VAR_EMISSIVE_WAVE_SPEED: float(vdict.get("emissive_wave_speed", 1.0)),
        _HD2_VAR_EMISSIVE_WAVE_SIZE: float(vdict.get("emissive_wave_size", 1.0)),
        _HD2_VAR_EMISSIVE_WAVE_GRADIENT: float(vdict.get("emissive_wave_gradient", 0.5)),
        _HD2_VAR_EMISSIVE_INTENSITY: float(vdict.get("emissive_intensity", 0.0)),
        _HD2_VAR_GLITCH_AMOUNT: float(vdict.get("glitch_amount", 0.0)),
        _HD2_VAR_GLITCH_GRIDSIZE: float(vdict.get("glitch_gridsize", 0.0)),
        _HD2_VAR_GLITCH_SPEED: float(vdict.get("glitch_speed", 0.0)),
    }
    vec3_patches: dict[int, tuple[float, float, float]] = {}
    for var_id, key in (
        (_HD2_VAR_EMISSIVE_COLOR, "emissive_color"),
        (_HD2_VAR_GLITCH_COLOR, "glitch_color"),
        (_HD2_VAR_TINT_MASK_COLOR, "tint_color"),
    ):
        raw_c = vdict.get(key)
        if isinstance(raw_c, (tuple, list)) and len(raw_c) >= 3:
            vec3_patches[var_id] = (float(raw_c[0]), float(raw_c[1]), float(raw_c[2]))

    var_table_start = 136 + 12 * t_cnt
    value_area_start = var_table_start + 20 * v_cnt
    for i in range(v_cnt):
        cls, _elems, vid, off, _stride = struct.unpack_from("<5I", buf, var_table_start + 20 * i)
        at = value_area_start + off
        if vid in scalar_patches and at + 4 <= len(buf):
            struct.pack_into("<f", buf, at, scalar_patches[vid])
        elif vid in vec3_patches and cls >= 2 and at + 12 <= len(buf):
            c0, c1, c2 = vec3_patches[vid]
            struct.pack_into("<3f", buf, at, c0, c1, c2)

    return bytes(buf), [
        (nar_id, nar_toc, nar_gpu),
        (met_id, met_toc, met_gpu),
        (alb_id, alb_toc, alb_gpu),
    ]


def _make_emissive_anim_params(
    mcfg: MaterialConfig,
    *,
    emissive_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    emissive_intensity: float = 1.5,
    has_emissive_tex: bool = True,
    cutout_threshold: float = 0.0,
) -> EmissiveAnimParams | None:
    if not mcfg.native_animated_emissive:
        return None
    mode = str(mcfg.emissive_anim_mode or "none").strip().lower()
    if mode == "none":
        return None
    wdir = mcfg.emissive_wave_dir if len(mcfg.emissive_wave_dir) >= 2 else [0.25, 1.0]
    return EmissiveAnimParams(
        mode=mode,
        pulse_speed=float(mcfg.emissive_pulse_speed),
        pulse_min=float(mcfg.emissive_pulse_min),
        wave_speed=float(mcfg.emissive_wave_speed),
        wave_freq=float(mcfg.emissive_wave_freq),
        wave_dir=(float(wdir[0]), float(wdir[1])),
        wave_strength=float(mcfg.emissive_wave_strength),
        emissive_rgb=(float(emissive_rgb[0]), float(emissive_rgb[1]), float(emissive_rgb[2])),
        emissive_intensity=float(emissive_intensity),
        has_emissive_tex=bool(has_emissive_tex),
        cutout_threshold=float(cutout_threshold),
        toc_intensity=float(getattr(mcfg, "emissive_toc_intensity", 0.0)),
    )


def _make_latex_params(
    mcfg: MaterialConfig,
    base_alpha_override: float | None = None,
    emissive_anim: EmissiveAnimParams | None = None,
    cutout_alpha_threshold: float = 0.0,
) -> LatexShaderParams:
    return LatexShaderParams(
        base_alpha_scale=float(mcfg.latex_base_alpha_scale if base_alpha_override is None else base_alpha_override),
        edge_alpha=float(mcfg.latex_edge_alpha),
        fresnel_power=float(mcfg.latex_fresnel_power),
        fresnel_strength=float(mcfg.latex_fresnel_strength),
        specular_boost=float(mcfg.latex_specular_boost),
        specular_preserve=float(mcfg.latex_specular_preserve),
        clearcoat_roughness=float(mcfg.latex_clearcoat_roughness),
        rim_boost=float(mcfg.latex_rim_boost),
        rim_power=float(mcfg.latex_rim_power),
        double_sided=bool(mcfg.latex_double_sided),
        use_prereq_queues=bool(mcfg.latex_use_prereq_queues),
        emissive_anim=emissive_anim,
        cutout_alpha_threshold=float(cutout_alpha_threshold),
    )


def _rgb3(val: object, default: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> tuple[float, float, float]:
    if isinstance(val, (tuple, list)) and len(val) >= 3:
        return (float(val[0]), float(val[1]), float(val[2]))
    return default


def _make_latex_params_from_preset(
    mcfg: MaterialConfig,
    pdict: dict[str, object],
    *,
    base_alpha_override: float | None = None,
    emissive_anim: EmissiveAnimParams | None = None,
    cutout_alpha_threshold: float = 0.0,
) -> LatexShaderParams:
    """Build `LatexShaderParams` from a merged material preset + per-part overrides."""
    base_a = (
        float(base_alpha_override)
        if base_alpha_override is not None
        else float(pdict.get("base_alpha_scale", mcfg.latex_base_alpha_scale))
    )
    return LatexShaderParams(
        base_alpha_scale=base_a,
        edge_alpha=float(pdict.get("edge_alpha", mcfg.latex_edge_alpha)),
        fresnel_power=float(pdict.get("fresnel_power", mcfg.latex_fresnel_power)),
        fresnel_strength=float(pdict.get("fresnel_strength", mcfg.latex_fresnel_strength)),
        specular_boost=float(pdict.get("specular_boost", mcfg.latex_specular_boost)),
        specular_preserve=float(pdict.get("specular_preserve", mcfg.latex_specular_preserve)),
        clearcoat_roughness=float(pdict.get("clearcoat_roughness", mcfg.latex_clearcoat_roughness)),
        rim_boost=float(pdict.get("rim_boost", mcfg.latex_rim_boost)),
        rim_power=float(pdict.get("rim_power", mcfg.latex_rim_power)),
        double_sided=bool(pdict.get("double_sided", mcfg.latex_double_sided)),
        use_prereq_queues=bool(pdict.get("use_prereq_queues", mcfg.latex_use_prereq_queues)),
        emissive_anim=emissive_anim,
        cutout_alpha_threshold=float(pdict.get("cutout_alpha_threshold", cutout_alpha_threshold)),
        iridescence_strength=float(pdict.get("iridescence_strength", 0.0)),
        iridescence_thickness=float(pdict.get("iridescence_thickness", 1.6)),
        iridescence_shift=float(pdict.get("iridescence_shift", 0.0)),
        sheen_color=_rgb3(pdict.get("sheen_color"), (1.0, 1.0, 1.0)),
        velvet_scatter=float(pdict.get("velvet_scatter", 0.0)),
        transmission_tint=_rgb3(pdict.get("transmission_tint"), (1.0, 1.0, 1.0)),
        scanline_density=float(pdict.get("scanline_density", 0.0)),
        scanline_speed=float(pdict.get("scanline_speed", 0.0)),
        scanline_contrast=float(pdict.get("scanline_contrast", 0.55)),
        alpha_min=float(pdict.get("alpha_min", 0.0)),
        alpha_max=float(pdict.get("alpha_max", 1.0)),
        opaque_mode=bool(pdict.get("opaque_mode", False)),
        toon_strength=float(pdict.get("toon_strength", 0.0)),
        toon_shadow_border=float(pdict.get("toon_shadow_border", 0.5)),
        toon_shadow_blur=float(pdict.get("toon_shadow_blur", 0.1)),
        toon_shadow_color=_rgb3(pdict.get("toon_shadow_color"), (0.82, 0.76, 0.85)),
        toon_shadow2_strength=float(pdict.get("toon_shadow2_strength", 0.0)),
        toon_shadow2_border=float(pdict.get("toon_shadow2_border", 0.35)),
        toon_shadow2_blur=float(pdict.get("toon_shadow2_blur", 0.15)),
        toon_shadow2_color=_rgb3(pdict.get("toon_shadow2_color"), (0.68, 0.62, 0.74)),
        toon_as_unlit=float(pdict.get("toon_as_unlit", 0.0)),
        toon_rim_shade_strength=float(pdict.get("toon_rim_shade_strength", 0.0)),
        toon_rim_shade_border=float(pdict.get("toon_rim_shade_border", 0.5)),
        toon_rim_shade_blur=float(pdict.get("toon_rim_shade_blur", 0.3)),
        toon_rim_shade_color=_rgb3(pdict.get("toon_rim_shade_color"), (0.75, 0.70, 0.80)),
        toon_backlight_strength=float(pdict.get("toon_backlight_strength", 0.0)),
        toon_backlight_border=float(pdict.get("toon_backlight_border", 0.35)),
        toon_backlight_color=_rgb3(pdict.get("toon_backlight_color"), (1.0, 0.96, 0.92)),
        toon_rim_strength=float(pdict.get("toon_rim_strength", 0.0)),
        toon_rim_color=_rgb3(pdict.get("toon_rim_color"), (1.0, 1.0, 1.0)),
        toon_rim_border=float(pdict.get("toon_rim_border", 0.85)),
        toon_rim_blur=float(pdict.get("toon_rim_blur", 0.25)),
        toon_rim_fresnel_power=float(pdict.get("toon_rim_fresnel_power", 3.0)),
        toon_rim_dir_strength=float(pdict.get("toon_rim_dir_strength", 0.5)),
        toon_matcap_strength=float(pdict.get("toon_matcap_strength", 0.0)),
        toon_matcap_color=_rgb3(pdict.get("toon_matcap_color"), (1.0, 1.0, 1.0)),
        toon_matcap_blend_mode=int(pdict.get("toon_matcap_blend_mode", 1)),
        toon_matcap_power=float(pdict.get("toon_matcap_power", 10.0)),
        camera_cull_distance_m=max(0.0, float(pdict.get("camera_cull_distance_m", 0.0))),
    )


def build_hd2_native_latex_material_and_textures(
    mat_id: int,
    spec: dict[str, object],
    texconv_exe: Path | None = None,
    cache_dir: Path | None = None,
    game_data_dir: Path | None = None,
) -> tuple[bytes, bytes, list[tuple[int, bytes, bytes]]]:
    """Compile native DXBC premultiplied-alpha translucent latex `(mat_toc, mat_gpu, textures)`."""
    albedo_rgba = spec["albedo_rgba"]  # type: ignore[assignment]
    rmo_rgba = spec["rmo_rgba"]  # type: ignore[assignment]
    normal_rgba = spec["normal_rgba"]  # type: ignore[assignment]
    emissive_rgba = spec["emissive_rgba"]  # type: ignore[assignment]
    alpha_rgba = spec["alpha_rgba"]  # type: ignore[assignment]
    params_obj = spec.get("params")
    params = params_obj if isinstance(params_obj, LatexShaderParams) else LatexShaderParams()

    def _tid(suffix: str) -> int:
        return int.from_bytes(
            hashlib.blake2b(f"hd2_native_latex_{suffix}|{mat_id:016x}".encode("utf-8"), digest_size=8).digest(),
            "little",
        )

    alb_id = _tid("alb")
    rmo_id = _tid("rmo")
    nrm_id = _tid("nrm")
    ems_id = _tid("ems")
    alp_id = _tid("alp")

    # Encode all 5 native carrier texture slots (`TOC[0..3, 5]`)
    alb_toc, alb_gpu = _encode_rgba_to_hd2_texture(albedo_rgba, texconv_exe, cache_dir, f"nl_{mat_id:016x}_alb", srgb=True)  # type: ignore[arg-type]
    rmo_toc, rmo_gpu = _encode_rgba_to_hd2_texture(rmo_rgba, texconv_exe, cache_dir, f"nl_{mat_id:016x}_rmo", srgb=False)  # type: ignore[arg-type]
    nrm_toc, nrm_gpu = _encode_rgba_to_hd2_texture(normal_rgba, texconv_exe, cache_dir, f"nl_{mat_id:016x}_nrm", srgb=False)  # type: ignore[arg-type]
    ems_toc, ems_gpu = _encode_rgba_to_hd2_texture(emissive_rgba, texconv_exe, cache_dir, f"nl_{mat_id:016x}_ems", srgb=True)  # type: ignore[arg-type]
    alp_toc, alp_gpu = _encode_rgba_to_hd2_texture(alpha_rgba, texconv_exe, cache_dir, f"nl_{mat_id:016x}_alp", srgb=False)  # type: ignore[arg-type]

    carrier_cache = (cache_dir / "_carrier_cache") if cache_dir is not None else None
    gd_resolved = game_data_dir
    if gd_resolved is None:
        env_gd = os.environ.get("SKYRIM_TO_HD2_HD2_GAME_DATA", "").strip()
        if env_gd:
            gd_resolved = Path(env_gd)
    c_toc, c_gpu = load_carrier_material(game_data_dir=gd_resolved, cache_dir=carrier_cache)
    mat_toc, mat_gpu = patch_carrier_toc_and_gpu(
        c_toc,
        c_gpu,
        tex_ids={
            0: alb_id,
            1: rmo_id,
            2: nrm_id,
            3: ems_id,
            5: alp_id,
        },
        params=params,
        material_id=mat_id,
    )
    return mat_toc, mat_gpu, [
        (alb_id, alb_toc, alb_gpu),
        (rmo_id, rmo_toc, rmo_gpu),
        (nrm_id, nrm_toc, nrm_gpu),
        (ems_id, ems_toc, ems_gpu),
        (alp_id, alp_toc, alp_gpu),
    ]


def build_hd2_native_opaque_emissive_material_and_textures(
    mat_id: int,
    spec: dict[str, object],
    texconv_exe: Path | None = None,
    cache_dir: Path | None = None,
    game_data_dir: Path | None = None,
) -> tuple[bytes, bytes, list[tuple[int, bytes, bytes]]]:
    """Compile opaque PBR + realtime animated emissive shader (`0x8798da02f15ceb89`)."""
    albedo_rgba = spec["albedo_rgba"]  # type: ignore[assignment]
    rmo_rgba = spec["rmo_rgba"]  # type: ignore[assignment]
    normal_rgba = spec["normal_rgba"]  # type: ignore[assignment]
    emissive_rgba = spec["emissive_rgba"]  # type: ignore[assignment]
    params_obj = spec.get("params")
    params = params_obj if isinstance(params_obj, EmissiveAnimParams) else EmissiveAnimParams()

    def _tid(suffix: str) -> int:
        return int.from_bytes(
            hashlib.blake2b(f"hd2_native_anim_em_{suffix}|{mat_id:016x}".encode("utf-8"), digest_size=8).digest(),
            "little",
        )

    alb_id = _tid("alb")
    rmo_id = _tid("rmo")
    nrm_id = _tid("nrm")
    ems_id = _tid("ems")

    alb_toc, alb_gpu = _encode_rgba_to_hd2_texture(albedo_rgba, texconv_exe, cache_dir, f"ne_{mat_id:016x}_alb", srgb=True)  # type: ignore[arg-type]
    rmo_toc, rmo_gpu = _encode_rgba_to_hd2_texture(rmo_rgba, texconv_exe, cache_dir, f"ne_{mat_id:016x}_rmo", srgb=False)  # type: ignore[arg-type]
    nrm_toc, nrm_gpu = _encode_rgba_to_hd2_texture(normal_rgba, texconv_exe, cache_dir, f"ne_{mat_id:016x}_nrm", srgb=False)  # type: ignore[arg-type]
    ems_toc, ems_gpu = _encode_rgba_to_hd2_texture(emissive_rgba, texconv_exe, cache_dir, f"ne_{mat_id:016x}_ems", srgb=True)  # type: ignore[arg-type]

    carrier_cache = (cache_dir / "_carrier_cache") if cache_dir is not None else None
    gd_resolved = game_data_dir
    if gd_resolved is None:
        env_gd = os.environ.get("SKYRIM_TO_HD2_HD2_GAME_DATA", "").strip()
        if env_gd:
            gd_resolved = Path(env_gd)
    c_toc, c_gpu = load_opaque_emissive_carrier(game_data_dir=gd_resolved, cache_dir=carrier_cache)
    mat_toc, mat_gpu = patch_opaque_emissive_carrier_toc_and_gpu(
        c_toc,
        c_gpu,
        tex_ids={
            0: alb_id,
            1: rmo_id,
            2: nrm_id,
            3: ems_id,
        },
        params=params,
        material_id=mat_id,
    )
    return mat_toc, mat_gpu, [
        (alb_id, alb_toc, alb_gpu),
        (rmo_id, rmo_toc, rmo_gpu),
        (nrm_id, nrm_toc, nrm_gpu),
        (ems_id, ems_toc, ems_gpu),
    ]


def build_hd2_custom_material_with_gpu(
    mat_id: int,
    spec: dict[str, object],
    texconv_exe: Path | None = None,
    cache_dir: Path | None = None,
    game_data_dir: Path | None = None,
) -> tuple[bytes, bytes, list[tuple[int, bytes, bytes]]]:
    """Dispatch `translucent_spec` returning `(mat_toc, mat_gpu, new_tex_list)`."""
    kind = str(spec.get("kind", "translucent"))
    if kind in ("native_latex", "native_cutout_emissive"):
        return build_hd2_native_latex_material_and_textures(
            mat_id=mat_id,
            spec=spec,
            texconv_exe=texconv_exe,
            cache_dir=cache_dir,
            game_data_dir=game_data_dir,
        )
    if kind == "native_anim_emissive":
        return build_hd2_native_opaque_emissive_material_and_textures(
            mat_id=mat_id,
            spec=spec,
            texconv_exe=texconv_exe,
            cache_dir=cache_dir,
            game_data_dir=game_data_dir,
        )
    if kind == "advanced_pbr":
        mat_toc, texs = build_hd2_advanced_pbr_material_and_textures(
            mat_id=mat_id, spec=spec, texconv_exe=texconv_exe, cache_dir=cache_dir
        )
        return mat_toc, b"", texs
    if kind == "glossy_latex":
        mat_toc, texs = build_hd2_glossy_latex_material_and_textures(
            mat_id=mat_id, spec=spec, texconv_exe=texconv_exe, cache_dir=cache_dir
        )
        return mat_toc, b"", texs
    if kind == "alphaclip":
        mat_toc, texs = build_hd2_alphaclip_material_and_textures(
            mat_id=mat_id, spec=spec, texconv_exe=texconv_exe, cache_dir=cache_dir
        )
        return mat_toc, b"", texs
    mat_toc, tex_id, tex_toc, tex_gpu = build_hd2_translucent_material_and_texture(
        mat_id=mat_id, spec=spec, texconv_exe=texconv_exe, cache_dir=cache_dir
    )
    return mat_toc, b"", [(tex_id, tex_toc, tex_gpu)]


def build_hd2_custom_materials_batch_with_gpu(
    specs_by_mid: dict[int, dict[str, object]],
    texconv_exe: Path | None = None,
    cache_dir: Path | None = None,
    game_data_dir: Path | None = None,
    max_workers: int | None = None,
) -> dict[int, tuple[bytes, bytes, list[tuple[int, bytes, bytes]]]]:
    """Build custom HD2 materials (including native DXBC shaders) + BC7 textures concurrently."""
    if len(specs_by_mid) <= 1:
        return {
            mid: build_hd2_custom_material_with_gpu(
                mid, sp, texconv_exe=texconv_exe, cache_dir=cache_dir, game_data_dir=game_data_dir
            )
            for mid, sp in specs_by_mid.items()
        }
    workers = max_workers or min(8, os.cpu_count() or 4, len(specs_by_mid))
    out: dict[int, tuple[bytes, bytes, list[tuple[int, bytes, bytes]]]] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(build_hd2_custom_material_with_gpu, mid, sp, texconv_exe, cache_dir, game_data_dir): mid
            for mid, sp in specs_by_mid.items()
        }
        for fut, mid in futs.items():
            out[mid] = fut.result()
    return out


def build_hd2_custom_material_and_textures(
    mat_id: int,
    spec: dict[str, object],
    texconv_exe: Path | None = None,
    cache_dir: Path | None = None,
    game_data_dir: Path | None = None,
) -> tuple[bytes, list[tuple[int, bytes, bytes]]]:
    """Backward-compatible 2-tuple wrapper dispatching `translucent_spec`."""
    mat_toc, _mat_gpu, texs = build_hd2_custom_material_with_gpu(
        mat_id=mat_id, spec=spec, texconv_exe=texconv_exe, cache_dir=cache_dir, game_data_dir=game_data_dir
    )
    return mat_toc, texs


def build_hd2_custom_materials_batch(
    specs_by_mid: dict[int, dict[str, object]],
    texconv_exe: Path | None = None,
    cache_dir: Path | None = None,
    max_workers: int | None = None,
) -> dict[int, tuple[bytes, list[tuple[int, bytes, bytes]]]]:
    """Backward-compatible 2-tuple batch builder for non-GPU custom materials."""
    res = build_hd2_custom_materials_batch_with_gpu(
        specs_by_mid, texconv_exe=texconv_exe, cache_dir=cache_dir, max_workers=max_workers
    )
    return {mid: (mt, texs) for mid, (mt, _mg, texs) in res.items()}
