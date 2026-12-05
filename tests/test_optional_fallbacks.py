"""Regression tests for the zero-extension fallback path.

Every optional accelerator (`imagecodecs` / `bethkit` / `moderngl` / `meshopt` / `libigl`)
is probed once at import time and stored on the owning module. These tests reset that probe
to `None` and assert the pure `numpy + scipy + Pillow` path still produces valid output, so a
user who only installs the three hard dependencies never regresses silently.
"""

from __future__ import annotations

from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from skyrim_to_hd2 import body_cull, materials, mo2, preview, source_writer
from skyrim_to_hd2.skeleton import RetargetedPart


def _write_dx10_rgba_dds(path: Path, arr: np.ndarray) -> None:
    """Write a minimal uncompressed `DXGI_FORMAT_R8G8B8A8_UNORM` DDS (no compression)."""
    h, w = arr.shape[:2]
    header = bytearray(148)
    header[0:4] = b"DDS "
    struct.pack_into("<I", header, 4, 124)          # dwSize
    struct.pack_into("<I", header, 8, 0x00081007)   # CAPS|HEIGHT|WIDTH|PITCH|PIXELFORMAT
    struct.pack_into("<II", header, 12, h, w)       # dwHeight, dwWidth
    struct.pack_into("<I", header, 20, w * 4)       # dwPitchOrLinearSize
    struct.pack_into("<I", header, 76, 32)          # ddspf.dwRGBBitCount
    header[84:88] = b"DX10"
    struct.pack_into("<I", header, 128, 28)         # DXGI_FORMAT_R8G8B8A8_UNORM
    struct.pack_into("<I", header, 132, 3)          # D3D10_RESOURCE_DIMENSION_TEXTURE2D
    path.write_bytes(bytes(header) + np.ascontiguousarray(arr, dtype=np.uint8).tobytes())


def _grid_mesh(n: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Return a gently curved `n x n` grid mesh (enough triangles for an LSCM solve)."""
    xs, ys = np.meshgrid(np.linspace(-0.1, 0.1, n), np.linspace(-0.1, 0.1, n))
    verts = np.stack([xs.ravel(), ys.ravel(), 0.02 * (xs.ravel() ** 2 + ys.ravel() ** 2)], axis=1)
    tris: list[tuple[int, int, int]] = []
    for row in range(n - 1):
        for col in range(n - 1):
            a = row * n + col
            b, c, d = a + 1, a + n, a + n + 1
            tris.append((a, b, d))
            tris.append((a, d, c))
    return verts.astype(np.float64), np.asarray(tris, dtype=np.int32)


class TestImagecodecsFallback(unittest.TestCase):
    def test_uncompressed_dds_decodes_without_imagecodecs(self) -> None:
        rng = np.random.RandomState(7)
        arr = rng.randint(0, 256, (4, 6, 4), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dds = tmp / "flat.dds"
            _write_dx10_rgba_dds(dds, arr)
            with mock.patch.object(materials, "_imagecodecs", None):
                decoder = materials.TextureDecoder(tmp / "no_texconv.exe", tmp / "cache")
                out = decoder.decode(dds)
        np.testing.assert_array_equal(out, arr)

    def test_imagecodecs_decoder_reports_unavailable(self) -> None:
        with mock.patch.object(materials, "_imagecodecs", None):
            self.assertIsNone(materials._decode_dds_imagecodecs(Path("does_not_exist.dds")))

    def test_missing_decoder_falls_back_to_pillow_or_raises_cleanly(self) -> None:
        """A non-DDS image must still decode through Pillow with no optional packages installed."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            png = tmp / "tex.png"
            Image.new("RGBA", (3, 2), (10, 20, 30, 40)).save(png)
            with mock.patch.object(materials, "_imagecodecs", None):
                decoder = materials.TextureDecoder(tmp / "no_texconv.exe", tmp / "cache")
                out = decoder.decode(png)
        self.assertEqual(out.shape, (2, 3, 4))
        self.assertEqual(tuple(out[0, 0]), (10, 20, 30, 40))


class TestMeshoptFallback(unittest.TestCase):
    def _part(self) -> RetargetedPart:
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32)
        return RetargetedPart(
            name="quad",
            material_key="m",
            vertices=verts,
            normals=np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1)),
            uvs=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32),
            triangles=np.array([[0, 2, 1], [1, 2, 3]], dtype=np.int32),
            bone_indices=np.zeros((4, 4), dtype=np.int32),
            bone_weights=np.array([[1.0, 0.0, 0.0, 0.0]] * 4, dtype=np.float32),
        )

    def test_meshopt_absent_returns_mesh_untouched(self) -> None:
        part = self._part()
        with mock.patch.object(source_writer, "_meshopt", None):
            out = source_writer._optimize_part_mesh_cache(part)
        # Same object, identical winding: the CW `(0, 2, 1)` contract must survive the no-op path
        self.assertIs(out, part)
        np.testing.assert_array_equal(out.triangles, np.array([[0, 2, 1], [1, 2, 3]], dtype=np.int32))


class TestModernglFallback(unittest.TestCase):
    def test_render_panel_matches_cpu_rasterizer_without_moderngl(self) -> None:
        verts = np.array([
            [-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [0.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0], [1.0, 1.0, -1.0], [0.0, 1.0, 1.0],
        ], dtype=np.float64)
        tris = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
        cols = np.array([[255.0, 0.0, 0.0], [0.0, 0.0, 255.0]], dtype=np.float32)
        with mock.patch.object(preview, "_moderngl", None):
            gpu_path_img = preview._render_panel(verts, tris, cols, "front", 96, 96, coord_mode="source")
            cpu_img = preview._render_panel_cpu(verts, tris, cols, "front", 96, 96, coord_mode="source")
        self.assertIsInstance(gpu_path_img, Image.Image)
        np.testing.assert_array_equal(np.array(gpu_path_img), np.array(cpu_img))


class TestBethkitFallback(unittest.TestCase):
    def test_bsa_reader_routes_to_bundled_extractor_without_bethkit(self) -> None:
        from skyrim_to_hd2 import bsa_extractor

        fake_entry = {"path": "meshes\\armor\\test.nif", "size": 0}
        fake_archive = mock.Mock(entries=[fake_entry])

        with tempfile.TemporaryDirectory() as td:
            bsa_path = Path(td) / "fake.bsa"
            bsa_path.write_bytes(b"BSA\x00")
            with mock.patch.object(mo2, "_bethkit", None), \
                 mock.patch.object(bsa_extractor, "open_archive", return_value=fake_archive) as patched:
                reader = mo2.BsaArchiveReader(bsa_path)
                self.assertTrue(reader.is_open)
                self.assertIn("meshes/armor/test.nif", reader)
                patched.assert_called_once()
                self.assertIsNone(reader._beth_arc)
                self.assertIs(reader._legacy_arc, fake_archive)


class TestLibiglFallback(unittest.TestCase):
    def test_lscm_falls_back_to_scipy_without_libigl(self) -> None:
        verts, tris = _grid_mesh()
        with mock.patch.object(body_cull, "_igl", None):
            uv = body_cull._compute_lscm_conformal_uvs(verts, tris)
        self.assertIsNotNone(uv)
        assert uv is not None
        self.assertEqual(uv.shape, (len(verts), 2))
        self.assertTrue(np.all(np.isfinite(uv)))
        # A conformal map of a flat-ish grid must not fold triangles: every triangle keeps the
        # same orientation sign (a globally mirrored map is fine, a mixed-sign one is a fold)
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        cross = (
            (uv[b, 0] - uv[a, 0]) * (uv[c, 1] - uv[a, 1])
            - (uv[b, 1] - uv[a, 1]) * (uv[c, 0] - uv[a, 0])
        )
        self.assertEqual(len({float(np.sign(v)) for v in cross}), 1)

    def test_lscm_still_solves_with_libigl_when_available(self) -> None:
        if body_cull._igl is None:
            self.skipTest("libigl not installed")
        verts, tris = _grid_mesh()
        uv = body_cull._compute_lscm_conformal_uvs(verts, tris)
        self.assertIsNotNone(uv)
        assert uv is not None
        self.assertTrue(np.all(np.isfinite(uv)))


if __name__ == "__main__":
    unittest.main()
