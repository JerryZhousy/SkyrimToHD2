"""Tests for the diagnostic preview renderers (fit distance / normal orientation / weight cliff)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from skyrim_to_hd2.preview import (
    DIAGNOSTIC_MODES,
    diag_fit_distance_colors,
    diag_normal_orientation_colors,
    diag_weight_cliff_colors,
    render_diagnostics_sheet,
    signed_distance_to_surface,
)


def _plane(z: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """A 1 m x 1 m flat quad in the XY plane at height `z` (normal +Z)."""
    verts = np.array([
        [-0.5, -0.5, z], [0.5, -0.5, z], [0.5, 0.5, z], [-0.5, 0.5, z],
    ], dtype=np.float64)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return verts, tris


class TestSignedDistance(unittest.TestCase):
    def test_sign_and_magnitude_against_a_plane(self) -> None:
        sv, st = _plane(0.0)
        pts = np.array([[0.0, 0.0, 0.05], [0.0, 0.0, -0.03]], dtype=np.float64)
        sd = signed_distance_to_surface(pts, sv, st, cell=0.25)
        self.assertAlmostEqual(float(sd[0]), 0.05, places=4)
        self.assertAlmostEqual(float(sd[1]), -0.03, places=4)

    def test_empty_inputs_are_safe(self) -> None:
        sv, st = _plane()
        self.assertEqual(signed_distance_to_surface(np.zeros((0, 3)), sv, st).shape, (0,))


class TestFitDistanceColors(unittest.TestCase):
    def test_penetrating_triangle_is_red_and_clear_one_is_grey(self) -> None:
        sv, st = _plane(0.0)
        # Garment quad fully 4 cm below the skin -> penetrating; second quad 3 cm above -> clear
        below = np.array([[-0.4, -0.4, -0.04], [0.4, -0.4, -0.04], [0.4, 0.4, -0.04], [-0.4, 0.4, -0.04]])
        above = below + np.array([0.0, 0.0, 0.07])
        gv = np.vstack([below, above])
        gt = np.array([[0, 1, 2], [4, 5, 6]], dtype=np.int64)
        cols = diag_fit_distance_colors(gv, gt, sv, st, tolerance_m=0.0015, cell=0.25)
        self.assertGreater(float(cols[0][0]), 150.0)   # red
        self.assertLess(float(cols[1][0]), 120.0)      # grey/blue-ish

    def test_tolerance_band_is_yellow(self) -> None:
        sv, st = _plane(0.0)
        near = np.array([[-0.4, -0.4, 0.0005], [0.4, -0.4, 0.0005], [0.4, 0.4, 0.0005], [-0.4, 0.4, 0.0005]])
        cols = diag_fit_distance_colors(near, np.array([[0, 1, 2]], dtype=np.int64), sv, st, tolerance_m=0.0015, cell=0.25)
        self.assertGreater(float(cols[0][1]), 150.0)   # yellow -> high green
        self.assertGreater(float(cols[0][0]), 150.0)


class TestNormalOrientationColors(unittest.TestCase):
    def test_flipped_winding_is_magenta(self) -> None:
        verts = np.array([
            [-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0],
        ], dtype=np.float64)
        normals = np.tile(np.array([[0.0, 0.0, 1.0]]), (4, 1))
        good = np.array([[0, 1, 2]], dtype=np.int64)   # CCW -> normal +Z, agrees with vertex normals
        bad = np.array([[0, 2, 1]], dtype=np.int64)    # reversed winding
        cols_good = diag_normal_orientation_colors(verts, good, normals)
        cols_bad = diag_normal_orientation_colors(verts, bad, normals)
        self.assertLess(float(cols_good[0][0]), 100.0)          # not magenta
        self.assertGreater(float(cols_bad[0][0]), 180.0)        # magenta R
        self.assertGreater(float(cols_bad[0][2]), 180.0)        # magenta B

    def test_signed_axis_colors_without_vertex_normals(self) -> None:
        """Without vertex normals the sheet stays a signed-axis map: same channel, bright vs dark."""
        verts = np.array([
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.5, 0.5, 0.0],
        ], dtype=np.float64)
        outward = np.array([[0, 1, 2]], dtype=np.int64)   # +Z normal
        inward = np.array([[0, 2, 1]], dtype=np.int64)    # -Z normal
        bright = diag_normal_orientation_colors(verts, outward)[0]
        dark = diag_normal_orientation_colors(verts, inward)[0]
        self.assertGreater(float(bright[2]), 200.0)       # bright blue
        self.assertLess(float(dark[2]), 120.0)            # dark blue
        self.assertLess(float(bright[0]), 60.0)           # never magenta
        self.assertLess(float(dark[0]), 60.0)


class TestWeightCliffColors(unittest.TestCase):
    def test_sharp_jump_is_red_and_flat_weights_are_clear(self) -> None:
        verts = np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0],
        ], dtype=np.float64)
        tris = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
        chest = 0x1111
        idx = np.full((6, 4), -1, dtype=np.int64)
        idx[:, 0] = chest
        w = np.zeros((6, 4), dtype=np.float64)
        # First triangle: 1.0 / 0.0 / 0.0 -> cliff of 1.0
        w[0, 0], w[1, 0], w[2, 0] = 1.0, 0.0, 0.0
        # Second triangle: uniformly weighted -> no cliff
        w[3, 0] = w[4, 0] = w[5, 0] = 0.5
        cols = diag_weight_cliff_colors(verts, tris, idx, w, focus_hashes={chest}, threshold=0.35)
        self.assertGreater(float(cols[0][0]), 180.0)   # red
        self.assertLess(float(cols[1][0]), 120.0)      # clear

    def test_focus_hashes_limit_the_measurement(self) -> None:
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        tris = np.array([[0, 1, 2]], dtype=np.int64)
        idx = np.full((3, 4), -1, dtype=np.int64)
        idx[:, 0] = 0xAAAA
        w = np.zeros((3, 4), dtype=np.float64)
        w[0, 0], w[1, 0], w[2, 0] = 1.0, 0.0, 0.0
        # Measuring a bone that is not present anywhere must report no cliff
        cols = diag_weight_cliff_colors(verts, tris, idx, w, focus_hashes={0xBBBB})
        self.assertLess(float(cols[0][0]), 120.0)


class TestDiagnosticsSheet(unittest.TestCase):
    def test_sheet_is_rendered_as_two_by_two_grid(self) -> None:
        verts = np.array([
            [-0.2, -0.2, 0.0], [0.2, -0.2, 0.0], [0.2, 0.2, 0.0], [-0.2, 0.2, 0.0],
            [-0.2, -0.2, 1.6], [0.2, -0.2, 1.6], [0.2, 0.2, 1.6], [-0.2, 0.2, 1.6],
        ], dtype=np.float64)
        tris = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int64)
        cols = np.tile(np.array([[200.0, 120.0, 90.0]], dtype=np.float32), (len(tris), 1))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "diag.png"
            path = render_diagnostics_sheet(verts, tris, cols, out, panel_size=64, title="Test")
            self.assertTrue(path.is_file())
            with Image.open(path) as img:
                self.assertEqual(img.size, (128, 128))

    def test_mode_names_are_stable(self) -> None:
        self.assertEqual(set(DIAGNOSTIC_MODES), {"fit", "normals", "weights"})


if __name__ == "__main__":
    unittest.main()
