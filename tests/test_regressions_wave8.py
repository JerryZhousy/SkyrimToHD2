"""Wave-8 offline regression tests for pure-Python core defects."""

from __future__ import annotations

import math

import numpy as np
import pytest

from skyrim_to_hd2.preview import (
    _closest_point_on_triangles_batch,
    signed_distance_to_surface,
)

# Deliberately non-right triangle so the vertex-region fallback actually triggers.
_TRI_A = (0.0, 0.0, 0.0)
_TRI_B = (1.0, 0.0, 0.0)
_TRI_C = (2.0, 1.0, 0.0)


def _closest_on(
    tri_a: tuple[float, float, float],
    tri_b: tuple[float, float, float],
    tri_c: tuple[float, float, float],
    point: tuple[float, float, float],
) -> tuple[float, np.ndarray]:
    a = np.array([[tri_a]], dtype=np.float64)
    b = np.array([[tri_b]], dtype=np.float64)
    c = np.array([[tri_c]], dtype=np.float64)
    p = np.array([[point]], dtype=np.float64)
    dist2, closest = _closest_point_on_triangles_batch(p, a, b, c)
    return math.sqrt(float(dist2[0, 0])), closest[0, 0]


def test_wave8_closest_point_vertex_region_uses_nearest_vertex() -> None:
    dist, closest = _closest_on(_TRI_A, _TRI_B, _TRI_C, (1.1, -0.1, 0.0))
    assert closest == pytest.approx([1.0, 0.0, 0.0], abs=1e-9)
    assert dist == pytest.approx(math.sqrt(0.02), abs=1e-9)


def test_wave8_closest_point_edge_region_projects_onto_edge() -> None:
    dist, closest = _closest_on((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.4, 0.8, 0.0))
    assert closest == pytest.approx([0.3, 0.7, 0.0], abs=1e-9)
    assert dist == pytest.approx(math.sqrt(0.02), abs=1e-9)


def test_wave8_signed_distance_does_not_treat_outside_point_as_on_surface() -> None:
    skin_verts = np.array([_TRI_A, _TRI_B, _TRI_C], dtype=np.float64)
    skin_tris = np.array([[0, 1, 2]], dtype=np.int64)
    points = np.array([[1.1, -0.1, 0.2]], dtype=np.float64)
    sd = signed_distance_to_surface(points, skin_verts, skin_tris)
    assert float(sd[0]) == pytest.approx(math.sqrt(0.06), abs=1e-9)
