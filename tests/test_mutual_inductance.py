"""Tests for coil-array mutual inductance (M_ij) and coupling (k_ij) matrices."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from planar_engine.models.geometry import PCBStackup, PlanarSpiralInductor
from planar_engine.physics import compute_grid_mutual_matrix, compute_mutual_matrices
from planar_engine.physics.inductance import compute_spiral_inductance_greenhouse
from planar_engine.physics.mutual_inductance import coil_pair_mutual_inductance

# 48 mm OD, 6-layer, 11 turns/layer square spiral (stackup dielectric gaps in m)
_DIELS = [0.2225e-3, 0.235e-3, 0.455e-3, 0.235e-3, 0.2225e-3]


def _coil(shape: str = "rectangular", layers: int = 6, turns: int = 11, od_mm: float = 48.0,
         series: bool = True) -> PlanarSpiralInductor:
    diels = _DIELS if layers == 6 else [0.25e-3] * (layers - 1)
    st = PCBStackup(
        num_layers=layers,
        copper_oz=3.0,
        dielectric_thickness_m=sum(diels) / len(diels),
        layer_dielectric_m=diels,
    )
    return PlanarSpiralInductor(
        name=f"{shape}_{od_mm}mm_{layers}L_{turns}T",
        shape=shape,
        outer_diameter_m=od_mm * 1e-3,
        turns_per_layer=turns,
        trace_width_m=1.2e-3,
        trace_spacing_m=0.4e-3,
        stackup=st,
        layers_in_series=series,
    )


def test_symmetry_diagonal_and_coupling_bounds():
    sp = _coil()
    res = compute_grid_mutual_matrix(sp, 4, 4, 55.0)
    m, k = res.m_matrix_h, res.k_matrix
    assert m.shape == (16, 16)
    np.testing.assert_allclose(m, m.T, rtol=0, atol=1e-18)
    np.testing.assert_allclose(k, k.T, rtol=0, atol=1e-12)
    l_self = compute_spiral_inductance_greenhouse(sp)[0]
    np.testing.assert_allclose(np.diag(m), l_self, rtol=1e-12)
    np.testing.assert_allclose(np.diag(k), 1.0, rtol=1e-12)
    off = ~np.eye(16, dtype=bool)
    assert np.all(np.abs(k[off]) < 1.0)
    # Positive definite inductance matrix (passive network)
    assert np.all(np.linalg.eigvalsh(m) > 0)


def test_sign_convention_coplanar_negative_stacked_positive():
    sp = _coil()
    m_side = coil_pair_mutual_inductance(sp, (0, 0, 0), sp, (55.0, 0, 0))
    assert m_side < 0
    m_stack = coil_pair_mutual_inductance(sp, (0, 0, 0), sp, (0, 0, 5.0))
    assert m_stack > 0
    # Coaxial stack far apart couples weakly but stays positive
    m_far = coil_pair_mutual_inductance(sp, (0, 0, 0), sp, (0, 0, 40.0))
    assert 0 < m_far < m_stack


def test_spatial_decay():
    sp = _coil()
    m = compute_grid_mutual_matrix(sp, 4, 4, 55.0).m_matrix_h
    # index = row*4 + col; coil 0 at origin
    m_pitch = abs(m[0, 1])            # 55.0 mm
    m_diag = abs(m[0, 5])             # sqrt(2)*55 mm
    m_two = abs(m[0, 2])              # 110 mm
    assert m_two < m_diag < m_pitch


def test_quantitative_48mm_6layer_pair():
    sp = _coil()
    res = compute_grid_mutual_matrix(sp, 4, 4, 55.0)
    m, k = res.m_matrix_h, res.k_matrix
    l_uh = m[0, 0] * 1e6
    assert l_uh == pytest.approx(141.5, rel=0.01)

    adj_x_uh = m[0, 1] * 1e6  # neighbour along x, 55 mm
    # Reference band -4.05 .. -4.28 uH, widened by the allowed +/-10 %.
    assert -4.28 * 1.10 <= adj_x_uh <= -4.05 * 0.90
    assert adj_x_uh == pytest.approx(-4.046, abs=0.01)
    k_adj = k[0, 1]
    assert -0.031 * 1.10 <= k_adj <= -0.029 * 0.90

    # Neighbour along y: same-sense square spirals are not x/y symmetric because
    # alternate layers are mirrored in x only; still negative and same order.
    adj_y_uh = m[0, 4] * 1e6
    assert -6.0 < adj_y_uh < -3.5

    diag_uh = m[0, 5] * 1e6  # 77.8 mm
    assert -1.27 * 1.10 <= diag_uh <= -1.20 * 0.90
    assert math.hypot(55.0, 55.0) == pytest.approx(77.78, abs=0.01)


def test_circular_and_rotated_pairs():
    circ = _coil(shape="circular", layers=2, turns=5, od_mm=20.0)
    res = compute_mutual_matrices(circ, [(0, 0), (25.0, 0), (0, 25.0)])
    m = res.m_matrix_h
    assert m[0, 1] < 0 and m[0, 2] < 0
    # Circular coils are nearly rotationally symmetric (32-gon, mirrored alternate layers).
    assert m[0, 1] == pytest.approx(m[0, 2], rel=0.05)
    np.testing.assert_allclose(m, m.T, rtol=1e-12)
    stacked = coil_pair_mutual_inductance(circ, (0, 0, 0), circ, (0, 0, 3.0))
    assert stacked > 0

    sq = _coil(layers=2, turns=5, od_mm=20.0)
    a = coil_pair_mutual_inductance(sq, (0, 0), sq, (25.0, 0))
    b = coil_pair_mutual_inductance(sq, (0, 0), sq, (25.0, 0), rotation_i_deg=30.0, rotation_j_deg=30.0)
    # Rotating both coils and the separation together leaves M unchanged.
    c = math.cos(math.radians(30.0)) * 25.0
    s = math.sin(math.radians(30.0)) * 25.0
    d = coil_pair_mutual_inductance(sq, (0, 0), sq, (c, s), rotation_i_deg=30.0, rotation_j_deg=30.0)
    assert a < 0 and b < 0
    assert d == pytest.approx(a, rel=1e-9)


def test_heterogeneous_array_and_input_validation():
    a = _coil(layers=2, turns=5, od_mm=20.0)
    b = _coil(shape="circular", layers=2, turns=5, od_mm=20.0)
    res = compute_mutual_matrices([a, b, a], [(0, 0), (25.0, 0), (50.0, 0)])
    assert res.m_matrix_h[0, 0] == pytest.approx(compute_spiral_inductance_greenhouse(a)[0])
    assert res.m_matrix_h[1, 1] == pytest.approx(compute_spiral_inductance_greenhouse(b)[0])
    np.testing.assert_allclose(res.m_matrix_h, res.m_matrix_h.T, rtol=1e-12)
    assert res.m_matrix_h[0, 2] == pytest.approx(
        coil_pair_mutual_inductance(a, (0, 0), a, (50.0, 0)), rel=1e-12)
    with pytest.raises(ValueError):
        compute_mutual_matrices([a, b], [(0, 0)])
    with pytest.raises(ValueError):
        compute_grid_mutual_matrix(a, 0, 2, 25.0)
    d = res.to_dict()
    assert len(d["m_matrix_uh"]) == 3


def test_grid_4x4_runs_under_two_seconds():
    sp = _coil()
    compute_grid_mutual_matrix(sp, 2, 2, 55.0)  # warm-up
    t0 = time.perf_counter()
    compute_grid_mutual_matrix(sp, 4, 4, 55.0)
    assert time.perf_counter() - t0 < 2.0
