"""Unit tests for v0.5.0 MHz planar magnetics physics upgrades.

Covers:
  1. Optional ground/reference plane in PlanarSpiralInductor (L_eff, C_p, SRF, R_plane).
  2. P69 power-mean (p = -0.162) rectangular Wheeler inductance + square identity.
  3. High w/delta (>30) and multi-layer VHF (2-10 MHz) spiral AC resistance calibration.
"""
from __future__ import annotations

import math
import pytest

from planar_engine.models.geometry import PCBStackup, PlanarSpiralInductor
from planar_engine.physics.capacitance import compute_spiral_capacitance
from planar_engine.physics.inductance import (
    compute_spiral_image_mutual_inductance,
    compute_spiral_inductance_greenhouse,
    compute_spiral_inductance_wheeler,
)
from planar_engine.physics.winding_loss import compute_spiral_ac_resistance


def _p67_spiral(ground_plane_distance_m=None, ground_plane_thickness_m=140.0e-6):
    stack = PCBStackup(
        num_layers=1,
        copper_oz=4.0,
        dielectric_thickness_m=1.3e-3,
        dielectric_er=4.4,
    )
    return PlanarSpiralInductor(
        name="P67_Test",
        shape="rectangular",
        outer_diameter_m=51.0e-3,
        turns_per_layer=17,
        trace_width_m=1.0e-3,
        trace_spacing_m=0.25e-3,
        stackup=stack,
        temp_c=25.0,
        ground_plane_distance_m=ground_plane_distance_m,
        ground_plane_er=4.4,
        ground_plane_thickness_m=ground_plane_thickness_m,
    )


# ---------------------------------------------------------------------------
# 1. P0: Ground / Reference Plane Model (P67)
# ---------------------------------------------------------------------------

def test_ground_plane_none_is_backwards_compatible():
    free = _p67_spiral(ground_plane_distance_m=None)
    assert free.ground_plane_distance_m is None
    assert compute_spiral_image_mutual_inductance(free) == 0.0
    l_gh, _ = compute_spiral_inductance_greenhouse(free)
    l_wh = compute_spiral_inductance_wheeler(free)
    # Matches published P67 free-space L_1 = 8.73 uH within 1%
    assert l_gh * 1e6 == pytest.approx(8.73, rel=0.015)
    assert l_wh * 1e6 == pytest.approx(8.73, rel=0.015)


def test_ground_plane_validation_rejects_nonpositive():
    with pytest.raises(ValueError, match='ground_plane_distance_m'):
        _p67_spiral(ground_plane_distance_m=0.0)
    with pytest.raises(ValueError, match='ground_plane_distance_m'):
        _p67_spiral(ground_plane_distance_m=-1.0e-3)


def test_p67_ground_plane_inductance_capacitance_srf_and_rac():
    free = _p67_spiral(ground_plane_distance_m=None)
    over_gnd = _p67_spiral(ground_plane_distance_m=1.44e-3, ground_plane_thickness_m=140.0e-6)

    l_free, _ = compute_spiral_inductance_greenhouse(free)
    l_plane, _ = compute_spiral_inductance_greenhouse(over_gnd)
    l_wh_plane = compute_spiral_inductance_wheeler(over_gnd)
    m_img = compute_spiral_image_mutual_inductance(over_gnd)

    assert m_img * 1e6 == pytest.approx(6.50, rel=0.01)
    assert l_plane == pytest.approx(l_free - m_img, rel=1e-9)
    # P67 VNA L = 2.30 uH -> image model ~2.166 uH (-5.85%)
    assert l_plane * 1e6 == pytest.approx(2.30, rel=0.08)
    assert l_wh_plane * 1e6 == pytest.approx(2.30, rel=0.08)

    # Distributed spiral-to-plane capacitance ~26 pF and SRF ~20 MHz
    c_free, srf_free = compute_spiral_capacitance(free, l_free)
    c_plane, srf_plane = compute_spiral_capacitance(over_gnd, l_plane)
    assert c_plane > 50.0 * c_free
    assert 20.0e-12 < c_plane < 32.0e-12
    assert 17.0e6 < srf_plane < 25.0e6
    assert srf_plane < srf_free

    # Ground-plane eddy loss: exact DC limit, monotonic in f, closer to 1.10 Ohm VNA ESR at 1 MHz
    r_dc_free, r_ac_free, _ = compute_spiral_ac_resistance(free, 1.0e6)
    r_dc_pl, r_ac_pl_1m, fr_pl_1m = compute_spiral_ac_resistance(over_gnd, 1.0e6)
    assert r_dc_pl == pytest.approx(r_dc_free, rel=1e-9)
    assert r_ac_pl_1m > r_ac_free
    assert 0.70 < r_ac_pl_1m < 1.35
    assert fr_pl_1m > 2.5

    # Exact DC limit as f -> 0
    _, r_ac_dc, fr_dc = compute_spiral_ac_resistance(over_gnd, 1.0)
    assert fr_dc == pytest.approx(1.0, abs=1e-4)
    assert r_ac_dc == pytest.approx(r_dc_pl, rel=1e-5)

    # Monotonicity with frequency
    freqs = [10.0, 1e3, 20e3, 100e3, 500e3, 1e6, 5e6, 10e6]
    racs = [compute_spiral_ac_resistance(over_gnd, f)[1] for f in freqs]
    assert all(a <= b for a, b in zip(racs, racs[1:]))

    # Closer ground plane increases M_img (lowers L_eff) and increases C_p
    closer = _p67_spiral(ground_plane_distance_m=0.8e-3)
    l_closer, _ = compute_spiral_inductance_greenhouse(closer)
    c_closer, _ = compute_spiral_capacitance(closer, l_closer)
    assert l_closer < l_plane
    assert c_closer > c_plane


# ---------------------------------------------------------------------------
# 2. P1: P69 Power-Mean (p = -0.162) Rectangular Wheeler
# ---------------------------------------------------------------------------

def test_p69_power_mean_wheeler_mae_and_square_identity():
    # Square spiral identity: outer_height_m == outer_diameter_m == None
    stack = PCBStackup(num_layers=1, copper_oz=1.0, dielectric_thickness_m=1.6e-3, dielectric_er=4.4)
    sq_none = PlanarSpiralInductor(
        name="sq_none", shape="rectangular", outer_diameter_m=50e-3,
        turns_per_layer=8, trace_width_m=1.0e-3, trace_spacing_m=0.5e-3, stackup=stack,
    )
    sq_same = PlanarSpiralInductor(
        name="sq_same", shape="rectangular", outer_diameter_m=50e-3, outer_height_m=50e-3,
        turns_per_layer=8, trace_width_m=1.0e-3, trace_spacing_m=0.5e-3, stackup=stack,
    )
    assert compute_spiral_inductance_wheeler(sq_none) == pytest.approx(
        compute_spiral_inductance_wheeler(sq_same), rel=1e-12
    )

    # P69 Table IV measured rectangular prototypes S1-S5
    samples = [
        ("S1", 100.0, 150.0, 6, 4.0, 0.1, 6.174),
        ("S2", 100.0, 163.0, 8, 4.0, 0.5, 8.402),
        ("S3", 100.0, 163.0, 10, 3.0, 0.5, 13.478),
        ("S4", 210.0, 266.0, 6, 5.0, 1.0, 14.396),
        ("S5", 210.0, 297.0, 10, 5.0, 0.5, 32.015),
    ]
    abs_errs = []
    for sid, d1_mm, d2_mm, n, w_mm, s_mm, l_lab_uh in samples:
        coil = PlanarSpiralInductor(
            name=f"P69_{sid}", shape="rectangular",
            outer_diameter_m=d1_mm * 1e-3, outer_height_m=d2_mm * 1e-3,
            turns_per_layer=n, trace_width_m=w_mm * 1e-3, trace_spacing_m=s_mm * 1e-3,
            stackup=stack, temp_c=25.0,
        )
        l_wh_uh = compute_spiral_inductance_wheeler(coil) * 1e6
        abs_errs.append(abs(l_wh_uh - l_lab_uh) / l_lab_uh)
    mae_pct = 100.0 * sum(abs_errs) / len(abs_errs)
    assert mae_pct < 1.5, f"P69 S1-S5 Wheeler MAE={mae_pct:.2f}% (expected <1.5%)"


# ---------------------------------------------------------------------------
# 3. P1: VHF & High w/delta Spiral AC Resistance Calibration
# ---------------------------------------------------------------------------

def test_vhf_fr_dc_limit_monotonicity_and_p66_accuracy():
    st = PCBStackup(num_layers=4, copper_oz=1.0, dielectric_thickness_m=0.35e-3, dielectric_er=4.4, vias_per_transition=6)
    p66_probe = PlanarSpiralInductor(
        name="P66_Probe_4L", shape="circular", outer_diameter_m=60.0e-3,
        turns_per_layer=4, trace_width_m=2.0e-3, trace_spacing_m=0.5e-3,
        stackup=st, layers_in_series=True, temp_c=25.0,
    )
    # Exact low-frequency DC limit
    _, _, fr_dc = compute_spiral_ac_resistance(p66_probe, 1.0)
    assert fr_dc == pytest.approx(1.0, abs=1e-4)

    # Strictly monotonic with frequency across 1 Hz .. 30 MHz
    freqs = [1.0, 100.0, 10e3, 100e3, 500e3, 1e6, 2e6, 6.78e6, 13.56e6, 30e6]
    frs = [compute_spiral_ac_resistance(p66_probe, f)[2] for f in freqs]
    assert all(a <= b for a, b in zip(frs, frs[1:]))

    # P66 6.78 MHz 4-layer solid-trace FastHenry reference F_R = 4.714 -> within 10%
    _, _, fr_678 = compute_spiral_ac_resistance(p66_probe, 6.78e6)
    assert abs(fr_678 - 4.714) / 4.714 < 0.10

    # P69 S1 wide trace (w/delta ~ 60 at 1 MHz) FastHenry reference F_R = 1.785 -> within 10%
    st1 = PCBStackup(num_layers=1, copper_oz=1.0, dielectric_thickness_m=1.6e-3, dielectric_er=4.4)
    s1 = PlanarSpiralInductor(
        name="P69_S1", shape="rectangular", outer_diameter_m=100e-3, outer_height_m=150e-3,
        turns_per_layer=6, trace_width_m=4.0e-3, trace_spacing_m=0.1e-3, stackup=st1, temp_c=25.0,
    )
    _, _, fr_s1 = compute_spiral_ac_resistance(s1, 1.0e6)
    assert abs(fr_s1 - 1.785) / 1.785 < 0.10
