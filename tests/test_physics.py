"""Tests for winding loss (Dowell/Ferreira), iGSE core loss, inductance, capacitance, and CM-EMI."""

import math
import pytest

from planar_engine.models.geometry import InterleavedPlanarTransformer, PCBStackup, PlanarSpiralInductor
from planar_engine.models.materials import get_material
from planar_engine.models.cores import get_core
from planar_engine.physics.winding_loss import dowell_fr, compute_transformer_winding_loss
from planar_engine.physics.core_loss import steinmetz_pv, igse_pv_waveform, build_flux_waveform, compute_core_loss
from planar_engine.physics.inductance import (
    compute_magnetizing_inductance,
    compute_leakage_inductance,
    compute_spiral_inductance_greenhouse,
    compute_spiral_inductance_wheeler,
)
from planar_engine.physics.capacitance import compute_transformer_capacitances, mil_std_461_cm_emi
from planar_engine.physics.analyzer import analyze_transformer, analyze_spiral


def test_dowell_limits():
    assert dowell_fr(1e-5, 1.0) == pytest.approx(1.0, rel=1e-4)
    assert dowell_fr(1e-5, 4.0) == pytest.approx(1.0, rel=1e-4)
    # Proximity effect increases steeply with MMF ratio m
    assert dowell_fr(1.0, 3.0) > dowell_fr(1.0, 2.0) > dowell_fr(1.0, 1.0) >= dowell_fr(1.0, 0.5)


def test_interleaving_reduces_llk_and_rac_but_increases_ciw():
    non_int = InterleavedPlanarTransformer.from_sequence(
        "NonInt", "E32/6/20", "3F46", ["P", "P", "P", "P", "S", "S", "S", "S"],
        turns_per_primary_layer=2, turns_per_secondary_layer=1, copper_oz=2.0, gap_m=100e-6,
    )
    psps = InterleavedPlanarTransformer.from_sequence(
        "PSPS", "E32/6/20", "3F46", ["P", "S", "P", "S", "P", "S", "P", "S"],
        turns_per_primary_layer=2, turns_per_secondary_layer=1, copper_oz=2.0, gap_m=100e-6,
    )
    pssp = InterleavedPlanarTransformer.from_sequence(
        "PSSP", "E32/6/20", "3F46", ["P", "S", "S", "P", "P", "S", "S", "P"],
        turns_per_primary_layer=2, turns_per_secondary_layer=1, copper_oz=2.0, gap_m=100e-6,
    )

    llk_ni = compute_leakage_inductance(non_int)
    llk_psps = compute_leakage_inductance(psps)
    assert llk_psps < 0.25 * llk_ni

    w_ni = compute_transformer_winding_loss(non_int, freq_hz=1e6, i_pri_rms_a=5.0)
    w_psps = compute_transformer_winding_loss(psps, freq_hz=1e6, i_pri_rms_a=5.0)
    assert w_psps.r_ac_total_referred_pri_ohm < w_ni.r_ac_total_referred_pri_ohm

    lm = compute_magnetizing_inductance(psps)
    c_ni = compute_transformer_capacitances(non_int, lm)
    c_pssp = compute_transformer_capacitances(pssp, lm)
    c_psps = compute_transformer_capacitances(psps, lm)
    assert c_ni.c_iw_f < c_pssp.c_iw_f < c_psps.c_iw_f


def test_igse_matches_steinmetz_for_sinusoid():
    mat = get_material("3F46")
    f = 1.0e6
    b_pk = 0.05
    pv_se = steinmetz_pv(mat, f, b_pk, temp_c=85.0)
    t_s, b_t = build_flux_waveform(f, b_pk, waveform="sinusoidal", n_points=512)
    pv_igse = igse_pv_waveform(mat, t_s, b_t, temp_c=85.0)
    assert pv_igse == pytest.approx(pv_se, rel=0.01)

    # Triangular and trapezoidal waveforms yield positive finite core loss
    c_tri = compute_core_loss(get_core("E32/6/20"), mat, f, b_pk, temp_c=85.0, waveform="triangular")
    c_trap = compute_core_loss(get_core("E32/6/20"), mat, f, b_pk, temp_c=85.0, waveform="trapezoidal")
    assert c_tri.p_core_w > 0 and c_trap.p_core_w > 0


def test_faraday_shield_and_mil_std_461_cm_emi():
    unshielded = InterleavedPlanarTransformer.from_sequence("NoSh", "E22/6/16", "3F46", ["P", "S", "P", "S"])
    shielded = InterleavedPlanarTransformer.from_sequence("Sh", "E22/6/16", "3F46", ["SHIELD", "P", "S", "P", "S", "SHIELD"])
    lm = compute_magnetizing_inductance(unshielded)
    c_u = compute_transformer_capacitances(unshielded, lm, v_sw_v=48.0, dv_dt_v_per_ns=30.0)
    c_s = compute_transformer_capacitances(shielded, lm, v_sw_v=48.0, dv_dt_v_per_ns=30.0)
    assert c_s.has_shield and not c_u.has_shield
    assert c_s.c_cm_f < c_u.c_cm_f
    assert c_s.cm_emi_peak_a < c_u.cm_emi_peak_a
    i_pk, dbua = mil_std_461_cm_emi(100e-12, v_sw_v=48.0, dv_dt_v_per_ns=20.0, freq_hz=1e6)
    assert i_pk == pytest.approx(2.0, rel=1e-6)
    assert dbua > 60.0


@pytest.mark.parametrize("shape", ["rectangular", "octagonal", "circular"])
def test_spiral_shapes_greenhouse_vs_wheeler(shape):
    sp = PlanarSpiralInductor(
        name=f"Spiral_{shape}",
        shape=shape,
        outer_diameter_m=20e-3,
        turns_per_layer=5,
        trace_width_m=0.6e-3,
        trace_spacing_m=0.3e-3,
        stackup=PCBStackup(num_layers=2, copper_oz=2.0, dielectric_thickness_m=1.5e-3),
    )
    l_gh, k01 = compute_spiral_inductance_greenhouse(sp)
    l_wh = compute_spiral_inductance_wheeler(sp)
    assert l_gh > 0.5e-6
    assert 0.3 < k01 < 0.95
    assert l_gh == pytest.approx(l_wh, rel=0.15)
    rep = analyze_spiral(sp, freq_hz=2e6)
    assert rep.srf_hz > 10e6
    assert rep.r_ac_pri_ohm > rep.r_dc_pri_ohm
