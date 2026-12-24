"""Comprehensive adversarial audit tests for via physics, geometry, thermal/EM, KiCad DRC, and graceful failure."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from planar_engine.exporters.kicad import (
    export_spiral_kicad_mod,
    export_spiral_kicad_pcb,
    export_transformer_kicad_mod,
    export_transformer_kicad_pcb,
    verify_kicad_pcb_with_cli,
)
from planar_engine.models.geometry import (
    InterleavedPlanarTransformer,
    PCBStackup,
    PlanarSpiralInductor,
)
from planar_engine.pareto import ParetoSweepConfig, run_pareto_sweep
from planar_engine.physics.analyzer import analyze_spiral, analyze_transformer
from planar_engine.physics.vias import (
    ViaDesignError,
    audit_spiral_vias,
    audit_transformer_vias,
    compute_via_bank_physics,
    effective_via_pad_m,
    min_via_pitch_m,
    via_array_crowding_factor,
    via_bank_inductance_h,
    via_skin_factor,
)
from planar_engine.physics.winding_loss import (
    compute_spiral_ac_resistance,
    compute_transformer_winding_loss,
    via_array_resistance,
)
from planar_engine.solvers.fasthenry import (
    TerminationGeometry,
    default_termination_geometry,
    generate_termination_fasthenry_inp,
)
from planar_engine.solvers.py_peec import extract_termination_leakage_peec


# ---------------------------------------------------------------------------
# 1. Input & Geometric Validity (Impossible Cases)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "kwargs",
    [
        {"via_drill_m": 0.0},
        {"via_drill_m": -0.3e-3},
        {"via_drill_m": float("nan")},
        {"via_drill_m": float("inf")},
        {"via_plating_m": 0.0},
        {"via_plating_m": -25e-6},
        {"vias_per_transition": -1},
        {"via_pad_m": 0.0},
        {"via_pad_m": -0.5e-3},
        {"via_clearance_m": -0.1e-3},
        {"num_layers": 0},
        {"num_layers": 2, "dielectric_thickness_m": 0.0},
    ],
)
def test_stackup_rejects_mathematically_invalid_via_inputs(kwargs):
    with pytest.raises(ValueError):
        PCBStackup(**kwargs)


def test_via_pad_leq_drill_and_small_annular_ring_flagged():
    xfmr_leq = InterleavedPlanarTransformer.from_sequence("BadPad", "E32/6/20", "3F46", ["P", "S", "P", "S"])
    xfmr_leq.stackup.via_drill_m = 0.30e-3
    xfmr_leq.stackup.via_pad_m = 0.28e-3  # pad < drill
    rep = analyze_transformer(xfmr_leq, freq_hz=1e6, v_pri_v=48.0, i_pri_rms_a=5.0)
    assert not rep.feasible
    codes = {e["code"] for e in rep.via_audit["errors"]}
    assert "VIA_PAD_LEQ_DRILL" in codes
    with pytest.raises(ViaDesignError):
        export_transformer_kicad_pcb(xfmr_leq)

    xfmr_ar = InterleavedPlanarTransformer.from_sequence("ThinAR", "E32/6/20", "3F46", ["P", "S", "P", "S"])
    xfmr_ar.stackup.via_drill_m = 0.30e-3
    xfmr_ar.stackup.via_pad_m = 0.40e-3  # annular ring = 0.05 mm < 0.10 mm min
    va = audit_transformer_vias(xfmr_ar, freq_hz=1e6, i_pri_rms_a=5.0)
    assert not va.feasible
    assert any(e.code == "ANNULAR_RING_TOO_SMALL" for e in va.errors)


def test_plating_exceeds_drill_radius_flagged():
    xfmr = InterleavedPlanarTransformer.from_sequence("ThickPlate", "E32/6/20", "3F46", ["P", "S", "P", "S"])
    xfmr.stackup.via_drill_m = 0.20e-3
    xfmr.stackup.via_plating_m = 0.12e-3  # > 0.10 mm radius
    va = audit_transformer_vias(xfmr, freq_hz=1e6, i_pri_rms_a=2.0)
    assert not va.feasible
    assert any(e.code == "PLATING_EXCEEDS_RADIUS" for e in va.errors)


def test_aspect_ratio_warning_and_hard_error():
    # 4L board with 0.8 mm dielectric -> ~2.68 mm thick; 0.25 mm drill -> 10.7:1 (warning)
    sp_warn = PlanarSpiralInductor(
        "AspectWarn", "rectangular", 20e-3, 3, 0.6e-3, 0.3e-3,
        stackup=PCBStackup(num_layers=4, copper_oz=2.0, dielectric_thickness_m=0.8e-3, via_drill_m=0.25e-3),
    )
    va_w = audit_spiral_vias(sp_warn, freq_hz=1e6, i_rms_a=1.0)
    assert va_w.feasible
    assert any(w.code == "ASPECT_RATIO_HIGH" for w in va_w.warnings)

    # 6L board with 0.8 mm dielectric -> ~4.4 mm thick; 0.20 mm drill -> 22:1 (hard error)
    sp_err = PlanarSpiralInductor(
        "AspectErr", "rectangular", 20e-3, 3, 0.6e-3, 0.3e-3,
        stackup=PCBStackup(num_layers=6, copper_oz=2.0, dielectric_thickness_m=0.8e-3, via_drill_m=0.20e-3),
    )
    va_e = audit_spiral_vias(sp_err, freq_hz=1e6, i_rms_a=1.0)
    assert not va_e.feasible
    assert any(e.code == "ASPECT_RATIO_IMPOSSIBLE" for e in va_e.errors)
    with pytest.raises(ViaDesignError):
        export_spiral_kicad_pcb(sp_err)


def test_via_array_overflow_and_inner_diameter_exceeded():
    # Requesting 40 vias per transition on an E18/4/10 core physically overflows the landing zone
    xfmr = InterleavedPlanarTransformer.from_sequence("Overflow", "E18/4/10", "3F46", ["P", "S", "P", "S"])
    xfmr.stackup.vias_per_transition = 40
    va = audit_transformer_vias(xfmr, freq_hz=1e6, i_pri_rms_a=5.0)
    assert not va.feasible
    assert any(e.code == "VIA_ARRAY_OVERFLOW" for e in va.errors)
    assert va.max_vias_fit < 40
    with pytest.raises(ViaDesignError):
        export_transformer_kicad_pcb(xfmr)

    # Spiral whose inner cavity is too small for even a single via pad
    sp_tiny_id = PlanarSpiralInductor(
        "TinyID", "rectangular", 8.0e-3, 4, 0.6e-3, 0.3e-3,
        stackup=PCBStackup(num_layers=2, copper_oz=2.0, dielectric_thickness_m=1.0e-3, via_drill_m=0.6e-3),
    )
    # inner_diameter = 8 - 2*(4*0.6 + 3*0.3) = 1.4 mm; pad = 0.9 mm; clear_id = 1.0 mm -> 1 fits, 4 overflows
    va_sp = audit_spiral_vias(sp_tiny_id, freq_hz=1e6, i_rms_a=1.0)
    assert not va_sp.feasible
    assert any(e.code == "VIA_ARRAY_OVERFLOW" for e in va_sp.errors)

    # Even larger drill (1.2 mm -> pad 1.5 mm > 1.4 mm ID) -> VIA_EXCEEDS_INNER_DIAMETER
    sp_tiny_id.stackup.via_drill_m = 1.2e-3
    va_sp2 = audit_spiral_vias(sp_tiny_id, freq_hz=1e6, i_rms_a=1.0)
    assert not va_sp2.feasible
    assert any(e.code == "VIA_EXCEEDS_INNER_DIAMETER" for e in va_sp2.errors)


def test_zero_vias_for_transition_and_single_layer_handling():
    xfmr_zero = InterleavedPlanarTransformer.from_sequence("ZeroVias", "E32/6/20", "3F46", ["P", "S", "P", "S"])
    xfmr_zero.stackup.vias_per_transition = 0
    va = audit_transformer_vias(xfmr_zero, freq_hz=1e6, i_pri_rms_a=2.0)
    assert not va.feasible
    assert any(e.code == "ZERO_VIAS_FOR_TRANSITION" for e in va.errors)

    # Single-layer spiral with vias_per_transition > 0 warns cleanly and stays feasible
    sp_1l = PlanarSpiralInductor(
        "SingleLayer", "rectangular", 16e-3, 4, 0.5e-3, 0.25e-3,
        stackup=PCBStackup(num_layers=1, copper_oz=2.0, dielectric_thickness_m=0.0, vias_per_transition=4),
    )
    va_1l = audit_spiral_vias(sp_1l, freq_hz=1e6, i_rms_a=1.0)
    assert va_1l.feasible
    assert any(w.code == "SINGLE_LAYER_NO_STITCHING" for w in va_1l.warnings)

    # Odd 3-layer series spiral warns about Terminal 2 landing inside cavity
    sp_3l = PlanarSpiralInductor(
        "Odd3L", "rectangular", 20e-3, 3, 0.6e-3, 0.3e-3,
        stackup=PCBStackup(num_layers=3, copper_oz=2.0, dielectric_thickness_m=0.4e-3, vias_per_transition=2),
    )
    va_3l = audit_spiral_vias(sp_3l, freq_hz=1e6, i_rms_a=1.0)
    assert any(w.code == "ODD_LAYER_SERIES_SPIRAL" for w in va_3l.warnings)


def test_negative_current_invalid_freq_and_extreme_500a_fusing():
    xfmr = InterleavedPlanarTransformer.from_sequence("E18HiI", "E18/4/10", "3F46", ["P", "S", "P", "S"])

    # Negative current -> graceful infeasible report, no crash or NaN
    rep_neg = analyze_transformer(xfmr, freq_hz=1e6, v_pri_v=48.0, i_pri_rms_a=-10.0)
    assert not rep_neg.feasible
    assert math.isfinite(rep_neg.p_total_w)
    assert any(e["code"] == "NEGATIVE_CURRENT" for e in rep_neg.via_audit["errors"])

    # Zero frequency -> graceful infeasible report, no ZeroDivisionError
    rep_f0 = analyze_transformer(xfmr, freq_hz=0.0, v_pri_v=48.0, i_pri_rms_a=5.0)
    assert not rep_f0.feasible
    assert any(e["code"] == "INVALID_FREQUENCY" for e in rep_f0.via_audit["errors"])

    # 500 A on an E18 core -> flags fusing hazard / thermal infeasibility cleanly
    rep_500a = analyze_transformer(xfmr, freq_hz=1e6, v_pri_v=48.0, i_pri_rms_a=500.0)
    assert not rep_500a.feasible
    err_codes = {e["code"] for e in rep_500a.via_audit["errors"]}
    assert err_codes & {"VIA_FUSING_HAZARD", "VIA_THERMAL_INFEASIBLE", "VIA_AMPACITY_OVERLOAD"}
    assert math.isfinite(rep_500a.p_total_w)


# ---------------------------------------------------------------------------
# 2. Physics, Thermal & EM Modeling
# ---------------------------------------------------------------------------

def test_via_barrel_dc_ac_skin_crowding_and_inductance():
    # Invalid inputs to via_array_resistance raise ValueError
    with pytest.raises(ValueError):
        via_array_resistance(0.0, 25e-6, 0.4e-3, 4)
    with pytest.raises(ValueError):
        via_array_resistance(0.3e-3, 0.0, 0.4e-3, 4)
    with pytest.raises(ValueError):
        via_array_resistance(0.3e-3, 25e-6, 0.4e-3, -2)
    # Zero vias over non-zero span is an open circuit (inf), never 0.0 Ohm
    assert math.isinf(via_array_resistance(0.3e-3, 25e-6, 0.4e-3, 0))

    # Skin effect increases barrel resistance at 20 MHz vs DC for 35 um plating
    assert via_skin_factor(35e-6, 20e6, temp_c=85.0) > via_skin_factor(35e-6, 100e3, temp_c=85.0) >= 1.0
    # Crowding factor > 1 for parallel banks and increases with frequency
    assert via_array_crowding_factor(4, 0.8e-3, 0.3e-3, 5e6) > via_array_crowding_factor(4, 0.8e-3, 0.3e-3, 10.0) > 1.0

    # Temperature dependence: 100 C > 25 C
    r_25 = via_array_resistance(0.3e-3, 25e-6, 1.0e-3, 4, temp_c=25.0)
    r_100 = via_array_resistance(0.3e-3, 25e-6, 1.0e-3, 4, temp_c=100.0)
    assert r_100 > r_25 * 1.25

    # Parallel via bank inductance: less than single via, greater than L_single / N due to mutual coupling
    l1 = via_bank_inductance_h(1.6e-3, 0.3e-3, num_vias=1)
    l4 = via_bank_inductance_h(1.6e-3, 0.3e-3, num_vias=4, pitch_m=0.8e-3)
    assert l1 / 4.0 < l4 < l1

    # Spiral AC resistance responds to vias_per_transition
    sp1 = PlanarSpiralInductor("V1", "rectangular", 20e-3, 4, 0.6e-3, 0.3e-3, PCBStackup(num_layers=2, dielectric_thickness_m=1.5e-3, vias_per_transition=1))
    sp4 = PlanarSpiralInductor("V4", "rectangular", 20e-3, 4, 0.6e-3, 0.3e-3, PCBStackup(num_layers=2, dielectric_thickness_m=1.5e-3, vias_per_transition=4))
    r_dc1, r_ac1, _ = compute_spiral_ac_resistance(sp1, 5e6)
    r_dc4, r_ac4, _ = compute_spiral_ac_resistance(sp4, 5e6)
    assert r_dc1 > r_dc4 and r_ac1 > r_ac4

    # Thermal physics bank check: 1 via at 10 A overheats; 12 vias at 10 A stays cool
    p_hot = compute_via_bank_physics(0.3e-3, 25e-6, 1.0e-3, num_vias=1, i_rms_a=10.0, freq_hz=1e6)
    p_cool = compute_via_bank_physics(0.3e-3, 25e-6, 1.0e-3, num_vias=12, i_rms_a=10.0, freq_hz=1e6)
    assert p_hot.delta_t_via_c > 60.0
    assert p_cool.delta_t_via_c < 30.0
    assert p_hot.min_vias_thermal >= 4


def test_min_via_pitch_enforces_drill_wall_and_pad_clearance():
    st = PCBStackup(via_drill_m=0.3e-3, via_pad_m=0.52e-3, via_clearance_m=0.20e-3)
    # pad + clearance = 0.72 mm; drill + 0.25 mm = 0.55 mm -> 0.72 mm governs
    assert min_via_pitch_m(st) == pytest.approx(0.72e-3, rel=1e-6)
    st2 = PCBStackup(via_drill_m=0.3e-3, via_pad_m=0.50e-3, via_clearance_m=0.01e-3)
    # pad + clearance = 0.51 mm < drill + 0.25 mm = 0.55 mm -> drill wall governs
    assert min_via_pitch_m(st2) == pytest.approx(0.55e-3, rel=1e-6)


# ---------------------------------------------------------------------------
# 3. KiCad Export & Live kicad-cli DRC Verification (0 Violations, 0 Unconnected)
# ---------------------------------------------------------------------------

def _assert_no_duplicate_vias(pcb_text: str) -> int:
    coords = re.findall(r"\(via \(at ([0-9.-]+) ([0-9.-]+)\)", pcb_text)
    rounded = [(round(float(x), 3), round(float(y), 3)) for x, y in coords]
    assert len(rounded) == len(set(rounded)), f"Duplicate vias found: {rounded}"
    return len(rounded)


@pytest.mark.parametrize(
    "label,factory,min_vias",
    [
        ("spiral_1L_rect", lambda: PlanarSpiralInductor("Sp1L", "rectangular", 20e-3, 4, 0.6e-3, 0.3e-3, PCBStackup(num_layers=1, copper_oz=2.0, dielectric_thickness_m=0.0, vias_per_transition=0)), 0),
        ("spiral_2L_rect", lambda: PlanarSpiralInductor("Sp2L", "rectangular", 20e-3, 4, 0.6e-3, 0.3e-3, PCBStackup(num_layers=2, copper_oz=2.0, dielectric_thickness_m=1.5e-3)), 4),
        ("spiral_4L_rect", lambda: PlanarSpiralInductor("Sp4L", "rectangular", 20e-3, 4, 0.6e-3, 0.3e-3, PCBStackup(num_layers=4, copper_oz=2.0, dielectric_thickness_m=0.3e-3)), 12),
        ("spiral_2L_par",  lambda: PlanarSpiralInductor("Sp2Par", "rectangular", 20e-3, 4, 0.6e-3, 0.3e-3, PCBStackup(num_layers=2, copper_oz=2.0, dielectric_thickness_m=1.0e-3), layers_in_series=False), 2),
        ("spiral_2L_oct",  lambda: PlanarSpiralInductor("SpOct", "octagonal", 16e-3, 4, 0.5e-3, 0.25e-3, PCBStackup(num_layers=2, copper_oz=2.0, dielectric_thickness_m=1.0e-3)), 4),
        ("spiral_2L_circ", lambda: PlanarSpiralInductor("SpCirc", "circular", 18e-3, 4, 0.5e-3, 0.25e-3, PCBStackup(num_layers=2, copper_oz=2.0, dielectric_thickness_m=1.0e-3)), 4),
        ("xfmr_2L_E22",    lambda: InterleavedPlanarTransformer.from_sequence("Xfmr2L", "E22/6/16", "3F46", ["P", "S"], turns_per_primary_layer=2, turns_per_secondary_layer=1), 0),
        ("xfmr_4L_E32",    lambda: InterleavedPlanarTransformer.from_sequence("Xfmr4L", "E32/6/20", "3F46", ["P", "S", "P", "S"], turns_per_primary_layer=2, turns_per_secondary_layer=1), 8),
        ("xfmr_6L_E18",    lambda: InterleavedPlanarTransformer.from_sequence("Xfmr6L", "E18/4/10", "3F46", ["P", "S", "P", "S", "P", "S"], turns_per_primary_layer=3, turns_per_secondary_layer=1), 8),
        ("xfmr_8L_E32",    lambda: InterleavedPlanarTransformer.from_sequence("Xfmr8L", "E32/6/20", "3F46", ["P", "S", "P", "S", "P", "S", "P", "S"], turns_per_primary_layer=2, turns_per_secondary_layer=1), 8),
    ],
)
def test_live_kicad_cli_drc_zero_violations_across_stacks(tmp_path: Path, label, factory, min_vias):
    obj = factory()
    if isinstance(obj, PlanarSpiralInductor):
        pcb = export_spiral_kicad_pcb(obj)
        mod = export_spiral_kicad_mod(obj)
    else:
        pcb = export_transformer_kicad_pcb(obj)
        mod = export_transformer_kicad_mod(obj)

    assert len(mod) > 100
    n_vias = _assert_no_duplicate_vias(pcb)
    assert n_vias >= min_vias

    pcb_file = tmp_path / f"{label}.kicad_pcb"
    pcb_file.write_text(pcb, encoding="utf-8")
    res = verify_kicad_pcb_with_cli(pcb_file)
    if res["available"]:
        assert res["violations"] == 0, f"{label} had DRC violations: {res}"
        assert res["unconnected"] == 0, f"{label} had unconnected items: {res}"
        assert res["passed"], f"{label} failed DRC: {res}"


def test_verify_kicad_cli_catches_deliberate_via_short(tmp_path: Path):
    """Ensure verify_kicad_pcb_with_cli strictly fails when a through-hole via shorts P to S."""
    xfmr = InterleavedPlanarTransformer.from_sequence("ShortTest", "E32/6/20", "3F46", ["P", "S", "P", "S"])
    pcb = export_transformer_kicad_pcb(xfmr)
    # Inject a deliberate Primary (net 1) via right on top of Secondary (net 2) via bank
    sec_match = re.search(r'\(via \(at ([0-9.-]+) ([0-9.-]+)\) \(size ([0-9.-]+)\) \(drill ([0-9.-]+)\) \(layers "F\.Cu" "B\.Cu"\) \(net 2\)', pcb)
    assert sec_match is not None
    sx, sy, sz, sd = sec_match.groups()
    # Put the injected via right before the final closing paren
    idx = pcb.rfind(")")
    shorted_pcb = pcb[:idx] + f'  (via (at {float(sx)+0.05:.4f} {sy}) (size {sz}) (drill {sd}) (layers "F.Cu" "B.Cu") (net 1) (uuid "00000000-0000-4000-8000-000000000099"))\n)\n'

    pcb_file = tmp_path / "shorted.kicad_pcb"
    pcb_file.write_text(shorted_pcb, encoding="utf-8")
    res = verify_kicad_pcb_with_cli(pcb_file)
    if res["available"]:
        assert not res["passed"]
        assert res["violations"] > 0


# ---------------------------------------------------------------------------
# 4. Solvers & Pareto Graceful Failure Contract
# ---------------------------------------------------------------------------

def test_peec_and_fasthenry_reject_invalid_termination_vias():
    xfmr = InterleavedPlanarTransformer.from_sequence("TermTest", "E32/6/20", "3F46", ["P", "S", "P", "S"])
    g_bad_drill = default_termination_geometry(xfmr)
    g_bad_drill.via_drill_m = 0.0
    with pytest.raises(ValueError):
        extract_termination_leakage_peec(xfmr, freq_hz=1e6, geom=g_bad_drill)
    with pytest.raises(ValueError):
        generate_termination_fasthenry_inp(xfmr, geom=g_bad_drill, freq_hz=1e6)

    g_bad_n = default_termination_geometry(xfmr)
    g_bad_n.vias_parallel = 0
    with pytest.raises(ValueError):
        extract_termination_leakage_peec(xfmr, freq_hz=1e6, geom=g_bad_n)
    with pytest.raises(ValueError):
        generate_termination_fasthenry_inp(xfmr, geom=g_bad_n, freq_hz=1e6)


def test_pareto_filters_via_infeasible_extreme_current():
    cfg = ParetoSweepConfig(
        topology="transformer",
        cores=["E18/4/10"],
        materials=["3F46"],
        freqs_mhz=[1.0],
        copper_oz_list=[2.0],
        v_pri_v=48.0,
        i_pri_rms_a=500.0,  # Impossible for E18 via bank
        p_out_w=1000.0,
        verify_top_n=0,
    )
    res = run_pareto_sweep(cfg)
    assert len(res.pareto_front) == 0
