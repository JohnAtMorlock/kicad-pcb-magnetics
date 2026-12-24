"""Regression tests for EM/physics corner cases (heavy copper, 4-mil interleaving,
multi-layer SRF, hot copper 125C, 5:1 rectangular & extreme trace/gap ratios, and
FR-4 / Rogers / ceramic substrates & KiCad stackup/DRC)."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest

from planar_engine.exporters.kicad import (
    export_kicad_pro_constraints,
    export_spiral_kicad_mod,
    export_spiral_kicad_pcb,
    verify_kicad_pcb_with_cli,
)
from planar_engine.models.cores import get_core
from planar_engine.models.geometry import (
    InterleavedPlanarTransformer,
    PCBStackup,
    PlanarSpiralInductor,
    WindingLayer,
    copper_resistivity,
)
from planar_engine.models.materials import get_material
from planar_engine.physics.capacitance import (
    compute_spiral_capacitance,
    compute_transformer_capacitances,
)
from planar_engine.physics.inductance import (
    compute_leakage_inductance,
    compute_spiral_inductance_greenhouse,
)
from planar_engine.physics.winding_loss import (
    compute_spiral_ac_resistance,
    compute_transformer_winding_loss,
)
from planar_engine.solvers.fastercap import find_fastercap, run_fastercap
from planar_engine.solvers.fasthenry import (
    find_fasthenry,
    generate_spiral_fasthenry_inp,
    run_fasthenry,
)
from planar_engine.solvers.py_peec import (
    _gmd_2d_rects_vec,
    extract_capacitance_bem,
    extract_spiral_peec,
    skin_adaptive_filament_counts,
)


def _rl_1port(res, idx: int = 0):
    f = res.freqs_hz[idx]
    z = res.z_matrices[idx][0, 0]
    return float(z.real), float(z.imag / (2.0 * math.pi * f))


def _spiral_ceff_from_matrix(cap_mat: np.ndarray, n_layers: int) -> float:
    c_eff = 0.0
    for i in range(n_layers):
        for j in range(i + 1, n_layers):
            c_mut = float(-cap_mat[i, j])
            if c_mut <= 0.0:
                continue
            a_i, b_i = (i / n_layers, 1.0 / n_layers) if (i % 2 == 0) else ((i + 1) / n_layers, -1.0 / n_layers)
            a_j, b_j = (j / n_layers, 1.0 / n_layers) if (j % 2 == 0) else ((j + 1) / n_layers, -1.0 / n_layers)
            da, db = a_i - a_j, b_i - b_j
            c_eff += c_mut * (da * da + da * db + (db * db) / 3.0)
    return c_eff


# ---------------------------------------------------------------- 1. Exact 2D GMD & Heavy Copper
def test_exact_2d_gmd_matches_numerical_quadrature():
    w1 = np.array([0.2e-3, 0.5e-3])
    h1 = np.array([0.035e-3, 0.070e-3])
    w2 = np.array([0.2e-3, 0.3e-3])
    h2 = np.array([0.035e-3, 0.050e-3])
    dx = np.array([0.0, 0.4e-3])
    dy = np.array([0.035e-3, 0.2e-3])
    gmd = _gmd_2d_rects_vec(w1, h1, w2, h2, dx, dy)
    # Vertically touching 0.2 x 0.035 mm bars: exact GMD ~ 69.38 um (strictly > self GMD 52.5 um)
    assert gmd[0] == pytest.approx(69.375e-6, rel=1e-3)
    assert gmd[0] > 0.2235 * (w1[0] + h1[0])
    # Separated bars at (0.4, 0.2) mm: exact GMD ~ 0.43176 mm
    assert gmd[1] == pytest.approx(0.431757e-3, rel=1e-5)


def test_heavy_copper_adaptive_filaments_and_analytical_bounded():
    # 4 oz (140 um) and 6 oz (210 um) at 5 MHz (delta ~ 29.6 um) must refine nh > 3
    nw4, nh4 = skin_adaptive_filament_counts(0.6e-3, 140e-6, 5e6, 20.0)
    nw6, nh6 = skin_adaptive_filament_counts(0.6e-3, 210e-6, 5e6, 20.0)
    assert nw4 == 7 and nh4 == 5
    assert nw6 == 7 and nh6 == 7

    sp6 = PlanarSpiralInductor(
        name="heavy_6oz",
        outer_diameter_m=20.0e-3,
        turns_per_layer=5,
        trace_width_m=0.6e-3,
        trace_spacing_m=0.3e-3,
        stackup=PCBStackup(num_layers=2, copper_oz=6.0, dielectric_thickness_m=1.5e-3, vias_per_transition=1),
        temp_c=20.0,
    )
    r_dc, r_ac_5m, fr_5m = compute_spiral_ac_resistance(sp6, 5e6)
    # Previously blew up to ~903 mOhm (+82%); bounded Dowell kernel stays in physical ~450-650 mOhm band
    assert 0.08 < r_dc < 0.10
    assert 0.45 < r_ac_5m < 0.65
    assert 5.0 < fr_5m < 7.5


@pytest.mark.skipif(find_fasthenry() is None, reason="FastHenry not installed")
def test_heavy_copper_6oz_peec_vs_live_fasthenry():
    sp6 = PlanarSpiralInductor(
        name="heavy_6oz_fh",
        outer_diameter_m=20.0e-3,
        turns_per_layer=5,
        trace_width_m=0.6e-3,
        trace_spacing_m=0.3e-3,
        stackup=PCBStackup(num_layers=2, copper_oz=6.0, dielectric_thickness_m=1.5e-3, vias_per_transition=1),
        temp_c=20.0,
    )
    peec = extract_spiral_peec(sp6, [1e3, 5e6])
    for idx, f in enumerate([1e3, 5e6]):
        fh = run_fasthenry(generate_spiral_fasthenry_inp(sp6, f, f, 1.0, nwinc=7, nhinc=7), timeout_s=240.0)
        r_f, l_f = _rl_1port(fh, 0)
        r_p, l_p = _rl_1port(peec, idx)
        assert abs(r_p - r_f) / r_f < 0.03, f"6oz R({f}Hz): PEEC={r_p*1e3:.2f} vs FH={r_f*1e3:.2f} mOhm"
        assert abs(l_p - l_f) / l_f < 0.015, f"6oz L({f}Hz): PEEC={l_p*1e9:.2f} vs FH={l_f*1e9:.2f} nH"


# ---------------------------------------------------------------- 2. Tight 4-mil Interleaved Transformer
def test_tight_4mil_interleaved_vs_noninterleaved_transformer():
    stack = PCBStackup(num_layers=4, copper_oz=2.0, dielectric_thickness_m=0.1016e-3, dielectric_er=4.2, vias_per_transition=4)
    psps = InterleavedPlanarTransformer(
        name="PSPS_4mil",
        core=get_core("E32/6/20"),
        material=get_material("3F46"),
        stackup=stack,
        layers=[
            WindingLayer("P", 2, parallel_group=0),
            WindingLayer("S", 2, parallel_group=0),
            WindingLayer("P", 2, parallel_group=1),
            WindingLayer("S", 2, parallel_group=0),
        ],
        temp_c=20.0,
    )
    ppss = InterleavedPlanarTransformer(
        name="PPSS_4mil",
        core=get_core("E32/6/20"),
        material=get_material("3F46"),
        stackup=stack,
        layers=[
            WindingLayer("P", 2, parallel_group=0),
            WindingLayer("P", 2, parallel_group=1),
            WindingLayer("S", 2, parallel_group=0),
            WindingLayer("S", 2, parallel_group=0),
        ],
        temp_c=20.0,
    )
    # Interleaving cuts L_lk and 5 MHz R_ac dramatically, while increasing C_iw ~3x (3 P-S interfaces vs 1)
    assert compute_leakage_inductance(psps) < 0.35 * compute_leakage_inductance(ppss)
    w_psps = compute_transformer_winding_loss(psps, 5e6, 1.0)
    w_ppss = compute_transformer_winding_loss(ppss, 5e6, 1.0)
    assert w_psps.r_ac_total_referred_pri_ohm < 0.50 * w_ppss.r_ac_total_referred_pri_ohm

    c_psps = compute_transformer_capacitances(psps, 10e-6)
    c_ppss = compute_transformer_capacitances(ppss, 10e-6)
    assert c_psps.c_iw_f == pytest.approx(3.0 * c_ppss.c_iw_f, rel=1e-6)

    bem_psps = extract_capacitance_bem(psps)
    bem_ppss = extract_capacitance_bem(ppss)
    assert bem_psps.mutual_cap_f(0, 1) > 2.5 * bem_ppss.mutual_cap_f(0, 1)


# ---------------------------------------------------------------- 3. Multi-Layer High-Turn Coils & SRF
def test_multilayer_spiral_capacitance_scales_as_4_over_3_nl_squared():
    # Going from 2L -> 4L -> 6L at fixed per-layer geometry reduces C_eff because each layer carries V/N_L
    caps = []
    for nl in (2, 4, 6):
        sp = PlanarSpiralInductor(
            name=f"ml_{nl}L",
            outer_diameter_m=25.0e-3,
            turns_per_layer=6,
            trace_width_m=0.6e-3,
            trace_spacing_m=0.3e-3,
            stackup=PCBStackup(num_layers=nl, copper_oz=2.0, dielectric_thickness_m=0.2e-3, dielectric_er=4.2, vias_per_transition=1),
            temp_c=20.0,
        )
        l_gh, _ = compute_spiral_inductance_greenhouse(sp)
        c_an, srf_an = compute_spiral_capacitance(sp, l_gh)
        caps.append(c_an)
        assert srf_an > 5.0e6
    # C_eff(4L) < C_eff(2L) and C_eff(6L) < C_eff(4L) (previously grew linearly with N_L - 1!)
    assert caps[2] < caps[1] < caps[0]


@pytest.mark.skipif(find_fasthenry() is None, reason="FastHenry not installed")
def test_4layer_8turn_coil_peec_vs_live_fasthenry():
    sp4 = PlanarSpiralInductor(
        name="coil_4L_8T",
        outer_diameter_m=25.0e-3,
        turns_per_layer=8,
        trace_width_m=0.5e-3,
        trace_spacing_m=0.25e-3,
        stackup=PCBStackup(num_layers=4, copper_oz=2.0, dielectric_thickness_m=0.2e-3, dielectric_er=4.2, vias_per_transition=1),
        temp_c=20.0,
    )
    peec = extract_spiral_peec(sp4, [1e6], nwinc=5, nhinc=3)
    fh = run_fasthenry(generate_spiral_fasthenry_inp(sp4, 1e6, 1e6, 1.0, nwinc=5, nhinc=3), timeout_s=240.0)
    r_p, l_p = _rl_1port(peec, 0)
    r_f, l_f = _rl_1port(fh, 0)
    # Previously PEEC blew up +46.5% due to 4x4 GL quadrature on slanted inter-layer bridges
    assert abs(r_p - r_f) / r_f < 0.04, f"4L8T R(1MHz): PEEC={r_p*1e3:.1f} vs FH={r_f*1e3:.1f} mOhm"
    assert abs(l_p - l_f) / l_f < 0.015, f"4L8T L(1MHz): PEEC={l_p*1e6:.3f} vs FH={l_f*1e6:.3f} uH"


# ---------------------------------------------------------------- 4. Hot Copper (125 C vs 20 C)
def test_hot_copper_125c_increases_rdc_and_lowers_fr():
    sp_20 = PlanarSpiralInductor(name="t20", temp_c=20.0)
    sp_125 = PlanarSpiralInductor(name="t125", temp_c=125.0)
    expected_ratio = 1.0 + 0.00393 * 105.0
    assert copper_resistivity(125.0) / copper_resistivity(20.0) == pytest.approx(expected_ratio, rel=1e-9)

    p20 = extract_spiral_peec(sp_20, [1e3, 5e6])
    p125 = extract_spiral_peec(sp_125, [1e3, 5e6])
    r20_dc, _ = _rl_1port(p20, 0)
    r20_5m, _ = _rl_1port(p20, 1)
    r125_dc, _ = _rl_1port(p125, 0)
    r125_5m, _ = _rl_1port(p125, 1)

    assert r125_dc / r20_dc == pytest.approx(expected_ratio, rel=1e-4)
    # Higher resistivity -> deeper skin depth -> lower F_r = R_ac / R_dc at 125 C than at 20 C
    assert (r125_5m / r125_dc) < (r20_5m / r20_dc)


# ---------------------------------------------------------------- 5. 5:1 Rectangular & Extreme Trace/Gap + DRC
def test_rectangular_5to1_and_extreme_trace_gap_drc(tmp_path: Path):
    rect_5to1 = PlanarSpiralInductor(
        name="rect_50x10",
        shape="rectangular",
        outer_diameter_m=50.0e-3,
        outer_height_m=10.0e-3,
        turns_per_layer=3,
        trace_width_m=0.6e-3,
        trace_spacing_m=0.3e-3,
        stackup=PCBStackup(num_layers=2, copper_oz=2.0, dielectric_thickness_m=1.5e-3, vias_per_transition=1),
        temp_c=20.0,
    )
    assert rect_5to1.effective_outer_height_m == pytest.approx(10.0e-3)
    mod_txt = export_spiral_kicad_mod(rect_5to1, strict=False)
    assert "(fp_rect (start -26.0000 -6.0000) (end 26.0000 6.0000)" in mod_txt

    tight = PlanarSpiralInductor(
        name="tight_015",
        shape="rectangular",
        outer_diameter_m=15.0e-3,
        turns_per_layer=6,
        trace_width_m=0.15e-3,
        trace_spacing_m=0.15e-3,
        stackup=PCBStackup(
            num_layers=2, copper_oz=1.0, dielectric_thickness_m=0.8e-3,
            vias_per_transition=1, via_drill_m=0.2e-3, via_pad_m=0.4e-3, via_clearance_m=0.15e-3,
        ),
        temp_c=20.0,
    )
    wide = PlanarSpiralInductor(
        name="wide_3mm",
        shape="rectangular",
        outer_diameter_m=30.0e-3,
        turns_per_layer=3,
        trace_width_m=3.0e-3,
        trace_spacing_m=0.2e-3,
        stackup=PCBStackup(num_layers=2, copper_oz=2.0, dielectric_thickness_m=1.5e-3, vias_per_transition=2),
        temp_c=20.0,
    )

    for sp in (rect_5to1, tight, wide):
        pcb_file = tmp_path / f"{sp.name}.kicad_pcb"
        pcb_file.write_text(export_spiral_kicad_pcb(sp, strict=False), encoding="utf-8")
        if sp.trace_width_m < 0.2e-3 or sp.stackup.via_drill_m < 0.3e-3:
            pro_file = pcb_file.with_suffix(".kicad_pro")
            pro_file.write_text(
                export_kicad_pro_constraints(
                    min_track_width_mm=sp.trace_width_m * 1e3,
                    min_clearance_mm=sp.trace_spacing_m * 1e3,
                    min_hole_mm=sp.stackup.via_drill_m * 1e3,
                    min_via_diameter_mm=(sp.stackup.via_pad_m or 0.4e-3) * 1e3,
                ),
                encoding="utf-8",
            )
        res = verify_kicad_pcb_with_cli(pcb_file)
        if not res["available"]:
            pytest.skip("kicad-cli not installed")
        assert res["passed"], f"DRC failed for {sp.name}: {res}"
        assert res["violations"] == 0 and res["unconnected"] == 0


# ---------------------------------------------------------------- 6. Substrates & Dielectrics
@pytest.mark.parametrize(
    "mat,er,loss_tan",
    [
        ("FR4", 4.4, 0.02),
        ("Rogers_RT5880", 2.2, 0.0009),
        ("Rogers_RO4350B", 3.48, 0.0037),
        ("Al2O3", 9.8, 0.0003),
        ("AlN", 8.8, 0.0005),
    ],
)
def test_dielectric_er_scaling_and_kicad_stackup_export(mat: str, er: float, loss_tan: float):
    sp_ref = PlanarSpiralInductor(
        name="ref_er1",
        stackup=PCBStackup(num_layers=2, copper_oz=2.0, dielectric_thickness_m=0.8e-3, dielectric_er=1.0, vias_per_transition=1),
        temp_c=20.0,
    )
    sp = PlanarSpiralInductor(
        name=f"sub_{mat}",
        stackup=PCBStackup(
            num_layers=2, copper_oz=2.0, dielectric_thickness_m=0.8e-3,
            dielectric_er=er, dielectric_material=mat, dielectric_loss_tangent=loss_tan, vias_per_transition=1,
        ),
        temp_c=20.0,
    )
    c01_ref = extract_capacitance_bem(sp_ref).mutual_cap_f(0, 1)
    c01 = extract_capacitance_bem(sp).mutual_cap_f(0, 1)
    assert c01 / c01_ref == pytest.approx(er, rel=1e-6)

    pcb = export_spiral_kicad_pcb(sp, strict=False)
    assert f'(material "{mat}")' in pcb
    assert f"(epsilon_r {er:.3f})" in pcb
    assert "(thickness 0.800000)" in pcb


def test_fr4_thickness_sweep_monotonic_capacitance_and_srf():
    thicknesses = [0.1e-3, 0.8e-3, 1.6e-3, 3.2e-3]
    c_bem_list = []
    c_an_list = []
    srf_an_list = []
    for d in thicknesses:
        sp = PlanarSpiralInductor(
            name=f"fr4_{d*1e3:.1f}mm",
            stackup=PCBStackup(num_layers=2, copper_oz=2.0, dielectric_thickness_m=d, dielectric_er=4.4, vias_per_transition=1),
            temp_c=20.0,
        )
        l_gh, _ = compute_spiral_inductance_greenhouse(sp)
        c_an, srf_an = compute_spiral_capacitance(sp, l_gh)
        c_bem = _spiral_ceff_from_matrix(extract_capacitance_bem(sp).cap_matrix_f, 2)
        c_bem_list.append(c_bem)
        c_an_list.append(c_an)
        srf_an_list.append(srf_an)
    # Thicker FR-4 => monotonically lower capacitance and higher SRF
    assert c_bem_list[0] > c_bem_list[1] > c_bem_list[2] > c_bem_list[3]
    assert c_an_list[0] > c_an_list[1] > c_an_list[2] > c_an_list[3]
    assert srf_an_list[0] < srf_an_list[1] < srf_an_list[2] < srf_an_list[3]
