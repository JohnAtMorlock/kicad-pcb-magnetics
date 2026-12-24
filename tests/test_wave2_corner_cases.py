"""Regression tests for Wave 2 EM/physics corner cases.

Family 1: mixed-weight & asymmetric-dielectric stackups
Family 2: split vs closed Faraday shields
Family 3: gapped-core fringing loss
Family 4: 8-20 layer stacked coils
Family 5: trapezoidal etch-back, outer-layer solder mask, ENIG finish
Family 6: fast-edge GaN harmonic AC loss
Plus odd-layer KiCad board padding (>= 3 layers, odd count -> next even copper count).
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from planar_engine.exporters.kicad import (
    _kicad_board_layer_count,
    export_spiral_kicad_pcb,
    export_transformer_kicad_pcb,
)
from planar_engine.models.geometry import (
    COPPER_OZ_TO_M,
    InterleavedPlanarTransformer,
    PCBStackup,
    PlanarSpiralInductor,
    copper_resistivity,
    skin_depth,
)
from planar_engine.physics.capacitance import (
    compute_spiral_capacitance,
    compute_transformer_capacitances,
    solder_mask_outer_er_eff,
)
from planar_engine.physics.inductance import (
    compute_magnetizing_inductance,
    compute_spiral_inductance_greenhouse,
)
from planar_engine.physics.winding_loss import (
    _gap_fringing_factor,
    compute_spiral_ac_resistance,
    compute_spiral_harmonic_loss,
    compute_transformer_winding_loss,
    enig_ac_resistance_factor,
    trapezoidal_effective_width_m,
    waveform_harmonics,
)
from planar_engine.solvers.fasthenry import find_fasthenry, generate_spiral_fasthenry_inp, run_fasthenry
from planar_engine.solvers.py_fem_core import (
    solve_gapped_winding_fringing_fem,
    solve_transformer_core_py_fem,
)
from planar_engine.solvers.py_peec import extract_spiral_peec


def _kicad_cli() -> str | None:
    from planar_engine.solvers.discovery import find_tool

    return find_tool("kicad-cli", ("KICAD_CLI",))


def _drc_severity_all(pcb_text: str, tmp_path: Path, name: str) -> dict:
    exe = _kicad_cli()
    if exe is None:
        pytest.skip("kicad-cli not installed")
    pcb = tmp_path / f"{name}.kicad_pcb"
    pcb.write_text(pcb_text, encoding="utf-8")
    rep = tmp_path / f"{name}.drc.json"
    proc = subprocess.run(
        [exe, "pcb", "drc", "--severity-all", "--format", "json", "-o", str(rep), str(pcb)],
        capture_output=True, text=True, timeout=120,
    )
    assert rep.exists(), f"kicad-cli failed to load {name}: {proc.stderr.strip()}"
    data = json.loads(rep.read_text(encoding="utf-8"))
    return {
        "returncode": proc.returncode,
        "violations": data.get("violations", []),
        "unconnected": data.get("unconnected_items", []),
    }


def _declared_cu_layers(pcb_text: str) -> list[str]:
    block = pcb_text.split("(layers", 1)[1].split("(setup", 1)[0]
    return re.findall(r'\(\d+ "([^"]+\.Cu)"', block)


def _stackup_entries(pcb_text: str) -> list[tuple[str, float]]:
    return [
        (m.group(1), float(m.group(2)))
        for m in re.finditer(r'\(layer "([^"]+)" \(type "[^"]+"\) \(thickness ([0-9.]+)\)', pcb_text)
    ]


def _mixed_spiral(oz, diel=None, name="mixed") -> PlanarSpiralInductor:
    st = PCBStackup(
        num_layers=4, copper_oz=2.0, layer_copper_oz=list(oz),
        dielectric_thickness_m=0.20e-3,
        layer_dielectric_m=None if diel is None else list(diel),
    )
    return PlanarSpiralInductor(
        name=name, outer_diameter_m=14.0e-3, turns_per_layer=2,
        trace_width_m=0.8e-3, trace_spacing_m=0.3e-3, stackup=st, layers_in_series=True,
    )


def _shield_xfmr(seq, split=True, name="xf") -> InterleavedPlanarTransformer:
    return InterleavedPlanarTransformer.from_sequence(
        name=name, core_name="E22/6/16", material_name="3F46",
        sequence=list(seq), turns_per_primary_layer=2, turns_per_secondary_layer=2,
        copper_oz=2.0, dielectric_thickness_m=0.20e-3, dielectric_er=4.2, shield_split=split,
    )


def _gapped_xfmr(clearance_mm: float, gap_m: float = 0.5e-3) -> InterleavedPlanarTransformer:
    xf = InterleavedPlanarTransformer.from_sequence(
        name=f"g{clearance_mm}", core_name="E22/6/16", material_name="3F46",
        sequence=["P", "S", "S", "P"], turns_per_primary_layer=2, turns_per_secondary_layer=2,
        copper_oz=2.0, dielectric_thickness_m=0.20e-3, gap_m=gap_m,
    )
    xf.edge_clearance_m = clearance_mm * 1e-3
    return xf


def _stacked_spiral(n_l: int) -> PlanarSpiralInductor:
    st = PCBStackup(num_layers=n_l, copper_oz=1.0, dielectric_thickness_m=0.15e-3, dielectric_er=4.2)
    return PlanarSpiralInductor(
        name=f"sp_{n_l}L", outer_diameter_m=12.0e-3, turns_per_layer=2,
        trace_width_m=0.6e-3, trace_spacing_m=0.3e-3, stackup=st, layers_in_series=True,
    )


def _fab_spiral(**kw) -> PlanarSpiralInductor:
    st = PCBStackup(num_layers=2, copper_oz=3.0, dielectric_thickness_m=0.4e-3, **kw)
    return PlanarSpiralInductor(
        name="fab", outer_diameter_m=14e-3, turns_per_layer=3,
        trace_width_m=0.5e-3, trace_spacing_m=0.25e-3, stackup=st,
    )


# ---------------------------------------------------------------------------
# Family 1: mixed-weight & asymmetric-dielectric stackups
# ---------------------------------------------------------------------------

def test_family1_stackup_per_layer_thickness_and_z_centers():
    st = PCBStackup(num_layers=4, copper_oz=2.0, layer_copper_oz=[2.0, 1.0, 1.0, 2.0],
                    dielectric_thickness_m=0.2e-3, layer_dielectric_m=[0.15e-3, 0.80e-3, 0.15e-3])
    t = [st.layer_thickness_m(i) for i in range(4)]
    assert t == pytest.approx([2 * COPPER_OZ_TO_M, COPPER_OZ_TO_M, COPPER_OZ_TO_M, 2 * COPPER_OZ_TO_M])
    assert [st.dielectric_between_m(i) for i in range(3)] == pytest.approx([0.15e-3, 0.80e-3, 0.15e-3])
    zs = st.layer_z_centers_m()
    assert zs[0] == pytest.approx(0.5 * t[0])
    for i in range(3):
        assert zs[i + 1] - zs[i] == pytest.approx(0.5 * t[i] + st.dielectric_between_m(i) + 0.5 * t[i + 1])
    assert st.total_thickness_m == pytest.approx(sum(t) + 1.10e-3)


def test_family1_analytical_rdc_uses_each_layers_own_copper_weight():
    sp = _mixed_spiral([2.0, 1.0, 1.0, 2.0])
    r_dc, _, _ = compute_spiral_ac_resistance(sp, 1.0e6)
    rho = copper_resistivity(sp.temp_c)
    length = sp.total_length_per_layer_m()
    r_layers = sum(rho * length / (sp.trace_width_m * sp.stackup.layer_thickness_m(i)) for i in range(4))
    # Series stack: copper part must equal the sum of per-layer resistances (vias add a little)
    assert r_dc >= r_layers * 0.999
    assert r_dc <= r_layers * 1.10
    # Uniform 2 oz reference must be clearly lower; the old bug reused layer-0 thickness everywhere
    r_uniform, _, _ = compute_spiral_ac_resistance(_mixed_spiral([2.0, 2.0, 2.0, 2.0]), 1.0e6)
    assert r_dc > 1.25 * r_uniform


MIXED_STACKUPS = [
    ([2.0, 1.0, 1.0, 2.0], None),
    ([3.0, 0.5, 0.5, 3.0], None),
    ([2.0, 1.0, 1.0, 2.0], [0.15e-3, 0.80e-3, 0.15e-3]),
]


@pytest.mark.parametrize("oz,diel", MIXED_STACKUPS)
def test_family1_py_peec_mixed_weight_rdc_matches_series_copper(oz, diel):
    sp = _mixed_spiral(oz, diel)
    peec = extract_spiral_peec(sp, [10.0, 1.0e6], nwinc=5, nhinc=3)
    r_dc_peec = peec.r_port0_ohm[0]
    r_dc_an, _, _ = compute_spiral_ac_resistance(sp, 1.0e6)
    assert r_dc_peec == pytest.approx(r_dc_an, rel=0.06)
    # Permuting weights across layers must change nothing for series DC resistance... but the
    # absolute value must track the true per-layer thicknesses (compare against uniform layer-0 weight)
    peec_uniform = extract_spiral_peec(_mixed_spiral([oz[0]] * 4, diel), [10.0], nwinc=5, nhinc=3)
    assert r_dc_peec > 1.25 * peec_uniform.r_port0_ohm[0]


def test_family1_asymmetric_dielectric_changes_inductance_and_capacitance():
    sym = _mixed_spiral([2.0, 1.0, 1.0, 2.0])
    asym = _mixed_spiral([2.0, 1.0, 1.0, 2.0], [0.15e-3, 0.80e-3, 0.15e-3])
    l_sym, _ = compute_spiral_inductance_greenhouse(sym)
    l_asym, _ = compute_spiral_inductance_greenhouse(asym)
    # Thicker middle gap spreads series layers apart -> slightly different coupling
    assert l_sym != pytest.approx(l_asym, rel=1e-4)
    p_sym = extract_spiral_peec(sym, [1.0e6], nwinc=5, nhinc=3).l_port0_h[0]
    p_asym = extract_spiral_peec(asym, [1.0e6], nwinc=5, nhinc=3).l_port0_h[0]
    assert l_sym == pytest.approx(p_sym, rel=0.05)
    assert l_asym == pytest.approx(p_asym, rel=0.05)
    c_sym, _ = compute_spiral_capacitance(sym, l_sym)
    c_asym, _ = compute_spiral_capacitance(asym, l_asym)
    assert c_asym < c_sym  # 0.80 mm middle gap lowers layer-to-layer capacitance


def test_family1_fasthenry_deck_uses_per_layer_height_and_z():
    sp = _mixed_spiral([2.0, 1.0, 1.0, 2.0], [0.15e-3, 0.80e-3, 0.15e-3])
    deck = generate_spiral_fasthenry_inp(sp)
    # Trace segments only (series via segments carry nwinc=... and the via drill size)
    hs = re.findall(r"^E\d+ \S+ \S+ w=[0-9.]+ h=([0-9.]+)$", deck, flags=re.M)
    assert set(hs) == {"0.07000", "0.03500"}
    assert hs.count("0.03500") == hs.count("0.07000")
    zs = sorted({round(float(z), 5) for z in re.findall(r"z=(-?[0-9.]+)", deck)})
    expect = sorted(round(z * 1e3, 5) for z in sp.stackup.layer_z_centers_m())
    assert zs == pytest.approx(expect, abs=1e-4)


@pytest.mark.skipif(find_fasthenry() is None, reason="FastHenry not installed")
def test_family1_py_peec_vs_live_fasthenry_mixed_weight(tmp_path: Path):
    sp = _mixed_spiral([3.0, 0.5, 0.5, 3.0])
    fh = run_fasthenry(generate_spiral_fasthenry_inp(sp, fmin_hz=10.0, fmax_hz=1.0e6, ndec=1, nwinc=5, nhinc=3),
                       work_dir=tmp_path / "fh")
    peec = extract_spiral_peec(sp, [10.0, 1.0e6], nwinc=5, nhinc=3)
    assert peec.r_port0_ohm[0] == pytest.approx(fh.r_port0_ohm[0], rel=0.01)
    assert peec.r_port0_ohm[-1] == pytest.approx(fh.r_port0_ohm[-1], rel=0.03)
    assert peec.l_port0_h[-1] == pytest.approx(fh.l_port0_h[-1], rel=0.02)


def test_family1_kicad_stackup_export_mixed_weight_asymmetric(tmp_path: Path):
    sp = _mixed_spiral([2.0, 1.0, 1.0, 2.0], [0.15e-3, 0.80e-3, 0.15e-3], name="4L_hybrid_asym")
    pcb = export_spiral_kicad_pcb(sp, strict=True)
    entries = _stackup_entries(pcb)
    cu = [t for n, t in entries if n.endswith(".Cu")]
    di = [t for n, t in entries if n.startswith("dielectric")]
    assert cu == pytest.approx([0.070, 0.035, 0.035, 0.070])
    assert di == pytest.approx([0.150, 0.800, 0.150])
    res = _drc_severity_all(pcb, tmp_path, "4L_hybrid_asym")
    assert res["violations"] == [] and res["unconnected"] == []


# ---------------------------------------------------------------------------
# Family 2: split vs closed Faraday shields
# ---------------------------------------------------------------------------

def test_family2_shield_reduces_ciw_and_cm_and_sets_pri_shield_cap():
    un = _shield_xfmr(["P", "S"], name="un")
    sp = _shield_xfmr(["P", "SHIELD", "S"], split=True, name="split")
    lm_un = compute_magnetizing_inductance(un)
    lm_sp = compute_magnetizing_inductance(sp)
    c_un = compute_transformer_capacitances(un, lm_un)
    c_sp = compute_transformer_capacitances(sp, lm_sp)
    assert not c_un.has_shield and c_sp.has_shield
    assert c_un.c_pri_shield_f == 0.0
    assert c_sp.c_pri_shield_f > 0.0 and c_sp.c_sec_shield_f > 0.0
    assert c_sp.c_iw_f < 0.05 * c_un.c_iw_f
    assert c_sp.c_cm_f < 0.05 * c_un.c_cm_f
    assert c_sp.cm_emi_peak_a < c_un.cm_emi_peak_a
    assert c_sp.srf_hz > 0.0


def test_family2_split_vs_closed_shield_capacitance_and_ac_loss():
    split = _shield_xfmr(["P", "SHIELD", "S"], split=True)
    closed = _shield_xfmr(["P", "SHIELD", "S"], split=False)
    lm = compute_magnetizing_inductance(split)
    c_split = compute_transformer_capacitances(split, lm)
    c_closed = compute_transformer_capacitances(closed, lm)
    # Shield-to-winding capacitance is set by geometry, identical for split/closed
    assert c_split.c_pri_shield_f == pytest.approx(c_closed.c_pri_shield_f, rel=1e-9)
    # Closed shield blocks feedthrough slightly better than a slotted one
    assert c_closed.c_iw_f <= c_split.c_iw_f
    w_split = compute_transformer_winding_loss(split, 1.0e6, 2.0)
    w_closed = compute_transformer_winding_loss(closed, 1.0e6, 2.0)
    assert w_split.p_shield_w > 0.0
    assert w_closed.p_shield_w > 2.0 * w_split.p_shield_w  # closed loop = shorted turn
    assert w_closed.p_cu_total_w > w_split.p_cu_total_w


def test_family2_double_shield_stack_scales_shield_capacitance():
    single = compute_transformer_capacitances(_shield_xfmr(["P", "SHIELD", "S"]), 10e-6)
    double = compute_transformer_capacitances(_shield_xfmr(["P", "SHIELD", "S", "SHIELD", "P"]), 10e-6)
    assert double.c_pri_shield_f > 1.5 * single.c_pri_shield_f
    assert double.c_cm_f < 0.10 * compute_transformer_capacitances(_shield_xfmr(["P", "S"]), 10e-6).c_cm_f


def test_family2_split_shield_kicad_export_3layer_padded_and_drc_clean(tmp_path: Path):
    xf = _shield_xfmr(["P", "SHIELD", "S"], split=True, name="split_P_SH_S")
    pcb = export_transformer_kicad_pcb(xf, strict=True)
    assert '(net 3 "SHIELD")' in pcb
    assert _declared_cu_layers(pcb) == ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    shield_layers = set(re.findall(r'\(layer "([^"]+)"\) \(net 3\)', pcb))
    assert shield_layers == {"In1.Cu"}
    # Split shield is an open loop: the -x shield side has a slot (two segments instead of one)
    closed_pcb = export_transformer_kicad_pcb(_shield_xfmr(["P", "SHIELD", "S"], split=False), strict=True)
    n_split = len(re.findall(r'\(segment .*\(layer "In1\.Cu"\) \(net 3\)', pcb))
    n_closed = len(re.findall(r'\(segment .*\(layer "In1\.Cu"\) \(net 3\)', closed_pcb))
    assert n_split == n_closed + 1
    res = _drc_severity_all(pcb, tmp_path, "split_P_SH_S_3L")
    assert res["violations"] == [], res["violations"]
    assert res["unconnected"] == []


# ---------------------------------------------------------------------------
# Odd-layer KiCad copper-count padding
# ---------------------------------------------------------------------------

def test_odd_layer_board_count_padding_rule():
    assert [_kicad_board_layer_count(n) for n in range(1, 13)] == [1, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12]


ODD_LAYER_COUNTS = [3, 5, 7]


@pytest.mark.parametrize("n_layers", ODD_LAYER_COUNTS)
def test_odd_layer_spiral_boards_declare_even_copper_and_pass_drc(n_layers: int, tmp_path: Path):
    pcb = export_spiral_kicad_pcb(_stacked_spiral(n_layers), strict=True)
    declared = _declared_cu_layers(pcb)
    assert len(declared) == n_layers + 1 and len(declared) % 2 == 0
    assert declared[0] == "F.Cu" and declared[-1] == "B.Cu"
    entries = _stackup_entries(pcb)
    assert len([n for n, _ in entries if n.endswith(".Cu")]) == len(declared)
    # Last physical layer stays on B.Cu and every physical layer is drawn
    used = set(re.findall(r'\(layer "([^"]+\.Cu)"\)', pcb))
    assert "B.Cu" in used
    # Padding keeps declared thickness equal to the physical stackup
    total_decl = sum(t for _, t in entries)
    assert total_decl == pytest.approx(_stacked_spiral(n_layers).stackup.total_thickness_m * 1e3, rel=1e-3)
    res = _drc_severity_all(pcb, tmp_path, f"odd_spiral_{n_layers}L")
    assert res["violations"] == [], res["violations"]


def test_odd_5layer_double_shield_transformer_inner_terminal_drc_clean(tmp_path: Path):
    pcb = export_transformer_kicad_pcb(_shield_xfmr(["P", "SHIELD", "S", "SHIELD", "P"]), strict=True)
    assert len(_declared_cu_layers(pcb)) == 6
    # No SMD pad may sit on an inner copper layer only
    for m in re.finditer(r'\(pad "1" smd \w+ \(at [^)]*\) \(size [^)]*\) \(layers ([^)]*)\)', pcb):
        assert ("F.Cu" in m.group(1)) or ("B.Cu" in m.group(1)), m.group(0)
    res = _drc_severity_all(pcb, tmp_path, "split_5L")
    assert res["violations"] == [], res["violations"]


def test_even_layer_boards_unchanged_layer_declarations():
    for n in (2, 4, 12, 20):
        pcb = export_spiral_kicad_pcb(_stacked_spiral(n), strict=True)
        assert len(_declared_cu_layers(pcb)) == n


# ---------------------------------------------------------------------------
# Family 3: gapped-core fringing loss
# ---------------------------------------------------------------------------

def test_family3_gap_fringing_factor_limits_and_clearance_decay():
    delta = skin_depth(500e3, 85.0)
    assert _gap_fringing_factor(0.0, 0.5e-3, 0.2e-3, delta, 1.0e-3) == 1.0
    vals = [_gap_fringing_factor(0.5e-3, d * 1e-3, 0.2e-3, delta, 1.0e-3) for d in (0.2, 0.5, 1.0, 2.0)]
    assert all(v > 1.0 for v in vals)
    assert all(a > b for a, b in zip(vals, vals[1:])), vals  # monotonic decay with clearance
    assert vals[-1] < 1.15
    # Larger gap -> more fringing
    assert _gap_fringing_factor(1.0e-3, 0.5e-3, 0.2e-3, delta, 1.0e-3) > vals[1]


def test_family3_analytical_winding_loss_increases_with_gap_and_decays_with_clearance():
    ratios = []
    for d in (0.2, 0.5, 1.0, 2.0):
        # Gap fringing is driven by the magnetizing (unopposed) MMF, as in the 2D FEM mode="oc" check below
        wl_g = compute_transformer_winding_loss(_gapped_xfmr(d, 0.5e-3), 500e3, 2.0, excitation="magnetizing")
        wl_0 = compute_transformer_winding_loss(_gapped_xfmr(d, 0.0), 500e3, 2.0, excitation="magnetizing")
        ratios.append(wl_g.fr_pri / wl_0.fr_pri)
    assert ratios[0] > 1.5
    assert all(a > b for a, b in zip(ratios, ratios[1:])), ratios
    assert ratios[-1] == pytest.approx(1.0, abs=0.12)


def test_family3_2d_fem_fringing_matches_clearance_trend():
    ratios = []
    for d in (0.2, 0.5, 1.0, 2.0):
        r = solve_gapped_winding_fringing_fem(_gapped_xfmr(d), 500e3, mode="oc")
        assert r.gap_m == pytest.approx(0.5e-3)
        assert r.fringing_loss_ratio == pytest.approx(r.fr_gapped / r.fr_ungapped, rel=1e-9)
        assert r.p_ac_w_per_m > r.p_dc_w_per_m > 0.0
        ratios.append(r.fringing_loss_ratio)
    assert all(a > b for a, b in zip(ratios, ratios[1:])), ratios
    assert ratios[0] > 2.0 and ratios[-1] < 1.6
    # Ungapped reference: ratio is exactly 1
    r0 = solve_gapped_winding_fringing_fem(_gapped_xfmr(0.5, 0.0), 500e3, mode="oc")
    assert r0.fringing_loss_ratio == pytest.approx(1.0, rel=1e-12)


def test_family3_gapped_lm_analytical_agrees_with_2d_fem():
    xf = _gapped_xfmr(0.35, 0.5e-3)
    lm_an = compute_magnetizing_inductance(xf)
    lm_fem = solve_transformer_core_py_fem(xf, 500e3, 48.0).l_m_fem_h
    assert lm_an == pytest.approx(lm_fem, rel=0.10)
    xf_small = _gapped_xfmr(0.35, 0.1e-3)
    assert compute_magnetizing_inductance(xf_small) > lm_an  # smaller gap -> larger L_m


# ---------------------------------------------------------------------------
# Family 4: 8-20 layer stacked coils
# ---------------------------------------------------------------------------

FAMILY4_PEEC_RAC = {8: 0.9658, 12: 1.6587, 16: 2.4256, 20: 3.2420}


@pytest.mark.parametrize("n_l", [8, 12, 16, 20])
def test_family4_stacked_coil_peec_and_analytical_rac(n_l: int):
    sp = _stacked_spiral(n_l)
    peec = extract_spiral_peec(sp, [10.0, 1.0e6], nwinc=3, nhinc=2)
    r_dc_an, r_ac_an, _ = compute_spiral_ac_resistance(sp, 1.0e6)
    assert peec.r_port0_ohm[-1] == pytest.approx(FAMILY4_PEEC_RAC[n_l], rel=0.01)
    assert peec.r_port0_ohm[0] == pytest.approx(r_dc_an, rel=0.05)
    assert r_ac_an == pytest.approx(peec.r_port0_ohm[-1], rel=0.15)
    assert r_ac_an > r_dc_an


def test_family4_stacked_coil_capacitance_and_srf_trends():
    cs, srfs, ls = [], [], []
    for n_l in (8, 12, 16, 20):
        sp = _stacked_spiral(n_l)
        l_h, _ = compute_spiral_inductance_greenhouse(sp)
        c, srf = compute_spiral_capacitance(sp, l_h)
        assert c > 0 and srf > 0
        assert srf == pytest.approx(1.0 / (2.0 * math.pi * math.sqrt(l_h * c)), rel=1e-9)
        cs.append(c)
        srfs.append(srf)
        ls.append(l_h)
    assert all(a < b for a, b in zip(ls, ls[1:]))          # more series layers -> more L
    assert all(a > b for a, b in zip(cs, cs[1:]))          # series stacking -> lower C_eff


@pytest.mark.parametrize("n_l", [12, 20])
def test_family4_stacked_coil_kicad_export_drc_clean(n_l: int, tmp_path: Path):
    pcb = export_spiral_kicad_pcb(_stacked_spiral(n_l), strict=True)
    assert len(_declared_cu_layers(pcb)) == n_l
    res = _drc_severity_all(pcb, tmp_path, f"spiral_{n_l}L")
    assert res["violations"] == [], res["violations"]
    assert res["unconnected"] == []


# ---------------------------------------------------------------------------
# Family 5: trapezoidal etch-back, solder mask, ENIG
# ---------------------------------------------------------------------------

def test_family5_trapezoidal_effective_width():
    w, t = 0.5e-3, 105e-6
    assert trapezoidal_effective_width_m(w, t, None) == w
    assert trapezoidal_effective_width_m(w, t, 0.0) == w
    w_eff = trapezoidal_effective_width_m(w, t, 2.5)
    assert w_eff == pytest.approx(w - t / 2.5)
    assert trapezoidal_effective_width_m(w, t, 4.0) > w_eff  # larger EF -> less etch-back
    assert trapezoidal_effective_width_m(0.05e-3, t, 1.0) == pytest.approx(0.35 * 0.05e-3)  # floor


def test_family5_etch_back_raises_resistance():
    rdc0, rac0, _ = compute_spiral_ac_resistance(_fab_spiral(), 5e6)
    rdc1, rac1, _ = compute_spiral_ac_resistance(_fab_spiral(etch_factor=2.5), 5e6)
    assert rdc1 > rdc0 and rac1 > rac0
    assert rdc1 / rdc0 == pytest.approx(1.0 / (1.0 - (105e-6 / 2.5) / 0.5e-3), rel=0.03)


def test_family5_solder_mask_outer_er_eff():
    assert solder_mask_outer_er_eff(4.2, 3.8, 0.0, 0.25e-3) == pytest.approx(0.5 * (4.2 + 1.0))
    vals = [solder_mask_outer_er_eff(4.2, 3.8, t, 0.25e-3) for t in (5e-6, 20e-6, 40e-6, 200e-6)]
    assert all(a < b for a, b in zip(vals, vals[1:]))
    assert vals[0] > 0.5 * (4.2 + 1.0)
    assert vals[-1] < 0.5 * (4.2 + 3.8)


def test_family5_solder_mask_raises_spiral_capacitance_and_lowers_srf():
    base = _fab_spiral()
    sm = _fab_spiral(solder_mask_thickness_m=20e-6, solder_mask_er=3.8)
    lb, _ = compute_spiral_inductance_greenhouse(base)
    cb, sb = compute_spiral_capacitance(base, lb)
    cs, ss = compute_spiral_capacitance(sm, lb)
    assert cs > cb and ss < sb
    # Resistance unaffected by solder mask
    assert compute_spiral_ac_resistance(sm, 5e6) == pytest.approx(compute_spiral_ac_resistance(base, 5e6))


def test_family5_enig_factor_properties():
    t = 105e-6
    assert enig_ac_resistance_factor(5e6, t, ni_thickness_m=0.0) == 1.0
    assert enig_ac_resistance_factor(0.5, t, ni_mu_r=20.0) == 1.0
    f_lo = enig_ac_resistance_factor(1e6, t, 25.0, 4e-6, 20.0)
    f_hi = enig_ac_resistance_factor(20e6, t, 25.0, 4e-6, 20.0)
    assert 1.0 <= f_lo < f_hi
    assert enig_ac_resistance_factor(20e6, t, 25.0, 4e-6, 40.0) > f_hi  # magnetic Ni worsens loss


def test_family5_enig_increases_rac_only_when_enabled_and_backward_compatible():
    base = _fab_spiral()
    enig = _fab_spiral(surface_finish="enig", enig_ni_thickness_m=4e-6, enig_ni_mu_r=20.0)
    disabled = _fab_spiral(surface_finish="osp", enig_ni_thickness_m=4e-6, enig_ni_mu_r=20.0)
    r0 = compute_spiral_ac_resistance(base, 5e6)
    re_ = compute_spiral_ac_resistance(enig, 5e6)
    rd = compute_spiral_ac_resistance(disabled, 5e6)
    assert re_[1] > r0[1]
    assert re_[0] == pytest.approx(r0[0])  # ENIG is an AC surface effect here
    assert rd == pytest.approx(r0)          # non-ENIG finish leaves results unchanged
    # Defaults (no finish, no etch, no mask) reproduce the legacy result exactly
    legacy = PCBStackup(num_layers=2, copper_oz=3.0, dielectric_thickness_m=0.4e-3)
    assert legacy.surface_finish == "none" and legacy.etch_factor is None and legacy.solder_mask_thickness_m == 0.0


# ---------------------------------------------------------------------------
# Family 6: fast-edge GaN harmonic AC loss
# ---------------------------------------------------------------------------

def _gan_spiral() -> PlanarSpiralInductor:
    st = PCBStackup(num_layers=2, copper_oz=2.0, dielectric_thickness_m=0.40e-3)
    return PlanarSpiralInductor(name="gan_2L", outer_diameter_m=12e-3, turns_per_layer=3,
                                trace_width_m=0.6e-3, trace_spacing_m=0.3e-3, stackup=st)


def test_family6_waveform_harmonics_shapes():
    h = waveform_harmonics("trapezoidal", freq_hz=2.0e6, i_pkpk_a=6.0, duty_cycle=0.4, rise_time_s=2.0e-9)
    assert len(h) >= 50
    assert h[0][0] == pytest.approx(2.0e6)
    assert all(b[0] > a[0] for a, b in zip(h, h[1:]))
    assert all(i > 0 for _, i in h)
    amps = dict((round(f / 2.0e6), i) for f, i in h)
    assert 5 not in amps  # D = 0.4 -> sin(pi*n*D) = 0 for n multiple of 5
    # Finite rise time rolls off high harmonics faster than an ideal square edge
    ideal = dict((round(f / 2.0e6), i) for f, i in waveform_harmonics(
        "square", freq_hz=2.0e6, i_pkpk_a=6.0, duty_cycle=0.4, rise_time_s=0.0))
    n_hi = max(n for n in amps if n in ideal and n % 2 == 1)
    assert amps[n_hi] < ideal[n_hi]
    assert amps[3] == pytest.approx(ideal[3], rel=0.01)  # low harmonics unaffected by 2 ns edges
    tri = waveform_harmonics("triangular", freq_hz=2.0e6, i_pkpk_a=6.0, duty_cycle=0.4)
    tri_amps = [i for _, i in tri]
    assert tri_amps[2] / tri_amps[0] < amps[3] / amps[1]  # 1/n^2 vs ~1/n decay
    assert waveform_harmonics("square", freq_hz=0.0, i_pkpk_a=1.0) == []
    with pytest.raises(ValueError):
        waveform_harmonics("sawtooth", freq_hz=1e6, i_pkpk_a=1.0)  # type: ignore[arg-type]


def test_family6_harmonic_loss_exceeds_fundamental_only_for_fast_edges():
    sp = _gan_spiral()
    harms = waveform_harmonics("trapezoidal", freq_hz=2.0e6, i_pkpk_a=6.0, duty_cycle=0.4, rise_time_s=2.0e-9)
    res = compute_spiral_harmonic_loss(sp, 2.0e6, harms, i_dc_a=3.0)
    assert res.n_harmonics == len(harms)
    assert res.p_harmonic_total_w > res.p_fundamental_only_w
    assert res.harmonic_loss_factor > 1.05
    assert res.p_dc_w == pytest.approx(9.0 * compute_spiral_ac_resistance(sp, 2.0e6)[0])
    assert sum(p for _, _, p in res.harmonic_losses_w) == pytest.approx(res.p_harmonic_total_w - res.p_dc_w)
    i_sq = sum(i * i for _, i in harms)
    assert res.i_ac_rms_a == pytest.approx(math.sqrt(i_sq))
    assert res.r_ac_eff_ohm > compute_spiral_ac_resistance(sp, 2.0e6)[1]


def test_family6_slow_edges_approach_fundamental_and_dc_only_limit():
    sp = _gan_spiral()
    fast = waveform_harmonics("trapezoidal", 2.0e6, 6.0, 0.5, rise_time_s=2.0e-9)
    slow = waveform_harmonics("trapezoidal", 2.0e6, 6.0, 0.5, rise_time_s=100e-9)
    hlf_fast = compute_spiral_harmonic_loss(sp, 2.0e6, fast).harmonic_loss_factor
    hlf_slow = compute_spiral_harmonic_loss(sp, 2.0e6, slow).harmonic_loss_factor
    assert hlf_fast > hlf_slow >= 1.0
    # Single fundamental tone -> harmonic loss equals fundamental-only loss
    _, r1, _ = compute_spiral_ac_resistance(sp, 2.0e6)
    one = compute_spiral_harmonic_loss(sp, 2.0e6, [(2.0e6, 1.0)])
    assert one.harmonic_loss_factor == pytest.approx(1.0, rel=1e-12)
    assert one.p_harmonic_total_w == pytest.approx(r1)
