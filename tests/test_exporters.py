"""Tests for KiCad (.kicad_mod/.kicad_pcb + kicad-cli DRC) and SPICE (.lib + ngspice AC sweep)."""

from pathlib import Path
import pytest

from planar_engine.models.geometry import InterleavedPlanarTransformer, PCBStackup, PlanarSpiralInductor
from planar_engine.exporters.kicad import (
    export_spiral_kicad_mod,
    export_spiral_kicad_pcb,
    export_transformer_kicad_mod,
    export_transformer_kicad_pcb,
    verify_kicad_pcb_with_cli,
)
from planar_engine.exporters.spice import (
    export_spiral_spice_subckt,
    export_transformer_spice_subckt,
    verify_spice_with_ngspice,
)


def _balanced_parens(s: str) -> bool:
    depth = 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def test_kicad_spiral_export_and_cli_drc(tmp_path: Path):
    sp = PlanarSpiralInductor(
        name="TestSpiral2L",
        shape="rectangular",
        outer_diameter_m=20e-3,
        turns_per_layer=4,
        trace_width_m=0.6e-3,
        trace_spacing_m=0.3e-3,
        stackup=PCBStackup(num_layers=2, copper_oz=2.0, dielectric_thickness_m=1.5e-3),
    )
    mod = export_spiral_kicad_mod(sp)
    pcb = export_spiral_kicad_pcb(sp)
    assert _balanced_parens(mod) and _balanced_parens(pcb)
    assert '(footprint "TestSpiral2L"' in mod
    assert 'F.CrtYd' in mod and 'F.Cu' in mod and 'B.Cu' in mod

    pcb_file = tmp_path / "TestSpiral2L.kicad_pcb"
    pcb_file.write_text(pcb, encoding="utf-8")
    res = verify_kicad_pcb_with_cli(pcb_file)
    if res["available"]:
        assert res["passed"], f"kicad-cli DRC failed: {res}"


def test_kicad_transformer_export_and_cli_drc(tmp_path: Path):
    xfmr = InterleavedPlanarTransformer.from_sequence(
        "TestXfmr4L", "E32/6/20", "3F46", ["P", "S", "P", "S"],
        turns_per_primary_layer=2, turns_per_secondary_layer=1, copper_oz=2.0,
    )
    mod = export_transformer_kicad_mod(xfmr)
    pcb = export_transformer_kicad_pcb(xfmr)
    assert _balanced_parens(mod) and _balanced_parens(pcb)
    assert 'Edge.Cuts' in mod and 'In1.Cu' in mod and 'In2.Cu' in mod

    pcb_file = tmp_path / "TestXfmr4L.kicad_pcb"
    pcb_file.write_text(pcb, encoding="utf-8")
    res = verify_kicad_pcb_with_cli(pcb_file)
    if res["available"]:
        assert res["passed"], f"kicad-cli DRC failed: {res}"


def test_spice_spiral_export_and_ngspice_ac():
    sp = PlanarSpiralInductor(
        name="SpiceSpiral",
        shape="rectangular",
        outer_diameter_m=20e-3,
        turns_per_layer=5,
        trace_width_m=0.6e-3,
        trace_spacing_m=0.3e-3,
    )
    subckt, fit = export_spiral_spice_subckt(sp, fmin_hz=100e3, fmax_hz=10e6, n_branches=3)
    assert ".subckt SpiceSpiral IN OUT" in subckt
    assert fit.max_rel_err_r < 0.03

    subckt_lt, _ = export_spiral_spice_subckt(sp, ltspice_compat=True)
    assert "Rser=0" in subckt_lt

    sim = verify_spice_with_ngspice(subckt, "SpiceSpiral", is_transformer=False, test_freqs_hz=(100e3, 1e6, 5e6))
    if sim["available"]:
        assert sim["passed"], f"ngspice failed: {sim}"
        samples = sim["samples"]
        # R_ac increases with frequency, L stays near ~2.1 uH
        assert samples[-1]["r_ohm"] > samples[0]["r_ohm"]
        assert 1.5e-6 < samples[0]["l_h"] < 3.0e-6


def test_spice_transformer_export_and_ngspice_ac():
    xfmr = InterleavedPlanarTransformer.from_sequence(
        "SpiceXfmr", "E32/6/20", "3F46", ["P", "S", "P", "S"],
        turns_per_primary_layer=2, turns_per_secondary_layer=1, copper_oz=2.0, gap_m=150e-6,
    )
    subckt, fit = export_transformer_spice_subckt(xfmr, v_pri_v=48.0, i_pri_rms_a=10.0)
    assert ".subckt SpiceXfmr P1 P2 S1 S2" in subckt
    assert fit.max_rel_err_r < 0.03

    sim = verify_spice_with_ngspice(subckt, "SpiceXfmr", is_transformer=True, test_freqs_hz=(100e3, 1e6, 5e6))
    if sim["available"]:
        assert sim["passed"], f"ngspice failed: {sim}"
        samples = sim["samples"]
        assert samples[-1]["r_ohm"] > samples[0]["r_ohm"]
