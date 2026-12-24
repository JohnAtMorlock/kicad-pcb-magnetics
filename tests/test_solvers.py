"""Tests for FastHenry and FasterCap deck generation and live solver execution."""

import pytest

from planar_engine.models.geometry import InterleavedPlanarTransformer, PCBStackup, PlanarSpiralInductor
from planar_engine.physics.inductance import compute_spiral_inductance_greenhouse
from planar_engine.solvers.fasthenry import (
    find_fasthenry,
    generate_spiral_fasthenry_inp,
    generate_transformer_fasthenry_inp,
    run_fasthenry,
)
from planar_engine.solvers.fastercap import (
    find_fastercap,
    generate_fastercap_deck,
    run_fastercap,
)


def test_fasthenry_spiral_live():
    sp = PlanarSpiralInductor(
        name="FH_Spiral2L",
        shape="rectangular",
        outer_diameter_m=20e-3,
        turns_per_layer=5,
        trace_width_m=0.6e-3,
        trace_spacing_m=0.3e-3,
        stackup=PCBStackup(num_layers=2, copper_oz=2.0, dielectric_thickness_m=1.5e-3),
    )
    inp = generate_spiral_fasthenry_inp(sp, fmin_hz=100e3, fmax_hz=5e6, ndec=1.0, nwinc=5, nhinc=3)
    assert ".units mm" in inp and ".external" in inp

    if find_fasthenry() is None:
        pytest.skip("FastHenry binary not installed")

    res = run_fasthenry(inp)
    assert len(res.freqs_hz) >= 2
    l_fh = res.l_port0_h[0]
    l_gh, _ = compute_spiral_inductance_greenhouse(sp)
    # FastHenry and Greenhouse must agree closely on the exact same 2-layer spiral
    assert l_fh == pytest.approx(l_gh, rel=0.08)
    assert res.r_port0_ohm[-1] > res.r_port0_ohm[0]


def test_fasthenry_transformer_deck_and_run():
    xfmr = InterleavedPlanarTransformer.from_sequence(
        "FH_Xfmr", "E22/6/16", "3F46", ["P", "S", "P", "S"],
        turns_per_primary_layer=1, turns_per_secondary_layer=1, copper_oz=2.0,
    )
    inp = generate_transformer_fasthenry_inp(xfmr, fmin_hz=100e3, fmax_hz=1e6, ndec=1.0, nwinc=3, nhinc=2)
    assert inp.count(".external") == 2

    if find_fasthenry() is None:
        pytest.skip("FastHenry binary not installed")

    res = run_fasthenry(inp)
    assert res.z_matrices[0].shape == (2, 2)
    assert res.z_matrices[0][0, 0].real > 0


def test_fastercap_transformer_live(tmp_path):
    xfmr = InterleavedPlanarTransformer.from_sequence(
        "FC_Xfmr", "E22/6/16", "3F46", ["P", "S", "P", "S"],
        turns_per_primary_layer=2, turns_per_secondary_layer=1, copper_oz=2.0,
        dielectric_thickness_m=0.2e-3,
    )
    lst = generate_fastercap_deck(xfmr, tmp_path)
    assert lst.exists()

    if find_fastercap() is None:
        pytest.skip("FasterCap binary not installed")

    res = run_fastercap(xfmr, rel_tol=0.08)
    assert res.cap_matrix_f.shape == (2, 2)
    c_ps = res.mutual_cap_f(0, 1)
    assert c_ps > 1e-12  # physical inter-winding capacitance > 1 pF
