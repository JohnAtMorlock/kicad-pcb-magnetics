"""Milestone 2 tests: live 2D xfemm core FEM crowding + 3D FastHenry termination leakage + M1-vs-M2 scorecard."""

from __future__ import annotations

import pytest

from planar_engine.benchmarks.published import (
    build_epc9149_benchmark,
    build_epc9174_benchmark,
    build_ouyang2012_benchmarks,
)
from planar_engine.benchmarks.scorecard import format_before_after_table, run_scorecard
from planar_engine.solvers.fasthenry import extract_termination_leakage_fasthenry, find_fasthenry
from planar_engine.solvers.fem_core import find_xfemm_binaries, solve_transformer_core_fem


@pytest.mark.skipif(not all(find_xfemm_binaries()), reason="xfemm (fmesher/fsolver) not installed")
def test_xfemm_2d_core_crowding_epc9149():
    bm = build_epc9149_benchmark()
    res = solve_transformer_core_fem(bm.component, bm.freq_hz, bm.v_pri_v, waveform=bm.waveform)
    assert res.num_triangles > 500
    assert res.num_core_triangles > 100
    assert res.k_crowd_loss > 1.5
    assert res.p_core_fem_w > res.p_core_uniform_w
    assert res.l_m_fem_h > 0.5e-6
    assert res.l_lk_2d_fem_h is not None and 0.5e-9 < res.l_lk_2d_fem_h < 5.0e-9


@pytest.mark.skipif(find_fasthenry() is None, reason="FastHenry not installed")
def test_fasthenry_3d_termination_leakage_epc9149():
    bm = build_epc9149_benchmark()
    term = extract_termination_leakage_fasthenry(bm.component, bm.freq_hz)
    assert term.l_term_pri_h > 0.0
    assert term.l_term_sec_ref_pri_h > 0.0
    assert 2.0e-9 < term.l_term_total_h < 10.0e-9
    assert term.r_term_ac_ohm >= term.r_term_dc_ohm > 0.0


@pytest.mark.skipif(
    not (all(find_xfemm_binaries()) and find_fasthenry() is not None),
    reason="xfemm and FastHenry required for M2 scorecard test",
)
def test_scorecard_m2_closes_epc_leakage_and_improves_core_loss():
    bms = [build_epc9149_benchmark(), build_epc9174_benchmark()]
    base = run_scorecard(benchmarks=bms, use_field_solvers=False)
    m2 = run_scorecard(benchmarks=bms, use_field_solvers=True, solver_backend="native")

    table = format_before_after_table(base, m2)
    assert "M2 (FEM+FH3D)" in table

    m2_map = {(r.benchmark_id, r.metric): r for r in m2}
    base_map = {(r.benchmark_id, r.metric): r for r in base}

    # EPC9149 & EPC9174 L_lk should now PASS (within +/-25%, actually ~-9.3%)
    for bid in ("epc9149", "epc9174"):
        assert m2_map[(bid, "L_lk")].within_target
        assert abs(m2_map[(bid, "L_lk")].rel_error_pct) < abs(base_map[(bid, "L_lk")].rel_error_pct)
        # P_core moves closer to published reference via 2D flux crowding
        assert m2_map[(bid, "P_core")].predicted > base_map[(bid, "P_core")].predicted
        # P_total stays PASS
        assert m2_map[(bid, "P_total")].within_target
