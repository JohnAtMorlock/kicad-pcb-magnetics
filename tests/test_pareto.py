"""Milestone 2 tests: 1-10 MHz Pareto sweep API, non-domination, solver verification, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from planar_engine.cli import main as cli_main
from planar_engine.pareto import (
    ParetoSweepConfig,
    format_pareto_table,
    run_pareto_sweep,
)


def _assert_non_dominated(front):
    for i, a in enumerate(front):
        for j, b in enumerate(front):
            if i == j:
                continue
            # No candidate b should strictly dominate a in both objectives
            assert not (b.footprint_mm2 <= a.footprint_mm2 and b.p_total_w <= a.p_total_w and
                        (b.footprint_mm2 < a.footprint_mm2 or b.p_total_w < a.p_total_w))


def test_transformer_pareto_sweep_and_solver_verify():
    cfg = ParetoSweepConfig(
        topology="transformer",
        freqs_mhz=[1.0, 2.0],
        cores=["E18/4/10", "E22/6/16", "E32/6/20", "EQ25/6"],
        materials=["3F46", "ML91S"],
        sequences=[["P", "S", "P", "S"], ["P", "S", "S", "P"]],
        turns_p_list=[1, 2],
        turns_s_list=[1],
        gaps_um=[100.0, 250.0],
        copper_oz_list=[2.0],
        verify_top_n=1,
    )
    res = run_pareto_sweep(cfg)
    assert res.evaluated_count > 0
    assert res.feasible_count > 0
    assert len(res.pareto_front) >= 1
    _assert_non_dominated(res.pareto_front)
    assert "knee" in res.finalists and "min_loss" in res.finalists and "min_footprint" in res.finalists
    assert res.finalists["knee"].verification is not None
    assert "Pareto Front:" in format_pareto_table(res)


def test_spiral_pareto_sweep_and_fasthenry_verify():
    cfg = ParetoSweepConfig(
        topology="spiral",
        freqs_mhz=[2.0, 5.0],
        shapes=["rectangular"],
        od_mm_list=[14.0, 18.0, 22.0],
        layers_list=[2, 4],
        turns_list=[3, 4, 5],
        trace_width_mm_list=[0.5, 0.8],
        copper_oz_list=[2.0],
        target_l_uh=1.0,
        i_rms_a=1.5,
        verify_top_n=1,
    )
    res = run_pareto_sweep(cfg)
    assert res.feasible_count > 0
    assert len(res.pareto_front) >= 1
    _assert_non_dominated(res.pareto_front)
    ver = res.finalists["knee"].verification
    assert ver is not None
    assert ver.fasthenry_l_h is not None and ver.fasthenry_l_h > 0.0


def test_cli_sweep_and_json_export(tmp_path: Path):
    out_json = tmp_path / "pareto.json"
    rc = cli_main([
        "sweep",
        "--topology", "transformer",
        "--freqs-mhz", "1,2",
        "--out-json", str(out_json),
    ])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["topology"] == "transformer"
    assert data["pareto_count"] >= 1
