"""Tests for the automated validation scorecard against published hardware benchmarks."""

from planar_engine.benchmarks.scorecard import format_scorecard_table, run_scorecard


def test_scorecard_runs_and_hits_key_targets():
    rows = run_scorecard(loss_target_pct=15.0)
    assert len(rows) >= 20
    table = format_scorecard_table(rows)
    assert "epc9149" in table and "ouyang2012_psps" in table and "spiral2l_20mm_5mhz" in table

    by_key = {(r.benchmark_id, r.metric): r for r in rows}

    # EPC9149 & EPC9174 1 MHz GaN LLC matrix transformers: Lm, P_cu, and P_total within 15%
    assert by_key[("epc9149", "L_m / L")].within_target
    assert by_key[("epc9149", "P_total")].within_target
    assert by_key[("epc9174", "L_m / L")].within_target
    assert by_key[("epc9174", "P_total")].within_target

    # 2-layer 20 mm 5-turn planar spiral: L, R_dc, and R_ac(5 MHz) all within 15%
    assert by_key[("spiral2l_20mm_5mhz", "L_m / L")].within_target
    assert by_key[("spiral2l_20mm_5mhz", "R_dc")].within_target
    assert by_key[("spiral2l_20mm_5mhz", "R_ac(f)")].within_target

    # Ouyang 2012 interleaving C_iw trend: PPPP-SSSS < P-S-S-P-P-S-S-P < P-S-P-S-P-S-P-S
    c_ni = by_key[("ouyang2012_non_interleaved", "C_iw / C_str")].predicted
    c_pssp = by_key[("ouyang2012_pssp", "C_iw / C_str")].predicted
    c_psps = by_key[("ouyang2012_psps", "C_iw / C_str")].predicted
    assert c_ni < c_pssp < c_psps
