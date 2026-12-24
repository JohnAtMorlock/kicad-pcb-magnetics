"""Automated validation scorecard comparing planar_engine against published hardware benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

from ..models.geometry import InterleavedPlanarTransformer, PlanarSpiralInductor
from ..physics.analyzer import analyze_spiral, analyze_transformer
from ..solvers.fasthenry import extract_termination_leakage_fasthenry, find_fasthenry
from ..solvers.fem_core import find_xfemm_binaries, solve_transformer_core_fem
from ..solvers.py_fem_core import solve_transformer_core_py_fem
from ..solvers.py_peec import extract_spiral_peec, extract_termination_leakage_peec
from .published import PublishedBenchmark, all_benchmarks


@dataclass
class ScorecardRow:
    benchmark_id: str
    title: str
    metric: str
    predicted: float
    reference: float
    unit: str
    rel_error_pct: float
    target_pct: float
    within_target: bool
    source: str
    method: str = "1D-analytic"


def _pct_err(pred: float, ref: float) -> float:
    if abs(ref) < 1e-18:
        return 0.0
    return 100.0 * (pred - ref) / abs(ref)


def run_scorecard(
    benchmarks: Optional[List[PublishedBenchmark]] = None,
    loss_target_pct: float = 15.0,
    use_field_solvers: bool = False,
    solver_backend: Literal["python", "native"] = "python",
) -> List[ScorecardRow]:
    """Run planar_engine against all published benchmarks and return honest error rows.

    When use_field_solvers=True, augments the 1D analytical baseline with:
      - solver_backend="python" (default, zero external binaries):
          * 2D pure-Python P1 triangular FEM non-uniform B(x,y) local iGSE core loss & 2D L_lk
          * 3D pure-Python Hoer-Love/Neumann PEEC external termination & spiral L(f)/R_ac(f)
      - solver_backend="native":
          * 2D xfemm (fmesher + fsolver) + 3D FastHenry
    """
    bms = benchmarks if benchmarks is not None else all_benchmarks()
    rows: List[ScorecardRow] = []

    has_xfemm = all(find_xfemm_binaries()) if solver_backend == "native" else True
    has_fh = (find_fasthenry() is not None) if solver_backend == "native" else True

    for bm in bms:
        method_tag = "1D-analytic"
        if isinstance(bm.component, InterleavedPlanarTransformer):
            rep = analyze_transformer(
                bm.component,
                freq_hz=bm.freq_hz,
                v_pri_v=bm.v_pri_v,
                i_pri_rms_a=bm.i_pri_rms_a,
                i_sec_rms_a=bm.i_sec_rms_a,
                p_out_w=bm.p_out_w,
                waveform=bm.waveform,
            )
            pred_lm = rep.l_m_h
            pred_llk = rep.l_lk_h
            pred_rdc = rep.r_dc_pri_ohm + (bm.component.turns_ratio ** 2) * rep.r_dc_sec_ohm
            pred_rac = rep.r_ac_total_ref_pri_ohm
            pred_ciw = rep.c_iw_f
            pred_pcu = rep.p_cu_total_w
            pred_pcore = rep.p_core_w
            pred_ptot = rep.p_total_w

            if use_field_solvers:
                tags: List[str] = []
                if has_xfemm and not bm.component.core.is_air and not bm.component.material.is_air:
                    if solver_backend == "native":
                        fem_res = solve_transformer_core_fem(
                            bm.component,
                            freq_hz=bm.freq_hz,
                            v_pri_v=bm.v_pri_v,
                            waveform=bm.waveform,
                            include_short_circuit_leakage=True,
                        )
                        tags.append(f"xfemm2D(k={fem_res.k_crowd_loss:.2f}x)")
                    else:
                        fem_res = solve_transformer_core_py_fem(
                            bm.component,
                            freq_hz=bm.freq_hz,
                            v_pri_v=bm.v_pri_v,
                            waveform=bm.waveform,
                            include_short_circuit_leakage=True,
                        )
                        tags.append(f"pyFEM2D(k={fem_res.k_crowd_loss:.2f}x)")
                    pred_pcore = fem_res.p_core_fem_w
                    if fem_res.l_lk_2d_fem_h is not None:
                        pred_llk = fem_res.l_lk_2d_fem_h

                if has_fh:
                    if solver_backend == "native":
                        term = extract_termination_leakage_fasthenry(bm.component, freq_hz=bm.freq_hz)
                        tags.append("FastHenry3D-term")
                    else:
                        term = extract_termination_leakage_peec(bm.component, freq_hz=bm.freq_hz)
                        tags.append("pyPEEC3D-term")
                    pred_llk = pred_llk + term.l_term_total_h
                    pred_rdc = pred_rdc + term.r_term_dc_ohm
                    pred_rac = pred_rac + term.r_term_ac_ohm

                pred_ptot = pred_pcu + pred_pcore
                if tags:
                    method_tag = "+".join(tags)
        else:
            rep = analyze_spiral(bm.component, freq_hz=bm.freq_hz, i_rms_a=bm.i_pri_rms_a)
            pred_lm = rep.l_m_h
            pred_llk = 0.0
            pred_rdc = rep.r_dc_pri_ohm
            pred_rac = rep.r_ac_pri_ohm
            pred_ciw = rep.c_stray_eff_f
            pred_pcu = rep.p_cu_total_w
            pred_pcore = 0.0
            pred_ptot = rep.p_total_w

            if use_field_solvers and solver_backend == "python":
                peec_sp = extract_spiral_peec(bm.component, freqs_hz=[10.0, bm.freq_hz], nwinc=5, nhinc=3)
                pred_lm = peec_sp.l_port0_h[-1]
                pred_rdc = peec_sp.r_port0_ohm[0]
                pred_rac = peec_sp.r_port0_ohm[-1]
                pred_pcu = (bm.i_pri_rms_a ** 2) * pred_rac
                pred_ptot = pred_pcu
                method_tag = "pyPEEC3D-spiral"

        def _add(metric: str, pred: float, ref: Optional[float], unit: str, scale: float, target: float) -> None:
            if ref is None:
                return
            err = _pct_err(pred, ref)
            rows.append(
                ScorecardRow(
                    benchmark_id=bm.benchmark_id,
                    title=bm.title,
                    metric=metric,
                    predicted=pred * scale,
                    reference=ref * scale,
                    unit=unit,
                    rel_error_pct=err,
                    target_pct=target,
                    within_target=abs(err) <= target,
                    source=bm.source,
                    method=method_tag,
                )
            )

        _add("L_m / L", pred_lm, bm.ref_lm_h, "uH", 1e6, 15.0)
        _add("L_lk", pred_llk, bm.ref_llk_h, "nH", 1e9, 25.0)
        _add("R_dc", pred_rdc, bm.ref_rdc_ohm, "mOhm", 1e3, 15.0)
        _add("R_ac(f)", pred_rac, bm.ref_rac_ohm, "mOhm", 1e3, loss_target_pct)
        _add("C_iw / C_str", pred_ciw, bm.ref_ciw_f, "nF", 1e9, 30.0)
        _add("P_cu", pred_pcu, bm.ref_p_cu_w, "W", 1.0, loss_target_pct)
        _add("P_core", pred_pcore, bm.ref_p_core_w, "W", 1.0, loss_target_pct)
        _add("P_total", pred_ptot, bm.ref_p_total_w, "W", 1.0, loss_target_pct)

    return rows


def format_scorecard_table(rows: List[ScorecardRow]) -> str:
    """Format validation scorecard rows as a clean Markdown table."""
    lines = [
        "| Benchmark | Metric | Predicted | Published Ref | Unit | Error (%) | Target | Status |",
        "|---|---|---:|---:|---|---:|---:|---|",
    ]
    for r in rows:
        status = "PASS" if r.within_target else "EXCEEDS"
        lines.append(
            f"| {r.benchmark_id} | {r.metric} | {r.predicted:.3f} | {r.reference:.3f} | {r.unit} | "
            f"{r.rel_error_pct:+.1f}% | +/-{r.target_pct:.0f}% | {status} |"
        )
    return "\n".join(lines)


def format_before_after_table(
    baseline_rows: List[ScorecardRow],
    solver_rows: List[ScorecardRow],
    solver_label: str = "M2 (FEM+FH3D)",
) -> str:
    """Format a side-by-side 1D baseline vs 2D FEM + 3D PEEC/FastHenry comparison table."""
    base_map: Dict[Tuple[str, str], ScorecardRow] = {
        (r.benchmark_id, r.metric): r for r in baseline_rows
    }
    lines = [
        f"| Benchmark | Metric | Ref | Unit | M1 (1D) | M1 Err | {solver_label} | M2 Err | Status |",
        "|---|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for r in solver_rows:
        b = base_map.get((r.benchmark_id, r.metric))
        b_pred = f"{b.predicted:.3f}" if b else "-"
        b_err = f"{b.rel_error_pct:+.1f}%" if b else "-"
        status = "PASS" if r.within_target else "EXCEEDS"
        lines.append(
            f"| {r.benchmark_id} | {r.metric} | {r.reference:.3f} | {r.unit} | "
            f"{b_pred} | {b_err} | {r.predicted:.3f} | {r.rel_error_pct:+.1f}% | {status} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    base = run_scorecard(use_field_solvers=False)
    py_m = run_scorecard(use_field_solvers=True, solver_backend="python")
    print(format_before_after_table(base, py_m, solver_label="pyFEM+pyPEEC"))
