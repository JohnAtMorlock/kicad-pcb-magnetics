"""Reusable 1-10 MHz Pareto design-space sweep API with optional FastHenry/FasterCap finalist verification."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

from .models.geometry import InterleavedPlanarTransformer, PCBStackup, PlanarSpiralInductor
from .physics.analyzer import DesignReport, analyze_spiral, analyze_transformer
from .solvers.fastercap import find_fastercap, run_fastercap
from .solvers.py_fem_core import solve_transformer_core_py_fem
from .solvers.py_peec import extract_capacitance_bem, extract_spiral_peec
from .solvers.fasthenry import (
    find_fasthenry,
    generate_spiral_fasthenry_inp,
    generate_transformer_fasthenry_inp,
    run_fasthenry,
)


@dataclass
class ParetoSweepConfig:
    """Configuration for a 1-10 MHz planar magnetics Pareto design-space sweep."""
    topology: Literal["transformer", "spiral"] = "transformer"
    freqs_mhz: List[float] = field(default_factory=lambda: [1.0, 2.0, 3.0, 5.0])
    # Transformer-specific grid
    cores: List[str] = field(default_factory=lambda: ["E18/4/10", "E22/6/16", "E32/6/20", "EQ25/6", "EPC9149_CELL"])
    materials: List[str] = field(default_factory=lambda: ["3F46", "ML91S", "PC200", "N49", "FAIRRITE67"])
    sequences: List[List[str]] = field(
        default_factory=lambda: [
            ["P", "S", "P", "S"],
            ["P", "S", "S", "P"],
            ["P", "S", "P", "S", "P", "S"],
        ]
    )
    turns_p_list: List[int] = field(default_factory=lambda: [1, 2])
    turns_s_list: List[int] = field(default_factory=lambda: [1])
    gaps_um: List[float] = field(default_factory=lambda: [50.0, 150.0, 350.0])
    copper_oz_list: List[float] = field(default_factory=lambda: [1.0, 2.0, 3.0])
    v_pri_v: float = 48.0
    i_pri_rms_a: float = 10.0
    p_out_w: float = 500.0
    waveform: Literal["sinusoidal", "triangular", "trapezoidal"] = "triangular"
    # Spiral-specific grid
    shapes: List[Literal["rectangular", "octagonal", "circular"]] = field(
        default_factory=lambda: ["rectangular", "octagonal"]
    )
    od_mm_list: List[float] = field(default_factory=lambda: [10.0, 14.0, 18.0, 22.0, 28.0])
    layers_list: List[int] = field(default_factory=lambda: [2, 4, 6])
    turns_list: List[int] = field(default_factory=lambda: [2, 3, 4, 5, 6])
    trace_width_mm_list: List[float] = field(default_factory=lambda: [0.4, 0.7, 1.0, 1.4])
    trace_gap_mm: float = 0.25
    target_l_uh: Optional[float] = None
    l_tol_pct: float = 25.0
    i_rms_a: float = 3.0
    # Feasibility constraints
    min_srf_ratio: float = 3.0
    max_b_sat_frac: float = 0.75
    max_delta_t_c: float = 65.0
    verify_top_n: int = 0
    solver_backend: Literal["python", "native"] = "python"


@dataclass
class SolverVerification:
    """Live FastHenry / FasterCap verification metrics attached to a Pareto finalist."""
    fasthenry_l_h: Optional[float] = None
    fasthenry_rac_ohm: Optional[float] = None
    fasthenry_l_err_pct: Optional[float] = None
    fasthenry_rac_err_pct: Optional[float] = None
    fastercap_c_f: Optional[float] = None
    notes: str = ""


@dataclass
class ParetoCandidate:
    """One feasible design point in the sweep."""
    candidate_id: str
    topology: Literal["transformer", "spiral"]
    freq_hz: float
    footprint_mm2: float
    p_total_w: float
    p_cu_w: float
    p_core_w: float
    l_m_h: float
    l_lk_h: float
    r_ac_ohm: float
    c_stray_f: float
    srf_hz: float
    b_peak_t: float
    delta_t_c: float
    efficiency_pct: Optional[float]
    params: Dict[str, Any]
    is_pareto: bool = False
    finalist_role: str = ""
    verification: Optional[SolverVerification] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ParetoSweepResult:
    """Complete Pareto sweep output: counts, feasible set, non-dominated front, and finalists."""
    topology: Literal["transformer", "spiral"]
    evaluated_count: int
    feasible_count: int
    pareto_front: List[ParetoCandidate]
    finalists: Dict[str, ParetoCandidate]
    feasible_sample: List[ParetoCandidate] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "topology": self.topology,
            "evaluated_count": self.evaluated_count,
            "feasible_count": self.feasible_count,
            "pareto_count": len(self.pareto_front),
            "finalists": {k: v.to_dict() for k, v in self.finalists.items()},
            "pareto_front": [c.to_dict() for c in self.pareto_front],
        }


def extract_pareto_front(candidates: Sequence[ParetoCandidate]) -> List[ParetoCandidate]:
    """Extract the 2D non-dominated Pareto front minimizing (footprint_mm2, p_total_w)."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda c: (c.footprint_mm2, c.p_total_w))
    front: List[ParetoCandidate] = []
    best_loss = float("inf")
    for c in ordered:
        if c.p_total_w < best_loss - 1e-12:
            c.is_pareto = True
            front.append(c)
            best_loss = c.p_total_w
        else:
            c.is_pareto = False
    return front


def _pick_finalists(front: Sequence[ParetoCandidate]) -> Dict[str, ParetoCandidate]:
    """Select min-footprint, min-loss, and normalized-utopia knee finalists from a Pareto front."""
    if not front:
        return {}
    min_fp = min(front, key=lambda c: (c.footprint_mm2, c.p_total_w))
    min_loss = min(front, key=lambda c: (c.p_total_w, c.footprint_mm2))

    fp_lo, fp_hi = min(c.footprint_mm2 for c in front), max(c.footprint_mm2 for c in front)
    p_lo, p_hi = min(c.p_total_w for c in front), max(c.p_total_w for c in front)
    fp_span = max(fp_hi - fp_lo, 1e-9)
    p_span = max(p_hi - p_lo, 1e-9)

    knee = min(
        front,
        key=lambda c: math.hypot((c.footprint_mm2 - fp_lo) / fp_span, (c.p_total_w - p_lo) / p_span),
    )

    out: Dict[str, ParetoCandidate] = {
        "min_loss": min_loss,
        "knee": knee,
        "min_footprint": min_fp,
    }
    for role, cand in out.items():
        cand.finalist_role = role if not cand.finalist_role else f"{cand.finalist_role}/{role}"
    return out


def _rebuild_component(cand: ParetoCandidate) -> Union[InterleavedPlanarTransformer, PlanarSpiralInductor]:
    p = cand.params
    if cand.topology == "transformer":
        return InterleavedPlanarTransformer.from_sequence(
            name=cand.candidate_id,
            core_name=p["core"],
            material_name=p["material"],
            sequence=list(p["sequence"]),
            turns_per_primary_layer=int(p["turns_p"]),
            turns_per_secondary_layer=int(p["turns_s"]),
            copper_oz=float(p["copper_oz"]),
            gap_m=float(p["gap_um"]) * 1e-6,
        )
    return PlanarSpiralInductor(
        name=cand.candidate_id,
        shape=p["shape"],
        outer_diameter_m=float(p["od_mm"]) * 1e-3,
        turns_per_layer=int(p["turns"]),
        trace_width_m=float(p["trace_width_mm"]) * 1e-3,
        trace_spacing_m=float(p["trace_gap_mm"]) * 1e-3,
        stackup=PCBStackup(
            num_layers=int(p["layers"]),
            copper_oz=float(p["copper_oz"]),
            dielectric_thickness_m=0.2e-3 if int(p["layers"]) > 2 else 1.0e-3,
        ),
        layers_in_series=True,
    )


def verify_candidate_with_solvers(
    cand: ParetoCandidate,
    solver_backend: Literal["python", "native"] = "python",
) -> SolverVerification:
    """Verify one Pareto finalist with built-in pure-Python FEM/PEEC/BEM (default) or native FastHenry/FasterCap."""
    comp = _rebuild_component(cand)
    ver = SolverVerification()
    notes: List[str] = []

    if solver_backend == "python":
        try:
            if isinstance(comp, PlanarSpiralInductor):
                res = extract_spiral_peec(comp, freqs_hz=[cand.freq_hz], nwinc=2, nhinc=1)
                if res.freqs_hz:
                    ver.fasthenry_l_h = res.l_port0_h[0]
                    ver.fasthenry_rac_ohm = res.r_port0_ohm[0]
                    if cand.l_m_h > 0:
                        ver.fasthenry_l_err_pct = 100.0 * (cand.l_m_h - ver.fasthenry_l_h) / ver.fasthenry_l_h
                    if cand.r_ac_ohm > 0 and ver.fasthenry_rac_ohm > 0:
                        ver.fasthenry_rac_err_pct = 100.0 * (cand.r_ac_ohm - ver.fasthenry_rac_ohm) / ver.fasthenry_rac_ohm
                    notes.append(f"py-PEEC L={ver.fasthenry_l_h*1e6:.3f}uH, Rac={ver.fasthenry_rac_ohm*1e3:.1f}mOhm")
            else:
                v_pri = float(cand.params.get("v_pri_v", 48.0))
                fem = solve_transformer_core_py_fem(comp, freq_hz=cand.freq_hz, v_pri_v=v_pri, include_short_circuit_leakage=True)
                ver.fasthenry_l_h = fem.l_m_fem_h
                notes.append(f"py-FEM Lm={fem.l_m_fem_h*1e6:.2f}uH, k_crowd={fem.k_crowd_loss:.2f}x")
                fc = extract_capacitance_bem(comp)
                c_mut = fc.mutual_cap_f(0, 1) if fc.cap_matrix_f.shape[0] >= 2 else float(fc.cap_matrix_f[0, 0])
                ver.fastercap_c_f = c_mut
                notes.append(f"py-BEM Ciw={c_mut*1e12:.1f}pF")
        except Exception as exc:
            notes.append(f"py-EM skipped ({exc})")
    else:
        if find_fasthenry() is not None:
            try:
                if isinstance(comp, PlanarSpiralInductor):
                    inp = generate_spiral_fasthenry_inp(
                        comp,
                        fmin_hz=cand.freq_hz,
                        fmax_hz=cand.freq_hz,
                        ndec=1.0,
                        nwinc=2,
                        nhinc=1,
                    )
                    res = run_fasthenry(inp, timeout_s=45.0)
                    if res.freqs_hz:
                        ver.fasthenry_l_h = res.l_port0_h[0]
                        ver.fasthenry_rac_ohm = res.r_port0_ohm[0]
                        if cand.l_m_h > 0:
                            ver.fasthenry_l_err_pct = 100.0 * (cand.l_m_h - ver.fasthenry_l_h) / ver.fasthenry_l_h
                        if cand.r_ac_ohm > 0 and ver.fasthenry_rac_ohm > 0:
                            ver.fasthenry_rac_err_pct = 100.0 * (cand.r_ac_ohm - ver.fasthenry_rac_ohm) / ver.fasthenry_rac_ohm
                        notes.append(f"FastHenry L={ver.fasthenry_l_h*1e6:.3f}uH, Rac={ver.fasthenry_rac_ohm*1e3:.1f}mOhm")
                else:
                    inp = generate_transformer_fasthenry_inp(
                        comp,
                        fmin_hz=cand.freq_hz,
                        fmax_hz=cand.freq_hz,
                        ndec=1.0,
                        nwinc=2,
                        nhinc=1,
                    )
                    res = run_fasthenry(inp, timeout_s=45.0)
                    if res.freqs_hz:
                        ver.fasthenry_l_h = res.l_port0_h[0]
                        ver.fasthenry_rac_ohm = res.r_port0_ohm[0]
                        notes.append(f"FastHenry air-winding Rac={ver.fasthenry_rac_ohm*1e3:.1f}mOhm")
            except Exception as exc:
                notes.append(f"FastHenry skipped ({exc})")

        if isinstance(comp, InterleavedPlanarTransformer) and find_fastercap() is not None:
            try:
                fc = run_fastercap(comp, timeout_s=45.0)
                c_mut = fc.mutual_cap_f(0, 1) if fc.cap_matrix_f.shape[0] >= 2 else float(fc.cap_matrix_f[0, 0])
                ver.fastercap_c_f = c_mut
                notes.append(f"FasterCap Ciw={c_mut*1e12:.1f}pF")
            except Exception as exc:
                notes.append(f"FasterCap skipped ({exc})")

    ver.notes = "; ".join(notes) if notes else "No EM solver available"
    cand.verification = ver
    return ver


def run_pareto_sweep(config: ParetoSweepConfig) -> ParetoSweepResult:
    """Execute a multidimensional planar magnetics sweep and extract the Pareto front & finalists."""
    evaluated = 0
    feasible: List[ParetoCandidate] = []

    if config.topology == "transformer":
        for f_mhz in config.freqs_mhz:
            f_hz = f_mhz * 1e6
            for core_name in config.cores:
                for mat_name in config.materials:
                    for seq in config.sequences:
                        for tp in config.turns_p_list:
                            for ts in config.turns_s_list:
                                for gap_um in config.gaps_um:
                                    for cu_oz in config.copper_oz_list:
                                        evaluated += 1
                                        try:
                                            xfmr = InterleavedPlanarTransformer.from_sequence(
                                                name=f"{core_name}_{mat_name}_{f_mhz:g}MHz",
                                                core_name=core_name,
                                                material_name=mat_name,
                                                sequence=seq,
                                                turns_per_primary_layer=tp,
                                                turns_per_secondary_layer=ts,
                                                copper_oz=cu_oz,
                                                gap_m=gap_um * 1e-6,
                                            )
                                            rep: DesignReport = analyze_transformer(
                                                xfmr,
                                                freq_hz=f_hz,
                                                v_pri_v=config.v_pri_v,
                                                i_pri_rms_a=config.i_pri_rms_a,
                                                p_out_w=config.p_out_w,
                                                waveform=config.waveform,
                                            )
                                        except Exception:
                                            continue

                                        if not rep.feasible:
                                            continue
                                        if rep.srf_hz < config.min_srf_ratio * f_hz:
                                            continue
                                        if rep.b_peak_t > config.max_b_sat_frac * xfmr.material.b_sat_t:
                                            continue
                                        if rep.delta_t_est_c > config.max_delta_t_c:
                                            continue

                                        fp_mm2 = (xfmr.core.a_m * 1e3) * (xfmr.core.c_m * 1e3) * xfmr.matrix_cells
                                        cid = f"tx_{evaluated:05d}_{core_name}_{mat_name}_{f_mhz:g}MHz"
                                        feasible.append(
                                            ParetoCandidate(
                                                candidate_id=cid,
                                                topology="transformer",
                                                freq_hz=f_hz,
                                                footprint_mm2=fp_mm2,
                                                p_total_w=rep.p_total_w,
                                                p_cu_w=rep.p_cu_total_w,
                                                p_core_w=rep.p_core_w,
                                                l_m_h=rep.l_m_h,
                                                l_lk_h=rep.l_lk_h,
                                                r_ac_ohm=rep.r_ac_total_ref_pri_ohm,
                                                c_stray_f=rep.c_iw_f,
                                                srf_hz=rep.srf_hz,
                                                b_peak_t=rep.b_peak_t,
                                                delta_t_c=rep.delta_t_est_c,
                                                efficiency_pct=rep.efficiency_pct,
                                                params={
                                                    "core": core_name,
                                                    "material": mat_name,
                                                    "sequence": list(seq),
                                                    "turns_p": tp,
                                                    "turns_s": ts,
                                                    "gap_um": gap_um,
                                                    "copper_oz": cu_oz,
                                                    "freq_mhz": f_mhz,
                                                    "v_pri_v": config.v_pri_v,
                                                    "i_pri_rms_a": config.i_pri_rms_a,
                                                    "p_out_w": config.p_out_w,
                                                },
                                            )
                                        )
    else:
        for f_mhz in config.freqs_mhz:
            f_hz = f_mhz * 1e6
            for shape in config.shapes:
                for od_mm in config.od_mm_list:
                    for n_layers in config.layers_list:
                        for n_turns in config.turns_list:
                            for w_mm in config.trace_width_mm_list:
                                for cu_oz in config.copper_oz_list:
                                    evaluated += 1
                                    # Geometric feasibility: inner diameter must stay positive (> 1.5 mm)
                                    d_in_mm = od_mm - 2.0 * (n_turns * w_mm + max(n_turns - 1, 0) * config.trace_gap_mm)
                                    if d_in_mm < 1.5:
                                        continue
                                    try:
                                        sp = PlanarSpiralInductor(
                                            name=f"Sp_{shape[:4]}_{od_mm:g}mm_{n_layers}L_{n_turns}T",
                                            shape=shape,
                                            outer_diameter_m=od_mm * 1e-3,
                                            turns_per_layer=n_turns,
                                            trace_width_m=w_mm * 1e-3,
                                            trace_spacing_m=config.trace_gap_mm * 1e-3,
                                            stackup=PCBStackup(
                                                num_layers=n_layers,
                                                copper_oz=cu_oz,
                                                dielectric_thickness_m=0.2e-3 if n_layers > 2 else 1.0e-3,
                                            ),
                                            layers_in_series=True,
                                        )
                                        if config.target_l_uh is not None:
                                            rep_w = analyze_spiral(sp, freq_hz=f_hz, i_rms_a=config.i_rms_a, method="wheeler")
                                            rel_w = 100.0 * abs(rep_w.l_m_h * 1e6 - config.target_l_uh) / max(config.target_l_uh, 1e-9)
                                            if rel_w > max(config.l_tol_pct * 1.6, 35.0):
                                                continue
                                        rep = analyze_spiral(sp, freq_hz=f_hz, i_rms_a=config.i_rms_a, method="greenhouse")
                                    except Exception:
                                        continue

                                    if not rep.feasible:
                                        continue
                                    if rep.srf_hz < config.min_srf_ratio * f_hz:
                                        continue
                                    if rep.delta_t_est_c > config.max_delta_t_c:
                                        continue
                                    if config.target_l_uh is not None:
                                        l_uh = rep.l_m_h * 1e6
                                        rel = 100.0 * abs(l_uh - config.target_l_uh) / max(config.target_l_uh, 1e-9)
                                        if rel > config.l_tol_pct:
                                            continue

                                    fp_mm2 = od_mm * od_mm
                                    cid = f"sp_{evaluated:05d}_{shape[:4]}_{od_mm:g}mm_{n_layers}L_{n_turns}T"
                                    feasible.append(
                                        ParetoCandidate(
                                            candidate_id=cid,
                                            topology="spiral",
                                            freq_hz=f_hz,
                                            footprint_mm2=fp_mm2,
                                            p_total_w=rep.p_total_w,
                                            p_cu_w=rep.p_cu_total_w,
                                            p_core_w=0.0,
                                            l_m_h=rep.l_m_h,
                                            l_lk_h=0.0,
                                            r_ac_ohm=rep.r_ac_pri_ohm,
                                            c_stray_f=rep.c_stray_eff_f,
                                            srf_hz=rep.srf_hz,
                                            b_peak_t=0.0,
                                            delta_t_c=rep.delta_t_est_c,
                                            efficiency_pct=None,
                                            params={
                                                "shape": shape,
                                                "od_mm": od_mm,
                                                "layers": n_layers,
                                                "turns": n_turns,
                                                "trace_width_mm": w_mm,
                                                "trace_gap_mm": config.trace_gap_mm,
                                                "copper_oz": cu_oz,
                                                "freq_mhz": f_mhz,
                                                "i_rms_a": config.i_rms_a,
                                            },
                                        )
                                    )

    front = extract_pareto_front(feasible)
    finalists = _pick_finalists(front)

    if config.verify_top_n > 0 and front:
        # Prioritize finalists first, then remaining Pareto front members
        ordered_verify: List[ParetoCandidate] = []
        seen_ids: set[str] = set()
        for role in ("knee", "min_loss", "min_footprint"):
            c = finalists.get(role)
            if c is not None and c.candidate_id not in seen_ids:
                ordered_verify.append(c)
                seen_ids.add(c.candidate_id)
        for c in front:
            if c.candidate_id not in seen_ids:
                ordered_verify.append(c)
                seen_ids.add(c.candidate_id)
        for c in ordered_verify[: config.verify_top_n]:
            verify_candidate_with_solvers(c, solver_backend=config.solver_backend)

    return ParetoSweepResult(
        topology=config.topology,
        evaluated_count=evaluated,
        feasible_count=len(feasible),
        pareto_front=front,
        finalists=finalists,
        feasible_sample=feasible[:200],
    )


def format_pareto_table(result: ParetoSweepResult, max_rows: int = 12) -> str:
    """Format the Pareto front & finalists as a clean Markdown summary table."""
    lines = [
        f"Topology: {result.topology} | Evaluated: {result.evaluated_count} | "
        f"Feasible: {result.feasible_count} | Pareto Front: {len(result.pareto_front)}",
        "",
        "| Role | ID | f [MHz] | Area [mm^2] | P_tot [W] | L [uH] | SRF [MHz] | dT [C] | Solver Verify |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in result.pareto_front[:max_rows]:
        ver_s = c.verification.notes if c.verification else "-"
        lines.append(
            f"| {c.finalist_role or '-'} | {c.candidate_id} | {c.freq_hz/1e6:.2f} | "
            f"{c.footprint_mm2:.1f} | {c.p_total_w:.3f} | {c.l_m_h*1e6:.3f} | "
            f"{c.srf_hz/1e6:.1f} | {c.delta_t_c:.1f} | {ver_s} |"
        )
    return "\n".join(lines)
