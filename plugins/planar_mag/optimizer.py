"""Auto-optimization, air-gap fringing loss model, and thermal rise estimation for planar magnetics."""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import analysis, geometry, physics as ph
from .cores import get_core, get_material

H_CONV_EFF = 14.0  # W/(m^2*K), combined natural convection + radiation


def gap_fringing_loss_W(
    layout: geometry.Layout,
    op: analysis.Operating,
    gap_keepout_mm: float = 0.0,
) -> float:
    """Estimate 2D air-gap fringing eddy-current loss in planar copper near a gapped centre leg.

    Based on the standard exponential decay of perpendicular fringing flux H_perp away from a
    centre-leg air gap of length g: conductors closer than ~2*g to the gap suffer strong
    eddy-current loss proportional to (B_gap^2 * f^2 * w^3 * t) / rho.
    """
    gap = max(0.0, float(op.gap_mm))
    if gap <= 1e-4:
        return 0.0
    P = layout.params
    spec = P["spec"]
    core = P["core"]
    halves = P["halves"]
    st = layout.stackup
    mat = get_material(op.material)

    Np = spec.n_p * P["sequence"].count("P")
    cl = ph.core_inductance(core, mat, Np, gap)
    I_mag_pk = (
        op.Vp / (4.0 * op.f * cl["L"])
        if op.waveform == "square"
        else op.Vp / (2.0 * math.pi * op.f * cl["L"])
    )
    # Peak gap flux density (approx B_pk in core)
    B_gap = ph.transformer_Bpk(op.Vp, Np, op.f, core.Ae, op.waveform)
    # Effective RMS sinusoidal-equivalent perpendicular fringing field near the gap
    rho = ph.rho_cu(op.T_cu)
    delta_m = ph.skin_depth(op.f, op.T_cu)
    h_win = core.window_height(halves)
    pcb_y0 = max(0.05, (h_win - st.thickness_mm) / 2.0)
    y_gap = (h_win / 2.0) if halves == "EE" else (gap / 2.0)

    x_clr = spec.slot_tol / 2.0 + spec.edge_clr + max(0.0, gap_keepout_mm)
    p_fringe = 0.0
    y_cur = pcb_y0
    for li, ch in enumerate(P["sequence"]):
        th_mm = st.cu_um[li] * 1e-3
        y_mid = y_cur + 0.5 * th_mm
        dy = abs(y_mid - y_gap)
        info = layout.layer_info.get(li, {})
        w_mm = float(info.get("width", spec.w_p))
        # Effective radial distance from gap corner to nearest copper edge
        r_eff = math.hypot(max(0.05, x_clr), dy)
        # Fringing B_perp decays rapidly beyond ~1.5 * gap
        decay = math.exp(-r_eff / max(0.15, 0.85 * gap))
        B_perp = 0.45 * B_gap * decay
        # Eddy-current loss per unit length in strip of width w, thickness t, limited by skin depth
        # P/l = (pi^2 / 6) * f^2 * B_perp^2 * w_eff^3 * t_eff / rho (for wide thin foil in perp B)
        # Skin-effect shielding caps effective eddy width around ~3*delta*sqrt(w/t)
        w_m = w_mm * 1e-3
        t_m = th_mm * 1e-3
        l_m = layout.layer_turn_length_m(li) / max(1, int(info.get("turns", 1)))
        w_eff = min(w_m, max(4.0 * delta_m, math.sqrt(w_m * delta_m * 3.0)))
        p_layer = (math.pi ** 2 / 6.0) * (op.f ** 2) * (B_perp ** 2) * (w_eff ** 3) * t_m * l_m / rho
        # Apply skin shielding saturation factor so it stays physically bounded
        p_fringe += p_layer / (1.0 + (w_eff / max(1e-6, 6.0 * delta_m)) ** 2)
        y_cur += th_mm
        if li < len(st.diel_um):
            y_cur += st.diel_um[li] * 1e-3
    return p_fringe


def estimate_transformer_delta_T(layout: geometry.Layout, P_total_W: float) -> float:
    """Estimate steady-state temperature rise (deg C) above ambient for a planar core + PCB."""
    core = layout.params["core"]
    halves = layout.params["halves"]
    h_tot = core.window_height(halves) + 2.0 * max(1.2, core.h_half * 0.6)
    # Exposed surface area of core + local PCB apron (m^2)
    area_mm2 = 2.0 * (core.A * core.C + core.A * h_tot + core.C * h_tot) + 1.5 * core.A * core.C
    area_m2 = max(1e-4, area_mm2 * 1e-6)
    return P_total_W / (H_CONV_EFF * area_m2)


def estimate_inductor_delta_T(layout: geometry.Layout, P_total_W: float) -> float:
    """Estimate steady-state temperature rise (deg C) above ambient for a planar spiral inductor."""
    x0, y0, x1, y1 = layout.bbox(2.0)
    area_m2 = max(1e-4, 2.0 * (x1 - x0) * (y1 - y0) * 1e-6)
    return P_total_W / (H_CONV_EFF * area_m2)


def analyze_transformer_full(
    spec: geometry.XfmrSpec,
    op: analysis.Operating,
    gap_keepout_mm: float = 0.0,
) -> Tuple[geometry.Layout, Dict, List[geometry.Issue], Dict]:
    """Build, validate, and analyze a planar transformer including gap fringing and thermal rise."""
    # Shift effective edge clearance if user specifies an extra gap keepout
    eff_spec = dataclasses.replace(spec, edge_clr=spec.edge_clr + max(0.0, gap_keepout_mm))
    lay = geometry.build_transformer(eff_spec)
    issues, metrics = geometry.validate(
        lay, spec.clearance, spec.edge_clr, min_vertical_mm=0.1, min_lateral_mm=0.3
    )
    res = analysis.analyze_transformer(lay, op)
    p_fringe = gap_fringing_loss_W(lay, op, gap_keepout_mm=gap_keepout_mm)
    res["P_fringe"] = p_fringe
    res["P_cu_total"] = res["P_cu_ac"] + p_fringe
    res["P_total"] = res["P_cu_total"] + res["P_core"]
    res["efficiency_pct"] = 100.0 * op.power / max(1e-6, op.power + res["P_total"])
    res["delta_T_C"] = estimate_transformer_delta_T(lay, res["P_total"])
    res["gap_keepout_mm"] = gap_keepout_mm
    # Total referred AC resistance (mOhm) = P_cu_total / Ip_rms^2
    ip = max(1e-6, res["Ip_rms"])
    res["R_ac_total_ref_mohm"] = (res["P_cu_total"] / (ip ** 2)) * 1e3
    return lay, res, issues, metrics


@dataclass
class OptimizationResult:
    """Before/after summary from one-click Auto-Optimize."""
    mode: str                          # "transformer" or "inductor"
    candidates_evaluated: int
    feasible_candidates: int
    before_metrics: Dict
    after_metrics: Dict
    best_spec: object                  # XfmrSpec or IndSpec
    best_gap_keepout_mm: float = 0.0
    best_gap_mm: Optional[float] = None
    summary_lines: List[str] = field(default_factory=list)


def _candidate_sequences(n_layers: int, n_p_layers: int) -> List[str]:
    """Return physically meaningful interleaving sequences for the given layer count."""
    if n_layers == 4 and n_p_layers == 2:
        return ["PSPS", "SPSP", "PSSP", "SPPS", "PPSS", "SSPP"]
    if n_layers == 6 and n_p_layers == 3:
        return ["PSPSPS", "SPSPSP", "PSPSSP", "SPPSPS", "PPSSSP"]
    if n_layers == 6 and n_p_layers == 2:
        return ["SPSPSS", "SSPSPS", "SPPSPS", "PSPSPS"]
    if n_layers == 6 and n_p_layers == 4:
        return ["PSPSPP", "PPSPSP", "PSPPSP"]
    if n_layers == 2:
        return ["PS", "SP"]
    # Generic fallback: alternating + grouped
    alt = "".join("P" if i % 2 == 0 else "S" for i in range(n_layers))
    grp = "P" * n_p_layers + "S" * (n_layers - n_p_layers)
    return list(dict.fromkeys([alt, grp]))


def optimize_transformer(
    spec: geometry.XfmrSpec,
    op: analysis.Operating,
    gap_keepout_mm: float = 0.0,
) -> OptimizationResult:
    """Search interleaving pattern, primary trace width, and air-gap keepout to minimize total loss."""
    _, before_res, _, _ = analyze_transformer_full(spec, op, gap_keepout_mm=gap_keepout_mm)
    core = get_core(spec.core)
    n_layers = len(spec.sequence)
    n_p_layers = spec.sequence.count("P")
    seqs = _candidate_sequences(n_layers, n_p_layers)
    if spec.sequence not in seqs:
        seqs.insert(0, spec.sequence)

    keepouts = [0.0] if op.gap_mm <= 1e-4 else [0.0, 0.2, 0.4, 0.6, 0.9, 1.2]
    avail_base = core.window_width - spec.slot_tol - 2.0 * spec.edge_clr
    min_gap = max(spec.clearance, 0.15)

    best_score = float("inf")
    best_spec = spec
    best_ko = gap_keepout_mm
    best_res = before_res
    evaluated = 0
    feasible = 0

    for seq in seqs:
        for ko in keepouts:
            avail = avail_base - ko
            if avail <= 0.4:
                continue
            # Max trace width that fits n_p turns with clearance inside avail
            w_max = (avail - (spec.n_p - 1) * min_gap) / max(1, spec.n_p)
            if w_max < 0.2:
                continue
            w_candidates = sorted({
                round(max(0.2, min(w_max, f * w_max)), 3)
                for f in (0.65, 0.80, 0.92, 0.98)
            })
            for w in w_candidates:
                pitch = round(w + min_gap, 3)
                cand_spec = dataclasses.replace(spec, sequence=seq, w_p=w, pitch_p=pitch)
                evaluated += 1
                try:
                    _, res, issues, _ = analyze_transformer_full(cand_spec, op, gap_keepout_mm=ko)
                except Exception:
                    continue
                if issues:
                    continue
                feasible += 1
                # Primary objective: total loss (W); slight tie-breaker for lower C_eq
                score = res["P_total"] + 1e-5 * res["C_eq_pF"]
                if score < best_score:
                    best_score = score
                    best_spec = cand_spec
                    best_ko = ko
                    best_res = res

    dp = before_res["P_total"] - best_res["P_total"]
    dp_pct = (100.0 * dp / max(1e-9, before_res["P_total"]))
    summary = [
        f"Sequence: {spec.sequence} -> {best_spec.sequence}",
        f"Primary width / pitch: {spec.w_p:.2f}/{spec.pitch_p:.2f} mm -> {best_spec.w_p:.2f}/{best_spec.pitch_p:.2f} mm",
        f"Gap keepout: {gap_keepout_mm:.2f} mm -> {best_ko:.2f} mm",
        f"Total loss: {before_res['P_total']:.3f} W -> {best_res['P_total']:.3f} W ({dp_pct:+.1f}% savings)",
        f"dT: {before_res['delta_T_C']:.1f} -> {best_res['delta_T_C']:.1f} C",
    ]
    return OptimizationResult(
        mode="transformer",
        candidates_evaluated=evaluated,
        feasible_candidates=feasible,
        before_metrics=before_res,
        after_metrics=best_res,
        best_spec=best_spec,
        best_gap_keepout_mm=best_ko,
        summary_lines=summary,
    )


def analyze_inductor_full(
    spec: geometry.IndSpec,
    f_Hz: float,
    I_rms: float,
    T_cu: float = 100.0,
    skip_neumann: bool = False,
) -> Tuple[geometry.Layout, Dict, List[geometry.Issue], Dict]:
    """Build, validate, and analyze a planar spiral inductor."""
    lay = geometry.build_spiral_inductor(spec)
    issues, metrics = geometry.validate(lay, spec.clearance, spec.edge_clr)
    res = analysis.analyze_inductor(lay, f_Hz, I_rms, T_cu=T_cu, skip_neumann=skip_neumann)
    p_cu = (res["R_ac_mohm"] * 1e-3) * (I_rms ** 2)
    res["P_cu_ac"] = p_cu
    res["P_total"] = p_cu
    res["Q"] = (2.0 * math.pi * f_Hz * res["L_neumann_uH"] * 1e-6) / max(1e-9, res["R_ac_mohm"] * 1e-3)
    res["delta_T_C"] = estimate_inductor_delta_T(lay, p_cu)
    res["I_rms"] = I_rms
    res["f"] = f_Hz
    return lay, res, issues, metrics


def optimize_inductor(
    spec: geometry.IndSpec,
    f_Hz: float,
    I_rms: float,
    T_cu: float = 100.0,
    target_L_uH: Optional[float] = None,
    style: str = "air",
    rating=None,
    core_name: Optional[str] = None,
    sheet_mode: str = "both",
) -> OptimizationResult:
    """Optimize a planar spiral inductor for highest Q near the target inductance.

    style 'air' / 'sheet': searches turns per layer, trace width and inner opening inside the current footprint.
    style 'core': keeps the winding footprint inside the core window and also sets the centre-leg gap for the target L.
    Metrics are component metrics from component.analyze_inductor (L_uH includes core / sheet effects).
    """
    from . import component

    if rating is None:
        rating = component.Rating(f_Hz=f_Hz, I_rms=I_rms, T_cu=T_cu)
    core_name = core_name or spec.core

    def evaluate(cand, rt):
        return component.analyze_inductor(cand, rt, style, core_name, sheet_mode=sheet_mode)

    _, before_res, _ = evaluate(spec, rating)
    target_L = target_L_uH if target_L_uH and target_L_uH > 0 else before_res["L_uH"]
    outer_half_x = spec.ax + (spec.turns - 1) * spec.pitch + spec.w / 2.0
    outer_half_y = spec.ay + (spec.turns - 1) * spec.pitch + spec.w / 2.0
    min_gap = max(spec.clearance, 0.2)

    best_score = float("inf")
    best_spec, best_res, best_rating = spec, before_res, rating
    evaluated = feasible = 0

    for turns in sorted({max(1, spec.turns - 1), spec.turns, spec.turns + 1, spec.turns + 2}):
        for fill_frac in (0.40, 0.50, 0.58, 0.70):
            band = min(outer_half_x, outer_half_y) * fill_frac
            w = round(max(0.2, (band - (turns - 1) * min_gap) / turns), 3)
            pitch = round(w + min_gap, 3)
            ax = round(max(1.0, outer_half_x - (turns - 1) * pitch - w / 2.0), 3)
            ay = round(max(1.0, outer_half_y - (turns - 1) * pitch - w / 2.0), 3)
            cand = dataclasses.replace(spec, turns=turns, w=w, pitch=pitch, ax=ax, ay=ay)
            rt = rating
            if style == "core":
                N = turns * spec.n_layers
                g = component.gap_for_inductance(core_name or "E22/6/16", rating.material, N, target_L)
                rt = dataclasses.replace(rating, gap_mm=round(g, 4))
            evaluated += 1
            try:
                _, res, issues = evaluate(cand, rt)
            except Exception:
                continue
            if issues:
                continue
            feasible += 1
            l_err = abs(res["L_uH"] - target_L) / max(1e-6, target_L)
            if style != "core" and l_err > 0.30:
                continue
            score = (res["R_ac_mohm"] / max(1e-6, res["L_uH"])) * (1.0 + 0.6 * l_err) + 0.05 * res["P_core"]
            if score < best_score:
                best_score, best_spec, best_res, best_rating = score, cand, res, rt
    summary = [
        "Turns/layer: %d -> %d  |  Width: %.2f -> %.2f mm" % (spec.turns, best_spec.turns, spec.w, best_spec.w),
        "Inductance: %.2f uH -> %.2f uH (target %.2f uH)" % (before_res["L_uH"], best_res["L_uH"], target_L),
        "Quality factor Q: %.1f -> %.1f" % (before_res["Q"], best_res["Q"]),
    ]
    return OptimizationResult(
        mode="inductor",
        candidates_evaluated=evaluated,
        feasible_candidates=feasible,
        before_metrics=before_res,
        after_metrics=best_res,
        best_spec=best_spec,
        best_gap_mm=(best_rating.gap_mm if style == "core" else None),
        summary_lines=summary,
    )
