"""Unified design analyzer combining inductance, winding loss, core loss, capacitance, thermal rise, and via audit."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Literal, Optional, Sequence, Tuple

from ..models.geometry import InterleavedPlanarTransformer, PlanarSpiralInductor
from .capacitance import CapacitanceResult, compute_spiral_capacitance, compute_transformer_capacitances
from .core_loss import CoreLossResult, compute_core_loss
from .inductance import (
    compute_leakage_inductance,
    compute_magnetizing_inductance,
    compute_spiral_inductance_greenhouse,
    compute_spiral_inductance_wheeler,
)
from .vias import audit_spiral_vias, audit_transformer_vias
from .winding_loss import WindingLossResult, compute_spiral_ac_resistance, compute_transformer_winding_loss


@dataclass
class DesignReport:
    """Complete electrical, magnetic, parasitic, loss, thermal, and via-audit summary for a planar component."""
    name: str
    component_type: Literal["transformer", "spiral"]
    freq_hz: float
    l_m_h: float
    l_lk_h: float
    r_dc_pri_ohm: float
    r_ac_pri_ohm: float
    r_dc_sec_ohm: float
    r_ac_sec_ohm: float
    r_ac_total_ref_pri_ohm: float
    fr_pri: float
    p_cu_pri_w: float
    p_cu_sec_w: float
    p_cu_total_w: float
    p_core_w: float
    p_total_w: float
    b_peak_t: float
    b_sat_margin_pct: float
    c_iw_f: float
    c_cm_f: float
    c_stray_eff_f: float
    srf_hz: float
    cm_emi_peak_a: float
    cm_emi_dbua_est: float
    efficiency_pct: Optional[float]
    delta_t_est_c: float
    notes: str = ""
    feasible: bool = True
    via_audit: Optional[Dict[str, object]] = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _estimate_temp_rise_c(p_total_w: float, surface_area_cm2: float) -> float:
    """Standard natural-convection empirical thermal rise: dT = (P[mW] / A[cm^2])^0.833 (McLyman)."""
    if not math.isfinite(p_total_w) or p_total_w <= 0.0 or surface_area_cm2 <= 0.0:
        return 0.0
    p_mw = p_total_w * 1000.0
    return (p_mw / surface_area_cm2) ** 0.833


def _infeasible_report(
    name: str,
    component_type: Literal["transformer", "spiral"],
    freq_hz: float,
    via_audit_dict: Dict[str, object],
    reason: str,
) -> DesignReport:
    return DesignReport(
        name=name,
        component_type=component_type,
        freq_hz=freq_hz if math.isfinite(freq_hz) else 0.0,
        l_m_h=0.0,
        l_lk_h=0.0,
        r_dc_pri_ohm=0.0,
        r_ac_pri_ohm=0.0,
        r_dc_sec_ohm=0.0,
        r_ac_sec_ohm=0.0,
        r_ac_total_ref_pri_ohm=0.0,
        fr_pri=1.0,
        p_cu_pri_w=0.0,
        p_cu_sec_w=0.0,
        p_cu_total_w=0.0,
        p_core_w=0.0,
        p_total_w=0.0,
        b_peak_t=0.0,
        b_sat_margin_pct=0.0,
        c_iw_f=0.0,
        c_cm_f=0.0,
        c_stray_eff_f=0.0,
        srf_hz=0.0,
        cm_emi_peak_a=0.0,
        cm_emi_dbua_est=0.0,
        efficiency_pct=None,
        delta_t_est_c=0.0,
        notes=f"INFEASIBLE: {reason}",
        feasible=False,
        via_audit=via_audit_dict,
    )


def analyze_transformer(
    xfmr: InterleavedPlanarTransformer,
    freq_hz: float,
    v_pri_v: float,
    i_pri_rms_a: float,
    i_sec_rms_a: Optional[float] = None,
    p_out_w: Optional[float] = None,
    waveform: Literal["sinusoidal", "triangular", "trapezoidal"] = "triangular",
    duty_cycle: float = 0.5,
    dv_dt_v_per_ns: float = 20.0,
    harmonics: Optional[Sequence[Tuple[float, float]]] = None,
) -> DesignReport:
    """Run full physics analysis + via feasibility audit on an InterleavedPlanarTransformer."""
    va = audit_transformer_vias(
        xfmr,
        freq_hz=freq_hz,
        i_pri_rms_a=i_pri_rms_a,
        i_sec_rms_a=i_sec_rms_a,
    )
    if not (math.isfinite(freq_hz) and freq_hz > 0.0) or not (math.isfinite(i_pri_rms_a) and i_pri_rms_a >= 0.0):
        return _infeasible_report(
            xfmr.name,
            "transformer",
            freq_hz,
            va.to_dict(),
            "; ".join(f"[{e.code}] {e.message}" for e in va.errors) or "Invalid operating point",
        )
    if i_sec_rms_a is not None and not (math.isfinite(i_sec_rms_a) and i_sec_rms_a >= 0.0):
        return _infeasible_report(
            xfmr.name,
            "transformer",
            freq_hz,
            va.to_dict(),
            "; ".join(f"[{e.code}] {e.message}" for e in va.errors) or "Invalid secondary current",
        )

    l_m = compute_magnetizing_inductance(xfmr)
    l_lk = compute_leakage_inductance(xfmr)

    v_cell = abs(v_pri_v) / (xfmr.matrix_cells if xfmr.primary_cells_in_series else 1.0)
    n_p_cell = max(xfmr.turns_per_cell("P"), 1)
    k_f = 4.44288 if waveform == "sinusoidal" else 4.0
    b_peak = v_cell / (k_f * freq_hz * n_p_cell * xfmr.core.ae_m2) if xfmr.core.ae_m2 > 0 else 0.0

    w_res: WindingLossResult = compute_transformer_winding_loss(
        xfmr,
        freq_hz=freq_hz,
        i_pri_rms_a=i_pri_rms_a,
        i_sec_rms_a=i_sec_rms_a,
        harmonics=harmonics,
    )
    c_loss: CoreLossResult = compute_core_loss(
        xfmr.core,
        xfmr.material,
        freq_hz=freq_hz,
        b_peak_t=b_peak,
        temp_c=xfmr.temp_c,
        waveform=waveform,
        duty_cycle=duty_cycle,
        matrix_cells=xfmr.matrix_cells,
    )
    cap: CapacitanceResult = compute_transformer_capacitances(
        xfmr,
        l_m_h=l_m,
        v_sw_v=v_pri_v,
        freq_hz=freq_hz,
        dv_dt_v_per_ns=dv_dt_v_per_ns,
    )

    p_total = w_res.p_cu_total_w + c_loss.p_core_w
    eff = (100.0 * p_out_w / (p_out_w + p_total)) if (p_out_w is not None and p_out_w > 0) else None

    area_cell_cm2 = (
        2.0 * (xfmr.core.a_m * xfmr.core.c_m) * 1e4
        + 2.0 * (xfmr.core.a_m + xfmr.core.c_m) * (xfmr.core.window_h_m + 4e-3) * 1e4
    )
    dt_c = _estimate_temp_rise_c(p_total, max(area_cell_cm2 * xfmr.matrix_cells, 1.0))

    base_notes = (
        f"Core={xfmr.core.name}/{xfmr.material.name}, N={xfmr.n_primary_total}:{xfmr.n_secondary_total}, "
        f"cells={xfmr.matrix_cells}, P-S interfaces={cap.n_ps_interfaces}"
    )
    if va.errors:
        base_notes += " | VIA ERRORS: " + "; ".join(f"[{e.code}] {e.message}" for e in va.errors)
    elif va.warnings:
        base_notes += " | VIA WARNINGS: " + "; ".join(f"[{w.code}] {w.message}" for w in va.warnings)

    return DesignReport(
        name=xfmr.name,
        component_type="transformer",
        freq_hz=freq_hz,
        l_m_h=l_m,
        l_lk_h=l_lk,
        r_dc_pri_ohm=w_res.r_dc_pri_ohm,
        r_ac_pri_ohm=w_res.r_ac_pri_ohm,
        r_dc_sec_ohm=w_res.r_dc_sec_ohm,
        r_ac_sec_ohm=w_res.r_ac_sec_ohm,
        r_ac_total_ref_pri_ohm=w_res.r_ac_total_referred_pri_ohm,
        fr_pri=w_res.fr_pri,
        p_cu_pri_w=w_res.p_cu_pri_w,
        p_cu_sec_w=w_res.p_cu_sec_w,
        p_cu_total_w=w_res.p_cu_total_w,
        p_core_w=c_loss.p_core_w,
        p_total_w=p_total,
        b_peak_t=b_peak,
        b_sat_margin_pct=c_loss.b_sat_margin_pct,
        c_iw_f=cap.c_iw_f,
        c_cm_f=cap.c_cm_f,
        c_stray_eff_f=cap.c_stray_eff_pri_f,
        srf_hz=cap.srf_hz,
        cm_emi_peak_a=cap.cm_emi_peak_a,
        cm_emi_dbua_est=cap.cm_emi_dbua_est,
        efficiency_pct=eff,
        delta_t_est_c=dt_c,
        notes=base_notes,
        feasible=va.feasible,
        via_audit=va.to_dict(),
    )


def analyze_spiral(
    spiral: PlanarSpiralInductor,
    freq_hz: float,
    i_rms_a: float = 1.0,
    method: Literal["greenhouse", "wheeler"] = "greenhouse",
) -> DesignReport:
    """Run full physics analysis + via feasibility audit on a PlanarSpiralInductor."""
    va = audit_spiral_vias(spiral, freq_hz=freq_hz, i_rms_a=i_rms_a)
    if not (math.isfinite(freq_hz) and freq_hz > 0.0) or not (math.isfinite(i_rms_a) and i_rms_a >= 0.0):
        return _infeasible_report(
            spiral.name,
            "spiral",
            freq_hz,
            va.to_dict(),
            "; ".join(f"[{e.code}] {e.message}" for e in va.errors) or "Invalid operating point",
        )

    if method == "greenhouse":
        l_h, k01 = compute_spiral_inductance_greenhouse(spiral)
    else:
        l_h = compute_spiral_inductance_wheeler(spiral)
        k01 = 0.0

    r_dc, r_ac, fr = compute_spiral_ac_resistance(spiral, freq_hz)
    p_cu = (i_rms_a ** 2) * r_ac
    c_eff, srf = compute_spiral_capacitance(spiral, l_h)

    q_factor = (2.0 * 3.141592653589793 * freq_hz * l_h) / max(r_ac, 1e-12)
    area_cm2 = 2.0 * ((spiral.outer_diameter_m * 1e2) ** 2)
    dt_c = _estimate_temp_rise_c(p_cu, max(area_cm2, 1.0))

    base_notes = f"Shape={spiral.shape}, {spiral.stackup.num_layers}L x {spiral.turns_per_layer}T, Q={q_factor:.1f}, k01={k01:.3f}"
    if va.errors:
        base_notes += " | VIA ERRORS: " + "; ".join(f"[{e.code}] {e.message}" for e in va.errors)
    elif va.warnings:
        base_notes += " | VIA WARNINGS: " + "; ".join(f"[{w.code}] {w.message}" for w in va.warnings)

    return DesignReport(
        name=spiral.name,
        component_type="spiral",
        freq_hz=freq_hz,
        l_m_h=l_h,
        l_lk_h=0.0,
        r_dc_pri_ohm=r_dc,
        r_ac_pri_ohm=r_ac,
        r_dc_sec_ohm=0.0,
        r_ac_sec_ohm=0.0,
        r_ac_total_ref_pri_ohm=r_ac,
        fr_pri=fr,
        p_cu_pri_w=p_cu,
        p_cu_sec_w=0.0,
        p_cu_total_w=p_cu,
        p_core_w=0.0,
        p_total_w=p_cu,
        b_peak_t=0.0,
        b_sat_margin_pct=100.0,
        c_iw_f=0.0,
        c_cm_f=0.0,
        c_stray_eff_f=c_eff,
        srf_hz=srf,
        cm_emi_peak_a=0.0,
        cm_emi_dbua_est=0.0,
        efficiency_pct=None,
        delta_t_est_c=dt_c,
        notes=base_notes,
        feasible=va.feasible,
        via_audit=va.to_dict(),
    )
