"""Inter-winding, intra-winding, Faraday-shield, and MIL-STD-461 common-mode EMI capacitance models."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

from ..models.geometry import InterleavedPlanarTransformer, PlanarSpiralInductor

EPS_0 = 8.854187817e-12


@dataclass
class CapacitanceResult:
    c_iw_f: float               # Static inter-winding capacitance C_ps [F]
    c_intra_pri_f: float        # Primary intra-winding capacitance [F]
    c_intra_sec_f: float        # Secondary intra-winding capacitance [F]
    c_cm_f: float               # Effective common-mode capacitance (reduced by Faraday shield) [F]
    c_stray_eff_pri_f: float    # Effective primary-referred stray capacitance for SRF [F]
    srf_hz: float               # First self-resonant frequency [Hz]
    n_ps_interfaces: int
    has_shield: bool
    cm_emi_peak_a: float        # Estimated peak CM displacement current C_cm * dV/dt [A]
    cm_emi_dbua_est: float      # First-order conducted CM EMI level [dBuA] at switching harmonic
    c_pri_shield_f: float = 0.0 # Primary-to-Faraday-shield capacitance [F]
    c_sec_shield_f: float = 0.0 # Secondary-to-Faraday-shield capacitance [F]


def _fringing_plate_cap(area_m2: float, sep_m: float, er: float, perimeter_m: float) -> float:
    """Parallel-plate capacitance with edge-fringing correction (Palmer / Meinke)."""
    if sep_m <= 1e-9 or area_m2 <= 0.0:
        return 0.0
    c_pp = EPS_0 * er * area_m2 / sep_m
    char_w = max(area_m2 / max(0.5 * perimeter_m, 1e-6), 1e-4)
    fringe = 1.0 + (sep_m / (math.pi * char_w)) * math.log(1.0 + 2.0 * math.pi * char_w / sep_m)
    return c_pp * min(fringe, 1.35)


def solder_mask_outer_er_eff(
    er_sub: float,
    er_sm: float,
    t_sm_m: float,
    trace_spacing_m: float,
) -> float:
    """Effective coplanar turn-to-turn permittivity on outer layers with conformal solder mask.

    When t_sm_m == 0, reduces exactly to 0.5 * (er_sub + 1.0).
    For finite conformal solder mask (15-25 um, er ~ 3.5-4.0), the upper half-space transitions
    smoothly from air (1.0) toward er_sm as t_sm / s increases.
    """
    if t_sm_m <= 0.0:
        return 0.5 * (er_sub + 1.0)
    f_sm = 1.0 - math.exp(-1.5 * t_sm_m / max(trace_spacing_m, 1e-5))
    er_top = 1.0 + (er_sm - 1.0) * f_sm
    return 0.5 * (er_sub + er_top)


def mil_std_461_cm_emi(
    c_cm_f: float,
    v_sw_v: float,
    dv_dt_v_per_ns: float = 20.0,
    freq_hz: float = 1.0e6,
) -> Tuple[float, float]:
    """Estimate peak common-mode current I_cm = C_cm * dV/dt and dBuA level for MIL-STD-461 CE102."""
    dv_dt_v_s = dv_dt_v_per_ns * 1e9
    i_peak = c_cm_f * dv_dt_v_s
    # Fundamental Fourier component of trapezoidal CM current pulse
    i_rms_est = max(2.0 * math.pi * freq_hz * c_cm_f * v_sw_v / math.sqrt(2.0), 1e-12)
    dbua = 20.0 * math.log10(i_rms_est * 1e6)
    return i_peak, dbua


def compute_transformer_capacitances(
    xfmr: InterleavedPlanarTransformer,
    l_m_h: float,
    v_sw_v: float = 48.0,
    freq_hz: float = 1.0e6,
    dv_dt_v_per_ns: float = 20.0,
) -> CapacitanceResult:
    """Compute C_iw, C_intra, C_p_sh, C_s_sh, C_cm, SRF, and MIL-STD-461 CM-EMI for a planar transformer."""
    er = xfmr.stackup.dielectric_er
    mlt = xfmr.mlt_m
    n_layers = len(xfmr.layers)
    has_shield = any(l.role == "SHIELD" for l in xfmr.layers)

    c_iw_direct_unshielded = 0.0
    c_iw_shield_feedthrough = 0.0
    c_intra_pri = 0.0
    c_intra_sec = 0.0
    c_pri_shield = 0.0
    c_sec_shield = 0.0
    n_ps_interfaces = 0

    for i in range(n_layers - 1):
        l1 = xfmr.layers[i]
        l2 = xfmr.layers[i + 1]
        d_sep = xfmr.stackup.dielectric_between_m(i)
        w1 = l1.turns * xfmr.effective_trace_width_m(l1)
        w2 = l2.turns * xfmr.effective_trace_width_m(l2)
        w_ov = min(w1, w2)
        area = w_ov * mlt
        perim = 2.0 * (w_ov + mlt)
        c_0 = _fringing_plate_cap(area, d_sep, er, perim)

        roles = {l1.role, l2.role}
        if roles == {"P", "S"}:
            n_ps_interfaces += 1
            c_iw_direct_unshielded += c_0
        elif l1.role == "P" and l2.role == "P":
            c_intra_pri += c_0 / 3.0
        elif l1.role == "S" and l2.role == "S":
            c_intra_sec += c_0 / 3.0
        elif roles == {"P", "SHIELD"}:
            c_pri_shield += c_0
        elif roles == {"S", "SHIELD"}:
            c_sec_shield += c_0

    # Residual P-S feedthrough across any interwinding Faraday shield (slot + edge fringing)
    for i in range(1, n_layers - 1):
        l_sh = xfmr.layers[i]
        if l_sh.role != "SHIELD":
            continue
        l_prev = xfmr.layers[i - 1]
        l_next = xfmr.layers[i + 1]
        if {l_prev.role, l_next.role} == {"P", "S"}:
            d_tot = (
                xfmr.stackup.dielectric_between_m(i - 1)
                + xfmr.stackup.layer_thickness_m(i)
                + xfmr.stackup.dielectric_between_m(i)
            )
            w_prev = l_prev.turns * xfmr.effective_trace_width_m(l_prev)
            w_next = l_next.turns * xfmr.effective_trace_width_m(l_next)
            w_ov = min(w_prev, w_next)
            c_equiv = _fringing_plate_cap(w_ov * mlt, d_tot, er, 2.0 * (w_ov + mlt))
            # Split slot + edge fringing leaves ~3-8% residual direct C_ps feedthrough
            slot_frac = (l_sh.shield_slot_width_m / max(mlt, 1e-3)) if l_sh.shield_split else 0.0
            feedthrough = min(max(0.025 + slot_frac, 0.02), 0.12)
            c_iw_shield_feedthrough += c_equiv * feedthrough

    c_iw_direct_unshielded *= xfmr.matrix_cells
    c_iw_shield_feedthrough *= xfmr.matrix_cells
    c_iw_static = c_iw_direct_unshielded + c_iw_shield_feedthrough
    c_intra_pri *= xfmr.matrix_cells
    c_intra_sec *= xfmr.matrix_cells
    c_pri_shield *= xfmr.matrix_cells
    c_sec_shield *= xfmr.matrix_cells

    # Common-mode capacitance: interwinding shields already attenuate their interfaces to
    # c_iw_shield_feedthrough; outer shields attenuate unshielded P-S interfaces by 0.20x.
    if has_shield:
        c_cm = c_iw_shield_feedthrough + 0.20 * c_iw_direct_unshielded
    else:
        c_cm = c_iw_static

    n_ratio = xfmr.turns_ratio
    c_stray_eff = (
        c_intra_pri
        + (c_iw_static / 3.0)
        + (c_pri_shield / 3.0)
        + (c_intra_sec + c_sec_shield / 3.0) / max(n_ratio * n_ratio, 1.0)
    )

    srf = 1.0 / (2.0 * math.pi * math.sqrt(max(l_m_h * c_stray_eff, 1e-24))) if (l_m_h > 0 and c_stray_eff > 0) else 0.0
    i_cm_peak, cm_dbua = mil_std_461_cm_emi(c_cm, v_sw_v, dv_dt_v_per_ns=dv_dt_v_per_ns, freq_hz=freq_hz)

    return CapacitanceResult(
        c_iw_f=c_iw_static,
        c_intra_pri_f=c_intra_pri,
        c_intra_sec_f=c_intra_sec,
        c_cm_f=c_cm,
        c_stray_eff_pri_f=c_stray_eff,
        srf_hz=srf,
        n_ps_interfaces=n_ps_interfaces,
        has_shield=has_shield,
        cm_emi_peak_a=i_cm_peak,
        cm_emi_dbua_est=cm_dbua,
        c_pri_shield_f=c_pri_shield,
        c_sec_shield_f=c_sec_shield,
    )


def compute_spiral_capacitance(spiral: PlanarSpiralInductor, l_h: float) -> Tuple[float, float]:
    """Compute effective self-capacitance C_p [F] and SRF [Hz] for a multi-layer planar spiral.

    Supports mixed-weight per-layer copper thicknesses, asymmetric per-gap dielectric
    thicknesses (layer_dielectric_m), and outer-layer solder-mask dielectric loading.
    """
    er = spiral.stackup.dielectric_er
    len_layer = spiral.total_length_per_layer_m()
    w = spiral.trace_width_m
    s = spiral.trace_spacing_m
    n_layers = spiral.stackup.num_layers

    er_outer = solder_mask_outer_er_eff(
        er_sub=er,
        er_sm=spiral.stackup.solder_mask_er,
        t_sm_m=spiral.stackup.solder_mask_thickness_m,
        trace_spacing_m=s,
    )
    n_t = max(spiral.turns_per_layer - 1, 0)
    len_adj = len_layer * (n_t / max(spiral.turns_per_layer, 1))
    # Average turn-to-turn capacitance across layers (series voltage division across layers)
    c_tt_layers = 0.0
    for li in range(n_layers):
        t_li = spiral.stackup.layer_thickness_m(li)
        is_outer = (li == 0) or (li == n_layers - 1)
        er_li = er_outer if is_outer else er
        c_tt_li = EPS_0 * er_li * (t_li / max(s, 1e-5) + 0.65) * len_adj / max(spiral.turns_per_layer ** 2, 1)
        c_tt_layers += c_tt_li
    c_tt = c_tt_layers / max(n_layers, 1)

    c_ll = 0.0
    if n_layers >= 2 and spiral.layers_in_series:
        area_ov = len_layer * w
        c_pairs_sum = 0.0
        for li in range(n_layers - 1):
            d_sep = max(spiral.stackup.dielectric_between_m(li), 1e-6)
            t_avg = 0.5 * (spiral.stackup.layer_thickness_m(li) + spiral.stackup.layer_thickness_m(li + 1))
            d_eff = d_sep + t_avg
            c_pp = EPS_0 * er * area_ov / d_eff
            fringe = 1.0 + 0.85 * (d_eff / (math.pi * max(w, 1e-6))) * math.log(
                1.0 + 2.0 * math.pi * max(w, 1e-6) / d_eff
            )
            c_pairs_sum += c_pp * min(fringe, 2.8)
        # Exact series-connected alternating-sense N_L-layer voltage energy scaling:
        # Each layer spans V/N_L; adjacent opposing layers have dV from 0 to 2V/N_L => <dV^2> = (4/3)*(V/N_L)^2.
        c_ll = (4.0 / (3.0 * (n_layers ** 2))) * c_pairs_sum

    c_gnd = 0.0
    if spiral.ground_plane_distance_m is not None and spiral.ground_plane_distance_m > 0.0:
        area_cu = len_layer * w
        perim_cu = 2.0 * (len_layer + w)
        c_ov_gnd = _fringing_plate_cap(
            area_m2=area_cu,
            sep_m=spiral.ground_plane_distance_m,
            er=spiral.ground_plane_er,
            perimeter_m=perim_cu,
        )
        # Distributed linear voltage profile V(x) = V*x over the spiral footprint -> <V^2>/V^2 = 1/3.
        # For series multi-layer stacks, the bottom layer spans V / n_layers.
        layer_scale = float(n_layers) if (n_layers >= 2 and spiral.layers_in_series) else 1.0
        c_gnd = c_ov_gnd / (3.0 * layer_scale)

    c_eff = c_tt + c_ll + c_gnd
    srf = 1.0 / (2.0 * math.pi * math.sqrt(max(l_h * c_eff, 1e-24))) if (l_h > 0 and c_eff > 0) else 0.0
    return c_eff, srf
