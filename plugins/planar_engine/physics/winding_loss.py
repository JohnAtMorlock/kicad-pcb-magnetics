"""Frequency-dependent winding loss: Dowell/Ferreira AC resistance, interleaving MMF,
gap fringing, Faraday shield eddy loss, fabrication sensitivity (etch-back/ENIG),
fast-edge GaN harmonic loss, and vias."""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from ..models.geometry import (
    InterleavedPlanarTransformer,
    PlanarSpiralInductor,
    copper_resistivity,
    skin_depth,
)

MU_0 = 4.0 * math.pi * 1e-7
AU_RHO_20C = 2.44e-8  # Ohm*m pure gold flash


def trapezoidal_effective_width_m(
    w_nom_m: float,
    t_cu_m: float,
    etch_factor: Optional[float],
) -> float:
    """Effective cross-section width [m] of a chemically etched trapezoidal PCB trace.

    For etch factor EF = t_cu / dw_side (typical 2.0-3.5 for 1-4 oz Cu):
      w_top = w_nom - 2 * t_cu / EF
      w_eff = 0.5 * (w_nom + w_top) = w_nom - t_cu / EF
    Returns w_nom_m unchanged when etch_factor is None.
    """
    if etch_factor is None or etch_factor <= 0.0:
        return w_nom_m
    dw = t_cu_m / etch_factor
    return max(w_nom_m - dw, 0.35 * w_nom_m)


def enig_ac_resistance_factor(
    freq_hz: float,
    t_cu_m: float,
    temp_c: float = 25.0,
    ni_thickness_m: float = 4.0e-6,
    ni_mu_r: float = 3.0,
    ni_rho_ohm_m: float = 7.5e-7,
    au_thickness_m: float = 0.08e-6,
) -> float:
    """1D multi-layer Schelkunoff surface-impedance AC resistance multiplier for ENIG finish.

    Models Cu bulk coated with electroless Ni-P (3-5 um, high resistivity, optional
    ferromagnetic mu_r) and immersion Au flash (0.05-0.10 um).
    Returns Re(Z_surf_ENIG) / Re(Z_surf_Cu) >= 1.0.
    """
    if freq_hz <= 1.0 or ni_thickness_m <= 0.0:
        return 1.0
    omega = 2.0 * math.pi * freq_hz

    def _layer_params(rho: float, mu_r: float) -> Tuple[complex, complex]:
        mu = MU_0 * max(mu_r, 1.0)
        gamma = cmath.sqrt(1j * omega * mu / max(rho, 1e-12))
        zc = cmath.sqrt(1j * omega * mu * max(rho, 1e-12))
        return gamma, zc

    def _transform(z_load: complex, gamma: complex, zc: complex, thickness: float) -> complex:
        if thickness <= 0.0:
            return z_load
        arg = gamma * thickness
        if arg.real > 40.0:
            return zc
        th = cmath.tanh(arg)
        return zc * (z_load + zc * th) / (zc + z_load * th)

    rho_cu = copper_resistivity(temp_c)
    g_cu, zc_cu = _layer_params(rho_cu, 1.0)
    # Symmetric two-sided copper sheet: half-thickness open-circuited at center plane
    arg_cu = g_cu * (0.5 * t_cu_m)
    z_cu = zc_cu if arg_cu.real > 40.0 else (zc_cu / cmath.tanh(arg_cu))

    g_ni, zc_ni = _layer_params(ni_rho_ohm_m, ni_mu_r)
    z_ni = _transform(z_cu, g_ni, zc_ni, ni_thickness_m)

    g_au, zc_au = _layer_params(AU_RHO_20C, 1.0)
    z_tot = _transform(z_ni, g_au, zc_au, au_thickness_m)

    if z_cu.real <= 1e-30:
        return 1.0
    return max(1.0, float(z_tot.real / z_cu.real))


def dowell_fr(delta_ratio: float, mmf_ratio_m: float) -> float:
    """Dowell's exact 1D AC-to-DC resistance ratio F_R for a foil/layer of normalized
    thickness Delta = h / delta_eff and MMF ratio m = F(h) / (F(h) - F(0)).

    F_R = Delta * [ M'(Delta) + 2 * m * (m - 1) * D'(Delta) ]
    where:
      M'(Delta) = (sinh(2*Delta) + sin(2*Delta)) / (cosh(2*Delta) - cos(2*Delta))
      D'(Delta) = (sinh(Delta) - sin(Delta)) / (cosh(Delta) + cos(Delta))
    """
    d = max(delta_ratio, 0.0)
    if d < 1e-4:
        return 1.0
    if d > 40.0:
        # Asymptotic limit for very thick copper / high frequency
        m_prime = 1.0
        d_prime = 1.0
    else:
        two_d = 2.0 * d
        denom_m = math.cosh(two_d) - math.cos(two_d)
        denom_d = math.cosh(d) + math.cos(d)
        m_prime = (math.sinh(two_d) + math.sin(two_d)) / max(denom_m, 1e-30)
        d_prime = (math.sinh(d) - math.sin(d)) / max(denom_d, 1e-30)

    # Per-layer proximity coefficient 2*m*(m - 1) = 2*(m^2 - m), from the exact 1D
    # diffusion solution of a slab with MMF F(0) on one face and F(h) on the other,
    # m = F(h) / (F(h) - F(0)). It is invariant under swapping the faces (m -> 1 - m),
    # so m = 0 behaves like m = 1 and negative m like |m| + 1. Averaged over n
    # series-connected layers (m = 1..n) it reproduces Dowell's winding factor
    # with the 2*(n^2 - 1)/3 proximity term.
    prox_coeff = 2.0 * (mmf_ratio_m * mmf_ratio_m - mmf_ratio_m)
    fr = d * (m_prime + prox_coeff * d_prime)
    return max(fr, 1.0)


def spiral_trace_skin_factor(delta_ratio: float) -> float:
    """Through-thickness skin-effect factor F_skin for an air-core planar spiral trace.

    Delta = t_cu / delta. Unlike a transformer foil (where the MMF on both faces is set by
    the winding stack), a spiral trace carries its own return field around its perimeter, so
    the symmetric-excitation (m = 0.5) slab term is evaluated with the reduced proximity
    weight 1/3 instead of 1/2:
      F_skin = Delta * [ M'(Delta) - D'(Delta) / 3 ]
    which stays >= the symmetric Dowell value dowell_fr(Delta, 0.5) and, together with the
    lateral and stacked-layer proximity terms, matches the FastHenry spiral references.
    """
    d = max(delta_ratio, 0.0)
    if d < 1e-4:
        return 1.0
    if d > 40.0:
        m_prime = 1.0
        d_prime = 1.0
    else:
        two_d = 2.0 * d
        m_prime = (math.sinh(two_d) + math.sin(two_d)) / max(math.cosh(two_d) - math.cos(two_d), 1e-30)
        d_prime = (math.sinh(d) - math.sin(d)) / max(math.cosh(d) + math.cos(d), 1e-30)
    return max(1.0, d * (m_prime - d_prime / 3.0))


def via_array_resistance(
    via_drill_m: float,
    via_plating_m: float,
    length_m: float,
    num_vias: int,
    temp_c: float = 85.0,
    freq_hz: Optional[float] = None,
    pitch_m: Optional[float] = None,
) -> float:
    """DC or AC resistance of a parallel array of plated-through-hole (PTH) vias [Ohm].

    When freq_hz is provided (> 0), includes cylindrical barrel skin effect and parallel-array
    current crowding. Raises ValueError on non-positive drill/plating or negative via count;
    returns math.inf if num_vias == 0 for a non-zero transition length (open circuit).
    """
    from .vias import via_array_crowding_factor, via_barrel_area_m2, via_skin_factor

    if not (math.isfinite(length_m) and length_m >= 0.0):
        raise ValueError(f"Via transition length_m must be non-negative and finite, got {length_m}")
    if num_vias < 0:
        raise ValueError(f"num_vias cannot be negative, got {num_vias}")
    if length_m == 0.0:
        return 0.0
    area = via_barrel_area_m2(via_drill_m, via_plating_m)
    if num_vias == 0:
        return math.inf
    rho = copper_resistivity(temp_c)
    r_dc = rho * length_m / (area * num_vias)
    if freq_hz is not None and freq_hz > 0.0:
        eff_pitch = pitch_m if (pitch_m is not None and pitch_m > 0.0) else max(2.5 * via_drill_m, via_drill_m + 0.3e-3)
        f_skin = via_skin_factor(via_plating_m, freq_hz, temp_c)
        k_crowd = via_array_crowding_factor(num_vias, eff_pitch, via_drill_m, freq_hz)
        return r_dc * f_skin * k_crowd
    return r_dc


def _compute_layer_mmf_profile(
    xfmr: InterleavedPlanarTransformer,
) -> Tuple[List[float], List[float], List[float]]:
    """Compute normalized MMF change dF, bottom MMF F0, and top MMF Fh for each layer.

    Normalized so total primary MMF per cell = +1.0 and total secondary MMF per cell = -1.0.
    Handles series/parallel layer groups and center-tapped (+/-) secondaries.
    """
    n_p_cell = max(xfmr.turns_per_cell("P"), 1)
    n_s_cell = max(xfmr.turns_per_cell("S"), 1)

    # Count parallel layers per (role, parallel_group)
    group_counts: Dict[Tuple[str, int], int] = {}
    for lyr in xfmr.layers:
        if lyr.role in ("P", "S"):
            key = (lyr.role, lyr.parallel_group)
            group_counts[key] = group_counts.get(key, 0) + 1

    # Check if secondary is center-tapped (both +1 and -1 polarities present)
    has_pos_s = any(l.role == "S" and l.polarity >= 0 for l in xfmr.layers)
    has_neg_s = any(l.role == "S" and l.polarity < 0 for l in xfmr.layers)
    ct_factor = 0.5 if (has_pos_s and has_neg_s) else 1.0

    df_norm: List[float] = []
    for lyr in xfmr.layers:
        if lyr.role == "SHIELD":
            df_norm.append(0.0)
        elif lyr.role == "P":
            n_par = group_counts[(lyr.role, lyr.parallel_group)]
            df_norm.append((lyr.turns / n_par) / n_p_cell)
        else:  # "S"
            n_par = group_counts[(lyr.role, lyr.parallel_group)]
            # In a full-bridge / center-tapped secondary, each half conducts with RMS share
            df_norm.append(-ct_factor * (lyr.turns / n_par) / n_s_cell)

    f0_list: List[float] = []
    fh_list: List[float] = []
    f_cur = 0.0
    for df in df_norm:
        f0_list.append(f_cur)
        f_cur += df
        fh_list.append(f_cur)
    return df_norm, f0_list, fh_list


def _gap_fringing_factor(
    gap_m: float,
    edge_clearance_m: float,
    layer_z_from_mid_m: float,
    delta_m: float,
    trace_width_m: float,
) -> float:
    """Additional AC resistance multiplier due to air-gap fringing flux.

    Captures the strong Albach / Hurley / Sullivan dependence on gap-to-clearance ratio
    (g / d_eff) and trace-width-to-skin-depth ratio (w / delta), validated against
    2D coupled-circuit eddy-current FEM.
    """
    if gap_m <= 1e-7:
        return 1.0
    d_eff = math.hypot(max(edge_clearance_m, 0.05e-3), 0.5 * layer_z_from_mid_m)
    x = gap_m / max(d_eff, 0.1e-3)
    w_delta = trace_width_m / max(delta_m, 1e-6)
    # Quadratic onset at low w/delta, saturating smoothly in skin-limited regime
    skin_scale = (w_delta * w_delta) / (16.0 + 0.45 * w_delta * w_delta)
    geom_scale = (x ** 1.35) / (1.0 + 0.30 * x)
    return 1.0 + 0.38 * geom_scale * skin_scale


def _shield_eddy_loss_cell_w(
    t_sh_m: float,
    w_sh_m: float,
    mlt_m: float,
    window_w_m: float,
    rho_ohm_m: float,
    delta_m: float,
    f_mmf_norm: float,
    n_p_cell: int,
    i_pri_cell_rms_a: float,
    shield_split: bool = True,
) -> float:
    """Compute eddy-current (or shorted-turn) copper loss [W] in one Faraday shield layer.

    - Split shield (shield_split=True): zero net current, exposed to tangential MMF field
      H_0 = |f_mmf_norm| * N_p * I_p / b_w on both faces. Exact 1D lamination/Dowell
      proximity power per unit area:
        p_A = (2 * rho / delta) * H_0^2 * (sinh(D) - sin(D)) / (cosh(D) + cos(D)), D = t/delta.
    - Closed/shorted shield (shield_split=False): acts as a 1-turn shorted secondary
      carrying induced current I_sh ~ |f_mmf_norm| * N_p * I_p.
    """
    mmf_a = abs(f_mmf_norm) * n_p_cell * i_pri_cell_rms_a
    if mmf_a <= 1e-12 or t_sh_m <= 0.0 or w_sh_m <= 0.0:
        return 0.0
    d = t_sh_m / max(delta_m, 1e-9)
    if shield_split:
        if d < 1e-4:
            d_prime = (d ** 3) / 6.0
        elif d > 40.0:
            d_prime = 1.0
        else:
            d_prime = (math.sinh(d) - math.sin(d)) / max(math.cosh(d) + math.cos(d), 1e-30)
        h_0 = mmf_a / max(window_w_m, 1e-6)
        p_area = (2.0 * rho_ohm_m / max(delta_m, 1e-9)) * (h_0 * h_0) * d_prime
        return p_area * (w_sh_m * mlt_m)
    # Closed/shorted shield: 1-turn shorted loop carrying mmf_a
    r_dc_sh = rho_ohm_m * mlt_m / max(w_sh_m * t_sh_m, 1e-12)
    r_ac_sh = r_dc_sh * dowell_fr(d, 0.5)
    return (mmf_a * mmf_a) * r_ac_sh


@dataclass
class WindingLossResult:
    r_dc_pri_ohm: float
    r_ac_pri_ohm: float
    r_dc_sec_ohm: float
    r_ac_sec_ohm: float
    r_ac_total_referred_pri_ohm: float
    r_dc_total_referred_pri_ohm: float
    fr_pri: float
    fr_sec: float
    p_cu_pri_w: float
    p_cu_sec_w: float
    p_cu_total_w: float
    r_via_pri_ohm: float
    r_via_sec_ohm: float
    layer_fr: List[float]
    p_shield_w: float = 0.0


def compute_transformer_winding_loss(
    xfmr: InterleavedPlanarTransformer,
    freq_hz: float,
    i_pri_rms_a: float,
    i_sec_rms_a: Optional[float] = None,
    harmonics: Optional[Sequence[Tuple[float, float]]] = None,
    *,
    excitation: Literal["auto", "load", "magnetizing"] = "auto",
) -> WindingLossResult:
    """Compute Dowell/Ferreira AC resistance & copper loss for an interleaved planar transformer.

    Includes mixed-weight copper, trapezoidal etch-back, ENIG outer-layer finish,
    gapped-core fringing loss, split/shorted Faraday shield eddy-current loss, and vias.

    excitation selects the air-gap fringing regime:
      - "load": balanced transformer load current (secondary MMF cancels primary MMF, so
        only the small magnetizing current drives gap flux). 2D eddy-current FEM gives
        ~1.003-1.008x fringing here, so no gap-fringing multiplier is applied.
      - "magnetizing": magnetizing / open-circuit / inductor (unopposed MMF) excitation,
        where the full gap fringing field crosses the windings (up to ~3x at small
        copper-to-gap clearance).
      - "auto" (default): "magnetizing" when the winding stack has no secondary layers
        (a gapped transformer wired as an inductor, unopposed MMF) or when i_sec_rms_a == 0
        (secondary open); otherwise "load".
    If harmonics is provided as a sequence of (freq_hz, i_pri_harmonic_rms_a) pairs,
    sums |I_h|^2 * R_ac(f_h) over all harmonics (otherwise evaluates at fundamental freq_hz).
    """
    if excitation not in ("auto", "load", "magnetizing"):
        raise ValueError(f"excitation must be 'auto', 'load' or 'magnetizing', got {excitation!r}")
    has_secondary = any(l.role == "S" for l in xfmr.layers)
    if excitation == "auto":
        sec_open = i_sec_rms_a is not None and i_sec_rms_a == 0.0
        apply_gap_fringing = (not has_secondary) or sec_open
    else:
        apply_gap_fringing = excitation == "magnetizing"

    rho = copper_resistivity(xfmr.temp_c)
    delta = skin_depth(freq_hz, xfmr.temp_c)
    df_norm, f0_list, fh_list = _compute_layer_mmf_profile(xfmr)
    zs = xfmr.stackup.layer_z_centers_m()
    z_mid = 0.5 * xfmr.stackup.total_thickness_m
    n_layers_tot = len(xfmr.layers)
    n_p_cell = max(xfmr.turns_per_cell("P"), 1)
    i_pri_cell = i_pri_rms_a if xfmr.primary_cells_in_series else (i_pri_rms_a / max(xfmr.matrix_cells, 1))

    pri_groups_dc: Dict[int, List[float]] = {}
    pri_groups_ac: Dict[int, List[float]] = {}
    sec_groups_dc: Dict[int, List[float]] = {}
    sec_groups_ac: Dict[int, List[float]] = {}
    layer_fr: List[float] = []
    p_shield_cell_w = 0.0

    for idx, lyr in enumerate(xfmr.layers):
        t_cu = xfmr.stackup.layer_thickness_m(idx)
        is_outer = (idx == 0) or (idx == n_layers_tot - 1)
        if lyr.role == "SHIELD":
            w_sh = xfmr.effective_trace_width_m(lyr)
            p_sh = _shield_eddy_loss_cell_w(
                t_sh_m=t_cu,
                w_sh_m=w_sh,
                mlt_m=xfmr.mlt_m,
                window_w_m=xfmr.core.window_w_m,
                rho_ohm_m=rho,
                delta_m=delta,
                f_mmf_norm=f0_list[idx],
                n_p_cell=n_p_cell,
                i_pri_cell_rms_a=i_pri_cell,
                shield_split=lyr.shield_split,
            )
            p_shield_cell_w += p_sh
            layer_fr.append(1.0)
            continue

        w_nom = xfmr.effective_trace_width_m(lyr)
        w_tr = trapezoidal_effective_width_m(w_nom, t_cu, xfmr.stackup.etch_factor)
        eta = min(max((lyr.turns * w_tr) / max(xfmr.core.window_w_m, 1e-6), 0.1), 1.0)
        delta_eff = delta / math.sqrt(eta)
        d_ratio = t_cu / max(delta_eff, 1e-9)

        df = df_norm[idx]
        m_val = (fh_list[idx] / df) if abs(df) > 1e-12 else 1.0
        fr = dowell_fr(d_ratio, m_val)
        if apply_gap_fringing:
            fr *= _gap_fringing_factor(
                xfmr.gap_m,
                xfmr.edge_clearance_m,
                abs(zs[idx] - z_mid),
                delta,
                w_tr,
            )
        if is_outer and xfmr.stackup.surface_finish == "enig":
            fr *= enig_ac_resistance_factor(
                freq_hz=freq_hz,
                t_cu_m=t_cu,
                temp_c=xfmr.temp_c,
                ni_thickness_m=xfmr.stackup.enig_ni_thickness_m,
                ni_mu_r=xfmr.stackup.enig_ni_mu_r,
                ni_rho_ohm_m=xfmr.stackup.enig_ni_rho_ohm_m,
                au_thickness_m=xfmr.stackup.enig_au_thickness_m,
            )
        layer_fr.append(fr)

        r_dc_layer = rho * (lyr.turns * xfmr.mlt_m) / max(w_tr * t_cu, 1e-12)
        r_ac_layer = r_dc_layer * fr

        if lyr.role == "P":
            pri_groups_dc.setdefault(lyr.parallel_group, []).append(r_dc_layer)
            pri_groups_ac.setdefault(lyr.parallel_group, []).append(r_ac_layer)
        else:
            sec_groups_dc.setdefault(lyr.parallel_group, []).append(r_dc_layer)
            sec_groups_ac.setdefault(lyr.parallel_group, []).append(r_ac_layer)

    def _combine_groups(groups: Dict[int, List[float]]) -> float:
        total = 0.0
        for rs in groups.values():
            inv_sum = sum(1.0 / max(r, 1e-12) for r in rs)
            total += 1.0 / inv_sum if inv_sum > 0 else 0.0
        return total

    r_dc_pri_cell = _combine_groups(pri_groups_dc)
    r_ac_pri_cell = _combine_groups(pri_groups_ac)

    has_pos_s = any(l.role == "S" and l.polarity >= 0 for l in xfmr.layers)
    has_neg_s = any(l.role == "S" and l.polarity < 0 for l in xfmr.layers)
    if has_pos_s and has_neg_s:
        pos_dc = {
            g: rs
            for g, rs in sec_groups_dc.items()
            if any(l.role == "S" and l.parallel_group == g and l.polarity >= 0 for l in xfmr.layers)
        }
        pos_ac = {
            g: rs
            for g, rs in sec_groups_ac.items()
            if any(l.role == "S" and l.parallel_group == g and l.polarity >= 0 for l in xfmr.layers)
        }
        r_dc_sec_cell = _combine_groups(pos_dc)
        r_ac_sec_cell = _combine_groups(pos_ac)
    else:
        r_dc_sec_cell = _combine_groups(sec_groups_dc)
        r_ac_sec_cell = _combine_groups(sec_groups_ac)

    from .vias import min_via_pitch_m, transformer_transition_z_spans_m

    pri_spans, sec_spans = transformer_transition_z_spans_m(xfmr)
    v_pitch = min_via_pitch_m(xfmr.stackup)
    n_v_pri = xfmr.stackup.vias_per_transition
    n_v_sec = max(xfmr.stackup.vias_per_transition * 2, 4) if xfmr.stackup.vias_per_transition > 0 else 0

    def _sum_via_r(spans: List[float], n_v: int, f_hz: Optional[float]) -> float:
        if not spans or n_v <= 0:
            return 0.0
        return sum(
            via_array_resistance(
                xfmr.stackup.via_drill_m,
                xfmr.stackup.via_plating_m,
                span,
                n_v,
                xfmr.temp_c,
                freq_hz=f_hz,
                pitch_m=v_pitch,
            )
            for span in spans
        )

    r_via_pri_dc_cell = _sum_via_r(pri_spans, n_v_pri, None)
    r_via_pri_ac_cell = _sum_via_r(pri_spans, n_v_pri, freq_hz)
    r_via_sec_dc_cell = _sum_via_r(sec_spans, n_v_sec, None)
    r_via_sec_ac_cell = _sum_via_r(sec_spans, n_v_sec, freq_hz)

    k_p = xfmr.matrix_cells if xfmr.primary_cells_in_series else (1.0 / xfmr.matrix_cells)
    k_s = (1.0 / xfmr.matrix_cells) if xfmr.secondary_cells_in_parallel else xfmr.matrix_cells

    r_dc_pri = (r_dc_pri_cell + r_via_pri_dc_cell) * k_p
    r_ac_pri = (r_ac_pri_cell + r_via_pri_ac_cell) * k_p
    r_dc_sec = (r_dc_sec_cell + r_via_sec_dc_cell) * k_s
    r_ac_sec = (r_ac_sec_cell + r_via_sec_ac_cell) * k_s

    n_ratio = xfmr.turns_ratio
    r_dc_tot_ref_pri = r_dc_pri + (n_ratio ** 2) * r_dc_sec
    r_ac_tot_ref_pri = r_ac_pri + (n_ratio ** 2) * r_ac_sec

    if harmonics:
        p_pri = 0.0
        p_sec = 0.0
        p_shield = 0.0
        for f_h, i_p_h in harmonics:
            sub = compute_transformer_winding_loss(
                xfmr, f_h, i_p_h, i_sec_rms_a=i_sec_rms_a, harmonics=None, excitation=excitation
            )
            p_pri += (i_p_h ** 2) * sub.r_ac_pri_ohm
            p_sec += ((i_p_h * n_ratio) ** 2) * sub.r_ac_sec_ohm
            p_shield += sub.p_shield_w
    else:
        p_pri = (i_pri_rms_a ** 2) * r_ac_pri
        if i_sec_rms_a is not None:
            if has_pos_s and has_neg_s:
                p_sec = 2.0 * (i_sec_rms_a ** 2) * r_ac_sec
            else:
                p_sec = (i_sec_rms_a ** 2) * r_ac_sec
        else:
            p_sec = ((i_pri_rms_a * n_ratio) ** 2) * r_ac_sec
        p_shield = p_shield_cell_w * xfmr.matrix_cells

    return WindingLossResult(
        r_dc_pri_ohm=r_dc_pri,
        r_ac_pri_ohm=r_ac_pri,
        r_dc_sec_ohm=r_dc_sec,
        r_ac_sec_ohm=r_ac_sec,
        r_ac_total_referred_pri_ohm=r_ac_tot_ref_pri,
        r_dc_total_referred_pri_ohm=r_dc_tot_ref_pri,
        fr_pri=r_ac_pri / max(r_dc_pri, 1e-12),
        fr_sec=r_ac_sec / max(r_dc_sec, 1e-12),
        p_cu_pri_w=p_pri,
        p_cu_sec_w=p_sec,
        p_cu_total_w=p_pri + p_sec + p_shield,
        r_via_pri_ohm=r_via_pri_ac_cell * k_p,
        r_via_sec_ohm=r_via_sec_ac_cell * k_s,
        layer_fr=layer_fr,
        p_shield_w=p_shield,
    )


def compute_spiral_ac_resistance(
    spiral: PlanarSpiralInductor,
    freq_hz: float,
) -> Tuple[float, float, float]:
    """Return (R_dc [Ohm], R_ac(f) [Ohm], F_R) for a multi-layer planar spiral inductor.

    Accurately models per-layer mixed copper weights, asymmetric dielectric spacings,
    both tangential (B_parallel across thickness) and normal (B_perp across trace width)
    multi-layer proximity loss, trapezoidal etch-back, and outer-layer ENIG finish.
    """
    rho = copper_resistivity(spiral.temp_c)
    w_nom = spiral.trace_width_m
    len_layer = spiral.total_length_per_layer_m()
    n_layers = spiral.stackup.num_layers
    zs = spiral.stackup.layer_z_centers_m()
    delta = skin_depth(freq_hz, spiral.temp_c)

    from .vias import min_via_pitch_m

    v_pitch = min_via_pitch_m(spiral.stackup)
    n_v = max(spiral.stackup.vias_per_transition, 0)
    r_via_dc = 0.0
    r_via_ac = 0.0
    if n_layers > 1 and n_v > 0:
        if spiral.layers_in_series:
            via_spans = [spiral.stackup.dielectric_between_m(i) for i in range(n_layers - 1)]
        else:
            via_spans = [spiral.stackup.total_thickness_m, spiral.stackup.total_thickness_m]
        for span in via_spans:
            r_via_dc += via_array_resistance(
                spiral.stackup.via_drill_m,
                spiral.stackup.via_plating_m,
                span,
                n_v,
                spiral.temp_c,
                freq_hz=None,
                pitch_m=v_pitch,
            )
            r_via_ac += via_array_resistance(
                spiral.stackup.via_drill_m,
                spiral.stackup.via_plating_m,
                span,
                n_v,
                spiral.temp_c,
                freq_hz=freq_hz,
                pitch_m=v_pitch,
            )

    eta_lat = w_nom / max(spiral.pitch_m, 1e-6)
    r_dc_layers: List[float] = []
    r_ac_layers: List[float] = []

    for li in range(n_layers):
        t_cu = spiral.stackup.layer_thickness_m(li)
        w_eff = trapezoidal_effective_width_m(w_nom, t_cu, spiral.stackup.etch_factor)
        r_dc_li = rho * len_layer / max(w_eff * t_cu, 1e-12)
        r_dc_layers.append(r_dc_li)

        d_h = t_cu / max(delta, 1e-9)
        d_w = w_eff / max(delta, 1e-9)
        fr_skin = spiral_trace_skin_factor(d_h)
        if d_h <= 1e-4:
            d_term_h = 0.0
        elif d_h > 40.0:
            d_term_h = 1.0
        else:
            d_term_h = (math.sinh(d_h) - math.sin(d_h)) / max(math.cosh(d_h) + math.cos(d_h), 1e-30)

        # Lateral (coplanar) & stacked-layer B_perp proximity across trace width w_eff:
        # Width-weighted normal-field skin parameter (w/delta)^0.75 * (t/delta)^0.25 captures
        # lateral edge crowding in wide thin strips (w/delta > 30) and multi-layer VHF coils (2-10 MHz),
        # while preserving exact O(f^2) -> 0 DC limit and monotonic VHF growth.
        xi_perp = (max(d_w, 0.0) ** 0.75) * (max(d_h, 0.0) ** 0.25)
        k_perp = (xi_perp ** 4) / (10.0 + 2.20 * (xi_perp ** 3.22))

        prox_lat = 0.16 * (eta_lat ** 2) * k_perp + 0.06 * (eta_lat ** 2) * min(d_w / 6.0, 1.2) * d_h * d_term_h

        # Multi-layer z-coupled proximity (both B_parallel across t_cu and B_perp across w_eff)
        prox_layer = 0.0
        if n_layers > 1:
            z_coupling_sum = sum(
                math.exp(-abs(zs[li] - zs[lj]) / max(2.5 * spiral.pitch_m, 1e-4))
                for lj in range(n_layers)
                if lj != li
            )
            # Stacked solenoid B_perp grows ~ z_coupling_sum^0.72 across 2..20 layers
            n_eff_perp = z_coupling_sum ** 0.72
            prox_layer = (
                0.36 * z_coupling_sum * d_h * d_term_h
                + 0.21 * eta_lat * n_eff_perp * k_perp
            )

        fr_li = max(1.0, fr_skin + prox_lat + prox_layer)
        is_outer = (li == 0) or (li == n_layers - 1)
        if is_outer and spiral.stackup.surface_finish == "enig":
            fr_li *= enig_ac_resistance_factor(
                freq_hz=freq_hz,
                t_cu_m=t_cu,
                temp_c=spiral.temp_c,
                ni_thickness_m=spiral.stackup.enig_ni_thickness_m,
                ni_mu_r=spiral.stackup.enig_ni_mu_r,
                ni_rho_ohm_m=spiral.stackup.enig_ni_rho_ohm_m,
                au_thickness_m=spiral.stackup.enig_au_thickness_m,
            )
        r_ac_layers.append(r_dc_li * fr_li)

    if spiral.layers_in_series:
        r_dc = sum(r_dc_layers) + r_via_dc
        r_ac = sum(r_ac_layers) + r_via_ac
    else:
        inv_dc = sum(1.0 / max(r, 1e-12) for r in r_dc_layers)
        inv_ac = sum(1.0 / max(r, 1e-12) for r in r_ac_layers)
        r_dc = (1.0 / inv_dc if inv_dc > 0 else 0.0) + r_via_dc
        r_ac = (1.0 / inv_ac if inv_ac > 0 else 0.0) + r_via_ac

    if spiral.ground_plane_distance_m is not None and spiral.ground_plane_distance_m > 0.0 and freq_hz > 0.0:
        r_ac += _spiral_ground_plane_eddy_resistance(spiral, freq_hz, len_layer, r_dc_layers[-1])

    return r_dc, r_ac, r_ac / max(r_dc, 1e-12)


def _spiral_ground_plane_eddy_resistance(
    spiral: PlanarSpiralInductor,
    freq_hz: float,
    len_layer: float,
    r_dc_bottom_layer: float,
) -> float:
    """Analytical image-plane eddy-current sheet loss plus bottom-face current crowding [Ohm].

    Combines:
    1. Induced return-current sheet loss in the finite-thickness ground plane (exact 1D surface
       resistance R_s(t_pl / delta_pl) gated by the plane magnetic-diffusion factor alpha_eddy(f)).
    2. Image-field single-sided current crowding on the spiral layer facing the ground plane
       (transition from symmetric double-sided skin conduction to single-sided conduction).
    Vanishes identically as freq_hz -> 0 (exact DC limit) and increases monotonically with freq_hz.
    """
    h = spiral.ground_plane_distance_m
    if h is None or h <= 0.0 or freq_hz <= 0.0:
        return 0.0

    from .inductance import compute_spiral_image_mutual_inductance, compute_spiral_inductance_greenhouse

    l_eff, _ = compute_spiral_inductance_greenhouse(spiral)
    m_img = compute_spiral_image_mutual_inductance(spiral)
    l_free = l_eff + m_img
    if l_free <= 1e-18 or m_img <= 0.0:
        return 0.0
    k_img = min(max(m_img / l_free, 0.0), 1.0)

    sigma_pl = spiral.ground_plane_sigma
    t_pl = spiral.ground_plane_thickness_m
    delta_pl = 1.0 / math.sqrt(math.pi * freq_hz * MU_0 * sigma_pl)
    x_pl = t_pl / max(delta_pl, 1e-12)
    if x_pl < 1e-3:
        rs_pl = 1.0 / (sigma_pl * t_pl)
    elif x_pl > 20.0:
        rs_pl = 1.0 / (sigma_pl * delta_pl)
    else:
        rs_pl = (1.0 / (sigma_pl * delta_pl)) * (
            (math.sinh(2.0 * x_pl) + math.sin(2.0 * x_pl))
            / max(math.cosh(2.0 * x_pl) - math.cos(2.0 * x_pl), 1e-30)
        )

    # Plane magnetic diffusion cutoff: eddy currents vanish at DC and saturate for omega >> omega_c
    omega = 2.0 * math.pi * freq_hz
    omega_c = 2.0 / max(MU_0 * sigma_pl * t_pl * h, 1e-24)
    u = omega / omega_c
    alpha_eddy = (u * u) / (1.0 + u * u)

    # Effective image strip width per turn: merges to pitch_m when adjacent turns overlap (p < w + 2h)
    w_img_eff = min(spiral.pitch_m, spiral.trace_width_m + 2.0 * h)
    r_plane_sheet = alpha_eddy * (k_img ** 2) * rs_pl * (len_layer / max(w_img_eff, 1e-9))

    # Image-field single-sided crowding on the bottom spiral layer facing the ground plane
    t_bot = spiral.stackup.layer_thickness_m(spiral.stackup.num_layers - 1)
    delta_cu = skin_depth(freq_hz, spiral.temp_c)
    d_h = t_bot / max(delta_cu, 1e-12)
    if d_h < 1e-3:
        delta_fr_crowd = 0.0
    elif d_h > 20.0:
        delta_fr_crowd = 0.5 * d_h
    else:
        f_1side = d_h * (math.sinh(2.0 * d_h) + math.sin(2.0 * d_h)) / max(math.cosh(2.0 * d_h) - math.cos(2.0 * d_h), 1e-30)
        f_2side = 0.5 * d_h * (math.sinh(d_h) + math.sin(d_h)) / max(math.cosh(d_h) - math.cos(d_h), 1e-30)
        delta_fr_crowd = max(f_1side - f_2side, 0.0)
    r_image_crowd = alpha_eddy * (k_img ** 2) * r_dc_bottom_layer * delta_fr_crowd

    return r_plane_sheet + r_image_crowd


# ---------------------------------------------------------------------------
# Fast-edge GaN waveform Fourier harmonic AC loss
# ---------------------------------------------------------------------------

def waveform_harmonics(
    waveform: Literal["trapezoidal", "square", "triangular"],
    freq_hz: float,
    i_pkpk_a: float,
    duty_cycle: float = 0.5,
    rise_time_s: float = 2.0e-9,
    max_harmonic: Optional[int] = None,
) -> List[Tuple[float, float]]:
    """Return analytical Fourier AC harmonics [(n * freq_hz, I_n_rms_a), ...] for fast-edge GaN waveforms.

    - 'trapezoidal' / 'square': bipolar/unipolar pulse of peak-to-peak swing i_pkpk_a,
      duty cycle D, and finite edge rise/fall time rise_time_s (exact sinc roll-off at ~0.35/t_r).
    - 'triangular': buck/boost inductor ripple of peak-to-peak i_pkpk_a and duty cycle D.
    Automatically picks max_harmonic >= 50 and covering >= 0.35 / rise_time_s when None.
    """
    if freq_hz <= 0.0 or i_pkpk_a <= 0.0:
        return []
    d = min(max(float(duty_cycle), 0.01), 0.99)
    tr = max(float(rise_time_s), 0.0)
    if max_harmonic is None:
        if tr > 0.0 and waveform in ("trapezoidal", "square"):
            n_edge = int(math.ceil(1.0 / max(freq_hz * tr, 1e-4)))
            max_harmonic = max(50, min(200, n_edge))
        else:
            max_harmonic = 50

    out: List[Tuple[float, float]] = []
    for n in range(1, int(max_harmonic) + 1):
        f_n = n * freq_hz
        s_d = math.sin(math.pi * n * d)
        if abs(s_d) < 1e-12:
            continue
        if waveform in ("trapezoidal", "square"):
            # Amplitude of pulse swing is i_pkpk_a; exact Fourier RMS of n-th harmonic:
            # I_n_rms = (sqrt(2) * i_pkpk_a / (pi * n)) * |sin(pi*n*D)| * |sinc(n * f * t_r)|
            x_r = math.pi * n * freq_hz * tr
            sinc_r = (math.sin(x_r) / x_r) if x_r > 1e-9 else 1.0
            i_n_rms = (math.sqrt(2.0) * i_pkpk_a / (math.pi * n)) * abs(s_d) * abs(sinc_r)
        elif waveform == "triangular":
            i_n_rms = (i_pkpk_a / (math.sqrt(2.0) * (math.pi ** 2) * (n ** 2) * d * (1.0 - d))) * abs(s_d)
        else:
            raise ValueError(f"Unsupported waveform={waveform!r}")
        if i_n_rms > 0.0:
            out.append((f_n, i_n_rms))
    return out


@dataclass
class HarmonicLossResult:
    p_dc_w: float
    p_fundamental_only_w: float
    p_harmonic_total_w: float
    harmonic_loss_factor: float    # p_harmonic_total_w / p_fundamental_only_w (AC portion or total)
    i_ac_rms_a: float
    r_ac_eff_ohm: float
    n_harmonics: int
    harmonic_losses_w: List[Tuple[float, float, float]] = field(default_factory=list)  # (f_hz, I_n_rms, P_n_w)


def compute_spiral_harmonic_loss(
    spiral: PlanarSpiralInductor,
    freq_hz: float,
    harmonics: Sequence[Tuple[float, float]],
    i_dc_a: float = 0.0,
) -> HarmonicLossResult:
    """Compute exact Fourier harmonic copper loss P = I_dc^2 * R_dc + sum_n I_n^2 * R_ac(f_n)
    for a planar spiral inductor excited by a fast-edge GaN switching current waveform."""
    r_dc, r_ac_f1, _ = compute_spiral_ac_resistance(spiral, freq_hz)
    p_dc = (i_dc_a ** 2) * r_dc

    i_ac_sq = sum(i_h * i_h for _, i_h in harmonics)
    i_ac_rms = math.sqrt(max(i_ac_sq, 0.0))
    p_fund_only = p_dc + i_ac_sq * r_ac_f1

    p_ac_harm = 0.0
    breakdown: List[Tuple[float, float, float]] = []
    for f_h, i_h in harmonics:
        _, r_h, _ = compute_spiral_ac_resistance(spiral, f_h)
        p_h = (i_h ** 2) * r_h
        p_ac_harm += p_h
        breakdown.append((f_h, i_h, p_h))

    p_tot = p_dc + p_ac_harm
    r_ac_eff = (p_ac_harm / i_ac_sq) if i_ac_sq > 1e-24 else r_ac_f1
    hlf = (p_tot / p_fund_only) if p_fund_only > 1e-24 else 1.0
    return HarmonicLossResult(
        p_dc_w=p_dc,
        p_fundamental_only_w=p_fund_only,
        p_harmonic_total_w=p_tot,
        harmonic_loss_factor=hlf,
        i_ac_rms_a=i_ac_rms,
        r_ac_eff_ohm=r_ac_eff,
        n_harmonics=len(harmonics),
        harmonic_losses_w=breakdown,
    )
