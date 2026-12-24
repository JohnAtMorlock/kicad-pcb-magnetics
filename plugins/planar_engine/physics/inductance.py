"""Inductance models: magnetizing L_m (with gap fringing), interleaved leakage L_lk, and air-core spirals."""

from __future__ import annotations

import math
from typing import Tuple

from ..models.geometry import InterleavedPlanarTransformer, PlanarSpiralInductor
from .winding_loss import _compute_layer_mmf_profile

MU_0 = 4.0 * math.pi * 1e-7


def gap_fringing_factor(gap_m: float, ae_m2: float, window_h_m: float) -> float:
    """McLyman / Partridge air-gap fringing factor F_f (>= 1.0)."""
    if gap_m <= 1e-9 or ae_m2 <= 0.0:
        return 1.0
    g_h = max(window_h_m, 2.0 * gap_m)
    return 1.0 + (gap_m / math.sqrt(ae_m2)) * math.log(max(2.0 * g_h / gap_m, 1.0))


def compute_magnetizing_inductance(xfmr: InterleavedPlanarTransformer) -> float:
    """Compute primary-referred magnetizing inductance L_m [H] with air-gap fringing."""
    if xfmr.core.is_air or xfmr.material.is_air:
        return 0.0
    r_core = xfmr.core.le_m / (MU_0 * xfmr.material.mu_i * xfmr.core.ae_m2)
    if xfmr.gap_m > 0.0:
        ff = gap_fringing_factor(xfmr.gap_m, xfmr.core.ae_m2, xfmr.core.window_h_m)
        r_gap = xfmr.gap_m / (MU_0 * xfmr.core.ae_m2 * ff)
    else:
        r_gap = 0.0
    n_p_cell = xfmr.turns_per_cell("P")
    l_m_cell = (n_p_cell ** 2) / (r_core + r_gap)
    if xfmr.primary_cells_in_series:
        return l_m_cell * xfmr.matrix_cells
    return l_m_cell / xfmr.matrix_cells


def compute_leakage_inductance(xfmr: InterleavedPlanarTransformer) -> float:
    """Compute primary-referred leakage inductance L_lk [H] via 1D MMF energy integration."""
    df_norm, f0_list, fh_list = _compute_layer_mmf_profile(xfmr)
    bw = max(xfmr.core.window_w_m, 1e-6)
    mlt = xfmr.mlt_m
    n_p_cell = xfmr.turns_per_cell("P")

    energy_int = 0.0
    n_layers = len(xfmr.layers)
    for idx in range(n_layers):
        t_cu = xfmr.stackup.layer_thickness_m(idx)
        f0 = f0_list[idx]
        fh = fh_list[idx]
        energy_int += (t_cu / 3.0) * (f0 * f0 + f0 * fh + fh * fh)
        if idx < n_layers - 1:
            energy_int += xfmr.stackup.dielectric_between_m(idx) * (fh * fh)

    l_lk_cell = MU_0 * (n_p_cell ** 2) * (mlt / bw) * energy_int
    if xfmr.primary_cells_in_series:
        return l_lk_cell * xfmr.matrix_cells
    return l_lk_cell / xfmr.matrix_cells


def compute_spiral_image_mutual_inductance(spiral: PlanarSpiralInductor) -> float:
    """Compute coaxial image-coil mutual inductance M_img [H] for a spiral over a ground plane.

    Returns 0.0 when spiral.ground_plane_distance_m is None or non-positive.
    """
    h_plane = spiral.ground_plane_distance_m
    if h_plane is None or h_plane <= 0.0:
        return 0.0
    from .mutual_inductance import coil_pair_mutual_inductance

    dz_mm = -2.0 * h_plane * 1e3
    return float(coil_pair_mutual_inductance(spiral, (0.0, 0.0, 0.0), spiral, (0.0, 0.0, dz_mm)))


def compute_spiral_inductance_wheeler(spiral: PlanarSpiralInductor) -> float:
    """Modified Wheeler formula (Mohan et al., IEEE JSSC 1999) for planar spiral inductance [H].

    For non-square rectangular spirals (outer_diameter_m != effective_outer_height_m), uses the
    generalized power-mean effective outer diameter (p = -0.162; Papadopoulos & Antonopoulos,
    arXiv:2507.16982) so square spirals are unchanged while rectangular aspect ratios stay <1.5% MAE.
    When spiral.ground_plane_distance_m is set, subtracts the coaxial image mutual inductance.
    """
    n = spiral.turns_per_layer
    d_x = spiral.outer_diameter_m
    d_y = spiral.effective_outer_height_m
    if spiral.shape == "rectangular" and abs(d_x - d_y) > 1e-12:
        p_norm = -0.162
        d_out_eff = (0.5 * (d_x ** p_norm + d_y ** p_norm)) ** (1.0 / p_norm)
        winding_span = 2.0 * (n * spiral.trace_width_m + (n - 1) * spiral.trace_spacing_m)
        d_in_eff = max(d_out_eff - winding_span, 1e-9)
        d_avg = 0.5 * (d_out_eff + d_in_eff)
        rho = (d_out_eff - d_in_eff) / (d_out_eff + d_in_eff)
    else:
        d_avg = spiral.avg_diameter_m
        rho = spiral.fill_ratio
    if spiral.shape == "circular":
        # Mohan et al. (IEEE JSSC 1999) Current Sheet expression for circular planar spirals
        c1, c2, c3, c4 = 1.00, 2.46, 0.00, 0.20
        l_single = 0.5 * MU_0 * (n ** 2) * d_avg * c1 * (math.log(c2 / max(rho, 1e-4)) + c3 * rho + c4 * rho * rho)
    else:
        coeffs = {
            "rectangular": (2.34, 2.75),
            "octagonal": (2.25, 3.55),
        }
        k1, k2 = coeffs[spiral.shape]
        l_single = k1 * MU_0 * (n ** 2) * d_avg / (1.0 + k2 * rho)

    n_layers = spiral.stackup.num_layers
    if n_layers == 1:
        l_free = l_single
    else:
        zs = spiral.stackup.layer_z_centers_m()
        l_total = 0.0
        for i in range(n_layers):
            for j in range(n_layers):
                if i == j:
                    l_total += l_single
                else:
                    sep = abs(zs[i] - zs[j])
                    k_ij = math.exp(-3.2 * sep / max(d_avg, 1e-4))
                    l_total += k_ij * l_single
        l_free = l_total if spiral.layers_in_series else (l_total / (n_layers ** 2))

    if spiral.ground_plane_distance_m is not None and spiral.ground_plane_distance_m > 0.0:
        m_img = compute_spiral_image_mutual_inductance(spiral)
        return max(l_free - m_img, 0.0)
    return l_free


def _segment_self_inductance(length_m: float, w_m: float, t_m: float) -> float:
    """Exact Rosa / Greenhouse self-inductance of a straight rectangular bar [H]."""
    if length_m <= 1e-9:
        return 0.0
    return (MU_0 / (2.0 * math.pi)) * length_m * (
        math.log(2.0 * length_m / max(w_m + t_m, 1e-9)) + 0.5 + 0.2235 * (w_m + t_m) / length_m
    )


def _parallel_filament_mutual(l1: float, l2: float, d: float, offset: float) -> float:
    """Exact Neumann mutual inductance between two parallel collinear/offset segments [H]."""
    if d <= 1e-9:
        d = 1e-9

    def _f(u: float) -> float:
        r = math.hypot(u, d)
        return u * math.asinh(u / d) - r

    a = offset
    b = offset + l2
    val = _f(b) - _f(b - l1) - _f(a) + _f(a - l1)
    return (MU_0 / (4.0 * math.pi)) * val


def compute_spiral_inductance_greenhouse(spiral: PlanarSpiralInductor) -> Tuple[float, float]:
    """Exact Greenhouse partial-inductance sum on the 2D/3D centerline segments [H].

    Returns (L_total_H, coupling_k_between_layer0_and_layer1).
    """
    zs = spiral.stackup.layer_z_centers_m()
    t_cu = spiral.stackup.layer_thickness_m(0)
    w = spiral.trace_width_m
    n_layers = spiral.stackup.num_layers

    layer_segs = []
    for li in range(n_layers):
        segs_2d = spiral.centerline_segments_2d(li)
        z = zs[li]
        items = []
        for (x0, y0), (x1, y1) in segs_2d:
            dx, dy = x1 - x0, y1 - y0
            ln = math.hypot(dx, dy)
            if ln > 1e-9:
                items.append((x0, y0, x1, y1, z, dx / ln, dy / ln, ln))
        layer_segs.append(items)

    def _pair_m(s1, s2) -> float:
        x0, y0, x1, y1, z1, ux1, uy1, l1 = s1
        a0, b0, a1, b1, z2, ux2, uy2, l2 = s2
        dot = ux1 * ux2 + uy1 * uy2
        if abs(dot) < 1e-6:
            return 0.0
        if abs(abs(dot) - 1.0) < 1e-6:
            sign = 1.0 if dot > 0 else -1.0
            if sign < 0:
                a0, b0, a1, b1 = a1, b1, a0, b0
            rx, ry = a0 - x0, b0 - y0
            offset = rx * ux1 + ry * uy1
            perp_xy = abs(rx * (-uy1) + ry * ux1)
            d = math.hypot(perp_xy, z2 - z1)
            if abs(z2 - z1) < 1e-9 and d < 5.0 * w:
                d = max(d, 0.2235 * (w + t_cu))
            return sign * _parallel_filament_mutual(l1, l2, d, offset)
        n_sub = 4
        acc = 0.0
        for i in range(n_sub):
            t1 = (i + 0.5) / n_sub
            px1, py1 = x0 + t1 * (x1 - x0), y0 + t1 * (y1 - y0)
            for j in range(n_sub):
                t2 = (j + 0.5) / n_sub
                px2, py2 = a0 + t2 * (a1 - a0), b0 + t2 * (b1 - b0)
                dist = math.sqrt((px1 - px2) ** 2 + (py1 - py2) ** 2 + (z1 - z2) ** 2 + (0.2235 * (w + t_cu)) ** 2)
                acc += dot / dist
        return (MU_0 / (4.0 * math.pi)) * (l1 / n_sub) * (l2 / n_sub) * acc

    l_mat = [[0.0] * n_layers for _ in range(n_layers)]
    for i in range(n_layers):
        segs_i = layer_segs[i]
        val = 0.0
        for a_idx, s1 in enumerate(segs_i):
            val += _segment_self_inductance(s1[7], w, t_cu)
            for b_idx in range(a_idx + 1, len(segs_i)):
                val += 2.0 * _pair_m(s1, segs_i[b_idx])
        l_mat[i][i] = val
        for j in range(i + 1, n_layers):
            m_ij = 0.0
            for s1 in segs_i:
                for s2 in layer_segs[j]:
                    m_ij += _pair_m(s1, s2)
            l_mat[i][j] = m_ij
            l_mat[j][i] = m_ij

    if spiral.layers_in_series:
        l_total = sum(l_mat[i][j] for i in range(n_layers) for j in range(n_layers))
    else:
        l_total = l_mat[0][0] / n_layers

    k01 = 0.0
    if n_layers >= 2 and l_mat[0][0] > 0 and l_mat[1][1] > 0:
        k01 = l_mat[0][1] / math.sqrt(l_mat[0][0] * l_mat[1][1])

    if spiral.core and not spiral.core.is_air and spiral.material and not spiral.material.is_air:
        mu_eff = spiral.material.mu_i / (1.0 + spiral.material.mu_i * (spiral.gap_m / max(spiral.core.le_m, 1e-4)))
        l_total *= max(1.0, 0.5 * (1.0 + mu_eff))

    if spiral.ground_plane_distance_m is not None and spiral.ground_plane_distance_m > 0.0:
        m_img = compute_spiral_image_mutual_inductance(spiral)
        l_total = max(l_total - m_img, 0.0)

    return l_total, k01
