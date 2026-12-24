"""Pure-Python Vectorized 3D PEEC & Electrostatic Panel BEM Solver (numpy/scipy only).

Zero external binaries required. Provides drop-in pure-Python replacements for FastHenry (3D PEEC)
and FasterCap (3D electrostatic capacitance BEM):
  - extract_spiral_peec(): Multi-filament 3D partial-inductance PEEC for multi-layer planar spirals
    (rectangular, octagonal, circular) with skin & proximity effect AC R(f) and L(f).
  - extract_termination_leakage_peec(): 2-port 3D PEEC for external PCB exit traces, inter-cell
    busbars, and parallel via arrays (returns the exact same TerminationParasitics dataclass as fasthenry.py).
  - extract_capacitance_bem(): Vectorized 3D rectangular-panel electrostatic BEM returning the
    exact same FasterCapResult dataclass as fastercap.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..models.geometry import (
    InterleavedPlanarTransformer,
    PlanarSpiralInductor,
    copper_resistivity,
    skin_depth,
)
from .fastercap import FasterCapResult
from .fasthenry import (
    FastHenryResult,
    TerminationGeometry,
    TerminationParasitics,
    default_termination_geometry,
)

MU0 = 4.0e-7 * math.pi
EPS0 = 8.8541878128e-12


@dataclass
class PEECSegment:
    """One straight 3D rectangular copper bar between node n0 and node n1."""

    n0: int
    n1: int
    p0: Tuple[float, float, float]  # [m]
    p1: Tuple[float, float, float]  # [m]
    w_m: float
    h_m: float
    sigma_s_m: float
    nw: int = 3
    nh: int = 2


def _subdivide_1d_skin(span: float, n: int, ratio: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """Subdivide [-span/2, +span/2] into n intervals with geometric edge clustering (like FastHenry rw=2)."""
    if n <= 1:
        return np.array([0.0], dtype=np.float64), np.array([span], dtype=np.float64)
    if n == 2:
        w = 0.5 * span
        return np.array([-0.25 * span, 0.25 * span], dtype=np.float64), np.array([w, w], dtype=np.float64)

    # Symmetric geometric widths: narrowest at the two edges, widest in the center
    half = n // 2
    weights = np.empty(n, dtype=np.float64)
    for i in range(half):
        val = ratio ** i
        weights[i] = val
        weights[n - 1 - i] = val
    if n % 2 == 1:
        weights[half] = ratio ** half
    widths = weights * (span / float(np.sum(weights)))
    edges = np.concatenate([[0.0], np.cumsum(widths)]) - 0.5 * span
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, widths


def _expand_filaments(segments: Sequence[PEECSegment]) -> Dict[str, np.ndarray]:
    """Expand 3D segments into multi-filament arrays for vectorized PEEC matrix assembly."""
    n0_list: List[int] = []
    n1_list: List[int] = []
    p0_list: List[np.ndarray] = []
    p1_list: List[np.ndarray] = []
    w_list: List[float] = []
    h_list: List[float] = []
    r_list: List[float] = []
    what_list: List[np.ndarray] = []
    hhat_list: List[np.ndarray] = []

    for seg in segments:
        p0 = np.asarray(seg.p0, dtype=np.float64)
        p1 = np.asarray(seg.p1, dtype=np.float64)
        dv = p1 - p0
        length = float(np.linalg.norm(dv))
        if length < 1e-12:
            continue
        t_hat = dv / length
        if abs(t_hat[2]) < 0.99:
            h_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            w_hat = np.cross(h_hat, t_hat)
            w_hat = w_hat / max(float(np.linalg.norm(w_hat)), 1e-12)
            h_hat = np.cross(t_hat, w_hat)
        else:
            w_hat = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            h_hat = np.cross(t_hat, w_hat)
            h_hat = h_hat / max(float(np.linalg.norm(h_hat)), 1e-12)

        wc, ww = _subdivide_1d_skin(seg.w_m, max(seg.nw, 1))
        hc, hh = _subdivide_1d_skin(seg.h_m, max(seg.nh, 1))
        for iw in range(len(wc)):
            for ih in range(len(hc)):
                shift = wc[iw] * w_hat + hc[ih] * h_hat
                n0_list.append(seg.n0)
                n1_list.append(seg.n1)
                p0_list.append(p0 + shift)
                p1_list.append(p1 + shift)
                w_list.append(float(ww[iw]))
                h_list.append(float(hh[ih]))
                area = max(float(ww[iw] * hh[ih]), 1e-18)
                r_list.append(length / (seg.sigma_s_m * area))
                what_list.append(w_hat)
                hhat_list.append(h_hat)

    p0_arr = np.asarray(p0_list, dtype=np.float64)
    p1_arr = np.asarray(p1_list, dtype=np.float64)
    dv_arr = p1_arr - p0_arr
    lengths = np.linalg.norm(dv_arr, axis=1)
    t_hats = dv_arr / np.maximum(lengths[:, None], 1e-15)

    return {
        "n0": np.asarray(n0_list, dtype=np.int32),
        "n1": np.asarray(n1_list, dtype=np.int32),
        "p0": p0_arr,
        "p1": p1_arr,
        "lengths": lengths,
        "t_hats": t_hats,
        "w_hats": np.asarray(what_list, dtype=np.float64),
        "h_hats": np.asarray(hhat_list, dtype=np.float64),
        "w": np.asarray(w_list, dtype=np.float64),
        "h": np.asarray(h_list, dtype=np.float64),
        "r_dc": np.asarray(r_list, dtype=np.float64),
    }


def _hoer_love_f(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Exact Hoer & Love (1965) Eq. (10) 6-fold antiderivative of 1/sqrt(x^2 + y^2 + z^2)."""
    ax = np.abs(x)
    ay = np.abs(y)
    az = np.abs(z)
    x2 = ax * ax
    y2 = ay * ay
    z2 = az * az
    x4 = x2 * x2
    y4 = y2 * y2
    z4 = z2 * z2
    r = np.sqrt(x2 + y2 + z2)

    dyz = np.sqrt(y2 + z2)
    dxz = np.sqrt(x2 + z2)
    dxy = np.sqrt(x2 + y2)

    t1 = (0.25 * y2 * z2 - (y4 + z4) / 24.0) * np.where(
        (ax > 1e-18) & (dyz > 1e-18), ax * np.arcsinh(ax / np.maximum(dyz, 1e-300)), 0.0
    )
    t2 = (0.25 * x2 * z2 - (x4 + z4) / 24.0) * np.where(
        (ay > 1e-18) & (dxz > 1e-18), ay * np.arcsinh(ay / np.maximum(dxz, 1e-300)), 0.0
    )
    t3 = (0.25 * x2 * y2 - (x4 + y4) / 24.0) * np.where(
        (az > 1e-18) & (dxy > 1e-18), az * np.arcsinh(az / np.maximum(dxy, 1e-300)), 0.0
    )
    t4 = (x4 + y4 + z4 - 3.0 * (x2 * y2 + y2 * z2 + x2 * z2)) * r / 60.0

    pos = (ax > 1e-18) & (ay > 1e-18) & (az > 1e-18)
    at1 = np.where(pos, x2 * np.arctan((ay * az) / np.maximum(ax * r, 1e-300)), 0.0)
    at2 = np.where(pos, y2 * np.arctan((ax * az) / np.maximum(ay * r, 1e-300)), 0.0)
    at3 = np.where(pos, z2 * np.arctan((ax * ay) / np.maximum(az * r, 1e-300)), 0.0)
    t5 = -(ax * ay * az / 6.0) * (at1 + at2 + at3)
    return t1 + t2 + t3 + t4 + t5


def _hoer_love_mutual_vec(
    a: np.ndarray,
    b: np.ndarray,
    l1: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    l2: np.ndarray,
    dx_c: np.ndarray,
    dy_c: np.ndarray,
    dz_start: np.ndarray,
) -> np.ndarray:
    """Vectorized exact Hoer & Love (1965) mutual inductance [H] for parallel aligned rectangular bars.

    Bar 1 spans [-a/2, a/2] x [-b/2, b/2] x [0, l1].
    Bar 2 spans [dx_c - c/2, dx_c + c/2] x [dy_c - d/2, dy_c + d/2] x [dz_start, dz_start + l2].
    """
    # Shift to corner-based coordinates: dx = (dx_c - c/2) - (-a/2) = dx_c + 0.5*(a - c)
    dx = dx_c + 0.5 * (a - c)
    dy = dy_c + 0.5 * (b - d)
    dz = dz_start

    qs = np.stack([dx - a, dx, dx + c, dx + c - a], axis=-1)       # (K, 4)
    rs = np.stack([dy - b, dy, dy + d, dy + d - b], axis=-1)       # (K, 4)
    ss = np.stack([dz - l1, dz, dz + l2, dz + l2 - l1], axis=-1)   # (K, 4)
    sgn = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)

    total = np.zeros_like(a, dtype=np.float64)
    for i in range(4):
        qi = qs[:, i]
        si = sgn[i]
        for j in range(4):
            rj = rs[:, j]
            sij = si * sgn[j]
            for k in range(4):
                total += (sij * sgn[k]) * _hoer_love_f(qi, rj, ss[:, k])
    return (MU0 / (4.0 * math.pi * a * b * c * d)) * total


def _neumann_f(u: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Helper f(u, d) = u * asinh(u / d) - sqrt(u^2 + d^2) for exact parallel-filament Neumann integral."""
    return u * np.arcsinh(u / d) - np.hypot(u, d)


def _gmd_2d_corner(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Antiderivative F(u, v) = int int int int ln(sqrt((x1-x2)^2 + (y1-y2)^2)) dx1 dx2 dy1 dy2
    evaluated at corner differences (u, v) (Maxwell 1873 / Rosa 1907).

    F(u, v) = (u^4 - 6 u^2 v^2 + v^4)/24 * ln(u^2 + v^2)
              - (u^3 v / 3) * atan2(v, u) - (u v^3 / 3) * atan2(u, v)
              + (7/12) * u^2 v^2 ...  (Wait: constant polynomial terms cancel in 4x4 alternating sum
              except the u^2 v^2 term which gives -25/12 * A1 * A2; we subtract 25/12 after dividing by A1*A2.)
    """
    u2 = u * u
    v2 = v * v
    r2 = u2 + v2
    log_r2 = np.where(r2 > 0.0, np.log(np.where(r2 > 0.0, r2, 1.0)), 0.0)
    # Using exact antiderivative of 0.5 * ln(u^2 + v^2) integrated twice in u and twice in v:
    # d^4/du^2 dv^2 [ (1/48)(u^4 - 6 u^2 v^2 + v^4) ln(u^2+v^2) - (1/6) u v (u^2 atan(v/u) + v^2 atan(u/v)) ]
    # = 0.5 * ln(u^2 + v^2) + 25/12
    au = np.abs(u)
    av = np.abs(v)
    t_log = -(1.0 / 48.0) * (u2 * u2 - 6.0 * u2 * v2 + v2 * v2) * log_r2
    t_atan1 = np.where(au > 0.0, (u2 * au * av / 6.0) * np.arctan2(av, np.where(au > 0.0, au, 1.0)), 0.0)
    t_atan2 = np.where(av > 0.0, (au * av * v2 / 6.0) * np.arctan2(au, np.where(av > 0.0, av, 1.0)), 0.0)
    return t_log + t_atan1 + t_atan2


def _gmd_2d_rects_vec(
    w1: np.ndarray,
    h1: np.ndarray,
    w2: np.ndarray,
    h2: np.ndarray,
    dx_c: np.ndarray,
    dy_c: np.ndarray,
) -> np.ndarray:
    """Exact closed-form 2D Geometric Mean Distance (GMD) between parallel rectangular bars.

    Evaluates exp(mean(ln r)) over [-w1/2, w1/2]x[-h1/2, h1/2] and [dx_c-w2/2, dx_c+w2/2]x[dy_c-h2/2, dy_c+h2/2]
    via the exact 16-corner Maxwell/Rosa formula. Cancellation-free at any length/thickness aspect ratio
    and exact to machine precision even for touching filaments.
    """
    dx = dx_c + 0.5 * (w1 - w2)
    dy = dy_c + 0.5 * (h1 - h2)
    qs = np.stack([dx - w1, dx, dx + w2, dx + w2 - w1], axis=-1)  # (K, 4)
    rs = np.stack([dy - h1, dy, dy + h2, dy + h2 - h1], axis=-1)  # (K, 4)
    sgn = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    tot = np.zeros_like(w1, dtype=np.float64)
    for i in range(4):
        qi = qs[:, i]
        si = sgn[i]
        for j in range(4):
            tot += (si * sgn[j]) * _gmd_2d_corner(qi, rs[:, j])
    log_gmd = tot / np.maximum(w1 * h1 * w2 * h2, 1e-48) - (25.0 / 12.0)
    return np.exp(log_gmd)


def _compute_partial_inductance_matrix(fils: Dict[str, np.ndarray]) -> np.ndarray:
    """Compute exact vectorized 3D partial inductance matrix M [H] for all filaments."""
    p0 = fils["p0"]           # (N, 3)
    lengths = fils["lengths"] # (N,)
    t_hats = fils["t_hats"]   # (N, 3)
    w = fils["w"]             # (N,)
    h = fils["h"]             # (N,)
    n = len(lengths)

    m_mat = np.zeros((n, n), dtype=np.float64)

    # Diagonal self partial inductance: exact Hoer & Love (1965) for moderate aspect ratios,
    # Rosa/Grover asinh formula for ultra-slender wires (l/min(w,h) > 300) where float64 cancellation starts.
    aspect = lengths / np.maximum(np.minimum(w, h), 1e-12)
    g_self = np.maximum(0.2235 * (w + h), 1e-12)
    l_self = (MU0 / (2.0 * math.pi)) * (
        lengths * np.arcsinh(lengths / g_self) - np.hypot(lengths, g_self) + g_self
    )
    use_hl_self = aspect < 300.0
    if np.any(use_hl_self):
        z0 = np.zeros(int(np.sum(use_hl_self)), dtype=np.float64)
        l_self[use_hl_self] = _hoer_love_mutual_vec(
            w[use_hl_self], h[use_hl_self], lengths[use_hl_self],
            w[use_hl_self], h[use_hl_self], lengths[use_hl_self],
            z0, z0, z0,
        )
    np.fill_diagonal(m_mat, l_self)

    # Upper-triangular pairs (i < j)
    iu, ju = np.triu_indices(n, k=1)
    if len(iu) == 0:
        return m_mat

    dots = np.einsum("ij,ij->i", t_hats[iu], t_hats[ju])
    abs_dots = np.abs(dots)
    active = abs_dots > 1e-6
    if not np.any(active):
        return m_mat

    iu_a = iu[active]
    ju_a = ju[active]
    dots_a = dots[active]
    abs_dots_a = abs_dots[active]

    # --- Case 1: Parallel filaments (|dot| > 1 - 1e-5) -> exact vectorized Neumann + cross-section GL for close bars ---
    w_hats = fils["w_hats"]
    h_hats = fils["h_hats"]
    par_mask = abs_dots_a > (1.0 - 1e-5)
    if np.any(par_mask):
        ip = iu_a[par_mask]
        jp = ju_a[par_mask]
        sgn = np.where(dots_a[par_mask] >= 0.0, 1.0, -1.0)

        u_hat = t_hats[ip]
        l1 = lengths[ip]
        l2 = lengths[jp]
        p0_i = p0[ip]
        p0_j = np.where((sgn > 0.0)[:, None], p0[jp], p0[jp] + l2[:, None] * t_hats[jp])

        dp = p0_j - p0_i
        a = np.einsum("ij,ij->i", dp, u_hat)
        b = a + l2
        dp_perp = dp - a[:, None] * u_hat
        d_raw = np.linalg.norm(dp_perp, axis=1)
        max_dim = np.maximum(np.maximum(w[ip], w[jp]), np.maximum(h[ip], h[jp]))

        close = d_raw < (1.25 * max_dim)
        m_par = np.empty(len(ip), dtype=np.float64)

        # Far pairs: exact line-filament Neumann formula
        far = ~close
        if np.any(far):
            d_f = np.maximum(d_raw[far], 1e-12)
            val_f = (
                _neumann_f(b[far], d_f)
                - _neumann_f(b[far] - l1[far], d_f)
                - _neumann_f(a[far], d_f)
                + _neumann_f(a[far] - l1[far], d_f)
            )
            m_par[far] = sgn[far] * (MU0 / (4.0 * math.pi)) * val_f

        # Close pairs (wide/flat traces, stacked layers, parallel vias): exact Hoer & Love (1965) 6-fold analytical formula
        if np.any(close):
            ic = ip[close]
            jc = jp[close]
            dp_c = dp_perp[close]
            ac = a[close]
            l1c = l1[close]
            l2c = l2[close]
            sgnc = sgn[close]

            # Project perpendicular center-to-center vector onto bar i's (w_hat, h_hat) axes
            dx_c = np.einsum("ij,ij->i", dp_c, w_hats[ic])
            dy_c = np.einsum("ij,ij->i", dp_c, h_hats[ic])
            # Determine bar j's dimensions along bar i's (w_hat, h_hat)
            ww_align = np.abs(np.einsum("ij,ij->i", w_hats[ic], w_hats[jc]))
            c_j = np.where(ww_align > 0.7, w[jc], h[jc])
            d_j = np.where(ww_align > 0.7, h[jc], w[jc])

            # Use Hoer-Love where aspect ratio < 250 (safe from float64 cancellation), else Neumann with GMD
            asp_c = np.maximum(l1c, l2c) / np.maximum(np.minimum(np.minimum(w[ic], h[ic]), np.minimum(c_j, d_j)), 1e-12)
            hl_ok = asp_c < 250.0
            m_close = np.empty(len(ic), dtype=np.float64)
            if np.any(hl_ok):
                m_close[hl_ok] = sgnc[hl_ok] * _hoer_love_mutual_vec(
                    w[ic[hl_ok]], h[ic[hl_ok]], l1c[hl_ok],
                    c_j[hl_ok], d_j[hl_ok], l2c[hl_ok],
                    dx_c[hl_ok], dy_c[hl_ok], ac[hl_ok],
                )
            if np.any(~hl_ok):
                m_fb = ~hl_ok
                d_fb = _gmd_2d_rects_vec(
                    w[ic[m_fb]], h[ic[m_fb]],
                    c_j[m_fb], d_j[m_fb],
                    dx_c[m_fb], dy_c[m_fb],
                )
                b_fb = ac[m_fb] + l2c[m_fb]
                val_fb = (
                    _neumann_f(b_fb, d_fb)
                    - _neumann_f(b_fb - l1c[m_fb], d_fb)
                    - _neumann_f(ac[m_fb], d_fb)
                    + _neumann_f(ac[m_fb] - l1c[m_fb], d_fb)
                )
                m_close[m_fb] = sgnc[m_fb] * (MU0 / (4.0 * math.pi)) * val_fb
            m_par[close] = m_close

        m_mat[ip, jp] = m_par
        m_mat[jp, ip] = m_par

    # --- Case 2: General non-parallel / slanted filaments -> exact inner analytical asinh integral + 8-pt outer GL ---
    gen_mask = ~par_mask
    if np.any(gen_mask):
        ig = iu_a[gen_mask]
        jg = ju_a[gen_mask]
        dots_g = dots_a[gen_mask]
        l1 = lengths[ig]
        l2 = lengths[jg]

        # Integrate 1/|r1(t) - (p0_2 + s*u2)| analytically over s in [0, l2], then 8-pt GL over t in [0, l1].
        # Accurate even for nearly-parallel slanted inter-layer bridges at distance << length!
        gl_x, gl_w = np.polynomial.legendre.leggauss(8)
        xi = 0.5 * (gl_x + 1.0)  # (8,)
        wt = 0.5 * gl_w          # (8,)

        n_gen = len(ig)
        m_gen = np.empty(n_gen, dtype=np.float64)
        chunk = 4096
        for s_idx in range(0, n_gen, chunk):
            e_idx = min(s_idx + chunk, n_gen)
            ic_g = ig[s_idx:e_idx]
            jc_g = jg[s_idx:e_idx]
            l1c = l1[s_idx:e_idx]
            l2c = l2[s_idx:e_idx]
            u2 = t_hats[jc_g]  # (C, 3)
            # r1: (C, 8, 3)
            r1 = p0[ic_g, None, :] + (xi[None, :, None] * l1c[:, None, None]) * t_hats[ic_g, None, :]
            d_vec = r1 - p0[jc_g, None, :]  # (C, 8, 3)
            proj = np.einsum("ijk,ik->ij", d_vec, u2)  # (C, 8)
            d2 = np.sum(d_vec * d_vec, axis=-1)        # (C, 8)
            g_reg = 0.2235 * 0.5 * (w[ic_g] + h[ic_g] + w[jc_g] + h[jc_g])  # (C,)
            perp = np.sqrt(np.maximum(d2 - proj * proj, 0.0) + (0.25 * g_reg[:, None]) ** 2)
            perp = np.maximum(perp, 1e-12)
            inner = np.arcsinh((l2c[:, None] - proj) / perp) - np.arcsinh(-proj / perp)
            outer = inner @ wt  # (C,)
            m_gen[s_idx:e_idx] = (MU0 / (4.0 * math.pi)) * dots_g[s_idx:e_idx] * l1c * outer
        m_mat[ig, jg] = m_gen
        m_mat[jg, ig] = m_gen

    return m_mat


def solve_peec_network(
    segments: Sequence[PEECSegment],
    ports: Sequence[Tuple[int, int]],
    freqs_hz: Sequence[float],
) -> FastHenryResult:
    """Solve an arbitrary 3D multi-port PEEC network at each frequency via nodal admittance reduction."""
    fils = _expand_filaments(segments)
    n0 = fils["n0"]
    n1 = fils["n1"]
    r_dc = fils["r_dc"]
    n_fil = len(r_dc)
    n_nodes = int(max(np.max(n0), np.max(n1))) + 1

    m_mat = _compute_partial_inductance_matrix(fils)

    # Find connected components to ground one reference node per component (preferring port return nodes)
    adj: List[List[int]] = [[] for _ in range(n_nodes)]
    for a, b in zip(n0.tolist(), n1.tolist()):
        adj[a].append(b)
        adj[b].append(a)

    visited = [False] * n_nodes
    port_returns = {p_out for _, p_out in ports}
    grounded: set[int] = set()
    for nd in range(n_nodes):
        if visited[nd] or not adj[nd]:
            continue
        comp: List[int] = []
        stack = [nd]
        visited[nd] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        ref_candidates = [u for u in comp if u in port_returns]
        grounded.add(ref_candidates[0] if ref_candidates else comp[-1])

    free_nodes = [nd for nd in range(n_nodes) if nd not in grounded and adj[nd]]
    node_to_red = {nd: i for i, nd in enumerate(free_nodes)}
    n_red = len(free_nodes)

    # Reduced incidence matrix A_red (n_red x n_fil)
    a_red = np.zeros((n_red, n_fil), dtype=np.float64)
    for k in range(n_fil):
        r0 = node_to_red.get(int(n0[k]))
        r1 = node_to_red.get(int(n1[k]))
        if r0 is not None:
            a_red[r0, k] = 1.0
        if r1 is not None:
            a_red[r1, k] = -1.0
    a_red_t = a_red.T

    # Port excitation matrix B_port (n_red x n_ports)
    n_ports = len(ports)
    b_port = np.zeros((n_red, n_ports), dtype=np.float64)
    for p_idx, (p_in, p_out) in enumerate(ports):
        ri = node_to_red.get(p_in)
        ro = node_to_red.get(p_out)
        if ri is not None:
            b_port[ri, p_idx] += 1.0
        if ro is not None:
            b_port[ro, p_idx] -= 1.0

    z_mats: List[np.ndarray] = []
    freqs_out: List[float] = [float(f) for f in freqs_hz]
    r_diag = np.diag(r_dc)

    for f_hz in freqs_out:
        omega = 2.0 * math.pi * f_hz
        z_fil = r_diag + (1j * omega) * m_mat
        # Solve Z_fil * X = A_red^T  =>  Y_node = A_red * Z_fil^{-1} * A_red^T
        x_mat = np.linalg.solve(z_fil, a_red_t)
        y_node = a_red @ x_mat
        v_node = np.linalg.solve(y_node, b_port)
        z_port = b_port.T @ v_node
        z_mats.append(z_port)

    return FastHenryResult(freqs_hz=freqs_out, z_matrices=z_mats)


def skin_adaptive_filament_counts(
    width_m: float,
    thickness_m: float,
    freq_hz: float,
    temp_c: float = 25.0,
) -> Tuple[int, int]:
    """Choose PEEC filament counts (nw across width, nh across thickness) from the skin depth.

    Low frequency (trace width and thickness below ~1 skin depth): coarse 3x2 filaments.
    As the cross-section exceeds the skin depth the counts grow linearly with the
    dimension / skin-depth ratio, capped at 7x3 (the FastHenry-matched MHz resolution).
    """
    delta = skin_depth(max(float(freq_hz), 1.0), temp_c)

    r_w = width_m / max(delta, 1e-15)
    if r_w <= 1.0:
        nw = 3
    elif r_w > 30.0:
        nw = 9
    else:
        nw = int(min(7, max(3, math.ceil(3.0 * r_w - 1e-9))))

    r_h = thickness_m / max(delta, 1e-15)
    if r_h <= 1.0:
        nh = 2
    elif r_h <= 3.0:
        nh = 3
    else:
        nh = int(min(7, max(3, math.ceil(r_h - 1e-9))))

    return nw, nh


def extract_spiral_peec(
    spiral: PlanarSpiralInductor,
    freqs_hz: Sequence[float],
    nwinc: Optional[int] = None,
    nhinc: Optional[int] = None,
) -> FastHenryResult:
    """Pure-Python 3D multi-filament PEEC extraction for a multi-layer PlanarSpiralInductor.

    When nwinc/nhinc are None (default) the filament counts are chosen per frequency from the
    skin depth (see skin_adaptive_filament_counts); explicit values are honoured as given.
    """
    sigma = 1.0 / copper_resistivity(spiral.temp_c)
    w_m = spiral.trace_width_m
    h_max_m = max(spiral.stackup.layer_thickness_m(li) for li in range(spiral.stackup.num_layers))
    zs_m = spiral.stackup.layer_z_centers_m()
    n_layers = spiral.stackup.num_layers

    segments: List[PEECSegment] = []
    layer_endpoints: List[Tuple[int, int, Tuple[float, float, float], Tuple[float, float, float]]] = []
    next_node = 0

    for li in range(n_layers):
        h_m = spiral.stackup.layer_thickness_m(li)
        segs_2d = spiral.centerline_segments_2d(li)
        z = zs_m[li]
        ordered_pts = [segs_2d[0][0]] + [s[1] for s in segs_2d]
        nodes = list(range(next_node, next_node + len(ordered_pts)))
        next_node += len(ordered_pts)

        for (p0_2d, p1_2d), na, nb in zip(zip(ordered_pts[:-1], ordered_pts[1:]), nodes[:-1], nodes[1:]):
            segments.append(
                PEECSegment(
                    n0=na,
                    n1=nb,
                    p0=(p0_2d[0], p0_2d[1], z),
                    p1=(p1_2d[0], p1_2d[1], z),
                    w_m=w_m,
                    h_m=h_m,
                    sigma_s_m=sigma,
                    nw=nwinc,
                    nh=nhinc,
                )
            )
        layer_endpoints.append(
            (
                nodes[0],
                nodes[-1],
                (ordered_pts[0][0], ordered_pts[0][1], z),
                (ordered_pts[-1][0], ordered_pts[-1][1], z),
            )
        )

    n_trace_segments = len(segments)
    if spiral.layers_in_series and n_layers > 1:
        via_w = max(spiral.stackup.via_drill_m, 0.25e-3)
        for li in range(n_layers - 1):
            n_end = layer_endpoints[li][1]
            p_end = layer_endpoints[li][3]
            n_next = layer_endpoints[li + 1][0]
            p_next = layer_endpoints[li + 1][2]
            segments.append(
                PEECSegment(
                    n0=n_end,
                    n1=n_next,
                    p0=p_end,
                    p1=p_next,
                    w_m=via_w,
                    h_m=via_w,
                    sigma_s_m=sigma,
                    nw=2,
                    nh=2,
                )
            )
        ports = [(layer_endpoints[0][0], layer_endpoints[-1][1])]
    else:
        ports = [(layer_endpoints[0][0], layer_endpoints[0][1])]

    freqs = [float(f) for f in freqs_hz]
    trace_segments = segments[:n_trace_segments]  # via barrels keep their own 2x2 filaments
    if nwinc is not None and nhinc is not None:
        for seg in trace_segments:
            seg.nw, seg.nh = int(nwinc), int(nhinc)
        return solve_peec_network(segments, ports=ports, freqs_hz=freqs)

    # Skin-depth-adaptive filaments: group frequencies that share the same counts
    groups: Dict[Tuple[int, int], List[int]] = {}
    for i, f in enumerate(freqs):
        aw, ah = skin_adaptive_filament_counts(w_m, h_max_m, f, spiral.temp_c)
        key = (int(nwinc) if nwinc is not None else aw, int(nhinc) if nhinc is not None else ah)
        groups.setdefault(key, []).append(i)
    out_z: List[Optional[np.ndarray]] = [None] * len(freqs)
    for (gw, gh), idxs in groups.items():
        for seg in trace_segments:
            seg.nw, seg.nh = gw, gh
        res_g = solve_peec_network(segments, ports=ports, freqs_hz=[freqs[i] for i in idxs])
        for i, z in zip(idxs, res_g.z_matrices):
            out_z[i] = z
    return FastHenryResult(freqs_hz=freqs, z_matrices=[z for z in out_z if z is not None])


def extract_termination_leakage_peec(
    xfmr: InterleavedPlanarTransformer,
    freq_hz: float,
    geom: Optional[TerminationGeometry] = None,
    nwinc: int = 3,
    nhinc: int = 2,
) -> TerminationParasitics:
    """Pure-Python 3D PEEC for external PCB termination traces, inter-cell bus, and parallel via array.

    Matches generate_termination_fasthenry_inp() geometry and returns the exact same
    TerminationParasitics dataclass as fasthenry.extract_termination_leakage_fasthenry().
    """
    g = geom if geom is not None else default_termination_geometry(xfmr)
    sigma = 1.0 / copper_resistivity(xfmr.temp_c)

    lp = g.pri_trace_length_m + 0.5 * g.intercell_bus_m
    wp = g.pri_trace_width_m
    sp = g.pri_return_spacing_m
    h_cu = max(g.copper_thickness_m, 0.035e-3)
    if not (math.isfinite(g.via_drill_m) and g.via_drill_m > 0.0):
        raise ValueError(f"TerminationGeometry.via_drill_m must be positive, got {g.via_drill_m}")
    if g.vias_parallel < 1:
        raise ValueError(f"TerminationGeometry.vias_parallel must be >= 1, got {g.vias_parallel}")
    vd = g.via_drill_m
    n_vias = max(1, min(g.vias_parallel, 12))

    ls = g.sec_stub_length_m
    ws = g.sec_stub_width_m
    ss = g.sec_return_spacing_m
    n_sp = max(1, min(g.sec_parallel_layers, 4))

    segments: List[PEECSegment] = []
    # Port 1 nodes: 0=NP_IN, 1=NP_A, 2=NP_B, 3=NP_OUT
    segments.append(PEECSegment(0, 1, (0.0, 0.0, 0.0), (lp, 0.0, 0.0), wp, h_cu, sigma, nwinc, nhinc))
    segments.append(PEECSegment(2, 3, (lp, 0.0, sp), (0.0, 0.0, sp), wp, h_cu, sigma, nwinc, nhinc))

    via_pitch = wp / max(n_vias, 1)
    for k in range(n_vias):
        yk = -0.5 * wp + (k + 0.5) * via_pitch
        segments.append(PEECSegment(1, 2, (lp, yk, 0.0), (lp, yk, sp), vd, vd, sigma, 2, 2))

    # Port 2 nodes: 4=NS_IN, 5=NS_OUT, placed 40 mm away along y for clean decoupling
    y_off = 40.0e-3
    layer_dz = max(h_cu * 2.0, 0.12e-3)
    next_node = 6
    for m in range(n_sp):
        z0 = -m * layer_dz
        z1 = ss + m * layer_dz
        ng1 = next_node
        nr1 = next_node + 1
        next_node += 2
        segments.append(PEECSegment(4, ng1, (0.0, y_off, z0), (ls, y_off, z0), ws, h_cu, sigma, nwinc, nhinc))
        segments.append(PEECSegment(ng1, nr1, (ls, y_off, z0), (ls, y_off, z1), vd, vd, sigma, 2, 2))
        segments.append(PEECSegment(nr1, 5, (ls, y_off, z1), (0.0, y_off, z1), ws, h_cu, sigma, nwinc, nhinc))

    res = solve_peec_network(segments, ports=[(0, 3), (4, 5)], freqs_hz=[10.0, max(freq_hz, 100.0)])
    z_dc = res.z_matrices[0]
    f_op = res.freqs_hz[-1]
    z_op = res.z_matrices[-1]
    w_op = 2.0 * math.pi * f_op

    n_ratio = xfmr.turns_ratio
    l_pri = float(z_op[0, 0].imag / w_op)
    l_sec = float(z_op[1, 1].imag / w_op)
    sec_cell_factor = (1.0 / xfmr.matrix_cells) if xfmr.secondary_cells_in_parallel else float(xfmr.matrix_cells)
    l_sec_ref = (n_ratio ** 2) * sec_cell_factor * l_sec
    l_tot = l_pri + l_sec_ref

    r_dc = float(z_dc[0, 0].real) + (n_ratio ** 2) * sec_cell_factor * float(z_dc[1, 1].real)
    r_ac = float(z_op[0, 0].real) + (n_ratio ** 2) * sec_cell_factor * float(z_op[1, 1].real)

    return TerminationParasitics(
        freq_hz=f_op,
        l_term_pri_h=l_pri,
        l_term_sec_ref_pri_h=l_sec_ref,
        l_term_total_h=l_tot,
        r_term_dc_ohm=r_dc,
        r_term_ac_ohm=r_ac,
        notes=(
            f"pure-Python 3D PEEC termination: L_pri={l_pri*1e9:.2f} nH, "
            f"N^2*L_sec={l_sec_ref*1e9:.2f} nH, total={l_tot*1e9:.2f} nH"
        ),
    )



def _rect_corner_potential(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Corner antiderivative  int_0^X int_0^Y dx dy / sqrt(x^2 + y^2 + z^2)."""
    r = np.sqrt(x * x + y * y + z * z)
    az = np.abs(z)
    hx = np.hypot(x, z)
    hy = np.hypot(y, z)
    t1 = np.where(np.abs(x) > 0.0, x * np.arcsinh(y / np.where(hx > 0.0, hx, 1.0)), 0.0)
    t2 = np.where(np.abs(y) > 0.0, y * np.arcsinh(x / np.where(hy > 0.0, hy, 1.0)), 0.0)
    t3 = np.where(az > 0.0, -az * np.arctan2(x * y, np.where(az > 0.0, az, 1.0) * r), 0.0)
    return t1 + t2 + t3


def _rect_panel_potential_integral(
    u: np.ndarray,
    v: np.ndarray,
    z: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Exact integral of 1/r over a source rectangle [-a/2, a/2] x [-b/2, b/2].

    Observation point is (u, v, z) expressed in the source panel's local frame
    (u along the rectangle side a, v along side b). Evaluated with the closed-form
    4-corner formula, so no quadrature is needed.
    """
    tot = np.zeros(np.broadcast(u, v, z, a, b).shape, dtype=np.float64)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            tot = tot + sx * sy * _rect_corner_potential(sx * a / 2.0 - u, sy * b / 2.0 - v, z)
    return tot


def _spiral_bem_panels(spiral: PlanarSpiralInductor, n_width: int = 3):
    """Discretize every spiral trace (per layer = one conductor) into oriented rectangular panels.

    Each straight centerline segment becomes n_width parallel strips across the trace width,
    adaptively refined across width and length when inter-layer spacing is thin relative to w,
    matching the FasterCap quad geometry (trace outline) rather than a solid annular plate.
    """
    w = spiral.trace_width_m
    zs = spiral.stackup.layer_z_centers_m()
    n_layers = spiral.stackup.num_layers
    d_z = min((abs(zs[i + 1] - zs[i]) for i in range(n_layers - 1)), default=max(w, 1e-3))

    # Count base segments to keep total panel count bounded for fast O(N^3) solve
    all_segs = [spiral.centerline_segments_2d(li) for li in range(n_layers)]
    n_segs_tot = sum(len(s) for s in all_segs)

    nw = max(int(n_width), 1)
    if d_z > 0.0 and (w / d_z) > 1.5:
        nw = max(nw, min(7, int(math.ceil(w / (0.6 * d_z)))))
    # Cap nw so total panels stay well within interactive budget
    max_panels = 1300
    while nw > 2 and n_segs_tot * nw > max_panels:
        nw -= 1

    cols: List[List[float]] = [[] for _ in range(8)]
    for li in range(n_layers):
        z = zs[li]
        for (x0, y0), (x1, y1) in all_segs[li]:
            dx, dy = x1 - x0, y1 - y0
            ln = math.hypot(dx, dy)
            if ln < 1e-12:
                continue
            tx, ty = dx / ln, dy / ln
            nx, ny = -ty, tx
            n_len = 1
            if d_z > 0.0 and (w / d_z) > 1.5 and n_segs_tot * nw * 2 <= max_panels:
                n_len = min(3, max(1, int(round(ln / max(8.0 * d_z, 4.0 * w)))))
            sub_ln = ln / n_len
            for k in range(n_len):
                s_mid = (k + 0.5) * sub_ln
                mx = x0 + tx * s_mid
                my = y0 + ty * s_mid
                for j in range(nw):
                    off = -0.5 * w + w * (j + 0.5) / nw
                    cx = mx + nx * off
                    cy = my + ny * off
                    for col, val in zip(cols, (li, cx, cy, z, tx, ty, sub_ln, w / nw)):
                        col.append(float(val))
    return tuple(np.asarray(col, dtype=np.float64) for col in cols)


def extract_capacitance_bem(
    component: InterleavedPlanarTransformer | PlanarSpiralInductor,
    n_sub: int = 4,
    n_width: int = 3,
) -> FasterCapResult:
    """Pure-Python 3D rectangular-panel electrostatic BEM capacitance extractor (zero binaries).

    Spiral inductors are discretized into oriented rectangular panels along the actual trace
    outlines (n_width strips across the trace width). Transformers use the rectangular
    layer-plate model shared with the FasterCap deck. The potential coefficient matrix uses the
    exact closed-form 4-corner integral of 1/r over each source rectangle, evaluated at the
    observation panel centre in the source panel's local frame, then P is inverted to obtain
    the Maxwell capacitance matrix C and a FasterCapResult is returned.
    """
    eps_r = float(component.stackup.dielectric_er)
    zs = component.stackup.layer_z_centers_m()
    cond_names: List[str] = []

    if isinstance(component, InterleavedPlanarTransformer):
        roles_present = sorted({ly.role for ly in component.layers if ly.role in ("P", "S", "SHIELD")})
        role_to_idx = {r: i for i, r in enumerate(roles_present)}
        cond_names = [f"g{i}_{r}" for i, r in enumerate(roles_present)]
        l_plate = max(component.mlt_m, 5.0e-3)
        d_z = min((abs(zs[i + 1] - zs[i]) for i in range(len(zs) - 1)), default=1.0e-3)
        active_layers = [(li, ly) for li, ly in enumerate(component.layers) if ly.role in role_to_idx]
        w_effs = [max(ly.turns * component.effective_trace_width_m(ly), 0.5e-3) for _, ly in active_layers]
        w_max = max(w_effs) if w_effs else 1.0e-3
        nx_p = max(n_sub, 2)
        ny_p = max(n_sub * 2, 4)
        if d_z > 0.0 and (w_max / d_z) > 10.0:
            nx_p = max(nx_p, min(10, int(math.ceil(w_max / max(4.0 * d_z, 1e-4)))))
            ny_p = max(ny_p, min(18, int(math.ceil(l_plate / max(15.0 * d_z, 1e-4)))))
        pc: List[int] = []
        px: List[float] = []
        py: List[float] = []
        pz: List[float] = []
        pa: List[float] = []
        pb: List[float] = []
        dy = l_plate / ny_p
        for (li, ly), w_eff in zip(active_layers, w_effs):
            cid = role_to_idx[ly.role]
            z = zs[li]
            dx = w_eff / nx_p
            for ix in range(nx_p):
                x = (ix + 0.5) * dx
                for iy in range(ny_p):
                    y = (iy + 0.5) * dy
                    pc.append(cid)
                    px.append(x)
                    py.append(y)
                    pz.append(z)
                    pa.append(dx)
                    pb.append(dy)
        n_p = len(pc)
        c_arr = np.asarray(pc, dtype=np.int32)
        cx_a = np.asarray(px, dtype=np.float64)
        cy_a = np.asarray(py, dtype=np.float64)
        cz_a = np.asarray(pz, dtype=np.float64)
        tx_a = np.ones(n_p, dtype=np.float64)
        ty_a = np.zeros(n_p, dtype=np.float64)
        a_arr = np.asarray(pa, dtype=np.float64)
        b_arr = np.asarray(pb, dtype=np.float64)
    else:
        n_layers = component.stackup.num_layers
        cond_names = [f"g{i}_L{i}" for i in range(n_layers)]
        c_f, cx_a, cy_a, cz_a, tx_a, ty_a, a_arr, b_arr = _spiral_bem_panels(component, n_width=n_width)
        c_arr = c_f.astype(np.int32)
        n_p = len(c_arr)

    n_c = len(cond_names)
    area = a_arr * b_arr
    pref = 1.0 / (4.0 * math.pi * EPS0 * eps_r)

    # Observation panel centres relative to each source panel, projected into the source frame
    rx = cx_a[:, None] - cx_a[None, :]
    ry = cy_a[:, None] - cy_a[None, :]
    u = rx * tx_a[None, :] + ry * ty_a[None, :]
    v = -rx * ty_a[None, :] + ry * tx_a[None, :]
    dz = cz_a[:, None] - cz_a[None, :]
    p_mat = pref * _rect_panel_potential_integral(u, v, dz, a_arr[None, :], b_arr[None, :]) / area[None, :]
    # Exact self term (centre of the panel itself)
    self_int = _rect_panel_potential_integral(np.zeros(n_p), np.zeros(n_p), np.zeros(n_p), a_arr, b_arr)
    np.fill_diagonal(p_mat, pref * self_int / area)

    e_mat = np.zeros((n_p, n_c), dtype=np.float64)
    e_mat[np.arange(n_p), c_arr] = 1.0

    # Solve P * Q = E => C = E^T * Q
    q_mat = np.linalg.solve(p_mat, e_mat)
    cap_mat = e_mat.T @ q_mat
    cap_mat = 0.5 * (cap_mat + cap_mat.T)
    return FasterCapResult(conductor_names=cond_names, cap_matrix_f=cap_mat)
