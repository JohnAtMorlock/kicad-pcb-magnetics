"""Pure-Python 2D Magnetostatic & Eddy-Current Triangular P1 FEM core solver (numpy/scipy only).

Zero external binaries required. Generates a graded rectilinear-to-triangular P1 mesh for planar
E+E / E+PLT / ELP / matrix-cell cross-sections (center leg, outer legs, backplates, air gap,
winding window, and individual interleaved copper layers), assembles and solves the 2D PDE:

    div(nu * grad(A_z)) - j * omega * sigma * A_z = -J_z

with Dirichlet boundary condition A_z = 0 on the outer air box, and returns the exact same
FEMCoreResult dataclass as fem_core.py (xfemm adapter):
  - Element-by-element B(x, y) = (dA_z/dy, -dA_z/dx) across all ferrite triangles
  - Local iGSE core loss integrated over non-uniform B(x, y) and flux crowding factor k_crowd
  - 2D FEM magnetizing inductance L_m (with real 2D air-gap fringing)
  - 2D FEM short-circuit leakage inductance L_lk_2d (reusing the sparse LU factorization)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from ..models.geometry import InterleavedPlanarTransformer, copper_resistivity
from ..physics.core_loss import build_flux_waveform, igse_pv_waveform
from .fem_core import FEMCoreResult, MU0, _compute_element_b


@dataclass
class PlanarMesh2D:
    """Graded 2D P1 triangular mesh of a planar transformer cross-section."""

    coords_mm: np.ndarray      # (N, 2) float64 node coordinates [mm]
    tris: np.ndarray           # (M, 3) int32 triangle vertex indices (CCW)
    region_id: np.ndarray      # (M,) int32: 0=Air, 1=UpperCore, 2=LowerCore, 3=Copper
    circuit_id: np.ndarray     # (M,) int32: 0=None, 1=Pri_L, 2=Pri_R, 3=Sec_L, 4=Sec_R
    layer_idx: np.ndarray      # (M,) int32: -1 if not copper, else winding layer index
    is_boundary: np.ndarray    # (N,) bool Dirichlet boundary mask (A_z = 0)
    nx: int
    ny: int


def _subdivide_interval(
    u0: float,
    u1: float,
    h_start: float,
    h_end: float,
    min_segs: int = 1,
    max_segs: int = 30,
) -> np.ndarray:
    """Generate monotonically increasing points on [u0, u1] with smooth grading from h_start to h_end."""
    span = u1 - u0
    if span <= 1e-9:
        return np.array([u0, u1], dtype=np.float64)

    h_avg = 0.5 * (max(h_start, 1e-4) + max(h_end, 1e-4))
    n = int(math.ceil(span / h_avg))
    n = max(min_segs, min(n, max_segs))
    if n == 1:
        return np.array([u0, u1], dtype=np.float64)

    if abs(h_start - h_end) / max(h_avg, 1e-9) < 0.08:
        return np.linspace(u0, u1, n + 1)

    ratio = (h_end / max(h_start, 1e-6)) ** (1.0 / max(n - 1, 1))
    steps = np.power(ratio, np.arange(n, dtype=np.float64))
    steps = steps * (span / float(np.sum(steps)))
    pts = np.empty(n + 1, dtype=np.float64)
    pts[0] = u0
    pts[1:] = u0 + np.cumsum(steps)
    pts[-1] = u1
    return pts


def _build_axis_grid(
    breaks: Sequence[float],
    local_h_fn,
    min_segs_fn=None,
) -> np.ndarray:
    """Build a 1D graded coordinate vector that hits every critical break point exactly."""
    uniq: List[float] = []
    for b in sorted(float(v) for v in breaks):
        if not uniq or abs(b - uniq[-1]) > 1e-5:
            uniq.append(b)

    chunks: List[np.ndarray] = []
    for i in range(len(uniq) - 1):
        u0, u1 = uniq[i], uniq[i + 1]
        h0 = local_h_fn(u0, u1, at_start=True)
        h1 = local_h_fn(u0, u1, at_start=False)
        m_min = min_segs_fn(u0, u1) if min_segs_fn is not None else 1
        seg = _subdivide_interval(u0, u1, h0, h1, min_segs=m_min, max_segs=28)
        if i > 0:
            seg = seg[1:]
        chunks.append(seg)
    return np.concatenate(chunks)


def _extract_core_and_winding_layout(xfmr: InterleavedPlanarTransformer) -> Dict[str, object]:
    """Compute exact 2D planar E-core & copper-layer coordinates matching fem_core.py."""
    core = xfmr.core
    a_mm = core.a_m * 1e3
    f_mm = core.center_leg_w_m * 1e3
    bw_mm = core.window_w_m * 1e3
    hw_mm = core.window_h_m * 1e3
    hw_half_mm = hw_mm / 2.0
    h_back_mm = max(0.55 * f_mm, 1.5)
    gap_half_mm = max(xfmr.gap_m * 1e3 / 2.0, 0.01)

    x_outer = a_mm / 2.0
    x_win_in = f_mm / 2.0
    x_win_out = f_mm / 2.0 + bw_mm
    if x_outer <= x_win_out + 0.1:
        x_outer = x_win_out + max(f_mm / 2.0, 1.0)

    y_top = hw_half_mm + h_back_mm
    y_win = hw_half_mm
    y_cleg = gap_half_mm
    y_oleg = 0.01  # 10 um outer-leg seam matching fem_core.py

    bx_out = max(a_mm * 1.8, 25.0)
    by_out = max((hw_half_mm + h_back_mm) * 3.0, 20.0)

    zs_m = xfmr.stackup.layer_z_centers_m()
    z_mid_m = 0.5 * (zs_m[0] + zs_m[-1]) if zs_m else 0.0
    y_centers_mm = [(z - z_mid_m) * 1e3 for z in zs_m]
    y_span_max = max((abs(y) for y in y_centers_mm), default=0.0)
    max_allowed = max(hw_half_mm - 0.15, 0.2)
    y_scale = min(1.0, max_allowed / y_span_max) if y_span_max > 0 else 1.0

    cu_margin_mm = max(xfmr.edge_clearance_m * 1e3, 0.25)
    x_cu_in = f_mm / 2.0 + cu_margin_mm
    x_cu_out = f_mm / 2.0 + bw_mm - cu_margin_mm
    if x_cu_out <= x_cu_in + 0.3:
        x_cu_in = f_mm / 2.0 + 0.15
        x_cu_out = f_mm / 2.0 + bw_mm - 0.15

    cu_layers: List[Tuple[int, str, float, float]] = []
    min_pitch = (
        min(
            abs(y_centers_mm[j + 1] - y_centers_mm[j]) * y_scale
            for j in range(len(y_centers_mm) - 1)
        )
        if len(y_centers_mm) > 1
        else 1e9
    )
    for idx, ly in enumerate(xfmr.layers):
        if ly.role not in ("P", "S"):
            continue
        yc = y_centers_mm[idx] * y_scale
        th_mm = max(xfmr.stackup.layer_thickness_m(idx) * 1e3, 0.05)
        if len(y_centers_mm) > 1:
            th_mm = min(th_mm, max(0.55 * min_pitch, 0.03))
        cu_layers.append((idx, ly.role, yc - 0.5 * th_mm, yc + 0.5 * th_mm))

    return {
        "a_mm": a_mm,
        "f_mm": f_mm,
        "bw_mm": bw_mm,
        "hw_half_mm": hw_half_mm,
        "h_back_mm": h_back_mm,
        "gap_half_mm": gap_half_mm,
        "x_outer": x_outer,
        "x_win_in": x_win_in,
        "x_win_out": x_win_out,
        "x_cu_in": x_cu_in,
        "x_cu_out": x_cu_out,
        "y_top": y_top,
        "y_win": y_win,
        "y_cleg": y_cleg,
        "y_oleg": y_oleg,
        "bx_out": bx_out,
        "by_out": by_out,
        "cu_layers": cu_layers,
    }


def build_planar_core_mesh(
    xfmr: InterleavedPlanarTransformer,
    mesh_core_mm: float = 0.55,
    mesh_cu_mm: float = 0.35,
) -> Tuple[PlanarMesh2D, Dict[str, object]]:
    """Build a graded rectilinear-to-triangular P1 mesh for a planar E+E / matrix core."""
    lay = _extract_core_and_winding_layout(xfmr)
    x_outer = float(lay["x_outer"])
    x_win_in = float(lay["x_win_in"])
    x_win_out = float(lay["x_win_out"])
    x_cu_in = float(lay["x_cu_in"])
    x_cu_out = float(lay["x_cu_out"])
    y_top = float(lay["y_top"])
    y_win = float(lay["y_win"])
    y_cleg = float(lay["y_cleg"])
    y_oleg = float(lay["y_oleg"])
    bx_out = float(lay["bx_out"])
    by_out = float(lay["by_out"])
    cu_layers: List[Tuple[int, str, float, float]] = lay["cu_layers"]  # type: ignore[assignment]

    h_core = max(float(mesh_core_mm), 0.15)
    h_cu = max(float(mesh_cu_mm), 0.15)
    h_corner = max(0.45 * h_core, 0.12)
    h_far_x = max(bx_out * 0.22, 3.0 * h_core)
    h_far_y = max(by_out * 0.22, 3.0 * h_core)

    x_breaks = [
        -bx_out, -x_outer, -x_win_out, -x_cu_out, -x_cu_in, -x_win_in,
        0.0,
        x_win_in, x_cu_in, x_cu_out, x_win_out, x_outer, bx_out,
    ]

    def _hx(u0: float, u1: float, at_start: bool) -> float:
        xm = 0.5 * (u0 + u1)
        u = u0 if at_start else u1
        if abs(xm) > x_outer:
            return h_far_x if abs(u) > x_outer + 1e-4 else h_core
        if abs(abs(u) - x_win_in) < 1e-4 or abs(abs(u) - x_win_out) < 1e-4:
            return h_corner
        if x_cu_in - 1e-4 <= abs(xm) <= x_cu_out + 1e-4:
            return max(h_cu, 0.55 * h_core)
        return h_core

    def _min_x(u0: float, u1: float) -> int:
        xm = 0.5 * (u0 + u1)
        if abs(xm) > x_outer:
            return 6
        if abs(xm) < x_win_in:
            return 4
        if x_cu_in - 1e-4 <= abs(xm) <= x_cu_out + 1e-4:
            return 5
        if x_win_out - 1e-4 <= abs(xm) <= x_outer + 1e-4:
            return 3
        return 1

    xs = _build_axis_grid(x_breaks, _hx, _min_x)

    y_breaks = [
        -by_out, -y_top, -y_win, -y_cleg, -y_oleg, 0.0, y_oleg, y_cleg, y_win, y_top, by_out,
    ]
    for _, _, y0, y1 in cu_layers:
        y_breaks.extend([y0, y1])

    def _hy(u0: float, u1: float, at_start: bool) -> float:
        ym = 0.5 * (u0 + u1)
        u = u0 if at_start else u1
        if abs(ym) > y_top:
            return h_far_y if abs(u) > y_top + 1e-4 else h_core
        if abs(ym) <= y_cleg + 1e-4:
            return max(min(0.5 * y_cleg, h_corner), 0.02)
        if abs(abs(u) - y_win) < 1e-4 or abs(abs(u) - y_cleg) < 1e-4:
            return h_corner
        if abs(ym) < y_win:
            return h_cu
        return h_core

    def _min_y(u0: float, u1: float) -> int:
        ym = 0.5 * (u0 + u1)
        span = u1 - u0
        if abs(ym) > y_top:
            return 6
        if y_oleg - 1e-4 < abs(ym) < y_cleg + 1e-4 and span > 0.03:
            return 2
        if y_win - 1e-4 < abs(ym) < y_top + 1e-4:
            return 4
        return 1

    ys = _build_axis_grid(y_breaks, _hy, _min_y)

    nx, ny = len(xs), len(ys)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    coords_mm = np.column_stack([xx.ravel(), yy.ravel()])

    ix_arr, iy_arr = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="xy")
    ix_f = ix_arr.ravel()
    iy_f = iy_arr.ravel()

    n00 = iy_f * nx + ix_f
    n10 = iy_f * nx + (ix_f + 1)
    n01 = (iy_f + 1) * nx + ix_f
    n11 = (iy_f + 1) * nx + (ix_f + 1)

    alt = ((ix_f + iy_f) & 1) == 0
    tri_a = np.where(
        alt[:, None],
        np.column_stack([n00, n10, n11]),
        np.column_stack([n00, n10, n01]),
    )
    tri_b = np.where(
        alt[:, None],
        np.column_stack([n00, n11, n01]),
        np.column_stack([n10, n11, n01]),
    )
    tris = np.vstack([tri_a, tri_b]).astype(np.int32)

    xm_cell = 0.5 * (xs[ix_f] + xs[ix_f + 1])
    ym_cell = 0.5 * (ys[iy_f] + ys[iy_f + 1])
    abs_x = np.abs(xm_cell)
    abs_y = np.abs(ym_cell)

    reg_cell = np.zeros(len(xm_cell), dtype=np.int32)
    cir_cell = np.zeros(len(xm_cell), dtype=np.int32)
    lyr_cell = np.full(len(xm_cell), -1, dtype=np.int32)

    in_back = (abs_x <= x_outer) & (abs_y >= y_win) & (abs_y <= y_top)
    in_oleg = (abs_x >= x_win_out) & (abs_x <= x_outer) & (abs_y >= y_oleg) & (abs_y <= y_win)
    in_cleg = (abs_x <= x_win_in) & (abs_y >= y_cleg) & (abs_y <= y_win)
    in_core = in_back | in_oleg | in_cleg
    reg_cell = np.where(in_core & (ym_cell > 0.0), 1, reg_cell)
    reg_cell = np.where(in_core & (ym_cell < 0.0), 2, reg_cell)

    in_cu_l = (xm_cell >= -x_cu_out) & (xm_cell <= -x_cu_in)
    in_cu_r = (xm_cell >= x_cu_in) & (xm_cell <= x_cu_out)
    for idx, role, y0, y1 in cu_layers:
        in_y = (ym_cell >= y0) & (ym_cell <= y1)
        m_l = in_cu_l & in_y
        m_r = in_cu_r & in_y
        reg_cell[m_l | m_r] = 3
        lyr_cell[m_l | m_r] = idx
        cir_cell[m_l] = 1 if role == "P" else 3
        cir_cell[m_r] = 2 if role == "P" else 4

    region_id = np.concatenate([reg_cell, reg_cell])
    circuit_id = np.concatenate([cir_cell, cir_cell])
    layer_idx = np.concatenate([lyr_cell, lyr_cell])

    ix_n = np.arange(nx * ny) % nx
    iy_n = np.arange(nx * ny) // nx
    is_boundary = (ix_n == 0) | (ix_n == nx - 1) | (iy_n == 0) | (iy_n == ny - 1)

    mesh = PlanarMesh2D(
        coords_mm=coords_mm,
        tris=tris,
        region_id=region_id,
        circuit_id=circuit_id,
        layer_idx=layer_idx,
        is_boundary=is_boundary,
        nx=nx,
        ny=ny,
    )
    return mesh, lay


def _assemble_p1_system(
    mesh: PlanarMesh2D,
    mu_r_tri: np.ndarray,
    sigma_tri: Optional[np.ndarray] = None,
    omega: float = 0.0,
) -> Tuple[csc_matrix, np.ndarray, np.ndarray]:
    """Assemble vectorized 2D P1 FEM sparse matrix on free (interior) nodes.

    Solves: div(nu * grad(A_z)) - j * omega * sigma * A_z = -J_z
    Returns: (K_ff, free_nodes, area_m2)
    """
    coords_m = mesh.coords_mm * 1e-3
    tris = mesh.tris
    p0 = coords_m[tris[:, 0]]
    p1 = coords_m[tris[:, 1]]
    p2 = coords_m[tris[:, 2]]

    x0, y0 = p0[:, 0], p0[:, 1]
    x1, y1 = p1[:, 0], p1[:, 1]
    x2, y2 = p2[:, 0], p2[:, 1]

    two_a = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    area = 0.5 * np.abs(two_a)

    b = np.column_stack([y1 - y2, y2 - y0, y0 - y1])
    c = np.column_stack([x2 - x1, x0 - x2, x1 - x0])

    nu = 1.0 / (MU0 * mu_r_tri)
    coeff = nu / np.maximum(4.0 * area, 1e-24)

    ke = coeff[:, None, None] * (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :])

    is_ac = (omega > 0.0) and (sigma_tri is not None) and bool(np.any(sigma_tri > 0.0))
    if is_ac:
        mass_pat = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]], dtype=np.float64) / 12.0
        me = (1j * omega) * (sigma_tri * area)[:, None, None] * mass_pat[None, :, :]
        ke = ke.astype(np.complex128) + me

    n_nodes = len(coords_m)
    free_nodes = np.flatnonzero(~mesh.is_boundary)
    node_to_free = np.full(n_nodes, -1, dtype=np.int32)
    node_to_free[free_nodes] = np.arange(len(free_nodes), dtype=np.int32)

    tri_free = node_to_free[tris]
    rows = np.repeat(tri_free, 3, axis=1).ravel()
    cols = np.tile(tri_free, (1, 3)).ravel()
    vals = ke.ravel()

    keep = (rows >= 0) & (cols >= 0)
    n_free = len(free_nodes)
    k_ff = csc_matrix((vals[keep], (rows[keep], cols[keep])), shape=(n_free, n_free))
    return k_ff, free_nodes, area


def _assemble_rhs_free(
    mesh: PlanarMesh2D,
    area_m2: np.ndarray,
    free_nodes: np.ndarray,
    jz_tri: np.ndarray,
) -> np.ndarray:
    """Assemble consistent P1 load vector F_i = integral(J_z * N_i dOmega) on free nodes."""
    n_nodes = len(mesh.coords_mm)
    rhs = np.zeros(n_nodes, dtype=np.complex128 if np.iscomplexobj(jz_tri) else np.float64)
    contrib = (jz_tri * area_m2) / 3.0
    np.add.at(rhs, mesh.tris[:, 0], contrib)
    np.add.at(rhs, mesh.tris[:, 1], contrib)
    np.add.at(rhs, mesh.tris[:, 2], contrib)
    return rhs[free_nodes]


def _build_jz_for_currents(
    mesh: PlanarMesh2D,
    area_m2: np.ndarray,
    circuit_amps: Dict[int, float],
) -> np.ndarray:
    """Compute uniform current density J_z [A/m^2] on each copper layer block (left & right window)."""
    jz = np.zeros(len(mesh.tris), dtype=np.float64)
    for cid, amps in circuit_amps.items():
        if abs(amps) < 1e-18:
            continue
        # Each individual copper layer block carries amps (matching FEMM per-block circuit turns)
        mask_c = mesh.circuit_id == cid
        if not np.any(mask_c):
            continue
        for lyr in np.unique(mesh.layer_idx[mask_c]):
            m_blk = mask_c & (mesh.layer_idx == lyr)
            a_blk = float(np.sum(area_m2[m_blk]))
            if a_blk > 1e-18:
                jz[m_blk] = amps / a_blk
    return jz


def solve_transformer_core_py_fem(
    xfmr: InterleavedPlanarTransformer,
    freq_hz: float,
    v_pri_v: float,
    waveform: Literal["sinusoidal", "triangular", "trapezoidal"] = "triangular",
    duty_cycle: float = 0.5,
    include_short_circuit_leakage: bool = True,
    include_eddy_currents: bool = False,
    mesh_core_mm: float = 0.55,
    mesh_cu_mm: float = 0.35,
) -> FEMCoreResult:
    """Run pure-Python 2D triangular P1 FEM on a planar transformer core (zero external binaries).

    Matches fem_core.solve_transformer_core_fem() outputs and returns the exact same FEMCoreResult:
      1) Open-circuit solve (I_pri = 1 A, I_sec = 0 A) -> L_m, B(x,y), local iGSE P_core_fem, k_crowd
      2) Optional short-circuit solve (I_pri = 1 A, I_sec = -N_p/N_s A) -> L_lk_2d (reusing LU factor!)
      3) Optional time-harmonic eddy-current PDE (-j*omega*sigma*A_z term in copper layers)
    """
    core = xfmr.core
    mat = xfmr.material
    if core.is_air or mat.is_air:
        raise ValueError("FEM core crowding solver requires a magnetic ferrite core, not AIR.")

    mesh, lay = build_planar_core_mesh(xfmr, mesh_core_mm=mesh_core_mm, mesh_cu_mm=mesh_cu_mm)
    f_mm = float(lay["f_mm"])
    hw_half_mm = float(lay["hw_half_mm"])

    core_mask = (mesh.region_id == 1) | (mesh.region_id == 2)
    cu_mask = mesh.region_id == 3
    mu_r_tri = np.where(core_mask, float(mat.mu_i), 1.0)

    sigma_cu = 1.0 / copper_resistivity(xfmr.temp_c)
    sigma_tri = np.where(cu_mask, sigma_cu, 0.0) if include_eddy_currents else None
    omega = (2.0 * math.pi * freq_hz) if include_eddy_currents else 0.0

    k_ff, free_nodes, area_m2 = _assemble_p1_system(
        mesh, mu_r_tri=mu_r_tri, sigma_tri=sigma_tri, omega=omega
    )

    n_p_cell = max(xfmr.turns_per_cell("P"), 1)
    n_s_cell = max(xfmr.turns_per_cell("S"), 1)
    p_layers = [i for i, ly in enumerate(xfmr.layers) if ly.role == "P"]
    s_layers = [i for i, ly in enumerate(xfmr.layers) if ly.role == "S"]
    turns_per_p_block = n_p_cell / max(len(p_layers), 1)
    turns_per_s_block = n_s_cell / max(len(s_layers), 1)

    lu = splu(k_ff)

    # --- 1) Open-circuit solve (I_pri = 1 A, I_sec = 0 A) ---
    jz_oc = _build_jz_for_currents(
        mesh,
        area_m2,
        {1: turns_per_p_block, 2: -turns_per_p_block, 3: 0.0, 4: 0.0},
    )
    rhs_oc = _assemble_rhs_free(mesh, area_m2, free_nodes, jz_oc)
    az_oc_free = lu.solve(rhs_oc.astype(k_ff.dtype))
    az_oc = np.zeros(len(mesh.coords_mm), dtype=k_ff.dtype)
    az_oc[free_nodes] = az_oc_free

    bx, by, b_mag, area_b = _compute_element_b(mesh.coords_mm, az_oc, mesh.tris)

    w_mag_cell = 0.5 * float(np.sum((b_mag ** 2 / (MU0 * mu_r_tri)) * area_b)) * core.center_leg_d_m
    l_m_cell_fem = 2.0 * w_mag_cell
    l_m_fem = l_m_cell_fem * (
        xfmr.matrix_cells if xfmr.primary_cells_in_series else (1.0 / xfmr.matrix_cells)
    )

    v_cell = v_pri_v / (xfmr.matrix_cells if xfmr.primary_cells_in_series else 1.0)
    k_f = 4.44288 if waveform == "sinusoidal" else 4.0
    b_nom_t = v_cell / (k_f * freq_hz * n_p_cell * core.ae_m2) if (core.ae_m2 > 0 and freq_hz > 0) else 0.0

    centroids_mm = mesh.coords_mm[mesh.tris].mean(axis=1)
    cleg_mask = core_mask & (np.abs(centroids_mm[:, 0]) <= 0.49 * f_mm) & (np.abs(centroids_mm[:, 1]) <= hw_half_mm)
    if np.any(cleg_mask):
        b_cleg_1a = float(np.average(np.abs(by[cleg_mask]), weights=area_b[cleg_mask]))
    else:
        b_cleg_1a = float(np.average(b_mag[core_mask], weights=area_b[core_mask]))

    scale = (b_nom_t / b_cleg_1a) if (b_cleg_1a > 1e-12 and b_nom_t > 0.0) else 0.0
    b_core_t = b_mag[core_mask] * scale
    area_core_m2 = area_b[core_mask]
    total_core_area_2d = float(np.sum(area_core_m2))

    d_eff_m = core.ve_m3 / max(total_core_area_2d, 1e-12)
    vol_elem_m3 = area_core_m2 * d_eff_m

    t_s, b_u = build_flux_waveform(freq_hz, b_nom_t, waveform=waveform, duty_cycle=duty_cycle)
    pv_uniform = igse_pv_waveform(mat, t_s, b_u, temp_c=xfmr.temp_c, band_freq_hz=freq_hz)
    p_core_uniform_w = pv_uniform * core.ve_m3 * xfmr.matrix_cells

    band = mat.select_band(freq_hz)
    beta = band.beta if band is not None else 2.5
    if b_nom_t > 1e-12:
        pv_elem = pv_uniform * np.power(np.maximum(b_core_t / b_nom_t, 0.0), beta)
        p_core_fem_w = float(np.sum(pv_elem * vol_elem_m3)) * xfmr.matrix_cells
    else:
        p_core_fem_w = 0.0

    b_avg_t = float(np.average(b_core_t, weights=area_core_m2)) if total_core_area_2d > 0 else 0.0
    b_p95_t = float(np.percentile(b_core_t, 95)) if len(b_core_t) > 0 else 0.0
    b_max_t = float(np.max(b_core_t)) if len(b_core_t) > 0 else 0.0
    k_crowd_loss = (p_core_fem_w / p_core_uniform_w) if p_core_uniform_w > 1e-15 else 1.0

    # --- 2) Optional short-circuit leakage solve (reuses LU factorization!) ---
    l_lk_2d_fem: Optional[float] = None
    if include_short_circuit_leakage:
        i_sec_sc = -(n_p_cell / max(n_s_cell, 1e-9))
        jz_sc = _build_jz_for_currents(
            mesh,
            area_m2,
            {
                1: turns_per_p_block,
                2: -turns_per_p_block,
                3: i_sec_sc * turns_per_s_block,
                4: -i_sec_sc * turns_per_s_block,
            },
        )
        rhs_sc = _assemble_rhs_free(mesh, area_m2, free_nodes, jz_sc)
        az_sc_free = lu.solve(rhs_sc.astype(k_ff.dtype))
        az_sc = np.zeros(len(mesh.coords_mm), dtype=k_ff.dtype)
        az_sc[free_nodes] = az_sc_free

        _, _, b_sc, a_sc = _compute_element_b(mesh.coords_mm, az_sc, mesh.tris)
        w_lk_per_m = 0.5 * float(np.sum((b_sc ** 2 / (MU0 * mu_r_tri)) * a_sc))
        l_lk_cell = 2.0 * w_lk_per_m * (0.5 * core.mlt_m)
        l_lk_2d_fem = l_lk_cell * (
            xfmr.matrix_cells if xfmr.primary_cells_in_series else (1.0 / xfmr.matrix_cells)
        )

    mode_str = "eddy-current AC" if include_eddy_currents else "magnetostatic"
    return FEMCoreResult(
        core_name=core.name,
        material_name=mat.name,
        freq_hz=freq_hz,
        num_nodes=len(mesh.coords_mm),
        num_triangles=len(mesh.tris),
        num_core_triangles=int(np.sum(core_mask)),
        b_avg_t=b_avg_t,
        b_p95_t=b_p95_t,
        b_max_t=b_max_t,
        crowding_ratio_bmax_bavg=(b_max_t / b_avg_t) if b_avg_t > 1e-12 else 1.0,
        p_core_uniform_w=p_core_uniform_w,
        p_core_fem_w=p_core_fem_w,
        k_crowd_loss=k_crowd_loss,
        l_m_fem_h=l_m_fem,
        l_lk_2d_fem_h=l_lk_2d_fem,
        core_area_m2=total_core_area_2d,
        notes=(
            f"pure-Python 2D P1 FEM ({mode_str}, {len(mesh.tris)} tris, {int(np.sum(core_mask))} core tris), "
            f"B_nom={b_nom_t*1e3:.1f} mT, B_max={b_max_t*1e3:.1f} mT, k_crowd={k_crowd_loss:.2f}x"
        ),
    )


@dataclass
class GappedFringingFEMResult:
    """Result of 2D coupled-circuit eddy-current FEM for gapped-core winding fringing loss."""
    freq_hz: float
    gap_m: float
    edge_clearance_m: float
    mode: Literal["oc", "sc"]
    fr_gapped: float
    fr_ungapped: float
    fringing_loss_ratio: float  # fr_gapped / fr_ungapped
    p_ac_w_per_m: float
    p_dc_w_per_m: float


def solve_gapped_winding_fringing_fem(
    xfmr: InterleavedPlanarTransformer,
    freq_hz: float,
    mode: Literal["oc", "sc"] = "oc",
    mesh_core_mm: float = 0.45,
    mesh_cu_mm: float = 0.16,
) -> GappedFringingFEMResult:
    """Exact 2D coupled-circuit time-harmonic eddy-current FEM for air-gap fringing AC loss.

    Enforces exact net current I_k = integral(J_sk - j*omega*sigma*A_z) dS_k in each individual
    copper layer block (reusing a single sparse LU factorization) and compares against an
    identical ungapped reference to isolate pure air-gap fringing proximity loss.
    """
    from dataclasses import replace

    def _solve_one(comp: InterleavedPlanarTransformer) -> Tuple[float, float, float]:
        mesh, _ = build_planar_core_mesh(comp, mesh_core_mm=mesh_core_mm, mesh_cu_mm=mesh_cu_mm)
        core_mask = (mesh.region_id == 1) | (mesh.region_id == 2)
        cu_mask = mesh.region_id == 3
        mu_r = np.where(core_mask, float(comp.material.mu_i), 1.0)
        sigma = 1.0 / copper_resistivity(comp.temp_c)
        sigma_tri = np.where(cu_mask, sigma, 0.0)
        omega = 2.0 * math.pi * freq_hz

        k_ff, free, area_m2 = _assemble_p1_system(mesh, mu_r_tri=mu_r, sigma_tri=sigma_tri, omega=omega)
        lu = splu(k_ff)

        centroids_x = mesh.coords_mm[mesh.tris, 0].mean(axis=1)
        blocks: List[Tuple[np.ndarray, float]] = []
        n_p = max(comp.turns_per_cell("P"), 1)
        n_s = max(comp.turns_per_cell("S"), 1)
        p_l = [i for i, ly in enumerate(comp.layers) if ly.role == "P"]
        s_l = [i for i, ly in enumerate(comp.layers) if ly.role == "S"]
        i_p_layer = n_p / max(len(p_l), 1)
        i_s_layer = (-(n_p / max(n_s, 1)) * (n_s / max(len(s_l), 1))) if mode == "sc" else 0.0

        for idx, ly in enumerate(comp.layers):
            if ly.role not in ("P", "S"):
                continue
            i_val = i_p_layer if ly.role == "P" else i_s_layer
            for side_sign in (1.0, -1.0):
                m = (mesh.layer_idx == idx) & ((centroids_x < 0) if side_sign > 0 else (centroids_x >= 0))
                if np.any(m):
                    blocks.append((m, side_sign * i_val))

        n_blk = len(blocks)
        az_basis: List[np.ndarray] = []
        m_mat = np.zeros((n_blk, n_blk), dtype=np.complex128)
        i_vec = np.zeros(n_blk, dtype=np.complex128)
        for j, (mj, ij_target) in enumerate(blocks):
            i_vec[j] = ij_target
            jz = np.zeros(len(mesh.tris), dtype=np.float64)
            jz[mj] = 1.0
            rhs = _assemble_rhs_free(mesh, area_m2, free, jz)
            az = np.zeros(len(mesh.coords_mm), dtype=np.complex128)
            az[free] = lu.solve(rhs.astype(np.complex128))
            az_tri = az[mesh.tris].mean(axis=1)
            az_basis.append(az_tri)
            for i, (mi, _) in enumerate(blocks):
                int_a = np.sum(az_tri[mi] * area_m2[mi])
                m_mat[i, j] = (float(np.sum(area_m2[mi])) if i == j else 0.0) - 1j * omega * sigma * int_a

        js_vec = np.linalg.solve(m_mat, i_vec)
        az_tot = sum(js_vec[j] * az_basis[j] for j in range(n_blk))

        p_ac = 0.0
        p_dc = 0.0
        for j, (mj, ij_target) in enumerate(blocks):
            j_tot = js_vec[j] - 1j * omega * sigma * az_tot[mj]
            p_ac += float(np.sum((np.abs(j_tot) ** 2 / sigma) * area_m2[mj]))
            area_j = float(np.sum(area_m2[mj]))
            p_dc += (abs(ij_target) ** 2) / (sigma * area_j)
        return p_ac, p_dc, p_ac / max(p_dc, 1e-30)

    p_ac_g, p_dc_g, fr_g = _solve_one(xfmr)
    if xfmr.gap_m > 1e-9:
        xfmr_0 = replace(xfmr, gap_m=0.0)
        _, _, fr_0 = _solve_one(xfmr_0)
    else:
        fr_0 = fr_g
    return GappedFringingFEMResult(
        freq_hz=freq_hz,
        gap_m=xfmr.gap_m,
        edge_clearance_m=xfmr.edge_clearance_m,
        mode=mode,
        fr_gapped=fr_g,
        fr_ungapped=fr_0,
        fringing_loss_ratio=fr_g / max(fr_0, 1e-12),
        p_ac_w_per_m=p_ac_g,
        p_dc_w_per_m=p_dc_g,
    )
