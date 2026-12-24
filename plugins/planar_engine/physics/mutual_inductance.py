"""Coil-array mutual inductance: exact 3D Neumann M_ij [H] and coupling k_ij matrices.

Computes the mutual inductance between arbitrary planar spiral coils (rectangular,
octagonal or circular; single- or multi-layer, series- or parallel-connected layers)
placed at arbitrary 3D centre positions, coplanar or stacked.

Physics
-------
* Each coil is discretised into straight centre-line filaments taken from
  ``PlanarSpiralInductor.centerline_segments_2d`` on every copper layer, with layer
  heights from ``PCBStackup.layer_z_centers_m``.
* Parallel filament pairs (the axis-aligned sides of rectangular spirals) use the
  closed-form Neumann integral ``F(u) = u*asinh(u/d) - sqrt(u^2 + d^2)``. The
  evaluation is symmetric to round-off, so ``M_ij == M_ji``.
* Non-parallel pairs (circular / octagonal approximations, rotated coils) use the
  exact inner line integral (asinh) with 16-point Gauss-Legendre quadrature on the
  outer segment.
* Series-connected layers: ``M = sum_a sum_b M_ab`` over all layer pairs.
  Parallel-connected (identical) layers: ``M = sum_a sum_b M_ab / (n_i * n_j)``.
* The diagonal ``M_ii`` is the coil self-inductance from the Greenhouse
  partial-inductance method (``compute_spiral_inductance_greenhouse``), matching the
  single-coil inductance reported elsewhere in the engine.

Sign convention
---------------
Every coil is wound in the same sense and its port polarity follows the drawn
centre-line direction. Two coplanar coils side by side therefore have ``M_ij < 0``
(the return flux of one threads the other backwards), while two coaxial coils
stacked along z have ``M_ij > 0``. Reversing one coil's terminals flips the sign of
its row and column.

Units: coil centres are given in millimetres; returned inductances are in henry.
Results assume an air core (no magnetic material, no nearby conductive planes).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..models.geometry import PlanarSpiralInductor
from .inductance import compute_spiral_inductance_greenhouse

MU_0 = 4.0e-7 * math.pi

Center = Union[Sequence[float], Tuple[float, ...]]
CoilSpec = Union[PlanarSpiralInductor, Sequence[PlanarSpiralInductor]]

_PARALLEL_TOL = 1e-9
_ORTHOGONAL_TOL = 1e-12


@dataclass
class MutualInductanceResult:
    """Mutual-inductance and coupling matrices of a coil array.

    Attributes
    ----------
    m_matrix_h : (N, N) ndarray
        Mutual inductance ``M_ij`` [H]; the diagonal holds the self-inductances ``L_ii``.
    k_matrix : (N, N) ndarray
        Coupling coefficients ``k_ij = M_ij / sqrt(L_i * L_j)``; the diagonal is 1.
    centers_mm : (N, 3) ndarray
        Coil centre coordinates [mm].
    self_inductances_h : (N,) ndarray
        Self-inductance of each coil [H].
    """

    m_matrix_h: np.ndarray
    k_matrix: np.ndarray
    centers_mm: np.ndarray
    self_inductances_h: np.ndarray

    @property
    def m_matrix_uh(self) -> np.ndarray:
        """Mutual-inductance matrix in microhenry."""
        return self.m_matrix_h * 1e6

    def to_dict(self) -> Dict[str, object]:
        return {
            "centers_mm": self.centers_mm.tolist(),
            "m_matrix_uh": self.m_matrix_uh.tolist(),
            "k_matrix": self.k_matrix.tolist(),
            "self_inductances_uh": (self.self_inductances_h * 1e6).tolist(),
        }


# ---------------------------------------------------------------------------
# Geometry discretisation
# ---------------------------------------------------------------------------

def _coil_filaments(coil: PlanarSpiralInductor) -> Tuple[np.ndarray, np.ndarray]:
    """(p0, p1) arrays of shape (S, 3) [m] for all filaments of one coil centred at the origin."""
    zs = coil.stackup.layer_z_centers_m()
    p0s: List[Tuple[float, float, float]] = []
    p1s: List[Tuple[float, float, float]] = []
    for li in range(coil.stackup.num_layers):
        z = float(zs[li])
        for (x0, y0), (x1, y1) in coil.centerline_segments_2d(li):
            if math.hypot(x1 - x0, y1 - y0) <= 1e-12:
                continue
            p0s.append((x0, y0, z))
            p1s.append((x1, y1, z))
    return np.asarray(p0s, dtype=float).reshape(-1, 3), np.asarray(p1s, dtype=float).reshape(-1, 3)


def _rotate_z(p: np.ndarray, deg: float) -> np.ndarray:
    if not deg:
        return p
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    out = p.copy()
    out[:, 0] = c * p[:, 0] - s * p[:, 1]
    out[:, 1] = s * p[:, 0] + c * p[:, 1]
    return out


def _as_centers(centers_mm: Sequence[Center]) -> np.ndarray:
    arr = np.zeros((len(centers_mm), 3), dtype=float)
    for i, c in enumerate(centers_mm):
        vals = tuple(float(v) for v in c)
        if len(vals) == 2:
            arr[i, :2] = vals
        elif len(vals) == 3:
            arr[i, :] = vals
        else:
            raise ValueError(f"coil centre {i} must be (x_mm, y_mm) or (x_mm, y_mm, z_mm)")
    if not np.all(np.isfinite(arr)):
        raise ValueError("coil centres must be finite numbers")
    return arr


def _as_coils(coils: CoilSpec, n: int) -> List[PlanarSpiralInductor]:
    if isinstance(coils, PlanarSpiralInductor):
        return [coils] * n
    lst = list(coils)
    if len(lst) != n:
        raise ValueError(f"got {len(lst)} coil geometries for {n} centres")
    for c in lst:
        if not isinstance(c, PlanarSpiralInductor):
            raise TypeError("coil geometries must be PlanarSpiralInductor instances")
    return lst


# ---------------------------------------------------------------------------
# Neumann kernels
# ---------------------------------------------------------------------------

def _parallel_sum(
    a0: np.ndarray, ua: np.ndarray, la: np.ndarray,
    b0: np.ndarray, b1: np.ndarray, lb: np.ndarray,
) -> float:
    """Sum of signed Neumann mutuals (without mu0/4pi) over parallel filament pairs."""
    # Direction sign from the unit tangents
    ub = (b1 - b0) / lb[:, None]
    sgn = np.einsum("pk,pk->p", ua, ub)
    # Project both b endpoints onto +ua measured from a0; order them along +ua.
    ta = np.einsum("pk,pk->p", b0 - a0, ua)
    tb = np.einsum("pk,pk->p", b1 - a0, ua)
    s_lo = np.minimum(ta, tb)
    d_vec = (b0 - a0) - ta[:, None] * ua
    d2 = np.maximum(np.einsum("pk,pk->p", d_vec, d_vec), 1e-30)

    def f(u: np.ndarray) -> np.ndarray:
        return u * np.arcsinh(u / np.sqrt(d2)) - np.sqrt(u * u + d2)

    val = f(s_lo + lb) - f(s_lo + lb - la) - f(s_lo) + f(s_lo - la)
    return float(np.sum(np.sign(sgn) * val))


_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)
_GL_X = 0.5 * (_GL_X + 1.0)
_GL_W = 0.5 * _GL_W


def _general_sum(
    a0: np.ndarray, ua: np.ndarray, la: np.ndarray,
    b0: np.ndarray, ub: np.ndarray, lb: np.ndarray,
) -> float:
    """Sum of signed Neumann mutuals (without mu0/4pi) over non-parallel filament pairs."""
    t = _GL_X[None, :] * la[:, None]                       # (P, G)
    r1 = a0[:, None, :] + t[..., None] * ua[:, None, :]    # (P, G, 3)
    d_vec = r1 - b0[:, None, :]
    proj = np.einsum("pgk,pk->pg", d_vec, ub)
    d2 = np.sum(d_vec * d_vec, axis=-1)
    perp = np.sqrt(np.maximum(d2 - proj * proj, 0.0))
    perp = np.maximum(perp, 1e-15)
    inner = np.arcsinh((lb[:, None] - proj) / perp) - np.arcsinh(-proj / perp)
    outer = inner @ _GL_W
    dot = np.einsum("pk,pk->p", ua, ub)
    return float(np.sum(dot * la * outer))


def neumann_mutual_filaments(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray, chunk: int = 200_000
) -> float:
    """Sum of Neumann mutual inductances [H] between every filament in A and every filament in B.

    ``a0, a1`` are (Na, 3) start/end points [m]; ``b0, b1`` are (Nb, 3).
    """
    a0 = np.asarray(a0, float).reshape(-1, 3)
    a1 = np.asarray(a1, float).reshape(-1, 3)
    b0 = np.asarray(b0, float).reshape(-1, 3)
    b1 = np.asarray(b1, float).reshape(-1, 3)
    if len(a0) == 0 or len(b0) == 0:
        return 0.0
    da, db = a1 - a0, b1 - b0
    la, lb = np.linalg.norm(da, axis=1), np.linalg.norm(db, axis=1)
    ua, ub = da / la[:, None], db / lb[:, None]

    dots = ua @ ub.T
    # Perpendicular filaments have dl1 . dl2 = 0, so their Neumann mutual is exactly zero.
    orth = np.abs(dots) <= _ORTHOGONAL_TOL
    par = (np.abs(np.abs(dots) - 1.0) < _PARALLEL_TOL) & ~orth
    total = 0.0
    ia, ib = np.nonzero(par)
    for s in range(0, len(ia), chunk):
        sa, sb = ia[s:s + chunk], ib[s:s + chunk]
        total += _parallel_sum(a0[sa], ua[sa], la[sa], b0[sb], b1[sb], lb[sb])
    ia, ib = np.nonzero(~par & ~orth)
    for s in range(0, len(ia), chunk):
        sa, sb = ia[s:s + chunk], ib[s:s + chunk]
        total += _general_sum(a0[sa], ua[sa], la[sa], b0[sb], ub[sb], lb[sb])
    return (MU_0 / (4.0 * math.pi)) * total


def _layer_factor(ci: PlanarSpiralInductor, cj: PlanarSpiralInductor) -> float:
    fi = 1.0 if ci.layers_in_series else float(ci.stackup.num_layers)
    fj = 1.0 if cj.layers_in_series else float(cj.stackup.num_layers)
    return 1.0 / (fi * fj)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def coil_pair_mutual_inductance(
    coil_i: PlanarSpiralInductor,
    center_i_mm: Center,
    coil_j: PlanarSpiralInductor,
    center_j_mm: Center,
    rotation_i_deg: float = 0.0,
    rotation_j_deg: float = 0.0,
) -> float:
    """Exact 3D Neumann mutual inductance ``M_ij`` [H] between two distinct coils.

    Centres are ``(x_mm, y_mm)`` or ``(x_mm, y_mm, z_mm)``. The z coordinate shifts the
    whole coil stack; layer heights inside a coil follow its own PCB stackup.
    Optional rotations turn a coil about its own vertical axis [deg].
    If both coils are identical and placed at the same position and rotation, the
    self-inductance is returned.
    """
    c = _as_centers([center_i_mm, center_j_mm]) * 1e-3
    if (
        np.allclose(c[0], c[1], atol=1e-12, rtol=0.0)
        and rotation_i_deg == rotation_j_deg
        and coil_i == coil_j
    ):
        return float(compute_spiral_inductance_greenhouse(coil_i)[0])
    a0, a1 = _coil_filaments(coil_i)
    b0, b1 = _coil_filaments(coil_j)
    a0 = _rotate_z(a0, rotation_i_deg) + c[0]
    a1 = _rotate_z(a1, rotation_i_deg) + c[0]
    b0 = _rotate_z(b0, rotation_j_deg) + c[1]
    b1 = _rotate_z(b1, rotation_j_deg) + c[1]
    return neumann_mutual_filaments(a0, a1, b0, b1) * _layer_factor(coil_i, coil_j)


def compute_mutual_matrices(
    coils: CoilSpec,
    centers_mm: Sequence[Center],
    rotations_deg: Optional[Sequence[float]] = None,
) -> MutualInductanceResult:
    """Compute the ``M_ij`` [H] and ``k_ij`` matrices for coils placed at ``centers_mm``.

    Parameters
    ----------
    coils : PlanarSpiralInductor or sequence of them
        One geometry shared by all coils, or one geometry per centre.
    centers_mm : sequence of (x_mm, y_mm) or (x_mm, y_mm, z_mm)
        Coil centre positions [mm].
    rotations_deg : optional sequence of float
        In-plane rotation of each coil about its own centre [deg].
    """
    centers = _as_centers(centers_mm)
    n = len(centers)
    if n == 0:
        raise ValueError("at least one coil centre is required")
    coil_list = _as_coils(coils, n)
    rots = [0.0] * n if rotations_deg is None else [float(r) for r in rotations_deg]
    if len(rots) != n:
        raise ValueError(f"got {len(rots)} rotations for {n} centres")

    fil_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    self_cache: Dict[int, float] = {}
    self_l = np.zeros(n)
    placed: List[Tuple[np.ndarray, np.ndarray]] = []
    cm = centers * 1e-3
    for i, c in enumerate(coil_list):
        key = id(c)
        if key not in fil_cache:
            fil_cache[key] = _coil_filaments(c)
            self_cache[key] = float(compute_spiral_inductance_greenhouse(c)[0])
        self_l[i] = self_cache[key]
        p0, p1 = fil_cache[key]
        placed.append((_rotate_z(p0, rots[i]) + cm[i], _rotate_z(p1, rots[i]) + cm[i]))

    m = np.zeros((n, n))
    np.fill_diagonal(m, self_l)
    pair_cache: Dict[tuple, float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            same_geom = coil_list[i] == coil_list[j]
            coincident = np.allclose(cm[i], cm[j], atol=1e-12, rtol=0.0) and rots[i] == rots[j]
            if coincident and same_geom:
                mij = float(self_l[i])
            else:
                d = cm[j] - cm[i]
                key = (
                    id(coil_list[i]), id(coil_list[j]), rots[j] - rots[i],
                    round(float(d[0]), 12), round(float(d[1]), 12), round(float(d[2]), 12),
                )
                # Rotations only matter individually for non-circular geometry; keep both.
                key = key + (rots[i],)
                if key in pair_cache:
                    mij = pair_cache[key]
                else:
                    a0, a1 = placed[i]
                    b0, b1 = placed[j]
                    mij = neumann_mutual_filaments(a0, a1, b0, b1) * _layer_factor(coil_list[i], coil_list[j])
                    pair_cache[key] = mij
            m[i, j] = mij
            m[j, i] = mij

    denom = np.sqrt(np.outer(self_l, self_l))
    k = np.divide(m, denom, out=np.zeros_like(m), where=denom > 0)
    return MutualInductanceResult(m_matrix_h=m, k_matrix=k, centers_mm=centers, self_inductances_h=self_l)


def compute_grid_mutual_matrix(
    coil_geom: PlanarSpiralInductor,
    rows: int,
    cols: int,
    pitch_x_mm: float,
    pitch_y_mm: Optional[float] = None,
    z_mm: float = 0.0,
) -> MutualInductanceResult:
    """Mutual-inductance matrices of a ``rows`` x ``cols`` coplanar array of identical coils.

    Coils are ordered row-major (index = row * cols + col) on a grid with pitch
    ``pitch_x_mm`` along columns and ``pitch_y_mm`` along rows (defaults to ``pitch_x_mm``).
    """
    rows, cols = int(rows), int(cols)
    if rows < 1 or cols < 1:
        raise ValueError("rows and cols must be >= 1")
    px = float(pitch_x_mm)
    py = px if pitch_y_mm is None else float(pitch_y_mm)
    if not (math.isfinite(px) and math.isfinite(py)) or px <= 0 or py <= 0:
        raise ValueError("pitch_x_mm and pitch_y_mm must be positive and finite")
    centers = [(c * px, r * py, float(z_mm)) for r in range(rows) for c in range(cols)]
    return compute_mutual_matrices(coil_geom, centers)


__all__ = [
    "MutualInductanceResult",
    "coil_pair_mutual_inductance",
    "compute_mutual_matrices",
    "compute_grid_mutual_matrix",
    "neumann_mutual_filaments",
]
