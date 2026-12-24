"""2D Magnetostatic & Eddy-Current FEM core solver adapter using native xfemm (fmesher + fsolver).

Builds the 2D planar E+E / matrix-cell cross-section (center leg, outer legs, backplates, air gap,
and interleaved copper winding layers), meshes with fmesher, solves with fsolver, and parses the
FEMM .ans solution directly in Python to extract:
  - Element-by-element magnetic flux density B(x, y) across all ferrite core triangles
  - Local iGSE core loss integrated over non-uniform B(x, y) (capturing corner flux crowding & gap fringing)
  - Flux crowding factor k_crowd = P_core_fem / P_core_uniform
  - 2D FEM magnetizing inductance L_m (with real 2D air-gap fringing)
  - 2D FEM short-circuit leakage inductance L_lk_2d (balanced opposite P/S MMF)
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from ..models.geometry import InterleavedPlanarTransformer, copper_resistivity
from ..physics.core_loss import build_flux_waveform, igse_pv_waveform

MU0 = 4.0e-7 * math.pi


@dataclass
class FEMCoreResult:
    """Result of a 2D xfemm magnetostatic/harmonic core cross-section solve."""
    core_name: str
    material_name: str
    freq_hz: float
    num_nodes: int
    num_triangles: int
    num_core_triangles: int
    b_avg_t: float
    b_p95_t: float
    b_max_t: float
    crowding_ratio_bmax_bavg: float
    p_core_uniform_w: float
    p_core_fem_w: float
    k_crowd_loss: float
    l_m_fem_h: float
    l_lk_2d_fem_h: Optional[float] = None
    core_area_m2: float = 0.0
    notes: str = ""


def find_xfemm_binaries() -> Tuple[Optional[str], Optional[str]]:
    """Locate native fmesher and fsolver binaries."""
    def _find(name: str) -> Optional[str]:
        from .discovery import find_tool

        return find_tool(name, (f"{name.upper()}_BIN", "FEMM_BIN", "XFEMM_BIN"))

    return _find("fmesher"), _find("fsolver")


def _build_polygon_fem_section(
    polygons: List[List[Tuple[float, float]]],
    boundary_segments: List[Tuple[Tuple[float, float], Tuple[float, float], int]],
    block_labels: List[Tuple[float, float, int, float, int, int, int]],
    materials: List[Dict[str, object]],
    circuits: List[Tuple[str, float]],
    depth_mm: float,
    freq_hz: float = 0.0,
) -> str:
    """Serialize a clean FEMM 4.0 .fem file for fmesher + fsolver (planar, millimeters)."""
    # Deduplicate vertices within 1e-6 mm
    nodes: List[Tuple[float, float]] = []
    node_map: Dict[Tuple[int, int], int] = {}

    def _add_node(x: float, y: float) -> int:
        key = (int(round(x * 1e5)), int(round(y * 1e5)))
        if key not in node_map:
            node_map[key] = len(nodes)
            nodes.append((x, y))
        return node_map[key]

    segments: List[Tuple[int, int, int]] = []  # (n0, n1, bdry_prop_1based_or_0)
    seg_seen: set[Tuple[int, int]] = set()

    def _add_seg(p0: Tuple[float, float], p1: Tuple[float, float], bdry: int = 0) -> None:
        i0 = _add_node(p0[0], p0[1])
        i1 = _add_node(p1[0], p1[1])
        if i0 == i1:
            return
        k = (min(i0, i1), max(i0, i1))
        if k in seg_seen:
            return
        seg_seen.add(k)
        segments.append((i0, i1, bdry))

    for p0, p1, bdry in boundary_segments:
        _add_seg(p0, p1, bdry)

    for poly in polygons:
        n = len(poly)
        for i in range(n):
            _add_seg(poly[i], poly[(i + 1) % n], 0)

    lines: List[str] = [
        "[Format]      =  4.0",
        f"[Frequency]   =  {freq_hz:.6g}",
        "[Precision]   =  1e-08",
        "[MinAngle]    =  30",
        f"[Depth]       =  {depth_mm:.6g}",
        "[LengthUnits] =  millimeters",
        "[ProblemType] =  planar",
        "[Coordinates] =  cartesian",
        "[ACSolver]    =  0",
        '[PrevSoln]    = ""',
        "[PrevType]    =  0",
        '[Comment]     =  "planar_engine 2D xfemm core model"',
        "[PointProps]  =  0",
        "[BdryProps]   = 1",
        "  <BeginBdry>",
        '    <BdryName> = "A0"',
        "    <BdryType> = 0",
        "    <A_0> = 0",
        "    <A_1> = 0",
        "    <A_2> = 0",
        "    <Phi> = 0",
        "    <c0> = 0",
        "    <c0i> = 0",
        "    <c1> = 0",
        "    <c1i> = 0",
        "    <Mu_ssd> = 0",
        "    <Sigma_ssd> = 0",
        "    <innerangle> = 0",
        "    <outerangle> = 0",
        "  <EndBdry>",
        f"[BlockProps]  = {len(materials)}",
    ]

    for mat in materials:
        lines.extend([
            "  <BeginBlock>",
            f'    <BlockName> = "{mat["name"]}"',
            f'    <Mu_x> = {mat["mu_r"]}',
            f'    <Mu_y> = {mat["mu_r"]}',
            "    <H_c> = 0",
            "    <H_cAngle> = 0",
            "    <J_re> = 0",
            "    <J_im> = 0",
            f'    <Sigma> = {mat.get("sigma_ms_m", 0.0)}',
            "    <d_lam> = 0",
            "    <Phi_h> = 0",
            "    <Phi_hx> = 0",
            "    <Phi_hy> = 0",
            "    <LamType> = 0",
            "    <LamFill> = 1",
            "    <NStrands> = 0",
            "    <WireD> = 0",
            "    <BHPoints> = 0",
            "  <EndBlock>",
        ])

    lines.append(f"[CircuitProps]  = {len(circuits)}")
    for cname, amps in circuits:
        lines.extend([
            "  <BeginCircuit>",
            f'    <CircuitName> = "{cname}"',
            f"    <TotalAmps_re> = {amps:.9g}",
            "    <TotalAmps_im> = 0",
            "    <CircuitType> = 1",
            "  <EndCircuit>",
        ])

    lines.append(f"[NumPoints] = {len(nodes)}")
    for x, y in nodes:
        lines.append(f"{x:.6f}\t{y:.6f}\t0\t0")

    lines.append(f"[NumSegments] = {len(segments)}")
    for i0, i1, bdry in segments:
        # n0 n1 maxseg bdry hidden group
        lines.append(f"{i0}\t{i1}\t-1\t{bdry}\t0\t0")

    lines.append("[NumArcSegments] = 0")
    lines.append("[NumHoles] = 0")
    lines.append(f"[NumBlockLabels] = {len(block_labels)}")
    for x, y, block_type_1based, mesh_size, in_circuit_1based, group, turns in block_labels:
        # x y blocktype meshsize incircuit magdir group turns isexternal
        lines.append(
            f"{x:.6f}\t{y:.6f}\t{block_type_1based}\t{mesh_size:.5g}\t{in_circuit_1based}\t0\t{group}\t{turns}\t0"
        )

    lines.append("")
    return "\n".join(lines)


def _e_core_half_polygon(
    a_mm: float,
    f_mm: float,
    bw_mm: float,
    hw_half_mm: float,
    h_back_mm: float,
    gap_half_mm: float,
    upper: bool,
) -> List[Tuple[float, float]]:
    """Build a closed 12-vertex non-self-intersecting E-core half polygon (upper or lower).

    Center leg is gapped by gap_half_mm from y=0; outer legs meet at y=0 (standard center-gapped E+E)
    or also gapped if matrix/distributed gap. We keep outer legs slightly separated by 0.02 mm only
    if needed to avoid zero-area degeneracies; here we gap center leg by gap_half_mm and meet outer legs at y=0.
    """
    x_outer = a_mm / 2.0
    x_win_out = f_mm / 2.0 + bw_mm
    x_win_in = f_mm / 2.0
    if x_outer <= x_win_out + 0.1:
        x_outer = x_win_out + max(f_mm / 2.0, 1.0)

    y_top = hw_half_mm + h_back_mm
    y_win = hw_half_mm
    y_cleg = gap_half_mm
    y_oleg = 0.01  # 10 um seam between upper & lower E halves keeps polygons cleanly disjoint

    pts = [
        (-x_outer, y_oleg),
        (-x_win_out, y_oleg),
        (-x_win_out, y_win),
        (-x_win_in, y_win),
        (-x_win_in, y_cleg),
        (x_win_in, y_cleg),
        (x_win_in, y_win),
        (x_win_out, y_win),
        (x_win_out, y_oleg),
        (x_outer, y_oleg),
        (x_outer, y_top),
        (-x_outer, y_top),
    ]
    if not upper:
        pts = [(x, -y) for (x, y) in reversed(pts)]
    return pts


def _parse_femm_ans(ans_path: Path, is_ac: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse a FEMM .ans solution file.

    Returns:
        coords_mm: (N, 2) float64 array of node (x, y) in mm
        az: (N,) float64 (or complex128 if is_ac) array of nodal magnetic vector potential A_z [Wb/m]
        tris: (M, 3) int32 array of 0-based vertex indices
        labels: (M,) int32 array of 0-based block label indices
    """
    lines = ans_path.read_text(encoding="utf-8", errors="replace").splitlines()
    sol_idx = -1
    for i, line in enumerate(lines):
        if line.strip() == "[Solution]":
            sol_idx = i
            break
    if sol_idx < 0:
        raise RuntimeError(f"No [Solution] section found in {ans_path}")

    n_nodes = int(lines[sol_idx + 1].strip())
    coords = np.zeros((n_nodes, 2), dtype=np.float64)
    az = np.zeros(n_nodes, dtype=np.complex128 if is_ac else np.float64)

    for k in range(n_nodes):
        parts = lines[sol_idx + 2 + k].split()
        coords[k, 0] = float(parts[0])
        coords[k, 1] = float(parts[1])
        if is_ac and len(parts) >= 4:
            az[k] = complex(float(parts[2]), float(parts[3]))
        else:
            az[k] = float(parts[2])

    tri_hdr = sol_idx + 2 + n_nodes
    n_tris = int(lines[tri_hdr].strip())
    tris = np.zeros((n_tris, 3), dtype=np.int32)
    labels = np.zeros(n_tris, dtype=np.int32)
    for k in range(n_tris):
        parts = lines[tri_hdr + 1 + k].split()
        tris[k, 0] = int(parts[0])
        tris[k, 1] = int(parts[1])
        tris[k, 2] = int(parts[2])
        labels[k] = int(parts[3])

    return coords, az, tris, labels


def _compute_element_b(
    coords_mm: np.ndarray,
    az: np.ndarray,
    tris: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (Bx, By, |B|, area_m2) on every linear triangular element from nodal A_z.

    For planar 2D magnetics, B = curl(A_z z_hat) => Bx = dA_z/dy, By = -dA_z/dx.
    """
    coords_m = coords_mm * 1e-3
    p0 = coords_m[tris[:, 0]]
    p1 = coords_m[tris[:, 1]]
    p2 = coords_m[tris[:, 2]]

    x0, y0 = p0[:, 0], p0[:, 1]
    x1, y1 = p1[:, 0], p1[:, 1]
    x2, y2 = p2[:, 0], p2[:, 1]

    two_a = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    area_m2 = 0.5 * np.abs(two_a)
    inv_2a = np.where(np.abs(two_a) > 1e-18, 1.0 / two_a, 0.0)

    a0 = az[tris[:, 0]]
    a1 = az[tris[:, 1]]
    a2 = az[tris[:, 2]]

    # Linear shape function gradients on triangle:
    # dA/dx = ((y1-y2)*a0 + (y2-y0)*a1 + (y0-y1)*a2) / (2A)
    # dA/dy = ((x2-x1)*a0 + (x0-x2)*a1 + (x1-x0)*a2) / (2A)
    da_dx = ((y1 - y2) * a0 + (y2 - y0) * a1 + (y0 - y1) * a2) * inv_2a
    da_dy = ((x2 - x1) * a0 + (x0 - x2) * a1 + (x1 - x0) * a2) * inv_2a

    bx = da_dy
    by = -da_dx
    b_mag = np.sqrt(np.abs(bx) ** 2 + np.abs(by) ** 2)
    return bx, by, b_mag, area_m2


def _run_xfemm_case(fem_text: str, stem: str = "core") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Write .fem file to a temp dir, run fmesher + fsolver, and parse .ans."""
    fmesher, fsolver = find_xfemm_binaries()
    if not fmesher or not fsolver:
        raise RuntimeError("xfemm binaries (fmesher/fsolver) not found on PATH.")

    with tempfile.TemporaryDirectory(prefix="planar_fem_") as tmp:
        tmp_path = Path(tmp)
        fem_file = tmp_path / f"{stem}.fem"
        fem_file.write_text(fem_text, encoding="utf-8")

        m_proc = subprocess.run(
            [fmesher, str(fem_file)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if m_proc.returncode != 0:
            raise RuntimeError(f"fmesher failed (rc={m_proc.returncode}): {m_proc.stderr or m_proc.stdout}")

        s_proc = subprocess.run(
            [fsolver, str(tmp_path / stem)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if s_proc.returncode != 0:
            raise RuntimeError(f"fsolver failed (rc={s_proc.returncode}): {s_proc.stderr or s_proc.stdout}")

        ans_file = tmp_path / f"{stem}.ans"
        if not ans_file.exists():
            raise RuntimeError(f"fsolver did not produce {ans_file.name}")

        is_ac = False
        for line in fem_text.splitlines()[:5]:
            if line.startswith("[Frequency]"):
                val = float(line.split("=")[1].strip())
                is_ac = val > 0.0
                break
        return _parse_femm_ans(ans_file, is_ac=is_ac)


def solve_transformer_core_fem(
    xfmr: InterleavedPlanarTransformer,
    freq_hz: float,
    v_pri_v: float,
    waveform: Literal["sinusoidal", "triangular", "trapezoidal"] = "triangular",
    duty_cycle: float = 0.5,
    include_short_circuit_leakage: bool = True,
    mesh_core_mm: float = 0.55,
    mesh_cu_mm: float = 0.30,
) -> FEMCoreResult:
    """Run live 2D xfemm FEM on a planar transformer core to quantify flux crowding, local iGSE loss, L_m, and L_lk.

    1) Open-circuit magnetostatic solve: excites primary winding with 1 A, scales the linear B(x,y)
       field so total center-leg flux matches the exact applied volt-seconds Phi_peak = V_cell / (k_f * f * N_p_cell),
       then integrates local iGSE core loss element-by-element across all ferrite triangles.
    2) Optional short-circuit leakage solve: excites primary (+1 A) and secondary (-N_p/N_s A) to extract
       2D window + gap-fringing leakage inductance L_lk_2d.
    """
    core = xfmr.core
    mat = xfmr.material
    if core.is_air or mat.is_air:
        raise ValueError("FEM core crowding solver requires a magnetic ferrite core, not AIR.")

    a_mm = core.a_m * 1e3
    f_mm = core.center_leg_w_m * 1e3
    bw_mm = core.window_w_m * 1e3
    hw_mm = core.window_h_m * 1e3
    hw_half_mm = hw_mm / 2.0
    depth_mm = core.center_leg_d_m * 1e3
    # Choose backplate thickness consistent with planar core geometry (typically ~F/2 to 0.65*F)
    h_back_mm = max(0.55 * f_mm, 1.5)
    gap_half_mm = max(xfmr.gap_m * 1e3 / 2.0, 0.01)

    upper_poly = _e_core_half_polygon(a_mm, f_mm, bw_mm, hw_half_mm, h_back_mm, gap_half_mm, upper=True)
    lower_poly = _e_core_half_polygon(a_mm, f_mm, bw_mm, hw_half_mm, h_back_mm, gap_half_mm, upper=False)

    # Outer air boundary box (3x core dimensions)
    bx_out = max(a_mm * 1.8, 25.0)
    by_out = max((hw_half_mm + h_back_mm) * 3.0, 20.0)
    outer_pts = [(-bx_out, -by_out), (bx_out, -by_out), (bx_out, by_out), (-bx_out, by_out)]
    bdry_segs = [(outer_pts[i], outer_pts[(i + 1) % 4], 1) for i in range(4)]

    # Build copper winding layer polygons inside left & right windows
    zs_m = xfmr.stackup.layer_z_centers_m()
    z_mid_m = 0.5 * (zs_m[0] + zs_m[-1]) if zs_m else 0.0
    # Center the PCB stackup vertically inside the winding window
    y_centers_mm = [(z - z_mid_m) * 1e3 for z in zs_m]
    # Keep winding layers strictly inside (-hw_half_mm + margin, +hw_half_mm - margin)
    y_span_max = max((abs(y) for y in y_centers_mm), default=0.0)
    max_allowed = max(hw_half_mm - 0.15, 0.2)
    y_scale = min(1.0, max_allowed / y_span_max) if y_span_max > 0 else 1.0

    cu_margin_mm = max(xfmr.edge_clearance_m * 1e3, 0.25)
    x_cu_in = f_mm / 2.0 + cu_margin_mm
    x_cu_out = f_mm / 2.0 + bw_mm - cu_margin_mm
    if x_cu_out <= x_cu_in + 0.3:
        x_cu_in = f_mm / 2.0 + 0.15
        x_cu_out = f_mm / 2.0 + bw_mm - 0.15

    # Group layers into primary and secondary blocks
    # Materials: 1=Air, 2=Ferrite, 3=Copper
    sigma_cu_ms_m = (1.0 / copper_resistivity(xfmr.temp_c)) * 1e-6  # MS/m
    materials = [
        {"name": "Air", "mu_r": 1.0, "sigma_ms_m": 0.0},
        {"name": mat.name, "mu_r": float(mat.mu_i), "sigma_ms_m": 0.0},
        {"name": "Copper", "mu_r": 1.0, "sigma_ms_m": sigma_cu_ms_m},
    ]

    n_p_cell = max(xfmr.turns_per_cell("P"), 1)
    n_s_cell = max(xfmr.turns_per_cell("S"), 1)

    p_layers = [i for i, ly in enumerate(xfmr.layers) if ly.role == "P"]
    s_layers = [i for i, ly in enumerate(xfmr.layers) if ly.role == "S"]
    # Turns per copper layer block (divided across parallel layers so total cell amp-turns = N_p_cell * I_p)
    turns_per_p_block = n_p_cell / max(len(p_layers), 1)
    turns_per_s_block = n_s_cell / max(len(s_layers), 1)

    def _assemble_and_solve(i_pri_a: float, i_sec_a: float, f_solve_hz: float = 0.0):
        polys: List[List[Tuple[float, float]]] = [upper_poly, lower_poly]
        labels: List[Tuple[float, float, int, float, int, int, int]] = []
        # Label 0: Upper core (Ferrite=2), group=10
        labels.append((0.0, hw_half_mm + 0.5 * h_back_mm, 2, mesh_core_mm, 0, 10, 0))
        # Label 1: Lower core (Ferrite=2), group=10
        labels.append((0.0, -(hw_half_mm + 0.5 * h_back_mm), 2, mesh_core_mm, 0, 10, 0))
        # Label 2: Outer Air (Air=1)
        labels.append((-bx_out + 1.0, by_out - 1.0, 1, max(a_mm * 0.18, 2.0), 0, 0, 0))

        # Circuits: 1=Pri_L (+), 2=Pri_R (-), 3=Sec_L (+), 4=Sec_R (-)
        circuits = [
            ("Pri_L", i_pri_a * turns_per_p_block),
            ("Pri_R", -i_pri_a * turns_per_p_block),
            ("Sec_L", i_sec_a * turns_per_s_block),
            ("Sec_R", -i_sec_a * turns_per_s_block),
        ]

        for idx, ly in enumerate(xfmr.layers):
            if ly.role not in ("P", "S"):
                continue
            yc = y_centers_mm[idx] * y_scale
            th_mm = max(xfmr.stackup.layer_thickness_m(idx) * 1e3, 0.05)
            # Ensure non-overlapping vertical thickness
            if len(y_centers_mm) > 1:
                min_pitch = min(
                    abs(y_centers_mm[j + 1] - y_centers_mm[j]) * y_scale
                    for j in range(len(y_centers_mm) - 1)
                )
                th_mm = min(th_mm, max(0.55 * min_pitch, 0.03))
            y0, y1 = yc - 0.5 * th_mm, yc + 0.5 * th_mm
            # Left window block
            polys.append([(-x_cu_out, y0), (-x_cu_in, y0), (-x_cu_in, y1), (-x_cu_out, y1)])
            # Right window block
            polys.append([(x_cu_in, y0), (x_cu_out, y0), (x_cu_out, y1), (x_cu_in, y1)])
            c_l = 1 if ly.role == "P" else 3
            c_r = 2 if ly.role == "P" else 4
            labels.append((-0.5 * (x_cu_in + x_cu_out), yc, 3, mesh_cu_mm, c_l, 20, 1))
            labels.append((0.5 * (x_cu_in + x_cu_out), yc, 3, mesh_cu_mm, c_r, 20, 1))

        fem_txt = _build_polygon_fem_section(
            polygons=polys,
            boundary_segments=bdry_segs,
            block_labels=labels,
            materials=materials,
            circuits=circuits,
            depth_mm=depth_mm,
            freq_hz=f_solve_hz,
        )
        return _run_xfemm_case(fem_txt, stem="planar_core")

    # --- 1) Open-circuit magnetostatic solve (I_pri = 1 A, I_sec = 0 A) ---
    coords_mm, az, tris, tri_labels = _assemble_and_solve(1.0, 0.0, f_solve_hz=0.0)
    bx, by, b_mag, area_m2 = _compute_element_b(coords_mm, az, tris)

    # Core triangles have block label 0 (upper core) or 1 (lower core)
    core_mask = (tri_labels == 0) | (tri_labels == 1)
    air_mask = ~core_mask

    # Compute total 2D magnetic energy per unit depth -> magnetizing inductance per cell
    mu_r_arr = np.where(core_mask, float(mat.mu_i), 1.0)
    w_mag_cell = 0.5 * float(np.sum((b_mag ** 2 / (MU0 * mu_r_arr)) * area_m2)) * core.center_leg_d_m
    l_m_cell_fem = 2.0 * w_mag_cell / (1.0 ** 2)
    l_m_fem = l_m_cell_fem * (
        xfmr.matrix_cells if xfmr.primary_cells_in_series else (1.0 / xfmr.matrix_cells)
    )

    # Compute actual center-leg average |B| in the 1 A solve to scale cleanly to operating volt-seconds
    # Target average core flux density B_nom = V_cell / (k_f * f * N_p_cell * A_e)
    v_cell = v_pri_v / (xfmr.matrix_cells if xfmr.primary_cells_in_series else 1.0)
    k_f = 4.44288 if waveform == "sinusoidal" else 4.0
    b_nom_t = v_cell / (k_f * freq_hz * n_p_cell * core.ae_m2) if (core.ae_m2 > 0 and freq_hz > 0) else 0.0

    # Measure mean |B_y| across the center-leg cross-section in the 1 A solve
    centroids_mm = coords_mm[tris].mean(axis=1)
    cleg_mask = core_mask & (np.abs(centroids_mm[:, 0]) <= 0.49 * f_mm) & (np.abs(centroids_mm[:, 1]) <= hw_half_mm)
    if np.any(cleg_mask):
        b_cleg_1a = float(np.average(np.abs(by[cleg_mask]), weights=area_m2[cleg_mask]))
    else:
        b_cleg_1a = float(np.average(b_mag[core_mask], weights=area_m2[core_mask]))

    scale = (b_nom_t / b_cleg_1a) if (b_cleg_1a > 1e-12 and b_nom_t > 0.0) else 0.0
    b_core_t = b_mag[core_mask] * scale
    area_core_m2 = area_m2[core_mask]
    total_core_area_2d = float(np.sum(area_core_m2))

    # Effective depth scaled so total 2D core volume equals published Ve_cell (preserves exact mass/volume)
    d_eff_m = core.ve_m3 / max(total_core_area_2d, 1e-12)
    vol_elem_m3 = area_core_m2 * d_eff_m

    # Uniform-B reference iGSE loss
    t_s, b_u = build_flux_waveform(freq_hz, b_nom_t, waveform=waveform, duty_cycle=duty_cycle)
    pv_uniform = igse_pv_waveform(mat, t_s, b_u, temp_c=xfmr.temp_c, band_freq_hz=freq_hz)
    p_core_uniform_w = pv_uniform * core.ve_m3 * xfmr.matrix_cells

    # Local element-by-element iGSE integration over non-uniform B(x,y)
    # Note: iGSE scales as B^beta for fixed waveform shape, so Pv(B_e) = Pv(B_nom) * (B_e / B_nom)^beta!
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

    # --- 2) Optional short-circuit leakage solve (balanced opposite MMF: N_p*I_p = -N_s*I_s) ---
    l_lk_2d_fem: Optional[float] = None
    if include_short_circuit_leakage:
        i_sec_sc = -(n_p_cell / max(n_s_cell, 1e-9)) * 1.0
        c_sc, az_sc, t_sc, lbl_sc = _assemble_and_solve(1.0, i_sec_sc, f_solve_hz=0.0)
        _, _, b_sc, a_sc = _compute_element_b(c_sc, az_sc, t_sc)
        core_mask_sc = (lbl_sc == 0) | (lbl_sc == 1)
        mu_r_sc = np.where(core_mask_sc, float(mat.mu_i), 1.0)
        # Leakage energy per unit depth integrated around the full winding MLT (not just core depth C!)
        # Window region carries leakage along the mean turn length (2 windows => half-MLT per window).
        w_lk_per_m = 0.5 * float(np.sum((b_sc ** 2 / (MU0 * mu_r_sc)) * a_sc))
        l_lk_cell = 2.0 * w_lk_per_m * (0.5 * core.mlt_m)
        l_lk_2d_fem = l_lk_cell * (
            xfmr.matrix_cells if xfmr.primary_cells_in_series else (1.0 / xfmr.matrix_cells)
        )

    return FEMCoreResult(
        core_name=core.name,
        material_name=mat.name,
        freq_hz=freq_hz,
        num_nodes=len(coords_mm),
        num_triangles=len(tris),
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
            f"xfemm 2D planar FEM ({len(tris)} tris, {int(np.sum(core_mask))} core tris), "
            f"beta={beta:.2f}, k_crowd={k_crowd_loss:.2f}x"
        ),
    )
