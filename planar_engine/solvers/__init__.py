"""Field-solver backends: built-in pure-Python 2D FEM & 3D PEEC/BEM (default) + optional native xfemm/FastHenry/FasterCap."""

from __future__ import annotations

from typing import Literal, Optional, Sequence

from ..models.geometry import InterleavedPlanarTransformer, PlanarSpiralInductor
from .fastercap import FasterCapResult, find_fastercap, run_fastercap
from .fasthenry import (
    FastHenryResult,
    TerminationGeometry,
    TerminationParasitics,
    default_termination_geometry,
    extract_termination_leakage_fasthenry,
    find_fasthenry,
    generate_spiral_fasthenry_inp,
    generate_termination_fasthenry_inp,
    generate_transformer_fasthenry_inp,
    run_fasthenry,
)
from .fem_core import FEMCoreResult, find_xfemm_binaries, solve_transformer_core_fem
from .py_fem_core import PlanarMesh2D, build_planar_core_mesh, solve_transformer_core_py_fem
from .py_peec import (
    PEECSegment,
    extract_capacitance_bem,
    extract_spiral_peec,
    extract_termination_leakage_peec,
    solve_peec_network,
)

SolverBackend = Literal["python", "native", "auto"]


def solve_core_fem(
    xfmr: InterleavedPlanarTransformer,
    freq_hz: float,
    v_pri_v: float,
    waveform: Literal["sinusoidal", "triangular", "trapezoidal"] = "triangular",
    duty_cycle: float = 0.5,
    include_short_circuit_leakage: bool = True,
    backend: SolverBackend = "python",
) -> FEMCoreResult:
    """Solve 2D planar core FEM using pure-Python P1 FEM (default) or native xfemm."""
    if backend == "native":
        return solve_transformer_core_fem(
            xfmr,
            freq_hz=freq_hz,
            v_pri_v=v_pri_v,
            waveform=waveform,
            duty_cycle=duty_cycle,
            include_short_circuit_leakage=include_short_circuit_leakage,
        )
    return solve_transformer_core_py_fem(
        xfmr,
        freq_hz=freq_hz,
        v_pri_v=v_pri_v,
        waveform=waveform,
        duty_cycle=duty_cycle,
        include_short_circuit_leakage=include_short_circuit_leakage,
    )


def extract_termination_parasitics(
    xfmr: InterleavedPlanarTransformer,
    freq_hz: float,
    geom: Optional[TerminationGeometry] = None,
    backend: SolverBackend = "python",
) -> TerminationParasitics:
    """Extract 3D external PCB termination parasitics using pure-Python PEEC (default) or native FastHenry."""
    if backend == "native":
        return extract_termination_leakage_fasthenry(xfmr, freq_hz=freq_hz, geom=geom)
    return extract_termination_leakage_peec(xfmr, freq_hz=freq_hz, geom=geom)


def extract_spiral_em(
    spiral: PlanarSpiralInductor,
    freqs_hz: Sequence[float],
    nwinc: Optional[int] = None,
    nhinc: Optional[int] = None,
    backend: SolverBackend = "python",
) -> FastHenryResult:
    """Extract 3D spiral L(f) and R_ac(f) using pure-Python PEEC (default) or native FastHenry.

    nwinc/nhinc None selects skin-depth-adaptive filaments (pure-Python PEEC); the native
    FastHenry deck then uses its own 5x3 default.
    """
    if backend == "native":
        f_min = min(freqs_hz)
        f_max = max(freqs_hz)
        inp = generate_spiral_fasthenry_inp(
            spiral,
            fmin_hz=f_min,
            fmax_hz=f_max,
            ndec=1.0,
            nwinc=5 if nwinc is None else nwinc,
            nhinc=3 if nhinc is None else nhinc,
        )
        return run_fasthenry(inp)
    return extract_spiral_peec(spiral, freqs_hz=freqs_hz, nwinc=nwinc, nhinc=nhinc)


def extract_capacitance(
    component: InterleavedPlanarTransformer | PlanarSpiralInductor,
    backend: SolverBackend = "python",
) -> FasterCapResult:
    """Extract 3D capacitance matrix using pure-Python panel BEM (default) or native FasterCap."""
    if backend == "native":
        return run_fastercap(component)
    return extract_capacitance_bem(component)


__all__ = [
    "FEMCoreResult",
    "FastHenryResult",
    "FasterCapResult",
    "PEECSegment",
    "PlanarMesh2D",
    "SolverBackend",
    "TerminationGeometry",
    "TerminationParasitics",
    "build_planar_core_mesh",
    "default_termination_geometry",
    "extract_capacitance",
    "extract_capacitance_bem",
    "extract_spiral_em",
    "extract_spiral_peec",
    "extract_termination_leakage_fasthenry",
    "extract_termination_leakage_peec",
    "extract_termination_parasitics",
    "find_fastercap",
    "find_fasthenry",
    "find_xfemm_binaries",
    "generate_spiral_fasthenry_inp",
    "generate_termination_fasthenry_inp",
    "generate_transformer_fasthenry_inp",
    "run_fastercap",
    "run_fasthenry",
    "solve_core_fem",
    "solve_peec_network",
    "solve_transformer_core_fem",
    "solve_transformer_core_py_fem",
]
