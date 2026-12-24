"""Via physics, thermal/ampacity, EM inductance, placement, and adversarial DRC/fab validation.

Covers both InterleavedPlanarTransformer and PlanarSpiralInductor:
- Barrel DC + AC resistance (temperature-dependent Cu resistivity, tubular skin effect vs. plating
  thickness, and parallel-array current crowding).
- Steady-state ampacity & temperature rise (IPC-2152 plated barrel) + Onderdonk 1 s fusing check.
- Analytical via-bank inductance (Goldfarb-Pucel self + Neumann mutual inductance matrix).
- Full geometric, fab, and electrical feasibility audit with actionable diagnostics.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

from ..models.geometry import (
    InterleavedPlanarTransformer,
    PCBStackup,
    PlanarSpiralInductor,
    copper_resistivity,
    skin_depth,
)

MU0 = 4.0 * math.pi * 1e-7
MIN_DRILL_TO_DRILL_M = 0.25e-3          # Standard PCB fab minimum drill wall-to-wall spacing [m]
MIN_CORE_EDGE_CLEARANCE_M = 0.50e-3     # KiCad default copper-to-Edge.Cuts clearance [m]
DEFAULT_ANNULAR_RING_M = 0.15e-3        # Default nominal annular ring when via_pad_m is omitted [m]
STANDARD_ASPECT_RATIO_WARN = 10.0       # >10:1 requires HDI / specialized plating
HARD_ASPECT_RATIO_LIMIT = 15.0          # >15:1 infeasible for standard through-hole plating
VIA_DT_WARN_C = 30.0                    # Steady-state via bank dT warning threshold [C]
VIA_DT_ERROR_C = 100.0                  # Steady-state via bank dT error/overload threshold [C]


@dataclass(frozen=True)
class ViaIssue:
    """Single actionable diagnostic from the via validation engine."""
    severity: Literal["error", "warning"]
    code: str
    message: str
    suggestion: str
    context: Dict[str, Union[float, int, str]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class ViaPhysicsResult:
    """Electrical, EM, and thermal metrics for one parallel via bank."""
    r_dc_ohm: float
    r_ac_ohm: float
    fr_ac: float
    k_crowd: float
    l_via_h: float
    p_loss_w: float
    i_rms_a: float
    i_per_via_a: float
    i_max_ipc2152_a: float
    delta_t_via_c: float
    i_fuse_1s_a: float
    min_vias_thermal: int
    num_vias: int
    length_m: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class ViaAuditReport:
    """Structured feasibility, geometric, fab, and thermal audit of a component's vias."""
    feasible: bool
    via_type: str
    via_drill_mm: float
    via_pad_mm: float
    annular_ring_mm: float
    via_plating_um: float
    board_thickness_mm: float
    aspect_ratio: float
    min_pitch_mm: float
    requested_vias: int
    max_vias_fit: int
    effective_vias: int
    pri_via_physics: Optional[ViaPhysicsResult] = None
    sec_via_physics: Optional[ViaPhysicsResult] = None
    issues: List[ViaIssue] = field(default_factory=list)

    @property
    def errors(self) -> List[ViaIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> List[ViaIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    def summary(self) -> str:
        status = "FEASIBLE" if self.feasible else "INFEASIBLE"
        parts = [
            f"Via Audit [{status}]: drill={self.via_drill_mm:.2f}mm, pad={self.via_pad_mm:.2f}mm, "
            f"AR={self.annular_ring_mm:.3f}mm, aspect={self.aspect_ratio:.1f}:1, "
            f"vias={self.requested_vias} (max_fit={self.max_vias_fit}), "
            f"errors={len(self.errors)}, warnings={len(self.warnings)}"
        ]
        for iss in self.issues:
            parts.append(f"  [{iss.severity.upper()}:{iss.code}] {iss.message} -> {iss.suggestion}")
        return "\n".join(parts)

    def to_dict(self) -> Dict[str, object]:
        return {
            "feasible": self.feasible,
            "via_type": self.via_type,
            "via_drill_mm": self.via_drill_mm,
            "via_pad_mm": self.via_pad_mm,
            "annular_ring_mm": self.annular_ring_mm,
            "via_plating_um": self.via_plating_um,
            "board_thickness_mm": self.board_thickness_mm,
            "aspect_ratio": self.aspect_ratio,
            "min_pitch_mm": self.min_pitch_mm,
            "requested_vias": self.requested_vias,
            "max_vias_fit": self.max_vias_fit,
            "effective_vias": self.effective_vias,
            "pri_via_physics": self.pri_via_physics.to_dict() if self.pri_via_physics else None,
            "sec_via_physics": self.sec_via_physics.to_dict() if self.sec_via_physics else None,
            "errors": [i.to_dict() for i in self.errors],
            "warnings": [i.to_dict() for i in self.warnings],
            "issues": [i.to_dict() for i in self.issues],
        }


class ViaDesignError(ValueError):
    """Raised when exporting or forcing an infeasible / DRC-violating via configuration."""

    def __init__(self, report: ViaAuditReport, prefix: str = "Via design is infeasible"):
        self.report = report
        err_lines = "; ".join(f"[{e.code}] {e.message} ({e.suggestion})" for e in report.errors)
        super().__init__(f"{prefix}: {err_lines}")


def effective_via_pad_m(stackup: PCBStackup) -> float:
    """Return explicit via pad diameter [m] or default fab-safe pad (drill + 2 * max(min_ar, 0.15mm))."""
    if stackup.via_pad_m is not None:
        return float(stackup.via_pad_m)
    ar = max(float(stackup.via_min_annular_ring_m), DEFAULT_ANNULAR_RING_M)
    return float(stackup.via_drill_m) + 2.0 * ar


def min_via_pitch_m(stackup: PCBStackup, pad_m: Optional[float] = None) -> float:
    """Minimum center-to-center pitch satisfying both pad-to-pad clearance and drill-to-drill wall limit."""
    p = effective_via_pad_m(stackup) if pad_m is None else float(pad_m)
    return max(p + float(stackup.via_clearance_m), float(stackup.via_drill_m) + MIN_DRILL_TO_DRILL_M)


def via_barrel_area_m2(via_drill_m: float, via_plating_m: float) -> float:
    """Cross-sectional copper area [m^2] of a plated-through-hole via barrel."""
    if not (math.isfinite(via_drill_m) and via_drill_m > 0.0):
        raise ValueError(f"via_drill_m must be positive and finite, got {via_drill_m}")
    if not (math.isfinite(via_plating_m) and via_plating_m > 0.0):
        raise ValueError(f"via_plating_m must be positive and finite, got {via_plating_m}")
    r_out = 0.5 * via_drill_m
    if via_plating_m >= r_out:
        # Solid copper filled barrel (caller should also audit PLATING_EXCEEDS_RADIUS if > r_out)
        return math.pi * r_out * r_out
    r_in = r_out - via_plating_m
    return math.pi * (r_out * r_out - r_in * r_in)


def via_skin_factor(via_plating_m: float, freq_hz: float, temp_c: float = 85.0) -> float:
    """AC-to-DC skin-effect resistance multiplier for a cylindrical via barrel wall.

    Uses the single-sided slab/tube Dowell function (magnetic field is zero inside the hollow
    bore and maximal on the outer barrel wall, m = 1). Approaches 1.0 when plating << delta
    and grows smoothly as plating / delta at multi-MHz frequencies.
    """
    if freq_hz <= 0.0 or via_plating_m <= 0.0:
        return 1.0
    delta = skin_depth(freq_hz, temp_c)
    d = via_plating_m / max(delta, 1e-9)
    if d <= 0.05:
        return 1.0
    if d > 40.0:
        return d
    m_term = (math.sinh(2.0 * d) + math.sin(2.0 * d)) / max(
        math.cosh(2.0 * d) - math.cos(2.0 * d), 1e-30
    )
    return max(1.0, d * m_term)


def via_array_crowding_factor(
    num_vias: int,
    pitch_m: float,
    via_drill_m: float,
    freq_hz: float,
) -> float:
    """Current-crowding resistance multiplier >= 1.0 for N parallel vias in a transition bank.

    At DC, current splits nearly evenly (mild geometric spreading). At MHz frequencies, mutual
    inductance causes outer vias to carry higher current density than center vias.
    """
    if num_vias <= 1:
        return 1.0
    f_mhz = max(freq_hz, 0.0) * 1e-6
    hf_weight = min(f_mhz, 10.0) / (1.0 + min(f_mhz, 10.0))
    spacing_factor = min(max(2.0 * via_drill_m / max(pitch_m, via_drill_m, 1e-6), 0.5), 2.0)
    return 1.0 + (0.04 + 0.14 * hf_weight) * math.log(float(num_vias)) * spacing_factor


def via_bank_inductance_h(
    length_m: float,
    via_drill_m: float,
    num_vias: int = 1,
    pitch_m: Optional[float] = None,
) -> float:
    """Analytical inductance [H] of a single via or linear array of N parallel vias.

    Self-inductance: Goldfarb & Pucel (1991) cylindrical via model.
    Mutual inductance between parallel vias at spacing d: Neumann parallel-wire formula.
    """
    if length_m <= 0.0 or via_drill_m <= 0.0 or num_vias <= 0:
        return 0.0
    h = float(length_m)
    r = 0.5 * float(via_drill_m)
    hyp_r = math.hypot(h, r)
    l_self = (MU0 / (2.0 * math.pi)) * (
        h * math.log((h + hyp_r) / max(r, 1e-9)) + 1.5 * (r - hyp_r)
    )
    l_self = max(l_self, 1e-13)
    if num_vias == 1:
        return l_self

    p = float(pitch_m) if (pitch_m is not None and pitch_m > via_drill_m) else (2.5 * via_drill_m)
    n = min(int(num_vias), 32)
    l_mat = np.full((n, n), l_self, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            d = abs(i - j) * p
            hyp_d = math.hypot(h, d)
            m_ij = (MU0 / (2.0 * math.pi)) * (
                h * math.log((h + hyp_d) / max(d, 1e-9)) - hyp_d + d
            )
            m_ij = max(0.0, min(m_ij, 0.95 * l_self))
            l_mat[i, j] = m_ij
            l_mat[j, i] = m_ij
    try:
        inv_l = np.linalg.inv(l_mat)
        l_eq = 1.0 / max(float(np.sum(inv_l)), 1e-18)
    except np.linalg.LinAlgError:
        l_eq = l_self / n
    if num_vias > n:
        l_eq *= (n / float(num_vias))
    return max(l_eq, 1e-14)


def compute_via_bank_physics(
    via_drill_m: float,
    via_plating_m: float,
    length_m: float,
    num_vias: int,
    i_rms_a: float,
    freq_hz: float,
    temp_c: float = 85.0,
    pitch_m: Optional[float] = None,
    dt_design_c: float = VIA_DT_WARN_C,
) -> ViaPhysicsResult:
    """Compute DC/AC resistance, inductance, IPC-2152 ampacity, dT rise, and Onderdonk fusing current."""
    if num_vias <= 0:
        raise ValueError("num_vias must be >= 1 for compute_via_bank_physics")
    area_m2 = via_barrel_area_m2(via_drill_m, via_plating_m)
    rho = copper_resistivity(temp_c)
    r_dc = (rho * max(length_m, 0.0)) / (area_m2 * num_vias)

    eff_pitch = pitch_m if (pitch_m is not None and pitch_m > 0.0) else max(2.5 * via_drill_m, via_drill_m + 0.3e-3)
    f_skin = via_skin_factor(via_plating_m, freq_hz, temp_c)
    k_crowd = via_array_crowding_factor(num_vias, eff_pitch, via_drill_m, freq_hz)
    fr_ac = f_skin * k_crowd
    r_ac = r_dc * fr_ac

    l_via = via_bank_inductance_h(length_m, via_drill_m, num_vias=num_vias, pitch_m=eff_pitch)
    i_abs = abs(float(i_rms_a))
    p_loss = (i_abs * i_abs) * r_ac

    # IPC-2152 plane-sunk plated via barrel ampacity: I = 0.048 * dT^0.44 * A_mils2^0.725
    # (Matches Saturn PCB / IPC-2152 for short PTH vias thermally sunk to 1-4 oz Cu planes)
    a_mils2 = area_m2 / (25.4e-6 ** 2)
    i_single_dt = 0.048 * (dt_design_c ** 0.44) * (a_mils2 ** 0.725)
    # Effective bank ampacity derated by AC skin/crowding sqrt(fr_ac)
    derate = 1.0 / math.sqrt(max(fr_ac, 1.0))
    i_bank_max = i_single_dt * num_vias * derate
    if i_abs <= 0.0:
        dt_via = 0.0
    elif i_bank_max <= 1e-12:
        dt_via = 1e6
    else:
        ratio = i_abs / i_bank_max
        dt_via = min(dt_design_c * (ratio ** (1.0 / 0.44)), 1e6)

    # Onderdonk 1-second fusing current for copper (T_melt = 1083 C)
    a_cmils = area_m2 / (math.pi * (0.5 * 25.4e-6) ** 2)
    t0 = min(max(float(temp_c), -40.0), 300.0)
    onderdonk_factor = math.sqrt(math.log10((1083.0 - t0) / (234.0 + t0) + 1.0) / 33.0)
    i_fuse_single_1s = a_cmils * onderdonk_factor
    i_fuse_bank_1s = i_fuse_single_1s * num_vias * derate

    min_vias_thermal = (
        int(math.ceil(i_abs / max(i_single_dt * derate, 1e-9)))
        if i_abs > 0.0
        else 1
    )

    return ViaPhysicsResult(
        r_dc_ohm=r_dc,
        r_ac_ohm=r_ac,
        fr_ac=fr_ac,
        k_crowd=k_crowd,
        l_via_h=l_via,
        p_loss_w=p_loss,
        i_rms_a=i_abs,
        i_per_via_a=i_abs / num_vias,
        i_max_ipc2152_a=i_bank_max,
        delta_t_via_c=dt_via,
        i_fuse_1s_a=i_fuse_bank_1s,
        min_vias_thermal=max(min_vias_thermal, 1),
        num_vias=num_vias,
        length_m=length_m,
    )


def _audit_common_stackup(
    stackup: PCBStackup,
    issues: List[ViaIssue],
) -> Tuple[float, float, float, float, float]:
    """Validate stackup-level via fab parameters. Returns (drill_m, pad_m, ar_m, aspect_ratio, min_pitch_m)."""
    drill = float(stackup.via_drill_m)
    plating = float(stackup.via_plating_m)
    pad = effective_via_pad_m(stackup)
    ar = 0.5 * (pad - drill)
    board_t = float(stackup.total_thickness_m)
    aspect = board_t / max(drill, 1e-9)
    pitch = min_via_pitch_m(stackup, pad)

    if not math.isfinite(drill) or drill <= 0.0:
        issues.append(ViaIssue(
            severity="error",
            code="INVALID_VIA_DRILL",
            message=f"Via drill diameter ({drill*1e3:.3f} mm) must be positive and finite.",
            suggestion="Set via_drill_m between 0.15 mm and 0.60 mm (0.30 mm is standard).",
            context={"via_drill_mm": drill * 1e3},
        ))
    if not math.isfinite(plating) or plating <= 0.0:
        issues.append(ViaIssue(
            severity="error",
            code="INVALID_VIA_PLATING",
            message=f"Via barrel plating thickness ({plating*1e6:.1f} um) must be positive.",
            suggestion="Set via_plating_m to 20–25 um (IPC-6012 Class 2 standard).",
            context={"via_plating_um": plating * 1e6},
        ))
    elif plating >= 0.5 * drill:
        issues.append(ViaIssue(
            severity="error",
            code="PLATING_EXCEEDS_RADIUS",
            message=(
                f"Via plating thickness ({plating*1e6:.1f} um) >= drill radius "
                f"({0.5*drill*1e6:.1f} um); plated barrel wall cannot exceed hole radius."
            ),
            suggestion="Reduce via_plating_m to 20–35 um or increase via_drill_m.",
            context={"via_plating_um": plating * 1e6, "drill_radius_um": 0.5 * drill * 1e6},
        ))
    elif plating < 15.0e-6:
        issues.append(ViaIssue(
            severity="warning",
            code="THIN_VIA_PLATING",
            message=f"Via plating ({plating*1e6:.1f} um) is below IPC-6012 Class 2 minimum (20 um).",
            suggestion="Specify >= 20–25 um plating for reliable power-electronics thermal cycling.",
            context={"via_plating_um": plating * 1e6},
        ))

    if not math.isfinite(pad) or pad <= drill:
        issues.append(ViaIssue(
            severity="error",
            code="VIA_PAD_LEQ_DRILL",
            message=f"Via pad diameter ({pad*1e3:.3f} mm) must exceed via drill ({drill*1e3:.3f} mm).",
            suggestion=f"Increase via_pad_m to at least {(drill + 2*stackup.via_min_annular_ring_m)*1e3:.2f} mm.",
            context={"via_pad_mm": pad * 1e3, "via_drill_mm": drill * 1e3},
        ))
    elif ar < stackup.via_min_annular_ring_m - 1e-9:
        issues.append(ViaIssue(
            severity="error",
            code="ANNULAR_RING_TOO_SMALL",
            message=(
                f"Via annular ring ({ar*1e3:.3f} mm) is below fab minimum "
                f"({stackup.via_min_annular_ring_m*1e3:.3f} mm)."
            ),
            suggestion=(
                f"Increase via_pad_m to >= {(drill + 2*stackup.via_min_annular_ring_m)*1e3:.2f} mm "
                f"or reduce via_drill_m."
            ),
            context={"annular_ring_mm": ar * 1e3, "min_annular_ring_mm": stackup.via_min_annular_ring_m * 1e3},
        ))

    if stackup.via_type == "microvia":
        uv_aspect = float(stackup.dielectric_thickness_m) / max(drill, 1e-9)
        if uv_aspect > 1.5:
            issues.append(ViaIssue(
                severity="error",
                code="MICROVIA_ASPECT_RATIO",
                message=f"Microvia aspect ratio ({uv_aspect:.2f}:1) exceeds 1.5:1 laser-drill limit.",
                suggestion="Reduce dielectric_thickness_m (<= 0.10 mm) or increase microvia drill.",
                context={"microvia_aspect_ratio": uv_aspect},
            ))
        elif uv_aspect > 1.0:
            issues.append(ViaIssue(
                severity="warning",
                code="MICROVIA_ASPECT_RATIO_HIGH",
                message=f"Microvia aspect ratio ({uv_aspect:.2f}:1) exceeds 1.0:1 IPC-2226 guideline.",
                suggestion="Keep dielectric thickness <= drill diameter for high-reliability microvias.",
                context={"microvia_aspect_ratio": uv_aspect},
            ))
    else:
        if aspect > HARD_ASPECT_RATIO_LIMIT:
            issues.append(ViaIssue(
                severity="error",
                code="ASPECT_RATIO_IMPOSSIBLE",
                message=(
                    f"Through-hole via aspect ratio {aspect:.1f}:1 (board {board_t*1e3:.2f} mm / "
                    f"drill {drill*1e3:.2f} mm) exceeds {HARD_ASPECT_RATIO_LIMIT:.0f}:1 fab limit."
                ),
                suggestion=(
                    f"Increase via_drill_m to >= {board_t/10.0*1e3:.2f} mm, reduce board thickness, "
                    f"or switch to blind/buried vias."
                ),
                context={"aspect_ratio": aspect, "board_thickness_mm": board_t * 1e3, "via_drill_mm": drill * 1e3},
            ))
        elif aspect > STANDARD_ASPECT_RATIO_WARN:
            issues.append(ViaIssue(
                severity="warning",
                code="ASPECT_RATIO_HIGH",
                message=(
                    f"Via aspect ratio {aspect:.1f}:1 exceeds standard {STANDARD_ASPECT_RATIO_WARN:.0f}:1 "
                    f"plating limit (requires HDI/advanced fab)."
                ),
                suggestion=f"Increase via_drill_m to >= {board_t/10.0*1e3:.2f} mm for standard fab.",
                context={"aspect_ratio": aspect},
            ))

    if stackup.vias_per_transition < 0:
        issues.append(ViaIssue(
            severity="error",
            code="NEGATIVE_VIA_COUNT",
            message=f"vias_per_transition ({stackup.vias_per_transition}) cannot be negative.",
            suggestion="Set vias_per_transition >= 1.",
            context={"vias_per_transition": stackup.vias_per_transition},
        ))

    return drill, pad, ar, aspect, pitch


def _check_thermal_issues(
    label: str,
    phys: ViaPhysicsResult,
    max_vias_fit: int,
    issues: List[ViaIssue],
) -> None:
    if phys.i_rms_a <= 0.0:
        return
    if phys.i_rms_a >= 0.8 * phys.i_fuse_1s_a:
        issues.append(ViaIssue(
            severity="error",
            code="VIA_FUSING_HAZARD",
            message=(
                f"{label} via bank carries {phys.i_rms_a:.1f} A across {phys.num_vias} via(s), "
                f"approaching/exceeding Onderdonk 1 s fusing current ({phys.i_fuse_1s_a:.1f} A)."
            ),
            suggestion=(
                f"Need >= {phys.min_vias_thermal} vias (max_fit={max_vias_fit}), larger via_drill_m, "
                f"more parallel layers, or lower current."
            ),
            context={"i_rms_a": phys.i_rms_a, "i_fuse_1s_a": phys.i_fuse_1s_a, "min_vias_thermal": phys.min_vias_thermal},
        ))
    elif phys.min_vias_thermal > max_vias_fit and phys.delta_t_via_c > VIA_DT_ERROR_C:
        issues.append(ViaIssue(
            severity="error",
            code="VIA_THERMAL_INFEASIBLE",
            message=(
                f"{label} current ({phys.i_rms_a:.1f} A) requires >= {phys.min_vias_thermal} vias "
                f"(est. dT={phys.delta_t_via_c:.0f} C with {phys.num_vias} vias), "
                f"exceeding geometric landing capacity ({max_vias_fit} vias)."
            ),
            suggestion="Use a larger core/landing zone, add parallel copper layers, increase via_drill_m, or reduce current.",
            context={"i_rms_a": phys.i_rms_a, "min_vias_thermal": phys.min_vias_thermal, "max_vias_fit": max_vias_fit, "delta_t_c": phys.delta_t_via_c},
        ))
    elif phys.delta_t_via_c > VIA_DT_ERROR_C:
        issues.append(ViaIssue(
            severity="error",
            code="VIA_AMPACITY_OVERLOAD",
            message=(
                f"{label} via bank ({phys.num_vias} vias at {phys.i_per_via_a:.2f} A/via) exceeds "
                f"IPC-2152 thermal limit (est. dT={phys.delta_t_via_c:.1f} C > {VIA_DT_ERROR_C:.0f} C; "
                f"30 C rating is {phys.i_max_ipc2152_a:.1f} A)."
            ),
            suggestion=f"Increase vias_per_transition to >= {phys.min_vias_thermal} (up to {max_vias_fit} fit) or increase via_drill_m.",
            context={"i_rms_a": phys.i_rms_a, "delta_t_c": phys.delta_t_via_c, "min_vias_thermal": phys.min_vias_thermal},
        ))
    elif phys.delta_t_via_c > VIA_DT_WARN_C:
        issues.append(ViaIssue(
            severity="warning",
            code="VIA_THERMAL_HIGH",
            message=(
                f"{label} via bank ({phys.num_vias} vias at {phys.i_per_via_a:.2f} A/via) runs warm "
                f"(est. dT={phys.delta_t_via_c:.1f} C > {VIA_DT_WARN_C:.0f} C)."
            ),
            suggestion=f"Consider increasing vias_per_transition to {phys.min_vias_thermal} for <30 C rise.",
            context={"delta_t_c": phys.delta_t_via_c, "min_vias_thermal": phys.min_vias_thermal},
        ))


def transformer_transition_z_spans_m(xfmr: InterleavedPlanarTransformer) -> Tuple[List[float], List[float]]:
    """Compute actual z-spans [m] between consecutive primary and secondary layer transitions."""
    zs = xfmr.stackup.layer_z_centers_m()
    pri_by_group: Dict[int, List[float]] = {}
    sec_by_group: Dict[int, List[float]] = {}
    for idx, lyr in enumerate(xfmr.layers):
        if lyr.role == "P":
            pri_by_group.setdefault(lyr.parallel_group, []).append(zs[idx])
        elif lyr.role == "S":
            sec_by_group.setdefault(lyr.parallel_group, []).append(zs[idx])

    def _spans(by_grp: Dict[int, List[float]]) -> List[float]:
        spans: List[float] = []
        # Parallel layer stitching within a group (topmost to bottommost in that group)
        for zlist in by_grp.values():
            if len(zlist) > 1:
                spans.append(max(zlist) - min(zlist))
        # Series transitions between consecutive groups
        ordered = [by_grp[g] for g in sorted(by_grp.keys())]
        for a, b in zip(ordered[:-1], ordered[1:]):
            spans.append(abs(sum(b) / len(b) - sum(a) / len(a)))
        return spans

    return _spans(pri_by_group), _spans(sec_by_group)


def audit_transformer_vias(
    xfmr: InterleavedPlanarTransformer,
    freq_hz: float = 1.0e6,
    i_pri_rms_a: float = 0.0,
    i_sec_rms_a: Optional[float] = None,
) -> ViaAuditReport:
    """Run full geometric, fab, electrical, and thermal via audit on an InterleavedPlanarTransformer."""
    issues: List[ViaIssue] = []
    st = xfmr.stackup

    if not math.isfinite(freq_hz) or freq_hz <= 0.0:
        issues.append(ViaIssue(
            severity="error",
            code="INVALID_FREQUENCY",
            message=f"Operating frequency ({freq_hz}) must be positive and finite.",
            suggestion="Specify freq_hz > 0 (e.g. 100e3 to 10e6 Hz).",
            context={"freq_hz": float(freq_hz)},
        ))
    if not math.isfinite(i_pri_rms_a) or i_pri_rms_a < 0.0:
        issues.append(ViaIssue(
            severity="error",
            code="NEGATIVE_CURRENT",
            message=f"Primary RMS current ({i_pri_rms_a} A) cannot be negative or non-finite.",
            suggestion="Provide a non-negative RMS current magnitude i_pri_rms_a >= 0.",
            context={"i_pri_rms_a": float(i_pri_rms_a)},
        ))
    if i_sec_rms_a is not None and (not math.isfinite(i_sec_rms_a) or i_sec_rms_a < 0.0):
        issues.append(ViaIssue(
            severity="error",
            code="NEGATIVE_CURRENT",
            message=f"Secondary RMS current ({i_sec_rms_a} A) cannot be negative or non-finite.",
            suggestion="Provide a non-negative RMS current magnitude i_sec_rms_a >= 0.",
            context={"i_sec_rms_a": float(i_sec_rms_a)},
        ))

    drill, pad, ar, aspect, pitch = _audit_common_stackup(st, issues)

    pri_layers = [l for l in xfmr.layers if l.role == "P"]
    sec_layers = [l for l in xfmr.layers if l.role == "S"]
    needs_pri_vias = len(pri_layers) > 1
    needs_sec_vias = len(sec_layers) > 1
    needs_any_vias = needs_pri_vias or needs_sec_vias

    if st.num_layers == 1 and st.vias_per_transition > 0:
        issues.append(ViaIssue(
            severity="warning",
            code="SINGLE_LAYER_NO_STITCHING",
            message="Single-layer PCB (num_layers=1) has no inter-layer stitching transitions.",
            suggestion="Use num_layers >= 2 for interleaved multi-layer planar transformers.",
            context={"num_layers": 1},
        ))
    if needs_any_vias and st.vias_per_transition == 0:
        issues.append(ViaIssue(
            severity="error",
            code="ZERO_VIAS_FOR_TRANSITION",
            message="Multi-layer winding requires inter-layer transitions, but vias_per_transition=0.",
            suggestion="Set vias_per_transition >= 1 (typically 2–8 for power windings).",
            context={"vias_per_transition": 0},
        ))

    # Available segregated transition-bank width outside core window (along x on -y for P, +y for S)
    # Each bank spans across one half of the core width (from center-leg edge across the window),
    # safely clear of the outer-leg slots and the center-leg slot.
    bank_span_m = max(xfmr.core.center_leg_w_m + 2.0 * xfmr.core.window_w_m - 2.0 * MIN_CORE_EDGE_CLEARANCE_M, 0.0)
    # Each bank has two terminals (start & finish) so one transition bank gets up to ~40% of span
    avail_bank_w_m = max(0.40 * bank_span_m, 0.0)
    if pitch > 0.0 and avail_bank_w_m >= pad:
        max_vias_fit = 1 + int(math.floor((avail_bank_w_m - pad) / pitch))
    else:
        max_vias_fit = 0

    req_vias = max(int(st.vias_per_transition), 0)
    if needs_any_vias and req_vias > max_vias_fit:
        issues.append(ViaIssue(
            severity="error",
            code="VIA_ARRAY_OVERFLOW",
            message=(
                f"Requested {req_vias} vias per transition at {pitch*1e3:.2f} mm min pitch "
                f"(pad {pad*1e3:.2f} mm + clearance) overflows available {avail_bank_w_m*1e3:.2f} mm "
                f"landing zone (max {max_vias_fit} vias fit)."
            ),
            suggestion=(
                f"Reduce vias_per_transition to <= {max(max_vias_fit, 1)}, reduce via_drill_m/via_pad_m, "
                f"or select a larger core."
            ),
            context={"requested_vias": req_vias, "max_vias_fit": max_vias_fit, "avail_bank_w_mm": avail_bank_w_m * 1e3},
        ))

    # Trace width check against via pad
    active_layers = pri_layers + sec_layers
    if active_layers and needs_any_vias:
        min_trace_w = min(xfmr.effective_trace_width_m(l) for l in active_layers)
        if pad > min_trace_w + 1e-9:
            min_spacing = min(l.trace_spacing_m for l in active_layers)
            overhang = 0.5 * (pad - min_trace_w)
            if overhang > max(min_spacing - st.via_clearance_m, 0.0) + 1e-9 and st.via_pad_m is not None:
                issues.append(ViaIssue(
                    severity="warning",
                    code="VIA_PAD_WIDER_THAN_TRACE",
                    message=(
                        f"Via pad ({pad*1e3:.2f} mm) is wider than narrowest winding trace "
                        f"({min_trace_w*1e3:.2f} mm); vias must be placed on external landing pads "
                        f"outside the turn pitch."
                    ),
                    suggestion="Place stitching vias in external landing zone (done automatically by exporter) or reduce via_drill_m.",
                    context={"via_pad_mm": pad * 1e3, "min_trace_w_mm": min_trace_w * 1e3},
                ))

    # Core slot clearance check on edge_clearance_m
    slot_half_overhang = 0.5 * (xfmr.core.slot_clearance_x_m - xfmr.core.center_leg_w_m)
    cu_to_slot = xfmr.edge_clearance_m - slot_half_overhang
    if cu_to_slot < 0.15e-3:
        issues.append(ViaIssue(
            severity="warning",
            code="VIA_CORE_SLOT_CLEARANCE",
            message=(
                f"Winding edge_clearance_m ({xfmr.edge_clearance_m*1e3:.2f} mm) leaves only "
                f"{cu_to_slot*1e3:.2f} mm to the routed center-leg slot (fab min ~0.25–0.50 mm)."
            ),
            suggestion="Increase edge_clearance_m to >= 0.70 mm for standard 0.50 mm copper-to-edge DRC.",
            context={"cu_to_slot_mm": cu_to_slot * 1e3},
        ))

    # Physics & thermal checks
    pri_phys: Optional[ViaPhysicsResult] = None
    sec_phys: Optional[ViaPhysicsResult] = None
    has_geom_fatal = any(
        i.code in ("INVALID_VIA_DRILL", "INVALID_VIA_PLATING", "PLATING_EXCEEDS_RADIUS", "NEGATIVE_VIA_COUNT")
        for i in issues
    )
    if not has_geom_fatal and req_vias >= 1 and freq_hz > 0.0 and i_pri_rms_a >= 0.0:
        pri_spans, sec_spans = transformer_transition_z_spans_m(xfmr)
        i_p_cell = i_pri_rms_a / (1.0 if xfmr.primary_cells_in_series else max(xfmr.matrix_cells, 1))
        if pri_spans:
            pri_phys = compute_via_bank_physics(
                via_drill_m=drill,
                via_plating_m=st.via_plating_m,
                length_m=max(pri_spans),
                num_vias=req_vias,
                i_rms_a=i_p_cell,
                freq_hz=freq_hz,
                temp_c=xfmr.temp_c,
                pitch_m=pitch,
            )
            _check_thermal_issues("Primary", pri_phys, max_vias_fit, issues)

        if i_sec_rms_a is not None and i_sec_rms_a >= 0.0:
            i_s_tot = i_sec_rms_a
        else:
            i_s_tot = i_pri_rms_a * xfmr.turns_ratio
        i_s_cell = i_s_tot / (max(xfmr.matrix_cells, 1) if xfmr.secondary_cells_in_parallel else 1.0)
        if sec_spans:
            n_sec_vias = max(req_vias * 2, 4)
            sec_phys = compute_via_bank_physics(
                via_drill_m=drill,
                via_plating_m=st.via_plating_m,
                length_m=max(sec_spans),
                num_vias=n_sec_vias,
                i_rms_a=i_s_cell,
                freq_hz=freq_hz,
                temp_c=xfmr.temp_c,
                pitch_m=pitch,
            )
            # Secondary busbar termination can accommodate up to 2 staggered rows of stitching vias
            _check_thermal_issues("Secondary", sec_phys, max_vias_fit * 2, issues)

    feasible = not any(i.severity == "error" for i in issues)
    return ViaAuditReport(
        feasible=feasible,
        via_type=st.via_type,
        via_drill_mm=drill * 1e3,
        via_pad_mm=pad * 1e3,
        annular_ring_mm=ar * 1e3,
        via_plating_um=float(st.via_plating_m) * 1e6,
        board_thickness_mm=st.total_thickness_m * 1e3,
        aspect_ratio=aspect,
        min_pitch_mm=pitch * 1e3,
        requested_vias=req_vias,
        max_vias_fit=max_vias_fit,
        effective_vias=min(req_vias, max_vias_fit) if needs_any_vias else 0,
        pri_via_physics=pri_phys,
        sec_via_physics=sec_phys,
        issues=issues,
    )


def audit_spiral_vias(
    spiral: PlanarSpiralInductor,
    freq_hz: float = 1.0e6,
    i_rms_a: float = 0.0,
) -> ViaAuditReport:
    """Run full geometric, fab, electrical, and thermal via audit on a PlanarSpiralInductor."""
    issues: List[ViaIssue] = []
    st = spiral.stackup

    if not math.isfinite(freq_hz) or freq_hz <= 0.0:
        issues.append(ViaIssue(
            severity="error",
            code="INVALID_FREQUENCY",
            message=f"Operating frequency ({freq_hz}) must be positive and finite.",
            suggestion="Specify freq_hz > 0 (e.g. 100e3 to 50e6 Hz).",
            context={"freq_hz": float(freq_hz)},
        ))
    if not math.isfinite(i_rms_a) or i_rms_a < 0.0:
        issues.append(ViaIssue(
            severity="error",
            code="NEGATIVE_CURRENT",
            message=f"Spiral RMS current ({i_rms_a} A) cannot be negative or non-finite.",
            suggestion="Provide a non-negative RMS current magnitude i_rms_a >= 0.",
            context={"i_rms_a": float(i_rms_a)},
        ))

    drill, pad, ar, aspect, pitch = _audit_common_stackup(st, issues)

    needs_vias = st.num_layers > 1
    if st.num_layers == 1 and st.vias_per_transition > 0:
        issues.append(ViaIssue(
            severity="warning",
            code="SINGLE_LAYER_NO_STITCHING",
            message="Single-layer spiral (num_layers=1) has no inter-layer transition vias.",
            suggestion="Set num_layers >= 2 for multi-layer series or parallel spirals.",
            context={"num_layers": 1},
        ))
    if needs_vias and st.vias_per_transition == 0:
        issues.append(ViaIssue(
            severity="error",
            code="ZERO_VIAS_FOR_TRANSITION",
            message=f"{st.num_layers}-layer spiral requires transition vias, but vias_per_transition=0.",
            suggestion="Set vias_per_transition >= 1.",
            context={"vias_per_transition": 0},
        ))
    if spiral.layers_in_series and st.num_layers >= 3 and (st.num_layers % 2 == 1):
        issues.append(ViaIssue(
            severity="warning",
            code="ODD_LAYER_SERIES_SPIRAL",
            message=(
                f"Odd layer count ({st.num_layers}L) in series places Terminal 2 at the inner cavity "
                f"instead of the outer perimeter."
            ),
            suggestion="Use an even layer count (2, 4, 6) so both terminals exit on the outer perimeter.",
            context={"num_layers": st.num_layers},
        ))

    # Inner cavity geometric capacity for center transition vias
    # Safe inner cavity diameter clear of innermost copper turn by via_clearance_m on each side
    inner_clear_d = spiral.inner_diameter_m - 2.0 * st.via_clearance_m
    n_inner_banks = (st.num_layers // 2) if (spiral.layers_in_series and st.num_layers > 1) else 1
    if needs_vias:
        if inner_clear_d < pad:
            max_vias_fit = 0
            issues.append(ViaIssue(
                severity="error",
                code="VIA_EXCEEDS_INNER_DIAMETER",
                message=(
                    f"Via pad ({pad*1e3:.2f} mm) does not fit inside spiral inner cavity "
                    f"(clear ID={max(inner_clear_d, 0.0)*1e3:.2f} mm, raw ID={spiral.inner_diameter_m*1e3:.2f} mm)."
                ),
                suggestion=(
                    "Reduce via_drill_m/via_pad_m, reduce turns_per_layer, narrow trace_width_m, "
                    "or increase outer_diameter_m."
                ),
                context={"via_pad_mm": pad * 1e3, "inner_diameter_mm": spiral.inner_diameter_m * 1e3},
            ))
        else:
            # Rows needed for multiple inner banks (e.g. L0->L1 and L2->L3 in 4L series spiral)
            needed_h = pad + (n_inner_banks - 1) * pitch
            if needed_h > inner_clear_d + 1e-9:
                max_vias_fit = 0
                issues.append(ViaIssue(
                    severity="error",
                    code="VIA_INNER_LAYER_SHORT",
                    message=(
                        f"{st.num_layers}-layer series spiral needs {n_inner_banks} isolated inner via banks "
                        f"({needed_h*1e3:.2f} mm span), which do not fit in {inner_clear_d*1e3:.2f} mm clear ID "
                        f"without shorting non-adjacent layers."
                    ),
                    suggestion="Increase outer_diameter_m, reduce turns_per_layer, use smaller via_drill_m, or use blind/buried vias.",
                    context={"n_inner_banks": n_inner_banks, "needed_mm": needed_h * 1e3, "clear_id_mm": inner_clear_d * 1e3},
                ))
            else:
                max_vias_fit = 1 + int(math.floor((inner_clear_d - pad) / max(pitch, 1e-6)))
    else:
        max_vias_fit = 0

    req_vias = max(int(st.vias_per_transition), 0)
    # Note: for a standard 2L spiral with default vias_per_transition=4, inner cavity usually fits >=4;
    # if user requests more than fits, flag VIA_ARRAY_OVERFLOW clearly.
    if needs_vias and max_vias_fit > 0 and req_vias > max_vias_fit:
        issues.append(ViaIssue(
            severity="error",
            code="VIA_ARRAY_OVERFLOW",
            message=(
                f"Requested {req_vias} transition vias at {pitch*1e3:.2f} mm pitch exceed inner cavity "
                f"capacity ({max_vias_fit} vias fit in {inner_clear_d*1e3:.2f} mm clear ID)."
            ),
            suggestion=f"Reduce vias_per_transition to <= {max_vias_fit} or increase spiral inner diameter.",
            context={"requested_vias": req_vias, "max_vias_fit": max_vias_fit},
        ))

    if needs_vias and pad > spiral.trace_width_m + 1e-9:
        issues.append(ViaIssue(
            severity="warning",
            code="VIA_PAD_WIDER_THAN_TRACE",
            message=(
                f"Via pad ({pad*1e3:.2f} mm) is wider than spiral trace width ({spiral.trace_width_m*1e3:.2f} mm); "
                f"teardrop / center landing pad is used."
            ),
            suggestion="Ensure fab supports teardrop pad transitions or reduce via_drill_m.",
            context={"via_pad_mm": pad * 1e3, "trace_width_mm": spiral.trace_width_m * 1e3},
        ))

    pri_phys: Optional[ViaPhysicsResult] = None
    has_geom_fatal = any(
        i.code in ("INVALID_VIA_DRILL", "INVALID_VIA_PLATING", "PLATING_EXCEEDS_RADIUS", "NEGATIVE_VIA_COUNT")
        for i in issues
    )
    if needs_vias and not has_geom_fatal and req_vias >= 1 and freq_hz > 0.0 and i_rms_a >= 0.0:
        eff_n = min(req_vias, max(max_vias_fit, 1)) if max_vias_fit > 0 else req_vias
        via_len = st.dielectric_thickness_m if spiral.layers_in_series else st.total_thickness_m
        pri_phys = compute_via_bank_physics(
            via_drill_m=drill,
            via_plating_m=st.via_plating_m,
            length_m=via_len,
            num_vias=eff_n,
            i_rms_a=i_rms_a,
            freq_hz=freq_hz,
            temp_c=spiral.temp_c,
            pitch_m=pitch,
        )
        _check_thermal_issues("Spiral transition", pri_phys, max_vias_fit, issues)

    feasible = not any(i.severity == "error" for i in issues)
    return ViaAuditReport(
        feasible=feasible,
        via_type=st.via_type,
        via_drill_mm=drill * 1e3,
        via_pad_mm=pad * 1e3,
        annular_ring_mm=ar * 1e3,
        via_plating_um=float(st.via_plating_m) * 1e6,
        board_thickness_mm=st.total_thickness_m * 1e3,
        aspect_ratio=aspect,
        min_pitch_mm=pitch * 1e3,
        requested_vias=req_vias,
        max_vias_fit=max_vias_fit,
        effective_vias=min(req_vias, max_vias_fit) if needs_vias else 0,
        pri_via_physics=pri_phys,
        sec_via_physics=None,
        issues=issues,
    )


def audit_vias(
    component: Union[InterleavedPlanarTransformer, PlanarSpiralInductor],
    freq_hz: float = 1.0e6,
    i_rms_a: float = 0.0,
    i_sec_rms_a: Optional[float] = None,
) -> ViaAuditReport:
    """Dispatch via audit for either a transformer or a spiral inductor."""
    if isinstance(component, InterleavedPlanarTransformer):
        return audit_transformer_vias(component, freq_hz=freq_hz, i_pri_rms_a=i_rms_a, i_sec_rms_a=i_sec_rms_a)
    return audit_spiral_vias(component, freq_hz=freq_hz, i_rms_a=i_rms_a)
