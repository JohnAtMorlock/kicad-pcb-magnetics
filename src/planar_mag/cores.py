"""Planar core and ferrite material library.

!!  Every number in this file is a NOMINAL figure (IEC 62317-9 style outline dimensions and typical
!!  datasheet values recalled for design-stage work). Verify each value against the exact vendor PDF
!!  before ordering boards or cores. The `confidence` field says how much to trust the geometry:
!!    "nominal"   outline and effective parameters are the usual published nominal values
!!    "estimate"  outline is an estimate (effective parameters derived from it) - check before use

Units: millimetres for lengths, mm^2 / mm^3 for Ae / Ve, tesla, kW/m^3 for core loss anchors.
Axes: x across the core length A (centre leg + window + outer legs), y along the core depth C.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Core:
    name: str
    family: str            # "E", "ER", "EQ" or "PQ"
    A: float               # overall length (E) or outer diameter (PQ), mm
    E_in: float            # distance between the inner faces of the outer legs (x), mm
    F: float               # centre leg width (E) or diameter (round centre leg), mm
    C: float               # depth of the core along y (E/ER/EQ) or leg chord (PQ), mm
    h_half: float          # winding window height of ONE half (E half or E+plate), mm
    Ae: float              # effective cross-section, mm^2
    le: float              # effective magnetic path length, mm
    Ve: float              # effective volume, mm^3
    round_centre: bool = False
    confidence: str = "nominal"
    note: str = ""

    @property
    def window_width(self) -> float:
        """Radial width of the winding window on one side of the centre leg, mm."""
        return (self.E_in - self.F) / 2.0

    def window_height(self, halves: str = "EI") -> float:
        """Full window height: 'EI' = E half + flat plate, 'EE' = two E halves."""
        if halves not in ("EI", "EE"):
            raise ValueError("halves must be 'EI' or 'EE'")
        return self.h_half * (2.0 if halves == "EE" else 1.0)

    def centre_leg_half_extents(self):
        """(half x, half y) of the centre leg footprint, mm."""
        if self.round_centre:
            return (self.F / 2.0, self.F / 2.0)
        return (self.F / 2.0, self.C / 2.0)


# name, family, A, E_in, F, C, h_half, Ae, le, Ve, round, confidence, note
_CORES = [
    Core("E14/3.5/5", "E", 14.0, 10.0, 3.0, 5.0, 1.9, 14.5, 20.7, 300.0, False, "nominal"),
    Core("E18/4/10", "E", 18.0, 13.2, 4.0, 10.0, 2.0, 39.5, 24.3, 960.0, False, "nominal"),
    Core("E22/6/16", "E", 21.8, 16.4, 5.0, 15.8, 3.2, 78.5, 32.5, 2550.0, False, "nominal"),
    Core("E32/6/20", "E", 32.0, 25.4, 6.35, 20.6, 3.2, 130.0, 41.4, 5380.0, False, "nominal"),
    Core("E43/10/28", "E", 43.2, 34.7, 8.2, 27.8, 5.4, 229.0, 57.5, 13170.0, False, "nominal"),
    Core("ER14.5/6", "ER", 14.5, 11.0, 4.7, 6.7, 1.5, 17.6, 19.0, 333.0, True, "estimate",
         "sold as ER14.5/3/6.7; outline is an estimate"),
    Core("EQ25/5.6", "EQ", 25.0, 19.0, 8.6, 12.8, 2.9, 58.0, 26.0, 1510.0, True, "estimate",
         "low-profile EQ outline is an estimate; Ae = pi/4 F^2 less margin"),
    Core("PQ20/16", "PQ", 20.5, 14.4, 8.8, 14.0, 5.15, 62.0, 37.4, 2320.0, True, "estimate",
         "PQ outer legs are ring sectors; window figures are an estimate"),
]
CORES = {c.name: c for c in _CORES}


@dataclass(frozen=True)
class Ferrite:
    """MnZn power ferrite. Core loss: Pv = Pv_ref (f/f_ref)^alpha (B/B_ref)^beta at ~100 C, sine."""
    name: str
    mu_i: float            # initial permeability (25 C)
    Bsat_100C: float       # saturation flux density at 100 C, T
    f_ref: float           # Hz
    B_ref: float           # T
    Pv_ref: float          # kW/m^3 at (f_ref, B_ref), ~100 C
    alpha: float
    beta: float
    f_range: tuple         # recommended switching range, Hz
    note: str = "nominal figures; fit the anchor and exponents to the vendor curves"


MATERIALS = {
    "3F36": Ferrite("3F36", 1500.0, 0.41, 500e3, 0.050, 130.0, 1.7, 2.7, (300e3, 1e6)),
    "3F46": Ferrite("3F46", 900.0, 0.40, 1e6, 0.030, 120.0, 1.9, 2.6, (500e3, 3e6)),
    "N87": Ferrite("N87", 2200.0, 0.39, 500e3, 0.050, 250.0, 1.7, 2.6, (25e3, 500e3)),
    "N97": Ferrite("N97", 2300.0, 0.41, 500e3, 0.050, 190.0, 1.7, 2.6, (25e3, 500e3)),
}


def get_core(name: str) -> Core:
    try:
        return CORES[name]
    except KeyError:
        raise KeyError(f"unknown core {name!r}; available: {', '.join(CORES)}")


def get_material(name: str) -> Ferrite:
    try:
        return MATERIALS[name]
    except KeyError:
        raise KeyError(f"unknown material {name!r}; available: {', '.join(MATERIALS)}")


def core_cutouts(core: Core, tol: float = 0.2):
    """Board cutouts (mm, core centred on the origin) for the centre leg and the two outer legs.

    Returns a list of dicts: {"name", "kind": "rect"|"circle"|"poly", ...}. `tol` is added around each leg.
    """
    cuts = []
    hx, hy = core.centre_leg_half_extents()
    if core.round_centre:
        cuts.append({"name": "centre_leg", "kind": "circle", "cx": 0.0, "cy": 0.0, "r": hx + tol})
    else:
        cuts.append({"name": "centre_leg", "kind": "rect", "x0": -hx - tol, "y0": -hy - tol,
                     "x1": hx + tol, "y1": hy + tol})
    xi = core.E_in / 2.0
    xo = core.A / 2.0
    if core.family == "PQ":
        # ring sectors between the inner and outer radius, limited to |y| <= C/2
        for side in (-1, 1):
            pts = []
            ri, ro = xi - tol, xo + tol
            ymax = core.C / 2.0 + tol
            a_i = math.asin(min(1.0, ymax / ri))
            a_o = math.asin(min(1.0, ymax / ro))
            n = 10
            for k in range(n + 1):
                a = -a_o + 2 * a_o * k / n
                pts.append((side * ro * math.cos(a), ro * math.sin(a)))
            for k in range(n + 1):
                a = a_i - 2 * a_i * k / n
                pts.append((side * ri * math.cos(a), ri * math.sin(a)))
            cuts.append({"name": "outer_leg_%s" % ("L" if side < 0 else "R"), "kind": "poly", "pts": pts})
    else:
        for side in (-1, 1):
            x0, x1 = sorted((side * (xi - tol), side * (xo + tol)))
            cuts.append({"name": "outer_leg_%s" % ("L" if side < 0 else "R"), "kind": "rect",
                         "x0": x0, "y0": -core.C / 2.0 - tol, "x1": x1, "y1": core.C / 2.0 + tol})
    return cuts
