"""Published planar ferrite core geometries (IEC 62317-9 / Ferroxcube / TDK ELP / custom) + MAS importer.

Dimensions follow the standard IEC / Ferroxcube / TDK planar E-core convention (E+E pair unless noted):
- A: outer length [m]
- B: half-core height [m] (total E+E height = 2*B; E+PLT height = B + plt_height)
- C: outer depth (core width along z) [m]
- D: half-window height [m] (total E+E window height = 2*D)
- E: inner distance between outer legs [m]
- F: center-leg width [m]
Window width on one side of center leg: b_w = (E - F) / 2.
Effective parameters: A_e [m^2], l_e [m], V_e [m^3] = A_e * l_e.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class PlanarCoreGeometry:
    """Planar ferrite core pair geometry in SI units (meters, m^2, m^3)."""
    name: str
    family: str             # "E", "ELP", "EQ", "MATRIX", "AIR"
    ae_m2: float            # Effective cross-sectional area A_e [m^2]
    le_m: float             # Effective magnetic path length l_e [m]
    ve_m3: float            # Effective magnetic volume V_e [m^3]
    a_m: float              # Outer length A [m]
    c_m: float              # Outer depth C [m]
    center_leg_w_m: float   # Center leg width F [m]
    center_leg_d_m: float   # Center leg depth (= C for E/ELP) [m]
    window_w_m: float       # Single-side winding window width b_w = (E - F)/2 [m]
    window_h_m: float       # Total winding window height (2*D for E+E, D for E+PLT) [m]
    mlt_m: float            # Nominal mean length per turn [m]
    source: str = ""
    is_air: bool = False

    @property
    def slot_clearance_x_m(self) -> float:
        """Recommended PCB routing slot width for center leg (+0.4 mm clearance)."""
        return self.center_leg_w_m + 0.4e-3

    @property
    def slot_clearance_y_m(self) -> float:
        """Recommended PCB routing slot length for center leg (+0.4 mm clearance)."""
        return self.center_leg_d_m + 0.4e-3


def _planar_e_pair(
    name: str,
    family: str,
    a_mm: float,
    b_mm: float,
    c_mm: float,
    d_mm: float,
    e_mm: float,
    f_mm: float,
    ae_mm2: float,
    le_mm: float,
    ve_mm3: float,
    source: str,
    e_plus_plt: bool = False,
) -> PlanarCoreGeometry:
    bw_mm = (e_mm - f_mm) / 2.0
    wh_mm = d_mm if e_plus_plt else 2.0 * d_mm
    # Rectangular-rounded MLT around center leg (f_mm x c_mm) at mid-window (bw_mm/2)
    r_mid = bw_mm / 2.0
    mlt_mm = 2.0 * f_mm + 2.0 * c_mm + 2.0 * math.pi * r_mid
    return PlanarCoreGeometry(
        name=name,
        family=family,
        ae_m2=ae_mm2 * 1e-6,
        le_m=le_mm * 1e-3,
        ve_m3=ve_mm3 * 1e-9,
        a_m=a_mm * 1e-3,
        c_m=c_mm * 1e-3,
        center_leg_w_m=f_mm * 1e-3,
        center_leg_d_m=c_mm * 1e-3,
        window_w_m=bw_mm * 1e-3,
        window_h_m=wh_mm * 1e-3,
        mlt_m=mlt_mm * 1e-3,
        source=source,
    )


# Published IEC 62317-9 / Ferroxcube / TDK / EPC planar core library
_CORES: Dict[str, PlanarCoreGeometry] = {
    "AIR": PlanarCoreGeometry(
        name="AIR",
        family="AIR",
        ae_m2=0.0,
        le_m=0.0,
        ve_m3=0.0,
        a_m=0.0,
        c_m=0.0,
        center_leg_w_m=0.0,
        center_leg_d_m=0.0,
        window_w_m=0.0,
        window_h_m=0.0,
        mlt_m=0.0,
        source="Air-core (no magnetic core)",
        is_air=True,
    ),
    # Ferroxcube E18/4/10 + E18/4/10 (IEC 62317-9, OpenMagnetics MAS)
    "E18/4/10": _planar_e_pair(
        "E18/4/10", "E",
        a_mm=18.0, b_mm=4.0, c_mm=10.0, d_mm=2.0, e_mm=14.0, f_mm=4.0,
        ae_mm2=39.5, le_mm=24.3, ve_mm3=960.0,
        source="Ferroxcube E18/4/10 datasheet & OpenMagnetics MAS core_shapes.ndjson (E+E pair)",
    ),
    # Ferroxcube E22/6/16 + E22/6/16
    "E22/6/16": _planar_e_pair(
        "E22/6/16", "E",
        a_mm=21.8, b_mm=5.7, c_mm=15.8, d_mm=3.2, e_mm=16.8, f_mm=5.0,
        ae_mm2=78.5, le_mm=32.5, ve_mm3=2550.0,
        source="Ferroxcube E22/6/16 datasheet & OpenMagnetics MAS core_shapes.ndjson (E+E pair)",
    ),
    # Ferroxcube E32/6/20 + E32/6/20
    "E32/6/20": _planar_e_pair(
        "E32/6/20", "E",
        a_mm=31.75, b_mm=6.35, c_mm=20.32, d_mm=3.18, e_mm=25.5, f_mm=6.35,
        ae_mm2=130.0, le_mm=41.4, ve_mm3=5380.0,
        source="Ferroxcube E32/6/20 datasheet & OpenMagnetics MAS core_shapes.ndjson (E+E pair)",
    ),
    # Ferroxcube E38/8/25 + E38/8/25
    "E38/8/25": _planar_e_pair(
        "E38/8/25", "E",
        a_mm=38.1, b_mm=8.25, c_mm=25.4, d_mm=4.45, e_mm=30.8, f_mm=7.6,
        ae_mm2=194.0, le_mm=52.4, ve_mm3=10200.0,
        source="Ferroxcube E38/8/25 datasheet & OpenMagnetics MAS core_shapes.ndjson (E+E pair)",
    ),
    # Ferroxcube E43/10/28 + E43/10/28
    "E43/10/28": _planar_e_pair(
        "E43/10/28", "E",
        a_mm=43.2, b_mm=9.5, c_mm=27.9, d_mm=5.4, e_mm=35.5, f_mm=8.1,
        ae_mm2=229.0, le_mm=61.1, ve_mm3=13900.0,
        source="Ferroxcube E43/10/28 datasheet & OpenMagnetics MAS core_shapes.ndjson (E+E pair)",
    ),
    # TDK/EPCOS ELP 22/6/16 + ELP 22/6/16 (B66285)
    "ELP22/6/16": _planar_e_pair(
        "ELP22/6/16", "ELP",
        a_mm=21.8, b_mm=5.7, c_mm=15.8, d_mm=3.2, e_mm=16.8, f_mm=5.0,
        ae_mm2=78.3, le_mm=32.5, ve_mm3=2540.0,
        source="TDK/EPCOS B66285 ELP 22/6/16 datasheet (ELP+ELP pair)",
    ),
    # TDK/EPCOS ELP 32/6/20 + ELP 32/6/20 (B66287)
    "ELP32/6/20": _planar_e_pair(
        "ELP32/6/20", "ELP",
        a_mm=31.75, b_mm=6.35, c_mm=20.32, d_mm=3.18, e_mm=25.4, f_mm=6.35,
        ae_mm2=130.0, le_mm=41.4, ve_mm3=5390.0,
        source="TDK/EPCOS B66287 ELP 32/6/20 datasheet (ELP+ELP pair)",
    ),
    # TDK/EPCOS ELP 38/8/25 + ELP 38/8/25 (B66289)
    "ELP38/8/25": _planar_e_pair(
        "ELP38/8/25", "ELP",
        a_mm=38.1, b_mm=8.25, c_mm=25.4, d_mm=4.45, e_mm=30.8, f_mm=7.6,
        ae_mm2=194.0, le_mm=52.4, ve_mm3=10200.0,
        source="TDK/EPCOS B66289 ELP 38/8/25 datasheet (ELP+ELP pair)",
    ),
    # TDK/EPCOS ELP 43/10/28 + ELP 43/10/28 (B66291)
    "ELP43/10/28": _planar_e_pair(
        "ELP43/10/28", "ELP",
        a_mm=43.2, b_mm=9.5, c_mm=27.9, d_mm=5.4, e_mm=35.4, f_mm=8.1,
        ae_mm2=229.0, le_mm=61.1, ve_mm3=13900.0,
        source="TDK/EPCOS B66291 ELP 43/10/28 datasheet (ELP+ELP pair)",
    ),
    # TDK/EPCOS EELP 64 (ELP 64/10/50 pair, used in Ouyang et al. IEEE TIE 2012)
    "EELP64": _planar_e_pair(
        "EELP64", "ELP",
        a_mm=64.0, b_mm=10.2, c_mm=50.8, d_mm=5.1, e_mm=53.6, f_mm=10.2,
        ae_mm2=519.0, le_mm=79.9, ve_mm3=40700.0,
        source="TDK/EPCOS ELP 64/10/50 (EELP64) datasheet & Ouyang et al. IEEE TIE 2012 Table I",
    ),
    # EQ 25/6 + EQ 25/6 (Ferroxcube / TDK)
    "EQ25/6": PlanarCoreGeometry(
        name="EQ25/6",
        family="EQ",
        ae_m2=94.0e-6,
        le_m=32.9e-3,
        ve_m3=3090.0e-9,
        a_m=25.0e-3,
        c_m=18.0e-3,
        center_leg_w_m=11.0e-3,
        center_leg_d_m=11.0e-3,
        window_w_m=5.5e-3,
        window_h_m=6.4e-3,
        mlt_m=51.8e-3,
        source="Ferroxcube/TDK EQ 25/6 datasheet & OpenMagnetics MAS core_shapes.ndjson",
    ),
    # EPC9149 / EPC9174 single matrix cell (custom Proterial ML91S UI/planar 4-post core, 2 cells in 36x18 mm)
    # Per EPC9149-EPC9174 Transformer Overview p. 9-11: 36x18 mm total core, 2 cells (18x18 mm each),
    # leg depth 12.2 mm, post width ~6.5 mm -> Ae_cell ~ 79 mm^2, le_cell ~ 28 mm, Ve_cell ~ 2210 mm^3
    "EPC9149_CELL": PlanarCoreGeometry(
        name="EPC9149_CELL",
        family="MATRIX",
        ae_m2=79.3e-6,
        le_m=28.0e-3,
        ve_m3=2220.0e-9,
        a_m=18.0e-3,
        c_m=18.0e-3,
        center_leg_w_m=5.6e-3,
        center_leg_d_m=12.2e-3,
        window_w_m=4.8e-3,
        window_h_m=3.0e-3,
        mlt_m=50.5e-3,
        source="EPC9149/EPC9174 Transformer Overview (pp. 9-11): Proterial ML91S 36x18mm 2-cell matrix core",
    ),
}


def get_core(name: str) -> PlanarCoreGeometry:
    key = name.strip().upper().replace(" ", "")
    if key not in _CORES:
        raise KeyError(f"Unknown planar core '{name}'. Available: {sorted(_CORES.keys())}")
    return _CORES[key]


def list_cores() -> List[str]:
    return sorted(_CORES.keys())


def load_mas_core_shape(json_or_ndjson_path: str | Path, shape_name: str) -> PlanarCoreGeometry:
    """Import a planar E/ELP/EQ core shape from OpenMagnetics MAS core_shapes.ndjson."""
    path = Path(json_or_ndjson_path)
    target = shape_name.strip().upper().replace(" ", "")
    record = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("name", "").strip().upper().replace(" ", "") == target:
            record = d
            break
    if record is None:
        raise ValueError(f"Core shape '{shape_name}' not found in {path}")

    def _nom(dim_obj: object) -> float:
        if isinstance(dim_obj, dict):
            if "nominal" in dim_obj and dim_obj["nominal"] is not None:
                return float(dim_obj["nominal"])
            lo = dim_obj.get("minimum")
            hi = dim_obj.get("maximum")
            if lo is not None and hi is not None:
                return 0.5 * (float(lo) + float(hi))
            return float(lo if lo is not None else hi)
        return float(dim_obj)

    dims = {k: _nom(v) for k, v in record.get("dimensions", {}).items()}
    a = dims["A"]
    b = dims["B"]
    c = dims["C"]
    d_h = dims["D"]
    e = dims["E"]
    f = dims["F"]
    bw = (e - f) / 2.0
    ae = f * c
    # Standard IEC 60205 approximation for planar E+E path length
    le = 2.0 * (2.0 * d_h + (e + f) / 2.0) + 0.5 * (b - d_h)
    ve = ae * le
    mlt = 2.0 * f + 2.0 * c + math.pi * bw
    return PlanarCoreGeometry(
        name=record["name"],
        family=str(record.get("family", "E")).upper(),
        ae_m2=ae,
        le_m=le,
        ve_m3=ve,
        a_m=a,
        c_m=c,
        center_leg_w_m=f,
        center_leg_d_m=c,
        window_w_m=bw,
        window_h_m=2.0 * d_h,
        mlt_m=mlt,
        source=f"OpenMagnetics MAS core_shapes import ({path.name})",
    )
