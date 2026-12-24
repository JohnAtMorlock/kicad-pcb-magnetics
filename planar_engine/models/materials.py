"""Published ferrite & air core material database with OpenMagnetics MAS JSON import.

All Steinmetz parameters are in SI units:
    P_v [W/m^3] = k * f[Hz]^alpha * B_peak[T]^beta * (ct0 - ct1 * T[C] + ct2 * T[C]^2)

Sources:
- OpenMagnetics MAS database (github.com/OpenMagnetics/MAS, data/core_materials.ndjson),
  derived from official manufacturer datasheets:
  * Ferroxcube 3F46 (2016-03-03), 3F36, 3F4
  * TDK/EPCOS N49, PC200, N87
  * Fair-Rite 61, 67
  * Proterial (formerly Hitachi Metals) ML91S
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class SteinmetzBand:
    """Frequency-banded Steinmetz coefficients in SI units (W/m^3, Hz, T, degC)."""
    f_min_hz: float
    f_max_hz: float
    k: float
    alpha: float
    beta: float
    ct0: float = 1.0
    ct1: float = 0.0
    ct2: float = 0.0

    def temp_factor(self, temp_c: float) -> float:
        factor = self.ct0 - self.ct1 * temp_c + self.ct2 * (temp_c ** 2)
        return max(factor, 0.15)


@dataclass(frozen=True)
class CoreMaterial:
    """Magnetic core material with datasheet permeability, saturation, and Steinmetz bands."""
    name: str
    manufacturer: str
    mu_i: float                      # Initial relative permeability
    b_sat_t: float                   # Saturation flux density [T] (typically at 100 C)
    curie_temp_c: float              # Curie temperature [C]
    resistivity_ohm_m: float         # DC bulk resistivity [Ohm*m]
    steinmetz_bands: List[SteinmetzBand] = field(default_factory=list)
    source: str = ""
    is_air: bool = False

    def select_band(self, freq_hz: float) -> Optional[SteinmetzBand]:
        """Select the best-matching Steinmetz frequency band for freq_hz."""
        if not self.steinmetz_bands:
            return None
        for band in self.steinmetz_bands:
            if band.f_min_hz <= freq_hz <= band.f_max_hz:
                return band
        # Closest band by log-frequency distance
        return min(
            self.steinmetz_bands,
            key=lambda b: min(
                abs(freq_hz - b.f_min_hz) / max(b.f_min_hz, 1.0),
                abs(freq_hz - b.f_max_hz) / max(b.f_max_hz, 1.0),
            ),
        )


# Built-in published material library (all parameters from OpenMagnetics MAS / vendor datasheets)
_MATERIALS: Dict[str, CoreMaterial] = {
    "AIR": CoreMaterial(
        name="AIR",
        manufacturer="Ideal",
        mu_i=1.0,
        b_sat_t=1e9,
        curie_temp_c=1e9,
        resistivity_ohm_m=1e15,
        steinmetz_bands=[],
        source="Free space (mu_r = 1, zero core loss)",
        is_air=True,
    ),
    "3F46": CoreMaterial(
        name="3F46",
        manufacturer="Ferroxcube",
        mu_i=750.0,
        b_sat_t=0.43,
        curie_temp_c=280.0,
        resistivity_ohm_m=5.0,
        steinmetz_bands=[
            SteinmetzBand(
                f_min_hz=200e3,
                f_max_hz=1.0e6,
                k=0.9236231652130215,
                alpha=1.673115569042998,
                beta=3.569747677854493,
                ct0=1.0990862948979954,
                ct1=0.0067401511188646575,
                ct2=0.00011106797291779364,
            ),
            SteinmetzBand(
                f_min_hz=1.0e6,
                f_max_hz=3.0e6,
                k=2.03939775718301e-09,
                alpha=2.8547360891861757,
                beta=2.466110583932874,
                ct0=0.9844063701173357,
                ct1=0.0013696458576628013,
                ct2=7.973564211877492e-05,
            ),
        ],
        source="Ferroxcube 3F46 datasheet (2016-03-03) & OpenMagnetics MAS core_materials.ndjson",
    ),
    "3F36": CoreMaterial(
        name="3F36",
        manufacturer="Ferroxcube",
        mu_i=1600.0,
        b_sat_t=0.42,
        curie_temp_c=237.0,
        resistivity_ohm_m=2.0,
        steinmetz_bands=[
            SteinmetzBand(
                f_min_hz=25e3,
                f_max_hz=150e3,
                k=72.92092076388441,
                alpha=1.2151426364888902,
                beta=3.167250867143985,
                ct0=1.166372896979921,
                ct1=0.008346708420311067,
                ct2=6.767170164456925e-05,
            ),
            SteinmetzBand(
                f_min_hz=150e3,
                f_max_hz=1.0e6,
                k=0.00029010046344132243,
                alpha=2.1896435084930364,
                beta=3.007079344494297,
                ct0=1.194270839279424,
                ct1=0.009966983551085676,
                ct2=8.784599919634869e-05,
            ),
            SteinmetzBand(
                f_min_hz=1.0e6,
                f_max_hz=3.0e6,
                k=2.004924343226734e-07,
                alpha=2.538605759126242,
                beta=2.2089779129708473,
                ct0=1.0787676985831243,
                ct1=0.004636337558076253,
                ct2=5.942518459005121e-05,
            ),
        ],
        source="Ferroxcube 3F36 datasheet & OpenMagnetics MAS core_materials.ndjson",
    ),
    "3F4": CoreMaterial(
        name="3F4",
        manufacturer="Ferroxcube",
        mu_i=900.0,
        b_sat_t=0.35,
        curie_temp_c=220.0,
        resistivity_ohm_m=10.0,
        steinmetz_bands=[
            SteinmetzBand(
                f_min_hz=150e3,
                f_max_hz=1.0e6,
                k=4.1157437939725,
                alpha=1.4475811963900855,
                beta=2.6639369595442304,
                ct0=1.3461087173452069,
                ct1=0.017203906369979413,
                ct2=0.00013438230704684528,
            ),
            SteinmetzBand(
                f_min_hz=1.0e6,
                f_max_hz=3.0e6,
                k=5.464658809538189e-09,
                alpha=2.9267489227007424,
                beta=2.6631196519579525,
                ct0=1.3453974710020369,
                ct1=0.017170426185304663,
                ct2=0.00013418109380892732,
            ),
        ],
        source="Ferroxcube 3F4 datasheet & OpenMagnetics MAS core_materials.ndjson",
    ),
    "N49": CoreMaterial(
        name="N49",
        manufacturer="TDK",
        mu_i=900.0,
        b_sat_t=0.49,
        curie_temp_c=240.0,
        resistivity_ohm_m=17.0,
        steinmetz_bands=[
            SteinmetzBand(
                f_min_hz=25e3,
                f_max_hz=150e3,
                k=168.31626647925717,
                alpha=1.1410401622563684,
                beta=2.9591276122066454,
                ct0=1.4068961173681165,
                ct1=0.02004248361516062,
                ct2=0.00015066555681743861,
            ),
            SteinmetzBand(
                f_min_hz=150e3,
                f_max_hz=1.0e6,
                k=0.012256863763280256,
                alpha=1.893026758831412,
                beta=2.9271982758028834,
                ct0=1.3790269896300822,
                ct1=0.01943256429752857,
                ct2=0.0001708593884930114,
            ),
        ],
        source="TDK/EPCOS N49 datasheet & OpenMagnetics MAS core_materials.ndjson",
    ),
    "PC200": CoreMaterial(
        name="PC200",
        manufacturer="TDK",
        mu_i=480.0,
        b_sat_t=0.496,
        curie_temp_c=280.0,
        resistivity_ohm_m=10.0,
        steinmetz_bands=[
            SteinmetzBand(
                f_min_hz=700e3,
                f_max_hz=4.0e6,
                k=10.094153015813598,
                alpha=1.6335023409860145,
                beta=4.331691063827259,
                ct0=0.7945274819455208,
                ct1=-0.008597750692346876,
                ct2=-1.5153998806708098e-05,
            ),
        ],
        source="TDK PC200 datasheet & OpenMagnetics MAS core_materials.ndjson",
    ),
    "N87": CoreMaterial(
        name="N87",
        manufacturer="TDK",
        mu_i=2200.0,
        b_sat_t=0.39,
        curie_temp_c=210.0,
        resistivity_ohm_m=10.0,
        steinmetz_bands=[
            SteinmetzBand(
                f_min_hz=25e3,
                f_max_hz=500e3,
                k=16.9,
                alpha=1.25,
                beta=2.35,
                ct0=1.25,
                ct1=0.009,
                ct2=0.000065,
            ),
        ],
        source="TDK/EPCOS N87 datasheet (25-500 kHz MnZn power ferrite)",
    ),
    "FAIRRITE_61": CoreMaterial(
        name="FAIRRITE_61",
        manufacturer="Fair-Rite",
        mu_i=125.0,
        b_sat_t=0.216,
        curie_temp_c=300.0,
        resistivity_ohm_m=1e6,
        steinmetz_bands=[
            SteinmetzBand(
                f_min_hz=2.0e6,
                f_max_hz=8.5e6,
                k=8.04224,
                alpha=1.456,
                beta=2.713,
                ct0=0.9309646544972451,
                ct1=-0.002209131056068387,
                ct2=2.209131056167235e-05,
            ),
            SteinmetzBand(
                f_min_hz=8.5e6,
                f_max_hz=15.0e6,
                k=4.76318e-08,
                alpha=2.583,
                beta=2.465,
                ct0=0.8963614923359384,
                ct1=-0.003316432238962776,
                ct2=3.3164322703987674e-05,
            ),
        ],
        source="Fair-Rite 61 datasheet & OpenMagnetics MAS core_materials.ndjson",
    ),
    "FAIRRITE_67": CoreMaterial(
        name="FAIRRITE_67",
        manufacturer="Fair-Rite",
        mu_i=40.0,
        b_sat_t=0.231,
        curie_temp_c=450.0,
        resistivity_ohm_m=1e6,
        steinmetz_bands=[
            SteinmetzBand(
                f_min_hz=2.0e6,
                f_max_hz=3.5e6,
                k=1.1315243713292094,
                alpha=1.524051931,
                beta=2.519228791,
                ct0=1.172015353519783,
                ct1=0.009005180812172974,
                ct2=8.498266685526603e-05,
            ),
            SteinmetzBand(
                f_min_hz=3.5e6,
                f_max_hz=7.5e6,
                k=3.042396908336404,
                alpha=1.346006701,
                beta=2.193822115,
                ct0=1.124444917533313,
                ct1=0.006621719882566707,
                ct2=6.575692724936742e-05,
            ),
            SteinmetzBand(
                f_min_hz=7.5e6,
                f_max_hz=12.5e6,
                k=3.169051187241555,
                alpha=1.297147665,
                beta=2.025961436,
                ct0=1.1313262041551357,
                ct1=0.006744547874764494,
                ct2=5.965998834236264e-05,
            ),
        ],
        source="Fair-Rite 67 datasheet & OpenMagnetics MAS core_materials.ndjson",
    ),
    "ML91S": CoreMaterial(
        name="ML91S",
        manufacturer="Proterial",
        mu_i=900.0,
        b_sat_t=0.53,
        curie_temp_c=280.0,
        resistivity_ohm_m=10.0,
        steinmetz_bands=[
            SteinmetzBand(
                f_min_hz=500e3,
                f_max_hz=1.0e6,
                k=0.006365222972972972,
                alpha=1.938,
                beta=3.335,
                ct0=1.58886,
                ct1=0.0300767,
                ct2=0.000231581,
            ),
            SteinmetzBand(
                f_min_hz=1.0e6,
                f_max_hz=3.0e6,
                k=4.030000184275184e-07,
                alpha=2.533,
                beta=2.929,
                ct0=1.52139,
                ct1=0.0271996,
                ct2=0.00023404,
            ),
        ],
        source="Proterial (Hitachi Metals) ML91S datasheet & OpenMagnetics MAS core_materials.ndjson (EPC9149 core)",
    ),
}

_ALIASES = {
    "61": "FAIRRITE_61",
    "67": "FAIRRITE_67",
    "FAIR-RITE 61": "FAIRRITE_61",
    "FAIR-RITE 67": "FAIRRITE_67",
    "AIR-CORE": "AIR",
}


def get_material(name: str) -> CoreMaterial:
    key = name.strip().upper()
    key = _ALIASES.get(key, key)
    if key not in _MATERIALS:
        raise KeyError(f"Unknown core material '{name}'. Available: {sorted(_MATERIALS.keys())}")
    return _MATERIALS[key]


def list_materials() -> List[str]:
    return sorted(_MATERIALS.keys())


def load_mas_material(json_or_ndjson_path: str | Path, material_name: Optional[str] = None) -> CoreMaterial:
    """Import a CoreMaterial directly from an OpenMagnetics MAS JSON or NDJSON file."""
    path = Path(json_or_ndjson_path)
    raw_text = path.read_text(encoding="utf-8").strip()
    record = None
    if raw_text.startswith("{") and "\n" not in raw_text:
        record = json.loads(raw_text)
    else:
        for line in raw_text.splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if material_name is None or d.get("name", "").upper() == material_name.upper():
                record = d
                break
    if record is None:
        raise ValueError(f"Material '{material_name}' not found in {path}")

    perm = record.get("permeability", {}).get("initial", {})
    if isinstance(perm, list) and perm:
        mu_i = float(perm[0].get("value", 1.0))
    elif isinstance(perm, dict):
        mu_i = float(perm.get("value", 1.0))
    else:
        mu_i = float(perm or 1.0)

    sat_list = record.get("saturation") or []
    b_sat = float(sat_list[0].get("magneticFluxDensity", 0.35)) if sat_list else 0.35
    tc = float(record.get("curieTemperature") or 220.0)
    res_list = record.get("resistivity") or []
    rho = float(res_list[0].get("value", 5.0)) if res_list else 5.0

    bands: List[SteinmetzBand] = []
    for entry in record.get("volumetricLosses", {}).get("default", []):
        if isinstance(entry, dict) and entry.get("method") == "steinmetz":
            for r in entry.get("ranges", []):
                bands.append(
                    SteinmetzBand(
                        f_min_hz=float(r.get("minimumFrequency", 10e3)),
                        f_max_hz=float(r.get("maximumFrequency", 10e6)),
                        k=float(r["k"]),
                        alpha=float(r["alpha"]),
                        beta=float(r["beta"]),
                        ct0=float(r.get("ct0", 1.0)),
                        ct1=float(r.get("ct1", 0.0)),
                        ct2=float(r.get("ct2", 0.0)),
                    )
                )

    return CoreMaterial(
        name=str(record.get("name", material_name or "MAS_MATERIAL")),
        manufacturer=str(record.get("manufacturerInfo", {}).get("name", "MAS")),
        mu_i=mu_i,
        b_sat_t=b_sat,
        curie_temp_c=tc,
        resistivity_ohm_m=rho,
        steinmetz_bands=bands,
        source=f"OpenMagnetics MAS import ({path.name})",
    )
