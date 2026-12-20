"""Component-oriented starter presets: pure magnetics (inductance, turns ratio, core, excitation).

No converter or circuit framing: a preset describes a magnetic component (inductor or transformer),
its winding excitation (test frequency, RMS winding current, peak flux density or AC winding voltage).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from . import geometry


@dataclass(frozen=True)
class Rating:
    """Component excitation (not a converter operating point)."""
    f_Hz: float = 1e6
    I_rms: float = 2.0            # RMS current in the winding (transformer: primary winding), A
    drive: str = "Bpk"            # transformer / cored: "Bpk" (peak flux density) or "voltage" (AC volts across winding)
    Bpk_mT: float = 50.0
    V_ac: float = 10.0            # AC voltage amplitude across the winding (square: +-V, sine: peak), V
    waveform: str = "square"      # "square" or "sine"
    T_cu: float = 85.0            # copper temperature for resistivity, deg C
    material: str = "3F46"        # ferrite grade (cored parts)
    gap_mm: float = 0.0           # total centre-leg gap (cored parts)


@dataclass(frozen=True)
class Preset:
    name: str
    mode: str                     # "inductor" or "transformer"
    style: str                    # inductor: "air" | "sheet" | "core"; transformer: "core"
    description: str
    rating: Rating
    xfmr_spec: Optional[geometry.XfmrSpec] = None
    ind_spec: Optional[geometry.IndSpec] = None
    gap_keepout_mm: float = 0.0
    target_L_uH: float = 0.0      # 0 = no target (optimize near the current inductance)


PRESETS: List[Preset] = [
    # ------------------------------------------------------------------ inductors
    Preset(
        name="10 \u00b5H \u00b7 E22 Gapped Planar Inductor (1 MHz)",
        mode="inductor", style="core",
        description="4-layer series spiral (2 turns/layer, 8 turns) on a gapped E22/6/16 planar core.",
        ind_spec=geometry.IndSpec(shape="rect", n_layers=4, turns=2, w=1.6, pitch=1.9, ax=4.2, ay=9.6,
                                  cu_um=70.0, diel_um=200.0, clearance=0.2, core="E22/6/16"),
        rating=Rating(f_Hz=1e6, I_rms=1.5, Bpk_mT=100.0, material="3F46", gap_mm=0.74),
        target_L_uH=10.0,
    ),
    Preset(
        name="20 \u00b5H \u00b7 25\u00d725 mm 8L Air/Sheet Spiral (1 MHz)",
        mode="inductor", style="sheet",
        description="8-layer 2 oz spiral in a 25 x 25 mm area with ferrite sheet backing on both sides.",
        ind_spec=geometry.IndSpec(shape="rect", n_layers=8, turns=2, w=1.8, pitch=2.1, ax=7.2, ay=7.2, corner=1.0,
                                  cu_um=70.0, diel_um=150.0, clearance=0.2, via_dia=0.7, via_drill=0.35),
        rating=Rating(f_Hz=1e6, I_rms=0.8),
        target_L_uH=20.0,
    ),
    Preset(
        name="2 \u00b5H \u00b7 15\u00d715 mm 4L Air-Core Spiral (2 MHz)",
        mode="inductor", style="air",
        description="4-layer air-core spiral in a 15 x 15 mm area.",
        ind_spec=geometry.IndSpec(shape="rect", n_layers=4, turns=4, w=0.6, pitch=0.85, ax=2.6, ay=2.6, corner=0.6,
                                  cu_um=70.0, diel_um=200.0, clearance=0.2, via_dia=0.6, via_drill=0.3),
        rating=Rating(f_Hz=2e6, I_rms=0.5),
        target_L_uH=2.0,
    ),
    # ------------------------------------------------------------------ transformers (two series P layers, 1-turn parallel S)
    Preset(
        name="12 \u00b5H \u00b7 4:1 \u00b7 E22 Planar Transformer (1 MHz)",
        mode="transformer", style="core",
        description="4-layer interleaved 4:1 planar transformer (Np = 4, Ns = 1) on E22/6/16.",
        xfmr_spec=geometry.XfmrSpec(core="E22/6/16", halves="EI", sequence="PPSS", n_p=2, w_p=1.8, pitch_p=2.2,
                                    cu_um=70.0, diel_um=200.0),
        rating=Rating(f_Hz=1e6, I_rms=2.1, Bpk_mT=40.0, material="3F46", gap_mm=0.1),
        target_L_uH=12.0,
    ),
    Preset(
        name="70 \u00b5H \u00b7 8:1 \u00b7 E43 Planar Transformer (2 MHz)",
        mode="transformer", style="core",
        description="4-layer interleaved 8:1 planar transformer (Np = 8, Ns = 1) on E43/10/28 EE.",
        xfmr_spec=geometry.XfmrSpec(core="E43/10/28", halves="EE", sequence="PPSS", n_p=4, w_p=2.2, pitch_p=2.6,
                                    cu_um=70.0, diel_um=200.0),
        rating=Rating(f_Hz=2e6, I_rms=0.6, Bpk_mT=35.0, material="3F46", gap_mm=0.2),
        target_L_uH=70.0,
    ),
    Preset(
        name="25 \u00b5H \u00b7 2:1 \u00b7 E32 Planar Transformer (500 kHz)",
        mode="transformer", style="core",
        description="4-layer 2:1 planar transformer (Np = 2, Ns = 1) on E32/6/20.",
        xfmr_spec=geometry.XfmrSpec(core="E32/6/20", halves="EI", sequence="PPSS", n_p=1, w_p=3.0, pitch_p=3.4,
                                    cu_um=70.0, diel_um=200.0),
        rating=Rating(f_Hz=500e3, I_rms=4.0, Bpk_mT=80.0, material="3F36", gap_mm=0.0),
        target_L_uH=25.0,
    ),
]

PRESET_BY_NAME: Dict[str, Preset] = {p.name: p for p in PRESETS}


def presets_for(mode: str) -> List[Preset]:
    return [p for p in PRESETS if p.mode == mode]


def default_preset(mode: str) -> Preset:
    return presets_for(mode)[0]
