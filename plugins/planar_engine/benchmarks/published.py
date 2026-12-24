"""Real published GaN-frequency & planar magnetics hardware benchmarks (all sources cited)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Union

from ..models.cores import get_core
from ..models.geometry import (
    InterleavedPlanarTransformer,
    PCBStackup,
    PlanarSpiralInductor,
    WindingLayer,
)
from ..models.materials import get_material


@dataclass
class PublishedBenchmark:
    """One published hardware benchmark with exact geometry, operating point, and cited reference values."""
    benchmark_id: str
    title: str
    source: str
    component: Union[InterleavedPlanarTransformer, PlanarSpiralInductor]
    freq_hz: float
    v_pri_v: float
    i_pri_rms_a: float
    i_sec_rms_a: Optional[float]
    p_out_w: Optional[float]
    waveform: Literal["sinusoidal", "triangular", "trapezoidal"]
    # Reference published values (None if not reported in the source)
    ref_lm_h: Optional[float] = None
    ref_llk_h: Optional[float] = None
    ref_rdc_ohm: Optional[float] = None
    ref_rac_ohm: Optional[float] = None
    ref_ciw_f: Optional[float] = None
    ref_p_cu_w: Optional[float] = None
    ref_p_core_w: Optional[float] = None
    ref_p_total_w: Optional[float] = None
    notes: str = ""


def _build_epc_matrix_xfmr(name: str, gap_m: float) -> InterleavedPlanarTransformer:
    """Build EPC9149 / EPC9174 14-layer 2 oz interleaved 4:1 matrix transformer (2 cells of 2:1:1).

    Stackup per EPC9149-EPC9174 Transformer Overview p. 6:
      L1: Shield
      L2: Sec-  | L3: Pri | L4: Sec+
      L5: Sec+  | L6: Pri | L7: Sec-
      L8: Sec-  | L9: Pri | L10: Sec+
      L11: Sec+ | L12: Pri | L13: Sec-
      L14: Shield
    Each of the 4 Pri layers has 1 turn per leg (2 series turns per cell via 2 parallel groups of 2 layers -> 2 turns/cell x 2 cells = 4 primary turns total).
    Each Sec+ / Sec- half has 4 layers in parallel, 1 turn each -> 1 turn secondary.
    """
    core = get_core("EPC9149_CELL")
    material = get_material("ML91S")
    # 14-layer 1.6 mm FR-4 PCB with 2 oz (70 um) copper -> ~0.075 mm dielectric spacing between layers
    stackup = PCBStackup(
        num_layers=14,
        copper_oz=2.0,
        dielectric_thickness_m=0.075e-3,
        dielectric_er=4.2,
        via_drill_m=0.35e-3,
        via_plating_m=25e-6,
        vias_per_transition=12,
    )
    layers = [
        WindingLayer(role="SHIELD", turns=1, parallel_group=0, polarity=0),
        WindingLayer(role="S", turns=1, parallel_group=1, polarity=-1),
        WindingLayer(role="P", turns=1, parallel_group=0, polarity=1),
        WindingLayer(role="S", turns=1, parallel_group=0, polarity=1),
        WindingLayer(role="S", turns=1, parallel_group=0, polarity=1),
        WindingLayer(role="P", turns=1, parallel_group=0, polarity=1),
        WindingLayer(role="S", turns=1, parallel_group=1, polarity=-1),
        WindingLayer(role="S", turns=1, parallel_group=1, polarity=-1),
        WindingLayer(role="P", turns=1, parallel_group=1, polarity=1),
        WindingLayer(role="S", turns=1, parallel_group=0, polarity=1),
        WindingLayer(role="S", turns=1, parallel_group=0, polarity=1),
        WindingLayer(role="P", turns=1, parallel_group=1, polarity=1),
        WindingLayer(role="S", turns=1, parallel_group=1, polarity=-1),
        WindingLayer(role="SHIELD", turns=1, parallel_group=0, polarity=0),
    ]
    return InterleavedPlanarTransformer(
        name=name,
        core=core,
        material=material,
        stackup=stackup,
        layers=layers,
        gap_m=gap_m,
        matrix_cells=2,
        primary_cells_in_series=True,
        secondary_cells_in_parallel=True,
        edge_clearance_m=0.35e-3,
        temp_c=85.0,
    )


def build_epc9149_benchmark() -> PublishedBenchmark:
    """EPC9149: 48V->12V, 1 kW, 1 MHz GaN LLC 4:1 planar matrix transformer."""
    xfmr = _build_epc_matrix_xfmr("EPC9149_1MHz_1kW", gap_m=380e-6)
    return PublishedBenchmark(
        benchmark_id="epc9149",
        title="EPC9149 48V->12V 1kW 1MHz GaN LLC Matrix Transformer",
        source="EPC9149-EPC9174 Transformer Overview (pp. 2, 6, 9, 11-12) & How2AppNote022",
        component=xfmr,
        freq_hz=1.0e6,
        v_pri_v=48.0,
        i_pri_rms_a=21.0,
        i_sec_rms_a=42.0,
        p_out_w=1000.0,
        waveform="triangular",
        ref_lm_h=2.2e-6,
        ref_llk_h=6.4e-9,
        ref_p_cu_w=4.7,     # EPC p. 12: Pri ~2.6W + Sec ~2.1W
        ref_p_core_w=1.0,   # EPC p. 12: Core ~1.0W
        ref_p_total_w=5.7,  # EPC p. 12: Total ~5.7W (notes proximity/fringing excluded in EPC's estimate)
        notes="190 um Kapton gap, ML91S core (mu_i=900), 14-layer 2 oz interleaved PCB",
    )


def build_epc9174_benchmark() -> PublishedBenchmark:
    """EPC9174: 48V->12V, 1.2 kW, 1 MHz GaN LLC 4:1 planar matrix transformer."""
    xfmr = _build_epc_matrix_xfmr("EPC9174_1MHz_1p2kW", gap_m=500e-6)
    return PublishedBenchmark(
        benchmark_id="epc9174",
        title="EPC9174 48V->12V 1.2kW 1MHz GaN LLC Matrix Transformer",
        source="EPC9149-EPC9174 Transformer Overview (pp. 3, 11, 13)",
        component=xfmr,
        freq_hz=1.0e6,
        v_pri_v=48.0,
        i_pri_rms_a=25.0,
        i_sec_rms_a=50.0,
        p_out_w=1200.0,
        waveform="triangular",
        ref_lm_h=1.8e-6,
        ref_llk_h=6.4e-9,
        ref_p_cu_w=6.7,     # EPC p. 13: Pri ~3.7W + Sec ~3.0W
        ref_p_core_w=1.1,   # EPC p. 13: Core ~1.1W
        ref_p_total_w=7.8,
        notes="250 um Kapton gap, ML91S core, 14-layer 2 oz interleaved PCB",
    )


def build_ouyang2012_benchmarks() -> List[PublishedBenchmark]:
    """Ouyang, Thomsen, Andersen (IEEE TIE 2012) Tables I & II: 3 interleaving sequences on EELP64/N87.

    8:4 (2:1) turns ratio, 4 primary layers in series (2 turns/layer = 8 turns) and
    4 secondary layers in parallel (4 turns/layer = 4 turns), 2 oz (70 um) copper,
    0.1 mm Kapton tape insulator (Er ~ 3.4), measured at 50 kHz.
    """
    specs = [
        ("ouyang2012_non_interleaved", "Ouyang 2012 Non-Interleaved (PPPP-SSSS)", ["P", "P", "P", "P", "S", "S", "S", "S"], 6.55e-3, 32.2e-3, 324e-9, 1.15e-9),
        ("ouyang2012_psps", "Ouyang 2012 Interleaved (P-S-P-S-P-S-P-S)", ["P", "S", "P", "S", "P", "S", "P", "S"], 6.14e-3, 9.14e-3, 43.8e-9, 9.41e-9),
        ("ouyang2012_pssp", "Ouyang 2012 Symmetric (P-S-S-P-P-S-S-P)", ["P", "S", "S", "P", "P", "S", "S", "P"], 6.21e-3, 10.1e-3, 47.4e-9, 4.24e-9),
    ]
    out: List[PublishedBenchmark] = []
    for bid, title, seq, rdc, rac, llk, cstr in specs:
        # Per Ouyang 2012 Table I: N2/N1 = 2:1 (8:4), Primary = 4 layers x 1 turn of 0.25 mm Cu foil (7.18 oz),
        # Secondary = 4 layers in parallel of 2 oz (70 um) PCB copper (effectively 4*70 um = 0.28 mm per secondary layer),
        # 0.1 mm Kapton tape insulator (Er ~ 3.4).
        layer_oz = [0.25e-3 / 35.0e-6 if tok == "P" else 4.0 * 70e-6 / 35.0e-6 for tok in seq]
        xfmr = InterleavedPlanarTransformer.from_sequence(
            name=bid,
            core_name="EELP64",
            material_name="N87",
            sequence=seq,
            turns_per_primary_layer=1,
            turns_per_secondary_layer=2,
            copper_oz=2.0,
            dielectric_thickness_m=0.10e-3,
            dielectric_er=3.4,
            gap_m=0.0,
            matrix_cells=1,
            parallel_secondary_layers=False,
            parallel_primary_layers=False,
            trace_spacing_m=0.4e-3,
            temp_c=25.0,
        )
        xfmr.stackup.layer_copper_oz = layer_oz
        out.append(
            PublishedBenchmark(
                benchmark_id=bid,
                title=title,
                source="Z. Ouyang, O. C. Thomsen, M. A. E. Andersen, IEEE TIE vol. 59 no. 7 (2012), Tables I-II",
                component=xfmr,
                freq_hz=50e3,
                v_pri_v=50.0,
                i_pri_rms_a=20.0,
                i_sec_rms_a=None,
                p_out_w=1000.0,
                waveform="triangular",
                ref_llk_h=llk,
                ref_rdc_ohm=rdc,
                ref_rac_ohm=rac,
                ref_ciw_f=cstr,
                notes="EELP64/N87, 8:4 turns, 2 oz Cu, 0.1 mm Kapton; measured on impedance analyzer at 50 kHz",
            )
        )
    return out


def build_spiral_2l_20mm_benchmark() -> PublishedBenchmark:
    """2-Layer 20 mm 5-Turn Air-Core Planar Spiral Inductor (100 kHz - 5 MHz FastHenry/Greenhouse reference)."""
    spiral = PlanarSpiralInductor(
        name="Spiral2L_20mm_5T",
        shape="rectangular",
        outer_diameter_m=20.0e-3,
        turns_per_layer=5,
        trace_width_m=0.6e-3,
        trace_spacing_m=0.3e-3,
        stackup=PCBStackup(
            num_layers=2,
            copper_oz=2.0,
            dielectric_thickness_m=1.5e-3,
            dielectric_er=4.2,
            via_drill_m=0.4e-3,
        ),
        layers_in_series=True,
        temp_c=25.0,
    )
    return PublishedBenchmark(
        benchmark_id="spiral2l_20mm_5mhz",
        title="2-Layer 20mm 5T Planar Spiral Inductor (5 MHz)",
        source="FastHenry 3.0.1 & Greenhouse benchmark (Mohan JSSC 1999)",
        component=spiral,
        freq_hz=5.0e6,
        v_pri_v=0.0,
        i_pri_rms_a=1.0,
        i_sec_rms_a=None,
        p_out_w=None,
        waveform="sinusoidal",
        ref_lm_h=2.201e-6,    # FastHenry 3.0.1 reference at 100 kHz (2.198 uH Greenhouse)
        ref_rdc_ohm=0.264,    # FastHenry DC resistance
        ref_rac_ohm=0.607,    # FastHenry 5 MHz AC resistance
        notes="20 mm OD, 0.6 mm track, 0.3 mm gap, 2 oz Cu, 1.5 mm FR-4",
    )


def all_benchmarks() -> List[PublishedBenchmark]:
    return [
        build_epc9149_benchmark(),
        build_epc9174_benchmark(),
        *build_ouyang2012_benchmarks(),
        build_spiral_2l_20mm_benchmark(),
    ]
