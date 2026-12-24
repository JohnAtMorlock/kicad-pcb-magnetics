"""Parametric 2D/3D copper and core geometry models for planar transformers and spiral inductors."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Literal, Optional, Sequence, Tuple

from .cores import PlanarCoreGeometry, get_core
from .materials import CoreMaterial, get_material

COPPER_OZ_TO_M = 35.0e-6    # 1 oz/ft^2 copper thickness = 35.0 um (nominal finished copper)
COPPER_RHO_20C = 1.7241e-8  # Ohm*m at 20 C (IEC 60028 100% IACS annealed copper, sigma = 5.8e7 S/m)
COPPER_ALPHA_T = 0.00393    # 1/K temperature coefficient of copper


def copper_resistivity(temp_c: float) -> float:
    return COPPER_RHO_20C * (1.0 + COPPER_ALPHA_T * (temp_c - 20.0))


def skin_depth(freq_hz: float, temp_c: float = 25.0) -> float:
    """Electromagnetic skin depth delta [m] in copper."""
    mu0 = 4.0 * math.pi * 1e-7
    rho = copper_resistivity(temp_c)
    return math.sqrt(rho / (math.pi * max(freq_hz, 1.0) * mu0))


@dataclass
class PCBStackup:
    """Multi-layer PCB stackup specification (1 to 16+ layers, 1-4 oz copper)."""
    num_layers: int = 4
    copper_oz: float = 2.0
    dielectric_thickness_m: float = 0.2e-3   # Layer-to-layer dielectric spacing
    dielectric_er: float = 4.2               # FR-4 typical Er at 1-10 MHz
    dielectric_material: str = "FR4"         # Substrate label for KiCad stackup (e.g. FR4, Rogers, Al2O3, AlN, IMS)
    dielectric_loss_tangent: float = 0.02    # Substrate tan(delta)
    solder_mask_er: float = 3.5
    via_drill_m: float = 0.3e-3
    via_plating_m: float = 25.0e-6
    vias_per_transition: int = 4
    layer_copper_oz: Optional[List[float]] = None  # Optional per-layer override
    via_pad_m: Optional[float] = None              # Explicit via pad diameter [m] (default: drill + 2*0.15mm)
    via_clearance_m: float = 0.2e-3                # Minimum copper-to-copper via clearance [m]
    via_min_annular_ring_m: float = 0.10e-3        # Fab minimum annular ring [m] (IPC Class 2)
    via_type: Literal["through", "blind", "buried", "microvia"] = "through"
    layer_dielectric_m: Optional[List[float]] = None  # Optional per-gap dielectric thicknesses [m], len = num_layers - 1
    etch_factor: Optional[float] = None               # Optional trapezoidal etch factor EF = t / dw_side (typical 2.0-3.5)
    solder_mask_thickness_m: float = 0.0              # Optional outer-layer solder mask thickness [m] (e.g. 20e-6)
    surface_finish: Literal["none", "hasl", "osp", "enig"] = "none"
    enig_ni_thickness_m: float = 4.0e-6               # Electroless Ni-P thickness [m] (typical 3-5 um)
    enig_ni_mu_r: float = 3.0                         # Electroless Ni-P relative permeability (1 paramagnetic .. 50+ low-P)
    enig_ni_rho_ohm_m: float = 7.5e-7                 # Electroless Ni-P resistivity [Ohm*m]
    enig_au_thickness_m: float = 0.08e-6              # Immersion Au flash thickness [m] (typical 0.05-0.10 um)

    def __post_init__(self) -> None:
        if self.num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if not (math.isfinite(self.copper_oz) and self.copper_oz > 0):
            raise ValueError("copper_oz must be positive and finite")
        if not math.isfinite(self.dielectric_thickness_m) or self.dielectric_thickness_m < 0:
            raise ValueError("dielectric_thickness_m must be non-negative and finite")
        if self.num_layers > 1 and self.dielectric_thickness_m <= 0:
            raise ValueError("dielectric_thickness_m must be positive when num_layers > 1")
        if not (math.isfinite(self.via_drill_m) and self.via_drill_m > 0):
            raise ValueError("via_drill_m must be positive and finite (e.g. 0.20-0.40 mm)")
        if not (math.isfinite(self.via_plating_m) and self.via_plating_m > 0):
            raise ValueError("via_plating_m must be positive and finite (typical 20-25 um)")
        if self.vias_per_transition < 0:
            raise ValueError("vias_per_transition cannot be negative")
        if self.via_pad_m is not None and not (math.isfinite(self.via_pad_m) and self.via_pad_m > 0):
            raise ValueError("via_pad_m must be positive and finite when specified")
        if not (math.isfinite(self.via_clearance_m) and self.via_clearance_m >= 0):
            raise ValueError("via_clearance_m must be non-negative and finite")
        if not (math.isfinite(self.via_min_annular_ring_m) and self.via_min_annular_ring_m >= 0):
            raise ValueError("via_min_annular_ring_m must be non-negative and finite")
        if self.via_type not in ("through", "blind", "buried", "microvia"):
            raise ValueError(f"Unsupported via_type '{self.via_type}'")
        if self.layer_copper_oz is not None:
            if len(self.layer_copper_oz) != self.num_layers:
                raise ValueError("layer_copper_oz length must match num_layers")
            if any(not (math.isfinite(oz) and oz > 0) for oz in self.layer_copper_oz):
                raise ValueError("All layer_copper_oz entries must be positive and finite")
        if self.layer_dielectric_m is not None:
            expected_gaps = max(self.num_layers - 1, 0)
            if len(self.layer_dielectric_m) != expected_gaps:
                raise ValueError(f"layer_dielectric_m length must match num_layers - 1 ({expected_gaps})")
            if any(not (math.isfinite(d) and d > 0) for d in self.layer_dielectric_m):
                raise ValueError("All layer_dielectric_m entries must be positive and finite")
        if self.etch_factor is not None and not (math.isfinite(self.etch_factor) and self.etch_factor > 0):
            raise ValueError("etch_factor must be positive and finite when specified")
        if not (math.isfinite(self.solder_mask_thickness_m) and self.solder_mask_thickness_m >= 0):
            raise ValueError("solder_mask_thickness_m must be non-negative and finite")
        if self.surface_finish not in ("none", "hasl", "osp", "enig"):
            raise ValueError(f"Unsupported surface_finish={self.surface_finish!r}")

    def layer_thickness_m(self, layer_idx: int = 0) -> float:
        oz = self.layer_copper_oz[layer_idx] if self.layer_copper_oz else self.copper_oz
        return oz * COPPER_OZ_TO_M

    def dielectric_between_m(self, gap_idx: int) -> float:
        """Dielectric thickness [m] between copper layer gap_idx and gap_idx + 1."""
        if self.layer_dielectric_m is not None:
            return float(self.layer_dielectric_m[gap_idx])
        return float(self.dielectric_thickness_m)

    @property
    def total_thickness_m(self) -> float:
        cu_sum = sum(self.layer_thickness_m(i) for i in range(self.num_layers))
        diel_sum = sum(self.dielectric_between_m(i) for i in range(max(self.num_layers - 1, 0)))
        return cu_sum + diel_sum

    def layer_z_centers_m(self) -> List[float]:
        """Z-center coordinate of each copper layer from top (layer 0 at z=0 downward)."""
        zs: List[float] = []
        z = 0.0
        for i in range(self.num_layers):
            t = self.layer_thickness_m(i)
            zs.append(z + 0.5 * t)
            if i < self.num_layers - 1:
                z += t + self.dielectric_between_m(i)
            else:
                z += t
        return zs


@dataclass
class WindingLayer:
    """One copper layer in a planar transformer stackup."""
    role: Literal["P", "S", "SHIELD"]   # Primary, Secondary, or Faraday shield
    turns: int = 1                       # Turns on this copper layer
    parallel_group: int = 0              # Layers with same (role, parallel_group) are paralleled
    polarity: int = 1                    # +1 or -1 (for center-tapped Sec+ / Sec-)
    shield_split: bool = True            # True = properly slotted Faraday shield; False = closed/shorted loop
    shield_slot_width_m: float = 0.5e-3  # Split slot width [m] for Faraday shield
    trace_width_m: Optional[float] = None
    trace_spacing_m: float = 0.25e-3


@dataclass
class InterleavedPlanarTransformer:
    """Parametric interleaved planar transformer (including matrix-transformer cells).

    Supports arbitrary P/S interleaving sequences (e.g. ["P", "S", "P", "S"],
    ["P", "S", "S", "P"], or full 14-layer EPC9149 shield/sec/pri stackups),
    copper weights 1-4 oz, 2-16+ layers, air gap, and matrix-cell arrays.
    """
    name: str
    core: PlanarCoreGeometry
    material: CoreMaterial
    stackup: PCBStackup
    layers: List[WindingLayer]
    gap_m: float = 0.0                   # Total magnetic path air gap [m]
    matrix_cells: int = 1                # Number of identical matrix transformer cells (e.g. 2 for EPC9149)
    primary_cells_in_series: bool = True
    secondary_cells_in_parallel: bool = True
    edge_clearance_m: float = 0.35e-3    # Copper-to-core-slot clearance on each side [m]
    mlt_override_m: Optional[float] = None
    temp_c: float = 85.0

    def __post_init__(self) -> None:
        if len(self.layers) != self.stackup.num_layers:
            raise ValueError(
                f"layers ({len(self.layers)}) must match stackup.num_layers ({self.stackup.num_layers})"
            )
        if self.matrix_cells < 1:
            raise ValueError("matrix_cells must be >= 1")

    @classmethod
    def from_sequence(
        cls,
        name: str,
        core_name: str,
        material_name: str,
        sequence: Sequence[str],
        turns_per_primary_layer: int = 2,
        turns_per_secondary_layer: int = 1,
        copper_oz: float = 2.0,
        dielectric_thickness_m: float = 0.15e-3,
        dielectric_er: float = 4.2,
        gap_m: float = 0.0,
        matrix_cells: int = 1,
        parallel_secondary_layers: bool = True,
        parallel_primary_layers: bool = False,
        trace_spacing_m: float = 0.25e-3,
        temp_c: float = 85.0,
        layer_copper_oz: Optional[List[float]] = None,
        layer_dielectric_m: Optional[List[float]] = None,
        shield_split: bool = True,
    ) -> "InterleavedPlanarTransformer":
        """Convenience builder from a layer sequence like ['P','S','P','S'] or ['SHIELD','S-','P','S+']."""
        core = get_core(core_name)
        material = get_material(material_name)
        stackup = PCBStackup(
            num_layers=len(sequence),
            copper_oz=copper_oz,
            dielectric_thickness_m=dielectric_thickness_m,
            dielectric_er=dielectric_er,
            layer_copper_oz=layer_copper_oz,
            layer_dielectric_m=layer_dielectric_m,
        )
        layers: List[WindingLayer] = []
        p_grp = 0
        s_grp = 0
        for token in sequence:
            tok = token.strip().upper()
            if tok in ("P", "PRI", "PRIMARY"):
                layers.append(
                    WindingLayer(
                        role="P",
                        turns=turns_per_primary_layer,
                        parallel_group=0 if parallel_primary_layers else p_grp,
                        polarity=1,
                        trace_spacing_m=trace_spacing_m,
                    )
                )
                p_grp += 1
            elif tok in ("S", "SEC", "SECONDARY", "S+", "SEC+"):
                layers.append(
                    WindingLayer(
                        role="S",
                        turns=turns_per_secondary_layer,
                        parallel_group=0 if parallel_secondary_layers else s_grp,
                        polarity=1,
                        trace_spacing_m=trace_spacing_m,
                    )
                )
                s_grp += 1
            elif tok in ("S-", "SEC-"):
                layers.append(
                    WindingLayer(
                        role="S",
                        turns=turns_per_secondary_layer,
                        parallel_group=1 if parallel_secondary_layers else s_grp,
                        polarity=-1,
                        trace_spacing_m=trace_spacing_m,
                    )
                )
                s_grp += 1
            elif tok in ("SHIELD", "SH", "G"):
                layers.append(WindingLayer(role="SHIELD", turns=1, parallel_group=0, polarity=0, shield_split=shield_split))
            else:
                raise ValueError(f"Unrecognized layer token '{token}'")
        return cls(
            name=name,
            core=core,
            material=material,
            stackup=stackup,
            layers=layers,
            gap_m=gap_m,
            matrix_cells=matrix_cells,
            temp_c=temp_c,
        )

    @property
    def usable_window_w_m(self) -> float:
        return max(self.core.window_w_m - 2.0 * self.edge_clearance_m, 0.2e-3)

    @property
    def mlt_m(self) -> float:
        return self.mlt_override_m if self.mlt_override_m is not None else self.core.mlt_m

    def effective_trace_width_m(self, layer: WindingLayer) -> float:
        if layer.trace_width_m is not None:
            return layer.trace_width_m
        if layer.role == "SHIELD":
            return self.usable_window_w_m
        n = max(layer.turns, 1)
        w = (self.usable_window_w_m - (n - 1) * layer.trace_spacing_m) / n
        return max(w, 0.15e-3)

    def turns_per_cell(self, role: Literal["P", "S"]) -> int:
        """Net series turns per matrix cell for primary or secondary."""
        groups: dict[int, int] = {}
        for lyr in self.layers:
            if lyr.role == role:
                # Within a parallel group, turns are in parallel (same turn count)
                groups[lyr.parallel_group] = max(groups.get(lyr.parallel_group, 0), lyr.turns)
        # If center-tapped (+1 and -1 polarities), report turns per half-winding for S if both exist
        if role == "S":
            pos_groups = {l.parallel_group: l.turns for l in self.layers if l.role == "S" and l.polarity >= 0}
            neg_groups = {l.parallel_group: l.turns for l in self.layers if l.role == "S" and l.polarity < 0}
            if pos_groups and neg_groups:
                return sum(pos_groups.values())
        return sum(groups.values())

    @property
    def n_primary_total(self) -> int:
        n_cell = self.turns_per_cell("P")
        return n_cell * (self.matrix_cells if self.primary_cells_in_series else 1)

    @property
    def n_secondary_total(self) -> int:
        n_cell = self.turns_per_cell("S")
        return n_cell * (1 if self.secondary_cells_in_parallel else self.matrix_cells)

    @property
    def turns_ratio(self) -> float:
        return self.n_primary_total / max(self.n_secondary_total, 1)


@dataclass
class PlanarSpiralInductor:
    """Multi-layer planar spiral inductor (circular, octagonal, or rectangular; air-core or ferrite)."""
    name: str
    shape: Literal["rectangular", "octagonal", "circular"] = "rectangular"
    outer_diameter_m: float = 20.0e-3
    turns_per_layer: int = 5
    trace_width_m: float = 0.6e-3
    trace_spacing_m: float = 0.3e-3
    stackup: PCBStackup = field(default_factory=lambda: PCBStackup(num_layers=2, copper_oz=2.0, dielectric_thickness_m=1.5e-3))
    layers_in_series: bool = True
    core: Optional[PlanarCoreGeometry] = None
    material: Optional[CoreMaterial] = None
    gap_m: float = 0.0
    temp_c: float = 25.0
    outer_height_m: Optional[float] = None   # Optional Y-axis outer span for non-square rectangular coils
    ground_plane_distance_m: Optional[float] = None  # Optional distance to underlying reference/ground plane [m]
    ground_plane_er: float = 4.4                     # Dielectric relative permittivity to ground plane
    ground_plane_thickness_m: float = 35.0e-6        # Ground plane copper thickness [m] (default 1 oz)
    ground_plane_sigma: float = 5.8e7                # Ground plane conductivity [S/m] (IEC 60028 100% IACS)

    def __post_init__(self) -> None:
        if self.core is None:
            self.core = get_core("AIR")
        if self.material is None:
            self.material = get_material("AIR")
        if self.turns_per_layer < 1:
            raise ValueError("turns_per_layer must be >= 1")
        if not (math.isfinite(self.outer_diameter_m) and self.outer_diameter_m > 0):
            raise ValueError("outer_diameter_m must be positive and finite")
        if self.outer_height_m is not None and not (math.isfinite(self.outer_height_m) and self.outer_height_m > 0):
            raise ValueError("outer_height_m must be positive and finite when specified")
        if not (math.isfinite(self.trace_width_m) and self.trace_width_m > 0):
            raise ValueError("trace_width_m must be positive and finite")
        if not (math.isfinite(self.trace_spacing_m) and self.trace_spacing_m >= 0):
            raise ValueError("trace_spacing_m must be non-negative and finite")
        if self.ground_plane_distance_m is not None and not (
            math.isfinite(self.ground_plane_distance_m) and self.ground_plane_distance_m > 0
        ):
            raise ValueError("ground_plane_distance_m must be positive and finite when specified")
        if not (math.isfinite(self.ground_plane_er) and self.ground_plane_er > 0):
            raise ValueError("ground_plane_er must be positive and finite")
        if not (math.isfinite(self.ground_plane_thickness_m) and self.ground_plane_thickness_m > 0):
            raise ValueError("ground_plane_thickness_m must be positive and finite")
        if not (math.isfinite(self.ground_plane_sigma) and self.ground_plane_sigma > 0):
            raise ValueError("ground_plane_sigma must be positive and finite")
        if self.inner_diameter_m <= 0:
            raise ValueError(
                f"Spiral geometry does not fit: d_out={self.outer_diameter_m*1e3:.2f}x{self.effective_outer_height_m*1e3:.2f} mm, "
                f"turns={self.turns_per_layer}, w={self.trace_width_m*1e3:.2f} mm, s={self.trace_spacing_m*1e3:.2f} mm"
            )

    @property
    def effective_outer_height_m(self) -> float:
        return self.outer_height_m if (self.outer_height_m is not None and self.shape == "rectangular") else self.outer_diameter_m

    @property
    def pitch_m(self) -> float:
        return self.trace_width_m + self.trace_spacing_m

    @property
    def inner_diameter_m(self) -> float:
        d_min = min(self.outer_diameter_m, self.effective_outer_height_m)
        return d_min - 2.0 * (
            self.turns_per_layer * self.trace_width_m + (self.turns_per_layer - 1) * self.trace_spacing_m
        )

    @property
    def avg_diameter_m(self) -> float:
        d_x = self.outer_diameter_m
        d_y = self.effective_outer_height_m
        winding_span = 2.0 * (self.turns_per_layer * self.trace_width_m + (self.turns_per_layer - 1) * self.trace_spacing_m)
        d_in_x = d_x - winding_span
        d_in_y = d_y - winding_span
        return 0.25 * (d_x + d_y + d_in_x + d_in_y)

    @property
    def fill_ratio(self) -> float:
        return (self.outer_diameter_m - self.inner_diameter_m) / (self.outer_diameter_m + self.inner_diameter_m)

    @property
    def total_turns(self) -> int:
        return self.turns_per_layer * (self.stackup.num_layers if self.layers_in_series else 1)

    def centerline_segments_2d(self, layer_idx: int = 0) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
        """Generate 2D centerline copper segments [(x0,y0),(x1,y1)] in meters for one layer.

        For layer_idx % 2 == 1 (series-aiding opposite spiral), mirrors x so current spirals
        in the same magnetic sense when transitioning through the center via.
        """
        segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        p = self.pitch_m
        r_start = 0.5 * self.outer_diameter_m - 0.5 * self.trace_width_m
        mirror = -1.0 if (self.layers_in_series and layer_idx % 2 == 1) else 1.0

        if self.shape == "rectangular":
            rx_start = 0.5 * self.outer_diameter_m - 0.5 * self.trace_width_m
            ry_start = 0.5 * self.effective_outer_height_m - 0.5 * self.trace_width_m
            pts: List[Tuple[float, float]] = []
            # Walk inward clockwise starting from (-rx_start, -ry_start)
            pts.append((-rx_start, -ry_start))
            for k in range(self.turns_per_layer):
                rx = rx_start - k * p
                ry = ry_start - k * p
                rx_in = rx - p
                ry_in = ry - p
                pts.append((rx, -ry))
                pts.append((rx, ry))
                pts.append((-rx, ry))
                if k < self.turns_per_layer - 1:
                    pts.append((-rx, -ry_in))
                    pts.append((-rx_in, -ry_in))
                else:
                    pts.append((-rx, -(ry - 0.5 * p)))
            raw = [((mirror * a[0], a[1]), (mirror * b[0], b[1])) for a, b in zip(pts[:-1], pts[1:])]
            if mirror < 0:
                raw = [(b, a) for a, b in reversed(raw)]
            segs.extend(raw)
        else:
            n_sides = 8 if self.shape == "octagonal" else 32
            total_steps = self.turns_per_layer * n_sides
            # Circumscribe flat-to-flat diameter d_out (Mohan 1999 convention) and span (turns-1) pitches
            cos_corr = 1.0 / math.cos(math.pi / n_sides)
            r_span = max(self.turns_per_layer - 1, 0) * p
            pts = []
            for step in range(total_steps + 1):
                frac = step / total_steps
                theta = 2.0 * math.pi * (step / n_sides)
                r = (r_start - frac * r_span) * cos_corr
                pts.append((mirror * r * math.cos(theta), r * math.sin(theta)))
            raw = list(zip(pts[:-1], pts[1:]))
            if mirror < 0:
                raw = [(b, a) for a, b in reversed(raw)]
            segs.extend(raw)
        return segs

    def total_length_per_layer_m(self) -> float:
        segs = self.centerline_segments_2d(0)
        return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs)
