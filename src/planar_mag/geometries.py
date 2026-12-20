"""Guided-branching catalogue: inductor and transformer geometries with benefit descriptions.

Pure Python standard library. The GUI shows these choices in the symmetrical Step 2 geometry chooser
after the user picks "Make an Inductor" or "Make a Transformer".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class InductorGeometry:
    key: str
    title: str
    benefit: str
    shape: str            # geometry.IndSpec.shape: "rect" or "circle"
    style: str            # "air" | "sheet" | "core"
    pareto_mode: str      # backing mode used for the DCR vs L chart: "air" | "top" | "both"


@dataclass(frozen=True)
class TransformerGeometry:
    key: str
    title: str
    benefit: str
    style: str            # "planar_core" | "coreless_spiral"


INDUCTOR_GEOMETRIES: List[InductorGeometry] = [
    InductorGeometry(
        key="square",
        title="Rectangular Spiral",
        benefit=("Maximum inductance per unit PCB area; no board cutouts. "
                 "Optional ferrite sheet (Top / Both Sides)."),
        shape="rect", style="air", pareto_mode="air"),
    InductorGeometry(
        key="circle",
        title="Circular Spiral",
        benefit=("Lowest DCR and highest Q for a given inductance; smoother current flow. "
                 "Optional ferrite sheet (Top / Both Sides)."),
        shape="circle", style="air", pareto_mode="air"),
    InductorGeometry(
        key="core",
        title="Gapped Planar Core (E / ER / PQ)",
        benefit=("Highest inductance and closed-flux shielding using standard planar ferrite cores "
                 "and Edge.Cuts slots."),
        shape="rect", style="core", pareto_mode="air"),
]

TRANSFORMER_GEOMETRIES: List[TransformerGeometry] = [
    TransformerGeometry(
        key="planar_core",
        title="Planar Core Transformer (E / ER / PQ)",
        benefit=("High magnetizing inductance, tight coupling, and closed-flux shielding using "
                 "standard planar ferrite cores and Edge.Cuts slots."),
        style="planar_core"),
    TransformerGeometry(
        key="coreless_spiral",
        title="Coreless PCB Spiral Transformer",
        benefit=("No ferrite core or board cutouts; ultra-low profile for MHz isolation and "
                 "RF/gate-drive coupling. Optional ferrite sheet (Top / Both Sides)."),
        style="coreless_spiral"),
]

SHEET_CHOICES = (("none", "None"), ("top", "Top"), ("both", "Both Sides"))

GEOMETRY_BY_KEY: Dict[str, InductorGeometry] = {g.key: g for g in INDUCTOR_GEOMETRIES}
TRANSFORMER_BY_KEY: Dict[str, TransformerGeometry] = {g.key: g for g in TRANSFORMER_GEOMETRIES}

TRANSFORMER_GEOMETRY_TITLE = TRANSFORMER_GEOMETRIES[0].title
TRANSFORMER_BENEFIT = TRANSFORMER_GEOMETRIES[0].benefit

BRANCH_INDUCTOR = ("Make an Inductor", "Rectangular spiral, circular spiral, or gapped planar core.")
BRANCH_TRANSFORMER = ("Make a Transformer", "Planar ferrite core or coreless PCB spiral transformer.")


def geometry_for(style: str, shape: str) -> InductorGeometry:
    """Best matching catalogue entry for an inductor style / spiral shape."""
    if style == "core":
        return GEOMETRY_BY_KEY["core"]
    return GEOMETRY_BY_KEY["circle" if shape == "circle" else "square"]


def copper_layer_names(n: int) -> List[str]:
    """KiCad copper layer names top to bottom for an n-layer board."""
    n = max(1, int(n))
    if n == 1:
        return ["F.Cu"]
    return ["F.Cu"] + ["In%d.Cu" % i for i in range(1, n - 1)] + ["B.Cu"]


def default_layer_selection(n_board: int, n_used: Optional[int] = None) -> Tuple[int, ...]:
    """Top n_used copper layers (all layers when n_used is None)."""
    n_board = max(1, int(n_board))
    k = n_board if not n_used else max(1, min(int(n_used), n_board))
    return tuple(range(k))
