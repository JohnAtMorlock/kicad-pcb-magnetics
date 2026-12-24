"""planar_engine: Open-source Python-first planar magnetics PCB design engine (100 kHz - 10 MHz)."""

__version__ = "0.1.0"

from .models.materials import CoreMaterial, SteinmetzBand, get_material, list_materials, load_mas_material
from .models.cores import PlanarCoreGeometry, get_core, list_cores, load_mas_core_shape
from .models.geometry import (
    PCBStackup,
    WindingLayer,
    InterleavedPlanarTransformer,
    PlanarSpiralInductor,
)
from .physics.analyzer import analyze_transformer, analyze_spiral, DesignReport

__all__ = [
    "__version__",
    "CoreMaterial",
    "SteinmetzBand",
    "get_material",
    "list_materials",
    "load_mas_material",
    "PlanarCoreGeometry",
    "get_core",
    "list_cores",
    "load_mas_core_shape",
    "PCBStackup",
    "WindingLayer",
    "InterleavedPlanarTransformer",
    "PlanarSpiralInductor",
    "analyze_transformer",
    "analyze_spiral",
    "DesignReport",
]
