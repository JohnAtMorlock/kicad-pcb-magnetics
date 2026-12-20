"""planar_mag - planar magnetics design helpers for KiCad (pure Python standard library).

Modules
-------
cores      planar ferrite core and material library (nominal figures, verify against vendor data)
physics    inductance, Dowell AC resistance with interleaving, capacitance / SRF, core loss, loss breakdown
geometry   planar spiral / ring / via / core-slot geometry, window-fit and clearance validation
kicad_gen  writes the geometry to a .kicad_pcb with pcbnew (only module that needs KiCad)
example    the 1 MHz E22/6/16 four-layer interleaved transformer used in the docs and tests
"""
__version__ = "0.1.0"
