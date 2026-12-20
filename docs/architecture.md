# Architecture: planar magnetics suite for KiCad

Three tools share one engine. The engine is pure Python standard library; only the writer
(`kicad_gen.py`) and the planned dialogs need `pcbnew` / `wx`, which KiCad provides.

```
            +------------------- src/planar_mag (stdlib only) -------------------+
 dialogs -> |  cores.py     core + ferrite library, core slot outlines            |
 (planned)  |  physics.py   L, Dowell F_R(m), leakage, C / SRF, Steinmetz, loss   |
            |  geometry.py  spirals, C-turns, vias, validation, overlap areas     |
            |  analysis.py  Layout -> physics inputs -> numbers (Tool 3 glue)     |
            +-------------------------------+-------------------------------------+
                                            | Layout (tracks, vias, slots, nets)
                                  kicad_gen.py (pcbnew)  ->  .kicad_pcb + .kicad_pro
```

Units: millimetres for geometry, SI inside `physics.py` (the glue converts). Board origin = centre of the core;
x across the core length, y along the core depth. KiCad draws +y downward.

## Tool 1 - Planar spiral inductor and winding generator

Input: `IndSpec` (shape, layers, turns per layer, track width, pitch, inner half-size, copper, optional core).

* Shapes: `rect`, `octagon` (chamfered corners), `racetrack` (filleted corners, the natural fit around an E-core centre leg),
  `circle` (elliptic if ax != ay). All start at the bottom centre (0, -ay) and end at (0, -(ay + n pitch)), so the inner
  end takes a via and the outer end is reachable from the board edge.
* Any number of series layers: even counts alternate ccw / cw so the turns add; the layer-to-layer links are vias at the inner
  and outer ends alternately. Odd counts need `bridge=True`: the inner end returns on one extra layer.
* Entry stubs: the terminals are shifted sideways from the link vias so a through-via of one link never touches another layer's
  track (the clearance check proves it).
* Core-window cutouts: with `core=...` the slots for the centre and outer legs are added and every track and via is checked against them.
* Checks (`geometry.validate`): copper to copper (same layer and via barrels on every layer), copper to slot, minimum width.
* Numbers (`analysis.analyze_inductor`): Neumann-integral L of the actual path, Mohan L of one layer for comparison, R_dc, R_ac, skin depth.

## Tool 2 - Planar transformer and interleaving builder

Input: `XfmrSpec` (core, `EI` or `EE`, layer sequence, primary turns per layer, width, pitch, copper, dielectric, slot and edge clearances).

* Layer sequence is one letter per copper layer top to bottom: `PSPS`, `PPSS`, `SPPS`, ...; exactly two primary layers (in series, joined by a
  via at the inner ends, terminals P_IN / P_OUT at the outer ends) and one or more secondary layers.
* Secondary: one open turn (a C) per layer, all secondary layers in parallel (S_A / S_B via-array terminals). Turns ratio is
  Np : Ns = 2 n_p : 1 (limit of this first release; see roadmap for N-turn secondaries).
* The open side of the C is where the primary inner via passes, so one through-via serves the whole stack.
* Interleaving: the MMF profile through the stack is computed from the sequence; per layer `q = (F1^2 + F1 F2 + F2^2) / dF^2`
  and the winding's effective Dowell factor `m_eff = sqrt(mean q)`. P-S-P-S gives m = 1, P-P-S-S gives m = 2; S-P-P-S is m = 1 for both windings.
* Window fit: the builder raises when the primary turns do not fit between the two slot edges; `window_utilization` reports copper / window area;
  `board_fits_window` checks the PCB thickness against the window height (EI = one half, EE = two).
* Isolation: `validate` reports the vertical primary-secondary dielectric and the lateral primary-secondary distance (including through-via barrels) and
  fails when they are under the limits you pass. These are geometric distances only, not a safety-standard assessment.

## Tool 3 - High-frequency magnetics and loss analyzer

All inputs come from the `Layout` and an `Operating` point (f, V, power, waveform, ferrite, gap, copper temperature).

| Quantity | Model | Notes |
|---|---|---|
| Air-core spiral L | Mohan current-sheet, Wheeler; Neumann double integral on the real path | Neumann kernel softened by the conductor GMD (0.2235 (w+t)); within 15 % of Mohan in the tests |
| Gapped ferrite L, B_pk, I_sat | N^2 / (R_core + R_gap), McLyman fringing factor F = 1 + (lg / sqrt(Ae)) ln(2G / lg) | R_core = le / (mu0 mu_i Ae); gap is lumped in the centre leg |
| AC resistance F_R(f) | exact 1-D layer solution for any face MMFs (`layer_FR`) and the Dowell closed form with m (`dowell_FR`) | agree to 1e-6 when layers are averaged over a portion; porosity eta = w / pitch enters as Delta = h sqrt(eta) / delta |
| Harmonic copper loss | square wave = odd harmonics 4/(pi k) of the rms | each harmonic uses its own skin depth |
| Leakage inductance | energy in the MMF profile, MLT / b scaling | referred to the primary; 1-D estimate |
| Capacitance and SRF | parallel-plate overlap C from a 0.2 mm raster of the real copper, energy method with the voltage ramps of each layer, plus turn-to-turn | P-S pairs assumed uncorrelated in position, P-P pairs correlated; SRF = 1 / (2 pi sqrt(L_m C_eq)) |
| Core loss | Steinmetz anchored at (f_ref, B_ref); square wave via the iGSE factor (2/pi)^a / c_a | sine anchor near 100 degC; no temperature or DC-bias term |
| Breakdown | copper DC, copper AC excess, core; J_rms per layer; window fill | magnetizing current is not added to the copper loss |

## Data

`cores.py` holds the eight cores (E14/3.5/5, E18/4/10, E22/6/16, E32/6/20, E43/10/28, ER14.5/6, EQ25/5.6, PQ20/16) and four ferrites (3F36, 3F46, N87, N97).
**All numbers are nominal figures (IEC 62317-9 style outlines and typical datasheet values) that have not been verified against a vendor datasheet; each core carries a confidence tag
(`nominal` or `estimate`) and every value must be checked against the vendor PDF before manufacturing.**
Round-leg cores (ER, EQ, PQ) get a circular centre slot; the builders place rectangular spirals around it, which fits but wastes window area.

## KiCad writer

`kicad_gen.write_kicad_pcb` creates a real board with `pcbnew`: `n` copper layers, nets `PRI` / `SEC` / `COIL`, tracks (round caps), through vias, plated
terminal pads in one small footprint per terminal, an Edge.Cuts outline and the core slots; it also writes the matching `.kicad_pro` (clearance and copper-to-edge rules)
so `kicad-cli pcb drc` uses the same limits. `read_back` re-opens the saved file and counts what is in it; `run_drc` runs the KiCad DRC.

Known behaviour worth knowing:
* A winding is one copper conductor, so it carries one net. KiCad DRC does not check clearance between objects of the same net, which
  means turn-to-turn spacing inside a spiral is **not** covered by DRC. `geometry.validate` checks it (the tests show a 0.1 mm pitch error that DRC misses and the validator reports).
* The board is a stand-alone coil board. Placing the winding as a footprint inside a larger board (and a schematic symbol with pins) is a roadmap item.

## Inductor designer (ferrite sheets, Pareto solver)

`inductor_layout.plan_coil` decides feasibility and every geometric number of one coil (hole, via clusters, via ring, keepout area); `build_coil_layout` turns the plan into the same `geometry.Layout` the other tools use, so `geometry.validate`
and the KiCad writer work on it unchanged. `ferrite_sheet.sheet_model` evaluates the slab-image integral once per design for the three sheet modes (top / bottom / both) and the sheet flux density; `inductor_pareto.evaluate` combines it with the all-turn
filament inductance (elliptic mutuals), the Dowell resistance of `physics.stack_ac_resistance`, via barrels and the thermal / IPC / via / sheet limits. About 15 ms per design, so a 1400-design sweep takes 15 to 20 s in pure Python.
`kicad_gen.add_inductor_to_board` is the only place that touches `pcbnew`; it writes one `PCB_GROUP` and a sidecar JSON keyed by the group name.

## Accuracy and limits

* Dowell is 1-D: it assumes the field is parallel to the layers and ignores end-turn regions, corner crowding, 2-D edge effects, fringing from the gap and eddy currents in the core. Expect
  agreement of tens of percent with a field solver, better for the m ratio between sequences than for the absolute value.
* The core-loss anchors are approximate; the extrapolation from the anchor to the operating point can be off by a factor of two. Use the vendor Steinmetz fit or measured data for a real design.
* Capacitance depends on voltage correlation between overlapping layers; the uncorrelated assumption is neutral, not exact.
* Not validated against measurements or FEM in this release.
* The example is a design-stage layout, not a certified isolation barrier: 0.2 mm FR4 between windings is geometry the tool reports, nothing more.
