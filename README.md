# KiCad PCB Magnetics

**Planar PCB inductor designer for the KiCad PCB editor: pick a geometry, state a target inductance and a maximum DCR, and place the smallest footprint that meets them.**

KiCad PCB Magnetics (plugin name *Planar Inductor Designer*) designs rectangular and circular PCB spirals, with or
without a flexible ferrite sheet, and gapped planar-core inductors (E / ER / PQ). It reads the copper stackup and design
rules from the open board, searches the turns, trace width and layer combinations that meet your goal, and shows the
trade-off as a Pareto front. Click a point on the front to load that design, check its losses in the Loss Report, then
place it on the board or save it as a footprint. Pure Python standard library plus the wxPython and `pcbnew` that KiCad
already bundles, so there is nothing to install besides the plugin itself.

![The Planar Inductor Designer window for a rectangular spiral on an 8-layer, 2 oz board: design goal and board constraints on the left, result cards for inductance, DCR, footprint, turns and fit/DRC across the top, and the footprint-versus-DCR Pareto front with the current design highlighted](screenshots/gui_inductor.png)

*Rectangular spiral, Solve Footprint mode, with an 8-layer board read in: target 2 µH, max DCR 200 mΩ. The blue points are the Pareto front (31 designs); the orange square is the loaded design (1.16 µH, 146.3 mΩ, 7.5 × 7.5 mm).*

Version 0.3.0-alpha · License: MIT · KiCad 10.0 (SWIG plugin, tested on Linux)

> **Alpha release.** This first release (v1) covers the **inductor tool only**. Results come from analytic models and have
> not yet been checked against measured parts. Expect rough edges and changes to the interface and the numbers.

## Features
- **Three inductor geometries:**
  - **Rectangular Spiral**: maximum inductance per unit PCB area, no board cutouts, optional flexible ferrite sheet
    (*None / Top / Both Sides*).
  - **Circular Spiral**: lowest DCR and highest Q for a given inductance, smoother current flow, optional ferrite sheet.
  - **Gapped Planar Core (E / ER / PQ)**: highest inductance and closed-flux shielding, using standard planar ferrite
    cores and `Edge.Cuts` slots.
- **Goal-first design:** for spirals, toggle between **Solve Footprint** (*target L + max DCR → smallest footprint*,
  the default) and **Solve Inductance** (*footprint + max DCR → maximum L*). The gapped planar core inductor takes a
  target inductance and max DCR and picks the smallest feasible core, air gap and winding. There are no manual turns or
  trace-width fields: the solver chooses them.
- **Board constraints from the board:** when launched inside the PCB editor, the stackup layer count, copper weight,
  minimum trace width and minimum clearance are read from the open board and shown locked (display only); the copper
  layers in play stay selectable. *Read from Board* reads them again.
- **Pareto trade-off chart:** click any point on the blue Pareto front to load that design. In *Solve Footprint* mode,
  switch between **Footprint vs DCR** and **DCR vs L**; the other views show the top PCB layers and a cross-section.
- **Loss Report:** a separate window for operating conditions: frequency (Hz / kHz / MHz), RMS current and peak /
  ripple current (mA / A / kA), ambient temperature (°C / K). It shows `Rac / Rdc`, `Q`, `Bpk`, `Isat`, the loss
  breakdown (copper DC loss, AC skin and proximity loss, core loss) and the estimated temperature rise `dT`.
- **Output:** **Place on Board** when launched inside the KiCad PCB editor, or **Save .kicad_pcb** when run standalone.
  **Save to Library…** writes the design as a `.kicad_mod` footprint in a `.pretty` library, marked
  `exclude_from_bom`.
- **Interface:** numeric fields commit on Enter (Esc restores the last good value), colours follow the system and KiCad
  theme, controls carry tooltips, and right-click on the preview canvas opens a menu (*Reset Zoom / Pan*, switch view,
  *Copy Design Summary to Clipboard*, *Export View as PNG… / SVG…*, *Export Metrics as CSV…*).

## Install

KiCad 10.0. The package uses only KiCad's bundled Python, wx and `pcbnew`: no pip, no extra steps.

### Option A: Plugin and Content Manager (package from Releases)
1. Download `planar_magnetics_pcm.zip` from the
   [v0.3.0-alpha release](https://github.com/JohnAtMorlock/kicad-pcb-magnetics/releases/tag/v0.3.0-alpha).
2. In KiCad, open *Plugin and Content Manager → Install from File…* and pick the zip, then *Apply Pending Changes*.
3. Restart the PCB editor. The plugin is under *Tools → External Plugins → Planar Inductor Designer*.

### Option B: drop-in folder
Copy the `plugins/` folder from this repository (it contains `__init__.py`, `planar_magnetics_action.py`,
`icon.png` and the bundled `planar_mag/` package) into KiCad's scripting plugins folder as `planar_magnetics/`,
then *Tools → External Plugins → Refresh Plugins*:
- Linux: `~/.local/share/kicad/10.0/scripting/plugins/`
- Windows: `%USERPROFILE%\Documents\KiCad\10.0\scripting\plugins\`
- macOS: `~/Documents/KiCad/10.0/scripting/plugins/`

### Standalone
Needs Python 3.9+ with wxPython, for example KiCad's own Python:

```
python3 launch_gui.py
```

Standalone, the primary action is *Save .kicad_pcb* instead of *Place on Board*.

## Using it

1. **Choose the geometry** on the landing screen (*Rectangular Spiral*, *Circular Spiral* or *Gapped Planar Core*).
   *← Back* returns there.
2. **Enter the design goal.** Press Enter in a field to apply it. For spirals, pick *Solve Footprint* or
   *Solve Inductance* and set the ferrite sheet.
3. **Check the board constraints.** Inside KiCad they come from the open board; standalone, choose the stackup and
   copper thickness and tick the copper layers in play.
4. **Pick a design** by clicking a point on the Pareto front. The result cards show inductance, DCR, footprint, turns
   and the fit / DRC check.
5. **Open Loss Report…** and enter the operating conditions (Enter updates the losses).
6. **Place on Board**, **Save .kicad_pcb**, or **Save to Library…**.

## How the numbers are made
- **Inductance:** Mohan current-sheet and Wheeler spiral formulas, a Neumann filament integral over the drawn path, and
  a gapped-ferrite reluctance model with fringing for planar cores. Ferrite sheets use a slab-image model.
- **AC resistance:** the Dowell closed form and a 1-D layer solution for skin and proximity effect.
- **Core loss:** Steinmetz, with a waveform factor for sine and square-wave excitation.
- **Resistance** is corrected for copper temperature.

Details of the engine are in [`docs/architecture.md`](docs/architecture.md); the optional FastHenry comparison is in
[`docs/fasthenry.md`](docs/fasthenry.md).

## Limitations
- **Alpha, inductors only.** The transformer modules are in the package but are not exposed in this release.
- **Analytic models:** no 3-D field solve by default. An optional external-solver check (FastHenry / FEMM-type) appears
  in the canvas menu only when such a solver is installed.
- **Temperature rise** in the Loss Report is an estimate from the loss and the part size, not a thermal simulation.
- **Tested in KiCad 10 on Linux.** Windows and macOS are not tested in KiCad yet.

## Screenshots

| | |
|---|---|
| ![The Choose Inductor Geometry landing screen with three cards: Rectangular Spiral, Circular Spiral and Gapped Planar Core (E / ER / PQ)](screenshots/gui_chooser.png) | ![The Loss Report window with frequency, RMS current, peak / ripple current and ambient temperature inputs, result cards for Rac / Rdc, Q, Bpk, Isat, total loss and dT, and a loss breakdown bar chart](screenshots/gui_loss_report.png) |
| *Inductor geometry chooser* | *Loss Report: operating conditions, Rac / Rdc, Q, losses and estimated dT* |
| ![The Planar Inductor Designer window for a rectangular spiral showing the Pareto front of footprint versus DCR](screenshots/gui_inductor.png) | |
| *Inductor designer, Solve Footprint, 8-layer board read in* | |

## Development

```
python3 -m pytest -q tests
python3 scripts_build_pcm.py        # syncs plugins/planar_mag from src/planar_mag and builds dist_pcm/planar_magnetics_pcm.zip
```

Layout: `src/planar_mag/` (engine and UI) · `plugins/` (KiCad entry files and bundled package) ·
`scripts_build_pcm.py` (PCM archive) · `examples/` (generated boards and reports) · `tests/` · `docs/` ·
`screenshots/`.

## License
MIT, see [LICENSE](LICENSE). Author JohnAtMorlock.
