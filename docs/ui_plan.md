# UI plan for the planar magnetics dialogs

Status: **plan only** - no dialog code is written yet. The engine and the board writer exist and are tested (see the roadmap).
Every rule in the current-density plugin's `docs/ui_study.md` is mapped to a concrete decision below, so the dialogs can be built to pass the same audit.

## The three windows

| Window | Opens from | Purpose |
|---|---|---|
| *Spiral & winding* | PCB editor toolbar / Tools menu | Tool 1: choose shape, layers, turns, width, pitch, core; preview; place winding |
| *Transformer builder* | same menu | Tool 2: core, layer sequence, turns, clearances; preview with isolation and window-fit status |
| *Magnetics analyzer* | same menu, or button in the two above | Tool 3: operating point, F_R(f) plot, loss breakdown, C / SRF, report export |

All three share one layout: **left** inputs in tabs (*Core & stackup*, *Winding*, *Operating point*), **right** the view (geometry preview or plot) with the display controls and the results text,
**bottom** status line, progress and the *Place on board* button group.

## Rule-by-rule mapping to `ui_study.md`

### Part 1 - established practices

| Rule from the study | Decision for these dialogs |
|---|---|
| Nielsen 1 - visibility of system status | One status line under the inputs: `solving...`, `3 findings`, `window fit OK`; the window-fit, clearance and isolation verdicts have their own row with text plus a symbol (checkmark / cross), not colour alone |
| Nielsen 2 - match the real world | Labels use the designer's words and units (turns, mm, um, oz, A rms, kHz, mT, nH); core names as printed on datasheets (E22/6/16) |
| Nielsen 3 - user control and freedom | Undo / Redo for every edit; Esc closes; *Cancel* stops a long sweep; nothing touches the board until *Place on board* |
| Nielsen 4 - consistency and standards | Enter = commit, Tab = next; same widget behaviour in all three windows; same word for same thing (*pitch* is always centre-to-centre) |
| Nielsen 5 - error prevention | Fields are constrained to the allowed range; a layer sequence is chosen from a list, not typed; *Place on board* is disabled while a hard finding (clearance, slot, window fit) exists |
| Nielsen 6 - recognition over recall | Units shown in each label; dropdowns for shape, core, ferrite, sequence; presets (e.g. *1 MHz GaN, E22*) |
| Nielsen 7 - flexibility and efficiency | Keyboard-only flow, F5 = update, sensible defaults for the common case; expert fields behind a fold |
| Nielsen 8 - minimalism | Shape-specific fields appear only for that shape; advanced clearance and via fields are folded |
| Nielsen 9 - error recovery | Plain messages that say what to change: "Primary turns need 6.8 mm, window offers 4.7 mm - reduce turns or pitch" |
| Nielsen 10 - help | *Help* opens a short task-oriented page; every group has a tooltip |
| Keyboard flow and tab order | Reading order top-to-bottom, left-to-right; Enter in a field commits and advances; Enter on a button presses it; visible focus ring |
| Undo/redo | One undo step per user edit, including side effects (changing the core re-clamps the turns: one step) |
| Sensible defaults | Defaults are the common case (E22/6/16, 3F46, 1 oz...) and **visible**, not hidden |
| Progressive disclosure | Common path first (core, turns, width, pitch, f); *Advanced* fold for via sizes, slot tolerance, copper temperature, harmonic count |
| Inline validation | Validate on commit, next to the field: a red line under it with the reason and the allowed range; the typed text is never discarded |
| Consistent units and labels | Unit inside the label (`Track width [mm]`), one unit per quantity everywhere (copper in um with an oz helper, frequency in kHz) |
| Status and progress | Sweeps show a gauge and *Cancel*; short confirmations go to the status line, not modal dialogs |
| Accessibility | Contrast >= 4.5:1, visible focus, labels bound to fields, no colour-only information (verdicts carry text and symbols) |
| Theming | Dialog colours come from `wx.SystemSettings` (light and dark) - nothing fixed; plots use the KiCad board theme colours when a user theme file can be read, else the system palette |
| Layout grids and alignment | Label - field - unit grid, equal-width buttons per row, consistent spacing |
| Discoverability and tooltips | Every control has a tooltip, two short lines, under 150 characters, including the shortcut; tooltips never cover the control |
| Error prevention and expert speed | Add core -> turns -> width -> *Update* -> *Place*: five steps, all reachable from the keyboard |

### Part 2/3 - concrete fixes to build in from day one

| Item in the study | Decision |
|---|---|
| Enter-to-commit numeric fields (moves to the next field, wraps, switches tab) | All numeric fields commit on Enter and on leaving the field; invalid input is not committed, the field turns red |
| Inline error text under an invalid field | Built in (one hidden line under each field row) |
| Lock cue instead of silent locks | A value the user typed and the tool must not change (e.g. a fixed turn count in auto-pitch mode) shows a visible lock line and an Alt+L release |
| Native list header / gauge colours on GTK | Use owner-drawn or plain wx controls where the native ones ignore the palette; record the GTK rough edge in the docs if it cannot be fixed |
| Editable column in a list | The layer table is editable in place (sequence, turns, width per layer) from the first version |
| Units in labels + grid alignment | Same grid as the study's *Copper & material* block |
| Shorten tooltips | Under 150 characters, two lines |
| Clipped spin arrows | Spin controls at least 100 px wide; check boxes in a 2 x 2 grid |
| Pad picking in the PCB editor | Not planned for this plugin; it needs no pad picking (the winding is placed at a point) |
| Interruptible solve | The F_R sweep is chunked per frequency so *Cancel* really cancels |
| PDF report | HTML first, PDF export from the same view in phase 3 |
| Grouped export buttons + shortcut list | Export is three groups: *Images and reports*, *Data and analysis*, *On the PCB*; a *Shortcuts* button lists the keys |
| Follow KiCad themes | Read the user colour theme JSON when present; built-in themes cannot be read, fall back to the system palette (same limitation as the study's section 4) |
| Context menus at the click position | Right-click in the preview and in the layer table: *Add layer*, *Remove*, *Move up / down*, *Duplicate*, *Set as primary / secondary*, *Copy value*; the position comes from the mouse event |
| Landing page | Each window always opens on its first tab; saved setups do not restore a tab |

### Exports match the view

One `ViewState` object is built from the viewer controls and read by every export: view type (geometry / F_R plot / loss bars), layer, linear / log scale,
palette, and the overlay toggles (vias, slots, core outline, dimension labels). The preview, *PNG*, *HTML report*, *PDF*, *CSV of the plot data*
and the board overlay all take their settings from it. *Light print background* changes only background, text and grid colours, never the palette or scale.

### Right-click menus (where possible)

| Where | Menu |
|---|---|
| Layer table | Add layer above / below, Duplicate, Remove, Move up / down, Set winding P / S, Copy row |
| Preview | Zoom to fit, Show / hide slots, Show / hide vias, Copy dimension, Export this view |
| Result text | Copy, Copy as CSV |
| Plot | Zoom to 1 MHz, Add marker at f, Save plot data |

### Theming details

* Palette function equivalent to `theme.system_palette` in the study: background, panel, field, text, muted, accent, status and invalid-field colours derived from `wx.SystemSettings` for light and dark.
* Layer colours in the preview: KiCad board theme copper colours when a user theme file is readable, else a fixed colour-blind-safe set (red, amber, teal, blue) that is also distinguished by layer name in the title.
* A *KiCad colours* check box in the display group switches the theme off.

## The inductor designer window (circular / rectangular, air or ferrite-sheet backing)

Window 1 gets a second mode, *Inductor designer*, built on `inductor_pareto.py`. Same layout rules as above; the additions:

| Element | Decision | Rule it serves |
|---|---|---|
| *Area* group | shape choice (circular D / rectangular W x H) in mm, Enter-to-commit fields, a preview outline that moves with the fields | Enter-to-commit, consistent units, immediate feedback |
| *Layers* group | one check box per copper layer read from the board stackup (name, thickness, depth); a *Read from board* button re-reads the stackup and the DFM rules; layers that the board does not have are not shown; unchecked outer layers get via-cluster keepouts, said in a tooltip | system and KiCad colours (layer swatch = board theme colour), tooltips |
| *Rules* group | min trace / space / via drill / pad / annular ring / dT, filled from the board (`board_reader.read_board`), source line under it ("read from x.kicad_pro" or "JLCPCB defaults (nominal)"); editable | state what was assumed |
| *Backing* group | air / top / bottom / both radio buttons, sheet mu_r, thickness, B_sat, adhesive thickness; the *saturation* line under the results shows the sheet's I_sat and which limit wins | grouped controls, consistent units |
| *Pareto* tab | interactive DCR (mOhm) vs inductance (uH) scatter, all designs grey, the non-dominated front highlighted per backing mode; a second sub-tab *Max current* shows the I_max(L) envelope with the limiting factor marked; DC / AC and k = 1, 2, 4 coils toggles are in one button group | exports match the view, grouped buttons |
| Selecting a point | click or arrow keys select a design, the layout view and the numbers table update; double-click or *Place* writes the group to the board | keyboard parity |
| Right-click on the plot | *Copy design parameters*, *Export CSV of the front (as shown)*, *Zoom to front*, *Hide this mode*, *Place this design* | right-click menus |
| *Place on board* | `kicad_gen.add_inductor_to_board`: one `PCB_GROUP` named `PLANAR_IND_<name>` with tracks, vias, anchor footprint and keepouts; the design metadata is saved in `<board>.planar_meta.json` under that group name | exports match the view |
| *Select-group -> reopen report* | in the board the user selects the group (or any item in it); the toolbar button *Open design report* calls `selected_design_groups` and reopens the designer with `read_design_meta` (parameters, results, approximations, stackup and DFM source); the same button on a board without a sidecar says so | one-click reopen, no hidden state |
| Tips page | a *Tips* button opens `docs/tips_guide.md` rendered in the same window: 1 big coil vs k coils, circular vs rectangular, core windows, wide turns, stacked spirals, toroids, solenoids, figure-8, transposed windings, interleaving, ferrite sheets | tooltips + help |

Status line text for a design that is not feasible says which constraint failed (area for the via ring, hole too small for the inner clusters, spacing below the board rule), not just "invalid".

## Phased build roadmap

| Phase | Content | State |
|---|---|---|
| 0 | Engine: cores, physics, geometry, validators, analysis; real `.kicad_pcb` writer with KiCad DRC; tests; demo image | **done** (this repository) |
| 1 | *Magnetics analyzer* dialog: operating point, F_R(f) plot, loss breakdown, report export; ViewState; theming | planned |
| 2 | *Spiral & winding* dialog: preview, Enter-to-commit fields, context menus, undo/redo, placement as a footprint or group at the cursor | planned |
| 3 | *Transformer builder* dialog: sequence list, N-turn secondaries, parallel / series layer options, isolation presets, PCM packaging | planned |
| 2b | *Inductor designer* mode (engine **done**: `inductor_pareto.py`, `ferrite_sheet.py`, group + sidecar writer in `kicad_gen.py`; dialog planned) | engine done, dialog planned |
| 4 | Footprint output with a 2-pin coil symbol, custom core library files, measured Steinmetz fits, FEM cross-check scripts | idea |
