# FastHenry cross-check of the analytical air-core solver

`src/planar_mag/fasthenry.py` exports a `Layout` (or a `.kicad_pcb` written by this package) to the MIT FastHenry 3-D magnetoquasistatic PEEC solver,
runs it and returns `{f: (R, L)}`. `examples/run_fasthenry_verify.py` compares the result with the analytical air-core model on the three shipped
inductor boards (`examples/fasthenry_verification.json`, `screenshots/fasthenry_verification.png`).

## Getting the solver

No package exists on Debian/Ubuntu. FastHenry 3.0.1 (FastFieldSolvers' 64-bit fixes of the MIT code, github.com/ediloren/FastHenry2, branch master) builds
with plain `gcc` (no `make` needed):

```
cd FastHenry2/src/fasthenry
CF="-O2 -DFOUR -m64 -w -std=gnu89 -fcommon"
for f in induct gmres savemat_mod readGeom joelself writefastcap SetupMulti calcp SetupComputePsi mulSetup BreakupSeg Precond addgroundplane \
         findpaths fillM cx_ludecomp parse_command_line default_opts Prec_cost hole dist_betw_fils mutual newPrecond deg_mutual barnoldi \
         regurgitate mulGlobal mulDo mulMulti mulLocal mulMats direct uglieralloc capsolve find_nonuni_path read_tree contact; do gcc $CF -c $f.c; done
(cd sparse && for f in spAllocate spBuild spFactor spOutput spSolve spUtils spCompat spFortran; do gcc $CF -c $f.c; done; ar rcs sparse.a sp*.o)
gcc -O2 -m64 -o fasthenry *.o sparse/sparse.a -lm
```

Put the binary on `PATH` or set `FASTHENRY=/path/to/fasthenry`. The tests skip the solver tests when it is missing. Some small problems make this build exit with
status 1 after writing a correct Zc.mat; `run_inp()` treats "Zc.mat written and 'All impedance matrices dumped' printed" as success.

## Model

* Tracks: one bar per segment (width = track width, height = copper thickness, centred on the layer mid-plane), ends snapped within 1e-4 mm, split at T junctions and via centres.
* Vias / pads: vertical bars between the copper layers that touch the via centre, copper section of the plated barrel (25 um): R = rho l / (pi t (d + t)).
* Ports: L_IN / L_OUT clusters shorted on their top-most copper layer. Air core only (mu_r = 1).
* Units: `.units mm` makes `sigma` a conductivity per millimetre: 5.8e7 S/m is written as 58000. Straight-bar calibration: R matches rho L/(w t) to 2e-4 % (10 x 1 x 0.07 mm: 2.46305 mOhm; a bar with 5.8e7 written instead is 1000x too conductive).
* FastHenry honours only the last `.freq` line of a file, so `run()` solves one frequency per run (the mesh is the same each time).
* Cost grows roughly with filaments^2: the 8-layer 25 mm board is 2738 bars; 3x3 (24k filaments) took 11 min per frequency, 2x2 75 s, 1x1 1.6 s.

## Results (copper 20 C, sigma = 5.8e7 S/m, air core)

| board | L_DC FH / analytic (uH) | R_DC FH / analytic (mOhm) | L 1 MHz FH (uH) | R_ac 1 MHz FH / analytic (mOhm) |
|---|---|---|---|---|
| 20 mm Pareto (4 L), design intent | 4.372 / 4.459 (-2.0 %) | 780.8 / 785.1 (-0.6 %) | 4.253 | 1408 / 817 (+72 %) |
| 20 mm Pareto, as built (pad shorts) | 1.090 (-76 %) | 258 | 0.141 | 690 |
| 20 mm inner only (2 L) | 1.188 / 1.194 (-0.5 %) | 534.4 / 538.2 (-0.7 %) | 1.173 | 638 / 539 (+18 %) |
| 25 mm 8 L 2 oz | 14.986 / 13.890 (+7.9 %) | 433.2 / 436.1 (-0.7 %) | 14.069 | 2402 / 1810 (+33 %) |

Mesh convergence (1 MHz, R_ac in mOhm): inner-only 1x1 567, 3x3 638, 5x3 644; Pareto 1x1 866, 3x3 1408, 5x3 1434; 8-layer 1x1 1180, 2x2 2116, 3x2 2396, 3x3 2402.
The 8-layer sweep uses 2x2 meshes away from 1 MHz (cost); 2x2 is 12 % low on R_ac at 1 MHz, so its 300 kHz and 2 MHz R values are lower bounds in practice.

Why the analytical model differs: DC resistance agrees to 0.6-0.7 % (analytical track length slightly long; via barrels match on the 4-layer boards, analytical via
resistance is 0.64 mOhm against 0.42 mOhm solved on the 8-layer board because it counts the full board thickness per link while current only flows between the connected layers).
L_DC: -0.5 % / -2 % on the circular coils (equal-area circle filaments) but +7.9 % on the 25 mm square coil (the rectangular-to-circle shape factor, plus stubs and via meshes that the filament sum leaves out).
R_ac: Dowell is one-dimensional (infinitely wide layers, field parallel to the layers). A spiral also sees the axial field of the neighbouring turns and layers, which pushes current to track
edges; the 3-D solver sees that, Dowell does not: R_ac/R_dc at 1 MHz is 1.19 (FH) vs 1.00 (Dowell) on the thin inner-layer coil, 1.80 vs 1.04 on the 4-layer coil, 5.5 vs 4.2 on the 8-layer 2 oz coil.
FastHenry also shows L falling with frequency (flux expelled from the copper): -1.2 %, -2.7 %, -6.1 % from DC to 1 MHz (inner-only, Pareto, 8-layer), which the analytical L(f) = constant cannot.
Ferrite sheets (the Pareto "top" / "both" modes) are not modelled by FastHenry: a magnetic solver (FEMM, Elmer, ...) is needed for the sheet boost.

## Found on the way

The shipped 20 mm Pareto board has four copper / via-pad overlaps (stub ends at the coil start overlap the pads of the neighbouring inner via cluster on every layer). They share one net, so KiCad DRC passes, but electrically they short the clusters: solved as built, L drops to 1.09 uH (-76 %) at DC and 0.14 uH at 1 MHz.
`plan_coil()` now rejects these designs (stub clearance check), so the two 20 mm boards should be regenerated. `fasthenry.build_model()` reports such overlaps in `warnings`; `short_overlaps=True` models them.
