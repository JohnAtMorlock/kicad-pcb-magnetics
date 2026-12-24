# JLCPCB 8-Layer 2 oz Planar Spiral Benchmark (Analytical vs FastHenry 3.0.1)

This benchmark validates the analytical multi-layer planar spiral solver against full 3D PEEC magnetoquasistatic solutions from **FastHenry 3.0.1** across **16 realistic 8-layer, 2 oz (70 µm) JLCPCB coils** spanning rectangular and circular geometries, 12.5 mm to 100 mm footprints, and both high-inductance (`maxL`, fine 0.20 mm traces) and low-DCR (`lowDCR`, wide 0.80 mm traces) variants.

![JLCPCB 8-layer 2 oz planar spirals: analytical solver vs FastHenry 3.0.1](benchmark_summary.png)

## Test Conditions

- **Stackup:** JLCPCB 8-layer, 2 oz copper on all 8 layers (70.0 µm per layer; dielectric gaps 180 / 120 / 260 / 120 / 260 / 120 / 180 µm, total board thickness ~1.6 mm), 25 µm via barrel plating.
- **Copper standard:** IEC 60028 100% IACS at `T_cu = 20 °C` on both sides: `rho_20 = 1.7241e-8 Ohm·m` (`sigma_20 = 5.8e7 S/m`), `alpha = 0.00393 /°C`, `1 oz = 35.0 µm`.
- **Reference solver:** FastHenry 3.0.1 with adaptive filament discretization (`nwinc × nhinc`) at DC / 1 kHz, 100 kHz, 1 MHz, and 5 MHz. Three large high-turn circular cases (50 mm `maxL`, 100 mm `maxL`, 100 mm `lowDCR`) exceeded the AC filament cap and are reported at DC/1 kHz only (`—` in AC columns).

## 16-Case Results Table

| Case | Shape | Size (mm) | N/layer | w / s (mm) | L_pred (µH) | L_FH (µH) | L err | R_dc+via err | R_ac 100 kHz err | R_ac 1 MHz err | R_ac 5 MHz err |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `rect 12.5 mm maxL` | rect | 12.5 | 11 | 0.2 / 0.2 | 59.34 | 58.26 | +1.84% | -0.65% | +0.26% | +55.27% | +503.85% |
| `rect 12.5 mm lowDCR` | rect | 12.5 | 4 | 0.782 / 0.2 | 8.25 | 8.30 | -0.65% | -3.28% | -21.38% | +58.12% | +981.22% |
| `rect 25 mm maxL` | rect | 25 | 27 | 0.2 / 0.2 | 576.86 | 571.26 | +0.98% | -0.14% | +0.24% | +27.46% | +336.10% |
| `rect 25 mm lowDCR` | rect | 25 | 9 | 0.76 / 0.2 | 87.71 | 87.95 | -0.27% | -1.07% | -31.49% | -0.48% | +535.71% |
| `rect 50 mm maxL` | rect | 50 | 58 | 0.2 / 0.2 | 4904.7 | 4878.1 | +0.55% | -0.04% | -0.18% | +6.96% | +284.16% |
| `rect 50 mm lowDCR` | rect | 50 | 19 | 0.775 / 0.2 | 762.69 | 763.36 | -0.09% | -0.41% | -40.01% | -30.28% | +337.35% |
| `rect 100 mm maxL` | rect | 100 | 118 | 0.2 / 0.2 | 40333.1 | 40197.3 | +0.34% | -0.01% | -0.17% | +7.99% | +320.35% |
| `rect 100 mm lowDCR` | rect | 100 | 46 | 0.802 / 0.2 | 6418.8 | 6414.5 | +0.07% | -0.07% | -47.21% | -46.97% | +483.12% |
| `circle 12.5 mm maxL` | circle | 12.5 | 10 | 0.2 / 0.24 | 43.43 | 43.04 | +0.89% | -0.80% | +0.10% | +63.55% | +778.02% |
| `circle 12.5 mm lowDCR` | circle | 12.5 | 4 | 0.87 / 0.24 | 6.93 | 6.98 | -0.79% | -4.23% | -28.55% | +31.52% | +776.81% |
| `circle 25 mm maxL` | circle | 25 | 24 | 0.2 / 0.24 | 412.94 | 410.87 | +0.50% | -0.20% | +0.62% | +35.31% | +520.02% |
| `circle 25 mm lowDCR` | circle | 25 | 10 | 0.851 / 0.24 | 70.92 | 71.29 | -0.51% | -0.89% | -35.14% | -11.10% | +898.58% |
| `circle 50 mm maxL` | circle | 50 | 53 | 0.2 / 0.24 | 3479.8 | 3459.0 | +0.60% | +0.08% | — | — | — |
| `circle 50 mm lowDCR` | circle | 50 | 19 | 0.81 / 0.24 | 596.26 | 597.91 | -0.28% | -0.46% | -38.32% | -34.22% | +627.98% |
| `circle 100 mm maxL` | circle | 100 | 106 | 0.2 / 0.24 | 28255.2 | 27155.7 | +4.05% | +0.51% | — | — | — |
| `circle 100 mm lowDCR` | circle | 100 | 41 | 0.827 / 0.24 | 4816.8 | 4812.2 | +0.10% | -0.02% | — | — | — |

## Summary Statistics

| Metric | n | Mean \|err\| | Median \|err\| | Max \|err\| | Mean signed |
|---|---:|---:|---:|---:|---:|
| Inductance `L` (1 kHz) | 16 | 0.78% | 0.53% | 4.05% | +0.46% |
| `R_dc` (traces only) | 16 | 0.88% | 0.46% | 4.70% | -0.80% |
| `R_dc` (+ via barrels) | 16 | 0.80% | 0.44% | 4.23% | -0.73% |
| `R_ac` @ 100 kHz | 13 | 18.74% | 21.38% | 47.21% | -18.56% |
| `R_ac` @ 1 MHz | 13 | 31.48% | 31.52% | 63.55% | +12.55% |
| `R_ac` @ 5 MHz | 13 | 567.94% | 520.02% | 981.22% | +567.94% |

## Key Takeaways

1. **Inductance (`L`) parity is tight across 4 decades (7 µH to 39 mH):** 15 of 16 cases match FastHenry within **-0.79% to +1.84%** (median |err| **0.53%**). The single outlier (`circle 100 mm maxL`, +4.05%) reflects polygonal chord discretization at the DC filament cap for 106 turns/layer × 8 layers.
2. **DC resistance (`R_dc` + via barrels) matches to ~1% on 25–100 mm coils:** Across all 12 coils from 25 mm to 100 mm, analytical `R_dc` including plated via barrels stays within **-1.07% to +0.51%** of FastHenry. The two 12.5 mm `lowDCR` coils (-3.28% rect, -4.23% circ) have very short total trace length where corner/pad current spreading and via-transition geometry contribute ~3–4%.
3. **100 kHz AC resistance shows 2D lateral proximity underprediction on wide traces:** At 100 kHz (`delta ≈ 209 µm > h = 70 µm`), the 1D analytical model underpredicts `R_ac` by 20–47% on wide 0.80 mm `lowDCR` traces because lateral edge crowding between adjacent coplanar turns is a 2D effect that 1D vertical Dowell ignores.
4. **5 MHz AC resistance exhibits classic 1D Dowell blowup:** At 5 MHz (`delta ≈ 29.6 µm`, `h/delta ≈ 2.4`, `m = 8` stacked layers), the uncalibrated 1D infinite-sheet Dowell formula overpredicts `R_ac` by **+316% to +981%** (median +520%). For multi-MHz air-core planar coils, use the 3D PEEC / FastHenry verifier (or the built-in pure-Python PEEC solver in `planar_engine`) rather than relying on raw 1D Dowell.

## Reproducing

```bash
python3 run_benchmark.py          # requires FastHenry 3.0.1 on PATH (or --fasthenry /path/to/fasthenry)
```

Outputs: `results.csv`, `results.json`, `cases.json`, and `benchmark_summary.png`. Raw FastHenry intermediate runs (`fh_runs/`) are gitignored.
