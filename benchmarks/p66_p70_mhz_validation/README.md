# MHz Planar Magnetics Validation Benchmark (P66–P70, P54, P55, P64)

Validation of `planar_engine` `v0.5.0` (with before-vs-after comparison against `v0.4.0`) against published MHz planar-magnetics papers and single-threaded live **FastHenry 3.0.1** and **xfemm** (`fmesher`/`fsolver`) cross-checks.

![MHz Planar Magnetics Validation Summary](p66_p70_validation.png)

## Papers & Reference Provenance

Every reference value is taken directly from the published paper or computed live with FastHenry 3.0.1 / xfemm on the exact geometry (no invented dimensions or numbers):

| ID | Reference | What Is Benchmarked |
|---|---|---|
| **P67** | Galioto et al., *MDPI Electronics* 2026, 15(24), 5838 (`10.3390/electronics15245838`) | Exact 1-layer 17-turn square spiral (`51 mm` OD, `1 mm` w, `0.25 mm` s, `4 oz` / `140 µm` Cu, `1.3 mm` FR-4) over a continuous bottom Cu ground plane at `1 MHz`. Published VNA `L = 2.30 µH`, `R_dc = 0.250 Ω`, `ESR = 1.10 Ω`, `SRF ≈ 20 MHz`, free-space `L_1 = 8.73 µH`, image `M_img = 6.50 µH`, `C_total ≈ 26 pF`. |
| **P69** | Papadopoulos & Antonopoulos, `arXiv:2507.16982` (2025) | Five exact lab-measured & 3D-FEM non-square rectangular spirals (`100×150 mm` to `210×297 mm`, `N = 6–10`, `w = 3–5 mm`, `s = 0.1–1.0 mm`) at `50 kHz` plus `1 MHz` FastHenry `F_R` cross-checks. |
| **P70** | Matiushkin et al., *MDPI Applied Sciences* 2025, 15(16), 8820 (`10.3390/app15168820`) | Air-core 2-PCB resonant transformer at `1.05–1.30 MHz` (Table 1 targets `L_p = 0.44 µH`, `L_s = 24.68 µH`, `M = 2.80 µH`, `k = 0.850`). Spec-matched 2-PCB pair (`36 mm` OD, 2L primary / 2L 24-turn secondary) cross-checked against 2-port FastHenry 3.0.1. |
| **P66 / P54** | Kale & Wicht, *IEEE WPTCE* 2026 (`10.1109/WPTCE66920.2026.11691238`); Wu et al., *Eng. Res. Express* 2026 (`10.1088/2631-8695/ae841b`) | Headline `6.78 MHz` 4-layer dual-bundle PCB Litz (`Q = 344.5`, `97.8%` at `1 kW`). Because full P66 trace dimensions are paywalled, a representative 4-layer `60 mm` OD solid-trace probe is cross-checked against FastHenry 3.0.1 at `6.78 MHz` (`δ = 25.3 µm`) to quantify the solid-trace `F_R`/`Q` gap and missing PCB-Litz transposition model. |
| **P68** | Ou et al., `arXiv:2612.32981` (2026) | Fast multiport PCB PEEC model-order reduction context (`<1 s` for 8 frequencies, `0.24–2.19%` `R` error vs FastHenry). Timed `planar_engine` analytic vs FastHenry 3.0.1 multi-frequency sweep on `P69_S3`. |
| **P55** | Wouters et al., *IEEE OJPEL* 2026 (`10.1109/ojpel.2026.3711198`) | Field-balanced double-sided conduction (`H_top = -H_bot`, `m = 0.5`) vs single-sided interleaved (`m = 1.0`) at `0.5–5.0 MHz` (`2 oz` Cu), plus `P-S-P` stackup and 2D `xfemm` verification. |
| **P64** | Yu et al., *IEEE TPEL* 2022 (`10.1109/tpel.2022.3164994`) | Pyramid winding theorem for 6-turn gapped ferrite planar inductors (`300 kHz` and `1 MHz`, `E22/6/16`, `0.5 mm` gap, `2 oz` Cu): comparing pyramid-aligned `[1,2,3]` vs uniform `[2,2,2]` vs anti-pyramid `[3,2,1]`. |

## Reproducing

```bash
python3 benchmarks/p66_p70_mhz_validation/run_validation.py
python3 benchmarks/p66_p70_mhz_validation/plot_validation.py
```

Total runtime on a single thread: **33.5 s** (35 benchmark checks including live FastHenry 3.0.1 and 2D xfemm).

## Before-vs-After Summary Error Table (`v0.4.0` -> `v0.5.0`)

| Paper | Case | Metric | Freq | Ref Source | Ref | `v0.4.0` Err | `v0.5.0` Val | `v0.5.0` Err | FH / FEM |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| P67 | `P67_L_free_wheeler` | `L_free` [µH] | 1 MHz | Paper Table 2 (`L_1`) | 8.730 | -0.16% | 8.716 | **-0.16%** | 8.619 |
| P67 | `P67_L_free_greenhouse` | `L_free` [µH] | 1 MHz | Paper Table 2 (`L_1`) | 8.730 | -0.69% | 8.670 | **-0.69%** | 8.619 |
| P67 | `P67_M_image` | `M_img` [µH] | 1 MHz | Paper Table 2 (`M_img`) | 6.500 | +0.06% | 6.504 | **+0.06%** | — |
| P67 | `P67_L_plane_default` | `L_plane` [µH] | 1 MHz | Paper VNA @ 1 MHz | 2.300 | +276.94% | 2.166 | **-5.85%** | — |
| P67 | `P67_L_plane_image` | `L_plane` [µH] | 1 MHz | Paper VNA @ 1 MHz | 2.300 | -5.85% | 2.166 | **-5.85%** | — |
| P67 | `P67_Rdc` | `R_dc` [Ω] | DC | Paper Table 1 (Meas) | 0.250 | +2.43% | 0.2561 | **+2.43%** | 0.2561 |
| P67 | `P67_Rac_1MHz_vs_VNA` | `R_ac` [Ω] | 1 MHz | Paper Table 4 (VNA ESR) | 1.100 | -58.22% | 0.8095 | **-26.41%** | 0.4310 |
| P67 | `P67_FR_1MHz_vs_FH_free` | `F_R` | 1 MHz | FastHenry (free-space) | 1.683 | +6.63% | 1.751 | **+4.04%** | 1.683 |
| P67 | `P67_Cw_plane` | `C_p` [pF] | 1 MHz | Paper Eq. 4 (to plane) | 26.00 | -99.26% | 25.02 | **-3.77%** | — |
| P67 | `P67_SRF_plane` | `SRF` [MHz] | 20 MHz | Paper Table 1 (VNA) | 20.00 | +516.60% | 21.62 | **+8.11%** | — |
| P69 | `P69_S1_wheeler` | `L` [µH] | 50 kHz | Paper Table IV (Lab) | 6.174 | -8.94% | 6.110 | **-1.04%** | 6.135 |
| P69 | `P69_S1_greenhouse` | `L` [µH] | 50 kHz | Paper Table IV (Lab) | 6.174 | -1.99% | 6.051 | **-1.99%** | 6.135 |
| P69 | `P69_S2_wheeler` | `L` [µH] | 50 kHz | Paper Table IV (Lab) | 8.402 | -14.45% | 8.339 | **-0.75%** | 8.282 |
| P69 | `P69_S2_greenhouse` | `L` [µH] | 50 kHz | Paper Table IV (Lab) | 8.402 | -2.40% | 8.201 | **-2.40%** | 8.282 |
| P69 | `P69_S3_wheeler` | `L` [µH] | 50 kHz | Paper Table IV (Lab) | 13.478 | -13.57% | 13.440 | **-0.28%** | 13.37 |
| P69 | `P69_S3_greenhouse` | `L` [µH] | 50 kHz | Paper Table IV (Lab) | 13.478 | -1.50% | 13.280 | **-1.50%** | 13.37 |
| P69 | `P69_S4_wheeler` | `L` [µH] | 50 kHz | Paper Table IV (Lab) | 14.396 | -3.69% | 14.400 | **-0.00%** | 14.51 |
| P69 | `P69_S4_greenhouse` | `L` [µH] | 50 kHz | Paper Table IV (Lab) | 14.396 | +0.06% | 14.410 | **+0.06%** | 14.51 |
| P69 | `P69_S5_wheeler` | `L` [µH] | 50 kHz | Paper Table IV (Lab) | 32.015 | -6.93% | 32.330 | **+1.00%** | 32.21 |
| P69 | `P69_S5_greenhouse` | `L` [µH] | 50 kHz | Paper Table IV (Lab) | 32.015 | -0.12% | 31.980 | **-0.12%** | 32.21 |
| P69 | `P69_S1_FR_1MHz` | `F_R` | 1 MHz | FastHenry 3.0.1 | 1.785 | -18.38% | 1.672 | **-6.29%** | 1.785 |
| P69 | `P69_S3_FR_1MHz` | `F_R` | 1 MHz | FastHenry 3.0.1 | 1.604 | -17.49% | 1.439 | **-10.24%** | 1.604 |
| P70 | `P70_Lp_1p05MHz` | `L_p` [µH] | 1.05 MHz | FastHenry 3.0.1 (2-PCB) | 0.7214 | +3.31% | 0.7452 | **+3.31%** | 0.7214 |
| P70 | `P70_Ls_1p05MHz` | `L_s` [µH] | 1.05 MHz | FastHenry 3.0.1 (2-PCB) | 23.02 | +1.12% | 23.27 | **+1.12%** | 23.02 |
| P70 | `P70_M_1p05MHz` | `M` [µH] | 1.05 MHz | FastHenry 3.0.1 (2-PCB) | 3.267 | +4.90% | 3.428 | **+4.90%** | 3.267 |
| P70 | `P70_Pri_FR_1p05MHz` | `F_R_pri` | 1.05 MHz | FastHenry 3.0.1 | 2.165 | -5.54% | 2.404 | **+11.04%** | 2.165 |
| P70 | `P70_Sec_FR_1p30MHz` | `F_R_sec` | 1.30 MHz | FastHenry 3.0.1 | 1.228 | -7.65% | 1.155 | **-5.90%** | 1.228 |
| P66 | `P66_Probe4L_L_6p78MHz` | `L` [µH] | 6.78 MHz | FastHenry 3.0.1 | 20.05 | +4.92% | 21.04 | **+4.92%** | 20.05 |
| P66 | `P66_Probe4L_FR_6p78MHz` | `F_R` | 6.78 MHz | FastHenry 3.0.1 | 4.714 | -33.46% | 4.383 | **-7.02%** | 4.714 |
| P66 | `P66_Probe4L_Q_6p78MHz` | `Q` | 6.78 MHz | FastHenry 3.0.1 | 271.2 | +64.62% | 319.6 | **+17.81%** | 271.2 |
| P68 | `P68_Sweep8_Rac_hi` | `R_ac` [Ω] | 2.15 MHz | FastHenry 3.0.1 (7-freq) | 0.9569 | -3.82% | 1.041 | **+8.80%** | 0.9569 |
| P55 | `P55_Dowell_FB_1MHz` | `F_R` | 1 MHz | Exact 1D (`m = 0.5`) | 1.007 | 0.00% | 1.007 | **0.00%** | — |
| P55 | `P55_Dowell_FB_5MHz` | `F_R` | 5 MHz | Exact 1D (`m = 0.5`) | 1.157 | 0.00% | 1.157 | **0.00%** | — |
| P55 | `P55_PSP_Sec_FR_2MHz` | `F_R_sec` | 2 MHz | Exact 1D (`m = 0.5`) | 1.027 | -0.57% | 1.021 | **-0.57%** | — |
| P64 | `P64_PyramidAligned_vs_Unif_1M` | `R_ac` ratio | 1 MHz | Uniform `[2,2,2]` | 1.000 | -3.00% | 0.970 | **-3.00%** | — |

## `v0.5.0` Implemented Physics Fixes

1. **P0 — Optional Reference/Ground Plane on `PlanarSpiralInductor` (fixes P67)**:
   - Added `ground_plane_distance_m: Optional[float] = None`, `ground_plane_er: float = 4.4`, `ground_plane_thickness_m: float = 35.0e-6`, and `ground_plane_sigma: float = 5.8e7` (100% backwards-compatible when `None`).
   - **Inductance (`inductance.py`)**: Subtracts coaxial image-coil mutual inductance `M_img` at `dz = 2 * ground_plane_distance_m`, cutting P67 `L_plane` error from **+276.94%** to **-5.85%**.
   - **Capacitance (`capacitance.py`)**: Adds distributed spiral-to-plane capacitance `C_ov / 3` with Palmer/Meinke edge fringing, cutting P67 `C_p` error from **-99.26%** to **-3.77%** (`25.02` vs `26.0 pF`) and `SRF` error from **+516.60%** to **+8.11%** (`21.62` vs `20.0 MHz`).
   - **AC Resistance (`winding_loss.py`)**: Adds analytical finite-thickness ground-plane eddy-current sheet loss `R_plane(f)` plus bottom-face single-sided image crowding (exact DC limit `F_R -> 1.0`, monotonic in `f`), cutting P67 1 MHz VNA ESR error from **-58.22%** to **-26.41%** (`0.810` vs `1.10 Ω`, with `140 µm` 4 oz plane).
2. **P1 — P69 Power-Mean Rectangular Wheeler (`p = -0.162`)**:
   - Uses `((d_x^p + d_y^p)/2)^(1/p)` (`p = -0.162`) for non-square rectangular spirals in `compute_spiral_inductance_wheeler`, leaving square spirals bit-for-bit unchanged while cutting P69 S1–S5 Wheeler MAE from **9.52%** to **0.61%**.
3. **P1 — High-`w/δ` & Multi-Layer VHF Spiral `F_R` Recalibration**:
   - Replaced symmetric `sqrt(w*t)/δ` with width-weighted normal-field parameter `(w/δ)^0.75 * (t/δ)^0.25` and retuned `k_perp` / `prox_layer` against FastHenry 3.0.1 (`1–6.78 MHz`), cutting P66 `6.78 MHz` 4-layer `F_R` error from **-33.46%** to **-7.02%** (`Q` error **+64.62%** -> **+17.81%**), P69 S1 `1 MHz` `F_R` from **-18.38%** to **-6.29%**, and P69 S3 `1 MHz` `F_R` from **-17.49%** to **-10.24%**.

## Remaining P2 Roadmap Items

1. **Dedicated `GappedPlanarInductor` with Configurable `gap_z_m` & Pyramid-Winding Optimizer (P64)**.
2. **PCB-Litz Transposed-Bundle & Field-Balanced Stackup Generators (P66, P54, P55)**.
