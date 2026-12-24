#!/usr/bin/env python3
"""Generate summary validation figure p66_p70_validation.png from results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
DATA = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)
    fig.patch.set_facecolor("white")

    # ---- Panel A: P69 Rectangular Planar Winding Inductance (5 measured prototypes) ----
    ax = axes[0, 0]
    p69 = DATA["p69"]
    labels = [f"{r['sample']}\n({int(r['d1_mm'])}x{int(r['d2_mm'])})" for r in p69]
    x = np.arange(len(labels))
    w = 0.22
    err_wh = [100.0 * (r["l_wheeler_uh"] - r["l_lab_uh"]) / r["l_lab_uh"] for r in p69]
    err_gh = [100.0 * (r["l_greenhouse_uh"] - r["l_lab_uh"]) / r["l_lab_uh"] for r in p69]
    err_pm = [100.0 * (r["l_pnorm_uh"] - r["l_lab_uh"]) / r["l_lab_uh"] for r in p69]
    err_fh = [100.0 * (r["l_fh_50k_uh"] - r["l_lab_uh"]) / r["l_lab_uh"] for r in p69]

    ax.bar(x - 1.5 * w, err_wh, w, label="planar_engine Wheeler", color="#d95f02")
    ax.bar(x - 0.5 * w, err_gh, w, label="planar_engine Greenhouse", color="#1b9e77")
    ax.bar(x + 0.5 * w, err_pm, w, label="P69 p-norm Wheeler (p=-0.162)", color="#7570b3")
    ax.bar(x + 1.5 * w, err_fh, w, label="FastHenry 3.0.1 (50 kHz)", color="#386cb0")
    ax.axhline(0, color="black", lw=0.9)
    ax.axhspan(-2.5, 2.5, color="#1b9e77", alpha=0.08)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Relative Error vs Lab Measured L [%]")
    ax.set_title("A. P69 (arXiv:2507.16982): Non-Square Rectangular Spirals")
    ax.set_ylim(-6, 5)
    ax.legend(fontsize=8, loc="lower right", frameon=True)

    # ---- Panel B: P67 Coreless 1 MHz GaN Spiral Over Copper Ground Plane ----
    ax = axes[0, 1]
    p67 = DATA["p67"]
    cats = ["L_free\n(uH)", "M_img\n(uH)", "L_plane\n(uH)", "R_dc\n(x10 Ohm)", "R_ac 1MHz\n(x5 Ohm)"]
    ref_vals = [8.73, 6.50, 2.30, 0.250 * 10, 1.10 * 5]
    eng_vals = [
        p67["l_greenhouse_uh"],
        p67["m_img_uh"],
        p67["l_over_plane_uh"],  # v0.5.0 with ground_plane_distance_m
        p67["r_dc_ohm"] * 10,
        p67["r_ac_1m_ohm"] * 5,
    ]
    corr_vals = [
        p67["fh_l_1m_uh"],
        np.nan,
        np.nan,
        p67["fh_rdc_ohm"] * 10,
        p67["fh_rac_1m_ohm"] * 5,
    ]
    xb = np.arange(len(cats))
    wb = 0.26
    ax.bar(xb - wb, ref_vals, wb, label="P67 Published / VNA Measured", color="#2b2d42")
    ax.bar(xb, eng_vals, wb, label="planar_engine v0.5.0 (w/ GND plane)", color="#e76f51")
    ax.bar(xb + wb, [0 if np.isnan(v) else v for v in corr_vals], wb,
           label="FastHenry 3.0.1 (free-space)", color="#2a9d8f")
    ax.annotate("v0.5.0 image\n(-5.9%)", xy=(2, p67["l_over_plane_uh"]), xytext=(1.55, 4.6),
                fontsize=7.8, color="#1d7874", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#1d7874", lw=1.0))
    ax.annotate("v0.5.0 eddy\n+ crowding", xy=(4, p67["r_ac_1m_ohm"] * 5), xytext=(3.15, 7.2),
                fontsize=7.8, color="#1d7874", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#1d7874", lw=1.0))
    ax.set_xticks(xb)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Value (scaled per axis label)")
    ax.set_title("B. P67 (Electronics 2026): 1 MHz GaN Spiral Over GND Plane")
    ax.set_ylim(0, 11.2)
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)

    # ---- Panel C: MHz Spiral AC Resistance Factor F_R (planar_engine vs FastHenry 3.0.1) ----
    ax = axes[1, 0]
    fr_labels = [
        "P67\n1 MHz\n(4oz, 1L)",
        "P69 S1\n1 MHz\n(4mm w)",
        "P69 S3\n1 MHz\n(3mm w)",
        "P70 Pri\n1.05 MHz\n(2L wide)",
        "P70 Sec\n1.30 MHz\n(2L 24T)",
        "P66 Probe\n6.78 MHz\n(4L solid)",
    ]
    p69_s1 = next(r for r in p69 if r["sample"] == "S1")
    p69_s3 = next(r for r in p69 if r["sample"] == "S3")
    p70 = DATA["p70"]
    p66 = DATA["p66"]
    fr_fh = [
        p67["fh_fr_1m"], p69_s1["fr_1m_fh"], p69_s3["fr_1m_fh"],
        p70["frp_105_fh"], p70["frs_130_fh"], p66["fh_fr"],
    ]
    fr_eng = [
        p67["fr_1m"], p69_s1["fr_1m_engine"], p69_s3["fr_1m_engine"],
        p70["frp_105_eng"], p70["frs_130_eng"], p66["fr_eng"],
    ]
    xc = np.arange(len(fr_labels))
    wc = 0.34
    ax.bar(xc - wc / 2, fr_fh, wc, label="FastHenry 3.0.1 (3D PEEC)", color="#386cb0")
    ax.bar(xc + wc / 2, fr_eng, wc, label="planar_engine v0.5.0", color="#f4a261")
    for i, (f_v, e_v) in enumerate(zip(fr_fh, fr_eng)):
        err = 100.0 * (e_v - f_v) / f_v
        ax.text(i, max(f_v, e_v) + 0.14, f"{err:+.0f}%", ha="center", va="bottom",
                fontsize=8, fontweight="bold", color="#c1121f" if abs(err) > 15 else "#264653")
    ax.set_xticks(xc)
    ax.set_xticklabels(fr_labels, fontsize=8.3)
    ax.set_ylabel("AC Resistance Factor F_R = R_ac / R_dc")
    ax.set_title("C. MHz Air-Core Spiral F_R: planar_engine vs FastHenry 3.0.1")
    ax.set_ylim(0, max(fr_fh) * 1.18)
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)

    # ---- Panel D: P55 Field-Balanced (OJPEL 2026) & P64 Pyramid Winding (TPEL 2022) ----
    ax = axes[1, 1]
    p55 = DATA["p55_p64"]["p55_analytic"]
    f_mhz = [r["freq_hz"] * 1e-6 for r in p55]
    fr_ss = [r["fr_dowell_m10"] for r in p55]
    fr_fb_exact = [r["fr_exact_fb"] for r in p55]
    fr_fb_eng = [r["fr_dowell_m05"] for r in p55]

    ax.plot(f_mhz, fr_ss, "o-", color="#d95f02", lw=2.0, label="Single-sided m=1.0 (dowell_fr)")
    ax.plot(f_mhz, fr_fb_exact, "s-", color="#2b2d42", lw=2.2, label="P55 Exact 1D Field-Balanced (m=0.5)")
    ax.plot(f_mhz, fr_fb_eng, "^--", color="#1b9e77", lw=1.8, markersize=7, label="planar_engine dowell_fr(Delta, 0.5)")
    ax.fill_between(f_mhz, fr_fb_exact, fr_ss, color="#1b9e77", alpha=0.10)
    ax.annotate("-49.7% F_R\nat 5 MHz", xy=(5.0, 1.157), xytext=(3.65, 1.62),
                fontsize=8.2, color="#1b9e77", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.1))

    # Inset box summarizing P64 Pyramid Winding @ 1 MHz
    p64 = DATA["p55_p64"]["p64"]
    box_txt = (
        "P64 (TPEL 2022) 6T Gapped 1 MHz:\n"
        f"  Pyramid [1,2,3]: {p64['inverted_1_2_3']['r_pri_ac_1m_ohm']*1e3:.1f} mOhm (-3.0%)\n"
        f"  Uniform [2,2,2]: {p64['uniform_2_2_2']['r_pri_ac_1m_ohm']*1e3:.1f} mOhm (base)\n"
        f"  Anti-Pyr [3,2,1]: {p64['pyramid_3_2_1']['r_pri_ac_1m_ohm']*1e3:.1f} mOhm (+27.7%)"
    )
    ax.text(0.03, 0.53, box_txt, transform=ax.transAxes, fontsize=7.8,
            family="monospace", verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f9fa", edgecolor="#adb5bd"))

    ax.set_xlabel("Frequency [MHz] (2 oz = 70 um Cu, 25 C)")
    ax.set_ylabel("Layer AC Resistance Factor F_R")
    ax.set_title("D. P55 Field-Balanced (0.00% err) & P64 Pyramid Winding")
    ax.set_xlim(0.3, 5.3)
    ax.set_ylim(0.95, 2.55)
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)

    fig.suptitle(
        "planar_engine v0.5.0 — MHz Planar Magnetics Validation (P66-P70, P55, P64)",
        fontsize=13, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.962])
    out_png = OUT_DIR / "p66_p70_validation.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved {out_png} ({out_png.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
