"""Render screenshots/planar_suite_demo.png: generated 4-layer E22 winding geometry, Dowell F_R(f) for
P-S-P-S vs P-P-S-S, and the 1 MHz loss breakdown. Needs matplotlib (demo image only; the engine does not).

Run with KiCad's python wrapper or any Python that has matplotlib:  python3 examples/make_demo.py
"""
import dataclasses
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

from planar_mag import analysis, example, geometry

LAYER_COL = ["#d1403b", "#c9a227", "#2a9d8f", "#3a6fd1"]
BG, FG, GRID = "#14181d", "#e6e9ec", "#3a424b"


def draw_layer(ax, lay, li, title):
    ax.set_facecolor(BG)
    x0, y0, x1, y1 = lay.bbox(1.0)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)           # KiCad orientation: y grows downward
    ax.set_aspect("equal")
    ax.add_patch(Rectangle((x0 + 0.5, y0 + 0.5), x1 - x0 - 1.0, y1 - y0 - 1.0, fc="#1f3b2d", ec="#6a7a70", lw=0.8))
    fig = ax.figure
    fig.canvas.draw()
    pt_per_mm = ax.get_window_extent().width / (x1 - x0) * 72.0 / fig.dpi
    for s in lay.segs:
        if s.layer != li:
            continue
        ax.plot([s.x1, s.x2], [s.y1, s.y2], color=LAYER_COL[li], lw=max(0.6, s.w * pt_per_mm),
                solid_capstyle="round", alpha=0.95, zorder=3)
    for v in lay.vias:
        ax.add_patch(Circle((v.x, v.y), v.dia / 2, fc="#e8d27a", ec="none", zorder=5))
        ax.add_patch(Circle((v.x, v.y), v.drill / 2, fc=BG, ec="none", zorder=6))
    for c in lay.cutouts:
        if c["kind"] == "rect":
            ax.add_patch(Rectangle((c["x0"], c["y0"]), c["x1"] - c["x0"], c["y1"] - c["y0"], fc=BG, ec="#f2f2f2", lw=0.8, zorder=4))
    ax.set_title(title, color=LAYER_COL[li], fontsize=10.5, pad=4)
    ax.tick_params(colors=FG, labelsize=7)
    for sp in ax.spines.values():
        sp.set_color(GRID)


def main(out):
    spec, lay = example.build("PSPS")
    op = example.OP
    res = analysis.analyze_transformer(lay, op)
    resB = analysis.analyze_transformer(example.build("PPSS")[1], op)
    freqs = [10 ** (4 + 3.0 * k / 40) for k in range(41)]
    cmp_ = analysis.compare_interleaving(spec, op, ("PSPS", "PPSS"), freqs)

    plt.rcParams.update({"text.color": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
                         "axes.edgecolor": GRID, "font.size": 9})
    fig = plt.figure(figsize=(16, 10.4), facecolor=BG)
    gs = fig.add_gridspec(2, 12, height_ratios=[1.25, 1.0], hspace=0.28, wspace=1.2, left=0.04, right=0.985, top=0.9, bottom=0.07)
    fig.suptitle("Planar magnetics suite - E22/6/16 + plate, 4-layer P-S-P-S, 4:1, 48 V -> 12 V, 100 W, 1 MHz GaN (3F46 ferrite)",
                 color=FG, fontsize=13.5, y=0.965)
    names = ["L1 F.Cu  primary (2 turns, ccw)", "L2 In1.Cu  secondary C-turn", "L3 In2.Cu  primary (2 turns, cw)", "L4 B.Cu  secondary C-turn"]
    for k in range(4):
        ax = fig.add_subplot(gs[0, 3 * k:3 * k + 3])
        draw_layer(ax, lay, k, names[k])
    # F_R vs frequency
    ax = fig.add_subplot(gs[1, 0:5])
    ax.set_facecolor(BG)
    for seq, ls in (("PSPS", "-"), ("PPSS", "--")):
        for w, col in (("P", "#f4a261"), ("S", "#64b5f6")):
            ax.loglog(freqs, [cmp_[seq][f][w] for f in freqs], ls, color=col, lw=2,
                      label="%s winding, %s (m = %.0f)" % ("primary" if w == "P" else "secondary", "-".join(seq),
                                                           1 if seq == "PSPS" else 2))
    ax.axvline(1e6, color="#bbbbbb", lw=0.8, ls=":")
    ax.text(1.08e6, 8.5, "1 MHz", color="#bbbbbb", fontsize=8)
    ax.set_xlabel("frequency [Hz]")
    ax.set_ylabel("F_R = R_ac / R_dc (Dowell, per layer)")
    ax.set_title("AC resistance factor, 70 um copper, 100 degC", color=FG, fontsize=10.5)
    ax.grid(True, which="both", color=GRID, lw=0.5)
    ax.legend(fontsize=7.5, facecolor=BG, edgecolor=GRID, labelcolor=FG, loc="upper left")
    ax.set_ylim(0.98, 14)
    from matplotlib.ticker import FixedLocator, ScalarFormatter, NullLocator
    ax.yaxis.set_major_locator(FixedLocator([1, 1.5, 2, 3, 5, 10]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(ScalarFormatter())
    # loss breakdown
    ax = fig.add_subplot(gs[1, 5:8])
    ax.set_facecolor(BG)
    labels = ["P-S-P-S", "P-P-S-S"]
    parts = []
    for r in (res, resB):
        dc = r["P_cu_dc"]
        parts.append((dc, r["P_cu_ac"] - dc, r["P_core"]))
    bottoms = [0, 0]
    cols = ["#5aa469", "#e76f51", "#8e7dbe"]
    names2 = ["copper DC", "copper AC excess (skin + proximity)", "core (iGSE, square)"]
    for j in range(3):
        vals = [p[j] for p in parts]
        ax.bar(labels, vals, bottom=bottoms, color=cols[j], label=names2[j], width=0.55)
        for i, v in enumerate(vals):
            ax.text(i, bottoms[i] + v / 2, "%.2f W" % v, ha="center", va="center", fontsize=8, color="#101010")
        bottoms = [bottoms[i] + vals[i] for i in range(2)]
    for i, r in enumerate((res, resB)):
        ax.text(i, bottoms[i] + 0.02, "%.2f W" % (r["P_total"]), ha="center", fontsize=9.5, color=FG)
    ax.set_ylabel("loss at 1 MHz [W]")
    ax.set_title("Loss breakdown (100 W)", color=FG, fontsize=10.5)
    ax.set_ylim(0, max(bottoms) * 1.22)
    ax.legend(fontsize=7, facecolor=BG, edgecolor=GRID, labelcolor=FG, loc="upper left")
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    # numbers
    ax = fig.add_subplot(gs[1, 8:12])
    ax.axis("off")
    cl = res["copper"]
    from planar_mag import kicad_gen
    pcb = os.path.join(HERE, "e22_1mhz_xfmr.kicad_pcb")
    drc = kicad_gen.run_drc(pcb) if os.path.exists(pcb) else None
    issues, _ = geometry.validate(lay, spec.clearance, spec.edge_clr, min_vertical_mm=0.1, min_lateral_mm=0.5)
    checks = "%d findings; KiCad DRC %s" % (len(issues), ("%d / %d" % (drc["violations"], drc["unconnected"])) if drc else "not run")
    rows = [
        ("Core / material", "E22/6/16 + plate, 3F46 (nominal data)"),
        ("Turns Np : Ns", "%d : %d   (2 x %d series, 2 parallel C-turns)" % (res["Np"], res["Ns"], spec.n_p)),
        ("Currents (rms, square)", "Ip %.2f A   Is %.2f A" % (res["Ip_rms"], res["Is_rms"])),
        ("Skin depth 1 MHz, 100 degC", "%.1f um   (Cu %.0f um)" % (res["delta_skin_um"], spec.cu_um)),
        ("R_dc  P / S", "%.1f / %.2f mohm" % (res["R_dc_mohm"]["P"], res["R_dc_mohm"]["S"])),
        ("F_R fundamental P / S", "%.3f / %.3f (PPSS: %.2f / %.2f)" % (res["FR_fund"]["P"], res["FR_fund"]["S"], resB["FR_fund"]["P"], resB["FR_fund"]["S"])),
        ("F_R eff. (square) P / S", "%.2f / %.2f (PPSS: %.2f / %.2f)" % (res["FR_eff"]["P"], res["FR_eff"]["S"], resB["FR_eff"]["P"], resB["FR_eff"]["S"])),
        ("L_mag  /  I_mag,pk", "%.1f uH  /  %.2f A" % (res["L_mag_uH"], res["I_mag_pk_A"])),
        ("B_pk  /  margin to Bsat", "%.1f mT  /  %.1fx" % (res["B_pk_mT"], res["B_sat_margin"])),
        ("Core loss  (Pv)", "%.2f W  (%.0f kW/m3)" % (res["P_core"], res["Pv_kW_m3"])),
        ("Copper loss  P / S", "%.2f W / %.2f W" % (cl["P"]["P_ac"], cl["S"]["P_ac"])),
        ("Total / efficiency", "%.2f W / %.2f %%  (PPSS %.2f W)" % (res["P_total"], res["efficiency_pct"], resB["P_total"])),
        ("Leakage (primary)", "%.0f nH  (PPSS %.0f nH)" % (res["L_leak_nH"], resB["L_leak_nH"])),
        ("C_eq (primary-referred) / SRF", "%.1f pF / %.1f MHz" % (res["C_eq_pF"], res["SRF_MHz"])),
        ("J_rms P / S layer", "%.1f / %.1f A/mm2" % (res["J_rms_A_mm2"][0], res["J_rms_A_mm2"][1])),
        ("Window fill / PCB vs window", "%.1f %% / %.2f mm in %.1f mm" % (res["window_fill_pct"], res["pcb_thickness_mm"], res["window_height_mm"])),
        ("Checks", checks),
    ]
    y = 1.0
    ax.text(0.0, y, "1 MHz operating point (design-stage estimates)", fontsize=10.5, color=FG, va="top", weight="bold")
    y -= 0.075
    for k, v in rows:
        ax.text(0.0, y, k, fontsize=8.3, color="#aab4be", va="top")
        ax.text(0.40, y, v, fontsize=8.3, color=FG, va="top")
        y -= 0.057
    fig.savefig(out, dpi=130, facecolor=BG)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "screenshots", "planar_suite_demo.png"))
