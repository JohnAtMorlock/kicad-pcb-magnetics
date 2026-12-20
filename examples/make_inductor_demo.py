"""Render screenshots/inductor_pareto_demo.png and write examples/inductor_20mm_numbers.json.

Run with the KiCad Python (it ships matplotlib in this setup):  run.sh examples/make_inductor_demo.py
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Rectangle

from planar_mag import inductor_pareto as ip
from planar_mag.ferrite_sheet import SheetSpec
from planar_mag.inductor_layout import Area
from build_inductor_example import pick, layout_from_record

BG, FG, GRID = "#14171c", "#d8dde6", "#2a3038"
COL = {"air": "#9aa4b2", "top": "#ffb454", "both": "#5ad1ff", "bottom": "#a6e22e"}
LAYER_COL = ["#ff6b6b", "#ffd166", "#06d6a0", "#4dabf7"]


def style(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color("#59626f")
    ax.tick_params(colors=FG, labelsize=8)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)
    ax.grid(True, color=GRID, lw=0.5)


def main():
    t0 = time.time()
    grid = ip.STD
    circ = ip.Spec(Area("circular", D=20.0))
    rect = ip.Spec(Area("rectangular", W=20.0, H=20.0))
    inner = ip.Spec(Area("circular", D=20.0), allowed=["In1.Cu", "In2.Cu"])
    split4 = ip.Spec(Area("circular", D=20.0), k=4)
    split2 = ip.Spec(Area("circular", D=20.0), k=2)
    spread = dict(thermal_area_mm2=2500.0)          # coil on a 50 x 50 mm board that spreads the heat
    thin = ip.Spec(Area("circular", D=20.0), sheet=SheetSpec(t_mm=0.05), **spread)
    thick = ip.Spec(Area("circular", D=20.0), sheet=SheetSpec(t_mm=0.5), **spread)
    R = {}
    for name, sp in (("circ", circ), ("rect", rect), ("inner", inner), ("k2", split2), ("k4", split4), ("thin", thin), ("thick", thick)):
        R[name] = ip.sweep(sp, grid)
        print(name, len(R[name]) // 4, "designs", round(time.time() - t0, 1), "s", flush=True)
    F = lambda name, mode: ip.pareto_front(R[name], mode)
    I = lambda name, mode, key="I_dc_A": ip.imax_front(R[name], mode, key)

    fig = plt.figure(figsize=(19.5, 7.2), facecolor=BG)
    ax1 = fig.add_axes([0.045, 0.09, 0.30, 0.79])
    ax2 = fig.add_axes([0.385, 0.09, 0.30, 0.79])
    # (1) DCR vs L
    style(ax1)
    cloud = [r for r in R["circ"] if r["mode"] == "air"]
    ax1.scatter([r["L_uH"] for r in cloud], [r["R_dc_mohm"] for r in cloud], s=4, c="#3a424d", label="all feasible designs (air, circular)")
    for shape, ls, nm in (("circ", "-", "circular D20"), ("rect", "--", "square 20x20")):
        for mode in ("air", "top", "both"):
            fr = F(shape, mode)
            ax1.plot([r["L_uH"] for r in fr], [r["R_dc_mohm"] for r in fr], ls, color=COL[mode], lw=1.6 if shape == "circ" else 1.2,
                     marker="o" if shape == "circ" else "s", ms=3.2, label="%s, %s" % (nm, {"air": "air core", "top": "top sheet", "both": "both sheets"}[mode]))
    sel = pick(F("circ", "top"), 6.0)
    ax1.scatter([sel["L_uH"]], [sel["R_dc_mohm"]], marker="*", s=240, c="#ff4d6d", zorder=5, edgecolor="white", label="selected (layout at right)")
    ax1.set_yscale("log")
    ax1.set_xscale("log")
    ax1.set_xlabel("inductance  L  [uH]")
    ax1.set_ylabel("DC resistance  [mOhm]")
    ax1.set_title("DCR vs inductance Pareto fronts, 4 layers, 20 mm area (mu_r 150, 0.2 mm sheet)", fontsize=9.5)
    ax1.legend(fontsize=6.5, facecolor=BG, edgecolor="#59626f", labelcolor=FG, loc="upper left")
    # (2) Imax vs L
    style(ax2)
    for (nm, name, mode, key, col, ls) in (
            ("all layers, air, DC", "circ", "air", "I_dc_A", COL["air"], "-"),
            ("all layers, top sheet, DC", "circ", "top", "I_dc_A", COL["top"], "-"),
            ("all layers, top sheet, AC rms @1 MHz", "circ", "top", "I_ac_A", COL["top"], ":"),
            ("inner layers only, top sheet, DC", "inner", "top", "I_dc_A", "#c792ea", "-"),
            ("2 coils in series (k=2), top sheet", "k2", "top", "I_dc_A", "#7fdbca", "-."),
            ("4 coils in series (k=4), top sheet", "k4", "top", "I_dc_A", "#ff6b6b", "--"),
            ("50x50 mm heat spreading, top sheet 0.5 mm", "thick", "top", "I_dc_A", "#9ece6a", "-"),
            ("50x50 mm heat spreading, top sheet 0.05 mm", "thin", "top", "I_dc_A", "#f7768e", "-")):
        fr = I(name, mode, key)
        ax2.step([r["L_uH"] for r in fr], [r[key] for r in fr], where="post", color=col, ls=ls, lw=1.6, label=nm)
        ax2.plot([r["L_uH"] for r in fr], [r[key] for r in fr], ".", color=col, ms=4)
        sh = [r for r in fr if r["lim_" + key[2:4]] == "sheet"]
        if sh:
            ax2.plot([r["L_uH"] for r in sh], [r[key] for r in sh], "x", color="white", ms=6, mew=1.4, label="x: sheet saturation is the limit" if name == "thin" else None)
    ax2.set_xlabel("inductance  L  [uH]  (total of the series coils)")
    ax2.set_ylabel("max current  [A]  (dT = 20 K, 25 C ambient)")
    ax2.set_yscale("log")
    ax2.set_xscale("log")
    ax2.set_title("Max current vs inductance: min(thermal, IPC trace, via, sheet)", fontsize=9.5)
    ax2.legend(fontsize=6.5, facecolor=BG, edgecolor="#59626f", labelcolor=FG, loc="upper right")
    # (3) layer-by-layer view of the selected design
    plan, lay = layout_from_record(circ, sel)
    x0, y0, x1, y1 = lay.params["area_box"]
    stage_of = {li: j for j, st in enumerate(lay.params["stages"]) for li in st}
    sub = [fig.add_axes([0.715 + 0.140 * c, 0.545 - 0.385 * r, 0.138, 0.33]) for r in (0, 1) for c in (0, 1)]
    fig.canvas.draw()
    for li, axl in enumerate(sub):
        style(axl)
        axl.grid(False)
        axl.set_aspect("equal")
        axl.set_xlim(x0 - 0.9, x1 + 0.9)
        axl.set_ylim(y1 + 0.9, y0 - 0.9)                   # y down, as KiCad draws it
        axl.set_xticks([])
        axl.set_yticks([])
        axl.add_patch(Circle((0, 0), (x1 - x0) / 2 + 0.6, fill=False, ec="#e6c200", lw=0.8))
        bb = axl.get_window_extent()
        pt_per_mm = bb.width * 72.0 / fig.dpi / (x1 - x0 + 1.8)
        segs = [((s.x1, s.y1), (s.x2, s.y2)) for s in lay.segs if s.layer == li]
        axl.add_collection(LineCollection(segs, colors=LAYER_COL[li], linewidths=sel["w"] * pt_per_mm, capstyle="round"))
        for v in lay.vias:
            axl.add_patch(Circle((v.x, v.y), v.dia / 2, fc="#101214", ec="#ffffff", lw=0.4, zorder=4))
            axl.add_patch(Circle((v.x, v.y), v.drill / 2, fc="#000000", ec="none", zorder=5))
        for c in plan["inner"] + plan["outer"]:
            axl.add_patch(Rectangle((c["x"] - c["wx"] / 2 - 0.2, c["y"] - c["wy"] / 2 - 0.2), c["wx"] + 0.4, c["wy"] + 0.4,
                                    fill=False, ec="#ff4d6d", lw=0.7, ls=":", zorder=6))
        j = stage_of[li]
        axl.set_title("%s - stage %d, %s" % (lay.stackup.names[li], j, "inward" if j % 2 == 0 else "outward"), fontsize=7.5, pad=2)
    fig.text(0.855, 0.025, "Selected design (star), KiCad view, y down\n%d turns/layer, %d series stages, w %.2f / s %.2f mm, %d vias per cluster\n"
             "L %.2f uH (air %.2f)   DCR %.0f mOhm   I_max %.2f A (%s)   dotted = via-cluster rings"
             % (sel["N"], sel["n_s"], sel["w"], sel["s"], sel["n_via"], sel["L_uH"], sel["L_air_uH"], sel["R_dc_mohm"], sel["I_dc_A"], sel["lim_dc"]),
             color=FG, fontsize=7.6, ha="center", va="bottom")
    fig.suptitle("Planar inductor designer - 20 mm area, JLCPCB 4-layer stackup, through vias only, f_sw 1 MHz", color=FG, fontsize=12)
    out = os.path.join(HERE, "..", "screenshots", "inductor_pareto_demo.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=110, facecolor=BG)
    print("wrote", out, round(time.time() - t0, 1), "s")

    # numbers for the write-up
    def at(front, L, key):
        r = ip.interp_front(front, L, key)
        return None if r is None else {"L_uH": round(r["L_uH"], 3), "R_dc_mohm": round(r["R_dc_mohm"], 1), "R_ac_mohm": round(r["R_ac_mohm"], 1),
                                       "I_dc_A": round(r["I_dc_A"], 3), "lim": r["lim_dc"], "N": r["N"], "w": r["w"], "s": r["s"], "n_s": r["n_s"], "p": r["p"], "boost": round(r["boost"], 3)}
    nums = {"designs_per_sweep": len(R["circ"]) // 4, "f_sw_Hz": circ.f_sw, "sheet": circ.sheet.meta(), "pareto_dcr": {}, "max_current": {}, "selected": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sel.items()}}
    for name in ("circ", "rect"):
        nums["pareto_dcr"][name] = {mode: {"max_L_uH": round(F(name, mode)[-1]["L_uH"], 3), "front_size": len(F(name, mode)),
                                           "at_L": {str(L): at(F(name, mode), L, "R_dc_mohm") for L in (1.0, 2.0, 4.0, 6.0)}} for mode in ("air", "top", "bottom", "both")}
    for name in ("circ", "inner", "k2", "k4", "thin", "thick"):
        nums["max_current"][name] = {mode: {"max_L_uH": round(I(name, mode)[-1]["L_uH"], 3),
                                            "front": [{"L_uH": round(r["L_uH"], 3), "I_dc_A": round(r["I_dc_A"], 3), "lim": r["lim_dc"]} for r in I(name, mode)[::max(1, len(I(name, mode)) // 8)]]}
                                     for mode in ("air", "top", "both")}
    # sheet thickness sweep on the selected design (board with generous heat sinking: 100 x 100 mm spreading area)
    nums["sheet_thickness_scan"] = []
    for t in (0.03, 0.05, 0.1, 0.2, 0.3, 0.5):
        for tm in (0.1,):
            sp = ip.Spec(Area("circular", D=20.0), sheet=SheetSpec(t_mm=t), thermal_area_mm2=10000.0)
            arr = (sel["n_s"], sel["p"], sel["placement"], [sp.stack.index(n) for n in sel["layers"]])
            recs = ip.evaluate(sp, sel["N"], sel["w"], sel["s"], sel["rho_h"], sel["n_via"], arr)
            nums["sheet_thickness_scan"].append({"t_mm": t, **{r["mode"]: {"L_uH": round(r["L_uH"], 3), "I_sat_A": round(r["I_sat_A"], 3) if r["I_sat_A"] < 1e9 else None,
                                                                          "I_dc_A": round(r["I_dc_A"], 3), "lim": r["lim_dc"]} for r in recs}})
    with open(os.path.join(HERE, "inductor_20mm_numbers.json"), "w") as fh:
        json.dump(nums, fh, indent=1)
    print(json.dumps(nums["selected"]))


if __name__ == "__main__":
    main()
