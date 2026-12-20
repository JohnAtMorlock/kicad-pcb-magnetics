"""25 x 25 mm square planar inductor on 8 layers of 2 oz (70 um) copper: Pareto sweep, board, DRC, numbers, preview.

Run with the Python that ships with KiCad:  kicad/bin/python3 examples/build_inductor_25mm_8L.py [--quick]
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from planar_mag import inductor_pareto as ip, kicad_gen, geometry
from planar_mag.board_reader import BoardStack, dfm_2oz
from planar_mag.inductor_layout import Area
from build_inductor_example import pick, layout_from_record, design_meta

NAME = "inductor_25mm_8L_2oz"
# 2 oz grid: trace width and spacing start at the 0.20 mm minimum; spacing 0.22 mm leaves room for the ~0.005 mm
# inward error of the polyline approximation of the rounded corners
GRID = {"N": (2, 3, 4, 5, 6, 8, 10, 13), "w": (0.2, 0.3, 0.45, 0.7, 1.0), "s": (0.22, 0.3, 0.4),
        "rho_h": (0.2, 0.4), "n_via": (2, 4, 6)}
GRID_QUICK = {"N": (3, 5, 8), "w": (0.3, 0.7), "s": (0.22, 0.3), "rho_h": (0.3,), "n_via": (2, 4)}
MODES = ("air", "top", "both")


def make_spec():
    return ip.Spec(Area("rectangular", W=25.0, H=25.0), BoardStack.eight_layer_2oz(), dfm_2oz(), f_sw=1.0e6)


def run_sweep(quick=False):
    spec = make_spec()
    return spec, ip.sweep(spec, GRID_QUICK if quick else GRID)


def select(recs):
    """Pareto-optimal point (top sheet front) with the lowest DCR among designs of at least 20 uH."""
    return pick(ip.pareto_front(recs, "top"), 20.0)


def numbers(spec, recs, sel):
    def row(r):
        return None if r is None else {k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in
                                       ("L_uH", "R_dc_mohm", "R_ac_mohm", "I_dc_A", "lim_dc", "I_ac_A", "lim_ac", "I_sat_A",
                                        "boost", "N", "w", "s", "n_s", "p", "n_via", "layers")}
    out = {"area": spec.area.meta(), "stackup": spec.stack.meta(), "dfm": spec.dfm.meta(), "sheet": spec.sheet.meta(),
           "f_sw_Hz": spec.f_sw, "designs": len(recs) // 4, "pareto": {}, "max_current": {}, "selected": row(sel)}
    for mode in MODES:
        fr = ip.pareto_front(recs, mode)
        out["pareto"][mode] = {"front_size": len(fr), "max_L_uH": round(fr[-1]["L_uH"], 3),
                               "at_L": {str(L): row(ip.interp_front(fr, L, "R_dc_mohm")) for L in (5.0, 10.0, 20.0, 40.0, 80.0)}}
        env = ip.imax_front(recs, mode)
        lims = {}
        for r in env:
            lims[r["lim_dc"]] = lims.get(r["lim_dc"], 0) + 1
        out["max_current"][mode] = {"max_L_uH": round(env[-1]["L_uH"], 3), "limits_on_envelope": lims,
                                    "envelope": [{"L_uH": round(r["L_uH"], 3), "I_dc_A": round(r["I_dc_A"], 3), "lim": r["lim_dc"],
                                                  "I_ac_A": round(r["I_ac_A"], 3), "lim_ac": r["lim_ac"]}
                                                 for r in env[::max(1, len(env) // 10)]]}
    return out


def build(out_dir=None, quick=False, plot=True):
    out_dir = out_dir or HERE
    t0 = time.time()
    spec, recs = run_sweep(quick)
    sel = select(recs)
    plan, lay = layout_from_record(spec, sel)
    issues, metrics = geometry.validate(lay, clearance=spec.dfm.min_s - 1e-6, edge_clearance=0.0)
    path = os.path.join(out_dir, NAME + ".kicad_pcb")
    meta = design_meta(spec, sel, plan, lay)
    res = kicad_gen.write_inductor_pcb(lay, path, "L1_25mm_8L_2oz", meta=meta, clearance=spec.dfm.min_s, stack=spec.stack)
    drc = kicad_gen.run_drc(path, os.path.join(out_dir, NAME + "_drc.json"))
    nums = numbers(spec, recs, sel)
    nums["layout_issues"] = [i.message if hasattr(i, "message") else str(i) for i in issues]
    nums["min_clearance_mm"] = metrics.get("min_clearance")
    nums["readback"] = res["readback"]
    nums["drc"] = {k: (os.path.basename(v) if k == "report" else v) for k, v in (drc or {}).items() if k != "raw"}
    with open(os.path.join(out_dir, NAME + "_numbers.json"), "w") as fh:
        json.dump(nums, fh, indent=1, default=str)
    if plot:
        render(spec, recs, sel, plan, lay, os.path.join(HERE, "..", "screenshots", NAME + ".png"))
    print(json.dumps({"selected": nums["selected"], "layout_issues": nums["layout_issues"], "readback": res["readback"],
                      "drc": nums["drc"], "seconds": round(time.time() - t0, 1)}, indent=1, default=str))
    return spec, recs, sel


def render(spec, recs, sel, plan, lay, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Circle, Rectangle
    BG, FG, GRIDC = "#14171c", "#d8dde6", "#2a3038"
    COL = {"air": "#9aa4b2", "top": "#ffb454", "both": "#5ad1ff"}
    LCOL = ["#ff6b6b", "#ffd166", "#c3e88d", "#06d6a0", "#4dabf7", "#7aa2f7", "#c792ea", "#f78c6c"]
    LIMC = {"thermal": "#ffb454", "trace": "#ff6b6b", "via": "#c792ea", "sheet": "#ffffff"}

    def style(ax):
        ax.set_facecolor(BG)
        for s in ax.spines.values():
            s.set_color("#59626f")
        ax.tick_params(colors=FG, labelsize=8)
        ax.xaxis.label.set_color(FG)
        ax.yaxis.label.set_color(FG)
        ax.title.set_color(FG)
        ax.grid(True, color=GRIDC, lw=0.5)

    fig = plt.figure(figsize=(21, 8.6), facecolor=BG)
    ax1 = fig.add_axes([0.04, 0.09, 0.27, 0.80])
    ax2 = fig.add_axes([0.355, 0.09, 0.27, 0.80])
    style(ax1)
    cloud = [r for r in recs if r["mode"] == "top"]
    ax1.scatter([r["L_uH"] for r in cloud], [r["R_dc_mohm"] for r in cloud], s=4, c="#3a424d", label="all feasible designs (top sheet)")
    for mode in MODES:
        fr = ip.pareto_front(recs, mode)
        ax1.plot([r["L_uH"] for r in fr], [r["R_dc_mohm"] for r in fr], "-o", color=COL[mode], lw=1.6, ms=3,
                 label={"air": "air core", "top": "top sheet", "both": "both sheets"}[mode])
    ax1.scatter([sel["L_uH"]], [sel["R_dc_mohm"]], marker="*", s=260, c="#ff4d6d", edgecolor="white", zorder=5, label="selected (board)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("inductance  L  [uH]")
    ax1.set_ylabel("DC resistance  [mOhm]")
    ax1.set_title("DCR vs inductance Pareto fronts\n25 x 25 mm square, 8 layers, 2 oz", fontsize=10)
    ax1.legend(fontsize=7, facecolor=BG, edgecolor="#59626f", labelcolor=FG, loc="upper left")

    style(ax2)
    for mode, ls in (("air", "-"), ("top", "-"), ("both", "-")):
        env = ip.imax_front(recs, mode)
        ax2.step([r["L_uH"] for r in env], [r["I_dc_A"] for r in env], where="post", color=COL[mode], lw=1.6,
                 label={"air": "air core, DC", "top": "top sheet, DC", "both": "both sheets, DC"}[mode])
        for lim, c in LIMC.items():
            pts = [r for r in env if r["lim_dc"] == lim]
            if pts:
                ax2.plot([r["L_uH"] for r in pts], [r["I_dc_A"] for r in pts], "o" if lim != "sheet" else "x", color=c, ms=5,
                         mew=1.4, ls="none")
    env = ip.imax_front(recs, "top", "I_ac_A")
    ax2.step([r["L_uH"] for r in env], [r["I_ac_A"] for r in env], where="post", color=COL["top"], lw=1.2, ls=":", label="top sheet, AC rms @ 1 MHz")
    for lim, c in LIMC.items():
        ax2.plot([], [], "o" if lim != "sheet" else "x", color=c, ls="none", label="limit: " + lim)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("inductance  L  [uH]")
    ax2.set_ylabel("max current  [A]  (dT = 20 K)")
    ax2.set_title("Max current vs inductance\nmarker colour = binding limit", fontsize=10)
    ax2.legend(fontsize=7, facecolor=BG, edgecolor="#59626f", labelcolor=FG, loc="lower left")

    # (c) the 8 layers of the generated winding
    x0, y0, x1, y1 = lay.params["area_box"]
    stage_of = {li: j for j, st in enumerate(lay.params["stages"]) for li in st}
    for li in range(8):
        rr, cc = divmod(li, 4)
        axl = fig.add_axes([0.665 + 0.083 * cc, 0.52 - 0.43 * rr, 0.080, 0.37])
        style(axl)
        axl.grid(False)
        axl.set_aspect("equal")
        axl.set_xlim(x0 - 0.9, x1 + 0.9)
        axl.set_ylim(y1 + 0.9, y0 - 0.9)
        axl.set_xticks([])
        axl.set_yticks([])
        axl.add_patch(Rectangle((x0 - 0.6, y0 - 0.6), x1 - x0 + 1.2, y1 - y0 + 1.2, fill=False, ec="#e6c200", lw=0.8))
        fig.canvas.draw()
        ppm = axl.get_window_extent().width * 72.0 / fig.dpi / (x1 - x0 + 1.8)
        segs = [((s.x1, s.y1), (s.x2, s.y2)) for s in lay.segs if s.layer == li]
        if segs:
            axl.add_collection(LineCollection(segs, colors=LCOL[li], linewidths=sel["w"] * ppm, capstyle="round"))
        for v in lay.vias:
            axl.add_patch(Circle((v.x, v.y), v.dia / 2, fc="#101214", ec="#ffffff", lw=0.35, zorder=4))
        for c in plan["inner"] + plan["outer"]:
            axl.add_patch(Rectangle((c["x"] - c["wx"] / 2 - 0.25, c["y"] - c["wy"] / 2 - 0.25), c["wx"] + 0.5, c["wy"] + 0.5,
                                    fill=False, ec="#ff4d6d", lw=0.6, ls=":", zorder=6))
        j = stage_of.get(li)
        sub = "unused" if j is None else "stage %d, %s" % (j, "inward" if j % 2 == 0 else "outward")
        axl.set_title("%s\n%s" % (lay.stackup.names[li], sub), fontsize=7, pad=2)
    fig.text(0.83, 0.035, "Selected 8-layer winding (KiCad view, y down): %d turns/layer, %d series stages x %d parallel, w %.2f / s %.2f mm, %d vias per cluster\n"
             "L %.2f uH with top sheet (air %.2f uH)   DCR %.0f mOhm   I_max %.2f A (%s)   dotted = via-cluster outlines, inner clusters rotated 0/90 deg"
             % (sel["N"], sel["n_s"], sel["p"], sel["w"], sel["s"], sel["n_via"], sel["L_uH"], sel["L_air_uH"], sel["R_dc_mohm"],
                sel["I_dc_A"], sel["lim_dc"]), color=FG, fontsize=8, ha="center", va="bottom")
    fig.suptitle("25 x 25 mm square planar inductor - 8 copper layers of 2 oz (70 um), 1.9 mm board, through vias only, 1 MHz, mu_r 150, 0.2 mm sheet",
                 color=FG, fontsize=12)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=110, facecolor=BG)
    print("wrote", out)


if __name__ == "__main__":
    build(quick="--quick" in sys.argv)
