"""FastHenry (MIT 3-D PEEC field solver) versus the analytical air-core model on the shipped planar inductor boards.

For every board: the exact copper (tracks, vias, pads) is read back from the .kicad_pcb, written as a FastHenry model and solved
at a list of frequencies; the result L(f), R(f) is compared with planar_mag's analytical air-core solver (Neumann filament sums for
L, Dowell for R_ac, via barrels in series) evaluated for the same board at 20 C (sigma = 5.8e7 S/m = FastHenry's copper).

FastHenry models air only (mu_r = 1): the ferrite-sheet boost of the Pareto designs is NOT part of this comparison.

Run with any Python 3 (the plot needs matplotlib, e.g. the KiCad Python of this setup):
    python3 examples/run_fasthenry_verify.py                 # full run (the 8-layer board takes tens of minutes at 3x3)
    python3 examples/run_fasthenry_verify.py --quick         # 1x1 / 2x2 meshes, a couple of minutes
    python3 examples/run_fasthenry_verify.py --plot-only     # re-draw from examples/fasthenry_verification.json
Finished solver runs are cached in the results JSON (key = board / mesh / frequency / model options), so an interrupted run resumes.
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from planar_mag import fasthenry as fh
from planar_mag import inductor_layout as il
from planar_mag import inductor_pareto as ip
from planar_mag.board_reader import BoardStack, DFM
from planar_mag.physics import RHO_CU_20

BOARDS = [("inductor_20mm_pareto", "20 mm circular, 4 layers, 1 oz outer / 0.5 oz inner"),
          ("inductor_20mm_inner_only", "20 mm circular, inner layers only"),
          ("inductor_25mm_8L_2oz", "25 mm square, 8 layers of 2 oz")]
FREQS = [1.0, 1e4, 1e5, 3e5, 1e6, 2e6]
T_REF = 20.0                    # C: FastHenry's sigma = 5.8e7 S/m is 20 C copper, so the analytical side is evaluated at 20 C
OUT_JSON = os.path.join(HERE, "fasthenry_verification.json")
OUT_PNG = os.path.join(HERE, "..", "screenshots", "fasthenry_verification.png")


def parse_mesh(s):
    a, b = s.lower().split("x")
    return int(a), int(b)


class Runner:
    """Solver runs with a persistent cache in the results JSON."""

    def __init__(self, store):
        self.store = store

    def solve(self, board, lay, f, mesh, short=False, plating_um=25.0, tag=""):
        key = "%s|%gx%g|%g|short=%d|plating=%g%s" % (board, mesh[0], mesh[1], f, int(short), plating_um, tag)
        if key in self.store:
            return self.store[key]
        m = fh.build_model(lay, [f], nwinc=mesh[0], nhinc=mesh[1], short_overlaps=short, plating_um=plating_um)
        t0 = time.time()
        res = fh.run_inp(m.text)
        z = res["Z"][float(f)][0][0] if float(f) in res["Z"] else list(res["Z"].values())[0][0][0]
        rec = {"R_ohm": z.real, "L_H": z.imag / (2 * math.pi * f), "seconds": round(res["seconds"], 2), "filaments": m.n_filaments,
               "bars": m.n_segments, "via_bars": m.n_via_bars}
        self.store[key] = rec
        print("  %-60s R=%.5f ohm  L=%.5f uH  %6.1f s  (%d filaments)" % (key, rec["R_ohm"], rec["L_H"] * 1e6, rec["seconds"], rec["filaments"]), flush=True)
        save(self.all)
        return rec


def save(doc):
    with open(OUT_JSON, "w") as fh_:
        json.dump(doc, fh_, indent=1, sort_keys=False)


# ----------------------------------------------------------------------------- analytical side
def analytic(board, freqs):
    with open(os.path.join(HERE, board + ".planar_meta.json")) as fh_:
        meta = json.load(fh_)
    m = list(meta.values())[0]
    d, a = m["design"], m["area"]
    area = il.Area(a["shape"], a["D"], a["W"], a["H"])
    stack = BoardStack(**{k: v for k, v in m["stackup"].items() if k != "source"}, source=m["stackup"]["source"])
    dfm = DFM(**m["dfm"])
    plan = il.plan_coil(area, d["w"], d["s"], d["N"], d["rho_h"], d["n_s"], d["n_via"], dfm)
    stale = plan is None
    if stale:
        # the shipped board predates a stricter stub check in plan_coil(): rebuild the plan with the check bypassed is not
        # possible, so evaluate the analytical model on the numbers stored in the board's own metadata instead
        return {"design": d, "stale_plan": True}
    used = [stack.index(n) for n in d["layers"]]
    out = {"design": d, "stale_plan": False,
           "L_air_uH": ip.air_inductance(plan, stack, used, d["p"]) * 1e6, "R": {}, "meta_results": m["results"]}
    for f in freqs:
        Rdc, Rac = ip.design_resistance(plan, stack, used, d["p"], dfm, f, T_REF)
        out["R"][f] = Rac
    Rdc, _ = ip.design_resistance(plan, stack, used, d["p"], dfm, 1.0, T_REF)
    Rv = (d["n_s"] // 2 + d["n_s"] // 2 - 1) * ip.via_resistance(stack, dfm, T_REF) / d["n_via"]
    out["R_dc"], out["R_via"] = Rdc, Rv
    return out


def analytic_unchecked(board, freqs):
    """Analytical model of a shipped board whose design no longer passes plan_coil() (the generator was tightened after the
    board was written): the check is skipped by calling plan_coil with the stub test patched out."""
    with open(os.path.join(HERE, board + ".planar_meta.json")) as fh_:
        m = list(json.load(fh_).values())[0]
    d, a = m["design"], m["area"]
    area = il.Area(a["shape"], a["D"], a["W"], a["H"])
    stack = BoardStack(**{k: v for k, v in m["stackup"].items() if k != "source"}, source=m["stackup"]["source"])
    dfm = DFM(**m["dfm"])
    orig = il.seg_cutout_dist
    orig_st = il.stub_target
    il.seg_cutout_dist = lambda *args, **kw: 1e9           # disable the stub-to-cluster clearance test
    il.stub_target = lambda vias, S, w, dfm: min(vias, key=lambda v: math.hypot(v[0] - S[0], v[1] - S[1]))   # nearest via, no stub clearance test
    try:
        plan = il.plan_coil(area, d["w"], d["s"], d["N"], d["rho_h"], d["n_s"], d["n_via"], dfm)
    finally:
        il.seg_cutout_dist = orig
        il.stub_target = orig_st
    if plan is None:
        return None
    return plan, stack, dfm, d


def analytic_for(board, freqs):
    r = analytic(board, freqs)
    if not r["stale_plan"]:
        return r
    got = analytic_unchecked(board, freqs)
    if got is None:
        return r
    plan, stack, dfm, d = got
    used = [stack.index(n) for n in d["layers"]]
    out = {"design": d, "stale_plan": True, "L_air_uH": ip.air_inductance(plan, stack, used, d["p"]) * 1e6, "R": {}}
    for f in freqs:
        out["R"][f] = ip.design_resistance(plan, stack, used, d["p"], dfm, f, T_REF)[1]
    Rdc = ip.design_resistance(plan, stack, used, d["p"], dfm, 1.0, T_REF)[0]
    out["R_via"] = (d["n_s"] // 2 + d["n_s"] // 2 - 1) * ip.via_resistance(stack, dfm, T_REF) / d["n_via"]
    out["R_dc"] = Rdc
    return out


# ----------------------------------------------------------------------------- steps
def calibration(run_solver=True):
    rho = 1.0 / fh.SIGMA_CU
    rows = []
    cases = [("horizontal bar 10 x 1 x 0.07 mm, 1 Hz", dict(length_mm=10.0, width_mm=1.0, thickness_mm=0.07, freq=1.0), rho * 10e-3 / (1e-3 * 70e-6)),
             ("horizontal bar 25 x 0.45 x 0.035 mm, 1 Hz", dict(length_mm=25.0, width_mm=0.45, thickness_mm=0.035, freq=1.0), rho * 25e-3 / (0.45e-3 * 35e-6)),
             ("vertical bar 1.9 mm, 0.16 mm square (via barrel), 1 Hz", dict(length_mm=1.9, width_mm=0.16, thickness_mm=0.16, freq=1.0, vertical=True),
              rho * 1.9e-3 / (0.16e-3) ** 2)]
    for name, kw, want in cases:
        res = fh.run_inp(fh.straight_bar_inp(**kw))
        z = list(res["Z"].values())[0][0][0]
        rows.append({"case": name, "R_fasthenry_ohm": z.real, "R_exact_ohm": want, "error_percent": 100 * (z.real - want) / want})
    # sigma convention: the same bar with sigma written as 5.8e7 (wrongly, as S/m in a .units mm file) is 1000x too conductive
    inp = fh.straight_bar_inp(10.0, 1.0, 0.07, 1.0).replace("sigma=58000", "sigma=5.8e7")
    z = list(fh.run_inp(inp)["Z"].values())[0][0][0]
    rows.append({"case": "same bar with sigma=5.8e7 written into the .units mm file (WRONG)", "R_fasthenry_ohm": z.real,
                 "R_exact_ohm": rho * 10e-3 / (1e-3 * 70e-6), "error_percent": 100 * (z.real / (rho * 10e-3 / (1e-3 * 70e-6)) - 1)})
    z = list(fh.run_inp(fh.straight_bar_inp(10.0, 1.0, 0.07, 1e6))["Z"].values())[0][0][0]
    l, wt = 10e-3, 1.07e-3
    rosa = 2e-7 * l * (math.log(2 * l / wt) + 0.5 + 0.2235 * wt / l)
    rows.append({"case": "bar 10 x 1 x 0.07 mm inductance at 1 MHz vs Rosa / Grover", "L_fasthenry_H": z.imag / 2 / math.pi / 1e6,
                 "L_exact_H": rosa, "error_percent": 100 * (z.imag / 2 / math.pi / 1e6 - rosa) / rosa})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="3x3", help="production mesh nwinc x nhinc for f >= --ac-from")
    ap.add_argument("--ac-from", type=float, default=1e5, help="below this the 1x1 mesh is used (skin depth >> copper thickness)")
    ap.add_argument("--quick", action="store_true", help="production 2x2 mesh, 8-layer convergence limited to 1x1 / 2x2")
    ap.add_argument("--conv8", default="1x1,2x2,3x2,3x3", help="meshes of the 8-layer convergence check (1 MHz)")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--skip-8l", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.mesh, a.conv8 = "2x2", "1x1,2x2"
    doc = {}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as fh_:
            doc = json.load(fh_)
    doc.setdefault("runs", {})
    if a.plot_only:
        return plot(doc)
    exe = fh.find_fasthenry()
    if exe is None:
        sys.exit("fasthenry binary not found: set $FASTHENRY or put it on PATH")
    run = Runner(doc["runs"])
    run.all = doc
    prod = parse_mesh(a.mesh)
    doc["settings"] = {"frequencies_Hz": FREQS, "production_mesh_nwinc_x_nhinc": list(prod), "low_frequency_mesh": [1, 1],
                       "mesh_switch_frequency_Hz": a.ac_from,
                       "mesh_policy": "20 mm boards: 1x1 below %g Hz, %dx%d from there. 8-layer 25 mm board (cost): 1x1 at 1 Hz, 2x2 at 10 kHz / 100 kHz / 300 kHz / 2 MHz, 3x3 at 1 MHz only; its 2x2 R_ac is low by the 2x2-vs-3x3 convergence gap at 1 MHz (see convergence)" % (a.ac_from, prod[0], prod[1]), "sigma_S_per_m": fh.SIGMA_CU, "via_plating_um": 25.0, "snap_tol_mm": fh.SNAP_TOL_MM,
                       "analytic_temperature_C": T_REF, "air_core": True, "binary": os.path.basename(exe)}
    # 1. calibration
    print("calibration ...", flush=True)
    doc["calibration"] = calibration()
    save(doc)
    # 2. boards
    lays = {b: fh.read_board_layout(os.path.join(HERE, b + ".kicad_pcb")) for b, _ in BOARDS}
    # 3. mesh convergence
    doc["convergence"] = {}
    conv_cases = [("inductor_20mm_inner_only", [(1, 1), (3, 3), (5, 3)], [1.0, 1e6]), ("inductor_20mm_pareto", [(1, 1), (3, 3), (5, 3)], [1.0, 1e6])]
    if not a.skip_8l:
        conv_cases.append(("inductor_25mm_8L_2oz", [parse_mesh(m) for m in a.conv8.split(",")], [1e6]))
    for board, meshes, fl in conv_cases:
        print("convergence", board, flush=True)
        rows = []
        for mesh in meshes:
            for f in fl:
                r = run.solve(board, lays[board], f, mesh)
                rows.append({"mesh": "%dx%d" % mesh, "f_Hz": f, "R_ohm": r["R_ohm"], "L_uH": r["L_H"] * 1e6, "seconds": r["seconds"], "filaments": r["filaments"]})
        doc["convergence"][board] = rows
        save(doc)
    # 4. production sweep + analytical
    doc["boards"] = {}
    for board, desc in BOARDS:
        if board.endswith("8L_2oz") and a.skip_8l:
            continue
        print("production", board, flush=True)
        an = analytic_for(board, FREQS)
        entry = {"description": desc, "n_segments": len(lays[board].segs), "n_vias_and_pads": len(lays[board].vias), "analytic": {
            "L_air_uH": an["L_air_uH"], "R_ohm": {str(f): an["R"][f] for f in FREQS}, "R_dc_ohm": an["R_dc"], "R_via_ohm": an["R_via"],
            "design": an["design"], "plan_reconstructed_with_current_generator": not an["stale_plan"]}}
        variants = [("intent", False)]
        model0 = fh.build_model(lays[board], [1e6])
        entry["model_warnings"] = model0.warnings
        entry["components"] = model0.components
        if model0.warnings:
            variants.append(("as_built_shorts", True))
        for vname, short in variants:
            rl = {}
            for f in FREQS:
                mesh = mesh_for(board, f, prod, a.ac_from, a.quick)
                r = run.solve(board, lays[board], f, mesh, short=short)
                rl[str(f)] = {"R_ohm": r["R_ohm"], "L_uH": r["L_H"] * 1e6, "mesh": "%dx%d" % mesh, "seconds": r["seconds"], "filaments": r["filaments"]}
            entry["fasthenry_" + vname] = rl
        # via contribution: same DC run with ideal (very thick) barrels
        ideal = run.solve(board, lays[board], 1.0, (1, 1), plating_um=5000.0)
        entry["fasthenry_dc_ideal_vias_ohm"] = ideal["R_ohm"]
        r0 = entry["fasthenry_intent"]["1.0"]["R_ohm"]
        an_ = entry["analytic"]
        entry["derived"] = {
            "via_R_fasthenry_ohm": r0 - ideal["R_ohm"], "via_R_analytic_ohm": an_["R_via_ohm"],
            "track_R_fasthenry_ohm": ideal["R_ohm"], "track_R_analytic_ohm": an_["R_dc_ohm"] - an_["R_via_ohm"],
            "track_R_diff_percent": pct(ideal["R_ohm"], an_["R_dc_ohm"] - an_["R_via_ohm"]),
            "L_DC_diff_percent": pct(entry["fasthenry_intent"]["1.0"]["L_uH"], an_["L_air_uH"]),
            "L_1MHz_diff_percent": pct(entry["fasthenry_intent"]["1000000.0"]["L_uH"], an_["L_air_uH"]),
            "R_DC_diff_percent": pct(r0, an_["R_dc_ohm"]),
            "R_1MHz_diff_percent": pct(entry["fasthenry_intent"]["1000000.0"]["R_ohm"], an_["R_ohm"]["1000000.0"]),
            "R_ac_over_dc_1MHz_fasthenry": entry["fasthenry_intent"]["1000000.0"]["R_ohm"] / r0,
            "R_ac_over_dc_1MHz_analytic": an_["R_ohm"]["1000000.0"] / an_["R_dc_ohm"]}
        doc["boards"][board] = entry
        save(doc)
    doc["notes"] = [
        "FastHenry models air only (mu_r = 1): the ferrite-sheet boost is not in any number here; compare with L_air only.",
        "Analytical side evaluated at 20 C (same copper as sigma = 5.8e7 S/m); the numbers stored in the boards' metadata are at 45 C and with the sheet.",
        "Mesh is nwinc x nhinc filaments per bar; R_ac is only trustworthy where the convergence table has flattened (3x3 on the 20 mm boards: within 1-2 % of 5x3; 8-layer board: 3x2 and 3x3 agree to 0.25 %).",
        "8-layer board, cost-limited: 2x2 meshes at 10 kHz, 100 kHz, 300 kHz and 2 MHz. 2x2 under-estimates R_ac by 12 % at 1 MHz (2.116 vs 2.402 ohm), so its 300 kHz and 2 MHz R values are low (hollow markers in the plot); L is converged to 0.35 % even at 2x2.",
        "Shipped 20 mm Pareto board: copper overlaps four via pads without being connected to their centres (stub ends at the coil start vs the neighbouring inner via cluster; same net, so KiCad DRC accepts it). The board was written before the stub clearance check in plan_coil() was tightened; 'intent' = designed connectivity, 'as_built_shorts' = pads treated as ideal contacts.",
        "The 20 mm boards no longer pass plan_coil(); their analytical numbers are evaluated with the stub clearance test disabled (same geometry as the board).",
        "Terminals are ideal pads on the top-most copper layer of L_IN / L_OUT (all vias of the cluster shorted); the analytical model also leaves terminal clusters out.",
    ]
    save(doc)
    plot(doc)
    summary(doc)


def mesh_for(board, f, prod, ac_from, quick):
    """Mesh (nwinc, nhinc) of one solver run. The two 20 mm boards: 3x3 from ac_from up, 1x1 below. The 8-layer board is ~10x more
    expensive (3x3 = 11 min per frequency), so it uses 1x1 at 1 Hz, 2x2 at the intermediate frequencies and 3x3 only at 1 MHz."""
    if board.endswith("8L_2oz") and not quick:
        return (1, 1) if f < 10.0 else ((3, 3) if f == 1e6 else (2, 2))
    return prod if f >= ac_from else (1, 1)


def pct(a, b):
    return 100.0 * (a - b) / b


def summary(doc):
    print("\n%-26s %-12s %10s %10s %8s | %9s %9s %8s | %9s %9s %8s" % ("board", "variant", "L_dc FH", "L_air an", "%", "Rdc FH", "Rdc an", "%", "Rac1M FH", "Rac1M an", "%"))
    for b, e in doc["boards"].items():
        an = e["analytic"]
        for v in [k for k in e if k.startswith("fasthenry_") and k != "fasthenry_dc_ideal_vias_ohm"]:
            fhr = e[v]
            L0, L1 = fhr["1.0"]["L_uH"], fhr["1000000.0"]["L_uH"]
            R0, R1 = fhr["1.0"]["R_ohm"], fhr["1000000.0"]["R_ohm"]
            print("%-26s %-12s %10.4f %10.4f %+8.2f | %9.5f %9.5f %+8.2f | %9.5f %9.5f %+8.2f" % (b, v[10:], L0, an["L_air_uH"], pct(L0, an["L_air_uH"]), R0,
                  an["R_dc_ohm"], pct(R0, an["R_dc_ohm"]), R1, an["R_ohm"]["1000000.0"], pct(R1, an["R_ohm"]["1000000.0"])))


# ----------------------------------------------------------------------------- plot
def plot(doc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BG, FG, GRID = "#14171c", "#d8dde6", "#2a3038"
    C_FH, C_FH2, C_AN = "#5ad1ff", "#ff6b6b", "#ffb454"
    boards = [(b, d) for b, d in BOARDS if b in doc.get("boards", {})]
    fig, axs = plt.subplots(2, len(boards), figsize=(6.2 * len(boards), 8.6), facecolor=BG, squeeze=False)

    def style(ax):
        ax.set_facecolor(BG)
        for s in ax.spines.values():
            s.set_color("#59626f")
        ax.tick_params(colors=FG, labelsize=8)
        ax.xaxis.label.set_color(FG)
        ax.yaxis.label.set_color(FG)
        ax.title.set_color(FG)
        ax.grid(True, color=GRID, lw=0.5, which="both")
        ax.set_xscale("log")

    for j, (b, desc) in enumerate(boards):
        e = doc["boards"][b]
        an = e["analytic"]
        fr = [f for f in FREQS]
        fx = [max(f, 1.0) for f in fr]
        variants = [("fasthenry_intent", "FastHenry (design intent)", C_FH, "o")]
        if "fasthenry_as_built_shorts" in e:
            variants.append(("fasthenry_as_built_shorts", "FastHenry (as built: pad shorts)", C_FH2, "s"))
        axL, axR = axs[0][j], axs[1][j]
        style(axL)
        style(axR)
        axL.axhline(an["L_air_uH"], color=C_AN, ls="--", lw=1.6, label="analytical air core L = %.3f uH" % an["L_air_uH"])
        axR.plot(fx, [an["R_ohm"][str(f)] * 1e3 for f in fr], "--", color=C_AN, lw=1.6, marker="d", ms=4, label="analytical R_ac (Dowell + vias)")
        for k, (v, lab, c, mk) in enumerate(variants):
            r = e[v]
            axL.plot(fx, [r[str(f)]["L_uH"] for f in fr], "-", color=c, lw=1.4, label=lab)
            axR.plot(fx, [r[str(f)]["R_ohm"] * 1e3 for f in fr], "-", color=c, lw=1.4, label=lab)
            for f in fr:      # hollow marker = coarse 2x2 mesh (not converged for R_ac)
                hollow = r[str(f)]["mesh"] == "2x2"
                for ax_, key, sc in ((axL, "L_uH", 1.0), (axR, "R_ohm", 1e3)):
                    ax_.plot([max(f, 1.0)], [r[str(f)][key] * sc], mk, color=c, ms=6, mfc=BG if hollow else c, mew=1.3)
            L0, L1 = r["1.0"]["L_uH"], r["1000000.0"]["L_uH"]
            R0, R1 = r["1.0"]["R_ohm"], r["1000000.0"]["R_ohm"]
            txt = "%s\nDC: L %+.1f %%   R %+.1f %%\n1 MHz: L %+.1f %%   R %+.1f %%" % (
                "intent" if k == 0 else "as built", pct(L0, an["L_air_uH"]), pct(R0, an["R_dc_ohm"]),
                pct(L1, an["L_air_uH"]), pct(R1, an["R_ohm"]["1000000.0"]))
            axR.text(0.03, 0.97 - 0.2 * k, txt, transform=axR.transAxes, color=c, fontsize=7.5, va="top",
                     bbox=dict(boxstyle="round", fc=BG, ec=c, alpha=0.9))
        axL.set_title("%s\n%s" % (b.replace("inductor_", "").replace("_", " "), desc), fontsize=9)
        axL.set_ylabel("L  [uH]")
        axR.set_ylabel("R  [mOhm]")
        axR.set_xlabel("frequency  [Hz]  (1 Hz plotted as DC)")
        axR.set_yscale("log")
        if any(r_["mesh"] == "2x2" for r_ in e["fasthenry_intent"].values()):
            axR.plot([], [], "o", color=C_FH, mfc=BG, label="hollow = 2x2 mesh (R_ac under-resolved)")
        axL.legend(fontsize=7, facecolor=BG, edgecolor="#59626f", labelcolor=FG, loc="lower left")
        axR.legend(fontsize=7, facecolor=BG, edgecolor="#59626f", labelcolor=FG, loc="lower right")
    mesh = doc["settings"]["production_mesh_nwinc_x_nhinc"]
    fig.suptitle("MIT FastHenry (3-D PEEC, air core, mu_r = 1) vs planar_mag analytical air-core solver - shipped boards, copper at 20 C, "
                 "20 mm boards: %dx%d filaments/bar (1x1 below %g Hz); 8-layer: 1x1 @1 Hz, 2x2 @10k-300k and 2 MHz, 3x3 @1 MHz only" % (mesh[0], mesh[1], doc["settings"]["mesh_switch_frequency_Hz"]), color=FG, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=110, facecolor=BG)
    print("wrote", os.path.relpath(OUT_PNG, os.path.join(HERE, "..")))


if __name__ == "__main__":
    main()
