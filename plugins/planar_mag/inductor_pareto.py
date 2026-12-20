"""Planar inductor designer: DCR-vs-inductance Pareto front and max-current-vs-inductance trade-off solver.

Pure Python standard library. One coil = alternating inward / outward spirals on the allowed copper layers
(series stages x parallel layers), through-via clusters, circular or rectangular area, air core or ferrite-sheet backing
("air" / "top" / "bottom" / "both"). See inductor_layout.py for the geometry and ferrite_sheet.py for the sheet model.

Limits behind the max-current curves (the lowest one wins, and is reported):
  thermal : P_max = dT * 2 * h * A_board (both faces, h = convective + radiative coefficient), I = sqrt(P_max / R)
  trace   : IPC-2221 trace ampacity of every layer (internal 0.024, external 0.048), summed over parallel layers
  via     : IPC-2221 barrel ampacity times the vias of the cluster
  sheet   : peak sheet flux density reaches B_sat (thin-sheet lateral saturation, linear model)
DC curves use R_dc; AC curves use R_ac at f_sw (Dowell, sine rms) and I_sat / sqrt(2).
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .board_reader import BoardStack, DFM
from .ferrite_sheet import MODES, SheetSpec, mutual_loops, sheet_model, saturation_current
from .inductor_layout import Area, plan_coil, N_VIA_OPTIONS
from .physics import MU0, StackLayer, rho_cu, spiral_L_mohan, stack_ac_resistance

H_CONV = 12.0   # W/m2K, combined natural convection + radiation per face (typical still-air board)
T_AMB = 25.0
CONVENTIONS = [
    "rectangular turns -> equivalent round filaments of equal area (corrected by a Mohan octagon/circle shape factor)",
    "constant-mu_r laterally infinite ferrite sheet, B_sat check is linear and conservative; sheet loss not modelled",
    "parallel layers share current equally; terminal via cluster resistance not included",
    "thermal limit uses the coil area as heat-spreading area on both faces (h = %.0f W/m2K)" % H_CONV,
    "k-coil split: coils far enough apart that their mutual coupling is neglected",
]


def shape_factor(plan) -> float:
    """Inductance correction of rectangular coils relative to the equal-area round-filament model (1 for circular)."""
    if plan["shape"] == "circular":
        return 1.0
    ao, ai = plan["a_out_area_mm2"], plan["a_in_area_mm2"]
    so, si = math.sqrt(ao) * 1e-3, math.sqrt(ai) * 1e-3
    do, di = 2 * math.sqrt(ao / math.pi) * 1e-3, 2 * math.sqrt(ai / math.pi) * 1e-3
    n = plan["N"]
    if si <= 0 or di <= 0:
        return 1.0
    return spiral_L_mohan(n, so, si, "octagon") / spiral_L_mohan(n, do, di, "circle")


def _self_loop(a, r_eq):
    return MU0 * a * (math.log(8.0 * a / r_eq) - 2.0)


def air_inductance(plan, stack: BoardStack, used: Sequence[int], p_par: int):
    """Air-core terminal inductance [H] from all-turn filament sums (Neumann with elliptic mutuals)."""
    a = [r for r in plan["radii_m"]]
    t_of = lambda i: stack.cu_mm[i] * 1e-3
    w = plan["w"] * 1e-3
    zs = [stack.z_m(i) for i in used]
    cache = {}

    def S(delta):
        key = round(delta, 10)
        if key not in cache:
            tot = 0.0
            for x in a:
                for y in a:
                    tot += mutual_loops(x, y, delta)
            cache[key] = tot
        return cache[key]

    off0 = 0.0
    for i, x in enumerate(a):
        for j, y in enumerate(a):
            if i != j:
                off0 += mutual_loops(x, y, 1e-9)
    tot = 0.0
    for ii, li in enumerate(used):
        diag = sum(_self_loop(x, 0.2235 * (w + t_of(li))) for x in a)
        for jj, lj in enumerate(used):
            tot += (off0 + diag) if ii == jj else S(abs(zs[ii] - zs[jj]))
    return tot / (p_par * p_par) * shape_factor(plan)


def via_resistance(stack: BoardStack, dfm: DFM, T):
    tp = dfm.plating_um * 1e-6
    d = dfm.via_drill * 1e-3
    return rho_cu(T) * stack.thickness_mm * 1e-3 / (math.pi * (d + tp) * tp)


def ipc_current(w_mm, t_mm, internal, dT):
    A = w_mm * t_mm * 1550.0   # mil^2
    return (0.024 if internal else 0.048) * dT ** 0.44 * A ** 0.725


def via_ampacity(dfm: DFM, n_via):
    A = math.pi * (dfm.via_drill + dfm.plating_um * 1e-3) * dfm.plating_um * 1e-3 * 1550.0
    return n_via * 0.024 * dfm.dT ** 0.44 * A ** 0.725


def design_resistance(plan, stack, used, p_par, dfm, f_sw, T):
    """(R_dc, R_ac) [ohm] at the terminals including via barrels."""
    n_s = plan["n_s"]
    length = (sum(plan["turn_len_mm"]) + plan["stub_mm"]) * 1e-3
    layers = []
    for li in used:
        layers.append(StackLayer("P", plan["N"], plan["w"] * 1e-3, stack.cu_mm[li] * 1e-3, length, plan["p"] * 1e-3, 1))
    res = stack_ac_resistance(layers, {"P": 1.0}, {"P": p_par}, f_sw, T)["P"]
    n_links = n_s // 2 + (n_s // 2 - 1)
    Rv = n_links * via_resistance(stack, dfm, T) / plan["n_via"]
    return res["Rdc"] + Rv, res["Rac"] + Rv


@dataclass
class Spec:
    area: Area
    stack: BoardStack = field(default_factory=BoardStack.jlcpcb_4layer)
    dfm: DFM = field(default_factory=DFM)
    sheet: SheetSpec = field(default_factory=SheetSpec)
    allowed: Optional[List[str]] = None      # layer names usable for the coil (None = all)
    f_sw: float = 1.0e6
    k: int = 1                               # number of equal coils in series (each in area / k)
    thermal_area_mm2: Optional[float] = None

    def allowed_idx(self):
        names = self.allowed or self.stack.names
        return sorted(self.stack.index(n) for n in names)


def arrangements(spec: Spec, max_stages=8, max_par=2):
    """(n_s, p, placement, used layer indices) options: even stage count, p parallel layers per stage."""
    A = spec.allowed_idx()
    K = len(A)
    out = []
    for n_s in range(2, max_stages + 1, 2):
        for p in range(1, max_par + 1):
            m = n_s * p
            if m > K:
                continue
            pl = ["top"] if m == K else ["top", "bottom"]
            for place in pl:
                used = A[:m] if place == "top" else A[K - m:]
                out.append((n_s, p, place, used))
    return out


def evaluate(spec: Spec, N, w, s, rho_h, n_via, arr, with_sheet=True, n_probe=9):
    """All backing modes of one design; returns a list of records (one per mode) or [] when infeasible."""
    n_s, p, place, used = arr
    ar = spec.area.scaled(1.0 / math.sqrt(spec.k)) if spec.k > 1 else spec.area
    plan = plan_coil(ar, w, s, N, rho_h, n_s, n_via, spec.dfm)
    if plan is None:
        return []
    T = T_AMB + spec.dfm.dT
    Lair = air_inductance(plan, spec.stack, used, p)
    Rdc, Rac = design_resistance(plan, spec.stack, used, p, spec.dfm, spec.f_sw, T)
    Lair_tot = spec.k * Lair
    sf = shape_factor(plan)
    A_th = (spec.thermal_area_mm2 or spec.area.area_mm2) * 1e-6
    Pmax = spec.dfm.dT * 2.0 * H_CONV * A_th
    # trace / via caps
    stage_layers = [used[j * p:(j + 1) * p] for j in range(n_s)]
    I_trace = min(sum(ipc_current(w, spec.stack.cu_mm[li], 0 < li < spec.stack.n - 1, spec.dfm.dT) for li in st)
                  for st in stage_layers)
    I_via = via_ampacity(spec.dfm, n_via)
    I_cap = min(I_trace, I_via)
    cap_tag = "trace" if I_trace <= I_via else "via"
    mods = {}
    if with_sheet:
        lay = [spec.stack.sheet_distances_m(li, spec.sheet.adhesive_mm) for li in used]
        amax = max(plan["radii_m"])
        probes = [f * amax for f in [0.1 + 1.5 * i / (n_probe - 1) for i in range(n_probe)]]
        sm = sheet_model(plan["radii_m"], lay, p, spec.sheet, r_probe_m=probes)
    out = []
    for mode in MODES:
        if mode == "air":
            L = Lair
            I_sat = float("inf")
            boost = 1.0
        else:
            if not with_sheet:
                continue
            L = Lair + sf * sm["dL"][mode]
            I_sat = saturation_current(sm["B_per_A"][mode], spec.sheet)
            boost = L / Lair
        rec = {"mode": mode, "L_uH": spec.k * L * 1e6, "L_air_uH": Lair_tot * 1e6, "boost": boost,
               "R_dc_mohm": spec.k * Rdc * 1e3, "R_ac_mohm": spec.k * Rac * 1e3, "I_sat_A": I_sat}
        for kind, R in (("dc", Rdc), ("ac", Rac)):
            I_th = math.sqrt(Pmax / (spec.k * R))
            I_s = I_sat if kind == "dc" else I_sat / math.sqrt(2.0)
            lims = {"thermal": I_th, cap_tag: I_cap, "sheet": I_s}
            tag = min(lims, key=lims.get)
            rec["I_%s_A" % kind] = lims[tag]
            rec["lim_%s" % kind] = tag
            rec["I_th_%s_A" % kind] = I_th
        rec.update({"N": N, "w": w, "s": s, "rho_h": rho_h, "n_via": n_via, "n_s": n_s, "p": p, "placement": place,
                    "layers": [spec.stack.names[i] for i in used], "k": spec.k, "shape": spec.area.shape,
                    "I_trace_A": I_trace, "I_via_A": I_via, "area_mm2": spec.area.area_mm2,
                    "B_per_A_T": (sm["B_per_A"][mode] if mode != "air" and with_sheet else 0.0)})
        out.append(rec)
    return out


FAST = {"N": (4, 6, 9, 13, 18), "w": (0.15, 0.25, 0.45), "s": (0.14, 0.2), "rho_h": (0.25,), "n_via": (2, 4)}
STD = {"N": (3, 4, 5, 6, 8, 10, 13, 16, 20), "w": (0.15, 0.2, 0.3, 0.45, 0.7), "s": (0.14, 0.2, 0.3),
       "rho_h": (0.2, 0.4), "n_via": (2, 4)}


def sweep(spec: Spec, grid=None, with_sheet=True, max_stages=8, max_par=2):
    """Evaluate every design on the grid and every arrangement. Returns flat list of records."""
    g = grid or STD
    recs = []
    arrs = arrangements(spec, max_stages, max_par)
    for arr in arrs:
        for N in g["N"]:
            for w in g["w"]:
                for s in g["s"]:
                    for rho in g["rho_h"]:
                        for nv in g["n_via"]:
                            recs.extend(evaluate(spec, N, w, s, rho, nv, arr, with_sheet))
    return recs


def pareto_front(recs, mode, y="R_dc_mohm"):
    """Non-dominated records of one backing mode: maximise L, minimise y (default DCR)."""
    pts = sorted((r for r in recs if r["mode"] == mode), key=lambda r: (-r["L_uH"], r[y]))
    out, best = [], float("inf")
    for r in pts:
        if r[y] < best - 1e-12:
            out.append(r)
            best = r[y]
    return sorted(out, key=lambda r: r["L_uH"])


def imax_front(recs, mode, key="I_dc_A"):
    """Upper envelope of max current vs inductance: maximise both L and I."""
    pts = sorted((r for r in recs if r["mode"] == mode), key=lambda r: (-r["L_uH"], -r[key]))
    out, best = [], -1.0
    for r in pts:
        if r[key] > best + 1e-12:
            out.append(r)
            best = r[key]
    return sorted(out, key=lambda r: r["L_uH"])


def dominates(a, b, y="R_dc_mohm"):
    return a["L_uH"] >= b["L_uH"] and a[y] <= b[y] and (a["L_uH"] > b["L_uH"] or a[y] < b[y])


def interp_front(front, L, key):
    """Value of a front (sorted by L ascending) at inductance L: the best record with L_uH >= L."""
    c = [r for r in front if r["L_uH"] >= L]
    if not c:
        return None
    return max(c, key=lambda r: r[key]) if key.startswith("I_") else min(c, key=lambda r: r[key])
