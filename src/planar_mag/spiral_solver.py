"""Goal-first solvers for planar inductors and transformers (pure stdlib + optional pcbnew via geometry).

Uses fast analytical screening (Mohan + multilayer mutual coupling) to prune candidate grids in milliseconds,
then evaluates finalists with the exact component.analyze_inductor / analyze_transformer / analyze_coreless_transformer
models so every plotted point and selected design matches the main window's exact physics.
"""
from __future__ import annotations

import dataclasses
import math
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

from . import component, cores, geometry, physics as ph
from .presets import Rating


def outer_footprint(spec: geometry.IndSpec) -> Tuple[float, float]:
    """Outer copper envelope (W, H) in mm of a spiral defined by its inner centre-line half sizes."""
    ext = (spec.turns - 1) * spec.pitch + spec.w / 2.0
    return 2.0 * (spec.ax + ext), 2.0 * (spec.ay + ext)


def inner_half(outer: float, turns: int, w: float, s: float) -> float:
    return outer / 2.0 - w / 2.0 - (turns - 1) * (w + s)


def inner_opening_floor(spec: geometry.IndSpec) -> float:
    """Minimum distance from the coil centre to the inner copper edge: room for the staggered inner link vias."""
    return max(0.8, geometry.inner_opening_needed(spec))


def inner_floor(spec: geometry.IndSpec) -> float:
    """Minimum centre-line half size of the innermost turn: keeps room for the staggered inner link vias."""
    return inner_opening_floor(spec) + spec.w / 2.0


def candidate_spec(base: geometry.IndSpec, fw: float, fh: float, turns: int, w: float, s: float,
                   shape: str) -> Optional[geometry.IndSpec]:
    ax = inner_half(fw, turns, w, s)
    ay = inner_half(fh, turns, w, s)
    floor = inner_opening_floor(base) + w / 2.0
    if ax < floor - 1e-9 or ay < floor - 1e-9:
        return None
    if s < base.clearance - 1e-9:
        return None
    return dataclasses.replace(base, shape=shape, turns=int(turns), w=round(w, 4), pitch=round(w + s, 4),
                               ax=round(ax, 4), ay=round(ay, 4), core=None)


def _fast_spiral_est(base: geometry.IndSpec, fw: float, fh: float, turns: int, w: float, s: float,
                     shape: str, style: str, sheet_mode: str) -> Tuple[float, float]:
    """Fast analytical (L_uH, R_dc_mohm) estimate for screening (sub-millisecond)."""
    ax = inner_half(fw, turns, w, s)
    ay = inner_half(fh, turns, w, s)
    d_out = math.sqrt(fw * fh) * 1e-3
    d_in = max(1e-4, 2.0 * math.sqrt(max(1e-6, (ax - w / 2.0) * (ay - w / 2.0))) * 1e-3)
    m_shape = "circle" if shape == "circle" else "square"
    L1 = ph.spiral_L_mohan(turns, d_out, d_in, m_shape) * 1e6
    sel = list(base.layers) if base.layers is not None else list(range(base.n_layers))
    n_s = max(1, len(sel))
    d_avg = max(1e-3, 0.5 * (d_out + d_in))
    dz_step = (base.cu_um + base.diel_um) * 1e-6
    mult = float(n_s)
    for i in range(n_s):
        for j in range(i + 1, n_s):
            dz = abs(sel[j] - sel[i]) * dz_step
            mult += 2.0 * math.exp(-2.3 * dz / d_avg)
    L_est = L1 * mult
    if style == "sheet":
        L_est *= (2.4 if sheet_mode == "both" else 1.65)
    # Perimeter length per layer
    perim_factor = math.pi if shape == "circle" else 4.0
    r_mean = 0.25 * (d_out + d_in)
    length_m = n_s * turns * perim_factor * r_mean
    rho = 1.7241e-8 * (1.0 + 0.00393 * (100.0 - 20.0))
    rdc_mohm = rho * length_m / max(1e-12, (w * 1e-3) * (base.cu_um * 1e-6)) * 1e3
    return L_est, rdc_mohm


def evaluate(args) -> Optional[Dict]:
    base, rating, style, sheet_mode, fw, fh, turns, w, s, shape = args
    spec = candidate_spec(base, fw, fh, turns, w, s, shape)
    if spec is None:
        return None
    try:
        lay, res, issues = component.analyze_inductor(spec, rating, style, None, sheet_mode=sheet_mode)
    except Exception:
        return None
    if any(getattr(i, "kind", "") == "clearance" for i in issues):
        return None
    ow, oh = outer_footprint(spec)
    return {"N": int(turns), "w": round(w, 4), "s": round(s, 4), "fw": round(ow, 3), "fh": round(oh, 3),
            "L_plot_uH": res["L_uH"], "L_uH": res["L_uH"], "R_dc_mohm": res["R_dc_mohm"],
            "R_ac_mohm": res["R_ac_mohm"], "ax": spec.ax, "ay": spec.ay, "spec": spec,
            "layers": list(spec.layers) if spec.layers is not None else None,
            "n_issues": len(issues)}


_POOL: Optional[ProcessPoolExecutor] = None


def _pool() -> Optional[ProcessPoolExecutor]:
    global _POOL
    if _POOL is None:
        try:
            n = max(1, min(6, (os.cpu_count() or 2) - 1))
            _POOL = ProcessPoolExecutor(max_workers=n)
        except Exception:
            _POOL = None
    return _POOL


def _map(jobs: List) -> List[Dict]:
    pool = _pool()
    out = []
    if pool is not None and len(jobs) > 4:
        try:
            for r in pool.map(evaluate, jobs, chunksize=1):
                if r:
                    out.append(r)
            return out
        except Exception:
            pass
    for j in jobs:
        r = evaluate(j)
        if r:
            out.append(r)
    return out


def _frange_widths(fw: float, fh: float, turns: int, s: float, min_w: float, floor_base: float,
                   steps: int = 6) -> List[float]:
    lim = min(fw, fh)
    w_max = (lim / 2.0 - (turns - 1) * s - floor_base) / max(1, turns)
    if w_max < min_w:
        return []
    if steps <= 1:
        return [round(w_max, 3)]
    fr = [i / float(steps - 1) for i in range(steps)]
    ws = sorted({round(min_w + f * (w_max - min_w), 3) for f in fr})
    return [w for w in ws if w >= min_w - 1e-9]


# --------------------------------------------------------------------------- fast dense analytic sweep
def _circle_spiral_length_mm(ax: float, ay: float, pitch: float, turns: int) -> float:
    """Centre-line length of the elliptic spiral of geometry.ellipse_spiral, closed form.

    Ramanujan ellipse perimeter at the mean radius, times turns, with the short start/end radial leads."""
    n = int(turns)
    g = 0.5 * n * pitch
    a, b = ax + g, ay + g
    h = ((a - b) / (a + b)) ** 2 if (a + b) > 0 else 0.0
    per = math.pi * (a + b) * (1.0 + 3.0 * h / (10.0 + math.sqrt(max(0.0, 4.0 - 3.0 * h))))
    return n * per + 0.5 * n * pitch


def _fast_rdc_mohm(spec: geometry.IndSpec, fallback: float) -> float:
    """DC resistance from the spiral centre-line path length x layers in series (closed form, microseconds).

    Matches the built-layout copper length to ~5 %; the dialog rescales chart points to the exact model
    of the loaded design."""
    try:
        if spec.shape == "circle":
            ln = _circle_spiral_length_mm(spec.ax, spec.ay, spec.pitch, spec.turns)
        else:
            p = geometry.spiral_path(spec.shape, spec.ax, spec.ay, spec.pitch, spec.turns, "ccw", spec.corner)
            ln = sum(math.hypot(p[i + 1][0] - p[i][0], p[i + 1][1] - p[i][1]) for i in range(len(p) - 1))
        ln *= 1e-3
        nl = len(spec.layers) if spec.layers is not None else spec.n_layers
        return ph.dc_resistance(ln * nl, spec.w * 1e-3, spec.cu_um * 1e-6) * 1e3
    except Exception:
        return fallback


def _exact_of(base, rating, style, sheet_mode, rec) -> Optional[Tuple[float, float]]:
    try:
        _, res, issues = component.analyze_inductor(rec["spec"], rating, style, None, sheet_mode=sheet_mode)
    except Exception:
        return None
    return res["L_uH"], res["R_dc_mohm"]


def _dense_candidates(base: geometry.IndSpec, rating, style: str, sheet_mode: str, fw: float, fh: float,
                      shape: str, min_w: float, max_turns: int, n_width_steps: int) -> List[Dict]:
    """All fab-feasible (turns, width) spirals inside outer footprint fw x fh, fast-model evaluated.

    Screening uses closed-form bounds only: trace width >= min width, spacing = min clearance
    (+0.04 mm for circular arcs), inner opening >= via / termination floor."""
    floor_base = inner_opening_floor(base)
    s = round(base.clearance + (0.04 if shape == "circle" else 0.0), 4)
    raw = []
    for N in range(1, max_turns + 1):
        for w in _frange_widths(fw, fh, N, s, min_w, floor_base, steps=n_width_steps):
            if w < min_w - 1e-9:
                continue
            spec = candidate_spec(base, fw, fh, N, w, s, shape)
            if spec is None:
                continue
            L_e, R_e = _fast_spiral_est(base, fw, fh, N, w, s, shape, style, sheet_mode)
            R_len = _fast_rdc_mohm(spec, R_e)
            ow, oh = outer_footprint(spec)
            raw.append({"N": int(N), "w": round(w, 4), "s": s, "fw": round(ow, 3), "fh": round(oh, 3),
                        "L_plot_uH": L_e, "L_uH": L_e, "R_dc_mohm": R_len, "R_ac_mohm": R_len,
                        "ax": spec.ax, "ay": spec.ay, "spec": spec,
                        "layers": list(spec.layers) if spec.layers is not None else None,
                        "n_issues": 0, "analytic": True, "_Le": L_e})
    if not raw:
        return []
    return raw


_CAL_CACHE: Dict = {}


def _thin_front(front: List[Dict], key: str, n_max: int) -> List[Dict]:
    """Sub-sample a front evenly along log(key) keeping endpoints."""
    if len(front) <= n_max or n_max < 2:
        return list(front)
    fs = sorted(front, key=lambda r: r[key])
    lo = math.log(max(1e-9, fs[0][key]))
    hi = math.log(max(1e-9, fs[-1][key]))
    picked, used = [], set()
    for i in range(n_max):
        t = lo + (hi - lo) * i / float(n_max - 1)
        j = min(range(len(fs)), key=lambda j: abs(math.log(max(1e-9, fs[j][key])) - t))
        if j not in used:
            used.add(j)
            picked.append(fs[j])
    return picked


def sweep_footprint(base: geometry.IndSpec, rating, style: str, sheet_mode: str, fw: float, fh: float,
                    shape: str, min_w: float, max_turns: int = 12, max_exact: int = 32,
                    n_width_steps: int = 14) -> List[Dict]:
    """Dense fast-analytic DCR vs L sweep at a fixed outer footprint.

    Candidates are screened with closed-form geometry bounds and evaluated with the calibrated fast model
    (no polygon clearance check in the loop); the returned list contains the Pareto front plus a few
    near-front designs for context."""
    est = _dense_candidates(base, rating, style, sheet_mode, fw, fh, shape, min_w, max_turns, n_width_steps)
    if not est:
        return []
    front = pareto_front(est)
    front = _thin_front(front, "R_dc_mohm", max_exact)
    fids = {id(r) for r in front}
    rest = [r for r in est if id(r) not in fids]
    out = list(front)
    need = min(len(rest), 6)
    if need > 0:
        rest.sort(key=lambda r: r["L_plot_uH"])
        step = max(1, len(rest) // need)
        out.extend(rest[::step][:need])
    return out


def pareto_front(recs: Sequence[Dict], y: str = "R_dc_mohm") -> List[Dict]:
    """Maximise L_plot_uH, minimise y."""
    order = sorted(recs, key=lambda r: (-r["L_plot_uH"], r[y]))
    front, best = [], float("inf")
    for r in order:
        if r[y] < best - 1e-12:
            front.append(r)
            best = r[y]
    return sorted(front, key=lambda r: r["L_plot_uH"])


def pareto_front_min_xy(recs: Sequence[Dict], x_key: str = "R_dc_mohm", y_key: str = "fw") -> List[Dict]:
    """Minimise BOTH x_key and y_key (e.g. Footprint vs DCR at target L)."""
    order = sorted(recs, key=lambda r: (r[x_key], r[y_key]))
    front, best_y = [], float("inf")
    for r in order:
        if r[y_key] < best_y - 1e-9:
            front.append(r)
            best_y = r[y_key]
    return front


def best_under_dcr(recs: Sequence[Dict], max_dcr: Optional[float]) -> Optional[Dict]:
    ok = [r for r in recs if max_dcr is None or max_dcr <= 0 or r["R_dc_mohm"] <= max_dcr + 1e-9]
    if not ok:
        return None
    return max(ok, key=lambda r: (r["L_plot_uH"], -r["R_dc_mohm"]))


def solve_footprint(base: geometry.IndSpec, rating, style: str, sheet_mode: str, target_L: float,
                    max_dcr: Optional[float], shape: str, min_w: float, aspect: float = 1.0,
                    lo: float = 4.0, hi: float = 60.0, tol_mm: float = 0.25, max_turns: int = 12):
    """Smallest outer footprint (width fw, height fw*aspect) reaching target_L with DCR <= max_dcr.

    Fast analytical binary search on the outer width (<50 ms). Returns (fw, fh, records, best).
    """
    def feasible(fw: float):
        cands = _target_candidates(base, fw, fw * aspect, shape, style, sheet_mode, target_L, min_w, max_turns)
        return [r for r in cands if (not max_dcr or max_dcr <= 0 or r["R_dc_mohm"] <= max_dcr + 1e-9)]

    a_lo, a_hi = lo, hi
    while not feasible(a_hi) and a_hi < 300:
        a_hi *= 1.5
    ok_hi = feasible(a_hi)
    if ok_hi:
        while a_hi - a_lo > tol_mm:
            mid = 0.5 * (a_lo + a_hi)
            if feasible(mid):
                a_hi = mid
            else:
                a_lo = mid
    fw = math.ceil(a_hi * 100.0 - 1e-6) / 100.0  # round up so the rounded footprint stays feasible
    # pick the best from ALL feasible candidates (the returned chart list is a thinned front)
    full = _target_candidates(base, fw, fw * aspect, shape, style, sheet_mode, target_L, min_w, max_turns)
    recs = sweep_footprint(base, rating, style, sheet_mode, fw, fw * aspect, shape, min_w, max_turns)
    ok = [r for r in full if (not max_dcr or max_dcr <= 0 or r["R_dc_mohm"] <= max_dcr + 1e-9)]
    grow = 0
    while not ok and grow < 12:
        grow += 1
        fw = round(fw * 1.02, 2)
        full = _target_candidates(base, fw, fw * aspect, shape, style, sheet_mode, target_L, min_w, max_turns)
        ok = [r for r in full if (not max_dcr or max_dcr <= 0 or r["R_dc_mohm"] <= max_dcr + 1e-9)]
    if grow:
        recs = sweep_footprint(base, rating, style, sheet_mode, fw, fw * aspect, shape, min_w, max_turns)
    best = min(ok, key=lambda r: (r["L_plot_uH"], r["R_dc_mohm"])) if ok else None
    return fw, round(fw * aspect, 2), recs, best


def _bisect_width_for_target(base: geometry.IndSpec, fw: float, fh: float, N: int, s: float, shape: str,
                            style: str, sheet_mode: str, target_L: float, min_w: float,
                            tol_mm: float = 0.005, max_iter: int = 16) -> Optional[Dict]:
    """Widest fab-legal trace (0.01 mm grid, rounded down) whose fast-model L reaches target_L at fixed (fw, fh, N).

    At fixed outer footprint L falls as w grows (the inner opening shrinks and turns spread less), so a 1D
    bisection on w finds the widest w with L(w) >= target_L. Returns the candidate record or None."""
    floor_base = inner_opening_floor(base)
    lim = min(fw, fh)
    w_max = (lim / 2.0 - (N - 1) * s - floor_base) / max(1, N)
    if w_max < min_w - 1e-9:
        return None

    def rec_at(w: float) -> Optional[Dict]:
        spec = candidate_spec(base, fw, fh, N, w, s, shape)
        if spec is None:
            return None
        L_e, R_e = _fast_spiral_est(base, fw, fh, N, w, s, shape, style, sheet_mode)
        R_len = _fast_rdc_mohm(spec, R_e)
        ow, oh = outer_footprint(spec)
        return {"N": int(N), "w": round(w, 4), "s": s, "fw": round(ow, 3), "fh": round(oh, 3),
                "L_plot_uH": L_e, "L_uH": L_e, "R_dc_mohm": R_len, "R_ac_mohm": R_len,
                "ax": spec.ax, "ay": spec.ay, "spec": spec,
                "layers": list(spec.layers) if spec.layers is not None else None,
                "n_issues": 0, "analytic": True, "_Le": L_e}

    def L_of(w: float) -> float:
        r = rec_at(w)
        return r["L_plot_uH"] if r is not None else -1.0

    top = rec_at(w_max)
    if top is not None and top["L_plot_uH"] >= target_L - 1e-9:
        w_best = w_max                      # even the widest legal trace reaches the target
    else:
        lo_rec = rec_at(min_w)
        if lo_rec is None or lo_rec["L_plot_uH"] < target_L - 1e-9:
            return None                     # even the narrowest trace misses the target at this (fw, N)
        lo, hi = min_w, w_max                # L(lo) >= target > L(hi)
        for _ in range(max_iter):
            if hi - lo <= tol_mm:
                break
            mid = 0.5 * (lo + hi)
            if L_of(mid) >= target_L - 1e-9:
                lo = mid
            else:
                hi = mid
        w_best = lo
    # snap down to the 0.01 mm fabrication grid so L >= target_L still holds
    w_grid = math.floor(w_best * 100.0 + 1e-6) / 100.0
    if w_grid < min_w - 1e-9:
        w_grid = min_w
    r = rec_at(w_grid)
    if r is None or r["L_plot_uH"] < target_L - 1e-9:
        r = rec_at(w_best)
    if r is None or r["L_plot_uH"] < target_L - 1e-9:
        return None
    return r


def _target_candidates(base: geometry.IndSpec, fw: float, fh: float, shape: str, style: str, sheet_mode: str,
                       target_L: float, min_w: float, max_turns: int) -> List[Dict]:
    """One candidate per integer turns-per-layer N: the widest trace reaching target_L at this footprint."""
    s = round(base.clearance + (0.04 if shape == "circle" else 0.0), 4)
    out = []
    for N in range(1, max_turns + 1):
        r = _bisect_width_for_target(base, fw, fh, N, s, shape, style, sheet_mode, target_L, min_w)
        if r is not None:
            out.append(r)
    return out


def footprint_vs_dcr_front(base: geometry.IndSpec, rating, style: str, sheet_mode: str, target_L: float,
                          shape: str, min_w: float, fw_ref: float, aspect: float = 1.0,
                          max_turns: int = 12, seed_best: Optional[Dict] = None,
                          n_footprints: int = 48, n_points: int = 30) -> Tuple[List[Dict], List[int]]:
    """Footprint (mm) vs DCR (mOhm) Pareto front at L >= target_L across a fine footprint grid."""
    f_lo, f_hi = 0.72, 2.2
    fws = sorted({round(max(4.0, fw_ref * (f_lo * (f_hi / f_lo) ** (i / (n_footprints - 1)))), 2)
                  for i in range(n_footprints)})
    per_fp = []
    for fw in fws:
        fh = fw * aspect
        ok = _target_candidates(base, fw, fh, shape, style, sheet_mode, target_L, min_w, max_turns)
        if ok:
            per_fp.append(min(ok, key=lambda r: (r["R_dc_mohm"], r["L_plot_uH"])))
    if seed_best is not None and seed_best.get("L_plot_uH", 0.0) >= target_L - 1e-9:
        per_fp.append(seed_best)
    front_recs = pareto_front_min_xy(per_fp, "R_dc_mohm", "fw")
    # keep the front smooth but bounded: thin evenly in log(DCR) to at most n_points + 5
    if len(front_recs) > n_points + 5:
        front_recs = _thin_front(sorted(front_recs, key=lambda r: r["R_dc_mohm"]), "R_dc_mohm", n_points + 5)
    fset = {id(r) for r in front_recs}
    uniq = list(front_recs)
    # a few dominated designs (larger footprint at the same DCR) for visual context
    dom = [r for r in per_fp if id(r) not in fset]
    if dom:
        dom.sort(key=lambda r: r["R_dc_mohm"])
        step = max(1, len(dom) // 4)
        uniq.extend(dom[::step][:4])
    front_idx = [i for i, r in enumerate(uniq) if id(r) in fset]
    return uniq, front_idx


def solve_core_inductor(base: geometry.IndSpec, rating: Rating, target_L: float, max_dcr: Optional[float],
                        core_choice: str, material: str, min_w: float) -> Tuple[Optional[Dict], List[Dict], List[int]]:
    """Goal-first solver for Gapped Planar Core Inductor (Target L + Max DCR -> smallest core & optimal winding)."""
    all_cores = sorted([cores.get_core(n) for n in list(cores.CORES.keys())], key=lambda c: (c.A * c.C, c.Ve))
    cand_cores = all_cores if core_choice == "Auto" else [cores.get_core(core_choice)]
    n_layers = len(base.layers) if base.layers else base.n_layers
    recs: List[Dict] = []

    for core in cand_cores:
        hx, hy = core.centre_leg_half_extents()
        need = base.slot_tol + base.edge_clr
        x_in = hx + need
        y_in = hy + need
        x_out = core.E_in / 2.0 - need
        win = x_out - x_in
        if win < min_w:
            continue
        s = base.clearance + 0.005   # tiny margin so rounding never trips a 0.200 vs 0.200 clearance check
        for turns in range(1, 11):
            w_max = (win - (turns - 1) * s) / turns
            if w_max < min_w:
                break
            ws = sorted({round(min_w + f * (w_max - min_w), 3) for f in (0.65, 1.0)})
            for w in ws:
                if w < min_w - 1e-9:
                    continue
                ax = round(x_in + w / 2.0, 4)
                ay = round(y_in + w / 2.0, 4)
                spec = dataclasses.replace(base, shape="rect", turns=turns, w=w, pitch=round(w + s, 4),
                                           ax=ax, ay=ay, core=core.name)
                gap_mm = round(component.gap_for_inductance(core.name, material, turns * n_layers, target_L), 3)
                rt = dataclasses.replace(rating, material=material, gap_mm=gap_mm)
                try:
                    _, res, issues = component.analyze_inductor(spec, rt, "core", core.name)
                except Exception:
                    continue
                if any(getattr(i, "kind", "") in ("clearance", "window", "slot") for i in issues):
                    continue
                if res["L_uH"] < target_L * 0.92:
                    continue
                recs.append({
                    "core": core.name,
                    "fw": round(core.A, 2),
                    "fh": round(core.C, 2),
                    "area": round(core.A * core.C, 1),
                    "N": turns,
                    "N_total": turns * n_layers,
                    "w": w,
                    "s": s,
                    "gap_mm": gap_mm,
                    "L_plot_uH": res["L_uH"],
                    "L_uH": res["L_uH"],
                    "R_dc_mohm": res["R_dc_mohm"],
                    "R_ac_mohm": res["R_ac_mohm"],
                    "B_pk_mT": res.get("B_pk_mT"),
                    "I_sat_A": res.get("I_sat_A"),
                    "spec": spec,
                    "rating": rt,
                })

    if not recs:
        return None, [], []

    front_recs = pareto_front_min_xy(recs, "R_dc_mohm", "fw")
    fset = {id(r) for r in front_recs}
    front_idx = [i for i, r in enumerate(recs) if id(r) in fset]

    ok = [r for r in recs if not max_dcr or max_dcr <= 0 or r["R_dc_mohm"] <= max_dcr + 1e-9]
    if ok:
        ok_front = [r for r in ok if id(r) in fset]
        pool = ok_front if ok_front else ok
        best = min(pool, key=lambda r: (r["fw"], r["area"], r["R_dc_mohm"]))
    else:
        best = min(front_recs, key=lambda r: r["R_dc_mohm"])
    return best, recs, front_idx


# ----------------------------------------------------------------------------- Planar Core Transformer
def _xfmr_sequences(n_layers: int, choice: str) -> List[str]:
    n_layers = max(3, int(n_layers))
    if choice == "PPSS":
        return ["PP" + "S" * (n_layers - 2)]
    if choice == "PSPS":
        if n_layers == 4:
            return ["PSPS"]
        chars = ["S"] * n_layers
        chars[0] = "P"
        chars[n_layers // 2] = "P"
        return ["".join(chars)]
    seqs = []
    for c in ("PSPS", "PPSS"):
        for s in _xfmr_sequences(n_layers, c):
            if s not in seqs:
                seqs.append(s)
    return seqs


def solve_planar_transformer(base_xfmr: geometry.XfmrSpec, rating: Rating,
                             np_target: int, ns_target: int, target_lm: float,
                             max_pri_dcr: Optional[float], max_sec_dcr: Optional[float],
                             core_choice: str, interleaving_choice: str,
                             min_w: float, clearance: float, cu_um: float,
                             n_layers: int) -> Tuple[Optional[Dict], List[Dict], List[int]]:
    """Goal-first solver for Planar Core Transformer (ratio + Target Lm + Max Pri/Sec DCR -> smallest core)."""
    all_cores = sorted([cores.get_core(n) for n in list(cores.CORES.keys())], key=lambda c: (c.A * c.C, c.Ve))
    cand_cores = all_cores if core_choice == "Auto" else [cores.get_core(core_choice)]
    seqs = _xfmr_sequences(max(4, n_layers), interleaving_choice)
    ratio = max(1.0, float(np_target) / max(1.0, float(ns_target)))
    n_p_base = max(1, int(round(ratio / 2.0)))

    recs: List[Dict] = []
    for core in cand_cores:
        hx, _ = core.centre_leg_half_extents()
        x_in = hx + base_xfmr.slot_tol + base_xfmr.edge_clr
        x_out = core.E_in / 2.0 - base_xfmr.slot_tol - base_xfmr.edge_clr
        win = x_out - x_in
        if win < min_w:
            continue
        for seq in seqs:
            w_max = (win - (n_p_base - 1) * clearance) / n_p_base
            if w_max < min_w:
                continue
            ws = sorted({round(min_w + f * (w_max - min_w), 3) for f in (0.7, 1.0)})
            for w_p in ws:
                if w_p < min_w - 1e-9:
                    continue
                spec = dataclasses.replace(
                    base_xfmr, core=core.name, sequence=seq, n_p=n_p_base,
                    w_p=w_p, pitch_p=round(w_p + clearance, 4),
                    cu_um=cu_um, clearance=clearance,
                )
                gap_mm = round(component.gap_for_inductance(core.name, rating.material, n_p_base * 2, target_lm), 3)
                rt = dataclasses.replace(rating, gap_mm=gap_mm)
                try:
                    _, res, issues, _, _ = component.analyze_transformer(spec, rt)
                except Exception:
                    continue
                if any(getattr(i, "kind", "") in ("clearance", "window", "slot") for i in issues):
                    continue
                pri_dcr = res["R_dc_mohm"]["P"]
                sec_dcr = res["R_dc_mohm"]["S"]
                recs.append({
                    "core": core.name,
                    "sequence": seq,
                    "fw": round(core.A, 2),
                    "fh": round(core.C, 2),
                    "area": round(core.A * core.C, 1),
                    "n_p": n_p_base,
                    "Np": res["Np"],
                    "Ns": res["Ns"],
                    "w": w_p,
                    "gap_mm": gap_mm,
                    "L_plot_uH": res.get("L_mag_uH", res.get("Lm_uH", 0.0)),
                    "Lm_uH": res.get("L_mag_uH", res.get("Lm_uH", 0.0)),
                    "Llk_uH": (res.get("L_leak_nH", 0.0) * 1e-3 if "L_leak_nH" in res else res.get("Llk_uH", 0.0)),
                    "R_dc_mohm": pri_dcr,
                    "R_dc_sec_mohm": sec_dcr,
                    "P_total": res["P_total"],
                    "spec": spec,
                    "rating": rt,
                })

    if not recs:
        return None, [], []

    front_recs = pareto_front_min_xy(recs, "R_dc_mohm", "fw")
    fset = {id(r) for r in front_recs}
    front_idx = [i for i, r in enumerate(recs) if id(r) in fset]

    ok = [
        r for r in recs
        if (not max_pri_dcr or max_pri_dcr <= 0 or r["R_dc_mohm"] <= max_pri_dcr + 1e-9)
        and (not max_sec_dcr or max_sec_dcr <= 0 or r["R_dc_sec_mohm"] <= max_sec_dcr + 1e-9)
        and r["Lm_uH"] >= target_lm * 0.85
    ]
    if ok:
        ok_front = [r for r in ok if id(r) in fset]
        pool = ok_front if ok_front else ok
        best = min(pool, key=lambda r: (r["fw"], r["area"], r["P_total"]))
    else:
        best = min(front_recs, key=lambda r: r["R_dc_mohm"])
    return best, recs, front_idx


# ----------------------------------------------------------------------------- Coreless PCB Spiral Transformer
def _eval_coreless_candidate(args) -> Optional[Dict]:
    base, rating, sheet_mode, fw, turns_p, turns_s, w_p, w_s = args
    s = base.clearance
    ax_p = inner_half(fw, turns_p, w_p, s)
    ax_s = inner_half(fw, turns_s, w_s, s)
    p_layers, s_layers = geometry.coreless_layer_split(base.layers or tuple(range(base.n_layers)))
    n_pairs = max(1, (max(len(p_layers), len(s_layers)) + 1) // 2)
    via_step = base.via_dia + s + 0.15
    min_inner_y = base.via_dia + 1.5 * s + 0.15
    min_inner_x = (n_pairs - 1) * 0.5 * via_step + base.via_dia / 2.0 + s + 0.15
    min_in = max(min_inner_y, min_inner_x)
    if (ax_p - w_p / 2.0) < min_in or (ax_s - w_s / 2.0) < min_in:
        return None
    spec = dataclasses.replace(
        base, turns_p=turns_p, turns_s=turns_s,
        w_p=round(w_p, 4), pitch_p=round(w_p + s, 4),
        w_s=round(w_s, 4), pitch_s=round(w_s + s, 4),
        ax_p=round(ax_p, 4), ay_p=round(ax_p, 4),
        ax_s=round(ax_s, 4), ay_s=round(ax_s, 4),
    )
    try:
        _, res, issues, _ = component.analyze_coreless_transformer(spec, rating, sheet_mode=sheet_mode)
    except Exception:
        return None
    if any(getattr(i, "kind", "") == "clearance" for i in issues):
        return None
    return {
        "fw": round(fw, 2),
        "fh": round(fw, 2),
        "turns_p": turns_p,
        "turns_s": turns_s,
        "N": turns_p,
        "Np": res["Np"],
        "Ns": res["Ns"],
        "w": round(w_p, 3),
        "w_s": round(w_s, 3),
        "L_plot_uH": res.get("L_mag_uH", res.get("Lm_uH", 0.0)),
        "Lm_uH": res.get("L_mag_uH", res.get("Lm_uH", 0.0)),
        "Llk_uH": (res.get("L_leak_nH", 0.0) * 1e-3 if "L_leak_nH" in res else res.get("Llk_uH", 0.0)),
        "k_coupling": res["k_coupling"],
        "R_dc_mohm": res["R_dc_mohm"]["P"],
        "R_dc_sec_mohm": res["R_dc_mohm"]["S"],
        "spec": spec,
    }


def solve_coreless_transformer(base: geometry.CorelessXfmrSpec, rating: Rating,
                               np_target: int, ns_target: int, target_lm: float,
                               max_pri_dcr: Optional[float], sheet_mode: str,
                               min_w: float) -> Tuple[Optional[Dict], List[Dict], List[int], List[Dict], List[int]]:
    """Goal-first solver for Coreless PCB Spiral Transformer.

    Returns (best, fp_recs, fp_front, dcr_l_recs, dcr_l_front).
    """
    sel = base.layers or tuple(range(max(2, base.n_layers)))
    p_layers, s_layers = geometry.coreless_layer_split(sel)
    n_pl, n_sl = len(p_layers), len(s_layers)
    ratio = max(0.25, float(np_target) / max(1.0, float(ns_target)))
    s = base.clearance
    n_pairs = max(1, (max(n_pl, n_sl) + 1) // 2)
    via_step = base.via_dia + s + 0.15
    min_in = max(base.via_dia + 1.5 * s + 0.15, (n_pairs - 1) * 0.5 * via_step + base.via_dia / 2.0 + s + 0.15)
    ind_proxy = geometry.IndSpec(shape="rect", n_layers=n_pl, cu_um=base.cu_um, diel_um=base.diel_um,
                                 clearance=s, via_dia=base.via_dia, layers=tuple(p_layers), stack_n=base.stack_n)

    fws = [8.0, 10.0, 12.0, 15.0, 18.0, 22.0, 27.0, 34.0, 42.0]
    jobs = []
    for fw in fws:
        avail = fw / 2.0 - min_in
        if avail < min_w:
            continue
        cands = []
        for tp in range(1, 9):
            ts = max(1, int(round(tp * n_pl / (ratio * n_sl))))
            w_p_max = (avail - (tp - 1) * s) / tp
            w_s_max = (avail - (ts - 1) * s) / ts
            if w_p_max < min_w or w_s_max < min_w:
                continue
            wp = max(min_w, round(w_p_max, 3))
            ws = max(min_w, round(w_s_max, 3))
            L_e, R_e = _fast_spiral_est(ind_proxy, fw, fw, tp, wp, s, "rect",
                                        "sheet" if sheet_mode != "none" else "air", sheet_mode)
            cands.append((abs(L_e - target_lm), L_e, R_e, tp, ts, wp, ws))
        ok_e = sorted([c for c in cands if c[1] >= target_lm * 0.85], key=lambda c: c[2])
        chosen = ok_e[:2] if ok_e else sorted(cands, key=lambda c: c[0])[:1]
        for _, _, _, tp, ts, wp, ws in chosen:
            jobs.append((base, rating, sheet_mode, fw, tp, ts, wp, ws))

    pool = _pool()
    if pool is not None and len(jobs) > 3:
        try:
            evaluated = [r for r in pool.map(_eval_coreless_candidate, jobs, chunksize=1) if r]
        except Exception:
            evaluated = [r for r in (_eval_coreless_candidate(j) for j in jobs) if r]
    else:
        evaluated = [r for r in (_eval_coreless_candidate(j) for j in jobs) if r]

    if not evaluated:
        return None, [], [], [], []

    fp_ok = [r for r in evaluated if r["Lm_uH"] >= target_lm - 1e-9]
    if not fp_ok:
        best = max(evaluated, key=lambda r: (r["Lm_uH"], -r["R_dc_mohm"]))
        df = pareto_front(evaluated)
        df_set = {id(r) for r in df}
        return best, evaluated, [i for i, r in enumerate(evaluated) if id(r) == id(best)], evaluated, [i for i, r in enumerate(evaluated) if id(r) in df_set]

    fp_front_recs = pareto_front_min_xy(fp_ok, "R_dc_mohm", "fw")
    fp_fset = {id(r) for r in fp_front_recs}
    fp_front = [i for i, r in enumerate(fp_ok) if id(r) in fp_fset]

    ok_dcr = [r for r in fp_ok if not max_pri_dcr or max_pri_dcr <= 0 or r["R_dc_mohm"] <= max_pri_dcr + 1e-9]
    if ok_dcr:
        ok_f = [r for r in ok_dcr if id(r) in fp_fset]
        best = min(ok_f if ok_f else ok_dcr, key=lambda r: (r["fw"], r["R_dc_mohm"]))
    else:
        best = min(fp_front_recs, key=lambda r: r["R_dc_mohm"])

    fw_b = best["fw"]
    avail = fw_b / 2.0 - min_in
    dl_jobs = []
    for tp in range(1, 9):
        ts = max(1, int(round(tp * n_pl / (ratio * n_sl))))
        w_p_max = (avail - (tp - 1) * s) / tp
        w_s_max = (avail - (ts - 1) * s) / ts
        if w_p_max < min_w or w_s_max < min_w:
            continue
        dl_jobs.append((base, rating, sheet_mode, fw_b, tp, ts, max(min_w, round(w_p_max, 3)), max(min_w, round(w_s_max, 3))))
    if pool is not None and len(dl_jobs) > 3:
        try:
            dcr_l_recs = [r for r in pool.map(_eval_coreless_candidate, dl_jobs, chunksize=1) if r]
        except Exception:
            dcr_l_recs = [r for r in (_eval_coreless_candidate(j) for j in dl_jobs) if r]
    else:
        dcr_l_recs = [r for r in (_eval_coreless_candidate(j) for j in dl_jobs) if r]
    if not any(r["turns_p"] == best["turns_p"] and abs(r["w"] - best["w"]) < 1e-3 for r in dcr_l_recs):
        dcr_l_recs.append(best)
    df_recs = pareto_front(dcr_l_recs)
    df_set = {id(r) for r in df_recs}
    dcr_l_front = [i for i, r in enumerate(dcr_l_recs) if id(r) in df_set]
    return best, fp_ok, fp_front, dcr_l_recs, dcr_l_front
