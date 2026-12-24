#!/usr/bin/env python3
"""16-case JLCPCB 8-layer 2 oz FastHenry 3.0.1 benchmark for the planar inductor solver.

Compares the plugin's analytical inductor model (analysis.analyze_inductor: Neumann L, trace R_dc,
1-D layer / Dowell-type R_ac) with live FastHenry 3.0.1 PEEC runs for 8 rectangular and 8 circular
series 8-layer spirals (12.5, 25, 50 and 100 mm; maxL and lowDCR designs).

Usage (from the repository root):
    python benchmarks/jlcpcb_8l_fasthenry/run_benchmark.py --workers 1 --reuse --timeout 180 --fasthenry /path/to/fasthenry

Outputs (next to this script): results.csv, results.json, benchmark_summary.png, cases.json,
fh_runs/ (one cached JSON per case).

Conventions
  * copper IEC 60028 100 % IACS: rho_20 = 1.7241e-8 ohm m (sigma = 5.8001e7 S/m), T_cu = 20 C on both sides.
  * stackup: nominal 8-layer 2 oz build of this package (70 um copper on all 8 layers, dielectric gaps
    0.13 / 0.26 / 0.13 / 0.26 / 0.13 / 0.26 / 0.13 mm, 1.73 mm copper-to-copper span), 25 um via plating.
  * DC (1 kHz) FastHenry runs use (nwinc, nhinc) = (1, 1): exact for L and R_dc. Up to DC_FILAMENT_CAP (20 000)
    filaments are allowed; circular coils keep >= MIN_CHORDS_PER_TURN (20) chords per turn (step <= 3 of the
    64 chords/turn layout); rectangular coils are never decimated.
  * AC (100 kHz, 1 MHz, 5 MHz) runs never use (1, 1). They use the finest chords (>= 20 per turn) and, for those
    chords, the finest of (3, 2), (2, 2), (3, 1), (2, 1) whose filament count stays <= AC_FILAMENT_CAP (12 000).
    If no such model exists, the AC runs are skipped and recorded as
    "AC skipped: exceeds 3D PEEC memory/time budget".
  * every FastHenry run has a hard timeout (default 180 s); a timed-out or failed AC run is retried only with a
    coarser AC mesh (down to (2, 1)) at the same chords, never with (1, 1) and never with fewer chords. A mesh that
    timed out at one AC frequency is not retried at the later AC frequencies of the same case, and timeouts are cached
    in fh_runs/ so --reuse does not repeat them. If every AC mesh down to (2, 1) fails, the frequency is recorded as
    "AC skipped: ...".
  * FastHenry honours only one .freq line per input file and the three AC frequencies are not points of one
    logarithmic or linear sweep, so each AC frequency is a separate FastHenry run of the same (coil, mesh) model.
  * completed runs are cached per run in fh_runs/<case>/<run>/result.json (same model text, mesh and frequency);
    --reuse reloads them.
"""
import argparse
import copy
import csv
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from planar_mag import analysis, fasthenry as fh, geometry, physics as ph, spiral_solver as ss  # noqa: E402
from planar_mag.board_reader import BoardStack  # noqa: E402

RHO_20 = 1.7241e-8                 # ohm m, IEC 60028
SIGMA_20 = 1.0 / RHO_20            # S/m
T_CU = 20.0
DC_FILAMENT_CAP = 20000
AC_FILAMENT_CAP = 12000
MIN_CHORDS_PER_TURN = 20
CHORDS_PER_TURN = 64
MAX_CIRCLE_STEP = CHORDS_PER_TURN // MIN_CHORDS_PER_TURN      # 3 -> 21.3 chords/turn
FREQS = [1e3, 1e5, 1e6, 5e6]
AC_MESHES = [(3, 2), (2, 2), (3, 1), (2, 1)]                  # finest first; (1, 1) is never used for AC
AC_SKIP_NOTE = "AC skipped: exceeds 3D PEEC memory/time budget"
POLICY = "dc<=%d,ac<=%d,min_chords=%d" % (DC_FILAMENT_CAP, AC_FILAMENT_CAP, MIN_CHORDS_PER_TURN)
PLATING_UM = 25.0
GAPS_UM = [130.0, 260.0, 130.0, 260.0, 130.0, 260.0, 130.0]

# (shape, size_mm, variant, turns per layer, trace width mm, spacing mm, origin of the design pick)
CASES = [
    ("rect", 12.5, "maxL", 11, 0.200, 0.20, "12.5 mm Pareto pick (max L)"),
    ("rect", 12.5, "lowDCR", 4, 0.782, 0.20, "12.5 mm Pareto pick (DCR closest to 10 % of maxL DCR)"),
    ("circle", 12.5, "maxL", 10, 0.200, 0.24, "12.5 mm Pareto pick (max L)"),
    ("circle", 12.5, "lowDCR", 4, 0.870, 0.24, "12.5 mm Pareto pick (DCR closest to 10 % of maxL DCR)"),
    ("rect", 25.0, "maxL", 27, 0.200, 0.20, "large-coil Pareto pick (max L)"),
    ("rect", 25.0, "lowDCR", 9, 0.760, 0.20, "large-coil Pareto pick (DCR closest to 10 % of maxL DCR)"),
    ("circle", 25.0, "maxL", 24, 0.200, 0.24, "large-coil Pareto pick (max L)"),
    ("circle", 25.0, "lowDCR", 10, 0.851, 0.24, "large-coil Pareto pick (DCR closest to 10 % of maxL DCR)"),
    ("rect", 50.0, "maxL", 58, 0.200, 0.20, "generated with the same Pareto rule (max L)"),
    ("rect", 50.0, "lowDCR", 19, 0.775, 0.20, "generated with the same Pareto rule (DCR closest to 10 % of maxL DCR)"),
    ("circle", 50.0, "maxL", 53, 0.200, 0.24, "generated with the same Pareto rule (max L)"),
    ("circle", 50.0, "lowDCR", 19, 0.810, 0.24, "generated with the same Pareto rule (DCR closest to 10 % of maxL DCR)"),
    ("rect", 100.0, "maxL", 118, 0.200, 0.20, "large-coil Pareto pick (max L)"),
    ("rect", 100.0, "lowDCR", 46, 0.802, 0.20, "large-coil Pareto pick (DCR closest to 10 % of maxL DCR)"),
    ("circle", 100.0, "maxL", 106, 0.200, 0.24, "large-coil Pareto pick (max L)"),
    ("circle", 100.0, "lowDCR", 41, 0.827, 0.24, "large-coil Pareto pick (DCR closest to 10 % of maxL DCR)"),
]


def case_name(c):
    return "L_%s_%s_%gx%gmm_N%d" % (c[0], c[2], c[1], c[1], c[3])


def build_case(c):
    shape, size, var, n, w, s = c[:6]
    base = geometry.IndSpec(shape=shape, n_layers=8, turns=4, w=0.3, pitch=0.5, ax=3, ay=3, cu_um=70.0,
                            clearance=0.2, via_dia=0.6, via_drill=0.3, layers=tuple(range(8)), stack_n=8)
    spec = ss.candidate_spec(base, size, size, n, w, s, shape)
    if spec is None:
        raise RuntimeError("infeasible spec %r" % (c,))
    lay = geometry.build_spiral_inductor(spec)
    st = BoardStack.eight_layer_2oz()
    lay.stackup.cu_um = [x * 1000.0 for x in st.cu_mm]
    lay.stackup.diel_um = list(GAPS_UM)
    return spec, lay


def decimate(lay, step):
    """Keep every step-th vertex of each layer's circular turn polyline (first and last vertex always kept).
    Stubs and vias are untouched."""
    if step <= 1:
        return lay
    lay = copy.deepcopy(lay)
    new = []
    for li in range(lay.stackup.n):
        turns = [s for s in lay.segs if s.layer == li and s.role == "turn"]
        other = [s for s in lay.segs if s.layer == li and s.role != "turn"]
        pts = [(turns[0].x1, turns[0].y1)] + [(s.x2, s.y2) for s in turns]
        idx = list(range(0, len(pts) - 1, step)) + [len(pts) - 1]
        for a, b in zip(idx[:-1], idx[1:]):
            s = copy.copy(turns[0])
            s.x1, s.y1 = pts[a]
            s.x2, s.y2 = pts[b]
            new.append(s)
        new += other
    lay.segs = new
    return lay


def model_size(lay, nw, nh):
    m = fh.build_model(lay, [1e3], sigma=SIGMA_20, nwinc=nw, nhinc=nh, plating_um=PLATING_UM)
    return m.n_segments + m.n_via_bars, m.n_filaments


def choose_dc(lay, shape):
    """Finest circular chord resolution (step 1 = original 64 chords/turn, step <= 3 keeps >= 20 chords/turn)
    with <= DC_FILAMENT_CAP filaments at (1, 1). Rectangular coils are never decimated."""
    step = 1
    while True:
        dl = decimate(lay, step) if shape == "circle" else lay
        bars, fils = model_size(dl, 1, 1)
        if fils <= DC_FILAMENT_CAP or shape != "circle" or step >= MAX_CIRCLE_STEP:
            return step, dl, bars, fils
        step += 1


def choose_ac(lay, shape):
    """Finest chords (circular: step <= 3, i.e. >= 20 chords/turn; rectangular: no decimation) for which some AC mesh
    with nwinc >= 2 fits <= AC_FILAMENT_CAP filaments; for those chords the finest such mesh.
    Returns (step, layout, mesh) or (None, None, None) when no AC model fits the budget."""
    max_step = MAX_CIRCLE_STEP if shape == "circle" else 1
    for step in range(1, max_step + 1):
        dl = decimate(lay, step) if shape == "circle" else lay
        for mesh in AC_MESHES:
            _, fils = model_size(dl, *mesh)
            if fils <= AC_FILAMENT_CAP:
                return step, dl, mesh
    return None, None, None


def run_fh(lay, f, mesh, binary, timeout, workdir, reuse=False):
    assert not (f > 1e3 and (mesh[0] < 2 or mesh[1] < 1)), "AC runs must use nwinc >= 2"
    m = fh.build_model(lay, [f], sigma=SIGMA_20, nwinc=mesh[0], nhinc=mesh[1], plating_um=PLATING_UM)
    os.makedirs(workdir, exist_ok=True)
    base = {"bars": m.n_segments + m.n_via_bars, "filaments": m.n_filaments, "mesh": list(mesh)}
    rj = os.path.join(workdir, "result.json")
    inp = os.path.join(workdir, "model.inp")
    if reuse and os.path.exists(rj) and os.path.exists(inp) and open(inp).read() == m.text:
        old = json.load(open(rj))
        if old.get("status") == "ok" or str(old.get("status", "")).startswith("timeout"):
            old["cached"] = True
            return old
    t = time.time()
    try:
        res = fh.run_inp(m.text, binary, workdir=workdir, timeout=timeout)
    except subprocess.TimeoutExpired:
        base.update(status="timeout", wall_s=time.time() - t)
        with open(rj, "w") as fj:          # remember timeouts so --reuse never repeats a 180 s dead end
            json.dump(base, fj, indent=1)
        return base
    except Exception as e:  # noqa: BLE001
        base.update(status="error: %r" % e, wall_s=time.time() - t)
        return base
    z = list(res["Z"].values())[0][0][0]
    base.update(status="ok", R_ohm=z.real, L_H=z.imag / (2 * math.pi * f), wall_s=time.time() - t,
                warnings=m.warnings)
    with open(rj, "w") as fj:
        json.dump(base, fj, indent=1)
    return base


def via_barrel_R_ohm(lay):
    """Series DC resistance of the plated link-via barrels that carry the coil current, using the same barrel
    model as the FastHenry export: area = pi * t_p * (drill + t_p)."""
    st = lay.stackup
    t_p = PLATING_UM * 1e-3
    r, n = 0.0, 0
    for v in lay.vias:
        if not v.label.startswith("v") or len(v.label) < 3:
            continue
        try:
            a, b = int(v.label[1]), int(v.label[2])
        except ValueError:
            continue
        span = abs(st.z_mm(b) - st.z_mm(a))
        area = math.pi * t_p * (v.drill + t_p)
        r += RHO_20 * (span * 1e-3) / (area * 1e-6)   # mm, mm^2 -> SI
        n += 1
    return r, n


def _neumann_path(lay):
    """Same 3-D polyline (metres) and GMD that analysis.analyze_inductor builds for the Neumann integral."""
    spec = lay.params["spec"]
    st = lay.stackup
    coil_layers = lay.params.get("coil_layers") or list(range(spec.n_layers))
    pts3 = []
    for k in range(spec.n_layers):
        li = coil_layers[k]
        poly = analysis.layer_polyline(lay, li)
        if k % 2 == 0:
            poly = poly[::-1]
        z = st.z_mm(li)
        pts3 += [(x * 1e-3, y * 1e-3, z * 1e-3) for x, y in poly]
    return pts3, ph.rect_gmd(spec.w * 1e-3, spec.cu_um * 1e-6)


def _elements(path, max_elem):
    els = []
    for (x1, y1, z1), (x2, y2, z2) in zip(path[:-1], path[1:]):
        L = math.dist((x1, y1, z1), (x2, y2, z2))
        if L == 0:
            continue
        n = max(1, int(math.ceil(L / max_elem)))
        for k in range(n):
            a, b = k / n, (k + 1) / n
            els.append((x1 + (x2 - x1) * (a + b) / 2, y1 + (y2 - y1) * (a + b) / 2,
                        z1 + (z2 - z1) * (a + b) / 2, (x2 - x1) / n, (y2 - y1) / n, (z2 - z1) / n))
    return els


def _neumann_sum_py(els, g2):
    tot = 0.0
    for i, (xi, yi, zi, dxi, dyi, dzi) in enumerate(els):
        for (xj, yj, zj, dxj, dyj, dzj) in els[i:]:
            dot = dxi * dxj + dyi * dyj + dzi * dzj
            if dot == 0.0:
                continue
            r = math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2 + g2)
            tot += (1.0 if xi == xj and yi == yj and zi == zj and dxi == dxj else 2.0) * dot / r
    return tot


try:                                   # optional accelerator: identical double sum, compiled
    import numpy as _np
    import numba as _numba

    @_numba.njit(cache=False)
    def _neumann_sum_nb(P, D, g2):
        N = P.shape[0]
        tot = 0.0
        for i in range(N):
            xi = P[i, 0]
            yi = P[i, 1]
            zi = P[i, 2]
            dxi = D[i, 0]
            dyi = D[i, 1]
            dzi = D[i, 2]
            for j in range(i, N):
                dxj = D[j, 0]
                dyj = D[j, 1]
                dzj = D[j, 2]
                dot = dxi * dxj + dyi * dyj + dzi * dzj
                if dot == 0.0:
                    continue
                xj = P[j, 0]
                yj = P[j, 1]
                zj = P[j, 2]
                r = math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2 + g2)
                w = 1.0 if (xi == xj and yi == yj and zi == zj and dxi == dxj) else 2.0
                tot += w * dot / r
        return tot
    NEUMANN_BACKEND = "numba"
except Exception:                      # noqa: BLE001
    NEUMANN_BACKEND = "python"


def fast_neumann_uH(lay, max_elem=0.5e-3):
    """physics.neumann_inductance() of the coil (uH), same discretisation (max_elem = 0.5 mm), evaluated once
    per case. Uses numba when importable (bit-identical result), otherwise the pure-Python double sum."""
    path, gmd = _neumann_path(lay)
    els = _elements(path, max_elem)
    if NEUMANN_BACKEND == "numba":
        E = _np.asarray(els, dtype=_np.float64).reshape(-1, 6)
        tot = _neumann_sum_nb(_np.ascontiguousarray(E[:, :3]), _np.ascontiguousarray(E[:, 3:]), gmd * gmd)
    else:
        tot = _neumann_sum_py(els, gmd * gmd)
    return 1e-7 * tot * 1e6


def analytical(lay, freqs):
    """analysis.analyze_inductor() at each frequency; the frequency-independent Neumann L is computed once."""
    old = ph.RHO_CU_20
    ph.RHO_CU_20 = RHO_20
    try:
        L = fast_neumann_uH(lay)
        out = {}
        for f in freqs:
            a = dict(analysis.analyze_inductor(lay, f, 1.0, T_cu=T_CU, skip_neumann=True))
            a["L_neumann_uH"] = L
            out[f] = a
        return out
    finally:
        ph.RHO_CU_20 = old


def process_case(c, binary, timeout, cache_dir, reuse=False):
    name = case_name(c)
    shape = c[0]
    spec, lay = build_case(c)
    iss, _ = geometry.validate(lay, clearance=0.2, min_width=0.2)
    ana = analytical(lay, FREQS)
    dc_step, dc_lay, dc_bars, dc_fils = choose_dc(lay, shape)
    ac_step, ac_lay, ac_mesh = choose_ac(lay, shape)
    runs = {}
    r = run_fh(dc_lay, 1e3, (1, 1), binary, timeout, os.path.join(cache_dir, name, "dc"), reuse)
    r["step"] = dc_step
    runs["1000"] = r
    print("  ", name, "DC", r["status"], "step", dc_step, "fil", r["filaments"], "%.1fs" % r["wall_s"],
          "(cached)" if r.get("cached") else "", flush=True)
    floor = 0            # index into AC_MESHES: meshes that timed out at an earlier AC frequency are not retried
    for f in FREQS[1:]:
        if ac_mesh is None:
            runs["%g" % f] = {"status": AC_SKIP_NOTE, "mesh": [None, None], "step": None, "bars": None,
                              "filaments": None, "wall_s": 0.0, "retries": []}
            print("  ", name, "%g Hz" % f, AC_SKIP_NOTE, flush=True)
            continue
        mesh, step, dl = ac_mesh, ac_step, ac_lay
        if floor >= len(AC_MESHES):          # the coarsest AC mesh (2, 1) already timed out at an earlier AC frequency
            runs["%g" % f] = {"status": "AC skipped: the coarsest AC mesh %s timed out at an earlier AC frequency"
                              % (tuple(AC_MESHES[-1]),), "mesh": [None, None], "step": step, "bars": None,
                              "filaments": None, "wall_s": 0.0, "retries": []}
            print("  ", name, "%g Hz" % f, runs["%g" % f]["status"], flush=True)
            continue
        if floor > AC_MESHES.index(mesh):
            mesh = AC_MESHES[floor]
        tries = []
        while True:
            rr = run_fh(dl, f, mesh, binary, timeout,
                        os.path.join(cache_dir, name, "f%g_%d%d_s%d" % (f, mesh[0], mesh[1], step)), reuse)
            rr["step"] = step
            if rr["status"] == "ok":
                break
            tries.append(dict(rr))
            k = AC_MESHES.index(mesh)
            floor = max(floor, k + 1)
            if k + 1 >= len(AC_MESHES):      # degrade down to (2, 1); never (1, 1), never fewer chords
                break
            mesh = AC_MESHES[k + 1]
        if rr["status"] != "ok":
            rr = dict(rr)
            rr["status"] = "AC skipped: %s at every AC mesh down to %s (timeout %g s)" % (
                rr["status"], tuple(mesh), timeout)
        rr["retries"] = tries
        runs["%g" % f] = rr
        print("  ", name, "%g Hz" % f, rr["status"], "mesh", rr["mesh"], "step", step, "fil", rr["filaments"],
              "%.1fs" % rr["wall_s"], "(cached)" if rr.get("cached") else "", flush=True)
    vr, vn = via_barrel_R_ohm(lay)
    rec = {
        "case": name, "shape": shape, "size_mm": c[1], "variant": c[2], "turns_per_layer": c[3],
        "total_turns": c[3] * 8, "w_mm": c[4], "s_mm": c[5], "pick_origin": c[6],
        "validate_issues": len(iss), "n_segments_layout": len(lay.segs), "n_vias": len(lay.vias),
        "analytical": {("%g" % f): {"L_uH": ana[f]["L_neumann_uH"], "R_dc_mohm": ana[f]["R_dc_mohm"],
                                    "R_ac_mohm": ana[f]["R_ac_mohm"], "FR": ana[f]["FR"]} for f in FREQS},
        "via_barrel_R_mohm": vr * 1e3, "via_barrels_in_series": vn,
        "fh": runs, "dc_step": dc_step, "ac_step": ac_step, "policy": POLICY,
        "ac_note": "" if ac_mesh is not None else AC_SKIP_NOTE,
    }
    with open(os.path.join(cache_dir, name + ".json"), "w") as fjs:
        json.dump(rec, fjs, indent=1)
    return rec


def pct(a, b):
    return 100.0 * (a / b - 1.0) if b else float("nan")


def assemble(recs):
    rows = []
    for rec in recs:
        a = rec["analytical"]
        fhr = rec["fh"]
        dc = fhr["1000"]
        row = {k: rec[k] for k in ("case", "shape", "size_mm", "variant", "turns_per_layer", "total_turns", "w_mm", "s_mm")}
        ok = dc["status"] == "ok"
        row["L_pred_uH"] = a["1000"]["L_uH"]
        row["L_fh_uH"] = dc["L_H"] * 1e6 if ok else None
        row["L_err_pct"] = pct(row["L_pred_uH"], row["L_fh_uH"]) if ok else None
        row["R_dc_pred_mohm"] = a["1000"]["R_dc_mohm"]
        row["R_dc_fh_mohm"] = dc["R_ohm"] * 1e3 if ok else None
        row["R_dc_err_pct"] = pct(row["R_dc_pred_mohm"], row["R_dc_fh_mohm"]) if ok else None
        row["via_barrel_R_mohm"] = rec["via_barrel_R_mohm"]
        row["R_dc_pred_plus_vias_mohm"] = row["R_dc_pred_mohm"] + rec["via_barrel_R_mohm"]
        row["R_dc_plus_vias_err_pct"] = pct(row["R_dc_pred_plus_vias_mohm"], row["R_dc_fh_mohm"]) if ok else None
        row["dc_status"] = dc["status"]
        row["dc_nwinc"], row["dc_nhinc"] = dc["mesh"]
        row["dc_step"] = dc["step"]
        row["dc_chords_per_turn"] = (64.0 / dc["step"]) if rec["shape"] == "circle" else None
        row["dc_bars"] = dc["bars"]
        row["dc_filaments"] = dc["filaments"]
        row["dc_wall_s"] = dc["wall_s"]
        for f, tag in ((1e5, "100k"), (1e6, "1M"), (5e6, "5M")):
            x = fhr["%g" % f]
            key = "%g" % f
            okx = x["status"] == "ok"
            row["R_ac_%s_pred_mohm" % tag] = a[key]["R_ac_mohm"]
            row["R_ac_%s_fh_mohm" % tag] = x["R_ohm"] * 1e3 if okx else None
            row["R_ac_%s_err_pct" % tag] = pct(a[key]["R_ac_mohm"], x["R_ohm"] * 1e3) if okx else None
            row["L_%s_fh_uH" % tag] = x["L_H"] * 1e6 if okx else None
            row["FR_%s_pred" % tag] = a[key]["R_ac_mohm"] / a[key]["R_dc_mohm"]
            row["FR_%s_fh" % tag] = (x["R_ohm"] * 1e3 / row["R_dc_fh_mohm"]) if okx and row["R_dc_fh_mohm"] else None
            row["ac_%s_status" % tag] = x["status"]
            row["ac_%s_nwinc" % tag], row["ac_%s_nhinc" % tag] = x["mesh"]
            row["ac_%s_step" % tag] = x["step"]
            row["ac_%s_chords_per_turn" % tag] = (64.0 / x["step"]) if rec["shape"] == "circle" and x["step"] else None
            row["ac_%s_bars" % tag] = x["bars"]
            row["ac_%s_filaments" % tag] = x["filaments"]
            row["ac_%s_wall_s" % tag] = x["wall_s"]
            row["ac_%s_retries" % tag] = len(x.get("retries", []))
        row["ac_note"] = rec.get("ac_note", "")
        row["wall_s"] = sum(v["wall_s"] + sum(t["wall_s"] for t in v.get("retries", [])) for v in fhr.values())
        rows.append(row)
    return rows


def stats(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return None
    v = sorted(abs(x) for x in vals)
    n = len(v)
    med = v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])
    return {"n": n, "mean_abs_pct": sum(v) / n, "median_abs_pct": med, "max_abs_pct": max(v),
            "mean_signed_pct": sum(vals) / n}


def make_plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(1, 3, figsize=(19.5, 7.2))
    col = {"rect": "#c0562a", "circle": "#1f5fa8"}
    mk = {"maxL": "o", "lowDCR": "s"}
    ax = axs[0]
    for r in rows:
        if r["L_fh_uH"]:
            ax.scatter(r["L_fh_uH"], r["L_pred_uH"], c=col[r["shape"]], marker=mk[r["variant"]], s=60,
                       edgecolors="k", linewidths=0.5, zorder=3)
    xs = [r["L_fh_uH"] for r in rows if r["L_fh_uH"]]
    lo, hi = min(xs) * 0.6, max(xs) * 1.6
    ax.plot([lo, hi], [lo, hi], "k-", lw=1)
    ax.plot([lo, hi], [lo * 1.1, hi * 1.1], "k--", lw=0.7)
    ax.plot([lo, hi], [lo * 0.9, hi * 0.9], "k--", lw=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("FastHenry L at 1 kHz (uH)")
    ax.set_ylabel("Analytical Neumann L (uH)")
    ax.set_title("(a) Inductance parity, 16 cases")
    handles = [Line2D([], [], marker="o", ls="", mfc=col["rect"], mec="k", label="rectangular, maxL"),
               Line2D([], [], marker="s", ls="", mfc=col["rect"], mec="k", label="rectangular, lowDCR"),
               Line2D([], [], marker="o", ls="", mfc=col["circle"], mec="k", label="circular, maxL"),
               Line2D([], [], marker="s", ls="", mfc=col["circle"], mec="k", label="circular, lowDCR"),
               Line2D([], [], color="k", label="1:1"), Line2D([], [], color="k", ls="--", label="+/-10 %")]
    ax.legend(handles=handles, fontsize=8, loc="upper left")
    ax.grid(True, which="both", alpha=0.3)

    order = sorted(range(len(rows)), key=lambda i: (rows[i]["shape"] != "rect", rows[i]["size_mm"],
                                                     rows[i]["variant"] != "maxL"))
    labels = ["%s %g mm %s" % ("rect" if rows[i]["shape"] == "rect" else "circ", rows[i]["size_mm"], rows[i]["variant"])
              for i in order]
    x = np.arange(len(order))
    ax = axs[1]
    wb = 0.4
    ax.bar(x - wb / 2, [rows[i]["L_err_pct"] or 0 for i in order], wb, color="#4c78a8", label="L error")
    ax.bar(x + wb / 2, [rows[i]["R_dc_err_pct"] or 0 for i in order], wb, color="#f58518",
           label="R_dc error (analytical traces only)")
    ax.plot(x + wb / 2, [rows[i]["R_dc_plus_vias_err_pct"] or 0 for i in order], "kv", ms=5,
            label="R_dc error with via barrels added")
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(7.5, color="gray", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=42, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Analytical vs FastHenry error (%)")
    ax.set_title("(b) L and R_dc error by shape and size")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, axis="y", alpha=0.3)

    ax = axs[2]
    ax.bar(x, [rows[i]["R_ac_1M_err_pct"] if rows[i]["R_ac_1M_err_pct"] is not None else 0 for i in order], 0.6,
           color=[col[rows[i]["shape"]] for i in order], label="R_ac(1 MHz) error (left axis)")
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(7.5, color="gray", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=42, ha="right", rotation_mode="anchor")
    ax.set_ylabel("R_ac(1 MHz) error (%)")
    ax2 = ax.twinx()
    ax2.plot(x, [rows[i]["FR_1M_pred"] for i in order], "k^--", ms=5, lw=0.9, label="F_R analytical")
    ax2.plot(x, [rows[i]["FR_1M_fh"] if rows[i]["FR_1M_fh"] else float("nan") for i in order], "kd-", ms=4, lw=0.9,
             label="F_R FastHenry")
    ax2.set_ylabel("F_R = R_ac(1 MHz) / R_dc")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")
    ax.set_title("(c) R_ac at 1 MHz: error and F_R")
    ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("JLCPCB 8-layer 2 oz planar spirals: analytical solver vs FastHenry 3.0.1 (T_cu = 20 C, IEC 60028 copper)",
                 fontsize=12, y=0.97)
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.93])
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel cases; kept at 1 so peak RAM stays ~2 GB")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--fasthenry", default=None)
    ap.add_argument("--reuse", action="store_true", help="reuse cached per-case JSON results in fh_runs/")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    workers = 1
    if args.workers != 1:
        print("note: --workers %d requested; forcing --workers 1 to bound peak RAM" % args.workers, flush=True)
    binary = args.fasthenry or fh.find_fasthenry()
    if binary is None:
        for cand in (os.environ.get("FASTHENRY_BIN", ""), os.path.expanduser("~/.local/bin/fasthenry")):
            if os.path.exists(cand):
                binary = cand
                break
    ver = subprocess.run([binary], capture_output=True, text=True)
    vline = [l for l in (ver.stdout + ver.stderr).splitlines() if "FastHenry" in l]
    cache = os.path.join(HERE, "fh_runs")
    os.makedirs(cache, exist_ok=True)
    t0 = time.time()
    recs = {}
    todo = []
    for c in CASES:
        p = os.path.join(cache, case_name(c) + ".json")
        if args.reuse and os.path.exists(p) and json.load(open(p)).get("policy") == POLICY:
            recs[case_name(c)] = json.load(open(p))
        else:
            todo.append(c)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(process_case, c, binary, args.timeout, cache, args.reuse): c for c in todo}
        for fu in as_completed(futs):
            c = futs[fu]
            try:
                rec = fu.result()
                recs[rec["case"]] = rec
                print("done", rec["case"], flush=True)
            except Exception as e:  # noqa: BLE001
                print("FAILED", case_name(c), repr(e), flush=True)
    ordered = [recs[case_name(c)] for c in CASES if case_name(c) in recs]
    rows = assemble(ordered)
    with open(os.path.join(HERE, "results.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    keys = ("L_err_pct", "R_dc_err_pct", "R_dc_plus_vias_err_pct", "R_ac_100k_err_pct", "R_ac_1M_err_pct",
            "R_ac_5M_err_pct")
    summary = {k: stats(rows, k) for k in keys}
    for shp in ("rect", "circle"):
        summary[shp] = {k: stats([r for r in rows if r["shape"] == shp], k) for k in keys}
    meta = {"fasthenry": vline[0].strip() if vline else "unknown", "copper_rho_20_ohm_m": RHO_20,
            "sigma_S_per_m": SIGMA_20, "T_cu_C": T_CU, "dc_filament_cap": DC_FILAMENT_CAP, "ac_filament_cap": AC_FILAMENT_CAP,
            "min_chords_per_turn": MIN_CHORDS_PER_TURN, "ac_meshes": [list(m) for m in AC_MESHES], "timeout_s": args.timeout,
            "workers": workers, "stackup_cu_um": [70.0] * 8, "stackup_dielectric_gaps_um": GAPS_UM,
            "via_plating_um": PLATING_UM, "total_wall_s": time.time() - t0}
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump({"meta": meta, "summary": summary, "rows": rows, "cases": ordered}, f, indent=1)
    with open(os.path.join(HERE, "cases.json"), "w") as f:
        json.dump([dict(zip(("shape", "size_mm", "variant", "turns_per_layer", "w_mm", "s_mm", "origin"), c))
                   for c in CASES], f, indent=1)
    if not args.no_plot:
        make_plot(rows, os.path.join(HERE, "benchmark_summary.png"))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
