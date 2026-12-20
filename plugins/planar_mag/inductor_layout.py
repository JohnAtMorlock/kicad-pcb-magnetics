"""Circular / rectangular planar spiral coil: plan (feasibility + numbers) and layout (tracks, vias, pads, keepouts).

Coil model shared by the Pareto sweep and the KiCad generator, so both describe the same copper.

Geometry (mm, origin = centre of the available area, +y up in the layout frame):
  * every turn is an offset curve of a base rectangle (half sizes bx, by) at offset d = d0 + pitch * t, t = 0..N:
    a rounded rectangle whose corner radius equals the offset; with bx = by = 0 this is an Archimedean circle.
    Circular area: bx = by = 0. Rectangular area: the base grows until the outermost turn touches the area.
  * series layers come in stages; stage j is traversed inward (even j) or outward (odd j), so the turns add. A stage may
    hold p identical parallel layers. Layers of a stage are tied at both ends by through-via clusters.
  * inner links (stage 2k <-> 2k+1) are via clusters inside the hole, each rotated 0 / 90 degrees alternately; terminals and outer
    links (stage 2k+1 <-> 2k+2) are via clusters in one row below the outermost turn ("outer ring").
  * through vias only: no blind or buried vias.
"""
import math
from dataclasses import dataclass
from typing import List, Optional

from .board_reader import BoardStack, DFM
from .geometry import Layout, Stackup, Via, seg_cutout_dist, point_seg_dist

GRID = {1: (1, 1), 2: (2, 1), 3: (3, 1), 4: (2, 2), 6: (3, 2), 8: (4, 2)}
N_VIA_OPTIONS = (1, 2, 3, 4, 6, 8)


@dataclass
class Area:
    shape: str = "circular"     # "circular" (outer diameter D) or "rectangular" (W x H)
    D: float = 20.0
    W: float = 20.0
    H: float = 20.0

    def dims(self):
        return (self.D, self.D) if self.shape == "circular" else (self.W, self.H)

    @property
    def area_mm2(self):
        return math.pi * self.D ** 2 / 4.0 if self.shape == "circular" else self.W * self.H

    def scaled(self, f):
        """Same shape with linear dimensions scaled by f."""
        return Area(self.shape, self.D * f, self.W * f, self.H * f)

    def meta(self):
        return {"shape": self.shape, "D": self.D, "W": self.W, "H": self.H, "area_mm2": self.area_mm2}


# ----------------------------------------------------------------------------- via clusters
def cluster_dims(n, dfm: DFM, rot=0):
    cols, rows = GRID[n]
    pitch = dfm.via_dia + dfm.via_clr
    wx = (cols - 1) * pitch + dfm.via_dia
    wy = (rows - 1) * pitch + dfm.via_dia
    return (wy, wx) if rot == 90 else (wx, wy)


def cluster_vias(cx, cy, n, rot, dfm: DFM):
    cols, rows = GRID[n]
    pitch = dfm.via_dia + dfm.via_clr
    pts = []
    for j in range(rows):
        for i in range(cols):
            x = (i - (cols - 1) / 2.0) * pitch
            y = (j - (rows - 1) / 2.0) * pitch
            pts.append((cx + y, cy + x) if rot == 90 else (cx + x, cy + y))
    return pts


def _in_roundrect(x, y, bx, by, rho):
    dx, dy = max(abs(x) - bx, 0.0), max(abs(y) - by, 0.0)
    return dx * dx + dy * dy <= rho * rho + 1e-12


def stub_target(vias, S, w, dfm):
    """Via of an inner cluster that the stub from S ends on: the via nearest to S whose stub keeps via_clr from the
    cluster's other vias (and the mesh tracks between them). None if no via of the cluster can be reached cleanly."""
    for v in sorted(vias, key=lambda v: math.hypot(v[0] - S[0], v[1] - S[1])):
        ok = True
        for u in vias:
            if u == v:
                continue
            d = point_seg_dist(u[0], u[1], S[0], S[1], v[0], v[1]) - dfm.via_dia / 2.0 - w / 2.0
            if d < dfm.via_clr - 1e-9:
                ok = False
                break
        if ok:
            return v
    return None


# ----------------------------------------------------------------------------- curve
def _perimeter(bx, by, d):
    return 4.0 * (bx + by) + 2.0 * math.pi * d


def _turn_area(bx, by, d):
    return 4.0 * bx * by + 4.0 * (bx + by) * d + math.pi * d * d


def _pos(bx, by, d, f):
    q = math.pi * d / 2.0
    u = f * _perimeter(bx, by, d)
    if u <= bx:
        return (u, -(by + d))
    u -= bx
    if u <= q:
        th = -math.pi / 2 + u / d
        return (bx + d * math.cos(th), -by + d * math.sin(th))
    u -= q
    if u <= 2 * by:
        return (bx + d, -by + u)
    u -= 2 * by
    if u <= q:
        th = u / d
        return (bx + d * math.cos(th), by + d * math.sin(th))
    u -= q
    if u <= 2 * bx:
        return (bx - u, by + d)
    u -= 2 * bx
    if u <= q:
        th = math.pi / 2 + u / d
        return (-bx + d * math.cos(th), by + d * math.sin(th))
    u -= q
    if u <= 2 * by:
        return (-(bx + d), by - u)
    u -= 2 * by
    if u <= q:
        th = math.pi + u / d
        return (-bx + d * math.cos(th), -by + d * math.sin(th))
    u -= q
    return (-bx + u, -(by + d))


def _u_from_x(bx, by, d, x):
    s = 1.0 if x >= 0 else -1.0
    ax = abs(x)
    if ax <= bx:
        return s * ax
    return s * (bx + d * math.asin(min(1.0, (ax - bx) / d)))


def end_turns(bx, by, d0, p, N, x_target):
    """Turn parameter t_end (about N) at which the outward spiral crosses x = x_target on its bottom side."""
    t = float(N)
    for _ in range(8):
        d = d0 + p * t
        t = N + _u_from_x(bx, by, d, x_target) / _perimeter(bx, by, d)
    return t


def _cuts(bx, by, d):
    q = math.pi * d / 2.0
    return [0.0, bx, bx + q, bx + q + 2 * by, bx + 2 * q + 2 * by, bx + 2 * q + 2 * by + 2 * bx,
            bx + 3 * q + 2 * by + 2 * bx, bx + 3 * q + 4 * by + 2 * bx, bx + 4 * q + 4 * by + 2 * bx], q


def spiral_points(bx, by, d0, p, t_end, cx, cy, mirror=False, arc_seg=12):
    """Polyline (area frame) of the outward spiral from t = 0 to t_end. mirror=True gives the opposite hand.

    Vertices sit exactly on the corners of the offset curve (sides end where arcs begin) and on equal angular steps
    within each arc, at the local offset d = d0 + p t of the vertex itself.
    """
    pts = []
    nt = int(math.ceil(t_end - 1e-12))
    marks = [(i, 0) for i in range(0, 9)] + [(a, m) for a in (1, 3, 5, 7) for m in range(1, arc_seg)]
    for k in range(nt):
        verts = []
        for (ci, m) in marks:
            t = k + 0.5 / max(1, 1)
            t = k
            for _ in range(5):
                d = d0 + p * t
                cuts, q = _cuts(bx, by, d)
                c = cuts[ci] + (q * m / arc_seg if m else 0.0)
                t = k + c / _perimeter(bx, by, d)
            verts.append(t)
        for t in sorted(set(round(v, 12) for v in verts)):
            f = t - k
            if f >= 1.0 - 1e-9 or t >= t_end - 1e-12:
                continue
            x, y = _pos(bx, by, d0 + p * t, f)
            pts.append((-x + cx if mirror else x + cx, y + cy))
    d = d0 + p * t_end
    f = t_end - math.floor(t_end)
    x, y = _pos(bx, by, d, f)
    pts.append((-x + cx if mirror else x + cx, y + cy))
    return pts


# ----------------------------------------------------------------------------- plan
def _row_positions(widths, gaps):
    """x centres of a row of boxes (widths, with edge gaps between neighbours), centred on x = 0."""
    total = sum(widths) + sum(gaps)
    xs, x = [], -total / 2.0
    for i, w in enumerate(widths):
        xs.append(x + w / 2.0)
        x += w + (gaps[i] if i < len(gaps) else 0.0)
    return xs, total


def plan_coil(area: Area, w, s, N, rho_h, n_s, n_via, dfm: DFM):
    """Feasibility and all numbers of one coil design, or None when it does not fit.

    Through vias only. Conservative choices (see docs/tips_guide.md): the outer via row costs a full-width strip,
    every inner cluster has to fit in the hole inside the first turn.
    """
    if n_s < 2 or n_s % 2 or n_via not in GRID:
        return None
    p = w + s
    W, H = area.dims()
    m_in, m_out = n_s // 2, n_s // 2 + 1
    wx_o, wy_o = cluster_dims(n_via, dfm, 0)
    pitch_o = max((w + wx_o) / 2.0 + dfm.via_clr, wx_o + dfm.via_clr)
    Wr = (m_out - 1) * pitch_o + wx_o
    Hr = wy_o
    if area.shape == "circular":
        Ra = area.D / 2.0
        if Wr / 2.0 >= Ra:
            return None
        Xo = Yo = min(Ra, (Ra - dfm.via_clr - Hr + math.sqrt(Ra * Ra - (Wr / 2.0) ** 2)) / 2.0)
        cy = Ra - Yo
    else:
        if Wr > W:
            return None
        Xo, Yo = W / 2.0, (H - dfm.via_clr - Hr) / 2.0
        cy = H / 2.0 - Yo
    if Yo <= 0 or Xo <= 0:
        return None
    d0 = max(rho_h * min(Xo, Yo), w / 2.0 + dfm.via_clr)
    Bs = d0 + p * N + w / 2.0
    if area.shape == "circular":
        bx = by = 0.0
        if Bs > Xo + 1e-9:
            return None
    else:
        bx, by = Xo - Bs, Yo - Bs
        if bx < -1e-9 or by < -1e-9:
            return None
        bx, by = max(bx, 0.0), max(by, 0.0)
    # inner clusters in the hole (alternating 0 / 90 degree rotation)
    rots = [0 if k % 2 == 0 else 90 for k in range(m_in)]
    dims = [cluster_dims(n_via, dfm, r) for r in rots]
    rho_f = d0 - w / 2.0 - dfm.via_clr
    S = (0.0, cy - (by + d0))
    inner = None
    for gap in (dfm.via_clr, dfm.via_clr + w / 2.0, dfm.via_clr + w, dfm.via_clr + 2 * w):
        xs, Wi = _row_positions([d[0] for d in dims], [gap] * (m_in - 1))
        Hi = max(d[1] for d in dims)
        if not all(_in_roundrect(sx * Wi / 2.0, sy * Hi / 2.0, bx, by, rho_f) for sx in (-1, 1) for sy in (-1, 1)):
            continue
        ok = True
        for k, xk in enumerate(xs):
            if stub_target(cluster_vias(xk, cy, n_via, rots[k], dfm), S, w, dfm) is None:
                ok = False          # no via of this cluster can be reached by a stub that clears the cluster's other vias
            for kk, xo in enumerate(xs):
                if kk == k:
                    continue
                rect = {"kind": "rect", "x0": xo - dims[kk][0] / 2, "y0": cy - dims[kk][1] / 2,
                        "x1": xo + dims[kk][0] / 2, "y1": cy + dims[kk][1] / 2}
                # the stub of stage k runs from S to the cluster via nearest to S (not to the cluster centre)
                tgt = stub_target(cluster_vias(xk, cy, n_via, rots[k], dfm), S, w, dfm)
                if tgt is None:
                    ok = False
                    continue
                vx, vy = tgt
                if seg_cutout_dist(vx, vy, S[0], S[1], rect) - w / 2.0 < dfm.via_clr - 1e-9:
                    ok = False
        if ok:
            inner = [{"x": xs[k], "y": cy, "rot": rots[k], "wx": dims[k][0], "wy": dims[k][1]} for k in range(m_in)]
            break
    if inner is None:
        return None
    # outer row
    xs_o, _ = _row_positions([wx_o] * m_out, [pitch_o - wx_o] * (m_out - 1))
    y_row = cy - Yo - dfm.via_clr - Hr / 2.0
    outer = [{"x": x, "y": y_row, "rot": 0, "wx": wx_o, "wy": wy_o} for x in xs_o]
    for o in outer:   # every end must land on the bottom side of the outermost turn
        if abs(o["x"]) > bx + 0.8 * (d0 + p * N):
            return None
    radii, lens = [], []
    for i in range(N):
        dm = d0 + p * (i + 0.5)
        radii.append(math.sqrt(_turn_area(bx, by, dm) / math.pi) * 1e-3)
        lens.append(_perimeter(bx, by, dm))
    stub_in = max(math.hypot(c["x"] - S[0], cy - S[1]) for c in inner)
    stub_out = (Yo - by - (d0 + p * N)) + dfm.via_clr + Hr / 2.0 + (by + d0 + p * N) * 0.0
    keepout = sum((c["wx"] + 2 * dfm.via_clr) * (c["wy"] + 2 * dfm.via_clr) for c in inner + outer)
    return {"N": N, "w": w, "s": s, "p": p, "rho_h": rho_h, "n_s": n_s, "n_via": n_via, "bx": bx, "by": by, "d0": d0,
            "Bs": Bs, "Xo": Xo, "Yo": Yo, "cy": cy, "S": S, "inner": inner, "outer": outer, "y_row": y_row,
            "Wr": Wr, "Hr": Hr, "radii_m": radii, "turn_len_mm": lens, "stub_mm": stub_in + stub_out,
            "a_in_area_mm2": _turn_area(bx, by, d0), "a_out_area_mm2": _turn_area(bx, by, d0 + p * N),
            "keepout_mm2": keepout, "shape": area.shape, "area": area.meta(), "rot_inner": rots}


# ----------------------------------------------------------------------------- layout
def _stage_outer_cluster(j, n_s):
    if j == 0:
        return 0
    if j == n_s - 1:
        return n_s // 2
    return 1 + (j - 1) // 2


def build_coil_layout(plan, stack: BoardStack, used: List[int], p_par: int, dfm: DFM, net="COIL", arc_seg=12):
    """Tracks, vias, terminal pads and keepouts of a planned coil. `used` = physical layer indices, stage by stage
    (p_par layers per stage). Returns a geometry.Layout; extras are in layout.params."""
    n_s = plan["n_s"]
    assert len(used) == n_s * p_par
    stage_layers = [used[j * p_par:(j + 1) * p_par] for j in range(n_s)]
    st = Stackup(list(stack.names), [c * 1000.0 for c in stack.cu_mm], [g * 1000.0 for g in stack.gap_mm], stack.er)
    lay = Layout(st)
    bx, by, d0, p, N, cy, w = plan["bx"], plan["by"], plan["d0"], plan["p"], plan["N"], plan["cy"], plan["w"]
    S = plan["S"]
    outer = plan["outer"]
    inner = plan["inner"]
    cl_vias = {}
    for k, c in enumerate(inner):
        cl_vias[("I", k)] = cluster_vias(c["x"], c["y"], plan["n_via"], c["rot"], dfm)
    for k, c in enumerate(outer):
        cl_vias[("O", k)] = cluster_vias(c["x"], c["y"], plan["n_via"], 0, dfm)

    def mesh(li, key):
        pts = cl_vias[key]
        if len(pts) < 2:
            return
        rows, cols = {}, {}
        for (x, y) in pts:
            rows.setdefault(round(y, 6), []).append((x, y))
            cols.setdefault(round(x, 6), []).append((x, y))
        for grp in list(rows.values()) + list(cols.values()):
            grp = sorted(grp)
            if len(grp) > 1:
                lay.add_path(li, [grp[0], grp[-1]], dfm.via_dia, net, "mesh")

    out_tgt = {}
    for k in range(len(outer)):      # outer entry via of each cluster: top row, closest to the cluster centre line
        out_tgt[k] = max(cl_vias[("O", k)], key=lambda v: (round(v[1], 6), -abs(v[0] - outer[k]["x"]) - 1e-6 * v[0]))
    t_ends = {}
    for j, layers in enumerate(stage_layers):
        cw = (j % 2 == 1)
        oc = _stage_outer_cluster(j, n_s)
        xt = out_tgt[oc][0]
        t_end = end_turns(bx, by, d0, p, N, -xt if cw else xt)
        t_ends[j] = t_end
        pts = spiral_points(bx, by, d0, p, t_end, 0.0, cy, mirror=cw, arc_seg=arc_seg)
        ic = inner[j // 2]
        for li in layers:
            lay.add_path(li, pts, w, net, "turn")
            E = pts[-1]
            vi_in = stub_target(cl_vias[("I", j // 2)], S, w, dfm)
            vi_out = out_tgt[oc]
            # straight stub from the spiral start to the nearest via of the stage's inner cluster; the feasibility check in
            # plan_coil tests this line against the other clusters, so an L-shaped stub would bypass that check
            lay.add_path(li, [S, vi_in], w, net, "stub")
            lay.add_path(li, [E, vi_out], w, net, "stub")
            mesh(li, ("I", j // 2))
            mesh(li, ("O", oc))
    labels = {0: "L_IN", n_s // 2: "L_OUT"}
    for k in range(len(outer)):
        for (x, y) in cl_vias[("O", k)]:
            lay.vias.append(Via(x, y, dfm.via_dia, dfm.via_drill, net, labels.get(k, "LINK_O%d" % k)))
    for k in range(len(inner)):
        for (x, y) in cl_vias[("I", k)]:
            lay.vias.append(Via(x, y, dfm.via_dia, dfm.via_drill, net, "LINK_I%d" % k))
    nl = stack.n
    unused_outer = [i for i in (0, nl - 1) if i not in used]
    kos = []
    for c in plan["inner"] + plan["outer"]:
        pad = dfm.via_clr
        poly = [(c["x"] - c["wx"] / 2 - pad, c["y"] - c["wy"] / 2 - pad), (c["x"] + c["wx"] / 2 + pad, c["y"] - c["wy"] / 2 - pad),
                (c["x"] + c["wx"] / 2 + pad, c["y"] + c["wy"] / 2 + pad), (c["x"] - c["wx"] / 2 - pad, c["y"] + c["wy"] / 2 + pad)]
        for li in unused_outer:
            kos.append({"layer": li, "poly": poly})
    W, H = Area(**{k: plan["area"][k] for k in ("shape", "D", "W", "H")}).dims()
    lay.params = {"plan": plan, "stages": stage_layers, "t_end": t_ends, "keepouts": kos, "net": net,
                  "unused_outer": unused_outer, "area_box": (-W / 2, -H / 2, W / 2, H / 2), "p_par": p_par}
    return lay
