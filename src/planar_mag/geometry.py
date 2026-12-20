"""Planar winding geometry - pure Python standard library.

Everything is in millimetres, board centred on the core centre (x across the core length, y along the depth).
A Layout holds copper segments (round-capped tracks), vias, core cutouts and metadata; the same Layout is
validated here and written to KiCad by kicad_gen.py.

Builders
  build_transformer(XfmrSpec)    Tool 2: two windings interleaved on a 4-layer (or more) stack
  build_spiral_inductor(IndSpec) Tool 1: one winding, N series layers, rect / octagon / racetrack / circle spirals
Checks
  validate(layout)               copper-copper clearance, copper-to-slot clearance, min width, isolation
  window_utilization(...)        copper cross-section / window area
"""
import dataclasses
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .cores import get_core, core_cutouts, Core


# ----------------------------------------------------------------------------- basic geometry
def point_seg_dist(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    L2 = dx * dx + dy * dy
    if L2 == 0:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / L2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _ccw(ax, ay, bx, by, cx, cy):
    return (cy - ay) * (bx - ax) - (by - ay) * (cx - ax)


def seg_seg_dist(a, b):
    """Distance between segments a=(x1,y1,x2,y2) and b."""
    x1, y1, x2, y2 = a
    x3, y3, x4, y4 = b
    d1, d2 = _ccw(x1, y1, x2, y2, x3, y3), _ccw(x1, y1, x2, y2, x4, y4)
    d3, d4 = _ccw(x3, y3, x4, y4, x1, y1), _ccw(x3, y3, x4, y4, x2, y2)
    if ((d1 > 0 > d2) or (d1 < 0 < d2)) and ((d3 > 0 > d4) or (d3 < 0 < d4)):
        return 0.0
    return min(point_seg_dist(x1, y1, x3, y3, x4, y4), point_seg_dist(x2, y2, x3, y3, x4, y4),
               point_seg_dist(x3, y3, x1, y1, x2, y2), point_seg_dist(x4, y4, x1, y1, x2, y2))


def _inside_poly(px, py, pts):
    inside = False
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        if (y1 > py) != (y2 > py) and px < (x2 - x1) * (py - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def cutout_poly(c):
    if c["kind"] == "rect":
        return [(c["x0"], c["y0"]), (c["x1"], c["y0"]), (c["x1"], c["y1"]), (c["x0"], c["y1"])]
    if c["kind"] == "poly":
        return c["pts"]
    raise ValueError("circle has no polygon")


def seg_cutout_dist(x1, y1, x2, y2, c):
    """Distance from a segment (centreline) to a cutout; 0 when it touches or lies inside."""
    if c["kind"] == "circle":
        return max(0.0, point_seg_dist(c["cx"], c["cy"], x1, y1, x2, y2) - c["r"])
    pts = cutout_poly(c)
    if _inside_poly(x1, y1, pts) or _inside_poly(x2, y2, pts):
        return 0.0
    return min(seg_seg_dist((x1, y1, x2, y2), (*pts[i], *pts[(i + 1) % len(pts)])) for i in range(len(pts)))


def point_cutout_dist(px, py, c):
    return seg_cutout_dist(px, py, px, py, c)


# ----------------------------------------------------------------------------- data
@dataclass
class Stackup:
    names: List[str]
    cu_um: List[float]          # copper thickness per layer
    diel_um: List[float]        # dielectric thickness between layer i and i+1
    er: float = 4.4

    @classmethod
    def standard(cls, n_layers=4, cu_um=70.0, diel_um=200.0, er=4.4):
        names = ["F.Cu"] + ["In%d.Cu" % i for i in range(1, n_layers - 1)] + ["B.Cu"]
        return cls(names, [cu_um] * n_layers, [diel_um] * (n_layers - 1), er)

    @property
    def n(self):
        return len(self.names)

    def z_mm(self, i):
        """Mid-plane height of layer i below the top surface, mm (top layer at its own half-thickness)."""
        z = self.cu_um[0] / 2000.0
        for k in range(i):
            z += (self.cu_um[k] / 2 + self.diel_um[k] + self.cu_um[k + 1] / 2) / 1000.0
        return z

    @property
    def thickness_mm(self):
        return (sum(self.cu_um) + sum(self.diel_um)) / 1000.0


@dataclass
class Seg:
    layer: int
    x1: float
    y1: float
    x2: float
    y2: float
    w: float
    net: str
    path: int            # id of the continuous path this segment belongs to
    s0: float            # path length at the start of the segment
    role: str = "turn"   # "turn" | "tail" | "stub"

    @property
    def length(self):
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)


@dataclass
class Via:
    x: float
    y: float
    dia: float
    drill: float
    net: str
    label: str = ""


@dataclass
class Layout:
    stackup: Stackup
    segs: List[Seg] = field(default_factory=list)
    vias: List[Via] = field(default_factory=list)
    cutouts: List[dict] = field(default_factory=list)
    layer_info: dict = field(default_factory=dict)   # layer -> dict(winding, turns, width, pitch, sign)
    params: dict = field(default_factory=dict)
    _next_path: int = 0

    def add_path(self, layer, pts, w, net, role="turn"):
        pid = self._next_path
        self._next_path += 1
        s = 0.0
        for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
            if (x1, y1) == (x2, y2):
                continue
            seg = Seg(layer, x1, y1, x2, y2, w, net, pid, s, role)
            self.segs.append(seg)
            s += seg.length
        return pid

    def layer_turn_length_m(self, layer):
        return sum(s.length for s in self.segs if s.layer == layer and s.role == "turn") * 1e-3

    def bbox(self, margin=0.0):
        xs, ys = [], []
        for s in self.segs:
            xs += [s.x1 - s.w / 2, s.x1 + s.w / 2, s.x2 - s.w / 2, s.x2 + s.w / 2]
            ys += [s.y1 - s.w / 2, s.y1 + s.w / 2, s.y2 - s.w / 2, s.y2 + s.w / 2]
        for v in self.vias:
            xs += [v.x - v.dia / 2, v.x + v.dia / 2]
            ys += [v.y - v.dia / 2, v.y + v.dia / 2]
        for c in self.cutouts:
            if c["kind"] == "circle":
                xs += [c["cx"] - c["r"], c["cx"] + c["r"]]
                ys += [c["cy"] - c["r"], c["cy"] + c["r"]]
            else:
                for (x, y) in cutout_poly(c):
                    xs.append(x)
                    ys.append(y)
        return (min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin)


# ----------------------------------------------------------------------------- paths
def rect_spiral(ax, ay, pitch, turns, xa=0.0):
    """Counter-clockwise rectangular spiral growing outward from the inner start (xa, -ay).

    ax, ay: centre-line half sizes of the innermost turn; pitch: centre-to-centre turn spacing.
    The outer end is (xa, -(ay + turns*pitch)): both ends sit on the bottom edge, so the turns can be
    connected from outside (outer end) and through a via (inner end).
    """
    if abs(xa) >= ax:
        raise ValueError("anchor |xa| must be smaller than ax")
    pts = [(xa, -ay)]
    for k in range(turns):
        R = ax + k * pitch
        T = ay + k * pitch
        pts += [(R, -(ay + k * pitch)), (R, T), (-R, T), (-R, -(ay + (k + 1) * pitch))]
    pts.append((xa, -(ay + turns * pitch)))
    return pts


def ellipse_spiral(ax, ay, pitch, turns, xa=0.0, pts_per_turn=64):
    """Counter-clockwise elliptic (circular when ax = ay) spiral, same end positions as rect_spiral (xa must be 0)."""
    if xa != 0.0:
        raise ValueError("circle spiral supports xa = 0 only")
    n = pts_per_turn * turns
    pts = []
    for i in range(n + 1):
        th = -math.pi / 2 + 2 * math.pi * i / pts_per_turn
        g = pitch * (th + math.pi / 2) / (2 * math.pi)
        pts.append(((ax + g) * math.cos(th) , (ay + g) * math.sin(th)))
    pts[0] = (0.0, -ay)
    pts[-1] = (0.0, -(ay + turns * pitch))
    return pts


def round_corners(pts, c, arc_n=0):
    """Replace every interior vertex of a polyline by a chamfer (arc_n = 0) or an arc of `arc_n` chords.

    c: corner size (distance cut from each side); it is limited to 45 % of the shorter adjacent segment.
    """
    if c <= 0:
        return list(pts)
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
        l1, l2 = math.dist(p0, p1), math.dist(p1, p2)
        cc = min(c, 0.45 * l1, 0.45 * l2)
        a = (p1[0] + (p0[0] - p1[0]) * cc / l1, p1[1] + (p0[1] - p1[1]) * cc / l1)
        b = (p1[0] + (p2[0] - p1[0]) * cc / l2, p1[1] + (p2[1] - p1[1]) * cc / l2)
        out.append(a)
        if arc_n > 0:   # quadratic Bezier through the corner = good fillet for right angles
            for k in range(1, arc_n):
                t = k / arc_n
                out.append(((1 - t) ** 2 * a[0] + 2 * t * (1 - t) * p1[0] + t * t * b[0],
                            (1 - t) ** 2 * a[1] + 2 * t * (1 - t) * p1[1] + t * t * b[1]))
        out.append(b)
    out.append(pts[-1])
    return out


def spiral_path(shape, ax, ay, pitch, turns, direction="ccw", corner=0.0, xa=0.0, arc_n=4):
    """Outward spiral polyline starting at (xa, -ay). shape: rect | octagon | racetrack | circle."""
    if shape == "circle":
        pts = ellipse_spiral(ax, ay, pitch, turns, xa if direction == "ccw" else -xa)
    else:
        pts = rect_spiral(ax, ay, pitch, turns, xa if direction == "ccw" else -xa)
        if shape == "octagon":
            pts = round_corners(pts, corner or pitch * 0.9, 0)
        elif shape == "racetrack":
            pts = round_corners(pts, corner or pitch * 1.2, arc_n)
        elif shape != "rect":
            raise ValueError("shape must be rect, octagon, racetrack or circle")
    if direction == "cw":
        pts = [(-x, y) for x, y in pts]
    elif direction != "ccw":
        raise ValueError("direction must be 'ccw' or 'cw'")
    return pts


def c_ring_path(ax, ay, corner=0.0):
    """One open turn (a C) around the centre leg: up the right side, across the top, down the left side.

    The ends are at (+ax, -ay) and (-ax, -ay); the bottom is left open so vias of other windings can pass.
    """
    return round_corners([(ax, -ay), (ax, ay), (-ax, ay), (-ax, -ay)], corner, 0)


# ----------------------------------------------------------------------------- transformer builder
@dataclass
class XfmrSpec:
    core: str = "E22/6/16"
    halves: str = "EI"
    sequence: str = "PSPS"      # one letter per copper layer, top to bottom; P = primary, S = secondary
    n_p: int = 2                 # primary turns per layer (the two primary layers are in series)
    w_p: float = 2.0             # primary track width, mm
    pitch_p: float = 2.4         # primary turn pitch, mm
    shape: str = "rect"
    corner: float = 0.0
    cu_um: float = 70.0
    diel_um: float = 200.0
    er: float = 4.4
    slot_tol: float = 0.2        # slot oversize around each core leg, mm
    edge_clr: float = 0.3        # copper to routed slot, mm
    clearance: float = 0.2       # copper to copper, mm
    via_dia: float = 1.0
    via_drill: float = 0.5
    term_dia: float = 1.4
    term_drill: float = 0.7
    sec_array: Tuple[int, int] = (2, 3)   # secondary terminal via array (columns, rows)
    board_margin: float = 1.5


def build_transformer(spec: XfmrSpec) -> Layout:
    """Two windings on one core. Primary: two spirals in series (inner-end via joins them, terminals P_IN /
    P_OUT at the outer ends). Secondary: one open turn (C) per layer, all secondary layers in parallel, terminals
    S_A / S_B are via arrays below the winding. Nets are PRI and SEC (each winding is one copper conductor)."""
    seq = spec.sequence.upper()
    n = len(seq)
    if seq.count("P") != 2 or seq.count("S") < 1 or set(seq) - set("PS"):
        raise ValueError("builder supports exactly two series primary layers and >= 1 parallel secondary layers")
    core = get_core(spec.core)
    stack = Stackup.standard(n, spec.cu_um, spec.diel_um, spec.er)
    lay = Layout(stack, cutouts=core_cutouts(core, spec.slot_tol))
    hx, hy = core.centre_leg_half_extents()
    x_in = hx + spec.slot_tol + spec.edge_clr
    y_in = hy + spec.slot_tol + spec.edge_clr
    x_out = core.E_in / 2.0 - spec.slot_tol - spec.edge_clr
    ax_p, ay_p = x_in + spec.w_p / 2, y_in + spec.w_p / 2
    need = (spec.n_p - 1) * spec.pitch_p + spec.w_p
    if x_out - x_in < need - 1e-9:
        raise ValueError("primary turns need %.2f mm but the window offers %.2f mm" % (need, x_out - x_in))
    yE = -(ay_p + spec.n_p * spec.pitch_p)
    dxt = spec.term_dia / 2 + spec.clearance / 2 + 0.3
    p_layers = [i for i, c in enumerate(seq) if c == "P"]
    s_layers = [i for i, c in enumerate(seq) if c == "S"]
    for k, li in enumerate(p_layers):
        direction = "ccw" if k == 0 else "cw"
        pts = spiral_path(spec.shape, ax_p, ay_p, spec.pitch_p, spec.n_p, direction, spec.corner)
        end_x = -dxt if k == 0 else dxt
        pts[-1] = (end_x, yE)
        lay.add_path(li, pts, spec.w_p, "PRI")
        lay.add_path(li, [(end_x, yE), (end_x, yE - 2.2)], min(spec.w_p, spec.term_dia), "PRI", "stub")
        for j in range(2):
            lay.vias.append(Via(end_x, yE - j * 2.2, spec.term_dia, spec.term_drill, "PRI", "P_IN" if k == 0 else "P_OUT"))
        lay.layer_info[li] = dict(winding="P", turns=spec.n_p, width=spec.w_p, pitch=spec.pitch_p,
                                  sign=1, direction=direction)
    lay.vias.append(Via(0.0, -ay_p, spec.via_dia, spec.via_drill, "PRI", "P_MID"))

    w_s = x_out - x_in
    ax_s, ay_s = x_in + w_s / 2, y_in + w_s / 2
    cols, rows = spec.sec_array
    pitch_v = spec.term_dia + 0.5
    y_first = yE - 2.4
    y_last = y_first - (rows - 1) * pitch_v
    tail_w = (cols - 1) * pitch_v + spec.term_dia + 0.4
    ring = c_ring_path(ax_s, ay_s, spec.corner)
    for li in s_layers:
        lay.add_path(li, ring, w_s, "SEC")
        for side in (1, -1):
            lay.add_path(li, [(side * ax_s, -ay_s), (side * ax_s, y_last)], tail_w, "SEC", "tail")
        lay.layer_info[li] = dict(winding="S", turns=1, width=w_s, pitch=0.0, sign=-1, direction="ccw")
    for side, label in ((1, "S_A"), (-1, "S_B")):
        for c in range(cols):
            for r in range(rows):
                lay.vias.append(Via(side * ax_s + (c - (cols - 1) / 2) * pitch_v, y_first - r * pitch_v,
                                    spec.term_dia, spec.term_drill, "SEC", label))
    lay.params = dict(spec=spec, core=core, x_in=x_in, x_out=x_out, y_in=y_in, ax_p=ax_p, ay_p=ay_p,
                      ax_s=ax_s, ay_s=ay_s, w_s=w_s, yE=yE, sequence=seq, halves=spec.halves)
    return lay


# ----------------------------------------------------------------------------- inductor builder
@dataclass
class IndSpec:
    shape: str = "rect"
    n_layers: int = 2            # series layers (even, or odd with bridge=True)
    turns: int = 5               # turns per layer
    w: float = 0.5               # track width, mm
    pitch: float = 0.9
    ax: float = 4.0              # centre-line half size of the innermost turn (x), mm
    ay: float = 4.0
    corner: float = 0.0
    cu_um: float = 35.0
    diel_um: float = 200.0
    er: float = 4.4
    clearance: float = 0.2
    via_dia: float = 0.6
    via_drill: float = 0.3
    bridge: bool = False         # odd layer count: the inner end returns on one extra bridge layer
    core: Optional[str] = None   # optional planar core: its slots are added (centre leg must fit inside ax/ay)
    slot_tol: float = 0.2
    edge_clr: float = 0.3
    layers: Optional[Tuple[int, ...]] = None   # physical copper layer indices (0 = F.Cu) used by the series spirals
    stack_n: int = 0             # copper layers in the board stackup (0 = just the layers the coil needs)


def _circle_dist_ok(px, py, c, r):
    return math.hypot(px - c[0], py - c[1]) >= r - 1e-9


# ----------------------------------------------------------------------------- series link vias
LINK_MARGIN = 0.05


def series_link_counts(n_layers: int) -> Tuple[int, int]:
    """(inner link vias, outer link vias) of an n_layers series coil.

    Even transitions k -> k+1 (k = 0, 2, ..) join inner ends, odd ones join outer ends; an odd layer count adds
    one inner via from the last spiral to the bridge layer."""
    n_inner = sum(1 for k in range(n_layers - 1) if k % 2 == 0) + (1 if n_layers % 2 == 1 else 0)
    n_outer = sum(1 for k in range(n_layers - 1) if k % 2 == 1)
    return n_inner, n_outer


def staggered_grid(n: int) -> List[Tuple[float, float]]:
    """Compact 2D arrangement of n points in grid units: every point has its own column (distinct x) and the rows
    alternate, so a straight stub running along +y / -y or along +-x from any point never meets another point."""
    if n <= 0:
        return []
    if n == 1:
        return [(0.0, 0.0)]
    if n == 2:
        return [(-0.5, -0.5), (0.5, 0.5)]
    return [(i - (n - 1) / 2.0, -0.5 if i % 2 == 0 else 0.5) for i in range(n)]


def inner_grid_half_extent(spec: "IndSpec", w: Optional[float] = None) -> float:
    """Half size (from the grid centre) of the inner-via cluster plus via radius, mm."""
    M = len(spec.layers) if spec.layers is not None else spec.n_layers
    n_inner, _ = series_link_counts(M)
    pv = spec.via_dia + spec.clearance + LINK_MARGIN
    g = staggered_grid(n_inner)
    if not g:
        return 0.0
    return max(max(abs(x), abs(y)) for x, y in g) * pv + spec.via_dia / 2.0


def inner_opening_needed(spec: "IndSpec", w: Optional[float] = None) -> float:
    """Minimum distance from the coil centre to the inner copper edge that fits the staggered inner vias."""
    M = len(spec.layers) if spec.layers is not None else spec.n_layers
    n_inner, _ = series_link_counts(M)
    if n_inner <= 1:
        return spec.via_dia / 2.0 + spec.clearance
    return inner_grid_half_extent(spec, w) + spec.clearance + LINK_MARGIN


def _core_band(spec: "IndSpec", cuts) -> Optional[Tuple[float, float]]:
    """Core coils: (y_bottom_of_centre_slot, y of the inner-turn centre line at the -Y side) or None."""
    if not cuts:
        return None
    c = cuts[0]
    yb = c["cy"] - c["r"] if c["kind"] == "circle" else (min(p[1] for p in c["pts"]) if c["kind"] == "poly" else c["y0"])
    return yb, -spec.ay


def _plan_series_links(spec: "IndSpec", yE: float, cuts) -> dict:
    """Positions of every series link via and SMD terminal, plus how each spiral end reaches its via / pad.

    Inner links (even transitions + bridge link) sit on a compact staggered 2D grid centred in the inner opening
    (core coils: in the band between the centre-leg slot and the first turn on the -Y side). Every inner via has its
    own x, so the innermost turn of each participating layer reaches it with one straight stub: downward from the
    inner bottom edge when that half of the edge carries this layer's turn, otherwise sideways to the side wall
    (coreless), or straight toward the centre-leg slot (core).
    Outer links (odd transitions) and the two SMD terminals sit in one row beyond the outermost turn on the -Y side,
    spaced in x; each participating outer end is extended along its own outer bottom edge to its via / pad x and
    then leaves straight outward, so no stub passes a neighbour."""
    M = spec.n_layers
    odd = M % 2 == 1
    clr, w, vd = spec.clearance, spec.w, spec.via_dia
    R = vd / 2.0
    sw = min(w, vd)
    core = bool(cuts)
    inner_k = [k for k in range(M - 1) if k % 2 == 0]
    outer_k = [k for k in range(M - 1) if k % 2 == 1]
    inner_ids = list(inner_k) + ([M - 1] if odd else [])      # M-1 marks the bridge link
    pv = vd + clr + LINK_MARGIN
    plan = {"inner": {}, "outer": {}, "core": core, "pv": pv}

    # ---------------- inner links
    g = staggered_grid(len(inner_ids))
    if core:
        yb = _core_band(spec, cuts)[0]
        top_cu = -spec.ay + w / 2.0                  # inner edge of the first turn on the -Y side
        lo = top_cu + clr + R + LINK_MARGIN          # lowest via centre
        hi = yb - spec.edge_clr - R - LINK_MARGIN    # highest via centre
        ys = [p[1] for p in g] or [0.0]
        span = (max(ys) - min(ys)) * pv
        if hi - lo >= span - 1e-9:
            cy = 0.5 * (lo + hi) - 0.5 * (max(ys) + min(ys)) * pv
        else:
            cy = lo - min(ys) * pv                  # not enough band: sit next to the turn (validate reports it)
        cx = 0.0
    else:
        cx, cy = 0.0, 0.0
    for kid, (gx, gy) in zip(inner_ids, g):
        plan["inner"][kid] = (cx + gx * pv, cy + gy * pv)

    # ---------------- outer links and terminals
    step = max(vd, w, 0.3) + clr + LINK_MARGIN
    items = []          # (key, layer_a, layer_b or None)
    if M == 1:
        items = [("L_IN", 0, None)]
    else:
        items.append(("L_IN", 0, None))
        for k in outer_k:
            items.append((k, k, k + 1))
        if not odd:
            items.append(("L_OUT", M - 1, None))
    n = len(items)
    xs = [(i - (n - 1) / 2.0) * step for i in range(n)]
    # far enough out that the (possibly wide) SMD terminal pads keep >= clearance from the outer turns
    y_row = yE - w / 2.0 - clr - max(R, max(w, 0.3) / 2.0) - LINK_MARGIN
    for (key, _, _), x in zip(items, xs):
        if isinstance(key, int):
            plan["outer"][key] = (x, y_row)
        else:
            plan[key] = (x, y_row)
    plan["y_row"] = y_row
    plan["step"] = step
    if odd:
        # bridge layer: from the bridge via in the inner grid straight out to L_OUT in the outer row
        bx = plan["inner"][M - 1][0]
        plan["L_OUT"] = (bx, y_row - (0.0 if M == 1 else 0.0))
        if M == 1:
            plan["L_IN"] = (bx, y_row)
    plan["sw"] = sw
    return plan


def _inner_stub(spec: "IndSpec", layer: int, via: Tuple[float, float], core: bool, cuts) -> List[Tuple[float, float]]:
    """Polyline from this layer's innermost turn to its inner link via (last point = via centre)."""
    vx, vy = via
    ay, ax = spec.ay, spec.ax
    ccw = layer % 2 == 0
    if spec.shape == "circle":
        L = math.hypot(vx, vy)
        if L < 1e-12:
            return [(0.0, -ay), (vx, vy)]
        # the innermost turn of a circular spiral is an Archimedean curve: follow the ray from the centre
        # through the via outward and stop at its first crossing of this layer's spiral
        ux, uy = vx / L, vy / L
        pts = spiral_path("circle", ax, ay, spec.pitch, max(1, spec.turns), "ccw" if ccw else "cw")
        best = None
        for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
            dx, dy = x2 - x1, y2 - y1
            den = ux * dy - uy * dx
            if abs(den) < 1e-15:
                continue
            t = (x1 * dy - y1 * dx) / den            # distance from centre along the ray
            u = (x1 * uy - y1 * ux) / den            # position along the segment
            if t > L * 0.5 and -1e-9 <= u <= 1.0 + 1e-9 and (best is None or t < best):
                best = t
        if best is None:
            best = ax
        return [(ux * best, uy * best), (vx, vy)]
    if abs(vx) < 1e-9 or (ccw and vx > 0) or ((not ccw) and vx < 0):
        return [(vx, -ay), (vx, vy)]                 # down onto the bottom half that carries this layer's turn
    wall = ax if vx > 0 else -ax
    return [(wall, vy), (vx, vy)]                     # sideways onto the side wall of the innermost turn


def _trim_to_junction(pts, J, tol=1e-6):
    """Drop the part of polyline `pts` before the first point along it that coincides with / passes J."""
    for i, ((x1, y1), (x2, y2)) in enumerate(zip(pts[:-1], pts[1:])):
        if point_seg_dist(J[0], J[1], x1, y1, x2, y2) <= tol:
            if math.hypot(pts[i][0] - J[0], pts[i][1] - J[1]) <= tol:
                return list(pts[i:])
            rest = list(pts[i + 1:])
            if rest and math.hypot(rest[0][0] - J[0], rest[0][1] - J[1]) <= tol:
                return rest
            return [tuple(J)] + rest
    return list(pts)


def _trim_end_to_junction(pts, J, tol=1e-6):
    """Drop the part of polyline pts after the last point along it that coincides with / passes J."""
    for i in range(len(pts) - 2, -1, -1):
        (x1, y1), (x2, y2) = pts[i], pts[i + 1]
        if point_seg_dist(J[0], J[1], x1, y1, x2, y2) <= tol:
            if math.hypot(x2 - J[0], y2 - J[1]) <= tol:
                return list(pts[:i + 2])
            if math.hypot(x1 - J[0], y1 - J[1]) <= tol:
                return list(pts[:i + 1])
            return list(pts[:i + 1]) + [tuple(J)]
    return list(pts)


def _vertical_outer_hit(pts, x):
    """Circle spirals: where the vertical line at x crosses the outermost turn on the -Y (outer row) side."""
    best = None
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        if abs(x2 - x1) < 1e-15:
            continue
        t = (x - x1) / (x2 - x1)
        if -1e-9 <= t <= 1.0 + 1e-9:
            y = y1 + t * (y2 - y1)
            if y < 0 and (best is None or y < best[1]):
                best = (x, y)
    return best if best is not None else (x, pts[-1][1])


def build_spiral_inductor(spec: IndSpec) -> Layout:
    """One winding, `n_layers` spirals in series (alternating direction so the turns add), net COIL.
    Terminals L_IN (layer 0, outer end) and L_OUT (last layer outer end, or bridge layer for odd counts)."""
    sel = None
    if spec.layers is not None:
        sel = sorted(set(int(i) for i in spec.layers))
        if not sel:
            raise ValueError("select at least one copper layer for the inductor")
        spec = dataclasses.replace(spec, n_layers=len(sel), layers=tuple(sel))
    odd = spec.n_layers % 2 == 1
    if odd and not spec.bridge:
        if sel is None:
            raise ValueError("odd layer counts need bridge=True (the inner end must leave on another layer)")
        spec = dataclasses.replace(spec, bridge=True)
    n = max(2, spec.n_layers + (1 if spec.bridge else 0))
    bridge_phys = None
    if sel is not None:
        n_board = max(spec.stack_n, max(sel) + 1, n)
        if min(sel) < 0:
            raise ValueError("copper layer index out of range")
        if odd:
            free = [i for i in range(n_board) if i not in sel]
            if not free:   # every copper layer carries a spiral: add the bridge on one extra layer
                n_board += 1
                free = [n_board - 1]
            bridge_phys = free[-1]
        n = n_board
    stack = Stackup.standard(n, spec.cu_um, spec.diel_um, spec.er)
    cuts = core_cutouts(get_core(spec.core), spec.slot_tol) if spec.core else []
    if cuts and spec.n_layers > 2:
        # core coil: open a band between the centre-leg slot and the first turn on the -Y side that fits the
        # staggered inner link vias (>= edge clearance to the slot, >= clearance to the turn)
        yb = _core_band(spec, cuts)[0]
        n_inner, _ = series_link_counts(spec.n_layers)
        pv = spec.via_dia + spec.clearance + LINK_MARGIN
        g = staggered_grid(n_inner)
        rows = (max(p[1] for p in g) - min(p[1] for p in g)) * pv if g else 0.0
        band = rows + spec.via_dia + 2 * LINK_MARGIN + spec.edge_clr + spec.clearance
        ay_need = -yb + band + spec.w / 2.0
        if spec.ay < ay_need - 1e-9:
            spec = dataclasses.replace(spec, ay=round(ay_need, 4))
    lay = Layout(stack, cutouts=cuts)
    yE = -(spec.ay + spec.turns * spec.pitch)
    M = spec.n_layers
    paths = {}
    for k in range(M):
        direction = "ccw" if k % 2 == 0 else "cw"
        paths[k] = spiral_path(spec.shape, spec.ax, spec.ay, spec.pitch, spec.turns, direction, spec.corner)
        lay.layer_info[k] = dict(winding="L", turns=spec.turns, width=spec.w, pitch=spec.pitch, sign=1,
                                 direction=direction)
    plan = _plan_series_links(spec, yE, cuts)
    sw = plan["sw"]

    # outer ends: every layer's outermost turn ends on its own via / pad x, reached along the outer bottom edge
    outer_x = {}
    outer_x[0] = plan["L_IN"][0]
    for k, (vx, vy) in plan["outer"].items():
        outer_x[k] = vx
        outer_x[k + 1] = vx
    if not odd and M > 1:
        outer_x[M - 1] = plan["L_OUT"][0]
    outer_join = {}     # layer -> point where its outer stub meets its spiral
    for k, x in outer_x.items():
        pts = paths[k]
        ccw = k % 2 == 0
        # the outer turn arrives at (0, yE) from -x on ccw layers and from +x on cw layers
        backward = (x < -1e-9) if ccw else (x > 1e-9)
        if not backward:
            # the via / pad lies beyond the spiral end: extend the outer turn forward to it
            if abs(pts[-1][0] - x) > 1e-9:
                pts.append((x, yE))
            outer_join[k] = (x, yE)
        elif spec.shape == "circle":
            # the outer stub runs straight inward along x and meets the curved outer turn itself
            J = _vertical_outer_hit(pts, x)
            paths[k] = _trim_end_to_junction(pts, J)
            outer_join[k] = J
        else:
            # the outer turn lies on y = yE: stop it right at the stub foot (x, yE), dropping the tail to x = 0
            paths[k] = _trim_end_to_junction(pts, (x, yE))
            outer_join[k] = (x, yE)
    # inner ends: where this layer's inner stub meets its innermost turn, drop the unused piece of the first turn
    # before that junction, so each layer is one clean chain inner via -> J -> spiral -> outer via / pad
    for kid, via in plan["inner"].items():
        for li in ((kid,) if (odd and kid == M - 1) else (kid, kid + 1)):
            if li < M:
                paths[li] = _trim_to_junction(paths[li], _inner_stub(spec, li, via, bool(cuts), cuts)[0])
    for k in range(M):
        lay.add_path(k, paths[k], spec.w, "COIL")

    # inner links
    for kid, (vx, vy) in plan["inner"].items():
        if odd and kid == M - 1:
            lay.vias.append(Via(vx, vy, spec.via_dia, spec.via_drill, "COIL", "v%d%d" % (M - 1, M)))
            lay.add_path(M - 1, _inner_stub(spec, M - 1, (vx, vy), bool(cuts), cuts), sw, "COIL", "stub")
            continue
        lay.vias.append(Via(vx, vy, spec.via_dia, spec.via_drill, "COIL", "v%d%d" % (kid, kid + 1)))
        for li in (kid, kid + 1):
            lay.add_path(li, _inner_stub(spec, li, (vx, vy), bool(cuts), cuts), sw, "COIL", "stub")
    # outer links
    for k, (vx, vy) in plan["outer"].items():
        lay.vias.append(Via(vx, vy, spec.via_dia, spec.via_drill, "COIL", "v%d%d" % (k, k + 1)))
        for li in (k, k + 1):
            lay.add_path(li, [outer_join.get(li, (vx, yE)), (vx, vy)], sw, "COIL", "stub")
    # SMD terminal pads (no plated hole)
    px, py = plan["L_IN"]
    lay.vias.append(Via(px, py, max(spec.w, 0.3), 0.0, "COIL", "L_IN"))
    if M > 1:
        lay.add_path(0, [outer_join.get(0, (px, yE)), (px, py)], sw, "COIL", "stub")
    if not odd:
        qx, qy = plan["L_OUT"]
        lay.vias.append(Via(qx, qy, max(spec.w, 0.3), 0.0, "COIL", "L_OUT"))
        lay.add_path(M - 1, [outer_join.get(M - 1, (qx, yE)), (qx, qy)], sw, "COIL", "stub")
    else:
        b = M
        bx, by = plan["inner"][M - 1]
        qx, qy = plan["L_OUT"]
        lay.add_path(b, [(bx, by), (qx, qy)], sw, "COIL", "stub")
        lay.vias.append(Via(qx, qy, max(spec.via_dia, 0.3), 0.0, "COIL", "L_OUT"))
        if M == 1:
            # single spiral: its inner end leaves through the bridge via, its outer end is L_IN
            lay.add_path(0, [outer_join.get(0, (px, yE)), (px, py)], sw, "COIL", "stub")
    lay.params = dict(spec=spec, yE=yE, sequence="L" * spec.n_layers, halves="EI", links=plan)
    if sel is not None:
        # move the logical series layers (0..n_layers-1, bridge last) onto the chosen physical copper layers
        remap = {k: sel[k] for k in range(spec.n_layers)}
        if odd:
            remap[spec.n_layers] = bridge_phys
        for sg in lay.segs:
            sg.layer = remap.get(sg.layer, sg.layer)
        lay.layer_info = {remap.get(k, k): v for k, v in lay.layer_info.items()}
        lay.params["coil_layers"] = list(sel)
        lay.params["bridge_layer"] = bridge_phys
    return lay


# ----------------------------------------------------------------------------- validation
@dataclass
class Issue:
    kind: str
    message: str
    value: float = 0.0


def _bbox_gap(a, b):
    return max(a[0] - b[2], b[0] - a[2], a[1] - b[3], b[1] - a[3])


def validate(layout: Layout, clearance=0.2, edge_clearance=0.3, min_width=0.1,
             min_vertical_mm=None, min_lateral_mm=None, primary="PRI", secondary="SEC"):
    """Run the geometric checks. Returns (issues, metrics). An empty issue list means all checks passed.

    Metrics: min_clearance (copper-copper, mm), min_edge (copper-slot, mm), isolation_lateral_mm and
    isolation_vertical_mm (primary-secondary).
    """
    issues = []
    segs, vias = layout.segs, layout.vias
    min_cl = math.inf
    contacts, deferred = {}, []
    # same-layer copper
    for i, a in enumerate(segs):
        ba = (min(a.x1, a.x2) - a.w / 2, min(a.y1, a.y2) - a.w / 2, max(a.x1, a.x2) + a.w / 2, max(a.y1, a.y2) + a.w / 2)
        if a.w < min_width:
            issues.append(Issue("width", "track %.3f mm narrower than %.3f" % (a.w, min_width), a.w))
        for b in segs[i + 1:]:
            if a.layer != b.layer:
                continue
            bb = (min(b.x1, b.x2) - b.w / 2, min(b.y1, b.y2) - b.w / 2, max(b.x1, b.x2) + b.w / 2, max(b.y1, b.y2) + b.w / 2)
            if _bbox_gap(ba, bb) > clearance + 1.0:
                continue
            d = seg_seg_dist((a.x1, a.y1, a.x2, a.y2), (b.x1, b.y1, b.x2, b.y2)) - a.w / 2 - b.w / 2
            if a.net == b.net:
                if a.path != b.path:
                    mid = ((a.x1 + a.x2) / 2.0, (a.y1 + a.y2) / 2.0)
                    if d <= 1e-9:
                        contacts.setdefault((a.layer, a.path, b.path), []).append(mid)
                        contacts.setdefault((a.layer, a.path, b.path), []).append(((b.x1 + b.x2) / 2.0, (b.y1 + b.y2) / 2.0))
                        continue            # deliberate joint between two paths of one conductor
                    if d < clearance - 1e-9:
                        deferred.append((a, b, d, [mid, (a.x1, a.y1), (a.x2, a.y2), (b.x1, b.y1), (b.x2, b.y2)]))   # near a joint? decided after all contacts are known
                        continue
                else:
                    sm_a, sm_b = a.s0 + a.length / 2, b.s0 + b.length / 2
                    if abs(sm_a - sm_b) < 4.0 * (a.w + clearance) + a.length / 2 + b.length / 2:
                        continue            # neighbours along the same trace
            min_cl = min(min_cl, d)
            if d < clearance - 1e-9:
                issues.append(Issue("clearance", "layer %s: %s track vs %s track gap %.3f mm < %.3f (at %.1f,%.1f)" %
                                    (layout.stackup.names[a.layer], a.net, b.net, d, clearance, a.x1, a.y1), d))
    for a, b, d, mid in deferred:
        # two paths of one conductor that touch: gaps next to the joint are a concave corner of merged copper
        r = 4.0 * (a.w + clearance)
        cs = contacts.get((a.layer, a.path, b.path), []) + contacts.get((a.layer, b.path, a.path), [])
        near = any(math.hypot(m[0] - c[0], m[1] - c[1]) < r for c in cs for m in mid)
        if near:
            continue
        min_cl = min(min_cl, d)
        issues.append(Issue("clearance", "layer %s: %s track vs %s track gap %.3f mm < %.3f (at %.1f,%.1f)" %
                            (layout.stackup.names[a.layer], a.net, b.net, d, clearance, a.x1, a.y1), d))
    # vias against copper on every layer (through vias)
    for v in vias:
        touched = set()
        for s in segs:
            if s.net == v.net and point_seg_dist(v.x, v.y, s.x1, s.y1, s.x2, s.y2) - s.w / 2 - v.dia / 2 <= 1e-9:
                touched.add(s.layer)
        for s in segs:
            d = point_seg_dist(v.x, v.y, s.x1, s.y1, s.x2, s.y2) - s.w / 2 - v.dia / 2
            if s.net == v.net and (d <= 1e-9 or s.layer in touched):
                continue                    # via sits on its own conductor on that layer: merged copper
            min_cl = min(min_cl, d)
            if d < clearance - 1e-9:
                issues.append(Issue("clearance", "via %s at (%.2f,%.2f) vs %s on %s: gap %.3f mm < %.3f" %
                                    (v.net, v.x, v.y, s.net, layout.stackup.names[s.layer], d, clearance), d))
    for i, v in enumerate(vias):
        for u in vias[i + 1:]:
            d = math.hypot(u.x - v.x, u.y - v.y) - u.dia / 2 - v.dia / 2
            if u.net == v.net and d <= 1e-9:
                continue
            min_cl = min(min_cl, d)
            if d < clearance - 1e-9:
                issues.append(Issue("clearance", "via %s vs via %s gap %.3f mm" % (v.net, u.net, d), d))
    # copper to routed slots
    min_edge = math.inf
    for c in layout.cutouts:
        for s in segs:
            d = seg_cutout_dist(s.x1, s.y1, s.x2, s.y2, c) - s.w / 2
            min_edge = min(min_edge, d)
            if d < edge_clearance - 1e-9:
                issues.append(Issue("slot", "%s track on %s is %.3f mm from slot %s (< %.3f)" %
                                    (s.net, layout.stackup.names[s.layer], d, c["name"], edge_clearance), d))
        for v in vias:
            d = point_cutout_dist(v.x, v.y, c) - v.dia / 2
            min_edge = min(min_edge, d)
            if d < edge_clearance - 1e-9:
                issues.append(Issue("slot", "via %s is %.3f mm from slot %s" % (v.net, d, c["name"]), d))
    metrics = {"min_clearance": min_cl, "min_edge": min_edge}
    # isolation primary / secondary
    P = lambda net: net == primary
    S = lambda net: net == secondary
    lat = math.inf
    for v in vias:
        for s in segs:
            if (P(v.net) and S(s.net)) or (S(v.net) and P(s.net)):
                lat = min(lat, point_seg_dist(v.x, v.y, s.x1, s.y1, s.x2, s.y2) - s.w / 2 - v.dia / 2)
    for i, v in enumerate(vias):
        for u in vias[i + 1:]:
            if (P(v.net) and S(u.net)) or (S(v.net) and P(u.net)):
                lat = min(lat, math.hypot(u.x - v.x, u.y - v.y) - u.dia / 2 - v.dia / 2)
    for a in segs:
        for b in segs:
            if a.layer == b.layer and P(a.net) and S(b.net):
                lat = min(lat, seg_seg_dist((a.x1, a.y1, a.x2, a.y2), (b.x1, b.y1, b.x2, b.y2)) - a.w / 2 - b.w / 2)
    vert = math.inf
    kinds = {}
    for s in segs:
        kinds.setdefault(s.layer, set()).add("P" if P(s.net) else "S" if S(s.net) else "-")
    for i in range(layout.stackup.n - 1):
        if (kinds.get(i, set()) & {"P"} and kinds.get(i + 1, set()) & {"S"}) or \
           (kinds.get(i, set()) & {"S"} and kinds.get(i + 1, set()) & {"P"}):
            vert = min(vert, layout.stackup.diel_um[i] / 1000.0)
    metrics["isolation_lateral_mm"] = lat
    metrics["isolation_vertical_mm"] = vert
    if min_lateral_mm is not None and lat < min_lateral_mm:
        issues.append(Issue("isolation", "lateral primary-secondary distance %.3f mm < %.3f" % (lat, min_lateral_mm), lat))
    if min_vertical_mm is not None and vert < min_vertical_mm:
        issues.append(Issue("isolation", "vertical primary-secondary dielectric %.3f mm < %.3f" % (vert, min_vertical_mm), vert))
    return issues, metrics


def window_utilization(core: Core, halves, layers_info, cu_um):
    """Copper cross-section in one window / window area (the usual window fill factor)."""
    area_cu = sum(i["turns"] * i["width"] * cu_um[k] / 1000.0 for k, i in layers_info.items())
    area_win = core.window_width * core.window_height(halves)
    return area_cu / area_win


def board_fits_window(layout: Layout, core: Core, halves="EI"):
    """True when the PCB thickness fits the window height (EI: E half + plate)."""
    return layout.stackup.thickness_mm <= core.window_height(halves)


# ----------------------------------------------------------------------------- raster overlap
def coverage_cells(segs, cell=0.2):
    cells = set()
    for s in segs:
        r = s.w / 2
        x0, x1 = min(s.x1, s.x2) - r, max(s.x1, s.x2) + r
        y0, y1 = min(s.y1, s.y2) - r, max(s.y1, s.y2) + r
        for i in range(int(math.floor(x0 / cell)), int(math.ceil(x1 / cell)) + 1):
            cx = (i + 0.5) * cell
            for j in range(int(math.floor(y0 / cell)), int(math.ceil(y1 / cell)) + 1):
                cy = (j + 0.5) * cell
                if point_seg_dist(cx, cy, s.x1, s.y1, s.x2, s.y2) <= r:
                    cells.add((i, j))
    return cells


def overlap_area_mm2(layout: Layout, la: int, lb: int, cell=0.2):
    a = coverage_cells([s for s in layout.segs if s.layer == la], cell)
    b = coverage_cells([s for s in layout.segs if s.layer == lb], cell)
    return len(a & b) * cell * cell


# ----------------------------------------------------------------------------- coreless spiral transformer
@dataclass
class CorelessXfmrSpec:
    shape: str = "rect"
    n_layers: int = 4
    turns_p: int = 4             # primary turns per primary layer
    turns_s: int = 2             # secondary turns per secondary layer
    w_p: float = 0.45            # primary track width, mm
    pitch_p: float = 0.65        # primary pitch, mm
    w_s: float = 0.65            # secondary track width, mm
    pitch_s: float = 0.85        # secondary pitch, mm
    ax_p: float = 2.8            # inner half-size primary (x), mm
    ay_p: float = 2.8
    ax_s: float = 2.8            # inner half-size secondary (x), mm
    ay_s: float = 2.8
    cu_um: float = 70.0
    diel_um: float = 200.0
    er: float = 4.4
    clearance: float = 0.15
    via_dia: float = 0.6
    via_drill: float = 0.3
    layers: Optional[Tuple[int, ...]] = None
    stack_n: int = 0


def coreless_layer_split(sel: Tuple[int, ...]) -> Tuple[List[int], List[int]]:
    """Split selected physical copper layers into interleaved primary and secondary layer lists."""
    ls = sorted(set(int(i) for i in sel))
    if len(ls) < 2:
        raise ValueError("Coreless PCB spiral transformer requires at least 2 copper layers")
    if len(ls) == 2:
        return [ls[0]], [ls[1]]
    if len(ls) == 3:
        return [ls[0], ls[2]], [ls[1]]
    # For >= 4 layers, use alternating P, S, P, S, ... keeping even counts where possible
    p = [ls[i] for i in range(0, len(ls), 2)]
    s = [ls[i] for i in range(1, len(ls), 2)]
    if len(p) % 2 == 1 and len(p) > 2:
        p = p[:-1]
    if len(s) % 2 == 1 and len(s) > 2:
        s = s[:-1]
    return p, s


def build_coreless_transformer(spec: CorelessXfmrSpec) -> Layout:
    """Interleaved coreless PCB spiral transformer with PRI terminals on bottom and SEC terminals on top.

    All PRI vias sit either strictly inside the central opening (below y = 0) or strictly outside the outer
    envelope (bottom edge); all SEC vias sit strictly inside the central opening (above y = 0) or strictly
    outside the outer envelope (top edge). This guarantees clean PRI-SEC galvanic clearance on every layer.
    """
    sel = tuple(sorted(set(int(i) for i in spec.layers))) if spec.layers else tuple(range(max(2, spec.n_layers)))
    p_layers, s_layers = coreless_layer_split(sel)
    n_board = max(spec.stack_n, max(sel) + 1, 2)
    stack = Stackup.standard(n_board, spec.cu_um, spec.diel_um, spec.er)
    lay = Layout(stack, cutouts=[])

    # Inner opening half-size clear of BOTH primary and secondary inner turns
    ay_in = min(spec.ay_p - spec.w_p / 2.0, spec.ay_s - spec.w_s / 2.0)
    ax_in = min(spec.ax_p - spec.w_p / 2.0, spec.ax_s - spec.w_s / 2.0)
    inset_in = spec.via_dia / 2.0 + spec.clearance + 0.08
    y_via_in = ay_in - inset_in
    if y_via_in < (spec.via_dia / 2.0 + spec.clearance / 2.0 + 0.04):
        raise ValueError("Inner opening too small for isolated PRI/SEC inner vias")

    # Outer envelope y beyond BOTH primary and secondary outer turns
    y_out_p = spec.ay_p + spec.turns_p * spec.pitch_p + spec.w_p / 2.0
    y_out_s = spec.ay_s + spec.turns_s * spec.pitch_s + spec.w_s / 2.0
    y_out_max = max(y_out_p, y_out_s)
    y_term = y_out_max + spec.via_dia / 2.0 + spec.clearance + 0.15

    via_step = spec.via_dia + spec.clearance + 0.15

    def _add_winding(layers_list: List[int], turns: int, w: float, pitch: float,
                     ax: float, ay: float, net: str, sign_y: float,
                     term_in: str, term_out: str, winding_tag: str):
        # sign_y = +1 for PRI (bottom terminals at -y_term), -1 for SEC (rotated 180 deg, top terminals at +y_term)
        n_l = len(layers_list)
        n_pairs = max(1, (n_l + 1) // 2)
        dxt = via_step if n_l > 2 else max(via_step * 0.6, w / 2.0 + spec.via_dia / 2.0 + spec.clearance + 0.05)

        for k, li in enumerate(layers_list):
            direction = "ccw" if k % 2 == 0 else "cw"
            pts = spiral_path(spec.shape, ax, ay, pitch, turns, direction, 0.0)
            if sign_y < 0:
                pts = [(-x, -y) for x, y in pts]

            # Inner connection stub to this pair's inner via
            pair_idx = k // 2
            vx_in = (pair_idx - (n_pairs - 1) / 2.0) * via_step if n_pairs > 1 else 0.0
            vy_in = -sign_y * y_via_in
            if abs(vx_in) > ax_in - inset_in:
                raise ValueError("Inner opening too narrow for multiple inner link vias")
            stub_w = min(w, spec.via_dia)
            lay.add_path(li, [(vx_in, vy_in), pts[0]], stub_w, net, "stub")

            # Outer connection stub
            if n_l == 1:
                vx_out = -sign_y * dxt
            elif k == 0:
                vx_out = -sign_y * dxt
            elif k == n_l - 1 and k % 2 == 1:
                vx_out = sign_y * dxt
            else:
                # outer link between layer 1->2, 3->4, etc.
                outer_idx = (k - 1) // 2
                n_outer = max(1, (n_l - 2) // 2)
                vx_out = (outer_idx - (n_outer - 1) / 2.0) * via_step if n_outer > 1 else 0.0
            vy_out = -sign_y * y_term
            pts[-1] = (vx_out, pts[-1][1])
            lay.add_path(li, pts, w, net, "turn")
            lay.add_path(li, [pts[-1], (vx_out, vy_out)], stub_w, net, "stub")
            lay.layer_info[li] = dict(winding=winding_tag, turns=turns, width=w, pitch=pitch,
                                      sign=(1 if winding_tag == "P" else -1), direction=direction)

        # Vias
        if n_l == 1:
            lay.vias.append(Via(0.0, -sign_y * y_via_in, spec.via_dia, spec.via_drill, net, term_in))
            lay.vias.append(Via(-sign_y * dxt, -sign_y * y_term, spec.via_dia, spec.via_drill, net, term_out))
        else:
            for pair_idx in range(n_pairs):
                vx_in = (pair_idx - (n_pairs - 1) / 2.0) * via_step if n_pairs > 1 else 0.0
                lay.vias.append(Via(vx_in, -sign_y * y_via_in, spec.via_dia, spec.via_drill, net,
                                    "%s_IN%d" % (winding_tag, pair_idx)))
            n_outer = max(0, (n_l - 2) // 2)
            for outer_idx in range(n_outer):
                vx_out = (outer_idx - (n_outer - 1) / 2.0) * via_step if n_outer > 1 else 0.0
                lay.vias.append(Via(vx_out, -sign_y * y_term, spec.via_dia, spec.via_drill, net,
                                    "%s_OUT%d" % (winding_tag, outer_idx)))
            lay.vias.append(Via(-sign_y * dxt, -sign_y * y_term, spec.via_dia, spec.via_drill, net, term_in))
            lay.vias.append(Via(sign_y * dxt, -sign_y * y_term, spec.via_dia, spec.via_drill, net, term_out))

    _add_winding(p_layers, spec.turns_p, spec.w_p, spec.pitch_p, spec.ax_p, spec.ay_p,
                 "PRI", 1.0, "P_IN", "P_OUT", "P")
    _add_winding(s_layers, spec.turns_s, spec.w_s, spec.pitch_s, spec.ax_s, spec.ay_s,
                 "SEC", -1.0, "S_A", "S_B", "S")

    seq_chars = []
    for li in range(n_board):
        if li in p_layers:
            seq_chars.append("P")
        elif li in s_layers:
            seq_chars.append("S")
        else:
            seq_chars.append("-")
    lay.params = dict(
        spec=spec, core=None, coreless=True,
        p_layers=p_layers, s_layers=s_layers,
        sequence="".join(seq_chars), halves="NONE",
        yE=-y_term,
    )
    return lay
