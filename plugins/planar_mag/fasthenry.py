"""FastHenry (MIT 3-D magnetoquasistatic PEEC solver) export, runner and result parser. Pure Python standard library.

Turns a planar_mag.geometry.Layout (or a .kicad_pcb written by this package) into a FastHenry ".inp" file, runs the
external `fasthenry` binary and reads Zc.mat back as {frequency: (R, L)}.

Model (what the solver sees):
  * every copper track segment is one straight bar: width = track width, height = layer copper thickness, centred on the
    mid-plane height of its layer; segment ends are snapped (default 1e-4 mm) so connected tracks share nodes, and a
    segment is split wherever another node or a via centre lies on its centre line (T junctions, via-cluster meshes);
  * every through via / pad is a vertical bar between each pair of copper layers that touch its centre, with the copper
    cross-section of the plated barrel, pi * t * (drill + t), as an equivalent square bar (a thin barrel of a few tens
    of um does not show skin effect at MHz);
  * terminals: the vias / pads labelled L_IN and L_OUT; all vias of a terminal cluster are shorted (.equiv) on the
    top-most copper layer that touches them (an ideal terminal pad) and become the two ports of one .external;
  * air core: FastHenry has no magnetic materials, so ferrite sheets are NOT modelled (mu_r = 1 everywhere).

Units: FastHenry takes `sigma` in 1/(unit * ohm) of the file's `.units`. With `.units mm` a conductivity of
5.8e7 S/m therefore has to be written as 5.8e4. build_model() takes S/m and converts (verified against R = rho L / (w t)
on a straight bar, see tests/test_fasthenry.py).

The solver binary is found through $FASTHENRY, then PATH (`fasthenry`, built from the MIT / FastFieldSolvers sources).
"""
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .board_reader import _find, parse_sexpr, read_stackup
from .geometry import Layout, Seg, Stackup, Via

SIGMA_CU = 5.8e7        # S/m, copper (IACS annealed, 20 C)
SNAP_TOL_MM = 1e-4


# ----------------------------------------------------------------------------- reading a board
def read_board_layout(pcb_path: str, net: str = "COIL") -> Layout:
    """Layout (tracks, vias, terminal pads) of a .kicad_pcb written by planar_mag: reads (segment ...), (via ...), the
    thru-hole pads of footprints (pad "1" = L_IN, pad "2" = L_OUT) and the (stackup ...) block."""
    with open(pcb_path, encoding="utf-8") as fh:
        tree = parse_sexpr(fh.read())
    bs = read_stackup(pcb_path)
    if bs is None:
        raise ValueError("no (stackup ...) block in %s" % pcb_path)
    st = Stackup(list(bs.names), [c * 1000.0 for c in bs.cu_mm], [g * 1000.0 for g in bs.gap_mm], bs.er)

    def prop(node, key):
        for ch in node[1:]:
            if isinstance(ch, list) and ch and ch[0] == key:
                return ch[1:]
        return None

    lay = Layout(st)
    for k, node in enumerate(_find(tree, "segment")):
        (x1, y1), (x2, y2) = prop(node, "start"), prop(node, "end")
        li = st.names.index(prop(node, "layer")[0])
        if (x1, y1) != (x2, y2):
            lay.segs.append(Seg(li, float(x1), float(y1), float(x2), float(y2), float(prop(node, "width")[0]), net, k, 0.0, "board"))
    for node in _find(tree, "via"):
        x, y = prop(node, "at")[:2]
        lay.vias.append(Via(float(x), float(y), float(prop(node, "size")[0]), float(prop(node, "drill")[0]), net, ""))
    for fp in _find(tree, "footprint"):
        at = prop(fp, "at") or [0, 0]
        fx, fy, rot = float(at[0]), float(at[1]), math.radians(float(at[2]) if len(at) > 2 else 0.0)
        for pad in (c for c in fp[1:] if isinstance(c, list) and c and c[0] == "pad"):
            if len(pad) < 3 or pad[2] != "thru_hole":
                continue
            px, py = prop(pad, "at")[:2]
            x = fx + px * math.cos(rot) + py * math.sin(rot)
            y = fy - px * math.sin(rot) + py * math.cos(rot)
            lab = {"1": "L_IN", "2": "L_OUT"}.get(str(pad[1]), "PAD" + str(pad[1]))
            lay.vias.append(Via(x, y, float(prop(pad, "size")[0]), float(prop(pad, "drill")[0]), net, lab))
    return lay


# ----------------------------------------------------------------------------- node / segment bookkeeping
class _Snapper:
    """Points merged within tol (same layer)."""

    def __init__(self, tol):
        self.tol, self.pts, self.cells = tol, [], {}

    def get(self, x, y, create=True):
        t = self.tol
        ix, iy = int(math.floor(x / t)), int(math.floor(y / t))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for k in self.cells.get((ix + dx, iy + dy), ()):
                    px, py = self.pts[k]
                    if math.hypot(px - x, py - y) <= t:
                        return k
        if not create:
            return None
        self.pts.append((x, y))
        self.cells.setdefault((ix, iy), []).append(len(self.pts) - 1)
        return len(self.pts) - 1


def _on_segment(px, py, ax, ay, bx, by, tol):
    """Parameter u in (0, 1) of the foot of p on segment ab when p lies within tol of the centre line (else None)."""
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 == 0.0:
        return None
    u = ((px - ax) * dx + (py - ay) * dy) / L2
    L = math.sqrt(L2)
    if u * L <= tol or (1.0 - u) * L <= tol:
        return None
    if abs((px - ax) * dy - (py - ay) * dx) / L > tol:
        return None
    return u


def _dist_pt_seg(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    u = 0.0 if L2 == 0.0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + u * dx), py - (ay + u * dy))


@dataclass
class FHModel:
    text: str
    n_nodes: int
    n_segments: int           # track bars
    n_via_bars: int
    n_filaments: int          # estimated: bars * nwinc * nhinc
    ports: Dict[str, List[str]]
    components: int           # connected components of the conductor graph (1 = everything is one conductor)
    warnings: List[str] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    via_r_dc_ohm: List[float] = field(default_factory=list)   # DC resistance of each barrel bar (sigma as given)


def _fmt(x):
    return "%.9g" % x


def build_model(layout: Layout, freqs: Sequence[float] = (1.0, 1e6), sigma: float = SIGMA_CU, nwinc: int = 1, nhinc: int = 1,
                plating_um: float = 25.0, snap_tol: float = SNAP_TOL_MM, port_labels=("L_IN", "L_OUT"),
                via_nwinc: int = 1, via_nhinc: int = 1, short_overlaps: bool = False,
                title: str = "planar_mag layout") -> FHModel:
    """FastHenry input for a layout. `sigma` in S/m. One .freq line (fmin = fmax) is written for the first frequency
    of `freqs`; see run() for sweeps (FastHenry honours only the last .freq line of a file).

    A through via has a copper pad on every layer. Copper whose centre line does not reach a via centre but overlaps
    its pad (distance < pad radius + half track width) is a physical short on the board even when KiCad DRC accepts it
    (same net). It is always reported in `warnings`; with short_overlaps=True it is also modelled, as an ideal
    contact between the via and the nearest track end (only when the nearest point is a track end)."""
    st = layout.stackup
    z_of = lambda li: -st.z_mm(li)
    sigma_mm = sigma * 1e-3                      # S/m -> 1/(mm ohm), the unit of a .units mm file
    warnings: List[str] = []
    snap = {li: _Snapper(snap_tol) for li in range(st.n)}
    edges: Dict[int, Dict[Tuple[int, int], float]] = {li: {} for li in range(st.n)}
    # 1. snap segment ends
    raw: Dict[int, List[Tuple[int, int, float]]] = {li: [] for li in range(st.n)}
    for s in layout.segs:
        a = snap[s.layer].get(s.x1, s.y1)
        b = snap[s.layer].get(s.x2, s.y2)
        if a != b:
            raw[s.layer].append((a, b, s.w))
    # 2. which layers does each via touch (its centre on a track centre line)
    touched: List[List[int]] = []
    overlaps = []                                  # (layer, via index, track end node) of pad / track overlaps
    for vi, v in enumerate(layout.vias):
        lays = []
        for li in range(st.n):
            pts = snap[li].pts
            hit = any(_dist_pt_seg(v.x, v.y, pts[a][0], pts[a][1], pts[b][0], pts[b][1]) <= snap_tol for a, b, _ in raw[li])
            if hit:
                lays.append(li)
                snap[li].get(v.x, v.y)          # make the via centre a node of this layer
        touched.append(lays)
        for li in range(st.n):                    # copper that overlaps the barrel pad without being connected = short
            if li in lays:
                continue
            pts = snap[li].pts
            for a, b, w in raw[li]:
                if _dist_pt_seg(v.x, v.y, pts[a][0], pts[a][1], pts[b][0], pts[b][1]) < v.dia / 2.0 + w / 2.0 - 1e-6:
                    msg = "copper on %s overlaps the via pad at (%.3f, %.3f) without its centre on it" % (st.names[li], v.x, v.y)
                    if msg not in warnings:
                        warnings.append(msg)
                    dx, dy = pts[b][0] - pts[a][0], pts[b][1] - pts[a][1]
                    u = ((v.x - pts[a][0]) * dx + (v.y - pts[a][1]) * dy) / (dx * dx + dy * dy)
                    ov = (li, vi, a if u <= 0.0 else (b if u >= 1.0 else None))
                    if ov not in overlaps:
                        overlaps.append(ov)
    # 3. split segments at every node that lies on their centre line (T junctions, via mesh crossings)
    for li in range(st.n):
        pts = snap[li].pts
        cell = 1.0
        grid: Dict[Tuple[int, int], List[int]] = {}
        for k, (x, y) in enumerate(pts):
            grid.setdefault((int(math.floor(x / cell)), int(math.floor(y / cell))), []).append(k)
        for a, b, w in raw[li]:
            (ax, ay), (bx, by) = pts[a], pts[b]
            cuts = []
            for ix in range(int(math.floor((min(ax, bx) - snap_tol) / cell)), int(math.floor((max(ax, bx) + snap_tol) / cell)) + 1):
                for iy in range(int(math.floor((min(ay, by) - snap_tol) / cell)), int(math.floor((max(ay, by) + snap_tol) / cell)) + 1):
                    for k in grid.get((ix, iy), ()):
                        if k in (a, b):
                            continue
                        u = _on_segment(pts[k][0], pts[k][1], ax, ay, bx, by, snap_tol)
                        if u is not None:
                            cuts.append((u, k))
            chain = [a] + [k for _, k in sorted(cuts)] + [b]
            for p, q in zip(chain[:-1], chain[1:]):
                if p == q:
                    continue
                key = (min(p, q), max(p, q))
                edges[li][key] = max(edges[li].get(key, 0.0), w)      # duplicates (overlapping copper) count once
    # 4. node numbering, FastHenry text
    nid: Dict[Tuple[int, int], int] = {}

    def node(li, k):
        key = (li, k)
        if key not in nid:
            nid[key] = len(nid) + 1
        return nid[key]

    lines = ["* " + title, ".units mm", ".default sigma=%s nwinc=%d nhinc=%d" % (_fmt(sigma_mm), nwinc, nhinc)]
    body: List[str] = []
    ne = 0
    for li in range(st.n):
        pts = snap[li].pts
        for (p, q), w in sorted(edges[li].items()):
            (ax, ay), (bx, by) = pts[p], pts[q]
            L = math.hypot(bx - ax, by - ay)
            ne += 1
            body.append("E%d n%d n%d w=%s h=%s wx=%s wy=%s wz=0" % (ne, node(li, p), node(li, q), _fmt(w), _fmt(st.cu_um[li] / 1000.0),
                                                                    _fmt(-(by - ay) / L), _fmt((bx - ax) / L)))
    n_track = ne
    t_p = plating_um * 1e-3
    via_r = []
    for v, lays in zip(layout.vias, touched):
        if len(lays) < 2:
            if len(lays) == 1 and v.label not in port_labels:
                warnings.append("via at (%.3f, %.3f) touches only %s (dangling)" % (v.x, v.y, st.names[lays[0]]))
            continue
        a_cu = math.pi * t_p * (v.drill + t_p)               # mm^2, plated barrel
        side = math.sqrt(a_cu)
        for l1, l2 in zip(lays[:-1], lays[1:]):
            n1, n2 = node(l1, snap[l1].get(v.x, v.y)), node(l2, snap[l2].get(v.x, v.y))
            ne += 1
            body.append("E%d n%d n%d w=%s h=%s wx=1 wy=0 wz=0 nwinc=%d nhinc=%d" % (ne, n1, n2, _fmt(side), _fmt(side), via_nwinc, via_nhinc))
            via_r.append(abs(z_of(l1) - z_of(l2)) / (a_cu * sigma_mm))
    n_via_bars = ne - n_track
    # node coordinates
    nodes_txt = []
    for (li, k), n in sorted(nid.items(), key=lambda kv: kv[1]):
        x, y = snap[li].pts[k]
        nodes_txt.append("N%d x=%s y=%s z=%s" % (n, _fmt(x), _fmt(y), _fmt(z_of(li))))
    # 5. ports
    ports: Dict[str, List[str]] = {}
    for lab in port_labels:
        vs = [(v, l) for v, l in zip(layout.vias, touched) if v.label == lab and l]
        if not vs:
            raise ValueError("no via / pad labelled %s touches any track" % lab)
        li = min(min(l) for _, l in vs)
        ids = []
        for v, l in vs:
            if li in l:
                ids.append("N%d" % node(li, snap[li].get(v.x, v.y)))
        ports[lab] = ids
    equiv = ["." + "equiv " + " ".join(ids) for ids in ports.values() if len(ids) > 1]
    shorts = []
    if short_overlaps:
        for li, vi, k in overlaps:
            v = layout.vias[vi]
            if k is None or not touched[vi]:
                warnings.append("overlap on %s at (%.3f, %.3f) not modelled (nearest point is not a track end)" % (st.names[li], v.x, v.y))
                continue
            l0 = touched[vi][0]
            shorts.append((node(li, k), node(l0, snap[l0].get(v.x, v.y))))
        equiv += [".equiv N%d N%d" % pr for pr in shorts]
    # nodes created by the short model must exist before the text is assembled
    nodes_txt = []
    for (li, k), n in sorted(nid.items(), key=lambda kv: kv[1]):
        x, y = snap[li].pts[k]
        nodes_txt.append("N%d x=%s y=%s z=%s" % (n, _fmt(x), _fmt(y), _fmt(z_of(li))))
    lines += nodes_txt + body + equiv
    lines.append(".external %s %s" % (ports[port_labels[0]][0], ports[port_labels[1]][0]))
    f0 = float(freqs[0])
    lines += [".freq fmin=%s fmax=%s ndec=1" % (_fmt(f0), _fmt(f0)), ".end", ""]
    # connectivity of the conductor graph
    parent = list(range(len(nid) + 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for li in range(st.n):
        for (p, q) in edges[li]:
            parent[find(node(li, p))] = find(node(li, q))
    for v, lays in zip(layout.vias, touched):
        for l1, l2 in zip(lays[:-1], lays[1:]):
            parent[find(node(l1, snap[l1].get(v.x, v.y)))] = find(node(l2, snap[l2].get(v.x, v.y)))
    for ids in ports.values():
        for other in ids[1:]:
            parent[find(int(ids[0][1:]))] = find(int(other[1:]))
    for a, b in shorts:
        parent[find(a)] = find(b)
    comps = len({find(n) for n in range(1, len(nid) + 1)})
    if find(int(ports[port_labels[0]][0][1:])) != find(int(ports[port_labels[1]][0][1:])):
        warnings.append("L_IN and L_OUT are not connected by copper")
    return FHModel("\n".join(lines), len(nid), n_track, n_via_bars, (n_track * nwinc * nhinc + n_via_bars * via_nwinc * via_nhinc), ports, comps,
                   warnings, {"sigma_S_per_m": sigma, "nwinc": nwinc, "nhinc": nhinc, "plating_um": plating_um, "snap_tol_mm": snap_tol,
                              "units": "mm"}, via_r)


# ----------------------------------------------------------------------------- running and parsing
def find_fasthenry(explicit: Optional[str] = None) -> Optional[str]:
    """Path of the fasthenry binary: explicit argument, $FASTHENRY, PATH, ~/.local/bin; None when not found."""
    for c in (explicit, os.environ.get("FASTHENRY"), shutil.which("fasthenry"), os.path.expanduser("~/.local/bin/fasthenry")):
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def parse_zc(text: str) -> Dict[float, List[List[complex]]]:
    """Zc.mat -> {frequency [Hz]: n x n impedance matrix [ohm]}."""
    out = {}
    for blk in re.split(r"(?=Impedance matrix for frequency)", text):
        m = re.match(r"Impedance matrix for frequency = (%s) (\d+) x (\d+)" % _NUM, blk)
        if not m:
            continue
        f, n = float(m.group(1)), int(m.group(2))
        vals = [complex(float(a), float(b.replace(" ", ""))) for a, b in re.findall(r"(%s)\s*(%s)j" % (_NUM, _NUM), blk[m.end():])]
        if len(vals) != n * int(m.group(3)):
            raise ValueError("Zc.mat block at %g Hz has %d entries, expected %d" % (f, len(vals), n * int(m.group(3))))
        out[f] = [vals[i * n:(i + 1) * n] for i in range(n)]
    return out


def run_inp(inp_text: str, binary: Optional[str] = None, workdir: Optional[str] = None, timeout: float = 1800.0) -> dict:
    """Run FastHenry on one .inp text. Returns {"Z": {f: matrix}, "seconds": wall time, "stdout_tail": ...}."""
    exe = find_fasthenry(binary)
    if exe is None:
        raise FileNotFoundError("fasthenry binary not found (set $FASTHENRY or put it on PATH)")
    tmp = workdir or tempfile.mkdtemp(prefix="fh_")
    os.makedirs(tmp, exist_ok=True)
    with open(os.path.join(tmp, "model.inp"), "w") as fh:
        fh.write(inp_text)
    zc = os.path.join(tmp, "Zc.mat")
    if os.path.exists(zc):
        os.remove(zc)
    t0 = time.time()
    p = subprocess.run([exe, "model.inp"], cwd=tmp, capture_output=True, text=True, timeout=timeout)
    dt = time.time() - t0
    # some builds exit 1 after writing the results on tiny problems (cleanup after "All impedance matrices dumped"): the
    # presence of Zc.mat together with that line is what counts as success
    done = "All impedance matrices dumped" in p.stdout and os.path.exists(zc)
    if not done:
        raise RuntimeError("fasthenry failed (exit %s): %s" % (p.returncode, (p.stdout + p.stderr)[-600:]))
    with open(zc) as fh:
        Z = parse_zc(fh.read())
    if workdir is None:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"Z": Z, "seconds": dt, "stdout_tail": p.stdout[-400:]}


def run(layout: Layout, freqs: Sequence[float], binary: Optional[str] = None, **model_kw) -> dict:
    """Extract {f: (R_ohm, L_H)} of the layout's L_IN -> L_OUT port, one FastHenry run per frequency (same mesh each time).
    Returns {"RL": {f: (R, L)}, "seconds": {f: s}, "model": FHModel}."""
    RL, secs, model = {}, {}, None
    for f in freqs:
        model = build_model(layout, [f], **model_kw)
        res = run_inp(model.text, binary)
        (Z,) = [z for fz, z in res["Z"].items()][:1]
        z = Z[0][0]
        RL[float(f)] = (z.real, z.imag / (2.0 * math.pi * f))
        secs[float(f)] = res["seconds"]
    return {"RL": RL, "seconds": secs, "model": model}




def straight_bar_inp(length_mm: float, width_mm: float, thickness_mm: float, freq: float, sigma: float = SIGMA_CU,
                     nwinc: int = 1, nhinc: int = 1, vertical: bool = False, pieces: int = 1) -> str:
    """One straight bar (in 'pieces' equal segments in series) between two ports: calibration of units and conductivity,
    R_dc must equal length / (sigma w t). FastHenry fails on a single multi-filament segment; use pieces >= 4 with nwinc / nhinc > 1."""
    wdir = "wx=1 wy=0 wz=0" if vertical else "wx=0 wy=1 wz=0"
    lines = ["* straight bar", ".units mm", ".default sigma=%s" % _fmt(sigma * 1e-3)]
    for k in range(pieces + 1):
        c = _fmt(length_mm * k / pieces)
        lines.append("N%d x=0 y=0 z=%s" % (k + 1, c) if vertical else "N%d x=%s y=0 z=0" % (k + 1, c))
    for k in range(pieces):
        lines.append("E%d N%d N%d w=%s h=%s %s nwinc=%d nhinc=%d" % (k + 1, k + 1, k + 2, _fmt(width_mm), _fmt(thickness_mm), wdir, nwinc, nhinc))
    lines += [".external N1 N%d" % (pieces + 1), ".freq fmin=%s fmax=%s ndec=1" % (_fmt(freq), _fmt(freq)), ".end", ""]
    return "\n".join(lines)
