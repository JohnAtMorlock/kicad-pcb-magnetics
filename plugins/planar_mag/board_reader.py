"""Board stackup + DFM reader (pure Python): reads a .kicad_pcb stackup and a .kicad_pro rule set.

Fallbacks (used per missing item and reported in `source`): a typical JLCPCB standard 4-layer 1.6 mm build and
JLCPCB standard capabilities. These defaults are nominal values written from memory, not read from the fab site: check
them against the fab's stackup / capability page before manufacturing.
"""
import json
import os
import re
from dataclasses import dataclass, field, asdict
from typing import List, Optional


# ----------------------------------------------------------------------------- DFM rules
@dataclass
class DFM:
    min_w: float = 0.127         # min trace width, mm (5 mil)
    min_s: float = 0.127         # min spacing, mm
    via_drill: float = 0.3       # mm
    via_dia: float = 0.6         # pad diameter, mm
    via_clr: float = 0.2         # copper / pad to via pad clearance used for clusters, mm
    min_annular: float = 0.13    # mm
    plating_um: float = 25.0     # barrel plating thickness
    dT: float = 20.0             # allowed temperature rise, K
    source: str = "JLCPCB standard defaults (nominal)"

    def meta(self):
        return asdict(self)


# ----------------------------------------------------------------------------- stackup
@dataclass
class BoardStack:
    names: List[str]             # copper layer names, top to bottom
    cu_mm: List[float]           # copper thickness per layer
    gap_mm: List[float]          # dielectric thickness between layer i and i+1
    mask_top_mm: float = 0.02
    mask_bot_mm: float = 0.02
    er: float = 4.5
    source: str = "JLCPCB 4-layer 1.6 mm default (nominal)"

    @classmethod
    def jlcpcb_4layer(cls):
        return cls(["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], [0.035, 0.0175, 0.0175, 0.035],
                   [0.2104, 1.065, 0.2104])

    @classmethod
    def eight_layer_2oz(cls):
        """Nominal 8-layer 2 oz (70 um) build, about 1.8 mm: 2 oz copper on all layers.
        Gaps: 0.13 mm prepreg next to the outer layers and between the inner layer pairs, 0.26 mm cores in between (0.13 + 0.26 + 0.13 + 0.26 + 0.13 + 0.26 + 0.13)."""
        names = ["F.Cu"] + ["In%d.Cu" % i for i in range(1, 7)] + ["B.Cu"]
        return cls(names, [0.070] * 8, [0.13, 0.26, 0.13, 0.26, 0.13, 0.26, 0.13],
                   source="8-layer 2 oz default (nominal)")

    @property
    def n(self):
        return len(self.names)

    def index(self, name):
        return self.names.index(name)

    def pos_mm(self, i):
        """Mid-plane depth of layer i below the top surface of the first copper layer."""
        return sum(self.cu_mm[k] + self.gap_mm[k] for k in range(i)) + self.cu_mm[i] / 2.0

    @property
    def span_mm(self):
        return sum(self.cu_mm) + sum(self.gap_mm)

    @property
    def thickness_mm(self):
        return self.span_mm + self.mask_top_mm + self.mask_bot_mm

    def sheet_distances_m(self, i, adhesive_mm):
        """(zt, zb) in metres from layer i to the sheet surfaces: copper, dielectrics, mask and adhesive in between."""
        zt = self.pos_mm(i) + self.mask_top_mm + adhesive_mm
        zb = (self.span_mm - self.pos_mm(i)) + self.mask_bot_mm + adhesive_mm
        return zt * 1e-3, zb * 1e-3

    def z_m(self, i):
        return self.pos_mm(i) * 1e-3

    def meta(self):
        return asdict(self)


# ----------------------------------------------------------------------------- s-expression reader
def _tokenize(text):
    return re.findall(r'\(|\)|"(?:[^"\\]|\\.)*"|[^\s()"]+', text)


def parse_sexpr(text):
    toks = _tokenize(text)
    pos = 0

    def atom(t):
        if t.startswith('"'):
            return t[1:-1]
        try:
            return float(t) if any(c in t for c in ".eE") else int(t)
        except ValueError:
            return t

    def rd():
        nonlocal pos
        t = toks[pos]
        pos += 1
        if t != "(":
            return atom(t)
        out = []
        while toks[pos] != ")":
            out.append(rd())
        pos += 1
        return out

    return rd()


def _find(node, key):
    if isinstance(node, list):
        if node and node[0] == key:
            yield node
        for ch in node:
            yield from _find(ch, key)


def read_stackup(pcb_path: str) -> Optional[BoardStack]:
    """Stackup of a .kicad_pcb as BoardStack, or None when the file has no (stackup ...) block."""
    with open(pcb_path, encoding="utf-8") as fh:
        tree = parse_sexpr(fh.read())
    blocks = list(_find(tree, "stackup"))
    if not blocks:
        return None
    names, cu, gaps = [], [], []
    mask_top = mask_bot = None
    er_vals = []
    gap_acc = 0.0
    seen_copper = False
    for item in blocks[0][1:]:
        if not (isinstance(item, list) and item and item[0] == "layer"):
            continue
        name = item[1]
        props = {p[0]: p[1] for p in item[2:] if isinstance(p, list) and len(p) >= 2}
        typ = str(props.get("type", "")).lower()
        thk = float(props.get("thickness", 0.0) or 0.0)
        if typ == "copper":
            if seen_copper:
                gaps.append(gap_acc)
            gap_acc = 0.0
            seen_copper = True
            names.append(name)
            cu.append(thk)
        elif "solder mask" in typ:
            if not seen_copper:
                mask_top = thk
            else:
                mask_bot = thk
        elif seen_copper and ("prepreg" in typ or "core" in typ or "dielectric" in typ):
            gap_acc += thk
            if "epsilon_r" in props:
                er_vals.append(float(props["epsilon_r"]))
    if len(names) < 2 or len(gaps) != len(names) - 1:
        return None
    return BoardStack(names, cu, gaps, mask_top if mask_top is not None else 0.02,
                      mask_bot if mask_bot is not None else 0.02,
                      sum(er_vals) / len(er_vals) if er_vals else 4.5, source="read from " + os.path.basename(pcb_path))


def read_dfm(pro_path: Optional[str]) -> DFM:
    """Rules from a .kicad_pro (min track width, clearance, via and hole sizes); JLCPCB defaults fill the gaps."""
    d = DFM()
    if not pro_path or not os.path.exists(pro_path):
        return d
    try:
        with open(pro_path, encoding="utf-8") as fh:
            pro = json.load(fh)
    except Exception:
        return d
    rules = pro.get("board", {}).get("design_settings", {}).get("rules", {})
    got = []
    if "min_track_width" in rules:
        d.min_w = max(d.min_w, float(rules["min_track_width"]))
        got.append("min_track_width")
    if "min_clearance" in rules:
        d.min_s = max(d.min_s, float(rules["min_clearance"]))
        got.append("min_clearance")
    if "min_through_hole_diameter" in rules:
        d.via_drill = max(d.via_drill, float(rules["min_through_hole_diameter"]))
        got.append("min_through_hole_diameter")
    if "min_via_diameter" in rules:
        d.via_dia = max(d.via_dia, float(rules["min_via_diameter"]), d.via_drill + 2 * d.min_annular)
        got.append("min_via_diameter")
    if "min_via_annular_width" in rules:
        d.min_annular = max(d.min_annular, float(rules["min_via_annular_width"]))
        got.append("min_via_annular_width")
    d.via_dia = max(d.via_dia, d.via_drill + 2 * d.min_annular)
    d.source = "read from %s (%s); rest JLCPCB defaults" % (os.path.basename(pro_path), ", ".join(got) or "nothing usable")
    return d


def read_board(pcb_path: Optional[str]):
    """(BoardStack, DFM) for a board file; falls back to the JLCPCB 4-layer defaults for whatever is missing."""
    stack = None
    pro = None
    if pcb_path and os.path.exists(pcb_path):
        stack = read_stackup(pcb_path)
        pro = os.path.splitext(pcb_path)[0] + ".kicad_pro"
    return (stack or BoardStack.jlcpcb_4layer()), read_dfm(pro)


def dfm_2oz() -> DFM:
    """DFM rules for 2 oz (70 um) copper, nominal values written from memory: check them against the fab's capability page."""
    return DFM(min_w=0.2, min_s=0.2, via_drill=0.3, via_dia=0.6, via_clr=0.25, min_annular=0.15, plating_um=25.0, dT=20.0,
               source="2 oz DFM defaults (nominal): min trace/space 0.20 mm")
