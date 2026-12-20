"""Write a geometry.Layout to a real .kicad_pcb with pcbnew (KiCad 9/10 Python API).

Only this module needs KiCad: run it with the Python that ships with KiCad (the scripting console, an action
plugin, or `kicad/bin/python3`). Everything else in the package is plain standard-library Python.
"""
import math
import json
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Optional

from . import geometry
from .geometry import Layout, cutout_poly

TERMINAL_LABELS = ("P_IN", "P_OUT", "S_A", "S_B", "L_IN", "L_OUT")


def _mm(v):
    import pcbnew
    return pcbnew.FromMM(v)


def _pt(x, y):
    import pcbnew
    return pcbnew.VECTOR2I(pcbnew.FromMM(x), pcbnew.FromMM(y))


def _layer_id(name):
    import pcbnew
    return getattr(pcbnew, name.replace(".", "_"))


def unique_link_vias(vias):
    """Drop repeated link vias at the same position (series spiral layers share one through-hole per link point;
    writing each one would create co-located drilled holes, which KiCad DRC flags). Terminal vias are untouched."""
    seen = set()
    out = []
    for v in vias:
        key = (round(v.x, 4), round(v.y, 4), v.net)
        if v.label not in TERMINAL_LABELS:
            if key in seen:
                continue
            seen.add(key)
        out.append(v)
    return out


def _terminal_layer(layout: Layout, v) -> int:
    """Copper layer index an SMD terminal pad sits on: the layer of the coil segment that reaches it."""
    best, best_d = None, None
    from .geometry import point_seg_dist
    for s in layout.segs:
        if s.net != v.net:
            continue
        d = point_seg_dist(v.x, v.y, s.x1, s.y1, s.x2, s.y2)
        if d <= s.w / 2.0 + v.dia / 2.0 + 1e-6 and (best_d is None or d < best_d):
            best, best_d = s.layer, d
    if best is None:
        return 0 if v.label in ("L_IN", "P_IN", "S_A") else layout.stackup.n - 1
    return best


def write_kicad_pcb(layout: Layout, path: str, board_margin: float = 1.5, clearance: float = 0.2,
                    edge_clearance: float = 0.3, labels: bool = True, title: str = ""):
    """Create the board, add nets, tracks, vias, core slots and the board outline; save to `path`.

    Coordinates: the layout is written as-is
    (KiCad draws +y downward, so the terminals end up at the top of the board in the KiCad view).
    Returns the loaded-back statistics (see read_back).
    """
    import pcbnew
    board = pcbnew.BOARD()
    st = layout.stackup
    board.SetCopperLayerCount(st.n)
    ids = [_layer_id(n) for n in st.names]
    nets = {}
    for n in sorted({s.net for s in layout.segs} | {v.net for v in layout.vias}):
        item = pcbnew.NETINFO_ITEM(board, n)
        board.Add(item)
        nets[n] = item
    for s in layout.segs:
        t = pcbnew.PCB_TRACK(board)
        t.SetStart(_pt(s.x1, s.y1))
        t.SetEnd(_pt(s.x2, s.y2))
        t.SetWidth(_mm(s.w))
        t.SetLayer(ids[s.layer])
        t.SetNet(nets[s.net])
        board.Add(t)
    pad_groups = {}
    for v in unique_link_vias(layout.vias):
        if v.label in TERMINAL_LABELS:
            pad_groups.setdefault(v.label, []).append(v)
            continue
        via = pcbnew.PCB_VIA(board)
        via.SetPosition(_pt(v.x, v.y))
        via.SetViaType(pcbnew.VIATYPE_THROUGH)
        try:
            via.SetWidth(_mm(v.dia))
        except TypeError:                       # newer API: per-layer width
            via.SetWidth(ids[0], _mm(v.dia))
        via.SetDrill(_mm(v.drill))
        via.SetLayerPair(ids[0], ids[-1])
        via.SetNet(nets[v.net])
        board.Add(via)
    # terminals are plated-through pads of one small footprint per terminal (reference = terminal name)
    for label, group in pad_groups.items():
        cx = sum(v.x for v in group) / len(group)
        cy = sum(v.y for v in group) / len(group)
        fp = pcbnew.FOOTPRINT(board)
        fp.SetReference(label)
        fp.SetValue("terminal")
        fp.SetPosition(_pt(cx, cy))
        for k, v in enumerate(group):
            pad = pcbnew.PAD(fp)
            pad.SetNumber("1")
            if v.drill <= 0.0:
                # SMD terminal pad on the one copper layer its stub reaches
                tl = _terminal_layer(layout, v)
                pad.SetShape(pcbnew.PAD_SHAPE_RECT if v.dia > 1.0 else pcbnew.PAD_SHAPE_CIRCLE)
                pad.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
                pad.SetSize(pcbnew.VECTOR2I(_mm(v.dia), _mm(v.dia)))
                ls = pcbnew.LSET()
                ls.AddLayer(ids[tl])
                if ids[tl] == pcbnew.F_Cu:
                    ls.AddLayer(pcbnew.F_Mask)
                elif ids[tl] == pcbnew.B_Cu:
                    ls.AddLayer(pcbnew.B_Mask)
                pad.SetLayerSet(ls)
            else:
                pad.SetShape(pcbnew.PAD_SHAPE_CIRCLE)
                pad.SetAttribute(pcbnew.PAD_ATTRIB_PTH)
                pad.SetSize(pcbnew.VECTOR2I(_mm(v.dia), _mm(v.dia)))
                pad.SetDrillSize(pcbnew.VECTOR2I(_mm(v.drill), _mm(v.drill)))
                pad.SetLayerSet(pad.PTHMask())
            pad.SetPosition(_pt(v.x, v.y))
            pad.SetNet(nets[v.net])
            fp.Add(pad)
        ref = fp.Reference()
        ref.SetLayer(pcbnew.F_SilkS)
        ref.SetTextSize(pcbnew.VECTOR2I(_mm(1.0), _mm(1.0)))
        ref.SetVisible(labels)
        # terminal names: kept in the footprint data but hidden on the silkscreen, so no silk-to-edge or
        # silk-overlap warnings on small boards
        ref.SetPosition(_pt(cx, cy))
        ref.SetVisible(False)
        fp.Value().SetVisible(False)
        board.Add(fp)
    edge = pcbnew.Edge_Cuts

    def _shape(kind):
        sh = pcbnew.PCB_SHAPE(board)
        sh.SetLayer(edge)
        sh.SetWidth(_mm(0.1))
        sh.SetShape(kind)
        return sh

    x0, y0, x1, y1 = layout.bbox(board_margin)
    sh = _shape(pcbnew.SHAPE_T_RECT)
    sh.SetStart(_pt(x0, y0))
    sh.SetEnd(_pt(x1, y1))
    board.Add(sh)
    for c in layout.cutouts:
        if c["kind"] == "rect":
            sh = _shape(pcbnew.SHAPE_T_RECT)
            sh.SetStart(_pt(c["x0"], c["y0"]))
            sh.SetEnd(_pt(c["x1"], c["y1"]))
        elif c["kind"] == "circle":
            sh = _shape(pcbnew.SHAPE_T_CIRCLE)
            sh.SetStart(_pt(c["cx"], c["cy"]))
            sh.SetEnd(_pt(c["cx"] + c["r"], c["cy"]))
        else:
            sh = _shape(pcbnew.SHAPE_T_POLY)
            sh.SetPolyPoints([_pt(x, y) for x, y in c["pts"]])
        sh.SetFilled(False)
        board.Add(sh)
    ds = board.GetDesignSettings()
    for attr, val in (("m_CopperEdgeClearance", edge_clearance), ("m_MinClearance", clearance),
                      ("m_TrackMinWidth", 0.1), ("m_ViasMinSize", 0.5), ("m_MinThroughDrill", 0.3)):
        try:
            setattr(ds, attr, _mm(val))
        except Exception:
            pass
    try:
        ds.m_NetSettings.GetDefaultNetclass().SetClearance(_mm(clearance))
    except Exception:
        pass
    try:
        ds.SetBoardThickness(_mm(st.thickness_mm))
    except Exception:
        pass
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pcbnew.SaveBoard(path, board)
    write_project(path, clearance, edge_clearance)
    return read_back(path)


def write_project(pcb_path: str, clearance: float, edge_clearance: float):
    """Write the matching .kicad_pro so KiCad (and kicad-cli drc) use the same clearance rules as the generator."""
    pro = os.path.splitext(pcb_path)[0] + ".kicad_pro"
    data = {"board": {"design_settings": {"rules": {
        "min_clearance": clearance, "min_copper_edge_clearance": edge_clearance, "min_track_width": 0.1,
        "min_through_hole_diameter": 0.3, "min_via_diameter": 0.5}}},
        "meta": {"filename": os.path.basename(pro), "version": 3}}
    with open(pro, "w") as fh:
        json.dump(data, fh, indent=2)
    return pro


def read_back(path: str):
    """Load a .kicad_pcb again with pcbnew and count what is in it."""
    import pcbnew
    b = pcbnew.LoadBoard(path)
    tracks = [t for t in b.GetTracks() if t.GetClass() == "PCB_TRACK"]
    vias = [t for t in b.GetTracks() if t.GetClass() == "PCB_VIA"]
    per_layer = {}
    for t in tracks:
        per_layer[b.GetLayerName(t.GetLayer())] = per_layer.get(b.GetLayerName(t.GetLayer()), 0) + 1
    edge = [d for d in b.GetDrawings() if d.GetLayer() == pcbnew.Edge_Cuts]
    bb = b.GetBoardEdgesBoundingBox()
    nets = sorted(str(n) for n in b.GetNetsByName().keys() if str(n))
    return {"copper_layers": b.GetCopperLayerCount(), "tracks": len(tracks), "vias": len(vias),
            "tracks_per_layer": per_layer, "edge_shapes": len(edge), "nets": nets,
            "board_mm": [round(pcbnew.ToMM(bb.GetWidth()), 3), round(pcbnew.ToMM(bb.GetHeight()), 3)],
            "kicad_version": pcbnew.Version()}


def find_kicad_cli():
    here = os.path.dirname(os.path.abspath(sys.executable))
    for c in (os.environ.get("KICAD_CLI"), os.path.join(here, "kicad-cli"), os.path.join(here, "kicad-cli.exe"),
              shutil.which("kicad-cli")):
        if c and os.path.exists(c):
            return c
    return None


def run_drc(path: str, report: str = None):
    """Run `kicad-cli pcb drc` and return {"violations": n, "unconnected": n, "by_type": {...}} or None."""
    cli = find_kicad_cli()
    if not cli:
        return None
    report = report or os.path.join(tempfile.mkdtemp(), "drc.json")
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    subprocess.run([cli, "pcb", "drc", "--format", "json", "--severity-all", "--output", report, path],
                   capture_output=True, text=True, env=env, timeout=180)
    with open(report) as fh:
        data = json.load(fh)
    by = {}
    for v in data.get("violations", []):
        by[v.get("type")] = by.get(v.get("type"), 0) + 1
    return {"violations": len(data.get("violations", [])), "unconnected": len(data.get("unconnected_items", [])),
            "by_type": by, "report": report, "raw": data}

# ============================================================================= planar inductor generator
INDUCTOR_GROUP_PREFIX = "PLANAR_IND"
META_SUFFIX = ".planar_meta.json"


def _stackup_sexpr(stack):
    n = stack.n
    out = ['(stackup', '  (layer "F.SilkS" (type "Top Silk Screen"))', '  (layer "F.Paste" (type "Top Solder Paste"))',
           '  (layer "F.Mask" (type "Top Solder Mask") (thickness %g))' % stack.mask_top_mm]
    for i in range(n):
        out.append('  (layer "%s" (type "copper") (thickness %g))' % (stack.names[i], stack.cu_mm[i]))
        if i < n - 1:
            out.append('  (layer "dielectric %d" (type "%s") (thickness %g) (material "FR4") (epsilon_r %g) (loss_tangent 0.02))'
                       % (i + 1, "core" if i == (n - 2) // 2 and n > 2 else "prepreg", stack.gap_mm[i], stack.er))
    out += ['  (layer "B.Mask" (type "Bottom Solder Mask") (thickness %g))' % stack.mask_bot_mm,
            '  (layer "B.Paste" (type "Bottom Solder Paste"))', '  (layer "B.SilkS" (type "Bottom Silk Screen"))',
            '  (copper_finish "None")', '  (dielectric_constraints no)', ')']
    return "\n".join(out)


def inject_stackup(path, stack):
    """pcbnew has no stackup setter in its Python API: write a (stackup ...) block into the saved .kicad_pcb text."""
    with open(path, encoding="utf-8") as fh:
        txt = fh.read()
    if "(stackup" in txt:
        return False
    i = txt.find("(setup")
    if i < 0:
        return False
    j = i + len("(setup")
    txt = txt[:j] + "\n    " + _stackup_sexpr(stack).replace("\n", "\n    ") + txt[j:]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(txt)
    return True


def _poly_rule_area(board, layer_id, poly, name, off):
    import pcbnew
    z = pcbnew.ZONE(board)
    z.SetIsRuleArea(True)
    z.SetLayer(layer_id)
    z.SetZoneName(name)
    for setter, val in (("SetDoNotAllowTracks", True), ("SetDoNotAllowZoneFills", True), ("SetDoNotAllowVias", False),
                        ("SetDoNotAllowPads", False), ("SetDoNotAllowFootprints", False)):
        try:
            getattr(z, setter)(val)
        except Exception:
            pass
    ol = z.Outline()
    ol.NewOutline()
    for (x, y) in poly:
        ol.Append(pcbnew.FromMM(x + off[0]), pcbnew.FromMM(y + off[1]))
    return z


def add_inductor_to_board(board, layout, name, at=(0.0, 0.0), meta=None, nets=None, ref="L1"):
    """Add a planar-inductor layout to an open pcbnew board as ONE group (real tracks, vias, anchor footprint, keepouts).

    The group is named `<PLANAR_IND>_<name>` and holds every track and via of the coil, the anchor footprint (terminal
    pads L_IN / L_OUT, courtyard) and, on outer layers that the coil does not use, rule-area keepouts (no tracks, no pours)
    over the via clusters. `at` shifts the layout origin in the board. Returns {"group": group, "name": ..., "items": n}.
    """
    import pcbnew
    st = layout.stackup
    ids = [_layer_id(n) for n in st.names]
    params = layout.params
    net_name = params.get("net", "COIL")
    if nets is None:
        nets = {}
    if net_name not in nets:
        found = board.FindNet(net_name)
        if found is None:
            found = pcbnew.NETINFO_ITEM(board, net_name)
            board.Add(found)
        nets[net_name] = found
    net = nets[net_name]
    gname = "%s_%s" % (INDUCTOR_GROUP_PREFIX, name)
    grp = pcbnew.PCB_GROUP(board)
    grp.SetName(gname)
    board.Add(grp)
    ox, oy = at
    items = 0
    for s in layout.segs:
        t = pcbnew.PCB_TRACK(board)
        t.SetStart(_pt(s.x1 + ox, s.y1 + oy))
        t.SetEnd(_pt(s.x2 + ox, s.y2 + oy))
        t.SetWidth(_mm(s.w))
        t.SetLayer(ids[s.layer])
        t.SetNet(net)
        board.Add(t)
        grp.AddItem(t)
        items += 1
    pads = {}
    for v in unique_link_vias(layout.vias):
        if v.label in ("L_IN", "L_OUT"):
            pads.setdefault(v.label, []).append(v)
            continue
        via = pcbnew.PCB_VIA(board)
        via.SetPosition(_pt(v.x + ox, v.y + oy))
        via.SetViaType(pcbnew.VIATYPE_THROUGH)
        try:
            via.SetWidth(_mm(v.dia))
        except TypeError:
            via.SetWidth(ids[0], _mm(v.dia))
        via.SetDrill(_mm(v.drill))
        via.SetLayerPair(ids[0], ids[-1])
        via.SetNet(net)
        board.Add(via)
        grp.AddItem(via)
        items += 1
    # anchor footprint: terminal pads (PTH, one number per terminal), courtyard of the design area, reference text
    fp = pcbnew.FOOTPRINT(board)
    fp.SetReference(ref)
    fp.SetValue("%s L=%.2fuH" % (name, (meta or {}).get("L_uH", 0.0)))
    fp.SetPosition(_pt(ox, oy))
    for number, label in (("1", "L_IN"), ("2", "L_OUT")):
        for v in pads.get(label, []):
            pad = pcbnew.PAD(fp)
            pad.SetNumber(number)
            pad.SetShape(pcbnew.PAD_SHAPE_CIRCLE)
            pad.SetAttribute(pcbnew.PAD_ATTRIB_PTH)
            pad.SetSize(pcbnew.VECTOR2I(_mm(v.dia), _mm(v.dia)))
            pad.SetDrillSize(pcbnew.VECTOR2I(_mm(v.drill), _mm(v.drill)))
            pad.SetLayerSet(pad.PTHMask())
            pad.SetPosition(_pt(v.x + ox, v.y + oy))
            pad.SetNet(net)
            fp.Add(pad)
    x0, y0, x1, y1 = params["area_box"]
    cy = pcbnew.PCB_SHAPE(fp)
    cy.SetLayer(pcbnew.F_CrtYd)
    cy.SetWidth(_mm(0.05))
    if params["plan"]["shape"] == "circular":
        cy.SetShape(pcbnew.SHAPE_T_CIRCLE)
        cy.SetStart(_pt(ox, oy))
        cy.SetEnd(_pt(ox + (x1 - x0) / 2.0, oy))
    else:
        cy.SetShape(pcbnew.SHAPE_T_RECT)
        cy.SetStart(_pt(x0 + ox, y0 + oy))
        cy.SetEnd(_pt(x1 + ox, y1 + oy))
    cy.SetFilled(False)
    fp.Add(cy)
    fp.Reference().SetLayer(pcbnew.F_SilkS)
    fp.Reference().SetTextSize(pcbnew.VECTOR2I(_mm(0.9), _mm(0.9)))
    fp.Reference().SetPosition(_pt(ox, oy + (y1 - y0) / 2.0 + 1.2))
    fp.Value().SetVisible(False)
    board.Add(fp)
    grp.AddItem(fp)
    items += 1
    # keepouts: via clusters on outer layers the coil does not use
    for k, ko in enumerate(params["keepouts"]):
        z = _poly_rule_area(board, ids[ko["layer"]], ko["poly"], "%s_keepout_%d" % (gname, k), at)
        board.Add(z)
        grp.AddItem(z)
        items += 1
    return {"group": grp, "name": gname, "items": items}


def write_inductor_pcb(layout, path, name, meta=None, edge_margin=0.6, clearance=0.127, edge_clearance=0.3, stack=None):
    """Write a small board holding one planar inductor group, a .kicad_pro with the DFM rules and the sidecar metadata
    (`<board>.planar_meta.json`, keyed by the group name). Returns {"group", "meta_path", "readback"}."""
    import pcbnew
    st = layout.stackup
    board = pcbnew.BOARD()
    board.SetCopperLayerCount(st.n)
    res = add_inductor_to_board(board, layout, name, meta=meta)
    x0, y0, x1, y1 = layout.params["area_box"]
    m = edge_margin
    sh = pcbnew.PCB_SHAPE(board)
    sh.SetLayer(pcbnew.Edge_Cuts)
    sh.SetWidth(_mm(0.1))
    if layout.params["plan"]["shape"] == "circular":
        sh.SetShape(pcbnew.SHAPE_T_CIRCLE)
        sh.SetStart(_pt(0, 0))
        sh.SetEnd(_pt((x1 - x0) / 2.0 + m, 0))
    else:
        sh.SetShape(pcbnew.SHAPE_T_RECT)
        sh.SetStart(_pt(x0 - m, y0 - m))
        sh.SetEnd(_pt(x1 + m, y1 + m))
    sh.SetFilled(False)
    board.Add(sh)
    ds = board.GetDesignSettings()
    for attr, val in (("m_CopperEdgeClearance", edge_clearance), ("m_MinClearance", clearance), ("m_TrackMinWidth", 0.1),
                      ("m_ViasMinSize", 0.5), ("m_MinThroughDrill", 0.3)):
        try:
            setattr(ds, attr, _mm(val))
        except Exception:
            pass
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pcbnew.SaveBoard(path, board)
    if stack is not None:
        inject_stackup(path, stack)
    write_project(path, clearance, edge_clearance)
    mpath = os.path.splitext(path)[0] + META_SUFFIX
    all_meta = {}
    if os.path.exists(mpath):
        try:
            with open(mpath, encoding="utf-8") as fh:
                all_meta = json.load(fh)
        except Exception:
            all_meta = {}
    if meta is not None:
        all_meta[res["name"]] = meta
        with open(mpath, "w", encoding="utf-8") as fh:
            json.dump(all_meta, fh, indent=2)
    return {"group": res["name"], "meta_path": mpath, "readback": read_back(path)}


def read_design_meta(pcb_path: str, group_name: str = None):
    """Read the sidecar `<board>.planar_meta.json` written by write_inductor_pcb."""
    mpath = os.path.splitext(pcb_path)[0] + META_SUFFIX
    if not os.path.exists(mpath):
        return {} if group_name is None else None
    with open(mpath, encoding="utf-8") as fh:
        data = json.load(fh)
    return data if group_name is None else data.get(group_name)


def selected_design_groups(board):
    """Return names of PLANAR_IND_* PCB_GROUPs on ``board`` that have at least one selected item."""
    out = []
    for g in board.Groups():
        nm = g.GetName()
        if nm.startswith(INDUCTOR_GROUP_PREFIX):
            if g.IsSelected() or any(it.IsSelected() for it in g.GetItems()):
                out.append(nm)
    return sorted(out)

def place_layout_on_board(
    board,
    layout: Layout,
    origin_mm=(0.0, 0.0),
    add_core_slots: bool = True,
    group_name: str = "PlanarMagnetics",
    labels: bool = True,
):
    """Place a planar transformer or spiral inductor Layout directly onto an open pcbnew.BOARD.

    Adds copper tracks, stitched vias, terminal footprints, and (optionally) Edge.Cuts core slots
    shifted by ``origin_mm = (ox, oy)``, and groups the created items into a PCB_GROUP when supported.
    Returns a summary dict with counts of placed items.
    """
    import pcbnew
    ox, oy = float(origin_mm[0]), float(origin_mm[1])
    st = layout.stackup
    if board.GetCopperLayerCount() < st.n:
        board.SetCopperLayerCount(st.n)
    ids = [_layer_id(n) for n in st.names]

    existing_nets = board.GetNetsByName()
    nets = {}
    for n in sorted({s.net for s in layout.segs} | {v.net for v in layout.vias}):
        if existing_nets.has_key(n) if hasattr(existing_nets, "has_key") else (n in existing_nets):
            nets[n] = existing_nets[n]
        else:
            item = pcbnew.NETINFO_ITEM(board, n)
            board.Add(item)
            nets[n] = item

    group = None
    if group_name and hasattr(pcbnew, "PCB_GROUP"):
        try:
            group = pcbnew.PCB_GROUP(board)
            group.SetName(group_name)
            board.Add(group)
        except Exception:
            group = None

    def _add(item):
        board.Add(item)
        if group is not None:
            try:
                group.AddItem(item)
            except Exception:
                pass

    n_tracks = 0
    for s in layout.segs:
        t = pcbnew.PCB_TRACK(board)
        t.SetStart(_pt(s.x1 + ox, s.y1 + oy))
        t.SetEnd(_pt(s.x2 + ox, s.y2 + oy))
        t.SetWidth(_mm(s.w))
        t.SetLayer(ids[s.layer])
        t.SetNet(nets[s.net])
        _add(t)
        n_tracks += 1

    pad_groups = {}
    n_vias = 0
    for v in unique_link_vias(layout.vias):
        if v.label in TERMINAL_LABELS:
            pad_groups.setdefault(v.label, []).append(v)
            continue
        via = pcbnew.PCB_VIA(board)
        via.SetPosition(_pt(v.x + ox, v.y + oy))
        via.SetViaType(pcbnew.VIATYPE_THROUGH)
        try:
            via.SetWidth(_mm(v.dia))
        except TypeError:
            via.SetWidth(ids[0], _mm(v.dia))
        via.SetDrill(_mm(v.drill))
        via.SetLayerPair(ids[0], ids[-1])
        via.SetNet(nets[v.net])
        _add(via)
        n_vias += 1

    n_terms = 0
    for label, grp in pad_groups.items():
        cx = sum(v.x for v in grp) / len(grp) + ox
        cy = sum(v.y for v in grp) / len(grp) + oy
        fp = pcbnew.FOOTPRINT(board)
        fp.SetReference(label)
        fp.SetValue("planar_terminal")
        fp.SetPosition(_pt(cx, cy))
        for v in grp:
            pad = pcbnew.PAD(fp)
            pad.SetNumber("1")
            pad.SetShape(pcbnew.PAD_SHAPE_CIRCLE)
            pad.SetAttribute(pcbnew.PAD_ATTRIB_PTH)
            pad.SetSize(pcbnew.VECTOR2I(_mm(v.dia), _mm(v.dia)))
            pad.SetDrillSize(pcbnew.VECTOR2I(_mm(v.drill), _mm(v.drill)))
            pad.SetLayerSet(pad.PTHMask())
            pad.SetPosition(_pt(v.x + ox, v.y + oy))
            pad.SetNet(nets[v.net])
            fp.Add(pad)
        ref = fp.Reference()
        ref.SetLayer(pcbnew.F_SilkS)
        ref.SetTextSize(pcbnew.VECTOR2I(_mm(1.0), _mm(1.0)))
        ref.SetVisible(labels)
        fp.Value().SetVisible(False)
        _add(fp)
        n_terms += 1

    n_slots = 0
    if add_core_slots:
        edge = pcbnew.Edge_Cuts
        for c in layout.cutouts:
            sh = pcbnew.PCB_SHAPE(board)
            sh.SetLayer(edge)
            sh.SetWidth(_mm(0.1))
            if c["kind"] == "rect":
                sh.SetShape(pcbnew.SHAPE_T_RECT)
                sh.SetStart(_pt(c["x0"] + ox, c["y0"] + oy))
                sh.SetEnd(_pt(c["x1"] + ox, c["y1"] + oy))
            elif c["kind"] == "circle":
                sh.SetShape(pcbnew.SHAPE_T_CIRCLE)
                sh.SetStart(_pt(c["cx"] + ox, c["cy"] + oy))
                sh.SetEnd(_pt(c["cx"] + c["r"] + ox, c["cy"] + oy))
            else:
                sh.SetShape(pcbnew.SHAPE_T_POLY)
                sh.SetPolyPoints([_pt(x + ox, y + oy) for x, y in c["pts"]])
            sh.SetFilled(False)
            _add(sh)
            n_slots += 1

    return {
        "tracks": n_tracks,
        "vias": n_vias,
        "terminals": n_terms,
        "core_slots": n_slots,
        "origin_mm": [ox, oy],
        "group": group_name if group is not None else "",
    }


# ----------------------------------------------------------------------------- footprint (library) export
FOOTPRINT_HOLE_CLEARANCE = 0.25     # mm, KiCad default hole-to-copper clearance


def _uuid():
    import uuid
    return str(uuid.uuid4())
def _f(v): return ('%.6f' % v).rstrip('0').rstrip('.') if abs(v) > 5e-7 else '0'

def _layer_polys(layout, li, extra_circles=()):
    import pcbnew
    ids = [_layer_id(n) for n in layout.stackup.names]
    ps = pcbnew.SHAPE_POLY_SET()
    for s in layout.segs:
        if s.layer != li: continue
        sh = pcbnew.PCB_SHAPE()
        sh.SetShape(pcbnew.SHAPE_T_SEGMENT)
        sh.SetStart(pcbnew.VECTOR2I(pcbnew.FromMM(s.x1), pcbnew.FromMM(s.y1)))
        sh.SetEnd(pcbnew.VECTOR2I(pcbnew.FromMM(s.x2), pcbnew.FromMM(s.y2)))
        sh.SetWidth(pcbnew.FromMM(s.w))
        sh.TransformShapeToPolygon(ps, ids[li], 0, pcbnew.FromMM(0.002), pcbnew.ERROR_INSIDE)
    for (x, y, d) in extra_circles:
        sh = pcbnew.PCB_SHAPE()
        sh.SetShape(pcbnew.SHAPE_T_CIRCLE)
        sh.SetStart(pcbnew.VECTOR2I(pcbnew.FromMM(x), pcbnew.FromMM(y)))
        sh.SetEnd(pcbnew.VECTOR2I(pcbnew.FromMM(x + d / 2.0), pcbnew.FromMM(y)))
        sh.SetWidth(0)
        sh.SetFilled(True)
        sh.TransformShapeToPolygon(ps, ids[li], 0, pcbnew.FromMM(0.002), pcbnew.ERROR_INSIDE)
    ps.Simplify()
    return ps

def _outlines(ps):
    import pcbnew
    out = []
    for i in range(ps.OutlineCount()):
        ch = ps.Outline(i)
        pts = [(pcbnew.ToMM(ch.CPoint(j).x), pcbnew.ToMM(ch.CPoint(j).y)) for j in range(ch.PointCount())]
        out.append((pts, ps.HoleCount(i)))
    return out

def _disk(x, y, r):
    import pcbnew
    ps = pcbnew.SHAPE_POLY_SET()
    n = 64
    ch = ps.NewOutline()
    for k in range(n):
        a = 2 * math.pi * k / n
        ps.Append(pcbnew.FromMM(x + r * math.cos(a)), pcbnew.FromMM(y + r * math.sin(a)), ch)
    return ps

def footprint_sexpr(layout, name, ref='L**', value=None, exclude_from_bom=True, hole_clearance=0.25,
                     last_via_dia=None, pull=None):
    import pcbnew
    names = layout.stackup.names
    n = len(names)
    terms = {}
    links = []
    for v in unique_link_vias(layout.vias):
        if v.label in TERMINAL_LABELS: terms.setdefault(v.label, []).append(v)
        else: links.append(v)
    order = [l for l in ('L_IN', 'P_IN', 'P_OUT', 'L_OUT', 'S_A', 'S_B') if l in terms]
    t_in = terms[order[0]][0]; t_out = terms[order[-1]][0] if len(order) > 1 else None
    lin = _terminal_layer(layout, t_in)
    lout = _terminal_layer(layout, t_out) if t_out else lin
    coil_layers = sorted({s.layer for s in layout.segs})
    # final transition via: the link via touching pad-2 layer copper nearest to ... any link via whose centre is
    # covered by pad-2 layer copper and which joins that layer
    ps_out = _layer_polys(layout, lout, [(t_out.x, t_out.y, t_out.dia)] if t_out else [])
    final = None
    for v in links:
        if ps_out.Contains(pcbnew.VECTOR2I(pcbnew.FromMM(v.x), pcbnew.FromMM(v.y))):
            final = v
    info = dict(lin=lin, lout=lout, final=final.label if final else None, coil_layers=coil_layers)
    if t_out and final:
        r_pull = final.drill / 2.0 + hole_clearance + 0.01 if pull is None else pull
        ps_out.BooleanSubtract(_disk(final.x, final.y, r_pull))
    polys = {}
    for li in coil_layers:
        if li == lout and t_out: polys[li] = ps_out
        else:
            extra = [(t_in.x, t_in.y, t_in.dia)] if li == lin else []
            polys[li] = _layer_polys(layout, li, extra)
    L = []
    L.append('(footprint "%s"' % name)
    L.append('\t(version 20260206)')
    L.append('\t(generator "pcbnew")')
    L.append('\t(layer "F.Cu")')
    x0, y0, x1, y1 = layout.bbox(0.25)
    L.append('\t(property "Reference" "%s" (at %s %s 0) (layer "F.SilkS") (uuid "%s") (effects (font (size 0.9 0.9))))' % (ref, _f(0.5*(x0+x1)), _f(y0-1.0), _uuid()))
    L.append('\t(property "Value" "%s" (at 0 %s 0) (layer "F.Fab") (uuid "%s") (effects (font (size 1 1))))' % (value or name, _f(y1+1.0), _uuid()))
    if exclude_from_bom: L.append('\t(attr exclude_from_bom)')
    if t_out: L.append('\t(net_tie_pad_groups "1,2")')
    holes = {}
    for li in coil_layers:
        num = '2' if (t_out and li == lout) else '1'
        lname = names[li]
        anchor = (t_in.x, t_in.y) if li == lin else ((t_out.x, t_out.y) if (t_out and li == lout) else None)
        for pts, nh in _outlines(polys[li]):
            holes[lname] = holes.get(lname, 0) + nh
            if anchor is None:
                anchor = pts[0]
            ax, ay = anchor
            rel = ' '.join('(xy %s %s)' % (_f(x-ax), _f(y-ay)) for x, y in pts)
            prim = '(primitives (gr_poly (pts %s) (width 0) (fill yes)))' % rel
            if lname == 'F.Cu':
                L.append('\t(pad "%s" smd custom (at %s %s) (size 0.3 0.3) (layers "F.Cu" "F.Mask")\n\t\t(options (clearance outline) (anchor circle))\n\t\t%s\n\t\t(uuid "%s"))' % (num, _f(ax), _f(ay), prim, _uuid()))
            elif li not in (0, n - 1):
                L.append('\t(pad "%s" smd custom (at %s %s) (size 0.3 0.3) (layers "F.Cu" "%s")\n\t\t(padstack (mode custom)\n\t\t\t(layer "%s" (shape custom) (size 0.3 0.3) %s)\n\t\t\t(layer "F.Cu" (shape circle) (size 0.001 0.001)))\n\t\t(options (clearance outline) (anchor circle))\n\t\t%s\n\t\t(uuid "%s"))' % (num, _f(ax), _f(ay), lname, lname, prim, prim, _uuid()))
            elif lname == 'B.Cu':
                L.append('\t(pad "%s" smd custom (at %s %s) (size 0.3 0.3) (layers "B.Cu" "B.Mask")\n\t\t(options (clearance outline) (anchor circle))\n\t\t%s\n\t\t(uuid "%s"))' % (num, _f(ax), _f(ay), prim, _uuid()))
            else:
                L.append('\t(pad "%s" smd custom (at %s %s) (size 0.3 0.3) (layers "F.Cu" "%s")\n\t\t(padstack (mode custom)\n\t\t\t(layer "%s" (shape custom) (size 0.3 0.3) %s)\n\t\t\t(layer "F.Cu" (shape circle) (size 0.001 0.001)))\n\t\t(options (clearance outline) (anchor circle))\n\t\t%s\n\t\t(uuid "%s"))' % (num, _f(ax), _f(ay), lname, lname, prim, prim, _uuid()))
    for v in links:
        d = v.dia
        if final is not None and v is final and t_out:
            d = last_via_dia or max(v.dia, 2.0 * (v.drill / 2.0 + hole_clearance + 0.01 + 0.1))
        L.append('\t(pad "1" thru_hole circle (at %s %s) (size %s %s) (drill %s) (layers "*.Cu" "*.Mask") (uuid "%s"))' % (_f(v.x), _f(v.y), _f(d), _f(d), _f(v.drill), _uuid()))
    L.append('\t(fp_rect (start %s %s) (end %s %s) (stroke (width 0.05) (type default)) (fill none) (layer "F.CrtYd") (uuid "%s"))' % (_f(x0), _f(y0), _f(x1), _f(y1), _uuid()))
    for c in layout.cutouts:
        if c['kind'] == 'rect':
            L.append('\t(fp_rect (start %s %s) (end %s %s) (stroke (width 0.1) (type default)) (fill none) (layer "Dwgs.User") (uuid "%s"))' % (_f(c['x0']), _f(c['y0']), _f(c['x1']), _f(c['y1']), _uuid()))
        elif c['kind'] == 'circle':
            L.append('\t(fp_circle (center %s %s) (end %s %s) (stroke (width 0.1) (type default)) (fill none) (layer "Dwgs.User") (uuid "%s"))' % (_f(c['cx']), _f(c['cy']), _f(c['cx']+c['r']), _f(c['cy']), _uuid()))
        else:
            L.append('\t(fp_poly (pts %s) (stroke (width 0.1) (type default)) (fill none) (layer "Dwgs.User") (uuid "%s"))' % (' '.join('(xy %s %s)' % (_f(x), _f(y)) for x, y in c['pts']), _uuid()))
    L.append('\t(embedded_fonts no)')
    L.append(')')
    info['holes'] = holes
    return '\n'.join(L) + '\n', info


def _safe_fp_name(name: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in "_.+-") else "_" for ch in name) or "L_planar"


def write_footprint_file(layout: Layout, lib_dir: str, name: str, **kw) -> str:
    """Write <lib_dir>/<name>.kicad_mod in the KiCad 10 net-tie custom-pad format. Returns the path."""
    os.makedirs(lib_dir, exist_ok=True)
    text, _info = footprint_sexpr(layout, name, **kw)
    path = os.path.join(lib_dir, name + ".kicad_mod")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def layout_to_footprint(layout: Layout, name: str, ref: str = "L**", value: Optional[str] = None,
                        exclude_from_bom: bool = True, parent=None):
    """Build the planar inductor footprint (a pcbnew FOOTPRINT loaded from the generated .kicad_mod).

    KiCad 10 format: every copper layer of the coil is an SMD custom-shape pad carrying that layer's polygonized
    copper (outer layers directly, inner layers through a custom padstack with a 0.001 mm F.Cu anchor dot), the
    staggered series link vias are through-hole pads "1", pad "2" is the last layer reached from the final link via,
    (net_tie_pad_groups "1,2") lets pad 1 and pad 2 sit on different nets, and the footprint is excluded from the
    BOM by default. Core slots are drawn on Dwgs.User (a footprint cannot cut Edge.Cuts)."""
    import pcbnew
    lib = os.path.join(tempfile.mkdtemp(prefix="planar_fp_"), "planar.pretty")
    write_footprint_file(layout, lib, _safe_fp_name(name), ref=ref, value=value, exclude_from_bom=exclude_from_bom)
    fp = pcbnew.FootprintLoad(lib, _safe_fp_name(name))
    if fp is None:
        raise RuntimeError("could not load generated footprint %s" % name)
    fp.SetFPID(pcbnew.LIB_ID("", name))
    fp.SetExcludedFromBOM(bool(exclude_from_bom))
    return fp


def save_footprint_to_library(layout: Layout, lib_dir: str, name: str, **kw) -> str:
    """Write <lib_dir>/<name>.kicad_mod (lib_dir is a .pretty folder, created if missing). Returns the path."""
    if not lib_dir.endswith(".pretty"):
        lib_dir = lib_dir + ".pretty"
    return write_footprint_file(layout, lib_dir, name, **kw)


def assign_footprint_net(board, fp, net_name: str = "COIL") -> None:
    """Put every pad and copper zone of a placed inductor footprint on one net and refill the zones."""
    import pcbnew
    net = board.FindNet(net_name)
    if net is None:
        net = pcbnew.NETINFO_ITEM(board, net_name)
        board.Add(net)
    for p in fp.Pads():
        p.SetNet(net)
    for z in fp.Zones():
        z.SetNet(net)
        z.SetLocalClearance(0)
        z.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL)
    try:
        pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    except Exception:
        pass


def place_footprint_on_board(board, layout: Layout, name: str, at_mm=None, ref: Optional[str] = None, **kw):
    """Drop the generated inductor footprint onto an open board (excluded from BOM by default).

    The footprint is written to a temporary .pretty library and loaded with pcbnew.FootprintLoad, so the placed
    footprint is identical to the one Save to Library writes. Places it just right of the existing board contents
    when at_mm is None. Returns the footprint."""
    import pcbnew
    lib = os.path.join(tempfile.mkdtemp(prefix="planar_fp_"), "planar.pretty")
    kw.pop("ref", None)
    write_footprint_file(layout, lib, _safe_fp_name(name), ref=ref or "L**", **kw)
    fp = pcbnew.FootprintLoad(lib, _safe_fp_name(name))
    if fp is None:
        raise RuntimeError("could not load generated footprint %s" % name)
    fp.SetFPID(pcbnew.LIB_ID("", name))
    if at_mm is None:
        bb = board.GetBoardEdgesBoundingBox()
        x0, y0, x1, y1 = layout.bbox(0.25)
        if bb.GetWidth() > 0 and board.GetDrawings().__len__() + len(board.GetTracks()) + len(board.GetFootprints()) > 0:
            at_mm = (pcbnew.ToMM(bb.GetRight()) + 3.0 - x0, pcbnew.ToMM(bb.GetTop()) - y0)
        else:
            at_mm = (0.0, 0.0)
    fp.SetPosition(_pt(at_mm[0], at_mm[1]))
    if board.GetCopperLayerCount() < layout.stackup.n:
        board.SetCopperLayerCount(layout.stackup.n)
    # unique reference L1, L2, ...
    if ref is None:
        used = {f.GetReference() for f in board.GetFootprints()}
        k = 1
        while "L%d" % k in used:
            k += 1
        fp.SetReference("L%d" % k)
    board.Add(fp)
    fp.SetExcludedFromBOM(True)
    return fp
