"""Read the open KiCad board's layer count, stackup and DFM clearances (inside KiCad), no extra dependencies.

Inside KiCad the live pcbnew.BOARD gives the copper layer count and the design rules directly. The stackup
(copper and dielectric thicknesses) is read from the board file on disk when it has a (stackup ...) block, using the
pure-Python board_reader. Anything missing falls back to the current design values and is reported in 'notes'.
"""
from __future__ import annotations

import os
from typing import Dict, Optional

from . import board_reader


def read_board_setup(board) -> Optional[Dict]:
    """Return {"n_layers", "cu_um", "diel_um", "er", "clearance", "min_width", "edge_clr", "notes"} or None."""
    if board is None:
        return None
    try:
        import pcbnew
    except ImportError:
        return None
    notes = []
    out: Dict = {"notes": notes}
    try:
        out["n_layers"] = int(board.GetCopperLayerCount())
    except Exception:
        out["n_layers"] = None

    ds = board.GetDesignSettings()
    for key, attr in (("clearance", "m_MinClearance"), ("min_width", "m_TrackMinWidth"),
                      ("edge_clr", "m_CopperEdgeClearance")):
        try:
            val = float(pcbnew.ToMM(getattr(ds, attr)))
            out[key] = val if val > 0 else None
        except Exception:
            out[key] = None
    try:
        nc = ds.m_NetSettings.GetDefaultNetclass()
        c = float(pcbnew.ToMM(nc.GetClearance()))
        if c > 0:
            out["clearance"] = max(out["clearance"] or 0.0, c)
    except Exception:
        pass

    stack = None
    path = ""
    try:
        path = board.GetFileName() or ""
    except Exception:
        path = ""
    if path and os.path.isfile(path):
        try:
            stack = board_reader.read_stackup(path)
        except Exception:
            stack = None
        pro = os.path.splitext(path)[0] + ".kicad_pro"
        if os.path.isfile(pro):
            try:
                dfm = board_reader.read_dfm(pro)
                if "read from" in dfm.source:
                    out["clearance"] = max(out.get("clearance") or 0.0, dfm.min_s)
                    out["min_width"] = max(out.get("min_width") or 0.0, dfm.min_w)
            except Exception:
                pass
    if stack is not None:
        out["cu_um"] = [c * 1e3 for c in stack.cu_mm]
        out["diel_um"] = [d * 1e3 for d in stack.gap_mm]
        out["er"] = stack.er
        notes.append("stackup read from %s" % os.path.basename(path))
        if out["n_layers"] and stack.n != out["n_layers"]:
            notes.append("stackup lists %d copper layers, board has %d" % (stack.n, out["n_layers"]))
    else:
        out["cu_um"] = None
        out["diel_um"] = None
        out["er"] = None
        notes.append("no stackup block in the board file; copper / dielectric kept from the design")
    return out


def summarize(setup: Dict) -> str:
    if not setup:
        return "No open board"
    parts = []
    if setup.get("n_layers"):
        parts.append("%d copper layers" % setup["n_layers"])
    if setup.get("cu_um"):
        cu = setup["cu_um"]
        parts.append("Cu %.0f-%.0f um" % (min(cu), max(cu)))
    if setup.get("diel_um"):
        d = setup["diel_um"]
        parts.append("dielectric %.0f-%.0f um" % (min(d), max(d)))
    if setup.get("clearance"):
        parts.append("clearance %.3g mm" % setup["clearance"])
    if setup.get("edge_clr"):
        parts.append("edge %.3g mm" % setup["edge_clr"])
    txt = "Board: " + ", ".join(parts)
    if setup.get("notes"):
        txt += " (" + "; ".join(setup["notes"]) + ")"
    return txt
