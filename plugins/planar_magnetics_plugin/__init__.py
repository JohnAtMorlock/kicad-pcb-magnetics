"""KiCad 8/9/10 Action Plugin entry point for Planar Magnetics PCB Designer."""

from __future__ import annotations

import os
from pathlib import Path

try:
    import pcbnew
except Exception:
    pcbnew = None  # Allows headless testing & importing outside KiCad

_REGISTERED = False


class PlanarMagneticsActionPlugin(pcbnew.ActionPlugin if pcbnew is not None else object):
    """Registers Planar Magnetics PCB Designer in KiCad PCB Editor Tools -> External Plugins."""

    def defaults(self) -> None:
        self.name = "Planar Magnetics PCB Designer"
        self.category = "Magnetics & Power Electronics"
        self.description = (
            "Design, analyze (100 kHz - 10 MHz), Pareto-triage, and export interleaved "
            "planar transformers and multi-layer spiral inductors (KiCad, SPICE, FastHenry, FasterCap)."
        )
        self.show_toolbar_button = True
        icon = Path(__file__).parent / "icon.png"
        if not icon.exists():
            icon = Path(__file__).parent.parent / "icon.png"
        if icon.exists():
            self.icon_file_name = str(icon)

    def Run(self) -> None:
        import wx
        from .dialog import PlanarMagneticsFrame

        board = pcbnew.GetBoard() if pcbnew is not None else None
        parent = wx.GetTopLevelWindows()[0] if wx.GetTopLevelWindows() else None
        frame = PlanarMagneticsFrame(parent=parent, board=board)
        frame.Show()


def register_plugin() -> bool:
    global _REGISTERED
    if _REGISTERED or pcbnew is None:
        return False
    PlanarMagneticsActionPlugin().register()
    _REGISTERED = True
    return True


if (
    pcbnew is not None
    and os.environ.get("PLANAR_MAGNETICS_NO_AUTOREGISTER") != "1"
    and os.environ.get("PLANAR_MAGNETICS_DEFER_REGISTER") != "1"
):
    register_plugin()
