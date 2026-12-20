"""KiCad 10 pcbnew.ActionPlugin wrapper for Planar Inductor Designer."""
from __future__ import annotations

import os
import pcbnew


class PlanarMagneticsPlugin(pcbnew.ActionPlugin):
    """ActionPlugin that opens the Planar Inductor Designer dialog inside KiCad pcbnew."""

    def defaults(self) -> None:
        self.name = "Planar Inductor Designer"
        self.category = "Magnetics"
        self.description = (
            "Quickly design, auto-optimize and place planar PCB inductors "
            "(pure magnetics inputs, analytic results)."
        )
        self.show_toolbar_button = True
        icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icon.png")
        if os.path.isfile(icon_path):
            self.icon_file_name = icon_path

    def Run(self) -> None:
        import wx
        from planar_mag.ui.dialog import launch_dialog

        board = pcbnew.GetBoard()
        parent = None
        try:
            for w in wx.GetTopLevelWindows():
                if w.IsShown() and "PCB Editor" in w.GetTitle():
                    parent = w
                    break
        except Exception:
            parent = None
        launch_dialog(board=board, parent=parent)
