"""Reusable ui_study.md-compliant widgets: CommitNumberField (Enter-to-commit) and KpiCard."""
from __future__ import annotations

from typing import Callable, Optional
import wx

from .theme import Palette, wx_col


class CommitNumberField(wx.Panel):
    """Numeric input that commits strictly on Enter and reverts on Escape (never on keystroke).

    Features per ui_study.md:
      - Dirty visual cue while editing (tinted background + status callback hint).
      - Enter validates and commits; Escape reverts cleanly.
      - Inline red error text under the field when invalid (keeps last valid value).
      - Consistent unit label aligned beside the input.
    """

    def __init__(
        self,
        parent: wx.Window,
        palette: Palette,
        value: float,
        unit: str = "",
        min_val: float = 0.0,
        max_val: float = 1e9,
        as_int: bool = False,
        decimals: int = 2,
        tooltip: str = "",
        on_commit: Optional[Callable[[float], None]] = None,
        on_dirty_change: Optional[Callable[[bool], None]] = None,
    ):
        super().__init__(parent)
        self._palette = palette
        self._min = min_val
        self._max = max_val
        self._as_int = as_int
        self._decimals = decimals
        self._on_commit = on_commit
        self._on_dirty_change = on_dirty_change
        self._committed = float(int(round(value))) if as_int else float(value)
        self._dirty = False
        self._updating = False

        outer = wx.BoxSizer(wx.VERTICAL)
        row = wx.BoxSizer(wx.HORIZONTAL)

        self.ctrl = wx.TextCtrl(
            self,
            value=self._fmt(self._committed),
            style=wx.TE_PROCESS_ENTER,
            size=(92, -1),
        )
        self._normal_bg = self.ctrl.GetBackgroundColour()
        self._normal_fg = self.ctrl.GetForegroundColour()
        if tooltip:
            self.ctrl.SetToolTip(tooltip)
        row.Add(self.ctrl, 1, wx.EXPAND)

        if unit:
            self.unit_lbl = wx.StaticText(self, label=unit, size=(38, -1))
            self.unit_lbl.SetForegroundColour(wx_col(palette.muted))
            if tooltip:
                self.unit_lbl.SetToolTip(tooltip)
            row.Add(self.unit_lbl, 0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 5)
        else:
            self.unit_lbl = None

        outer.Add(row, 0, wx.EXPAND)

        self.err_lbl = wx.StaticText(self, label="")
        self.err_lbl.SetForegroundColour(wx_col(palette.err_fg))
        font = self.err_lbl.GetFont()
        font.SetPointSize(max(7, font.GetPointSize() - 1))
        self.err_lbl.SetFont(font)
        self.err_lbl.Hide()
        outer.Add(self.err_lbl, 0, wx.TOP, 2)

        self.SetSizer(outer)

        self.ctrl.Bind(wx.EVT_TEXT, self._on_text)
        self.ctrl.Bind(wx.EVT_TEXT_ENTER, self._on_enter)
        self.ctrl.Bind(wx.EVT_KEY_DOWN, self._on_key_down)

    def _fmt(self, v: float) -> str:
        if self._as_int:
            return str(int(round(v)))
        txt = f"{v:.{self._decimals}f}"
        if "." in txt:
            txt = txt.rstrip("0").rstrip(".")
        return txt

    @property
    def value(self) -> float:
        return self._committed

    @property
    def is_dirty(self) -> bool:
        return self._dirty

    def set_value(self, v: float, notify: bool = False) -> None:
        self._committed = float(int(round(v))) if self._as_int else float(v)
        self._updating = True
        try:
            self.ctrl.ChangeValue(self._fmt(self._committed))
            self._set_dirty(False)
            self._clear_error()
        finally:
            self._updating = False
        if notify and self._on_commit:
            self._on_commit(self._committed)

    def _set_dirty(self, dirty: bool) -> None:
        if self._dirty == dirty:
            return
        self._dirty = dirty
        if dirty:
            self.ctrl.SetBackgroundColour(wx_col(self._palette.dirty_bg))
            self.ctrl.SetForegroundColour(wx_col(self._palette.text))
        else:
            self.ctrl.SetBackgroundColour(self._normal_bg)
            self.ctrl.SetForegroundColour(self._normal_fg)
        self.ctrl.Refresh()
        if self._on_dirty_change:
            self._on_dirty_change(dirty)

    def _show_error(self, msg: str) -> None:
        self.ctrl.SetBackgroundColour(wx_col(self._palette.err_bg))
        self.ctrl.SetForegroundColour(wx_col(self._palette.err_fg))
        self.err_lbl.SetLabel(msg)
        self.err_lbl.Show()
        self.GetParent().Layout()
        self.ctrl.Refresh()

    def _clear_error(self) -> None:
        if self.err_lbl.IsShown():
            self.err_lbl.SetLabel("")
            self.err_lbl.Hide()
            self.GetParent().Layout()

    def _on_text(self, evt: wx.CommandEvent) -> None:
        if not self._updating:
            self._set_dirty(True)
        evt.Skip()

    def _on_key_down(self, evt: wx.KeyEvent) -> None:
        if evt.GetKeyCode() == wx.WXK_ESCAPE:
            self.revert()
            return
        evt.Skip()

    def revert(self) -> None:
        self._updating = True
        try:
            self.ctrl.ChangeValue(self._fmt(self._committed))
            self._set_dirty(False)
            self._clear_error()
        finally:
            self._updating = False

    def commit(self) -> bool:
        """Validate and commit current text. Returns True if committed cleanly."""
        raw = self.ctrl.GetValue().strip()
        try:
            val = float(raw)
            if self._as_int:
                if abs(val - round(val)) > 1e-6:
                    raise ValueError("must be an integer")
                val = float(int(round(val)))
        except ValueError:
            self._show_error("Enter a valid number — not saved")
            return False
        if val < self._min or val > self._max:
            self._show_error(f"Range {self._fmt(self._min)}..{self._fmt(self._max)} — not saved")
            return False

        self._committed = val
        self._updating = True
        try:
            self.ctrl.ChangeValue(self._fmt(self._committed))
            self._clear_error()
            self._set_dirty(False)
        finally:
            self._updating = False
        if self._on_commit:
            self._on_commit(self._committed)
        return True

    def _on_enter(self, evt: wx.CommandEvent) -> None:
        self.commit()


class KpiCard(wx.Panel):
    """Compact metric card for the top KPI strip."""

    def __init__(self, parent: wx.Window, palette: Palette, title: str, tooltip: str = ""):
        super().__init__(parent, style=wx.BORDER_SIMPLE)
        self.SetBackgroundColour(wx_col(palette.card))
        sizer = wx.BoxSizer(wx.VERTICAL)
        self.title_lbl = wx.StaticText(self, label=title)
        tf = self.title_lbl.GetFont()
        tf.SetPointSize(max(7, tf.GetPointSize() - 1))
        self.title_lbl.SetFont(tf)
        self.title_lbl.SetForegroundColour(wx_col(palette.muted))

        self.val_lbl = wx.StaticText(self, label="—")
        vf = self.val_lbl.GetFont()
        vf.SetWeight(wx.FONTWEIGHT_BOLD)
        vf.SetPointSize(vf.GetPointSize() + 1)
        self.val_lbl.SetFont(vf)
        self.val_lbl.SetForegroundColour(wx_col(palette.text))

        sizer.Add(self.title_lbl, 0, wx.LEFT | wx.RIGHT | wx.TOP, 6)
        sizer.Add(self.val_lbl, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, 6)
        self.SetSizer(sizer)
        if tooltip:
            self.SetToolTip(tooltip)
            self.title_lbl.SetToolTip(tooltip)
            self.val_lbl.SetToolTip(tooltip)

    def set_value(self, text: str, fg=None, bg=None) -> None:
        self.val_lbl.SetLabel(text)
        if fg is not None:
            self.val_lbl.SetForegroundColour(fg)
        if bg is not None:
            self.SetBackgroundColour(bg)
        self.Layout()
        self.Refresh()
