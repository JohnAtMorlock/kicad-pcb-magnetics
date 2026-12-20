"""Goal-first Planar Inductor Designer GUI (wxPython + KiCad 10 pcbnew, pure stdlib).

Workflow (v1: inductor tool only; transformer backend modules stay in the package but are not exposed):
  Step 1 - Inductor Geometry Chooser : Rectangular Spiral | Circular Spiral | Gapped Planar Core (landing screen)
  Step 3 - Goal-First Designer: "<- Back" + breadcrumb, Design Goal + Board Constraints (no manual turns/trace
                                inputs; chart-click only), 5-card spec strip, Trade-off Chart (with
                                Footprint vs DCR / DCR vs L toggle), Top PCB Layers, Cross-Section,
                                single primary action (Place on Board / Save .kicad_pcb), and a
                                separate Loss Report... window for operating conditions & loss breakdown.
"""
from __future__ import annotations

import dataclasses
import math
import os
import threading
from typing import Dict, List, Optional, Sequence, Tuple

import wx

from .. import board_setup, component, cores, geometries, geometry, kicad_gen, spiral_solver
from ..presets import Rating
from .canvas import PreviewCanvas, VIEW_CROSS_SECTION, VIEW_LOSS, VIEW_PARETO, VIEW_TOP_PCB
from .theme import Palette, apply_contrast, get_palette, wx_col
from .widgets import CommitNumberField, KpiCard

CU_OZ_OPTIONS = [("0.5 oz", 17.5), ("1 oz", 35.0), ("2 oz", 70.0), ("3 oz", 105.0), ("4 oz", 140.0)]
STACK_N_OPTIONS = [2, 4, 6, 8]
INTERLEAVING_OPTIONS = ["Auto", "PSPS", "PPSS"]


def _oz_to_um(oz: float) -> float:
    return round(float(oz) * 35.0, 2)


def _um_to_oz_index(cu_um: float) -> int:
    best_i, best_d = 2, 1e9
    for i, (_, um) in enumerate(CU_OZ_OPTIONS):
        d = abs(um - cu_um)
        if d < best_d:
            best_i, best_d = i, d
    return best_i


def _set_card(card: KpiCard, pal: Palette, text: str, tip: str = "", fg=None, bg=None) -> None:
    card.set_value(text, fg=wx_col(fg or pal.text), bg=wx_col(bg or pal.card))
    if tip:
        card.SetToolTip(tip)
        card.title_lbl.SetToolTip(tip)
        card.val_lbl.SetToolTip(tip)


# ----------------------------------------------------------------------------- Clickable Chooser Card
class _ChooserCard(wx.Panel):
    """Crisp, clickable card for Step 1 and Step 2 choosers."""

    def __init__(self, parent: wx.Window, palette: Palette, title: str, subtitle: str,
                 badge: str = "", on_click=None):
        super().__init__(parent, style=wx.BORDER_SIMPLE)
        self._pal = palette
        self._on_click = on_click
        self.SetBackgroundColour(wx_col(palette.card))
        self.SetCursor(wx.Cursor(wx.CURSOR_HAND))

        s = wx.BoxSizer(wx.VERTICAL)
        if badge:
            b = wx.StaticText(self, label=badge)
            bf = b.GetFont()
            bf.SetPointSize(max(8, bf.GetPointSize() - 1))
            bf.SetWeight(wx.FONTWEIGHT_BOLD)
            b.SetFont(bf)
            b.SetForegroundColour(wx_col(palette.accent))
            s.Add(b, 0, wx.LEFT | wx.RIGHT | wx.TOP, 16)

        t = wx.StaticText(self, label=title)
        tf = t.GetFont()
        tf.SetPointSize(tf.GetPointSize() + 3)
        tf.SetWeight(wx.FONTWEIGHT_BOLD)
        t.SetFont(tf)
        t.SetForegroundColour(wx_col(palette.text))
        s.Add(t, 0, wx.LEFT | wx.RIGHT | wx.TOP, 16 if not badge else 6)

        sub = wx.StaticText(self, label=subtitle)
        sub.SetForegroundColour(wx_col(palette.muted))
        sub.Wrap(285)
        s.Add(sub, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP | wx.BOTTOM, 16)

        cta = wx.StaticText(self, label="Select  \u2192")
        cf = cta.GetFont()
        cf.SetWeight(wx.FONTWEIGHT_BOLD)
        cta.SetFont(cf)
        cta.SetForegroundColour(wx_col(palette.accent))
        s.Add(cta, 0, wx.ALIGN_RIGHT | wx.RIGHT | wx.BOTTOM, 14)

        self.SetSizer(s)
        self.SetMinSize((310, 215))

        for w in (self, t, sub, cta) + ((b,) if badge else ()):
            w.Bind(wx.EVT_LEFT_UP, self._clicked)
            w.Bind(wx.EVT_ENTER_WINDOW, self._enter)
            w.Bind(wx.EVT_LEAVE_WINDOW, self._leave)

    def _clicked(self, evt):
        if self._on_click:
            self._on_click()

    def _enter(self, evt):
        self.SetBackgroundColour(wx_col(self._pal.dirty_bg if not self._pal.dark else (54, 60, 72)))
        self.Refresh()

    def _leave(self, evt):
        self.SetBackgroundColour(wx_col(self._pal.card))
        self.Refresh()


# ----------------------------------------------------------------------------- Separate Loss Report Dialog
class LossReportDialog(wx.Dialog):
    """Standalone Loss Report window: operating conditions -> Rac/Rdc, Q, Bpk, Isat, Ploss, dT & Loss chart."""

    def __init__(self, parent: "PlanarMagneticsFrame", palette: Palette):
        super().__init__(
            parent,
            title="Loss Report \u2014 Operating Conditions & Thermal Estimate",
            size=(780, 560),
            style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER,
        )
        self._owner = parent
        self._pal = palette
        self.SetBackgroundColour(wx_col(palette.bg))
        self.SetMinSize((680, 480))

        root = wx.BoxSizer(wx.VERTICAL)

        # Header
        hdr = wx.StaticText(self, label="Operating Conditions (press Enter to update losses)")
        hf = hdr.GetFont()
        hf.SetPointSize(hf.GetPointSize() + 1)
        hf.SetWeight(wx.FONTWEIGHT_BOLD)
        hdr.SetFont(hf)
        hdr.SetForegroundColour(wx_col(palette.text))
        root.Add(hdr, 0, wx.LEFT | wx.RIGHT | wx.TOP, 14)

        # Inputs bar (clean 4-column grid)
        in_panel = wx.Panel(self, style=wx.BORDER_SIMPLE)
        in_panel.SetBackgroundColour(wx_col(palette.panel))
        ig = wx.FlexGridSizer(2, 4, 8, 16)
        for c in range(4):
            ig.AddGrowableCol(c, 1)

        rt = parent._rating
        self._freq_units = [("Hz", 1.0, 4), ("kHz", 1e3, 3), ("MHz", 1e6, 3)]
        self._freq_unit_idx = 2  # default MHz
        self._freq_hz = float(rt.f_Hz)
        freq_row = wx.Panel(in_panel)
        freq_row.SetBackgroundColour(wx_col(palette.panel))
        self.f_field = CommitNumberField(
            freq_row, palette, self._freq_hz / 1e6, "", 1e-5, 1e8, decimals=3,
            tooltip="Switching / excitation frequency (Enter to commit)",
            on_commit=lambda _: self._on_freq_commit(),
        )
        self.f_MHz = self.f_field  # backward-compatible alias
        self.ch_freq_unit = wx.Choice(freq_row, choices=[u[0] for u in self._freq_units])
        self.ch_freq_unit.SetSelection(self._freq_unit_idx)
        self.ch_freq_unit.SetToolTip("Frequency unit: Hz, kHz or MHz")
        self.ch_freq_unit.Bind(wx.EVT_CHOICE, self._on_freq_unit)
        fr_s = wx.BoxSizer(wx.HORIZONTAL)
        fr_s.Add(self.f_field, 1, wx.EXPAND | wx.RIGHT, 5)
        fr_s.Add(self.ch_freq_unit, 0, wx.ALIGN_TOP)
        freq_row.SetSizer(fr_s)
        self._apply_freq_unit_limits()
        self._cur_units = [("mA", 1e-3, 2), ("A", 1.0, 3), ("kA", 1e3, 4)]
        self._temp_units = ["\u00b0C", "K"]
        self._i_rms_a = float(rt.I_rms)
        self._i_pk_a = float(getattr(parent, "_i_pk", rt.I_rms * 1.25))
        self._t_amb_c = float(getattr(parent, "_t_amb", 25.0))

        def unit_row(field_factory, choices, default_tip, on_choice):
            row = wx.Panel(in_panel)
            row.SetBackgroundColour(wx_col(palette.panel))
            fld = field_factory(row)
            ch = wx.Choice(row, choices=choices)
            ch.SetSelection(choices.index(default_tip[0]))
            ch.SetToolTip(default_tip[1])
            ch.Bind(wx.EVT_CHOICE, on_choice)
            s = wx.BoxSizer(wx.HORIZONTAL)
            s.Add(fld, 1, wx.EXPAND | wx.RIGHT, 5)
            s.Add(ch, 0, wx.ALIGN_TOP)
            row.SetSizer(s)
            return row, fld, ch

        self._irms_unit_idx = 1
        self._ipk_unit_idx = 1
        self._tamb_unit_idx = 0
        cur_choices = [u[0] for u in self._cur_units]
        self.irms_row, self.I_rms, self.ch_irms_unit = unit_row(
            lambda p: CommitNumberField(p, palette, self._i_rms_a, "", 1e-5, 5e5, decimals=3,
                                        tooltip="RMS winding current (Enter to commit)",
                                        on_commit=lambda _: self._on_current_commit("rms")),
            cur_choices, ("A", "RMS current unit: mA, A or kA"), lambda e: self._on_current_unit("rms"))
        self.ipk_row, self.I_pk, self.ch_ipk_unit = unit_row(
            lambda p: CommitNumberField(p, palette, self._i_pk_a, "", 1e-5, 1e6, decimals=3,
                                        tooltip="Peak / ripple current for flux density and saturation check (Enter to commit)",
                                        on_commit=lambda _: self._on_current_commit("pk")),
            cur_choices, ("A", "Peak / ripple current unit: mA, A or kA"), lambda e: self._on_current_unit("pk"))
        self.tamb_row, self.T_amb, self.ch_tamb_unit = unit_row(
            lambda p: CommitNumberField(p, palette, self._t_amb_c, "", -40.0, 150.0, decimals=1,
                                        tooltip="Ambient temperature (Enter to commit)",
                                        on_commit=lambda _: self._on_tamb_commit()),
            list(self._temp_units), ("\u00b0C", "Ambient temperature unit: \u00b0C or K"), self._on_tamb_unit)

        for lbl in ("Frequency", "RMS Current", "Peak / Ripple Current", "Ambient Temp"):
            st = wx.StaticText(in_panel, label=lbl)
            st.SetForegroundColour(wx_col(palette.muted))
            ig.Add(st, 0, wx.ALIGN_LEFT)
        for fld in (freq_row, self.irms_row, self.ipk_row, self.tamb_row):
            ig.Add(fld, 1, wx.EXPAND)

        in_s = wx.BoxSizer(wx.VERTICAL)
        in_s.Add(ig, 1, wx.EXPAND | wx.ALL, 12)
        in_panel.SetSizer(in_s)
        root.Add(in_panel, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 14)

        # 6-card readout strip
        kpi_row = wx.BoxSizer(wx.HORIZONTAL)
        self.cards: List[KpiCard] = []
        for title in ("Rac / Rdc", "Q Factor", "Bpk", "Isat", "Total Loss", "dT est."):
            c = KpiCard(self, palette, title, "\u2014")
            self.cards.append(c)
            kpi_row.Add(c, 1, wx.EXPAND | wx.RIGHT, 6)
        root.Add(kpi_row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 12)

        # Loss breakdown canvas
        self.canvas = PreviewCanvas(self, palette)
        self.canvas.set_view(VIEW_LOSS)
        root.Add(self.canvas, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 12)

        # Close button row
        bot = wx.BoxSizer(wx.HORIZONTAL)
        bot.AddStretchSpacer(1)
        btn_close = wx.Button(self, wx.ID_CLOSE, "Close")
        btn_close.Bind(wx.EVT_BUTTON, lambda _: self.Close())
        bot.Add(btn_close, 0)
        root.Add(bot, 0, wx.EXPAND | wx.ALL, 12)

        self.SetSizer(root)
        apply_contrast(self)
        self.recompute()

    # ------------------------------------------------------------- frequency unit handling
    def _apply_freq_unit_limits(self) -> None:
        mult = self._freq_units[self._freq_unit_idx][1]
        self.f_field._min = 1.0 / mult
        self.f_field._max = 1e8 / mult
        self.f_field._decimals = self._freq_units[self._freq_unit_idx][2]

    def _show_frequency(self) -> None:
        mult = self._freq_units[self._freq_unit_idx][1]
        self.f_field.set_value(self._freq_hz / mult)

    @property
    def frequency_hz(self) -> float:
        return self._freq_hz

    def set_frequency_unit(self, unit: str) -> None:
        """Switch Hz / kHz / MHz, keeping the physical frequency unchanged."""
        names = [u[0] for u in self._freq_units]
        if unit not in names:
            raise ValueError(unit)
        self.ch_freq_unit.SetSelection(names.index(unit))
        self._on_freq_unit(None)

    def _on_freq_unit(self, evt) -> None:
        idx = self.ch_freq_unit.GetSelection()
        if not (0 <= idx < len(self._freq_units)):
            return
        # If the user typed a new value but has not pressed Enter yet, apply it in the old unit first.
        if self.f_field.is_dirty:
            self.f_field.commit()
        self._freq_unit_idx = idx
        self._apply_freq_unit_limits()
        self._show_frequency()
        self.recompute()

    def _on_freq_commit(self) -> None:
        mult = self._freq_units[self._freq_unit_idx][1]
        self._freq_hz = self.f_field.value * mult
        self.recompute()

    # ------------------------------------------------------------- current / temperature units
    def _cur_state(self, which: str):
        if which == "rms":
            return self.I_rms, self.ch_irms_unit, "_irms_unit_idx", "_i_rms_a"
        return self.I_pk, self.ch_ipk_unit, "_ipk_unit_idx", "_i_pk_a"

    def _on_current_commit(self, which: str) -> None:
        fld, _, idx_attr, val_attr = self._cur_state(which)
        mult = self._cur_units[getattr(self, idx_attr)][1]
        setattr(self, val_attr, fld.value * mult)
        self.recompute()

    def set_current_unit(self, which: str, unit: str) -> None:
        _, ch, _, _ = self._cur_state(which)
        names = [u[0] for u in self._cur_units]
        if unit not in names:
            raise ValueError(unit)
        ch.SetSelection(names.index(unit))
        self._on_current_unit(which)

    def _on_current_unit(self, which: str) -> None:
        fld, ch, idx_attr, val_attr = self._cur_state(which)
        idx = ch.GetSelection()
        if not (0 <= idx < len(self._cur_units)):
            return
        if fld.is_dirty:
            fld.commit()
        setattr(self, idx_attr, idx)
        _, mult, dec = self._cur_units[idx]
        fld._decimals = dec
        fld.set_value(getattr(self, val_attr) / mult)
        self.recompute()

    def _on_tamb_commit(self) -> None:
        v = self.T_amb.value
        self._t_amb_c = v - 273.15 if self._tamb_unit_idx == 1 else v
        self.recompute()

    def set_temp_unit(self, unit: str) -> None:
        if unit not in self._temp_units:
            raise ValueError(unit)
        self.ch_tamb_unit.SetSelection(self._temp_units.index(unit))
        self._on_tamb_unit(None)

    def _on_tamb_unit(self, evt) -> None:
        idx = self.ch_tamb_unit.GetSelection()
        if not (0 <= idx < 2):
            return
        if self.T_amb.is_dirty:
            self.T_amb.commit()
        self._tamb_unit_idx = idx
        if idx == 1:
            self.T_amb._min, self.T_amb._max = -40.0 + 273.15, 150.0 + 273.15
            self.T_amb.set_value(self._t_amb_c + 273.15)
        else:
            self.T_amb._min, self.T_amb._max = -40.0, 150.0
            self.T_amb.set_value(self._t_amb_c)
        self.recompute()

    def recompute(self) -> None:
        f_Hz = self._freq_hz
        i_rms = self._i_rms_a
        i_pk = max(i_rms, self._i_pk_a)
        t_amb = self._t_amb_c

        # Persist operating conditions back to owner
        self._owner._i_pk = i_pk
        self._owner._t_amb = t_amb
        self._owner._rating = dataclasses.replace(
            self._owner._rating,
            f_Hz=f_Hz,
            I_rms=i_rms,
            T_cu=min(150.0, t_amb + 40.0),
        )

        lay, res, mode_str = self._owner._analyze_for_loss_report(f_Hz, i_rms, i_pk, t_amb)
        if lay is None or not res:
            for c in self.cards:
                c.set_value("\u2014")
            return

        # Extract Rac / Rdc
        if mode_str == "transformer":
            fr = res.get("FR_fund", {}).get("P", res.get("FR", 1.0))
            L_uH = res.get("L_mag_uH", res.get("Lm_uH", 0.0))
            rac_p = res.get("R_ac_mohm", {}).get("P", 1.0)
            q_val = res.get("Q") or ((2.0 * math.pi * f_Hz * L_uH * 1e-6) / max(1e-9, rac_p * 1e-3))
        else:
            fr = res.get("FR", 1.0)
            q_val = res.get("Q", 0.0)

        bpk = res.get("B_pk_mT")
        isat = res.get("I_sat_A")
        if isat is None and mode_str == "transformer" and self._owner._geom_key == "planar_core":
            try:
                from .. import physics as ph
                spec_x = self._owner._active_spec
                core_x = cores.get_core(spec_x.core)
                mat_x = cores.get_material(self._owner._rating.material)
                Np_x = int(res.get("Np", spec_x.n_p * 2))
                isat = ph.saturation_current(core_x, mat_x, Np_x, self._owner._rating.gap_mm)
            except Exception:
                isat = None
        p_tot = float(res.get("P_total", 0.0))
        dt = float(res.get("delta_T_C", 0.0))
        bsat_ok = res.get("B_sat_ok", True)

        pal = self._pal
        _set_card(self.cards[0], pal, f"{fr:.2f}x", "AC to DC resistance ratio")
        _set_card(self.cards[1], pal, f"{q_val:.1f}" if q_val else "\u2014", "Quality factor at operating frequency")
        if bpk is not None:
            fg = pal.ok_fg if bsat_ok else pal.err_fg
            bg = pal.ok_bg if bsat_ok else pal.err_bg
            _set_card(self.cards[2], pal, f"{bpk:.0f} mT", "Peak magnetic flux density", fg=fg, bg=bg)
        else:
            _set_card(self.cards[2], pal, "Air core", "No ferrite core or sheet")
        _set_card(self.cards[3], pal, f"{isat:.1f} A" if isat is not None else "\u2014", "Estimated saturation current")
        _set_card(self.cards[4], pal, f"{p_tot:.3f} W", "Total copper + core power dissipation")
        t_hot = t_amb + dt
        dt_fg = pal.ok_fg if t_hot < 100.0 else (pal.warn_fg if t_hot < 125.0 else pal.err_fg)
        dt_bg = pal.ok_bg if t_hot < 100.0 else (pal.warn_bg if t_hot < 125.0 else pal.err_bg)
        _set_card(self.cards[5], pal, f"+{dt:.1f} \u00b0C", f"Estimated hotspot {t_hot:.0f} deg C at {t_amb:.0f} deg C ambient", fg=dt_fg, bg=dt_bg)

        self.canvas.set_data(mode_str, lay, res, op=None)
        self.canvas.set_view(VIEW_LOSS)
        self.Layout()


# ----------------------------------------------------------------------------- Main Window
class PlanarMagneticsFrame(wx.Frame):
    """Goal-first Planar Magnetics Designer for KiCad 10."""

    def __init__(self, parent=None, board=None, dark: Optional[bool] = None):
        super().__init__(
            parent,
            title="Planar Inductor Designer",
            size=(1160, 760),
            style=wx.DEFAULT_FRAME_STYLE,
        )
        self._board = board
        self._pal: Palette = get_palette(dark)
        self.SetBackgroundColour(wx_col(self._pal.bg))
        self.SetMinSize((980, 640))

        # Navigation & design state
        self._step: str = "geometry"           # "geometry" (landing chooser) | "designer"
        self._branch: str = "inductor"         # "inductor" | "transformer"
        self._geom_key: str = "square"         # inductor: square|circle|core; transformer: planar_core|coreless_spiral
        self._goal_mode: str = "solve_footprint"  # "solve_footprint" | "solve_inductance"
        self._chart_mode: str = "footprint_vs_dcr"  # "footprint_vs_dcr" | "dcr_vs_l"
        self._sheet_mode: str = "none"         # "none" | "top" | "both"

        # Board constraints
        self._stack_n: int = 4
        self._board_constraints_locked: bool = False
        self._selected_layers: Tuple[int, ...] = (0, 1, 2, 3)
        self._cu_um: float = 70.0              # 2 oz default
        self._min_w: float = 0.127
        self._min_s: float = 0.15

        # Operating conditions (for Loss Report)
        self._rating: Rating = Rating(f_Hz=1e6, I_rms=2.0, material="3F46", gap_mm=0.2, T_cu=65.0)
        self._i_pk: float = 2.5
        self._t_amb: float = 25.0

        # Active solved design & Pareto data
        self._layout: Optional[geometry.Layout] = None
        self._metrics: Dict = {}
        self._issues: List = []
        self._active_spec = None
        self._active_op = None

        self._fp_recs: List[Dict] = []
        self._fp_front: List[int] = []
        self._dl_recs: List[Dict] = []
        self._dl_front: List[int] = []
        self._selected_rec_idx: Optional[int] = None

        self._solve_seq: int = 0
        self._solve_thread: Optional[threading.Thread] = None
        self._solve_done = threading.Event()
        self._solve_done.set()

        self._build_ui()
        if self._board is not None:
            self.read_from_board(auto=True)
        self.show_step("geometry")
        apply_contrast(self)
        self.Centre()

    # ------------------------------------------------------------------ UI Construction
    def _build_ui(self) -> None:
        self._root_sizer = wx.BoxSizer(wx.VERTICAL)
        self._step1_panel = self._build_step1_panel()
        self._step2_panel = self._build_step2_panel()
        self._designer_panel = self._build_designer_panel()

        for p in (self._step1_panel, self._step2_panel, self._designer_panel):
            self._root_sizer.Add(p, 1, wx.EXPAND)
        self.SetSizer(self._root_sizer)

    def _build_step1_panel(self) -> wx.Panel:
        p = wx.Panel(self)
        p.SetBackgroundColour(wx_col(self._pal.bg))
        outer = wx.BoxSizer(wx.VERTICAL)
        outer.AddStretchSpacer(2)

        title = wx.StaticText(p, label="What are you making?")
        tf = title.GetFont()
        tf.SetPointSize(tf.GetPointSize() + 8)
        tf.SetWeight(wx.FONTWEIGHT_BOLD)
        title.SetFont(tf)
        title.SetForegroundColour(wx_col(self._pal.text))
        outer.Add(title, 0, wx.ALIGN_CENTER | wx.BOTTOM, 8)

        sub = wx.StaticText(p, label="Choose a planar magnetic component to optimize for your PCB stackup and design rules.")
        sub.SetForegroundColour(wx_col(self._pal.muted))
        outer.Add(sub, 0, wx.ALIGN_CENTER | wx.BOTTOM, 28)

        cards = wx.BoxSizer(wx.HORIZONTAL)
        c_ind = _ChooserCard(
            p, self._pal,
            geometries.BRANCH_INDUCTOR[0],
            geometries.BRANCH_INDUCTOR[1],
            badge="INDUCTOR",
            on_click=lambda: self.choose_branch("inductor"),
        )
        c_xf = _ChooserCard(
            p, self._pal,
            geometries.BRANCH_TRANSFORMER[0],
            geometries.BRANCH_TRANSFORMER[1],
            badge="TRANSFORMER",
            on_click=lambda: self.choose_branch("transformer"),
        )
        cards.Add(c_ind, 1, wx.EXPAND | wx.RIGHT, 20)
        cards.Add(c_xf, 1, wx.EXPAND)

        wrap = wx.BoxSizer(wx.HORIZONTAL)
        wrap.AddStretchSpacer(1)
        wrap.Add(cards, 0)
        wrap.AddStretchSpacer(1)
        outer.Add(wrap, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 40)

        outer.AddStretchSpacer(3)
        p.SetSizer(outer)
        return p

    def _build_step2_panel(self) -> wx.Panel:
        p = wx.Panel(self)
        p.SetBackgroundColour(wx_col(self._pal.bg))
        outer = wx.BoxSizer(wx.VERTICAL)

        # Landing screen: no Back button (there is no earlier step in v1).
        outer.AddStretchSpacer(1)

        self.step2_title = wx.StaticText(p, label="Choose Inductor Geometry")
        tf = self.step2_title.GetFont()
        tf.SetPointSize(tf.GetPointSize() + 6)
        tf.SetWeight(wx.FONTWEIGHT_BOLD)
        self.step2_title.SetFont(tf)
        self.step2_title.SetForegroundColour(wx_col(self._pal.text))
        outer.Add(self.step2_title, 0, wx.ALIGN_CENTER | wx.BOTTOM, 8)

        self.step2_sub = wx.StaticText(p, label="Select the winding topology that best fits your area, shielding, and inductance goals.")
        self.step2_sub.SetForegroundColour(wx_col(self._pal.muted))
        outer.Add(self.step2_sub, 0, wx.ALIGN_CENTER | wx.BOTTOM, 24)

        # Inductor cards container (3 cards)
        self._ind_cards_panel = wx.Panel(p)
        self._ind_cards_panel.SetBackgroundColour(wx_col(self._pal.bg))
        ind_row = wx.BoxSizer(wx.HORIZONTAL)
        for i, g in enumerate(geometries.INDUCTOR_GEOMETRIES):
            card = _ChooserCard(
                self._ind_cards_panel, self._pal,
                g.title, g.benefit,
                badge=f"OPTION {i + 1}",
                on_click=lambda key=g.key: self.choose_geometry(key),
            )
            ind_row.Add(card, 1, wx.EXPAND | (wx.RIGHT if i < len(geometries.INDUCTOR_GEOMETRIES) - 1 else 0), 16)
        self._ind_cards_panel.SetSizer(ind_row)
        outer.Add(self._ind_cards_panel, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 36)

        # Transformer cards container (2 cards)
        self._xfmr_cards_panel = wx.Panel(p)
        self._xfmr_cards_panel.SetBackgroundColour(wx_col(self._pal.bg))
        xf_row = wx.BoxSizer(wx.HORIZONTAL)
        xf_row.AddStretchSpacer(1)
        for i, g in enumerate(geometries.TRANSFORMER_GEOMETRIES):
            card = _ChooserCard(
                self._xfmr_cards_panel, self._pal,
                g.title, g.benefit,
                badge=f"OPTION {i + 1}",
                on_click=lambda key=g.key: self.choose_geometry(key),
            )
            xf_row.Add(card, 0, wx.EXPAND | (wx.RIGHT if i == 0 else 0), 20)
        xf_row.AddStretchSpacer(1)
        self._xfmr_cards_panel.SetSizer(xf_row)
        outer.Add(self._xfmr_cards_panel, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 36)

        outer.AddStretchSpacer(2)
        p.SetSizer(outer)
        return p

    def _build_designer_panel(self) -> wx.Panel:
        p = wx.Panel(self)
        p.SetBackgroundColour(wx_col(self._pal.bg))
        outer = wx.BoxSizer(wx.VERTICAL)

        # --- Top Bar: <- Back + Breadcrumb (left) | Loss Report..., Read from Board, Help (right)
        top_bar = wx.Panel(p)
        top_bar.SetBackgroundColour(wx_col(self._pal.panel))
        tb = wx.BoxSizer(wx.HORIZONTAL)

        self.btn_back = wx.Button(top_bar, label="\u2190 Back")
        self.btn_back.SetToolTip("Return to geometry chooser")
        self.btn_back.Bind(wx.EVT_BUTTON, lambda _: self.show_step("geometry"))
        tb.Add(self.btn_back, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 10)

        self.breadcrumb_lbl = wx.StaticText(top_bar, label="Inductor  \u203a  Rectangular Spiral")
        bf = self.breadcrumb_lbl.GetFont()
        bf.SetPointSize(bf.GetPointSize() + 1)
        bf.SetWeight(wx.FONTWEIGHT_BOLD)
        self.breadcrumb_lbl.SetFont(bf)
        self.breadcrumb_lbl.SetForegroundColour(wx_col(self._pal.text))
        tb.Add(self.breadcrumb_lbl, 1, wx.ALIGN_CENTER_VERTICAL)

        self.btn_loss_report = wx.Button(top_bar, label="Loss Report...")
        self.btn_loss_report.SetToolTip("Open separate Loss Report window (frequency, current, Rac/Rdc, core loss, dT)")
        self.btn_loss_report.Bind(wx.EVT_BUTTON, self._on_open_loss_report)
        tb.Add(self.btn_loss_report, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)

        self.btn_read_board = wx.Button(top_bar, label="Read from Board")
        self.btn_read_board.SetToolTip("Import copper stackup and clearances from the open KiCad board")
        self.btn_read_board.Bind(wx.EVT_BUTTON, lambda _: self.read_from_board(auto=False))
        tb.Add(self.btn_read_board, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)

        self.btn_help = wx.Button(top_bar, label="Help")
        self.btn_help.SetToolTip("Quick workflow guide and keyboard shortcuts")
        self.btn_help.Bind(wx.EVT_BUTTON, self._on_help)
        tb.Add(self.btn_help, 0, wx.ALIGN_CENTER_VERTICAL)

        top_wrap = wx.BoxSizer(wx.VERTICAL)
        top_wrap.Add(tb, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP | wx.BOTTOM, 8)
        top_bar.SetSizer(top_wrap)
        outer.Add(top_bar, 0, wx.EXPAND)
        outer.Add(wx.StaticLine(p), 0, wx.EXPAND)

        # --- Body: Left Panel (Goal + Board Constraints) | Right Panel (5 KPIs + Visual Tabs + Canvas)
        body = wx.BoxSizer(wx.HORIZONTAL)

        left = self._build_left_panel(p)
        right = self._build_right_panel(p)
        body.Add(left, 0, wx.EXPAND | wx.ALL, 10)
        body.Add(right, 1, wx.EXPAND | wx.TOP | wx.RIGHT | wx.BOTTOM, 10)
        outer.Add(body, 1, wx.EXPAND)

        # --- Bottom Bar: Concise summary (left) | Single Primary Action (right)
        outer.Add(wx.StaticLine(p), 0, wx.EXPAND)
        bot_bar = wx.Panel(p)
        bot_bar.SetBackgroundColour(wx_col(self._pal.panel))
        bb = wx.BoxSizer(wx.HORIZONTAL)

        self.summary_lbl = wx.StaticText(bot_bar, label="Ready.")
        self.summary_lbl.SetForegroundColour(wx_col(self._pal.muted))
        bb.Add(self.summary_lbl, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 12)

        primary_label = "Place on Board" if self._board is not None else "Save .kicad_pcb"
        self.btn_primary = wx.Button(bot_bar, label=primary_label)
        pf = self.btn_primary.GetFont()
        pf.SetWeight(wx.FONTWEIGHT_BOLD)
        self.btn_primary.SetFont(pf)
        self.btn_primary.SetToolTip(
            "Place footprint directly on active KiCad board" if self._board is not None
            else "Save generated geometry as a standalone .kicad_pcb file"
        )
        self.btn_primary.Bind(wx.EVT_BUTTON, self._on_primary_action)
        bb.Add(self.btn_primary, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)

        self.btn_save_lib = wx.Button(bot_bar, label="Save to Library…")
        self.btn_save_lib.SetToolTip("Save the generated inductor as a .kicad_mod footprint in a .pretty library (excluded from BOM)")
        self.btn_save_lib.Bind(wx.EVT_BUTTON, self._on_save_to_library)
        bb.Add(self.btn_save_lib, 0, wx.ALIGN_CENTER_VERTICAL)

        bot_wrap = wx.BoxSizer(wx.VERTICAL)
        bot_wrap.Add(bb, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP | wx.BOTTOM, 8)
        bot_bar.SetSizer(bot_wrap)
        outer.Add(bot_bar, 0, wx.EXPAND)

        p.SetSizer(outer)
        return p

    def _section_box(self, parent: wx.Window, title: str) -> Tuple[wx.Panel, wx.BoxSizer]:
        box = wx.Panel(parent, style=wx.BORDER_SIMPLE)
        box.SetBackgroundColour(wx_col(self._pal.panel))
        s = wx.BoxSizer(wx.VERTICAL)
        lbl = wx.StaticText(box, label=title)
        lf = lbl.GetFont()
        lf.SetWeight(wx.FONTWEIGHT_BOLD)
        lbl.SetFont(lf)
        lbl.SetForegroundColour(wx_col(self._pal.text))
        s.Add(lbl, 0, wx.LEFT | wx.RIGHT | wx.TOP, 7)
        s.Add(wx.StaticLine(box), 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP | wx.BOTTOM, 5)
        box.SetSizer(s)
        return box, s

    def _add_field_row(self, parent: wx.Window, grid: wx.FlexGridSizer, label: str, widget: wx.Window, tip: str = ""):
        lbl = wx.StaticText(parent, label=label)
        lbl.SetForegroundColour(wx_col(self._pal.text))
        if tip:
            lbl.SetToolTip(tip)
        grid.Add(lbl, 0, wx.ALIGN_CENTER_VERTICAL)
        grid.Add(widget, 1, wx.EXPAND)
        return (lbl, widget)

    def _build_left_panel(self, parent: wx.Window) -> wx.Panel:
        left = wx.Panel(parent)
        left.SetBackgroundColour(wx_col(self._pal.bg))
        left.SetMinSize((348, -1))
        ls = wx.BoxSizer(wx.VERTICAL)

        # ---- Section 1: Design Goal
        goal_box, gs = self._section_box(left, "Design Goal")

        # Segmented toggle for Spiral Inductor: Solve Footprint (DEFAULT) | Solve Inductance
        self._goal_toggle_panel = wx.Panel(goal_box)
        self._goal_toggle_panel.SetBackgroundColour(wx_col(self._pal.panel))
        tg = wx.BoxSizer(wx.HORIZONTAL)
        self.btn_solve_fp = wx.ToggleButton(self._goal_toggle_panel, label="Solve Footprint")
        self.btn_solve_ind = wx.ToggleButton(self._goal_toggle_panel, label="Solve Inductance")
        self.btn_solve_fp.SetToolTip("Enter Target L + Max DCR to find the smallest feasible footprint")
        self.btn_solve_ind.SetToolTip("Enter Footprint + Max DCR to maximize inductance inside your area")
        self.btn_solve_fp.SetValue(True)
        self.btn_solve_fp.Bind(wx.EVT_TOGGLEBUTTON, lambda _: self.set_goal_mode("solve_footprint"))
        self.btn_solve_ind.Bind(wx.EVT_TOGGLEBUTTON, lambda _: self.set_goal_mode("solve_inductance"))
        tg.Add(self.btn_solve_fp, 1, wx.EXPAND | wx.RIGHT, 4)
        tg.Add(self.btn_solve_ind, 1, wx.EXPAND)
        self._goal_toggle_panel.SetSizer(tg)
        gs.Add(self._goal_toggle_panel, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 10)

        # Goal fields grid
        gg = wx.FlexGridSizer(0, 2, 4, 10)
        gg.AddGrowableCol(1, 1)

        pal = self._pal
        on_c = lambda _: self._trigger_solve()

        # Shared / dynamic goal fields
        self.fld_target_L = CommitNumberField(
            goal_box, pal, 2.0, "\u00b5H", 0.05, 5000.0, decimals=2,
            tooltip="Target inductance in microhenries (Enter to commit)", on_commit=on_c,
        )
        self.fld_max_dcr = CommitNumberField(
            goal_box, pal, 200.0, "m\u03a9", 1.0, 50000.0, decimals=1,
            tooltip="Maximum allowable DC resistance in milliohms (Enter to commit)", on_commit=on_c,
        )
        self.fld_fp_w = CommitNumberField(
            goal_box, pal, 14.0, "mm", 4.0, 200.0, decimals=2,
            tooltip="Outer copper footprint width in mm (Enter to commit)", on_commit=on_c,
        )
        self.fld_fp_h = CommitNumberField(
            goal_box, pal, 14.0, "mm", 4.0, 200.0, decimals=2,
            tooltip="Outer copper footprint height in mm (Enter to commit)", on_commit=on_c,
        )
        self.fld_fp_d = CommitNumberField(
            goal_box, pal, 14.0, "mm", 4.0, 200.0, decimals=2,
            tooltip="Outer copper footprint diameter in mm (Enter to commit)", on_commit=on_c,
        )
        self.ch_sheet = wx.Choice(goal_box, choices=[lbl for _, lbl in geometries.SHEET_CHOICES])
        self.ch_sheet.SetSelection(0)
        self.ch_sheet.SetToolTip("Optional flexible ferrite sheet backing (boosts inductance and shielding)")
        self.ch_sheet.Bind(wx.EVT_CHOICE, self._on_sheet_choice)

        # Transformer-specific goal fields
        ratio_panel = wx.Panel(goal_box)
        ratio_panel.SetBackgroundColour(wx_col(pal.panel))
        rs = wx.BoxSizer(wx.HORIZONTAL)
        self.fld_np = CommitNumberField(
            ratio_panel, pal, 4, "", 1, 64, as_int=True,
            tooltip="Primary turns ratio integer Np (Enter to commit)", on_commit=on_c,
        )
        self.fld_ns = CommitNumberField(
            ratio_panel, pal, 1, "", 1, 64, as_int=True,
            tooltip="Secondary turns ratio integer Ns (Enter to commit)", on_commit=on_c,
        )
        colon = wx.StaticText(ratio_panel, label=" : ")
        colon.SetForegroundColour(wx_col(pal.text))
        rs.Add(self.fld_np, 1, wx.EXPAND)
        rs.Add(colon, 0, wx.ALIGN_CENTER_VERTICAL)
        rs.Add(self.fld_ns, 1, wx.EXPAND)
        ratio_panel.SetSizer(rs)

        self.fld_target_Lm = CommitNumberField(
            goal_box, pal, 20.0, "\u00b5H", 0.1, 5000.0, decimals=2,
            tooltip="Target primary magnetizing inductance Lm in microhenries (Enter to commit)", on_commit=on_c,
        )
        self.fld_max_pri_dcr = CommitNumberField(
            goal_box, pal, 120.0, "m\u03a9", 1.0, 50000.0, decimals=1,
            tooltip="Maximum allowable primary DC resistance in milliohms (Enter to commit)", on_commit=on_c,
        )
        self.fld_max_sec_dcr = CommitNumberField(
            goal_box, pal, 25.0, "m\u03a9", 0.5, 50000.0, decimals=1,
            tooltip="Maximum allowable secondary DC resistance in milliohms (Enter to commit)", on_commit=on_c,
        )

        # Core & Material & Interleaving choices
        self._core_names = ["Auto"] + list(cores.CORES.keys())
        core_labels = ["Auto (smallest fit)"] + list(cores.CORES.keys())
        self.ch_core = wx.Choice(goal_box, choices=core_labels)
        self.ch_core.SetSelection(0)
        self.ch_core.SetToolTip("Auto selects the smallest standard E / ER / PQ planar core meeting your goal")
        self.ch_core.Bind(wx.EVT_CHOICE, lambda _: self._trigger_solve())

        self._mat_names = list(cores.MATERIALS.keys())
        self.ch_mat = wx.Choice(goal_box, choices=self._mat_names)
        if "3F46" in self._mat_names:
            self.ch_mat.SetSelection(self._mat_names.index("3F46"))
        else:
            self.ch_mat.SetSelection(0)
        self.ch_mat.SetToolTip("MnZn planar ferrite core material")
        self.ch_mat.Bind(wx.EVT_CHOICE, lambda _: self._trigger_solve())

        self.ch_interleave = wx.Choice(goal_box, choices=INTERLEAVING_OPTIONS)
        self.ch_interleave.SetSelection(0)
        self.ch_interleave.SetToolTip("Layer interleaving sequence (Auto compares PSPS vs PPSS)")
        self.ch_interleave.Bind(wx.EVT_CHOICE, lambda _: self._trigger_solve())

        # Register rows for dynamic show/hide
        self._row_target_L = self._add_field_row(goal_box, gg, "Target L", self.fld_target_L)
        self._row_max_dcr = self._add_field_row(goal_box, gg, "Max DCR", self.fld_max_dcr)
        self._row_fp_w = self._add_field_row(goal_box, gg, "Footprint width", self.fld_fp_w)
        self._row_fp_h = self._add_field_row(goal_box, gg, "Footprint height", self.fld_fp_h)
        self._row_fp_d = self._add_field_row(goal_box, gg, "Footprint diameter", self.fld_fp_d)
        self._row_ratio = self._add_field_row(goal_box, gg, "Turns ratio Np:Ns", ratio_panel)
        self._row_target_Lm = self._add_field_row(goal_box, gg, "Target Lm", self.fld_target_Lm)
        self._row_max_pri = self._add_field_row(goal_box, gg, "Max Primary DCR", self.fld_max_pri_dcr)
        self._row_max_sec = self._add_field_row(goal_box, gg, "Max Secondary DCR", self.fld_max_sec_dcr)
        self._row_sheet = self._add_field_row(goal_box, gg, "Ferrite sheet", self.ch_sheet)
        self._row_core = self._add_field_row(goal_box, gg, "Planar core", self.ch_core)
        self._row_mat = self._add_field_row(goal_box, gg, "Ferrite material", self.ch_mat)
        self._row_interleave = self._add_field_row(goal_box, gg, "Interleaving", self.ch_interleave)

        gs.Add(gg, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 7)
        self._goal_box = goal_box
        ls.Add(goal_box, 0, wx.EXPAND | wx.BOTTOM, 7)

        # ---- Section 2: Board Constraints
        brd_box, bs = self._section_box(left, "Board Constraints")

        bg = wx.FlexGridSizer(0, 2, 4, 10)
        bg.AddGrowableCol(1, 1)

        self.ch_stack_n = wx.Choice(brd_box, choices=[f"{n} layers" for n in STACK_N_OPTIONS])
        self.ch_stack_n.SetSelection(STACK_N_OPTIONS.index(self._stack_n))
        self.ch_stack_n.SetToolTip("Total copper layers in your PCB stackup")
        self.ch_stack_n.Bind(wx.EVT_CHOICE, self._on_stack_n_choice)
        self._add_field_row(brd_box, bg, "Board stackup", self.ch_stack_n)

        self.ch_cu_oz = wx.Choice(brd_box, choices=[lbl for lbl, _ in CU_OZ_OPTIONS])
        self.ch_cu_oz.SetSelection(_um_to_oz_index(self._cu_um))
        self.ch_cu_oz.SetToolTip("Copper weight per layer")
        self.ch_cu_oz.Bind(wx.EVT_CHOICE, self._on_cu_oz_choice)
        self._add_field_row(brd_box, bg, "Copper thickness", self.ch_cu_oz)

        self.fld_min_w = CommitNumberField(
            brd_box, pal, self._min_w, "mm", 0.05, 5.0, decimals=3,
            tooltip="Minimum manufacturable trace width in mm (Enter to commit)",
            on_commit=self._on_min_w_commit,
        )
        self._add_field_row(brd_box, bg, "Min trace width", self.fld_min_w)

        self.fld_min_s = CommitNumberField(
            brd_box, pal, self._min_s, "mm", 0.05, 5.0, decimals=3,
            tooltip="Minimum copper-to-copper clearance in mm (Enter to commit)",
            on_commit=self._on_min_s_commit,
        )
        self._add_field_row(brd_box, bg, "Min clearance", self.fld_min_s)

        bs.Add(bg, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 5)

        # Clean 2x4 copper layer checkbox grid
        cu_lbl = wx.StaticText(brd_box, label="Copper layers in play:")
        cu_lbl.SetForegroundColour(wx_col(pal.muted))
        bs.Add(cu_lbl, 0, wx.LEFT | wx.RIGHT | wx.TOP, 5)

        self._layer_grid_panel = wx.Panel(brd_box)
        self._layer_grid_panel.SetBackgroundColour(wx_col(pal.panel))
        self._layer_grid = wx.GridSizer(2, 4, 4, 6)
        self._layer_checks: List[wx.CheckBox] = []
        self._layer_grid_panel.SetSizer(self._layer_grid)
        bs.Add(self._layer_grid_panel, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 6)

        self.layer_summary_lbl = wx.StaticText(brd_box, label="")
        sf = self.layer_summary_lbl.GetFont()
        sf.SetPointSize(max(8, sf.GetPointSize() - 1))
        self.layer_summary_lbl.SetFont(sf)
        self.layer_summary_lbl.SetForegroundColour(wx_col(pal.err_fg))
        self.layer_summary_lbl.Hide()
        bs.Add(self.layer_summary_lbl, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP | wx.BOTTOM, 6)

        self._rebuild_layer_checks()
        ls.Add(brd_box, 0, wx.EXPAND | wx.BOTTOM, 8)

        # Chart-click hint (no manual winding inputs!)
        hint = wx.StaticText(left, label="Tip: Click any point on the Trade-off Chart to load that design.")
        hf = hint.GetFont()
        hf.SetPointSize(max(8, hf.GetPointSize() - 1))
        hint.SetFont(hf)
        hint.SetForegroundColour(wx_col(pal.muted))
        hint.Wrap(336)
        ls.Add(hint, 0, wx.LEFT | wx.RIGHT, 4)

        ls.AddStretchSpacer(1)
        left.SetSizer(ls)
        return left

    def _build_right_panel(self, parent: wx.Window) -> wx.Panel:
        right = wx.Panel(parent)
        right.SetBackgroundColour(wx_col(self._pal.bg))
        rs = wx.BoxSizer(wx.VERTICAL)

        # 5-card KPI spec strip (generous equal widths, zero clipping)
        kpi_row = wx.BoxSizer(wx.HORIZONTAL)
        self.kpi_cards: List[KpiCard] = []
        for i, title in enumerate(("Inductance L", "DCR", "Footprint", "Turns", "Fit / DRC")):
            c = KpiCard(right, self._pal, title, "\u2014")
            self.kpi_cards.append(c)
            kpi_row.Add(c, 1, wx.EXPAND | (wx.RIGHT if i < 4 else 0), 6)
        rs.Add(kpi_row, 0, wx.EXPAND | wx.BOTTOM, 8)

        # Visual tab bar (left) + inline Chart Mode toggle (right)
        tab_bar = wx.BoxSizer(wx.HORIZONTAL)
        self.btn_tab_chart = wx.ToggleButton(right, label="Trade-off Chart")
        self.btn_tab_top = wx.ToggleButton(right, label="Top PCB Layers")
        self.btn_tab_xsec = wx.ToggleButton(right, label="Cross-Section")
        self.btn_tab_chart.SetValue(True)
        self.btn_tab_chart.Bind(wx.EVT_TOGGLEBUTTON, lambda _: self.select_view(VIEW_PARETO))
        self.btn_tab_top.Bind(wx.EVT_TOGGLEBUTTON, lambda _: self.select_view(VIEW_TOP_PCB))
        self.btn_tab_xsec.Bind(wx.EVT_TOGGLEBUTTON, lambda _: self.select_view(VIEW_CROSS_SECTION))
        tab_bar.Add(self.btn_tab_chart, 0, wx.RIGHT, 4)
        tab_bar.Add(self.btn_tab_top, 0, wx.RIGHT, 4)
        tab_bar.Add(self.btn_tab_xsec, 0)

        tab_bar.AddStretchSpacer(1)

        # Inline toggle for Footprint vs DCR / DCR vs L (visible in Solve Footprint & Coreless Transformer)
        self._chart_toggle_panel = wx.Panel(right)
        self._chart_toggle_panel.SetBackgroundColour(wx_col(self._pal.bg))
        ct = wx.BoxSizer(wx.HORIZONTAL)
        self.btn_chart_fp = wx.ToggleButton(self._chart_toggle_panel, label="Footprint vs DCR")
        self.btn_chart_dl = wx.ToggleButton(self._chart_toggle_panel, label="DCR vs L")
        self.btn_chart_fp.SetValue(True)
        self.btn_chart_fp.SetToolTip("Show minimum outer footprint vs DCR at Target L")
        self.btn_chart_dl.SetToolTip("Show DCR vs Inductance trade-off at the solved footprint")
        self.btn_chart_fp.Bind(wx.EVT_TOGGLEBUTTON, lambda _: self.set_chart_mode("footprint_vs_dcr"))
        self.btn_chart_dl.Bind(wx.EVT_TOGGLEBUTTON, lambda _: self.set_chart_mode("dcr_vs_l"))
        ct.Add(self.btn_chart_fp, 0, wx.RIGHT, 4)
        ct.Add(self.btn_chart_dl, 0)
        self._chart_toggle_panel.SetSizer(ct)
        tab_bar.Add(self._chart_toggle_panel, 0, wx.ALIGN_CENTER_VERTICAL)

        rs.Add(tab_bar, 0, wx.EXPAND | wx.BOTTOM, 6)

        # Canvas
        self.canvas = PreviewCanvas(right, self._pal)
        self.canvas.set_view(VIEW_PARETO)
        self.canvas.Bind(wx.EVT_LEFT_UP, self._on_canvas_click)
        rs.Add(self.canvas, 1, wx.EXPAND)

        right.SetSizer(rs)
        return right

    # ------------------------------------------------------------------ Navigation
    def show_step(self, step: str) -> None:
        if step == "start":          # v1 has no component chooser: land on the inductor geometry chooser
            step = "geometry"
        self._step = step
        self._step1_panel.Show(False)
        self._step2_panel.Show(step == "geometry")
        self._designer_panel.Show(step == "designer")
        if step == "geometry":
            self._branch = "inductor"   # v1 exposes the inductor tool only
            if self._branch == "inductor":
                self.step2_title.SetLabel("Choose Inductor Geometry")
                self.step2_sub.SetLabel("Select the inductor topology that best fits your area, shielding, and inductance goals.")
                self._ind_cards_panel.Show(True)
                self._xfmr_cards_panel.Show(False)
            else:
                self.step2_title.SetLabel("Choose Transformer Geometry")
                self.step2_sub.SetLabel("Select planar ferrite core or coreless PCB spiral transformer.")
                self._ind_cards_panel.Show(False)
                self._xfmr_cards_panel.Show(True)
        self.Layout()
        self.Refresh()

    def choose_branch(self, branch: str) -> None:
        self._branch = "inductor"   # transformer branch not exposed in v1
        self.show_step("geometry")

    def choose_geometry(self, geom_key: str) -> None:
        self._geom_key = geom_key
        if geom_key in geometries.GEOMETRY_BY_KEY:
            self._branch = "inductor"
        elif geom_key in geometries.TRANSFORMER_BY_KEY:
            self._branch = "transformer"

        # Sensible defaults per geometry
        if self._geom_key in ("square", "circle"):
            self._goal_mode = "solve_footprint"
            self._chart_mode = "footprint_vs_dcr"
        elif self._geom_key == "core":
            self._chart_mode = "footprint_vs_dcr"
            if self.fld_target_L.value < 5.0:
                self.fld_target_L.set_value(10.0)
        elif self._geom_key == "planar_core":
            self._chart_mode = "footprint_vs_dcr"
        elif self._geom_key == "coreless_spiral":
            self._chart_mode = "footprint_vs_dcr"
            if self.fld_target_Lm.value > 5.0:
                self.fld_target_Lm.set_value(1.0)
            if self.fld_max_pri_dcr.value < 150.0:
                self.fld_max_pri_dcr.set_value(250.0)
            self.fld_np.set_value(2)
            self.fld_ns.set_value(1)

        self._sync_designer_visibility()
        self.show_step("designer")
        self.select_view(VIEW_PARETO)
        self._trigger_solve()

    def set_goal_mode(self, mode: str) -> None:
        self._goal_mode = "solve_inductance" if mode == "solve_inductance" else "solve_footprint"
        self.btn_solve_fp.SetValue(self._goal_mode == "solve_footprint")
        self.btn_solve_ind.SetValue(self._goal_mode == "solve_inductance")
        if self._goal_mode == "solve_inductance":
            self._chart_mode = "dcr_vs_l"
        else:
            self._chart_mode = "footprint_vs_dcr"
        self._sync_designer_visibility()
        self._trigger_solve()

    def set_chart_mode(self, mode: str) -> None:
        self._chart_mode = "dcr_vs_l" if mode == "dcr_vs_l" else "footprint_vs_dcr"
        self.btn_chart_fp.SetValue(self._chart_mode == "footprint_vs_dcr")
        self.btn_chart_dl.SetValue(self._chart_mode == "dcr_vs_l")
        self._push_pareto_to_canvas()

    def select_view(self, view: str) -> None:
        self.canvas.set_view(view)
        self.btn_tab_chart.SetValue(view == VIEW_PARETO)
        self.btn_tab_top.SetValue(view == VIEW_TOP_PCB)
        self.btn_tab_xsec.SetValue(view == VIEW_CROSS_SECTION)
        self._sync_chart_toggle_visibility()

    def _sync_chart_toggle_visibility(self) -> None:
        can_toggle = (
            self.canvas.view == VIEW_PARETO
            and (
                (self._geom_key in ("square", "circle") and self._goal_mode == "solve_footprint")
                or self._geom_key == "coreless_spiral"
            )
        )
        self._chart_toggle_panel.Show(can_toggle)
        self.btn_chart_fp.SetValue(self._chart_mode == "footprint_vs_dcr")
        self.btn_chart_dl.SetValue(self._chart_mode == "dcr_vs_l")
        self.btn_chart_dl.SetLabel("DCR vs Lm" if self._branch == "transformer" else "DCR vs L")
        self._designer_panel.Layout()

    def _show_row(self, row: Tuple[wx.Window, wx.Window], visible: bool) -> None:
        row[0].Show(visible)
        row[1].Show(visible)

    def _sync_designer_visibility(self) -> None:
        k = self._geom_key
        is_spiral = k in ("square", "circle")
        is_fp = self._goal_mode == "solve_footprint"

        # Breadcrumb
        if k in geometries.GEOMETRY_BY_KEY:
            self.breadcrumb_lbl.SetLabel(geometries.GEOMETRY_BY_KEY[k].title)
        else:
            self.breadcrumb_lbl.SetLabel(f"Transformer  \u203a  {geometries.TRANSFORMER_BY_KEY[k].title}")

        self._goal_toggle_panel.Show(is_spiral)
        self.btn_solve_fp.SetValue(is_fp)
        self.btn_solve_ind.SetValue(not is_fp)

        self._show_row(self._row_target_L, (is_spiral and is_fp) or k == "core")
        self._show_row(self._row_max_dcr, is_spiral or k == "core")
        self._show_row(self._row_fp_w, k == "square" and not is_fp)
        self._show_row(self._row_fp_h, k == "square" and not is_fp)
        self._show_row(self._row_fp_d, k == "circle" and not is_fp)
        self._show_row(self._row_sheet, is_spiral or k == "coreless_spiral")

        self._show_row(self._row_ratio, k in ("planar_core", "coreless_spiral"))
        self._show_row(self._row_target_Lm, k in ("planar_core", "coreless_spiral"))
        self._show_row(self._row_max_pri, k in ("planar_core", "coreless_spiral"))
        self._show_row(self._row_max_sec, k == "planar_core")
        self._show_row(self._row_core, k in ("core", "planar_core"))
        self._show_row(self._row_mat, k == "core")
        self._show_row(self._row_interleave, k == "planar_core")

        # Update KPI titles for inductor vs transformer
        if self._branch == "transformer":
            titles = ("Lm / Llk", "Pri / Sec DCR", "Turns Ratio", "Core / Footprint", "Fit / DRC")
        else:
            titles = ("Inductance L", "DCR", "Core & Gap" if k == "core" else "Footprint", "Turns", "Fit / DRC")
        for card, t in zip(self.kpi_cards, titles):
            card.title_lbl.SetLabel(t)

        self._goal_box.Layout()
        self._sync_chart_toggle_visibility()
        self._designer_panel.Layout()

    # ------------------------------------------------------------------ Board Constraints Handlers
    def _rebuild_layer_checks(self) -> None:
        self._layer_grid.Clear(True)
        self._layer_checks = []
        names = geometries.copper_layer_names(self._stack_n)
        sel = set(i for i in self._selected_layers if 0 <= i < self._stack_n)
        if not sel:
            sel = set(range(self._stack_n))
            self._selected_layers = tuple(sorted(sel))
        for i, nm in enumerate(names):
            cb = wx.CheckBox(self._layer_grid_panel, label=nm)
            cb.SetValue(i in sel)
            cb.SetToolTip(f"Include {nm} in winding")
            cb.Bind(wx.EVT_CHECKBOX, self._on_layer_check)
            self._layer_checks.append(cb)
            self._layer_grid.Add(cb, 0, wx.ALIGN_CENTER_VERTICAL)
        self._layer_grid_panel.Layout()
        self._update_layer_summary()

    def _update_layer_summary(self) -> None:
        n_sel = len(self._selected_layers)
        if n_sel == 0:
            self.layer_summary_lbl.SetLabel("\u26a0 Select at least one copper layer")
            self.layer_summary_lbl.Show()
        else:
            self.layer_summary_lbl.SetLabel("")
            self.layer_summary_lbl.Hide()
        self.layer_summary_lbl.GetParent().Layout()

    def _on_layer_check(self, evt) -> None:
        chosen = tuple(i for i, cb in enumerate(self._layer_checks) if cb.GetValue())
        if not chosen:
            # Keep at least 1 layer (or 2 for coreless transformer)
            evt.GetEventObject().SetValue(True)
            return
        self._selected_layers = chosen
        self._update_layer_summary()
        self._trigger_solve()

    def _on_stack_n_choice(self, evt) -> None:
        idx = self.ch_stack_n.GetSelection()
        if 0 <= idx < len(STACK_N_OPTIONS):
            self._stack_n = STACK_N_OPTIONS[idx]
            self._selected_layers = tuple(range(self._stack_n))
            self._rebuild_layer_checks()
            self._designer_panel.Layout()
            self._trigger_solve()

    def _on_cu_oz_choice(self, evt) -> None:
        idx = self.ch_cu_oz.GetSelection()
        if 0 <= idx < len(CU_OZ_OPTIONS):
            self._cu_um = CU_OZ_OPTIONS[idx][1]
            self._trigger_solve()

    def _on_min_w_commit(self, val: float) -> None:
        self._min_w = float(val)
        self._trigger_solve()

    def _on_min_s_commit(self, val: float) -> None:
        self._min_s = float(val)
        self._trigger_solve()

    def _on_sheet_choice(self, evt) -> None:
        idx = self.ch_sheet.GetSelection()
        if 0 <= idx < len(geometries.SHEET_CHOICES):
            self._sheet_mode = geometries.SHEET_CHOICES[idx][0]
            self._trigger_solve()

    def read_from_board(self, auto: bool = False) -> Optional[Dict]:
        if self._board is None:
            if not auto:
                wx.MessageBox(
                    "No active KiCad board detected. Launch this plugin from KiCad PCB Editor to import stackup and clearances.",
                    "Read from Board", wx.OK | wx.ICON_INFORMATION, self,
                )
            return None
        try:
            info = board_setup.read_board_setup(self._board)
        except Exception as exc:
            info = None
            if not auto:
                wx.MessageBox(f"Could not read board setup: {exc}", "Read from Board", wx.OK | wx.ICON_WARNING, self)
        if not info:
            return None
        n = info.get("n_layers") or info.get("copper_layers")
        if n:
            n = int(n)
            # show the board's exact copper layer count (add it to the list if unusual)
            if n not in STACK_N_OPTIONS:
                STACK_N_OPTIONS.append(n)
                STACK_N_OPTIONS.sort()
                self.ch_stack_n.Set([f"{k} layers" for k in STACK_N_OPTIONS])
            self._stack_n = n
            self._selected_layers = tuple(range(n))
            self.ch_stack_n.SetSelection(STACK_N_OPTIONS.index(n))
            self._rebuild_layer_checks()
        cu = info.get("cu_um")
        if cu:
            cu_um = float(sum(cu) / len(cu)) if isinstance(cu, (list, tuple)) else float(cu)
            self._cu_um = cu_um
            labels = [lbl for lbl, _ in CU_OZ_OPTIONS]
            idx = _um_to_oz_index(cu_um)
            if abs(CU_OZ_OPTIONS[idx][1] - cu_um) > 1.0:
                labels = labels + [f"{cu_um / 35.0:.2f} oz"]
                idx = len(labels) - 1
            self.ch_cu_oz.Set(labels)
            self.ch_cu_oz.SetSelection(idx)
        mw = info.get("min_width") or info.get("min_track_mm")
        if mw:
            self._min_w = float(mw)
            self.fld_min_w.set_value(self._min_w)
        cl = info.get("clearance") or info.get("clearance_mm")
        if cl:
            self._min_s = float(cl)
            self.fld_min_s.set_value(self._min_s)
        self._lock_board_constraints(True)
        if self._step == "designer":
            self._trigger_solve()
        return info

    def _lock_board_constraints(self, locked: bool) -> None:
        """Gray out stackup / copper / rule fields when they come from the open board (display only)."""
        self._board_constraints_locked = bool(locked)
        tip = "Read from the open KiCad board (display only)" if locked else ""
        for ctrl in (self.ch_stack_n, self.ch_cu_oz):
            ctrl.Enable(not locked)
            if locked:
                ctrl.SetToolTip(tip)
        for fld in (self.fld_min_w, self.fld_min_s):
            fld.ctrl.Enable(not locked)
            if locked:
                fld.ctrl.SetToolTip(tip)
        # Copper layers in play stay enabled so the user can pick which board layers to wind on.
        for cb in self._layer_checks:
            cb.Enable(True)

    # ------------------------------------------------------------------ Goal-First Solver Dispatch
    def _trigger_solve(self) -> None:
        if self._step != "designer":
            return
        self._solve_seq += 1
        seq = self._solve_seq
        self._solve_done.clear()

        # Snapshot inputs on UI thread
        params = dict(
            geom_key=self._geom_key,
            goal_mode=self._goal_mode,
            sheet_mode=self._sheet_mode,
            stack_n=self._stack_n,
            sel_layers=self._selected_layers,
            cu_um=self._cu_um,
            min_w=self._min_w,
            min_s=self._min_s,
            target_L=self.fld_target_L.value,
            max_dcr=self.fld_max_dcr.value,
            fp_w=self.fld_fp_w.value,
            fp_h=self.fld_fp_h.value,
            fp_d=self.fld_fp_d.value,
            np_t=int(round(self.fld_np.value)),
            ns_t=int(round(self.fld_ns.value)),
            target_Lm=self.fld_target_Lm.value,
            max_pri=self.fld_max_pri_dcr.value,
            max_sec=self.fld_max_sec_dcr.value,
            core_choice=self._core_names[max(0, self.ch_core.GetSelection())],
            mat=self._mat_names[max(0, self.ch_mat.GetSelection())],
            interleave=INTERLEAVING_OPTIONS[max(0, self.ch_interleave.GetSelection())],
            rating=self._rating,
        )

        self.summary_lbl.SetLabel("Solving optimal geometry...")
        self.canvas.set_pareto({"records": [], "status": "Solving optimal geometry..."})

        def worker():
            try:
                res = self._run_solver_sync(params)
                wx.CallAfter(self._on_solve_complete, seq, params, res, None)
            except Exception as exc:
                wx.CallAfter(self._on_solve_complete, seq, params, None, str(exc))

        self._solve_thread = threading.Thread(target=worker, daemon=True)
        self._solve_thread.start()

    def wait_for_solve(self, timeout: float = 30.0) -> None:
        """Wait for background solver and pump pending wx events (for tests and headless captures)."""
        import time
        t0 = time.time()
        while not self._solve_done.is_set() and (time.time() - t0) < timeout:
            wx.YieldIfNeeded()
            time.sleep(0.03)
        wx.YieldIfNeeded()

    @staticmethod
    def _run_solver_sync(p: Dict) -> Dict:
        k = p["geom_key"]
        sel = p["sel_layers"]
        n_stack = p["stack_n"]
        cu_um = p["cu_um"]
        min_w = p["min_w"]
        min_s = p["min_s"]
        rt = p["rating"]

        if k in ("square", "circle"):
            shape = "circle" if k == "circle" else "rect"
            style = "sheet" if p["sheet_mode"] != "none" else "air"
            base = geometry.IndSpec(
                shape=shape, n_layers=len(sel), turns=4, w=max(min_w, 0.3), pitch=max(min_w, 0.3) + min_s,
                ax=3.0, ay=3.0, cu_um=cu_um, clearance=min_s, layers=sel, stack_n=n_stack,
            )
            if p["goal_mode"] == "solve_footprint":
                fw, fh, dl_recs, best = spiral_solver.solve_footprint(
                    base, rt, style, p["sheet_mode"], p["target_L"], p["max_dcr"], shape, min_w,
                )
                fp_recs, fp_front = spiral_solver.footprint_vs_dcr_front(
                    base, rt, style, p["sheet_mode"], p["target_L"], shape, min_w, fw, seed_best=best,
                )
                # Pick the smallest-footprint design on the Footprint-vs-DCR front meeting Max DCR
                fp_front_recs = [fp_recs[i] for i in fp_front]
                ok_fp = [r for r in fp_front_recs if (not p["max_dcr"] or p["max_dcr"] <= 0 or r["R_dc_mohm"] <= p["max_dcr"] + 1e-9)]
                if ok_fp:
                    best = min(ok_fp, key=lambda r: (r["fw"], r["R_dc_mohm"]))
                elif fp_front_recs:
                    best = min(fp_front_recs, key=lambda r: r["R_dc_mohm"])
                elif best is None and dl_recs:
                    best = max(dl_recs, key=lambda r: (r["L_plot_uH"], -r["R_dc_mohm"]))
                # Re-sweep DCR vs L at best's exact footprint so current sits on BOTH Pareto fronts
                if best is not None:
                    dl_recs = spiral_solver.sweep_footprint(base, rt, style, p["sheet_mode"], best["fw"], best["fh"], shape, min_w)
                    if not any(r["N"] == best["N"] and abs(r["w"] - best["w"]) < 1e-3 for r in dl_recs):
                        dl_recs.append(best)
                dl_front_recs = spiral_solver.pareto_front(dl_recs)
                dl_fset = {id(r) for r in dl_front_recs}
                dl_front = [i for i, r in enumerate(dl_recs) if id(r) in dl_fset]
                return dict(best=best, fp_recs=fp_recs, fp_front=fp_front, dl_recs=dl_recs, dl_front=dl_front)
            else:
                fw = p["fp_d"] if k == "circle" else p["fp_w"]
                fh = p["fp_d"] if k == "circle" else p["fp_h"]
                dl_recs = spiral_solver.sweep_footprint(base, rt, style, p["sheet_mode"], fw, fh, shape, min_w)
                dl_front_recs = spiral_solver.pareto_front(dl_recs)
                dl_fset = {id(r) for r in dl_front_recs}
                dl_front = [i for i, r in enumerate(dl_recs) if id(r) in dl_fset]
                best = spiral_solver.best_under_dcr(dl_front_recs, p["max_dcr"]) or (dl_front_recs[0] if dl_front_recs else None)
                return dict(best=best, fp_recs=[], fp_front=[], dl_recs=dl_recs, dl_front=dl_front)

        if k == "core":
            base = geometry.IndSpec(
                shape="rect", n_layers=len(sel), turns=4, w=max(min_w, 0.3), pitch=max(min_w, 0.3) + min_s,
                ax=3.0, ay=3.0, cu_um=cu_um, clearance=min_s, layers=sel, stack_n=n_stack,
            )
            best, recs, front = spiral_solver.solve_core_inductor(
                base, rt, p["target_L"], p["max_dcr"], p["core_choice"], p["mat"], min_w,
            )
            return dict(best=best, fp_recs=recs, fp_front=front, dl_recs=recs, dl_front=front)

        if k == "planar_core":
            base_xf = geometry.XfmrSpec(
                core="E22/6/16", sequence="PSPS", n_p=2, w_p=1.5, pitch_p=1.5 + min_s,
                cu_um=cu_um, clearance=min_s,
            )
            best, recs, front = spiral_solver.solve_planar_transformer(
                base_xf, rt, p["np_t"], p["ns_t"], p["target_Lm"],
                p["max_pri"], p["max_sec"], p["core_choice"], p["interleave"],
                min_w, min_s, cu_um, max(4, len(sel)),
            )
            return dict(best=best, fp_recs=recs, fp_front=front, dl_recs=recs, dl_front=front)

        # Coreless PCB Spiral Transformer
        sel_cl = sel if len(sel) >= 2 else (0, 1)
        base_cl = geometry.CorelessXfmrSpec(
            n_layers=len(sel_cl), turns_p=4, turns_s=2, cu_um=cu_um, clearance=min_s,
            layers=sel_cl, stack_n=max(n_stack, max(sel_cl) + 1),
        )
        best, fp_recs, fp_front, dl_recs, dl_front = spiral_solver.solve_coreless_transformer(
            base_cl, rt, p["np_t"], p["ns_t"], p["target_Lm"], p["max_pri"], p["sheet_mode"], min_w,
        )
        return dict(best=best, fp_recs=fp_recs, fp_front=fp_front, dl_recs=dl_recs, dl_front=dl_front)

    def _on_solve_complete(self, seq: int, params: Dict, res: Optional[Dict], err: Optional[str]) -> None:
        if seq != self._solve_seq:
            return
        self._solve_done.set()
        if err or not res or not res.get("best"):
            self._fp_recs, self._fp_front = [], []
            self._dl_recs, self._dl_front = [], []
            self._layout, self._metrics, self._issues = None, {}, []
            msg = err or "No feasible design meets these constraints — relax DCR, footprint, or clearance."
            self.summary_lbl.SetLabel(msg)
            self.canvas.set_pareto({"records": [], "status": msg})
            for c in self.kpi_cards:
                c.set_value("\u2014")
            return

        self._fp_recs = res["fp_recs"]
        self._fp_front = res["fp_front"]
        self._dl_recs = res["dl_recs"]
        self._dl_front = res["dl_front"]
        self.load_record(res["best"])
        if self._geom_key in ("square", "circle"):
            self._align_chart_to_exact(res["best"])
            self._push_pareto_to_canvas()

    # ------------------------------------------------------------------ Loading & Displaying a Design Record
    def load_record(self, rec: Dict) -> None:
        """Load an exact solved or clicked Pareto-front design into the workspace."""
        k = self._geom_key
        spec = rec["spec"]
        self._active_spec = spec
        rt = rec.get("rating", self._rating)
        if "rating" in rec:
            self._rating = rt

        if k in ("square", "circle"):
            style = "sheet" if self._sheet_mode != "none" else "air"
            lay, res, issues = component.analyze_inductor(spec, rt, style, None, sheet_mode=self._sheet_mode)
            self._layout, self._metrics, self._issues, self._active_op = lay, res, issues, None
            ow, oh = spiral_solver.outer_footprint(spec)
            self._metrics["fw"] = ow
            self._metrics["fh"] = oh
            self._metrics["N_per_layer"] = spec.turns
            self._metrics["w_mm"] = spec.w
        elif k == "core":
            lay, res, issues = component.analyze_inductor(spec, rt, "core", spec.core)
            self._layout, self._metrics, self._issues, self._active_op = lay, res, issues, None
            self._metrics["core_name"] = spec.core
            self._metrics["gap_mm"] = rt.gap_mm
            self._metrics["fw"] = cores.get_core(spec.core).A
            self._metrics["N_per_layer"] = spec.turns
            self._metrics["w_mm"] = spec.w
        elif k == "planar_core":
            lay, res, issues, _, op = component.analyze_transformer(spec, rt)
            self._layout, self._metrics, self._issues, self._active_op = lay, res, issues, op
            self._metrics["core_name"] = spec.core
            self._metrics["gap_mm"] = rt.gap_mm
            self._metrics["fw"] = cores.get_core(spec.core).A
        else:
            lay, res, issues, _ = component.analyze_coreless_transformer(spec, rt, sheet_mode=self._sheet_mode)
            self._layout, self._metrics, self._issues, self._active_op = lay, res, issues, None
            self._metrics["fw"] = res["footprint_mm"]

        self._update_kpis_and_summary()
        self.canvas.set_data(self._branch, self._layout, self._metrics, op=self._active_op)
        self._push_pareto_to_canvas()

    def _align_chart_to_exact(self, best: Dict) -> None:
        """Rescale fast-model chart points so the loaded design's chart point equals its exact L / DCR.

        The dense sweep uses closed-form estimates; the loaded design is evaluated with the exact model,
        so one ratio per axis keeps the current-design marker on the plotted front."""
        if not best or not best.get("analytic"):
            return
        m = self._metrics
        try:
            k_l = float(m.get("L_uH", 0.0)) / float(best["L_plot_uH"])
            k_r = float(m.get("R_dc_mohm", 0.0)) / float(best["R_dc_mohm"])
        except (TypeError, ValueError, ZeroDivisionError, KeyError):
            return
        if not (0.2 < k_l < 5.0 and 0.2 < k_r < 5.0):
            return
        seen = set()
        for rec in list(self._fp_recs) + list(self._dl_recs):
            if id(rec) in seen or not rec.get("analytic") or rec.get("_aligned"):
                continue
            seen.add(id(rec))
            rec["L_plot_uH"] *= k_l
            rec["L_uH"] = rec["L_plot_uH"]
            rec["R_dc_mohm"] *= k_r
            rec["_aligned"] = True

    def _update_kpis_and_summary(self) -> None:
        m = self._metrics
        pal = self._pal
        k = self._geom_key
        n_iss = len(self._issues)
        fit_val = "0 issues \u2713" if n_iss == 0 else f"{n_iss} issue(s)"
        fit_fg = pal.ok_fg if n_iss == 0 else pal.err_fg
        fit_bg = pal.ok_bg if n_iss == 0 else pal.err_bg

        if self._branch == "inductor":
            L_uH = float(m.get("L_uH", 0.0))
            dcr = float(m.get("R_dc_mohm", 0.0))
            n_tot = int(m.get("N_total", 0))
            n_pl = int(m.get("N_per_layer", 0))
            w_mm = float(m.get("w_mm", 0.0))
            _set_card(self.kpi_cards[0], pal, f"{L_uH:.2f} \u00b5H", "Inductance")
            dcr_ok = (self.fld_max_dcr.value <= 0) or (dcr <= self.fld_max_dcr.value * 1.001)
            _set_card(
                self.kpi_cards[1], pal, f"{dcr:.1f} m\u03a9", "DC winding resistance",
                fg=(pal.ok_fg if dcr_ok else pal.warn_fg),
                bg=(pal.ok_bg if dcr_ok else pal.warn_bg),
            )
            if k == "core":
                cn = m.get("core_name", "")
                gm = float(m.get("gap_mm", 0.0))
                _set_card(self.kpi_cards[2], pal, f"{cn} ({gm:.2f} mm)", "Selected planar core and centre-leg air gap")
                self.summary_lbl.SetLabel(
                    f"{cn} \u00b7 gap {gm:.2f} mm \u00b7 {n_pl} turns/L \u00d7 {len(self._selected_layers)}L \u00b7 w={w_mm:.2f} mm \u00b7 L={L_uH:.2f} \u00b5H \u00b7 DCR={dcr:.1f} m\u03a9"
                )
            elif k == "circle":
                fw = float(m.get("fw", 0.0))
                _set_card(self.kpi_cards[2], pal, f"\u00d8 {fw:.1f} mm", "Outer copper diameter")
                self.summary_lbl.SetLabel(
                    f"Circular Spiral \u00b7 \u00d8{fw:.1f} mm \u00b7 {n_pl} turns/L \u00d7 {len(self._selected_layers)}L \u00b7 w={w_mm:.2f} mm \u00b7 L={L_uH:.2f} \u00b5H \u00b7 DCR={dcr:.1f} m\u03a9"
                )
            else:
                fw, fh = float(m.get("fw", 0.0)), float(m.get("fh", 0.0))
                _set_card(self.kpi_cards[2], pal, f"{fw:.1f} \u00d7 {fh:.1f} mm", "Outer copper footprint")
                self.summary_lbl.SetLabel(
                    f"Rectangular Spiral \u00b7 {fw:.1f}\u00d7{fh:.1f} mm \u00b7 {n_pl} turns/L \u00d7 {len(self._selected_layers)}L \u00b7 w={w_mm:.2f} mm \u00b7 L={L_uH:.2f} \u00b5H \u00b7 DCR={dcr:.1f} m\u03a9"
                )
            _set_card(self.kpi_cards[3], pal, f"{n_tot} ({n_pl}/L)", "Total turns and turns per copper layer")
            _set_card(self.kpi_cards[4], pal, fit_val, "Geometry and clearance check", fg=fit_fg, bg=fit_bg)
        else:
            Lm = float(m.get("L_mag_uH", m.get("Lm_uH", 0.0)))
            Llk_nH = float(m.get("L_leak_nH", m.get("Llk_uH", 0.0) * 1e3))
            pri_dcr = float(m.get("R_dc_mohm", {}).get("P", 0.0))
            sec_dcr = float(m.get("R_dc_mohm", {}).get("S", 0.0))
            Np, Ns = int(m.get("Np", 0)), int(m.get("Ns", 0))
            _set_card(self.kpi_cards[0], pal, f"{Lm:.1f} \u00b5H / {Llk_nH:.0f} nH", "Magnetizing inductance / Leakage inductance")
            _set_card(self.kpi_cards[1], pal, f"{pri_dcr:.1f} / {sec_dcr:.1f} m\u03a9", "Primary / Secondary DC resistance")
            _set_card(self.kpi_cards[2], pal, f"{Np} : {Ns}", "Primary : Secondary turns ratio")
            if k == "planar_core":
                cn = m.get("core_name", "")
                gm = float(m.get("gap_mm", 0.0))
                seq = m.get("sequence", "")
                _set_card(self.kpi_cards[3], pal, f"{cn} ({seq})", f"Planar core, interleaving {seq}, gap {gm:.2f} mm")
                self.summary_lbl.SetLabel(
                    f"{cn} ({seq}) \u00b7 gap {gm:.2f} mm \u00b7 {Np}:{Ns} \u00b7 Lm={Lm:.1f} \u00b5H \u00b7 Pri={pri_dcr:.1f} m\u03a9, Sec={sec_dcr:.1f} m\u03a9"
                )
            else:
                fw = float(m.get("fw", 0.0))
                kc = float(m.get("k_coupling", 0.9))
                _set_card(self.kpi_cards[3], pal, f"{fw:.1f} \u00d7 {fw:.1f} mm", f"Coreless footprint (coupling k = {kc:.2f})")
                self.summary_lbl.SetLabel(
                    f"Coreless Spiral \u00b7 {fw:.1f}\u00d7{fw:.1f} mm \u00b7 {Np}:{Ns} \u00b7 k={kc:.2f} \u00b7 Lm={Lm:.2f} \u00b5H \u00b7 Pri={pri_dcr:.1f} m\u03a9"
                )
            _set_card(self.kpi_cards[4], pal, fit_val, "Geometry and clearance check", fg=fit_fg, bg=fit_bg)

    def _push_pareto_to_canvas(self) -> None:
        k = self._geom_key
        m = self._metrics
        use_fp = (self._chart_mode == "footprint_vs_dcr") and bool(self._fp_recs)

        if use_fp:
            recs, front = self._fp_recs, self._fp_front
            if k == "circle":
                y_lbl, title = "Outer \u00d8 (mm)", f"Footprint vs DCR at {self.fld_target_L.value:.2g} \u00b5H"
            elif k == "square":
                y_lbl, title = "Footprint (mm)", f"Footprint vs DCR at {self.fld_target_L.value:.2g} \u00b5H"
            elif k == "core":
                y_lbl, title = "Core Length (mm)", f"Core Size vs DCR at {self.fld_target_L.value:.2g} \u00b5H"
            elif k == "planar_core":
                y_lbl, title = "Core Length (mm)", f"Core Size vs Primary DCR at {self.fld_target_Lm.value:.2g} \u00b5H"
            else:
                y_lbl, title = "Footprint (mm)", f"Footprint vs Primary DCR at {self.fld_target_Lm.value:.2g} \u00b5H"

            dcr_cur = float(m.get("R_dc_mohm", {}).get("P", 0.0) if self._branch == "transformer" else m.get("R_dc_mohm", 0.0))
            fw_cur = float(m.get("fw", 0.0))
            max_dcr = self.fld_max_pri_dcr.value if self._branch == "transformer" else self.fld_max_dcr.value
            self.canvas.set_pareto({
                "chart_mode": "footprint_vs_dcr",
                "records": recs,
                "front": front,
                "current": (dcr_cur, fw_cur),
                "x_key": "R_dc_mohm",
                "y_key": "fw",
                "x_label": "Primary DCR (m\u03a9)" if self._branch == "transformer" else "DCR (m\u03a9)",
                "y_label": y_lbl,
                "title": title,
                "max_dcr": max_dcr,
            })
        else:
            recs, front = self._dl_recs, self._dl_front
            L_cur = float(m.get("L_mag_uH", m.get("Lm_uH", 0.0)) if self._branch == "transformer" else m.get("L_uH", 0.0))
            dcr_cur = float(m.get("R_dc_mohm", {}).get("P", 0.0) if self._branch == "transformer" else m.get("R_dc_mohm", 0.0))
            fw_cur = float(m.get("fw", 0.0))
            max_dcr = self.fld_max_pri_dcr.value if self._branch == "transformer" else self.fld_max_dcr.value
            target_l = (
                self.fld_target_Lm.value if self._branch == "transformer"
                else (self.fld_target_L.value if self._goal_mode == "solve_footprint" else None)
            )
            title = (
                f"DCR vs Lm at {fw_cur:.1f} mm" if self._branch == "transformer"
                else f"DCR vs L at {fw_cur:.1f} mm"
            )
            self.canvas.set_pareto({
                "chart_mode": "dcr_vs_l",
                "records": recs,
                "front": front,
                "current": (L_cur, dcr_cur),
                "x_key": "L_plot_uH",
                "y_key": "R_dc_mohm",
                "x_label": "Magnetizing Inductance Lm (\u00b5H)" if self._branch == "transformer" else "Inductance L (\u00b5H)",
                "y_label": "Primary DCR (m\u03a9)" if self._branch == "transformer" else "DCR (m\u03a9)",
                "title": title,
                "max_dcr": max_dcr,
                "target_l": target_l,
            })

    def _on_canvas_click(self, evt: wx.MouseEvent) -> None:
        if self.canvas.view == VIEW_PARETO:
            idx = self.canvas.pareto_hit(evt.GetX(), evt.GetY())
            if idx is not None:
                recs = self._fp_recs if (self._chart_mode == "footprint_vs_dcr" and self._fp_recs) else self._dl_recs
                if 0 <= idx < len(recs):
                    self._selected_rec_idx = idx
                    self.load_record(recs[idx])
                    return
        evt.Skip()

    # ------------------------------------------------------------------ Loss Report Window
    def _analyze_for_loss_report(self, f_Hz: float, i_rms: float, i_pk: float, t_amb: float):
        if self._active_spec is None:
            return None, {}, self._branch
        rt = dataclasses.replace(self._rating, f_Hz=f_Hz, I_rms=i_rms, T_cu=min(150.0, t_amb + 40.0))
        k = self._geom_key
        if k in ("square", "circle"):
            style = "sheet" if self._sheet_mode != "none" else "air"
            lay, res, _ = component.analyze_inductor(self._active_spec, rt, style, None, sheet_mode=self._sheet_mode)
            return lay, res, "inductor"
        if k == "core":
            lay, res, _ = component.analyze_inductor(self._active_spec, rt, "core", self._active_spec.core)
            return lay, res, "inductor"
        if k == "planar_core":
            lay, res, _, _, _ = component.analyze_transformer(self._active_spec, rt)
            return lay, res, "transformer"
        lay, res, _, _ = component.analyze_coreless_transformer(self._active_spec, rt, sheet_mode=self._sheet_mode)
        return lay, res, "transformer"

    def open_loss_report(self) -> LossReportDialog:
        dlg = LossReportDialog(self, self._pal)
        return dlg

    def _on_open_loss_report(self, evt) -> None:
        dlg = self.open_loss_report()
        dlg.ShowModal()
        dlg.Destroy()

    # ------------------------------------------------------------------ Primary Action (Place on Board / Save)
    def export_kicad_pcb(self, path: str) -> None:
        if self._layout is None:
            raise RuntimeError("No solved layout to export")
        kicad_gen.write_kicad_pcb(
            self._layout, path, board_margin=2.5, clearance=self._min_s, edge_clearance=0.3,
        )

    def _on_primary_action(self, evt) -> None:
        if self._layout is None:
            wx.MessageBox("No valid design to place or save yet.", "Planar Inductor Designer", wx.OK | wx.ICON_WARNING, self)
            return
        if self._board is not None:
            try:
                fp = kicad_gen.place_footprint_on_board(self._board, self._layout, self.suggested_footprint_name())
                self._board.SetModified() if hasattr(self._board, "SetModified") else None
                self.summary_lbl.SetLabel(
                    f"Placed footprint {fp.GetReference()} on board ({fp.GetValue()}), excluded from BOM."
                )
            except Exception as exc:
                wx.MessageBox(f"Failed to place on board: {exc}", "Place on Board", wx.OK | wx.ICON_ERROR, self)
            return
        self._save_pcb_dialog()

    def suggested_footprint_name(self) -> str:
        """Descriptive library name, e.g. L_RectSpiral_2uH_8L."""
        kind = {"square": "RectSpiral", "circle": "CircSpiral", "core": "PlanarCore"}.get(self._geom_key, "Inductor")
        L = float(self._metrics.get("L_uH", 0.0) or 0.0)
        l_txt = ("%.3g" % L).replace(".", "p")
        n_l = len(self._selected_layers)
        core = self._metrics.get("core_name")
        extra = f"_{str(core).replace('/', '-')}" if (self._geom_key == "core" and core) else ""
        return f"L_{kind}{extra}_{l_txt}uH_{n_l}L"

    def save_to_library(self, lib_dir: str, name: Optional[str] = None) -> str:
        """Write the current design as <lib_dir>/<name>.kicad_mod (excluded from BOM). Returns the path."""
        if self._layout is None:
            raise RuntimeError("No solved layout to save")
        name = name or self.suggested_footprint_name()
        if name.endswith(".kicad_mod"):
            name = name[: -len(".kicad_mod")]
        value = "%s %.3g uH" % ({"square": "Rectangular spiral", "circle": "Circular spiral",
                                  "core": "Gapped planar core"}.get(self._geom_key, "Planar inductor"),
                                 float(self._metrics.get("L_uH", 0.0) or 0.0))
        return kicad_gen.save_footprint_to_library(self._layout, lib_dir, name, value=value)

    def _on_save_to_library(self, evt) -> None:
        if self._layout is None:
            wx.MessageBox("No valid design to save yet.", "Save to Library", wx.OK | wx.ICON_WARNING, self)
            return
        with wx.DirDialog(self, "Choose a KiCad footprint library folder (.pretty)",
                          style=wx.DD_DEFAULT_STYLE) as dd:
            if dd.ShowModal() != wx.ID_OK:
                return
            lib_dir = dd.GetPath()
        default_name = self.suggested_footprint_name()
        with wx.TextEntryDialog(self, "Footprint name:", "Save to Library", default_name) as td:
            if td.ShowModal() != wx.ID_OK:
                return
            name = td.GetValue().strip() or default_name
        try:
            path = self.save_to_library(lib_dir, name)
            self.summary_lbl.SetLabel(f"Saved footprint to library: {path}")
            wx.MessageBox(f"Saved footprint (excluded from BOM):\n{path}", "Save to Library",
                          wx.OK | wx.ICON_INFORMATION, self)
        except Exception as exc:
            wx.MessageBox(f"Could not save footprint: {exc}", "Save to Library", wx.OK | wx.ICON_ERROR, self)

    def _save_pcb_dialog(self) -> None:
        with wx.FileDialog(
            self, "Save KiCad PCB", wildcard="KiCad PCB (*.kicad_pcb)|*.kicad_pcb",
            defaultFile=f"planar_{self._geom_key}.kicad_pcb",
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT,
        ) as fd:
            if fd.ShowModal() == wx.ID_OK:
                path = fd.GetPath()
                self.export_kicad_pcb(path)
                self.summary_lbl.SetLabel(f"Saved {os.path.basename(path)}")

    def _on_help(self, evt) -> None:
        msg = (
            "Planar Inductor Designer \u2014 Quick Guide\n\n"
            "1. Choose your inductor geometry.\n"
            "2. Enter your Design Goal and Board Constraints (press Enter to commit numeric fields, Esc to revert).\n"
            "3. Click any point on the blue Pareto front in the Trade-off Chart to load that design.\n"
            "4. Open Loss Report... to evaluate AC resistance, Q, Bpk, core loss, and temperature rise.\n"
            "5. Click Place on Board (inside KiCad) or Save .kicad_pcb (standalone)."
        )
        wx.MessageBox(msg, "Planar Inductor Designer Help", wx.OK | wx.ICON_INFORMATION, self)


def launch_dialog(board=None, parent=None) -> PlanarMagneticsFrame:
    frame = PlanarMagneticsFrame(parent=parent, board=board)
    frame.Show()
    return frame


def main() -> int:
    app = wx.App(False)
    frame = launch_dialog()
    app.SetTopWindow(frame)
    app.MainLoop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
