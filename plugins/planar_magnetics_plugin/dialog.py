"""wxPython KiCad Action Plugin window for Planar Magnetics PCB Design Tool.

Implements every UI guideline from kicad-current-density/docs/ui_study.md:
- Enter-to-commit numeric fields (commit & advance in reading order; invalid highlights red without discarding text)
- System / KiCad theme colours via wx.SystemSettings + apply_contrast (WCAG >= 4.5:1)
- Consistent units inside every label, strict FlexGridSizer alignment, concise unit-bearing tooltips
- Undo / Redo (Ctrl+Z / Ctrl+Y), F5 Analyze, Shortcuts dialog
- Right-click context menus opened at evt.GetPosition() on stackup layers & Pareto finalists
- Three labelled export button groups reading one unified ViewState
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import wx

from .controller import FIELD_SPEC_MAP, FIELD_SPECS, PluginController
from .theme import apply_contrast, palette_from_wx


SHORTCUTS_TEXT = (
    "Keyboard & Mouse Shortcuts:\n\n"
    "  Enter          Commit numeric field and move to next field\n"
    "  Tab / Shift+Tab  Move focus forward / backward\n"
    "  F5             Run physics analysis on current design\n"
    "  Ctrl+Z         Undo last parameter or stackup edit\n"
    "  Ctrl+Y         Redo edit\n"
    "  Esc            Close dialog\n"
    "  Right-click    Context menu on Stackup layers or Pareto finalists\n"
)


# Layout constants (UI audit, Dec 23 2026).
_PARAM_ROW_MAX_H = 34   # natural GTK entry height
_PARAM_ROW_MIN_H = 24   # smallest entry height that still shows the digits unclipped
_LEFT_HINT_WRAP = 360
_READOUT_HEIGHT = 220
_READOUT_MIN_HEIGHT = 215


class PlanarMagneticsFrame(wx.Frame):
    """Main interactive design, Pareto triage, and export window for planar_engine."""

    def __init__(
        self,
        parent: Optional[wx.Window] = None,
        controller: Optional[PluginController] = None,
        board: Any = None,
    ) -> None:
        super().__init__(
            parent,
            title="Planar Magnetics PCB Designer (100 kHz - 10 MHz)",
            size=(1120, 740),
            style=wx.DEFAULT_FRAME_STYLE,
        )
        self.SetMinSize((1024, 660))
        self.board = board
        self.ctrl = controller if controller is not None else PluginController()
        self.pal = palette_from_wx()

        try:
            cat = self.ctrl.load_catalog()
            self._cores = cat.get("cores", ["E32/6/20"])
            self._materials = cat.get("materials", ["3F46"])
        except Exception:
            self._cores = ["E18/4/10", "E22/6/16", "E32/6/20", "E38/8/25", "EQ25/6", "EPC9149_CELL"]
            self._materials = ["3F46", "3F36", "ML91S", "N49", "PC200", "FAIRRITE67"]

        self._num_ctrls: Dict[str, wx.TextCtrl] = {}
        self._num_labels: Dict[str, wx.StaticText] = {}
        self._pareto_tips: List[str] = []
        self._PARAM_VGAP = 5
        self._READOUT_HEIGHT = _READOUT_HEIGHT
        self._READOUT_MIN_HEIGHT = _READOUT_MIN_HEIGHT
        self._LEFT_HINT_WRAP = _LEFT_HINT_WRAP
        self._fitting_params = False
        self._build_ui()
        self._bind_shortcuts()
        self._sync_from_state()
        self._apply_theme()

    # ------------------------------------------------------------------ UI construction
    def _build_ui(self) -> None:
        panel = wx.Panel(self)
        self._root_panel = panel
        root_sizer = wx.BoxSizer(wx.VERTICAL)

        body_sizer = wx.BoxSizer(wx.HORIZONTAL)

        # ---- Left column: Design parameters + Stackup editor + Analyze/Undo bar ----
        left_sizer = wx.BoxSizer(wx.VERTICAL)

        # Topology & core/material selectors
        topo_box = wx.StaticBox(panel, label="Topology & Core")
        topo_sizer = wx.StaticBoxSizer(topo_box, wx.VERTICAL)
        topo_grid = wx.FlexGridSizer(cols=2, hgap=8, vgap=6)
        topo_grid.AddGrowableCol(1, 1)

        topo_grid.Add(wx.StaticText(topo_box, label="Design name"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.txt_name = wx.TextCtrl(topo_box, style=wx.TE_PROCESS_ENTER)
        self.txt_name.SetToolTip("Component name used for KiCad footprints, SPICE subcircuits, and exports.")
        self.txt_name.Bind(wx.EVT_TEXT_ENTER, lambda _e: self.ctrl.set_choice("name", self.txt_name.GetValue().strip() or "PlanarDesign"))
        self.txt_name.Bind(wx.EVT_KILL_FOCUS, self._on_name_blur)
        topo_grid.Add(self.txt_name, 1, wx.EXPAND)

        topo_grid.Add(wx.StaticText(topo_box, label="Topology"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.ch_topo = wx.Choice(topo_box, choices=["transformer", "spiral"])
        self.ch_topo.SetToolTip("Choose interleaved planar transformer or multi-layer air-core spiral inductor.")
        self.ch_topo.Bind(wx.EVT_CHOICE, self._on_topology_changed)
        topo_grid.Add(self.ch_topo, 1, wx.EXPAND)

        topo_grid.Add(wx.StaticText(topo_box, label="Planar core"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.ch_core = wx.Choice(topo_box, choices=self._cores)
        self.ch_core.SetToolTip("Published IEC / Ferroxcube / TDK / EPC planar core geometry.")
        self.ch_core.Bind(wx.EVT_CHOICE, lambda _e: self._on_choice("core", self.ch_core.GetStringSelection()))
        topo_grid.Add(self.ch_core, 1, wx.EXPAND)

        topo_grid.Add(wx.StaticText(topo_box, label="Core material"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.ch_mat = wx.Choice(topo_box, choices=self._materials)
        self.ch_mat.SetToolTip("HF ferrite material with datasheet-verified Steinmetz / iGSE parameters.")
        self.ch_mat.Bind(wx.EVT_CHOICE, lambda _e: self._on_choice("material", self.ch_mat.GetStringSelection()))
        topo_grid.Add(self.ch_mat, 1, wx.EXPAND)

        topo_grid.Add(wx.StaticText(topo_box, label="Waveform"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.ch_wave = wx.Choice(topo_box, choices=["triangular", "sinusoidal", "trapezoidal"])
        self.ch_wave.SetToolTip("Flux excitation waveform for iGSE core loss calculation.")
        self.ch_wave.Bind(wx.EVT_CHOICE, lambda _e: self._on_choice("waveform", self.ch_wave.GetStringSelection()))
        topo_grid.Add(self.ch_wave, 1, wx.EXPAND)

        topo_grid.Add(wx.StaticText(topo_box, label="Spiral shape"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.ch_shape = wx.Choice(topo_box, choices=["rectangular", "octagonal", "circular"])
        self.ch_shape.SetToolTip("Planar spiral winding geometry (used when Topology = spiral).")
        self.ch_shape.Bind(wx.EVT_CHOICE, lambda _e: self._on_choice("shape", self.ch_shape.GetStringSelection()))
        topo_grid.Add(self.ch_shape, 1, wx.EXPAND)

        topo_sizer.Add(topo_grid, 0, wx.EXPAND | wx.ALL, 6)
        left_sizer.Add(topo_sizer, 0, wx.EXPAND | wx.BOTTOM, 6)

        # Notebook tabs for numeric parameters & winding stackup
        self.nb_left = wx.Notebook(panel)
        self.tab_params = wx.ScrolledWindow(self.nb_left, style=wx.VSCROLL)
        self.tab_params.SetScrollRate(0, 16)
        param_sizer = wx.BoxSizer(wx.VERTICAL)
        param_grid = wx.FlexGridSizer(cols=2, hgap=8, vgap=self._PARAM_VGAP)
        param_grid.AddGrowableCol(1, 1)

        for spec in FIELD_SPECS:
            lbl = wx.StaticText(self.tab_params, label=spec.label)
            lbl.SetToolTip(spec.tooltip)
            ctrl = wx.TextCtrl(self.tab_params, style=wx.TE_PROCESS_ENTER | wx.TE_RIGHT)
            ctrl.SetName(spec.key)
            ctrl.SetToolTip(spec.tooltip)
            ctrl.Bind(wx.EVT_TEXT_ENTER, lambda evt, k=spec.key: self._on_field_enter(k))
            ctrl.Bind(wx.EVT_KILL_FOCUS, lambda evt, k=spec.key: self._on_field_blur(evt, k))
            self._num_ctrls[spec.key] = ctrl
            self._num_labels[spec.key] = lbl
            param_grid.Add(lbl, 0, wx.ALIGN_CENTER_VERTICAL)
            param_grid.Add(ctrl, 1, wx.EXPAND)

        param_sizer.Add(param_grid, 1, wx.EXPAND | wx.ALL, 8)
        self.tab_params.SetSizer(param_sizer)
        self.tab_params.Bind(wx.EVT_SIZE, self._on_params_size)
        self.nb_left.AddPage(self.tab_params, "Parameters")

        # Stackup tab (with right-click context menu)
        self.tab_stack = wx.Panel(self.nb_left)
        st_sizer = wx.BoxSizer(wx.VERTICAL)
        st_hint = wx.StaticText(
            self.tab_stack,
            label="Interleaving stackup (right-click a layer to flip P↔S, insert, move, or remove):",
        )
        st_hint.SetToolTip("Stackup order from top copper layer (L1) downward.")
        # Wrap the hint so it does not force the left column to ~483 px; the freed width
        # goes to the Pareto table, whose Design column was truncated at minimum size.
        st_hint.Wrap(self._LEFT_HINT_WRAP)
        st_sizer.Add(st_hint, 0, wx.ALL, 6)
        self.lst_stackup = wx.ListCtrl(self.tab_stack, style=wx.LC_REPORT | wx.LC_SINGLE_SEL)
        self.lst_stackup.InsertColumn(0, "Layer", width=70)
        self.lst_stackup.InsertColumn(1, "Role", width=110)
        self.lst_stackup.InsertColumn(2, "Turns [#]", format=wx.LIST_FORMAT_RIGHT, width=90)
        self.lst_stackup.SetToolTip("Right-click a row to flip P↔S, insert a layer, reorder, or remove.")
        self.lst_stackup.Bind(wx.EVT_CONTEXT_MENU, self._on_stackup_context_menu)
        self.lst_stackup.Bind(wx.EVT_RIGHT_DOWN, self._on_stackup_right_down)
        st_sizer.Add(self.lst_stackup, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 6)
        self.lst_stackup.Bind(wx.EVT_SIZE, lambda e: (self._fit_stackup_columns(), e.Skip()))
        self.st_spiral_note = wx.StaticText(
            self.tab_stack,
            label="Spiral inductor: series-connected layers are set by 'PCB layers [#]' on the Parameters tab. "
                  "The P/S interleaving stackup applies to transformers only.",
        )
        self.st_spiral_note.Wrap(420)
        self.st_spiral_note.SetToolTip("Switch Topology to transformer to edit an interleaving stackup.")
        st_sizer.Add(self.st_spiral_note, 0, wx.ALL, 6)
        self.st_spiral_note.Hide()
        self.st_hint = st_hint
        self.tab_stack.SetSizer(st_sizer)
        self.nb_left.AddPage(self.tab_stack, "Winding Stackup")

        left_sizer.Add(self.nb_left, 1, wx.EXPAND | wx.BOTTOM, 6)

        # Action row: its own fixed-height sizer row BELOW the notebook, never overlapping it.
        self._left_sizer = left_sizer
# Action row: Analyze (prominent), Undo, Redo, Shortcuts
        act_row = wx.BoxSizer(wx.HORIZONTAL)
        self.btn_analyze = wx.Button(panel, label="Analyze (F5)")
        self.btn_analyze.SetToolTip("Run planar_engine physics analysis on the active design (Shortcut: F5).")
        self.btn_analyze.Bind(wx.EVT_BUTTON, lambda _e: self.on_analyze())
        act_row.Add(self.btn_analyze, 2, wx.EXPAND | wx.RIGHT, 6)

        self.btn_undo = wx.Button(panel, label="Undo")
        self.btn_undo.SetToolTip("Undo last parameter or stackup edit (Shortcut: Ctrl+Z).")
        self.btn_undo.Bind(wx.EVT_BUTTON, lambda _e: self._on_undo())
        act_row.Add(self.btn_undo, 1, wx.EXPAND | wx.RIGHT, 4)

        self.btn_redo = wx.Button(panel, label="Redo")
        self.btn_redo.SetToolTip("Redo undone edit (Shortcut: Ctrl+Y).")
        self.btn_redo.Bind(wx.EVT_BUTTON, lambda _e: self._on_redo())
        act_row.Add(self.btn_redo, 1, wx.EXPAND | wx.RIGHT, 4)

        self.btn_shortcuts = wx.Button(panel, label="Shortcuts")
        self.btn_shortcuts.SetToolTip("Show keyboard and mouse shortcuts.")
        self.btn_shortcuts.Bind(wx.EVT_BUTTON, self._on_shortcuts)
        act_row.Add(self.btn_shortcuts, 1, wx.EXPAND)

        left_sizer.Add(act_row, 0, wx.EXPAND)
        body_sizer.Add(left_sizer, 4, wx.EXPAND | wx.ALL, 8)

        # ---- Right column: Live readout + Pareto Finalist Browser + Grouped Exports ----
        right_sizer = wx.BoxSizer(wx.VERTICAL)

        res_box = wx.StaticBox(panel, label="Live Electrical, Magnetic & EMI Readout")
        res_sizer = wx.StaticBoxSizer(res_box, wx.VERTICAL)
        # Tall enough that the via-audit verdict, error/warning messages and their Fix:
        # lines are visible below the electrical results without scrolling.
        self.txt_report = wx.TextCtrl(
            res_box,
            style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_WORDWRAP,
            size=(-1, self._READOUT_HEIGHT),
        )
        self.txt_report.SetMinSize((-1, self._READOUT_MIN_HEIGHT))
        font = wx.Font(wx.FontInfo(9).Family(wx.FONTFAMILY_TELETYPE))
        self.txt_report.SetFont(font)
        self.txt_report.SetToolTip("Read-only physics readout for the active design. Right-click to copy.")
        self.txt_report.Bind(wx.EVT_RIGHT_DOWN, self._on_report_right_down)
        res_sizer.Add(self.txt_report, 1, wx.EXPAND | wx.ALL, 4)
        right_sizer.Add(res_sizer, 0, wx.EXPAND | wx.BOTTOM, 6)

        # Pareto finalist browser
        par_box = wx.StaticBox(panel, label="1-10 MHz Pareto Finalist Browser (right-click a row)")
        par_sizer = wx.StaticBoxSizer(par_box, wx.VERTICAL)
        par_bar = wx.BoxSizer(wx.HORIZONTAL)
        self.btn_sweep = wx.Button(par_box, label="Run Pareto Sweep")
        self.btn_sweep.SetToolTip("Sweep cores, materials, and frequencies for the active topology and extract the Pareto front.")
        self.btn_sweep.Bind(wx.EVT_BUTTON, lambda _e: self.on_run_pareto())
        par_bar.Add(self.btn_sweep, 0, wx.RIGHT, 6)

        self.btn_load_fin = wx.Button(par_box, label="Load Selected Finalist")
        self.btn_load_fin.SetToolTip("Load the highlighted Pareto finalist into the editor.")
        self.btn_load_fin.Bind(wx.EVT_BUTTON, lambda _e: self._load_selected_finalist())
        par_bar.Add(self.btn_load_fin, 0)
        par_sizer.Add(par_bar, 0, wx.EXPAND | wx.ALL, 4)

        self.lst_pareto = wx.ListCtrl(par_box, style=wx.LC_REPORT | wx.LC_SINGLE_SEL)
        for idx, (col, fmt) in enumerate([
            ("Role", wx.LIST_FORMAT_LEFT),
            ("Design", wx.LIST_FORMAT_LEFT),
            ("f [MHz]", wx.LIST_FORMAT_RIGHT),
            ("Area [mm²]", wx.LIST_FORMAT_RIGHT),
            ("P [W]", wx.LIST_FORMAT_RIGHT),
            ("L [µH]", wx.LIST_FORMAT_RIGHT),
            ("SRF [MHz]", wx.LIST_FORMAT_RIGHT),
        ]):
            self.lst_pareto.InsertColumn(idx, col, format=fmt, width=wx.LIST_AUTOSIZE_USEHEADER)
        self.lst_pareto.SetToolTip("Pareto finalists. Role: loss = lowest loss, knee = best trade-off, area = smallest footprint. Right-click a row to load or export.")
        self.lst_pareto.Bind(wx.EVT_RIGHT_DOWN, self._on_pareto_right_down)
        self.lst_pareto.Bind(wx.EVT_MOTION, self._on_pareto_motion)
        self.lst_pareto.Bind(wx.EVT_SIZE, lambda e: (self._fit_pareto_columns(), e.Skip()))
        par_sizer.Add(self.lst_pareto, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 4)
        right_sizer.Add(par_sizer, 1, wx.EXPAND | wx.BOTTOM, 6)

        # Three labelled export button groups (ui_study.md Section 3 & 3.1)
        exp_row = wx.BoxSizer(wx.HORIZONTAL)

        g1_box = wx.StaticBox(panel, label="KiCad PCB")
        g1 = wx.StaticBoxSizer(g1_box, wx.VERTICAL)
        b_mod = wx.Button(g1_box, label="Footprint (.kicad_mod)")
        self.btn_export_mod = b_mod
        b_mod.SetToolTip("Export active view as a KiCad footprint (.kicad_mod).")
        b_mod.Bind(wx.EVT_BUTTON, lambda _e: self._prompt_export("kicad_mod", ".kicad_mod"))
        b_pcb = wx.Button(g1_box, label="Board (.kicad_pcb)")
        b_pcb.SetToolTip("Export active view as a KiCad board snippet (.kicad_pcb).")
        b_pcb.Bind(wx.EVT_BUTTON, lambda _e: self._prompt_export("kicad_pcb", ".kicad_pcb"))
        g1.Add(b_mod, 0, wx.EXPAND | wx.ALL, 3)
        g1.Add(b_pcb, 0, wx.EXPAND | wx.ALL, 3)
        exp_row.Add(g1, 1, wx.EXPAND | wx.RIGHT, 6)

        g2_box = wx.StaticBox(panel, label="SPICE & EM Decks")
        g2 = wx.StaticBoxSizer(g2_box, wx.VERTICAL)
        b_sp = wx.Button(g2_box, label="SPICE (.lib)")
        b_sp.SetToolTip("Export frequency-dependent Foster R-L ladder SPICE subcircuit (.lib).")
        b_sp.Bind(wx.EVT_BUTTON, lambda _e: self._prompt_export("spice", ".lib"))
        b_fh = wx.Button(g2_box, label="FastHenry (.inp)")
        b_fh.SetToolTip("Export 3D PEEC FastHenry deck (.inp) matching the active view.")
        b_fh.Bind(wx.EVT_BUTTON, lambda _e: self._prompt_export("fasthenry", ".inp"))
        b_fc = wx.Button(g2_box, label="FasterCap (.lst)")
        b_fc.SetToolTip("Export 3D BEM FasterCap capacitance deck (.lst) matching the active view.")
        b_fc.Bind(wx.EVT_BUTTON, lambda _e: self._prompt_export("fastercap", ".lst"))
        g2.Add(b_sp, 0, wx.EXPAND | wx.ALL, 3)
        g2.Add(b_fh, 0, wx.EXPAND | wx.ALL, 3)
        g2.Add(b_fc, 0, wx.EXPAND | wx.ALL, 3)
        exp_row.Add(g2, 1, wx.EXPAND | wx.RIGHT, 6)

        g3_box = wx.StaticBox(panel, label="Reports & Data")
        g3 = wx.StaticBoxSizer(g3_box, wx.VERTICAL)
        b_js = wx.Button(g3_box, label="Summary JSON")
        b_js.SetToolTip("Save active ViewState and physics report as JSON.")
        b_js.Bind(wx.EVT_BUTTON, lambda _e: self._prompt_export("json", ".json"))
        b_sc = wx.Button(g3_box, label="Scorecard MD")
        b_sc.SetToolTip("Export published hardware validation scorecard table as Markdown.")
        b_sc.Bind(wx.EVT_BUTTON, lambda _e: self._prompt_export("scorecard", ".md"))
        g3.Add(b_js, 0, wx.EXPAND | wx.ALL, 3)
        g3.Add(b_sc, 0, wx.EXPAND | wx.ALL, 3)
        exp_row.Add(g3, 1, wx.EXPAND)

        right_sizer.Add(exp_row, 0, wx.EXPAND)
        body_sizer.Add(right_sizer, 6, wx.EXPAND | wx.TOP | wx.RIGHT | wx.BOTTOM, 8)

        root_sizer.Add(body_sizer, 1, wx.EXPAND)

        # Inline status line (non-modal confirmations + inline validation reasons)
        self.lbl_status = wx.StaticText(panel, label=self.ctrl.status_message, style=wx.ST_ELLIPSIZE_END)
        self.lbl_status.SetToolTip("Status of the last action.")
        root_sizer.Add(self.lbl_status, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 10)

        panel.SetSizer(root_sizer)

    def _bind_shortcuts(self) -> None:
        id_f5 = wx.NewIdRef()
        id_undo = wx.NewIdRef()
        id_redo = wx.NewIdRef()
        id_esc = wx.NewIdRef()
        self.Bind(wx.EVT_MENU, lambda _e: self.on_analyze(), id=id_f5)
        self.Bind(wx.EVT_MENU, lambda _e: self._on_undo(), id=id_undo)
        self.Bind(wx.EVT_MENU, lambda _e: self._on_redo(), id=id_redo)
        self.Bind(wx.EVT_MENU, lambda _e: self.Close(), id=id_esc)
        accel = wx.AcceleratorTable([
            (wx.ACCEL_NORMAL, wx.WXK_F5, id_f5),
            (wx.ACCEL_CTRL, ord("Z"), id_undo),
            (wx.ACCEL_CTRL, ord("Y"), id_redo),
            (wx.ACCEL_NORMAL, wx.WXK_ESCAPE, id_esc),
        ])
        self.SetAcceleratorTable(accel)

    def _apply_theme(self) -> None:
        p = self.pal
        self._root_panel.SetBackgroundColour(wx.Colour(*p["bg"]))
        self._root_panel.SetForegroundColour(wx.Colour(*p["fg"]))
        self.btn_analyze.SetBackgroundColour(wx.Colour(*p["solve_bg"]))
        self.btn_analyze.SetForegroundColour(wx.Colour(*p["solve_fg"]))
        self._update_status_style()
        apply_contrast(self)

    def _update_status_style(self) -> None:
        self.lbl_status.SetLabel(self.ctrl.status_message)
        self.lbl_status.SetToolTip(self.ctrl.status_message)
        kind = self.ctrl.status_kind
        col = self.pal.get(kind, self.pal["fg"]) if kind in ("ok", "warn", "error") else self.pal["muted"]
        self.lbl_status.SetForegroundColour(wx.Colour(*col))

    # ------------------------------------------------------------------ State sync & validation
    def _sync_from_state(self) -> None:
        st = self.ctrl.state
        self.txt_name.ChangeValue(st.name)
        self.ch_topo.SetStringSelection(st.topology)
        if st.core in self._cores:
            self.ch_core.SetStringSelection(st.core)
        if st.material in self._materials:
            self.ch_mat.SetStringSelection(st.material)
        self.ch_wave.SetStringSelection(st.waveform)
        self.ch_shape.SetStringSelection(st.shape)

        is_tx = st.topology == "transformer"
        self.ch_core.Enable(is_tx)
        self.ch_mat.Enable(is_tx)
        self.ch_wave.Enable(is_tx)
        self.ch_shape.Enable(not is_tx)

        # Show only the fields of the active topology. Disabled fields of the other
        # topology used to stay in the grid, overflow the notebook page and paint over
        # the first row ("Frequency [MHz]").
        layout_changed = False
        for spec in FIELD_SPECS:
            show = spec.topology in ("both", st.topology)
            ctrl = self._num_ctrls[spec.key]
            if ctrl.IsShown() != show:
                ctrl.Show(show)
                self._num_labels[spec.key].Show(show)
                layout_changed = True

        for spec in FIELD_SPECS:
            ctrl = self._num_ctrls[spec.key]
            val = getattr(st, spec.key)
            if spec.key not in self.ctrl.invalid_fields:
                ctrl.ChangeValue(f"{val:g}")
                ctrl.SetBackgroundColour(wx.NullColour)
                ctrl.SetForegroundColour(wx.NullColour)
            ctrl.Enable(spec.topology in ("both", st.topology))

        # Refresh stackup list
        self.lst_stackup.DeleteAllItems()
        for idx, role in enumerate(st.sequence):
            row = self.lst_stackup.InsertItem(idx, f"L{idx + 1}")
            self.lst_stackup.SetItem(row, 1, role)
            turns = st.turns_p if role == "P" else (st.turns_s if role == "S" else 0)
            self.lst_stackup.SetItem(row, 2, str(turns))

        self.btn_undo.Enable(self.ctrl.can_undo)
        self.btn_redo.Enable(self.ctrl.can_redo)
        self.txt_report.SetValue(self.ctrl.format_report_text())
        self.txt_report.ShowPosition(0)
        # Stackup tab content depends on topology
        if self.lst_stackup.IsShown() != is_tx or self.st_spiral_note.IsShown() == is_tx:
            self.lst_stackup.Show(is_tx)
            self.st_hint.Show(is_tx)
            self.st_spiral_note.Show(not is_tx)
            self.tab_stack.Layout()
        self._fit_stackup_columns()
        if layout_changed:
            self.tab_params.FitInside()
            self.tab_params.Layout()
            self.nb_left.Layout()
            self._root_panel.Layout()
        self._fit_param_rows()
        self._fit_pareto_columns()
        self._update_status_style()

    def _on_name_blur(self, evt: wx.FocusEvent) -> None:
        val = self.txt_name.GetValue().strip()
        if val:
            self.ctrl.set_choice("name", val)
            self._sync_from_state()
        evt.Skip()

    def _on_topology_changed(self, _evt: wx.CommandEvent) -> None:
        self.ctrl.set_choice("topology", self.ch_topo.GetStringSelection())
        self._sync_from_state()

    def _on_choice(self, key: str, value: str) -> None:
        self.ctrl.set_choice(key, value)
        self._sync_from_state()

    def _commit_field(self, key: str) -> bool:
        ctrl = self._num_ctrls[key]
        ok, _err = self.ctrl.commit_numeric_field(key, ctrl.GetValue())
        if not ok:
            # Never discard typed text: highlight invalid field red and show reason in status bar
            ctrl.SetBackgroundColour(wx.Colour(*self.pal["invalid_bg"]))
            ctrl.SetForegroundColour(wx.Colour(*self.pal["invalid_fg"]))
            ctrl.Refresh()
            self._update_status_style()
            return False
        ctrl.SetBackgroundColour(wx.NullColour)
        ctrl.SetForegroundColour(wx.NullColour)
        self._sync_from_state()
        return True

    def _on_field_enter(self, key: str) -> None:
        if self._commit_field(key):
            nxt = self.ctrl.next_field_key(key)
            self._num_ctrls[nxt].SetFocus()
            self._num_ctrls[nxt].SelectAll()

    def _on_field_blur(self, evt: wx.FocusEvent, key: str) -> None:
        self._commit_field(key)
        evt.Skip()

    def _on_undo(self) -> None:
        if self.ctrl.undo():
            self._sync_from_state()

    def _on_redo(self) -> None:
        if self.ctrl.redo():
            self._sync_from_state()

    def _on_shortcuts(self, _evt: wx.CommandEvent) -> None:
        wx.MessageBox(SHORTCUTS_TEXT, "Planar Magnetics Shortcuts", wx.OK | wx.ICON_INFORMATION, parent=self)

    # ------------------------------------------------------------------ Analysis & Pareto
    def on_analyze(self) -> None:
        try:
            self.ctrl.run_analysis()
        except Exception:
            # The controller already recorded a clean diagnostic (no traceback) and status.
            if self.ctrl.status_kind != "error":
                self.ctrl.status_message = "✗ Analysis failed."
                self.ctrl.status_kind = "error"
        self._sync_from_state()

    def on_run_pareto(self) -> None:
        try:
            f0 = self.ctrl.state.freq_mhz
            freqs = sorted({round(max(0.5, f0 * 0.5), 2), round(f0, 2), round(min(10.0, f0 * 2.0), 2)})
            self.ctrl.run_pareto(freqs_mhz=freqs, verify_top_n=0)
            self._fill_pareto_list()
        except Exception as exc:
            self.ctrl.status_message = f"✗ Pareto sweep error: {exc}"
            self.ctrl.status_kind = "error"
        self._update_status_style()

    def _load_selected_finalist(self) -> None:
        idx = self.lst_pareto.GetFirstSelected()
        if idx >= 0 and self.ctrl.load_finalist(idx):
            self._sync_from_state()
            self.on_analyze()

    # ------------------------------------------------------------------ List helpers
    @staticmethod
    def _role_label(role: str) -> str:
        names = {"min_footprint": "area", "min_loss": "loss", "knee": "knee"}
        return "/".join(names.get(r, r) for r in (role or "-").split("/"))

    @staticmethod
    def _design_label(c: Dict[str, Any]) -> str:
        p = c.get("params") or {}
        if c.get("topology") == "spiral":
            shape = str(p.get("shape", ""))
            return f"{shape[:4]} {float(p.get('od_mm', 0)):g}mm {int(p.get('layers', 0))}L {int(p.get('turns', 0))}T"
        seq = "".join(p.get("sequence", []) or [])
        base = f"{p.get('core', '?')} {p.get('material', '?')}"
        return f"{base} {seq}" if seq else base

    def _fill_pareto_list(self) -> None:
        self.lst_pareto.DeleteAllItems()
        self._pareto_tips = []
        for i, c in enumerate(self.ctrl.pareto_front):
            row = self.lst_pareto.InsertItem(i, self._role_label(c.get("finalist_role") or "-"))
            self.lst_pareto.SetItem(row, 1, self._design_label(c))
            self.lst_pareto.SetItem(row, 2, f"{c['freq_hz']/1e6:.2f}")
            self.lst_pareto.SetItem(row, 3, f"{c['footprint_mm2']:.1f}")
            self.lst_pareto.SetItem(row, 4, f"{c['p_total_w']:.3f}")
            self.lst_pareto.SetItem(row, 5, f"{c['l_m_h']*1e6:.3f}")
            self.lst_pareto.SetItem(row, 6, f"{c['srf_hz']/1e6:.1f}")
            self._pareto_tips.append(
                f"{c['candidate_id']}: {c.get('finalist_role') or '-'} | "
                f"{c['freq_hz']/1e6:.2f} MHz | {c['footprint_mm2']:.1f} mm² | "
                f"{c['p_total_w']:.3f} W | {c['l_m_h']*1e6:.3f} µH | SRF {c['srf_hz']/1e6:.1f} MHz"
            )
        self._fit_pareto_columns()

    def _fit_columns(self, lc: wx.ListCtrl, stretch_col: int) -> None:
        """Size every column to its header/content, give spare width to one column."""
        ncols = lc.GetColumnCount()
        if ncols == 0:
            return
        dc = wx.ClientDC(lc)
        dc.SetFont(lc.GetFont())
        needs = []
        for ci in range(ncols):
            need = dc.GetTextExtent(lc.GetColumn(ci).GetText()).x
            for ri in range(lc.GetItemCount()):
                need = max(need, dc.GetTextExtent(lc.GetItemText(ri, ci)).x)
            needs.append(need)
        avail = lc.GetClientSize().x - 2
        # Pick the largest cell padding (GTK padding + separator) that lets every column,
        # especially the Design column, show its full text at this width.
        pad = 8
        for cand in (16, 14, 12, 10, 8):
            if sum(needs) + cand * ncols <= avail:
                pad = cand
                break
        widths = [n + pad for n in needs]
        spare = avail - sum(widths)
        if spare > 0:
            widths[stretch_col] += spare
        elif spare < 0:
            # Too narrow: shrink the stretch column first, never below its header.
            floor = dc.GetTextExtent(lc.GetColumn(stretch_col).GetText()).x + pad
            widths[stretch_col] = max(floor, widths[stretch_col] + spare)
        for ci, w in enumerate(widths):
            if lc.GetColumnWidth(ci) != w:
                lc.SetColumnWidth(ci, w)

    def _fit_pareto_columns(self) -> None:
        self._fit_columns(self.lst_pareto, 1)

    # ------------------------------------------------------------------ Parameters tab fitting
    def _on_params_size(self, evt: wx.SizeEvent) -> None:
        evt.Skip()
        wx.CallAfter(self._fit_param_rows)

    def _fit_param_rows(self) -> None:
        # Keep every visible Parameters row inside the scrolled page above the action
        # buttons. At the minimum window size the eight 34 px rows are taller than the
        # page, and on GTK the rows below the page edge were painted over the
        # Analyze/Undo/Redo row. Shrink the rows (never below _PARAM_ROW_MIN_H) so they fit.
        if self._fitting_params:
            return
        try:
            tp = self.tab_params
            client_h = tp.GetClientSize().y
        except RuntimeError:
            return
        if client_h <= 0:
            return
        shown = [k for k, c in self._num_ctrls.items() if c.IsShown() or getattr(c, "_pm_clipped", False)]
        n = len(shown)
        if n == 0:
            return
        pad = 16  # param_sizer ALL, 8 top + 8 bottom
        avail = client_h - pad - (n - 1) * self._PARAM_VGAP
        row_h = max(_PARAM_ROW_MIN_H, min(_PARAM_ROW_MAX_H, avail // n))
        if self._num_ctrls[shown[0]].GetSize().y != row_h:
            self._fitting_params = True
            try:
                for c in self._num_ctrls.values():
                    c.SetMinSize((-1, row_h))
                    c.SetInitialSize((-1, row_h))
                tp.Layout()
                tp.FitInside()
            finally:
                self._fitting_params = False
        self._clip_scrolled_children()

    def _clip_scrolled_children(self) -> None:
        # Hide Parameters controls scrolled fully past the bottom/top edge of the page.
        # GTK does not clip native child widgets to a wx.ScrolledWindow, so a row scrolled
        # out of view would otherwise paint over the action buttons below.
        tp = self.tab_params
        ch = tp.GetClientSize().y
        if ch <= 0:
            return
        changed = False
        for k, c in self._num_ctrls.items():
            lbl = self._num_labels[k]
            if getattr(c, "_pm_clipped", False):
                c._pm_clipped = False
                c.Show(True)
                lbl.Show(True)
                changed = True
        if changed:
            tp.Layout()

    def _fit_stackup_columns(self) -> None:
        self._fit_columns(self.lst_stackup, 1)

    def _on_pareto_motion(self, evt: wx.MouseEvent) -> None:
        idx, _flags = self.lst_pareto.HitTest(evt.GetPosition())
        tip = self._pareto_tips[idx] if 0 <= idx < len(self._pareto_tips) else (
            "Right-click a finalist to load it into the editor or export it."
        )
        if self.lst_pareto.GetToolTipText() != tip:
            self.lst_pareto.SetToolTip(tip)
        evt.Skip()

    def _copy_finalist_summary(self, idx: int) -> None:
        if 0 <= idx < len(self._pareto_tips) and wx.TheClipboard.Open():
            wx.TheClipboard.SetData(wx.TextDataObject(self._pareto_tips[idx]))
            wx.TheClipboard.Close()
            self.ctrl.status_message = "✓ Copied finalist summary to clipboard."
            self.ctrl.status_kind = "ok"
            self._update_status_style()

    def _on_report_right_down(self, evt: wx.MouseEvent) -> None:
        menu = wx.Menu()
        m_copy = menu.Append(wx.ID_ANY, "Copy readout")
        m_all = menu.Append(wx.ID_ANY, "Select all")

        def _copy(_e: wx.CommandEvent) -> None:
            text = self.txt_report.GetStringSelection() or self.txt_report.GetValue()
            if wx.TheClipboard.Open():
                wx.TheClipboard.SetData(wx.TextDataObject(text))
                wx.TheClipboard.Close()
                self.ctrl.status_message = "✓ Copied readout to clipboard."
                self.ctrl.status_kind = "ok"
                self._update_status_style()

        self.Bind(wx.EVT_MENU, _copy, m_copy)
        self.Bind(wx.EVT_MENU, lambda _e: self.txt_report.SelectAll(), m_all)
        self.txt_report.PopupMenu(menu, evt.GetPosition())
        menu.Destroy()

    # ------------------------------------------------------------------ Right-click context menus (at click pos)
    def _on_stackup_right_down(self, evt: wx.MouseEvent) -> None:
        pos = evt.GetPosition()
        idx, _flags = self.lst_stackup.HitTest(pos)
        if idx >= 0:
            self.lst_stackup.Select(idx)
        menu = wx.Menu()
        if idx >= 0:
            m_flip = menu.Append(wx.ID_ANY, "Flip role (P ↔ S)")
            m_up = menu.Append(wx.ID_ANY, "Move up")
            m_dn = menu.Append(wx.ID_ANY, "Move down")
            m_rm = menu.Append(wx.ID_ANY, "Remove layer")
            menu.AppendSeparator()
            self.Bind(wx.EVT_MENU, lambda _e: (self.ctrl.stackup_flip_layer(idx), self._sync_from_state()), m_flip)
            self.Bind(wx.EVT_MENU, lambda _e: (self.ctrl.stackup_move_layer(idx, -1), self._sync_from_state()), m_up)
            self.Bind(wx.EVT_MENU, lambda _e: (self.ctrl.stackup_move_layer(idx, 1), self._sync_from_state()), m_dn)
            self.Bind(wx.EVT_MENU, lambda _e: (self.ctrl.stackup_remove_layer(idx), self._sync_from_state()), m_rm)
        ins_at = idx + 1 if idx >= 0 else len(self.ctrl.state.sequence)
        m_ip = menu.Append(wx.ID_ANY, "Insert Primary (P)")
        m_is = menu.Append(wx.ID_ANY, "Insert Secondary (S)")
        m_sh = menu.Append(wx.ID_ANY, "Insert Faraday Shield")
        self.Bind(wx.EVT_MENU, lambda _e: (self.ctrl.stackup_insert_layer(ins_at, "P"), self._sync_from_state()), m_ip)
        self.Bind(wx.EVT_MENU, lambda _e: (self.ctrl.stackup_insert_layer(ins_at, "S"), self._sync_from_state()), m_is)
        self.Bind(wx.EVT_MENU, lambda _e: (self.ctrl.stackup_insert_layer(ins_at, "SHIELD"), self._sync_from_state()), m_sh)
        # Open at click position per ui_study.md Section 3
        self.lst_stackup.PopupMenu(menu, pos)
        menu.Destroy()

    def _on_stackup_context_menu(self, evt: wx.ContextMenuEvent) -> None:
        pos = self.lst_stackup.ScreenToClient(evt.GetPosition())
        me = wx.MouseEvent()
        me.SetPosition(pos)
        self._on_stackup_right_down(me)

    def _on_pareto_right_down(self, evt: wx.MouseEvent) -> None:
        pos = evt.GetPosition()
        idx, _flags = self.lst_pareto.HitTest(pos)
        if idx < 0:
            return
        self.lst_pareto.Select(idx)
        menu = wx.Menu()
        m_load = menu.Append(wx.ID_ANY, "Load into editor")
        m_mod = menu.Append(wx.ID_ANY, "Export KiCad footprint…")
        m_sp = menu.Append(wx.ID_ANY, "Export SPICE subcircuit…")
        m_cp = menu.Append(wx.ID_ANY, "Copy finalist summary")
        self.Bind(wx.EVT_MENU, lambda _e: self._load_selected_finalist(), m_load)
        self.Bind(wx.EVT_MENU, lambda _e: (self._load_selected_finalist(), self._prompt_export("kicad_mod", ".kicad_mod")), m_mod)
        self.Bind(wx.EVT_MENU, lambda _e: (self._load_selected_finalist(), self._prompt_export("spice", ".lib")), m_sp)
        self.Bind(wx.EVT_MENU, lambda _e, i=idx: self._copy_finalist_summary(i), m_cp)
        self.lst_pareto.PopupMenu(menu, pos)
        menu.Destroy()

    # ------------------------------------------------------------------ Unified ViewState exports
    def _prompt_export(self, kind: str, ext: str) -> None:
        default_name = f"{self.ctrl.state.name}{ext}"
        with wx.FileDialog(
            self,
            message=f"Export {kind}",
            defaultFile=default_name,
            wildcard=f"*{ext}|*{ext}|All files (*.*)|*.*",
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT,
        ) as dlg:
            if dlg.ShowModal() != wx.ID_OK:
                return
            out_path = dlg.GetPath()
        try:
            self.ctrl.export_active_view(kind, out_path)
        except Exception:
            # ViaDesignError and geometry errors arrive as structured diagnostics; the
            # controller stores them in last_error_detail, shown in the readout panel.
            if self.ctrl.status_kind != "error":
                self.ctrl.status_message = f"✗ Export {kind} failed."
                self.ctrl.status_kind = "error"
        # Refresh the readout so the via-audit diagnostic / export error is visible.
        self.txt_report.SetValue(self.ctrl.format_report_text())
        # Keep the top (results + via-audit verdict) in view.
        self.txt_report.ShowPosition(0)
        self._update_status_style()
