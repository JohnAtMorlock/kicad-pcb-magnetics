"""Interactive wxPython preview canvas with Cross-Section, Top PCB, Loss Breakdown, and 2D FEA Field views."""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple
import wx

from ..geometry import Layout
from ..xfemm_verify import XfemmResult
from .theme import Palette, wx_col

VIEW_CROSS_SECTION = "Cross-Section"
VIEW_TOP_PCB = "Top PCB Layers"
VIEW_LOSS = "Loss Breakdown"
VIEW_FEA = "2D FEA Field"
VIEW_PARETO = "DCR vs L"
DEFAULT_VIEWS = (VIEW_CROSS_SECTION, VIEW_TOP_PCB, VIEW_LOSS)
ALL_VIEWS = DEFAULT_VIEWS + (VIEW_PARETO, VIEW_FEA,)


def _heat_color(t: float) -> Tuple[int, int, int]:
    """Perceptually clear inferno-like heat ramp for 2D |B| FEA map (t in [0, 1])."""
    t = max(0.0, min(1.0, t))
    stops = [
        (0.00, (16, 18, 42)),
        (0.25, (72, 24, 118)),
        (0.50, (176, 46, 98)),
        (0.75, (238, 126, 36)),
        (1.00, (252, 244, 152)),
    ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            u = (t - t0) / max(1e-9, t1 - t0)
            return (
                int(c0[0] + u * (c1[0] - c0[0])),
                int(c0[1] + u * (c1[1] - c0[1])),
                int(c0[2] + u * (c1[2] - c0[2])),
            )
    return stops[-1][1]


class PreviewCanvas(wx.Panel):
    """Antialiased interactive preview canvas with pan/zoom, right-click menu, and PNG/SVG export."""

    def __init__(
        self,
        parent: wx.Window,
        palette: Palette,
        on_view_change: Optional[Callable[[str], None]] = None,
        on_copy_summary: Optional[Callable[[], None]] = None,
        on_export_request: Optional[Callable[[str], None]] = None,
        on_optional_solver: Optional[Callable[[], None]] = None,
        solver_available: Optional[Callable[[], bool]] = None,
    ):
        super().__init__(parent, style=wx.BORDER_SIMPLE)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self._pal = palette
        self._on_view_change = on_view_change
        self._on_copy_summary = on_copy_summary
        self._on_export_request = on_export_request
        self._on_optional_solver = on_optional_solver
        self._solver_available = solver_available

        self._view = VIEW_CROSS_SECTION
        self._mode = "transformer"
        self._layout: Optional[Layout] = None
        self._metrics: Dict = {}
        self._op = None
        self._gap_keepout_mm: float = 0.0
        self._xfemm: Optional[XfemmResult] = None
        self._fh_result: Optional[Dict] = None
        self._pareto: Optional[Dict] = None
        self._pareto_pts: List[Tuple[float, float, int, bool]] = []   # (px, py, index, on_front)
        self.on_pareto_pick: Optional[Callable[[Dict], None]] = None

        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._drag_start: Optional[Tuple[int, int, float, float]] = None

        self.Bind(wx.EVT_PAINT, self._on_paint)
        self.Bind(wx.EVT_SIZE, lambda e: (self.Refresh(), e.Skip()))
        self.Bind(wx.EVT_MOUSEWHEEL, self._on_wheel)
        self.Bind(wx.EVT_LEFT_DOWN, self._on_left_down)
        self.Bind(wx.EVT_LEFT_UP, self._on_left_up)
        self.Bind(wx.EVT_MOTION, self._on_motion)
        self.Bind(wx.EVT_LEFT_DCLICK, lambda e: self.reset_view())
        self.Bind(wx.EVT_CONTEXT_MENU, self._on_context_menu)

        self.SetToolTip(
            "Scroll to zoom, drag to pan, double-click to reset view. Right-click to switch view or export."
        )

    @property
    def view(self) -> str:
        return self._view

    def set_view(self, view: str) -> None:
        if view in ALL_VIEWS and view != self._view:
            self._view = view
            self.reset_view(refresh=False)
            self.Refresh()
            if self._on_view_change:
                self._on_view_change(view)

    def set_data(
        self,
        mode: str,
        layout: Optional[Layout],
        metrics: Dict,
        op=None,
        gap_keepout_mm: float = 0.0,
        xfemm: Optional[XfemmResult] = None,
        fh_result: Optional[Dict] = None,
    ) -> None:
        self._mode = mode
        self._layout = layout
        self._metrics = metrics or {}
        self._op = op
        self._gap_keepout_mm = gap_keepout_mm
        self._xfemm = xfemm
        self._fh_result = fh_result
        self.Refresh()

    def reset_view(self, refresh: bool = True) -> None:
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        if refresh:
            self.Refresh()

    def _on_wheel(self, evt: wx.MouseEvent) -> None:
        rot = evt.GetWheelRotation()
        factor = 1.15 if rot > 0 else (1.0 / 1.15)
        self._zoom = max(0.35, min(12.0, self._zoom * factor))
        self.Refresh()

    def _on_left_down(self, evt: wx.MouseEvent) -> None:
        self._drag_start = (evt.GetX(), evt.GetY(), self._pan_x, self._pan_y)
        self.CaptureMouse()

    def _on_left_up(self, evt: wx.MouseEvent) -> None:
        start = self._drag_start
        self._drag_start = None
        if (self._view == VIEW_PARETO and start is not None and self.on_pareto_pick is not None
                and abs(evt.GetX() - start[0]) < 4 and abs(evt.GetY() - start[1]) < 4):
            idx = self.pareto_hit(evt.GetX(), evt.GetY())
            if idx is not None and self._pareto and idx < len(self._pareto.get("records") or []):
                if self.HasCapture():
                    self.ReleaseMouse()
                self.on_pareto_pick(self._pareto["records"][idx])
                return
        if self.HasCapture():
            self.ReleaseMouse()

    def _on_motion(self, evt: wx.MouseEvent) -> None:
        if self._drag_start and evt.Dragging() and evt.LeftIsDown():
            x0, y0, px0, py0 = self._drag_start
            self._pan_x = px0 + (evt.GetX() - x0)
            self._pan_y = py0 + (evt.GetY() - y0)
            self.Refresh()

    def _on_context_menu(self, evt: wx.ContextMenuEvent) -> None:
        menu = wx.Menu()
        mi_reset = menu.Append(wx.ID_ANY, "Reset Zoom / Pan")
        self.Bind(wx.EVT_MENU, lambda e: self.reset_view(), mi_reset)
        menu.AppendSeparator()
        views = list(DEFAULT_VIEWS)
        if self._pareto is not None:
            views.append(VIEW_PARETO)
        if self._xfemm is not None:
            views.append(VIEW_FEA)          # only after an optional solver run produced a field map
        for v in views:
            mi = menu.AppendRadioItem(wx.ID_ANY, f"View: {v}")
            if v == self._view:
                mi.Check(True)
            self.Bind(wx.EVT_MENU, lambda e, vv=v: self.set_view(vv), mi)
        menu.AppendSeparator()
        mi_copy = menu.Append(wx.ID_ANY, "Copy Design Summary to Clipboard")
        self.Bind(wx.EVT_MENU, lambda e: self._on_copy_summary() if self._on_copy_summary else None, mi_copy)
        menu.AppendSeparator()
        for fmt, label in (("png", "Export View as PNG..."), ("svg", "Export View as SVG..."), ("csv", "Export Metrics as CSV...")):
            mi = menu.Append(wx.ID_ANY, label)
            self.Bind(wx.EVT_MENU, lambda e, f=fmt: self._on_export_request(f) if self._on_export_request else None, mi)
        if self._on_optional_solver is not None:
            avail = True
            try:
                avail = bool(self._solver_available()) if self._solver_available else True
            except Exception:
                avail = False
            if avail:
                menu.AppendSeparator()
                mi = menu.Append(wx.ID_ANY, "Optional: Verify with External Solver...")
                self.Bind(wx.EVT_MENU, lambda e: self._on_optional_solver(), mi)
        self.PopupMenu(menu)
        menu.Destroy()

    def render_to_bitmap(self, width: int = 960, height: int = 600) -> wx.Bitmap:
        bmp = wx.Bitmap(width, height)
        dc = wx.MemoryDC(bmp)
        self._draw(dc, width, height)
        dc.SelectObject(wx.NullBitmap)
        return bmp

    def export_png(self, path: str, width: int = 1200, height: int = 750) -> None:
        bmp = self.render_to_bitmap(width, height)
        bmp.SaveFile(path, wx.BITMAP_TYPE_PNG)

    def export_svg(self, path: str, width: int = 960, height: int = 600) -> None:
        bmp = self.render_to_bitmap(width, height)
        dc = wx.SVGFileDC(path, width, height)
        dc.DrawBitmap(bmp, 0, 0, False)
        del dc

    def _on_paint(self, evt: wx.PaintEvent) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        w, h = self.GetClientSize()
        if w > 4 and h > 4:
            self._draw(dc, w, h)

    def _draw(self, dc: wx.DC, w: int, h: int) -> None:
        pal = self._pal
        dc.SetBackground(wx.Brush(wx_col(pal.canvas_bg)))
        dc.Clear()
        gc = wx.GraphicsContext.Create(dc)
        if gc is None:
            return
        if self._layout is None:
            self._draw_centered_msg(gc, w, h, "No valid geometry — check input parameters.")
            return
        if self._view == VIEW_CROSS_SECTION:
            self._draw_cross_section(gc, w, h)
        elif self._view == VIEW_TOP_PCB:
            self._draw_top_pcb(gc, w, h)
        elif self._view == VIEW_LOSS:
            self._draw_loss_breakdown(gc, w, h)
        elif self._view == VIEW_PARETO:
            self._draw_pareto(gc, w, h)
        elif self._view == VIEW_FEA:
            self._draw_fea_field(gc, w, h)

    def _font(self, gc: wx.GraphicsContext, size: int, bold: bool = False, color=None):
        weight = wx.FONTWEIGHT_BOLD if bold else wx.FONTWEIGHT_NORMAL
        f = wx.Font(size, wx.FONTFAMILY_SWISS, wx.FONTSTYLE_NORMAL, weight)
        return gc.CreateFont(f, wx_col(color or self._pal.text))

    def _draw_centered_msg(self, gc: wx.GraphicsContext, w: int, h: int, msg: str) -> None:
        gc.SetFont(self._font(gc, 11, False, self._pal.muted))
        tw, th = gc.GetTextExtent(msg)
        gc.DrawText(msg, (w - tw) / 2.0, (h - th) / 2.0)

    # ------------------------------------------------------------------ Cross-Section
    def _draw_cross_section(self, gc: wx.GraphicsContext, w: int, h: int) -> None:
        pal = self._pal
        lay = self._layout
        if self._mode != "transformer" or not lay.params.get("core"):
            self._draw_inductor_cross_section(gc, w, h)
            return

        P = lay.params
        spec = P["spec"]
        core = P["core"]
        halves = P["halves"]
        st = lay.stackup
        seq = P["sequence"]
        gap = float(getattr(self._op, "gap_mm", 0.0) or 0.0)

        x_c = core.F / 2.0
        x_w = core.E_in / 2.0
        x_out = core.A / 2.0
        h_win = core.window_height(halves)
        yoke = max(1.2, min(core.F * 0.5, core.h_half * 0.7))

        # World bounds: full symmetric E-core [-x_out, +x_out] x [-yoke, h_win + yoke]
        wx0, wx1 = -x_out * 1.12, x_out * 1.12
        wy0, wy1 = -yoke * 1.35, h_win + yoke * 1.45
        pad_l, pad_r, pad_t, pad_b = 36.0, 28.0, 40.0, 44.0
        sx = (w - pad_l - pad_r) / max(1e-6, wx1 - wx0)
        sy = (h - pad_t - pad_b) / max(1e-6, wy1 - wy0)
        scale = min(sx, sy) * self._zoom
        cx = pad_l + (w - pad_l - pad_r) / 2.0 + self._pan_x
        cy = pad_t + (h - pad_t - pad_b) / 2.0 + self._pan_y
        wcx = 0.5 * (wx0 + wx1)
        wcy = 0.5 * (wy0 + wy1)

        def tx(x: float) -> float:
            return cx + (x - wcx) * scale

        def ty(y: float) -> float:
            return cy - (y - wcy) * scale

        def draw_rect(x0, y0, x1, y1, fill, edge=None, lw=1.2):
            rx0, ry0 = tx(x0), ty(y1)
            rw, rh = (x1 - x0) * scale, (y1 - y0) * scale
            gc.SetBrush(wx.Brush(fill))
            gc.SetPen(wx.Pen(edge, max(1, int(round(lw)))) if edge is not None else wx.TRANSPARENT_PEN)
            gc.DrawRectangle(rx0, ry0, rw, rh)

        # Title
        gc.SetFont(self._font(gc, 11, True, pal.text))
        gc.DrawText(f"Cross-Section: {core.name} ({halves}) · {seq} · gap {gap:.2f} mm", 14, 10)

        # Ferrite core blocks (bottom yoke, top yoke, left/right outer legs, centre leg with optional gap)
        f_fill = wx_col(pal.ferrite)
        f_edge = wx_col(pal.ferrite_edge)
        draw_rect(-x_out, -yoke, x_out, 0.0, f_fill, f_edge)
        draw_rect(-x_out, h_win, x_out, h_win + yoke, f_fill, f_edge)
        draw_rect(-x_out, 0.0, -x_w, h_win, f_fill, f_edge)
        draw_rect(x_w, 0.0, x_out, h_win, f_fill, f_edge)

        if gap > 1e-4:
            if halves == "EE":
                gy0 = (h_win - gap) / 2.0
                gy1 = gy0 + gap
                draw_rect(-x_c, 0.0, x_c, gy0, f_fill, f_edge)
                draw_rect(-x_c, gy1, x_c, h_win, f_fill, f_edge)
                y_gap = 0.5 * (gy0 + gy1)
            else:
                gy0, gy1 = 0.0, gap
                draw_rect(-x_c, gy1, x_c, h_win, f_fill, f_edge)
                y_gap = 0.5 * gap
            # Air-gap highlight + fringing-field zone
            fr = max(0.35, min(2.2 * gap, (x_w - x_c) * 0.45))
            gc.SetBrush(wx.Brush(wx.Colour(pal.fringe[0], pal.fringe[1], pal.fringe[2], 65)))
            gc.SetPen(wx.Pen(wx_col(pal.fringe), 1, wx.PENSTYLE_SHORT_DASH))
            gc.DrawEllipse(tx(x_c - fr), ty(y_gap + fr), 2 * fr * scale, 2 * fr * scale)
            gc.DrawEllipse(tx(-x_c - fr), ty(y_gap + fr), 2 * fr * scale, 2 * fr * scale)
            draw_rect(-x_c, gy0, x_c, gy1, wx.Colour(pal.fringe[0], pal.fringe[1], pal.fringe[2], 140), wx_col(pal.fringe), 1.0)

        else:
            draw_rect(-x_c, 0.0, x_c, h_win, f_fill, f_edge)

        # PCB FR-4 body inside both windows
        pcb_h = st.thickness_mm
        pcb_y0 = max(0.05, (h_win - pcb_h) / 2.0)
        x_pcb0 = x_c + spec.slot_tol / 2.0
        x_pcb1 = x_w - spec.slot_tol / 2.0
        fr4_col = wx.Colour(pal.fr4[0], pal.fr4[1], pal.fr4[2], 180)
        draw_rect(x_pcb0, pcb_y0, x_pcb1, pcb_y0 + pcb_h, fr4_col, wx_col(pal.border), 0.8)
        draw_rect(-x_pcb1, pcb_y0, -x_pcb0, pcb_y0 + pcb_h, fr4_col, wx_col(pal.border), 0.8)

        # Copper layers (visual thickness boosted slightly so 35-70 um layers read crisply)
        x_start = x_c + spec.slot_tol / 2.0 + spec.edge_clr + max(0.0, self._gap_keepout_mm)
        x_max = x_w - spec.slot_tol / 2.0 - spec.edge_clr
        y_cur = pcb_y0
        for li, ch in enumerate(seq):
            th = st.cu_um[li] * 1e-3
            vis_th = max(th, 0.08)
            col = wx_col(pal.pri_cu if ch == "P" else pal.sec_cu)
            info = lay.layer_info.get(li, {})
            if ch == "P":
                n_t = int(info.get("turns", spec.n_p))
                tw = float(info.get("width", spec.w_p))
                tp = float(info.get("pitch", spec.pitch_p))
                avail = max(0.2, x_max - x_start)
                span = (n_t - 1) * tp + tw
                if span > avail and span > 0:
                    sc = avail / span
                    tw *= sc
                    tp *= sc
                for t in range(n_t):
                    xa = x_start + t * tp
                    xb = min(x_max, xa + tw)
                    draw_rect(xa, y_cur, xb, y_cur + vis_th, col)
                    draw_rect(-xb, y_cur, -xa, y_cur + vis_th, col)
            else:
                draw_rect(x_start, y_cur, x_max, y_cur + vis_th, col)
                draw_rect(-x_max, y_cur, -x_start, y_cur + vis_th, col)
            # Layer tag on right margin
            gc.SetFont(self._font(gc, 8, True, pal.pri_cu if ch == "P" else pal.sec_cu))
            lbl_y = ty(pcb_y0 + pcb_h * 0.5) + ((len(seq) - 1) / 2.0 - li) * 14.0 - 6.0
            gc.DrawText(f"L{li+1}:{ch}", tx(x_out) + 8, lbl_y)
            y_cur += th
            if li < len(st.diel_um):
                y_cur += st.diel_um[li] * 1e-3

        # Legend strip at bottom
        ly = h - 24
        items = [
            (pal.ferrite, "Ferrite Core"),
            (pal.fr4, f"FR-4 ({pcb_h:.2f} mm)"),
            (pal.pri_cu, f"Primary ({seq.count('P')}L)"),
            (pal.sec_cu, f"Secondary ({seq.count('S')}L)"),
        ]
        if gap > 1e-4:
            items.append((pal.fringe, f"Gap {gap:.2f} mm + Keepout {self._gap_keepout_mm:.2f} mm"))
        lx = 14.0
        gc.SetFont(self._font(gc, 8, False, pal.muted))
        for rgb, lbl in items:
            gc.SetBrush(wx.Brush(wx_col(rgb)))
            gc.SetPen(wx.Pen(wx_col(pal.border), 1))
            gc.DrawRectangle(lx, ly + 1, 11, 11)
            gc.DrawText(lbl, lx + 15, ly)
            tw, _ = gc.GetTextExtent(lbl)
            lx += 28 + tw

    @staticmethod
    def _spec_from_pareto_layout(lay):
        """Approximate drawing parameters for a layout loaded from the DCR vs L Pareto sweep."""
        from types import SimpleNamespace
        plan = lay.params.get("plan", {})
        xs = [v for sg in lay.segs for v in (abs(sg.x1), abs(sg.x2))]
        outer = max(xs) if xs else 10.0
        w = float(plan.get("w", 0.3))
        pitch = w + float(plan.get("s", 0.2))
        turns = int(plan.get("N", 4))
        ax = max(0.5, outer - (turns - 1) * pitch - w / 2.0)
        cu = sum(lay.stackup.cu_um) / max(1, len(lay.stackup.cu_um))
        return SimpleNamespace(turns=turns, w=w, pitch=pitch, ax=ax, cu_um=cu)

    def _draw_inductor_cross_section(self, gc: wx.GraphicsContext, w: int, h: int) -> None:
        pal = self._pal
        lay = self._layout
        st = lay.stackup
        spec = lay.params.get("spec")
        if spec is None:
            spec = self._spec_from_pareto_layout(lay)
        turns_v = getattr(spec, "turns", getattr(spec, "turns_p", 4))
        w_v = getattr(spec, "w", getattr(spec, "w_p", 0.4))
        pitch_v = getattr(spec, "pitch", getattr(spec, "pitch_p", 0.6))
        ax_v = getattr(spec, "ax", getattr(spec, "ax_p", 3.0))
        is_cl = bool(lay.params.get("coreless"))
        gc.SetFont(self._font(gc, 11, True, pal.text))
        if is_cl:
            gc.DrawText(f"PCB Stackup Cross-Section: {st.n}L Coreless Spiral Transformer ({spec.cu_um:.0f} um Cu)", 14, 10)
        else:
            gc.DrawText(f"PCB Stackup Cross-Section: {st.n}L Planar Spiral ({turns_v} turns/L, {spec.cu_um:.0f} um Cu)", 14, 10)
        outer = ax_v + (turns_v - 1) * pitch_v + w_v / 2.0
        pcb_h = st.thickness_mm
        pad_l, pad_r, pad_t, pad_b = 42.0, 42.0, 46.0, 42.0
        sx = (w - pad_l - pad_r) / max(1e-6, 2.2 * outer)
        sy = (h - pad_t - pad_b) / max(1e-6, pcb_h * 2.4)
        scale_x = sx * self._zoom
        scale_y = min(sy, sx * 4.5) * self._zoom
        cx = w / 2.0 + self._pan_x
        cy = h / 2.0 + self._pan_y

        # FR-4 substrate
        gc.SetBrush(wx.Brush(wx.Colour(pal.fr4[0], pal.fr4[1], pal.fr4[2], 180)))
        gc.SetPen(wx.Pen(wx_col(pal.border), 1))
        gc.DrawRectangle(cx - outer * 1.05 * scale_x, cy - 0.5 * pcb_h * scale_y, 2.1 * outer * scale_x, pcb_h * scale_y)

        y_cur = -0.5 * pcb_h
        used = {sg.layer for sg in lay.segs if sg.role == "turn"}
        names = []
        for li in range(st.n):
            th = st.cu_um[li] * 1e-3
            vis_h = max(3.5, th * scale_y)
            y_px = cy + y_cur * scale_y
            if li not in used:
                # unused copper layer of the stackup: thin grey line
                gc.SetPen(wx.Pen(wx_col(pal.border), 1))
                gc.StrokeLine(cx - outer * 1.05 * scale_x, y_px + vis_h / 2.0, cx + outer * 1.05 * scale_x, y_px + vis_h / 2.0)
                y_cur += th + (st.diel_um[li] * 1e-3 if li < len(st.diel_um) else 0.0)
                continue
            names.append(st.names[li])
            col = wx_col(pal.kicad_layers[li % len(pal.kicad_layers)])
            gc.SetBrush(wx.Brush(col))
            gc.SetPen(wx.TRANSPARENT_PEN)
            gc.SetFont(self._font(gc, 8, False, pal.muted))
            gc.DrawText(st.names[li], cx + outer * 1.07 * scale_x, y_px - 3)
            for t in range(spec.turns):
                x0 = spec.ax + t * spec.pitch - spec.w / 2.0
                gc.DrawRectangle(cx + x0 * scale_x, y_px, spec.w * scale_x, vis_h)
                gc.DrawRectangle(cx - (x0 + spec.w) * scale_x, y_px, spec.w * scale_x, vis_h)
            y_cur += th + (st.diel_um[li] * 1e-3 if li < len(st.diel_um) else 0.0)

    # ------------------------------------------------------------------ Top PCB Layers
    def _draw_top_pcb(self, gc: wx.GraphicsContext, w: int, h: int) -> None:
        pal = self._pal
        lay = self._layout
        x0, y0, x1, y1 = lay.bbox(2.0)
        pad = 36.0
        scale = min((w - 2 * pad) / max(1e-6, x1 - x0), (h - 2 * pad - 20) / max(1e-6, y1 - y0)) * self._zoom
        cx = w / 2.0 + self._pan_x
        cy = (h + 12.0) / 2.0 + self._pan_y
        wcx, wcy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

        def tx(x: float) -> float:
            return cx + (x - wcx) * scale

        def ty(y: float) -> float:
            return cy + (y - wcy) * scale

        gc.SetFont(self._font(gc, 11, True, pal.text))
        gc.DrawText(f"Top PCB Preview ({lay.stackup.n}L · {len(lay.segs)} segments · {len(lay.vias)} vias)", 14, 10)

        # Board outline
        gc.SetBrush(wx.Brush(wx.Colour(pal.fr4[0], pal.fr4[1], pal.fr4[2], 70)))
        gc.SetPen(wx.Pen(wx_col(pal.fringe), 2))
        gc.DrawRectangle(tx(x0), ty(y0), (x1 - x0) * scale, (y1 - y0) * scale)

        # Copper tracks (bottom layers drawn first, top last)
        for li in range(lay.stackup.n - 1, -1, -1):
            rgb = pal.kicad_layers[li % len(pal.kicad_layers)]
            col = wx.Colour(rgb[0], rgb[1], rgb[2], 195)
            for s in lay.segs:
                if s.layer != li:
                    continue
                pw = max(1.0, s.w * scale)
                pen = wx.Pen(col, int(round(pw)))
                pen.SetCap(wx.CAP_ROUND)
                gc.SetPen(pen)
                gc.StrokeLine(tx(s.x1), ty(s.y1), tx(s.x2), ty(s.y2))

        # Edge.Cuts core slots
        gc.SetBrush(wx.Brush(wx_col(pal.canvas_bg)))
        gc.SetPen(wx.Pen(wx_col(pal.fringe), 2))
        for c in lay.cutouts:
            if c["kind"] == "rect":
                gc.DrawRectangle(tx(c["x0"]), ty(c["y0"]), (c["x1"] - c["x0"]) * scale, (c["y1"] - c["y0"]) * scale)
            elif c["kind"] == "circle":
                r = c["r"] * scale
                gc.DrawEllipse(tx(c["cx"]) - r, ty(c["cy"]) - r, 2 * r, 2 * r)

        # Vias & terminal pads
        for v in lay.vias:
            r_out = max(2.0, 0.5 * v.dia * scale)
            r_in = max(1.0, 0.5 * v.drill * scale)
            gc.SetBrush(wx.Brush(wx_col(pal.ferrite_edge)))
            gc.SetPen(wx.TRANSPARENT_PEN)
            gc.DrawEllipse(tx(v.x) - r_out, ty(v.y) - r_out, 2 * r_out, 2 * r_out)
            gc.SetBrush(wx.Brush(wx_col(pal.canvas_bg)))
            gc.DrawEllipse(tx(v.x) - r_in, ty(v.y) - r_in, 2 * r_in, 2 * r_in)

    # ------------------------------------------------------------------ DCR vs L trade-off (Pareto)
    def set_pareto(self, data: Optional[Dict]) -> None:
        """data: {"records": [...], "front": [idx...], "selected": idx or None, "title": str, "status": str}."""
        self._pareto = data
        if self._view == VIEW_PARETO:
            self.Refresh()

    @staticmethod
    def _nice_ticks(lo: float, hi: float, n: int = 5) -> List[float]:
        if hi <= lo:
            hi = lo + 1.0
        raw = (hi - lo) / max(1, n)
        mag = 10 ** math.floor(math.log10(raw))
        step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=10 * mag)
        t = math.ceil(lo / step) * step
        out = []
        while t <= hi + 1e-9:
            out.append(t)
            t += step
        return out

    def _draw_pareto(self, gc: wx.GraphicsContext, w: int, h: int) -> None:
        pal = self._pal
        d = self._pareto or {}
        recs = d.get("records") or []
        self._pareto_pts = []
        chart_mode = d.get("chart_mode") or "dcr_vs_l"
        x_key = d.get("x_key") or ("R_dc_mohm" if chart_mode == "footprint_vs_dcr" else "L_plot_uH")
        y_key = d.get("y_key") or ("fw" if chart_mode == "footprint_vs_dcr" else "R_dc_mohm")
        x_label = d.get("x_label") or ("DCR (m\u03a9)" if chart_mode == "footprint_vs_dcr" else "Inductance L (\u00b5H)")
        y_label = d.get("y_label") or ("Footprint (mm)" if chart_mode == "footprint_vs_dcr" else "DCR (m\u03a9)")

        gc.SetFont(self._font(gc, 11, True, pal.text))
        gc.DrawText(d.get("title") or ("Footprint vs DCR Trade-off" if chart_mode == "footprint_vs_dcr" else "DCR vs Inductance Trade-off"), 14, 10)
        if not recs:
            self._draw_centered_msg(gc, w, h, d.get("status") or "Solving trade-off front...")
            return

        front = set(d.get("front") or [])
        sel = d.get("selected")
        cur = d.get("current")  # (x_val, y_val)
        max_dcr = d.get("max_dcr")
        target_l = d.get("target_l")

        xs = [float(r[x_key]) for r in recs]
        ys = [float(r[y_key]) for r in recs]
        if cur:
            xs.append(float(cur[0]))
            ys.append(float(cur[1]))
        if chart_mode == "footprint_vs_dcr" and max_dcr and max_dcr > 0:
            xs.append(float(max_dcr))
        elif chart_mode != "footprint_vs_dcr":
            if max_dcr and max_dcr > 0:
                ys.append(float(max_dcr))
            if target_l and target_l > 0:
                xs.append(float(target_l))

        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        if xmax <= xmin:
            xmax = xmin + 1.0
        if ymax <= ymin:
            ymax = ymin + 1.0

        logx = (chart_mode != "footprint_vs_dcr") and xmin > 0 and xmax / max(1e-9, xmin) > 12.0
        fx = (lambda v: math.log10(max(v, 1e-9))) if logx else (lambda v: v)
        x0v, x1v = fx(xmin), fx(xmax)
        padx = 0.08 * max(1e-9, x1v - x0v)
        x0v, x1v = x0v - padx, x1v + padx
        y0v = 0.0 if chart_mode != "footprint_vs_dcr" else max(0.0, ymin - 0.12 * (ymax - ymin))
        y1v = ymax + 0.12 * (ymax - y0v)

        pad_l, pad_r, pad_t, pad_b = 72.0, 26.0, 70.0, 56.0
        pw, ph = max(10.0, w - pad_l - pad_r), max(10.0, h - pad_t - pad_b)

        def px(v):
            return pad_l + (fx(v) - x0v) / max(1e-12, x1v - x0v) * pw

        def py(v):
            return pad_t + ph - (v - y0v) / max(1e-12, y1v - y0v) * ph

        # Compact legend strip above the plot area (never overlaps data points or axes)
        gc.SetFont(self._font(gc, 8, False, pal.text))
        lx, ly = 14.0, 31.0
        gc.SetPen(wx.TRANSPARENT_PEN)
        gc.SetBrush(wx.Brush(wx.Colour(pal.muted[0], pal.muted[1], pal.muted[2], 130)))
        gc.DrawEllipse(lx, ly + 3, 6, 6)
        lbl1 = "feasible (%d)" % len(recs)
        gc.DrawText(lbl1, lx + 10, ly)
        tw1, _ = gc.GetTextExtent(lbl1)
        lx2 = lx + tw1 + 22
        gc.SetBrush(wx.Brush(wx_col(pal.accent)))
        gc.DrawEllipse(lx2, ly + 2, 8, 8)
        lbl2 = "Pareto front (%d) - click to load" % len(front)
        gc.DrawText(lbl2, lx2 + 12, ly)
        tw2, _ = gc.GetTextExtent(lbl2)
        lx3 = lx2 + tw2 + 24
        gc.SetPen(wx.Pen(wx.Colour(230, 140, 20), 2))
        gc.SetBrush(wx.Brush(wx.Colour(255, 190, 60)))
        gc.DrawRectangle(lx3, ly + 2, 8, 8)
        gc.DrawText("current design", lx3 + 12, ly)

        # Grid and ticks
        gc.SetFont(self._font(gc, 9, False, pal.muted))
        grid_pen = wx.Pen(wx_col(pal.border), 1, wx.PENSTYLE_DOT)
        if logx:
            xt = []
            e = math.floor(math.log10(max(xmin, 1e-9)))
            while 10 ** e <= xmax * 1.0001:
                for m in (1, 2, 5):
                    v = m * 10 ** e
                    if xmin * 0.95 <= v <= xmax * 1.05:
                        xt.append(v)
                e += 1
        else:
            xt = self._nice_ticks(max(0.0, xmin * 0.98), xmax * 1.02)
        for v in xt:
            x = px(v)
            if x < pad_l - 1 or x > pad_l + pw + 1:
                continue
            gc.SetPen(grid_pen)
            gc.StrokeLine(x, pad_t, x, pad_t + ph)
            lab = "%g" % float("%.3g" % v)
            tw, th = gc.GetTextExtent(lab)
            gc.DrawText(lab, x - tw / 2.0, pad_t + ph + 6)
        for v in self._nice_ticks(y0v, y1v):
            y = py(v)
            if y < pad_t - 1 or y > pad_t + ph + 1:
                continue
            gc.SetPen(grid_pen)
            gc.StrokeLine(pad_l, y, pad_l + pw, y)
            lab = "%g" % float("%.4g" % v)
            tw, th = gc.GetTextExtent(lab)
            gc.DrawText(lab, pad_l - tw - 8, y - th / 2.0)

        # Axes
        gc.SetPen(wx.Pen(wx_col(pal.text), 1))
        gc.StrokeLine(pad_l, pad_t, pad_l, pad_t + ph)
        gc.StrokeLine(pad_l, pad_t + ph, pad_l + pw, pad_t + ph)

        # Axis labels (clear of all ticks and legend)
        gc.SetFont(self._font(gc, 9, True, pal.text))
        xl = x_label + (", log scale" if logx else "")
        tw, _ = gc.GetTextExtent(xl)
        gc.DrawText(xl, pad_l + pw / 2.0 - tw / 2.0, h - 22)
        _, th_y = gc.GetTextExtent(y_label)
        gc.DrawText(y_label, 10, max(48.0, pad_t - th_y - 4))

        # Dashed constraint limit lines
        limit_pen = wx.Pen(wx.Colour(210, 72, 56), 1, wx.PENSTYLE_SHORT_DASH)
        target_pen = wx.Pen(wx.Colour(34, 150, 88), 1, wx.PENSTYLE_SHORT_DASH)
        if chart_mode == "footprint_vs_dcr":
            if max_dcr and max_dcr > 0:
                xm = px(float(max_dcr))
                if pad_l <= xm <= pad_l + pw:
                    gc.SetPen(limit_pen)
                    gc.StrokeLine(xm, pad_t, xm, pad_t + ph)
                    gc.SetFont(self._font(gc, 8, True, (210, 72, 56)))
                    lbl = "Max DCR %.0f m\u03a9" % float(max_dcr)
                    tw_l, _ = gc.GetTextExtent(lbl)
                    gc.DrawText(lbl, min(xm + 4, pad_l + pw - tw_l - 4), pad_t + 4)
        else:
            if max_dcr and max_dcr > 0:
                ym = py(float(max_dcr))
                if pad_t <= ym <= pad_t + ph:
                    gc.SetPen(limit_pen)
                    gc.StrokeLine(pad_l, ym, pad_l + pw, ym)
                    gc.SetFont(self._font(gc, 8, True, (210, 72, 56)))
                    lbl = "Max DCR %.0f m\u03a9" % float(max_dcr)
                    gc.DrawText(lbl, pad_l + 6, max(pad_t + 2, ym - 14))
            if target_l and target_l > 0:
                xt_l = px(float(target_l))
                if pad_l <= xt_l <= pad_l + pw:
                    gc.SetPen(target_pen)
                    gc.StrokeLine(xt_l, pad_t, xt_l, pad_t + ph)
                    gc.SetFont(self._font(gc, 8, True, (34, 150, 88)))
                    lbl = "Target L %.2g \u00b5H" % float(target_l)
                    tw_l, _ = gc.GetTextExtent(lbl)
                    gc.DrawText(lbl, min(xt_l + 4, pad_l + pw - tw_l - 4), pad_t + 18)

        # Feasible candidate dots
        gc.SetPen(wx.TRANSPARENT_PEN)
        gc.SetBrush(wx.Brush(wx.Colour(pal.muted[0], pal.muted[1], pal.muted[2], 115)))
        for i, r in enumerate(recs):
            x, y = px(float(r[x_key])), py(float(r[y_key]))
            if i not in front:
                gc.DrawEllipse(x - 2.6, y - 2.6, 5.2, 5.2)
            self._pareto_pts.append((x, y, i, i in front))

        # Pareto front line + markers
        fl = sorted(front, key=lambda i: float(recs[i][x_key]))
        if len(fl) > 1:
            path = gc.CreatePath()
            path.MoveToPoint(px(float(recs[fl[0]][x_key])), py(float(recs[fl[0]][y_key])))
            for i in fl[1:]:
                path.AddLineToPoint(px(float(recs[i][x_key])), py(float(recs[i][y_key])))
            gc.SetPen(wx.Pen(wx_col(pal.accent), 2))
            gc.SetBrush(wx.TRANSPARENT_BRUSH)
            gc.StrokePath(path)
        gc.SetPen(wx.Pen(wx_col(pal.accent), 1))
        gc.SetBrush(wx.Brush(wx_col(pal.accent)))
        for i in fl:
            x, y = px(float(recs[i][x_key])), py(float(recs[i][y_key]))
            gc.DrawEllipse(x - 4.5, y - 4.5, 9.0, 9.0)

        # Selected highlight ring
        if sel is not None and 0 <= sel < len(recs):
            r = recs[sel]
            x, y = px(float(r[x_key])), py(float(r[y_key]))
            gc.SetPen(wx.Pen(wx.Colour(220, 60, 40), 2))
            gc.SetBrush(wx.TRANSPARENT_BRUSH)
            gc.DrawEllipse(x - 9, y - 9, 18, 18)

        # Current design orange diamond
        if cur:
            x, y = px(float(cur[0])), py(float(cur[1]))
            gc.SetPen(wx.Pen(wx.Colour(230, 140, 20), 2))
            gc.SetBrush(wx.Brush(wx.Colour(255, 190, 60)))
            path = gc.CreatePath()
            s = 8.0
            path.MoveToPoint(x, y - s)
            path.AddLineToPoint(x + s, y)
            path.AddLineToPoint(x, y + s)
            path.AddLineToPoint(x - s, y)
            path.CloseSubpath()
            gc.DrawPath(path)
            gc.SetFont(self._font(gc, 9, True, pal.text))
            if chart_mode == "footprint_vs_dcr":
                clbl = "current: %.1f m\u03a9, %.1f mm" % (float(cur[0]), float(cur[1]))
            else:
                clbl = "current: %.2f \u00b5H, %.1f m\u03a9" % (float(cur[0]), float(cur[1]))
            tw_c, th_c = gc.GetTextExtent(clbl)
            # Place the label clear of the marker and of the blue front line: try candidate spots and
            # pick the one whose text box stays farthest from every front segment.
            fl_pts = [(px(float(recs[i][x_key])), py(float(recs[i][y_key]))) for i in
                      sorted(front, key=lambda i: px(float(recs[i][x_key])))]
            segs = list(zip(fl_pts[:-1], fl_pts[1:]))

            def _seg_dist(qx, qy, a, b):
                dx, dy = b[0] - a[0], b[1] - a[1]
                L2 = dx * dx + dy * dy
                t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((qx - a[0]) * dx + (qy - a[1]) * dy) / L2))
                return math.hypot(qx - (a[0] + t * dx), qy - (a[1] + t * dy))

            cands = [
                (x + 14, y - th_c - 10),            # above-right
                (x - 14 - tw_c, y - th_c - 10),     # above-left
                (x + 14, y + 10),                   # below-right
                (x - 14 - tw_c, y + 10),            # below-left
                (x - tw_c / 2.0, y - th_c - 16),    # above-centre
                (x - tw_c / 2.0, y + 16),           # below-centre
            ]
            best_c, best_score = None, -1.0
            for cx_, cy_ in cands:
                if cx_ < pad_l + 3 or cx_ + tw_c > pad_l + pw - 3 or cy_ < pad_t + 3 or cy_ + th_c > pad_t + ph - 3:
                    continue
                samples = [(cx_ + tw_c * fx_, cy_ + th_c * fy_) for fx_ in (0.0, 0.25, 0.5, 0.75, 1.0)
                           for fy_ in (0.0, 0.5, 1.0)]
                score = min([_seg_dist(qx, qy, a, b) for qx, qy in samples for a, b in segs] +
                            [math.hypot(qx - fx_, qy - fy_) for qx, qy in samples for fx_, fy_ in fl_pts] + [99.0])
                if score > best_score + 0.5:
                    best_c, best_score = (cx_, cy_), score
            if best_c is None:
                best_c = (x + 14 if (x + 14 + tw_c < pad_l + pw) else max(pad_l + 4, x - 14 - tw_c),
                          max(pad_t + 4, min(pad_t + ph - th_c - 4, y - th_c - 10)))
            gc.DrawText(clbl, best_c[0], best_c[1])

    def pareto_hit(self, x: float, y: float, radius: float = 11.0) -> Optional[int]:
        """Index of the Pareto-front record nearest to a click, or None."""
        best, bd = None, radius
        for px_, py_, i, on_front in self._pareto_pts:
            if not on_front:
                continue
            dd = math.hypot(px_ - x, py_ - y)
            if dd <= bd:
                best, bd = i, dd
        return best

    # ------------------------------------------------------------------ Loss Breakdown
    def _draw_loss_breakdown(self, gc: wx.GraphicsContext, w: int, h: int) -> None:
        pal = self._pal
        m = self._metrics
        gc.SetFont(self._font(gc, 11, True, pal.text))
        gc.DrawText("Loss Breakdown & Solver Verification", 14, 10)

        bars: List[Tuple[str, float, Tuple[int, int, int]]] = []
        if self._mode == "transformer":
            p_dc = float(m.get("P_cu_dc", 0.0))
            p_ac_extra = max(0.0, float(m.get("P_cu_ac", 0.0)) - p_dc)
            p_fringe = float(m.get("P_fringe", 0.0))
            p_core = float(m.get("P_core", 0.0))
            bars = [
                ("Copper DC (I^2 R_dc)", p_dc, pal.pri_cu),
                ("Copper AC (Skin + Proximity)", p_ac_extra, pal.accent),
                ("Air-Gap Fringing Eddy Loss", p_fringe, pal.fringe),
                ("Ferrite Core Loss (Steinmetz)", p_core, pal.ferrite),
                ("Analytic Total Loss", p_dc + p_ac_extra + p_fringe + p_core, pal.sec_cu),
            ]
            if self._xfemm is not None:
                bars.append(("xfemm 2D FEA Copper Loss", self._xfemm.P_cu_ac_W, pal.ok_fg))
        else:
            p_cu = float(m.get("P_cu_ac", 0.0))
            p_core = float(m.get("P_core", 0.0))
            p_dc = (float(m.get("R_dc_mohm", 0.0)) * 1e-3) * (float(m.get("I_rms", 1.0)) ** 2)
            bars = [
                ("Copper DC Loss", p_dc, pal.pri_cu),
                ("AC Skin + Proximity Loss", max(0.0, p_cu - p_dc), pal.accent),
            ]
            if p_core > 1e-9:
                bars.append(("Ferrite Core Loss (Steinmetz)", p_core, pal.ferrite))
            bars.append(("Total Loss", p_cu + p_core, pal.sec_cu))
            if self._fh_result is not None:
                fh_p = (self._fh_result["R_ac_mohm"] * 1e-3) * (float(m.get("I_rms", 1.0)) ** 2)
                bars.append(("FastHenry 3D PEEC Loss", fh_p, pal.ok_fg))

        max_v = max([v for _, v, _ in bars] + [1e-6])
        x_lbl = 16.0
        x_bar = min(230.0, w * 0.36)
        bar_w_max = max(60.0, w - x_bar - 90.0)
        y = 52.0
        row_h = min(46.0, (h - 90.0) / max(1, len(bars)))

        for label, val, rgb in bars:
            gc.SetFont(self._font(gc, 9, False, pal.text))
            gc.DrawText(label, x_lbl, y + 6)
            bw = max(2.0, (val / max_v) * bar_w_max)
            gc.SetBrush(wx.Brush(wx_col(rgb)))
            gc.SetPen(wx.TRANSPARENT_PEN)
            gc.DrawRoundedRectangle(x_bar, y + 2, bw, row_h * 0.56, 4.0)
            gc.SetFont(self._font(gc, 9, True, pal.text))
            gc.DrawText(f"{val:.3f} W", x_bar + bw + 8, y + 6)
            y += row_h

    # ------------------------------------------------------------------ 2D FEA Field
    def _draw_fea_field(self, gc: wx.GraphicsContext, w: int, h: int) -> None:
        pal = self._pal
        if self._xfemm is None or self._xfemm.field is None:
            self._draw_centered_msg(
                gc, w, h,
                "Click 'Verify with Solver' to run xfemm 2D AC FEA and render the |B| flux map here.",
            )
            return

        fg = self._xfemm.field
        nx, ny = len(fg.xs_mm), len(fg.ys_mm)
        gc.SetFont(self._font(gc, 11, True, pal.text))
        gc.DrawText(
            f"xfemm 2D AC FEA |B| Map · Rac = {self._xfemm.R_ac_total_ref_mohm:.1f} mOhm · Llk = {self._xfemm.L_leak_nH:.1f} nH ({self._xfemm.elapsed_s:.2f} s)",
            14, 10,
        )

        pad_l, pad_r, pad_t, pad_b = 30.0, 88.0, 42.0, 36.0
        pw = max(20.0, w - pad_l - pad_r)
        ph = max(20.0, h - pad_t - pad_b)
        wx_span = max(1e-6, fg.x_max - fg.x_min)
        wy_span = max(1e-6, fg.y_max - fg.y_min)
        scale = min(pw / wx_span, ph / wy_span) * self._zoom
        ox = pad_l + (pw - wx_span * scale) / 2.0 + self._pan_x
        oy = pad_t + (ph - wy_span * scale) / 2.0 + self._pan_y

        def tx(x: float) -> float:
            return ox + (x - fg.x_min) * scale

        def ty(y: float) -> float:
            return oy + (fg.y_max - y) * scale

        cw = (wx_span / max(1, nx - 1)) * scale + 0.8
        ch = (wy_span / max(1, ny - 1)) * scale + 0.8
        bmax = max(1e-6, fg.b_max_mT)
        gc.SetPen(wx.TRANSPARENT_PEN)
        for j in range(ny):
            row = fg.b_mag_mT[j]
            yp = ty(fg.ys_mm[j]) - ch * 0.5
            for i in range(nx):
                r, g, b = _heat_color(math.sqrt(max(0.0, row[i] / bmax)))
                gc.SetBrush(wx.Brush(wx.Colour(r, g, b)))
                gc.DrawRectangle(tx(fg.xs_mm[i]) - cw * 0.5, yp, cw, ch)

        # Overlay ferrite core outline and copper turns crisply
        gc.SetBrush(wx.TRANSPARENT_BRUSH)
        gc.SetPen(wx.Pen(wx.Colour(235, 240, 248, 220), 2))
        for x0, y0, x1, y1 in fg.core_rects:
            gc.DrawRectangle(tx(x0), ty(y1), (x1 - x0) * scale, (y1 - y0) * scale)

        for x0, y0, x1, y1, wnd in fg.cu_rects:
            col = wx_col(pal.pri_cu if wnd == "P" else pal.sec_cu)
            gc.SetBrush(wx.Brush(col))
            gc.SetPen(wx.Pen(wx.Colour(255, 255, 255, 210), 1))
            gc.DrawRectangle(tx(x0), ty(y1), (x1 - x0) * scale, max(3.0, (y1 - y0) * scale))

        # Colorbar on the right
        cb_x = w - 64.0
        cb_y = pad_t + 8.0
        cb_h = max(40.0, h - pad_t - pad_b - 16.0)
        cb_w = 16.0
        n_steps = 36
        gc.SetPen(wx.TRANSPARENT_PEN)
        for k in range(n_steps):
            t = 1.0 - k / max(1, n_steps - 1)
            r, g, b = _heat_color(t)
            gc.SetBrush(wx.Brush(wx.Colour(r, g, b)))
            gc.DrawRectangle(cb_x, cb_y + k * (cb_h / n_steps), cb_w, cb_h / n_steps + 1.0)
        gc.SetBrush(wx.TRANSPARENT_BRUSH)
        gc.SetPen(wx.Pen(wx_col(pal.border), 1))
        gc.DrawRectangle(cb_x, cb_y, cb_w, cb_h)
        gc.SetFont(self._font(gc, 8, False, pal.text))
        gc.DrawText(f"{bmax:.1f} mT", cb_x + cb_w + 5, cb_y - 4)
        gc.DrawText(f"{bmax*0.25:.1f}", cb_x + cb_w + 5, cb_y + cb_h * 0.5 - 5)
        gc.DrawText("0 mT", cb_x + cb_w + 5, cb_y + cb_h - 10)
