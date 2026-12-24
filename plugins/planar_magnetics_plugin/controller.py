"""Headless UI controller for Planar Magnetics KiCad Action Plugin.

Implements every testable UI rule from kicad-current-density/docs/ui_study.md:
- Enter-to-commit numeric field validation with explicit allowed ranges (never silently discards text)
- Deterministic reading-order focus advancement across fields
- Full Undo / Redo stack over immutable EditorState snapshots
- Stackup layer right-click actions (flip P<->S, insert, move up/down, remove)
- Pareto finalist loading into editor
- Unified ViewState snapshot so all exports match the active view
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from .bridge import call_engine


@dataclass(frozen=True)
class FieldSpec:
    """Validation specification & UI metadata for one numeric field."""
    key: str
    label: str
    unit: str
    min_val: float
    max_val: float
    is_int: bool = False
    tooltip: str = ""
    topology: Literal["both", "transformer", "spiral"] = "both"

    def validate(self, raw_text: str) -> Tuple[bool, Optional[float], str]:
        txt = raw_text.strip()
        if not txt:
            return False, None, f"{self.label} cannot be empty (allowed: {self.min_val:g}..{self.max_val:g} {self.unit})."
        try:
            val = float(txt)
        except ValueError:
            return False, None, f"{self.label} must be a number ({self.min_val:g}..{self.max_val:g} {self.unit})."
        if self.is_int and abs(val - round(val)) > 1e-6:
            return False, None, f"{self.label} must be a whole integer ({int(self.min_val)}..{int(self.max_val)})."
        if val < self.min_val or val > self.max_val:
            return False, None, f"{self.label} out of range: enter {self.min_val:g}..{self.max_val:g} {self.unit}."
        return True, (float(int(round(val))) if self.is_int else val), ""


# Reading-order numeric fields (Enter commits and advances along this exact list)
FIELD_SPECS: List[FieldSpec] = [
    FieldSpec("freq_mhz", "Frequency [MHz]", "MHz", 0.05, 30.0, False,
              "Operating switching frequency in MHz (Enter commits & advances).", "both"),
    FieldSpec("copper_oz", "Copper weight [oz]", "oz", 0.5, 10.0, False,
              "PCB copper weight per layer in oz (1 oz = 35.0 um).", "both"),
    # Transformer fields
    FieldSpec("v_pri_v", "Primary voltage [V]", "V", 1.0, 2000.0, False,
              "Peak/nominal primary winding voltage in V.", "transformer"),
    FieldSpec("i_pri_rms_a", "Primary current [A]", "A", 0.01, 500.0, False,
              "Primary RMS current in A.", "transformer"),
    FieldSpec("p_out_w", "Output power [W]", "W", 1.0, 50000.0, False,
              "Rated output power in W (used for efficiency calculation).", "transformer"),
    FieldSpec("turns_p", "Primary turns / layer [#]", "#", 1, 20, True,
              "Integer number of turns on each primary copper layer.", "transformer"),
    FieldSpec("turns_s", "Secondary turns / layer [#]", "#", 1, 20, True,
              "Integer number of turns on each secondary copper layer.", "transformer"),
    FieldSpec("gap_um", "Air gap [um]", "um", 0.0, 5000.0, False,
              "Total center-leg air gap in micrometers (um).", "transformer"),
    # Spiral fields
    FieldSpec("od_mm", "Outer diameter [mm]", "mm", 4.0, 200.0, False,
              "Outer spiral diameter in mm.", "spiral"),
    FieldSpec("layers", "PCB layers [#]", "#", 1, 16, True,
              "Number of series-connected PCB copper layers.", "spiral"),
    FieldSpec("turns", "Turns / layer [#]", "#", 1, 40, True,
              "Number of spiral turns per PCB layer.", "spiral"),
    FieldSpec("trace_width_mm", "Trace width [mm]", "mm", 0.1, 20.0, False,
              "Copper trace width in mm.", "spiral"),
    FieldSpec("trace_gap_mm", "Trace spacing [mm]", "mm", 0.1, 10.0, False,
              "Edge-to-edge trace clearance in mm.", "spiral"),
    FieldSpec("i_rms_a", "Inductor RMS current [A]", "A", 0.01, 200.0, False,
              "RMS current through the spiral inductor in A.", "spiral"),
]

FIELD_SPEC_MAP: Dict[str, FieldSpec] = {fs.key: fs for fs in FIELD_SPECS}


@dataclass(frozen=True)
class EditorState:
    """Immutable snapshot of all editable design parameters (supports 1-step Undo/Redo)."""
    name: str = "E32_3F46_1MHz"
    topology: Literal["transformer", "spiral"] = "transformer"
    core: str = "E32/6/20"
    material: str = "3F46"
    waveform: Literal["sinusoidal", "triangular", "trapezoidal"] = "triangular"
    sequence: Tuple[str, ...] = ("P", "S", "P", "S")
    freq_mhz: float = 1.0
    copper_oz: float = 2.0
    v_pri_v: float = 48.0
    i_pri_rms_a: float = 10.0
    p_out_w: float = 500.0
    turns_p: int = 2
    turns_s: int = 1
    gap_um: float = 100.0
    # Spiral parameters
    shape: Literal["rectangular", "octagonal", "circular"] = "rectangular"
    od_mm: float = 20.0
    layers: int = 2
    turns: int = 5
    trace_width_mm: float = 0.6
    trace_gap_mm: float = 0.3
    i_rms_a: float = 1.5

    def to_payload(self) -> Dict[str, Any]:
        d = asdict(self)
        d["sequence"] = list(self.sequence)
        return d


@dataclass(frozen=True)
class ViewState:
    """Single source of truth for all exports (matches active view per ui_study.md Section 3.1)."""
    editor: EditorState
    selected_finalist_id: Optional[str] = None
    last_report: Optional[Dict[str, Any]] = None

    def to_export_payload(self, export_kind: str, out_path: str) -> Dict[str, Any]:
        p = self.editor.to_payload()
        p["export_kind"] = export_kind
        p["out_path"] = out_path
        return p


def first_line(text: str) -> str:
    for ln in (text or "").splitlines():
        if ln.strip():
            return ln.strip()
    return ""


def format_engine_error(exc: BaseException, action: str) -> str:
    """Turn an engine exception into a clean multi-line diagnostic (never a traceback).

    A via-design error carries a structured via audit (attached by the bridge as
    ``via_audit``); it is expanded into one block per error with its concise fix
    suggestion. Other errors keep their message, with any traceback frames stripped.
    """
    audit = getattr(exc, "via_audit", None)
    if isinstance(audit, dict):
        head = str(exc).split(": [", 1)[0].strip() or "Via design is infeasible"
        lines = [f"{action} blocked — {head}."]
        for e in audit.get("errors") or []:
            lines.append(f"  ✗ [{e.get('code', 'VIA_ERROR')}] {e.get('message', '')}".rstrip())
            if e.get("suggestion"):
                lines.append(f"      Fix: {e['suggestion']}")
        for w in audit.get("warnings") or []:
            lines.append(f"  ⚠ [{w.get('code', 'VIA_WARNING')}] {w.get('message', '')}".rstrip())
        lines.append("  Nothing was written. Adjust the design and export again.")
        return "\n".join(lines)
    msg = str(exc).strip() or type(exc).__name__
    if "Traceback (most recent call last)" in msg:
        msg = [ln for ln in msg.splitlines() if ln.strip()][-1]
    lines = [f"{action} failed — {msg}"]
    if "does not fit" in msg.lower():
        lines.append("  Fix: increase the outer diameter, or reduce turns per layer, trace width, or trace spacing.")
    return "\n".join(lines)


class PluginController:
    """Pure-Python controller backing PlanarMagneticsFrame (100% testable without wx)."""

    def __init__(self, engine_caller: Callable[[str, Optional[Dict[str, Any]]], Dict[str, Any]] = call_engine) -> None:
        self._call = engine_caller
        self.state: EditorState = EditorState()
        self._undo_stack: List[EditorState] = []
        self._redo_stack: List[EditorState] = []
        self.last_report: Optional[Dict[str, Any]] = None
        self.pareto_front: List[Dict[str, Any]] = []
        self.selected_finalist_id: Optional[str] = None
        self.status_message: str = "Ready — press Enter to commit a field, F5 to analyze."
        self.status_kind: Literal["ok", "warn", "error", "info"] = "info"
        self.invalid_fields: Dict[str, str] = {}
        # Structured diagnostic from the last failed analyze/export (e.g. an infeasible via
        # design or a spiral that cannot physically fit); shown in the readout panel.
        self.last_error_detail: Optional[str] = None

    def _push_state(self, new_state: EditorState) -> None:
        if new_state == self.state:
            return
        self._undo_stack.append(self.state)
        self._redo_stack.clear()
        self.state = new_state

    @property
    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    @property
    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        self._redo_stack.append(self.state)
        self.state = self._undo_stack.pop()
        self.invalid_fields.clear()
        self.status_message = "✓ Undid last edit."
        self.status_kind = "ok"
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        self._undo_stack.append(self.state)
        self.state = self._redo_stack.pop()
        self.invalid_fields.clear()
        self.status_message = "✓ Redid edit."
        self.status_kind = "ok"
        return True

    def active_field_order(self) -> List[str]:
        topo = self.state.topology
        return [fs.key for fs in FIELD_SPECS if fs.topology in ("both", topo)]

    def next_field_key(self, current_key: str) -> str:
        order = self.active_field_order()
        if current_key not in order:
            return order[0]
        return order[(order.index(current_key) + 1) % len(order)]

    def commit_numeric_field(self, key: str, raw_text: str) -> Tuple[bool, str]:
        """Validate & commit a numeric field. On error, records inline reason and does not corrupt state."""
        spec = FIELD_SPEC_MAP[key]
        ok, val, err = spec.validate(raw_text)
        if not ok or val is None:
            self.invalid_fields[key] = err
            self.status_message = f"✗ {err}"
            self.status_kind = "error"
            return False, err

        self.invalid_fields.pop(key, None)
        d = asdict(self.state)
        d[key] = int(round(val)) if spec.is_int else float(val)
        self._push_state(EditorState(**d))
        self.status_message = f"✓ {spec.label} set to {d[key]:g} {spec.unit}."
        self.status_kind = "ok"
        return True, ""

    def set_choice(self, key: str, value: Any) -> None:
        d = asdict(self.state)
        d[key] = value
        self._push_state(EditorState(**d))
        self.status_message = f"✓ Updated {key} to {value}."
        self.status_kind = "ok"

    # --- Winding stackup layer list actions (for right-click context menu) ---
    def stackup_flip_layer(self, idx: int) -> None:
        seq = list(self.state.sequence)
        if 0 <= idx < len(seq):
            cur = seq[idx]
            seq[idx] = "S" if cur == "P" else ("P" if cur == "S" else "P")
            self.set_choice("sequence", tuple(seq))

    def stackup_insert_layer(self, idx: int, role: Literal["P", "S", "SHIELD"]) -> None:
        seq = list(self.state.sequence)
        pos = max(0, min(idx, len(seq)))
        seq.insert(pos, role)
        self.set_choice("sequence", tuple(seq))

    def stackup_move_layer(self, idx: int, delta: int) -> None:
        seq = list(self.state.sequence)
        new_idx = idx + delta
        if 0 <= idx < len(seq) and 0 <= new_idx < len(seq):
            seq[idx], seq[new_idx] = seq[new_idx], seq[idx]
            self.set_choice("sequence", tuple(seq))

    def stackup_remove_layer(self, idx: int) -> Tuple[bool, str]:
        seq = list(self.state.sequence)
        if len(seq) <= 2:
            msg = "✗ Stackup needs at least 2 layers (1 Primary and 1 Secondary)."
            self.status_message = msg
            self.status_kind = "warn"
            return False, msg
        if 0 <= idx < len(seq):
            cand = seq[:idx] + seq[idx + 1 :]
            if "P" not in cand or "S" not in cand:
                msg = "✗ Cannot remove last Primary or Secondary layer."
                self.status_message = msg
                self.status_kind = "warn"
                return False, msg
            self.set_choice("sequence", tuple(cand))
            return True, ""
        return False, "Invalid layer index."

    # --- Analysis, Pareto sweep & finalist loading ---
    def load_catalog(self) -> Dict[str, List[str]]:
        return self._call("catalog", {})

    def run_analysis(self) -> Dict[str, Any]:
        if self.invalid_fields:
            first_err = next(iter(self.invalid_fields.values()))
            self.status_message = f"✗ Fix invalid field before analyzing: {first_err}"
            self.status_kind = "error"
            raise ValueError(first_err)
        self.last_error_detail = None
        try:
            res = self._call("analyze", self.state.to_payload())
        except Exception as exc:
            self.last_report = None
            self.last_error_detail = format_engine_error(exc, "Analysis")
            self.status_message = f"✗ Analysis failed: {first_line(self.last_error_detail)}"
            self.status_kind = "error"
            raise
        self.last_report = res["report"]
        base = (
            f"Analyzed {self.state.name}: P_tot={self.last_report['p_total_w']:.3f} W, "
            f"L={self.last_report['l_m_h']*1e6:.2f} uH, SRF={self.last_report['srf_hz']/1e6:.1f} MHz."
        )
        va = self.last_report.get("via_audit") or {}
        errs = list(va.get("errors") or [])
        warns = list(va.get("warnings") or [])
        if self.last_report.get("feasible", True) is False or va.get("feasible", True) is False:
            hint = errs[0].get("suggestion", "") if errs else ""
            self.status_message = (
                f"✗ {base} Via audit INFEASIBLE ({len(errs)} error{'s' if len(errs) != 1 else ''})"
                + (f" — fix: {hint}" if hint else "")
            )
            self.status_kind = "error"
        elif warns:
            self.status_message = (
                f"⚠ {base} Via audit feasible with {len(warns)} warning{'s' if len(warns) != 1 else ''}."
            )
            self.status_kind = "warn"
        else:
            self.status_message = f"✓ {base}" + (" Via audit: feasible." if va else "")
            self.status_kind = "ok"
        return self.last_report

    def run_pareto(self, freqs_mhz: List[float], verify_top_n: int = 0) -> Dict[str, Any]:
        payload = self.state.to_payload()
        payload["freqs_mhz"] = freqs_mhz
        payload["verify_top_n"] = verify_top_n
        res = self._call("sweep", payload)["sweep"]
        self.pareto_front = res["pareto_front"]
        self.status_message = (
            f"✓ Pareto sweep ({res['topology']}): {res['evaluated_count']} evaluated, "
            f"{res['feasible_count']} feasible, {res['pareto_count']} on front."
        )
        self.status_kind = "ok"
        return res

    def load_finalist(self, index: int) -> bool:
        if not (0 <= index < len(self.pareto_front)):
            return False
        cand = self.pareto_front[index]
        p = cand["params"]
        d = asdict(self.state)
        d["name"] = cand["candidate_id"]
        d["topology"] = cand["topology"]
        d["freq_mhz"] = float(p.get("freq_mhz", cand["freq_hz"] / 1e6))
        d["copper_oz"] = float(p.get("copper_oz", d["copper_oz"]))
        if cand["topology"] == "transformer":
            d["core"] = p["core"]
            d["material"] = p["material"]
            d["sequence"] = tuple(p["sequence"])
            d["turns_p"] = int(p["turns_p"])
            d["turns_s"] = int(p["turns_s"])
            d["gap_um"] = float(p["gap_um"])
        else:
            d["shape"] = p["shape"]
            d["od_mm"] = float(p["od_mm"])
            d["layers"] = int(p["layers"])
            d["turns"] = int(p["turns"])
            d["trace_width_mm"] = float(p["trace_width_mm"])
            d["trace_gap_mm"] = float(p["trace_gap_mm"])
            d["i_rms_a"] = float(p.get("i_rms_a", d["i_rms_a"]))
        self.selected_finalist_id = cand["candidate_id"]
        self._push_state(EditorState(**d))
        self.status_message = f"✓ Loaded Pareto finalist {cand['candidate_id']} into editor."
        self.status_kind = "ok"
        return True

    def view_state(self) -> ViewState:
        """Build the single ViewState snapshot used by all export buttons."""
        return ViewState(
            editor=self.state,
            selected_finalist_id=self.selected_finalist_id,
            last_report=self.last_report,
        )

    def export_active_view(self, export_kind: str, out_path: str) -> Dict[str, Any]:
        vs = self.view_state()
        self.last_error_detail = None
        try:
            res = self._call("export", vs.to_export_payload(export_kind, out_path))
        except Exception as exc:
            self.last_error_detail = format_engine_error(exc, f"Export {export_kind}")
            self.status_message = f"✗ Export {export_kind} failed: {first_line(self.last_error_detail)}"
            self.status_kind = "error"
            raise
        self.status_message = f"✓ Exported {export_kind} to {res['written']} ({res['bytes']} bytes)."
        self.status_kind = "ok"
        return res

    def format_report_text(self) -> str:
        r = self.last_report
        if self.last_error_detail and not r:
            return self.last_error_detail
        if not r:
            return "Press Analyze (F5) to compute loss, inductance, capacitance, SRF, and CM EMI."
        via_lines: List[str] = []
        va = r.get("via_audit")
        if isinstance(va, dict):
            errs = list(va.get("errors") or [])
            warns = list(va.get("warnings") or [])
            feasible = bool(va.get("feasible", True)) and r.get("feasible", True) is not False
            if feasible and not warns:
                verdict = "✓ FEASIBLE — no via issues"
            elif feasible:
                verdict = f"⚠ FEASIBLE with {len(warns)} warning{'s' if len(warns) != 1 else ''}"
            else:
                verdict = (
                    f"✗ INFEASIBLE — {len(errs)} error{'s' if len(errs) != 1 else ''}"
                    + (f", {len(warns)} warning{'s' if len(warns) != 1 else ''}" if warns else "")
                )
            via_lines.append(f"  Via audit     : {verdict}")
            try:
                via_lines.append(
                    f"    drill {float(va.get('via_drill_mm', 0)):.2f} mm / pad {float(va.get('via_pad_mm', 0)):.2f} mm, "
                    f"aspect {float(va.get('aspect_ratio', 0)):.1f}:1, "
                    f"{int(va.get('requested_vias', 0))} vias/transition (max fit {int(va.get('max_vias_fit', 0))})"
                )
            except (TypeError, ValueError):
                pass
            for iss in errs + warns:
                is_err = iss.get("severity") == "error"
                mark = "✗" if is_err else "⚠"
                tag = "ERROR" if is_err else "WARN"
                via_lines.append(f"    {mark} [{tag}] {iss.get('code', '')}: {iss.get('message', '')}".rstrip())
                sug = str(iss.get("suggestion", "") or "").strip()
                if sug:
                    via_lines.append(f"        Fix: {sug}")
            if not feasible:
                via_lines.append("    KiCad footprint/board export is blocked until the via errors are fixed.")
        lines = [
            f"Design: {r['name']} ({r['component_type']}) @ {r['freq_hz']/1e6:.3f} MHz",
            f"  L_m / L       : {r['l_m_h']*1e6:8.3f} uH",
            f"  L_lk (1D)     : {r['l_lk_h']*1e9:8.3f} nH",
            f"  R_dc / R_ac   : {r['r_dc_pri_ohm']*1e3:8.2f} / {r['r_ac_pri_ohm']*1e3:.2f} mOhm (F_R={r['fr_pri']:.2f}x)",
            f"  P_cu / P_core : {r['p_cu_total_w']:8.3f} W / {r['p_core_w']:.3f} W",
            f"  P_total       : {r['p_total_w']:8.3f} W"
            + (f"  (Efficiency: {r['efficiency_pct']:.2f}%)" if r.get("efficiency_pct") else ""),
            f"  B_peak        : {r['b_peak_t']*1e3:8.1f} mT  (B_sat margin: {r['b_sat_margin_pct']:.1f}%)",
            f"  C_iw / C_cm   : {r['c_iw_f']*1e12:8.1f} pF / {r['c_cm_f']*1e12:.1f} pF",
            f"  SRF           : {r['srf_hz']/1e6:8.2f} MHz  ({r['srf_hz']/max(r['freq_hz'],1.0):.1f}x f_sw)",
            f"  CM EMI (est.) : {r['cm_emi_dbua_est']:8.1f} dBuA (peak {r['cm_emi_peak_a']*1e3:.1f} mA)",
            f"  Est. dT       : {r['delta_t_est_c']:8.1f} C",
        ]
        # Notes can carry long multi-part text; put each part on its own indented line so the
        # readout stays readable instead of one very long line. Via-audit parts of the notes
        # are dropped here because the structured via audit block lists them in full.
        notes = str(r.get("notes", "") or "")
        parts = [x.strip() for x in notes.split(" | ") if x.strip() and not x.strip().startswith("VIA ")]
        if parts:
            lines.append(f"  Notes         : {parts[0]}")
            for extra in parts[1:]:
                for sub in [y.strip() for y in extra.split("; ") if y.strip()]:
                    lines.append(f"                  {sub}")
        else:
            lines.append("  Notes         :")
        lines[1:1] = via_lines
        if self.last_error_detail:
            # Structured diagnostic of the last failed analyze/export, shown right under
            # the title (and via-audit block) so it is visible without scrolling.
            det_src = self.last_error_detail.splitlines()
            if via_lines:
                # The via-audit block above already lists every via error/warning and its
                # Fix:, so drop the repeated copies from the export/analysis diagnostic and
                # keep only its headline and outcome lines (avoids clipping at minimum size).
                det_src = [ln for ln in det_src
                           if not ln.strip().startswith(("✗ [", "⚠ [", "Fix:"))]
            det = ["  " + ln if ln else ln for ln in det_src]
            lines[1 + len(via_lines):1 + len(via_lines)] = det
        return "\n".join(lines)
