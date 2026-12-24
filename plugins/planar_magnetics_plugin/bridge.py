"""Engine bridge connecting the KiCad plugin to planar_engine (direct import or subprocess worker).

When KiCad's bundled Python has numpy/scipy, imports planar_engine directly in-process.
When KiCad's bundled Python lacks numpy/scipy (e.g. KiCad 10 AppImage python3.11), seamlessly
executes planar_engine via an external Python environment that provides numpy/scipy
(PLANAR_ENGINE_PYTHON, a ``bin/py`` interpreter beside the checkout, or python3 on PATH).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


# Per-action worker timeouts [s]. The spiral Pareto sweep alone takes ~2.5 min on this box.
WORKER_TIMEOUT_S: Dict[str, int] = {"sweep": 600, "verify_em": 300, "scorecard": 300}

_PLUGIN_DIR = Path(__file__).resolve().parent
# When installed via KiCad PCM zip, planar_engine is bundled right inside _PLUGIN_DIR/planar_engine;
# in a repo checkout, it lives two levels up at _ENGINE_ROOT/planar_engine.
_ENGINE_ROOT = (
    _PLUGIN_DIR
    if (_PLUGIN_DIR / "planar_engine").is_dir()
    else (_PLUGIN_DIR.parent if (_PLUGIN_DIR.parent / "planar_engine").is_dir() else _PLUGIN_DIR.parents[1])
)


def _can_import_direct() -> bool:
    try:
        if str(_ENGINE_ROOT) not in sys.path:
            sys.path.insert(0, str(_ENGINE_ROOT))
        import numpy  # noqa: F401
        import scipy  # noqa: F401
        import planar_engine  # noqa: F401
        return True
    except Exception:
        return False


def find_worker_python() -> Optional[str]:
    """Locate a Python interpreter that has planar_engine + numpy/scipy installed."""
    candidates: List[Optional[str]] = [os.environ.get("PLANAR_ENGINE_PYTHON")]
    # Source checkout kept beside a local interpreter directory (e.g. <root>/bin/py).
    roots: List[Path] = []
    for start in (_PLUGIN_DIR, Path.cwd()):
        roots.extend([start, *start.parents])
    for root in roots:
        candidates.append(str(root / "bin" / "py"))
    candidates.append(str(Path.home() / ".local" / "bin" / "py"))
    candidates.extend([shutil.which("python3"), shutil.which("python")])
    seen = set()
    fallback: Optional[str] = None
    for c in candidates:
        if not c or c in seen or not Path(c).exists():
            continue
        seen.add(c)
        if fallback is None:
            fallback = str(c)
        if _python_has_engine_deps(str(c)):
            return str(c)
    return fallback


def _python_has_engine_deps(py: str) -> bool:
    """True if interpreter *py* can import numpy and scipy."""
    try:
        proc = subprocess.run(
            [py, "-c", "import numpy, scipy"],
            capture_output=True,
            timeout=20,
            env={k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")},
        )
    except Exception:
        return False
    return proc.returncode == 0


class EngineDiagnosticError(RuntimeError):
    """Engine failure carrying a clean, user-facing message (never a traceback).

    ``via_audit`` holds the structured via audit dict when the failure was a
    ViaDesignError (infeasible / DRC-violating via configuration).
    """

    def __init__(self, message: str, via_audit: Optional[Dict[str, Any]] = None, error_type: str = "") -> None:
        super().__init__(message)
        self.via_audit = via_audit
        self.error_type = error_type


def _diagnostic_from_exception(exc: BaseException) -> EngineDiagnosticError:
    audit = getattr(exc, "report", None)
    audit_dict = audit.to_dict() if hasattr(audit, "to_dict") and type(exc).__name__ == "ViaDesignError" else None
    return EngineDiagnosticError(str(exc), via_audit=audit_dict, error_type=type(exc).__name__)


def _run_direct(action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return _run_direct_impl(action, payload)
    except EngineDiagnosticError:
        raise
    except Exception as exc:  # ViaDesignError, geometry ValueError, ...
        raise _diagnostic_from_exception(exc) from None


def _run_direct_impl(action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    if str(_ENGINE_ROOT) not in sys.path:
        sys.path.insert(0, str(_ENGINE_ROOT))

    from planar_engine.benchmarks.scorecard import format_scorecard_table, run_scorecard
    from planar_engine.exporters.kicad import (
        export_spiral_kicad_mod,
        export_spiral_kicad_pcb,
        export_transformer_kicad_mod,
        export_transformer_kicad_pcb,
    )
    from planar_engine.exporters.spice import (
        export_spiral_spice_subckt,
        export_transformer_spice_subckt,
    )
    from planar_engine.models.cores import list_cores
    from planar_engine.models.geometry import InterleavedPlanarTransformer, PCBStackup, PlanarSpiralInductor
    from planar_engine.models.materials import list_materials
    from planar_engine.pareto import ParetoSweepConfig, run_pareto_sweep
    from planar_engine.physics.analyzer import analyze_spiral, analyze_transformer
    from planar_engine.solvers import (
        extract_capacitance,
        extract_spiral_em,
        extract_termination_parasitics,
        solve_core_fem,
    )
    from planar_engine.solvers.fastercap import generate_fastercap_deck
    from planar_engine.solvers.fasthenry import (
        generate_spiral_fasthenry_inp,
        generate_transformer_fasthenry_inp,
    )

    def _build_comp(p: Dict[str, Any]):
        topo = p.get("topology", "transformer")
        if topo == "transformer":
            seq = [s.strip().upper() for s in p.get("sequence", ["P", "S", "P", "S"]) if s.strip()]
            return InterleavedPlanarTransformer.from_sequence(
                name=str(p.get("name", "PlanarXfmr")),
                core_name=str(p.get("core", "E32/6/20")),
                material_name=str(p.get("material", "3F46")),
                sequence=seq,
                turns_per_primary_layer=int(p.get("turns_p", 2)),
                turns_per_secondary_layer=int(p.get("turns_s", 1)),
                copper_oz=float(p.get("copper_oz", 2.0)),
                gap_m=float(p.get("gap_um", 100.0)) * 1e-6,
            )
        return PlanarSpiralInductor(
            name=str(p.get("name", "Spiral2L")),
            shape=str(p.get("shape", "rectangular")),
            outer_diameter_m=float(p.get("od_mm", 20.0)) * 1e-3,
            turns_per_layer=int(p.get("turns", 5)),
            trace_width_m=float(p.get("trace_width_mm", 0.6)) * 1e-3,
            trace_spacing_m=float(p.get("trace_gap_mm", 0.3)) * 1e-3,
            stackup=PCBStackup(
                num_layers=int(p.get("layers", 2)),
                copper_oz=float(p.get("copper_oz", 2.0)),
                dielectric_thickness_m=0.2e-3 if int(p.get("layers", 2)) > 2 else 1.5e-3,
            ),
            layers_in_series=True,
        )

    if action == "catalog":
        return {
            "cores": [c for c in list_cores() if c != "AIR"],
            "materials": [m for m in list_materials() if m != "AIR"],
        }

    if action == "analyze":
        comp = _build_comp(payload)
        f_hz = float(payload.get("freq_mhz", 1.0)) * 1e6
        if payload.get("topology", "transformer") == "transformer":
            rep = analyze_transformer(
                comp,
                freq_hz=f_hz,
                v_pri_v=float(payload.get("v_pri_v", 48.0)),
                i_pri_rms_a=float(payload.get("i_pri_rms_a", 10.0)),
                p_out_w=float(payload.get("p_out_w", 500.0)),
                waveform=str(payload.get("waveform", "triangular")),
            )
        else:
            rep = analyze_spiral(
                comp,
                freq_hz=f_hz,
                i_rms_a=float(payload.get("i_rms_a", 2.0)),
            )
        return {"report": rep.to_dict()}

    if action == "sweep":
        topo = str(payload.get("topology", "transformer"))
        freqs = [float(x) for x in payload.get("freqs_mhz", [1.0, 2.0, 3.0])]
        cfg = ParetoSweepConfig(
            topology=topo,
            freqs_mhz=freqs,
            v_pri_v=float(payload.get("v_pri_v", 48.0)),
            i_pri_rms_a=float(payload.get("i_pri_rms_a", 10.0)),
            p_out_w=float(payload.get("p_out_w", 500.0)),
            i_rms_a=float(payload.get("i_rms_a", 1.5)),
            target_l_uh=payload.get("target_l_uh"),
            verify_top_n=int(payload.get("verify_top_n", 0)),
            solver_backend=str(payload.get("solver_backend", "python")),
        )
        res = run_pareto_sweep(cfg)
        return {"sweep": res.to_dict()}

    if action == "verify_em":
        comp = _build_comp(payload)
        f_hz = float(payload.get("freq_mhz", 1.0)) * 1e6
        backend = str(payload.get("solver_backend", "python"))
        out: Dict[str, Any] = {"backend": backend, "topology": payload.get("topology", "transformer")}
        if isinstance(comp, InterleavedPlanarTransformer):
            fem = solve_core_fem(
                comp,
                freq_hz=f_hz,
                v_pri_v=float(payload.get("v_pri_v", 48.0)),
                waveform=str(payload.get("waveform", "triangular")),
                backend=backend,
            )
            term = extract_termination_parasitics(comp, freq_hz=f_hz, backend=backend)
            cap = extract_capacitance(comp, backend=backend)
            out["fem_core"] = {
                "num_triangles": fem.num_triangles,
                "l_m_uh": fem.l_m_fem_h * 1e6,
                "l_lk_2d_nh": (fem.l_lk_2d_fem_h or 0.0) * 1e9,
                "b_avg_mt": fem.b_avg_t * 1e3,
                "b_max_mt": fem.b_max_t * 1e3,
                "k_crowd_loss": fem.k_crowd_loss,
                "p_core_fem_w": fem.p_core_fem_w,
                "notes": fem.notes,
            }
            out["termination"] = {
                "l_term_total_nh": term.l_term_total_h * 1e9,
                "r_term_dc_mohm": term.r_term_dc_ohm * 1e3,
                "r_term_ac_mohm": term.r_term_ac_ohm * 1e3,
                "notes": term.notes,
            }
            out["c_iw_pf"] = (
                cap.mutual_cap_f(0, 1) * 1e12 if cap.cap_matrix_f.shape[0] >= 2 else float(cap.cap_matrix_f[0, 0]) * 1e12
            )
        else:
            peec = extract_spiral_em(comp, freqs_hz=[f_hz], backend=backend)
            cap = extract_capacitance(comp, backend=backend)
            out["peec"] = {
                "l_uh": peec.l_port0_h[0] * 1e6,
                "r_ac_mohm": peec.r_port0_ohm[0] * 1e3,
            }
            out["c_matrix_pf"] = (cap.cap_matrix_f * 1e12).tolist()
        return out

    if action == "export":
        kind = str(payload["export_kind"])
        out_path = Path(payload["out_path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        comp = _build_comp(payload)
        f_hz = float(payload.get("freq_mhz", 1.0)) * 1e6

        if kind == "kicad_mod":
            txt = (
                export_transformer_kicad_mod(comp)
                if isinstance(comp, InterleavedPlanarTransformer)
                else export_spiral_kicad_mod(comp)
            )
            out_path.write_text(txt, encoding="utf-8")
        elif kind == "kicad_pcb":
            txt = (
                export_transformer_kicad_pcb(comp)
                if isinstance(comp, InterleavedPlanarTransformer)
                else export_spiral_kicad_pcb(comp)
            )
            out_path.write_text(txt, encoding="utf-8")
        elif kind == "spice":
            res_sp = (
                export_transformer_spice_subckt(comp)
                if isinstance(comp, InterleavedPlanarTransformer)
                else export_spiral_spice_subckt(comp)
            )
            txt = res_sp[0] if isinstance(res_sp, tuple) else res_sp
            out_path.write_text(txt, encoding="utf-8")
        elif kind == "fasthenry":
            txt = (
                generate_transformer_fasthenry_inp(comp, fmin_hz=0.1 * f_hz, fmax_hz=f_hz)
                if isinstance(comp, InterleavedPlanarTransformer)
                else generate_spiral_fasthenry_inp(comp, fmin_hz=0.1 * f_hz, fmax_hz=f_hz)
            )
            out_path.write_text(txt, encoding="utf-8")
        elif kind == "fastercap":
            lst_path = generate_fastercap_deck(comp, out_path.parent)
            if Path(lst_path) != out_path:
                out_path.write_text(Path(lst_path).read_text(encoding="utf-8"), encoding="utf-8")
        elif kind == "json":
            rep = _run_direct("analyze", payload)["report"]
            out_path.write_text(json.dumps({"view_state": payload, "report": rep}, indent=2), encoding="utf-8")
        elif kind == "scorecard":
            rows = run_scorecard(use_field_solvers=bool(payload.get("use_field_solvers", True)), solver_backend=str(payload.get("solver_backend", "python")))
            out_path.write_text(format_scorecard_table(rows), encoding="utf-8")
        else:
            raise ValueError(f"Unknown export kind: {kind}")

        return {"written": str(out_path), "bytes": out_path.stat().st_size}

    raise ValueError(f"Unknown bridge action: {action}")


def call_engine(action: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Invoke a planar_engine action directly or via subprocess worker if numpy/scipy is unavailable."""
    data = payload or {}
    if _can_import_direct():
        return _run_direct(action, data)

    py = find_worker_python()
    if not py:
        raise RuntimeError(
            "planar_engine requires numpy/scipy; set PLANAR_ENGINE_PYTHON to your pcbmag Python binary."
        )
    req = json.dumps({"action": action, "payload": data})
    code = (
        f"import json, sys; sys.path.insert(0, {str(_ENGINE_ROOT)!r}); "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r}); "
        "from planar_magnetics_plugin.bridge import _run_direct, EngineDiagnosticError; "
        "req = json.loads(sys.stdin.read());\n"
        "try:\n    print(json.dumps({'ok': True, 'result': _run_direct(req['action'], req['payload'])}))\n"
        "except EngineDiagnosticError as exc:\n    print(json.dumps({'ok': False, 'message': str(exc), 'via_audit': exc.via_audit, 'error_type': exc.error_type}))\n"
    )
    clean_env = {
        k: v for k, v in os.environ.items()
        if k not in ("PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH", "LD_PRELOAD")
    }
    try:
        proc = _run_worker(py, code, req, clean_env, WORKER_TIMEOUT_S.get(action, 120))
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"'{action}' did not finish within {WORKER_TIMEOUT_S.get(action, 120)} s; try fewer frequencies."
        ) from None
    return _worker_result(proc)


def _run_worker(py: str, code: str, req: str, clean_env: Dict[str, str], timeout: int) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(
        [py, "-c", code],
        input=req,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=clean_env,
    )


def _worker_result(proc: "subprocess.CompletedProcess[str]") -> Dict[str, Any]:
    if proc.returncode != 0:
        # Worker crashed before it could report: keep only the final exception line, never the traceback.
        lines = [ln for ln in (proc.stderr or proc.stdout).strip().splitlines() if ln.strip()]
        raise EngineDiagnosticError(f"Engine worker failed: {lines[-1] if lines else 'unknown error'}")
    data = json.loads(proc.stdout)
    if isinstance(data, dict) and data.get("ok") is False:
        raise EngineDiagnosticError(
            str(data.get("message", "engine error")),
            via_audit=data.get("via_audit"),
            error_type=str(data.get("error_type", "")),
        )
    if isinstance(data, dict) and data.get("ok") is True and "result" in data:
        return data["result"]
    return data
