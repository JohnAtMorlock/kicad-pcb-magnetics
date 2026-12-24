"""Milestone 2 tests: KiCad Action Plugin UI controller, WCAG theme, installer, and live KiCad 10 wx GUI."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PLUGIN_PARENT = Path(__file__).resolve().parents[1] / "plugins"


def _kicad_python() -> str | None:
    """KiCad-bundled Python: KICAD_PYTHON env var, a bin/kpy beside the checkout, ~/.local/bin/kpy."""
    import os

    cands = [os.environ.get("KICAD_PYTHON")]
    here = Path(__file__).resolve().parent
    for root in [here, *here.parents]:
        cands.append(str(root / "bin" / "kpy"))
    cands.append(str(Path.home() / ".local" / "bin" / "kpy"))
    for c in cands:
        if c and Path(c).exists():
            return str(c)
    return None
if str(PLUGIN_PARENT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_PARENT))

from install_plugin import install_plugin
from planar_magnetics_plugin import PlanarMagneticsActionPlugin
from planar_magnetics_plugin.controller import FIELD_SPECS, PluginController
from planar_magnetics_plugin.theme import contrast_ratio, system_palette


def test_theme_palette_wcag_contrast_light_and_dark():
    for bg, fg, dark in [
        ((245, 245, 245), (20, 20, 20), False),
        ((30, 32, 36), (232, 232, 232), True),
    ]:
        pal = system_palette(bg, fg, dark=dark)
        assert contrast_ratio(pal["bg"], pal["fg"]) >= 4.5
        assert contrast_ratio(pal["bg"], pal["ok"]) >= 4.5
        assert contrast_ratio(pal["bg"], pal["error"]) >= 4.5
        assert contrast_ratio(pal["bg"], pal["warn"]) >= 4.5
        assert contrast_ratio(pal["invalid_bg"], pal["invalid_fg"]) >= 4.5
        assert contrast_ratio(pal["solve_bg"], pal["solve_fg"]) >= 4.5


def test_controller_enter_to_commit_validation_and_focus_order():
    ctrl = PluginController()

    # Valid commit updates state and enables Undo
    ok, err = ctrl.commit_numeric_field("freq_mhz", "2.5")
    assert ok and err == ""
    assert ctrl.state.freq_mhz == 2.5
    assert ctrl.can_undo

    # Invalid input does NOT overwrite state and records inline error
    ok, err = ctrl.commit_numeric_field("freq_mhz", "-10")
    assert not ok and "out of range" in err.lower()
    assert ctrl.state.freq_mhz == 2.5
    assert "freq_mhz" in ctrl.invalid_fields

    # Non-integer rejected on integer field
    ok, err = ctrl.commit_numeric_field("turns_p", "2.5")
    assert not ok and "integer" in err.lower()

    # Reading-order focus wrap
    order = ctrl.active_field_order()
    assert ctrl.next_field_key(order[0]) == order[1]
    assert ctrl.next_field_key(order[-1]) == order[0]

    # Undo & Redo
    assert ctrl.undo()
    assert ctrl.state.freq_mhz == 1.0
    assert ctrl.can_redo
    assert ctrl.redo()
    assert ctrl.state.freq_mhz == 2.5


def test_controller_stackup_context_menu_actions():
    ctrl = PluginController()
    assert ctrl.state.sequence == ("P", "S", "P", "S")
    ctrl.stackup_flip_layer(0)
    assert ctrl.state.sequence == ("S", "S", "P", "S")
    ctrl.stackup_insert_layer(0, "SHIELD")
    assert ctrl.state.sequence[0] == "SHIELD"
    ctrl.stackup_move_layer(0, 1)
    assert ctrl.state.sequence[1] == "SHIELD"
    ok, _ = ctrl.stackup_remove_layer(1)
    assert ok and "SHIELD" not in ctrl.state.sequence

    # Guardrail: cannot remove last Primary layer
    ctrl.set_choice("sequence", ("P", "S"))
    ok, msg = ctrl.stackup_remove_layer(0)
    assert not ok and "at least 2" in msg.lower()


def test_controller_analysis_pareto_and_unified_viewstate_exports(tmp_path: Path):
    ctrl = PluginController()
    rep = ctrl.run_analysis()
    assert rep["p_total_w"] > 0.0
    assert "L_m / L" in ctrl.format_report_text()

    sw = ctrl.run_pareto(freqs_mhz=[1.0, 2.0], verify_top_n=0)
    assert sw["pareto_count"] >= 1
    assert ctrl.load_finalist(0)
    assert ctrl.selected_finalist_id == ctrl.pareto_front[0]["candidate_id"]

    # Unified ViewState exports all match the active view
    vs = ctrl.view_state()
    assert vs.editor.name == ctrl.selected_finalist_id

    for kind, ext in [
        ("kicad_mod", ".kicad_mod"),
        ("kicad_pcb", ".kicad_pcb"),
        ("spice", ".lib"),
        ("fasthenry", ".inp"),
        ("fastercap", ".lst"),
        ("json", ".json"),
        ("scorecard", ".md"),
    ]:
        out = tmp_path / f"active{ext}"
        res = ctrl.export_active_view(kind, str(out))
        assert out.exists() and res["bytes"] > 50


def test_plugin_metadata_and_installer(tmp_path: Path):
    plug = PlanarMagneticsActionPlugin()
    plug.defaults()
    assert "Planar Magnetics" in plug.name
    assert plug.show_toolbar_button is True

    dest = install_plugin(tmp_path, symlink=False, dry_run=False)
    assert (dest / "__init__.py").exists()
    assert (dest / "dialog.py").exists()
    assert (dest / "controller.py").exists()


@pytest.mark.skipif(
    not (_kicad_python() and shutil.which("xvfb-run")),
    reason="KiCad 10 kpy or xvfb-run not available on this host",
)
def test_live_kicad10_wxpython_dialog_under_xvfb():
    script = (
        "import sys; sys.path.insert(0, %r); "
        "import wx, pcbnew; "
        "from planar_magnetics_plugin.dialog import PlanarMagneticsFrame; "
        "app = wx.App(False); f = PlanarMagneticsFrame(); f.Show(); "
        "f._num_ctrls['freq_mhz'].SetValue('2.0'); f._on_field_enter('freq_mhz'); "
        "assert f.ctrl.state.freq_mhz == 2.0; "
        "f.on_analyze(); assert f.ctrl.last_report['p_total_w'] > 0; "
        "f.Destroy(); print('LIVE_WX_OK')"
    ) % str(PLUGIN_PARENT)
    env = dict(os.environ, PLANAR_MAGNETICS_NO_AUTOREGISTER="1", PLANAR_ENGINE_PYTHON=sys.executable)
    proc = subprocess.run(
        ["xvfb-run", "-a", _kicad_python(), "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "LIVE_WX_OK" in proc.stdout
