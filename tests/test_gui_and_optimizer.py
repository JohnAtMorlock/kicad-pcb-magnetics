"""Targeted tests for the goal-first Planar Magnetics GUI, solvers, packaging, dependencies, and KiCad 10 DRC."""
import ast
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
PLUGINS = os.path.join(ROOT, "plugins")
for p in (SRC, PLUGINS):
    if p not in sys.path:
        sys.path.insert(0, p)

from planar_mag import component, geometries, geometry, kicad_gen, spiral_solver
from planar_mag.presets import Rating

STDLIB = set(getattr(sys, "stdlib_module_names", ()))
ALLOWED_THIRD_PARTY = {"wx", "pcbnew"}

try:
    import wx as _wx_check  # noqa: F401
    _HAS_WX = True
except Exception:
    _HAS_WX = False

try:
    import pcbnew as _pcbnew_check  # noqa: F401
    _HAS_PCBNEW = True
except Exception:
    _HAS_PCBNEW = False


def _imports(path):
    tree = ast.parse(open(path, encoding="utf-8").read(), path)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mods.add(node.module.split(".")[0])
    return mods


class TestDependenciesAndPackaging(unittest.TestCase):
    def test_only_stdlib_wx_pcbnew(self):
        offenders = {}
        targets = [os.path.join(PLUGINS, "planar_mag"), os.path.join(SRC, "planar_mag")]
        for base in targets:
            for root, dirs, files in os.walk(base):
                dirs[:] = [d for d in dirs if d != "__pycache__"]
                for f in files:
                    if f.endswith(".py"):
                        path = os.path.join(root, f)
                        bad = {m for m in _imports(path) if m not in STDLIB and m not in ALLOWED_THIRD_PARTY
                               and m not in ("planar_mag", "planar_magnetics_action")}
                        if bad:
                            offenders[os.path.relpath(path, ROOT)] = sorted(bad)
        self.assertEqual(offenders, {})

    def test_plugins_folder_is_self_contained(self):
        self.assertTrue(os.path.isdir(os.path.join(PLUGINS, "planar_mag", "ui")))
        for root, dirs, files in os.walk(os.path.join(SRC, "planar_mag")):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for f in files:
                if f.endswith(".py"):
                    rel = os.path.relpath(os.path.join(root, f), SRC)
                    a = open(os.path.join(SRC, rel), encoding="utf-8").read()
                    b = open(os.path.join(PLUGINS, rel), encoding="utf-8").read()
                    self.assertEqual(a, b, f"plugins/{rel} differs from src/{rel} (run scripts_build_pcm.py)")


@unittest.skipUnless(_HAS_PCBNEW, "pcbnew (KiCad Python) required for DRC export tests")
class TestGoalFirstSolversAndDRC(unittest.TestCase):
    def _drc_zero(self, lay, clearance=0.15):
        with tempfile.TemporaryDirectory() as td:
            pcb = os.path.join(td, "test.kicad_pcb")
            kicad_gen.write_kicad_pcb(lay, pcb, board_margin=2.5, clearance=clearance, edge_clearance=0.3)
            drc = kicad_gen.run_drc(pcb)
            self.assertEqual(drc["violations"], 0, f"DRC violations: {drc.get('by_type')}")
            self.assertEqual(drc["unconnected"], 0)

    def test_spiral_solve_footprint_and_drc(self):
        base = geometry.IndSpec(shape="rect", n_layers=4, turns=4, w=0.3, pitch=0.45, ax=3.0, ay=3.0,
                                cu_um=70.0, clearance=0.15, layers=(0, 1, 2, 3), stack_n=4)
        rt = Rating(f_Hz=1e6, I_rms=2.0)
        fw, fh, dl_recs, best = spiral_solver.solve_footprint(base, rt, "air", "none", 2.0, 200.0, "rect", 0.127)
        fp_recs, fp_front = spiral_solver.footprint_vs_dcr_front(base, rt, "air", "none", 2.0, "rect", 0.127, fw, seed_best=best)
        self.assertTrue(len(fp_front) >= 2)
        self.assertIsNotNone(best)
        lay = geometry.build_spiral_inductor(best["spec"])
        self._drc_zero(lay, clearance=0.15)

    def test_circular_spiral_solve_inductance_and_drc(self):
        base = geometry.IndSpec(shape="circle", n_layers=4, turns=4, w=0.3, pitch=0.45, ax=3.0, ay=3.0,
                                cu_um=70.0, clearance=0.15, layers=(0, 1, 2, 3), stack_n=4)
        rt = Rating(f_Hz=1e6, I_rms=2.0)
        recs = spiral_solver.sweep_footprint(base, rt, "sheet", "top", 14.0, 14.0, "circle", 0.127)
        best = spiral_solver.best_under_dcr(recs, 250.0)
        self.assertIsNotNone(best)
        self.assertLessEqual(best["R_dc_mohm"], 250.0 + 1e-6)
        lay = geometry.build_spiral_inductor(best["spec"])
        self._drc_zero(lay, clearance=0.15)

    def test_gapped_core_inductor_solver_and_drc(self):
        base = geometry.IndSpec(shape="rect", n_layers=4, turns=4, w=0.3, pitch=0.45, ax=3.0, ay=3.0,
                                cu_um=70.0, clearance=0.15, layers=(0, 1, 2, 3), stack_n=4)
        rt = Rating(f_Hz=1e6, I_rms=2.0)
        best, recs, front = spiral_solver.solve_core_inductor(base, rt, 10.0, 100.0, "Auto", "3F46", 0.127)
        self.assertIsNotNone(best)
        self.assertTrue(len(front) >= 1)
        lay = geometry.build_spiral_inductor(best["spec"])
        self._drc_zero(lay, clearance=0.15)

    def test_planar_core_transformer_solver_and_drc(self):
        base = geometry.XfmrSpec(core="E22/6/16", sequence="PSPS", n_p=2, w_p=1.5, pitch_p=1.7, cu_um=70.0, clearance=0.15)
        rt = Rating(f_Hz=1e6, I_rms=2.0)
        best, recs, front = spiral_solver.solve_planar_transformer(
            base, rt, 4, 1, 20.0, 120.0, 25.0, "Auto", "Auto", 0.127, 0.15, 70.0, 4
        )
        self.assertIsNotNone(best)
        self.assertGreater(best["Lm_uH"], 15.0)
        lay = geometry.build_transformer(best["spec"])
        self._drc_zero(lay, clearance=0.15)

    def test_coreless_spiral_transformer_solver_and_drc(self):
        base = geometry.CorelessXfmrSpec(n_layers=4, turns_p=4, turns_s=2, cu_um=70.0, clearance=0.15,
                                         layers=(0, 1, 2, 3), stack_n=4)
        rt = Rating(f_Hz=2e6, I_rms=2.0)
        best, fp_recs, fp_front, dl_recs, dl_front = spiral_solver.solve_coreless_transformer(
            base, rt, 2, 1, 1.0, 250.0, "none", 0.127
        )
        self.assertIsNotNone(best)
        self.assertGreater(best["Lm_uH"], 0.5)
        self.assertGreater(best["k_coupling"], 0.7)
        lay = geometry.build_coreless_transformer(best["spec"])
        self._drc_zero(lay, clearance=0.15)


@unittest.skipUnless(_HAS_WX, "wxPython (KiCad Python) required for GUI tests")
class TestGoalFirstGUIWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import wx
        cls.app = wx.App.Get() or wx.App(False)

    def setUp(self):
        from planar_mag.ui.dialog import PlanarMagneticsFrame
        self.frame = PlanarMagneticsFrame(dark=False)

    def tearDown(self):
        if self.frame:
            self.frame.Destroy()
            self.frame = None

    def test_inductor_only_landing_chooser_and_back_button(self):
        # v1 lands directly on the Inductor Geometry Chooser
        self.assertEqual(self.frame._step, "geometry")
        self.assertEqual(self.frame._branch, "inductor")
        self.assertFalse(self.frame._step1_panel.IsShown())
        self.assertTrue(self.frame._step2_panel.IsShown())
        self.assertTrue(self.frame._ind_cards_panel.IsShown())
        self.assertFalse(self.frame._xfmr_cards_panel.IsShown())
        self.assertEqual(self.frame.step2_title.GetLabel(), "Choose Inductor Geometry")
        # No orphaned Back button on the landing chooser
        self.assertFalse(hasattr(self.frame, "btn_step2_back"))
        labels = [w.GetLabel() for w in self.frame._step2_panel.GetChildren() if hasattr(w, "GetLabel")]
        self.assertFalse(any("Back" in l for l in labels), labels)
        # Legacy "start" / transformer entry points stay on the inductor chooser
        self.frame.show_step("start")
        self.assertEqual(self.frame._step, "geometry")
        self.frame.choose_branch("transformer")
        self.assertEqual(self.frame._branch, "inductor")
        self.assertFalse(self.frame._xfmr_cards_panel.IsShown())

        # Designer keeps <- Back, which returns to the geometry chooser; breadcrumb is the geometry name
        self.frame.choose_geometry("square")
        self.frame.wait_for_solve(30.0)
        self.assertEqual(self.frame._step, "designer")
        self.assertIn("Back", self.frame.btn_back.GetLabel())
        self.assertEqual(self.frame.breadcrumb_lbl.GetLabel(), "Rectangular Spiral")
        self.frame.show_step("geometry")
        self.assertEqual(self.frame._step, "geometry")
        self.assertTrue(self.frame._step2_panel.IsShown())
        self.frame.choose_geometry("core")
        self.frame.wait_for_solve(30.0)
        self.assertEqual(self.frame.breadcrumb_lbl.GetLabel(), "Gapped Planar Core (E / ER / PQ)")

    def test_inductor_solve_footprint_chart_toggle_and_solve_inductance(self):
        self.frame.choose_geometry("square")
        self.frame.wait_for_solve(30.0)
        self.assertEqual(self.frame._step, "designer")
        self.assertEqual(self.frame._goal_mode, "solve_footprint")
        self.assertEqual(self.frame._chart_mode, "footprint_vs_dcr")
        self.assertTrue(self.frame._chart_toggle_panel.IsShown())
        self.assertIsNotNone(self.frame._layout)

        # Toggle between Footprint vs DCR and DCR vs L
        self.frame.set_chart_mode("dcr_vs_l")
        self.assertEqual(self.frame._chart_mode, "dcr_vs_l")
        self.frame.set_chart_mode("footprint_vs_dcr")
        self.assertEqual(self.frame._chart_mode, "footprint_vs_dcr")

        # Switch to Solve Inductance
        self.frame.set_goal_mode("solve_inductance")
        self.frame.wait_for_solve(30.0)
        self.assertEqual(self.frame._goal_mode, "solve_inductance")
        self.assertEqual(self.frame._chart_mode, "dcr_vs_l")
        self.assertIsNotNone(self.frame._layout)

        # Primary button standalone label
        self.assertEqual(self.frame.btn_primary.GetLabel(), "Save .kicad_pcb")

    def test_coreless_transformer_and_loss_report_dialog(self):
        self.frame.choose_geometry("coreless_spiral")
        self.frame.wait_for_solve(30.0)
        self.assertIsNotNone(self.frame._layout)
        self.assertTrue(self.frame._chart_toggle_panel.IsShown())

        # Standalone Loss Report dialog
        dlg = self.frame.open_loss_report()
        try:
            self.assertEqual(len(dlg.cards), 6)
            dlg.f_MHz.set_value(2.0, notify=True)
            self.assertAlmostEqual(dlg.frequency_hz, 2.0e6)
            self.assertFalse(hasattr(dlg, "note_lbl"))
            # Unit conversion: switching the dropdown keeps the physical frequency
            for unit, shown, hz in (("kHz", 2000.0, 2.0e6), ("Hz", 2.0e6, 2.0e6), ("MHz", 2.0, 2.0e6)):
                dlg.set_frequency_unit(unit)
                self.assertAlmostEqual(dlg.f_field.value, shown)
                self.assertAlmostEqual(dlg.frequency_hz, hz)
            # Enter in the Frequency box applies value x selected unit
            dlg.set_frequency_unit("kHz")
            dlg.f_field.set_value(500.0, notify=True)
            self.assertAlmostEqual(dlg.frequency_hz, 500e3)
            dlg.set_frequency_unit("Hz")
            dlg.f_field.set_value(250000.0, notify=True)
            self.assertAlmostEqual(dlg.frequency_hz, 250e3)
            self.assertAlmostEqual(self.frame._rating.f_Hz, 250e3)
        finally:
            dlg.Destroy()

    def test_place_on_board_label_when_kicad_board_open(self):
        import pcbnew
        from planar_mag.ui.dialog import PlanarMagneticsFrame
        board = pcbnew.BOARD()
        f2 = PlanarMagneticsFrame(board=board, dark=False)
        try:
            self.assertEqual(f2.btn_primary.GetLabel(), "Place on Board")
        finally:
            f2.Destroy()


@unittest.skipUnless(_HAS_WX, "wxPython (KiCad Python) required for GUI tests")
class TestBoardLockUnitsAndParetoDensity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import wx
        cls.app = wx.App.Get() or wx.App(False)

    def test_board_constraints_locked_with_board_and_editable_standalone(self):
        import pcbnew
        from planar_mag.ui.dialog import PlanarMagneticsFrame
        f = PlanarMagneticsFrame(dark=False)
        try:
            self.assertFalse(f._board_constraints_locked)
            for c in (f.ch_stack_n, f.ch_cu_oz, f.fld_min_w.ctrl, f.fld_min_s.ctrl):
                self.assertTrue(c.IsEnabled())
        finally:
            f.Destroy()
        path = os.path.join(ROOT, "examples", "inductor_25mm_8L_2oz.kicad_pcb")
        board = pcbnew.LoadBoard(path)
        f2 = PlanarMagneticsFrame(board=board, dark=False)
        try:
            self.assertTrue(f2._board_constraints_locked)
            for c in (f2.ch_stack_n, f2.ch_cu_oz, f2.fld_min_w.ctrl, f2.fld_min_s.ctrl):
                self.assertFalse(c.IsEnabled())
            self.assertTrue(f2._layer_checks)
            for cb in f2._layer_checks:
                self.assertTrue(cb.IsEnabled())
            self.assertEqual(f2.btn_primary.GetLabel(), "Place on Board")
        finally:
            f2.Destroy()

    def test_loss_report_unit_dropdowns_and_defaults(self):
        from planar_mag.ui.dialog import PlanarMagneticsFrame
        f = PlanarMagneticsFrame(dark=False)
        try:
            f.choose_geometry("square")
            f.wait_for_solve(30.0)
            dlg = f.open_loss_report()
            try:
                self.assertEqual([dlg.ch_freq_unit.GetString(i) for i in range(dlg.ch_freq_unit.GetCount())],
                                 ["Hz", "kHz", "MHz"])
                for ch in (dlg.ch_irms_unit, dlg.ch_ipk_unit):
                    self.assertEqual([ch.GetString(i) for i in range(ch.GetCount())], ["mA", "A", "kA"])
                self.assertEqual([dlg.ch_tamb_unit.GetString(i) for i in range(dlg.ch_tamb_unit.GetCount())],
                                 ["°C", "K"])
                self.assertEqual(dlg.ch_freq_unit.GetStringSelection(), "MHz")
                self.assertEqual(dlg.ch_irms_unit.GetStringSelection(), "A")
                self.assertEqual(dlg.ch_ipk_unit.GetStringSelection(), "A")
                self.assertEqual(dlg.ch_tamb_unit.GetStringSelection(), "°C")
                # Switching current / temperature units keeps the physical value
                i0 = dlg._i_rms_a
                dlg.set_current_unit("rms", "mA")
                self.assertAlmostEqual(dlg.I_rms.value, i0 * 1e3, places=3)
                dlg.set_current_unit("rms", "A")
                t0 = dlg._t_amb_c
                dlg.set_temp_unit("K")
                self.assertAlmostEqual(dlg.T_amb.value, t0 + 273.15, places=2)
                dlg.set_temp_unit("°C")
                self.assertAlmostEqual(dlg.T_amb.value, t0, places=2)
            finally:
                dlg.Destroy()
        finally:
            f.Destroy()

    def test_smooth_pareto_front_density_and_speed(self):
        import time
        for nl in (4, 8):
            base = geometry.IndSpec(shape="rect", n_layers=nl, turns=4, w=0.3, pitch=0.45, ax=3.0, ay=3.0,
                                    cu_um=70.0, clearance=0.15, layers=tuple(range(nl)), stack_n=nl)
            rt = Rating(f_Hz=1e6, I_rms=2.0)
            t0 = time.perf_counter()
            fw, fh, _, best = spiral_solver.solve_footprint(base, rt, "air", "none", 2.0, 200.0, "rect", 0.127)
            fp_recs, fp_front = spiral_solver.footprint_vs_dcr_front(base, rt, "air", "none", 2.0, "rect", 0.127,
                                                                    fw, seed_best=best)
            b = best
            ok = [fp_recs[i] for i in fp_front if fp_recs[i]["R_dc_mohm"] <= 200.0]
            if ok:
                b = min(ok, key=lambda r: (r["fw"], r["R_dc_mohm"]))
            dl = spiral_solver.sweep_footprint(base, rt, "air", "none", b["fw"], b["fh"], "rect", 0.127)
            dt_fp = time.perf_counter() - t0
            t1 = time.perf_counter()
            dl25 = spiral_solver.sweep_footprint(base, rt, "air", "none", 25.0, 25.0, "rect", 0.127)
            dt_l = time.perf_counter() - t1
            self.assertGreaterEqual(len(fp_front), 15, f"{nl}L Footprint vs DCR front")
            self.assertGreaterEqual(len(spiral_solver.pareto_front(dl)), 15, f"{nl}L DCR vs L front")
            self.assertGreaterEqual(len(spiral_solver.pareto_front(dl25)), 15, f"{nl}L Solve Inductance front")
            self.assertLess(dt_fp, 1.0, f"{nl}L Solve Footprint sweep took {dt_fp:.3f}s")
            self.assertLess(dt_l, 1.0, f"{nl}L Solve Inductance sweep took {dt_l:.3f}s")



@unittest.skipUnless(_HAS_WX and _HAS_PCBNEW, "wxPython + pcbnew (KiCad Python) required")
class TestFootprintLibraryAndPlacement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import wx
        cls.app = wx.App.Get() or wx.App(False)

    def _frame(self, board):
        from planar_mag.ui.dialog import PlanarMagneticsFrame
        f = PlanarMagneticsFrame(board=board, dark=False)
        f.choose_geometry("square")
        f.wait_for_solve(30.0)
        return f

    def test_save_to_library_excludes_from_bom(self):
        import pcbnew
        board = pcbnew.LoadBoard(os.path.join(ROOT, "examples", "inductor_25mm_8L_2oz.kicad_pcb"))
        f = self._frame(board)
        try:
            name = f.suggested_footprint_name()
            self.assertTrue(name.startswith("L_RectSpiral_"), name)
            self.assertTrue(name.endswith("_8L"), name)
            with tempfile.TemporaryDirectory() as td:
                path = f.save_to_library(os.path.join(td, "PlanarInductors"), name)
                self.assertTrue(os.path.isfile(path), path)
                self.assertTrue(path.endswith(".pretty" + os.sep + name + ".kicad_mod") or path.endswith(name + ".kicad_mod"))
                self.assertIn("(attr exclude_from_bom)", open(path, encoding="utf-8").read())
                fp = pcbnew.FootprintLoad(os.path.dirname(path), name)
                self.assertIsNotNone(fp)
                self.assertTrue(fp.IsExcludedFromBOM())
        finally:
            f.Destroy()

    def test_place_footprint_on_board_excludes_from_bom_and_drc_clean(self):
        import pcbnew
        board = pcbnew.LoadBoard(os.path.join(ROOT, "examples", "inductor_25mm_8L_2oz.kicad_pcb"))
        n0 = len(board.GetFootprints())
        f = self._frame(board)
        try:
            self.assertEqual(f.btn_primary.GetLabel(), "Place on Board")
            self.assertEqual(f.btn_save_lib.GetLabel().replace("…", "..."), "Save to Library...")
            self.assertTrue(f.btn_save_lib.IsShown())
            f._on_primary_action(None)
            fps = list(board.GetFootprints())
            self.assertEqual(len(fps), n0 + 1)
            placed = [fp for fp in fps if fp.GetValue().startswith("L_RectSpiral")]
            self.assertEqual(len(placed), 1)
            self.assertTrue(placed[0].IsExcludedFromBOM())
            with tempfile.TemporaryDirectory() as td:
                out = os.path.join(td, "placed.kicad_pcb")
                pcbnew.SaveBoard(out, board)
                drc = kicad_gen.run_drc(out)
                self.assertEqual(drc["violations"], 0, drc.get("by_type"))
        finally:
            f.Destroy()

    def test_standalone_buttons_present(self):
        from planar_mag.ui.dialog import PlanarMagneticsFrame
        f = PlanarMagneticsFrame(dark=False)
        try:
            self.assertEqual(f.btn_primary.GetLabel(), "Save .kicad_pcb")
            self.assertIn("Save to Library", f.btn_save_lib.GetLabel())
        finally:
            f.Destroy()

class TestSeriesViasAndNetTieFootprint(unittest.TestCase):
    CASES = {
        "square": geometry.IndSpec(shape="rect", n_layers=8, turns=4, w=0.4, pitch=0.7, ax=4.0, ay=4.0, cu_um=70.0),
        "circle": geometry.IndSpec(shape="circle", n_layers=8, turns=4, w=0.4, pitch=0.7, ax=4.5, ay=4.5, cu_um=70.0),
        "core": geometry.IndSpec(shape="rect", n_layers=6, turns=3, w=0.4, pitch=0.7, ax=4.0, ay=9.0,
                                 core="E22/6/16", cu_um=70.0),
    }

    @unittest.skipUnless(_HAS_PCBNEW, "pcbnew (KiCad Python) required for DRC check")
    def test_staggered_series_vias_are_unique_and_layout_valid(self):
        for key, spec in self.CASES.items():
            lay = geometry.build_spiral_inductor(spec)
            links = [v for v in lay.vias if v.label.startswith("v")]
            self.assertEqual(len(links), spec.n_layers - 1, key)
            pos = {(round(v.x, 4), round(v.y, 4)) for v in links}
            self.assertEqual(len(pos), len(links), f"{key}: link vias share a position")
            issues = geometry.validate(lay)[0]
            self.assertEqual(len(issues), 0, f"{key}: {issues}")
            with tempfile.TemporaryDirectory() as td:
                pcb = os.path.join(td, "board.kicad_pcb")
                kicad_gen.write_kicad_pcb(lay, pcb, board_margin=2.5)
                drc = kicad_gen.run_drc(pcb)
                self.assertEqual((drc["violations"], drc["unconnected"]), (0, 0), f"{key}: {drc.get('by_type')}")

    @unittest.skipUnless(_HAS_PCBNEW, "pcbnew (KiCad Python) required for footprint reload + DRC")
    def test_library_footprint_net_tie_bom_and_drc(self):
        import pcbnew
        for key, spec in self.CASES.items():
            lay = geometry.build_spiral_inductor(spec)
            with tempfile.TemporaryDirectory() as td:
                lib = os.path.join(td, "PlanarInductors.pretty")
                path = kicad_gen.save_footprint_to_library(lay, lib, "L_" + key)
                text = open(path, encoding="utf-8").read()
                self.assertIn("(attr exclude_from_bom)", text)
                self.assertIn('(net_tie_pad_groups "1,2")', text)
                fp = pcbnew.FootprintLoad(lib, "L_" + key)
                self.assertIsNotNone(fp, key)
                self.assertTrue(fp.IsExcludedFromBOM(), key)
                for mode in ("none", "diff"):
                    b = pcbnew.BOARD()
                    b.SetCopperLayerCount(lay.stackup.n)
                    edge = pcbnew.PCB_SHAPE(b)
                    edge.SetShape(pcbnew.SHAPE_T_RECT)
                    edge.SetLayer(pcbnew.Edge_Cuts)
                    edge.SetStart(pcbnew.VECTOR2I(pcbnew.FromMM(-40), pcbnew.FromMM(-40)))
                    edge.SetEnd(pcbnew.VECTOR2I(pcbnew.FromMM(40), pcbnew.FromMM(40)))
                    b.Add(edge)
                    f = pcbnew.FootprintLoad(lib, "L_" + key)
                    f.SetReference("L1")
                    b.Add(f)
                    if mode == "diff":
                        na, nb = pcbnew.NETINFO_ITEM(b, "A"), pcbnew.NETINFO_ITEM(b, "B")
                        b.Add(na)
                        b.Add(nb)
                        for pad in f.Pads():
                            pad.SetNet(nb if pad.GetNumber() == "2" else na)
                    pcb = os.path.join(td, f"{key}_{mode}.kicad_pcb")
                    pcbnew.SaveBoard(pcb, b)
                    drc = kicad_gen.run_drc(pcb)
                    self.assertEqual((drc["violations"], drc["unconnected"]), (0, 0),
                                     f"{key} reloaded {mode}: {drc.get('by_type')}")


    def test_no_dead_end_outer_tail_past_outer_junction(self):
        """Every layer's outer turn must stop at the foot of its outer stub (outer link via / terminal pad):
        no turn copper may continue past that junction on the side opposite to where the turn arrives."""
        for key in ("square", "circle"):
            spec = self.CASES[key]
            lay = geometry.build_spiral_inductor(spec)
            yE = lay.params["yE"]
            band = 0.5 * spec.pitch
            tails = []
            for k in range(spec.n_layers):
                segs = [s for s in lay.segs if s.layer == k]
                outer = [s for s in segs if s.role == "stub" and abs(s.x1 - s.x2) < 1e-6
                         and min(s.y1, s.y2) < yE - 1e-6]
                self.assertEqual(len(outer), 1, f"{key} layer {k}: expected one outer stub")
                jx = outer[0].x1
                jy = max(outer[0].y1, outer[0].y2)
                ccw = lay.layer_info[k]["direction"] == "ccw"
                for s in segs:
                    if s.role != "turn":
                        continue
                    for x, y in ((s.x1, s.y1), (s.x2, s.y2)):
                        if yE - band < y <= jy + 1e-6:
                            if (x > jx + 1e-6) if ccw else (x < jx - 1e-6):
                                tails.append((k, round(jx, 4), round(x, 4), round(y, 4)))
            self.assertEqual(tails, [], f"{key}: outer tail past the outer junction on layers "
                                        f"{sorted({t[0] for t in tails})}: {tails[:6]}")


if __name__ == "__main__":
    unittest.main()
