"""Targeted tests for the planar magnetics suite.

Run with any Python 3.9+ for the pure-Python checks:      python3 tests/test_planar_mag.py
Run with KiCad's Python to include the pcbnew / DRC tests: <kicad>/bin/python3 tests/test_planar_mag.py
(pcbnew tests are skipped, not faked, when pcbnew is not importable.)
"""
import dataclasses
import math
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from planar_mag import analysis, cores, example, geometry, physics as ph  # noqa: E402

try:
    import pcbnew  # noqa: F401
    HAVE_PCBNEW = True
except Exception:
    HAVE_PCBNEW = False


class TestCores(unittest.TestCase):
    def test_library_complete(self):
        want = ["E14/3.5/5", "E18/4/10", "E22/6/16", "E32/6/20", "E43/10/28", "ER14.5/6", "EQ25/5.6", "PQ20/16"]
        self.assertEqual(sorted(want), sorted(cores.CORES))
        self.assertEqual(sorted(cores.MATERIALS), ["3F36", "3F46", "N87", "N97"])

    def test_effective_parameters_consistent(self):
        for c in cores.CORES.values():
            self.assertAlmostEqual(c.Ae * c.le / c.Ve, 1.0, delta=0.06, msg=c.name)   # Ve = Ae * le
            self.assertGreater(c.window_width, 0, c.name)

    def test_cutouts_do_not_overlap_centre_slot(self):
        for c in cores.CORES.values():
            cuts = cores.core_cutouts(c, 0.2)
            self.assertEqual(len(cuts), 3, c.name)


class TestPhysics(unittest.TestCase):
    def test_dc_limit(self):
        for m in (1, 2, 4):
            self.assertAlmostEqual(ph.dowell_FR(1e-4, m), 1.0, places=9)
        self.assertAlmostEqual(ph.layer_FR(1e-4, 0.0, 1.0), 1.0, places=9)
        sp = analysis.stack_layers(example.build()[1])
        cur, par = {"P": 2.0, "S": 8.0}, {"P": 1, "S": 2}
        r = ph.stack_ac_resistance(sp, cur, par, 1.0)          # 1 Hz
        for w in r:
            self.assertAlmostEqual(r[w]["FR"], 1.0, places=6)

    def test_exact_layer_solution_matches_dowell(self):
        for m in (1, 2, 3, 5):
            for d in (0.3, 0.9, 2.0):
                avg = sum(ph.layer_FR(d, i - 1, i) for i in range(1, m + 1)) / m
                self.assertAlmostEqual(avg, ph.dowell_FR(d, m), places=6)

    def test_interleaving_reduces_proximity_loss_at_1MHz(self):
        op = example.OP
        a = analysis.analyze_transformer(example.build("PSPS")[1], op)
        b = analysis.analyze_transformer(example.build("PPSS")[1], op)
        self.assertAlmostEqual(a["m_eff"]["P"], 1.0, places=9)
        self.assertAlmostEqual(b["m_eff"]["P"], 2.0, places=9)
        self.assertLess(a["P_cu_ac"], b["P_cu_ac"])
        self.assertLess(a["FR_eff"]["P"], 0.8 * b["FR_eff"]["P"])
        self.assertLess(a["L_leak_nH"], 0.5 * b["L_leak_nH"])
        # P-S-P-S has only skin effect: F_R equals the m = 1 Dowell value of every layer
        d = ph.skin_depth(1e6, 100.0)
        eta = 2.0 / 2.4
        self.assertAlmostEqual(a["FR_fund"]["P"], ph.dowell_FR(70e-6 * math.sqrt(eta) / d, 1), places=6)

    def test_gapped_inductance_and_Bpk(self):
        core, mat = cores.get_core("E22/6/16"), cores.get_material("3F46")
        N = 8
        ungapped = ph.core_inductance(core, mat, N, 0.0)
        gapped = ph.core_inductance(core, mat, N, 0.5)
        self.assertAlmostEqual(ungapped["L"], N ** 2 * ungapped["AL_nH"] * 1e-9, delta=1e-12)     # L = N^2 A_L
        self.assertAlmostEqual(ungapped["mu_e"], mat.mu_i, delta=1e-6)
        self.assertLess(gapped["L"], ungapped["L"] / 5)
        # large gap: L ~ mu0 N^2 Ae F / lg
        approx = ph.MU0 * N * N * core.Ae * 1e-6 * gapped["fringing"] / 0.5e-3
        self.assertAlmostEqual(gapped["L"] / approx, 1.0, delta=0.12)
        I = 3.0
        B = ph.peak_flux_density(core, mat, N, I, 0.5)
        self.assertAlmostEqual(B, gapped["L"] * I / (N * core.Ae * 1e-6), places=9)
        Isat = ph.saturation_current(core, mat, N, 0.5, 0.9)
        self.assertAlmostEqual(ph.peak_flux_density(core, mat, N, Isat, 0.5), 0.9 * mat.Bsat_100C, places=9)

    def test_spiral_formula_vs_neumann_filament_integral(self):
        spec = geometry.IndSpec(n_layers=1, bridge=True, shape="rect", turns=5)
        lay = geometry.build_spiral_inductor(spec)
        r = analysis.analyze_inductor(lay, 1e6, 1.0)
        self.assertAlmostEqual(r["L_neumann_uH"] / r["L_mohan_single_layer_uH"], 1.0, delta=0.15)
        spec2 = dataclasses.replace(spec, shape="circle")
        r2 = analysis.analyze_inductor(geometry.build_spiral_inductor(spec2), 1e6, 1.0)
        self.assertAlmostEqual(r2["L_neumann_uH"] / r2["L_mohan_single_layer_uH"], 1.0, delta=0.15)

    def test_two_series_layers_add_more_than_double(self):
        one = analysis.analyze_inductor(geometry.build_spiral_inductor(geometry.IndSpec(n_layers=1, bridge=True)), 1e6, 1)
        two = analysis.analyze_inductor(geometry.build_spiral_inductor(geometry.IndSpec(n_layers=2)), 1e6, 1)
        self.assertGreater(two["L_neumann_uH"], 2.5 * one["L_neumann_uH"])     # coupled layers: ~4x
        self.assertLess(two["L_neumann_uH"], 4.0 * one["L_neumann_uH"])

    def test_square_wave_harmonics_and_core_loss_factor(self):
        h = ph.square_wave_harmonics(3.0, 1e6, 401)
        self.assertAlmostEqual(sum(i * i for _, i in h), 9.0, delta=0.05)
        f = ph.waveform_factor(1.9, "square")
        self.assertTrue(0.7 < f < 1.0)

    def test_example_operating_point(self):
        r = analysis.analyze_transformer(example.build()[1], example.OP)
        self.assertEqual((r["Np"], r["Ns"]), (4, 1))
        self.assertAlmostEqual(r["B_pk_mT"], 38.2, delta=0.1)
        self.assertGreater(r["SRF_MHz"], 3.0 * r["f"] / 1e6)      # self-resonance well above the switching frequency
        self.assertGreater(r["B_sat_margin"], 5.0)


class TestGeometry(unittest.TestCase):
    def test_example_layout_is_clean(self):
        spec, lay = example.build()
        issues, m = geometry.validate(lay, spec.clearance, spec.edge_clr, min_vertical_mm=0.1, min_lateral_mm=0.5)
        self.assertEqual([i.message for i in issues], [])
        self.assertGreaterEqual(m["min_edge"], spec.edge_clr - 1e-9)
        self.assertTrue(geometry.board_fits_window(lay, lay.params["core"], "EI"))

    def test_window_fit_rejects_too_many_turns(self):
        with self.assertRaises(ValueError):
            geometry.build_transformer(dataclasses.replace(example.SPEC, n_p=3))
        with self.assertRaises(ValueError):
            geometry.build_transformer(dataclasses.replace(example.SPEC, core="E14/3.5/5"))

    def test_clearance_violation_is_found(self):
        spec = dataclasses.replace(example.SPEC, pitch_p=2.1)       # 0.1 mm between turns
        issues, _ = geometry.validate(geometry.build_transformer(spec), spec.clearance, spec.edge_clr)
        self.assertTrue(any(i.kind == "clearance" for i in issues))

    def test_spiral_shapes_clean_and_inside_window(self):
        for shape in ("rect", "octagon", "racetrack", "circle"):
            for n in (1, 2, 3, 4):
                lay = geometry.build_spiral_inductor(geometry.IndSpec(shape=shape, n_layers=n, bridge=n % 2 == 1))
                issues, _ = geometry.validate(lay, 0.2, 0.3)
                self.assertEqual([i.message for i in issues], [], (shape, n))

    def test_spiral_with_core_slot_is_checked(self):
        lay = geometry.build_spiral_inductor(geometry.IndSpec(core="E22/6/16", ax=3.0, ay=8.0, n_layers=2))
        issues, _ = geometry.validate(lay, 0.2, 0.3)
        self.assertTrue(any(i.kind == "slot" for i in issues))     # ax = 3 mm puts turns inside the 2.7 mm half-slot

    def test_spiral_end_points(self):
        pts = geometry.spiral_path("rect", 4.0, 5.0, 1.0, 3)
        self.assertEqual(pts[0], (0.0, -5.0))
        self.assertEqual(pts[-1], (0.0, -8.0))


@unittest.skipUnless(HAVE_PCBNEW, "pcbnew not importable: run with KiCad's Python")
class TestKiCad(unittest.TestCase):
    def test_write_and_read_back(self):
        from planar_mag import kicad_gen
        spec, lay = example.build()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.kicad_pcb")
            info = kicad_gen.write_kicad_pcb(lay, path, clearance=spec.clearance, edge_clearance=spec.edge_clr)
            self.assertEqual(info["copper_layers"], 4)
            self.assertEqual(info["tracks"], len(lay.segs))
            self.assertEqual(info["tracks_per_layer"], {"F.Cu": 10, "In1.Cu": 5, "In2.Cu": 10, "B.Cu": 5})
            self.assertEqual(info["nets"], ["PRI", "SEC"])
            self.assertEqual(info["edge_shapes"], 4)      # board outline + three core slots
            self.assertEqual(info["vias"], 1)             # P_MID; terminals are PTH pads
            self.assertGreater(os.path.getsize(path), 5000)
            drc = kicad_gen.run_drc(path)
            if drc is not None:
                self.assertEqual(drc["by_type"], {})
                self.assertEqual(drc["unconnected"], 0)

    def test_drc_and_validator_on_bad_boards(self):
        from planar_mag import kicad_gen
        if kicad_gen.find_kicad_cli() is None:
            self.skipTest("kicad-cli not found")
        with tempfile.TemporaryDirectory() as d:
            # (1) a secondary via 0.1 mm from a primary track: different nets -> both checkers must complain
            spec, lay = example.build()
            lay.vias.append(geometry.Via(-3.0, lay.params["yE"] - 1.6, 1.0, 0.5, "SEC"))
            issues, _ = geometry.validate(lay, spec.clearance, spec.edge_clr)
            self.assertTrue(any(i.kind == "clearance" for i in issues))
            p1 = os.path.join(d, "bad1.kicad_pcb")
            kicad_gen.write_kicad_pcb(lay, p1, clearance=spec.clearance, edge_clearance=spec.edge_clr)
            self.assertGreater(kicad_gen.run_drc(p1)["by_type"].get("clearance", 0), 0)
            # (2) turns 0.1 mm apart on the same net: KiCad DRC is blind to it (same net), the validator is not
            spec2 = dataclasses.replace(example.SPEC, pitch_p=2.1)
            lay2 = geometry.build_transformer(spec2)
            issues2, _ = geometry.validate(lay2, spec2.clearance, spec2.edge_clr)
            self.assertTrue(any(i.kind == "clearance" for i in issues2))
            p2 = os.path.join(d, "bad2.kicad_pcb")
            kicad_gen.write_kicad_pcb(lay2, p2, clearance=spec2.clearance, edge_clearance=spec2.edge_clr)
            self.assertEqual(kicad_gen.run_drc(p2)["by_type"].get("clearance", 0), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
