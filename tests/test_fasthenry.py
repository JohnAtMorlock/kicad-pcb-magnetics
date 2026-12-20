"""Tests of the FastHenry export / runner (planar_mag.fasthenry).

Pure-Python tests always run; the ones that call the solver are skipped when no fasthenry binary is found
(set $FASTHENRY or put it on PATH). Run:  python3 tests/test_fasthenry.py
"""
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from planar_mag import fasthenry as fh
from planar_mag.geometry import Layout, Stackup, Via
from planar_mag.physics import RHO_CU_20

EX = os.path.join(ROOT, "examples")
HAVE_FH = fh.find_fasthenry() is not None
RHO = 1.0 / fh.SIGMA_CU          # ohm m used by the model (sigma = 5.8e7 S/m)


def tiny_layout(overlap=False):
    """Two-layer L-shaped coil: layer 0 (0,0)-(5,0)-(5,5), via at (5,5), layer 1 (5,5)-(0,5)-(0,1); a dangling stub on layer 0
    ends on the middle of the first leg (a T junction)."""
    st = Stackup.standard(2, cu_um=35.0, diel_um=200.0)
    lay = Layout(st)
    lay.add_path(0, [(0, 0), (5, 0), (5, 5)], 0.5, "N")
    lay.add_path(0, [(2.5, 0), (2.5, -1.0)], 0.5, "N", "stub")
    lay.add_path(1, [(5, 5), (0, 5), (0, 1)], 0.5, "N")
    lay.vias += [Via(0, 0, 0.6, 0.3, "N", "L_IN"), Via(0, 1, 0.6, 0.3, "N", "L_OUT"), Via(5, 5, 0.6, 0.3, "N", "LINK")]
    if overlap:      # a via whose pad overlaps a track of layer 1 although its centre is not on it
        lay.vias.append(Via(2.5, 5.3, 0.6, 0.3, "N", "X"))
        lay.vias.append(Via(2.5, 5.0, 0.6, 0.3, "N", "Y"))
    return lay


class TestParse(unittest.TestCase):
    def test_parse_zc(self):
        txt = ("Row 1:  a  to  b\nImpedance matrix for frequency = 1 1 x 1\n   0.0123    +1.5e-07j \n"
               "Row 1:  a  to  b\nImpedance matrix for frequency = 1e+06 1 x 1\n   2.5e-06    -0.0434734j \n")
        z = fh.parse_zc(txt)
        self.assertEqual(sorted(z), [1.0, 1e6])
        self.assertAlmostEqual(z[1.0][0][0].real, 0.0123)
        self.assertAlmostEqual(z[1e6][0][0].imag, -0.0434734)

    def test_parse_zc_2x2(self):
        txt = "Impedance matrix for frequency = 10 2 x 2\n 1 +2j  3 +4j\n 5 +6j  7 +8j\n"
        z = fh.parse_zc(txt)[10.0]
        self.assertEqual(z[1][0], complex(5, 6))


class TestModel(unittest.TestCase):
    def test_inp_units_and_conductivity(self):
        m = fh.build_model(tiny_layout(), [1e6], nwinc=3, nhinc=2)
        lines = m.text.splitlines()
        self.assertIn(".units mm", lines)
        # 5.8e7 S/m = 5.8e4 S/mm : the conductivity of a .units mm file is per millimetre
        d = [l for l in lines if l.startswith(".default")][0]
        self.assertIn("sigma=58000", d)
        self.assertIn("nwinc=3", d)
        self.assertIn("nhinc=2", d)
        self.assertTrue(lines[-2].startswith(".freq fmin=1000000 fmax=1000000"), lines[-2])
        self.assertEqual(lines[-1], ".end")

    def test_connectivity_and_t_junction(self):
        m = fh.build_model(tiny_layout(), [1.0])
        self.assertEqual(m.components, 1)
        self.assertEqual(m.warnings, [])
        # layer 0: 0-2.5, 2.5-5, 5-up, stub; layer 1: two legs; one via bar
        self.assertEqual(m.n_segments, 6)
        self.assertEqual(m.n_via_bars, 1)
        self.assertEqual(m.n_nodes, 5 + 3)           # layer 0: 5 nodes, layer 1: 3 nodes (the via bar joins two separate nodes)
        self.assertEqual(len(m.ports["L_IN"]), 1)
        ext = [l for l in m.text.splitlines() if l.startswith(".external")][0].split()
        self.assertEqual(len(ext), 3)

    def test_endpoint_snapping(self):
        lay = tiny_layout()
        s = lay.segs[1]
        s.x2 += 4e-5                                   # inside the 1e-4 mm snap tolerance
        s.y2 -= 3e-5
        m = fh.build_model(lay, [1.0])
        self.assertEqual(m.components, 1)
        self.assertEqual(m.n_segments, 6)
        lay2 = tiny_layout()
        lay2.segs[1].x1 += 5e-3                        # stub start 5 um off the first leg: no longer snapped, the stub is a separate conductor
        self.assertEqual(fh.build_model(lay2, [1.0]).components, 2)

    def test_pad_overlap_is_reported(self):
        m = fh.build_model(tiny_layout(overlap=True), [1.0])
        self.assertTrue(any("overlaps the via pad" in w and "2.500, 5.300" in w for w in m.warnings), m.warnings)
        m2 = fh.build_model(tiny_layout(overlap=True), [1.0], short_overlaps=True)
        self.assertTrue(any("not modelled" in w or "overlaps" in w for w in m2.warnings))

    def test_missing_port_raises(self):
        lay = tiny_layout()
        lay.vias = [v for v in lay.vias if v.label != "L_OUT"]
        with self.assertRaises(ValueError):
            fh.build_model(lay, [1.0])

    def test_shipped_boards_connectivity(self):
        for name, bars in (("inductor_20mm_inner_only", None), ("inductor_25mm_8L_2oz", None)):
            path = os.path.join(EX, name + ".kicad_pcb")
            if not os.path.exists(path):
                self.skipTest("board not present")
            lay = fh.read_board_layout(path)
            m = fh.build_model(lay, [1e6])
            self.assertEqual(m.components, 1, name)
            self.assertEqual(len(m.ports), 2)
            self.assertGreaterEqual(m.n_segments, len(lay.segs))      # splitting only adds bars (duplicates removed)
            self.assertGreater(m.n_via_bars, 0)

    def test_8layer_board_has_no_pad_shorts(self):
        path = os.path.join(EX, "inductor_25mm_8L_2oz.kicad_pcb")
        if not os.path.exists(path):
            self.skipTest("board not present")
        self.assertEqual(fh.build_model(fh.read_board_layout(path), [1e6]).warnings, [])


@unittest.skipUnless(HAVE_FH, "fasthenry binary not found")
class TestSolver(unittest.TestCase):
    def _bar(self, **kw):
        res = fh.run_inp(fh.straight_bar_inp(**kw))
        (f, Z), = res["Z"].items()
        return Z[0][0], f

    def test_bar_dc_resistance_exact(self):
        # 10 mm x 1 mm x 70 um copper bar, 1 Hz: R = rho L / (w t) to < 0.1 %
        z, _ = self._bar(length_mm=10.0, width_mm=1.0, thickness_mm=0.07, freq=1.0)
        want = RHO * 10e-3 / (1e-3 * 70e-6)
        self.assertLess(abs(z.real - want) / want, 1e-3, (z.real, want))

    def test_bar_dc_resistance_other_sigma(self):
        z, _ = self._bar(length_mm=4.0, width_mm=0.3, thickness_mm=0.035, freq=1.0, sigma=3.77e7)
        want = 4e-3 / (3.77e7 * 0.3e-3 * 35e-6)
        self.assertLess(abs(z.real - want) / want, 1e-3)

    def test_vertical_bar_resistance(self):
        z, _ = self._bar(length_mm=1.6, width_mm=0.16, thickness_mm=0.16, freq=1.0, vertical=True)
        want = RHO * 1.6e-3 / (0.16e-3 * 0.16e-3)
        self.assertLess(abs(z.real - want) / want, 1e-3)

    def test_bar_inductance_rosa(self):
        # straight rectangular bar, 1 MHz, uniform current (1 x 1): L = 2e-7 l [ln(2l/(w+t)) + 0.5 + 0.2235 (w+t)/l]
        z, f = self._bar(length_mm=10.0, width_mm=1.0, thickness_mm=0.07, freq=1e6)
        l, wt = 10e-3, 1.07e-3
        want = 2e-7 * l * (math.log(2 * l / wt) + 0.5 + 0.2235 * wt / l)
        self.assertLess(abs(z.imag / (2 * math.pi * f) - want) / want, 0.01)

    def test_bar_skin_effect_with_mesh(self):
        # 2 mm wide, 0.2 mm thick bar at 2 MHz (skin depth 46 um): a 1 x 1 mesh cannot see it, 2 x 6 does
        z1, _ = self._bar(length_mm=10.0, width_mm=2.0, thickness_mm=0.2, freq=2e6, nwinc=1, nhinc=1, pieces=4)
        z2, _ = self._bar(length_mm=10.0, width_mm=2.0, thickness_mm=0.2, freq=2e6, nwinc=2, nhinc=6, pieces=4)
        rdc = RHO * 10e-3 / (2e-3 * 0.2e-3)
        self.assertLess(abs(z1.real / rdc - 1.0), 0.05)
        self.assertGreater(z2.real / rdc, 1.5)

    def test_tiny_coil_dc_matches_centre_line_length(self):
        lay = tiny_layout()
        out = fh.run(lay, [1.0], nwinc=1, nhinc=1, plating_um=25.0)
        R, L = out["RL"][1.0]
        m = out["model"]
        track = RHO * (10.0 + 9.0) * 1e-3 / (0.5e-3 * 35e-6)
        self.assertAlmostEqual(R, track + sum(m.via_r_dc_ohm), delta=0.002 * R)
        self.assertGreater(L, 5e-9)

    def test_shipped_inner_only_coil_regression(self):
        path = os.path.join(EX, "inductor_20mm_inner_only.kicad_pcb")
        if not os.path.exists(path):
            self.skipTest("board not present")
        out = fh.run(fh.read_board_layout(path), [1.0, 1e6], nwinc=1, nhinc=1)
        (R0, L0), (R1, L1) = out["RL"][1.0], out["RL"][1e6]
        self.assertAlmostEqual(R0, 0.534376, delta=0.002)
        self.assertAlmostEqual(L0 * 1e6, 1.18806, delta=0.003)
        self.assertGreater(R1, R0)                 # AC resistance rises
        self.assertLess(L1, L0)                    # internal inductance falls with frequency


if __name__ == "__main__":
    unittest.main(verbosity=2)
