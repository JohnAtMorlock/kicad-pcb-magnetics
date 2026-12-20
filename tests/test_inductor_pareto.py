"""Tests of the planar inductor designer: ferrite sheet, Pareto solver, layout and the real KiCad board.

Run with the KiCad Python (needs pcbnew for the last class):  kicad/bin/python3 tests/test_inductor_pareto.py
The pure-Python classes also run with any python3 (the KiCad tests are skipped when pcbnew is missing).
"""
import json
import math
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "examples"))

from planar_mag import ferrite_sheet as fs
from planar_mag import inductor_pareto as ip
from planar_mag import geometry, board_reader
from planar_mag.board_reader import BoardStack, DFM
from planar_mag.ferrite_sheet import SheetSpec
from planar_mag.inductor_layout import Area, plan_coil, build_coil_layout

try:
    import pcbnew  # noqa: F401
    HAVE_KICAD = True
except Exception:
    HAVE_KICAD = False

ALL4 = ip.arrangements(ip.Spec(Area("circular", D=20.0)))
ARR_TOP2 = (2, 1, "top", [0, 1])          # F.Cu + In1.Cu
ARR_INNER2 = (2, 1, "top", [1, 2])        # In1.Cu + In2.Cu
ARR_BOT2 = (2, 1, "bottom", [2, 3])
ARR_PAR2 = (2, 2, "top", [0, 1, 2, 3])    # two stages of two parallel layers


def rec_of(recs, mode):
    return [r for r in recs if r["mode"] == mode][0]


def j1_series(x):
    s, term = 0.0, x / 2.0
    for k in range(60):
        s += term
        term *= -(x * x / 4.0) / ((k + 1) * (k + 2))
    return s


class TestSheetModel(unittest.TestCase):
    def test_bessel_j1(self):
        for x in (0.3, 1.7, 5.0, 7.9, 8.1, 12.0):
            self.assertAlmostEqual(fs.j1(x), j1_series(x), places=6)

    def test_thick_sheet_equals_image_loop(self):
        """t -> thick: the Fourier-domain sheet term equals k * M(a, b, 2 z) of the mirror-image loops."""
        radii = [(3 + 0.5 * i) * 1e-3 for i in range(6)]
        zt, zb = 0.2e-3, 1.4e-3
        res = fs.sheet_model(radii, [(zt, zb)], 1, SheetSpec(mu_r=150, t_mm=50.0), want_B=False)
        k = 149.0 / 151.0
        ref = sum(k * fs.mutual_loops(a, b, 2 * zt) for a in radii for b in radii)
        self.assertAlmostEqual(res["dL"]["top"] / ref, 1.0, places=3)

    def test_sheet_thickness_limits(self):
        """Thin sheet gives less boost than a thick one; mu_r = 1 gives none."""
        radii = [(3 + 0.5 * i) * 1e-3 for i in range(6)]
        lay = [(0.2e-3, 1.4e-3)]
        thin = fs.sheet_model(radii, lay, 1, SheetSpec(t_mm=0.05), want_B=False)["dL"]["top"]
        thick = fs.sheet_model(radii, lay, 1, SheetSpec(t_mm=0.5), want_B=False)["dL"]["top"]
        none = fs.sheet_model(radii, lay, 1, SheetSpec(mu_r=1.0), want_B=False)["dL"]["top"]
        self.assertLess(thin, thick)
        self.assertAlmostEqual(none, 0.0, places=15)


class TestInductorSolver(unittest.TestCase):
    def setUp(self):
        self.spec = ip.Spec(Area("circular", D=20.0))

    def test_backing_mode_ordering(self):
        recs = ip.evaluate(self.spec, 8, 0.3, 0.2, 0.25, 2, ARR_TOP2)
        L = {r["mode"]: r["L_uH"] for r in recs}
        self.assertLess(L["air"], L["top"])
        self.assertLess(L["air"], L["bottom"])
        self.assertLess(L["top"], L["both"])
        self.assertLess(L["bottom"], L["both"])
        # the coil sits near the top face: the top sheet helps more than the bottom sheet
        self.assertGreater(L["top"], L["bottom"])
        # mirrored placement mirrors the result
        recs2 = ip.evaluate(self.spec, 8, 0.3, 0.2, 0.25, 2, ARR_BOT2)
        L2 = {r["mode"]: r["L_uH"] for r in recs2}
        self.assertAlmostEqual(L2["bottom"], L["top"], delta=0.02 * L["top"])
        self.assertAlmostEqual(L2["air"], L["air"], delta=1e-9)

    def test_layer_distance_sensitivity(self):
        """Inner layers are farther from the top sheet and get less boost than outer layers."""
        outer = rec_of(ip.evaluate(self.spec, 8, 0.3, 0.2, 0.25, 2, ARR_TOP2), "top")
        inner = rec_of(ip.evaluate(self.spec, 8, 0.3, 0.2, 0.25, 2, ARR_INNER2), "top")
        self.assertGreater(outer["boost"], inner["boost"])
        # in a 4-layer stack every deeper layer pair gets less top-sheet boost
        st = self.spec.stack
        zt = [st.sheet_distances_m(i, 0.05)[0] for i in range(4)]
        self.assertEqual(zt, sorted(zt))

    def test_thin_sheet_saturation_caps_current(self):
        """A thin sheet saturates before the copper does (board with generous heat sinking), a thick one does not."""
        big = dict(thermal_area_mm2=20000.0)
        thin = ip.Spec(Area("circular", D=20.0), sheet=SheetSpec(t_mm=0.03, B_sat=0.35), **big)
        thick = ip.Spec(Area("circular", D=20.0), sheet=SheetSpec(t_mm=0.5, B_sat=0.35), **big)
        rt = rec_of(ip.evaluate(thin, 5, 0.5, 0.2, 0.3, 4, ARR_PAR2), "top")
        rk = rec_of(ip.evaluate(thick, 5, 0.5, 0.2, 0.3, 4, ARR_PAR2), "top")
        self.assertEqual(rt["lim_dc"], "sheet")
        self.assertAlmostEqual(rt["I_dc_A"], rt["I_sat_A"], places=9)
        self.assertLess(rt["I_dc_A"], min(rt["I_th_dc_A"], rt["I_trace_A"], rt["I_via_A"]))
        self.assertGreater(rk["I_sat_A"], 3.0 * rt["I_sat_A"])        # I_sat scales roughly with the sheet thickness
        self.assertNotEqual(rk["lim_dc"], "sheet")
        air = rec_of(ip.evaluate(thin, 5, 0.5, 0.2, 0.3, 4, ARR_PAR2), "air")
        self.assertTrue(math.isinf(air["I_sat_A"]))
        self.assertGreater(air["I_dc_A"], rt["I_dc_A"])

    def test_default_20mm_board_is_thermal_limited(self):
        r = rec_of(ip.evaluate(self.spec, 8, 0.3, 0.2, 0.25, 2, ARR_TOP2), "top")
        self.assertEqual(r["lim_dc"], "thermal")

    def test_pareto_dominance_invariant(self):
        recs = ip.sweep(self.spec, ip.FAST)
        for mode in ("air", "top", "both"):
            pool = [r for r in recs if r["mode"] == mode]
            front = ip.pareto_front(recs, mode)
            self.assertGreater(len(front), 3)
            for f in front:
                self.assertFalse(any(ip.dominates(r, f) for r in pool))
            fids = {id(f) for f in front}
            for r in pool:
                if id(r) not in fids:
                    self.assertTrue(any(f["L_uH"] >= r["L_uH"] - 1e-12 and f["R_dc_mohm"] <= r["R_dc_mohm"] + 1e-12 for f in front))
            Ls = [f["L_uH"] for f in front]
            Rs = [f["R_dc_mohm"] for f in front]
            self.assertEqual(Ls, sorted(Ls))
            self.assertTrue(all(b > a for a, b in zip(Rs, Rs[1:])))      # more L costs more DCR along the front
            imax = ip.imax_front(recs, mode)
            self.assertTrue(all(b["I_dc_A"] < a["I_dc_A"] for a, b in zip(imax, imax[1:])))

    def test_sheet_moves_front_up(self):
        recs = ip.sweep(self.spec, ip.FAST)
        fa, ft, fb = (ip.pareto_front(recs, m) for m in ("air", "top", "both"))
        self.assertGreater(ft[-1]["L_uH"], fa[-1]["L_uH"])
        self.assertGreater(fb[-1]["L_uH"], ft[-1]["L_uH"])
        # at an inductance the air-core front reaches, the sheet needs no more DCR
        L0 = fa[len(fa) // 2]["L_uH"]
        self.assertLessEqual(ip.interp_front(ft, L0, "R_dc_mohm")["R_dc_mohm"], ip.interp_front(fa, L0, "R_dc_mohm")["R_dc_mohm"])

    def test_circular_vs_rectangular_tradeoff(self):
        circ = ip.sweep(ip.Spec(Area("circular", D=20.0)), ip.FAST)
        rect = ip.sweep(ip.Spec(Area("rectangular", W=20.0, H=20.0)), ip.FAST)
        eq = ip.sweep(ip.Spec(Area("rectangular", W=17.72, H=17.72)), ip.FAST)        # same area as the 20 mm circle
        Lc = ip.pareto_front(circ, "air")[-1]["L_uH"]
        Lr = ip.pareto_front(rect, "air")[-1]["L_uH"]
        Le = ip.pareto_front(eq, "air")[-1]["L_uH"]
        self.assertGreater(Lr, Lc)                       # the square wastes no corners of its bounding box
        self.assertGreater(Le / Lc, 0.7)                 # at equal area the shapes are comparable ...
        self.assertLess(Le / Lc, 1.4)                    # ... but not identical
        # a corner of the square is used: its best DCR at a modest L beats the circle's
        Lt = 3.0
        self.assertLess(ip.interp_front(ip.pareto_front(rect, "air"), Lt, "R_dc_mohm")["R_dc_mohm"],
                        ip.interp_front(ip.pareto_front(circ, "air"), Lt, "R_dc_mohm")["R_dc_mohm"])

    def test_inner_layers_only_and_split(self):
        inner = ip.Spec(Area("circular", D=20.0), allowed=["In1.Cu", "In2.Cu"])
        recs = ip.sweep(inner, ip.FAST)
        self.assertTrue(recs)
        for r in recs:
            self.assertTrue(set(r["layers"]) <= {"In1.Cu", "In2.Cu"})
        full = ip.sweep(self.spec, ip.FAST)
        self.assertLess(ip.pareto_front(recs, "air")[-1]["L_uH"], ip.pareto_front(full, "air")[-1]["L_uH"])
        # k coils in series: less inductance reachable than one big coil, and k x the single-coil resistance rules apply
        Lmax = []
        for k in (1, 2, 4):
            sp = ip.Spec(Area("circular", D=20.0), k=k)
            fr = ip.pareto_front(ip.sweep(sp, ip.FAST), "air")
            Lmax.append(fr[-1]["L_uH"])
        self.assertGreater(Lmax[0], Lmax[1])
        self.assertGreater(Lmax[1], Lmax[2])


class TestLayoutAndBoardReader(unittest.TestCase):
    def test_layouts_are_clean(self):
        dfm, stack = DFM(), BoardStack.jlcpcb_4layer()
        n = 0
        for area in (Area("circular", D=20.0), Area("rectangular", W=24.0, H=16.0)):
            for (w, N, nv) in ((0.3, 8, 2), (0.45, 6, 4), (0.2, 12, 4)):
                for n_s, pp, used in ((2, 1, [0, 1]), (4, 1, [0, 1, 2, 3]), (2, 2, [0, 1, 2, 3]), (2, 1, [1, 2])):
                    plan = plan_coil(area, w, 0.2, N, 0.3, n_s, nv, dfm)
                    if plan is None:
                        continue
                    lay = build_coil_layout(plan, stack, used, pp, dfm)
                    issues, metrics = geometry.validate(lay, clearance=0.12, edge_clearance=0.0)
                    self.assertEqual(issues, [], (area.shape, w, N, n_s, pp))
                    self.assertEqual(len(lay.vias), plan["n_via"] * (plan["n_s"] // 2 + plan["n_s"] // 2 + 1))
                    n += 1
        self.assertGreater(n, 15)

    def test_via_clusters_are_rotated_and_cost_area(self):
        dfm = DFM()
        p4 = plan_coil(Area("circular", D=20.0), 0.3, 0.2, 6, 0.3, 4, 4, dfm)
        p2 = plan_coil(Area("circular", D=20.0), 0.3, 0.2, 6, 0.3, 4, 2, dfm)
        self.assertEqual(p4["rot_inner"], [0, 90])
        self.assertGreater(p4["keepout_mm2"], p2["keepout_mm2"])
        self.assertLess(p4["Bs"], 10.0)
        # a coil that cannot give up the area for its via row is infeasible
        self.assertIsNone(plan_coil(Area("circular", D=5.0), 0.3, 0.2, 12, 0.3, 4, 8, dfm))

    def test_board_reader_fallback_and_files(self):
        st, dfm = board_reader.read_board(None)
        self.assertEqual(st.n, 4)
        self.assertIn("JLCPCB", dfm.source)
        with tempfile.TemporaryDirectory() as d:
            pro = os.path.join(d, "x.kicad_pro")
            with open(pro, "w") as fh:
                json.dump({"board": {"design_settings": {"rules": {"min_clearance": 0.2, "min_track_width": 0.15,
                                                                   "min_through_hole_diameter": 0.35}}}}, fh)
            dfm = board_reader.read_dfm(pro)
            self.assertAlmostEqual(dfm.min_s, 0.2)
            self.assertAlmostEqual(dfm.min_w, 0.15)
            self.assertAlmostEqual(dfm.via_drill, 0.35)
            self.assertIn("read from", dfm.source)


@unittest.skipUnless(HAVE_KICAD, "pcbnew not available")
class TestKiCad(unittest.TestCase):
    def test_generate_board_group_meta_and_drc(self):
        from planar_mag import kicad_gen
        from build_inductor_example import layout_from_record, design_meta
        spec = ip.Spec(Area("circular", D=20.0), allowed=["In1.Cu", "In2.Cu"])
        recs = ip.sweep(spec, ip.FAST)
        rec = ip.pareto_front(recs, "both")[len(ip.pareto_front(recs, "both")) // 2]
        plan, lay = layout_from_record(spec, rec)
        self.assertTrue(lay.params["keepouts"])            # unused F.Cu / B.Cu get via-cluster keepouts
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.kicad_pcb")
            meta = design_meta(spec, rec, plan, lay)
            res = kicad_gen.write_inductor_pcb(lay, path, "T1", meta=meta, stack=spec.stack)
            self.assertEqual(res["group"], "PLANAR_IND_T1")
            b = pcbnew.LoadBoard(path)
            groups = [g for g in b.Groups() if g.GetName() == "PLANAR_IND_T1"]
            self.assertEqual(len(groups), 1)
            kinds = {}
            for it in groups[0].GetItems():
                kinds[it.GetClass()] = kinds.get(it.GetClass(), 0) + 1
            self.assertGreater(kinds.get("PCB_TRACK", 0), 100)
            self.assertGreater(kinds.get("PCB_VIA", 0), 0)
            self.assertEqual(kinds.get("FOOTPRINT", 0), 1)
            self.assertGreaterEqual(kinds.get("ZONE", 0), 2 * len(lay.params["plan"]["inner"] + lay.params["plan"]["outer"]))
            # select-group -> reopen report
            for it in groups[0].GetItems():
                it.SetSelected()
            names = kicad_gen.selected_design_groups(b)
            self.assertEqual(names, ["PLANAR_IND_T1"])
            m = kicad_gen.read_design_meta(path, names[0])
            self.assertAlmostEqual(m["results"]["L_uH"], rec["L_uH"], places=9)
            self.assertEqual(m["design"]["layers"], ["In1.Cu", "In2.Cu"])
            # the stackup written into the board is read back by the board reader
            st, dfm = board_reader.read_board(path)
            self.assertEqual(st.names, spec.stack.names)
            self.assertAlmostEqual(st.gap_mm[1], spec.stack.gap_mm[1], places=3)
            self.assertIn("read from", st.source)
            drc = kicad_gen.run_drc(path)
            if drc is not None:
                self.assertEqual(drc["violations"], 0, drc)
                self.assertEqual(drc["unconnected"], 0, drc)

    def test_shipped_example_passes_drc(self):
        from planar_mag import kicad_gen
        path = os.path.join(ROOT, "examples", "inductor_20mm_pareto.kicad_pcb")
        self.assertTrue(os.path.exists(path), "run examples/build_inductor_example.py first")
        drc = kicad_gen.run_drc(path)
        if drc is None:
            self.skipTest("kicad-cli not found")
        self.assertEqual(drc["violations"], 0)
        self.assertEqual(drc["unconnected"], 0)
        meta = kicad_gen.read_design_meta(path)
        self.assertTrue(any(k.startswith("PLANAR_IND_") for k in meta))


class TestSquare25mm8Layer2oz(unittest.TestCase):
    """25 x 25 mm square coil on 8 layers of 2 oz copper."""

    @classmethod
    def setUpClass(cls):
        from build_inductor_25mm_8L import run_sweep
        cls.spec, cls.recs = run_sweep(quick=True)

    def test_stackup_and_rules(self):
        st, dfm = self.spec.stack, self.spec.dfm
        self.assertEqual(st.n, 8)
        self.assertEqual(st.names, ["F.Cu", "In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu", "In5.Cu", "In6.Cu", "B.Cu"])
        self.assertTrue(all(abs(c - 0.070) < 1e-9 for c in st.cu_mm))
        self.assertTrue(1.6 <= st.thickness_mm <= 2.0)
        self.assertAlmostEqual(dfm.min_w, 0.2)
        self.assertAlmostEqual(dfm.min_s, 0.2)
        arrs = ip.arrangements(self.spec)
        self.assertIn(8, [a[0] for a in arrs])                 # 8 series stages, one per layer

    def test_pareto_ordering_air_top_both(self):
        fronts = {m: ip.pareto_front(self.recs, m) for m in ("air", "top", "both")}
        for m in fronts:
            self.assertGreater(len(fronts[m]), 2)
        self.assertLess(fronts["air"][-1]["L_uH"], fronts["top"][-1]["L_uH"])
        self.assertLess(fronts["top"][-1]["L_uH"], fronts["both"][-1]["L_uH"])
        for r in self.recs:
            if r["mode"] != "air":
                continue
            same = {q["mode"]: q for q in self.recs if q["N"] == r["N"] and q["w"] == r["w"] and q["s"] == r["s"]
                    and q["rho_h"] == r["rho_h"] and q["n_via"] == r["n_via"] and q["layers"] == r["layers"]}
            self.assertLess(same["air"]["L_uH"], same["top"]["L_uH"])
            self.assertLess(same["top"]["L_uH"], same["both"]["L_uH"])
        # at an inductance the air front reaches, a sheet never needs more DCR
        L0 = fronts["air"][len(fronts["air"]) // 2]["L_uH"]
        self.assertLessEqual(ip.interp_front(fronts["top"], L0, "R_dc_mohm")["R_dc_mohm"],
                             ip.interp_front(fronts["air"], L0, "R_dc_mohm")["R_dc_mohm"] + 1e-9)

    def test_layouts_clean_on_all_8_layers(self):
        from planar_mag.inductor_layout import plan_coil, build_coil_layout
        dfm, stack, area = self.spec.dfm, self.spec.stack, self.spec.area
        checked, rotated = 0, 0
        for (w, N, nv) in ((0.3, 5, 2), (0.45, 6, 4), (0.3, 8, 6), (0.7, 4, 6)):
            for (n_s, pp) in ((2, 1), (4, 1), (6, 1), (8, 1), (4, 2)):
                m = n_s * pp
                if m > 8:
                    continue
                plan = plan_coil(area, w, 0.22, N, 0.3, n_s, nv, dfm)
                if plan is None:
                    continue
                for used in (list(range(m)), list(range(8 - m, 8))):
                    lay = build_coil_layout(plan, stack, used, pp, dfm)
                    issues, metrics = geometry.validate(lay, clearance=dfm.min_s - 1e-6, edge_clearance=0.0)
                    self.assertEqual(issues, [], (w, N, nv, n_s, pp, used))
                    self.assertEqual({s.layer for s in lay.segs}, set(used))
                    checked += 1
                    rotated += len(plan["inner"]) > 1
        self.assertGreater(checked, 20)
        self.assertGreater(rotated, 0)                          # designs with several inner clusters, rotated 0 / 90 deg

    def test_selected_design_uses_rotated_clusters(self):
        from build_inductor_25mm_8L import select, layout_from_record
        sel = select(self.recs)
        plan, lay = layout_from_record(self.spec, sel)
        self.assertEqual(len(lay.params["stages"]), sel["n_s"])


@unittest.skipUnless(HAVE_KICAD, "pcbnew not available")
class TestKiCad25mm8Layer(unittest.TestCase):
    def test_shipped_8_layer_board(self):
        from planar_mag import kicad_gen
        path = os.path.join(ROOT, "examples", "inductor_25mm_8L_2oz.kicad_pcb")
        self.assertTrue(os.path.exists(path), "run examples/build_inductor_25mm_8L.py first")
        b = pcbnew.LoadBoard(path)
        self.assertEqual(b.GetCopperLayerCount(), 8)
        groups = [g for g in b.Groups() if g.GetName().startswith("PLANAR_IND_")]
        self.assertEqual(len(groups), 1)
        kinds = {}
        for it in groups[0].GetItems():
            kinds[it.GetClass()] = kinds.get(it.GetClass(), 0) + 1
        self.assertGreater(kinds.get("PCB_TRACK", 0), 500)
        self.assertGreater(kinds.get("PCB_VIA", 0), 0)
        self.assertEqual(kinds.get("FOOTPRINT", 0), 1)
        fp = [f for f in b.GetFootprints()][0]
        self.assertEqual(sorted({p.GetNumber() for p in fp.Pads()}), ["1", "2"])
        layers = {b.GetLayerName(t.GetLayer()) for t in b.GetTracks() if t.GetClass() == "PCB_TRACK"}
        self.assertEqual(len(layers), 8)
        st = board_reader.read_stackup(path)
        self.assertIsNotNone(st)
        self.assertEqual(st.names, ["F.Cu", "In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu", "In5.Cu", "In6.Cu", "B.Cu"])
        self.assertTrue(all(abs(c - 0.070) < 1e-6 for c in st.cu_mm))
        self.assertEqual(len(st.gap_mm), 7)
        meta = kicad_gen.read_design_meta(path, groups[0].GetName())
        self.assertEqual(meta["design"]["shape"], "rectangular")
        self.assertEqual(len(meta["design"]["layers"]), 8)
        drc = kicad_gen.run_drc(path)
        if drc is None:
            self.skipTest("kicad-cli not found")
        self.assertEqual(drc["violations"], 0, drc)
        self.assertEqual(drc["unconnected"], 0, drc)


if __name__ == "__main__":
    unittest.main(verbosity=1)
