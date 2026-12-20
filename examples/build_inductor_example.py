"""20 mm planar inductor: sweep, pick a Pareto-optimal design, write a real KiCad board and run DRC.

Run with the Python that ships with KiCad:  kicad/bin/python3 examples/build_inductor_example.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from planar_mag import inductor_pareto as ip
from planar_mag.board_reader import BoardStack, DFM
from planar_mag.ferrite_sheet import SheetSpec
from planar_mag.inductor_layout import Area, plan_coil, build_coil_layout
from planar_mag import kicad_gen, geometry


def pick(front, L_target):
    """Pareto record with the lowest DCR whose inductance is at least L_target."""
    c = [r for r in front if r["L_uH"] >= L_target]
    return min(c, key=lambda r: r["R_dc_mohm"]) if c else front[-1]


def layout_from_record(spec, rec):
    ar = spec.area.scaled(1.0 / rec["k"] ** 0.5) if rec["k"] > 1 else spec.area
    plan = plan_coil(ar, rec["w"], rec["s"], rec["N"], rec["rho_h"], rec["n_s"], rec["n_via"], spec.dfm)
    used = [spec.stack.index(n) for n in rec["layers"]]
    return plan, build_coil_layout(plan, spec.stack, used, rec["p"], spec.dfm)


def design_meta(spec, rec, plan, lay, extra=None):
    meta = {"kind": "planar_inductor", "design": {k: rec[k] for k in ("mode", "N", "w", "s", "rho_h", "n_via", "n_s", "p",
            "placement", "layers", "k", "shape")}, "results": {k: rec[k] for k in ("L_uH", "L_air_uH", "boost", "R_dc_mohm",
            "R_ac_mohm", "I_dc_A", "I_ac_A", "lim_dc", "lim_ac", "I_sat_A", "I_trace_A", "I_via_A")},
            "f_sw_Hz": spec.f_sw, "area": spec.area.meta(), "sheet": spec.sheet.meta(), "dfm": spec.dfm.meta(),
            "stackup": spec.stack.meta(), "approximations": ip.CONVENTIONS,
            "geometry": {"bx": plan["bx"], "by": plan["by"], "d0": plan["d0"], "pitch": plan["p"], "n_inner_clusters": len(plan["inner"]),
                         "n_outer_clusters": len(plan["outer"]), "inner_rotations_deg": plan["rot_inner"]}}
    if extra:
        meta.update(extra)
    return meta


def main(out_dir=None, quick=False):
    out_dir = out_dir or HERE
    spec = ip.Spec(Area("circular", D=20.0), f_sw=1.0e6)
    recs = ip.sweep(spec, ip.FAST if quick else ip.STD)
    front = ip.pareto_front(recs, "top")
    rec = pick(front, 6.0)
    plan, lay = layout_from_record(spec, rec)
    issues, metrics = geometry.validate(lay, clearance=0.127, edge_clearance=0.0)
    path = os.path.join(out_dir, "inductor_20mm_pareto.kicad_pcb")
    meta = design_meta(spec, rec, plan, lay)
    res = kicad_gen.write_inductor_pcb(lay, path, "L1_20mm_top_sheet", meta=meta, stack=spec.stack)
    drc = kicad_gen.run_drc(path, os.path.join(out_dir, "inductor_20mm_drc.json"))
    # second board: inner layers only (F.Cu / B.Cu left free, via-cluster keepouts there), both sheets
    spec2 = ip.Spec(Area("circular", D=20.0), allowed=["In1.Cu", "In2.Cu"], f_sw=1.0e6)
    recs2 = ip.sweep(spec2, ip.FAST if quick else ip.STD)
    rec2 = pick(ip.pareto_front(recs2, "both"), 4.0)
    plan2, lay2 = layout_from_record(spec2, rec2)
    path2 = os.path.join(out_dir, "inductor_20mm_inner_only.kicad_pcb")
    res2 = kicad_gen.write_inductor_pcb(lay2, path2, "L1_20mm_inner_only_both_sheets", meta=design_meta(spec2, rec2, plan2, lay2), stack=spec2.stack)
    drc2 = kicad_gen.run_drc(path2, os.path.join(out_dir, "inductor_20mm_inner_only_drc.json"))
    print(json.dumps({"inner_only": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec2.items()},
                      "readback": res2["readback"], "drc": {k: v for k, v in (drc2 or {}).items() if k != "raw"}}, default=str))
    print(json.dumps({"record": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()},
                      "layout_issues": [i.message if hasattr(i, "message") else str(i) for i in issues],
                      "readback": res["readback"], "drc": {k: v for k, v in (drc or {}).items() if k != "raw"}}, indent=1, default=str))


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
