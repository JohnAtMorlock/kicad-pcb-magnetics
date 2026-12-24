"""Command-line interface for planar-engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from .benchmarks.published import build_epc9149_benchmark, build_spiral_2l_20mm_benchmark
from .benchmarks.scorecard import format_before_after_table, format_scorecard_table, run_scorecard
from .pareto import ParetoSweepConfig, format_pareto_table, run_pareto_sweep
from .exporters.kicad import (
    export_spiral_kicad_mod,
    export_spiral_kicad_pcb,
    export_transformer_kicad_mod,
    export_transformer_kicad_pcb,
    verify_kicad_pcb_with_cli,
)
from .exporters.spice import (
    export_spiral_spice_subckt,
    export_transformer_spice_subckt,
    verify_spice_with_ngspice,
)
from .models.cores import list_cores
from .models.geometry import InterleavedPlanarTransformer, PCBStackup, PlanarSpiralInductor
from .models.materials import list_materials
from .physics.analyzer import analyze_spiral, analyze_transformer
from .physics.vias import ViaDesignError
from .solvers import extract_capacitance, extract_spiral_em


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="planar-engine",
        description="Open-source planar magnetics PCB design & physics engine (100 kHz - 10 MHz)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-cores", help="List built-in published planar ferrite cores")
    sub.add_parser("list-materials", help="List built-in published ferrite materials")
    p_sc = sub.add_parser("scorecard", help="Run validation scorecard against published hardware benchmarks")
    p_sc.add_argument("--field-solvers", action="store_true", help="Include 2D FEM + 3D PEEC/FastHenry field-solver comparison")
    p_sc.add_argument("--backend", choices=["python", "native"], default="python", help="Field solver backend (default: pure-Python)")

    p_xfmr = sub.add_parser("analyze-xfmr", help="Analyze an interleaved planar transformer")
    p_xfmr.add_argument("--name", default="PlanarXfmr")
    p_xfmr.add_argument("--core", default="E32/6/20")
    p_xfmr.add_argument("--material", default="3F46")
    p_xfmr.add_argument("--sequence", default="P,S,P,S", help="Comma-separated layer stackup, e.g. P,S,P,S")
    p_xfmr.add_argument("--turns-p", type=int, default=2)
    p_xfmr.add_argument("--turns-s", type=int, default=1)
    p_xfmr.add_argument("--copper-oz", type=float, default=2.0)
    p_xfmr.add_argument("--gap-um", type=float, default=100.0)
    p_xfmr.add_argument("--freq-mhz", type=float, default=1.0)
    p_xfmr.add_argument("--vpri", type=float, default=48.0)
    p_xfmr.add_argument("--ipri", type=float, default=10.0)
    p_xfmr.add_argument("--pout", type=float, default=500.0)
    p_xfmr.add_argument("--export-dir", default=None, help="Optional folder to write .kicad_mod, .kicad_pcb, .lib")

    p_sp = sub.add_parser("analyze-spiral", help="Analyze a multi-layer planar spiral inductor")
    p_sp.add_argument("--name", default="Spiral2L")
    p_sp.add_argument("--shape", choices=["rectangular", "octagonal", "circular"], default="rectangular")
    p_sp.add_argument("--od-mm", type=float, default=20.0)
    p_sp.add_argument("--turns", type=int, default=5)
    p_sp.add_argument("--layers", type=int, default=2)
    p_sp.add_argument("--width-mm", type=float, default=0.6)
    p_sp.add_argument("--gap-mm", type=float, default=0.3)
    p_sp.add_argument("--freq-mhz", type=float, default=5.0)
    p_sp.add_argument("--export-dir", default=None)
    p_sp.add_argument("--run-solvers", action="store_true", help="Also run 3D PEEC & capacitance BEM")
    p_sp.add_argument("--backend", choices=["python", "native"], default="python", help="Field solver backend (default: pure-Python)")

    p_sw = sub.add_parser("sweep", help="Run a 1-10 MHz Pareto design-space sweep (transformer or spiral)")
    p_sw.add_argument("--topology", choices=["transformer", "spiral"], default="transformer")
    p_sw.add_argument("--freqs-mhz", default="1,2,3,5", help="Comma-separated frequencies in MHz")
    p_sw.add_argument("--vpri", type=float, default=48.0)
    p_sw.add_argument("--ipri", type=float, default=10.0)
    p_sw.add_argument("--pout", type=float, default=500.0)
    p_sw.add_argument("--target-l-uh", type=float, default=None, help="Optional target inductance [uH] for spiral sweeps")
    p_sw.add_argument("--irms", type=float, default=3.0, help="RMS current [A] for spiral sweeps")
    p_sw.add_argument("--max-dt", type=float, default=65.0, help="Max estimated temperature rise [C]")
    p_sw.add_argument("--verify-top", type=int, default=0, help="Auto-verify top N Pareto finalists with EM field solvers")
    p_sw.add_argument("--backend", choices=["python", "native"], default="python", help="Field solver backend (default: pure-Python)")
    p_sw.add_argument("--out-json", default=None, help="Optional path to save Pareto front JSON")

    args = parser.parse_args(argv)

    if args.cmd == "list-cores":
        print("\n".join(list_cores()))
        return 0
    if args.cmd == "list-materials":
        print("\n".join(list_materials()))
        return 0
    if args.cmd == "scorecard":
        base = run_scorecard(use_field_solvers=False)
        if getattr(args, "field_solvers", False):
            backend = getattr(args, "backend", "python")
            m2 = run_scorecard(use_field_solvers=True, solver_backend=backend)
            lbl = "pyFEM+pyPEEC" if backend == "python" else "M2 (FEM+FH3D)"
            print(format_before_after_table(base, m2, solver_label=lbl))
        else:
            print(format_scorecard_table(base))
        return 0
    if args.cmd == "sweep":
        freqs = [float(x.strip()) for x in args.freqs_mhz.split(",") if x.strip()]
        cfg = ParetoSweepConfig(
            topology=args.topology,
            freqs_mhz=freqs,
            v_pri_v=args.vpri,
            i_pri_rms_a=args.ipri,
            p_out_w=args.pout,
            target_l_uh=args.target_l_uh,
            i_rms_a=args.irms,
            max_delta_t_c=args.max_dt,
            verify_top_n=args.verify_top,
            solver_backend=getattr(args, 'backend', 'python'),
        )
        res = run_pareto_sweep(cfg)
        print(format_pareto_table(res))
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")
            print(f"Saved Pareto results to {args.out_json}")
        return 0
    if args.cmd == "analyze-xfmr":
        seq = [s.strip() for s in args.sequence.split(",") if s.strip()]
        xfmr = InterleavedPlanarTransformer.from_sequence(
            name=args.name,
            core_name=args.core,
            material_name=args.material,
            sequence=seq,
            turns_per_primary_layer=args.turns_p,
            turns_per_secondary_layer=args.turns_s,
            copper_oz=args.copper_oz,
            gap_m=args.gap_um * 1e-6,
        )
        rep = analyze_transformer(
            xfmr,
            freq_hz=args.freq_mhz * 1e6,
            v_pri_v=args.vpri,
            i_pri_rms_a=args.ipri,
            p_out_w=args.pout,
        )
        print(json.dumps(rep.to_dict(), indent=2))
        if args.export_dir:
            ed = Path(args.export_dir)
            ed.mkdir(parents=True, exist_ok=True)
            try:
                (ed / f"{args.name}.kicad_mod").write_text(export_transformer_kicad_mod(xfmr), encoding="utf-8")
                pcb_p = ed / f"{args.name}.kicad_pcb"
                pcb_p.write_text(export_transformer_kicad_pcb(xfmr), encoding="utf-8")
            except ViaDesignError as exc:
                print(f"ERROR: {exc}")
                return 2
            subckt, _ = export_transformer_spice_subckt(xfmr, v_pri_v=args.vpri, i_pri_rms_a=args.ipri)
            (ed / f"{args.name}.lib").write_text(subckt, encoding="utf-8")
            print("Exported KiCad + SPICE to", ed)
            print("kicad-cli check:", verify_kicad_pcb_with_cli(pcb_p))
            print("ngspice check:", verify_spice_with_ngspice(subckt, args.name, is_transformer=True))
        return 0
    if args.cmd == "analyze-spiral":
        spiral = PlanarSpiralInductor(
            name=args.name,
            shape=args.shape,
            outer_diameter_m=args.od_mm * 1e-3,
            turns_per_layer=args.turns,
            trace_width_m=args.width_mm * 1e-3,
            trace_spacing_m=args.gap_mm * 1e-3,
            stackup=PCBStackup(num_layers=args.layers, copper_oz=2.0, dielectric_thickness_m=1.5e-3),
        )
        rep = analyze_spiral(spiral, freq_hz=args.freq_mhz * 1e6)
        print(json.dumps(rep.to_dict(), indent=2))
        if args.export_dir:
            ed = Path(args.export_dir)
            ed.mkdir(parents=True, exist_ok=True)
            try:
                (ed / f"{args.name}.kicad_mod").write_text(export_spiral_kicad_mod(spiral), encoding="utf-8")
                pcb_p = ed / f"{args.name}.kicad_pcb"
                pcb_p.write_text(export_spiral_kicad_pcb(spiral), encoding="utf-8")
            except ViaDesignError as exc:
                print(f"ERROR: {exc}")
                return 2
            subckt, _ = export_spiral_spice_subckt(spiral)
            (ed / f"{args.name}.lib").write_text(subckt, encoding="utf-8")
            print("Exported KiCad + SPICE to", ed)
        if args.run_solvers:
            backend = getattr(args, "backend", "python")
            fh = extract_spiral_em(spiral, freqs_hz=[100e3, args.freq_mhz * 1e6], backend=backend)
            fc = extract_capacitance(spiral, backend=backend)
            print(f"PEEC ({backend}): L(fmin)={fh.l_port0_h[0]*1e6:.3f} uH, R(fmax)={fh.r_port0_ohm[-1]:.4f} Ohm")
            print(f"BEM ({backend}) C_matrix [pF]:\n{fc.cap_matrix_f * 1e12}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
