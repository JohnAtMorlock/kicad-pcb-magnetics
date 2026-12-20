"""Build the 1 MHz E22/6/16 example board, check it, run KiCad DRC and print the summary.
Run with KiCad's Python:  <kicad>/bin/python3 examples/build_example.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from planar_mag import example, kicad_gen  # noqa: E402

rep = example.run(HERE)
print("pcbnew read-back:", rep["pcb"])
print("own validator findings:", rep["issues"], rep["metrics"])
drc = kicad_gen.run_drc(os.path.join(HERE, rep["pcb_path"]))
print("KiCad DRC:", drc and {k: v for k, v in drc.items() if k not in ("raw", "report")})
