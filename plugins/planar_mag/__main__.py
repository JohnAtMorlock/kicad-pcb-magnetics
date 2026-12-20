"""python -m planar_mag example [out_dir]   - build, check and analyse the E22 1 MHz example
python -m planar_mag cores                  - list the core library
"""
import json
import os
import sys

from . import cores


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "cores"
    if cmd == "cores":
        for c in cores.CORES.values():
            print("%-11s Ae %6.1f mm2  le %5.1f mm  Ve %7.0f mm3  window %.1f x %.1f mm  [%s]" %
                  (c.name, c.Ae, c.le, c.Ve, c.window_width, c.window_height("EI"), c.confidence))
        return 0
    if cmd == "example":
        from . import example
        out = argv[2] if len(argv) > 2 else os.path.join(os.getcwd(), "examples")
        rep = example.run(out, write_pcb=True)
        print(json.dumps({k: rep[k] for k in ("issues", "metrics", "compare")}, indent=1, default=str))
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
