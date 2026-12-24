"""KiCad PCB Magnetics - Unified KiCad 10 ActionPlugin entry point.

Registers two ActionPlugins inside KiCad PCB Editor -> Tools -> External Plugins:
  1. Planar Inductor Designer (planar_mag): pure-Python rectangular/circular/core inductor Pareto designer.
  2. Planar Magnetics PCB Designer (planar_magnetics_plugin + planar_engine): 100 kHz - 10 MHz
     transformer & multi-layer spiral physics/EM suite with pure-Python PEEC, 2D axisymmetric FEM,
     FasterCap/FastHenry bridges, coil-array mutual inductance (M_ij), and SPICE/KiCad exporters.

Set PLANAR_MAGNETICS_NO_AUTOREGISTER=1 in the environment to import headlessly without registering.
"""
import os
import sys
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
for _p in (_HERE, os.path.join(_REPO_ROOT, "src"), _REPO_ROOT):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)


def _register_all() -> None:
    if os.environ.get("PLANAR_MAGNETICS_NO_AUTOREGISTER") == "1":
        return
    try:
        import pcbnew  # noqa: F401
    except Exception:
        return

    errors = []
    try:
        from planar_magnetics_action import PlanarMagneticsPlugin
        PlanarMagneticsPlugin().register()
    except Exception:
        errors.append(traceback.format_exc())

    try:
        os.environ["PLANAR_MAGNETICS_DEFER_REGISTER"] = "1"
        from planar_magnetics_plugin import register_plugin
        register_plugin()
    except Exception:
        errors.append(traceback.format_exc())
    finally:
        os.environ.pop("PLANAR_MAGNETICS_DEFER_REGISTER", None)

    if errors:
        try:
            with open(os.path.join(_HERE, "load_error.log"), "w", encoding="utf-8") as _fh:
                _fh.write("\n---\n".join(errors))
        except Exception:
            pass


_register_all()
