"""Planar Inductor Designer - KiCad 10 ActionPlugin entry point.

Installation (zero extra steps, no pip packages):
  Copy this whole folder (the one containing this __init__.py, planar_magnetics_action.py, icon.png and the
  planar_mag/ package) into KiCad's scripting plugins directory, e.g.
    Linux    ~/.local/share/kicad/10.0/scripting/plugins/planar_magnetics/
    Windows  %USERPROFILE%\Documents\KiCad\10.0\scripting\plugins\planar_magnetics\
    macOS    ~/Documents/KiCad/10.0/scripting/plugins/planar_magnetics/
  then PCB Editor -> Tools -> External Plugins -> Refresh Plugins.
"""
import os
import sys
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(os.path.dirname(_HERE), "src")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from planar_magnetics_action import PlanarMagneticsPlugin
    PlanarMagneticsPlugin().register()
except Exception:   # never break KiCad start-up
    try:
        with open(os.path.join(_HERE, "load_error.log"), "w", encoding="utf-8") as _fh:
            _fh.write(traceback.format_exc())
    except Exception:
        pass
