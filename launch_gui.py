#!/usr/bin/env python3
"""Standalone launcher for the Planar Inductor Designer wxPython GUI."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from planar_mag.ui.dialog import main

if __name__ == "__main__":
    raise SystemExit(main())
