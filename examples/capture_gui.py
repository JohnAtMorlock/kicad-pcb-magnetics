"""Capture the pure-magnetics GUI in one mode (run each mode in its own xvfb-run so the screen repaints cleanly).

Usage:  xvfb-run -a <kicad-python> examples/capture_gui.py transformer [preset-index] [view]
        xvfb-run -a <kicad-python> examples/capture_gui.py inductor    [preset-index] [view]
Writes screenshots/gui_<mode>.png
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))
import wx
from planar_mag import presets
from planar_mag.ui.dialog import PlanarMagneticsFrame

mode = sys.argv[1] if len(sys.argv) > 1 else "transformer"
idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
view = sys.argv[3] if len(sys.argv) > 3 else "Cross-Section"

app = wx.App(False)
frame = PlanarMagneticsFrame(dark=False)
frame.Show()
frame.canvas.UnsetToolTip()
wx.Yield()
time.sleep(0.6)

frame.set_mode(mode)
frame._apply_preset(presets.presets_for(mode)[idx].name)
frame._select_view(view)
frame.Layout()
for _ in range(10):
    wx.Yield()
    time.sleep(0.05)
# park the pointer away from the window so no hover tooltip can appear over the canvas
try:
    wx.GetMouseState()
    frame.WarpPointer(-1, -1)
except Exception:
    pass
frame.Refresh()
frame.Update()
for _ in range(10):
    wx.Yield()
    time.sleep(0.05)

size = frame.GetSize()
bmp = wx.Bitmap(size)
dc = wx.MemoryDC(bmp)
src = wx.ScreenDC()
pos = frame.GetScreenPosition()
dc.Blit(0, 0, size.width, size.height, src, pos.x, pos.y)
dc.SelectObject(wx.NullBitmap)
out = os.path.join(HERE, "screenshots", "gui_%s.png" % mode)
bmp.SaveFile(out, wx.BITMAP_TYPE_PNG)
print(out, size, frame._mode, frame.canvas.view, frame.preset_choice.GetStringSelection(), "|", frame.status_lbl.GetLabel())
frame.Destroy()
