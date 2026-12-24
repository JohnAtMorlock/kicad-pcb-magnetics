"""System / KiCad theme palette & WCAG contrast helpers for Planar Magnetics KiCad plugin.

Follows kicad-current-density/docs/ui_study.md Section 4:
- Derives all dialog colours from wx.SystemSettings and wx.SystemAppearance.IsDark()
- Guarantees WCAG >= 4.5:1 text contrast (3.0:1 for muted/accent)
- Never relies on colour alone (always paired with text/symbols such as ✓, ⚠, ✗)
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

RGB = Tuple[int, int, int]

DARK_THRESHOLD = 0.5
LIGHT_TEXT: RGB = (255, 255, 255)
DARK_TEXT: RGB = (0, 0, 0)


def relative_luminance(rgb: Sequence[float]) -> float:
    """WCAG relative luminance of an (r, g, b) colour (0..255 each)."""
    def _lin(c: float) -> float:
        x = c / 255.0
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4

    r, g, b = (_lin(float(c)) for c in tuple(rgb)[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def is_dark(rgb: Sequence[float], threshold: float = DARK_THRESHOLD) -> bool:
    return relative_luminance(rgb) < threshold


def contrast_ratio(a: Sequence[float], b: Sequence[float]) -> float:
    la, lb = sorted((relative_luminance(a), relative_luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def readable_on(bg: Sequence[float], candidates: Sequence[RGB], minimum: float = 4.5) -> RGB:
    """Return the first candidate colour with contrast >= minimum against bg, else black or white."""
    for c in candidates:
        if contrast_ratio(bg, c) >= minimum:
            return (int(c[0]), int(c[1]), int(c[2]))
    return LIGHT_TEXT if is_dark(bg) else DARK_TEXT


def _mix(a: Sequence[float], b: Sequence[float], t: float) -> RGB:
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))  # type: ignore[return-value]


def system_palette(
    window_bg: RGB,
    window_fg: RGB,
    button_bg: Optional[RGB] = None,
    highlight: Optional[RGB] = None,
    dark: Optional[bool] = None,
) -> Dict[str, Any]:
    """Derive a complete high-contrast UI palette from host desktop / KiCad widget colours."""
    bg, fg = tuple(window_bg), tuple(window_fg)
    if dark is None:
        dark = is_dark(bg)

    panel = _mix(bg, fg, 0.04)
    field = _mix(bg, fg, 0.08)
    muted = readable_on(bg, [_mix(fg, bg, 0.35), fg], 3.0)

    if dark:
        accent_c, warn_c, err_c, ok_c = (255, 170, 90), (255, 205, 60), (255, 110, 100), (120, 210, 120)
    else:
        accent_c, warn_c, err_c, ok_c = (176, 78, 0), (140, 95, 0), (190, 20, 20), (20, 120, 40)

    accent = readable_on(bg, [accent_c], 3.0)
    warn = readable_on(bg, [warn_c], 4.5)
    error = readable_on(bg, [err_c], 4.5)
    ok = readable_on(bg, [ok_c], 4.5)

    hl = tuple(highlight) if highlight else ((60, 110, 180) if not dark else (70, 120, 190))
    invalid_bg: RGB = (120, 30, 30) if dark else (255, 214, 214)
    invalid_fg = readable_on(invalid_bg, [LIGHT_TEXT, DARK_TEXT], 4.5)
    solve_bg: RGB = (195, 90, 25)
    solve_fg = readable_on(solve_bg, [LIGHT_TEXT, DARK_TEXT], 4.5)

    return {
        "dark": dark,
        "bg": bg,
        "panel": panel,
        "field": field,
        "fg": readable_on(bg, [fg, LIGHT_TEXT, DARK_TEXT], 4.5),
        "muted": muted,
        "accent": accent,
        "warn": warn,
        "error": error,
        "ok": ok,
        "invalid_bg": invalid_bg,
        "invalid_fg": invalid_fg,
        "solve_bg": solve_bg,
        "solve_fg": solve_fg,
        "gauge": hl,
        "button_bg": tuple(button_bg) if button_bg else panel,
    }


def palette_from_wx() -> Dict[str, Any]:
    """Query wx.SystemSettings for the active desktop/KiCad palette."""
    import wx

    def _rgb(c: Any) -> RGB:
        return (int(c.Red()), int(c.Green()), int(c.Blue()))

    bg = _rgb(wx.SystemSettings.GetColour(wx.SYS_COLOUR_WINDOW))
    fg = _rgb(wx.SystemSettings.GetColour(wx.SYS_COLOUR_WINDOWTEXT))
    btn = _rgb(wx.SystemSettings.GetColour(wx.SYS_COLOUR_BTNFACE))
    hl = _rgb(wx.SystemSettings.GetColour(wx.SYS_COLOUR_HIGHLIGHT))
    dark: Optional[bool] = None
    try:
        dark = bool(wx.SystemSettings.GetAppearance().IsDark())
    except Exception:
        dark = is_dark(bg)
    return system_palette(bg, fg, button_bg=btn, highlight=hl, dark=dark)


def apply_contrast(root: Any) -> int:
    """Walk wx widget tree and ensure dark text-entry / list controls use light foreground text."""
    import wx

    kinds = tuple(
        k
        for k in (
            getattr(wx, n, None)
            for n in ("TextCtrl", "SpinCtrl", "SpinCtrlDouble", "ComboBox", "Choice", "ListCtrl")
        )
        if isinstance(k, type)
    )
    count = 0
    stack = [root]
    while stack:
        w = stack.pop()
        stack.extend(w.GetChildren())
        if not isinstance(w, kinds):
            continue
        c = w.GetBackgroundColour()
        if not c.IsOk():
            continue
        bg = (int(c.Red()), int(c.Green()), int(c.Blue()))
        fg = wx.Colour(*readable_on(bg, [LIGHT_TEXT, DARK_TEXT], 4.5))
        w.SetForegroundColour(fg)
        if isinstance(w, wx.ListCtrl):
            w.SetTextColour(fg)
        count += 1
    if count:
        root.Refresh()
    return count
