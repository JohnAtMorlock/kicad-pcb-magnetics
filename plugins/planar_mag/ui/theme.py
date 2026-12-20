"""System & KiCad theme colors and WCAG contrast helpers (following kicad-current-density ui_study.md)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

RGB = Tuple[int, int, int]

DARK_THRESHOLD = 0.5
LIGHT_TEXT: RGB = (255, 255, 255)
DARK_TEXT: RGB = (20, 22, 26)


def relative_luminance(rgb: RGB) -> float:
    def lin(c: float) -> float:
        c = c / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(float(v)) for v in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def is_dark(rgb: RGB, threshold: float = DARK_THRESHOLD) -> bool:
    return relative_luminance(rgb) < threshold


def contrast_text(bg_rgb: RGB) -> RGB:
    return LIGHT_TEXT if is_dark(bg_rgb) else DARK_TEXT


def system_is_dark() -> bool:
    import wx
    try:
        if wx.SystemSettings.GetAppearance().IsDark():
            return True
    except Exception:
        pass
    c = wx.SystemSettings.GetColour(wx.SYS_COLOUR_WINDOW)
    return is_dark((c.Red(), c.Green(), c.Blue()))


@dataclass(frozen=True)
class Palette:
    dark: bool
    bg: RGB
    panel: RGB
    card: RGB
    border: RGB
    text: RGB
    muted: RGB
    accent: RGB
    ok_bg: RGB
    ok_fg: RGB
    warn_bg: RGB
    warn_fg: RGB
    err_bg: RGB
    err_fg: RGB
    dirty_bg: RGB
    # Canvas & magnetics semantic colors
    canvas_bg: RGB
    grid: RGB
    ferrite: RGB
    ferrite_edge: RGB
    fr4: RGB
    pri_cu: RGB
    sec_cu: RGB
    fringe: RGB
    # KiCad copper layer colors (F.Cu, In1..In6, B.Cu)
    kicad_layers: Tuple[RGB, ...]


def get_palette(dark: bool | None = None) -> Palette:
    if dark is None:
        dark = system_is_dark()
    if dark:
        return Palette(
            dark=True,
            bg=(30, 32, 36),
            panel=(38, 41, 46),
            card=(46, 50, 58),
            border=(74, 80, 92),
            text=(238, 241, 246),
            muted=(162, 170, 184),
            accent=(78, 154, 241),
            ok_bg=(28, 72, 46),
            ok_fg=(142, 236, 175),
            warn_bg=(82, 62, 20),
            warn_fg=(250, 212, 118),
            err_bg=(92, 32, 36),
            err_fg=(255, 165, 168),
            dirty_bg=(74, 64, 34),
            canvas_bg=(24, 27, 32),
            grid=(48, 53, 62),
            ferrite=(108, 116, 130),
            ferrite_edge=(170, 178, 192),
            fr4=(56, 86, 62),
            pri_cu=(238, 132, 64),
            sec_cu=(66, 184, 214),
            fringe=(250, 190, 62),
            kicad_layers=(
                (230, 78, 78),    # F.Cu
                (224, 176, 58),   # In1.Cu
                (76, 194, 120),   # In2.Cu
                (78, 174, 230),   # In3.Cu
                (198, 118, 232),  # In4.Cu
                (235, 136, 76),   # In5.Cu
                (118, 206, 196),  # In6.Cu
                (74, 132, 235),   # B.Cu
            ),
        )
    return Palette(
        dark=False,
        bg=(245, 246, 248),
        panel=(252, 252, 253),
        card=(255, 255, 255),
        border=(208, 213, 222),
        text=(24, 28, 34),
        muted=(96, 104, 118),
        accent=(26, 106, 212),
        ok_bg=(226, 246, 232),
        ok_fg=(20, 108, 52),
        warn_bg=(254, 243, 210),
        warn_fg=(142, 92, 10),
        err_bg=(253, 230, 232),
        err_fg=(168, 32, 42),
        dirty_bg=(255, 248, 214),
        canvas_bg=(250, 251, 253),
        grid=(226, 230, 238),
        ferrite=(94, 102, 114),
        ferrite_edge=(52, 58, 66),
        fr4=(188, 218, 190),
        pri_cu=(212, 96, 32),
        sec_cu=(24, 132, 168),
        fringe=(235, 148, 24),
        kicad_layers=(
            (200, 52, 52),    # F.Cu
            (184, 132, 22),   # In1.Cu
            (38, 144, 78),    # In2.Cu
            (32, 128, 186),   # In3.Cu
            (146, 68, 184),   # In4.Cu
            (198, 94, 38),    # In5.Cu
            (36, 148, 140),   # In6.Cu
            (44, 96, 198),    # B.Cu
        ),
    )


def wx_col(rgb: RGB):
    import wx
    return wx.Colour(int(rgb[0]), int(rgb[1]), int(rgb[2]))


def apply_contrast(root) -> int:
    """Ensure text controls remain legible in both light and dark desktop themes."""
    import wx
    kinds = tuple(
        k for k in (getattr(wx, n, None) for n in ("TextCtrl", "Choice", "ComboBox", "ListCtrl"))
        if isinstance(k, type)
    )
    n = 0
    stack = [root]
    while stack:
        w = stack.pop()
        stack.extend(w.GetChildren())
        if not isinstance(w, kinds):
            continue
        c = w.GetBackgroundColour()
        if c.IsOk():
            bg = (c.Red(), c.Green(), c.Blue())
            w.SetForegroundColour(wx.Colour(*contrast_text(bg)))
            n += 1
    return n
