"""2D AC magnetic FEA verification for planar transformers using xfemm (femmcli).

Discovers femmcli on PATH or via the XFEMM_BIN / FEMMCLI_BIN environment
variables (no hardcoded paths). Gracefully reports unavailability if not installed.
"""
from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import analysis
from .cores import get_material
from .geometry import Layout


def find_femmcli(explicit: Optional[str] = None) -> Optional[str]:
    """Locate the native xfemm femmcli binary on PATH or via env vars."""
    if explicit is not None:
        return explicit if (os.path.isfile(explicit) and os.access(explicit, os.X_OK)) else None
    candidates = [
        os.environ.get("XFEMM_BIN"),
        os.environ.get("FEMMCLI_BIN"),
        shutil.which("femmcli"),
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


@dataclass
class XfemmFieldGrid:
    """2D field slice across the half-core winding window (mm, mT)."""
    xs_mm: List[float]
    ys_mm: List[float]
    b_mag_mT: List[List[float]]        # shape [ny][nx]
    b_max_mT: float
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    core_rects: List[Tuple[float, float, float, float]] = field(default_factory=list)
    cu_rects: List[Tuple[float, float, float, float, str]] = field(default_factory=list)


@dataclass
class XfemmResult:
    """Short-circuit / load-current 2D AC FEA verification result for a planar transformer."""
    f_Hz: float
    depth_mm: float
    gap_mm: float
    gap_keepout_mm: float
    R_ac_total_ref_mohm: float         # total AC resistance referred to primary (Pri + N^2*Sec)
    R_ac_pri_mohm: float               # primary AC resistance
    R_ac_sec_mohm: float               # secondary AC resistance (parallel layers combined)
    L_leak_nH: float                   # leakage inductance referred to primary
    P_cu_ac_W: float                   # total AC copper loss at operating Ip_rms
    P_cu_pri_W: float
    P_cu_sec_W: float
    field: Optional[XfemmFieldGrid] = None
    elapsed_s: float = 0.0
    solver_path: str = ""


_COMPLEX_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?:\s*([+-])\s*[Ii]\*?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?))?\s*$"
)


def _parse_femm_complex(token: str) -> complex:
    s = token.strip()
    m = _COMPLEX_RE.match(s)
    if m:
        re_v = float(m.group(1))
        im_v = 0.0
        if m.group(2) and m.group(3):
            im_v = float(m.group(3)) * (-1.0 if m.group(2) == "-" else 1.0)
        return complex(re_v, im_v)
    s2 = s.replace("I*", "j").replace("i*", "j").replace(" ", "")
    try:
        return complex(s2)
    except ValueError:
        return 0.0j


def _sigma_cu_MS_m(T_cu: float) -> float:
    """Copper conductivity in MS/m at temperature T_cu (deg C)."""
    rho = 1.7241e-8 * (1.0 + 0.00393 * (T_cu - 20.0))
    return (1.0 / rho) * 1e-6


def _build_xfmr_geometry_2d(layout: Layout, op: analysis.Operating, gap_keepout_mm: float = 0.0) -> Dict:
    """Build 2D half-core geometry (x >= 0) in mm for xfemm planar AC analysis."""
    P = layout.params
    spec = P["spec"]
    core = P["core"]
    halves = P["halves"]
    st = layout.stackup
    seq = P["sequence"]

    x_c = core.F / 2.0                          # centre leg outer face
    x_w = core.E_in / 2.0                       # outer leg inner face
    x_out = core.A / 2.0                        # core outer face
    h_win = core.window_height(halves)          # total window height (mm)
    yoke = max(1.2, min(core.F * 0.5, core.h_half * 0.7))

    gap = max(0.0, float(op.gap_mm))
    if gap > 0.0:
        if halves == "EE":
            gap_y0 = (h_win - gap) / 2.0
            gap_y1 = gap_y0 + gap
        else:
            gap_y0 = 0.0
            gap_y1 = gap
    else:
        gap_y0 = gap_y1 = -1.0

    pcb_h = st.thickness_mm
    pcb_y0 = max(0.05, (h_win - pcb_h) / 2.0)

    x_start = x_c + spec.slot_tol / 2.0 + spec.edge_clr + max(0.0, gap_keepout_mm)
    x_max_cu = x_w - spec.slot_tol / 2.0 - spec.edge_clr

    cu_blocks: List[Tuple[float, float, float, float, str]] = []
    y_cur = pcb_y0
    for li, ch in enumerate(seq):
        th = st.cu_um[li] * 1e-3
        info = layout.layer_info.get(li, {})
        if ch == "P":
            n_t = int(info.get("turns", spec.n_p))
            w = float(info.get("width", spec.w_p))
            pitch = float(info.get("pitch", spec.pitch_p))
            avail = max(0.2, x_max_cu - x_start)
            span = (n_t - 1) * pitch + w
            if span > avail and span > 0:
                scale = avail / span
                w *= scale
                pitch *= scale
            for t in range(n_t):
                x0 = x_start + t * pitch
                x1 = min(x_max_cu, x0 + w)
                if x1 - x0 > 0.03:
                    cu_blocks.append((x0, y_cur, x1, y_cur + th, "P"))
        else:
            x0 = x_start
            x1 = max(x0 + 0.1, x_max_cu)
            cu_blocks.append((x0, y_cur, x1, y_cur + th, "S"))
        y_cur += th
        if li < len(st.diel_um):
            y_cur += st.diel_um[li] * 1e-3

    layers = analysis.stack_layers(layout)
    mlt_mm = (layers[0].length / max(1, layers[0].turns)) * 1e3 if layers else 2.0 * (core.F + core.C)

    return {
        "x_c": x_c, "x_w": x_w, "x_out": x_out, "h_win": h_win, "yoke": yoke,
        "gap": gap, "gap_y0": gap_y0, "gap_y1": gap_y1, "halves": halves,
        "cu_blocks": cu_blocks, "mlt_mm": mlt_mm,
        "n_p_total": spec.n_p * seq.count("P"),
        "n_s_layers": max(1, seq.count("S")),
    }


def _lua_script(geom: dict, op: analysis.Operating, workdir: str, nx: int = 44, ny: int = 30):
    mat = get_material(op.material)
    sigma = _sigma_cu_MS_m(op.T_cu)
    x_c, x_w, x_out, h_win, yoke = geom["x_c"], geom["x_w"], geom["x_out"], geom["h_win"], geom["yoke"]
    gap, gy0, gy1 = geom["gap"], geom["gap_y0"], geom["gap_y1"]
    n_p = geom["n_p_total"]
    n_s_layers = geom["n_s_layers"]

    i_pri = 1.0
    i_sec_per_layer = -float(n_p) / float(n_s_layers)

    lines: List[str] = [
        "newdocument(0)",
        f'mi_probdef({op.f:.6g}, "millimeters", "planar", 1e-8, {geom["mlt_mm"]:.6f}, 30)',
        'mi_addmaterial("Air", 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0)',
        f'mi_addmaterial("Ferrite", {mat.mu_i:.4g}, {mat.mu_i:.4g}, 0, 0, 0, 0, 0, 1, 0, 0, 0)',
        f'mi_addmaterial("Copper", 1, 1, 0, 0, {sigma:.6f}, 0, 0, 1, 0, 0, 0)',
        f'mi_addcircprop("Pri", {i_pri:.6f}, 1)',
        f'mi_addcircprop("Sec", {i_sec_per_layer:.6f}, 1)',
        'mi_addboundprop("A0", 0, 0, 0, 0, 0, 0, 0, 0, 0)',
        "function add_rect(x0, y0, x1, y1)",
        "  mi_addnode(x0, y0); mi_addnode(x1, y0); mi_addnode(x1, y1); mi_addnode(x0, y1)",
        "  mi_addsegment(x0, y0, x1, y0); mi_addsegment(x1, y0, x1, y1)",
        "  mi_addsegment(x1, y1, x0, y1); mi_addsegment(x0, y1, x0, y0)",
        "end",
    ]

    if gap > 1e-4:
        if gy0 <= 1e-6:
            pts = [
                (0.0, -yoke), (x_out, -yoke), (x_out, h_win + yoke), (0.0, h_win + yoke),
                (0.0, gy1), (x_c, gy1), (x_c, h_win), (x_w, h_win), (x_w, 0.0), (0.0, 0.0),
            ]
            axis_segs = [(0.0, gy1 * 0.5), (0.0, -yoke * 0.5), (0.0, (gy1 + h_win + yoke) * 0.5)]
            extra_axis = [(0.0, 0.0, 0.0, gy1)]
        else:
            pts = [
                (0.0, -yoke), (x_out, -yoke), (x_out, h_win + yoke), (0.0, h_win + yoke),
                (0.0, gy1), (x_c, gy1), (x_c, h_win), (x_w, h_win),
                (x_w, 0.0), (x_c, 0.0), (x_c, gy0), (0.0, gy0),
            ]
            axis_segs = [
                (0.0, (gy0 + gy1) * 0.5),
                (0.0, (-yoke + gy0) * 0.5),
                (0.0, (gy1 + h_win + yoke) * 0.5),
            ]
            extra_axis = [(0.0, gy0, 0.0, gy1)]
    else:
        pts = [(0.0, -yoke), (x_out, -yoke), (x_out, h_win + yoke), (0.0, h_win + yoke)]
        axis_segs = [(0.0, h_win * 0.5)]
        extra_axis = []

    pts_lua = ", ".join(f"{{{p[0]:.6f}, {p[1]:.6f}}}" for p in pts)
    lines.append(f"cpts = {{ {pts_lua} }}")
    lines.append("nc = getn(cpts)")
    lines.append("for k = 1, nc do")
    lines.append("  local p = cpts[k]; local kk = k + 1; if kk > nc then kk = 1 end; local q = cpts[kk]")
    lines.append("  mi_addnode(p[1], p[2]); mi_addnode(q[1], q[2]); mi_addsegment(p[1], p[2], q[1], q[2])")
    lines.append("end")
    for s in extra_axis:
        lines.append(f"mi_addsegment({s[0]:.6f}, {s[1]:.6f}, {s[2]:.6f}, {s[3]:.6f})")
    if gap <= 1e-4:
        lines.append(f"add_rect({x_c:.6f}, 0.0, {x_w:.6f}, {h_win:.6f})")

    bx = x_out * 2.2
    by0 = -yoke - x_out * 0.8
    by1 = h_win + yoke + x_out * 0.8
    lines.extend([
        f"mi_addnode(0, {by0:.6f}); mi_addnode({bx:.6f}, {by0:.6f}); mi_addnode({bx:.6f}, {by1:.6f}); mi_addnode(0, {by1:.6f})",
        f"mi_addsegment(0, {by0:.6f}, {bx:.6f}, {by0:.6f})",
        f"mi_addsegment({bx:.6f}, {by0:.6f}, {bx:.6f}, {by1:.6f})",
        f"mi_addsegment({bx:.6f}, {by1:.6f}, 0, {by1:.6f})",
        f"mi_addsegment(0, {by1:.6f}, 0, {h_win + yoke:.6f})",
        f"mi_addsegment(0, {-yoke:.6f}, 0, {by0:.6f})",
    ])

    bpts = [
        (bx * 0.5, by0),
        (bx, (by0 + by1) * 0.5),
        (bx * 0.5, by1),
        (0.0, (h_win + yoke + by1) * 0.5),
        (0.0, (-yoke + by0) * 0.5),
    ] + axis_segs
    bpts_lua = ", ".join(f"{{{p[0]:.6f}, {p[1]:.6f}}}" for p in bpts)
    lines.extend([
        f"bpts = {{ {bpts_lua} }}",
        "for k = 1, getn(bpts) do mi_selectsegment(bpts[k][1], bpts[k][2]) end",
        'mi_setsegmentprop("A0", 0, 1, 0, 0); mi_clearselected()',
    ])

    delta_mm = max(0.02, (1.0 / math.sqrt(math.pi * op.f * 4e-7 * math.pi * sigma * 1e6)) * 1e3)
    cu_mesh = max(0.025, min(0.08, delta_mm * 0.7))
    for x0, y0, x1, y1, wnd in geom["cu_blocks"]:
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        circ = "Pri" if wnd == "P" else "Sec"
        grp = 1 if wnd == "P" else 2
        lines.extend([
            f"add_rect({x0:.6f}, {y0:.6f}, {x1:.6f}, {y1:.6f})",
            f"mi_addblocklabel({cx:.6f}, {cy:.6f}); mi_selectlabel({cx:.6f}, {cy:.6f})",
            f'mi_setblockprop("Copper", 0, {cu_mesh:.5f}, "{circ}", 0, {grp}, 1); mi_clearselected()',
        ])

    core_lx = 0.5 * (x_w + x_out)
    core_ly = 0.5 * h_win
    win_air_x = 0.5 * (x_c + x_w)
    win_air_y = max(0.02, min(0.15, (geom["cu_blocks"][0][1] * 0.5) if geom["cu_blocks"] else h_win * 0.5))
    lines.extend([
        f"mi_addblocklabel({core_lx:.6f}, {core_ly:.6f}); mi_selectlabel({core_lx:.6f}, {core_ly:.6f})",
        f'mi_setblockprop("Ferrite", 0, {max(0.25, (x_out - x_w) * 0.35):.4f}, "<None>", 0, 0, 0); mi_clearselected()',
        f"mi_addblocklabel({win_air_x:.6f}, {win_air_y:.6f}); mi_selectlabel({win_air_x:.6f}, {win_air_y:.6f})",
        f'mi_setblockprop("Air", 0, {max(0.15, (x_w - x_c) * 0.08):.4f}, "<None>", 0, 0, 0); mi_clearselected()',
        f"mi_addblocklabel({bx * 0.85:.6f}, {by1 * 0.75:.6f}); mi_selectlabel({bx * 0.85:.6f}, {by1 * 0.75:.6f})",
        'mi_setblockprop("Air", 1, 0, "<None>", 0, 0, 0); mi_clearselected()',
    ])

    fem_path = os.path.join(workdir, "planar_xfmr.fem").replace("\\", "/")
    fld_path = os.path.join(workdir, "field.txt").replace("\\", "/")
    lines.extend([
        f'mi_saveas("{fem_path}")',
        "mi_analyze(1)",
        "mi_loadsolution()",
        'ip, vp, flp = mo_getcircuitproperties("Pri")',
        'is, vs, fls = mo_getcircuitproperties("Sec")',
        'print("CIRC_PRI", ip, vp, flp)',
        'print("CIRC_SEC", is, vs, fls)',
        "mo_groupselectblock(1); p_pri = mo_blockintegral(4); mo_clearblock()",
        "mo_groupselectblock(2); p_sec = mo_blockintegral(4); mo_clearblock()",
        'print("LOSS_PRI", p_pri)',
        'print("LOSS_SEC", p_sec)',
    ])

    gx0, gx1 = 0.02, x_out + 0.5
    gy_lo, gy_hi = -yoke - 0.3, h_win + yoke + 0.3
    lines.extend([
        f'gf = openfile("{fld_path}", "w")',
        f"for iy = 0, {ny - 1} do",
        f"  local yy = {gy_lo:.6f} + iy * {(gy_hi - gy_lo) / max(1, ny - 1):.6f}",
        f"  for ix = 0, {nx - 1} do",
        f"    local xx = {gx0:.6f} + ix * {(gx1 - gx0) / max(1, nx - 1):.6f}",
        "    local a, b1, b2 = mo_getpointvalues(xx, yy)",
        '    write(gf, abs(b1), " ", abs(b2), " ")',
        "  end",
        '  write(gf, "\\n")',
        "end",
        "closefile(gf)",
        "mo_close()",
    ])
    return "\n".join(lines) + "\n", (gx0, gx1, gy_lo, gy_hi, nx, ny)


def verify_transformer_xfemm(
    layout: Layout,
    op: analysis.Operating,
    gap_keepout_mm: float = 0.0,
    binary: Optional[str] = None,
    timeout: float = 60.0,
    cancel_event: Optional[threading.Event] = None,
    grid_size: Tuple[int, int] = (44, 30),
) -> XfemmResult:
    """Run 2D AC magnetic FEA via xfemm (femmcli) and return verified R_ac, L_lk, and 2D |B| field."""
    t0 = time.monotonic()
    exe = find_femmcli(binary)
    if not exe:
        raise FileNotFoundError(
            "femmcli (xfemm) not found on PATH. Install xfemm or set XFEMM_BIN to enable 2D FEA verification."
        )

    geom = _build_xfmr_geometry_2d(layout, op, gap_keepout_mm=gap_keepout_mm)
    with tempfile.TemporaryDirectory(prefix="planar_xfemm_") as workdir:
        lua_src, grid_meta = _lua_script(geom, op, workdir, nx=grid_size[0], ny=grid_size[1])
        lua_path = os.path.join(workdir, "verify.lua")
        with open(lua_path, "w", encoding="utf-8") as fh:
            fh.write(lua_src)

        proc = subprocess.Popen(
            [exe, "-q", f"--lua-script={lua_path}"],
            cwd=workdir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + timeout
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise InterruptedError("xfemm verification cancelled by user")
            if time.monotonic() > deadline:
                proc.kill()
                raise TimeoutError(f"xfemm timed out after {timeout:.0f} s")
            time.sleep(0.05)

        stdout, stderr = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"xfemm failed (rc={proc.returncode}): {(stderr or stdout).strip()[:300]}")

        ip = vp = isec = vsec = 0.0j
        loss_pri = loss_sec = None
        for line in stdout.splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            tag = parts[0]
            if tag == "CIRC_PRI" and len(parts) >= 4:
                ip = _parse_femm_complex(parts[1])
                vp = _parse_femm_complex(parts[2])
            elif tag == "CIRC_SEC" and len(parts) >= 4:
                isec = _parse_femm_complex(parts[1])
                vsec = _parse_femm_complex(parts[2])
            elif tag == "LOSS_PRI" and len(parts) >= 2:
                loss_pri = abs(_parse_femm_complex(parts[1]).real)
            elif tag == "LOSS_SEC" and len(parts) >= 2:
                loss_sec = abs(_parse_femm_complex(parts[1]).real)

        i_p_sq = max(1e-18, abs(ip) ** 2)
        z_tot = (vp * ip.conjugate() + vsec * isec.conjugate()) / i_p_sq
        r_tot_ohm = max(0.0, z_tot.real)
        l_lk_H = max(0.0, z_tot.imag / (2.0 * math.pi * op.f))

        if loss_pri is not None and loss_sec is not None:
            r_pri_ohm = 2.0 * loss_pri / i_p_sq
            r_sec_ref_ohm = 2.0 * loss_sec / i_p_sq
            if r_pri_ohm + r_sec_ref_ohm > 0:
                r_tot_ohm = r_pri_ohm + r_sec_ref_ohm
        else:
            r_pri_ohm = max(0.0, (vp * ip.conjugate()).real / i_p_sq)
            r_sec_ref_ohm = max(0.0, r_tot_ohm - r_pri_ohm)

        n_ratio = float(geom["n_p_total"])
        r_sec_ohm = r_sec_ref_ohm / max(1.0, n_ratio ** 2)

        ip_rms = op.power / max(1e-6, op.Vp)
        p_pri_w = r_pri_ohm * ip_rms ** 2
        p_sec_w = r_sec_ref_ohm * ip_rms ** 2
        p_tot_w = p_pri_w + p_sec_w

        field_grid: Optional[XfemmFieldGrid] = None
        fld_path = os.path.join(workdir, "field.txt")
        if os.path.isfile(fld_path):
            gx0, gx1, gy_lo, gy_hi, nx, ny = grid_meta
            xs = [gx0 + i * (gx1 - gx0) / max(1, nx - 1) for i in range(nx)]
            ys = [gy_lo + j * (gy_hi - gy_lo) / max(1, ny - 1) for j in range(ny)]
            b_rows: List[List[float]] = []
            b_max = 0.0
            b_scale = ip_rms * math.sqrt(2.0) * 1e3
            with open(fld_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    vals = [float(tok) for tok in line.split()]
                    if len(vals) >= 2 * nx:
                        row = []
                        for i in range(nx):
                            bm = math.hypot(vals[2 * i], vals[2 * i + 1]) * b_scale
                            if bm > b_max:
                                b_max = bm
                            row.append(bm)
                        b_rows.append(row)
            if len(b_rows) == ny:
                x_c, x_w, x_out, h_win, yoke = geom["x_c"], geom["x_w"], geom["x_out"], geom["h_win"], geom["yoke"]
                core_rects = [
                    (0.0, -yoke, x_out, 0.0),
                    (0.0, h_win, x_out, h_win + yoke),
                    (x_w, 0.0, x_out, h_win),
                ]
                if geom["gap"] > 1e-4:
                    if geom["gap_y0"] > 1e-6:
                        core_rects.append((0.0, 0.0, x_c, geom["gap_y0"]))
                    core_rects.append((0.0, geom["gap_y1"], x_c, h_win))
                else:
                    core_rects.append((0.0, 0.0, x_c, h_win))
                field_grid = XfemmFieldGrid(
                    xs_mm=xs,
                    ys_mm=ys,
                    b_mag_mT=b_rows,
                    b_max_mT=b_max,
                    x_min=gx0,
                    x_max=gx1,
                    y_min=gy_lo,
                    y_max=gy_hi,
                    core_rects=core_rects,
                    cu_rects=list(geom["cu_blocks"]),
                )

        return XfemmResult(
            f_Hz=op.f,
            depth_mm=geom["mlt_mm"],
            gap_mm=op.gap_mm,
            gap_keepout_mm=gap_keepout_mm,
            R_ac_total_ref_mohm=r_tot_ohm * 1e3,
            R_ac_pri_mohm=r_pri_ohm * 1e3,
            R_ac_sec_mohm=r_sec_ohm * 1e3,
            L_leak_nH=l_lk_H * 1e9,
            P_cu_ac_W=p_tot_w,
            P_cu_pri_W=p_pri_w,
            P_cu_sec_W=p_sec_w,
            field=field_grid,
            elapsed_s=time.monotonic() - t0,
            solver_path=exe,
        )
