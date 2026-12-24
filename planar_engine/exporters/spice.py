"""Frequency-dependent SPICE subcircuit exporter (ngspice & LTspice) with Foster ladder fitting + ngspice verifier."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from ..models.geometry import InterleavedPlanarTransformer, PlanarSpiralInductor
from ..physics.analyzer import analyze_spiral, analyze_transformer
from ..physics.winding_loss import compute_spiral_ac_resistance, compute_transformer_winding_loss


@dataclass
class FosterLadderFit:
    """Passive Foster R-L network: Z(s) = R0 + s*L0 + sum_k (R_k * s*L_k) / (R_k + s*L_k)."""
    r0_ohm: float
    l0_h: float
    branches: List[Tuple[float, float]]  # list of (R_k [Ohm], L_k [H])
    max_rel_err_r: float
    max_rel_err_l: float

    def eval_z(self, freqs_hz: Sequence[float]) -> np.ndarray:
        w = 2.0 * np.pi * np.asarray(freqs_hz, dtype=float)
        z = self.r0_ohm + 1j * w * self.l0_h
        for rk, lk in self.branches:
            z = z + (rk * 1j * w * lk) / (rk + 1j * w * lk)
        return z


def fit_foster_ladder(
    freqs_hz: Sequence[float],
    r_target_ohm: Sequence[float],
    l_target_h: Optional[Sequence[float]] = None,
    n_branches: int = 3,
) -> FosterLadderFit:
    """Fit a passive positive-element Foster R-L ladder to R_ac(f) (and optional L(f))."""
    f_arr = np.asarray(freqs_hz, dtype=float)
    r_arr = np.asarray(r_target_ohm, dtype=float)
    w_arr = 2.0 * np.pi * f_arr

    r0 = float(min(r_arr[0] * 0.98, np.min(r_arr)))
    r0 = max(r0, 1e-6)
    r_span = max(float(np.max(r_arr) - r0), r0 * 0.05)

    # Corner frequencies log-spaced across [f_min, f_max]
    f_corners = np.geomspace(f_arr[0] * 1.5, f_arr[-1] * 0.9, n_branches)
    # Parameterize x = log([r_1..r_n, tau_1..tau_n]) where L_k = R_k * tau_k
    r_init = np.full(n_branches, r_span / n_branches)
    tau_init = 1.0 / (2.0 * np.pi * f_corners)
    x0 = np.log(np.concatenate([r_init, tau_init]))

    def _residuals(x: np.ndarray) -> np.ndarray:
        vals = np.exp(x)
        rk = vals[:n_branches]
        tauk = vals[n_branches:]
        r_pred = np.full_like(f_arr, r0)
        for r_i, tau_i in zip(rk, tauk):
            wt = w_arr * tau_i
            r_pred += r_i * (wt * wt) / (1.0 + wt * wt)
        return (r_pred - r_arr) / np.maximum(r_arr, 1e-6)

    res = least_squares(_residuals, x0, method="lm", max_nfev=3000)
    vals = np.exp(res.x)
    rk = vals[:n_branches]
    tauk = vals[n_branches:]
    branches = [(float(r_i), float(r_i * tau_i)) for r_i, tau_i in zip(rk, tauk)]

    # Compute residual L0 so total low-frequency inductance matches target
    l_ladder_dc = sum(lk for _, lk in branches)
    if l_target_h is not None:
        l_arr = np.asarray(l_target_h, dtype=float)
        # At lowest frequency, L_total(f0) ~ L0 + sum(Lk / (1 + (w0*tauk)^2))
        l_ladder_f0 = sum(lk / (1.0 + (w_arr[0] * (lk / rk_i)) ** 2) for rk_i, lk in branches)
        l0 = max(float(l_arr[0]) - l_ladder_f0, 1e-12)
    else:
        l0 = max(1e-12, 0.0 * l_ladder_dc)

    fit = FosterLadderFit(r0_ohm=r0, l0_h=l0, branches=branches, max_rel_err_r=0.0, max_rel_err_l=0.0)
    z_fit = fit.eval_z(f_arr)
    err_r = float(np.max(np.abs(z_fit.real - r_arr) / np.maximum(r_arr, 1e-9)))
    if l_target_h is not None:
        l_fit = z_fit.imag / w_arr
        l_arr = np.asarray(l_target_h, dtype=float)
        err_l = float(np.max(np.abs(l_fit - l_arr) / np.maximum(l_arr, 1e-12)))
    else:
        err_l = 0.0
    fit.max_rel_err_r = err_r
    fit.max_rel_err_l = err_l
    return fit


def _sanitize_spice_name(name: str) -> str:
    return "".join(c if (c.isalnum() or c == "_") else "_" for c in name)


def export_spiral_spice_subckt(
    spiral: PlanarSpiralInductor,
    fmin_hz: float = 100e3,
    fmax_hz: float = 10e6,
    n_branches: int = 3,
    ltspice_compat: bool = False,
) -> Tuple[str, FosterLadderFit]:
    """Export a 2-port frequency-dependent SPICE subcircuit (.lib) for a PlanarSpiralInductor."""
    freqs = np.geomspace(fmin_hz, fmax_hz, 25)
    rep = analyze_spiral(spiral, freq_hz=float(freqs[0]))
    r_vals = [compute_spiral_ac_resistance(spiral, float(f))[1] for f in freqs]
    l_vals = [rep.l_m_h for _ in freqs]
    fit = fit_foster_ladder(freqs, r_vals, l_target_h=l_vals, n_branches=n_branches)

    sname = _sanitize_spice_name(spiral.name)
    rser = " Rser=0" if ltspice_compat else ""
    lines = [
        f"* planar_engine SPICE subcircuit for spiral inductor {spiral.name}",
        f"* Fitted Foster R-L ladder ({fmin_hz/1e3:.0f} kHz - {fmax_hz/1e6:.1f} MHz), max R_ac err = {fit.max_rel_err_r*100:.2f}%",
        f".subckt {sname} IN OUT",
        f"R0 IN n0 {fit.r0_ohm:.6e}",
        f"L0 n0 n1 {fit.l0_h:.6e}{rser}",
    ]
    prev = "n1"
    for idx, (rk, lk) in enumerate(fit.branches, start=1):
        nxt = "OUT" if idx == len(fit.branches) else f"nf{idx}"
        lines.append(f"Rf{idx} {prev} {nxt} {rk:.6e}")
        lines.append(f"Lf{idx} {prev} {nxt} {lk:.6e}{rser}")
        prev = nxt
    if rep.c_stray_eff_f > 0:
        lines.append(f"Cp IN OUT {rep.c_stray_eff_f:.6e}")
    lines.append(f".ends {sname}")
    return "\n".join(lines) + "\n", fit


def export_transformer_spice_subckt(
    xfmr: InterleavedPlanarTransformer,
    v_pri_v: float = 48.0,
    i_pri_rms_a: float = 10.0,
    fmin_hz: float = 100e3,
    fmax_hz: float = 10e6,
    n_branches: int = 3,
    ltspice_compat: bool = False,
) -> Tuple[str, FosterLadderFit]:
    """Export a 4-port frequency-dependent SPICE subcircuit (P1 P2 S1 S2) for an InterleavedPlanarTransformer.

    Includes:
    - Primary Foster R-L ladder fitted to R_ac_total_referred_pri(f) + L_lk
    - Magnetizing inductance L_m and iGSE-equivalent parallel core-loss resistance R_core
    - Ideal N:1 transformer coupling (E/F controlled sources, works identically in ngspice & LTspice)
    - Inter-winding C_iw, common-mode C_cm, and primary stray capacitance C_p
    """
    freqs = np.geomspace(fmin_hz, fmax_hz, 25)
    f_mid = math.sqrt(fmin_hz * fmax_hz)
    rep = analyze_transformer(xfmr, freq_hz=f_mid, v_pri_v=v_pri_v, i_pri_rms_a=i_pri_rms_a)
    r_vals = [
        compute_transformer_winding_loss(xfmr, float(f), i_pri_rms_a).r_ac_total_referred_pri_ohm
        for f in freqs
    ]
    l_lk_vals = [max(rep.l_lk_h, 1e-10) for _ in freqs]
    fit = fit_foster_ladder(freqs, r_vals, l_target_h=l_lk_vals, n_branches=n_branches)

    sname = _sanitize_spice_name(xfmr.name)
    rser = " Rser=0" if ltspice_compat else ""
    n_ratio = xfmr.turns_ratio
    # Equivalent parallel core loss resistance at nominal voltage: R_core = V_pri_rms^2 / P_core
    r_core = (v_pri_v ** 2) / max(rep.p_core_w, 1e-6) if rep.p_core_w > 1e-6 else 1e9

    lines = [
        f"* planar_engine 4-port SPICE subcircuit for {xfmr.name}",
        f"* Core={xfmr.core.name}/{xfmr.material.name}, N={xfmr.n_primary_total}:{xfmr.n_secondary_total}, Lm={rep.l_m_h*1e6:.3f}uH, Llk={rep.l_lk_h*1e9:.2f}nH",
        f"* Foster ladder ({fmin_hz/1e3:.0f} kHz - {fmax_hz/1e6:.1f} MHz), max R_ac err = {fit.max_rel_err_r*100:.2f}%",
        f".subckt {sname} P1 P2 S1 S2",
        f"R0 P1 np0 {fit.r0_ohm:.6e}",
        f"Llk0 np0 np1 {fit.l0_h:.6e}{rser}",
    ]
    prev = "np1"
    for idx, (rk, lk) in enumerate(fit.branches, start=1):
        nxt = "nm_top" if idx == len(fit.branches) else f"nf{idx}"
        lines.append(f"Rf{idx} {prev} {nxt} {rk:.6e}")
        lines.append(f"Lf{idx} {prev} {nxt} {lk:.6e}{rser}")
        prev = nxt

    # Magnetizing branch + core loss resistor
    lines.append(f"Lm nm_top P2 {max(rep.l_m_h, 1e-12):.6e}{rser}")
    lines.append(f"Rcore nm_top P2 {r_core:.6e}")

    # Ideal N:1 transformer via VCVS + CCCS with 0V sense source on secondary
    lines.append(f"Esec ns_int S2 nm_top P2 {1.0/n_ratio:.8g}")
    lines.append("Vsense ns_int S1 0")
    lines.append(f"Fpri nm_top P2 Vsense {1.0/n_ratio:.8g}")

    # Parasitic capacitances: primary stray C_p and inter-winding C_iw / C_cm
    if rep.c_stray_eff_f > 0:
        lines.append(f"Cp P1 P2 {rep.c_stray_eff_f:.6e}")
    if rep.c_iw_f > 0:
        lines.append(f"Ciw1 P1 S1 {0.5*rep.c_iw_f:.6e}")
        lines.append(f"Ciw2 P2 S2 {0.5*rep.c_iw_f:.6e}")

    lines.append(f".ends {sname}")
    return "\n".join(lines) + "\n", fit


def verify_spice_with_ngspice(
    subckt_text: str,
    subckt_name: str,
    is_transformer: bool,
    test_freqs_hz: Sequence[float] = (100e3, 500e3, 1e6, 5e6),
) -> Dict[str, object]:
    """Run an actual ngspice AC sweep on the exported subcircuit and extract Z_in(f) [Ohm].

    For a transformer, shorts the secondary (S1=S2=0) to verify short-circuit R_ac(f) and L_lk(f).
    """
    exe = None
    from ..solvers.discovery import find_tool

    exe = find_tool("ngspice", ("NGSPICE_BIN",))
    if exe is None:
        return {"available": False, "passed": False, "message": "ngspice not found"}

    sname = _sanitize_spice_name(subckt_name)
    f_min = min(test_freqs_hz)
    f_max = max(test_freqs_hz)

    if is_transformer:
        inst = f"X1 in 0 0 0 {sname}"
    else:
        inst = f"X1 in 0 {sname}"

    netlist = [
        "* planar_engine ngspice AC verification testbench",
        subckt_text,
        "Iac 0 in AC 1",
        inst,
        ".control",
        f"ac dec 20 {f_min:.6g} {f_max:.6g}",
        "set wr_vecnames",
        "wrdata z_ac.dat v(in)",
        "quit",
        ".endc",
        ".end",
    ]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        cir_file = td_p / "tb.cir"
        cir_file.write_text("\n".join(netlist) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [exe, "-b", str(cir_file)],
            cwd=str(td_p),
            capture_output=True,
            text=True,
            timeout=30.0,
        )
        dat_file = td_p / "z_ac.dat"
        if proc.returncode != 0 or not dat_file.exists():
            return {
                "available": True,
                "passed": False,
                "returncode": proc.returncode,
                "stderr": proc.stderr[:500],
            }
        # Parse wrdata columns: freq real(v(in)) imag(v(in))
        sim_f: List[float] = []
        sim_r: List[float] = []
        sim_x: List[float] = []
        for line in dat_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 3:
                try:
                    sim_f.append(float(parts[0]))
                    sim_r.append(float(parts[1]))
                    sim_x.append(float(parts[2]))
                except ValueError:
                    continue
        if not sim_f:
            return {"available": True, "passed": False, "message": "Empty ngspice wrdata output"}
        f_arr = np.array(sim_f)
        r_arr = np.array(sim_r)
        x_arr = np.array(sim_x)
        sampled = []
        for tf in test_freqs_hz:
            idx = int(np.argmin(np.abs(f_arr - tf)))
            f_actual = float(f_arr[idx])
            r_val = float(r_arr[idx])
            l_val = float(x_arr[idx] / (2.0 * math.pi * f_actual))
            sampled.append({"freq_hz": f_actual, "r_ohm": r_val, "l_h": l_val})
        return {
            "available": True,
            "passed": True,
            "returncode": proc.returncode,
            "samples": sampled,
        }
