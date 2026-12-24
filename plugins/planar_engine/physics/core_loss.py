"""Core loss engine: Steinmetz & Improved Generalized Steinmetz Equation (iGSE).

Reference:
- K. Venkatachalam, C. R. Sullivan, T. Abdallah, H. Tacca,
  "Accurate Prediction of Ferrite Core Loss with Nonsinusoidal Waveforms Using Only
  Steinmetz Parameters," IEEE COMPEL, 2002.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional, Sequence, Tuple

import numpy as np
from scipy import integrate

from ..models.cores import PlanarCoreGeometry
from ..models.materials import CoreMaterial, SteinmetzBand


def steinmetz_pv(
    material: CoreMaterial,
    freq_hz: float,
    b_peak_t: float,
    temp_c: float = 85.0,
) -> float:
    """Sinusoidal Steinmetz volumetric core loss density P_v [W/m^3]."""
    if material.is_air or b_peak_t <= 0.0:
        return 0.0
    band = material.select_band(freq_hz)
    if band is None:
        return 0.0
    return (
        band.k
        * (freq_hz ** band.alpha)
        * (b_peak_t ** band.beta)
        * band.temp_factor(temp_c)
    )


def igse_k_i(band: SteinmetzBand) -> float:
    """Compute the iGSE coefficient k_i from Steinmetz (k, alpha, beta)."""
    alpha = band.alpha
    beta = band.beta

    def _integrand(theta: float) -> float:
        return (abs(math.cos(theta)) ** alpha) * (2.0 ** (beta - alpha))

    integral_val, _ = integrate.quad(_integrand, 0.0, 2.0 * math.pi, limit=100)
    return band.k / (((2.0 * math.pi) ** (alpha - 1.0)) * integral_val)


def igse_pv_waveform(
    material: CoreMaterial,
    t_s: Sequence[float],
    b_t: Sequence[float],
    temp_c: float = 85.0,
    band_freq_hz: Optional[float] = None,
) -> float:
    """iGSE volumetric core loss density P_v [W/m^3] for an arbitrary periodic waveform B(t)."""
    if material.is_air:
        return 0.0
    t_arr = np.asarray(t_s, dtype=float)
    b_arr = np.asarray(b_t, dtype=float)
    if len(t_arr) < 2:
        return 0.0
    period = float(t_arr[-1] - t_arr[0])
    if period <= 0.0:
        raise ValueError("Waveform period must be positive")
    delta_b = float(np.max(b_arr) - np.min(b_arr))
    if delta_b <= 1e-12:
        return 0.0

    f_eff = band_freq_hz if band_freq_hz is not None else (1.0 / period)
    band = material.select_band(f_eff)
    if band is None:
        return 0.0

    ki = igse_k_i(band)
    dt = np.diff(t_arr)
    db = np.diff(b_arr)
    valid = dt > 0.0
    db_dt = np.abs(db[valid] / dt[valid])
    integral = float(np.sum((db_dt ** band.alpha) * dt[valid]))
    pv_base = (ki / period) * (delta_b ** (band.beta - band.alpha)) * integral
    return pv_base * band.temp_factor(temp_c)


def build_flux_waveform(
    freq_hz: float,
    b_peak_t: float,
    waveform: Literal["sinusoidal", "triangular", "trapezoidal"] = "triangular",
    duty_cycle: float = 0.5,
    dead_time_frac: float = 0.05,
    n_points: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate one period of B(t) [s, T] for standard power-converter waveforms."""
    period = 1.0 / freq_hz
    if waveform == "sinusoidal":
        t = np.linspace(0.0, period, n_points)
        b = b_peak_t * np.sin(2.0 * math.pi * freq_hz * t)
        return t, b
    if waveform == "triangular":
        d = min(max(duty_cycle, 0.05), 0.95)
        t = np.array([0.0, d * period, period])
        b = np.array([-b_peak_t, b_peak_t, -b_peak_t])
        return t, b
    if waveform == "trapezoidal":
        dt_dead = min(max(dead_time_frac, 0.0), 0.4)
        t_rise = (0.5 - dt_dead) * period
        t = np.array([
            0.0,
            t_rise,
            0.5 * period,
            (0.5 + (0.5 - dt_dead)) * period,
            period,
        ])
        b = np.array([-b_peak_t, b_peak_t, b_peak_t, -b_peak_t, -b_peak_t])
        return t, b
    raise ValueError(f"Unsupported waveform '{waveform}'")


@dataclass
class CoreLossResult:
    b_peak_t: float
    pv_w_m3: float
    p_core_w: float
    b_sat_margin_pct: float
    waveform: str


def compute_core_loss(
    core: PlanarCoreGeometry,
    material: CoreMaterial,
    freq_hz: float,
    b_peak_t: float,
    temp_c: float = 85.0,
    waveform: Literal["sinusoidal", "triangular", "trapezoidal"] = "triangular",
    duty_cycle: float = 0.5,
    matrix_cells: int = 1,
) -> CoreLossResult:
    """Compute core loss [W] via iGSE for a planar core (supports multi-cell matrix cores)."""
    if core.is_air or material.is_air or b_peak_t <= 0.0:
        return CoreLossResult(
            b_peak_t=b_peak_t,
            pv_w_m3=0.0,
            p_core_w=0.0,
            b_sat_margin_pct=100.0,
            waveform=waveform,
        )
    t_s, b_t = build_flux_waveform(freq_hz, b_peak_t, waveform=waveform, duty_cycle=duty_cycle)
    pv = igse_pv_waveform(material, t_s, b_t, temp_c=temp_c, band_freq_hz=freq_hz)
    p_core = pv * core.ve_m3 * matrix_cells
    margin = max(0.0, (1.0 - b_peak_t / max(material.b_sat_t, 1e-6)) * 100.0)
    return CoreLossResult(
        b_peak_t=b_peak_t,
        pv_w_m3=pv,
        p_core_w=p_core,
        b_sat_margin_pct=margin,
        waveform=waveform,
    )
