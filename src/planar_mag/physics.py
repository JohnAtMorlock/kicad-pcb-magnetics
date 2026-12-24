"""Planar magnetics physics - pure Python standard library.

Contents
  * copper: resistivity, skin depth, DC resistance
  * inductance: Mohan current-sheet and Wheeler spiral formulas, Neumann filament integral for any
    polyline path, gapped ferrite reluctance model with fringing and B_pk
  * AC resistance: exact 1-D layer solution (arbitrary face fields) and the classic Dowell closed form
    with the interleaving factor m, harmonic loss for square-wave currents
  * leakage inductance from the MMF profile
  * capacitance: parallel-plate layer overlap, energy method, self-resonance
  * core loss: Steinmetz with a sine / square (iGSE) waveform factor
  * loss breakdown for a whole winding stack

Every model is a design-stage estimate; accuracy notes are in docs/architecture.md.
"""
import cmath
import math
from dataclasses import dataclass, field

MU0 = 4e-7 * math.pi
EPS0 = 8.8541878128e-12
RHO_CU_20 = 1.7241e-8       # ohm m, annealed copper (IACS)
ALPHA_CU = 0.00393         # 1/K


# ----------------------------------------------------------------------------- copper
def rho_cu(T: float = 100.0) -> float:
    """Copper resistivity at temperature T [deg C], ohm m."""
    return RHO_CU_20 * (1.0 + ALPHA_CU * (T - 20.0))


def skin_depth(f: float, T: float = 100.0) -> float:
    """Skin depth of copper [m] at frequency f [Hz]."""
    if f <= 0:
        return math.inf
    return math.sqrt(rho_cu(T) / (math.pi * f * MU0))


def dc_resistance(length_m: float, width_m: float, thickness_m: float, T: float = 100.0) -> float:
    return rho_cu(T) * length_m / (width_m * thickness_m)


# ----------------------------------------------------------------------------- inductance: spirals
# Mohan et al. 1999 current-sheet coefficients (c1..c4) and Wheeler (K1, K2)
MOHAN = {"square": (1.27, 2.07, 0.18, 0.13), "hexagon": (1.09, 2.23, 0.0, 0.17),
         "octagon": (1.07, 2.29, 0.0, 0.19), "circle": (1.00, 2.46, 0.0, 0.20)}
WHEELER = {"square": (2.34, 2.75), "hexagon": (2.33, 3.82), "octagon": (2.25, 3.55)}


def spiral_L_mohan(n: float, d_out: float, d_in: float, shape: str = "square") -> float:
    """Air-core single-layer planar spiral, modified Wheeler / current-sheet (Mohan). Lengths in m, L in H."""
    if shape == "rect":
        shape = "square"
    if shape == "racetrack":
        shape = "octagon"
    c1, c2, c3, c4 = MOHAN[shape]
    d_avg = 0.5 * (d_out + d_in)
    rho = (d_out - d_in) / (d_out + d_in)
    return 0.5 * MU0 * n * n * d_avg * c1 * (math.log(c2 / rho) + c3 * rho + c4 * rho * rho)


def spiral_L_wheeler(n: float, d_out: float, d_in: float, shape: str = "square") -> float:
    if shape == "rect":
        shape = "square"
    if shape == "racetrack":
        shape = "octagon"
    if shape == "circle":
        shape = "octagon"
    k1, k2 = WHEELER[shape]
    d_avg = 0.5 * (d_out + d_in)
    rho = (d_out - d_in) / (d_out + d_in)
    return k1 * MU0 * n * n * d_avg / (1.0 + k2 * rho)


def neumann_inductance(path, gmd: float, max_elem: float = 0.5):
    """Self inductance [H] of one current path from the Neumann double integral.

    path: list of (x, y, z) points in metres, the current flows along the polyline.
    gmd : geometric-mean-distance radius of the conductor cross-section [m]; the 1/r kernel is softened
          to 1/sqrt(r^2 + gmd^2), which keeps self terms finite (error is a few percent for thin traces).
    The path is split in elements of at most `max_elem` metres and mid-point rule is used.
    """
    els = []   # (mx, my, mz, dx, dy, dz)
    for (x1, y1, z1), (x2, y2, z2) in zip(path[:-1], path[1:]):
        L = math.dist((x1, y1, z1), (x2, y2, z2))
        if L == 0:
            continue
        n = max(1, int(math.ceil(L / max_elem)))
        for k in range(n):
            a, b = k / n, (k + 1) / n
            els.append((x1 + (x2 - x1) * (a + b) / 2, y1 + (y2 - y1) * (a + b) / 2,
                        z1 + (z2 - z1) * (a + b) / 2, (x2 - x1) / n, (y2 - y1) / n, (z2 - z1) / n))
    g2 = gmd * gmd
    tot = 0.0
    for i, (xi, yi, zi, dxi, dyi, dzi) in enumerate(els):
        for (xj, yj, zj, dxj, dyj, dzj) in els[i:]:
            dot = dxi * dxj + dyi * dyj + dzi * dzj
            if dot == 0.0:
                continue
            r = math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2 + g2)
            tot += (1.0 if xi == xj and yi == yj and zi == zj and dxi == dxj else 2.0) * dot / r
    return MU0 / (4 * math.pi) * tot


def rect_gmd(width: float, thickness: float) -> float:
    """GMD radius of a rectangular conductor cross-section: 0.2235 (w + t)."""
    return 0.2235 * (width + thickness)


# ----------------------------------------------------------------------------- inductance: ferrite
def core_reluctance(core, material, gap_mm: float = 0.0):
    """Reluctance [1/H] of the ferrite path and of the centre-leg gap (with fringing factor).

    Returns (R_core, R_gap, fringing_factor). The fringing factor follows McLyman:
    F = 1 + (lg / sqrt(Ae)) ln(2 G / lg), G = winding window height.
    """
    Ae = core.Ae * 1e-6
    le = core.le * 1e-3
    R_core = le / (MU0 * material.mu_i * Ae)
    if gap_mm <= 0:
        return R_core, 0.0, 1.0
    lg = gap_mm * 1e-3
    G = core.window_height("EE") * 1e-3
    F = 1.0 + (lg / math.sqrt(Ae)) * math.log(2.0 * G / lg)
    return R_core, lg / (MU0 * Ae * F), F


def core_inductance(core, material, turns: int, gap_mm: float = 0.0):
    """Inductance [H] of N turns on the core; ungapped when gap_mm = 0. Returns dict with AL, L, R terms."""
    R_core, R_gap, F = core_reluctance(core, material, gap_mm)
    R = R_core + R_gap
    return {"AL_nH": 1e9 / R, "L": turns * turns / R, "R_core": R_core, "R_gap": R_gap,
            "fringing": F, "mu_e": core.le * 1e-3 / (MU0 * core.Ae * 1e-6 * R)}


def peak_flux_density(core, material, turns: int, I_pk: float, gap_mm: float = 0.0) -> float:
    """B_pk [T] = N I / (R Ae)."""
    R = sum(core_reluctance(core, material, gap_mm)[:2])
    return turns * I_pk / (R * core.Ae * 1e-6)


def saturation_current(core, material, turns: int, gap_mm: float = 0.0, margin: float = 0.9) -> float:
    R = sum(core_reluctance(core, material, gap_mm)[:2])
    return margin * material.Bsat_100C * R * core.Ae * 1e-6 / turns


# ----------------------------------------------------------------------------- AC resistance (Dowell)
def dowell_FR(delta: float, m: float) -> float:
    """Classic Dowell F_R = Rac/Rdc for a winding portion with interleaving factor m (layers per portion).

    delta = h sqrt(eta) / skin_depth. m = 1 -> fully interleaved (skin effect only).
    """
    d = delta
    if d < 0.05:       # series, avoids cancellation
        return 1.0 + 4.0 * d ** 4 / 45.0 + (m * m - 1.0) * d ** 4 / 9.0
    skin = d * (math.sinh(2 * d) + math.sin(2 * d)) / (math.cosh(2 * d) - math.cos(2 * d))
    prox = (2.0 / 3.0) * (m * m - 1.0) * d * (math.sinh(d) - math.sin(d)) / (math.cosh(d) + math.cos(d))
    return skin + prox


def layer_FR(delta: float, F1: float, F2: float) -> float:
    """Exact 1-D AC/DC power ratio of ONE conductor layer.

    F1, F2 are the MMF (ampere-turn) values on the two faces of the layer; F2 - F1 is the layer's own
    ampere-turns. The layer is solved from the diffusion equation with H(0) = F1, H(1) = F2.
    Reduces to the Dowell result when layers are averaged over a portion (see tests).
    """
    dF = F2 - F1
    if dF == 0:
        raise ValueError("layer carries no current")
    f1, f2 = F1 / dF, F2 / dF
    if delta < 0.05:
        q = f1 * f1 + f1 * f2 + f2 * f2
        return 1.0 + 4.0 * delta ** 4 / 45.0 + (q - 1.0) * delta ** 4 / 9.0
    if delta > 100.0:
        delta = 100.0
    K = complex(delta, delta)
    eK, emK = cmath.exp(K), cmath.exp(-K)
    det = emK - eK
    A = (f1 * emK - f2) / det
    B = (f2 - f1 * eK) / det
    I_AA = (math.exp(2 * delta) - 1.0) / (2 * delta)
    I_BB = (1.0 - math.exp(-2 * delta)) / (2 * delta)
    I_AB = (cmath.exp(2j * delta) - 1.0) / (2j * delta)
    integ = abs(K) ** 2 * (abs(A) ** 2 * I_AA + abs(B) ** 2 * I_BB - 2.0 * (A * B.conjugate() * I_AB).real)
    return integ  # dF normalised to 1, so the DC reference is 1


@dataclass
class StackLayer:
    winding: str            # "P", "S", ...
    turns: int              # turns on this layer
    width: float            # track width, m
    thickness: float        # copper thickness, m
    length: float           # total track length of the turns on this layer, m
    pitch: float = 0.0      # turn pitch, m (0 -> solid sheet, porosity 1)
    sign: int = 1           # +1 / -1 current direction relative to the winding's reference

    @property
    def eta(self) -> float:
        return 1.0 if self.pitch <= 0 else min(1.0, self.width / self.pitch)


def layer_mmf_profile(layers, currents, parallel):
    """Return [(F1, F2)] face MMFs per layer, in ampere-turns, stacked in the order given.

    currents: {winding: terminal rms current}, parallel: {winding: number of parallel layers}.
    """
    F, prof = 0.0, []
    for L in layers:
        i_layer = currents[L.winding] / parallel.get(L.winding, 1)
        dF = L.sign * L.turns * i_layer
        prof.append((F, F + dF))
        F += dF
    return prof, F


def interleave_factors(layers, currents, parallel):
    """Per-layer q = (F1^2 + F1F2 + F2^2)/dF^2 and the per-winding effective Dowell m = sqrt(mean q)."""
    prof, _ = layer_mmf_profile(layers, currents, parallel)
    q = []
    for (F1, F2) in prof:
        dF = F2 - F1
        q.append((F1 * F1 + F1 * F2 + F2 * F2) / (dF * dF))
    per = {}
    for L, qi in zip(layers, q):
        per.setdefault(L.winding, []).append(qi)
    m_eff = {w: math.sqrt(sum(v) / len(v)) for w, v in per.items()}
    return q, m_eff


def stack_ac_resistance(layers, currents, parallel, f: float, T: float = 100.0):
    """AC and DC resistance of every winding at one frequency (series layers add, parallel layers share).

    Returns {winding: {"Rdc", "Rac", "FR", "layers": [(Rdc_i, FR_i)]}}; Rac is referred to the winding terminals.
    """
    prof, _ = layer_mmf_profile(layers, currents, parallel)
    d = skin_depth(f, T)
    out = {}
    per = {}
    for L, (F1, F2) in zip(layers, prof):
        Rdc = dc_resistance(L.length, L.width, L.thickness, T)
        FR = layer_FR(L.thickness * math.sqrt(L.eta) / d, F1, F2)
        per.setdefault(L.winding, []).append((Rdc, FR))
    for w, items in per.items():
        n_par = parallel.get(w, 1)
        # power in each layer = (I/n_par)^2 Rdc_i FR_i ; terminal R = P / I^2
        Rdc = sum(r for r, _ in items) / (n_par * n_par)
        Rac = sum(r * fr for r, fr in items) / (n_par * n_par)
        out[w] = {"Rdc": Rdc, "Rac": Rac, "FR": Rac / Rdc, "layers": items}
    return out


def square_wave_harmonics(I_rms: float, f: float, n_max: int = 15):
    """Odd harmonics (f_k, I_k rms) of a 50 % duty +-I square wave of rms I_rms (sum of squares -> I_rms^2 for n_max -> inf)."""
    return [(k * f, I_rms * 4.0 / (math.pi * math.sqrt(2.0) * k)) for k in range(1, n_max + 1, 2)]


def copper_loss(layers, currents, parallel, f: float, waveform: str = "sine", T: float = 100.0, n_max: int = 15):
    """Copper loss per winding [W] at fundamental f; waveform 'sine' or 'square' (harmonics summed).

    currents are the rms values of the whole waveform per winding. Returns {winding: {"P_dc","P_ac","FR_eff"}}.
    """
    if waveform == "sine":
        spectra = {w: [(f, i)] for w, i in currents.items()}
    elif waveform == "square":
        spectra = {w: square_wave_harmonics(i, f, n_max) for w, i in currents.items()}
    else:
        raise ValueError("waveform must be 'sine' or 'square'")
    # the harmonics of all windings share the same index list
    n = len(next(iter(spectra.values())))
    P_ac = {w: 0.0 for w in currents}
    for k in range(n):
        cur_k = {w: spectra[w][k][1] for w in currents}
        fk = next(iter(spectra.values()))[k][0]
        res = stack_ac_resistance(layers, cur_k, parallel, fk, T)
        for w in currents:
            P_ac[w] += cur_k[w] ** 2 * res[w]["Rac"]
    dc = stack_ac_resistance(layers, currents, parallel, f * 1e-6, T)   # f -> 0: Rdc
    out = {}
    for w in currents:
        P_dc = currents[w] ** 2 * dc[w]["Rdc"]
        out[w] = {"P_dc": P_dc, "P_ac": P_ac[w], "FR_eff": P_ac[w] / P_dc}
    return out


def leakage_inductance(layers, currents, parallel, gap_heights, breadth: float, mlt: float, ref_current: float):
    """Leakage inductance [H] referred to the winding that carries `ref_current` (energy in the MMF profile).

    gap_heights: dielectric thickness [m] between layer i and i+1 (len = n_layers-1), breadth: window breadth b [m],
    mlt: mean length of turn [m]. W = mu0 MLT / (2 b) * integral(F^2 dx); L = 2W / I^2 with the
    uniform-current-density (DC) approximation inside the copper.
    """
    prof, _ = layer_mmf_profile(layers, currents, parallel)
    integ = 0.0
    for i, ((F1, F2), L) in enumerate(zip(prof, layers)):
        integ += L.thickness * (F1 * F1 + F1 * F2 + F2 * F2) / 3.0
        if i < len(gap_heights):
            integ += gap_heights[i] * F2 * F2
    return MU0 * mlt * integ / (breadth * ref_current ** 2)


# ----------------------------------------------------------------------------- capacitance
def plate_capacitance(area_m2: float, spacing_m: float, er: float = 4.4) -> float:
    return EPS0 * er * area_m2 / spacing_m


def mean_square_diff(a0: float, a1: float, b0: float, b1: float, correlated: bool = True) -> float:
    """<(va - vb)^2> where va ramps a0->a1 and vb ramps b0->b1 along their conductors.

    correlated: the two conductors are overlapped at the same fractional position u (spirals wound alike);
    otherwise the positions are independent and uniformly distributed.
    """
    if correlated:
        d0, d1 = a0 - b0, a1 - b1
        return (d0 * d0 + d0 * d1 + d1 * d1) / 3.0
    # independent: E[(a - b)^2] = Var(a) + Var(b) + (mean a - mean b)^2
    va, vb = (a1 - a0) ** 2 / 12.0, (b1 - b0) ** 2 / 12.0
    return va + vb + (0.5 * (a0 + a1) - 0.5 * (b0 + b1)) ** 2


def energy_capacitance(pairs, v_ref: float) -> float:
    """Equivalent terminal capacitance from stored energy: C = sum(C_k <dV_k^2>) / V_ref^2.

    pairs: iterable of (C_k, mean_square_dv_k) in F and V^2.
    """
    return sum(c * ms for c, ms in pairs) / (v_ref * v_ref)


def srf(L: float, C: float) -> float:
    return 1.0 / (2.0 * math.pi * math.sqrt(L * C))


# ----------------------------------------------------------------------------- core loss
def _c_alpha(alpha: float) -> float:
    return math.gamma((alpha + 1) / 2) / (math.sqrt(math.pi) * math.gamma(alpha / 2 + 1))


def waveform_factor(alpha: float, waveform: str) -> float:
    """iGSE loss of the waveform relative to a sine of the same B_pk and frequency."""
    if waveform == "sine":
        return 1.0
    if waveform in ("square", "triangle"):      # 50 % duty square voltage -> triangular flux
        return (2.0 / math.pi) ** alpha / _c_alpha(alpha)
    raise ValueError("waveform must be 'sine' or 'square'")


def steinmetz_loss_density(material, f: float, B_pk: float, waveform: str = "sine") -> float:
    """Core loss density [W/m^3] (sine anchor, scaled by the iGSE waveform factor)."""
    Pv = material.Pv_ref * 1e3 * (f / material.f_ref) ** material.alpha * (B_pk / material.B_ref) ** material.beta
    return Pv * waveform_factor(material.alpha, waveform)


def core_loss(core, material, f: float, B_pk: float, waveform: str = "sine") -> float:
    return steinmetz_loss_density(material, f, B_pk, waveform) * core.Ve * 1e-9


def transformer_Bpk(V: float, turns: int, f: float, Ae_mm2: float, waveform: str = "square") -> float:
    """B_pk [T]; for 'square' V is the +-amplitude (50 % duty), for 'sine' V is the peak."""
    Ae = Ae_mm2 * 1e-6
    if waveform == "square":
        return V / (4.0 * turns * f * Ae)
    return V / (2.0 * math.pi * f * turns * Ae)
