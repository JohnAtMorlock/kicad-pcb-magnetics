"""Ferrite-sheet backing model for planar coils (pure Python standard library).

Backing modes: "air" (no sheet), "top", "bottom", "both" (a sheet on each outer face of the board).

Model (method of images in the Fourier / Hankel domain, after Hurley and Duffy):
  * every turn is an equivalent round filament of radius a (area-equivalent for rectangular turns);
  * a coil layer at height y above a ferrite slab sees an image whose strength depends on the spatial
    frequency q:   R(q) = k (1 - e^{-2 q t}) / (1 - k^2 e^{-2 q t}),   k = (mu_r - 1) / (mu_r + 1),
    the exact magnetostatic reflection coefficient of a slab of thickness t and relative permeability mu_r
    (t -> infinity gives the half-space image k);
  * the mutual inductance of two coaxial filaments is  M = pi mu0 a b  int J1(qa) J1(qb) e^{-q d} dq,
    so the sheet adds  dM_ij = pi mu0 int I(q)^2 [G(q; y_i, y_j) - e^{-q|y_i-y_j|}] dq  with I(q) = sum_turns a J1(qa);
  * two sheets: multiple reflections between them are summed in closed form (1 / (1 - R_T R_B e^{-2qD})).
  * every active layer enters at its REAL distance from the sheet surfaces (copper half-thickness, dielectrics of
    the stackup between layers, solder mask and adhesive).

Thin-sheet saturation: the flux that enters the sheet leaves it sideways. The peak sheet flux density per ampere
is  B(r) = mu0 / (2 t) int I(q) T(q) J1(q r) dq  (T = surface transfer incl. the (1 + R) doubling), evaluated on
a radial grid; I_sat = B_sat / max_r B(r). This is linear (constant mu_r up to B_sat) and a hard limit.

Approximations to keep in mind (also written into the design metadata):
  * rectangular turns are replaced by round turns of equal area (rect -> equivalent round);
  * the sheet is a laterally infinite slab with constant mu_r; edge effects of a finite sheet are not modelled;
  * sheet loss (mu'' at the switching frequency) is not included;
  * parallel layers are assumed to share current equally.
"""
import math
from dataclasses import dataclass, asdict

MU0 = 4e-7 * math.pi
MODES = ("air", "top", "bottom", "both")


# ----------------------------------------------------------------------------- special functions
def j1(x: float) -> float:
    """Bessel function J1 (rational / asymptotic approximation, abs. error < 1e-7)."""
    ax = abs(x)
    if ax < 8.0:
        y = x * x
        a1 = x * (72362614232.0 + y * (-7895059235.0 + y * (242396853.1 + y * (-2972611.439 + y * (15704.48260 + y * (-30.16036606))))))
        a2 = 144725228442.0 + y * (2300535178.0 + y * (18583304.74 + y * (99447.43394 + y * (376.9991397 + y))))
        return a1 / a2
    z = 8.0 / ax
    y = z * z
    xx = ax - 2.356194491
    a1 = 1.0 + y * (0.183105e-2 + y * (-0.3516396496e-4 + y * (0.2457520174e-5 + y * (-0.240337019e-6))))
    a2 = 0.04687499995 + y * (-0.2002690873e-3 + y * (0.8449199096e-5 + y * (-0.88228987e-6 + y * 0.105787412e-6)))
    ans = math.sqrt(0.636619772 / ax) * (math.cos(xx) * a1 - z * math.sin(xx) * a2)
    return -ans if x < 0 else ans


def _ellip_KE(m: float):
    a, b, c = 1.0, math.sqrt(1.0 - m), math.sqrt(m)
    s, p = 0.5 * c * c, 0.5
    for _ in range(40):
        an = 0.5 * (a + b)
        c = 0.5 * (a - b)
        b = math.sqrt(a * b)
        a = an
        p *= 2.0
        s += p * c * c
        if abs(c) < 1e-16 * a:
            break
    K = math.pi / (2.0 * a)
    return K, K * (1.0 - s)


def mutual_loops(a: float, b: float, d: float) -> float:
    """Mutual inductance [H] of two coaxial circular filaments (radii a, b, axial distance d), closed form."""
    m = 4.0 * a * b / ((a + b) ** 2 + d * d)
    K, E = _ellip_KE(m)
    k = math.sqrt(m)
    return MU0 * math.sqrt(a * b) * ((2.0 / k - k) * K - (2.0 / k) * E)


def slab_reflection(q: float, mu_r: float, t: float) -> float:
    """Reflection coefficient R(q) of a magnetic slab (q in 1/m, t in m)."""
    if q <= 0.0:
        return 0.0
    k = (mu_r - 1.0) / (mu_r + 1.0)
    x = math.exp(-2.0 * q * t)
    return k * (1.0 - x) / (1.0 - k * k * x)


# ----------------------------------------------------------------------------- data
@dataclass
class SheetSpec:
    """Flexible ferrite sheet. Typical: mu_r 100-200, 0.1-0.5 mm, B_sat 0.35-0.4 T."""
    mu_r: float = 150.0
    t_mm: float = 0.2
    B_sat: float = 0.35
    adhesive_mm: float = 0.05

    def meta(self):
        d = asdict(self)
        d["model"] = "Fourier-domain slab images (Hurley-Duffy type), laterally infinite sheet"
        d["approximations"] = ["rectangular turns -> equivalent round (equal area)", "constant mu_r up to B_sat",
                               "sheet loss not modelled", "equal current sharing between parallel layers"]
        return d


def _simpson_weights(n):
    return [1.0 if k in (0, n) else (4.0 if k % 2 else 2.0) for k in range(n + 1)]


def sheet_model(radii_m, layers, p: int, sheet: SheetSpec, r_probe_m=None, dq=None, qmax=None, want_B=True):
    """Integrate the Hankel-domain model for a coil whose turns (all layers identical) have the given radii.

    radii_m : equivalent round radius of every turn of ONE layer [m]
    layers  : list of (zt, zb) for each active layer: distance [m] from the layer mid-plane to the lower surface of the
              top sheet and to the upper surface of the bottom sheet (adhesive, mask, dielectrics included)
    p       : parallel layers per stage (every layer carries I / p)
    Returns {"M_coupling": inter-layer air mutual sum / p^2 [H],
             "dL": {"top","bottom","both"} sheet-induced inductance change / p^2 [H],
             "B_per_A": {"top","bottom","both"} peak sheet flux density per ampere of terminal current [T/A],
             "r_peak": {...}}
    The self term of each layer is NOT included (use a Mohan / Wheeler formula); this returns couplings and images.
    """
    n = len(layers)
    t = sheet.t_mm * 1e-3
    mu = sheet.mu_r
    zt = [l[0] for l in layers]
    zb = [l[1] for l in layers]
    D = zt[0] + zb[0]
    amax = max(radii_m)
    if dq is None:
        dq = min(60.0, 0.6 / amax)
    ys = zb
    dmin = min([2 * min(zt), 2 * min(zb)] + [abs(ys[i] - ys[j]) for i in range(n) for j in range(n) if abs(ys[i] - ys[j]) > 1e-9] + [1.0])
    if qmax is None:
        qmax = 14.0 / dmin
    nq = int(qmax / dq) + 1
    nq += nq % 2
    wts = _simpson_weights(nq)
    # unique |delta y| with ordered-pair counts
    deltas = {}
    for i in range(n):
        for j in range(n):
            u = round(abs(ys[i] - ys[j]), 12)
            deltas[u] = deltas.get(u, 0) + 1
    du = sorted(deltas.items())
    probes = r_probe_m or [f * amax for f in (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5)]
    M_c = dT = dB = dBoth = 0.0
    Bt = [0.0] * len(probes)
    Bb = [0.0] * len(probes)
    Btt = [0.0] * len(probes)     # top sheet field, both sheets present
    Bbb = [0.0] * len(probes)
    for k in range(1, nq + 1):
        q = k * dq
        w = wts[k]
        I1 = 0.0
        for a in radii_m:
            I1 += a * j1(q * a)
        I2 = I1 * I1
        R = slab_reflection(q, mu, t)
        eT = [math.exp(-q * z) for z in zt]
        eB = [math.exp(-q * z) for z in zb]
        ST, SB = sum(eT), sum(eB)
        M_c += w * I2 * sum(c * math.exp(-q * u) for u, c in du if u > 0.0)
        dT += w * I2 * R * ST * ST
        dB += w * I2 * R * SB * SB
        rho = R * R * math.exp(-2.0 * q * D)
        den = 1.0 - rho
        dire = rho * sum(c * math.exp(-q * u) for u, c in du)
        dbl = R * R * sum(c * (math.exp(-q * (2 * D - u)) + math.exp(-q * (2 * D + u))) for u, c in du)
        dBoth += w * I2 * (dire + R * SB * SB + R * ST * ST + dbl) / den
        if want_B:
            Ttop1 = (1.0 + R) * ST
            Tbot1 = (1.0 + R) * SB
            Ttop2 = (1.0 + R) / den * sum(e + R * math.exp(-q * (2 * D - z)) for e, z in zip(eT, zt))
            Tbot2 = (1.0 + R) / den * sum(e + R * math.exp(-q * (2 * D - z)) for e, z in zip(eB, zb))
            for ip, r in enumerate(probes):
                jr = j1(q * r) * I1 * w
                Bt[ip] += jr * Ttop1
                Bb[ip] += jr * Tbot1
                Btt[ip] += jr * Ttop2
                Bbb[ip] += jr * Tbot2
    f = math.pi * MU0 * dq / 3.0 / (p * p)
    out = {"M_coupling": M_c * f, "dL": {"top": dT * f, "bottom": dB * f, "both": dBoth * f}}
    if want_B:
        g = MU0 / (2.0 * t) * dq / 3.0 / p
        def peak(arr):
            vals = [abs(v) * g for v in arr]
            i = max(range(len(vals)), key=lambda x: vals[x])
            return vals[i], probes[i]
        res = {"top": peak(Bt), "bottom": peak(Bb)}
        b1, r1 = peak(Btt)
        b2, r2 = peak(Bbb)
        res["both"] = (max(b1, b2), r1 if b1 >= b2 else r2)
        out["B_per_A"] = {m: v[0] for m, v in res.items()}
        out["r_peak"] = {m: v[1] for m, v in res.items()}
    return out


def saturation_current(B_per_A: float, sheet: SheetSpec) -> float:
    """Terminal current [A] at which the peak sheet flux density reaches B_sat."""
    return float("inf") if B_per_A <= 0 else sheet.B_sat / B_per_A
