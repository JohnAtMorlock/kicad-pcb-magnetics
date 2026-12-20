"""Component-level magnetics analysis: map pure component excitation (frequency, RMS current, Bpk or AC
winding voltage) onto the engine, and analyse gapped-core and ferrite-sheet planar inductors.

Pure Python standard library.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Dict, Optional

from . import analysis, geometry, optimizer, physics as ph
from .board_reader import BoardStack
from .cores import get_core, get_material
from .ferrite_sheet import SheetSpec, saturation_current as sheet_isat, sheet_model
from .presets import Rating

MU0 = 4e-7 * math.pi


def voltage_for_Bpk(Bpk_T: float, turns: int, f: float, Ae_mm2: float, waveform: str = "square") -> float:
    Ae = Ae_mm2 * 1e-6
    if waveform == "square":
        return Bpk_T * 4.0 * turns * f * Ae
    return Bpk_T * 2.0 * math.pi * f * turns * Ae


def transformer_operating(spec: geometry.XfmrSpec, r: Rating) -> analysis.Operating:
    """Operating point for analysis.analyze_transformer from component excitation.

    The engine derives the winding current as power / Vp, so 'power' here is only Vp * I_rms (the apparent
    winding excitation), never a converter throughput.
    """
    Np = spec.n_p * spec.sequence.upper().count("P")
    core = get_core(spec.core)
    if r.drive == "Bpk":
        Vp = voltage_for_Bpk(r.Bpk_mT * 1e-3, Np, r.f_Hz, core.Ae, r.waveform)
    else:
        Vp = r.V_ac
    Vp = max(Vp, 1e-9)
    return analysis.Operating(f=r.f_Hz, Vp=Vp, power=Vp * r.I_rms, waveform=r.waveform, material=r.material,
                              gap_mm=r.gap_mm, T_cu=r.T_cu)


def analyze_transformer(spec, r: Rating, gap_keepout_mm: float = 0.0):
    op = transformer_operating(spec, r)
    lay, res, issues, metrics = optimizer.analyze_transformer_full(spec, op, gap_keepout_mm=gap_keepout_mm)
    mat = get_material(r.material)
    res["ratio"] = (res["Np"], res["Ns"])
    res["Bsat_mT"] = mat.Bsat_100C * 1e3
    res["B_sat_ok"] = res["B_pk_mT"] <= 0.8 * res["Bsat_mT"]
    res["R_dc_total_ref_mohm"] = res["R_dc_mohm"]["P"] + res["R_dc_mohm"]["S"] * res["Np"] ** 2 / max(1, res["Ns"] ** 2)
    res["V_winding"] = op.Vp
    res["excitation"] = r
    return lay, res, issues, metrics, op


def _core_delta_T(core, P_total_W: float) -> float:
    h_tot = core.window_height("EI") + 2.0 * max(1.2, core.h_half * 0.6)
    area_m2 = max(1e-4, (2.0 * (core.A * core.C + core.A * h_tot + core.C * h_tot) + 1.5 * core.A * core.C) * 1e-6)
    return P_total_W / (optimizer.H_CONV_EFF * area_m2)


# ----------------------------------------------------------------------------- inductors
def _sheet_layers(spec: geometry.IndSpec, sheet: SheetSpec):
    st = BoardStack(names=["L%d" % i for i in range(spec.n_layers)], cu_mm=[spec.cu_um * 1e-3] * spec.n_layers,
                    gap_mm=[spec.diel_um * 1e-3] * (spec.n_layers - 1))
    return [st.sheet_distances_m(i, sheet.adhesive_mm) for i in range(spec.n_layers)]


def _turn_radii_m(spec: geometry.IndSpec):
    return [math.sqrt((spec.ax + t * spec.pitch) * (spec.ay + t * spec.pitch)) * 1e-3 for t in range(spec.turns)]


def gap_for_inductance(core_name: str, material: str, turns: int, L_target_uH: float) -> float:
    """Centre-leg gap (mm) that gives L_target for N turns (0 if the ungapped core is already below target)."""
    core, mat = get_core(core_name), get_material(material)
    if ph.core_inductance(core, mat, turns, 0.0)["L"] * 1e6 <= L_target_uH:
        return 0.0
    lo, hi = 0.0, 5.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if ph.core_inductance(core, mat, turns, mid)["L"] * 1e6 > L_target_uH:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def spiral_self_capacitance(lay: geometry.Layout) -> float:
    """Equivalent terminal self-capacitance [F] of a series-connected multilayer spiral (energy method).

    Adjacent layers are connected alternately at the inner via and at the outer end, so the voltage between
    them ramps from ~0 at the connecting via to ~2 V / n_layers at the far end. With a linear ramp the mean
    square voltage difference is (2 V / n)^2 / 3, and C_eq = sum(C_pair * <dV^2>) / V^2. Turn-to-turn
    capacitance inside a layer is neglected, so this is a lower bound on C and the SRF is an upper estimate.
    """
    st = lay.stackup
    n = max(1, st.n)
    c_eq = 0.0
    for li in range(st.n - 1):
        area = geometry.overlap_area_mm2(lay, li, li + 1) * 1e-6
        c_pair = ph.plate_capacitance(area, st.diel_um[li] * 1e-6, st.er)
        c_eq += c_pair * (2.0 / n) ** 2 / 3.0
    return c_eq


def analyze_inductor(spec: geometry.IndSpec, r: Rating, style: str = "air", core_name: Optional[str] = None,
                     sheet: Optional[SheetSpec] = None, sheet_mode: str = "both"):
    """style: 'air', 'sheet' (ferrite sheet backing) or 'core' (planar gapped core)."""
    core_name = core_name or spec.core or "E22/6/16"
    spec = dataclasses.replace(spec, core=core_name if style == "core" else None)
    lay, res, issues, _ = optimizer.analyze_inductor_full(spec, r.f_Hz, r.I_rms, r.T_cu, skip_neumann=(style == 'core'))
    issues = list(issues)
    res.update(style=style, L_uH=res["L_neumann_uH"], sheet_boost=1.0, B_pk_mT=None, I_sat_A=None, P_core=0.0)
    N = spec.turns * spec.n_layers
    res["N_total"] = N
    I_pk = r.I_rms * (1.0 if r.waveform == "square" else math.sqrt(2.0))
    if style == "sheet":
        sheet = sheet or SheetSpec()
        try:
            radii = _turn_radii_m(spec)
            amax = max(radii)
            sm = sheet_model(radii, _sheet_layers(spec, sheet), 1, sheet,
                             r_probe_m=[amax * (0.1 + 1.5 * i / 8) for i in range(9)])
            L_sheet = res["L_neumann_uH"] + sm["dL"][sheet_mode] * 1e6
            res["sheet_boost"] = L_sheet / max(1e-9, res["L_neumann_uH"])
            res["L_uH"] = L_sheet
            res["I_sat_A"] = sheet_isat(sm["B_per_A"][sheet_mode], sheet)
            res["B_pk_mT"] = sm["B_per_A"][sheet_mode] * I_pk * 1e3
            res["Bsat_mT"] = sheet.B_sat * 1e3
        except Exception as exc:  # fall back to air-core numbers; reported in the status line
            res["sheet_error"] = str(exc)
    elif style == "core":
        core, mat = get_core(core_name), get_material(r.material)
        cl = ph.core_inductance(core, mat, N, r.gap_mm)
        res["L_uH"] = cl["L"] * 1e6
        res["AL_nH"] = cl["AL_nH"]
        res["B_pk_mT"] = ph.peak_flux_density(core, mat, N, I_pk, r.gap_mm) * 1e3
        res["Bsat_mT"] = mat.Bsat_100C * 1e3
        res["I_sat_A"] = ph.saturation_current(core, mat, N, r.gap_mm)
        res["P_core"] = ph.core_loss(core, mat, r.f_Hz, res["B_pk_mT"] * 1e-3, r.waveform)
        outer_x = spec.ax + (spec.turns - 1) * spec.pitch + spec.w / 2.0
        outer_y = spec.ay + (spec.turns - 1) * spec.pitch + spec.w / 2.0
        if outer_x > core.E_in / 2.0 - spec.slot_tol / 2.0 - spec.edge_clr + 1e-9:
            issues.append(geometry.Issue("window", "winding exceeds the core window width"))
        hx, hy = core.centre_leg_half_extents()
        need = spec.slot_tol / 2.0 + spec.edge_clr
        if spec.ax - spec.w / 2.0 < hx + need - 1e-9 or spec.ay - spec.w / 2.0 < hy + need - 1e-9:
            issues.append(geometry.Issue("slot", "inner turn too close to the centre-leg slot"))
        del outer_y
    if res["B_pk_mT"] is not None:
        res["B_sat_ok"] = res["B_pk_mT"] <= 0.8 * res.get("Bsat_mT", 400.0)
    res["Q"] = (2.0 * math.pi * r.f_Hz * res["L_uH"] * 1e-6) / max(1e-9, res["R_ac_mohm"] * 1e-3)
    res["P_cu_ac"] = res["R_ac_mohm"] * 1e-3 * r.I_rms ** 2
    res["P_total"] = res["P_cu_ac"] + res["P_core"]
    if style == "air":
        c_self = spiral_self_capacitance(lay)
        res["C_self_pF"] = c_self * 1e12
        res["SRF_MHz"] = ph.srf(res["L_uH"] * 1e-6, c_self) / 1e6 if c_self > 0 else None
    if style == "core":
        res["delta_T_C"] = _core_delta_T(get_core(core_name), res["P_total"])
    else:
        res["delta_T_C"] = optimizer.estimate_inductor_delta_T(lay, res["P_total"])
    res["excitation"] = r
    return lay, res, issues


def _winding_polyline_3d(lay: geometry.Layout, layers_list, sign_y: float):
    """3D polyline (metres) of a series-connected spiral winding across layers_list."""
    st = lay.stackup
    pts3 = []
    for k, li in enumerate(layers_list):
        poly = analysis.layer_polyline(lay, li)
        if not poly:
            continue
        if k % 2 == 0:
            poly = poly[::-1]
        z = st.z_mm(li)
        pts3 += [(x * 1e-3, y * 1e-3, z * 1e-3) for x, y in poly]
    return pts3


def _approx_coreless_coupling(lay: geometry.Layout, p_layers, s_layers) -> float:
    """Interleaved planar spiral coupling factor k from layer separation and outer radius."""
    st = lay.stackup
    spec = lay.params["spec"]
    outer_p = 2.0 * (spec.ax_p + (spec.turns_p - 1) * spec.pitch_p + spec.w_p / 2.0)
    outer_s = 2.0 * (spec.ax_s + (spec.turns_s - 1) * spec.pitch_s + spec.w_s / 2.0)
    r_mean = max(1.0, 0.25 * (outer_p + outer_s))
    # Mean vertical distance between nearest P and S layers
    dists = [abs(st.z_mm(pi) - st.z_mm(si)) for pi in p_layers for si in s_layers]
    d_mean = sum(dists) / max(1, len(dists))
    # Interleaved planar spirals have high coupling that rolls off gently with d/r
    k = 0.96 * math.exp(-0.55 * d_mean / r_mean)
    return max(0.55, min(0.985, k))


def analyze_coreless_transformer(spec: geometry.CorelessXfmrSpec, r: Rating,
                                 sheet_mode: str = "none", sheet: Optional[SheetSpec] = None):
    """Analyze a Coreless PCB Spiral Transformer with optional ferrite sheet."""
    lay = geometry.build_coreless_transformer(spec)
    issues, metrics = geometry.validate(lay, spec.clearance, 0.3, min(spec.w_p, spec.w_s))
    p_layers = lay.params["p_layers"]
    s_layers = lay.params["s_layers"]
    Np = spec.turns_p * len(p_layers)
    Ns = spec.turns_s * len(s_layers)

    pts_p = _winding_polyline_3d(lay, p_layers, 1.0)
    gmd_p = ph.rect_gmd(spec.w_p * 1e-3, spec.cu_um * 1e-6)
    Lp_air = ph.neumann_inductance(pts_p, gmd_p, max_elem=0.8e-3) * 1e6

    sheet_boost = 1.0
    B_pk_mT = None
    I_sat_A = None
    if sheet_mode in ("top", "both"):
        sheet = sheet or SheetSpec()
        try:
            radii = [math.sqrt((spec.ax_p + t * spec.pitch_p) * (spec.ay_p + t * spec.pitch_p)) * 1e-3
                     for t in range(spec.turns_p)]
            st = BoardStack(names=["L%d" % i for i in range(lay.stackup.n)],
                            cu_mm=[u * 1e-3 for u in lay.stackup.cu_um],
                            gap_mm=[d * 1e-3 for d in lay.stackup.diel_um])
            sl = [st.sheet_distances_m(li, sheet.adhesive_mm) for li in p_layers]
            amax = max(radii)
            sm = sheet_model(radii, sl, 1, sheet,
                             r_probe_m=[amax * (0.1 + 1.5 * i / 8) for i in range(9)])
            Lp_sheet = Lp_air + sm["dL"][sheet_mode] * 1e6
            sheet_boost = Lp_sheet / max(1e-9, Lp_air)
            Lm_uH = Lp_sheet
            I_pk = r.I_rms * (1.0 if r.waveform == "square" else math.sqrt(2.0))
            I_sat_A = sheet_isat(sm["B_per_A"][sheet_mode], sheet)
            B_pk_mT = sm["B_per_A"][sheet_mode] * I_pk * 1e3
        except Exception:
            Lm_uH = Lp_air
    else:
        Lm_uH = Lp_air

    k_c = _approx_coreless_coupling(lay, p_layers, s_layers)
    if sheet_mode in ("top", "both"):
        k_c = min(0.99, k_c + 0.015)
    Llk_uH = Lm_uH * max(0.005, 1.0 - k_c * k_c)

    layers = analysis.stack_layers(lay)
    Ip = max(1e-6, r.I_rms)
    Is = Ip * Np / max(1, Ns)
    currents = {"P": Ip, "S": Is}
    parallel = {"P": 1, "S": 1}
    ac = ph.stack_ac_resistance(layers, currents, parallel, r.f_Hz, r.T_cu)
    cl = ph.copper_loss(layers, currents, parallel, r.f_Hz, r.waveform, r.T_cu, 11)
    R_dc = {w: ac[w]["Rdc"] * 1e3 for w in ac}
    R_ac = {w: ac[w]["Rac"] * 1e3 for w in ac}
    FR = {w: ac[w]["FR"] for w in ac}
    P_cu_dc = sum(v["P_dc"] for v in cl.values())
    P_cu_ac = sum(v["P_ac"] for v in cl.values())
    P_core = 0.0
    P_total = P_cu_ac + P_core
    dT = optimizer.estimate_inductor_delta_T(lay, P_total)
    Q = (2.0 * math.pi * r.f_Hz * Lm_uH * 1e-6) / max(1e-9, R_ac["P"] * 1e-3)

    # Outer footprint
    ow_p = 2.0 * (spec.ax_p + (spec.turns_p - 1) * spec.pitch_p + spec.w_p / 2.0)
    ow_s = 2.0 * (spec.ax_s + (spec.turns_s - 1) * spec.pitch_s + spec.w_s / 2.0)
    fw = max(ow_p, ow_s)

    res = {
        "coreless": True,
        "sequence": lay.params["sequence"],
        "Np": Np,
        "Ns": Ns,
        "ratio": (Np, Ns),
        "Ip_rms": Ip,
        "Is_rms": Is,
        "f": r.f_Hz,
        "Lm_uH": Lm_uH,
        "L_mag_uH": Lm_uH,
        "L_uH": Lm_uH,
        "Llk_uH": Llk_uH,
        "L_leak_nH": Llk_uH * 1e3,
        "k_coupling": k_c,
        "sheet_boost": sheet_boost,
        "R_dc_mohm": R_dc,
        "R_ac_mohm": R_ac,
        "FR_fund": FR,
        "FR": FR["P"],
        "R_dc_total_ref_mohm": R_dc["P"] + R_dc["S"] * (Np ** 2) / max(1, Ns ** 2),
        "P_cu_dc": P_cu_dc,
        "P_cu_ac": P_cu_ac,
        "P_core": P_core,
        "P_fringe": 0.0,
        "P_total": P_total,
        "B_pk_mT": B_pk_mT,
        "I_sat_A": I_sat_A,
        "Bsat_mT": 400.0,
        "B_sat_ok": True if B_pk_mT is None else (B_pk_mT <= 320.0),
        "Q": Q,
        "delta_T_C": dT,
        "footprint_mm": round(fw, 2),
        "delta_skin_um": ph.skin_depth(r.f_Hz, r.T_cu) * 1e6,
        "excitation": r,
    }
    return lay, res, issues, metrics
