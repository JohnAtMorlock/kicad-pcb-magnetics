"""Tool 3 glue: turn a Layout into physics inputs and report AC resistance, losses, capacitance and SRF."""
import math
from dataclasses import dataclass
from typing import Dict, List

from . import physics as ph
from .cores import get_core, get_material
from .geometry import Layout, overlap_area_mm2, window_utilization


@dataclass
class Operating:
    f: float = 1e6              # switching frequency, Hz
    Vp: float = 48.0            # primary winding voltage amplitude (+-Vp square, or peak for sine), V
    power: float = 100.0        # transferred power, W (sets the winding currents at unity power factor)
    waveform: str = "square"    # "square" (50 % duty) or "sine"
    material: str = "3F46"
    gap_mm: float = 0.0         # total centre-leg gap
    T_cu: float = 100.0         # copper temperature for resistivity, deg C
    n_harm: int = 15            # highest harmonic included for square currents


def stack_layers(layout: Layout) -> List[ph.StackLayer]:
    """Dowell stack (top to bottom) from the layout: one StackLayer per winding layer."""
    cu = layout.stackup.cu_um
    out = []
    for li in sorted(layout.layer_info):
        i = layout.layer_info[li]
        out.append(ph.StackLayer(i["winding"], i["turns"], i["width"] * 1e-3, cu[li] * 1e-6,
                                 layout.layer_turn_length_m(li), i["pitch"] * 1e-3, i["sign"]))
    return out


def layer_voltage_ramps(layout: Layout, Vp: float, Vs: float):
    """(start, end) voltage of every winding layer, inner end -> outer end, for the energy method."""
    seq = layout.params["sequence"]
    ramps = {}
    k = 0
    for li, c in enumerate(seq):
        if c == "P":
            ramps[li] = (Vp / 2, Vp) if k == 0 else (Vp / 2, 0.0)
            k += 1
        else:
            ramps[li] = (0.0, Vs)
    return ramps


def analyze_transformer(layout: Layout, op: Operating) -> Dict:
    """Full Tool-3 analysis of a transformer layout from geometry.build_transformer."""
    P = layout.params
    spec, core = P["spec"], P["core"]
    mat = get_material(op.material)
    layers = stack_layers(layout)
    seq = P["sequence"]
    n_s_layers = seq.count("S")
    Np = spec.n_p * seq.count("P")
    Ns = 1
    Ip = op.power / op.Vp
    Is = Ip * Np / Ns
    currents = {"P": Ip, "S": Is}
    parallel = {"P": 1, "S": n_s_layers}
    res = {"sequence": seq, "Np": Np, "Ns": Ns, "Ip_rms": Ip, "Is_rms": Is, "f": op.f}

    # --- copper
    q, m_eff = ph.interleave_factors(layers, currents, parallel)
    res["m_eff"] = m_eff
    res["delta_skin_um"] = ph.skin_depth(op.f, op.T_cu) * 1e6
    ac = ph.stack_ac_resistance(layers, currents, parallel, op.f, op.T_cu)
    res["R_dc_mohm"] = {w: ac[w]["Rdc"] * 1e3 for w in ac}
    res["R_ac_mohm"] = {w: ac[w]["Rac"] * 1e3 for w in ac}
    res["FR_fund"] = {w: ac[w]["FR"] for w in ac}
    cl = ph.copper_loss(layers, currents, parallel, op.f, op.waveform, op.T_cu, op.n_harm)
    res["copper"] = cl
    res["P_cu_dc"] = sum(v["P_dc"] for v in cl.values())
    res["P_cu_ac"] = sum(v["P_ac"] for v in cl.values())
    res["FR_eff"] = {w: cl[w]["FR_eff"] for w in cl}
    cu_mm = layout.stackup.cu_um
    J = {}
    for li in sorted(layout.layer_info):
        i = layout.layer_info[li]
        w = i["winding"]
        I_layer = currents[w] / parallel[w]
        J[li] = I_layer / (i["width"] * cu_mm[li] * 1e-3)
    res["J_rms_A_mm2"] = J

    # --- magnetics
    cl_ind = ph.core_inductance(core, mat, Np, op.gap_mm)
    res["L_mag_uH"] = cl_ind["L"] * 1e6
    res["AL_nH"] = cl_ind["AL_nH"]
    res["B_pk_mT"] = ph.transformer_Bpk(op.Vp, Np, op.f, core.Ae, op.waveform) * 1e3
    res["B_sat_margin"] = mat.Bsat_100C * 1e3 / res["B_pk_mT"]
    res["I_mag_pk_A"] = (op.Vp / (4 * op.f * cl_ind["L"]) if op.waveform == "square"
                         else op.Vp / (2 * math.pi * op.f * cl_ind["L"]))
    res["P_core"] = ph.core_loss(core, mat, op.f, res["B_pk_mT"] * 1e-3, op.waveform)
    res["Pv_kW_m3"] = ph.steinmetz_loss_density(mat, op.f, res["B_pk_mT"] * 1e-3, op.waveform) / 1e3
    res["P_total"] = res["P_cu_ac"] + res["P_core"]
    res["efficiency_pct"] = 100.0 * op.power / (op.power + res["P_total"])

    # --- leakage (referred to the primary)
    st = layout.stackup
    gaps = [d * 1e-6 for d in st.diel_um]
    mlt = layers[0].length / layers[0].turns
    L_lk = ph.leakage_inductance(layers, currents, parallel, gaps, core.window_width * 1e-3, mlt, Ip)
    res["L_leak_nH"] = L_lk * 1e9

    # --- capacitance (energy method, primary-referred)
    Vs = op.Vp * Ns / Np
    ramps = layer_voltage_ramps(layout, op.Vp, Vs)
    pairs, c_detail = [], {"P-S": 0.0, "P-P": 0.0, "S-S": 0.0, "turn-turn": 0.0}
    for li in range(st.n - 1):
        a, b = seq[li], seq[li + 1]
        area = overlap_area_mm2(layout, li, li + 1) * 1e-6
        C = ph.plate_capacitance(area, st.diel_um[li] * 1e-6, st.er)
        corr = (a == b)
        msd = ph.mean_square_diff(*ramps[li], *ramps[li + 1], correlated=corr)
        pairs.append((C, msd))
        key = "P-S" if a != b else ("P-P" if a == "P" else "S-S")
        c_detail[key] += C * msd / op.Vp ** 2
    # turn-to-turn inside each primary layer (adjacent turns, fringing in air/FR4 -> er_eff)
    er_eff = (1.0 + st.er) / 2.0
    for li, i in layout.layer_info.items():
        if i["winding"] == "P" and i["turns"] > 1:
            gap = (i["pitch"] - i["width"]) * 1e-3
            length = layout.layer_turn_length_m(li) * (i["turns"] - 1) / i["turns"]
            C = ph.EPS0 * er_eff * st.cu_um[li] * 1e-6 / gap * length
            dv = abs(ramps[li][1] - ramps[li][0]) / i["turns"]          # voltage between neighbouring turns
            pairs.append((C, dv * dv))
            c_detail["turn-turn"] += C * dv * dv / op.Vp ** 2
    res["C_eq_pF"] = ph.energy_capacitance(pairs, op.Vp) * 1e12
    res["C_detail_pF"] = {k: v * 1e12 for k, v in c_detail.items()}
    res["SRF_MHz"] = ph.srf(cl_ind["L"], res["C_eq_pF"] * 1e-12) / 1e6

    # --- fit
    info = {k: v for k, v in layout.layer_info.items()}
    res["window_fill_pct"] = 100.0 * window_utilization(core, P["halves"], info, cu_mm)
    res["pcb_thickness_mm"] = st.thickness_mm
    res["window_height_mm"] = core.window_height(P["halves"])
    return res


def compare_interleaving(spec, op: Operating, sequences=("PSPS", "PPSS", "SPPS"), freqs=None):
    """F_R(f) per sequence on the same copper: {sequence: {f: {winding: FR}}}. Uses geometry.build_transformer."""
    from .geometry import build_transformer
    import dataclasses
    freqs = freqs or [10 ** (4 + 0.25 * k) for k in range(0, 17)]
    out = {}
    for seq in sequences:
        lay = build_transformer(dataclasses.replace(spec, sequence=seq))
        layers = stack_layers(lay)
        Np = spec.n_p * 2
        Ip = op.power / op.Vp
        cur = {"P": Ip, "S": Ip * Np}
        par = {"P": 1, "S": seq.count("S")}
        out[seq] = {}
        for f in freqs:
            r = ph.stack_ac_resistance(layers, cur, par, f, op.T_cu)
            out[seq][f] = {w: r[w]["FR"] for w in r}
            out[seq][f]["R_total_mohm"] = sum(r[w]["Rac"] * cur[w] ** 2 for w in r) / Ip ** 2 * 1e3
    return out


def analyze_inductor(layout: Layout, f: float, I_rms: float, T_cu: float = 100.0, skip_neumann: bool = False):
    """Tool-1 numbers for a planar spiral inductor layout: Neumann L, Mohan L (first layer), R_dc, R_ac, J."""
    spec = layout.params["spec"]
    pts3 = []
    n_s = spec.n_layers
    st = layout.stackup
    coil_layers = layout.params.get("coil_layers") or list(range(n_s))
    for k in range(n_s):
        li = coil_layers[k]
        poly = layer_polyline(layout, li)
        if k % 2 == 0:
            poly = poly[::-1]       # layers are generated outward; layer 0 is traversed inward
        z = st.z_mm(li)
        pts3 += [(x * 1e-3, y * 1e-3, z * 1e-3) for x, y in poly]
    gmd = ph.rect_gmd(spec.w * 1e-3, spec.cu_um * 1e-6)
    L_nm = 0.0 if skip_neumann else ph.neumann_inductance(pts3, gmd, max_elem=0.5e-3)
    outer = 2 * (spec.ax + (spec.turns - 1) * spec.pitch + spec.w / 2)
    inner = 2 * (spec.ax - spec.w / 2)
    shape = {"rect": "square", "octagon": "octagon", "racetrack": "octagon", "circle": "circle"}[spec.shape]
    L1 = ph.spiral_L_mohan(spec.turns, outer * 1e-3, inner * 1e-3, shape)
    layers = stack_layers(layout)
    cur, par = {"L": I_rms}, {"L": 1}
    r = ph.stack_ac_resistance(layers, cur, par, f, T_cu)["L"]
    return {"L_neumann_uH": L_nm * 1e6, "L_mohan_single_layer_uH": L1 * 1e6, "turns_total": spec.turns * n_s,
            "R_dc_mohm": r["Rdc"] * 1e3, "R_ac_mohm": r["Rac"] * 1e3, "FR": r["FR"],
            "delta_skin_um": ph.skin_depth(f, T_cu) * 1e6}


def layer_polyline(layout: Layout, layer: int):
    """Ordered centre-line points of the 'turn' path of one layer (generation order)."""
    segs = sorted([s for s in layout.segs if s.layer == layer and s.role == "turn"], key=lambda s: (s.path, s.s0))
    pts = []
    for s in segs:
        if not pts:
            pts.append((s.x1, s.y1))
        pts.append((s.x2, s.y2))
    return pts
