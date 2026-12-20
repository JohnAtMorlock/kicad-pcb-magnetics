"""The 1 MHz GaN example: 48 V -> 12 V, 100 W, four-layer P-S-P-S planar transformer on an E22/6/16 + plate, 3F46."""
import dataclasses
import json
import os

from . import analysis, geometry

SPEC = geometry.XfmrSpec(core="E22/6/16", halves="EI", sequence="PSPS", n_p=2, w_p=2.0, pitch_p=2.4,
                         cu_um=70.0, diel_um=200.0)
OP = analysis.Operating(f=1e6, Vp=48.0, power=100.0, waveform="square", material="3F46", gap_mm=0.0)


def build(sequence="PSPS"):
    spec = dataclasses.replace(SPEC, sequence=sequence)
    return spec, geometry.build_transformer(spec)


def run(out_dir, write_pcb=True):
    """Build, validate, analyse; write the board and a JSON report into out_dir. Returns the report dict."""
    spec, lay = build()
    issues, metrics = geometry.validate(lay, spec.clearance, spec.edge_clr, min_vertical_mm=0.1, min_lateral_mm=0.5)
    rep = {"issues": [i.message for i in issues], "metrics": metrics, "analysis": analysis.analyze_transformer(lay, OP)}
    cmp_ = {}
    for seq in ("PSPS", "PPSS"):
        s2, l2 = build(seq)
        cmp_[seq] = analysis.analyze_transformer(l2, OP)
    rep["compare"] = {k: {"P_cu_ac": v["P_cu_ac"], "FR_eff": v["FR_eff"], "m_eff": v["m_eff"], "L_leak_nH": v["L_leak_nH"],
                          "C_eq_pF": v["C_eq_pF"], "SRF_MHz": v["SRF_MHz"]} for k, v in cmp_.items()}
    os.makedirs(out_dir, exist_ok=True)
    if write_pcb:
        from . import kicad_gen
        path = os.path.join(out_dir, "e22_1mhz_xfmr.kicad_pcb")
        rep["pcb"] = kicad_gen.write_kicad_pcb(lay, path, clearance=spec.clearance, edge_clearance=spec.edge_clr)
        rep["pcb_path"] = os.path.basename(path)
    with open(os.path.join(out_dir, "e22_1mhz_report.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    return rep
