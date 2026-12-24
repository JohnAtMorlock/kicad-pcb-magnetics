"""Regression tests for the GB-51 accuracy/consistency fixes.

1. IACS annealed-copper defaults (rho_20 = 1.7241e-8 Ohm*m, alpha = 0.00393 /C, 1 oz = 35 um).
2. Skin-depth-adaptive PEEC filaments -> MHz R_ac within 5% of live FastHenry 3.0.1.
3. Exact analytical oriented-panel BEM -> layer-to-layer C within 5% of live FasterCap 6.0.7.
4. Exported .kicad_pcb boards carry a full (setup (stackup ...)) block and pass kicad-cli DRC.
"""

from __future__ import annotations

import math
import re
import time
from pathlib import Path

import numpy as np
import pytest

from planar_engine.models.geometry import (
    COPPER_ALPHA_T,
    COPPER_OZ_TO_M,
    COPPER_RHO_20C,
    InterleavedPlanarTransformer,
    PCBStackup,
    PlanarSpiralInductor,
    copper_resistivity,
)
from planar_engine.solvers.py_peec import (
    extract_capacitance_bem,
    extract_spiral_peec,
    skin_adaptive_filament_counts,
)
from planar_engine.solvers.fasthenry import find_fasthenry, generate_spiral_fasthenry_inp, run_fasthenry
from planar_engine.solvers.fastercap import find_fastercap, run_fastercap
from planar_engine.exporters.kicad import (
    export_spiral_kicad_pcb,
    export_transformer_kicad_pcb,
    verify_kicad_pcb_with_cli,
)

FREQS = [1.0e3, 1.0e6, 5.0e6]


def _spiral() -> PlanarSpiralInductor:
    return PlanarSpiralInductor(name="planar_2L_5T_spiral", temp_c=20.0)


def _rl(res):
    out = []
    for z, f in zip(res.z_matrices, res.freqs_hz):
        out.append((float(z[0, 0].real), float(z[0, 0].imag) / (2.0 * math.pi * f)))
    return out


# ---------------------------------------------------------------- 1. copper constants
def test_iacs_copper_constants():
    assert COPPER_RHO_20C == pytest.approx(1.7241e-8, rel=1e-12)
    assert 1.0 / COPPER_RHO_20C == pytest.approx(5.8e7, rel=1e-4)
    assert COPPER_ALPHA_T == pytest.approx(0.00393, rel=1e-12)
    assert COPPER_OZ_TO_M == pytest.approx(35.0e-6, rel=1e-12)
    assert copper_resistivity(20.0) == pytest.approx(1.7241e-8, rel=1e-12)
    assert PCBStackup(num_layers=2, copper_oz=2.0).layer_thickness_m(0) == pytest.approx(70.0e-6)
    assert PCBStackup(num_layers=2, copper_oz=1.0).layer_thickness_m(0) == pytest.approx(35.0e-6)


# ---------------------------------------------------------------- 2. adaptive PEEC filaments
def test_skin_adaptive_filament_counts():
    sp = _spiral()
    w, h = sp.trace_width_m, sp.stackup.layer_thickness_m(0)
    assert skin_adaptive_filament_counts(w, h, 1.0e3, 20.0) == (3, 2)
    assert skin_adaptive_filament_counts(w, h, 1.0e6, 20.0) == (7, 3)
    assert skin_adaptive_filament_counts(w, h, 5.0e6, 20.0) == (7, 3)


def test_adaptive_matches_explicit_7x3_at_mhz_and_3x2_at_dc():
    sp = _spiral()
    adapt = _rl(extract_spiral_peec(sp, FREQS))
    coarse = _rl(extract_spiral_peec(sp, FREQS, nwinc=3, nhinc=2))
    fine = _rl(extract_spiral_peec(sp, FREQS, nwinc=7, nhinc=3))
    assert adapt[0] == pytest.approx(coarse[0], rel=1e-9)
    assert adapt[1] == pytest.approx(fine[1], rel=1e-9)
    assert adapt[2] == pytest.approx(fine[2], rel=1e-9)
    # the old fixed 3x2 mesh badly under-read 5 MHz R_ac
    assert coarse[2][0] < 0.8 * adapt[2][0]


@pytest.mark.skipif(find_fasthenry() is None, reason="FastHenry not installed")
def test_adaptive_peec_vs_live_fasthenry():
    sp = _spiral()
    peec = _rl(extract_spiral_peec(sp, FREQS))
    for (r_p, l_p), f in zip(peec, FREQS):
        inp = generate_spiral_fasthenry_inp(sp, fmin_hz=f, fmax_hz=f, ndec=1.0, nwinc=7, nhinc=3)
        (r_f, l_f), = _rl(run_fasthenry(inp, timeout_s=600.0))
        assert abs(r_p - r_f) / r_f < 0.05, f"R_ac({f:g} Hz): PEEC {r_p*1e3:.2f} vs FH {r_f*1e3:.2f} mOhm"
        assert abs(l_p - l_f) / l_f < 0.015, f"L({f:g} Hz): PEEC {l_p*1e9:.2f} vs FH {l_f*1e9:.2f} nH"


# ---------------------------------------------------------------- 3. analytical BEM
@pytest.mark.parametrize("shape", ["rectangular", "octagonal", "circular"])
def test_bem_matrix_is_physical(shape):
    sp = PlanarSpiralInductor(name="x", shape=shape, temp_c=20.0)
    t = time.time()
    c = extract_capacitance_bem(sp).cap_matrix_f
    assert time.time() - t < 5.0
    assert c.shape == (2, 2)
    assert c[0, 1] == pytest.approx(c[1, 0], rel=1e-12)
    assert np.all(np.linalg.eigvalsh(c) > 0.0)
    assert c[0, 0] > 0.0 and c[1, 1] > 0.0 and c[0, 1] < 0.0
    # layer-to-layer mutual capacitance must exceed the old annular-plate value (~4.68 pF)
    if shape == "rectangular":
        assert 7.5e-12 < -c[0, 1] < 8.4e-12


@pytest.mark.skipif(find_fastercap() is None, reason="FasterCap not installed")
def test_bem_vs_live_fastercap_spiral():
    sp = _spiral()
    c_bem = -extract_capacitance_bem(sp).cap_matrix_f[0, 1]
    c_fc = -run_fastercap(sp, rel_tol=0.05, timeout_s=600.0).cap_matrix_f[0, 1]
    assert abs(c_bem - c_fc) / c_fc < 0.05, f"BEM {c_bem*1e12:.3f} pF vs FasterCap {c_fc*1e12:.3f} pF"


# ---------------------------------------------------------------- 4. KiCad stackup export
def _stackup_text(pcb: str) -> str:
    setup = pcb[pcb.index("(setup"):]
    assert "(stackup" in setup
    return setup[setup.index("(stackup"):setup.index("(pad_to_mask_clearance")]


def test_spiral_export_writes_stackup(tmp_path: Path):
    sp = _spiral()
    pcb = export_spiral_kicad_pcb(sp)
    st = _stackup_text(pcb)
    cu = re.findall(r'\(layer "([^"]+\.Cu)" \(type "copper"\) \(thickness ([0-9.]+)\)\)', st)
    assert [n for n, _ in cu] == ["F.Cu", "B.Cu"]
    for _, t in cu:
        assert float(t) == pytest.approx(0.070, abs=1e-6)
    diel = re.findall(r'\(layer "dielectric \d+" \(type "core"\) \(thickness ([0-9.]+)\).*?\(epsilon_r ([0-9.]+)\)', st)
    assert len(diel) == 1
    assert float(diel[0][0]) == pytest.approx(1.5)
    assert float(diel[0][1]) == pytest.approx(sp.stackup.dielectric_er)


def test_transformer_export_writes_stackup():
    xfmr = InterleavedPlanarTransformer.from_sequence(
        "TestXfmr4L", "E32/6/20", "3F46", ["P", "S", "P", "S"],
        turns_per_primary_layer=2, turns_per_secondary_layer=1, copper_oz=2.0,
    )
    st = _stackup_text(export_transformer_kicad_pcb(xfmr))
    cu = re.findall(r'\(layer "([^"]+\.Cu)" \(type "copper"\) \(thickness ([0-9.]+)\)\)', st)
    assert [n for n, _ in cu] == ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    assert len(re.findall(r'\(epsilon_r ', st)) == 3


@pytest.mark.parametrize("kind", ["spiral", "transformer"])
def test_exported_boards_with_stackup_pass_kicad_cli_drc(tmp_path: Path, kind):
    if kind == "spiral":
        pcb = export_spiral_kicad_pcb(_spiral())
    else:
        pcb = export_transformer_kicad_pcb(
            InterleavedPlanarTransformer.from_sequence(
                "TestXfmr4L", "E32/6/20", "3F46", ["P", "S", "P", "S"],
                turns_per_primary_layer=2, turns_per_secondary_layer=1, copper_oz=2.0,
            )
        )
    f = tmp_path / f"{kind}.kicad_pcb"
    f.write_text(pcb, encoding="utf-8")
    res = verify_kicad_pcb_with_cli(f)
    if not res["available"]:
        pytest.skip("kicad-cli not installed")
    assert res["passed"], f"kicad-cli DRC failed: {res}"
    assert res["violations"] == 0 and res["unconnected"] == 0
