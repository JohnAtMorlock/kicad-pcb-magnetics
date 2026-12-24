"""Unit tests for pure-Python 2D FEM, 3D PEEC/BEM, solver parity vs. native, and standalone KiCad PCM zip."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from planar_engine.benchmarks.published import (
    build_epc9149_benchmark,
    build_epc9174_benchmark,
    build_spiral_2l_20mm_benchmark,
)
from planar_engine.benchmarks.scorecard import run_scorecard
from planar_engine.models.geometry import InterleavedPlanarTransformer, PCBStackup, PlanarSpiralInductor
from planar_engine.pareto import ParetoSweepConfig, run_pareto_sweep
from planar_engine.solvers.fasthenry import (
    default_termination_geometry,
    find_fasthenry,
    generate_spiral_fasthenry_inp,
    generate_termination_fasthenry_inp,
    run_fasthenry,
)
from planar_engine.solvers.fem_core import find_xfemm_binaries, solve_transformer_core_fem
from planar_engine.solvers.py_fem_core import solve_transformer_core_py_fem
from planar_engine.solvers.py_peec import (
    extract_capacitance_bem,
    extract_spiral_peec,
    extract_termination_leakage_peec,
)


def test_py_fem_core_magnetostatic_epc9149_and_epc9174():
    for bm in (build_epc9149_benchmark(), build_epc9174_benchmark()):
        res = solve_transformer_core_py_fem(bm.component, bm.freq_hz, bm.v_pri_v, waveform=bm.waveform)
        assert res.num_triangles > 2000
        assert res.num_core_triangles > 500
        assert res.k_crowd_loss > 1.5
        assert res.p_core_fem_w > res.p_core_uniform_w
        assert res.l_m_fem_h > 0.5e-6
        assert res.l_lk_2d_fem_h is not None and 0.5e-9 < res.l_lk_2d_fem_h < 5.0e-9


def test_py_fem_core_eddy_current_ac_pde():
    e22 = InterleavedPlanarTransformer.from_sequence(
        name="E22_AC",
        core_name="E22/6/16",
        material_name="3F46",
        sequence=["P", "S", "P", "S"],
        turns_per_primary_layer=2,
        turns_per_secondary_layer=1,
        copper_oz=2.0,
        gap_m=100e-6,
    )
    res_dc = solve_transformer_core_py_fem(e22, 1.0e6, 48.0, include_eddy_currents=False)
    res_ac = solve_transformer_core_py_fem(e22, 1.0e6, 48.0, include_eddy_currents=True)
    assert "eddy-current AC" in res_ac.notes
    assert res_ac.l_m_fem_h > 0.0 and res_ac.l_lk_2d_fem_h is not None and res_ac.l_lk_2d_fem_h > 0.0
    # Eddy-current copper screening slightly reduces short-circuit leakage inductance vs magnetostatic
    assert res_ac.l_lk_2d_fem_h <= res_dc.l_lk_2d_fem_h * 1.05


def test_py_peec_spiral_termination_and_bem():
    sp = build_spiral_2l_20mm_benchmark().component
    peec_sp = extract_spiral_peec(sp, freqs_hz=[10.0, 5.0e6], nwinc=3, nhinc=2)
    assert len(peec_sp.freqs_hz) == 2
    assert 1.8e-6 < peec_sp.l_port0_h[-1] < 2.6e-6
    assert peec_sp.r_port0_ohm[-1] > peec_sp.r_port0_ohm[0] > 0.0

    # Octagonal spiral exercises non-parallel Gauss-Legendre mutual inductance path
    sp_oct = PlanarSpiralInductor(
        name="Oct2L",
        shape="octagonal",
        outer_diameter_m=16e-3,
        turns_per_layer=3,
        trace_width_m=0.5e-3,
        trace_spacing_m=0.3e-3,
        stackup=PCBStackup(num_layers=2, copper_oz=2.0, dielectric_thickness_m=1.0e-3),
    )
    peec_oct = extract_spiral_peec(sp_oct, freqs_hz=[2.0e6], nwinc=2, nhinc=1)
    assert peec_oct.l_port0_h[0] > 0.1e-6 and peec_oct.r_port0_ohm[0] > 0.0

    epc = build_epc9149_benchmark().component
    term = extract_termination_leakage_peec(epc, freq_hz=1.0e6)
    assert 1.5e-9 < term.l_term_total_h < 6.0e-9
    assert term.r_term_ac_ohm >= term.r_term_dc_ohm > 0.0

    cap_xfmr = extract_capacitance_bem(epc)
    assert cap_xfmr.cap_matrix_f.shape[0] >= 2
    assert cap_xfmr.mutual_cap_f(0, 1) > 10e-12

    cap_sp = extract_capacitance_bem(sp)
    assert cap_sp.cap_matrix_f.shape == (2, 2)
    assert cap_sp.mutual_cap_f(0, 1) > 0.1e-12


@pytest.mark.skipif(not all(find_xfemm_binaries()), reason="xfemm not installed")
def test_solver_parity_py_fem_vs_xfemm():
    bm = build_epc9149_benchmark()
    rx = solve_transformer_core_fem(bm.component, bm.freq_hz, bm.v_pri_v, waveform=bm.waveform)
    rp = solve_transformer_core_py_fem(bm.component, bm.freq_hz, bm.v_pri_v, waveform=bm.waveform)
    assert abs(rp.l_m_fem_h - rx.l_m_fem_h) / rx.l_m_fem_h < 0.05
    assert abs((rp.l_lk_2d_fem_h or 0.0) - (rx.l_lk_2d_fem_h or 0.0)) / (rx.l_lk_2d_fem_h or 1e-12) < 0.06
    assert abs(rp.b_avg_t - rx.b_avg_t) / rx.b_avg_t < 0.05
    assert abs(rp.k_crowd_loss - rx.k_crowd_loss) / rx.k_crowd_loss < 0.06
    assert abs(rp.p_core_fem_w - rx.p_core_fem_w) / rx.p_core_fem_w < 0.06


@pytest.mark.skipif(find_fasthenry() is None, reason="FastHenry not installed")
def test_solver_parity_py_peec_vs_fasthenry():
    sp = build_spiral_2l_20mm_benchmark().component
    fh_sp = run_fasthenry(generate_spiral_fasthenry_inp(sp, fmin_hz=5e6, fmax_hz=5e6, ndec=1.0, nwinc=3, nhinc=2))
    py_sp = extract_spiral_peec(sp, freqs_hz=[5e6], nwinc=3, nhinc=2)
    assert abs(py_sp.l_port0_h[0] - fh_sp.l_port0_h[0]) / fh_sp.l_port0_h[0] < 0.03
    assert abs(py_sp.r_port0_ohm[0] - fh_sp.r_port0_ohm[0]) / fh_sp.r_port0_ohm[0] < 0.03

    epc = build_epc9149_benchmark().component
    g = default_termination_geometry(epc)
    inp_1m = generate_termination_fasthenry_inp(epc, g, freq_hz=1e6).replace(
        "fmin=10 fmax=1e+06 ndec=0.25", "fmin=1e+06 fmax=1e+06 ndec=1"
    )
    fh_1m = run_fasthenry(inp_1m)
    py_1m = extract_termination_leakage_peec(epc, freq_hz=1e6)
    w = 2.0 * math.pi * 1e6
    z = fh_1m.z_matrices[0]
    sec_fac = 1.0 / epc.matrix_cells
    fh_ltot = (z[0, 0].imag / w) + (epc.turns_ratio ** 2) * sec_fac * (z[1, 1].imag / w)
    fh_rac = z[0, 0].real + (epc.turns_ratio ** 2) * sec_fac * z[1, 1].real
    assert abs(py_1m.l_term_total_h - fh_ltot) / fh_ltot < 0.02
    assert abs(py_1m.r_term_ac_ohm - fh_rac) / fh_rac < 0.02


def test_scorecard_pure_python_zero_binaries(monkeypatch):
    # Explicitly disable all native binary discovery to prove zero external binaries are used
    monkeypatch.setattr("planar_engine.benchmarks.scorecard.find_xfemm_binaries", lambda: (None, None))
    monkeypatch.setattr("planar_engine.benchmarks.scorecard.find_fasthenry", lambda: None)

    rows = run_scorecard(use_field_solvers=True, solver_backend="python")
    assert len(rows) >= 15
    row_map = {(r.benchmark_id, r.metric): r for r in rows}
    assert "pyFEM2D" in row_map[("epc9149", "P_core")].method
    assert "pyPEEC3D-term" in row_map[("epc9149", "L_lk")].method
    assert "pyPEEC3D-spiral" in row_map[("spiral2l_20mm_5mhz", "L_m / L")].method
    assert row_map[("epc9149", "P_total")].within_target
    assert row_map[("epc9174", "P_total")].within_target
    assert row_map[("spiral2l_20mm_5mhz", "L_m / L")].within_target
    assert row_map[("spiral2l_20mm_5mhz", "R_ac(f)")].within_target


def test_pareto_default_python_verification():
    cfg = ParetoSweepConfig(
        topology="spiral",
        freqs_mhz=[5.0],
        shapes=["rectangular"],
        od_mm_list=[20.0],
        layers_list=[2],
        turns_list=[4, 5],
        trace_width_mm_list=[0.6],
        copper_oz_list=[2.0],
        i_rms_a=1.0,
        verify_top_n=1,
    )
    res = run_pareto_sweep(cfg)
    assert res.pareto_front
    ver = res.pareto_front[0].verification
    assert ver is not None and "py-PEEC" in ver.notes


def test_pcm_zip_standalone_import_and_execution(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    zip_path = repo_root / "dist_pcm" / "planar_magnetics_pcm.zip"
    assert zip_path.is_file(), "Run scripts_build_pcm.py to build dist_pcm/planar_magnetics_pcm.zip"
    assert zip_path.stat().st_size < 2 * 1024 * 1024  # Compact pure-Python PCM zip

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert "metadata.json" in names
        assert "plugins/__init__.py" in names
        assert "plugins/planar_magnetics_plugin/bridge.py" in names
        assert "plugins/planar_mag/__init__.py" in names
        assert "plugins/planar_engine/solvers/py_fem_core.py" in names
        assert "plugins/planar_engine/solvers/py_peec.py" in names
        # Confirm zero native binaries inside the PCM zip
        for n in names:
            assert not n.lower().endswith((".so", ".dll", ".dylib", ".exe"))
        meta = json.loads(zf.read("metadata.json").decode("utf-8"))
        assert meta["type"] == "plugin"
        zf.extractall(tmp_path)

    # Run a clean subprocess with ONLY tmp_path on sys.path (isolated from repo!)
    code = (
        "import sys; "
        f"sys.path = [{str(tmp_path)!r}] + [p for p in sys.path if 'planar-engine' not in p and 'kicad-planar-magnetics' not in p]; "
        "from plugins.planar_magnetics_plugin.bridge import _run_direct; "
        "rep = _run_direct('analyze', {'topology': 'transformer', 'core': 'E22/6/16', 'material': '3F46', 'freq_mhz': 1.0}); "
        "em = _run_direct('verify_em', {'topology': 'transformer', 'core': 'E22/6/16', 'material': '3F46', 'freq_mhz': 1.0}); "
        "assert rep['report']['l_m_h'] > 0; "
        "assert em['backend'] == 'python'; "
        "assert em['fem_core']['num_triangles'] > 1000; "
        "assert em['termination']['l_term_total_nh'] > 0; "
        "assert em['c_iw_pf'] > 1.0; "
        "print('STANDALONE_PCM_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Standalone PCM test failed: {proc.stderr or proc.stdout}"
    assert "STANDALONE_PCM_OK" in proc.stdout
