"""Tests for published core materials, planar core geometries, and OpenMagnetics MAS importers."""

from pathlib import Path
import pytest

from planar_engine.models.materials import get_material, list_materials, load_mas_material
from planar_engine.models.cores import get_core, list_cores, load_mas_core_shape


def test_builtin_materials_available():
    mats = list_materials()
    for required in ["3F46", "3F36", "N49", "PC200", "FAIRRITE_61", "FAIRRITE_67", "ML91S", "AIR"]:
        assert required in mats
        m = get_material(required)
        assert m.mu_i >= 1.0
        if not m.is_air:
            assert len(m.steinmetz_bands) >= 1
            assert m.source != ""


def test_material_aliases_and_band_selection():
    m67 = get_material("Fair-Rite 67")
    assert m67.name == "FAIRRITE_67"
    band_3m = m67.select_band(3.0e6)
    band_8m = m67.select_band(8.0e6)
    assert band_3m is not None and band_8m is not None
    assert band_3m.f_max_hz < band_8m.f_max_hz


def test_builtin_cores_available():
    cores = list_cores()
    for required in ["E18/4/10", "E22/6/16", "E32/6/20", "E38/8/25", "E43/10/28", "ELP32/6/20", "EELP64", "EPC9149_CELL", "AIR"]:
        assert required in cores
        c = get_core(required)
        if not c.is_air:
            assert c.ae_m2 > 0 and c.le_m > 0 and c.ve_m3 > 0 and c.window_w_m > 0


def test_mas_ndjson_importers():
    mas_dir = Path(__file__).resolve().parents[1] / "references" / "mas"
    mat_file = mas_dir / "core_materials.ndjson"
    shape_file = mas_dir / "core_shapes.ndjson"
    if not (mat_file.exists() and shape_file.exists()):
        pytest.skip("MAS reference NDJSON files not present")

    m = load_mas_material(mat_file, "3F46")
    assert m.name == "3F46"
    assert m.mu_i > 500
    assert len(m.steinmetz_bands) >= 2

    s = load_mas_core_shape(shape_file, "E 32/6/20")
    assert s.ae_m2 == pytest.approx(130e-6, rel=0.10)
    assert s.window_w_m > 0.008
