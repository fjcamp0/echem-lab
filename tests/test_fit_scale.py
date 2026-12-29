"""Electrode area and analyte concentration as fit parameters, one scale factor at a time."""

from dataclasses import replace

import numpy as np
import pytest

from echemlab import config, engine, fit, surface
from echemlab.mechanism import from_chemistry
from echemlab.params import Chemistry, Electrode, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

PLANAR = Electrode(geometry="planar", area_mm2=7.07)
WAVE = Waveform(technique="CV", scan_rate_V_s=0.1)
TRUTH = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3)


def _sweeps(chem=TRUTH, electrode=PLANAR, rates=(0.05, 0.2)):
    """Noise-free synthetic CVs of a solution model."""
    out = []
    for v in rates:
        w = replace(WAVE, scan_rate_V_s=v)
        sim = engine.run(chem, electrode, w)
        out.append(fit.Sweep(f"{v} V/s", sim.potential, sim.current, w))
    return out


@pytest.mark.slow
def test_area_is_recovered_with_c_and_d_known():
    """The electroactive area, the classic use: C and D held, A fitted from 5.0 mm²."""
    out = fit.fit_sweeps(_sweeps(), TRUTH, replace(PLANAR, area_mm2=5.0), ["area_mm2"])
    assert out.success
    assert out.values["area_mm2"] == pytest.approx(7.07, rel=0.01)


@pytest.mark.slow
def test_concentration_is_recovered_with_a_and_d_known():
    """The analyte concentration from 0.6 mM back to 1 mM, area and D held."""
    out = fit.fit_sweeps(_sweeps(), replace(TRUTH, c_ox_mM=0.6), PLANAR, ["c_mM", "k0_cm_s"])
    assert out.values["c_mM"] == pytest.approx(1.0, rel=0.01)
    assert out.values["k0_cm_s"] == pytest.approx(2e-3, rel=0.03)


def test_concentration_scales_every_bulk_species_together():
    """With Ox and Red both in the bulk, S.c_mM is the first one's and keeps their ratio."""
    spec = from_chemistry(replace(TRUTH, c_ox_mM=2.0, c_red_mM=0.5))
    assert spec.get("S.c_mM") == 2.0
    half = spec.with_value("S.c_mM", 1.0)
    assert [s.c_mM for s in half.species] == [1.0, 0.25]


def test_area_with_concentration_is_refused_other_pairs_are_left_to_the_fit():
    """A and C are pure scale factors of a first-order mechanism: refused together. A or C
    with D can be identifiable (radial diffusion, known k0, second order), so it is left to
    the fit's own correlation diagnostics."""
    with pytest.raises(ValueError, match="A·C"):
        fit.fit_sweeps(_sweeps(), TRUTH, PLANAR, ["c_mM", "area_mm2"])
    spec = from_chemistry(TRUTH)
    fit.check_scale_keys(spec, ["E.area_mm2", "D.all"])
    fit.check_scale_keys(spec, ["S.c_mM", "D.all", "ET1.k0"])
    fit.check_scale_keys(spec, ["D.Ox", "D.Red", "ET1.k0"])


@pytest.mark.slow
def test_area_and_d_with_k0_known_are_both_recovered():
    """Known k0 makes D shape the wave (k0/√D), so area and D come back together."""
    sweeps = _sweeps(rates=(0.02, 0.2, 2.0))
    start = replace(TRUTH, D_ox_cm2_s=5e-6, D_red_cm2_s=5e-6)
    out = fit.fit_sweeps(sweeps, start, replace(PLANAR, area_mm2=5.0), ["area_mm2", "D_cm2_s"])
    assert out.values["area_mm2"] == pytest.approx(7.07, rel=0.03)


@pytest.mark.slow
def test_area_through_ru_and_from_a_disc_radius():
    """The area reaches the R_u-coupled fit too; a planar disc given by its radius has its
    area fitted (the radius no longer overrides it)."""
    truth = replace(TRUTH, Ru_ohm=200.0)
    sweeps = _sweeps(truth, rates=(0.1, 1.0))
    disc = Electrode(geometry="planar", disc_radius_mm=1.2)  # 4.52 mm²
    out = fit.fit_sweeps(sweeps, truth, disc, ["area_mm2"])
    assert out.values["area_mm2"] == pytest.approx(7.07, rel=0.02)


def test_concentration_when_the_first_species_is_absent():
    """Red present, Ox absent: S.c_mM is Red's concentration."""
    spec = from_chemistry(replace(TRUTH, c_ox_mM=0.0, c_red_mM=0.8))
    assert spec.get("S.c_mM") == 0.8
    assert [s.c_mM for s in spec.with_value("S.c_mM", 0.4).species] == [0.0, 0.4]


def test_surface_area_with_gamma_known_and_the_a_gamma_guard():
    """On a surface, A fitted with Γ held; A and Γ together are refused."""
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.15),), Gamma_mol_cm2=2e-10)
    sweeps = []
    for v in (0.05, 0.5):
        w = Waveform("CV", E_start=-0.2, E_vertex=0.6, scan_rate_V_s=v)
        sim = surface.simulate(truth, 7.07e-6, w)
        sweeps.append(fit.Sweep(f"{v}", sim.potential, sim.current, w))
    out = fit.fit_sweeps(sweeps, truth, replace(PLANAR, area_mm2=4.0), ["E.area_mm2"])
    assert out.values["E.area_mm2"] == pytest.approx(7.07, rel=0.01)
    with pytest.raises(ValueError, match="A·Γ"):
        fit.fit_sweeps(sweeps, truth, PLANAR, ["E.area_mm2", "S.Gamma"])
    with pytest.raises(ValueError, match="cannot fit"):
        fit.fit_sweeps(sweeps, truth, PLANAR, ["S.c_mM"])  # no concentration on a surface


def test_area_of_a_non_planar_electrode_is_refused():
    """A sphere of given radius has its area fixed by the radius."""
    disc = Electrode(geometry="sphere", radius_um=10.0)
    with pytest.raises(ValueError, match="planar electrode only"):
        fit.fit_sweeps(_sweeps(rates=(0.1,)), TRUTH, disc, ["area_mm2"])


def test_area_limits_check_the_start_against_the_electrode():
    """Search limits on the area are checked against the electrode's own area."""
    assert fit.check_limits(TRUTH, ["area_mm2"], {"area_mm2": (1.0, 10.0)}, PLANAR) == {
        "E.area_mm2": (1.0, 10.0)
    }
    with pytest.raises(ValueError, match="outside its limits"):
        fit.check_limits(TRUTH, ["area_mm2"], {"area_mm2": (8.0, 10.0)}, PLANAR)


def test_fit_yaml_accepts_the_area_of_a_mechanism():
    """A folder fit (fit.yaml) may name E.area_mm2 for a general mechanism."""
    spec = from_chemistry(TRUTH)
    cfg = config.FitConfig(chemistry=spec, electrode=PLANAR, waveform=WAVE,
                           fit=["E.area_mm2", "Cdl_uF"])  # fmt: skip
    back = config.from_yaml(config.to_yaml(cfg))
    assert back.fit == ["E.area_mm2", "Cdl_uF"]
    assert np.isfinite(spec.get("S.c_mM"))
