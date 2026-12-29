"""Chemical-sense warnings of square schemes (echemlab.sense), never refusals.

One test per warning (pKa given and deduced, protonation k_f, implied k_b, E⁰ window, pH),
on the solution mechanism and on the surface square; the thresholds' edges; the shipped
square template, the app's square placeholders and every literature case raise none; the
API returns the warnings as Model.notes and in a run's metadata, and still runs.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
from _drafts import blank

from app_parts.sidebar import law_placeholders
from echemlab import api, literature, sense
from echemlab.mechanism import TEMPLATES, ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.mixed import MixedModel
from echemlab.surface import SurfaceCouple, SurfaceModel, SurfaceSquare, square_E0_H

SQUARE_TEMPLATE = "Square scheme (1e⁻/1H⁺)"


def _square(E0=0.0, E0_H=0.2, pKa_ox=5.0, k=1e10, pH=7.0, pKa_red=None, reference=None):
    """A filled-in 1e⁻/1H⁺ solution square; pKa of HRed deduced from the cycle by default."""
    D = 1e-5
    return MechanismSpec(
        name="sq",
        species=(
            SpeciesSpec("Ox", D, 1.0),
            SpeciesSpec("Red", D),
            SpeciesSpec("HOx", D),
            SpeciesSpec("HRed", D),
        ),  # fmt: skip
        transfers=(ElectronTransfer("Ox", "Red", E0), ElectronTransfer("HOx", "HRed", E0_H)),
        chemistry=(
            ChemicalStep("protonation", ("Ox",), ("HOx",), k, pKa=pKa_ox),
            ChemicalStep("protonation", ("Red",), ("HRed",), k, pKa=pKa_red),
        ),
        pH=pH,
        reference=reference,
    )


def _surface(pH=7.0, pKa_ox=5.0, pKa_red=9.0, kH=1e10, E0=0.1, T_K=298.15, reference=None):
    """A kinetic surface square with the app's placeholders, values overridable."""
    sq = SurfaceSquare(pH=pH, pKa_ox=pKa_ox, pKa_red=pKa_red, ks_s=10.0, kH_ox=kH, kH_red=kH)
    return SurfaceModel(couples=(SurfaceCouple(E0=E0, ks_s=10.0),), square=sq, T_K=T_K,
                        reference=reference)  # fmt: skip


def _reversible(pH=7.0):
    """A reversible surface square (all at equilibrium): the quickest run for API tests."""
    return SurfaceModel(couples=(SurfaceCouple(E0=0.1),), square=SurfaceSquare(pH=pH))


def _only(notes, fragment):
    """The one note containing `fragment` (and that there is exactly one)."""
    hits = [n for n in notes if fragment in n]
    assert len(hits) == 1, notes
    return hits[0]


# --------------------------------------------------------------- nothing on sensible input
def test_sensible_squares_raise_nothing():
    """A square with values inside every threshold raises no warning."""
    assert sense.notes(_square()) == []
    assert sense.notes(_surface()) == []
    assert _square().validate() is None


def test_shipped_square_template_raises_nothing():
    """The templates, as shipped and as empty drafts (NaN values to fill in), raise nothing:
    NaN is never warned."""
    assert sense.notes(TEMPLATES[SQUARE_TEMPLATE]()) == []
    assert sense.notes(blank(TEMPLATES[SQUARE_TEMPLATE]())) == []
    for make in TEMPLATES.values():
        assert sense.notes(make()) == []
        assert sense.notes(blank(make())) == []


@pytest.mark.parametrize("ks", [math.inf, 10.0])
def test_app_square_placeholders_raise_nothing(ks):
    """The sidebar's and mixed form's square placeholders (reversible and kinetic)."""
    model = law_placeholders(SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=ks),)), "square")
    model.validate()
    assert sense.notes(model) == []


def test_literature_cases_raise_nothing():
    """Every shipped literature case is chemically sensible."""
    for key, case in literature.cases().items():
        assert sense.notes(case.model) == [], key


# --------------------------------------------------------------------- pKa (given, deduced)
def test_given_pka_outside_water_range():
    """A given pKa beyond −2…16 is named with the range and its source."""
    note = _only(sense.notes(_square(pKa_ox=18.0, E0_H=0.8)), "C1")
    assert "pKa 18" in note and "-2…16" in note and "levelling" in note
    assert "deduced" not in note


def test_deduced_pka_shows_value_and_cycle():
    """A pKa deduced from the cycle is shown with the relation that produced it."""
    spec = _square(E0=0.0, E0_H=1.0, pKa_ox=5.0)  # pKa_red = 5 + 1.0/0.05916 ≈ 21.9
    deduced = spec.cycle_pKa(1)
    assert deduced == pytest.approx(5.0 + 1.0 / 0.059159, abs=1e-3)
    note = _only(sense.notes(spec), "C2")
    assert f"pKa {deduced:.3g}" in note and sense.CYCLE_RELATION in note


@pytest.mark.parametrize("pKa, warned", [(-2.0, False), (16.0, False), (-2.01, True),
                                         (16.01, True)])  # fmt: skip
def test_pka_edges(pKa, warned):
    """The range's ends are inside."""
    notes = sense.notes(_surface(pKa_ox=pKa, pKa_red=max(pKa, 9.0)))
    assert any("pKa Ox" in n for n in notes) is warned


def test_surface_pka_outside_range():
    """The surface square's pKa are checked too."""
    note = _only(sense.notes(_surface(pKa_red=20.0, E0=-0.3)), "pKa Red")
    assert "pKa 20" in note


# ---------------------------------------------------------------------------- rates
def test_protonation_above_diffusion_limit():
    """k_f above 1e11 M⁻¹ s⁻¹ names the limit and Eigen / Bard."""
    note = _only(sense.notes(_square(k=1e12)), "C1")
    assert "diffusion limit" in note and "1e+11" in note and "Eigen" in note
    assert sense.notes(_square(k=sense.K_PROTONATION_MAX)) == []


def test_fast_protonation_rate_is_not_checked():
    """A step marked fast runs as an equilibrium: its k plays no part, so no warning."""
    spec = _square(k=1e13)
    fast = replace(spec, chemistry=tuple(replace(c, fast=True) for c in spec.chemistry))
    assert not any("protonation k" in n for n in sense.notes(fast))


def test_implied_deprotonation_above_kT_h():
    """k_b = k_f·10^(−pKa) above k_B·T/h is named, with Bard §3.1.3."""
    assert sense.k_first_order_max() == pytest.approx(6.21e12, rel=1e-3)
    # k_f at the limit, pKa −2 (inside the range): k_b = 10^13 > 6.2e12
    note = _only(sense.notes(_surface(kH=1e11, pKa_ox=-2.0, E0=0.0)), "deprotonation")
    assert "kH_ox" in note and "k_B·T/h" in note and "3.1.14" in note


def test_surface_protonation_above_limit_and_infinite_is_equilibrium():
    """A finite kH above the limit warns; +inf (the reversible square) does not."""
    _only(sense.notes(_surface(kH=1e13)), "kH_red: protonation")
    rev = SurfaceModel(couples=(SurfaceCouple(E0=0.1),), square=SurfaceSquare())
    assert sense.notes(rev) == []


# ---------------------------------------------------------------------------- E⁰ window
def test_e0_far_outside_window():
    """An E⁰ beyond the window ± margin warns, states the window and says indicative."""
    note = _only(sense.notes(_square(E0=3.0, E0_H=3.2)), "ET1")
    assert "indicative" in note and "Zoski" in note and "reference not declared" in note
    lo, hi, _ = sense._window_she(None, None)
    assert (lo, hi) == pytest.approx((-2.4 + 0.241, 2.1 + 0.241))


def test_e0_window_follows_declared_reference():
    """Against SCE the window is the figure's, unshifted."""
    assert sense.notes(_square(E0=2.05, E0_H=2.05, reference="SCE")) == []
    _only(sense.notes(_square(E0=2.2, E0_H=2.2, pKa_ox=5.0, reference="SCE")), "ET1")


def test_deduced_surface_e0_h_shows_cycle():
    """The surface square's E⁰′ of HOx/HRed, fixed by the cycle, is checked and explained."""
    model = _surface(pKa_ox=-2.0, pKa_red=16.0, E0=1.4)  # E0_H = 1.4 + 18·0.0592 ≈ 2.47 V
    note = _only(sense.notes(model), "HOx/HRed")
    assert f"{square_E0_H(model):+.3g}" in note and sense.CYCLE_RELATION in note


# ---------------------------------------------------------------------------- pH
@pytest.mark.parametrize("pH, warned", [(0.0, False), (14.0, False), (-0.5, True), (15.0, True)])
def test_ph_outside_0_14(pH, warned):
    """The run's pH, solution or surface, outside 0–14."""
    assert any("pH" in n and "0–14" in n for n in sense.notes(_square(pH=pH))) is warned
    assert any("0–14" in n for n in sense.notes(_surface(pH=pH))) is warned


def test_mechanism_without_ph_is_not_checked():
    """No pH-dependent step: nothing says the solvent is water; nothing to check."""
    spec = TEMPLATES["ECE"]()
    spec = replace(spec, transfers=tuple(replace(t, E0=5.0) for t in spec.transfers))
    assert sense.notes(spec) == []


def test_mixed_model_checks_its_square():
    """A mixed model's layer square is checked."""
    sol = MechanismSpec("s", (SpeciesSpec("A", 1e-5, 1.0), SpeciesSpec("B", 1e-5)),
                        (ElectronTransfer("A", "B", 0.0),))  # fmt: skip
    mixed = MixedModel(solution=sol, surface=_surface(pH=16.0))
    _only(sense.notes(mixed), "0–14")


# ---------------------------------------------------------------------------- API
def test_api_notes_never_refuse():
    """Model.notes lists the warnings; simulate still runs and returns them as metadata."""
    model = api.Model.from_object(_reversible(pH=15.0))
    assert len(model.notes) == 1 and "0–14" in model.notes[0]
    wave = api.Waveform(technique="CV", E_start=-0.4, E_vertex=0.6, scan_rate_V_s=0.1)
    res = api.simulate(model, wave, api.Electrode())
    assert res.metadata["sense_notes"] == list(model.notes)
    ok = api.simulate(api.Model.from_object(_reversible()), wave, api.Electrode())
    assert "sense_notes" not in ok.metadata


def test_api_notes_at_the_run_ph():
    """simulate's pH argument is the one checked."""
    model = api.Model.from_object(_reversible())
    assert model.notes == ()
    wave = api.Waveform(technique="CV", E_start=-0.4, E_vertex=0.6, scan_rate_V_s=0.1)
    res = api.simulate(model, wave, api.Electrode(), pH=-1.0)
    assert any("pH -1" in n for n in res.metadata["sense_notes"])


# ------------------------------------------------------------- Edge cases and regressions
@pytest.mark.parametrize("T_K", [None, -10.0, math.nan, math.inf, 0.0])
def test_bad_temperature_never_raises_nor_warns_nan(T_K):
    """A surface square with a temperature validate() refuses still gets its notes, at
    25 °C, and no 'E⁰ +nan' note."""
    model = replace(_surface(), T_K=T_K)
    notes = sense.notes(model)
    assert notes == [] and not any("nan" in n or "inf" in n for n in notes)
    assert sense.notes(replace(_surface(pH=15.0), T_K=T_K))  # the other checks still run


def test_malformed_models_never_raise():
    """Half-built entries are skipped, the rest still checked."""
    spec = _square(pH=15.0)
    assert sense.notes(replace(spec, transfers=(None, *spec.transfers)))
    assert sense.notes(replace(spec, chemistry=(None, *spec.chemistry)))
    bad = replace(spec.chemistry[0], reactants=(None,))
    notes = sense.notes(replace(spec, chemistry=(bad, spec.chemistry[1])))
    assert any("pH 15" in n for n in notes)
    assert sense.notes(object()) == [] and sense.notes(None) == []


def test_transfer_and_gate_pka_are_checked():
    """A transfer's validity bounds and a gating step's pKa are pKa too."""
    spec = _square()
    t = replace(spec.transfers[0], pKa_ox=-5.0, pKa_red=25.0)
    notes = sense.notes(replace(spec, transfers=(t, spec.transfers[1])))
    assert any("ET1" in n and "pKa Ox" in n for n in notes)
    assert any("ET1" in n and "pKa Red" in n for n in notes)
    gate = ChemicalStep("first_order", ("Red",), (), 1.0, pKa=25.0)
    notes = sense.notes(replace(spec, chemistry=(*spec.chemistry, gate)))
    _only(notes, "C3 (gate)")


def test_text_mode_checks_surface_and_mixed_squares():
    """The text form's surface and mixed paths call the check (source inspection: the
    Streamlit page is not run here)."""
    import inspect

    from app_parts import text_mode

    src = inspect.getsource(text_mode._checked)
    assert src.count("sense_notes(") >= 3


def test_rhe_window_at_the_model_temperature():
    """RHE converts the window at the model's own temperature."""
    hot = _surface(pH=14.0, E0=3.25, pKa_ox=5.0, pKa_red=5.0, T_K=350.0, reference="RHE")
    lo, hi, _ = sense._window_she("RHE", 14.0, 350.0)
    assert hi == pytest.approx(2.1 + 0.241 + 0.0694 * 14, abs=2e-3)  # ln10·R·350/F = 69.4 mV
    assert not any("Ox/Red" in n for n in sense.notes(hot))


def test_api_keeps_deduced_pka_provenance():
    """The API's run notes say a pKa was deduced, also after the pH is applied."""
    spec = _square(E0=0.0, E0_H=1.0, pKa_ox=5.0)  # fast steps: the quickest solution run
    spec = replace(spec, chemistry=tuple(replace(c, fast=True) for c in spec.chemistry))
    model = api.Model.from_object(spec)
    assert any("deduced" in n for n in model.notes)
    wave = api.Waveform(technique="CV", E_start=0.6, E_vertex=-0.4, scan_rate_V_s=1.0)
    res = api.simulate(model, wave, api.Electrode(), pH=6.0)
    assert any("deduced" in n for n in res.metadata["sense_notes"])
