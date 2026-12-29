"""The native core as the default engine (Numerics.engine "auto").

What is pinned here:

- "auto" is the default of Numerics and resolves on structure (engine.resolve_engine): the
  native core for every solution model, second-order steps included;
  "native" is returned as given. "softpotato" is retired: refused by validate(), read as
  "auto" from a saved file.
- engine.native_refusal no longer refuses radial geometry (the core runs it).
- The closed forms at a sphere and a cylinder hold through
  engine.run at its defaults, not only through solution.simulate: Compton 2014 eq. 4.71,
  Carslaw–Jaeger for the cylinder, the Duhamel form of a reversible LSV, and EC′ by
  Danckwerts' transform, each to the core's default 5e-5.
- engine.run records the engine asked for and the one that ran (metadata["engine_choice"]);
  manifests record both (numerics.engine, numerics.engine_requested).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from test_core_radial import DEFAULT_TOL, EQUAL, STEP, D, F, _cottrell, _duhamel_lsv, _sphere
from test_mixed_cpe import MODEL as MIXED

from echemlab import config, engine, fit, provenance
from echemlab.mechanism import ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Chemistry, Electrode, Numerics, Waveform, numerics_record

CV = Waveform(technique="CV")
PLANAR = Electrode()
# A + e⁻ ⇌ B, 2B → P (dimerization, second order): native by default
DIMER = MechanismSpec(
    "dimer",
    (SpeciesSpec("Ox", 1e-5, 1.0), SpeciesSpec("Red", 1e-5), SpeciesSpec("P", 1e-5)),
    (ElectronTransfer("Ox", "Red", 0.0, k0_cm_s=1e-2),),
    (ChemicalStep("dimerization", ("Red",), ("P",), 1e3),),
)


# ------------------------------------------------------------------ resolve_engine
def test_auto_is_the_default_and_resolves_to_native_where_the_core_runs():
    """Numerics() asks for "auto"; a simple model, a builder mechanism, a radial electrode
    and a programme all resolve to native; a model with no structure yet (None) too."""
    assert Numerics().engine == "auto"
    assert Numerics().refined().engine == "auto"  # the convergence check resolves alike
    for model in (Chemistry(), Chemistry(mechanism="EC'", Ru_ohm=50.0), None):
        assert engine.resolve_engine(model, Numerics()) == "native"


def test_auto_resolves_to_native_for_second_order_steps():
    """A second-order step resolves to native; "native"
    forced is kept (and "softpotato" once was)."""
    assert engine.resolve_engine(DIMER, Numerics()) == "native"
    assert engine.resolve_engine(DIMER, Numerics(engine="native")) == "native"
    assert engine.resolve_engine(Chemistry(), Numerics(engine="native")) == "native"


def test_rows_numerics_resolves_auto():
    """engine.rows_numerics (what fits, batch and fit.yaml headers report) resolves "auto"."""
    assert engine.rows_numerics(Chemistry(), Numerics()).engine == "native"
    assert engine.rows_numerics(DIMER, Numerics()).engine == "native"
    assert engine.rows_numerics(DIMER, Numerics(engine="native")).engine == "native"


def test_an_unknown_engine_is_still_refused():
    """ENGINES has "auto" and lacks "softpotato" (refused as retired);
    anything else still fails validate()."""
    with pytest.raises(ValueError, match="auto, native"):
        Numerics(engine="fast").validate()
    with pytest.raises(ValueError, match="retired in echem-lab 2.0"):
        Numerics(engine="softpotato").validate()


@pytest.mark.parametrize("geometry", ["sphere", "hemisphere", "cylinder"])
def test_native_refusal_no_longer_refuses_radial(geometry):
    """There is no radial refusal (the core runs sphere, hemisphere and cylinder)."""
    el = Electrode(geometry=geometry, radius_um=5.0)
    assert engine.native_refusal(Chemistry(), el, CV) is None
    assert engine.native_refusal(None, el, CV) is None
    assert engine.native_refusal(DIMER, el, CV) is None  # second order runs too


# ------------------------------------------------------------------ B rows via engine.run
def _ca_error_run(geometry, r_um, chem=EQUAL, k=0.0):
    """Max relative error of engine.run's default CA current against the closed form."""
    res = engine.run(chem, _sphere(r_um, geometry), STEP)
    assert res.metadata["engine_choice"] == {"requested": "auto", "ran": "native"}
    keep = res.time >= 0.01 - 1e-12
    exact = _cottrell(geometry, r_um * 1e-6, res.time[keep], k)
    return float(np.max(np.abs(-res.current[keep] - exact) / exact))


@pytest.mark.parametrize("geometry, r_um", [("sphere", 10.0), ("sphere", 1.0),
                                            ("hemisphere", 10.0), ("cylinder", 10.0)])  # fmt: skip
def test_b_rows_cottrell_through_engine_run(geometry, r_um):
    """The sphere, hemisphere and cylinder Cottrell checks through engine.run's defaults: eq. 4.71
    (sphere, hemisphere) and Carslaw–Jaeger (cylinder), t ∈ [0.01, 1] s, ≤ 5e-5
    (solution.simulate's rows read 7.7e-6 to 1.6e-5; the same core, so the same figures)."""
    assert _ca_error_run(geometry, r_um) <= DEFAULT_TOL


def test_b6_ec_prime_through_engine_run():
    """B6, through engine.run: EC′ (k = 1e4 s⁻¹) step at a 10 µm sphere against the
    Danckwerts transform of eq. 4.71, ≤ 5e-5."""
    chem = Chemistry(mechanism="EC'", k_chem_s=1e4, D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5)
    assert _ca_error_run("sphere", 10.0, chem, k=1e4) <= DEFAULT_TOL


def test_b5_reversible_lsv_through_engine_run():
    """B5, through engine.run: a reversible LSV at a 10 µm sphere (0.1 V/s), sampled, against
    the exact Duhamel form, ≤ 5e-5 of i_max."""
    wave = Waveform("LSV", E_start=0.3, E_vertex=-0.3, scan_rate_V_s=0.1)
    el = _sphere(10.0)
    res = engine.run(EQUAL, el, wave, average=False)
    assert res.metadata["engine_choice"]["ran"] == "native"
    idx = np.arange(1, len(res.time), 7)
    exact = np.array([F * el.area_m2 * _duhamel_lsv(wave, 10e-6, res.time[k]) for k in idx])
    assert np.max(np.abs(-res.current[idx] - exact)) / np.max(exact) <= DEFAULT_TOL


def test_planar_cottrell_through_engine_run_default():
    """The planar default (was Soft Potato): Cottrell, nFAc√(D/πt), t ∈ [0.01, 1] s, ≤ 5e-5."""
    res = engine.run(EQUAL, PLANAR, STEP)
    assert res.metadata["engine_choice"] == {"requested": "auto", "ran": "native"}
    keep = res.time >= 0.01 - 1e-12
    exact = F * PLANAR.area_m2 * 1.0 * np.sqrt(D / (math.pi * res.time[keep]))
    assert np.max(np.abs(-res.current[keep] - exact) / exact) <= DEFAULT_TOL


# ------------------------------------------------------------------ records
def test_engine_choice_records_soft_potato_when_asked_or_resolved():
    """A second-order "auto" run records "auto" and native; a forced Soft Potato
    run (once recorded as asked and run) is refused as retired."""
    lsv = Waveform("LSV", E_start=0.3, E_vertex=-0.3, scan_rate_V_s=0.1)
    with pytest.raises(ValueError, match="retired"):
        engine.run(Chemistry(), PLANAR, lsv, numerics=Numerics(engine="softpotato"))
    dimer = engine.run(DIMER, PLANAR, lsv)
    assert dimer.metadata["engine_choice"] == {"requested": "auto", "ran": "native"}


def test_manifest_records_requested_and_resolved_engine():
    """A manifest's numerics record the engine that ran and the one asked for."""
    man = provenance.manifest(Chemistry(), PLANAR, CV, kind="simulation", numerics=Numerics())
    assert man["numerics"]["engine"] == "native"
    assert man["numerics"]["engine_requested"] == "auto"
    assert man["solver"].startswith("echemlab.solution")
    man = provenance.manifest(DIMER, PLANAR, CV, kind="simulation", numerics=Numerics())
    assert man["numerics"]["engine"] == "native"
    assert man["numerics"]["engine_requested"] == "auto"
    assert "engine_requested" not in numerics_record(Numerics(engine="native"))


def test_native_accuracy_warning_applies_to_auto():
    """The interim fast-step warning (native, R_u = 0) fires under "auto", since the
    default runs native (it did not when Soft Potato was forced)."""
    fast = Chemistry(mechanism="EC", k_chem_s=1e6)
    assert engine.native_accuracy_warning(fast, Numerics()) is not None


def test_fit_yaml_without_engine_reads_as_auto():
    """A fit.yaml with no numerics.engine reads as "auto"; one that names an engine
    keeps it, but the retired "softpotato" reads as "auto"; the header names the
    solver that runs (native for "auto" here)."""
    cfg = config.FitConfig(chemistry=Chemistry(), electrode=PLANAR, waveform=CV, fit=["k0_cm_s"])
    text = config.to_yaml(cfg)
    assert "  engine: auto\n" in text and "native solver" in text
    assert config.from_yaml(text.replace("  engine: auto\n", "")).numerics.engine == "auto"
    forced = text.replace("  engine: auto\n", "  engine: softpotato\n")
    assert config.from_yaml(forced).numerics.engine == "auto"


def test_a_mixed_fit_yaml_may_say_auto_but_not_soft_potato():
    """A mixed file's engine: native, or "auto" (resolves to native), loads; the
    retired softpotato reads as "auto" like any file's. The writer
    keeps "auto" when the config asks for it (the default Numerics), and writes
    native for any other value, so the app's files (native) and the stored examples
    round-trip unchanged."""
    cfg = config.FitConfig(chemistry=MIXED, electrode=PLANAR, waveform=CV, fit=["ads.ET1.E0"])
    text = config.to_yaml(cfg)
    assert "  engine: auto\n" in text
    auto = config.from_yaml(text)
    assert auto.numerics.engine == "auto" and config.to_yaml(auto) == text
    pinned = config.to_yaml(replace(cfg, numerics=Numerics(engine="native")))
    assert pinned == text.replace("  engine: auto\n", "  engine: native\n")
    text = pinned
    assert engine.rows_numerics(auto.chemistry, auto.numerics).engine == "native"
    soft = config.from_yaml(text.replace("  engine: native\n", "  engine: softpotato\n"))
    assert soft.numerics.engine == "auto"


def test_native_model_cards_name_the_electrode_geometry():
    """Radial runs reach the native core by default, so the native model
    card (manifest and fit card) names the electrode's geometry, not "planar" always."""
    sphere = Electrode(geometry="sphere", radius_um=5.0)
    man = provenance.manifest(Chemistry(), sphere, CV, kind="simulation", numerics=Numerics())
    assert "species in solution, sphere" in man["model"]["regime"]
    assert "planar" not in man["model"]["regime"]
    assert "cylinder" in fit._card(Chemistry(), Numerics(), None, "cylinder")["regime"]
    ohmic = fit._ohmic_card(Chemistry(Ru_ohm=100.0), [], Numerics(), None, "hemisphere")
    assert "hemisphere" in ohmic["regime"]
    assert "planar" in fit._card(Chemistry(), Numerics())["regime"]  # the default as before


def test_a_programme_manifest_records_native_whatever_the_engine_asked():
    """A staircase or pulse of a solution model runs on the native
    core whatever numerics.engine (engine.run's programme branch), and the manifest says so;
    the run's own record agrees (Soft Potato was once asked; now "auto")."""
    from test_pulse_techniques import dpv as _dpv

    dpv = _dpv(step=0.1)
    man = provenance.manifest(Chemistry(), PLANAR, dpv, kind="simulation", numerics=Numerics())
    assert man["numerics"]["engine"] == "native"
    assert man["numerics"]["engine_requested"] == "auto"
    run = engine.run(Chemistry(), PLANAR, dpv)
    assert run.metadata["engine_choice"] == {"requested": "auto", "ran": "native"}


def test_the_app_reads_a_file_engine_as_a_radio_choice():
    """sidebar.engine_from_file maps numerics.engine to the Engine radio:
    absent → Automatic, native → Automatic (no native choice), softpotato → Automatic
    (retired); a mechanism-only file names none; an
    unknown engine is an error."""
    from app_parts.sidebar import ENGINE_LABELS, engine_from_file

    assert set(ENGINE_LABELS) == {"auto"}
    assert engine_from_file("fit: [k0_cm_s]\n") == "auto"
    assert engine_from_file("numerics:\n  engine: native\n") == "auto"
    assert engine_from_file("numerics:\n  engine: auto\n") == "auto"
    assert engine_from_file("numerics:\n  engine: softpotato\n") == "auto"
    assert engine_from_file("chemistry:\n  mechanism: E\n") is None
    with pytest.raises(ValueError, match="engine must be one of"):
        engine_from_file("numerics:\n  engine: bogus\n")
