"""Interim accuracy warning of the native engine for fast homogeneous steps at R_u = 0.

engine.native_accuracy_warning marks the region where the native core (Radau, Normal) errs
by more than 1e-4 of i_p with no error raised. Narrowed to what the C_dl = 0
root-path step cap does not cover: behind R_u > 0 the cap fixes it (≤ 3e-7 of i_p up to
1 MΩ, k 1e6; small C_dl ≤ 8e-6), so only R_u = 0 is left (k 1e6 reads
2.9e-4). Each measured case is checked on its side of the
boundary. Only the predicate is tested: no run.
"""

import math

import numpy as np
import pytest

from echemlab import engine, fit
from echemlab.mechanism import ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Chemistry, Electrode, Numerics, Waveform

NATIVE = Numerics(engine="native")
STRICT = Numerics(rtol=1e-10, mesh_refine=2.0, engine="native")
FAST = Numerics(rtol=1e-6, engine="native")

# (R_u Ω, k s⁻¹, error / i_p at Normal, C_dl = 0) from a scan and the cap's
# robustness sweep.
PAST = [(0.0, 1e6, 2.9e-4)]  # > 1e-4: must warn
WITHIN = [  # ≤ 2e-5: must not warn (behind R_u: with the step cap)
    (0.0, 1e4, 1.6e-5),
    (1.0, 1e6, 5.0e-9),
    (10.0, 1e6, 1.0e-9),
    (100.0, 1e6, 9.1e-8),  # was 9.0e-3 before the cap
    (1e3, 1e4, 1.5e-9),  # was 3.2e-3
    (1e4, 1e6, 9.1e-8),
    (1e6, 1e6, 3.0e-7),
]


def _ecprime(k: float, ru: float) -> Chemistry:
    """The scan's case: EC′, BV k0 0.01 cm/s, D 1e-5, 1 mM."""
    return Chemistry(D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5, kinetics="butler_volmer",
                     mechanism="EC'", k_chem_s=k, Ru_ohm=ru)  # fmt: skip


@pytest.mark.parametrize("ru,k,err", PAST)
def test_every_measured_case_past_1e4_of_ip_warns(ru, k, err):
    """Each measured case above 1e-4 of i_p lies inside the warned region."""
    text = engine.native_accuracy_warning(_ecprime(k, ru), NATIVE)
    # the remedy is the Strict preset (once also the Soft Potato engine, since retired)
    assert text and "Soft Potato" not in text and "Strict" in text and "R_u = 0" in text


@pytest.mark.parametrize("ru,k,err", WITHIN)
def test_measured_cases_within_tolerance_do_not_warn(ru, k, err):
    """The cases measured at or below 2e-5 of i_p are left alone, behind R_u at any k."""
    assert engine.native_accuracy_warning(_ecprime(k, ru), NATIVE) is None


def test_the_conservative_side_warns_where_the_table_is_close():
    """No R_u at 1e5 (read 1.6e-5, 1e6 past) is warned on purpose."""
    assert engine.native_accuracy_warning(_ecprime(1e5, 0.0), NATIVE)


def test_threshold_moves_with_the_preset_and_is_off_behind_r_u():
    """1e5 at R_u = 0; Fast one decade lower per decade of rtol; Strict 2e6 (1e6 read
    1.1e-5); infinite behind any R_u > 0 (the root path's step cap)."""
    th = engine.fast_step_threshold_s
    assert th(0, 1e-8) == 1e5 and th(0, 1e-6) == pytest.approx(1e3) and th(0, 1e-10) == 2e6
    for ru in (1e-3, 1.0, 100.0, 1e3, 1e6):
        assert th(ru, 1e-8) == math.inf and th(ru, 1e-6) == math.inf
    assert engine.native_accuracy_warning(_ecprime(1e6, 0.0), STRICT) is None
    assert engine.native_accuracy_warning(_ecprime(2e6, 0.0), STRICT)
    assert engine.native_accuracy_warning(_ecprime(1e3, 0.0), FAST)
    assert engine.native_accuracy_warning(_ecprime(1e6, 1e3), FAST) is None


def test_the_double_layer_neither_clears_nor_triggers_it():
    """At R_u = 0 C_dl is not integrated, so no C_dl clears it; behind R_u no C_dl brings
    it back (1 pF-100 nF read ≤ 8e-6; C_dl = 0 is capped). Any input type is accepted."""
    for cdl in (0.0, 1e-12, 1e-6, np.float32(1e-8), (1e-6, 0.9)):
        assert engine.native_accuracy_warning(_ecprime(1e6, 0.0), NATIVE, Cdl_F=cdl)
        assert engine.native_accuracy_warning(_ecprime(1e6, 1e3), NATIVE, Cdl_F=cdl) is None


def test_soft_potato_and_slow_or_no_chemistry_never_warn():
    """E (no step) and a slow step never (nor Soft Potato runs, when that engine existed)."""
    e_only = Chemistry(mechanism="E")
    assert engine.native_accuracy_warning(e_only, NATIVE) is None
    assert engine.native_accuracy_warning(None, NATIVE) is None


def test_ec_and_builder_steps_count_as_fast_homogeneous_steps():
    """Generalised beyond EC′ (the measured case): EC's decay and a builder mechanism's
    first-order or reversible step (k + k_b) count; a step still to fill in does not."""
    assert engine.native_accuracy_warning(
        Chemistry(kinetics="butler_volmer", mechanism="EC", k_chem_s=1e5), NATIVE
    )
    species = (SpeciesSpec("A", 1e-5, 1.0), SpeciesSpec("B", 1e-5), SpeciesSpec("C", 1e-5))
    et = (ElectronTransfer("A", "B", 0.0, k0_cm_s=1e-2),)

    def spec(step):
        return MechanismSpec("m", species, et, (step,))

    assert engine.native_accuracy_warning(
        spec(ChemicalStep("reversible", ("B",), ("C",), 6e4, kb=6e4)), NATIVE
    )
    assert not engine.native_accuracy_warning(
        spec(ChemicalStep("reversible", ("B",), ("C",), 4e4, kb=4e4)), NATIVE
    )
    assert not engine.native_accuracy_warning(
        spec(ChemicalStep("first_order", ("B",), ("C",), math.nan)), NATIVE
    )


def test_fit_warning_names_the_files_hit_only_when_not_all_are():
    """fit.accuracy_warnings: one warning per fit, the files named when only some are hit
    (a pH series gates the rate per sweep)."""
    model = _ecprime(1e5, 0.0)
    assert fit.accuracy_warnings(model, NATIVE, [("a", 0.0, None), ("b", 1e-8, None)]) == [
        engine.native_accuracy_warning(model, NATIVE)
    ]
    (one,) = fit.accuracy_warnings(_gated(0.0), NATIVE, [("a", 0.0, 8.0), ("b", 0.0, None)])
    assert one.startswith("a: Accuracy:")
    assert fit.accuracy_warnings(_ecprime(1e5, 1e3), NATIVE, [("a", 0.0, None)]) == []


@pytest.mark.parametrize("ru", [0.0, 1e3])
def test_a_native_fit_carries_the_warning_at_r_u_0_only(ru):
    """A native fit of a fast EC′ (C_dl projected, so simulated at 0) returns the warning in
    FitOutcome.warnings at R_u = 0; behind 1 kΩ the step cap covers it and it does not."""
    model = _ecprime(1e6, ru)
    wave = Waveform(technique="LSV", E_start=0.3, E_vertex=-0.3)
    E = np.linspace(0.3, -0.3, 61)
    sweep = fit.Sweep("s", E, np.zeros_like(E), wave)
    out = fit.fit_sweeps([sweep], model, Electrode(), [], numerics=NATIVE, workers=1)
    assert any(w.startswith("Accuracy:") for w in out.warnings) == (ru == 0)


# ------------------------------------------------------------ narrowing: rtol, mixed, pH series
def test_just_below_the_threshold_does_not_warn():
    """The other side of the bound: k a hair below the threshold at R_u = 0."""
    for numerics, k in ((NATIVE, 1e5), (STRICT, 2e6), (FAST, 1e3)):
        assert engine.native_accuracy_warning(_ecprime(k * 0.999, 0.0), numerics) is None
        assert engine.native_accuracy_warning(_ecprime(k, 0.0), numerics)


def test_rtol_between_normal_and_strict_keeps_normals_threshold():
    """An rtol between Normal and Strict, or a
    hair above Strict's, keeps 1e5; only rtol ≤ 1e-10 lifts it to 2e6."""
    th = engine.fast_step_threshold_s
    for rtol in (1e-9, 1e-10 * 1.001, 5e-9):
        assert th(0.0, rtol) == 1e5
    assert th(0.0, 1e-10) == 2e6 and th(0.0, 1e-11) == 2e6


def test_a_mixed_models_outer_r_u_switches_it_off():
    """A mixed model's R_u lives on the MixedModel; behind it (the root path,
    capped) no warning, at 0 the warning."""
    from echemlab.mixed import MixedModel
    from echemlab.surface import SurfaceCouple, SurfaceModel

    species = (SpeciesSpec("A", 1e-5, 1.0), SpeciesSpec("B", 1e-5), SpeciesSpec("C", 1e-5))
    sol = MechanismSpec("m", species, (ElectronTransfer("A", "B", 0.0, k0_cm_s=1e-2),),
                        (ChemicalStep("first_order", ("B",), ("C",), 1e6),))  # fmt: skip
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.1),), Gamma_mol_cm2=1e-10)
    assert engine.native_accuracy_warning(MixedModel(sol, lay), NATIVE)
    assert engine.native_accuracy_warning(MixedModel(sol, lay, Ru_ohm=50.0), NATIVE) is None


def _gated(pH: float) -> MechanismSpec:
    """A base-gated first-order step (k 1e6 s⁻¹, pKa 7) at R_u = 0, at the model's pH."""
    species = (SpeciesSpec("A", 1e-5, 1.0), SpeciesSpec("B", 1e-5), SpeciesSpec("C", 1e-5))
    step = ChemicalStep("first_order", ("B",), ("C",), 1e6, pKa=7.0)
    return MechanismSpec("g", species, (ElectronTransfer("A", "B", 0.0, k0_cm_s=1e-2),),
                         (step,), pH=pH)  # fmt: skip


def test_a_sweeps_own_ph_sets_the_rate():
    """A pH series gates the rate per sweep: at pH 8 the step runs at ~9e5 s⁻¹ (warn),
    at the model's pH 0 at ~0.1 s⁻¹ (no warning); the fit's check reads each sweep's pH."""
    model = _gated(0.0)
    assert engine.native_accuracy_warning(model, NATIVE) is None
    assert engine.native_accuracy_warning(model, NATIVE, pH=8.0)
    (one,) = fit.accuracy_warnings(model, NATIVE, [("p0", 0.0, None), ("p8", 0.0, 8.0)])
    assert one.startswith("p8: Accuracy:")


def test_a_mixed_model_warns_whatever_the_numerics_engine():
    """A mixed model always runs native, so it warns whatever Numerics names, and the
    remedies do not offer Soft Potato (retired)."""
    from echemlab.mixed import MixedModel
    from echemlab.surface import SurfaceCouple, SurfaceModel

    species = (SpeciesSpec("A", 1e-5, 1.0), SpeciesSpec("B", 1e-5), SpeciesSpec("C", 1e-5))
    sol = MechanismSpec("m", species, (ElectronTransfer("A", "B", 0.0, k0_cm_s=1e-2),),
                        (ChemicalStep("first_order", ("B",), ("C",), 1e5),))  # fmt: skip
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.1),), Gamma_mol_cm2=1e-10)
    model = MixedModel(sol, lay)
    text = engine.native_accuracy_warning(model, NATIVE)
    assert text and "Strict preset" in text and "Soft Potato" not in text


def test_an_incomplete_draft_never_raises():
    """An empty field (n None) makes validate raise TypeError: the steps as written are
    read instead, and Simulate's note cannot break the tab."""
    species = (SpeciesSpec("A", 1e-5, 1.0), SpeciesSpec("B", 1e-5), SpeciesSpec("C", 1e-5))
    step = ChemicalStep("first_order", ("B",), ("C",), 1e6)
    draft = MechanismSpec("d", species, (ElectronTransfer("A", "B", 0.0, n=None),), (step,))
    assert engine.native_accuracy_warning(draft, NATIVE)
