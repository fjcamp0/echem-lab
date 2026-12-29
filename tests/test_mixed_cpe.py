"""A CPE behind R_u in mixed models, and in the fit of solution and mixed models.

`mixed.simulate(cpe=(Q, α))` puts the CPE's R–C ladder on the core's Kirchhoff row as a
series element (behind R_u), or adds the exact Q·ψ_α (R_u = 0); `fit` and `fit.yaml` accept
a CPE behind R_u on every model kind. Closed forms and limits:

- α → 1 is the capacitor C_dl = Q, on a layer and on a film;
- R_u → 0 is the R_u = 0 run plus the exact Q·ψ_α (same start);
- at R_u = 0 the column is added to the total, the solution's own current unchanged;
- with the branches on: the averaged total is Δq_F/Δt plus the sampled charging part,
  and over the cycle the charging current integrates to Δq_C (the branches' q_S included);
- the fit round trips behind R_u (solution and mixed), and α held at 1 is the C_dl fit.
"""

from dataclasses import replace

import numpy as np
import pytest

from echemlab import background as bgm
from echemlab import config, fit, mixed, solution, surface
from echemlab.config import FitConfig, ReadSpec
from echemlab.elements import CPELadderElement, cpe_ladder
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.mixed import MixedModel
from echemlab.params import Chemistry, Electrode, Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

EL = Electrode(area_mm2=7.07)
CV = Waveform("CV", E_start=-0.4, E_vertex=0.4, scan_rate_V_s=0.1)
Q, ALPHA = 1e-5, 0.8


def _sol(c=0.2, k0=1e-2, E0=0.0):
    """Ox + e⁻ ⇌ Red in solution, bulk Red only."""
    return MechanismSpec("E", (SpeciesSpec("Ox", 1e-5, 0.0), SpeciesSpec("Red", 1e-5, c)),
                         (ElectronTransfer("Ox", "Red", E0, 1, k0),))  # fmt: skip


def _layer(gamma=3e-10, ks=50.0, E0=0.1, **kw):
    """One Langmuir couple."""
    couple = SurfaceCouple(E0=E0, ks_s=ks)
    return SurfaceModel(couples=(couple,), Gamma_mol_cm2=gamma, **kw)


MODEL = MixedModel(_sol(), _layer(), Ru_ohm=200.0)


def _times(wave, n=1601):
    """Output times over the programme."""
    return np.linspace(0.0, surface.duration(wave), n)


# ---- mixed.simulate with a CPE -----------------------------------------------------------


@pytest.mark.parametrize("film", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_alpha_one_is_the_capacitor_cdl_in_a_mixed_model(film):
    """α = 1 − 1e-6 behind R_u is C_dl = Q (≤ 1e-5 of i_max), on a layer and on a
    finite film (its form read at the row's C_∞, as at C_dl = Q); α = 1 is C_dl exactly."""
    model = MODEL
    if film:
        model = replace(MODEL, surface=replace(MODEL.surface, tau_film_s=0.5))
    t = _times(CV)
    got = mixed.simulate(model, EL, CV, t, cpe=(Q, 1 - 1e-6))
    ref = mixed.simulate(model, EL, CV, t, Cdl_F=Q)
    assert np.max(np.abs(got.current - ref.current)) / np.abs(ref.current).max() < 1e-5
    assert got.metadata["cpe"]["branches"] > 40
    if film:
        assert got.metadata["film_form"] == ref.metadata["film_form"]
    one = mixed.simulate(model, EL, CV, t, cpe=(Q, 1.0))
    np.testing.assert_array_equal(one.current, ref.current)
    assert "cpe" not in one.metadata


def test_small_ru_is_the_ru0_mixed_run_plus_the_cpe_column():
    """R_u → 0 (1e-3 Ω, R_u·C_∞ ~ 1e-9 s) equals the R_u = 0 run plus the exact Q·ψ_α
    (≤ 1e-4 of i_max; measured 4.7e-6)."""
    t = _times(CV)
    got = mixed.simulate(replace(MODEL, Ru_ohm=1e-3), EL, CV, t, cpe=(Q, ALPHA))
    bare = mixed.simulate(replace(MODEL, Ru_ohm=0.0), EL, CV, t)
    ref = bare.current + Q * bgm.cpe_column(CV, t, ALPHA)
    assert np.max(np.abs(got.current - ref)) / np.abs(ref).max() < 1e-4


def test_ru0_adds_the_column_and_keeps_the_solution_current():
    """At R_u = 0 the total gains Q·ψ_α exactly; current_solution (total − layer − C_dl·v)
    and the layer's current are those of the faradaic run."""
    t = _times(CV, 401)
    m0 = replace(MODEL, Ru_ohm=0.0)
    got = mixed.simulate(m0, EL, CV, t, cpe=(Q, ALPHA))
    bare = mixed.simulate(m0, EL, CV, t)
    np.testing.assert_allclose(got.current - bare.current, Q * bgm.cpe_column(CV, t, ALPHA))
    np.testing.assert_array_equal(got.current_solution, bare.current_solution)
    np.testing.assert_array_equal(got.current_surface, bare.current_surface)
    assert got.metadata["cpe"]["form"].startswith("R_u = 0")


def test_g1_with_the_ladder_on_in_a_mixed_model():
    """With the branches on: mixed.simulate's total is the bins' Δq_F/Δt plus the charging
    part sampled (C_∞·dE_eff/dt + Σ w_k(E_eff − V_k)), and the sampled charging current
    integrates over the cycle to Δq_C (C_∞ and the branches; trapezoid on 3,601 points,
    ≤ 1e-3 of the charge it moves)."""
    t = _times(CV, 3601)
    ladder = cpe_ladder(Q, ALPHA, surface.duration(CV), surface._output_dt(t, CV))
    spec = replace(MODEL.solution, Ru_ohm=MODEL.Ru_ohm)
    block = mixed.LawLayerBlock(MODEL, EL.area_m2, CV)
    sim = solution.simulate(spec, EL, CV, t, boundary=block, charge=True,
                            series=CPELadderElement(ladder))  # fmt: skip
    i_avg = surface._interval_average(t, lambda tq: sim.charge_at(tq)[0], CV)
    charging = sim.current - sim.current_faradaic
    got = mixed.simulate(MODEL, EL, CV, t, cpe=(Q, ALPHA))
    assert np.allclose(got.current, charging + i_avg, rtol=1e-6, atol=1e-9 * np.abs(i_avg).max())
    q = sim.charge_at.charges(t)
    trap = np.concatenate([[0.0], np.cumsum(0.5 * (charging[1:] + charging[:-1]) * np.diff(t))])
    assert np.max(np.abs(trap - q[2])) < 1e-3 * np.abs(q[2]).max()


def test_mixed_cpe_refusals():
    """A CPE with C_dl or out of range is refused (on staircases and steps it runs:
    tests/test_programme_cpe.py; under pulses refused there and in
    test_pulse_techniques.py)."""
    with pytest.raises(ValueError, match="replaces C_dl"):
        mixed.simulate(MODEL, EL, CV, Cdl_F=1e-6, cpe=(Q, ALPHA))
    with pytest.raises(ValueError, match="0.5 ≤ α ≤ 1"):
        mixed.simulate(MODEL, EL, CV, cpe=(Q, 0.4))
    # a bad C_dl is refused before α = 1 would turn the CPE into C_dl = Q
    with pytest.raises(ValueError, match="finite and ≥ 0"):
        mixed.simulate(MODEL, EL, CV, Cdl_F=float("nan"), cpe=(Q, 1.0))


# ---- the fit -------------------------------------------------------------------------------


def _sweep(model, cap, v=0.2, n=241):
    """One noise-free CV of a solution (engine) or mixed model with `cap` (C_dl or a CPE)."""
    from echemlab import engine

    w = Waveform("CV", E_start=-0.4, E_vertex=0.4, scan_rate_V_s=v)
    t = _times(w, n)
    kw = {"cpe": cap} if isinstance(cap, tuple) else {"Cdl_F": cap}
    if isinstance(model, MixedModel):
        i = mixed.simulate(model, EL, w, t, **kw).current
    else:
        i = engine.run(model, EL, w, t_eval=t, **kw).current
    return fit.Sweep(f"{v:g}", surface.potential_at(w, t), i, w, time_s=t)


SOL = Chemistry(kinetics="butler_volmer", k0_cm_s=5e-3, Ru_ohm=300.0)


@pytest.mark.slow
def test_fit_round_trip_behind_ru_on_a_solution_model():
    """A solution model behind R_u = 300 Ω with a CPE (α = 0.8), noise-free, from k0 ×2 and
    α 0.9: k0, α and Q within 1e-3; the record says the ladder ran on the native core."""
    sweeps = [_sweep(SOL, (3e-6, 0.8))]
    out = fit.fit_sweeps(sweeps, replace(SOL, k0_cm_s=1e-2), EL,
                         ["k0_cm_s", "Cdl_uF", "CPE.alpha"], workers=1,
                         capacitance=bgm.CPE(0.9))  # fmt: skip
    assert out.values["k0_cm_s"] == pytest.approx(5e-3, rel=1e-3)
    assert out.values["CPE.alpha"] == pytest.approx(0.8, abs=1e-3)
    assert out.sweeps[0].cpe_Q_uF == pytest.approx(3.0, rel=1e-3)
    assert np.isnan(out.sweeps[0].cdl_uF)
    assert "native core" in out.capacitance["column"]


@pytest.mark.slow
def test_fit_round_trip_behind_ru_on_a_mixed_model():
    """A mixed model behind R_u = 200 Ω with a CPE (α = 0.8), noise-free, from Γ and E0'
    off and α 0.9: Γ, E0', α and Q within 1e-3."""
    sweeps = [_sweep(MODEL, (3e-6, 0.8))]
    start = MODEL.with_value("ads.S.Gamma", 2e-10).with_value("ads.ET1.E0", 0.12)
    out = fit.fit_sweeps(sweeps, start, EL, ["ads.S.Gamma", "ads.ET1.E0", "Cdl_uF", "CPE.alpha"],
                         workers=1, capacitance=bgm.CPE(0.9))  # fmt: skip
    assert out.values["ads.S.Gamma"] == pytest.approx(3e-10, rel=1e-3)
    assert out.values["ads.ET1.E0"] == pytest.approx(0.1, abs=1e-4)
    assert out.values["CPE.alpha"] == pytest.approx(0.8, abs=1e-3)
    assert out.sweeps[0].cpe_Q_uF == pytest.approx(3.0, rel=1e-3)
    assert "native core" in out.capacitance["column"]


@pytest.mark.slow
@pytest.mark.parametrize("model", [SOL, MODEL], ids=["solution", "mixed"])
def test_fit_with_alpha_held_at_one_behind_ru_is_the_c_dl_fit(model, monkeypatch):
    """α held at 1 behind R_u is the capacitor C = Q: the same fit as with C_dl (same
    values, same curves), Q reported in C_dl's place. Native engine for the solution
    model: Soft Potato's ohmic loop is the same on both sides and ×8 slower."""
    # differences both ways: with "auto" the C_dl fit takes the sensitivity
    # Jacobian and the CPE fit (refused: "a CPE behind R_u") differences, so their last
    # digits would differ by design
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "off")
    key = "k0_cm_s" if model is SOL else "ads.ET1.E0"
    sweeps = [_sweep(model, 3e-6, n=161)]
    start = replace(SOL, k0_cm_s=1e-2) if model is SOL else model.with_value(key, 0.12)
    kw = dict(workers=1, max_evaluations=20, numerics=Numerics(engine="native"))
    a = fit.fit_sweeps(sweeps, start, EL, [key, "Cdl_uF"], **kw)
    b = fit.fit_sweeps(sweeps, start, EL, [key, "Cdl_uF"], capacitance=bgm.CPE(1.0), **kw)
    assert b.values[key] == a.values[key]
    assert b.sweeps[0].cpe_Q_uF == a.sweeps[0].cdl_uF
    assert np.array_equal(b.sweeps[0].simulated_A, a.sweeps[0].simulated_A)
    assert "C = Q" in b.capacitance["column"]


def test_fit_yaml_accepts_a_cpe_behind_ru_on_solution_and_mixed_models():
    """fit.yaml: a solution and a mixed model behind R_u load with a CPE (round trip)."""
    read = ReadSpec(potential=0, current=1, time=2, current_unit="A", pattern="*.txt")
    for chem, names in ((SOL, ["k0_cm_s", "Cdl_uF"]), (MODEL, ["ads.ET1.E0", "Cdl_uF"])):
        cfg = FitConfig(chemistry=chem, electrode=EL, waveform=Waveform(technique="CV"),
                        fit=[*names, "CPE.alpha"], read=read,
                        capacitance=bgm.CPE(0.85))  # fmt: skip
        got = config.from_yaml(config.to_yaml(cfg))  # a mixed model's numerics: native
        assert got.chemistry == chem and got.capacitance == cfg.capacitance
