"""Fits recover the parameters a synthetic curve was generated with."""

from dataclasses import replace

import numpy as np
import pytest

from echemlab import engine, fit
from echemlab.params import Chemistry, Electrode, Waveform

PLANAR = Electrode(geometry="planar", area_mm2=7.07)
WAVE = Waveform(technique="CV", scan_rate_V_s=0.1)


def _synthetic(chem, cdl_F=0.0, noise=0.0, seed=0):
    """Simulated CV, optionally with capacitive background and Gaussian noise."""
    sim = engine.run(chem, PLANAR, WAVE)
    i = sim.current + cdl_F * np.gradient(sim.potential, sim.time)
    rng = np.random.default_rng(seed)
    return sim.potential, i + noise * np.abs(i).max() * rng.standard_normal(i.size)


@pytest.mark.slow
def test_recovers_k0_and_D():
    """Quasi-reversible CV: start a decade off in k0 and 30 % off in D, land within 3 %."""
    truth = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3, D_ox_cm2_s=7e-6, D_red_cm2_s=7e-6)
    E, i = _synthetic(truth, noise=0.005)
    guess = replace(truth, k0_cm_s=2e-2, D_ox_cm2_s=5e-6, D_red_cm2_s=5e-6)
    out = fit.fit_voltammogram(E, i, guess, PLANAR, WAVE, ["k0_cm_s", "D_cm2_s"])
    assert out.success
    assert out.values["k0_cm_s"] == pytest.approx(2e-3, rel=0.03)
    assert out.values["D_cm2_s"] == pytest.approx(7e-6, rel=0.03)
    assert out.r2 > 0.999


@pytest.mark.slow
def test_recovers_capacitance():
    """A 5 µF double layer is fitted alongside k0 instead of biasing it."""
    truth = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3)
    E, i = _synthetic(truth, cdl_F=5e-6)
    out = fit.fit_voltammogram(
        E, i, replace(truth, k0_cm_s=1e-2), PLANAR, WAVE, ["k0_cm_s", "Cdl_uF"]
    )
    assert out.values["Cdl_uF"] == pytest.approx(5.0, rel=0.03)
    assert out.values["k0_cm_s"] == pytest.approx(2e-3, rel=0.03)


def test_k0_needs_butler_volmer():
    """Fitting k0 on a Nernstian model is a user error, not a silent no-op."""
    E, i = _synthetic(Chemistry())
    with pytest.raises(ValueError, match="Butler"):
        fit.fit_voltammogram(E, i, Chemistry(), PLANAR, WAVE, ["k0_cm_s"])


def test_cottrell_recovers_D():
    """Planar step: Cottrell fit returns the D used to simulate it.

    Simulated on the native core (earlier on Soft Potato, whose non-linear fit_cottrell did
    not converge on data within ~1e-5 of the Cottrell form; echem-lab's own fit solves the
    same optimum exactly, analytical.fit_cottrell)."""
    chem = Chemistry(D_ox_cm2_s=5e-6, D_red_cm2_s=5e-6)
    wave = Waveform(technique="CA", E_step=-0.5, duration_s=2.0)
    sim = engine.run(chem, PLANAR, wave)
    keep = sim.time > 0.05  # skip the first points, where the grid under-resolves the step
    out = fit.fit_cottrell_transient(sim.time[keep], sim.current[keep], chem, PLANAR)
    assert out.values["D_cm2_s"] == pytest.approx(5e-6, rel=0.02)


def test_cottrell_model_curve_is_the_closed_form_on_every_input_time():
    """The Cottrell fit returns its |I| model on the input times, NaN at t <= 0,
    so measured |I| − model is the residual the fit minimised. On an exact, cathodic
    nFAc√(D/πt) + offset the model equals the data and the residual is zero."""
    import math

    from echemlab.surface import FARADAY

    chem = Chemistry(D_ox_cm2_s=5e-6, D_red_cm2_s=5e-6)
    t = np.linspace(0.0, 2.0, 201)  # t = 0 first: left out of the fit, NaN in the model
    with np.errstate(divide="ignore"):
        mag = FARADAY * PLANAR.area_mm2 * 1e-6 * chem.c_ox_mM * np.sqrt(5e-10 / (math.pi * t))
    i = -(mag + 2e-8)  # IUPAC: a reduction step is cathodic
    i[0] = 0.0
    out = fit.fit_cottrell_transient(t, i, chem, PLANAR)
    assert out.simulated_current.shape == t.shape and np.isnan(out.simulated_current[0])
    np.testing.assert_allclose(out.simulated_current[1:], np.abs(i[1:]), rtol=1e-6)
    assert out.values["I_bg_A"] == pytest.approx(2e-8, rel=1e-3)


def test_D_range_is_physical():
    """D is searched in 1e-8 to 1e-4 cm²/s: user limits cannot widen it."""
    assert fit._bounds(Chemistry(), "D.all") == (True, 1e-8, 1e-4)
    with pytest.raises(ValueError, match="inside the model's range"):
        fit.check_limits(Chemistry(), ["D_cm2_s"], {"D_cm2_s": [1e-6, 1e-3]})


@pytest.mark.slow
def test_D_beyond_the_range_stops_at_the_bound_and_warns():
    """A curve that wants D > 1e-4 cm²/s ends at the bound, flagged, with σ = NaN."""
    truth = Chemistry(D_ox_cm2_s=4e-4, D_red_cm2_s=4e-4)
    E, i = _synthetic(truth)
    guess = replace(truth, D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5)
    out = fit.fit_voltammogram(E, i, guess, PLANAR, WAVE, ["D_cm2_s"])
    assert out.values["D_cm2_s"] == pytest.approx(1e-4, rel=1e-3)
    assert np.isnan(out.errors["D_cm2_s"])
    assert any("bound" in w for w in out.warnings)


@pytest.mark.slow
def test_fit_window_keeps_a_cathodic_background_out():
    """A background below -0.35 V biases D; a window ending above it recovers D within 2 %."""
    truth = Chemistry(D_ox_cm2_s=7e-6, D_red_cm2_s=7e-6)
    sim = engine.run(truth, PLANAR, WAVE)
    E = sim.potential
    # Steady cathodic wave (O₂-like), about half the peak current, starting near -0.35 V.
    bg = -0.5 * np.abs(sim.current).max() / (1 + np.exp((E + 0.38) / 0.02))
    guess = replace(truth, D_ox_cm2_s=4e-6, D_red_cm2_s=4e-6)
    whole = fit.fit_sweeps([fit.Sweep("cv", E, sim.current + bg, WAVE)], guess, PLANAR,
                           ["D_cm2_s"], workers=1)  # fmt: skip
    win = fit.fit_sweeps([fit.Sweep("cv", E, sim.current + bg, WAVE, window=(-0.3, 0.5))],
                         guess, PLANAR, ["D_cm2_s"], workers=1)  # fmt: skip
    assert abs(whole.values["D_cm2_s"] / 7e-6 - 1) > 0.05
    assert win.values["D_cm2_s"] == pytest.approx(7e-6, rel=0.02)
    assert win.sweeps[0].r2 > 0.999


def _series(truth, rates, cdls_F, noise=0.005):
    """Scan-rate series of synthetic CVs, each with its own capacitance and noise."""
    out = []
    for k, (v, cdl) in enumerate(zip(rates, cdls_F)):
        wave = replace(WAVE, scan_rate_V_s=v)
        sim = engine.run(truth, PLANAR, wave)
        i = sim.current + cdl * np.gradient(sim.potential, sim.time)
        rng = np.random.default_rng(k)
        i = i + noise * np.abs(i).max() * rng.standard_normal(i.size)
        out.append(fit.Sweep(f"{v} V/s", sim.potential, i, wave))
    return out


@pytest.mark.slow
def test_global_fit_recovers_shared_parameters_and_each_capacitance():
    """Three scan rates, shared k0/D, per-file C_dl: all recovered within 3 %."""
    truth = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3, D_ox_cm2_s=7e-6, D_red_cm2_s=7e-6)
    cdls = [2e-6, 5e-6, 9e-6]
    sweeps = _series(truth, [0.02, 0.1, 0.5], cdls)
    guess = replace(truth, k0_cm_s=2e-2, D_ox_cm2_s=4e-6, D_red_cm2_s=4e-6)
    out = fit.fit_sweeps(sweeps, guess, PLANAR, ["k0_cm_s", "D_cm2_s", "Cdl_uF"])
    assert out.success
    assert out.values["k0_cm_s"] == pytest.approx(2e-3, rel=0.03)
    assert out.values["D_cm2_s"] == pytest.approx(7e-6, rel=0.03)
    for sf, cdl in zip(out.sweeps, cdls):
        assert sf.cdl_uF == pytest.approx(cdl * 1e6, rel=0.05)
        assert sf.r2 > 0.998


@pytest.mark.slow
def test_global_fit_runs_serially_too():
    """workers=1 gives the same answer as the process pool."""
    truth = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3)
    sweeps = _series(truth, [0.05, 0.2], [0.0, 0.0], noise=0.0)
    guess = replace(truth, k0_cm_s=1e-2)
    a = fit.fit_sweeps(sweeps, guess, PLANAR, ["k0_cm_s"], workers=1)
    b = fit.fit_sweeps(sweeps, guess, PLANAR, ["k0_cm_s"], workers=2)
    assert a.values["k0_cm_s"] == pytest.approx(b.values["k0_cm_s"], rel=1e-6)


def test_k_chem_needs_a_chemical_step():
    """Fitting k_chem on an E mechanism is rejected."""
    sweeps = _series(Chemistry(), [0.1], [0.0], noise=0.0)
    with pytest.raises(ValueError, match="EC"):
        fit.fit_sweeps(sweeps, Chemistry(), PLANAR, ["k_chem_s"])


# --- Progress, time limit and stop ---------------------------------------------------------


@pytest.mark.slow
def test_progress_reports_rounds_time_and_the_best_point():
    """The callback sees increasing rounds and time, a never-worse best residual, and the
    best point in lab units under the fit names."""
    truth = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3)
    sweeps = _series(truth, [0.05, 0.2], [0.0, 0.0], noise=0.0)
    seen = []
    out = fit.fit_sweeps(sweeps, replace(truth, k0_cm_s=1e-2), PLANAR, ["k0_cm_s"], workers=1,
                         progress=seen.append)  # fmt: skip
    assert len(seen) >= 3
    rounds = [p.rounds for p in seen]
    assert rounds == sorted(rounds) and 0 < rounds[-1] <= out.n_evaluations
    assert all(b.elapsed_s >= a.elapsed_s for a, b in zip(seen, seen[1:]))
    assert all(b.best_rms <= a.best_rms for a, b in zip(seen, seen[1:]))
    assert seen[0].max_rounds == 80 * 2  # max_evaluations × (1 + one optimiser variable)
    assert set(seen[-1].best_values) == {"k0_cm_s"}
    assert seen[-1].best_values["k0_cm_s"] == pytest.approx(out.values["k0_cm_s"], rel=1e-3)


@pytest.mark.slow
def test_time_limit_stops_with_the_best_point():
    """A limit of 0 s stops after the start point's round, with that point. On the native
    default the start is the sensitivity probe, two counted rounds, on any pool (a pool as
    large as the batch once skipped it)."""
    truth = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3)
    sweeps = _series(truth, [0.05, 0.2], [0.0, 0.0], noise=0.0)
    with pytest.raises(fit.FitStopped, match="time limit") as exc:
        fit.fit_sweeps(sweeps, replace(truth, k0_cm_s=1e-2), PLANAR, ["k0_cm_s"], workers=2,
                       time_limit_s=0.0)  # fmt: skip
    p = exc.value.progress
    assert p.rounds == 2 and p.best_values["k0_cm_s"] == pytest.approx(1e-2, rel=1e-6)


@pytest.mark.slow
def test_an_exception_from_the_callback_stops_the_fit_and_its_workers():
    """What the app's Stop does: the callback raises, the fit ends at once and the process
    pool is shut down (a later fit still runs)."""

    class Halt(Exception):
        """Stand-in for Streamlit's stop/rerun exception."""

    def halt(p):
        if p.rounds >= 2:
            raise Halt

    truth = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3)
    sweeps = _series(truth, [0.05, 0.2], [0.0, 0.0], noise=0.0)
    guess = replace(truth, k0_cm_s=1e-2)
    with pytest.raises(Halt):
        fit.fit_sweeps(sweeps, guess, PLANAR, ["k0_cm_s"], workers=2, progress=halt)
    out = fit.fit_sweeps(sweeps, guess, PLANAR, ["k0_cm_s"], workers=2, max_evaluations=10)
    assert out.n_evaluations > 0


@pytest.mark.slow
def test_progress_and_time_limit_also_behind_ru():
    """The coupled (R_u > 0) path reports progress and honours the limit too; its C_dl
    variables come back in µF under their labels."""
    truth = Chemistry(kinetics="butler_volmer", k0_cm_s=5e-3, Ru_ohm=300.0)
    sweeps = _series(truth, [0.1], [1e-5], noise=0.0)
    seen = []
    with pytest.raises(fit.FitStopped) as exc:
        fit.fit_sweeps(sweeps, replace(truth, k0_cm_s=1e-2), PLANAR, ["k0_cm_s", "Cdl_uF"],
                       workers=1, progress=seen.append, time_limit_s=0.0)  # fmt: skip
    assert seen and seen[0].max_rounds == 80 * 3  # k0 and one C_dl
    vals = exc.value.progress.best_values
    assert vals["k0_cm_s"] == pytest.approx(1e-2, rel=1e-6)
    (cdl,) = [v for k, v in vals.items() if k.startswith("Cdl_uF[")]
    assert 1e-3 < cdl < 1e4


@pytest.mark.slow
def test_a_cdl_only_fit_reports_and_honours_the_limit():
    """C_dl alone is linear (no optimiser): one round, still reported and time-limited."""
    truth = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3)
    sweeps = _series(truth, [0.05, 0.2], [2e-6, 5e-6], noise=0.0)
    seen = []
    out = fit.fit_sweeps(sweeps, truth, PLANAR, ["Cdl_uF"], workers=1, progress=seen.append)
    assert len(seen) == 1 and out.success
    with pytest.raises(fit.FitStopped):
        fit.fit_sweeps(sweeps, truth, PLANAR, ["Cdl_uF"], workers=1, time_limit_s=0.0)


@pytest.mark.slow
def test_a_stopped_fit_keeps_the_projected_capacitances():
    """k0 + C_dl stopped after one round: the best point holds each file's C_dl (µF), so
    its residual can be reproduced from the table."""
    truth = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3)
    sweeps = _series(truth, [0.05, 0.2], [2e-6, 5e-6], noise=0.0)
    with pytest.raises(fit.FitStopped) as exc:
        fit.fit_sweeps(sweeps, replace(truth, k0_cm_s=1e-2), PLANAR, ["k0_cm_s", "Cdl_uF"],
                       workers=1, time_limit_s=0.0)  # fmt: skip
    vals = exc.value.progress.best_values
    assert set(vals) == {"k0_cm_s", "Cdl_uF[1: 0.05 V/s]", "Cdl_uF[2: 0.2 V/s]"}
    assert vals["Cdl_uF[2: 0.2 V/s]"] == pytest.approx(5.0, rel=0.3)


def test_trials_outside_the_model_region_still_poll_the_limit():
    """A trial the model refuses (penalty residual) still reports and checks the limit."""
    tr = fit._Tracker(None, [], [], 10, None, 0.0)
    with pytest.raises(fit.FitStopped) as exc:
        tr.poll(3)
    assert exc.value.progress.rounds == 3 and exc.value.progress.best_values == {}


@pytest.mark.slow
def test_progress_and_time_limit_report_a_fitted_area_in_mm2():
    """The two features compose: a fitted electrode area (E.area_mm2, outside the
    mechanism) reaches the progress callback and a stopped fit's best point in mm²."""
    truth = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3)
    sweeps = _series(truth, [0.05, 0.2], [0.0, 0.0], noise=0.0)  # simulated at 7.07 mm²
    start = replace(PLANAR, area_mm2=5.0)
    seen = []
    out = fit.fit_sweeps(sweeps, truth, start, ["area_mm2"], workers=1, progress=seen.append)
    assert seen and set(seen[-1].best_values) == {"area_mm2"}
    assert seen[-1].best_values["area_mm2"] == pytest.approx(out.values["area_mm2"], rel=1e-3)
    with pytest.raises(fit.FitStopped) as exc:
        fit.fit_sweeps(sweeps, truth, start, ["area_mm2"], workers=1, time_limit_s=0.0)
    assert exc.value.progress.best_values["area_mm2"] == pytest.approx(5.0)
