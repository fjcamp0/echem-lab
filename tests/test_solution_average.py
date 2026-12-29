"""Interval-averaged current for solution models: engine.run on the native core.

The rule follows the acquisition: a sweep (CV, LSV) returns the
faradaic current averaged over each output interval, as surface and mixed
models do; a potential step (CA) returns the current sampled at each time. Validation:

a. CA is unchanged by the rule (default run = average=False, bit for bit), and the reason
   it stays sampled: the native charge state integrates Cottrell exactly, and the first
   interval after the step averages to twice the end-point current;
b. a sweep's average is the integral of the sampled current over the bin: against a fine
   trapezoid of each engine's own sampled current, and against i''Δt²/24 at the peak;
c. the two engines agree on the average (their quadratures share nothing: Δq/Δt of a
   charge state on the native engine, Gauss–Legendre on Soft Potato's dense output),
   at a vertex inside the wave too, where the sampled currents differ more;
d. the charge of every interval is kept: Σ i·Δt over the programme equals the charge held
   by the reduced species' profile at the end;
e. behind R_u (Soft Potato's E_eff iteration and the native boundary): the faradaic part
   averaged, the engines agree;
f. plumbing: one output time, metadata, t_eval refusals.

Soft Potato is no longer an engine: a, b and d run on the native core alone, and c and e,
the comparisons with Soft Potato's quadrature and E_eff iteration (tests/softpotato_live.py),
run only with the `crosscheck` extra (skip-without-extra; a, b and d check the average
without it).
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import simpson, trapezoid

from echemlab import engine, solution
from echemlab.params import Chemistry, Electrode, Numerics, Waveform

PLANAR = Electrode(area_mm2=7.07)
NATIVE = Numerics(engine="native")
ENGINES = {"native": NATIVE}  # once also Soft Potato, no longer a runtime dependency
FARADAY = 96485.33212
D_M2_S = 7e-10  # Chemistry()'s default D, 7e-6 cm²/s
AREA_M2 = 7.07e-6
C_MOL_M3 = 1.0  # Chemistry()'s 1 mM


def _grid(wave: Waveform, step_V: float) -> np.ndarray:
    """Uniform output times step_V of sweep apart over the whole programme."""
    end = solution._programme(wave)[-1][1]
    dt = step_V / wave.scan_rate_V_s
    return np.minimum(np.arange(0.0, end + dt / 2, dt), end)


def _bins(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The bins of a uniform grid: midpoints, the ends closing the first and last."""
    mid = 0.5 * (t[1:] + t[:-1])
    return np.concatenate([t[:1], mid]), np.concatenate([mid, t[-1:]])


# ------------------------------------------------------------------- a. CA stays sampled
@pytest.mark.parametrize("eng", list(ENGINES))
def test_ca_is_sampled_and_unchanged(eng):
    """A potential step: the default run is the sampled run exactly (on the native core, with a
    C_dl too), and the metadata says so."""
    wave = Waveform("CA", E_step=-0.5, duration_s=1.0)
    t = np.linspace(0.0, 1.0, 101)
    default = engine.run(Chemistry(), PLANAR, wave, t_eval=t, numerics=ENGINES[eng])
    sampled = engine.run(Chemistry(), PLANAR, wave, t_eval=t, numerics=ENGINES[eng],
                         average=False)  # fmt: skip
    np.testing.assert_array_equal(default.current, sampled.current)
    assert default.metadata["solution_current"] == engine.CURRENT_SAMPLED


def test_cottrell_charge_and_the_first_interval():
    """Why CA is sampled. The native charge state q_F(t) is the exact integral of Cottrell,
    Q = nFAc√(Dt/π)·2, to 1e-3 from 10 ms on (measured 4e-4, Normal); the average over the
    first interval [0, Δt] is then 2·i(Δt), and over [t-Δt/2, t+Δt/2] it differs from i(t)
    by about (1/32)(Δt/t)², as the closed form gives. A sampled closed form fitted to
    averaged data would carry that factor 2 in its first point: no instrument reports it."""
    spec = engine.as_spec(Chemistry())
    wave = Waveform("CA", E_step=-0.5, duration_s=2.0)
    t = np.linspace(0.0, 2.0, 201)
    sim = solution.simulate(spec, PLANAR, wave, t_eval=t, numerics=NATIVE, charge=True)
    q = -sim.charge_at(t)[0]  # cathodic: q_F < 0

    def i_cot(tt):
        """Cottrell current magnitude (A), n = 1."""
        return FARADAY * AREA_M2 * C_MOL_M3 * math.sqrt(D_M2_S / math.pi) / np.sqrt(tt)

    def q_cot(tt):
        """Its exact integral from the step (C)."""
        return 2 * FARADAY * AREA_M2 * C_MOL_M3 * np.sqrt(D_M2_S * tt / math.pi)

    late = t >= 0.01
    assert np.max(np.abs(q[late] / q_cot(t[late]) - 1)) <= 1e-3
    dt = t[1] - t[0]
    first = q_cot(dt) / dt  # the average over the first interval, closed form
    assert first / i_cot(dt) == pytest.approx(2.0, rel=1e-12)
    assert (q[1] / dt) / i_cot(dt) == pytest.approx(2.0, rel=2e-3)
    # an interior bin: (Q(t + Δt/2) - Q(t - Δt/2))/Δt / i(t) - 1 ≈ (1/32)(Δt/t)²
    tk = 5 * dt
    ratio = (q_cot(tk + dt / 2) - q_cot(tk - dt / 2)) / dt / i_cot(tk)
    assert ratio - 1 == pytest.approx(1 / 32 * (dt / tk) ** 2, rel=0.05)


# -------------------------------------------------------- b. the average is the integral
@pytest.mark.parametrize("eng", list(ENGINES))
def test_sweep_average_is_the_integral_of_the_sampled_current(eng):
    """Reversible CV, 10 mV per point: each averaged value equals the bin integral of the
    same engine's sampled current on a grid 20× finer (Simpson on each side of the vertex,
    whose time is an output time), to 2e-6 of i_p; the sampled current is 1.6e-3 away."""
    wave = Waveform("CV", 0.5, -0.5, 0.1)
    t = _grid(wave, 0.01)
    avg = engine.run(Chemistry(), PLANAR, wave, t_eval=t, numerics=ENGINES[eng])
    fine_t = _grid(wave, 0.0005)
    fine = engine.run(Chemistry(), PLANAR, wave, t_eval=fine_t, numerics=ENGINES[eng],
                      average=False).current  # fmt: skip
    lo, hi = _bins(t)
    vertex = solution._programme(wave)[0][1]
    ref = np.empty(t.size)
    for k, (a, b) in enumerate(zip(lo, hi)):
        cuts = [a, vertex, b] if a < vertex < b else [a, b]
        ref[k] = sum(
            simpson(fine[m], x=fine_t[m])
            for m in (
                (fine_t >= c0 - 1e-9) & (fine_t <= c1 + 1e-9) for c0, c1 in zip(cuts, cuts[1:])
            )
        ) / (b - a)
    ip = np.max(np.abs(fine))
    sampled = np.interp(t, fine_t, fine)
    assert np.max(np.abs(avg.current - ref)) <= 2e-6 * ip
    assert np.max(np.abs(sampled - ref)) >= 1e-3 * ip  # the test tells the two apart
    assert avg.metadata["solution_current"] == engine.CURRENT_AVERAGED


@pytest.mark.parametrize("step_mV", [1.0, 2.5, 5.0, 10.0])
def test_peak_difference_is_second_order(step_mV):
    """Inside a sweep, average − sampled = i''Δt²/24 + O(Δt⁴): at the cathodic peak of a
    reversible CV within 5 % of that estimate (measured 1.3e-5, 8.4e-5, 3.2e-4, 1.26e-3 of
    i_p at 1, 2.5, 5, 10 mV; the estimate from the sampled curve's second difference)."""
    wave = Waveform("CV", 0.5, -0.5, 0.1)
    t = _grid(wave, step_mV * 1e-3)
    avg = engine.run(Chemistry(), PLANAR, wave, t_eval=t).current
    smp = engine.run(Chemistry(), PLANAR, wave, t_eval=t, average=False).current
    k = int(np.argmin(smp))
    dt = t[1] - t[0]
    i2 = (smp[k + 1] - 2 * smp[k] + smp[k - 1]) / dt**2
    assert avg[k] - smp[k] == pytest.approx(i2 * dt**2 / 24, rel=0.05)


# ------------------------------------------------------------- c. the engines agree
def test_engines_agree_on_the_average_at_a_vertex_inside_the_wave(box1_native, softpotato_live):
    """CV 0.3 → −0.1 V (vertex 100 mV past E0′), 1 mV per point: the averaged currents of
    the two engines agree to 5e-5 of i_p everywhere, the vertex bin included (measured
    2.9e-5 at most, 1.7e-5 there), where the averages lie 4e-3 from the sampled currents
    (the current turns as √(t − t_v) after the vertex). Native on box1, Soft Potato's
    discretisation: box1Y moves it by ~1.5e-4 toward the exact curve."""
    wave = Waveform("CV", 0.3, -0.1, 0.1)
    t = _grid(wave, 0.001)
    sp_ = softpotato_live.run(Chemistry(), PLANAR, wave, t_eval=t).current
    nat = engine.run(Chemistry(), PLANAR, wave, t_eval=t, numerics=NATIVE).current
    smp = engine.run(Chemistry(), PLANAR, wave, t_eval=t, numerics=NATIVE,
                     average=False).current  # fmt: skip
    ip = np.max(np.abs(smp))
    assert np.max(np.abs(sp_ - nat)) <= 5e-5 * ip
    kv = int(np.argmin(np.abs(t - 4.0)))
    assert abs(nat[kv] - smp[kv]) >= 3e-3 * ip


@pytest.mark.slow
def test_default_weights_average_at_the_vertex_against_refined_soft_potato(softpotato_live):
    """The vertex case above on the default box1Y weights (the comparison above
    runs on box1), against an independent refined reference: Soft
    Potato at mesh_refine 8, rtol 1e-10 (its refine 4 is 9e-6 of i_p from it). Native
    default ≤ 6e-5 of i_p (measured 4.5e-5), strict (rtol 1e-10, refine 4) ≤ 3e-5
    (measured 2.0e-5), the vertex bin included."""
    wave = Waveform("CV", 0.3, -0.1, 0.1)
    t = _grid(wave, 0.001)
    ref_num = Numerics(mesh_refine=8.0, rtol=1e-10)  # independent: Soft Potato, refined
    ref = softpotato_live.run(Chemistry(), PLANAR, wave, t_eval=t, numerics=ref_num).current
    ip = np.max(np.abs(ref))
    nat = engine.run(Chemistry(), PLANAR, wave, t_eval=t, numerics=NATIVE)
    assert nat.metadata["metric"] == "box1Y"
    assert np.max(np.abs(nat.current - ref)) <= 6e-5 * ip
    strict = Numerics(engine="native", rtol=1e-10, mesh_refine=4.0)
    nat_s = engine.run(Chemistry(), PLANAR, wave, t_eval=t, numerics=strict).current
    assert np.max(np.abs(nat_s - ref)) <= 3e-5 * ip


@pytest.mark.parametrize("kinetics", ["butler_volmer", "marcus"])
def test_engines_agree_on_the_average_of_a_three_segment_cv(kinetics, softpotato_live):
    """test_native_solver's three-segment case (E_start = E0′, Strict) averaged: the engines
    agree to 1e-4 of i_p from the second point on, as sampled. The first bin [0, Δt/2]
    holds the kinetic start-up transient (the bulk is not at equilibrium with E_start):
    the native charge state integrates it, Soft Potato's current (the gradient of its
    profile) lags the flux there, and its average misses by 1.2e-4 of i_p (measured):
    bound 2e-4 for that point, the engine's limit, not the rule's."""
    from test_native_solver import STRICT  # noqa: PLC0415

    chem = Chemistry(kinetics=kinetics, k0_cm_s=1e-3, lambda_eV=0.5)
    wave = Waveform("CV", 0.0, -0.5, 0.1, E_vertex2=0.5)
    t = np.linspace(0.0, solution._programme(wave)[-1][1], 801)
    sp_ = softpotato_live.run(chem, PLANAR, wave, t_eval=t, numerics=STRICT).current
    nat = engine.run(chem, PLANAR, wave, t_eval=t, numerics=STRICT).current
    ip = np.max(np.abs(sp_))
    assert np.max(np.abs(nat[1:] - sp_[1:])) <= 1e-4 * ip
    assert abs(nat[0] - sp_[0]) <= 2e-4 * ip


# ------------------------------------------------------------- d. the charge is kept
@pytest.mark.parametrize("eng", list(ENGINES))
def test_interval_charges_add_up_to_the_charge_in_the_profile(eng):
    """LSV 0.5 → −0.5 V on a coarse 20 mV grid: Σ i_k·(hi_k − lo_k) equals the charge the
    reduced species holds at the end, −F·A·∫c_Red dx (trapezoid on the mesh), to 1e-5
    (measured 3e-6 Soft Potato, 8e-9 native); the sampled current's trapezoid misses by
    3.4-3.7e-5."""
    wave = Waveform("LSV", 0.5, -0.5, 0.1)
    t = _grid(wave, 0.02)
    avg = engine.run(Chemistry(), PLANAR, wave, t_eval=t, numerics=ENGINES[eng])
    lo, hi = _bins(t)
    q = float(np.sum(avg.current * (hi - lo)))
    x = avg.x
    red = next(k for k in avg.profiles if k.lower().startswith("red"))
    # the scheme's own volumes (box1Y's; Soft Potato's, while it was an engine here, were
    # the trapezoid's)
    vol = solution.node_volumes(x)
    c_end = avg.profiles[red][-1]
    held = -FARADAY * AREA_M2 * (c_end @ vol)
    assert q == pytest.approx(held, rel=1e-5)
    smp = engine.run(Chemistry(), PLANAR, wave, t_eval=t, numerics=ENGINES[eng],
                     average=False).current  # fmt: skip
    assert abs(trapezoid(smp, t) / held - 1) >= 2e-5


# ------------------------------------------------------------------- e. behind R_u
@pytest.mark.slow
def test_engines_agree_on_the_average_behind_ru(softpotato_live):
    """Butler–Volmer (k0 = 1e-3 cm/s) behind R_u = 500 Ω with C_dl = 1 µF, 5 mV per point:
    Soft Potato's E_eff iteration and the native boundary agree on the averaged current
    to 2e-4 of i_p, as they do on the sampled one (the R_u nodes' O(h²)); averaged and
    sampled differ by 3e-4 at the peak on both."""
    chem = Chemistry(kinetics="butler_volmer", k0_cm_s=1e-3, Ru_ohm=500.0)
    wave = Waveform("CV", 0.5, -0.5, 0.1)
    t = _grid(wave, 0.005)
    runners = {"softpotato": softpotato_live.run, "native": engine.run}
    runs = {
        (eng, avg): run(chem, PLANAR, wave, t_eval=t, Cdl_F=1e-6, average=avg).current
        for eng, run in runners.items()
        for avg in (True, False)
    }
    ip = np.max(np.abs(runs["native", False]))
    sampled_gap = np.max(np.abs(runs["softpotato", False] - runs["native", False]))
    assert np.max(np.abs(runs["softpotato", True] - runs["native", True])) <= max(
        2e-4 * ip, 1.5 * sampled_gap
    )
    k = int(np.argmin(runs["native", False]))
    for eng in runners:
        assert abs(runs[eng, True][k] - runs[eng, False][k]) >= 1e-4 * ip


# ------------------------------------------------------------------------- f. plumbing
def test_one_output_time_is_sampled_with_a_note():
    """Native, one output time: nothing to average over; the sampled value and a note
    (to 1e-5: the charge states join the step-size norm; measured 1.5e-6)."""
    wave = Waveform("CV", 0.5, -0.5, 0.1)
    t = np.array([3.0])
    a = engine.run(Chemistry(), PLANAR, wave, t_eval=t, numerics=NATIVE)
    s = engine.run(Chemistry(), PLANAR, wave, t_eval=t, numerics=NATIVE, average=False)
    np.testing.assert_allclose(a.current, s.current, rtol=1e-5)
    assert a.metadata["solution_current"] == engine.SINGLE_TIME_NOTE


@pytest.mark.parametrize("bad", [[0.0, 2.0, 1.0], [-1.0, 0.0, 1.0], [0.0, 1.0, 1e3]])
def test_bad_output_times_are_refused_not_merged(bad):
    """Averaged: an unsorted, negative or out-of-programme time is refused (Soft Potato's
    quadrature merged its points with the output times while it was an engine here; the
    core refuses them as well)."""
    with pytest.raises(ValueError, match="t_eval"):
        engine.run(Chemistry(), PLANAR, Waveform("CV", 0.5, -0.5, 0.1), t_eval=np.array(bad))


def test_profiles_and_times_are_the_output_rows():
    """Averaged: time, potential and profiles at the output times only, equal to the
    sampled run's (Soft Potato's quadrature points while it was an engine here; the core's charge
    states)."""
    wave = Waveform("CV", 0.5, -0.5, 0.1)
    t = _grid(wave, 0.01)
    a = engine.run(Chemistry(), PLANAR, wave, t_eval=t, numerics=NATIVE)
    s = engine.run(Chemistry(), PLANAR, wave, t_eval=t, average=False, numerics=NATIVE)
    np.testing.assert_array_equal(a.time, t)
    np.testing.assert_allclose(a.potential, s.potential, atol=1e-12)
    for k in s.profiles:
        assert a.profiles[k].shape == s.profiles[k].shape
        # two integrations on the core (the charge states join the step-size norm):
        # equal to its tolerance, measured 4.9e-9 mM at rtol 1e-8 (Soft Potato's quadrature
        # rows, while it was an engine here, were one run: 1e-9)
        np.testing.assert_allclose(a.profiles[k], s.profiles[k], rtol=0, atol=1e-7)


def test_default_output_times_are_averaged_too():
    """Without t_eval (the Simulate tab): the default time grid, averaged."""
    wave = replace(Waveform("CV", 0.5, -0.5, 0.1))
    a = engine.run(Chemistry(), PLANAR, wave)
    s = engine.run(Chemistry(), PLANAR, wave, average=False)
    np.testing.assert_array_equal(a.time, s.time)
    assert 0 < np.max(np.abs(a.current - s.current)) <= 1e-3 * np.max(np.abs(s.current))
