"""The perturbed points of a fit Jacobian run as one batch in the fit's process pool.

What is checked: workers=N gives sol.x, sol.jac, cost, nfev and njev bitwise equal to
workers=1 and to the serial columns of the fit before the batched Jacobian (scipy without
`workers`), uncoupled and coupled; each Jacobian is one batch and no point is simulated
twice; Stop and the time limit act while a batch runs; an out-of-region column gets its
penalty from the batch; the pool also works under the spawn start method (Windows has no
fork).

Pools here have at most 2 workers: pytest-xdist already gives each worker a core.
"""

import functools
import multiprocessing
import os
import time
import uuid
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from echemlab import fit, surface
from echemlab.params import Chemistry, Electrode, Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

pytestmark = pytest.mark.skipif(
    not fit.SCIPY_COLUMN_MAP, reason="scipy < 1.16 has no least_squares(workers=): serial columns"
)

AREA = 1e-6  # m², 1 mm²
EL = Electrode(geometry="planar", area_mm2=AREA * 1e6)
# A reversible Frumkin layer: about 1 ms per simulation, so the pool's overhead dominates and
# these tests stay quick; parity does not depend on the cost of a simulation.
TRUTH = SurfaceModel(couples=(SurfaceCouple(E0=0.05),), Gamma_mol_cm2=2e-11, beta=0.3, lam=0.2)
START = TRUTH.with_value("ET1.E0", 0.03).with_value("S.beta", 0.1).with_value("S.Gamma", 3e-11)
KEYS3 = ["S.Gamma", "ET1.E0", "S.beta"]
PLANAR_SP = Electrode(geometry="planar", area_mm2=7.07)


def _sweeps(model, rates, cdls=None, ppv=300):
    """CVs of a surface model (no noise), with C_dl·dE/dt added or simulated behind R_u."""
    out = []
    for k, v in enumerate(rates):
        wave = Waveform("CV", E_start=-0.4, E_vertex=0.5, scan_rate_V_s=v)
        cdl = 0.0 if cdls is None else cdls[k]
        if model.Ru_ohm > 0:
            sim = surface.simulate(model, AREA, wave, points_per_volt=ppv, Cdl_F=cdl)
            cur = sim.current
        else:
            sim = surface.simulate(model, AREA, wave, points_per_volt=ppv)
            cur = sim.current + cdl * np.gradient(sim.potential, sim.time)
        out.append(fit.Sweep(f"{v} V/s", sim.potential, cur, wave, sim.time))
    return out


def _fit(*args, legacy=False, **kw):
    """(outcome, scipy result) of fit_sweeps; legacy drops `workers` from least_squares,
    which is the serial-column fit as it ran before the batched Jacobian."""
    sols = []
    real = fit.least_squares

    def spy(*a, **k):
        if legacy:
            k.pop("workers", None)
        sol = real(*a, **k)
        sols.append(sol)
        return sol

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fit, "least_squares", spy)
        out = fit.fit_sweeps(*args, **kw)
    return out, sols[-1]


def _assert_same(a, b):
    """Bitwise equal optimiser results and fit outcomes."""
    (out_a, sol_a), (out_b, sol_b) = a, b
    for attr in ("x", "jac", "fun"):  # bytes, dtype and shape: signed zeros count too
        a_, b_ = np.asarray(getattr(sol_a, attr)), np.asarray(getattr(sol_b, attr))
        assert (a_.dtype, a_.shape, a_.tobytes()) == (b_.dtype, b_.shape, b_.tobytes()), attr
    assert np.float64(sol_a.cost).tobytes() == np.float64(sol_b.cost).tobytes()
    assert (sol_a.nfev, sol_a.njev) == (sol_b.nfev, sol_b.njev)
    assert out_a.n_evaluations == out_b.n_evaluations
    for name in ("values", "errors"):
        da, db = getattr(out_a, name), getattr(out_b, name)
        assert da.keys() == db.keys()
        assert np.array_equal(list(da.values()), list(db.values()), equal_nan=True), name


class _BatchSpy:
    """Wraps fit._run_batch: counts batches and their jobs, optionally slows the jobs."""

    def __init__(self, slow_dir=None, on_start=None):
        self.real, self.calls, self.jobs = fit._run_batch, 0, []
        self.slow_dir, self.on_start, self.raised = slow_dir, on_start, None
        self.failed = 0  # jobs that came back with a ValueError (out of the model's region)
        self.seen: list[tuple] = []
        self.batches: list[list[tuple]] = []  # each batch's jobs, in submission order

    def __call__(self, pool, fn, jobs, poll):
        self.calls += 1
        self.jobs.append(len(jobs))
        self.seen.extend(jobs)  # the tuples themselves: what reaches the pool
        self.batches.append(list(jobs))
        if self.on_start is not None:
            self.on_start()
        if self.slow_dir is not None:
            fn = functools.partial(_slow_job, fn, str(self.slow_dir))
        try:
            done = self.real(pool, fn, jobs, poll)
        except BaseException as exc:  # what stopped the fit while the batch ran
            self.raised = exc
            raise
        self.failed += sum(isinstance(d, ValueError) for d in done)
        return done


def _slow_job(fn, marker_dir, job):
    """A pool job that leaves a marker when it starts and takes 1 s (module level: pickled).

    With 2 workers, all 8 jobs of a stop test's batch would start only if the parent,
    polling every 0.05 s, stalled for more than 3 s."""
    Path(marker_dir, uuid.uuid4().hex).touch()
    time.sleep(1.0)
    return fn(job)


# ------------------------------------------------------------ 1. worker-count independence
@pytest.mark.slow  # a pool's start-up: 4-8 s under load
def test_one_sweep_three_columns_is_bitwise_the_serial_fit():
    """Uncoupled, one sweep, p = 3: workers 2 = workers 1 = the serial columns of before."""
    sweeps = _sweeps(TRUTH, [1.0])
    legacy = _fit(sweeps, START, EL, KEYS3, workers=1, legacy=True)
    serial = _fit(sweeps, START, EL, KEYS3, workers=1)
    spy = _BatchSpy()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fit, "_run_batch", spy)
        pooled = _fit(sweeps, START, EL, KEYS3, workers=2)
    _assert_same(serial, legacy)
    _assert_same(pooled, legacy)
    # the Jacobian ran more than once, each time as one batch of its 3 columns
    assert pooled[1].njev >= 2 and spy.calls == pooled[1].njev and set(spy.jobs) == {3}


def test_two_sweeps_with_projected_cdl_are_bitwise_the_serial_fit():
    """Uncoupled, two sweeps with a projected C_dl each: one batch holds p·S simulations."""
    sweeps = _sweeps(TRUTH, [0.5, 2.0], cdls=[3e-8, 5e-8])
    keys = [*KEYS3, "Cdl_uF"]
    legacy = _fit(sweeps, START, EL, keys, workers=1, legacy=True)
    serial = _fit(sweeps, START, EL, keys, workers=1)
    spy = _BatchSpy()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fit, "_run_batch", spy)
        pooled = _fit(sweeps, START, EL, keys, workers=2)
    _assert_same(serial, legacy)
    _assert_same(pooled, legacy)
    # every Jacobian is one batch of p·S = 3·2 simulations (no column was cached)
    assert spy.calls == pooled[1].njev and set(spy.jobs) == {6}


@pytest.mark.slow  # a pool's start-up: 4-8 s under load
def test_fitted_cpe_alpha_column_needs_no_simulation():
    """α moves only the linear columns: its Jacobian column is served by the cache, so a
    batch holds the model columns alone, and the fit is still the serial one."""
    from echemlab import background as bgm

    sweeps = _sweeps(TRUTH, [1.0], cdls=[3e-8])
    keys = ["S.Gamma", "ET1.E0", "Cdl_uF", bgm.ALPHA_KEY]
    cpe = bgm.CPE(alpha=0.95)
    legacy = _fit(sweeps, START, EL, keys, workers=1, capacitance=cpe, legacy=True)
    spy = _BatchSpy()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fit, "_run_batch", spy)
        pooled = _fit(sweeps, START, EL, keys, workers=2, capacitance=cpe)
    _assert_same(pooled, legacy)
    assert spy.calls == pooled[1].njev and set(spy.jobs) == {2}


# ------------------------------------------------------------ 2. counts
class _CountingPool(ProcessPoolExecutor):
    """The fit's pool, counting the base-point rounds it maps (one list per map call)."""

    maps: list[int] = []

    def map(self, fn, *iterables, **kw):
        """Record the round's size, then map as the pool does."""
        iterables = [list(it) for it in iterables]
        _CountingPool.maps.append(len(iterables[0]))
        return super().map(fn, *iterables, **kw)


def _dedup(seen):
    """(rounds, best_rms) of each report, consecutive repeats (mid-batch polls) dropped."""
    out = []
    for p in seen:
        key = (p.rounds, p.best_rms)
        if not out or out[-1] != key:
            out.append(key)
    return out


def test_counts_rounds_and_progress_equal_the_serial_fit(monkeypatch):
    """Same residual calls, same rounds reported in the same order; each Jacobian is one
    batch, and every simulation runs once: base rounds + batch jobs = serial rounds."""
    sweeps = _sweeps(TRUTH, [1.0])
    monkeypatch.setattr(fit, "BATCH_POLL_S", 60.0)  # no mid-batch report: exact sequences
    seen_legacy, seen_pooled, spy = [], [], _BatchSpy()
    legacy = _fit(sweeps, START, EL, KEYS3, workers=1, progress=seen_legacy.append, legacy=True)
    monkeypatch.setattr(fit, "_run_batch", spy)
    monkeypatch.setattr(fit, "ProcessPoolExecutor", _CountingPool)
    _CountingPool.maps = []
    pooled = _fit(sweeps, START, EL, KEYS3, workers=2, progress=seen_pooled.append)
    _assert_same(pooled, legacy)
    assert [(p.rounds, p.best_rms) for p in seen_pooled] == _dedup(seen_legacy)
    assert len(seen_pooled) == len(seen_legacy)
    n_legacy = legacy[0].n_evaluations
    assert sum(_CountingPool.maps) + sum(spy.jobs) == n_legacy  # nothing simulated twice
    assert spy.calls == pooled[1].njev
    # simulation rounds of the fit: the base points one by one, each Jacobian at once
    assert len(_CountingPool.maps) + spy.calls == n_legacy - pooled[1].njev * (len(KEYS3) - 1)


@pytest.mark.slow
def test_mid_batch_polls_only_repeat_the_last_report(tmp_path, monkeypatch):
    """With the polls on (slow jobs, 0.05 s slices), the extra reports repeat the last
    round's point: dropping consecutive repeats gives the serial fit's sequence."""
    sweeps = _sweeps(TRUTH, [1.0])
    seen_legacy, seen_pooled = [], []
    legacy = _fit(sweeps, START, EL, KEYS3, workers=1, progress=seen_legacy.append,
                  legacy=True, max_evaluations=4)  # fmt: skip
    monkeypatch.setattr(fit, "_run_batch", _BatchSpy(slow_dir=tmp_path))
    monkeypatch.setattr(fit, "BATCH_POLL_S", 0.05)
    pooled = _fit(sweeps, START, EL, KEYS3, workers=2, progress=seen_pooled.append,
                  max_evaluations=4)  # fmt: skip
    _assert_same(pooled, legacy)
    assert len(seen_pooled) > len(seen_legacy)  # the polls did report
    assert _dedup(seen_pooled) == _dedup(seen_legacy)


def test_pool_size_is_the_largest_batch_capped_by_workers(monkeypatch):
    """min(batch, workers or cpu_count); older scipy: one per sweep."""
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    assert fit._pool_size(None, 1, 3) == 3
    assert fit._pool_size(None, 3, 15) == 8
    assert fit._pool_size(2, 3, 15) == 2
    assert fit._pool_size(1, 3, 15) == 1
    monkeypatch.setattr(fit, "SCIPY_COLUMN_MAP", False)
    assert fit._pool_size(None, 1, 3) == 1 and fit._pool_size(None, 3, 15) == 3


def test_old_scipy_keeps_the_serial_columns(monkeypatch):
    """Without least_squares(workers=) the fit passes no map: today's serial columns."""
    monkeypatch.setattr(fit, "SCIPY_COLUMN_MAP", False)
    sweeps = _sweeps(TRUTH, [1.0])
    legacy = _fit(sweeps, START, EL, KEYS3, workers=1, legacy=True)
    spy = _BatchSpy()
    monkeypatch.setattr(fit, "_run_batch", spy)
    old = _fit(sweeps, START, EL, KEYS3, workers=2)
    _assert_same(old, legacy)
    assert spy.calls == 0


# ------------------------------------------------------------ 3. coupled path
@pytest.mark.slow
def test_coupled_fit_is_bitwise_the_serial_fit_and_cdl_columns_run_one_sweep():
    """Behind R_u, two sweeps: a shared column re-simulates both sweeps, Cdl_uF@i only
    sweep i (a batch of p_shared·S + n_cap = 1·2 + 2). A surface model returns no E_eff
    guess, so the serial fit of before is matched bitwise too."""
    truth = replace(TRUTH, Ru_ohm=400.0)
    sweeps = _sweeps(truth, [0.5, 2.0], cdls=[3e-8, 5e-8], ppv=100)
    start = replace(truth.with_value("S.Gamma", 2.6e-11), Ru_ohm=400.0)
    keys = ["S.Gamma", "Cdl_uF"]
    kw = dict(workers=1, max_evaluations=2, cdl_start_uF=0.04)
    legacy = _fit(sweeps, start, EL, keys, legacy=True, **kw)
    spy = _BatchSpy()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fit, "_run_batch", spy)
        pooled = _fit(sweeps, start, EL, keys, **{**kw, "workers": 2})
    _assert_same(pooled, legacy)
    assert spy.calls == pooled[1].njev and set(spy.jobs) == {4}


@pytest.mark.slow
def _coupled_bv_sweeps():
    """One CV of a BV couple behind R_u = 150 Ω with C_dl = 10 µF, and the fit's start."""
    from echemlab import engine

    truth = Chemistry(kinetics="butler_volmer", k0_cm_s=5e-3, Ru_ohm=150.0)
    wave = Waveform(technique="CV", scan_rate_V_s=0.1)
    sim = engine.run(truth, PLANAR_SP, wave, Cdl_F=1e-5)
    sweeps = [fit.Sweep("a", sim.potential, sim.current, wave, sim.time)]
    return sweeps, replace(truth, k0_cm_s=1e-2)


@pytest.mark.slow  # 7-9 s each: two native fits and a pool
@pytest.mark.parametrize("mode", ["off", "on", "auto"])
def test_native_coupled_solution_model_is_the_same_for_any_worker_count(monkeypatch, mode):
    """The same fit on the native default: workers 2 = workers 1 bitwise, for either
    Jacobian and for "auto", which chooses the same on any worker count (an earlier rule
    took sensitivities serially and differences on a pool as large as the batch). Here
    "auto" keeps differences on BDF: both keys answered, but ρ − β is not below 2β with the
    plain run on BDF at β ≈ 0.5 (at β = 1 it took them)."""
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", mode)
    notes = []
    monkeypatch.setattr(fit, "_note_choice", notes.append)
    sweeps, start = _coupled_bv_sweeps()
    kw = dict(max_evaluations=2, cdl_start_uF=10.0)
    serial = _fit(sweeps, start, PLANAR_SP, ["k0_cm_s", "Cdl_uF"], workers=1, **kw)
    spy = _BatchSpy()
    monkeypatch.setattr(fit, "_run_batch", spy)
    pooled = _fit(sweeps, start, PLANAR_SP, ["k0_cm_s", "Cdl_uF"], workers=2, **kw)
    _assert_same(pooled, serial)
    assert pooled[1].njev >= 1 and notes[: len(notes) // 2] == notes[len(notes) // 2 :]
    assert len(notes) == (0 if mode == "off" else 2)
    if mode == "off":  # every Jacobian a batch of the two columns
        assert spy.calls == pooled[1].njev and set(spy.jobs) == {2}
    elif mode == "auto":  # class (c) on BDF: the plain run's lower cost keeps differences
        assert not notes[0]["use"] and 0.0 < notes[0]["beta"] < 1.0, notes[0]
        assert spy.calls == pooled[1].njev and set(spy.jobs) == {2}
    else:  # both keys answered by the core: no difference column, no batch
        assert notes[0]["use"] and spy.calls == 0


@pytest.mark.parametrize("workers", [1, 2], ids=["serial", "batch"])
def test_coupled_columns_start_from_the_base_guess_and_never_move_it(monkeypatch, workers):
    """Every column of a Jacobian gets the warm start of the last base
    point, and only base points replace it; serially and through the batch (an in-process
    pool, so the patched simulation is the one the batch runs)."""
    truth = Chemistry(kinetics="butler_volmer", k0_cm_s=5e-3, Ru_ohm=300.0)
    wave = Waveform(technique="CV", scan_rate_V_s=0.1)
    E = np.linspace(0.5, -0.5, 50)
    sweeps = [fit.Sweep("a", np.r_[E, E[::-1]], np.zeros(100), wave)]
    log = []  # (is a column, guess received) per simulation
    counter = iter(range(10_000))
    columns_now = {"active": False}
    real_eval = fit._ColumnMap._evaluate

    def tracking_eval(self, fun, points):  # what scipy iterates for a Jacobian's columns
        columns_now["active"] = True
        try:
            yield from real_eval(self, fun, points)
        finally:
            columns_now["active"] = False

    def fake(args):
        spec, electrode, wave_, t, pH, cdl, guess, numerics = args[:8]  # then the cell's kw
        k = next(counter)
        log.append((columns_now["active"], None if guess is None else float(guess[0])))
        cur = np.full(t.size, 1e3 * cdl)  # depends on C_dl only: a Jacobian to compute
        return cur, np.full(t.size, float(k)), None

    monkeypatch.setattr(fit._ColumnMap, "_evaluate", tracking_eval)
    monkeypatch.setattr(fit, "_simulate_coupled", fake)
    monkeypatch.setattr(fit, "ProcessPoolExecutor", _InProcessPool)
    # sensitivities off: the probe would run the real core on this sweep. The warm start
    # E_eff was Soft Potato's R_u iteration's (the native core ignores the
    # guess), but the fit still hands it on, and this pins the plumbing
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "off")
    fit.fit_sweeps(sweeps, truth, Electrode(geometry="planar", area_mm2=7.07),
                   ["k0_cm_s", "Cdl_uF"], workers=workers, max_evaluations=3,
                   cdl_start_uF=10.0)  # fmt: skip
    assert sum(col for col, _ in log) >= 2  # the two columns of at least one Jacobian
    last_base = None
    for k, (col, guess) in enumerate(log):
        if col:
            assert guess == last_base  # never a previous column's E_eff
        else:
            assert guess == last_base
            last_base = float(k)  # this base run's E_eff (the fake returns k)


class _InProcessPool:
    """A one-process stand-in for the fit's pool (submit, map, shutdown), so that patched
    simulations reach the batch: each job runs at submit, its outcome in the Future."""

    def __init__(self, *args, **kwargs):
        """Accept and ignore the pool's arguments."""

    def submit(self, fn, /, *args):
        """Run fn now; result or exception through the Future, as from a pool."""
        future = Future()
        try:
            future.set_result(fn(*args))
        except BaseException as exc:  # a worker hands every exception to the Future
            future.set_exception(exc)
        return future

    def map(self, fn, *iterables):
        """In order; the first exception propagates, as from the pool's map."""
        return [fn(*a) for a in zip(*iterables)]

    def shutdown(self, wait=True, *, cancel_futures=False):
        """Nothing to stop."""


def test_coupled_fallback_raises_the_first_failure_in_sweep_order(monkeypatch):
    """A sweep the cache held when its batch was built and lost since
    is simulated again by the column's residual; if it fails with ValueError (penalty)
    while a later sweep's batch job failed with RuntimeError, serial columns would have
    raised the ValueError first. The fit must take the penalty, not abort."""
    phase = {"now": None}
    real_get, real_batch, real_eval = fit._SimCache.get, fit._run_batch, fit._ColumnMap._evaluate

    def get(self, tag):  # every entry evicted while a batch's columns are read
        return None if phase["now"] == "reading" else real_get(self, tag)

    def batch(*a):
        phase["now"] = "batch"
        out = real_batch(*a)
        phase["now"] = "reading"
        return out

    def evaluate(self, fun, points):
        try:
            yield from real_eval(self, fun, points)
        finally:
            phase["now"] = None

    events = []

    def fake(args):
        spec, electrode, wave, t, pH, cdl, guess, numerics = args[:8]  # then the cell's kw
        sweep = 0 if wave.scan_rate_V_s < 0.15 else 1
        if phase["now"] == "batch" and sweep == 1:
            events.append("batch RuntimeError")
            raise RuntimeError("would abort the fit")
        if phase["now"] == "reading" and sweep == 0:
            events.append("fallback ValueError")
            raise ValueError("outside the model's region: penalty")
        return np.full(t.size, 1e3 * cdl), None, None

    penalties = []
    real_poll = fit._Tracker.poll

    def poll(self, rounds):  # the penalty branch of the residual polls the tracker
        if phase["now"] == "reading":
            penalties.append(rounds)
        return real_poll(self, rounds)

    monkeypatch.setattr(fit._Tracker, "poll", poll)

    for name, value in (("get", get), ("_evaluate", evaluate)):
        monkeypatch.setattr(fit._SimCache if name == "get" else fit._ColumnMap, name, value)
    monkeypatch.setattr(fit, "_run_batch", batch)
    monkeypatch.setattr(fit, "_simulate_coupled", fake)
    monkeypatch.setattr(fit, "ProcessPoolExecutor", _InProcessPool)
    # differences named: this checks the difference batch, and a pool as large
    # as the batch probes too, which would run the real core on these fake sweeps
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "off")
    truth = Chemistry(kinetics="butler_volmer", k0_cm_s=5e-3, Ru_ohm=300.0)
    E = np.linspace(0.5, -0.5, 50)
    sweeps = [fit.Sweep(f"{v}", np.r_[E, E[::-1]], np.zeros(100),
                        Waveform(technique="CV", scan_rate_V_s=v)) for v in (0.1, 0.2)]  # fmt: skip
    out = fit.fit_sweeps(sweeps, truth, PLANAR_SP, ["Cdl_uF"], workers=2, max_evaluations=2,
                         cdl_start_uF=10.0)  # fmt: skip
    assert out.n_evaluations > 0
    # both injected failures happened, and the column took the penalty (no abort)
    assert {"batch RuntimeError", "fallback ValueError"} <= set(events) and penalties


@pytest.mark.slow
def test_pooled_fit_runs_every_simulation_in_the_pool(monkeypatch):
    """Base points go to the pool as well, so a setting changed in this
    process only (a test session's --integrator) cannot split one Jacobian between two
    integrators: the pooled fit with Radau set here is the serial fit on "auto" (BDF on
    this class (c) run; when auto ran it on MassMatrixRadau, Radau's steps)."""
    from echemlab import engine, solution

    native = Numerics(engine="native")
    truth = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3)
    wave = Waveform(technique="CV", scan_rate_V_s=0.1)
    sim = engine.run(truth, PLANAR_SP, wave, numerics=native)
    sweeps = [fit.Sweep("a", sim.potential, sim.current, wave, sim.time)]
    start = replace(truth, k0_cm_s=6e-3, alpha=0.45)  # p = 2: a pool of 2
    kw = dict(numerics=native, max_evaluations=3)
    # differences both ways: with "auto" the serial native fit takes the
    # sensitivity Jacobian and the pool of 2 (= its batch) differences, by design
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "off")
    spawn = multiprocessing.get_context("spawn")  # fork would copy this process's default
    monkeypatch.setattr(fit, "ProcessPoolExecutor",
                        functools.partial(ProcessPoolExecutor, mp_context=spawn))  # fmt: skip
    monkeypatch.setitem(solution.simulate.__kwdefaults__, "_integrator", "auto")
    auto = _fit(sweeps, start, PLANAR_SP, ["k0_cm_s", "alpha"], workers=1, **kw)
    monkeypatch.setitem(solution.simulate.__kwdefaults__, "_integrator", "Radau")
    radau_here = _fit(sweeps, start, PLANAR_SP, ["k0_cm_s", "alpha"], workers=1, **kw)
    pooled = _fit(sweeps, start, PLANAR_SP, ["k0_cm_s", "alpha"], workers=2, **kw)
    assert not np.array_equal(radau_here[1].x, auto[1].x)  # the setting matters here
    _assert_same(pooled, auto)


def test_a_type_error_in_a_column_reaches_the_caller_unchanged(monkeypatch):
    """SciPy's MapWrapper turns a TypeError raised inside the map call
    into one about the map's signature; the columns run outside that call, so the error
    the simulation raised is the one the caller sees."""
    calls = []
    real_sim = fit._simulate_plain

    def broken_column(args):
        calls.append(1)
        if len(calls) == 2:  # the first Jacobian column, right after the start point
            raise TypeError("a bug inside the simulation")
        return real_sim(args)

    monkeypatch.setattr(fit, "_simulate_plain", broken_column)
    with pytest.raises(TypeError, match="a bug inside the simulation"):
        fit.fit_sweeps(_sweeps(TRUTH, [1.0]), START, EL, KEYS3, workers=1)


# ------------------------------------------------------------ 4. out-of-region column
def test_out_of_region_column_gets_the_penalty_from_its_batch():
    """A reversible Frumkin fit next to νGθ_T = 1.99: the β column crosses it, the worker's
    ValueError is handed to that column's residual (penalty, poll) and the point is never
    simulated again; the fit is the serial one bitwise."""
    truth = SurfaceModel(Gamma_mol_cm2=2e-11, beta=0.6, lam=0.6)
    sweeps = _sweeps(truth, [0.1])
    start = SurfaceModel(Gamma_mol_cm2=2e-11, beta=0.99495, lam=0.995)
    start.validate()
    with pytest.raises(ValueError, match="phase transition"):
        replace(start, beta=0.99495 + 1e-4).validate()  # the β column's step
    keys = ["S.beta", "S.Gamma"]
    refused = []
    real_sim = fit._simulate_plain

    def counting(args):  # main process only: a pool worker imports an unpatched module
        try:
            return real_sim(args)
        except ValueError:
            refused.append(1)
            raise

    spy = _BatchSpy()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fit, "_simulate_plain", counting)
        legacy = _fit(sweeps, start, EL, keys, workers=1, legacy=True)
        n_refused = len(refused)
        refused.clear()
        mp.setattr(fit, "_run_batch", spy)
        mp.setattr(fit, "ProcessPoolExecutor", _CountingPool)
        _CountingPool.maps = []
        pooled = _fit(sweeps, start, EL, keys, workers=2)
    assert n_refused >= 1  # the serial fit met the region too
    _assert_same(pooled, legacy)
    assert not refused  # nothing ran in this process: the refused point ran in its batch
    assert spy.failed >= 1 and spy.calls == pooled[1].njev
    # and only there: the pool's rounds and batches hold exactly the serial simulations
    assert sum(_CountingPool.maps) + sum(spy.jobs) == legacy[0].n_evaluations


# ------------------------------------------------------------ 5. stop and limit mid-batch
def _stop_case():
    """Four sweeps × two columns: a batch of 8 jobs on 2 workers, each 1 s (spied)."""
    sweeps = _sweeps(TRUTH, [0.2, 0.5, 1.0, 2.0])
    return sweeps, START, EL, ["S.Gamma", "ET1.E0"]


@pytest.mark.slow
def test_a_raising_callback_stops_the_fit_while_a_batch_runs(tmp_path, monkeypatch):
    """What Stop does mid-batch: the poll calls the callback, which raises; the remaining
    jobs are cancelled (fewer than the 8 start) and a later pooled fit still runs."""

    class Halt(Exception):
        """Stand-in for Streamlit's stop/rerun exception."""

    in_batch = {"on": False}

    def halt(_p):
        if in_batch["on"]:
            raise Halt

    spy = _BatchSpy(slow_dir=tmp_path, on_start=lambda: in_batch.update(on=True))
    monkeypatch.setattr(fit, "_run_batch", spy)
    monkeypatch.setattr(fit, "BATCH_POLL_S", 0.05)
    with pytest.raises(Halt):
        fit.fit_sweeps(*_stop_case(), workers=2, progress=halt)
    assert isinstance(spy.raised, Halt)
    assert 1 <= len(list(tmp_path.iterdir())) < 8
    monkeypatch.setattr(fit, "_run_batch", spy.real)
    out = fit.fit_sweeps(*_stop_case(), workers=2, max_evaluations=3)
    assert out.n_evaluations > 0


@pytest.mark.slow
def test_the_time_limit_stops_the_fit_while_a_batch_runs(tmp_path, monkeypatch):
    """The limit is checked by the poll during the batch: FitStopped comes out of the
    batch with the best point so far, and the pending jobs are cancelled."""
    trackers = []
    real_init = fit._Tracker.__init__

    def keep(self, *a, **k):
        real_init(self, *a, **k)
        trackers.append(self)

    def expire():
        trackers[-1].limit = 0.0  # the limit runs out as the batch starts

    monkeypatch.setattr(fit._Tracker, "__init__", keep)
    spy = _BatchSpy(slow_dir=tmp_path, on_start=expire)
    monkeypatch.setattr(fit, "_run_batch", spy)
    monkeypatch.setattr(fit, "BATCH_POLL_S", 0.05)
    with pytest.raises(fit.FitStopped, match="time limit") as exc:
        fit.fit_sweeps(*_stop_case(), workers=2, time_limit_s=3600.0)
    assert spy.raised is exc.value
    assert exc.value.progress.best_values["S.Gamma"] == pytest.approx(3e-11, rel=1e-6)
    assert 1 <= len(list(tmp_path.iterdir())) < 8
    monkeypatch.setattr(fit, "_run_batch", spy.real)
    after = _BatchSpy()  # a later pooled fit still runs its batches
    monkeypatch.setattr(fit, "_run_batch", after)
    out = fit.fit_sweeps(*_stop_case(), workers=2, max_evaluations=3)
    assert out.n_evaluations > 0 and after.calls >= 1 and after.raised is None


# ------------------------------------------------------------ 6. spawn
@pytest.mark.slow  # a pool's start-up: 4-8 s under load
def test_spawned_pool_gives_the_serial_fit(monkeypatch):
    """The Windows path: workers started with spawn (no fork) give the same fit."""
    spawn = multiprocessing.get_context("spawn")
    monkeypatch.setattr(fit, "ProcessPoolExecutor",
                        functools.partial(ProcessPoolExecutor, mp_context=spawn))  # fmt: skip
    sweeps = _sweeps(TRUTH, [1.0])
    legacy = _fit(sweeps, START, EL, KEYS3, workers=1, legacy=True, max_evaluations=6)
    spy = _BatchSpy()
    monkeypatch.setattr(fit, "_run_batch", spy)
    pooled = _fit(sweeps, START, EL, KEYS3, workers=2, max_evaluations=6)
    _assert_same(pooled, legacy)
    assert pooled[1].njev >= 1 and spy.calls == pooled[1].njev and set(spy.jobs) == {3}


# ------------------------------------------- 7. the cell and per-file pH
# The one place that builds a fit's jobs (jobs_of / job) must carry the cell's simulate
# keywords at the trial theta (a law parameter can be fitted) and the sweep's pH, so the
# serial path and the pool send identical tuples. Each test checks parity (a pool batch that
# dropped them would differ from workers=1) and the tuples the pool received (a builder that
# dropped them for both would be equal and wrong).


def _record_points(mp) -> list[list[np.ndarray]]:
    """Patch fit._ColumnMap so each batch's Jacobian points are recorded, in order."""
    points: list[list[np.ndarray]] = []
    real = fit._ColumnMap

    def make(pool, batch):
        def recorded(pts):
            points.append([np.asarray(x, float).copy() for x in pts])
            return batch(pts)

        return real(pool, recorded)

    mp.setattr(fit, "_ColumnMap", make)
    return points


def _sweep_on(current, wave, t, pH=None):
    """A fit.Sweep of a synthetic run on output times t."""
    E = np.array([surface.potential_at(wave, q) for q in t])
    return fit.Sweep(f"pH {pH}", E, current, wave, t, pH=pH)


@pytest.mark.slow  # a pool's start-up: 4-8 s under load
def test_fitted_ru_law_parameter_reaches_the_pool_at_each_column():
    """Behind a mixing R_u law with Ru.R_ox fitted (coupled route): workers 2 = workers 1
    bitwise, and every pooled job carries the law at its own theta's R_ox."""
    from test_ru_law_surface import CDL, LAW_CV, LAYER

    from echemlab.elements import CellResistance, MixingResistance

    t = np.linspace(0.0, surface.duration(LAW_CV), 121)
    data = surface.simulate(LAYER, AREA, LAW_CV, t, Cdl_F=CDL,
                            resistance=MixingResistance(300.0, 150.0)).current  # fmt: skip
    start = CellResistance("mixing", 300.0, 200.0)
    keys = ["Cdl_uF", "Ru.R_ox"]
    kw = dict(resistance=start, cdl_start_uF=1.4, max_evaluations=2)
    serial = _fit([_sweep_on(data, LAW_CV, t)], LAYER, EL, keys, workers=1, **kw)
    spy = _BatchSpy()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fit, "_run_batch", spy)
        points = _record_points(mp)
        pooled = _fit([_sweep_on(data, LAW_CV, t)], LAYER, EL, keys, workers=2, **kw)
    _assert_same(pooled, serial)
    assert spy.calls == pooled[1].njev >= 1 and len(points) == spy.calls
    for pts, jobs in zip(points, spy.batches):
        # one sweep: one job per point (R_ox column, then C_dl column), in point order;
        # theta = [log10 R_ox, log10 C_dl]: each job holds its own point's R_ox
        assert len(jobs) == len(pts) == 2
        for x, job in zip(pts, jobs):
            law = job[8]["resistance"]  # (…, numerics, cell keywords)
            assert isinstance(law, MixingResistance) and law.R_red == 300.0
            assert law.R_ox == 10.0 ** x[0]


@pytest.mark.slow  # a pool's start-up: 4-8 s under load
def test_fitted_rp_reaches_the_pool_on_the_projection_route():
    """R_p without R_u (projection route, fit_sweeps), R_p and k0 fitted: workers 2 =
    workers 1 bitwise, and every pooled job carries R_p at its own theta."""
    from echemlab import engine
    from echemlab.elements import CellResistance

    bv = Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2)
    wave = Waveform("CV", E_start=0.4, E_vertex=-0.4, scan_rate_V_s=0.1)
    t = np.linspace(0.0, surface.duration(wave), 151)
    data = engine.run(bv, EL, wave, t, R_p_ohm=2e3).current
    keys = ["R_p", "k0_cm_s"]
    kw = dict(resistance=CellResistance(R_p_ohm=1e4), max_evaluations=2)
    serial = _fit([_sweep_on(data, wave, t)], bv, EL, keys, workers=1, **kw)
    spy = _BatchSpy()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fit, "_run_batch", spy)
        points = _record_points(mp)
        pooled = _fit([_sweep_on(data, wave, t)], bv, EL, keys, workers=2, **kw)
    _assert_same(pooled, serial)
    assert spy.calls == pooled[1].njev >= 1 and set(spy.jobs) == {2}
    assert len(points) == spy.calls
    for pts, jobs in zip(points, spy.batches):
        # theta = [log10 k0, log10 R_p] (the model's keys, then the cell's); a job is
        # (spec, electrode, wave, t, pH, numerics, cell keywords) at its own point
        assert len(jobs) == len(pts) == 2
        for x, job in zip(pts, jobs):
            assert len(job) == 7 and job[6]["R_p_ohm"] == 10.0 ** x[1]


@pytest.mark.slow  # a pool's start-up: 4-8 s under load
def test_mixed_square_per_file_ph_reaches_the_pool():
    """A mixed model with a kinetic square, two files at pH 5 and 8, pKa_ox
    fitted: workers 2 = workers 1 bitwise, and each pooled job carries its file's pH."""
    from test_mixed_laws import EL as MEL
    from test_mixed_laws import LAWS, _cv, _model

    from echemlab import mixed

    truth = _model(LAWS["square_kinetic"])
    wave = _cv()
    t = np.linspace(0.0, surface.duration(wave), 121)
    sweeps = [_sweep_on(mixed.simulate(truth.at_pH(pH), MEL, wave, t_eval=t).current,
                        wave, t, pH) for pH in (5.0, 8.0)]  # fmt: skip
    start = truth.with_value("ads.SQ.pKa_ox", 5.5)
    keys = ["ads.SQ.pKa_ox"]
    serial = _fit(sweeps, start, MEL, keys, workers=1, max_evaluations=2)
    spy = _BatchSpy()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fit, "_run_batch", spy)
        pooled = _fit(sweeps, start, MEL, keys, workers=2, max_evaluations=2)
    _assert_same(pooled, serial)
    assert spy.calls == pooled[1].njev >= 1 and set(spy.jobs) == {2}
    assert [job[4] for job in spy.seen] == [5.0, 8.0] * spy.calls
