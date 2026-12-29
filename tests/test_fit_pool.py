"""The fit's process pool is kept between fits.

What is checked: two pooled fits of the same size run on one pool, bitwise equal to
workers=1 and to a fresh pool, across both fit paths; a different size, another factory, a
fit that raised (Stop, the time limit, a rerun), shutdown_pool(), the idle timeout and
POOL_IDLE_S ≤ 0 each leave no kept pool and no live worker; a fit that finds the kept pool
held by another fit runs on a private one; the pool is spawned (the Windows path); a pool
worker exits on its own when its parent is killed, and none survives a normal exit.

Pools here have at most 3 workers (pytest-xdist already gives each worker a core); the
conftest shuts the kept pool down after every test.
"""

import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from echemlab import fit, surface
from echemlab.params import Electrode, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

# fits need least_squares(workers=) for a one-sweep pool; the holder tests run on any scipy
needs_map = pytest.mark.skipif(
    not fit.SCIPY_COLUMN_MAP, reason="scipy < 1.16 has no least_squares(workers=): serial columns"
)

AREA = 1e-6  # m², 1 mm²
EL = Electrode(geometry="planar", area_mm2=AREA * 1e6)
# A reversible Frumkin layer, ~1 ms per simulation: the pool's own cost dominates.
TRUTH = SurfaceModel(couples=(SurfaceCouple(E0=0.05),), Gamma_mol_cm2=2e-11, beta=0.3, lam=0.2)
START = TRUTH.with_value("ET1.E0", 0.03).with_value("S.beta", 0.1).with_value("S.Gamma", 3e-11)
KEYS2 = ["S.Gamma", "ET1.E0"]  # one sweep, two columns: a pool of 2


def _sweeps(model, rates, cdls=None, ppv=300):
    """CVs of a surface model, C_dl added (R_u = 0) or simulated behind R_u."""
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


def _fit(*args, **kw):
    """(outcome, scipy result) of fit_sweeps."""
    sols = []
    real = fit.least_squares

    def spy(*a, **k):
        sols.append(real(*a, **k))
        return sols[-1]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fit, "least_squares", spy)
        out = fit.fit_sweeps(*args, **kw)
    return out, sols[-1]


def _assert_same(a, b):
    """Bitwise equal optimiser results and fit outcomes."""
    (out_a, sol_a), (out_b, sol_b) = a, b
    for attr in ("x", "jac", "fun"):
        a_, b_ = np.asarray(getattr(sol_a, attr)), np.asarray(getattr(sol_b, attr))
        assert (a_.dtype, a_.shape, a_.tobytes()) == (b_.dtype, b_.shape, b_.tobytes()), attr
    assert np.float64(sol_a.cost).tobytes() == np.float64(sol_b.cost).tobytes()
    assert (sol_a.nfev, sol_a.njev) == (sol_b.nfev, sol_b.njev)
    assert out_a.n_evaluations == out_b.n_evaluations
    assert out_a.values.keys() == out_b.values.keys()
    assert np.array_equal(list(out_a.values.values()), list(out_b.values.values()))


class _CountingPool(ProcessPoolExecutor):
    """The fit's pool, recording every one made (the instances, in order)."""

    made: list = []

    def __init__(self, *args, **kwargs):
        """Record, then build the real pool."""
        super().__init__(*args, **kwargs)
        self.workers_seen: dict = {}
        _CountingPool.made.append(self)

    def submit(self, *args, **kwargs):
        """Submit, then note the worker processes (shutdown forgets them)."""
        future = super().submit(*args, **kwargs)
        self.workers_seen.update(self._processes or {})
        return future


@pytest.fixture
def counting(monkeypatch):
    """Pools the fits make, from a fresh count."""
    monkeypatch.setattr(fit, "ProcessPoolExecutor", _CountingPool)
    _CountingPool.made = []
    return _CountingPool.made


def _workers(pool) -> list:
    """Every worker process the pool started (multiprocessing.Process objects), even after
    its shutdown."""
    return list({**pool.workers_seen, **(pool._processes or {})}.values())


def _all_exited(procs, timeout=30.0) -> bool:
    """True once every process has exited (polled; spawn workers end in ~1 s)."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if not any(p.is_alive() for p in procs):
            return True
        time.sleep(0.05)
    return False


def _kept():
    """The kept pool record, or None."""
    return fit._kept


# ------------------------------------------------------------ 1. reuse and parity
@needs_map
@pytest.mark.slow
def test_second_fit_reuses_the_pool_and_is_bitwise_the_serial_fit(counting):
    """An unrelated pooled fit first, then the fit under test on the same pool: one pool
    made, its workers the same processes, the result bitwise workers=1's and a fresh pool's."""
    sweeps = _sweeps(TRUTH, [1.0])
    other = _sweeps(TRUTH.with_value("ET1.E0", 0.0), [0.5])
    serial = _fit(sweeps, START, EL, KEYS2, workers=1, max_evaluations=6)
    assert counting == []  # workers=1: no pool
    fresh = _fit(sweeps, START, EL, KEYS2, workers=2, max_evaluations=6)
    assert len(counting) == 1 and _kept().pool is counting[0] and not _kept().leased
    procs = {p.pid for p in counting[0]._processes.values()}
    _fit(other, START, EL, KEYS2, workers=2, max_evaluations=4)  # an unrelated fit between
    reused = _fit(sweeps, START, EL, KEYS2, workers=2, max_evaluations=6)
    assert len(counting) == 1  # never a second pool
    assert {p.pid for p in counting[0]._processes.values()} == procs
    _assert_same(fresh, serial)
    _assert_same(reused, serial)


@needs_map
@pytest.mark.slow
def test_coupled_and_plain_fits_share_the_kept_pool(counting):
    """Behind R_u (_fit_coupled) and at R_u = 0 (fit_sweeps) a pool of the same size is the
    same pool; the coupled fit on it is bitwise its workers=1 fit."""
    truth = replace(TRUTH, Ru_ohm=400.0)
    sweeps = _sweeps(truth, [2.0], cdls=[3e-8], ppv=100)
    start = replace(truth.with_value("S.Gamma", 2.6e-11), Ru_ohm=400.0)
    kw = dict(max_evaluations=2, cdl_start_uF=0.04)
    serial = _fit(sweeps, start, EL, ["S.Gamma", "Cdl_uF"], workers=1, **kw)
    _fit(_sweeps(TRUTH, [1.0]), START, EL, KEYS2, workers=2, max_evaluations=3)
    assert len(counting) == 1
    pooled = _fit(sweeps, start, EL, ["S.Gamma", "Cdl_uF"], workers=2, **kw)
    assert len(counting) == 1
    _assert_same(pooled, serial)


@needs_map
def test_kept_pool_is_spawned_and_watches_its_parent(counting):
    """Spawn on every OS (the Windows path; no fork of a threaded app), with the initializer
    that ends a worker whose parent is gone."""
    fit.fit_sweeps(_sweeps(TRUTH, [1.0]), START, EL, KEYS2, workers=2, max_evaluations=2)
    pool = counting[0]
    assert pool._mp_context.get_start_method() == "spawn"
    assert pool._initializer is fit._watch_parent


# ------------------------------------------------------------ 2. when a new pool is made
@needs_map
def test_another_size_replaces_the_idle_pool(counting):
    """A fit asking for 3 processes does not run on the kept pool of 2: that one is shut
    down (its workers exit) and the pool of 3 is kept."""
    fit.fit_sweeps(_sweeps(TRUTH, [1.0]), START, EL, KEYS2, workers=2, max_evaluations=2)
    old = _workers(counting[0])
    assert old
    fit.fit_sweeps(_sweeps(TRUTH, [1.0]), START, EL, [*KEYS2, "S.beta"], workers=3,
                   max_evaluations=2)  # fmt: skip
    assert len(counting) == 2 and _kept().pool is counting[1] and _kept().size == 3
    assert _all_exited(old)


@needs_map
def test_another_factory_is_never_given_the_kept_pool(monkeypatch, counting):
    """The kept pool came from the factory of its day: a test (or caller) that replaces
    fit.ProcessPoolExecutor gets a pool from its own."""
    fit.fit_sweeps(_sweeps(TRUTH, [1.0]), START, EL, KEYS2, workers=2, max_evaluations=2)

    class Other(_CountingPool):
        """A different factory."""

    monkeypatch.setattr(fit, "ProcessPoolExecutor", Other)
    fit.fit_sweeps(_sweeps(TRUTH, [1.0]), START, EL, KEYS2, workers=2, max_evaluations=2)
    assert len(counting) == 2 and isinstance(counting[1], Other)


class _Halt(BaseException):
    """Stand-in for Streamlit's stop/rerun exceptions, which do not derive from Exception."""


@needs_map
def test_a_fit_that_raises_drops_its_pool_and_the_next_fit_starts_one(counting):
    """Stop, the time limit and a Streamlit rerun all raise through the fit: the pool is
    shut down at once (no stale simulation can delay the next fit), never kept."""

    def halt(p):
        if p.rounds >= 2:
            raise _Halt

    with pytest.raises(_Halt):
        fit.fit_sweeps(_sweeps(TRUTH, [1.0]), START, EL, KEYS2, workers=2, progress=halt)
    procs = _workers(counting[0])
    assert procs and _kept() is None and _all_exited(procs)
    fit.fit_sweeps(_sweeps(TRUTH, [1.0]), START, EL, KEYS2, workers=2, max_evaluations=2)
    assert len(counting) == 2 and _kept().pool is counting[1]


@needs_map
@pytest.mark.slow
def test_a_stopped_coupled_fit_drops_its_pool(counting):
    """The coupled path (behind R_u) releases the same way: a stop drops the pool."""
    truth = replace(TRUTH, Ru_ohm=400.0)
    sweeps = _sweeps(truth, [2.0], cdls=[3e-8], ppv=100)
    start = replace(truth.with_value("S.Gamma", 2.6e-11), Ru_ohm=400.0)

    def halt(p):
        if p.rounds >= 2:
            raise _Halt

    with pytest.raises(_Halt):
        fit.fit_sweeps(sweeps, start, EL, ["S.Gamma", "Cdl_uF"], workers=2, progress=halt,
                       cdl_start_uF=0.04)  # fmt: skip
    procs = _workers(counting[0])
    assert procs and _kept() is None and _all_exited(procs)


@needs_map
def test_the_time_limit_drops_the_pool_too(counting):
    """FitStopped (the limit) ends the fit by an exception: same as Stop."""
    with pytest.raises(fit.FitStopped):
        fit.fit_sweeps(_sweeps(TRUTH, [1.0]), START, EL, KEYS2, workers=2, time_limit_s=1e-9)
    assert _kept() is None and _all_exited(_workers(counting[0]))


@needs_map
def test_a_broken_pool_is_never_reused(counting):
    """A kept pool whose worker died between fits is replaced, not handed out."""
    fit.fit_sweeps(_sweeps(TRUTH, [1.0]), START, EL, KEYS2, workers=2, max_evaluations=2)
    for proc in _workers(counting[0]):
        proc.kill()
    deadline = time.monotonic() + 30
    while not counting[0]._broken and time.monotonic() < deadline:  # the manager notices
        time.sleep(0.05)
    assert counting[0]._broken
    out = fit.fit_sweeps(_sweeps(TRUTH, [1.0]), START, EL, KEYS2, workers=2, max_evaluations=2)
    assert out.n_evaluations > 0 and len(counting) == 2


# ------------------------------------------------------------ 3. shutdown, idle, exit
@needs_map
def test_shutdown_pool_ends_the_workers_and_is_idempotent(counting):
    """shutdown_pool() leaves no kept pool and no live worker; twice is harmless."""
    fit.fit_sweeps(_sweeps(TRUTH, [1.0]), START, EL, KEYS2, workers=2, max_evaluations=2)
    procs = _workers(counting[0])
    fit.shutdown_pool()
    fit.shutdown_pool()
    assert _kept() is None and _all_exited(procs)


@needs_map
def test_idle_pool_shuts_itself_down(monkeypatch, counting):
    """No fit for POOL_IDLE_S: the timer shuts the pool down and its workers exit."""
    monkeypatch.setattr(fit, "POOL_IDLE_S", 0.3)
    fit.fit_sweeps(_sweeps(TRUTH, [1.0]), START, EL, KEYS2, workers=2, max_evaluations=2)
    procs = _workers(counting[0])
    assert procs  # the timer may already have fired under load: no check on _kept here
    deadline = time.monotonic() + 30
    while _kept() is not None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert _kept() is None and _all_exited(procs)


@needs_map
def test_an_old_timer_never_shuts_a_pool_in_use(monkeypatch, counting):
    """A timer armed for an idle spell that ended is void: the pool leased since stays."""
    monkeypatch.setattr(fit, "POOL_IDLE_S", 3600.0)
    fit.fit_sweeps(_sweeps(TRUTH, [1.0]), START, EL, KEYS2, workers=2, max_evaluations=2)
    stamp = _kept().stamp
    pool = fit._lease_pool(2)  # a fit holds it now
    assert pool is counting[0]
    fit._expire(stamp)  # the old idle spell's timer fires
    assert _kept() is not None and _kept().pool is pool
    fit._release_pool(pool, True)
    fit._expire(stamp)  # still the old stamp: a new idle spell started at the release
    assert _kept() is not None


def test_a_replaced_pools_timer_never_shuts_its_successor(monkeypatch, counting):
    """Regression (found by this file under xdist): stamps restarted at each new pool, so
    the timer of a pool since shut down could match its successor's idle stamp and shut it
    down early. Stamps now come from one counter."""
    monkeypatch.setattr(fit, "POOL_IDLE_S", 3600.0)
    first = fit._lease_pool(2)
    fit._release_pool(first, True)
    old_stamp = _kept().stamp
    fit.shutdown_pool()
    second = fit._lease_pool(2)  # the same history: leased, then given back
    fit._release_pool(second, True)
    fit._expire(old_stamp)  # the first pool's timer fires
    assert _kept() is not None and _kept().pool is second


class _FakePool:
    """A pool with no processes, for the holder's bookkeeping alone."""

    def __init__(self, *args, fail_shutdown=False, **kwargs):
        """Accept the pool's arguments."""
        self.fail_shutdown, self.closed = fail_shutdown, False

    def shutdown(self, wait=True, *, cancel_futures=False):
        """Record, or raise as a broken executor might."""
        self.closed = True
        if self.fail_shutdown:
            raise KeyboardInterrupt


def _threads_down_to(n: int, timeout: float = 30.0) -> bool:
    """True once at most n threads are alive (cancelled timers end when next scheduled)."""
    end = time.monotonic() + timeout
    while threading.active_count() > n and time.monotonic() < end:
        time.sleep(0.05)
    return threading.active_count() <= n


def test_lease_release_cycles_leave_no_timer_threads(monkeypatch):
    """Every release armed a timer and none was cancelled, so rapid
    fits piled up live timer threads; now a lease (or shutdown) cancels its idle timer."""
    monkeypatch.setattr(fit, "ProcessPoolExecutor", _FakePool)
    monkeypatch.setattr(fit, "POOL_IDLE_S", 3600.0)
    before = threading.active_count()
    for _ in range(50):
        fit._release_pool(fit._lease_pool(2), True)
    assert _threads_down_to(before + 1)  # the last idle spell's timer only
    fit.shutdown_pool()
    assert _threads_down_to(before)


def test_a_failing_replacement_shutdown_strands_no_lease(monkeypatch):
    """The new pool was registered as leased before the replaced one
    was shut down; if that shutdown raised, the caller never got a pool to release and the
    holder stayed leased for good. Now the old one is shut down first."""
    monkeypatch.setattr(fit, "POOL_IDLE_S", 3600.0)
    monkeypatch.setattr(fit, "ProcessPoolExecutor", lambda *a, **k: _FakePool(fail_shutdown=True))
    fit._release_pool(fit._lease_pool(2), True)  # kept, idle; its shutdown will raise
    with pytest.raises(KeyboardInterrupt):
        fit._lease_pool(3)  # replaces it
    assert _kept() is None  # nothing left leased
    monkeypatch.setattr(fit, "ProcessPoolExecutor", _FakePool)
    pool = fit._lease_pool(3)
    assert _kept().pool is pool and _kept().leased
    fit._release_pool(pool, True)


def test_a_timer_that_cannot_start_drops_the_pool(monkeypatch):
    """No thread for the idle timer: the pool is shut down, never kept without one."""
    monkeypatch.setattr(fit, "ProcessPoolExecutor", _FakePool)

    def no_thread(self):
        raise RuntimeError("can't start new thread")

    pool = fit._lease_pool(2)
    monkeypatch.setattr(threading.Timer, "start", no_thread)
    fit._release_pool(pool, True)
    assert _kept() is None and pool.closed


@needs_map
def test_no_kept_pool_when_the_idle_time_is_zero(monkeypatch, counting):
    """POOL_IDLE_S ≤ 0: one pool per fit, as without the kept pool."""
    monkeypatch.setattr(fit, "POOL_IDLE_S", 0.0)
    fit.fit_sweeps(_sweeps(TRUTH, [1.0]), START, EL, KEYS2, workers=2, max_evaluations=2)
    assert _kept() is None and _all_exited(_workers(counting[0]))


def test_shutdown_while_a_fit_holds_the_pool_waits_for_its_release(counting):
    """shutdown_pool() from another thread never pulls the pool from under a running fit;
    the pool is shut down when that fit gives it back."""
    pool = fit._lease_pool(2)
    fit.shutdown_pool()
    assert _kept().pool is pool and pool.submit(int, "7").result() == 7  # still running
    fit._release_pool(pool, True)
    assert _kept() is None and _all_exited(_workers(pool))


# ------------------------------------------------------------ 4. concurrent fits
@needs_map
def test_a_fit_finding_the_pool_held_gets_a_private_one(counting):
    """Two Streamlit sessions: while one fit holds the kept pool, another fit runs on a
    private pool, shut down at its end; the kept pool is untouched, the fit the serial one."""
    sweeps = _sweeps(TRUTH, [1.0])
    serial = _fit(sweeps, START, EL, KEYS2, workers=1, max_evaluations=4)
    held = fit._lease_pool(2)  # the other session's fit
    pooled = _fit(sweeps, START, EL, KEYS2, workers=2, max_evaluations=4)
    assert len(counting) == 2 and _kept().pool is held and _kept().leased
    assert _all_exited(_workers(counting[1]))  # the private pool is gone
    assert held.submit(int, "3").result() == 3
    fit._release_pool(held, True)
    _assert_same(pooled, serial)


@needs_map
@pytest.mark.slow
def test_two_fits_in_threads_both_give_the_serial_fit(monkeypatch, counting):
    """Two fits at once from two threads, made to overlap (both hold a lease before either
    simulates): one runs on the kept pool, the other on a private pool that is shut down
    at its end; both are the serial fit, and afterwards the kept pool is idle. (No
    monkeypatch inside the threads: its undo would race.)"""
    sweeps = _sweeps(TRUTH, [1.0])
    serial = fit.fit_sweeps(sweeps, START, EL, KEYS2, workers=1, max_evaluations=4)
    leased, both = [], threading.Barrier(2, timeout=120)
    real_lease = fit._lease_pool

    def lease(n):
        pool = real_lease(n)
        leased.append((pool, fit._kept is not None and fit._kept.pool is pool))
        try:
            both.wait()  # neither fit starts before the other holds its pool
        except BaseException:
            fit._release_pool(pool, False)  # the fit never got it: release here
            raise
        return pool

    monkeypatch.setattr(fit, "_lease_pool", lease)
    out, errors = [None, None], []

    def run(k):
        try:
            out[k] = fit.fit_sweeps(sweeps, START, EL, KEYS2, workers=2, max_evaluations=4)
        except BaseException as exc:  # reported below, not lost in the thread
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(k,)) for k in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    for o in out:
        assert o.n_evaluations == serial.n_evaluations
        assert np.array_equal(list(o.values.values()), list(serial.values.values()))
        assert np.array_equal(list(o.errors.values()), list(serial.errors.values()))
    (pool_a, kept_a), (pool_b, kept_b) = leased
    assert pool_a is not pool_b and sorted([kept_a, kept_b]) == [False, True]
    kept, private = (pool_a, pool_b) if kept_a else (pool_b, pool_a)
    assert _kept() is not None and _kept().pool is kept and not _kept().leased
    assert _workers(private) and _all_exited(_workers(private))


# ------------------------------------------------------------ 5. no orphans
_CHILD = textwrap.dedent(
    """
    import os, signal, sys, time
    from echemlab import fit

    if __name__ == "__main__":
        pool = fit._lease_pool(2)
        list(pool.map(time.sleep, [0.3, 0.3]))  # both workers up
        fit._release_pool(pool, True)  # kept, idle
        with open(sys.argv[2], "w") as f:
            f.write(" ".join(str(p) for p in pool._processes))
        if sys.argv[1] == "kill":
            os.kill(os.getpid(), signal.SIGKILL)  # no atexit, no shutdown: only the watch
    """
)


def _pid_alive(pid: int) -> bool:
    """True while a process with this pid exists (reaped by init once orphaned)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # reused by another user's process: not ours any more
        return False
    return True


def _child_pids(tmp_path, how: str) -> list[int]:
    """Worker pids of a kept pool in a child interpreter that then exits (`how`). Output to
    files, not pipes: a surviving worker would hold a pipe open and hang the wait."""
    script, out, err = tmp_path / "child.py", tmp_path / "pids.txt", tmp_path / "err.txt"
    script.write_text(_CHILD)
    with open(err, "w") as stderr:
        cmd = [sys.executable, str(script), how, str(out)]
        here = os.path.dirname(os.path.dirname(__file__))
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=stderr, timeout=120, cwd=here)
    pids = [int(p) for p in out.read_text(encoding="utf-8").split()] if out.exists() else []
    assert len(pids) == 2, err.read_text(encoding="utf-8")
    return pids


def _gone(pids, timeout=30.0) -> bool:
    """True once none of the pids is alive."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if not any(_pid_alive(p) for p in pids):
            return True
        time.sleep(0.1)
    return False


def _gone_or_killed(pids) -> bool:
    """_gone(pids); whatever survives is killed, so a failing test leaks no process."""
    try:
        return _gone(pids)
    finally:
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):  # gone already (or not ours)
                pass


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="pid probes by os.kill(pid, 0): POSIX only")
def test_no_worker_outlives_a_normal_exit(tmp_path):
    """An app that exits with a kept idle pool leaves no worker behind."""
    assert _gone_or_killed(_child_pids(tmp_path, "exit"))


@pytest.mark.slow
@pytest.mark.skipif(
    not hasattr(signal, "SIGKILL"), reason="POSIX kill; Windows uses the same watch"
)
def test_workers_exit_when_their_parent_is_killed(tmp_path):
    """SIGKILL of the app (nothing runs at exit): each worker sees its parent's sentinel and
    exits by itself, instead of waiting on its queue forever."""
    assert _gone_or_killed(_child_pids(tmp_path, "kill"))
