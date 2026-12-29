"""The test session itself: one BLAS thread and no nested process pools per xdist worker.

Each xdist worker is a fresh interpreter that imports ``conftest.py`` before any test module,
so the thread-count variables set there are in place before NumPy loads its BLAS. These tests
fail if a pytest plugin or an import reorder starts loading NumPy first with the variables
unset, or if a default ``fit.fit_sweeps`` or ``batch.run`` call starts spawning a pool again.
"""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import conftest
import pytest

from echemlab import batch, engine, fit
from echemlab.config import FitConfig, ReadSpec, to_yaml
from echemlab.params import Chemistry, Electrode, Waveform

PLANAR = Electrode(area_mm2=7.07)
WAVE = Waveform(technique="CV")


def test_numpy_not_imported_before_conftest_with_threads_unset():
    """If NumPy loaded before conftest, every BLAS variable must have come from the caller."""
    caller_set_all = all(v is not None for v in conftest.CALLER_BLAS_THREADS.values())
    # A late setdefault is ignored by an already-loaded BLAS; the caller's own export is not.
    assert caller_set_all or not conftest.NUMPY_IMPORTED_BEFORE_CONFTEST


def test_blas_threads_default_to_one_and_honour_the_caller():
    """Unset variables become 1; a value the caller exported is left as it was."""
    for var in conftest.BLAS_THREAD_VARS:
        caller = conftest.CALLER_BLAS_THREADS[var]
        expected = "1" if caller is None else caller
        assert os.environ[var] == expected, var


def test_xdist_worker_reports_one_cpu():
    """In an xdist worker os.cpu_count() is 1, so default pools get one worker."""
    if not os.environ.get("PYTEST_XDIST_WORKER"):
        pytest.skip("serial run keeps the real cpu count")
    assert os.cpu_count() == 1


class _NoRealPool:
    """Wraps batch's executor factory and fails if it hands out a real process pool."""

    def __init__(self, factory):
        self.factory = factory

    def __call__(self, max_workers=None, *args, **kwargs):
        executor = self.factory(max_workers, *args, **kwargs)
        if isinstance(executor, ProcessPoolExecutor):
            executor.shutdown()
            raise AssertionError(f"batch.run built a real ProcessPoolExecutor({max_workers})")
        return executor


def _children():
    """PIDs of this process's live multiprocessing children."""
    return {p.pid for p in multiprocessing.active_children()}


def _no_pool_fit_one(path, cfg, curve, cycle, check=True, root=None):
    """batch.fit_one stand-in that records which process ran it (`check`: the end-of-fit
    resolution check's switch; `root`: the data folder)."""
    row = {"file": os.path.basename(path), "status": "ok", "pid": os.getpid()}
    return {"row": row, "curves": None, "manifest": None}


def test_default_batch_run_spawns_no_process(tmp_path, monkeypatch):
    """batch.run without workers, at one cpu: every job runs here, no pool, no child process."""
    monkeypatch.setattr(os, "cpu_count", lambda: 1)
    monkeypatch.setattr(batch, "ProcessPoolExecutor", _NoRealPool(batch.ProcessPoolExecutor))
    monkeypatch.setattr(batch, "fit_one", _no_pool_fit_one)
    data = tmp_path / "data"
    data.mkdir()
    for name in ("a.txt", "b.txt", "c.txt"):
        (data / name).write_text("0 0\n1 1\n")
    cfg = FitConfig(
        chemistry=Chemistry(), electrode=PLANAR, waveform=WAVE, fit=["k0_cm_s"],
        read=ReadSpec(potential=0, current=1, current_unit=None, pattern="*.txt"),
    )  # fmt: skip
    before = _children()
    _, table = batch.run(data, to_yaml(cfg), tmp_path / "out")
    assert len(table) == 3 and set(table["pid"]) == {os.getpid()}
    assert _children() <= before


def test_two_batch_workers_still_get_a_real_pool():
    """The test-session executor passes 2+ workers through to a real ProcessPoolExecutor."""
    executor = batch.ProcessPoolExecutor(2)
    try:
        assert isinstance(executor, ProcessPoolExecutor)
    finally:
        executor.shutdown()


def test_default_fit_sweeps_spawns_no_process(monkeypatch):
    """fit.fit_sweeps without workers, two sweeps at one cpu, never builds a process pool."""
    monkeypatch.setattr(os, "cpu_count", lambda: 1)

    def refuse(*args, **kwargs):
        raise AssertionError("fit.fit_sweeps built a ProcessPoolExecutor")

    monkeypatch.setattr(fit, "ProcessPoolExecutor", refuse)
    truth = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3)
    sweeps = []
    for v in (0.05, 0.2):
        wave = replace(WAVE, scan_rate_V_s=v)
        sim = engine.run(truth, PLANAR, wave)
        sweeps.append(fit.Sweep(f"{v} V/s", sim.potential, sim.current, wave))
    before = _children()
    fit.fit_sweeps(sweeps, replace(truth, k0_cm_s=1e-2), PLANAR, ["k0_cm_s"], max_evaluations=2)
    assert _children() <= before
