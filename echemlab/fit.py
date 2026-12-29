"""
fit.py — extract transport and kinetic parameters from experimental curves.

Routes:
- `fit_sweeps`: global numerical fit of one or more CV/LSV recorded on the same system
  (typically a scan-rate series). echem-lab's native core (engine.run) simulates every
  sweep for trial parameters and scipy least_squares moves the
  *shared* parameters (k0, alpha, D, E0, k_chem) until all simulated currents match the
  measured ones at once. Fitting several scan rates together is what separates k0 from D:
  on a single CV they trade off against each other.
  The model can also be a surface.SurfaceModel (adsorbed layer or finite film): same
  global fit, simulated by surface.py. For a layer, a scan-rate series is what separates
  ks from alpha and Gamma from C_dl. A mixed.MixedModel (a surface layer, species in
  solution and exchanges between them, one shared R_u) is a fourth kind, run by mixed.py
  on the native engine; its area is held (Γ and c both scale with it).
- `fit_voltammogram`: the same for a single file.
- `fit_cottrell_transient`: closed-form Cottrell fit of a planar CA step.

Double-layer capacitance: each sweep gets its own C_dl (i_c = C_dl·dE/dt), solved
exactly by linear least squares inside every residual evaluation (variable
projection) instead of being an extra optimiser parameter. It is linear, so this is
exact, and it keeps the cost of an N-file fit independent of N in the optimiser.
With a model whose R_u > 0 (surface: Roullier & Laviron 1983; solution: R_u in the native
core's boundary) the double layer is charged through R_u too, so C_dl does not
enter linearly: each sweep's C_dl is then an optimiser variable (log-scaled,
"Cdl_uF[name]" in warnings and correlations) and its σ comes from the full covariance.
A background the model does not contain (background.Background) adds a few linear
terms solved with C_dl in the same projection; its windows' points join the fitted ones.
A constant phase element (background.CPE) can replace C_dl (behind R_u too, on surface, solution and
mixed models; its Q per sweep, or one shared, and α become optimiser variables):
its Q is projected per sweep as C_dl is (or once for all sweeps, share_Q) on the column
background.cpe_column, and its exponent α ("CPE.alpha") is one shared optimiser variable,
or held. The "Cdl_uF" fit name switches the capacitive term on, whichever its kind.
An R_u law and R_p (elements.CellResistance) ride beside the model as the CPE
does: their keys ("Ru.R_red", "Ru.R_ox", "Ru.E_s", "Ru.w", "R_p"; elements.CELL_KEYS) are
optimiser variables after the model's, never model fields. A law is a drop across R_u, so
its fit is the coupled one (C_dl per sweep an optimiser variable); R_p without R_u keeps
the projection (its current E/R_p is part of each trial's simulation).

Inputs:  measured arrays in SI (V, A, s) plus starting parameter objects.
Outputs: FitOutcome with shared values, 1σ errors from the Jacobian, and per-sweep
         SweepFit records (capacitance, quality, best simulated current).
"""

from __future__ import annotations

import atexit
import inspect
import itertools
import logging
import math
import multiprocessing
import os
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, wait
from dataclasses import dataclass, field, replace
from functools import partial
from multiprocessing.connection import wait as wait_sentinels
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares

from . import (
    analytical,
    convergence,
    deltaep,
    engine,
    lumping,
    mixed,
    provenance,
    solution,
    surface,
)
from . import background as bgm
from . import grid as grid_mod
from .elements import CELL_KEYS, CellResistance
from .mechanism import SECOND_ORDER_KINDS, SIMPLE_KEYS, MechanismSpec, bounds_for, from_chemistry
from .mixed import MixedModel
from .params import CM2_S_TO_M2_S, MM2_TO_M2, Chemistry, Electrode, Numerics, Waveform
from .surface import SurfaceModel

# Simple-mode (E/EC/EC') names; any MechanismSpec uses its own param_keys() instead
# ("ET1.k0", "C1.pKa", "D.all"...). Bounds and log scaling come from mechanism.BOUNDS:
# log for k0, k and D because they span decades and a linear step would stall at one end.
SHARED = list(SIMPLE_KEYS)
# Relative finite-difference step for the Jacobian. scipy's default (~1e-8) moves E0 by
# ~10 nV, below the ODE solver's own tolerance noise, so the gradient is noise and the
# fit stalls where it started; 1e-4 (0.1 mV in E0, 0.02 % in log k) is well resolved.
DIFF_STEP = 1e-4
# The p perturbed points of one finite-difference Jacobian are simulated as one batch in
# the fit's process pool. scipy evaluates those points through least_squares' map-like
# `workers` argument (new in scipy 1.16): the step rule and the bound flip stay scipy's own.
# Older scipy has no such argument and keeps serial columns.
SCIPY_COLUMN_MAP = "workers" in inspect.signature(least_squares).parameters
# While a batch runs, the fit wakes this often to report progress and check Stop and the time
# limit; a running simulation cannot be cut.
BATCH_POLL_S = 0.5
# The pool outlives its fit, so a series of fits (the app's "each" cycles, a refit after
# a changed start value) pays its start-up once (measured 1.1-2 s per fit, ~10 % of a coupled
# surface fit with 3 free parameters on one sweep). An idle pool is shut down after this
# many seconds: each worker holds ~200 MB once it has run a simulation (measured, macOS),
# up to cpu_count of them. 0 or less: no kept pool, one per fit.
POOL_IDLE_S = 120.0
# Every fit pool is spawned, on any OS: the Windows path everywhere, and no fork of a threaded
# process (Streamlit) that would also freeze this module's state into a kept pool.
POOL_CONTEXT = multiprocessing.get_context("spawn")
# Windows' ProcessPoolExecutor refuses more than 61 workers (its wait on process handles is
# capped at 64, less its own); a larger request, or os.cpu_count() on a 62+-core machine,
# raised ValueError there (seen on Windows).
MAX_POOL_WORKERS = 61 if sys.platform == "win32" else None


def pool_cap(n: int) -> int:
    """n processes, or fewer where the OS caps a process pool (Windows: 61)."""
    return n if MAX_POOL_WORKERS is None else min(n, MAX_POOL_WORKERS)


CAPACITANCE = "Cdl_uF"  # per sweep, solved by projection, never an optimiser variable
# ... except behind an uncompensated resistance, where C_dl is coupled: then one optimiser
# variable per sweep, key "Cdl_uF@<index>", log10 of µF between these bounds (1 pF on a
# microelectrode to 1 F of a porous film).
CDL_COUPLED_UF = (1e-6, 1e6)
# Start of a coupled C_dl. Behind R_u the drop u relaxes as du/dt = dE/dt - (u/R_u - i_F)/C
# (surface._ohmic_layer): away from the peaks a time constant τ = R_u·C. The projection
# on the R_u = 0 start curves is ≤ 0 whenever the start model's peaks overshoot the data
# (Γ from defaults, say), and the 10 pF clip then gave τ ~ ns against a sweep of seconds:
# Radau crawled (measured 9 s per sweep at 10 pF vs 0.26 s at 1 µF, kinetic layer, 200 Ω),
# and every Jacobian column re-ran it (a 7-sweep fit with free R_u: >45 min).
# So a projection below the floor is replaced by the data's capacitive band (_band_cdl),
# and no start goes below the floor. µF cm⁻²: the low end of measured double layers
# (HOPG basal plane ~1-3; metals and other carbons 5-50).
CDL_START_FLOOR_UF_CM2 = 1.0
CDL_BAND_FRACTION = 0.1  # outer fraction of the window span at each edge read as the band
# Identifiability. The Jacobian is column-normalised first, so these are unit-free.
# Forward differences with DIFF_STEP = 1e-4 leave a noise floor near 1e-5 in the relative
# singular values (measured: 1.1e-5 and 1.2e-5 for an exactly degenerate pair of
# interaction coefficients). Below RANK_RTOL = 10× that floor a direction cannot be told
# from noise, and its σ would anyway exceed 10⁴ × that of the best-determined direction.
RANK_RTOL = 1e-4
# An estimate closer than this fraction of its bound range to a bound has stopped there,
# even when least_squares does not mark the bound active.
BOUND_RTOL = 1e-4
NULL_LOADING = 0.1  # a parameter with |component| above this in a null direction is in it
CORR_WARN = 0.99  # |correlation| above this is reported: the pair is nearly degenerate
# Background terms and C_dl (column-normalised, on the fitted points): below this relative
# singular value they cannot be told apart. Not RANK_RTOL: on one sweep direction C_dl and a
# constant background differ only at the turning point, where np.gradient's dE/dt dips,
# which leaves 0.02 for a 1000-point CV (measured); identifiable designs give ≥ 0.38.
BG_RANK_RTOL = 0.05
FITTABLE = [*SHARED, CAPACITANCE]
# Every fit ends with the resolution check unless told otherwise,
# scripts included: fit_sweeps(resolution_check=None) reads this at call time. The test
# suite sets it False (tests/conftest.py) except under @pytest.mark.resolution_check.
RESOLUTION_CHECK = True
# Electrode area as a fit parameter (planar electrodes only: a disc or cylinder of a given
# radius has its area fixed by that radius). mm², from a microelectrode to a large plate.
AREA_KEY = "E.area_mm2"
AREA_BOUNDS = (True, 1e-4, 1e4)
CONC_KEY = "S.c_mM"


def _model(model):
    """A loaded network file as the model it is (a MechanismSpec, a SurfaceModel
    or a MixedModel), any other model as given: fit.py reads a network through the same view
    as every other reader."""
    # model_file imports config, which imports this module: imported here
    from .model_file import as_model

    return as_model(model)


def fit_keys(model, equilibrium: str = "lumped") -> list[str]:
    """Every key fit_sweeps accepts for a MechanismSpec or SurfaceModel (simple Chemistry:
    FITTABLE): the model's param_keys(), the electrode area, the analyte concentration of a
    solution model, and C_dl. A MixedModel holds its area (see check_scale_keys).
    `equilibrium` (Numerics.equilibrium) reaches a MechanismSpec's param_keys.
    A network file (model_file.NetworkFile) gives its model's keys."""
    model = _model(model)
    if isinstance(model, Chemistry):  # a simple-mode network names the form's keys
        return list(FITTABLE)
    if isinstance(model, MixedModel):
        return [*model.param_keys(), CAPACITANCE]
    if isinstance(model, SurfaceModel):
        return [*model.param_keys(), AREA_KEY, CAPACITANCE]
    return [*model.param_keys(equilibrium), CONC_KEY, AREA_KEY, CAPACITANCE]


def check_scale_keys(model, keys: list[str]) -> None:
    """Refuse two parameters that the current depends on only through their product.

    Proven structural degeneracies only: for a mechanism with
    no second-order step, the area A and the bulk concentration C are both pure scale
    factors of the current, so only A·C is determined, with or without R_u (the same A·C
    gives the same current, hence the same i·R_u). On a surface, A and Γ likewise act only
    through A·Γ. Other pairs (A or C with D, say) can be identifiable — through radial
    diffusion, a known k0 (the shape depends on k0/√D) or second-order kinetics (kC) — or
    not; the fit's correlation and identifiability warnings report those case by case.
    Keys are model keys.
    """
    if AREA_KEY not in keys:
        return
    if isinstance(model, MixedModel):
        raise ValueError(
            "the area of a mixed model is held at its given value: coverages and "
            "concentrations both scale with it, so fit them with the geometric area fixed"
        )
    if isinstance(model, SurfaceModel):
        if "S.Gamma" in keys:
            raise ValueError(
                "E.area_mm2 and S.Gamma enter a surface current only as A·Γ (area × "
                "coverage): fit one of them and hold the other at a measured value"
            )
        return
    second_order = any(c.kind in SECOND_ORDER_KINDS for c in model.chemistry)
    if CONC_KEY in keys and not second_order:
        raise ValueError(
            "E.area_mm2 and S.c_mM enter the current only as A·C (area × concentration): "
            "fit one of them and hold the other at a measured value"
        )


def _electrode_with(electrode: Electrode, keys: list[str], theta: np.ndarray) -> Electrode:
    """The electrode with a fitted area applied (unchanged when the area is not fitted)."""
    if AREA_KEY not in keys:
        return electrode
    x = theta[keys.index(AREA_KEY)]
    return replace(electrode, area_mm2=float(10.0**x), disc_radius_mm=None)


def _get(spec, electrode: Electrode, key: str) -> float:
    """Current value of a model key, or of the electrode area."""
    return electrode.area_mm2 if key == AREA_KEY else spec.get(key)


# Memory for the simulation cache of fit_sweeps (one entry = every sweep's current); a
# hard bound: larger entries are not cached at all.
CACHE_BYTES = 64 * 2**20


@dataclass
class Sweep:
    """One measured CV/LSV and the waveform it was recorded with."""

    name: str
    potential: np.ndarray
    current_A: np.ndarray
    wave: Waveform
    time_s: np.ndarray | None = None
    pH: float | None = None  # per-file pH for a pH series; None uses the mechanism's own
    # Fit window (E_low, E_high) in V: only points inside it enter the residual, C_dl and
    # the statistics. The whole sweep is still simulated, since a CV depends on its history.
    # On every segment: the same as `windows` holding this window for each one.
    window: tuple[float, float] | None = None
    # Segments fitted, numbered 1, 2, ... in recording order (deltaep.segment_bounds on the
    # potential cut to the programmed waveform); None = every one. A segment left out is
    # simulated but not fitted, like a point outside the window.
    segments: tuple[int, ...] | None = None
    # A window per segment, {segment: (E_low, E_high)} in V; a segment without one is fitted
    # whole. Applied together with `window`. A window of a segment not fitted is ignored.
    windows: dict[int, tuple[float, float]] | None = None
    # A background the model does not contain, fitted with it (background.Background): its
    # windows' points join the fitted ones, its terms are solved with C_dl. None = none.
    background: bgm.Background | None = None
    # Cycles of the same programme recorded before this sweep, when it is one cycle cut from
    # a multi-cycle file (batch `cycles: each` or k). The simulation starts from rest
    # at the cut; only a CPE column keeps the memory of those cycles (bgm.cpe_column).
    cycles_before: int = 0


@dataclass
class SweepFit:
    """Per-sweep outcome of a fit."""

    name: str
    scan_rate_V_s: float
    potential: np.ndarray
    measured_A: np.ndarray
    simulated_A: np.ndarray
    cdl_uF: float
    cdl_err_uF: float  # conditional on the shared parameters: a lower bound
    rmse_A: float
    r2: float
    # Which points entered the fit (segment chosen and inside its window) and the segment
    # number of every point; n_points = fitted.sum().
    fitted: np.ndarray | None = None
    segment: np.ndarray | None = None
    n_points: int = 0
    # The fitted background over the whole sweep (A, without the constant C_dl·dE/dt) and
    # its coefficients (background.basis labels); None without a background. The corrected
    # data are measured_A − background_A, the corrected model simulated_A − background_A.
    background_A: np.ndarray | None = None
    background_coef: dict[str, float] | None = None
    # With a CPE: its Q in µF s^(α−1) and the conditional σ; cdl_uF is then NaN.
    cpe_Q_uF: float | None = None
    cpe_Q_err_uF: float | None = None
    # For peak_charge.py: the parts of simulated_A over the whole sweep, kept where the
    # fit computes them (R_u = 0 only): the model's faradaic current (A; with R_p its E/R_p
    # is in it) and the capacitive term (A; C_dl·dE/dt, or Q·ψ_α with a CPE), so
    # simulated_A = faradaic_A + capacitive_A + background_A. time_s: the sweep's time axis
    # (s, from 0). None behind R_u, where the parts are not separable, and for a pulse fit
    # (its datum is a difference of samples, not a current to integrate).
    faradaic_A: np.ndarray | None = None
    capacitive_A: np.ndarray | None = None
    time_s: np.ndarray | None = None


@dataclass
class FitOutcome:
    """Result of a fit: shared values in lab units, 1σ errors, quality, per-sweep detail."""

    values: dict[str, float]
    errors: dict[str, float]
    rmse_A: float
    r2: float
    n_evaluations: int
    success: bool
    message: str
    simulated_current: np.ndarray | None = None
    sweeps: list[SweepFit] = field(default_factory=list)
    # Identifiability diagnostics: parameters with σ = NaN are explained here.
    warnings: list[str] = field(default_factory=list)
    correlation: dict[str, dict[str, float]] | None = None
    # What the fitted model assumed (surface.describe: regime, assumptions, cite); the
    # values above hold only under these assumptions.
    model: dict | None = None
    n_points: int = 0  # points in the residual, over every sweep: what the dof count
    # The capacitance fitted, when it is a CPE: kind, α, whether α was fitted, share_Q,
    # Q's unit and background.CPE_NOTES. None for the double layer (records unchanged).
    capacitance: dict | None = None
    # The cell's R_u law and R_p, when given: its record at the fitted values and
    # the keys fitted (their values and σ are in `values` / `errors`). None without one.
    resistance: dict | None = None
    # The resolution check at the best fit: convergence.fit_record (each dataset rerun
    # once at Numerics.refined(), its table and verdict, the global verdict) or
    # convergence.not_checked (turned off, a model it does not cover, a refined run that
    # failed). The fit manifest's numerics.convergence block.
    convergence: dict | None = None


@dataclass(frozen=True)
class FitProgress:
    """State of a running fit, passed to fit_sweeps' progress callback after each round.

    A round simulates every sweep once. least_squares does not count the rounds of its
    finite-difference Jacobian in max_evaluations, so a fit can take up to about
    max_rounds = max_evaluations × (1 + number of optimiser variables) rounds.
    best_rms is the root mean square of the weighted residual (each sweep divided by its
    own peak current) at the best point so far; best_values holds that point in lab units.
    """

    rounds: int
    max_rounds: int
    elapsed_s: float
    best_rms: float
    best_values: dict[str, float]


class FitStopped(RuntimeError):
    """A fit stopped before it converged (time limit); carries the best point so far."""

    def __init__(self, reason: str, progress: FitProgress | None):
        super().__init__(reason)
        self.progress = progress


class _Tracker:
    """Best point, rounds and elapsed time of a fit; reports and enforces the time limit."""

    def __init__(self, spec, keys, labels, max_rounds, progress, time_limit_s):
        self.spec, self.keys, self.labels = spec, list(keys), list(labels)
        self.max_rounds, self.progress, self.limit = max_rounds, progress, time_limit_s
        self.t0 = time.monotonic()
        self.best: FitProgress | None = None

    def values(self, theta: np.ndarray) -> dict[str, float]:
        """theta back in lab units (C_dl variables of a coupled fit are log10 µF)."""
        out = {}
        for k, (lab, x) in enumerate(zip(self.labels, theta)):
            if k < len(self.keys):
                is_log = _bounds(self.spec, self.keys[k])[0]
            else:
                is_log = True
            out[lab] = float(10**x if is_log else x)
        return out

    def update(self, rounds: int, theta: np.ndarray, resid: np.ndarray,
               extra: dict[str, float] | None = None) -> None:  # fmt: skip
        """Called after each residual; may raise FitStopped, or whatever progress raises.

        extra: values solved outside the optimiser at this point (the projected C_dl of
        each sweep, µF), kept with the best point so its residual can be reproduced.
        """
        rms = float(np.sqrt(np.mean(resid**2))) if resid.size else math.nan
        if self.best is None or not rms >= self.best.best_rms:  # NaN never beats a number
            vals = {**self.values(np.asarray(theta, float)), **(extra or {})}
        else:
            vals, rms = self.best.best_values, self.best.best_rms
        self.best = FitProgress(rounds, self.max_rounds, time.monotonic() - self.t0, rms, vals)
        self._report_and_check(rounds)

    def poll(self, rounds: int) -> None:
        """A round that gave no residual (a trial outside the model's region): report the
        unchanged best point and enforce the time limit, so Stop and the limit still act."""
        elapsed = time.monotonic() - self.t0
        if self.best is not None:
            self.best = replace(self.best, rounds=rounds, elapsed_s=elapsed)
        else:
            self.best = FitProgress(rounds, self.max_rounds, elapsed, math.nan, {})
        self._report_and_check(rounds)

    def _report_and_check(self, rounds: int) -> None:
        """Call the progress callback, then raise FitStopped past the time limit."""
        if self.progress is not None:
            self.progress(self.best)
        if self.limit is not None and self.best.elapsed_s > self.limit:
            raise FitStopped(
                f"time limit of {self.limit:g} s reached after {rounds} rounds", self.best
            )


@dataclass
class _Prepared:
    """A sweep cut to its programmed waveform, with the arrays the residual needs."""

    name: str
    wave: Waveform
    t: np.ndarray
    E: np.ndarray
    cur: np.ndarray
    dEdt: np.ndarray
    scale: float
    pH: float | None
    w: np.ndarray  # bool: point fitted (its segment chosen, inside the windows)
    seg: np.ndarray  # segment number of every point (deltaep.segment_index)
    bg: bgm.Background | None = None
    basis: np.ndarray | None = None  # background columns, every point (background.basis)
    bg_labels: list[str] = field(default_factory=list)
    bgw: np.ndarray | None = None  # bool: inside a background window
    # CPE columns by α: {α: (ψ_α, background basis on ψ_α)}, a few recent ones
    cpe_cache: dict = field(default_factory=dict)
    cycles_before: int = 0  # Sweep.cycles_before


class _SimCache:
    """Insertion-ordered cache of simulated currents, bounded by entries and by bytes.

    An entry larger than max_bytes is never stored; after each insertion the oldest
    entries go until both bounds hold, so the stored arrays never exceed max_bytes.
    """

    def __init__(self, max_entries: int, max_bytes: int):
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self.entries: dict[bytes, list[np.ndarray]] = {}
        self.nbytes = 0

    def get(self, tag: bytes) -> list[np.ndarray] | None:
        """Stored currents for this parameter vector, or None."""
        return self.entries.get(tag)

    def put(self, tag: bytes, value: list[np.ndarray]) -> None:
        """Store, unless the entry alone exceeds max_bytes; evict oldest to fit."""
        size = sum(a.nbytes for a in value)
        if size > self.max_bytes or tag in self.entries:
            return
        self.entries[tag] = value
        self.nbytes += size
        while len(self.entries) > self.max_entries or self.nbytes > self.max_bytes:
            old = self.entries.pop(next(iter(self.entries)))
            self.nbytes -= sum(a.nbytes for a in old)


def _pool_size(workers: int | None, n_sweeps: int, batch: int) -> int:
    """Processes of a fit's pool: one per simulation of its largest batch.

    batch: the simulations of one Jacobian; only scipy ≥ 1.16 runs them together, older
    scipy keeps one process per sweep.
    """
    largest = max(n_sweeps, batch if SCIPY_COLUMN_MAP else 0)
    return pool_cap(min(largest, workers or os.cpu_count() or 1))


def _watch_parent() -> None:
    """Pool worker initializer: exit when the process that started the pool is gone.

    A kept pool waits idle between fits; if the app is killed (SIGKILL, a closed Windows
    console) nothing shuts it down, and its workers would wait on their queue forever. The
    parent's sentinel (a pipe on POSIX, a process handle on Windows) becomes ready when the
    parent exits, normally or not; a daemon thread waits on it and ends the worker.
    """
    parent = multiprocessing.parent_process()
    if parent is None:  # not started by multiprocessing: nothing to watch
        return

    def watch():
        wait_sentinels([parent.sentinel])
        os._exit(0)  # the parent is gone: no one can read a result

    threading.Thread(target=watch, name="echemlab-parent-watch", daemon=True).start()


@dataclass
class _KeptPool:
    """The pool kept between fits: its size, the factory that made it, and whether a
    fit holds it now. `stamp` takes a new value from one process-wide counter at every
    lease and release, so an idle timer armed for an earlier idle spell, of this pool or of
    one it replaced, never shuts down a pool that has been used since."""

    pool: object
    size: int
    factory: object
    leased: bool = True
    stamp: int = field(default_factory=lambda: next(_STAMPS))
    drop: bool = False  # shutdown_pool() asked while leased: shut down at release
    timer: threading.Timer | None = None  # the idle spell's timer, cancelled when it ends

    def stop_timer(self) -> None:
        """Cancel the idle timer, so obsolete timer threads do not pile up."""
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None


_POOL_LOCK = threading.Lock()
_STAMPS = itertools.count(1)  # never reused: a fresh pool's stamps differ from a replaced one's
_kept: _KeptPool | None = None
_pools_closed = False  # set at interpreter exit: no pool is kept after that


def _usable(pool) -> bool:
    """False for a pool that broke (a worker died) or was shut down."""
    return not getattr(pool, "_broken", False) and not getattr(pool, "_shutdown_thread", False)


def _close(pool) -> None:
    """Shut a fit pool down: queued simulations cancelled, running ones finished."""
    pool.shutdown(cancel_futures=True)


# A pool worker runs one simulation at a time, but each loaded OpenBLAS with a thread (and a
# buffer) per CPU: 14 workers × 14 threads on a 14-CPU laptop, and under memory pressure a
# worker died with "OpenBLAS error: Memory allocation still failed" and the fit with
# BrokenProcessPool (seen on Windows). The tests
# already run with one BLAS thread (conftest). A spawned worker reads these at its numpy
# import, from the environment it inherits; this process's own BLAS, loaded already, keeps
# its threads. A value the user set is kept.
BLAS_THREAD_VARS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS")  # fmt: skip


def single_thread_blas_for_workers() -> None:
    """One BLAS thread in every process spawned from now on, unless the user chose."""
    for var in BLAS_THREAD_VARS:
        os.environ.setdefault(var, "1")


def _lease_pool(n_workers: int):
    """A pool of n_workers processes for one fit, None for a serial fit (n_workers ≤ 1).

    The kept pool when it is idle, of this size, from the current factory
    (`ProcessPoolExecutor`, which tests replace) and usable; else a new one, kept in its
    place unless another fit holds the kept one (two Streamlit sessions at once): that fit
    gets a private pool, shut down at its release. Results never depend on which.
    """
    global _kept
    if n_workers <= 1:
        return None
    factory = ProcessPoolExecutor
    with _POOL_LOCK:
        k = _kept
        stale = None
        if k is not None and not k.leased:
            k.stop_timer()
            if k.size == n_workers and k.factory is factory and _usable(k.pool) and not k.drop:
                k.leased, k.stamp = True, next(_STAMPS)
                return k.pool
            stale, _kept = k.pool, None  # replaced below
    # the replaced pool is shut down before the new one exists, outside the lock: if its
    # shutdown raises, nothing is leased yet that no one would release
    if stale is not None:
        _close(stale)
    single_thread_blas_for_workers()
    with _POOL_LOCK:
        keep = _kept is None and POOL_IDLE_S > 0 and not _pools_closed
        pool = factory(n_workers, mp_context=POOL_CONTEXT, initializer=_watch_parent)
        if keep:
            _kept = _KeptPool(pool, n_workers, factory)
    return pool


def _release_pool(pool, kept_ok: bool) -> None:
    """Give a fit's pool back. kept_ok (the fit returned normally): the kept pool goes idle
    and its timer starts; otherwise (Stop, the time limit, a rerun, an error) it is shut
    down (queued simulations cancelled) and dropped, so no simulation of a stopped fit delays
    the next one and a broken pool is never reused. A private pool is always shut down."""
    global _kept
    if pool is None:
        return
    with _POOL_LOCK:
        k = _kept
        if k is not None and k.pool is pool:
            busy = getattr(pool, "_pending_work_items", None)  # a map left running: drop
            idle = kept_ok and not k.drop and not _pools_closed and POOL_IDLE_S > 0
            idle = idle and _usable(pool) and not busy
            if idle:
                stamp = next(_STAMPS)
                timer = threading.Timer(POOL_IDLE_S, _expire, args=(stamp,))
                timer.daemon = True  # never holds the interpreter's exit for the timeout
                try:
                    timer.start()
                except RuntimeError:  # no thread to be had: drop the pool, never keep it untimed
                    idle = False
            if idle:
                k.leased, k.stamp, k.timer = False, stamp, timer
                return
            _kept = None
    _close(pool)


def _expire(stamp: int) -> None:
    """Idle timer: shut the kept pool down if nothing leased it since the timer was armed."""
    global _kept
    with _POOL_LOCK:
        k = _kept
        if k is None or k.leased or k.stamp != stamp:
            return
        k.timer = None  # this one, already firing
        _kept = None
    _close(k.pool)


def shutdown_pool() -> None:
    """Shut down the process pool kept between fits, now; idempotent.

    A pool a running fit holds is shut down when that fit ends instead. The pool shuts
    itself down after POOL_IDLE_S idle seconds and at interpreter exit anyway; this is for
    callers (tests, an app) that want its processes gone sooner.
    """
    global _kept
    with _POOL_LOCK:
        k = _kept
        if k is None:
            return
        if k.leased:
            k.drop = True
            return
        k.stop_timer()
        _kept = None
    _close(k.pool)


@atexit.register
def _close_at_exit() -> None:
    """No pool kept after exit starts; the idle one shut down (concurrent.futures' own exit
    handler has usually stopped its workers already)."""
    global _pools_closed
    with _POOL_LOCK:
        _pools_closed = True
    shutdown_pool()


def _run_batch(pool: ProcessPoolExecutor, fn, jobs: list, poll: Callable[[], None]) -> list:
    """Every job of a Jacobian batch at once; each slot holds its result or the exception
    its job raised, so the residual of that point re-raises it in scipy's order.

    Waits in BATCH_POLL_S slices and calls poll() between them: Stop and the time limit act
    while the batch runs; whatever poll raises leaves the remaining futures to the fit's
    pool shutdown (cancel_futures=True).
    """
    futures = [pool.submit(fn, job) for job in jobs]
    pending = set(futures)
    while pending:
        _, pending = wait(pending, timeout=BATCH_POLL_S)
        if pending:
            poll()
    return [f.exception() or f.result() for f in futures]


class _ColumnMap:
    """The map-like least_squares calls with the perturbed points of a Jacobian.

    With a pool, `batch(points)` first simulates every point's sweeps at once and returns
    the hand-off {cache tag: currents or exception}; the residual is then evaluated at each
    point in scipy's order, in this process, and reads the hand-off before simulating
    itself. So _Tracker, progress, the cache and the out-of-region penalty run exactly as
    in serial columns, and the hand-off holds the whole batch even when the cache's byte
    bound would evict part of it. `active` tells the coupled path that a residual is a
    column, which never updates the E_eff warm start.
    """

    def __init__(self, pool: ProcessPoolExecutor | None, batch: Callable[[list], dict]):
        self.pool, self.batch = pool, batch
        self.active = False
        self.handoff: dict = {}

    def __call__(self, fun, points):
        """Residuals at the points, in order (scipy calls this as workers(fun, iterable)).

        A generator: the batch and the residuals run as scipy iterates, outside scipy's
        MapWrapper call, which would replace any TypeError raised inside by a message
        about the map's signature.
        """
        return self._evaluate(fun, list(points))

    def _evaluate(self, fun, points: list):
        """Run the batch, then yield each point's residual; state reset however it ends."""
        self.active = True
        try:
            if self.pool is not None:
                self.handoff = self.batch(points)
            for x in points:
                yield fun(x)
        finally:
            self.active = False
            self.handoff = {}


def _least_squares(residual, x0, bounds, max_nfev: int, columns: _ColumnMap, jac=None):
    """least_squares as both fit paths run it: trf, x_scale="jac", 2-point steps of DIFF_STEP.

    The one place where the Jacobian's source is set: `jac` None is scipy's own forward
    differences, whose perturbed points go to `columns` where scipy accepts a map (≥ 1.16),
    else one by one; a callable is the sensitivity Jacobian (_SensJacobian), chosen
    by each fit path with _sens_choice.
    """
    extra = {"workers": columns} if SCIPY_COLUMN_MAP else {}
    if jac is not None:
        extra["jac"] = jac
    return least_squares(residual, x0, bounds=bounds, max_nfev=max_nfev, x_scale="jac",
                         diff_step=DIFF_STEP, **extra)  # fmt: skip


# ------------------------------------------------------------ Jacobian by sensitivities
# A run on the native core can also return the
# derivative of its current with respect to each fit key (solution.simulate(sens_keys=)),
# which gives the fit's Jacobian without its p perturbed simulations:
# - eager: once chosen, every base residual of the fit (not a finite-difference point) runs
#   with sensitivities and caches them by the same tag as its currents, so the Jacobian at
#   the accepted point reads the cache and simulates nothing;
# - log keys by the chain rule (θ = log10 value: ∂/∂θ = ln 10 · value · ∂/∂value);
# - the projected C_dl and background (R_u = 0) are linear and do not depend on the model
#   keys, so r = (I − P)(f − cur)/scale gives ∂r/∂θ = (I − P)·∂f/∂θ/scale exactly, P the
#   projection on the columns the projection kept (C_dl dropped where held at 0);
# - keys the core does not answer (and a fitted CPE α) stay forward differences, scipy's
#   own step rule (_fd_steps), their points in the pool's batch: a mixed Jacobian.
# The routes (_simulate_sens_route) are solution models on the native engine on a CV/LSV
# ramp, surface layers and films on the core, mixed models, and every model's staircase, CA
# and pulse. Refused before a probe (_sens_refusal): an R_u law, R_p, a CPE behind R_u,
# charge data, lumped groups, and surface runs that reach no core (old paths, closed forms,
# the negligible-drop shortcut).
# Selection (_sens_choice): FIT_SENSITIVITIES "off" never, "on" whenever a key is answered,
# "auto" (default) by cost. A probe at the start point runs every sweep plain and with
# sensitivities, and sensitivities are taken when (ρ − 1)·S + B_fd < B: ρ the cost ratio of
# the sensitivity run to the plain one, S sweeps, B the batch of a difference Jacobian, B_fd
# that of the keys left to differences. The probe's plain currents serve the start
# residual, its sensitivities the first Jacobian: one extra run per sweep, once per fit.
# The rule weighs the total work of a Jacobian, never its wall on the pool: a fit gives the
# same result for any number of workers, even if a pool is sometimes slower. (Weighing
# walls, ⌈n/W⌉ on W workers, and skipping the probe when W ≥ B would give workers=1
# sensitivities and a pool as large as the batch differences: two optimiser paths.) Every
# worker count probes and chooses as workers=1 does; the pool only runs the same
# simulations at once. Its cost: a pool may take sensitivities where differences would take
# one wall (ρ ≤ 4 walls per Jacobian against 1, measured ratios), and a fit with W ≥ B that
# keeps differences pays the probe's one extra round.
#
# ρ is counted, not timed (the same fit makes the same choice, bit for bit, whatever the
# machine's load or its workers). _sens_work weighs the runs' own counts in
# right-hand-side evaluations: plain work nfev + SENS_COST_LU·nlu + SENS_COST_STEP·steps;
# the sensitivities' extra SENS_COST_STAGE per stage Jacobian (with its ∂f/∂p) +
# SENS_COST_ITERATION·p per corrector iteration + (SENS_COST_HOLD + SENS_COST_HOLD_KEY·p)
# per exact-hold solve. Calibrated once on the CPU
# ratios of 26 native runs, median of 3, load 6–12: the solution cases of test_sensitivities
# (CASES), solution programmes on ODE legs (bv-ca, nernst-ca, bv-swv-ru, bv-swv-ru-cdl) and
# four fit probes (two-sweep E⁰, k⁰, D fits with C_dl per sweep; one-sweep k⁰, D fits with
# a sloping capacitance or with a linear background); log rms 0.07, the fit
# probes within 6 %. The exact-hold pair is an upper envelope of five staircase and SWV runs
# (their counts do not tell a Nernst projection from a BV hold: a least-squares pair left the Nernst
# staircase at ρ 3.9 against 4.7 measured), so a hold errs toward differences, which are
# never wrong: the Nernst staircase's ρ ≈ 5 at p = 3 goes to differences even serially.
# The holds are weighed by their own counts (hold_nlu; a Nernst row's reduced holds,
# reduced_nlu, at the envelope pair, affine holds at SENS_COST_AFFINE_HOLD*), and a caller's
# block adds its dparams and output-time work (_block_work), calibrated on 17 route runs
# (log rms 0.10).
#
# BDF on class (c) (solution.AUTO_INTEGRATOR: no algebraic rows, no per-row rtol or block
# states): "auto" runs a class (c) plain run on BDF, which has no sensitivities, so the
# sensitivity run stays on MassMatrixRadau and is not the plain run bit for bit. The probe
# logs the integrator and counts of every plain run (solution.run_log). A sweep whose plain
# runs were all MassMatrixRadau is compared bit for bit; any other sweep only has to have its
# sensitivity run on MassMatrixRadau (the invariant: that run is MassMatrixRadau's plain
# run). Both arms are weighed in MassMatrixRadau work, β = Σ W_plain / Σ W_MMR over the start
# point's sweeps (W_plain by the integrator that ran: a BDF run is nfev +
# SENS_COST_BDF_LU·nlu + SENS_COST_BDF_STEP·steps; W_MMR the sensitivity run's plain work):
# sensitivities on MassMatrixRadau cost ρ·S + B_fd per Jacobian (the difference columns
# left run on MassMatrixRadau too, pinned: full cost, not β·B_fd), differences on the plain
# runs' integrator β·(S + B), i.e. sensitivities when (ρ − β)·S + B_fd < β·B, which at
# β = 1 (every plain run on MassMatrixRadau, β then set, not computed) is the rule above,
# bit for bit. A fit that takes sensitivities runs every plain run on MassMatrixRadau from
# then on (solution.auto_pinned), so its residual and its Jacobian come from one integrator;
# one that keeps differences runs on "auto" (BDF on class (c)) throughout. β, like ρ, is
# counted, so the choice does not depend on the worker count. On the four fit probes above β is
# 0.48–0.57 and ρ 2.0–2.4: differences on BDF.
# FIT_INTEGRATOR pins every plain run of a fit instead ("MassMatrixRadau": the rule without
# the BDF arm; tests whose subject is the sensitivity machinery). The pin is read in the fit's
# process and travels with every task (_pinned), so it reaches spawned pool workers and a
# pool kept from an earlier fit, which neither a monkeypatch of solution nor an environment
# variable read at a worker's start would.
FIT_SENSITIVITIES = "auto"
FIT_INTEGRATOR = "auto"
FIT_INTEGRATORS = ("auto", "MassMatrixRadau")
SENS_MODES = ("auto", "on", "off")
SENS_CDL_KEY = "Cdl_uF"  # the core's key of a C_dl behind R_u (mass parameter)
# the counted cost model (section comment), in right-hand-side evaluations; fitted values
# rounded to two digits, the exact-hold pair an envelope
SENS_COST_LU = 3.3  # an LU factorisation of the plain run (or an exact hold's solve)
SENS_COST_STEP = 8.0  # an accepted step's own work besides its RHS and LU (error, output)
SENS_COST_STAGE = 7.2  # a corrector stage: its Jacobian and ∂f/∂p (3 per step)
SENS_COST_ITERATION = 0.96  # a corrector iteration, per key (p-column solves, products)
SENS_COST_HOLD = 12.0  # a reduced (Nernst-row) hold's solve with sensitivities, extra
SENS_COST_HOLD_KEY = 0.5  # the same, per key (also any hold of counts without hold_nlu)
# From the holds' own counts (hold_nlu, reduced_nlu) and 17 route runs
SENS_COST_AFFINE_HOLD = 5.0  # an affine (BV, layer) hold's solve with sensitivities, extra
SENS_COST_AFFINE_HOLD_KEY = 0.92  # the same, per key
SENS_COST_BLOCK_FP = 1.6  # a stage's ∂f/∂p, per key the caller's block owns (its dparams)
SENS_COST_BLOCK_OUT = 9.5  # an output time of a block that owns a key (its current's s)
SENS_COST_CALLER_OUT = 2.3  # an output time of any caller's block (its current read off s)
# A BDF plain run's work (section comment), fitted on the CPU ratio BDF /
# MassMatrixRadau of 14 class (c) runs, median of 3 (a_lu 5.2, b_step 4.2, log rms 0.07;
# MMR's pair reused for BDF: 0.26)
SENS_COST_BDF_LU = 5.2  # a BDF LU factorisation (its Newton matrix)
SENS_COST_BDF_STEP = 4.2  # a BDF accepted step's own work besides its RHS and LU
MMR = "MassMatrixRadau"
_LOG = logging.getLogger(__name__)


def _sens_refusal(job: tuple, coupled: bool) -> str | None:
    """Why this sweep's run cannot return sensitivities for the fit (None: it can).

    job: the tuple _simulate (coupled False) or _simulate_coupled (True) takes. A route
    that runs the core but answers no key passes here and is found by the probe (its
    columns NaN: differences)."""
    spec, el, wave = job[:3]
    numerics = job[7] if coupled else job[5]
    cell = job[8] if coupled and len(job) > 8 else (job[6] if not coupled and len(job) > 6
                                                     else {})  # fmt: skip
    if cell:
        return "an R_u law or R_p"
    if coupled and isinstance(job[5], tuple):
        return "a CPE behind R_u"
    programme = wave.technique == "CA" or not wave.is_ramp
    if wave.technique == "CA" and wave.observation == "charge":
        return "a chronocoulometry fit (charge data)"
    if not programme and wave.technique not in ("CV", "LSV"):
        return f"a {wave.technique} fit"
    if isinstance(spec, SurfaceModel):
        return _surface_sens_refusal(spec.at_pH(job[4]), el, wave, job[5] if coupled else 0.0)
    if isinstance(spec, MixedModel):
        return None  # mixed models run on the core only (the solution's keys)
    resolved = engine.resolve(spec, job[4], numerics.equilibrium)
    if numerics.equilibrium == "algebraic" and any(c.fast for c in resolved.chemistry):
        # equilibrium rows (sweeps and programmes alike, native whatever numerics.engine): the
        # core refuses sens_keys there (solution._CoreSens), and lumping below would refuse
        # what only the rows run (Marcus on a form): differences
        return "fast steps as equilibrium rows (no sensitivities through them)"
    if lumping.reduce(resolved).groups:  # no probe
        return "lumped fast steps: the run's keys are the lumped forms'"
    return None


def _surface_sens_refusal(model: SurfaceModel, el: Electrode, wave: Waveform,
                          cdl: float) -> str | None:  # fmt: skip
    """Why surface.simulate's run of this layer or film returns no sensitivities, judged as
    its routing does (no law, R_p or CPE here): the closed forms, the negligible-drop
    shortcut and the old paths (held classes) run no core. None: the core."""
    area = engine.electrode_area_m2(el)
    film = model.tau_film_s is not None
    if wave.technique == "CA" or not wave.is_ramp:
        if model.Ru_ohm == 0 and model.reversible and not film:
            return "a Nernstian layer's closed form (no core run)"
        return None
    ohmic = model.Ru_ohm > 0
    if ohmic and surface.ohmic_negligible(model, area, wave, cdl):
        return "the negligible-drop shortcut (an R_u = 0 run plus R_u·C_dl charging)"
    c_row = cdl if ohmic else 0.0
    if surface._on_core(model, None, area, wave, c_row):
        return None
    if surface._film_on_core(model, None, area, wave, c_row):
        return None
    return "an old surface path (a held class or a closed form: no core run)"


# a mixed model's solution keys the core answers and its blocks do not read: transfers'
# E⁰, k⁰, α and chemical rates. A layer's rate cap reads the bulk and D
# (LawLayerBlock._channel_rate), so D.* and S.c_mM stay differenced (the core
# cannot add the block's share to its own). The layer's own keys: _core_key
MIXED_SENS_KEYS = {"ET": ("E0", "k0", "alpha"), "C": ("k", "kb")}


def _core_key(spec, key: str) -> str | None:
    """The core's key for a fit key, or None when the run cannot answer it: a
    surface's own keys are its block's (same names, a film's too) but not the
    area (the block's own scale); a mixed model's `sol.<key>` is the solution's own,
    MIXED_SENS_KEYS only, and its layer's keys (ads.*, X<j>.*, S.Gamma_max) those its
    LawLayerBlock answers, or its FilmBlock/DevFilmBlock for a film with loss to
    solution (mixed.layer_owns_key)."""
    if key == SENS_CDL_KEY:
        return key
    if isinstance(spec, SurfaceModel):  # the film blocks answer their keys too
        return None if key == AREA_KEY else key
    if isinstance(spec, MixedModel):
        if key == "S.Ru_ohm":
            return key
        if not key.startswith("sol."):
            # the layer's own keys its LawLayerBlock answers, or its film block
            # (FilmBlock, DevFilmBlock), exactly: a key it cannot answer would send
            # a fit to a probe that answers nothing, two counted rounds
            return key if mixed.layer_owns_key(spec, key) else None
        head, _, attr = key[4:].partition(".")
        kind = head.rstrip("0123456789")
        ok = head[len(kind) :].isdigit() and attr in MIXED_SENS_KEYS.get(kind, ())
        return key[4:] if ok else None
    return key


def _keys_alone(spec, keys: list[str], theta: np.ndarray, pHs) -> np.ndarray:
    """Per model key: True when moving its optimiser variable moves the run's own key, and
    nothing else, in the spec the run takes (resolved at each sweep's pH, lumped).

    The core differentiates the run's spec key by key; the fit moves its variables through
    _apply and the resolution. Where they differ the sensitivity is not the column: two
    fitted keys that overlap (D.all with D.Ox: _apply sets D.Ox last, so D.all moves the
    others only), a rate the pH resolution also writes elsewhere (a protonation's k into
    its kb), a bulk re-equilibrated by a moved constant. Those keys
    are differenced. A one-step probe, so conservative where the spec stores a value
    rescaled (S.c_mM over several bulk species: refused for a rounding, differenced) and
    not a proof: a partial overlap whose step lands on another key's value (D.all at
    unequal D) passes here and is refused by the core itself."""
    out = np.ones(len(keys), bool)
    base = _apply(spec, keys, theta)
    if isinstance(spec, (SurfaceModel, MixedModel)):
        return _keys_alone_model(spec, keys, theta, base)
    runs = {pH: lumping.reduce(engine.resolve(base, pH)).spec for pH in set(pHs)}
    for j, key in enumerate(keys):
        if key == AREA_KEY:  # the electrode's own field (planar): nothing else reads it
            continue
        step = np.array(theta, float)
        step[j] += 1e-3
        moved = _apply(spec, keys, step)
        try:
            want = moved.get(key)
            # the variable must move the spec at all: a later key that overwrites it (D.Ox
            # before D.all) leaves it as it was, whatever the step, and its column is 0
            # (a value test could coincide with the overwrite)
            if moved == base:
                out[j] = False
                continue
            for pH, run in runs.items():
                after = lumping.reduce(engine.resolve(moved, pH)).spec
                if run.get(key) != base.get(key) or after != run.with_value(key, want):
                    out[j] = False
        except (KeyError, ValueError, AttributeError, TypeError):
            out[j] = False
    return out


def _keys_alone_model(spec, keys: list[str], theta: np.ndarray, base) -> np.ndarray:
    """_keys_alone for a surface or mixed model: the variable moves its own key and
    nothing else in the model (_apply); a pH reaches only a square (whose keys no block
    answers) and each run checks its key's value (_simulate_sens, _same_value)."""
    out = np.ones(len(keys), bool)
    for j, key in enumerate(keys):
        if key == AREA_KEY:
            out[j] = False
            continue
        step = np.array(theta, float)
        step[j] += 1e-3
        moved = _apply(spec, keys, step)
        try:
            out[j] = moved != base and moved == base.with_value(key, moved.get(key))
        except (KeyError, ValueError, AttributeError, TypeError):
            out[j] = False
    return out


def _simulate_sens(args: tuple) -> tuple:
    """(what _simulate or _simulate_coupled returns, ∂current/∂key (n_t, len(keys)), NaN in
    the columns of keys not answered, the run's work as _sens_work counts it or None) of
    one sweep; module-level for the pool.

    args: (job, coupled, keys). The run is engine.run's own for a native solution sweep
    (resolve, lumping, solution.simulate with the charge, _native_averaged), with
    sens_keys: its current is the plain run's bit for bit (counts and current
    equal on and off; the probe checks it). The averaged faradaic part is differentiated
    as it is formed, Δ(∂q_F)/Δt over the same bins. A key whose value the resolution
    changed (a pH shift) is left unanswered: its derivative would be the resolved key's.
    """
    job, coupled, keys = args
    spec, el, wave, t, pH = job[:5]
    cdl, numerics = (job[5], job[7]) if coupled else (0.0, job[5])
    if isinstance(spec, (SurfaceModel, MixedModel)) or not wave.is_ramp:
        return _simulate_sens_route(job, coupled, keys)
    # a CA of currents is engine.run's sampled native run (no charge rows, no average;
    # its programme route differs in the last digits)
    step = wave.technique == "CA"
    numerics.validate()
    wave.validate(float(spec.Ru_ohm))
    lumped = lumping.reduce(engine.resolve(spec, pH))
    d = np.full((len(t), len(keys)), np.nan)
    if lumped.groups:  # the run's keys are the lumped forms', not the fit's
        plain = _simulate_coupled(job) if coupled else _simulate(job)
        return plain, d, None
    sim = solution.simulate(lumped.spec, el, wave, t, cdl, numerics, charge=not step,
                            sens_keys=tuple(keys))  # fmt: skip
    sens = sim.sens
    if step:
        for k, key in enumerate(sens.keys):
            if key == SENS_CDL_KEY or _same_value(spec, lumped.spec, el, key):
                d[:, keys.index(key)] = sens.current[:, k]
        work = _sens_work(sim)
        if not coupled:
            return sim.current, d, work
        return (sim.current, sim.potential_eff, sim.metadata.get("ohmic_drop")), d, work
    if sens.keys and sens.faradaic is not None and sens.charge_at is not None:
        dcur = sens.current - sens.faradaic
        edges = surface._interval_edges(sim.time, wave)
        if edges is None:  # one output time: sampled, as _native_averaged leaves it
            dcur = sens.current
        else:
            _, back, lo, hi = edges
            # the first bin from q(0⁻), as the run's own average (ChargeReader.__call__)
            q = sens.charge_at.charges(np.concatenate([lo, hi]), start=True)[0]
            dq = q[lo.size :] - q[: lo.size]
            dcur = dcur + (dq / (hi - lo)[:, None])[back.ravel()]
        for k, key in enumerate(sens.keys):
            if key == SENS_CDL_KEY or _same_value(spec, lumped.spec, el, key):
                d[:, keys.index(key)] = dcur[:, k]
    out = engine._native_averaged(sim, wave)
    work = _sens_work(sim)
    if not coupled:
        return out.current, d, work
    return (out.current, out.potential_eff, out.metadata.get("ohmic_drop")), d, work


def _simulate_sens_route(job: tuple, coupled: bool, keys) -> tuple:
    """_simulate_sens through the layers, films, mixed and programme routes: the
    plain run's own call (surface.simulate, mixed.simulate, engine._run_programme as
    engine.run makes it) with the core's keys (_core_key); the route returns the
    derivative of its own current (averaged, observed, picked) as `sens`. A route that
    runs no core (an old path, a closed form) returns none: every column NaN, work None."""
    spec, el, wave, t, pH = job[:5]
    cdl, numerics = (job[5], job[7]) if coupled else (0.0, job[5])
    core = {k: _core_key(spec, k) for k in keys}
    ask = tuple(dict.fromkeys(c for c in core.values() if c is not None))
    d = np.full((len(t), len(keys)), np.nan)
    if isinstance(spec, SurfaceModel):
        run = spec.at_pH(pH)
        cap = {"Cdl_F": cdl} if coupled else {}
        res = surface.simulate(run, engine.electrode_area_m2(el), wave, t_eval=t, **cap,
                               sens_keys=ask)  # fmt: skip
        plain = (res.current, None, res.metadata.get("ohmic_drop")) if coupled else res.current
    elif isinstance(spec, MixedModel):
        run = spec.at_pH(pH)
        cap = {"Cdl_F": cdl} if coupled else {}
        res = mixed.simulate(run, el, wave, t_eval=t, numerics=numerics, **cap, sens_keys=ask)
        plain = (res.current, None, None) if coupled else res.current
    else:  # a solution model's staircase, CA or pulse: engine.run's programme branch
        numerics.validate()
        wave.validate(float(spec.Ru_ohm))
        lumped = lumping.reduce(engine.resolve(spec, pH))
        if lumped.groups:  # the run's keys are the lumped forms', not the fit's
            return (_simulate_coupled(job) if coupled else _simulate(job)), d, None
        refusal = engine.native_refusal(spec, el, wave)
        if refusal:  # the plain run raises it, as engine.run words it
            return (_simulate_coupled(job) if coupled else _simulate(job)), d, None
        run = lumped.spec
        res = engine._run_programme(run, el, wave, t, cdl, numerics, sens_keys=ask)
        plain = (res.current, res.potential_eff, res.metadata.get("ohmic_drop")) if (
            coupled) else res.current  # fmt: skip
    sens = res.sens
    if sens is None:
        return plain, d, None
    for j, key in enumerate(keys):
        c = core[key]
        if c in sens.keys and (key == SENS_CDL_KEY or _same_value(spec, run, el, key)):
            d[:, j] = sens.current[:, sens.keys.index(c)]
    counts = sens.stats.get("integrator")
    return plain, d, _sens_work_of(counts, sens.stats, len(sens.keys))


def _same_value(fitted, run, el: Electrode, key: str) -> bool:
    """True when the run's spec holds the fit's own value of a key (resolution left it)."""
    try:
        return _get(fitted, el, key) == _get(run, el, key)
    except (KeyError, ValueError, AttributeError):
        return False


def _probe_sens(args: tuple) -> tuple:
    """(plain result, what _simulate_sens returns, runs) of one sweep at the start point:
    the plain run checks the sensitivity run's current, the latter's work gives the cost
    ratio _sens_choice weighs (counted, never timed). runs: {"plain": the
    integrators the plain run's core runs ran on, "sens": the sensitivity run's, "work":
    the plain run's work by its own integrators (_plain_work_of)}."""
    job, coupled, _ = args
    with solution.run_log() as plain_log:
        plain = _simulate_coupled(job) if coupled else _simulate(job)
    with solution.run_log() as sens_log:
        sens = _simulate_sens(args)
    runs = {"plain": tuple(r.get("method") for r in plain_log),
            "sens": tuple(r.get("method") for r in sens_log),
            "work": _plain_work_of(plain_log)}  # fmt: skip
    return plain, sens, runs


def _plain_work_of(log: list[dict]) -> float | None:
    """A plain run's work in right-hand-side evaluations, summed over its core runs, each by
    its own integrator's counted model (BDF: SENS_COST_BDF_*; else MassMatrixRadau's,
    which scipy's Radau matches step for step); None when a count is missing."""
    total = 0.0
    for r in log:
        if not all(k in r for k in ("nfev", "nlu", "steps")):
            return None
        lu, step = ((SENS_COST_BDF_LU, SENS_COST_BDF_STEP) if r.get("method") == "BDF"
                    else (SENS_COST_LU, SENS_COST_STEP))  # fmt: skip
        total += int(r["nfev"]) + lu * int(r["nlu"]) + step * int(r["steps"])
    return total


def _on_mmr(probe: tuple) -> bool:
    """True when every core run of the probe's plain run was MassMatrixRadau (or it ran no
    core): its current is then the sensitivity run's, bit for bit."""
    return all(m == MMR for m in probe[2]["plain"])


def _on_integrator(pin: str | None, fn: Callable, job):
    """fn(job) with "auto" pinned to `pin` (None: solution.AUTO_INTEGRATOR); module-level,
    so a pool pickles it with the pin."""
    with solution.auto_pinned(pin):
        return fn(job)


def _pinned(fn: Callable, pin: str | None) -> Callable:
    """fn with the fit's integrator pin, for a pool's tasks and serial calls alike."""
    return partial(_on_integrator, pin, fn)


def _fit_pin() -> str | None:
    """The pin a fit starts with: FIT_INTEGRATOR's, None for "auto" (the table)."""
    if FIT_INTEGRATOR not in FIT_INTEGRATORS:
        raise ValueError(f"FIT_INTEGRATOR must be one of {', '.join(FIT_INTEGRATORS)}")
    return None if FIT_INTEGRATOR == "auto" else FIT_INTEGRATOR


def _sens_work(sim) -> tuple[float, float] | None:
    """(the plain run's work, the sensitivities' extra work) of a run with sensitivities, in
    right-hand-side evaluations, from its counts (cost model in the section comment); None
    when a count is missing or the plain work is not positive.

    The integrator's counts (sim.metadata["integrator"]) are the plain run's: sensitivities
    do not steer the steps (asserted on and off). The corrector's own counts
    (Sensitivities.stats) give the extra work. Exact holds (a staircase's Talbot solves)
    report their solves in nlu, and apart as hold_nlu, so a run mixing holds and ODE legs
    weighs each by its own count."""
    if sim.sens is None:
        return None
    return _sens_work_of(sim.metadata.get("integrator"), sim.sens.stats, len(sim.sens.keys))


def _sens_work_of(counts: dict | None, stats: dict, p: int) -> tuple[float, float] | None:
    """_sens_work from the plain run's integrator counts, the corrector's stats and the
    number of answered keys p (a route keeps the counts in stats["integrator"])."""
    counts = counts or {}
    needed = (("nfev", "nlu", "steps"), ("stage_jacobians", "iterations", "steps"))
    if not all(k in counts for k in needed[0]) or not all(k in stats for k in needed[1]):
        return None
    nlu = int(counts.get("nlu", 0))
    plain = (int(counts.get("nfev", 0)) + SENS_COST_LU * nlu
             + SENS_COST_STEP * int(counts.get("steps", 0)))  # fmt: skip
    if "hold_nlu" in counts:  # the holds' own solves, counted apart
        reduced = float(counts.get("reduced_nlu", 0))
        affine = float(counts["hold_nlu"]) - reduced
    else:  # counts without hold_nlu: the holds' share of legs and steps, at the envelope
        holds = int(stats.get("exact_legs", 0))
        reduced = nlu * holds / (holds + int(stats.get("steps", 0))) if holds else 0.0
        affine = 0.0
    extra = (SENS_COST_STAGE * int(stats.get("stage_jacobians", 0))
             + SENS_COST_ITERATION * p * int(stats.get("iterations", 0))
             + (SENS_COST_HOLD + SENS_COST_HOLD_KEY * p) * reduced
             + (SENS_COST_AFFINE_HOLD + SENS_COST_AFFINE_HOLD_KEY * p) * affine
             + _block_work(stats, p))  # fmt: skip
    return (float(plain), float(extra)) if plain > 0 else None


def _block_work(stats: dict, p: int) -> float:
    """The caller's block's share of the sensitivities' extra work: its dparams at
    every stage, per key it owns, and its current's derivative at every output time (any
    caller's block reads its current off s there; one that owns keys differentiates its
    own terms too). Sensitivities.stats' stage_fp, block, block_keys, outputs; 0 without
    them."""
    keys, out = int(stats.get("block_keys", 0)), int(stats.get("outputs", 0))
    work = SENS_COST_CALLER_OUT * out if stats.get("block") else 0.0
    if keys:
        work += (SENS_COST_BLOCK_FP * keys * int(stats.get("stage_fp", 0))
                 + SENS_COST_BLOCK_OUT * out)  # fmt: skip
    return work


def _sens_choice(probes: list, answered: np.ndarray, fd_cost: Callable, n_sweeps: int,
                 batch: int) -> tuple[bool, dict]:  # fmt: skip
    """(use sensitivities, record) from the start point's probes (section comment).

    probes: _probe_sens's per sweep; answered: bool per optimiser column, True where every
    sweep's run answers it; fd_cost(mask) the simulations a difference batch of those
    columns runs. ρ = 1 + Σ extra work / Σ plain work over the sweeps (_sens_work), β the
    plain runs' work over MassMatrixRadau's (1 when every plain run was MassMatrixRadau):
    pure functions of the runs' counts, so the same fit chooses the same on any
    machine and any number of workers: the costs are total simulations, never walls on a
    pool."""
    record = {"mode": FIT_SENSITIVITIES, "answered": int(answered.sum())}
    mmr = [_on_mmr(p) for p in probes]
    same = all(np.array_equal(_current_of(p[0]), _current_of(p[1][0]))
               for p, m in zip(probes, mmr) if m)  # fmt: skip
    if not same:  # the sensitivity run is not the plain run: never trust its Jacobian
        return False, {**record, "reason": "sensitivity run differs from the plain run"}
    # a plain run on another integrator: the sensitivity run must be MassMatrixRadau's own
    if not all(p[2]["sens"] and all(s == MMR for s in p[2]["sens"])
               for p, m in zip(probes, mmr) if not m):  # fmt: skip
        return False, {**record, "reason": "sensitivity run not on MassMatrixRadau"}
    if not answered.any():
        return False, {**record, "reason": "no key answered"}
    works = [p[1][2] for p in probes]
    if any(w is None for w in works):  # a sweep without counts: never a cheap guess
        rho = math.inf
    else:
        rho = 1.0 + sum(w[1] for w in works) / sum(w[0] for w in works)
    beta = 1.0  # every plain run on MassMatrixRadau: the rule without the BDF arm, bit for bit
    if not all(mmr):
        plain = [p[2]["work"] for p in probes]
        known = math.isfinite(rho) and all(w is not None for w in plain)
        beta = sum(plain) / sum(w[0] for w in works) if known else math.nan
    fd_left = fd_cost(~answered)  # the difference columns' runs beside sensitivities
    if math.isfinite(rho) and math.isfinite(beta):
        # (ρ − β)·S + B_fd < β·B: ρ·S + B_fd against β·(S + B), both less β·S; B_fd at
        # full cost, its columns pinned to MassMatrixRadau with the sensitivities
        cost_sens = (rho - beta) * n_sweeps + fd_left  # simulations
        cost_fd = beta * batch
    else:  # a sweep without counts: never a cheap guess
        cost_sens, cost_fd = math.inf, batch
    record.update(rho=rho, beta=beta, fd_left=fd_left, cost_sens=cost_sens, cost_fd=cost_fd)
    use = FIT_SENSITIVITIES == "on" or bool(cost_sens < cost_fd)
    return use, {**record, "reason": "counted cost" if FIT_SENSITIVITIES == "auto" else "on"}


def _note_choice(record: dict) -> None:
    """Log the Jacobian chosen for a fit (tests and benchmarks wrap this to read it)."""
    _LOG.info("fit Jacobian: %s", record)


def _current_of(result) -> np.ndarray:
    """The current of a plain or coupled run's result."""
    return result[0] if isinstance(result, tuple) else result


def _fd_steps(x: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """scipy's forward-difference steps at x (least_squares' approx_derivative, 2-point,
    rel_step DIFF_STEP, inside the bounds), so a mixed Jacobian's difference columns are
    the ones scipy would form."""
    sign = (x >= 0).astype(float) * 2 - 1
    h = DIFF_STEP * sign * np.abs(x)
    fallback = np.finfo(float).eps ** 0.5 * sign * np.maximum(1.0, np.abs(x))
    h = np.where((x + h) - x == 0, fallback, h)
    lower, upper = x - lb, ub - x
    xh = x + h
    violated = (xh < lb) | (xh > ub)
    fitting = np.abs(h) <= np.maximum(lower, upper)
    h[violated & fitting] *= -1
    forward = (upper >= lower) & ~fitting
    h[forward] = upper[forward]
    backward = (upper < lower) & ~fitting
    h[backward] = -lower[backward]
    return h


def _fd_columns(residual, x: np.ndarray, f0: np.ndarray, cols: list[int], bounds,
                columns: _ColumnMap) -> np.ndarray:  # fmt: skip
    """Forward-difference columns `cols` of the residual at x, their points in one batch."""
    h = _fd_steps(x, np.asarray(bounds[0], float), np.asarray(bounds[1], float))
    points = []
    for j in cols:
        x1 = x.copy()
        x1[j] = x[j] + h[j]
        points.append(x1)
    values = list(columns(residual, points))
    out = np.empty((f0.size, len(cols)))
    for k, (j, f1) in enumerate(zip(cols, values)):
        out[:, k] = (np.asarray(f1, float) - f0) / ((x[j] + h[j]) - x[j])
    return out


def _chain(spec, key: str, theta_j: float) -> float:
    """∂value/∂θ of an optimiser variable (ln 10 · value for a log key, else 1)."""
    is_log = True if key.startswith(CAPACITANCE + "@") else _bounds(spec, key)[0]
    return math.log(10.0) * 10.0**theta_j if is_log else 1.0


def _active_design(p: _Prepared, f: np.ndarray, fit_cdl: bool, alpha) -> np.ndarray | None:
    """The columns (fitted rows) _project solves on at this current: C_dl's only where its
    solution is not held at 0, then the background's; None when nothing is projected."""
    col, basis = _columns(p, alpha)
    if p.basis is None:
        g = col[p.w]
        if not fit_cdl or not g @ g > 0:
            return None
        return g[:, None] if g @ (p.cur - f)[p.w] > 0 else None
    B = basis[p.w]
    if fit_cdl:
        A = np.column_stack([col[p.w], B])
        sol = np.linalg.lstsq(A, (p.cur - f)[p.w], rcond=None)[0]
        if sol[0] >= 0 or p.bg.after_blank:
            return A
    return B


def _residual_projection(prepared, faradaic, fit_cdl, alpha, shared_q) -> Callable:
    """X ↦ (I − P)·X on the stacked fitted rows: the projection the residual applies to the
    model's current, per sweep, or jointly with one shared Q (weighted, as _project_shared)."""
    if shared_q:
        q, _, A, _ = _project_shared(prepared, faradaic, alpha)
        blank = all(p.bg is not None and p.bg.after_blank for p in prepared)
        A = A if (q != 0.0 or blank) else A[:, 1:]
        return lambda X: X - A @ np.linalg.lstsq(A, X, rcond=None)[0] if A.shape[1] else X
    rows = np.cumsum([0] + [int(p.w.sum()) for p in prepared])
    designs = [_active_design(p, f, fit_cdl, alpha) for p, f in zip(prepared, faradaic)]

    def apply(X: np.ndarray) -> np.ndarray:
        out = X.copy()
        for k, A in enumerate(designs):
            if A is not None and A.shape[1]:
                part = X[rows[k] : rows[k + 1]]
                out[rows[k] : rows[k + 1]] = part - A @ np.linalg.lstsq(A, part, rcond=None)[0]
        return out

    return apply


def reconstruct_time(potential: np.ndarray, scan_rate: float) -> np.ndarray:
    """Time axis of a sweep from its potentials, for exports that omit time."""
    dE = np.abs(np.diff(potential))
    return np.concatenate([[0.0], np.cumsum(dE)]) / scan_rate


def _prepare(sw: Sweep) -> _Prepared:
    """Build the time axis and drop points past the programmed waveform."""
    if sw.wave.is_pulse:
        return _prepare_pulse(sw)
    if sw.wave.technique not in ("CV", "LSV"):
        raise ValueError(f"{sw.name}: only CV or LSV can be fitted by simulation")
    E = np.asarray(sw.potential, float)
    cur = np.asarray(sw.current_A, float)
    if not sw.wave.is_ramp:
        # a staircase: one datum per step, stamped at its step's nominal end n·Δt
        # from the potential travelled since E_start (the first datum may be E_start
        # itself, the rest), so engine.staircase_index reads each datum's own step. A
        # file's clock is not used: instruments disagree on where a step's time starts.
        t = reconstruct_time(E, sw.wave.scan_rate_V_s)
        t = t + abs(E[0] - sw.wave.E_start) / sw.wave.scan_rate_V_s
    elif sw.time_s is None:
        t = reconstruct_time(E, sw.wave.scan_rate_V_s)
    else:
        t = np.asarray(sw.time_s, float) - float(sw.time_s[0])
    keep = t <= solution.programme_duration(sw.wave) * (1 + 1e-9)
    t, E, cur = t[keep], E[keep], cur[keep]
    if len(t) < 10:
        raise ValueError(f"{sw.name}: fewer than 10 points inside the programmed waveform")
    seg = deltaep.segment_index(E)
    # C_dl's column: dE/dt on a ramp; on a staircase the charging each datum holds (a jump
    # inside a window that starts at its step, nothing in a point sample)
    dEdt = np.gradient(E, t) if sw.wave.is_ramp else engine.staircase_charging(sw.wave, t)
    cols, labels, bgw = None, [], None
    if sw.background is not None:
        sw.background.validate()
        empty = bgm.empty_windows(E, seg, sw.background)
        if empty:  # every window must hold points: an unused one would still be recorded
            raise ValueError(f"{sw.name}: no point inside the background window "
                             + "; ".join(empty))  # fmt: skip
        bgw = bgm.window_mask(E, seg, sw.background)
        cols, labels = bgm.basis(E, dEdt, sw.background)
    # the background windows' points join the fitted ones: where the background is best
    # seen, the model subtracted there as everywhere
    w = fit_mask(sw.name, E, seg, sw.segments, sw.windows, sw.window, extra=bgw)
    # Equal weight per sweep: residuals in units of that sweep's peak current, so the
    # fastest scan (largest current) does not dominate the fit.
    scale = float(np.max(np.abs(cur[w]))) or 1.0
    return _Prepared(sw.name, sw.wave, t, E, cur, dEdt, scale, sw.pH, w, seg,
                     sw.background, cols, labels, bgw,
                     cycles_before=sw.cycles_before)  # fmt: skip


PULSE_FIT_REFUSAL = (
    "{name}: {what} applies to a CV or LSV fit: on constant legs it has no meaning; "
    "a pulse fit holds C_dl in the model (q_C), not as a projection"
)


def _prepare_pulse(sw: Sweep) -> _Prepared:
    """A pulse file: its data are the technique's data in programme order (NPV i,
    DPV δi, SWV Δi, or i_f and i_r alternating for a stacked SWV residual), each stamped
    at its own sample time (pulse.data_axis), so engine.run at those times returns the
    same data. A datum whose potential lies more than half a step from the programme's
    is refused: a wrong pulse mapping would shift fitted values silently. No C_dl column,
    background or CPE (PULSE_FIT_REFUSAL)."""
    from . import pulse

    if sw.background is not None:
        raise ValueError(PULSE_FIT_REFUSAL.format(name=sw.name, what="a background"))
    if sw.segments is not None or sw.windows:
        # a pulse scan is one segment: its fit window is `window`; segments and windows
        # would otherwise be ignored and every datum fitted
        raise ValueError(f"{sw.name}: segments and per-segment windows apply to a CV or LSV "
                         "fit; a pulse fit takes one potential window")  # fmt: skip
    times, x = pulse.data_axis(sw.wave)
    E = np.asarray(sw.potential, float)
    if not (np.all(np.isfinite(E)) and np.all(np.isfinite(sw.current_A))):
        # a NaN would pass the half-step check
        raise ValueError(f"{sw.name}: every potential and current must be finite")
    cur = np.asarray(sw.current_A, float)
    n = min(len(E), len(x))
    if len(E) > len(x):
        raise ValueError(f"{sw.name}: {len(E)} data, more than the {len(x)} the "
                         f"{sw.wave.technique} programme makes")  # fmt: skip
    off = np.abs(E[:n] - x[:n])
    if np.any(off > 0.5 * sw.wave.pulse.step_V):
        k = int(np.argmax(off))
        raise ValueError(f"{sw.name}: datum {k} at {E[k]:g} V is not the programme's "
                         f"{x[k]:g} V: check the pulse parameters")  # fmt: skip
    t, E, cur = times[:n], E[:n], cur[:n]
    if n < 10:
        raise ValueError(f"{sw.name}: fewer than 10 points inside the programmed waveform")
    seg = np.ones(n, int)
    w = fit_mask(sw.name, E, seg, None, None, sw.window)
    scale = float(np.max(np.abs(cur[w]))) or 1.0
    return _Prepared(sw.name, sw.wave, t, E, cur, np.zeros(n), scale, sw.pH, w, seg,
                     None, None, [], None, cycles_before=sw.cycles_before)  # fmt: skip


def _window_pair(name: str, w) -> tuple[float, float]:
    """(lower, upper) of a window given as two finite potentials in either order."""
    try:
        lo, hi = sorted(float(v) for v in w)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: a window is two potentials in V, not {w!r}") from None
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError(f"{name}: a window needs two different finite potentials, not {w!r}")
    return lo, hi


def fit_mask(
    name: str,
    E: np.ndarray,
    seg: np.ndarray,
    segments=None,
    windows: dict | None = None,
    window=None,
    extra: np.ndarray | None = None,
) -> np.ndarray:
    """Points of one sweep that enter the fit: segment chosen, inside its window and `window`,
    or in `extra` (the background windows' points).

    `seg` is deltaep.segment_index(E). A chosen segment the sweep does not have, a
    malformed window or fewer than 10 points left (counted with `extra`) raise ValueError
    naming the sweep.
    """
    n_seg = int(seg.max()) if seg.size else 0
    if segments is None:
        chosen = list(range(1, n_seg + 1))
    else:
        chosen = []
        for k in segments:
            if isinstance(k, bool) or int(k) != k:
                raise ValueError(f"{name}: segments are numbered 1, 2, ..., not {k!r}")
            chosen.append(int(k))
        if not chosen:
            raise ValueError(f"{name}: no segment chosen to fit")
        missing = sorted(k for k in set(chosen) if not 1 <= k <= n_seg)
        if missing:
            raise ValueError(
                f"{name}: segment {', '.join(map(str, missing))} not in this sweep, which has "
                f"{n_seg} (numbered in recording order)"
            )
    w = np.isin(seg, chosen)
    for k, win in (windows or {}).items():
        if isinstance(k, bool) or int(k) != k:
            raise ValueError(f"{name}: windows are keyed by segment number, not {k!r}")
        if win is None:
            continue
        lo, hi = _window_pair(name, win)
        w &= ~((seg == int(k)) & ~((E >= lo) & (E <= hi)))
    if window is not None:
        lo, hi = _window_pair(name, window)
        w &= (E >= lo) & (E <= hi)
    if extra is not None:
        w = w | extra
    if w.sum() < 10:
        where = describe_choice(segments, windows, window)
        raise ValueError(f"{name}: fewer than 10 points to fit ({where})")
    return w


def describe_choice(segments=None, windows: dict | None = None, window=None) -> str:
    """One line for the segments and windows fitted, as messages and records say it."""
    parts = [
        "every segment"
        if segments is None
        else "segment" + "s" * (len(segments) > 1) + " " + ", ".join(map(str, segments))
    ]
    for k, win in sorted((windows or {}).items()):
        if win is not None and (segments is None or k in segments):
            parts.append(f"segment {k} in [{min(win):g}, {max(win):g}] V")
    if window is not None:
        parts.append(f"fit window [{min(window):g}, {max(window):g}] V")
    return "; ".join(parts)


def _bounds(
    spec: MechanismSpec | SurfaceModel, key: str, cell: CellResistance | None = None
) -> tuple[bool, float, float]:
    """(log-scaled, lower, upper) of a key, from the table of the model's own kind.

    S.tau_ratio behind R_u > 0 is narrowed to what validate accepts there, 1/100–100: a trial
    past it would be a rejection penalty, a cliff in the finite-difference Jacobian. R_u is
    fittable only from a measured value > 0 (fit_keys), so spec.Ru_ohm > 0 covers every fit
    with S.Ru_ohm free. An R_u law (`cell.law`) is behind R_u too: surface.simulate validates
    the model at the law's R_max, so the same narrowing applies with spec.Ru_ohm = 0.
    """
    if key.startswith(CAPACITANCE + "@"):
        return (True, *CDL_COUPLED_UF)
    if key in CELL_KEYS:  # an R_u law's or R_p's: the cell's table, not the model's
        return CELL_KEYS[key][1:]
    if key == bgm.ALPHA_KEY:
        return (False, *bgm.ALPHA_BOUNDS)
    if key == AREA_KEY:
        return AREA_BOUNDS
    if key == CONC_KEY:
        return bounds_for(key)
    if isinstance(spec, MixedModel):
        return spec.bounds_for(key)
    if not isinstance(spec, SurfaceModel):
        return bounds_for(key)
    is_log, lo, hi = surface.bounds_for(key)
    behind = spec.Ru_ohm > 0 or (cell is not None and cell.law is not None)
    if key == "S.tau_ratio" and behind:
        cap = surface.TRANSPORT_OHMIC_RATIO_MAX
        lo, hi = max(lo, 1.0 / cap), min(hi, cap)
    return is_log, lo, hi


def _apply(spec: MechanismSpec | SurfaceModel, keys: list[str], theta: np.ndarray):
    """Map the optimiser vector back onto the mechanism (coupled C_dl keys are skipped)."""
    for key, val in zip(keys, theta):
        if key.startswith(CAPACITANCE + "@") or key in (AREA_KEY, bgm.ALPHA_KEY, *CELL_KEYS):
            continue
        v = 10.0**val if _bounds(spec, key)[0] else float(val)
        spec = spec.with_value(key, v)
    return spec


def _cell_with(cell: CellResistance | None, keys: list[str], theta: np.ndarray):
    """The cell record with its fitted keys applied; None stays None."""
    if cell is None:
        return None
    for key, val in zip(keys, theta):
        if key in CELL_KEYS:
            cell = cell.with_value(key, 10.0**val if CELL_KEYS[key][1] else float(val))
    return cell


def _cell_kwargs(cell: CellResistance | None) -> dict:
    """The simulate keywords of a cell record ({} for none or an inactive record)."""
    return cell.kwargs() if cell is not None and cell.active else {}


def search_range(
    model, name: str, electrode: Electrode | None = None
) -> tuple[bool, float, float, float | None]:
    """(log-scaled, lower, upper, starting value) of a fit name, in lab units.

    The range is the model's own table (mechanism.BOUNDS or surface.SURFACE_BOUNDS, or
    AREA_BOUNDS), the widest that check_limits accepts; the start is the model's current
    value, or the electrode's area for the area (None without an electrode), as in
    check_limits.
    """
    simple = isinstance(model, Chemistry)
    spec = from_chemistry(model) if simple else model
    key = SIMPLE_KEYS[name] if simple else name
    is_log, lo, hi = _bounds(spec, key)
    if key == AREA_KEY:
        start = electrode.area_mm2 if electrode is not None else None
    else:
        start = spec.get(key)
    return is_log, lo, hi, (float(start) if start is not None else None)


def check_limits(model, fit_names: list[str], limits: dict | None,
                 electrode: Electrode | None = None,
                 cell: CellResistance | None = None,
                 equilibrium: str = "lumped") -> dict[str, tuple]:  # fmt: skip
    """Validate user limits {fit name: (lower, upper)}; return them keyed by model key.

    Limits only narrow the built-in table (mechanism.BOUNDS or surface.SURFACE_BOUNDS):
    those ranges are where the models are defined and tested, so a limit outside them is
    an error, not a silent extension. Only fitted parameters of this model can have
    limits, and its starting value must lie inside them: clipping it would start the
    optimiser somewhere the manifest does not record. `cell`: an R_u law and R_p,
    whose keys take limits inside elements.CELL_KEYS's ranges. `equilibrium` as fit_keys.
    """
    if not limits:
        return {}
    model = _model(model)
    simple = isinstance(model, Chemistry)
    spec = from_chemistry(model) if simple else model
    known = set(SIMPLE_KEYS) if simple else set(fit_keys(spec, equilibrium)) - {CAPACITANCE}
    cell_keys = set(cell.param_keys()) if cell is not None else set()
    out = {}
    for name, pair in limits.items():
        if name not in fit_names or name == CAPACITANCE:
            raise ValueError(f"limits for '{name}': only fitted shared parameters take limits")
        try:
            lo, hi = (float(v) for v in pair)
        except (TypeError, ValueError):
            raise ValueError(f"limits for '{name}' must be [lower, upper]") from None
        if name not in known | cell_keys:  # e.g. ET9.E0 on a one-couple model
            raise ValueError(f"limits for '{name}': not a parameter of this model")
        key = name if name in cell_keys else SIMPLE_KEYS[name] if simple else name
        _, a, b = _bounds(spec, key, cell)
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError(f"limits for '{name}': need finite lower < upper")
        if lo < a or hi > b:
            raise ValueError(
                f"limits for '{name}' must lie inside the model's range [{a:g}, {b:g}]"
            )
        if key == AREA_KEY:
            start = electrode.area_mm2 if electrode is not None else None
        elif key in cell_keys:
            start = cell.get(key)
        else:
            start = spec.get(key)
        if start is not None and math.isfinite(start) and not lo <= start <= hi:
            raise ValueError(
                f"starting value of '{name}' ({start:g}) is outside its limits "
                f"[{lo:g}, {hi:g}]: move the start or the limits"
            )
        out[key] = (lo, hi)
    return out


def _start_vector(
    spec: MechanismSpec | SurfaceModel,
    keys: list[str],
    limits: dict | None = None,
    electrode: Electrode | None = None,
    cell: CellResistance | None = None,
) -> tuple:
    """Initial optimiser vector and bounds, in the transformed space (a cell key's start
    from `cell`)."""
    x0, lo, hi = [], [], []
    for key in keys:
        is_log, a, b = _bounds(spec, key, cell)
        if limits and key in limits:  # already checked to lie inside (a, b)
            a, b = limits[key]
        if key in CELL_KEYS:
            v = cell.get(key)
        else:
            v = _get(spec, electrode, key) if electrode is not None else spec.get(key)
        if v is None or not np.isfinite(v):
            raise ValueError(f"{key}: give a starting value to fit it")
        v = min(max(v, a), b)
        x0.append(np.log10(v) if is_log else v)
        lo.append(np.log10(a) if is_log else a)
        hi.append(np.log10(b) if is_log else b)
    return np.array(x0), (np.array(lo), np.array(hi))


def _simulate(args: tuple) -> np.ndarray:
    """Current of one sweep; module-level so a process pool can pickle it.

    args: spec, electrode, wave, t, pH, numerics. Faradaic only, unless a seventh element
    gives a coupled C_dl (F) for a model behind R_u: then double-layer charging is included.
    A trailing dict is the cell's simulate keywords (an R_u law, R_p).
    """
    cell = args[-1] if isinstance(args[-1], dict) else {}
    args = args[:-1] if isinstance(args[-1], dict) else args
    if len(args) > 6:
        spec, electrode, wave, t, pH, numerics, cdl = args
        return _simulate_coupled((spec, electrode, wave, t, pH, cdl, None, numerics, cell))[0]
    return _simulate_plain((*args, cell))


def _grid_plan(job: tuple):
    """The adaptive grid's plan of one plain sweep job: its first run, then
    grid.plan. Run in this process: a first run per sweep and base point."""
    spec, electrode, wave, t, pH, numerics = job[:6]
    cell = job[6] if len(job) > 6 else {}
    first = engine.run(spec, electrode, wave, t_eval=t, pH=pH,
                       numerics=replace(numerics, grid_plan=grid_mod.FIRST_RUN),
                       average=False, **cell)  # fmt: skip
    return grid_mod.plan(first, numerics, grid_mod.jump_times(wave), first_spec(spec, pH))


def first_spec(spec, pH):
    """The MechanismSpec a solution run resolves to (for the plan's reaction rates)."""
    try:
        return lumping.reduce(engine.resolve(spec, pH)).spec
    except (ValueError, TypeError, NotImplementedError):  # a model lumping refuses: the
        return None  # plan then reads no rates, the indicator places the patch alone


def _simulate_plain(args: tuple) -> np.ndarray:
    """Faradaic current of one sweep (no C_dl); an optional seventh element is the cell's
    simulate keywords (R_p without R_u: its E/R_p is in the current)."""
    spec, electrode, wave, t, pH, numerics = args[:6]
    cell = args[6] if len(args) > 6 else {}
    if isinstance(spec, MixedModel):
        # a per-file pH reaches the layer's square; the solution side has none;
        # the cell's keywords carry an R_u law or R_p
        return mixed.simulate(
            spec.at_pH(pH), electrode, wave, t_eval=t, numerics=numerics, **cell
        ).current
    if isinstance(spec, SurfaceModel):
        area = engine.electrode_area_m2(electrode)
        # a per-file pH reaches a square scheme; other surface regimes ignore it
        return surface.simulate(spec.at_pH(pH), area, wave, t_eval=t, **cell).current
    return engine.run(spec, electrode, wave, t_eval=t, pH=pH, numerics=numerics, **cell).current


def _simulate_coupled(args: tuple) -> tuple[np.ndarray, np.ndarray | None, str | None]:
    """(current, E_eff to start the next run from, negligible-drop note) of one sweep.

    args: spec, electrode, wave, t, pH, C_dl (F) or a CPE's (Q in F s^(α−1), α) (surface,
    solution or mixed model; for the latter two the ladder runs on the native core),
    previous E_eff of this sweep or None, numerics (solution models; the surface module has
    its own integrator). In 1.x the E_eff warm start seeded Soft Potato's R_u loop;
    engine.run ignores it; a surface model integrates the drop directly and returns None. An
    optional ninth element is the cell's simulate keywords (an R_u law, R_p).
    """
    spec, electrode, wave, t, pH, cdl, guess, numerics = args[:8]
    cap = {"cpe": cdl} if isinstance(cdl, tuple) else {"Cdl_F": cdl}
    if len(args) > 8:
        cap.update(args[8])
    if isinstance(spec, MixedModel):
        sim = mixed.simulate(spec.at_pH(pH), electrode, wave, t_eval=t, numerics=numerics,
                             **cap)  # fmt: skip
        return sim.current, None, None
    if isinstance(spec, SurfaceModel):
        area = engine.electrode_area_m2(electrode)
        sim = surface.simulate(spec.at_pH(pH), area, wave, t_eval=t, **cap)
        return sim.current, None, sim.metadata.get("ohmic_drop")
    sim = engine.run(spec, electrode, wave, t_eval=t, pH=pH, guess=guess, numerics=numerics,
                     **cap)  # fmt: skip
    return sim.current, sim.potential_eff, sim.metadata.get("ohmic_drop")


def _columns(p: _Prepared, alpha: float | None) -> tuple[np.ndarray, np.ndarray | None]:
    """(capacitive column, background basis) of one sweep: the data's dE/dt (np.gradient)
    for alpha None, which is C_dl and a CPE *held* at α = 1 (background.CPE_NOTES); else the
    CPE column ψ_α with the background's ΔC(E) on it. A few α are kept per sweep.

    A fitted α uses ψ_α up to α = 1 included: switching to np.gradient at the bound would
    put a jump of order v at the vertex samples into the finite-difference derivative.
    """
    if alpha is None:
        return p.dEdt, p.basis
    step = not p.wave.is_ramp or p.wave.technique == "CA"
    if step and p.cycles_before:
        raise ValueError(f"{p.name}: a CPE on a staircase or a step cut from a longer "
                         "recording is not modelled: fit the whole file")  # fmt: skip
    hit = p.cpe_cache.get(alpha)
    if hit is None:
        # a staircase's or a step's datum per unit Q at R_u = 0, as
        # staircase_charging is C_dl's; ψ_α knows the rates only, not a jump
        col = (engine.cpe_programme_column(p.wave, p.t, alpha) if step
               else bgm.cpe_column(p.wave, p.t, alpha, p.cycles_before))  # fmt: skip
        basis = bgm.basis(p.E, col, p.bg)[0] if p.bg is not None else None
        if len(p.cpe_cache) >= 4:  # the optimiser revisits only the last few α
            p.cpe_cache.pop(next(iter(p.cpe_cache)))
        hit = p.cpe_cache[alpha] = (col, basis)
    return hit


def _project_cdl(p: _Prepared, faradaic: np.ndarray, fit_cdl: bool,
                 alpha: float | None = None) -> float:  # fmt: skip
    """Best non-negative C_dl (F), or CPE Q (F s^(α−1)), for this sweep given its Faradaic
    current."""
    if not fit_cdl:
        return 0.0
    g = _columns(p, alpha)[0][p.w]
    if not g @ g > 0:  # a staircase sampled at points holds no charging: C_dl unobservable
        return 0.0
    return max(0.0, float(g @ (p.cur - faradaic)[p.w] / (g @ g)))


def _project(p: _Prepared, faradaic: np.ndarray, fit_cdl: bool,
             alpha: float | None = None) -> tuple[float, np.ndarray]:  # fmt: skip
    """C_dl (F) and background coefficients of one sweep, by linear least squares.

    Without a background this is _project_cdl. With one, C_dl and the background terms are
    solved together on the fitted points (variable projection); C_dl is held ≥ 0 (one
    bound: if the free solution breaks it, the solution with C_dl = 0 is the constrained
    optimum), except after a blank, where it is a difference of capacitances. With a CPE
    (alpha given) its Q takes C_dl's place, on the column ψ_α.
    """
    if p.basis is None:
        return _project_cdl(p, faradaic, fit_cdl, alpha), np.zeros(0)
    col, basis = _columns(p, alpha)
    y = (p.cur - faradaic)[p.w]
    B = basis[p.w]
    if fit_cdl:
        sol = np.linalg.lstsq(np.column_stack([col[p.w], B]), y, rcond=None)[0]
        if sol[0] >= 0 or p.bg.after_blank:
            return float(sol[0]), sol[1:]
    return 0.0, np.linalg.lstsq(B, y, rcond=None)[0]


def _project_shared(prepared: list[_Prepared], faradaic: list[np.ndarray], alpha: float):
    """One CPE Q for every sweep (share_Q) and each sweep's background terms.

    Joint linear least squares on the residual the optimiser sees, each sweep divided by its
    own scale, so Q is the value that minimises the fit's own objective. Q is held ≥ 0 unless
    every sweep is after a blank (as _project). Returns (Q in F s^(α−1), [coefficients per
    sweep], the weighted design matrix, the weighted residual).
    """
    rows = [int(p.w.sum()) for p in prepared]
    n_bg = [0 if p.basis is None else p.basis.shape[1] for p in prepared]
    A = np.zeros((sum(rows), 1 + sum(n_bg)))
    y = np.empty(sum(rows))
    r, c = 0, 1
    for p, f, n, m in zip(prepared, faradaic, rows, n_bg):
        col, basis = _columns(p, alpha)
        A[r : r + n, 0] = col[p.w] / p.scale
        if m:
            A[r : r + n, c : c + m] = basis[p.w] / p.scale
        y[r : r + n] = (p.cur - f)[p.w] / p.scale
        r, c = r + n, c + m
    sol = np.linalg.lstsq(A, y, rcond=None)[0]
    blank = all(p.bg is not None and p.bg.after_blank for p in prepared)
    if sol[0] < 0 and not blank:
        rest = np.linalg.lstsq(A[:, 1:], y, rcond=None)[0] if A.shape[1] > 1 else []
        sol = np.concatenate([[0.0], rest])
    coefs, c = [], 1
    for m in n_bg:
        coefs.append(np.asarray(sol[c : c + m], float))
        c += m
    return float(sol[0]), coefs, A, y - A @ sol


def _check_background_rank(p: _Prepared, fit_cdl: bool, alpha: float | None = None) -> None:
    """Refuse a background the fitted points cannot tell from C_dl or from itself.

    On one sweep direction at constant rate dE/dt is a constant, so a constant faradaic
    term and C_dl are the same column; too narrow windows leave a quadratic undetermined.
    With a CPE the check runs on its column at the start α.
    """
    if p.basis is None:
        return
    col, basis = _columns(p, alpha)
    cols = [col[p.w]] if fit_cdl else []
    A = np.column_stack([*cols, basis[p.w]])
    norms = np.linalg.norm(A, axis=0)
    A = A / np.where(norms > 0, norms, 1.0)
    s = np.linalg.svd(A, compute_uv=False)
    if s[-1] < BG_RANK_RTOL * s[0]:
        raise ValueError(
            f"{p.name}: the background ({p.bg.describe()}) cannot be told apart"
            + (" from C_dl" if fit_cdl else "")
            + " on the points fitted. A constant faradaic background and C_dl are the "
            "same on one sweep direction: fit both directions (or give windows on both), "
            "leave C_dl out, or lower the degree."
        )


def _band_cdl(p: _Prepared, alpha: float | None = None) -> float:
    """C_dl (F) read off the measured capacitive band at the edges of the fit window.

    At an edge, away from the peaks, forward and reverse currents at the same potential
    differ by charging alone: i_f - i_r = C·(|v_f| + |v_r|). The smaller of the two edges'
    estimates is kept, since a faradaic tail only adds to the difference. A sweep with one
    direction at both edges (LSV) uses |I|/|v| on the edge nearest E_start, before any
    faradaic onset. 0 when the window gives no band. With a CPE (alpha given) the rates
    are |ψ_α| at those points, so the value is a start for Q (F s^(α−1)).
    """
    E, cur, g = p.E[p.w], p.cur[p.w], p.dEdt[p.w]
    mag = np.abs(g) if alpha is None else np.abs(_columns(p, alpha)[0][p.w])
    lo, hi = float(E.min()), float(E.max())
    span = hi - lo
    if not span > 0:
        return 0.0
    edges = [E <= lo + CDL_BAND_FRACTION * span, E >= hi - CDL_BAND_FRACTION * span]
    both = []
    for band in edges:
        fwd, rev = band & (g > 0), band & (g < 0)
        if fwd.any() and rev.any():
            v_sum = float(np.median(mag[fwd]) + np.median(mag[rev]))
            both.append(abs(float(np.median(cur[fwd]) - np.median(cur[rev]))) / v_sum)
    if both:
        return min(both)
    band = edges[0] if abs(p.wave.E_start - lo) < abs(p.wave.E_start - hi) else edges[1]
    band = band & (mag != 0)
    if not band.any():
        return 0.0
    return float(np.median(np.abs(cur[band])) / np.median(mag[band]))


def _start_cdl(p: _Prepared, faradaic: np.ndarray, floor_F: float,
               alpha: float | None = None) -> float:  # fmt: skip
    """Start C_dl (F) of a coupled fit: projection, or the data's band below the floor.
    With a CPE (alpha given) the same on its column ψ_α: a start for Q (F s^(α−1))."""
    proj = _project_cdl(p, faradaic, True, alpha)
    if proj >= floor_F:
        return proj
    band = _band_cdl(p, alpha)
    # a NaN in the data must not become a NaN start (max(nan, floor) is nan)
    return band if math.isfinite(band) and band > floor_F else floor_F


def _r2(measured: np.ndarray, model: np.ndarray) -> float:
    """Coefficient of determination."""
    ss_tot = float(np.sum((measured - measured.mean()) ** 2)) or 1.0
    return 1.0 - float(np.sum((model - measured) ** 2)) / ss_tot


def fit_sweeps(
    sweeps: list[Sweep],
    model: Chemistry | MechanismSpec | SurfaceModel,
    electrode: Electrode,
    fit_names: list[str],
    *,
    max_evaluations: int = 80,
    workers: int | None = None,
    limits: dict[str, tuple[float, float]] | None = None,
    numerics: Numerics = Numerics(),
    progress: Callable[[FitProgress], None] | None = None,
    time_limit_s: float | None = None,
    cdl_start_uF: float | None = None,
    capacitance: bgm.CPE | None = None,
    resistance: CellResistance | None = None,
    resolution_check: bool | None = None,
) -> FitOutcome:
    """Global fit: shared parameters across all sweeps, one C_dl per sweep.

    `model` is a simple Chemistry (fit names from FITTABLE), a MechanismSpec or a
    SurfaceModel (fit names from its param_keys(), plus "Cdl_uF"), or a loaded network
    file (model_file.NetworkFile), fitted as the model it is. Each Sweep may
    carry its own pH (used by a surface square scheme, ignored by other surface regimes).
    `limits` narrows the search range of fitted parameters ({name: (lower, upper)}, lab
    units, see check_limits). `progress` is called with a FitProgress after each round of
    simulations; anything it raises stops the fit (the app's Stop button works this way).
    After `time_limit_s` seconds the fit raises FitStopped with the best point so far. The
    worker processes are shut down, pending simulations cancelled, however the fit ends.
    Behind R_u, `cdl_start_uF` starts every sweep's C_dl there instead of at its projection
    on the R_u = 0 curves (which can come out near the 1 pF bound for a model whose R_u = 0
    curve overshoots the data, and a 1 pF C_dl behind R_u makes the run very stiff).
    `capacitance` replaces C_dl by a constant phase element (background.CPE): "Cdl_uF"
    in fit_names then fits its Q, and "CPE.alpha" its exponent (else held at CPE.alpha).
    Behind R_u the CPE runs as its R–C ladder through R_u (on the surface R_u paths
    for surface models, on the native core for solution and mixed models), and its Q (per
    sweep, or one with share_Q) and α become optimiser variables.
    `resistance` (elements.CellResistance): an R_u law (the model's Ru_ohm then 0)
    and R_p beside the model; fit_names may hold its keys (cell.param_keys()). A law fits
    behind R_u (coupled C_dl); R_p without R_u keeps the projection.
    `resolution_check` (None: RESOLUTION_CHECK, on): after the fit, every sweep is
    simulated once more
    at numerics.refined() with the best-fit parameters (N runs, not a refit) and compared
    with its run at `numerics` (convergence.compare); the result, or why there is none, is
    FitOutcome.convergence. The time limit does not cover these runs.
    """
    if not sweeps:
        raise ValueError("no sweeps to fit")
    if resolution_check is None:
        resolution_check = RESOLUTION_CHECK

    model = _model(model)  # a network file fits as its model
    numerics = engine.rows_numerics(model, numerics)
    cell = resistance
    if cell is not None:
        cell.validate()
        if cell.law is not None and float(getattr(model, "Ru_ohm", 0.0)) > 0:
            raise ValueError("an R_u law replaces the model's Ru_ohm: give one or the other")
    cell_names = [n for n in fit_names if n in CELL_KEYS]
    own = cell.param_keys() if cell is not None else []
    stray = [n for n in cell_names if n not in own]
    if stray:
        raise ValueError(f"cannot fit {stray}: not a key of the cell's resistance "
                         f"({', '.join(own) or 'none given'})")  # fmt: skip
    fit_names = [n for n in fit_names if n not in CELL_KEYS]
    cpe = capacitance
    fit_alpha = bgm.ALPHA_KEY in fit_names
    if cpe is not None:
        cpe.validate()
        if CAPACITANCE not in fit_names:
            raise ValueError(
                f"a CPE capacitance is fitted through '{CAPACITANCE}' (its Q per sweep): add "
                "it to the fitted names, or leave the capacitance out"
            )
    elif fit_alpha:
        raise ValueError(f"{bgm.ALPHA_KEY} is fitted only with a CPE capacitance (capacitance=CPE)")
    if limits and bgm.ALPHA_KEY in limits:
        lo_a, hi_a = bgm.ALPHA_BOUNDS
        raise ValueError(f"{bgm.ALPHA_KEY} takes no limits: its range is [{lo_a:g}, {hi_a:g}]")
    fit_names = [n for n in fit_names if n != bgm.ALPHA_KEY]
    simple = isinstance(model, Chemistry)
    if simple:
        unknown = set(fit_names) - set(FITTABLE)
        if unknown:
            raise ValueError(f"cannot fit {sorted(unknown)}; choose from {FITTABLE}")
        if "k0_cm_s" in fit_names and model.kinetics == "nernst":
            raise ValueError("k0 can only be fitted with Butler–Volmer or Marcus kinetics")
        if "alpha" in fit_names and model.kinetics != "butler_volmer":
            raise ValueError("alpha can only be fitted with Butler–Volmer kinetics")
        if "lambda_eV" in fit_names and model.kinetics != "marcus":
            raise ValueError("lambda can only be fitted with Marcus–Hush–Chidsey kinetics")
        if "k_chem_s" in fit_names and model.mechanism == "E":
            raise ValueError("k_chem needs an EC or EC' mechanism")
        if "Ru_ohm" in fit_names and not model.Ru_ohm > 0:
            raise ValueError("Ru can be fitted only from a measured starting value > 0")
        model.validate()
        spec = from_chemistry(model)
    else:
        spec = model
        if isinstance(spec, (SurfaceModel, MixedModel)):
            spec.validate()
        if isinstance(spec, MixedModel):
            check_scale_keys(spec, list(fit_names))  # the area: a clear refusal first
        allowed = fit_keys(spec, numerics.equilibrium)
        unknown = set(fit_names) - set(allowed)
        if unknown:
            raise ValueError(f"cannot fit {sorted(unknown)}; choose from {allowed}")

    key_limits = check_limits(model, [*fit_names, *cell_names], limits, electrode, cell,
                              numerics.equilibrium)  # fmt: skip
    prepared = [_prepare(sw) for sw in sweeps]
    if any(p.wave.is_pulse for p in prepared):
        if CAPACITANCE in fit_names or cpe is not None:
            name = next(p.name for p in prepared if p.wave.is_pulse)
            what = "a CPE" if cpe is not None else "a projected C_dl (Cdl_uF)"
            raise ValueError(PULSE_FIT_REFUSAL.format(name=name, what=what))
    names = [n for n in fit_names if n != CAPACITANCE]
    keys = [SIMPLE_KEYS[n] for n in names] if simple else names
    check_scale_keys(spec, keys)
    # the cell's keys after the model's: optimiser variables like any
    names, keys = [*names, *cell_names], [*keys, *cell_names]
    behind = spec.Ru_ohm > 0 or (cell is not None and cell.law is not None)
    if isinstance(spec, (SurfaceModel, MixedModel)) and any(
        p.wave.technique == "CA" or not p.wave.is_ramp for p in prepared
    ):
        # a refused layer class says so before the fit; inside it a trial's
        # ValueError steers the optimiser back, which would hide the refusal (the feedback
        # K, which depends on fitted R_u, k_s and C_dl, stays a per-trial refusal)
        why = (surface.programme_refusal(spec) if isinstance(spec, SurfaceModel)
               else mixed.programme_refusal(spec))  # fmt: skip
        # a finite film's staircase or pulse costs 17-50× a ramp, past the 20× a fit allows
        if not why and isinstance(spec, SurfaceModel):
            why = next(filter(None, (surface.staircase_fit_refusal(spec, p.wave)
                                     for p in prepared)), None)  # fmt: skip
        if why:
            raise ValueError(f"a staircase, step or pulse of this model cannot be fitted: {why}")
    if AREA_KEY in keys and electrode.geometry != "planar":
        raise ValueError(
            f"the area can be fitted for a planar electrode only (this one is a "
            f"{electrode.geometry}: its area follows from its radius)"
        )
    if CONC_KEY in keys and not math.isfinite(spec.analyte_mM()):
        raise ValueError("no species is present in the bulk: give a concentration to fit it")
    fit_cdl = CAPACITANCE in fit_names
    if cpe is not None and behind:
        # Behind R_u the CPE current drops across R_u too: its R–C ladder,
        # on the surface R_u paths and as the core's series element for solution
        # and mixed models
        if any(p.cycles_before for p in prepared):
            # the ladder starts at rest at the cut: the earlier cycles' memory is lost
            raise ValueError(
                "a CPE behind R_u cannot fit one cycle cut from a multi-cycle file: its "
                "memory of the earlier cycles is not simulated through R_u. Fit all cycles "
                "together, or the CPE with R_u = 0"
            )
    with_bg = [p for p in prepared if p.basis is not None]
    if with_bg and behind:
        # Behind R_u a background current also flows through R_u and ΔC multiplies the
        # derivative of the interfacial potential: no longer linear terms to project.
        # Not modelled: refused rather than approximated.
        raise ValueError(
            "a background baseline cannot be fitted behind an uncompensated resistance "
            "(R_u > 0): it would also drop across R_u. Subtract a blank, or keep the "
            "background out with fit windows."
        )
    # α as the columns see it: None (np.gradient) for C_dl and for a CPE held at α = 1
    alpha0 = None if cpe is None or (cpe.alpha == 1.0 and not fit_alpha) else float(cpe.alpha)
    if cpe is not None:  # ΔC(E) on ψ_α is a ΔQ(E), in F s^(α−1)
        for p in prepared:
            p.bg_labels = bgm.cpe_labels(p.bg_labels)
    for p in with_bg:
        _check_background_rank(p, fit_cdl, alpha0)
    adaptive = numerics.grid == "adaptive"
    if adaptive and (behind or isinstance(spec, (MixedModel, SurfaceModel))):
        # the plan is frozen per Jacobian on the plain path of a solution model only
        raise ValueError("the adaptive grid (numerics.grid adaptive) fits solution models "
                         "without R_u only; use the fixed grid here")  # fmt: skip
    if behind:
        return _fit_coupled(
            spec, prepared, electrode, keys, names, fit_cdl, key_limits, max_evaluations,
            workers, numerics, progress, time_limit_s, cdl_start_uF, cpe, fit_alpha, cell,
            resolution_check,
        )  # fmt: skip
    # The optimiser vector: the model's keys, then α when it is fitted. α changes only the
    # linear columns, never the simulation, so the cache is keyed on the model part alone.
    n_model = len(keys)
    opt_keys = [*keys, bgm.ALPHA_KEY] if fit_alpha else list(keys)
    opt_names = [*names, bgm.ALPHA_KEY] if fit_alpha else list(names)
    shared_q = cpe is not None and cpe.share_Q

    def alpha_of(theta: np.ndarray) -> float | None:
        return float(theta[n_model]) if fit_alpha else alpha0

    track = _Tracker(spec, opt_keys, opt_names, max_evaluations * (1 + len(opt_keys)),
                     progress, time_limit_s)  # fmt: skip

    # One process per simulation of a Jacobian batch (the n_model columns that simulate
    # × the sweeps; α moves only the linear columns): each simulation is ~0.3-0.5 s of
    # single-threaded Python, so a column batch runs in about the time of one simulation.
    n_workers = _pool_size(workers, len(prepared), n_model * len(prepared))
    pool = None  # leased right before the fit runs, so whatever raises releases it
    n_calls = 0
    # Recent simulations by parameter vector: least_squares returns a point it has already
    # evaluated, so the best-fit curves usually need no extra simulation round. Bounded by
    # entries (the accepted point is usually one Jacobian, len(keys) evaluations, old plus
    # a few rejected trials) and strictly by CACHE_BYTES; an evicted or never-cached point
    # only costs one more simulation round for the final curves.
    recent = _SimCache(2 * len(keys) + 4, CACHE_BYTES)

    # With the adaptive grid, a base point's plans (one per sweep, from a first run)
    # are frozen for every perturbed point of the Jacobian taken there: the columns and the
    # finite-difference columns of the sensitivity Jacobian run on the base run's grid
    plans: list = []  # the latest base point's plans; [] on the fixed grid
    plan_of: dict[bytes, tuple] = {}  # base point → (generation, its plans)
    plan_gen = [0]  # the frozen plans' generation: part of every cache key (`key`)
    replanning = [True]  # False while a Jacobian's columns run

    def key(theta: np.ndarray) -> bytes:
        """Cache key of a simulation at theta: theta, and on the adaptive grid the plans'
        generation it ran on, so a point simulated as another point's column is never
        served as a base point on its own plans."""
        tag = theta.tobytes()
        return tag + b"|%d" % plan_gen[0] if adaptive else tag

    def freeze(theta: np.ndarray, tag: bytes) -> None:
        """Make `theta`'s plans the frozen ones (a first run per sweep if not known)."""
        if not adaptive or not replanning[0] or columns.active:
            return
        if tag not in plan_of:
            jobs = [(*j[:5], replace(numerics, grid_plan=None), *j[6:])
                    for j in jobs_of(theta, frozen=False)]  # fmt: skip
            plan_of[tag] = (len(plan_of) + plan_gen[0] + 1, [_grid_plan(j) for j in jobs])
            if len(plan_of) > 2 * len(keys) + 4:
                plan_of.pop(next(iter(plan_of)))
        plan_gen[0], plans[:] = plan_of[tag][0], plan_of[tag][1]

    def faradaic(theta: np.ndarray) -> list[np.ndarray]:
        nonlocal n_calls
        theta = np.asarray(theta, float)[:n_model]
        freeze(theta, theta.tobytes())
        tag = key(theta)
        hit = recent.get(tag)
        if hit is not None:
            return hit
        n_calls += 1
        given = columns.handoff.get(tag)  # simulated with the rest of its Jacobian batch
        if isinstance(given, BaseException):
            raise given
        if given is not None:
            out = given
        elif sens_on and not columns.active:  # eager sensitivities at a base point
            out = with_sens(theta)
        else:
            jobs = jobs_of(theta)
            # with a pool, every simulation of the fit runs in it, base points too: one
            # environment for a whole Jacobian (a test session's
            # --integrator reaches this process only, not the pool's)
            call = _pinned(_simulate, plain_pin)
            out = list(pool.map(call, jobs)) if pool else [call(j) for j in jobs]
        recent.put(tag, out)
        return out

    sens_on = False  # set by the selection before the optimiser starts
    plain_pin = _fit_pin()  # MassMatrixRadau once sensitivities are taken
    sens_cache = _SimCache(2 * len(keys) + 4, CACHE_BYTES)

    def with_sens(theta: np.ndarray, done: list | None = None) -> list[np.ndarray]:
        """Every sweep at theta with its sensitivities (cached by tag; `done` the runs when
        already made, the probe's); the currents."""
        if done is None:
            freeze(theta, theta.tobytes())
            args = [(j, False, tuple(keys)) for j in jobs_of(theta)]
            call = _pinned(_simulate_sens, plain_pin)
            done = list(pool.map(call, args)) if pool else list(map(call, args))
        sens_cache.put(theta.tobytes(), [d for _, d, _ in done])
        last_sens[:] = [theta.tobytes(), [d for _, d, _ in done]]
        return [cur for cur, _, _ in done]

    last_sens: list = [None, None]  # the latest sensitivities, beyond the cache's bound

    def sens_at(theta: np.ndarray) -> list[np.ndarray]:
        """Sensitivities at theta, run (one round) when the cache lacks them."""
        nonlocal n_calls
        tag = np.asarray(theta, float)[:n_model].tobytes()
        hit = sens_cache.get(tag) or (last_sens[1] if last_sens[0] == tag else None)
        if hit is None:
            n_calls += 1
            with_sens(np.asarray(theta, float)[:n_model])
            hit = last_sens[1]
        return hit

    def jobs_of(theta: np.ndarray, frozen: bool = True) -> list[tuple]:
        """The simulations of one parameter vector (model part), one per sweep: the one
        place they are built, so serial runs and the pool get the same tuples (with the
        cell's keywords at this theta, as a law parameter can be fitted). With the
        adaptive grid, each sweep's numerics carry its frozen plan (`frozen`)."""
        trial = _apply(spec, keys, theta)
        el = _electrode_with(electrode, keys, theta)
        kw = _cell_kwargs(_cell_with(cell, keys, theta))
        nums = ([grid_mod.frozen(numerics, g) for g in plans] if frozen and plans
                else [numerics] * len(prepared))  # fmt: skip
        return [(trial, el, p.wave, p.t, p.pH, num, *([kw] if kw else []))
                for p, num in zip(prepared, nums)]  # fmt: skip

    def batch(points: list) -> dict:
        """Simulate the sweeps of every Jacobian point the cache lacks, all at once."""
        owners: dict[bytes, slice] = {}
        jobs: list[tuple] = []
        for x in points:
            theta = np.asarray(x, float)[:n_model]
            tag = key(theta)
            if tag in owners or recent.get(tag) is not None:  # an α column: same simulation
                continue
            owners[tag] = slice(len(jobs), len(jobs) + len(prepared))
            jobs.extend(jobs_of(theta))
        call = _pinned(_simulate, plain_pin)
        done = _run_batch(pool, call, jobs, lambda: track.poll(n_calls)) if jobs else []
        out = {}
        for tag, where in owners.items():
            sims = done[where]
            # one failed sweep fails the point, as pool.map raised its first exception
            out[tag] = next((s for s in sims if isinstance(s, BaseException)), sims)
        return out

    columns = _ColumnMap(pool, batch)

    n_points = sum(int(p.w.sum()) for p in prepared)

    def residual(theta: np.ndarray) -> np.ndarray:
        try:
            currents = faradaic(theta)
        except ValueError:
            # A SurfaceModel trial outside its defined region (νGθ_T ≥ 2 from
            # independently bounded interaction coefficients): steer the optimiser
            # back instead of aborting the fit.
            # (or a MixedModel trial past its own region, e.g. Γ above a fitted Γ_max)
            if not isinstance(spec, (SurfaceModel, MixedModel)):
                raise
            track.poll(n_calls)
            return np.full(n_points, 10.0)
        out, cdls = residual_of(theta, currents)
        track.update(n_calls, theta, out, cdls)
        return out

    def residual_of(theta: np.ndarray, currents: list[np.ndarray]) -> tuple:
        """(weighted residual, projected C_dl or Q by label, µF) at theta given its currents."""
        alpha = alpha_of(theta)
        parts, cdls = [], {}
        projected = _solve_linear(prepared, currents, fit_cdl, alpha, shared_q)
        for k, (p, f, (cdl, coef)) in enumerate(zip(prepared, currents, projected)):
            if fit_cdl:
                cdls[_linear_label(k, p, cpe, shared_q)] = cdl * 1e6
            col, basis = _columns(p, alpha)
            model = f + cdl * col + (basis @ coef if coef.size else 0.0)
            parts.append(((model - p.cur) / p.scale)[p.w])
        return np.concatenate(parts), cdls

    def jacobian(x: np.ndarray) -> np.ndarray:
        """The residual's Jacobian at an accepted point: the answered model keys
        from sensitivities through the projection, the rest (and α) by differences."""
        x = np.asarray(x, float)
        currents = faradaic(x)  # the accepted point: cached
        ds = sens_at(x)
        f0 = residual_of(x, currents)[0]
        J = np.empty((f0.size, x.size))
        alone = _keys_alone(spec, keys, x[:n_model], [p.pH for p in prepared])
        answered = [j for j in range(n_model)
                    if alone[j] and all(np.isfinite(d[:, j]).all() for d in ds)]  # fmt: skip
        if answered:
            chain = np.array([_chain(spec, keys[j], x[j]) for j in answered])
            df = np.concatenate([(d[:, answered] * chain / p.scale)[p.w]
                                 for p, d in zip(prepared, ds)])  # fmt: skip
            project = _residual_projection(prepared, currents, fit_cdl, alpha_of(x), shared_q)
            J[:, answered] = project(df)
        rest = [j for j in range(x.size) if j not in answered]
        if rest:
            replanning[0] = False  # these columns run on x's frozen plans
            try:
                J[:, rest] = _fd_columns(residual, x, f0, rest, bounds, columns)
            finally:
                replanning[0] = True
        return J

    def frozen_jacobian(x: np.ndarray) -> np.ndarray:
        """scipy's 2-point Jacobian with the adaptive grid frozen at x's plans: every
        column through _fd_columns with replanning off. Without it SciPy < 1.16 (no
        `workers` map, the locked 1.15) sends each column through `residual` as a base
        point, which replanned it."""
        x = np.asarray(x, float)
        f0 = residual_of(x, faradaic(x))[0]  # the accepted point (cached); freezes its plans
        replanning[0] = False
        try:
            return _fd_columns(residual, x, f0, list(range(x.size)), bounds, columns)
        finally:
            replanning[0] = True

    bg_warnings: list[str] = []

    def check_overlap(currents: list[np.ndarray], when: str) -> None:
        for p, f in zip(prepared, currents):
            if p.bgw is not None:
                bg_warnings.extend(bgm.overlap_warnings(
                    p.name, bgm.overlap_fractions(f, p.seg, p.bgw), when))  # fmt: skip

    def choose_jacobian(x0: np.ndarray):
        """None (scipy's differences) or the sensitivity Jacobian, by _sens_choice; a probe
        at the start point when the cost decides (its currents are the start round's)."""
        nonlocal sens_on, n_calls, plain_pin
        theta = np.asarray(x0, float)[:n_model]
        freeze(theta, theta.tobytes())  # the probe runs on the start point's plans
        jobs = jobs_of(theta)
        batch_ = n_model * len(prepared)
        why = next(filter(None, (_sens_refusal(j, False) for j in jobs)), None)
        if why is None and not any(_core_key(spec, k) for k in keys):
            why = "no fitted key the core can answer"
        if why is not None:
            _note_choice({"mode": FIT_SENSITIVITIES, "use": False, "reason": why})
            return None
        args = [(j, False, tuple(keys)) for j in jobs]
        probe = _pinned(_probe_sens, plain_pin)
        probes = list(pool.map(probe, args)) if pool else list(map(probe, args))
        n_calls += 2  # two rounds: every sweep plain and with sensitivities
        answered = _keys_alone(spec, keys, theta, [p.pH for p in prepared]) & np.array(
            [all(np.isfinite(pr[1][1][:, j]).all() for pr in probes) for j in range(n_model)],
            bool,
        )
        use, record = _sens_choice(probes, answered, lambda m: int(m.sum()) * len(prepared),
                                   len(prepared), batch_)  # fmt: skip
        _note_choice({**record, "use": use})
        # the start round: the plain runs', or with sensitivities taken MassMatrixRadau's
        # (the sensitivity run's) where a plain run was on another integrator
        recent.put(theta.tobytes(), [pr[1][0] if use and not _on_mmr(pr) else pr[0]
                                     for pr in probes])  # fmt: skip
        if not use:
            return None
        sens_on, plain_pin = True, MMR
        with_sens(theta, [pr[1] for pr in probes])
        return jacobian

    n_bg = sum(len(p.bg_labels) for p in prepared)
    pool = columns.pool = _lease_pool(n_workers)
    returned = False  # only a fit that returns gives its pool back to be kept
    try:
        if opt_keys:
            x0, bounds = _start_vector(spec, keys, key_limits, electrode, cell)
            if fit_alpha:
                x0 = np.append(x0, alpha0)
                bounds = (np.append(bounds[0], bgm.ALPHA_BOUNDS[0]),
                          np.append(bounds[1], bgm.ALPHA_BOUNDS[1]))  # fmt: skip
            jac = choose_jacobian(x0) if n_model and FIT_SENSITIVITIES != "off" else None
            if with_bg:  # the start round is cached: least_squares begins there
                check_overlap(faradaic(x0), "at the start values")
            if adaptive and jac is None:
                jac = frozen_jacobian  # columns on the base plans, any SciPy
            sol = _least_squares(residual, x0, bounds, max_evaluations, columns, jac)
            theta, success, message = sol.x, bool(sol.success), str(sol.message)
            n_cdl = (1 if shared_q else len(prepared)) if fit_cdl else 0
            values, errors, diag = _report(spec, opt_keys, sol, opt_names, n_cdl + n_bg, bounds)
        else:
            what = "C_dl" if cpe is None else "the CPE's Q"
            theta, success, message = np.array([]), True, f"only {what} fitted (linear)"
            values, errors, diag = {}, {}, {"warnings": [], "correlation": None}
            residual(theta)  # one round: reported, and the time limit applies to it too
        best = faradaic(theta)

        def refined_runs(finer: Numerics) -> list[np.ndarray]:
            # the best fit's runs with only the numerics changed: same tuples as the fit's
            jobs = [(*j[:5], finer, *j[6:]) for j in jobs_of(np.asarray(theta, float)[:n_model])]
            call = _pinned(_simulate, plain_pin)
            return list(pool.map(call, jobs)) if pool else [call(j) for j in jobs]

        checked = _resolution_check(resolution_check, spec, prepared, numerics, best,
                                    refined_runs)  # fmt: skip
        # the fit's last simulation: nothing after this block uses the pool, so an error
        # in the reporting below cannot leave stale work in it
        returned = True
    finally:
        _release_pool(pool, returned)
    if with_bg:
        check_overlap(best, "at the fitted values")

    alpha = alpha_of(theta)
    projected = _solve_linear(prepared, best, fit_cdl, alpha, shared_q)
    shared_err = _shared_q_sigma(prepared, best, alpha) if shared_q else None
    per_sweep, all_meas, all_model = [], [], []
    unobserved = []  # sweeps whose C_dl the data cannot show (a point-sampled staircase)
    for p, f, (cdl, coef) in zip(prepared, best, projected):
        col, basis = _columns(p, alpha)
        bg_A = basis @ coef if coef.size else None
        cdl_A = cdl * col  # kept on the SweepFit, the same product the model sums
        model = f + cdl_A + (bg_A if bg_A is not None else 0.0)
        resid = (model - p.cur)[p.w]
        dof = max(len(resid) - 1 - coef.size, 1)
        g = col[p.w]
        if not fit_cdl:
            cdl_err = 0.0
        elif not g @ g > 0:  # a point-sampled staircase: C_dl not observed
            cdl_err = math.nan
            unobserved.append(p.name)
        else:
            cdl_err = float(np.sqrt(np.sum(resid**2) / dof / (g @ g)))
        if fit_cdl and coef.size:
            # conditional σ of C_dl with the background terms solved alongside it
            A = np.column_stack([g, basis[p.w]])
            inv = np.linalg.pinv(A.T @ A)
            cdl_err = float(np.sqrt(max(inv[0, 0], 0.0) * np.sum(resid**2) / dof))
        if shared_err is not None:
            cdl_err = shared_err
        # with a CPE the projected value is Q, never a C_dl: C_dl is NaN, Q in its own field
        cpe_q = (cdl * 1e6, cdl_err * 1e6) if cpe is not None else (None, None)
        if cpe is not None:
            cdl = cdl_err = math.nan
        per_sweep.append(
            SweepFit(
                name=p.name,
                scan_rate_V_s=p.wave.scan_rate_V_s,
                potential=p.E,
                measured_A=p.cur,
                simulated_A=model,
                cdl_uF=cdl * 1e6,
                cdl_err_uF=cdl_err * 1e6,
                cpe_Q_uF=cpe_q[0],
                cpe_Q_err_uF=cpe_q[1],
                rmse_A=float(np.sqrt(np.mean(resid**2))),
                r2=_r2(p.cur[p.w], model[p.w]),
                fitted=p.w,
                segment=p.seg,
                n_points=int(p.w.sum()),
                background_A=bg_A,
                background_coef=dict(zip(p.bg_labels, map(float, coef))) if coef.size else None,
                # the arrays the model above was summed from, unchanged (no fitted
                # number reads them)
                faradaic_A=None if p.wave.is_pulse else f,
                capacitive_A=None if p.wave.is_pulse else cdl_A,
                time_s=None if p.wave.is_pulse else p.t,
            )
        )
        all_meas.append(p.cur[p.w])
        all_model.append(model[p.w])
    meas, model = np.concatenate(all_meas), np.concatenate(all_model)
    return FitOutcome(
        values=values,
        errors=errors,
        rmse_A=float(np.sqrt(np.mean((model - meas) ** 2))),
        r2=_r2(meas, model),
        n_evaluations=n_calls,
        success=success,
        message=message,
        simulated_current=model if len(prepared) == 1 else None,
        sweeps=per_sweep,
        warnings=diag["warnings"]
        + bg_warnings
        # a shared Q is unobserved only when every sweep's column is
        + cdl_unobserved_warnings(
            unobserved if not shared_q or len(unobserved) == len(prepared) else [],
            cpe is not None,
        )
        + _lumping_warnings(_apply(spec, keys, theta[:n_model]), prepared, numerics.equilibrium)
        + ph_range_warnings(spec, prepared)
        + phase_constant_leg_warnings(_apply(spec, keys, theta[:n_model]), prepared)
        + accuracy_warnings(
            _apply(spec, keys, theta[:n_model]), numerics, [(p.name, 0.0, p.pH) for p in prepared]
        ),
        correlation=diag["correlation"],
        # the fitted model, not the start: fitting β from 0 turns Langmuir into Frumkin
        model=_with_film_groups(
            _card(
                _apply(spec, keys, theta[:n_model]),
                numerics,
                _cell_with(cell, keys, theta[:n_model]),
                electrode.geometry,
            ),
            _apply(spec, keys, theta[:n_model]),
            prepared,
        ),
        n_points=n_points,
        capacitance=None if cpe is None else _cpe_record(cpe, alpha, fit_alpha),
        resistance=_cell_record(_cell_with(cell, keys, theta[:n_model]), cell_names),
        convergence=checked,
    )


def _resolution_check(on: bool, spec, prepared: list[_Prepared], numerics: Numerics,
                      best: list[np.ndarray],
                      refined_runs: Callable[[Numerics], list[np.ndarray]]) -> dict:  # fmt: skip
    """The end-of-fit resolution check: `best` (each sweep's run at the best fit, at
    `numerics`) against refined_runs(numerics.refined()), one table per sweep.

    Never raises: a check that cannot run says why in its block (convergence.not_checked),
    so a fit that converged is never lost to its check. The ΔE_p and i_p rows read the
    sweep's own potential and times; the whole-curve row the simulated current only.
    """
    if not on:
        return convergence.not_checked(convergence.TURNED_OFF, turned_off=True)
    covered, note = convergence.coverage(spec)
    if not covered:
        return convergence.not_checked(f"not checked: {note}")
    try:
        finer = convergence.finer_than(numerics)
    except ValueError as exc:
        return convergence.not_checked(f"not checked: {exc}")
    start = time.perf_counter()
    try:
        fine = refined_runs(finer)
    except Exception as exc:  # noqa: BLE001 - any failure of the extra runs is reported, not raised
        return convergence.not_checked(
            f"not checked: the refined run failed ({type(exc).__name__}: {exc})"
        )
    seconds = time.perf_counter() - start
    tables = []
    try:
        for p, a, b in zip(prepared, best, fine, strict=True):
            run, refined = (SimpleNamespace(time=p.t, potential=p.E, current=np.asarray(c, float))
                            for c in (a, b))  # fmt: skip
            tables.append((p.name, convergence.compare(run, refined, p.wave, "nicholson")))
    except (ValueError, ArithmeticError) as exc:  # a reading the peak table cannot make
        return convergence.not_checked(f"not checked: the comparison failed ({exc})")
    return convergence.fit_record(tables, numerics, seconds, note)


def _cell_record(cell: CellResistance | None, fitted: list[str]) -> dict | None:
    """What a fit with an R_u law or R_p records about it (FitOutcome.resistance)."""
    if cell is None:
        return None
    return {**cell.record(), "fitted": list(fitted), "form": CELL_RECORD_NOTE}


CELL_RECORD_NOTE = (
    "R_u law and R_p on the native core's Kirchhoff row (elements.CellResistance); "
    "their fit sensitivities by finite differences"
)


def _linear_label(k: int, p: _Prepared, cpe: bgm.CPE | None, shared_q: bool) -> str:
    """Name of a projected capacitance in progress reports: C_dl, or the CPE's Q (µF s^(α−1))."""
    if cpe is None:
        return f"{CAPACITANCE}[{k + 1}: {p.name}]"
    return "CPE.Q_uF[shared]" if shared_q else f"CPE.Q_uF[{k + 1}: {p.name}]"


def _solve_linear(prepared, faradaic, fit_cdl, alpha, shared_q) -> list[tuple[float, np.ndarray]]:
    """(C_dl or Q, background coefficients) of every sweep: per sweep, or one shared Q."""
    if not shared_q:
        return [_project(p, f, fit_cdl, alpha) for p, f in zip(prepared, faradaic)]
    q, coefs, _, _ = _project_shared(prepared, faradaic, alpha)
    return [(q, c) for c in coefs]


def _shared_q_sigma(prepared, faradaic, alpha) -> float:
    """σ of a shared Q (F s^(α−1)), conditional on the shared parameters and on α: from the
    weighted joint projection, the background terms solved alongside it."""
    _, _, A, r = _project_shared(prepared, faradaic, alpha)
    dof = max(A.shape[0] - A.shape[1], 1)
    inv = np.linalg.pinv(A.T @ A)
    return float(np.sqrt(max(inv[0, 0], 0.0) * float(r @ r) / dof))


def _cpe_record(
    cpe: bgm.CPE, alpha: float | None, fitted: bool, ohmic: bool = False, core: bool = False
) -> dict:
    """What a fit with a CPE records about it (FitOutcome.capacitance); alpha None is α held
    at 1, where the column is the data's np.gradient (_columns). Behind R_u there is
    no column: the CPE is simulated through R_u (its R–C ladder; at α = 1 a capacitor), on
    the surface R_u paths or, `core` (solution and mixed models), as the series
    element of the native core's Kirchhoff row, whatever numerics.engine."""
    if ohmic:
        a = float(cpe.alpha if alpha is None else alpha)
        where = (
            "a series element on the native core's Kirchhoff row (elements.CPELadderElement), "
            "whatever numerics.engine"
            if core
            else "surface.cpe_ladder"
        )
        column = (
            "simulated behind R_u: the capacitor C = Q (α = 1)"
            if a == 1.0
            else f"simulated behind R_u: R–C ladder of the CPE, from rest ({where})"
        )
    else:
        column = (
            "np.gradient of the data (α held at 1)"
            if alpha is None
            else "ψ_α of the programme, from rest"
        )
    return {
        **cpe.record(),
        "alpha": float(cpe.alpha if alpha is None else alpha),
        "alpha_fitted": bool(fitted),
        "column": column,
        "Q_unit": "µF s^(α−1)",
        "notes": list(bgm.CPE_NOTES),
    }


def _fit_coupled(
    spec,
    prepared,
    electrode,
    keys,
    names,
    fit_cdl,
    key_limits,
    max_evaluations,
    workers,
    numerics: Numerics = Numerics(),
    progress: Callable[[FitProgress], None] | None = None,
    time_limit_s: float | None = None,
    cdl_start_uF: float | None = None,
    cpe: bgm.CPE | None = None,
    fit_alpha: bool = False,
    cell: CellResistance | None = None,
    resolution_check: bool = False,
):
    """fit_sweeps for a model behind R_u: C_dl of each sweep is an optimiser variable.

    Every sweep is simulated with its own C_dl through R_u, so a finite-difference step on
    one C_dl re-simulates only that sweep (cache per sweep, keyed by the shared parameters
    and that sweep's C_dl). Start: C_dl projected on the R_u = 0 curves of the start, or
    read off the data's capacitive band when that falls below a physical floor
    (CDL_START_FLOOR_UF_CM2; a tiny start makes the ohmic-drop ODE stiff). A
    solution model starts each sweep's E_eff iteration from its last converged E_eff.
    `keys` are model keys, `names` their labels (they differ in simple mode).
    With a CPE (surface, solution and mixed models) each sweep's variable is its Q
    (µF s^(α−1), log10), one for all with share_Q, started like C_dl on the column ψ_α at
    the start α, and a fitted α is one more shared variable (linear, in
    background.ALPHA_BOUNDS).
    `cell`: an R_u law in the model's Ru_ohm place and R_p; its keys are in `keys`.
    The start projection runs without the law (R_u = 0), R_p kept.
    """
    model_keys = list(keys)
    n_model = len(model_keys)
    keys = [*model_keys, bgm.ALPHA_KEY] if fit_alpha else model_keys
    names = [*names, bgm.ALPHA_KEY] if fit_alpha else list(names)
    n_shared = len(keys)
    shared_q = cpe is not None and cpe.share_Q
    n_cap = (1 if shared_q else len(prepared)) if fit_cdl else 0
    cdl_keys = [f"{CAPACITANCE}@{i}" for i in range(n_cap)]
    # by index: Sweep names need not be unique (two "data" files once collided here)
    cdl_labels = [_linear_label(i, p, cpe, shared_q) for i, p in enumerate(prepared)][:n_cap]
    labels = [*names, *cdl_labels]
    # A Jacobian batch re-simulates every sweep for a shared column (one shared Q
    # included) and only sweep i for its own Cdl_uF@i column
    n_sweeps = len(prepared)
    own_cols = n_cap if fit_cdl and not shared_q else 0
    batch_size = (n_shared + (1 if fit_cdl and shared_q else 0)) * n_sweeps + own_cols
    n_workers = _pool_size(workers, n_sweeps, batch_size)
    pool = None  # leased right before the fit runs, as in fit_sweeps
    n_calls = 0
    n_par = n_shared + len(cdl_keys)
    caches = [_SimCache(2 * n_par + 4, CACHE_BYTES // len(prepared)) for _ in prepared]
    guesses: list[np.ndarray | None] = [None] * len(prepared)
    notes: list[dict[bytes, str | None]] = [{} for _ in prepared]  # negligible-drop flags
    track = _Tracker(spec, keys, labels, max_evaluations * (1 + n_par), progress, time_limit_s)

    plain_pin = _fit_pin()  # MassMatrixRadau once sensitivities are taken

    def run(jobs):
        call = _pinned(_simulate_coupled, plain_pin)
        if pool:  # base points too: one environment for the whole fit (see fit_sweeps)
            return list(pool.map(call, jobs))
        return [call(j) for j in jobs]

    def job(trial, el, theta: np.ndarray, i: int) -> tuple:
        """Simulation of sweep i at theta, from the sweep's current E_eff warm start; the
        cell's keywords at this theta last (a law parameter can be fitted)."""
        p = prepared[i]
        kw = _cell_kwargs(_cell_with(cell, keys, theta[:n_shared]))
        return (trial, el, p.wave, p.t, p.pH, cdl_farads(theta, i), guesses[i], numerics, kw)

    def batch(points: list) -> dict:
        """Simulate every (sweep, tag) of the Jacobian points the caches lack, all at once.

        Every column starts from the base point's warm start (guesses are not updated by
        columns), so the batch is the serial columns' work, in any order.
        """
        owners: dict[tuple[int, bytes], int] = {}
        jobs: list[tuple] = []
        for x in points:
            theta = np.asarray(x, float)
            trial = el = None
            for i, tag in enumerate(tags_of(theta)):
                if (i, tag) in owners or caches[i].get(tag) is not None:
                    continue
                if trial is None:
                    trial = _apply(spec, keys, theta[:n_shared])
                    el = _electrode_with(electrode, keys, theta[:n_shared])
                owners[(i, tag)] = len(jobs)
                jobs.append(job(trial, el, theta, i))
        poll = lambda: track.poll(n_calls)  # noqa: E731
        done = _run_batch(pool, _pinned(_simulate_coupled, plain_pin), jobs, poll) if jobs else []
        return {key: done[k] for key, k in owners.items()}

    columns = _ColumnMap(pool, batch)

    def cdl_farads(theta, i):
        """C_dl (F) of sweep i, or its CPE as (Q in F s^(α−1), α)."""
        value = 10.0 ** theta[n_shared + (0 if shared_q else i)] * 1e-6 if fit_cdl else 0.0
        if cpe is None:
            return value
        return (value, float(theta[n_model]) if fit_alpha else float(cpe.alpha))

    def tags_of(theta: np.ndarray) -> list[bytes]:
        shared = theta[: n_shared + (1 if shared_q else 0)].tobytes()
        own = fit_cdl and not shared_q
        return [shared + (theta[n_shared + i].tobytes() if own else b"")
                for i in range(len(prepared))]  # fmt: skip

    def currents(theta: np.ndarray) -> list[np.ndarray]:
        nonlocal n_calls
        theta = np.asarray(theta, float)
        trial = _apply(spec, keys, theta[:n_shared])
        el = _electrode_with(electrode, keys, theta[:n_shared])
        tags = tags_of(theta)
        out = [c.get(tag) for c, tag in zip(caches, tags)]
        todo = [i for i, o in enumerate(out) if o is None]
        if todo:
            n_calls += 1
            # a Jacobian column's sweeps come from its batch's hand-off
            given = {i: columns.handoff.get((i, tags[i])) for i in todo}
            rest = [i for i in todo if given[i] is None]
            if rest and columns.handoff:
                # a sweep the cache held when the batch was built and has evicted since:
                # simulated here, its error kept, so the first failure in sweep order is
                # the one raised, as in serial columns
                for i in rest:
                    try:
                        given[i] = run([job(trial, el, theta, i)])[0]
                    except Exception as exc:  # noqa: BLE001 - re-raised below, in order
                        given[i] = exc
            elif rest and sens_on and not columns.active:  # eager sensitivities
                given.update(zip(rest, run_sens(theta, [job(trial, el, theta, i)
                                                        for i in rest], rest)))  # fmt: skip
            elif rest:
                given.update(zip(rest, run([job(trial, el, theta, i) for i in rest])))
            failed = next((given[i] for i in todo if isinstance(given[i], BaseException)), None)
            if failed is not None:  # as run() raised its first failed sweep's exception
                raise failed
            for i in todo:
                cur, eff, note = given[i]
                out[i] = cur
                caches[i].put(tags[i], [cur])
                notes[i][tags[i]] = note
                # only base points move the warm start: a column's result never does, so
                # results do not depend on the order of the columns
                if eff is not None and not columns.active:
                    guesses[i] = eff
        return [o[0] if isinstance(o, list) else o for o in out]

    # sensitivities: the model keys, then each sweep's own C_dl (behind R_u a mass
    # parameter of the core, SENS_CDL_KEY); cached per sweep by the same tags as currents
    sens_keys = (*model_keys, *([SENS_CDL_KEY] if fit_cdl else []))
    sens_on = False
    sens_caches = [_SimCache(2 * n_par + 4, CACHE_BYTES // len(prepared)) for _ in prepared]
    last_sens: dict = {}  # (sweep, tag) → the latest, beyond the caches' bound

    def run_sens(theta: np.ndarray, jobs: list, which: list[int]) -> list:
        """Runs of these sweeps with sensitivities (cached); their plain-form results."""
        args = [(j, True, sens_keys) for j in jobs]
        call = _pinned(_simulate_sens, plain_pin)
        done = list(pool.map(call, args)) if pool else list(map(call, args))
        keep_sens(theta, which, [d for _, d, _ in done])
        return [res for res, _, _ in done]

    def keep_sens(theta: np.ndarray, which: list[int], ds: list) -> None:
        tags = tags_of(np.asarray(theta, float))
        last_sens.clear()
        for i, d in zip(which, ds):
            sens_caches[i].put(tags[i], [d])
            last_sens[(i, tags[i])] = d

    def sens_at(theta: np.ndarray) -> list[np.ndarray]:
        """Every sweep's sensitivities at theta, run (one round) for those not cached."""
        nonlocal n_calls
        theta = np.asarray(theta, float)
        tags = tags_of(theta)
        out = [(sens_caches[i].get(t) or [last_sens.get((i, t))])[0] for i, t in enumerate(tags)]
        todo = [i for i, d in enumerate(out) if d is None]
        if todo:
            n_calls += 1
            trial = _apply(spec, keys, theta[:n_shared])
            el = _electrode_with(electrode, keys, theta[:n_shared])
            run_sens(theta, [job(trial, el, theta, i) for i in todo], todo)
            for i in todo:
                out[i] = last_sens[(i, tags[i])]
        return out

    n_points = sum(int(p.w.sum()) for p in prepared)

    def residual(theta: np.ndarray) -> np.ndarray:
        try:
            sims = currents(theta)
        except ValueError:  # a trial outside the model's defined region: steer back
            track.poll(n_calls)
            return np.full(n_points, 10.0)
        out = residual_of(sims)
        track.update(n_calls, theta, out)
        return out

    def residual_of(sims: list[np.ndarray]) -> np.ndarray:
        """The weighted residual of these currents."""
        return np.concatenate([((c - p.cur) / p.scale)[p.w] for p, c in zip(prepared, sims)])

    rows = np.cumsum([0] + [int(p.w.sum()) for p in prepared])

    def jacobian(x: np.ndarray) -> np.ndarray:
        """The residual's Jacobian at an accepted point: shared model keys and each
        sweep's own C_dl from sensitivities, the rest (α, the cell's) by differences."""
        x = np.asarray(x, float)
        f0 = residual_of(currents(x))  # the accepted point: cached
        ds = sens_at(x)
        J = np.zeros((f0.size, x.size))
        done = []
        alone = _keys_alone(spec, model_keys, x[:n_model], [p.pH for p in prepared])
        for j in range(n_model):
            if alone[j] and all(np.isfinite(d[:, j]).all() for d in ds):
                c = _chain(spec, keys[j], x[j])
                J[:, j] = np.concatenate([(d[:, j] * c / p.scale)[p.w]
                                          for p, d in zip(prepared, ds)])  # fmt: skip
                done.append(j)
        if fit_cdl and not shared_q and cpe is None:
            for i, (p, d) in enumerate(zip(prepared, ds)):
                j = n_shared + i
                if np.isfinite(d[:, n_model]).all():
                    c = _chain(spec, cdl_keys[i], x[j])
                    J[rows[i] : rows[i + 1], j] = (d[:, n_model] * c / p.scale)[p.w]
                    done.append(j)
        rest = [j for j in range(x.size) if j not in done]
        if rest:
            J[:, rest] = _fd_columns(residual, x, f0, rest, (lo, hi), columns)
        return J

    def choose_jacobian(x0: np.ndarray):
        """None (scipy's differences) or the sensitivity Jacobian, by _sens_choice; a probe
        at the start point when the cost decides (its runs are the start round's)."""
        nonlocal sens_on, n_calls, plain_pin
        x0 = np.asarray(x0, float)
        trial = _apply(spec, keys, x0[:n_shared])
        el = _electrode_with(electrode, keys, x0[:n_shared])
        jobs = [job(trial, el, x0, i) for i in range(n_sweeps)]
        why = next(filter(None, (_sens_refusal(j, True) for j in jobs)), None)
        if why is None and not any(_core_key(spec, k) for k in sens_keys):
            why = "no fitted key the core can answer"
        if why is not None:
            _note_choice({"mode": FIT_SENSITIVITIES, "use": False, "reason": why})
            return None
        args = [(j, True, sens_keys) for j in jobs]
        probe = _pinned(_probe_sens, plain_pin)
        probes = list(pool.map(probe, args)) if pool else list(map(probe, args))
        n_calls += 2  # two rounds: every sweep plain and with sensitivities
        # per optimiser column: answered by every sweep (shared) or by its own (C_dl)
        answered = np.zeros(n_par, bool)
        alone = _keys_alone(spec, model_keys, x0[:n_model], [p.pH for p in prepared])
        for j in range(n_model):
            answered[j] = alone[j] and all(np.isfinite(pr[1][1][:, j]).all() for pr in probes)
        if fit_cdl and not shared_q and cpe is None:
            for i, pr in enumerate(probes):
                answered[n_shared + i] = np.isfinite(pr[1][1][:, n_model]).all()

        def fd_cost(mask: np.ndarray) -> int:
            shared = int(mask[:n_shared].sum()) + (1 if fit_cdl and shared_q else 0)
            return shared * n_sweeps + int(mask[n_shared:].sum()) * (0 if shared_q else 1)

        use, record = _sens_choice(probes, answered, fd_cost, n_sweeps, batch_size)
        _note_choice({**record, "use": use})
        tags = tags_of(x0)
        for i, pr in enumerate(probes):  # the start round, as currents() keeps it
            # with sensitivities taken, MassMatrixRadau's where the plain run was not
            cur, eff, note = pr[1][0] if use and not _on_mmr(pr) else pr[0]
            caches[i].put(tags[i], [cur])
            notes[i][tags[i]] = note
            if eff is not None:
                guesses[i] = eff
        if not use:
            return None
        sens_on, plain_pin = True, MMR
        keep_sens(x0, list(range(n_sweeps)), [pr[1][1] for pr in probes])
        return jacobian

    pool = columns.pool = _lease_pool(n_workers)
    returned = False  # only a fit that returns gives its pool back to be kept
    try:
        if model_keys:
            x0, (lo, hi) = _start_vector(spec, model_keys, key_limits, electrode, cell)
        else:
            x0, lo, hi = np.array([]), np.array([]), np.array([])
        if fit_alpha:  # α starts at the CPE's value, in its fixed range
            a_lo, a_hi = bgm.ALPHA_BOUNDS
            x0 = np.append(x0, min(max(float(cpe.alpha), a_lo), a_hi))
            lo, hi = np.append(lo, a_lo), np.append(hi, a_hi)
        # the column the start projects on: np.gradient (C_dl, α held at 1) or ψ_α
        a_col = None if cpe is None or (cpe.alpha == 1.0 and not fit_alpha) else cpe.alpha
        if fit_cdl and cdl_start_uF is not None:
            c0 = [float(cdl_start_uF)] * len(prepared)
        elif fit_cdl:
            plain = replace(spec, Ru_ohm=0.0)
            # without the law (R_u = 0), R_p kept: its E/R_p is exact there
            kw0 = {} if cell is None else {"R_p_ohm": float(cell.R_p_ohm)}
            starts = run([(plain, electrode, p.wave, p.t, p.pH, 0.0, None, numerics, kw0)
                          for p in prepared])  # fmt: skip
            area_cm2 = engine.electrode_area_m2(_electrode_with(electrode, keys, x0)) * 1e4
            floor = CDL_START_FLOOR_UF_CM2 * area_cm2 * 1e-6  # F (or F s^(α−1) for Q)
            c0 = [_start_cdl(p, f, floor, a_col) * 1e6 for p, (f, _, _) in zip(prepared, starts)]
        if fit_cdl:
            a, b = CDL_COUPLED_UF
            if shared_q:  # one Q for every sweep: the median of the sweeps' starts
                c0 = [float(np.median(c0))]
            x0 = np.concatenate([x0, np.log10(np.clip(c0, a * 10, b / 10))])
            lo = np.concatenate([lo, np.full(n_cap, math.log10(a))])
            hi = np.concatenate([hi, np.full(n_cap, math.log10(b))])
        if n_par:
            jac = choose_jacobian(x0) if FIT_SENSITIVITIES != "off" else None
            sol = _least_squares(residual, x0, (lo, hi), max_evaluations, columns, jac)
            theta, success, message = sol.x, bool(sol.success), str(sol.message)
            values, errors, diag = _report(spec, keys + cdl_keys, sol, labels, 0, (lo, hi))
        else:
            theta, success, message = np.array([]), True, "nothing fitted"
            values, errors, diag = {}, {}, {"warnings": [], "correlation": None}
        best = currents(theta)

        def refined_runs(finer: Numerics) -> list[np.ndarray]:
            # each sweep at the best fit, its C_dl through R_u included, only numerics changed
            th = np.asarray(theta, float)
            trial = _apply(spec, keys, th[:n_shared])
            el = _electrode_with(electrode, keys, th[:n_shared])
            jobs = [job(trial, el, th, i) for i in range(len(prepared))]
            return [r[0] for r in run([(*j[:7], finer, *j[8:]) for j in jobs])]

        checked = _resolution_check(resolution_check, spec, prepared, numerics, best,
                                    refined_runs)  # fmt: skip
        returned = True  # the last simulation: nothing below uses the pool (see fit_sweeps)
    finally:
        _release_pool(pool, returned)

    per_sweep, all_meas, all_model, negligible = [], [], [], []
    fitted = _apply(spec, keys, theta[:n_shared])
    final_tags = tags_of(np.asarray(theta, float))
    cap = [values.pop(lab) for lab in cdl_labels]
    cap_err = [errors.pop(lab) for lab in cdl_labels]
    for i, (p, sim) in enumerate(zip(prepared, best)):
        j = 0 if shared_q else i
        cdl_uF = cap[j] if fit_cdl else 0.0
        cdl_err = cap_err[j] if fit_cdl else 0.0
        # with a CPE the variable is Q, never a C_dl: C_dl is NaN, Q in its own field
        cpe_q = (cdl_uF, cdl_err) if cpe is not None else (None, None)
        if cpe is not None:
            cdl_uF = cdl_err = math.nan
        if notes[i].get(final_tags[i]):
            negligible.append(p.name)
        resid = (sim - p.cur)[p.w]
        per_sweep.append(
            SweepFit(name=p.name, scan_rate_V_s=p.wave.scan_rate_V_s, potential=p.E,
                     measured_A=p.cur, simulated_A=sim, cdl_uF=cdl_uF, cdl_err_uF=cdl_err,
                     rmse_A=float(np.sqrt(np.mean(resid**2))), r2=_r2(p.cur[p.w], sim[p.w]),
                     fitted=p.w, segment=p.seg, n_points=int(p.w.sum()),
                     cpe_Q_uF=cpe_q[0], cpe_Q_err_uF=cpe_q[1])
        )  # fmt: skip
        all_meas.append(p.cur[p.w])
        all_model.append(sim[p.w])
    meas, sim = np.concatenate(all_meas), np.concatenate(all_model)
    return FitOutcome(
        values=values,
        errors=errors,
        rmse_A=float(np.sqrt(np.mean((sim - meas) ** 2))),
        r2=_r2(meas, sim),
        n_evaluations=n_calls,
        success=success,
        message=message,
        simulated_current=sim if len(prepared) == 1 else None,
        sweeps=per_sweep,
        warnings=diag["warnings"]
        + _lumping_warnings(fitted, prepared, numerics.equilibrium)
        + ph_range_warnings(fitted, prepared)
        + phase_constant_leg_warnings(fitted, prepared)
        + accuracy_warnings(
            fitted, numerics, [(p.name, cdl_farads(theta, i), p.pH) for i, p in enumerate(prepared)]
        ),
        correlation=diag["correlation"],
        model=_with_film_groups(
            _ohmic_card(
                fitted,
                negligible,
                _card_numerics(numerics, cdl_farads(theta, 0), cell),
                _cell_with(cell, keys, theta),
                electrode.geometry,
            ),
            fitted,
            prepared,
        ),  # fmt: skip
        n_points=n_points,
        capacitance=None
        if cpe is None
        else _cpe_record(
            cpe,
            float(theta[n_model]) if fit_alpha else None,
            fit_alpha,
            True,
            core=not isinstance(spec, SurfaceModel),
        ),
        resistance=_cell_record(
            _cell_with(cell, keys, theta[:n_shared]), [k for k in keys if k in CELL_KEYS]
        ),  # fmt: skip
        convergence=checked,
    )


# A staircase whose sampling misses each step's charging jump (a point at the step's end,
# or a window that starts after the jump), at R_u = 0, reads no charging current: an ideal
# C_dl charges in a jump at each step's start (engine.staircase_charging), so the fit holds
# C_dl at 0 with σ NaN. Real data often still carry a capacitive background there, because
# R_u·C_dl (ms on a screen-printed electrode in dilute buffer) outlasts a step: found
# fitting a ferricyanide series on Pt screen-printed electrodes in 10 mM PBS (PalmSens,
# 2026-12-23), where C_dl came out 0 in every file and the residuals carried the
# background. The data cannot be re-read as something they are not, so the advice names
# acquisitions and models, not a re-reading.
CDL_UNOBSERVED = (
    "{what} was not fitted for {files}: their staircase sampling misses the charging jump "
    "at each step's start, which is where an ideal double layer charges at R_u = 0, so "
    "{what} is held at 0 (σ not available). If the data show a capacitive background "
    "(forward and reverse currents apart at the window ends, more so at faster scans), "
    "the model lacks it: {cpe}include R_u, fit as a ramp only if the instrument's "
    "acquisition justifies it, or measure with currents averaged over each whole step."
)
# A CPE with α < 1 decays as t^−α after each step and reaches the samples
# (engine.cpe_programme_column), so it is a way out for C_dl, not for a CPE itself.
CDL_UNOBSERVED_CPE = "use a CPE in C_dl's place (its charging decays through the step), "


def cdl_unobserved_warnings(names: list[str], cpe: bool = False) -> list[str]:
    """The warning for sweeps whose C_dl (or CPE Q) a point-sampled staircase hides."""
    if not names:
        return []
    return [CDL_UNOBSERVED.format(what="CPE Q" if cpe else "C_dl", files=", ".join(names),
                                  cpe="" if cpe else CDL_UNOBSERVED_CPE)]  # fmt: skip


def accuracy_warnings(model, numerics: Numerics, sweeps: list[tuple]) -> list[str]:
    """The native engine's interim accuracy warning (engine.native_accuracy_warning) at a
    fit's best point, once: sweeps holds (file name, C_dl in F as simulated: 0 when
    projected, the sweep's pH or None) per sweep; the files hit are named when not all are."""
    cdls = list(sweeps)
    hit = [(name, engine.native_accuracy_warning(model, numerics, cdl, pH))
           for name, cdl, pH in cdls]  # fmt: skip
    hit = [(name, text) for name, text in hit if text]
    if not hit:
        return []
    text = hit[0][1]
    if len(hit) < len(cdls):
        text = f"{', '.join(name for name, _ in hit)}: {text}"
    return [text]


def phase_constant_leg_warnings(model, sweeps) -> list[str]:
    """surface.PHASE_CONSTANT_LEG_FLAG once, naming the staircase and step files,
    when the fitted model is a Frumkin layer past g = 2 and some sweep has constant legs.
    `sweeps`: anything with .name and .wave. A mixed model's layer counts with the largest
    interaction its uptake can reach (mixed.g_eff_max)."""
    if isinstance(model, MixedModel):
        phase = model.surface.has_interactions and mixed.g_eff_max(model) > surface.G_MAX
    else:
        phase = (isinstance(model, SurfaceModel) and model.has_interactions
                 and model.g > surface.G_MAX)  # fmt: skip
    if not phase:
        return []
    hit = [sw.name for sw in sweeps if sw.wave.technique == "CA" or not sw.wave.is_ramp]
    return [f"{', '.join(hit)}: {surface.PHASE_CONSTANT_LEG_FLAG}"] if hit else []


def _lumping_warnings(model, prepared, equilibrium: str = "lumped") -> list[str]:
    """Sweeps whose fitted model lumps an equilibrium outside the screened regime
    (lumping.screen: Λ = K·√((k_f + k_b)·τ) below LUMP_MIN at that sweep's scan rate);
    the same screen with the fast steps as algebraic rows (`equilibrium`), which
    hold the same equilibrium."""
    if isinstance(model, SurfaceModel) or not any(
        getattr(c, "fast", False) for c in getattr(model, "chemistry", ())
    ):
        return []
    out = []
    for p in prepared:
        try:
            found = lumping.screen(engine.resolve(model, p.pH, equilibrium), p.wave)
        except (ValueError, ArithmeticError) as exc:
            # a screen that cannot be formed (e.g. rates at the float's edge) is said, and
            # the fit stands, as engine._note_rows records it
            out.append(f"{p.name}: Λ screen of the fast equilibria not formed ({exc})")
            continue
        if "warning" in found:
            out.append(f"{p.name}: {found['warning']}")
    return out


def ph_range_warnings(model, sweeps) -> list[str]:
    """A builder mechanism's pKa-range warnings (MechanismSpec.pH_range_warnings) at
    each sweep's pH (its own, else the mechanism's), one line per warning naming the files
    it applies to. `sweeps`: anything with .name and .pH (Sweep, prepared sweeps)."""
    if not isinstance(model, MechanismSpec):
        return []
    files: dict[str, list[str]] = {}
    for sw in sweeps:
        for w in model.pH_range_warnings(sw.pH):
            files.setdefault(w, []).append(sw.name)
    return [f"{w} ({', '.join(names)})" for w, names in files.items()]


def _card(
    model,
    numerics: Numerics = Numerics(),
    cell: CellResistance | None = None,
    geometry: str = "planar",
) -> dict | None:
    """Model card of a fitted model without R_u; an R_p of
    `cell` (the projection route's only cell element) is named in it."""
    R_p = float(cell.R_p_ohm) if cell is not None else math.inf
    if isinstance(model, MixedModel):
        return mixed._cell_describe(model, None, R_p) if R_p < math.inf else mixed.describe(model)
    if isinstance(model, SurfaceModel):
        return (
            surface._cell_describe(model, None, R_p) if R_p < math.inf else surface.describe(model)
        )
    # a solution model on echem-lab's own solver says so, as its manifest does
    del numerics  # one engine: the native core's card
    card = solution.describe_native(model, geometry)
    if R_p < math.inf:
        card["parallel"] = f"R_p = {R_p:.4g} Ω to ground"
    return card


def _with_film_groups(card: dict | None, model, prepared) -> dict | None:
    """A kinetic film's card also names w, κ = k_s·τ and Λ_f of every sweep; a film
    in a mixed model, the same and its Damköhler number per exchange."""
    if card is not None and isinstance(model, MixedModel) and model.surface.tau_film_s:
        card["film_damkohler"] = mixed.film_damkohler(model)
        model = model.surface
    if card is None or not isinstance(model, SurfaceModel):
        return card
    groups = {p.name: surface.film_groups(model, p.wave) for p in prepared}
    if any(g is not None for g in groups.values()):
        # κ, Λ_f are infinite on a Nernstian D(θ) film: "inf" in the card, which reaches
        # strict-JSON manifests (fit_folder, the app's Fit manifest)
        card["film_groups"] = provenance._finite_json(groups)
    return card


def _card_numerics(numerics: Numerics, cap, cell: CellResistance | None = None) -> Numerics:
    """The numerics a coupled fit ran with, for its model card: a CPE (Q, α < 1) behind R_u
    runs a solution model on the native core whatever numerics.engine, and
    so do an R_u law and R_p behind R_u."""
    if cell is not None and cell.active:
        return replace(numerics, engine="native")
    if isinstance(cap, tuple) and cap[0] > 0 and cap[1] < 1.0:
        return replace(numerics, engine="native")
    return numerics


def _ohmic_card(
    model: MechanismSpec | SurfaceModel,
    negligible: list[str],
    numerics: Numerics = Numerics(),
    cell: CellResistance | None = None,
    geometry: str = "planar",
) -> dict:
    """Model card (surface.describe, or solution.describe_native), plus
    which sweeps took the negligible-drop approximation. With an R_u law or R_p (`cell`, the
    fitted record) the card is the one simulate writes: the model at the law's R_max,
    its regime naming the law and R_p (the fitted model alone has Ru_ohm = 0)."""
    law = cell.resistance() if cell is not None else None
    R_p = float(cell.R_p_ohm) if cell is not None else math.inf
    if isinstance(model, MixedModel):
        if law is not None or R_p < math.inf:
            card = mixed._cell_describe(mixed._at_bound(model, law), law, R_p)
        else:
            card = mixed.describe(model)
        note = ""
    elif isinstance(model, SurfaceModel):
        if law is not None or R_p < math.inf:
            card = surface._cell_describe(model, law, R_p)
        else:
            card = surface.describe(model)
        note = surface.OHMIC_NEGLIGIBLE_NOTE
    else:  # the native core, the only engine: R_u in the boundary, one run
        card, note = solution.describe_native(model, geometry), ""
    if not isinstance(model, (MixedModel, SurfaceModel)) and law is not None:
        card["resistance"] = f"R_u law {type(law).__name__} ({law.r_min:.4g}–{law.r_max:.4g} Ω)"
    if not isinstance(model, (MixedModel, SurfaceModel)) and R_p < math.inf:
        card["parallel"] = f"R_p = {R_p:.4g} Ω to ground"
    if negligible:
        card["ohmic_drop"] = f"{note}; sweeps: {', '.join(negligible)}"
    return card


def fit_voltammogram(
    potential: np.ndarray,
    current_A: np.ndarray,
    chem: Chemistry | MechanismSpec | SurfaceModel,
    electrode: Electrode,
    wave: Waveform,
    fit_names: list[str],
    *,
    time_s: np.ndarray | None = None,
    max_evaluations: int = 80,
) -> FitOutcome:
    """Fit a single CV or LSV; C_dl, if requested, is reported among the values."""
    sweep = Sweep("data", potential, current_A, wave, time_s)
    out = fit_sweeps([sweep], chem, electrode, fit_names, max_evaluations=max_evaluations)
    if CAPACITANCE in fit_names:
        out.values[CAPACITANCE] = out.sweeps[0].cdl_uF
        out.errors[CAPACITANCE] = out.sweeps[0].cdl_err_uF
    return out


def _combination(vec: np.ndarray, labels: list[str]) -> str:
    """Readable linear combination of the parameters that load on a null direction."""
    terms = []
    for c, lab in sorted(zip(vec, labels), key=lambda p: -abs(p[0])):
        if abs(c) > NULL_LOADING:
            terms.append(f"{'+' if c > 0 else '−'} {abs(c):.2f}·{lab}")
    text = " ".join(terms)
    return text[2:] if text.startswith("+ ") else text


def _identifiability(jac: np.ndarray, active: np.ndarray, labels: list[str]):
    """Covariance factor, undetermined parameters and warnings from the Jacobian.

    Returns (cov_unit, undetermined, warnings): cov_unit is (JᵀJ)⁺ in optimiser space
    restricted to the determined subspace (multiply by s²), undetermined a boolean mask.
    A plain inverse of a singular JᵀJ returns huge, meaningless σ instead of failing.
    """
    n = len(labels)
    warnings: list[str] = []
    undetermined = np.zeros(n, bool)
    norms = np.linalg.norm(jac, axis=0)
    dead = norms == 0
    for i in np.flatnonzero(dead):
        warnings.append(f"{labels[i]} does not change the simulated curves: not determined")
    undetermined |= dead
    scale = np.where(dead, 1.0, norms)
    _, sv, vt = np.linalg.svd(jac / scale, full_matrices=False)
    keep = sv > RANK_RTOL * (sv[0] if sv.size and sv[0] > 0 else 1.0)
    for vec in vt[~keep]:
        loaded = np.abs(vec) > NULL_LOADING
        if not loaded.any() or (loaded & ~dead).sum() == 0:
            continue
        undetermined |= loaded
        warnings.append(
            "the data do not determine the combination "
            f"{_combination(vec, labels)} (log10 for log-scaled parameters): fix one of "
            "these parameters or add data that separate them"
        )
    # Pseudo-inverse on the determined subspace, then undo the column scaling.
    inv = (vt[keep].T / sv[keep] ** 2) @ vt[keep]
    cov_unit = inv / np.outer(scale, scale)
    for i in np.flatnonzero(active):
        undetermined[i] = True
        side = "lower" if active[i] < 0 else "upper"
        warnings.append(
            f"{labels[i]} stopped at its {side} bound: its value is a limit, not an "
            "estimate, and no σ is given"
        )
    return cov_unit, undetermined, warnings


def _report(spec, keys: list[str], sol, labels: list[str], n_nuisance: int = 0, bounds=None):
    """Back-transform the solution and propagate 1σ errors; results keyed by labels.

    n_nuisance counts the per-sweep C_dl values solved by projection: they use degrees
    of freedom too, even though they are not optimiser variables. Parameters the data do
    not determine, or that stopped at a bound, get σ = NaN and a warning.
    """
    dof = max(len(sol.fun) - len(keys) - n_nuisance, 1)
    s2 = float(np.sum(sol.fun**2)) / dof
    active = np.array(getattr(sol, "active_mask", np.zeros(len(keys), int)), int)
    if bounds is not None:
        lo, hi = bounds
        tol = BOUND_RTOL * (hi - lo)
        active[(active == 0) & (sol.x - lo <= tol)] = -1
        active[(active == 0) & (hi - sol.x <= tol)] = 1
    cov_unit, undetermined, warnings = _identifiability(np.asarray(sol.jac), active, labels)
    cov = cov_unit * s2
    sig = np.sqrt(np.clip(np.diag(cov), 0, None))
    sig[undetermined] = np.nan

    correlation: dict[str, dict[str, float]] = {}
    for i, a in enumerate(labels):
        correlation[a] = {}
        for j, b in enumerate(labels):
            denom = (
                math.sqrt(cov[i, i] * cov[j, j])
                if not (undetermined[i] or undetermined[j])
                else 0.0
            )
            correlation[a][b] = float(cov[i, j] / denom) if denom > 0 else float("nan")
    for i, a in enumerate(labels):
        for j in range(i + 1, len(labels)):
            r = correlation[a][labels[j]]
            if math.isfinite(r) and abs(r) > CORR_WARN:
                warnings.append(
                    f"{a} and {labels[j]} are correlated (r = {r:+.3f}): their σ are "
                    "large because the data trade one against the other"
                )

    if bounds is not None:
        for i, lab in enumerate(labels):
            near = min(sol.x[i] - bounds[0][i], bounds[1][i] - sol.x[i])
            if not undetermined[i] and near < 2 * sig[i]:
                warnings.append(
                    f"{lab} is within 2σ of a bound: its uncertainty is one-sided and "
                    "the ±1σ is only indicative"
                )

    values, errors = {}, {}
    for key, label, val, s in zip(keys, labels, sol.x, sig):
        is_log = _bounds(spec, key)[0]
        v = 10.0**val if is_log else float(val)
        values[label] = v
        # d(10^u) = ln10 · 10^u · du
        errors[label] = float(np.log(10) * v * s) if is_log else float(s)
    return values, errors, {"warnings": warnings, "correlation": correlation}


def fit_cottrell_transient(
    time_s: np.ndarray, current_A: np.ndarray, chem: Chemistry, electrode: Electrode
) -> FitOutcome:
    """Diffusion coefficient from a planar CA step via the Cottrell equation.

    simulated_current is the fitted |I| (Cottrell plus background) on each input time,
    NaN where t <= 0: a magnitude, like the data the fit runs on.
    """
    if electrode.geometry != "planar":
        raise ValueError("Cottrell analysis assumes a planar electrode")
    t = np.asarray(time_s, float)
    i = np.asarray(current_A, float)
    mask = t > 0
    c = chem.c_red_mM if chem.starts_reduced else chem.c_ox_mM
    res = analytical.fit_cottrell(  # Soft Potato's Cottrell model, solved exactly
        t[mask], np.abs(i[mask]), n=chem.n, area=electrode.area_mm2 * MM2_TO_M2, c_bulk=c
    )
    # The fitted |I| on every input time, for residuals: the fit runs on |I| and leaves
    # out t <= 0 (NaN there), so measured |I| minus this is what it minimised.
    model = np.full(t.shape, np.nan)
    model[mask] = np.asarray(res.y_fit, float)
    return FitOutcome(
        values={"D_cm2_s": float(res.d) / CM2_S_TO_M2_S, "I_bg_A": float(res.i_bg)},
        errors={"D_cm2_s": float(res.d_stderr) / CM2_S_TO_M2_S},
        rmse_A=float(res.rmse),
        r2=float(res.r_squared),
        n_evaluations=int(res.nfev or 0),
        success=bool(res.success),
        message=f"Cottrell fit (non-linear, with background): {res.message}",
        simulated_current=model,
    )
