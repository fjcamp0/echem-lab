"""Shared fixtures: the two solution-phase engines, so a closed-form test runs on both."""

import os
import sys
from pathlib import Path

# One BLAS/OpenMP thread per xdist worker: with -n auto each worker already owns a core, and
# numpy's default (one thread per core in every worker) oversubscribes the machine.
# Must run before numpy is imported; setdefault lets a caller override it.
# VECLIB_MAXIMUM_THREADS is the one that counts on macOS: NumPy and SciPy wheels link Accelerate.
BLAS_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS")  # fmt: skip
# What the caller set (None = unset) and whether a plugin imported numpy first; a BLAS library
# reads these variables once, at load, so a late setdefault would be silently ignored.
CALLER_BLAS_THREADS = {_var: os.environ.get(_var) for _var in BLAS_THREAD_VARS}
NUMPY_IMPORTED_BEFORE_CONFTEST = "numpy" in sys.modules
for _var in BLAS_THREAD_VARS:
    os.environ.setdefault(_var, "1")

# fit.fit_sweeps and batch.run default to a process pool of os.cpu_count() workers. Inside an
# xdist worker that is 8 pools of up to 8 freshly spawned interpreters on 8 cores, so a worker
# runs those calls in-process instead. Tests that pass workers=2 or 3 still exercise the pool,
# and a serial run (-n0) keeps the real cpu count (a one-job batch.run still runs in-process,
# by the executor swap below).
if os.environ.get("PYTEST_XDIST_WORKER"):
    os.cpu_count = lambda: 1

from concurrent.futures import Future, ProcessPoolExecutor  # noqa: E402

import pytest  # noqa: E402
from _drafts import blank  # noqa: E402

from echemlab import batch, fit  # noqa: E402
from echemlab.params import Numerics  # noqa: E402

# benchmarks/ and research/ ship only with the private repository. A test that reads a file
# there is gated by these helpers: skipped when the file is absent, unchanged when it is there.
# Paths are relative to the echem-lab folder, e.g. "benchmarks/p_rows.py".
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _missing_private_folder(relpaths):
    """The top folder of the first path that does not exist (None if all are there)."""
    for rel in relpaths:
        if not (PACKAGE_ROOT / rel).exists():
            return Path(rel).parts[0]
    return None


def requires_private(*relpaths):
    """Skip marker for a test that needs these files from a private-only folder."""
    folder = _missing_private_folder(relpaths)
    return pytest.mark.skipif(folder is not None, reason=f"needs the private {folder}/ folder")


def _skip_module(module, relpaths):
    """Skip the module `module` at collection when one of these private files is absent."""
    folder = _missing_private_folder(relpaths)
    if folder is not None:
        pytest.skip(f"{module}: needs the private {folder}/ folder", allow_module_level=True)


def skip_module_without(module, *relpaths):
    """Skip test module `module` (pass `__name__`) at collection if a private file is absent."""
    _skip_module(module, relpaths)


def requires_benchmarks(*relpaths):
    """`requires_private` for files under benchmarks/ (default: the folder itself)."""
    return requires_private(*([f"benchmarks/{r}" for r in relpaths] or ["benchmarks"]))


def skip_module_without_benchmarks(module, *relpaths):
    """`skip_module_without` for files under benchmarks/ (default: the folder itself)."""
    _skip_module(module, [f"benchmarks/{r}" for r in relpaths] or ["benchmarks"])


class InProcessExecutor:
    """Stand-in for a one-worker ProcessPoolExecutor: runs each job at submit, in this process."""

    def __init__(self, *args, **kwargs):
        """Accept and ignore the pool's arguments."""

    def submit(self, fn, /, *args, **kwargs):
        """Run fn now; its result or exception comes back through the Future, as from a pool."""
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        # A pool worker catches BaseException too and hands it to fut.result(), not to submit.
        except BaseException as exc:
            future.set_exception(exc)
        return future

    def shutdown(self, wait=True, *, cancel_futures=False):
        """Nothing to stop."""

    def __enter__(self):
        """Context manager, like the pool."""
        return self

    def __exit__(self, *exc):
        """Nothing to clean up."""
        return False


def pool_or_in_process(max_workers=None, *args, **kwargs):
    """batch.run's executor in tests: a real pool for 2+ workers, in-process for one."""
    if max_workers == 1:
        return InProcessExecutor()
    return ProcessPoolExecutor(max_workers, *args, **kwargs)


# fit.fit_sweeps skips the pool when it would have one worker; batch.run always builds one, so a
# default call in an xdist worker (cpu_count 1 above) would still spawn an interpreter per call.
# Test session only: the app's batch.run is unchanged, and workers=2/3 tests get the real pool.
batch.ProcessPoolExecutor = pool_or_in_process


@pytest.fixture(autouse=True)
def _no_resolution_check(request, monkeypatch):
    """fit_sweeps checks resolution by default; the suite's fits do not (one refined
    run per sweep each, ~0.3-1.6 s), except under @pytest.mark.resolution_check. The app
    and fit_folder.py pass the switch explicitly, so their tests run it as users do."""
    if request.node.get_closest_marker("resolution_check") is None:
        monkeypatch.setattr(fit, "RESOLUTION_CHECK", False)


@pytest.fixture(autouse=True)
def _no_kept_fit_pool():
    """Shut down the pool a pooled fit keeps when each test ends: pools stay per test,
    as they were before a fit kept its pool (no idle workers pile up in xdist workers), and
    no test starts with a pool another test made with its own patches."""
    yield
    fit.shutdown_pool()


# pytest's own __main__, before any AppTest replaced it (_restore_main_module)
REAL_MAIN = sys.modules["__main__"]


@pytest.fixture(autouse=True)
def _restore_main_module():
    """Put back the real `__main__` when each test ends. Streamlit's script runner (AppTest)
    installs its script as sys.modules["__main__"] and never restores it; a spawned fit pool
    (fit.POOL_CONTEXT) re-runs `__main__.__file__` in every worker, so a later pooled fit in
    the same process ran an AppTest script there (`_manual_script(*__args, ...)`: NameError,
    the worker died). Restored to the `__main__` pytest started with, so a module-scoped
    fixture's AppTest cannot leave its script as the saved copy; a test that runs an AppTest
    and then a pooled fit itself must restore it in between."""
    sys.modules["__main__"] = REAL_MAIN
    yield
    sys.modules["__main__"] = REAL_MAIN


@pytest.fixture(params=[Numerics(engine="native")], ids=["native"])
def numerics(request):
    """Normal accuracy on echem-lab's own solver (solution.py).

    A test that takes this fixture checks one closed-form or limiting result. It once ran on
    Soft Potato too (a second param); Soft Potato's curves for these cases are now frozen
    fixtures (tests/fixtures/softpotato_3_4_2) and its live runs the `crosscheck` extra's
    (softpotato_live below).
    """
    return request.param


# Soft Potato's version the frozen fixtures and live tolerances were set on
SOFTPOTATO_PIN = "3.4.2"


@pytest.fixture
def softpotato_live():
    """tests/softpotato_live.py, the 1.x Soft Potato adapter, for a live cross-check;
    skips the test when the `crosscheck` extra is not installed or when another Soft Potato
    than SOFTPOTATO_PIN is."""
    sp = pytest.importorskip("softpotato", reason="cross-check: needs the `crosscheck` extra")
    if getattr(sp, "__version__", None) != SOFTPOTATO_PIN:
        pytest.skip(f"Soft Potato {sp.__version__} installed, cross-checks: {SOFTPOTATO_PIN}")
    import softpotato_live

    return softpotato_live


@pytest.fixture
def box1_native(monkeypatch):
    """The native engine on 1.x's box1 weights (no first-step cap after a step): the
    discretisation Soft Potato shares, for cross-engine comparisons tighter than the
    box1Y move (≤ 1.5e-4 of i). Test-only, through solution.simulate's private
    `_metric_scheme`; every caller of solution.simulate (engine, mixed) picks it up."""
    from functools import partial  # noqa: PLC0415

    from echemlab import solution  # noqa: PLC0415

    monkeypatch.setattr(solution, "simulate", partial(solution.simulate, _metric_scheme="box1"))


# ------------------------------------------------------------ the core's integrator
@pytest.fixture
def mmr_fit(monkeypatch):
    """Every run on MassMatrixRadau, a fit's included: for tests whose subject is
    the sensitivity machinery, whose plain runs are the sensitivity runs' reference.
    fit.FIT_INTEGRATOR travels with a fit's pool tasks (spawned workers import a fresh
    solution); AUTO_INTEGRATOR covers the test's own runs in this process."""
    from echemlab import fit, solution  # noqa: PLC0415

    monkeypatch.setattr(fit, "FIT_INTEGRATOR", "MassMatrixRadau")
    monkeypatch.setattr(solution, "AUTO_INTEGRATOR", dict.fromkeys("abc", "MassMatrixRadau"))


def pytest_addoption(parser):
    """--integrator: run the whole session with another default for the core."""
    parser.addoption(
        "--integrator",
        default="auto",
        help="default integrator of solution.simulate for this session: auto (the "
        "default now: the vendored MassMatrixRadau in every class), Radau "
        "(scipy's), BDF or MassMatrixRadau (the accuracy selection under "
        "MassMatrixRadau). Runs that pass _integrator themselves keep theirs; a process "
        "pool's spawned workers (fits with workers ≥ 2) import a fresh module and run "
        "auto.",
    )


@pytest.fixture(autouse=True, scope="session")
def _session_integrator(request):
    """Set solution.simulate's `_integrator` default from --integrator for the session."""
    from echemlab import solution

    name = request.config.getoption("--integrator")
    if name not in solution.INTEGRATORS:
        raise pytest.UsageError(f"--integrator must be one of {solution.INTEGRATORS}")
    defaults = solution.simulate.__kwdefaults__
    old = defaults["_integrator"]
    defaults["_integrator"] = name
    yield name
    defaults["_integrator"] = old


@pytest.fixture
def draft_templates(monkeypatch):
    """The app's templates as empty drafts (as they were before they carried values), for the
    tests of what the builder says about a model with constants still to fill in."""
    from echemlab.mechanism import TEMPLATES

    for name, make in list(TEMPLATES.items()):
        monkeypatch.setitem(TEMPLATES, name, lambda make=make: blank(make()))
