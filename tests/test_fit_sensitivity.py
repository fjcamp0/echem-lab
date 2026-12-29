"""The fit's Jacobian from forward sensitivities of the native core.

What is checked: scipy's own forward-difference steps are reproduced (mixed columns are the
ones scipy would form); the residual's projection (C_dl, background, one shared Q, C_dl held
at 0) is differentiated exactly; the sensitivity Jacobian agrees with the fit's differences
within their DIFF_STEP noise on a one-sweep fit (background with C_dl) and a two-sweep fit
(E0, k0, D, C_dl), and with R_u and each sweep's C_dl behind R_u; a key the core does not
answer is a difference column, bit for bit scipy's; the selection rule weighs a cost counted
from the runs (never timed: a loaded clock changes neither the choice nor the fit), so a run
whose sensitivities cost more than its differences keeps differences, and the choice is the
same for any number of workers (total simulations, never walls on a pool); "off" never
probes; eager sensitivities: the Jacobian reads the residual's cache, no extra round.
"""

import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative
from test_equilibrium_rows import _refused

from echemlab import background as bgm
from echemlab import engine, fit, lumping, solution
from echemlab import programme as pg
from echemlab.mechanism import (
    ChemicalStep,
    ElectronTransfer,
    MechanismSpec,
    SpeciesSpec,
    from_chemistry,
)
from echemlab.params import Acquisition, Chemistry, Electrode, Numerics, Waveform

NATIVE = Numerics(engine="native")
PLANAR = Electrode(geometry="planar", area_mm2=7.07)
WAVE = Waveform(technique="CV", scan_rate_V_s=0.1)  # 0.5 → −0.5 → 0.5 V
TRUTH = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3, D_ox_cm2_s=7e-6, D_red_cm2_s=7e-6)
GUESS = replace(TRUTH, k0_cm_s=2e-2, D_ox_cm2_s=4e-6, D_red_cm2_s=4e-6)


class _Stop(Exception):
    """Raised by the spy once the start Jacobians are taken."""


def _start_jacobians(monkeypatch, sweeps, model, names, mode="on", **kw):
    """(J by sensitivities or None, J by scipy's differences, a central reference
    (Richardson, steps 100× and 50× DIFF_STEP), x0, choice record) at the fit's start
    point, without running the fit."""
    got, notes = {}, []

    def spy(residual, x0, bounds, max_nfev, columns, jac=None):
        f0 = residual(x0)
        got["sens"] = None if jac is None else jac(x0)
        # the difference points through the fit's own map: plain runs, as scipy's
        extra = {"workers": columns} if fit.SCIPY_COLUMN_MAP else {}  # scipy ≥ 1.16
        got["fd"] = approx_derivative(residual, x0, "2-point", rel_step=fit.DIFF_STEP, f0=f0,
                                      bounds=bounds, **extra)  # fmt: skip
        cen = np.empty_like(got["fd"])
        for j in range(x0.size):
            h = 100 * fit.DIFF_STEP * max(1.0, abs(x0[j]))
            e = np.zeros_like(x0)
            e[j] = h
            p1, m1, p2, m2 = list(columns(residual, [x0 + e, x0 - e, x0 + e / 2, x0 - e / 2]))
            # Richardson on central differences at h and h/2: O(h⁴), above the run's noise
            cen[:, j] = (4 * (p2 - m2) / h - (p1 - m1) / (2 * h)) / 3
        got["central"], got["x0"] = cen, x0
        raise _Stop

    monkeypatch.setattr(fit, "_least_squares", spy)
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", mode)
    monkeypatch.setattr(fit, "_note_choice", notes.append)
    with pytest.raises(_Stop):
        fit.fit_sweeps(sweeps, model, PLANAR, names, workers=1, numerics=NATIVE, **kw)
    return got["sens"], got["fd"], got["central"], got["x0"], notes[-1]


def _within_difference_noise(J, Jfd, Jc, loose=()):
    """Per column: the sensitivity column is at least as close to the central reference as
    the forward differences are (or within 2e-3 of the column maximum, the reference's own
    noise), and never further than 5e-3; so its distance from the differences is theirs.
    `loose`: columns of a C_dl behind R_u (held to 1e-3 on the sampled current): on
    the averaged data the sensitivity carries noise of the differences' own size (2.6e-3
    against their 1.8e-3 on the case below), so there within 1.5× theirs or 3e-3."""
    for j in range(J.shape[1]):
        top = np.abs(Jc[:, j]).max()
        err_s = np.abs(J[:, j] - Jc[:, j]).max() / top
        err_fd = np.abs(Jfd[:, j] - Jc[:, j]).max() / top
        apart = np.abs(J[:, j] - Jfd[:, j]).max() / top
        print(f"column {j}: sens {err_s:.1e}, differences {err_fd:.1e}, apart {apart:.1e}")
        if j in loose:  # a C_dl behind R_u: at the differences' own level
            assert err_s <= max(1.5 * err_fd, 3e-3), (j, err_s, err_fd)
        else:
            assert err_s <= min(max(err_fd, 2e-3), 5e-3), (j, err_s, err_fd)


@pytest.fixture(scope="module")
def cv():
    """The true CV on the native core: potential, time, faradaic current."""
    s = engine.run(TRUTH, PLANAR, WAVE, numerics=NATIVE)
    return s.potential, s.time, s.current


# ----------------------------------------------------------------- pieces, no simulation
@pytest.mark.parametrize(
    ("x", "lb", "ub"),
    [
        ([0.3, -2.0, 0.0, 1e-30], [-1.0, -3.0, -np.inf, -1e3], [1.0, 3.0, np.inf, 1.0]),
        ([0.999999, -2.99999, 5.0, -1e3], [-1.0, -3.0, -np.inf, -1e3], [1.0, 3.0, np.inf, 1.0]),
        # steps that fit neither way: shortened to the farther bound (forward, backward)
        (
            [1.0, 1.0, 2.0, -2.0],
            [0.99999, 0.999995, 1.99999, -2.00001],
            [1.00001, 1.000002, 2.000002, -1.999995],
        ),
    ],
)
def test_difference_steps_are_scipys_own(x, lb, ub):
    """_fd_columns forms scipy's 2-point columns bit for bit (steps, zero x, the bound flip
    and steps that fit neither way), through the fit's column map."""
    x, lb, ub = (np.asarray(v, float) for v in (x, lb, ub))

    def fun(v):
        return np.array([np.sin(v[0]) * v[1], v[2] ** 3 + v[3], np.exp(0.1 * v[0] * v[3])])

    f0 = fun(x)
    ref = approx_derivative(fun, x, "2-point", rel_step=fit.DIFF_STEP, f0=f0, bounds=(lb, ub))
    cols = fit._fd_columns(fun, x, f0, [0, 1, 2, 3], (lb, ub), fit._ColumnMap(None, None))
    assert np.array_equal(cols, ref)
    some = fit._fd_columns(fun, x, f0, [3, 1], (lb, ub), fit._ColumnMap(None, None))
    assert np.array_equal(some, ref[:, [3, 1]])


def _prepared(E, t, i, **kw):
    return fit._prepare(fit.Sweep("cv", E, i, WAVE, time_s=t, **kw))


PROJECTION_CASES = {  # case: (C_dl sign, background, after a blank, fit C_dl, shared Q)
    "cdl": (1, False, False, True, False),
    "cdl_held_at_0": (-1, False, False, True, False),
    "background": (1, True, False, True, False),
    "background_cdl_held_at_0": (-1, True, False, True, False),
    "blank_negative_cdl_kept": (-1, True, True, True, False),
    "background_without_cdl": (1, True, False, False, False),
    "shared_q": (1, False, False, True, True),
    "shared_q_held_at_0": (-1, True, False, True, True),
    "shared_q_negative_after_blanks": (-1, True, True, True, True),
}


@pytest.mark.parametrize("case", list(PROJECTION_CASES))
def test_projection_derivative_is_exact(cv, case):
    """∂r/∂f·X = (I − P)·X/scale: the residual of f + εX, minus that of f, over ε, for each
    branch the projection takes (C_dl solved or held at 0, with and without a background,
    kept negative after a blank, not fitted, one shared Q solved, held at 0 or negative
    after blanks)."""
    E, t, i_F = cv
    dEdt = np.gradient(E, t)
    sign, with_bg, blank, fit_cdl, shared = PROJECTION_CASES[case]
    bg = bgm.Background({1: ((0.3, 0.5),), 2: ((0.3, 0.5),)}, None, 1, blank)
    kw = {"background": bg} if with_bg else {}
    prepared = [_prepared(E, t, i_F + sign * 5e-6 * dEdt, **kw)]
    if shared:
        prepared.append(_prepared(E, t, 2 * i_F + sign * 3e-6 * dEdt, **kw))
    faradaic = [0.97 * i_F, 1.9 * i_F][: len(prepared)]
    alpha = 0.9 if shared else None
    solved = fit._solve_linear(prepared, faradaic, fit_cdl, alpha, shared)
    # the branch is the one named: C_dl (or Q) negative only after a blank, else ≥ 0
    assert all((c < 0) == (blank and sign < 0) for c, _ in solved)
    assert all((c == 0) == (not fit_cdl or (sign < 0 and not blank)) for c, _ in solved)

    def resid(fs):
        out = []
        for p, f, (c, coef) in zip(prepared, fs, fit._solve_linear(prepared, fs, fit_cdl,
                                                                    alpha, shared)):  # fmt: skip
            col, basis = fit._columns(p, alpha)
            model = f + c * col + (basis @ coef if coef.size else 0.0)
            out.append(((model - p.cur) / p.scale)[p.w])
        return np.concatenate(out)

    rng = np.random.default_rng(3)
    X = [rng.standard_normal(f.size) * np.abs(f).max() for f in faradaic]
    eps = 1e-7
    numeric = (resid([f + eps * x for f, x in zip(faradaic, X)]) - resid(faradaic)) / eps
    stacked = np.concatenate([(x / p.scale)[p.w] for p, x in zip(prepared, X)])[:, None]
    exact = fit._residual_projection(prepared, faradaic, fit_cdl, alpha, shared)(stacked)[:, 0]
    assert np.abs(exact - numeric).max() <= 1e-6 * np.abs(exact).max()
    if case == "cdl_held_at_0":  # nothing projected: the derivative is the current's own
        assert np.array_equal(exact, stacked[:, 0])


def _runs(plain_work=1.0, plain="MassMatrixRadau", sens="MassMatrixRadau"):
    """A probe's log of its runs (_probe_sens): the integrators and the plain run's work."""
    return {"plain": (plain,), "sens": (sens,), "work": plain_work}


def _probe(rho, answered_ok=True, plain_work=1.0):
    """A probe as _probe_sens gives it: work (plain, extra) whose ratio is ρ."""
    cur = np.ones(4)
    d = np.zeros((4, 1)) if answered_ok else np.full((4, 1), np.nan)
    return (cur, (cur.copy(), d, (plain_work, (rho - 1.0) * plain_work)), _runs(plain_work))


@pytest.mark.parametrize(
    ("rho", "p", "sweeps", "use"),
    [
        (5.1, 3, 1, False),  # Nernst staircase: more than serial differences
        (2.4, 3, 1, True),
        (2.4, 3, 2, True),
        (4.5, 3, 1, False),
        (2.4, 4, 2, True),
        (2.4, 3, 1, True),  # 3 columns: on a pool of 4 one wall, still sensitivities
        (3.5, 3, 1, True),  # 2.5 extra runs against 3 columns (ρ, not ρ − 1, would lose)
    ],
)
def test_selection_weighs_the_counted_cost(monkeypatch, rho, p, sweeps, use):
    """(ρ − 1)·S + B_fd < B decides in "auto", in simulations; "on" takes any answered key."""
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "auto")
    probes = [_probe(rho)] * sweeps
    answered = np.ones(p, bool)
    got, record = fit._sens_choice(probes, answered, lambda m: int(m.sum()) * sweeps, sweeps,
                                   p * sweeps)  # fmt: skip
    assert got is use and record["rho"] == pytest.approx(rho)
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "on")
    assert fit._sens_choice(probes, answered, lambda m: 0, sweeps, p)[0]


def test_selection_weighs_sweeps_by_their_own_cost(monkeypatch):
    """ρ is total sensitivity work over total plain work: a cheap and a dear sweep (1 → 2,
    3 → 9) give 11/4, not the mean of their ratios (2.5)."""
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "auto")
    probes = [_probe(2.0, plain_work=1.0), _probe(3.0, plain_work=3.0)]
    _, record = fit._sens_choice(probes, np.ones(3, bool), lambda m: 2 * int(m.sum()), 2, 6)
    assert record["rho"] == pytest.approx(11 / 4)
    assert record["cost_sens"] == pytest.approx(2 * 7 / 4) and record["cost_fd"] == 6


def test_selection_counts_the_difference_columns_left(monkeypatch):
    """Keys left to differences still cost their batch: at ρ 2.4, p 3 serial, sensitivities
    win with every key answered and lose with two of three left to differences."""
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "auto")
    cost = lambda m: int(m.sum())  # noqa: E731
    probes = [_probe(2.4)]
    assert fit._sens_choice(probes, np.array([1, 1, 1], bool), cost, 1, 3)[0]
    assert not fit._sens_choice(probes, np.array([1, 0, 0], bool), cost, 1, 3)[0]


def test_selection_refuses_a_run_that_is_not_the_plain_one(monkeypatch):
    """A sensitivity run whose current is not the plain run's, bit for bit, or that answers
    nothing, never gives the Jacobian, even in "on"."""
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "on")
    plain, (cur, d, work), runs = _probe(1.0)
    moved = (plain, (cur + 1e-15, d, work), runs)
    use, record = fit._sens_choice([moved], np.ones(1, bool), lambda m: 1, 1, 1)
    assert not use and "differs" in record["reason"]
    assert not fit._sens_choice([_probe(1.0)], np.zeros(1, bool), lambda m: 1, 1, 1)[0]


class _Run:
    """A run with sensitivities as _sens_work reads it: the integrator's counts and the
    corrector's, p keys answered."""

    def __init__(self, counts, stats, p):
        self.metadata = {"integrator": counts}
        self.sens = SimpleNamespace(stats=stats, keys=tuple(f"k{j}" for j in range(p)))


# Nernst staircase (CV 0.2 → −0.1 V, 5 mV steps, averaged; E⁰, D, c; p = 3): its
# counts, every leg an exact hold (measured ×4.7–5.1 CPU)
NERNST_STAIR = (
    {"nfev": 480, "njev": 240, "nlu": 14508, "steps": 120},
    {"exact_legs": 120, "steps": 0, "stage_jacobians": 0, "iterations": 0},
)


def test_work_is_weighed_from_the_counts():
    """_sens_work: plain nfev + LU + steps; extra per corrector stage and per iteration and
    key; an exact hold's solves weighed by the holds' share of the legs."""
    run = _Run({"nfev": 100, "njev": 3, "nlu": 10, "steps": 5},
               {"stage_jacobians": 15, "iterations": 12, "steps": 5}, 2)  # fmt: skip
    plain, extra = fit._sens_work(run)
    assert plain == 100 + 10 * fit.SENS_COST_LU + 5 * fit.SENS_COST_STEP
    assert extra == 15 * fit.SENS_COST_STAGE + 2 * 12 * fit.SENS_COST_ITERATION
    held = _Run({"nfev": 8, "nlu": 40, "steps": 2},
                {"exact_legs": 2, "steps": 2, "stage_jacobians": 0, "iterations": 0},
                3)  # fmt: skip
    assert fit._sens_work(held)[1] == pytest.approx(
        (fit.SENS_COST_HOLD + 3 * fit.SENS_COST_HOLD_KEY) * 0.5 * 40
    )


def test_a_run_without_counts_keeps_differences(monkeypatch):
    """No counts (the corrector's or the integrator's missing, plain work 0), on any sweep
    even beside one that has them: ρ is infinite, never a guess."""
    full = ({"nfev": 100, "nlu": 10, "steps": 5},
            {"stage_jacobians": 15, "iterations": 12, "steps": 5})  # fmt: skip
    assert fit._sens_work(_Run(*full, 1)) is not None
    assert fit._sens_work(_Run(full[0], {}, 1)) is None
    assert fit._sens_work(_Run({"nfev": 100}, full[1], 1)) is None
    assert fit._sens_work(_Run({"nfev": 0, "nlu": 0, "steps": 0}, full[1], 1)) is None
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "auto")
    cur, d = np.ones(4), np.zeros((4, 1))
    good = (cur, (cur.copy(), d, fit._sens_work(_Run(*full, 1))), _runs())
    use, record = fit._sens_choice([good, (cur, (cur.copy(), d, None), _runs())], np.ones(1, bool),
                                   lambda m: 2, 2, 6)  # fmt: skip
    assert not use and record["rho"] == np.inf
    assert fit._sens_choice([good, good], np.ones(1, bool), lambda m: 2, 2, 6)[0]


def test_nernst_staircase_counts_keep_differences(monkeypatch):
    """The ×5.1 Nernst staircase (p = 3) keeps differences even serially: its
    counted ρ is above 4, the break-even of three columns."""
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "auto")
    work = fit._sens_work(_Run(*NERNST_STAIR, 3))
    cur = np.ones(4)
    use, record = fit._sens_choice([(cur, (cur.copy(), np.zeros((4, 3)), work), _runs())],
                                   np.ones(3, bool), lambda m: int(m.sum()), 1, 3)  # fmt: skip
    assert not use and record["rho"] > 4.0


@pytest.mark.slow
def test_nernst_staircase_run_keeps_differences(monkeypatch):
    """The same from the run itself: its counts are NERNST_STAIR's, and the choice is
    differences."""
    spec = lumping.reduce(engine.resolve(Chemistry(E0=0.05), None)).spec
    wave = replace(Waveform("CV", 0.2, -0.1, 0.1),
                   acquisition=Acquisition("staircase", "averaged", step_V=0.005))  # fmt: skip
    prog, rows, _ = pg.compile_waveform(wave, solution._output_times(
        wave, solution._programme(wave), None))  # fmt: skip
    _, sim = pg.run(spec, Electrode(area_mm2=7.0), prog, pg.leaves(rows), "total",
                    numerics=NATIVE, sens_keys=("ET1.E0", "D.all", "S.c_mM"))  # fmt: skip
    counts = {k: sim.metadata["integrator"][k] for k in NERNST_STAIR[0]}
    assert counts == NERNST_STAIR[0] and sim.sens.stats["exact_legs"] == 120
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "auto")
    cur = np.ones(4)
    probe = (cur, (cur.copy(), np.zeros((4, 3)), fit._sens_work(sim)), _runs())
    use, record = fit._sens_choice([probe], np.ones(3, bool), lambda m: int(m.sum()), 1, 3)
    assert not use and record["rho"] > 4.0


def _clock(factor):
    """A clock whose every tick is `factor` × the last: with 4 any interval timed later
    looks 4× longer, so a timed probe would see its sensitivity run 4× dearer than its plain
    run (differences at p = 2); with 1/4, 4× cheaper or nil once below t's resolution
    (sensitivities either way)."""
    state = {"t": 0.0, "dt": 1e-3 if factor > 1 else 1e100}

    def clock():
        state["t"] += state["dt"]
        state["dt"] = min(max(factor * state["dt"], 1e-200), 1e200)  # finite, however read
        return state["t"]

    return clock


@pytest.mark.usefixtures("mmr_fit")
@pytest.mark.slow
def test_a_loaded_clock_changes_neither_choice_nor_fit(monkeypatch, cv):
    """Same fit, same workers → same choice and the same fitted values, bit for bit, with
    the process clocks replaced by one that runs ever slower. The time
    limit's monotonic clock and the wall clock are left alone (a separate feature)."""
    E, t, i_F = cv
    sweeps = [fit.Sweep("cv", E, i_F, WAVE, time_s=t)]
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "auto")

    def run():
        notes = []
        monkeypatch.setattr(fit, "_note_choice", notes.append)
        out = fit.fit_sweeps(sweeps, GUESS, PLANAR, ["k0_cm_s", "D_cm2_s"], workers=1,
                             numerics=NATIVE, max_evaluations=6)  # fmt: skip
        return notes, out

    outs = []
    # a clock that favours sensitivities, then one that favours differences: a timed rule
    # chooses each way, the counted rule the same
    for factor in (0.25, 4.0):
        for name in ("process_time", "perf_counter", "thread_time"):
            monkeypatch.setattr(time, name, _clock(factor))
        outs.append(run())
    (notes, out), (loaded_notes, loaded) = outs
    assert [n["use"] for n in notes] == [n["use"] for n in loaded_notes] == [True]
    assert notes == loaded_notes
    assert out.values == loaded.values and out.n_evaluations == loaded.n_evaluations


@pytest.mark.usefixtures("mmr_fit")
@pytest.mark.slow
@pytest.mark.parametrize("column_map", [True, False], ids=["scipy>=1.16", "older scipy"])
def test_choice_is_the_same_on_any_worker_count(monkeypatch, column_map):
    """A two-sweep BV fit (E⁰, k⁰, D; C_dl per sweep) on workers 1, 2 and 4: the same
    probe, the same counted ρ ≈ 2.3 and the same choice, sensitivities (2.6 extra
    simulations against a batch of 6), record for record (a fit gives the same result for
    any number of workers). An earlier rule weighed walls on the pool, so a pool as large as
    the batch skipped the probe and kept differences. Older scipy (no
    least_squares(workers=)) caps the pool at the two sweeps: a real pool still probes."""
    if column_map and not fit.SCIPY_COLUMN_MAP:
        pytest.skip("scipy < 1.16 installed")
    monkeypatch.setattr(fit, "SCIPY_COLUMN_MAP", column_map)
    notes = []

    def spy(*a, **k):
        raise _Stop

    monkeypatch.setattr(fit, "_least_squares", spy)
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "auto")
    monkeypatch.setattr(fit, "_note_choice", notes.append)
    for workers in (1, 2, 4):
        with pytest.raises(_Stop):
            fit.fit_sweeps(_two_sweeps(), TWO_SWEEP_START, PLANAR, TWO_SWEEP_NAMES, workers=workers,
                           numerics=NATIVE)  # fmt: skip
    assert len(notes) == 3 and notes[0] == notes[1] == notes[2], notes
    note = notes[0]
    assert note["use"] and 2.0 < note["rho"] < 2.6, note
    assert note["cost_fd"] == 6 and note["cost_sens"] < 6


@pytest.mark.usefixtures("mmr_fit")
@pytest.mark.slow  # ~3 fits of 3 keys on the native core
def test_full_auto_fit_is_bitwise_the_same_on_workers_1_2_4(monkeypatch, cv):
    """The whole fit and not only the choice: E⁰, k⁰, D on one CV under "auto" with
    workers 1, 2 and 4 (a pool of 3, the batch) gives the same choice record, fitted
    values, ±1σ and rounds, bit for bit."""
    E, t, i_F = cv
    sweeps = [fit.Sweep("cv", E, i_F, WAVE, time_s=t)]
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "auto")
    runs = []
    for workers in (1, 2, 4):
        notes = []
        monkeypatch.setattr(fit, "_note_choice", notes.append)
        out = fit.fit_sweeps(sweeps, GUESS, PLANAR, ["E0", "k0_cm_s", "D_cm2_s"],
                             workers=workers, numerics=NATIVE, max_evaluations=6)  # fmt: skip
        runs.append((notes, out))

    def bits(d):
        return list(d), np.array(list(d.values()), float).tobytes()

    (notes0, out0), *rest = runs
    assert len(notes0) == 1 and "rho" in notes0[0]
    for notes, out in rest:
        assert notes == notes0 and out.n_evaluations == out0.n_evaluations
        assert bits(out.values) == bits(out0.values) and bits(out.errors) == bits(out0.errors)


# ----------------------------------------------------------------- on the native core
@pytest.mark.usefixtures("mmr_fit")
@pytest.mark.slow
def test_one_sweep_jacobian_matches_differences_within_their_noise(monkeypatch, cv):
    """A one-sweep fit with a sloping capacitance (k⁰, D; C_dl and a linear background
    projected) on the native core: the sensitivity Jacobian at the start agrees with scipy's
    differences within their DIFF_STEP noise, judged against a central reference
    (_start_jacobians)."""
    E, t, i_F = cv
    i = i_F + 5e-6 * (1 + 0.8 * (E - 0.2) / 0.5) * np.gradient(E, t)
    bg = bgm.Background({1: ((0.3, 0.5),), 2: ((0.3, 0.5),)}, None, 1)
    sweeps = [fit.Sweep("cv", E, i, WAVE, time_s=t, background=bg)]
    J, Jfd, Jc, _, note = _start_jacobians(monkeypatch, sweeps, GUESS, ["k0_cm_s", "D_cm2_s",
                                                                        "Cdl_uF"])  # fmt: skip
    assert note["use"] and note["answered"] == 2
    _within_difference_noise(J, Jfd, Jc)


def _two_sweeps():
    sweeps = []
    for v in (0.05, 0.5):
        w = Waveform(technique="CV", E_start=0.6, E_vertex=-0.2, scan_rate_V_s=v)
        truth = replace(TRUTH, E0=0.22, k0_cm_s=3e-3, D_ox_cm2_s=6.5e-6, D_red_cm2_s=6.5e-6)
        s = engine.run(truth, PLANAR, w, numerics=NATIVE)
        i = s.current + 2e-6 * np.gradient(s.potential, s.time)
        sweeps.append(fit.Sweep(f"{v}", s.potential, i, w, time_s=s.time))
    return sweeps


TWO_SWEEP_NAMES = ["E0", "k0_cm_s", "D_cm2_s", "Cdl_uF"]
TWO_SWEEP_START = replace(TRUTH, E0=0.2, k0_cm_s=1e-3, D_ox_cm2_s=5e-6, D_red_cm2_s=5e-6)


@pytest.mark.usefixtures("mmr_fit")
@pytest.mark.slow
def test_two_sweep_jacobian_matches_differences_within_their_noise(monkeypatch):
    """A two-sweep fit (E⁰, k⁰, D, C_dl per sweep) on the native core: as the one-sweep
    test."""
    J, Jfd, Jc, _, note = _start_jacobians(
        monkeypatch, _two_sweeps(), TWO_SWEEP_START, TWO_SWEEP_NAMES
    )
    assert note["use"] and note["answered"] == 3
    _within_difference_noise(J, Jfd, Jc)


@pytest.mark.usefixtures("mmr_fit")
@pytest.mark.slow
def test_two_sweep_fitted_values_agree_both_ways(monkeypatch):
    """The two-sweep fit by sensitivities and by differences: the true values within the
    two-sweep fit's tolerances (E⁰ 2 mV, k⁰ and D 5 %) and each other's σ; sensitivities in
    fewer rounds."""
    outs = {}
    for mode in ("on", "off"):
        monkeypatch.setattr(fit, "FIT_SENSITIVITIES", mode)
        outs[mode] = fit.fit_sweeps(_two_sweeps(), TWO_SWEEP_START, PLANAR, TWO_SWEEP_NAMES,
                                    workers=1, numerics=NATIVE)  # fmt: skip
    on, off = outs["on"], outs["off"]
    assert on.success and off.success
    for out in (on, off):
        assert out.values["E0"] == pytest.approx(0.22, abs=2e-3)
        assert out.values["k0_cm_s"] == pytest.approx(3e-3, rel=0.05)
        assert out.values["D_cm2_s"] == pytest.approx(6.5e-6, rel=0.05)
    for key in ("E0", "k0_cm_s", "D_cm2_s"):
        assert abs(on.values[key] - off.values[key]) <= 0.1 * off.errors[key] + 1e-12 * abs(
            off.values[key]
        ), key
    assert on.n_evaluations < off.n_evaluations


@pytest.mark.usefixtures("mmr_fit")
@pytest.mark.slow
def test_behind_ru_the_ru_and_each_cdl_column_agree(monkeypatch):
    """A coupled fit behind R_u (k⁰, R_u, C_dl of each of two sweeps as optimiser variables):
    every column by sensitivities within the differences' noise, including R_u and the C_dl
    columns, which are zero outside their own sweep."""
    truth = replace(TRUTH, Ru_ohm=150.0)
    sweeps = []
    for k, v in enumerate((0.1, 0.5)):
        w = Waveform(technique="CV", scan_rate_V_s=v)
        s = engine.run(truth, PLANAR, w, numerics=NATIVE, Cdl_F=2e-6)
        sweeps.append(fit.Sweep(f"cv{k}", s.potential, s.current, w, time_s=s.time))
    start = replace(truth, k0_cm_s=5e-3, Ru_ohm=100.0)
    J, Jfd, Jc, _, note = _start_jacobians(monkeypatch, sweeps, start, ["k0_cm_s", "Ru_ohm",
                                                                        "Cdl_uF"])  # fmt: skip
    assert note["use"] and note["answered"] == 4
    _within_difference_noise(J, Jfd, Jc, loose=(2, 3))
    n0 = int(fit._prepare(sweeps[0]).w.sum())
    assert not J[n0:, 2].any() and not J[:n0, 3].any()


@pytest.mark.usefixtures("mmr_fit")
@pytest.mark.slow
def test_an_unanswered_key_is_scipys_difference_column(monkeypatch, cv):
    """Marcus λ is not answered by the core: its column is scipy's difference, bit for bit
    (same steps, same points through the batch), beside k⁰'s sensitivity column."""
    E, t, _ = cv
    truth = Chemistry(kinetics="marcus", k0_cm_s=2e-3, lambda_eV=0.8, D_ox_cm2_s=7e-6,
                      D_red_cm2_s=7e-6)  # fmt: skip
    s = engine.run(truth, PLANAR, WAVE, numerics=NATIVE)
    sweeps = [fit.Sweep("cv", s.potential, s.current, WAVE, time_s=s.time)]
    start = replace(truth, k0_cm_s=4e-3, lambda_eV=0.6)
    J, Jfd, _, _, note = _start_jacobians(monkeypatch, sweeps, start, ["k0_cm_s", "lambda_eV"])
    assert note["use"] and note["answered"] == 1
    assert np.array_equal(J[:, 1], Jfd[:, 1])
    assert not np.array_equal(J[:, 0], Jfd[:, 0])


@pytest.mark.usefixtures("mmr_fit")
@pytest.mark.slow
def test_eager_jacobian_reads_the_residual_cache(monkeypatch, cv):
    """With sensitivities on, every base residual runs with them and the Jacobian at the
    accepted point simulates nothing: sensitivity runs = base rounds, no plain run after the
    probe, and rounds = residual evaluations + the probe."""
    E, t, i_F = cv
    calls = {"sens": 0, "plain": 0}
    sens_run, plain_run = fit._simulate_sens, fit._simulate

    def counted_sens(args):
        calls["sens"] += 1
        return sens_run(args)

    def counted_plain(job):
        calls["plain"] += 1
        return plain_run(job)

    monkeypatch.setattr(fit, "_simulate_sens", counted_sens)
    monkeypatch.setattr(fit, "_simulate", counted_plain)
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "on")
    sols = []
    least = fit._least_squares

    def keep(*a, **k):
        sols.append(least(*a, **k))
        return sols[-1]

    monkeypatch.setattr(fit, "_least_squares", keep)
    out = fit.fit_sweeps([fit.Sweep("cv", E, i_F, WAVE, time_s=t)], GUESS, PLANAR,
                         ["k0_cm_s", "D_cm2_s"], workers=1, numerics=NATIVE,
                         max_evaluations=4)  # fmt: skip
    sol = sols[0]
    assert sol.njev >= 2
    assert calls["plain"] == 1  # the probe's plain run, nothing after it
    assert calls["sens"] == sol.nfev  # the probe's and every later base point's
    # rounds: the probe's two, then one per later base point
    assert out.n_evaluations == sol.nfev + 1


@pytest.mark.parametrize("why", ["off"])
def test_no_probe_where_differences_are_kept(monkeypatch, cv, why):
    """FIT_SENSITIVITIES "off" never probes and gives
    scipy's own differences (jac None). A pool as large as the batch no longer skips the
    probe (test_pool_as_large_as_the_batch_probes_and_chooses_as_serial)."""
    E, t, i_F = cv
    seen = {}

    def spy(residual, x0, bounds, max_nfev, columns, jac=None):
        seen["jac"] = jac
        raise _Stop

    probed = []
    monkeypatch.setattr(fit, "_least_squares", spy)
    monkeypatch.setattr(fit, "_probe_sens", lambda a: probed.append(a))
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "off" if why == "off" else "auto")
    numerics = NATIVE
    with pytest.raises(_Stop):
        fit.fit_sweeps([fit.Sweep("cv", E, i_F, WAVE, time_s=t)], GUESS, PLANAR,
                       ["k0_cm_s", "D_cm2_s"], workers=1, numerics=numerics)  # fmt: skip
    assert seen["jac"] is None and not probed


@pytest.mark.usefixtures("mmr_fit")
@pytest.mark.parametrize("workers", [1, 2, 4])
def test_pool_as_large_as_the_batch_probes_and_chooses_as_serial(monkeypatch, cv, workers):
    """FIT_SENSITIVITIES "auto" probes on any pool, a pool of 2 or 4 for a batch of 2
    columns × 1 sweep included (an earlier rule skipped the probe there and kept
    differences), and its record is workers=1's, bit for bit: the choice does not depend on
    the worker count."""
    E, t, i_F = cv
    notes = []

    def spy(residual, x0, bounds, max_nfev, columns, jac=None):
        raise _Stop

    monkeypatch.setattr(fit, "_least_squares", spy)
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "auto")
    monkeypatch.setattr(fit, "_note_choice", notes.append)
    for w in (1, workers):
        with pytest.raises(_Stop):
            fit.fit_sweeps([fit.Sweep("cv", E, i_F, WAVE, time_s=t)], GUESS, PLANAR,
                           ["k0_cm_s", "D_cm2_s"], workers=w, numerics=NATIVE)  # fmt: skip
    serial, pooled = notes
    assert "rho" in serial and serial == pooled


# ----------------------------------------------------------------- regressions, 1
def _protonated(pH=0.0, k=1.0):
    """O + e⁻ ⇌ R (BV) with R + H⁺ ⇌ HR, pKa 0, not lumped: the pH resolution writes the
    fitted k into the step's kb too (k·10^−pKa), so C1.k is not the run's key alone."""
    return MechanismSpec(
        "prot", (SpeciesSpec("O", 7e-6, 1.0), SpeciesSpec("R", 7e-6, 0.0),
                 SpeciesSpec("HR", 7e-6, 0.0)),
        (ElectronTransfer("O", "R", 0.0, k0_cm_s=2e-3),),
        (ChemicalStep("protonation", ("R",), ("HR",), k, pKa=0.0),), pH=pH,
    )  # fmt: skip


def test_keys_that_do_not_move_their_run_key_alone_are_differenced():
    """D.all fitted with D.O (_apply sets D.O last, so D.all moves R
    only) and a protonation's k (the resolution writes it into kb) are not the run's own
    keys; E⁰, k⁰ and D.O are."""
    spec = from_chemistry(TRUTH)
    keys = ["D.all", "D.Ox", "ET1.E0", "ET1.k0"]
    theta = np.array([np.log10(7e-6), np.log10(7e-6), 0.0, np.log10(2e-3)])
    assert list(fit._keys_alone(spec, keys, theta, [None])) == [False, True, True, True]
    # a variable a later key overwrites moves nothing (its column is 0)
    d = np.log10(7e-6)
    assert list(fit._keys_alone(spec, ["D.Ox", "D.all"], np.array([d, d]), [None])) == [
        False, True]  # fmt: skip
    three = fit._keys_alone(spec, ["D.all", "D.Ox", "D.Red"], np.array([d, d, d]), [None])
    assert list(three) == [False, True, True]
    # the probe's step landing on the overwriting value does not hide it
    c = d - 1e-3
    assert list(fit._keys_alone(spec, ["D.Ox", "D.all"], np.array([c, d]), [None])) == [
        False, True]  # fmt: skip
    three = fit._keys_alone(spec, ["D.all", "D.Ox", "D.Red"], np.array([c, d, d]), [None])
    assert list(three) == [False, True, True]
    # and a key whose value the spec stores rescaled (S.c_mM) is not refused for rounding
    conc = replace(TRUTH, c_ox_mM=1.3)
    keys = ["S.c_mM", "ET1.k0"]
    assert fit._keys_alone(from_chemistry(conc), keys, np.array([np.log10(3), -3.0]),
                           [None]).all()  # fmt: skip
    prot = _protonated()
    theta = np.array([0.0, np.log10(2e-3)])
    assert list(fit._keys_alone(prot, ["C1.k", "ET1.k0"], theta, [0.0])) == [False, True]


@pytest.mark.usefixtures("mmr_fit")
@pytest.mark.slow
def test_overlapping_and_resolved_keys_have_correct_columns(monkeypatch):
    """The two cases above in a fit: their columns are differences (within the noise of the
    central reference), where the core's own columns were 10× and 27 % off."""
    wave = Waveform(technique="LSV", E_start=0.4, E_vertex=-0.4, scan_rate_V_s=0.1)
    spec = from_chemistry(TRUTH)
    s = engine.run(spec, PLANAR, wave, numerics=NATIVE)
    sweeps = [fit.Sweep("lsv", s.potential, s.current, wave, time_s=s.time)]
    J, Jfd, Jc, _, note = _start_jacobians(monkeypatch, sweeps, spec, ["D.all", "D.Ox"])
    assert note["answered"] == 1 and np.array_equal(J[:, 0], Jfd[:, 0])
    _within_difference_noise(J[:, 1:], Jfd[:, 1:], Jc[:, 1:])
    prot = _protonated()
    s = engine.run(prot, PLANAR, wave, numerics=NATIVE)
    sweeps = [fit.Sweep("lsv", s.potential, s.current, wave, time_s=s.time)]
    J, Jfd, Jc, _, note = _start_jacobians(monkeypatch, sweeps, prot, ["C1.k", "ET1.k0"])
    assert note["answered"] == 1 and np.array_equal(J[:, 0], Jfd[:, 0])
    _within_difference_noise(J[:, 1:], Jfd[:, 1:], Jc[:, 1:])


def test_lumped_fast_steps_are_refused_before_any_probe():
    """A fast (lumped) step is refused by _sens_refusal itself, so the fit
    does not run a probe it cannot use."""
    spec = replace(_protonated(pH=3.0), chemistry=(
        ChemicalStep("protonation", ("R",), ("HR",), 1e10, pKa=7.0, fast=True),))  # fmt: skip
    job = (spec, PLANAR, WAVE, np.linspace(0, 10, 11), None, NATIVE)
    assert "lumped" in fit._sens_refusal(job, False)
    assert fit._sens_refusal((from_chemistry(TRUTH), *job[1:]), False) is None


# ------------------------------------------- Numerics.equilibrium
ROWS = Numerics(engine="native", equilibrium="algebraic")


def test_fast_steps_on_the_rows_are_refused_without_raising():
    """With numerics.equilibrium "algebraic" a fast step runs as an
    equilibrium row, which the core refuses for sens_keys; _sens_refusal says so (sweep and
    coupled jobs) instead of resolving the spec for lumping, which raises on what only the
    rows run (Marcus on a form). Without a fast step the option changes nothing."""
    t = np.linspace(0, 10, 11)
    marcus = _refused("Marcus on a lumped form", 1e7, True)
    prot = replace(_protonated(pH=3.0), chemistry=(
        ChemicalStep("protonation", ("R",), ("HR",), 1e10, pKa=7.0, fast=True),))  # fmt: skip
    for spec in (marcus, prot):
        why = fit._sens_refusal((spec, PLANAR, WAVE, t, None, ROWS), False)
        assert "equilibrium rows" in why
        coupled = (spec, PLANAR, WAVE, t, None, 1e-6, None, ROWS)
        assert "equilibrium rows" in fit._sens_refusal(coupled, True)
    plain = (from_chemistry(TRUTH), PLANAR, WAVE, t, None, ROWS)
    assert fit._sens_refusal(plain, False) is None


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["auto", "on"])
def test_a_fit_on_the_rows_keeps_differences_and_recovers(monkeypatch, mode):
    """CV fit of Marcus on a form, on the rows, with sensitivities asked for: the
    choice records the rows' refusal and the fit is the differenced one (E0, k0 back)."""
    wave, t = Waveform("CV", 0.25, -0.45, 0.1), np.linspace(0, 14.0, 2801)
    truth = _refused("Marcus on a lumped form", 1e7, True)
    sim = engine.run(truth, PLANAR, wave, t_eval=t, numerics=ROWS)
    sweep = fit.Sweep("cv", sim.potential, sim.current, wave, time_s=t)
    start = truth.with_value("ET1.E0", 0.02).with_value("ET1.k0", truth.get("ET1.k0") / 3)
    notes = []
    monkeypatch.setattr(fit, "_note_choice", notes.append)
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", mode)
    out = fit.fit_sweeps([sweep], start, PLANAR, ["ET1.E0", "ET1.k0"], workers=1,
                         numerics=ROWS, max_evaluations=60)  # fmt: skip
    assert notes and not notes[0]["use"] and "equilibrium rows" in notes[0]["reason"]
    assert out.values["ET1.E0"] == pytest.approx(0.0, abs=2e-4)
    assert out.values["ET1.k0"] == pytest.approx(1e-2, rel=2e-2)


# ----------------------------------------------------------------- regressions, 2
def _behind_ru_sweep(truth, v=0.1):
    w = Waveform(technique="CV", scan_rate_V_s=v)
    s = engine.run(truth, PLANAR, w, numerics=NATIVE, Cdl_F=2e-6)
    return fit.Sweep(f"cv{v}", s.potential, s.current, w, time_s=s.time)


@pytest.mark.usefixtures("mmr_fit")
@pytest.mark.slow
def test_coupled_eager_jacobian_reads_the_cache(monkeypatch):
    """Behind R_u as at R_u = 0: after the probe every base point runs with sensitivities,
    nothing plain, the Jacobian simulates nothing, and the probe counts two rounds."""
    truth = replace(TRUTH, Ru_ohm=150.0)
    calls = {"sens": 0, "plain": 0}
    sens_run, plain_run = fit._simulate_sens, fit._simulate_coupled

    def counted_sens(args):
        calls["sens"] += 1
        return sens_run(args)

    def counted_plain(job):
        calls["plain"] += 1
        return plain_run(job)

    sols, least = [], fit._least_squares

    def keep(*a, **k):
        sols.append(least(*a, **k))
        return sols[-1]

    monkeypatch.setattr(fit, "_simulate_sens", counted_sens)
    monkeypatch.setattr(fit, "_simulate_coupled", counted_plain)
    monkeypatch.setattr(fit, "_least_squares", keep)
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "on")
    out = fit.fit_sweeps([_behind_ru_sweep(truth)], replace(truth, k0_cm_s=5e-3), PLANAR,
                         ["k0_cm_s", "Cdl_uF"], workers=1, numerics=NATIVE,
                         max_evaluations=3)  # fmt: skip
    sol = sols[0]
    assert sol.njev >= 2
    assert calls["plain"] == 2  # the C_dl start (R_u = 0) and the probe's plain run
    assert calls["sens"] == sol.nfev
    assert out.n_evaluations == sol.nfev + 1


@pytest.mark.usefixtures("mmr_fit")
@pytest.mark.slow
def test_coupled_overlapping_keys_are_differenced(monkeypatch):
    """Behind R_u too, D.all fitted with D.Ox is a difference column (bit
    for bit scipy's) and D.Ox's sensitivity column is within the noise."""
    truth = from_chemistry(replace(TRUTH, Ru_ohm=150.0))
    J, Jfd, Jc, _, note = _start_jacobians(monkeypatch, [_behind_ru_sweep(truth)], truth,
                                           ["D.all", "D.Ox", "Cdl_uF"])  # fmt: skip
    assert note["use"] and note["answered"] == 2
    assert np.array_equal(J[:, 0], Jfd[:, 0])
    _within_difference_noise(J[:, 1:], Jfd[:, 1:], Jc[:, 1:], loose=(1,))
