"""The fit's Jacobian choice with class (c) plain runs on BDF.

What is checked: solution.AUTO_INTEGRATOR runs class (c) on BDF; a fit's pin
(solution.auto_pinned) resolves "auto" in every class and never takes BDF with
sensitivities; _plain_work_of weighs each core run by its own integrator's counted model
(SENS_COST_BDF_* for BDF); _sens_choice compares a sweep's plain run bit for bit only when
it ran on MassMatrixRadau, otherwise demands a MassMatrixRadau sensitivity run, weighs both
arms with β = W_plain / W_MMR, and at β = 1 reproduces the earlier, unweighted rule exactly
(record included); a fit that takes sensitivities runs every plain run on MassMatrixRadau
(bit for bit the fit pinned to it), one that keeps differences runs on BDF; and the choice
and the fit are the same for any number of workers, the pin reaching the pool's spawned
workers.
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from echemlab import engine, fit, solution
from echemlab.params import Chemistry, Electrode, Numerics, Waveform

MMR = "MassMatrixRadau"
NATIVE = Numerics(engine="native")
PLANAR = Electrode(geometry="planar", area_mm2=7.07)
WAVE = Waveform(technique="CV", scan_rate_V_s=0.1)
TRUTH = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3, D_ox_cm2_s=7e-6, D_red_cm2_s=7e-6)
GUESS = replace(TRUTH, k0_cm_s=2e-2, D_ox_cm2_s=4e-6, D_red_cm2_s=4e-6)
KEYS = ["E0", "k0_cm_s", "D_cm2_s"]


def _probe(rho, plain_work=1.0, beta=1.0, plain=MMR, sens=MMR, moved=0.0):
    """A probe as _probe_sens gives it: sensitivity-run work (W_MMR, (ρ − 1)·W_MMR), the
    plain run's integrator, its work β·W_MMR, and its current `moved` off the other's."""
    cur = np.ones(4)
    work = (plain_work, (rho - 1.0) * plain_work)
    runs = {"plain": (plain,), "sens": (sens,), "work": beta * plain_work}
    return (cur + moved, (cur.copy(), np.zeros((4, 1)), work), runs)


def _old_rule(rho, sweeps, fd_left, batch):
    """_sens_choice's earlier "auto" rule, without β: (ρ − 1)·S + B_fd < B."""
    cost_sens = (rho - 1.0) * sweeps + fd_left
    return cost_sens < batch, cost_sens


# ----------------------------------------------------------------- pieces, no simulation
def test_class_c_runs_on_bdf_and_a_pin_overrides_every_class():
    """The table and the pin: "auto" is the pin in every class, the pin is undone
    on leaving, and a run with sensitivities never resolves to BDF."""
    assert solution.AUTO_INTEGRATOR == {"a": MMR, "b": MMR, "c": "BDF"}
    assert solution.resolve_integrator("auto", classify=lambda: "c") == "BDF"
    assert solution.resolve_integrator("auto", classify=lambda: "c", sensitivities=True) == MMR
    with solution.auto_pinned(MMR):
        assert solution.resolve_integrator("auto", classify=lambda: "c") == MMR
        assert solution.resolve_integrator("auto") == MMR  # no class needed under a pin
        assert solution.resolve_integrator("BDF") == "BDF"  # an explicit name is kept
        with solution.auto_pinned(None):  # a nested pin of the table
            assert solution.resolve_integrator("auto", classify=lambda: "c") == "BDF"
    with solution.auto_pinned("BDF"):
        assert solution.resolve_integrator("auto", classify=lambda: "a") == "BDF"
        assert solution.resolve_integrator("auto", sensitivities=True) == MMR
    assert solution.resolve_integrator("auto", classify=lambda: "a") == MMR
    with pytest.raises(ValueError):
        with solution.auto_pinned("auto"):
            pass


def test_plain_work_weighs_each_run_by_its_own_integrator():
    """BDF: nfev + 5.2·nlu + 4.2·steps; MassMatrixRadau (and scipy's Radau): its own pair;
    summed over the core runs; None when a count is missing."""
    bdf = {"method": "BDF", "nfev": 100, "nlu": 10, "steps": 20}
    mmr = {"method": MMR, "nfev": 50, "nlu": 4, "steps": 6}
    assert fit._plain_work_of([bdf]) == 100 + 5.2 * 10 + 4.2 * 20
    assert fit._plain_work_of([bdf, mmr]) == pytest.approx(
        100 + 5.2 * 10 + 4.2 * 20 + 50 + fit.SENS_COST_LU * 4 + fit.SENS_COST_STEP * 6
    )
    assert fit._plain_work_of([]) == 0.0
    assert fit._plain_work_of([{"method": "BDF", "nfev": 1}]) is None


@pytest.mark.parametrize("rho", [1.5, 2.3, 3.1, 4.0, 5.1])
@pytest.mark.parametrize(("sweeps", "keys", "left"), [(1, 2, 0), (1, 3, 1), (2, 3, 0), (2, 4, 1)])
def test_beta_one_reproduces_the_old_choice_exactly(monkeypatch, rho, sweeps, keys, left):
    """Every plain run on MassMatrixRadau: β is 1 (set, not computed) and the choice and
    its costs are the unweighted rule's, bit for bit, whatever the plain run's counted work
    says."""
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "auto")
    answered = np.array([True] * (keys - left) + [False] * left)
    probes = [_probe(rho, plain_work=1.0 + k, beta=0.3) for k in range(sweeps)]
    use, record = fit._sens_choice(probes, answered, lambda m: int(m.sum()) * sweeps, sweeps,
                                   keys * sweeps)  # fmt: skip
    old_use, old_cost = _old_rule(record["rho"], sweeps, left * sweeps, keys * sweeps)
    assert record["beta"] == 1.0
    assert use is old_use and record["cost_sens"] == old_cost
    assert record["cost_fd"] == keys * sweeps


def test_beta_weighs_bdf_plain_runs(monkeypatch):
    """Plain runs on BDF at β = W_BDF / W_MMR (summed over the sweeps): sensitivities cost
    ρ·S + B_fd against β·(S + B). A benchmarked two-sweep fit's numbers (ρ 2.30, β 0.48, S
    2, B 6) keep differences, which at β = 1 would take sensitivities; a fit with many keys
    and one sweep still takes them."""
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "auto")
    probes = [_probe(2.3, beta=0.48, plain="BDF", moved=1e-9)] * 2
    use, record = fit._sens_choice(probes, np.ones(3, bool), lambda m: 2 * int(m.sum()), 2, 6)
    assert not use and record["beta"] == pytest.approx(0.48)
    assert record["cost_sens"] == pytest.approx((2.3 - 0.48) * 2)
    assert record["cost_fd"] == pytest.approx(0.48 * 6)
    assert fit._sens_choice([_probe(2.3)] * 2, np.ones(3, bool), lambda m: 2 * int(m.sum()),
                            2, 6)[0]  # fmt: skip
    many = [_probe(2.3, beta=0.5, plain="BDF", moved=1e-9)]
    use, record = fit._sens_choice(many, np.ones(8, bool), lambda m: int(m.sum()), 1, 8)
    assert use and record["cost_sens"] < record["cost_fd"]
    # β from the summed work, not the mean of the sweeps' ratios: (0.4·1 + 0.8·3) / 4
    mixed = [_probe(2.0, plain_work=1.0, beta=0.4, plain="BDF"),
             _probe(2.0, plain_work=3.0, beta=0.8, plain="BDF")]  # fmt: skip
    assert fit._sens_choice(mixed, np.ones(2, bool), lambda m: 0, 2, 4)[1]["beta"] == (
        pytest.approx(0.7)
    )


def test_difference_columns_beside_sensitivities_cost_full_mmr(monkeypatch):
    """With sensitivities taken, the columns left to
    differences run on MassMatrixRadau (pinned), so they cost B_fd, not β·B_fd. ρ 1.8,
    β 0.5, 2 of 5 columns differenced: ρ·S + B_fd = 3.8 against β·(S + B) = 3.0, so
    differences (β·B_fd would have taken sensitivities, 2.8 against 3.0); at β = 1 the
    same probes give the old rule's choice and costs, bit for bit."""
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "auto")
    answered = np.array([True, True, True, False, False])
    cost = lambda m: int(m.sum())  # noqa: E731
    use, record = fit._sens_choice([_probe(1.8, beta=0.5, plain="BDF", moved=1e-9)], answered,
                                   cost, 1, 5)  # fmt: skip
    assert not use and record["fd_left"] == 2
    assert record["cost_sens"] == pytest.approx((1.8 - 0.5) * 1 + 2)
    assert record["cost_fd"] == pytest.approx(0.5 * 5)
    use, record = fit._sens_choice([_probe(1.8)], answered, cost, 1, 5)
    old_use, old_cost = _old_rule(record["rho"], 1, 2, 5)
    assert record["beta"] == 1.0 and use is old_use is True
    assert record["cost_sens"] == old_cost and record["cost_fd"] == 5


def test_a_bdf_plain_run_needs_a_mmr_sensitivity_run(monkeypatch):
    """A BDF plain run is not compared bit for bit (its current differs by BDF's error),
    but its sensitivity run must be MassMatrixRadau's; a sweep whose plain run was
    MassMatrixRadau is still compared bit for bit beside it; even "on" refuses."""
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "on")
    ok = _probe(2.0, beta=0.5, plain="BDF", moved=1e-9)
    assert fit._sens_choice([ok], np.ones(1, bool), lambda m: 0, 1, 1)[0]
    use, record = fit._sens_choice([_probe(2.0, beta=0.5, plain="BDF", sens="BDF")],
                                   np.ones(1, bool), lambda m: 0, 1, 1)  # fmt: skip
    assert not use and "not on MassMatrixRadau" in record["reason"]
    nothing = _probe(2.0, beta=0.5, plain="BDF")
    nothing[2]["sens"] = ()  # a sensitivity run that ran no core
    assert not fit._sens_choice([nothing], np.ones(1, bool), lambda m: 0, 1, 1)[0]
    moved_mmr = _probe(2.0, moved=1e-15)
    use, record = fit._sens_choice([ok, moved_mmr], np.ones(1, bool), lambda m: 0, 2, 2)
    assert not use and "differs" in record["reason"]


def test_bdf_plain_runs_without_counts_keep_differences(monkeypatch):
    """No counted work for a BDF plain run (or for the sensitivity run): no β, no guess;
    differences in "auto", with a finite batch on record."""
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "auto")
    blind = _probe(1.1, beta=0.5, plain="BDF")
    blind[2]["work"] = None
    use, record = fit._sens_choice([blind], np.ones(5, bool), lambda m: 0, 1, 5)
    assert not use and math.isnan(record["beta"]) and record["cost_sens"] == math.inf
    assert record["cost_fd"] == 5
    cur, (scur, d, _), runs = _probe(1.1, beta=0.5, plain="BDF")
    use, record = fit._sens_choice([(cur, (scur, d, None), runs)], np.ones(5, bool),
                                   lambda m: 0, 1, 5)  # fmt: skip
    assert not use and record["rho"] == math.inf


def test_a_fit_integrator_outside_the_list_is_refused(monkeypatch, cv):
    """FIT_INTEGRATOR is "auto" or MassMatrixRadau; anything else is refused before any run."""
    E, t, i_F = cv
    monkeypatch.setattr(fit, "FIT_INTEGRATOR", "BDF")
    with pytest.raises(ValueError, match="FIT_INTEGRATOR"):
        fit.fit_sweeps([fit.Sweep("cv", E, i_F, WAVE, time_s=t)], GUESS, PLANAR, KEYS,
                       workers=1, numerics=NATIVE, max_evaluations=1)  # fmt: skip


# ----------------------------------------------------------------- fits on the native core
@pytest.fixture(scope="module")
def cv():
    """The true CV on the native core: potential, time, faradaic current."""
    s = engine.run(TRUTH, PLANAR, WAVE, numerics=NATIVE)
    return s.potential, s.time, s.current


def _fit(monkeypatch, sweeps, model, keys, mode, workers=1, pinned="auto", **kw):
    """(choice record, outcome, integrators of every core run outside the probe) of a fit
    in this process; the probe logs its own runs, so they are not in the list."""
    notes = []
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", mode)
    monkeypatch.setattr(fit, "FIT_INTEGRATOR", pinned)
    monkeypatch.setattr(fit, "_note_choice", notes.append)
    with solution.run_log() as log:
        out = fit.fit_sweeps(sweeps, model, PLANAR, keys, workers=workers, numerics=NATIVE,
                             max_evaluations=kw.pop("max_evaluations", 6), **kw)  # fmt: skip
    assert len(notes) == 1
    return notes[0], out, [r["method"] for r in log]


def _bits(d):
    return list(d), np.array(list(d.values()), float).tobytes()


def _same_fit(a, b):
    """Two outcomes alike bit for bit: values, ±1σ, rounds, and each sweep's C_dl, its σ
    and simulated current (the shared values alone missed a C_dl)."""
    assert _bits(a.values) == _bits(b.values) and _bits(a.errors) == _bits(b.errors)
    assert a.n_evaluations == b.n_evaluations and len(a.sweeps) == len(b.sweeps)
    for sa, sb in zip(a.sweeps, b.sweeps):
        assert np.float64(sa.cdl_uF).tobytes() == np.float64(sb.cdl_uF).tobytes()
        assert np.float64(sa.cdl_err_uF).tobytes() == np.float64(sb.cdl_err_uF).tobytes()
        assert sa.simulated_A.tobytes() == sb.simulated_A.tobytes()


@pytest.mark.slow
def test_a_fit_that_takes_sensitivities_runs_its_residuals_on_mmr(monkeypatch, cv):
    """Sensitivities taken ("on") with a class (c) plain run on BDF: every run after the
    probe is MassMatrixRadau, the start round is the sensitivity run's, and the fit is bit
    for bit the fit pinned to MassMatrixRadau (residual and Jacobian from one integrator)."""
    E, t, i_F = cv
    sweeps = [fit.Sweep("cv", E, i_F, WAVE, time_s=t)]
    note, out, runs = _fit(monkeypatch, sweeps, GUESS, KEYS, "on")
    assert note["use"] and 0.0 < note["beta"] < 1.0, note
    assert runs and set(runs) == {MMR}
    pinned_note, pinned, _ = _fit(monkeypatch, sweeps, GUESS, KEYS, "on", pinned=MMR)
    assert pinned_note["beta"] == 1.0 and pinned_note["rho"] == note["rho"]
    _same_fit(out, pinned)


@pytest.mark.slow
def test_a_fit_that_keeps_differences_runs_on_bdf(monkeypatch, cv):
    """ "auto" on one CV, three keys: ρ ≈ 2.3 against β ≈ 0.5 keeps differences, which the
    rule at β = 1 (the fit pinned to MassMatrixRadau) would not; every run is BDF."""
    E, t, i_F = cv
    sweeps = [fit.Sweep("cv", E, i_F, WAVE, time_s=t)]
    note, out, runs = _fit(monkeypatch, sweeps, GUESS, KEYS, "auto")
    assert not note["use"] and 0.0 < note["beta"] < 1.0, note
    assert runs and set(runs) == {"BDF"}
    pinned_note, _, pinned_runs = _fit(monkeypatch, sweeps, GUESS, KEYS, "auto", pinned=MMR)
    assert pinned_note["use"] and set(pinned_runs) == {MMR}


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["auto", "on"])
def test_bdf_c_fit_is_bitwise_the_same_on_workers_1_and_3(monkeypatch, cv, mode):
    """Under BDF-c: the same record and the same fit, bit for bit, serially and on a
    pool of 3 (the batch), with differences on BDF ("auto") and with sensitivities, whose
    MassMatrixRadau pin has to reach the spawned workers ("on")."""
    E, t, i_F = cv
    sweeps = [fit.Sweep("cv", E, i_F, WAVE, time_s=t)]
    note1, out1, _ = _fit(monkeypatch, sweeps, GUESS, KEYS, mode, workers=1)
    note3, out3, _ = _fit(monkeypatch, sweeps, GUESS, KEYS, mode, workers=3)
    assert note1 == note3 and note1["use"] is (mode == "on")
    _same_fit(out1, out3)


@pytest.mark.slow
def test_coupled_fit_with_sensitivities_is_the_mmr_fit(monkeypatch):
    """Behind R_u with C_dl (class (c) on BDF): with sensitivities taken the coupled path
    keeps the sensitivity run's start round and warm start and runs on MassMatrixRadau
    after the probe, so the fit is bit for bit the one pinned to it, and the pooled fit
    the serial one (the C_dl start given: its projection runs before the choice, on
    "auto")."""
    truth = replace(TRUTH, Ru_ohm=150.0)
    w = Waveform(technique="CV", scan_rate_V_s=0.1)
    s = engine.run(truth, PLANAR, w, numerics=NATIVE, Cdl_F=2e-6)
    sweeps = [fit.Sweep("cv", s.potential, s.current, w, time_s=s.time)]
    start = replace(truth, k0_cm_s=5e-3)
    keys = ["k0_cm_s", "Cdl_uF"]
    kw = {"cdl_start_uF": 1.5, "max_evaluations": 4}
    note, serial, runs = _fit(monkeypatch, sweeps, start, keys, "on", **kw)
    assert note["use"] and 0.0 < note["beta"] < 1.0, note
    assert runs and set(runs) == {MMR}
    _, pooled, _ = _fit(monkeypatch, sweeps, start, keys, "on", workers=2, **kw)
    _same_fit(pooled, serial)
    _, pinned, _ = _fit(monkeypatch, sweeps, start, keys, "on", pinned=MMR, **kw)
    _same_fit(serial, pinned)


@pytest.mark.slow
def test_a_mixed_jacobians_difference_columns_run_on_mmr(monkeypatch):
    """Marcus λ is not answered by the core, so with sensitivities taken its
    column is differenced beside k⁰'s sensitivity column. Those difference points run on
    MassMatrixRadau serially (no run after the probe is BDF) and through the pool's batch
    (the pooled fit is the serial one bit for bit), and the fit is the MMR-pinned one."""
    truth = Chemistry(kinetics="marcus", k0_cm_s=2e-3, lambda_eV=0.8, D_ox_cm2_s=7e-6,
                      D_red_cm2_s=7e-6)  # fmt: skip
    s = engine.run(truth, PLANAR, WAVE, numerics=NATIVE)
    sweeps = [fit.Sweep("cv", s.potential, s.current, WAVE, time_s=s.time)]
    start = replace(truth, k0_cm_s=4e-3, lambda_eV=0.6)
    keys = ["k0_cm_s", "lambda_eV"]
    note, serial, runs = _fit(monkeypatch, sweeps, start, keys, "on", max_evaluations=3)
    assert note["use"] and note["answered"] == 1 and 0.0 < note["beta"] < 1.0, note
    assert runs and set(runs) == {MMR}
    _, pooled, _ = _fit(monkeypatch, sweeps, start, keys, "on", workers=2, max_evaluations=3)
    _same_fit(pooled, serial)
    _, pinned, _ = _fit(monkeypatch, sweeps, start, keys, "on", pinned=MMR, max_evaluations=3)
    _same_fit(serial, pinned)
