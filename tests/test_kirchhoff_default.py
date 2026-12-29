"""The algebraic E_eff row as the C = 0 default behind R_u, and its slope check.

A current-function run at C_dl = 0 behind R_u finds E_eff on the index-1 algebraic row of
MassMatrixRadau (solution.KIRCHHOFF_ROW = "algebraic"): the same accuracy as the
state-space root at 0.4-0.6× its wall time on four solution and layer cases measured for
it, and it runs the v1.0 fixture tests/fixtures/v1_0/mixed_model.yaml at 1 kΩ, which the
root refuses. The root stays
where it is the only path (an R_u law that reads E_eff, BDF) and on request
(`_kirchhoff="root"`).

The row follows one branch by continuation from the certified root at each leg's start;
that is the C → 0⁺ limit only while the Kirchhoff residual falls, so the row checks
1/R + ∂i/∂E_eff > 0 at Radau's Jacobian refreshes (accepted states) and at every output,
and refuses (KirchhoffSlopeError) otherwise.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_e14_failure_modes import AREA, EL, NATIVE, NDR_T, NDR_WAVE, RU, CubicLaw, _run_ndr

from echemlab import solution
from echemlab.elements import ConstantResistance, SigmoidResistance
from echemlab.mechanism import MechanismSpec, SpeciesSpec


class LyingJacobian(CubicLaw):
    """The mild law (one root everywhere) whose Jacobian reports ∂i/∂E_eff = −10/(A·R_u)
    for t in (2, 4.9) s: the row's Jacobian check must refuse it, mid-leg."""

    def evaluate(self, t, E, c0, z, out, jac):
        """CubicLaw's, with the lie on dcur_dE."""
        super().evaluate(t, E, c0, z, out, jac)
        if jac and 2.0 < t < 4.9:
            out.dcur_dE = -10.0 / (AREA * RU)


class LyingCurrent(CubicLaw):
    """The mild law whose current() (the outputs' reading, and the root's) reports
    ∂i/∂E_eff = −10/(A·R_u) for t in (2, 4.9) s; evaluate() is honest, so Radau runs and
    only the output check can refuse it (no leg starts in that window)."""

    def current(self, t, E, c0, z):
        """CubicLaw's, with the lie on the slope."""
        j, dj = super().current(t, E, c0, z)
        return (j, -10.0 / (AREA * RU)) if 2.0 < t < 4.9 else (j, dj)


def test_the_default_is_the_algebraic_row():
    """A current-function law at C = 0 behind R_u runs on the row by default; "root" and
    "auto" with KIRCHHOFF_ROW = "root" give the root; C_dl > 0 stays on the ODE row."""
    assert solution.KIRCHHOFF_ROW == "algebraic"
    law = CubicLaw(0.5)
    assert _run_ndr(law).metadata["kirchhoff"] == "algebraic"
    assert _run_ndr(law, _kirchhoff="root").metadata["kirchhoff"] == "root"
    assert _run_ndr(law, 1e-9).metadata["kirchhoff"] == "ode"
    assert _run_ndr(law, 1e-9, _kirchhoff="root").metadata["kirchhoff"] == "ode"


def test_module_switch_restores_the_root(monkeypatch):
    """KIRCHHOFF_ROW = "root" is the state-space root path for every "auto" run; anything
    else is refused."""
    monkeypatch.setattr(solution, "KIRCHHOFF_ROW", "root")
    assert _run_ndr(CubicLaw(0.5)).metadata["kirchhoff"] == "root"
    monkeypatch.setattr(solution, "KIRCHHOFF_ROW", "rows")
    with pytest.raises(ValueError, match="KIRCHHOFF_ROW"):
        _run_ndr(CubicLaw(0.5))


def test_the_root_stays_where_it_is_the_only_path():
    """BDF (no singular M) and an R_u law that reads E_eff (the root's multiple-root
    sampling) keep the root by default; a law of θ alone (fixed R here) takes the row."""
    law = CubicLaw(0.5)
    assert _run_ndr(law, _integrator="BDF").metadata["kirchhoff"] == "root"
    spec = MechanismSpec("NDR law", (), ())  # R_u from the law
    t = np.linspace(0.0, 10.0, 201)
    from test_e14_failure_modes import EL, NDR_WAVE

    sig = SigmoidResistance(RU, RU / 2, 0.0, 0.05)
    run = solution.simulate(spec, EL, NDR_WAVE, t, 0.0, NATIVE, law, resistance=sig)
    assert run.metadata["kirchhoff"] == "root"
    const = solution.simulate(spec, EL, NDR_WAVE, t, 0.0, NATIVE, law,
                              resistance=ConstantResistance(RU))  # fmt: skip
    assert const.metadata["kirchhoff"] == "algebraic"


def test_row_and_root_agree_on_the_mild_law():
    """The two forms on the same current function: ≤ 1e-5 of i_max apart (measured 2.8e-6;
    each is ~2e-6 from brentq here)."""
    law = CubicLaw(0.5)
    row, root = _run_ndr(law), _run_ndr(law, _kirchhoff="root")
    scale = np.abs(root.current).max()
    assert np.max(np.abs(row.current - root.current)) <= 1e-5 * scale


def test_jacobian_slope_check_refuses_mid_leg():
    """A slope ≤ −1/R_u at a Jacobian refresh is refused by the row (forced: no fallback),
    its time inside the lie's window; by default the run falls back to the root, which
    reads the honest current(), and keeps the row's message."""
    with pytest.raises(solution.KirchhoffSlopeError, match="algebraic E_eff row") as err:
        _run_ndr(LyingJacobian(0.5), _kirchhoff="algebraic")
    assert 2.0 < err.value.t < 4.9
    assert solution.ALG_ROW_FAILURE_HINT in str(err.value)
    res = _run_ndr(LyingJacobian(0.5))
    assert res.metadata["kirchhoff"] == "root"
    assert "algebraic E_eff row" in res.metadata["kirchhoff_fallback"]


@pytest.mark.parametrize("name, method", [("auto", "MassMatrixRadau"), ("Radau", None)])
def test_the_root_fallback_keeps_the_resolved_integrator(name, method):
    """The rerun on the root runs the integrator the request resolved to ("auto" → the
    vendored copy; a pinned "Radau" stays Radau) and the result records the original request."""
    res = _run_ndr(LyingJacobian(0.5), _integrator=name)
    assert res.metadata["kirchhoff"] == "root" and "kirchhoff_fallback" in res.metadata
    got = res.metadata["integrator"]
    assert got["requested"] == name
    assert got["method"] == (
        method
        or _run_ndr(LyingJacobian(0.5), _kirchhoff="root", _integrator=name).metadata["integrator"][
            "method"
        ]
    )
    if name == "auto":
        own = _run_ndr(LyingJacobian(0.5), _integrator="MassMatrixRadau")
        np.testing.assert_array_equal(res.current, own.current)


def test_output_slope_check_refuses():
    """A slope ≤ −1/R_u read at an output (Radau's own Jacobian honest) is refused by the
    row, at an output inside the lie's window; the root fallback reads the same lie and
    refuses too, so the row's error is the one raised."""
    with pytest.raises(solution.KirchhoffSlopeError, match="algebraic E_eff row") as err:
        _run_ndr(LyingCurrent(0.5))
    assert 2.0 < err.value.t < 4.9


def test_round_off_below_zero_is_not_a_contract_breach():
    """The `08b_film_loss` gallery model at R_u 100 Ω: node 0 meets c = −8.9e-12 mM at
    t = 4.45 s, where the transfer's ∂i/∂E_eff is −7.7/R_u; the check judges the
    state with c(0) clipped at 0, so the run goes through on the row (it was refused
    before)."""
    from dataclasses import replace
    from pathlib import Path

    from echemlab import config, mixed

    path = Path(__file__).parents[1] / "examples/surface_model_gallery/models/08b_film_loss"
    cfg = config.read_session((path / "fit.yaml").read_text(encoding="utf-8")).model
    model = replace(cfg.chemistry, Ru_ohm=100.0)
    num = replace(cfg.numerics, engine="native")
    res = mixed.simulate(model, cfg.electrode, cfg.waveform, numerics=num)
    assert res.metadata["kirchhoff"] == "algebraic"
    assert np.all(np.isfinite(res.current))


def test_steep_ndr_is_refused_on_the_default():
    """A steep law on the default row: refused naming the row's class (the solver
    meets the fold first here; the slope check is the backstop)."""
    with pytest.raises((RuntimeError, solution.KirchhoffSlopeError)) as err:
        _run_ndr(CubicLaw(3.0))
    assert solution.ALG_ROW_FAILURE_HINT in str(err.value)


@pytest.mark.slow
def test_a_failed_default_row_falls_back_to_the_root(monkeypatch):
    """The film-dissolution series at R_u 1 kΩ, its solution couple P/Q on the BV
    stand-in (NERNST_ROWS off, the earlier default): the row's leg seed at the vertex (t = 9 s)
    meets c = −6e-16 mM, whose e^{αf|η|} term leaves no Kirchhoff root; the root path runs
    it (4.7 s), so the default falls back and records the row's message. With the Nernst
    row (the default) the row runs it alone (2.1 s against 9.6 s for the failed row
    and the rerun) and meets the root's run within 1e-5 of i_p (measured 3.7e-7).
    The stand-in's row may also run, by the platform's round-off (x86, the earlier ξ row
    and the drop row alike: 3.7e-7 of i_p from the root's run); then no fallback is
    recorded and the same agreement is asked."""
    from dataclasses import replace
    from pathlib import Path

    from echemlab import config, mixed

    path = Path(__file__).parents[1] / "examples/synthetic_film_dissolution_series/fit.yaml"
    cfg = config.read_session(path.read_text(encoding="utf-8")).model
    model = replace(cfg.chemistry, Ru_ohm=1000.0)
    num = replace(cfg.numerics, engine="native")
    row = mixed.simulate(model, cfg.electrode, cfg.waveform, numerics=num)
    assert row.metadata["kirchhoff"] == "algebraic" and "kirchhoff_fallback" not in row.metadata
    monkeypatch.setattr(solution, "NERNST_ROWS", False)
    res = mixed.simulate(model, cfg.electrode, cfg.waveform, numerics=num)
    if res.metadata["kirchhoff"] == "root":  # the row refused, by name, and fell back
        assert "refused class" in res.metadata["kirchhoff_fallback"]
    else:  # the row ran it: nothing to fall back from
        assert res.metadata["kirchhoff"] == "algebraic"
        assert "kirchhoff_fallback" not in res.metadata
    assert np.all(np.isfinite(res.current))
    ip = np.max(np.abs(res.current))
    assert np.max(np.abs(row.current - res.current)) <= 1e-5 * ip


class Exploding(CubicLaw):
    """The mild law whose evaluate() raises ZeroDivisionError after t = 2 s: a block's own
    error, not a refusal of the C = 0 path."""

    calls = 0

    def evaluate(self, t, E, c0, z, out, jac):
        """CubicLaw's, then the error."""
        if t > 2.0:
            Exploding.calls += 1
            raise ZeroDivisionError("the block's own bug")
        super().evaluate(t, E, c0, z, out, jac)


def test_a_blocks_own_error_is_not_retried_on_the_root(monkeypatch):
    """The fallback reruns only on refusals and solver failures;
    a block's arithmetic error propagates from the row run, not swallowed by a root rerun."""
    runs = []
    once = solution._simulate_once

    def counted(*args, **kw):
        if not kw.get("_class_only"):  # a per-class "auto" builds the class first
            runs.append(kw.get("_kirchhoff"))
        return once(*args, **kw)

    monkeypatch.setattr(solution, "_simulate_once", counted)
    with pytest.raises(ZeroDivisionError, match="own bug"):
        _run_ndr(Exploding(0.5))
    assert runs == ["auto"]


def test_numerical_failure_classes():
    """What triggers the fallback: errors the core raised and marked (_c0_own), whatever
    their type; never a look-alike by type or wording."""
    nf = solution._numerical_failure
    own = solution._c0_own
    assert nf(own(solution.KirchhoffRootError("x"))) and nf(
        own(solution.KirchhoffSlopeError("x", 0.0))
    )
    assert nf(own(RuntimeError("native solver failed ... (refused class: C = 0 ...)")))
    assert not nf(solution.KirchhoffRootError("x"))
    assert not nf(RuntimeError("native solver failed ... (refused class: C = 0 ...)"))
    assert not nf(RuntimeError("at t = 1 s Newton on the index-1 rows did not converge in 30"))
    assert not nf(ZeroDivisionError("x"))


class LookAlike(CubicLaw):
    """The mild law whose evaluate() raises, after t = 2 s, an error of the C = 0 path's
    type and wording: the block's own, so it must propagate."""

    def __init__(self, steepness, err):
        """`err`: the exception raised."""
        super().__init__(steepness)
        self.err = err

    def evaluate(self, t, E, c0, z, out, jac):
        """CubicLaw's, then the error."""
        if t > 2.0:
            raise self.err
        super().evaluate(t, E, c0, z, out, jac)


@pytest.mark.parametrize(
    "err",
    [
        RuntimeError("the block's own failure (refused class: Newton on the index-1 rows)"),
        solution.KirchhoffRootError("the block's own Kirchhoff error"),
    ],
)
def test_a_blocks_look_alike_error_is_not_retried_on_the_root(monkeypatch, err):
    """A block raising a RuntimeError that names "refused class" or the index-1 Newton, or a
    KirchhoffRootError, is not the C = 0 path's refusal: no root rerun, the error raised."""
    runs = []
    once = solution._simulate_once

    def counted(*args, **kw):
        if not kw.get("_class_only"):  # a per-class "auto" builds the class first
            runs.append(kw.get("_kirchhoff"))
        return once(*args, **kw)

    monkeypatch.setattr(solution, "_simulate_once", counted)
    with pytest.raises(type(err), match="the block's own") as raised:
        _run_ndr(LookAlike(0.5, err))
    assert raised.value is err
    assert runs == ["auto"]


class LyingWhenPhysical(CubicLaw):
    """The mild law whose current() reports ∂i/∂E_eff = −10/(A·R_u) for t in (2, 4.9) s
    only where node 0's spectator B is ≥ 0: read at the raw state (B = −1e-12 mM) it is
    honest, so only a check on the state clipped at 0 refuses it."""

    def current(self, t, E, c0, z):
        """CubicLaw's, with the lie on the slope where c0[1] ≥ 0."""
        j, dj = super().current(t, E, c0, z)
        return (j, -10.0 / (AREA * RU)) if 2.0 < t < 4.9 and c0[1] >= 0.0 else (j, dj)


def test_slope_check_judges_a_state_with_a_spectator_below_zero():
    """A slope ≤ −1/R_u at the state clipped at 0, beside a spectator at −1e-12 mM at node 0,
    is refused (at a Jacobian refresh or an output: both read current() off a physical
    state): the check reads the clipped state, neither skips it (it ran on the row before)
    nor reads the raw one. The root fallback reads the raw state,
    where the law is honest, and runs it."""
    spec = MechanismSpec("NDR law, spectators", (SpeciesSpec("A", 1e-5, 1.0),
                         SpeciesSpec("B", 1e-5, -1e-12)), (), Ru_ohm=RU)  # fmt: skip
    with pytest.raises(solution.KirchhoffSlopeError, match="algebraic E_eff row") as err:
        solution.simulate(spec, EL, NDR_WAVE, NDR_T, 0.0, NATIVE, LyingWhenPhysical(0.5),
                          _kirchhoff="algebraic")  # fmt: skip
    assert 2.0 < err.value.t < 4.9
    res = solution.simulate(spec, EL, NDR_WAVE, NDR_T, 0.0, NATIVE, LyingWhenPhysical(0.5))
    assert res.metadata["kirchhoff"] == "root"
    assert "algebraic E_eff row" in res.metadata["kirchhoff_fallback"]


class LyingThenOwnError(LyingJacobian):
    """LyingJacobian (the row refuses it, so the default reruns on the root), whose
    current() raises a KirchhoffRootError of its own after t = 2 s, read by the root only."""

    def current(self, t, E, c0, z):
        """CubicLaw's, then the block's own error."""
        if t > 2.0:
            raise solution.KirchhoffRootError("the block's own error in current()")
        return super().current(t, E, c0, z)


def test_a_blocks_kirchhoff_error_on_the_root_rerun_is_raised():
    """A block's KirchhoffRootError from current() on the root (forced, or the default's
    rerun) is raised as it is: not a rejected step turned into a marked solver failure, nor
    hidden behind the row's error."""
    with pytest.raises(solution.KirchhoffRootError, match="^the block's own error") as err:
        _run_ndr(LyingThenOwnError(0.5), _kirchhoff="root")
    assert not solution._numerical_failure(err.value)
    with pytest.raises(solution.KirchhoffRootError, match="^the block's own error"):
        _run_ndr(LyingThenOwnError(0.5))
