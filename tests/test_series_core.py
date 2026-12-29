"""A CPE behind R_u as a series element on the core's Kirchhoff row.

The ladder's capacitor potentials v_k = V_k − E0(leg) as states after the block's,
dv_k/dt = λ_k·(ξ − v_k), the
branch current Σ w_k·(ξ − v_k) on the row and in the reported current (rate form, sampled),
C_∞ in C_dl's place, and q_S = ∫ i_ser dt joining q_C. Closed forms and limits:

- the analytic Jacobian (the arrow through E_eff, q_S's row) equals central
  differences of the right-hand side, on a solution spec and on a layer block;
- α → 1 is the capacitor C_dl = Q (on a solution model), R_u → 0 is the R_u = 0 run
  plus the closed-form Q·ψ_α (same start), a blank (no transfers) is the R–CPE circuit
  (surface.cpe_series_current) and the Mittag-Leffler ramp of Allagui et al. (Sci. Rep. 6
  (2016) 38568);
- q_S is Σ C_k·(V_k − E_start); the averaged current is Δq_F/Δt plus the sampled
  charging part, and over a cycle the charging current integrates to Δq_C;
- engine.run(cpe=...) runs the native core whatever the engine.
"""

from dataclasses import replace
from math import gamma

import numpy as np
import pytest

from echemlab import background, engine, layers, solution, surface
from echemlab.elements import CPELadderElement, cpe_ladder
from echemlab.mechanism import MechanismSpec
from echemlab.params import Chemistry, Electrode, Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

NATIVE = Numerics(engine="native")
EL = Electrode(area_mm2=3.0)
CHEM = Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2, Ru_ohm=200.0)
SPEC = engine.resolve(CHEM)  # Ox 1 mM, E0 = 0, behind 200 Ω
# starts where the Ox-only bulk is at rest (Red/Ox = e^(−19.5)): the R_u = 0 run then starts
# from the same bulk as the run behind R_u (`_at_rest`)
CV = Waveform(technique="CV", E_start=0.5, E_vertex=-0.4, scan_rate_V_s=0.1)
Q, ALPHA = 1e-5, 0.8


def _times(wave, n=1801):
    """Output times over the programme."""
    return np.linspace(0.0, surface.duration(wave), n)


def _element(q, alpha, wave, t):
    """The CPE ladder as surface.simulate and engine.run build it."""
    dt = surface._output_dt(t, wave)
    return CPELadderElement(cpe_ladder(q, alpha, surface.duration(wave), dt))


def _capture(monkeypatch, *args, **kw):
    """(legs, result): every leg's (rhs, jac, args, t1, y(t1)) that _solve_leg integrated."""
    legs = []
    real = solution._solve_leg

    def spy(rhs, jac, pieces, y, ask, a, rtol, atol, method, **options):
        # options: MassMatrixRadau's jac_max_age on a sweep leg
        sol = real(rhs, jac, pieces, y, ask, a, rtol, atol, method, **options)
        legs.append((rhs, jac, a, pieces[-1][1], sol.y[:, -1].copy()))
        return sol

    monkeypatch.setattr(solution, "_solve_leg", spy)
    res = solution.simulate(*args, **kw)
    monkeypatch.undo()
    return legs, res


def _fd_error(rhs, jac, args, t, y, rows, cols, volts):
    """Largest |J − J_FD| on the given rows and columns, per the column's largest entry:
    central differences of rhs, relative step 1e-6; on the potentials `volts` = (ξ, the
    branches) 1 µV and 0.1 mV. A branch near rest has v ≈ 0, and the rhs is linear in it,
    so a larger step only fights the round-off of the E_eff row, ~1/(R_u·C_∞) s⁻¹: 1 µV left
    2e-5 there, 0.1 mV 2e-7 (measured). Other states: the step's floor is 1e-2 of a unit
    (a layer's fractions and the concentrations in mol m⁻³ are O(1)): at 1e-3 a BV layer's
    deviation state at ≈ 0 (−3e-11) got h = 1e-9, and the E_eff row's round-off over it
    read 2.7e-6 once the C_∞ end correction moved the state (4.2e-7 without it, same
    step); its column error falls with h, 2.7e-6 at 1e-9 → 1e-10 at 1e-6 → 2e-12 at 1e-3
    (measured), so the Jacobian is right and the step was the noise."""
    J = jac(t, y, *args).toarray()
    err = 0.0
    for j in cols:
        if j == volts[0]:
            h = 1e-6
        elif j in volts:
            h = 1e-4
        else:
            h = 1e-6 * max(abs(y[j]), 1e-2)
        yp, ym = y.copy(), y.copy()
        yp[j] += h
        ym[j] -= h
        fd = (rhs(t, yp, *args) - rhs(t, ym, *args)) / (2 * h)
        # NaN would pass max() unseen
        assert np.all(np.isfinite(J[:, j])) and np.all(np.isfinite(fd)), j
        scale = max(np.abs(J[:, j]).max(), np.abs(fd).max(), 1e-300)
        err = max(err, float(np.max(np.abs(J[rows, j] - fd[rows])) / scale))
    return err


def _series_rows_cols(n, ie, nb, n_charge):
    """Rows and columns the series element touches: E_eff, its span and the charges."""
    span = list(range(n - n_charge - nb, n - n_charge))
    rows = [ie, *span, *range(n - n_charge, n)]
    cols = list(range(n))  # every column of those rows; the span's columns are in it
    return rows, cols, span


# ---- the new Jacobian entries ----------------------------------------------------------


def test_fd_error_refuses_nan():
    """The helper itself: a NaN Jacobian fails, it does not pass."""
    y = np.ones(2)

    class _Nan:
        def toarray(self):
            return np.full((2, 2), np.nan)

    with pytest.raises(AssertionError):
        _fd_error(lambda t, y: y.copy(), lambda t, y: _Nan(), (), 0.0, y, [0, 1], [0, 1], [0])


def test_jacobian_with_the_ladder_matches_differences_on_a_solution_spec(monkeypatch):
    """The analytic Jacobian on a solution spec with the charge rows (q_F, q_B, q_S): the arrow
    through E_eff, at the end of the first sweep, far from rest. Every entry of the rows the ladder
    touches and of the ladder's columns."""
    t = _times(CV, 401)
    el = _element(Q, ALPHA, CV, t)
    legs, _ = _capture(monkeypatch, SPEC, EL, CV, t_eval=t, numerics=NATIVE, charge=True,
                       series=el)  # fmt: skip
    rhs, jac, args, t1, y = legs[0]
    n, nb = y.size, el.size
    ie = n - 3 - nb - 1  # [c | ξ | (no block) | v | q_F, q_B, q_S]
    rows, cols, span = _series_rows_cols(n, ie, nb, 3)
    volts = [ie, *span]
    assert _fd_error(rhs, jac, args, t1, y, rows, cols, volts) < 1e-6
    # and every row in the ladder's columns and E_eff's
    assert _fd_error(rhs, jac, args, t1, y, list(range(n)), volts, volts) < 1e-6


@pytest.mark.parametrize("ks", [10.0, 1e4])
def test_jacobian_with_the_ladder_matches_differences_on_a_layer_block(monkeypatch, ks):
    """The same with a block before the ladder (a BV layer, absolute and deviation form): the
    block's states keep their indices and the series span follows them."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=ks),), Gamma_mol_cm2=1e-9, Ru_ohm=500.0)
    area = 7.07e-6
    t = _times(CV, 401)
    el = _element(Q, ALPHA, CV, t)
    block = layers.make_block(model, area, CV, el.capacitance())
    spec = MechanismSpec("surface layer", (), (), Ru_ohm=500.0)
    legs, res = _capture(monkeypatch, spec, Electrode(area_mm2=area * 1e6), CV, t_eval=t,
                         numerics=NATIVE, boundary=block, charge=True, series=el)  # fmt: skip
    rhs, jac, args, t1, y = legs[0]
    n, nb = y.size, el.size
    assert n == 1 + block.size + nb + 3
    rows, cols, span = _series_rows_cols(n, 0, nb, 3)
    volts = [0, *span]
    assert _fd_error(rhs, jac, args, t1, y, rows, cols, volts) < 1e-6
    assert _fd_error(rhs, jac, args, t1, y, list(range(n)), volts, volts) < 1e-6
    assert res.boundary_states.shape[1] == block.size  # the block's states, not the ladder's


# ---- closed forms and limits ---------------------------------------------------------------


def test_alpha_one_is_the_capacitor_cdl_on_a_solution_model():
    """α = 1 − 1e-6 is C_dl = Q behind R_u on a solution model (≤ 1e-5 of i_max; measured
    3.0e-6)."""
    t = _times(CV)
    got = solution.simulate(SPEC, EL, CV, t, numerics=NATIVE,
                            series=_element(Q, 1 - 1e-6, CV, t))  # fmt: skip
    ref = solution.simulate(SPEC, EL, CV, t, Cdl_F=Q, numerics=NATIVE)
    i_max = np.abs(ref.current).max()
    assert np.max(np.abs(got.current - ref.current)) / i_max < 1e-5
    assert got.metadata["series"]["states"] > 40


def test_small_ru_is_the_ru0_run_plus_the_cpe_column():
    """R_u → 0 (1e-3 Ω, R_u·C_∞ ~ 1e-9 s) equals the R_u = 0 run from the same start plus
    the exact Q·ψ_α (≤ 1e-4 of i_max; measured 1.8e-5)."""
    t = _times(CV)
    spec = replace(SPEC, Ru_ohm=1e-3)
    got = solution.simulate(spec, EL, CV, t, numerics=NATIVE, series=_element(Q, ALPHA, CV, t))
    bare = solution.simulate(replace(SPEC, Ru_ohm=0.0), EL, CV, t, numerics=NATIVE)
    ref = bare.current + Q * background.cpe_column(CV, t, ALPHA)
    assert np.max(np.abs(got.current - ref)) / np.abs(ref).max() < 1e-4


def _blank(ru):
    """No species, no transfers: the R_u–CPE circuit alone on the core."""
    return MechanismSpec("blank", (), (), Ru_ohm=ru)


def test_blank_is_the_r_cpe_circuit():
    """No transfers: the core's ladder equals surface.cpe_series_current (the old paths'
    linear R_u–CPE ODE, same nodes) on a multi-vertex CV (≤ 1e-4 of i_max)."""
    t = _times(CV)
    R = 500.0
    got = solution.simulate(_blank(R), EL, CV, t, numerics=NATIVE,
                            series=_element(Q, ALPHA, CV, t))  # fmt: skip
    ref = surface.cpe_series_current(CV, t, R, Q, ALPHA)
    assert np.max(np.abs(got.current - ref)) / np.abs(ref).max() < 1e-4


def _talbot(F, t: float, M: int = 32) -> float:
    """Inverse Laplace transform of F at t > 0, fixed Talbot contour (Abate & Valkó 2004);
    as tests/test_cpe_ru.py's."""
    r = 2.0 * M / (5.0 * t)
    k = np.arange(1, M)
    th = k * np.pi / M
    cot = 1.0 / np.tan(th)
    s = r * th * (cot + 1j)
    sigma = th + (th * cot - 1.0) * cot
    terms = np.exp(t * s) * F(s) * (1.0 + 1j * sigma)
    return float(r / M * (0.5 * np.exp(r * t) * F(r).real + terms.real.sum()))


@pytest.mark.parametrize("alpha", [0.7, 0.9])
def test_blank_ramp_is_the_mittag_leffler_current(alpha):
    """The blank ramp E = v·t from rest equals (v/R)·t·E_{α,2}(−t^α/(RQ)) (allagui2016; the
    Laplace form (v/s²)·Qs^α/(1 + RQs^α) inverted) over 1 ms–10 s, to 1e-4 of the largest
    current (test_cpe_ru.py's bound for α ≥ 0.7), and tends to Q·v·t^(1−α)/Γ(2−α)."""
    v, R, Qb = 0.1, 500.0, 2e-5
    wave = Waveform("LSV", E_start=0.0, E_vertex=1.0, scan_rate_V_s=v)
    t = np.linspace(0.0, 10.0, 10001)
    got = solution.simulate(_blank(R), EL, wave, t, numerics=NATIVE,
                            series=_element(Qb, alpha, wave, t)).current  # fmt: skip
    pick = np.unique(np.geomspace(1, 10000, 25).astype(int))

    def F(s):
        return v / s**2 * Qb * s**alpha / (1.0 + R * Qb * s**alpha)

    exact = np.array([_talbot(F, float(x)) for x in t[pick]])
    assert np.max(np.abs(got[pick] - exact)) / np.max(np.abs(exact)) < 1e-4
    far = Qb * v * t[-1] ** (1 - alpha) / gamma(2 - alpha)  # the CPE alone, R_u·i ≪ v·t
    assert got[-1] == pytest.approx(far, rel=2e-2)


# ---- charges: q_S and the averaged current ------------------------------------------------


def test_series_charge_is_the_branch_capacitors_charge(monkeypatch):
    """q_S = ∫ Σ w_k(E_eff − V_k) dt equals Σ C_k·(V_k − E_start), C_k = w_k/λ_k, at every
    leg's end (an integral row against a state read; ≤ 1e-6 of the charge passed), and q_C
    reads C_∞·(E_eff − E_start) + q_S."""
    t = _times(CV, 401)
    el = _element(Q, ALPHA, CV, t)
    legs, res = _capture(monkeypatch, SPEC, EL, CV, t_eval=t, numerics=NATIVE, charge=True,
                         series=el)  # fmt: skip
    segs = solution._programme(CV)
    nb = el.size
    for (rhs, jac, args, t1, y), (_, _, e0, _) in zip(legs, segs):
        V = y[-3 - nb : -3] + e0  # unshifted branch potentials
        q_s = y[-1]
        q_branch = float(el.charge(V[:, None], CV.E_start)[0])
        q_scale = abs(q_branch) + el.capacitance() * 0.9
        assert abs(q_s - q_branch) < 1e-6 * q_scale
        e_eff = y[-3 - nb - 1] + e0
        q_c = res.charge_at.charges(np.array([t1]))[2, 0]
        expect = el.capacitance() * (e_eff - CV.E_start) + q_s
        assert q_c == pytest.approx(expect, rel=1e-9, abs=1e-12 * q_scale)


def test_g1_with_the_ladder_on():
    """With the branches on, the averaged current (engine) is Δq_F/Δt over the
    bins plus the charging part sampled (C_∞·dE_eff/dt + Σ w_k(E_eff − V_k)), and the sampled
    charging current integrates over the cycle to Δq_C (C_∞ and the branches, q_S included;
    trapezoid on 3,601 points, ≤ 1e-3 of the charge it moves)."""
    t = _times(CV, 3601)
    el = _element(Q, ALPHA, CV, t)
    sim = solution.simulate(SPEC, EL, CV, t, numerics=NATIVE, charge=True, series=el)
    i_avg = surface._interval_average(t, lambda tq: sim.charge_at(tq)[0], CV)
    charging = sim.current - sim.current_faradaic
    got = engine.run(CHEM, EL, CV, t_eval=t, numerics=NATIVE, cpe=(Q, ALPHA))
    assert np.allclose(got.current, charging + i_avg, rtol=1e-6, atol=1e-9 * np.abs(i_avg).max())
    q = sim.charge_at.charges(t)
    trap = np.concatenate([[0.0], np.cumsum(0.5 * (charging[1:] + charging[:-1]) * np.diff(t))])
    moved = np.abs(q[2]).max()
    assert np.max(np.abs(trap - q[2])) < 1e-3 * moved


# ---- the protocol's guards and engine.run -------------------------------------------------


def test_series_element_refusals():
    """A series element needs R_u > 0, C_dl = 0 and a capacitance > 0 (no root form)."""
    t = _times(CV, 101)
    el = _element(Q, ALPHA, CV, t)
    with pytest.raises(ValueError, match="behind R_u"):
        solution.simulate(replace(SPEC, Ru_ohm=0.0), EL, CV, t, numerics=NATIVE, series=el)
    with pytest.raises(ValueError, match="replaces C_dl"):
        solution.simulate(SPEC, EL, CV, t, Cdl_F=1e-6, numerics=NATIVE, series=el)
    zero = CPELadderElement(replace(el.ladder, c_inf=0.0))
    with pytest.raises(ValueError, match="capacitance > 0"):
        solution.simulate(SPEC, EL, CV, t, numerics=NATIVE, series=zero)


def test_engine_run_cpe_limits_and_refusals():
    """α = 1 is C_dl = Q; Q = 0 is no capacitor; at R_u = 0 the column Q·ψ_α is added to
    the faradaic run; C_dl with a CPE is refused (steps and staircases run:
    tests/test_programme_cpe.py)."""
    t = _times(CV, 401)
    one = engine.run(CHEM, EL, CV, t_eval=t, numerics=NATIVE, cpe=(Q, 1.0))
    cdl = engine.run(CHEM, EL, CV, t_eval=t, numerics=NATIVE, Cdl_F=Q)
    np.testing.assert_array_equal(one.current, cdl.current)
    none = engine.run(CHEM, EL, CV, t_eval=t, numerics=NATIVE, cpe=(0.0, ALPHA))
    bare = engine.run(CHEM, EL, CV, t_eval=t, numerics=NATIVE)
    np.testing.assert_array_equal(none.current, bare.current)
    chem0 = replace(CHEM, Ru_ohm=0.0)
    col = engine.run(chem0, EL, CV, t_eval=t, numerics=NATIVE, cpe=(Q, ALPHA))
    far = engine.run(chem0, EL, CV, t_eval=t, numerics=NATIVE)
    np.testing.assert_allclose(col.current - far.current, Q * background.cpe_column(CV, t, ALPHA))
    with pytest.raises(ValueError, match="replaces C_dl"):
        engine.run(CHEM, EL, CV, numerics=NATIVE, Cdl_F=1e-6, cpe=(Q, ALPHA))


@pytest.mark.parametrize("v", [0.1, 10.0])
def test_ladder_cost_on_the_core(v):
    """The cost rule on the solution case: one cycle with the ladder costs ≤ 1.5× the
    core's C_dl run (C_dl = C_∞) and ≤ 20,000 RHS evaluations. Counted, not timed (the
    counts are deterministic; measured 1.27× / 1.19× RHS, 1.28× / 1.30× wall time, 6.8k /
    5.5k RHS at 0.1 / 10 V/s, 47 branches)."""
    wave = replace(CV, scan_rate_V_s=v)
    t = _times(wave)
    el = _element(Q, ALPHA, wave, t)
    lad = solution.simulate(SPEC, EL, wave, t, numerics=NATIVE, charge=True, series=el)
    cdl = solution.simulate(SPEC, EL, wave, t, Cdl_F=el.capacitance(), numerics=NATIVE,
                            charge=True)  # fmt: skip
    n_lad = lad.metadata["integrator"]["nfev"]
    assert n_lad <= 20_000
    assert n_lad <= 1.5 * cdl.metadata["integrator"]["nfev"]


# ---- regressions ----------------------------------------------


@pytest.mark.parametrize("with_series", [False, True])
def test_a_retried_leg_keeps_the_rows_capacitance(monkeypatch, with_series):
    """The local-time retry of a failed leg once rebound the row's capacitance to
    the pieces' step limit (a name clash), so the retried leg integrated another equation
    (inf: the row frozen, NaN currents). A forced failure on the second leg must give the
    same curve as the run that never retried, with C_dl and with the ladder."""
    t = _times(CV, 601)
    kw = {"series": _element(Q, ALPHA, CV, t)} if with_series else {"Cdl_F": 1e-6}
    ref = solution.simulate(SPEC, EL, CV, t, numerics=NATIVE, charge=True, **kw)
    real = solution._solve_leg
    calls = []

    def fail_second(*a, **kw):
        sol = real(*a, **kw)  # BDF's sweep legs pass options (jac_max_age) too
        calls.append(1)
        if len(calls) == 2:
            sol.success, sol.message = False, "forced (test)"
        return sol

    monkeypatch.setattr(solution, "_solve_leg", fail_second)
    got = solution.simulate(SPEC, EL, CV, t, numerics=NATIVE, charge=True, **kw)
    assert got.metadata["legs_retried"] == 1
    assert np.all(np.isfinite(got.current))
    i_max = np.abs(ref.current).max()
    assert np.max(np.abs(got.current - ref.current)) < 1e-4 * i_max
    q_ref, q_got = ref.charge_at.charges(t), got.charge_at.charges(t)
    assert np.max(np.abs(q_got - q_ref)) < 1e-4 * np.abs(q_ref).max()


class _ProtocolOnly:
    """A series element with exactly SeriesElement's members (the core once called
    a method the protocol did not declare)."""

    def __init__(self, inner: CPELadderElement):
        self._e = inner
        self.size = inner.size

    def capacitance(self):
        """C on the row."""
        return self._e.capacitance()

    def initial(self, xi0):
        """At rest."""
        return self._e.initial(xi0)

    def atol(self, rate):
        """Tolerances."""
        return self._e.atol(rate)

    def scale(self, rate):
        """Current scale."""
        return self._e.scale(rate)

    def rates(self, xi, v):
        """(dv/dt, i)."""
        return self._e.rates(xi, v)

    def current(self, xi, v):
        """i at n times."""
        return self._e.current(xi, v)

    def jacobian(self):
        """Constant derivatives."""
        return self._e.jacobian()

    def charge(self, V, E_start):
        """Stored charge."""
        return self._e.charge(V, E_start)


def test_the_core_uses_only_the_protocols_members():
    """Every member the core calls is declared on SeriesElement, and an element with those
    members alone gives the ladder's result."""
    from echemlab.elements import SeriesElement

    # typing.get_protocol_members is 3.13+; the package supports 3.10
    declared = {n for n in vars(SeriesElement) if not n.startswith("_")}
    declared |= set(SeriesElement.__annotations__)
    assert declared == {n for n in vars(_ProtocolOnly) if not n.startswith("_")} | {"size"}
    t = _times(CV, 401)
    el = _element(Q, ALPHA, CV, t)
    ref = solution.simulate(SPEC, EL, CV, t, numerics=NATIVE, charge=True, series=el)
    got = solution.simulate(SPEC, EL, CV, t, numerics=NATIVE, charge=True,
                            series=_ProtocolOnly(el))  # fmt: skip
    np.testing.assert_array_equal(got.current, ref.current)
