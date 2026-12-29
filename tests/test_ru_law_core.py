"""R_u laws and R_p on the core's Kirchhoff row.

R_u(θ, E_eff) as the row's
coefficient (elements.ConstantResistance, MixingResistance, SigmoidResistance), R_p as a
conductance E_eff/R_p on the row, in the reported current and in q_C. Closed forms and
checks:

- the laws themselves (R > 0 asserted, derivatives);
- n3: the sigmoid's bracket [min(E, x₁), max(E, x₁)], x₁ = E − R_max·i(E), holds every
  root found by dense sampling of h (the sampled cases, three roots included);
- d2: one root the analytic bound proves (no sampling) and one it does not, decided by
  sampling; several roots refused, also when Newton would land on an outer root where
  ∂h/∂x < 0; the core refuses such a run at C_dl = 0;
- R_red = R_ox is the constant R_u (≤ 1e-10); the hand integration of the layer (the module's
  layer on its CV; ≤ 1e-5 of i_p);
- R_p on a blank: the closed form of R_u + (C ∥ R_p), R_u → 0, t = 0 reads 0, the charge with q_p;
  R_p without R_u is E/R_p + C·dE/dt;
- the Jacobian entries for ∂R_u/∂z, ∂R_u/∂E_eff and q_p's row, in the ODE and the root
  form.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from test_series_core import _capture, _fd_error

from echemlab import layers, solution, surface
from echemlab.elements import ConstantResistance, MixingResistance, SigmoidResistance
from echemlab.mechanism import MechanismSpec
from echemlab.params import Electrode, Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

FARADAY = 96485.33212
F_RT = FARADAY / (8.314462618 * 298.15)

# ---- the laws ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [
        lambda: ConstantResistance(0.0),
        lambda: MixingResistance(-1.0, 100.0),
        lambda: MixingResistance(100.0, math.nan),
        lambda: SigmoidResistance(100.0, 0.0, 0.0, 0.02),
        lambda: SigmoidResistance(100.0, 50.0, 0.0, 0.0),
        lambda: SigmoidResistance(100.0, 50.0, math.inf, 0.02),
    ],
)
def test_a_law_refuses_a_resistance_not_positive(make):
    """R_u > 0 is asserted in the law, w > 0 and E_s finite too."""
    with pytest.raises(ValueError):
        make()


def test_mixing_law_clips_theta_and_its_derivative():
    """R(θ) = R_red(1 − θ) + R_ox·θ inside [0, 1]; outside θ clipped, ∂R/∂θ = 0."""
    law = MixingResistance(300.0, 150.0)
    assert law.resistance(0.25, 9.0) == (262.5, -150.0, 0.0)
    assert law.resistance(1.0 + 1e-9, 0.0) == (150.0, 0.0, 0.0)
    assert law.resistance(-1e-9, 0.0) == (300.0, 0.0, 0.0)
    assert (law.r_min, law.r_max, law.reads, law.reads_e_eff) == (150.0, 300.0, "S1", False)


def test_sigmoid_law_values_and_derivative():
    """R_red below E_s, R_ox above, the midpoint at E_s; ∂R/∂E_eff by central differences;
    no overflow far out."""
    law = SigmoidResistance(300.0, 150.0, 0.1, 0.02)
    assert law.resistance(0.0, 0.1)[0] == pytest.approx(225.0, rel=1e-15)
    assert law.resistance(0.0, -50.0)[0] == pytest.approx(300.0, rel=1e-15)
    assert law.resistance(0.0, 50.0)[0] == pytest.approx(150.0, rel=1e-15)
    for x in (0.05, 0.1, 0.13):
        h = 1e-6
        fd = (law.resistance(0, x + h)[0] - law.resistance(0, x - h)[0]) / (2 * h)
        assert law.resistance(0, x)[2] == pytest.approx(fd, rel=1e-7)
    assert law.resistance(0.0, 0.1)[2] == pytest.approx(-150.0 / (4 * 0.02), rel=1e-14)


# ---- the bracket and the uniqueness bound on toy currents ---------------------------


def _layer_current(i0, theta, e0=0.0, alpha=0.5):
    """i(x) of a BV layer at fixed θ_ox (A) and di/dx; vectorised."""

    def f(x):
        a = np.exp(np.minimum(alpha * F_RT * (x - e0), 700))
        c = np.exp(np.minimum(-(1 - alpha) * F_RT * (x - e0), 700))
        i = i0 * ((1 - theta) * a - theta * c)
        di = i0 * F_RT * ((1 - theta) * alpha * a + theta * (1 - alpha) * c)
        return i, di

    return f


def _tanh_current(i_l, e0=0.0, width=0.02):
    """A limiting current i_L·tanh((x − e0)/width) (A) and di/dx; vectorised."""

    def f(x):
        t = np.tanh((x - e0) / width)
        return i_l * t, i_l * (1 - t * t) / width

    return f


def _scalar(cur):
    """The current as kirchhoff_root takes it: floats in, floats out."""
    return lambda x: tuple(float(v) for v in cur(x))


def _h(E, law, cur, x):
    """h(x) = (E − x)/R(x) − i(x), vectorised."""
    s, _ = law._sigma(x)
    r = law.R_red + (law.R_ox - law.R_red) * s
    return (E - x) / r - cur(x)[0]


# Wooster et al. 2001 (Electrochem. Commun. 3, 746–752): 300 → 150 Ω as the mediator oxidises
MED_SIGMOID = SigmoidResistance(300.0, 150.0, 0.0, 0.02)
SHARP = SigmoidResistance(300.0, 150.0, 0.0, 0.005)
SLOW = _tanh_current(1.05e-3, -1.5, 1.0)  # ~1 mA, rising slowly over the window
N3_CASES = {
    "thin layer anodic": (0.05, MED_SIGMOID, _layer_current(1e-6, 0.3), 1),
    "thin layer cathodic": (-0.05, MED_SIGMOID, _layer_current(1e-6, 0.7), 1),
    "thick film anodic": (0.30, MED_SIGMOID, _tanh_current(1e-3, 0.0, 0.03), 1),
    "thick film cathodic": (-0.30, MED_SIGMOID, _tanh_current(1e-3, 0.0, 0.03), 1),
    "three roots, E 0.225": (0.225, SHARP, SLOW, 3),
    "three roots, E 0.17": (0.17, SHARP, SLOW, 3),
    "anodic, bound fails, one root": (0.40, SHARP, SLOW, 1),
    "three roots, R rising, cathodic": (
        -0.225,
        SigmoidResistance(150.0, 300.0, 0.0, 0.005),
        _tanh_current(1.05e-3, 1.5, 1.0),
        3,
    ),
}


@pytest.mark.parametrize("name", list(N3_CASES))
def test_n3_bracket_holds_every_root(name):
    """n3: h has opposite signs (or a zero) at the ends of
    [min(E, x₁), max(E, x₁)], and every sign change of h on 200,001 points over an interval
    2·(bracket) + 0.5 V wider each side lies inside it, to one grid step; the root count is
    the expected one."""
    E, law, cur, n_roots = N3_CASES[name]
    i_e = float(cur(E)[0])
    x1 = E - law.r_max * i_e
    lo, hi = min(E, x1), max(E, x1)
    assert _h(E, law, cur, lo) * _h(E, law, cur, hi) <= 0
    wide = 2.0 * (hi - lo) + 0.5
    x = np.linspace(lo - wide, hi + wide, 200_001)
    s = np.sign(_h(E, law, cur, x))
    k = np.flatnonzero(s[1:] * s[:-1] < 0)
    roots = np.sort(np.concatenate([0.5 * (x[k] + x[k + 1]), x[s == 0]]))
    dx = x[1] - x[0]
    assert len(roots) == n_roots
    assert np.all((roots >= lo - dx) & (roots <= hi + dx))


@pytest.mark.parametrize("name", [n for n, c in N3_CASES.items() if c[3] == 1])
def test_one_root_cases_solve_to_the_dense_root(name):
    """The law-aware kirchhoff_root returns the one root (brentq on the bracket)."""
    E, law, cur, _ = N3_CASES[name]
    x, _ = solution.kirchhoff_root(_scalar(cur), E, law.r_max, law=law, stats={})
    i_e = float(cur(E)[0])
    a, b = sorted((E, E - law.r_max * i_e))
    ref = brentq(lambda z: float(_h(E, law, cur, z)), a, b, xtol=1e-15)
    assert abs(x - ref) < 1e-11


def test_d2_bound_proves_uniqueness_without_sampling():
    """d2, the bound decides: the thin layer (this regime, R·i of a few mV) is proved by
    an analytic tier, so no current is evaluated beyond the root's own (1 µs a solve)."""
    stats = {}
    E, law, cur, _ = N3_CASES["thin layer anodic"]
    plain = {}
    _, n_plain = solution.kirchhoff_root(_scalar(cur), E, law.r_max, stats=plain)
    _, n = solution.kirchhoff_root(_scalar(cur), E, law.r_max, law=law, stats=stats)
    assert stats.get("sampled", 0) == 0 and stats.get("sample_evals", 0) == 0
    assert set(stats) <= {"const", "sign", "global", "bracket"} and sum(stats.values()) == 1
    assert n <= n_plain + 1  # the root's own evaluations; R(x) moves Newton by one at most


def test_d2_bound_fails_and_sampling_decides_one_root():
    """d2, sampling decides: the thick film (R·i ≈ 0.3 V, w 20 mV) fails every tier; h is
    sampled on the suspect sub-interval only and one root is found (the cost is the evaluations
    the sampling spent)."""
    E, law, cur, _ = N3_CASES["thick film anodic"]
    stats = {}
    i_e = float(cur(E)[0])
    lo, hi = sorted((E, E - law.r_max * i_e))
    assert law.proves_unique(E, lo, hi, i_e) is None
    x, n = solution.kirchhoff_root(_scalar(cur), E, law.r_max, law=law, stats=stats)
    assert stats["sampled"] == 1 and 0 < stats["sample_evals"] < 40
    assert abs(float(_h(E, law, cur, x))) < 1e-12 * abs(i_e)


@pytest.mark.parametrize("name", [n for n, c in N3_CASES.items() if c[3] == 3])
def test_several_roots_are_refused(name):
    """Three roots in the bracket raise KirchhoffMultipleRootsError, which is a
    KirchhoffRootError (a trial state in rhs rejects the step like any root failure)."""
    E, law, cur, _ = N3_CASES[name]
    with pytest.raises(solution.KirchhoffMultipleRootsError, match="3 roots") as err:
        solution.kirchhoff_root(_scalar(cur), E, law.r_max, law=law)
    assert isinstance(err.value, solution.KirchhoffRootError)
    assert err.value.changes == 3 and err.value.E == E


def test_refused_even_where_the_root_found_has_a_falling_residual():
    """The several-roots case, warm-started at an outer root, where ∂h/∂x < 0 holds (a check at the
    root alone would pass it), with a second root elsewhere in the bracket: refused."""
    E, law, cur, _ = N3_CASES["three roots, E 0.225"]
    x = np.linspace(-0.08, E, 40_001)
    s = np.sign(_h(E, law, cur, x))
    k = np.flatnonzero(s[1:] * s[:-1] < 0)
    assert len(k) == 3
    outer = brentq(lambda z: float(_h(E, law, cur, z)), x[k[-1]], x[k[-1] + 1], xtol=1e-15)
    hp = (float(_h(E, law, cur, outer + 1e-7)) - float(_h(E, law, cur, outer - 1e-7))) / 2e-7
    assert hp < 0  # a stable, outer root
    with pytest.raises(solution.KirchhoffMultipleRootsError):
        solution.kirchhoff_root(_scalar(cur), E, law.r_max, x0=outer, law=law)


def test_roots_counted_through_zeros():
    """A sign change through an exact zero is one root; a touching zero is one."""
    count = solution._roots_counted
    assert count(np.array([1.0, 0.0, -1.0])) == 1
    assert count(np.array([1.0, -1.0, 0.0, -1.0])) == 2
    assert count(np.array([1.0, -1.0, 1.0, -1.0])) == 3
    assert count(np.array([1.0, 1.0, -1.0])) == 1


def test_suspect_grid_resolves_a_sigmoid_narrower_than_the_bracket():
    """A 10 V bracket and w 5 mV: the suspect grid spans only the window around E_s where
    1 + (E − x)·R'/R ≤ 0 can hold, so the narrow region is found (a grid over the whole
    bracket put 39 mV between points)."""
    E, lo, hi = 0.3, -9.7, 0.3
    pts = SHARP.sample_points(E, lo, hi)
    assert pts[0] == lo and pts[-1] == hi and len(pts) > 10
    inner = pts[1:-1]
    assert inner.min() < 0.0 < inner.max() and np.all(np.diff(inner) <= 0.125 * SHARP.w * 1.01)


# ---- the core: R_red = R_ox, the hand integration ---------------------------------------

AREA = 7.2e-6  # m² (wooster2001's GC)
GAMMA = 1e-8  # mol cm⁻²
KS, ALPHA = 100.0, 0.5
LAW_CV = Waveform(technique="CV", E_start=-0.4, E_vertex=0.4, scan_rate_V_s=0.1)
LAYER_SPEC = MechanismSpec("surface layer", (), (), Ru_ohm=0.0)
EL = Electrode(area_mm2=AREA * 1e6)
FAG = FARADAY * AREA * GAMMA * 1e4  # A per unit dθ/dt


def _mixing_block(cdl, wave=LAW_CV, ks=KS, deviation=True):
    """The layer block layers.simulate would run (behind 300 Ω), or the absolute one."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=ks, alpha=ALPHA),), Gamma_mol_cm2=GAMMA,
                         Ru_ohm=300.0)  # fmt: skip
    if deviation:
        return layers.make_block(model, AREA, wave, cdl)
    return layers.SurfaceLayerBlock(model, AREA, wave)


def _mixing_core(law, cdl, t, ru=0.0, rtol=1e-10):
    """The core's sampled current with the R_u law (or spec.Ru_ohm = ru)."""
    spec = replace(LAYER_SPEC, Ru_ohm=ru)
    return solution.simulate(spec, EL, LAW_CV, t_eval=t, Cdl_F=cdl, numerics=Numerics(rtol=rtol),
                             boundary=_mixing_block(cdl), resistance=law)  # fmt: skip


@pytest.mark.parametrize("cdl", [1.4e-6, pytest.param(0.0, marks=pytest.mark.slow)])
def test_mixing_with_equal_ends_is_the_constant_ru(cdl):
    """R_red = R_ox: the mixing law equals ConstantResistance and spec.Ru_ohm (1e-10 of the
    peak; ∂R/∂θ = 0, the same code but for the law's arithmetic)."""
    t = np.linspace(0.0, surface.duration(LAW_CV), 201)
    ref = _mixing_core(None, cdl, t, ru=300.0, rtol=1e-8).current
    const = _mixing_core(ConstantResistance(300.0), cdl, t, rtol=1e-8).current
    mix = _mixing_core(MixingResistance(300.0, 300.0), cdl, t, rtol=1e-8)
    assert np.array_equal(const, ref)  # unwrapped: the constant path itself
    ip = np.abs(ref).max()
    assert np.max(np.abs(mix.current - ref)) / ip < 1e-10
    assert mix.metadata["resistance"]["law"] == "MixingResistance"


def _hand(r_red, r_ox, cdl, t_out):
    """The hand integration of the layer: a Langmuir BV layer behind
    R_u(θ) = R_red(1 − θ) + R_ox·θ, scipy Radau at rtol 1e-12; at C_dl = 0 E_eff by brentq
    on the Kirchhoff residual. Sampled current (A)."""

    def rate(theta, x):
        """dθ/dt (s⁻¹), E0 = 0."""
        return KS * ((1 - theta) * math.exp(min(ALPHA * F_RT * x, 700.0))
                     - theta * math.exp(min(-(1 - ALPHA) * F_RT * x, 700.0)))  # fmt: skip

    def applied(t):
        """E(t) of the CV."""
        v, e1, e2 = LAW_CV.scan_rate_V_s, LAW_CV.E_start, LAW_CV.E_vertex
        tv = (e2 - e1) / v
        return e1 + v * t if t <= tv else e2 - v * (t - tv)

    def R(th):
        """The mixing law."""
        return r_red * (1 - th) + r_ox * th

    th0 = 1.0 / (1.0 + math.exp(-F_RT * LAW_CV.E_start))  # at rest at E_start
    tv = (LAW_CV.E_vertex - LAW_CV.E_start) / LAW_CV.scan_rate_V_s
    legs = [(0.0, tv), (tv, 2 * tv)]
    i = np.empty_like(t_out)
    if cdl > 0:

        def f(t, y):
            th, x = y
            dth = rate(th, x)
            return [dth, ((applied(t) - x) / R(th) - FAG * dth) / cdl]

        y0, out = [th0, LAW_CV.E_start], []
        for a, b in legs:
            s = solve_ivp(f, (a, b), y0, method="Radau", rtol=1e-12, atol=[1e-14, 1e-13],
                          dense_output=True)  # fmt: skip
            y0 = s.y[:, -1]
            out.append(s)
        for k, t in enumerate(t_out):
            th, x = out[0 if t <= tv else 1].sol(t)
            i[k] = (applied(t) - x) / R(th)  # i_F + C·dE_eff/dt
        return i

    def x_of(t, th):
        th = min(max(th, 0.0), 1.0)
        E = applied(t)
        i_e = FAG * rate(th, E)
        lo, hi = sorted((E, E - R(th) * i_e))
        if lo == hi:
            return E
        g = lambda x: (E - x) / R(th) - FAG * rate(th, x)  # noqa: E731
        return brentq(g, lo - 1e-12, hi + 1e-12, xtol=1e-16, rtol=1e-15)

    out, y0 = [], [th0]
    for a, b in legs:
        s = solve_ivp(lambda t, y: [rate(y[0], x_of(t, y[0]))], (a, b), y0, method="Radau",
                      rtol=1e-12, atol=1e-14, dense_output=True)  # fmt: skip
        y0 = s.y[:, -1]
        out.append(s)
    for k, t in enumerate(t_out):
        th = float(out[0 if t <= tv else 1].sol(t)[0])
        i[k] = FAG * rate(th, x_of(t, th))
    return i


@pytest.mark.slow
@pytest.mark.parametrize(
    "cdl, peaks",
    [(1.4e-6, (6.958263e-5, -6.022797e-5)), (0.0, (6.943346e-5, -6.011370e-5))],
)
def test_mixing_law_hand_integration(cdl, peaks):
    """The core's mixing law 300 → 150 Ω against the hand integration
    (≤ 1e-5 of i_p; the law moves the curve 16–20 % of i_p), and the peaks
    recorded on the 1 mV grid."""
    t = np.linspace(0.0, surface.duration(LAW_CV), 1601)[1:]  # t = 0 by its own convention
    ref = _hand(300.0, 150.0, cdl, t)
    got = _mixing_core(MixingResistance(300.0, 150.0, "S1"), cdl, t).current
    ip = np.abs(ref).max()
    assert np.max(np.abs(got - ref)) / ip < 1e-5
    assert ref.max() == pytest.approx(peaks[0], rel=2e-6)
    assert ref.min() == pytest.approx(peaks[1], rel=2e-6)


# ---- the core refuses several roots at C_dl = 0 -------------------------------------------


@pytest.mark.slow
def test_core_refuses_a_bistable_drop_at_cdl_zero():
    """C_dl = 0, a CA step from rest to 0.3 V on a fast-enough layer behind the sharp
    sigmoid (300 → 150 Ω at 0 V, w 5 mV): h meets several roots; the run is refused with
    the time and the bracket, not a step-size failure."""
    wave = Waveform(technique="CA", E_start=-0.4, E_step=0.3, duration_s=0.05)
    block = _mixing_block(0.0, wave, ks=21.6)
    with pytest.raises(solution.KirchhoffMultipleRootsError, match=r"at t = .* roots in") as e:
        solution.simulate(LAYER_SPEC, EL, wave, t_eval=np.linspace(0, 0.05, 101),
                          boundary=block, resistance=SHARP)  # fmt: skip
    assert e.value.t is not None and e.value.changes >= 2


def test_core_records_the_check_counts():
    """A run at C_dl = 0 that stays on one root records D-2's tier counts and the
    evaluations its sampling spent (metadata `resistance.uniqueness`)."""
    wave = Waveform(technique="CA", E_start=-0.4, E_step=0.3, duration_s=0.05)
    block = _mixing_block(0.0, wave, ks=15.0)
    res = solution.simulate(LAYER_SPEC, EL, wave, t_eval=np.linspace(0, 0.05, 101),
                            boundary=block, resistance=SHARP)  # fmt: skip
    u = res.metadata["resistance"]["uniqueness"]
    assert u["sampled"] > 0 and u["sample_evals"] > 0
    assert res.metadata["Ru_ohm"] == 300.0


def test_ode_form_allows_several_equilibria_and_records_the_jump():
    """At C_dl > 0 the sigmoid with several equilibria runs
    (the case the C_dl = 0 form refuses); metadata records that E_eff jumped (outputs
    where -h' ≤ 0). A layer fast enough to stay on one root records no jump."""
    wave = Waveform(technique="CA", E_start=-0.4, E_step=0.3, duration_s=0.05)
    t = np.linspace(0, 0.05, 501)
    kw = dict(t_eval=t, Cdl_F=1e-7, boundary=_mixing_block(1e-7, wave, ks=30.0),
              resistance=SHARP)  # fmt: skip
    res = solution.simulate(LAYER_SPEC, EL, wave, **kw)
    meta = res.metadata["resistance"]
    assert meta["rising_outputs"] >= 1 and meta["e_eff_jumped"]
    assert meta["note"] == solution.EEFF_JUMP_NOTE
    assert np.all(np.isfinite(res.current))
    kw["boundary"] = _mixing_block(1e-7, wave, ks=60.0)
    calm = solution.simulate(LAYER_SPEC, EL, wave, **kw).metadata["resistance"]
    assert calm["rising_outputs"] == 0 and not calm["e_eff_jumped"] and "note" not in calm


def test_core_validates_the_law_and_rp():
    """One R_u (a law and spec.Ru_ohm exclusive), a content key the block holds, a block
    for a law that reads one, R_p > 0."""
    t = np.linspace(0, 1, 11)
    cv = LAW_CV
    block = _mixing_block(0.0)
    with pytest.raises(ValueError, match="one or the other"):
        solution.simulate(replace(LAYER_SPEC, Ru_ohm=10.0), EL, cv, t_eval=t, boundary=block,
                          resistance=MixingResistance(1.0, 2.0))  # fmt: skip
    with pytest.raises(ValueError, match="does not hold"):
        solution.simulate(LAYER_SPEC, EL, cv, t_eval=t, boundary=block,
                          resistance=MixingResistance(1.0, 2.0, "S7"))  # fmt: skip
    with pytest.raises(ValueError, match="give a block"):
        solution.simulate(LAYER_SPEC, EL, cv, t_eval=t, resistance=MixingResistance(1.0, 2.0))
    for bad in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError, match="R_p"):
            solution.simulate(LAYER_SPEC, EL, cv, t_eval=t, boundary=block, R_p_ohm=bad)


# ---- R_p on a blank: closed forms --------------------------------------------------------

BLANK_CV = Waveform(technique="CV", E_start=0.2, E_vertex=-0.3, scan_rate_V_s=0.1)
C_BLANK = 1.4e-6


def _blank(ru):
    """No species, no block: the circuit alone."""
    return MechanismSpec("blank", (), (), Ru_ohm=ru)


def _circuit(ru, rp, c, wave, t):
    """R_u + (C ∥ R_p) driven by the CV from E_eff(0) = E_start (the core's rest): the
    current through R_u (A) at t, and the charge it passed by the end (C). Per leg,
    E = a + v·s and C·dx/dt = (E − x)/R_u − x/R_p, so x = k(a + v(s − τ)) + A·e^(−s/τ),
    k = R_p/(R_u + R_p), τ = C·R_u·R_p/(R_u + R_p)."""
    k, tau = rp / (ru + rp), c * ru * rp / (ru + rp)
    tv = abs(wave.E_vertex - wave.E_start) / wave.scan_rate_V_s
    v = math.copysign(wave.scan_rate_V_s, wave.E_vertex - wave.E_start)
    legs = [(0.0, tv, wave.E_start, v), (tv, 2 * tv, wave.E_vertex, -v)]
    x0, q, i = wave.E_start, 0.0, np.empty_like(t)
    for j, (t0, t1, a, sl) in enumerate(legs):
        amp = x0 - k * (a - sl * tau)
        sel = (t >= t0) & (t <= t1) if j == 0 else (t > t0) & (t <= t1)
        s = t[sel] - t0
        x = k * (a + sl * (s - tau)) + amp * np.exp(-s / tau)
        i[sel] = (a + sl * s - x) / ru
        L = t1 - t0
        # ∫ x ds over the leg, for the charge through R_p
        q += (
            k * (a * L + sl * L * L / 2 - sl * tau * L) + amp * tau * (1 - math.exp(-L / tau))
        ) / rp
        x0 = k * (a + sl * (L - tau)) + amp * math.exp(-L / tau)
    q += c * (x0 - wave.E_start)
    return i, q


@pytest.mark.parametrize("ru, rp", [(300.0, 1e4), (300.0, 5e5), (1e-3, 1e4)])
def test_rp_on_a_blank_is_the_closed_form(ru, rp):
    """R_p alone on a blank behind R_u, C_dl 1.4 µF: the closed form of R_u + (C ∥ R_p)
    (≤ 1e-6 of i_max; measured ≤ 4.8e-8), R_u → 0 included (E/R_p + C·v after
    a 1.4 ns transient); t = 0 reads 0 (Kirchhoff at rest, not i_p(0)); the charge
    q_F + q_C (q_p in q_C) at the end is the circuit's (≤ 1e-8)."""
    t = np.linspace(0.0, surface.duration(BLANK_CV), 2001)
    res = solution.simulate(_blank(ru), EL, BLANK_CV, t_eval=t, Cdl_F=C_BLANK, R_p_ohm=rp,
                            charge=True)  # fmt: skip
    ref, q_ref = _circuit(ru, rp, C_BLANK, BLANK_CV, t)
    i_max = np.abs(ref).max()
    assert np.max(np.abs(res.current[1:] - ref[1:])) / i_max < 1e-6
    assert res.current[0] == pytest.approx(0.0, abs=1e-12 * i_max)
    q = res.charge_at.charges(np.array([t[-1]]))
    assert (q[0, 0] + q[2, 0]) == pytest.approx(q_ref, rel=1e-8)
    assert res.metadata["R_p_ohm"] == rp
    if ru < 1:  # Ohm: away from the vertex, E/R_p + C·dE/dt
        E = res.potential
        mid = (t > 0.1) & (np.abs(t - t[-1] / 2) > 0.1)
        ohm = E / rp + C_BLANK * np.where(t <= t[-1] / 2, -0.1, 0.1)
        assert np.max(np.abs(res.current[mid] - ohm[mid])) / i_max < 1e-6


@pytest.mark.parametrize("ru, rp", [(300.0, 1e4), (300.0, 5e5), (1e-3, 1e4)])
def test_rp_charge_on_bdf_is_the_closed_form(ru, rp):
    """The R_p charge q_p on scipy's BDF (pinned: BDF is the subject). Its row was
    outside BDF's error control, which on a sweep (E_eff nearly linear in t) took long
    low-order steps and left q_p 14-26 % off from the first quarter of the leg on.
    q_F + q_C at a quarter, the vertex and the end is the circuit's (≤ 1e-8,
    the bound of the test above)."""
    t = np.linspace(0.0, surface.duration(BLANK_CV), 2001)
    res = solution.simulate(_blank(ru), EL, BLANK_CV, t_eval=t, Cdl_F=C_BLANK, R_p_ohm=rp,
                            charge=True, _integrator="BDF")  # fmt: skip
    assert res.metadata["integrator"]["method"] == "BDF"
    for k in (500, 1000, 2000):  # a quarter of the run, the vertex, the end
        q_ref = _circuit_charge(ru, rp, C_BLANK, BLANK_CV, t[k])
        q = res.charge_at.charges(np.array([t[k]]), leg=np.array([0 if k <= 1000 else 1]))
        assert (q[0, 0] + q[2, 0]) == pytest.approx(q_ref, rel=1e-8)


def _circuit_charge(ru, rp, c, wave, t_end):
    """The charge (C) through R_u by t_end of _circuit's CV: ∫x/R_p ds over each leg up to
    t_end, plus C·(x(t_end) − E_start); _circuit's end charge at t_end = the run's end."""
    k, tau = rp / (ru + rp), c * ru * rp / (ru + rp)
    tv = abs(wave.E_vertex - wave.E_start) / wave.scan_rate_V_s
    v = math.copysign(wave.scan_rate_V_s, wave.E_vertex - wave.E_start)
    x0, q = wave.E_start, 0.0
    for t0, t1, a, sl in [(0.0, tv, wave.E_start, v), (tv, 2 * tv, wave.E_vertex, -v)]:
        if t_end <= t0:
            break
        amp = x0 - k * (a - sl * tau)
        L = min(t1, t_end) - t0
        q += (
            k * (a * L + sl * L * L / 2 - sl * tau * L) + amp * tau * (1 - math.exp(-L / tau))
        ) / rp
        x0 = k * (a + sl * (L - tau)) + amp * math.exp(-L / tau)
    return q + c * (x0 - wave.E_start)


def test_rp_without_ru_is_ohm():
    """No R_u: i = E/R_p + C_dl·dE/dt exactly, t = 0 included (not a transient)."""
    t = np.linspace(0.0, surface.duration(BLANK_CV), 501)
    rp = 2e4
    res = solution.simulate(_blank(0.0), EL, BLANK_CV, t_eval=t, Cdl_F=C_BLANK, R_p_ohm=rp,
                            charge=True)  # fmt: skip
    slope = np.where(t < t[-1] / 2, -0.1, 0.1)
    ohm = res.potential / rp + C_BLANK * slope
    assert np.max(np.abs(res.current - ohm)) < 1e-12 * np.abs(ohm).max()
    assert res.current[0] == pytest.approx(0.2 / rp + C_BLANK * -0.1, rel=1e-12)


def test_rp_at_cdl_zero_is_the_divider():
    """C_dl = 0 behind R_u: the root includes R_p, i = E/(R_u + R_p), t = 0 too."""
    t = np.linspace(0.0, surface.duration(BLANK_CV), 201)
    res = solution.simulate(_blank(300.0), EL, BLANK_CV, t_eval=t, R_p_ohm=1e4, charge=True)
    ref = res.potential / (300.0 + 1e4)
    assert np.max(np.abs(res.current - ref)) < 1e-12 * np.abs(ref).max()


# ---- the new Jacobian entries ----------------------------------------------------------

I2_WAVE = Waveform(technique="CV", E_start=-0.4, E_vertex=0.01, scan_rate_V_s=0.1)


def _i2(monkeypatch, law, cdl, deviation, rp=math.inf):
    """Largest relative |J − J_FD| over every row and column at the end of the first leg
    (E_eff near E_s = 0, where R' peaks), with the charge rows (q_F, q_B, q_p)."""
    block = _mixing_block(cdl, I2_WAVE, deviation=deviation)
    t = np.linspace(0.0, surface.duration(I2_WAVE), 201)
    legs, _ = _capture(monkeypatch, LAYER_SPEC, EL, I2_WAVE, t_eval=t, Cdl_F=cdl,
                       numerics=Numerics(rtol=1e-10), boundary=block, charge=True,
                       resistance=law, R_p_ohm=rp)  # fmt: skip
    rhs, jac, args, t1, y = legs[0]
    n = y.size
    n_q = 3 if math.isfinite(rp) else 2
    # the charges' own columns are exactly zero (no row reads a charge); differences there
    # read only the root's 1e-13 V noise over a step of 1e-6 of the charge (root form)
    assert not np.any(jac(t1, y, *args).toarray()[:, n - n_q :])
    volts = [0] if cdl > 0 else [-1]  # -1: no potential state in the root form
    return _fd_error(rhs, jac, args, t1, y, list(range(n)), list(range(n - n_q)), volts)


@pytest.mark.parametrize("cdl", [1.4e-6, 0.0])
@pytest.mark.parametrize("deviation", [False, True])
def test_jacobian_of_the_mixing_law_on_z(monkeypatch, cdl, deviation):
    """∂R_u/∂z (the mixing law, R 300 → 150 Ω reading S1) with R_p on: the ODE
    row's block columns and the root form's dG/dy, on the absolute layer (θ linear in z,
    its gradient constant) and the deviation block (central differences of content)."""
    law = MixingResistance(300.0, 150.0)
    monkeypatch.setattr(solution, "KIRCHHOFF_ROW", "root")  # the root form, not the row form
    assert _i2(monkeypatch, law, cdl, deviation, rp=2e4) < 1e-6


@pytest.mark.parametrize("cdl", [1.4e-6, 0.0])
def test_jacobian_of_the_sigmoid_on_e_eff(monkeypatch, cdl):
    """∂R_u/∂E_eff (the sigmoid at its steepest, E_s 0, w 20 mV) with R_p on."""
    assert _i2(monkeypatch, MED_SIGMOID, cdl, False, rp=2e4) < 1e-6


def test_jacobian_of_rp_alone(monkeypatch):
    """R_p behind a constant R_u: g_p on (ie, ie) and q_p's row (ODE)."""
    assert _i2(monkeypatch, ConstantResistance(300.0), 1.4e-6, False, rp=5e3) < 1e-6


def test_content_gradient_of_the_absolute_layer_is_e1():
    """The θ reader: central differences of the absolute layer's S1 = z[1] give e_1."""
    blk = _mixing_block(0.0, deviation=False)
    g = solution._content_gradient(blk, "S1", blk.initial(-0.4, np.zeros(0)))
    assert np.allclose(g, np.eye(blk.size)[1], rtol=0, atol=1e-9)


# ---- regressions ---------------------------------------------------


def test_the_theta_gradient_keeps_a_deviation_blocks_e_ref_column():
    """Probes took a deviation layer's content as linear (started
    saturated at 1.2 V; two couples whose intermediate vanishes at both extremes), losing
    ∂θ/∂E_ref. The gradient is now central differences at every Jacobian: at E_ref near
    the couples it has the E_ref column (a finer difference agrees)."""
    wave = Waveform(technique="CV", E_start=1.2, E_vertex=-1.0, scan_rate_V_s=0.1)
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=100.0, E0=-0.5),
                                  SurfaceCouple(ks_s=100.0, E0=-0.4)),
                         Gamma_mol_cm2=GAMMA, Ru_ohm=300.0)  # fmt: skip
    dev = layers.make_block(model, AREA, wave, 1.4e-6)
    assert isinstance(dev, layers.DeviationLayerBlock)
    z = np.zeros(dev.size)
    z[-1] = -0.4  # u = 0, E_ref −0.4 V
    g = solution._content_gradient(dev, "S1", z)
    h = 1e-8
    zp, zm = z.copy(), z.copy()
    zp[-1] += h
    zm[-1] -= h
    fine = (float(dev.content(zp)["S1"]) - float(dev.content(zm)["S1"])) / (2 * h)
    assert abs(fine) > 1.0 and g[-1] == pytest.approx(fine, rel=1e-5)


def test_i2_on_the_two_couple_deviation_layer(monkeypatch):
    """The same case through the core: the mixing law on the two-couple deviation
    layer swept from 1.2 V to −0.42 V (C_dl 1.4 µF): the Jacobian's block columns, E_ref's
    included, match differences of the RHS (the cached probe gradient read +1092 for
    −30325 there)."""
    wave = Waveform(technique="CV", E_start=1.2, E_vertex=-0.42, scan_rate_V_s=0.1)
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=100.0, E0=-0.5),
                                  SurfaceCouple(ks_s=100.0, E0=-0.4)),
                         Gamma_mol_cm2=GAMMA, Ru_ohm=300.0)  # fmt: skip
    block = layers.make_block(model, AREA, wave, 1.4e-6)
    t = np.linspace(0.0, surface.duration(wave), 201)
    legs, _ = _capture(monkeypatch, LAYER_SPEC, EL, wave, t_eval=t, Cdl_F=1.4e-6,
                       numerics=Numerics(rtol=1e-10), boundary=block,
                       resistance=MixingResistance(300.0, 150.0))  # fmt: skip
    rhs, jac, args, t1, y = legs[0]
    n = y.size
    assert _fd_error(rhs, jac, args, t1, y, list(range(n)), list(range(n)), [0]) < 1e-6


def test_three_roots_spread_wider_than_the_step_are_refused():
    """A set where 1 + (E − x)·R'/R dips below 0 only between the suspect grid's
    points, with three roots 0.67 mV apart (> w/8): refused, not one returned."""
    law = SigmoidResistance(1.0, 1e-30, 0.0, 0.005)
    E = 0.010015

    def current(x):
        d = max(x - 0.004, 0.0)
        return 0.02003 + 1.5e6 * d**3, 4.5e6 * d**2

    with pytest.raises(solution.KirchhoffMultipleRootsError):
        solution.kirchhoff_root(current, E, law.r_max, law=law)


def test_a_large_resistance_ratio_keeps_r_positive():
    """R_red + ΔR·σ cancelled to 0 at R_red/R_ox = 1e16; the convex form keeps R_ox."""
    assert MixingResistance(1e16, 1.0).resistance(1.0, 0.0)[0] == 1.0
    sig = SigmoidResistance(1e16, 1.0, 0.0, 0.02)
    assert sig.resistance(0.0, 2.0)[0] == pytest.approx(1.0, rel=1e-12)
    x, _ = solution.kirchhoff_root(lambda x: (x + 1, 1.0), 2.0, sig.r_max, law=sig)
    assert math.isfinite(x)


@pytest.mark.parametrize("charge", [False, True])
def test_rp_alone_on_a_blank_holds(charge):
    """A blank with R_p alone (no state but its charges) on a
    programme of holds crashed in the exact-holds propagator; i = E/R_p, q = Σ E·Δt/R_p."""
    from echemlab.programme import Programme

    prog = Programme(((0.0, 1.0, 0.2, 0.0), (1.0, 2.0, 0.3, 0.0)), 0.1)
    t = np.linspace(0.0, 2.0, 41)
    res = solution.simulate(_blank(0.0), EL, prog, t_eval=t, Cdl_F=1e-6, R_p_ohm=1e4,
                            charge=charge)  # fmt: skip
    assert np.allclose(res.current, res.potential / 1e4, rtol=1e-12, atol=0)
    if charge:
        q = res.charge_at.charges(np.array([2.0]))
        # q_C = C·(E − E_start) + q_p
        assert q[2, 0] == pytest.approx(1e-6 * 0.2 + (0.2 + 0.3) / 1e4, rel=1e-9)
