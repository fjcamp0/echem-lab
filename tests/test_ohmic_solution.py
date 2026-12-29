"""Uncompensated resistance for species in solution (engine.py, the native core's boundary).

These tests once also ran Soft Potato's R_u loop (an E_eff fixed point over its runs);
that path left with Soft Potato's runtime dependency, and its own tests (negligible-drop
shortcut, Kirchhoff step, node spacing, non-convergence) with it. The charge-balance test
still uses a Soft Potato run as an independent i_F when the `crosscheck` extra is
installed (it skips without it).

Validation is independent of the code under test: a method-of-lines solver written here
(planar diffusion, Butler–Volmer at the surface, Kirchhoff ODE for E_eff, scipy Radau)
must reproduce engine.run behind R_u while R_u moves the curve noticeably. No literature
table is used.
"""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from echemlab import config, engine, fit, solution
from echemlab.mechanism import from_chemistry
from echemlab.params import Chemistry, Electrode, Waveform

FARADAY = 96485.33212
F_RT = FARADAY / (8.314462618 * 298.15)
AREA_MM2 = 7.07
D_CM2_S = 1e-5
K0_CM_S = 0.01
ELECTRODE = Electrode(area_mm2=AREA_MM2)


def _chem(ru, **kw):
    """Reduction of 1 mM Ox, Butler–Volmer, equal D, behind R_u."""
    base = dict(kinetics="butler_volmer", k0_cm_s=K0_CM_S, D_ox_cm2_s=D_CM2_S,
                D_red_cm2_s=D_CM2_S, Ru_ohm=ru)  # fmt: skip
    return Chemistry(**{**base, **kw})


_REFERENCE_CACHE: dict = {}


def _reference(wave: Waveform, ru: float, cdl: float, times: np.ndarray, k0_cm_s=K0_CM_S):
    """_reference_run, cached: each case is solved once per session although both engines
    (conftest `numerics`) and test_native_solver.py compare against it (minutes per case)."""
    key = (wave, ru, cdl, k0_cm_s, np.asarray(times, float).tobytes())
    if key not in _REFERENCE_CACHE:
        _REFERENCE_CACHE[key] = _reference_run(wave, ru, cdl, times, k0_cm_s)
    return _REFERENCE_CACHE[key].copy()


def _reference_run(wave: Waveform, ru: float, cdl: float, times: np.ndarray, k0_cm_s=K0_CM_S):
    """Total current (A) by an independent method of lines; E + Ox + e ⇌ Red, c_O + c_R = c*.

    Node 0 is the surface with a half control volume; Butler–Volmer flux there; geometric
    grid (2e-8 m, ratio 1.04) out to 6√(DT); E_eff a state: C·dE_eff/dt = (E - E_eff)/R - i_F.
    """
    D, c, k0, alpha = D_CM2_S * 1e-4, 1.0, k0_cm_s * 1e-2, 0.5
    area = AREA_MM2 * 1e-6
    span = abs(wave.E_vertex - wave.E_start)
    t_leg = span / wave.scan_rate_V_s
    n_legs = 2 * wave.n_cycles if wave.technique == "CV" else 1
    T = n_legs * t_leg
    w = [2e-8]
    while sum(w) < 6 * np.sqrt(D * T):
        w.append(w[-1] * 1.04)
    x = np.concatenate([[0.0], np.cumsum(w)])
    h = np.diff(x)
    vol = np.concatenate([[h[0] / 2], (h[:-1] + h[1:]) / 2, [h[-1] / 2]])
    sign = np.sign(wave.E_vertex - wave.E_start)

    def applied(t):
        """Triangle (CV, any number of cycles) or a single ramp (LSV)."""
        k = min(int(t // t_leg), n_legs - 1)
        tau = t - k * t_leg
        dist = tau if k % 2 == 0 else t_leg - tau
        return wave.E_start + sign * wave.scan_rate_V_s * dist

    def rhs(t, y):
        cO, e = y[:-1], y[-1]
        eta = F_RT * e  # E0 = 0
        rate = k0 * (np.exp(-alpha * eta) * cO[0] - np.exp((1 - alpha) * eta) * (c - cO[0]))
        flux = D * np.diff(cO) / h
        d = np.zeros_like(cO)
        d[:-1] += flux
        d[1:] -= flux
        d[0] -= rate
        d /= vol
        d[-1] = 0.0
        i_f = -FARADAY * area * rate
        return np.concatenate([d, [((applied(t) - e) / ru - i_f) / cdl]])

    y0 = np.concatenate([np.full(len(x), c), [wave.E_start]])
    out = []
    for k in range(n_legs):
        a, b = k * t_leg, (k + 1) * t_leg
        sel = times[(times >= a) & (times <= b)] if k == 0 else times[(times > a) & (times <= b)]
        # the leg's end is always requested, so the next leg starts from the vertex state
        # even when the output times skip it
        ask = np.union1d(sel, [b])
        sol = solve_ivp(rhs, (a, b), y0, method="Radau", t_eval=ask, rtol=1e-9, atol=1e-12,
                        max_step=(b - a) / 400)  # fmt: skip
        assert sol.success and sol.t[-1] == b
        out.append(sol.y[-1][np.isin(ask, sel)])
        y0 = sol.y[:, -1]
    e_eff = np.concatenate(out)
    return (np.array([applied(t) for t in times]) - e_eff) / ru


@pytest.mark.parametrize(
    "ru, cdl, rate, kinetics",
    [
        (2000.0, 1e-5, 0.1, "butler_volmer"),
        (20000.0, 1e-5, 0.1, "butler_volmer"),
        (2000.0, 1e-6, 1.0, "butler_volmer"),
        (5000.0, 1e-9, 0.1, "butler_volmer"),
        (2000.0, 1e-5, 0.1, "nernst"),
    ],
)
@pytest.mark.slow
def test_ohmic_cv_matches_an_independent_method_of_lines(ru, cdl, rate, kinetics, numerics):
    """engine.run behind R_u agrees with the solver above to 3e-4 of i_p, while R_u moves
    the curve by > 30 %. At R_u ≈ 0 the two solvers already differ by ~1e-4 of i_p (their
    own discretisations), so the iteration adds nothing measurable (measured 0.9-1.1e-4).
    The reversible case runs Butler–Volmer at engine.REVERSIBLE_K0_M_S on both sides.
    The reference is sampled, so is the run (average=False)."""
    wave = Waveform("CV", 0.4, -0.4, rate)
    times = np.linspace(0, 1.6 / rate, 801)
    k0 = K0_CM_S if kinetics == "butler_volmer" else engine.REVERSIBLE_K0_M_S * 100
    ref = _reference(wave, ru, cdl, times, k0_cm_s=k0)
    sim = engine.run(_chem(ru, kinetics=kinetics), ELECTRODE, wave, t_eval=times, Cdl_F=cdl,
                     numerics=numerics, average=False)  # fmt: skip
    plain = engine.run(_chem(0.0, kinetics=kinetics), ELECTRODE, wave, t_eval=times, Cdl_F=cdl,
                       numerics=numerics)  # fmt: skip
    ip = np.max(np.abs(ref))
    assert np.max(np.abs(sim.current - ref)) <= 3e-4 * ip
    assert np.max(np.abs(plain.current - ref)) > 0.3 * ip
    assert np.array_equal(sim.time, times)


@pytest.mark.parametrize("technique, cycles", [("LSV", 1), ("CV", 2)])
@pytest.mark.slow
def test_ohmic_lsv_and_two_cycles_on_an_output_grid_that_skips_the_vertices(
    technique, cycles, numerics
):
    """LSV and a two-cycle CV, output times that miss every vertex: still ≤ 3e-4 of i_p
    (sampled, as the reference)."""
    rate, ru, cdl = 0.1, 3000.0, 1e-5
    wave = Waveform(technique, 0.4, -0.4, rate, n_cycles=cycles)
    T = (2 * cycles if technique == "CV" else 1) * 8.0
    times = np.linspace(0, T, 504)  # 8 s multiples fall between these points
    assert not np.any(np.isclose(times[1:-1] % 8.0, 0.0))
    ref = _reference(wave, ru, cdl, times)
    sim = engine.run(_chem(ru), ELECTRODE, wave, t_eval=times, Cdl_F=cdl, numerics=numerics,
                     average=False)  # fmt: skip
    assert np.max(np.abs(sim.current - ref)) <= 3e-4 * np.max(np.abs(ref))


@pytest.mark.slow
def test_ohmic_run_refuses_invalid_output_times():
    """Negative, unsorted, repeated or late times are refused, not dropped or misindexed
    (as Soft Potato's R_u loop once did; the native core refuses them)."""
    wave = Waveform("CV", 0.4, -0.4, 0.1)
    for bad in ([-1.0, 0.0, 1.0], [0.0, 2.0, 1.0], [0.0, 1.0, 1.0], [0.0, 17.0], [], [np.nan]):
        with pytest.raises(ValueError, match="t_eval"):
            engine.run(_chem(500.0), ELECTRODE, wave, t_eval=np.array(bad))
    ok = engine.run(_chem(500.0), ELECTRODE, wave, t_eval=np.array([0.0, 8.0, 16.0 + 1e-12]))
    assert ok.time[-1] == 16.0


@pytest.mark.slow
def test_vanishing_ru_reproduces_the_plain_curve(numerics):
    """1e-3 Ω gives the R_u = 0 curve; 1 and 2 Ω depart from it linearly (ratio ½ within
    3 %). The native engine has no negligible-drop shortcut (Soft Potato's R_u loop had
    one): it solves the drop at any R_u, so its 1e-3 Ω run is a second integration and
    agrees to the integrator's accuracy, 1e-6 of i_p (measured 4.8e-7;
    test_native_solver.py, test_vanishing_ru_tends_to_the_native_plain_curve), not bit for
    bit; t = 0 is a convention there."""
    wave = Waveform("CV", 0.4, -0.4, 0.1)
    times = np.linspace(0, 16, 401)

    def run(ru):
        """One run on this test's grid with the engine under test."""
        return engine.run(_chem(ru), ELECTRODE, wave, t_eval=times, numerics=numerics)

    plain = run(0.0).current
    tiny = run(1e-3)
    bound, first = 1e-6, 1  # a second integration; t = 0 is a convention there
    gap = np.abs(tiny.current[first:] - plain[first:])
    assert np.max(gap) <= bound * np.max(np.abs(plain))
    one = run(1.0)
    d1 = one.current - plain
    d2 = run(2.0).current - plain
    assert "ohmic_drop" not in one.metadata
    k = first + np.argmax(np.abs(d2[first:]))
    assert d1[k] / d2[k] == pytest.approx(0.5, rel=0.03)


@pytest.mark.slow
def test_charge_balance_through_ru(numerics, softpotato_live):
    """∫i dt = ∫i_F dt + C_dl·(E_eff(T) - E_eff(0)), i_F from a Soft Potato run at E_eff
    (independent of the core; it skips without the extra)."""
    from softpotato.techniques import CallableSegment, CustomWaveform

    wave = Waveform("CV", 0.4, -0.4, 0.1)
    cdl = 1e-5
    sim = engine.run(_chem(3000.0), ELECTRODE, wave, Cdl_F=cdl, numerics=numerics)
    nodes, e_eff = sim.nodes, sim.potential_eff
    seg = CallableSegment(lambda tau: np.interp(tau, nodes, e_eff), nodes[-1], event_times=[8.0])
    spec = from_chemistry(_chem(0.0))
    i_f = softpotato_live._solve(spec, ELECTRODE, CustomWaveform([seg]), nodes).current
    i_f = np.asarray(i_f)
    total = np.trapezoid(sim.current, sim.time)
    faradaic = np.trapezoid(i_f, nodes) + cdl * (e_eff[-1] - e_eff[0])
    q = np.trapezoid(np.abs(sim.current), sim.time)
    assert abs(total - faradaic) <= 1e-4 * q


def test_ru_validation_keys_and_files():
    """Ru travels Chemistry → MechanismSpec, is fittable only from > 0, and fit.yaml writes
    it only when > 0."""
    with pytest.raises(ValueError, match="Ru"):
        _chem(-1.0).validate()
    with pytest.raises(ValueError, match="Ru"):
        replace(from_chemistry(_chem(0.0)), Ru_ohm=float("nan")).validate()
    spec = from_chemistry(_chem(150.0))
    assert spec.Ru_ohm == 150.0 and "S.Ru_ohm" in spec.param_keys()
    assert spec.with_value("S.Ru_ohm", 75.0).get("S.Ru_ohm") == 75.0
    assert "S.Ru_ohm" not in from_chemistry(_chem(0.0)).param_keys()
    wave = Waveform("CV", 0.4, -0.4, 0.1)
    for chem in (_chem(0.0), _chem(150.0), spec):
        names = ["ET1.E0"] if chem is spec else ["E0"]
        cfg = config.FitConfig(chemistry=chem, electrode=ELECTRODE, waveform=wave, fit=names)
        text = config.to_yaml(cfg)
        assert ("Ru_ohm" in text) == (chem.Ru_ohm > 0)
        assert config.from_yaml(text).chemistry == chem
    card = solution.describe_native(spec, "planar")  # the card behind R_u
    assert "R_u = 150 Ω" in card["regime"] and card["assumptions"]
    with pytest.raises(ValueError, match="measured starting value"):
        fit.fit_sweeps([fit.Sweep("a", np.zeros(20), np.zeros(20), wave)], _chem(0.0),
                       ELECTRODE, ["Ru_ohm"])  # fmt: skip


def _sweeps(chem, cdls, rates, noise=0.002, seed=4):
    """Synthetic CVs behind R_u with their own C_dl, plus Gaussian noise."""
    rng = np.random.default_rng(seed)
    out = []
    for rate, cdl in zip(rates, cdls):
        wave = Waveform("CV", 0.4, -0.4, rate)
        t = np.linspace(0, 1.6 / rate, 300)
        sim = engine.run(chem, ELECTRODE, wave, t_eval=t, Cdl_F=cdl)
        i = sim.current + noise * np.max(np.abs(sim.current)) * rng.standard_normal(len(t))
        out.append(fit.Sweep(f"{rate:g}", sim.potential, i, wave, time_s=t))
    return out


@pytest.mark.slow
def test_fit_behind_ru_recovers_k0_ru_and_coupled_cdl():
    """Three rates, R_u = 300 Ω (drop ~20 mV at 1 V/s): k0, R_u and each C_dl come back
    within 3 %; the same data fitted without R_u give a k0 more than 15 % low."""
    truth = _chem(300.0, k0_cm_s=0.005)
    cdls = (8e-6, 1.2e-5, 1.0e-5)
    sweeps = _sweeps(truth, cdls, (0.1, 1.0, 5.0))
    start = replace(truth, k0_cm_s=0.01, Ru_ohm=200.0)
    out = fit.fit_sweeps(sweeps, start, ELECTRODE, ["k0_cm_s", "Ru_ohm", "Cdl_uF"])
    assert out.success
    assert out.values["k0_cm_s"] == pytest.approx(0.005, rel=0.03)
    assert out.values["Ru_ohm"] == pytest.approx(300.0, rel=0.03)
    for sf, c in zip(out.sweeps, cdls):
        assert sf.cdl_uF == pytest.approx(c * 1e6, rel=0.03)
    assert out.model["model"] == "solution" and "R_u = " in out.model["regime"]
    naive = fit.fit_sweeps(sweeps, replace(start, Ru_ohm=0.0), ELECTRODE, ["k0_cm_s", "Cdl_uF"])
    assert naive.values["k0_cm_s"] < 0.85 * 0.005
