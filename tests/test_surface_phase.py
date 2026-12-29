"""Frumkin layer past νGθ_T = 2: the mean-field phase transition.

Sources: Laviron 1974 (isotherm, critical
point at g = 2), Laviron & Roullier 1980 eq. (3) (rate law), Scholz, Schröder & Gulaboski
2005 §5.11.6 (miscibility gap, inert zone). Closed forms checked here: the spinodal of
φ(u) = u - g·tanh(u/2), the slow-scan hysteresis W₀ = 2|φ(u_s)|·RT/nF, the dynamic-fold
delay ΔE_s ∝ (v/ks)^(2/3) with the Airy constant, charge conservation Q = nFAΓ. No R_u
anywhere here but in section 10.

The phase law runs on the core (layers.SurfaceLayerBlock), so the tests that read the
population path's sampled current read the core's (`_core`).
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import simpson, solve_ivp
from scipy.optimize import brentq

from echemlab import fit, layers, solution, surface
from echemlab.elements import CPELadderElement
from echemlab.params import Acquisition, Electrode, Numerics, Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

T = 298.15
f = FARADAY / (GAS_CONSTANT * T)
AREA = 1e-6  # m²
GAMMA = 1e-10  # mol cm⁻²
QFG = FARADAY * AREA * GAMMA * 1e4  # C: the charge of the whole layer, n = 1
A1 = 2.338107410459767  # |first zero of Ai|
# (α, β, γ, λ, μ), all with g = 7: symmetric; asymmetric β/λ with α ≠ ½ and a shifted
# centre (sθ_T = -3); γ and μ non-zero with α = 0.7 (the table of the fold law).
SETS = [(0.5, 3.5, 0.0, 3.5, 0.0), (0.3, 5.0, 0.0, 2.0, 0.0), (0.7, 1.0, 0.5, 4.0, -2.5)]


def _layer(g=None, ks=1e5, alpha=0.5, coeffs=None, E0=0.0):
    """One-couple Frumkin layer: symmetric λ = β = g/2, or (β, γ, λ, μ) given."""
    beta, gam, lam, mu = coeffs if coeffs is not None else (g / 2, 0.0, g / 2, 0.0)
    return SurfaceModel(
        couples=(SurfaceCouple(E0=E0, ks_s=ks, alpha=alpha),),
        Gamma_mol_cm2=GAMMA,
        beta=beta,
        gamma=gam,
        lam=lam,
        mu=mu,
    )


def _from_set(s, ks):
    """Model of one of SETS at rate constant ks."""
    alpha, beta, gam, lam, mu = s
    return _layer(ks=ks, alpha=alpha, coeffs=(beta, gam, lam, mu))


def _centre(model):
    """E_c = E0' + ((μ - β) + (λ - γ))/nf, written out here."""
    return model.couples[0].E0 + ((model.mu - model.beta) + (model.lam - model.gamma)) / f


def _spinodal_by_bracketing(g):
    """(u_s, |φ(u_s)|, χ_s) from the root of φ'(u) = 1 - (g/2)·sech²(u/2), independently."""
    u_s = brentq(lambda u: 1 - 0.5 * g / math.cosh(0.5 * u) ** 2, 1e-12, 50.0, xtol=1e-15)
    phi = u_s - g * math.tanh(0.5 * u_s)
    return u_s, abs(phi), 1 / (1 + math.exp(-u_s))


def _fold_delay(model, v, anodic):
    """ΔE_s of the fold law, written out here (Q_s from its own formula)."""
    a = model.couples[0].alpha
    g = model.g
    q = math.sqrt(1 - 2 / g)
    x = (1 + q) / 2 if anodic else (1 - q) / 2
    Q = (1 - x) ** (1 - a) * x**a
    Q *= math.exp(
        -2 * ((1 - a) * model.beta + a * model.mu) * (1 - x)
        - 2 * ((1 - a) * model.gamma + a * model.lam) * x
    )
    eps = f * v / model.couples[0].ks_s
    return A1 * (eps**2 / (2 * g * g * q * Q * Q)) ** (1 / 3) / f


def _jump_grid(lo, hi, v, fine_at, half, spacing, coarse=1e-3):
    """Output times of a sweep lo → hi (or back): coarse, plus fine windows (V) at `fine_at`."""
    E = [np.arange(min(lo, hi), max(lo, hi), coarse)]
    for e in fine_at:
        E.append(np.arange(e - half, e + half, spacing))
    E = np.unique(np.concatenate(E + [np.array([lo, hi])]))
    E = E[(E >= min(lo, hi)) & (E <= max(lo, hi))]
    return np.sort(np.abs(E - lo) / v)


def _core(model, wave, times, average=True):
    """Per-FΓ current of the phase law on the core (layers.simulate), at increasing times."""
    ts, back = np.unique(np.asarray(times, float), return_inverse=True)
    res = layers.simulate(model, AREA, wave, t_eval=ts, average=average)
    return res.current[back.ravel()] / (QFG * model.couples[0].n)


def _peak_E(res, sign):
    """Potential of the largest anodic (sign +1) or cathodic (-1) current."""
    return res.potential[np.argmax(sign * res.current)]


# --------------------------------------------------------------- 1. static closed forms
@pytest.mark.parametrize("g", [2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0])
def test_spinodal_and_slow_scan_width_match_the_bracketed_root(g):
    """|φ(u_s)|, χ_s and W₀ against the root of φ' found by bracketing, to 1e-10."""
    u_s, phi_s, chi_s = _spinodal_by_bracketing(g)
    q = surface._phase_q(g)
    assert surface._phase_spinodal_c(g) == pytest.approx(phi_s, rel=1e-10)
    assert (1 + q) / 2 == pytest.approx(chi_s, rel=1e-10)
    model = _layer(g)
    assert surface.phase_hysteresis_V(model) == pytest.approx(2 * phi_s / f, rel=1e-10)
    lo, hi = surface.phase_spinodals_V(model)
    assert hi == pytest.approx(_centre(model) + phi_s / f, rel=1e-10)
    assert lo == pytest.approx(_centre(model) - phi_s / f, rel=1e-10)


def test_hysteresis_table_and_near_critical_asymptote():
    """g = 7 → 176.671991318 mV; g → 2⁺: W₀ → (2√2/3)(g - 2)^(3/2)·RT/F."""
    assert surface.phase_hysteresis_V(_layer(7.0)) * 1e3 == pytest.approx(176.671991318, abs=1e-8)
    table = {3: 21.3, 4: 54.8, 5: 93.0, 6: 133.9, 7: 176.7, 8: 220.7}
    for g, mV in table.items():
        assert surface.phase_hysteresis_V(_layer(float(g))) * 1e3 == pytest.approx(mV, abs=0.05)
    for dg in (1e-2, 1e-4, 1e-6):  # the series branch of _phase_spinodal_c (q < 0.1)
        W = surface._phase_spinodal_c(2 + dg) * 2
        assert W == pytest.approx(2 * math.sqrt(2) / 3 * dg**1.5, rel=2 * dg)
    for g in (2.0001, 2.02, 2.0204, 2.03):  # both branches of the q < 0.1 switch
        assert surface._phase_spinodal_c(g) == pytest.approx(_spinodal_by_bracketing(g)[1], 1e-9)
    assert surface.phase_hysteresis_V(_layer(2.0)) == 0.0
    assert surface.phase_hysteresis_V(_layer(1.995)) == 0.0


# --------------------------------------------------------- 2. slow-scan peak separation
@pytest.mark.slow
@pytest.mark.parametrize("g", [3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
def test_slow_scan_peak_separation_is_the_mean_field_hysteresis(g):
    """m = ks/(nfv) ≈ 2.6e6: Ep,a - Ep,c = W₀ + both fold delays (0.05 mV), = W₀ (1 mV)."""
    v, ks = 1e-3, 1e5
    model = _layer(g, ks=ks)
    W0 = surface.phase_hysteresis_V(model)
    excess = _fold_delay(model, v, True) + _fold_delay(model, v, False)
    span = W0 / 2 + 0.2
    wave = Waveform("CV", -span, span, v)
    e_lo, e_hi = surface.phase_spinodals_V(model)
    half = surface.duration(wave) / 2
    fwd = _jump_grid(-span, span, v, [e_hi], 5e-4, 2e-6)
    back = half + _jump_grid(span, -span, v, [e_lo], 5e-4, 2e-6)
    times = np.unique(np.concatenate([fwd, back]))
    res = surface.simulate(model, AREA, wave, t_eval=times)
    split = _peak_E(res, +1) - _peak_E(res, -1)
    assert split == pytest.approx(W0 + excess, abs=5e-5)
    assert split == pytest.approx(W0, abs=1e-3)


# ------------------------------------------------------------ 3-4. dynamic-fold delay
def _jump_position(model, v, anodic, delay):
    """Potential of the jump (largest interval-averaged current) on a fine local grid."""
    e_lo, e_hi = surface.phase_spinodals_V(model)
    e_s = e_hi if anodic else e_lo
    sign = 1.0 if anodic else -1.0
    start = e_s - sign * 0.15
    stop = e_s + sign * max(0.01, 20 * delay)
    wave = Waveform("LSV", start, stop, v)
    centre = e_s + sign * delay
    times = _jump_grid(start, stop, v, [centre], 3 * delay, delay / 2000)
    times = np.minimum(times, surface.duration(wave))
    res = surface.simulate(model, AREA, wave, t_eval=times)
    return _peak_E(res, sign), e_s


@pytest.mark.slow
@pytest.mark.parametrize("anodic", [True, False], ids=["anodic", "cathodic"])
@pytest.mark.parametrize("s", SETS, ids=["symmetric", "asymmetric-shifted", "gamma-mu"])
def test_jump_lags_the_spinodal_by_the_dynamic_fold_law(s, anodic):
    """m = 1e6: the jump lags E_s± by ΔE_s within 5 %; E_s± itself is at E_c ± |φ_s|/nf.

    There is no scan-rate threshold below which the jump is independent of v.
    """
    v = 0.01
    model = _from_set(s, ks=1e6 * f * v)
    delay = _fold_delay(model, v, anodic)
    assert surface.phase_fold_delay_V(model, v, anodic) == pytest.approx(delay, rel=1e-12)
    jump, e_s = _jump_position(model, v, anodic, delay)
    phi_s = _spinodal_by_bracketing(model.g)[1]
    assert e_s == pytest.approx(_centre(model) + (phi_s if anodic else -phi_s) / f, abs=1e-12)
    assert abs(jump - e_s) == pytest.approx(delay, rel=0.05)


@pytest.mark.slow
def test_fold_delay_scales_as_m_to_the_minus_two_thirds():
    """Log–log slope of the delay against m = ks/(nfv) over 1e5–1e7: -2/3 ± 0.03."""
    v = 0.01
    ms = np.array([1e5, 1e6, 1e7])
    delays = []
    for m in ms:
        model = _from_set(SETS[2], ks=m * f * v)
        pred = _fold_delay(model, v, True)
        jump, e_s = _jump_position(model, v, True, pred)
        delays.append(jump - e_s)
    slope = np.polyfit(np.log(ms), np.log(delays), 1)[0]
    assert slope == pytest.approx(-2 / 3, abs=0.03)


# ------------------------------------------------------------------------ 5. charge
@pytest.mark.slow
def test_charge_is_conserved_per_sweep_and_cycle_two_repeats_cycle_one():
    """Q = nFAΓ per sweep: 1e-6 from the averaged current on a 1 mV grid; 1e-4 sampled.

    g = 7, ks = 1e3 s⁻¹, 10 mV/s: spike FWHM ≈ 0.015 mV.
    """
    model = _layer(7.0, ks=1e3)
    v = 0.01
    W0 = surface.phase_hysteresis_V(model)
    span = W0 / 2 + 0.4
    wave = Waveform("CV", -span, span, v, n_cycles=2)
    leg = 2 * span / v
    res = surface.simulate(model, AREA, wave, points_per_volt=1000)
    assert "spike" in res.metadata["phase_spike"]
    for k in range(4):
        sel = (res.time >= k * leg - 1e-9) & (res.time <= (k + 1) * leg + 1e-9)
        q = np.trapezoid(res.current[sel], res.time[sel])
        assert abs(q) == pytest.approx(QFG, rel=1e-6)
    n1 = np.flatnonzero(res.time <= 2 * leg + 1e-9)
    n2 = np.flatnonzero(res.time >= 2 * leg - 1e-9)
    ip = np.max(np.abs(res.current))
    assert np.max(np.abs(res.current[n2[: n1.size]] - res.current[n1[: n2.size]])) < 1e-6 * ip
    # sampled current on a grid that resolves the spike: locate it on the averaged
    # current (2 µV steps over ±1 mV of the coarse peak), then sample geometrically about it
    one = Waveform("CV", -span, span, v)
    for k, sign in ((0, 1), (1, -1)):
        sweep = (res.time >= k * leg) & (res.time <= (k + 1) * leg)
        rough = res.potential[sweep][np.argmax(sign * res.current[sweep])]
        lo, hi = (-span, span) if sign > 0 else (span, -span)
        near = k * leg + _jump_grid(lo, hi, v, [rough], 1e-3, 2e-6)
        avg = _core(model, one, near)
        jump = lo + sign * v * (near[np.argmax(sign * avg)] - k * leg)
        # geometric about the jump: the current rises as a 1/distance tail into the fold
        offsets = np.geomspace(1e-10, 0.5, 6000)
        E = np.concatenate([jump - offsets, jump + offsets, np.arange(-span, span, 1e-3)])
        E = np.unique(np.clip(E, -span, span))
        times = k * leg + np.sort(np.abs(E - lo) / v)
        i = _core(model, one, times, average=False)
        assert abs(np.trapezoid(i, times)) == pytest.approx(1.0, rel=1e-4)


# ------------------------------------------------------------------ 6. tie to g < 2
@pytest.mark.slow
@pytest.mark.parametrize("ks, alpha", [(1.0, 0.1), (1.0, 0.5), (1e5, 0.1), (1e5, 0.5)], ids=str)
def test_phase_path_forced_at_the_limit_equals_the_deviation_path(ks, alpha):
    """g = 1.99: the phase law on the core (sampled) = _kinetic_layer to 1e-6 of i_p, two
    cycles."""
    model = _layer(1.99, ks=ks, alpha=alpha)
    span = 0.6 if ks == 1.0 else 0.3
    wave = Waveform("CV", -span, span, 0.1, n_cycles=2)
    times = np.linspace(0, surface.duration(wave), 1601)
    dev = surface._kinetic_layer(model, wave, times, average=False)
    pop = _core(model, wave, times, average=False)
    assert np.max(np.abs(pop - dev)) < 1e-6 * np.max(np.abs(dev))


@pytest.mark.parametrize("chi", [1e-12, 1e-6, 0.3, 0.5, 1 - 1e-6, 1 - 1e-12])
@pytest.mark.parametrize("E", [-0.3, 0.0, 0.1, 2.5, -2.5, 6.0], ids=lambda e: f"E{e}")
def test_population_rhs_and_jacobian_against_finite_differences(chi, E):
    """The phase block's rate = the plain difference of the fluxes (Laviron–Roullier eq. 3,
    written out); its sparse Jacobian = central differences of its own rates (the block
    replaced the old path's _phase_rates).

    E = -2.5 V puts the reduction exponent above EXP_CAP = 60, +6 V the oxidation one
    (α = 0.7: (1 - α)·f·2.5 ≈ 29 stays below), the rest are below it.
    The block's own rate cap (layers.RATE_CAP_T) is lifted to EXP_CAP here.
    """
    model = _from_set(SETS[2], ks=10.0)
    wave = Waveform("LSV", -3.0, 6.5, 0.1)
    blk = layers.SurfaceLayerBlock(model, AREA, wave)
    blk.law.cap[:] = surface.EXP_CAP
    if blk._small is not None:
        blk._small = [(*row[:7], surface.EXP_CAP) for row in blk._small]
    z = np.array([chi, 1 - chi])
    d = solution.dense_terms(blk, 0.0, E, np.zeros(0), z)
    a = model.couples[0].alpha
    arg = f * E
    a_ox = (1 - a) * arg - 2 * model.lam * chi - 2 * model.mu * (1 - chi)
    a_red = -a * arg - 2 * model.beta * (1 - chi) - 2 * model.gamma * chi
    top = max(a_ox, a_red)
    pref = 10.0 * math.exp(min(top, surface.EXP_CAP))
    plain = pref * (math.exp(a_red - top) * (1 - chi) - math.exp(a_ox - top) * chi)
    assert d.dz[0] == pytest.approx(plain, rel=1e-9, abs=1e-300)
    h = 1e-6  # the rates are analytic in z, also across 0 and 1
    for k in range(2):
        e = np.zeros(2)
        e[k] = h
        up = solution.dense_terms(blk, 0.0, E, np.zeros(0), z + e).dz
        dn = solution.dense_terms(blk, 0.0, E, np.zeros(0), z - e).dz
        fd = (up - dn) / (2 * h)
        # abs: an entry under 1e-9 of the largest is rounding in the differences (above
        # EXP_CAP the exponents' common prefactor stops following E, not z)
        scale = np.max(np.abs(d.dz_dz))
        assert d.dz_dz[:, k] == pytest.approx(fd, rel=1e-5, abs=1e-9 * scale)
    # outside [0, 1] (a Radau trial state) the rates stay finite
    for bad in (np.array([-1e-9, 1 + 1e-9]), np.array([1 + 1e-9, -1e-9])):
        assert np.all(np.isfinite(solution.dense_terms(blk, 0.0, E, np.zeros(0), bad).dz))


def _population_reference_past_2(model, wave, times):
    """Per-FΓ current from the plain population ODE, branch-aware start, no surface.py.

    Every root of u - g·tanh(u/2) = c is found by a sign scan; before an anodic sweep the
    most reduced one (the reactant-rich branch), before a cathodic one the most oxidised.
    """
    al = model.couples[0].alpha
    ks = model.couples[0].ks_s
    lam, mu, beta, gam, g = model.lam, model.mu, model.beta, model.gamma, model.g
    c0 = f * (wave.E_start - model.couples[0].E0) - (mu - beta) - (lam - gam)
    u = np.linspace(c0 - g - 1, c0 + g + 1, 200001)
    h = u - g * np.tanh(u / 2) - c0
    idx = np.flatnonzero(np.sign(h[:-1]) != np.sign(h[1:]))
    roots = [brentq(lambda x: x - g * math.tanh(x / 2) - c0, u[i], u[i + 1]) for i in idx]
    anodic = wave.E_vertex > wave.E_start
    u0 = min(roots) if anodic else max(roots)
    leg = abs(wave.E_vertex - wave.E_start) / wave.scan_rate_V_s
    sgn = math.copysign(wave.scan_rate_V_s, wave.E_vertex - wave.E_start)

    def E_at(t):
        s = t % (2 * leg)
        return wave.E_start + sgn * (s if s < leg else 2 * leg - s)

    def rate(t, x):  # oxidation rate of x_R, Laviron–Roullier eq. (3)
        arg = f * (E_at(t) - model.couples[0].E0)
        ox = (1 - al) * arg - 2 * lam * x - 2 * mu * (1 - x)
        red = -al * arg - 2 * beta * (1 - x) - 2 * gam * x
        return ks * (math.exp(ox) * x - math.exp(red) * (1 - x))

    out, y, t0 = np.zeros(times.size), [1 / (1 + math.exp(u0))], 0.0
    for j in range(2 * wave.n_cycles):
        t1 = (j + 1) * leg
        sol = solve_ivp(
            lambda t, x: [-rate(t, x[0])], (t0, t1), y, method="Radau", rtol=1e-11,
            atol=1e-14, max_step=leg / 4000, dense_output=True,
        )  # fmt: skip
        last = j == 2 * wave.n_cycles - 1
        sel = (times >= t0) & ((times <= t1) if last else (times < t1))
        out[sel] = [rate(t, sol.sol(t)[0]) for t in times[sel]]
        y, t0 = sol.sol(t1), t1
    return out


@pytest.mark.slow
@pytest.mark.parametrize("start", [-0.3, -0.01, 0.3, 0.01], ids=str)
def test_phase_path_matches_independent_population_ode_past_2(start):
    """g = 3 and 7, ks = 10 s⁻¹, 0.1 V/s, two cycles; starts outside and inside the gap."""
    for g in (3.0, 7.0):
        model = _layer(g, ks=10.0)
        wave = Waveform("CV", start, -0.6 if start > 0 else 0.6, 0.1, n_cycles=2)
        times = np.linspace(0, surface.duration(wave), 1201)
        ref = _population_reference_past_2(model, wave, times)
        got = _core(model, wave, times, average=False)
        assert np.max(np.abs(got - ref)) < 1e-5 * np.max(np.abs(ref))


# ----------------------------------------------------------------- 7. continuity at 2
@pytest.mark.slow
def test_currents_are_continuous_through_g_equal_2():
    """g = 2 ± δ against g = 2: the change is O(δ) (10× smaller at δ = 1e-4 than 1e-3)."""
    wave = Waveform("CV", -0.3, 0.3, 0.1)
    times = np.linspace(0, surface.duration(wave), 2401)

    def cv(g):
        return surface.simulate(_layer(g, ks=1e3), AREA, wave, t_eval=times).current

    at2 = cv(2.0)
    ip = np.max(np.abs(at2))
    for sign in (-1, 1):
        big, small = (np.max(np.abs(cv(2 + sign * d) - at2)) / ip for d in (1e-3, 1e-4))
        assert big < 1e-2  # measured 5.4e-3 at δ = 1e-3
        assert big / small == pytest.approx(10, rel=0.2)


@pytest.mark.parametrize("ks", [1.0, 1e5])
def test_returned_current_is_continuous_across_the_path_switch(ks):
    """g = 1.99 (deviation path) against 1.99 + 1e-8 (phase path) on a 10 mV grid.

    The sampled current below the switch once gave a peak of 38.2 against 6.0 F·A·Γ for
    the average above it. Both now average over each output interval, so the two paths agree to the
    solvers' tolerance; no blend.
    """
    wave = Waveform("LSV", -0.3, 0.3, 0.1)
    times = np.linspace(0, surface.duration(wave), 61)
    at = surface.simulate(_layer(1.99, ks=ks), AREA, wave, t_eval=times).current
    above = surface.simulate(_layer(1.99 + 1e-8, ks=ks), AREA, wave, t_eval=times).current
    assert np.max(np.abs(above - at)) < 1e-6 * np.max(np.abs(at))
    assert not hasattr(surface, "_phase_blend")
    # below the switch the coarse-grid current is the average: its charge is the fine one
    fine = np.linspace(0, surface.duration(wave), 6001)
    ref = surface.simulate(_layer(1.99, ks=ks), AREA, wave, t_eval=fine).current
    assert np.trapezoid(at, times) == pytest.approx(np.trapezoid(ref, fine), rel=1e-6)


@pytest.mark.slow
def test_split_at_g_equal_2_vanishes_at_slow_scan():
    """At g = 2 exactly (W₀ = 0) the split shrinks with v and is < 1 mV at m ≈ 4e7."""
    model = _layer(2.0, ks=1e5)
    splits = []
    for v in (0.1, 0.01, 1e-3):
        wave = Waveform("CV", -0.2, 0.2, v)
        res = surface.simulate(model, AREA, wave, points_per_volt=100_000)
        splits.append(_peak_E(res, 1) - _peak_E(res, -1))
    assert splits[0] > splits[1] > splits[2] >= 0
    assert splits[2] < 1e-3


# ---------------------------------------------------------------- 8. step halving
@pytest.mark.slow
def test_step_halving_moves_the_current_by_less_than_1e_5_of_ip(monkeypatch):
    """Twice the steps per width and 10× tighter tolerances: Δi ≤ 1e-5 of i_p away from the
    spike, the jump's potential within 0.01 mV."""
    model = _layer(7.0, ks=1e3)
    v = 0.01
    W0 = surface.phase_hysteresis_V(model)
    span = W0 / 2 + 0.2
    wave = Waveform("CV", -span, span, v)
    e_lo, e_hi = surface.phase_spinodals_V(model)
    ja = e_hi + _fold_delay(model, v, True)
    jc = e_lo - _fold_delay(model, v, False)
    half = surface.duration(wave) / 2
    times = np.unique(
        np.concatenate(
            [
                _jump_grid(-span, span, v, [ja], 0.05e-3, 1e-6),
                half + _jump_grid(span, -span, v, [jc], 0.05e-3, 1e-6),
            ]
        )
    )
    base = surface.simulate(model, AREA, wave, t_eval=times)
    monkeypatch.setattr(surface, "STEPS_PER_WIDTH", 2 * surface.STEPS_PER_WIDTH)
    monkeypatch.setattr(surface, "PHASE_RTOL", surface.PHASE_RTOL / 10)
    monkeypatch.setattr(surface, "PHASE_ATOL", surface.PHASE_ATOL / 10)
    fine = surface.simulate(model, AREA, wave, t_eval=times)
    away = (np.abs(base.potential - ja) > 1e-3) & (np.abs(base.potential - jc) > 1e-3)
    ip = np.max(np.abs(base.current[away]))
    assert np.max(np.abs(fine.current[away] - base.current[away])) < 1e-5 * ip
    for sign in (1, -1):
        assert _peak_E(fine, sign) == pytest.approx(_peak_E(base, sign), abs=1e-5)


# ------------------------------------------------------------------- 9. refusals
@pytest.mark.parametrize(
    "model, match",
    [
        (SurfaceModel(lam=1.5, beta=1.5), "needs finite kinetics"),
        (SurfaceModel(lam=0.9975, beta=0.9975), "too close to the phase transition"),
        (_layer(10.5), "beyond the accepted range"),
        (
            replace(_layer(7.0), couples=(SurfaceCouple(ks_s=10.0, lambda_eV=1.0),)),
            "not combined with Frumkin",
        ),
    ],
    ids=["reversible", "reversible-1.995", "cap", "Marcus"],
)
def test_what_the_phase_path_does_not_define_is_refused(model, match):
    """Refused with a reason, before any integration (R_u > 0 is accepted: section 10)."""
    with pytest.raises(ValueError, match=match):
        model.validate()


def test_cap_and_g_equal_2_are_accepted():
    """g = 10 (G_PHASE_MAX), g = 2 exactly and g = 1.99 validate, and g = 2 runs."""
    _layer(10.0).validate()
    _layer(1.99).validate()
    res = surface.simulate(_layer(2.0, ks=1e3), AREA, Waveform("LSV", -0.3, 0.3, 0.1))
    assert np.all(np.isfinite(res.current))
    assert np.trapezoid(res.current, res.time) == pytest.approx(QFG, rel=1e-6)


def test_repeated_output_times_get_one_current():
    """A repeated time gets the value of the grid without the repeat."""
    model = _layer(3.0, ks=10.0)
    wave = Waveform("LSV", -0.3, 0.3, 0.1)
    plain = surface.simulate(model, AREA, wave, t_eval=np.array([2.5, 3.0, 3.5])).current
    twice = surface.simulate(model, AREA, wave, t_eval=np.array([2.5, 3.0, 3.0, 3.5])).current
    assert twice[1] == twice[2] == plain[1]
    assert twice[[0, 3]] == pytest.approx(plain[[0, 2]], rel=1e-12)


@pytest.mark.parametrize("g", [1.995, 2.0, 3.0])
def test_a_single_output_time_gets_the_sampled_current_and_says_so(g):
    """One distinct time ([3], [3, 3]): sampled value, and the metadata says it."""
    model = _layer(g, ks=10.0)
    wave = Waveform("LSV", -0.3, 0.3, 0.1)
    ref = _core(model, wave, np.array([3.0]), average=False)[0]
    for times in ([3.0], [3.0, 3.0]):
        res = surface.simulate(model, AREA, wave, t_eval=np.array(times))
        assert np.all(res.current == pytest.approx(ref * QFG, rel=1e-12))
        assert res.metadata["surface_current"].startswith("one output time")


@pytest.mark.parametrize("ks", [10.0, math.inf], ids=["kinetic", "reversible"])
def test_a_single_output_time_below_the_limit_gets_the_sampled_current_too(ks):
    """The deviation and reversible paths follow the same single-time rule."""
    model = _layer(1.5, ks=ks)
    wave = Waveform("LSV", -0.3, 0.3, 0.1)
    layer = surface._reversible_layer if math.isinf(ks) else surface._kinetic_layer
    ref = layer(model, wave, np.array([3.0]), average=False)[0]
    for times in ([3.0], [3.0, 3.0]):
        res = surface.simulate(model, AREA, wave, t_eval=np.array(times))
        assert np.all(res.current == pytest.approx(ref * QFG, rel=1e-12))
        assert res.metadata["surface_current"].startswith("one output time")
    many = surface.simulate(model, AREA, wave, t_eval=np.array([2.0, 3.0]))
    assert "surface_current" not in many.metadata


def test_a_start_exactly_at_the_centre_is_accepted():
    """E_start = E_c with rounding in c (E0' = 0.5, β = 4, λ = 3): the start is accepted."""
    model = _layer(ks=1e3, coeffs=(4.0, 0.0, 3.0, 0.0), E0=0.5)
    e_c = surface._phase_centre_V(model)
    for sign in (1, -1):
        res = surface.simulate(model, AREA, Waveform("LSV", e_c, e_c + sign * 0.3, 0.1))
        assert np.all(np.isfinite(res.current))


@pytest.mark.parametrize("anodic", [True, False], ids=["anodic", "cathodic"])
def test_start_inside_the_window_runs_on_the_reactant_side_only(anodic):
    """Inside the gap the start is accepted only on the reactant side of E_c."""
    model = _layer(7.0, ks=1e3)
    sign = 1 if anodic else -1
    e_c = _centre(model)
    reactant = Waveform("LSV", e_c - sign * 0.02, e_c + sign * 0.3, 0.1)  # inside the gap
    res = surface.simulate(model, AREA, reactant, points_per_volt=500)
    assert np.all(np.isfinite(res.current))
    assert abs(np.trapezoid(res.current, res.time)) == pytest.approx(QFG, rel=1e-3)
    product = Waveform("LSV", e_c + sign * 0.02, e_c + sign * 0.3, 0.1)
    with pytest.raises(ValueError, match="product side"):
        surface.simulate(model, AREA, product)
    on_centre = Waveform("LSV", e_c, e_c + sign * 0.3, 0.1)
    chi = surface._phase_start(model, on_centre.E_start, anodic)
    assert (chi > 0.99) if anodic else (chi < 0.01)


def test_initial_state_is_continuous_as_the_window_edge_crosses_the_start():
    """g moves E_s- across a fixed E_start below E_c: χ(start) has no jump."""
    E_start = -0.05

    def g_edge():  # E_s-(g) = E_start: φ_s(g)/f = 0.05 V
        return brentq(lambda g: surface._phase_spinodal_c(g) / f - 0.05, 2.5, 9.0, xtol=1e-14)

    g0 = g_edge()
    chis = [surface._phase_start(_layer(g0 + d), E_start, True) for d in (-1e-7, 0.0, 1e-7)]
    assert max(chis) - min(chis) < 1e-5
    assert min(chis) > 0.5  # the reduced branch on both sides of the edge


def test_metadata_names_the_regime_and_the_averaged_current():
    """describe(): phase-transition regime, its assumptions and Scholz 2005 cited."""
    card = surface.describe(_layer(7.0, ks=1e3))
    assert card["regime"].startswith("phase transition (mean field")
    text = " ".join(card["assumptions"])
    assert "metastable branches" in text and "average over each output interval" in text
    assert "1.99 < νGθ_T ≤ 10" in text and "νGθ_T ≤ 1.99 (one phase" not in text
    assert "scholz2005" in card["cite"]
    critical = surface.describe(_layer(2.0, ks=1e3))
    text = " ".join(critical["assumptions"])
    assert critical["regime"].startswith("kinetic layer at the critical point")
    assert "metastable" not in text and "1.99 < νGθ_T ≤ 2" in text
    below = surface.describe(_layer(1.5, ks=1e3))
    assert below["regime"].startswith("kinetic layer")
    assert "average over each output interval" in " ".join(below["assumptions"])
    # the averaged current is an assumption of every surface layer, Langmuir too
    langmuir = surface.describe(_layer(0.0, ks=1e3, coeffs=(0.0, 0.0, 0.0, 0.0)))
    assert "average over each output interval" in " ".join(langmuir["assumptions"])
    assert "phase transition (mean field" not in below["regime"]


def test_cap_runs_with_the_charge_conserved():
    """g = 10, ks = 1e5 s⁻¹: finite current, W₀ = 311 mV, Q = nFAΓ."""
    model = _layer(10.0, ks=1e5)
    span = surface.phase_hysteresis_V(model) / 2 + 0.3
    wave = Waveform("LSV", -span, span, 0.1)
    res = surface.simulate(model, AREA, wave, points_per_volt=1000)
    assert np.all(np.isfinite(res.current))
    assert np.trapezoid(res.current, res.time) == pytest.approx(QFG, rel=1e-6)


# ------------------------------------------------------------------------- 10. fit
def _kinetic_sweeps(truth, span, rates=(0.02, 0.1, 0.5)):
    """Noise-free CVs of the truth at three scan rates, 2 mV between points."""
    out = []
    for v in rates:
        wave = Waveform("CV", E_start=-span, E_vertex=span, scan_rate_V_s=v)
        sim = surface.simulate(truth, AREA, wave, points_per_volt=500)
        out.append(fit.Sweep(f"{v}", sim.potential, sim.current, wave, sim.time))
    return out


@pytest.mark.slow
@pytest.mark.parametrize("g_start", [2.5, 1.5], ids=["from-2.5", "from-1.5-crosses-2"])
def test_fit_recovers_g_past_2(g_start):
    """Synthetic g = 3, ks = 10 s⁻¹, three scan rates: νGθ_T recovered (λ fitted, β fixed).

    Not g = 5 at ks = 1e3 s⁻¹ from g = 3: past g ≈ 3 the peaks are jumps a
    few mV wide that sit tens of mV apart, so the least-squares objective is flat (or
    rises) until they overlap (measured, sum of squares over the three sweeps: g = 3 →
    17.9, 4 → 16.9, 4.5 → 15.7, 5 → 0). That is a start-value question, not the
    engine's; this test checks that a fit runs across g = 2 without a jump in the objective
    (branch-aware start, interval-averaged current).
    """
    truth = _layer(3.0, ks=10.0)
    sweeps = _kinetic_sweeps(truth, 0.5)
    start = replace(truth, lam=g_start - truth.beta)
    out = fit.fit_sweeps(
        sweeps,
        start,
        Electrode(geometry="planar", area_mm2=AREA * 1e6),
        ["S.lambda"],
        workers=1,
        time_limit_s=600,
    )
    assert out.values["S.lambda"] + truth.beta == pytest.approx(3.0, abs=1e-4)


# ------------------------------------------- one current definition for every g
def _bin_average_of_sampled(model, wave, times, sub=200):
    """Average of the sampled current over each output interval, by Simpson's rule.

    Independent of _interval_average: the same bins (midpoints between neighbours, the
    first and last times closing the ends), integrated from the sampled current of the
    layer's own path on `sub` points per bin.
    """
    mid = 0.5 * (times[1:] + times[:-1])
    lo, hi = np.concatenate([times[:1], mid]), np.concatenate([mid, times[-1:]])
    grid = np.linspace(lo, hi, sub + 1, axis=1)  # (bins, sub + 1)
    if math.isinf(model.couples[0].ks_s):
        i = surface._reversible_layer(model, wave, grid.ravel(), average=False)
    elif model.g > surface.G_LIMIT:
        i = _core(model, wave, grid.ravel(), average=False)
    else:
        i = surface._kinetic_layer(model, wave, grid.ravel(), average=False)
    i = i.reshape(grid.shape)
    return simpson(i, x=grid, axis=1) / (hi - lo)


@pytest.mark.parametrize(
    "g, ks",
    [(-1.0, 10.0), (1.0, math.inf), (1.5, 1.0), (1.9, 1e5), (1.99, 10.0)],
    ids=["repulsive", "reversible", "slow", "fast-1.9", "limit"],
)
def test_frumkin_current_is_the_interval_average_for_every_g(g, ks):
    """Below 1.99 too the returned current is the interval average.

    Against Simpson's rule (200 panels per bin) on the sampled current, 10 mV two-cycle
    grid (vertices inside bins), to 1e-6 of i_p; and Σ current × bin over the two cycles
    is -n·(χ_end - χ_0) = 0 (per cycle is not checkable: a bin straddles the boundary).
    """
    model = _layer(g, ks=ks)
    wave = Waveform("CV", -0.4, 0.4, 0.1, n_cycles=2)
    times = np.linspace(0, surface.duration(wave), 321)
    got = surface.simulate(model, AREA, wave, t_eval=times).current / QFG
    ref = _bin_average_of_sampled(model, wave, times)
    assert np.max(np.abs(got - ref)) < 1e-6 * np.max(np.abs(ref))
    # Σ current × bin = -n·(χ_end - χ_0): the layer is back at its start at the end
    bins = np.diff(np.concatenate([times[:1], 0.5 * (times[1:] + times[:-1]), times[-1:]]))
    assert abs(np.sum(got * bins)) < 1e-9


def test_reversible_frumkin_average_is_the_closed_form_difference():
    """Reversible layer: the average is n·Δx_O/Δt of the isotherm (Laviron 1974), exactly."""
    model = _layer(1.5, ks=math.inf)
    wave = Waveform("LSV", -0.2, 0.2, 0.1)
    times = np.array([0.0, 0.5, 1.7, 2.0, 2.05, 4.0])
    got = surface.simulate(model, AREA, wave, t_eval=times).current / QFG
    edges = np.array([0.0, 0.25, 1.1, 1.85, 2.025, 3.025, 4.0])

    def x_o(E):  # x_O from u + 2(μ - β)x_O + 2(λ - γ)x_R = f(E - E0'), by brentq
        def h(u):
            xo = 1 / (1 + math.exp(-u))
            return u - 2 * model.beta * xo + 2 * model.lam * (1 - xo) - f * E

        u = brentq(h, f * E - 10, f * E + 10, xtol=1e-14)
        return 1 / (1 + math.exp(-u))

    xs = np.array([x_o(-0.2 + 0.1 * t) for t in edges])
    assert got == pytest.approx(np.diff(xs) / np.diff(edges), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("ks", [math.inf, 1e3], ids=["reversible", "kinetic"])
def test_frumkin_behind_r_u_averages_its_faradaic_current(ks):
    """R_u > 0: faradaic part averaged, charging sampled; small R_u joins R_u = 0.

    On a 10 mV grid the g = 1.8 peak (~4 mV wide reversible) is not resolved: its sampled
    current differs from the interval average by several % of i_p, so a sampled current
    behind R_u would leave the R_u = 0 curve (now averaged) by that much.
    """
    model = _layer(1.8, ks=ks)
    wave = Waveform("CV", -0.3, 0.3, 0.1)
    times = np.linspace(0, surface.duration(wave), 121)
    plain = surface.simulate(model, AREA, wave, t_eval=times, Cdl_F=0.0).current
    behind = replace(model, Ru_ohm=0.05)
    assert not surface.ohmic_negligible(behind, AREA, wave, 0.0)
    got = surface.simulate(behind, AREA, wave, t_eval=times, Cdl_F=0.0).current
    ip = np.max(np.abs(plain))
    assert np.max(np.abs(got - plain)) < 2e-3 * ip
    sampled = surface._reversible_layer if math.isinf(ks) else surface._kinetic_layer
    old = sampled(model, wave, times, average=False) * QFG
    assert np.max(np.abs(old - plain)) > 0.03 * ip  # the grid does not resolve the peak


@pytest.mark.parametrize("ks", [math.inf, 10.0, 1e3], ids=["reversible", "kinetic", "phase"])
@pytest.mark.parametrize("gap", [0.0, 1e-12, 1e-9], ids=["ulp", "1e-12", "1e-9"])
def test_tiny_output_intervals_give_the_instantaneous_current(ks, gap):
    """Two times an ulp apart gave NaN, 1e-12 s apart 23 % off.

    Bins under AVERAGE_MIN_BIN_V of sweep are widened to it: the current is the sampled
    one to 1e-4, or 1e-6 of nfv where it is small (rounding of χ over the 10 pV floor is
    ~5e-7 of nfv).
    """
    model = _layer(1.5 if ks != 1e3 else 3.0, ks=ks)
    wave = Waveform("LSV", -0.3, 0.3, 0.1)
    t0 = 3.0 if ks != 1e3 else 2.0
    times = np.array([t0, np.nextafter(t0, np.inf) if gap == 0 else t0 + gap])
    got = surface.simulate(model, AREA, wave, t_eval=times).current / QFG
    if math.isinf(ks):
        ref = surface._reversible_layer(model, wave, times, average=False)
    elif ks == 1e3:
        ref = _core(model, wave, times, average=False)
    else:
        ref = surface._kinetic_layer(model, wave, times, average=False)
    assert np.all(np.isfinite(got))
    assert got == pytest.approx(ref, rel=1e-4, abs=1e-6 * f * 0.1)


@pytest.mark.parametrize("ks", [math.inf, 1e3], ids=["reversible", "kinetic"])
def test_frumkin_behind_r_u_keeps_the_charging_current_sampled(ks):
    """With C_dl > 0 the R_u path returns ī_F + C_dl·dE_eff/dt.

    R_u·C_dl = 1e-7 s, far below a 10 mV bin, so away from the start and the vertex
    (where the RC current is still turning) it equals the R_u = 0 curve, averaged faradaic
    plus C_dl·v sampled; omitting or averaging the charging part would not (C_dl·v is a
    third of i_p).
    """
    model = _layer(1.8, ks=ks)
    wave = Waveform("CV", -0.3, 0.3, 0.1)
    times = np.linspace(0, surface.duration(wave), 121)
    cdl = 2e-6
    plain = surface.simulate(model, AREA, wave, t_eval=times, Cdl_F=cdl).current
    behind = replace(model, Ru_ohm=0.05)
    assert not surface.ohmic_negligible(behind, AREA, wave, cdl)
    got = surface.simulate(behind, AREA, wave, t_eval=times, Cdl_F=cdl).current
    keep = np.ones(times.size, bool)
    keep[[0, 60]] = False  # programme start and vertex
    ip = np.max(np.abs(plain))
    assert cdl * 0.1 > 0.2 * ip
    assert np.max(np.abs(got - plain)[keep]) < 2e-3 * ip
    # At the vertex the charging current is still the incoming +C_dl·v (u is continuous),
    # where R_u = 0 samples the outgoing -C_dl·v and an average over the bin would give
    # ~0 (the check above alone passed with the charging current averaged too).
    assert got[60] == pytest.approx(plain[60] + 2 * cdl * 0.1, abs=2e-3 * ip)


def test_a_programme_shorter_than_the_averaging_floor_runs():
    """An LSV shorter than AVERAGE_MIN_BIN_V widened bins outside it."""
    model = _layer(1.5, ks=math.inf)
    wave = Waveform("LSV", 0.0, 0.5 * surface.AVERAGE_MIN_BIN_V, 0.1)
    times = np.linspace(0, surface.duration(wave), 3)
    got = surface.simulate(model, AREA, wave, t_eval=times).current / QFG
    ref = surface._reversible_layer(model, wave, times, average=False)
    assert got == pytest.approx(ref, rel=1e-6)


# --------------------------------------------- 10. the phase law on the core
STAIR = Acquisition("staircase", "sampled", step_V=0.005)


def test_phase_layers_run_on_the_core_and_path_3_is_gone():
    """Every layer past G_LIMIT (critical and g > 2) goes to layers.simulate; the old path
    and its RHS are gone, the block's step pieces are _phase_step_pieces'."""
    assert not hasattr(surface, "_phase_layer") and not hasattr(surface, "_phase_rates")
    wave = Waveform("LSV", -0.3, 0.3, 0.1)
    for g in (1.995, 3.0):
        res = surface.simulate(_layer(g, ks=10.0), AREA, wave, points_per_volt=200)
        assert res.metadata["surface_path"] == surface.CORE_PATH_NOTE
    model = _layer(7.0, ks=1e3)
    blk = layers.SurfaceLayerBlock(model, AREA, wave)
    times, steps = blk.breakpoints(0.0, 6.0, -0.3, 0.1)
    pieces = surface._phase_step_pieces(model, 0.0, 6.0, -0.3, 0.1)
    assert set(p[0] for p in pieces[1:]) <= set(times)  # stiffness cuts may add times
    assert steps.min() == pytest.approx(min(p[2] for p in pieces), rel=1e-12)
    assert blk.rtol() == surface.PHASE_RTOL
    assert np.all(blk.atol() == surface.PHASE_ATOL)


@pytest.mark.parametrize("anodic", [True, False], ids=["anodic", "cathodic"])
def test_the_core_start_follows_rule_d3_on_the_first_move(anodic):
    """Branch choice on the core: the branch is the one the programme's first move leaves from, a
    sweep's or a step's (a CA whose first leg is a hold at E_start, then a jump)."""
    from echemlab import programme as pg

    model = _layer(7.0, ks=1e3)
    e_c = _centre(model)
    sign = 1 if anodic else -1
    start = e_c - sign * 0.02  # inside the gap, on the reactant side
    sweep = Waveform("LSV", start, start + sign * 0.3, 0.1)
    chi = surface._phase_start(model, start, anodic)
    assert layers.SurfaceLayerBlock(model, AREA, sweep).initial(start, None)[0] == chi
    step = pg.Programme(legs=((0.0, 1.0, start, 0.0), (1.0, 2.0, start + sign * 0.3, 0.0)),
                        E_start=start)  # fmt: skip
    assert layers.SurfaceLayerBlock(model, AREA, step).initial(start, None)[0] == chi
    wrong = pg.Programme(legs=((0.0, 1.0, e_c + sign * 0.02, 0.0),
                               (1.0, 2.0, e_c + sign * 0.3, 0.0)),
                         E_start=e_c + sign * 0.02)  # fmt: skip
    with pytest.raises(ValueError, match="product side"):
        layers.SurfaceLayerBlock(model, AREA, wrong).initial(wrong.E_start, None)


@pytest.mark.slow
def test_closed_form_at_the_limit_equals_the_phase_law_there():
    """Continuity across the routing boundary at G_LIMIT ≈ 1.99 (not g = 2
    itself): just past G_LIMIT, at m ≈ 4e9, the phase law's peak is Laviron 1974 eqs. (15),
    (18), (19) at tolerances Ψ_p 1e-3 and E_p 0.1 mV (the width to 2 µV, ten grid
    spacings, because the usual 0.2 mV width tolerance exceeds the width itself), and the
    reversible closed form at G_LIMIT itself (the reversible path)
    within 2e-3 of its peak on the same grid (the kinetic lag on flanks 48 µV wide).
    Measured: Ψ_p 4.7e-6 off, width 48.0 µV against 48.3 µV, currents 1.3e-3 apart."""
    g = surface.G_LIMIT + 1e-9
    v = 1e-3
    model = _layer(g, ks=1e7)
    assert surface._on_phase_path(model)
    wave = Waveform("LSV", -0.1, 0.1, v)
    E = np.concatenate([np.arange(-0.1, 0.1, 1e-3), np.arange(-2e-4, 2e-4, 2e-7), [0.1]])
    times = (np.unique(E) + 0.1) / v
    res = surface.simulate(model, AREA, wave, t_eval=times)
    ip = np.max(res.current)
    psi = ip / (FARADAY * f * AREA * GAMMA * 1e4 * v)  # i_p/(n²F²AΓv/RT)
    assert psi == pytest.approx(1 / (4 - 2 * g), rel=1e-3)
    above = np.flatnonzero(res.current >= ip / 2)
    b = math.sqrt(2 - g) / math.sqrt(4 - g)
    width = 2 / f * abs(math.log((1 + b) / (1 - b)) - g * b)
    assert res.potential[above[-1]] - res.potential[above[0]] == pytest.approx(width, abs=2e-6)
    assert res.potential[np.argmax(res.current)] == pytest.approx(0.0, abs=1e-4)
    rev = replace(_layer(surface.G_LIMIT), couples=(SurfaceCouple(ks_s=math.inf),))
    closed = surface.simulate(rev, AREA, wave, t_eval=times).current
    assert np.max(np.abs(res.current - closed)) < 2e-3 * np.max(closed)


def _kirchhoff_reference(model, wave, times, Cdl):
    """Sampled current of the population law behind R_u, written out (no surface.py rates):
    C_dl > 0, states (χ, E_eff), C_dl·dE_eff/dt = (E - E_eff)/R_u - i_F; C_dl = 0, E_eff
    from (E - E_eff)/R_u = i_F by bracketing at each RHS call. Start by the branch rule
    (_phase_start, tested on its own above), legs from _segments."""
    c = model.couples[0]
    Q = FARADAY * AREA * model.Gamma_mol_cm2 * 1e4
    Ru = model.Ru_ohm

    def d_chi(E, chi):  # Laviron–Roullier eq. (3), χ = x_R
        arg = f * (E - c.E0)
        a_ox = (1 - c.alpha) * arg - 2 * model.lam * chi - 2 * model.mu * (1 - chi)
        a_red = -c.alpha * arg - 2 * model.beta * (1 - chi) - 2 * model.gamma * chi
        return c.ks_s * (math.exp(a_red) * (1 - chi) - math.exp(a_ox) * chi)

    def e_eff(E, chi):
        chi = min(max(chi, 0.0), 1.0)  # a Radau trial state
        return brentq(lambda x: (E - x) / Ru + Q * d_chi(x, chi), E - 5, E + 5, xtol=1e-15)

    segs = surface._segments(wave)
    chi0 = surface._phase_start(model, wave.E_start, segs[0][3] > 0)
    y = np.array([chi0, wave.E_start]) if Cdl > 0 else np.array([chi0])
    out = np.full(times.shape, np.nan)
    for t0, t1, e0, slope in segs:

        def rhs(t, y):
            E = e0 + slope * (t - t0)
            if Cdl > 0:
                d = d_chi(y[1], y[0])
                return [d, ((E - y[1]) / Ru + Q * d) / Cdl]
            return [d_chi(e_eff(E, y[0]), y[0])]

        sol = solve_ivp(rhs, (t0, t1), y, method="Radau", rtol=1e-12, atol=1e-14,
                        max_step=(t1 - t0) / 4000, dense_output=True)  # fmt: skip
        sel = (times >= t0) & (times <= t1)
        E = e0 + slope * (times[sel] - t0)
        ys = sol.sol(times[sel])
        eff = ys[1] if Cdl > 0 else np.array([e_eff(e, x) for e, x in zip(E, ys[0])])
        out[sel] = (E - eff) / Ru
        y = sol.y[:, -1]
    return out


@pytest.mark.slow
@pytest.mark.parametrize(
    "g, ks, Ru, Cdl",
    [(4.0, 1e3, 100.0, 1e-7), (3.0, 1e3, 300.0, 0.0), (2.5, 10.0, 1e3, 0.0)],
    ids=["g4-cdl", "g3-cdl0", "g2.5-slow-cdl0"],
)
def test_phase_law_behind_ru_matches_an_independent_kirchhoff_ode(g, ks, Ru, Cdl):
    """Behind R_u, with and without C_dl, the core's sampled current is the
    written-out population ODE's to 1e-5 of i_p (measured ≤ 1.5e-7)."""
    model = replace(_layer(g, ks=ks), Ru_ohm=Ru)
    span = surface.phase_hysteresis_V(model) / 2 + 0.4
    wave = Waveform("CV", -span, span, 0.1)
    times = np.linspace(0, surface.duration(wave), int(1000 * wave.travel_V) + 1)
    got = layers.simulate(model, AREA, wave, t_eval=times, Cdl_F=Cdl, average=False).current
    ref = _kirchhoff_reference(model, wave, times, Cdl)
    assert np.max(np.abs(got - ref)) < 1e-5 * np.max(np.abs(ref))
    res = surface.simulate(model, AREA, wave, t_eval=times, Cdl_F=Cdl)
    assert res.metadata["surface_path"] == surface.CORE_PATH_NOTE
    assert "R_u" in res.metadata["regime"]


def test_phase_law_behind_ru_at_strong_feedback_runs():
    """C_dl = 0 at K = R_u·k_s·C_ads ≈ 9e3 (past DEVIATION_MAX_K_CDL0, where a layer with an
    old path is held): the phase law has none, runs on the core, conserves the charge, and
    halving the step limits moves the current by < 1e-5 of i_p."""
    model = replace(_layer(4.0, ks=1e4), Ru_ohm=1e4, Gamma_mol_cm2=1e-9)
    area = 1e-5
    span = surface.phase_hysteresis_V(model) / 2 + 0.4
    wave = Waveform("LSV", -span, span, 0.1)
    assert layers.feedback_K(layers.SurfaceLayerBlock(model, area, wave)) > 5e3
    times = np.linspace(0, surface.duration(wave), 801)
    res = surface.simulate(model, area, wave, t_eval=times)
    assert res.metadata["surface_path"] == surface.CORE_PATH_NOTE
    q = FARADAY * area * 1e-9 * 1e4
    assert np.trapezoid(res.current, res.time) == pytest.approx(q, rel=1e-4)
    ip = np.max(np.abs(res.current))
    old = surface.STEPS_PER_WIDTH
    try:
        surface.STEPS_PER_WIDTH = 2 * old
        fine = surface.simulate(model, area, wave, t_eval=times)
    finally:
        surface.STEPS_PER_WIDTH = old
    assert np.max(np.abs(fine.current - res.current)) < 1e-5 * ip


def test_phase_law_with_a_cpe_behind_ru_runs_on_the_core():
    """Behind R_u the phase law (g 3, and at the critical
    point g 1.995 past G_LIMIT) runs on the core with the CPE's ladder as a series element
    on the Kirchhoff row (no old path to compare with). Checked
    by limits and convergence: α = 1 − 1e-6 is C_dl = Q within 2e-5 of i_p, the run equals
    the same call at Numerics.refined() (rtol ÷ 100) within 1e-5 (the bound of the R_u comparison
    above); α = 1 is C_dl = Q exactly and Q = 0 nothing. At R_u = 0 it runs (core + Q·ψ_α)."""
    wave = Waveform("LSV", -0.3, 0.3, 0.1)
    model = _layer(3.0, ks=10.0)
    times = np.linspace(0.0, surface.duration(wave), 121)
    for g in (3.0, 1.995):  # the phase path starts at G_LIMIT
        behind = replace(_layer(g, ks=10.0), Ru_ohm=100.0)
        run = surface.simulate(behind, AREA, wave, t_eval=times, cpe=(1e-7, 0.8))
        assert run.metadata["surface_path"] == surface.CORE_PATH_NOTE
        assert np.all(np.isfinite(run.current))
        ip = np.max(np.abs(run.current))
        near = surface.simulate(behind, AREA, wave, t_eval=times, cpe=(1e-7, 1 - 1e-6))
        cdl = surface.simulate(behind, AREA, wave, t_eval=times, Cdl_F=1e-7)
        assert np.max(np.abs(near.current - cdl.current)) < 2e-5 * ip, g
        lad = surface.cpe_ladder(1e-7, 0.8, surface.duration(wave), times[1] - times[0])
        tight = layers.simulate(behind, AREA, wave, t_eval=times, numerics=Numerics().refined(),
                                series=CPELadderElement(lad))  # fmt: skip
        assert np.max(np.abs(tight.current - run.current)) < 1e-5 * ip, g
    # ... and α = 1 (the capacitor C_dl = Q) or Q = 0 (nothing) behind R_u still run
    behind = replace(model, Ru_ohm=100.0)
    times = np.linspace(0.0, surface.duration(wave), 121)
    as_c = surface.simulate(behind, AREA, wave, t_eval=times, cpe=(1e-7, 1.0)).current
    cdl = surface.simulate(behind, AREA, wave, t_eval=times, Cdl_F=1e-7).current
    np.testing.assert_array_equal(as_c, cdl)
    none = surface.simulate(behind, AREA, wave, t_eval=times, cpe=(0.0, 0.8)).current
    np.testing.assert_array_equal(none, surface.simulate(behind, AREA, wave, t_eval=times).current)
    # at R_u = 0: the core's faradaic current plus Q·ψ_α, not the CPE ignored
    res = surface.simulate(model, AREA, wave, t_eval=times, cpe=(1e-7, 0.8))
    plain = surface.simulate(model, AREA, wave, t_eval=times).current
    column = 1e-7 * surface._cpe_column(wave, times, 0.8)
    assert np.max(np.abs(column)) > 0.01 * np.max(np.abs(plain))
    np.testing.assert_allclose(res.current, plain + column, rtol=1e-12, atol=1e-20)


@pytest.mark.parametrize(
    "technique", [pytest.param("staircase", marks=pytest.mark.slow), "CA"]
)  # the staircase takes ~8 s with the near-critical cases
def test_g_above_2_on_constant_legs_runs_flagged(technique):
    """A g > 2 layer runs a staircase CV and a CA on the core,
    flagged in the result's metadata; a ramp and g ≤ 2 are not flagged. The CA's step
    across the window converts the whole layer (chronocoulometry: q = FAΓ)."""
    model = _layer(3.0, ks=10.0)
    assert surface.programme_refusal(model) is None
    W0 = surface.phase_hysteresis_V(model)
    span = round((W0 / 2 + 0.3) / 0.005) * 0.005  # whole staircase steps
    if technique == "CA":
        wave = Waveform("CA", E_start=-span, E_step=span, duration_s=5.0, observation="charge")
    else:
        wave = Waveform("CV", -span, span, 0.1, acquisition=STAIR)
    res = surface.simulate(model, AREA, wave)
    assert res.metadata["phase_constant_legs"] == surface.PHASE_CONSTANT_LEG_FLAG
    assert "not validated" in res.metadata["phase_constant_legs"]
    assert np.all(np.isfinite(res.current))
    if technique == "CA":
        assert res.charge[-1] == pytest.approx(QFG, rel=1e-6)
    # g 1.995 and 2.0 run on the phase path (past G_LIMIT) without a jump: not flagged
    # (1.5 alone would not catch a flag keyed on the path)
    for g in (1.5, 1.995, 2.0):
        below = surface.simulate(_layer(g, ks=10.0), AREA, wave)
        assert "phase_constant_legs" not in below.metadata, g
    ramp = surface.simulate(model, AREA, Waveform("CV", -span, span, 0.1), points_per_volt=200)
    assert "phase_constant_legs" not in ramp.metadata


def test_fit_on_a_staircase_carries_the_constant_leg_flag():
    """D-1 in the CLI output and the manifest: fit warnings (batch rows and fit records)
    name the staircase files of a g > 2 fit; a ramp file is not named."""
    model = _layer(3.0, ks=10.0)

    class Sw:
        def __init__(self, name, wave):
            self.name, self.wave = name, wave

    stair = Waveform("CV", -0.3, 0.3, 0.1, acquisition=STAIR)
    ramp = Waveform("CV", -0.3, 0.3, 0.1)
    out = fit.phase_constant_leg_warnings(model, [Sw("a.csv", stair), Sw("b.csv", ramp)])
    assert out == [f"a.csv: {surface.PHASE_CONSTANT_LEG_FLAG}"]
    assert fit.phase_constant_leg_warnings(model, [Sw("b.csv", ramp)]) == []
    for g in (1.5, 1.995, 2.0):
        assert fit.phase_constant_leg_warnings(_layer(g, ks=10.0), [Sw("a.csv", stair)]) == []


@pytest.mark.slow  # ~5 s
def test_a_fit_on_a_staircase_returns_the_constant_leg_warning():
    """The warning reaches FitOutcome.warnings, which the batch CLI's
    row (batch.py, "warnings") and the app's fit manifest (fit_cv.py,
    "identifiability_warnings") serialise as they are, through a real fit
    (a staircase of the truth, started there)."""
    truth = _layer(3.0, ks=10.0)
    W0 = surface.phase_hysteresis_V(truth)
    span = round((W0 / 2 + 0.2) / 0.005) * 0.005
    wave = Waveform("CV", -span, span, 0.1, acquisition=STAIR)
    sim = surface.simulate(truth, AREA, wave)
    sweeps = [fit.Sweep("stair.csv", sim.potential, sim.current, wave, sim.time)]
    out = fit.fit_sweeps(sweeps, truth, Electrode(geometry="planar", area_mm2=AREA * 1e6),
                         ["S.lambda"], workers=1, time_limit_s=300)  # fmt: skip
    assert f"stair.csv: {surface.PHASE_CONSTANT_LEG_FLAG}" in out.warnings


def test_a_phase_layer_never_takes_the_negligible_ru_shortcut():
    """peak_scale_V is the broad Langmuir scale past G_LIMIT, so
    g 3, k_s 1e6 s⁻¹, v 1e-5 V/s, R_u 1 kΩ passed the shortcut's bound (15 nV) while the
    jump's iR is volts. Both shortcuts (C_dl and CPE) now refuse the phase law."""
    model = replace(_layer(3.0, ks=1e6), Ru_ohm=1000.0)
    wave = Waveform("LSV", -0.3, 0.3, 1e-5)
    w_s = surface.peak_scale_V(model)
    assert surface.ohmic_bound(model, AREA, wave, 0.0) <= surface.OHMIC_NEGLIGIBLE * w_s
    assert not surface.ohmic_negligible(model, AREA, wave, 0.0)
    times = np.linspace(0.0, surface.duration(wave), 11)
    assert not surface._cpe_negligible(model, AREA, wave, times, 1e-12, 0.8)


def test_the_spike_note_is_judged_without_the_charging_current():
    """Behind R_u a C_dl·dE_eff/dt background above half the
    spike's height hid the unresolved-spike note (C_dl 1e-4 F: C_dl·v = 1e-5 A against a
    spike of ~8e-7 A on a 10 mV grid). The note judges the faradaic part."""
    model = replace(_layer(3.0, ks=1e3), Ru_ohm=1.0)
    span = surface.phase_hysteresis_V(model) / 2 + 0.2
    wave = Waveform("LSV", -span, span, 0.1)
    res = surface.simulate(model, AREA, wave, Cdl_F=1e-4, points_per_volt=100)
    assert res.metadata["surface_path"] == surface.CORE_PATH_NOTE
    assert "phase_spike" in res.metadata
    assert surface._phase_spike_note(wave, res.time, res.current / QFG) == {}  # the old judge
