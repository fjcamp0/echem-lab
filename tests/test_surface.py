"""Surface-confined layers and finite films against their closed-form results.

Sources (page renders read): Laviron 1979 (diffusionless layer, any
reversibility), Laviron 1974 (reversible peak with Frumkin interactions), Aoki, Tokuda &
Matsuda 1983 (finite diffusion space, exact integral eqs. 13-14). DOIs in
surface.SURFACE_CITATIONS.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from echemlab import fit, solution, surface
from echemlab.params import Electrode, Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

T = 298.15
f = FARADAY / (GAS_CONSTANT * T)
AREA = 1e-6  # m², 1 mm²
GAMMA = 1e-10  # mol cm⁻², about a monolayer of a small molecule
V = 0.1
WAVE = Waveform("CV", E_start=-0.5, E_vertex=0.5, scan_rate_V_s=V)


def _sampled(model, wave, times, cdl=0.0):
    """Current (A) at each output time, as simulate routes it but not interval-averaged.

    simulate returns the faradaic current averaged over each output interval
    for every layer; the checks against independent references of the *sampled* current
    (population ODEs, convolutions, Kirchhoff ODEs) ask for it here, and
    tests/test_surface_average.py checks that the average is the bin integral of it.
    """
    fag = FARADAY * AREA * model.Gamma_mol_cm2 * surface.MOL_CM2_TO_MOL_M2
    if model.tau_film_s is not None or (model.square is not None and model.Ru_ohm == 0):
        # the one-coefficient films and the kinetic square at R_u = 0 run on the core only
        # (their old integrators were retired): the core's own sampled current
        from echemlab import films, layers

        times = np.asarray(times, float)
        ts, back = np.unique(times, return_inverse=True)
        mod = films if model.tau_film_s is not None else layers
        res = mod.simulate(model, AREA, wave, t_eval=ts, Cdl_F=cdl if model.Ru_ohm > 0 else 0.0,
                           average=False)  # fmt: skip
        current = res.current[back.ravel()]
        return current if model.Ru_ohm > 0 else current + cdl * surface._sweep_rate(wave, times)
    if model.Ru_ohm > 0:
        assert not surface.ohmic_negligible(model, AREA, wave, cdl)
        r, c = model.Ru_ohm * fag, cdl / fag
        return fag * surface._ohmic_layer(model, wave, times, r, c, average=False)
    per_fg = surface._kinetic_layer(model, wave, times, average=False)
    return fag * per_fg + cdl * surface._sweep_rate(wave, times)


def _forward_peak(res):
    """Height, potential and full width at half height of the anodic (first) sweep."""
    n = len(res.time) // 2
    E, i = res.potential[:n], res.current[:n]
    k = int(np.argmax(i))
    above = np.flatnonzero(i >= i[k] / 2)
    return i[k], E[k], E[above[-1]] - E[above[0]]


def _reversible_height(n=1):
    """Laviron 1979 eq. (6) at the peak of a Langmuirian layer: n²F²vAΓ/4RT."""
    return n**2 * FARADAY**2 * V * AREA * GAMMA * 1e4 / (4 * GAS_CONSTANT * T)


@pytest.mark.parametrize("n", [1, 2])
def test_reversible_layer_peak(n):
    """Height n²F²vAΓ/4RT, peak at E0', width 90.6/n mV."""
    model = SurfaceModel(couples=(SurfaceCouple(n=n),), Gamma_mol_cm2=GAMMA)
    ip, Ep, width = _forward_peak(surface.simulate(model, AREA, WAVE, points_per_volt=20000))
    assert ip == pytest.approx(_reversible_height(n), rel=1e-4)
    assert Ep == pytest.approx(0.0, abs=1e-4)
    assert width * 1e3 == pytest.approx(90.6 / n, abs=0.3)


@pytest.mark.parametrize("g", [-1.0, 1.0, 1.5])
def test_frumkin_peak_height_and_width(g):
    """Laviron 1974 eqs. (15), (18), (19): Ψp = 1/(4 - 2g) and the width formula."""
    model = SurfaceModel(Gamma_mol_cm2=GAMMA, lam=g / 2, beta=g / 2)
    ip, Ep, width = _forward_peak(surface.simulate(model, AREA, WAVE, points_per_volt=20000))
    assert ip / (4 * _reversible_height()) == pytest.approx(1 / (4 - 2 * g), rel=1e-3)
    b = math.sqrt(2 - g) / math.sqrt(4 - g)
    expected = 2 / f * abs(math.log((1 + b) / (1 - b)) - g * b)
    assert width == pytest.approx(expected, abs=2e-4)
    assert Ep == pytest.approx(0.0, abs=1e-4)  # s = 0: no shift


def test_frumkin_shift():
    """Laviron 1974 eq. (16) with b_O = b_R: E_p = E0' + (RT/nF)(a_R - a_O)θ_T.

    In Laviron–Roullier terms the shift is sθ_T = λ - γ + μ - β, here 2·0.5 = 1, so
    the peak moves by RT/F ≈ +25.7 mV.
    """
    model = SurfaceModel(Gamma_mol_cm2=GAMMA, lam=0.5, mu=0.5)
    _, Ep, _ = _forward_peak(surface.simulate(model, AREA, WAVE, points_per_volt=20000))
    assert Ep == pytest.approx(1 / f, abs=1e-4)


@pytest.mark.parametrize("ks", [1e4, 1e5, 1e6])
def test_fast_kinetics_reach_reversible_limit(ks):
    """1/m ≪ 1: the kinetic solver must reproduce the Nernstian peak."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=ks),), Gamma_mol_cm2=GAMMA)
    ip, Ep, _ = _forward_peak(surface.simulate(model, AREA, WAVE))
    assert ip == pytest.approx(_reversible_height(), rel=1e-3)
    assert Ep == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize("alpha", [0.5, 0.3])
def test_irreversible_peak_potential_and_width(alpha):
    """Laviron 1979 eq. (21) and width 62.5/((1 - α)n) mV for the anodic peak, m = 0.01."""
    m = 0.01
    ks = m * f * V  # m = (RT/F)(ks/nv)
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=ks, alpha=alpha),), Gamma_mol_cm2=GAMMA)
    wave = Waveform("CV", E_start=-1.0, E_vertex=1.0, scan_rate_V_s=V)
    _, Ep, width = _forward_peak(surface.simulate(model, AREA, wave, points_per_volt=5000))
    assert Ep == pytest.approx(math.log((1 - alpha) / m) / ((1 - alpha) * f), abs=5e-4)
    assert width * 1e3 == pytest.approx(62.5 / (1 - alpha), abs=1.0)


def test_laviron_ks_from_peak_separation():
    """Eq. (22) recovers ks from ΔEp of a simulated CV with nΔEp > 200 mV."""
    alpha, ks = 0.5, 0.05
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=ks, alpha=alpha),), Gamma_mol_cm2=GAMMA)
    wave = Waveform("CV", E_start=-1.0, E_vertex=1.0, scan_rate_V_s=V)
    res = surface.simulate(model, AREA, wave, points_per_volt=5000)
    n = len(res.time) // 2
    dEp = res.potential[np.argmax(res.current[:n])] - res.potential[n + np.argmin(res.current[n:])]
    assert dEp > 0.2
    log_k = (
        alpha * math.log10(1 - alpha)
        + (1 - alpha) * math.log10(alpha)
        - math.log10(1 / (f * V))
        - alpha * (1 - alpha) * f * dEp / math.log(10)
    )
    assert 10**log_k == pytest.approx(ks, rel=0.02)


@pytest.mark.parametrize(
    "model",
    [
        SurfaceModel(Gamma_mol_cm2=GAMMA, sigma_E0_V=0.04),
        SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),), Gamma_mol_cm2=GAMMA, sigma_E0_V=0.04),
        SurfaceModel(Gamma_mol_cm2=GAMMA, tau_film_s=1.0),
    ],
    ids=["dispersion", "dispersion+kinetics", "film"],
)
def test_charge_of_one_sweep_is_nFAGamma(model):
    """Whatever broadens the peak, the forward sweep passes nFAΓ."""
    wave = Waveform("CV", E_start=-0.6, E_vertex=0.8, scan_rate_V_s=0.01)
    res = surface.simulate(model, AREA, wave, points_per_volt=4000)
    n = len(res.time) // 2
    q = np.trapezoid(res.current[:n], res.time[:n])
    assert q == pytest.approx(FARADAY * AREA * GAMMA * 1e4, rel=2e-3)


def test_dispersion_broadens_but_keeps_peak_potential():
    """σ(E0') = 40 mV (Clark & Bowden's cyt c value): wider, lower, still centred."""
    model = SurfaceModel(Gamma_mol_cm2=GAMMA, sigma_E0_V=0.04)
    ip, Ep, width = _forward_peak(surface.simulate(model, AREA, WAVE, points_per_volt=5000))
    assert width > 0.120 and ip < 0.8 * _reversible_height()
    assert Ep == pytest.approx(0.0, abs=1e-3)


def test_two_step_chain_gives_two_separate_peaks():
    """Mediator-like chain, E0' 0 and 0.35 V: two 90.6 mV peaks, total charge 2FAΓ."""
    model = SurfaceModel(
        couples=(SurfaceCouple(E0=0.0), SurfaceCouple(E0=0.35)), Gamma_mol_cm2=GAMMA
    )
    wave = Waveform("CV", E_start=-0.4, E_vertex=0.8, scan_rate_V_s=V)
    res = surface.simulate(model, AREA, wave, points_per_volt=10000)
    n = len(res.time) // 2
    E, i = res.potential[:n], res.current[:n]
    for e0 in (0.0, 0.35):
        win = np.abs(E - e0) < 0.15
        assert E[win][np.argmax(i[win])] == pytest.approx(e0, abs=1e-3)
        assert i[win].max() == pytest.approx(_reversible_height(), rel=5e-3)
    assert np.trapezoid(i, res.time[:n]) == pytest.approx(2 * FARADAY * AREA * GAMMA * 1e4, 1e-3)


def _theta2(z: float) -> float:
    """Jacobi θ2(0|z) in Aoki's normalisation, eqs. (11)-(12).

    The small-z branch carries a factor 2 on the sum that eq. (11) omits as printed: only
    with it is it the inverse transform, and it then agrees with eq. (12) (at z = 0.5 both
    give 0.5825; the printed form gives 0.690). Results below z = 0.12 are unaffected.
    """
    if z < 0.12:
        k = np.arange(1, 6)
        return (math.pi * z) ** -0.5 * (1 + 2 * np.sum((-1.0) ** k * np.exp(-(k**2) / z)))
    k = np.arange(1, 30)
    return 2 * float(np.sum(np.exp(-((k - 0.5) ** 2) * math.pi**2 * z)))


def _aoki_exact(w: float, zeta: float) -> float:
    """Aoki 1983 eq. (14), f(w, ζ), by quadrature with z = s² to remove the z^-½ pole."""
    from scipy.integrate import quad

    def g(x):
        e = math.exp(-abs(x))
        return e / (1 + e) ** 2

    val = quad(lambda s: 2 * s * _theta2(s * s) * g(w * s * s - zeta), 0, np.inf, limit=400)[0]
    return math.sqrt(w) * val


@pytest.mark.parametrize("sqrt_w", [0.3, 1.0, 2.0, 5.0])
def test_film_matches_exact_finite_diffusion(sqrt_w):
    """Whole anodic sweep within 0.1 % of i_p of Aoki's exact solution, eqs. (13)-(14)."""
    w = sqrt_w**2
    tau = w / (f * V)
    model = SurfaceModel(Gamma_mol_cm2=GAMMA, tau_film_s=tau)
    wave = Waveform("CV", E_start=-0.4, E_vertex=0.6, scan_rate_V_s=V)
    res = surface.simulate(model, AREA, wave, points_per_volt=1000)
    n = len(res.time) // 2
    idx = np.arange(0, n, 20)
    # i = nF c* (D v nF/RT)^½ f(w, ζ), with c* = Γ/d and D = d²/τ
    scale = FARADAY * AREA * GAMMA * 1e4 * math.sqrt(f * V / tau)
    exact = np.array([_aoki_exact(w, f * res.potential[k]) for k in idx]) * scale
    assert np.max(np.abs(res.current[idx] - exact)) < 1e-3 * exact.max()


@pytest.mark.parametrize("sqrt_w", [0.3, 1.0, 2.0, 3.0, 10.0])
def test_film_peak_current_matches_aoki_approximation(sqrt_w):
    """Eq. (18): i_p/nF = 0.446 (c*D/d) w^½ tanh(0.56 w^½ + 0.05 w).

    The paper states < 0.5 % error; against its own exact eq. (14) it is +1.8 % at
    w^½ ≈ 0.4 and -0.9 % at w^½ ≈ 2 (computed with _aoki_exact), so the
    tolerance follows the measured error, not the stated one. w^½ = 2 was unsampled before.

    Eq. (19) for E_p is not used: as printed (w^0.46) it disagrees with the paper's own
    Fig. 3, text and exact solution; it agrees with all three if w^0.46 is read as
    (w^½)^0.46, so it looks like a misprint.
    """
    w = sqrt_w**2
    tau = w / (f * V)
    model = SurfaceModel(Gamma_mol_cm2=GAMMA, tau_film_s=tau)
    ip, _, _ = _forward_peak(
        surface.simulate(model, AREA, Waveform("CV", -0.4, 0.6, V), points_per_volt=10000)
    )
    approx = (
        0.446 * FARADAY * AREA * (GAMMA * 1e4 / tau) * sqrt_w * math.tanh(0.56 * sqrt_w + 0.05 * w)
    )
    assert ip == pytest.approx(approx, rel=0.02 if sqrt_w < 0.5 else 0.011)


def test_film_limits():
    """w → 0: surface wave (n²F²vAΓ/4RT); w → ∞: Randles–Ševčík with c* = Γ/d."""
    thin = SurfaceModel(Gamma_mol_cm2=GAMMA, tau_film_s=1e-4 / (f * V))
    ip_thin, _, _ = _forward_peak(surface.simulate(thin, AREA, WAVE, points_per_volt=5000))
    assert ip_thin == pytest.approx(_reversible_height(), rel=2e-3)
    w = 400.0
    tau = w / (f * V)
    thick = SurfaceModel(Gamma_mol_cm2=GAMMA, tau_film_s=tau)
    ip, Ep, _ = _forward_peak(surface.simulate(thick, AREA, WAVE, points_per_volt=5000))
    # 0.4463 nF A c* (nFvD/RT)^½ with c* = Γ/d, D = d²/τ → 0.4463 F A Γ (f v/τ)^½
    assert ip == pytest.approx(0.4463 * FARADAY * AREA * GAMMA * 1e4 * math.sqrt(f * V / tau), 3e-3)
    assert Ep * 1e3 == pytest.approx(28.5, abs=1.0)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"lam": 1.2, "beta": 1.0}, "phase transition"),
        ({"couples": (SurfaceCouple(), SurfaceCouple(E0=0.3)), "beta": 0.2}, "single couple"),
        ({"lam": 0.2, "sigma_E0_V": 0.03}, "cannot be combined"),
        ({"tau_film_s": 1.0, "sigma_E0_V": 0.02}, "no interactions or dispersion"),
        ({"Gamma_mol_cm2": 0.0}, "Gamma"),
    ],
)
def test_undefined_combinations_are_rejected(kwargs, message):
    """The model refuses inputs it does not define instead of returning numbers."""
    with pytest.raises(ValueError, match=message):
        surface.simulate(SurfaceModel(**kwargs), AREA, WAVE)


def test_waveform_matches_soft_potato_duration():
    """surface.duration and the programme fit.py trims to must agree (Soft Potato's
    technique object while it was an engine here, solution.programme_duration since)."""
    from echemlab import solution

    for wave in (WAVE, Waveform("CV", 0.2, -0.3, 0.05, n_cycles=3), Waveform("LSV", 0, 0.4, 0.2)):
        assert surface.duration(wave) == pytest.approx(solution.programme_duration(wave))


@pytest.mark.slow
def test_global_fit_recovers_layer_parameters():
    """Scan-rate series of a quasi-reversible layer + C_dl: Γ, E0', ks, α within 2 %."""
    truth = SurfaceModel(
        couples=(SurfaceCouple(E0=0.12, ks_s=3.0, alpha=0.45),), Gamma_mol_cm2=2e-10
    )
    electrode = Electrode(geometry="planar", area_mm2=AREA * 1e6)
    rng = np.random.default_rng(1)
    sweeps = []
    for v in (0.02, 0.1, 0.5, 2.0):
        wave = Waveform("CV", E_start=-0.5, E_vertex=0.7, scan_rate_V_s=v)
        sim = surface.simulate(truth, AREA, wave, points_per_volt=500)
        i = sim.current + 2e-6 * np.gradient(sim.potential, sim.time)  # 2 µF double layer
        i += 0.003 * np.abs(i).max() * rng.standard_normal(i.size)
        sweeps.append(fit.Sweep(f"{v} V/s", sim.potential, i, wave, sim.time))
    guess = replace(
        truth,
        couples=(SurfaceCouple(E0=0.08, ks_s=10.0, alpha=0.5),),
        Gamma_mol_cm2=1.4e-10,
    )
    keys = ["S.Gamma", "ET1.E0", "ET1.ks", "ET1.alpha", "Cdl_uF"]
    out = fit.fit_sweeps(sweeps, guess, electrode, keys, workers=1)
    assert out.success
    assert out.values["S.Gamma"] == pytest.approx(2e-10, rel=0.02)
    assert out.values["ET1.E0"] == pytest.approx(0.12, abs=2e-3)
    assert out.values["ET1.ks"] == pytest.approx(3.0, rel=0.02)
    assert out.values["ET1.alpha"] == pytest.approx(0.45, abs=0.01)
    assert all(s.cdl_uF == pytest.approx(2.0, rel=0.05) for s in out.sweeps)


@pytest.mark.slow
def test_global_fit_recovers_film_tau():
    """Film across the thin-layer → diffusion transition: Γ and τ = d²/D_ct within 2 %."""
    tau = 0.2  # s; w^½ from ~0.9 at 0.02 V/s to ~6 at 1 V/s
    truth = SurfaceModel(Gamma_mol_cm2=5e-9, tau_film_s=tau)
    electrode = Electrode(geometry="planar", area_mm2=AREA * 1e6)
    sweeps = []
    for v in (0.02, 0.1, 1.0):
        wave = Waveform("CV", E_start=-0.4, E_vertex=0.6, scan_rate_V_s=v)
        sim = surface.simulate(truth, AREA, wave, points_per_volt=500)
        sweeps.append(fit.Sweep(f"{v} V/s", sim.potential, sim.current, wave, sim.time))
    guess = replace(truth, Gamma_mol_cm2=3e-9, tau_film_s=0.05)
    out = fit.fit_sweeps(sweeps, guess, electrode, ["S.Gamma", "S.tau_film"], workers=1)
    assert out.values["S.Gamma"] == pytest.approx(5e-9, rel=0.02)
    assert out.values["S.tau_film"] == pytest.approx(tau, rel=0.02)


# ---------------------------------------------- regressions
def test_mixed_reversible_and_kinetic_chain_is_rejected():
    """One finite and one infinite ks used to reach the solver and crash on inf·0."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=1.0), SurfaceCouple(E0=0.3)))
    with pytest.raises(ValueError, match="mixed reversible"):
        surface.simulate(model, AREA, WAVE)


@pytest.mark.parametrize("bad", [{"n": 1.5}, {"ks_s": -math.inf}, {"E0": math.nan}])
def test_invalid_couple_values_are_rejected(bad):
    """Non-integer n, -inf ks and NaN E0 are refused, not simulated."""
    with pytest.raises(ValueError):
        surface.simulate(SurfaceModel(couples=(SurfaceCouple(**bad),)), AREA, WAVE)


def test_t_eval_outside_programme_is_rejected():
    """Times past the programme used to give NaN potential and zero current."""
    with pytest.raises(ValueError, match="inside the programme"):
        surface.simulate(SurfaceModel(), AREA, WAVE, t_eval=np.array([0.0, 1e3]))


@pytest.mark.parametrize("sigma", [0.04, 0.15])
def test_dispersion_matches_independent_convolution(sigma):
    """Reversible Langmuir peak ⊛ Gaussian(σ), by adaptive quadrature, at the bound."""
    from scipy.integrate import quad

    model = SurfaceModel(Gamma_mol_cm2=GAMMA, sigma_E0_V=sigma)
    res = surface.simulate(model, AREA, WAVE, points_per_volt=400)
    n = len(res.time) // 2

    def psi(E):
        def integrand(d):
            p = 1 / (1 + math.exp(-f * (E - d)))
            return p * (1 - p) * math.exp(-0.5 * (d / sigma) ** 2)

        val = quad(integrand, -8 * sigma, 8 * sigma, points=[E], limit=200)[0]
        return val / (sigma * math.sqrt(2 * math.pi))

    idx = np.arange(0, n, 10)
    exact = np.array([psi(res.potential[k]) for k in idx]) * 4 * _reversible_height()
    assert np.max(np.abs(res.current[idx] - exact)) < 2e-3 * exact.max()


def test_vertex_belongs_to_outgoing_leg_and_cycles_repeat():
    """Turning point takes the return sweep rate; cycle 2 of a reversible layer = cycle 1."""
    wave = Waveform("CV", E_start=-0.5, E_vertex=0.5, scan_rate_V_s=V, n_cycles=2)
    leg = 1.0 / V
    t = np.array([0.0, leg, 2 * leg, 4 * leg])
    assert list(surface._sweep_rate(wave, t)) == [V, -V, V, -V]
    res = surface.simulate(SurfaceModel(Gamma_mol_cm2=GAMMA), AREA, wave)
    half = (len(res.time) - 1) // 2  # 2N + 1 points: cycle 1 is [0, N), cycle 2 [N, 2N)
    np.testing.assert_allclose(res.current[:half], res.current[half : 2 * half], atol=1e-12)


def test_fast_kinetics_with_asymmetric_interactions_reach_frumkin_limit():
    """Laviron–Roullier rate law (β, γ, λ, μ all different) → its own Nernst-Frumkin limit.

    Checks the cathodic → anodic conversion of eq. (3) and the coefficient mapping: the
    kinetic path and the reversible path are coded separately.
    """
    coeffs = {"beta": 0.3, "gamma": -0.2, "lam": 0.5, "mu": 0.1}  # g = 0.9, s = 0.5
    rev = SurfaceModel(Gamma_mol_cm2=GAMMA, **coeffs)
    kin = replace(rev, couples=(SurfaceCouple(ks_s=1e5, alpha=0.4),))
    a = surface.simulate(rev, AREA, WAVE)
    b = surface.simulate(kin, AREA, WAVE)
    assert np.max(np.abs(a.current - b.current)) < 2e-3 * a.current.max()
    ip, Ep, _ = _forward_peak(a)
    assert ip / (4 * _reversible_height()) == pytest.approx(1 / (4 - 2 * 0.9), rel=2e-3)
    assert Ep == pytest.approx(0.5 / f, abs=1e-3)  # shift sθ_T·RT/nF


def test_fast_kinetic_chain_matches_reversible_chain():
    """Two-step chain with finite but fast ks reproduces the Nernstian chain, both sweeps."""
    rev = SurfaceModel(couples=(SurfaceCouple(), SurfaceCouple(E0=0.2)), Gamma_mol_cm2=GAMMA)
    kin = replace(rev, couples=(SurfaceCouple(ks_s=1e5), SurfaceCouple(E0=0.2, ks_s=1e5)))
    wave = Waveform("CV", E_start=-0.4, E_vertex=0.6, scan_rate_V_s=V)
    a, b = surface.simulate(rev, AREA, wave), surface.simulate(kin, AREA, wave)
    assert np.max(np.abs(a.current - b.current)) < 2e-3 * a.current.max()


def test_param_keys_follow_the_regime():
    """Only keys that act are offered: no ks for reversible, no tau for a layer."""
    assert SurfaceModel().param_keys() == [
        "S.Gamma",
        "S.sigma_E0",
        "ET1.E0",
        "S.beta",
        "S.gamma",
        "S.lambda",
        "S.mu",
    ]
    film = SurfaceModel(tau_film_s=1.0, couples=(SurfaceCouple(), SurfaceCouple(E0=0.3)))
    assert film.param_keys() == ["S.Gamma", "ET1.E0", "ET2.E0", "S.tau_film"]
    kin = SurfaceModel(couples=(SurfaceCouple(ks_s=1.0),), sigma_E0_V=0.02)
    assert kin.param_keys() == ["S.Gamma", "S.sigma_E0", "ET1.E0", "ET1.ks", "ET1.alpha"]


# ------------------------------------------------ identifiability of the fit
def _reversible_sweeps(truth, noise, seed, rates=(0.05, 0.5)):
    """Noisy reversible-layer CVs (analytic simulator, so fits are fast)."""
    rng = np.random.default_rng(seed)
    sweeps = []
    for v in rates:
        wave = Waveform("CV", E_start=-0.4, E_vertex=0.4, scan_rate_V_s=v)
        sim = surface.simulate(truth, AREA, wave, points_per_volt=400)
        i = sim.current + noise * np.abs(sim.current).max() * rng.standard_normal(sim.time.size)
        sweeps.append(fit.Sweep(f"{v}", sim.potential, i, wave, sim.time))
    return sweeps


ELECTRODE = Electrode(geometry="planar", area_mm2=AREA * 1e6)


def test_well_determined_fit_has_no_warnings():
    """Γ and E0' of a reversible layer: finite σ, no identifiability warning."""
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.05),), Gamma_mol_cm2=GAMMA)
    out = fit.fit_sweeps(
        _reversible_sweeps(truth, 0.01, 0),
        replace(truth, Gamma_mol_cm2=0.7 * GAMMA, couples=(SurfaceCouple(E0=0.0),)),
        ELECTRODE,
        ["S.Gamma", "ET1.E0"],
        workers=1,
    )
    assert out.warnings == []
    assert all(math.isfinite(e) and e > 0 for e in out.errors.values())
    assert abs(out.correlation["S.Gamma"]["ET1.E0"]) < 0.5


def test_reported_sigma_matches_scatter_of_repeated_fits():
    """σ from the Jacobian ≈ standard deviation of 40 fits to independent noise."""
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.05),), Gamma_mol_cm2=GAMMA)
    start = replace(truth, Gamma_mol_cm2=0.8 * GAMMA, couples=(SurfaceCouple(E0=0.02),))
    est, sig = [], []
    for seed in range(40):
        out = fit.fit_sweeps(
            _reversible_sweeps(truth, 0.02, seed),
            start,
            ELECTRODE,
            ["S.Gamma", "ET1.E0"],
            workers=1,
        )
        est.append([out.values["S.Gamma"], out.values["ET1.E0"]])
        sig.append([out.errors["S.Gamma"], out.errors["ET1.E0"]])
    scatter = np.std(np.array(est), axis=0, ddof=1)
    reported = np.mean(np.array(sig), axis=0)
    # 40 samples: the sample SD itself is uncertain by ~11 %; allow 30 %
    np.testing.assert_allclose(reported, scatter, rtol=0.3)


def test_undetermined_combination_is_named_and_gets_no_sigma():
    """Reversible data fix only νGθ_T and sθ_T: with β, γ, λ free, γ + λ is undetermined.

    g = λ - γ + β and s = λ - γ - β (μ = 0) leave the direction β = 0, γ = λ free.
    """
    truth = SurfaceModel(Gamma_mol_cm2=GAMMA, beta=0.3, lam=0.4)
    out = fit.fit_sweeps(
        _reversible_sweeps(truth, 0.002, 1),
        replace(truth, beta=0.1, lam=0.2, gamma=0.05),
        ELECTRODE,
        ["S.beta", "S.gamma", "S.lambda"],
        workers=1,
    )
    assert any("S.gamma" in w and "S.lambda" in w and "do not determine" in w for w in out.warnings)
    assert math.isnan(out.errors["S.gamma"]) and math.isnan(out.errors["S.lambda"])
    assert math.isfinite(out.errors["S.beta"])
    # the identifiable combinations are still recovered
    g = out.values["S.lambda"] - out.values["S.gamma"] + out.values["S.beta"]
    assert g == pytest.approx(0.7, abs=0.02)


def test_parameter_at_bound_is_flagged():
    """No dispersion in the data: σ(E0') runs to its lower bound and gets no σ."""
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.05),), Gamma_mol_cm2=GAMMA)
    out = fit.fit_sweeps(
        _reversible_sweeps(truth, 0.0, 0),
        replace(truth, sigma_E0_V=0.03),
        ELECTRODE,
        ["S.Gamma", "S.sigma_E0"],
        workers=1,
    )
    assert out.values["S.sigma_E0"] == pytest.approx(0.0, abs=1e-6)
    assert any("S.sigma_E0" in w and "lower bound" in w for w in out.warnings)
    assert math.isnan(out.errors["S.sigma_E0"])


# ------------------------------------------ extreme overpotential, exact Nernst ratio
@pytest.mark.parametrize("alpha", [0.05, 0.5, 0.95])
def test_rate_factors_keep_the_nernst_ratio_at_any_overpotential(alpha):
    """k_ox/k_red = exp(nf(E - E0')) exactly, up to E - E0' = ±7.7 V, with no overflow.

    The former code clipped the two exponentials separately at ±60, so beyond it their
    ratio left Nernst; now only the common prefactor is capped.
    """
    arg = np.linspace(-300.0, 300.0, 121)
    with np.errstate(all="raise"):
        ox, red = surface._rate_factors(arg, alpha)
        ox_i, red_i = surface._rate_factors(arg, alpha, -2.0 * 0.7, 2.0 * 0.4)
    assert np.all(np.isfinite(ox)) and np.all(np.isfinite(red))
    assert np.all(np.maximum(ox, red) <= math.exp(surface.EXP_CAP) * (1 + 1e-12))
    np.testing.assert_allclose(np.log(ox) - np.log(red), arg, rtol=0, atol=1e-9)
    np.testing.assert_allclose(np.log(ox_i) - np.log(red_i), arg - 1.4 - 0.8, atol=1e-9)


@pytest.mark.parametrize("n", [1, 2])
def test_frumkin_equilibrium_is_exact_far_from_e0(n):
    """Logit solves Laviron–Roullier eq. (3) at E - E0' = ±2 V, x_R kept to e^-156."""
    model = SurfaceModel(couples=(SurfaceCouple(n=n),), beta=0.3, gamma=-0.2, lam=0.5, mu=0.1)
    E = np.array([-2.0, -0.05, 0.0, 0.05, 2.0])
    u = surface._frumkin_logit(model, E)
    x = 1 / (1 + np.exp(-u))
    h = u + 2 * (0.1 - 0.3) * x + 2 * (0.5 + 0.2) * (1 - x)
    np.testing.assert_allclose(h, n * f * E, rtol=1e-13, atol=1e-12)
    x_eq = surface._equilibrium(model, E, np.zeros(1))[0][0]
    assert x_eq[0, -1] > 0 and math.log(x_eq[0, -1]) == pytest.approx(-u[-1], rel=1e-12)


@pytest.mark.parametrize("ks", [1e-3, 1e6])
@pytest.mark.parametrize(
    "extra",
    [{}, {"n": 2}, {"alpha": 0.1}, {"inter": True}],
    ids=["n1", "n2", "alpha0.1", "frumkin"],
)
def test_extreme_overpotential_reaches_nernst_with_no_spurious_current(ks, extra):
    """E - E0' from -2 V to +2 V and back: finite current, Nernst at the ends, Q = nFAΓ.

    Held at ±2 V from E0' a site is at its Nernst limit and passes no current; the
    whole-sweep charge is still nFAΓ whether the couple is very slow or very fast.
    """
    n = extra.get("n", 1)
    couple = SurfaceCouple(ks_s=ks, n=n, alpha=extra.get("alpha", 0.5))
    inter = {"beta": 0.3, "gamma": -0.2, "lam": 0.5, "mu": 0.1} if extra.get("inter") else {}
    model = SurfaceModel(couples=(couple,), Gamma_mol_cm2=GAMMA, **inter)
    scale = _reversible_height(n)
    # 1) held far out: a narrow CV window 1.9 → 2.1 V and -2.1 → -1.9 V
    for e1, e2 in ((1.9, 2.1), (-2.1, -1.9)):
        res = surface.simulate(model, AREA, Waveform("CV", e1, e2, V), points_per_volt=500)
        assert np.all(np.isfinite(res.current))
        assert np.max(np.abs(res.current)) < 1e-12 * scale
    # 2) a full sweep through E0'; at 1 mV/s even ks = 1e-3 s⁻¹ (m ≈ 0.03) completes it
    wave = Waveform("CV", -2.0, 2.0, 1e-3 if ks < 1 else V)
    res = surface.simulate(model, AREA, wave, points_per_volt=500)
    half = len(res.time) // 2
    assert np.all(np.isfinite(res.current))
    q = np.trapezoid(res.current[:half], res.time[:half])
    assert q == pytest.approx(n * FARADAY * AREA * GAMMA * 1e4, rel=2e-3)
    assert abs(res.current[0]) < 1e-12 * np.max(np.abs(res.current))


# ------------------------------------------------- step-size convergence
def _halved_step_change(monkeypatch, model, wave, ppv=1000):
    """Max |Δi| / max|i| when every solver step limit is halved."""
    base = surface.simulate(model, AREA, wave, points_per_volt=ppv).current
    monkeypatch.setattr(surface, "STEPS_PER_WIDTH", 2 * surface.STEPS_PER_WIDTH)
    fine = surface.simulate(model, AREA, wave, points_per_volt=ppv).current
    return np.max(np.abs(fine - base)) / np.max(np.abs(fine))


FAST, SLOW = 1e5, 2.0
STEP_TOL = 1e-4  # of the peak current; the closed-form tests above need ~1e-3
CONVERGENCE_CASES = {
    "chain-fast": (
        SurfaceModel(couples=(SurfaceCouple(ks_s=FAST), SurfaceCouple(E0=0.25, ks_s=FAST))),
        Waveform("CV", -0.4, 0.7, V),
    ),
    "chain-slow": (
        SurfaceModel(couples=(SurfaceCouple(ks_s=SLOW), SurfaceCouple(E0=0.25, ks_s=SLOW))),
        Waveform("CV", -0.4, 0.8, V),
    ),
    "dispersion": (
        SurfaceModel(couples=(SurfaceCouple(ks_s=FAST),), sigma_E0_V=0.05),
        Waveform("CV", -0.5, 0.5, V),
    ),
    "n2": (SurfaceModel(couples=(SurfaceCouple(n=2, ks_s=FAST),)), Waveform("CV", -0.4, 0.4, V)),
    "T273": (SurfaceModel(couples=(SurfaceCouple(ks_s=FAST),), T_K=273.15), WAVE),
    "T323": (SurfaceModel(couples=(SurfaceCouple(ks_s=FAST),), T_K=323.15), WAVE),
    "1mV/s": (SurfaceModel(couples=(SurfaceCouple(ks_s=FAST),)), Waveform("CV", -0.4, 0.4, 1e-3)),
    "10V/s": (SurfaceModel(couples=(SurfaceCouple(ks_s=SLOW),)), Waveform("CV", -1.0, 1.0, 10.0)),
    "g1.9": (
        SurfaceModel(couples=(SurfaceCouple(ks_s=FAST),), lam=0.95, beta=0.95),
        Waveform("CV", -0.3, 0.3, V),
    ),
    "g1.9-slow": (
        SurfaceModel(couples=(SurfaceCouple(ks_s=SLOW),), lam=0.95, beta=0.95),
        Waveform("CV", -0.6, 0.6, V),
    ),
    "inverted-dispersion": (
        SurfaceModel(
            couples=(SurfaceCouple(E0=0.1, ks_s=FAST), SurfaceCouple(E0=-0.1, ks_s=FAST)),
            sigma_E0_V=0.03,
        ),
        Waveform("CV", -0.4, 0.4, V),
    ),
    "film-thin-chain": (
        SurfaceModel(couples=(SurfaceCouple(), SurfaceCouple(E0=0.25)), tau_film_s=1e-3),
        Waveform("CV", -0.4, 0.7, V),
    ),
    "film-thick-T323": (SurfaceModel(tau_film_s=10.0, T_K=323.15), WAVE),
}


@pytest.mark.parametrize("name", list(CONVERGENCE_CASES))
def test_halving_the_step_limit_does_not_change_the_current(monkeypatch, name):
    """Step limit = peak_scale_V/STEPS_PER_WIDTH is converged: halving it moves i < 1e-4."""
    model, wave = CONVERGENCE_CASES[name]
    assert _halved_step_change(monkeypatch, model, wave) < STEP_TOL


def test_peak_scale_follows_rt_over_nf_and_frumkin_narrowing():
    """Scale ∝ T/n_max, and → 0 with νGθ_T → 2 as Laviron 1974 eqs. (18)-(19)."""
    base = surface.peak_scale_V(SurfaceModel())
    assert base == pytest.approx(surface.IRREVERSIBLE_WIDTH_RT / f)
    assert surface.peak_scale_V(SurfaceModel(T_K=2 * T)) == pytest.approx(2 * base)
    chain = SurfaceModel(couples=(SurfaceCouple(), SurfaceCouple(n=2, E0=0.3)))
    assert surface.peak_scale_V(chain) == pytest.approx(base / 2)
    assert surface.peak_scale_V(SurfaceModel(lam=-1.0)) == pytest.approx(base)  # repulsion
    narrow = surface.peak_scale_V(SurfaceModel(lam=0.995, beta=0.995))
    assert narrow / base == pytest.approx(surface._frumkin_width(1.99) / surface._frumkin_width(0))
    assert surface._frumkin_width(0.0) * 1e3 / f == pytest.approx(90.6, abs=0.1)


# ----------------------------------------------------------------- process-pool fit
def test_process_pool_fit_equals_serial_fit():
    """workers=2 pickles SurfaceModel/SurfaceCouple to the pool and gives identical fits."""
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.05),), Gamma_mol_cm2=GAMMA, sigma_E0_V=0.02)
    sweeps = _reversible_sweeps(truth, 0.005, 3, rates=(0.05, 0.5))
    start = replace(truth, Gamma_mol_cm2=0.8 * GAMMA, couples=(SurfaceCouple(E0=0.02),))
    keys = ["S.Gamma", "ET1.E0", "S.sigma_E0", "Cdl_uF"]
    serial = fit.fit_sweeps(sweeps, start, ELECTRODE, keys, workers=1)
    pooled = fit.fit_sweeps(sweeps, start, ELECTRODE, keys, workers=2)
    assert serial.success and pooled.n_evaluations == serial.n_evaluations
    assert pooled.values == serial.values and pooled.errors == serial.errors
    assert [s.cdl_uF for s in pooled.sweeps] == [s.cdl_uF for s in serial.sweeps]
    assert pooled.model == serial.model
    assert serial.values["S.sigma_E0"] == pytest.approx(0.02, abs=2e-3)


def test_best_fit_curves_equal_a_direct_simulation():
    """The (cached) best-fit curves are those of the reported parameters.

    Cache reuse itself is checked by test_final_curves_come_from_the_cache.
    """
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.05),), Gamma_mol_cm2=GAMMA)
    sweeps = _reversible_sweeps(truth, 0.005, 4)
    start = replace(truth, Gamma_mol_cm2=0.8 * GAMMA)
    out = fit.fit_sweeps(sweeps, start, ELECTRODE, ["S.Gamma", "ET1.E0"], workers=1)
    best = start.with_value("S.Gamma", out.values["S.Gamma"])
    best = best.with_value("ET1.E0", out.values["ET1.E0"])
    direct = surface.simulate(best, AREA, sweeps[0].wave, t_eval=sweeps[0].time_s).current
    np.testing.assert_allclose(out.sweeps[0].simulated_A, direct, rtol=1e-12, atol=0)


# --------------------------------------------- film: reversal and cycles (items 4b, 4c)
def _triangle(wave: Waveform):
    """E(t) and dE/dt(t) of the CV written out here, independent of surface.py."""
    leg = abs(wave.E_vertex - wave.E_start) / wave.scan_rate_V_s
    sign = math.copysign(wave.scan_rate_V_s, wave.E_vertex - wave.E_start)

    def potential(t):
        s = t % (2 * leg)
        return wave.E_start + sign * (s if s < leg else 2 * leg - s)

    def rate(t):
        return sign if t % (2 * leg) < leg else -sign

    return potential, rate, leg


def _film_by_convolution(model: SurfaceModel, wave: Waveform, times: np.ndarray) -> np.ndarray:
    """Per-FΓ current of a film by Duhamel superposition of the finite-layer step response.

    Aoki 1983 eq. (9) is i/nF = (c*D/d)·s·L[s^-½ tanh s^½]·L[x_O(t)], with
    L⁻¹[s^-½ tanh s^½] = θ2(0|u) (eqs. 11-12), u = t/τ. Using sL[h] = L[h'] + h(0): a film
    that starts at equilibrium with E_start has no h(0) step, so
    i/(FΓ) = (1/τ)∫₀ᵗ θ2((t - s)/τ)·dz_b/ds ds, for any start, any reversal, any cycle.
    With s = t - τσ² the kernel's (t - s)^-½ pole goes: ∫₀^√(t/τ) 2σθ2(σ²)·ż_b dσ.
    z_b = <N> of the Nernst chain, dz_b/dE = f·Var(N).
    """
    from scipy.integrate import quad

    tau = model.tau_film_s
    fT = FARADAY / (GAS_CONSTANT * model.T_K)
    N = np.concatenate([[0], np.cumsum([c.n for c in model.couples])])
    potential, rate, leg = _triangle(wave)

    def zdot(s):
        logs = np.concatenate(
            [[0], np.cumsum([c.n * fT * (potential(s) - c.E0) for c in model.couples])]
        )
        p = np.exp(logs - logs.max())
        p /= p.sum()
        return fT * (p @ N**2 - (p @ N) ** 2) * rate(s)

    out = []
    for t in times:
        top = math.sqrt(t / tau)
        kinks = [math.sqrt((t - tv) / tau) for tv in np.arange(leg, t, leg)]
        val = quad(
            lambda sg: 2 * sg * _theta2(sg * sg) * zdot(t - tau * sg * sg) if sg > 0 else 0.0,
            0.0,
            top,
            points=kinks or None,
            limit=400,
            epsabs=0.0,
            epsrel=1e-9,
        )[0]
        out.append(val)
    return np.array(out)


@pytest.mark.parametrize(
    "sqrt_w, e_start, chain",
    [(0.5, -0.4, False), (2.0, -0.05, False), (5.0, 0.0, False), (2.0, -0.3, True)],
    ids=["thin", "finite-start", "thick-unrelaxed", "chain"],
)
def test_film_reversal_and_second_cycle_match_convolution(sqrt_w, e_start, chain):
    """Both sweeps of two cycles against an independent Duhamel/θ2 convolution.

    A finite start (E_start near E0') and a thick film that has not relaxed by the vertex
    make cycle 2 differ from cycle 1, so this checks that the film state carries across
    the vertices and the cycle boundary, not only the forward sweep of Aoki eqs. (13)-(14).
    """
    tau = sqrt_w**2 / (f * V)
    couples = (SurfaceCouple(), SurfaceCouple(E0=0.2)) if chain else (SurfaceCouple(),)
    model = SurfaceModel(couples=couples, Gamma_mol_cm2=GAMMA, tau_film_s=tau)
    wave = Waveform("CV", e_start, 0.5, V, n_cycles=2)
    times = np.linspace(0, surface.duration(wave), 81)[1:]
    got = _sampled(model, wave, times)
    exact = _film_by_convolution(model, wave, times) * FARADAY * AREA * GAMMA * 1e4
    assert np.max(np.abs(got - exact)) < 5e-4 * np.max(np.abs(exact))  # seen ≤ 2.9e-4


def test_film_charge_is_conserved_over_a_full_cycle():
    """Forward and reverse charges are nFAΓ and -nFAΓ when the film relaxes at both ends."""
    tau = 1.0 / (f * V)  # w = 1, relaxed within the ±0.4 V margins
    model = SurfaceModel(Gamma_mol_cm2=GAMMA, tau_film_s=tau)
    res = surface.simulate(model, AREA, Waveform("CV", -0.5, 0.5, V), points_per_volt=4000)
    half = len(res.time) // 2
    q_f = np.trapezoid(res.current[: half + 1], res.time[: half + 1])
    q_r = np.trapezoid(res.current[half:], res.time[half:])
    q = FARADAY * AREA * GAMMA * 1e4
    assert q_f == pytest.approx(q, rel=1e-4)
    assert q_r == pytest.approx(-q, rel=1e-4)


# ------------------------------------------------ model assumptions in the fit record
def test_fit_outcome_carries_regime_assumptions_and_citations():
    """FitOutcome.model states what the fitted surface model assumed, as data."""
    film = SurfaceModel(Gamma_mol_cm2=5e-9, tau_film_s=0.2)
    sweeps = [
        fit.Sweep("a", s.potential, s.current, w, s.time)
        for w in (Waveform("CV", -0.4, 0.6, 0.1),)
        for s in (surface.simulate(film, AREA, w, points_per_volt=200),)
    ]
    out = fit.fit_sweeps(sweeps, film, ELECTRODE, ["S.Gamma"], workers=1, max_evaluations=5)
    assert out.model["regime"].startswith("finite film")
    text = " ".join(out.model["assumptions"])
    for phrase in ("equal charge-transport D_ct", "Nernstian electrode/film", "uncompensated"):
        assert phrase in text
    assert out.model["cite"] == list(surface.SURFACE_CITATIONS)
    assert out.model["references"] == surface.SURFACE_CITATIONS
    kin = surface.describe(SurfaceModel(couples=(SurfaceCouple(ks_s=1.0),), lam=0.3))
    assert "Butler–Volmer" in " ".join(kin["assumptions"])
    assert "Frumkin" in " ".join(kin["assumptions"])
    assert "Langmuir" in " ".join(surface.describe(SurfaceModel())["assumptions"])
    # routed to the core, the run adds where it ran and the film's form
    meta = surface.simulate(film, AREA, WAVE).metadata
    assert {k: v for k, v in meta.items() if k not in ("surface_path", "film_form")} == (
        surface.describe(film)
    )
    assert meta["surface_path"] == surface.FILM_CORE_PATH_NOTE
    # a Soft Potato model claims nothing it was not given
    assert fit.FitOutcome({}, {}, 0.0, 1.0, 0, True, "").model is None


# ================================================ regressions, part 2
def _population_reference(model: SurfaceModel, wave: Waveform, times: np.ndarray, nodes=None):
    """Per-FΓ current from the plain population ODE, written here without surface.py.

    dx_j/dt from Butler–Volmer rates on the fractions themselves (Laviron 1979 eq. 3),
    Langmuir for any chain, or one couple with the Laviron–Roullier 1980 eq. (3)
    interaction exponents; the current is Σ n_j r_j at the solved state. Only valid where
    ks·exp(|η|)·atol is negligible: moderate ks and windows, tight tolerances. `nodes`
    is an optional (shifts, weights) Gaussian site grid for E0' dispersion.
    """
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    fT = FARADAY / (GAS_CONSTANT * model.T_K)
    shifts, weights = nodes if nodes is not None else (np.zeros(1), np.ones(1))
    n = np.array([c.n for c in model.couples], float)
    e0 = np.array([c.E0 for c in model.couples])
    al = np.array([c.alpha for c in model.couples])
    ks = np.array([c.ks_s for c in model.couples])
    potential, rate, leg = _triangle(wave)
    k, m = len(n), len(shifts)

    lam, mu, beta, gam = model.lam, model.mu, model.beta, model.gamma

    def rate_at(E, x):
        arg = n * fT * (E - e0 - shifts[:, None])
        ox, red = (1 - al) * arg, -al * arg
        if model.has_interactions:  # one couple: x[:, 0] = x_R, x[:, 1] = x_O
            ox = ox - 2 * lam * x[:, :1] - 2 * mu * x[:, 1:]
            red = red - 2 * beta * x[:, 1:] - 2 * gam * x[:, :1]
        return ks * (np.exp(ox) * x[:, :-1] - np.exp(red) * x[:, 1:])

    def rates(t, x):
        return rate_at(potential(t), x)

    def rhs(t, y):
        x = y.reshape(m, k + 1)
        r = rates(t, x)
        dx = np.zeros_like(x)
        dx[:, :-1] -= r
        dx[:, 1:] += r
        return dx.ravel()

    # equilibrium start: populations ∝ exp(Σ n f (E - E0' - shift))
    logs = np.concatenate(
        [np.zeros((m, 1)), np.cumsum(n * fT * (wave.E_start - e0 - shifts[:, None]), 1)], 1
    )
    x0 = np.exp(logs - logs.max(1, keepdims=True))
    x0 /= x0.sum(1, keepdims=True)
    if model.has_interactions:  # Frumkin equilibrium: u + 2(μ-β)x_O + 2(λ-γ)x_R = nf(E-E0')
        target = n[0] * fT * (wave.E_start - e0[0])

        def h(u):
            xo = 1 / (1 + math.exp(-u))
            return u + 2 * (mu - beta) * xo + 2 * (lam - gam) * (1 - xo) - target

        u0 = brentq(h, target - 30, target + 30, xtol=1e-15)
        x0 = np.array([[1 / (1 + math.exp(u0)), 1 / (1 + math.exp(-u0))]])
    out, y, t_start = np.zeros(len(times)), x0.ravel(), 0.0
    n_legs = 2 * wave.n_cycles
    for j in range(n_legs):
        t_end = (j + 1) * leg
        sol = solve_ivp(
            rhs,
            (t_start, t_end),
            y,
            method="Radau",
            rtol=1e-11,
            atol=1e-14,
            max_step=leg / 4000,
            dense_output=True,
        )
        last = j == n_legs - 1
        sel = (times >= t_start) & ((times <= t_end) if last else (times < t_end))
        for i in np.flatnonzero(sel):
            # the leg's own sweep direction, also exactly at its start (outgoing leg)
            tt = times[i]
            out[i] = weights @ (rate_at(potential(tt), sol.sol(tt).reshape(m, k + 1)) @ n)
        y, t_start = sol.sol(t_end), t_end
    return out


@pytest.mark.parametrize("ks", [1.0, 1e6])
def test_kinetic_current_is_zero_at_an_equilibrium_start(ks):
    """Start at E0' at equilibrium: i(0) = 0, then the BV transient.

    The secant derivative over a fixed interval gave 31 % of the reversible peak at t = 0
    for ks = 1e6 s⁻¹, averaging over the ~1/(2ks) relaxation.
    """
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=ks),), Gamma_mol_cm2=GAMMA)
    wave = Waveform("CV", 0.0, 0.4, V)
    tau = 1 / (2 * ks)  # relaxation time at E = E0'
    times = np.array([0.0, min(30 * tau, 0.5), 0.5, 1.0])
    # The current at t = 0 itself: simulate returns the average over the first
    # half-interval [0, t_1/2], which holds the transient and is not 0.
    current = _sampled(model, wave, times)
    peak = _reversible_height()
    assert abs(current[0]) < 1e-9 * peak
    if ks > 1e3:  # after the transient: the reversible value at E0', the peak height
        assert current[1] == pytest.approx(peak, rel=2e-3)


@pytest.mark.parametrize("ks", [1.0, 1e6])
def test_kinetic_current_is_continuous_at_the_vertex(ks):
    """E0' at the vertex: the deviation, hence the current, is continuous there."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=ks),), Gamma_mol_cm2=GAMMA)
    wave = Waveform("CV", -0.4, 0.0, V)
    t_v = 0.4 / V
    eps = 1e-6 / (2 * ks) if ks > 1e3 else 1e-6
    res = surface.simulate(model, AREA, wave, t_eval=np.array([t_v - eps, t_v, t_v + eps]))
    peak = _reversible_height()
    assert res.current[1] == pytest.approx(res.current[0], abs=1e-4 * peak)
    assert res.current[2] == pytest.approx(res.current[1], abs=1e-4 * peak)
    if ks > 1e3:
        assert res.current[1] == pytest.approx(peak, rel=2e-3)


@pytest.mark.parametrize(
    "model, wave",
    [
        (
            SurfaceModel(
                couples=(
                    SurfaceCouple(ks_s=20.0),
                    SurfaceCouple(E0=0.1, n=2, ks_s=5.0, alpha=0.3),
                    SurfaceCouple(E0=0.3, ks_s=50.0),
                )
            ),
            Waveform("CV", -0.3, 0.6, V, n_cycles=2),
        ),
        (
            SurfaceModel(couples=(SurfaceCouple(E0=0.15, ks_s=30.0), SurfaceCouple(E0=-0.15))),
            Waveform("CV", -0.5, 0.5, V),
        ),
        (SurfaceModel(couples=(SurfaceCouple(ks_s=1e3),)), Waveform("CV", 0.0, 0.3, V)),
    ],
    ids=["three-couple-two-cycles", "inverted-chain", "fast-start-at-E0"],
)
@pytest.mark.slow
def test_kinetic_layer_matches_independent_population_ode(model, wave):
    """Whole programme, including starts and vertices, against a plain population ODE."""
    couples = tuple(c if c.ks_s != math.inf else replace(c, ks_s=40.0) for c in model.couples)
    model = replace(model, couples=couples, Gamma_mol_cm2=GAMMA)
    times = np.linspace(0, surface.duration(wave), 401)
    ref = _population_reference(model, wave, times)
    got = _sampled(model, wave, times) / (FARADAY * AREA * GAMMA * 1e4)
    assert np.max(np.abs(got - ref)) < 2e-5 * np.max(np.abs(ref))


@pytest.mark.slow
def test_kinetic_dispersion_matches_independent_population_ode():
    """σ(E0') = 40 mV, ks = 5 s⁻¹, against the population ODE on its own 241-site grid."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),), Gamma_mol_cm2=GAMMA, sigma_E0_V=0.04)
    wave = Waveform("CV", -0.4, 0.4, V)
    times = np.linspace(0, surface.duration(wave), 201)
    shifts = np.linspace(-6 * 0.04, 6 * 0.04, 241)
    w = np.exp(-0.5 * (shifts / 0.04) ** 2)
    ref = _population_reference(model, wave, times, (shifts, w / w.sum()))
    got = _sampled(model, wave, times) / (FARADAY * AREA * GAMMA * 1e4)
    assert np.max(np.abs(got - ref)) < 2e-5 * np.max(np.abs(ref))


def _fd_jacobian(rhs, t, y, args, h=1e-7):
    """Central finite-difference Jacobian of an ODE right-hand side."""
    J = np.zeros((len(y), len(y)))
    for i in range(len(y)):
        dy = np.zeros_like(y)
        dy[i] = h * max(1.0, abs(y[i]))
        J[:, i] = (rhs(t, y + dy, *args) - rhs(t, y - dy, *args)) / (2 * dy[i])
    return J


@pytest.mark.parametrize(
    "E, d_r, alpha",
    [(0.05, 0.1, 0.1), (-0.05, -0.1, 0.1), (2.0, 0.2, 0.1), (-2.0, -0.2, 0.9)],
    ids=["below-cap-ox", "below-cap-red", "above-cap-ox", "above-cap-red"],
)
def test_frumkin_jacobian_matches_finite_differences(E, d_r, alpha):
    """Analytic Laviron–Roullier Jacobian = FD, below and above the prefactor cap.

    Above the cap the analytic value was once +1.37e26 against FD -2.28e26
    (E = 2 V, α = 0.1, ks = 2, λ = 4, γ = 3). The cap is reached by the oxidation
    exponent at +2 V with α = 0.1 and by the reduction exponent at -2 V with α = 0.9.
    """
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=2.0, alpha=alpha),), lam=4.0, gamma=3.0)
    rhs, jac, *_ = surface._kinetic_rhs(model, np.zeros(1))
    y = np.array([d_r])
    args = (E, 0.0, 0.0)  # slope 0: the potential stays at E
    J = np.atleast_2d(jac(0.0, y, *args))
    J_fd = _fd_jacobian(rhs, 0.0, y, args)
    np.testing.assert_allclose(J, J_fd, rtol=1e-5)


def test_frumkin_equilibrium_is_exact_next_to_the_critical_point():
    """g = 1.999999999999, λ = β = g/2, E = E0': u = 0 exactly, slope nf/(2(2 - g)).

    Newton once stopped at u ≈ 9.5e-6 with 2.17 % of the slope.
    """
    g = 1.999999999999
    model = SurfaceModel(lam=g / 2, beta=g / 2)
    u = surface._frumkin_logit(model, np.array([0.0]))[0]
    assert abs(u) < 1e-12
    slope = surface._equilibrium(model, np.array([0.0]), np.zeros(1))[1][0, 1, 0]
    assert slope == pytest.approx(f / (2 * (2 - model.g)), rel=1e-6)
    x_r, x_o, s_point = surface._frumkin_point(model, 0.0)
    assert x_o == pytest.approx(0.5, abs=1e-12)
    assert s_point == pytest.approx(f / (2 * (2 - model.g)), rel=1e-6)


def test_fit_outcome_describes_the_fitted_model_not_the_start():
    """Fit β from 0 to 0.5: the record must say Frumkin, not Langmuir."""
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.05),), Gamma_mol_cm2=GAMMA, beta=0.5)
    sweeps = _reversible_sweeps(truth, 0.0, 0)
    start = replace(truth, beta=0.0)
    out = fit.fit_sweeps(sweeps, start, ELECTRODE, ["S.beta"], workers=1)
    assert out.values["S.beta"] == pytest.approx(0.5, abs=1e-3)
    text = " ".join(out.model["assumptions"])
    assert "Frumkin" in text and "Langmuir isotherm" not in text


def test_final_curves_come_from_the_cache(monkeypatch):
    """Simulation rounds = residual evaluations by the optimiser: no extra final round."""
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.05),), Gamma_mol_cm2=GAMMA)
    sweeps = _reversible_sweeps(truth, 0.005, 4)
    sims, residuals = [], []
    original_sim, original_ls = fit._simulate, fit.least_squares
    monkeypatch.setattr(fit, "_simulate", lambda job: sims.append(1) or original_sim(job))

    def counting_ls(fun, *args, **kwargs):
        return original_ls(lambda x: residuals.append(1) or fun(x), *args, **kwargs)

    monkeypatch.setattr(fit, "least_squares", counting_ls)
    start = replace(truth, Gamma_mol_cm2=0.8 * GAMMA)
    fit.fit_sweeps(sweeps, start, ELECTRODE, ["S.Gamma", "ET1.E0"], workers=1)
    assert len(sims) <= len(residuals) * len(sweeps)


def test_metadata_cite_stays_a_list_of_identifiers():
    """metadata['cite'] keeps its type (ids); the references go under their own key."""
    meta = surface.simulate(SurfaceModel(), AREA, WAVE).metadata
    assert meta["cite"] == list(surface.SURFACE_CITATIONS)
    assert meta["references"] == surface.SURFACE_CITATIONS
    text = " ".join(meta["assumptions"])
    assert "equilibrium at E_start" in text
    film = " ".join(surface.describe(SurfaceModel(tau_film_s=1.0))["assumptions"])
    assert "one-dimensional" in film and "film starts uniform" in film


@pytest.mark.parametrize("couples", [2, 4])
def test_inverted_chain_peak_scale_bounds_its_width(couples):
    """E0' falling along the chain merges the steps: FWHM 90.6/N mV, not 90.6/n_max.

    E0' = (+0.4, -0.4) has FWHM 45.3 mV, below the 62.95 mV once assumed.
    """
    e0s = np.linspace(0.4, -0.4, couples)
    model = SurfaceModel(couples=tuple(SurfaceCouple(E0=float(e)) for e in e0s))
    _, _, width = _forward_peak(
        surface.simulate(model, AREA, Waveform("CV", -0.8, 0.8, V), points_per_volt=40000)
    )
    assert surface.peak_scale_V(model) <= width


def test_inverted_chain_with_dispersion_matches_convolution():
    """10 inverted couples (+1 → -1 V), σ = 50 mV: reversible layer ⊛ Gaussian by quad.

    The site grid spaced by RT/(4 n_max F) once gave 1.2 % here.
    """
    from scipy.integrate import quad

    e0s = np.linspace(1.0, -1.0, 10)
    sigma = 0.05
    model = SurfaceModel(
        couples=tuple(SurfaceCouple(E0=float(e)) for e in e0s),
        Gamma_mol_cm2=GAMMA,
        sigma_E0_V=sigma,
    )
    wave = Waveform("CV", -0.4, 0.4, V)
    res = surface.simulate(model, AREA, wave, points_per_volt=400)
    half = len(res.time) // 2
    N = np.arange(11.0)

    def var_n(E):
        logs = np.concatenate([[0.0], np.cumsum(f * (E - e0s))])
        p = np.exp(logs - logs.max())
        p /= p.sum()
        return p @ N**2 - (p @ N) ** 2

    def current(E):
        val = quad(
            lambda d: var_n(E - d) * math.exp(-0.5 * (d / sigma) ** 2),
            -8 * sigma,
            8 * sigma,
            points=[E],
            limit=400,
        )[0]
        return f * V * val / (sigma * math.sqrt(2 * math.pi))

    idx = np.arange(0, half, 8)
    exact = np.array([current(res.potential[i]) for i in idx]) * FARADAY * AREA * GAMMA * 1e4
    assert np.max(np.abs(res.current[idx] - exact)) < 2e-3 * exact.max()


@pytest.mark.parametrize("old", [False, True], ids=["shipped-core", "old-path"])
@pytest.mark.parametrize("wave", [Waveform("CV", -0.3, 0.3, V), Waveform("LSV", -0.6, 0.6, V)])
def test_near_critical_frumkin_kinetic_sweep_is_bounded_in_steps(monkeypatch, wave, old):
    """g = 1.99 (the accepted limit), ks = 1e5: graded fine steps keep the run short.

    The peak is W(g) = 48 µV wide, so the output is sampled densely across it; the forward
    charge must still be FAΓ, and halving the step limit must not move the current (a
    uniform limit meant 143 000 steps). The LSV over ±0.6 V is a case that once stopped with
    "Required step size…" just below g = 2.

    The cost is bounded by the solver's own counters, not by seconds, so a busy machine
    cannot fail it (5.38 s against a 5 s budget in a loaded full run). Measured: graded,
    1225 steps / 12 646 RHS calls (CV) and 687 / 6960 (LSV); with the narrowed limit applied
    uniformly, ~286 000 steps / ~2.0 million RHS calls for either.
    The bounds sit at least 4× above the graded counts and 57× (steps) and 40× (RHS calls)
    below the uniform ones.
    """
    # Frumkin ships routed to the native core ("shipped-core"), its rows at
    # layers.FRUMKIN_LAYER_RTOL; the core's legs call solution.solve_ivp with t_eval and
    # dense output, so the accepted steps are the dense output's segments. "old-path"
    # (old = True: _on_core bypassed) counts surface.solve_ivp without t_eval: sol.t.
    # Measured on the core: ≤ 992 steps / 15 168 RHS calls per wave at the core's rtol;
    # the bounds are the same at 1e-10.
    if old:
        monkeypatch.setattr(surface, "_on_core", lambda *a: False)
    cost = {"steps": 0, "nfev": 0}

    def counting_solve_ivp(*args, **kwargs):
        """solve_ivp that adds each call's accepted steps and RHS evaluations to `cost`."""
        sol = real_solve_ivp(*args, **kwargs)
        dense = sol.sol if kwargs.get("dense_output") else None
        cost["steps"] += (len(dense.ts) if dense is not None else sol.t.size) - 1
        cost["nfev"] += sol.nfev
        return sol

    g = surface.G_LIMIT
    model = SurfaceModel(
        couples=(SurfaceCouple(ks_s=1e5),), Gamma_mol_cm2=GAMMA, lam=g / 2, beta=g / 2
    )
    assert surface._on_core(model, None, AREA, wave, 0.0) == (not old)
    owner = surface if old else solution
    real_solve_ivp = owner.solve_ivp
    t_c = -wave.E_start / V  # the forward sweep crosses E_c = E0' = 0 here
    core = 2e3 * surface._frumkin_width(g) / f / V  # ±1000 peak widths, in s
    times = np.unique(
        np.concatenate(
            [np.linspace(0, surface.duration(wave), 4001), t_c + np.linspace(-core, core, 8001)]
        )
    )
    with monkeypatch.context() as m:
        m.setattr(owner, "solve_ivp", counting_solve_ivp)
        res = surface.simulate(model, AREA, wave, t_eval=times)
    fwd = times <= 2 * t_c + 1e-12
    q = np.trapezoid(res.current[fwd], times[fwd])
    assert q == pytest.approx(FARADAY * AREA * GAMMA * 1e4, rel=2e-3)
    assert 0 < cost["steps"] < 5000
    assert cost["nfev"] < 50_000
    near = times[np.abs(times - t_c) < core]
    monkeypatch.setattr(surface, "STEPS_PER_WIDTH", 2 * surface.STEPS_PER_WIDTH)
    lsv = Waveform("LSV", wave.E_start, -wave.E_start, V)
    fine = surface.simulate(model, AREA, lsv, t_eval=near).current
    coarse = res.current[np.abs(times - t_c) < core]
    assert np.max(np.abs(fine - coarse)) < STEP_TOL * np.max(np.abs(coarse))


# ================================================ regressions, part 3: g ≤ 1.99
def test_interactions_beyond_the_validated_limit_are_rejected():
    """νGθ_T > 1.99 is refused with a reason; exactly 1.99 is accepted."""
    with pytest.raises(ValueError, match="too close to the phase transition"):
        SurfaceModel(lam=0.9975, beta=0.9975).validate()  # g = 1.995
    SurfaceModel(lam=0.995, beta=0.995).validate()
    g = surface.G_LIMIT
    assert surface._frumkin_width(g) == pytest.approx(0.0018799838595750, rel=1e-12)


def test_frumkin_width_formula_matches_the_simulated_peak_at_the_limit():
    """Laviron 1974 eqs. (18)-(19) at g = 1.99 against the FWHM of the simulated peak."""
    model = SurfaceModel(Gamma_mol_cm2=GAMMA, lam=0.995, beta=0.995)
    W = surface._frumkin_width(model.g) / f  # 48.3 µV
    wave = Waveform("LSV", -20 * W, 20 * W, V)
    res = surface.simulate(model, AREA, wave, points_per_volt=int(4e4 / (40 * W)))
    above = res.potential[res.current >= res.current.max() / 2]
    assert above[-1] - above[0] == pytest.approx(W, rel=2e-3)


@pytest.mark.parametrize("anodic", [True, False], ids=["anodic", "cathodic"])
@pytest.mark.parametrize(
    "ks, alpha, span",
    [(1.0, 0.1, 0.6), (1.0, 0.5, 0.6), (1e5, 0.5, 0.3)],
    ids=["slow-a0.1", "slow-a0.5", "fast"],
)
@pytest.mark.slow
def test_frumkin_at_the_limit_matches_independent_population_ode(ks, alpha, span, anodic):
    """g = 1.99, two cycles, both sweep directions, against the plain population ODE.

    At λ = β = 0.9995, α = 0.1, ks = 1 s⁻¹ the current taken as dz_eq/dt +
    dd/dt was 6.5 % off at E0' (two large terms cancelling); it is now Σ n·R(d) wherever
    the couple is slow on the sweep scale (RATE_FORM_MAX_M). Measured ≤ 7e-7 of i_p.
    simulate returns the interval average for a Frumkin layer; the sampled current
    is checked here (average=False), the average against the reference's own in
    test_surface_phase.py.
    """
    model = SurfaceModel(
        couples=(SurfaceCouple(ks_s=ks, alpha=alpha),), Gamma_mol_cm2=GAMMA, lam=0.995, beta=0.995
    )
    start = -span if anodic else span
    wave = Waveform("CV", start, -start, V, n_cycles=2)
    times = np.linspace(0, surface.duration(wave), 1601)
    ref = _population_reference(model, wave, times)
    got = surface._kinetic_layer(model, wave, times, average=False)
    assert np.max(np.abs(got - ref)) < 1e-5 * np.max(np.abs(ref))


def test_fit_trials_beyond_the_limit_get_the_penalty_and_the_fit_converges(monkeypatch):
    """Independent λ, β bounds let trials pass g = 1.99: they score a penalty, no stall.

    Truth g = 1.98, start g = 1.8; every rejected trial is counted.
    """
    truth = SurfaceModel(
        couples=(SurfaceCouple(E0=0.05),), Gamma_mol_cm2=GAMMA, lam=0.99, beta=0.99
    )
    sweeps = _reversible_sweeps(truth, 0.0, 0)
    rejected = []
    original = surface.simulate

    def counting(model, *args, **kwargs):
        try:
            return original(model, *args, **kwargs)
        except ValueError:
            rejected.append(model.g)
            raise

    monkeypatch.setattr(surface, "simulate", counting)
    start = replace(truth, lam=0.9, beta=0.9)
    out = fit.fit_sweeps(sweeps, start, ELECTRODE, ["S.lambda", "S.beta"], workers=1)
    g = out.values["S.lambda"] + out.values["S.beta"]
    assert g == pytest.approx(1.98, abs=1e-4)
    assert rejected  # the optimiser did try past G_LIMIT; all() alone passes on an empty list
    assert all(r > surface.G_LIMIT for r in rejected)
    # what fit_sweeps turns into the flat penalty residual: a ValueError from validate()
    with pytest.raises(ValueError, match="too close"):
        original(replace(truth, lam=1.0, beta=0.995), AREA, WAVE)


def test_simulation_cache_is_strictly_bounded_in_bytes(monkeypatch):
    """No entry above CACHE_BYTES is kept, and the stored total never exceeds it."""
    cache = fit._SimCache(max_entries=10, max_bytes=100)
    cache.put(b"a", [np.zeros(10)])  # 80 B
    cache.put(b"b", [np.zeros(10)])  # 160 B in total: the oldest goes
    assert list(cache.entries) == [b"b"] and cache.nbytes == 80
    cache.put(b"c", [np.zeros(20)])  # 160 B alone: never stored
    assert list(cache.entries) == [b"b"] and cache.nbytes == 80
    # in a fit: a byte budget below one entry means the final curves are re-simulated
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.05),), Gamma_mol_cm2=GAMMA)
    sweeps = _reversible_sweeps(truth, 0.005, 4)
    sims, residuals = [], []
    original_sim, original_ls = fit._simulate, fit.least_squares
    monkeypatch.setattr(fit, "_simulate", lambda job: sims.append(1) or original_sim(job))
    monkeypatch.setattr(
        fit,
        "least_squares",
        lambda fun, *a, **k: original_ls(lambda x: residuals.append(1) or fun(x), *a, **k),
    )
    monkeypatch.setattr(fit, "CACHE_BYTES", 1)
    start = replace(truth, Gamma_mol_cm2=0.8 * GAMMA)
    fit.fit_sweeps(sweeps, start, ELECTRODE, ["S.Gamma", "ET1.E0"], workers=1)
    assert len(sims) == (len(residuals) + 1) * len(sweeps)


def test_time_rounding_past_the_end_gives_a_finite_current():
    """A last time point a rounding error past the programme end is the end point.

    Regression: fit.reconstruct_time gave 44.000000000000206 s for a 44 s CV, which
    potential_at placed outside every leg, so the last current was NaN and the fit
    stopped with "Residuals are not finite in the initial point".
    """
    wave = Waveform("CV", E_start=-0.2, E_vertex=0.9, scan_rate_V_s=0.05)
    t = np.linspace(0.0, surface.duration(wave), 661)
    t[-1] *= 1 + 5e-15
    for model in (
        SurfaceModel(),
        SurfaceModel(couples=(SurfaceCouple(ks_s=10.0),)),
        SurfaceModel(tau_film_s=1.0),
    ):
        sim = surface.simulate(model, AREA, wave, t_eval=t)
        assert np.all(np.isfinite(sim.current)) and sim.potential[-1] == pytest.approx(-0.2)


# ================================= 1e⁻/1H⁺ square scheme on the surface (Laviron 1980)
# Laviron, J. Electroanal. Chem. 109 (1980) 57-67, page renders read: eqs.
# (10)-(16) population ODE, (30) cycle, (41) E_r, (42a) k_s,app. Constants below are
# illustrative test values, not literature.
SQ_WAVE = Waveform("CV", E_start=-0.6, E_vertex=0.6, scan_rate_V_s=V)


def _sq(pH, ks=math.inf, ks_h=math.inf, kh_ox=math.inf, kh_red=math.inf, alpha=0.5,
        alpha_h=0.5, pko=4.0, pkr=9.0, e0=-0.1):  # fmt: skip
    """Square on Ox/Red at E0' = e0 with the given pKa, rates and pH."""
    square = surface.SurfaceSquare(
        pH=pH, pKa_ox=pko, pKa_red=pkr, ks_s=ks_h, alpha=alpha_h, kH_ox=kh_ox, kH_red=kh_red
    )
    couple = SurfaceCouple(E0=e0, ks_s=ks, alpha=alpha)
    return SurfaceModel(couples=(couple,), Gamma_mol_cm2=GAMMA, square=square)


def _E_r(model):
    """Laviron eq. (41) written out here: E0' + (RT/F) ln[(1 + K2)/(1 + K1)]."""
    sq = model.square
    k1, k2 = 10 ** (sq.pKa_ox - sq.pH), 10 ** (sq.pKa_red - sq.pH)
    return model.couples[0].E0 + math.log((1 + k2) / (1 + k1)) / f


def _square_reference(model: SurfaceModel, wave: Waveform, times: np.ndarray) -> np.ndarray:
    """Per-FΓ current of the square from Laviron eqs. (10)-(15), written without surface.py.

    Fractions (O, P, Q, R) in Laviron's naming: O = Ox, P = Red, Q = HOx, R = HRed. Rates
    on the fractions themselves (not deviations), protonations k_f = k_H·10^-pH, k_b =
    k_H·10^-pKa; E0'(Q/R) from eq. (30). Current = anodic Y1 + Y2. Valid for moderate
    rates and windows (tight tolerances, no deviation trick).
    """
    from scipy.integrate import solve_ivp

    sq, c = model.square, model.couples[0]
    e2 = c.E0  # Laviron's E0'_2 (O/P)
    e1 = e2 + math.log(10) * (sq.pKa_red - sq.pKa_ox) / f  # E0'_1 (Q/R), eq. (30)
    k1f, k1b = sq.kH_ox * 10**-sq.pH, sq.kH_ox * 10**-sq.pKa_ox  # O ⇌ Q
    k2f, k2b = sq.kH_red * 10**-sq.pH, sq.kH_red * 10**-sq.pKa_red  # P ⇌ R
    potential, _, leg = _triangle(wave)

    def fluxes(E, x):
        o, p, q, r = x
        y2 = c.ks_s * (
            math.exp((1 - c.alpha) * f * (E - e2)) * p - math.exp(-c.alpha * f * (E - e2)) * o
        )  # P → O, oxidation
        y1 = sq.ks_s * (
            math.exp((1 - sq.alpha) * f * (E - e1)) * r - math.exp(-sq.alpha * f * (E - e1)) * q
        )  # R → Q
        x1, x2 = k1f * o - k1b * q, k2f * p - k2b * r  # O → Q, P → R
        return y1, y2, x1, x2  # fmt: skip

    def rhs(t, x):
        y1, y2, x1, x2 = fluxes(potential(t), x)
        return [y2 - x1, -y2 - x2, y1 + x1, -y1 + x2]

    # equilibrium start: O/P = exp f(E - E2), Q/O = K1, R/P = K2
    E = wave.E_start
    p0 = 1.0
    o0 = math.exp(f * (E - e2))
    x0 = np.array([o0, p0, o0 * 10 ** (sq.pKa_ox - sq.pH), p0 * 10 ** (sq.pKa_red - sq.pH)])
    x0 /= x0.sum()
    out, y, t0 = np.zeros(len(times)), x0, 0.0
    n_legs = 2 * wave.n_cycles
    for j in range(n_legs):
        t1 = (j + 1) * leg
        sol = solve_ivp(rhs, (t0, t1), y, method="Radau", rtol=1e-11, atol=1e-14,
                        max_step=leg / 4000, dense_output=True)  # fmt: skip
        last = j == n_legs - 1
        sel = (times >= t0) & ((times <= t1) if last else (times < t1))
        for i in np.flatnonzero(sel):
            y1, y2, _, _ = fluxes(potential(times[i]), sol.sol(times[i]))
            out[i] = y1 + y2
        y, t0 = sol.sol(t1), t1
    return out


@pytest.mark.parametrize("pH", [1.0, 4.0, 6.5, 9.0, 12.0])
def test_square_reversible_peak_at_laviron_E_r(pH):
    """All equilibria fast: one Langmuir wave of height F²vAΓ/4RT at E_r (eq. 41)."""
    model = _sq(pH)
    assert surface.square_apparent_E0(model) == pytest.approx(_E_r(model), abs=1e-12)
    ip, Ep, width = _forward_peak(surface.simulate(model, AREA, SQ_WAVE, points_per_volt=20000))
    assert Ep == pytest.approx(_E_r(model), abs=1e-4)
    assert ip == pytest.approx(_reversible_height(), rel=1e-4)
    assert width * 1e3 == pytest.approx(90.6, abs=0.3)


def test_square_E_r_slope_is_59mV_per_pH_between_the_pKa():
    """-RT ln10/F per pH between pKa 3 and 10, flat (< 0.3 mV/pH) beyond both."""
    E_r = [surface.square_apparent_E0(_sq(pH, pko=3.0, pkr=10.0)) for pH in (0, 1, 6, 7, 12, 13)]
    assert E_r[3] - E_r[2] == pytest.approx(-math.log(10) / f, abs=1e-4)  # -59.16 mV
    assert abs(E_r[1] - E_r[0]) < 3e-4 and abs(E_r[5] - E_r[4]) < 3e-4
    assert surface.square_E0_H(_sq(7.0, pko=3.0, pkr=10.0)) == pytest.approx(
        -0.1 + 7 * math.log(10) / f, abs=1e-12
    )


@pytest.mark.parametrize("pH", [3.0, 7.0, 11.0])
def test_square_fast_kinetics_reach_the_reversible_limit(pH):
    """Finite but fast ks (1e6 s⁻¹) and k_H (1e14 M⁻¹ s⁻¹): the reversible curve."""
    rev = surface.simulate(_sq(pH), AREA, SQ_WAVE)
    fast = _sq(pH, ks=1e6, ks_h=1e6, kh_ox=1e14, kh_red=1e14)
    kin = surface.simulate(fast, AREA, SQ_WAVE, t_eval=rev.time)
    assert np.max(np.abs(kin.current - rev.current)) < 2e-5 * np.max(rev.current)


@pytest.mark.parametrize("pH,ks2,ks1", [(3.0, 1.0, 30.0), (6.5, 1.0, 30.0), (11.0, 5.0, 0.2)])
def test_square_with_fast_protonation_is_one_couple_with_laviron_ks_app(pH, ks2, ks1):
    """α = β = 1/2, protonations at equilibrium: a Laviron layer at E_r with k_s,app of
    eq. (42a) (the printed eq. 42 has +1/2 exponents, which this test would reject)."""
    model = _sq(pH, ks=ks2, ks_h=ks1, kh_ox=1e14, kh_red=1e14)
    k1, k2 = 10 ** (4.0 - pH), 10 ** (9.0 - pH)
    ks_app = ks2 * (1 + ks1 / ks2 * math.sqrt(k1 * k2)) / math.sqrt((1 + k1) * (1 + k2))
    assert surface.square_apparent_ks(model) == pytest.approx(ks_app, rel=1e-12)
    single = SurfaceModel(
        couples=(SurfaceCouple(E0=_E_r(model), ks_s=ks_app),), Gamma_mol_cm2=GAMMA
    )
    a = surface.simulate(model, AREA, SQ_WAVE)
    b = surface.simulate(single, AREA, SQ_WAVE, t_eval=a.time)
    assert np.max(np.abs(a.current - b.current)) < 1e-5 * np.max(np.abs(b.current))
    # limits of eq. (42a): k_s1 at low pH, k_s2 at high pH (Laviron Fig. 3)
    assert surface.square_apparent_ks(replace(model, square=replace(model.square, pH=-1.0))) == (
        pytest.approx(ks1, rel=1e-4)
    )
    assert surface.square_apparent_ks(replace(model, square=replace(model.square, pH=15.0))) == (
        pytest.approx(ks2, rel=1e-4)
    )
    with pytest.raises(ValueError, match="α = β = 1/2"):
        surface.square_apparent_ks(_sq(pH, ks=1.0, ks_h=1.0, kh_ox=1.0, kh_red=1.0, alpha=0.3))


SQUARE_SLOW = {
    # slow protonations (k_f, k_b from 1e-3 to 1e5 s⁻¹), unequal α: no closed form
    "pH7": _sq(7.0, ks=5.0, ks_h=50.0, kh_ox=1e9, kh_red=1e10, alpha=0.3, alpha_h=0.6),
    "pH4": _sq(4.0, ks=2.0, ks_h=0.5, kh_ox=1e7, kh_red=1e6, alpha=0.6, alpha_h=0.4),
}


@pytest.mark.parametrize("name", list(SQUARE_SLOW))
@pytest.mark.slow
def test_square_kinetic_layer_matches_an_independent_population_ode(name):
    """Two cycles against Laviron eqs. (10)-(15) integrated in the test: < 1e-6 of i_p
    (measured 1.6e-8; slow protonation moves the curve by 0.2-1.6 %)."""
    model = SQUARE_SLOW[name]
    wave = replace(SQ_WAVE, n_cycles=2)
    res = surface.simulate(model, AREA, wave, points_per_volt=400)
    ref = _square_reference(model, wave, res.time) * FARADAY * AREA * GAMMA * 1e4
    got = _sampled(model, wave, res.time)
    assert np.max(np.abs(got - ref)) < 1e-6 * np.max(np.abs(ref))


@pytest.mark.parametrize("model", [_sq(7.0), SQUARE_SLOW["pH7"], SQUARE_SLOW["pH4"]])
def test_square_converts_the_whole_layer_each_sweep(model):
    """±0.8 V around the couples, 10 mV/s: forward charge +FAΓ, reverse -FAΓ (1e-4)."""
    wave = Waveform("CV", E_start=-0.7, E_vertex=0.9, scan_rate_V_s=0.01)
    res = surface.simulate(model, AREA, wave, points_per_volt=4000)
    half = res.time <= surface.duration(wave) / 2
    q_total = FARADAY * AREA * GAMMA * 1e4
    assert np.trapezoid(res.current[half], res.time[half]) == pytest.approx(q_total, rel=1e-4)
    assert np.trapezoid(res.current[~half], res.time[~half]) == pytest.approx(-q_total, rel=2e-4)


@pytest.mark.parametrize("name", list(SQUARE_SLOW))
def test_square_halving_the_step_limit_does_not_change_the_current(monkeypatch, name):
    """Step limit converged for the square as for chains: halving it moves i < 1e-4."""
    assert _halved_step_change(monkeypatch, SQUARE_SLOW[name], SQ_WAVE) < STEP_TOL


def test_square_validation_keys_and_description():
    """Regime rules, fit keys by regime, get/with_value, pH input and the model card."""
    with pytest.raises(ValueError, match="either every rate constant"):
        _sq(7.0, ks=1.0).validate()  # ks finite, the rest infinite
    with pytest.raises(ValueError, match="one 1-electron couple"):
        replace(_sq(7.0), couples=(SurfaceCouple(n=2),)).validate()
    with pytest.raises(ValueError, match="one 1-electron couple"):
        replace(_sq(7.0), couples=(SurfaceCouple(), SurfaceCouple(E0=0.3))).validate()
    for extra in ({"lam": 0.5}, {"sigma_E0_V": 0.02}, {"tau_film_s": 1.0}):
        with pytest.raises(ValueError, match="no interactions, dispersion or film"):
            replace(_sq(7.0), **extra).validate()
    with pytest.raises(ValueError, match="kH_red must be positive"):
        _sq(7.0, ks=1.0, ks_h=1.0, kh_ox=1.0, kh_red=-1.0).validate()
    with pytest.raises(ValueError, match="pH and both pKa"):
        _sq(math.nan).validate()

    rev, kin = _sq(7.0), SQUARE_SLOW["pH7"]
    assert rev.param_keys() == ["S.Gamma", "ET1.E0", "SQ.pKa_ox", "SQ.pKa_red"]
    assert kin.param_keys() == [
        "S.Gamma", "ET1.E0", "ET1.ks", "ET1.alpha", "SQ.pKa_ox", "SQ.pKa_red",
        "SQ.ks", "SQ.alpha", "SQ.kH_ox", "SQ.kH_red",
    ]  # fmt: skip
    for key in kin.param_keys():
        assert kin.with_value(key, 1.25 * kin.get(key)).get(key) == pytest.approx(
            1.25 * kin.get(key)
        )
    assert rev.at_pH(3.0).square.pH == 3.0 and rev.at_pH(None) is rev
    plain = SurfaceModel()
    assert plain.at_pH(3.0) is plain
    card = surface.describe(kin)
    assert card["regime"] == "1e⁻/1H⁺ square scheme, kinetic (Laviron 1980)"
    assert "laviron1980_square" in card["cite"]
    assert any("adsorbed forms" in a for a in card["assumptions"])
    assert surface.describe(rev)["regime"].endswith("reversible (Laviron 1980)")


def test_square_ph_series_fit_recovers_both_pka():
    """Reversible square, five pH (each Sweep carries its pH): pKa_ox and pKa_red back."""
    truth = _sq(7.0)
    sweeps = []
    for pH in (2.0, 4.5, 6.5, 8.5, 11.0):
        sim = surface.simulate(truth.at_pH(pH), AREA, SQ_WAVE, points_per_volt=400)
        sweeps.append(fit.Sweep(f"pH{pH}", sim.potential, sim.current, SQ_WAVE, sim.time, pH=pH))
    start = truth.with_value("SQ.pKa_ox", 5.0).with_value("SQ.pKa_red", 8.0)
    out = fit.fit_sweeps(sweeps, start, ELECTRODE, ["SQ.pKa_ox", "SQ.pKa_red"], workers=1)
    assert out.values["SQ.pKa_ox"] == pytest.approx(4.0, abs=1e-3)
    assert out.values["SQ.pKa_red"] == pytest.approx(9.0, abs=1e-3)
    assert out.model["regime"].startswith("1e⁻/1H⁺ square scheme")


def test_square_extreme_ph_refused_and_reversible_ks_app_is_inf():
    """Extreme pH refused (was OverflowError); k_s,app of a
    reversible square is +inf (was inf/inf = NaN)."""
    with pytest.raises(ValueError, match="must lie in"):
        _sq(-400.0, ks=1.0, ks_h=1.0, kh_ox=1.0, kh_red=1.0).validate()
    assert surface.square_apparent_ks(_sq(7.0)) == math.inf


# ------------------------------------------------- Marcus–Hush–Chidsey (Weber & Creager 1994)
KT_EV = GAS_CONSTANT * T / FARADAY  # kT/e in V (= eV per electron)


def _weber_rate(eta_V: float, lam_eV: float, oxidation: bool) -> float:
    """Eq. (1A) or (1B) of Weber & Creager 1994 as printed, ε - ε_F in eV, by quad.

    Written independently of surface.marcus_log_kred (no change of variable, no grid):
    exp[-(ε_F - ε + η ∓ λ)²/(4λkT)] times the Fermi factor of the electrode states.
    """
    sign = -1.0 if oxidation else 1.0

    def integrand(e):
        gauss = math.exp(-((-e + eta_V + sign * lam_eV) ** 2) / (4 * lam_eV * KT_EV))
        u = max(min(e / KT_EV, 700.0), -700.0)
        fermi = 1 / (1 + math.exp(-u)) if oxidation else 1 / (1 + math.exp(u))
        return gauss * fermi

    centre = eta_V + sign * lam_eV
    width = math.sqrt(4 * lam_eV * KT_EV) * 10
    return quad(integrand, centre - width - 2, centre + width + 2, points=[0.0], limit=400,
                epsabs=0, epsrel=1e-12)[0]  # fmt: skip


@pytest.mark.parametrize("lam", [0.2, 0.87, 5.0])
def test_marcus_rates_match_the_weber_integrals(lam):
    """ln k_red and ln k_ox against eqs. (1A)-(1B) by quad, normalised at η = 0 (≤ 1e-9)."""
    k0 = _weber_rate(0.0, lam, oxidation=False)
    assert _weber_rate(0.0, lam, oxidation=True) == pytest.approx(k0, rel=1e-10)
    for eta in (-1.0, -0.4, -0.05, 0.1, 0.3, 0.8):
        mine = surface.marcus_log_kred(eta / KT_EV, lam / KT_EV)[0]
        assert mine == pytest.approx(math.log(_weber_rate(eta, lam, False) / k0), abs=1e-9)
        # eq. (1A): k_ox = k_red·exp(η/kT) is what the model uses
        ox = math.log(_weber_rate(eta, lam, True) / k0)
        assert mine + eta / KT_EV == pytest.approx(ox, abs=1e-9)


def test_marcus_rate_levels_off_where_butler_volmer_keeps_rising():
    """λ = 0.2 eV: from η = -1 to -2 V ln k_red moves < 0.01; Butler–Volmer moves 19.5."""
    lam = 0.2 / KT_EV
    far = surface.marcus_log_kred(np.array([-1.0, -2.0]) / KT_EV, lam)
    assert abs(far[1] - far[0]) < 0.01
    assert 0.5 * 1.0 / KT_EV > 19  # the α = ½ change over the same volt
    # plateau value: ∫ exp[-(x - η - λ)²/4λ] dx over occupied states → √(4πλ), so
    # k_red/k_s → √(4πλ)/I(0), compared with quad at -2 V
    k0 = _weber_rate(0.0, 0.2, False)
    assert far[1] == pytest.approx(math.log(_weber_rate(-2.0, 0.2, False) / k0), abs=1e-9)


@pytest.mark.parametrize("lam_eV", [20.0, 100.0])
def test_marcus_rate_departs_from_butler_volmer_as_eta_squared_over_4_lambda(lam_eV):
    """Large λ: ln(k_red/k_s) = -η/2 - η²/(4λ) (kT units), to O(1/λ) relative (the
    gap is 0.024 at ±0.5 V at 100 eV, not < 1e-3)."""
    lam = lam_eV / KT_EV
    eta = np.array([-0.5, -0.25, 0.25, 0.5]) / KT_EV
    gap = surface.marcus_log_kred(eta, lam) + eta / 2
    assert np.allclose(gap, -(eta**2) / (4 * lam), rtol=10 / lam, atol=0)
    assert np.abs(gap).max() > 0.02  # not Butler–Volmer to 1e-3, at 100 eV either


def test_marcus_lambda_accepts_numpy_scalars():
    """np.int64 λ was refused while a plain int passed."""
    for lam in (1, np.int64(1), np.float32(1.0), 1.0):
        SurfaceModel(couples=(SurfaceCouple(ks_s=1.0, lambda_eV=lam),)).validate()


@pytest.mark.parametrize("lam_eV", [0.02, 0.87, 80.0])
def test_marcus_rate_table_matches_direct_quadrature(lam_eV):
    """The spline the solver reads equals marcus_log_kred to 1e-8 in ln k everywhere."""
    lam = lam_eV / KT_EV
    eta = np.linspace(-99.0, 99.0, 1777)  # off the 0.05 kT nodes
    table = surface._marcus_spline(lam, 100.0)
    assert np.max(np.abs(table(eta) - surface.marcus_log_kred(eta, lam))) < 1e-8


@pytest.mark.parametrize("lam_eV", [0.05, 1.0, 50.0])
def test_marcus_factors_keep_the_nernst_ratio(lam_eV):
    """k_ox/k_red = exp(η) to rounding at any η of the table, through the capped prefactor."""
    ex = surface._exponents(SurfaceCouple(ks_s=1.0, lambda_eV=lam_eV), T, 400.0)
    eta = np.linspace(-390.0, 390.0, 157)
    ox, red = surface._capped_factors(*ex(eta))
    assert np.allclose(np.log(ox) - np.log(red), eta, rtol=0, atol=1e-11)
    with pytest.raises(ValueError, match="outside the Marcus rate table"):
        ex(np.array([401.0]))


MARCUS_WAVE = Waveform("CV", E_start=-0.5, E_vertex=0.5, scan_rate_V_s=10.0)


def _marcus(lam, ks=10.0, **kw):
    return SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=ks, lambda_eV=lam),), **kw)


def test_large_reorganisation_energy_recovers_butler_volmer_half():
    """λ → ∞ is Butler–Volmer with α = ½; the gap falls as 1/λ (×5 from 20 to 100 eV)."""
    bv = surface.simulate(_marcus(None), AREA, MARCUS_WAVE).current
    ip = np.abs(bv).max()
    gap = {lam: np.abs(surface.simulate(_marcus(lam), AREA, MARCUS_WAVE).current - bv).max() / ip
           for lam in (20.0, 100.0)}  # fmt: skip
    assert gap[100.0] < 2e-3
    assert gap[20.0] / gap[100.0] == pytest.approx(5.0, rel=0.05)


def _marcus_reference(model: SurfaceModel, wave: Waveform, times: np.ndarray) -> np.ndarray:
    """Current / (FΓ) of one Marcus couple from an ODE in x_O with rates by quad (eq. 1)."""
    c = model.couples[0]
    k0 = _weber_rate(0.0, c.lambda_eV, False)

    def rates(E):
        eta = E - c.E0
        return (c.ks_s * _weber_rate(eta, c.lambda_eV, True) / k0,
                c.ks_s * _weber_rate(eta, c.lambda_eV, False) / k0)  # fmt: skip

    def rhs(t, x):
        k_ox, k_red = rates(float(surface.potential_at(wave, np.array([t]))[0]))
        return [k_ox * (1 - x[0]) - k_red * x[0]]

    f = FARADAY / (GAS_CONSTANT * model.T_K)
    x0 = 1 / (1 + math.exp(-f * (wave.E_start - c.E0)))
    out = np.zeros_like(times)
    for t0, t1, _, _ in surface._segments(wave):
        m = (times >= t0) & (times <= t1)
        sol = solve_ivp(rhs, (t0, t1), [x0], method="LSODA", rtol=1e-10, atol=1e-13,
                        dense_output=True, max_step=(t1 - t0) / 400)  # fmt: skip
        for i, t in zip(np.flatnonzero(m), times[m]):
            x = float(sol.sol(t)[0])
            k_ox, k_red = rates(float(surface.potential_at(wave, np.array([t]))[0]))
            out[i] = k_ox * (1 - x) - k_red * x
        x0 = float(sol.sol(t1)[0])  # the state at the leg's end, whatever times holds
    return out


def test_marcus_layer_matches_an_independent_ode_with_quad_rates():
    """λ = 0.3 eV at 10 V/s, one cycle: ≤ 1e-6 of i_p, while Marcus moves the CV by > 20 %."""
    model = _marcus(0.3)
    times = np.linspace(0.0, surface.duration(MARCUS_WAVE), 81)[1:-1]
    res = surface.simulate(model, AREA, MARCUS_WAVE, t_eval=times)
    per_fg = _sampled(model, MARCUS_WAVE, times) / (
        FARADAY * AREA * GAMMA * surface.MOL_CM2_TO_MOL_M2
    )
    ref = _marcus_reference(model, MARCUS_WAVE, times)
    scale = np.abs(ref).max()
    assert np.max(np.abs(per_fg - ref)) / scale < 1e-6  # measured 1.3e-8
    bv = surface.simulate(_marcus(None), AREA, MARCUS_WAVE, t_eval=times).current
    assert np.max(np.abs(res.current - bv)) / np.abs(bv).max() > 0.2


MARCUS_CONVERGENCE = {
    "single": (_marcus(0.3), MARCUS_WAVE),
    # λ = 0.5 eV caps k near 1.3 s⁻¹ (plateau √(4πλ)/I(0)): at 0.1 V/s the ~10 s spent
    # beyond |η| = λ converts the whole layer, at 1 V/s 8e-4 of it would be left
    "slow-wide": (_marcus(0.5, ks=0.01), Waveform("CV", -1.5, 1.5, 0.1)),
    "dispersion": (_marcus(1.0, sigma_E0_V=0.04), MARCUS_WAVE),
    "mixed-chain": (
        SurfaceModel(
            couples=(
                SurfaceCouple(ks_s=5.0, lambda_eV=0.4),
                SurfaceCouple(E0=0.3, ks_s=5.0, alpha=0.4),
            )
        ),  # fmt: skip
        Waveform("CV", -0.6, 0.9, 5.0),
    ),
}


@pytest.mark.parametrize("name", sorted(MARCUS_CONVERGENCE))
def test_marcus_halving_the_step_limit_does_not_change_the_current(monkeypatch, name):
    """Marcus couples converge in the solver step like Butler–Volmer ones (< STEP_TOL)."""
    model, wave = MARCUS_CONVERGENCE[name]
    assert _halved_step_change(monkeypatch, model, wave) < STEP_TOL


def test_marcus_layer_converts_the_whole_layer_each_sweep():
    """Slow Marcus couple, wide window: forward and reverse charge ±FAΓ (1e-4)."""
    model, wave = MARCUS_CONVERGENCE["slow-wide"]
    res = surface.simulate(model, AREA, wave, points_per_volt=4000)
    half = res.time <= surface.duration(wave) / 2
    q = FARADAY * AREA * GAMMA * surface.MOL_CM2_TO_MOL_M2
    fwd = np.trapezoid(res.current[half], res.time[half])
    back = np.trapezoid(res.current[~half], res.time[~half])
    assert fwd == pytest.approx(q, rel=1e-4) and back == pytest.approx(-q, rel=1e-4)


def test_marcus_validation_keys_and_description():
    """Regime rules, λ replaces α among the fit keys, round trip and the model card."""
    for couple, msg in (
        (SurfaceCouple(ks_s=1.0, lambda_eV=0.0), "must lie in"),
        (SurfaceCouple(ks_s=1.0, lambda_eV=math.nan), "must lie in"),
        (SurfaceCouple(ks_s=1.0, lambda_eV=True), "must be a number"),
        (SurfaceCouple(lambda_eV=0.5), "needs a finite ks"),
        (SurfaceCouple(n=2, ks_s=1.0, lambda_eV=0.5), "n = 1 only"),
    ):
        with pytest.raises(ValueError, match=msg):
            SurfaceModel(couples=(couple,)).validate()
    with pytest.raises(ValueError, match="Frumkin"):
        replace(_marcus(0.5), lam=0.3).validate()
    with pytest.raises(ValueError, match="square"):
        replace(_sq(7.0, ks=1.0, ks_h=1.0, kh_ox=1.0, kh_red=1.0),
                couples=(SurfaceCouple(ks_s=1.0, lambda_eV=0.5),)).validate()  # fmt: skip

    model = _marcus(0.8)
    assert model.param_keys() == ["S.Gamma", "S.sigma_E0", "ET1.E0", "ET1.ks",
                                  "ET1.lambda_eV"]  # fmt: skip
    assert model.with_value("ET1.lambda_eV", 1.2).get("ET1.lambda_eV") == 1.2
    assert surface.bounds_for("ET1.lambda_eV") == (True, 0.05, 20.0)
    card = surface.describe(model)
    assert card["regime"] == "kinetic layer, Marcus–Hush–Chidsey (Weber & Creager 1994)"
    assert "weber_creager1994" in card["cite"]
    assert any("reorganisation energy" in a for a in card["assumptions"])
    assert not any("Butler–Volmer kinetics" in a for a in card["assumptions"])
    mixed = surface.describe(MARCUS_CONVERGENCE["mixed-chain"][0])
    assert any("Butler–Volmer kinetics" in a for a in mixed["assumptions"])


@pytest.mark.slow
def test_global_fit_recovers_marcus_ks_and_lambda():
    """Scan-rate series to 100 V/s (where λ curves the peaks): ks and λ back within 2 %."""
    truth = _marcus(0.6, ks=5.0, Gamma_mol_cm2=1.5e-10)
    sweeps = []
    for v in (1.0, 10.0, 100.0):
        wave = Waveform("CV", E_start=-0.7, E_vertex=0.7, scan_rate_V_s=v)
        sim = surface.simulate(truth, AREA, wave, points_per_volt=300)
        sweeps.append(fit.Sweep(f"{v} V/s", sim.potential, sim.current, wave, sim.time))
    start = truth.with_value("ET1.ks", 2.0).with_value("ET1.lambda_eV", 1.5)
    keys = ["S.Gamma", "ET1.ks", "ET1.lambda_eV"]
    out = fit.fit_sweeps(sweeps, start, ELECTRODE, keys, workers=1)
    assert out.success
    assert out.values["ET1.ks"] == pytest.approx(5.0, rel=0.02)
    assert out.values["ET1.lambda_eV"] == pytest.approx(0.6, rel=0.02)
    assert out.model["regime"].startswith("kinetic layer, Marcus")


# ------------------------------------------- uncompensated resistance (Roullier & Laviron 1983)
# Table 2 of the paper: ΔE_p,r (mV, ± 0.2) of a reversible layer, n = 1, 298 K, against
# λ = (nF/RT)·Q0·v·R_u and μ = v·C·R_u (both V). Column μ = 0.02 V is left out at small λ:
# it is not monotonic in λ there (119.0, 81.1, 81.2, 86.6 mV) and eq. (4), which reproduces
# every other entry, gives 73.3 and 79.5 mV for its first and third values.
ROULLIER_TABLE2 = {
    (0.0005, 0.00025): 1.4, (0.0005, 0.0025): 10.4, (0.0005, 0.01): 39.2,
    (0.002, 0.005): 21.6, (0.01, 0.0025): 19.6, (0.02, 0.0125): 62.4,
    (0.05, 0.0075): 67.2, (0.1, 0.00025): 77.6, (0.1, 0.01): 103.4,
    (0.14, 0.0175): 141.0, (0.2, 0.00025): 128.6, (0.2, 0.02): 171.8,
}  # fmt: skip
T_ROULLIER = 298.0


def _roullier_case(lam, mu, v=1.0):
    """Model, waveform and C_dl giving Roullier's λ and μ on our 1 mm², 1e-10 mol/cm² layer."""
    f = FARADAY / (GAS_CONSTANT * T_ROULLIER)
    q0 = FARADAY * AREA * GAMMA * surface.MOL_CM2_TO_MOL_M2
    ru = lam / (f * q0 * v)
    model = SurfaceModel(Gamma_mol_cm2=GAMMA, T_K=T_ROULLIER, Ru_ohm=ru)
    return model, Waveform("CV", -0.4, 0.4, v), mu / (v * ru)


@pytest.mark.parametrize("lam, mu", sorted(ROULLIER_TABLE2))
def test_ohmic_peak_separation_matches_roullier_laviron_table2(lam, mu):
    """Reversible layer behind R_u and C_dl: ΔE_p within the table's ±0.2 mV (+0.1 grid)."""
    model, wave, cdl = _roullier_case(lam, mu)
    res = surface.simulate(model, AREA, wave, points_per_volt=100_000, Cdl_F=cdl)
    half = res.time <= surface.duration(wave) / 2
    ea = res.potential[half][np.argmax(res.current[half])]
    ec = res.potential[~half][np.argmin(res.current[~half])]
    assert (ea - ec) * 1e3 == pytest.approx(ROULLIER_TABLE2[(lam, mu)], abs=0.3)


def _ohmic_reference(model, wave, times, cdl):
    """Independent ODE in (x_O, E_eff): Laviron rate law at E_eff, i = (E - E_eff)/R_u.

    Written in the test from Kirchhoff's law, C·dE_eff/dt = (E - E_eff)/R_u - i_F, with
    i_F = FAΓ·ks(e^((1-α)fη)·x_R - e^(-αfη)·x_O); no deviation form, no u state.
    """
    c = model.couples[0]
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    q = FARADAY * AREA * model.Gamma_mol_cm2 * surface.MOL_CM2_TO_MOL_M2

    def rhs(t, y):
        x_o, ee = y
        eta = f * (ee - c.E0)
        r = c.ks_s * (math.exp((1 - c.alpha) * eta) * (1 - x_o) - math.exp(-c.alpha * eta) * x_o)
        e = float(surface.potential_at(wave, np.array([t]))[0])
        return [r, ((e - ee) / model.Ru_ohm - q * r) / cdl]

    y0 = [1 / (1 + math.exp(-f * (wave.E_start - c.E0))), wave.E_start]
    out = np.zeros_like(times)
    for t0, t1, _, _ in surface._segments(wave):
        sol = solve_ivp(rhs, (t0, t1), y0, method="Radau", rtol=1e-11, atol=[1e-14, 1e-13],
                        dense_output=True, max_step=(t1 - t0) / 2000)  # fmt: skip
        m = (times >= t0) & (times <= t1)
        e = surface.potential_at(wave, times[m])
        out[m] = (e - sol.sol(times[m])[1]) / model.Ru_ohm
        y0 = sol.sol(t1)
    return out


@pytest.mark.parametrize("ks, alpha", [(5.0, 0.5), (0.5, 0.3), (1e4, 0.6)])
@pytest.mark.slow
def test_ohmic_kinetic_layer_matches_independent_kirchhoff_ode(ks, alpha):
    """Butler–Volmer layer + R_u = 200 Ω + 0.2 µF at 5 V/s: ≤ 1e-6 of i_p, while R_u
    moves the curve by > 5 %."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=ks, alpha=alpha),), Ru_ohm=200.0)
    wave = Waveform("CV", -0.5, 0.5, 5.0)
    times = np.linspace(0.0, surface.duration(wave), 161)[1:]
    sim = _sampled(model, wave, times, 2e-7)
    ref = _ohmic_reference(model, wave, times, 2e-7)
    assert np.max(np.abs(sim - ref)) / np.abs(ref).max() < 1e-6  # measured ≤ 8e-8
    plain = surface.simulate(replace(model, Ru_ohm=0.0), AREA, wave, t_eval=times, Cdl_F=2e-7)
    assert np.max(np.abs(plain.current - sim)) / np.abs(ref).max() > 0.05


@pytest.mark.parametrize(
    "model",
    [
        SurfaceModel(),
        SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),)),
        SurfaceModel(couples=(SurfaceCouple(ks_s=5.0, lambda_eV=0.5),)),
        SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),), sigma_E0_V=0.04),
    ],
    ids=["reversible", "kinetic", "marcus", "dispersion"],
)
@pytest.mark.slow
def test_vanishing_ohmic_drop_reproduces_the_plain_curve(model):
    """R_u → 0: 1e-3 Ω is below OHMIC_NEGLIGIBLE (the R_u = 0 curve, flagged); 1 and 2 Ω
    are solved and depart from it linearly in R_u (ratio ½ within 2 %), C_dl included."""
    wave = Waveform("CV", -0.5, 0.5, 1.0)
    plain = surface.simulate(model, AREA, wave, Cdl_F=1e-7).current
    tiny = surface.simulate(replace(model, Ru_ohm=1e-3), AREA, wave, Cdl_F=1e-7)
    assert tiny.metadata["ohmic_drop"].startswith("negligible")
    rc = surface._rc_sweep_rate(wave, tiny.time, 1e-3 * 1e-7)  # τ = 0.1 ns: not resolved here
    faradaic = surface.simulate(model, AREA, wave).current
    assert np.array_equal(tiny.current, faradaic + 1e-7 * rc)
    # away from the start and the vertex, where the R_u = 0 charging current jumps by C·v
    # and the solved one follows in τ = R_u·C ≤ 0.2 µs
    late = (tiny.time > 1e-3) & (np.abs(tiny.time - 1.0) > 1e-3)
    gap = {}
    for ru in (1.0, 2.0):
        res = surface.simulate(replace(model, Ru_ohm=ru), AREA, wave, Cdl_F=1e-7)
        assert "ohmic_drop" not in res.metadata
        gap[ru] = np.max(np.abs(res.current - plain)[late]) / np.abs(plain).max()
    assert gap[1.0] < 1e-3
    assert gap[1.0] / gap[2.0] == pytest.approx(0.5, rel=0.02)


OHMIC_CONVERGENCE = {
    "reversible": (SurfaceModel(Ru_ohm=300.0), 1e-7),
    "kinetic": (SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),), Ru_ohm=300.0), 1e-7),
    "frumkin": (SurfaceModel(couples=(SurfaceCouple(ks_s=20.0),), lam=0.8, Ru_ohm=300.0), 1e-7),
    "chain-marcus": (
        SurfaceModel(
            couples=(SurfaceCouple(ks_s=5.0, lambda_eV=0.6), SurfaceCouple(E0=0.25, ks_s=5.0)),
            Ru_ohm=300.0,
        ),  # fmt: skip
        1e-7,
    ),
    "dispersion": (
        SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),), sigma_E0_V=0.03, Ru_ohm=300.0),
        1e-8,  # small C: the cross-site coupling through u is strongest
    ),
    # narrow attractive Frumkin peak behind a drop of ~0.1 V: E_eff races through the
    # peak faster than v while the step limit is placed on the applied E
    "frumkin-big-drop": (
        SurfaceModel(couples=(SurfaceCouple(ks_s=1e3),), lam=1.5, Ru_ohm=2e5),
        1e-9,
    ),
    "square": (
        SurfaceModel(
            couples=(SurfaceCouple(ks_s=5.0),),
            Ru_ohm=300.0,
            square=surface.SurfaceSquare(ks_s=20.0, kH_ox=1e9, kH_red=1e10),
        ),  # fmt: skip
        1e-7,
    ),
}


@pytest.mark.parametrize("name", sorted(OHMIC_CONVERGENCE))
@pytest.mark.slow
def test_ohmic_halving_the_step_limit_does_not_change_the_current(monkeypatch, name):
    """Every layer regime behind R_u converges in the step limit (< STEP_TOL)."""
    model, cdl = OHMIC_CONVERGENCE[name]
    wave = Waveform("CV", -0.5, 0.6, 2.0)
    base = surface.simulate(model, AREA, wave, points_per_volt=1000, Cdl_F=cdl).current
    monkeypatch.setattr(surface, "STEPS_PER_WIDTH", 2 * surface.STEPS_PER_WIDTH)
    fine = surface.simulate(model, AREA, wave, points_per_volt=1000, Cdl_F=cdl).current
    assert np.max(np.abs(fine - base)) / np.max(np.abs(fine)) < STEP_TOL


def test_ohmic_charge_balance():
    """Kinetic layer + R_u + C_dl over one cycle: the layer returns to its start, so ∫i dt
    is the double layer's C·ΔE_eff, ΔE_eff = -i_end·R_u (E ends at E_start), to 1e-6 FAΓ."""
    model, cdl = OHMIC_CONVERGENCE["kinetic"]
    wave = Waveform("CV", -0.6, 0.6, 1.0)
    leg = surface.duration(wave) / 2
    tau = model.Ru_ohm * cdl  # 30 µs: resolve the charging transients at 0 and the vertex
    times = np.unique(np.concatenate([
        np.linspace(0, 2 * leg, 24_001), np.linspace(0, 40 * tau, 4001),
        np.linspace(leg - 40 * tau, leg + 40 * tau, 8001),
    ]))  # fmt: skip
    res = surface.simulate(model, AREA, wave, t_eval=times, Cdl_F=cdl)
    q = FARADAY * AREA * GAMMA * surface.MOL_CM2_TO_MOL_M2
    expected = cdl * (-res.current[-1] * model.Ru_ohm)
    assert abs(expected) > 1e-5 * q  # the term is there and the test resolves it
    assert np.trapezoid(res.current, res.time) == pytest.approx(expected, abs=1e-6 * q)


def test_ohmic_validation_keys_and_description():
    """R_u rules, fit key only with a measured R_u > 0, and the model card."""
    for bad, msg in ((-1.0, "≥ 0"), (math.inf, "≥ 0"), ("10", "a number")):
        with pytest.raises(ValueError, match=msg):
            SurfaceModel(Ru_ohm=bad).validate()
    SurfaceModel(tau_film_s=1.0, Ru_ohm=10.0).validate()  # refused once
    with pytest.raises(ValueError, match="C_dl"):
        surface.simulate(SurfaceModel(), AREA, WAVE, Cdl_F=-1.0)
    assert "S.Ru_ohm" not in SurfaceModel().param_keys()
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),), Ru_ohm=50.0)
    assert model.param_keys()[-1] == "S.Ru_ohm"
    assert model.with_value("S.Ru_ohm", 80.0).get("S.Ru_ohm") == 80.0
    assert SurfaceModel(Ru_ohm=50.0, square=surface.SurfaceSquare()).param_keys()[-1] == "S.Ru_ohm"
    card = surface.describe(model)
    assert "R_u = 50 Ω (Roullier & Laviron 1983)" in card["regime"]
    assert "roullier_laviron1983" in card["cite"]
    assert any("in series" in a for a in card["assumptions"])
    assert not any("iR drop is not modelled" in a for a in card["assumptions"])
    assert any(
        "iR drop is not modelled" in a for a in surface.describe(SurfaceModel())["assumptions"]
    )


def _ohmic_sweeps(truth, cdls, rates=(0.5, 5.0, 50.0), noise=0.002, seed=3):
    """CVs of a model behind R_u, each with its own C_dl, plus noise."""
    rng = np.random.default_rng(seed)
    sweeps = []
    for v, c in zip(rates, cdls):
        wave = Waveform("CV", E_start=-0.6, E_vertex=0.6, scan_rate_V_s=v)
        sim = surface.simulate(truth, AREA, wave, points_per_volt=300, Cdl_F=c)
        i = sim.current + noise * np.abs(sim.current).max() * rng.standard_normal(sim.current.size)
        sweeps.append(fit.Sweep(f"{v} V/s", sim.potential, i, wave, sim.time))
    return sweeps


@pytest.mark.slow
def test_fit_with_known_ru_recovers_ks_and_coupled_cdl():
    """R_u measured (fixed at 400 Ω), three rates: ks, E0', Γ within 2 % and each sweep's
    coupled C_dl within 3 %; a fit that ignores R_u (R_u = 0) gets ks > 15 % low."""
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.05, ks_s=20.0),), Gamma_mol_cm2=GAMMA,
                         Ru_ohm=400.0)  # fmt: skip
    cdls = (5e-8, 8e-8, 1.2e-7)
    sweeps = _ohmic_sweeps(truth, cdls)
    start = truth.with_value("ET1.ks", 8.0).with_value("ET1.E0", 0.03)
    keys = ["S.Gamma", "ET1.E0", "ET1.ks", "Cdl_uF"]
    out = fit.fit_sweeps(sweeps, start, ELECTRODE, keys, workers=1)
    assert out.success
    assert out.values["ET1.ks"] == pytest.approx(20.0, rel=0.02)
    assert out.values["ET1.E0"] == pytest.approx(0.05, abs=1e-3)
    assert out.values["S.Gamma"] == pytest.approx(GAMMA, rel=0.02)
    for sw, c in zip(out.sweeps, cdls):
        assert sw.cdl_uF == pytest.approx(c * 1e6, rel=0.03) and sw.cdl_err_uF > 0
    assert set(out.values) == {"S.Gamma", "ET1.E0", "ET1.ks"}
    assert "R_u = 400 Ω" in out.model["regime"]
    naive = fit.fit_sweeps(sweeps, replace(start, Ru_ohm=0.0), ELECTRODE, keys, workers=1)
    assert naive.values["ET1.ks"] < 0.85 * 20.0


@pytest.mark.slow
def test_fitting_ru_and_ks_together_reports_their_strong_correlation():
    """Roullier & Laviron: R_u and a slow ks shape a peak alike. From one clean CV (0.2 %
    noise, Γ and α known) they still separate, but the fit reports r(ks, R_u) > 0.95
    (measured 0.979) and both estimates lie within 3σ of the truth."""
    truth = SurfaceModel(couples=(SurfaceCouple(ks_s=20.0),), Gamma_mol_cm2=GAMMA,
                         Ru_ohm=400.0)  # fmt: skip
    sweeps = _ohmic_sweeps(truth, (8e-8,), rates=(5.0,))
    start = truth.with_value("ET1.ks", 10.0).with_value("S.Ru_ohm", 200.0)
    out = fit.fit_sweeps(sweeps, start, ELECTRODE, ["ET1.ks", "S.Ru_ohm", "Cdl_uF"], workers=1)
    assert out.success
    assert abs(out.correlation["ET1.ks"]["S.Ru_ohm"]) > 0.95
    # useful, finite σ ("within 3σ" alone passes any poor estimate)
    assert out.errors["ET1.ks"] / out.values["ET1.ks"] < 0.05
    assert out.errors["S.Ru_ohm"] / out.values["S.Ru_ohm"] < 0.2
    for key, true in (("ET1.ks", 20.0), ("S.Ru_ohm", 400.0)):
        assert abs(out.values[key] - true) < 3 * out.errors[key]


def test_ohmic_shortcut_does_not_depend_on_the_output_times():
    """1 MΩ with t_eval = [0, end] (currents ~0 there) was called negligible;
    the bound is analytic now, so the endpoints equal the solved R_u path's.

    The current is the average over each output interval, so two output times
    alone average over half the programme each: the check is on the end values, sampled,
    of the sparse run against a dense one (the decision is what this test is about).
    """
    model = SurfaceModel(Ru_ohm=1e6)
    wave = Waveform("CV", -0.5, 0.5, 1.0)
    ends = np.array([0.0, surface.duration(wave)])
    sparse_run = surface.simulate(model, AREA, wave, t_eval=ends)
    assert "ohmic_drop" not in sparse_run.metadata
    dense_t = surface.simulate(model, AREA, wave).time
    dense = _sampled(model, wave, dense_t)
    tol = 1e-6 * np.abs(dense).max()
    assert _sampled(model, wave, ends) == pytest.approx(dense[[0, -1]], abs=tol)


@pytest.mark.parametrize(
    "model, cdl",
    [
        (SurfaceModel(), 1e-7),
        (SurfaceModel(couples=(SurfaceCouple(ks_s=50.0),)), 2e-7),
        (SurfaceModel(couples=(SurfaceCouple(ks_s=1e4),), lam=0.995), 1e-8),  # g = 1.99
    ],
    ids=["reversible", "kinetic", "frumkin-limit"],
)
@pytest.mark.slow
def test_ohmic_shortcut_matches_forced_integration(monkeypatch, model, cdl):
    """At the largest R_u the shortcut accepts, it equals the full ohmic solution (forced by
    OHMIC_NEGLIGIBLE = 0) to 1e-5 of the peak, start-up and vertex transients resolved.

    The full solution is the old ohmic integrator's (`_on_core` bypassed). With the held
    layers routed (ROUTE_HELD_LAYERS_TO_CORE), the native core agrees to 6e-8 of the peak outside
    20 R_u·C_dl after the start and the vertex, but inside it reports C_dl·v at once (0.32
    of the peak at 0.1 R_u·C_dl here): the transient's amplitude in E_eff, R_u·C_dl·v =
    6.5 nV, is of the order of the E_eff row's tolerance (rtol·(|E_eff| + RT/F) ≈ 4 nV), so
    its step control need not resolve it; such an R_u is negligible, and surface.simulate
    takes this shortcut instead."""
    wave = Waveform("CV", -0.4, 0.4, 1.0)
    w_s = surface.peak_scale_V(model)
    bound_per_ohm = surface.ohmic_bound(replace(model, Ru_ohm=1.0), AREA, wave, cdl)
    ru = 0.9 * surface.OHMIC_NEGLIGIBLE * w_s / bound_per_ohm
    ru = min(ru, 0.9 * surface.OHMIC_NEGLIGIBLE * w_s / (cdl * wave.scan_rate_V_s))
    model = replace(model, Ru_ohm=ru)
    assert surface.ohmic_negligible(model, AREA, wave, cdl)
    tau, leg = ru * cdl, surface.duration(wave) / 2
    times = np.unique(np.concatenate([
        np.linspace(0, 2 * leg, 4001), np.linspace(0, 20 * tau, 201),
        np.linspace(leg, leg + 20 * tau, 201),
    ]))  # fmt: skip
    short = surface.simulate(model, AREA, wave, t_eval=times, Cdl_F=cdl)
    assert "ohmic_drop" in short.metadata
    monkeypatch.setattr(surface, "OHMIC_NEGLIGIBLE", 0.0)
    monkeypatch.setattr(surface, "_on_core", lambda *a: False)
    full = surface.simulate(model, AREA, wave, t_eval=times, Cdl_F=cdl)
    assert "ohmic_drop" not in full.metadata
    scale = np.abs(full.current).max()
    assert np.max(np.abs(short.current - full.current)) / scale < 1e-5


@pytest.mark.slow
def test_coupled_fit_survives_duplicate_names_and_flags_negligible_drops():
    """Two sweeps named "data" crashed the report (one C_dl label). Labels are
    by index now; a negligible R_u is recorded in the model card of the fit."""
    truth = SurfaceModel(couples=(SurfaceCouple(ks_s=20.0),), Gamma_mol_cm2=GAMMA,
                         Ru_ohm=1e-4)  # fmt: skip
    sweeps = _ohmic_sweeps(truth, (5e-8, 8e-8), rates=(0.5, 5.0))
    for sw in sweeps:
        sw.name = "data"
    out = fit.fit_sweeps(sweeps, truth.with_value("ET1.ks", 10.0), ELECTRODE,
                         ["ET1.ks", "Cdl_uF"], workers=1)  # fmt: skip
    assert out.success
    assert [sw.cdl_uF for sw in out.sweeps] == pytest.approx([0.05, 0.08], rel=0.05)
    assert "Cdl_uF[1: data]" in out.correlation and "Cdl_uF[2: data]" in out.correlation
    card = out.model["ohmic_drop"]
    assert card.startswith("negligible") and "data, data" in card


@pytest.mark.parametrize("technique", ["CV", "LSV"])
def test_band_cdl_reads_the_charging_current_at_the_window_edges(technique):
    """Half-difference of forward and reverse current at the edges (CV), |I|/v at the
    starting edge (LSV): the C_dl of a layer behind R_u, within 1 %."""
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.05, ks_s=20.0),), Gamma_mol_cm2=GAMMA,
                         Ru_ohm=400.0)  # fmt: skip
    wave = Waveform(technique, E_start=-0.6, E_vertex=0.6, scan_rate_V_s=5.0)
    sim = surface.simulate(truth, AREA, wave, points_per_volt=300, Cdl_F=3e-8)
    p = fit._prepare(fit.Sweep("x", sim.potential, sim.current, wave, sim.time))
    assert fit._band_cdl(p) == pytest.approx(3e-8, rel=0.01)


def test_start_cdl_keeps_the_projection_and_floors_the_band():
    """A projection at or above the floor is kept as it was; below it the band is used,
    and a band that is 0 or NaN (NaN in the data) gives the floor, never NaN."""
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.05, ks_s=20.0),), Gamma_mol_cm2=GAMMA)
    wave = Waveform("CV", E_start=-0.6, E_vertex=0.6, scan_rate_V_s=5.0)
    sim = surface.simulate(truth, AREA, wave, points_per_volt=300, Cdl_F=3e-8)
    p = fit._prepare(fit.Sweep("x", sim.potential, sim.current, wave, sim.time))
    faradaic = surface.simulate(truth, AREA, wave, t_eval=p.t).current
    assert fit._start_cdl(p, faradaic, 1e-8) == pytest.approx(3e-8, rel=1e-3)  # projection
    overshoot = 3 * faradaic  # start peaks too high: projection 0, band read instead
    assert fit._project_cdl(p, overshoot, True) == 0.0
    assert fit._start_cdl(p, overshoot, 1e-8) == pytest.approx(3e-8, rel=0.01)
    assert fit._start_cdl(p, overshoot, 1e-7) == 1e-7  # band below the floor
    bad = replace(p, cur=np.full_like(p.cur, np.nan))
    assert fit._start_cdl(bad, faradaic, 1e-8) == 1e-8


def test_coupled_fit_from_defaults_starts_cdl_from_the_data_not_the_bound():
    """From the default Γ (5× the truth) the start
    peaks overshoot, the projected C_dl is 0 and was clipped to 10 pF, where the R_u·C_dl
    ODE is stiff (this 0.5 V/s sweep: 8.3 s per simulation at 10 pF, 0.9 s at 30 nF; a
    7-sweep fit ran 45 min). The start now reads the capacitive band and the fit ends
    in ~26 s, well inside a budget the old start could not meet (stopped at 300 s).

    Wall time is not the guard (it failed at machine load ~190 with a 90 s limit): the
    start C_dl read from the data, and the fit's round count (32), are. The
    time limit only stops a hang."""
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.05, ks_s=8.0),), Gamma_mol_cm2=2e-11,
                         Ru_ohm=400.0)  # fmt: skip
    cdls = (3e-8,)  # 3 µF cm⁻² on 1 mm²
    sweeps = _ohmic_sweeps(truth, cdls, rates=(0.5,), noise=0.0)
    start = SurfaceModel(couples=(SurfaceCouple(ks_s=8.0),), Ru_ohm=400.0)
    # the bug's precondition: the projection on the start curves is below the floor
    floor = fit.CDL_START_FLOOR_UF_CM2 * AREA * 1e4 * 1e-6
    for sw in sweeps:
        p = fit._prepare(sw)
        f = surface.simulate(replace(start, Ru_ohm=0.0), AREA, sw.wave, t_eval=p.t).current
        assert fit._project_cdl(p, f, True) < floor
    seen = []
    out = fit.fit_sweeps(sweeps, start, ELECTRODE, ["S.Gamma", "ET1.E0", "Cdl_uF"],
                         workers=1, progress=seen.append, time_limit_s=900.0)  # fmt: skip
    starts = [v for k, v in seen[0].best_values.items() if k.startswith("Cdl_uF[")]
    assert starts == pytest.approx([c * 1e6 for c in cdls], rel=0.05)
    assert out.success
    # deterministic cost: 32 rounds at the data's C_dl (margin for platform round-off);
    # each round at the old 10 pF start was ~9× slower (8.3 s against 0.9 s a simulation)
    assert out.n_evaluations <= 48
    assert out.values["S.Gamma"] == pytest.approx(2e-11, rel=0.01)
    assert out.values["ET1.E0"] == pytest.approx(0.05, abs=1e-3)
    assert [sw.cdl_uF for sw in out.sweeps] == pytest.approx([c * 1e6 for c in cdls], rel=0.01)


@pytest.mark.parametrize("area", [math.nan, math.inf, 0.0, -1e-6])
def test_simulate_refuses_an_area_that_is_not_finite_and_positive(area):
    """A NaN or infinite area passed the `area <= 0` check."""
    wave = Waveform("CV", E_start=-0.3, E_vertex=0.3, scan_rate_V_s=0.1)
    with pytest.raises(ValueError, match="area must be finite and positive"):
        surface.simulate(SurfaceModel(), area, wave)


def test_simulate_refuses_an_empty_t_eval_with_a_clear_message():
    """An empty t_eval failed inside numpy (zero-size min), not in validation."""
    wave = Waveform("CV", E_start=-0.3, E_vertex=0.3, scan_rate_V_s=0.1)
    with pytest.raises(ValueError, match="non-empty"):
        surface.simulate(SurfaceModel(), 1e-6, wave, t_eval=np.array([]))
