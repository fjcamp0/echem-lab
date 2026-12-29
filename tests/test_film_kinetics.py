"""Finite film with a Butler–Volmer or Marcus boundary against its closed-form limits.

Sources: Aoki, Tokuda & Matsuda 1983 (the Nernstian film), Laviron 1979 (thin limit),
Nicholson 1965 and Nicholson & Shain 1964 (semi-infinite limit), Andrieux & Savéant 1980
(Fig. 3, the film's own quasi-reversible panel), Weber & Creager 1994 (Marcus). Groups:
w = nfvτ, κ = k_s·τ, Λ = κ/√w.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse
from scipy.integrate import solve_ivp

from echemlab import films, fit, surface
from echemlab.params import Electrode, Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

T = 298.15
f = FARADAY / (GAS_CONSTANT * T)
AREA = 1e-6  # m², 1 mm²
GAMMA = 1e-9  # mol cm⁻², a thin drop-cast film
Q = FARADAY * AREA * GAMMA * surface.MOL_CM2_TO_MOL_M2  # C: nFAΓ for n = 1
V = 0.1


def _film(w, kappa=None, v=V, alpha=0.5, couples=None, **kw):
    """One-couple film at w = nfvτ with κ = k_s·τ (None: Nernstian)."""
    tau = w / (f * v)
    if couples is None:
        ks = math.inf if kappa is None else kappa / tau
        couples = (SurfaceCouple(ks_s=ks, alpha=alpha),)
    return SurfaceModel(couples=couples, Gamma_mol_cm2=GAMMA, tau_film_s=tau, **kw)


def _forward(res):
    """Anodic peak (height, potential, FWHM) of the first sweep, parabola-refined."""
    n = len(res.time) // 2
    E, i = res.potential[:n], res.current[:n]
    k = int(np.argmax(i))
    x, y = E[k - 1 : k + 2], i[k - 1 : k + 2]
    a, b, c = np.polyfit(x - x[1], y, 2)
    xe = -b / (2 * a)
    above = np.flatnonzero(i >= i[k] / 2)
    return c + b * xe + a * xe * xe, x[1] + xe, E[above[-1]] - E[above[0]]


def _peaks(res):
    """Anodic and cathodic peak (potential, current) of one cycle, parabola-refined."""
    half = len(res.time) // 2
    out = []
    for k in (int(np.argmax(res.current[: half + 1])), half + int(np.argmin(res.current[half:]))):
        x, y = res.potential[k - 1 : k + 2], res.current[k - 1 : k + 2]
        a, b, c = np.polyfit(x - x[1], y, 2)
        xe = -b / (2 * a)
        out.append((x[1] + xe, c + b * xe + a * xe * xe))
    return out


# ------------------------------------------------------------- 1. Nernstian limit
@pytest.mark.parametrize("w", [0.25, 1.0, 25.0])
def test_fast_boundary_is_todays_nernstian_film(w):
    """κ = 1e8: the series conductance g_eff → g0, so the curve is _film's to ≤ 1e-4 of i_p
    (measured ≤ 2e-7). The Aoki eq. (14) tests of test_surface then cover it."""
    wave = Waveform("CV", -0.4, 0.4, V)
    ref = surface.simulate(_film(w), AREA, wave, points_per_volt=1000).current
    kin = surface.simulate(_film(w, 1e8), AREA, wave, points_per_volt=1000).current
    assert np.max(np.abs(kin - ref)) < 1e-4 * np.abs(ref).max()


def test_fast_boundary_chain_is_todays_nernstian_chain_film():
    """Two couples, both κ = 1e8: the k-field film equals the one-field Nernstian chain."""
    wave = Waveform("CV", -0.4, 0.8, V)
    tau = 1.0 / (f * V)
    e0s = (0.0, 0.35)
    nern = SurfaceModel(couples=tuple(SurfaceCouple(E0=e) for e in e0s), tau_film_s=tau)
    kin = replace(nern, couples=tuple(SurfaceCouple(E0=e, ks_s=1e8 / tau) for e in e0s))
    a = surface.simulate(nern, AREA, wave, points_per_volt=1000).current
    b = surface.simulate(kin, AREA, wave, points_per_volt=1000).current
    assert np.max(np.abs(a - b)) < 1e-4 * np.abs(a).max()


# ------------------------------------------------------------- 2. thin limit
@pytest.mark.parametrize("m", [0.1, 1.0, 10.0])
def test_thin_film_is_the_kinetic_layer(m):
    """w = 1e-4: the film is uniform, so it is Laviron's layer with the same k_s and α
    (O(w) correction; ≤ 1e-3 of i_p, measured ~1.5e-5). m = k_s/(nfv)."""
    wave = Waveform("CV", -0.4, 0.4, V)
    ks = m * f * V
    layer = SurfaceModel(couples=(SurfaceCouple(ks_s=ks, alpha=0.4),), Gamma_mol_cm2=GAMMA)
    film = replace(layer, tau_film_s=1e-4 / (f * V))
    a = surface.simulate(layer, AREA, wave, points_per_volt=1000).current
    b = surface.simulate(film, AREA, wave, points_per_volt=1000).current
    assert np.max(np.abs(a - b)) < 1e-3 * np.abs(a).max()


@pytest.mark.parametrize("alpha", [0.5, 0.3])
def test_thin_irreversible_film_follows_laviron_eqs_20_21(alpha):
    """m = 0.01, w = 1e-4, anodic branch a = 1 - α: E_pa - E0' = (RT/anF)·ln(a/m) (Laviron
    1979, eq. 21 with the branch's own coefficient), |i_p| = a·nfv/e per FΓ and the exact
    width 2.45 RT/(anF)."""
    wave = Waveform("CV", -0.6, 0.6, V)
    m = 0.01
    a = 1 - alpha
    model = SurfaceModel(
        couples=(SurfaceCouple(ks_s=m * f * V, alpha=alpha),),
        Gamma_mol_cm2=GAMMA,
        tau_film_s=1e-4 / (f * V),
    )
    ip, Ep, width = _forward(surface.simulate(model, AREA, wave, points_per_volt=20000))
    assert Ep == pytest.approx(math.log(a / m) / (a * f), abs=3e-4)
    assert ip == pytest.approx(a * f * V * Q / math.e, rel=4e-3)  # layer itself: 2.5e-3
    assert width == pytest.approx(2.45 / (a * f), rel=5e-3)


def test_thin_irreversible_separation_slope():
    """Thin, totally irreversible: dΔE_p/d ln v = (RT/nF)(1/α + 1/(1 - α)) (each branch moves
    by RT/(a_j nF) per ln v)."""
    alpha, ks, tau = 0.4, 1e-3, 1e-5
    seps = []
    for v in (0.1, 1.0):
        model = SurfaceModel(couples=(SurfaceCouple(ks_s=ks, alpha=alpha),),
                             Gamma_mol_cm2=GAMMA, tau_film_s=tau)  # fmt: skip
        (ea, _), (ec, _) = _peaks(
            surface.simulate(model, AREA, Waveform("CV", -0.8, 0.8, v), points_per_volt=4000)
        )
        seps.append(ea - ec)
    slope = (seps[1] - seps[0]) / math.log(10)
    assert slope == pytest.approx((1 / alpha + 1 / (1 - alpha)) / f, rel=2e-3)


# ------------------------------------------------------------- 3. slow interface
def test_slow_interface_keeps_any_film_uniform():
    """κ·max B ≪ 1 over a fixed window (κ = 1e-4, E0' ± 0.15 V, α = ½: κB_max ≈ 2e-3) keeps
    the film uniform to O(κB_max) at w = 25: the layer with the same k_s to ≤ 1e-2 of i_p."""
    w, kappa = 25.0, 1e-4
    wave = Waveform("CV", -0.15, 0.15, V)
    film = _film(w, kappa)
    layer = replace(film, tau_film_s=None)
    # sampled currents: at κ = 1e-4 the interval average of either path carries the
    # solver's state error over each 0.25 mV bin (~2 % of i_p here, layer and film alike);
    # the film on the core (its old path retired), per FΓ as the layer's
    t = np.linspace(0, surface.duration(wave), 2401)
    a = surface._kinetic_layer(layer, wave, t, average=False)
    b = films.simulate(film, AREA, wave, t_eval=t, average=False).current / Q
    assert np.max(np.abs(a - b)) < 1e-2 * np.abs(a).max()


# ------------------------------------------------------------- 4. semi-infinite limit
# Nicholson 1965 (Anal. Chem.) Table I, recomputed here without rounding:
# α = 0.5, start 6.5 RT/F before E0', switch 141 mV past it, one cycle.
NICHOLSON_OURS_MV = {3.0: 67.4, 1.0: 83.2, 0.5: 104.4}


@pytest.mark.parametrize("psi", sorted(NICHOLSON_OURS_MV))
def test_thick_film_follows_nicholson_working_curve(psi):
    """w = 2000 (the cycle's diffusion length ≈ 0.12 d), Λ = κ/√w = ψ√π: n·ΔE_p within
    1 mV of Nicholson's working curve (Table I recomputed; the printed one rounds up)."""
    w = 2000.0
    kappa = psi * math.sqrt(math.pi) * math.sqrt(w)
    wave = Waveform("CV", -6.5 / f, 0.141, V)
    res = surface.simulate(_film(w, kappa), AREA, wave, points_per_volt=10000)
    (ea, _), (ec, _) = _peaks(res)
    assert (ea - ec) * 1e3 == pytest.approx(NICHOLSON_OURS_MV[psi], abs=1.0)


@pytest.mark.parametrize("alpha", [0.5, 0.35])
def test_thick_irreversible_film_follows_nicholson_shain(alpha):
    """Λ = 0.01, w = 2000, LSV from the pure reduced film, branch a = 1 - α: in film units
    (c* = Γ/d, D = d²/τ, c*√D = Γ/√τ) |i_p| = 0.4958·nFAΓ·√(a·nfv/τ) and
    E_p - E0' = (RT/anF)·[0.780 + ln(√(a·w)/κ)] (Nicholson & Shain 1964, eq. 50, Table III)."""
    w, lam = 2000.0, 0.01
    kappa = lam * math.sqrt(w)
    model = _film(w, kappa, alpha=alpha)
    a = 1 - alpha
    wave = Waveform("LSV", -0.4, 0.8, V)
    res = surface.simulate(model, AREA, wave, points_per_volt=10000)
    k = int(np.argmax(res.current))
    x, y = res.potential[k - 1 : k + 2], res.current[k - 1 : k + 2]
    pa, pb, pc = np.polyfit(x - x[1], y, 2)
    xe = -pb / (2 * pa)
    ip, Ep = pc + pb * xe + pa * xe * xe, x[1] + xe
    assert ip == pytest.approx(0.4958 * Q * math.sqrt(a * f * V / model.tau_film_s), rel=3e-3)
    assert Ep == pytest.approx((0.780 + math.log(math.sqrt(a * w) / kappa)) / (a * f), abs=1e-3)


# ------------------------------------------------------------- 5. Andrieux & Savéant Fig. 3
# Our numerical solution (implicit finite volumes, converged to 1e-4) of eqs. R7–R10 of
# Andrieux and Savéant (J. Electroanal. Chem. 1980), which agrees approximately with their
# Fig. 3: W = √w = 10.4, α = 0.5 (assumed: the paper states none),
# ξ = -F(E - E0)/RT from -15 to +15 and back, current i/(SFc⁰√(FDv/RT)), cathodic positive.
ANDRIEUX_FIG3 = {  # Λ: (forward peak, its ξ, reverse peak)
    1.0: (0.407, 2.0, -0.312),
    0.1: (0.356, 5.5, -0.228),
    0.01: (0.351, 10.1, -0.163),
}


@pytest.mark.parametrize("lam", sorted(ANDRIEUX_FIG3))
def test_andrieux_saveant_fig3_right(lam):
    """Shape check against Fig. 3 right, mirrored to an oxidation (α = ½ is symmetric):
    peaks within 0.01 in their normalisation, forward peak position within 0.2 RT/F."""
    W = 10.4
    w = W * W
    model = _film(w, lam * W)
    wave = Waveform("CV", -15 / f, 15 / f, V)
    res = surface.simulate(model, AREA, wave, points_per_volt=10000)
    scale = Q * math.sqrt(f * V / model.tau_film_s)  # F·S·c⁰·√(D f v), c⁰√D = Γ/√τ
    (ea, ia), (_, ic) = _peaks(res)
    fwd, xi, rev = ANDRIEUX_FIG3[lam]
    assert ia / scale == pytest.approx(fwd, abs=0.01)
    assert f * ea == pytest.approx(xi, abs=0.2)
    assert ic / scale == pytest.approx(rev, abs=0.01)


# ------------------------------------------------------------- 6. charge
def test_slow_full_cycle_moves_the_whole_film_and_back():
    """w = 0.01, m = 100: forward charge nFAΓ to 1e-4, and the cycle's net charge → 0."""
    w, m = 0.01, 100.0
    model = _film(w, m * w)
    wave = Waveform("CV", -0.4, 0.4, V)
    res = surface.simulate(model, AREA, wave, points_per_volt=4000)
    half = surface.duration(wave) / 2
    fwd = res.time <= half
    q_fwd = np.trapezoid(res.current[fwd], res.time[fwd])
    q_all = np.trapezoid(res.current, res.time)
    assert q_fwd == pytest.approx(Q, rel=1e-4)
    assert abs(q_all) < 1e-4 * Q


def test_thick_film_forward_charge_matches_the_nernstian_film():
    """w = 25: only part of the film is reached; κ = 1e8 gives today's fraction to 1e-4."""
    wave = Waveform("CV", -0.4, 0.4, V)
    half = surface.duration(wave) / 2
    charges = []
    for kappa in (None, 1e8):
        res = surface.simulate(_film(25.0, kappa), AREA, wave, points_per_volt=2000)
        fwd = res.time <= half
        charges.append(np.trapezoid(res.current[fwd], res.time[fwd]))
    assert charges[0] < 0.9 * Q
    assert charges[1] == pytest.approx(charges[0], rel=1e-4)


def test_distant_chain_is_two_independent_films():
    """E0′ 0.6 V apart: the two-couple film is the sum of two one-couple films (≤ 1e-4)."""
    wave = Waveform("CV", -0.5, 1.1, V)
    tau = 1.0 / (f * V)
    one = [SurfaceCouple(E0=0.0, ks_s=1.0), SurfaceCouple(E0=0.6, ks_s=1.0, alpha=0.4)]
    chain = SurfaceModel(couples=tuple(one), Gamma_mol_cm2=GAMMA, tau_film_s=tau)
    c = surface.simulate(chain, AREA, wave, points_per_volt=1000).current
    parts = sum(
        surface.simulate(replace(chain, couples=(cp,)), AREA, wave, points_per_volt=1000).current
        for cp in one
    )
    assert np.max(np.abs(c - parts)) < 1e-4 * np.abs(c).max()


def _full_state_reference(model, wave, t, n=400):
    """Independent solution: all k + 1 states on a vertex-centred uniform grid, the rate law
    acting on the electrode node itself (no series-conductance elimination, no deviation
    variables, no reduction), integrated in the fractions x."""
    tau, k = model.tau_film_s, len(model.couples)
    S = k + 1
    h = 1.0 / (n - 1)
    vol = np.full(n, h)
    vol[0] = vol[-1] = h / 2
    main = np.r_[-1.0, -2.0 * np.ones(n - 2), -1.0]
    L = sparse.diags(1 / vol) @ sparse.diags([main, np.ones(n - 1), np.ones(n - 1)], [0, 1, -1])
    L_all = sparse.block_diag([L / (h * tau)] * S, format="csc")
    nf = np.array([c.n for c in model.couples]) * f
    e0 = np.array([c.E0 for c in model.couples])
    ks = np.array([c.ks_s for c in model.couples])
    al = np.array([c.alpha for c in model.couples])

    def rates(E, x0):
        arg = nf[:, None] * (np.atleast_1d(E)[None] - e0[:, None])
        return ks[:, None] * (
            np.exp((1 - al[:, None]) * arg) * x0[:-1] - np.exp(-al[:, None] * arg) * x0[1:]
        )

    def rhs(tt, y, ea, ta, sl):
        dy = (L_all @ y).reshape(S, n)
        r = rates(ea + sl * (tt - ta), y.reshape(S, n)[:, :1])[:, 0]
        prod = np.zeros(S)
        prod[:-1] -= r
        prod[1:] += r
        dy[:, 0] += prod / vol[0]
        return dy.ravel()

    corner = np.repeat(np.arange(S) * n, S), np.tile(np.arange(S) * n, S)
    pattern = L_all + sparse.csc_matrix((np.ones(S * S), corner), shape=(S * n, S * n))
    p0 = surface._nernst_fractions(model, np.array([wave.E_start]))[0]
    y = np.repeat(p0, n).astype(float)
    out = np.zeros_like(t)
    segs = surface._segments(wave)
    for (t0, t1, ea, sl), sel in zip(segs, surface._segment_masks(segs, t)):
        sol = solve_ivp(rhs, (t0, t1), y, method="BDF", jac_sparsity=pattern,
                        args=(ea, t0, sl), rtol=1e-9, atol=1e-13, dense_output=True,
                        max_step=0.002 / abs(sl))  # fmt: skip
        if sel.any():
            x0 = sol.sol(t[sel]).reshape(S, n, -1)[:, 0]
            r = rates(ea + sl * (t[sel] - t0), x0)
            out[sel] = np.array([c.n for c in model.couples], float) @ r
        y = sol.sol(t1)
    return out


@pytest.mark.slow
@pytest.mark.parametrize("e0s", [(0.0, 0.05), (0.05, -0.05)], ids=["overlapping", "inverted"])
def test_kinetic_chain_matches_a_full_state_reference(e0s):
    """Where k fields are needed (overlapping and inverted E0′, κ = 1, w = 1): the engine
    equals an independent full-state finite-volume solution to ≤ 1e-3 of i_p (measured
    5e-5, the engine's own grid; the reference moves 3e-8 from 400 to 1600 nodes). The
    engine is the core's film block (the old `_kinetic_film` is retired)."""
    tau = 1.0 / (f * V)
    model = SurfaceModel(couples=tuple(SurfaceCouple(E0=e, ks_s=1 / tau) for e in e0s),
                         Gamma_mol_cm2=GAMMA, tau_film_s=tau)  # fmt: skip
    wave = Waveform("CV", -0.35, 0.4, V)
    t = np.linspace(0, surface.duration(wave), 1501)
    eng = films.simulate(model, AREA, wave, t_eval=t).current / Q
    ref = _full_state_reference(model, wave, t)
    assert np.max(np.abs(eng - ref)) < 1e-3 * np.abs(ref).max()


@pytest.mark.parametrize("e0s", [(0.0, 0.05), (0.05, -0.05)], ids=["overlapping", "inverted"])
def test_all_state_fields_keep_the_total_uniform_and_positive(e0s):
    """Carrying all k + 1 fields (the all-state layout): Σ of the deviations stays 0 to
    1e-10 in every cell, every fraction stays ≥ 0, and the current equals the k-field one
    (1e-6), both solved here on surface._KineticFilm (mixed.py's film; the integrator
    `_kinetic_film` that ran the k-field one is retired)."""
    tau = 1.0 / (f * V)
    model = SurfaceModel(couples=tuple(SurfaceCouple(E0=e, ks_s=1 / tau) for e in e0s),
                         Gamma_mol_cm2=GAMMA, tau_film_s=tau)  # fmt: skip
    wave = Waveform("CV", -0.35, 0.4, V)
    t = np.linspace(0, surface.duration(wave), 751)

    def solve(fields):
        """(sampled current per FΓ, worst |Σ D|, lowest fraction) with `fields` fields."""
        film = surface._KineticFilm(model, wave, fields=fields)
        y = np.zeros(film.fields * film.m)
        out = np.zeros_like(t)
        segs = surface._segments(wave)
        worst_sum, lowest = 0.0, 1.0
        for (t0, t1, e0, sl), sel in zip(segs, surface._segment_masks(segs, t)):
            sol = solve_ivp(lambda tt, yy: film.rhs(e0 + sl * (tt - t0), sl, yy), (t0, t1), y,
                            method="BDF",
                            jac=lambda tt, yy: film.boundary_jac(e0 + sl * (tt - t0)),
                            rtol=1e-8, atol=1e-13, dense_output=True,
                            max_step=surface.peak_scale_V(model) / (8 * V))  # fmt: skip
            D = sol.sol(t[sel]).reshape(film.fields, film.m, -1)
            if fields == 3:
                worst_sum = max(worst_sum, float(np.abs(D.sum(axis=0)).max()))
                for j, tj in enumerate(t[sel]):
                    p = film.equilibrium(e0 + sl * (tj - t0))[0]
                    lowest = min(lowest, float((p[:, None] + D[:, :, j]).min()))
            out[sel] = film.current(e0 + sl * (t[sel] - t0), D[:, 0])
            y = sol.sol(t1)
        return out, worst_sum, lowest

    out, worst_sum, lowest = solve(3)
    assert worst_sum < 1e-10
    assert lowest > -1e-10
    ref = solve(None)[0]
    assert np.max(np.abs(out - ref)) < 1e-6 * np.abs(ref).max()


def test_general_coupling_equals_the_one_couple_closed_form():
    """The chain path (N = M⁻¹ by a cancellation-free solve) equals the closed form
    g0·Q/(g0 + κB) and its E-derivative, also beyond the exponent cap, where a plain LU of
    g0·I - Q lost g0 and broke conservation."""
    model = _film(1.0, couples=(SurfaceCouple(ks_s=50.0, alpha=0.3),))
    film = surface._KineticFilm(model, Waveform("CV", -0.3, 0.3, V))
    E = np.array([-0.3, -0.01, 0.0, 0.2, 2.5])  # 2.5 V: beyond EXP_CAP
    G1, dG1 = film.coupling(E, derivative=True)
    G2, dG2 = film._coupling_general(*film.factors(E), derivative=True)
    assert np.allclose(G1, G2, rtol=1e-10, atol=1e-12 * film.g0)
    assert np.allclose(dG1, dG2, rtol=1e-8, atol=1e-10 * np.abs(dG1).max())
    # flux of a deviation never exceeds the first-cell conductance (series resistances)
    assert np.all(np.abs(film.reduce(G1)) <= film.g0 * (1 + 1e-12))


def test_chain_coupling_conserves_and_tends_to_the_dirichlet_film():
    """Three couples from -3 V to +3 V (far beyond the cap): every column of G_eff sums to 0
    (the boundary creates no material), and with every κB ≫ g0 a sum-zero deviation d
    gives the Dirichlet flux -g0·d."""
    couples = (SurfaceCouple(ks_s=1e3), SurfaceCouple(E0=0.2, ks_s=1e3, alpha=0.3),
               SurfaceCouple(E0=-0.1, ks_s=1e3, alpha=0.6))  # fmt: skip
    film = surface._KineticFilm(_film(1.0, couples=couples), Waveform("CV", -0.3, 0.3, V))
    E = np.linspace(-3.0, 3.0, 61)
    G, dG = film.coupling(E, derivative=True)
    assert np.all(np.isfinite(G)) and np.all(np.isfinite(dG))
    assert np.abs(G.sum(axis=1)).max() < 1e-12 * film.g0
    d = np.array([0.3, -0.1, -0.5, 0.3])
    far = np.abs(E) > 1.5  # every couple's κB ≥ e^(α·nf·1.2)·κ ≫ g0 there
    assert np.allclose(G[far] @ d, -film.g0 * d, rtol=0, atol=1e-6 * film.g0)


# ------------------------------------------------------------- 8. Marcus
def test_large_lambda_marcus_film_approaches_butler_volmer_half():
    """λ → ∞ is Butler–Volmer with α = ½, with an error ~1/λ: from 20 to 100 eV the largest
    difference falls by about 5× (≥ 3.5× asserted) and is < 1e-2 of i_p at 100 eV."""
    wave = Waveform("CV", -0.3, 0.3, V)
    bv = surface.simulate(_film(1.0, 1.0), AREA, wave, points_per_volt=1000).current
    errs = []
    for lam in (20.0, 100.0):
        cp = (SurfaceCouple(ks_s=1.0 / _film(1.0).tau_film_s, lambda_eV=lam),)
        mh = surface.simulate(_film(1.0, couples=cp), AREA, wave, points_per_volt=1000).current
        errs.append(np.max(np.abs(mh - bv)) / np.abs(bv).max())
    assert errs[0] / errs[1] > 3.5
    assert errs[1] < 1e-2


def test_thin_marcus_film_is_the_marcus_layer():
    """w = 1e-4, λ = 0.5 eV, m = 1: the Marcus layer of Weber & Creager to ≤ 1e-3 of i_p
    (the layer's rate itself is checked against direct quadrature in test_surface)."""
    wave = Waveform("CV", -0.5, 0.5, V)
    layer = SurfaceModel(couples=(SurfaceCouple(ks_s=f * V, lambda_eV=0.5),), Gamma_mol_cm2=GAMMA)
    film = replace(layer, tau_film_s=1e-4 / (f * V))
    a = surface.simulate(layer, AREA, wave, points_per_volt=1000).current
    b = surface.simulate(film, AREA, wave, points_per_volt=1000).current
    assert np.max(np.abs(a - b)) < 1e-3 * np.abs(a).max()


# ------------------------------------------------------------- 9. behind R_u
@pytest.mark.parametrize("w", [1e-3, 1.0, 25.0])
def test_fast_boundary_behind_ru_is_todays_ohmic_film(w):
    """κ = 1e8 behind R_u = 300 Ω with C_dl: the Nernstian film behind R_u (_ohmic_film) to
    ≤ 1e-5 of i_p."""
    wave = Waveform("CV", -0.4, 0.6, 1.0)
    kw = dict(points_per_volt=1000, Cdl_F=1e-7)
    a = surface.simulate(_film(w, v=1.0, Ru_ohm=300.0), AREA, wave, **kw).current
    b = surface.simulate(_film(w, 1e8, v=1.0, Ru_ohm=300.0), AREA, wave, **kw).current
    assert np.max(np.abs(a - b)) < 1e-5 * np.abs(a).max()


@pytest.mark.parametrize("m", [0.1, 3.0])
def test_thin_kinetic_film_behind_ru_is_the_kinetic_layer_behind_ru(m):
    """w = 1e-4 behind R_u = 2 kΩ: Roullier & Laviron's kinetic layer (_ohmic_layer) with
    the same k_s, α, R_u and C_dl to ≤ 1e-3 of i_p."""
    v = 1.0
    wave = Waveform("CV", -0.5, 0.5, v)
    layer = SurfaceModel(couples=(SurfaceCouple(ks_s=m * f * v, alpha=0.4),),
                         Gamma_mol_cm2=GAMMA, Ru_ohm=2000.0)  # fmt: skip
    film = replace(layer, tau_film_s=1e-4 / (f * v))
    a = surface.simulate(layer, AREA, wave, points_per_volt=1000, Cdl_F=1e-7).current
    b = surface.simulate(film, AREA, wave, points_per_volt=1000, Cdl_F=1e-7).current
    assert np.abs(a).max() * 2000.0 > 1e-3  # a real drop: > 1 mV
    assert np.max(np.abs(a - b)) < 1e-3 * np.abs(a).max()


# ------------------------------------------------------------- 10. fit round trip
ELECTRODE = Electrode(geometry="planar", area_mm2=AREA * 1e6)


@pytest.mark.slow
def test_fit_recovers_film_kinetics_and_reports_the_ks_ru_correlation():
    """Four scan rates spanning w = 0.3–30 with m = k_s/(nfv) = 1 at 0.1 V/s: Γ, E0′, τ, k_s
    and α come back within 2 % from starts 15–20 % off (measured ≤ 5e-8). With R_u also free
    (the two fast sweeps, a few rounds) the k_s–R_u correlation is reported (asserted
    present, not small; 0.99 measured), and the card names κ and Λ_f."""
    tau = 0.3 / (f * 0.01)
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.05, ks_s=f * 0.1, alpha=0.45),),
                         Gamma_mol_cm2=GAMMA, tau_film_s=tau)  # fmt: skip
    sweeps = []
    for v in (0.01, 0.1, 0.3, 1.0):
        wave = Waveform("CV", E_start=-0.35, E_vertex=0.45, scan_rate_V_s=v)
        sim = surface.simulate(truth, AREA, wave, points_per_volt=100)
        sweeps.append(fit.Sweep(f"{v} V/s", sim.potential, sim.current, wave, sim.time))
    start = replace(truth, Gamma_mol_cm2=1.15 * GAMMA, tau_film_s=0.85 * tau,
                    couples=(SurfaceCouple(E0=0.045, ks_s=1.2 * f * 0.1, alpha=0.5),))  # fmt: skip
    keys = ["S.Gamma", "ET1.E0", "S.tau_film", "ET1.ks", "ET1.alpha"]
    out = fit.fit_sweeps(sweeps, start, ELECTRODE, keys, workers=1, time_limit_s=600.0)
    assert out.success
    for key in keys:
        assert out.values[key] == pytest.approx(truth.get(key), rel=0.02), key
    assert "Butler–Volmer boundary" in out.model["regime"]
    groups = out.model["film_groups"]["0.1 V/s"]
    assert groups["kappa"][0] == pytest.approx(out.values["ET1.ks"] * out.values["S.tau_film"])
    with_ru = replace(start, Ru_ohm=50.0)
    out_ru = fit.fit_sweeps(sweeps[2:], with_ru, ELECTRODE, [*keys, "S.Ru_ohm"], workers=1,
                            max_evaluations=2, time_limit_s=600.0)  # fmt: skip
    assert "S.Ru_ohm" in out_ru.correlation["ET1.ks"]


# ------------------------------------------------------------- interface
def test_kinetic_film_validates_describes_itself_and_keeps_its_keys():
    """A finite ks on a film is now a model (ET.ks = k⁰/d, fit.yaml keys unchanged);
    interactions, dispersion and the square stay refused; the card names the boundary and
    the record carries w, κ and Λ_f."""
    model = _film(4.0, 2.0, alpha=0.4)
    model.validate()
    assert model.param_keys() == [  # S.tau_ratio: D(θ), fixed unless freed
        "S.Gamma", "ET1.E0", "ET1.ks", "ET1.alpha", "S.tau_film", "S.tau_ratio"
    ]  # fmt: skip
    card = surface.describe(model)
    assert card["regime"] == (
        "finite film (Aoki 1983), Butler–Volmer boundary (Andrieux & Savéant 1980)"
    )
    text = " ".join(card["assumptions"])
    assert "k_s = k⁰/d" in text and "Nernstian electrode/film" not in text
    assert "Nernstian electrode/film" in " ".join(surface.describe(_film(4.0))["assumptions"])
    res = surface.simulate(model, AREA, Waveform("CV", -0.3, 0.3, V), points_per_volt=200)
    groups = res.metadata["film_groups"]
    assert groups["w"][0] == pytest.approx(4.0)
    assert groups["kappa"][0] == pytest.approx(2.0)
    assert groups["Lambda_f"][0] == pytest.approx(2.0 / 2.0)  # κ/√w for w > 1
    assert surface.film_groups(_film(0.25, 0.1), Waveform("CV", -0.3, 0.3, V))["Lambda_f"][
        0
    ] == pytest.approx(0.4)  # κ/w for w < 1
    assert "film_groups" not in surface.simulate(_film(4.0), AREA, Waveform("CV", -0.3, 0.3, V),
                                                 points_per_volt=200).metadata  # fmt: skip
    marcus = _film(4.0, couples=(SurfaceCouple(ks_s=1.0, lambda_eV=0.8),))
    marcus.validate()
    assert "ET1.lambda_eV" in marcus.param_keys()
    assert "Marcus–Hush–Chidsey boundary" in surface.describe(marcus)["regime"]
    for bad, message in (
        (replace(model, lam=0.3, beta=0.1), "no interactions or dispersion"),
        (replace(model, sigma_E0_V=0.02), "no interactions or dispersion"),
        (replace(model, square=surface.SurfaceSquare()), "square scheme"),
    ):
        with pytest.raises(ValueError, match=message):
            bad.validate()
    behind = replace(model, Ru_ohm=100.0)
    behind.validate()
    assert any("electrode boundary is at E - i·R_u" in a
               for a in surface.describe(behind)["assumptions"])  # fmt: skip


def test_film_grid_can_refine_both_faces_for_an_outer_face_loss():
    """The graded grid mirrored about ξ = ½ (same first cell at each face), for a film that
    loses material at its outer face; the default stays fine at the electrode only, as the
    other films use it."""
    h, xc = surface._film_grid(25.0, outer=True)
    assert h.sum() == pytest.approx(1.0, abs=1e-14)
    assert np.allclose(h, h[::-1]) and h[0] == h[-1] < 5e-3
    assert np.all(np.diff(xc) > 0)
    h1, _ = surface._film_grid(25.0)
    assert h1[0] == h[0] and h1.max() > 10 * h1[0]  # coarse away from the electrode


def test_drained_intermediate_keeps_its_symmetry_and_no_current_at_rest():
    """E0′ = (+3, -3) V, E = 0 V, every k_s = 1 s⁻¹, τ = 1 s. The middle state
    drains both ways at equal rate, so its column of G_eff is (g0/2, -g0, g0/2), and a
    symmetric deviation (-0.1, 0.2, -0.1) gives no current. A net-rate Thomas solve
    cancelled in its right-hand side and returned (g0, -g0, 0): -80 FΓ/s from rest."""
    pair = (SurfaceCouple(E0=3.0, ks_s=1.0), SurfaceCouple(E0=-3.0, ks_s=1.0))
    model = SurfaceModel(couples=pair, tau_film_s=1.0)
    film = surface._KineticFilm(model, Waveform("CV", -0.1, 0.1, V))
    G, _ = film.coupling(np.array([0.0]))
    g0 = film.g0
    assert np.allclose(G[0][:, 1], [g0 / 2, -g0, g0 / 2], rtol=1e-12)
    current = film.current(np.array([0.0]), np.array([[-0.1], [0.2]]))
    assert abs(current[0]) < 1e-12 * g0


def test_negligible_ru_keeps_the_film_groups():
    """A drop below OHMIC_NEGLIGIBLE runs the film at E; the record still
    carries w, κ and Λ_f."""
    model = _film(4.0, 2.0, Ru_ohm=1e-9)
    res = surface.simulate(model, AREA, Waveform("CV", -0.3, 0.3, V), points_per_volt=200)
    assert "ohmic_drop" in res.metadata
    assert res.metadata["film_groups"]["kappa"][0] == pytest.approx(2.0)


@pytest.mark.parametrize(
    "rates, e0s",
    [((1e18, 1.0), (0.0, 0.0)), ((1.0, 1.0), (3.0, -3.0)), ((1e3, 1e-3, 10.0), (0.0, 0.2, -0.1))],
    ids=["fast-slow", "drained", "three"],
)
def test_chain_coupling_derivative_matches_finite_differences(rates, e0s):
    """dG_eff/dE of a chain (Jacobian of the film behind R_u) against
    central differences over -0.4…0.4 V, including a 1e18 against 1 s⁻¹ chain, where
    g0²·N·dQ·N cancelled (di/dE 127 instead of 388)."""
    couples = tuple(SurfaceCouple(E0=e, ks_s=k) for e, k in zip(e0s, rates))
    film = surface._KineticFilm(SurfaceModel(couples=couples, tau_film_s=1.0),
                                Waveform("CV", -0.1, 0.1, V))  # fmt: skip
    E = np.linspace(-0.4, 0.4, 17)
    h = 1e-6
    _, dG = film.coupling(E, derivative=True)
    numeric = (film.coupling(E + h)[0] - film.coupling(E - h)[0]) / (2 * h)
    scale = np.abs(numeric).max(axis=(1, 2), keepdims=True) + film.g0 * 1e-9
    assert np.all(np.abs(dG - numeric) <= 1e-5 * scale)
