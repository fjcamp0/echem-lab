"""Finite film with loss to solution: mixed.FilmBlock.

Closed-form, limit and independent tests 1–9 (the numbered sections below) for a finite
film with loss to solution (film + dissolution). In a film a dissolving state's activity is
its fraction at the outer face; the layer (LawLayerBlock) keeps unit activity. Currents are
compared averaged on both sides, as for mixed models and films elsewhere.
"""

import math
from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from echemlab import films, mixed, solution, surface
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.mixed import Dissolution, Exchange, FilmBlock, LawLayerBlock, MixedModel
from echemlab.params import Electrode, Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

F = 96485.33212
NF = F / (8.314462618 * 298.15)
AREA_MM2 = 7.0
AREA = AREA_MM2 * 1e-6
EL = Electrode(area_mm2=AREA_MM2)
FAR = 2.5  # V: an E0' no sweep here reaches
GAMMA = 3e-10  # mol cm⁻²
G_SI = GAMMA * 1e4  # mol m⁻²
D_P = 1e-5  # cm² s⁻¹


def _inert(c_P=0.0):
    """P (what the film loses) and a spectator Q, neither reacting in the window."""
    return MechanismSpec("P", (SpeciesSpec("P", D_P, c_P), SpeciesSpec("Q", D_P, 1e-9)),
                         (ElectronTransfer("Q", "P", FAR, 1, None),))  # fmt: skip


def _one(tau, ks=math.inf, E0=0.0, gamma=GAMMA):
    """A one-couple film."""
    return SurfaceModel(couples=(SurfaceCouple(E0=E0, ks_s=ks),), Gamma_mol_cm2=gamma,
                        tau_film_s=tau)  # fmt: skip


def _chain(tau, ks=math.inf, E0=(0.2, 0.55), gamma=GAMMA):
    """The Med chain Med ⇌ Med⁺ ⇌ Med²⁺ as a film (E0' 0.2 and 0.55 V)."""
    return SurfaceModel(couples=tuple(SurfaceCouple(E0=e, ks_s=ks) for e in E0),
                        Gamma_mol_cm2=gamma, tau_film_s=tau)  # fmt: skip


def _tau(w, v=0.1, n=1):
    """τ for w = n f v τ."""
    return w / (n * NF * v)


def _ip(i):
    """Largest |i|."""
    return float(np.max(np.abs(i)))


# ------------------------------------------------------------ 1. no loss = the plain film
CASES_1 = [  # (film, window, R_u)
    (_one(_tau(0.25)), (-0.4, 0.4), 0.0),
    (_one(_tau(1.0)), (-0.4, 0.4), 0.0),
    (_one(_tau(25.0)), (-0.4, 0.4), 0.0),
    (_one(_tau(1.0), ks=0.1 / _tau(1.0)), (-0.6, 0.6), 0.0),  # κ = 0.1
    (_chain(_tau(25.0), ks=10 / _tau(25.0)), (-0.2, 0.9), 0.0),  # κ = 10
    (_chain(_tau(1.0)), (-0.2, 0.9), 0.0),
    (_one(_tau(1.0)), (-0.4, 0.4), 500.0),
    (_chain(_tau(1.0), ks=10 / _tau(1.0)), (-0.2, 0.9), 500.0),
]


E10_BOUND = 1e-5  # of i_p: the identity on one grid (was 1e-4 on the old grids)


@pytest.mark.parametrize("lay, win, R", CASES_1)
def test_1_no_loss_is_the_surface_film(lay, win, R):
    """No exchange, a spectator solution: the plain film as films.FilmLawBlock (the absolute
    block the core runs; Nernst or kinetic face, behind R_u too) on the one film grid, which
    FilmBlock shares, to E10_BOUND, 1e-5 of i_p (mixed.simulate runs the deviation form on
    most rows). The thin fast film without loss at R_u 0 (w ≤ 1e-2), which the absolute
    block missed by ≤ 7.2e-5, is test_film_dissolution_dev's identity with the plain
    deviation film (3e-6)."""
    w = Waveform("CV", E_start=win[0], E_vertex=win[1], scan_rate_V_s=0.1)
    t = np.linspace(0, surface.duration(w), 401)
    cdl = 1e-6 if R else 0.0
    a = mixed.simulate(MixedModel(_inert(), lay, Ru_ohm=R), EL, w, t, Cdl_F=cdl)
    film = replace(lay, Ru_ohm=R)
    blk = films.FilmLawBlock(film, AREA, w)
    assert np.array_equal(blk.h, FilmBlock(MixedModel(_inert(), lay), AREA, w).h)
    ref = films.simulate(film, AREA, w, t_eval=t, Cdl_F=cdl, block=blk).current
    assert np.max(np.abs(a.current - ref)) < E10_BOUND * _ip(ref)
    # the content is the film's charge: Σ L_j·Γ_j changes by the charge passed
    lv = surface._cumulative_n(lay)
    np.testing.assert_allclose(a.gamma.sum(axis=1), G_SI, rtol=1e-9)
    assert a.released.shape == (len(t), 0) and a.film_profiles.shape[2] == len(lv)


def test_1_default_grids_and_zero_rates():
    """Default grids on both sides (FilmBlock outer-graded): 1e-3. k_des = 0 and k_dis = 0
    agree to 1e-9 and are the run with no exchange to 1e-6 (the extra counter state changes
    the solver's steps); k_des = 1e-8 s⁻¹ departs linearly."""
    lay = _one(_tau(1.0))
    w = Waveform("CV", E_start=-0.4, E_vertex=0.4, scan_rate_V_s=0.1)
    t = np.linspace(0, surface.duration(w), 321)
    ref = surface.simulate(lay, AREA, w, t_eval=t).current
    base = mixed.simulate(MixedModel(_inert(1e-9), lay), EL, w, t)
    assert np.max(np.abs(base.current - ref)) < 1e-3 * _ip(ref)
    zero = [
        mixed.simulate(MixedModel(_inert(1e-9), lay, (x,)), EL, w, t).current
        for x in (Exchange(1, "P", 0.0, 0.0), Dissolution(1, "P", 0.0, S0_mM=1.0))
    ]
    assert np.max(np.abs(zero[0] - zero[1])) < 1e-9 * _ip(ref)
    # one more (counter) state joins Radau's RMS norm, so the steps differ (measured 6e-8)
    assert np.max(np.abs(zero[0] - base.current)) < 1e-6 * _ip(ref)
    d1 = mixed.simulate(MixedModel(_inert(1e-9), lay, (Exchange(1, "P", 0.0, 1e-8),)), EL, w, t)
    d2 = mixed.simulate(MixedModel(_inert(1e-9), lay, (Exchange(1, "P", 0.0, 2e-8),)), EL, w, t)
    lost1, lost2 = G_SI - d1.gamma[-1].sum(), G_SI - d2.gamma[-1].sum()
    assert lost1 > 0 and lost2 == pytest.approx(2 * lost1, rel=1e-3)


# ------------------------------------------------------------ 2. τ → 0 = the layer
class _FractionLayer(LawLayerBlock):
    """The layer (LawLayerBlock) with the fraction law k_dis·(S₀·Γ_j/Γ_T - c(0)) in place of
    the unit activity: the thin limit the film must reach under the fraction law (a test
    reference only)."""

    def _dissolve(self, d, c, amount):
        """(r, dr/dΓ, dr/dc) with the activity Γ_j/Γ_T."""
        _, _, k, csat, _ = self.dis[d]
        drive = csat * amount / self.gamma - c
        if drive < 0:
            return 0.0, 0.0, 0.0
        return k * drive, k * csat / self.gamma, -k


def _thin_pair(lay_film, xs, sol, w, t, fraction=False):
    """(film run, layer run): the same model with the film and with the layer."""
    film = mixed.simulate(MixedModel(sol, lay_film, xs), EL, w, t)
    lay = replace(lay_film, tau_film_s=None)
    m = MixedModel(sol, lay, xs)
    if not fraction:
        return film, mixed.simulate(m, EL, w, t)
    blk = _FractionLayer(m, AREA, w)
    s = solution.simulate(m.solution, EL, w, t_eval=t, boundary=blk, charge=True)
    cur, _, _ = mixed._averaged(s, w)
    return film, (cur, blk.amounts(s.boundary_states), s.profiles)


THIN_TAU = _tau(1e-4)  # w = 1e-4 at 0.1 V/s


@pytest.mark.parametrize("which", ["release_S1", "release_S2_chain"])
def test_2_thin_film_is_the_layer(which):
    """w ≤ 1e-4 and Da ≤ 1e-4, ks = 10 s⁻¹ on both sides (BV): the layer releasing S1
    (one couple) or S2 (chain) to current 1e-3 of i_p, Γ_j(t) 1e-3 Γ_T0, c(0) 1e-3."""
    if which == "release_S1":
        lay = _one(THIN_TAU, ks=10.0)
        xs, win = (Exchange(1, "P", 0.0, 1.0),), (-0.4, 0.4)
    else:
        lay = _chain(THIN_TAU, ks=10.0)
        xs, win = (Exchange(2, "P", 0.0, 1.0),), (-0.2, 0.9)
    assert mixed.film_damkohler(MixedModel(_inert(), lay, xs))[0] <= 1e-4
    w = Waveform("CV", E_start=win[0], E_vertex=win[1], scan_rate_V_s=0.1)
    t = np.linspace(0, surface.duration(w), 401)
    a, b = _thin_pair(lay, xs, _inert(), w, t)
    ip = _ip(b.current)
    assert np.max(np.abs(a.current - b.current)) < 1e-3 * ip
    assert np.max(np.abs(a.gamma - b.gamma)) < 1e-3 * G_SI
    c0a, c0b = a.c_surface["P"], b.c_surface["P"]
    assert np.max(np.abs(c0a - c0b)) < 1e-3 * np.max(c0b)
    assert G_SI - b.gamma[-1].sum() > 0.2 * G_SI  # the release did act


def test_2_thin_film_dissolution_is_the_fraction_layer():
    """Dissolution of S0 (Med⁰-like, S₀ 5 µM) in the thin limit: the layer with
    the fraction law, to 1e-3; the unit-activity layer differs once S0 is partly
    oxidised (the film's rate falls with x_0, the pure solid's does not)."""
    lay = _one(THIN_TAU, ks=10.0)
    k = 1e-2  # cm/s; Da = k·S₀·τ/Γ_T0 ≈ 4e-10
    xs = (Dissolution(0, "P", k, S0_mM=5e-3),)
    w = Waveform("CV", E_start=-0.3, E_vertex=0.3, scan_rate_V_s=0.1)
    t = np.linspace(0, surface.duration(w), 301)
    a, (cur, gam, prof) = _thin_pair(lay, xs, _inert(), w, t, fraction=True)
    ip = _ip(cur)
    assert np.max(np.abs(a.current - cur)) < 1e-3 * ip
    lost = G_SI - a.gamma.sum(axis=1)
    np.testing.assert_allclose(lost, G_SI - gam.sum(axis=1), rtol=0, atol=1e-3 * lost[-1])
    np.testing.assert_allclose(a.c_surface["P"], prof["P"][:, 0], rtol=0,
                               atol=1e-3 * np.max(prof["P"][:, 0]))  # fmt: skip
    unit = mixed.simulate(MixedModel(_inert(), replace(lay, tau_film_s=None), xs), EL, w, t)
    assert G_SI - unit.gamma[-1].sum() > 1.2 * lost[-1]


def test_2_discriminating_companion():
    """w ≤ 1e-4 but Da_des = 10: the film's release is limited by its own gradient
    (Carslaw & Jaeger, slowest mode β₁² ≈ 2.04 against the layer's Da = 10), so the
    released amount at t = τ differs from the layer's by far more than 5 %."""
    tau = THIN_TAU
    lay = _one(tau, E0=-0.5)  # S1 from the start
    xs = (Exchange(1, "P", 0.0, 10.0 / tau),)
    w = Waveform("LSV", E_start=0.0, E_vertex=0.01, scan_rate_V_s=0.1)
    t = np.array([0.0, 0.5 * tau, tau, 2 * tau])
    film = mixed.simulate(MixedModel(_inert(1e-9), lay, xs), EL, w, t)
    layer = mixed.simulate(MixedModel(_inert(1e-9), replace(lay, tau_film_s=None), xs),
                           EL, w, t)  # fmt: skip
    rel_f = film.released[2, 0] / G_SI
    rel_l = (G_SI - layer.gamma[2].sum()) / G_SI
    assert abs(rel_f - rel_l) > 0.05 and rel_f == pytest.approx(1 - _radiation(10.0, 1.0),
                                                                abs=2e-3)  # fmt: skip


# ------------------------------------------------------------ 3. Carslaw & Jaeger
def _radiation(bi, t_over_tau, n_terms=200):
    """M(t)/M₀ of a slab, one face insulated, radiation (Bi) at the other (Carslaw &
    Jaeger 1959, §3.11 by symmetry): Σ 2Bi²/(β²(β² + Bi² + Bi))·exp(-β²t/τ), β tan β = Bi;
    Bi = ∞: (8/π²)·Σ exp(-(2n+1)²π²t/4τ)/(2n+1)²."""
    from scipy.optimize import brentq

    t = np.asarray(t_over_tau, float)
    out = np.zeros_like(t)
    for n in range(n_terms):
        if math.isinf(bi):
            b = (2 * n + 1) * math.pi / 2
            out += 8 / (math.pi**2 * (2 * n + 1) ** 2) * np.exp(-b * b * t)
            continue
        lo, hi = n * math.pi + 1e-12, n * math.pi + math.pi / 2 - 1e-12
        b = brentq(lambda x: x * math.tan(x) - bi, lo, hi)
        out += 2 * bi**2 / (b * b * (b * b + bi * bi + bi)) * np.exp(-b * b * t)
    return out


@pytest.mark.parametrize("bi", [0.1, 1.0, 10.0, 1e4])
def test_3_outer_release_follows_the_slab_series(bi):
    """All S1 from the start (E ≥ E0' + 0.4 V), release at Da_des = Bi: the content follows
    the slab-with-radiation series to 1e-3 of M₀; the electrode passes no current."""
    tau = 1.0
    lay = _one(tau, E0=-0.4)
    xs = (Exchange(1, "P", 0.0, bi / tau),)
    w = Waveform("LSV", E_start=0.0, E_vertex=0.3, scan_rate_V_s=0.1)
    r = mixed.simulate(MixedModel(_inert(1e-9), lay, xs), EL, w)
    m = r.gamma.sum(axis=1) / G_SI
    np.testing.assert_allclose(m, _radiation(bi, r.time / tau), rtol=0, atol=1e-3)
    np.testing.assert_allclose(r.released[:, 0] / G_SI, 1 - m, rtol=0, atol=1e-9)
    scale = F * AREA * G_SI / tau
    assert np.max(np.abs(r.current)) < 1e-6 * scale


def test_3_fraction_dissolution_follows_the_slab_series():
    """The fraction law, k_dis small (c(0) ≪ S₀·x(1)): the same series with Bi = Da_dis."""
    tau = 1.0
    lay = _one(tau, E0=0.4)  # S0 throughout
    k, s0 = 1e-6, 300.0  # cm/s, mM: Da = 1e-8·300·1/3e-6 = 1
    xs = (Dissolution(0, "P", k, S0_mM=s0),)
    da = mixed.film_damkohler(MixedModel(_inert(), lay, xs))[0]
    assert da == pytest.approx(1.0)
    w = Waveform("LSV", E_start=0.0, E_vertex=-0.3, scan_rate_V_s=0.1)
    r = mixed.simulate(MixedModel(_inert(), lay, xs), EL, w)
    m = r.gamma.sum(axis=1) / G_SI
    assert np.max(r.c_surface["P"]) < 2e-3 * s0
    np.testing.assert_allclose(m, _radiation(da, r.time / tau), rtol=0, atol=2e-3)


# ------------------------------------------------------------ 4. mass balance
def _med_film(law, tau=0.1, R=0.0, ks=math.inf):
    """Med chain film losing S2 to P by release (k_des 1 s⁻¹) or by the fraction law."""
    x = (Exchange(2, "P", 0.0, 1.0) if law == "release"
         else Dissolution(2, "P", 1e-3, S0_mM=1.0))  # fmt: skip
    return MixedModel(_inert(), _chain(tau, ks=ks), (x,), Ru_ohm=R)


@pytest.mark.parametrize("law", ["release", "dissolution"])
@pytest.mark.parametrize("R", [0.0, 500.0])
def test_4_mass_balance(law, R):
    """Three cycles past both waves: film content + Σ R_e = Γ_T0 to 1e-9 (bookkeeping),
    and film content + ∫ c_P dx = Γ_T0 to 2e-3 from the profiles alone (independent)."""
    m = _med_film(law, R=R)
    w = Waveform("CV", E_start=-0.1, E_vertex=0.85, scan_rate_V_s=0.1, n_cycles=3)
    r = mixed.simulate(m, EL, w, Cdl_F=1e-6 if R else 0.0)
    content = r.gamma.sum(axis=1)
    # (the counters ride with atol ∞, as the mixed model's charge states: measured 2e-10)
    np.testing.assert_allclose(content + r.released.sum(axis=1), G_SI, rtol=0, atol=1e-9 * G_SI)
    dissolved = np.trapezoid(r.profiles["P"], r.x, axis=1)
    np.testing.assert_allclose(content + dissolved, G_SI, rtol=0, atol=2e-3 * G_SI)
    assert content[-1] < 0.9 * G_SI  # the film did lose material
    assert np.min(r.film_profiles) > -1e-9 * G_SI


# ------------------------------------------------------------ 5. charge lost per cycle
@pytest.mark.parametrize("R", [0.0, 500.0])
def test_5_fast_release_charge_per_cycle(R):
    """Med chain film, S2 released at Da_des = 1e3, four cycles past the second wave, no
    C_dl: the net charge of each cycle, ∮ i dt from the output current, is
    F·A·(Δ Σ_j L_j·content_j + 2·ΔN_P), both from the profiles at the cycle's ends (no
    counter), to 2e-3 of the cycle's anodic charge; the forward charge falls every cycle."""
    tau = 10.0  # w ≈ 39: the film drains over cycles (τ = 0.1 s lost it all in one)
    m = MixedModel(_inert(), _chain(tau), (Exchange(2, "P", 0.0, 1e3 / tau),), Ru_ohm=R)
    n_cyc = 4
    w = Waveform("CV", E_start=-0.1, E_vertex=0.85, scan_rate_V_s=0.1, n_cycles=n_cyc)
    T = surface.duration(w)
    per = 400  # bins per cycle; cycle ends are bin edges (midpoints of the output grid)
    dt = T / (n_cyc * per)
    t = np.concatenate([[0.0], (np.arange(n_cyc * per) + 0.5) * dt, [T]])
    a = mixed.simulate(m, EL, w, t)
    ends = np.arange(n_cyc + 1) * per * dt
    b = mixed.simulate(m, EL, w, ends)
    lo = np.concatenate([t[:1], 0.5 * (t[1:] + t[:-1])])
    hi = np.concatenate([0.5 * (t[1:] + t[:-1]), t[-1:]])
    q_bin = a.current * (hi - lo)
    lv = surface._cumulative_n(m.surface)
    held = b.gamma @ lv + 2 * np.trapezoid(b.profiles["P"], b.x, axis=1)
    fwd = []
    for c in range(n_cyc):
        sel = (lo >= ends[c] - 1e-12) & (hi <= ends[c + 1] + 1e-12)
        net = q_bin[sel].sum()
        anodic = q_bin[sel][q_bin[sel] > 0].sum()
        assert net == pytest.approx(F * AREA * (held[c + 1] - held[c]), abs=2e-3 * anodic)
        fwd.append(anodic)
    assert all(np.diff(fwd) < 0)
    assert b.gamma[-1].sum() < 0.9 * G_SI


def test_5_thin_film_release_closed_form():
    """w, Da ≪ 1, Nernstian chain releasing S2: Γ_T(t) = Γ_T0·exp(-k_des ∫ p_2(E) dt) (the
    layer's release test, on the film), 2e-4."""
    k_des = 0.2
    lay = _chain(_tau(1e-3), E0=(0.0, 0.15))
    m = MixedModel(_inert(), lay, (Exchange(2, "P", 0.0, k_des),))
    w = Waveform("CV", E_start=-0.3, E_vertex=0.45, scan_rate_V_s=0.05, n_cycles=2)
    r = mixed.simulate(m, EL, w)
    p = surface._nernst_fractions(lay, r.potential)[:, 2]
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(r.time))])
    np.testing.assert_allclose(r.gamma.sum(axis=1), G_SI * np.exp(-k_des * integral), rtol=2e-4)


# ------------------------------------------------------------ 6. activity
@pytest.mark.parametrize("x0, dissolves", [(0.3, False), (0.7, True)])
def test_6_fraction_activity(x0, dissolves):
    """Bulk P at S₀/2: a film with x_0(1) < ½ is left untouched, one with x_0(1) > ½
    dissolves (the activity of a state in a film is its fraction)."""
    s0 = 1.0
    E0 = math.log(x0 / (1 - x0)) / NF  # x_0 = 1/(1 + exp(-f·E0)) = x0 at E = 0
    lay = _one(1.0, E0=E0)
    m = MixedModel(_inert(c_P=s0 / 2), lay, (Dissolution(0, "P", 1e-3, S0_mM=s0),))
    w = Waveform("LSV", E_start=0.0, E_vertex=0.002, scan_rate_V_s=0.01)
    r = mixed.simulate(m, EL, w)
    if dissolves:
        assert r.released[-1, 0] > 1e-3 * G_SI
    else:
        assert np.max(np.abs(r.released)) == 0.0
        np.testing.assert_allclose(r.gamma.sum(axis=1), G_SI, rtol=1e-12)


def test_6_drive_vanishes_at_the_fraction_equilibrium():
    """FilmBlock.outer: no loss at c(0) = S₀·x_j(1) (with x_j(1) = the last cell when the
    flux is 0), loss just below it, none above it."""
    s0 = 2.0
    m = MixedModel(_inert(), _one(1.0), (Dissolution(0, "P", 1e-3, S0_mM=s0),))
    blk = FilmBlock(m, AREA, Waveform("CV", E_start=-0.2, E_vertex=0.2, scan_rate_V_s=0.1))
    z = blk.initial(-0.2, np.zeros(2))
    xm = z[blk.rowsm[0]] / G_SI
    for c, sign in ((s0 * xm, 0), (s0 * xm * 0.99, 1), (s0 * xm * 1.01, 0)):
        r, _, _ = blk.outer(np.array([c, 0.0]), z)
        assert np.sign(r[0]) == sign and r[0] >= 0


def test_6_two_dissolutions_of_one_solid_are_refused_by_the_block():
    """FilmBlock.outer's two-pass switch-off is exact only with one
    dissolution per solid (MixedModel.validate); the block refuses a model that skipped it."""
    xs = (Dissolution(0, "P", 1e-3, S0_mM=1.0), Dissolution(0, "Q", 1e-3, S0_mM=1.0))
    m = MixedModel(_inert(), _one(1.0), xs)
    with pytest.raises(ValueError, match="one law per solid"):
        m.validate()
    with pytest.raises(ValueError, match="one law per solid"):
        FilmBlock(m, AREA, Waveform("CV", E_start=-0.2, E_vertex=0.2, scan_rate_V_s=0.1))


# ------------------------------------------------------------ 7. numerics
def _dense(b):
    """A Jacobian block as a dense array."""
    return np.asarray(b)


@pytest.mark.parametrize("ks", [math.inf, 2.0])
@pytest.mark.parametrize("E, c_rel", [(0.4, 0.2), (0.4, 3.0), (3.5, 0.2), (-2.5, 0.2)])
def test_7_jacobian_blocks(ks, E, c_rel):
    """Every block of FilmBlock.evaluate (dense) against central differences, below and above the
    dissolution's switch and beyond the exponent cap (E - E0' ≫ 60/nf), ≤ 1e-6."""
    lay = _chain(0.5, ks=ks)
    xs = (Exchange(2, "P", 0.0, 3.0), Dissolution(1, "Q", 1e-3, S0_mM=1.0),
          Exchange(1, "P", 0.0, 0.5))  # fmt: skip
    m = MixedModel(_inert(), lay, xs)
    blk = FilmBlock(m, AREA, Waveform("CV", E_start=-0.2, E_vertex=0.9, scan_rate_V_s=0.1))
    terms = partial(solution.dense_terms, blk)
    rng = np.random.default_rng(3)
    z = np.concatenate([G_SI * rng.uniform(0.1, 0.5, blk.n_film), np.zeros(blk.n_ex)])
    xm = z[blk.rowsm[1]] / G_SI
    c0 = np.array([0.3, c_rel * 1.0 * xm])  # Q relative to S₀·x_1(1)
    t0 = terms(0.0, E, c0, z)
    scale = lambda a: max(1.0, np.max(np.abs(a)))  # noqa: E731

    def fd(fun, x, h):
        cols = []
        for k in range(len(x)):
            xp, xm_ = x.copy(), x.copy()
            xp[k] += h[k]
            xm_[k] -= h[k]
            cols.append((fun(xp) - fun(xm_)) / (2 * h[k]))
        return np.array(cols).T

    def pack(tt):
        return np.concatenate([tt.dz, tt.flux, [tt.current]])

    hz = np.full(blk.size, 1e-6 * G_SI)
    Jz = fd(lambda zz: pack(terms(0.0, E, c0, zz)), z, hz)
    Jc = fd(lambda cc: pack(terms(0.0, E, cc, z)), c0, np.full(2, 1e-7))
    JE = fd(lambda ee: pack(terms(0.0, ee[0], c0, z)), np.array([E]), np.array([1e-7]))
    n, ns = blk.size, 2
    an_z = np.vstack([_dense(t0.dz_dz), t0.dflux_dz, t0.dcur_dz[None]])
    an_c = np.vstack([t0.dz_dc, t0.dflux_dc, t0.dcur_dc[None]])
    an_E = np.concatenate([t0.dz_dE, t0.dflux_dE, [t0.dcur_dE]])[:, None]
    for an, num in ((an_z, Jz), (an_c, Jc), (an_E, JE)):
        for rows in (slice(0, n), slice(n, n + ns), slice(n + ns, None)):
            np.testing.assert_allclose(an[rows], num[rows], rtol=0,
                                       atol=1e-6 * scale(num[rows]))  # fmt: skip


@pytest.mark.parametrize("law", ["release", "dissolution"])
def test_7_grid_and_tolerance_convergence(law, monkeypatch):
    """The film grid refined ×2 moves i_p and the released amount ≤ 1e-3; rtol ÷ 100 moves
    the current ≤ 3e-4 of i_p; every fraction ≥ -1e-9 in the base run."""
    m = _med_film(law, tau=1.0, ks=2.0)
    w = Waveform("CV", E_start=-0.1, E_vertex=0.85, scan_rate_V_s=0.1, n_cycles=2)
    t = np.linspace(0, surface.duration(w), 401)
    base = mixed.simulate(m, EL, w, t)
    tight = mixed.simulate(m, EL, w, t, numerics=Numerics(rtol=1e-10))
    ip = _ip(base.current)
    rel = base.released[-1, 0]
    assert rel > 0.05 * G_SI
    assert np.max(np.abs(tight.current - base.current)) < 3e-4 * ip
    assert np.min(base.film_profiles) > -1e-9 * G_SI
    orig = films.film_grid  # the one grid: refined ×2 (h0 and cap ÷ 2, growth √)
    monkeypatch.setattr(films, "film_grid", lambda w_max, refine=1.0: orig(w_max, 2 * refine))
    fine = mixed.simulate(m, EL, w, t)
    # the refinement reached FilmBlock's grid
    assert fine.film_profiles.shape[1] > base.film_profiles.shape[1]
    assert _ip(fine.current) == pytest.approx(ip, rel=1e-3)
    assert fine.released[-1, 0] == pytest.approx(rel, rel=1e-3)


# ------------------------------------------------------------ 8. interval average
@pytest.mark.parametrize("R", [0.0, 300.0])
def test_8_averaged_current_is_the_charge_per_bin(R):
    """Averaged current × bin = F·A·Δ(Σ_j L_j·(content_j + released_j)) per bin (the
    electrode's charge: what the film holds plus what left it, each at its level) to 1e-5
    of the range; the sampled current misses."""
    tau = 0.5
    # (into P only: Q is reduced to P at x = 0, a solution charge outside the film's)
    xs = (Exchange(2, "P", 0.0, 2.0), Dissolution(1, "P", 1e-3, S0_mM=1.0))
    m = MixedModel(_inert(), _chain(tau, ks=3.0), xs, Ru_ohm=R)
    w = Waveform("CV", E_start=-0.1, E_vertex=0.85, scan_rate_V_s=0.1, n_cycles=2)
    t = np.linspace(0, surface.duration(w), 191)
    mid = 0.5 * (t[1:] + t[:-1])
    edges = np.concatenate([t[:1], mid, t[-1:]])
    a = mixed.simulate(m, EL, w, t)
    b = mixed.simulate(m, EL, w, np.union1d(t, mid))
    at = np.isin(b.time, edges)
    lv = surface._cumulative_n(m.surface)
    lv_x = np.array([lv[x.state] for x in xs])
    held = b.gamma[at] @ lv + b.released[at] @ lv_x
    q = F * AREA * (held - held[0])
    passed = np.concatenate([[0.0], np.cumsum(a.current * np.diff(edges))])
    assert np.max(np.abs(passed - q)) < 1e-5 * np.max(np.abs(q))
    s = mixed.simulate(m, EL, w, t, average=False)
    sampled = np.concatenate([[0.0], np.cumsum(s.current * np.diff(edges))])
    assert np.max(np.abs(sampled - q)) > 1e-4 * np.max(np.abs(q))


def test_8_engine_charge_is_the_film_charge():
    """solution.simulate(charge=True) with a FilmBlock: q_B = F·A·Δ(Σ L_j·(content_j +
    released_j)) to 1e-9 (the charge hook, followed by the film)."""
    xs = (Exchange(2, "P", 0.0, 2.0),)
    m = MixedModel(_inert(), _chain(0.5, ks=3.0), xs)
    w = Waveform("CV", E_start=-0.1, E_vertex=0.85, scan_rate_V_s=0.1)
    blk = FilmBlock(m, AREA, w)
    a = solution.simulate(m.solution, EL, w, boundary=blk, charge=True)
    q = a.charge_at(a.time)[1]
    lv = surface._cumulative_n(m.surface)
    st = a.boundary_states
    held = blk.amounts(st) @ lv + 2 * st[:, blk.n_film]
    np.testing.assert_allclose(q, F * AREA * (held - held[0]), rtol=0,
                               atol=1e-9 * F * AREA * G_SI * 2)  # fmt: skip


# ------------------------------------------------------------ interface
@pytest.mark.parametrize(
    "change, msg",
    [
        (dict(Gamma_max_mol_cm2=1e-9), "no Gamma_max"),
        (dict(exchanges=(Exchange(1, "P", 1e3, 1.0),)), "only releases"),
        (dict(exchanges=(Dissolution(0, "P", 1e-3, S0_mM=1.0, reprecipitate=True),)),
         "reprecipitation onto a finite film"),
        (dict(surface=_one(1.0, ks=5.0)), None),
    ],
)  # fmt: skip
def test_validate_film(change, msg):
    """Refusals on a film (Γ_max, uptake, reprecipitation); a BV film is accepted."""
    m = replace(MixedModel(_inert(), _one(1.0)), **change)
    if msg is None:
        m.validate()
        return
    with pytest.raises(ValueError, match=msg):
        m.validate()


def test_validate_film_refuses_marcus_and_dispersion():
    """Marcus on a film in a mixed model and E0' dispersion: refused."""
    marcus = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=5.0, lambda_eV=0.8),),
                          Gamma_mol_cm2=GAMMA, tau_film_s=1.0)  # fmt: skip
    for lay in (marcus, replace(_one(1.0), sigma_E0_V=0.02)):
        with pytest.raises(ValueError):
            MixedModel(_inert(), lay).validate()


def test_keys_values_and_card():
    """ads.S.tau_film is a fit key (get, with_value, bounds); the card names the film, its
    boundary law, the outer-face exchange, the fraction law and the film's sources; the
    run's metadata carries film_groups and Da per exchange."""
    xs = (Exchange(2, "P", 0.0, 2.0), Dissolution(0, "P", 1e-3, S0_mM=1.0))
    m = MixedModel(_inert(), _chain(0.5, ks=3.0), xs)
    keys = m.param_keys()
    assert {"ads.S.Gamma", "ads.S.tau_film", "ads.ET1.ks", "ads.ET2.alpha", "X1.k_des",
            "X2.k_dis", "X2.S0"} <= set(keys)  # fmt: skip
    assert "S.Gamma_max" not in keys
    assert m.get("ads.S.tau_film") == 0.5
    assert m.with_value("ads.S.tau_film", 2.0).surface.tau_film_s == 2.0
    assert m.bounds_for("ads.S.tau_film") == surface.SURFACE_BOUNDS["tau_film"]
    card = mixed.describe(m)
    assert "finite film" in card["regime"] and "Butler–Volmer" in card["regime"]
    assert "outer face" in card["regime"]
    assert any("fraction at the outer face" in a for a in card["assumptions"])
    assert not any("unit activity of the solid" in a for a in card["assumptions"])
    assert {"aoki1983", "andrieux_saveant1980", "noyes_whitney1897"} <= set(card["cite"])
    assert mixed.film_damkohler(m) == pytest.approx([1.0, 1e-5 * 1.0 * 0.5 / G_SI])
    w = Waveform("CV", E_start=-0.1, E_vertex=0.85, scan_rate_V_s=0.1)
    r = mixed.simulate(m, EL, w, np.linspace(0, surface.duration(w), 41))
    assert r.metadata["film_groups"]["kappa"] == [1.5, 1.5]
    assert r.metadata["film_damkohler"] == pytest.approx(mixed.film_damkohler(m))
    assert r.gamma.shape == (41, 3) and r.released.shape == (41, 2)
    assert r.film_profiles.shape == (41, len(r.film_cells), 3)
    np.testing.assert_allclose(np.einsum("tcs,c->ts", r.film_profiles, r.film_widths),
                               r.gamma, rtol=1e-12)  # fmt: skip
    nern = mixed.describe(MixedModel(_inert(), _one(1.0)))
    assert "Nernstian" in nern["regime"] and "noyes_whitney1897" not in nern["cite"]


@pytest.mark.slow
@pytest.mark.parametrize(
    "tau, ks, R, v",
    [
        (1.0, 1.0, 200.0, 0.1),
        (40.0, 0.1, 500.0, 0.1),
        (1.0, 0.1, 500.0, 1.0),
        (1.0, 1.0, 500.0, 0.01),
    ],
)
def test_7_evaluations_per_cycle(tau, ks, R, v, monkeypatch):
    """A typical film (Γ 3e-9 mol cm⁻², Med chain, S2 released at 0.1 s⁻¹) behind R_u: one
    cycle takes ≤ 3× the evaluations of the same model without exchange and ≤ 20 000
    (measured 0.84–1.01×, 10 900–16 100). FilmBlock.evaluate is called once per RHS and once
    per Jacobian, as `terms` was before the block interface: counts equal to the earlier
    code's or a few below. Both forms are counted (the v 0.01 row, κ 2.6, runs
    DevFilmBlock)."""
    calls = [0]
    for cls in (FilmBlock, mixed.DevFilmBlock):

        def counted(self, *a, _orig=cls.evaluate):
            calls[0] += 1
            return _orig(self, *a)

        monkeypatch.setattr(cls, "evaluate", counted)
    lay = _chain(tau, ks=ks, gamma=3e-9)
    w = Waveform("CV", E_start=-0.1, E_vertex=0.85, scan_rate_V_s=v)
    n = []
    for xs in ((), (Exchange(2, "P", 0.0, 0.1),)):
        calls[0] = 0
        mixed.simulate(MixedModel(_inert(), lay, xs, Ru_ohm=R), EL, w, Cdl_F=1e-6)
        n.append(calls[0])
    assert n[1] <= 20_000 and n[1] <= 3 * n[0]


# ------------------------------------------------------------ 9. fit round trip
@pytest.mark.slow
def test_9_fit_round_trip():
    """Synthetic Med chain film releasing S2, three scan rates × three cycles, 0.5 % noise:
    Γ, τ, both E0' within 2 % (E0' within 2 mV) and k_des within 5 %; the card reports the
    k_des–τ correlation."""
    from echemlab import fit

    truth = MixedModel(_inert(), _chain(1.0), (Exchange(2, "P", 0.0, 0.5),))
    rng = np.random.default_rng(7)
    sweeps = []
    for v in (0.1, 0.3, 1.0):
        w = Waveform("CV", E_start=-0.1, E_vertex=0.85, scan_rate_V_s=v, n_cycles=3)
        t = np.linspace(0, surface.duration(w), 451)
        i = mixed.simulate(truth, EL, w, t).current
        i = i + rng.normal(0, 5e-3 * np.max(np.abs(i)), i.size)
        sweeps.append(fit.Sweep(f"{v}", surface.potential_at(w, t), i, w, time_s=t))
    start = truth
    for k, val in (("ads.S.Gamma", 2.2e-10), ("ads.S.tau_film", 1.6), ("ads.ET1.E0", 0.18),
                   ("ads.ET2.E0", 0.57), ("X1.k_des", 0.3)):  # fmt: skip
        start = start.with_value(k, val)
    keys = ["ads.S.Gamma", "ads.S.tau_film", "ads.ET1.E0", "ads.ET2.E0", "X1.k_des"]
    out = fit.fit_sweeps(sweeps, start, EL, keys, workers=3, max_evaluations=60)
    assert out.success
    assert out.values["ads.S.Gamma"] == pytest.approx(GAMMA, rel=0.02)
    assert out.values["ads.S.tau_film"] == pytest.approx(1.0, rel=0.02)
    assert out.values["ads.ET1.E0"] == pytest.approx(0.2, abs=2e-3)
    assert out.values["ads.ET2.E0"] == pytest.approx(0.55, abs=2e-3)
    assert out.values["X1.k_des"] == pytest.approx(0.5, rel=0.05)
    assert math.isfinite(out.correlation["X1.k_des"]["ads.S.tau_film"])
    assert "finite film" in out.model["regime"]
