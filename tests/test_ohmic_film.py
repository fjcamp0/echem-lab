"""Finite film behind an uncompensated resistance (run on the core).

Checks, each against something the film solver does not share:
- τ_film → 0 is the diffusionless layer behind R_u (surface._ohmic_layer), itself checked
  against Roullier & Laviron 1983 Table 2; a thin film reproduces Table 2 directly.
- R_u → 0 is the plain film: a negligible R_u is the R_u = 0 curve, and 1 and 2 Ω depart
  from it linearly.
- The drop is I·R_u: the current with R_u equals the R_u = 0 film driven at E - I·R_u,
  computed by Duhamel superposition of Aoki's θ2 step response (Aoki, Tokuda & Matsuda
  1983, eq. 9) written in this file; ΔE_p grows linearly in R_u, by 2·(i_pa + |i_pc|)·R_u
  in the thin limit (the layer) and by less in a thick film.
- Charge: over a cycle that relaxes the film, ∫i dt is the double layer's C·ΔE_eff.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

from echemlab import films, fit, surface
from echemlab.params import Electrode, Numerics, Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

T = 298.15
f = FARADAY / (GAS_CONSTANT * T)
AREA = 1e-6  # m², 1 mm²
GAMMA = 1e-9  # mol cm⁻², a thin drop-cast film
Q = FARADAY * AREA * GAMMA * surface.MOL_CM2_TO_MOL_M2  # C, nFAΓ for n = 1
ELECTRODE = Electrode(geometry="planar", area_mm2=AREA * 1e6)


def _film(w, v=1.0, **kw):
    """Film with w = nFvτ/RT at scan rate v (n = 1)."""
    return SurfaceModel(Gamma_mol_cm2=GAMMA, tau_film_s=w / (f * v), **kw)


class _Sampled:
    """time, potential and current (A) of a film run, sampled at each output time."""

    def __init__(self, model, wave, ppv, rtol=None):
        n = int(ppv * wave.travel_V)
        self.time = np.linspace(0.0, surface.duration(wave), n + 1)
        self.potential = surface.potential_at(wave, self.time)
        # the core's own sampled current (the film's old paths no longer exist)
        # `rtol`: the core's (Numerics); µV peak shifts need it tight (peak separation test)
        num = None if rtol is None else Numerics(rtol=rtol)
        res = films.simulate(model, AREA, wave, t_eval=self.time, average=False, numerics=num)
        self.current = res.current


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


def _theta2(z: float) -> float:
    """Jacobi θ2(0|z) in Aoki's normalisation (see tests/test_surface.py::_theta2)."""
    if z < 0.12:
        k = np.arange(1, 6)
        return (math.pi * z) ** -0.5 * (1 + 2 * np.sum((-1.0) ** k * np.exp(-(k**2) / z)))
    k = np.arange(1, 30)
    return 2 * float(np.sum(np.exp(-((k - 0.5) ** 2) * math.pi**2 * z)))


def _film_driven_at(model, t_grid, e_eff, legs, times):
    """Per-FΓ current of the R_u = 0 film driven by E_eff(t), by Duhamel superposition.

    i/(FΓ) = ∫₀^√(t/τ) 2σ·θ2(σ²)·ż_b(t - τσ²) dσ (Aoki eq. 9, start at equilibrium), with
    ż_b = f·Var(N)·dE_eff/dt of the Nernst chain (N = cumulative electrons; one n = 1
    couple: f·x(1 - x)) and dE_eff/dt from a cubic spline of the sampled E_eff on each leg
    (its slope jumps at a vertex).
    """
    tau = model.tau_film_s
    N = np.concatenate([[0], np.cumsum([c.n for c in model.couples])])
    splines = []
    for ta, tb in legs:
        m = (t_grid >= ta) & (t_grid <= tb)
        splines.append((ta, tb, CubicSpline(t_grid[m], e_eff[m])))

    def zdot(s):
        for ta, tb, sp in splines:
            if s <= tb:
                e = float(sp(s))
                logs = np.concatenate([[0], np.cumsum([c.n * f * (e - c.E0)
                                                        for c in model.couples])])  # fmt: skip
                p = np.exp(logs - logs.max())
                p /= p.sum()
                return f * (p @ N**2 - (p @ N) ** 2) * float(sp(s, 1))
        raise ValueError(s)

    out = []
    for t in times:
        kinks = [math.sqrt((t - tb) / tau) for _, tb in legs[:-1] if tb < t]
        val = quad(
            lambda sg: 2 * sg * _theta2(sg * sg) * zdot(t - tau * sg * sg) if sg > 0 else 0.0,
            0.0,
            math.sqrt(t / tau),
            points=kinks or None,
            limit=400,
            epsabs=0.0,
            epsrel=1e-9,
        )[0]
        out.append(val)
    return np.array(out)


CHAINS = {
    "one": (SurfaceCouple(),),
    "n2": (SurfaceCouple(n=2),),
    "chain": (SurfaceCouple(), SurfaceCouple(E0=0.2)),
    "inverted": (SurfaceCouple(E0=0.1), SurfaceCouple(E0=-0.1)),  # acts as one 2e⁻ step
}


@pytest.mark.parametrize(
    "w, ru, chain",
    [(1.0, 300.0, "one"), (25.0, 1500.0, "one"), (1.0, 150.0, "n2"), (2.0, 400.0, "chain"),
     (1.0, 150.0, "inverted")],
    ids=["unit", "thick", "n2", "chain", "inverted"],
)  # fmt: skip
def test_current_is_the_film_driven_at_e_minus_ir(w, ru, chain):
    """Kirchhoff, checked outside the solver: with C_dl = 0 the film behind R_u carries the
    current of the plain film driven at E_eff = E - I·R_u (Duhamel/θ2 convolution of the
    sampled E_eff), ≤ 5e-4 of i_p (measured 5.5e-5 at w = 1, 2.4e-4 at w = 25, the spline
    slope after a vertex; ≤ 9e-5 for the others), while R_u moves the curve by > 5 %. Also
    for n = 2, a two-couple chain and an inverted chain."""
    model = replace(_film(w, Ru_ohm=ru), couples=CHAINS[chain])
    wave = Waveform("CV", -0.5, 0.5, 1.0)
    leg = surface.duration(wave) / 2
    grid = np.linspace(0.0, 2 * leg, 8001)
    res = surface.simulate(model, AREA, wave, t_eval=grid)
    e_eff = res.potential - res.current * ru
    plain = surface.simulate(replace(model, Ru_ohm=0.0), AREA, wave, t_eval=grid)
    scale = np.abs(res.current).max()
    assert np.max(np.abs(res.current - plain.current)) > 0.05 * scale
    times = grid[100::200]
    ref = _film_driven_at(model, grid, e_eff, [(0.0, leg), (leg, 2 * leg)], times) * Q
    k = np.searchsorted(grid, times)
    assert np.max(np.abs(res.current[k] - ref)) < 5e-4 * scale


@pytest.mark.parametrize("ru", [100.0, 1000.0])
def test_thin_film_behind_ru_is_the_layer_behind_ru(ru):
    """τ_film → 0 (w = 1e-4): the film is the reversible layer of _ohmic_layer, C_dl
    included, to 1e-4 of the peak (measured 1.3e-5 at both R_u, the O(w) film
    correction)."""
    wave = Waveform("CV", -0.5, 0.5, 1.0)
    layer = surface.simulate(SurfaceModel(Gamma_mol_cm2=GAMMA, Ru_ohm=ru), AREA, wave,
                             Cdl_F=2e-7)  # fmt: skip
    thin = surface.simulate(_film(1e-4, Ru_ohm=ru), AREA, wave, Cdl_F=2e-7)
    assert "ohmic_drop" not in thin.metadata
    scale = np.abs(layer.current).max()
    assert np.max(np.abs(thin.current - layer.current)) < 1e-4 * scale


# Roullier & Laviron 1983 Table 2 (ΔE_p mV, ±0.2; λ = (nF/RT)·Q0·v·R_u, μ = v·C·R_u, both V,
# n = 1, 298 K), a subset of the entries tests/test_surface.py checks for the layer.
ROULLIER_SUBSET = {(0.0005, 0.0025): 10.4, (0.05, 0.0075): 67.2, (0.2, 0.02): 171.8}


@pytest.mark.parametrize("lam, mu", sorted(ROULLIER_SUBSET))
def test_thin_film_matches_roullier_laviron_table2(lam, mu):
    """A thin film (w = 1e-4) behind R_u and C_dl reproduces Table 2 within ±0.3 mV."""
    t_r, v = 298.0, 1.0
    f_r = FARADAY / (GAS_CONSTANT * t_r)
    ru = lam / (f_r * Q * v)
    model = SurfaceModel(Gamma_mol_cm2=GAMMA, T_K=t_r, Ru_ohm=ru, tau_film_s=1e-4 / (f_r * v))
    wave = Waveform("CV", -0.4, 0.4, v)
    res = surface.simulate(model, AREA, wave, points_per_volt=100_000, Cdl_F=mu / (v * ru))
    half = res.time <= surface.duration(wave) / 2
    ea = res.potential[half][np.argmax(res.current[half])]
    ec = res.potential[~half][np.argmin(res.current[~half])]
    assert (ea - ec) * 1e3 == pytest.approx(ROULLIER_SUBSET[(lam, mu)], abs=0.3)


@pytest.mark.parametrize("w", [1e-2, 1.0, 25.0], ids=["thin", "unit", "thick"])
def test_vanishing_ru_reproduces_the_plain_film(w):
    """R_u → 0: 1e-3 Ω is negligible (the R_u = 0 film plus the RC charging, flagged); 1 and
    2 Ω are solved and depart from the plain film linearly (ratio ½ within 2 %)."""
    model = _film(w)
    wave = Waveform("CV", -0.5, 0.5, 1.0)
    cdl = 1e-7
    plain = surface.simulate(model, AREA, wave, Cdl_F=cdl).current
    tiny = surface.simulate(replace(model, Ru_ohm=1e-3), AREA, wave, Cdl_F=cdl)
    assert tiny.metadata["ohmic_drop"].startswith("negligible")
    faradaic = surface.simulate(model, AREA, wave).current
    rc = surface._rc_sweep_rate(wave, tiny.time, 1e-3 * cdl)
    assert np.array_equal(tiny.current, faradaic + cdl * rc)
    late = (tiny.time > 1e-3) & (np.abs(tiny.time - 1.0) > 1e-3)  # past the RC transients
    gap = {}
    for ru in (1.0, 2.0):
        res = surface.simulate(replace(model, Ru_ohm=ru), AREA, wave, Cdl_F=cdl)
        assert "ohmic_drop" not in res.metadata
        gap[ru] = np.max(np.abs(res.current - plain)[late]) / np.abs(plain).max()
    assert gap[1.0] < 1e-3
    assert gap[1.0] / gap[2.0] == pytest.approx(0.5, rel=0.02)


@pytest.mark.slow  # ~38 s: the core at rtol 1e-10
def test_peak_separation_grows_as_ir_predicts():
    """ΔE_p - ΔE_p(0) grows linearly in R_u, as k·(i_pa + |i_pc|)·R_u. In the thin limit
    k = 2 exactly to first order: with i = i0(E_eff)·(dE_eff/dt)/v and E_eff = E - R_u·i,
    i ≈ i0 - 2R_u·i0·i0' (half from the shifted potential, half from the slowed sweep), so
    each peak moves by 2·i_p·R_u. Diffusion through the film lowers k (measured 1.76 at
    w = 1, 1.38 at w = 25 in this window). 1 < k < 2 there is an empirical check, not a
    bound: k depends on w, the window and the reverse-sweep history; the exact check is
    test_current_is_the_film_driven_at_e_minus_ir."""
    # Sampled current: the ΔE_p growth here is µV-sized, found by parabolas on a
    # 50 µV grid, which resolve current changes of ~1e-7 of i_p; the interval average,
    # a difference of the film's integrated charge, carries the solver's state error over
    # each 0.5 ms bin, up to 8e-6 of i_p in the thick film (well inside the film's own
    # 3e-4 accuracy, test_surface.py), and moved k at w = 25 from 1.38 to 1.6-2.5.
    # The base ΔE_p(0) is taken at a vanishing R_u (1e-4 Ω: a ~1e-7 µV shift), on the same
    # C = 0 behind-R_u path as the R_u runs, so the subtraction cancels that path's time
    # error. Taken at R_u = 0 (another path) the base's own time error at rtol 1e-10,
    # ~1e-7 of i_p, moves ΔE_p by ±1.2 µV at w = 25 with the Jacobian refresh schedule
    # (the Jacobian age cap: slope at 100 Ω 1.349 against 1.385 without it; at 1e-4 Ω on the
    # R_u path ΔE_p = 57062.30 µV, between the R_u = 0 values 57061.8–57064.2), against a
    # growth of ~91 µV at 100 Ω, of which 1 % is the linearity check.
    wave = Waveform("CV", -0.5, 0.5, 0.1)
    ks = {}
    for w in (1e-2, 1.0, 25.0):
        base = _peaks(_Sampled(_film(w, v=0.1, Ru_ohm=1e-4), wave, 20_000, rtol=1e-10))
        slope = []
        for ru in (100.0, 500.0):
            model = _film(w, v=0.1, Ru_ohm=ru)
            (ea, ia), (ec, ic) = _peaks(_Sampled(model, wave, 20_000, rtol=1e-10))
            grow = (ea - ec) - (base[0][0] - base[1][0])
            assert grow > 0
            slope.append(grow / ((ia - ic) * ru))
        assert slope[0] == pytest.approx(slope[1], rel=0.01)  # linear in R_u
        ks[w] = slope[0]
    assert ks[1e-2] == pytest.approx(2.0, abs=0.01)
    assert 2.0 > ks[1.0] > ks[25.0] > 1.0


def test_charge_balance_over_a_relaxed_cycle():
    """w = 1 film + R_u + C_dl over one cycle that relaxes it at both vertices: the film
    returns to its start, so ∫i dt = C·ΔE_eff with ΔE_eff = -i_end·R_u, to 1e-6 FAΓ; the
    forward sweep converts the whole film (nFAΓ plus the double layer's charge)."""
    ru, cdl = 300.0, 1e-6
    model = _film(1.0, Ru_ohm=ru)
    wave = Waveform("CV", -0.5, 0.5, 1.0)
    leg = surface.duration(wave) / 2
    tau = ru * cdl  # 0.3 ms: resolve the charging transients at 0 and the vertex
    times = np.unique(np.concatenate([
        np.linspace(0, 2 * leg, 24_001), np.linspace(0, 40 * tau, 4001),
        np.linspace(leg - 40 * tau, leg + 40 * tau, 8001),
    ]))  # fmt: skip
    res = surface.simulate(model, AREA, wave, t_eval=times, Cdl_F=cdl)
    expected = cdl * (-res.current[-1] * ru)
    assert abs(expected) > 1e-5 * Q  # the term is there and the test resolves it
    assert np.trapezoid(res.current, res.time) == pytest.approx(expected, abs=1e-6 * Q)
    fwd = res.time <= leg
    k = int(np.flatnonzero(fwd)[-1])
    e_eff_vertex = res.potential[k] - res.current[k] * ru
    q_fwd = np.trapezoid(res.current[fwd], res.time[fwd])
    assert q_fwd == pytest.approx(Q + cdl * (e_eff_vertex - wave.E_start), rel=1e-5)


def test_film_with_ru_validates_and_describes_itself():
    """R_u is accepted with a film, fittable next to τ, and named in the model card."""
    model = _film(1.0, Ru_ohm=50.0)
    model.validate()
    assert model.param_keys() == [
        "S.Gamma",
        "ET1.E0",
        "S.tau_film",
        "S.tau_ratio",
        "S.Ru_ohm",
    ]
    card = surface.describe(model)
    assert card["regime"].startswith("finite film (Aoki 1983)")
    assert "R_u = 50 Ω (Roullier & Laviron 1983)" in card["regime"]
    assert any("in series" in a for a in card["assumptions"])
    assert any("no ohmic drop of its own" in a for a in card["assumptions"])
    assert not any("of its own" in a for a in surface.describe(_film(1.0))["assumptions"])
    chain = SurfaceModel(couples=(SurfaceCouple(), SurfaceCouple(E0=0.3)), tau_film_s=0.1,
                         Ru_ohm=200.0)  # fmt: skip
    wave = Waveform("CV", -0.3, 0.7, 1.0)
    res = surface.simulate(chain, AREA, wave, Cdl_F=1e-7)
    assert np.all(np.isfinite(res.current))
    # no current at the start itself (the returned first point is the
    # average of the faradaic current over the first half-interval)
    start = films.simulate(chain, AREA, wave, t_eval=res.time[:2], Cdl_F=1e-7, average=False)
    assert abs(start.current[0]) <= 1e-12 * np.max(np.abs(res.current))


@pytest.mark.slow
def test_fit_of_a_film_behind_known_ru_recovers_tau_gamma_and_cdl():
    """R_u measured (400 Ω), two rates spanning thin to semi-infinite: Γ, τ_film, E0' and
    each coupled C_dl come back (Γ, τ within 2 %, C_dl within 3 %), through fit._fit_coupled."""
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.05),), Gamma_mol_cm2=GAMMA,
                         tau_film_s=0.05, Ru_ohm=400.0)  # fmt: skip
    cdls = (5e-8, 1e-7)
    rng = np.random.default_rng(3)
    sweeps = []
    for v, c in zip((0.2, 5.0), cdls):
        wave = Waveform("CV", E_start=-0.5, E_vertex=0.6, scan_rate_V_s=v)
        sim = surface.simulate(truth, AREA, wave, points_per_volt=300, Cdl_F=c)
        i = sim.current + 0.002 * np.abs(sim.current).max() * rng.standard_normal(sim.time.size)
        sweeps.append(fit.Sweep(f"{v} V/s", sim.potential, i, wave, sim.time))
    start = replace(truth, Gamma_mol_cm2=6e-10, tau_film_s=0.02, couples=(SurfaceCouple(E0=0.03),))
    keys = ["S.Gamma", "ET1.E0", "S.tau_film", "Cdl_uF"]
    out = fit.fit_sweeps(sweeps, start, ELECTRODE, keys, workers=1, time_limit_s=600.0)
    assert out.success
    assert out.values["S.Gamma"] == pytest.approx(GAMMA, rel=0.02)
    assert out.values["S.tau_film"] == pytest.approx(0.05, rel=0.02)
    assert out.values["ET1.E0"] == pytest.approx(0.05, abs=1e-3)
    for sw, c in zip(out.sweeps, cdls):
        assert sw.cdl_uF == pytest.approx(c * 1e6, rel=0.03)
    assert out.model["regime"].startswith("finite film") and "R_u = 400 Ω" in out.model["regime"]
