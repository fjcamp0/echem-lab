"""Tests for mixed.py: a surface layer coupled to species in solution, shared R_u.

References: the native solution engine and surface.simulate run alone (limits), closed
forms (reversible layer peak, Laviron 1979; Randles–Ševčík, Bard et al., 2022, eq.
7.2.20, p. 316, and Nicholson & Shain, 1964, Table I, p. 708; pure release), conservation,
and KISSA-1D outputs for Med (only where ECHEMLAB_KISSA_DIR points to them).
"""

import math
import os
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from echemlab import fit, mixed, solution, surface
from echemlab.mechanism import ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.mixed import Exchange, MixedModel
from echemlab.params import Electrode, Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

F = 96485.33212
R_GAS = 8.314462618
T = 298.15
NF = F / (R_GAS * T)
AREA_MM2 = 78.5
AREA = AREA_MM2 * 1e-6
EL = Electrode(area_mm2=AREA_MM2)
FAR = 2.5  # V: an E0' no sweep here reaches, for a spectator couple


def _wave(v, lo=-0.4, hi=0.4, **kw):
    """CV lo → hi → lo."""
    return Waveform("CV", E_start=lo, E_vertex=hi, scan_rate_V_s=v, **kw)


def _sol(c=0.2, k0=None, E0=0.0, D=1e-5):
    """Ox + e⁻ ⇌ Red in solution, bulk Red only."""
    return MechanismSpec("E", (SpeciesSpec("Ox", D, 0.0), SpeciesSpec("Red", D, c)),
                         (ElectronTransfer("Ox", "Red", E0, 1, k0),))  # fmt: skip


def _spectator():
    """A solution side that does nothing in the window (for layer-only runs)."""
    return _sol(c=1e-9, E0=FAR)


def _layer(gamma=3e-10, ks=math.inf, E0=0.0, alpha=0.5):
    """One Langmuir couple."""
    return SurfaceModel(couples=(SurfaceCouple(E0=E0, ks_s=ks, alpha=alpha),),
                        Gamma_mol_cm2=gamma)  # fmt: skip


def _native(spec, R, w, t, cdl):
    """The solution model alone on the native engine, same R_u."""
    return solution.simulate(replace(spec, Ru_ohm=R), EL, w, t_eval=t, Cdl_F=cdl).current


def _peaks(E, i):
    """(E_pa, i_pa, E_pc, i_pc)."""
    a, c = int(np.argmax(i)), int(np.argmin(i))
    return E[a], i[a], E[c], i[c]


# ----------------------------------------------------------- limits of the two sides
@pytest.mark.parametrize("v, R, k0", [(0.1, 0.0, None), (1.0, 0.0, 1e-2), (0.1, 200.0, None),
                                      (1.0, 260.0, 1e-2)])  # fmt: skip
def test_gamma_to_zero_is_the_solution_model(v, R, k0):
    """Γ = 1e-16 mol cm⁻²: the native solution model with the same R_u (sampled, as the
    native engine's current is)."""
    w = _wave(v)
    m = MixedModel(_sol(k0=k0), _layer(1e-16), Ru_ohm=R)
    r = mixed.simulate(m, EL, w, Cdl_F=2e-6, average=False)
    ref = _native(_sol(k0=k0), R, w, r.time, 2e-6)
    assert np.max(np.abs(r.current - ref)) < 1e-4 * np.max(np.abs(ref))


@pytest.mark.parametrize("v, R, ks", [(0.1, 0.0, math.inf), (0.1, 0.0, 20.0),
                                      (0.1, 200.0, math.inf), (1.0, 260.0, 50.0),
                                      (0.01, 500.0, 5.0)])  # fmt: skip
def test_no_solution_is_the_surface_model(v, R, ks):
    """A spectator solution (1e-9 mM, E0' out of reach): surface.SurfaceModel, same R_u."""
    w = _wave(v)
    m = MixedModel(_spectator(), _layer(ks=ks), Ru_ohm=R)
    r = mixed.simulate(m, EL, w, Cdl_F=2e-6)
    lay = replace(_layer(ks=ks), Ru_ohm=R)
    ref = surface.simulate(lay, AREA, w, t_eval=r.time, Cdl_F=2e-6).current
    # a reversible couple is BV at 1e6 s⁻¹ here, exact Nernst in surface.py
    tol = 5e-4 if ks == math.inf else 1e-4
    assert np.max(np.abs(r.current - ref)) < tol * np.max(np.abs(ref))


def test_without_ru_parallel_couples_add():
    """No exchange, R_u = 0: total = native solution run + surface run, and the parts add.
    Sampled against the sampled native and surface currents; the layer's averaged part
    against surface.simulate (averaged)."""
    w = _wave(0.1)
    sol, lay = _sol(k0=5e-3), _layer(ks=20.0, E0=0.05)
    r = mixed.simulate(MixedModel(sol, lay), EL, w, Cdl_F=1e-6, average=False)
    fag = F * AREA * lay.Gamma_mol_cm2 * 1e4
    ref = (_native(sol, 0.0, w, r.time, 0.0) + fag * surface._kinetic_layer(lay, w, r.time,
           average=False) + 1e-6 * surface._sweep_rate(w, r.time))  # fmt: skip
    assert np.max(np.abs(r.current - ref)) < 1e-4 * np.max(np.abs(ref))
    a = mixed.simulate(MixedModel(sol, lay), EL, w, r.time, Cdl_F=1e-6)
    np.testing.assert_allclose(a.current_surface, surface.simulate(lay, AREA, w, t_eval=r.time)
                               .current, atol=1e-4 * np.max(np.abs(ref)))  # fmt: skip


# ----------------------------------------------------------- coupling through R_u
def _coupled_and_naive(v, R):
    """Coupled run, and the sum of each channel alone behind the same R_u."""
    w = _wave(v, -0.3, 0.5)
    sol, lay = _sol(c=0.5, E0=0.1), _layer(1e-9, E0=0.1)
    r = mixed.simulate(MixedModel(sol, lay, Ru_ohm=R), EL, w, Cdl_F=1e-6)
    a = mixed.simulate(MixedModel(sol, _layer(1e-16), Ru_ohm=R), EL, w, r.time, Cdl_F=1e-6)
    b = mixed.simulate(MixedModel(_spectator(), lay, Ru_ohm=R), EL, w, r.time, Cdl_F=1e-12)
    return r, a.current + b.current


def test_shared_ru_is_not_a_superposition():
    """R_u > 0: the coupled current is not the sum; R_u = 0: it is."""
    r, naive = _coupled_and_naive(1.0, 260.0)
    assert np.max(np.abs(r.current - naive)) > 0.05 * np.max(np.abs(r.current))
    r0, naive0 = _coupled_and_naive(1.0, 0.0)
    # separate runs take their own steps: they agree to the solver tolerance (measured 4.4e-4)
    assert np.max(np.abs(r0.current - naive0)) < 1e-3 * np.max(np.abs(r0.current))


@pytest.mark.slow
def test_peak_separation_grows_with_v_and_i_ru():
    """ΔE_p grows with v; the extra separation over R_u = 0 rises with (i_pa - i_pc)·R_u and
    lies between 1 and 2 times it (peaks move by at least the drop at the peak, more as
    the drop also widens them: measured 1.3-1.5)."""
    R, prev, ratios = 260.0, -1.0, []
    for v in (0.05, 0.2, 1.0):
        w = _wave(v, -0.3, 0.5)
        m = MixedModel(_sol(c=0.5, E0=0.1), _layer(1e-9, E0=0.1), Ru_ohm=R)
        r = mixed.simulate(m, EL, w)
        r0 = mixed.simulate(replace(m, Ru_ohm=0.0), EL, w, r.time)
        Epa, ipa, Epc, ipc = _peaks(r.potential, r.current)
        Epa0, _, Epc0, _ = _peaks(r0.potential, r0.current)
        assert Epa - Epc > prev
        prev = Epa - Epc
        ratios.append(((Epa - Epc) - (Epa0 - Epc0)) / ((ipa - ipc) * R))
    assert all(1.0 < q < 2.0 for q in ratios)


# ----------------------------------------------------------- closed forms
def test_reversible_layer_peak_closed_form():
    """Layer alone, ks = inf (BV at 1e6 s⁻¹), R_u = 0: i_p = n²F²AvΓ/4RT (Laviron 1979)."""
    v, gam = 0.1, 2e-10
    r = mixed.simulate(MixedModel(_spectator(), _layer(gam)), EL, _wave(v),
                       t_eval=np.linspace(0, 8.0, 16001))  # fmt: skip
    ip = F * F * AREA * v * gam * 1e4 / (4 * R_GAS * T)
    assert np.max(r.current) == pytest.approx(ip, rel=2e-4)


def test_randles_sevcik():
    """Γ → 0, reversible solution couple: 0.4463 nFAc√(nFvD/RT)
    (Bard et al., 2022, eq. 7.2.20, p. 316)."""
    v = 0.1
    r = mixed.simulate(MixedModel(_sol(c=1.0), _layer(1e-16)), EL, _wave(v),
                       t_eval=np.linspace(0, 8.0, 16001))  # fmt: skip
    ip = 0.4463 * F * AREA * 1.0 * math.sqrt(NF * v * 1e-9)
    assert np.max(r.current) == pytest.approx(ip, rel=1e-3)


def test_pure_release_closed_form():
    """Reversible layer releasing S1 (k_ads = 0) into a species with no transfer in reach:
    Γ_T(t) = Γ_T(0)·exp(-k_des ∫ f_1 dt), f_1 the Nernst fraction of S1."""
    k_des, gam = 0.2, 3e-10
    sol = MechanismSpec("P", (SpeciesSpec("P", 1e-5, 0.0), SpeciesSpec("Q", 1e-5, 1e-9)),
                        (ElectronTransfer("Q", "P", FAR, 1, None),))  # fmt: skip
    m = MixedModel(sol, _layer(gam), (Exchange(1, "P", 0.0, k_des),))
    w = _wave(0.05, -0.3, 0.3, n_cycles=2)
    r = mixed.simulate(m, EL, w)
    f1 = expit(NF * (r.potential - 0.0))
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (f1[1:] + f1[:-1]) * np.diff(r.time))])
    expected = gam * 1e4 * np.exp(-k_des * integral)
    np.testing.assert_allclose(r.gamma.sum(axis=1), expected, rtol=2e-4)


# ----------------------------------------------------------- conservation (Med)
def _med(**kw):
    """The Med scheme: Med⁰(s) ⇌ Med⁺(aq) + e⁻, Med⁺ ⇌ Med²⁺ + e⁻."""
    return mixed.med_model(0.35, 2e-10, 7.5e-10, 100.0, 1.0, 1e7, 6.6e-6, 0.5, 0.44, 5e-3, **kw)


@pytest.mark.parametrize("R", [0.0, 260.0])
def test_med_stripping_charge_and_mass_balance(R):
    """LSV past both waves: the layer's anodic charge is FAΓ0 (fully stripped), and what
    left the surface is what is dissolved, ∫(c_Med⁺ + c_Med²⁺)dx = Γ0 - ΣΓ(t)."""
    w = Waveform("LSV", E_start=-0.1, E_vertex=0.9, scan_rate_V_s=0.1)
    r = mixed.simulate(_med(Ru_ohm=R), EL, w, Cdl_F=1e-6)
    g0 = 2e-10 * 1e4
    q = np.trapezoid(r.current_surface, r.time)
    assert q == pytest.approx(F * AREA * g0, rel=1e-3)
    assert r.gamma[-1].sum() < 1e-4 * g0
    x = r.x
    dissolved = np.trapezoid(r.profiles["Med+"] + r.profiles["Med2+"], x, axis=1)  # mol m⁻²
    np.testing.assert_allclose(dissolved, g0 - r.gamma.sum(axis=1), atol=2e-3 * g0)


@pytest.mark.slow
@pytest.mark.parametrize("R", [0.0, 260.0])
def test_grid_and_tolerance_convergence(R):
    """mesh_refine = 2 and rtol ÷ 100 move the current by < 3e-4 of i_p (Med, two cycles)."""
    w = _wave(0.5, -0.2, 0.6, n_cycles=2)
    t = np.linspace(0, surface.duration(w), 1201)
    a = mixed.simulate(_med(Ru_ohm=R), EL, w, t, Cdl_F=5e-6)
    b = mixed.simulate(
        _med(Ru_ohm=R),
        EL,
        w,
        t,
        Cdl_F=5e-6,
        numerics=Numerics(rtol=1e-10, mesh_refine=2.0, engine="native"),
    )
    ip = np.max(np.abs(b.current))
    assert np.max(np.abs(a.current - b.current)[1:]) < 3e-4 * ip


def test_fast_exchange_is_kissa_direct_form():
    """Raising k_des at fixed K = k_ads/k_des converges (the direct KISSA form is the limit):
    1e7 and 1e8 s⁻¹ agree to 1e-3 of i_p (measured 4.7e-4; 1e5 against 1e6 was 1.6e-2)."""
    w = _wave(0.1, -0.1, 0.6)
    a = mixed.simulate(_med(), EL, w)
    b = mixed.simulate(replace(_med(), exchanges=(Exchange(1, "Med+", 1e8, 1e8),)), EL, w,
                       a.time)  # fmt: skip
    # t = 0 is the start-up convention (the layer's S1 at its Nernst share is drained by
    # the exchange in ~1/k_des): compared after it
    assert np.max(np.abs(a.current - b.current)[1:]) < 1e-3 * np.max(np.abs(b.current))


# ----------------------------------------------------------- KISSA-1D
KISSA = os.environ.get("ECHEMLAB_KISSA_DIR")


def _kissa(path: Path) -> np.ndarray:
    """Numeric rows after 'Data' of a KISSA-1D results file."""
    lines = path.read_text(encoding="latin-1").splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.startswith("Data"))
    rows = [ln.split() for ln in lines[k + 1 :] if ln.strip() and ln.strip()[0] in "-0123456789"]
    return np.array(rows, float)


@pytest.mark.slow
@pytest.mark.skipif(not KISSA, reason="set ECHEMLAB_KISSA_DIR to the 2025 KISSA simulations")
def test_med_against_kissa_2025():
    """100 mV/s, 2 cycles, 1 cm²: current within 2e-3 of i_p, Med⁰ coverage within 1e-3.

    The KISSA run (header of the file) used E0' = 0.35 V for Med⁰(s)/Med⁺ (0.44 V is
    med_model's default for E0_2, the Med⁺/Med²⁺ couple, a different one), and its
    peroxide scheme kept Med²⁺ → Med⁺ (+ ROS) at
    k_r = 0.1 s⁻¹ even without peroxide; that first-order step is included here. The ROS
    it makes reacts at 1000 M⁻¹ s⁻¹ with µM amounts: neglected.
    """
    k = _kissa(Path(KISSA) / "100mVs_2scans_noH2O2_ivsE.txt")
    # the coverage file is named after the run's compound: matched by its ending
    found = sorted(Path(KISSA).glob("100mVs_2scans_*0coverage.txt"))
    assert len(found) == 1, found
    cov = _kissa(found[0])
    m = _med()
    back = ChemicalStep("first_order", ("Med2+",), ("Med+",), 0.1)
    m = replace(m, solution=replace(m.solution, chemistry=(back,)),
                exchanges=(Exchange(1, "Med+", 1e7, 1e7),))  # fmt: skip
    w = Waveform("CV", E_start=-0.1, E_vertex=0.8, E_vertex2=-0.2, scan_rate_V_s=0.1,
                 n_cycles=2)  # fmt: skip
    t = np.arange(len(k)) * 0.0005 / 0.1
    # KISSA reports the current at each time: compared sampled
    r = mixed.simulate(m, Electrode(area_mm2=100.0), w, t_eval=t, average=False)
    ip = np.max(np.abs(k[:, 1]))
    assert np.max(np.abs(r.current - k[:, 1])[1:]) < 2e-3 * ip
    assert np.max(np.abs(r.gamma[:, 0] / 7.5e-6 - cov[:, 1])) < 1e-3


# ----------------------------------------------------------- fit round trip
@pytest.mark.slow
def test_fit_round_trip_med_with_ru_fixed():
    """Synthetic Med series (three rates, 260 Ω, C_dl per sweep, 0.2 % noise): Γ0, E0'
    and ks recovered; C_dl started at 20 µF (not projected)."""
    truth = mixed.med_model(0.17, 6e-10, 7.5e-9, 30.0, 1.0, 1e7, 6.6e-6, 0.5, 0.44, 5e-3,
                            Ru_ohm=260.0)  # fmt: skip
    rng = np.random.default_rng(3)
    sweeps = []
    for v, cdl in ((0.05, 30e-6), (0.2, 35e-6), (1.0, 40e-6)):
        w = Waveform("CV", E_start=0.0, E_vertex=0.4, E_vertex2=-0.05, scan_rate_V_s=v)
        t = np.linspace(0, surface.duration(w), 241)
        i = mixed.simulate(truth, EL, w, t, Cdl_F=cdl).current
        i = i + rng.normal(0, 2e-3 * np.max(np.abs(i)), i.size)
        sweeps.append(fit.Sweep(f"{v}", surface.potential_at(w, t), i, w, time_s=t))
    start = truth.with_value("ads.S.Gamma", 4e-10).with_value("ads.ET1.E0", 0.15)
    start = start.with_value("ads.ET1.ks", 10.0)
    keys = ["ads.S.Gamma", "ads.ET1.E0", "ads.ET1.ks", "Cdl_uF"]
    out = fit.fit_sweeps(sweeps, start, EL, keys, workers=3, max_evaluations=40,
                         cdl_start_uF=20.0)  # fmt: skip
    assert out.success
    assert out.values["ads.S.Gamma"] == pytest.approx(6e-10, rel=0.02)
    assert out.values["ads.ET1.E0"] == pytest.approx(0.17, abs=2e-3)
    assert out.values["ads.ET1.ks"] == pytest.approx(30.0, rel=0.1)
    assert out.model["model"] == "mixed" and "R_u = 260" in out.model["regime"]
    for s, cdl in zip(out.sweeps, (30, 35, 40)):
        assert s.cdl_uF == pytest.approx(cdl, rel=0.05)


# ----------------------------------------------------------- API
def test_keys_values_and_bounds():
    """Namespaced keys; get/with_value round trip; bounds from each side's table."""
    m = _med(Ru_ohm=100.0)
    keys = m.param_keys()
    for k in ("sol.ET1.k0", "sol.D.Med+", "ads.S.Gamma", "ads.ET1.E0", "ads.ET1.ks",
              "X1.k_ads", "X1.k_des", "S.Gamma_max", "S.Ru_ohm"):  # fmt: skip
        assert k in keys
    assert "ads.S.Ru_ohm" not in keys and "sol.S.c_mM" not in keys  # empty bulk
    for k in keys:
        val = m.get(k)
        assert m.with_value(k, val * 1.1 if val else 0.1).get(k) == pytest.approx(
            val * 1.1 if val else 0.1
        )
        log, lo, hi = m.bounds_for(k)
        assert lo < hi
    assert "sol.S.c_mM" in MixedModel(_sol(), _layer()).param_keys()


def test_fit_refuses_the_area():
    """The area is held: not a key, and asking for it says why."""
    m = _med(Ru_ohm=100.0)
    assert fit.AREA_KEY not in fit.fit_keys(m)
    w = _wave(0.1)
    t = np.linspace(0, surface.duration(w), 50)
    sw = fit.Sweep("x", surface.potential_at(w, t), np.zeros_like(t), w, time_s=t)
    with pytest.raises(ValueError, match="area of a mixed"):
        fit.fit_sweeps([sw], m, EL, ["E.area_mm2", "ads.S.Gamma"])


@pytest.mark.parametrize(
    "change, msg",
    [
        (dict(exchanges=(Exchange(5, "Med+", 1.0, 1.0),)), "state"),
        (dict(exchanges=(Exchange(1, "nope", 1.0, 1.0),)), "unknown species"),
        (dict(exchanges=(Exchange(1, "Med+", math.inf, 1.0),)), "finite"),
        (dict(Gamma_max_mol_cm2=None), "needs Gamma_max"),
        (dict(Gamma_max_mol_cm2=1e-10), "exceeds"),
        (dict(Ru_ohm=-1.0), "Ru"),
    ],  # fmt: skip
)
def test_validate(change, msg):
    """What the first step does not model is refused."""
    with pytest.raises(ValueError, match=msg):
        replace(_med(), **change).validate()


def test_validate_refuses_a_fast_equilibrium():
    """A step marked fast is refused: simulate() would run it kinetically while
    param_keys() drops its rates (lumping.py does not reach the mixed path)."""
    m = _med()
    # Med2+ ⇌ P: a fast step off the couple, which lumping itself would accept
    sol = replace(m.solution, species=(*m.solution.species, SpeciesSpec("P", 6.6e-6, 0.0)))
    step = ChemicalStep("reversible", ("Med2+",), ("P",), 1e8, kb=1e6, fast=True)
    with pytest.raises(ValueError, match="fast .lumped. equilibria"):
        replace(m, solution=replace(sol, chemistry=(step,))).validate()
    replace(m, solution=replace(sol, chemistry=(replace(step, fast=False),))).validate()


def test_validate_refuses_other_layers():
    """R_u given on a side: refused (Frumkin, dispersion, the square and Marcus run:
    tests/test_mixed_laws.py asserts the refusals left; a finite film runs too:
    tests/test_film_dissolution.py)."""
    with pytest.raises(ValueError, match="once"):
        MixedModel(_sol(), replace(_layer(), Ru_ohm=10.0)).validate()
    for lay in (replace(_layer(ks=10.0), beta=0.5), replace(_layer(), sigma_E0_V=0.02)):
        MixedModel(_sol(), lay).validate()


def test_card():
    """The model card names the exchange, the shared R_u and the sources."""
    card = mixed.describe(_med(Ru_ohm=50.0))
    assert card["model"] == "mixed"
    assert "X1: S1⇌Med+" in card["regime"] and "R_u = 50" in card["regime"]
    assert {"laviron1979", "roullier_laviron1983", "wopschall1967"} <= set(card["cite"])


# ----------------------------------------------------------- record and keys
def test_plain_fit_survives_a_trial_past_gamma_max():
    """R_u = 0, fitting Γ_max from Γ_max = Γ: a trial below Γ is a penalty, not an abort."""
    m = replace(_med(), Gamma_max_mol_cm2=2e-10)
    w = _wave(0.1, -0.1, 0.5)
    t = np.linspace(0, surface.duration(w), 120)
    i = mixed.simulate(replace(m, Gamma_max_mol_cm2=4e-10), EL, w, t).current
    sw = fit.Sweep("x", surface.potential_at(w, t), i, w, time_s=t)
    out = fit.fit_sweeps([sw], m, EL, ["S.Gamma_max"], max_evaluations=4, workers=1)
    assert math.isfinite(out.values["S.Gamma_max"])


def test_keys_are_the_surface_regime_keys():
    """Every key of the surface's regime (interactions, dispersion), no film key
    on a layer and no surface R_u."""
    keys = MixedModel(_sol(), _layer(ks=5.0)).param_keys()
    assert {"ads.S.Gamma", "ads.ET1.E0", "ads.ET1.ks", "ads.ET1.alpha"} <= set(keys)
    assert {"ads.S.sigma_E0", "ads.S.beta", "ads.S.gamma", "ads.S.lambda", "ads.S.mu"} <= set(keys)
    assert not [k for k in keys if k.endswith(("tau_film", "tau_ratio", "Ru_ohm"))
                and k.startswith("ads.")]  # fmt: skip


def test_output_an_ulp_past_a_vertex():
    """An output one float after the vertex has the vertex's current (was 0.4 % off)."""
    w = Waveform("CV", E_start=-0.4, E_vertex=0.3, scan_rate_V_s=0.1)
    tv = 0.7 / 0.1
    t = np.array([0.0, 3.0, np.nextafter(tv, np.inf), 9.0])
    m = MixedModel(_spectator(), _layer(ks=20.0, E0=0.3))
    r = mixed.simulate(m, EL, w, t, average=False)
    # Sampled against the surface engine's sampled current: the bins here are seconds
    # wide, and the ulp case is in the sampled derivative (mixed averages by default)
    lay = _layer(ks=20.0, E0=0.3)
    fag = surface.FARADAY * AREA * lay.Gamma_mol_cm2 * surface.MOL_CM2_TO_MOL_M2
    ref = fag * surface._kinetic_layer(lay, w, t, average=False)
    assert abs(r.current[2] - ref[2]) < 1e-4 * np.max(np.abs(ref))


def test_potential_derivative_with_capped_rates():
    """dcur/dE and dz/dE match finite differences above the rate cap (α = 0.05, 1.7 V)."""
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=20.0, alpha=0.05),),
                       Gamma_mol_cm2=1e-10)  # fmt: skip
    blk = mixed.LawLayerBlock(MixedModel(_spectator(), lay), AREA, _wave(0.1))
    terms = partial(solution.dense_terms, blk)
    z, c0 = np.array([0.5, 0.5]), np.zeros(2)
    for E in (1.7, -2.5, 0.1):
        t0, h = terms(0, E, c0, z), 1e-7
        tp, tm = terms(0, E + h, c0, z), terms(0, E - h, c0, z)
        fd = (tp.current - tm.current) / (2 * h)
        assert t0.dcur_dE == pytest.approx(fd, rel=1e-5, abs=1e-12 * max(1.0, abs(t0.current)))
        np.testing.assert_allclose(t0.dz_dE, (tp.dz - tm.dz) / (2 * h), rtol=1e-5,
                                   atol=1e-12 * max(1.0, np.abs(t0.dz).max()))  # fmt: skip


# ----------------------------------------------------------- solubility-limited dissolution
D_P = 1e-5  # cm²/s
S0_P = 5e-3  # mM: Med⁰ in water, ≈ 5 µM (Zhao & Luong 1993)


def _inert(c_P=0.0):
    """P (dissolved solid) and a spectator Q, neither reacting in the window."""
    return MechanismSpec("P", (SpeciesSpec("P", D_P, c_P), SpeciesSpec("Q", D_P, 1e-9)),
                         (ElectronTransfer("Q", "P", FAR, 1, None),))  # fmt: skip


def _solid(k_dis, gamma=1e-8, c_P=0.0, **kw):
    """A layer whose S0 is a solid dissolving into P; its couple is out of reach."""
    lay = SurfaceModel(couples=(SurfaceCouple(E0=FAR, ks_s=math.inf),), Gamma_mol_cm2=gamma)
    return MixedModel(_inert(c_P), lay, (mixed.Dissolution(0, "P", k_dis, **kw),))


def _dissolved_closed_form(k_cm_s, S0_mM, t):
    """∫₀ᵗ J dτ for J = k·S₀·exp(h²Dt)·erfc(h√(Dt)), h = k/D: a semi-infinite planar
    solution, empty at t = 0, fed through a radiation boundary (Carslaw & Jaeger 1959,
    ch. II), mol m⁻². ∫J = (S₀/h)·[erfcx(h√(Dt)) - 1 + 2h√(Dt/π)]."""
    from scipy.special import erfcx

    k, D, S = k_cm_s * 1e-2, D_P * 1e-4, S0_mM
    h, rt = k / D, np.sqrt(D * t)
    return S / h * (erfcx(h * rt) - 1.0 + 2.0 * h * rt / math.sqrt(math.pi))


@pytest.mark.parametrize("k_dis", [1e-3, 1.0])
def test_dissolution_radiation_closed_form(k_dis):
    """Unlimited solid, no transfer: the amount dissolved follows the radiation-boundary
    closed form, from kinetic (k_dis√(t/D) ~ 1) to transport control (k_dis = 1 cm/s:
    Cottrell-like S₀√(Dt/π)·2). The stirred-limit flux D·S₀/δ needs a Nernst layer, which
    the native engine (semi-infinite) does not have: deferred."""
    m = _solid(k_dis, S0_mM=S0_P)
    w = Waveform("LSV", E_start=-0.3, E_vertex=0.3, scan_rate_V_s=0.01)
    r = mixed.simulate(m, EL, w)
    lost = r.gamma[0, 0] - r.gamma[:, 0]
    expected = _dissolved_closed_form(k_dis, S0_P, r.time)
    np.testing.assert_allclose(lost, expected, rtol=1e-3, atol=1e-4 * expected[-1])
    # c(0) climbs towards S₀ and never passes it
    assert r.c_surface["P"].max() <= S0_P * (1 + 1e-9)


@pytest.mark.parametrize("rep", [False, True])
def test_dissolution_supersaturated_bulk(rep):
    """Bulk P at 3 S₀: without reprecipitation nothing happens (c(0) stays above S₀, the
    solid does not grow); with it the solid grows and c(0) falls towards S₀."""
    m = _solid(1e-2, c_P=3 * S0_P, S0_mM=S0_P, reprecipitate=rep)
    w = Waveform("LSV", E_start=-0.3, E_vertex=0.3, scan_rate_V_s=0.01)
    r = mixed.simulate(m, EL, w)
    g = r.gamma[:, 0]
    if rep:
        assert g[-1] > g[0] * (1 + 1e-6)
        assert r.c_surface["P"][-1] < 2 * S0_P
        grown = g - g[0]
        taken = np.trapezoid(3 * S0_P - r.profiles["P"], r.x, axis=1)
        np.testing.assert_allclose(grown, taken, atol=2e-3 * grown[-1])
    else:
        np.testing.assert_allclose(g, g[0], rtol=1e-12)
        # (+1e-9 mM: the spectator Q, reduced to P at its far E0')
        np.testing.assert_allclose(r.c_surface["P"], 3 * S0_P, rtol=1e-6)


def test_dissolution_exhausts_the_solid():
    """A thin solid, fast dissolution: it is gone (to the gate's 1e-6), all of it is in
    solution, and c(0) falls after the solid runs out. A tenfold wider gate moves the
    dissolved amount by less than 1e-4."""
    m = _solid(1.0, gamma=2e-11, S0_mM=S0_P)
    w = Waveform("LSV", E_start=-0.3, E_vertex=0.3, scan_rate_V_s=0.02)
    r = mixed.simulate(m, EL, w)
    g0 = 2e-11 * 1e4
    g = r.gamma[:, 0]
    assert g[-1] < 1e-5 * g0 and g.min() > -1e-9 * g0
    dissolved = np.trapezoid(r.profiles["P"], r.x, axis=1)
    np.testing.assert_allclose(dissolved, g0 - g, atol=1e-3 * g0)
    c0 = r.c_surface["P"]
    assert c0[-1] < 0.5 * c0.max()
    old = mixed.DISSOLUTION_GATE
    try:
        mixed.DISSOLUTION_GATE = 1e-5
        r5 = mixed.simulate(m, EL, w, t_eval=r.time)
    finally:
        mixed.DISSOLUTION_GATE = old
    np.testing.assert_allclose(r5.gamma[:, 0], g, atol=1e-4 * g0)


def _med_solid(**kw):
    """Med⁰(s) ⇌ Med⁺(ads) + e⁻ on the electrode, Med⁺ released, Med⁰ dissolving to
    Med(aq) at its solubility; Med(aq) and Med⁺/Med²⁺ react in solution (with the
    zero-order channel this scheme needs)."""
    sol = MechanismSpec(
        "Med(aq)",
        (SpeciesSpec("Med", 6.9e-6, 0.0), SpeciesSpec("Med+", 6.6e-6, 0.0),
         SpeciesSpec("Med2+", 6.6e-6, 0.0)),
        (ElectronTransfer("Med+", "Med", 0.21, 1, 5e-3),
         ElectronTransfer("Med2+", "Med+", 0.415, 1, 5e-3)),
    )  # fmt: skip
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.17, ks_s=5.0),), Gamma_mol_cm2=1e-9)
    xs = (Exchange(1, "Med+", 0.0, 0.05), mixed.Dissolution(0, "Med", 1e-2, **kw))
    return MixedModel(sol, lay, xs)


@pytest.mark.slow
@pytest.mark.parametrize("kw", [dict(S0_mM=S0_P),
                                dict(kind="ksp", Ksp=5e-7, counter_mM=100.0)])  # fmt: skip
def test_dissolution_mass_balance_with_couple(kw):
    """Two cycles through both waves: ∫(c_Med + c_Med⁺ + c_Med²⁺)dx + ΣΓ = Γ0 (both laws;
    Ksp 5e-7 M² over 0.1 M anion is S₀ = 5 µM)."""
    m = _med_solid(**kw)
    w = _wave(0.1, -0.1, 0.6, n_cycles=2)
    r = mixed.simulate(m, EL, w)
    g0 = 1e-9 * 1e4
    total = np.trapezoid(sum(r.profiles[s] for s in ("Med", "Med+", "Med2+")), r.x, axis=1)
    np.testing.assert_allclose(total + r.gamma.sum(axis=1), g0, rtol=0, atol=2e-3 * g0)
    # (c_Med(0) may pass S₀ here: Med⁺ reduced in solution below 0.21 V makes Med(aq),
    # which only reprecipitate=True would take back)
    assert r.gamma[-1, 0] < r.gamma[0, 0]  # the solid lost material to dissolution


def test_ksp_is_solubility_with_the_salts_s0():
    """kind 'ksp' is kind 'solubility' at S₀ = Ksp/c_X^ν (ν = 2: Med²⁺X⁻₂)."""
    x = mixed.Dissolution(0, "P", 1e-3, kind="ksp", Ksp=2e-11, counter_mM=20.0, nu=2)
    assert x.saturation_mM() == pytest.approx(2e-11 / 0.02**2 * 1e3)
    w = Waveform("LSV", E_start=-0.3, E_vertex=0.3, scan_rate_V_s=0.05)
    a = mixed.simulate(_solid(1e-3, kind="ksp", Ksp=2e-11, counter_mM=20.0, nu=2), EL, w)
    b = mixed.simulate(_solid(1e-3, S0_mM=x.saturation_mM()), EL, w, t_eval=a.time)
    np.testing.assert_allclose(a.gamma, b.gamma, rtol=1e-12)


@pytest.mark.slow
def test_zero_rate_dissolution_leaves_the_model_unchanged():
    """A Dissolution at k_dis = 0 changes nothing: the first-order exchange law and the
    layer run as before (the closed form of test_pure_release_closed_form still holds)."""
    sol = MechanismSpec("P", (SpeciesSpec("P", 1e-5, 0.0), SpeciesSpec("Q", 1e-5, 1e-9)),
                        (ElectronTransfer("Q", "P", FAR, 1, None),))  # fmt: skip
    base = MixedModel(sol, _layer(3e-10), (Exchange(1, "P", 0.0, 0.2),))
    plus = replace(base, exchanges=(*base.exchanges, mixed.Dissolution(0, "Q", 0.0, 1.0)))
    w = _wave(0.05, -0.3, 0.3)
    a = mixed.simulate(base, EL, w)
    b = mixed.simulate(plus, EL, w, t_eval=a.time)
    np.testing.assert_allclose(b.current, a.current, rtol=0, atol=1e-9 * np.abs(a.current).max())
    np.testing.assert_allclose(b.gamma, a.gamma, rtol=0, atol=1e-9 * a.gamma.max())


@pytest.mark.parametrize("u, c0, rep", [(5.0, 1e-3, False), (0.4, 2e-3, False),
                                        (0.7, 8e-3, True), (3.0, 8e-3, True)])  # fmt: skip
def test_dissolution_jacobian(u, c0, rep):
    """dz/dΓ, dz/dc(0), dflux/dΓ, dflux/dc(0) of the dissolution match finite differences,
    above the gate (u > 1), inside it, and supersaturated with reprecipitation."""
    m = _solid(1e-2, S0_mM=S0_P, reprecipitate=rep)
    blk = mixed.LawLayerBlock(m, AREA, _wave(0.1))
    terms = partial(solution.dense_terms, blk)
    eps = blk.g_eps / blk.gamma  # the gate's width in the block's fractions
    z = np.array([u * eps, 0.0])
    c = np.array([c0, 0.0])
    t0 = terms(0, 0.0, c, z)
    hz, hc = 1e-4 * eps, 1e-8
    zp, zm = z.copy(), z.copy()
    zp[0] += hz
    zm[0] -= hz
    tp, tm = terms(0, 0.0, c, zp), terms(0, 0.0, c, zm)
    np.testing.assert_allclose(t0.dz_dz[:, 0], (tp.dz - tm.dz) / (2 * hz), rtol=1e-5, atol=1e-12)
    np.testing.assert_allclose(t0.dflux_dz[:, 0], (tp.flux - tm.flux) / (2 * hz), rtol=1e-5,
                               atol=1e-12)  # fmt: skip
    cp, cm = c.copy(), c.copy()
    cp[0] += hc
    cm[0] -= hc
    tp, tm = terms(0, 0.0, cp, z), terms(0, 0.0, cm, z)
    np.testing.assert_allclose(t0.dz_dc[:, 0], (tp.dz - tm.dz) / (2 * hc), rtol=1e-5, atol=1e-12)
    np.testing.assert_allclose(t0.dflux_dc[:, 0], (tp.flux - tm.flux) / (2 * hc), rtol=1e-5,
                               atol=1e-12)  # fmt: skip


def test_dissolution_keys_card_and_initial_state():
    """X<j>.k_dis and X<j>.S0 (or .Ksp) are fit keys with bounds; the card names the law and
    its sources; a dissolving solid is not emptied at the start though its species is
    absent from the bulk."""
    m = _med_solid(S0_mM=S0_P)
    keys = m.param_keys()
    assert {"X1.k_des", "X2.k_dis", "X2.S0"} <= set(keys) and "X2.k_des" not in keys
    for k in ("X2.k_dis", "X2.S0"):
        assert m.with_value(k, 2 * m.get(k)).get(k) == pytest.approx(2 * m.get(k))
        assert m.bounds_for(k)[1] < m.get(k) < m.bounds_for(k)[2]
    with pytest.raises(KeyError):
        m.get("X2.k_ads")
    mk = _med_solid(kind="ksp", Ksp=5e-7, counter_mM=100.0)
    assert "X2.Ksp" in mk.param_keys() and "X2.S0" not in mk.param_keys()
    assert mk.with_value("X2.Ksp", 1e-6).exchanges[1].saturation_mM() == pytest.approx(0.01)
    card = mixed.describe(m)
    assert "X2: S0⇌Med (solubility-limited dissolution, S₀ = 0.005 mM)" in card["regime"]
    assert {"noyes_whitney1897", "carslaw_jaeger1959"} <= set(card["cite"])
    assert "noyes_whitney1897" not in mixed.describe(_med())["cite"]
    blk = mixed.LawLayerBlock(m, AREA, _wave(0.1))
    z0 = blk.initial(-0.1, np.zeros(3))
    assert blk.amounts(z0)[0] == pytest.approx(1e-9 * 1e4, rel=1e-6)


@pytest.mark.parametrize(
    "x, msg",
    [
        (mixed.Dissolution(0, "Med", 1e-2), "S0"),
        (mixed.Dissolution(0, "Med", -1.0, S0_mM=1e-3), "k_dis"),
        (mixed.Dissolution(0, "Med", 1e-2, S0_mM=1e-3, kind="other"), "kind"),
        (mixed.Dissolution(0, "Med", 1e-2, kind="ksp", Ksp=1e-7), "counter_mM"),
        (mixed.Dissolution(0, "Med", 1e-2, S0_mM=1e-3, kind="ksp", Ksp=1e-7, counter_mM=1.0),
         "do not give S0"),
        (mixed.Dissolution(0, "Med", 1e-2, kind="ksp", Ksp=1e-7, counter_mM=1.0, nu=0), "nu"),
        (mixed.Dissolution(0, "Med", 1e-2, S0_mM=1e-3, Ksp=1e-7), "belong to kind"),
        (mixed.Dissolution(4, "Med", 1e-2, S0_mM=1e-3), "state"),
    ],
)  # fmt: skip
def test_dissolution_validate(x, msg):
    """A dissolution law outside its domain is refused, naming the field."""
    m = _med_solid(S0_mM=S0_P)
    with pytest.raises(ValueError, match=msg):
        replace(m, exchanges=(m.exchanges[0], x)).validate()
    twice = (m.exchanges[1], m.exchanges[1])
    with pytest.raises(ValueError, match="one law per solid"):
        replace(m, exchanges=twice).validate()


# ----------------------------------------------------------- dissolution: validation
def test_dissolution_validation():
    """reprecipitate must be a bool, nu an int (not True); reprecipitation with Γ_max is
    refused (growth ignores site capacity); Ksp arithmetic in logs: an S₀ that underflows to 0
    is refused, one whose parts overflow but whose ratio is fine is accepted."""
    m = _med_solid(S0_mM=S0_P)
    bad = [
        mixed.Dissolution(0, "Med", 1e-2, S0_mM=1e-3, reprecipitate="False"),
        mixed.Dissolution(0, "Med", 1e-2, S0_mM=1e-3, reprecipitate=math.nan),
        mixed.Dissolution(0, "Med", 1e-2, kind="ksp", Ksp=1e-7, counter_mM=1.0, nu=True),
        mixed.Dissolution(0, "Med", 1e-2, kind="ksp", Ksp=1e-300, counter_mM=1e103, nu=3),
    ]  # fmt: skip
    for x, msg in zip(bad, ("reprecipitate", "reprecipitate", "nu", "not positive"),
                      strict=True):  # fmt: skip
        with pytest.raises(ValueError, match=msg):
            replace(m, exchanges=(m.exchanges[0], x)).validate()
    ok = mixed.Dissolution(0, "Med", 1e-2, kind="ksp", Ksp=1e-300, counter_mM=1e-197, nu=2)
    replace(m, exchanges=(m.exchanges[0], ok)).validate()
    assert ok.saturation_mM() == pytest.approx(1e103, rel=1e-9)  # 1e-300 M² / (1e-200 M)²
    # the unit conversions inside the logs, no early cut-off (ν = 1)
    for ksp, cx, s0 in ((1e-323, 1e-322, 1e5), (5e-324, 1e5, 5e-323), (1e302, 1.0, 1e308)):
        x = mixed.Dissolution(0, "Med", 1e-2, kind="ksp", Ksp=ksp, counter_mM=cx)
        assert x.saturation_mM() == pytest.approx(s0, rel=0.25)  # subnormal inputs: coarse
        replace(m, exchanges=(m.exchanges[0], x)).validate()
    rep = replace(m.exchanges[1], reprecipitate=True)
    capped = replace(m, exchanges=(m.exchanges[0], rep), Gamma_max_mol_cm2=2e-9)
    with pytest.raises(ValueError, match="reprecipitation needs Gamma_max None"):
        capped.validate()
    replace(capped, Gamma_max_mol_cm2=None).validate()


@pytest.mark.parametrize("field", ["k_dis_cm_s", "S0_mM"])
def test_dissolution_booleans_are_not_numbers(field):
    """YAML `true`/`false` in a numeric field is refused, not read as 1/0."""
    m = _med_solid(S0_mM=S0_P)
    bad = replace(m.exchanges[1], **{field: True})
    with pytest.raises(ValueError, match="must be a number, not True"):
        replace(m, exchanges=(m.exchanges[0], bad)).validate()


def test_dissolution_bounds_and_notation():
    """bounds_for takes only the keys of each exchange's own law and existing indices;
    the text notation writes a dissolution with its law, never as a Langmuir line."""
    from echemlab import notation

    m = _med_solid(S0_mM=S0_P)
    for k in ("X2.k_ads", "X2.k_des", "X2.Ksp", "X1.S0", "X9.S0"):
        with pytest.raises(KeyError):
            m.bounds_for(k)
    assert m.bounds_for("X2.S0")[0] is True
    scheme, _ = notation.scheme_of(m)
    assert [x.law for x in scheme.exchanges] == [notation.LANGMUIR, "solubility"]
    notation.scheme_of(_med())  # Langmuir exchanges only: as before


# ----------------------------------------------------------- interval-averaged current
def _chain():
    """Two kinetic couples, n = 1 and n = 2."""
    return SurfaceModel(couples=(SurfaceCouple(E0=-0.1, ks_s=30.0),
                                 SurfaceCouple(E0=0.12, ks_s=10.0, n=2)),
                        Gamma_mol_cm2=3e-10)  # fmt: skip


@pytest.mark.parametrize("lay, R, cdl", [(_layer(ks=20.0), 0.0, 0.0),
                                         (_layer(ks=20.0), 200.0, 2e-6),
                                         (_layer(), 200.0, 2e-6), (_chain(), 0.0, 0.0),
                                         (_chain(), 150.0, 1e-6)])  # fmt: skip
def test_continuity_with_the_surface_model(lay, R, cdl):
    """No exchange, a spectator solution, two cycles on a 10 mV grid: the averaged current
    is surface.simulate's (averaged, same R_u and C_dl) to 1e-5 of i_p
    (measured ≤ 1.8e-6), and the sampled one is not (measured 8e-4 to 4e-3 off). A
    reversible couple without R_u (BV at 1e6 s⁻¹ against exact Nernst) is left to
    test_no_solution_is_the_surface_model: there the solver, not the rule, sets the
    3e-4 difference."""
    w = _wave(0.1, n_cycles=2)
    t = np.linspace(0, surface.duration(w), 641)
    m = MixedModel(_spectator(), lay, Ru_ohm=R)
    a = mixed.simulate(m, EL, w, t, Cdl_F=cdl)
    s = mixed.simulate(m, EL, w, t, Cdl_F=cdl, average=False)
    ref = surface.simulate(replace(lay, Ru_ohm=R), AREA, w, t_eval=t, Cdl_F=cdl).current
    ip = np.max(np.abs(ref))
    assert np.max(np.abs(a.current - ref)) < 1e-5 * ip
    assert np.max(np.abs(s.current - ref)) > 5e-4 * ip
    if R == 0:  # the layer's part alone, and nothing left for the solution
        assert np.max(np.abs(a.current_surface - ref + cdl * surface._sweep_rate(w, t))) < 1e-5 * ip
        assert np.max(np.abs(a.current_solution)) < 1e-6 * ip


LEVEL = {"Med": 0, "Med+": 1, "Med2+": 2}  # electrons removed from Med⁰


@pytest.mark.parametrize("R", [0.0, 260.0])
def test_charge_per_interval_is_the_change_of_held_charge(R):
    """Med⁰(s) dissolving, Med⁺ released, Med⁺/Med²⁺ in solution, two cycles, 10 mV grid,
    no C_dl (so the total is faradaic, at E_eff behind R_u): the charge summed over the
    intervals up to each bin edge is the change of F·A·(Γ_Med⁺ + Σ level·∫c dx), the
    surface's and the transported charge, to 1e-5 of its range (measured 2e-6; the
    sampled current, 1.6e-3)."""
    m = replace(_med_solid(S0_mM=S0_P), Ru_ohm=R)
    w = _wave(0.1, -0.1, 0.6, n_cycles=2)
    t = np.linspace(0, surface.duration(w), 281)
    mid = 0.5 * (t[1:] + t[:-1])
    edges = np.concatenate([t[:1], mid, t[-1:]])
    a = mixed.simulate(m, EL, w, t)
    # the states at the bin edges: the solver's steps do not depend on the output times
    b = mixed.simulate(m, EL, w, np.union1d(t, mid))
    at = np.isin(b.time, edges)
    vol = solution.node_volumes(b.x)  # the scheme's volumes (box1Y), not a trapezoid
    held = b.gamma[at, 1] + sum(lv * (b.profiles[s][at] @ vol) for s, lv in LEVEL.items())
    q = F * AREA * (held - held[0])
    assert b.gamma[at, 0][-1] < 0.5 * b.gamma[0, 0]  # the solid did dissolve
    passed = np.concatenate([[0.0], np.cumsum(a.current * np.diff(edges))])
    assert np.max(np.abs(passed - q)) < 1e-5 * np.max(np.abs(q))
    s = mixed.simulate(m, EL, w, t, average=False)
    sampled = np.concatenate([[0.0], np.cumsum(s.current * np.diff(edges))])
    assert np.max(np.abs(sampled - q)) > 1e-4 * np.max(np.abs(q))


def test_engine_charge_is_the_block_charge():
    """solution.simulate(charge=True), the hook any BoundaryBlock follows: q_B of a layer
    with no exchange is F·A·Σ L_j·ΔΓ_j (here n = 1 and 2), and q_F - q_B is the
    solution's charge; the states are those of the run without charge (q only rides)."""
    lay = _chain()
    m = MixedModel(_sol(c=0.2, k0=1e-2, E0=0.3), lay)
    w = _wave(0.1, -0.4, 0.5)
    blk = mixed.LawLayerBlock(m, AREA, w)
    spec = m.solution
    a = solution.simulate(spec, EL, w, boundary=blk, charge=True)
    b = solution.simulate(spec, EL, w, a.time, boundary=blk)
    q = a.charge_at(a.time)
    g = blk.amounts(a.boundary_states)
    expected = F * AREA * ((g[:, 1] - g[0, 1]) + 3 * (g[:, 2] - g[0, 2]))
    np.testing.assert_allclose(q[1], expected, rtol=0, atol=1e-9 * np.max(np.abs(expected)))
    i_sol = a.current_faradaic - a.current_boundary
    sol_q = np.concatenate([[0.0], np.cumsum(0.5 * (i_sol[1:] + i_sol[:-1]) * np.diff(a.time))])
    np.testing.assert_allclose(q[0] - q[1], sol_q, rtol=0, atol=1e-3 * np.max(np.abs(sol_q)))
    # the block's states are fractions of Γ_T
    np.testing.assert_allclose(a.boundary_states, b.boundary_states, rtol=0, atol=1e-6)
    assert b.charge_at is None and b.current_faradaic is None


def test_single_output_time_is_sampled():
    """One output time has no interval: the sampled current, and a note says so."""
    m = MixedModel(_sol(k0=1e-2), _layer(ks=20.0))
    w = _wave(0.1)
    a = mixed.simulate(m, EL, w, np.array([3.0]))
    s = mixed.simulate(m, EL, w, np.array([3.0]), average=False)
    # (the charge states join the solver's error norm, so the steps differ a little)
    assert a.current[0] == pytest.approx(s.current[0], rel=1e-5)
    assert a.current_surface[0] == pytest.approx(s.current_surface[0], rel=1e-5)
    assert a.metadata["mixed_current"] == surface.SINGLE_TIME_NOTE
    assert "mixed_current" not in s.metadata
    assert any("average over each output interval" in x for x in a.metadata["assumptions"])


def test_a_mixed_ca_is_not_fitted_on_the_library_path():
    """Manual §13.3 and §12.1: a CA fit of a mixed model is refused on every path,
    the library's fit.fit_sweeps included (its sweep preparation fits CV, LSV, staircases
    and pulses only), not only fit.yaml/batch and the app."""
    m = mixed.med_model(0.2, 1e-10, 2e-10, E0_2=0.5)
    wave = Waveform("CA", E_start=-0.1, E_step=0.6, duration_s=1.0)
    t = np.linspace(0.02, 1.0, 50)
    sw = fit.Sweep(name="ca", potential=np.full_like(t, 0.5), current_A=np.zeros_like(t),
                   wave=wave, time_s=t)  # fmt: skip
    with pytest.raises(ValueError, match="only CV or LSV can be fitted by simulation"):
        fit.fit_sweeps([sw], m, EL, ["X1.k_des"], workers=1, max_evaluations=2)
