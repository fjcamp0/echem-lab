"""Staircase CV and chronocoulometry as techniques.

Validation logic (the tests named g2 to g5 are items a to d):

a. test_g2, layer under a cyclic staircase, no R_u: a Langmuir layer (mixed.LawLayerBlock,
   n_s = 0) on the core against the closed forms of Montella (2018, Part III, J. Electroanal.
   Chem., doi 10.1016/j.jelechem.2017.12.016, eqs. 16–20): the sampled current at
   γ (eq. 19) and the step average (eq. 20), Λ = 0.01, 1, 100; 1e-6 of |ψ|max;
b. test_g3, the same behind R_u with C_dl (Montella, 2018, Part III, eqs. 30, 35): the step
   average of the total current is [θ_{n-1} − θ_n + K(ζ_n − ζ_{n-1})]/ΔT from the core's own
   Γ and E_eff at the step ends (1e-10), and equals Montella's eq. 30 integrated independently
   (SciPy Radau on (θ, ζ), ρ = 0.03, 0.3, 3, ρΛ = 0.05, K = 0.03, as his Fig. 4);
c. test_g4, staircase of a solution model through engine.run: the sampled current at each
   step's end against Compton et al. (2014, eq. 4.15) with Z_n of eq. 4.19 (p. 80),
   2e-4 of the sampled peak at the default mesh, ΔE 5 and 10 mV;
d. test_g5, γ = 0.3 reproduces the CV: forward peak / Randles–Ševčík = 1.002 ± 0.005 at 5 mV
   (Montella, 2018, Part IV, J. Electroanal. Chem. 817, 73: γ ≈ 0.3, p. 76; γ_opt 0.276–0.287
   in Fig. 1, p. 77), while sampling at the end of each step reads it ~14 % low;
e. chronocoulometry as a charge observation of a CA through engine.run (the integral of
   Cottrell at the engine level; the core's own charge gate is in test_programme.py);
f. the technique labels map onto the structured fields; a staircase on an engine or
   geometry the core does not run is refused by name, never read as a ramp; a fit's data
   time reads the step whose end is nearest.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from echemlab import engine, solution
from echemlab import programme as pg
from echemlab.mechanism import MechanismSpec
from echemlab.mixed import LawLayerBlock, MixedModel
from echemlab.params import Acquisition, Chemistry, Electrode, Numerics, Waveform
from echemlab.surface import MOL_CM2_TO_MOL_M2, SurfaceCouple, SurfaceModel

F = solution.FARADAY
f = solution.F_RT  # F/RT at 298.15 K, the layer's T_K
AREA_MM2 = 1.0
AREA = AREA_MM2 * 1e-6
EL = Electrode(area_mm2=AREA_MM2)
GAMMA = 1e-10  # mol cm⁻²
E0 = 0.1
V = 0.1  # V/s
XI_INIT, XI_REV, DXI = 8.0, -8.0, 0.2  # Montella III's Figs. 3-4: ξ 8 → −8 → 8, Δξ 0.2
ALPHA = 0.5
# Montella's staircase (ΔT = Δξ) as a CV waveform: E = E0 + ξ/f, ΔE = Δξ/f
CV = Waveform("CV", E0 + XI_INIT / f, E0 + XI_REV / f, V)
STEP_V = DXI / f
TIGHT = Numerics(rtol=1e-10, engine="native")


def _layer(lam: float):
    """A Langmuir couple S0 ⇌ S1 + e⁻ with k_s = Λ·f·v (Montella eq. 10, z = 1)."""
    return SurfaceModel(couples=(SurfaceCouple(E0=E0, ks_s=lam * f * V, alpha=ALPHA),),
                        Gamma_mol_cm2=GAMMA)  # fmt: skip


def _psi(current: np.ndarray) -> np.ndarray:
    """Montella's ψ = j/(z²FfΓv), j = I/A (eq. 10)."""
    return current / (AREA * F * f * GAMMA * MOL_CM2_TO_MOL_M2 * V)


def _theta_r(xi):
    """Reversible reduced coverage, eq. 9."""
    return 1.0 / (1.0 + np.exp(xi))


def _closed_form(lam: float, gamma: float):
    """Montella III eqs. 16-20: (sampled at γ, step-averaged) ψ_n for n = 1..n_max."""
    n_rev = round((XI_INIT - XI_REV) / DXI)
    n = np.arange(1, 2 * n_rev + 1)
    xi = XI_REV + np.abs(n - n_rev) * DXI
    thr = _theta_r(xi)
    thr_prev = np.concatenate([[_theta_r(XI_INIT)], thr[:-1]])
    sigma = np.exp(-ALPHA * xi) * (1.0 + np.exp(xi))
    big = np.empty_like(xi)
    carry = 0.0
    for k in range(xi.size):  # eq. 17 as a recursion: Θ_n = Δθ_r,n + Θ_{n-1}·e^{-Λσ_{n-1}ΔT}
        big[k] = thr_prev[k] - thr[k] + carry
        carry = big[k] * np.exp(-lam * sigma[k] * DXI)
    sampled = lam * sigma * big * np.exp(-lam * sigma * gamma * DXI)  # eq. 19
    averaged = big / DXI * (1.0 - np.exp(-lam * sigma * DXI))  # eq. 20
    return sampled, averaged


def _layer_run(lam, gamma, Ru=0.0, Cdl=0.0, numerics=TIGHT):
    """Core run of the layer alone on the staircase: rows = whole-step windows, points at
    each step's end (γ = 1) and, unless γ = 1, at γ. Returns (rows' values, run, prog)."""
    lay = _layer(lam)
    spec = MechanismSpec("no solution", (), (), Ru_ohm=Ru)
    prog = pg.staircase(CV, STEP_V)
    block = LawLayerBlock(MixedModel(MechanismSpec("no solution", (), ()), lay), AREA, prog)
    rows = pg.staircase_rows(prog, "averaged") + pg.staircase_rows(prog, "sampled", 1.0)
    if gamma != 1.0:
        rows += pg.staircase_rows(prog, "sampled", gamma)
    values, sim = pg.run(spec, EL, prog, rows, "total", Cdl_F=Cdl, boundary=block,
                         numerics=numerics)  # fmt: skip
    n = len(prog.legs)
    out = {"averaged": values[:n], "end": values[n : 2 * n]}
    out["gamma"] = values[2 * n :] if gamma != 1.0 else out["end"]
    return out, sim, prog


# ---------------------------------------------------------------------- a. g2
@pytest.mark.parametrize("lam", [0.01, 1.0, 100.0])
def test_g2_layer_staircase_is_montella_iii(lam):
    """g2: averaged (eq. 20) and sampled at γ = 0.25 and 1 (eq. 19) staircase currents
    of a Langmuir layer on the core = Montella III's closed forms, ≤ 1e-6 of |ψ|max
    (1e-13 / 2e-8 measured with a separate integrator)."""
    got, _, _ = _layer_run(lam, 0.25)
    samp, avg = _closed_form(lam, 0.25)
    samp1, _ = _closed_form(lam, 1.0)
    scale = np.max(np.abs(avg))
    assert np.max(np.abs(_psi(got["averaged"]) - avg)) <= 1e-6 * scale
    assert np.max(np.abs(_psi(got["gamma"]) - samp)) <= 1e-6 * scale
    assert np.max(np.abs(_psi(got["end"]) - samp1)) <= 1e-6 * scale
    if lam == 100.0:  # Montella eq. 13: a sampled staircase misses a fast layer's wave
        assert np.max(np.abs(samp1)) < 1e-6 * scale


# ---------------------------------------------------------------------- b. g3
def _montella_eq30(lam, rho, K):
    """Montella eq. 30 (g = 0) integrated leg by leg with SciPy on (θ, ζ, q), the total
    charge q = ∫ψ dT with ψ = (ξ − ζ)/ρ (footnote 6): step averages Δq/ΔT."""

    def rhs(T, y, xi):
        th, zeta = y[0], y[1]
        dth = lam * np.exp(-ALPHA * zeta) * (1.0 - th * (1.0 + np.exp(zeta)))
        return [dth, (xi - zeta + rho * dth) / (rho * K), (xi - zeta) / rho]

    n_rev = round((XI_INIT - XI_REV) / DXI)
    y = np.array([_theta_r(XI_INIT), XI_INIT, 0.0])
    out = []
    for n in range(1, 2 * n_rev + 1):
        xi = XI_REV + abs(n - n_rev) * DXI
        sol = solve_ivp(rhs, (0.0, DXI), y, method="Radau", rtol=1e-11, atol=1e-14,
                        args=(xi,))  # fmt: skip
        out.append((sol.y[2, -1] - y[2]) / DXI)
        y = sol.y[:, -1]
    return np.array(out)


@pytest.mark.parametrize("rho", [pytest.param(0.03, marks=pytest.mark.slow), 0.3, 3.0])
def test_g3_layer_staircase_behind_ru_and_cdl_is_montella_eq35(rho):
    """g3: behind R_u with C_dl, the core's step average of the total current is eq. 35
    from its own Γ and E_eff at the step ends (≤ 1e-10 of |ψ|max: q_C is a charge, the
    jump's C_dl·ΔE included), and equals Montella's eq. 30 integrated apart (≤ 1e-6)."""
    K, lam = 0.03, 0.05 / rho
    gamma_m2 = GAMMA * MOL_CM2_TO_MOL_M2
    Ru = rho / (f**2 * F * AREA * gamma_m2 * V)  # eq. 28, z = 1
    Cdl = K * F * f * AREA * gamma_m2
    got, sim, prog = _layer_run(lam, 1.0, Ru=Ru, Cdl=Cdl)
    n = len(prog.legs)
    ends = sim.out_legs == np.arange(n)  # the γ = 1 points: one output per step end
    assert ends.all() and sim.time.size == n
    th = sim.boundary_states[:, 0]  # reduced fraction θ = Γ_S0/Γ_T (the block's state)
    zeta = f * (sim.potential_eff - E0)
    th_prev = np.concatenate([[_theta_r(XI_INIT)], th[:-1]])
    zeta_prev = np.concatenate([[XI_INIT], zeta[:-1]])  # at rest: E_eff(0) = E_start
    eq35 = (th_prev - th + K * (zeta - zeta_prev)) / DXI
    avg = _psi(got["averaged"])
    scale = np.max(np.abs(avg))
    assert np.max(np.abs(avg - eq35)) <= 1e-10 * scale
    assert np.max(np.abs(avg - _montella_eq30(lam, rho, K))) <= 1e-6 * scale


# ---------------------------------------------------------------------- c, d. g4, g5
def _compton_scv(E: np.ndarray, dt: float, gamma: float, chem: Chemistry) -> np.ndarray:
    """Compton 2014 eq. 4.15 (Z_n eq. 4.19), sampled at γ of each step: planar, reversible,
    equal D, c_B* = 0 (e^θ₀ = ∞), θ = nF(E − E⁰)/RT; IUPAC sign (reduction < 0)."""
    D = chem.D_ox_cm2_s * 1e-4
    th = chem.n * f * (E - chem.E0)
    zn = _theta_r(th) - _theta_r(np.concatenate([[np.inf], th[:-1]]))
    out = np.empty(E.size)
    for p in range(E.size):
        t_np = (p - np.arange(p + 1) + gamma) * dt  # from the start of step n to the sample
        out[p] = -F * AREA * D * chem.c_ox_mM / math.sqrt(math.pi * D) * np.sum(
            zn[: p + 1] / np.sqrt(t_np))  # fmt: skip
    return out


def _stair(step_V: float, sampling="sampled", gamma=1.0) -> Waveform:
    """The reversible CV 0.3 → −0.3 → 0.3 V at 0.1 V/s as a staircase."""
    acq = Acquisition("staircase", sampling, step_V=step_V,
                      gamma=gamma if sampling == "sampled" else 1.0)  # fmt: skip
    return Waveform("CV", 0.3, -0.3, 0.1, acquisition=acq)


@pytest.mark.slow
@pytest.mark.parametrize("step_V", [0.005, 0.01])
def test_g4_solution_staircase_is_compton_eq_4_15(step_V):
    """g4: engine.run of a staircase CV (native core, default mesh) samples each step's
    end at Compton's eq. 4.15, ≤ 2e-4 of the sampled peak (measured 8e-6 / 1e-5)."""
    chem = Chemistry()
    r = engine.run(chem, EL, _stair(step_V), numerics=Numerics(engine="native"))
    ref = _compton_scv(r.potential, step_V / 0.1, 1.0, chem)
    assert r.potential.size == round(1.2 / step_V)
    assert np.max(np.abs(r.current - ref)) <= 2e-4 * np.max(np.abs(ref))
    assert "staircase" in r.metadata["solution_current"]


@pytest.mark.slow
def test_g5_sampling_at_gamma_0_3_reproduces_the_cv_peak():
    """At γ = 0.3 the forward peak of a 5 mV staircase is the CV's (Randles–Ševčík,
    χ_p = 0.4463) to 1.002 ± 0.005 (measured 1.0017); sampled at the end of each step it is
    ~14 % low (0.861), the PalmSens default's reading; eq. 4.15 holds at γ = 0.3 too."""
    chem = Chemistry()
    D = chem.D_ox_cm2_s * 1e-4
    rs = 0.4463 * F * AREA * chem.c_ox_mM * math.sqrt(f * 0.1 * D)
    native = Numerics(engine="native")
    r = engine.run(chem, EL, _stair(0.005, gamma=0.3), numerics=native)
    half = r.current.size // 2
    assert abs(np.max(-r.current[:half]) / rs - 1.002) <= 0.005
    ref = _compton_scv(r.potential, 0.05, 0.3, chem)
    assert np.max(np.abs(r.current - ref)) <= 2e-4 * np.max(np.abs(ref))
    end = engine.run(chem, EL, _stair(0.005), numerics=native)
    assert 0.85 < np.max(-end.current[:half]) / rs < 0.87


def test_an_averaged_staircase_carries_the_charging_current():
    """Averaged: each step's mean includes C_dl·ΔE/Δt = C_dl·v (the jump's charge); the
    faradaic part is reported apart."""
    chem = Chemistry()
    cdl = 1e-7
    r = engine.run(chem, EL, _stair(0.05, "averaged"), Cdl_F=cdl,
                   numerics=Numerics(engine="native"))  # fmt: skip
    slope = np.sign(np.diff(np.concatenate([[0.3], r.potential])))
    np.testing.assert_allclose(r.current - r.current_faradaic, cdl * 0.1 * slope, rtol=1e-9)


# ---------------------------------------------------------------------- e. chronocoulometry
def test_chronocoulometry_through_engine_run_is_the_integral_of_cottrell():
    """Waveform.observation "charge" on a CA: engine.run returns q(t) − q(0⁻) in `charge`
    (the integral of Cottrell, ≤ 5e-5 from the first output at mesh_refine 2, the charge gate),
    the sampled current in `current`, and the observation named in the metadata. The
    t = 0 sample holds the Nernst row's jump charge (node 0's half-cell storage,
    first order in the mesh; 4.4e-3 of q(10 ms) here), cathodic, not 0."""
    chem = Chemistry()
    wave = Waveform("CA", E_start=0.5, E_step=-0.5, duration_s=1.0, observation="charge")
    t = np.linspace(0.0, 1.0, 101)
    # Soft Potato chosen: the core runs it
    r = engine.run(chem, EL, wave, t_eval=t, numerics=Numerics(mesh_refine=2.0))
    D = chem.D_ox_cm2_s * 1e-4
    ref = -2 * F * AREA * chem.c_ox_mM * np.sqrt(D * t / np.pi)
    assert -1e-2 * abs(ref[1]) <= r.charge[0] < 0.0
    assert np.max(np.abs(r.charge[1:] / ref[1:] - 1)) <= 5e-5
    cott = -F * AREA * chem.c_ox_mM * np.sqrt(D / (np.pi * t[1:]))
    assert np.max(np.abs(r.current[1:] / cott - 1)) <= 1e-3
    assert "chronocoulometry" in r.metadata["observation"]


def test_a_charge_observation_belongs_to_a_ca():
    """Chronocoulometry is a charge observation of a CA, not of a sweep."""
    with pytest.raises(ValueError, match="made on a CA"):
        Waveform("CV", observation="charge").validate()
    with pytest.raises(ValueError, match="observation must be"):
        Waveform("CA", observation="flux").validate()


# ---------------------------------------------------------------------- f. labels, refusals
def test_technique_labels_and_refusals():
    """Labels are views of the fields; a radial electrode or a second-order step cannot run
    on the core's staircase and is refused by name (never a ramp substitute)."""
    assert engine.technique_label(_stair(0.01)) == "Staircase CV"
    assert engine.technique_label(Waveform("CA", observation="charge")) == "Chronocoulometry"
    assert engine.technique_label(Waveform("LSV")) == "LSV"
    disc = Electrode(geometry="disc", disc_radius_mm=0.005)
    if engine.native_refusal(Chemistry(), disc, _stair(0.01)):
        with pytest.raises(ValueError, match="Staircase CV runs on the native engine only"):
            engine.run(Chemistry(), disc, _stair(0.01))


def test_a_data_time_reads_the_step_whose_end_is_nearest():
    """staircase_index: n·Δt → step n − 1 (0-based), within ±Δt/2; near 0 the rest (−1);
    past the end the last step. engine.run at data times repeats each step's datum."""
    prog = pg.staircase(Waveform("LSV", 0.3, 0.2, 0.1), 0.01)  # 10 steps of 0.1 s
    t = np.array([0.0, 0.04, 0.1, 0.14, 0.26, 1.0, 1.2])
    assert engine.staircase_index(prog, t).tolist() == [-1, -1, 0, 0, 2, 9, 9]
    wave = Waveform("LSV", 0.3, -0.3, 0.1,
                    acquisition=Acquisition("staircase", "sampled", step_V=0.05))  # fmt: skip
    native = Numerics(engine="native")
    full = engine.run(Chemistry(), EL, wave, numerics=native)
    t_data = np.arange(13) * 0.5  # the rest, then each step's nominal end
    at = engine.run(Chemistry(), EL, wave, t_eval=t_data, numerics=native)
    assert at.current[0] == 0.0 and at.potential[0] == 0.3
    np.testing.assert_array_equal(at.current[1:], full.current)
    np.testing.assert_array_equal(at.potential[1:], full.potential)


# ---------------------------------------------------------------------- g. fit
@pytest.mark.slow
def test_a_staircase_file_is_fitted_with_the_staircase_observation():
    """Fit: a staircase data set (sampled at each step's end, the E_start rest point
    first, as PalmSens records it) is fitted with the staircase observation, never a ramp
    substitute: k0 is recovered from a wrong start (1 %); the ramp model, fitted to the
    same data, lands elsewhere (end-of-step sampling reads a lower, kinetics-like wave)."""
    from echemlab import fit

    truth = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3)
    acq = Acquisition("staircase", "sampled", step_V=0.02)
    wave = Waveform("LSV", 0.3, -0.3, 0.1, acquisition=acq)
    native = Numerics(engine="native")
    data = engine.run(truth, EL, wave, numerics=native)
    E = np.concatenate([[0.3], data.potential])
    i = np.concatenate([[0.0], data.current])
    guess = Chemistry(kinetics="butler_volmer", k0_cm_s=6e-3)
    out = fit.fit_sweeps([fit.Sweep("stair", E, i, wave)], guess, EL, ["k0_cm_s"],
                         workers=1, numerics=native, max_evaluations=40)  # fmt: skip
    assert out.values["k0_cm_s"] == pytest.approx(2e-3, rel=1e-2)
    assert out.r2 > 0.9999
    ramp = Waveform("LSV", 0.3, -0.3, 0.1)
    as_ramp = fit.fit_sweeps([fit.Sweep("ramp", E, i, ramp)], guess, EL, ["k0_cm_s"],
                             workers=1, numerics=native, max_evaluations=40)  # fmt: skip
    assert abs(as_ramp.values["k0_cm_s"] / 2e-3 - 1) > 0.1


def test_a_charge_observation_round_trips_through_fit_yaml():
    """Saved format: `observation: charge` is written for a
    chronocoulometry only, read back equal; a CA without it reads as currents; an unknown
    value is refused by name."""
    from pathlib import Path

    import yaml

    from echemlab.config import from_yaml, to_yaml

    src = Path(__file__).parent / "fixtures" / "v1_0" / "fit_simple_ec.yaml"
    base = from_yaml(src.read_text(encoding="utf-8"))
    cc = Waveform("CA", E_start=0.5, E_step=-0.5, duration_s=1.0, observation="charge")
    cfg = replace(base, waveform=cc)
    body = yaml.safe_load(to_yaml(cfg))
    assert body["waveform"]["observation"] == "charge"
    assert from_yaml(to_yaml(cfg)).waveform == cc
    ca = replace(cc, observation="current")
    assert "observation" not in yaml.safe_load(to_yaml(replace(base, waveform=ca)))["waveform"]
    body["waveform"]["observation"] = "flux"
    with pytest.raises(ValueError, match="observation must be"):
        from_yaml(yaml.safe_dump(body)).waveform.validate()
