"""The charge of the t = 0 projection onto the Nernst rows.

Without R_u a reversible couple (k⁰ None: node-0 Nernst rows) that does not start at rest
starts with a potential step from the bulk as entered, and node 0 is projected onto the
rows at E_start. That projection's charge is now counted in q_F and q_B (recorded as
metadata["algebraic"]["start_charge_C"], apart from the potential jumps) and the interval
average reads the programme's start as q(0⁻) = 0. Closed forms checked here:

- the averaged i(0) of a reversible non-rest CV start is Cottrell's reversible step
  averaged over the first bin, −2nFAc√(D/πτ)/(1 + θ), θ = exp(nF(E_start − E⁰)/RT), to
  1e-4 (measured 4.1e-5 on Normal: the 0.25 mV of sweep in the bin; 3.8e-2 before);
- chronocoulometry without R_u: q(t) − q(0⁻) does not depend on E_start (both starts are a
  step from the bulk to E_step), so the Anson intercept equals the rest start's;
- the sensitivities of q carry the start charge (∂q/∂A = q/A, ∂q/∂c = q/c: the run is
  linear in both);
- behind R_u nothing is counted (the cell starts at rest, `_at_rest`).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from echemlab import engine, fit, lumping, mixed, solution, surface
from echemlab import programme as pg
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import NUMERICS_PRESETS, Chemistry, Electrode, Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

NORMAL = NUMERICS_PRESETS["Normal"]
EL = Electrode()  # the default disc, 7.07 mm²
# the simple case: E_start 130 mV positive of E⁰ with Ox only, θ = e^(−5.06)
CV = Waveform(technique="CV", E_start=-0.13, E_vertex=-0.5, scan_rate_V_s=1.0)
REST_E = 0.4  # c_R/c_O = e^(−15.6) at rest there: a start charge of ~1e-16 C


def _ca(e_start: float) -> Waveform:
    """A 0.1 s chronocoulometry step to −0.4 V (diffusion-limited) from e_start."""
    return Waveform(technique="CA", E_start=e_start, E_step=-0.4, duration_s=0.1,
                    observation="charge")  # fmt: skip


def _cottrell_first_bin(chem: Chemistry, el: Electrode, wave: Waveform, tau: float) -> float:
    """Cottrell's reversible step from the bulk (Ox only) to E_start, averaged over [0, τ]:
    −2nFAc√(D/πτ)/(1 + ξθ), ξ = √(D_O/D_R), θ = exp(nF(E − E⁰)/RT) (Bard and Faulkner,
    eq. 5.4.17 integrated over the bin)."""
    d_o, d_r = chem.D_ox_cm2_s * 1e-4, chem.D_red_cm2_s * 1e-4  # m² s⁻¹
    theta = math.exp(chem.n * solution.F_RT * (wave.E_start - chem.E0))
    c = chem.c_ox_mM  # mM = mol m⁻³
    i_avg = 2 * chem.n * solution.FARADAY * el.area_m2 * c * math.sqrt(d_o / (math.pi * tau))
    return -i_avg / (1 + math.sqrt(d_o / d_r) * theta)


def _first_bin(time: np.ndarray, wave: Waveform) -> tuple[float, float]:
    """(start, end) of the interval average's bin of the first output time."""
    _, back, lo, hi = surface._interval_edges(np.asarray(time, float), wave)
    return float(lo[back[0]]), float(hi[back[0]])


def test_averaged_i0_of_a_non_rest_start_is_cottrells_first_bin():
    """i(0) of the reversible non-rest CV start, Normal and refined, against the closed form
    (to 1e-4; measured 4.1e-5, the sweep inside the bin), and Normal against refined (1e-5;
    measured 1.6e-6; 1.9e-2 before the start charge was counted). The start charge is
    recorded and kept out of the jumps."""
    chem = Chemistry()
    sims = [engine.run(chem, EL, CV, numerics=n) for n in (NORMAL, NORMAL.refined())]
    lo, hi = _first_bin(sims[0].time, CV)
    assert lo == 0.0 and sims[0].time[0] == 0.0
    ref = _cottrell_first_bin(chem, EL, CV, hi - lo)
    for sim in sims:
        assert sim.current[0] == pytest.approx(ref, rel=1e-4)
    assert sims[0].current[0] == pytest.approx(sims[1].current[0], rel=1e-5)
    alg = sims[0].metadata["algebraic"]
    assert alg["jumps"] == []  # a sweep has no potential jump
    # the step's charge to O(first mesh step): −1.75 nC here, Cottrell's from 0 to 0⁺
    assert alg["start_charge_C"] < 0.0


def test_a_ramp_window_from_t0_carries_the_start_charge():
    """programme.observe's ramp windows (leg None) read q(0⁻) at the programme's start, so
    the first datum on the programme route is the same closed form as the engine's."""
    spec = lumping.reduce(engine.resolve(Chemistry(), None)).spec
    t = solution._output_times(CV, solution._programme(CV), None)
    prog, rows, _ = pg.compile_waveform(CV, t)
    data, sim = pg.run(spec, EL, prog, rows, "faradaic", numerics=Numerics(engine="native"))
    lo, hi = rows[0].start, rows[0].end
    assert lo == 0.0
    assert data[0] == pytest.approx(_cottrell_first_bin(Chemistry(), EL, CV, hi - lo),
                                    rel=1e-4)  # fmt: skip
    q_hi = sim.charge_at.charges([hi])[0, 0]
    assert data[0] == pytest.approx(q_hi / (hi - lo), rel=1e-12)


def test_chronocoulometry_does_not_depend_on_e_start_without_r_u():
    """Without R_u both starts are a step from the bulk to E_step: q(t) − q(0⁻) agrees from
    the non-rest and the rest start to 1e-9 (identical to 8 digits on Normal; 2.7e-4 apart
    before, the uncounted start charge, 1.75 nC). So does the Anson intercept, and it is
    the rest start's (+2.1e-11 C on Normal; +1.77e-9 C from the non-rest start before)."""
    sims = {e: engine.run(Chemistry(), EL, _ca(e), numerics=NORMAL) for e in (-0.13, REST_E)}
    q = {e: np.asarray(s.charge, float) for e, s in sims.items()}
    t = np.asarray(sims[REST_E].time, float)
    np.testing.assert_array_equal(sims[-0.13].time, t)
    late = t > 0.0
    np.testing.assert_allclose(q[-0.13][late], q[REST_E][late], rtol=1e-9)
    start = sims[-0.13].metadata["algebraic"]["start_charge_C"]
    assert start < 0.0 and abs(start) > 1e3 * abs(q[-0.13][late] - q[REST_E][late]).max()
    fit = t >= 5e-3
    icpt = {e: np.polyfit(np.sqrt(t[fit]), q[e][fit], 1)[1] for e in q}
    assert abs(icpt[-0.13] - icpt[REST_E]) <= 1e-3 * abs(start)
    assert abs(icpt[-0.13]) <= 0.05 * abs(start)  # no spurious "adsorbed" charge


def test_nothing_is_counted_behind_r_u():
    """Behind R_u the cell starts at rest at E_start (`_at_rest`): no start charge."""
    sim = engine.run(Chemistry(Ru_ohm=100.0), EL, CV, numerics=NORMAL)
    alg = sim.metadata.get("algebraic")
    assert alg is None or alg["start_charge_C"] is None


def test_charge_sensitivities_carry_the_start_charge():
    """∂q_F/∂A and ∂q_F/∂c of a non-rest Nernst-row start: the run is linear in both, so they
    are q_F/A and q_F/c, the start charge included (3.8e-2 of q_F at the first time read:
    without it in ∂y₀/∂p the columns missed that much)."""
    spec = lumping.reduce(engine.resolve(Chemistry(), None)).spec
    el = Electrode(area_mm2=7.0)
    t = solution._output_times(CV, solution._programme(CV), None)
    prog, rows, _ = pg.compile_waveform(CV, t)
    keys = ("E.area_mm2", "S.c_mM")
    _, sim = pg.run(spec, el, prog, rows, "faradaic", numerics=Numerics(engine="native"),
                    sens_keys=keys)  # fmt: skip
    assert sim.sens.unanswered == {}
    start = sim.metadata["algebraic"]["start_charge_C"]
    tq = np.array([2.5e-4, 1e-3, 0.37])
    q = sim.charge_at.charges(tq)[0]
    assert abs(start / q[0]) > 1e-4  # the start charge matters at the first time read
    dq = sim.sens.charge_at.charges(tq)[0]
    np.testing.assert_allclose(dq[:, 0], q / el.area_mm2, rtol=1e-6)
    np.testing.assert_allclose(dq[:, 1], q / spec.get("S.c_mM"), rtol=1e-6)


def test_the_fits_averaged_sensitivities_read_the_first_bin_from_q0_minus():
    """fit._simulate_sens (the averaged native CV, fit.py's `start=True` read): the run is
    linear in A and c, so ∂i/∂A = i/A and ∂i/∂c = i/c: to 1e-9 at i(0) (measured 4e-16 and
    2.7e-11 on Windows x86) and to 1e-9 of the column's maximum over the curve (3.4e-11).
    The margin is ≥ 29×, and round-off of this size does not move by 1e-9 across
    platforms. Without
    `start=True` the first bin reads q(hi) − q(0⁺) and misses ∂(start charge)/∂p: both
    columns were 3.8e-2 off at i(0) (measured with the keyword dropped)."""
    spec = lumping.reduce(engine.resolve(Chemistry(), None)).spec
    t = solution._output_times(CV, solution._programme(CV), None)
    job = (spec, Electrode(area_mm2=7.0), CV, t, None, NORMAL)
    cur, d, _ = fit._simulate_sens((job, False, ("E.area_mm2", "S.c_mM")))
    assert np.argmax(np.abs(cur)) == 0  # i(0) is the run's largest current
    for k, p in enumerate((7.0, spec.get("S.c_mM"))):
        assert d[0, k] == pytest.approx(cur[0] / p, rel=1e-9)
        # over the curve against its maximum: data near i = 0 carry round-off only
        assert np.abs(d[:, k] - cur / p).max() <= 1e-9 * np.abs(cur / p).max()


def _mixed_red_only() -> mixed.MixedModel:
    """A reversible solution couple (E⁰ 0) with Red only, beside a k_s 50 s⁻¹ layer, no R_u:
    started at E⁰ (θ = 1) it is far from rest, and half of Red is projected to Ox at t = 0."""
    sol = MechanismSpec("E", (SpeciesSpec("Ox", 1e-5, 0.0), SpeciesSpec("Red", 1e-5, 0.5)),
                        (ElectronTransfer("Ox", "Red", 0.0, 1, None),))  # fmt: skip
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=50.0, alpha=0.5),),
                       Gamma_mol_cm2=1e-10)  # fmt: skip
    return mixed.MixedModel(sol, lay)


@pytest.mark.slow  # ~8 s: five mixed runs
def test_the_mixed_averaged_sensitivities_read_the_first_bin_from_q0_minus():
    """mixed.simulate's ∂i/∂p (layers._averaged_sens, its `start=True` read) against central
    differences of the plain run, at i(0) and over the curve, for ET1.E0 (to 1e-5 at i(0);
    measured 5.8e-7, the differences' own error, unchanged by Richardson; 4.5e-6 over the
    curve, to 1e-4) and S.c_mM (to 1e-7; measured 3e-11 and 1.1e-8 over the curve, to 1e-6).
    Margins ≥ 17×; the residuals are the differences' truncation, not round-off, so they
    hold on macOS ARM and Linux. Without `start=True` both were 3.8e-2 off at i(0)."""
    model = _mixed_red_only()
    el = Electrode(area_mm2=7.0)
    wave = Waveform("CV", E_start=0.0, E_vertex=0.4, scan_rate_V_s=0.5)
    keys = ("ET1.E0", "S.c_mM")
    base = mixed.simulate(model, el, wave, numerics=NORMAL, sens_keys=keys)
    assert base.sens.unanswered == {}
    sol = model.solution
    for key, h, tol_0, tol_all in (("ET1.E0", 1e-5, 1e-5, 1e-4),
                                   ("S.c_mM", 0.5e-4, 1e-7, 1e-6)):  # fmt: skip
        v = sol.get(key)
        runs = [mixed.simulate(replace(model, solution=sol.with_value(key, x)), el, wave,
                               numerics=NORMAL).current for x in (v + h, v - h)]  # fmt: skip
        fd = (runs[0] - runs[1]) / (2 * h)
        dk = base.sens.current[:, base.sens.keys.index(key)]
        assert dk[0] == pytest.approx(fd[0], rel=tol_0), key
        assert np.abs(dk - fd).max() <= tol_all * np.abs(fd).max(), key
