"""A CPE on staircases, steps and chronocoulometry.

At R_u = 0 the CPE's closed form on a programme of legs (programme.cpe_rows): its charge is the
fractional integral of order 1 − α of E − E_start, Σ_j ΔE_j·τ^(1−α)/Γ(2 − α) +
Δv_j·τ^(2−α)/Γ(3 − α), its current the derivative. Behind R_u its R–C ladder as the core's
series element, resolved to the programme's shortest leg, window or sample lag,
C_∞ with the trapezoid's end correction (engine.programme_cpe_ladder), observed "total"
with its charge q_S. Checks:

- the closed form: a single step is Q·ΔE·t^−α/Γ(1 − α) (charge Q·ΔE·t^(1−α)/Γ(2 − α)), a
  ramp's current is ψ_α (background.cpe_column), the charge's derivative is the current,
  α → 1 is C_dl;
- R_u = 0: engine.run, surface.simulate (kinetic and Nernstian layers) and mixed.simulate
  add exactly Q times the closed form to the total, the faradaic part unchanged;
- behind R_u: a blank step is the R–CPE circuit's Mittag-Leffler current and charge (Talbot
  inversion of its Laplace transform), α → 1 is the capacitor C_dl = Q, R_u → 0 is the
  closed form, the ladder resolution converges, and the cost against the C_∞ run;
- the fit's staircase column is the closed form, and a Q projected on it comes back;
- pulses keep their refusal (tests/test_pulse_techniques.py).
"""

from dataclasses import replace
from math import gamma

import numpy as np
import pytest

from echemlab import background as bgm
from echemlab import engine, fit, mixed, surface
from echemlab import programme as pg
from echemlab.mixed import MixedModel
from echemlab.params import Acquisition, Chemistry, Electrode, Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

NATIVE = Numerics(engine="native")
EL = Electrode(area_mm2=3.0)
Q, ALPHA = 1e-5, 0.8
# a staircase LSV (45 steps of 20 mV at 0.1 V/s: 0.2 s each) through the couple at 0 V, from
# where the Ox-only bulk is at rest, so the R_u = 0 run starts from the bulk the run behind
# R_u starts from
LSV = Waveform("LSV", E_start=0.5, E_vertex=-0.4, scan_rate_V_s=0.1)
ENDS = 0.2 * np.arange(1, 46)  # each step's nominal end: the stamp a fit gives its datum
AVG = replace(LSV, acquisition=Acquisition("staircase", "averaged", step_V=0.02))
END = replace(LSV, acquisition=Acquisition("staircase", "sampled", step_V=0.02))
WIN = replace(LSV, acquisition=Acquisition("staircase", "sampled", gamma=0.5, window_s=0.01,
                                           step_V=0.02))  # fmt: skip
BV = Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2, Ru_ohm=200.0)
BLANK = replace(BV, k0_cm_s=1e-12)  # no faradaic current to speak of: the R–CPE circuit
LAYER = SurfaceModel(couples=(SurfaceCouple(E0=0.3, ks_s=10.0),), Gamma_mol_cm2=1e-10)
AREA = 3e-6  # m², EL's


def _talbot(F, t: float, M: int = 32) -> float:
    """Inverse Laplace transform of F at t > 0, fixed Talbot contour (Abate & Valkó 2004;
    as tests/test_cpe_ru.py)."""
    r = 2.0 * M / (5.0 * t)
    k = np.arange(1, M)
    th = k * np.pi / M
    cot = 1.0 / np.tan(th)
    s = r * th * (cot + 1j)
    sigma = th + (th * cot - 1.0) * cot
    terms = np.exp(t * s) * F(s) * (1.0 + 1j * sigma)
    return float(r / M * (0.5 * np.exp(r * t) * F(r).real + terms.real.sum()))


def _rel(a, b) -> float:
    """Largest |a − b| per the largest |b|."""
    return float(np.abs(np.asarray(a) - b).max() / np.abs(b).max())


# ---- the closed form -----------------------------------------------------------------------


def test_a_single_step_is_the_power_law_and_its_charge():
    """One jump ΔE at t = 0 from rest: i/Q = ΔE·t^−α/Γ(1 − α), q/Q = ΔE·t^(1−α)/Γ(2 − α);
    a sample at the jump reads 0 (the core's t = 0 convention)."""
    prog = pg.Programme(((0.0, 1.0, 0.2, 0.0),), E_start=0.5)
    t = np.geomspace(1e-4, 1.0, 9)
    dE = -0.3
    np.testing.assert_allclose(pg.cpe_current(prog, t, np.zeros(9, int), ALPHA),
                               dE * t**-ALPHA / gamma(1 - ALPHA), rtol=1e-13)  # fmt: skip
    np.testing.assert_allclose(pg.cpe_charge(prog, t, ALPHA),
                               dE * t ** (1 - ALPHA) / gamma(2 - ALPHA), rtol=1e-13)  # fmt: skip
    assert pg.cpe_current(prog, [0.0], [0], ALPHA)[0] == 0.0
    assert pg.cpe_charge(prog, [0.0], ALPHA)[0] == 0.0


def test_on_a_ramp_the_current_is_the_cpe_column():
    """No jumps: the programme's current is background.cpe_column (ψ_α) of the same CV."""
    cv = Waveform("CV", 0.5, -0.4, 0.1)
    prog = pg.from_waveform(cv)
    t = np.linspace(0.0, surface.duration(cv), 301)
    got = pg.cpe_current(prog, t, prog.leg_of(t), ALPHA)
    np.testing.assert_allclose(got, bgm.cpe_column(cv, t, ALPHA), rtol=1e-12, atol=1e-15)


def test_the_charge_is_the_integral_of_the_current_inside_a_leg():
    """Central differences of q inside a staircase step equal the current there."""
    prog = pg.from_waveform(END)
    leg = prog.legs[5]
    t = np.linspace(leg.t0 + 0.02, leg.t1 - 0.02, 7)
    h = 1e-6
    dq = (pg.cpe_charge(prog, t + h, ALPHA) - pg.cpe_charge(prog, t - h, ALPHA)) / (2 * h)
    np.testing.assert_allclose(dq, pg.cpe_current(prog, t, np.full(7, 5), ALPHA), rtol=1e-6)


def test_alpha_to_one_is_the_capacitors_staircase_column():
    """α → 1: a window that starts at its jump reads ΔE/w, the others ≈ 0, as
    engine.staircase_charging (C_dl's column); q → E − E_start."""
    t = ENDS
    a = 1.0 - 1e-7
    for wave in (AVG, END, WIN):
        np.testing.assert_allclose(engine.cpe_programme_column(wave, t, a),
                                   engine.staircase_charging(wave, t), atol=1e-5)  # fmt: skip
    prog = pg.from_waveform(END)
    tq = np.linspace(0.01, 8.99, 50)
    np.testing.assert_allclose(pg.cpe_charge(prog, tq, a), prog.potential(tq) - 0.5, atol=1e-6)


def test_resolution_is_the_shortest_leg_window_or_lag():
    """cpe_resolution: the window when shorter than the step; a point's lag from its jump;
    a lag of 0 (a sample at the jump) left out."""
    prog, rows, _ = pg.compile_waveform(WIN)
    assert pg.cpe_resolution(prog, rows) == pytest.approx(0.01)
    prog, rows, _ = pg.compile_waveform(END)
    assert pg.cpe_resolution(prog, rows) == pytest.approx(0.2)
    ca = Waveform("CA", E_start=0.5, E_step=0.2, duration_s=1.0)
    prog, rows, _ = pg.compile_waveform(ca, np.array([0.0, 1e-3, 0.5]))
    assert pg.cpe_resolution(prog, rows) == pytest.approx(1e-3)


# ---- R_u = 0: the closed form added ---------------------------------------------------------


@pytest.mark.parametrize("wave", [AVG, END, WIN], ids=["averaged", "end", "window"])
def test_ru0_staircase_adds_q_times_the_closed_form(wave):
    """engine.run at R_u = 0: total − the faradaic run = Q·cpe_programme_column, the
    faradaic data unchanged; metadata names the closed form. The column reads each datum
    by its step's nominal end (engine.staircase_index), as a fit stamps it."""
    chem0 = replace(BV, Ru_ohm=0.0)
    with_cpe = engine.run(chem0, EL, wave, numerics=NATIVE, cpe=(Q, ALPHA))
    bare = engine.run(chem0, EL, wave, numerics=NATIVE)
    col = engine.cpe_programme_column(wave, ENDS, ALPHA)
    np.testing.assert_allclose(with_cpe.current - bare.current, Q * col, rtol=1e-12, atol=1e-18)
    np.testing.assert_array_equal(with_cpe.current_faradaic, bare.current_faradaic)
    assert with_cpe.metadata["cpe"]["form"] == engine.CPE_STEP_NOTE


@pytest.mark.parametrize("observation", ["current", "charge"])
def test_ru0_step_adds_q_times_the_closed_form(observation):
    """A CA of currents (sampled) and chronocoulometry (the core's rows) at R_u = 0:
    Q·ΔE·t^−α/Γ(1 − α) or Q·ΔE·t^(1−α)/Γ(2 − α) added."""
    chem0 = replace(BV, Ru_ohm=0.0)
    ca = Waveform("CA", E_start=0.5, E_step=0.2, duration_s=1.0, observation=observation)
    t = np.geomspace(1e-3, 1.0, 21)
    numerics = NATIVE  # a CA of currents ran on Soft Potato here until it left the runtime
    with_cpe = engine.run(chem0, EL, ca, t_eval=t, numerics=numerics, cpe=(Q, ALPHA))
    bare = engine.run(chem0, EL, ca, t_eval=t, numerics=numerics)
    if observation == "current":
        np.testing.assert_allclose(with_cpe.current - bare.current,
                                   Q * -0.3 * t**-ALPHA / gamma(1 - ALPHA), rtol=1e-10)  # fmt: skip
    else:
        want = Q * -0.3 * t ** (1 - ALPHA) / gamma(2 - ALPHA)
        np.testing.assert_allclose(with_cpe.charge - bare.charge, want, rtol=1e-10)


def test_ru0_layers_and_mixed_add_the_closed_form():
    """surface.simulate (a kinetic layer on the core, a Nernstian layer's closed form) and
    mixed.simulate at R_u = 0 add Q·cpe_programme_column; a mixed model's current_solution
    stays faradaic."""
    for layer in (LAYER, replace(LAYER, couples=(SurfaceCouple(E0=0.3, ks_s=np.inf),))):
        a = surface.simulate(layer, AREA, END, cpe=(Q, ALPHA))
        b = surface.simulate(layer, AREA, END)
        np.testing.assert_allclose(a.current - b.current,
                                   Q * engine.cpe_programme_column(END, ENDS, ALPHA),
                                   rtol=1e-12, atol=1e-18)  # fmt: skip
        assert a.metadata["cpe"]["form"] == engine.CPE_STEP_NOTE
    model = MixedModel(engine.as_spec(replace(BV, Ru_ohm=0.0)), LAYER)
    a = mixed.simulate(model, EL, END, cpe=(Q, ALPHA))
    b = mixed.simulate(model, EL, END)
    np.testing.assert_allclose(a.current - b.current,
                               Q * engine.cpe_programme_column(END, ENDS, ALPHA),
                               rtol=1e-12, atol=1e-18)  # fmt: skip
    np.testing.assert_array_equal(a.current_solution, b.current_solution)


# ---- behind R_u: the ladder on the core -----------------------------------------------------


@pytest.mark.parametrize("observation", ["current", "charge"])
def test_a_blank_step_behind_ru_is_the_mittag_leffler_circuit(observation):
    """R_u in series with the CPE, a step ΔE from rest: Laplace (ΔE/s)·Qs^α/(1 + R_uQs^α)
    for the current, over s once more for the charge. Measured 5.1e-5 (current, at the
    first sample: the resolution's edge) and 7.4e-6 (charge) of the largest; without the
    C_∞ end correction 1.5e-4 and 6.3e-5. The asserted bounds are 1e-4 (current) and 2e-5
    (charge)."""
    dE, R = -0.3, BLANK.Ru_ohm
    ca = Waveform("CA", E_start=0.5, E_step=0.5 + dE, duration_s=1.0, observation=observation)
    t = np.geomspace(1e-4, 1.0, 41)
    p = 1 if observation == "current" else 2
    exact = np.array([_talbot(lambda s: dE / s**p * Q * s**ALPHA / (1 + R * Q * s**ALPHA), x)
                      for x in t])  # fmt: skip
    sim = engine.run(BLANK, EL, ca, t_eval=t, numerics=NATIVE, cpe=(Q, ALPHA))
    got = sim.current if observation == "current" else sim.charge
    assert _rel(got, exact) < (1e-4 if observation == "current" else 2e-5)
    assert sim.metadata["cpe"]["form"] == engine.CPE_PROGRAMME_LADDER_NOTE
    assert sim.metadata["series"]["states"] == sim.metadata["cpe"]["branches"]


@pytest.mark.parametrize("wave", [AVG, END, WIN], ids=["averaged", "end", "window"])
def test_alpha_to_one_behind_ru_is_c_dl(wave):
    """α = 1 − 1e-8 behind R_u is the capacitor C_dl = Q. Not 1e-6:
    its tail Q·ΔE·(1 − α)/t at a step's end is then itself 1e-12 A, a real difference."""
    a = engine.run(BV, EL, wave, numerics=NATIVE, cpe=(Q, 1.0 - 1e-8))
    c = engine.run(BV, EL, wave, numerics=NATIVE, Cdl_F=Q)
    assert _rel(a.current, c.current) < 1e-5


@pytest.mark.slow
def test_vanishing_ru_is_the_closed_form():
    """R_u = 0.5 Ω (R_u·Q^(1/α) ≪ the step) behind R_u ≈ the R_u = 0 run plus the closed
    form (both start from the same bulk, LSV's E_start)."""
    for wave in (AVG, END):
        lad = engine.run(replace(BV, Ru_ohm=0.5), EL, wave, numerics=NATIVE, cpe=(Q, ALPHA))
        col = engine.run(replace(BV, Ru_ohm=0.0), EL, wave, numerics=NATIVE, cpe=(Q, ALPHA))
        assert _rel(lad.current, col.current) < 1e-4


@pytest.mark.slow  # ~19 s (the film's programme grid)
def test_layers_and_mixed_take_the_ladder_on_programmes():
    """A kinetic layer, a film and a mixed model behind R_u with a CPE on a staircase:
    α → 1 is C_dl = Q (the same block, the ladder on the row); the metadata names it."""
    lay = replace(LAYER, Ru_ohm=200.0)
    for model in (lay, replace(lay, tau_film_s=0.1)):
        a = surface.simulate(model, AREA, END, cpe=(Q, 1.0 - 1e-8))
        c = surface.simulate(model, AREA, END, Cdl_F=Q)
        assert _rel(a.current, c.current) < 1e-5
        assert a.metadata["cpe"]["form"] == engine.CPE_PROGRAMME_LADDER_NOTE
    mix = MixedModel(engine.as_spec(replace(BV, Ru_ohm=0.0)), LAYER, Ru_ohm=200.0)
    a = mixed.simulate(mix, EL, END, cpe=(Q, 1.0 - 1e-8))
    c = mixed.simulate(mix, EL, END, Cdl_F=Q)
    assert _rel(a.current, c.current) < 1e-5
    assert a.metadata["cpe"]["form"] == engine.CPE_PROGRAMME_LADDER_NOTE


def test_resolution_and_end_correction_converge():
    """The ladder at programme.cpe_resolution against one resolved 100× finer (8 branches
    more): the averaged staircase moves by ≤ 1e-5 of i_max (measured 7.6e-7 on a CV of
    180 steps; 2.4e-5 without the C_∞ end correction)."""
    real = pg.cpe_resolution
    a = engine.run(BV, EL, AVG, numerics=NATIVE, cpe=(Q, ALPHA))
    try:
        pg.cpe_resolution = lambda prog, rows: real(prog, rows) / 100.0
        fine = engine.run(BV, EL, AVG, numerics=NATIVE, cpe=(Q, ALPHA))
    finally:
        pg.cpe_resolution = real
    assert fine.metadata["cpe"]["branches"] == a.metadata["cpe"]["branches"] + 8
    assert _rel(a.current, fine.current) < 1e-5


@pytest.mark.parametrize("wave", [AVG, END], ids=["averaged", "end"])
def test_programme_ladder_cost(wave):
    """The cost ratio on programmes: the ladder costs ≤ 1.5× the RHS of the same run with
    C_dl = C_∞ (measured 1.16× on a CV staircase of 180 steps, both acquisitions; 1.56×
    sampled in a 2 ms window: manual 12.3). Counted, not timed. The 20,000 RHS per cycle
    of the sweep rule cannot hold here: the C_∞ run alone takes ~150k (every step restarts
    the integrator)."""
    a = engine.run(BV, EL, wave, numerics=NATIVE, cpe=(Q, ALPHA))
    c = engine.run(BV, EL, wave, numerics=NATIVE, Cdl_F=a.metadata["cpe"]["C_inf_F"])
    assert a.metadata["integrator"]["nfev"] <= 1.5 * c.metadata["integrator"]["nfev"]


# ---- the fit ---------------------------------------------------------------------------------


def test_a_staircase_cpe_q_is_projected_back_at_ru0():
    """Synthetic averaged staircase with a CPE at R_u = 0 (the simulated total): the fit
    projects Q on cpe_programme_column (α held) and finds it."""
    chem0 = replace(BV, Ru_ohm=0.0)
    sim = engine.run(chem0, EL, AVG, numerics=NATIVE, cpe=(Q, ALPHA))
    E = np.concatenate([[AVG.E_start], sim.potential])
    cur = np.concatenate([[0.0], sim.current])
    sweep = fit.Sweep("avg", E, cur, AVG)
    out = fit.fit_sweeps([sweep], chem0, EL, ["Cdl_uF"], workers=1, numerics=NATIVE,
                         capacitance=bgm.CPE(ALPHA), max_evaluations=2)  # fmt: skip
    assert out.sweeps[0].cpe_Q_uF == pytest.approx(Q * 1e6, rel=1e-6)


# ---- Regressions ----------------------------------------------


def test_nernstian_layer_chronocoulometry_reports_the_cpes_current():
    """A Nernstian layer's chronocoulometry at R_u = 0 (its closed form) added the CPE's
    charge but reported a sampled current of 0; it is Q·ΔE·t^−α/Γ(1 − α) (the layer's own
    current is a Dirac at the step)."""
    rev = replace(LAYER, couples=(SurfaceCouple(E0=0.3, ks_s=np.inf),))
    cc = Waveform("CA", E_start=0.5, E_step=0.2, duration_s=1.0, observation="charge")
    t = np.array([0.01, 0.1, 1.0])
    a = surface.simulate(rev, AREA, cc, t_eval=t, cpe=(Q, ALPHA))
    b = surface.simulate(rev, AREA, cc, t_eval=t)
    np.testing.assert_allclose(a.current, Q * -0.3 * t**-ALPHA / gamma(1 - ALPHA), rtol=1e-12)
    want = Q * -0.3 * t ** (1 - ALPHA) / gamma(2 - ALPHA)
    np.testing.assert_allclose(a.charge - b.charge, want, rtol=1e-12)


def test_programme_refusal_takes_a_bare_programme_with_a_cpe():
    """surface.programme_refusal with a CPE read `wave.is_pulse`, which a bare
    programme.Programme (accepted by the film checks) lacks: AttributeError."""
    film = replace(LAYER, tau_film_s=0.1)
    ca = Waveform("CA", E_start=0.5, E_step=0.2, duration_s=1.0)
    prog, _, _ = pg.compile_waveform(ca, np.array([0.1, 0.5]))
    for cpe in ((Q, ALPHA), (Q, 1.0)):
        assert surface.programme_refusal(film, cpe, AREA, 0.0, prog) is None
