"""R_u laws and R_p through engine, mixed models, programmes, the fit and fit.yaml.

An R_u law and R_p live beside the model, as the CPE does (elements.CellResistance,
fit.yaml `resistance:`), never in the model blocks. Checks:

- programmes (staircase, CA, chronocoulometry, DPV) take a law and R_p on the core: equal
  ends equal the constant R_u; the mixing law on a chronocoulometry step against a hand
  integration; a law and a CPE together are the CPE's ladder behind the law; R_p without
  R_u is E/R_p in the technique's own observation, behind R_u the R_u + (C ∥ R_p) circuit;
- engine.run (solution models): a sigmoid with equal ends equals the constant R_u on the
  core, whatever engine, with a note; R_p without R_u is E/R_p added exactly;
- mixed models: the mixing law against the hand integration of tests/test_ru_law_surface
  (negligible solution); equal ends; refusals; current_solution without R_p's current;
- the C_∞ end correction on sweeps: a blank LSV behind R_u with a CPE
  against the Mittag-Leffler R–CPE circuit (Talbot inversion), closer than without it;
- the fit: law and R_p keys as optimiser variables (round trips, slow), validation, the
  outcome's record; fit.yaml and CellResistance round trips and refusals.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
import yaml
from scipy.integrate import solve_ivp
from test_ru_law_surface import (
    AREA,
    CDL,
    F_RT,
    FARADAY,
    GAMMA,
    KS,
    LAW_CV,
    LAYER,
    _hand_averaged,
)

from echemlab import config, elements, engine, fit, mixed, surface
from echemlab.elements import (
    CellResistance,
    ConstantResistance,
    MixingResistance,
    SigmoidResistance,
    cell_from_record,
)
from echemlab.mechanism import from_chemistry
from echemlab.mixed import MixedModel
from echemlab.params import Acquisition, Chemistry, Electrode, Numerics, Pulse, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

ALPHA = 0.5
MIX = MixingResistance(300.0, 150.0)
NATIVE = Numerics(engine="native")
EL = Electrode(area_mm2=AREA * 1e6)
STAIR = replace(LAW_CV, acquisition=Acquisition("staircase", "averaged", step_V=0.01, gamma=1.0))
CA = Waveform(technique="CA", E_start=-0.4, E_step=0.05, duration_s=0.05)
CC = replace(CA, observation="charge")
DPV = Waveform("DPV", E_start=-0.3, pulse=Pulse(E_end=0.3, step_V=0.01, t_pulse_s=0.05,
                                                t_base_s=0.45, pulse_V=0.05))  # fmt: skip
BV = Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2)
BLANK = replace(BV, k0_cm_s=1e-12)  # no faradaic current to speak of
LSV = Waveform("LSV", E_start=0.5, E_vertex=-0.4, scan_rate_V_s=0.1)
# a solution that carries nothing: a couple 1.6 V below the window at 1e-9 mM, so a mixed
# model is its layer alone (the hand integration's)
QUIET = from_chemistry(Chemistry(E0=-2.0, c_ox_mM=1e-9, kinetics="butler_volmer",
                                 k0_cm_s=1e-7))  # fmt: skip
MIXED = MixedModel(QUIET, LAYER)


def _rel(a, b):
    """max |a − b| over the largest |b|."""
    return float(np.max(np.abs(np.asarray(a) - b)) / np.max(np.abs(b)))


# ---- programmes ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "wave",
    [
        pytest.param(STAIR, marks=pytest.mark.slow),
        CA,
        CC,
        pytest.param(DPV, marks=pytest.mark.slow),
    ],
    ids=["staircase", "CA", "CC", "DPV"],
)  # staircase and DPV take 20–35 s
def test_programme_equal_ends_are_the_constant_ru(wave):
    """MixingResistance(300, 300) on a layer's staircase, step, chronocoulometry and DPV
    equals model.Ru_ohm = 300 (the law's path with ∂R/∂θ = 0), and records the law."""
    ref = surface.simulate(replace(LAYER, Ru_ohm=300.0), AREA, wave, Cdl_F=CDL)
    got = surface.simulate(LAYER, AREA, wave, Cdl_F=CDL, resistance=MixingResistance(300.0, 300.0))
    assert _rel(got.current, ref.current) < 1e-9
    if wave.observation == "charge":
        assert _rel(got.charge, ref.charge) < 1e-9
    assert got.metadata["resistance"]["law"] == "MixingResistance"


def _hand_charge(t_out, r_red=300.0, r_ox=150.0):
    """The layer of test_ru_law_surface (LAYER, the one its CV runs) on a step from rest
    (CA's E_start → E_step) behind the mixing law at C_dl = CDL, by hand: Radau rtol 1e-12 on
    (θ, E_eff, q), q = ∫(E − E_eff)/R dt, the charge since the rest (chronocoulometry's)."""
    fag = FARADAY * AREA * GAMMA * 1e4
    E = CA.E_step

    def rate(th, x):
        """dθ/dt (s⁻¹), E0 = 0."""
        return KS * ((1 - th) * math.exp(ALPHA * F_RT * x) - th * math.exp(-(1 - ALPHA) * F_RT * x))

    def f(t, y):
        th, x, _ = y
        r = r_red * (1 - th) + r_ox * th
        return [rate(th, x), ((E - x) / r - fag * rate(th, x)) / CDL, (E - x) / r]

    y0 = [1.0 / (1.0 + math.exp(-F_RT * CA.E_start)), CA.E_start, 0.0]
    s = solve_ivp(f, (0.0, t_out[-1]), y0, method="Radau", rtol=1e-12, atol=[1e-14, 1e-13, 1e-20],
                  t_eval=t_out)  # fmt: skip
    return s.y[2]


def test_mixing_law_on_chronocoulometry_is_the_hand_integration():
    """A step of the layer behind MixingResistance(300, 150): the core's charge within
    1e-6 of the hand integration's largest, and the law moves it (vs constant 300 Ω) by far
    more than that."""
    got = surface.simulate(LAYER, AREA, CC, Cdl_F=CDL, resistance=MIX)
    ref = _hand_charge(got.time)
    assert _rel(got.charge, ref) < 1e-6
    const = surface.simulate(replace(LAYER, Ru_ohm=300.0), AREA, CC, Cdl_F=CDL)
    assert _rel(const.charge, ref) > 1e-3


@pytest.mark.parametrize(
    "wave", [pytest.param(STAIR, marks=pytest.mark.slow), CA], ids=["staircase", "CA"]
)  # the staircase takes ~30 s
def test_law_and_cpe_together_on_programmes(wave):
    """A CPE behind a law on a programme is the ladder behind it (the ohmic CPE once read
    spec.Ru_ohm only): equal ends equal the CPE behind the constant R_u, and the record
    names the ladder."""
    cpe = (CDL, 0.9)
    ref = surface.simulate(replace(LAYER, Ru_ohm=300.0), AREA, wave, cpe=cpe)
    got = surface.simulate(LAYER, AREA, wave, cpe=cpe, resistance=MixingResistance(300.0, 300.0))
    assert _rel(got.current, ref.current) < 1e-9
    assert got.metadata["cpe"]["form"] == ref.metadata["cpe"]["form"]
    assert "branches" in got.metadata["cpe"]


def test_rp_without_ru_on_programmes_is_e_over_rp():
    """R_p without R_u on the core (a blank solution model): a staircase datum gains E_n/R_p,
    a step's current E/R_p and its charge E·t/R_p, a DPV datum pulse_V/R_p."""
    R_p = 1e4
    for wave in (STAIR, CA):
        a = engine.run(BLANK, EL, wave, numerics=NATIVE)
        b = engine.run(BLANK, EL, wave, numerics=NATIVE, R_p_ohm=R_p)
        exact = np.asarray(b.potential) / R_p
        # the staircase datum is R_p's charge over the step ÷ its length on the core: 2e-12
        # of the largest is round-off of that difference, so 1e-10 (the CA's is exact)
        assert np.max(np.abs((b.current - a.current) - exact)) < 1e-10 * np.max(np.abs(exact))
    a = engine.run(BLANK, EL, CC, numerics=NATIVE)
    b = engine.run(BLANK, EL, CC, numerics=NATIVE, R_p_ohm=R_p)
    np.testing.assert_allclose(b.charge - a.charge, CC.E_step * b.time / R_p, rtol=1e-10,
                               atol=1e-20)  # fmt: skip
    a = engine.run(BLANK, EL, DPV, numerics=NATIVE)
    b = engine.run(BLANK, EL, DPV, numerics=NATIVE, R_p_ohm=R_p)
    np.testing.assert_allclose(b.current - a.current, DPV.pulse.pulse_V / R_p, rtol=1e-9)


@pytest.mark.parametrize("wave", [STAIR, CC, DPV], ids=["staircase", "CC", "DPV"])
def test_rp_on_a_nernstian_layers_closed_form(wave):
    """A Nernstian layer without R_u keeps its closed form on programmes; R_p adds a blank
    core run's R_p data (exact), observed as the technique's, and is noted."""
    rev = replace(LAYER, couples=(SurfaceCouple(),))
    a = surface.simulate(rev, AREA, wave, Cdl_F=CDL)
    b = surface.simulate(rev, AREA, wave, Cdl_F=CDL, R_p_ohm=1e4)
    blank = engine.run(BLANK, EL, wave, numerics=NATIVE, R_p_ohm=1e4)
    zero = engine.run(BLANK, EL, wave, numerics=NATIVE)
    # atol: at E = 0 the blank difference is 1.6e-17 A of round-off (4e-13 of the largest)
    exact = blank.current - zero.current
    np.testing.assert_allclose(b.current - a.current, exact, atol=1e-11 * np.max(np.abs(exact)))
    assert b.metadata["surface_path"] == a.metadata["surface_path"]
    assert "blank core run" in b.metadata["parallel"]


def test_rp_behind_ru_on_a_step_is_the_closed_form():
    """A blank chronocoulometry step behind R_u with R_p: the charge of R_u + (C ∥ R_p) from
    E_eff(0) = E_start (the core's start), within 1e-7 of its largest."""
    R, R_p, C = 300.0, 1e4, 1e-6
    b = engine.run(replace(BLANK, Ru_ohm=R), EL, CC, numerics=NATIVE, Cdl_F=C, R_p_ohm=R_p)
    t = b.time
    tau = R * R_p / (R + R_p) * C
    x0, xinf = CC.E_start, CC.E_step * R_p / (R + R_p)
    x = xinf + (x0 - xinf) * np.exp(-t / tau)
    q = C * (x - x0) + (xinf * t + (x0 - xinf) * tau * (1 - np.exp(-t / tau))) / R_p
    assert _rel(b.charge, q) < 1e-7


def test_rp_behind_ru_on_a_staircase_is_the_closed_form():
    """A blank staircase LSV behind R_u with R_p, each datum the step's mean current: the
    piecewise R_u + (C ∥ R_p) circuit from E_eff(0) = E_start, within 1e-6 of the largest
    (measured 2.7e-7, the blank's 1e-12 cm/s transfer); without R_p it is far off (this circuit is
    the staircase's reference independent of the core)."""
    R, R_p, C = 300.0, 1e4, 1e-6
    wave = replace(LSV, acquisition=Acquisition("staircase", "averaged", step_V=0.01, gamma=1.0))
    b = engine.run(replace(BLANK, Ru_ohm=R), EL, wave, numerics=NATIVE, Cdl_F=C, R_p_ohm=R_p)
    tau, dt, x = R * R_p / (R + R_p) * C, 0.01 / wave.scan_rate_V_s, wave.E_start
    ref = []
    for E in b.potential:  # each step held dt at E, from x at its start
        xinf = E * R_p / (R + R_p)
        ref.append(((E - xinf) * dt - (x - xinf) * tau * (1 - np.exp(-dt / tau))) / (R * dt))
        x = xinf + (x - xinf) * np.exp(-dt / tau)
    assert np.allclose(np.diff(b.time), dt) and b.time[0] == pytest.approx(dt)
    assert _rel(b.current, ref) < 1e-6
    plain = engine.run(replace(BLANK, Ru_ohm=R), EL, wave, numerics=NATIVE, Cdl_F=C)
    assert _rel(plain.current, ref) > 0.5


@pytest.mark.slow
def test_mixed_programmes_take_a_law_and_rp():
    """A mixed model's staircase with a law and R_p: equal ends equal the constant R_u,
    R_p and the law named in the record."""
    ref = mixed.simulate(replace(MIXED, Ru_ohm=300.0), EL, STAIR, Cdl_F=CDL, R_p_ohm=1e5)
    got = mixed.simulate(MIXED, EL, STAIR, Cdl_F=CDL, R_p_ohm=1e5,
                         resistance=MixingResistance(300.0, 300.0))  # fmt: skip
    assert _rel(got.current, ref.current) < 1e-9
    assert got.metadata["R_p_ohm"] == 1e5
    assert "R_u law MixingResistance" in got.metadata["regime"]
    assert got.current_solution is None  # behind R_u, as with a constant R_u


# ---- engine.run (solution models) ---------------------------------------------------------


@pytest.mark.parametrize("numerics", [NATIVE], ids=["native"])  # Soft Potato was a second engine
def test_solution_sigmoid_equal_ends_is_the_constant_ru_on_the_core(numerics):
    """SigmoidResistance(300, 300, ...) on a BV sweep equals spec.Ru_ohm = 300 on the native
    core (whatever numerics.engine, noted when it was not native, while Soft Potato was an engine
    here); ConstantResistance is Ru_ohm."""
    ref = engine.run(replace(BV, Ru_ohm=300.0), EL, LSV, Cdl_F=1e-6, numerics=NATIVE)
    got = engine.run(BV, EL, LSV, Cdl_F=1e-6, numerics=numerics,
                     resistance=SigmoidResistance(300.0, 300.0, 0.0, 0.02))  # fmt: skip
    assert _rel(got.current, ref.current) < 1e-9
    assert ("engine_note" in got.metadata) == (numerics.engine != "native")
    assert got.metadata["resistance"]["law"] == "SigmoidResistance"
    const = engine.run(BV, EL, LSV, Cdl_F=1e-6, numerics=NATIVE,
                       resistance=ConstantResistance(300.0))  # fmt: skip
    assert np.array_equal(const.current, ref.current)


def test_solution_sigmoid_moves_the_curve_between_its_ends():
    """A sigmoid R_red 300 → R_ox 150 Ω about E_s = 0: on the wave's foot (E_eff above E_s)
    the current follows the R_ox run, past E_s it moves towards the R_red run.

    Not the peak: there R rises as E_eff falls, which slows dE_eff/dt by i·R' ≈ 1.2 % and
    lowers the peak ~0.5 % below both constant runs' (i_p ∝ √v), so "between" is not a
    property of the peak."""
    law = SigmoidResistance(300.0, 150.0, 0.0, 0.02)
    runs = [
        engine.run(BV, EL, LSV, Cdl_F=1e-6, numerics=NATIVE, resistance=r)
        for r in (ConstantResistance(300.0), law, ConstantResistance(150.0))
    ]
    E = runs[0].potential

    def frac(e):
        """Where the law's current lies from the R_ox run (0) to the R_red run (1)."""
        i = int(np.argmin(np.abs(E - e)))
        hi, mid, lo = (r.current[i] for r in runs)
        return (mid - lo) / (hi - lo)

    assert 0.0 < frac(0.06) < frac(0.04) < 0.2  # the foot: near R_ox
    assert 0.2 < frac(0.02) < 0.5
    assert frac(-0.1) > 0.6  # below E_s: towards R_red


@pytest.mark.parametrize("numerics", [NATIVE], ids=["native"])  # Soft Potato was a second engine
def test_solution_rp_without_ru_is_e_over_rp(numerics):
    """R_p without R_u on a sweep: E/R_p added, exactly, on either engine, and noted."""
    a = engine.run(BV, EL, LSV, numerics=numerics)
    b = engine.run(BV, EL, LSV, numerics=numerics, R_p_ohm=1e4)
    assert np.array_equal(b.current, a.current + b.potential / 1e4)
    assert b.metadata["R_p_ohm"] == 1e4 and "parallel" in b.metadata


def test_solution_refusals():
    """A law with Ru_ohm > 0, R_p ≤ 0 and a mixing law on a solution model (no block
    content to read) are refused."""
    with pytest.raises(ValueError, match="one or the other"):
        engine.run(replace(BV, Ru_ohm=10.0), EL, LSV, resistance=MIX)
    with pytest.raises(ValueError, match="R_p must be > 0"):
        engine.run(BV, EL, LSV, R_p_ohm=-1.0)
    with pytest.raises(ValueError, match="give a block"):
        engine.run(BV, EL, LSV, resistance=MIX)


# ---- mixed models ------------------------------------------------------------------------


def test_mixed_mixing_law_is_the_hand_integration():
    """A mixed model whose solution carries nothing, behind MixingResistance(300, 150) on
    the layer's CV at C_dl 1.4 µF: within 1e-5 of i_p of the layer's hand integration
    (tests/test_ru_law_surface._hand_averaged; t = 0 excluded, the core's convention)."""
    t = np.linspace(0.0, surface.duration(LAW_CV), 401)
    got = mixed.simulate(MIXED, EL, LAW_CV, t, Cdl_F=CDL, resistance=MIX).current
    ref = _hand_averaged(300.0, 150.0, t)
    assert _rel(got[1:], ref[1:]) < 1e-5


@pytest.mark.slow
def test_mixed_equal_ends_and_rp_alone():
    """Equal ends equal the constant R_u (sweep); R_p without R_u adds E/R_p to the total
    and leaves current_solution as it was."""
    t = np.linspace(0.0, surface.duration(LAW_CV), 201)
    ref = mixed.simulate(replace(MIXED, Ru_ohm=300.0), EL, LAW_CV, t, Cdl_F=CDL)
    got = mixed.simulate(MIXED, EL, LAW_CV, t, Cdl_F=CDL, resistance=MixingResistance(300.0, 300.0))
    assert _rel(got.current, ref.current) < 1e-9
    a = mixed.simulate(MIXED, EL, LAW_CV, t, Cdl_F=CDL)
    b = mixed.simulate(MIXED, EL, LAW_CV, t, Cdl_F=CDL, R_p_ohm=1e4)
    # R_p alone runs the core with R_p (a second integration), so the difference holds the
    # solver's tolerance on the layer's current (6e-14 A at E = 0 of a 1.4e-7 A current)
    np.testing.assert_allclose(b.current - a.current, b.potential / 1e4, rtol=1e-6,
                               atol=1e-5 * np.max(np.abs(a.current)))  # fmt: skip
    np.testing.assert_allclose(b.current_solution, a.current_solution, atol=1e-12)


@pytest.mark.parametrize(
    "model, kw, match",
    [
        (replace(MIXED, Ru_ohm=10.0), {"resistance": MIX}, "one or the other"),
        (replace(MIXED, surface=replace(LAYER, tau_film_s=0.5)), {"resistance": MIX},
         "film's state"),
        (MIXED, {"resistance": MixingResistance(300.0, 150.0, "Gamma.S1")}, "is an amount"),
        (MIXED, {"R_p_ohm": 0.0}, "R_p must be > 0"),
    ],
    ids=["law+Ru", "film", "amount", "rp0"],
)  # fmt: skip
def test_mixed_refusals(model, kw, match):
    """One R_u; a film's content holds amounts (no fraction for a law to read); an amount
    key; R_p > 0."""
    with pytest.raises(ValueError, match=match):
        mixed.simulate(model, EL, LAW_CV, Cdl_F=CDL, **kw)


@pytest.mark.slow
def test_mixed_film_takes_a_sigmoid():
    """A mixed model's film takes a law that reads E_eff (no content), equal ends equal the
    constant R_u."""
    film = replace(MIXED, surface=replace(LAYER, tau_film_s=0.5))
    t = np.linspace(0.0, surface.duration(LAW_CV), 101)
    ref = mixed.simulate(replace(film, Ru_ohm=300.0), EL, LAW_CV, t, Cdl_F=CDL)
    got = mixed.simulate(film, EL, LAW_CV, t, Cdl_F=CDL,
                         resistance=SigmoidResistance(300.0, 300.0, 0.0, 0.02))  # fmt: skip
    # the law's E_eff route vs the constant one: two integrations agreeing to the solver's
    # tolerance (7.9e-9 at rtol 1e-8, 2.6e-10 at 1e-10), not to round-off
    assert _rel(got.current, ref.current) < 3e-8


# ---- the C_∞ end correction on sweeps ------------------------------


def _talbot(F, t: float, M: int = 32) -> float:
    """Inverse Laplace transform of F at t > 0, fixed Talbot contour (Abate & Valkó 2004;
    as tests/test_programme_cpe.py)."""
    r = 2.0 * M / (5.0 * t)
    k = np.arange(1, M)
    th = k * np.pi / M
    cot = 1.0 / np.tan(th)
    s = r * th * (cot + 1j)
    sigma = th + (th * cot - 1.0) * cot
    terms = np.exp(t * s) * F(s) * (1.0 + 1j * sigma)
    return float(r / M * (0.5 * np.exp(r * t) * F(r).real + terms.real.sum()))


def test_sweep_ladder_end_correction_against_mittag_leffler(monkeypatch):
    """A blank LSV behind R_u = 200 Ω with a CPE (Q 1e-5, α 0.8) from rest is the R–CPE
    circuit, I(s) = −v/s²·Qs^α/(1 + RQs^α) (Talbot). With C_∞'s end correction the sampled
    current is within 1e-5 of its largest (measured 2.6e-6); without it 1.3e-4."""
    Q, A, R, v = 1e-5, 0.8, 200.0, 0.1
    t = np.linspace(0.0, 0.9 / v, 201)
    exact = np.array([0.0] + [_talbot(lambda s: -v / s**2 * Q * s**A / (1 + R * Q * s**A), x)
                              for x in t[1:]])  # fmt: skip
    model = replace(BLANK, Ru_ohm=R)
    got = engine.run(model, EL, LSV, t, numerics=NATIVE, cpe=(Q, A), average=False).current
    err = _rel(got[1:], exact[1:])
    assert err < 1e-5
    orig = elements.cpe_ladder

    def uncorrected(*args):
        """The ladder before the end correction: C_∞ without the trapezoid's end term."""
        lad = orig(*args)
        h = math.log(lad.lam[1] / lad.lam[0])
        return replace(lad, c_inf=lad.c_inf / (1.0 + h * h * (1.0 - A) ** 2 / 12.0))

    monkeypatch.setattr(engine, "cpe_ladder", uncorrected)
    old = engine.run(model, EL, LSV, t, numerics=NATIVE, cpe=(Q, A), average=False).current
    assert _rel(old[1:], exact[1:]) > 10 * err


def test_programme_ladder_is_the_sweep_ladder():
    """engine.programme_cpe_ladder is elements.cpe_ladder at the programme's resolution
    (the correction lives in one place now)."""
    from echemlab import programme as pg

    prog, rows, _ = pg.compile_waveform(STAIR)
    a = engine.programme_cpe_ladder(prog, rows, 1e-5, 0.8)
    b = elements.cpe_ladder(1e-5, 0.8, prog.duration, pg.cpe_resolution(prog, rows))
    assert a.c_inf == b.c_inf and np.array_equal(a.w, b.w)


# ---- CellResistance and fit.yaml -----------------------------------------------------------


def test_cell_record_round_trip_and_keys():
    """record() writes a law's own fields and a finite R_p only; cell_from_record reads it
    back; param_keys follow the law; kwargs build the law."""
    cells = [
        CellResistance("mixing", 300.0, 150.0, reads="S1", R_p_ohm=1e6),
        CellResistance("sigmoid", 300.0, 150.0, E_s_V=0.1, w_V=0.02),
        CellResistance(R_p_ohm=5e4),
    ]
    keys = [["Ru.R_red", "Ru.R_ox", "R_p"], ["Ru.R_red", "Ru.R_ox", "Ru.E_s", "Ru.w"], ["R_p"]]
    for cell, k in zip(cells, keys):
        cell.validate()
        back = cell_from_record(yaml.safe_load(yaml.safe_dump(cell.record())))
        assert back == cell
        assert cell.param_keys() == k
    assert cells[0].kwargs() == {"resistance": MIX, "R_p_ohm": 1e6}
    assert cells[1].kwargs()["resistance"] == SigmoidResistance(300.0, 150.0, 0.1, 0.02)
    assert cells[2].kwargs() == {"resistance": None, "R_p_ohm": 5e4}
    assert cells[0].with_value("Ru.R_ox", 120.0).R_ox_ohm == 120.0


@pytest.mark.parametrize(
    "body, match",
    [
        ({"law": "linear"}, "unknown R_u law"),
        ({"law": "mixing", "R_red_ohm": 300.0}, "R_ox must be finite"),
        ({"law": "mixing", "R_red_ohm": 3.0, "R_ox_ohm": 1.0, "w_V": 0.1}, "another R_u law"),
        ({"law": "sigmoid", "R_red_ohm": 3.0, "R_ox_ohm": 1.0, "E_s_V": 0.0, "w_V": 0.0},
         "width w must be"),
        ({"R_p_ohm": 0.0}, "R_p must be > 0"),
        ({"Ru_ohm": 3.0}, "unknown resistance keys"),
        ([1, 2], "must be a mapping"),
        ({"law": "sigmoid", "R_red_ohm": 3.0, "R_ox_ohm": 1.0, "E_s_V": 0.0, "w_V": 0.1,
          "reads": "S2"}, "belongs to the mixing"),
    ],
    ids=["law", "missing", "foreign", "w0", "rp0", "unknown", "list", "sigmoid-reads"],
)  # fmt: skip
def test_cell_record_refusals(body, match):
    """Unknown law or key, a missing or foreign field, w ≤ 0, R_p ≤ 0."""
    with pytest.raises(ValueError, match=match):
        cell_from_record(body)


def _cfg(model, cell, fit_names, **kw):
    """A FitConfig of a CV with `cell`."""
    return config.FitConfig(chemistry=model, electrode=EL, waveform=LAW_CV, fit=fit_names,
                            resistance=cell, **kw)  # fmt: skip


@pytest.mark.parametrize(
    "model",
    [LAYER, MIXED, from_chemistry(BV)],
    ids=["surface", "mixed", "mechanism"],
)
def test_fit_yaml_round_trip_with_a_resistance_block(model):
    """to_yaml writes `resistance:` beside the model (its blocks untouched), from_yaml reads
    it back with its keys fitted and bounded; a file without it reads None."""
    if isinstance(model, (SurfaceModel, MixedModel)):
        cell = CellResistance("mixing", 300.0, 150.0, R_p_ohm=1e6)
        names = ["Cdl_uF", "Ru.R_red", "R_p"]
    else:
        cell = CellResistance("sigmoid", 300.0, 150.0, E_s_V=0.0, w_V=0.02)
        names = ["Cdl_uF", "Ru.w"]
    cfg = _cfg(model, cell, names, bounds={names[1]: (1e-3, 0.9)} if names[1] == "Ru.w" else {})
    text = config.to_yaml(cfg)
    body = yaml.safe_load(text)
    assert body["resistance"] == cell.record()
    model_key = next(k for k in config.MODEL_KEYS if k in body)
    # the record stays out of the model (a network body names its reactions' own `law`)
    assert cell.law not in str(body[model_key]) and "R_p" not in str(body[model_key])
    back = config.from_yaml(text)
    assert back.resistance == cell and back.fit == names and back.bounds == cfg.bounds
    plain = config.from_yaml(config.to_yaml(_cfg(model, None, ["Cdl_uF"])))
    assert plain.resistance is None
    assert "resistance" not in yaml.safe_load(config.to_yaml(_cfg(model, None, ["Cdl_uF"])))


@pytest.mark.parametrize(
    "cell, model, names, bounds, match",
    [
        (None, LAYER, ["Cdl_uF", "Ru.R_red"], {}, "not a key of `resistance`"),
        (CellResistance(R_p_ohm=1e5), LAYER, ["Cdl_uF", "Ru.R_red"], {}, "not a key"),
        (CellResistance("mixing", 3.0, 1.0), replace(LAYER, Ru_ohm=5.0), ["Cdl_uF"], {},
         "one or the other"),
        (CellResistance("mixing", 300.0, 150.0), LAYER, ["Cdl_uF", "Ru.R_red"],
         {"Ru.R_red": (1e-4, 1e3)}, "inside the model's range"),
        (CellResistance("mixing", 300.0, 150.0), LAYER, ["Cdl_uF", "Ru.R_red"],
         {"Ru.R_red": (1.0, 100.0)}, "outside its limits"),
    ],
    ids=["no-block", "foreign-key", "law+Ru", "bound-range", "bound-start"],
)  # fmt: skip
def test_fit_yaml_refusals(cell, model, names, bounds, match):
    """At load: a law key without its block, one R_u, bounds inside CELL_KEYS's ranges and
    around the start."""
    text = config.to_yaml(_cfg(model, cell, names, bounds=bounds))
    with pytest.raises(ValueError, match=match):
        config.from_yaml(text)


def test_ca_fit_yaml_refuses_a_resistance_block():
    """A CA fit is Cottrell's closed form (batch.fit_one), which has no R_u: an active block
    is refused at load, not read and ignored."""
    for cell, names in [
        (CellResistance(R_p_ohm=1e4), ["R_p"]),
        (CellResistance("sigmoid", 300.0, 150.0, E_s_V=0.0, w_V=0.02), []),
    ]:
        cfg = config.FitConfig(chemistry=BV, electrode=EL, waveform=CA, fit=["D_cm2_s", *names],
                               resistance=cell)  # fmt: skip
        with pytest.raises(ValueError, match="CV or LSV fit"):
            config.from_yaml(config.to_yaml(cfg))


def test_app_load_restores_the_resistance_block_into_the_cell_group():
    """The app's cell group holds the block: loading a file with one gives the
    group's values, which build the same record; a file without one gives none (the
    group's defaults), for a session and a 1.0 fit.yaml alike (apply_pending reads
    SessionFile.config for both)."""
    from app_parts import cell_panel as cp
    from app_parts import session as sess

    cell = CellResistance("mixing", 300.0, 150.0, reads="S1", R_p_ohm=2e5)
    cfg = _cfg(LAYER, cell, ["Cdl_uF"])
    plain = _cfg(LAYER, None, ["Cdl_uF"])
    for text in (config.session_to_yaml({}, {}, cfg), config.to_yaml(cfg)):
        notes: list[str] = []
        values = sess.resistance_widgets(config.read_session(text).config, notes)
        assert cp.build(values) == cell and not notes
    for text in (config.session_to_yaml({}, {}, plain), config.to_yaml(plain)):
        assert sess.resistance_widgets(config.read_session(text).config, []) == {}


def test_session_file_keeps_the_resistance_block():
    """A session file (a superset of fit.yaml) carries the block: from_yaml reads it, and
    read_session keeps it in the fit.yaml part it hands the app."""
    cfg = _cfg(LAYER, CellResistance("mixing", 300.0, 150.0), ["Cdl_uF", "Ru.R_ox"])
    text = config.session_to_yaml({}, {}, cfg)
    assert config.from_yaml(text).resistance == cfg.resistance
    sf = config.read_session(text)
    assert cell_from_record(sf.config["resistance"]) == cfg.resistance


# ---- the fit ---------------------------------------------------------------------------------


def _sweep(current, wave=LAW_CV, n=201):
    """A fit.Sweep of a synthetic run on n output times."""
    t = np.linspace(0.0, surface.duration(wave), n)
    E = np.array([surface.potential_at(wave, q) for q in t])
    return fit.Sweep("synthetic", E, current, wave, t)


def test_fit_validation():
    """A law key without its record, a law with model.Ru_ohm and a key of another law are
    refused before any simulation."""
    sw = _sweep(np.zeros(201))
    with pytest.raises(ValueError, match="not a key"):
        fit.fit_sweeps([sw], LAYER, EL, ["Ru.R_red"])
    with pytest.raises(ValueError, match="one or the other"):
        fit.fit_sweeps([sw], replace(LAYER, Ru_ohm=5.0), EL, ["Cdl_uF"],
                       resistance=CellResistance("mixing", 300.0, 150.0))  # fmt: skip
    with pytest.raises(ValueError, match="not a key"):
        fit.fit_sweeps([sw], LAYER, EL, ["Ru.w"],
                       resistance=CellResistance("mixing", 300.0, 150.0))  # fmt: skip


def test_tau_ratio_bound_is_narrowed_behind_a_law():
    """S.tau_ratio's range behind a law is validate's behind R_u, 1/100–100, as with a
    constant R_u (surface.simulate validates the model at R_max); R_p alone leaves it
    (_bounds once read spec.Ru_ohm only, so a trial past it was a refusal)."""
    film = replace(LAYER, tau_film_s=0.5)
    cap = surface.TRANSPORT_OHMIC_RATIO_MAX
    wide = fit._bounds(film, "S.tau_ratio")
    assert fit._bounds(film, "S.tau_ratio", CellResistance(R_p_ohm=1e4)) == wide
    for spec, cell in [
        (replace(film, Ru_ohm=300.0), None),
        (film, CellResistance("sigmoid", 300.0, 150.0, E_s_V=0.0, w_V=0.02)),
    ]:
        _, lo, hi = fit._bounds(spec, "S.tau_ratio", cell)
        assert (lo, hi) == (max(wide[1], 1 / cap), min(wide[2], cap)) and (lo, hi) != wide[1:]
    law = CellResistance("sigmoid", 300.0, 150.0, E_s_V=0.0, w_V=0.02)
    with pytest.raises(ValueError, match=r"inside the model's range \[0.01, 100\]"):
        fit.check_limits(film, ["S.tau_ratio"], {"S.tau_ratio": (1e-3, 10.0)}, EL, law)


def test_fit_card_names_the_law_and_rp():
    """The outcome's model card with a law is simulate's (model at R_max, the law in the
    regime), not the Ru_ohm = 0 model's; R_p is named."""
    cell = CellResistance("mixing", 300.0, 150.0, R_p_ohm=1e5)
    card = fit._ohmic_card(LAYER, [], NATIVE, cell)
    assert card == surface._cell_describe(LAYER, MIX, 1e5)
    assert "MixingResistance" in card["regime"] and "R_p = 1e+05" in card["regime"]
    assert fit._ohmic_card(LAYER, []) == surface.describe(LAYER)
    mcard = fit._ohmic_card(MIXED, [], NATIVE, cell)
    assert "MixingResistance" in mcard["regime"] and "R_p" in mcard["regime"]
    scard = fit._ohmic_card(
        engine.resolve(BV), [], NATIVE, CellResistance("sigmoid", 300.0, 150.0, E_s_V=0.0, w_V=0.02)
    )
    assert "SigmoidResistance" in scard["resistance"]
    pcard = fit._card(LAYER, NATIVE, CellResistance(R_p_ohm=5e4))
    assert "R_p = 5e+04" in pcard["regime"]


@pytest.mark.slow
def test_fit_rp_without_ru_on_the_projection():
    """R_p without R_u fits on the projection route (C_dl linear): a BV solution sweep with
    R_p = 2 kΩ is recovered from 10 kΩ, and the outcome records the cell."""
    wave = Waveform("CV", E_start=0.4, E_vertex=-0.4, scan_rate_V_s=0.1)
    t = np.linspace(0.0, surface.duration(wave), 201)
    data = engine.run(BV, EL, wave, t, R_p_ohm=2e3).current
    sw = _sweep(data, wave)
    out = fit.fit_sweeps([sw], BV, EL, ["R_p"], resistance=CellResistance(R_p_ohm=1e4))
    assert abs(out.values["R_p"] / 2e3 - 1) < 1e-3
    assert out.resistance["fitted"] == ["R_p"] and out.resistance["R_p_ohm"] == pytest.approx(
        out.values["R_p"]
    )


@pytest.mark.slow
def test_fit_round_trip_layer_mixing_law():
    """A layer's CV behind MixingResistance(300, 150) with C_dl 1.4 µF, fitted from R_red
    400, R_ox 120 with C_dl coupled: R_red, R_ox within 1e-3."""
    t = np.linspace(0.0, surface.duration(LAW_CV), 201)
    data = surface.simulate(LAYER, AREA, LAW_CV, t, Cdl_F=CDL, resistance=MIX).current
    start = CellResistance("mixing", 400.0, 120.0)
    out = fit.fit_sweeps([_sweep(data)], LAYER, EL, ["Cdl_uF", "Ru.R_red", "Ru.R_ox"],
                         resistance=start, cdl_start_uF=1.0, workers=1)  # fmt: skip
    assert abs(out.values["Ru.R_red"] / 300 - 1) < 1e-3
    assert abs(out.values["Ru.R_ox"] / 150 - 1) < 1e-3
    assert out.resistance["law"] == "mixing"


@pytest.mark.slow
def test_fit_round_trip_mixed_mixing_law_and_rp():
    """A mixed model behind MixingResistance(300, 150) and R_p 50 kΩ, fitted from R_ox 200
    and R_p 20 kΩ (R_red held, C_dl fitted): both within 1e-3."""
    t = np.linspace(0.0, surface.duration(LAW_CV), 201)
    data = mixed.simulate(MIXED, EL, LAW_CV, t, Cdl_F=CDL, resistance=MIX, R_p_ohm=5e4).current
    start = CellResistance("mixing", 300.0, 200.0, R_p_ohm=2e4)
    out = fit.fit_sweeps([_sweep(data)], MIXED, EL, ["Cdl_uF", "Ru.R_ox", "R_p"],
                         resistance=start, cdl_start_uF=1.4, workers=1)  # fmt: skip
    assert abs(out.values["Ru.R_ox"] / 150 - 1) < 1e-3
    assert abs(out.values["R_p"] / 5e4 - 1) < 1e-3


@pytest.mark.slow
def test_fit_round_trip_solution_sigmoid():
    """A BV solution sweep behind SigmoidResistance(300, 150, 0, 20 mV), fitted from R_red
    250 and R_ox 200 with C_dl coupled, on Soft Potato's numerics (the law runs on the core,
    and the card says native): both within 1e-3."""
    law = SigmoidResistance(300.0, 150.0, 0.0, 0.02)
    wave = Waveform("CV", E_start=0.4, E_vertex=-0.4, scan_rate_V_s=0.1)
    t = np.linspace(0.0, surface.duration(wave), 201)
    data = engine.run(BV, EL, wave, t, Cdl_F=1e-6, resistance=law).current
    start = CellResistance("sigmoid", 250.0, 200.0, E_s_V=0.0, w_V=0.02)
    out = fit.fit_sweeps([_sweep(data, wave)], BV, EL, ["Cdl_uF", "Ru.R_red", "Ru.R_ox"],
                         resistance=start, cdl_start_uF=1.0, workers=1)  # fmt: skip
    assert abs(out.values["Ru.R_red"] / 300 - 1) < 1e-3
    assert abs(out.values["Ru.R_ox"] / 150 - 1) < 1e-3
    assert "Soft Potato" not in str(out.model)
