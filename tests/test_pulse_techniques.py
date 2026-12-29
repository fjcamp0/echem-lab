"""Pulse techniques (NPV, DPV, SWV) compiled to legs and observations.

Validation logic (Bard, Faulkner & White 2022 ch. 8, the items checked on the rendered
PDF):

- `note_s` (derived here): for a reversible planar couple with
  C_R* = 0 and ξ = (D_O/D_R)^½ the surface concentration is piecewise constant under a
  piecewise-constant potential, C_O(0)/C_O* = Q_j = ξθ_j/(1 + ξθ_j) (Bard eqs. 8.4.1a,
  8.5.4b), so the current is exactly a sum of Cottrell terms,
      i(t) = nFAD_O^½C_O*/π^½ · Σ_{t_j < t} (Q_{j−1} − Q_j)/(t − t_j)^½   (cathodic +),
  Q_0 = 1 (the bulk before the first leg; Bard's eq. 8.5.4a prints Q_0 = 0, an erratum).
  A window integrates each term: ∫(t − t_j)^−½ dt = 2(t − t_j)^½.
  `note_s` first reproduces Bard eq. 8.5.3 on his SWV waveform eq. 8.5.1 (no solver).
- "Reversible" is realised here as a fast Butler–Volmer couple: k⁰ = 1e3 cm/s, so
  k⁰·(t_min/D)^½ ≥ 1e4 for every leg used here.
- echem-lab's sign is IUPAC (anodic positive); every Bard reference enters with its sign
  flipped.

The test names carry the labels of the checks: pt1 (NPV vs `note_s`), pt2 (NPV plateau,
E_1/2, wave slope), pt3 (RPV and the same-index identity), pt4 (DPV vs `note_s`), pt5
(DPV peak height, position, width), pt11 (RC superposition behind R_u), pt12 (jump charge
in a window at R_u = 0), pt15 (window identity and its w → 0 rate), pt16 (mirror scans);
also the pulse block's validation, and the routing of layers, films and mixed models
through surface.simulate and mixed.simulate (`note_l`, `note_s`, the Nernstian closed
form, a Frumkin layer past g = 2 against its isotherm).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from echemlab import engine, pulse, solution, surface
from echemlab import programme as pg
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.mixed import MixedModel
from echemlab.params import (
    MAX_PULSE_LEGS,
    PULSE_LEG_COST_S,
    Chemistry,
    Electrode,
    Numerics,
    Pulse,
    Waveform,
)
from echemlab.surface import SurfaceCouple, SurfaceModel

F = solution.FARADAY
f = solution.F_RT  # F/RT at 298.15 K
AREA = 1e-6  # m²
EL = Electrode(area_mm2=AREA * 1e6)
FAST = Chemistry(E0=0.0, kinetics="butler_volmer", k0_cm_s=1e3, c_ox_mM=1.0, c_red_mM=0.0)
LAYER = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=10.0),), Gamma_mol_cm2=1e-10)
NATIVE = Numerics(engine="native")


def _wave(tech: str, E_start: float = 0.3, **kw) -> Waveform:
    """A pulse Waveform; kw are the Pulse block's fields."""
    return Waveform(tech, E_start=E_start, pulse=Pulse(**kw))


def npv(E_start=0.3, E_end=-0.3, E_base=0.3, step=0.01, tp=0.02, tb=0.98, **kw) -> Waveform:
    """An NPV from E_start to E_end, base at E_base."""
    return _wave("NPV", E_start, E_end=E_end, step_V=step, t_pulse_s=tp, t_base_s=tb,
                 E_base=E_base, **kw)  # fmt: skip


def dpv(E_start=0.3, E_end=-0.3, dE=-0.05, step=0.01, tp=0.05, tb=0.45, **kw) -> Waveform:
    """A DPV from E_start to E_end with a pulse of dE."""
    return _wave("DPV", E_start, E_end=E_end, step_V=step, t_pulse_s=tp, t_base_s=tb,
                 pulse_V=dE, **kw)  # fmt: skip


def swv(E_start=0.3, E_end=-0.3, amp=0.025, step=0.01, tp=0.02, **kw) -> Waveform:
    """An SWV from E_start to E_end (Bard's ΔE_p = amp, ΔE_s = step, t_p = tp)."""
    return _wave("SWV", E_start, E_end=E_end, step_V=step, t_pulse_s=tp, amplitude_V=amp, **kw)


def scale(chem: Chemistry) -> float:
    """nFAD_O^½C_O*/π^½ (A s^½)."""
    return chem.n * F * AREA * math.sqrt(chem.D_ox_cm2_s * 1e-4) * chem.c_ox_mM / math.sqrt(math.pi)


def i_d(chem: Chemistry, t: float) -> float:
    """Cottrell current at t (A, magnitude)."""
    return scale(chem) / math.sqrt(t)


def q_of(chem: Chemistry, E) -> np.ndarray:
    """Q = ξθ/(1 + ξθ) = C_O(0)/C_O* at E (Bard eq. 8.5.4b)."""
    xi = math.sqrt(chem.D_ox_cm2_s / chem.D_red_cm2_s)
    th = np.exp(chem.n * f * (np.asarray(E, float) - chem.E0))
    return xi * th / (1.0 + xi * th)


def note_s(prog: pg.Programme, rows, chem: Chemistry) -> np.ndarray:
    """Each row's value by the exact reversible closed form (A, IUPAC sign), for a planar
    couple."""
    t0 = np.array([g.t0 for g in prog.legs])
    Q = q_of(chem, [g.E0 for g in prog.legs])
    dQ = np.concatenate([[1.0], Q[:-1]]) - Q  # Q_0 = 1: the bulk before the first leg
    A = scale(chem)

    def value(r) -> float:
        """One row (Bard's cathodic sum, sign flipped)."""
        if isinstance(r, pg.Difference):
            return value(r.plus) - value(r.minus)
        if isinstance(r, pg.Point):
            m = t0 < r.t
            return -A * float(np.sum(dQ[m] / np.sqrt(r.t - t0[m])))
        m = t0 <= r.start
        root = np.sqrt(r.end - t0[m]) - np.sqrt(r.start - t0[m])
        return -A * float(np.sum(dQ[m] * 2.0 * root)) / (r.end - r.start)

    return np.array([value(r) for r in rows])


def crossing(x: np.ndarray, y: np.ndarray, level: float) -> float:
    """x where y first crosses `level`, linear between data."""
    s = np.sign(y - level)
    k = int(np.flatnonzero(s[1:] != s[:-1])[0])
    return float(x[k] + (level - y[k]) * (x[k + 1] - x[k]) / (y[k + 1] - y[k]))


# ---------------------------------------------------------------------- note_s itself
def _bard_853(E_i, dEs, dEp, n_cycles, chem):
    """Bard eqs. 8.5.1 and 8.5.3 (s = −1): ψ_m at the end of each half-cycle m, with
    E_m = E_i − [Int((m+1)/2) − 1]ΔE_s + (−1)^m ΔE_p and Q_0 = 1 (the erratum)."""
    m = np.arange(1, 2 * n_cycles + 1)
    E = E_i - ((m + 1) // 2 - 1) * dEs + (-1.0) ** m * dEp
    Q = np.concatenate([[1.0], q_of(chem, E)])
    return np.array([sum((Q[j - 1] - Q[j]) / math.sqrt(mm - j + 1) for j in range(1, mm + 1))
                     for mm in m])  # fmt: skip


def test_note_s_reproduces_bard_8_5_3_on_the_swv_compiler():
    """`note_s`'s general sum on the SWV compiler's legs equals Bard eq. 8.5.3 on his
    waveform eq. 8.5.1 to round-off: the compiler builds Bard's legs (s = −1)."""
    w = swv(E_start=0.2, E_end=-0.2, amp=0.025, step=0.01, tp=0.01)
    prog, layout = pulse.pulse_programme(w)
    ends = [pg.Point(k, g.t1) for k, g in enumerate(prog.legs)]
    psi = -note_s(prog, ends, FAST) * math.sqrt(0.01) / scale(FAST)
    ref = _bard_853(0.2, 0.01, 0.025, len(layout.x), FAST)
    assert len(prog.legs) == 2 * len(layout.x) == 82
    assert np.max(np.abs(psi - ref)) < 1e-13


# ---------------------------------------------------------------------- compilers
def test_npv_and_dpv_legs_follow_bard():
    """NPV: base at E_b, pulse to E_k (Bard §8.2.1); DPV: base at E_k, pulse to E_k + ΔE
    (§8.4.1); the x-axis is E_k; a quiet leg rests at the rest potential first."""
    prog, lay = pulse.pulse_programme(npv(step=0.1, t_quiet_s=2.0))
    assert prog.E_start == 0.3 and prog.legs[0] == pg.Leg(0.0, 2.0, 0.3, 0.0)
    E = [g.E0 for g in prog.legs[1:]]
    assert np.allclose(E, [0.3, 0.3, 0.3, 0.2, 0.3, 0.1, 0.3, 0.0, 0.3, -0.1, 0.3, -0.2,
                           0.3, -0.3])  # fmt: skip
    assert np.allclose(lay.x, [0.3, 0.2, 0.1, 0.0, -0.1, -0.2, -0.3])
    assert list(lay.plus) == list(range(2, 15, 2)) and lay.minus is None
    prog, lay = pulse.pulse_programme(dpv(step=0.1, dE=-0.05))
    assert np.allclose([g.E0 for g in prog.legs[:4]], [0.3, 0.25, 0.2, 0.15])
    assert np.allclose([g.t1 - g.t0 for g in prog.legs[:2]], [0.45, 0.05])
    assert list(lay.minus[:2]) == [0, 2] and list(lay.plus[:2]) == [1, 3]
    # the last datum is the last step not past E_end
    assert pulse.pulse_programme(dpv(E_end=-0.25, step=0.1))[1].x[-1] == pytest.approx(-0.2)


def test_swv_and_cyclic_swv_legs():
    """SWV: forward at E_k + s·ΔE_p, reverse at E_k − s·ΔE_p; CSWV goes back to E_start
    (the staircase reversal: Bard §8.5.4, p. 381) with the pulses following the new
    direction (p. 376's definition of the forward pulse, which §8.5.4 does not restate)."""
    prog, lay = pulse.pulse_programme(swv(E_start=0.0, E_end=0.2, step=0.1, amp=0.03))
    assert np.allclose([g.E0 for g in prog.legs], [0.03, -0.03, 0.13, 0.07, 0.23, 0.17])
    prog, lay = pulse.pulse_programme(swv(E_start=0.0, E_end=0.2, step=0.1, amp=0.03,
                                          cyclic=True))  # fmt: skip
    assert np.allclose(lay.x, [0.0, 0.1, 0.2, 0.1, 0.0])
    assert np.allclose([g.E0 for g in prog.legs[6:]], [0.07, 0.13, -0.03, 0.03])


def test_rows_point_window_and_the_window_that_reaches_the_jump():
    """S(leg) is a point at t1 or a window ending there; a window as long as the leg starts
    at t0 itself (it then carries the jump's charge, PT12)."""
    w = dpv(step=0.1, sampling="averaged", window_s=0.05)
    prog, rows, x = pulse.compile_pulse(w)
    r = rows[0]
    assert isinstance(r, pg.Difference)
    assert r.plus == pg.Window(1, prog.legs[1].t0, prog.legs[1].t1)  # the whole pulse
    assert r.minus.start == pytest.approx(0.4) and r.minus.end == 0.45
    _, base, _ = pulse.compile_pulse(w, "base")
    assert base[0] == r.minus
    _, rows, _ = pulse.compile_pulse(dpv(step=0.1))
    assert rows[0] == pg.Difference(pg.Point(1, 0.5), pg.Point(0, 0.45))
    with pytest.raises(ValueError, match="no part"):
        pulse.compile_pulse(w, "forward")


# ---------------------------------------------------------------------- validation
@pytest.mark.parametrize(
    "make, match",
    [
        (lambda: dpv(dE=0.05), "against the scan direction"),
        (lambda: dpv(dE=-0.05, pulse_against_scan=True), "follows the scan"),
        (lambda: dpv(step=0.0), "step must be > 0"),
        (lambda: dpv(E_end=0.295), "at least two data"),
        (lambda: dpv(tp=0.0), "pulse duration"),
        (lambda: dpv(sampling="averaged", window_s=0.06), "averaging window"),
        (lambda: dpv(sampling="averaged", window_s=0.0), "averaging window"),
        (lambda: dpv(window_s=0.01), "window_s must be 0"),
        (lambda: npv(window_s=0.0, E_base=None), "NPV needs E_base"),
        (
            lambda: _wave("SWV", E_end=-0.3, t_pulse_s=0.01, amplitude_V=0.02, t_base_s=1.0),
            "t_base_s does not apply",
        ),
        (lambda: swv(amp=-0.01), "amplitude"),
        (lambda: dpv(cyclic=True), "cyclic applies to SWV"),
        (lambda: dpv(residual="stacked"), "stacked residual"),
        (lambda: swv(step=0.0002), "above the limit of 2500"),
        (lambda: Waveform("CV", pulse=Pulse()), "applies to NPV"),
        (lambda: Waveform("SWV"), "needs its pulse block"),
    ],
)
def test_pulse_validation_refuses(make, match):
    """The pulse block's own validation."""
    with pytest.raises(ValueError, match=match):
        make().validate()


def test_leg_limit_estimate_uses_80_ms_per_leg_behind_ru():
    """The limit is 2,500 legs at any R_u; the refusal's time estimate is 80 ms/leg
    behind R_u > 0 and the per-leg figure of PULSE_LEG_COST_S at R_u = 0."""
    p = swv(step=0.0002).pulse
    legs = p.n_legs("SWV", 0.3)
    assert legs > MAX_PULSE_LEGS
    with pytest.raises(ValueError, match=f"about {legs * 0.080:.0f} s"):
        p.validate("SWV", 0.3, Ru_ohm=100.0)
    with pytest.raises(ValueError, match=f"about {legs * PULSE_LEG_COST_S:.0f} s"):
        p.validate("SWV", 0.3)


def test_pulse_block_round_trips_as_a_mapping_and_is_not_a_ramp():
    """A saved file's pulse mapping builds the block; a pulse is never read as a ramp."""
    w = dpv()
    again = Waveform(**{**w.__dict__, "pulse": dict(w.pulse.__dict__)})
    assert again == w and not w.is_ramp and w.is_pulse
    with pytest.raises(ValueError, match="unknown pulse keys"):
        Waveform("DPV", pulse={"E_end": -0.3, "freq": 10})
    assert swv(step=0.0005, E_end=-0.3).pulse.n_legs("SWV", 0.3) <= MAX_PULSE_LEGS


# ---------------------------------------------------------------------- PT1, PT4
@pytest.mark.parametrize("sampling, w", [("sampled", 0.0), ("averaged", 0.01)])
@pytest.mark.parametrize("tech", ["NPV", "DPV"])
def test_pt1_pt4_reversible_npv_dpv_against_note_s(tech, sampling, w):
    """PT1/PT4: NPV i and DPV δi of a fast couple against `note_s`, 2e-4 of i_d(t_pulse)
    (measured ≤ 2.4e-5 at the Normal preset)."""
    wave = (npv if tech == "NPV" else dpv)(sampling=sampling, window_s=w)
    res = engine.run(FAST, EL, wave, numerics=NATIVE)
    prog, rows, x = pulse.compile_pulse(wave)
    ref = note_s(prog, rows, FAST)
    assert np.array_equal(res.potential, x)
    err = np.max(np.abs(res.current - ref)) / i_d(FAST, wave.pulse.t_pulse_s)
    assert err < 2e-4, err


# ---------------------------------------------------------------------- PT2
@pytest.mark.slow
@pytest.mark.parametrize("step", [0.005, 0.001])
def test_pt2_npv_plateau_half_wave_and_slope(step):
    """PT2: NPV from E_b = E_1/2 + 0.3 V down to E_1/2 − 0.3 V, t_pulse/period 0.02 s/2 s:
    plateau within 2e-3 of i_d (Bard eq. 8.2.1), E_1/2 to 0.2 mV, E_1/4 − E_3/4 =
    (RT/F) ln 9 to 0.5 mV (eq. 8.4.2 with (C_R*)_eff = 0), read against i_d(t_pulse); the
    same against the measured plateau is recorded."""
    wave = npv(E_start=0.3, E_end=-0.3, E_base=0.3, step=step, tp=0.02, tb=1.98)
    res = engine.run(FAST, EL, wave, numerics=NATIVE)
    idt = i_d(FAST, 0.02)
    y = -res.current / idt  # Bard's sign, in units of i_d(t_pulse)
    x = res.potential
    assert abs(y[-1] - 1.0) < 2e-3
    half = crossing(x, y, 0.5)
    assert abs(half - 0.0) < 0.2e-3, half
    slope = crossing(x, y, 0.25) - crossing(x, y, 0.75)
    assert abs(slope - math.log(9) / f) < 0.5e-3, slope
    plateau = crossing(x, y / y[-1], 0.25) - crossing(x, y / y[-1], 0.75)
    assert abs(plateau - slope) < 0.5e-3  # the two normalisations agree (≈ 0.09 mV)


# ---------------------------------------------------------------------- PT3
def test_pt3_rpv_and_the_same_index_identity():
    """PT3: RPV is NPV with E_b in the limiting region. (1) its data against `note_s`; (2) a
    run identical but for pulse k held at E_b: DC_k − RP_k = [Q(E_k) − Q(E_b)]·i_d(t_pulse)
    (Bard's sign), at PT1's tolerance, on the plateau and on the wave."""
    wave = npv(E_start=-0.3, E_end=0.3, E_base=-0.3, step=0.02, tp=0.02, tb=0.48)
    prog, rows, x = pulse.compile_pulse(wave)
    spec = engine.as_spec(FAST)
    vals, _ = pg.run(spec, EL, prog, rows, numerics=NATIVE)
    idt = i_d(FAST, 0.02)
    assert np.max(np.abs(vals - note_s(prog, rows, FAST))) / idt < 2e-4
    _, lay = pulse.pulse_programme(wave)
    for k in (5, 15, 27):  # E_k −0.2, 0.0, +0.24 V: the foot, the wave, the anodic plateau
        leg = int(lay.plus[k])
        held = list(prog.legs)
        held[leg] = held[leg]._replace(E0=-0.3)
        dc, _ = pg.run(spec, EL, pg.Programme(tuple(held), prog.E_start), [rows[k]],
                       numerics=NATIVE)  # fmt: skip
        identity = (q_of(FAST, x[k]) - q_of(FAST, -0.3)) * idt
        got = -dc[0] - (-vals[k])  # Bard's sign: DC_k − RP_k
        assert abs(got - identity) / idt < 2e-4, (k, got / idt, identity / idt)


# ---------------------------------------------------------------------- PT5
def _dpv_peak(x, y):
    """(height, position, half-width) of a DPV peak, y in Bard's sign; parabola through the
    three largest points for the height and position, linear crossings for the width."""
    k = int(np.argmax(y))
    a, b, c = y[k - 1], y[k], y[k + 1]
    h = x[1] - x[0]
    d = 0.5 * (a - c) / (a - 2 * b + c)
    top = b - 0.25 * (a - c) * d
    left = crossing(x[: k + 1], y[: k + 1], top / 2)
    right = crossing(x[k:], y[k:], top / 2)
    return top, x[k] + d * h, abs(right - left)


def test_pt5_note_s_width_limit_at_small_pulse():
    """PT5 width on `note_s` alone (no solver): at ΔE = −1 mV the half-width is the limit
    2 ln(3 + 2√2)·RT/nF = 90.58 mV (Bard eq. 8.4.10, 3.52 printed rounded) to 0.5 mV."""
    wave = dpv(E_start=0.25, E_end=-0.25, dE=-0.001, step=0.001, tp=0.02, tb=1.98)
    prog, rows, x = pulse.compile_pulse(wave)
    y = -note_s(prog, rows, FAST)
    width = _dpv_peak(x, y)[2]
    assert abs(width - 2 * math.log(3 + 2 * math.sqrt(2)) / f) < 0.5e-3, width


@pytest.mark.slow
@pytest.mark.parametrize("tp, tb, tol", [(0.05, 0.45, 3e-3), (0.02, 1.98, 5e-4)])
def test_pt5_dpv_peak_height_position_and_width(tp, tb, tol):
    """PT5: (δi)_max/i_d(t_pulse) = (1 − σ)/(1 + σ), σ = exp(nfΔE/2) (Bard eq. 8.4.9; the
    effective-bulk approximation, 3e-3 at t_pulse/period 0.1 and 5e-4 at 0.01), at
    E_1/2 − ΔE/2 (eq. 8.4.8) to half the grid, ΔE = −50 mV, 1 mV steps; the simulated
    width at ΔE = −10 mV against `note_s`'s own (90.92 mV) to 0.5 mV."""
    wave = dpv(E_start=0.3, E_end=-0.3, dE=-0.05, step=0.001, tp=tp, tb=tb)
    res = engine.run(FAST, EL, wave, numerics=NATIVE)
    idt = i_d(FAST, tp)
    top, pos, _ = _dpv_peak(res.potential, -res.current / idt)
    sigma = math.exp(f * -0.05 / 2)
    assert abs(top / ((1 - sigma) / (1 + sigma)) - 1) < tol, top
    assert abs(pos - 0.025) <= 0.0005
    wave = dpv(E_start=0.3, E_end=-0.3, dE=-0.01, step=0.001, tp=tp, tb=tb)
    res = engine.run(FAST, EL, wave, numerics=NATIVE)
    prog, rows, x = pulse.compile_pulse(wave)
    ref = _dpv_peak(x, -note_s(prog, rows, FAST))[2]
    assert abs(_dpv_peak(res.potential, -res.current)[2] - ref) < 0.5e-3


# ---------------------------------------------------------------------- PT11, PT12
def _capacitor(Ru: float) -> MechanismSpec:
    """The double layer alone (behind R_u when Ru > 0): a couple whose E⁰ lies 3 V below
    every potential used and whose k⁰ is 1e-8 cm/s carries no current (k_f·e^−64), and its
    bulk gives the core a scale (a spec without species stops the exact holds at R_u = 0)."""
    return MechanismSpec(
        "capacitor", (SpeciesSpec("O", 1e-5, 1.0), SpeciesSpec("R", 1e-5, 0.0)),
        (ElectronTransfer("O", "R", -3.0, 1, 1e-8, 0.5),), Ru_ohm=Ru,
    )  # fmt: skip


@pytest.mark.parametrize("sampling, w", [("sampled", 0.0), ("averaged", 0.004)])
def test_pt11_capacitive_only_behind_ru_is_the_rc_superposition(sampling, w):
    """C_dl behind R_u, no species: i(t) = Σ_j (ΔE_j/R_u)·exp(−(t − t_j)/(R_uC_dl)),
    each jump from the rest at E_start; the samples to 2e-8 of ΔE/R_u (see the bound below)."""
    # τ = 5 ms against 20 ms pulses: the samples are e^-4 of ΔE/R_u, not 0. A point's current
    # is the core's backward difference over DC0_STEP of its leg (solution.py), which reads
    # it (t_leg/τ)·e^(−t_leg/τ)·DC0_STEP/2 of ΔE/R_u off: 3.7e-9 here, up to 1.8e-8 at
    # t_leg = τ (measured 1.37e-8 at τ = 10 ms)
    Ru, C = 100.0, 5e-5
    wave = dpv(step=0.05, tp=0.02, tb=0.03, sampling=sampling, window_s=w)
    prog, rows, x = pulse.compile_pulse(wave)
    vals, _ = pg.run(_capacitor(Ru), EL, prog, rows, Cdl_F=C,
                     numerics=Numerics(rtol=1e-10, engine="native"))  # fmt: skip
    tau = Ru * C
    t0 = np.array([g.t0 for g in prog.legs])
    E = np.array([g.E0 for g in prog.legs])
    dE = E - np.concatenate([[prog.E_start], E[:-1]])

    def rc(r):
        """The RC superposition at a row."""
        if isinstance(r, pg.Difference):
            return rc(r.plus) - rc(r.minus)
        if isinstance(r, pg.Point):
            m = t0 < r.t
            return float(np.sum(dE[m] / Ru * np.exp(-(r.t - t0[m]) / tau)))
        m = t0 <= r.start
        ex = np.exp(-(r.start - t0[m]) / tau) - np.exp(-(r.end - t0[m]) / tau)
        return float(np.sum(dE[m] / Ru * tau * ex)) / (r.end - r.start)

    ref = np.array([rc(r) for r in rows])
    # 2e-8, looser than the usual bounds: the core's point current reads ~1 ns early, up to
    # 1.8e-8 at t_leg = τ
    assert np.max(np.abs(vals - ref)) < 2e-8 * 0.05 / Ru


def test_pt12_jump_charge_in_a_window_at_ru_zero():
    """PT12: at R_u = 0 a jump moves C_dl·ΔE at the leg start: a window that starts there
    reads C_dl·ΔE/w, one that does not reads 0 (1e-12 relative). NPV with the whole pulse
    as window: C(E_k − E_b)/t_p; DPV: pulse window whole (C·ΔE_pulse/t_p), base window
    late (0)."""
    C = 2e-5
    wave = npv(step=0.1, tp=0.02, tb=0.08, sampling="averaged", window_s=0.02)
    prog, rows, x = pulse.compile_pulse(wave)
    vals, _ = pg.run(_capacitor(0.0), EL, prog, rows, Cdl_F=C, numerics=NATIVE)
    ref = C * (x - 0.3) / 0.02
    ref[0] = 0.0  # the first pulse is at E_b: no jump
    assert np.max(np.abs(vals - ref)) <= 1e-12 * np.max(np.abs(ref))
    wave = dpv(step=0.1, dE=-0.05, tp=0.02, tb=0.08, sampling="averaged", window_s=0.02)
    vals, _ = pg.run(_capacitor(0.0), EL, *pulse.compile_pulse(wave)[:2], Cdl_F=C,
                     numerics=NATIVE)  # fmt: skip
    assert np.max(np.abs(vals - C * -0.05 / 0.02)) <= 1e-12 * C * 0.05 / 0.02


# ---------------------------------------------------------------------- PT15
def test_pt15_window_identity_and_its_rate_to_the_point():
    """PT15: (1) a window datum is [q(t1) − q(t1 − w)]/w from the run's charges (1e-10
    rel); (2) window − point halves with w (within 10 %) over w/t_p ∈ [0.01, 0.2]."""
    tp = 0.05
    point = engine.run(FAST, EL, npv(tp=tp, tb=0.95), numerics=NATIVE).current
    wave = npv(tp=tp, tb=0.95, sampling="averaged", window_s=0.01)
    prog, rows, _ = pulse.compile_pulse(wave)
    vals, sim = pg.run(engine.as_spec(FAST), EL, prog, rows, numerics=NATIVE)
    r = rows[20]
    q = (
        sim.charge_at.charges([r.start], r.leg, left=True)[0, 0],
        sim.charge_at.charges([r.end], r.leg)[0, 0],
    )
    assert abs(vals[20] - (q[1] - q[0]) / 0.01) <= 1e-10 * abs(vals[20])
    diffs = []
    for frac in (0.2, 0.1, 0.05, 0.025, 0.0125):
        w = engine.run(FAST, EL, replace(wave, pulse=replace(wave.pulse, window_s=frac * tp)),
                       numerics=NATIVE).current  # fmt: skip
        diffs.append(np.max(np.abs(w - point)))
    ratios = np.array(diffs[:-1]) / np.array(diffs[1:])
    assert np.all(np.abs(ratios / 2 - 1) < 0.1), ratios


# ---------------------------------------------------------------------- PT16
def test_pt16_reductive_and_oxidative_dpv_are_mirror_images():
    """PT16: a symmetric couple scanned down from Ox and up from Red gives δi(E) and
    −δi(−E): a reductive DPV peak is negative (IUPAC). 1e-8 of the peak (rtol-scaled)."""
    tight = Numerics(rtol=1e-10, engine="native")
    red = engine.run(FAST, EL, dpv(), numerics=tight)
    ox_chem = replace(FAST, c_ox_mM=0.0, c_red_mM=1.0)
    ox = engine.run(ox_chem, EL, dpv(E_start=-0.3, E_end=0.3, dE=0.05), numerics=tight)
    peak = np.max(np.abs(red.current))
    assert red.current.min() == -peak and ox.current.max() > 0
    assert np.allclose(ox.potential, -red.potential)
    assert np.max(np.abs(ox.current + red.current)) < 1e-8 * peak


# ---------------------------------------------------------------------- refusals
@pytest.mark.parametrize("wave", [npv(), dpv(), swv()], ids=["NPV", "DPV", "SWV"])
def test_cpe_and_mixed_film_under_pulses_refused_by_name(wave):
    """Pulses route through surface.simulate and mixed.simulate; still refused by
    name: a CPE (α < 1) of a layer or a mixed model, at either R_u (a CPE is allowed on
    staircases and steps only, not on pulses), and a mixed
    model's film (its film block is built for sweeps). compile_waveform refuses a pulse
    (one row per leg would read it wrongly)."""
    from echemlab import mixed

    for Ru in (0.0, 50.0):
        model = replace(LAYER, Ru_ohm=Ru)
        for layer in (model, replace(model, lam=3.0), replace(model, tau_film_s=0.1)):
            # a phase layer behind R_u meets its own CPE refusal first
            with pytest.raises(ValueError, match="CPE under a pulse technique"):
                surface.simulate(layer, AREA, wave, cpe=(1e-6, 0.9))
        mix = MixedModel(engine.as_spec(FAST), LAYER, Ru_ohm=Ru)
        with pytest.raises(ValueError, match="CPE under a pulse technique"):
            mixed.simulate(mix, EL, wave, cpe=(1e-6, 0.9))
        with pytest.raises(ValueError, match="CPE under a pulse technique"):
            engine.run(FAST if not Ru else replace(FAST, Ru_ohm=Ru), EL, wave, cpe=(1e-6, 0.9))
        film = MixedModel(engine.as_spec(FAST), replace(LAYER, tau_film_s=0.1), Ru_ohm=Ru)
        with pytest.raises(ValueError, match="finite film in a mixed model runs ramps only"):
            mixed.simulate(film, EL, wave)
    with pytest.raises(ValueError, match="compile_pulse"):
        pg.compile_waveform(wave)


def test_fit_times_read_their_own_datum():
    """engine.run at a fit's data times (each datum's sample time) returns those data, in
    the order asked."""
    w = dpv(step=0.05)
    full = engine.run(FAST, EL, w, numerics=NATIVE)
    t = full.time[[3, 0, 7]]
    part = engine.run(FAST, EL, w, t_eval=t, numerics=NATIVE)
    assert np.array_equal(part.current, full.current[[3, 0, 7]])
    assert np.array_equal(part.potential, full.potential[[3, 0, 7]])


# ---------------------------------------------------------------------- saved format
def test_fit_yaml_round_trip_of_each_pulse_technique():
    """A fit.yaml with each pulse technique writes its pulse block (no keys that do not
    apply) and reads back the same waveform; a surface or mixed model's pulse fit loads,
    a mixed CA fit is still refused."""
    import yaml

    from echemlab import config

    for wave in (npv(), dpv(sampling="averaged", window_s=0.01), swv(cyclic=True)):
        cfg = config.FitConfig(chemistry=FAST, electrode=EL, waveform=wave, fit=["k0_cm_s"],
                               numerics=NATIVE)  # fmt: skip
        text = config.to_yaml(cfg)
        body = yaml.safe_load(text)["waveform"]["pulse"]
        assert None not in body.values() and "pulse_against_scan" not in body
        assert config.from_yaml(text).waveform == wave
    text = config.to_yaml(config.FitConfig(chemistry=FAST, electrode=EL, waveform=dpv(),
                                           fit=["k0_cm_s"], numerics=NATIVE))  # fmt: skip
    data = yaml.safe_load(text)
    data.pop("network")  # simple mode is written as its network
    data["surface"] = {"couples": [{"E0": 0.0, "ks_s": 10.0}]}
    data["fit"] = ["ET1.ks"]
    back = config.from_yaml(yaml.safe_dump(data))
    assert back.waveform == dpv() and back.fit == ["ET1.ks"]
    assert back.chemistry.couples[0].ks_s == 10.0
    mixed_cfg = config.FitConfig(chemistry=MixedModel(engine.as_spec(FAST), LAYER), electrode=EL,
                                 waveform=swv(), fit=["ads.ET1.ks"], numerics=NATIVE)  # fmt: skip
    back = config.from_yaml(config.to_yaml(mixed_cfg))
    assert back.waveform == swv() and back.fit == ["ads.ET1.ks"]
    assert back.chemistry.surface == LAYER
    ca = replace(mixed_cfg, waveform=Waveform("CA", E_start=0.3, E_step=-0.3, duration_s=1.0))
    with pytest.raises(ValueError, match="not CA"):
        config.from_yaml(config.to_yaml(ca))


# ---------------------------------------------------------------------- SWV: PT6, PT7
# Bard 2022 Table 8.5.1 (p. 380, read on the rendered page): Δψ_p by nΔE_p (rows, mV) and
# nΔE_s (columns, mV); the caption says ψ_p, the text and eq. 8.5.7 Δψ_p (net values).
TABLE_8_5_1_DS = (1, 5, 10, 20)
TABLE_8_5_1 = {
    0: (0.0053, 0.0238, 0.0437, 0.0774),
    10: (0.2376, 0.2549, 0.2726, 0.2998),
    20: (0.4531, 0.4686, 0.4845, 0.5077),
    50: (0.9098, 0.9186, 0.9281, 0.9432),
    100: (1.1619, 1.1643, 1.1675, 1.1745),
}


def _net_peak(y):
    """Peak of the parabola through the three largest points."""
    k = int(np.argmax(y))
    a, b, c = y[k - 1], y[k], y[k + 1]
    return b - (a - c) ** 2 / (8 * (a - 2 * b + c))


@pytest.mark.parametrize("dEp_mV", sorted(TABLE_8_5_1))
def test_pt7a_note_s_reproduces_table_8_5_1(dEp_mV):
    """PT7a (no solver): `note_s`'s net voltammogram (eqs. 8.5.1-8.5.6, Q_0 = 1) gives every
    cell of Table 8.5.1 to 1e-4 absolute, with E_1/2 midway between two treads ~0.3 V
    below E_i and the peak from the parabola through the three largest points; with the
    printed Q_0 = 0 the cells at large ΔE_s are off by more than the table's digit."""
    for j, dEs_mV in enumerate(TABLE_8_5_1_DS):
        dEs, dEp = dEs_mV * 1e-3, dEp_mV * 1e-3
        n_half = round(0.3 / dEs)
        E_i = (n_half + 0.5) * dEs  # E_1/2 = E⁰ = 0 midway between treads
        n_cyc = 2 * n_half + 1
        m = np.arange(1, 2 * n_cyc + 1)
        E = E_i - ((m + 1) // 2 - 1) * dEs + (-1.0) ** m * dEp
        Qm = q_of(FAST, E)
        psi = {}
        for q0 in (1.0, 0.0):
            dQ = np.concatenate([[q0], Qm[:-1]]) - Qm
            lag = m[:, None] - m[None, :] + 1  # m − j + 1 for j ≤ m
            psi[q0] = np.where(lag > 0, dQ[None, :] / np.sqrt(np.maximum(lag, 1)), 0.0).sum(1)
        net = {q0: v[0::2] - v[1::2] for q0, v in psi.items()}
        assert abs(_net_peak(net[1.0]) - TABLE_8_5_1[dEp_mV][j]) < 1e-4, (dEp_mV, dEs_mV)
        if dEs_mV == 20 and dEp_mV:
            assert abs(_net_peak(net[0.0]) - TABLE_8_5_1[dEp_mV][j]) > 1e-4  # the erratum


@pytest.mark.parametrize("sampling, w", [("sampled", 0.0), ("averaged", 0.005)])
def test_pt6_pt7b_reversible_swv_against_note_s(sampling, w):
    """pt6/pt7b: i_f, i_r and Δi of a fast couple against `note_s`, 2e-4 of the net peak
    (the fast Butler–Volmer stand-in for a reversible couple); the simulation is never
    compared with the table directly."""
    wave = swv(sampling=sampling, window_s=w)
    res = pulse.run(engine.as_spec(FAST), EL, wave, numerics=NATIVE)
    prog = pulse.pulse_programme(wave)[0]
    peak = np.max(np.abs(note_s(prog, pulse.compile_pulse(wave)[1], FAST)))
    for part, got in (("datum", res.datum), ("forward", res.plus), ("reverse", res.minus)):
        ref = note_s(prog, pulse.compile_pulse(wave, part)[1], FAST)
        assert np.max(np.abs(got - ref)) < 2e-4 * peak, part
    assert np.array_equal(res.datum, res.plus - res.minus)


def test_cyclic_swv_against_note_s_on_the_reversed_staircase():
    """CSWV (Bard §8.5.4): `note_s` holds for any leg programme, so the reversed staircase
    is checked at PT6's tolerance; the return scan's net peak is anodic (IUPAC +)."""
    wave = swv(E_start=0.3, E_end=-0.3, cyclic=True)
    res = engine.run(FAST, EL, wave, numerics=NATIVE)
    prog, rows, x = pulse.compile_pulse(wave)
    ref = note_s(prog, rows, FAST)
    assert np.max(np.abs(res.current - ref)) < 2e-4 * np.max(np.abs(ref))
    n = (len(x) + 1) // 2
    assert res.current[:n].min() < 0 < res.current[n:].max()


def test_stacked_swv_returns_forward_then_reverse_samples():
    """A stacked SWV residual reads i_f at each forward sample time and
    i_r at each reverse one, in time order."""
    wave = swv(step=0.05)
    net = pulse.run(engine.as_spec(FAST), EL, wave, numerics=NATIVE)
    stacked = engine.run(FAST, EL, replace(wave, pulse=replace(wave.pulse, residual="stacked")),
                         numerics=NATIVE)  # fmt: skip
    assert np.array_equal(stacked.current[0::2], net.plus)
    assert np.array_equal(stacked.current[1::2], net.minus)
    assert np.array_equal(stacked.time[0::2], net.time_plus)


# ---------------------------------------------------------------------- PT17: fit
QUASI = Chemistry(E0=0.02, kinetics="butler_volmer", k0_cm_s=3e-3, D_ox_cm2_s=7e-6,
                  D_red_cm2_s=7e-6, c_ox_mM=1.0, c_red_mM=0.0)  # fmt: skip


@pytest.mark.slow
@pytest.mark.parametrize("tech", ["NPV", "DPV", "SWV"])
def test_pt17_pulse_fit_recovers_k0_e0_and_d(tech):
    """PT17: data simulated with known k⁰, E⁰′ and D are fitted from a perturbed start
    through the same observation (no ramp substitute): recovered to 1e-3 relative (k⁰, D)
    and 0.1 mV (E⁰′), as the existing recovery tests."""
    from echemlab import fit

    wave = {"NPV": npv(step=0.01, tp=0.01, tb=0.19), "DPV": dpv(step=0.01, tp=0.01, tb=0.09),
            "SWV": swv(step=0.01, tp=0.005)}[tech]  # fmt: skip
    data = engine.run(QUASI, EL, wave, numerics=NATIVE)
    sw = fit.Sweep(tech, data.potential, data.current, wave)
    start = replace(QUASI, E0=0.035, k0_cm_s=1e-2, D_ox_cm2_s=5e-6, D_red_cm2_s=5e-6)
    out = fit.fit_sweeps([sw], start, EL, ["E0", "k0_cm_s", "D_cm2_s"], workers=1,
                         numerics=NATIVE, time_limit_s=600)  # fmt: skip
    assert abs(out.values["E0"] - 0.02) < 1e-4
    assert abs(out.values["k0_cm_s"] / 3e-3 - 1) < 1e-3
    assert abs(out.values["D_cm2_s"] / 7e-6 - 1) < 1e-3


def test_pulse_fit_refusals():
    """A pulse fit refuses a projected C_dl (a layer's too) and a background by name; a
    datum off the programme's potential is refused (a wrong pulse mapping)."""
    from echemlab import background as bgm
    from echemlab import fit

    wave = dpv(step=0.02)
    data = engine.run(QUASI, EL, wave, numerics=NATIVE)
    sw = fit.Sweep("d", data.potential, data.current, wave)
    with pytest.raises(ValueError, match="projected C_dl"):
        fit.fit_sweeps([sw], QUASI, EL, ["E0", "Cdl_uF"], numerics=NATIVE)
    bg = bgm.Background(windows={1: ((0.2, 0.3),)})
    with pytest.raises(ValueError, match="a background applies"):
        fit.fit_sweeps([replace(sw, background=bg)], QUASI, EL, ["E0"], numerics=NATIVE)
    off = replace(sw, potential=sw.potential + 0.015)
    with pytest.raises(ValueError, match="check the pulse parameters"):
        fit.fit_sweeps([off], QUASI, EL, ["E0"], numerics=NATIVE)
    with pytest.raises(ValueError, match="projected C_dl"):  # a layer's too
        fit.fit_sweeps([sw], LAYER, EL, ["ET1.E0", "Cdl_uF"], numerics=NATIVE)
    film = replace(LAYER, tau_film_s=0.1)  # held as a staircase is
    with pytest.raises(ValueError, match="a DPV fit of a finite film is held"):
        fit.fit_sweeps([sw], film, EL, ["ET1.E0"], numerics=NATIVE)


# ---------------------------------------------------------------------- PT9, PT10: note_l
GAMMA_SI = 1e-10 * 1e4  # mol m⁻² (1e-10 mol cm⁻²)


def _langmuir_run(wave: Waveform, ks: float, rtol: float = 1e-8):
    """A Langmuir couple S0 ⇌ S1 + e⁻ (BV, α 0.5, E⁰ 0) on the core under a pulse
    programme (mixed.LawLayerBlock, no solution); (rows' values, programme, rows)."""
    from echemlab.mixed import LawLayerBlock, MixedModel

    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=ks, alpha=0.5),),
                       Gamma_mol_cm2=1e-10)  # fmt: skip
    none = MechanismSpec("no solution", (), ())
    prog, rows, _ = pulse.compile_pulse(wave)
    block = LawLayerBlock(MixedModel(none, lay), AREA, prog)
    vals, _ = pg.run(none, EL, prog, rows, "total", boundary=block,
                     numerics=Numerics(rtol=rtol, engine="native"))  # fmt: skip
    return vals, prog, rows


def note_l(prog: pg.Programme, rows, ks: float, alpha: float = 0.5) -> np.ndarray:
    """Exact recursion for a Langmuir layer: within a constant leg θ_ox relaxes as
    θ_eq + (θ_a − θ_eq)·e^(−K(t − t0)),
    K = k_ox + k_red, from equilibrium with the rest potential; the current is FAΓ·dθ_ox/dt
    (anodic +), a window's mean FAΓ·Δθ/w."""
    theta, start = [], 1.0 / (1.0 + math.exp(-f * prog.E_start))
    for g in prog.legs:
        k_ox, k_red = ks * math.exp((1 - alpha) * f * g.E0), ks * math.exp(-alpha * f * g.E0)
        theta.append((start, k_ox / (k_ox + k_red), k_ox + k_red))
        a, eq, K = theta[-1]
        start = eq + (a - eq) * math.exp(-K * (g.t1 - g.t0))
    fag = F * AREA * GAMMA_SI

    def at(leg, t):
        """θ_ox at t in leg."""
        a, eq, K = theta[leg]
        return eq + (a - eq) * math.exp(-K * (t - prog.legs[leg].t0))

    def value(r) -> float:
        """One row."""
        if isinstance(r, pg.Difference):
            return value(r.plus) - value(r.minus)
        a, eq, K = theta[r.leg]
        if isinstance(r, pg.Point):
            return -fag * K * (at(r.leg, r.t) - eq)
        return fag * (at(r.leg, r.end) - at(r.leg, r.start)) / (r.end - r.start)

    return np.array([value(r) for r in rows])


@pytest.mark.parametrize("tech", ["NPV", "DPV", "SWV"])
@pytest.mark.parametrize("sampling, w", [("sampled", 0.0), ("averaged", 0.005)])
def test_pt9_langmuir_layer_against_note_l(tech, sampling, w):
    """pt9: a kinetic Langmuir layer (k_s 20 s⁻¹, k_s·t_p 0.4) under each technique against
    `note_l`'s exact recursion, 1e-6 of the peak."""
    make = {"NPV": lambda **k: npv(tp=0.02, tb=0.08, E_base=-0.3, E_start=-0.3, E_end=0.3, **k),
            "DPV": lambda **k: dpv(tp=0.02, tb=0.08, E_start=-0.3, E_end=0.3, dE=0.05, **k),
            "SWV": lambda **k: swv(tp=0.02, E_start=-0.3, E_end=0.3, **k)}[tech]  # fmt: skip
    wave = make(sampling=sampling, window_s=w)
    vals, prog, rows = _langmuir_run(wave, 20.0, rtol=1e-10)
    ref = note_l(prog, rows, 20.0)
    assert np.max(np.abs(vals - ref)) < 1e-6 * np.max(np.abs(ref))


@pytest.mark.parametrize("sampling, w", [("sampled", 0.0), ("averaged", 0.01)])
def test_pt10_fast_layer_sample_excluding_the_jump(sampling, w):
    """pt10: a fast layer (k_s·t_p = 50) sampled away from the
    jump (a point; or a window with k_s·(t_p − w) = 25 ≥ 13) against `note_l` at the same
    k_s, 1e-6 of FAΓ/t_p at rtol 1e-10; the data are near zero (Montella III eq. 13's
    reversible limit), and far below a window over the whole leg (≈ Δθ·FAΓ/t_p)."""
    tp, ks = 0.02, 2500.0
    wave = swv(tp=tp, E_start=-0.3, E_end=0.3, sampling=sampling, window_s=w)
    vals, prog, rows = _langmuir_run(wave, ks, rtol=1e-10)
    unit = F * AREA * GAMMA_SI / tp
    assert np.max(np.abs(vals - note_l(prog, rows, ks))) < 1e-6 * unit
    whole = note_l(prog, pulse.compile_pulse(replace(wave, pulse=replace(
        wave.pulse, sampling="averaged", window_s=tp)))[1], ks)  # fmt: skip
    assert np.max(np.abs(vals)) < 1e-3 * np.max(np.abs(whole))


# ---------------------------------------------------------------------- PT8: IE oracle
def _ie_oracle(chem: Chemistry, wave: Waveform, M: int) -> np.ndarray:
    """The integral-equation oracle (integral_equation.flux, Butler–Volmer, R_u as a
    gain) on the pulse programme, M uniform steps in the shortest leg, every leg start on
    a node (node n stands for (t_{n−1}, t_n], so a sample at a leg's end is its left
    limit); point samples read at the node."""
    from echemlab import integral_equation as ie

    prog, rows, _ = pulse.compile_pulse(wave)
    h = min(g.t1 - g.t0 for g in prog.legs) / M
    t = np.arange(round(prog.duration / h) + 1) * h
    E = np.array([prog.legs[k].E0 for k in prog.leg_of(t - 0.5 * h)])
    E[0] = prog.E_start
    c_ox, c_red = chem.c_ox_mM * 1e-6, chem.c_red_mM * 1e-6  # mol cm⁻³
    if chem.Ru_ohm > 0:  # behind R_u the core starts at rest: Nernst split at E_start
        r = math.exp(-f * (prog.E_start - chem.E0))
        c_ox, c_red = (c_ox + c_red) / (1 + r), (c_ox + c_red) * r / (1 + r)
    area = AREA * 1e4  # cm²
    J = ie.flux(f * (E - chem.E0), h, k0=chem.k0_cm_s, alpha=chem.alpha, c_ox=c_ox,
                c_red=c_red, D_ox=chem.D_ox_cm2_s, D_red=chem.D_red_cm2_s,
                gain=f * F * area * chem.Ru_ohm)  # fmt: skip
    i = -F * area * J

    def value(r) -> float:
        """One row at its node."""
        if isinstance(r, pg.Difference):
            return value(r.plus) - value(r.minus)
        return float(np.interp(r.t, t, i))

    return np.array([value(r) for r in rows])


@pytest.mark.slow
@pytest.mark.parametrize("Ru", [0.0, 2000.0])
@pytest.mark.parametrize("tech", ["NPV", "DPV", "SWV"])
def test_pt8_finite_k0_against_the_ie_oracle(tech, Ru):
    """PT8: BV at k⁰ 3e-3 cm/s, planar, R_u = 0 and 2 kΩ (C_dl = 0: the oracle's R_u has
    no charging term), against the IE oracle on the same legs, 1e-4 of the peak. Each leg
    start is a √t singularity, which the uniform oracle resolves only to first order in
    h: it is Richardson-extrapolated over M and 2M (measured ≤ 1.3e-5 of the peak at M 50,
    first order alone 1.2e-3)."""
    wave = {"NPV": npv(step=0.02, tp=0.01, tb=0.04), "DPV": dpv(step=0.01, tp=0.01, tb=0.04),
            "SWV": swv(step=0.01, tp=0.005)}[tech]  # fmt: skip
    chem = replace(QUASI, Ru_ohm=Ru)
    sim = engine.run(chem, EL, wave, numerics=Numerics(rtol=1e-10, mesh_refine=2,
                                                       engine="native"))  # fmt: skip
    ref = 2 * _ie_oracle(chem, wave, 50) - _ie_oracle(chem, wave, 25)
    assert np.max(np.abs(sim.current - ref)) < 1e-4 * np.max(np.abs(ref))


# ------------------------------------------------- SWV quasireversible maximum of a layer
# Mirčeski, Komorsky-Lovrić & Lovrić 2007, Table 2.3 (p. 66): ω_max = k_s/f at the
# quasireversible maximum, αa 0.5, ΔE 5 mV. The table is the book's own first-order step
# scheme, eq. 2.97 (p. 61), at 25 increments per half-period (p. 9); the exact model
# (`note_l`) peaks at 0.8581 / 1.1602 under the ω-grid procedure of the two tests below, the
# limit eq. 2.97 approaches when refined with its sampling window held at t_p/25.
TABLE_2_3_A05 = {0.050: 0.88, 0.025: 1.19}
CLOSED_2_3_A05 = {0.050: 0.8581, 0.025: 1.1602}


def _eq_2_97_net_peak(omega: float, esw: float, n: int = 25, alpha_a: float = 0.5) -> float:
    """The net SWV peak |Ψ_f − Ψ_b| of Mirčeski's eq. 2.97 (backward Euler on θ_O, step
    d = 1/(2n·f)), sampled at each half-period's last increment, ΔE 5 mV, E − E⁰ from
    −0.4 to 0.4 V (oxidative): Ψ_m = ωe^{αaφ_m}[1 − (1 + e^{−φ_m})/(2n)·Σ_{j<m}Ψ_j] /
    [1 + ωe^{αaφ_m}(1 + e^{−φ_m})/(2n)]."""
    phi = np.repeat(f * np.ravel(np.column_stack([np.arange(-0.4, 0.4 + 1e-12, 0.005) + esw,
                                                  np.arange(-0.4, 0.4 + 1e-12, 0.005) - esw])),
                    n)  # fmt: skip
    total, psi = 0.0, np.empty(len(phi))
    for m, p in enumerate(phi):
        a, b = omega * math.exp(alpha_a * p), (1 + math.exp(-p)) / (2 * n)
        psi[m] = a * (1 - b * total) / (1 + a * b)
        total += psi[m]
    return float(np.max(np.abs(psi[n - 1 :: 2 * n] - psi[2 * n - 1 :: 2 * n])))


@pytest.mark.parametrize("amp", sorted(TABLE_2_3_A05))
def test_pt14_eq_2_97_at_25_increments_reproduces_table_2_3(amp):
    """The reference: Mirčeski's eq. 2.97 at 25 increments per half-period puts the
    maximum at Table 2.3's value to half its last digit (measured 0.8807 / 1.1910), so the
    table carries the book's step scheme, and the exact model's 0.8581 / 1.1602 is the
    reference echem-lab is held to (test_pt14_quasireversible_maximum_of_a_layer)."""
    from scipy.optimize import minimize_scalar

    best = minimize_scalar(lambda w: -_eq_2_97_net_peak(w, amp), bounds=(0.5, 1.6),
                           method="bounded", options={"xatol": 1e-5})  # fmt: skip
    assert abs(best.x - TABLE_2_3_A05[amp]) <= 0.005, best.x


@pytest.mark.slow
@pytest.mark.parametrize("amp", sorted(TABLE_2_3_A05))
def test_pt14_quasireversible_maximum_of_a_layer(amp):
    """The net SWV peak of a Langmuir layer against ω = k_s/f, on ω = table ± 0.04·k
    (k = −3 … 3), the maximum from the parabola through the three largest. Each sample is
    the mean over the last t_p/25, Mirčeski's sampling. Against the exact model under the
    same procedure (`note_l` on the same rows, and CLOSED_2_3_A05: 0.8581 / 1.1602), 1e-3;
    Table 2.3 itself (0.88 / 1.19) is the book's discretisation (the test above)."""
    fq = 10.0
    tp = 1 / (2 * fq)
    ws = TABLE_2_3_A05[amp] + 0.04 * np.arange(-3, 4)
    peaks, exact = [], []
    for w in ws:
        wave = swv(E_start=0.4, E_end=-0.4, amp=amp, step=0.005, tp=tp, sampling="averaged",
                   window_s=tp / 25)  # fmt: skip
        vals, prog, rows = _langmuir_run(wave, w * fq, rtol=1e-9)
        peaks.append(_net_peak(np.abs(vals)))
        exact.append(_net_peak(np.abs(note_l(prog, rows, w * fq))))

    def vertex(p) -> float:
        """ω at the parabola's vertex through the three largest."""
        k = int(np.argmax(p))
        assert 0 < k < len(ws) - 1
        a, b, c = p[k - 1 : k + 2]
        return ws[k] + 0.5 * 0.04 * (a - c) / (a - 2 * b + c)

    w_max, w_exact = vertex(peaks), vertex(exact)
    assert abs(w_exact - CLOSED_2_3_A05[amp]) <= 1e-4, w_exact
    assert abs(w_max - w_exact) <= 1e-3, (w_max, w_exact)


# ---------------------------------------------------------------------- PT13
@pytest.mark.slow
def test_pt13_thick_film_swv_against_note_s():
    """pt13: a fast film (k_s 1e5 s⁻¹, the KFilmLawBlock) in the thick-film limit is `note_s`
    with C* = Γ/d and D_film = d²/τ, so nFAD^½C*/π^½ = nFAΓ/(πτ)^½. τ = 20 s against
    t_scan = 1.22 s (the whole scan, 122 half-cycles of 10 ms): L²/(D_film·t_scan) =
    τ/t_scan = 16 ≥ 8, the wall's image term ≈ 2e^−16. 1e-3 of the net peak (measured
    4.3e-6)."""
    from echemlab import films

    tau = 20.0
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=1e5),), Gamma_mol_cm2=1e-10,
                         tau_film_s=tau)  # fmt: skip
    wave = swv(step=0.01, tp=0.01)
    prog, rows, _ = pulse.compile_pulse(wave)
    assert tau / prog.duration >= 8
    block = films.make_film_block(model, AREA, prog, 0.0)
    none = MechanismSpec("surface layer", (), ())
    vals, _ = pg.run(none, EL, prog, rows, "total", boundary=block,
                     numerics=Numerics(rtol=1e-9, engine="native"))  # fmt: skip
    unit = Chemistry(E0=0.0, D_ox_cm2_s=1.0, D_red_cm2_s=1.0)
    ref = note_s(prog, rows, unit) / scale(unit) * F * AREA * GAMMA_SI / math.sqrt(math.pi * tau)
    assert np.max(np.abs(vals - ref)) < 1e-3 * np.max(np.abs(ref))


# ---------------------------------------------------------------------- Regressions
def test_bad_fit_times_are_refused():
    """A NaN, negative, infinite or late t_eval read a plausible datum; refused."""
    w = swv(E_start=0.0, E_end=0.1, step=0.1, tp=0.05)
    for t in ([-1.0], [float("nan")], [float("inf")], [100.0]):
        with pytest.raises(ValueError, match="inside the programme"):
            engine.run(FAST, EL, w, t_eval=np.array(t), numerics=NATIVE)


def test_windows_at_the_validation_edges():
    """A window validate accepts (w up to the leg × (1 + 1e-12)) compiles, as the whole
    leg; a window below the round-off of its leg's end is refused when compiled."""
    w = swv(E_start=0.0, E_end=0.1, step=0.1, tp=0.05, sampling="averaged",
            window_s=0.05 * (1 + 5e-13))  # fmt: skip
    prog, rows, _ = pulse.compile_pulse(w)
    assert rows[0].plus.start == prog.legs[0].t0
    tiny = replace(w, pulse=replace(w.pulse, window_s=1e-20))
    with pytest.raises(ValueError, match="round-off"):
        pulse.compile_pulse(tiny)


def test_sweep_readers_refuse_or_skip_a_pulse():
    """series.peaks read a pulse's unused E_vertex and scan rate; edge.estimate applied
    the ramp formula to them. series.peaks now reads a DPV's pulse peak (no scan
    rate or vertex: pulse_peaks), and still refuses NPV."""
    from echemlab import edge, series

    res = engine.run(FAST, EL, dpv(), numerics=NATIVE)
    row = series.peaks(res.time, res.potential, res.current, dpv(), "zero")
    assert "ip_f_A" not in row and row["ip_A"] < 0
    with pytest.raises(ValueError, match="not NPV"):
        series.peaks(res.time, res.potential, res.current, npv(), "zero")
    assert edge.estimate(FAST, Electrode.disc(0.005), dpv()) is None


def test_block_quantity_keeps_the_whole_faradaic_datum():
    """With quantity "block", datum_faradaic was the block's datum, not the faradaic."""
    from echemlab.mixed import LawLayerBlock, MixedModel

    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=20.0),), Gamma_mol_cm2=1e-10)
    spec = engine.as_spec(FAST)
    w = dpv(step=0.05)
    block = LawLayerBlock(MixedModel(spec, lay), AREA, pg.from_waveform(w))
    res = pulse.run(spec, EL, w, numerics=NATIVE, boundary=block, quantity="block")
    full = pulse.run(spec, EL, w, numerics=NATIVE, boundary=block, quantity="faradaic")
    assert np.allclose(res.datum_faradaic, full.datum, rtol=1e-12, atol=0)
    assert not np.allclose(res.datum, full.datum)


def test_pulse_fit_refuses_segments_and_nan():
    """Per-segment windows were ignored (every datum fitted); NaN
    potentials passed the half-step check."""
    from echemlab import fit

    wave = dpv(step=0.02)
    data = engine.run(QUASI, EL, wave, numerics=NATIVE)
    sw = fit.Sweep("d", data.potential, data.current, wave)
    for bad in (replace(sw, windows={1: (-0.1, 0.1)}), replace(sw, segments=(1,))):
        with pytest.raises(ValueError, match="one potential window"):
            fit.fit_sweeps([bad], QUASI, EL, ["E0"], numerics=NATIVE)
    with pytest.raises(ValueError, match="must be finite"):
        fit.fit_sweeps([replace(sw, potential=np.full_like(sw.potential, np.nan))], QUASI,
                       EL, ["E0"], numerics=NATIVE)  # fmt: skip
    kept = fit._prepare(replace(sw, window=(-0.11, 0.11)))
    assert kept.w.sum() == np.sum(np.abs(sw.potential) <= 0.11) == 11


def test_convergence_and_collapsed_window_on_a_tiny_leg():
    """convergence.check of a pulse compares the whole curve (no sweep
    peaks); a window collapsed below the round-off of a leg shorter than that
    round-off was snapped to the whole leg, not refused."""
    from echemlab import convergence

    w = dpv(step=0.05)
    out = convergence.check(lambda num: engine.run(FAST, EL, w, numerics=num), NATIVE, w,
                            "zero")  # fmt: skip
    assert len(out) == 1 and out.iloc[0]["quantity"].startswith("Whole curve")
    tiny = swv(E_start=0.0, E_end=0.1, step=0.1, tp=1e-15, t_quiet_s=1.0, sampling="averaged",
               window_s=1e-30)  # fmt: skip
    with pytest.raises(ValueError, match="round-off"):
        pulse.compile_pulse(tiny)


# ---------------------------------------------------------------------- routing
def _layer_wave(tech: str, step: float = 0.02, **kw) -> Waveform:
    """The pt9 programmes (t_p 20 ms, base 80 ms, −0.3 → 0.3 V), 20 mV steps by default."""
    common = {"E_start": -0.3, "E_end": 0.3, "step": step, "tp": 0.02, **kw}
    if tech == "NPV":
        return npv(tb=0.08, E_base=-0.3, **common)
    if tech == "DPV":
        return dpv(tb=0.08, dE=0.05, **common)
    return swv(**common)


@pytest.mark.parametrize("tech", [pytest.param("NPV", marks=pytest.mark.slow), "DPV", "SWV"])
def test_surface_layer_pulse_against_note_l(tech):
    """surface.simulate routes a kinetic Langmuir layer's pulse to the core: its
    data against `note_l`'s exact recursion, 1e-6 of the peak (the pt9 bound; the programme
    path's held rtol is not tightened here); with output times each reads its own datum,
    and behind R_u = 1 Ω (iR ≤ 3e-6 V) the data stay within 1e-3 of `note_l`."""
    wave = _layer_wave(tech, sampling="averaged", window_s=0.005)
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=20.0, alpha=0.5),),
                       Gamma_mol_cm2=1e-10)  # fmt: skip
    res = surface.simulate(lay, AREA, wave)
    prog, rows, x = pulse.compile_pulse(wave)
    ref = note_l(prog, rows, 20.0)
    peak = np.max(np.abs(ref))
    assert np.max(np.abs(res.current - ref)) < 1e-6 * peak
    assert np.array_equal(res.potential, x)
    assert res.metadata["solution_current"].startswith(f"{tech}: one datum per")
    t, _ = pulse.data_axis(wave)
    picked = surface.simulate(lay, AREA, wave, t_eval=t[::3])
    assert np.max(np.abs(picked.current - ref[::3])) < 1e-6 * peak
    behind = surface.simulate(replace(lay, Ru_ohm=1.0), AREA, wave)
    assert np.max(np.abs(behind.current - ref)) < 1e-3 * peak


@pytest.mark.parametrize("tech", ["NPV", "DPV", "SWV"])
def test_nernstian_layer_pulse_closed_form(tech):
    """A Nernstian layer at R_u = 0 (k_s = ∞) runs the closed form, never pairing row k
    with leg k: a point reads 0 A, and so does a window inside its leg
    (DPV's base); a window as long as its leg reads that leg's jump, [FAΓ·Δθ_O +
    C_dl·ΔE]/t, θ_O = 1/(1 + e^{−f(E − E⁰)}) (Langmuir, Nernst). The same against the
    core's fast layer (k_s 1e6 s⁻¹) to 1e-6 of the peak; a stacked SWV residual alternates
    i_f and i_r."""
    rev = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=math.inf),), Gamma_mol_cm2=1e-10)
    cdl = 1e-6
    point = surface.simulate(rev, AREA, _layer_wave(tech), Cdl_F=cdl)
    assert np.all(point.current == 0.0)
    assert "closed form" in point.metadata["surface_path"]
    wave = _layer_wave(tech, sampling="averaged", window_s=0.02)
    res = surface.simulate(rev, AREA, wave, Cdl_F=cdl)
    prog, rows, _ = pulse.compile_pulse(wave)
    E = np.array([prog.E_start] + [g.E0 for g in prog.legs])
    jump = F * AREA * GAMMA_SI * np.diff(1 / (1 + np.exp(-f * E))) + cdl * np.diff(E)

    def value(r) -> float:
        """A window: its leg's jump over the leg when it spans the leg, else 0."""
        if isinstance(r, pg.Difference):
            return value(r.plus) - value(r.minus)
        whole = r.end - r.start == prog.legs[r.leg].t1 - prog.legs[r.leg].t0
        return jump[r.leg] / (r.end - r.start) if whole else 0.0

    ref = np.array([value(r) for r in rows])
    assert np.max(np.abs(res.current - ref)) < 1e-12 * np.max(np.abs(ref))
    fast = replace(rev, couples=(SurfaceCouple(E0=0.0, ks_s=1e6),))
    core = surface.simulate(fast, AREA, wave, Cdl_F=cdl)
    assert "closed form" not in core.metadata["surface_path"]
    assert np.max(np.abs(core.current - ref)) < 1e-6 * np.max(np.abs(ref))
    if tech == "SWV":
        stacked = replace(wave, pulse=replace(wave.pulse, residual="stacked"))
        st = surface.simulate(rev, AREA, stacked, Cdl_F=cdl)
        i_f = [value(r.plus) for r in rows]
        i_r = [value(r.minus) for r in rows]
        both = np.ravel(np.column_stack([i_f, i_r]))
        assert np.max(np.abs(st.current - both)) < 1e-12 * np.max(np.abs(both))
    t, _ = pulse.data_axis(wave)
    picked = surface.simulate(rev, AREA, wave, t_eval=t[::2], Cdl_F=cdl)
    assert np.array_equal(picked.current, res.current[::2])


def test_thick_film_swv_through_surface_simulate():
    """PT13 through surface.simulate: a fast film (k_s 1e5 s⁻¹) in the thick-film
    limit is `note_s` with C* = Γ/d and D_film = d²/τ; τ/t_scan = 77 ≥ 8. 1e-3 of the net
    peak (measured 3.9e-6)."""
    tau = 20.0
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=1e5),), Gamma_mol_cm2=1e-10,
                         tau_film_s=tau)  # fmt: skip
    wave = swv(step=0.05, tp=0.01)
    res = surface.simulate(model, AREA, wave)
    prog, rows, _ = pulse.compile_pulse(wave)
    assert tau / prog.duration >= 8
    unit = Chemistry(E0=0.0, D_ox_cm2_s=1.0, D_red_cm2_s=1.0)
    ref = note_s(prog, rows, unit) / scale(unit) * F * AREA * GAMMA_SI / math.sqrt(math.pi * tau)
    assert np.max(np.abs(res.current - ref)) < 1e-3 * np.max(np.abs(ref))
    assert "film_form" in res.metadata


@pytest.mark.parametrize("tech", ["DPV", pytest.param("SWV", marks=pytest.mark.slow)])
def test_mixed_parallel_channels_against_note_s_and_note_l(tech):
    """A mixed model with no exchange is two parallel channels: at R_u = 0 and
    C_dl = 0 its solution part is `note_s` (fast BV, the pt1 bound of 2e-4 of i_d at t_p), its
    layer part (`current_surface`) `note_l` (1e-6 of the layer's peak), and the total their sum.
    Output times read their own data. Behind R_u = 1 Ω (no coupling to speak of) the
    total is the solution's own run behind the same R_u (which starts from rest at
    E_start, unlike R_u = 0) plus `note_l`, within 1e-3 of the peak."""
    from echemlab import mixed

    wave = _layer_wave(tech, step=0.05)
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=20.0, alpha=0.5),),
                       Gamma_mol_cm2=1e-10)  # fmt: skip
    model = MixedModel(engine.as_spec(FAST), lay)
    res = mixed.simulate(model, EL, wave)
    prog, rows, _ = pulse.compile_pulse(wave)
    sol, lay_ref = note_s(prog, rows, FAST), note_l(prog, rows, 20.0)
    assert np.max(np.abs(res.current_solution - sol)) < 2e-4 * i_d(FAST, 0.02)
    assert np.max(np.abs(res.current_surface - lay_ref)) < 1e-6 * np.max(np.abs(lay_ref))
    assert np.allclose(res.current, res.current_solution + res.current_surface, rtol=0,
                       atol=1e-15)  # fmt: skip
    t, _ = pulse.data_axis(wave)
    picked = mixed.simulate(model, EL, wave, t_eval=t[1::3])
    assert np.array_equal(picked.current, res.current[1::3])
    assert np.array_equal(picked.current_surface, res.current_surface[1::3])
    behind = mixed.simulate(replace(model, Ru_ohm=1.0), EL, wave)
    assert behind.current_solution is None
    assert np.max(np.abs(behind.current_surface - lay_ref)) < 1e-3 * np.max(np.abs(lay_ref))
    ref = engine.run(replace(FAST, Ru_ohm=1.0), EL, wave).current + lay_ref
    assert np.max(np.abs(behind.current - ref)) < 1e-3 * np.max(np.abs(ref))


def _frumkin_branch(E: float, lam: float, u_from: float) -> float:
    """The logit u = ln(θ_O/θ_R) a Frumkin layer (λ only, g = λ) relaxes to at constant E
    from u_from: the first root above u_from of u = f(E − E⁰) − 2λθ_R (E⁰ 0), the
    isotherm surface._frumkin_point solves; past g = 2 the lowest stable branch until the
    upper spinodal."""
    from scipy.optimize import brentq
    from scipy.special import expit

    def phi(u):
        """Isotherm residual."""
        return u - f * E + 2 * lam * expit(-u)

    us = np.linspace(u_from, 60.0, 60001)
    v = phi(us)
    k = int(np.flatnonzero(np.sign(v[1:]) != np.sign(v[:-1]))[0])
    return brentq(phi, us[k], us[k + 1], xtol=1e-14)


@pytest.mark.slow
def test_frumkin_past_g2_npv_against_its_isotherm():
    """A Frumkin layer past g = 2 (λ 3, the phase path) runs pulses and carries the flag
    "phase_constant_legs". An NPV from a base on the reduced branch, each pulse
    averaged over its whole leg, reads FAΓ·(θ_O(end) − θ_O(base))/t_p; with k_s 1e3 s⁻¹ the
    layer reaches the branch it relaxes to (_frumkin_branch) except near the spinodals,
    where the passage slows (critical slowing down). Away from them (20 mV beyond E_s+, 50
    mV below E_s−): 1e-6 of FAΓ/t_p (measured ≤ 1e-8); the jump to the oxidised branch
    is past E_s+. Behind R_u = 1 Ω it runs and is flagged too."""
    from scipy.special import expit

    lam, tp = 3.0, 0.02
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=1e3),), Gamma_mol_cm2=1e-10,
                         lam=lam)  # fmt: skip
    wave = npv(E_start=-0.2, E_end=0.3, E_base=-0.3, step=0.02, tp=tp, tb=0.04,
               sampling="averaged", window_s=tp)  # fmt: skip
    res = surface.simulate(model, AREA, wave)
    assert res.metadata["phase_constant_legs"] == surface.PHASE_CONSTANT_LEG_FLAG
    lo, hi = surface.phase_spinodals_V(model)
    ub = _frumkin_branch(-0.3, lam, -60.0)
    unit = F * AREA * GAMMA_SI / tp
    ref = np.array([unit * (expit(_frumkin_branch(E, lam, ub)) - expit(ub))
                    for E in res.potential])  # fmt: skip
    far = (res.potential <= lo - 0.05) | (res.potential >= hi + 0.02)
    assert far.sum() >= 15
    assert np.max(np.abs(res.current - ref)[far]) < 1e-6 * unit
    assert np.all(ref[res.potential >= hi + 0.02] > 0.9 * unit)  # the oxidised branch
    assert np.all(ref[res.potential <= lo - 0.05] < 0.1 * unit)
    # inside the bistable interval the pulse stays on the reduced branch it starts from
    inside = (res.potential > lo) & (res.potential < hi)
    assert inside.any() and np.all(res.current[inside] < 0.5 * unit)
    behind = surface.simulate(replace(model, Ru_ohm=1.0), AREA, wave)
    assert behind.metadata["phase_constant_legs"] == surface.PHASE_CONSTANT_LEG_FLAG


@pytest.mark.slow
def test_surface_layer_dpv_fit_recovers_ks_and_e0():
    """A layer's pulse fit runs through surface.simulate: DPV data of a kinetic
    Langmuir layer (k_s 20 s⁻¹, E⁰ 10 mV) fitted from a perturbed start recover k_s to
    1e-3 relative and E⁰ to 0.1 mV (the recovery tests' bounds)."""
    from echemlab import fit

    wave = _layer_wave("DPV")
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.01, ks_s=20.0),), Gamma_mol_cm2=1e-10)
    data = surface.simulate(truth, AREA, wave)
    sw = fit.Sweep("dpv", data.potential, data.current, wave)
    start = replace(truth, couples=(SurfaceCouple(E0=0.02, ks_s=10.0),))
    out = fit.fit_sweeps([sw], start, EL, ["ET1.E0", "ET1.ks"], workers=1, time_limit_s=300)
    assert abs(out.values["ET1.E0"] - 0.01) < 1e-4
    assert abs(out.values["ET1.ks"] / 20.0 - 1) < 1e-3
