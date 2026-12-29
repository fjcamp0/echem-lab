"""The programme of legs and the observations on charge.

Validation logic. The core integrates legs
(t0, t1, E0, slope) and every datum is a linear functional of the charges q_F, q_B and
q_C = C_dl·(E_eff − E_start) (`programme.py`, `solution.ChargeReader`). Checked here:

a. compilation: a Waveform's legs are 1.x's segments, a run of the Waveform and of its
   Programme is the same to the bit, the staircase steps sit at E_ramp(t_n);
b. chronocoulometry: q(t) of the planar reversible CA against the integral of
   Cottrell, Q = 2FAc√(Dt/π) (Compton 2014 eq. 4.12 integrated), 5e-5 relative on
   [0.001, 1] s, the first output included (an early current error
   stays in q as a constant offset and biases the Anson intercept). The error is the
   mesh's, second order in mesh_refine (rtol 1e-8 and 1e-10 read the same), so the gate
   holds at mesh_refine 2; mesh_refine 1 is recorded (8.2e-5 at 1 ms, 3.1e-5 on
   [0.01, 1] s), not gated;
c. jumps at R_u = 0: the charge a jump moves is C_dl·ΔE exactly; a window that starts at
   the leg's start carries it, one that starts later does not;
d. the double layer as a charge on a staircase: averaged total − averaged faradaic
   = C_dl·ΔE/Δt at R_u = 0 (the earlier sampled rule gave 0), and behind R_u the RC closed form per
   step;
e. point samples are the left limit inside their leg: a rest leg then a step gives 0 at the
   rest leg's end and Cottrell after the step;
f. the interval-averaged bin rule as windows: equal to surface._interval_average on the same
   charges;
g. the reader keeps the observation rows only, and SciPy's Radau dense-output
   piece still has the fields it slices (a guard on the upstream layout).
"""

import math

import numpy as np
import pytest

from echemlab import engine, lumping, solution
from echemlab import programme as pg
from echemlab.params import Chemistry, Electrode, Numerics, Waveform
from echemlab.surface import _interval_average, _segments

EL = Electrode(area_mm2=1.0)
AREA = 1e-6  # m²
F = solution.FARADAY
NATIVE = Numerics(engine="native")
CA = Waveform("CA", E_start=0.5, E_step=-0.5, duration_s=1.0)


def _spec(chem: Chemistry):
    """The resolved, lumped MechanismSpec engine.run would give the native core."""
    return lumping.reduce(engine.resolve(chem, None)).spec


# ---------------------------------------------------------------------- a. compilation
def test_a_waveform_compiles_to_its_segments():
    """CV/LSV legs are surface._segments; CA is one hold after the rest at E_start."""
    cv = Waveform("CV", 0.5, -0.5, 0.1, n_cycles=2, E_vertex2=0.7)
    prog = pg.from_waveform(cv)
    assert [tuple(leg) for leg in prog.legs] == _segments(cv)
    assert prog.E_start == 0.5 and prog.jumps() == []
    ca = pg.from_waveform(CA)
    assert ca.legs == (pg.Leg(0.0, 1.0, -0.5, 0.0),) and ca.jumps() == [0]
    assert solution._programme(CA) == [(0.0, 1.0, -0.5, 0.0)]


def test_a_bad_programmes_are_refused():
    """Legs start at 0, follow each other exactly, t1 > t0, finite values."""
    with pytest.raises(ValueError, match="start at t = 0"):
        pg.Programme([(0.5, 1.0, 0.0, 0.0)], 0.0).validate()
    with pytest.raises(ValueError, match="must start where"):
        pg.Programme([(0.0, 1.0, 0.0, 0.0), (1.1, 2.0, 0.0, 0.0)], 0.0).validate()
    with pytest.raises(ValueError, match="t1 must exceed"):
        pg.Programme([(0.0, 0.0, 0.0, 0.0)], 0.0).validate()
    with pytest.raises(ValueError, match="finite"):
        pg.Programme([(0.0, 1.0, math.nan, 0.0)], 0.0).validate()
    with pytest.raises(ValueError, match="whole number"):
        pg.staircase(Waveform("LSV", 0.5, 0.0, 0.1), 0.003)


def test_a_staircase_steps_sit_on_the_ramp_at_their_end():
    """Leg n holds E_ramp(t_n), Δt = ΔE/v; the vertices are hit exactly."""
    cv = Waveform("CV", 0.2, -0.1, 0.1)
    prog = pg.staircase(cv, 0.005)
    assert len(prog.legs) == 120
    ramp = pg.from_waveform(cv)
    ends = np.array([leg.t1 for leg in prog.legs])
    np.testing.assert_allclose([leg.E0 for leg in prog.legs], ramp.potential(ends), atol=1e-12)
    assert prog.legs[59].E0 == -0.1 and prog.legs[-1].E0 == 0.2
    assert all(leg.slope == 0 for leg in prog.legs)
    assert prog.jumps() == list(range(120))  # every step starts with a jump
    assert all(abs(leg.t1 - leg.t0 - 0.05) < 1e-12 for leg in prog.legs)


@pytest.mark.parametrize("ru, cdl", [(0.0, 0.0), (0.0, 1e-7), (100.0, 1e-7), (100.0, 0.0)])
def test_a_waveform_and_its_programme_give_the_same_run(ru, cdl):
    """The core reads a Waveform through its Programme: the same curve, to the bit."""
    chem = Chemistry(Ru_ohm=ru)
    spec = _spec(chem)
    for wave in (Waveform("CV", 0.4, -0.4, 0.5), Waveform("CA", 0.4, E_step=-0.3,
                                                          duration_s=0.2)):  # fmt: skip
        a = solution.simulate(spec, EL, wave, Cdl_F=cdl, numerics=NATIVE)
        b = solution.simulate(spec, EL, pg.from_waveform(wave), Cdl_F=cdl, numerics=NATIVE)
        assert np.array_equal(a.time, b.time)
        assert np.array_equal(a.current, b.current)


# ---------------------------------------------------------------------- b. chronocoulometry
def test_b_chronocoulometry_is_the_integral_of_cottrell():
    """q(t) − q(0⁻) of the planar reversible CA = −2FAc√(Dt/π), ≤ 5e-5 relative on
    [0.001, 1] s at mesh_refine 2 (measured 2.1e-5 at 1 ms; 8.0e-6 on [0.01, 1] s); the
    total adds the jump's C_dl·ΔE exactly. Charge convergence: the error
    falls ×3.9 per halving of the mesh (refine 1 → 2 → 4: 8.2e-5, 2.1e-5, 5.3e-6 at 1 ms),
    rtol plays no part; ℓ_min = √(D·1 ms) = 0.84 µm, first node at 0.01·ℓ_min (refine 2),
    growth 1 + 0.05/refine from there (Soft Potato's default mesh, solution._mesh).
    The t = 0 sample (the CA leg's right limit) reads the Nernst rows' jump charge: node 0's
    half-cell storage, first order in the mesh (−0.79, −0.40 nC at refine 1, 2), which the BV
    stand-in spent in ~1e-11 s and so counted from the first t > 0 on, as the rows do. It adds to
    the t = 0 projection's charge at E_start (metadata start_charge_C):
    from E_start 0.5 V that is ~1e-17 C, 3.5e-9 of the jump's."""
    chem = Chemistry()
    t = np.concatenate([[0.0], np.geomspace(1e-3, 1.0, 400)])
    prog, rows, x = pg.compile_chronocoulometry(CA, t)
    assert np.array_equal(x, t)
    cdl = 2e-7
    D = chem.D_ox_cm2_s * 1e-4
    ref = -2 * F * AREA * chem.c_ox_mM * np.sqrt(D * t / np.pi)
    err, q0 = {}, {}
    for refine in (1.0, 2.0):
        numerics = Numerics(mesh_refine=refine, engine="native")
        q_f, sim = pg.run(_spec(chem), EL, prog, rows, "faradaic", t_eval=t, Cdl_F=cdl,
                          numerics=numerics)  # fmt: skip
        jumps = sim.metadata["algebraic"]["jumps"]
        assert [j["t"] for j in jumps] == [0.0]
        start = sim.metadata["algebraic"]["start_charge_C"]
        assert start is not None and abs(start) < 1e-6 * abs(jumps[0]["charge_C"])
        # q(0⁺) − q(0⁻): the start's projection at E_start, then the jump's to E_step
        assert q_f[0] == pytest.approx(start + jumps[0]["charge_C"], rel=1e-12, abs=0)
        q0[refine] = q_f[0]
        err[refine] = np.abs(q_f[1:] / ref[1:] - 1)
    assert 1.8 <= q0[1.0] / q0[2.0] <= 2.2  # first order in vol₀: a discretisation charge
    late = t[1:] >= 0.01
    assert np.max(err[2.0]) <= 5e-5  # the gate, first output included
    assert np.max(err[2.0][late]) <= 1e-5  # reported: [0.01, 1] s
    assert np.max(err[1.0][late]) <= 5e-5  # mesh_refine 1 on 1.x's window
    assert np.max(err[1.0]) / np.max(err[2.0]) > 3.0  # second order: the mesh's error
    x1 = sim.x[1] / math.sqrt(D * 1e-3)
    assert x1 <= 0.011  # first node vs ℓ_min at refine 2 (0.0100)
    q_tot = pg.observe(sim, rows, "total")
    np.testing.assert_allclose(q_tot - q_f, cdl * (CA.E_step - CA.E_start), rtol=1e-12)


# ---------------------------------------------------------------------- c. jumps
def _two_holds(e1=0.5, e2=0.3, t1=0.5, t2=1.0):
    """A hold at e1 then a jump to e2 (V), both far positive of E⁰ = 0 (Ox only: q_F ≈ 0)."""
    return pg.Programme([(0.0, t1, e1, 0.0), (t1, t2, e2, 0.0)], e1)


def test_c_a_jump_moves_cdl_times_delta_e_at_ru_zero():
    """R_u = 0: the jump's charge C_dl·ΔE lands in q_C at once (a Dirac in current); a
    window from the leg's start carries it, a window from later does not (m10)."""
    cdl = 1e-6
    prog = _two_holds()
    rows = [pg.Window(1, 0.5, 0.6), pg.Window(1, 0.5 + 1e-9, 0.6), pg.Charge(1, 0.5),
            pg.Charge(0, 0.5)]  # fmt: skip
    tot, sim = pg.run(_spec(Chemistry()), EL, prog, rows, "total", Cdl_F=cdl, numerics=NATIVE)
    far = pg.observe(sim, rows, "faradaic")
    dq_c = (tot - far) * np.array([0.1, 0.1 - 1e-9, 1.0, 1.0])  # back to coulombs
    assert dq_c[0] == pytest.approx(cdl * (0.3 - 0.5), rel=1e-12)
    assert abs(dq_c[1]) <= 1e-12 * cdl  # round-off of total − faradaic
    assert dq_c[2] == pytest.approx(cdl * (0.3 - 0.5), rel=1e-12)  # inside leg 1
    assert dq_c[3] == 0.0  # left limit inside leg 0: before the jump
    q_c = sim.charge_at.charges([0.5, 0.5 + 1e-9], [1, 1], left=True)[2]
    assert q_c[0] == 0.0 and q_c[1] == pytest.approx(cdl * (0.3 - 0.5), rel=1e-12)
    reader = sim.charge_at
    left = reader.charges([0.5], 1, left=True)
    np.testing.assert_array_equal(left, reader.charges([0.5], 0))  # q(t0⁻) = leg 0's end
    np.testing.assert_array_equal(reader.charges([0.0], 0, left=True), np.zeros((3, 1)))


def test_c_behind_ru_the_jump_charge_flows_through_ru():
    """C_dl > 0 behind R_u: E_eff is continuous, q_C has no jump; after ≫ R_u·C_dl the
    double layer has taken C_dl·ΔE (RC closed form, faradaic negligible here)."""
    cdl, ru = 1e-6, 1000.0  # R_u·C_dl = 1 ms
    prog = _two_holds()
    rows = [pg.Charge(1, 0.5), pg.Charge(1, 0.5 + 1e-3), pg.Charge(1, 1.0)]
    tot, sim = pg.run(_spec(Chemistry(Ru_ohm=ru)), EL, prog, rows, "total", Cdl_F=cdl,
                      numerics=NATIVE)  # fmt: skip
    far = pg.observe(sim, rows, "faradaic")
    q_c = tot - far
    assert abs(q_c[0]) <= 1e-12 * cdl
    assert q_c[1] == pytest.approx(cdl * -0.2 * (1 - math.exp(-1.0)), rel=1e-5)
    assert q_c[2] == pytest.approx(cdl * -0.2, rel=1e-6)


# ---------------------------------------------------------------------- d. double layer
STAIR = Waveform("LSV", 0.6, 0.4, 0.1)  # far positive of E⁰ = 0: a blank, q_F ≈ 0


def test_d_averaged_staircase_carries_the_charging_current():
    """At R_u = 0: the whole-step average of total − faradaic is C_dl·ΔE/Δt = C_dl·v
    on every step (the earlier sampled C_dl·dE/dt gave 0), to 1e-10 of it."""
    cdl = 1e-6
    prog, rows, x = pg.compile_staircase(STAIR, 0.01, "averaged")
    assert np.allclose(x, 0.6 - 0.01 * np.arange(1, 21))
    tot, sim = pg.run(_spec(Chemistry()), EL, prog, rows, "total", Cdl_F=cdl, numerics=NATIVE)
    far = pg.observe(sim, rows, "faradaic")
    np.testing.assert_allclose(tot - far, -cdl * 0.1, rtol=1e-10)
    # a point sample never sees the Dirac: sampled total = sampled faradaic on a hold
    _, pts, _ = pg.compile_staircase(STAIR, 0.01, "sampled", gamma=0.5)
    tot_p, sim_p = pg.run(_spec(Chemistry()), EL, prog, pts, "total", Cdl_F=cdl,
                          numerics=NATIVE)  # fmt: skip
    np.testing.assert_array_equal(tot_p, pg.observe(sim_p, pts, "faradaic"))


def test_d_averaged_staircase_behind_ru_is_the_rc_closed_form():
    """The same identity behind R_u on a blank: per step the average of total − faradaic
    is C_dl·[E_eff(t_n) − E_eff(t_{n−1})]/Δt, E_eff relaxing to E_n with τ = R_u·C_dl
    from where the step before left it (closed form), to 1e-6 of C_dl·v."""
    cdl, ru = 1e-5, 1000.0  # τ = 10 ms, Δt = 100 ms
    prog, rows, _ = pg.compile_staircase(STAIR, 0.01, "averaged")
    tot, sim = pg.run(_spec(Chemistry(Ru_ohm=ru)), EL, prog, rows, "total", Cdl_F=cdl,
                      numerics=NATIVE)  # fmt: skip
    far = pg.observe(sim, rows, "faradaic")
    e, ref = prog.E_start, []
    for leg in prog.legs:
        e_new = leg.E0 + (e - leg.E0) * math.exp(-(leg.t1 - leg.t0) / (ru * cdl))
        ref.append(cdl * (e_new - e) / (leg.t1 - leg.t0))
        e = e_new
    np.testing.assert_allclose(tot - far, ref, rtol=0, atol=1e-6 * cdl * 0.1)


# ---------------------------------------------------------------------- e. left limits
def test_e_a_point_at_a_leg_end_is_the_left_limit_inside_it():
    """A rest at 0.5 V (Ox only, no current) then a step to −0.5 V: the sample at the rest
    leg's end reads the rest (≈ 0: the bulk entered holds no Red, 1e-8 of Cottrell's end
    value), the step's leg reads Cottrell from its start."""
    chem = Chemistry()
    prog = pg.Programme([(0.0, 0.5, 0.5, 0.0), (0.5, 1.5, -0.5, 0.0)], 0.5)
    t_after = np.linspace(0.51, 1.5, 100)
    rows = [pg.Point(0, 0.25), pg.Point(0, 0.5)] + [pg.Point(1, t) for t in t_after]
    i, sim = pg.run(_spec(chem), EL, prog, rows, "faradaic", numerics=NATIVE)
    D = chem.D_ox_cm2_s * 1e-4
    cottrell = -F * AREA * chem.c_ox_mM * np.sqrt(D / (np.pi * (t_after - 0.5)))
    assert np.max(np.abs(i[:2])) <= 1e-7 * abs(cottrell[-1])
    assert np.max(np.abs(i[2:] / cottrell - 1)) <= 5e-5
    assert list(sim.out_legs) == [0, 0] + [1] * 100


def test_e_output_legs_are_checked():
    """out_legs names a leg per output, in order, containing its time."""
    chem = Chemistry()
    prog = pg.Programme([(0.0, 0.5, 0.5, 0.0), (0.5, 1.0, 0.4, 0.0)], 0.5)
    t = np.array([0.2, 0.5, 0.7])
    for bad in ([0, 1], [0, 1, 0], [0, 0, 0], [0.0, 0.0, 1.0]):
        with pytest.raises(ValueError, match="out_legs|output time"):
            solution.simulate(_spec(chem), EL, prog, t, out_legs=np.array(bad), numerics=NATIVE)
    with pytest.raises(ValueError, match="one instant"):
        pg.sample_times([pg.Point(0, 0.5), pg.Point(1, 0.5)])


# ---------------------------------------------------------------------- f. bins
def test_f_ramp_windows_are_the_interval_averaged_bins():
    """CV/LSV rows: the interval-averaged bin around each output time as a window; on the same
    charges the window mean equals surface._interval_average to round-off."""
    chem = Chemistry(kinetics="butler_volmer", k0_cm_s=1e-3)
    cv = Waveform("CV", 0.4, -0.4, 0.1)
    t = np.linspace(0.0, 16.0, 801)
    prog, rows, x = pg.compile_ramp(cv, t)
    i, sim = pg.run(_spec(chem), EL, prog, rows, "faradaic", t_eval=t, numerics=NATIVE)
    ref = _interval_average(sim.time, lambda tq: sim.charge_at(tq)[0], cv)
    np.testing.assert_allclose(i, ref, rtol=0, atol=1e-12 * np.max(np.abs(ref)))
    np.testing.assert_allclose(x, sim.potential, atol=1e-15)


# ---------------------------------------------------------------------- g. memory
def test_g_the_reader_keeps_the_observation_rows_only():
    """Each leg's dense output keeps q_F, q_B (and E_eff behind R_u with
    C_dl > 0), not the n_y states; the values are those of the full dense output."""
    chem = Chemistry(Ru_ohm=50.0)
    prog, rows, _ = pg.compile_staircase(Waveform("LSV", 0.3, -0.3, 0.1), 0.05, "averaged")
    _, sim = pg.run(_spec(chem), EL, prog, rows, Cdl_F=1e-7, numerics=NATIVE)
    reader = sim.charge_at
    n_y = len(sim.x) * len(sim.profiles) + 3  # c, E_eff, q_F, q_B
    assert len(reader.dense) == len(prog.legs) == 12
    for d in reader.dense:
        assert d.lean
        for piece in d.dense.interpolants:
            assert piece.Q.shape[0] == piece.y_old.shape[0] == 3 < n_y


def test_g_scipy_radau_dense_output_has_what_the_reader_slices():
    """Guard: RadauDenseOutput(t_old, t, y_old, Q) with y = Q·p + y_old (SciPy 1.18)."""
    from scipy.integrate import solve_ivp

    sol = solve_ivp(lambda t, y: -y, (0, 1), [1.0, 2.0], method="Radau", dense_output=True)
    pieces = sol.sol.interpolants
    assert all(isinstance(p, solution.RadauDenseOutput) for p in pieces)
    lean = solution._LeanDense(sol, [1])
    tq = np.linspace(0, 1, 7)
    np.testing.assert_array_equal(lean(tq)[0], sol.sol(tq)[1])


# ---------------------------------------------------------------------- h. Regressions
def test_h_a_full_step_sampled_window_survives_float_boundaries():
    """A sampled window as wide as the step is accepted and starts at the
    leg's own t0 (bit for bit), so `left=True` carries the jump even where t1 − w lands
    an ulp off t0 (0.1 + 0.2 − 0.1 = 0.20000000000000004); 1 ns stays a real distinction."""
    prog, rows, _ = pg.compile_staircase(STAIR, 0.01, "sampled", gamma=1.0, width_s=0.1)
    assert [r.start for r in rows] == [leg.t0 for leg in prog.legs]
    assert [r.end for r in rows] == [leg.t1 for leg in prog.legs]
    odd = pg.Programme([(0.0, 0.1, 0.5, 0.0), (0.1, 0.2, 0.4, 0.0), (0.2, 0.1 + 0.2, 0.3, 0.0)],
                       0.5)  # fmt: skip
    assert odd.legs[2].t1 - 0.1 != odd.legs[2].t0  # the float trap itself
    win = pg.staircase_rows(odd, "sampled", 1.0, 0.1)
    assert win[2].start == 0.2 and win[2].end == 0.1 + 0.2
    short = pg.staircase_rows(odd, "sampled", 1.0, 0.1 - 1e-9)
    assert short[2].start == pytest.approx(0.2 + 1e-9, abs=1e-15) and short[2].start > 0.2
    with pytest.raises(ValueError, match="longer than the step"):
        pg.staircase_rows(odd, "sampled", 1.0, 0.1 + 1e-9)
    # the full-step window carries the jump: equal to the averaged row, at R_u = 0
    cdl = 1e-6
    tot_w, sim = pg.run(_spec(Chemistry()), EL, odd, win, "total", Cdl_F=cdl, numerics=NATIVE)
    avg = pg.staircase_rows(odd, "averaged")
    tot_a, _ = pg.run(_spec(Chemistry()), EL, odd, avg, "total", Cdl_F=cdl, numerics=NATIVE)
    np.testing.assert_allclose(tot_w, tot_a, rtol=1e-12)
    dq = tot_w - pg.observe(sim, win, "faradaic")  # the double layer's part: C_dl·ΔE/Δt
    np.testing.assert_allclose(dq, [0.0, -cdl, -cdl], rtol=1e-10, atol=1e-12 * cdl)


@pytest.mark.parametrize("cdl", [1e-6, 1e-7])
def test_h_a_point_at_a_jump_behind_ru_reads_the_new_legs_charging_current(cdl):
    """Behind R_u, E_eff is continuous at a jump but dE_eff/dt is not. The
    previous leg's end reads its own (relaxed) charging current, ~0; the new leg's start
    reads the Kirchhoff value ΔE/R_u (blank: i_F ≈ 0), and 1 ns later the RC decay of it."""
    ru = 1000.0
    prog = _two_holds()
    spec = _spec(Chemistry(Ru_ohm=ru))
    i_end, _ = pg.run(spec, EL, prog, [pg.Point(0, 0.5)], "total", Cdl_F=cdl, numerics=NATIVE)
    i_start, _ = pg.run(spec, EL, prog, [pg.Point(1, 0.5)], "total", Cdl_F=cdl, numerics=NATIVE)
    i_later, _ = pg.run(spec, EL, prog, [pg.Point(1, 0.5 + 1e-9)], "total", Cdl_F=cdl,
                        numerics=NATIVE)  # fmt: skip
    tau = ru * cdl
    i_tau, _ = pg.run(spec, EL, prog, [pg.Point(1, 0.5 + tau)], "total", Cdl_F=cdl,
                      numerics=NATIVE)  # fmt: skip
    jump = (0.3 - 0.5) / ru
    assert abs(i_end[0]) <= 1e-9 * abs(jump)
    assert i_start[0] == pytest.approx(jump, rel=1e-6)
    assert i_later[0] == pytest.approx(jump * math.exp(-1e-9 / tau), rel=1e-4)
    assert i_tau[0] == pytest.approx(jump * math.exp(-1.0), rel=1e-3)  # the decay itself


def test_h_hair_outputs_after_a_jump_keep_the_legs_own_derivative():
    """Only the exact start of a leg after a jump takes Kirchhoff's law;
    an output a few ulps later, where an R_u·C far below them has relaxed, keeps the leg's
    own forward difference (a blank on two ramps, 0.1 V/s: C_dl·v)."""
    cdl, ru = 1e-6, 1e-10  # R_u·C_dl = 1e-16 s
    prog = pg.Programme([(0.0, 0.5, 0.5, 0.1), (0.5, 1.0, 0.3, 0.1)], 0.5)
    t = 0.5 + 1e-11  # inside the hair (1e6 ulps of 0.5 ≈ 1.1e-10 s), ≫ R_u·C_dl
    rows = [pg.Point(1, t)]
    i, sim = pg.run(_spec(Chemistry(Ru_ohm=ru)), EL, prog, rows, "total", Cdl_F=cdl,
                    numerics=NATIVE)  # fmt: skip
    # the faradaic part is the jump's own Nernstian spike (real); the charging part is C_dl·v
    assert i[0] - pg.observe(sim, rows, "faradaic")[0] == pytest.approx(cdl * 0.1, rel=1e-3)


def test_h_a_window_start_is_snapped_by_less_than_1_ns_at_large_times():
    """At t = 2^20 s eight ulps are 1.9 ns; the snap stays below 1 ns,
    so a window 1 ns shorter than the step does not start at t0, one 1 ns longer is
    refused, and the full step still starts at t0."""
    t0 = 2.0**20
    prog = pg.Programme([(0.0, t0, 0.5, 0.0), (t0, t0 + 1.0, 0.4, 0.0)], 0.5)
    full = pg.staircase_rows(prog, "sampled", 1.0, 1.0)[1]
    assert full.start == t0
    assert pg.staircase_rows(prog, "sampled", 1.0, 1.0 - 1e-9)[1].start > t0
    with pytest.raises(ValueError, match="longer than the step"):
        pg.staircase_rows(prog, "sampled", 1.0, 1.0 + 1e-9)


def test_h_charges_refuse_a_time_outside_its_leg():
    """A charge read names a real leg and a finite time inside it; a window
    in a named leg may not cross its boundary (it used to clip both ends to 0.5 → 0)."""
    prog = _two_holds()
    rows = [pg.Charge(1, 1.0)]
    _, sim = pg.run(_spec(Chemistry()), EL, prog, rows, "total", Cdl_F=1e-6, numerics=NATIVE)
    reader = sim.charge_at
    for t, leg in ((0.6, 0), (0.4, 1), (math.nan, 0), (math.inf, 1), (0.2, 2), (0.2, -1)):
        with pytest.raises(ValueError, match="leg|finite"):
            reader.charges([t], leg)
    with pytest.raises(ValueError, match="leg"):
        reader.charges([0.2], 0.5)
    with pytest.raises(ValueError, match="inside the programme|finite"):
        reader.charges([1.5])
    for bad in (pg.Window(0, 0.6, 0.7), pg.Window(0, 0.4, 0.6), pg.Window(3, 0.1, 0.2),
                pg.Charge(0, 0.7), pg.Charge(5, 0.2)):  # fmt: skip
        with pytest.raises(ValueError, match="leg"):
            pg.observe(sim, [bad])
    # the legal reads are untouched: the end of a leg and the start of the next
    reader.charges([0.5, 0.5], [0, 1])
    reader.charges([1.0 + 2 * np.spacing(1.0)])  # an ulp past the end: the end itself
