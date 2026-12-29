"""The leg-end vertex rule of solution.simulate's sampled current.

Validation logic. An output exactly on a vertex belongs to the leg that starts there.
Where E is continuous the
sampled current there is the backward difference of the previous leg's dense output (the
left limit); after a jump of E it is the forward difference on the new leg. Checked here:

a. every class at a continuous CV vertex near E⁰ (t = 10 s of 0 → 0.5 V, 2 cycles): the
   sampled current equals the left limit `out_legs` reads inside the previous leg
   (programme.Point's rule) to 1e-8 of max|i|; at R_u = 0 a surface block's current also
   equals the electrode-side flux of the same states (the closed form of the block's
   current, `blk.current`) to 1e-6 (layers, absolute and deviation, k·t 1 and 1e4) and the
   dissolved couple's equals its value extrapolated from 1 and 2 µs before the vertex;
b. after a jump of E (staircase step start) the forward difference is kept: the current
   reads the jump's spike, ≫ the previous step's left limit, and an output a few ulps past
   the step reads the same value;
c. outputs off the vertices, programme samples (staircase of 40 steps, γ 1 and 0.5; CA)
   and averaged ramps (films, layers, mixed) are bit-identical with the rule switched off
   (every vertex treated as a jump, `solution.JUMP_V` < 0);
d. after an exact hold the hold's exact derivative (the flux of the state); after a leg
   too short for DC0_STEP the round-off floor of the width, behind R_u with C_dl.
The film case (once an xfail) is test_film_blocks' test_sampled_current_at_a_leg_end.
"""

import math

import numpy as np
import pytest

from echemlab import films, layers, mixed, solution
from echemlab import programme as pg
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Electrode, Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

AREA = 1e-6  # m², 1 mm²
EL = Electrode(area_mm2=1.0)
V = 0.1  # V/s
F_RT = FARADAY / (GAS_CONSTANT * 298.15)
WAVE = Waveform("CV", 0.0, 0.5, V, n_cycles=2)  # vertex at t = 10 s, E = E⁰ = 0
T_VERTEX = np.array([9.0, 10.0, 11.0])
LEFT = np.array([1, 1, 2])  # t = 10 read inside leg 1, which ends there (left limit)


def _layer(kt, ru=0.0):
    """A one-couple surface layer with k_s·t_scale = kt (t_scale = 1/(f·v))."""
    couple = SurfaceCouple(ks_s=kt * F_RT * V)
    return SurfaceModel(couples=(couple,), Gamma_mol_cm2=1e-9, Ru_ohm=ru)


def _film():
    """A thick Nernst film, w = 25 (τ_film = 25 t_scale)."""
    couple = SurfaceCouple(ks_s=math.inf)
    return SurfaceModel(couples=(couple,), Gamma_mol_cm2=1e-9, tau_film_s=25.0 / (F_RT * V))


def _dissolved(ru=0.0):
    """A reversible dissolved couple, Red at 1 mM, E⁰ = 0."""
    species = (SpeciesSpec("Ox", 1e-9, 0.0), SpeciesSpec("Red", 1e-9, 1.0))
    return MechanismSpec("E", species, (ElectronTransfer("Ox", "Red", 0.0, 1),), Ru_ohm=ru)


@pytest.mark.parametrize("cls", [layers.SurfaceLayerBlock, layers.DeviationLayerBlock])
@pytest.mark.parametrize("kt", [1.0, 1e4])
def test_layer_vertex_current_is_the_left_limit_and_the_flux(cls, kt):
    """A layer block at the vertex: the left limit, and the flux of the same states."""
    blk = cls(_layer(kt), AREA, WAVE)
    spec = MechanismSpec("layer", (), ())
    got = solution.simulate(spec, EL, WAVE, t_eval=T_VERTEX, boundary=blk)
    left = solution.simulate(spec, EL, WAVE, t_eval=T_VERTEX, boundary=blk, out_legs=LEFT)
    scale = np.max(np.abs(left.current_boundary))
    assert abs(got.current_boundary[1] - left.current_boundary[1]) < 1e-8 * scale
    flux = AREA * blk.current(10.0, 0.0, np.zeros(0), got.boundary_states[1])[0]
    # the forward difference read 4.2e-6 (k·t 1) and 3.8e-2 (k·t 1e4) of this off
    assert abs(got.current_boundary[1] - flux) < 1e-6 * scale


@pytest.mark.parametrize("ru, cdl", [(0.0, 0.0), (500.0, 1e-7)])
def test_dissolved_vertex_current_is_the_left_limit(ru, cdl):
    """The dissolved-species term follows the same rule (the forward difference read the
    half cell's storage jump vol0·c_N′·Δv, 7.3e-3 of i_p at R_u = 0); behind R_u the
    charging term's dE_eff/dt too."""
    spec = _dissolved(ru)
    got = solution.simulate(spec, EL, WAVE, t_eval=T_VERTEX, Cdl_F=cdl)
    left = solution.simulate(spec, EL, WAVE, t_eval=T_VERTEX, Cdl_F=cdl, out_legs=LEFT)
    scale = np.max(np.abs(left.current))
    assert abs(got.current[1] - left.current[1]) < 1e-8 * scale
    if ru == 0.0:
        # continuous from the left: extrapolated linearly from 1 and 2 µs before the vertex
        t_before = np.array([9.0, 10.0 - 2e-6, 10.0 - 1e-6])
        before = solution.simulate(spec, EL, WAVE, t_eval=t_before).current
        assert abs(got.current[1] - (2 * before[2] - before[1])) < 1e-7 * scale


def test_a_jump_keeps_the_forward_difference():
    """At a step of a staircase E jumps: the output at the step's start reads the jump's
    spike on the new leg, not the previous step's left limit."""
    prog, _, _ = pg.compile_staircase(Waveform("CV", -0.1, 0.1, V), 0.005)
    k = len(prog.legs) // 4  # a step near E⁰ on the forward sweep
    t0 = prog.legs[k].t0
    hair = t0 + 4 * np.spacing(t0)
    t = np.array([0.5 * (prog.legs[k - 1].t0 + t0), t0, hair])
    spec = _dissolved()
    got = solution.simulate(spec, EL, prog, t_eval=t)
    left = solution.simulate(spec, EL, prog, t_eval=t, out_legs=np.array([k - 1, k - 1, k]))
    assert abs(got.current[1]) > 10 * abs(left.current[1])
    # a few ulps past the step is the step itself (same difference; the state moves by ulps)
    assert got.current[2] == pytest.approx(got.current[1], rel=1e-6)


def _without_rule(monkeypatch):
    """Every vertex taken as a jump: the forward difference everywhere (the rule off)."""
    monkeypatch.setattr(solution, "JUMP_V", -1.0)


@pytest.mark.slow  # programmes with and without the rule
def test_off_vertex_and_programme_samples_unchanged(monkeypatch):
    """Outputs inside legs and programme samples (left limits inside their leg) do not
    read the rule: bit-identical with it off. The dissolved CV's reversible couple is a
    Nernst row, and the rule off (JUMP_V < 0) also projects node 0 at its
    vertex, a move of round-off size: equal to 1e-11 there (2.6e-13 measured)."""
    layer, film = _layer(100.0), _film()
    prog, _, _ = pg.compile_staircase(Waveform("CV", -0.1, 0.1, V), 0.01)  # 40 steps
    ca = pg.as_programme(Waveform("CA", E_start=-0.3, E_step=0.1, duration_s=2.0))
    spec = MechanismSpec("block", (), ())
    t_cv = np.array([2.5, 7.5, 12.5, 17.5])  # inside the legs (vertices at 5 s steps)

    def runs():
        """The sampled currents of every case."""
        out = []
        for gamma in (1.0, 0.5):
            rows = pg.staircase_rows(prog, "sampled", gamma)
            tt, kk = np.array([r.t for r in rows]), np.array([r.leg for r in rows])
            for blk in (layers.SurfaceLayerBlock(layer, AREA, prog),
                        films.make_film_block(film, AREA, prog)):  # fmt: skip
                sim = solution.simulate(spec, EL, prog, t_eval=tt, boundary=blk, out_legs=kk)
                out.append(sim.current)
            out.append(solution.simulate(_dissolved(), EL, prog, t_eval=tt, out_legs=kk).current)
        tc = np.array([1e-4, 1e-2, 0.5, 1.0, 2.0])
        blk = films.make_film_block(film, AREA, ca)
        out.append(solution.simulate(spec, EL, ca, t_eval=tc, boundary=blk).current)
        out.append(solution.simulate(_dissolved(), EL, ca, t_eval=tc).current)
        out.append(solution.simulate(_dissolved(), EL, WAVE, t_eval=t_cv).current)
        return out

    new = runs()
    _without_rule(monkeypatch)
    for k, (a, b) in enumerate(zip(new, runs())):
        if k < len(new) - 1:
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, rtol=1e-11, atol=0)


def test_averaged_ramps_unchanged(monkeypatch):
    """Averaged ramps read the states at the bin edges, not the sampled difference:
    bit-identical with the rule off, vertex outputs included. The mixed model's dissolved
    reversible couple is a Nernst row, and the rule off (JUMP_V < 0) also
    projects node 0 at each vertex, a move of round-off size: equal to 1e-11 there.

    That move has an absolute floor too, 1e-12·max|i|: on Windows x86
    with OpenBLAS the vertex point (t = 10 s, -1.8e-8 A) moved 2.95e-19 A, 1.6e-11 relative
    but 3e-13 of the curve's peak; on macOS (Accelerate) it stays inside 1e-11."""
    film = _film()
    t = np.linspace(0.0, 20.0, 81)  # vertices at 5 s steps, t = 10 among them
    mix = mixed.MixedModel(solution=_dissolved(), surface=_layer(100.0))

    def runs():
        """The averaged currents of every case."""
        out = [films.simulate(film, AREA, WAVE, t_eval=t).current]
        sim = layers.simulate(_layer(100.0), AREA, WAVE, t_eval=t, Cdl_F=0.0)
        out.append(sim.current)
        out.append(mixed.simulate(mix, EL, WAVE, t_eval=t).current)
        return out

    new = runs()
    _without_rule(monkeypatch)
    for k, (a, b) in enumerate(zip(new, runs())):
        if k < 2:
            np.testing.assert_array_equal(a, b)
        else:
            floor = 1e-12 * np.max(np.abs(b))  # round-off floor at the curve's peak
            np.testing.assert_allclose(a, b, rtol=1e-11, atol=floor)


def test_vertex_after_an_exact_hold_reads_its_exact_derivative():
    """Two continuous holds (1 µs, then 1 s; exact propagation): at
    their junction the backward difference of two propagated states read 2.8 % off; the
    hold's exact derivative at its end is the flux of the state there."""
    prog = pg.Programme(legs=((0.0, 1e-6, 0.02, 0.0), (1e-6, 1.0, 0.02, 0.0)), E_start=0.0)
    blk = layers.SurfaceLayerBlock(_layer(1.0 / (F_RT * V)), AREA, prog)  # k_s 1 s⁻¹
    spec = MechanismSpec("layer", (), ())
    t = np.array([1e-6, 0.5])
    got = solution.simulate(spec, EL, prog, t_eval=t, boundary=blk)
    assert got.metadata.get("exact_holds")  # the path under test
    flux = AREA * blk.current(1e-6, 0.02, np.zeros(0), got.boundary_states[0])[0]
    assert got.current_boundary[0] == pytest.approx(flux, rel=1e-6)
    left = solution.simulate(spec, EL, prog, t_eval=t, boundary=blk, out_legs=np.array([0, 1]))
    assert got.current_boundary[0] == pytest.approx(left.current_boundary[0], rel=1e-9)


def test_vertex_after_a_leg_shorter_than_round_off_scale():
    """A 1e-9 s leg at t = 1 s left DC0_STEP of it below the
    spacing of floats (the vertex current read exactly 0); the width is now at least 1e6
    ulps of t0 and the one represented divides. Behind R_u with C_dl (the ode branch):
    equal to the same vertex reached by one long leg."""
    model = _layer(1e4, ru=1000.0)
    spec = MechanismSpec("layer", (), (), Ru_ohm=1000.0)
    tv = 1.0 + 1e-9
    split = pg.Programme(legs=((0.0, 1.0, -0.05, V), (1.0, tv, 0.05, V),
                               (tv, 2.0, 0.05 + V * 1e-9, -V)), E_start=-0.05)  # fmt: skip
    whole = pg.Programme(legs=((0.0, tv, -0.05, V), (tv, 2.0, 0.05 + V * 1e-9, -V)),
                         E_start=-0.05)  # fmt: skip
    t = np.array([0.5, tv, 1.5])
    cur = [solution.simulate(spec, EL, p, t_eval=t, Cdl_F=1e-7,
                             boundary=layers.make_block(model, AREA, p, 1e-7)).current
           for p in (split, whole)]  # fmt: skip
    assert cur[0][1] != 0.0
    assert cur[0][1] == pytest.approx(cur[1][1], rel=1e-4)
