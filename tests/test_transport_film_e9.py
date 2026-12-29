"""The D(θ) film closed forms through the core blocks.

The closed-form tests of test_film_transport that reach the old D(θ) paths through
surface.simulate or surface._transport_film (thin-film closed form, τ → 0 layer, mirror
symmetry, the scratch-table branch asymmetry, the fast kinetic face, Laviron's thin layer,
charge conservation, r → 1 against the single-τ film), re-run unchanged with
surface._transport_film and surface._ohmic_transport_film pointed at
transport_films.simulate (written while routing was off, so the old entry points are
patched and surface.ROUTE_TRANSPORT_FILMS_TO_CORE is pinned off to reach them;
test_film_transport now runs the same closed forms routed). Each test must run a D(θ)
block. The r → 1 tests are re-done here on one grid: test_film_transport pins r = 1 on its
old path and grid, while the block runs on films.film_grid. The potential-step tests (late
decay with τ(θ_final), the small step at τ(½), the Boltzmann similarity solution), which call the
old _TransportFilm class directly, have block versions below on a Programme step.
"""

import math

import numpy as np
import pytest

# test_charge_is_conserved's first half (the operator identity) still runs on the old
# surface._TransportFilm, not a block; only its cycle runs through
# the block wrappers. The blocks' identity is check_block's electrons identity
# (test_transport_film_blocks.py, b), on both forms and every face.
from test_film_transport import (  # noqa: F401
    _similarity_flux,
    test_branch_asymmetry_sign_and_scratch_magnitudes,
    test_charge_is_conserved,
    test_fast_boundary_is_the_nernstian_d_theta_film,
    test_mirror_symmetry,
    test_tau_to_zero_is_the_nernstian_layer_for_any_ratio,
    test_thin_film_closed_form,
    test_thin_kinetic_film_is_the_laviron_layer_for_any_ratio,
)

from echemlab import films, surface
from echemlab import transport_films as tf
from echemlab.params import Numerics, Waveform
from echemlab.programme import Programme
from echemlab.surface import FARADAY, GAS_CONSTANT, MOL_CM2_TO_MOL_M2, SurfaceCouple, SurfaceModel

f = FARADAY / (GAS_CONSTANT * 298.15)
AREA = 1e-6
GAMMA = 1e-9
V = 0.1
WAVE = Waveform("CV", -0.6, 0.6, V)


def _per_fg(model, area):
    """F·A·Γ (C per unit fraction): the old paths return the current per this."""
    return FARADAY * area * model.Gamma_mol_cm2 * MOL_CM2_TO_MOL_M2


@pytest.fixture(autouse=True)
def _d_theta_on_blocks(monkeypatch):
    """surface's D(θ) paths 6b and 10 run transport_films.simulate; the test must reach it."""
    calls = []
    run = tf.simulate

    def counted(*a, **k):
        """transport_films.simulate, counted."""
        calls.append(1)
        return run(*a, **k)

    monkeypatch.setattr(tf, "simulate", counted)

    def path_6b(model, wave, t, average=True):
        """surface._transport_film's signature on the block (per-FΓ current at t)."""
        ts, back = np.unique(t, return_inverse=True)
        res = tf.simulate(model, AREA, wave, t_eval=ts, average=average)
        return res.current[back.ravel()] / _per_fg(model, AREA)

    def path_10(model, wave, t, r, c, average=True, ladder=None):
        """surface._ohmic_transport_film's: r = R_u·FAΓ and c = C_dl/FAΓ give the area."""
        assert ladder is None, "E9 has no CPE (a CPE behind R_u is routed here)"
        area = r / (model.Ru_ohm * _per_fg(model, 1.0))
        ts, back = np.unique(t, return_inverse=True)
        res = tf.simulate(model, area, wave, t_eval=ts, Cdl_F=c * _per_fg(model, area),
                          average=average)  # fmt: skip
        return res.current[back.ravel()] / _per_fg(model, area)

    monkeypatch.setattr(surface, "_transport_film", path_6b)
    monkeypatch.setattr(surface, "_ohmic_transport_film", path_10)
    # the old entry points stay the way in; the same closed forms also pass through
    # surface.simulate's routing in test_film_transport
    monkeypatch.setattr(surface, "ROUTE_TRANSPORT_FILMS_TO_CORE", False)
    yield
    assert calls, "the test never ran a D(θ) block"


def _film(w, r=1.0, ks=math.inf, v=V, **kw):
    """One-couple film at w = nfvτ(½), τ ratio r, boundary k_s (inf: Nernstian)."""
    return SurfaceModel(couples=(SurfaceCouple(ks_s=ks, **kw),), Gamma_mol_cm2=GAMMA,
                        tau_film_s=w / (f * v), tau_ratio=r)  # fmt: skip


# ------------------------------------------------------------------ r → 1, one grid
@pytest.mark.parametrize(
    "w, ks, lam", [(0.25, math.inf, None), (25.0, math.inf, None), (1.0, 30.0, None),
                   (25.0, 30.0, None), (1.0, 30.0, 0.5)],
)  # fmt: skip
def test_ratio_near_one_is_the_single_tau_film_block(w, ks, lam):
    """r = 1 + 1e-9 through the D(θ) block = the r = 1 film block (films.FilmLawBlock /
    DeviationFilmBlock, same grid, same form rule), Nernst, Butler–Volmer and Marcus:
    1e-6 of i_p (test_film_transport's 1e-4 was the two old grids' gap)."""
    a = films.simulate(_film(w, ks=ks, lambda_eV=lam), AREA, WAVE)
    b = tf.simulate(_film(w, 1 + 1e-9, ks, lambda_eV=lam), AREA, WAVE, t_eval=a.time)
    ip = np.abs(a.current).max()
    assert np.abs(a.current - b.current).max() < 1e-6 * ip


@pytest.mark.parametrize("ks", [math.inf, 30.0], ids=["nernst", "bv"])
def test_ratio_near_one_behind_ru_is_the_single_tau_film_block(ks):
    """The same behind R_u (500 Ω, C_dl 1 µF, Γ 1e-8): 1e-5 of i_p (the gate behind R_u)."""
    base = SurfaceModel(couples=(SurfaceCouple(ks_s=ks),), Gamma_mol_cm2=1e-8,
                        tau_film_s=1.0 / (f * V), Ru_ohm=500.0)  # fmt: skip
    a = films.simulate(base, AREA, WAVE, Cdl_F=1e-6)
    b = tf.simulate(SurfaceModel(couples=base.couples, Gamma_mol_cm2=1e-8,
                                 tau_film_s=base.tau_film_s, Ru_ohm=500.0,
                                 tau_ratio=1 + 1e-9), AREA, WAVE, t_eval=a.time,
                    Cdl_F=1e-6)  # fmt: skip
    ip = np.abs(a.current).max()
    assert np.abs(a.current - b.current).max() < 1e-5 * ip


# ------------------------------------------------------------------ potential steps
def _step(r, E_from, E_to, t_end, t, dev=False):
    """Sampled current per FΓ of a Nernst D(θ) film with τ(½) = 1 s stepped from E_from to
    E_to at t = 0 and held (E0′ = 0), on the block `form` picks for a programme (absolute)
    or, with `dev`, the deviation block at the core's rtol floor (1e-10)."""
    model = SurfaceModel(couples=(SurfaceCouple(),), Gamma_mol_cm2=GAMMA, tau_film_s=1.0,
                         tau_ratio=r)  # fmt: skip
    prog = Programme(legs=((0.0, t_end, E_to, 0.0),), E_start=E_from)
    assert tf.form(model, prog) == "abs"
    block, numerics = None, None
    if dev:
        block = tf.DeviationTransportFilmBlock(model, AREA, prog)
        numerics = Numerics(rtol=1e-10)
    res = tf.simulate(model, AREA, prog, t_eval=np.concatenate([[0.0], t]), block=block,
                      numerics=numerics)  # fmt: skip
    return res.current[1:] / _per_fg(model, AREA)


@pytest.mark.parametrize("r", [10.0, 0.1])
@pytest.mark.parametrize("E_to", [0.3, -0.3])
def test_block_late_step_decays_with_the_final_state_tau(r, E_to):
    """Large step, late time: d ln i/dt = −π²/(4τ(θ_final)) (test_film_transport's test 4 on
    the block, 1e-3), read at 5–6 τ(θ_final), where the profile's distance from θ_final is
    ~1e-6: the deviation block, whose rtol falls on that distance (the absolute block's
    rtol on θ ~ 1 is 1e-8, the size of the signal at the old test's 8–10 τ: 5 % off)."""
    tau_f = r ** (float(surface.expit(f * E_to)) - 0.5)
    t = np.array([5.0, 6.0]) * tau_f
    i = _step(r, -E_to, E_to, 7 * tau_f, t, dev=True)
    slope = math.log(abs(i[1] / i[0])) / (t[1] - t[0])
    assert slope == pytest.approx(-(math.pi**2) / (4 * tau_f), rel=1e-3)


def test_block_small_step_is_the_single_tau_film_at_half_oxidation():
    """δE = 1 mV and 0.5 mV around E0′: the D(θ) block at r 10 against r = 1 + 1e-12 (≤ 1e-3
    of the peak), the difference first order in δθ (halves with δE)."""
    t = np.linspace(0.01, 2.0, 60)
    devs = []
    for dE in (1e-3, 5e-4):
        a = _step(10.0, -dE / 2, dE / 2, 2.0, t)
        b = _step(1 + 1e-12, -dE / 2, dE / 2, 2.0, t)
        devs.append(np.abs(a - b).max() / np.abs(b).max())
    assert devs[1] < 1e-3
    assert devs[0] / devs[1] == pytest.approx(2.0, rel=0.05)


@pytest.mark.parametrize("r, E_to", [(10.0, 0.5), (0.1, 0.5), (10.0, -0.5)])
def test_block_large_step_follows_the_boltzmann_similarity_solution(r, E_to):
    """Semi-infinite times: i·√t equals the similarity ODE's flux (Boltzmann; 1e-3)."""
    thf = float(surface.expit(f * E_to))
    t = np.array([3e-4, 1e-3, 2e-3])
    i = _step(r, -E_to, E_to, 3e-3, t)
    ref = _similarity_flux(r, thf) if E_to > 0 else -_similarity_flux(1 / r, 1 - thf)
    np.testing.assert_allclose(i * np.sqrt(t), ref, rtol=1e-3)
