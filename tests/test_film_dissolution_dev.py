"""Finite film with loss to solution in deviation form: mixed.DevFilmBlock.

FilmBlock in deviation form: the block contract (check_block), the form rule, the identity
with the plain film when nothing is lost (gate 3e-6 of i_p on every row) and the thin fast
row that the absolute block missed, against a stored rtol 1e-9 reference.
"""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from echemlab import films, mixed, solution, surface
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.mixed import DevFilmBlock, Dissolution, Exchange, FilmBlock, MixedModel
from echemlab.params import Electrode, Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

NF = 96485.33212 / (8.314462618 * 298.15)
AREA_MM2 = 7.0
AREA = AREA_MM2 * 1e-6
EL = Electrode(area_mm2=AREA_MM2)
CV = Waveform("CV", E_start=-0.4, E_vertex=0.4, scan_rate_V_s=0.1)
IDENTITY_GATE = 3e-6  # of i_p, measured ≤ 4.8e-7
J2 = 3e-6  # of i_p at R_u 0 (the films' R_u = 0 gate)
REF = Path(__file__).parent / "fixtures" / "thin_dissolution" / "thin_dissolution_rtol1e-9.npz"

LOSSES = {
    "none": (),
    "release_S1": (Exchange(1, "P", 0.0, 1.0),),
    "release_S0": (Exchange(0, "P", 0.0, 1.0),),
    "dissolution": (Dissolution(0, "P", 1e-2, S0_mM=5e-3),),
}


def _model(w, face="nernst", loss="none", Ru=0.0, k=1, v=0.1):
    """The measurement row: k couples 0.1 V apart, Γ 3e-10 mol cm⁻², τ from w = f·v·τ,
    a face Nernst or of κ = k_s/(f·v), losing P to an inert solution."""
    tau = float(w) / (NF * v)
    ks = math.inf if face == "nernst" else float(face) * NF * v
    cs = tuple(SurfaceCouple(ks_s=ks, E0=0.1 * (j - (k - 1) / 2)) for j in range(k))
    lay = SurfaceModel(couples=cs, Gamma_mol_cm2=3e-10, tau_film_s=tau)
    sol = MechanismSpec("P", (SpeciesSpec("P", 1e-5, 0.0), SpeciesSpec("Q", 1e-5, 1e-9)),
                        (ElectronTransfer("Q", "P", 2.5, 1, None),))  # fmt: skip
    return MixedModel(sol, lay, LOSSES[loss], Ru_ohm=float(Ru))


# ------------------------------------------------------------------ the block
@pytest.mark.parametrize("loss", sorted(LOSSES))
@pytest.mark.parametrize("face", ["nernst", "1e2", "1e6"])
@pytest.mark.parametrize("k", [1, 2])
def test_dev_block_meets_the_contract(loss, face, k):
    """check_block at three potentials, amounts positive (a perturbed film): Jacobian = FD
    ≤ 1e-6 (measured 1e-9), nothing outside the pattern, the current identity ≤ 1e-10,
    current() = evaluate, ∂i/∂E_eff ≥ 0; absolute ∘ from_absolute is the identity."""
    blk = DevFilmBlock(_model(1.0 if face == "1e2" else 1e-2, face, loss, k=k), AREA, CV)
    g = blk.gamma_T
    rng = np.random.default_rng(5)
    for E in (-0.15, 0.05, 0.3):
        y = np.concatenate([g * rng.uniform(0.1, 0.5, blk.n_film), np.zeros(blk.n_ex)])
        z = blk.from_absolute(y, E + 0.01)
        np.testing.assert_allclose(blk.absolute(z), y, rtol=0, atol=1e-12 * g)
        c0 = np.array([rng.uniform(0, 5e-3), 1e-6])
        h_z = np.full(blk.size, 1e-6 * g)
        h_z[blk.ie] = 1e-7  # V
        err = solution.check_block(blk, 0.0, E, c0, z, h_z=h_z)
        assert err["jacobian"] <= 1e-6, (E, err)
        assert err["outside"] <= 1e-9, (E, err)
        assert err["identity"] <= 1e-10, (E, err)
        assert err["current"] <= 1e-12, (E, err)
        assert err["dcur_dE"] <= 1e-12, (E, err)


def test_dev_block_layout_and_content():
    """The start is FilmBlock's (u = 0 at a Nernst start, T = Γ_T0); electrons and amounts
    take (size,) and (size, n) alike; content names S_j, R_e and E_ref."""
    m = _model(1e-2, loss="release_S1", k=2)
    blk, ab = DevFilmBlock(m, AREA, CV), FilmBlock(m, AREA, CV)
    z = blk.initial(CV.E_start, np.zeros(2))
    np.testing.assert_allclose(blk.absolute(z), ab.initial(CV.E_start, np.zeros(2)),
                               rtol=1e-12, atol=1e-25)  # fmt: skip
    np.testing.assert_allclose(z[: blk.cells], blk.gamma_T, rtol=1e-12)
    rng = np.random.default_rng(2)  # distinct physical states, E_ref apart
    ys = [np.concatenate([blk.gamma_T * rng.uniform(0.1, 0.5, blk.n_film), [1e-7]])
          for _ in range(3)]  # fmt: skip
    Z = np.stack([blk.from_absolute(y, e) for y, e in zip(ys, (-0.2, 0.0, 0.3))], axis=1)
    one = np.array([blk.electrons(c) for c in Z.T])
    assert np.all(np.abs(one) > 1e-3 * blk.gamma_T)
    np.testing.assert_allclose(blk.electrons(Z), one, rtol=1e-12, atol=0)
    np.testing.assert_allclose(blk.amounts(Z.T), [blk.amounts(c) for c in Z.T], rtol=1e-12)
    assert set(blk.content(z)) == {"S0", "S1", "S2", "R1", "E_ref"}
    assert blk.content(Z)["S1"].shape == (3,)
    assert len(blk.names) == blk.size == blk.n_film + 1 + blk.n_ex


@pytest.mark.parametrize(
    "face, Ru, Cdl, wave, form",
    [
        ("nernst", 0.0, 0.0, CV, "dev"),
        ("nernst", 200.0, 1e-6, CV, "dev"),  # C_dl > 0: deviation
        ("nernst", 200.0, 0.0, CV, "abs"),  # C_dl 0: the deviation form's cost grows with k
        ("1e4", 200.0, 0.0, CV, "dev"),
        ("0.5", 0.0, 0.0, CV, "abs"),  # below DEVIATION_MIN_KT
        ("nernst", 0.0, 0.0, Waveform("CA", E_start=0.0, E_step=0.3, duration_s=1.0), "abs"),
    ],
)
def test_film_form_rule(face, Ru, Cdl, wave, form):
    """films.form's table with its C_dl clause (once local to mixed, now films.form's)."""
    assert mixed.film_form(_model(1e-2, face, Ru=Ru), wave, Cdl) == form


def _earlier_local_form_rule(model, wave, Cdl_F):
    """The earlier local copy of the rule in mixed, kept verbatim as the reference
    films.form must match."""
    from echemlab.programme import as_programme

    lay, prog = model.surface, as_programme(wave)
    if not all(leg[3] != 0 for leg in prog.legs) or prog.jumps():
        return "abs"
    if model.Ru_ohm > 0 and lay.reversible and Cdl_F == 0:
        return "abs"
    if not lay.reversible:
        f = surface.FARADAY / (surface.GAS_CONSTANT * lay.T_K)
        t_scale = 1.0 / (f * max(abs(leg[3]) for leg in prog.legs))
        if max(c.ks_s for c in lay.couples) * t_scale < films.DEVIATION_MIN_KT:
            return "abs"
    return "dev"


FORM_WAVES = {
    "CV": CV,
    "CV-fast": Waveform("CV", E_start=-0.4, E_vertex=0.4, scan_rate_V_s=10.0),
    "LSV": Waveform("LSV", E_start=-0.4, E_vertex=0.4, scan_rate_V_s=0.05),
    "CA": Waveform("CA", E_start=0.0, E_step=0.3, duration_s=1.0),
}


@pytest.mark.parametrize("kfield", [True, False])
@pytest.mark.parametrize("wave", sorted(FORM_WAVES))
@pytest.mark.parametrize("Cdl", [0.0, 1e-6])
@pytest.mark.parametrize("Ru", [0.0, 200.0])
@pytest.mark.parametrize("face", ["nernst", "1e4", "0.5", "0.02"])
def test_film_form_is_films_form(face, Ru, Cdl, wave, kfield, monkeypatch):
    """mixed.film_form is films.form with the cell's R_u and k_field=True, equal to the
    earlier local rule on the grid, whatever K_FIELD_FILMS says (DevFilmBlock always has k
    fields); with the switch on it equals films.form as make_film_block calls it."""
    monkeypatch.setattr(films, "K_FIELD_FILMS", kfield)
    m, w = _model(1e-2, face, Ru=Ru), FORM_WAVES[wave]
    got = mixed.film_form(m, w, Cdl)
    assert got == _earlier_local_form_rule(m, w, Cdl)
    lay = replace(m.surface, Ru_ohm=m.Ru_ohm)
    assert got == films.form(lay, w, Cdl, k_field=True)
    if kfield:
        assert got == films.form(lay, w, Cdl)
    cls = DevFilmBlock if got == "dev" else FilmBlock
    assert type(mixed.make_film_block(m, AREA, w, Cdl)) is cls


def test_films_form_switch_off_is_the_earlier_rule(monkeypatch):
    """films.form with K_FIELD_FILMS off (k_field None) keeps the earlier rule: absolute for a
    Nernst face behind R_u at any C_dl; k_field=True overrides the switch."""
    monkeypatch.setattr(films, "K_FIELD_FILMS", False)
    lay = replace(_model(1e-2, "nernst").surface, Ru_ohm=200.0)
    assert films.form(lay, CV, 1e-6) == "abs"
    assert films.form(lay, CV, 1e-6, k_field=True) == "dev"
    assert films.form(lay, CV, 0.0, k_field=True) == "abs"


# ------------------------------------------------------------------ the identity
IDENTITY_ROWS = [  # (w, face, R_u, C_dl, k): sweeps the form rule sends to dev
    pytest.param(1e-3, "nernst", 0.0, 0.0, 1, id="thin-nernst-Ru0"),  # measured 4.8e-7
    pytest.param(1e-2, "nernst", 200.0, 1e-6, 1, id="thin-nernst-Ru-Cdl"),  # 6.1e-8
    pytest.param(1.0, "nernst", 200.0, 1e-6, 2, id="nernst-Ru-Cdl-k2"),  # 2.7e-7
    pytest.param(1e-2, "1e4", 200.0, 0.0, 2, id="kinetic-Ru-k2", marks=pytest.mark.slow),
]


@pytest.mark.parametrize("w, face, Ru, Cdl, k", IDENTITY_ROWS)
def test_zero_loss_is_the_plain_film(w, face, Ru, Cdl, k):
    """No exchange: the deviation form is the plain film (films.DeviationFilmBlock) on
    the same grid at rtol 1e-8, max|Δi| ≤ 3e-6 of i_p, R_u 0 and behind R_u,
    Nernst and kinetic. The sampled currents (average=False), so the gate reads the
    solvers, not the averaging."""
    m = _model(w, face, Ru=Ru, k=k)
    t = np.linspace(0, surface.duration(CV), 401)
    num = Numerics(rtol=1e-8)
    a = mixed.simulate(m, EL, CV, t, Cdl_F=Cdl, numerics=num, average=False)
    assert a.metadata["film_form"] == mixed.FILM_FORM_NOTE["dev"]
    lay = replace(m.surface, Ru_ohm=float(Ru))
    blk = films.DeviationFilmBlock(lay, AREA, CV)
    assert np.array_equal(blk.h, FilmBlock(m, AREA, CV).h)
    ref = films.simulate(lay, AREA, CV, t_eval=t, Cdl_F=Cdl, numerics=num, average=False,
                         block=blk).current  # fmt: skip
    assert np.max(np.abs(a.current - ref)) <= IDENTITY_GATE * np.max(np.abs(ref))
    # nothing leaves, so the content stays Γ_T0, to the solver's rtol (2e-9 behind R_u)
    np.testing.assert_allclose(a.gamma.sum(axis=1), m.surface.Gamma_mol_cm2 * 1e4, rtol=1e-8)


def test_thin_fast_dissolution_meets_j2():
    """The row the absolute block missed (a thin fast film at R_u 0 with dissolution,
    3.7e-5 of i_p): w 1e-3, Nernst, against the deviation form at rtol 1e-9 (stored, 201
    times; rtol 1e-10 does not finish in 400 s), ≤ J2 (measured 4.2e-7)."""
    ref = np.load(REF)
    m = _model(1e-3, loss="dissolution")
    a = mixed.simulate(m, EL, CV, ref["t"], numerics=Numerics(rtol=1e-8), average=False)
    assert a.metadata["film_form"] == mixed.FILM_FORM_NOTE["dev"]
    i_p = np.max(np.abs(ref["i"]))
    assert np.max(np.abs(a.current - ref["i"])) <= J2 * i_p
    assert a.released[-1, 0] > 0


def test_dev_run_profiles_and_charge():
    """A run in deviation form gives FilmBlock's outputs: profiles × widths = gamma, the
    content falls by what was released, and the averaged current is the charge per bin."""
    m = _model(1e-2, loss="release_S1", k=2)
    w = replace(CV, E_vertex=0.6, n_cycles=2)
    t = np.linspace(0, surface.duration(w), 201)
    r = mixed.simulate(m, EL, w, t)
    assert r.metadata["film_form"] == mixed.FILM_FORM_NOTE["dev"]
    np.testing.assert_allclose(np.einsum("tcs,c->ts", r.film_profiles, r.film_widths),
                               r.gamma, rtol=1e-12)  # fmt: skip
    g = m.surface.Gamma_mol_cm2 * 1e4
    lost = g - r.gamma.sum(axis=1)
    np.testing.assert_allclose(lost, r.released[:, 0], rtol=0, atol=1e-7 * g)
    assert r.released[-1, 0] > 1e-3 * g
    # the averaged current × bin is the electrode's charge F·A·Δ(Σ L_j·(content_j +
    # released_j)) at the bin edges (test_8 of test_film_dissolution), to 1e-5
    mid = 0.5 * (t[1:] + t[:-1])
    edges = np.concatenate([t[:1], mid, t[-1:]])
    b = mixed.simulate(m, EL, w, np.union1d(t, mid))
    at = np.isin(b.time, edges)
    lv = surface._cumulative_n(m.surface)
    held = b.gamma[at] @ lv + b.released[at, 0] * lv[1]
    q = 96485.33212 * AREA * (held - held[0])
    passed = np.concatenate([[0.0], np.cumsum(r.current * np.diff(edges))])
    assert np.max(np.abs(passed - q)) < 1e-5 * np.max(np.abs(q))
