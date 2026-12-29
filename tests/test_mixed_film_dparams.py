"""`dparams` of a mixed model's film with loss to solution (FilmBlock, DevFilmBlock).

What is checked: both forms answer the film's keys (E⁰, k_s and α of a kinetic face, Γ_T0,
τ) and the exchanges' outer-face laws (k_des; k_dis, S₀ or Ksp) with rows equal to central
differences of the block rebuilt at p ± δ (its own `rebuild`, the grid frozen), on a
Nernst and a kinetic face, at states where a dissolution runs and where it is switched off;
a subclass owns none and gets no rebuild; the rebuild keeps the grid; `outer` is unchanged
by its split into `_face`; and, slow, whole runs: mixed.simulate's columns against
Richardson central differences of runs at rtol 1e-10 on the block's grid, ≤ 1e-4 of each
column's maximum, with the current bit for bit the plain run's; behind R_u both forms
own their keys, the absolute one held to 3e-3.
"""

from dataclasses import replace

import numpy as np
import pytest
from test_film_dissolution import EL, _chain, _inert, _one
from test_film_mixed_dparams import _richardson, _rows_vs_rebuilt

from echemlab import layers, mixed, solution
from echemlab.mixed import Dissolution, Exchange, MixedModel
from echemlab.params import Numerics, Waveform

W = Waveform("CV", E_start=-0.1, E_vertex=0.85, scan_rate_V_s=0.1)
AREA = EL.area_m2
STRICT = Numerics(rtol=1e-10)
REL = Exchange(2, "P", 0.0, 2.0)  # S2 released at 2 s⁻¹
DIS = Dissolution(0, "P", 1e-3, S0_mM=1.0)  # S0 dissolving, S₀ 1 mM
REL_1 = Exchange(1, "P", 0.0, 2.0)  # a one-couple film's S1 released
KSP = Dissolution(1, "P", 1e-3, kind="ksp", Ksp=1e-6, counter_mM=1.0)  # S₀ = 1 mM

MODELS = {
    "Nernst chain": MixedModel(_inert(), _chain(0.5), (REL, DIS)),
    "kinetic chain": MixedModel(_inert(), _chain(0.5, ks=3.0), (REL, DIS)),
    "kinetic Ksp": MixedModel(_inert(), _one(0.2, ks=1.0, E0=0.3), (KSP,)),
}


def _keys(m):
    """The film's and exchanges' keys of a mixed model (no sol.*, no R_u)."""
    return [k for k in m.param_keys() if not k.startswith("sol.") and k != "S.Ru_ohm"]


def _state(blk, E, rng):
    """Amounts moved off the uniform start (every state present, an emptied one too), in
    the block's form (deviation: e_r near E, so u ≠ 0)."""
    y = np.asarray(mixed.FilmBlock.initial(blk, -0.1, np.zeros(2)), float).copy()
    n = blk.n_film
    y[:n] = y[:n] * (1 + 0.1 * rng.uniform(-1, 1, n)) + 0.05 * blk.gamma_T * rng.uniform(0, 1, n)
    if isinstance(blk, mixed.DevFilmBlock):
        return blk.from_absolute(y, E - 0.01)
    return y


def _check_rows(blk, keys, E, c0, z, tol=1e-5):
    """Every key `_sens_want` owns, zero rows included: a row whose rebuilt-block
    difference is nonzero within `tol` of it (_rows_vs_rebuilt), a zero difference with
    each entry of the row within that difference's own round-off. Returns the owned
    keys whose rows are nonzero."""
    want = blk._sens_want(keys)
    pt = solution.ParamTerms(tuple(keys), blk.size, len(blk.pattern.species))
    assert blk.dparams(2.0, E, c0, z, pt)
    rows = {keys[q]: np.concatenate([pt.dz[q], pt.flux[q], [pt.current[q]]]) for q in want}
    for q, key in enumerate(keys):
        if q not in want:  # not owned: left as the core gave it (zero here)
            assert not (np.any(pt.dz[q]) or np.any(pt.flux[q]) or pt.current[q]), key
    rb, h = blk.rebuild(), 1e-5
    nonzero = []
    for key, row in rows.items():
        v = rb.value(key)
        step = h if key.endswith(".E0") else 1e-4 * abs(v)
        ends = []
        for x in (v + step, v - step):
            o = solution.BoundaryTerms(blk.pattern, blk.size)
            rb(key, x).evaluate(2.0, E, c0, z, o, False)
            ends.append(np.concatenate([o.dz, o.flux, [o.current]]))
        if np.array_equal(ends[0], ends[1]):  # 0 to the difference's own round-off
            noise = 4 * np.finfo(float).eps * np.abs(ends[0]) / step
            assert np.all(np.abs(row) <= noise + 1e-300), key
        else:
            nonzero.append(key)
    if nonzero:
        errs = _rows_vs_rebuilt(blk, nonzero, 2.0, E, c0, z)
        assert max(errs.values()) <= tol, errs
    return nonzero


@pytest.mark.parametrize("cls", (mixed.FilmBlock, mixed.DevFilmBlock), ids=lambda c: c.__name__)
@pytest.mark.parametrize("name", sorted(MODELS))
@pytest.mark.parametrize("c_P", (1e-3, 3.0), ids=("dissolving", "saturated"))
def test_film_rows_are_the_rebuilt_blocks_differences(cls, name, c_P):
    """Every film and exchange key, both forms, zero rows included (_check_rows): rows
    within 1e-5 of the rebuilt blocks' central differences (measured ≤ 3e-7). With c(0)
    of P above S₀ the dissolution is off: its keys' rows are 0, and so are the
    differences; the release keeps its row."""
    m = MODELS[name]
    blk = cls(m, AREA, W)
    keys = _keys(m)
    rng = np.random.default_rng(7)
    c0 = np.array([c_P, 1e-6])
    for E in (0.1, 0.4, 0.6):
        z = _state(blk, E, rng)
        nonzero = _check_rows(blk, keys, E, c0, z)
        assert {"ads.S.tau_film", "ads.ET1.E0"} <= set(nonzero), nonzero
        dis = [k for k in keys if k.startswith("X") and isinstance(
            m.exchanges[int(k[1:].split(".")[0]) - 1], Dissolution)]  # fmt: skip
        rel = [k for k in keys if k.startswith("X") and k not in dis]
        assert set(rel) <= set(nonzero), nonzero
        if c_P > 1.0:  # the dissolution switched off
            assert not set(dis) & set(nonzero), nonzero
        elif name != "kinetic Ksp" or E > 0.3:  # S1 below c/S₀ at low E: off there too
            assert set(dis) <= set(nonzero), (E, nonzero)


@pytest.mark.parametrize("cls", (mixed.FilmBlock, mixed.DevFilmBlock), ids=lambda c: c.__name__)
def test_alpha_is_zero_above_the_exponent_cap(cls):
    """Past EXP_CAP the face's prefactor is fixed and both exponents less their top do not
    read α: α's row is 0, as the rebuilt blocks' difference. k_s·τ 5e-27 keeps the capped
    factor (k_s·τ·e⁶⁰ ≈ 0.6) below the face's g0, so a nonzero direction would show."""
    m = MixedModel(_inert(), _one(0.5, ks=1e-26, E0=0.0), (REL_1,))
    blk = cls(m, AREA, W)
    E = 4.0
    arg = blk.kin.nf[0] * (E - blk.kin.e0s[0])
    assert np.max(blk.kin.exps[0](np.atleast_1d(arg))) > blk.kin.cap[0]  # the cap is on
    assert blk.kin.factors(E)[0].max() < 0.1 * blk.g0  # not saturated
    z = _state(blk, E, np.random.default_rng(9))
    nonzero = _check_rows(blk, _keys(m), E, np.array([1e-3, 1e-6]), z)
    assert "ads.ET1.alpha" not in nonzero and "ads.ET1.E0" not in nonzero  # capped
    assert "ads.ET1.ks" in nonzero  # the capped prefactor is k_s·τ·e⁶⁰


def test_owned_keys_are_layer_owns_key():
    """FilmBlock._sens_want (both forms) is mixed.layer_owns_key on a film: E⁰ always,
    k_s and α on a kinetic face, Γ, τ and the exchanges' own laws; not the solution's."""
    for m in MODELS.values():
        keys = m.param_keys()
        for cls in (mixed.FilmBlock, mixed.DevFilmBlock):
            want = cls(m, AREA, W)._sens_want(keys)
            assert {keys[q] for q in want} == {k for k in keys if mixed.layer_owns_key(m, k)}
    nernst = MODELS["Nernst chain"]
    assert not mixed.layer_owns_key(nernst, "ads.ET1.ks")
    assert not mixed.layer_owns_key(nernst, "X1.k_ads")  # validate refuses uptake
    assert mixed.layer_owns_key(MODELS["kinetic chain"], "ads.ET2.alpha")


def test_a_film_behind_ru_owns_its_keys():
    """Behind R_u both forms answer the film's keys and layer_owns_key names them, the same
    set as without R_u (the absolute form is held to 3e-3 there)."""
    for name in ("Nernst chain", "kinetic chain"):
        m = replace(MODELS[name], Ru_ohm=300.0)
        keys = m.param_keys()
        owned = {k for k in keys if mixed.layer_owns_key(m, k)}
        assert owned == {k for k in keys if mixed.layer_owns_key(MODELS[name], k)}
        assert "ads.S.tau_film" in owned and "S.Ru_ohm" not in owned
        for cls in (mixed.FilmBlock, mixed.DevFilmBlock):
            blk = cls(m, AREA, W)
            assert {keys[q] for q in blk._sens_want(keys)} == owned
            pt = solution.ParamTerms(tuple(_keys(m)), blk.size, len(blk.pattern.species))
            assert blk.dparams(1.0, 0.2, np.zeros(2), blk.initial(-0.1, np.zeros(2)), pt)


def test_a_subclass_owns_no_key_and_gets_no_rebuild():
    """Another subclass may hold other states: dparams False, no sens_block for it."""

    class Other(mixed.FilmBlock):
        """A caller's subclass."""

    m = MODELS["kinetic chain"]
    blk = Other(m, AREA, W)
    pt = solution.ParamTerms(("ads.ET1.E0",), blk.size, len(blk.pattern.species))
    z = blk.initial(-0.1, np.zeros(2))
    assert not blk.dparams(1.0, 0.0, np.zeros(2), z, pt)
    assert "sens_block" not in layers.sens_kwargs(blk, ("ads.ET1.E0",))
    for cls in (mixed.FilmBlock, mixed.DevFilmBlock):
        assert "sens_block" in layers.sens_kwargs(cls(m, AREA, W), ("ads.ET1.E0",))


@pytest.mark.parametrize("cls", (mixed.FilmBlock, mixed.DevFilmBlock), ids=lambda c: c.__name__)
def test_the_rebuild_keeps_the_grid(cls):
    """τ moves w_max and so film_grid's cells; the rebuild keeps the block's grid (and its
    kinetic face's), the class, and starts where the block does at the same value."""
    m = MODELS["kinetic chain"]
    blk = cls(m, AREA, W)
    rb = blk.rebuild()
    moved = rb("ads.S.tau_film", 50.0)
    assert type(moved) is cls and moved.tau == 50.0
    assert np.array_equal(moved.h, blk.h) and np.array_equal(moved.kin.h, blk.h)
    assert not np.array_equal(cls(m.with_value("ads.S.tau_film", 50.0), AREA, W).h, blk.h)
    same = rb("ads.S.tau_film", 0.5)
    assert np.array_equal(same.initial(-0.1, np.zeros(2)), blk.initial(-0.1, np.zeros(2)))
    assert cls._grid is None and blk._grid is None


def test_outer_is_unchanged_by_the_face_split():
    """outer() through _face equals the earlier inline two-pass form (copied here) bit for bit,
    with a dissolution on and off."""
    m = MODELS["kinetic chain"]
    blk = mixed.FilmBlock(m, AREA, W)
    rng = np.random.default_rng(5)
    for c_P in (0.3, 3.0):
        c0 = np.array([c_P, 1e-6])
        z = _state(blk, 0.3, rng)
        r, dr_dy, dr_dc = blk.outer(c0, z)
        want = np.zeros(blk.n_ex)
        for s in {e[0] for e in blk.ex}:
            idx = [e for e in range(blk.n_ex) if blk.ex[e][0] == s]
            on = [True] * blk.n_ex
            ym = z[blk.rowsm[s]]
            for _ in range(2):
                act = [e for e in idx if on[e]]
                den = blk.g_out + blk.tau * sum(blk.ex[e][2] for e in act)
                b = {e: blk.ex[e][3] * c0[blk.ex[e][1]] for e in act}
                yf = (blk.g_out * ym + blk.tau * sum(b.values())) / den
                neg = [e for e in act if blk.ex[e][3] > 0 and blk.ex[e][2] * yf - b[e] < 0]
                if not neg:
                    break
                for e in neg:
                    on[e] = False
            for e in act:
                want[e] = blk.ex[e][2] * yf - b[e]
        assert np.array_equal(r, want)


# ----------------------------------------------------------------------- whole runs (slow)
# Behind R_u: the absolute form at C_dl = 0 (a Nernst chain takes it there)
# misses by up to 2.2e-3 of a column's maximum at the default rtol (τ; k_dis 2.0e-3, E⁰₁
# 1.1e-3; ≤ 7.8e-5 at rtol 1e-10: partial error control), so it is held to 3e-3; the
# deviation form behind R_u (C_dl 1 µF) measured ≤ 8e-5 and keeps the 1e-4 bound.
RU_ABS_TOL = 3e-3
RU_MODEL = replace(MODELS["Nernst chain"], Ru_ohm=300.0)
RUNS = {
    "Nernst chain (deviation form)": (MODELS["Nernst chain"], 0.0, 1e-4),
    "kinetic chain": (MODELS["kinetic chain"], 0.0, 1e-4),
    "slow face, Ksp (absolute form)": (
        MixedModel(_inert(), _one(0.2, ks=0.1, E0=0.3), (KSP,)), 0.0, 1e-4),
    "behind R_u, C_dl 0 (absolute form)": (RU_MODEL, 0.0, RU_ABS_TOL),
    "behind R_u, C_dl 1 uF (deviation form)": (RU_MODEL, 1e-6, 1e-4),
}  # fmt: skip


def test_the_runs_behind_ru_take_the_forms_they_name():
    """The 3e-3 bound is the absolute form's only: C_dl 0 behind R_u runs FilmBlock, C_dl
    1 µF DevFilmBlock (films.form's rule), so the deviation form keeps 1e-4."""
    assert mixed.film_form(RU_MODEL, W, 0.0) == "abs"
    assert mixed.film_form(RU_MODEL, W, 1e-6) == "dev"


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(RUNS))
def test_film_columns_match_whole_run_differences(name, monkeypatch):
    """mixed.simulate's film and exchange columns vs Richardson central differences of
    runs at rtol 1e-10 on the block's grid (FilmBlock._grid frozen): ≤ 1e-4 of each
    column's maximum (3e-3 for the absolute form behind R_u, RU_ABS_TOL), or 2× the
    reference's own spread where larger (as in the mixed layer's test); every key
    answered; the current with sensitivities is the plain run's bit for bit."""
    m, cdl, tol = RUNS[name]
    keys = tuple(_keys(m))
    plain = mixed.simulate(m, EL, W, Cdl_F=cdl)
    res = mixed.simulate(m, EL, W, Cdl_F=cdl, sens_keys=keys)
    assert np.array_equal(res.current, plain.current)
    assert set(res.sens.keys) == set(keys), res.sens.unanswered
    blk = mixed.make_film_block(m, AREA, W, cdl)
    monkeypatch.setattr(mixed.FilmBlock, "_grid", (blk.h, blk.xc))

    def run(moved):
        """The strict run of a moved model on the block's grid."""
        return mixed.simulate(moved, EL, W, Cdl_F=cdl, numerics=STRICT).current

    for q, key in enumerate(res.sens.keys):
        # steps 2h, h, h/2 with h 5e-2 relative (E⁰ 2 mV): at 1e-2 the strict runs'
        # noise left ~2e-3 of a weak column (k_des of a state that starts emptied)
        h = 2e-3 if key.endswith(".E0") else 5e-2 * abs(m.get(key))
        ref, spread = _richardson(run, m, key, h)
        top = np.max(np.abs(ref))
        err = np.max(np.abs(res.sens.current[:, q] - ref))
        assert err <= max(tol * top, 2 * spread), (key, err / top, spread / top)
