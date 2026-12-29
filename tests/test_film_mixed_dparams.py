"""`dparams` of the film blocks and of a mixed model's LawLayerBlock.

What is checked: every film block of films and transport_films answers its keys (E⁰, k_s,
α, Γ, τ) with rows equal to central differences of the block rebuilt at p ± δ (its own
`rebuild`, the grid frozen), and so does LawLayerBlock for the layer's and the exchanges'
keys; a subclass owns none; the rebuild keeps the grid where a fresh block would not; the
vectorised Nernst split equals the scalar one bit for bit; a film's Γ column is i/Γ in
closed form (R_u = 0: the fractions do not read Γ); and, slow, whole runs: the analytic
columns of films.simulate and mixed.simulate agree with Richardson central differences of
runs at rtol 1e-10 within 1e-4 of each column's maximum, with the current bit for
bit the plain run's.
"""

import math

import numpy as np
import pytest
from test_mixed_law_block import _R4_CASES, AREA, EL

from echemlab import films, mixed, solution
from echemlab import transport_films as tf
from echemlab.params import Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

CV = Waveform("CV", E_start=-0.3, E_vertex=0.4, scan_rate_V_s=0.1)
STRICT = Numerics(rtol=1e-10)
FILM_CLASSES = (films.FilmLawBlock, films.DeviationFilmBlock, films.KFilmLawBlock,
                films.KDeviationFilmBlock)  # fmt: skip


def _film(k=1, ks=10.0, tau=0.5, rev=False, ratio=1.0, ru=0.0, marcus=False):
    """A finite film of k couples (E⁰ 0.1 V apart), Γ 2e-10 mol cm⁻²."""
    extra = {"lambda_eV": 0.6} if marcus else {}
    cs = tuple(SurfaceCouple(ks_s=math.inf if rev else ks, alpha=0.4, n=1,
                             E0=0.1 * j - 0.05 * (k - 1), **extra)
               for j in range(k))  # fmt: skip
    return SurfaceModel(couples=cs, Gamma_mol_cm2=2e-10, tau_film_s=tau, tau_ratio=ratio,
                        Ru_ohm=ru)  # fmt: skip


def _state(blk, E, rng):
    """A start state moved off equilibrium (u, or fractions; e_r near E)."""
    z = np.asarray(blk.initial(-0.3, np.zeros(0)), float).copy()
    dev = isinstance(blk, (films.DeviationFilmBlock, tf.DeviationTransportFilmBlock))
    n = blk.size - dev
    z[:n] += (0.002 if dev else 0.02) * rng.standard_normal(n)
    if dev:
        z[-1] = E - 0.01
    return z


def _rows_vs_rebuilt(blk, keys, t, E, c0, z, rel=1e-4):
    """Per key: max |dparams row − central difference of rebuilt blocks| over the row's
    largest entry (h = rel·value, rel/10 V for E⁰; evaluate without Jacobian), less the
    difference's own round-off 4·eps·max|f|/h (a release's k_des row ~1e-6 beside rates
    ~6e3 left 4e-10 of it)."""
    pt = solution.ParamTerms(tuple(keys), blk.size, len(blk.pattern.species))
    assert blk.dparams(t, E, c0, z, pt)
    rb = blk.rebuild()
    out = {}
    for q, key in enumerate(keys):
        v = rb.value(key)
        h = rel / 10 if key.endswith(".E0") else rel * abs(v)  # f·h ≈ 4e-4 for E⁰
        ends = []
        for x in (v + h, v - h):
            o = solution.BoundaryTerms(blk.pattern, blk.size)
            rb(key, x).evaluate(t, E, c0, z, o, False)
            ends.append(np.concatenate([o.dz, o.flux, [o.current]]))
        fd = (ends[0] - ends[1]) / (2 * h)
        noise = 4 * np.finfo(float).eps * np.max(np.abs(ends[0])) / h
        row = np.concatenate([pt.dz[q], pt.flux[q], [pt.current[q]]])
        out[key] = float(max(np.max(np.abs(row - fd)) - noise, 0.0) / np.max(np.abs(fd)))
    return out


FILM_MODELS = {
    "kinetic": _film(),
    "kinetic chain": _film(k=2, ks=3.0),
    "Nernst chain": _film(k=2, rev=True),
    "Marcus": _film(marcus=True),
}


@pytest.mark.parametrize("cls", FILM_CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize("name", sorted(FILM_MODELS))
def test_film_rows_are_the_rebuilt_blocks_differences(cls, name):
    """Each film form answers every key it owns (E⁰, k_s, α on a Butler–Volmer face, Γ, τ;
    not Marcus λ or the τ ratio) with the rebuilt blocks' differences (≤ 1e-5 of the row;
    the difference's own truncation is ~1e-8 at rel 1e-4)."""
    model = FILM_MODELS[name]
    blk = cls(model, AREA, CV)
    keys = [k for k in model.param_keys() if k not in ("S.tau_ratio", "ET1.lambda_eV")]
    for E in (-0.1, 0.05, 0.2):
        errs = _rows_vs_rebuilt(blk, keys, 2.0, E, np.zeros(0), _state(blk, E, RNG))
        assert max(errs.values()) <= 1e-5, errs
    pt = solution.ParamTerms(("ET1.lambda_eV", "S.tau_ratio", "E.area_mm2"), blk.size, 0)
    assert not blk.dparams(2.0, 0.0, np.zeros(0), blk.initial(-0.3, np.zeros(0)), pt)


RNG = np.random.default_rng(20261216)


@pytest.mark.parametrize("cls", (tf.TransportFilmBlock, tf.DeviationTransportFilmBlock),
                         ids=lambda c: c.__name__)  # fmt: skip
@pytest.mark.parametrize("rev", (False, True), ids=("kinetic", "Nernst"))
def test_transport_film_rows_are_the_rebuilt_blocks_differences(cls, rev):
    """The D(θ) film (r 3): E⁰ as −(∂/∂E + ∂/∂e_r), k_s, α and τ through the face root's
    ∂F/∂B, Γ as i/Γ; the τ ratio stays unanswered (it moves the grid and the law)."""
    model = _film(rev=rev, ratio=3.0 if not rev else 0.3)
    blk = cls(model, AREA, CV)
    keys = [k for k in model.param_keys() if k != "S.tau_ratio"]
    for E in (-0.1, 0.05, 0.2):
        errs = _rows_vs_rebuilt(blk, keys, 2.0, E, np.zeros(0), _state(blk, E, RNG))
        assert max(errs.values()) <= 1e-5, errs
    pt = solution.ParamTerms(("S.tau_ratio",), blk.size, 0)
    assert not blk.dparams(2.0, 0.0, np.zeros(0), blk.initial(-0.3, np.zeros(0)), pt)


def test_a_subclass_owns_no_key_and_gets_no_rebuild():
    """Another subclass of a film block may hold other states: dparams False, and
    layers.sens_kwargs passes no sens_block for it."""

    class Other(films.KFilmLawBlock):
        """A caller's subclass."""

    blk = Other(_film(), AREA, CV)
    pt = solution.ParamTerms(("ET1.E0", "S.Gamma"), blk.size, 0)
    assert not blk.dparams(1.0, 0.0, np.zeros(0), blk.initial(-0.3, np.zeros(0)), pt)
    assert "sens_block" not in films._sens_kw(("ET1.E0",), blk)
    own = films.KFilmLawBlock(_film(), AREA, CV)
    assert isinstance(films._sens_kw(("ET1.E0",), own)["sens_block"], films.FilmRebuild)


def test_the_rebuild_keeps_the_grid():
    """τ moves film_grid's w: a fresh block at 2τ has other cells, the rebuilt one the
    block's own (its states keep their meaning), and starts where the block does."""
    model = _film(tau=50.0)  # w = n·τ/t_scale ≈ 195 > 1: the grid follows τ
    blk = films.KDeviationFilmBlock(model, AREA, CV)
    moved = blk.rebuild()("S.tau_film", 100.0)
    fresh = films.KDeviationFilmBlock(model.with_value("S.tau_film", 100.0), AREA, CV)
    assert moved.cells == blk.cells and np.array_equal(moved.h, blk.h)
    assert fresh.cells != blk.cells or not np.array_equal(fresh.h, blk.h)
    assert moved.tau == 100.0
    assert np.array_equal(moved.initial(-0.3, np.zeros(0)), blk.initial(-0.3, np.zeros(0)))
    tblk = tf.TransportFilmBlock(_film(tau=50.0, ratio=3.0), AREA, CV)
    assert np.array_equal(tblk.rebuild()("S.tau_film", 80.0).h, tblk.h)


def test_the_vectorised_nernst_split_is_the_scalar_one():
    """_p_cols (x_of's batches) equals p() column by column, bit for bit."""
    rng = np.random.default_rng(7)
    for k in (1, 2, 3, 7, 8):  # ≥ 8 states: the scalar calls
        cs = tuple(SurfaceCouple(ks_s=10.0, n=1 + j % 2, E0=0.1 * j) for j in range(k))
        blk = films.KDeviationFilmBlock(SurfaceModel(couples=cs, Gamma_mol_cm2=1e-10,
                                                     tau_film_s=0.5), AREA, CV)  # fmt: skip
        e = rng.uniform(-3.0, 3.0, 4000)
        assert np.array_equal(blk._p_cols(e), np.stack([blk.p(float(x))[0] for x in e], 1))


def test_a_films_gamma_column_is_i_over_gamma():
    """At R_u = 0 the fractions do not read Γ: ∂i/∂Γ = i/Γ exactly (closed form), through
    films.simulate's average from the states (to round-off) and through the core's sampled
    current (the electrons' own dependence on time differences of short steps: 1.5e-7
    measured)."""
    model = _film()
    for average, tol in ((False, 1e-6), (True, 1e-12)):
        res = films.simulate(model, AREA, CV, average=average, sens_keys=("S.Gamma",))
        col = res.sens.current[:, 0]
        want = res.current / model.Gamma_mol_cm2
        assert np.max(np.abs(col - want)) <= tol * np.max(np.abs(want)), average


def _layer_state(blk, m, rng):
    """A start state of the mixed layer moved off equilibrium (fractions > 0)."""
    c_bulk = np.array([s.c_mM for s in m.solution.species])
    z = np.asarray(blk.initial(-0.3, c_bulk), float)
    return np.clip(z + 0.05 * rng.uniform(-1, 1, z.size) * (z + 0.1), 1e-6, None)


MIXED_CASES = ("release", "uptake", "dissolution", "reprecipitation", "chain-release-ru",
               "kissa-med-ru")  # fmt: skip


@pytest.mark.parametrize("name", MIXED_CASES)
def test_law_layer_rows_are_the_rebuilt_blocks_differences(name):
    """LawLayerBlock: the layer's E⁰, k_s, α, Γ and the exchanges' k_ads, k_des, k_dis,
    S₀ and Γ_max, the cap's share included (_dcap), against the rebuilt blocks'
    differences (≤ 2e-5 of the row; rows below 1e-9 of the block's largest are the
    differences' round-off and skipped). A Langmuir layer owns no Frumkin key."""
    m, w, _ = _R4_CASES[name]
    blk = mixed.LawLayerBlock(m, AREA, w)
    keys = [k for k in m.param_keys() if not k.startswith("sol.") and k != "S.Ru_ohm"
            and k != "ads.S.sigma_E0"]  # fmt: skip
    rng = np.random.default_rng(11)
    c0 = rng.uniform(1e-3, 2e-3, len(m.solution.species))  # below S₀ 5e-3: dissolving
    for E in (-0.2, 0.05, 0.25):
        z = _layer_state(blk, m, rng)
        pt = solution.ParamTerms(tuple(keys), blk.size, len(blk.pattern.species))
        blk.dparams(1.0, E, c0, z, pt)
        owned = [k for q, k in enumerate(keys)
                 if np.any(pt.dz[q]) or np.any(pt.flux[q]) or pt.current[q]]  # fmt: skip
        if not m.surface.has_interactions:
            assert not any(k[4:] in mixed.FRUMKIN_KEYS for k in owned), owned
        assert any(k.startswith("X") for k in owned), owned
        errs = _rows_vs_rebuilt(blk, owned, 1.0, E, c0, z)
        assert max(errs.values()) <= 2e-5, errs


def test_law_layer_rebuild_moves_the_mixed_model():
    """The rebuild reads and moves the mixed model's keys (not the surface's)."""
    m, w, _ = _R4_CASES["uptake"]
    rb = mixed.LawLayerBlock(m, AREA, w).rebuild()
    assert rb.value("S.Gamma_max") == m.Gamma_max_mol_cm2
    assert rb("X1.k_des", 0.2).m.exchanges[0].k_des_s == 0.2


# ----------------------------------------------------------------------- whole runs (slow)
def _richardson(run, model, key, h):
    """((4·D(h/2) − D(h))/3, |that − (4·D(h) − D(2h))/3|max: the reference's own spread) of
    central differences of run(model with key moved)."""
    cols = []
    v = model.get(key)
    for hh in (2 * h, h, h / 2):
        a, b = (run(model.with_value(key, x)) for x in (v + hh, v - hh))
        cols.append((a - b) / (2 * hh))
    ref = (4 * cols[2] - cols[1]) / 3
    return ref, float(np.max(np.abs(ref - (4 * cols[1] - cols[0]) / 3)))


FILM_RUNS = {
    "kinetic film": (_film(), 0.0),
    "Nernst chain": (_film(k=2, rev=True), 0.0),
    "kinetic film behind R_u": (_film(ru=100.0), 1e-6),
    "slow face (absolute form)": (_film(ks=0.5), 0.0),
    "D(θ) film": (_film(ratio=3.0), 0.0),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(FILM_RUNS))
def test_film_columns_match_whole_run_differences(name):
    """films.simulate's analytic columns (average from the states) vs Richardson central
    differences of runs at rtol 1e-10 on the block's frozen grid: ≤ 1e-4 of each column's
    maximum (measured ≤ 3e-5); the current with sensitivities is the plain run's."""
    model, cdl = FILM_RUNS[name]
    blk = films.make_film_block(model, AREA, CV, cdl)
    keys = tuple(k for k in model.param_keys() if k not in ("S.tau_ratio", "S.Ru_ohm"))
    plain = films.simulate(model, AREA, CV, Cdl_F=cdl, block=blk)
    res = films.simulate(model, AREA, CV, Cdl_F=cdl, block=blk, sens_keys=keys)
    assert np.array_equal(res.current, plain.current)
    assert set(res.sens.keys) == set(keys), res.sens.unanswered
    rb = blk.rebuild()

    def run(moved):
        """The strict run of a moved model on the block's grid."""
        key = next(k for k in keys if moved.get(k) != model.get(k))
        b = rb(key, moved.get(key))
        return films.simulate(moved, AREA, CV, Cdl_F=cdl, block=b, numerics=STRICT).current

    for q, key in enumerate(res.sens.keys):
        h = 1e-3 if key.endswith(".E0") else 1e-2 * abs(model.get(key))
        ref, _ = _richardson(run, model, key, h)
        err = np.max(np.abs(res.sens.current[:, q] - ref)) / np.max(np.abs(ref))
        assert err <= 1e-4, (key, err)


@pytest.mark.slow
@pytest.mark.parametrize("name", ("release", "uptake", "dissolution", "kissa-med-ru"))
def test_mixed_layer_columns_match_whole_run_differences(name):
    """mixed.simulate's columns for the layer's and exchanges' keys vs Richardson central
    differences of runs at rtol 1e-10: ≤ 1e-4 of each column's maximum, or 2× the
    reference's own spread where that is larger (the layer's stiffness cuts and the bins
    move with k_s and α, so whole-run differences are not smooth below ~2e-4 of a weak
    column; the sensitivity run itself agrees at rtol 1e-8 and 1e-10)."""
    m, w, cdl = _R4_CASES[name]
    keys = tuple(k for k in m.param_keys() if k.startswith(("ads.ET", "X")))
    plain = mixed.simulate(m, EL, w, Cdl_F=cdl)
    res = mixed.simulate(m, EL, w, Cdl_F=cdl, sens_keys=keys)
    assert np.array_equal(res.current, plain.current)
    assert set(res.sens.keys) == set(keys), res.sens.unanswered

    def run(moved):
        """The strict run of a moved model."""
        return mixed.simulate(moved, EL, w, Cdl_F=cdl, numerics=STRICT).current

    for q, key in enumerate(res.sens.keys):
        h = 1e-3 if key.endswith(".E0") else 1e-2 * abs(m.get(key))
        ref, spread = _richardson(run, m, key, h)
        top = np.max(np.abs(ref))
        err = np.max(np.abs(res.sens.current[:, q] - ref))
        assert err <= max(1e-4 * top, 2 * spread), (key, err / top, spread / top)


# ------------------------------------------------------------- regressions
def test_alpha_reads_the_marcus_clamped_argument():
    """A Butler–Volmer couple beside a Marcus one has its exponents clamped too: α's row
    beyond the clamp (E_eff 3 V) is the rebuilt blocks' difference (was 56 % off)."""
    cs = (SurfaceCouple(ks_s=1e-20, alpha=0.5, n=1, E0=0.0),
          SurfaceCouple(ks_s=1.0, n=1, E0=0.0, lambda_eV=0.6))  # fmt: skip
    model = SurfaceModel(couples=cs, Gamma_mol_cm2=2e-10, tau_film_s=0.5)
    blk = films.KFilmLawBlock(model, AREA, CV)
    z = np.full(blk.size, 0.2)
    errs = _rows_vs_rebuilt(blk, ["ET1.alpha"], 1.0, 3.0, np.zeros(0), z)
    assert errs["ET1.alpha"] <= 1e-5, errs


def _ksp_model(two=False):
    """An exchange before one (or two) Ksp dissolutions: the block's dissolution index
    differs from the model's exchange index."""
    from test_mixed_law_block import _lang, _pq

    from echemlab.mixed import Dissolution, Exchange, MixedModel

    xs = [
        Exchange(1, "Q", 0.0, 0.5),
        Dissolution(0, "P", 1e-3, kind="ksp", Ksp=1e-9, counter_mM=1.0, nu=1),
    ]
    if two:
        xs.append(Dissolution(1, "P", 2e-3, kind="ksp", Ksp=2e-9, counter_mM=1.0, nu=1))
    return MixedModel(_pq(), _lang(ks=20.0, gamma=1e-9), tuple(xs))


@pytest.mark.parametrize("two", (False, True))
def test_ksp_rows_read_their_own_dissolution(two):
    """X<j>.Ksp after an exchange: owned without an error, and equal to the rebuilt
    blocks' difference (the block's index read the model's list)."""
    m = _ksp_model(two)
    blk = mixed.LawLayerBlock(m, AREA, _R4_CASES["release"][1])
    keys = ["X2.Ksp", "X3.Ksp"] if two else ["X2.Ksp"]
    z = np.array([0.6, 0.4])
    c0 = np.array([1e-7, 1e-3])  # below S₀ = Ksp/c_X = 1e-6 mM: dissolving
    errs = _rows_vs_rebuilt(blk, keys, 1.0, 0.05, c0, z)
    assert max(errs.values()) <= 2e-5, errs


def test_the_cap_cache_follows_the_model():
    """_dcap's cache belongs to the model the block was built on: rebuilt in place on
    another k_des it is computed again (stale 0 for 1e-5)."""
    m, w, _ = _R4_CASES["release"]
    blk = mixed.LawLayerBlock(m.with_value("X1.k_des", 1e4), AREA, w)
    blk._dcap("X1.k_des")
    moved = m.with_value("X1.k_des", 1e5)
    blk.__init__(moved, AREA, w)
    fresh = mixed.LawLayerBlock(moved, AREA, w)
    assert np.array_equal(blk._dcap("X1.k_des"), fresh._dcap("X1.k_des"))


def test_a_reinit_without_marcus_drops_the_clamp():
    """FilmLawBlock re-initialised on an all-Butler–Volmer model forgets the Marcus clamp
    (α 36 % off otherwise)."""
    cs = (SurfaceCouple(ks_s=1.0, alpha=0.5, n=1, E0=0.0),
          SurfaceCouple(ks_s=1.0, n=1, E0=0.0, lambda_eV=0.6))  # fmt: skip
    blk = films.KFilmLawBlock(SurfaceModel(couples=cs, Gamma_mol_cm2=2e-10, tau_film_s=0.5),
                              AREA, CV)  # fmt: skip
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=1e-20, alpha=0.5, n=1, E0=0.0),
                                  SurfaceCouple(ks_s=1.0, alpha=0.5, n=1, E0=0.0)),
                         Gamma_mol_cm2=2e-10, tau_film_s=0.5)  # fmt: skip
    blk.__init__(model, AREA, CV)
    assert blk._arg_clip is None
    errs = _rows_vs_rebuilt(blk, ["ET1.alpha"], 1.0, 3.0, np.zeros(0), np.full(blk.size, 0.2))
    assert errs["ET1.alpha"] <= 1e-5, errs
