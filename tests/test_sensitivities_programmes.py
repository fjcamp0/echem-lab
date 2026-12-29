"""Forward sensitivities through jumps, exact holds and a caller's block.

Each answered column within 1e-4 of its maximum of a refined
reference, central differences of whole runs at RTOL_FLOOR (1e-10) Richardson-extrapolated
over two steps, the mesh and reversible_k0 held at the run's. A looser 1e-3 applies to the
C_dl column at C_dl > 0 behind R_u. Observed data (programme.observe: staircase steps
sampled or averaged, SWV differences, a CA's points) are differentiated through
Sensitivities.observe, so the charges' derivatives are checked with them. Cases:

- solution, BV at R_u = 0: a staircase sampled and averaged and an SWV, on exact holds
  (_AffineSens); a CA step;
- solution, Nernst rows: a staircase on exact holds (the reduced legs, _ReducedSens), a CA
  step (node 0 projected at the jump: the projection's derivative);
- solution behind R_u: an SWV at C = 0 (the algebraic E_eff row re-solved at each jump) and
  at C_dl > 0 (the ODE row; the outputs read by Kirchhoff's law);
- a Langmuir and a Frumkin layer (layers.SurfaceLayerBlock.dparams, keys found by the
  probe, ∂z₀/∂p by sens_block) on a CV and a staircase, with and without R_u;
- a slow Langmuir layer in absolute form (make_block's choice below DEVIATION_MIN_KT) with
  Frumkin's four coefficients from 0, on a CV and behind R_u with C_dl (LayerRebuild:
  the Langmuir block started from the Frumkin equilibrium);
- a fast Langmuir layer in deviation form (layers.DeviationLayerBlock.dparams:
  make_block's default) on a CV, a staircase, behind R_u with C_dl, and with Frumkin's
  coefficients from 0 (the reference then differences the absolute block, the deviation
  form being Langmuir-only);
- a block whose dparams gives nothing (FD fallback: its keys unanswered, the core's
  answered);
- the run's steps and data with sensitivities on equal the plain run's (bit for bit).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from echemlab import engine, layers, lumping, pulse, solution, surface
from echemlab import programme as pg
from echemlab.mechanism import MechanismSpec
from echemlab.params import Acquisition, Chemistry, Electrode, Numerics, Pulse, Waveform
from echemlab.programme import Programme

NATIVE = Numerics(engine="native")
REF = Numerics(engine="native", rtol=1e-10)
REF_ROW_RTOL = 1e-9  # a layer behind R_u at C = 0: its row run fails at 1e-10
I2_TOL = 1e-4  # of each column's maximum
I2_PARTIAL_TOL = 1e-3  # the C_dl column at C_dl > 0 behind R_u
DISC = Electrode(area_mm2=7.0)  # planar (area_mm2 is a key)
LAYER_AREA_M2 = 1e-5
CV = Waveform("CV", 0.2, -0.1, 0.1)
SWV = Waveform("SWV", E_start=0.2, pulse=Pulse(E_end=-0.1, step_V=0.01, t_pulse_s=0.02,
                                               amplitude_V=0.025))  # fmt: skip
LAYER_CV = Waveform("CV", -0.2, 0.3, 0.1)


def _stair(wave, sampling):
    """`wave` read as a staircase of 5 mV steps."""
    kw = {"gamma": 0.5} if sampling == "sampled" else {}
    return replace(wave, acquisition=Acquisition("staircase", sampling, step_V=0.005, **kw))


def _bv(ru=0.0):
    """A BV couple at k⁰ 5e-3 cm/s, E⁰ 0.05 V (the synthetic SWV's)."""
    chem = Chemistry(E0=0.05, kinetics="butler_volmer", k0_cm_s=5e-3, Ru_ohm=ru)
    return lumping.reduce(engine.resolve(chem, None)).spec


def _nernst():
    """A reversible couple (k⁰ None: the node-0 Nernst rows)."""
    return lumping.reduce(engine.resolve(Chemistry(E0=0.05), None)).spec


def _layer(ru=0.0, frumkin=False, ks=5.0):
    """A Langmuir (or Frumkin) BV layer, k_s 5 s⁻¹, Γ 1e-10 mol cm⁻² (1e-9 behind R_u: an
    ohmic drop of ~2 mV at 200 Ω, so that R_u's column is above the references' noise)."""
    cpl = surface.SurfaceCouple(E0=0.05, ks_s=ks, alpha=0.45)
    inter = dict(beta=0.3, lam=0.2) if frumkin else {}
    gamma = 1e-9 if ru else 1e-10
    return surface.SurfaceModel(couples=(cpl,), Gamma_mol_cm2=gamma, Ru_ohm=ru, **inter)


def _programme(wave):
    """(programme, observed rows) of a wave as the engine compiles it."""
    if wave.is_pulse:
        prog, rows, _ = pulse.compile_pulse(wave)
    elif wave.technique == "CA":
        prog, rows, _ = pg.compile_waveform(wave, np.linspace(0.0, wave.duration_s, 81))
    elif wave.is_ramp:  # the interval-averaged bins at the default output times
        t = solution._output_times(wave, solution._programme(wave), None)
        prog, rows, _ = pg.compile_waveform(wave, t)
    else:
        prog, rows, _ = pg.compile_waveform(wave)
    return prog, pg.leaves(rows)


BV_KEYS = ("ET1.E0", "ET1.k0", "ET1.alpha", "D.all", "S.c_mM", "E.area_mm2")
LAYER_KEYS = ("ET1.E0", "ET1.ks", "ET1.alpha", "S.Gamma")
# the deviation cases' k_s: k_s·t_scale ≈ 1.3 on LAYER_CV (≥ layers.DEVIATION_MIN_KT, so
# make_block's deviation form). At 50 s⁻¹ the k_s and α columns shrink with the kinetic lag
# and refined differences of whole deviation runs read 1.4–2.4e-3 of them (5.2e-4 with u's
# atol at 1e-14; noise: 0.1 % steps read worse than 1 %), where the sensitivities agree with
# the absolute block's to 8e-6 (test_deviation_matches_the_absolute_block_on_a_fast_layer)
DEV_KS = 5.0
# a slow layer: k_s·t_scale ≈ 0.26 on LAYER_CV (< layers.DEVIATION_MIN_KT, so make_block's
# absolute form), for Frumkin's four coefficients from 0 on it (LayerRebuild)
SLOW_KS = 1.0
FRUMKIN_KEYS = ("S.beta", "S.gamma", "S.lambda", "S.mu")
# name -> (model: MechanismSpec or SurfaceModel, wave, C_dl F, keys, slow)
CASES = {
    "bv-stair-sampled": (_bv(), _stair(CV, "sampled"), 0.0, BV_KEYS, False),
    "bv-stair-averaged": (_bv(), _stair(CV, "averaged"), 1e-6, BV_KEYS + ("Cdl_uF",), False),
    "bv-swv": (_bv(), SWV, 0.0, BV_KEYS, True),
    "bv-ca": (_bv(), Waveform("CA", E_step=-0.1, duration_s=0.5), 0.0, BV_KEYS[:4], False),
    "nernst-stair": (_nernst(), _stair(CV, "averaged"), 0.0, ("ET1.E0", "D.all", "S.c_mM"),
                     False),
    "nernst-ca": (_nernst(), Waveform("CA", E_step=-0.1, duration_s=0.5), 0.0,
                  ("ET1.E0", "D.all", "S.c_mM", "E.area_mm2"), False),
    "bv-swv-ru": (_bv(100.0), SWV, 0.0, ("ET1.E0", "ET1.k0", "D.all", "S.Ru_ohm"), True),
    "bv-swv-ru-cdl": (_bv(100.0), SWV, 1e-6, ("ET1.E0", "ET1.k0", "S.Ru_ohm", "Cdl_uF"), True),
    "layer-cv": (_layer(), LAYER_CV, 0.0, LAYER_KEYS, False),
    "frumkin-cv": (_layer(frumkin=True), LAYER_CV, 0.0,
                   LAYER_KEYS + ("S.beta", "S.lambda"), True),
    "layer-stair": (_layer(), _stair(LAYER_CV, "averaged"), 0.0, LAYER_KEYS, False),
    "layer-stair-ru": (_layer(200.0), _stair(LAYER_CV, "sampled"), 0.0,
                       LAYER_KEYS + ("S.Ru_ohm",), True),
    "layer-cv-ru-cdl": (_layer(200.0), LAYER_CV, 1e-6, LAYER_KEYS + ("S.Ru_ohm", "Cdl_uF"),
                        True),
    "frumkin0-cv": (_layer(ks=SLOW_KS), LAYER_CV, 0.0, LAYER_KEYS + FRUMKIN_KEYS, False),
    "frumkin0-cv-ru-cdl": (_layer(200.0, ks=SLOW_KS), LAYER_CV, 1e-6,
                           LAYER_KEYS + ("S.Ru_ohm", "Cdl_uF") + FRUMKIN_KEYS, True),
    "dev-cv": (_layer(ks=DEV_KS), LAYER_CV, 0.0, LAYER_KEYS, False),
    "dev-stair": (_layer(ks=DEV_KS), _stair(LAYER_CV, "averaged"), 0.0, LAYER_KEYS, False),
    "dev-frumkin-cv": (_layer(ks=DEV_KS), LAYER_CV, 0.0, LAYER_KEYS + ("S.beta", "S.lambda"),
                       True),
    "dev-cv-ru-cdl": (_layer(200.0, ks=DEV_KS), LAYER_CV, 1e-6,
                      LAYER_KEYS + ("S.Ru_ohm", "Cdl_uF"), True),
}  # fmt: skip
# the cases run in deviation form (layers.DeviationLayerBlock)
DEVIATION = frozenset(name for name in CASES if name.startswith("dev-"))
_BASE: dict = {}


@pytest.fixture(autouse=True)
def _plain_runs_on_mass_matrix_radau(monkeypatch):
    """The plain runs these tests compare with are the sensitivity run's reference, so they
    run on its integrator: "auto" with sensitivities is always MassMatrixRadau, and a
    per-class table with BDF on a class would otherwise move the reference, not
    the subject. A no-op while the table is MassMatrixRadau everywhere."""
    monkeypatch.setattr(solution, "AUTO_INTEGRATOR", dict.fromkeys("abc", "MassMatrixRadau"))


def _is_layer(model) -> bool:
    """A surface layer (run as a caller's block, no species)."""
    return isinstance(model, surface.SurfaceModel)


def _observe(model, wave, cdl, numerics=NATIVE, deviation=False, **kw):
    """(observed data, SimResult) of one run: the staircase/pulse/CA rows, total current.
    `deviation`: a layer in deviation form (a Frumkin layer, outside it, runs absolute)."""
    prog, rows = _programme(wave)
    if _is_layer(model):
        cls = layers.SurfaceLayerBlock
        if deviation and layers.DeviationLayerBlock.eligible(model):
            cls = layers.DeviationLayerBlock
        block = cls(model, LAYER_AREA_M2, prog)
        spec = MechanismSpec("surface layer", (), (), Ru_ohm=model.Ru_ohm)
        el = kw.pop("electrode", Electrode(area_mm2=LAYER_AREA_M2 * 1e6))
        if "sens_keys" in kw:
            kw["sens_block"] = block.rebuild()
        return pg.run(spec, el, prog, rows, "total", Cdl_F=cdl, numerics=numerics,
                      boundary=block, **kw)  # fmt: skip
    el = kw.pop("electrode", DISC)
    return pg.run(model, el, prog, rows, "total", Cdl_F=cdl, numerics=numerics, **kw)


def _base(name):
    """(plain data, plain run, sensitivity data, sensitivity run), once per worker."""
    if name not in _BASE:
        model, wave, cdl, keys, _ = CASES[name]
        dev = name in DEVIATION
        _BASE[name] = (*_observe(model, wave, cdl, deviation=dev),
                       *_observe(model, wave, cdl, deviation=dev, sens_keys=keys))  # fmt: skip
    return _BASE[name]


def _reference(monkeypatch, name, key, plain):
    """∂data/∂key by central differences of whole runs at RTOL_FLOOR, Richardson over steps
    h and h/2 (h 1 % of the value, 2 mV for E0), mesh and reversible_k0 frozen."""
    model, wave, cdl, _, _ = CASES[name]
    x, k0 = plain.x.copy(), plain.metadata["reversible_k0_m_s"]
    monkeypatch.setattr(solution, "_mesh", lambda *a, **k: x.copy())
    monkeypatch.setattr(solution, "reversible_k0", lambda *a, **k: k0)
    layer = _is_layer(model)
    el = Electrode(area_mm2=LAYER_AREA_M2 * 1e6) if layer else DISC
    if key == "Cdl_uF":
        v = cdl * 1e6
    elif key == "E.area_mm2":
        v = el.area_mm2
    else:
        v = model.get(key)
    # a coefficient from 0 (Frumkin's on a Langmuir layer): 0.01 absolute
    h = 2e-3 if key.endswith(".E0") else (1e-2 * abs(v) or 1e-2)
    # at C = 0 behind R_u the reference stays on the algebraic E_eff row: at RTOL_FLOOR a
    # layer's row run fails and the default falls back to the Kirchhoff root, another
    # discretisation (2.3e-4 of the α column apart); the row holds at 1e-9 there
    ref_kw, num = {}, REF
    if plain.metadata.get("kirchhoff") == "algebraic":
        ref_kw["_kirchhoff"] = "algebraic"
        num = replace(REF, rtol=REF_ROW_RTOL) if layer else REF
    fds = []
    for hh in (h, h / 2):
        ends = []
        for sg in (1, -1):
            vv = v + sg * hh
            m, c, e = model, cdl, el
            if key == "Cdl_uF":
                c = vv * 1e-6
            elif key == "E.area_mm2":
                e = replace(el, area_mm2=vv)
            else:
                m = model.with_value(key, vv)
            ends.append(_observe(m, wave, c, num, deviation=name in DEVIATION, electrode=e,
                                 **ref_kw)[0])  # fmt: skip
        fds.append((ends[0] - ends[1]) / (2 * hh))
    return (4 * fds[1] - fds[0]) / 3


def _tight(monkeypatch, name):
    """The observed sensitivities of a tightened run: a layer behind R_u, its rows at 1e-10
    (layers' OHMIC_LAYER_RTOL is 1e-9 whatever Numerics says) and the core at RTOL_FLOOR
    (REF_ROW_RTOL on the algebraic row). The reference for those cases: differences of
    whole runs there read 1.2–2e-4 of the weak columns (R_u, k_s, α; the run's own
    discretisation, the layer's rows staying at 1e-9 in the differenced runs too), where
    these agree with the default run's to ≤ 1.8e-5; the differences confirm
    them (test_tight_layer_reference_against_differences)."""
    model, wave, cdl, keys, _ = CASES[name]
    monkeypatch.setattr(surface, "OHMIC_LAYER_RTOL", 1e-10)
    kw, num = {}, REF
    if cdl == 0.0:
        kw["_kirchhoff"] = "algebraic"
        num = replace(REF, rtol=REF_ROW_RTOL)
    _, sim = _observe(model, wave, cdl, num, deviation=name in DEVIATION, sens_keys=keys, **kw)
    assert sim.sens.unanswered == {}
    _, rows = _programme(wave)
    return sim.sens.observe(sim, rows, "total")


@pytest.mark.slow
@pytest.mark.parametrize(
    "name, key",
    [
        (n, k)
        for n in ("layer-stair-ru", "layer-cv-ru-cdl", "dev-cv-ru-cdl", "frumkin0-cv-ru-cdl")
        for k in CASES[n][3]
    ],
)
def test_tight_layer_reference_against_differences(monkeypatch, name, key):
    """The tightened sensitivities (_tight) agree with refined differences of whole runs
    with the layer's rows at 1e-10, on every column of the layer cases behind R_u, to the
    differences' own noise on the weak columns (≤ 5e-4 of the column; measured 6.7e-5 for
    α, 1.3e-4 for R_u on the staircase): an independent check of that reference.
    The deviation case's C_dl column at 1e-3 (measured 7.9e-4)."""
    _, plain, _, _ = _base(name)
    tight = _tight(monkeypatch, name)[:, CASES[name][3].index(key)]
    ref = _reference(monkeypatch, name, key, plain)
    bound = I2_PARTIAL_TOL if key == "Cdl_uF" and name in DEVIATION else 5e-4
    assert np.max(np.abs(tight - ref)) <= bound * np.max(np.abs(ref))


def _params():
    """(case, key) pairs, the slow ones marked."""
    out = []
    for name, (*_, keys, slow) in CASES.items():
        for key in keys:
            marks = [pytest.mark.slow] if slow else []
            out.append(pytest.param(name, key, marks=marks, id=f"{name}-{key}"))
    return out


@pytest.mark.parametrize("name, key", _params())
def test_i2_extended_on_observed_data(monkeypatch, name, key):
    """Observed data: each column within 1e-4 of its maximum (1e-3 for
    C_dl behind R_u); the run's steps and data unchanged by the sensitivities."""
    v_plain, plain, v_sens, sim = _base(name)
    assert np.array_equal(v_plain, v_sens)
    for c in ("nfev", "njev", "nlu", "steps"):
        assert sim.metadata["integrator"][c] == plain.metadata["integrator"][c]
    assert sim.sens.unanswered == {}, sim.sens.unanswered
    assert sim.sens.stats["failures"] == 0 and sim.sens.stats["exact_failures"] == 0
    j = sim.sens.keys.index(key)
    _, rows = _programme(CASES[name][1])
    got = sim.sens.observe(sim, rows, "total")[:, j]
    if _is_layer(CASES[name][0]) and CASES[name][0].Ru_ohm > 0:
        ref = _tight(monkeypatch, name)[:, j]
    else:
        ref = _reference(monkeypatch, name, key, plain)
    err = np.max(np.abs(got - ref)) / np.max(np.abs(ref))
    model, _, cdl, _, _ = CASES[name]
    bound = I2_PARTIAL_TOL if key == "Cdl_uF" and model.Ru_ohm > 0 and cdl > 0 else I2_TOL
    assert err <= bound, (name, key, err)


def test_exact_holds_carry_the_sensitivities():
    """The staircases at R_u = 0 ran every hold exactly (BV: AffineLeg; Nernst rows:
    ReducedLeg), and their sensitivities with them (no integrator step for s)."""
    for name in ("bv-stair-sampled", "nernst-stair", "layer-stair"):
        _, plain, _, sim = _base(name)
        legs = plain.metadata["exact_holds"]
        assert legs["legs"] == legs["of"] > 1
        assert sim.sens.stats["exact_legs"] == legs["of"]
        assert sim.sens.stats["steps"] == 0


def test_charges_match_their_differences(monkeypatch):
    """∂q_F/∂key and ∂q_C/∂key (Sensitivities.charge_at) at a few times inside legs, against
    differences of the charges of whole runs (the averaged staircase with C_dl)."""
    name = "bv-stair-averaged"
    model, wave, cdl, keys, _ = CASES[name]
    _, plain, _, sim = _base(name)
    x = plain.x.copy()
    monkeypatch.setattr(solution, "_mesh", lambda *a, **k: x.copy())
    tq = np.array([0.37, 1.13, 2.61, 4.9])
    got = sim.sens.charge_at.charges(tq)
    for key in ("ET1.E0", "Cdl_uF", "E.area_mm2"):
        j = keys.index(key)
        v = {"Cdl_uF": cdl * 1e6, "E.area_mm2": DISC.area_mm2}.get(key) or model.get(key)
        h = 1e-4 if key == "ET1.E0" else 1e-4 * v
        ends = []
        for sg in (1, -1):
            m, c, e = model, cdl, DISC
            if key == "Cdl_uF":
                c = (v + sg * h) * 1e-6
            elif key == "E.area_mm2":
                e = replace(DISC, area_mm2=v + sg * h)
            else:
                m = model.with_value(key, v + sg * h)
            ends.append(_observe(m, wave, c, REF, electrode=e)[1].charge_at.charges(tq))
        ref = (ends[0] - ends[1]) / (2 * h)
        for row in (0, 2):  # q_F, q_C
            scale = np.max(np.abs(ref[row])) or 1.0
            assert np.max(np.abs(got[row, :, j] - ref[row])) <= 1e-4 * scale, (key, row)


def test_layer_dparams_against_rebuilt_blocks():
    """SurfaceLayerBlock.dparams (Langmuir, Frumkin, past the rate cap) equals central
    differences of rebuilt blocks' rates and current at fixed state (check_block's
    contract)."""
    for model, E in ((_layer(), 0.08), (_layer(frumkin=True), 0.02), (_layer(), 1.2),
                     (_layer(), 0.02)):  # fmt: skip
        block = layers.SurfaceLayerBlock(model, LAYER_AREA_M2, LAYER_CV)
        if E > 1.0:  # past the rate cap (which follows ks here): α and ks give exactly 0
            out = solution.ParamTerms(("ET1.alpha", "ET1.ks"), block.size, 0)
            assert block.dparams(0.0, E, np.zeros(0), np.array([0.3, 0.7]), out)
            assert block._cap_moves.all() and not np.any(out.dz) and not np.any(out.current)
            continue
        rebuild = block.rebuild()
        # Frumkin's coefficients from 0 too (no interaction yet)
        keys = LAYER_KEYS + ("S.beta", "S.gamma", "S.lambda", "S.mu")
        z = np.array([0.3, 0.7])
        out = solution.ParamTerms(keys, block.size, 0)
        assert block.dparams(0.0, E, np.zeros(0), z, out)
        for q, key in enumerate(keys):
            v = rebuild.value(key)
            h = 1e-6 if key.endswith(".E0") else 1e-6 * (abs(v) or 1.0)
            terms = []
            for vv in (v + h, v - h):
                # a Frumkin key from 0: the interacting block itself (LayerRebuild keeps
                # the Langmuir law and moves only the start)
                b = layers.SurfaceLayerBlock(model.with_value(key, vv), LAYER_AREA_M2,
                                             LAYER_CV)  # fmt: skip
                tm = solution.BoundaryTerms(b.pattern, b.size)
                b.evaluate(0.0, E, np.zeros(0), z, tm, False)
                terms.append((tm.dz.copy(), tm.current))
            dz = (terms[0][0] - terms[1][0]) / (2 * h)
            di = (terms[0][1] - terms[1][1]) / (2 * h)
            scale = max(np.max(np.abs(dz)), np.max(np.abs(out.dz[q])), 1e-300)
            assert np.allclose(out.dz[q], dz, rtol=1e-5, atol=1e-6 * scale), (key, E)
            assert np.isclose(out.current[q], di, rtol=1e-5, atol=1e-12 * abs(di) + 1e-300), (
                key, E, out.current[q], di)  # fmt: skip


def _deviation_models():
    """Deviation-form layers for the dparams checks: Langmuir (also behind R_u), a chain of
    a 1- and a 2-electron couple, an E⁰ dispersion and a Marcus couple."""
    fast = surface.SurfaceCouple(E0=0.05, ks_s=DEV_KS, alpha=0.45)
    second = surface.SurfaceCouple(E0=0.12, ks_s=8.0, alpha=0.6, n=2)
    marcus = surface.SurfaceCouple(E0=0.05, ks_s=DEV_KS, lambda_eV=0.6)
    g = 1e-10
    return {
        "langmuir": surface.SurfaceModel(couples=(fast,), Gamma_mol_cm2=g),
        "ru": surface.SurfaceModel(couples=(fast,), Gamma_mol_cm2=g, Ru_ohm=100.0),
        "chain": surface.SurfaceModel(couples=(fast, second), Gamma_mol_cm2=g),
        "dispersion": surface.SurfaceModel(couples=(fast,), Gamma_mol_cm2=g, sigma_E0_V=0.03),
        "marcus": surface.SurfaceModel(couples=(marcus,), Gamma_mol_cm2=g),
    }


@pytest.mark.parametrize("name", list(_deviation_models()))
def test_deviation_dparams_against_rebuilt_blocks(name):
    """DeviationLayerBlock.dparams equals central differences of rebuilt blocks'
    rates and current at a fixed state (u, e_r) off equilibrium and off the reference: E⁰
    moves x_eq(e_r) (the offsets c), the other keys act on the law alone; the e_r row owns
    no derivative. Frumkin's coefficients from 0 (Langmuir only) against the absolute block
    at the moved value, evaluated at x = u + x_eq(e_r): the deviation form holds c fixed."""
    model = _deviation_models()[name]
    block = layers.DeviationLayerBlock(model, LAYER_AREA_M2, LAYER_CV)
    block.breakpoints(0.0, 5.0, -0.2, 0.1)  # the leg whose slope ė reads
    # σ, R_u (the core's) and Marcus λ are not the law's keys (the absolute block's neither)
    keys = tuple(
        k
        for k in model.param_keys()
        if k not in ("S.sigma_E0", "S.Ru_ohm") and not k.endswith("lambda_eV")
    )
    frumkin = tuple(k for k in keys if k in FRUMKIN_KEYS)
    assert bool(frumkin) == (name in ("langmuir", "ru"))
    rebuild = block.rebuild()
    m = block._m
    rng = np.random.default_rng(7)
    for E, er in ((0.07, 0.05), (0.02, 0.03), (0.15, 0.1)):
        u = 1e-3 * rng.standard_normal((block.law.n_sites, block.law.n_states))
        u = (u - u.mean(axis=1, keepdims=True)).ravel()  # each site still sums to 1
        z = np.concatenate([u, [er]])
        x = block._absolute(z)[0]
        out = solution.ParamTerms(keys, block.size, 0)
        assert block.dparams(1.0, E, np.zeros(0), z, out)
        for q, key in enumerate(keys):
            v = rebuild.value(key)
            h = 1e-6 if key.endswith(".E0") else 1e-6 * (abs(v) or 1.0)
            terms = []
            for vv in (v + h, v - h):
                if key in frumkin:
                    b = layers.SurfaceLayerBlock(model.with_value(key, vv), LAYER_AREA_M2,
                                                 LAYER_CV)  # fmt: skip
                    state = x
                else:
                    b = rebuild(key, vv)
                    b.breakpoints(0.0, 5.0, -0.2, 0.1)
                    state = z
                tm = solution.BoundaryTerms(b.pattern, b.size)
                b.evaluate(1.0, E, np.zeros(0), state, tm, False)
                terms.append((tm.dz[:m].copy(), tm.current))
            dz = (terms[0][0] - terms[1][0]) / (2 * h)
            di = (terms[0][1] - terms[1][1]) / (2 * h)
            assert out.dz[q, m] == 0.0, key
            scale = max(np.max(np.abs(dz)), np.max(np.abs(out.dz[q])), 1e-300)
            assert np.allclose(out.dz[q, :m], dz, rtol=1e-5, atol=1e-6 * scale), (key, E)
            assert np.isclose(out.current[q], di, rtol=1e-5, atol=1e-12 * abs(di) + 1e-300), (
                key, E, out.current[q], di)  # fmt: skip


def test_deviation_e0_derivative_keeps_a_saturated_site():
    """One couple: x_eq is a function of e − E⁰, so ∂(x_eq, x_eq')/∂E⁰ = −(x_eq', x_eq'')
    exactly, also where one state holds the site (g − Σx·g once rounded
    the dominant state's ξ to 0 at e_r 1 V, and the E⁰ column of a current read there)."""
    cpl = surface.SurfaceCouple(E0=0.0, ks_s=1e6, alpha=0.5)
    block = layers.DeviationLayerBlock(surface.SurfaceModel(couples=(cpl,)), LAYER_AREA_M2,
                                       Waveform("CV", -1.2, 1.2, 0.1))  # fmt: skip
    for e in (-1.0, 0.03, 1.0):
        xi, xi_p = block._x_eq_dE0(e, 1)
        _, xp, xpp = block._x_eq(np.array([e]))
        assert np.allclose(xi, -xp[:, 0], rtol=1e-12, atol=0), e
        assert np.allclose(xi_p, -xpp[:, 0], rtol=1e-9, atol=0), e


@pytest.mark.parametrize("key", FRUMKIN_KEYS)
def test_deviation_rebuild_starts_a_frumkin_key_from_its_equilibrium(key):
    """DeviationRebuild: a Frumkin coefficient moved from 0 rebuilds the Langmuir
    deviation block (same pattern, same offsets: electrons unchanged) started from the
    Frumkin equilibrium at the moved value, at a start far from E⁰ and at E⁰ (where the
    interaction moves it most); at the value itself, the caller's block. Every one of the
    four coefficients (not β alone)."""
    model = _layer(ks=DEV_KS)
    block = layers.DeviationLayerBlock(model, LAYER_AREA_M2, LAYER_CV)
    rebuild = block.rebuild()
    assert isinstance(rebuild, layers.DeviationRebuild)
    moved = rebuild(key, 0.05)
    assert solution._same_pattern(moved.pattern, block.pattern)
    assert np.array_equal(moved.c, block.c)
    frumkin = layers.SurfaceLayerBlock(model.with_value(key, 0.05), LAYER_AREA_M2, LAYER_CV)
    for e in (-0.2, 0.05):
        same = rebuild(key, 0.0)
        assert np.array_equal(same.initial(e, None), block.initial(e, None))
        z0 = moved.initial(e, None)
        x_eq = moved._x_eq(np.array([e]))[0][:, 0]
        assert np.allclose(z0[:-1] + x_eq, frumkin.initial(e, None), rtol=0, atol=1e-15)
        assert not np.allclose(z0, block.initial(e, None), rtol=0, atol=1e-12)
    # E⁰ moves the offsets (the rebuilt block is the deviation block at the moved E⁰)
    up = rebuild("ET1.E0", 0.06)
    assert up.model.couples[0].E0 == 0.06 and not np.array_equal(up.c, block.c)


def test_deviation_matches_the_absolute_block_on_a_fast_layer():
    """At k_s 50 s⁻¹ (k_s·t_scale ≈ 13), where differences of whole runs are too noisy
    for 1e-4 (DEV_KS), the deviation form's sensitivities equal the absolute block's (an
    independent formulation, SurfaceLayerBlock.dparams on absolute fractions) on every
    column to ≤ 1e-4 of its maximum, Frumkin's four coefficients from 0 included (the
    absolute block answers them in a run: LayerRebuild)."""
    model = _layer(ks=50.0)
    keys = LAYER_KEYS + FRUMKIN_KEYS
    _, rows = _programme(LAYER_CV)
    cols = []
    for dev in (True, False):
        _, sim = _observe(model, LAYER_CV, 0.0, deviation=dev, sens_keys=keys)
        assert sim.sens.keys == keys, sim.sens.unanswered
        cols.append(sim.sens.observe(sim, rows, "total"))
    dev, ab = cols
    err = np.max(np.abs(dev - ab), axis=0) / np.max(np.abs(ab), axis=0)
    assert np.all(err <= I2_TOL), dict(zip(keys, err))


@pytest.mark.parametrize("key", FRUMKIN_KEYS)
def test_layer_rebuild_starts_a_frumkin_key_from_its_equilibrium(key):
    """LayerRebuild: on a Langmuir layer in absolute form, a Frumkin coefficient
    moved from 0 rebuilds the Langmuir block (same pattern, same rate law, same electrons)
    started from the Frumkin equilibrium at the moved value, at a start far from E⁰ and at
    E⁰; at the value itself, the caller's block. On a layer that already interacts the key
    moves the law itself (the pattern does not change there)."""
    model = _layer(ks=SLOW_KS)
    block = layers.SurfaceLayerBlock(model, LAYER_AREA_M2, LAYER_CV)
    rebuild = block.rebuild()
    assert isinstance(rebuild, layers.LayerRebuild)
    moved = rebuild(key, 0.05)
    assert solution._same_pattern(moved.pattern, block.pattern)
    assert not moved.model.has_interactions
    assert np.array_equal(moved.e_w, block.e_w)
    frumkin = layers.SurfaceLayerBlock(model.with_value(key, 0.05), LAYER_AREA_M2, LAYER_CV)
    assert not solution._same_pattern(frumkin.pattern, block.pattern)  # why the rebuild
    for e in (-0.2, 0.05):
        assert np.array_equal(rebuild(key, 0.0).initial(e, None), block.initial(e, None))
        z0 = moved.initial(e, None)
        assert np.array_equal(z0, frumkin.initial(e, None))
        assert not np.allclose(z0, block.initial(e, None), rtol=0, atol=1e-12)
    # an interacting layer: the moved key is in the rebuilt law, the pattern unchanged
    inter = _layer(frumkin=True, ks=SLOW_KS)
    base = layers.SurfaceLayerBlock(inter, LAYER_AREA_M2, LAYER_CV)
    up = base.rebuild()(key, inter.get(key) + 0.05)
    assert up.model.get(key) == inter.get(key) + 0.05
    assert solution._same_pattern(up.pattern, base.pattern)


class _DeviationSubclass(layers.DeviationLayerBlock):
    """A subclass of the deviation form: other states or keys, so its dparams owns none."""


def test_a_block_answering_nothing_falls_back_core_keys_still_do():
    """A block whose dparams gives nothing (a subclass of the deviation layer; the deviation
    layer itself once answered nothing): its keys are unanswered with the reason
    (the fit differences them); with a solution beside a spectator block the core's keys
    are answered, and right."""
    model = _layer()
    prog, _ = _programme(LAYER_CV)
    dev = _DeviationSubclass(model, LAYER_AREA_M2, prog)
    spec = MechanismSpec("surface layer", (), ())
    el = Electrode(area_mm2=1.0)
    res = solution.simulate(spec, el, prog, numerics=NATIVE, boundary=dev,
                            sens_keys=("ET1.E0", "S.Gamma"),
                            sens_block=dev.rebuild())  # fmt: skip
    assert res.sens.keys == ()
    assert all("gives none" in why for why in res.sens.unanswered.values())


class _Spectator(solution.BlockBase):
    """One state relaxing to 0, touching nothing; its dparams as given (the probe tests)."""

    size, names = 1, ("u",)
    pattern = solution.BlockPattern.build(zz=([0], [0]))

    def __init__(self, write=None, own="X.k"):
        self.write, self.own = write, own

    def initial(self, E_start, c_bulk):
        """u(0) = 1."""
        return np.ones(1)

    def atol(self):
        """Absolute tolerance of u."""
        return np.full(1, 1e-10)

    def electrons(self, z):
        """Holds none."""
        z = np.asarray(z)
        return 0.0 if z.ndim < 2 else np.zeros(z.shape[1])

    def evaluate(self, t, E, c0, z, out, jac):
        """du/dt = −u."""
        out.dz[0], out.current = -z[0], 0.0
        if jac:
            out.zz[0] = -1.0

    def current(self, t, E, c0, z):
        """No current."""
        return 0.0, 0.0

    def dparams(self, t, E, c0, z, out):
        """Writes `write` into the row of `own` (None: gives nothing; "raise": raises)."""
        if self.write is None:
            return False
        if self.write == "raise":
            raise RuntimeError("broken block")
        if self.own in out.keys:
            out.dz[out.keys.index(self.own)] = self.write
        return True


@pytest.mark.parametrize(
    "write, why",
    [(None, "gives none"), ("raise", "raised RuntimeError"), (np.nan, "not owned")],
)
def test_probe_unowned_keys_fall_back(monkeypatch, write, why):
    """The ownership probe: a block giving nothing, raising, or writing a
    non-finite row owns no key; the core's keys are answered beside it (within I2 of the
    reference) and the run is unchanged."""
    spec = _bv()
    wave = Waveform("LSV", E_start=0.2, E_vertex=-0.1, scan_rate_V_s=0.1)
    keys = ("ET1.E0", "D.all", "X.k")
    blk = _Spectator(write)
    res = solution.simulate(spec, DISC, wave, numerics=NATIVE, boundary=blk, sens_keys=keys,
                            sens_block=lambda key, v: blk)  # fmt: skip
    plain = solution.simulate(spec, DISC, wave, numerics=NATIVE, boundary=_Spectator(write))
    assert np.array_equal(res.current, plain.current)
    assert res.sens.keys == ("ET1.E0", "D.all")
    assert why in res.sens.unanswered["X.k"]
    x = plain.x.copy()
    monkeypatch.setattr(solution, "_mesh", lambda *a, **k: x.copy())
    ends = [solution.simulate(spec.with_value("ET1.E0", 0.05 + s * 1e-4), DISC, wave,
                              numerics=REF, boundary=_Spectator(write)).current
            for s in (1, -1)]  # fmt: skip
    ref = (ends[0] - ends[1]) / 2e-4
    assert np.max(np.abs(res.sens.current[:, 0] - ref)) <= 1e-4 * np.max(np.abs(ref))


def test_a_block_key_needs_sens_block_and_one_owner():
    """A key the caller's block owns is unanswered without sens_block (no ∂z₀/∂p), and when
    the core owns it too (D.all here: not added up)."""
    spec = _bv()
    wave = Waveform("LSV", E_start=0.2, E_vertex=-0.1, scan_rate_V_s=0.1)
    res = solution.simulate(spec, DISC, wave, numerics=NATIVE, boundary=_Spectator(2.0),
                            sens_keys=("X.k", "ET1.E0"))  # fmt: skip
    assert res.sens.keys == ("ET1.E0",) and "no sens_block" in res.sens.unanswered["X.k"]
    blk = _Spectator(2.0, own="D.all")
    both = solution.simulate(spec, DISC, wave, numerics=NATIVE, boundary=blk,
                             sens_keys=("D.all",), sens_block=lambda key, v: blk)  # fmt: skip
    assert "owned by the core and by the caller's block" in both.sens.unanswered["D.all"]


def test_an_exact_hold_whose_rules_disagree_is_not_trusted(monkeypatch):
    """Two Talbot rules apart on a column's s past SENS_EXACT_TOL (of its largest |s| over
    the run's holds): that column unanswered (the fit then differences it), the others and
    the run unchanged. At a tolerance of 0 every column whose s moves fails."""
    _, plain, _, base = _base("bv-stair-sampled")
    monkeypatch.setattr(solution, "SENS_EXACT_TOL", 0.0)
    model, wave, cdl, keys, _ = CASES["bv-stair-sampled"]
    v, sim = _observe(model, wave, cdl, sens_keys=keys)
    assert sim.sens.stats["exact_failures"] > 0
    assert "Talbot" in sim.sens.unanswered["ET1.E0"]
    for key in sim.sens.keys:  # a column the check passes is the base run's
        j, j0 = sim.sens.keys.index(key), base.sens.keys.index(key)
        assert np.array_equal(sim.sens.current[:, j], base.sens.current[:, j0])
    assert np.array_equal(sim.current, plain.current)


class _HalfStart(layers.SurfaceLayerBlock):
    """A layer started half oxidised, away from its rest state (a non-rest start)."""

    def initial(self, E_start, c_bulk):
        """x = (½, ½)."""
        return np.array([0.5, 0.5])


def test_a_non_rest_start_behind_r_u_differentiates_its_t0_current(monkeypatch):
    """Behind R_u at C = 0 a start not at rest reports i(0) = (E_start − E_eff(0))/R_u:
    its R_u column at t = 0 is that drop's derivative, the rest within I2; a rest
    start's drop (held at 0) has none."""
    model = _layer(200.0)
    wave = Waveform("LSV", E_start=-0.1, E_vertex=0.2, scan_rate_V_s=0.1)
    spec = MechanismSpec("surface layer", (), (), Ru_ohm=200.0)
    el = Electrode(area_mm2=LAYER_AREA_M2 * 1e6)

    def run(ru, numerics=NATIVE, **kw):
        blk = _HalfStart(replace(model, Ru_ohm=ru), LAYER_AREA_M2, wave)
        return solution.simulate(replace(spec, Ru_ohm=ru), el, wave, numerics=numerics,
                                 boundary=blk, _kirchhoff="algebraic", **kw)  # fmt: skip

    res = run(200.0, sens_keys=("S.Ru_ohm",))
    assert res.current[0] != 0.0 and res.sens.keys == ("S.Ru_ohm",)
    ref = (run(201.0, replace(REF, rtol=1e-9)).current
           - run(199.0, replace(REF, rtol=1e-9)).current) / 2.0  # fmt: skip
    assert abs(res.sens.current[0, 0] - ref[0]) <= 1e-4 * abs(ref[0])
    assert np.max(np.abs(res.sens.current[:, 0] - ref)) <= 1e-3 * np.max(np.abs(ref))


class _Rebuild:
    """sens_block for a test block: `make(value)` builds it; `value(key)` reads it."""

    def __init__(self, make, value):
        self.make, self.v = make, value

    def value(self, key):
        """The key's value."""
        return self.v

    def __call__(self, key, value):
        """The block at `value`."""
        return self.make(value)


HOLD = 0.5  # the first hold of the two-hold programme below; _forcing acts on it only


def _forcing(mode, t, u):
    """g(t, u) of _Driven on the first hold (0 after): t, u², (u − ½)³, t·(u − ½)."""
    g = {"time": t, "square": u**2, "cube": (u - 0.5) ** 3,
         "coefficient": t * (u - 0.5)}[mode]  # fmt: skip
    return g if t < HOLD else 0.0


def _forcing_du(mode, t, u):
    """∂g/∂u."""
    g = {"time": 0.0, "square": 2 * u, "cube": 3 * (u - 0.5) ** 2,
         "coefficient": t}[mode]  # fmt: skip
    return g if t < HOLD else 0.0


class _Driven(_Spectator):
    """u' = −u + p·g(t, u) (_forcing), p = X.p at 0: affine and constant in t at p = 0, so
    its holds run exactly, but ∂f/∂p = g is not (the cube and the moving coefficient vanish with
    their symmetric differences at u = ½, where the block starts)."""

    def __init__(self, p=0.0, mode="time"):
        super().__init__()
        self.p, self.mode = p, mode

    def initial(self, E_start, c_bulk):
        """u(0) = ½ (at 1 the probe could not tell u² from its prefill)."""
        return np.full(1, 0.5)

    def evaluate(self, t, E, c0, z, out, jac):
        """u' = −u + p·g."""
        out.dz[0], out.current = -z[0] + self.p * _forcing(self.mode, t, z[0]), 0.0
        if jac:
            out.zz[0] = -1.0 + self.p * _forcing_du(self.mode, t, z[0])

    def dparams(self, t, E, c0, z, out):
        """∂u'/∂p = g."""
        if "X.p" in out.keys:
            out.dz[out.keys.index("X.p")] = _forcing(self.mode, t, z[0])
        return True


class _Pair(_Spectator):
    """Four states at ½, u' = −u + p·(u₀ − u₃)²·e₀ on the first hold: a quadratic in a
    difference the core's sign pattern leaves unchanged."""

    size, names = 4, ("u0", "u1", "u2", "u3")
    pattern = solution.BlockPattern.build(zz=(range(4), range(4)))

    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def initial(self, E_start, c_bulk):
        """Every u at ½."""
        return np.full(4, 0.5)

    def atol(self):
        """Absolute tolerance."""
        return np.full(4, 1e-10)

    def _g(self, t, z):
        """(u₀ − u₃)² on the first hold, else 0."""
        return (z[0] - z[3]) ** 2 if t < HOLD else 0.0

    def evaluate(self, t, E, c0, z, out, jac):
        """u' = −u + p·g·e₀ (the forcing's z-partials are 0 at p = 0)."""
        out.dz[:] = -z
        out.dz[0] += self.p * self._g(t, z)
        out.current = 0.0
        if jac:
            out.zz[:] = -1.0

    def dparams(self, t, E, c0, z, out):
        """∂u₀'/∂p = g."""
        if "X.p" in out.keys:
            out.dz[out.keys.index("X.p"), 0] = self._g(t, z)
        return True


@pytest.mark.parametrize("mode", ["time", "square", "cube", "coefficient", "pair"])
def test_exact_holds_refuse_a_forcing_that_is_not_affine(mode):
    """A key whose ∂f/∂p moves with t, or is not affine in y, on an exact hold: unanswered
    (not trusted), the core's keys kept."""
    spec = _bv()
    # two holds, the forcing on the first only, which starts at u = ½: there the cube and
    # the moving coefficient pass symmetric second differences and a check at y alone
    prog = Programme([(0.0, HOLD, 0.1, 0.0), (HOLD, 2 * HOLD, 0.0, 0.0)], 0.1)
    make = (lambda v: _Pair(v)) if mode == "pair" else (lambda v: _Driven(v, mode))
    res = solution.simulate(spec, DISC, prog, numerics=NATIVE, boundary=make(0.0),
                            sens_keys=("X.p", "ET1.E0"),
                            sens_block=_Rebuild(make, 0.0))  # fmt: skip
    assert res.metadata["exact_holds"]["legs"] > 0
    assert res.sens.keys == ("ET1.E0",) and "Talbot" in res.sens.unanswered["X.p"]


class _Emitter(solution.BlockBase):
    """No state; a constant flux 1e-9 mol m⁻² s⁻¹ of Ox with flux_electrons `w`."""

    size, names = 0, ()

    def __init__(self, w=1.0):
        self.pattern = solution.BlockPattern.build([0], [w])

    def initial(self, E_start, c_bulk):
        """No state."""
        return np.zeros(0)

    def atol(self):
        """No state."""
        return np.zeros(0)

    def electrons(self, z):
        """Holds none."""
        z = np.asarray(z)
        return 0.0 if z.ndim < 2 else np.zeros(z.shape[1])

    def evaluate(self, t, E, c0, z, out, jac):
        """The constant flux; its current F·w·flux."""
        out.flux[0] = 1e-9
        out.current = solution.FARADAY * self.pattern.flux_electrons[0] * 1e-9

    def current(self, t, E, c0, z):
        """F·w·flux, no slope."""
        return solution.FARADAY * self.pattern.flux_electrons[0] * 1e-9, 0.0

    def dparams(self, t, E, c0, z, out):
        """∂i/∂w for key X.w."""
        if "X.w" in out.keys:
            out.current[out.keys.index("X.w")] = solution.FARADAY * 1e-9
        return True


def test_a_key_that_moves_flux_electrons_is_unanswered():
    """flux_electrons moving with a key adds a term the sampled current's derivative does
    not carry: the key is unanswered."""
    spec = _bv()
    wave = Waveform("LSV", E_start=0.2, E_vertex=-0.1, scan_rate_V_s=0.1)
    res = solution.simulate(spec, DISC, wave, numerics=NATIVE, boundary=_Emitter(1.0),
                            sens_keys=("X.w", "ET1.E0"),
                            sens_block=_Rebuild(_Emitter, 1.0))  # fmt: skip
    assert res.sens.keys == ("ET1.E0",) and "flux_electrons" in res.sens.unanswered["X.w"]


def test_a_non_rest_start_differentiates_the_blocks_t0_current(monkeypatch):
    """The caller's part of i(0) from a start not at rest behind R_u at C = 0 (the rate
    current there) has its derivative (it once read 0)."""
    model = _layer(200.0)
    wave = Waveform("LSV", E_start=-0.1, E_vertex=0.2, scan_rate_V_s=0.1)
    el = Electrode(area_mm2=LAYER_AREA_M2 * 1e6)

    def run(ru, **kw):
        blk = _HalfStart(replace(model, Ru_ohm=ru), LAYER_AREA_M2, wave)
        return solution.simulate(MechanismSpec("l", (), (), Ru_ohm=ru), el, wave,
                                 numerics=replace(REF, rtol=1e-9), boundary=blk,
                                 _kirchhoff="algebraic", **kw)  # fmt: skip

    res = run(200.0, sens_keys=("S.Ru_ohm",))
    ref = (run(200.5).current_boundary[0] - run(199.5).current_boundary[0]) / 1.0
    assert res.current_boundary[0] != 0.0
    assert abs(res.sens.boundary[0, 0] - ref) <= 1e-4 * abs(ref)


def test_q_b_forcing_survives_a_cancelling_total(monkeypatch):
    """The caller's block's ∂i/∂p drives ∂q_B/∂p even where another part's cancels it in the
    total (the total's zero once skipped q_B too)."""
    orig = solution.TransferBlock.dparams

    def cancelling(self, t, E, c0, z, out):
        """The transfers' own rows, and −F·1e-9 on X.w (the emitter's +F·1e-9)."""
        got = orig(self, t, E, c0, z, out)
        if "X.w" in out.keys:
            out.current[out.keys.index("X.w")] -= solution.FARADAY * 1e-9
            return True
        return got

    monkeypatch.setattr(solution.TransferBlock, "dparams", cancelling)
    # X.w moves w here (a check that was missing before)
    monkeypatch.setattr(solution, "_same_pattern", lambda a, b: True, raising=False)
    spec = _bv()
    wave = Waveform("LSV", E_start=0.2, E_vertex=-0.1, scan_rate_V_s=0.1)
    res = solution.simulate(spec, DISC, wave, numerics=NATIVE, boundary=_Emitter(1.0),
                            charge=True, sens_keys=("X.w",),
                            sens_block=_Rebuild(_Emitter, 1.0))  # fmt: skip
    t = np.array([1.0, 2.0])
    q_b = res.sens.charge_at.charges(t)[1, :, 0]
    assert np.allclose(q_b, DISC.area_m2 * solution.FARADAY * 1e-9 * t, rtol=1e-6, atol=0.0)


def test_sens_block_without_value_says_so():
    """sens_block must also read a key's value (value(key)): a bare callable's keys are
    unanswered with that reason."""
    model = _layer()
    prog, _ = _programme(LAYER_CV)
    blk = layers.SurfaceLayerBlock(model, LAYER_AREA_M2, prog)
    rebuild = blk.rebuild()
    res = solution.simulate(MechanismSpec("l", (), ()), Electrode(area_mm2=10.0), prog,
                            numerics=NATIVE, boundary=blk, sens_keys=("ET1.E0",),
                            sens_block=lambda key, v: rebuild(key, v))  # fmt: skip
    assert "value(key)" in res.sens.unanswered["ET1.E0"]
