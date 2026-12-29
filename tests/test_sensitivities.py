"""Forward sensitivities of the current in the native core.

`solution.simulate(..., sens_keys=)` returns ∂current/∂key at the output times
(SimResult.sens). Checked here:

- every answered column within 1e-4 of
  its maximum of a refined reference, central differences of whole runs at rtol 1e-10
  (RTOL_FLOOR), Richardson-extrapolated over two steps, with the mesh and reversible_k0
  held at the run's (the sensitivities are those of the discrete model the run integrates;
  a moved mesh would add its own change, and its node count can jump). Cases (the ids of
  CASES carry these labels): A3 (planar reversible CV on the Nernst rows, and BV), A1 (a CA
  step, BV), B5 (sphere), C (EC, and a reversible C step for kb and the bulk equilibrium's
  ∂y₀/∂p), F4 (R_u at C = 0, the algebraic E_eff row; also with the Nernst row demoted to
  index 1), F (C_dl > 0 behind R_u, ∂/∂C_dl as a mass parameter);
- two classes held to 1e-3 instead (I2_PARTIAL_TOL): the C_dl column at C_dl > 0 behind R_u (F, and
  R_u·C_dl 0.5–10 ms below), and a kinetic transfer's E⁰, k0, α beside a Nernst couple (EE).
  Sensitivities are out of step control: s is the fixed-step derivative of the steps the state's
  error chose, and on long steps where those columns change fast it reaches 1e-4–6.5e-4 (≤ 2.2e-5 at
  rtol 1e-9), still 10–100× better than the fit's forward differences;
- the run's steps with sensitivities on equal the plain run's (counts and current to the bit);
- the scope (ramps; no caller's block, …): every key reported unanswered with the reason;
  keys the core does not own likewise; a failed corrector leaves the columns unanswered;
- the blocks' dparams against rebuilt blocks (check_block's contract).

Measured (rtol 1e-8; error / column max): A3-Nernst ≤ 7.5e-6, A3-BV ≤ 2.7e-5
(α), A1 ≤ 1.5e-7, B5 ≤ 2.3e-6, C ≤ 2.0e-5, F4 ≤ 3.4e-5 (α), F at 100 Ω / 1 µF ≤ 4.5e-5;
the C_dl column 1.4e-4 (500 Ω / 1 µF), 2.6e-4 (1 kΩ / 1 µF), 1.7e-4 (1 kΩ / 10 µF); EE's
ET2 E⁰ 1.1e-4, k0 1.1e-4, α 6.5e-4.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from echemlab import engine, integrators, lumping, solution
from echemlab.mechanism import ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Chemistry, Electrode, Numerics, Waveform

EL = Electrode(area_mm2=1.0)
NATIVE = Numerics(engine="native")
REF = Numerics(engine="native", rtol=1e-10)
CV = Waveform("CV", 0.5, -0.6, 0.1)
LSV = Waveform("LSV", E_start=0.3, E_vertex=-0.3, scan_rate_V_s=0.1)
I2_TOL = 1e-4  # of each column's maximum
# the two classes partial error control leaves above I2_TOL (module docstring), of each column's
# maximum
I2_PARTIAL_TOL = 1e-3


def _spec(chem: Chemistry) -> MechanismSpec:
    """The resolved, lumped MechanismSpec engine.run gives the native core."""
    return lumping.reduce(engine.resolve(chem, None)).spec


def _ce(Ru=0.0, k0=1e-2) -> MechanismSpec:
    """P ⇌ O (reversible, K = 2.5) before O + e⁻ ⇌ R: kb is a key, and the bulk (P alone
    as made up) is equilibrated at the start, so ∂y₀/∂k ≠ 0."""
    sp = (SpeciesSpec("O", 1e-5, 0.0), SpeciesSpec("R", 1e-5, 0.0), SpeciesSpec("P", 1e-5, 1.0))
    return MechanismSpec(
        "ce", sp, (ElectronTransfer("O", "R", 0.0, 1, k0, 0.5),),
        (ChemicalStep("reversible", ("P",), ("O",), k=5.0, kb=2.0),), Ru_ohm=Ru,
    )  # fmt: skip


# name -> (spec, electrode, wave, C_dl F, keys, slow)
CASES = {
    "A3-nernst": (_spec(Chemistry()), EL, CV, 0.0, ("ET1.E0", "D.Ox", "D.Red", "S.c_mM"), True),
    "A3-bv": (
        _spec(Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2)), EL, CV, 1e-6,
        ("ET1.E0", "ET1.k0", "ET1.alpha", "D.all", "E.area_mm2", "Cdl_uF"), True,
    ),
    "A1": (
        _spec(Chemistry(kinetics="butler_volmer", k0_cm_s=1e-3)), EL,
        Waveform("CA", E_step=-0.1, duration_s=1.0), 0.0,
        ("ET1.E0", "ET1.k0", "ET1.alpha", "D.Ox", "S.c_mM"), False,
    ),
    "B5": (
        _spec(Chemistry(D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5)),
        Electrode(geometry="sphere", radius_um=10.0), LSV, 0.0,
        ("ET1.E0", "D.all", "S.c_mM"), False,
    ),
    "C-EC": (
        _spec(Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2, mechanism="EC", k_chem_s=1.0)),
        EL, CV, 0.0, ("D.Red", "ET1.E0", "ET1.alpha", "C1.k"), True,
    ),
    "C-rev": (_ce(), EL, CV, 0.0, ("C1.k", "C1.kb", "ET1.k0", "S.c_mM"), True),
    "F4": (
        _spec(Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2, Ru_ohm=500.0)), EL, CV, 0.0,
        ("ET1.E0", "ET1.k0", "ET1.alpha", "D.Ox", "S.Ru_ohm", "S.c_mM"), True,
    ),
    "F4-nernst": (_ce(Ru=300.0, k0=None), EL, CV, 0.0,
                  ("C1.kb", "ET1.E0", "S.Ru_ohm", "S.c_mM"), True),
    "F": (
        _spec(Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2, Ru_ohm=100.0)), EL, CV, 1e-6,
        ("ET1.E0", "ET1.k0", "S.Ru_ohm", "Cdl_uF", "S.c_mM"), True,
    ),
}  # fmt: skip
# F at R_u·C_dl 0.5–10 ms, where the C_dl column misses I2_TOL (a partial class)
for _ru, _cdl in ((500.0, 1e-6), (1000.0, 1e-6), (1000.0, 1e-5)):
    CASES[f"F-{_ru:g}ohm-{_cdl * 1e6:g}uF"] = (
        _spec(Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2, Ru_ohm=_ru)), EL, CV, _cdl,
        ("ET1.E0", "Cdl_uF"), True,
    )  # fmt: skip
_BASE: dict = {}


@pytest.fixture(autouse=True)
def _plain_runs_on_mass_matrix_radau(monkeypatch):
    """The plain runs these tests compare with are the sensitivity run's reference, so they
    run on its integrator: "auto" with sensitivities is always MassMatrixRadau, and a
    per-class table with BDF on a class would otherwise move the reference, not
    the subject. A no-op while the table is MassMatrixRadau everywhere."""
    monkeypatch.setattr(solution, "AUTO_INTEGRATOR", dict.fromkeys("abc", "MassMatrixRadau"))


def _i2_bound(name, key, plain):
    """The bound for a column: I2_PARTIAL_TOL for the C_dl column at C_dl > 0 behind R_u
    and for a kinetic transfer's E⁰, k0, α beside a Nernst couple, else I2_TOL."""
    spec, _, _, cdl, _, _ = CASES[name]
    if key == "Cdl_uF" and spec.Ru_ohm > 0 and cdl > 0:
        return I2_PARTIAL_TOL
    head, _, attr = key.partition(".")
    beside = bool(plain.metadata.get("nernst_rows"))  # a Nernst couple in the run
    if beside and head.startswith("ET") and attr in ("E0", "k0", "alpha"):
        if spec.transfers[int(head[2:]) - 1].k0_cm_s is not None:  # kinetic
            return I2_PARTIAL_TOL
    return I2_TOL


def _run(spec, el, wave, cdl, numerics=NATIVE, **kw):
    """One native run."""
    return solution.simulate(spec, el, wave, Cdl_F=cdl, numerics=numerics, **kw)


def _base(name):
    """(plain run, run with sensitivities) of a case, once per worker."""
    if name not in _BASE:
        spec, el, wave, cdl, keys, _ = CASES[name]
        _BASE[name] = (_run(spec, el, wave, cdl), _run(spec, el, wave, cdl, sens_keys=keys))
    return _BASE[name]


def _moved(spec, el, cdl, key, value):
    """(spec, electrode, C_dl) with one key at `value`."""
    if key == "E.area_mm2":
        return spec, replace(el, area_mm2=value), cdl
    if key == "Cdl_uF":
        return spec, el, value * 1e-6
    return spec.with_value(key, value), el, cdl


def _value(spec, el, cdl, key):
    """A key's value in its own units."""
    if key == "E.area_mm2":
        return el.area_mm2
    if key == "Cdl_uF":
        return cdl * 1e6
    return spec.get(key)


def _reference(monkeypatch, name, key, plain):
    """∂current/∂key by central differences of whole runs at RTOL_FLOOR, Richardson over
    steps h and h/2 (h 1 % of the value, 2 mV for E0), mesh and reversible_k0 frozen."""
    spec, el, wave, cdl, _, _ = CASES[name]
    x, k0 = plain.x.copy(), plain.metadata["reversible_k0_m_s"]
    monkeypatch.setattr(solution, "_mesh", lambda *a, **k: x.copy())
    monkeypatch.setattr(solution, "reversible_k0", lambda *a, **k: k0)
    v = _value(spec, el, cdl, key)
    h = 2e-3 if key.endswith(".E0") else 1e-2 * abs(v)
    fds = []
    for hh in (h, h / 2):
        ends = [_run(*_moved(spec, el, cdl, key, v + sg * hh)[:2], wave,
                     _moved(spec, el, cdl, key, v + sg * hh)[2], REF).current
                for sg in (1, -1)]  # fmt: skip
        fds.append((ends[0] - ends[1]) / (2 * hh))
    return (4 * fds[1] - fds[0]) / 3


def _i2_params():
    """(case, key) pairs, the slow ones marked."""
    out = []
    for name, (*_, keys, slow) in CASES.items():
        for key in keys:
            marks = [pytest.mark.slow] if slow else []
            out.append(pytest.param(name, key, marks=marks, id=f"{name}-{key}"))
    return out


@pytest.mark.parametrize("name, key", _i2_params())
def test_i2_extended_against_refined_differences(monkeypatch, name, key):
    """Each column within 1e-4 of its maximum of the refined
    reference (1e-3 for the two partial classes, _i2_bound); the run's steps and
    current unchanged by the sensitivities."""
    plain, sens = _base(name)
    assert np.array_equal(plain.current, sens.current)
    for c in ("nfev", "njev", "nlu", "steps"):
        assert sens.metadata["integrator"][c] == plain.metadata["integrator"][c]
    assert sens.sens.unanswered == {} and sens.sens.stats["failures"] == 0
    j = sens.sens.keys.index(key)
    ref = _reference(monkeypatch, name, key, plain)
    err = np.max(np.abs(sens.sens.current[:, j] - ref)) / np.max(np.abs(ref))
    assert err <= _i2_bound(name, key, plain), (name, key, err)


def test_a_spectator_diffusion_coefficient_has_a_zero_column():
    """D of a species the current never reads (EC's product P) gives exactly 0, not noise."""
    spec = _spec(Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2, mechanism="EC"))
    res = _run(spec, EL, LSV, 0.0, sens_keys=("D.P", "D.Ox"))
    assert not np.any(res.sens.current[:, 0])
    assert np.max(np.abs(res.sens.current[:, 1])) > 0


def test_no_keys_leaves_the_run_as_it_was():
    """sens_keys None: no Sensitivities, scipy's Radau; () gives an empty answer without
    switching the integrator (Radau pinned, whatever the default integrator is)."""
    spec = _spec(Chemistry(kinetics="butler_volmer"))
    plain = _run(spec, EL, LSV, 0.0, _integrator="Radau")
    assert plain.sens is None and plain.metadata["integrator"]["method"] == "Radau"
    empty = _run(spec, EL, LSV, 0.0, sens_keys=(), _integrator="Radau")
    assert empty.sens.keys == () and empty.sens.current.shape == (plain.time.size, 0)
    assert empty.metadata["integrator"] == plain.metadata["integrator"]
    with pytest.raises(ValueError, match="repeat"):
        _run(spec, EL, LSV, 0.0, sens_keys=("ET1.E0", "ET1.E0"))


def test_keys_the_core_does_not_own_are_reported():
    """Unowned keys, each with its reason; the others still answered."""
    marcus = _spec(Chemistry(kinetics="marcus", k0_cm_s=1e-2, lambda_eV=0.8,
                             D_ox_cm2_s=7e-6, D_red_cm2_s=5e-6))  # fmt: skip
    keys = ("ET1.lambda_eV", "ET1.alpha", "D.all", "S.Ru_ohm", "X1.k_des", "ET1.k0", "D.Q")
    res = _run(marcus, EL, LSV, 0.0, sens_keys=keys)
    assert res.sens.keys == ("ET1.k0",)
    why = res.sens.unanswered
    assert set(why) == set(keys) - {"ET1.k0"}
    assert "unequal D" in why["D.all"] and "R_u = 0" in why["S.Ru_ohm"]
    assert "no species" in why["D.Q"]
    sphere = _run(_spec(Chemistry()), Electrode(geometry="sphere", radius_um=10.0), LSV, 0.0,
                  sens_keys=("E.area_mm2",))  # fmt: skip
    assert "non-planar" in sphere.sens.unanswered["E.area_mm2"]
    ru = _run(_spec(Chemistry(kinetics="butler_volmer", Ru_ohm=200.0)), EL, LSV, 0.0,
              sens_keys=("Cdl_uF", "S.Ru_ohm"))  # fmt: skip
    assert ru.sens.keys == ("S.Ru_ohm",) and "C_dl at 0" in ru.sens.unanswered["Cdl_uF"]


class _Spectator(solution.BlockBase):
    """A block of one state that relaxes to 0 and touches nothing (the scope test)."""

    size, names = 1, ("u",)
    pattern = solution.BlockPattern.build(zz=([0], [0]))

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


class _AlgebraicSpectator(_Spectator):
    """The spectator's state on an index-1 row, 0 = −u (the scope test)."""

    @property
    def algebraic(self):
        """Index 1."""
        return np.ones(1, np.int8)


@pytest.mark.parametrize(
    "case, reason",
    [
        ("bdf", "BDF"),
        ("block_alg", "algebraic rows"),
        ("root", "Kirchhoff root"),
        ("r_p", "R_p"),
    ],
)
def test_runs_outside_the_scope_answer_nothing(case, reason):
    """Every key unanswered, with the reason, and the run as without sensitivities."""
    bv = _spec(Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2))
    kw, wave, spec = {}, LSV, bv
    if case == "bdf":
        kw["_integrator"] = "BDF"
    elif case == "block_alg":
        kw["boundary"] = _AlgebraicSpectator()
    elif case == "root":
        spec, kw["_kirchhoff"] = replace(bv, Ru_ohm=100.0), "root"
    else:
        kw["R_p_ohm"] = 1e6
    keys = ("ET1.E0", "D.Ox")
    res = _run(spec, EL, wave, 0.0, sens_keys=keys, **kw)
    plain = _run(spec, EL, wave, 0.0, **kw)
    assert res.sens.keys == () and set(res.sens.unanswered) == set(keys)
    assert all(reason in why for why in res.sens.unanswered.values())
    assert np.array_equal(res.current, plain.current)


def test_the_rest_projection_start_answers_nothing():
    """The start at rest (`solution._rest_projection`: a block alone behind R_u at
    C = 0 with R_p) moves y₀ in a way `_y0_of` does not mirror; the run is refused before
    any rebuild (a caller's block with algebraic rows, R_p), so the self-check is never
    needed."""
    from echemlab import layers
    from echemlab.surface import SurfaceCouple, SurfaceModel

    ru, rp = 1e-2, 1e3
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=float("inf")),),
                         Gamma_mol_cm2=1e-8, Ru_ohm=ru)  # fmt: skip
    wave = Waveform("CV", -0.4, 0.4, 0.1)
    spec, el = MechanismSpec("s", (), (), Ru_ohm=ru), Electrode(area_mm2=7.2)
    t = np.linspace(0.0, 16.0, 161)
    keys = ("S.Ru_ohm", "Cdl_uF")
    runs = [solution.simulate(spec, el, wave, t_eval=t, R_p_ohm=rp, **kw,
                              boundary=layers.ReversibleLayerBlock(model, 7.2e-6, wave))
            for kw in ({}, {"sens_keys": keys})]  # fmt: skip
    plain, res = runs
    assert res.potential_eff[0] == pytest.approx(-0.4 / (1.0 + ru / rp), abs=1e-12)
    assert res.sens.keys == () and set(res.sens.unanswered) == set(keys)
    # refused as a caller's block with algebraic rows (and R_p after it)
    assert all("caller's block with algebraic rows" in why for why in res.sens.unanswered.values())
    assert np.array_equal(res.current, plain.current)


def test_a_failed_corrector_leaves_its_columns_unanswered(monkeypatch):
    """hook.n_fail > 0 (the hook counts it, never stops the run): the columns are not trusted,
    so they go to the unanswered keys (the fit differences them)."""
    monkeypatch.setattr(integrators, "SENS_MAXITER", 1)  # one iteration never converges
    spec = _spec(Chemistry(kinetics="butler_volmer"))
    res = _run(spec, EL, LSV, 0.0, sens_keys=("ET1.E0",))
    assert res.sens.keys == () and res.sens.stats["failures"] > 0
    assert "did not converge" in res.sens.unanswered["ET1.E0"]


def test_a_start_state_the_rebuild_misses_is_refused(monkeypatch):
    """∂y₀/∂p is rebuilt as the core builds y₀; if the rebuild at p itself misses the core's
    start (a later change to one and not the other), no key that moves y₀ is answered; D,
    which does not, still is."""
    real = solution._CoreSens._y0_of
    monkeypatch.setattr(solution._CoreSens, "_y0_of", lambda self, spec: real(self, spec) * 1.01)
    res = _run(_spec(Chemistry()), EL, LSV, 0.0, sens_keys=("S.c_mM", "D.Ox"))
    assert res.sens.keys == ("D.Ox",) and "rebuilt" in res.sens.unanswered["S.c_mM"]
    monkeypatch.undo()
    alone = _run(_spec(Chemistry()), EL, LSV, 0.0, sens_keys=("D.Ox",))
    assert np.array_equal(res.sens.current, alone.sens.current)


def test_a_retried_leg_restarts_its_sensitivities(monkeypatch):
    """A leg that fails and is run again in its own time (_solve_local) restarts s from the
    leg's start (and its failure count: the discarded attempt's corrector failure, injected
    here, is not counted), so the answer matches the run without the retry."""
    spec = _spec(Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2))
    keys = ("ET1.E0", "D.Ox")
    ref = _run(spec, EL, CV, 0.0, sens_keys=keys)
    real, calls = solution._solve_leg, []

    def failing(*a, **k):
        """The second leg fails once, after its sensitivities have advanced."""
        sol = real(*a, **k)
        calls.append(1)
        if len(calls) == 2:
            sol.success, sol.message = False, "forced failure"
            k["sens"].n_fail += 1  # the discarded attempt's corrector failed too
        return sol

    monkeypatch.setattr(solution, "_solve_leg", failing)
    res = _run(spec, EL, CV, 0.0, sens_keys=keys)
    assert res.metadata["legs_retried"] == 1 and res.sens.keys == keys
    assert res.sens.stats["failures"] == 0
    for j in range(2):
        col = ref.sens.current[:, j]
        assert np.max(np.abs(res.sens.current[:, j] - col)) <= 1e-5 * np.max(np.abs(col))


def test_transfer_and_nernst_dparams_match_rebuilt_blocks():
    """TransferBlock (BV and Marcus: E0, k0, α) and NernstBlock (E0) answer their keys by
    name, rows equal to central differences of rebuilt blocks (check_block's contract)."""
    E, c0 = 0.03, np.array([0.7, 0.4])
    index = {"O": 0, "R": 1}
    for marcus in (False, True):
        tr = ElectronTransfer("O", "R", 0.01, 1, 2e-3, 0.4, lambda_eV=0.9 if marcus else None)

        def tb(t_):
            """The block of one transfer, labelled ET3."""
            return solution.TransferBlock((t_,), index, 60.0, labels=("ET3",))

        fd = {"ET3.E0": (lambda v: tb(replace(tr, E0=v)), tr.E0),
              "ET3.k0": (lambda v: tb(replace(tr, k0_cm_s=v)), tr.k0_cm_s)}  # fmt: skip
        if not marcus:
            fd["ET3.alpha"] = (lambda v: tb(replace(tr, alpha=v)), tr.alpha)
        err = solution.check_block(tb(tr), 0.0, E, c0, np.zeros(0), param_keys=("ET1.E0",),
                                   param_fd=fd)["dparams"]  # fmt: skip
        assert err <= 1e-6, (marcus, err)

    def nb(e0):
        """One Nernst couple, labelled ET2."""
        return solution.NernstBlock([(0, 1, e0, 1)], labels=("ET2",))

    z = np.array([1e-3])
    err = solution.check_block(nb(-0.02), 0.0, E, c0, z, param_keys=("ET1.E0",),
                               param_fd={"ET2.E0": (nb, -0.02)})["dparams"]  # fmt: skip
    assert err <= 1e-6
    both = solution.NodeZeroBlock(None, nb(-0.02))
    err = solution.check_block(both, 0.0, E, c0, z, param_fd={
        "ET2.E0": (lambda v: solution.NodeZeroBlock(None, nb(v)), -0.02)})["dparams"]  # fmt: skip
    assert err <= 1e-6


def test_a_key_whose_start_state_cannot_be_rebuilt_is_dropped_not_raised():
    """Behind R_u a moved E⁰ of one of two parallel couples leaves
    no equilibrium bulk (_at_rest): that key is unanswered, the run and the other keys go
    on."""
    sp = (SpeciesSpec("O", 1e-5, 1.0), SpeciesSpec("R", 1e-5, 0.0))
    two = MechanismSpec(
        "par", sp, (ElectronTransfer("O", "R", 0.0, 2, 1e-2, 0.5),
                    ElectronTransfer("O", "R", 0.0, 2, 2e-2, 0.5)), Ru_ohm=100.0,
    )  # fmt: skip
    plain = _run(two, EL, LSV, 1e-6)
    res = _run(two, EL, LSV, 1e-6, sens_keys=("ET1.E0", "ET1.k0"))
    assert np.array_equal(res.current, plain.current)
    assert res.sens.keys == ("ET1.k0",) and "rebuilt" in res.sens.unanswered["ET1.E0"]
    alone = _run(two, EL, LSV, 1e-6, sens_keys=("ET1.k0",))
    assert np.array_equal(res.sens.current, alone.sens.current)  # the survivor's own column


def test_r_u_given_as_an_element_is_not_the_spec_key():
    """With spec.Ru_ohm 0 and ConstantResistance(R), S.Ru_ohm would
    be the element's R under the spec's name: refused; the other keys answered."""
    from echemlab.elements import ConstantResistance

    spec = _spec(Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2))
    res = _run(spec, EL, LSV, 1e-6, resistance=ConstantResistance(100.0),
               sens_keys=("S.Ru_ohm", "ET1.E0"))  # fmt: skip
    assert res.sens.keys == ("ET1.E0",) and "element" in res.sens.unanswered["S.Ru_ohm"]


def test_only_canonical_keys_are_answered():
    """ET01.E0 names ET1 for MechanismSpec.get but not for the
    blocks, which match labels by name: it gave a zero column. Now unanswered."""
    spec = _ce()
    long_et, long_c = "ET" + "1" * 4301 + ".E0", "C" + "1" * 4301 + ".k"  # int() refuses
    odd = ("ET01.E0", "C01.k", "ET².E0", "C².k", long_et, long_c)
    res = _run(spec, EL, LSV, 0.0, sens_keys=("ET1.E0", "C1.k") + odd)
    assert res.sens.keys == ("ET1.E0", "C1.k")
    assert set(res.sens.unanswered) == set(odd)
    assert "canonical" in res.sens.unanswered["ET01.E0"]
    assert "canonical" in res.sens.unanswered["C01.k"]


def _ee_mixed() -> MechanismSpec:
    """A ⇌ B reversible (ET1, a Nernst row) then B ⇌ C Butler–Volmer (ET2): the core
    builds its TransferBlock from ET2 alone, so its labels must say ET2."""
    sp = tuple(SpeciesSpec(n, 1e-5, 1.0 if n == "A" else 0.0) for n in "ABC")
    return MechanismSpec("ee", sp, (ElectronTransfer("A", "B", 0.1, 1),
                                    ElectronTransfer("B", "C", -0.2, 1, 5e-3, 0.45)))  # fmt: skip


CASES["EE-mixed"] = (_ee_mixed(), EL, CV, 0.0, ("ET1.E0", "ET2.E0", "ET2.k0", "ET2.alpha"), True)


@pytest.mark.slow
@pytest.mark.parametrize("key", CASES["EE-mixed"][4])
def test_i2_a_nernst_row_beside_a_kinetic_transfer(monkeypatch, key):
    """EE with ET1 on the Nernst row and ET2 kinetic: each key reaches its own block (a
    mislabelled one is O(1) off). ET1.E0 meets I2's 1e-4; ET2's columns are a partial
    class, held to 1e-3 (E⁰ 1.1e-4, k0 1.1e-4, α 6.5e-4; unchanged with exact dense
    collocation solves: the fixed-step derivative on steps the A/B wave sets)."""
    plain, sens = _base("EE-mixed")
    assert sens.metadata["nernst_rows"] == [{"ox": "A", "red": "B"}]
    j = sens.sens.keys.index(key)
    ref = _reference(monkeypatch, "EE-mixed", key, plain)
    err = np.max(np.abs(sens.sens.current[:, j] - ref)) / np.max(np.abs(ref))
    bound = _i2_bound("EE-mixed", key, plain)
    assert bound == (I2_TOL if key == "ET1.E0" else I2_PARTIAL_TOL)
    assert err <= bound, (key, err)


class _Decay(_Spectator):
    """du/dt = −k·u with the fit key X1.k (a caller's block with dparams)."""

    def __init__(self, k=2.0):
        self.k = k

    def evaluate(self, t, E, c0, z, out, jac):
        """du/dt = −k·u."""
        out.dz[0], out.current = -self.k * z[0], 0.0
        if jac:
            out.zz[0] = -self.k

    def dparams(self, t, E, c0, z, out):
        """∂(du/dt)/∂k = −u."""
        if "X1.k" not in out.keys:
            return False
        out.dz[out.keys.index("X1.k"), 0] = -z[0]
        return True


def test_dparams_past_the_cap_outside_the_table_and_in_a_composite():
    """BV past the exponent cap (α's row exactly 0 there: the capped factor
    no longer depends on α; E⁰'s = −∂/∂E), Marcus outside its table (clamped: 0), and the
    composite with a caller's part whose own key and the Nernst row's key both land, an
    alien row left as it was."""
    index = {"O": 0, "R": 1}
    c0 = np.array([0.7, 0.4])
    tr = ElectronTransfer("O", "R", 0.0, 1, 2e-3, 0.4)
    blk = solution.TransferBlock((tr,), index, 60.0, labels=("ET1",))
    keys = ("ET1.E0", "ET1.alpha", "ET1.k0")
    for E in (4.0, -4.0):  # (1 − α)·nf·E and α·nf·E past EXP_CAP = 60
        out = solution.ParamTerms(keys, 0, 2)
        assert blk.dparams(0.0, E, c0, np.zeros(0), out)
        assert out.current[1] == 0.0 and np.all(out.flux[1] == 0.0)
        _, di = blk.current(0.0, E, c0, np.zeros(0))
        assert out.current[0] == pytest.approx(-di, rel=1e-12, abs=0.0)
    marcus = solution.TransferBlock((replace(tr, lambda_eV=0.5),), index, 5.0, labels=("ET1",))
    out = solution.ParamTerms(("ET1.E0",), 0, 2)
    assert marcus.dparams(0.0, 1.0, c0, np.zeros(0), out)  # η = 39 kT > 5 kT: clamped
    assert out.current[0] == 0.0
    user, nb = _Decay(), solution.NernstBlock([(0, 1, -0.02, 1)], labels=("ET2",))
    both = solution.NodeZeroBlock(user, nb)
    z = np.array([0.3, 1e-3])
    out = solution.ParamTerms(("alien", "X1.k", "ET2.E0"), 2, 2)
    out.dz[0] = out.flux[0] = np.nan
    out.current[0] = np.nan
    assert both.dparams(0.0, 0.01, c0, z, out)
    assert (
        np.all(np.isnan(out.dz[0])) and np.all(np.isnan(out.flux[0])) and np.isnan(out.current[0])
    )
    assert out.dz[1, 0] == -0.3 and out.dz[1, 1] == 0.0
    own = solution.ParamTerms(("ET2.E0",), 1, 2)
    nb.dparams(0.0, 0.01, c0, z[1:], own)
    assert out.dz[2, 1] == own.dz[0, 0] != 0.0 and out.dz[2, 0] == 0.0


def test_a_leg_in_pieces_and_outputs_named_by_leg(monkeypatch):
    """A leg integrated in pieces joins the pieces' s(t) (every leg split in
    two here, as a block's breakpoints would); an output at the vertex named to the leg
    that ends there (out_legs) reads the left limit, which the default vertex rule reads
    too."""
    spec = _spec(Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2))
    keys = ("ET1.E0", "D.Ox")
    ref = _run(spec, EL, CV, 0.0, sens_keys=keys)
    real = solution._leg_pieces

    def halves(blocks, t0, t1, e0, slope):
        """Each leg as two pieces, no step limit."""
        mid = 0.5 * (t0 + t1) + 1e-3  # not an output time
        return [(t0, mid, np.inf), (mid, t1, np.inf)] if real(blocks, t0, t1, e0, slope) else []

    monkeypatch.setattr(solution, "_leg_pieces", halves)
    split = _run(spec, EL, CV, 0.0, sens_keys=keys)
    for r in (ref, split):  # nothing dropped: the comparisons below are not vacuous
        assert r.sens.keys == keys and not r.sens.unanswered and r.sens.stats["failures"] == 0
    scale = np.max(np.abs(ref.sens.current), axis=0)
    assert np.all(np.max(np.abs(split.sens.current - ref.sens.current), axis=0) <= 1e-5 * scale)
    monkeypatch.undo()
    t = np.linspace(0.0, 22.0, 441)  # the vertex at 11 s is t[220]
    legs = (t > 11.0).astype(int)  # the vertex named to the first leg (left limit)
    left = _run(spec, EL, CV, 0.0, t_eval=t, out_legs=legs, sens_keys=keys)
    dflt = _run(spec, EL, CV, 0.0, t_eval=t, sens_keys=keys)
    k = 220
    for r in (left, dflt):
        assert r.sens.keys == keys and not r.sens.unanswered and r.sens.stats["failures"] == 0
    assert left.out_legs[k] == 0 and dflt.out_legs[k] == 1
    assert np.all(np.abs(left.sens.current[k] - dflt.sens.current[k]) <= 1e-4 * scale)
