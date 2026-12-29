"""The core's integrators: scipy's Radau (default), scipy's BDF, the vendored
MassMatrixRadau, the vector rtol and the counts the benchmark reads.

Checked here: an unknown integrator is refused; every run records its integrator's counts
(`metadata["integrator"]`, summed over legs); MassMatrixRadau at M = I is scipy's Radau
through the core step for step (same counts, the same currents to round-off, the vendored
dense output read by the charge reader); BDF meets the closed forms the default preset
meets (Randles–Ševčík for a reversible CV, Cottrell for a step; the whole suite also runs
under `--integrator BDF`); the E_eff row's own rtol (`solution.EEFF_RTOL`) routes the run to
the vendored Radau. The benchmark harness runs one row per integrator.
"""

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from conftest import requires_benchmarks

from echemlab import engine, solution
from echemlab.params import Chemistry, Electrode, Numerics, Waveform

EL = Electrode(area_mm2=1.0)
AREA = 1e-6  # m²
NATIVE = Numerics(engine="native")
CV = Waveform("CV", 0.5, -0.6, 0.1)  # the reversible CV of test_core_weights.py
F = solution.FARADAY
REV = Chemistry(D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5)  # reversible, 1 mM Ox, D 1e-9 m²/s


def _rs_peak(D_m2_s=1e-9, c=1.0, v=0.1):
    """Randles–Ševčík peak of a reversible one-electron reduction (A), χ_p = 0.4463."""
    return 0.4463 * F * AREA * c * math.sqrt(F * v * D_m2_s / (solution.GAS_CONSTANT * 298.15))


def test_unknown_integrator_is_refused():
    """`_integrator` takes INTEGRATORS only."""
    with pytest.raises(ValueError, match="_integrator"):
        solution.simulate(engine.as_spec(Chemistry()), EL, CV, numerics=NATIVE,
                          _integrator="LSODA")  # fmt: skip


@pytest.mark.parametrize("name", solution.INTEGRATORS)
def test_every_integrator_records_its_counts_and_meets_randles_sevcik(name):
    """The reversible CV of test_core_weights.py on each integrator: counts recorded and
    positive, accepted steps fewer than RHS calls, and the cathodic peak at Randles–Ševčík
    within 1e-3 (the closed form's three printed digits; the 5e-5 check against χ_p's exact
    value is in test_core_weights.py, and in a whole-suite run under `--integrator BDF`)."""
    sim = solution.simulate(engine.as_spec(REV), EL, CV, numerics=NATIVE, _integrator=name)
    got = sim.metadata["integrator"]
    # "Radau" runs the vendored class with the Nernst row (algebraic rows), "auto"
    # always; BDF has none and keeps the k₀ stand-in
    assert got["method"] == ("MassMatrixRadau" if name in ("Radau", "auto") else name)
    assert got["requested"] == name
    assert ("nernst_rows" in sim.metadata) == (name != "BDF")
    assert 0 < got["steps"] < got["nfev"] and got["njev"] > 0 and got["nlu"] > 0
    assert abs(-sim.current.min() / _rs_peak() - 1) <= 1e-3


def test_mass_matrix_radau_at_identity_is_scipy_radau_through_the_core(monkeypatch):
    """M = I, scalar rtol: the vendored copy repeats scipy's Radau step for step (the
    sentinel of test_integrators.py, here through the core: a CV behind R_u with C_dl and
    the charge rows). Same counts, currents equal to round-off, and the charge reader keeps
    its lean form on the vendored dense output (same layout). The Jacobian age cap is off:
    it reaches the two another way (the vendored copy's option, scipy's leg in pieces)."""
    monkeypatch.setattr(solution, "JAC_MAX_AGE_V", None)
    chem = Chemistry(kinetics="butler_volmer", k0_cm_s=0.01, Ru_ohm=500.0)
    spec = engine.as_spec(chem)
    runs = {
        name: solution.simulate(
            spec, EL, CV, None, 1e-7, NATIVE, charge=True, _integrator=name
        )  # fmt: skip
        for name in ("Radau", "MassMatrixRadau")
    }
    a, b = runs["Radau"], runs["MassMatrixRadau"]
    for key in ("nfev", "njev", "nlu", "steps"):
        assert a.metadata["integrator"][key] == b.metadata["integrator"][key], key
    scale = np.abs(a.current).max()
    np.testing.assert_allclose(b.current, a.current, rtol=0, atol=1e-12 * scale)
    np.testing.assert_allclose(b.charge_at(b.time), a.charge_at(a.time), rtol=0,
                               atol=1e-12 * np.abs(a.charge_at(a.time)).max())  # fmt: skip
    assert all(d.lean for d in b.charge_at.dense)


def test_bdf_meets_cottrell_on_a_step():
    """The Cottrell case of test_core_weights.py (planar, 1 mM, D 1e-5 cm²/s) on BDF at the
    default preset: within its 5e-5 on [0.01, 1] s (measured 2.4e-6 on Radau)."""
    spec = engine.as_spec(REV)
    wave = Waveform("CA", E_step=-0.5, duration_s=1.0)
    t = np.linspace(0.0, 1.0, 1001)
    sim = solution.simulate(spec, EL, wave, t, numerics=NATIVE, _integrator="BDF")
    late = t >= 0.01
    cottrell = -F * AREA * 1.0 * np.sqrt(1e-9 / (np.pi * t[late]))
    assert np.max(np.abs(sim.current[late] / cottrell - 1)) <= 5e-5


def test_eeff_row_rtol_routes_to_the_vendored_radau(monkeypatch):
    """EEFF_RTOL (a fraction of the core's rtol, None by default) gives the E_eff row its
    own rtol through the vendored Radau's vector rtol. The run changes method and stays
    within the default accuracy of the plain run (1e-5 of i_p); the measured gain (≤ 2.6×
    on a fast layer, none on a slow one) did not justify a default."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_kirchhoff_row import LayerBlock

    from echemlab.mechanism import MechanismSpec

    spec = MechanismSpec("no solution", (), (), Ru_ohm=147.0)
    wave = Waveform("CV", -0.3, 0.3, 0.1)
    t = np.linspace(0, 12, 601)
    plain = solution.simulate(spec, Electrode(area_mm2=7.07), wave, t, 1e-6, NATIVE,
                              boundary=LayerBlock(1e3, 1e-6), _integrator="Radau")  # fmt: skip
    # a block with states runs the vendored copy for its Newton floor
    assert plain.metadata["integrator"]["method"] == "MassMatrixRadau"
    monkeypatch.setattr(solution, "EEFF_RTOL", 1e-2)
    own = solution.simulate(spec, Electrode(area_mm2=7.07), wave, t, 1e-6, NATIVE,
                            boundary=LayerBlock(1e3, 1e-6), _integrator="Radau")  # fmt: skip
    assert own.metadata["integrator"]["method"] == "MassMatrixRadau"
    ip = np.abs(plain.current).max()
    assert np.max(np.abs(own.current - plain.current)) <= 1e-5 * ip
    assert own.metadata["integrator"]["nfev"] != plain.metadata["integrator"]["nfev"]


def test_session_integrator_option_sets_the_default(request):
    """conftest's --integrator sets simulate's default for the session; auto
    unless the session asked for another, and a run without `_integrator` records
    it as its request."""
    name = request.config.getoption("--integrator")
    assert solution.simulate.__kwdefaults__["_integrator"] == name
    sim = solution.simulate(engine.as_spec(REV), EL, CV, numerics=NATIVE)
    assert sim.metadata["integrator"]["requested"] == name
    assert sim.metadata["integrator"]["method"] == (
        "MassMatrixRadau" if name in ("auto", "Radau") else name)  # fmt: skip


# ------------------------------------------------------------ "auto", the default
def _code_default(fn) -> str:
    """The `_integrator` default written in `fn`'s source (conftest rewrites
    __kwdefaults__ for a session, so the shipped default is read from the code)."""
    import ast
    import inspect
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    args = tree.body[0].args
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        if arg.arg == "_integrator":
            return ast.literal_eval(default)
    raise AssertionError("no _integrator keyword")


def test_auto_is_the_shipped_default():
    """The code's default is "auto" (the shipped option), and conftest's
    --integrator defaults to it, so a plain session runs what users run."""
    assert _code_default(solution.simulate) == "auto"
    conftest = (Path(__file__).resolve().parent / "conftest.py").read_text(encoding="utf-8")
    assert 'default="auto"' in conftest


PER_CLASS = {"a": "MassMatrixRadau", "b": "MassMatrixRadau", "c": "BDF"}


def test_resolve_integrator():
    """auto → the shipped table's integrator of the class (BDF on (c)),
    refused before the class is known; every other name is itself; an unknown one is
    refused."""
    assert solution.AUTO_INTEGRATOR == PER_CLASS
    for cls, name in PER_CLASS.items():
        assert solution.resolve_integrator("auto", classify=lambda c=cls: c) == name
    with pytest.raises(NotImplementedError, match="per class"):
        solution.resolve_integrator("auto")
    for name in ("Radau", "BDF", "MassMatrixRadau"):
        assert solution.resolve_integrator(name) == name
    with pytest.raises(ValueError, match="_integrator"):
        solution.resolve_integrator("LSODA")


def test_a_per_class_auto_needs_the_class(monkeypatch):
    """A table that differs per class is never half-applied: resolve_integrator without the
    class refuses it; with one table for every class the class is not even asked."""
    monkeypatch.setattr(solution, "AUTO_INTEGRATOR", PER_CLASS)
    with pytest.raises(NotImplementedError, match="per class"):
        solution.resolve_integrator("auto")
    assert solution.resolve_integrator("auto", classify=lambda: "c") == "BDF"
    assert solution.resolve_integrator("auto", classify=lambda: "a") == "MassMatrixRadau"
    # BDF answers no sensitivities
    assert solution.resolve_integrator("auto", lambda: "c", sensitivities=True) == (
        "MassMatrixRadau"
    )
    monkeypatch.setattr(solution, "AUTO_INTEGRATOR", dict.fromkeys("abc", "MassMatrixRadau"))

    def never():
        raise AssertionError("classified under a uniform table")

    assert solution.resolve_integrator("auto", classify=never) == "MassMatrixRadau"


@pytest.mark.parametrize("cls", ["a", "b", "c"])
def test_per_class_auto_judges_the_class_before_bdf(monkeypatch, cls):
    """With BDF on class (c), auto judges the class as MassMatrixRadau builds the run, so a
    class (a) run keeps its Nernst rows on MassMatrixRadau (not BDF's BV stand-in), (b)
    stays there too, and only (c) runs BDF. Each run records the class it was built as, and
    a (c) run with sensitivities stays on MassMatrixRadau."""
    monkeypatch.setattr(solution, "AUTO_INTEGRATOR", PER_CLASS)
    sim = _class_runs()[cls](_integrator="auto")
    meta = sim.metadata["integrator"]
    assert meta["requested"] == "auto" and meta["class"] == cls
    assert meta["method"] == ("BDF" if cls == "c" else "MassMatrixRadau")
    if cls == "a":
        assert "nernst_rows" in sim.metadata
    if cls == "c":
        spec = engine.as_spec(Chemistry(kinetics="butler_volmer", k0_cm_s=0.01, Ru_ohm=500.0))
        sens = solution.simulate(spec, EL, CV, None, 1e-7, numerics=NATIVE,
                                 sens_keys=("ET1.k0",), _integrator="auto")  # fmt: skip
        assert sens.metadata["integrator"]["method"] == "MassMatrixRadau"
        assert sens.sens.keys == ("ET1.k0",)


def _more_class_runs():
    """Models whose class turns on the path, beside _class_runs: (a) C = 0 behind R_u (the
    algebraic E_eff row of a current function); (c) a blank with R_p behind R_u (charge rows
    only), the BV CV without R_u."""
    from echemlab.mechanism import MechanismSpec

    bv = Chemistry(kinetics="butler_volmer", k0_cm_s=0.01)
    blank = MechanismSpec("blank", (), (), Ru_ohm=300.0)
    blank_cv = Waveform("CV", 0.2, -0.3, 0.1)
    return {
        "a: C = 0 behind R_u": ("a", lambda **kw: solution.simulate(
            engine.as_spec(replace(bv, Ru_ohm=500.0)), EL, CV, numerics=NATIVE, **kw)),
        "c: blank with R_p": ("c", lambda **kw: solution.simulate(
            blank, EL, blank_cv, None, 1.4e-6, NATIVE, R_p_ohm=1e4, charge=True, **kw)),
        "c: BV without R_u": ("c", lambda **kw: solution.simulate(
            engine.as_spec(bv), EL, CV, numerics=NATIVE, **kw)),
    }  # fmt: skip


@pytest.mark.parametrize("name", list(_more_class_runs()))
def test_model_class_is_the_runs_own(name):
    """_model_class (no integration) gives the class the run records on MassMatrixRadau,
    for models whose class the path decides."""
    cls, run = _more_class_runs()[name]
    sim = run(_integrator="MassMatrixRadau")
    assert sim.metadata["integrator"]["class"] == cls


def test_a_row_with_its_own_rtol_is_class_b(monkeypatch):
    """The E_eff row's own rtol (EEFF_RTOL, a vector rtol) makes a class (c) run (b): it
    needs the vendored Radau, and a per-class auto keeps it there."""
    monkeypatch.setattr(solution, "EEFF_RTOL", 0.1)
    monkeypatch.setattr(solution, "AUTO_INTEGRATOR", PER_CLASS)
    sim = _class_runs()["c"](_integrator="auto")
    assert sim.metadata["integrator"]["class"] == "b"
    assert sim.metadata["integrator"]["method"] == "MassMatrixRadau"


def _class_runs():
    """One model per class of solution.AUTO_INTEGRATOR (its keys "a", "b", "c"): (a) a
    reversible CV (Nernst row), (b) a layer block with states behind R_u and C_dl, (c) a BV
    CV behind R_u with C_dl."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_kirchhoff_row import LayerBlock

    from echemlab.mechanism import MechanismSpec

    bv = engine.as_spec(Chemistry(kinetics="butler_volmer", k0_cm_s=0.01, Ru_ohm=500.0))
    layer = MechanismSpec("no solution", (), (), Ru_ohm=147.0)
    wave = Waveform("CV", -0.3, 0.3, 0.1)
    t = np.linspace(0, 12, 601)
    return {
        "a": lambda **kw: solution.simulate(engine.as_spec(REV), EL, CV, numerics=NATIVE,
                                            **kw),
        "b": lambda **kw: solution.simulate(layer, Electrode(area_mm2=7.07), wave, t, 1e-6,
                                            NATIVE, boundary=LayerBlock(1e3, 1e-6), **kw),
        "c": lambda **kw: solution.simulate(bv, EL, CV, None, 1e-7, NATIVE, charge=True,
                                            **kw),
    }  # fmt: skip


@pytest.mark.parametrize("cls", ["a", "b", "c"])
def test_auto_runs_the_tables_integrator_in_every_class(cls):
    """auto runs the vendored copy in classes (a) and (b) and BDF in (c), records
    "auto" and the method, and is that integrator asked by name bit for bit (same resolved
    run)."""
    run = _class_runs()[cls]
    name = PER_CLASS[cls]
    auto = run(_integrator="auto")
    own = run(_integrator=name)
    assert auto.metadata["integrator"]["requested"] == "auto"
    assert auto.metadata["integrator"]["method"] == name
    assert own.metadata["integrator"]["requested"] == name
    for key in ("method", "nfev", "njev", "nlu", "steps"):
        assert auto.metadata["integrator"][key] == own.metadata["integrator"][key], key
    np.testing.assert_array_equal(auto.current, own.current)
    if cls == "a":
        assert "nernst_rows" in auto.metadata


def test_explicit_radau_and_bdf_are_honoured_on_class_c(monkeypatch):
    """A pinned "Radau" still runs scipy's on class (c) (same counts as auto, currents to
    round-off: the sentinel that MassMatrixRadau at M = I is scipy's Radau), and "BDF" runs
    scipy's BDF; each records its request. The Jacobian age cap is off for the sentinel (it
    reaches the two another way)."""
    monkeypatch.setattr(solution, "JAC_MAX_AGE_V", None)
    run = _class_runs()["c"]
    auto, radau, bdf = run(), run(_integrator="Radau"), run(_integrator="BDF")
    assert radau.metadata["integrator"]["method"] == "Radau"
    assert radau.metadata["integrator"]["requested"] == "Radau"
    assert bdf.metadata["integrator"]["method"] == "BDF"
    assert bdf.metadata["integrator"]["requested"] == "BDF"
    if solution.simulate.__kwdefaults__["_integrator"] == "auto":  # auto resolves class (c) to BDF
        assert auto.metadata["integrator"]["method"] == "BDF"
        np.testing.assert_array_equal(auto.current, bdf.current)
    mmr = run(_integrator="MassMatrixRadau")
    for key in ("nfev", "njev", "nlu", "steps"):
        assert mmr.metadata["integrator"][key] == radau.metadata["integrator"][key]
    scale = np.abs(radau.current).max()
    np.testing.assert_allclose(mmr.current, radau.current, rtol=0, atol=1e-12 * scale)


def test_auto_answers_sensitivities_on_class_c():
    """Sensitivities need the vendored Radau (BDF answers none): under auto a class (c) run
    answers its keys on MassMatrixRadau (its plain run is on BDF), with the counts of
    MassMatrixRadau's plain run (the fit's counted ρ reads them)."""
    spec = engine.as_spec(Chemistry(kinetics="butler_volmer", k0_cm_s=0.01, Ru_ohm=500.0))
    auto = solution.simulate(spec, EL, CV, None, 1e-7, numerics=NATIVE, _integrator="auto")
    assert auto.metadata["integrator"]["method"] == "BDF"
    plain = solution.simulate(spec, EL, CV, None, 1e-7, numerics=NATIVE,
                              _integrator="MassMatrixRadau")  # fmt: skip
    sens = solution.simulate(spec, EL, CV, None, 1e-7, sens_keys=("ET1.k0",), numerics=NATIVE,
                             _integrator="auto")  # fmt: skip
    assert sens.sens is not None and sens.sens.keys == ("ET1.k0",)
    assert np.max(np.abs(sens.sens.current)) > 0
    for key in ("method", "nfev", "njev", "nlu", "steps"):
        assert sens.metadata["integrator"][key] == plain.metadata["integrator"][key], key
    bdf = solution.simulate(spec, EL, CV, None, 1e-7, numerics=NATIVE, sens_keys=("ET1.k0",),
                            _integrator="BDF")  # fmt: skip
    assert bdf.sens.keys == ()


@pytest.mark.parametrize("factor", [math.nan, math.inf, 0.0, -1.0, 1e9])
def test_eeff_rtol_is_checked(monkeypatch, factor):
    """EEFF_RTOL is checked as a block's rtol() is: NaN became the
    floor (1e-10) silently, inf or a factor of 1e9 an rtol ≥ 1."""
    monkeypatch.setattr(solution, "EEFF_RTOL", factor)
    spec = engine.as_spec(Chemistry(kinetics="butler_volmer", k0_cm_s=0.01, Ru_ohm=100.0))
    with pytest.raises(ValueError, match="EEFF_RTOL"):
        solution.simulate(spec, EL, CV, None, 1e-7, NATIVE, _integrator="Radau")


@requires_benchmarks("p_rows.py", "_counts.py")
@pytest.mark.parametrize("flag", ["--repeat", "--repeat-fits"])
def test_benchmark_refuses_a_repeat_below_one(flag):
    """--repeat 0 reached statistics.median([]) after the setup;
    argparse refuses it first."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "benchmarks" / "p_rows.py"
    spec = importlib.util.spec_from_file_location("p_rows", path)
    p_rows = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p_rows)
    with pytest.raises(SystemExit):
        p_rows.main([flag, "0", "--rows", "P-4"])
