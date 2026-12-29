"""Bounded inputs and resource budgets of the public API.

Reads by descriptor (one open, a regular file, bounded bytes; symbolic links followed
only where the caller named the path), bounded YAML (size, nodes, aliases, nesting,
expansion of aliases and merges; duplicate keys refused), and aggregate budgets
(limits.Limits) raised as LimitError naming the budget and the value, from Python only.
Every refusal here happens before anything is simulated, so these tests are quick.
"""

from __future__ import annotations

import inspect
import os
import pickle
import shutil
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from _links import symlink_or_skip
from test_palmsens import _cv_measurement, _session

from echemlab import api, batch, config, io, limits, palmsens, surface
from echemlab.background import CPE
from echemlab.mechanism import from_chemistry
from echemlab.params import Acquisition, Chemistry, Electrode, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
FERRO = EXAMPLES / "synthetic_scan_rate_series"
MECH = EXAMPLES / "mechanisms" / "ece_template.yaml"
ELECTRODE = Electrode(area_mm2=1.0)
CHEM = Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2, E0=0.2)
CV = Waveform("CV", E_start=0.5, E_vertex=-0.1, scan_rate_V_s=0.1)


def _limit(exc_info, name: str) -> None:
    """The LimitError names the budget, carries the value and the maximum, and says how
    to raise it (from Python)."""
    err = exc_info.value
    assert isinstance(err, api.LimitError) and isinstance(err, ValueError)
    assert err.limit == name and err.value > err.maximum
    assert str(err).startswith(f"{name}: ") and "echemlab.api.Limits" in str(err)


# ------------------------------------------------------------------ the Limits object
def test_limits_are_positive_ints_and_api_exports_them():
    """Limits() holds the defaults; a budget is a positive int (a bool is not one);
    api.Limits / api.LimitError are limits' own classes."""
    assert api.Limits is limits.Limits and api.LimitError is limits.LimitError
    assert api.EchemLabError is limits.EchemLabError
    for bad in (0, -1, 1.5, True, "10"):
        with pytest.raises(ValueError, match="max_species"):
            api.Limits(max_species=bad)
    assert api.Limits(max_species=7).max_species == 7


def test_limit_error_pickles_with_its_fields():
    """A worker process sends a LimitError back to its parent intact."""
    err = pickle.loads(pickle.dumps(api.LimitError("max_rows", 10, 5, "lines")))
    assert (err.limit, err.value, err.maximum, err.hint) == ("max_rows", 10, 5, "lines")


def test_applied_is_context_local_and_resets():
    """limits.applied sets the budgets for a block only, and per thread."""
    small = api.Limits(max_rows=3)
    seen = {}
    with limits.applied(small):
        assert limits.current() is small
        t = threading.Thread(target=lambda: seen.setdefault("other", limits.current()))
        t.start()
        t.join()
    assert limits.current() is limits.DEFAULT and seen["other"] is limits.DEFAULT
    with pytest.raises(TypeError):
        with limits.applied({"max_rows": 3}):
            pass


# ------------------------------------------------------------------ bounded reads
def test_read_file_reads_a_regular_file_whole_and_bounds_it(tmp_path):
    """The exact bytes up to the budget; one byte more is LimitError naming the limit."""
    f = tmp_path / "a.txt"
    f.write_bytes(b"x" * 100)
    assert limits.read_file(f, 100) == b"x" * 100
    with pytest.raises(api.LimitError) as e:
        limits.read_file(f, 99)
    _limit(e, "max_file_bytes")


def test_read_file_refuses_a_folder_and_a_pipe(tmp_path):
    """Checked on the open descriptor: a folder or a FIFO is not a regular file (a FIFO
    would block a plain open; O_NONBLOCK lets the check refuse it at once)."""
    with pytest.raises((ValueError, OSError)):
        limits.read_file(tmp_path, 100)
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "pipe"
        os.mkfifo(fifo)
        with pytest.raises(ValueError, match="not a regular file"):
            limits.read_file(fifo, 100)


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="no symbolic links here")
def test_symlink_policy(tmp_path):
    """A link the caller names is followed; one found by a pattern is refused at open."""
    target = tmp_path / "real.txt"
    target.write_bytes(b"1 2\n3 4\n")
    link = tmp_path / "link.txt"
    symlink_or_skip(link, target)
    assert limits.read_file(link, 100) == target.read_bytes()
    with pytest.raises(ValueError, match="symbolic link"):
        limits.read_file(link, 100, follow_symlinks=False)
    with pytest.raises(ValueError, match="symbolic link"):
        io.read_path(link, follow_symlinks=False)


def test_text_export_budgets():
    """io.read_numeric_table: bytes, decoded characters, lines and columns, each by name."""
    text = "E\tI\n" + "".join(f"{k * 0.01}\t{k}\n" for k in range(50))
    assert len(io.read_numeric_table(text.encode())) == 50
    cases = [
        (api.Limits(max_file_bytes=100), text.encode(), "max_file_bytes"),
        (api.Limits(max_text_chars=100), text, "max_text_chars"),
        (api.Limits(max_rows=20), text, "max_rows"),
        (api.Limits(max_columns=1), text, "max_columns"),
    ]
    for budget, data, name in cases:
        with limits.applied(budget), pytest.raises(api.LimitError) as e:
            io.read_numeric_table(data)
        _limit(e, name)


def test_session_budgets():
    """palmsens.read_session: bytes, measurements, points per array, JSON nesting."""
    raw = _session([_cv_measurement(n_scans=3)])
    assert len(palmsens.read_session(raw)) == 3
    for budget, name in [
        (api.Limits(max_file_bytes=1000), "max_file_bytes"),
        (api.Limits(max_measurements=2), "max_measurements"),
        (api.Limits(max_rows=10), "max_rows"),
        (api.Limits(max_json_depth=3), "max_json_depth"),
    ]:
        with limits.applied(budget), pytest.raises(api.LimitError) as e:
            palmsens.read_session(raw)
        _limit(e, name)


def test_session_nested_past_pythons_own_limit_is_a_value_error():
    """JSON nested deeper than the interpreter's recursion limit: a ValueError by name,
    not a RecursionError."""
    raw = ("[" * 100_000 + "]" * 100_000).encode()
    with pytest.raises(ValueError, match="nested too deeply|max_json_depth"):
        palmsens.read_session(raw)


def test_load_model_path_is_bounded_and_reads_as_before(tmp_path):
    """api.load_model(path=): the hash is the text's as Path.read_text gave it (universal
    newlines: a CRLF file hashes as it always did); max_model_bytes refuses a larger file;
    a pipe is a ModelError, not a hang."""
    text = config.mechanism_to_yaml(from_chemistry(CHEM))
    crlf = tmp_path / "m.yaml"
    crlf.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    m = api.load_model(path=crlf)
    assert m.source_sha256 == api.load_model(text=crlf.read_text(encoding="utf-8")).source_sha256
    with pytest.raises(api.LimitError) as e:
        api.load_model(path=crlf, limits=api.Limits(max_model_bytes=50))
    _limit(e, "max_model_bytes")
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "pipe.yaml"
        os.mkfifo(fifo)
        with pytest.raises(api.ModelError, match="not a regular file"):
            api.load_model(path=fifo)


def test_config_text_of_the_cli_reads_as_read_text(tmp_path):
    """fit_folder.py's fit.yaml: bounded, and the same text Path.read_text gave."""
    f = tmp_path / "fit.yaml"
    f.write_bytes(b"a: 1\r\nb: 2\rc: 3\n")
    assert batch._config_text(f) == f.read_text(encoding="utf-8")
    with limits.applied(api.Limits(max_model_bytes=5)), pytest.raises(api.LimitError):
        batch._config_text(f)


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="no symbolic links here")
def test_discovery_leaves_out_links_and_files_outside_the_folder(tmp_path):
    """read.pattern from fit.yaml finds regular files inside the data folder only."""
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.txt").write_text("1 2\n")
    (tmp_path / "secret.txt").write_text("3 4\n")
    symlink_or_skip(data / "link.txt", tmp_path / "secret.txt")
    sub = tmp_path / "elsewhere"
    sub.mkdir()
    (sub / "b.txt").write_text("5 6\n")
    symlink_or_skip(data / "linked_dir", sub, target_is_directory=True)
    files, left = batch._discover(data, "*.txt")
    assert files == [data / "a.txt"]
    assert [p.name for p, _ in left] == ["link.txt"]
    files, left = batch._discover(data, "**/*.txt")
    assert files == [data / "a.txt"]  # b.txt through the linked folder: left out or unseen
    assert "link.txt" in {p.name for p, _ in left}  # (Python ≥ 3.13's ** follows no link)
    files, left = batch._discover(data, "../*.txt")
    assert files == [] and {why for _, why in left} == {"outside the data folder"}


def test_fit_one_reports_a_link_as_an_error_row(tmp_path):
    """A file swapped for a link after discovery: the open refuses it (O_NOFOLLOW), and
    fit_folder.py's row says why."""
    if not hasattr(os, "symlink"):
        pytest.skip("no symbolic links here")
    real = tmp_path / "real.txt"
    shutil.copy(FERRO / "ferro_100mVs.txt", real)
    link = tmp_path / "ferro.txt"
    symlink_or_skip(link, real)
    read = config.ReadSpec(potential=0, current=1, current_unit="A")
    cfg = config.FitConfig(chemistry=CHEM, electrode=ELECTRODE, waveform=CV, fit=["k0_cm_s"],
                           read=read)  # fmt: skip
    res = batch.fit_one(str(link), cfg)
    assert res["row"]["status"] == "error" and "symbolic link" in str(res["row"])


# ------------------------------------------------------------------ bounded YAML
def test_duplicate_keys_are_refused_merges_are_not():
    """A key twice in one mapping (top level or nested, 1 and true too) is refused; a key
    beside a `<<` merge overrides the merged one, as YAML says."""
    for text in ("a: 1\nb: 2\na: 3\n", "x:\n  y: 1\n  y: 2\n", "{1: a, true: b}"):
        with pytest.raises(ValueError, match="twice"):
            config.load_yaml(text)
    data = config.load_yaml("base: &b {x: 1, y: 2}\nc:\n  <<: *b\n  x: 5\n")
    assert data["c"] == {"x": 5, "y": 2}


def test_a_duplicate_key_in_a_model_file_is_a_model_error():
    """Through the API, a duplicate key is a ModelError (PyYAML kept the last silently)."""
    text = MECH.read_text(encoding="utf-8")
    first = next(line for line in text.splitlines() if line and not line.startswith(("#", " ")))
    with pytest.raises(api.ModelError, match="twice"):
        api.load_model(text=text + "\n" + first + "\n")


def _laughs(levels: int) -> str:
    """Nested anchors, each list holding ten aliases of the last: 10^levels nodes."""
    lines = ["a0: &a0 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]"]
    for k in range(1, levels):
        lines.append(f"a{k}: &a{k} [" + ", ".join([f"*a{k - 1}"] * 10) + "]")
    return "\n".join(lines) + "\n"


def test_alias_expansion_is_bounded_without_recursion():
    """A billion-laughs file is refused on its expanded size, before it is constructed;
    the same structure small enough loads."""
    assert config.load_yaml(_laughs(3))["a2"][0][0] == [1] * 10
    with pytest.raises(api.LimitError) as e:
        config.load_yaml(_laughs(9))
    _limit(e, "max_yaml_expanded_nodes")


def test_yaml_budgets_by_name():
    """Characters, nodes, aliases and nesting, each by name; a cycle by where it is."""
    cases = [
        (api.Limits(max_model_bytes=10), "a: [1, 2, 3, 4, 5]", "max_model_bytes"),
        (api.Limits(max_yaml_nodes=5), "a: [1, 2, 3, 4, 5]", "max_yaml_nodes"),
        (api.Limits(max_yaml_aliases=2), "a: &a 1\nb: [*a, *a, *a]", "max_yaml_aliases"),
        (api.Limits(max_yaml_depth=3), "a: [[[[1]]]]", "max_yaml_depth"),
        # nesting through aliases: each anchor one level deeper than the last
        (api.Limits(max_yaml_depth=4), "a: &a [1]\nb: &b [*a]\nc: &c [*b]\nd: [*c]",
         "max_yaml_depth"),
    ]  # fmt: skip
    for budget, text, name in cases:
        with pytest.raises(api.LimitError) as e:
            config.load_yaml(text, budget)
        _limit(e, name)
    with pytest.raises(ValueError, match="r contains itself"):
        config.load_yaml("r: &r [*r]")


def test_a_budget_cannot_come_from_the_file():
    """No key of a file changes a budget: the loader runs under the budgets in force."""
    deep = "x: " + "[" * 100 + "]" * 100 + "\n"
    for key in ("limits", "max_yaml_depth", "budgets"):
        text = f"{key}: {{max_yaml_depth: 1000}}\n" + deep
        with pytest.raises(api.LimitError) as e:
            config.load_yaml(text)
        _limit(e, "max_yaml_depth")


# ------------------------------------------------------------------ model and run budgets
def _surface_layer(**kw) -> SurfaceModel:
    return SurfaceModel(couples=(SurfaceCouple(E0=0.05),), Gamma_mol_cm2=1e-10, **kw)


def test_species_budget_in_load_model_and_simulate():
    """load_model and simulate refuse a model with more species than the budget, by name,
    before anything runs; within the budget it loads."""
    with pytest.raises(api.LimitError) as e:
        api.simulate(CHEM, CV, ELECTRODE, limits=api.Limits(max_species=1))
    _limit(e, "max_species")
    text = config.mechanism_to_yaml(from_chemistry(CHEM))
    assert api.load_model(text=text).kind == "mechanism"
    with pytest.raises(api.LimitError) as e:
        api.load_model(text=text, limits=api.Limits(max_species=1))
    _limit(e, "max_species")


def test_reactions_budget_names_the_count():
    """Two couples on a layer are two reactions: max_reactions=1 refuses them."""
    layer = SurfaceModel(couples=(SurfaceCouple(E0=0.05), SurfaceCouple(E0=0.3)),
                         Gamma_mol_cm2=1e-10)  # fmt: skip
    with pytest.raises(api.LimitError) as e:
        api.simulate(layer, CV, ELECTRODE, limits=api.Limits(max_reactions=1))
    _limit(e, "max_reactions")
    assert e.value.value == 2


def test_run_budgets_refuse_before_simulating(monkeypatch):
    """Cycles, output times, states × times and staircase steps, each by name; the
    engine is never called (it would raise if it were)."""

    def boom(*a, **k):
        raise AssertionError("the run started")

    monkeypatch.setattr(api.engine, "run", boom)
    cases = [
        (replace(CV, n_cycles=50), api.Limits(max_cycles=10), "max_cycles"),
        (CV, api.Limits(max_output_times=100), "max_output_times"),
        (CV, api.Limits(max_state_values=1000), "max_state_values"),
        (replace(CV, acquisition=Acquisition(mode="staircase", step_V=1e-6)),
         api.Limits(max_programme_legs=10_000), "max_programme_legs"),
    ]  # fmt: skip
    for wave, budget, name in cases:
        with pytest.raises(api.LimitError) as e:
            api.simulate(CHEM, wave, ELECTRODE, limits=budget)
        _limit(e, name)


def test_a_mixed_models_memory_counts_its_solution_mesh(monkeypatch):
    """A mixed model whose solution side has no bulk species (engine.as_spec refuses it
    alone): its mesh is still counted, from the model as written."""
    monkeypatch.setattr(api.mixed, "simulate", lambda *a, **k: 1 / 0)
    m = api.load_model(path=EXAMPLES / "synthetic_med_sphere_release_series" / "fit.yaml")
    assert m.kind == "mixed"
    wave = Waveform("CV", E_start=0.0, E_vertex=0.5)
    with pytest.raises(api.LimitError) as e:
        api.simulate(m, wave, ELECTRODE, limits=api.Limits(max_state_values=100_000))
    _limit(e, "max_state_values")


def test_cpe_and_surface_state_budgets(monkeypatch):
    """A CPE ladder's branches and a layer's states (dispersion nodes) by name."""
    monkeypatch.setattr(api.surface, "simulate", lambda *a, **k: 1 / 0)
    with pytest.raises(api.LimitError) as e:
        api.simulate(_surface_layer(), CV, ELECTRODE, cpe=api.ConstantPhase(5.0, 0.9),
                     limits=api.Limits(max_cpe_branches=5))  # fmt: skip
    _limit(e, "max_cpe_branches")
    with pytest.raises(api.LimitError) as e:
        api.simulate(_surface_layer(sigma_E0_V=0.1), CV, ELECTRODE,
                     limits=api.Limits(max_film_states=50))  # fmt: skip
    _limit(e, "max_film_states")


def test_series_budget_applies_to_every_point(monkeypatch):
    """A series is refused when one of its points is over budget: a switching potential
    50 V away travels 100 V, 200,000 output times."""
    monkeypatch.setattr(api.engine, "run", lambda *a, **k: 1 / 0)
    with pytest.raises(api.LimitError) as e:
        api.run_series(CHEM, CV, ELECTRODE, "W.E_vertex", [-0.1, -50.0],
                       limits=api.Limits(max_output_times=10_000))  # fmt: skip
    _limit(e, "max_output_times")


# ------------------------------------------------------------------ fit budgets
def _ferro(n: int = 2) -> list[api.Dataset]:
    """n files of the synthetic ferrocene series as Datasets."""
    out = []
    for p in sorted(FERRO.glob("*.txt"))[:n]:
        tab = io.read_numeric_table(io.read_path(p))
        rate = io.detect_scan_rate(p.read_bytes(), p.name)[0]
        E, i = tab.iloc[:, 0].to_numpy(), tab.iloc[:, 1].to_numpy()
        e0, ev, _ = io.sweep_vertices(E)
        wave = Waveform("CV", E_start=e0, E_vertex=ev, scan_rate_V_s=rate)
        out.append(api.Dataset(p.name, E, i, wave, current_unit="A"))
    return out


def test_fit_budgets_before_it_starts(monkeypatch):
    """Datasets, optimiser variables, the simulations a fit may run (the Jacobian's
    included: max_evaluations × (1 + variables) × datasets), points of a dataset."""
    monkeypatch.setattr(api._fit, "fit_sweeps", lambda *a, **k: 1 / 0)
    ds = _ferro(2)
    spec = api.FitSpec(("k0_cm_s", "E0"), ("Cdl_uF",), max_evaluations=40)
    # 2 shared variables (each C_dl is projected, R_u = 0); 40 × 3 × 2 + 2 = 242 runs
    cases = [
        (api.Limits(max_datasets=1), "max_datasets", 2),
        (api.Limits(max_optimiser_variables=1), "max_optimiser_variables", 2),
        (api.Limits(max_fit_simulations=240), "max_fit_simulations", 242),
        (api.Limits(max_rows=10), "max_rows", None),
    ]
    for budget, name, value in cases:
        with pytest.raises(api.LimitError) as e:
            api.fit(CHEM, ds, spec, ELECTRODE, limits=budget)
        _limit(e, name)
        if value is not None:
            assert e.value.value == value
    with pytest.raises(api.InputError, match="max_evaluations"):
        api.fit(CHEM, ds, replace(spec, max_evaluations=40.5), ELECTRODE)


def test_fit_counts_its_simulations_as_it_runs(monkeypatch):
    """The progress callback counts rounds × datasets, the Jacobian's rounds included, and
    stops the fit past max_fit_simulations (the up-front bound bypassed to reach it). A
    surface layer: its runs take milliseconds."""
    monkeypatch.setattr(api, "_fit_budget", lambda *a, **k: None)
    layer = _surface_layer()
    ds = []
    for v in (0.05, 0.5):
        wave = Waveform("CV", E_start=-0.4, E_vertex=0.5, scan_rate_V_s=v)
        sim = surface.simulate(layer, ELECTRODE.area_m2, wave, points_per_volt=200)
        ds.append(api.Dataset(f"v{v:g}", sim.potential, sim.current, wave, sim.time))
    spec = api.FitSpec(("S.Gamma", "ET1.E0"), max_evaluations=40, workers=1,
                       resolution_check=False)  # fmt: skip
    with pytest.raises(api.LimitError) as e:
        api.fit(layer, ds, spec, ELECTRODE, limits=api.Limits(max_fit_simulations=3))
    _limit(e, "max_fit_simulations")


def test_fit_processes_are_counted_over_concurrent_fits(monkeypatch):
    """Worker processes of the API fits running at once are bounded: a lease past the
    budget is refused by name, and a fit's lease is given back however it ends."""
    budget = api.Limits(max_fit_processes=6)
    api._lease_processes(4, budget)
    try:
        with pytest.raises(api.LimitError) as e:
            api._lease_processes(4, budget)
        _limit(e, "max_fit_processes")
        assert e.value.value == 8
    finally:
        api._release_processes(4)
    assert api._processes_in_use == 0
    monkeypatch.setattr(api._fit, "fit_sweeps", lambda *a, **k: 1 / 0)
    spec = api.FitSpec(("k0_cm_s",), workers=4)
    with pytest.raises(ZeroDivisionError):
        api.fit(CHEM, _ferro(2), spec, ELECTRODE)
    assert api._processes_in_use == 0
    with pytest.raises(api.LimitError) as e:
        api.fit(CHEM, _ferro(2), spec, ELECTRODE, limits=api.Limits(max_fit_processes=1))
    _limit(e, "max_fit_processes")
    assert api._processes_in_use == 0


def test_cpe_fit_budget_counts_the_ladder(monkeypatch):
    """A fit with a CPE capacitance counts its ladder's branches per dataset."""
    monkeypatch.setattr(api._fit, "fit_sweeps", lambda *a, **k: 1 / 0)
    spec = api.FitSpec(("k0_cm_s",), ("Cdl_uF",), capacitance=CPE(alpha=0.9))
    with pytest.raises(api.LimitError) as e:
        api.fit(CHEM, _ferro(1), spec, ELECTRODE, limits=api.Limits(max_cpe_branches=5))
    _limit(e, "max_cpe_branches")


def test_default_budgets_pass_every_shipped_model_and_data_file():
    """Valid inputs never meet a default budget: every example model that loaded before
    the budgets loads (at least 16; templates with values to fill stay ModelErrors, never a
    LimitError), and every example data file reads as a table."""
    loaded = 0
    for f in sorted(EXAMPLES.rglob("*.yaml")):
        try:
            api.load_model(path=f)
            loaded += 1
        except api.LimitError:
            raise
        except api.ModelError as exc:
            assert "fill in" in str(exc) or "no model" in str(exc), (f, exc)
    assert loaded >= 16
    data = sorted(EXAMPLES.glob("synthetic_*/*.txt"))
    assert len(data) >= 20
    for f in data:
        assert len(io.read_numeric_table(io.read_path(f))) > 10, f


# ------------------------------------------------------------------ cooperative timeout
def test_timeout_s_is_a_positive_finite_number():
    """timeout_s: None, or seconds > 0; anything else is an InputError by name."""
    for bad in (0, -1.0, float("nan"), float("inf"), True, "10"):
        with pytest.raises(api.InputError, match="timeout_s"):
            api.simulate(CHEM, CV, ELECTRODE, timeout_s=bad)


@pytest.mark.parametrize(
    "name", ["load_model", "simulate", "run_series", "fit", "calibrate", "predict_lod"]
)
@pytest.mark.parametrize("bad", [{}, {"max_species": 7}, 10])
def test_limits_of_the_wrong_type_is_an_input_error(name, bad):
    """`limits={}` must not raise a bare TypeError from any API
    function; a wrong type is an InputError (a ValueError), as for every argument, and is
    refused before the function's other arguments are read."""
    fn = getattr(api, name)
    required = [
        p.name for p in inspect.signature(fn).parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]  # fmt: skip
    args = {"text": "x"} if name == "load_model" else dict.fromkeys(required)
    with pytest.raises(api.InputError, match="limits must be an echemlab.api.Limits"):
        fn(**args, limits=bad)


def test_simulate_timeout_is_checked_before_the_run(monkeypatch):
    """A deadline already passed when the run would start: TimeoutExceededError (a
    TimeoutError), the run never started (a clock that ticks 1 s per reading)."""
    monkeypatch.setattr(api.engine, "run", lambda *a, **k: 1 / 0)
    monkeypatch.setattr(api.time, "monotonic", _Clock())
    with pytest.raises(api.TimeoutExceededError) as e:
        api.simulate(CHEM, CV, ELECTRODE, timeout_s=0.5)
    assert isinstance(e.value, TimeoutError) and e.value.stage == "before the run"
    assert e.value.elapsed_s == 1.0 and e.value.timeout_s == 0.5
    err = pickle.loads(pickle.dumps(e.value))
    assert (err.timeout_s, err.stage) == (0.5, "before the run")


def test_simulate_timeout_is_checked_after_the_run(monkeypatch):
    """The run that overran is not cut off; the deadline is noticed right after it."""
    ran = []

    def runner(kind, electrode, **kw):
        return lambda obj, wave, num: ran.append(1)

    monkeypatch.setattr(api, "_runner", runner)
    monkeypatch.setattr(api.time, "monotonic", _Clock())
    with pytest.raises(api.TimeoutExceededError) as e:
        api.simulate(CHEM, CV, ELECTRODE, timeout_s=1.5)
    assert e.value.stage == "after the run" and ran == [1]


def test_fit_timeout_is_checked_after_the_resolution_check_and_shutdown(monkeypatch):
    """fit_sweeps' resolution check and pool shutdown run after its last round: the
    deadline is checked once it returns, with the fitted values as the best point."""
    from types import SimpleNamespace

    out = SimpleNamespace(values={"E0": 0.2})
    monkeypatch.setattr(api, "_outcome", lambda *a, **k: out)
    monkeypatch.setattr(api.time, "monotonic", _Clock())
    with pytest.raises(api.TimeoutExceededError) as e:
        api.fit(CHEM, _ferro(1), api.FitSpec(("E0",)), ELECTRODE, timeout_s=0.5)
    assert e.value.stage.startswith("after the fit's resolution check")
    assert e.value.best_values == {"E0": 0.2}


class _Clock:
    """A monotonic clock that advances one second per reading."""

    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        self.t += 1.0
        return self.t


def test_series_timeout_is_checked_between_points(monkeypatch):
    """run_series checks its deadline after every point: the series stops at the first
    point read past it, and says which."""
    calls = []

    def runner(kind, electrode, **kw):
        def run(obj, wave, num):
            calls.append(wave.scan_rate_V_s)
            raise ValueError("no run here")  # a failed point; the series goes on

        return run

    monkeypatch.setattr(api, "_runner", runner)
    monkeypatch.setattr(api.time, "monotonic", _Clock())
    with pytest.raises(api.TimeoutExceededError) as e:
        api.run_series(CHEM, CV, ELECTRODE, "W.scan_rate", [0.01, 0.1, 1.0, 10.0],
                       timeout_s=1.5)  # fmt: skip
    assert e.value.stage == "after point 1 of 4" and calls == [0.01]


def test_fit_timeout_stops_between_rounds_with_the_best_point(monkeypatch):
    """fit checks its deadline at every round (fit_sweeps' progress callback): it stops
    with TimeoutExceededError holding the best point so far."""
    layer = _surface_layer()
    ds = []
    for v in (0.05, 0.5):
        wave = Waveform("CV", E_start=-0.4, E_vertex=0.5, scan_rate_V_s=v)
        sim = surface.simulate(layer, ELECTRODE.area_m2, wave, points_per_volt=200)
        ds.append(api.Dataset(f"v{v:g}", sim.potential, sim.current, wave, sim.time))
    spec = api.FitSpec(("S.Gamma", "ET1.E0"), workers=1, resolution_check=False)
    monkeypatch.setattr(api.time, "monotonic", _Clock())
    with pytest.raises(api.TimeoutExceededError) as e:
        api.fit(layer, ds, spec, ELECTRODE, timeout_s=3.5)
    assert e.value.stage.startswith("after round") and e.value.best_values
    assert set(e.value.best_values) >= {"S.Gamma", "ET1.E0"}


# ------------------------------------------------------------------ per-field validation
FRUMKIN_YAML = (EXAMPLES / "synthetic_frumkin_phase_series" / "fit.yaml").read_text("utf-8")


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("ks_s: 1000.0", "ks_s: fast", "SurfaceCouple.ks_s must be a number"),
        ("ks_s: 1000.0", "ks_s: true", "SurfaceCouple.ks_s must be a number"),
        ("ks_s: 1000.0", "ks_s: [1]", "SurfaceCouple.ks_s must be a number"),
        ("ks_s: 1000.0", "ks_s: " + "9" * 320, "SurfaceCouple.ks_s: an integer of 320 digits"),
        ("beta: 3.5", "beta: {a: 1}", "SurfaceModel.beta must be a number"),
        ("Gamma_mol_cm2: 1.0e-10", "Gamma_mol_cm2: null", "a value of the wrong kind"),
        ("  couples:\n  - E0: 0.17", "  couples: null\n  x:\n  - E0: 0.17", "cannot be read"),
    ],
)
def test_legacy_fields_are_validated_by_kind(old, new, message):
    """The legacy `surface:` reader (fuzzing found TypeErrors): a value of a kind its field
    can never hold is a ValueError naming the field, through api.load_model a ModelError."""
    assert old in FRUMKIN_YAML
    text = FRUMKIN_YAML.replace(old, new, 1)
    with pytest.raises(api.ModelError, match=message):
        api.load_model(text=text)
    with pytest.raises(ValueError):
        config.from_yaml(text)


def test_infinity_stays_legitimate_where_a_field_means_it():
    """k_s = .inf is a reversible (Nernstian) couple (surface.py): it loads."""
    text = FRUMKIN_YAML.replace("ks_s: 1000.0", "ks_s: .inf", 1)
    text = text.replace("beta: 3.5", "beta: 0.0", 1).replace("lam: 3.5", "lam: 0.0", 1)
    model = api.load_model(text=text)
    assert model.model.couples[0].ks_s == float("inf")


def test_a_bool_field_takes_true_or_false_only():
    """A mechanism's `fast` flag: 1 is not a bool (it once read as True)."""
    spec = from_chemistry(replace(CHEM, mechanism="EC", k_chem_s=1.0))
    text = config.legacy_mechanism_to_yaml(spec)
    assert "    active_form: base\n" in text
    flagged = text.replace("    active_form: base\n", "    active_form: base\n    fast: 1\n", 1)
    with pytest.raises(api.ModelError, match="must be true or false"):
        api.load_model(text=flagged)


def test_a_session_value_of_the_wrong_kind_is_a_value_error():
    """palmsens.read_session: a point that is not a mapping (fuzzing found KeyError and
    TypeError) is a ValueError by name."""
    raw = _session([_cv_measurement()]).decode("utf-16")
    bad = raw.replace('{"V": 0.0}', "{}", 1)
    with pytest.raises(ValueError, match="not a PSTrace session"):
        palmsens.read_session(bad.encode("utf-16"))


def test_a_reader_error_of_pyyaml_is_a_model_error():
    """A control character PyYAML's reader refuses (found by fuzzing: ReaderError escaped
    the loader's boundary) is a ModelError like any unreadable YAML."""
    with pytest.raises(api.ModelError, match="not a readable YAML file"):
        api.load_model(text="\x1f")


def test_a_null_where_validate_compares_a_number_is_a_model_error():
    """A network file's `values: {ET1.alpha: null}` (deep fuzzing found a TypeError in
    validate): a ModelError naming the kind of failure."""
    text = (EXAMPLES / "synthetic_swv" / "fit.yaml").read_text("utf-8")
    doc = yaml.safe_load(text)
    assert "ET1.alpha" in doc["network"]["values"]
    doc["network"]["values"]["ET1.alpha"] = None
    with pytest.raises(api.ModelError, match="wrong kind"):
        api.load_model(text=yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))


# ------------------------------------------------------------------ read and parse limits
@pytest.mark.skipif(not hasattr(os, "symlink"), reason="no symbolic links here")
def test_a_folder_swapped_for_a_link_after_discovery_is_refused(tmp_path):
    """Found as data/sub/a.txt, then `sub` replaced by a link to an outside folder:
    the read walks down from the data folder refusing links, so the outside file is not
    read (O_NOFOLLOW alone guards only the last component)."""
    data, outside = tmp_path / "data", tmp_path / "outside"
    (data / "sub").mkdir(parents=True)
    outside.mkdir()
    (data / "sub" / "a.txt").write_bytes(b"1 2\n")  # bytes: write_text gives CRLF on Windows
    (outside / "a.txt").write_bytes(b"secret 3 4\n")
    files, _ = batch._discover(data, "sub/*.txt")
    assert files == [data / "sub" / "a.txt"]
    assert limits.read_file(files[0], 100, root=data) == b"1 2\n"
    shutil.rmtree(data / "sub")
    symlink_or_skip(data / "sub", outside, target_is_directory=True)
    # POSIX walks down with dir_fd and O_NOFOLLOW ("a symbolic link"); the fallback
    # (Windows) checks the resolved path ("outside the data folder")
    walk = bool(limits._O_NOFOLLOW and limits._O_DIRECTORY and os.open in os.supports_dir_fd)
    why = "symbolic link" if walk else "outside the data folder"
    with pytest.raises(ValueError, match=why):
        limits.read_file(files[0], 100, follow_symlinks=False, root=data)
    with pytest.raises(ValueError, match="outside the data folder"):
        limits.read_file(tmp_path / "outside" / "a.txt", 100, root=data)
    token = batch._ROOT.set(str(data))
    try:
        with pytest.raises(ValueError, match=why):
            batch._bytes(files[0])
    finally:
        batch._ROOT.reset(token)


def test_a_junction_to_an_outside_folder_is_not_read(tmp_path):
    """Windows' own folder link, a directory junction, needs no privilege (a symbolic link
    does), and os.path.islink does not see it: discovery leaves out the files reached
    through one ("outside the data folder", by the resolved path), and a folder swapped for
    one after discovery is refused at the read. Only where junctions exist (Windows)."""
    _winapi = pytest.importorskip("_winapi")
    if not hasattr(_winapi, "CreateJunction"):
        pytest.skip("no directory junctions here")
    data, outside = tmp_path / "data", tmp_path / "outside"
    (data / "sub").mkdir(parents=True)
    outside.mkdir()
    (data / "sub" / "a.txt").write_bytes(b"1 2\n")
    (outside / "a.txt").write_bytes(b"secret 3 4\n")
    _winapi.CreateJunction(str(outside), str(data / "elsewhere"))
    files, left = batch._discover(data, "**/*.txt")
    assert files == [data / "sub" / "a.txt"]
    assert left == [(data / "elsewhere" / "a.txt", "outside the data folder")]
    shutil.rmtree(data / "sub")
    _winapi.CreateJunction(str(outside), str(data / "sub"))
    with pytest.raises(ValueError, match="outside the data folder"):
        limits.read_file(files[0], 100, follow_symlinks=False, root=data)
    token = batch._ROOT.set(str(data))
    try:
        with pytest.raises(ValueError, match="outside the data folder"):
            batch._bytes(files[0])
    finally:
        batch._ROOT.reset(token)


def test_lines_and_columns_are_counted_before_they_are_built():
    """The lines are counted on the text before the list of them is built, and a line
    of more fields than the budget is never tokenised in full (it is not a table row)."""
    with limits.applied(api.Limits(max_rows=1000)), pytest.raises(api.LimitError) as e:
        io.read_numeric_table(b"\n" * 5000)
    _limit(e, "max_rows")
    assert io._split("1 " * 10_000, " ", 64) == [] and io._split("1;2", ";", 64) == ["1", "2"]
    text = "E I\n" + "1 " * 5000 + "\n0.1 1\n0.2 2\n0.3 3\n"
    assert len(io.read_numeric_table(text)) == 3  # the wide line is not part of the block


def test_session_values_are_counted_before_they_are_parsed():
    """A session's JSON values (objects, arrays, items) are counted on the text first."""
    raw = ('{"measurements": [' + "{}," * 3000 + "{}]}").encode()
    with limits.applied(api.Limits(max_json_nodes=1000)), pytest.raises(api.LimitError) as e:
        palmsens.read_session(raw)
    _limit(e, "max_json_nodes")


def test_nested_merges_are_not_duplicate_keys():
    """A merge of a mapping that itself merges, used again by alias: PyYAML rewrites
    the merged node in place, which must not read as a repeated key."""
    text = "base: &b {x: 1}\nd: {<<: &c {<<: *b, x: 2}}\nc: *c\n"
    assert config.load_yaml(text) == yaml.safe_load(text)  # PyYAML's own reading of it
    with pytest.raises(ValueError, match="twice"):
        config.load_yaml("base: &b {x: 1}\nd: {<<: *b, y: 1, y: 2}\n")


def test_an_overflowing_sexagesimal_float_is_a_value_error():
    """PyYAML's sexagesimal !!float conversion overflows: a ValueError, not an
    OverflowError."""
    with pytest.raises(ValueError, match="not a readable YAML file"):
        config.load_yaml('!!float "' + ":".join(["1"] * 185) + '"')


# ------------------------------------------------------------------ run budgets
def test_a_ca_fit_is_budgeted(monkeypatch):
    """The Cottrell fit's model and data are counted too."""
    monkeypatch.setattr(api._fit, "fit_cottrell_transient", lambda *a, **k: 1 / 0)
    t = np.linspace(0.01, 1.0, 50)
    ds = api.Dataset("step", None, 1e-6 / np.sqrt(t), Waveform("CA", E_step=-0.3), t)
    spec = api.FitSpec(("D_cm2_s",))
    for budget, name in ((api.Limits(max_rows=10), "max_rows"),
                         (api.Limits(max_species=1), "max_species")):  # fmt: skip
        with pytest.raises(api.LimitError) as e:
            api.fit(CHEM, ds, spec, ELECTRODE, limits=budget)
        _limit(e, name)


def test_a_fit_counts_its_own_times(monkeypatch):
    """A dataset with more recorded times than the default grid is counted on them."""
    monkeypatch.setattr(api._fit, "fit_sweeps", lambda *a, **k: 1 / 0)
    wave = CV
    n = 9000
    t = np.linspace(0.0, 2 * 0.6 / 0.1, n)
    E = np.interp(t, [0, 6, 12], [0.5, -0.1, 0.5])
    ds = api.Dataset("d", E, np.zeros(n), wave, t)
    with pytest.raises(api.LimitError) as e:
        api.fit(CHEM, ds, api.FitSpec(("E0",)), ELECTRODE,
                limits=api.Limits(max_output_times=8000))  # fmt: skip
    _limit(e, "max_output_times")
    assert e.value.value == n


def test_projected_capacitances_are_no_variables():
    """Without R_u each C_dl is projected (no optimiser variable); behind R_u each is
    one."""
    names = ["k0_cm_s", "Cdl_uF"]
    spec = api.FitSpec(("k0_cm_s",), ("Cdl_uF",))
    m0 = api.Model.from_object(CHEM)
    m1 = api.Model.from_object(replace(CHEM, Ru_ohm=50.0))
    assert api._optimiser_variables(m0, spec, names, 200) == 1
    assert api._optimiser_variables(m1, spec, names, 200) == 201


def test_the_lease_covers_the_coupled_pool(monkeypatch):
    """Behind R_u (_fit_coupled) a Jacobian batch holds the shared column of every
    dataset, a shared Q's, and each dataset's own capacitance column: (1 + 1) × 2 + 2 = 6
    for one shared name and two datasets, with workers to spare (fit_sweeps' own batch
    would give 2)."""
    monkeypatch.setattr(api._fit, "SCIPY_COLUMN_MAP", True)
    spec = api.FitSpec(("D_cm2_s",), ("Cdl_uF",), workers=100)
    assert api._fit_processes(spec, 2, ["D_cm2_s", "Cdl_uF"]) == 6


def test_a_resolution_check_is_budgeted_at_refined_numerics(monkeypatch):
    """Simulate's resolution check reruns at a finer mesh; that run is counted."""
    monkeypatch.setattr(api.engine, "run", lambda *a, **k: 1 / 0)
    plain = api.Limits()
    sizes = []
    real = api._run_budget

    def spy(obj, kind, electrode, wave, num, times, cpe, budget):
        sizes.append(num.mesh_refine)
        return real(obj, kind, electrode, wave, num, times, cpe, budget)

    monkeypatch.setattr(api, "_run_budget", spy)
    with pytest.raises(ZeroDivisionError):
        api.simulate(CHEM, CV, ELECTRODE, resolution_check=True, limits=plain)
    assert sizes == [1.0, 2.0]


def test_the_film_grid_follows_the_first_output_time(monkeypatch):
    """A film's grid resolves the first output time after a step: counted with it."""
    layer = _surface_layer(tau_film_s=1.0)
    ca = Waveform("CA", E_step=0.3, duration_s=1.0)
    segs = api.solution._programme(ca)
    coarse = api._film_states(layer, segs, None)
    fine = api._film_states(layer, segs, np.array([0.0, 1e-9, 1.0]))
    assert fine > 5 * coarse


def test_numpy_integer_cycles_are_counted(monkeypatch):
    """n_cycles as a NumPy integer meets max_cycles like a Python int."""
    monkeypatch.setattr(api.engine, "run", lambda *a, **k: 1 / 0)
    with pytest.raises(api.LimitError) as e:
        api.simulate(CHEM, replace(CV, n_cycles=np.int64(5)), ELECTRODE,
                     limits=api.Limits(max_cycles=2))  # fmt: skip
    _limit(e, "max_cycles")


def test_algebraic_rows_count_every_species():
    """C ⇌ fast A before the transfer (test_equilibrium_rows' CE case): lumped, A and its
    fast partner are one species; as algebraic rows every species is a state, so the
    mesh is counted on the unlumped spec (strictly more species)."""
    from test_equilibrium_rows import _ce

    spec = _ce(1.0, 1e9)
    lumped = api._mesh_spec(spec, "lumped")
    algebraic = api._mesh_spec(spec, "algebraic")
    assert len(algebraic.species) == len(spec.species)
    assert len(lumped.species) < len(algebraic.species)


def test_a_malformed_cpe_stays_an_input_error(monkeypatch):
    """The budget code does not turn a malformed CPE into a raw TypeError."""
    monkeypatch.setattr(api._fit, "fit_sweeps", lambda *a, **k: 1 / 0)
    spec = api.FitSpec(("k0_cm_s",), ("Cdl_uF",), capacitance=CPE(alpha=None))
    with pytest.raises(api.InputError):
        api.fit(CHEM, _ferro(1), spec, ELECTRODE)
