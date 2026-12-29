"""Property-based fuzzing of the untrusted-input boundary: api.load_model and the
data readers.

The contract (manual 15.6): whatever a model file holds, api.load_model returns a
validated Model or raises one of the API's own errors (EchemLabError: ModelError,
LimitError); whatever bytes a data file holds, io.read_numeric_table and
palmsens.read_session return a table or curves, or raise ValueError (LimitError is one).
Never a TypeError, KeyError, AttributeError, OverflowError or a hang. The model files are
fuzzed by structure: every shipped example that loads is a seed, one of its values is
replaced (by None, a bool, a huge or non-finite number, text, a list, a mapping) or one of
its keys removed, and the file written back. A model that still loads must also pass the
run budgets' counting (api._run_budget) without an error of another kind.

Infinity stays legitimate where a field means it (a reversible surface couple's k_s =
.inf, surface.py): the test asks only that the outcome be a model or a named refusal.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from test_palmsens import _cv_measurement, _session

from echemlab import api, config, io, palmsens
from echemlab.params import Electrode, Waveform

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
# 150 examples per test, the same ones each run (derandomize: a quick suite that does not
# flake); ECHEMLAB_FUZZ_EXAMPLES=2000 runs a deeper, random search locally
_DEEP = int(os.environ.get("ECHEMLAB_FUZZ_EXAMPLES", "0"))
FUZZ = settings(
    max_examples=_DEEP or 150,
    deadline=None,
    derandomize=not _DEEP,
    suppress_health_check=[HealthCheck.too_slow],
)
CV = Waveform("CV", E_start=0.5, E_vertex=-0.1, scan_rate_V_s=0.1)


def _seeds() -> list[tuple[str, object]]:
    """(name, parsed YAML) of every shipped example file that loads as a model."""
    out = []
    for f in sorted(EXAMPLES.rglob("*.yaml")):
        text = f.read_text(encoding="utf-8")
        try:
            api.load_model(text=text)
        except api.ModelError:
            continue
        out.append((str(f.relative_to(EXAMPLES)), yaml.safe_load(text)))
    return out


SEEDS = _seeds()


def _paths(x, prefix=()) -> list[tuple]:
    """Every path to a value inside a parsed YAML document (mapping keys, list indices)."""
    out = [prefix] if prefix else []
    if isinstance(x, dict):
        for k, v in x.items():
            out += _paths(v, (*prefix, k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            out += _paths(v, (*prefix, i))
    return out


def _replace(doc, path: tuple, value, delete: bool):
    """A deep copy of doc with the value at path replaced (or its key removed)."""
    doc = json.loads(json.dumps(doc, default=str))
    *head, last = path
    node = doc
    for k in head:
        node = node[k]
    if delete and isinstance(node, dict):
        node.pop(last, None)
    elif isinstance(node, (dict, list)):
        node[last] = value
    return doc


BAD_NUMBERS = st.sampled_from([0, -1, 1, 10**400, -(10**30), 1e308, -1e308, 1e-320, 0.0,
                               -0.0, float("nan"), float("inf"), float("-inf"), 2**63])  # fmt: skip
SCALARS = st.one_of(st.none(), st.booleans(), BAD_NUMBERS, st.integers(), st.floats(),
                    st.text(max_size=12))  # fmt: skip
VALUES = st.recursive(
    SCALARS,
    lambda c: st.lists(c, max_size=3) | st.dictionaries(st.text(max_size=6), c, max_size=3),
    max_leaves=6,
)


def _is_refusal(exc: BaseException) -> bool:
    """An outcome the contract allows for a file: ModelError, LimitError or InputError
    (not a SimulationError: nothing runs while a file is read)."""
    return isinstance(exc, (api.ModelError, api.LimitError, api.InputError))


@pytest.mark.parametrize("seed", range(len(SEEDS)), ids=[n for n, _ in SEEDS])
@FUZZ
@given(data=st.data())
def test_load_model_returns_a_model_or_a_named_refusal(seed, data):
    """One value of a shipped model file replaced, or one key removed: a Model, or
    ModelError / LimitError / InputError, never another exception; a Model that loads
    also passes the run budgets' counting."""
    name, doc = SEEDS[seed]
    paths = _paths(doc)
    path = data.draw(st.sampled_from(paths), label="path")
    delete = data.draw(st.booleans(), label="delete")
    value = data.draw(VALUES, label="value")
    text = yaml.safe_dump(_replace(doc, path, value, delete), sort_keys=False,
                          allow_unicode=True)  # fmt: skip
    try:
        model = api.load_model(text=text)
    except Exception as exc:  # noqa: BLE001 - the contract is what is being tested
        assert _is_refusal(exc), f"{name} {path} = {value!r}: {type(exc).__name__}: {exc}"
        return
    assert isinstance(model, api.Model) and model.kind in api.MODEL_KINDS
    try:  # the counting itself swallows what it cannot estimate: only a budget may stop it
        api._run_budget(model.model, model.kind, Electrode(area_mm2=1.0), CV, None, None,
                        None, api.Limits())  # fmt: skip
    except api.LimitError as exc:
        assert exc.value > exc.maximum
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"{name} {path}: {type(exc).__name__}: {exc}") from exc


@FUZZ
@given(text=st.text(max_size=400))
def test_load_model_on_arbitrary_text(text):
    """Any text at all: a Model or one of the API's errors."""
    try:
        model = api.load_model(text=text)
    except Exception as exc:  # noqa: BLE001
        assert _is_refusal(exc), f"{type(exc).__name__}: {exc}"
        return
    assert isinstance(model, api.Model)


@FUZZ
@given(raw=st.binary(max_size=600))
def test_text_reader_on_arbitrary_bytes(raw):
    """io.read_numeric_table on any bytes: a float table or a ValueError."""
    try:
        table = io.read_numeric_table(raw)
    except ValueError:
        return
    assert table.dtypes.map(lambda d: d == np.float64).all()


NUMBERISH = st.lists(st.one_of(st.floats(width=32), st.integers(-10**6, 10**6),
                               st.sampled_from(["1,5", "-.5e3", "nan", "inf", "1e999"])),
                     min_size=1, max_size=4)  # fmt: skip


@FUZZ
@given(rows=st.lists(NUMBERISH, min_size=1, max_size=30),
       delim=st.sampled_from(["\t", ";", ",", " "]),
       header=st.text(max_size=40))  # fmt: skip
def test_text_reader_on_tables(rows, delim, header):
    """Tables of numbers, near-numbers and ragged rows: a float table or a ValueError."""
    text = header + "\n" + "\n".join(delim.join(map(str, r)) for r in rows)
    try:
        table = io.read_numeric_table(text.encode("utf-8"))
    except ValueError:
        return
    assert len(table) >= 1 and table.shape[1] >= 2


SESSION = json.loads(_session([_cv_measurement(n_scans=2)]).decode("utf-16").rstrip("﻿"))


@FUZZ
@given(data=st.data())
def test_session_reader_returns_curves_or_a_value_error(data):
    """A PSTrace session with one value replaced or one key removed: curves or a
    ValueError, never another exception."""
    path = data.draw(st.sampled_from(_paths(SESSION)), label="path")
    delete = data.draw(st.booleans(), label="delete")
    value = data.draw(VALUES.filter(lambda v: not (isinstance(v, float) and math.isnan(v))),
                      label="value")  # fmt: skip
    doc = _replace(SESSION, path, value, delete)
    raw = (json.dumps(doc) + "﻿").encode("utf-16")
    try:
        curves = palmsens.read_session(raw)
    except ValueError:
        return
    assert curves and all(isinstance(c, palmsens.Curve) for c in curves)


@FUZZ
@given(raw=st.binary(max_size=400))
def test_session_reader_on_arbitrary_bytes(raw):
    """Any bytes as a session: curves or a ValueError."""
    try:
        curves = palmsens.read_session(raw)
    except ValueError:
        return
    assert all(isinstance(c, palmsens.Curve) for c in curves)


FIT_SEEDS = [(str(f.relative_to(EXAMPLES)), yaml.safe_load(f.read_text(encoding="utf-8")))
             for f in sorted(EXAMPLES.glob("*/fit.yaml"))]  # fmt: skip


@pytest.mark.parametrize("seed", range(len(FIT_SEEDS)), ids=[n for n, _ in FIT_SEEDS])
@FUZZ
@given(data=st.data())
def test_fit_yaml_reader_returns_a_config_or_a_value_error(seed, data):
    """fit_folder.py's fit.yaml (config.from_yaml) with one value replaced or one key
    removed: a FitConfig or a ValueError (LimitError is one), never another exception."""
    name, doc = FIT_SEEDS[seed]
    path = data.draw(st.sampled_from(_paths(doc)), label="path")
    delete = data.draw(st.booleans(), label="delete")
    value = data.draw(VALUES, label="value")
    text = yaml.safe_dump(_replace(doc, path, value, delete), sort_keys=False,
                          allow_unicode=True)  # fmt: skip
    try:
        cfg = config.from_yaml(text)
    except ValueError:
        return
    assert isinstance(cfg, config.FitConfig)
