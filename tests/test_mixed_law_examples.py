"""
test_mixed_law_examples.py — the two examples of manual chapter 13.

`examples/synthetic_frumkin_uptake_series` (a Frumkin layer taking up material on a plane)
and `examples/synthetic_med_sphere_release_series` (a Med-like layer releasing Med•+ from a
10 µm sphere) are their scripts' output byte for byte (slow: the scripts rerun), their
fit.yaml files hold the scripts' start models, and the signatures their READMEs describe
hold: the Frumkin layer's anodic peak grows cycle by cycle while g_eff rises, and the
sphere returns far less charge than a plane of the same area.

Inputs:  examples/make_synthetic_frumkin_uptake.py, examples/make_synthetic_med_sphere_
         release.py and their folders.
Outputs: pytest results.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from echemlab import batch, mixed
from echemlab.config import from_yaml

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
UPTAKE = EXAMPLES / "synthetic_frumkin_uptake_series"
SPHERE = EXAMPLES / "synthetic_med_sphere_release_series"


def _script(name: str):
    """An example's generator as a module."""
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


@pytest.mark.parametrize(
    "name, folder",
    [("make_synthetic_frumkin_uptake", UPTAKE), ("make_synthetic_med_sphere_release", SPHERE)],
)
def test_the_fit_yaml_holds_the_start_model_and_its_keys(name, folder):
    """fit.yaml reads back as the script's start model on its electrode, fitting FIT_KEYS,
    and every fitted key is one the model offers."""
    script = _script(name)
    cfg = from_yaml((folder / "fit.yaml").read_text(encoding="utf-8"))
    assert cfg.chemistry == script.start_model()
    assert cfg.electrode == script.ELECTRODE
    assert list(cfg.fit) == script.FIT_KEYS
    assert set(script.FIT_KEYS) <= set(script.TRUTH.param_keys())
    script.TRUTH.validate()


def test_the_uptake_example_is_a_frumkin_layer_within_its_limits():
    """The truth is attractive Frumkin whose uptake takes g from 0.8 to 1.6 at Γ_max (below
    the critical 2), and its card says so."""
    script = _script("make_synthetic_frumkin_uptake")
    lay = script.TRUTH.surface
    assert lay.g == pytest.approx(0.8)
    assert mixed.g_eff_max(script.TRUTH) == pytest.approx(1.6)
    assert "g_eff = 1.6" in mixed.describe(script.TRUTH)["regime"]


def test_the_sphere_returns_far_less_charge_than_a_plane():
    """At 200 mV/s the same layer loses the same amount on the 10 µm sphere and on a plane
    of its area, but the sphere's return (cathodic) charge is a small fraction of the
    plane's: the released Med•+ diffuses away (README table)."""
    script = _script("make_synthetic_med_sphere_release")
    rows = {(r["mV/s"], r["electrode"]): r for r in script.summary((200,))}
    sphere, plane = rows[(200, "sphere")], rows[(200, "plane")]
    assert sphere["left"] == pytest.approx(plane["left"], rel=1e-6)
    assert sphere["cathodic/Q0"] < 0.25 * plane["cathodic/Q0"]
    assert sphere["anodic/Q0"] < plane["anodic/Q0"]


@pytest.mark.slow
def test_the_uptake_files_are_what_their_script_writes(tmp_path, monkeypatch):
    """examples/synthetic_frumkin_uptake_series is its script's output, byte for byte; each
    file holds three complete cycles whose anodic peak grows as the layer fills."""
    script = _script("make_synthetic_frumkin_uptake")
    monkeypatch.setattr(script, "OUT", tmp_path)
    script.main()
    for name in [f"frumkin_uptake_{mv}mVs.txt" for mv in script.RATES_MV] + ["fit.yaml"]:
        assert (tmp_path / name).read_bytes() == (UPTAKE / name).read_bytes(), name
    for mv in script.RATES_MV:
        a = np.loadtxt(UPTAKE / f"frumkin_uptake_{mv}mVs.txt", delimiter=",", skiprows=5)
        bounds, note = batch.count_cycles(a[:, 0])
        assert len(bounds) == script.N_CYCLES and not note
        peaks = [a[lo:hi, 1].max() for lo, hi in bounds]
        assert peaks[0] < peaks[1] < peaks[2], (mv, peaks)


@pytest.mark.slow
def test_the_sphere_files_are_what_their_script_writes(tmp_path, monkeypatch):
    """examples/synthetic_med_sphere_release_series is its script's output, byte for byte."""
    script = _script("make_synthetic_med_sphere_release")
    monkeypatch.setattr(script, "OUT", tmp_path)
    script.main()
    for name in [f"med_sphere_{mv}mVs.txt" for mv in script.RATES_MV] + ["fit.yaml"]:
        assert (tmp_path / name).read_bytes() == (SPHERE / name).read_bytes(), name
