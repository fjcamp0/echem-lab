"""examples/surface_model_gallery: the generator runs, and its signature table meets
the closed forms where they exist.

The generator runs here at reduced resolution (3 rates, 2 cycles, 2 mV between points);
the table it writes is read back and checked against the reversible Langmuir layer
(E_p − E_p/2 = 1.763 RT/nF, W½ = 90.6/n mV; log I_p–log v slope 1, charge independent of
v; Laviron 1979), Nernstian planar diffusion (slope 0.5, charge ∝ v^-½) and the slow-scan
hysteresis W₀ of a Frumkin layer past νGθ_T = 2 (surface.phase_hysteresis_V). The
committed table and models are checked the same way, without rerunning at full resolution.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

from echemlab import notation, peaks, surface
from echemlab.config import from_yaml

GALLERY = Path(__file__).resolve().parents[1] / "examples" / "surface_model_gallery"
LAYER = peaks.reference(1, 298.15)["layer"]
DIFFUSION = peaks.reference(1, 298.15)["diffusion"]
FIGURES = ("cvs_by_rate", "overlay_100mVs", "cycles_loss")


def _script():
    """The gallery's generator as a module (registered: its dataclass needs sys.modules)."""
    spec = importlib.util.spec_from_file_location("make_gallery", GALLERY / "make_gallery.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_gallery"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """The generator at reduced resolution: (module, output folder, rows by slug)."""
    script = _script()
    out = tmp_path_factory.mktemp("gallery")
    rows = script.main(out=out, rates=(10, 100, 1000), points_per_volt=500, n_cycles=2)
    return script, out, {r["slug"]: r for r in rows}


def _read_csv(path: Path) -> dict[str, dict]:
    """signatures.csv as {slug: row}, numbers as floats."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {
        r["slug"]: {k: (v if k in ("slug", "variant") else float(v)) for k, v in r.items()}
        for r in rows
    }


def _check_closed_forms(rows: dict, phase_model) -> None:
    """The table's closed-form cells: ideal layer, dissolved couple, phase hysteresis."""
    ideal = rows["01_ideal_layer"]
    for key in ("Ep_half_mV_slow", "Ep_half_mV_fast"):
        assert ideal[key] == pytest.approx(LAYER["Ep_half_V"] * 1e3, abs=0.3)
        assert 2 * ideal[key] == pytest.approx(90.6, abs=0.6)  # W½ = 90.6/n mV
    assert ideal["dlogIp_dlogv"] == pytest.approx(1.0, abs=0.005)
    assert ideal["dlogQ_dlogv"] == pytest.approx(0.0, abs=0.005)
    assert ideal["dEp_mV_slow"] < 0.5 and ideal["dEp_mV_fast"] < 0.5
    assert ideal["Q4_Q1_slow"] == pytest.approx(1.0, abs=1e-3)
    sol = rows["09_dissolved"]
    assert sol["dlogIp_dlogv"] == pytest.approx(0.5, abs=0.01)
    assert sol["dlogQ_dlogv"] == pytest.approx(-0.5, abs=0.01)
    assert sol["Ep_half_mV_slow"] == pytest.approx(DIFFUSION["Ep_half_V"] * 1e3, abs=1.0)
    # W₀ is the slow-scan limit; at 10 mV/s and k_s = 1e3 s⁻¹ each jump lags its spinodal
    # by a few mV, so ΔE_p sits just above it.
    w0 = surface.phase_hysteresis_V(phase_model) * 1e3
    assert w0 == pytest.approx(177, abs=1)  # the manual's 177 mV for νGθ_T = 7 at 25 °C
    phase = rows["03_frumkin_phase"]
    assert w0 <= phase["dEp_mV_slow"] <= w0 + 10
    assert phase["dEp_mV_fast"] > phase["dEp_mV_slow"]
    # the attractive layer is narrower than the ideal one, the dispersed one broader
    assert rows["02_frumkin_attractive"]["Ep_half_mV_slow"] < ideal["Ep_half_mV_slow"]
    assert rows["04_e0_dispersion"]["Ep_half_mV_slow"] > ideal["Ep_half_mV_slow"]
    # loss: more charge lost per cycle at slow scans; none without an exchange
    for slug in ("08a_layer_loss", "08b_film_loss"):
        assert rows[slug]["Q4_Q1_slow"] < rows[slug]["Q4_Q1_fast"] < 1.0
    assert rows["05_kinetic_layer"]["dEp_mV_fast"] > 10 * rows["05_kinetic_layer"]["dEp_mV_slow"]


def _phase(script):
    """The phase-transition variant's model."""
    return next(v.model for v in script.VARIANTS if v.slug == "03_frumkin_phase")


@pytest.mark.slow
def test_the_generator_writes_every_file(run):
    """Ten model folders (fit.yaml and model.txt), the table and three figures."""
    script, out, rows = run
    assert len(script.VARIANTS) == 10 and len(rows) == 10
    for v in script.VARIANTS:
        assert (out / "models" / v.slug / "fit.yaml").is_file()
        assert (out / "models" / v.slug / "model.txt").is_file()
    for name in ("signatures.csv", "signatures.md", *(f"{f}.{x}" for f in FIGURES
                                                       for x in ("png", "svg"))):  # fmt: skip
        assert (out / name).stat().st_size > 0, name


@pytest.mark.slow
def test_the_table_meets_the_closed_forms(run):
    """Values written to signatures.csv at reduced resolution match the closed forms."""
    script, out, _ = run
    _check_closed_forms(_read_csv(out / "signatures.csv"), _phase(script))


@pytest.mark.slow
def test_each_model_file_is_its_variant(run):
    """fit.yaml loads back as the variant's model; model.txt parses as its text."""
    script, out, _ = run
    for v in script.VARIANTS:
        cfg = from_yaml((out / "models" / v.slug / "fit.yaml").read_text(encoding="utf-8"))
        assert cfg.chemistry == v.model, v.slug
        assert cfg.fit == list(v.fit)
        text = (out / "models" / v.slug / "model.txt").read_text(encoding="utf-8")
        parsed = notation.parse(text)
        assert parsed.ok, (v.slug, parsed.errors)
        body = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
        assert body == notation.from_model(v.model).text.strip().splitlines(), v.slug


@pytest.mark.slow
def test_the_committed_models_are_what_the_script_writes(run):
    """models/ is the generator's output byte for byte (it does not depend on resolution)."""
    script, out, _ = run
    for v in script.VARIANTS:
        for name in ("fit.yaml", "model.txt"):
            got = (out / "models" / v.slug / name).read_bytes()
            assert got == (GALLERY / "models" / v.slug / name).read_bytes(), (v.slug, name)


def test_the_committed_table_meets_the_closed_forms():
    """The full-resolution signatures.csv shipped with the gallery passes the same checks."""
    rows = _read_csv(GALLERY / "signatures.csv")
    assert len(rows) == 10
    _check_closed_forms(rows, _phase(_script()))
