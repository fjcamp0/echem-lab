"""Noise added to a simulated current (noise.py): reproducibility, statistics, the
example generators' old expression, fits on noisy data, and Simulate's export.

The noise is output only: these tests never touch an engine's numbers.
"""

from __future__ import annotations

import json
import math
from io import StringIO

import numpy as np
import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest
from test_app import APP, APP_TIMEOUT, capture_downloads, mixed_app, surface_app

from app_parts import session as sess
from app_parts import simulate_tab as simt
from echemlab import engine, fit, io, surface
from echemlab.noise import NoiseSpec, add_noise, curve_seed, header_line, pink, record
from echemlab.params import Electrode, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

N = 200_000  # samples for the statistics: the sample σ is then within ~0.5 % (3/√(2N))


# ------------------------------------------------------------------ reproducibility
def test_same_seed_same_numbers_other_seed_other_numbers():
    """A seed fixes every number (white, drift, ADC); another seed changes them."""
    i = np.sin(np.linspace(0, 6, 1000)) * 1e-6
    spec = NoiseSpec(0.02, seed=7, drift=0.01, quantum_A=1e-10)
    a, b = add_noise(i, spec), add_noise(i, spec)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, add_noise(i, NoiseSpec(0.02, seed=8, drift=0.01,
                                                         quantum_A=1e-10)))  # fmt: skip
    assert np.array_equal(i, np.sin(np.linspace(0, 6, 1000)) * 1e-6)  # input untouched


def test_relative_white_noise_is_the_example_generators_expression_bit_for_bit():
    """Without drift or ADC, add_noise is exactly the example generators' earlier line, so the
    shipped example files did not change when they switched to it."""
    rng = np.random.default_rng(3)
    i = rng.standard_normal(4001) * 3e-6
    for level, seed in ((0.01, 0), (0.005, 2), (0.0005, 1)):
        old = i + level * np.abs(i).max() * np.random.default_rng(seed).standard_normal(i.size)
        assert np.array_equal(add_noise(i, NoiseSpec(level, seed=seed)), old)


def test_drift_and_adc_leave_the_white_draw_unchanged():
    """White noise is drawn first: adding drift does not change it (only adds to it)."""
    i = np.zeros(5000)
    white = add_noise(i, NoiseSpec(1e-9, "absolute", seed=4))
    with_drift = add_noise(i, NoiseSpec(1e-9, "absolute", seed=4, drift=2e-9))
    rest = with_drift - white
    assert np.sqrt(np.mean(rest**2)) == pytest.approx(2e-9, rel=1e-9)


def test_off_returns_a_copy():
    """Level, drift and quantum all 0: the current comes back unchanged, as a new array."""
    i = np.linspace(-1, 1, 11)
    out = add_noise(i, NoiseSpec(0.0))
    assert np.array_equal(out, i) and out is not i


# ------------------------------------------------------------------ statistics
def test_white_noise_has_the_asked_sigma_zero_mean_and_no_correlation():
    """Relative: σ = level·max|i|; absolute: σ = level (A). Mean 0 within 4σ/√N, lag-1
    autocorrelation 0 within 4/√N (white)."""
    i = np.full(N, 2e-6)
    for spec, sigma in ((NoiseSpec(0.01, seed=1), 2e-8), (NoiseSpec(5e-9, "absolute", seed=2),
                                                           5e-9)):  # fmt: skip
        e = add_noise(i, spec) - i
        assert np.std(e) == pytest.approx(sigma, rel=0.01)
        assert abs(np.mean(e)) < 4 * sigma / math.sqrt(N)
        assert abs(np.corrcoef(e[:-1], e[1:])[0, 1]) < 4 / math.sqrt(N)
        assert record(spec, i)["sigma_A"] == pytest.approx(sigma, rel=1e-12)


def test_drift_has_a_one_over_f_spectrum_its_rms_and_zero_mean():
    """The drift's periodogram, averaged over 50 draws, falls as 1/f (log–log slope
    −1 ± 0.05 over two decades of the index frequency); its RMS is 1, its mean 0."""
    rng = np.random.default_rng(0)
    draws = [pink(rng, 2**14) for _ in range(50)]
    d = draws[0]
    assert np.sqrt(np.mean(d**2)) == pytest.approx(1.0, rel=1e-12)
    assert abs(d.mean()) < 1e-12
    # one periodogram scatters by its own size at every k: the mean of 50 is what has a slope
    power = np.mean([np.abs(np.fft.rfft(x)) ** 2 for x in draws], axis=0)
    k = np.arange(power.size)
    band = (k >= 10) & (k <= 1000)
    slope = np.polyfit(np.log(k[band]), np.log(power[band]), 1)[0]
    assert slope == pytest.approx(-1.0, abs=0.05)
    # relative drift: RMS = drift·max|i|
    i = np.full(4096, -3e-6)
    e = add_noise(i, NoiseSpec(0.0, seed=5, drift=0.02)) - i
    assert np.sqrt(np.mean(e**2)) == pytest.approx(0.02 * 3e-6, rel=1e-9)


def test_adc_quantises_to_the_step_after_the_noise():
    """Every value is a whole number of ADC steps, at most half a step from the unrounded
    noisy current."""
    q = 3e-10
    i = np.linspace(-1e-7, 1e-7, 2001)
    spec = NoiseSpec(2e-9, "absolute", seed=9, quantum_A=q)
    out = add_noise(i, spec)
    unrounded = add_noise(i, NoiseSpec(2e-9, "absolute", seed=9))
    steps = out / q
    assert np.allclose(steps, np.round(steps), rtol=0, atol=1e-6)
    assert np.max(np.abs(out - unrounded)) <= q / 2 * (1 + 1e-9)
    # ADC alone, no noise: plain rounding
    only = add_noise(i, NoiseSpec(0.0, "absolute", quantum_A=q))
    assert np.array_equal(only, np.round(i / q) * q)


@pytest.mark.parametrize(
    "bad",
    [dict(level=-0.01), dict(level=math.nan), dict(level=0.01, scale="percent"),
     dict(level=0.01, seed=1.5), dict(level=0.01, seed=-1), dict(level=0.01, seed=True),
     dict(level=0.01, drift=-1.0), dict(level=0.01, quantum_A=math.inf)],
)  # fmt: skip
def test_a_spec_it_cannot_honour_is_refused(bad):
    """Negative or non-finite levels, an unknown scale, a non-integer seed: ValueError."""
    with pytest.raises(ValueError, match="noise"):
        add_noise(np.ones(10), NoiseSpec(**bad))


def test_numpy_levels_are_numbers_and_a_bool_is_not():
    """np.float32 levels are numbers (they were once refused) and True is not a level of 1."""
    i = np.linspace(-1e-6, 1e-6, 50)
    spec = NoiseSpec(np.float32(0.01), seed=3, drift=np.float64(0.0), quantum_A=np.float32(0))
    np.testing.assert_allclose(
        add_noise(i, spec), add_noise(i, NoiseSpec(float(spec.level), seed=3))
    )
    json.dumps(record(spec, i))  # the manifest's record stays plain JSON
    for bad in (dict(level=True), dict(level=0.01, drift=False), dict(level=0.01, quantum_A=True)):
        with pytest.raises(ValueError, match="noise"):
            add_noise(i, NoiseSpec(**bad))


def test_record_and_header_say_kind_level_and_seed():
    """The manifest record and the CSV's header line carry kind, level, seed and σ in A."""
    i = np.array([0.0, 2e-6, -1e-6])
    spec = NoiseSpec(0.01, seed=11, drift=0.002, quantum_A=1e-10)
    rec = record(spec, i)
    assert rec["kind"] == "white Gaussian + 1/f drift"
    assert (rec["scale"], rec["level"], rec["seed"]) == ("relative", 0.01, 11)
    assert rec["sigma_A"] == pytest.approx(2e-8) and rec["drift_rms_A"] == pytest.approx(4e-9)
    json.dumps(rec)  # plain JSON
    line = header_line(spec, i)
    assert line.startswith("# ") and "seed 11" in line and "relative level 0.01" in line


# ------------------------------------------------------------------ the seed per curve
def _corr(a, b) -> float:
    """Pearson correlation of two noise realisations."""
    return float(np.corrcoef(a, b)[0, 1])


def test_curves_differing_only_in_scan_rate_get_uncorrelated_noise_from_one_seed():
    """One user seed, two curves that differ
    only in scan rate: different curve seeds, noise correlation ≪ 1. The same parameters and
    seed give the same curve seed, so identical noise."""
    wave = {"technique": "CV", "E_start": -0.2, "E_vertex": 0.4, "n_cycles": 1}
    slow, fast = ({"waveform": {**wave, "scan_rate_V_s": v}} for v in (0.1, 0.2))
    i = np.zeros(5000)
    a, b = (add_noise(i, NoiseSpec(1e-9, "absolute", seed=5, curve_seed=curve_seed(5, p)))
            for p in (slow, fast))  # fmt: skip
    assert curve_seed(5, slow) != curve_seed(5, fast)
    assert abs(_corr(a, b)) < 0.05  # 3/√5000 ≈ 0.04: independent draws
    # the old rule draws both from seed 5 itself: identical noise
    assert _corr(add_noise(i, NoiseSpec(1e-9, "absolute", seed=5)),
                 add_noise(i, NoiseSpec(1e-9, "absolute", seed=5))) == 1.0  # fmt: skip
    again = add_noise(i, NoiseSpec(1e-9, "absolute", seed=5, curve_seed=curve_seed(5, slow)))
    assert np.array_equal(a, again)
    # key order does not matter; any change of value does, and so does the user seed
    assert curve_seed(5, {"waveform": dict(reversed(slow["waveform"].items()))}) == \
        curve_seed(5, slow)  # fmt: skip
    assert curve_seed(6, slow) != curve_seed(5, slow)
    assert 0 <= curve_seed(5, slow) < 2**53  # exact in any JSON reader


def test_an_old_record_without_a_curve_seed_reproduces_bit_for_bit():
    """A record written before the per-curve seed has no curve_seed: read back, it draws from
    seed as before, the example generators' earlier expression to the bit."""
    i = np.linspace(-2e-6, 3e-6, 400)
    old = {"kind": "white Gaussian", "level": 0.01, "scale": "relative", "seed": 7,
           "drift": 0.0, "quantum_A": 0.0, "sigma_A": 3e-8}  # fmt: skip
    fields = {k: old[k] for k in ("level", "scale", "seed", "drift", "quantum_A")}
    expected = i + 0.01 * np.abs(i).max() * np.random.default_rng(7).standard_normal(i.size)
    assert np.array_equal(add_noise(i, NoiseSpec(**fields)), expected)
    rec = record(NoiseSpec(**fields), i)
    assert "curve_seed" not in rec and "seed_rule" not in rec
    assert "curve seed" not in header_line(NoiseSpec(**fields), i)


def test_record_and_header_carry_the_curve_seed_that_reproduces_the_file():
    """The record and the CSV header name the curve seed; a spec rebuilt from the record alone
    gives the same noise."""
    i = np.linspace(-2e-6, 3e-6, 400)
    spec = NoiseSpec(0.01, seed=5, drift=0.002, curve_seed=curve_seed(5, {"v": 0.1}))
    rec = record(spec, i)
    json.dumps(rec)
    assert (
        rec["seed"] == 5 and rec["curve_seed"] == spec.curve_seed and "SHA-256" in rec["seed_rule"]
    )
    assert "default_rng(curve_seed)" in rec["generator"]
    assert f"seed 5, curve seed {spec.curve_seed}" in header_line(spec, i)
    fields = ("level", "scale", "seed", "drift", "quantum_A", "curve_seed")
    rebuilt = NoiseSpec(**{k: rec[k] for k in fields})
    assert np.array_equal(add_noise(i, rebuilt), add_noise(i, spec))
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError, match="curve_seed"):
            add_noise(i, NoiseSpec(0.01, curve_seed=bad))


def test_a_noisy_simulated_file_says_so_in_its_dataset_record():
    """Fit data and fit_folder read Simulate's noisy CSV; the
    dataset record now carries its header line, a plain file's record is unchanged."""
    from echemlab import provenance

    i = np.array([0.0, 2e-6, -1e-6])
    line = header_line(NoiseSpec(0.01, seed=4), i)
    rec = provenance.dataset_record("sim.csv", (line + "\nE,i\n0,1\n").encode())
    assert rec["simulated_with_noise"] == line[2:] and "seed 4" in rec["simulated_with_noise"]
    assert "simulated_with_noise" not in provenance.dataset_record("m.csv", b"E,i\n0,1\n")


# ------------------------------------------------------------------ fits on noisy data
def test_layer_fit_on_noisy_cvs_lands_within_one_sigma_about_two_times_in_three():
    """A reversible layer simulated by echem-lab, 1 % relative noise, 40 seeds, each fitted
    for E⁰′ and Γ from 30 mV and 30 % off. A correct model with white noise puts the truth
    inside ±1σ 68 % of the time: here between 50 and 85 % of the seeds per parameter
    (binomial ±2.7 SD over 40), inside ±4σ for all, and the spread of (value − truth)/σ
    near 1. So the ±1σ the fit reports is the scatter the noise causes, within its
    white-noise assumption (fit_cv's caption)."""
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.15),), Gamma_mol_cm2=2e-10)
    wave = Waveform("CV", E_start=-0.15, E_vertex=0.45, scan_rate_V_s=0.1)
    electrode = Electrode(area_mm2=7.07)
    sim = surface.simulate(truth, engine.electrode_area_m2(electrode), wave)
    start = SurfaceModel(couples=(SurfaceCouple(E0=0.18),), Gamma_mol_cm2=1.4e-10)
    z = []
    for seed in range(40):
        noisy = add_noise(sim.current, NoiseSpec(0.01, seed=seed))
        out = fit.fit_voltammogram(sim.potential, noisy, start, electrode, wave,
                                   ["ET1.E0", "S.Gamma"], time_s=sim.time)  # fmt: skip
        assert out.success
        z.append([(out.values[k] - v) / out.errors[k]
                  for k, v in (("ET1.E0", 0.15), ("S.Gamma", 2e-10))])  # fmt: skip
    z = np.abs(np.array(z))
    inside = (z <= 1).mean(axis=0)
    assert np.all((inside >= 0.5) & (inside <= 0.85)), inside
    assert z.max() < 4
    assert np.all((np.sqrt(np.mean(z**2, axis=0)) > 0.75) & (np.sqrt(np.mean(z**2, axis=0)) < 1.35))


# ------------------------------------------------------------------ Simulate
def test_simulate_adds_noise_records_it_and_the_csv_reads_back(monkeypatch):
    """Noise on: the curve keeps noiseless_A, the CSV's first line names kind, level, seed
    and curve seed and Fit data's reader still finds the numbers, the manifest records the
    noise (its curve seed is curve_seed(seed, the manifest's parameters)), and the sanity
    check still reads the noise-free current. Another scan rate, same seed: another curve
    seed, uncorrelated noise."""
    downloads = capture_downloads(monkeypatch)
    at = surface_app()
    at.checkbox(key=simt.SIM_NOISE_ON).check().run()
    at.number_input(key=simt.SIM_NOISE_LEVEL).set_value(2.0).run()
    at.number_input(key=simt.SIM_NOISE_SEED).set_value(5).run()
    assert not at.exception and not at.error
    text = downloads["Curve (CSV)"]
    first = text.splitlines()[0]
    man = json.loads(downloads["Manifest (JSON)"])
    cs = man["noise"]["curve_seed"]
    assert cs == curve_seed(5, man["parameters"])  # the manifest alone rebuilds it
    assert first.startswith("# echem-lab simulation with noise")
    assert f"seed 5, curve seed {cs}" in first
    curve = pd.read_csv(StringIO(text), comment="#")
    clean = curve["noiseless_A"].to_numpy()
    expected = add_noise(clean, NoiseSpec(0.02, seed=5, curve_seed=cs))
    np.testing.assert_allclose(curve["current_A"], expected, rtol=1e-12, atol=1e-25)
    table = io.read_numeric_table(text)  # what Fit data reads: the header line is skipped
    assert len(table) == len(curve) and "current_A" in table.columns
    assert man["noise"]["seed"] == 5 and man["noise"]["level"] == pytest.approx(0.02)
    assert man["noise"]["scale"] == "relative"
    at.number_input(key="s_rate").set_value(0.2).run()
    other = pd.read_csv(StringIO(downloads["Curve (CSV)"]), comment="#")
    assert json.loads(downloads["Manifest (JSON)"])["noise"]["curve_seed"] != cs
    n = min(len(curve), len(other))
    e1 = (curve["current_A"] - curve["noiseless_A"]).to_numpy()[:n] / clean.max()
    e2 = (other["current_A"] - other["noiseless_A"]).to_numpy()[:n]
    assert abs(_corr(e1, e2 / other["noiseless_A"].max())) < 5 / np.sqrt(n)
    at.number_input(key="s_rate").set_value(0.1).run()
    peak = [m for m in at.metric if m.label.startswith("Peak current")]
    assert peak  # the closed form is still offered and judged on the clean current

    at.radio(key=simt.SIM_NOISE_SCALE).set_value(simt.NOISE_ABSOLUTE).run()
    at.number_input(key=simt.SIM_NOISE_QUANTUM).set_value(1.0).run()
    assert not at.exception and not at.error
    man = json.loads(downloads["Manifest (JSON)"])
    assert man["noise"]["scale"] == "absolute"
    assert man["noise"]["sigma_A"] == pytest.approx(2e-9)
    assert man["noise"]["quantum_A"] == pytest.approx(1e-9)

    at.checkbox(key=simt.SIM_NOISE_ON).uncheck().run()
    assert not downloads["Curve (CSV)"].startswith("#")
    assert "noise" not in json.loads(downloads["Manifest (JSON)"])


@pytest.mark.parametrize("kind", ["solution", "mixed"])
def test_solution_and_mixed_simulate_add_and_record_the_noise_too(monkeypatch, kind):
    """The other two Simulate tabs: noise on the total current_A, noiseless_A beside it,
    the CSV's header line, and the manifest's record."""
    downloads = capture_downloads(monkeypatch)
    at = (
        mixed_app()
        if kind == "mixed"
        else AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    )
    at.checkbox(key=simt.SIM_NOISE_ON).check().run()
    assert not at.exception and not at.error
    text = downloads["Curve (CSV)"]
    assert text.startswith("# echem-lab simulation with noise")
    curve = pd.read_csv(StringIO(text), comment="#")
    man = json.loads(downloads["Manifest (JSON)"])
    cs = man["noise"]["curve_seed"]
    assert cs == curve_seed(0, man["parameters"])
    expected = add_noise(curve["noiseless_A"].to_numpy(), NoiseSpec(0.01, seed=0, curve_seed=cs))
    np.testing.assert_allclose(curve["current_A"], expected, rtol=1e-12, atol=1e-25)
    assert man["noise"]["level"] == pytest.approx(0.01) and man["noise"]["seed"] == 0


def test_noise_fields_are_session_keys_checked_against_their_widgets():
    """Every noise field is saved and restored with the session, with its widget's limits."""
    for key in simt.SIM_NOISE_KEYS:
        assert sess.sidebar_key(key)
    assert sess.checked(simt.SIM_NOISE_SEED, 3.0) == 3
    assert sess.checked(simt.SIM_NOISE_SCALE, simt.NOISE_ABSOLUTE) == simt.NOISE_ABSOLUTE
    for key, bad in ((simt.SIM_NOISE_SEED, 1.5), (simt.SIM_NOISE_LEVEL, -1.0),
                     (simt.SIM_NOISE_SCALE, "mA"), (simt.SIM_NOISE_ON, 1)):  # fmt: skip
        with pytest.raises(ValueError):
            sess.checked(key, bad)


def test_the_noise_fields_survive_save_and_load(monkeypatch):
    """Save → load: Simulate's noise comes back on, with its scale, level, seed and ADC."""
    downloads = capture_downloads(monkeypatch)
    at = surface_app()
    at.checkbox(key=simt.SIM_NOISE_ON).check().run()
    at.radio(key=simt.SIM_NOISE_SCALE).set_value(simt.NOISE_ABSOLUTE).run()
    at.number_input(key=simt.SIM_NOISE_LEVEL).set_value(3.0).run()
    at.number_input(key=simt.SIM_NOISE_SEED).set_value(12).run()
    at.number_input(key=simt.SIM_NOISE_QUANTUM).set_value(0.5).run()
    assert not at.exception
    text = downloads["Save session (.yaml)"]
    new = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    new.sidebar.file_uploader(key="session_upload").set_value(
        [("s.yaml", text.encode(), "application/x-yaml")]
    ).run()  # fmt: skip
    new.run()
    assert not new.exception and not new.error
    assert new.checkbox(key=simt.SIM_NOISE_ON).value
    assert new.radio(key=simt.SIM_NOISE_SCALE).value == simt.NOISE_ABSOLUTE
    assert new.number_input(key=simt.SIM_NOISE_LEVEL).value == 3.0
    assert new.number_input(key=simt.SIM_NOISE_SEED).value == 12
    assert new.number_input(key=simt.SIM_NOISE_QUANTUM).value == 0.5
    assert new.checkbox(key=simt.SIM_NOISE_PER_CURVE).value


def test_a_session_saved_before_the_per_curve_seed_keeps_its_old_noise(monkeypatch):
    """A session without the per-curve key (an older session) restores it off, so its
    curves draw from the seed itself, bit for bit what that session's files hold."""
    downloads = capture_downloads(monkeypatch)
    at = surface_app()
    at.checkbox(key=simt.SIM_NOISE_ON).check().run()
    at.number_input(key=simt.SIM_NOISE_SEED).set_value(5).run()
    text = downloads["Save session (.yaml)"]
    assert simt.SIM_NOISE_PER_CURVE in text
    saved = yaml.safe_load(text)
    del saved["app"]["widgets"][simt.SIM_NOISE_PER_CURVE]  # as a session saved before it
    old = yaml.safe_dump(saved, allow_unicode=True)
    new = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    new.sidebar.file_uploader(key="session_upload").set_value(
        [("s.yaml", old.encode(), "application/x-yaml")]
    ).run()  # fmt: skip
    new.run()
    assert not new.exception and not new.error
    assert not new.checkbox(key=simt.SIM_NOISE_PER_CURVE).value
    csv = downloads["Curve (CSV)"]
    assert "curve seed" not in csv.splitlines()[0]
    curve = pd.read_csv(StringIO(csv), comment="#")
    expected = add_noise(curve["noiseless_A"].to_numpy(), NoiseSpec(0.01, seed=5))
    assert np.array_equal(curve["current_A"].to_numpy(), expected)
    assert "curve_seed" not in json.loads(downloads["Manifest (JSON)"])["noise"]
