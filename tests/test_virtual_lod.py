"""A predicted (a-priori) LOD from a simulation (virtual_lod.py,
api.predict_lod).

Oracles (closed forms):

- A blank's reading (calibrate.blank_response on the default pulse baseline, no smoothing)
  is a fixed linear combination w·y of the data, so with white noise σ its SD is σ·‖w‖
  exactly; w is built here by reading unit vectors.
- The slope of a reversible couple's pulse peak in c: Bard, Faulkner & White 2022 eq. 8.4.9
  for DPV, (δi)_max = nFAc√(D/πt_p)·(σ − 1)/(σ + 1), σ = exp(nf|ΔE|/2), and Table 8.5.1
  for SWV, Δψ_p = 0.9186 at nΔE_p = 50 mV, nΔE_s = 5 mV (both as test_pulse_series reads
  them; at the 2 mV steps used here eq. 8.5.3 gives 0.9122, psi_swv). For CV,
  Randles–Ševčík, i_p = 0.4463·nFAc√(nfvD).
- Hence LOD = 3.3·σ‖w‖/b (ICH Q2(R1) §6.3), and the LOD of N blanks has mean c4(N) of it
  and relative SD √(1 − c4²)/c4 ((N − 1)s²/σ² ~ χ²(N − 1)).
- The LOD scales with σ and with 1/b; at equal per-datum noise on the same grid the SWV/DPV
  LOD ratio is the ratio of the peak functions, 0.4514/0.9122 = 0.495, times the ratio of
  the blanks' ‖w‖.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from echemlab import api, calibrate, engine, noise, pulse_peaks, solution, virtual_lod
from echemlab.params import Chemistry, Electrode, Numerics, Pulse, Waveform

F = solution.FARADAY
f = solution.F_RT
FAST = Chemistry(E0=0.0, kinetics="butler_volmer", k0_cm_s=1e3, c_ox_mM=1.0, c_red_mM=0.0)
EL = Electrode(area_mm2=1.0)
AREA = 1e-6  # m²
D_SI = FAST.D_ox_cm2_s * 1e-4
NATIVE = Numerics(engine="native")
TP = 0.01  # s, the pulse width (DPV) and half-period (SWV)
DPV = Waveform("DPV", E_start=0.3, pulse=Pulse(E_end=-0.3, step_V=0.002, t_pulse_s=TP,
                                               t_base_s=0.49, pulse_V=-0.05))  # fmt: skip
SWV = Waveform("SWV", E_start=0.3, pulse=Pulse(E_end=-0.3, step_V=0.002, t_pulse_s=TP,
                                               amplitude_V=0.05))  # fmt: skip
CVW = Waveform("CV", E_start=0.3, E_vertex=-0.3, scan_rate_V_s=0.1)  # cheap: quick tests
LEVELS = [1e-3, 2e-3, 5e-3, 1e-2]  # mM: 1–10 µM
SIGMA = 1e-10  # A, white noise per datum
SPEC = noise.NoiseSpec(SIGMA, "absolute", seed=11)
PSI_DPV = (math.exp(f * 0.05 / 2) - 1) / (math.exp(f * 0.05 / 2) + 1)  # eq. 8.4.9 bracket


def psi_swv(amplitude_V: float = 0.05, step_V: float = 0.002) -> float:
    """Δψ_p of a reversible SWV (Bard eq. 8.5.3, Q_0 = 1, pulse_peaks._swv_net), the top
    over 64 tread offsets: 0.9186 at 50/5 mV (Table 8.5.1), 0.9122 at 50/2 mV."""
    nf = pulse_peaks.f_of()
    du, da = nf * step_V, nf * amplitude_V
    span = pulse_peaks.SWV_SPAN + da
    n = int(math.ceil(2 * span / du)) + 1
    return max(pulse_peaks._swv_net(span + du * k / 64, du, da, n)[1].max() for k in range(64))


PSI_SWV = psi_swv()
COTTRELL = F * AREA * math.sqrt(D_SI / (math.pi * TP)) * 1e3  # A per M (mol m⁻³ = mM)


def sim(m, e, w):
    """engine.run on the native core."""
    return engine.run(m, e, w, numerics=NATIVE)


def predict(wave=DPV, spec=SPEC, el=EL, model=FAST, key="P.c_ox_mM", **design):
    """virtual_lod.predict on FAST with the native core."""
    return virtual_lod.predict(model, el, wave, key, LEVELS, spec, sim,
                               design=virtual_lod.Design(**design))  # fmt: skip


def blank_weights(res, wave) -> np.ndarray:
    """w with blank reading = w·y: the reading of every unit vector (it is linear)."""
    E = res.curves[LEVELS[0]]["potential_V"].to_numpy(float)
    how = calibrate.PeakSettings(wave.technique)
    sign = pulse_peaks.peak_sign(wave)
    ok = res.table["value"] > 0
    E_ref = float(np.median(res.table.loc[ok, "Ep_V"]))

    def read(y):
        row = calibrate.read_peak(calibrate.Curve("b", E, y, b"", sign=sign), how, sign=sign)
        return calibrate.blank_response(row, E_ref, sign)[0]

    w = np.array([read(np.eye(E.size)[k]) for k in range(E.size)])
    y = np.random.default_rng(0).standard_normal(E.size)
    assert read(y) == pytest.approx(float(w @ y), rel=1e-9, abs=1e-12)  # linear, as claimed
    return w


# ---------------------------------------------------------------- refusals
def test_relative_noise_is_refused_by_name():
    """A relative σ grows with the signal (a blank would carry none): refused, saying so.
    So are a spec with its own curve_seed, no noise at all, and a non-spec."""
    with pytest.raises(ValueError, match="'relative' is refused"):
        virtual_lod.check_noise(noise.NoiseSpec(0.01))
    with pytest.raises(ValueError, match="curve_seed"):
        virtual_lod.check_noise(noise.NoiseSpec(1e-9, "absolute", curve_seed=3))
    with pytest.raises(ValueError, match="needs noise"):
        virtual_lod.check_noise(noise.NoiseSpec(0.0, "absolute", quantum_A=1e-9))
    with pytest.raises(ValueError, match="NoiseSpec"):
        virtual_lod.check_noise(1e-9)
    with pytest.raises(api.InputError, match="'relative' is refused"):
        api.predict_lod(FAST, DPV, EL, "P.c_ox_mM", LEVELS, noise.NoiseSpec(0.01))
    virtual_lod.check_noise(noise.NoiseSpec(0.0, "absolute", drift=1e-9))  # drift alone is noise


@pytest.mark.parametrize(
    "design, match",
    [
        ({"n_blanks": 1}, "n_blanks"),
        ({"n_trials": 1}, "n_trials"),
        ({"n_replicates": True}, "n_replicates"),
        ({"n_replicates": 2.0}, "n_replicates"),
        ({"compare_n": "35"}, "compare_n"),
        ({"compare_n": (1,)}, "compare_n"),
        ({"weights": "both"}, "weights"),
    ],
)
def test_design_is_validated(design, match):
    """Counts calibrate could not use, and unknown weights, are refused by name."""
    with pytest.raises(ValueError, match=match):
        virtual_lod.Design(**design).validate(4)


def test_a_line_needs_three_standards():
    """One replicate at two levels is two points: refused before anything runs."""
    with pytest.raises(ValueError, match="at least 3 standards"):
        virtual_lod.Design(n_replicates=1, n_blanks=2).validate(2)
    virtual_lod.Design(n_replicates=1, n_blanks=2).validate(3)


@pytest.mark.parametrize(
    "wave, key, conc, match",
    [
        (Waveform("LSV", E_start=0.3, E_vertex=-0.3), "P.c_ox_mM", LEVELS, "CV, DPV or SWV"),
        (DPV, "W.step_V", LEVELS, "not a concentration"),
        (DPV, "P.c_ox_mM", [0.0, 1e-3, 2e-3], "> 0"),
        (DPV, "P.c_ox_mM", [1e-3, 2e-3], "at least 3"),
        (DPV, "P.c_ox_mM", [1e-3, 1e-3, 2e-3], "distinct"),
        (DPV, "P.c_ox_mM", [1e-3, 2e-3, math.nan], "finite"),
    ],
)
def test_series_inputs_are_refused_by_name(wave, key, conc, match):
    """A technique without a calibration reader, a key that is not a concentration, a
    blank among the standards (it is added), too few, repeated or non-finite levels."""
    with pytest.raises(ValueError, match=match):
        virtual_lod.predict(FAST, EL, wave, key, conc, SPEC, sim)


def test_c4_and_the_white_spread():
    """c4(2) = √(2/π), c4(10) = 0.9726592741 (the χ² law's mean of s/σ); the relative SD
    of s is √(1 − c4²)/c4; both checked against a Monte Carlo of Gaussian samples."""
    assert virtual_lod.c4(2) == pytest.approx(math.sqrt(2 / math.pi), rel=1e-12)
    assert virtual_lod.c4(10) == pytest.approx(0.9726592741, rel=1e-9)
    rng = np.random.default_rng(1)
    for n in (3, 5, 10):
        s = rng.standard_normal((200_000, n)).std(axis=1, ddof=1)
        assert s.mean() == pytest.approx(virtual_lod.c4(n), rel=5e-3)
        assert s.std() / s.mean() == pytest.approx(virtual_lod.rel_sd_white(n), rel=1e-2)


def test_api_refuses_models_without_a_bulk_concentration():
    """A surface model has no bulk concentration to vary; wrong argument types are an
    InputError before anything runs."""
    from test_pulse_techniques import LAYER

    with pytest.raises(api.InputError, match="simple or mechanism"):
        api.predict_lod(LAYER, DPV, EL, "S.Gamma", LEVELS, SPEC)
    with pytest.raises(api.InputError, match="concentrations_mM"):
        api.predict_lod(FAST, DPV, EL, "P.c_ox_mM", "1e-3", SPEC)
    with pytest.raises(api.InputError, match="sweep"):
        api.predict_lod(FAST, DPV, EL, "P.c_ox_mM", LEVELS, SPEC, sweep="back")
    with pytest.raises(api.InputError, match="baseline"):
        api.predict_lod(FAST, DPV, EL, "P.c_ox_mM", LEVELS, SPEC, baseline="two_sided")


def test_api_budget_and_deadline():
    """max_lod_readings counts every curve read before anything runs; timeout_s is checked
    between runs and experiments."""
    with pytest.raises(api.LimitError) as err:
        api.predict_lod(FAST, DPV, EL, "P.c_ox_mM", LEVELS, SPEC, n_trials=100,
                        limits=api.Limits(max_lod_readings=2_000))  # fmt: skip
    assert err.value.limit == "max_lod_readings" and err.value.value == 100 * (5 * 4 + 5)
    with pytest.raises(api.TimeoutExceededError):
        api.predict_lod(FAST, DPV, EL, "P.c_ox_mM", LEVELS, SPEC, timeout_s=1e-6)


# ---------------------------------------------------------------- the API's result
def test_api_result_and_manifest(tmp_path):
    """A small prediction: the typed result, its manifest (kind, series and virtual_lod
    blocks, noise record with the curve_seed rule, untrusted pointers), written as JSON."""
    r = api.predict_lod(FAST, CVW, EL, "P.c_ox_mM", LEVELS, SPEC, n_replicates=3, n_trials=4,
                        compare_n=(2,), numerics=NATIVE)  # fmt: skip
    assert r.technique == "CV" and r.key == "P.c_ox_mM" and r.concentrations_mM == tuple(LEVELS)
    assert (r.n_replicates, r.n_blanks, r.n_trials) == (3, 3, 4)
    assert list(r.by_n["n_replicates"]) == [3, 2] and len(r.trials) == 8
    assert (r.trials["status"] == "ok").all()
    assert r.lod_M == pytest.approx(3.3 * r.sigma_blank_A / r.sensitivity_A_per_M)
    assert r.loq_M == pytest.approx(10 * r.sigma_blank_A / r.sensitivity_A_per_M)
    assert r.lod_p05_M <= r.lod_median_M <= r.lod_p95_M
    assert r.sigma_noise_A == SIGMA and r.blank_curve.startswith("zero current")
    assert r.linear_range_M[1] == pytest.approx(1e-5)
    assert r.series_table["value"].iloc[0] == 0.0
    man = r.manifest
    assert man["kind"] == "virtual_lod" and man["series"]["values"][0] == 0.0
    v = man["virtual_lod"]
    assert v["noise"]["scale"] == "absolute" and "curve_seed" in v["noise"]["generator"]
    assert v["noise"]["seed_rule"] == noise.SEED_RULE and "added_to" not in v["noise"]
    assert v["design"] == {"n_replicates": 3, "n_blanks": 3, "n_trials": 4, "compare_n": [2],
                           "weights": "none"}  # fmt: skip
    assert v["LOD_M"] == pytest.approx(r.lod_M) and len(v["by_n"]) == 2
    fields = man["untrusted_text"]["fields"]
    for k in ("key", "blank_curve", "warnings", "trial_warnings", "peak"):
        assert f"/virtual_lod/{k}" in fields
    where = {u.where for u in r.untrusted}
    assert {"/key", "/blank_curve", "/manifest/virtual_lod/key"} <= where
    out = api.write_manifest(r, tmp_path / "lod.json")
    assert json.loads(out.read_text(encoding="utf-8"))["virtual_lod"]["key"] == "P.c_ox_mM"


def test_seeds_reproduce_and_separate_replicates():
    """The same seed gives the same prediction to the bit; another seed another one; each
    replicate draws from its own curve_seed (no two blanks alike)."""
    a = predict(wave=CVW, n_replicates=3, n_trials=3)
    b = predict(wave=CVW, n_replicates=3, n_trials=3)
    c = predict(wave=CVW, spec=replace(SPEC, seed=12), n_replicates=3, n_trials=3)
    assert a[0]["sigma_blank_A"] == b[0]["sigma_blank_A"]
    assert a[2]["lod_M"].tolist() == b[2]["lod_M"].tolist()
    assert c[0]["sigma_blank_A"] != a[0]["sigma_blank_A"]
    frame = a[3].curves[LEVELS[0]]
    draws = {virtual_lod._noisy(frame, SPEC, "P.c_ox_mM", 0.0, 3, 3, t, r)[5]
             for t in range(3) for r in range(3)}  # fmt: skip
    assert len(draws) == 9


# ---------------------------------------------------------------- closed forms
@pytest.mark.slow
def test_dpv_lod_against_the_closed_form():
    """DPV, reversible couple, white σ: b = eq. 8.4.9's slope (measured 0.99898; the
    reader's vertex against the bracket's maximum), σ_blank = σ‖w‖ (‖w‖ = 0.491 at 2 mV
    steps: a parabola over 11 data and a line through two windows), LOD = 3.3·σ‖w‖/b;
    over N = 3, 5, 10 the LODs' mean is c4(N) of it and their relative SD √(1 − c4²)/c4,
    each within 4 standard errors of the Monte Carlo."""
    trials = 200
    s, by_n, table, res = predict(n_replicates=5, n_trials=trials, compare_n=(3, 10))
    b_ref = COTTRELL * PSI_DPV
    assert s["sensitivity_A_per_M"] / b_ref == pytest.approx(1.0, abs=3e-3)
    w = np.linalg.norm(blank_weights(res, DPV))
    assert 0.45 < w < 0.55  # the reader's geometry at 2 mV steps (measured 0.491)
    se_s = 1 / math.sqrt(2 * (s["n_blank_readings"] - 1))  # relative SE of a pooled SD
    assert s["sigma_blank_A"] / (SIGMA * w) == pytest.approx(1.0, abs=4 * se_s)
    lod_ref = 3.3 * SIGMA * w / b_ref
    assert s["LOD_M"] / lod_ref == pytest.approx(1.0, abs=4 * se_s + 3e-3)
    for _, row in by_n.iterrows():
        assert row["n_ok"] == trials and row["n_failed"] == 0
        rel = row["rel_sd_white"]
        # s itself: the χ² law (each experiment's own E_ref moves its operator a little)
        assert row["s_mean_A"] / (row["c4"] * SIGMA * w) == pytest.approx(
            1.0, abs=4 * rel / math.sqrt(trials))  # fmt: skip
        assert row["s_rel_sd"] / rel == pytest.approx(1.0, abs=4 / math.sqrt(2 * trials))
        # the LOD = 3.3s/b̂ as well, b̂ being precise at this signal
        assert row["lod_mean_M"] / (row["c4"] * lod_ref) == pytest.approx(
            1.0, abs=4 * rel / math.sqrt(trials) + 3e-3)  # fmt: skip
        assert row["lod_rel_sd"] / rel == pytest.approx(1.0, abs=4 / math.sqrt(2 * trials))
    rows = by_n.set_index("n_replicates")
    assert rows.loc[10, "lod_rel_sd"] < rows.loc[5, "lod_rel_sd"] < rows.loc[3, "lod_rel_sd"]


@pytest.mark.slow
def test_lod_scales_with_sigma_and_inverse_sensitivity():
    """σ × 2 doubles the LOD and the area × 2 (b × 2) halves it. The same seeds give the
    same draws, and σ_blank's readings are one linear operator (at the noise-free E_ref),
    so both hold to round-off."""
    base = predict(n_replicates=3, n_trials=20)[0]
    loud = predict(spec=replace(SPEC, level=2 * SIGMA), n_replicates=3, n_trials=20)[0]
    big = predict(el=Electrode(area_mm2=2.0), n_replicates=3, n_trials=20)[0]
    assert loud["sensitivity_A_per_M"] == pytest.approx(base["sensitivity_A_per_M"], rel=1e-12)
    assert loud["LOD_M"] / base["LOD_M"] == pytest.approx(2.0, rel=1e-9)
    assert big["sensitivity_A_per_M"] / base["sensitivity_A_per_M"] == pytest.approx(2.0, rel=1e-6)
    assert big["LOD_M"] / base["LOD_M"] == pytest.approx(0.5, rel=1e-6)


@pytest.mark.slow
def test_swv_lod_below_dpv_by_the_ratio_of_peak_functions():
    """Same couple, same grid (2 mV, t_p 10 ms), same per-datum σ and the same draws (the
    seeds follow the key, the level and the replicate, not the technique): SWV's net peak
    (0.912 at 50/2 mV) is about twice DPV's at 50 mV (0.4514), so the SWV LOD is
    (0.4514/0.912)·‖w_SWV‖/‖w_DPV‖ of the DPV one, ‖w‖ differing only by where the blanks
    are read (E_ref: E_1/2 for SWV, 25 mV past it for DPV). The SWV also runs on the
    MechanismSpec of the same couple (key c.<species>, a blank of zero current too)."""
    d, _, _, rd = predict(wave=DPV, n_replicates=5, n_trials=100)
    s, _, _, rs = predict(wave=SWV, n_replicates=5, n_trials=100)
    assert s["sensitivity_A_per_M"] / (COTTRELL * PSI_SWV) == pytest.approx(1.0, abs=3e-3)
    assert s["LOD_M"] < d["LOD_M"]
    w_ratio = np.linalg.norm(blank_weights(rs, SWV)) / np.linalg.norm(blank_weights(rd, DPV))
    ratio = s["LOD_M"] / d["LOD_M"]
    # 500 blank readings each, shared draws read through two different w: measured 0.475
    # against 0.491, within the pooled SDs' sampling error (about 3 % each)
    assert ratio == pytest.approx(PSI_DPV / PSI_SWV * w_ratio, rel=0.05)
    by = s["by_n"][0]["lod_median_M"] / d["by_n"][0]["lod_median_M"]
    assert by == pytest.approx(PSI_DPV / PSI_SWV, rel=0.1)  # one lab's median, paired draws
    spec_model = engine.as_spec(FAST)
    key = f"c.{spec_model.species[0].name}"
    m = predict(wave=SWV, model=spec_model, key=key, n_replicates=3, n_trials=5)[0]
    assert m["sensitivity_A_per_M"] == pytest.approx(s["sensitivity_A_per_M"], rel=1e-3)
    assert m["blank_curve"].startswith("zero current") and m["key"] == key


def test_cv_lod_reads_the_forward_peak():
    """CV, reversible couple: b = Randles–Ševčík (0.4463 nFA√(nfvD) per M) to 1 %, the
    blank's reading is linear in the data (smoothing, baseline and parabola are), and the
    LOD is 3.3·σ_blank/b."""
    s, by_n, table, res = predict(wave=CVW, n_replicates=3, n_trials=10)
    rs = 0.4463 * F * AREA * math.sqrt(f * 0.1 * D_SI) * 1e3
    assert s["sensitivity_A_per_M"] / rs == pytest.approx(1.0, abs=1e-2)
    assert s["LOD_M"] == pytest.approx(3.3 * s["sigma_blank_A"] / s["sensitivity_A_per_M"])
    assert (table["status"] == "ok").all() and s["peak"]["reader"].endswith("measure_cv")
    E = res.curves[LEVELS[0]]["potential_V"].to_numpy(float)
    how = calibrate.PeakSettings("CV")
    E_ref = float(res.table["Ep_f_V"].iloc[1])

    def read(y):
        row = calibrate.read_peak(calibrate.Curve("b", E, y, b"", scan_rate_V_s=0.1), how)
        return calibrate.blank_response(row, E_ref, -1.0)[0]

    rng = np.random.default_rng(2)
    y1, y2 = rng.standard_normal(E.size), rng.standard_normal(E.size)
    assert read(y1 + 2 * y2) == pytest.approx(read(y1) + 2 * read(y2), rel=1e-9)


# ---------------------------------------------------------------- the manual
@pytest.mark.slow
def test_manual_predicted_lod_example_runs(capsys):
    """Chapter 16.8's example (the block marked `# manual: lod`) runs as written and prints
    what the chapter says it prints."""
    text = (Path(__file__).parents[1] / "docs" / "manual" / "16_calibration.md").read_text(
        encoding="utf-8"
    )
    blocks = re.findall(r"```python\n(# manual: lod\n.*?)```", text, flags=re.S)
    assert len(blocks) == 1
    exec(compile(blocks[0], "16_calibration.md", "exec"), {"__name__": "manual"})
    printed = capsys.readouterr().out.strip()
    expected = text.split("The predicted LOD prints:\n\n```text\n", 1)[1].split("```", 1)[0]
    assert printed == expected.strip()


def test_swv_peak_function_matches_table_8_5_1():
    """psi_swv reproduces Table 8.5.1's 0.9186 at 50/5 mV, so its 50/2 mV value can stand
    in for the table where the tests use 2 mV steps."""
    assert psi_swv(0.05, 0.005) == pytest.approx(0.9186, abs=1e-4)
    assert PSI_SWV == pytest.approx(0.9122, abs=1e-4)


# ---------------------------------------------------------------- Regressions
def test_a_failed_blank_run_is_an_error_unless_the_bulk_is_empty():
    """Zero current stands in for the blank only when nothing is left in the bulk at
    c = 0; a blank's run that fails for another reason (here: Red in the bulk, and the run
    made to fail) is an error, not a silent zero."""
    both = replace(FAST, c_red_mM=1.0)

    def failing_at_zero(m, e, w):
        if m.c_ox_mM == 0:
            raise RuntimeError("solver failed")
        return sim(m, e, w)

    with pytest.raises(ValueError, match="blank's run"):
        virtual_lod.clean_series(both, EL, CVW, "P.c_ox_mM", LEVELS, failing_at_zero)
    assert virtual_lod._empty_bulk(replace(FAST, c_ox_mM=0.0))
    assert not virtual_lod._empty_bulk(replace(both, c_ox_mM=0.0))
    spec_model = engine.as_spec(FAST)
    name = spec_model.species[0].name
    assert virtual_lod._empty_bulk(spec_model.with_bulk(name, 0.0))
    res, blank, how = virtual_lod.clean_series(FAST, EL, CVW, "P.c_ox_mM", LEVELS, sim)
    assert how.startswith("zero current") and not blank["current_A"].any()


def test_sigma_blank_reads_every_blank_at_the_noise_free_e_ref():
    """σ_blank's readings are taken by one operator (the noise-free E_ref), so the same
    draws give the same σ_blank whatever the standards' noise did; E_ref is recorded."""
    s, _, table, res = predict(wave=CVW, n_replicates=3, n_trials=4)
    assert s["E_ref_V"] == pytest.approx(float(res.table["Ep_f_V"].iloc[1]), abs=1e-3)
    big = predict(wave=CVW, el=Electrode(area_mm2=3.0), n_replicates=3, n_trials=4)[0]
    assert big["sigma_blank_A"] == pytest.approx(s["sigma_blank_A"], rel=1e-9)


def test_two_concentrations_are_refused_before_anything_runs():
    """The noise-free line needs 3 points; two levels are refused by name at once."""
    calls = []
    with pytest.raises(ValueError, match="at least 3 concentrations"):
        virtual_lod.predict(FAST, EL, CVW, "P.c_ox_mM", [1e-3, 2e-3], SPEC,
                            lambda m, e, w: calls.append(1))  # fmt: skip
    assert not calls


def test_numpy_counts_do_not_overflow_the_budget():
    """Numpy integer counts are taken as Python ints, so the budget sees the true,
    huge number instead of a wrapped negative one."""
    d = virtual_lod.Design(n_trials=np.int64(2**60))
    assert d.readings(4) == 2**60 * 25 and d.readings(4) > 0
    with pytest.raises(api.LimitError):
        api.predict_lod(FAST, CVW, EL, "P.c_ox_mM", LEVELS, SPEC, n_trials=np.int64(2**60))


# ---------------------------------------------------------------- Regressions, part 2
def test_the_deadline_is_checked_after_the_last_experiment(monkeypatch):
    """A deadline that passes during the last experiment is noticed before returning
    (a fake clock: 0 s until the prediction ends, then 10 s)."""
    done = {"flag": False}
    real = virtual_lod.predict

    def ends_late(*a, **k):
        out = real(*a, **k)
        done["flag"] = True
        return out

    monkeypatch.setattr(virtual_lod, "predict", ends_late)
    monkeypatch.setattr(api.time, "monotonic", lambda: 10.0 if done["flag"] else 0.0)
    with pytest.raises(api.TimeoutExceededError, match="after the last experiment"):
        api.predict_lod(FAST, CVW, EL, "P.c_ox_mM", LEVELS, SPEC, n_replicates=2, n_trials=2,
                        timeout_s=5)  # fmt: skip


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"compare_n": tuple(range(2, 70))}, "at most 64"),
        ({"concentrations_mM": np.array(1e-3)}, "arguments"),
        ({"compare_n": np.array(3)}, "arguments"),
        ({"concentrations_mM": [1e-3, 2e-3, True]}, "boolean"),
        ({"concentrations_mM": [1e-3, 2e-3, np.bool_(True)]}, "boolean"),
        ({"smooth_V": np.bool_(True)}, "smooth_V"),
        ({"noise": noise.NoiseSpec(10**400, "absolute")}, "arguments"),
        ({"baseline": api.BaselineSpec(window_f=1)}, ""),
    ],
)
def test_malformed_arguments_are_input_errors(kw, match):
    """compare_n is never cut silently; 0-d arrays, huge ints, booleans and a
    baseline with a wrong field type are InputError, not TypeError or OverflowError."""
    args = {"concentrations_mM": LEVELS, "noise": SPEC} | kw
    with pytest.raises(api.InputError, match=match):
        api.predict_lod(FAST, CVW, EL, "P.c_ox_mM", args.pop("concentrations_mM"),
                        args.pop("noise"), **args)  # fmt: skip
