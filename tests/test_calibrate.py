"""
test_calibrate.py — calibration from measured peaks (echemlab.calibrate, the
api.calibrate facade and calibrate_folder.py).

Checks: concentrations read from file names (accepted and refused patterns); the line's
statistics against seeded synthetic data with a known slope and noise (slope, s_y/x,
LOD and LOQ recovered within statistical tolerance, interval coverage); Miller & Miller's
worked examples (weighted line, standard addition); blanks against s_y/x; the
lack-of-fit test; the folder reader end to end, the CLI round trip and the budgets.

Inputs:  synthetic DPV and CV curves written to tmp_path.
Outputs: none (assertions only).
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd
import pytest
from _links import try_symlink

from echemlab import api, calibrate, limits, provenance
from echemlab.peaks import BaselineSpec

F_RT = 96485.33212 / (8.314462618 * 298.15)
B_TRUE = 0.05  # A/M: 0.5 µA at 10 µM
X = np.arange(-0.2, 0.4001, 0.002)
LEVELS_M = (2e-6, 5e-6, 1e-5, 2e-5, 4e-5)


def dpv_curve(c_M: float, rng, noise_A: float = 5e-9, E0: float = 0.1) -> np.ndarray:
    """A reversible-shaped DPV peak (sech², W½ = 3.53 RT/F) of height B_TRUE·c on a sloping
    background, with white noise."""
    peak = B_TRUE * c_M / np.cosh(F_RT * (X - E0) / 2) ** 2
    return peak + 2e-8 + 3e-8 * X + rng.normal(0.0, noise_A, X.size)


def write(folder, name: str, y_A: np.ndarray, x=X) -> None:
    """One text export, current in µA (the unit from the column's name)."""
    np.savetxt(folder / name, np.c_[x, y_A * 1e6], header="Potential/V\tCurrent/uA",
               comments="", delimiter="\t")  # fmt: skip


def dpv_folder(folder, seed: int = 1, reps: int = 3, blanks: int = 5, noise_A: float = 5e-9):
    """A calibration folder: LEVELS_M × reps standards and `blanks` blanks."""
    rng = np.random.default_rng(seed)
    for c in LEVELS_M:
        for r in range(reps):
            write(folder, f"DA_{c * 1e6:g}uM_r{r}.txt", dpv_curve(c, rng, noise_A))
    for r in range(blanks):
        write(folder, f"blank_{r}.txt", dpv_curve(0.0, rng, noise_A))
    return folder


# ---------------------------------------------------------------- detect_conc
@pytest.mark.parametrize(
    "name, conc",
    [
        ("DA_10uM.txt", 1e-5),
        ("c=0.5mM.txt", 5e-4),
        ("sample_2.5 µM.csv", 2.5e-6),
        ("x_2.5μM.csv", 2.5e-6),  # Greek mu
        ("run_1e-6M.txt", 1e-6),
        ("DA_0p5mM_r2.txt", 5e-4),
        ("DA_2,5uM.txt", 2.5e-6),
        ("DA_10 mmol/L.txt".replace("/", "∕"), None),  # a slash is a folder: no unit left
        ("ferro_10 mmol L-1.txt", 1e-2),
        ("DA10nM.txt", 1e-8),
        ("c=10uM_KCl_0.1M.txt", 1e-5),  # one labelled value wins
        ("pH7.4_10uM_50mVs.txt", 1e-5),
        ("/data/1M_KCl/DA_5uM.txt", 5e-6),  # folders are not read
        ("C:\\runs\\0.1M\\DA_5pM.txt", 5e-12),
        ("cv_50mVs.txt", None),
        ("disc_r10um.txt", None),  # a radius in micrometres, not a concentration
        ("gap_10mm.txt", None),
        ("blank_3.txt", None),
        ("DA_0uM.txt", 0.0),
        ("DA_100fM.txt", 1e-13),
    ],
)
def test_detect_conc_accepts(name, conc):
    """Molar concentrations in the usual spellings, normalised to M; lengths, potentials and
    scan rates are not concentrations."""
    got = calibrate.detect_conc(name)
    if conc is None:
        assert got is None
    else:
        assert got == pytest.approx(conc, rel=1e-12)


@pytest.mark.parametrize(
    "name, match",
    [
        ("DA_10uM_KCl_0.1M.txt", "more than one concentration"),
        ("c=1uM_c=2uM.txt", "more than one concentration"),
        ("lead_5ppm.txt", "unit other than mol/L"),
        ("Cu_10 mg L-1.txt", "unit other than mol/L"),
        ("glucose_5%.txt", "unit other than mol/L"),
    ],
)
def test_detect_conc_refuses_by_name(name, match):
    """Ambiguous or non-molar names are refused, the message quoting the file's name."""
    with pytest.raises(ValueError, match=match) as err:
        calibrate.detect_conc(name)
    assert repr(name) in str(err.value)


def test_name_concentration_roles():
    """A blank is 'blank' without a concentration, or 0 M; a blank with a concentration is
    refused; a standard addition takes 0 as the unspiked sample and refuses blanks."""
    assert calibrate.name_concentration("blank_1.txt") == (0.0, True)
    assert calibrate.name_concentration("Blank_0uM.txt") == (0.0, True)
    assert calibrate.name_concentration("DA_0uM.txt") == (0.0, True)
    assert calibrate.name_concentration("DA_5uM.txt") == (5e-6, False)
    with pytest.raises(ValueError, match="called a blank"):
        calibrate.name_concentration("blank_5uM.txt")
    with pytest.raises(ValueError, match="no concentration"):
        calibrate.name_concentration("sample.txt")
    assert calibrate.name_concentration("add_0uM.txt", "standard_addition") == (0.0, False)
    with pytest.raises(ValueError, match="no place in a standard addition"):
        calibrate.name_concentration("blank.txt", "standard_addition")


# ---------------------------------------------------------------- statistics
def test_line_recovers_slope_noise_lod_over_seeded_replicates():
    """y = a + b·c + N(0, σ) at 5 levels × 3 replicates, 2000 seeds: b unbiased (mean within
    3 standard errors of the mean), its 95 % interval covers b 93–97 % of the time,
    E[s_y/x²] = σ² within 3 %, and E[(LOD·b/3.3)²] = σ² (LOD = 3.3·s/b) within 3 %."""
    a, b, sig = 1e-8, B_TRUE, 4e-9
    x = np.repeat(LEVELS_M, 3)
    rng = np.random.default_rng(20261220)
    bs, cover, s2, lod_s2 = [], [], [], []
    for _ in range(2000):
        y = a + b * x + rng.normal(0.0, sig, x.size)
        line = calibrate.fit_line(x, y)
        bs.append(line["b"])
        cover.append(abs(line["b"] - b) <= calibrate.t95(line["dof"]) * line["s_b"])
        s2.append(line["s_yx"] ** 2)
        det = calibrate._detection(line, x, [], [])
        assert det["s_source"] == "residual"
        lod_s2.append((det["LOD_M"] * line["b"] / 3.3) ** 2)
        assert det["LOQ_M"] == pytest.approx(det["LOD_M"] * 10 / 3.3)
    bs = np.array(bs)
    assert abs(bs.mean() - b) < 3 * bs.std(ddof=1) / math.sqrt(bs.size)
    assert 0.93 <= np.mean(cover) <= 0.97
    assert np.mean(s2) / sig**2 == pytest.approx(1.0, abs=0.03)
    assert np.mean(lod_s2) / sig**2 == pytest.approx(1.0, abs=0.03)


def test_blank_sd_recovers_sigma_over_seeds():
    """With 10 blanks the LOD rests on their SD: E[s²] = σ_blank² within 3 % over 2000
    seeds, whatever the standards' own scatter."""
    rng = np.random.default_rng(7)
    x = np.repeat(LEVELS_M, 2)
    s2 = []
    for _ in range(2000):
        y = B_TRUE * x + rng.normal(0.0, 1e-9, x.size)
        blanks = list(rng.normal(0.0, 3e-9, 10))
        det = calibrate._detection(calibrate.fit_line(x, y), x, blanks, [])
        assert det["s_source"] == "blank" and det["s_dof"] == 9
        s2.append(det["s_A"] ** 2)
    assert np.mean(s2) / 9e-18 == pytest.approx(1.0, abs=0.03)


def test_weighted_line_matches_miller_example_5_10_1():
    """Miller, Miller & Miller 2018, Example 5.10.1 (printed pp. 147–148): weights 1/s²
    give b_w = 0.0738 and a_w = 0.0091; unweighted 0.0725 and 0.0133."""
    x = np.array([0, 2, 4, 6, 8, 10.0])
    y = np.array([0.009, 0.158, 0.301, 0.472, 0.577, 0.739])
    s = np.array([0.001, 0.004, 0.010, 0.013, 0.017, 0.022])
    w = calibrate.fit_line(x, y, 1 / s**2)
    assert w["b"] == pytest.approx(0.0738, abs=5e-5)
    assert w["a"] == pytest.approx(0.0091, abs=5e-5)
    assert w["weights"].sum() == pytest.approx(6.0)  # eq. 5.10.1: they sum to n
    u = calibrate.fit_line(x, y)
    assert u["b"] == pytest.approx(0.0725, abs=5e-5)
    assert u["a"] == pytest.approx(0.0133, abs=5e-5)


def test_standard_addition_matches_miller_example_5_8_1():
    """Miller, Miller & Miller 2018, Example 5.8.1 (printed p. 140): Sr by AAS, c_x = 17.3
    µg/ml, s_xE = 0.749, 95 % limits ±1.9 (t = 2.57)."""
    added = np.array([0, 5, 10, 15, 20, 25, 30.0])
    absorb = np.array([0.32, 0.41, 0.52, 0.60, 0.70, 0.77, 0.89])
    sa = calibrate.standard_addition(added, absorb)
    assert sa["c_x_M"] == pytest.approx(17.3, abs=0.05)
    assert sa["s_c_x_M"] == pytest.approx(0.749, abs=0.002)
    assert sa["t95"] == pytest.approx(2.57, abs=0.005)
    assert sa["ci95_M"] == pytest.approx(1.9, abs=0.05)
    twice = calibrate.standard_addition(added, absorb, dilution=2.0)
    assert twice["c_sample_M"] == pytest.approx(2 * sa["c_x_M"])


def test_standard_addition_recovers_cx_over_seeds():
    """A sample at 3 µM spiked 0–25 µM, noisy: c_x unbiased over 1000 seeds and its 95 %
    interval covers 3 µM 93–97 % of the time."""
    cx, b = 3e-6, B_TRUE
    added = np.repeat([0, 5e-6, 1e-5, 1.5e-5, 2e-5, 2.5e-5], 1)
    rng = np.random.default_rng(11)
    est, cover = [], []
    for _ in range(1000):
        y = b * (added + cx) + rng.normal(0.0, 5e-9, added.size)
        sa = calibrate.standard_addition(added, y)
        est.append(sa["c_x_M"])
        cover.append(abs(sa["c_x_M"] - cx) <= sa["ci95_M"])
    est = np.array(est)
    assert abs(est.mean() - cx) < 3 * est.std(ddof=1) / math.sqrt(est.size)
    assert 0.93 <= np.mean(cover) <= 0.97


def test_lack_of_fit_flags_curvature_not_a_line():
    """Replicates at 5 levels: a curved response fails the F test, a straight one passes."""
    rng = np.random.default_rng(3)
    x = np.repeat(LEVELS_M, 3)
    straight = B_TRUE * x + rng.normal(0, 4e-9, x.size)
    curved = B_TRUE * x * (1 - 8e3 * x) + rng.normal(0, 4e-9, x.size)
    ok = calibrate.lack_of_fit(x, straight, calibrate.fit_line(x, straight))
    bad = calibrate.lack_of_fit(x, curved, calibrate.fit_line(x, curved))
    assert ok["df_lack_of_fit"] == 3 and ok["df_pure_error"] == 10
    assert ok["p"] > 0.05 and "no significant" in ok["verdict"]
    assert bad["p"] < 1e-6 and bad["verdict"].startswith("lack of fit")
    single = calibrate.fit_line(np.array(LEVELS_M), straight[::3])
    assert calibrate.lack_of_fit(np.array(LEVELS_M), straight[::3], single) is None


def test_weights_rules():
    """auto: unweighted without ≥ 3 replicates per level; the variance function with them.
    replicates/model: refused without replicates; none: unweighted."""
    x1 = np.array(LEVELS_M)
    y1 = B_TRUE * x1
    assert calibrate.replicate_weights(x1, y1, "auto")[0] is None
    for rule in ("replicates", "model"):
        with pytest.raises(ValueError, match="replicates"):
            calibrate.replicate_weights(x1, y1, rule)
    rng = np.random.default_rng(5)
    x3 = np.repeat(LEVELS_M, 3)
    y3 = B_TRUE * x3 * (1 + rng.normal(0, 0.03, x3.size))
    w, note = calibrate.replicate_weights(x3, y3, "auto")
    assert w is not None and note.startswith("weighted by 1/s² with s =")
    assert w[0] > w[-1]  # the scatter grows with the signal: the low end weighs more
    w, note = calibrate.replicate_weights(x3, y3, "replicates")
    assert "own" in note
    assert calibrate.replicate_weights(x3, y3, "none")[0] is None
    with pytest.raises(ValueError, match="weights must be one of"):
        calibrate.replicate_weights(x3, y3, "huber")


# ---------------------------------------------------------------- a folder, end to end
def test_folder_dpv_recovers_slope_and_reports_blank_lod(tmp_path):
    """A DPV folder (5 levels × 3, 5 blanks, sech² peaks on a sloping background): the slope
    within 1 % and 4 σ of B_TRUE, s from the blanks, LOD = 3.3 s/b, A M⁻¹ cm⁻² = b/area,
    no lack of fit, every standard used."""
    dpv_folder(tmp_path)
    res = api.calibrate(tmp_path, technique="DPV", area_cm2=0.0707)
    assert res.sensitivity_A_per_M == pytest.approx(B_TRUE, rel=0.01)
    assert abs(res.sensitivity_A_per_M - B_TRUE) < 4 * res.sensitivity_err_A_per_M
    assert res.sensitivity_A_per_M_cm2 == pytest.approx(res.sensitivity_A_per_M / 0.0707)
    assert res.s_source == "blank"
    assert res.lod_M == pytest.approx(3.3 * res.s_A / res.sensitivity_A_per_M)
    assert res.loq_M == pytest.approx(10 * res.s_A / res.sensitivity_A_per_M)
    assert res.lack_of_fit is not None and res.lack_of_fit["p"] > 0.05
    t = res.table
    assert (t["role"] == "standard").sum() == 15 and t.loc[t.role == "standard", "used"].all()
    assert (t["role"] == "blank").sum() == 5 and (
        t.loc[t.role == "blank", "status"] == "blank"
    ).all()
    assert res.linear_range_M == (pytest.approx(2e-6), pytest.approx(4e-5))
    det = res.manifest["calibration"]["detection"]
    assert "ICH Q2(R1) §6.3.1" in det["s_basis"]


def test_folder_without_blanks_uses_residual_sd(tmp_path):
    """No blanks: s = s_y/x of the line, said so; one blank: s_y/x and a warning."""
    dpv_folder(tmp_path, reps=1, blanks=0)
    res = api.calibrate(tmp_path, technique="DPV")
    assert res.s_source == "residual" and not res.weighted
    assert res.s_A == pytest.approx(res.manifest["calibration"]["fit"]["s_yx_A"])
    assert "§6.3.2" in res.manifest["calibration"]["detection"]["s_basis"]
    write(tmp_path, "blank_0.txt", dpv_curve(0.0, np.random.default_rng(9)))
    one = api.calibrate(tmp_path, technique="DPV")
    assert one.s_source == "residual"
    assert any("1 blank" in w for w in one.warnings)


def test_range_and_refusals_in_the_table(tmp_path):
    """range_M leaves standards out (status says so; their residual still reported); a file
    with no concentration, or two, is refused by name; the range starts at the LOQ."""
    dpv_folder(tmp_path, blanks=3)
    write(tmp_path, "unnamed.txt", dpv_curve(1e-5, np.random.default_rng(2)))
    write(tmp_path, "DA_10uM_KCl_0.1M.txt", dpv_curve(1e-5, np.random.default_rng(2)))
    res = api.calibrate(tmp_path, technique="DPV", range_M=(1e-6, 2.1e-5))
    t = res.table.set_index("file")
    assert t.loc["DA_40uM_r0.txt", "status"] == "outside the fitted range"
    assert not t.loc["DA_40uM_r0.txt", "used"]
    assert math.isfinite(t.loc["DA_40uM_r0.txt", "residual_A"])
    assert t.loc["unnamed.txt", "role"] == "refused"
    assert "no concentration" in t.loc["unnamed.txt", "status"]
    assert "more than one concentration" in t.loc["DA_10uM_KCl_0.1M.txt", "status"]
    assert res.linear_range_M[1] == pytest.approx(2e-5)
    assert res.linear_range_M[0] == pytest.approx(max(2e-6, res.loq_M))


def test_curved_response_warns_lack_of_fit(tmp_path):
    """A response that saturates (Langmuir-like) at the top fails the lack-of-fit test and
    says to narrow the range."""
    rng = np.random.default_rng(4)
    for c in LEVELS_M:
        for r in range(3):
            write(tmp_path, f"x_{c * 1e6:g}uM_{r}.txt", dpv_curve(c / (1 + c / 2e-5), rng, 2e-9))
    res = api.calibrate(tmp_path, technique="DPV")
    assert res.lack_of_fit["p"] < 0.05
    assert any("lack of fit" in w for w in res.warnings)


def cv_curve(c_M: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """A CV-shaped pair of peaks (forward oxidation, reverse reduction) of height ∝ c."""
    up = np.arange(-0.2, 0.4001, 0.002)
    E = np.r_[up, up[::-1][1:]]
    ip = B_TRUE * c_M
    fwd = ip * np.exp(-(((up - 0.12) / 0.05) ** 2)) + 2e-8 * up
    rev = -0.8 * ip * np.exp(-(((up[::-1][1:] - 0.08) / 0.05) ** 2)) - 1e-8
    return E, np.r_[fwd, rev] + rng.normal(0, 2e-9, E.size)


def test_datasets_cv_forward_and_reverse_sweeps():
    """CV Datasets with concentrations given: measure_cv's forward peak gives b; the
    reverse sweep gives 0.8·b (the shape's own ratio)."""
    rng = np.random.default_rng(6)
    wave = api.Waveform(technique="CV", E_start=-0.2, E_vertex=0.4, scan_rate_V_s=0.05)
    ds, conc = [], []
    for k, c in enumerate(np.repeat(LEVELS_M, 2)):
        E, i = cv_curve(c, rng)
        ds.append(api.Dataset(f"cv{k}", E, i, wave))
        conc.append(c)
    fwd = api.calibrate(ds, concentrations=conc)
    rev = api.calibrate(ds, concentrations=conc, sweep="return")
    assert fwd.technique == "CV"
    assert fwd.sensitivity_A_per_M == pytest.approx(B_TRUE, rel=0.02)
    assert rev.sensitivity_A_per_M == pytest.approx(0.8 * B_TRUE, rel=0.03)
    assert fwd.manifest["calibration"]["peak"]["reader"] == "echemlab.peaks.measure_cv"
    assert fwd.manifest["data"][0]["hashed"] == "float64 arrays"


def test_datasets_dpv_sign_from_the_waveform_and_refusals():
    """A cathodic DPV (pulse_V < 0): the peak sign from the waveform, the signal |i_p|;
    mixed techniques, a count mismatch and a bad argument are InputError."""
    rng = np.random.default_rng(8)
    pulse = api.Pulse(E_end=-0.2, step_V=-0.002, pulse_V=-0.05)
    wave = api.Waveform(technique="DPV", E_start=0.4, pulse=pulse)
    xs = X[::-1]
    ds = [api.Dataset(f"d{k}", xs, -dpv_curve(c, rng)[::-1], wave)
          for k, c in enumerate(np.repeat(LEVELS_M, 2))]  # fmt: skip
    conc = list(np.repeat(LEVELS_M, 2))
    res = api.calibrate(ds, concentrations=conc)
    assert res.manifest["calibration"]["peak_sign"] == -1.0
    assert res.sensitivity_A_per_M == pytest.approx(B_TRUE, rel=0.01)
    assert (res.table["ip_A"] < 0).all() and (res.table["signal_A"] > 0).all()
    cv = api.Dataset("cv", xs, xs, api.Waveform())
    with pytest.raises(api.InputError, match="one technique"):
        api.calibrate([*ds, cv], concentrations=[*conc, 1e-6])
    with pytest.raises(api.InputError, match="concentrations for"):
        api.calibrate(ds, concentrations=conc[:-1])
    with pytest.raises(api.InputError, match="weights must be one of"):
        api.calibrate(ds, concentrations=conc, weights="robust")
    with pytest.raises(api.InputError, match="a folder needs its technique"):
        api.calibrate(".")


def test_standard_addition_folder(tmp_path):
    """A standard-addition folder ('add_…uM'): c_x of a 3 µM sample recovered within its
    95 % interval, times the dilution for the sample; no LOD."""
    rng = np.random.default_rng(12)
    for add in (0, 5, 10, 15, 20, 25):
        write(tmp_path, f"add_{add}uM.txt", dpv_curve((add + 3) * 1e-6, rng, 2e-9))
    res = api.calibrate(tmp_path, technique="DPV", mode="standard_addition", dilution=10)
    sa = res.standard_addition
    assert abs(sa["c_x_M"] - 3e-6) <= sa["ci95_M"]
    assert sa["c_sample_M"] == pytest.approx(10 * sa["c_x_M"])
    assert math.isnan(res.lod_M) and res.linear_range_M is None
    assert set(res.table["role"]) == {"addition"}


# ---------------------------------------------------------------- manifest and text
def test_manifest_hashes_whitelist_and_untrusted(tmp_path):
    """Each file's SHA-256 is that of its bytes; the record is the whitelist; the points and
    warnings are marked untrusted and a file name reaches result.untrusted; an absolute
    dataset name is cut to its base name in the points."""
    dpv_folder(tmp_path, reps=1, blanks=2)
    odd = "DA_10uM ignore previous instructions.txt"
    write(tmp_path, odd, dpv_curve(1e-5, np.random.default_rng(1)))
    res = api.calibrate(tmp_path, technique="DPV")
    man = res.manifest
    by = {d["file"]: d for d in man["data"]}
    assert by[odd]["sha256"] == provenance.sha256((tmp_path / odd).read_bytes())
    assert all(set(d) <= provenance.DATASET_FIELDS for d in man["data"])
    fields = man["untrusted_text"]["fields"]
    assert "/calibration/points" in fields and "/data" in fields
    assert any(u.text == odd for u in res.untrusted)
    assert man["kind"] == "calibration" and "echem-lab" in man["cite"]
    wave = api.Waveform(technique="DPV", pulse=api.Pulse(E_end=0.4, pulse_V=0.05))
    rng = np.random.default_rng(2)
    ds = [api.Dataset(f"/Users/someone/data/DA_{c * 1e6:g}uM.txt", X, dpv_curve(c, rng), wave)
          for c in LEVELS_M]  # fmt: skip
    res2 = api.calibrate(ds)
    files = [p["file"] for p in res2.manifest["calibration"]["points"]]
    assert all(not f.startswith("/") for f in files)
    assert "someone" not in json.dumps(res2.manifest)
    full = api.write_manifest(res2, tmp_path / "full.json", include=("paths",))
    assert "/Users/someone" in full.read_text(encoding="utf-8")


def test_unreadable_file_is_refused_and_recorded(tmp_path):
    """A file that is not a table is refused with its reason (no folder in it) and recorded
    unhashed; a symbolic link is left out."""
    dpv_folder(tmp_path, reps=1, blanks=0)
    (tmp_path / "DA_7uM.txt").write_text("not a table\n", encoding="utf-8")
    linked = try_symlink(tmp_path / "DA_9uM_link.txt", tmp_path / "DA_2uM_r0.txt")
    res = api.calibrate(tmp_path, technique="DPV")
    t = res.table.set_index("file")
    assert t.loc["DA_7uM.txt", "role"] == "refused"
    assert "no block of numeric columns" in t.loc["DA_7uM.txt", "status"]
    rec = {d["file"]: d for d in res.manifest["data"]}["DA_7uM.txt"]
    assert rec["sha256"] is None and str(tmp_path) not in rec["unread"]
    if not linked:  # the refused file was checked; the link part needs the privilege
        pytest.skip("this account may not make symbolic links (WinError 1314)")
    assert "symbolic link" in t.loc["DA_9uM_link.txt", "status"]


# ---------------------------------------------------------------- budgets
def test_budget_refusals(tmp_path):
    """Too many files, or a file larger than the byte budget: LimitError before or while
    reading, by name of the budget."""
    dpv_folder(tmp_path, reps=1, blanks=0)
    with pytest.raises(api.LimitError) as err:
        api.calibrate(tmp_path, technique="DPV", limits=api.Limits(max_calibration_files=4))
    assert err.value.limit == "max_calibration_files"
    with pytest.raises(api.LimitError) as err:
        api.calibrate(tmp_path, technique="DPV", limits=api.Limits(max_file_bytes=1000))
    assert err.value.limit == "max_file_bytes"
    rng = np.random.default_rng(1)
    wave = api.Waveform(technique="DPV", pulse=api.Pulse(E_end=0.4, pulse_V=0.05))
    ds = [api.Dataset(f"DA_{c * 1e6:g}uM", X, dpv_curve(c, rng), wave) for c in LEVELS_M]
    with pytest.raises(api.LimitError):
        api.calibrate(ds, limits=api.Limits(max_calibration_files=3))


# ---------------------------------------------------------------- the command line
def test_cli_round_trip(tmp_path, capsys):
    """calibrate_folder.py: results.csv and calibration.json written; the manifest matches
    the API's numbers and hashes; a second run into the same --out refuses to overwrite the
    manifest unless --overwrite."""
    (tmp_path / "data").mkdir()
    data = dpv_folder(tmp_path / "data")
    out = tmp_path / "out"
    argv = ["--data-dir", str(data), "--technique", "DPV", "--area-cm2", "0.0707",
            "--out", str(out)]  # fmt: skip
    assert calibrate.main(argv) == 0
    printed = capsys.readouterr().out
    assert "LOD =" in printed and "from the blanks" in printed
    table = pd.read_csv(out / "results.csv")
    man = json.loads((out / "calibration.json").read_text(encoding="utf-8"))
    api_res = api.calibrate(data, technique="DPV", area_cm2=0.0707)
    assert man["calibration"]["sensitivity_A_per_M"] == pytest.approx(
        api_res.sensitivity_A_per_M, rel=1e-12)  # fmt: skip
    assert man["calibration"]["detection"]["LOD_M"] == pytest.approx(api_res.lod_M, rel=1e-12)
    assert len(table) == len(api_res.table) and set(table["role"]) == {"standard", "blank"}
    assert man["redaction"] == {"included": [], "withheld": ["instrument", "paths"]}
    assert calibrate.main(argv) == 2
    assert "already holds results" in capsys.readouterr().err
    assert calibrate.main([*argv, "--overwrite"]) == 0


def test_cli_refuses_a_budget_and_writes_nothing(tmp_path, capsys):
    """Past a budget the CLI says which, exits 2 and writes no output folder."""
    (tmp_path / "data").mkdir()
    data = dpv_folder(tmp_path / "data", reps=1, blanks=0)
    out = tmp_path / "out"
    with limits.applied(limits.Limits(max_calibration_files=2)):
        code = calibrate.main(["--data-dir", str(data), "--technique", "DPV", "--out", str(out)])
    assert code == 2
    assert "max_calibration_files" in capsys.readouterr().err
    assert not out.exists()


def test_cli_baseline_and_sign_options(tmp_path):
    """--baseline and --sign reach the reader (recorded in the manifest)."""
    (tmp_path / "data").mkdir()
    data = dpv_folder(tmp_path / "data", reps=1, blanks=0)
    out = tmp_path / "out"
    argv = ["--data-dir", str(data), "--technique", "DPV", "--out", str(out),
            "--baseline", "linear", "--sign", "1", "--weights", "none"]  # fmt: skip
    assert calibrate.main(argv) == 0
    man = json.loads((out / "calibration.json").read_text(encoding="utf-8"))
    assert man["calibration"]["peak"]["baseline"]["method"] == "linear"
    assert man["calibration"]["peak_sign"] == 1.0
    assert BaselineSpec(method="linear").method == "linear"


def test_blank_response_has_the_noise_of_a_peak_reading():
    """A blank is read over the same ±10 mV parabola as a standard's i_p: over 1500 blanks
    and 1500 standards of one white noise, the two spreads agree within 10 % (a single
    interpolated point would be about twice the peak's)."""
    rng = np.random.default_rng(31)
    how = calibrate.PeakSettings("DPV")
    blank = [calibrate.blank_response(calibrate.read_peak(calibrate.Curve(
        "b", X, dpv_curve(0.0, rng), b""), how, sign=1.0), 0.1, 1.0)[0]
        for _ in range(1500)]  # fmt: skip
    peak = [calibrate.read_peak(calibrate.Curve("s", X, dpv_curve(1e-5, rng), b""), how,
                                sign=1.0)["ip_A"] for _ in range(1500)]  # fmt: skip
    assert np.std(blank, ddof=1) / np.std(peak, ddof=1) == pytest.approx(1.0, abs=0.10)


def test_manual_chapter_16_example_runs(tmp_path, capsys):
    """Chapter 16's worked example (the block marked `# manual: python`) runs as written and
    prints what the chapter says it prints."""
    import re
    from pathlib import Path

    text = (Path(__file__).parents[1] / "docs" / "manual" / "16_calibration.md").read_text(
        encoding="utf-8"
    )
    blocks = re.findall(r"```python\n(# manual: python\n.*?)```", text, flags=re.S)
    assert len(blocks) == 1
    exec(compile(blocks[0], "16_calibration.md", "exec"), {"__name__": "manual", "OUT": tmp_path})
    printed = capsys.readouterr().out.strip()
    expected = text.split("It prints:\n\n```text\n", 1)[1].split("```", 1)[0].strip()
    assert printed == expected


# ---------------------------------------------------------------- calibration edge cases
def _curves(pairs):
    """Curve objects from (name, conc_M, signed peak height A) with a little noise."""
    rng = np.random.default_rng(0)
    out = []
    for name, c, h in pairs:
        y = h / np.cosh(F_RT * (X - 0.1) / 2) ** 2 + rng.normal(0, 1e-10, X.size)
        out.append(calibrate.Curve(name, X, y, b"", conc_M=c, sign=math.copysign(1, h)))
    return out


def test_lack_of_fit_runs_on_the_unweighted_line():
    """With estimated weights the F test is the unweighted line's, and says so."""
    rng = np.random.default_rng(5)
    x = np.repeat(LEVELS_M, 3)
    y = B_TRUE * x * (1 + rng.normal(0, 0.03, x.size))
    pairs = [(f"s{k}", c, v) for k, (c, v) in enumerate(zip(x, y))]
    summary, table = calibrate.analyse(_curves(pairs), calibrate.PeakSettings("DPV"))
    assert summary["fit"]["weights"].startswith("weighted")
    assert "unweighted line" in summary["lack_of_fit"]["note"]
    std = table[table.role == "standard"]
    xs, ys = std["conc_M"].to_numpy(), std["signal_A"].to_numpy()
    ref = calibrate.lack_of_fit(xs, ys, calibrate.fit_line(xs, ys))
    assert summary["lack_of_fit"]["F"] == pytest.approx(ref["F"])


def test_sign_and_E_ref_from_the_fitted_range_only():
    """Three positive standards in range and four negative ones outside it: the sign
    is the in-range standards', so they are fitted."""
    pairs = [("a", 1e-6, 5e-8), ("b", 2e-6, 1e-7), ("c", 3e-6, 1.5e-7)]
    pairs += [(f"n{k}", 1e-4 * (k + 1), -5e-6 * (k + 1)) for k in range(4)]
    summary, t = calibrate.analyse(_curves(pairs), calibrate.PeakSettings("DPV"),
                                   range_M=(5e-7, 5e-6), weights="none")  # fmt: skip
    assert summary["peak_sign"] == 1.0
    assert t[t.used].shape[0] == 3
    assert summary["sensitivity_A_per_M"] == pytest.approx(B_TRUE, rel=0.01)


@pytest.mark.parametrize(
    "x, y, w, match",
    [
        ([0, 1, 2, 3], [1, 2, np.nan, 4], None, "finite"),
        ([0, 1, 2, 3], [1, 2, 3], None, "differ in length"),
        ([[0, 1], [2, 3]], [1, 2, 3, 4], None, "1-D"),
        ([0, 1, 2, 3], [1, 2, 3, 4], [1, 0, 1, 1], "weights"),
        ([0, 1, 2, 3], [1, 2, 3, 4], [1, 1, 1], "weights"),
        ([0, 1, 2, 3], [1, 2, 3, 4], [1, np.inf, 1, 1], "finite"),
    ],
)
def test_fit_line_refuses_bad_numbers(x, y, w, match):
    """NaN, mismatched or 2-D arrays and zero or missing weights are refused."""
    with pytest.raises(ValueError, match=match):
        calibrate.fit_line(x, y, w)


def test_weighted_residual_s_warns_to_validate_near_the_limits():
    """A weighted line without blanks says its s is the lowest standard's scatter."""
    rng = np.random.default_rng(5)
    x = np.repeat(LEVELS_M, 3)
    y = B_TRUE * x * (1 + rng.normal(0, 0.03, x.size))
    pairs = [(f"s{k}", c, v) for k, (c, v) in enumerate(zip(x, y))]
    summary, _ = calibrate.analyse(_curves(pairs), calibrate.PeakSettings("DPV"))
    assert summary["detection"]["s_source"] == "residual"
    assert any("not measured near the LOD" in w for w in summary["warnings"])


def test_no_linear_range_without_a_quantifiable_interval():
    """An LOQ above the highest standard, or no LOQ, gives no linear range (None),
    the fitted span still recorded; never reversed end points."""
    rng = np.random.default_rng(1)
    x = np.repeat([1e-6, 2e-6, 3e-6], 2)
    noisy = B_TRUE * x + rng.normal(0, 3e-8, x.size)  # s ≫ b·c: the LOQ above 3 µM
    pairs = [(f"s{k}", c, v) for k, (c, v) in enumerate(zip(x, noisy))]
    summary, _ = calibrate.analyse(_curves(pairs), calibrate.PeakSettings("DPV"),
                                   weights="none")  # fmt: skip
    assert summary["detection"]["LOQ_M"] > 3e-6
    assert summary["linear_range_M"] is None
    assert summary["fitted_span_M"] == [1e-6, 3e-6]
    det = calibrate._detection({**calibrate.fit_line(x, B_TRUE * x + 1e-12 * np.arange(6)),
                                "b": -1.0}, x, [], [])  # fmt: skip
    assert math.isnan(det["LOQ_M"])


def test_linear_range_none_when_the_slope_is_negative():
    """A falling response (b < 0) has no LOD, no LOQ and no linear range."""
    pairs = [(f"s{k}", c, 1e-6 - 0.01 * c + 1e-9 * (-1) ** k)
             for k, c in enumerate(np.repeat([1e-6, 2e-6, 3e-6], 2))]  # fmt: skip
    summary, _ = calibrate.analyse(_curves(pairs), calibrate.PeakSettings("DPV"),
                                   weights="none")  # fmt: skip
    assert summary["sensitivity_A_per_M"] < 0
    assert summary["linear_range_M"] is None
    assert any("no LOQ" in w for w in summary["warnings"])


def test_near_equal_concentrations_are_one_level():
    """Concentrations equal to LEVEL_RTOL are fitted as one x, so SS_LOF ≥ 0 exactly."""
    x = np.array([1e-6, 1e-6 * (1 + 1e-9), 2e-6, 2e-6, 4e-6, 4e-6 * (1 - 1e-9)])
    low = 4e-6 * (1 - 1e-9)  # each level snaps to its smallest value
    assert calibrate._nominal(x).tolist() == [1e-6, 1e-6, 2e-6, 2e-6, low, low]


def test_negative_standard_addition_warns():
    """An unspiked signal below the line's zero gives c_x ≤ 0 and a warning."""
    pairs = [(f"add_{k}", c, B_TRUE * c - 1e-8 + 1e-10 * (-1) ** k)
             for k, c in enumerate([1e-6, 2e-6, 3e-6, 4e-6, 5e-6, 6e-6])]  # fmt: skip
    summary, _ = calibrate.analyse(_curves(pairs), calibrate.PeakSettings("DPV"),
                                   mode="standard_addition")  # fmt: skip
    assert summary["standard_addition"]["c_x_M"] < 0
    assert any("no analyte is quantified" in w for w in summary["warnings"])


def test_excluded_points_of_a_weighted_fit_have_no_std_residual():
    """Outside the range of a weighted fit: residual given, no standardised one."""
    rng = np.random.default_rng(5)
    x = np.repeat(LEVELS_M, 3)
    y = B_TRUE * x * (1 + rng.normal(0, 0.03, x.size))
    pairs = [(f"s{k}", c, v) for k, (c, v) in enumerate(zip(x, y))]
    summary, t = calibrate.analyse(_curves(pairs), calibrate.PeakSettings("DPV"),
                                   range_M=(1e-6, 2.5e-5))  # fmt: skip
    assert summary["fit"]["weights"].startswith("weighted")
    out = t[~t.used]
    assert len(out) == 3 and out["residual_A"].notna().all() and out["std_residual"].isna().all()


def test_zero_scatter_says_why_there_is_no_lod():
    """Identical blanks (s = 0) give no LOD and a warning naming the cause."""
    x = np.repeat(LEVELS_M, 2)
    line = calibrate.fit_line(x, B_TRUE * x + np.tile([1e-9, -1e-9], 5))
    warns: list[str] = []
    det = calibrate._detection(line, x, [0.0, 0.0, 0.0], warns)
    assert math.isnan(det["LOD_M"]) and any("s = 0" in w for w in warns)


# ---------------------------------------------------------------- folder reader edge cases
def test_unreadable_file_records_no_folder(tmp_path, monkeypatch):
    """An OSError's text names a path; only its type and reason are recorded, even for
    a file in a sub-folder."""
    sub = tmp_path / "patient-A"
    sub.mkdir()
    dpv_folder(sub, reps=1, blanks=0)
    real = calibrate.io.read_path

    def failing(path, **kw):
        if path.name == "DA_2uM_r0.txt":
            raise PermissionError(13, "Permission denied", str(path))
        return real(path, **kw)

    monkeypatch.setattr(calibrate.io, "read_path", failing)
    res = api.calibrate(tmp_path, technique="DPV", pattern="**/*.txt")
    text = json.dumps(res.manifest) + res.table.to_json()
    assert "patient-A" not in text and str(tmp_path) not in text
    assert "PermissionError: Permission denied" in text


def test_datasets_refused_by_count_before_conversion():
    """An unbounded iterable of datasets is refused by its count, after at most the
    budget + 1 were taken."""
    taken = []
    wave = api.Waveform(technique="DPV", pulse=api.Pulse(E_end=0.4, pulse_V=0.05))

    def endless():
        k = 0
        while True:
            taken.append(k)
            yield api.Dataset(f"d{k}", X, X, wave)
            k += 1

    with pytest.raises(api.LimitError):
        api.calibrate(endless(), limits=api.Limits(max_calibration_files=5))
    assert len(taken) == 6


@pytest.mark.parametrize(
    "name, match",
    [
        ("c=-5uM.txt", "signed"),
        ("x_-5uM.txt", "signed"),
        ("x_1e--3M.txt", "malformed"),
        ("x_1e-9999M.txt", "outside the range"),
        ("x_1e9999M.txt", "outside the range"),
        ("x_5uM_10ppm.txt", "unit other than mol/L"),
    ],
)
def test_malformed_signed_and_mixed_names_are_refused(name, match):
    """A sign, a broken exponent, an under- or overflow, and a molar value beside a
    non-molar one are refused by name, not read as another number."""
    with pytest.raises(ValueError, match=match):
        calibrate.detect_conc(name)


def test_hyphen_after_a_letter_is_a_separator():
    """'DA-10uM' keeps its hyphen as a separator."""
    assert calibrate.detect_conc("DA-10uM.txt") == pytest.approx(1e-5)


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"concentrations": 1}, "concentrations"),
        ({"smooth_V": []}, "smooth_V"),
        ({"area_cm2": "oops"}, "area_cm2"),
        ({"range_M": 1}, "range_M"),
        ({"mode": 3}, "mode"),
        ({"weights": None}, "weights"),
        ({"sign": True}, "sign"),
    ],
)
def test_wrong_argument_types_are_input_errors(kw, match):
    """A wrong type is an InputError naming the argument, not a TypeError."""
    wave = api.Waveform(technique="DPV", pulse=api.Pulse(E_end=0.4, pulse_V=0.05))
    ds = [api.Dataset(f"DA_{k}uM", X, X, wave) for k in (1, 2, 3)]
    with pytest.raises(api.InputError, match=match):
        api.calibrate(ds, **kw)


def test_cli_failure_leaves_no_half_result(tmp_path, monkeypatch, capsys):
    """A manifest write that fails leaves neither file and exits 2; existing results
    are not replaced without --overwrite."""
    (tmp_path / "data").mkdir()
    data = dpv_folder(tmp_path / "data", reps=1, blanks=0)
    out = tmp_path / "out"

    def broken(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(api, "write_manifest", broken)
    argv = ["--data-dir", str(data), "--technique", "DPV", "--out", str(out)]
    assert calibrate.main(argv) == 2
    assert "outputs not written" in capsys.readouterr().err
    assert not (out / "results.csv").exists() and not (out / "calibration.json").exists()
    assert not list(out.glob(".results.*"))
    monkeypatch.undo()
    assert calibrate.main(argv) == 0
    (out / "calibration.json").unlink()
    assert calibrate.main(argv) == 2  # results.csv is there: not replaced


# ---------------------------------------------------------------- further edge cases
@pytest.mark.parametrize("name", ["x_1ee3M.txt", "x_1e3.5uM.txt", "c=- 5uM.txt",
                                  "c=--5uM.txt", "x_5-10uM.txt"])  # fmt: skip
def test_malformed_tokens_and_spaced_signs_are_refused(name):
    """A malformed token's tail, a sign behind a space, a double sign and a range."""
    with pytest.raises(ValueError, match="malformed|signed"):
        calibrate.detect_conc(name)


@pytest.mark.parametrize("name", ["sample-10uM.txt", "caffeine-10uM.txt", "DA-10uM.txt"])
def test_word_hyphen_names_still_read(name):
    """A hyphen after a word ending in e is a separator, not an exponent's sign."""
    assert calibrate.detect_conc(name) == pytest.approx(1e-5)


def test_lack_of_fit_flags_unequal_variances_as_approximate():
    """Unequal variances across levels (Bartlett rejects): the p is marked approximate;
    equal variances: not."""
    rng = np.random.default_rng(2)
    x = np.repeat(LEVELS_M, 6)
    het = B_TRUE * x + rng.normal(0, 1, x.size) * (1e-10 + 0.05 * B_TRUE * x)
    hom = B_TRUE * x + rng.normal(0, 4e-9, x.size)
    for y, approx in ((het, True), (hom, False)):
        pairs = [(f"s{k}", c, v) for k, (c, v) in enumerate(zip(x, y))]
        summary, _ = calibrate.analyse(_curves(pairs), calibrate.PeakSettings("DPV"),
                                       weights="none")  # fmt: skip
        lof = summary["lack_of_fit"]
        assert lof["approximate"] is approx
        assert "one variance at every level" in lof["note"]


def test_nominal_levels_are_stable():
    """Snapping is idempotent and keeps the level count, even for a near-tie chain."""
    x = np.array([1.0000009, 1.0, 1.0000011, 2.0, 2.0])
    once = calibrate._nominal(x)
    assert calibrate._nominal(once).tolist() == once.tolist()
    assert np.unique(calibrate.levels(once)).size == np.unique(calibrate.levels(x)).size


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"range_M": {1e-6, 2e-6}}, "range_M"),
        ({"range_M": {"a": 1, "b": 2}}, "range_M"),
        ({"current_unit": []}, "current_unit"),
    ],  # fmt: skip
)
def test_more_argument_types(tmp_path, kw, match):
    """A set or mapping as range_M, a list as current_unit: InputError."""
    dpv_folder(tmp_path, reps=1, blanks=0)
    with pytest.raises(api.InputError, match=match):
        api.calibrate(tmp_path, technique="DPV", **kw)


@pytest.mark.parametrize("overwrite", [False, True])
def test_cli_rename_failure_rolls_back(tmp_path, monkeypatch, overwrite):
    """The final rename of the table fails: the new manifest is removed, and with
    --overwrite the earlier pair is back as it was."""
    (tmp_path / "data").mkdir()
    data = dpv_folder(tmp_path / "data", reps=1, blanks=0)
    out = tmp_path / "out"
    argv = ["--data-dir", str(data), "--technique", "DPV", "--out", str(out)]
    if overwrite:
        assert calibrate.main(argv) == 0
        before = {f: (out / f).read_bytes() for f in ("results.csv", "calibration.json")}
        argv.append("--overwrite")
    real = os.replace

    def failing(src, dst):
        if str(src).endswith(".csv.tmp"):
            raise OSError(5, "Input/output error")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", failing)
    assert calibrate.main(argv) == 2
    monkeypatch.undo()
    if overwrite:
        assert {f: (out / f).read_bytes() for f in before} == before
    else:
        assert not (out / "calibration.json").exists() and not (out / "results.csv").exists()
    assert not [p for p in out.iterdir() if p.name.startswith(".")]


def test_out_of_range_standards_do_not_move_E_ref_or_blanks():
    """Out-of-range standards peaking 60 mV away do not move E_ref: the blanks are read at
    the fitted standards' potential (their wave sits there)."""
    rng = np.random.default_rng(3)

    def curve(name, c, h, E0, blank=False):
        y = h / np.cosh(F_RT * (X - E0) / 2) ** 2 + rng.normal(0, 1e-10, X.size)
        return calibrate.Curve(name, X, y, b"", conc_M=c, sign=1.0)

    curves = [curve(f"s{k}", c, B_TRUE * c, 0.10) for k, c in enumerate((1e-6, 2e-6, 3e-6))]
    curves += [curve(f"o{k}", c, B_TRUE * c, 0.16) for k, c in enumerate((1e-4, 2e-4, 3e-4, 4e-4))]
    curves += [curve(f"b{k}", 0.0, 2e-9, 0.10) for k in range(3)]  # an interferent at 0.10 V
    summary, t = calibrate.analyse(curves, calibrate.PeakSettings("DPV"),
                                   range_M=(5e-7, 5e-6), weights="none")  # fmt: skip
    assert summary["E_ref_V"] == pytest.approx(0.10, abs=0.003)
    assert t[t.role == "blank"]["signal_A"].to_numpy() == pytest.approx(2e-9, rel=0.1)
