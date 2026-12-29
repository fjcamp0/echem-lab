"""
virtual_lod.py — a predicted (a-priori) limit of detection from a simulation: what
LOD, LOQ, sensitivity and linear range one instrument, technique and mechanism would give,
before anything is measured.

The pieces are the library's own, composed unchanged:

1. a concentration series (`series.run` over `c.<species>`, or `P.c_ox_mM` /
   `P.c_red_mM` of the simple Chemistry) on CV, DPV or SWV, plus a blank at c = 0;
2. the user's potentiostat noise (`noise.NoiseSpec`), with `scale="absolute"`: σ in A,
   the same on a blank as on a standard. A relative σ grows with the signal, so a blank
   would carry none and the LOD would mean nothing: refused by name;
3. N noisy replicates per level and N blanks, each with its own curve_seed
   (`noise.curve_seed` over the seed and the replicate's place in the design), added to
   the curve as the run reports it (a DPV's δi per step, an SWV's Δi; i_f and i_r for a
   stacked SWV), as Simulate adds it;
4. the peak reading and the calibration (`calibrate.analyse`: `pulse_peaks` for
   DPV and SWV, `peaks.measure_cv` for CV; LOD = 3.3·s/b, LOQ = 10·s/b, ICH Q2(R1), with
   s from the blanks), repeated over `n_trials` independent experiments.

What it reports:

- `lod_M`, `loq_M`: 3.3·σ_blank/b and 10·σ_blank/b, with b the noise-free series' slope
  (the same reader) and σ_blank the standard deviation of every blank reading pooled over
  all trials, each read at the noise-free E_ref (one operator for all): the LOD at a
  known σ, the limit a lab approaches with many blanks.
- per N (`by_n`): the LOD each simulated experiment of N replicates and N blanks gave
  (read and calibrated as calibrate reads measured files, E_ref its own), as median,
  mean, SD and the 5–95 % percentiles, and how many gave none; and the s of each
  experiment. With N Gaussian blanks read by one fixed operator, (N − 1)s²/σ² is χ² with
  N − 1 degrees of freedom, so E[s] = c4(N)·σ and SD(s)/E[s] = √(1 − c4²)/c4 (`c4`,
  `rel_sd_white`): exact for s, and for the LOD as far as b̂ is precise and each
  experiment's E_ref reads like the fixed one. The expected LOD barely moves with N; its
  spread falls as about 1/√(2(N − 1)).

What a blank's reading is: its baseline-corrected datum read at the standards' median E_p
by the same parabola a standard's i_p is read with (calibrate.blank_response). With the
default pulse baseline (a line through two windows fixed by the scan) and no smoothing,
that reading is a fixed linear combination w·y of the data, so for white noise
σ_blank = σ·‖w‖ exactly; tests/test_virtual_lod.py checks it. The ratio depends on the
reader's windows and the step, not on the chemistry.

The blank curve is the model run at c = 0 when the model runs it (another species may
still give a current). A model with nothing left in the bulk at c = 0 refuses it, and its
blank is then zero current on the standards' potentials, which is what such a run would
give without a C_dl; any other failure of the blank's run is an error. The manifest says
which.

No engine change and no new physics: the run is the engine's, the noise noise.py's, the
reading and the statistics calibrate.py's.

Inputs:  a model, Electrode, Waveform (CV, DPV or SWV), a concentration key and its values
         (mM), a NoiseSpec (absolute), the design (N, trials), the peak settings and the
         simulate function (as series.run takes it).
Outputs: `predict` → a summary dict (the manifest's `virtual_lod` block), the per-N table,
         the per-trial table and the noise-free SeriesResult.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.special import gammaln

from . import calibrate, noise, pulse_peaks, series
from . import limits as _limits
from .calibrate import PeakSettings
from .mechanism import MechanismSpec
from .noise import NoiseSpec
from .params import Chemistry, Electrode, Waveform

TECHNIQUES = ("CV", "DPV", "SWV")
CHEMISTRY_KEYS = ("P.c_ox_mM", "P.c_red_mM")  # the simple Chemistry's bulk concentrations
MIN_BLANKS = calibrate.MIN_BLANKS  # s from the blanks needs at least two
MIN_TRIALS = 2  # a spread needs two experiments
MIN_LEVELS = 3  # concentrations above zero: calibrate.fit_line needs 3 points
M_PER_MM = 1e-3
PERCENTILES = (5.0, 95.0)
MAX_FAILURES_LISTED = 5  # distinct reasons a failed experiment gave, listed at most
MAX_WARNINGS_LISTED = 20  # distinct calibrate warnings over the experiments, listed at most
BLANK_SIMULATED = "simulated at c = 0"
BLANK_ZERO = ("zero current on the standards' potentials: the model refuses c = 0 (no other "
              "electroactive species; without a C_dl such a run gives no current)")  # fmt: skip
SOURCES = {
    "LOD_LOQ": calibrate.SOURCES["LOD_LOQ"],
    "spread": "(N − 1)s²/σ² ~ χ²(N − 1) for N Gaussian blanks: E[s] = c4(N)·σ, "
    "c4(N) = √(2/(N − 1))·Γ(N/2)/Γ((N − 1)/2); SD(s)/E[s] = √(1 − c4²)/c4 (a textbook "
    "result of sampling from a normal population; not read on a PDF).",
    "reading": "calibrate.analyse: pulse_peaks.measure (DPV, SWV), "
    "peaks.measure_cv (CV); a blank read at the standards' median E_p "
    "(calibrate.blank_response).",
}


def is_concentration_key(key: str) -> bool:
    """True for a key that sets a bulk concentration in mM: c.<species>, P.c_ox_mM,
    P.c_red_mM."""
    return isinstance(key, str) and (key.startswith("c.") or key in CHEMISTRY_KEYS)


def c4(n: int) -> float:
    """c4(n) = E[s]/σ for n Gaussian values (n ≥ 2), from the χ² law of (n − 1)s²/σ²."""
    nu = n - 1
    return math.sqrt(2.0 / nu) * math.exp(gammaln(n / 2.0) - gammaln(nu / 2.0))


def rel_sd_white(n: int) -> float:
    """SD(s)/E[s] for n Gaussian values: √(1 − c4²)/c4 (the LOD's spread from its s)."""
    k = c4(n)
    return math.sqrt(max(1.0 - k * k, 0.0)) / k


def check_noise(spec: NoiseSpec) -> None:
    """ValueError unless the spec is absolute, active and leaves the seeds to predict."""
    if not isinstance(spec, NoiseSpec):
        raise ValueError(f"noise must be a noise.NoiseSpec, not {type(spec).__name__}")
    if spec.scale == "relative":
        raise ValueError("noise scale 'relative' is refused: its σ grows with the signal, so "
                         "a blank would carry no noise and the LOD would mean nothing; give "
                         "the potentiostat's σ in A with scale='absolute'")  # fmt: skip
    spec.validate()
    if not (spec.level > 0 or spec.drift > 0):
        raise ValueError("a predicted LOD needs noise: level (white σ, A) or drift > 0")
    if spec.curve_seed is not None:
        raise ValueError("leave noise.curve_seed unset: each replicate's seed is derived from "
                         "noise.seed and its place in the design")  # fmt: skip


@dataclass(frozen=True)
class Design:
    """The simulated experiment: `n_replicates` noisy curves per concentration, `n_blanks`
    blanks (None: as many as replicates), repeated `n_trials` times; `compare_n` further
    N (replicates and blanks both N) for the table of the LOD against N; `weights` as
    calibrate's (default "none": absolute white noise is homoscedastic)."""

    n_replicates: int = 5
    n_blanks: int | None = None
    n_trials: int = 50
    compare_n: tuple[int, ...] = ()
    weights: str = "none"

    def blanks(self) -> int:
        """The blanks of the headline design."""
        return self.n_replicates if self.n_blanks is None else self.n_blanks

    def rows(self) -> list[tuple[int, int]]:
        """(replicates, blanks) of every design run: the headline first, then compare_n."""
        # Python ints: numpy integers would overflow the budget's product
        out = [(int(self.n_replicates), int(self.blanks()))]
        out += [(int(n), int(n)) for n in sorted(set(self.compare_n)) if (n, n) != out[0]]
        return out

    def validate(self, n_levels: int) -> None:
        """ValueError for counts calibrate could not use."""

        def count(v, what: str, least: int) -> None:
            ok = isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
            if not (ok and v >= least):
                raise ValueError(f"{what} must be an integer ≥ {least}, not {v!r}")

        count(self.n_replicates, "n_replicates", 1)
        count(self.blanks(), "n_blanks", MIN_BLANKS)
        count(self.n_trials, "n_trials", MIN_TRIALS)
        if isinstance(self.compare_n, (str, bytes)) or not isinstance(self.compare_n,
                                                                       (tuple, list)):  # fmt: skip
            raise ValueError(f"compare_n is a tuple of integers, not {self.compare_n!r}")
        for n in self.compare_n:
            count(n, "each compare_n", MIN_BLANKS)
        if self.weights not in calibrate.WEIGHTS:
            raise ValueError(f"weights must be one of {calibrate.WEIGHTS}, not {self.weights!r}")
        for n, _ in self.rows():
            if n * n_levels < 3:
                raise ValueError(f"{n} replicate(s) at {n_levels} concentration(s): a line "
                                 "needs at least 3 standards")  # fmt: skip

    def readings(self, n_levels: int) -> int:
        """Curves read over the whole prediction (the max_lod_readings budget)."""
        return int(self.n_trials) * sum(n * int(n_levels) + nb for n, nb in self.rows())


# ---------------------------------------------------------------- the noise-free series
def _levels(conc_mM) -> np.ndarray:
    """The concentrations (mM) as a sorted array, or ValueError."""
    try:
        c = np.asarray([float(v) for v in conc_mM], float)
    except (TypeError, ValueError):
        raise ValueError("concentrations are numbers in mM") from None
    if c.ndim != 1 or c.size < MIN_LEVELS:
        raise ValueError(f"a predicted LOD needs at least {MIN_LEVELS} concentrations above "
                         "zero (the noise-free line's residuals need a third)")  # fmt: skip
    if not (np.all(np.isfinite(c)) and np.all(c > 0)):
        raise ValueError("concentrations must be finite and > 0 mM (the blank, c = 0, is "
                         "added)")  # fmt: skip
    if np.unique(c).size != c.size:
        raise ValueError("concentrations must be distinct")
    if c.size + 1 > series.MAX_POINTS:
        raise ValueError(f"at most {series.MAX_POINTS - 1} concentrations (the series adds "
                         "the blank)")  # fmt: skip
    return np.sort(c)


def clean_series(model, electrode: Electrode, wave: Waveform, key: str, conc_mM,
                 simulate: Callable, progress: Callable | None = None, equilibrium="lumped"
                 ) -> tuple[series.SeriesResult, dict, str]:  # fmt: skip
    """The noise-free runs: series.run over [0, *conc_mM]. Returns the SeriesResult, the
    blank's curve (time_s, potential_V, current_A) and how the blank was made. ValueError
    when a standard's run fails (its status) or its peak cannot be read."""
    if wave.technique not in TECHNIQUES:
        raise ValueError(f"a predicted LOD reads CV, DPV or SWV, not {wave.technique}")
    if not is_concentration_key(key):
        raise ValueError(f"'{key}' is not a concentration: give c.<species>, P.c_ox_mM or "
                         "P.c_red_mM")  # fmt: skip
    levels = _levels(conc_mM)
    res = series.run(model, electrode, wave, key, [0.0, *levels], simulate, progress,
                     equilibrium)  # fmt: skip
    for v, s in zip(res.table["value"], res.table["status"]):
        if v > 0 and (str(s).startswith("error") or v not in res.curves):
            raise ValueError(f"the run at {v:g} mM failed: {s}")
    if 0.0 in res.curves:
        return res, res.curves[0.0], BLANK_SIMULATED
    status = str(res.table["status"].iloc[0])
    # zero current only for a blank with nothing in the bulk, which the model refuses; any
    # other failure of the c = 0 run is an error, not a silent blank
    if not _empty_bulk(series.apply(model, wave, key, 0.0)[0]):
        raise ValueError(f"the blank's run (c = 0) failed: {status}")
    blank = res.curves[float(levels[0])].assign(current_A=0.0)
    return res, blank, f"{BLANK_ZERO} [{status}]"


def _empty_bulk(model) -> bool:
    """True when a simple or mechanism model holds no species in the bulk."""
    if isinstance(model, Chemistry):
        return model.c_ox_mM == 0 and model.c_red_mM == 0
    if isinstance(model, MechanismSpec):
        return all(sp.c_mM == 0 for sp in model.species)
    return False


def _curve(name: str, frame, wave: Waveform, conc_M: float, current) -> calibrate.Curve:
    """A calibrate.Curve of one simulated curve (the datum a pulse reader reads)."""
    E = frame["potential_V"].to_numpy(float)
    i = np.asarray(current, float)
    sign = None
    if wave.technique in pulse_peaks.TECHNIQUES:
        E, i = pulse_peaks.datum_of(E, i, wave)
        sign = pulse_peaks.peak_sign(wave)
    return calibrate.Curve(name, E, i, b"", hashed="simulated", conc_M=conc_M, sign=sign,
                           scan_rate_V_s=wave.scan_rate_V_s)  # fmt: skip


def clean_line(res: series.SeriesResult, wave: Waveform, how: PeakSettings) -> dict:
    """The noise-free calibration line: every standard read by `how` (as the noisy ones
    are), |i_p| against c (M), least squares (calibrate.fit_line); with `E_ref` (the
    standards' median E_p) and `sign` (their peak sign), where the fixed reading of every
    blank is taken (_fixed_blank)."""
    x, y, ep, signs = [], [], [], []
    for c in sorted(v for v in res.curves if v > 0):
        frame = res.curves[c]
        row = calibrate.read_peak(_curve("clean", frame, wave, c * M_PER_MM,
                                         frame["current_A"]), how)  # fmt: skip
        if row["status"] != "ok":
            raise ValueError(f"the noise-free peak at {c:g} mM cannot be read: {row['status']}")
        x.append(c * M_PER_MM)
        y.append(abs(float(row["ip_A"])))
        ep.append(float(row["Ep_V"]))
        signs.append(math.copysign(1.0, float(row["ip_A"])))
    line = calibrate.fit_line(np.array(x), np.array(y))
    line["E_ref"] = float(np.median(ep))
    line["sign"] = 1.0 if sum(signs) >= 0 else -1.0
    return line


def _fixed_blank(curve: calibrate.Curve, how: PeakSettings, E_ref: float, sign: float):
    """A blank read at the noise-free E_ref (calibrate.blank_response), the same operator
    for every blank of every experiment; None when it cannot be read."""
    try:
        row = calibrate.read_peak(curve, how, sign=sign if how.technique != "CV" else None)
    except ValueError:
        return None
    return calibrate.blank_response(row, E_ref, sign)[0]


# ---------------------------------------------------------------- the simulated experiments
def _noisy(
    frame, spec: NoiseSpec, key: str, c_mM: float, n: int, nb: int, trial: int, rep: int
) -> np.ndarray:
    """One replicate's current: the clean curve plus noise drawn from its own curve_seed."""
    place = {"virtual_lod": {"key": key, "c_mM": float(c_mM), "n_replicates": n,
                             "n_blanks": nb, "trial": trial, "replicate": rep}}  # fmt: skip
    own = replace(spec, curve_seed=noise.curve_seed(spec.seed, place))
    return noise.add_noise(frame["current_A"].to_numpy(float), own)


def _trial(res, blank, wave, key, spec, how, line, n, nb, trial, weights) -> dict:
    """One simulated experiment: n replicates per level, nb blanks, calibrate.analyse
    (which reads the blanks at this experiment's own E_ref, as on measured data); and
    every blank read at the noise-free E_ref too (`fixed`, for σ_blank)."""
    curves = [_curve(f"blank {r + 1}", blank, wave, 0.0,
                     _noisy(blank, spec, key, 0.0, n, nb, trial, r))
              for r in range(nb)]  # fmt: skip
    for c in sorted(v for v in res.curves if v > 0):
        frame = res.curves[c]
        curves += [_curve(f"{c:g} mM, replicate {r + 1}", frame, wave, c * M_PER_MM,
                          _noisy(frame, spec, key, c, n, nb, trial, r))
                   for r in range(n)]  # fmt: skip
    fixed = [_fixed_blank(c, how, line["E_ref"], line["sign"]) for c in curves[:nb]]
    row = {"n_replicates": n, "n_blanks": nb, "trial": trial,
           "fixed": [v for v in fixed if v is not None]}  # fmt: skip
    try:
        summary, table = calibrate.analyse(curves, how, weights=weights)
    except ValueError as exc:
        row.update(status=f"failed: {exc}", warnings=[])
        return row
    det = summary["detection"]
    row.update(status="ok", lod_M=det["LOD_M"], loq_M=det["LOQ_M"], s_A=det["s_A"],
               s_source=det["s_source"], n_blanks_read=det["n_blanks"],
               b_A_per_M=summary["sensitivity_A_per_M"],
               warnings=list(summary["warnings"]))  # fmt: skip
    return row


def _stats(rows: list[dict], n: int, nb: int, n_trials: int) -> dict:
    """The per-N row: the LODs of the experiments that gave one (n_ok; n_failed the rest),
    the s of those whose s came from all nb blanks (s_mean_A, s_rel_sd), and the
    white-noise reference for that s: c4(nb) and √(1 − c4²)/c4, exact for nb Gaussian
    readings by one fixed operator; an LOD = 3.3s/b̂ follows it only as far as b̂ is
    precise and the reading at each experiment's E_ref is the fixed one."""
    lods = np.array([r["lod_M"] for r in rows if r["status"] == "ok"], float)
    lods = lods[np.isfinite(lods)]
    loqs = np.array([r["loq_M"] for r in rows if r["status"] == "ok"], float)
    loqs = loqs[np.isfinite(loqs)]
    nan = math.nan
    s_ok = np.array([r["s_A"] for r in rows if r["status"] == "ok"
                     and r["s_source"] == "blank" and r["n_blanks_read"] == nb], float)  # fmt: skip
    out = {"n_replicates": n, "n_blanks": nb, "n_trials": n_trials, "n_ok": int(lods.size),
           "n_failed": n_trials - int(lods.size), "s_mean_A": nan, "s_rel_sd": nan,
           "lod_median_M": nan, "lod_mean_M": nan, "lod_sd_M": nan, "lod_p05_M": nan,
           "lod_p95_M": nan, "lod_rel_sd": nan, "loq_median_M": nan,
           "c4": c4(nb), "rel_sd_white": rel_sd_white(nb)}  # fmt: skip
    if lods.size:
        p05, p95 = np.percentile(lods, PERCENTILES)
        mean = float(lods.mean())
        sd = float(lods.std(ddof=1)) if lods.size > 1 else nan
        out.update(lod_median_M=float(np.median(lods)), lod_mean_M=mean, lod_sd_M=sd,
                   lod_p05_M=float(p05), lod_p95_M=float(p95),
                   lod_rel_sd=sd / mean if mean > 0 else nan)  # fmt: skip
    if loqs.size:
        out["loq_median_M"] = float(np.median(loqs))
    if s_ok.size > 1:
        out["s_mean_A"] = float(s_ok.mean())
        out["s_rel_sd"] = float(s_ok.std(ddof=1) / s_ok.mean()) if s_ok.mean() > 0 else nan
    return out


def predict(model, electrode: Electrode, wave: Waveform, key: str, conc_mM, spec: NoiseSpec,
            simulate: Callable, *, design: Design = Design(), peak: PeakSettings | None = None,
            equilibrium: str = "lumped", progress: Callable | None = None,
            between: Callable[[str], None] | None = None
            ) -> tuple[dict, pd.DataFrame, pd.DataFrame, series.SeriesResult]:  # fmt: skip
    """The predicted LOD of `model` on `wave` (CV, DPV or SWV) with the noise `spec`.

    Runs the noise-free series over [0, *conc_mM] of `key` once (series.run: `progress`
    after each run), then `design.n_trials` simulated experiments per design row, each
    read and calibrated by calibrate.analyse with `peak` (None: the technique's defaults).
    `between(stage)` is called between experiments (a deadline's check).

    Returns (summary, by_n, trials, series_result): the summary is the manifest's
    `virtual_lod` block; by_n one row per N; trials one row per experiment."""
    if wave.technique not in TECHNIQUES:
        raise ValueError(f"a predicted LOD reads CV, DPV or SWV, not {wave.technique}")
    check_noise(spec)
    levels = _levels(conc_mM)
    if not isinstance(design, Design):
        raise ValueError(f"design must be a virtual_lod.Design, not {type(design).__name__}")
    design.validate(levels.size)
    how = peak if peak is not None else PeakSettings(wave.technique)
    if not isinstance(how, PeakSettings) or how.technique != wave.technique:
        raise ValueError(f"peak settings must be a PeakSettings for {wave.technique}")
    how.validate()
    _limits.current().check("max_lod_readings", design.readings(levels.size),
                            "curves read in one predicted LOD")  # fmt: skip
    res, blank, blank_how = clean_series(model, electrode, wave, key, levels, simulate,
                                         progress, equilibrium)  # fmt: skip
    line = clean_line(res, wave, how)
    b = float(line["b"])
    if not b > 0:
        raise ValueError(f"the noise-free slope is {b:.3g} A/M: no LOD (the peak does not "
                         "grow with the concentration)")  # fmt: skip

    trials, by_n = [], []
    for n, nb in design.rows():
        rows = []
        for t in range(design.n_trials):
            if between is not None:
                between(f"N = {n}, experiment {t + 1} of {design.n_trials}")
            rows.append(_trial(res, blank, wave, key, spec, how, line, n, nb, t,
                               design.weights))  # fmt: skip
        trials += rows
        by_n.append(_stats(rows, n, nb, design.n_trials))
    # one operator for every reading: the noise-free E_ref, not each experiment's own,
    # which the draws on its standards move
    pooled = np.array([v for r in trials for v in r["fixed"]], float)
    if pooled.size < 2:
        raise ValueError("no blank could be read in any experiment: " + _failures(trials))
    sigma_blank = float(pooled.std(ddof=1))
    lod, loq = calibrate.LOD_K * sigma_blank / b, calibrate.LOQ_K * sigma_blank / b
    lo, hi = float(levels[0] * M_PER_MM), float(levels[-1] * M_PER_MM)
    warnings: list[str] = []
    if loq > hi:
        lin = None
        warnings.append("the LOQ lies above the highest concentration: no linear range above "
                        "the LOQ (raise the concentrations)")  # fmt: skip
    else:
        lin = [max(lo, loq), hi]
    if lod < lo:
        warnings.append(f"the LOD ({lod:.3g} M) lies below the lowest concentration "
                        f"({lo:.3g} M): the line is extrapolated there; add a level near "
                        "the LOD to check it is still linear")  # fmt: skip
    head = by_n[0]
    if head["n_ok"] < design.n_trials:
        lost = design.n_trials - head["n_ok"]
        warnings.append(f"{lost} of {design.n_trials} experiments at N = "
                        f"{head['n_replicates']} gave no LOD: " + _failures(trials))  # fmt: skip
    white = spec.drift == 0 and spec.quantum_A == 0
    summary = {
        "technique": wave.technique,
        "key": key,
        "concentrations_mM": levels.tolist(),
        "noise": _noise_record(spec),
        "noise_added_to": "the curve as the run reports it (a DPV's δi, an SWV's Δi, or "
        "i_f and i_r of a stacked SWV; a CV's current), each replicate with its own "
        "curve_seed (noise.curve_seed over seed and its place in the design)",
        "design": {
            "n_replicates": design.n_replicates,
            "n_blanks": design.blanks(),
            "n_trials": design.n_trials,
            "compare_n": sorted(set(design.compare_n)),
            "weights": design.weights,
        },  # fmt: skip
        "peak": how.record(),
        "blank_curve": blank_how,
        "sensitivity_A_per_M": b,
        "clean_line": {
            "slope_A_per_M": b,
            "intercept_A": float(line["a"]),
            "r2": float(line["r2"]),
            "n_points": int(line["n"]),
        },  # fmt: skip
        "E_ref_V": line["E_ref"],
        "sigma_blank_A": sigma_blank,
        "n_blank_readings": int(pooled.size),
        "sigma_blank_over_sigma": sigma_blank / spec.level if white and spec.level > 0 else None,
        "LOD_M": lod,
        "LOQ_M": loq,
        "linear_range_M": lin,
        "formula": "LOD = 3.3·σ_blank/b, LOQ = 10·σ_blank/b (ICH Q2(R1) §6.3, §7.3): b the "
        "noise-free slope, σ_blank the SD of every simulated blank's reading at the "
        "noise-free E_ref (E_ref_V)",
        "by_n": [_plain(r) for r in by_n],
        "trial_warnings": _warning_counts(trials),
        "warnings": warnings,
        "sources": dict(SOURCES),
    }
    cols = ["n_replicates", "n_blanks", "trial", "status", "lod_M", "loq_M", "s_A", "s_source",
            "n_blanks_read", "b_A_per_M"]  # fmt: skip
    table = pd.DataFrame([{k: r.get(k) for k in cols} for r in trials], columns=cols)
    return summary, pd.DataFrame(by_n), table, res


def _noise_record(spec: NoiseSpec) -> dict:
    """noise.record of the spec, saying that every replicate draws from its own curve_seed."""
    rec = noise.record(spec, np.zeros(1))
    rec["generator"] = ("numpy.random.default_rng(curve_seed) (PCG64), one curve_seed per "
                        "replicate and blank; white, then drift, then ADC")  # fmt: skip
    rec["seed_rule"] = noise.SEED_RULE
    rec.pop("added_to", None)  # noise_added_to says where, for every technique
    return rec


def _failures(trials: list[dict]) -> str:
    """The distinct reasons experiments failed, briefly."""
    why = Counter(r["status"] for r in trials if r["status"] != "ok")
    if not why:
        return "every experiment gave an s of 0 or a slope ≤ 0"
    return "; ".join(f"{k} (×{v})" for k, v in why.most_common(MAX_FAILURES_LISTED))


def _warning_counts(trials: list[dict]) -> list[dict]:
    """calibrate's warnings over the experiments, each with how many gave it."""
    count = Counter(w for r in trials for w in r["warnings"])
    return [{"warning": w, "experiments": k} for w, k in count.most_common(MAX_WARNINGS_LISTED)]


def _plain(row: dict) -> dict:
    """A by_n row as JSON-ready numbers (NaN → None)."""
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else
                int(v) if isinstance(v, (int, np.integer)) else float(v))
            for k, v in row.items()}  # fmt: skip
