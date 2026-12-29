# 16. Calibration from measured data

echem-lab simulates and fits mechanisms; this chapter covers the one place where it turns
a signal into a concentration, the result an analytical chemist wants. From a folder of
measured voltammograms, each named with its concentration, it reads every peak, fits a
calibration line and reports the sensitivity, the limits of detection and quantification,
the linear range with its residuals and a lack-of-fit test. It also runs the method of
standard additions. Every result comes with a manifest that holds each file's SHA-256, how
the peaks were read and the software version, the same traceability as a fit (chapter 7).

Sections: what it computes ([16.1](#161-what-it-computes)), when to use it and when not
([16.2](#162-when-to-use-it-and-when-not)), naming the files
([16.3](#163-naming-the-files)), running it from a script or the command line
([16.4](#164-running-it)), a worked example ([16.5](#165-worked-example)), the output
([16.6](#166-the-output)), standard addition ([16.7](#167-standard-addition)) and a
predicted LOD from a simulation ([16.8](#168-predicted-lod-from-a-simulation)). The
references are at the end of the page;
[chapter 11.13](11_methods_references.md#1113-calibration-from-measured-data) lists each
method with its code and test.

## 16.1 What it computes

- **The signal** of each file is its baseline-corrected peak current, as a magnitude |i_p|
  in A. It comes from the app's own readers: the pulse peak reader for DPV and SWV
  ([3.2](03_simulate.md#pulse-techniques-npv-dpv-swv-and-cyclic-swv); by default a line
  through two windows at the ends of the scan), and Diagnose's CV reader for CV
  ([5.4](05_fit_data.md#54-step-2-diagnose); the forward sweep by default, the reverse one
  with `sweep="return"`).
- **The line** |i_p| = a + b·c, by least squares over every standard (replicates as
  separate points). With at least 3 replicates at every concentration and 3 or more
  concentrations, the points are weighted by 1/s² (Miller et al., 2018, §5.10, eqs.
  5.10.1–5.10.5 and Example 5.10.1, printed pp. 145–149, read on the rendered pages; the
  example is a test), with s taken from a straight line fitted to the replicates' standard
  deviations against their mean signal (a variance function). Otherwise the fit is
  unweighted. `weights="none"` always gives an unweighted fit, and `weights="replicates"`
  uses each level's own 1/s². The slope b is the **sensitivity** in A M⁻¹. With the
  electrode area it is also given in A M⁻¹ cm⁻².
- **LOD = 3.3·s/b and LOQ = 10·s/b** (ICH, 2005, Part II, §6.3 for the LOD, with §6.3.1, σ
  of the blank, and §6.3.2, the residual SD of a regression line; §7.3 for the LOQ; PDF
  pp. 15–16, printed pp. 11–12, read on the rendered pages). With 2 or more blanks, s is
  the standard deviation of the blanks' responses. Otherwise s is the residual standard
  deviation of the line, s_y/x (Miller et al., 2018, §5.7, printed pp. 135–136, read on
  the rendered pages; for a weighted line, the variance function's scatter at the lowest
  standard, with a warning to validate it near the limits). The result says which
  (`s_source`, and `s_basis` in the manifest). A blank has no peak to read, so its
  response is read where the standards' peaks are: its baseline-corrected datum at their
  median E_p, smoothed over the same ±10 mV parabola window a peak is read with. The
  blanks' spread is then the noise of a peak reading.
- **The linear range** runs from the larger of the LOQ and the lowest standard fitted,
  up to the highest standard fitted. There is none (None, with a warning) when there is
  no LOQ (a slope ≤ 0, or s = 0) or the LOQ lies above the highest standard; the
  manifest's `fitted_span_M` still gives the span fitted. Every standard gets its fitted
  value and its residual, fitted or not, and the points fitted (every point, for an
  unweighted line) their standardised residual, so you can see where the line stops
  working. `range_M=(low, high)` fits only the standards inside that range.
- **Lack of fit.** With replicates at 3 or more concentrations, an F test compares the
  scatter of the level means about the line with the scatter of the replicates about
  their means. A p below 0.05 means the response is not linear over the levels fitted.
  The result then warns you to narrow the range. The test runs on the unweighted line
  even when the line itself is weighted: weights estimated from the same replicates
  would not give F its nominal distribution. The test assumes one variance at every
  level; when the line is weighted, or Bartlett's test rejects equal variances, the
  result marks the p `approximate` (with unequal variances a nominal 5 % test rejected a
  straight line about 22 % of the time). The F test is the standard one for pure error
  from replicates (Draper & Smith, 1998, §2.1); it was not checked on a PDF of the book.

**Where the 3.3 comes from.** Currie (1995) gives, for α = β = 0.05, normal data and a
known, constant σ, a detection limit L_D = 2 × 1.645σ_o = 3.29σ_o (eqs. 13, 17–18, pp.
1711–1713), with σ_o the SD of the net signal at zero; σ_o equals the blank's SD only
when the blank estimate's variance is negligible (eq. 16). ICH's 3.3 is that number
rounded; Currie does not mention ICH. With σ, slope and intercept estimated, Currie uses
t, δ and eq. 20 instead, and the limit is usually larger: δ > 3.29 for finite ν (eq. 14)
and σ_o ≥ σ_B (eq. 16), while K/I ranges from slightly below 1 to very much greater
(p. 1714). Read on the PDF.

## 16.2 When to use it and when not

Use it for a quantitative method built on peak currents, such as a sensor's calibration,
a method validation or an analysis by standard additions, when you want the figures of
merit and their provenance in one place.

Its limits:

- **The ±1σ and the 95 % intervals are statistical only.** They assume the peak reader
  is unbiased. On synthetic DPVs the reader moved the slope by about 0.1 % (its baseline
  windows reach the peak's tails). At the measured noise that was more than the slope's
  own standard error, so the slope's 95 % interval covered the true slope 74–77 % of the
  time, not 95 %. Treat b's interval as a lower bound when the noise is small.
- **Weights from few replicates are rough.** With 3 replicates per level, the variance
  function's interval covered 90 % of the time on homoscedastic data, against 95 %
  unweighted. When the scatter grew with the signal it covered 89–92 %, against 73–75 %
  unweighted. Use `weights="none"` if you know the scatter is constant.
- **An s with few degrees of freedom is rough.** From 10 blanks, s scatters about ±24 %
  (1σ) around the true value, and so does the LOD. Below 5 degrees of freedom the result
  warns you.
- **It reads text exports only.** A PalmSens session or a DropView `.exp` file is left out
  by name (export its curves as text). Concentrations must be molar (M and its prefixes). Names with
  ppm, mg/L or % are refused by name (16.3), and so are ranges (`5-10uM`).
- **It is not in the app** (no panel in Fit data). Use a script or the command line
  (chapter 12 has the row).

## 16.3 Naming the files

echem-lab reads the concentration, in M, from each file's name (`calibrate.detect_conc`, the
twin of the pH reader). It reads only the name's last part, so a folder called `0.1M_KCl`
says nothing about the files in it.

| Name | Read as |
|---|---|
| `DA_10uM_r1.txt`, `DA10uM.txt` | 1·10⁻⁵ M |
| `c=0.5mM.txt`, `x_0p5mM.txt`, `x_2,5uM.txt` | 5·10⁻⁴ M; 5·10⁻⁴ M; 2.5·10⁻⁶ M |
| `x_2.5 µM.csv`, `run_1e-6M.txt`, `ferro_10 mmol L-1.txt` | 2.5·10⁻⁶ M; 1·10⁻⁶ M; 1·10⁻² M |
| `blank_3.txt`, `DA_0uM.txt` | a blank |
| `c=10uM_KCl_0.1M.txt` | 1·10⁻⁵ M (exactly one value labelled `c=` or `c_` wins) |
| `DA_10uM_KCl_0.1M.txt` | refused: more than one concentration |
| `Pb_5ppm.txt`, `Cu_10 mg L-1.txt`, `glucose_5%.txt` | refused: not a molar unit |
| `blank_5uM.txt` | refused: called a blank but names a concentration |
| `cv_50mVs.txt`, `disc_r10um.txt`, `gap_10mm.txt` | no concentration (`um` and `mm` are lengths, `mV` a potential) |

The unit needs a capital M (`uM`, `µM`, `nM`, `pM`, `fM`, `mM`, `M`) or `mol L-1` (a
slash cannot appear in a file name). A signed or malformed number (`c=-5uM`, `1e--3M`)
is refused, and so is a non-molar unit even beside a molar one (`x_5uM_10ppm.txt`). A file
without a concentration, or with an ambiguous one, is refused by name in the table, and
the rest of the calibration goes on. From Python you can give the concentrations instead
(`concentrations=[...]`, one per `Dataset`). A file name is text from outside echem-lab:
it is quoted in messages and marked as untrusted text in the manifest (15.8).

## 16.4 Running it

**From a script** (`echemlab.api`, chapter 14):

```text
from echemlab import api

res = api.calibrate("data/dopamine_dpv", technique="DPV", area_cm2=0.0707)
res.sensitivity_A_per_M, res.lod_M, res.loq_M, res.linear_range_M
res.table                                  # one row per file
api.write_manifest(res, "data/dopamine_dpv/calibration.json")
```

`source` is a folder, or a list of `api.Dataset` (technique, peak sign and scan rate come
from each one's waveform). The arguments: `technique` (DPV, SWV or CV; required for a
folder), `mode` (`"calibration"` or `"standard_addition"`), `sweep`, `baseline` (an
`api.BaselineSpec`, as in Diagnose), `smooth_V`, `weights`, `range_M`, `area_cm2`,
`dilution`, and for a folder `pattern` (default `*.txt`), `potential_column`,
`current_column` (0-based; by default the columns named like a potential and a current),
`current_unit` (default: from the column's name) and `sign` (a DPV's peak sign; default
from the data). `limits` sets the budgets (14.11). Too many files
(`max_calibration_files`, 1,000) or a file too large is refused with `LimitError` before
any number is computed.

**From the command line**, beside `fit_folder.py`:

```text
uv run python calibrate_folder.py --data-dir data/dopamine_dpv --technique DPV --area-cm2 0.0707
```

It writes `results.csv` (the table) and `calibration.json` (the manifest, written
atomically) to `<data-dir>/echem-lab_calibration/<UTC time>/`, or to `--out`, and prints
the summary. It writes into a folder that already holds either file only with
`--overwrite`. The table takes its name only after the manifest is written, so a failure
leaves no half of a new result. `--help` lists the same options as the script (`--mode
standard_addition`, `--range-M 2e-6,4e-5`, `--weights none`, `--baseline linear`,
`--sign -1`…). A budget passed, no readable standard, or outputs that cannot be written
exit with code 2.

## 16.5 Worked example

Five dopamine standards, 2 to 40 µM in triplicate, plus 10 blanks. They are synthetic
here, so the truth is known: a reversible DPV peak of 0.05 A M⁻¹ × c on a sloping
background, with 5 nA of white noise per point. That noise gives a peak reading (and a
blank's response) a standard deviation of 2.4 nA. The block runs as a test
(`tests/test_calibrate.py`):

```python
# manual: python
from pathlib import Path

import numpy as np

from echemlab import api

folder = Path(OUT) / "dopamine_dpv"  # noqa: F821 (OUT: the folder the test gives)
folder.mkdir()
rng = np.random.default_rng(2026)
E = np.arange(-0.2, 0.4001, 0.002)  # V, base potential, 2 mV steps
F_RT = 96485.33212 / (8.314462618 * 298.15)


def dpv(c_M):
    """δi of a reversible DPV peak of 0.05 A/M × c at 0.10 V, on a sloping background."""
    peak = 0.05 * c_M / np.cosh(F_RT * (E - 0.10) / 2) ** 2
    return peak + 2e-8 + 3e-8 * E + rng.normal(0.0, 5e-9, E.size)  # A


for c_uM in (2, 5, 10, 20, 40):
    for r in range(3):
        np.savetxt(
            folder / f"DA_{c_uM}uM_r{r}.txt",
            np.c_[E, dpv(c_uM * 1e-6) * 1e6],
            header="Potential/V\tCurrent/uA",
            comments="",
            delimiter="\t",
        )
for r in range(10):
    np.savetxt(
        folder / f"blank_{r}.txt",
        np.c_[E, dpv(0.0) * 1e6],
        header="Potential/V\tCurrent/uA",
        comments="",
        delimiter="\t",
    )

res = api.calibrate(folder, technique="DPV", area_cm2=0.0707)
print(
    f"b = {res.sensitivity_A_per_M:.5f} ± {res.sensitivity_err_A_per_M:.5f} A/M, "
    f"{res.sensitivity_A_per_M_cm2:.4f} A M⁻¹ cm⁻²"
)
print(f"s from the {res.s_source}: {res.s_A * 1e9:.2f} nA")
print(f"LOD = {res.lod_M * 1e6:.3f} µM, LOQ = {res.loq_M * 1e6:.3f} µM")
print(
    f"linear range {res.linear_range_M[0] * 1e6:g}–{res.linear_range_M[1] * 1e6:g} µM, "
    f"lack of fit p = {res.lack_of_fit['p']:.2f}"
)
assert abs(res.sensitivity_A_per_M - 0.05) < 4 * res.sensitivity_err_A_per_M + 1e-4
assert res.s_source == "blank" and res.lack_of_fit["p"] > 0.05
api.write_manifest(res, folder / "calibration.json")
```

It prints:

```text
b = 0.04991 ± 0.00005 A/M, 0.7060 A M⁻¹ cm⁻²
s from the blank: 1.79 nA
LOD = 0.118 µM, LOQ = 0.358 µM
linear range 2–40 µM, lack of fit p = 0.75
```

The slope is 0.2 % below the true 0.05 A M⁻¹. That is the peak reader's own small bias
(16.2), and it is about 2σ of the slope. The blanks' s, 1.79 nA, is 0.73 of the true
2.4 nA, within the ±24 % scatter expected of 10 blanks. Rerun with another seed and the
LOD moves accordingly. With the true s the LOD would be 3.3 × 2.4 nA / 0.05 A M⁻¹ =
0.16 µM. The line was weighted: three replicates at each of five levels select the
variance function (16.1). The lowest standard, 2 µM, lies above the LOQ, so the linear
range starts there.

## 16.6 The output

`api.calibrate` returns a `CalibrationResult`:

| Field | Meaning |
|---|---|
| `sensitivity_A_per_M`, `sensitivity_err_A_per_M` | b and its 1σ standard error |
| `sensitivity_A_per_M_cm2` | b / area (None without `area_cm2`) |
| `intercept_A`, `intercept_err_A`, `r2`, `weighted` | the rest of the line |
| `s_A`, `s_source` | the s the limits rest on: `"blank"` or `"residual"` |
| `lod_M`, `loq_M` | 3.3·s/b and 10·s/b (NaN for a standard addition) |
| `linear_range_M` | (low, high), from the LOQ up (None for a standard addition, without an LOQ, or with the LOQ above every standard) |
| `lack_of_fit` | levels, degrees of freedom, F, p, verdict (None without replicates at ≥ 3 levels) |
| `standard_addition` | c_x, its 1σ and 95 % interval, and the same for the sample (16.7), or None |
| `table` | one row per file: `file`, `conc_M`, `role` (standard, blank, addition, refused), `Ep_V`, `ip_A` (signed), `signal_A`, `used`, `fitted_A`, `residual_A`, `std_residual`, `status`, `warning` |
| `warnings` | lack of fit, few degrees of freedom, standards below the LOQ, a single blank, s = 0, a weighted s, c_x ≤ 0 |
| `manifest`, `untrusted` | the provenance record and the text from the inputs (14.7) |

The manifest (`"kind": "calibration"`) holds the software versions and echem-lab's
citation. Under `data` it has each file's base name, SHA-256, columns and unit, the
whitelist of 14.7 (an unreadable file is listed with `sha256: null` and why). Under
`calibration` it has the peak reader with its baseline and smoothing, the peak sign and
the potential blanks were read at, the line with its errors and 95 % intervals and the
weighting used, `detection` (s, its source and basis, its degrees of freedom, the number
of blanks, LOD, LOQ, the formula), `lack_of_fit`, `standard_addition`, every file's row
(`points`), the warnings and the sources of every formula. Its points, warnings and
reading record are marked as untrusted text.

## 16.7 Standard addition

Name each file by the concentration added to the sample in the measured solution:
`add_0uM.txt` for the unspiked sample, then `add_5uM.txt`, `add_10uM.txt`, and so on. A
blank has no place here and is refused by name. Then:

```text
res = api.calibrate("data/sample_A", technique="DPV", mode="standard_addition", dilution=10)
res.standard_addition["c_x_M"], res.standard_addition["ci95_M"]
res.standard_addition["c_sample_M"]       # c_x × dilution
```

c_x = a/b is the distance from zero to where the extrapolated line crosses the
concentration axis; it is signed, and a c_x ≤ 0 (the unspiked signal at or below the
line's zero) comes with a warning that no analyte is quantified. Its standard deviation is

s_xE = (s_y/x / b)·√(1/n + ȳ²/(b²·Σ(xᵢ − x̄)²)),

and its 95 % interval is ±t(n − 2)·s_xE (Miller et al., 2018, §5.8, eq. 5.8.1, printed pp.
138–140). `dilution` takes c_x back to the original sample. The line is unweighted, as the
formula requires. Use six or more additions, spread as widely as the response stays linear.
The method corrects a matrix effect that changes the slope, not a constant background.
Checked against the book's Example 5.8.1 (Miller et al., 2018; strontium by AAS: 17.3 ± 1.9,
s_xE = 0.749), read on the rendered pages, and on synthetic DPVs.

## 16.8 Predicted LOD from a simulation

**What it is.** `api.predict_lod` estimates the LOD, LOQ, sensitivity and linear range a
method would reach before you measure anything. It runs your model on your technique at a
few concentrations and adds your potentiostat's noise, many times over. Each set of noisy
curves is read and calibrated exactly as `api.calibrate` reads measured files (16.1). The
result is an LOD for one instrument (its noise), one technique and its settings, and one
mechanism and electrode. It is a design tool. Use it to choose between DPV and SWV, a pulse
height, an electrode area or how many blanks to record, and to see if a target
concentration is within reach.

**How it works** (`echemlab/virtual_lod.py`, built only from existing parts):

1. A concentration series (`run_series`'s engine, chapter 6) over `c.<species>` of a
   mechanism, or `P.c_ox_mM` / `P.c_red_mM` of a simple model, on CV, DPV or SWV, plus a
   blank at c = 0. The blank is the model run at c = 0 when the model runs it (another
   species may still give a current). A model with nothing left in the bulk at c = 0
   refuses that run; its blank is then zero current, which is what the run would give
   without a C_dl. Any other failure of the blank's run is an error. `blank_curve` says
   which. Give at least three concentrations.
2. The noise is `api.NoiseSpec` with `scale="absolute"`: σ in A, the same on a blank as on
   a standard. `scale="relative"` is refused by name. A relative σ grows with the signal,
   so a blank would carry no noise and the LOD would mean nothing. Drift (1/f) and the ADC
   step are offered as in Simulate (11.8). The noise is added to the curve as the run
   reports it, as Simulate adds it: one value per step for a DPV (δi) or an SWV (Δi), or
   i_f and i_r for a stacked SWV, and the current for a CV. So σ is the noise on each
   reported value. If your instrument's σ is per sample and a DPV datum is the difference
   of two samples, give σ·√2.
3. Each simulated experiment has N replicates per concentration and N blanks
   (`n_replicates`; `n_blanks` to set the blanks apart). Every curve draws its noise from
   its own seed, derived from `seed` and its place in the design. The same seed gives the
   same numbers to the bit, and two techniques run with the same seed and key share their
   draws, which makes comparisons between them sharper.
4. Each experiment goes through `calibrate`'s reading and statistics: the slope b, and the
   LOD = 3.3·s/b and LOQ = 10·s/b of ICH (2005), with s the SD of that experiment's blanks.
   This is repeated `n_trials` times (default 50).

**What it reports.**

- `lod_M`, `loq_M`: 3.3·σ_blank/b and 10·σ_blank/b. Here b is the noise-free series' slope,
  read by the same reader, and σ_blank is the SD of every simulated blank reading pooled
  over all experiments, each blank read at the noise-free E_p (`E_ref_V`), so that one
  reading applies to all. This is the LOD at a known σ, the one a lab approaches with many
  blanks. `linear_range_M` runs from the LOQ (or the lowest concentration, if higher) to
  the highest concentration.
- `lod_median_M`, `lod_p05_M`, `lod_p95_M`, `lod_rel_sd`: the LODs that single experiments
  with N replicates and N blanks gave. This is the spread one lab would see.
- `by_n`: the same per N, for `n_replicates` and every N in `compare_n`: the LODs'
  statistics, how many experiments gave none (`n_failed`), each experiment's s
  (`s_mean_A`, `s_rel_sd`) and the spread white noise predicts for it (`c4`,
  `rel_sd_white`). Each experiment reads its blanks at its own standards' E_p, as
  `calibrate` does with measured files.

**How it depends on N.** The LOD at a known σ does not depend on N. What N changes is how
far one experiment's LOD lands from it. With N Gaussian blanks, (N − 1)s²/σ² follows a χ²
law with N − 1 degrees of freedom, so E[s] = c4(N)·σ, and the relative SD of s is
√(1 − c4²)/c4. The LOD = 3.3·s/b̂ inherits it as far as the experiment's slope b̂ is
precise, which it is when the standards stand well above the noise. The spread is 0.52 at
N = 3, 0.36 at N = 5 and 0.24 at N = 10, falling roughly as 1/√(2(N − 1)). The mean LOD
sits c4(N) below `lod_M`: 0.89 of it at N = 3, 0.97 at N = 10.

**What σ_blank is.** A blank's reading is its baseline-corrected datum at the standards'
median E_p, read with the same ±10 mV parabola as a standard's i_p (16.1). With the default
pulse baseline and no smoothing, that reading is a fixed weighted sum w·y of the data. For
white noise the blanks' true SD is σ·‖w‖ exactly; `sigma_blank_A` is its Monte Carlo
estimate from the simulated blanks (within about 1/√(2·readings) of it), and
`sigma_blank_over_sigma` reports the estimated ratio. The ratio depends on the reader's
windows, the step and where the blanks are read, not on the chemistry. For the pulse reader
at 2 mV steps over a 0.4–0.6 V scan it is about 0.49: a parabola over 11 data averages the
noise down. **At 5 mV steps and coarser** fewer than 5 data fall within ±10 mV, so a blank
is read by linear interpolation and the ratio is about 1 (0.98 measured), which roughly
doubles the LOD (12.2). Use steps of 3 mV or less, and the same step in every design you
compare.

**When not to use it.** The result is only as good as the model and the noise you give
it. It leaves out everything that limits real LODs besides white and 1/f noise: a blank
that is not clean (an impurity, a background reaction), drift between measurements,
fouling, the electrode's day-to-day variation, and the double-layer background (no C_dl
here; 12.1). Read it as a lower bound, or as a way to rank designs, and confirm the
winner with measured blanks (`api.calibrate`). It runs from Python only, with no panel in
the app (12.4).

**From a script:**

```text
res = api.predict_lod(model, waveform, electrode, "c.DA", [0.0005, 0.001, 0.002, 0.005],
                      api.NoiseSpec(level=1e-9, scale="absolute", seed=1),
                      n_replicates=5, n_trials=50, compare_n=(3, 10))
res.lod_M, res.loq_M, res.linear_range_M, res.by_n
api.write_manifest(res, "lod_prediction.json")
```

The arguments that read the peaks are `calibrate`'s: `sweep`, `baseline`, `smooth_V` and
`weights` (default `"none"`, since absolute white noise has constant scatter). `limits`
bounds every run and the curves read (`max_lod_readings`, 15.3). `timeout_s` is checked
between runs and between experiments. The manifest (kind `virtual_lod`) records the
model, the series, the noise with its seed rule, the design, the reading, and every
result above.

**Worked example.** This is a reversible couple on a 3 mm disc, measured by DPV at a 50 mV
pulse, with 1 nA of white noise per datum. It runs as a test
(`tests/test_virtual_lod.py::test_manual_predicted_lod_example_runs`):

```python
# manual: lod
from echemlab import api

# A reversible couple, D = 7·10⁻⁶ cm² s⁻¹, on a 3 mm disc (7.07 mm²)
model = api.load_model(
    text="""
schema: 2
kind: simple
chemistry: {E0: 0.0, n: 1, D_ox_cm2_s: 7.0e-6, D_red_cm2_s: 7.0e-6,
            kinetics: butler_volmer, k0_cm_s: 1.0, alpha: 0.5, c_ox_mM: 1.0, c_red_mM: 0.0}
"""
)
dpv = api.Waveform(
    "DPV",
    E_start=0.2,
    pulse=api.Pulse(E_end=-0.2, step_V=0.002, t_pulse_s=0.02, t_base_s=0.18, pulse_V=-0.05),
)
noise = api.NoiseSpec(level=1e-9, scale="absolute", seed=1)  # σ = 1 nA per datum

res = api.predict_lod(
    model,
    dpv,
    api.Electrode(area_mm2=7.07),
    "P.c_ox_mM",
    [0.0005, 0.001, 0.002, 0.005],
    noise,
    n_replicates=5,
    n_trials=50,
    compare_n=(3, 10),
)
print(f"b = {res.sensitivity_A_per_M:.4f} A/M, σ_blank = {res.sigma_blank_A * 1e9:.2f} nA")
print(f"LOD = {res.lod_M * 1e9:.0f} nM, LOQ = {res.loq_M * 1e9:.0f} nM")
for row in res.by_n.sort_values("n_replicates").itertuples():
    print(
        f"N = {row.n_replicates:2d}: median {row.lod_median_M * 1e9:.0f} nM, "
        f"5–95 % {row.lod_p05_M * 1e9:.0f}–{row.lod_p95_M * 1e9:.0f} nM, "
        f"spread {row.lod_rel_sd:.2f} (white noise: {row.rel_sd_white:.2f})"
    )
```

The predicted LOD prints:

```text
b = 0.0321 A/M, σ_blank = 0.49 nA
LOD = 50 nM, LOQ = 153 nM
N =  3: median 41 nM, 5–95 % 18–84 nM, spread 0.48 (white noise: 0.52)
N =  5: median 48 nM, 5–95 % 29–71 nM, spread 0.31 (white noise: 0.36)
N = 10: median 49 nM, 5–95 % 31–66 nM, spread 0.26 (white noise: 0.24)
```

The slope is 1.3 % below eq. 8.4.9 of Bard et al. (2022), 0.0325 A M⁻¹. That equation
assumes the effective bulk, which needs t_p ≪ the period, and here t_p is 0.1 of it.
σ_blank/σ = 0.49, the 2 mV reader's ‖w‖. The LOD at a known σ is 3.3 × 0.49 nA /
0.0321 A M⁻¹ = 50 nM. The LOD lies below the lowest standard (500 nM), and the result
warns that the line is extrapolated there. Add a level near the LOD to check it. The
central 90 % of simulated experiments with 3 blanks gave 18–84 nM; with 10 blanks,
31–66 nM. The measured spreads, 0.48, 0.31 and 0.26, agree with the white-noise values
within one or two standard errors of a spread from 50 experiments (about 10 % each).

**Checks** (`tests/test_virtual_lod.py`). For a reversible couple with white noise, DPV's b
is eq. 8.4.9's to 3·10⁻³. σ_blank is σ‖w‖, with w built by reading unit vectors. The LOD is
3.3·σ‖w‖/b. Over 200 experiments at N = 3, 5 and 10, the mean LOD is c4(N) of it and its
relative SD is √(1 − c4²)/c4. Doubling σ doubles the LOD, and doubling the area halves it.
On the same grid with the same per-datum σ, the SWV LOD is (0.4514/0.9122)·‖w_SWV‖/‖w_DPV‖
of the DPV one: SWV's net peak (Bard et al., 2022, eq. 8.5.3, Table 8.5.1) is about twice
DPV's at the same 50 mV. CV's b is Randles–Ševčík's to 1 %.

**Sources.** ICH (2005, §6.3 and §7.3) for the LOD and LOQ. Bard et al. (2022, eq. 8.4.9 and
Table 8.5.1 / eq. 8.5.3) for the closed-form slopes, as chapter 6 reads them. The χ² law of
a normal sample's variance, from which c4 follows, is a textbook result and was not checked
on a PDF for this section.

## References

Bard, A. J.; Faulkner, L. R.; White, H. S. (2022). *Electrochemical Methods: Fundamentals and Applications*, 3rd ed. Wiley. ISBN 9781119334064

Currie, L. A. (prepared for publication by) (1995). Nomenclature in evaluation of analytical methods including detection and quantification capabilities (IUPAC Recommendations 1995). IUPAC Analytical Chemistry Division, Commission on Analytical Nomenclature. *Pure Appl. Chem.* 67, 1699–1723. [doi:10.1351/pac199567101699](https://doi.org/10.1351/pac199567101699)

Draper, N. R.; Smith, H. (1998). *Applied Regression Analysis*, 3rd ed. Wiley.

ICH (2005). *Validation of Analytical Procedures: Text and Methodology* (Q2(R1)). ICH Harmonised Tripartite Guideline, Step 4, November 2005 (Q2A of 27 October 1994 with Q2B of 6 November 1996).

Miller, J. N.; Miller, J. C.; Miller, R. D. (2018). *Statistics and Chemometrics for Analytical Chemistry*, 7th ed. Pearson.
