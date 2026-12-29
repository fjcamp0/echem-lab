# 14. Python API

echem-lab also runs from a script, so other programs can drive it. Since 2.0 the module
`echemlab.api` is the one place a script should import: seven functions, the types they
take and return, and their exceptions. It is for users who analyse many files in Python,
for notebooks, and for tools (an LLM agent among them) that drive echem-lab without the
app. The functions run the same library code as the app's tabs and `fit_folder.py`, so a
result from a script and one from the app agree, number for number, for the same inputs.

**What is stable.** `echemlab.api` and the file format `schema: 2` are echem-lab's public
interface: within a major version (2.x) their names, arguments and defaults do not change
in a way that breaks a script. Everything else in the package (`echemlab.fit`,
`echemlab.engine`, `echemlab.surface`…) is internal and may change in any release. Earlier
chapters name those modules where they explain how something works; for scripts, use this
chapter.

Sections: the functions ([14.1](#141-the-functions)), models
([14.2](#142-load_model-a-model-from-a-file)), simulations
([14.3](#143-simulate-one-run)), series ([14.4](#144-run_series-one-parameter-varied)),
fits ([14.5](#145-fit-one-file-or-a-global-fit)), a worked global fit
([14.6](#146-worked-example-a-global-fit)), manifests
([14.7](#147-manifests-and-write_manifest)), exceptions
([14.8](#148-exceptions)), what SemVer covers ([14.9](#149-what-semver-covers)), known
gaps ([14.10](#1410-known-gaps)), limits and timeouts
([14.11](#1411-limits-and-timeouts)), calibration
([14.12](#1412-calibrate-a-calibration-line-from-measured-peaks)) and a predicted LOD
([14.13](#1413-predict_lod-a-predicted-lod-from-a-simulation)). Chapter 15 says what
echem-lab trusts and what it does not, and how it bounds what an untrusted file can cost.

## 14.1 The functions

| Function | What it does | Returns |
|---|---|---|
| `load_model(text=None, path=None, *, limits=None)` | reads the model of any echem-lab file | `Model` |
| `simulate(model, waveform, electrode, ...)` | one run of a solution, surface or mixed model | `SimulationResult` |
| `run_series(model, waveform, electrode, key, values, ...)` | one run per value of one parameter, peaks (CV, LSV, DPV, SWV), Cottrell or Anson lines read | `SeriesResult` |
| `fit(model, datasets, spec, electrode, ...)` | fits one file, or several together (global fit) | `FitResult` |
| `calibrate(folder_or_datasets, *, technique, ...)` | a calibration line, LOD/LOQ or a standard addition from measured peaks (14.12, chapter 16) | `CalibrationResult` |
| `predict_lod(model, waveform, electrode, key, concentrations_mM, noise, ...)` | the LOD, LOQ, sensitivity and linear range a model would give on CV, DPV or SWV with a potentiostat's noise, before measuring (14.13, 16.8) | `LODPrediction` |
| `write_manifest(result, path, overwrite=False, *, include=())` | writes a result's manifest as JSON, never over an existing file by default, atomically where the drive has hard links (14.7) | the path |

Every `SimulationResult`, `SeriesResult`, `FitResult`, `CalibrationResult` and
`LODPrediction` carries its manifest (`result.manifest`, a dict): the same provenance
record the app exports (chapter 7), with the resolution check's block, and lists the text
it holds from its inputs apart from the numbers (`result.untrusted`, 14.7). Nothing is
written to disk unless you call `write_manifest`.

The parameter types are re-exported from `echemlab.api`, so one import is enough:
`Electrode`, `Waveform` (with `Pulse` and `Acquisition`), `Numerics`, `CPE`, `Background`,
`CellResistance`, `BaselineSpec` (a peak baseline, for `calibrate`) and `NoiseSpec` (a
potentiostat's noise, for `predict_lod`). Their fields are the ones the app's sidebar and
`fit.yaml` use (chapters 3 and 4).

## 14.2 load_model: a model from a file

`load_model(text=...)` takes a file's YAML text, `load_model(path=...)` reads a file:
exactly one of the two, never guessed from the argument. Any file that holds a model
can be read: a network file (`schema: 2`, `network:`), a mechanism or mixed-model file, a
`fit.yaml` or a session (only their model is taken). The model is validated as the app
validates it, so a file with values still to fill in (`.nan`) is refused. Here,
`examples/mechanisms/ee_template.yaml` with both E⁰ set to `.nan`:

```text
>>> from pathlib import Path
>>> text = Path("examples/mechanisms/ee_template.yaml").read_text(encoding="utf-8")
>>> text = text.replace("E0: 0.2\n", "E0: .nan\n").replace("E0: 0.5\n", "E0: .nan\n")
>>> api.load_model(text=text)
echemlab.api.ModelError: mechanism 'EE': fill in: ET1.E0, ET2.E0
```

The result is a `Model`: `kind` is `simple`, `mechanism`, `surface` or `mixed`,
`source_sha256` the hash of the text it came from, and `fit_keys()` lists every name
`fit` accepts for it. A parsed network (the internal `model_file.NetworkFile`) is not a
model and is refused: give its text instead.

A path is read through one descriptor, as a regular file of at most
`Limits.max_model_bytes` (2 MiB by default; 15.5), and the YAML is read under the YAML
budgets: size, nesting, nodes, aliases, their expansion, and no key twice in one mapping
(15.6). The model's species and reactions are counted against their budgets too.

`Model.notes` is a tuple of chemical-sense warnings: a pKa water cannot show, a
protonation above the diffusion limit, an E⁰ far outside the aqueous window, a pH outside
0–14 (chapter 3, *Chemical-sense warnings in square schemes*). They are guidance: a model
with notes loads and runs.

## 14.3 simulate: one run

```text
simulate(model, waveform, electrode, *, numerics=None, pH=None, times=None,
         Cdl_uF=0.0, cpe=None, resistance=None, resolution_check=False,
         limits=None, timeout_s=None)
```

- `waveform`: the technique and its programme (CV, LSV, CA, chronocoulometry,
  staircase, NPV, DPV, SWV), and how its data are sampled (`Waveform.acquisition`).
  `times` pins the output times in s; by default the library samples as the app does.
- `numerics`: passed unchanged to a solution or mixed model (default `Numerics()`, the
  app's *Normal* preset). **A surface model takes none:** it integrates at fixed
  internal tolerances, so `numerics` must be left out (or be the default); anything else
  is refused with *a surface model integrates at fixed internal tolerances and takes no
  numerics*.
- `pH`: a mechanism's pH, or a surface or mixed model's square-scheme pH. A model with
  neither refuses it.
- `Cdl_uF` a double-layer capacitance in µF, or `cpe=ConstantPhase(Q_uF, alpha)` in its
  place (Q in µF s^(α−1)); `resistance=CellResistance(...)` an R_u law and R_p (chapter 3).
- `resolution_check=True` reruns at refined numerics (rtol ÷ 100, mesh twice as fine)
  and records the result in the manifest, as the Simulate tab's *Check convergence*
  button does (3.7). A surface model records why it is not covered.

The result has `time_s`, `potential_V`, `current_A` (A, IUPAC: anodic positive),
`charge_C` (chronocoulometry: the charge passed since the step; else None),
`pulse_peaks` (a DPV or SWV: one dict per sweep with `Ep_V`, `ip_A`, `W_half_V` and a
`status`, read by `echemlab.pulse_peaks` as in
[3.2](03_simulate.md#pulse-techniques-npv-dpv-swv-and-cyclic-swv); else None, and None on
pinned output `times`), `metadata` (the run's notes; `metadata["sense_notes"]` lists a
square scheme's chemical-sense warnings at the run's pH, when there are any) and
`manifest`. Its arrays are read-only copies, so the manifest keeps describing them. Output
`times` you pin are recorded in the manifest (count, ends, SHA-256).

## 14.4 run_series: one parameter varied

```text
run_series(model, waveform, electrode, key, values, *, numerics=None, limits=None,
           timeout_s=None, Cdl_uF=0.0)
```

The Series tab's run (chapter 6) without a simulation function to pass: the API picks the
solver for the model kind. Keys are the tab's (`W.scan_rate`, `P.k0_cm_s`, `c.<species>`,
`pH`…), up to 30 distinct values. CV and LSV give a peak table, CA the line of I against
t^-½, and a CA waveform with `observation="charge"` (chronocoulometry) the line of q
against t^½, Anson's reading (6.5.1; there is an example). DPV and SWV give the pulse
peak table (`series.PULSE_COLUMNS`), with the pulse keys `W.pulse_V`, `W.amplitude_V`,
`W.frequency_Hz`, `W.t_pulse_s` and `W.step_V`; `Cdl_uF` runs every point of a DPV or SWV
series with that double-layer capacitance and fills `background_A` and
`signal_to_background` (refused on the other techniques, recorded as the manifest's
`capacitance`; 6.9 has an example). A value whose run fails does not stop the series:
its row's `status` says why and the value is listed in `result.failed`. One manifest
covers the series (the key, the values, each status). Solution and surface models run; a
mixed model is refused, as the app has no Series tab for it.

## 14.5 fit: one file, or a global fit

```text
fit(model, datasets, spec, electrode, *, numerics=None, limits=None, timeout_s=None)
```

Each measured curve is a `Dataset`:

| Field | Meaning |
|---|---|
| `name` | the file's name (distinct within a fit) |
| `potential_V`, `current` | arrays of the same length; `current` in `current_unit` (`A`, `mA`, `µA` or `nA`; default `A`) |
| `waveform` | the programme it was recorded with: scan rate, vertices, cycles, acquisition |
| `time_s` | the recorded times (None: rebuilt from the scan rate, as the app does) |
| `pH` | this file's pH, for a pH series (None: the model's own) |
| `segments`, `windows`, `window` | what part is fitted (5.5): segment numbers, a window per segment, one window on every segment |
| `background` | a background fitted with the model (5.5) |
| `cycles_before` | cycles of the same programme recorded before, when this one is cut from a longer file |
| `source_bytes`, `columns` | the file's bytes, hashed into the manifest (else the arrays are), and how it was read |

The `FitSpec` says what moves:

- `shared`: the parameters fitted, **one value for every dataset**: model keys
  (`Model.fit_keys()`), the cell's keys, `CPE.alpha`.
- `per_dataset`: what takes its own value in each dataset. Only `Cdl_uF` can: a C_dl per
  file, or with `capacitance=CPE(...)` a CPE's Q per file. With `CPE(share_Q=True)` one Q
  serves every file, and `Cdl_uF` then goes in `shared` (each placement is refused where
  the CPE says the other). A model parameter that differs between files cannot be fitted
  together; fit those files apart.
- `limits`, `max_evaluations` (default 80), `workers` (processes; default all CPUs),
  `time_limit_s`, `cdl_start_uF`, `resolution_check` (default on): as in the Fit data tab
  (5.6).

Several datasets are fitted together, as the Fit data tab fits several files: the shared
parameters move until every simulated curve matches its file at once, each file weighted
by its own largest |I|. The tab calls this same function, so a script and the app give
identical results for the same inputs (tested exactly, not
within a tolerance). A CA dataset is fitted alone by the Cottrell closed form (5.8), for
D and a constant background: `spec.shared` empty or `("D_cm2_s",)`, and limits, a
capacitance, a resistance or any preprocessing are refused, not ignored. Its `DatasetFit`
holds |I| measured and fitted on its times (the fit runs on magnitudes).

The `FitResult` holds `values` and `errors` (±1σ: lower bounds, see 5.7), `r2`, `rmse_A`,
`n_points`, `success` and `message`, `warnings` (identifiability, accuracy),
`correlation`, `datasets` (each file's capacitance and its σ, R², fitted curve and
background), `convergence` (the resolution check), `manifest`, and `peak_charge`: the
charge and electroactive amount per dataset and segment (Q, Γ_Q = |Q|/nFA, N, the
limits' sensitivity, |Q back/Q fwd|, Γ_Q against the model's Γ), or why it is not
available, the same block as the manifest's `fit.peak_charge`
([5.7](05_fit_data.md#peak-charge-and-electroactive-amount)).

**Processes.** With `workers` above 1 the fit starts worker processes (5.6). On macOS
and Windows they start by importing your script again, so a script that fits must keep
its work under `if __name__ == "__main__":`; otherwise Python stops with *An attempt has
been made to start a new process before the current process has finished its
bootstrapping phase*. A notebook needs nothing.

## 14.6 Worked example: a global fit

Three CVs of an adsorbed layer at 20, 100 and 500 mV/s, each with its own C_dl, fitted
together for Γ and E⁰′. The "measured" curves are simulated here with 0.5 % noise, so the
example runs anywhere; with real files, fill each `Dataset` from your arrays instead
(`numpy.loadtxt`, say). Run from the `echem-lab` folder with `uv run python example.py`.

```python
# manual: python
import tempfile
from pathlib import Path

import numpy as np

from echemlab import api

MODEL = """
schema: 2
surface:
  couples:
  - E0: 0.05
  Gamma_mol_cm2: 1.0e-10
"""
truth = api.load_model(text=MODEL)
electrode = api.Electrode(area_mm2=1.0)

# Three "measured" CVs, here simulated: a C_dl of its own in each, 0.5 % noise, in µA
rng = np.random.default_rng(1)
datasets = []
for v, cdl_uF in ((0.02, 5.0), (0.1, 6.0), (0.5, 7.0)):
    wave = api.Waveform("CV", E_start=-0.4, E_vertex=0.5, scan_rate_V_s=v)
    run = api.simulate(truth, wave, electrode, Cdl_uF=cdl_uF)
    i = run.current_A * (1 + 0.005 * rng.standard_normal(run.current_A.size))
    datasets.append(
        api.Dataset(
            f"{v * 1e3:g} mV/s", run.potential_V, i * 1e6, wave, run.time_s, current_unit="µA"
        )
    )

# Start away from the truth; Γ and E⁰′ shared by the three files, C_dl one per file.
# workers=1: three fast runs need no worker processes (and no __main__ guard, 14.5)
start = api.load_model(text=MODEL.replace("E0: 0.05", "E0: 0.0").replace("1.0e-10", "0.7e-10"))
spec = api.FitSpec(shared=("S.Gamma", "ET1.E0"), per_dataset=("Cdl_uF",), workers=1)
result = api.fit(start, datasets, spec, electrode)

for key, value in result.values.items():
    print(f"{key} = {value:.4g} ± {result.errors[key]:.2g}")
for d in result.datasets:
    print(f"{d.name}: C_dl = {d.capacitance:.3f} µF, R² = {d.r2:.5f}")
print(result.manifest["numerics"]["convergence"]["reason"])
saved = api.write_manifest(result, Path(tempfile.mkdtemp()) / "fit_manifest.json")

# What the manifest says of the files (14.7), and the text that came from the inputs
print(result.manifest["data"][0]["file"], result.manifest["redaction"])
print([u.where for u in result.untrusted if u.part == "value"][:2])
try:
    api.write_manifest(result, saved)  # never over an existing file
except FileExistsError as exc:
    print(exc.__class__.__name__)

assert abs(result.values["S.Gamma"] / 1e-10 - 1) < 0.01
assert abs(result.values["ET1.E0"] - 0.05) < 1e-3
```

It prints (the noise is seeded, so the numbers repeat):

```text
S.Gamma = 1.001e-10 ± 4.2e-13
ET1.E0 = 0.05006 ± 0.00022
20 mV/s: C_dl = 5.000 µF, R² = 0.99971
100 mV/s: C_dl = 6.000 µF, R² = 0.99971
500 mV/s: C_dl = 6.999 µF, R² = 0.99970
not checked: surface.simulate integrates a surface model at its own fixed tolerances and takes no Numerics, so a rerun at refined numerics would repeat the same run
20 mV/s {'included': [], 'withheld': ['instrument', 'paths']}
['/manifest/parameters/surfacemodel/couples/0/ks_s', '/manifest/data/0/file']
FileExistsError
```

Γ and E⁰′ come back within their ±1σ of the true 1.0 × 10⁻¹⁰ mol/cm² and 0.05 V, and each
file's C_dl within 0.1 %. The test suite runs this block as written
(`tests/test_api.py::test_manual_python_api_example_runs`).

To fit files instead: `fit_folder.py` (5.9) fits each file **on its own**; for a global
fit of several files use the Fit data tab, or `api.fit` with one `Dataset` per file.

## 14.7 Manifests and write_manifest

Every result carries its manifest (`result.manifest`, a dict): the provenance record the
app exports (chapter 7), with the resolution check's block. `write_manifest(result, path)`
writes it as JSON and returns the path.

```text
write_manifest(result, path, overwrite=False, *, include=())
```

- **Never over an existing file** unless `overwrite=True` (`FileExistsError` otherwise; a
  link at `path` counts as an existing file). `overwrite` takes `True` or `False` only
  (`overwrite=1` is an `InputError`), and a value JSON cannot hold (an object) is an
  `InputError` before anything is written. **Atomic** where the drive offers hard links
  (every local disk echem-lab runs on): the text is written to a new file beside `path`,
  flushed, and then takes `path`'s name in one step, so a reader never sees half a
  manifest. On a drive without them it is written in place, still exclusively (15.8).
- **What it records about your files is a whitelist:** each dataset's base name and SHA-256
  (of the file's bytes when the `Dataset` had `source_bytes`, else of its arrays, said
  under `hashed`), its columns, waveform, pH, unit and what part was fitted. The folders of
  a dataset named by an absolute path are left out, and so are an instrument's serial
  number, start time and measurement title. `include` adds them: `"paths"`,
  `"instrument"`, both, or none (`api.MANIFEST_INCLUDE`). `result.manifest` itself is the
  default (whitelisted) record, and without `include` it is written as it stands (an edit
  you made to it included).
  With `include`, a `FitResult` writes its full record, kept privately, cut again: the
  withheld folders come back, but an edit to `result.manifest` does not (edit after, or
  pass the dict). `include` only keeps what the source holds: an API `Dataset` has no
  instrument fields, so `"instrument"` matters for a manifest dict from elsewhere (an
  unredacted one, `api.write_manifest(full_dict, "full.json", include="instrument")`). A
  manifest dict given in place of a result is cut to the whitelist the same way.
- **Untrusted text is marked:** the `untrusted_text` block lists the JSON pointers of the
  parts that hold text from an input (15.8), and `result.untrusted` lists that text, apart
  from the numbers.

A fit manifest records, beside the whitelist, the shared values, ±1σ and what they mean,
each dataset's capacitance, the iteration and time limits, and `"via": "echemlab.api.fit"`.
A simulation's capacitance is recorded with the app's field names (`kind` `cdl` with
`C_dl_uF`, or `cpe` with `Q_uF_s^(alpha-1)` and `alpha`, plus `added_to` and `notes`), and
a series' `series` block is the app's (key, values, how the peaks or the CA line were read,
the closed form and the disc line on CA) plus `failed` and every point's `status`.

**An example.** The worked example of 14.6 prints its first dataset's name as the
manifest records it, the `redaction` block, the first two pieces of untrusted text (a
string of the model's own block, the couple's `ks_s` written `"inf"`; then the dataset's
name; mapping keys, such as the model's own field names, are listed too, with
`part == "key"`) and the `FileExistsError` of a second write to the same path. To record
a name given as an absolute path in full, or a session's instrument identity, write a
second file with `include`:

```text
api.write_manifest(result, "fit_manifest_full.json", include=("paths", "instrument"))
```

The folders of a name are cut only when the name is an absolute path (`/…`, `~/…`, `C:\…`,
`\\server\…`): a dataset called `20 mV/s` or `runs/a.txt` is kept as written.

**The manifest inside SemVer (14.9).** Within 2.x the documented keys of a manifest
(chapter 7.2's table, the `data` whitelist above, `redaction` and `untrusted_text`) keep
their names and meaning, the whitelist does not grow a field that identifies a person, an
instrument or a place without an `include` name, and the defaults of `include` are not
loosened. New keys may be added in a minor release; a reader should ignore keys it does
not know.

## 14.8 Exceptions

| Exception | Raised when | Also a |
|---|---|---|
| `ModelError` | a file cannot be read as a model, or the model cannot run (its validation) | `ValueError` |
| `InputError` | an argument is refused: a wrong type, a combination the library does not run, malformed data | `ValueError` |
| `LimitError` | a resource budget is exceeded (14.11, 15.3); `limit`, `value` and `maximum` name it | `ValueError` |
| `SimulationError` | the solver failed on inputs it accepted | `RuntimeError` |
| `FitStoppedError` | a fit reached its time limit (`FitSpec.time_limit_s`); `best_values` holds the best point so far | `RuntimeError` |
| `TimeoutExceededError` | `timeout_s` passed (14.11, 15.4); `timeout_s`, `elapsed_s`, `stage`, and for a fit `best_values` | `TimeoutError` |

All derive from `EchemLabError`. The library's own message is kept, and the original
exception is chained (`exc.__cause__`), so a script that caught `ValueError` around the
internal readers still catches these.

## 14.9 What SemVer covers

Inside the guarantee: the seven functions (names, arguments, defaults); `Model` (`kind`,
`source_sha256`, `fit_keys()`), `Dataset`, `FitSpec`, `ConstantPhase`,
`SimulationResult`, `SeriesResult`, `FitResult`, `DatasetFit`, `CalibrationResult`
(with `calibrate`) and `LODPrediction` (with `predict_lod`), with each result's
`untrusted`, and `UntrustedText`; `Limits` (its field names; their default values may be
raised or lowered in a minor release, as they are calibrated on what echem-lab ships);
`MANIFEST_INCLUDE`; the exceptions; the re-exported parameter types with their constructor
fields; the file format `schema: 2`; and the manifest as 14.7 states it (documented keys,
the whitelist, the redaction defaults). Outside it: `Model.model`, `SimulationResult.raw`
and `FitResult.outcome` (the library's own objects, there for inspection), anything whose
name starts with `_`, every other module, and keys of a manifest that are not documented.

## 14.10 Known gaps

- `simulate(..., resolution_check=True)` refuses a pulse technique (NPV, DPV, SWV): the
  app's check compares the datum it plots (Δi of an SWV, a DPV's difference), which the API
  does not build. Run the check in the Simulate tab. Planned for a 2.x release: the pulse
  datum moved into the library, so the API can check it too. (Chapter 12 lists it.)
- `run_series` does not vary a mixed model (neither does the app).
- The timeout is cooperative (14.11): a run in progress is not cut off, and there is no
  hard deadline (15.4).
- The manifests of `fit_folder.py` and of the app are whitelisted as the API's are, but
  only the API's carry the `untrusted_text` block (15.8).

## 14.11 Limits and timeouts

Every function that reads or runs takes `limits=` (an `api.Limits`; None: the
defaults) and, except `load_model` and `calibrate` (which runs no simulation),
`timeout_s=` (seconds; None: no deadline).

**Limits.** Budgets bound what a file or an argument can make echem-lab read, build or
compute: the bytes and lines of a data file, the YAML's nodes and aliases, a model's
species and reactions, a run's cycles, output times and memory, a fit's datasets,
variables, simulations (the Jacobian's included) and worker processes. Past one,
`LimitError` names it, before the work starts where it can be counted (chapter 15.3 has
every budget, its default and the case it was calibrated on). A trusted caller with a
large case raises only what it needs, for that call:

```text
>>> api.simulate(model, api.Waveform("CV", n_cycles=5000), electrode)
echemlab.api.LimitError: max_cycles: 5000 exceeds the budget of 50 (cycles of the
waveform); raise it from Python with echemlab.api.Limits(max_cycles=...) if the input is
trusted
>>> api.simulate(model, api.Waveform("CV", n_cycles=5000), electrode,
...              limits=api.Limits(max_cycles=5000, max_output_times=50_000_000,
...                                max_state_values=10**10))
```

A budget is never read from a file, and `fit_folder.py` and the app run with the
defaults.

**Timeouts.** `timeout_s` is a deadline over the whole call, checked between units of
work: before and after a run, after every point of a series, after every round of a fit
(and while a parallel batch runs). It is cooperative: a run in progress is not
interrupted, so it is noticed at most one unit late (15.4 has the table). Past it,
`TimeoutExceededError`; a fit's carries the best point so far in `best_values`:

```text
try:
    result = api.fit(model, datasets, spec, electrode, timeout_s=600)
except api.TimeoutExceededError as exc:
    print(exc.stage, exc.best_values)     # "after round 37 of the fit", {...}
```

`FitSpec.time_limit_s` stays what it was: a limit on the optimisation alone
(`FitStoppedError`). Use `timeout_s` to bound everything the call does.

## 14.12 calibrate: a calibration line from measured peaks

```text
calibrate(source, *, technique=None, concentrations=None, mode="calibration",
          sweep="out", baseline=None, smooth_V=None, area_cm2=None, weights="auto",
          range_M=None, dilution=1.0, pattern="*.txt", potential_column=None,
          current_column=None, current_unit=None, sign=None, limits=None)
```

`source` is a folder of text exports (read with the bounded readers of 15.5: regular
files inside the folder, no links) or a sequence of `Dataset`. Each file's concentration
comes from its name, or from `concentrations` (one per `Dataset`, in M). Each peak is read
by the pulse reader (DPV, SWV) or Diagnose's CV reader. The result is a
`CalibrationResult`: the sensitivity in A M⁻¹ (and A M⁻¹ cm⁻² with `area_cm2`), LOD and
LOQ with the s they rest on (`s_source` "blank" or "residual"), the linear range, the
lack-of-fit test, the standard addition's c_x, a per-file `table`, warnings, the manifest
(`"kind": "calibration"`) and `untrusted`. Chapter 16 has what each field means, how the
names are read, a worked example and the sources.

`max_calibration_files` (default 1,000) bounds the files of one call, checked before a
folder's files are read; the readers' own budgets apply to each file. A refused argument
is an `InputError`; a budget passed, `LimitError`. A file that cannot be read, or whose
name holds no usable concentration, is not an error: its row in `table` says why.
`calibrate_folder.py` is the same call from the command line (16.4).

## 14.13 predict_lod: a predicted LOD from a simulation

```text
predict_lod(model, waveform, electrode, key, concentrations_mM, noise, *, n_replicates=5,
            n_blanks=None, n_trials=50, compare_n=(), weights="none", sweep="out",
            baseline=None, smooth_V=None, numerics=None, limits=None, timeout_s=None)
```

`model` is a simple or mechanism model, `waveform` a CV, DPV or SWV, `key` a concentration
(`c.<species>`, `P.c_ox_mM` or `P.c_red_mM`) and `concentrations_mM` its values above
zero, at least three; the blank (c = 0) is added. `noise` is an `api.NoiseSpec` with
`scale="absolute"` (σ in A per reported value); `"relative"` is refused by name. Each of
`n_trials` simulated experiments has `n_replicates` noisy curves per concentration and `n_blanks` blanks (None:
as many), read and calibrated as `calibrate` reads measured files. The result is an
`LODPrediction`: the noise-free sensitivity `sensitivity_A_per_M`, `sigma_blank_A`,
`lod_M` and `loq_M` at a known σ (3.3 and 10 × σ_blank/b), `linear_range_M`, the spread
one experiment gives (`lod_median_M`, `lod_p05_M`, `lod_p95_M`, `lod_rel_sd`), `by_n`
(one row per N: the design's and `compare_n`'s), `trials`, the noise-free `series_table`,
`blank_curve`, `warnings`, the manifest (`"kind": "virtual_lod"`) and `untrusted`.
Section 16.8 has what each means, a worked example and the checks.

`max_lod_readings` (default 200,000) bounds the curves read over the whole call
(`n_trials` × (levels × N + blanks) for every N), checked before anything runs; every run
of the series is checked against the run budgets, as `run_series`'s points are.
`timeout_s` is checked between runs and between experiments. A refused argument is an
`InputError`; a budget passed, `LimitError`.

