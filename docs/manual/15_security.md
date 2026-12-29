# 15. Security

This chapter says what echem-lab protects against, and what it does not, when it reads a
file it did not write. It matters most when a script or a tool (an LLM agent among them)
feeds echem-lab files that came from someone else: a colleague's session, a model file from
a paper's supplement, a folder of instrument exports. It is a contract: tests check each
point, and a point that is not yet in place says so.

Sections: the trust boundary ([15.1](#151-the-trust-boundary)), no network and no outside
code ([15.2](#152-no-network-no-outside-code-processes-and-pickle)), resource budgets
([15.3](#153-resource-budgets)), time ([15.4](#154-time-a-cooperative-timeout)), reading
data files ([15.5](#155-reading-data-files)), reading YAML
([15.6](#156-reading-yaml)), validation by field ([15.7](#157-validation-by-field-and-fuzzing)),
manifests and untrusted text ([15.8](#158-manifests-untrusted-text-writes-and-the-supply-chain)).

## 15.1 The trust boundary

- **Trusted:** whoever calls echem-lab from Python in the same process. The API does not
  protect a caller from itself: a script can raise every budget, pass any path, and run
  any code it likes.
- **Not trusted:** the content of every file echem-lab reads (model files, `fit.yaml`,
  sessions, instrument exports and their headers, file names, instrument metadata) and
  any text derived from it, including an error message that repeats part of it.
- **The API and the command line are different.** `echemlab.api` reads only what the
  caller hands it (a text, a path, arrays) and writes only through `write_manifest`.
  `fit_folder.py` does more, on its own account: it *finds* files with the pattern a
  `fit.yaml` names (`read.pattern`) and *writes* its outputs to a folder. Those are
  effects of the command line, described in 15.5 and chapter 5, not guarantees of the
  API.

The budgets, bounded readers and validation below stand between an untrusted file and the
process. They make a hostile or broken file fail fast, by name; they do not make its
content true. A file can still hold wrong values in the right form.

## 15.2 No network, no outside code; processes and pickle

**What the package never does.** `echemlab` opens no network connection, evaluates no text
as code (no `eval`, `exec` or formula strings: an R_u law is one of a closed list of names,
chapter 3), loads no plugins, and reads YAML only with PyYAML's safe loader under a budget
(15.6). A file is read as data, never run.

**The test that watches it is a safety net, not a guarantee.** `tests/test_package_safety.py`
scans the source (Python's own parser, not text search) and fails if:

- a module of `echemlab/` imports one of `socket`, `ssl`, `urllib`, `http`, `requests`,
  `ctypes`, `marshal`, `pickle`, `shelve`, `subprocess`, `importlib` (and a few kin)
  directly, under any alias;
- `echemlab/`, the app or `fit_folder.py` uses `eval`, `exec`, `compile`, `__import__`
  (also as `builtins.eval` or `getattr(x, "eval")` with the name written out), a full or
  unsafe YAML loader (`yaml.load`, `full_load`, `unsafe_load`, `yaml.Loader`, also
  imported under another name), or a call that runs another program (`os.system`,
  `os.popen`, `os.exec…`, `os.spawn…`, `os.fork`), each found through the file's import
  aliases;
- a module other than `fit.py` and `batch.py` reaches a process-starting API.

The test checks its own detector on examples of each form, and on safe forms it must leave
alone. What it cannot see: imports made by the libraries echem-lab uses (NumPy, SciPy,
pandas and `multiprocessing` import some of these modules themselves, and that cannot be
helped), a name built at run time (`getattr(x, name)` with a computed `name`), and the
Streamlit app's own server (which listens on `localhost` only). A clean scan says the
package's own code does none of the forms listed; it does not prove what the process does.

**Processes and pickle, as they are.** Two places start worker processes, each with its
own protocol:

- **A fit** (`fit.py`; the API's `fit`, the Fit data tab, each file of `fit_folder.py`):
  with `workers` > 1 (or `None`: every CPU) the simulations of one round run in a
  `ProcessPoolExecutor` started with *spawn* on every system, with as many processes as
  the round has simulations, at most `workers`. The pool is kept for 120 s after a fit so
  the next one starts faster; a fit running at the same time as another gets a private
  pool. Each job carries, by **pickle**, a trial model (the model with that round's
  parameter values), the electrode, the waveform, the output times, the pH and the
  numerics; the result comes back the same way. Through the API, `max_fit_processes`
  bounds how many worker processes all fits of one Python process hold at once (15.3).
- **A folder** (`batch.py`, `fit_folder.py`): one pool of `--workers` processes (default
  every CPU, at most one per job), Python's default start method, over the jobs (a file,
  a session curve, or a cycle). Each job carries a file's path, the parsed `fit.yaml`
  (a `FitConfig`), the curve and cycle numbers and the data folder; the worker reads the
  file itself (bounded, 15.5) and fits it with `workers=1`. The row, the manifest and the
  curves come back by pickle.

These are objects echem-lab built in the parent from your inputs (a model file is plain
numbers and names by then), not pickled data from a file: echem-lab never loads a pickle
file, and nothing a worker receives comes from outside the process that started it. A
worker is a copy of the same program, trusted as its parent is. A script that fits with
`workers` > 1 must guard its entry point with `if __name__ == "__main__":` (spawn imports
the script again in each worker; 14.5).

## 15.3 Resource budgets

Every budget is a field of `echemlab.api.Limits`. Past one, echem-lab raises
`LimitError` (a `ValueError`) whose message names the budget, the value asked for and the
maximum, and says how to raise it:

```text
max_yaml_expanded_nodes: 1111111 exceeds the budget of 10000 (YAML nodes once aliases
and merges are expanded); raise it from Python with
echemlab.api.Limits(max_yaml_expanded_nodes=...) if the input is trusted
```

The error carries `limit`, `value` and `maximum` as attributes. Where the size can be
counted before the work starts (a file's bytes, a model's species, a run's output times,
a fit's simulations), it is counted first, so the refusal costs nothing; a fit's
simulations are also counted as they run.

**Only Python can raise a budget.** Pass `limits=api.Limits(...)` to `load_model`,
`simulate`, `run_series` or `fit`; it applies to that call:

```python
# manual: python
from echemlab import api

big = api.Limits(max_rows=5_000_000, max_output_times=20_000_000)
assert big.max_rows == 5_000_000 and api.Limits().max_rows < big.max_rows
# e.g. api.fit(model, datasets, spec, electrode, limits=big)
```

No file can name a budget: the readers never look for one, and a key such as `limits:`
or `max_yaml_depth:` in a YAML file changes nothing (a test checks it). `fit_folder.py`
and the app run with the defaults.

**The budgets and their defaults.** Each default is about ten times the largest case
echem-lab ships or tests, measured over the examples, the test suite's
quick run (every check recorded, and every engine run's mesh, output times, programme
legs and CPE ladder) and, for the reading budgets, 30 real PalmSens sessions found on the
development machine (14 MB the largest). Where a real file was larger than every shipped
one, the default is ten times the real file. A few defaults are rounded up past ten
times where real instrument data called for it (the cycles and staircase steps of a
10-scan PalmSens session), or are not sizes of a case (`max_fit_processes`).

| Group | Budget | Counts | Largest case | Default |
|---|---|---|---|---|
| Reading | `max_file_bytes` | bytes of a data file | 979,887 (examples); 13,972,310 (a real session) | 167,772,160 (160 MiB) |
|  | `max_text_chars` | decoded characters | 979,886; 6,986,154 (a real session) | 167,772,160 (as the bytes) |
|  | `max_rows` | lines of an export, points of an array or dataset | 16,018 (examples); 3,538 (real) | 200,000 |
|  | `max_columns` | columns of the numeric block | 4 | 64 |
|  | `max_measurements` | measurements, and curves, of a session | 3 (tests); 2 (real) | 50 |
|  | `max_json_depth` | JSON nesting of a session | 11 (real) | 128 |
|  | `max_json_nodes` | JSON values of a session | 841,440 (real) | 10,000,000 |
| YAML | `max_model_bytes` | characters of a model file | 10,022 (tests); 2,302 (examples) | 131,072 (128 KiB) |
|  | `max_yaml_depth` | nesting, also through aliases | 6 | 64 |
|  | `max_yaml_nodes` | nodes parsed | 391 (an app session, tests) | 5,000 |
|  | `max_yaml_aliases` | aliases parsed | 1 (tests) | 100 |
|  | `max_yaml_expanded_nodes` | nodes with aliases and merges expanded | 391 | 10,000 |
| Model | `max_species` | species as written | 6 (tests) | 60 |
|  | `max_reactions` | reactions as written | 5 (tests) | 50 |
|  | `max_film_states` | states × dispersion nodes × film cells | 8,591 (tests) | 100,000 |
|  | `max_cpe_branches` | R–C branches of a CPE ladder | 69 (tests) | 1,000 |
| Run | `max_cycles` | cycles of a CV | 3 (examples); 10-scan sessions seen | 50 |
|  | `max_programme_legs` | legs (staircase steps) of a programme | 242 (examples); ~35,000 for a 10-scan 1 mV staircase on real data | 50,000 |
|  | `max_output_times` | times a run returns | 320,001 (tests) | 5,000,000 |
|  | `max_state_values` | states × output times (8 bytes each) | 11,602,320 (tests) | 120,000,000 (≈ 1 GB) |
| Fit | `max_datasets` | datasets in one fit | 5 (tests) | 50 |
|  | `max_optimiser_variables` | variables of the optimiser | 5 | 50 |
|  | `max_fit_simulations` | simulations, the Jacobian's included | 1,443 (examples, tests) | 20,000 |
|  | `max_fit_processes` | worker processes of concurrent API fits | (not a size of a case) | max(16, 2 × CPUs) |
| Calibration | `max_calibration_files` | files (or datasets) in one calibration | 15–25 (tests, examples) | 1,000 (10 levels × 10 replicates × 10) |
| Predicted LOD | `max_lod_readings` | curves read over one `predict_lod` | 18,000 (tests); 4,500 (the manual's example) | 200,000 |

What each budget counts:

- **Reading** (15.5): `max_file_bytes` a data file's bytes; `max_text_chars` its
  characters once decoded; `max_rows` the lines of a text export, the points of one
  session array or of one dataset; `max_columns` the columns of a text export's numeric
  block; `max_measurements` a session's measurements, and its curves (measurements ×
  scans); `max_json_depth` a session's JSON nesting.
- **YAML** (15.6): `max_model_bytes` the characters of a model file (and the bytes of
  one read from a path, and of `fit_folder.py`'s `fit.yaml`); `max_yaml_depth` its
  nesting, also through aliases; `max_yaml_nodes` and `max_yaml_aliases` what the parser
  builds; `max_yaml_expanded_nodes` the nodes once every alias and merge is expanded.
- **Model:** `max_species` and `max_reactions`, as the file writes them (before fast
  steps are lumped; a surface layer's oxidation states and couples, a mixed model's
  both and its exchanges); `max_film_states` a surface layer's states × E⁰′ dispersion
  nodes × film cells (an upper bound: the dispersion counted with the couples' total n);
  `max_cpe_branches` the R–C branches of a CPE's ladder for the run (chapter 10).
- **Run:** `max_cycles` a CV's cycles; `max_programme_legs` the legs of its programme (a
  staircase's steps counted from its travel and step before any is built);
  `max_output_times` the times a run returns; `max_state_values` states × output times,
  the memory a run's solution takes at 8 bytes each (the solution mesh, counted with the
  engine's own mesh rule, times the species, plus the surface states).
- **Fit:** `max_datasets`; `max_optimiser_variables` (the shared names plus one
  capacitance per dataset when it is fitted per dataset); `max_fit_simulations`, the
  simulations a fit may run **with the Jacobian's**: least squares does not count the
  forward differences of its Jacobian in `max_evaluations`, so a fit can run about
  `max_evaluations × (1 + variables)` rounds, each one simulation per dataset. That bound
  is checked before the fit, and the simulations are counted again at every round;
  `max_fit_processes`, the worker processes of all API fits running at once in one
  Python process (two app sessions, a script's threads): the fit module keeps one pool
  and gives a concurrent fit a private one, and this budget is what keeps private pools
  from growing without bound.
- **Calibration** (chapter 16): `max_calibration_files`, the files a folder's
  pattern finds (checked before any is read) or the datasets given; each file is then
  read under the reading budgets.
- **Predicted LOD** (16.8): `max_lod_readings`, the simulated curves
  `predict_lod` reads over all its experiments, counted from the design before anything
  runs; its runs are checked as a series' points are.

A series is checked point by point before it starts (`run_series`, at most 30 points as
before).

## 15.4 Time: a cooperative timeout

`simulate`, `run_series` and `fit` take `timeout_s` (seconds, None by default). The clock
starts when the call starts, so the checks of its inputs, the reading of its datasets
and their preprocessing count. Past it they raise `TimeoutExceededError` (a
`TimeoutError`, and an `EchemLabError`) with `timeout_s`, `elapsed_s` and `stage`, where
it was noticed; a fit's carries `best_values`, the best point so far.

The timeout is **cooperative**: it is checked between units of work, and a unit in
progress is never cut off. It is noticed at most one unit late:

| Call | Checked | A unit is |
|---|---|---|
| `simulate` | before and after the run, after the resolution check's run | one run |
| `run_series` | before the first point, after every point | one point's run |
| `fit` | before the fit, after every round (also while a parallel batch runs, every 0.25 s), after the fit returns | one round, or one Jacobian batch; the end-of-fit resolution check (one run per dataset) and the pool's shutdown, which waits for running simulations |

`FitSpec.time_limit_s` is a different, older limit: it bounds the optimisation alone and
raises `FitStoppedError`; `timeout_s` bounds the whole call.

**No hard timeout.** echem-lab offers no deadline that cuts a run off. To get one, run the
call in a child process and kill it. Measured cost: in a spawned child, a fit took a fixed
2.2 s more (process start and `import echemlab.api`, on a heavily loaded 8-core Apple M2),
the pickled inputs and result were 14–35 KiB, and `terminate()` stopped a fitting child in
8–17 ms. For a fit of a minute or more that is a few per cent; for a fast fit (a surface
layer, 0.02 s) it is a hundred times the fit itself, and the child cannot reuse the kept
worker pool. A caller who needs a hard deadline can do this with `multiprocessing` (the
API's inputs and results pickle); the package does not wrap it.

## 15.5 Reading data files

**One descriptor.** A file is opened once, and the checks are made on the open
descriptor: it must be a regular file (not a folder, a pipe or a device: a pipe would
block a plain open, so it is opened non-blocking and then refused) whose size is at most
`max_file_bytes`, and it is read in 1 MiB chunks, stopping one byte past the budget (a
file that grows while it is read is refused too). The chunks are then joined, so a file
at the budget is briefly held twice in memory. Nothing is checked by name and then opened
again, so a file swapped between the check and the read is not a risk.

**Symbolic links.** A path the caller names is followed (`load_model(path=...)`,
`fit_folder.py --config`): the caller chose it. A file `fit_folder.py` *finds* with
`read.pattern` is not: the pattern comes from a file, so a link (to a file, or through a
linked folder) is left out and listed (*left out: name: a symbolic link: not followed*),
as is anything the pattern reaches outside the data folder (`../*`). The open itself
refuses a link (`O_NOFOLLOW`), so a file replaced by a link after it was found is refused
too, and its row in `results.csv` says why. On Windows, which has no `O_NOFOLLOW`, the
link is refused by a check just before the open; a link created between the two is not
caught there.

**Decoding.** A text export is decoded as UTF-16 when its bytes start with UTF-16's
byte-order mark; else as UTF-8 (a UTF-8 byte-order mark dropped); else as Windows-1252,
**with errors replaced**: that last step never fails, so a file in another encoding reads
with some characters changed (to U+FFFD), never refused. Only the numeric block is used,
and the header's current unit survives (µ is byte 0xB5 in Windows-1252, as CHI, EC-Lab
and Nova write it). A PalmSens session is UTF-16 with its mark, or UTF-8; anything else
is refused. A DropView file is gzip-compressed XML read as UTF-8 only; decompression stops
once the decompressed text passes `max_text_chars`, so a gzip bomb is refused without
being expanded, and a DOCTYPE or ENTITY declaration is refused.

**Bounds, and when they act.** A text export: its bytes and decoded characters, then its
lines, counted on the text before the list of lines is built; a line with more fields
than `max_columns` is never split in full (it cannot be a row of the table), and the
table's width is checked before any row is converted. A session: its bytes and decoded
characters, then its JSON values (objects, arrays and items, counted as `{`, `[` and `,`
on the text, an upper bound) **before** the JSON is parsed; its nesting, measurements,
points per array and curves are checked once it is parsed, before or as the curves are
built. A session nested deeper than Python itself can parse is a `ValueError` (*JSON
nested too deeply*), not a crash.

## 15.6 Reading YAML

Every echem-lab file (models, `fit.yaml`, sessions) is read by one loader,
`config.load_yaml`: PyYAML's safe loader (no Python objects, only data), under a budget.
Before anything is built from the file, it checks the text's length, counts nodes,
aliases and nesting as the parser composes them, and then walks the composed graph once,
without recursion, to count what it would be **with every alias and merge expanded**.
That last count is what stops a "billion laughs" file: nested anchors, each used ten
times, stand for 10⁹ values in a few hundred bytes. An alias to a node that contains it
(a cycle) is refused by name (*network.reference contains itself*).

**Duplicate keys are refused.** PyYAML keeps the last of two equal keys in one mapping,
silently; echem-lab refuses the file and names the key and its line (*found the key 'E0'
twice (a duplicate key)*). Keys that a Python dict would merge count as equal (`1` and
`true`). A key written beside a `<<:` merge overrides the merged one, as YAML says: that
is not a duplicate. No example or test file shipped with echem-lab had a duplicate key
(all 43 checked).

## 15.7 Validation by field, and fuzzing

Each field is checked for what it can hold, not by one global rule. A number field refuses
text, true/false, a list or a mapping, and an integer too large to be a number; a
true/false field refuses anything else. The simple E/EC/EC′ form (`chemistry:`) is the one
exception: a value its kinetics does not use is kept as written, and checked only when
used. Infinity is **not** refused as such: where a field gives it a meaning, it keeps it (a
surface couple's `ks_s: .inf` is a reversible, Nernstian couple). Ranges (a positive
concentration, 0 < α < 1) stay each model's own checks (chapter 4). Whatever a file holds,
a reader returns a model or a table, or raises a `ValueError` (through the API a
`ModelError`) that names what failed; a `TypeError`, `KeyError` or `AttributeError` from
inside a reader is a bug.

That contract is tested by **property-based fuzzing** (Hypothesis): every shipped
example that loads as a model is mutated, one value replaced (by null, a bool, a huge or
non-finite number, text, a list, a mapping) or one key removed, and loaded again; the
same for the `fit.yaml` reader, any text through `load_model`, any bytes and tables
through the text reader, and mutated sessions and any bytes through the session reader.
A model that still loads must also pass the budgets' counting. The quick suite runs 150
cases per test, the same each time; `ECHEMLAB_FUZZ_EXAMPLES=2000` runs a deeper random
search (`tests/test_api_fuzz.py`).

## 15.8 Manifests, untrusted text, writes and the supply chain

### What a manifest records about your files: a whitelist

A manifest records what was computed in full (the model's parameters, the numerics, the
results, the resolution check), but each **input file's record** holds only a fixed list of
fields: its **name** (an absolute path cut to its base name) and its **SHA-256** (`file`,
`sha256`, `hashed`), how it was read (`columns`, `current_unit`, `waveform`, `pH`), what
part was fitted (`fit_segments`, `fit_windows_V`, `fit_window_V`, `n_points_fitted`,
`cycles`, `cycles_before`, `background`), the blank (`blank`: its own record, cut the same
way), the example it came from (`origin`), the first line of a file Simulate wrote with
noise (`simulated_with_noise`: the file's own text), why a file could not be read
(`unread`), a CA fit's per-file results (`fit`, `errors_1sigma`, `r2`) and, for an
instrument session, the **method values** the instrument recorded (`instrument`: technique,
scan rate, potentials, step, number of scans, which scan). Any other key of a file's
record, or of its `instrument` block, is left out, whatever a caller passes. The whitelist
is of keys: what a kept field holds is kept as given (a script's own `columns` dictionary,
say), and the rest of the manifest is the computed record. Two kinds of field are withheld
by default and written only on request:

| On request | What it adds | Where it came from |
|---|---|---|
| `instrument` | the instrument's serial number (`device_serial`), the measurement's start time (`started_utc`) and its title (`measurement`) | a PalmSens session |
| `paths` | the data folder of a `fit_folder.py` run (`run.json`'s `fit.data_dir`), and the folders of a dataset named by an absolute path (an API `Dataset` named `/Users/ana/runs/a.txt`; a relative name or a label such as `20 mV/s` is kept as written) | the command line, a script |

Ask for them from Python with `api.write_manifest(result, path, include=("instrument",
"paths"))` (either, both, or none), and from the command line with
`fit_folder.py ... --manifest-include instrument,paths`. The app writes the default. A
manifest that records files says what was done under `redaction`:

```json
"redaction": {"included": [], "withheld": ["instrument", "paths"]}
```

**Why.** A serial number ties a result to one instrument and so to a lab; a start time and a
measurement title can identify a sample or a person; a folder path often holds a user's
name. None of them is needed to reproduce the numbers, and the SHA-256 identifies the exact
file without them. **A file name can identify a person too** (`patient12_cv.txt`): base
names are kept, because a manifest that does not name its files cannot be matched to them;
rename such files before you fit them if the manifest will be shared.

What is withheld is also taken out of the text built from it: a session curve's label
("Sample 12 · scan 2", wherever a manifest repeats it: the columns read, the fit record,
its warnings, the resolution check's rows) reads `[title withheld] · scan 2`; a dataset
named `/Users/ana/runs/a.txt` reads `a.txt` there too; an unreadable file's error in
`run.json` loses the data folder. `results.csv` and the printed progress, which stay on
your machine, still show the full label.

Manifests written before 2.0 keep whatever they recorded; echem-lab still reads them where
it reads a manifest (the citation it carries), and writing one again through
`write_manifest` cuts it to the whitelist.

### Untrusted text, kept apart and marked

Text from an input can carry instructions: a model file's `name`, a column header, a file
name, a session's measurement title, the first line of a synthetic file
(`simulated_with_noise`), or an error message that quotes any of these. echem-lab never acts
on that text, but a program that hands echem-lab's output to an **LLM** can. So:

- Every `SimulationResult`, `SeriesResult` and `FitResult` lists that text apart from its
  numbers, in `result.untrusted`: a tuple of `UntrustedText(where, text, part)`, `where` a
  JSON pointer into the result, `part` `"key"` when the text is a mapping's key (a
  parameter or dataset name) (`/manifest/data/0/simulated_with_noise`, `/datasets/1/name`,
  `/table/status/3`, `/warnings/0`).
- Every API manifest carries an `untrusted_text` block: what the text is, and the JSON
  pointers of the parts that hold it (the model's own block under `parameters`, `data`, a
  fit's per-file names, parameter names, fitted values keyed by name, warnings and model
  card, the resolution check's per-dataset rows, a series' statuses, the reaction
  network's warnings, `network_warnings`, text derived from the model).
- Text **derived** from untrusted text stays marked: a series point's error, a fit's
  warnings, a session curve's label are listed where they land. Every `EchemLabError`
  carries `untrusted_message = True`: its message may quote an input.

**Trimming, quoting or labelling this text does not neutralise instructions written in
it.** An LLM can follow an instruction inside a quoted, truncated or tagged string. Keep
these fields out of the instruction part of a prompt; if an LLM must see them, give them as
data it is told not to act on, and do not let its answer trigger actions (writing files,
sending mail, running code) without a check that does not depend on that answer.

The command line's and the app's manifests are cut to the whitelist but do not carry the
`untrusted_text` block (2.0 changes their content only by the redaction); the same parts
hold the same kind of text there.

### Writing a manifest: exclusive and atomic

`write_manifest` makes the JSON text first (a value Python's JSON encoder cannot write, an
object, fails before any file is touched, as `InputError`; NaN and infinity are written as
`NaN` and `Infinity`, as before, not refused), writes it to a new file beside the target
(created exclusively, a random name) and flushes it to disk, then gives it the target's
name in one step: a hard link, which fails if the target exists, so **an existing file is
never replaced** unless `overwrite=True`, which renames over it (the replaced file's
permissions are kept). A reader never sees half a manifest, and a link (symbolic or not)
already at the target counts as an existing file: it is not followed. On a drive without
hard links (some network or FAT drives) the file is created exclusively and written in
place: still never over an existing file, but not atomic (a write that fails removes it).
Any other failure (a full or failing disk) is raised, and the temporary file is removed
whatever happens, an interrupt included.

`fit_folder.py` writes its manifests and `run.json` the same way, with `overwrite` (a rerun
into the same `--out` replaces its own files, as before); its CSV files and the copy of
`fit.yaml` are written as before.

### Dependencies: the ranges that are tested

`uv.lock` pins exact versions, and what reads it gets them: the start scripts
(`start.sh`, `start.command`, `start.bat` run `uv run --frozen`), `uv run --frozen` and
`uv sync --frozen`. An install that does not read it (`pip install`, `uv pip install`, a
package built from this folder) takes the newest versions inside the ranges of
`pyproject.toml`, which the API does not widen (it adds no dependency):

| Package | Range (pyproject.toml) | Tested |
|---|---|---|
| `numpy` | `>=1.24` | 2.5.5 |
| `scipy` | `>=1.11,<2` | 1.18.1 |
| `pandas` | `>=2.0` | 3.1.1 |
| `altair` | `>=5.0` | 6.3.0 |
| `streamlit` | `>=1.51` | 1.67.0 |
| `PyYAML` | `>=6.0` | 6.0.4 |
| `pybaselines` | `>=1.1` | 1.2.1 |
| `matplotlib` | `>=3.8` | 3.11.2 |

"Tested" means the test suite passes with those versions, on Python 3.14.3 on macOS (arm64),
the locked environment for that Python. The lock also resolves older versions for Python
3.10 and 3.11 (NumPy 2.2.6 and 2.4.6, SciPy 1.15.3 and 1.17.1, pandas 2.3.3), but the suite
has not been run on them, and **the lower bounds of the ranges have not been tested**:
they are what the code is written for, not what was checked. SciPy is capped below 2 because
`surface.py` reads Radau's dense-output internals (a test guards them). A test
(`tests/test_package_safety.py`) keeps this table's ranges equal to `pyproject.toml`'s.
A tagged release archived on Zenodo, so that a version can be fetched as it was, is planned
with 2.0 and not yet in place.
