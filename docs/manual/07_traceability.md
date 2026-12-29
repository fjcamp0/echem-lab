# 7. Traceability

Results from echem-lab end up in papers, theses, talks and proposals, so every number you
export should say how it was made. Four places hold that record: the **CSV files** (the
numbers), a **manifest** beside them (how they were made), a **figure** drawn from the
same CSV, and a **session file** (every input of the app, to come back to). This chapter
says what each holds and omits, and what to cite.

Sections: what each tab exports ([7.1](#71-what-each-tab-exports)), manifests
([7.2](#72-manifests)), figures ([7.3](#73-figures)), the session file
([7.4](#74-the-session-file)), what to cite ([7.5](#75-what-to-cite)) and known gaps
([7.6](#76-known-gaps)).

## 7.1 What each tab exports

| Where | Buttons | Files |
|---|---|---|
| Simulate (solution, surface) | Curve (CSV), Manifest (JSON), Figure (SVG) | `simulation.csv`, `simulation_manifest.json`, `simulation.svg` |
| Simulate (mixed) | Curve (CSV), Manifest (JSON) | `simulation.csv`, `simulation_manifest.json` (no figure button) |
| Series | Peaks (CSV) or CA lines (CSV), Curves (CSV), Manifest (JSON), Curves figure (SVG) | `series_peaks.csv` or `series_ca_lines.csv`, `series_curves.csv`, `series_manifest.json`, `series_curves.svg` |
| Fit data, CV/LSV | Fit manifest (JSON), Measured + fitted curves (CSV), Fitted parameters (CSV), Fit figure (SVG), Residuals figure (SVG); Export config (fit.yaml) | `fit_manifest.json`, `fit_curves.csv`, `fit_parameters.csv`, `fit.svg`, `fit_residuals.svg`, `fit.yaml` |
| Fit data, CA (Cottrell) | Fit manifest (JSON), Residuals figure (SVG) | `fit_manifest.json`, `cottrell_residuals.svg` |
| `fit_folder.py` (a folder of files, outside the app) | — | `results.csv`, `curves/<file>.csv` (CV/LSV only), `manifests/<file>.json`, `run.json`, a copy of `fit.yaml` |

The figure buttons' labels and the files' extension follow Sidebar → Display → *Figure file format* (SVG, PNG or
PDF). Curves in the CSV files are in A, V and s with the IUPAC sign (anodic positive),
whatever the plots showed; model parameters keep the lab units their names carry
(`D_ox_cm2_s`, `c_ox_mM`, `k0_cm_s`, `Cdl_uF`…). [Chapter 2](02_conventions.md#21-units) has the full list of units.

**Keep the manifest with its CSV.** Neither file names or hashes the other: a manifest
says how a result was made, the CSV holds the numbers. Download both from the same screen
and keep them together.

## 7.2 Manifests

A manifest is a JSON file built with the result shown on screen (its `created_utc` is
when the app drew that screen, not when you clicked). For a simulation or series it holds
enough to rerun it and get the same numbers; for a fit it records the inputs, the data
hashes and the result, but not the iteration and time limits the fit ran under, so a fit
stopped by a limit cannot be reproduced from the manifest alone (the session file keeps
those limits, [7.4](#74-the-session-file)). Its keys:

| Key | What it records |
|---|---|
| `kind` | `simulation`, `series`, `fit`, or `batch fit` (the `run.json` of `fit_folder.py`) |
| `created_utc` | when it was written (UTC) |
| `software` | versions of echem-lab, NumPy, SciPy and Python (and Soft Potato's, in a manifest written before 2.0) |
| `cite` | how to cite what computed the result ([7.5](#75-what-to-cite)): `echem-lab` always (the credit line, the reference, the BibTeX and `CITATION.cff` as its source); `softpotato` only when Soft Potato computed the run (its author's request, the reference, the BibTeX and the source URL, word for word). A manifest written before echem-lab 2.0 has Soft Potato's block directly under `cite` |
| `solver` | what computed the result: echem-lab's native solver, the surface module or the mixed model's solver (Soft Potato's `scipy_ivp`, method of lines, 1D, in a manifest written before 2.0); behind R_u, how the drop was solved |
| `units` | potential V, current A with the IUPAC sign (anodic positive), time s, concentration mM |
| `parameters` | every input of the model (`chemistry`, `mechanismspec`, `surfacemodel` or `mixedmodel`), the `electrode` and the `waveform`, under the field names of the code |
| `numerics` | solution and mixed models: the preset name (`custom` for raw values from a fit.yaml), `rtol`, `mesh_refine`, `engine` (the engine that ran: `native` since 2.0, `softpotato` in an earlier manifest of a Soft Potato run; a mixed model is always `native`) and `engine_requested` (the one asked for: `auto` by default from Python or a fit.yaml; the app asks for `native`, the engine that runs). Every manifest, a surface model's too, has `numerics.convergence`, the resolution check or why there is none (below) |
| `model` | the model card, where there is one: regime, assumptions and the papers the equations come from (surface, mixed, native engine, or a solution model behind R_u) |
| `fast_equilibria` | the assumptions taken when a chemical step is lumped as a fast equilibrium |
| `network_warnings` | solution and mixed models (the mixed model's solution side only) whose reaction network drew a warning: the warnings, one string each, as the app shows them ([3.2](03_simulate.md#reaction-network-warnings)); left out when there are none (since 2.0), so a manifest of a model without warnings reads as before. They are text derived from the model (its step keys, ET1, C2…, never a name typed in it), listed under `untrusted_text` with the rest of that text |
| `display` | how the app showed the curves: reference electrode (`unspecified` if left empty), sign convention, the SI prefixes shown, and a note that the exported numbers ignore all of it. Its `reference` block gives the working reference's `offset_V_vs_SHE` (or `null` and `why_no_offset`), its `source`, `T_K` and, for RHE, the `pH` the E⁰ values refer to and `offset_V_vs_SHE_per_run` in a pH series or a fit at several pH ([2.4](02_conventions.md#24-reference-electrode)). A fit manifest adds `fit.E0_vs_SHE_V` when that offset is known. `fit_folder.py` records only `reference_electrode: unspecified` |
| `data` | fits only: per file, its name, SHA-256 hash, columns read, waveform, pH, the blank subtracted (its name and hash, or `none`), the segments and windows fitted, the background baseline, and the instrument's method values when the file had any (technique, scan rate, potentials, step, scans); also, where they apply, the example it came from, the first line of a synthetic file, why a file could not be read, and a CA fit's per-file results. Only these keys: a whitelist (since 2.0; 15.8 lists them). The instrument's serial number, the measurement's start time and its title are left out unless asked for (`fit_folder.py --manifest-include instrument`, or `include` from Python), as is a path ([15.8](15_security.md#158-manifests-untrusted-text-writes-and-the-supply-chain)) |
| `redaction` | a manifest that records files: what it includes beyond the whitelist (`included`) and what it left out (`withheld`): `instrument`, `paths` |
| `fit` | CV/LSV fits in the app: values, ±1σ and what they mean, search ranges, identifiability warnings, correlations, per-file C_dl (with a CPE, per-file `CPE_Q_uF` and a `capacitance` record instead), RMSE and R², points, simulation rounds, the optimiser's message and the weighting. A CA (Cottrell) fit records the method and what ±1σ means; its per-file values, ±1σ and R² are in `data` |

A simulation manifest also carries `ohmic_drop` (when the R_u approximation was used),
`lumped` and `lumping_screen` (when steps were lumped), and `noise` (when noise was added:
kind, scale, level, seed, curve seed and its rule, σ in A, drift and ADC step,
[3.6](03_simulate.md#noise-in-simulate)), `resistance` (the cell's R_u law and R_p, as the
fit.yaml block, [3.6](03_simulate.md#the-cell-an-r_u-law-and-r_p)) and, for a mixed run,
`g_eff` (the interaction an interacting layer reached by uptake). A fit manifest's `fit`
adds `resistance` when the fit had a law or R_p (the fitted record). A series manifest adds `series`:
the parameter (`key` and its label), its `values`, and how the peaks were read (first
cycle, forward from zero, reverse from zero or by Nicholson (1966, eq. 1), and the 1 %
prominence rule) or, on CA, the line read, its closed form, every slope, intercept, R²,
Cottrell slope and deviation, the largest deviation and, on a disc, the disc's line with
its source and whether it is exact for each value.

**SHA-256** is a fingerprint of a file's bytes: if one byte of the data file changes,
the hash changes. To check that a file is the one a fit used, compute its hash
(`shasum -a 256 <file>` on macOS, `certutil -hashfile <file> SHA256` on Windows) and
compare it with the manifest's.

**The resolution check, `numerics.convergence`** (every manifest). Either the check
of these same inputs or an explicit `"checked": false` with its `reason` (`no check was run
for these inputs`, `turned off for this fit …` with `"turned_off": true`, or `not checked:
…` where the check does not apply: a surface model, a Cottrell fit). A checked block of a
simulation:

```text
"convergence": {
  "checked": true, "check": "resolution", "note": "A resolution check: …",
  "refined_numerics": {"preset": "Strict", "rtol": 1e-10, "mesh_refine": 2.0},
  "tolerances": {"potential_mV": 0.1, "relative_percent": 0.1},
  "table": [{"quantity": "ΔE_p (V)", "value": 0.0599, "refined": 0.0599,
             "change": 0.003, "unit": "mV", "converged": true}, …],
  "converged": true, "verdict": "converged",
  "echem-lab": "…", "checked_utc": "2026-12-18T10:00:00+00:00"
}
```

A fit's block has `"parameters": "best fit"`, one entry per file under `datasets`
(`dataset`, `converged`, `verdict`, `table`), the global `converged` and `verdict`, and
`seconds`, the time of the refined runs. A mixed model's carries `scope`: only its
solution side is refined. Simulate's block is the one of the last Check convergence of
the inputs on screen; change an input and the next manifest says `"checked": false`.

**What a manifest does not hold:**

- the data themselves (only their names and hashes);
- for a CV or LSV series, the peak table: that is in `series_peaks.csv` (the CA manifest
  does carry its slopes);
- the ΔE_p estimates of the Series tab and of Fit data's quick estimate;
- which Simulate run, series or fit a figure came from (a figure records only its
  display settings and the CSV name, [7.3](#73-figures)).

**The `display.note` line** reads: "Display choices only: exported curves and fitted
values stay in SI units (A, V, s, C) with the IUPAC sign (anodic positive), whatever the
plots showed." Curves are in SI; fitted model parameters are in the lab units of their
names (`k0_cm_s` in cm/s, `D_ox_cm2_s` in cm²/s, `Cdl_uF` in µF). Read the unit from the
name, not from that note ([7.6](#76-known-gaps)).

**Folder fits.** `fit_folder.py` fits every file in a folder that matches the fit.yaml's
`read.pattern`, with that fit.yaml (or a session file, [7.4](#74-the-session-file)). It
writes one manifest per fitted file (or curve) in `manifests/`, none for a file that
failed or was skipped (`results.csv` gives its reason), plus `run.json`: the model, the
fit choices (parameters, ranges, columns read), the software versions and the name and
hash of every file selected. A per-file manifest's `fit` holds the parameters fitted and
that file's row of `results.csv` (values, ±1σ, C_dl, R², RMSE, status, warnings, and
`resolution_check`: `converged`, `not converged`, `not checked` or `off`); its
`numerics.convergence` holds the end-of-fit check, run unless `--no-resolution-check` was
given (then `"turned_off": true`, in `run.json` too). The
search ranges are in `run.json`, and correlations, simulation rounds and the meaning of
±1σ are not recorded. Its outputs go to
`<data folder>/echem-lab_fits/<UTC time>/` unless you give `--out`.

Since 2.0 the manifests and `run.json` record the files by whitelist: `run.json` no longer
names the data folder, and a session's manifest keeps the instrument's method values but
not its serial number, start time or measurement title. To record them (a lab notebook
kept on your own machine, say), add `--manifest-include instrument,paths` (either name
alone works too):

```text
uv run python fit_folder.py --data-dir data --config fit.yaml --manifest-include instrument
```

The manifests and `run.json` are written atomically (a reader never sees half a file). A
rerun into the same `--out` still replaces them, as it did before 2.0. In the manifests a
session curve's label reads `[title withheld] · scan 2`; `results.csv` is unchanged: its
`curve` column still names a session curve by its full label (title and scan). Chapter
15.8 says why, and what else a manifest withholds.

## 7.3 Figures

Every **Figure** button redraws the plot above it with matplotlib, in one fixed
publication style: 8.5 cm wide by 6.4 cm (one journal column), 8 pt DejaVu Sans, 1 pt
lines, ticks inward, no frame around the legend. SVG and PDF are vector, with the text kept
as text (editable in Inkscape or Illustrator); PNG is 600 dpi. The axis titles, SI prefix
and sign convention are the screen's.

Each curve figure is drawn from the table its CSV exports, so the picture and the numbers
cannot disagree. The file's own metadata (the SVG description, a PNG text chunk,
the PDF Subject) holds the display record, plus the name of the CSV it was drawn from
(`simulation.csv`, `series_curves.csv`, `fit_curves.csv`; the CV/LSV residuals figure
names `fit_curves.csv`, the Cottrell residuals figure none).
The same data give the same SVG, byte for byte.

## 7.4 The session file

**Sidebar → Session: save or load every input → Save session (.yaml)** writes
`echem-lab_session.yaml`: every input of the app in one file, for every model kind. The
button's help says what it holds:

```text
Every input of the app in one file, for every model kind: sidebar, builder tables, Display, and Fit data's choices. Data files are not in it: their names, sizes and SHA-256 hashes are, to check them when you attach them again. No results.
```

**What it saves:**

- the model kind and every sidebar value, including those of the model kinds not shown,
  the solution R_u, the cell's R_u law and R_p (its group's fields; a complete model also
  writes them as the fit.yaml part's `resistance:` block, which a load reads first) and the
  Display choices (reference electrode and its Custom value, sign, figure format);
- the mechanism builder: the mechanism, its tables (empty cells as `null`), the entry it
  came from and each builder entry's own tables; the mixed form and its builder;
- in Fit data ([chapter 5](05_fit_data.md)): whether the example was used, your edits to each file's waveform table (kept
  by the file's name and hash), the column mapping and current unit, the segments fitted
  and their windows, the background baseline, the parameters to fit, the search ranges, the
  iteration and time limits, the resolution check switch, the residual view, and the
  peak settings of Diagnose;
- for each data file and blank: its name, size and SHA-256 hash.

**What it does not save:** the data files; any result (simulations, fits, series,
convergence checks); the settings of the Series tab and of the ΔE_p panels; the peak
panel's baseline comparison and the curve it inspects.

**The file.** It opens with this header:

```text
# echem-lab session. Load it with the app's sidebar → Session → Load. It holds
# the app's inputs (models, builder tables, fit choices) and, for each data file,
# its name, size and SHA-256 hash: never the data. Re-attach the files after
# loading; a file whose hash differs is reported.
```

Then, when the model is complete, the same fit.yaml that Fit data exports (with its
citation note), followed by three keys of its own: `session` (the file's version, 1 at
present), `app` (the inputs above) and `files` (`data` and `blanks`, each a list of
`name`, `sha256` and `size_bytes`). When the model is incomplete the fit.yaml part is
only `schema: 2` and a comment saying so. A builder mechanism, a surface or mixed model, and
the simple E/EC/EC′ form (marked `simple:`) are each written there as their reaction
network (`network:`,
[4.5](04_mechanism_files.md#45-loading-saving-and-sharing),
[10.3](10_surface_models.md#how-a-surface-model-is-saved-the-reaction-network),
[13.5a](13_mixed_models.md#135a-how-a-mixed-model-is-saved)); the `app` part keeps the
builder's tables and the forms' own inputs. The `app` part is what the app restores
from; the fit.yaml part is derived from it. Edit the inputs in the app, not in the file.

**Loading.** **Load a session (.yaml); a fit.yaml or mechanism file loads too** takes a
session, a fit.yaml, a mechanism or reaction-network file or a mixed-model file, in the
form 1.x wrote or the one 2.0 writes. Loading **replaces every
input**, and clears every result. A fit.yaml or model file is converted into the inputs
that build it (a mechanism or mixed-model file sets only its model). After a load the
group shows `Loaded <file> (session).` (or *fit.yaml*, *mechanism file*, *mixed-model
file*) and a yellow note for anything it could not restore, for example:

```text
<key>: not an input this echem-lab has, left out
numerics rtol 1e-06, mesh ×1 is not one of the app's presets: Normal is used
the restored inputs differ from the file's fit configuration in: <parts>. The app shows the inputs; saving the session again writes both from them.
```

The last one appears when the `app` part and the fit.yaml part of a session disagree (a
hand-edited file), or when a fit.yaml sets something the app has no field for.

**Attaching the data again.** The session lists its files; attach them again in Fit data.
Until you do, the Session group and Fit data say which are missing (*Attach again in Fit
data: …*, *From the loaded session, data files still to attach: …*). A file with the saved
name but other bytes is named in an error and does not count:

```text
<file>: not the data file the session was saved with (SHA-256 …, … bytes; saved: …, … bytes). Its edits in the waveform table are not applied: check that it is the right file.
```

When every file is back with a matching hash the app says so once (*Every data file of the
loaded session is attached again; hashes match.*). A save before then keeps the session's
list of files.

**Versions.** The `session` key is the version of the file format, not of echem-lab. A
session in a newer format than this echem-lab reads is refused and changes nothing:

```yaml
# manual: session error: this session file is version 2; this echem-lab reads up to 1: update echem-lab to load it
schema: 2
session: 2
app: {}
files: {}
```

**Sessions and `fit_folder.py`.** A session saved with a complete model carries a fit.yaml:
`fit_folder.py --config echem-lab_session.yaml` reads that part and ignores the rest. It
needs parameters to fit: a session saved before any were chosen in Fit data is refused
with `config lists no parameters to fit`. A session saved with an incomplete model is
refused:

```yaml
# manual: fit error: this session was saved with an incomplete model: it holds no fit configuration (load it in the app, complete the model, save again)
schema: 2
session: 1
app: {}
files: {}
```

(The app itself loads such a session: it restores the draft.)

**Session file, fit.yaml, mechanism file.** A mechanism file ([chapter 4](04_mechanism_files.md)) is the scheme
alone, to share. A fit.yaml is one complete model with its electrode, waveform, numerics
and fit choices, for `fit_folder.py`. A session is everything the app shows, drafts
included, to pick up where you left off; it carries a fit.yaml inside when the model is
complete.

## 7.5 What to cite

**echem-lab** is its own software. echem-lab is an electrochemical simulator designed by
F. Javier del Campo (BCMaterials). Code developed with Claude Code (Anthropic) and Codex
(OpenAI). Cite it in any paper, thesis, poster, talk, proposal or teaching material that
uses a simulation or fit made here; the reference and its BibTeX are in the About tab, in
`CITATION.cff` and `CITATION.md` (in the echem-lab folder), and in every manifest under
`cite.echem-lab`.

**Soft Potato**, by Oliver Rodríguez, is cited only for results it computed: up to the
2.0-dev versions, the Engine cross-check and the Cottrell fit of a CA (Soft Potato's
`fit_cottrell`). echem-lab was built on and validated against Soft Potato; 2.0 runs it for
neither ([3.2](03_simulate.md#engine-echem-labs-native-solver)). Under such a result (Simulate, a series or a fit) the app shows its author's request, word for word:

> **If you use Soft Potato in your research or teaching, please cite the ChemRxiv preprint:**\
> Rodríguez, O. (2022). Soft Potato: an open source electrochemical simulator and toolkit. ChemRxiv. https://doi.org/10.26434/chemrxiv-2022-4bs3w\
> Source of this request: [https://softpotato.xyz/stable/#citation](https://softpotato.xyz/stable/#citation)

with a **BibTeX (Soft Potato)** button beside it (`softpotato.bib`), and that result's
manifest carries the same request under `cite.softpotato`. A result computed by
echem-lab's own solvers shows no such notice, and its manifest cites echem-lab alone.
To check an exported result, look at its manifest: `cite` lists `softpotato` only if Soft
Potato ran, and `numerics.engine` names the engine (an `engine_note` says when the native
core ran a cell or a CPE that Soft Potato cannot).

**Surface and mixed models** are computed by echem-lab's own code. The foot of their page
lists the papers whose equations that code implements (Laviron, Aoki, Clark and Bowden,
Wopschall and Shain, and others): cite those as well. A manifest's `model` card lists them
under `references`.

echem-lab started on Soft Potato (Rodríguez, 2022).

**Methods behind a number.** When you report a result from a series or a ΔE_p estimate,
cite the method it used (the app does not ask for it); the captions name it: Randles–Ševčík and Cottrell (textbook
closed forms), Nicholson (1966) for the reverse-peak ratio, Nicholson (1965) and Matsuda &
Ayabe (1955) for k⁰ from ΔE_p, Laviron (1979) for k_s, Shoup & Szabo (1982) for the disc rim.
[Chapter 11](11_methods_references.md) lists every method with its equation, page and
reference.

**In a methods section**, state echem-lab's version (`software.echem-lab`) and the
solver (`solver`). For a result Soft Potato computed, `CITATION.md` (in the echem-lab
folder) also asks you to state the Soft Potato version (`software.softpotato`), its solver
(`scipy_ivp`, method of lines on a 1D mesh) and, for Nernstian runs other than an E
mechanism on a planar electrode, the k⁰ = 100 cm/s Butler–Volmer workaround described in
`README.md`.

## 7.6 Known gaps

- The manifest's `display.note` says fitted values are in SI units; fitted model
  parameters are in the lab units of their names ([7.2](#72-manifests)).
- The ΔE_p estimates (Series tab and Fit data) are in no export.
- The mixed model's Simulate tab has no figure button.
- A manifest and its CSV do not reference each other: keep them together.
- A fit manifest omits the iteration and time limits the fit ran under (the session file
  keeps them).
- The app writes the whitelisted manifest only: it has no switch to record the instrument's
  serial number, start time or title (the session file you loaded still holds them).

## References

Laviron, E. (1979). General expression of the linear potential sweep voltammogram in the case of diffusionless electrochemical systems. *J. Electroanal. Chem.* 101, 19–28. [doi:10.1016/S0022-0728(79)80075-3](https://doi.org/10.1016/S0022-0728%2879%2980075-3)

Matsuda, H.; Ayabe, Y. (1955). Zur Theorie der Randles-Ševčikschen Kathodenstrahl-Polarographie. *Z. Elektrochem.* 59, 494–503 (in German). [doi:10.1002/bbpc.19550590605](https://doi.org/10.1002/bbpc.19550590605)

Nicholson, R. S. (1965). Theory and application of cyclic voltammetry for measurement of electrode reaction kinetics. *Anal. Chem.* 37, 1351–1355. [doi:10.1021/ac60230a016](https://doi.org/10.1021/ac60230a016)

Nicholson, R. S. (1966). Semiempirical procedure for measuring with stationary electrode polarography rates of chemical reactions involving the product of electron transfer. *Anal. Chem.* 38, 1406. [doi:10.1021/ac60242a030](https://doi.org/10.1021/ac60242a030)

Rodríguez, O. (2022). Soft Potato: an open source electrochemical simulator and toolkit. *ChemRxiv*. [doi:10.26434/chemrxiv-2022-4bs3w](https://doi.org/10.26434/chemrxiv-2022-4bs3w)

Shoup, D.; Szabo, A. (1982). Chronoamperometric current at finite disk electrodes. *J. Electroanal. Chem.* 140, 237–245. [doi:10.1016/0022-0728(82)85171-1](https://doi.org/10.1016/0022-0728%2882%2985171-1)
