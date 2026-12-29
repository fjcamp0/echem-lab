# 9. Troubleshooting

The messages you are most likely to meet, where they come from and what to do about them.
Each entry quotes the message as the app writes it (`<…>` stands for the part that
changes: a file name, a number, a reason; a bare `…` marks where a long message is cut
short here) and points to the chapter that explains the setting behind it. The sections
follow the order in which you meet things: starting the app ([9.1](#91-starting-the-app)),
a model the tabs refuse ([9.2](#92-the-tabs-say-the-model-is-not-ready)), Simulate and Series
([9.3](#93-simulate-and-series)), data files ([9.4](#94-data-files-that-do-not-read)),
refusals before a fit ([9.5](#95-the-fit-will-not-start)), a fit that stops, does not
converge or does not move ([9.6](#96-a-fit-that-stops-does-not-converge-or-does-not-move)),
Diagnose ([9.7](#97-diagnose)), files you load into the app
([9.8](#98-session-fityaml-and-mechanism-files)), and the known gaps of the app by
symptom ([9.9](#99-known-gaps-by-symptom)). [9.10](#910-reporting-a-problem) says what
to send when none of this helps.

## 9.1 Starting the app

- **`Could not reach GitHub to check for updates; starting this copy.`** (macOS
  launcher). Offline, or GitHub refused the check. The app starts anyway; nothing to do.
- **`This copy of echem-lab is <n> commit(s) behind <upstream>.`** (`<upstream>` is
  usually `origin/main`.) Your copy is older than the repository. Close the window and
  run the `git pull --ff-only` command it prints, or press Enter to use the version you
  have. If your copy has local changes or commits, the message says instead to commit
  or stash them and pull by hand ([1.2](01_getting_started.md#12-first-start)).
- **The browser did not open, or you closed the tab.** The server is still running: open
  the address the terminal window shows (by default `http://localhost:8501`). To stop the
  app, close the terminal window or press Ctrl+C in it.

## 9.2 The tabs say the model is not ready

While a model is incomplete or refused, Simulate and Series say so instead of computing.
Fit data keeps steps 1 and 2 (data and diagnostics) and says at the top, and in step 3's
status, **`Complete the model to fit: <reason>`**, where the reason is the first item the
form or the text lists ([5.2](05_fit_data.md#52-the-five-steps)).

- **`Complete the mechanism to simulate: the builder above says what is
  missing.`** The mechanism builder lists what is still empty (*Still to fill in*) or
  wrong (*To fix*), each item named by its place, for example `D.A` or `ET1.E0`. Fill
  those in; [4.3](04_mechanism_files.md#43-what-the-app-reports) explains every item.
- **`Reaction network (a warning; the run is not stopped). <steps>: illegal loop
  (Bieniasz 1996a §3.1): …`** above *Mechanism complete*. Not a refusal: the model runs.
  A loop whose one-way steps all run the same way breaks detailed balance (Bieniasz,
  1996a, §3.1). If the one-way step is a kinetic approximation you meant, ignore the
  warning; otherwise give that step a k_b. The same box reports a network without a
  conservation law, a duplicated step, a bulk that is not stationary (judged on the bulk
  the run starts from) and loops the check could not finish
  ([3.2](03_simulate.md#reaction-network-warnings)). The quick form shows them under its
  fields, and the manifest keeps them under `network_warnings`.
- **`Complete the mixed model to simulate: the form above says what is
  missing.`** The same for a mixed model: the form above the tabs lists what to fill in.
- **`Mixed model not supported: <reason>`.** The mixed form is complete but asks for
  something the mixed solver does not build, for example `mixed reversible and finite-ks
  couples are not supported` or, for a solution side that depends on pH,
  `pH-dependent solution mechanisms are not built into mixed models`. Change what the
  reason names ([3.4](03_simulate.md#34-mixed-surfacesolution-models); the pH case is a
  known gap, [2.5](02_conventions.md#25-ph-and-ph_ref)).
- **`Surface model not supported: <reason>`**, followed by *Nothing to simulate: change
  the surface layer in the sidebar (see the message above).* The Surface layer
  form offers some combinations that the surface module refuses, for example `Marcus
  kinetics is not combined with Frumkin interactions`. Change the kinetics or the layer
  type ([3.3](03_simulate.md#33-surface-confined-models)).
- **`<file>: <reason>` under the builder's uploader.** The mechanism file was refused as
  a whole, for example `unknown ElectronTransfer keys: ['E0_V']` (a misspelt field).
  [4.3](04_mechanism_files.md#43-what-the-app-reports) lists the messages and their
  fixes. A file that lacks a `name`, an `ox`, a `red` or a step's `kind` stops with a
  Python error instead of a message: a known gap, so always give those fields.

## 9.3 Simulate and Series

- **`native solver failed: <message>`.** The time integrator gave up. Look for an input
  far outside its usual range (a very large rate constant, a typo in a unit); try the
  *Strict* preset. If it persists, report it ([9.10](#910-reporting-a-problem)).
- **`A CPE current behind R_u > 0 is not simulated yet (it would also drop across R_u):
  set R_u to 0 to add it.`** Simulate's CPE current runs at R_u = 0 only
  ([3.6](03_simulate.md#capacitance-in-simulate-c_dl-or-cpe)).
- **`Not converged at this preset: pick a stricter one under Numerics in the sidebar and
  check again.`** (*Check convergence*). A finer run moves something you would report by
  more than 0.1 mV or 0.1 %. If the preset is not already *Strict*, choose it under
  **Numerics → Accuracy** and check again. If *Strict* itself is not converged, report
  the check's table with the result
  ([3.7](03_simulate.md#37-numerics-presets-and-the-convergence-check)).
- **`Edge effect: a real disc of radius <r> mm gives <x>% more current than this planar
  1D model (<parameter>; <source>). Currents, and D or k⁰ read from them, carry this
  bias; …`** as a warning. The planar model underestimates the current of a small disc at
  slow time scales, and D or k⁰ read from those currents carry the bias. A larger radius
  or a shorter time scale (faster sweep, shorter step) shrinks it
  ([3.6](03_simulate.md#edge-effect)).
- **`No closed-form limit for this geometry and technique.`** with a builder mechanism.
  Builder mechanisms get no closed-form check even when they are a single reversible
  couple, whatever the geometry: use the quick form (E) for the check (a known gap,
  [3.8](03_simulate.md#38-known-gaps)).
- **`The inputs changed since this series ran: what is shown and exported below is the
  earlier run, with its own inputs. Press Run series to update it.`** (Series). Press
  **Run series** ([6.1](06_series.md#61-running-a-series)).

## 9.4 Data files that do not read

These come from step 1 of *Fit data* ([5.1](05_fit_data.md#51-files-the-tab-reads)). Each
names its file.

**The upload is skipped** (the other uploads go on):

- **`<file>: no block of numeric columns found in the file`.** The reader found no run
  of numeric rows of equal width. Export the data as text columns (tab, semicolon, comma
  or space separated); a binary instrument file other than `.pssession` or `.exp` cannot be read.
- **`<file>: not a PSTrace session (JSON unreadable: <reason>)`**, **`<file>: not a
  PSTrace session (no measurements)`** or **`<file>: the session holds no data`.** The
  `.pssession` file is damaged, or was saved before any measurement ran. Export the curve
  from PSTrace again.
- **`<file>: not a DropView file (<reason>)`** or **`<file>: the DropView file holds no
  electrochemical curve (spectra only?)`.** The `.exp` file is damaged or was not written
  by DropView SPELEC, or it holds only spectra, which echem-lab does not fit. Save the
  experiment again from DropView, or export its curve as text.
- **`<file>: <measurement>, scan <k>: arrays of different lengths [<n>, <m>]`.** One scan
  of a PalmSens session holds potential, current and charge arrays of different lengths,
  in a layout the reader does not recognise. The one layout it does accept is PSTrace
  5.7's charge array with a leading 0 (one point longer than the others; see *PalmSens
  sessions* in [chapter 5](05_fit_data.md)). The reader refuses any other mismatch
  instead of guessing. Export the curve from PSTrace as text and load that, and report
  the PSTrace version so the layout can be added.
- **`Not a CV measurement, left out: <curve> (<technique>)`** (or *Not a CA
  measurement*). A curve of another technique, such as an OCP, is left out on purpose.
  With CV or LSV in the sidebar, CV and LSV curves are both kept; with CA, only CA.

**Errors that stop everything** until you fix or remove the file. You choose the columns
on the first file and the app applies that choice to the others by position, so a file
exported in another format breaks it:

- **`<file>: has <n> columns; the <role> is column <k> ('<name>' in <first file>).`**
- **`<file>: column <k> is '<name>' here (a <quantity>), '<name>' in <first file>.`**
- **`<file>: its current column '<name>' is in <unit>, <first file>'s in <unit>; one unit
  (<unit>) reads every file.`**

Upload files from one export format together, or fit them separately.

**Left out of the fit** (the other files go on): `column '<name>' has <n> values that are
not numbers`, `has <n> points; a fit needs at least 10` (3 for CA), `its time column
'<name>' runs backwards: is it the time?` and `its potential column '<name>' does not
move: is it the potential?`. The last two usually mean that the wrong column is mapped:
open *Columns* and check the choice.

**Warnings** that valid data can also trigger:

- **`The unit of '<column>' is not in its name: check that <unit> is right.`** Choose the
  current unit by hand under the column choice. A wrong unit rescales every current
  ([2.1](02_conventions.md#21-units)).
- **`<file>: largest |I| = <x> A, an unusual magnitude (outside 1e-12–1 A): check that
  the current unit (<unit>) is right.`** and **`Largest |I| ranges from <x> A (<file>) to <y> A
  (<file>): are all these files in the same unit?`** Most often a wrong current unit.
- **`The i–E loop of <file> runs the way cathodic-positive currents do. …`** The app
  never flips the sign of your data. If the instrument writes cathodic currents
  positive, change the sign in the export
  ([2.3](02_conventions.md#23-current-sign)).
- **`sidebar (check!)`** in the *from* column of the waveform table. No scan rate was
  found in the header, the time column or the file name, so the sidebar's value stands
  in. Type the right one in the table ([5.3](05_fit_data.md#the-waveform-table)).

**Blanks** ([5.3](05_fit_data.md#blank-cvs-optional)):

- **`blank <file>: no scan rate in its name or header, not used`.** Put the scan rate in
  the blank's file name (`blank_50mVs.txt`).
- **`<file> − blank <blank>: blank has <n> sweep(s) and the data <m>: record it with the
  same programme. Remove that blank, or the file, to fit.`**, or a message that the
  blank covers a narrower range than the data (`sweep <k>: the blank covers <a> to <b> V,
  the data <c> to <d> V`). The blank must be recorded with the same potential programme
  as the data.

**After loading a session**: **`<file>: not the data file the session was saved with
(SHA-256 <hash>…, <n> bytes; saved: <hash>…, <n> bytes). Its edits in the waveform table are not applied: check that it is the right
file.`** The file you attached has the right name but other bytes (another export, or
an edited file). Attach the original, or check the waveform table by hand
([7.4](07_traceability.md#74-the-session-file)).

## 9.5 The fit will not start

For CV and LSV, steps 3 and 4 disable **Fit** and say why
([5.6](05_fit_data.md#56-step-4-fit)), except the background-versus-C_dl refusal and the
CPE's cut-cycle refusal, which come after you press **Fit**. The last two entries are CA,
where the message comes after **Fit Cottrell**:

- **`starting value of '<name>' (<x>) is outside its limits [<lo>, <hi>]: move the
  start or the limits`.** The fit starts from the sidebar's value, which must lie inside
  the search range you typed. Ranges are refused, never clamped.
- **`limits for '<name>' must lie inside the model's range [<a>, <b>]`.** The model's
  own range is the widest allowed.
- **`E.area_mm2 and S.c_mM enter the current only as A·C (area × concentration): fit one
  of them and hold the other at a measured value`** (and the surface version with
  `S.Gamma`, A·Γ). The data cannot separate the two: fit one of them.
- **`Background: a background cannot be fitted behind R_u > 0 (it would also drop across
  R_u): subtract a blank, or keep the background out with fit windows.`** Do one of the
  two ([5.5](05_fit_data.md#background-baseline-optional)).
- **`a CPE behind R_u cannot fit one cycle cut from a multi-cycle file: its memory of the
  earlier cycles is not simulated through R_u. Fit all cycles together, or the CPE with
  R_u = 0`**, after **Fit**. Behind R_u the CPE runs as its R–C ladder, which starts from
  rest at the cut. Choose *All cycles, one fit* in step 1, or set R_u to 0
  ([5.5](05_fit_data.md#capacitance-c_dl-or-cpe)).
- **`Capacitance: a CPE is fitted through its Q: keep 'CPE Q per file (µF s^(α−1))' in
  the parameters to fit, or choose C_dl in step 3.`** The CPE's Q is the C_dl entry of
  *Parameters to fit*: put it back.
- **`What to fit: <reason>.`** A segment or fit window that cannot be used, for example
  `windows: segment 1 needs E_low < E_high, finite, in V`
  ([5.5](05_fit_data.md#segments-and-fit-windows)).
- **`<file>: fewer than 10 points to fit (<segments and windows>)`.** The segments and
  windows chosen leave too few points of that file (not the same as a file with fewer
  than 10 points in all, [9.4](#94-data-files-that-do-not-read)). Widen the windows or
  fit more segments.
- **`<file>: the background (<background>) cannot be told apart from C_dl on the points
  fitted. …`** A constant faradaic background and C_dl are the same on one sweep
  direction. Fit both directions (or give windows on both), leave C_dl out, or lower the
  degree ([5.5](05_fit_data.md#background-baseline-optional)).
- **`Cottrell analysis assumes a planar electrode`** (CA). The Cottrell fit is planar
  only ([5.8](05_fit_data.md#58-chronoamperometry-cottrell)).
- **CA with a builder mechanism**: **Fit Cottrell** stops with a Python error
  (`'MechanismSpec' object has no attribute 'starts_reduced'`). A known gap: use the
  quick form E for a Cottrell fit ([5.10](05_fit_data.md#510-known-gaps)).

## 9.6 A fit that stops, does not converge or does not move

- **`Fit stopped: time limit of <t> s reached after <n> rounds.`** The fit ran out of
  time; the table below it is the best point reached, not a converged fit, and it has no
  downloads. Type those values in the sidebar and fit again, raise **Time limit (s)**, or
  fit fewer parameters or files ([5.6](05_fit_data.md#56-step-4-fit)).
- **`The last fit (<model>; <files>) was stopped after <n> rounds: Stop fit, the page's
  Stop, or a change on the page interrupts it.`** Changing anything on the page while a
  fit runs stops it. Leave the page alone until the fit ends.
- **`· the fit did not converge`** in step 5's status, with the optimiser's message as a
  warning. The fit used up **Max. iterations** before it settled. The results are shown
  with ±1σ and downloads, but no minimum has been established. Type the fitted values in
  the sidebar and fit again, or raise *Max. iterations*.
- **`Inputs changed since the last fit: press Fit to refit.`** The result belongs to
  earlier inputs and is hidden; press **Fit**.

**The fitted value equals the start, or σ is missing.** Read the warnings under the
results ([5.7](05_fit_data.md#57-step-5-results)):

- **`<parameter> does not change the simulated curves: not determined`.** Nothing in the
  fitted points depends on that parameter, for example k⁰ when every scan is reversible
  at these scan rates, or k_chem when the chemical step is too slow to show. Hold it
  fixed, or add data in which it matters (faster scans for k⁰).
- **`<parameter> stopped at its <lower|upper> bound: its value is a limit, not an
  estimate, and no σ is given`.** Most often the start is far off, the model is not the
  right one, or the data are in a wrong unit, sign or reference. Check
  [9.4](#94-data-files-that-do-not-read), start closer (the ΔE_p quick estimate of
  [5.4](05_fit_data.md#54-step-2-diagnose) gives k⁰), or widen the search range if
  the bound was one you typed.
- **`the data do not determine the combination <combination> …: fix one of these
  parameters or add data that separate them`** and **`<a> and <b> are correlated (r =
  <r>): their σ are large because the data trade one against the other`.** The data
  constrain only a combination. Hold one parameter at a measured value, or add files
  that separate them (other scan rates, other concentrations).

**The fit converges but the curve does not match.** Before changing the model, check in
this order: the current unit and sign ([9.4](#94-data-files-that-do-not-read)); the scan
rates and vertices in the waveform table; R_u (an unset R_u stretches ΔE_p, which the fit
then reads as slow kinetics); the fitted segments and windows (a region the model does
not describe, such as a second wave or solvent breakdown, pulls the fit); C_dl, which is
in the fit unless you remove it ([5.6](05_fit_data.md#56-step-4-fit)). Only the first
cycle of a file is fitted.

## 9.7 Diagnose

From step 2 of *Fit data* ([5.4](05_fit_data.md#54-step-2-diagnose)):

- **`No file gave both peaks: nothing to estimate.`** The ΔE_p quick estimate needs a
  forward and a reverse peak in at least one file; its table gives each file's status.
  It does not use the peak settings below it: check that both peaks are inside the
  scanned window and that the file has at least 20 points.
- **`Suspect baseline (see the status column: …): <curves>. Check the curve and change
  that sweep's baseline.`** A peak sits next to a baseline window, a point or the range
  edge, its charge has the wrong sign, its tail goes negative, or it moves with the
  analysis range. Set the baseline window or analysis range by hand
  ([5.4](05_fit_data.md#peak-settings)).
- **`Ambiguous pairing: <curves> (see the pairing column). Give each wave its own range,
  or change the number of waves.`**
- **`Nicholson's ratio outside its conditions: <curves> (see the Nicholson column: …).`**
  The background was not removed (only a subtracted blank counts), the switching potential
  is too close to the peak, or the reverse peak is still on the forward side of zero.
- **`The two baseline potentials must differ: automatic used.`** The two-point baseline
  needs two different potentials.

## 9.8 Session, fit.yaml and mechanism files

What *Load a session* in the sidebar's **Session** box reports
([7.4](07_traceability.md#74-the-session-file)):

- **`not an echem-lab session, fit.yaml or model file`.** The file is YAML but not one of
  the app's own files.
- **`this session file is version <n>; this echem-lab reads up to <m>: update echem-lab
  to load it`.** The session was saved by a newer echem-lab: update your copy
  ([1.2](01_getting_started.md#12-first-start)).
- **`From the loaded session, data files still to attach: <files>`.** A session never
  holds data: attach those files again in *Fit data*.
- **`network file: <key> …`** or **`not a readable YAML file: <reason>`.** A reaction-network
  file (alone, or as the `network:` of a fit.yaml or session) with a key of the wrong
  type, for example `species: 1` instead of a list, `pH_ref: null` instead of a number, a
  number too large for a float, a species name YAML reads as something else (a bare
  `NO` is read as false: write `name: "NO"`), or a setting of the wrong kind
  (**`network: Ru_ohm must be a number (Ω), not []`**, `fast: 1` instead of `true`, notes
  that are not text, a `reference` that refers to itself). Any of the app's files (fit.yaml,
  session, mechanism, mixed model) that is not valid YAML (a tab, an unclosed bracket)
  gives `not a readable YAML file: <reason>` with the line. The message names the key or
  the line; the file is refused and what was loaded before stays. Fix that key and load
  again. A mechanism's `Ru_ohm: null` still loads, and the builder names it.

For `fit_folder.py`: **`config lists no parameters to fit`** (the session was saved
before any parameter was chosen) and **`this session was saved with an incomplete model:
it holds no fit configuration …`** ([7.4](07_traceability.md#74-the-session-file)).
Also **`<fit.yaml> is not UTF-8 text (byte <n>): save it as UTF-8 and run again`**: the
file was saved in another encoding ("ANSI" in Notepad). UTF-8, with or without a BOM, and
UTF-16 (Windows PowerShell's `>`) are read. And **`<file> cannot be written: it is open in
another program (Excel?) or read-only`**: a file of the `--out` folder is open, usually
`results.csv` in Excel on Windows. Close it, or name another `--out`; nothing was fitted.
On Windows, `fit_folder.py` and `calibrate_folder.py` write their console output as UTF-8,
so a redirected run does not stop on σ, μ or ⁻. In `cmd.exe`, `> log.txt` keeps them as
on macOS. Windows PowerShell re-encodes what it redirects with the console's code page and
garbles them: run `[Console]::OutputEncoding = [Text.Encoding]::UTF8` first, or use
`cmd /c "... > log.txt"`. The results files are UTF-8 either way.

In a mechanism file you write by hand: write numbers as `1.0e-05`, not `1e-5`, which
YAML reads as text ([2.6](02_conventions.md#26-how-numbers-are-shown)); a file with
`pH: 0.0` loads with the builder's pH at 7, so set it back after loading (a known gap,
[2.5](02_conventions.md#25-ph-and-ph_ref)).

## 9.9 Known gaps by symptom

Each chapter ends with what the app does today that may surprise you. By symptom (the
limits that cut across tabs, refused combinations, unverified accuracy and slow runs, are
in [12. Known limitations](12_known_limitations.md)):

| Symptom | Where |
|---|---|
| A CA run at R_u = 0 starts from the bulk, not from a state held at E_rest | [3.8](03_simulate.md#38-known-gaps) |
| The Surface layer form has no n field (one electron) | [3.8](03_simulate.md#38-known-gaps) |
| The mixed Simulate tab has no figure or closed-form check | [3.8](03_simulate.md#38-known-gaps) |
| A mechanism file with `pH: 0.0` loads as pH 7 | [2.5](02_conventions.md#25-ph-and-ph_ref) |
| The mixed builder offers *pH-dependent*, then refuses it | [2.5](02_conventions.md#25-ph-and-ph_ref) |
| A mechanism file without `name`, `ox`, `red` or `kind` gives a Python error | [4.3](04_mechanism_files.md#43-what-the-app-reports) |
| Fit Cottrell with a builder mechanism gives a Python error | [5.10](05_fit_data.md#510-known-gaps) |
| CA fit results vanish at the next click | [5.10](05_fit_data.md#510-known-gaps) |
| A background cannot be fitted behind R_u > 0 | [5.10](05_fit_data.md#510-known-gaps) |
| Only the first cycle of a file is fitted | [5.10](05_fit_data.md#510-known-gaps) |
| No suggested starting values from the diagnostics yet | [5.10](05_fit_data.md#510-known-gaps) |
| The Series table shows currents in plain A | [6.8](06_series.md#68-known-gaps) |
| The mixed model has no Series tab | [6.8](06_series.md#68-known-gaps) |
| The ΔE_p estimates are in no export | [7.6](07_traceability.md#76-known-gaps) |
| A manifest's `display.note` says fitted values are SI | [7.6](07_traceability.md#76-known-gaps) |
| A fit manifest omits the iteration and time limits | [7.6](07_traceability.md#76-known-gaps) |
| A combination is refused by name, or a run is slow or unverified on purpose | [12](12_known_limitations.md) |

## 9.10 Reporting a problem

When a message is not here, or the advice does not help, send the repository owner:

- the version, from the About tab;
- the session file (sidebar → *Session: save or load every input* → **Save session
  (.yaml)**), which holds the model, sidebar and Fit data inputs and the names and hashes
  of your data files (not the Series or ΔE_p settings: describe those), and the data
  files themselves if you can share them;
- the message, copied as it appears, and what you did just before it.

## References

Bieniasz, L. K. (1996a). Automatic derivation of the governing equations that describe a transient electrochemical experiment, given a reaction mechanism of arbitrary complexity. Part 1. Problem parameters and initial conditions. *J. Electroanal. Chem.* 406, 33–43. [doi:10.1016/0022-0728(95)04448-5](https://doi.org/10.1016/0022-0728%2895%2904448-5)
