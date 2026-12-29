# 5. Fit data

The **Fit data** tab fits the model in the sidebar to your measured curves. You can fit
any mechanism you can describe in the sidebar. The limit is the number of parameters: keep
the fitted ones to a minimum, so the results are informative and chemically meaningful.

For CV and LSV it simulates every file with trial values of the parameters you choose and
moves them until all simulated curves match the measured ones at once. The parameters of the
system (k⁰, α, D, E⁰′, a rate constant, Γ…) are shared by every file, and each file gets
its own double-layer capacitance C_dl. For chronoamperometry (CA) it fits the closed-form
Cottrell equation instead (a non-linear fit with a constant background), one D per file.
The model's current follows how each technique is acquired: for CV and LSV the simulated
current is the average over each interval between data points (the charge an integrating
potentiostat records), for CA the current at each time, as the instrument samples it after
the step (averaging from the step would double the first point of a Cottrell transient;
[section 3.5](03_simulate.md#35-techniques)).

The sidebar does three jobs here. It gives the model, the starting value of every
parameter, and the value of every parameter you do not fit. The tab changes the sidebar
only when you press **Use as fit start** in step 2
([Starting values from the diagnostics](#starting-values-from-the-diagnostics)): after a
fit you copy the values back yourself if you want them there.

Sections: what the tab reads ([5.1](#51-files-the-tab-reads)), the five steps
([5.2](#52-the-five-steps)), step 1 Data ([5.3](#53-step-1-data)), step 2 Diagnose
([5.4](#54-step-2-diagnose)), step 3 What to fit ([5.5](#55-step-3-what-to-fit)), step 4
Fit ([5.6](#56-step-4-fit)), step 5 Results ([5.7](#57-step-5-results)), chronoamperometry
([5.8](#58-chronoamperometry-cottrell)), a worked example on the synthetic series
([5.9](#59-walk-through-the-synthetic-scan-rate-series)) and known gaps
([5.10](#510-known-gaps)).

## 5.1 Files the tab reads

The uploader takes `.txt`, `.csv`, `.dat`, PalmSens `.pssession` and DropView SPELEC
`.exp` files, one or several at a time.

**Text exports** (CHI, EC-Lab, NOVA, Ivium, a spreadsheet saved as CSV…). The reader does
not need to know the instrument. It looks for the block of numeric columns, separated by
tabs, semicolons, commas or spaces, with a dot or a comma as the decimal mark (a comma
decimal only when the separator is not itself a comma). For each separator it takes the
first run of numeric rows of equal width, and keeps the separator whose run is longest.
Everything above that block (date, method, notes) is skipped, and reading stops at the first
row that is not numeric. A header with a short numeric block of its own (two numbers per
line, say) can therefore be read instead of the data: check the first rows in *Columns*. The
line just above the block, when it has as many fields and is not numeric, gives the column
names; otherwise they are `col1`, `col2`… The file may be UTF-8 (with or without a BOM),
UTF-16 with a BOM, or Windows-1252, so a `µ` written by Windows software is kept. If no
numeric block is found that upload is skipped with an error, and the other uploads go on:

```text
<file>: no block of numeric columns found in the file
```

**PalmSens sessions** (`.pssession`, PSTrace 5.7 and 5.9 to 5.12). A session can hold several
measurements, and a multi-scan CV holds one curve per scan. Each becomes its own curve
named `<file> › <measurement> · scan k` (`· scan k` only for a CV with several scans,
`(stopped)` added to a scan stopped early). The table holds `Time (s)`, `Potential (V)`,
`Current (A)` and, when recorded, `Charge (C)`, already in SI. With CV or LSV in the
sidebar, the session's CV and LSV curves are both kept (each is fitted as the sidebar's
technique); with CA, only CA curves. The others are left out with a note, for example
`Not a CV measurement, left out: … (OCP)`. The instrument's method values travel with the
curve into the manifest ([chapter 7](07_traceability.md)).

*Tested PSTrace versions.* The reader was built on sessions written by PSTrace
5.9, 5.10 and 5.12 (CV, CA, OCP) and checked on 16 CV and LSV sessions written by PSTrace
5.7.2001 (EIS sessions read too, but only as titled curves: echem-lab does not fit EIS).
PSTrace 5.7 stores one more charge point per scan than potential and current points: a
leading 0, the charge before the first sample. The reader drops that point, so each row's
`Charge (C)` is the charge passed up to and including that row's sample; potential,
current and time are untouched. echem-lab does not use a CV's charge, so nothing you fit
changes. This applies to CV and LSV measurements only. Any other mismatch between a scan's
potential, current and charge is refused with `arrays of different lengths` (see
[chapter 9](09_troubleshooting.md)); the time array keeps its own rule (a longer one marks
a stopped scan, a shorter one is refused with `<n> points but <m> times`). From a script,
`echemlab.palmsens.read_session(Path("cv.pssession").read_bytes())` returns the same
curves the app shows: for a 5-scan 5.7 CV, five curves whose `Charge (C)` column has as
many rows as `Potential (V)`.

PalmSens samples the current at the end of each potential step, while echem-lab reads a CV
as a ramp with bin averages. A session or fit.yaml whose data are `.pssession` files is
marked `end_of_step_sampling: true` in its waveform's `acquisition` block, and loading it
says so. Its curves and fitted values are unchanged. A refit on the staircase model may
move them; that refit comes with the staircase technique and is never automatic. A fit made
from a PSTrace CSV export cannot be marked, because only `.pssession` files record their
instrument.

**DropView SPELEC files** (`.exp`, Metrohm DropSens DropView SPELEC 3.2.2 and 3.69). A
`.exp` is read like a PalmSens session: each measurement and scan becomes its own curve,
named `<file> › <measurement> · scan k` (`(stopped)` added to a scan stopped early), the
sidebar's technique decides which curves are kept, and the instrument's method values
travel with the curve into the manifest. The table holds `Time (s)`, `Potential (V)` and
`Current (A)` in SI. AD (amperometric detection, one potential held) is read as CA, with
the method's potential as its potential column; MAD is read as stored. The file does not
name the current's unit, and neither does DropView's own CSV export: echem-lab reads it as
µA, which a chronoamperogram of 2 mM ferro/ferricyanide on a 4 mm screen-printed disc
confirms against Cottrell (the other prefixes would be a factor of 1000 off). A file that
holds only spectra is refused by name (`the DropView file holds no electrochemical curve
(spectra only?)`); echem-lab does not fit spectra.

Two differences from a session. First, a DropView curve is fitted as a ramp by default and
is not marked `end_of_step_sampling`: how SPELEC samples within a potential step has not
been measured, so pick the staircase technique yourself if you know it samples at the end
of each step. Second, at its fastest sampling (2 ms, for example 1 V/s with 2 mV steps)
DropView skips or repeats potential steps while its time column stays uniform. Such a curve
is kept, and a CV is fitted on its potential with the time rebuilt from the method's scan
rate, as for a session.

*Tested DropView versions.* The reader was built on 804 real files written by DropView
SPELEC 3.2.2 and 3.69 (CV, LSV, AD, MAD and OCP; 310 of them spectra only), not on
documentation, and reads all of them. From a script,
`echemlab.spelec.read_exp(Path("cv.exp").read_bytes())` returns the same curves the app
shows; `echemlab.spelec.read_spectra` reads the spectra, which the app does not use.

**Columns.** You choose the columns on the first file, and the choice applies by position
to all the others, since a series from one instrument shares its export format. The *Columns*
expander (open when there is one file) shows the first rows. The defaults are found by
name: `Potential/V`, `E (V)`, `WE(1).Potential (V)` or `Ewe/V` for the potential;
`Current/µA`, `I (mA)` or `WE(1).Current (A)` for the current; `Time (s)` for the time.
For CV and LSV the time column is optional: without it, time is rebuilt from the
potential and the scan rate. For a PalmSens session it starts off on purpose: PSTrace 5.9
writes nominal times, 7.5 % fast on a PalmSens3, so the time is rebuilt from the method's
scan rate. For CA the time column is required.

**Current unit.** Below the expander, kept visible, is *Current unit of '<column>'*: A,
mA, µA or nA, detected from the column name. Units, the current sign and what the app
says when the unit is not in the name are in [chapter 2](02_conventions.md#21-units).

**Checks before anything is fitted.** Every file is read with the first file's mapping.
There are three kinds of message, and each names its file:

- *Errors* stop everything until you fix or remove the file: a mapped column that does
  not exist, a column whose header names another quantity (or a charge) than the first
  file's column at that position, or a current header in another unit than the first
  file's. The tab then says `Fix or remove the files named above: nothing is fitted until every file reads
  with the same mapping.`
- *Left out of the fit*: the mapping reads the file but it cannot be fitted. Values that
  are not numbers, fewer than 10 points (3 for CA), a time running backwards, or a
  potential that does not move. The other files go on.
- *Warnings* are checks valid data can fail. A largest |I| outside 1 pA–1 A (most often a
  wrong unit), peak currents that differ by more than 10⁴ between files, and an i–E loop
  that runs the cathodic-positive way ([section 2.3](02_conventions.md#23-current-sign)).

Two uploads with the same name are both kept; the second becomes `<name> (2)`.

## 5.2 The five steps

For CV and LSV the tab has five numbered steps, each with a mark and a one-line status:

| Step | What it holds | Needed? |
|---|---|---|
| 1 · Data | upload, columns and unit, the waveform table, optional blanks, the working plot | yes |
| 2 · Diagnose (optional) | ΔE_p quick estimate, peaks of the measured data, peak diagnostics | no |
| 3 · What to fit | segments, a fit window per segment, an optional background | defaults fit everything |
| 4 · Fit | parameters to fit, search ranges, limits, the Fit button, fit.yaml export | yes |
| 5 · Results | fit plot, residuals, tables, correlation, downloads | after a fit |

Marks: ✓ done or ready, ○ to do, – optional, ✗ blocked (the status says why), ⚠ stale
(results from earlier inputs). No step is a gate: all five are on the page, and you can
return to any of them.

**Without a complete model.** Steps 1 and 2 need no model: while the mechanism is still
incomplete, or a surface combination is refused, you can still upload files, subtract
blanks, look at the working plot and read the peak table and its diagnostics. A notice at
the top of the tab, and step 3's status, say what the fit waits for (`Complete the model
to fit: <reason>`); steps 3 to 5 stay blocked (✗) until the model is complete. The
diagnostics that read the model keep their own conditions: the ΔE_p quick estimate needs
it (n, α, the kind of model), the pH trends need a pH-dependent model, and the suggested
start values show only the median E₁/₂ until a model can take them (*Use as fit start*
is then enabled). The fit results of an earlier model are not shown as current: they
come back only when the model and the inputs are the same again. For chronoamperometry,
step 2 (the Cottrell fit) waits for the model the same way.

With no file uploaded, step 1 offers **Load the synthetic scan-rate series** (CV only).
[Section 5.9](#59-walk-through-the-synthetic-scan-rate-series) walks through it.

## 5.3 Step 1: Data

### The waveform table

*Waveform per file — detected automatically, edit if wrong.* One row per curve, sorted by
scan rate:

| Column | What it is |
|---|---|
| use | tick off a file to leave it out of everything below, without removing the upload |
| file | the curve's name (read-only) |
| scan rate (V/s) | detected; edit it if wrong |
| from | where the scan rate came from: `file header` (`Scan Rate (V/s) = 0.1`, `Scan rate: 50 mV/s`), `time column`, `file name` (`cv_50mVs.txt`, `100 mV-s`), `instrument method` (PalmSens), or `sidebar (check!)` when nothing was found |
| E_start (V), E_vertex (V) | the first potential and the first vertex of the recorded scan |
| E_vertex2 (V) | CV only: the second vertex of a three-segment CV (start between the vertices), empty for a two-segment scan |
| pH | only for a pH-dependent mechanism or a surface square scheme: from the file name, or the sidebar's ([section 2.5](02_conventions.md#25-ph-and-ph_ref)) |

**Cycles to fit.** When a ticked CV file holds more than one complete cycle, a
**Cycles to fit** selector appears below the table and *Blank CVs*, with a caption giving
the cycles found in each file. Cycles are counted as `fit_folder.py` counts them
([Multi-cycle files in fit_folder.py](#multi-cycle-files-in-fit_folderpy)): on the
recorded potential, with the first cycle's programme. With single-cycle files the selector
is not shown and nothing changes.

| Choice | What is fitted |
|---|---|
| **Cycle 1** (default) | what this tab has always fitted: each file is simulated with one cycle of the waveform in its row, and the points recorded after it are dropped from the fit (the working plot draws them faded) |
| **Cycle k** | cycle k alone, cut from each file: its time starts at 0 and it is simulated from rest, so the earlier cycles' history is not carried over (a CPE keeps it). A file without cycle k blocks the fit until you untick it or choose another k |
| **All cycles, one fit** | every complete cycle, simulated with as many cycles: the model carries its state from one cycle to the next |
| **Each cycle, one fit per cycle** | one fit per cycle k, with every ticked file's cycle k fitted together (shared parameters, as for one cycle). A file takes part in the cycles it holds. Results are listed per cycle (5.7) |

With *Cycle k* and *Each cycle* the working plot and step 3 show the cut cycle (cycle 1 for
*Each cycle*), so segments are numbered within a cycle; with *All cycles* they number the
whole recording. The fitted curves are named after the cycle(s), `file.txt › cycle 2` or
`file.txt › cycles 1–10`, in the plots, tables and exports, and the manifest records for
each file the mode, the cycles found and the one fitted (`cycles`, as `fit_folder.py`'s
manifests). The exported fit.yaml carries the choice as `cycles: 1`, `k`, `all` or `each`,
so `fit_folder.py` fits the same cycles; a fit.yaml without the key loads as cycle 1 (in
`fit_folder.py` it means `all`). A PalmSens multi-scan CV already arrives as one curve per
scan.

Your edits are kept per file name while the file's bytes stay the same. Adding or
removing another upload does not reset them, and a saved session restores them.

### Blank CVs (optional)

The collapsed *Blank CVs (optional)* expander takes curves of the electrolyte alone, same
electrode and programme. A blank is matched to a data file by scan rate, within 1 %, so it
needs a scan rate in its header, time column or name; a blank without one is not used.
Blanks are read with the data's column mapping and current unit. When two blanks match a
file, the first one wins. Of a PalmSens session uploaded as a blank only the first curve is
used, and its scan rate comes from the time column (if mapped) or the file name, not from
the instrument method. The caption lists the matches (`file ← blank` or `no blank`). The
blank is interpolated onto the data's potential, sweep by sweep, and subtracted before
anything else reads the curve: the working plot, Diagnose and the fit. A blank with another
number of sweeps than its file, or one whose sweep does not cover the file's potential
range, is an error (`<file> − blank <blank>: sweep 1: the blank covers …`), and the fit
stays blocked until you remove that blank or the file.

A blank is the right correction for any background, faradaic or capacitive. Without one,
step 1 is still done, its status says `no blank: handle the background in step 3 if
needed`, and the manifest records `blank: none`.

### The working plot

*Working plot*, drawn as soon as files are read, before any fit, shows every ticked file
overlaid as the fit will see it, blank subtracted where one is matched:

- the segments numbered in recording order on the file chosen in *Segments and baselines
  of* (forward solid, reverse dashed). These are the numbers step 3 uses;
- solid points are fitted; faded ones are left out (segment unticked, outside its window,
  or past the first cycle);
- shaded bands: the fit windows of step 3;
- dashed grey: Diagnose's baselines and windows, *diagnostic only*, never subtracted
  before the fit; black diamonds: Diagnose's peaks;
- orange: the background windows of step 3 and a preview of that background (below).

With *Correct E − i·R_u* on in Diagnose, its baselines and baseline windows live on the
corrected potential: they are not drawn on this recorded-potential plot and are not
offered as targets (the analysis range and wave ranges still are).

Long files are thinned to about 4000 points on screen only; the fit uses every selected
point of the first cycle.

**Filling windows from the plot.** Pick a field in *A drag or two clicks fill*: a
segment's fit window, a Diagnose baseline window or two-point baseline, a wave's
range, the Diagnose analysis range, or a background window. Then drag across the plot, or
click two points (the first click waits for the second, and the note under the plot says
so). The two potentials, rounded to 0.1 mV, go into that field's *From*/*To*. The fields
stay editable, and they are what the fit, the session and the manifest read: a result
never depends on an unrecorded click.

## 5.4 Step 2: Diagnose

Everything in this step reads the curves as step 1 prepared them, and the fit does not
need any of it. For an LSV the step only says that the ΔE_p and peak diagnostics read a
CV.

### Quick estimate: k⁰ (or k_s) from ΔE_p

An expander, *Quick estimate: k⁰ from ΔE_p (no fit)* (*k_s* for a surface layer), offered
when ΔE_p identifies a rate constant: the quick-form E mechanism with Nernstian or
Butler–Volmer kinetics on a planar electrode, or a surface model with one Butler–Volmer
couple and nothing else (no square scheme, film, interactions, E⁰′ dispersion or Marcus
kinetics). It reads each file's first-cycle peaks, with E − i·R_u applied when the sidebar
has R_u, and shows a table with a `status` per file. Files that give both peaks are
estimated with the same working curve and validity limits as the Series tab
([section 6.6](06_series.md#66-k-and-k_s-from-δe_p)). The potential the window is measured
from defaults to the median mid-point of the peaks; enter E_1/2 (or E⁰′) yourself if you
know it, since the mid-point equals E_1/2 only for α = 0.5. Press **Estimate**. If an input
changes afterwards, the tab says `Inputs changed since the last estimate: press Estimate
to update it.` The estimate is in no export.

### Peaks of the measured data

*Peaks of the measured data (no fit needed)* is a table, visible without opening
anything, with one row per curve and wave (and per cycle when *Every cycle* is on).
After a fit, the same measurement also runs on the fitted curves (`source` = `fit`),
so data and model are compared in the same space.

| Column | Meaning |
|---|---|
| source, file, v (V/s) | `data` or `fit`, the curve, its scan rate |
| wave, cycle | the wave in the sweep (1 unless *Waves per sweep* > 1); the cycle (only with several) |
| sweeps | the segments read, numbered as on the working plot |
| Ep, Ip, Ep − Ep/2, tail, Q (fwd and rev) | peak potential, peak current above the chosen baseline, half-peak width, the tail (current 100 mV past the peak, in the sweep direction, over I_p), charge of the sweep |
| ΔEp (mV), E1/2 (V), \|Ip rev / Ip fwd\| | the pair: separation, mid-point (E_p,fwd + E_p,rev)/2, ratio |
| status | `ok`, or what is missing in each sweep, plus any warning |
| pairing | `paired`, or why the forward and reverse peaks do not form a clean pair |

Currents and charges each take one SI prefix for the whole table, in the plot's current
sign ([section 2.3](02_conventions.md#23-current-sign)). Potentials are in V vs the
reference you set in Display ([section 2.4](02_conventions.md#24-reference-electrode)).
The peaks are also drawn on the working plot. **Peak diagnostics (CSV)** saves the
table as `peaks.csv` in SI, IUPAC sign, with every setting that produced each row.

The Series tab reads peaks from zero current with Nicholson's reverse baseline, on
simulated curves ([section 6.3](06_series.md#63-cv-and-lsv-how-the-peaks-are-read)).
Here the peaks are measured above a **baseline you choose**, because a measured curve has
background the model may not have.

### Peak settings

The *Peak settings: baselines, waves per sweep, sweeps read* expander:

- **Baseline**, one per sweep, in the *Forward scan* and *Reverse scan* tabs:

  | Choice | Baseline |
  |---|---|
  | Linear (forward default) | a line fitted in a window before the peak, extrapolated under it |
  | Linear through two windows (reverse default) | a line through a window before and one after the peak, interpolated under it |
  | Constant | the median current in a window before the peak |
  | Polynomial with iterative peak exclusion / Polynomial, modified | pybaselines `imodpoly` / `modpoly`, of the *Polynomial order* chosen |
  | Straight line through the current at two potentials | through the smoothed current at two potentials of the sweep (two clicks on the working plot fill them) |
  | None | zero current |

  The reverse sweep starts on the forward wave's tail, so the line through both sides of
  its peak is the safer default. A window left empty is automatic: 2–15 % of the sweep's
  span from its start, or back from its end for the window after the peak. Two-point
  potentials left empty sit at the middles of those windows. A point outside the sweep is
  an error.
- **Sweeps read**: *automatic (first cycle)* reads the first cycle's forward and reverse
  sweeps (segments 1-2, or 2-3 when the first leg is the shorter one). Choose *segments k
  and k+1* when the potential alone cannot tell. In 0 → −0.5 → 0.5 → 0 V with the wave at
  0.25 V, automatic reads 1-2, but the wave is on 2-3.
- **Waves per sweep** (1 to 4): with more than one, a tab per wave, each with its own
  *Potential range of this wave* and its own baselines. The forward and reverse peaks
  found in one range are that wave's pair (its ΔE_p, E₁/₂ and ratio). Ranges left empty
  are placed around the forward sweep's most prominent peaks.
- **Smoothing (mV)** (default 4), **Polynomial order** (for the two polynomial
  baselines), **Correct E − i·R_u** (on when the sidebar has R_u > 0), and **n
  (reference)**, the n of the ideal lines in the diagnostics.
- **Analysis range**: only the points of each sweep inside it are measured, after the
  sweeps are found on the whole CV. Use it to keep a second wave near the vertex, or O₂
  reduction, out of the baseline and the charge.
- **Every cycle (multi-cycle files)**: reads each cycle's pair of segments, two segments
  after the previous one, with the same settings (see *Cycle to cycle* below).
- **Also Nicholson's reverse-peak ratio (zero-current axis)**, in the reverse tab, with
  one wave only (see below).

**Suspect baselines.** A sweep is flagged when its peak sits within 20 mV of a baseline
window, a two-point potential or the range edge, when its charge has the wrong sign or
its tail is negative (the baseline lies above the wave), or when its peak moves as the
analysis range is widened by 20 mV (I_p by more than 10 % or E_p by more than 5 mV). The
warning above the table names the curves, and the status column says which check failed.
Passing these checks does not prove a baseline right; failing one marks the measurement
as suspect. E_p and ΔE_p usually depend on the baseline much less than I_p, the width,
the tail and Q do (a steep baseline slope can still move a peak). A blank measured
without the redox species is the decisive baseline.

**Pairing.** `missing partner: no reverse peak` (or forward); `ambiguous: another peak in
the forward sweep's range` (a second extreme at least a quarter as prominent as the
measured peak); `range overlaps wave k`; `same forward peak as wave k`. The warning
`Ambiguous pairing: …` asks you to give each wave its own range or change the number of
waves. Pairing never changes a number or a status.

**Cycle to cycle.** With *Every cycle* on and several cycles found, the table adds
`Q fwd / previous cycle`, `Q fwd / first cycle`, `Ip fwd / previous cycle` and `Ep fwd
shift from previous (mV)`. A second table, **Cycle to cycle**, fits ln Q against the
cycle number per file and wave and gives the charge kept per cycle, from cycle 2 (with
±1σ and the loss per cycle) and from cycle 1. Each estimate needs at least 3 cycles
with a peak from its starting cycle on (so at least 4 cycles for the one from cycle 2);
with fewer the note says so, and with exactly 3 the ±1σ is NaN. The first cycle is flagged
`first cycle, often anomalous (Shaw 1996)`, not dropped. **Cycle to cycle (CSV)** saves it
as `peak_cycles.csv`.

**Nicholson's ratio.** For a diffusion CV (E, or EC with kτ 0.05–1.25) whose reverse
sweep has no clean stretch for a baseline, Nicholson's eq. 1 (Anal. Chem. 38 (1966)
1406), as in [section 6.3](06_series.md#63-cv-and-lsv-how-the-peaks-are-read), reads
every current from the zero-current axis. The table adds `|Ip rev / Ip fwd|, Nicholson`,
`Ip rev, Nicholson` (the ratio times the zero-axis forward peak) and a `Nicholson` column
with a status and any warning. The zero axis is right only once the background is gone,
and the app counts the background as removed only when a blank was subtracted in step 1.
Without a blank the value is still computed, with the warning `background not removed`.
Two more warnings: a switching potential less than 60/n mV past the forward peak, and a
reverse peak still on the forward side of zero (outside the published prescription). No
baseline is drawn for it. The app does not check kτ.

### Setting peak baselines, reverse sweep first

A walk-through of the baselines above, for the sweep where they are hardest.

**What they are for.** The Diagnose baselines only measure peaks: I_p, the width, the
tail and Q depend on them strongly, E_p and ΔE_p much less. They are never subtracted
before a fit, and *Use Diagnose window* copies the window, not the line
([section 5.5](#segments-and-fit-windows)). The decisive baseline is a blank measured
without the redox species (step 1, [Blank CVs](#blank-cvs-optional)).

**Why the reverse sweep is hard.** It starts on the forward wave's tail, still decaying,
so a line fitted before the reverse peak and extrapolated under it misses. Hence the
defaults: the forward sweep *Linear, fitted in a window before the peak*, the reverse
sweep *Linear through two windows, before and after the peak*, interpolated between them.

**Step by step, for the reverse sweep:**

1. In step 1 load the files (and a blank if you have one) and look at the working plot:
   segments numbered, forward solid, reverse dashed.
2. In step 2 open *Peak settings: baselines, waves per sweep, sweeps read* and its
   *Reverse scan* tab.
3. Choose the baseline. *Linear through two windows, before and after the peak* is the
   usual one. *Straight line through the current at two potentials* when you would rather
   pick two points: choose *Diagnose: reverse two-point baseline* in *A drag or two clicks
   fill* and click twice on the curve. *Polynomial with iterative peak exclusion
   (pybaselines imodpoly)* for a curved background, with *Polynomial order* 2 or 3. *None*
   only when a blank has been subtracted.
4. Set *Window before the peak* and *Window after the peak*: typed, or dragged on the plot
   with *Diagnose: reverse baseline window (before the peak)* (or *(after the peak)*) in
   *A drag or two clicks fill*. Left empty they are automatic (2–15 % of the sweep's span
   from its start, or back from its end). "Before" is in the reverse sweep's own
   direction: far from the peak, but not against the vertex while the current there still
   falls fast. "After" is past the peak, where the curve flattens. Keep both more than
   20 mV from the peak, or the sweep is flagged. With *Correct E − i·R_u* on, the plot
   does not offer the baseline fields (they are on the corrected potential): type them.
5. If a second wave near the vertex, or O₂ reduction, gets into the windows or the charge,
   tick *Analysis range (leave out processes at the edges)* and set it.
6. Check the result in *Peak diagnostics* → *Curve to inspect*: the baseline should run
   under the wave (in the plot's current sign) and touch the curve in both windows. A
   flagged baseline is drawn dashed in orange.

**Signs of a bad baseline**, which the app flags (see *Suspect baselines* above): a peak
within 20 mV of a window, a two-point potential or the range edge; a charge of the wrong
sign or a negative tail (more than three times the sweep's noise below zero), meaning the
line lies above the wave, the typical failure on the reverse sweep; a peak that moves when
the analysis range is widened by 20 mV (I_p by more than 10 % or E_p by more than 5 mV).
Passing the checks does not prove the line right.

**When the reverse sweep leaves no room for a baseline** (a ferrocene CV that turns only
some 170 mV past the cathodic peak, say), two ways out:

- tick *Also Nicholson's reverse-peak ratio (zero-current axis)* in the *Reverse scan*
  tab (one wave only), which reads the ratio from the zero-current axis. It needs the
  background removed (a blank in step 1), a switching potential at least 60/n mV past the
  forward peak, and a diffusion CV (E, or EC with kτ 0.05–1.25; the app does not check
  kτ). See *Nicholson's ratio* above.
- keep E_p and ΔE_p, and do not use the reverse I_p or Q.

**Does the conclusion depend on the baseline?** Open *Compare baselines: which conclusions
hold under all of them?*, choose several forward × reverse pairs and turn on *Run the
comparison*. A conclusion that depends on the baseline is not established.

**Not the same as step 3's background.** The Diagnose baselines measure peaks and are
never subtracted. Step 3's *Background baseline (optional)* is fitted together with the
model (B(E) + ΔC(E)·dE/dt, without counting C_dl twice), in windows where only
background is expected (the modelled wave contributes little there), and is refused
behind R_u > 0 ([Background baseline](#background-baseline-optional)). A reverse window
near the vertex of a diffusion CV almost always trips its warning, because the forward tail
is there; that is intended.

### Peak diagnostics: surface-confined or diffusion-controlled?

A second expander holds the detail:

- **Curve to inspect** (and **Wave**): one curve with its smoothed current, each sweep's
  baseline and the peaks, and the warnings of each sweep.
- Six diagnostics against the scan rate, for data and fit, with the ideal reversible
  layer (dashed) and Nernstian planar diffusion (dotted) in grey: |I_p fwd| (a layer goes
  as v, diffusion as v^½), |Q fwd| (a layer constant, diffusion as v^-½), E_p forward and
  reverse, ΔE_p, the half-peak width E_p − E_p/2 and the tail (100 mV past the peak in
  the sweep direction, over I_p).
- **Trends with the scan rate**: slopes over the files with a measured peak; fewer than 3
  files give NaN; flagged peaks are included and counted. **Scan-rate trends (CSV)**
  saves `peak_trends.csv` with the settings.
- **Trends with pH**, when the rows carry a pH (step 1's pH column): slopes of E₁/₂ and of
  E_p forward and reverse against pH, in mV/pH, first cycle only. When the mechanism has
  a single transfer with protons, or is a surface square scheme, a last row gives the
  Nernstian slope −(ln 10·RT/F)·(m/n): −59.16 mV/pH for 1 H⁺ / 1 e⁻ at 298.15 K (for the
  square scheme, only between pKa_ox and pKa_red). If the pH points span several scan
  rates the tab notes that E₁/₂ is the safer slope. **pH trends (CSV)** saves
  `peak_ph_trends.csv`.
- **Compare baselines: which conclusions hold under all of them?** Every file is
  measured again under each forward × reverse pair you choose (a sweep with a warning is
  left out; forward-only quantities count each forward baseline once). The conclusion
  is the verdict they all share (layer, between, diffusion, or beyond either), or that it
  depends on the baseline, that too few baselines gave a value, or `no reference` (the
  diffusion tail has an ideal value only for n = 1 near 298 K). Both ideals are
  reversible, so "beyond diffusion" on ΔE_p or the width means "not ideal" (slow transfer
  or R_u do that too). **Run the comparison** starts it; **Baseline comparison (CSV…)**
  saves `peak_baseline_comparison.csv`, one row per file and pair.

### Starting values from the diagnostics

Step 2 ends with *Suggested fit start values (from the peaks)*, an expander under the peak
table. It turns the peak table into starting values for the fit of step 4, in a table with
the columns `use`, `parameter`, `current start`, `suggested`, `source` and `warning`. The
tab applies nothing on its own: every row with a suggested value starts ticked in `use`;
untick what you do not want and press **Use as fit start**. The values then go into the
sidebar fields (for a builder mechanism, into the builder's values, whose tables restart
from them), and the tab says `Fit start set from the diagnostics: …`. They are starting
values, not results: the fit still decides.

Without a complete model the expander shows only what the peaks give alone: the median
E₁/₂ (no D or pH correction) and a row saying that D, k⁰ or k_s and Γ need the model.
*Use as fit start* stays disabled until the model is complete, and the values then go to
that model's own parameters.

**Which rows count.** Only rows of measured data (not `fit`), of the first cycle and
wave 1, with status `ok`, no baseline warning in either sweep and pairing `paired`. When
a parameter gets no value, `source` says why, file by file: `suspect forward baseline`,
`pairing: …`, `status: …`.

**What each value is read from**, only where the reading is direct:

| Parameter | Models | Read from | Only when |
|---|---|---|---|
| E⁰′ | one transfer: the quick form (E, EC, EC′), a builder with one transfer, a surface layer with one couple | the median E₁/₂; when D_Ox ≠ D_Red (quick form, builder) corrected by −(RT/2nF)·ln(D_Red/D_Ox) with the D the fit will use; with one proton-coupled transfer, each file referred to the mechanism's reference pH at 59.16 mV·(m/n) per pH | always; for EC and EC′ the source says `approximate`; for a Frumkin layer E₁/₂ is the centre E_c, so the row subtracts ((μ − β) + (λ − γ))·RT/nF and, past νGθ_T = 2, half the difference of the two jump delays |
| D | quick form E, planar | Randles–Ševčík (reversible): the slope of \|I_p fwd\| against v^½ through zero, with the concentration of the species the forward sweep consumes; sets D_Ox = D_Red | n·ΔE_p ≤ 90 mV (scaled by T/298.15) at two scan rates or more |
| k⁰ | quick form E, Butler–Volmer, planar | each file's ΔE_p on Nicholson's working curve, with the D the fit will use; geometric mean | not when the files give only lower bounds, or when the mean falls below one file's bound |
| k_s | a surface layer with one Butler–Volmer couple, Langmuir | Laviron's working curve; geometric mean | as k⁰ |
| Γ | a surface layer with one couple (Langmuir, Frumkin, dispersion) | median \|Q fwd\| / (nFA) | \|Q rev / Q fwd\| within 1 ± 0.10 (complete conversion both ways) |
| νGθ_T (β and λ), and k_s | a Frumkin layer with one Butler–Volmer couple, R_u = 0 | each file's ΔE_p read as a phase transition: ΔE_p = W₀(νGθ_T) + both jump delays ∝ (v/k_s)^⅔ ([3.3](03_simulate.md#33-surface-confined-models)); two or more scan rates give νGθ_T and k_s together, one gives νGθ_T at the sidebar k_s; *Refine νGθ_T and k_s by simulation* corrects both by simulated ΔE_p | νGθ_T between 2.5 and 10; files whose delays exceed 20 % of their ΔE_p are left out; with none left, the slowest file's ΔE_p read as W₀ alone gives an *upper estimate* |

The νGθ_T row is applied as one change: β and λ each move by half of the difference, so
λ − β, and with it sθ_T and the centre E_c, stay where they were. Past νGθ_T ≈ 3 the peaks
are jumps a few mV wide or narrower than the point spacing, and a fit started more than
about one point spacing from them does not find them (the sum of squares is flat until
simulated and measured jumps overlap): use this row before fitting such a layer. Its k_s
needs no button, but the closed form overstates the growing jump delays and reads k_s
15–20 % high, while a fit of jumps narrower than the point spacing needs k_s within about
3 %. **Refine νGθ_T and k_s by simulation** (offered under the table while the row is a
closed-form reading) closes that gap: it simulates each used file's ΔE_p with the layer
alone (no diffusion, finely gridded, peaks measured with the peak table's settings), takes
the difference from the closed form off the measured ΔE_p and solves again, until νGθ_T
and k_s stop moving (a few seconds; the source then says `refined by simulated ΔE_p` and
the rms against the data). On the Frumkin phase example
(`examples/synthetic_frumkin_phase_series/`) it moves k_s from 1.15 × 10³ to
0.98 × 10³ s⁻¹ (truth 10³), and the fit from there returns the truth. With one scan rate it
refines νGθ_T only, at the sidebar k_s.

k⁰ and k_s need **Read k⁰ / k_s from ΔE_p**, which simulates the working curve (seconds to
minutes) and is offered only when one of them waits for it. Several transfers or couples,
square schemes, the mixed model and a finite film's Γ get no value; the row says why
(which wave belongs to which transfer is yours to decide).

E⁰′'s correction and k⁰ depend on D, so the table shows them as if every suggested row
were applied. Untick D and the tab says what will be applied instead: `Without the D row
these are applied as: …`. A value outside the model's range or your search range is shown
with a warning (`Outside a search range: …`) and applied as it is, **never clipped**; the
fit then refuses it, as it would a typed start, until the range or the value moves.

The fit manifest records the applied values that the fit still starts from under
`fit.start_from_diagnostics`, with a note that they are starting values, not results (a
value you edit by hand afterwards is dropped from it), and the session file keeps them.

On the synthetic example ([section 5.9](#59-walk-through-the-synthetic-scan-rate-series))
D is not suggested: k⁰ = 3 × 10⁻³ cm/s makes n·ΔE_p at least 93 mV at every scan rate, so
the D row reads `no file with n·ΔE_p ≤ 90 mV: the kinetics are too slow for the reversible
Randles–Ševčík form`. E⁰′ (about 0.215 V) and k⁰ are suggested.

## 5.5 Step 3: What to fit

### Segments and fit windows

One row per segment, labelled as on the working plot (`Segment 1: 0.600 → -0.200 V`).
Tick the segments to fit, and if needed give a window, **From (V)** and **To (V)**. Empty
fields fit the whole segment; one field alone is an error (`segment k: give both From and
To, or neither`), and so is From ≥ To. For a two-segment CV, 1 is the forward sweep and 2
the reverse one.

**The whole scan is still simulated**, because a CV depends on its history. Only the
residual, C_dl, the per-file scale, R² and the point count use the selected points.
Fitting the forward sweep alone, or a window that leaves out a foreign wave near a vertex,
still uses a complete simulation: the model's own history before the window is there.
A foreign process is not: leaving its points out keeps it out of the residual, but if it
changes what happens later in the scan (it consumes or makes the analyte, say), no window
corrects that.

**Use Diagnose window** copies the span of that sweep's Diagnose baseline windows,
inside the analysis range, as the segment's fit window and ticks it. It copies **only the
window**. The button sits on the two segments the automatic first-cycle pair reads (on the
first file), whatever *Sweeps read* says, and uses wave 1's windows. With automatic
windows and no analysis range there is nothing to copy and the button is disabled. With
E − i·R_u on in Diagnose only the analysis range is copied, because the baseline windows
are then on the corrected potential. A disabled button says why in its
tooltip: `Nothing to copy yet: set a baseline window or analysis range for this sweep in
step 2 (Peak settings).` (with E − i·R_u on: `… set the analysis range for this sweep …`).

**Why a Diagnose baseline is never subtracted before a fit.** A line drawn under a peak
to *measure* it also removes the forward wave's diffusional tail from the reverse sweep,
and part of the charging current. The model simulates both itself (C_dl is fitted per
file), so subtracting them first would count them twice and bias the fit. Diagnose
baselines measure peaks; for a fit, a background the model lacks is handled by a blank,
by a window that keeps it out, or by the background below.

The status line of step 3 says what will be fitted, for example `every segment; segment 1
in [-0.1, 0.55] V` or `segment 1`, followed by the background when there is one.

### Background baseline (optional)

A blank CV is the recommended remedy. Without one, a background the model does not
contain can be **fitted with the model**. Examples are a foreign faradaic wave such as
residual O₂ reduction, or a capacitance that changes with potential. Open *Background
baseline (optional)* and tick **Fit a background with the model**:

- **Faradaic part B(E)**, the same on both sweeps: none, constant, linear (default) or
  quadratic in E. A steady current has the same sign forward and reverse.
- **Capacitive part ΔC(E)·dE/dt**, which flips with the sweep: none (default), linear or
  quadratic. It has no constant term, because that term is C_dl itself and would count
  the double layer twice.
- **Windows**, up to two per segment (*Window 1 from (V)*, *to (V)*…). Place them where
  only background is expected, outside the waves. Their points **join the fit**, even on
  a segment that is not ticked.

At every step of the fit the background terms are solved together with C_dl against the
measured current minus the model's. The model's own current inside the windows is
therefore never taken for background. On the working plot the orange line is a
*preview*, fitted to the raw window current alone; the fit re-estimates the background
with the model. Keep the degree low: a quadratic extrapolates badly beyond its windows,
and no polynomial can follow a sigmoidal wave through its rise (keep the rise out with a
fit window).

Things that can go wrong:

- **R_u > 0 in the model**: refused (`a background cannot be fitted behind R_u > 0 (it
  would also drop across R_u): subtract a blank, or keep the background out with fit
  windows`).
- **Background and C_dl indistinguishable** on the fitted points (for example a constant
  B(E) with one sweep direction only): the fit refuses with `… cannot be told apart from
  C_dl on the points fitted …`. Fit both directions (or give windows on both), leave C_dl
  out, or lower the degree.
- **A window empty of points** on some file: an error naming the file and window.
- **The model's own current in a window** above 5 % of its largest |current| on that
  segment gives a warning (a stronger one above 10 %), at the start and with the fitted
  values. It is a heuristic, not a refusal. A reverse-sweep window near the vertex of a
  diffusion CV trips it almost always, because the forward tail is there.
- **After a blank**, what is left is a difference of capacitances, so with a background
  on, C_dl may come out negative, and that is allowed. Otherwise C_dl is held ≥ 0 (after a
  blank too, when no background is fitted).

The results then show data and fit with the fitted background removed (the residuals
are the same), the per-file table gains a *background* column (its lowest and highest
value), and the manifest records the coefficients.

### Capacitance: C_dl or CPE

Under the background, **Capacitance: C_dl or CPE** chooses what the capacitive current
is. **C_dl, ideal capacitor (one per file)** is the default: i = C_dl·dE/dt. **CPE,
constant phase element (Q, α)** is the dispersive version, for a background whose slope
grows as v^α rather than v and whose effective capacitance falls as v^(α−1) (printed or
rough electrodes): i = Q·ψ_α(t), the response of the element to the programme from rest,
with Q in µF s^(α−1). α = 1 is C_dl again.

- **CPE exponent α (start, or held)**, 0.5 to 1 (default 0.85). To fit α, choose *CPE
  exponent α* in *Parameters to fit* (step 4): it is one value shared by every file, with
  a fixed range [0.5, 1] and no search range. Otherwise it is held here, and the caption
  *Held fixed at the sidebar values* names it.
- **One Q for every file**: the same electrode in every file (a scan-rate series), one Q
  fitted jointly. Off (default), each file has its own Q, as each has its own C_dl.
- Q is fitted through the C_dl entry of the parameters, which then reads *CPE Q per file
  (µF s^(α−1))* or *CPE Q, one for every file (µF s^(α−1))*. Removing it blocks the fit
  with `a CPE is fitted through its Q: …`.
- With a background, its capacitive part multiplies the CPE's column (a ΔQ(E) in
  F s^(α−1)).
- The CPE remembers each file's programme from rest, and a voltammetric cycle cut from a
  file keeps the memory of the file's earlier cycles; a file whose recording starts after
  cycles it does not contain misses their charging history.
- **Behind R_u** (R_u > 0, or an R_u law in the cell group): the fit runs the CPE as its
  R–C ladder through R_u, as fit.yaml does below; Q (per file or shared) and α become
  optimiser variables and each run is slower. A cycle cut from a multi-cycle file is
  refused there with the fit's own message (`a CPE behind R_u cannot fit one cycle cut
  from a multi-cycle file …`): fit all cycles together.

## 5.6 Step 4: Fit

**Parameters to fit.** The options depend on the model:

- quick form (E, EC, EC′): k⁰ (Butler–Volmer or Marcus), α (Butler–Volmer), λ (Marcus),
  D, E⁰′, k_chem (EC, EC′), R_u (when the sidebar's R_u > 0), the concentration, the
  area (planar electrodes) and C_dl. Default: k⁰, D and C_dl;
- builder mechanism: the mechanism's own constants, the concentration, the area (planar)
  and C_dl. Default: C_dl;
- surface model: Γ_T, each couple's constants and the regime's others, the area (planar)
  and C_dl. Default: Γ_T, the first E⁰′ and C_dl, plus τ_film for a finite film. A film
  with a kinetic boundary offers each couple's k_s (= k⁰/d) and α or λ too; k_s, τ and R_u
  are strongly correlated, so fit them together only with several scan rates;
- mixed model: the layer's, the solution's and the exchanges' constants and C_dl, never
  the area (Γ and c both scale with it). Default: the layer's Γ, its first E⁰′ and C_dl.

Everything not chosen is held at the sidebar's value, and the caption *Held fixed at the
sidebar values: …* lists them. With a CPE in step 3, *CPE exponent α* is offered as well,
and the C_dl entry fits the CPE's Q instead. **C_dl is the exception**: it is one value per
file, solved exactly at every step (behind R_u, a fitted value per file), and if you remove
it from *Parameters to fit* the fit has no capacitive current at all (C_dl = 0). The area
and the concentration (or the area and Γ) enter the current only as a product, so choosing
both is refused before the fit, except for a builder mechanism with a second-order step,
where the product is not the only thing that matters.

**Search ranges (optional).** One row per fitted parameter (not C_dl), with *min* and
*max*. The defaults are the model's whole range, which is also the widest allowed. Narrow
a range to keep the fit away from values you know are impossible. The starting value
must lie inside: a range that excludes it, or one wider than the model's, is refused,
never clamped, and Fit and the fit.yaml export are disabled.

**Max. iterations** (10–400, default 80): the optimiser's budget of model evaluations,
each of which simulates every file (its help says so). The finite-difference Jacobian
costs more rounds on top, about one per fitted parameter each time it is computed, so the
rounds counted in the results can exceed this number. **Time limit (s)** (10–7200,
default 600). The caption estimates the cost: about 0.3–0.5 s per simulation, files run
in parallel, and a 3-parameter fit needs some 20–60 iterations. The number of processes
does not change a finished fit: the same inputs on the same install give the same fitted
values, digit for digit, on one core or many, including the choice between analytic
sensitivities and finite differences for the Jacobian. The exception is a fit ended by the
time limit or a stop: more processes reach further in the same time. The processes stay
after a fit ends, so the next fit (the next cycle, a refit after you change a value) starts
without the 1–2 s it takes to launch them. They close by themselves after two minutes
without a fit, when the app closes, and after a stopped fit; while idle each holds about
200 MB of memory, up to one per core.

**Resolution check after the fit** (on by default). When the fit ends, each file is
simulated once more with the best-fit values at refined numerics (rtol ÷ 100, mesh twice
as fine): one more, slower simulation per file, not a refit. Step 5 reports what moved
(5.7). Turn it off for large batches; the manifest then says the check was off. The time
limit does not cover these runs. `fit_folder.py` runs it too, unless given
`--no-resolution-check`, and so does `fit.fit_sweeps` from Python unless given
`resolution_check=False`.

**Fit** starts it. A progress bar shows the round, the elapsed time and the best weighted
RMS residual so far. **Stop fit**, or the page's own Stop, stops it within one round of
simulations, and so does changing anything on the page. When the time limit or a stop
ends a fit, the tab shows `Fit stopped: …` and the best point reached, as a table, with no
errors and no downloads for that run: it is not a converged fit (an earlier result for
the same inputs, if any, stays on screen below). To go on from there, type those
values in the sidebar and fit again. Running out of *Max. iterations* is different: the
results are shown as usual, with ±1σ and downloads, but marked ⚠ with `the fit did not
converge` and the optimiser's message.

Each file is weighted by its own largest |I| among the fitted points, so a fast scan
(large current) does not dominate a slow one.

**Export config (fit.yaml).** Saves the setup (model, electrode, the sidebar's
waveform, parameters, search ranges, max. iterations, column mapping and unit, segments,
windows and background) to fit a whole folder file by file with `fit_folder.py`, which
detects each file's scan rate and potential limits again. It does not hold your edits to
the waveform table (scan rates, vertices, pH), which files were ticked, the blanks or the
time limit: a saved session keeps those. It is disabled when no parameter is chosen, a
search range is refused, or step 3 has an error in its fields; a refused area and
concentration pair, or a background window empty on some file, blocks Fit but not the
export. `fit_folder.py` subtracts no blank, so an exported background is always marked
as fitted on raw data (`after_blank: false`). [Chapter 7](07_traceability.md#74-the-session-file)
describes the full file. The app writes the model as its reaction network (for the simple
form, a `network:` marked `simple:`, see
[4.5](04_mechanism_files.md#45-loading-saving-and-sharing)); the shorter `chemistry:` form
below is how echem-lab 1.x and early 2.0 builds wrote simple mode, and it still loads.
The part this tab adds looks like this:

```yaml
# manual: fit
schema: 2
chemistry:
  E0: 0.2
  kinetics: butler_volmer
  k0_cm_s: 1.0e-02
  D_ox_cm2_s: 6.5e-06
  D_red_cm2_s: 6.5e-06
electrode:
  area_mm2: 7.07
waveform:
  technique: CV
fit: [k0_cm_s, D_cm2_s, E0, Cdl_uF]
read:
  potential: 0
  current: 1
  current_unit: µA
  pattern: '*.txt'
segments: [1, 2]          # both sweeps; leave out for every segment
windows:
  1: [-0.1, 0.55]         # segment 1 only between these potentials (V)
background:
  faradaic: linear        # none, constant, linear, quadratic
  capacitive: none        # none, linear, quadratic (never constant: that is C_dl)
  windows_V:
    2: [[0.45, 0.6]]      # segment 2, where only background is expected
```

A window must have its lower potential first:

```yaml
# manual: fit error: windows: segment 1 needs E_low < E_high, finite, in V
schema: 2
chemistry:
  kinetics: butler_volmer
waveform:
  technique: CV
fit: [k0_cm_s, Cdl_uF]
read:
  potential: 0
  current: 1
windows:
  1: [0.55, -0.1]
```

and a background needs at least one part:

```yaml
# manual: fit error: a background needs a faradaic or a capacitive part
schema: 2
chemistry:
  kinetics: butler_volmer
waveform:
  technique: CV
fit: [k0_cm_s, Cdl_uF]
read:
  potential: 0
  current: 1
background:
  faradaic: none
  capacitive: none
  windows_V:
    1: [[0.45, 0.6]]
```

A CPE in place of C_dl adds a `capacitance` block; `Cdl_uF` in `fit` then fits its Q
and `CPE.alpha` its exponent (leave it out to hold α at `alpha`). As the app does, a
fit.yaml fits a CPE behind R_u > 0 too, for every model kind: it runs as its R–C ladder
through R_u (a solution model on the native engine whatever `numerics.engine` says),
from rest, so a cycle cut from a longer run is refused there:

```yaml
# manual: fit
schema: 2
chemistry:
  E0: 0.2
  kinetics: butler_volmer
  k0_cm_s: 1.0e-02
waveform:
  technique: CV
fit: [k0_cm_s, Cdl_uF, CPE.alpha]
read:
  potential: 0
  current: 1
capacitance:
  kind: cpe               # double_layer (or no block) is C_dl
  alpha: 0.85             # start of the fitted α, or the held one
  share_Q: false          # true: one Q for every file
```

The CPE's Q has to be fitted:

```yaml
# manual: fit error: a CPE capacitance is fitted through Cdl_uF (its Q): add it to `fit`
schema: 2
chemistry:
  kinetics: butler_volmer
waveform:
  technique: CV
fit: [k0_cm_s]
read:
  potential: 0
  current: 1
capacitance:
  kind: cpe
  alpha: 0.85
```

An R_u that depends on the film's state, and a parallel resistance R_p from the electrode
to ground, go in a `resistance` block beside the model, as the CPE does; the model's
own block never holds them. `law: mixing` is R_u = R_red·(1 − θ) + R_ox·θ, θ the layer's
oxidised fraction (`reads: S1`, surface and mixed models with a layer); `law: sigmoid` is
R_red below E_s and R_ox above it, across a width w in the interfacial potential E_eff
(every model kind). A law takes the place of the model's `Ru_ohm` (leave that at 0), and
runs on the native engine whatever `numerics.engine` says. `R_p_ohm` alone needs no law.
`fit` may name `Ru.R_red`, `Ru.R_ox`, `Ru.E_s`, `Ru.w` and `R_p`, and `bounds` narrow them;
a law is fitted with C_dl through R_u (one C_dl per file in the optimiser). In the app the
sidebar's cell group ([3.6](03_simulate.md#the-cell-an-r_u-law-and-r_p)) holds the record:
*Parameters to fit* then offers *R_u law: R_red (Ω)*, *R_u law: R_ox (Ω)*, *R_u law: E_s
(V)* and *R_u law: w (V)* for the law's own keys, and *R_p, parallel resistance (Ω)* when
R_p is on; those left out are held at the group's values (listed under the parameters),
and *Search ranges* takes them inside the ranges above. A refused record blocks Fit with
the group's message. *Export config (fit.yaml)* and a saved session write the record as
the `resistance:` block, and loading a file with one fills the group (a file without one
leaves it at the constant R_u, no R_p).

```yaml
# manual: fit
schema: 2
surface:
  couples:
    - E0: 0.0
      ks_s: 100.0
  Gamma_mol_cm2: 1.0e-08
waveform:
  technique: CV
fit: [Cdl_uF, Ru.R_red, Ru.R_ox]
read:
  potential: 0
  current: 1
resistance:
  law: mixing             # or sigmoid (R_red_ohm, R_ox_ohm, E_s_V, w_V)
  R_red_ohm: 300.0        # the reduced film
  R_ox_ohm: 150.0         # the oxidised film
  reads: S1               # the layer's oxidised fraction
  R_p_ohm: 1.0e+06        # optional: a parallel resistance to ground
```

A law key needs the law that has it:

```yaml
# manual: fit error: cannot fit ['Ru.w']: not a key of `resistance` (R_p, Ru.R_ox, Ru.R_red)
schema: 2
surface:
  couples:
    - E0: 0.0
      ks_s: 100.0
waveform:
  technique: CV
fit: [Cdl_uF, Ru.w]
read:
  potential: 0
  current: 1
resistance:
  law: mixing
  R_red_ohm: 300.0
  R_ox_ohm: 150.0
  R_p_ohm: 1.0e+06
```

Loading a fit.yaml or a session in the app restores these choices. A loaded segment (or
background window) that the attached files do not have is kept and reported, with a
button to drop it ([chapter 7](07_traceability.md#74-the-session-file)); it is never
dropped silently.

### Multi-cycle files in fit_folder.py

`fit_folder.py` counts the complete cycles of each CV file on its recorded potential. The
programme is the first cycle's (start, vertex, second vertex); a cycle ends where the
potential is back at the start potential. A rest at the start (the potential held before the
sweep) is left out when the file has several cycles: the simulated programme has no hold, so
cycle 1 starts where the sweep does. A last cycle that stops before it ends, or a cycle that
turns somewhere else than the first one did, is left out with everything after it, and the
row's `warnings` says so. The optional key `cycles` (the app writes it from *Cycles to fit*,
[5.3](#53-step-1-data)) says how the cycles are fitted:

| `cycles` | fit | results.csv |
|---|---|---|
| `all` (default) | one fit of every complete cycle, simulated with as many cycles: the model carries its state from one cycle to the next | one row per file |
| `each` | one fit per cycle | one row per cycle, with a `cycle` column; outputs `<file>__c01`, `__c02`, ... |
| a number k | cycle k alone | one row, `cycle` = k |

Every row says `cycles_in_file`. A cycle fitted alone is cut from the file, its time
starts at 0, and it is simulated from rest at the start potential: concentration
profiles and dissolved material from the cycles before it are not carried over. Its
values are that cycle's own estimates, which is what `each` is for (following a film
cycle by cycle); for solution and dissolving-film models part of a drift between cycles
can come from that missing history. A CPE is the exception: its column keeps the memory
of the earlier cycles, assuming the same Q and α throughout. `segments` and `windows`
number the segments of what is fitted: the whole recording with `all`, the cycle with
`each` or k. A file with one complete cycle is fitted as before in every mode. The
`n_cycles` under `waveform` is the sidebar's and is not used by `fit_folder.py`.

```yaml
# manual: fit
schema: 2
surface:
  couples:
  - E0: 0.12
    ks_s: 10.0
  Gamma_mol_cm2: 2.0e-10
electrode:
  area_mm2: 1.0
waveform:
  technique: CV
fit: [S.Gamma, ET1.E0, ET1.ks, Cdl_uF]
read:
  potential: 1
  current: 2
  time: 0
  current_unit: A
  pattern: '*_10cy*.csv'
cycles: each              # all (default), each, or a cycle number
```

`cycles` applies to a CV only:

```yaml
# manual: fit error: cycles: each applies to a CV fit only
schema: 2
chemistry:
  kinetics: butler_volmer
waveform:
  technique: LSV
fit: [k0_cm_s]
read:
  potential: 0
  current: 1
cycles: each
```

### Pulse data (NPV, DPV, SWV)

With a pulse technique in the sidebar, Fit data takes text files of two columns: the
potential (NPV the pulse, DPV the base, SWV the tread) and the datum (NPV i, DPV δi,
SWV Δi; for a stacked SWV residual, i_f and i_r alternating in time order). The rows
follow the programme. The programme itself is the sidebar's, so set the pulse fields to
the instrument's method: a datum more than half a step from the programme's potential
is refused with **`<file>: datum <k> at <E> V is not the programme's <E> V: check the
pulse parameters`** (k counted from 0). The steps are shorter than a CV's: no waveform
table, blanks, peak diagnostics, segments, windows, background or cycles. C_dl is not
projected: a pulse fit holds it in the model, so **Parameters to fit** does not offer it,
and the pulse choice is kept apart from the CV fit's. The result (step 5) and its
downloads are a CV fit's, without the scan rate and the projected C_dl (a pulse has no
scan rate, and holds C_dl in the model): the per-file table drops both columns, the
manifest's `scan_rate_V_s` is null, both CSVs keep a `scan_rate_V_s` column left empty,
and the per-file rows of the parameters CSV carry only the fit (`rmse_A`, `r2`). Editing
a pulse field after a fit marks that fit stale.

`examples/synthetic_swv/` holds two simulated SWVs and a fit.yaml that fits E⁰′ and k⁰
back from wrong starting values; its README gives the true values.

Instrument pulse files (PalmSens sessions, NOVA and EC-Lab exports) are not read as
pulse data yet; export the two columns as text. `fit_folder.py` fits a folder of such
files with the fit.yaml's programme, as written (no scan rate or vertex is detected; the
results table leaves `scan_rate_V_s` empty):

```yaml
# manual: fit
schema: 2
chemistry:
  kinetics: butler_volmer
  E0: 0.0
waveform:
  technique: DPV
  E_start: 0.5
  pulse:
    E_end: -0.5
    step_V: 0.005
    t_pulse_s: 0.05
    t_base_s: 0.5
    pulse_V: -0.05
    sampling: sampled
fit: [E0, k0_cm_s]
read:
  potential: 0
  current: 1
  current_unit: A
  pattern: '*.csv'
```

A projected C_dl is refused at load:

```yaml
# manual: fit error: a projected C_dl (Cdl_uF) applies to a CV or LSV fit: a pulse fit holds C_dl in the model (q_C), not as a projection
schema: 2
chemistry:
  kinetics: butler_volmer
waveform:
  technique: SWV
  E_start: 0.5
  pulse:
    E_end: -0.3
    step_V: 0.005
    t_pulse_s: 0.01
    amplitude_V: 0.025
    sampling: sampled
    cyclic: true
fit: [E0, Cdl_uF]
read:
  potential: 0
  current: 1
```

## 5.7 Step 5: Results

The status line gives the number of files and R², or says `the fit did not converge`. The
optimiser's message comes first, then any warnings (below).

- **Fit plot**: measured points and fitted lines, each file with its own colour and
  dash.
- **Residuals**, measured − fit, over the whole sweep, with the fit windows shaded. The
  points that were not fitted are faded. **Residuals relative to each file's largest
  |I|** shows them in % of each file's maximum, the way the fit weights them. A trend (a
  slope, a wave, a step at the vertex) is a model or background mismatch that the overlay
  and R² hide. White noise around zero is what the ±1σ assume.
- **Shared parameters**: value (four significant figures) and ±1σ.
- **Per file**: scan rate, C_dl ± 1σ (µF), R², and the background when one was fitted.
  With a CPE the C_dl column becomes *CPE Q (µF s^(α−1))*, and a caption gives α (fitted
  or held) and whether Q was shared. No effective capacitance is derived from Q: it would
  depend on the excitation. The manifest records `capacitance` (α, share_Q, notes) and
  each file's `CPE_Q_uF`; the parameters CSV has the Q rows and, when α was held, an α
  row without an error.
- **Film groups**, for a finite film with a kinetic boundary, under the model card: w,
  κ = k_s·τ and Λ_f per file and couple, at the fitted values (as in Simulate,
  [3.6](03_simulate.md#36-what-the-simulate-tab-shows)).
- A caption with the global RMSE, R², the number of points fitted and of simulation
  rounds.
- **Resolution check** (5.6): one line, `Resolution check (rerun at rtol …, mesh ×2 with
  the best-fit values): converged for every file`, or a warning that names each file not
  converged and the quantities that moved (whole curve in %, i_p in %, E_p and ΔE_p in
  mV), with the advice to pick a stricter preset under Numerics and refit. It checks the
  numerics, not the model or the data: a resolution check, not an accuracy check. Small
  confidence limits do not make it redundant: Rudolph (J. Electroanal. Chem. 2001) found
  a small, systematic discretisation bias that put the true rate constant outside the
  confidence limits in 10 of 16 noise-free synthetic fits. A surface model's fit says
  `not checked` and why (it takes no numerics); a mixed model's is checked on its
  solution side only, and the line says so. The manifest's `numerics.convergence` holds
  one table per file and the global verdict.
- **Peak charge and electroactive amount**: one row per file, by ascending scan rate:
  the charge of the forward and back waves (µC, ± its limits' sensitivity), Γ_Q, Γ_Q/Γ
  and |Q back/Q fwd|, or one line saying why it is not available. See
  [Peak charge and electroactive amount](#peak-charge-and-electroactive-amount) below.
- **Correlation of the fitted parameters**: the correlation matrix from the covariance.
- With *Each cycle, one fit per cycle* (5.3), a **Per cycle** table comes first: one row
  per cycle with the files fitted, each shared parameter ± 1σ, R² and whether it
  converged, and **Fitted parameters per cycle (CSV)**, the parameters CSV of every cycle
  with a `cycle` column. **Cycle shown below** picks the cycle whose full result (plots,
  tables, downloads) follows; the status line says which.

**What ±1σ means.** Each ±1σ comes from the Jacobian at the solution. It assumes white
noise and a correct model, and C_dl's is conditional on the shared parameters (behind
R_u, where C_dl is fitted with them, it comes from the joint covariance). **It is a
lower bound, not a full uncertainty.** It leaves out model error, a wrong area,
concentration or n held fixed, the baseline, the reference electrode, and correlated
noise. The manifest and the parameters CSV carry the same qualification
(`errors_1sigma_meaning` and `err_meaning`). Give a ±1σ as "from the fit", never as
the error of the value. In the worked example below, on synthetic data with a correct
model and white noise, the fitted values sit 0.7 to 1.5σ from the true ones, as they
should. On measured data the model is never exactly right, and the true error is usually
far larger than ±1σ.

**Identifiability warnings.** The fit reports what the data do not determine, and gives
such parameters σ = NaN rather than a huge, meaningless number:

```text
<parameter> does not change the simulated curves: not determined
the data do not determine the combination <combination> (log10 for log-scaled parameters): fix one of these parameters or add data that separate them
<parameter> stopped at its <lower|upper> bound: its value is a limit, not an estimate, and no σ is given
<a> and <b> are correlated (r = +0.995): their σ are large because the data trade one against the other
<parameter> is within 2σ of a bound: its uncertainty is one-sided and the ±1σ is only indicative
```

A correlation above 0.99 in absolute value is reported. Read the correlation table even
without a warning: two parameters near ±1 trade one against the other, so fix one of them
or add data (another scan rate, another concentration) that separates them. A parameter
that stopped at a bound has no estimate: widen the range if the bound is not physical,
or fix the parameter.

**Downloads**: Fit manifest (JSON), Measured + fitted curves (CSV), Fitted parameters
(CSV), Fit figure and Residuals figure (SVG by default; PNG or PDF from Display).
[Chapter 7](07_traceability.md#71-what-each-tab-exports) describes what each holds, and the
record of segments, windows, background and points fitted per file.

A result stays on screen only while its inputs are unchanged. After any change (model,
electrode, files, waveform table, blanks, segments, windows, background, parameters),
step 5 turns ⚠ and says `Inputs changed since the last fit: press Fit to refit.` If only a
search range changed, the result stays and a note names the ranges it ran with.

### Peak charge and electroactive amount

**What it is.** The charge under a surface wave, once the residual current is taken away,
is the charge that oxidises or reduces the whole layer, Q = nFAΓ (Bard, Faulkner and White
2022, §17.2.2(a), p. 760). From Q follow the amount per area, **Γ_Q = |Q|/nFA** (mol cm⁻²),
and the amount on the electrode, **N = |Q|/nF** (mol). Drawn by hand, the baseline under
the wave is the weak point of this number. After a fit it is not drawn by hand: the fit
has already separated the background and the double-layer current, so

```text
i_F (data)  = measured  − fitted background − fitted C_dl·dE/dt
i_F (model) = simulated − fitted background − fitted C_dl·dE/dt   (the model's faradaic current)
Q = ∫ i_F dt   over each fitted segment, forward and back separately
```

with t the file's own clock, or the time rebuilt from E and the scan rate as the fit
rebuilt it. Γ_Q of the data takes only its baseline from the model. That makes it a
check of the fit by another route: if Γ_Q agrees with the fitted Γ, the fit is
corroborated; if not, the report says where to look.

**What is reported, per file and segment.** Everything below is in the manifest's
`fit.peak_charge` block and in `FitResult.peak_charge`; `results.csv` has the forward and
back columns listed under *From fit_folder.py*; the app's table shows the data's Q
forward and back with its ±, Γ_Q forward, Γ_Q/Γ and |Q back/Q fwd|, and the verdicts in
its caption.

- Q of the data and of the model (C), signed: anodic > 0, so a forward oxidation is
  positive and the reduction back is negative;
- Γ_Q and N (from the data's Q; Γ_Q of the model's Q too, in the manifest);
- **|Q back/Q fwd|**: below 1, material lost (a film that dissolves), a coupled chemical
  step, or trapped charge;
- **± limits**: Q's change when either integration limit moves by δE = 10 mV along the
  sweep (the larger of the two directions, the two limits in quadrature). It is a
  baseline uncertainty, not a propagated covariance;
- **Γ_Q/Γ** and a verdict, on the forward segment, against the model's own amount:
  `S.Gamma` for a layer, Γ = c·d (the film's `S.Gamma`) for a film. The verdicts are
  `agrees` (within 2 % of the model's Γ, or twice the limits' sensitivity when that is
  larger), `incomplete conversion` (the model's own charge in the window is also short of nFAΓ:
  the window stops before the wave ends, or charge transport is too slow for the sweep),
  or `the data's charge differs from the model's` (check n, interactions, or a
  background the model absorbed).

The integration limits are the first and last fitted points of each segment: the
segment and the fit window you chose (a background window counts, since its points are
fitted). n is the fitted model's (Σn over its couples): if you did not choose n, Γ_Q
inherits that choice. A is the electrode's area, or the fitted area when `E.area_mm2`
was fitted. If C_dl was not fitted, Q of the data still holds the charging current, and
the row says so.

**A scan-rate series: Γ_Q against v.** In a global fit of several scan rates the table
reads down by v. A plateau at low v is the **total electroactive amount**. A fall at high
v is charge transport that cannot keep up with the sweep: in a film, τ = d²/D_ct. The film
fit identifies τ only; the low-v charge gives the inventory Γ = c·d, so with d measured
(profilometry, SEM) c and D_ct separate. echem-lab shows the numbers only and fits
nothing to this curve.

**When it is not available.** Each case says so by name, in the app, in `results.csv`'s
`peak_charge` column and in the manifest:

| Case | Why |
|---|---|
| a CPE in place of C_dl | there is no constant C_dl·dE/dt term to subtract |
| behind R_u (the model's Ru_ohm, or an R_u law) | the fit does not separate the faradaic from the capacitive current there |
| a parallel resistance R_p | its E/R_p current is inside the model current |
| a mixed model | the fit keeps the total current, not the layer's |
| a pulse fit, a staircase, a CA step | a sampled current or a difference of samples does not integrate to the charge |
| a solution model | Q is given, but no Γ_Q or N: a diffusive peak's charge grows as v^-½ and is not an amount of material |

**From fit_folder.py.** Every row of `results.csv` gains `peak_charge` (`ok`, `ok; <note>`,
or the reason it is missing) and, when available, `Q_fwd_C`, `Q_back_C`, `Q_mod_fwd_C`,
`Q_mod_back_C`, `dQ_fwd_limits_C`, `dQ_back_limits_C`, `Gamma_Q_fwd_mol_cm2`,
`Gamma_Q_back_mol_cm2`, `N_fwd_mol`, `N_back_mol`, `Q_back_over_fwd`, `Gamma_Q_over_model`
and `peak_charge_check` (the verdict). fwd is the first fitted segment and back the one
right after it, when it runs the other way (otherwise the back columns are empty); a
multi-cycle fit lists every segment in the manifest's block. Each file of a folder is its
own fit, so Γ_Q(v) is read from the rows' `scan_rate_V_s` and `Gamma_Q_fwd_mol_cm2`.

**From Python.**

```python
from echemlab import api, peak_charge

result = api.fit(model, datasets, spec, electrode)
result.peak_charge["sweeps"][0]["segments"][0]["Gamma_Q_mol_cm2"]
result.peak_charge.get("series")  # Γ_Q against v, two files or more
peak_charge.report(model, electrode, outcome, waveforms)  # on a fit.FitOutcome
```

**Example.** A reversible layer, Γ = 2×10⁻¹⁰ mol cm⁻², 1 mm², 0.1 V/s, with 2 µF of
double layer and a quadratic background added and 0.3 % noise, fitted for Γ, E⁰′, C_dl
and the background (`tests/test_peak_charge.py`): Γ_Q forward and back within 2 % of
2×10⁻¹⁰, verdict `agrees`. A film with Γ = c·d = 5×10⁻⁹ mol cm⁻² and τ = 0.2 s: Γ_Q =
c·d within 1 % at 0.005 and 0.01 V/s (the plateau) and below 0.8 c·d at 5 V/s, verdict
`incomplete conversion`.

## 5.8 Chronoamperometry: Cottrell

With CA chosen in the sidebar's Technique group, the tab has three steps: 1 Data (as
above, the time column required), **2 Fit (Cottrell)** and 3 Results. **Fit Cottrell**
fits each file on its own: |I| against t for t > 0, with the Cottrell equation for a
planar electrode plus a constant background, n, area and concentration from the sidebar.
The table gives one D per file with `±1σ (lower bound)` and R². The residual plot shows
|I| measured − |I| fitted against t: a trend at short times means charging or
uncompensated resistance, at long times convection or an edge (non-planar) contribution.
The ±1σ leaves out the errors of n, the area and the concentration, which are held fixed.
Downloads: Fit manifest (JSON) and Residuals figure. **The time column is used as
recorded**: t = 0 must be the moment of the step, so cut any rest period before it in the
export. The Cottrell equation is the current at each time, which is what a CA
acquisition samples; a simulated CA is sampled the same way (a sweep's simulated current is
the average over each interval, [section 3.5](03_simulate.md#35-techniques)). The
concentration is that of the species present at the start (c_Ox, or c_Red when the sidebar
starts reduced). The results stay on screen only until the next interaction with the
page. A non-planar electrode is refused (`Cottrell analysis assumes a planar electrode`).
To read I against t^-½ on simulated curves, see
[section 6.5](06_series.md#65-ca-series-i-against-t-).

## 5.9 Walk-through: the synthetic scan-rate series

The repository ships five CVs simulated by echem-lab itself, in
`examples/synthetic_scan_rate_series/`, so the whole tab can be tried without data. They
are **not measured data**, and every manifest made from them says so. True values (from
the folder's README): one quasi-reversible couple, k⁰ = 3.0 × 10⁻³ cm/s (Butler–Volmer,
α = 0.5), D_Ox = D_Red = 6.5 × 10⁻⁶ cm²/s, E⁰′ = 0.22 V, 1 mM Ox on a planar 7.07 mm²
electrode, 0.6 → −0.2 → 0.6 V at 20, 50, 100, 200 and 500 mV/s. Each file has its own
C_dl (7, 8, 8, 9 and 10 µF) and Gaussian noise of 1 % of its peak current.

1. Sidebar: *Solution*, the quick form, mechanism E, *Electron transfer* Butler–Volmer.
   The default disc (radius 1.5 mm, area 7.07 mm²) and 1 mM Ox match. Set E⁰′ to
   0.20 V as a rough start.
2. *Fit data* → **Load the synthetic scan-rate series**. Step 1 shows `5 files · current
   in µA · no blank… · synthetic example`. The waveform table reads each scan rate
   `from` the `file header`, E_start 0.6 V and E_vertex −0.2 V. The working plot shows
   segments 1 (0.6 → −0.2 V, the cathodic sweep) and 2.
3. Step 2: the peak table gives ΔE_p growing with the scan rate, the signature of slow
   kinetics. The quick estimate gives k⁰ per file from ΔE_p without a fit.
4. Step 3: leave both segments ticked, no windows, no background (the files carry only a
   constant C_dl, which the fit handles).
5. Step 4: add E⁰′ to the default k⁰, D and C_dl, then press **Fit**.

On a laptop the fit took 24 simulation rounds and about 45 s and gave:

```text
k⁰  = 2.990e-03 cm/s     ±1σ 6.4e-06
D   = 6.504e-06 cm²/s    ±1σ 5.4e-09
E⁰′ = 0.2201 V           ±1σ 4.8e-05
C_dl per file: 6.92, 7.96, 8.04, 8.98, 9.99 µF (20 … 500 mV/s)
R² = 0.9995, 5005 points fitted, no identifiability warning
```

k⁰ is 0.3 % below the truth (1.5σ), D 0.06 % above (0.7σ) and E⁰′ 0.06 mV above (1.3σ):
the ±1σ hold here because the model is exact and the noise white, which measured data
never guarantee. Fitted to the 100 mV/s file alone, the same start gave
k⁰ = 3.005 × 10⁻³ cm/s, D = 6.513 × 10⁻⁶ cm²/s and E⁰′ = 0.2201 V, with ±1σ about twice
as wide. On these files the area and the concentration are exact; on measured data they
are not, and a series over scan rates is what keeps the conclusions from resting on one
curve.

## 5.10 Known gaps

- **CA with a builder mechanism crashes.** With a builder mechanism (not the quick form)
  and CA, **Fit Cottrell** stops with a Python error (`'MechanismSpec' object has no
  attribute 'starts_reduced'`) instead of a message. Use the quick form E for a Cottrell
  fit.
- Suggested starting values cover single-transfer models only: several transfers or
  couples, square schemes, the mixed model and a finite film's Γ start from the sidebar
  ([Starting values from the diagnostics](#starting-values-from-the-diagnostics)).
- *Cycle 1*, the tab's default, keeps a hold at the start of a multi-cycle file and cuts
  at the first cycle's duration; `cycles: 1` in `fit_folder.py` drops the hold and cuts at
  the cycle's last sample. The two agree on a file without a hold.
- With *Each cycle*, the time limit applies to each cycle's fit, and a fit stopped at
  cycle k keeps none of the cycles before it.
- A background cannot be fitted behind R_u > 0.
- Nicholson's ratio counts the background as removed only after a blank. A fitted C_dl or
  step 3's background is not subtracted before it.
- With *Every cycle* on, the working plot draws every cycle's baselines and peak marks on
  top of each other.
- The ΔE_p quick estimate is in no export, and a fit that ran out of *Max. iterations*
  cannot be reproduced from its manifest alone (the limit is not recorded there); a fit
  stopped by the time limit gives no manifest ([section 7.6](07_traceability.md#76-known-gaps)).
- CA results disappear at the next interaction with the page (a CV fit's stay); download
  what you need right after **Fit Cottrell**.
- Blanks: only the first curve of a blank `.pssession` is used, and its scan rate is
  not read from the instrument method.
