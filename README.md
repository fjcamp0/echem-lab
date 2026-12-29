# echem-lab

echem-lab is an electrochemical simulator designed by F. Javier del Campo (BCMaterials). Code developed with Claude Code (Anthropic) and Codex (OpenAI).

echem-lab simulates electrochemical experiments and fits the models to measured curves:
species in solution on echem-lab's own native solver, surface-confined layers and films,
and mixed surface–solution models. To install and start it, see [Run it](#run-it).

**User manual:** [docs/manual/index.md](docs/manual/index.md), for people who use the app:
16 chapters, from getting started to the Python API and calibration.

> **How to cite.** Cite echem-lab as [CITATION.md](CITATION.md) and
> [CITATION.cff](CITATION.cff) say. A result that Soft Potato computed in echem-lab 1.x
> (echem-lab was built on and validated against it) also cites Soft Potato, as its author
> asks; that run's manifest carries the request (`cite.softpotato`). Since 2.0 echem-lab
> no longer runs Soft Potato, which is now an optional cross-check of the test suite and
> not a runtime dependency. Its results all come from echem-lab's own solvers and do not
> cite Soft Potato.

echem-lab started on Soft Potato (Rodríguez, 2022).

## What it does

- **Simulate** CV (two- or three-segment: E_start → E_vertex → E_vertex2 → E_start), LSV,
  staircase CV and LSV, single-step chronoamperometry and chronocoulometry, and NPV, DPV,
  SWV and cyclic SWV, on planar, spherical,
  hemispherical and cylindrical electrodes, for E, EC and EC′ (sidebar quick form) or any
  mechanism built in the **mechanism builder** (*Mechanism → ECE, EE, square scheme* or
  *Custom*, one selector of schemes, each with a one-line description): named species,
  electron transfers (reversible or Butler–Volmer, n electrons, m protons) and chemical
  steps (first order, reversible, second order, dimerization, disproportionation,
  protonation by H⁺ with its pKa), with an optional pH layer. In that layer E⁰′ shifts
  −59 mV·(m/n) per pH unit, and the acid/base fraction of its reactant (pKa) can gate a
  step. A reversible or protonation step marked *fast* is lumped as an equilibrium (its
  forms become one species split by K; its k is not fittable). Templates: ECE, EE (two
  one-electron transfers), dopamine (2e⁻/2H⁺ oxidation, base-gated cyclization, second
  2e⁻/2H⁺ oxidation; loaded from its file, not a selector entry), and the 1e⁻/1H⁺ square
  scheme (two couples joined by two protonations; one pKa follows from the free-energy
  cycle, so the cycle always closes). Templates run as loaded: the generic ones carry
  illustrative values and the dopamine template its literature case's values; replace
  them with yours. Mechanisms are saved and loaded as YAML (`examples/mechanisms/`), so you can share
  them. Simulate shows the closed-form limit (Randles–Ševčík, Cottrell, steady state) next
  to the simulated value, and the concentration profiles.
- **Parameter series (app, *Series* tab):** simulate the current model over a range of
  one input (scan rate, switching potential E_λ, a concentration, D, k⁰, α, k_chem, R_u,
  Γ_T, pH…, as a range on a linear or log axis or a typed list, up to 30 values), overlay
  the CVs and read the first-cycle peaks: i_p, E_p, ΔE_p and ipa/ipc (reverse peak by
  Nicholson's 1966 relation in solution, from zero on a surface layer). The tab plots
  |i_p| against v½, v or c, log|i_p| against log v (slope 0.5 for diffusion, 1 for a
  layer) and E_p or ΔE_p against log v, with the least-squares line and, where one
  applies, the Randles–Ševčík or reversible-layer peak n²F²vAΓ/4RT. A plateau
  (microelectrode at steady state) is reported as no peak. It exports the peak table,
  every curve and a manifest. On CA each step is read instead as I against t^-½, with the
  Cottrell slope beside it for a planar Nernstian E.
- **k⁰ or k_s from ΔE_p (Nicholson / Matsuda–Ayabe, Laviron):** a quick estimate
  without a fit, on a simulated scan-rate series (*Series* tab) or on measured CVs
  (*Fit data* → *Quick estimate*). ΔE_p at each scan rate is read against a working curve
  that echem-lab simulates for your α, n and window (it reproduces Nicholson's Table I
  within 1.6 mV and Laviron's Table 1 within 0.3 mV). Each scan rate gives k⁰ (or k_s)
  and its Matsuda–Ayabe regime, or only a lower bound when ΔE_p is near the reversible
  value.
- **Fit, global (app):** upload one file or a whole scan-rate series of the same
  system. All files share k⁰, α, D, E⁰′ and k_chem; C_dl is solved per file. Fitting
  several scan rates together separates k⁰ from D. The app detects scan rate, potential
  limits, current unit and (for pH-dependent mechanisms) pH from each file (header, time
  column, file name, column name) and shows them in an editable table, so a pH series
  is fitted globally too: e.g. E⁰ at the reference pH and the pKa of a gated step from
  CVs at several pH. Any parameter of a built mechanism can be fitted (`ET1.k0`, `C1.k`,
  `C1.pKa`, `D.all`…). A planar CA step is fitted by Cottrell.
- **Input files:** any text export (.txt, .csv, .dat: CHI, Autolab NOVA ASCII/CSV, EC-Lab
  text, Excel CSV) with a block of numeric columns, picked by name; and PalmSens PSTrace
  sessions (`.pssession`) and Metrohm DropSens DropView SPELEC files (`.exp`), read
  directly: every measurement and scan becomes its own curve, and the manifest records
  the instrument's method.
- **Uncompensated resistance in solution:** a measured R_u (sidebar) puts the species in
  solution and each file's C_dl behind the ohmic drop. The native engine solves the drop
  and the species in one run. R_u can be fitted from a measured start.
- **Fit, batch (script):** press *Export config (fit.yaml)* in the app, then fit every
  file of a folder on its own with that exact setup:
  `uv run python fit_folder.py --data-dir <folder> --config fit.yaml`.
  The script writes `results.csv` (one row per file), fitted curves, a manifest per file
  and a run record into `<folder>/echem-lab_fits/<UTC time>/`. A file that fails is
  reported in the table and the run goes on. PalmSens sessions and DropView files work
  too (`pattern: "*.pssession"` or `"*.exp"` in `fit.yaml`): each curve of the config's
  technique gets its own row.
- **Calibration (script):** a folder of DPV, SWV or CV exports named with their
  concentration (`DA_10uM_r1.txt`, `blank_1.txt`) gives a calibration line, LOD and LOQ
  (ICH Q2(R1)), the linear range and a lack-of-fit test, or a standard addition:
  `uv run python calibrate_folder.py --data-dir <folder> --technique DPV`, or
  `echemlab.api.calibrate` (manual chapter 16).
- **Session file:** Sidebar → *Session* → *Save session* writes every input of the app
  (all three model kinds, the builder's tables, Display, Fit data's choices) to one YAML;
  *Load a session* puts them all back. The session holds no data files, only their
  names, sizes and SHA-256 hashes: attach the files again in Fit data, which says which
  are missing and names any whose bytes differ. A session saved with a complete model is
  also a fit.yaml for `fit_folder.py`, and the loader takes a 1.0 fit.yaml or mechanism
  file too.
- **Surface-confined species (app and batch):** *Model* (above the page) →
  *Surface-confined* for an adsorbed layer or a drop-cast film (a generic mediator, Med;
  ferrocene, redox polymers). The Med model was built and checked on tetrathiafulvalene
  (TTF), the compound of the papers it cites (Shaw, Marken & Bond 1996; Wooster et al.
  2001; Zhao & Luong 1993). Models: Laviron layer (reversible or finite k_s), Frumkin
  interactions, Gaussian E⁰′ dispersion, chains such as Med ⇌ Med•+ ⇌ Med²⁺, a finite
  film (only τ = d²/D_ct is identifiable) with a Nernstian, Butler–Volmer or Marcus
  boundary at the electrode (k_s = k⁰/d; the app shows w, κ = k_s·τ and Λ_f), and the
  1e⁻/1H⁺ square scheme of adsorbed species (Laviron 1980; pH as input, per file in a pH
  series). Finite-k_s couples take Butler–Volmer or Marcus–Hush–Chidsey kinetics (Weber &
  Creager 1994: reorganisation energy λ, rate levelling off at high overpotential;
  one-electron couples on a Langmuir layer, with or without dispersion). An uncompensated
  resistance R_u (measured, optionally fitted) puts the layer and each file's C_dl behind
  the ohmic drop (Roullier & Laviron 1983); a drop too small to matter is simulated as
  none. echem-lab's own `echemlab/surface.py` simulates these models, not Soft Potato.
  Each result states its regime and assumptions and cites the papers its equations come
  from. Γ_T, E⁰′, k_s, α or λ… are fitted globally like the solution parameters, and
  `fit.yaml` takes a `surface:` model (see [manual chapter 10](docs/manual/10_surface_models.md)).
- **Dispersive capacitive background (app and batch):** in a CV, LSV or staircase fit a
  constant phase element (Q in µF s^(α−1), α in [0.5, 1]) can replace C_dl, with one Q
  per file or one shared, and α fitted or held (Fit data, step 3; `capacitance:` in
  fit.yaml). Simulate takes a C_dl or the same CPE in the sidebar's Electrode group
  (*Capacitance*), behind R_u too.
- **Mixed surface–solution model (app and batch):** *Model* (above the page) → *Mixed
  surface–solution* for a layer (Langmuir, Frumkin, dispersed, square scheme) or a finite
  film whose states exchange with species in solution at finite rates (k_ads, k_des;
  k_ads = 0 is pure release, e.g. Med(s) → Med⁺(aq) + e⁻), or a layer beside a
  dissolved couple, behind one shared R_u (Wopschall & Shain 1967; Roullier & Laviron
  1983). You build it above the tabs (layer couples, exchanges, Γ_max, the mechanism
  builder for the solution side) or load it from a YAML; *Simulate* shows the layer's and
  the solution's currents and Γ(t). echem-lab's own native solver (`echemlab/mixed.py`)
  runs it, not Soft Potato, on any geometry and with every technique of the sidebar (a
  finite film: CV and LSV only; some layers are refused off a ramp, manual 13.4). There
  is no Series tab yet.
  `fit.yaml` takes a `mixed:` model (see [manual chapter 13](docs/manual/13_mixed_models.md)).
- **Export** the curve as CSV and a JSON manifest with every parameter, software
  versions, the SHA-256 of the fitted data file, and what to cite: echem-lab (a 1.x
  manifest of a Soft Potato run also names Soft Potato).

## Run it

Everything runs locally. The server listens on `localhost` only, uploaded files stay
in memory on your machine, and Streamlit telemetry is off. The first start uses
the network to download Python and the dependencies pinned in `uv.lock`. On macOS,
`start.command` also runs `git fetch` on every start to check for updates (8 s at most;
offline it says so and starts); no data are sent. `start.sh` and `start.bat` do not.

- macOS: double-click `start.command` (it warns when your copy is behind GitHub)
- Windows: double-click `start.bat`
- Linux / terminal: `./start.sh`

Developers: `uv sync --extra test`, then `uv run pytest` and `uv run ruff check .`.
Tests run in parallel; `uv run pytest -m "not slow"` skips the long fits. That quick suite
has about 5,900 tests and took about 27 min at `-n 8` on a 16 GB Windows laptop, on a
copy outside a synced folder. With 16 GB, pass `-n 8` or less: the default `-n auto` can
run out of memory.

## Try it without data

`examples/synthetic_scan_rate_series/` holds five simulated CVs (20–500 mV/s) with
known k⁰, D, E⁰′ and C_dl, listed in its README. Upload all five in *Fit data*.
`examples/synthetic_film_cpe_series/` holds three CVs of a finite film with a
Butler–Volmer boundary on a CPE background, with its `fit.yaml` (load it as a session).
`examples/synthetic_film_dissolution_series/` holds three 3-cycle CVs of a Med-like film
losing its dication to the solution (charge falling cycle by cycle), with its `fit.yaml`
for `fit_folder.py`.

## Electrode

A planar electrode is given by its disc radius in mm (area πr², shown under the input).
For a band, square or printed pad, pick *Other shape (area)* and type the geometric area.
Sphere, hemisphere and cylinder take their radius in µm. For a disc, the app also says
how much more current the disc's rim would add over the 1D planar model (edge effect,
from Aoki et al. 1984 and Shoup & Szabo 1982), and warns above 5 %. In `fit.yaml` a disc is
`electrode: {disc_radius_mm: 1.5}`; files with `area_mm2` still load.

## Numerics

The default accuracy (integrator rtol 1e-8) is validated against Nicholson's and Laviron's
tables. *Numerics* in the sidebar offers Fast / Normal / Strict presets, and *Check
convergence* in Simulate reruns finer and says whether anything you would report moves.
Manifests and `fit.yaml` record the preset; scripts can set raw values in `fit.yaml`.

Solution models run on echem-lab's own solver (`echemlab/solution.py`): every geometry,
first- and second-order chemistry. A caption under *Numerics* names it, and manifests and
`fit.yaml` (`numerics.engine`) record it. echem-lab was built on and validated against Soft
Potato and since 2.0 no longer runs it (no Soft Potato engine; a file that names
`numerics.engine: softpotato` reads as `auto`). Soft Potato's 3.4.2 curves are frozen test
fixtures, and the cross-check tests that run it live need the `crosscheck` extra
(`uv run --extra test --extra crosscheck pytest`).

## Limits

- 1D only. A microdisc, microband, array or interdigitated electrode is 2D: it needs
  a finite-element model, not this tool. The microdisc can be approximated by a
  hemisphere of radius 2a/π for the steady-state current only.
- No migration or convection. The ohmic drop is modelled through R_u (in solution, on a
  layer and in a finite film; the manual's chapter 12 lists the cases refused behind
  R_u). Only the mixed mode couples adsorption to diffusion (surface mode treats confined
  species alone). With significant iR and no R_u given, the fitted k⁰ (or k_s) comes out
  too low.
- Fit errors (±1σ) come from the Jacobian and assume a correct model and white noise:
  treat them as a lower bound.
- **Workarounds for Soft Potato 3.4.2**, for results Soft Potato computed (1.x and the
  2.0-dev cross-check; since 2.0 the adapter lives in `tests/softpotato_live.py`, for the
  cross-check tests):
  1. Its Nernstian boundary condition is exact only for one electron transfer, no
     chemistry, planar electrode. Otherwise (EC, ECE, EE…, or radial geometry with
     D_Ox ≠ D_Red) it ignores the chemistry or gets the return peak wrong. echem-lab ran
     every other "reversible" step as Butler–Volmer with k⁰ = 100 cm/s. Reported as
     [oliverrdz/softpotato#130](https://github.com/oliverrdz/softpotato/issues/130).
  2. Its automatic mesh does not adapt the step at the electrode to the radius or to
     reaction layers. echem-lab capped the first step at 1/50 of the radius and of √(D/k)
     and lowered the expansion ratio to 1.02. Reported as
     [oliverrdz/softpotato#131](https://github.com/oliverrdz/softpotato/issues/131).
- `echemlab.api.fit` runs files in parallel processes, so on macOS and Windows a script
  that calls it needs an `if __name__ == "__main__":` guard around that code.

## Responsible use of AI

echem-lab's code was written with AI coding assistants (Claude Code and Codex), under
the direction of its author, who designed the app, chose its models and numerical
methods, and reviewed the changes. Each model is checked against closed-form results or
against values published in the papers cited in the manual (chapter 11), and the full
test suite runs before every release. The author is responsible for the content.

The app itself uses no AI: simulation and fitting are deterministic, and the files you
load are read on your computer and sent nowhere.

## Funding

Grant PID2023-148218OB-C21 (HERMES), funded by MICIU/AEI/10.13039/501100011033 and by
ERDF/EU.

## License

Copyright (c) 2026 Fundación BCMaterials.

echem-lab is free software under the GNU General Public License, version 3 only
(GPL-3.0-only): see [LICENSE](LICENSE). For contributions, see
[CONTRIBUTING.md](CONTRIBUTING.md).

`echemlab/integrators.py` and `echemlab/bdf.py` adapt code from SciPy and keep its
BSD-3-Clause notice. echem-lab was built on and validated against
[Soft Potato](https://github.com/oliverrdz/softpotato) (Oliver Rodríguez), BSD-3-Clause;
since 2.0 it is an optional test extra (`crosscheck`), not a runtime dependency.

## Versions

What changed in each version: [CHANGELOG.md](CHANGELOG.md). Every manifest records the
version.

## Layout

```
app.py                 Streamlit entry point: page config, then app_parts.page.main()
fit_folder.py          command line: fit every file of a folder with one fit.yaml
calibrate_folder.py    command line: calibration line from a folder of voltammograms
app_parts/             the interface, one module per part:
  page.py              the tabs, the page layout and the model's form
  sidebar.py           model kind, builder, surface form, electrode, waveform, numerics
  cell_panel.py        the cell's R_u law and parallel R_p
  text_mode.py         a mechanism written as text, above the tabs
  mixed_form.py        mixed surface–solution model: its form and its Simulate tab
  simulate_tab.py      Simulate tab: runs, convergence and edge notes, surface card
  literature_panel.py  Simulate's *Load literature case*
  series_tab.py        Series tab: one input over a range, peaks or Cottrell line
  fit_tab.py           Fit data tab: upload, columns, dispatch by technique
  fit_cv.py            CV, LSV and staircase fit: waveforms, blanks, segments, global fit, report
  fit_pulse.py         Fit data's path for pulse data (NPV, DPV, SWV, cyclic SWV)
  data.py              uploaded data files read into tables
  working_plot.py      Fit data's working plot and segment choice (step 1)
  cycles_panel.py      which cycles of a multi-cycle CV are fitted (step 1)
  peaks_panel.py       peak diagnostics: surface-confined or diffusion-controlled
  start_panel.py       suggested start values from the peak diagnostics (step 2)
  background_panel.py  background baseline fitted with the model (step 3)
  deltaep_panel.py     ΔE_p → k⁰ estimate, shared by Series and Fit data
  display.py           display units, sign convention and reference electrode
  figures.py           publication figures (SVG, PNG, PDF)
  session.py           session file: every input saved to one YAML and loaded back
  restore.py           what a loaded session hands to Fit data
  manual_tab.py        the Manual tab
  about.py             About tab and citation notices
  common.py            constants and labels shared by the tabs
echemlab/              the library (no softpotato import anywhere since 2.0):
  api.py               the public Python API, the one module scripts should import
  params.py            simulation inputs in lab units, and their conversion to SI
  mechanism.py         general mechanisms in lab units, with an optional pH layer
  network.py           the reaction network and its compile step
  model_file.py        the reaction network as a saved file
  notation.py          a mechanism written as text, one reaction per line
  tables.py            a mechanism as three editable tables, and back
  scheme.py            a mechanism drawn as a reaction scheme (Graphviz DOT)
  sense.py             chemical-sense warnings for proton-coupled models
  lumping.py           fast first-order equilibria lumped into one species
  engine.py            one simulation of a solution model on the native core
  solution.py          echem-lab's native solver for species in solution
  grid.py              the native core's spatial grid (fixed and adaptive)
  programme.py         the core's programme of legs and its observations
  propagate.py         exact propagation of an affine leg (staircases)
  integrators.py       vendored mass-matrix Radau IIA
  bdf.py               vendored BDF with a Jacobian age cap
  integral_equation.py fixed-step integral-equation reference of an E couple
  rates.py             rate laws shared by the core and its blocks
  elements.py          series elements and R_u laws (CPE, R_u law, R_p)
  surface.py           voltammetry of redox species confined to the electrode
  layers.py            finite-rate surface layers as blocks of the native core
  films.py             finite films as blocks of the native core
  transport_films.py   the D(θ) finite film as a block of the native core
  mixed.py             a surface layer coupled to species in solution
  pulse.py             pulse techniques (NPV, DPV, SWV) compiled to legs
  analytical.py        Cottrell, Randles–Ševčík, microelectrode limits, Cottrell fit
  edge.py              the edge effect of a real disc against the 1D planar model
  convergence.py       rerun finer and say what moved
  series.py            one model over a range of one input: peaks or Cottrell line
  peaks.py             CV peak diagnostics
  pulse_peaks.py       peak of a DPV or SWV, measured or simulated
  deltaep.py           k⁰ / k_s from ΔE_p via simulated working curves
  peak_charge.py       peak charge and electroactive amount from a fit
  fit.py               global fit of sweeps, staircases and pulses; Cottrell fit of a CA
  background.py        a background the model does not contain, fitted with it
  start_values.py      suggested fit start values from the peak diagnostics
  config.py            fit.yaml, shared by the app and the batch runner
  batch.py             folder runner behind fit_folder.py
  calibrate.py         calibration line, LOD/LOQ, standard addition
  virtual_lod.py       a predicted (a-priori) limit of detection from a simulation
  noise.py             measurement-like noise added to a simulated current
  io.py                generic potentiostat text reader
  palmsens.py          PalmSens PSTrace session reader (.pssession)
  spelec.py            DropView SPELEC file reader (.exp)
  reference.py         reference electrodes and conversion between them
  literature.py        literature cases: cited models that reproduce a printed result
  provenance.py        JSON manifest of every exported simulation or fit
  limits.py            resource budgets of untrusted inputs, and the API's errors
  console.py           console output for the command-line tools on any code page
tests/                 engine vs closed-form limits, reader, fit round-trips, app smoke test
```
