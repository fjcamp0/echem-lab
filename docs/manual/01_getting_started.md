# 1. Getting started

This chapter will help you get echem-lab running on your computer
([1.1](#11-get-a-copy), [1.2](#12-first-start)). It covers what stays on your machine and
what uses the network ([1.3](#13-what-runs-locally)). It then tours the app page, one
paragraph per part: the three model kinds ([1.4](#14-the-three-model-kinds)), the sidebar
([1.5](#15-the-sidebar)) and the tabs ([1.6](#16-the-tabs)). [1.7](#17-where-to-go-next)
says where to go next.

## 1.1 Get a copy

echem-lab lives in a public repository on GitHub
(`https://github.com/fjcamp0/echem-lab`). Clone it with git:

```text
git clone https://github.com/fjcamp0/echem-lab.git
```

(or `git@github.com:fjcamp0/echem-lab.git` if you use SSH keys with GitHub).
Everything this manual mentions lives in the cloned `echem-lab/` folder.

With a clone, `git pull` updates your copy, and on macOS `start.command` also tells you
when it is out of date ([1.2](#12-first-start)). A folder copied without git also runs,
but you won't know when it is behind, and you'll have to check for updates yourself.

You do not need to install Python yourself. The launchers use
[uv](https://docs.astral.sh/uv/), which downloads the Python version the folder asks for
and the exact package versions pinned in `uv.lock`, so every machine computes with the
same libraries. If uv is missing, the launcher offers to install it.

## 1.2 First start

| System | Start the app | Update check |
|---|---|---|
| macOS | double-click `start.command` in Finder | yes |
| Windows | double-click `start.bat` | no |
| Linux, or any terminal | `./start.sh` from the `echem-lab` folder | no |

What happens, in order:

1. **uv.** If uv is not installed, the launcher says so and asks before installing it
   from astral.sh (`[Y/n]` on macOS and Linux, a `Y`/`N` choice on Windows). Answer no and
   it stops, so you can install uv by hand and start again.
2. **Dependencies.** The first start downloads Python and the dependencies; the window
   says that it *can take a few minutes*. Later starts reuse the folder's `.venv` and take
   a few seconds.
3. **The app.** Streamlit starts and opens the app in your browser. The terminal window
   shows the local address (by default `http://localhost:8501`) if you need to open it
   again.

To stop the app, close the terminal window or press Ctrl+C in it. On Windows, Ctrl+C can
hang at *Stopping...*; closing the window stops the app. Closing the browser tab alone
leaves the server running.

### The update check (macOS, `start.command`)

The app runs whatever is in your folder; nothing updates it behind your back. Before
starting, `start.command` asks GitHub whether your copy is behind and counts the commits
it lacks (a `git fetch`, which uploads none of your files and pushes nothing). It waits
8 s at most. What you may see:

- Nothing: your copy is up to date, or the check could not run (no git installed, or a
  folder that is not a clone). The app starts.
- `Could not reach GitHub to check for updates; starting this copy.` (or `Could not check
  GitHub for updates; starting this copy.`): offline, or GitHub refused. The app starts
  anyway.
- A framed message:

  ```text
  ==================================================================
   This copy of echem-lab is 3 commit(s) behind origin/main.
   The app will start, but it is not the latest version.
   To update, close this window, run in Terminal:
     cd /Users/you/echem-lab && git pull --ff-only
   and double-click start.command again.
  ==================================================================
  Press Enter to start this version anyway:
  ```

  Close the window and run the command it prints to update, or press Enter to use the
  version you have. If your copy has its own changes or commits, the message says
  instead to update by hand (commit or stash them, then `git pull`). The launcher never
  pulls by itself.
- `Note: this copy is on branch '<name>', not main.` or `Note: this copy is on a fixed
  commit or tag, not a branch: not checked for updates.`: you checked out something other
  than `main`. On a branch the check still runs against that branch's upstream.

`start.bat` and `start.sh` do not check. On Windows and Linux, update with `git pull` in
the repository folder from time to time. [CHANGELOG.md](../../CHANGELOG.md) says what
changed in each version; the About tab shows the version you are running.

## 1.3 What runs locally

- The server listens on `localhost` only: other computers on the network cannot open it.
- Files you upload in *Fit data* are read into memory on your computer and are not sent
  anywhere. Streamlit's usage statistics are switched off.
- The app saves none of your data or results by itself. Every export (curves,
  manifests, figures, `fit.yaml`, session files) is a browser download: save it in your
  project folder, not in the repository. (The libraries it uses may keep caches of their
  own, such as Matplotlib's font cache.)
- The network is used for: installing uv (once, if you agree), downloading Python and the
  dependencies (first start, and after an update that changes `uv.lock`), and, on macOS
  only, the update check of `start.command`.

## 1.4 The three model kinds

**Model**, under the page title, chooses what kind of system you describe. Each kind
keeps its own inputs when you switch to another and back.

- **Solution**, the default. Species diffuse in solution to a planar, spherical,
  hemispherical or cylindrical electrode. You set E, EC and EC′ in a quick form in the
  sidebar, and build anything else (ECE, EE, dopamine, square schemes, your own scheme) in
  the **mechanism builder**, which opens above the tabs ([chapter 4](04_mechanism_files.md)).
  CV, LSV and chronoamperometry. Everything runs on echem-lab's own native solver,
  second-order steps included. echem-lab was built on and validated against Soft Potato,
  the engine of 1.0, which 2.0 no longer runs
  ([3.2](03_simulate.md#engine-echem-labs-native-solver)).
- **Surface-confined.** Redox species confined to the electrode: an adsorbed layer or a
  drop-cast film (Laviron layers, Frumkin interactions, E⁰′ dispersion, chains such as
  Med (a generic mediator) ⇌ Med•+ ⇌ Med²⁺, a finite film, the 1e⁻/1H⁺ square scheme).
  The Med model was built and checked on tetrathiafulvalene (TTF), a compound cited in
  several papers, including Shaw, Marken & Bond (1996), Wooster et al. (2001) and
  Zhao & Luong (1993).
  Set in the sidebar's *Surface layer* group. Planar electrode; CV, LSV, a staircase, CA
  or chronocoulometry. echem-lab's own surface module simulates it, not Soft Potato.
- **Mixed surface–solution.** A surface layer (any of the surface laws above) or a finite
  film whose states exchange with species in solution at finite rates, or a layer beside a
  dissolved couple. Built above the tabs (layer couples and law, exchanges, Γ_max, and a
  copy of the mechanism builder for the solution side). Planar, spherical, hemispherical
  or cylindrical electrode; CV, LSV, a staircase, CA or chronocoulometry; on echem-lab's
  native solver ([chapter 13](13_mixed_models.md)).

[Chapter 3](03_simulate.md) explains each kind in full.

## 1.5 The sidebar

The sidebar holds the inputs in collapsible groups, in this order:

- **Chemistry** (solution) or **Surface layer** (surface): the mechanism and its
  constants. A mixed model has no such group: its form is above the tabs.
- **Electrode**: shape and size, for a solution model the uncompensated resistance R_u,
  and Simulate's **Capacitance** (none, C_dl or CPE).
- **Technique**: CV, LSV, their staircases, CA and chronocoulometry, and the pulse
  techniques (NPV, DPV, SWV, cyclic SWV), with their potentials and timing.
- **Numerics** (solution and mixed): the accuracy preset (Fast, Normal, Strict), a
  caption naming the solver and, for a solution model, the Fast equilibria choice.
- **Display: reference electrode, current sign, figures**: how plots are labelled and
  exported ([chapter 2](02_conventions.md)).
- **Session: save or load every input**: one YAML file with the model, the sidebar, the
  builder tables, Display and the choices made in *Fit data*, to continue later or to
  share ([chapter 7](07_traceability.md#74-the-session-file)). It does not hold your data
  files (only their names, sizes and SHA-256 hashes: you attach them again), results, or
  the settings of the Series tab and the ΔE_p panel.

A line under the title repeats the inputs that matter (model, electrode, programme,
engine), so you can collapse the sidebar and still see what the app computes.

## 1.6 The tabs

A solution or surface model gets five tabs; a mixed model has no Series tab yet. While a
mechanism is still incomplete, Simulate and Series flag what is missing; Fit data
still loads and inspects your data (steps 1 and 2) and says what the fit waits for
([5.2](05_fit_data.md#52-the-five-steps)).

- **Simulate** runs the model with the sidebar's inputs and plots the curve. Beside it, a
  *Sanity check* compares the result with the closed-form limit where one exists
  (Randles–Ševčík, Cottrell, steady state, the reversible layer peak), and for a solution
  model a *Concentration profile* shows each species against distance at any time of the
  run. For a solution model, *Check convergence* reruns finer and says whether anything
  you would report moves. Downloads: the curve (CSV) and its manifest (JSON), and for a
  solution or surface model a figure. [Chapter 3](03_simulate.md).
- **Series** runs the same model over a range of one input (scan rate, a concentration,
  k⁰, pH, …, up to 30 values), overlays the curves and plots the first-cycle peaks against
  v½, log v and so on, with the closed-form line where one applies. On a CV scan-rate
  series of a single couple without Marcus kinetics (planar E in solution, or one simple
  surface couple) it also estimates k⁰ (or k_s) from ΔE_p. [Chapter 6](06_series.md).
- **Fit data** fits the model to measured curves. For CV and LSV: one file, or several of
  the same system (a scan-rate or pH series) fitted together, with the shared constants
  common to all and C_dl per file, in numbered steps: *1 · Data*, *2 · Diagnose
  (optional)*, *3 · What to fit*, *4 · Fit*, *5 · Results*. Chronoamperometry has a
  shorter path (*1 · Data*, *2 · Fit (Cottrell)*, *3 · Results*) that fits D and a
  background to each file on its own. With no data of your own, *Load the synthetic
  scan-rate series* (CV) gives five simulated CVs to try it on. [Chapter 5](05_fit_data.md).
- **Manual** is this manual, read in the app: pick a chapter (in the order of the
  [index](index.md)) and it is drawn below. A link to another chapter switches to it and
  scrolls to the section; a link to a file of the repository outside the manual opens it
  on GitHub, in a new browser tab.
- **About** gives the version, who made echem-lab, how to cite it, the scope and limits,
  and the path of this manual on your computer.

Cite echem-lab for what you make here. A result computed with Soft Potato (none in 2.0; a
1.x manifest may record one) shows Soft Potato's own citation notice under it: cite Soft
Potato for that result too ([chapter 7](07_traceability.md#75-what-to-cite)).

## 1.7 Where to go next

- To simulate a scheme and understand the inputs: [chapter 2](02_conventions.md)
  (conventions), then [chapter 3](03_simulate.md) (Simulate).
- To describe a mechanism beyond E, EC and EC′: [chapter 4](04_mechanism_files.md).
- To fit your own curves: [chapter 5](05_fit_data.md). To vary one input and read peaks:
  [chapter 6](06_series.md).
- To keep track of what you did and what to cite: [chapter 7](07_traceability.md).
- When something does not behave: [chapter 9](09_troubleshooting.md).

The [index](index.md) lists every chapter.
