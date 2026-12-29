# 3. Simulate

The **Simulate** tab computes the current for the model, electrode and potential programme
you set, plots it, compares it with the closed-form results that apply, and lets you
download the curve, its manifest and a figure. This chapter says what each kind of model
represents, what the app asks for each, which solver runs it, and how to read what the
tab shows.

Where things are:

- **Model**, under the page title: *Solution*, *Surface-confined* or
  *Mixed surface–solution*. Each kind keeps its inputs when you switch to another and
  back. **Which model?**, beside it, opens [chapter 10](10_surface_models.md) in the
  Manual tab: which surface model to choose, and how to decide between candidates.
- **Define the mechanism**, beside Model on the row under the title: *Tables* (the forms
  this chapter describes) or *Text*, one reaction per line with the values listed under it;
  in Text the model kind follows the text ([3.1](#31-three-kinds-of-model), [4.6](04_mechanism_files.md#46-the-mechanism-as-text)).
- **The sidebar**, in collapsible groups: the chemistry (or the surface layer), the
  **Electrode**, the **Technique** and the **Numerics**. A solution model built from a
  template, and every mixed model, are set in forms above the tabs instead.
- **A one-line summary** under the title repeats the inputs that matter (model,
  electrode, programme, R_u, engine), so you can check them with the sidebar collapsed,
  for example:

  ```text
  E · Nernstian · planar disc r = 1.5 mm · CV 0.5 → -0.5 V at 0.1 V/s · echem-lab native
  ```

The sections: the three model kinds ([3.1](#31-three-kinds-of-model)), solution models
([3.2](#32-solution-models)), surface models ([3.3](#33-surface-confined-models)), mixed
models ([3.4](#34-mixed-surfacesolution-models)), techniques ([3.5](#35-techniques)), what
the Simulate tab shows ([3.6](#36-what-the-simulate-tab-shows)), Numerics and the
convergence check ([3.7](#37-numerics-presets-and-the-convergence-check)), and known gaps
([3.8](#38-known-gaps)).

## 3.1 Three kinds of model

| | Solution | Surface-confined | Mixed surface–solution |
|---|---|---|---|
| Represents | Species that diffuse to the electrode from the solution | A layer held on the electrode: adsorbed monolayer or drop-cast film | A layer under any of the four layer laws (Langmuir, Frumkin, dispersion, square scheme; [13.1](13_mixed_models.md#131-the-layer-laws)), or a finite film, whose states exchange with species in solution |
| Mechanism | E, EC, EC' in the sidebar; anything else in the mechanism builder ([ch. 4](04_mechanism_files.md)) | Regime and couples in the sidebar's **Surface layer** group | Layer, solution side and exchanges in the forms above the tabs |
| Electrode | Planar (disc or area), sphere, hemisphere, cylinder | Planar | Planar (disc or area), sphere, hemisphere, cylinder ([13.3](13_mixed_models.md#133-geometry)) |
| Techniques | CV, LSV, staircase CV/LSV, CA, chronocoulometry, NPV, DPV, SWV, cyclic SWV | CV, LSV, staircase CV/LSV, CA, chronocoulometry, NPV, DPV, SWV, cyclic SWV | CV, LSV, staircase CV/LSV, CA, chronocoulometry, NPV, DPV, SWV, cyclic SWV; a finite film CV and LSV only, and some layers are refused off a ramp ([13.4](13_mixed_models.md#134-what-is-refused)) |
| Solver | echem-lab's native solver | echem-lab's native solver, the layer as a boundary block (a few classes on their own integrator, [11.10](11_methods_references.md#1110-simulation-methods)) | echem-lab's native solver |
| Tabs | Simulate, Series, Fit data, Manual, About | Simulate, Series, Fit data, Manual, About | Simulate, Fit data, Manual, About (no Series yet) |

Any of the three can also be written as text: choose **Define the mechanism: Text**
beside **Model**. The phases in the text choose the model: all dissolved gives a solution
model, all `(ads)` or all `(film)` a surface model, dissolved with `(ads)` or `(film)` a
mixed one, and the **Model** control switches to it with a notice. The sidebar's Chemistry or Surface
layer group then only says that the text holds the mechanism; the electrode, technique
and numerics stay in the sidebar. Switching back to *Tables* fills the forms with the
text's mechanism and values. [Chapter 4](04_mechanism_files.md#46-the-mechanism-as-text)
gives the syntax.

While a builder mechanism or a mixed model is incomplete, or a surface combination is not
supported, Simulate and Series say what is missing instead of showing results; Fit data
keeps its data and diagnostics steps and blocks only the fit ([5.2](05_fit_data.md#52-the-five-steps)). A
quick-form value the solver refuses (for example no bulk concentration at all) is reported
inside the Simulate tab instead.

## 3.2 Solution models

### Choosing the mechanism

The first field of the sidebar's **Chemistry** group is **Mechanism**. Each entry has a
one-line description under the selector:

- **E**, **EC**, **EC'**: one redox couple, set in the sidebar (the *quick form*, below),
  with a small scheme drawn above the fields. EC: the species the electrode makes decays,
  first order, to an inactive product. EC': a substrate in excess turns that species back
  into the starting one (catalysis, pseudo-first order).
- **ECE**, **EE**, **Square scheme (1e⁻/1H⁺)**: generic schemes. Each opens the
  **mechanism builder** above the tabs on its template, with illustrative values (a small
  molecule in water, not a compound's) that run as loaded: replace them with yours. ECE:
  A + e⁻ ⇌ B, B → C, C + e⁻ ⇌ D. EE: two one-electron transfers in a
  row, A ⇌ B ⇌ C. Square scheme: Ox/Red and HOx/HRed joined by two protonations, one pKa
  following from the cycle.
- **EC₂**, **DISP**: two more schemes, with second-order chemistry. EC₂: A + e⁻ ⇌ B,
  2 B → B₂ (a radical dimerizes). DISP: A + e⁻ ⇌ B, B ⇌ C, and C takes its electron from
  B in solution, B + C → A + D (disproportionation; DISP1 and DISP2 are its two limits).
  Their k are rates of reaction: a paper's dimerization k defined by the loss of B is
  twice echem-lab's ([chapter 4](04_mechanism_files.md), 4.4.4 and 4.4.5).
- **Custom (builder)**: whatever the builder holds: a template you edited, or a mechanism
  file or fit.yaml you loaded there.

The selector lists schemes only, with illustrative constants. Published systems with the
paper's own values load from **Load literature case** at the top of the Simulate tab
([chapter 8](08_literature_cases.md)). A mechanism of one chemical system is not an entry: the
dopamine template (2e⁻/2H⁺ oxidations joined by a pH-gated cyclization) is the file
`examples/mechanisms/dopamine_template.yaml`, which you load into the builder under
*Custom (builder)*, and an entry of *Start from* in the mixed model's builder
([chapter 4](04_mechanism_files.md), 4.4.3). A mediator deposited as a solid that
dissolves as it is oxidised is a mixed system ([3.4](#34-mixed-surfacesolution-models)),
not an EE in solution. A session saved by echem-lab 1.1 with
the old entry *Dopamine (2e⁻/2H⁺, cyclization)* opens on *Custom (builder)* holding the
dopamine mechanism, and the loading notes say so.

The builder, its tables, its messages and its file format are the subject of
[chapter 4](04_mechanism_files.md). Each builder entry keeps its own tables: you can
leave a template for another entry and come back to your values. **Start again from the
template** throws them away.

The quick form and the builder describe the same kind of model. The quick form is shorter
for one couple, and only its models get the closed-form checks of
[3.6](#closed-form-checks).

### The quick form (E, EC, EC')

| Field | Unit | Notes |
|---|---|---|
| Electron transfer | — | *Nernstian*, *Butler–Volmer* or *Marcus–Hush–Chidsey*. |
| E⁰′ | V | Formal potential, against your reference electrode. |
| n | — | 1 to 4. |
| D_Ox, D_Red | cm²/s | Default 7.0e-06 for both. |
| c_Ox, c_Red | mM | Bulk concentrations. At least one must be above zero; the species present sets which way the wave goes. |
| k⁰ | cm/s | Butler–Volmer and Marcus–Hush–Chidsey only. |
| α | — | Butler–Volmer only, 0.05 to 0.95. |
| λ | eV | Marcus–Hush–Chidsey only, the reorganisation energy. Needs n = 1. |
| k_chem | s⁻¹ | EC and EC' only. EC: decay of the electrogenerated species. EC': the pseudo-first-order regeneration rate, k·c_Z* (the substrate's second-order constant times its bulk concentration). |

With Marcus–Hush–Chidsey the form adds a reminder: for couples in solution,
Butler–Volmer with α ≠ ½ often fits as well or better, because symmetric Marcus fixes
α = ½ at E⁰′ and λ is weakly determined by CVs at one temperature.

The temperature is in the Electrode group (**T, temperature (K)**, below).

### Electrode

**Geometry** is *planar*, *sphere*, *hemisphere* or *cylinder*.

- *planar*: **Shape** is *Disc (radius)*, with the radius in mm (default 1.5 mm, a 3 mm
  disc; the area πr² is shown under it), or *Other shape (area)*, with the geometric area
  in mm² for a band, square or printed pad. Give the radius when the electrode is a disc:
  the edge-effect estimate ([3.6](#edge-effect)) needs it.
- *sphere*, *hemisphere*: the radius in µm.
- *cylinder*: the radius in µm and the length in mm.

**R_u, uncompensated resistance (Ω)** follows: the measured value (EIS, positive
feedback), 0 for none. It applies to CV, LSV, CA, chronocoulometry, staircases and pulses;
the cases refused behind R_u are listed in [12.1](12_known_limitations.md#121-refused-combinations).
Loading a mechanism file in the builder sets this field to the file's R_u (0 if the file
names none); when that changes the field, the app says so once.

**T, temperature (K)** follows, 200 to 400 K (default 298.15 K = 25 °C). It enters F/RT
only: Nernst, the Butler–Volmer and Marcus–Hush–Chidsey exponents, the pH slope and the
cycle checks ([2.2](02_conventions.md#22-temperature)). D, k⁰, E⁰′, α, λ, k and pKa are
**not** converted: type their values at this temperature. Loading a mechanism file in the
builder sets the field to the file's `T_K` (298.15 if it names none). The limits are in
[12, *Temperature*](12_known_limitations.md#temperature-enters-frt-only).

**Capacitance (Simulate)** closes the group, in every model kind: *None*, *C_dl* (µF) or
*CPE* (Q and α). See [Capacitance in Simulate](#capacitance-in-simulate-c_dl-or-cpe).

### Engine: echem-lab's native solver

**echem-lab's native solver** (`echemlab/solution.py`) solves solution models: every
geometry, first-order, reversible and second-order chemical steps (protonation steps and
steps marked fast are converted to those, or held as algebraic rows, before the solver
sees them), with R_u built into its boundary condition: one run, no iteration. A caption
in the **Numerics** group says so:

```text
Runs on echem-lab native.
```

There is no Engine choice since echem-lab 2.0. echem-lab was built on and validated against
Soft Potato (Rodríguez, 2022), its engine up to 1.x and the 2.0-dev *Soft Potato
(cross-check)*; 2.0 no longer relies on it. The two agreed within 1e-4 of i_p on the
closed-form tests, and Soft Potato 3.4.2's curves are kept as frozen test fixtures. A
session or fit.yaml saved with `numerics.engine: softpotato` still loads, and runs on the
native solver (`auto`).

When the cell group refuses its values (see *The cell: an R_u law and R_p* below), the
caption says that Simulate and fits do not run, and the summary line adds `(Simulate and
fits: not run)`. Fits, series, the convergence check and manifests record the engine
that ran (`numerics.engine: native`). A fit.yaml written by the app names `native`; one
that says `auto`, names no engine, or names the retired `softpotato`, runs the same.
Soft Potato's citation notice, with its BibTeX, appears under a result only when Soft
Potato computed it, which no 2.0 result is
([chapter 7](07_traceability.md#75-what-to-cite) covers what to cite).

### Fast equilibria: lumped or algebraic rows

The **Fast equilibria** radio, under Engine in the **Numerics** group, says how the steps
marked fast ([chapter 4](04_mechanism_files.md), `fast`) run:

- **Lumped** (the default): the forms of each fast equilibrium merge into one species,
  split by K, with D_eff = Σ f_i·D_i. Fast and validated, but some mechanisms cannot be
  reduced this way, and the builder refuses them.
- **Algebraic rows**: every form keeps its own concentration and D, and each fast step is
  held at equilibrium (c_b = K·c_a) at every point of the mesh by an algebraic row. This
  runs on echem-lab's native solver (a caption says so), at about 1.7× the cost of a lumped
  run. On a mechanism lumping can reduce, the two
  agree within 1e-6 of i_p when the forms share one D. With unequal D the lumped run's
  mesh differs (its merged species has D_eff), and the two meet as the mesh is refined:
  7.2e-6 of i_p at the Normal mesh, 6.5e-7 at four times finer.

Algebraic rows run three kinds of mechanism that lumping refuses: Marcus kinetics on a
form of a fast equilibrium, parallel Butler–Volmer transfers between the same two groups
with unequal α, and a slower step between two forms of one fast group. With
Lumped chosen, the builder's refusal of such a mechanism ends with the option that runs
it:

```text
ET1: Marcus kinetics on a lumped form is not built (...); un-mark the fast step or use Butler–Volmer (lumping cannot reduce this; it runs with the fast steps as algebraic rows: numerics.equilibrium 'algebraic', in the app Numerics → Fast equilibria)
```

Neither form runs a closed loop of fast steps (leave one of them kinetic) or an electron
transfer between two forms of one fast equilibrium. Both refuse these, and the message
says so without naming the option.

The Λ screen of [Lumped equilibria](#lumped-equilibria) applies to both forms: each
assumes the equilibrium keeps up with the electrode. The choice changes nothing for a
mechanism without a step marked fast. It is greyed out, set to Lumped, wherever the native
solver is not offered. Fits, series, the convergence check, manifests (`numerics`, and
the rows' assumptions under `fast_equilibria`) and fit.yaml (`numerics.equilibrium:
algebraic`, written only when not lumped; a file without it reads as lumped) all follow
it, and a saved session restores it. A session saved before the option reads as Lumped.

### Spatial grid: fixed or adaptive (scripts and fit.yaml)

**What it is.** The native solver computes concentrations on a grid of points out from
the electrode. By default that grid is **fixed** before the run: its first step resolves
the thinnest layer the parameters predict (the electrode radius, each reaction layer
√(D/k), the first instant after a step), and the spacing then grows by 2 % per point. The
**adaptive** grid (echem-lab 2.0) does not trust that prediction alone. It makes a
quick first run on a coarser grid, looks at where the concentration profiles bend most
sharply (and where a chemical step runs fastest), and then runs again on a grid with a
dense patch from the electrode out past those places. The second run is the one you get.
Its grid stays fixed for the whole of that run.

**When to use it.** Use it for mechanisms whose structure you cannot place in advance: a
reaction front that moves into the solution (an EE couple with fast comproportionation,
mediated catalysis that consumes a substrate), or a model you have not seen run before.
The fixed grid passes its accuracy tests on every model echem-lab ships, so it stays the
default and the adaptive grid is opt-in. The adaptive grid is never coarser than
the fixed grid. Where the first run finds nothing to refine, it *is* the fixed grid and
gives the same result. Where it refines, it costs more: two runs and more grid points.
On the EE front of the acceptance tests it gave 757 to 970 points against the fixed
grid's 493 to 592, and took 1.5 to 2 times the wall time ([12.3](12_known_limitations.md#123-performance)).
Do not use it to make a run faster. Do not use it in a fit behind R_u, on a surface or a
mixed model: the fit refuses those ([12.1](12_known_limitations.md#121-refused-combinations)).

**How to use it.** The app does not offer it yet. In a script, set the field on the
numerics:

```python
from echemlab import engine
from echemlab.params import Numerics

sim = engine.run(model, electrode, wave, numerics=Numerics(grid="adaptive"))
sim.metadata["grid"]  # what the patch did
```

In a fit.yaml, write `grid: adaptive` under `numerics:`. A file without it, or with
`grid: fixed`, uses the fixed grid, and the fixed grid is never written. In a fit the
grid is planned once per base point and frozen for the perturbed runs of that point's
Jacobian, so its finite-difference columns see no grid noise. The manifest's `numerics`
records `grid: adaptive`, and the convergence check reruns the adaptive grid planned at
the finer mesh.

**Example.** The EE couple of Amatore et al. (2010, eqs. 2–4; the paper's Fig. 2 has equal
D), here with D_B = 4D (unequal D, which makes a real reaction front) and
k_f = 1e9 M⁻¹ s⁻¹ (Fig. 2d's value) (`tests/test_second_order_fronts.py`,
`ee(1e9, 4e-5)`), CV from 0.5 to −0.5 V at 1 V/s:

```text
fixed:     493 points, max error 2.7e-6 of i_p against a refine-8 Richardson reference
adaptive:  757 points (first run 220), patch ÷3.8 from the electrode to 36 µm,
           max error 9.5e-6 of i_p
sim.metadata["grid"] = {'policy': 'adaptive', 'plan': 'from a first run', 'nodes': 757,
  'first_run_nodes': 220, 'patched_first_run_nodes': 36, 'patch_edge_m': 3.6e-05,
  'patch_divide': 3.77}
```

**Source.** The patch is the dense patch followed by an expanding grid of Compton
et al. (2014, eq. 4.8, p. 76), with its edge X_s found from the first
run, and the uniform block of eq. 4.8 replaced by the first run's map compressed m-fold. Two quantities locate it. One is the curvature of each profile, which in the
pure-kinetic limit is the reaction rate, whose own curvature sets the truncation error
(Amatore et al., 2010, eqs. 5, 7, p. 1171). The other is the reaction-rate
criterion of Amatore et al. (2010, eq. 9, p. 1173: a step counts where
δ_max²·|R|/(D_min·c_ref) > 1, R the step's net rate; per step and with |R| is echem-lab's
reading, eq. 9 is printed per species and without the modulus). The weights on the
patched grid are Rudolph's box weights (Rudolph, 2004), the same as on the fixed grid.
The methods behind both grids, with their sources:
[11.10](11_methods_references.md#1110-simulation-methods).

### Pulse techniques: NPV, DPV, SWV and cyclic SWV

The **Technique** selector of every model kind (solution, surface, mixed) offers four
pulse techniques (Bard et al., 2022, ch. 8). Each runs on echem-lab's native core, one leg
per base, pulse or half-cycle:

| Technique | Each datum | x-axis |
|-----------|------------|--------|
| **NPV** | the sampled current of each pulse (see Sampling), every pulse from the common base E_base | the pulse potential |
| **DPV** | δi = i(pulse) − i(base) | the base potential |
| **SWV** | Δi = i_f − i_r; the plot overlays i_f, i_r and Δi | the tread |
| **Cyclic SWV** | as SWV; the staircase reverses at its last tread not past E_end and returns to E_start | the tread |

The fields: **E_start** and **E_end** (they share the sweep's fields, so switching keeps
the window), the step (**ΔE_step**, or **ΔE_s** for SWV), **t_pulse** (for SWV **t_p**,
each half-cycle, with f = 1/(2t_p) shown under it), **t_base** (NPV, DPV), **E_base**
(NPV), **ΔE_pulse** (DPV; it follows the scan direction unless **Pulse against the
scan** is ticked, which the manifest records) and **ΔE_sw, pulse height** (SWV). ΔE_sw
is Bard's ΔE_p: each half-cycle's height above or below the tread, half the
peak-to-peak. Instruments define their "amplitude" differently, some as the
peak-to-peak, so check your method before you copy its number. **Sampling** takes each
current as a point at the end of its leg or as the mean over the last **w** ms, the
same w for every leg. **Quiet time** adds a first leg at rest (E_base for NPV, E_start
otherwise). For SWV, **Fit residual** says what Fit data compares: Δi (the default), or
i_f and i_r stacked.

Currents keep the IUPAC sign, so a reduction reads a negative δi or Δi peak. To plot
cathodic currents up, set **Current sign on plots** in Display to cathodic positive. The
CSV, manifests and fits keep the IUPAC sign. For DPV, **Plot DPV against base +
ΔE_pulse/2** moves the plot's axis to the one some software uses; the data, the CSV and
a fit stay on the base potential.

A pulse plot has no closed-form check and no concentration profile: each datum is a
sample (NPV) or a difference of samples (DPV, SWV), each a point or a window, not one
instant of a ramp, and the closed forms are checked against the core in the test suite.
A Frumkin layer past g = 2 runs and shows its flag: the phase switch on a constant leg is
not validated. A scan above 2,500 legs is refused, and
so is a CPE ([chapter 12](12_known_limitations.md)). Series does not sweep pulse
variables yet.

#### Pulse peaks: E_p, i_p and W½ of a DPV or SWV

**What it is.** Under the sanity check of a DPV, SWV or cyclic SWV, the Simulate tab
shows a **Peak** table: the peak potential E_p, the peak current i_p and the full width at
half height W½ of the datum (δi or Δi), one row per sweep. The baseline is a straight line
fitted to two windows, one at each end of the sweep (2–15 % of the scan from each end), so
a sloping background is removed and the flat tails of a reversible peak cost nothing. It
reads the curve as exported, noise included, on the base-potential axis even when the
plot shows base + ΔE_pulse/2. For comparison, a caption gives what a reversible couple at
n = 1 would show with these settings (W½ and E_p − E₁/₂).
The same reader (`echemlab.pulse_peaks`) reads measured DPV or SWV data from a script.

**What the numbers mean.** For a reversible couple at planar diffusion:

- DPV, small pulse: W½ → 3.52 RT/nF, which Bard prints as 90.4, 45.2 and 30.1 mV for
  n = 1, 2 and 3 at 25 °C (the exact limit is 2 ln(3 + 2√2)·RT/nF = 90.6/n mV). A wider
  peak means a slower electron transfer, a following reaction, or a smaller n than you
  assumed. W½ grows with the pulse (99.1 mV at ΔE_pulse = 50 mV, n = 1).
- DPV, position: E_p = E₁/₂ − ΔE_pulse/2 on the base-potential axis, so E_p moves
  linearly with the pulse, slope −½ (on the base + ΔE_pulse/2 axis it stays at E₁/₂).
- SWV: the net peak sits at E₁/₂ (the discrete staircase moves it 0.5 mV past E₁/₂ in
  the scan direction at 50/10 mV, 1.0 mV at 25/10 mV (n = 1); the caption gives it); W½
  depends on nΔE_sw and nΔE_s, 125.8 mV at nΔE_sw = 50 mV and nΔE_s = 10 mV (Lovrić (2010)
  quotes 125 mV for this simple reaction; the 100 mV beside it on his p. 130 is an
  adsorbed reactant with a dissolved product, a different case), 101.0 mV at 25/10 mV.
- Cyclic SWV: two rows, `out` and `return`; the return peak has the opposite sign and,
  for a reversible couple, the same W½ and an E_p mirrored about E₁/₂ by the staircase
  shift (−0.49 and +0.49 mV at 50/10 mV).

**Signs.** i_p keeps the IUPAC sign. A DPV peak has the sign of its pulse: a reduction
scanned with a cathodic pulse reads negative, and a DPV with **Pulse against the scan**
reads a peak of the opposite sign to its scan. An SWV peak has the sign of its scan.

**When not to trust it.** The closed forms are for a reversible couple at planar diffusion.
A quasi-reversible or coupled system is meant to give other numbers, and how far they move
is what tells you about its kinetics or chemistry. If a baseline window falls on the peak,
if two peaks of similar size share the sweep, or if the datum does not fall to half height
on both sides before the scan ends (W½ is then blank), the row says so. Widen the scan if
the peak sits near an end. No peak is read for NPV, whose wave is a sigmoid. A fit of pulse
data does not show the table yet ([chapter 12](12_known_limitations.md)).

**From a script.** For measured data, give the x-axis (the base potential for DPV, the
tread for SWV), the datum and the technique; the sign comes from `pulse_V` (DPV), the
scan direction (SWV), or the data:

```python
import numpy as np
from echemlab import pulse_peaks

data = np.loadtxt("dpv.txt")  # columns: base potential (V), δi (A)
rows = pulse_peaks.measure(data[:, 0], data[:, 1], "DPV", pulse_V=-0.05, smooth_V=0.01)
print(rows[0]["Ep_V"], rows[0]["ip_A"], rows[0]["W_half_V"])
print(pulse_peaks.dpv_width(-0.05, n=1))  # reversible W½ at this pulse: 0.0991 V
```

`smooth_V` (V) is a Savitzky–Golay span for noisy data (0, the default, smooths nothing);
`spec=peaks.BaselineSpec(...)` changes the baseline (windows, `two_point`, `modpoly`,
`none`), as in Diagnose. For a simulated run, `pulse_peaks.measure_run(sim, wave)` takes
the result and its Waveform; `echemlab.api.simulate` returns the rows as
`result.pulse_peaks`. Across DPVs at several pulses, `pulse_peaks.ep_pulse_line(pulses,
Eps)` fits E_p against ΔE_pulse: a reversible couple gives slope −0.50 and the intercept
E₁/₂. Checked example: a reversible DPV at ΔE_pulse = −2 mV, 2 mV steps, reads
W½ = 90.5 mV (n = 1) and 45.4 mV (n = 2), and four pulses from −10 to −75 mV give a slope
of −0.499 (`tests/test_pulse_peaks.py`). Sources: Bard et al. (2022,
eqs. 8.4.7–8.4.10, pp. 373–374, and 8.5.3, p. 378); Lovrić (2010, p. 130)
([11.4](11_methods_references.md#114-peak-diagnostics-of-measured-data)).

### Chemical-sense warnings in square schemes

A square scheme runs with any numbers its fields accept, including some that no real
molecule in water could have: a pKa of 25, a protonation faster than H⁺ can reach its
base, an E⁰ the solvent would decompose long before. Such input is easy to type and hard
to spot in the curve it produces. echem-lab therefore checks each proton-coupled model
for values that make no chemical sense and says so in a yellow box under the form. The
box is guidance only: the model still runs, and echem-lab changes nothing.

**When it appears.** In the solution builder and the text form, for any mechanism with a
pH (a protonation step, a pKa or a transfer with H⁺), next to the other pH warnings; in
the surface sidebar and the mixed form, under the square's E⁰′ caption. A value still
to fill in (empty, NaN) raises no warning, so a template whose constants you have cleared
stays silent until you fill them in.

| Check | Warns when | Threshold | Source |
|---|---|---|---|
| pKa: a protonation's, given or deduced; a gated step's; a transfer's pKa Ox/Red bounds | outside −2…16 | `sense.PKA_WATER` | Levelling by water: H₃O⁺ (pKa ≈ −1.7) and H₂O (pKa ≈ 15.7) bound what water can show. Textbook values, not checked on a PDF |
| Protonation k_f (M⁻¹ s⁻¹) | above 10¹¹ | `sense.K_PROTONATION_MAX` | Diffusion-controlled proton transfer, 10¹⁰–10¹¹ M⁻¹ s⁻¹, the encounter limit for recombination (Eigen, 1964, p. 5 and Table 4, pp. 8–9). 10¹¹ is the top of that range, not a hard ceiling: Eigen's H⁺ + HO⁻ is 1.4 × 10¹¹ (Table 4a), a known faster case that the warning names and flags too; Bard et al. (2022, §3.5.4(g), p. 162): the pre-exponential factor anticipated for electron self-exchange, 10¹¹–10¹² M⁻¹ s⁻¹ |
| Deprotonation k_b = k_f·10^(−pKa) (s⁻¹) | above k_B·T/h (6.2 × 10¹² s⁻¹ at 25 °C) | `sense.k_first_order_max` | Transition-state rate with no barrier, Bard et al. (2022, §3.1.3, eq. 3.1.14, p. 125) |
| E⁰ (and a surface square's E⁰′ of HOx/HRed) | beyond −1.9…+1.6 V vs SCE by more than 0.5 V | `sense.WATER_WINDOW_SCE_V`, `sense.WINDOW_MARGIN_V` | Creager (2007, Fig. 3.2, p. 63): water at pH 0, 7 and 14 on Pt, Hg and C. **Indicative**: the real window depends on electrode, electrolyte and pH |
| pH of the run | outside 0–14 | `sense.PH_WATER` | The pH scale of dilute aqueous solutions |

The thresholds live in one place, `echemlab/sense.py`, as constants with these sources.
The E⁰ window is converted to the model's declared reference (SCE, Ag/AgCl, SHE, RHE at
the pH the E⁰ refers to, and the model's temperature); with no reference declared, E⁰ is
read as vs SHE, which the common references move by at most ~0.25 V, well inside the 0.5 V
margin. A protonation
step marked fast runs as an equilibrium, so its rate constant is not checked.

**How to read it.** Each line names the step (C1, ET2, *square kH_ox*…), the value, the
threshold it crossed and the source. A pKa that you left empty and the cycle deduced is
shown with its deduced value and the relation that produced it,
E⁰_H − E⁰ = (RT/F)·ln10·(pKa_red − pKa_ox) for a 1e⁻/1H⁺ square (Laviron, 1980, eq. 30).
That is usually where an unintended input shows: two E⁰ typed 1 V apart force the pKa
of HRed 17 units above that of HOx. Fix the E⁰ or the pKa you gave, not the deduced one.

**Example.** The square template with E⁰(Ox/Red) = 0 V, E⁰(HOx/HRed) = 1.0 V, pKa(HOx)
= 5, the pKa of HRed left empty and k = 10¹⁰ M⁻¹ s⁻¹ at pH 7 shows

```text
C2 (Red + H⁺ ⇌ HRed): pKa 21.9 (deduced from the cycle E⁰_H − E⁰ = (RT/F)·ln10·(pKa_red
− pKa_ox) for a 1e⁻/1H⁺ square; in general the cycle this step closes) lies outside
-2…16, the range water can show (levelling by water, …)
```

and runs. Lowering E⁰(HOx/HRed) to 0.2 V gives a deduced pKa of 8.4 and no warning.

**From a script.** `api.Model.notes` lists the same warnings for a loaded model, and a
run's `SimulationResult.metadata["sense_notes"]` lists them at the run's pH (chapter 14).
Library code can call `echemlab.sense.notes(model)` on a MechanismSpec, SurfaceModel or
MixedModel.

**Limits.** The checks assume water whenever a pH is set: echem-lab has no solvent field,
so in a non-aqueous medium with an apparent pH the pKa range and the window do not apply.
Simple E/EC/EC′ models and layers without a square are not checked.

### Reaction-network warnings

When a mechanism is complete, echem-lab compiles its reaction network and checks it for
four things a run accepts but you may not have meant, plus a note when the loop check
could not finish. Each finding appears as its own yellow box headed **Reaction network**
(a warning; the run is not stopped): just above *Mechanism complete* in the solution
builder, the text form and the solution side of the mixed form, and under the quick
form (E, EC, EC′) in the sidebar. The steps are named as in the lines under the scheme:
ET1, ET2… are the rows of the transfers table, C1, C2… the rows of the chemical steps (in
the quick form, C1 is its chemical step).

| Warning | Means | What to do |
|---|---|---|
| `<steps>: illegal loop (Bieniasz 1996a §3.1): the one-way step(s) <steps> all run the same way round a loop whose other steps have finite equilibrium constants, …` | Material can cycle round the loop for ever: detailed balance cannot hold (Bieniasz, 1996a, §3.1, eqs. 27–28, p. 38). A step without k_b, or with k_b = 0, counts as one-way | Ignore it if the one-way step is a kinetic approximation you meant (a step between couples whose E⁰ are far apart); otherwise give that step its k_b |
| `no positive conservation law: the network creates or destroys mass …` | Some step turns a species into nothing the model tracks (an inactive product) | Nothing, if intended; add the product as a species to keep the mass |
| `<step> duplicates <step>` | The same reaction twice | Remove one row, unless the two rows are meant as parallel paths |
| `<step>: irreversible with every reactant in the bulk, so the bulk is not stationary` | The bulk reacts before the sweep starts. The bulk judged is the one the run starts from, every reversible step at equilibrium: a reactant typed 0 that a reversible step makes from a bulk species (A ⇌ B, B → C) is in it | Start the reactant at 0 in the bulk, if nothing in the bulk makes it; otherwise make the step reversible, or accept a bulk that reacts |
| `<steps>: the loops through these one-way steps could not be checked (linear programme did not finish)` | The loop check gave up on these steps: nothing is known about their loops, legal or not | Nothing; check the loops through those steps by hand, or simplify the network |

The loops, duplicates and mass balance are judged on the mechanism as written, before
the pH is applied, with H⁺ counted: A + H⁺ ⇌ AH beside a one-way AH → A is no loop (the
proton taken up is not given back, as in EC′), although the network at the run's pH,
where H⁺ is folded into the rate constants, would look like one. The bulk is judged as
the run starts it, every reversible step at equilibrium at the run's pH. All of them
are judged on the values (k_b = 0 makes a step one-way), so they appear only once the
mechanism is complete. For a mixed model only the solution side is judged: the
exchanges with the layer are not compiled, so a loop or a loss of mass through the
layer is never warned. The warnings never change a run; every manifest of a run or fit
of the model lists them under `network_warnings` ([7.2](07_traceability.md#72-manifests)).
Example: the loop A ⇌ B (C1), B → C (C2), C ⇌ A (C3) beside a couple A + e⁻ ⇌ D, with
only A in the bulk, gives two boxes:
`C1/C2/C3: illegal loop (…): the one-way step(s) C2 all run the same way round a loop …`
and `C2: irreversible with every reactant in the bulk, …` (the run starts from A = B = C
= 1/3 mM, so B → C runs at once). From a script: `MechanismSpec.network_warnings()`, or
`echemlab.provenance.network_warnings(model)` for any model (a surface model has none).

## 3.3 Surface-confined models

A surface model is a redox layer held on the electrode: nothing diffuses from the
solution. You set it in the sidebar's **Surface layer** group, in this order:

1. **Regime**, one of the five below.
2. **Couples in the chain**, 1 to 3 (not offered for Frumkin and the square scheme, which
   take one couple): couple j oxidises S(j−1) to Sj, so 2 couples is Med ⇌ Med•+ ⇌ Med²⁺
   on the surface.
3. **Electron transfer**, shared by every couple: *Nernstian*, *Butler–Volmer (finite
   k_s)* or *Marcus–Hush–Chidsey (finite k_s, λ)*. Marcus–Hush–Chidsey (Weber & Creager,
   1994) takes one-electron couples on a Langmuir layer, with or without E⁰′ dispersion;
   k_s is the rate at E⁰′, and the rate levels off beyond an overpotential of about λ.
   In a finite film the rate acts at the electrode/film boundary (Andrieux & Savéant,
   1980): see the film below.
4. The numbers the chosen regime and kinetics need, and only those:
   **Γ_T (mol/cm²)**, the total surface coverage; for each couple **E⁰′ (V)**, and with
   finite kinetics **k_s (s⁻¹)** and **α** (Butler–Volmer) or **λ, reorganisation energy
   (eV)** (Marcus); plus the regime's own fields, in the table below.
5. **T (K)**, 200 to 400 K (default 298.15).
6. **R_u, uncompensated resistance (Ω)**.
7. For the square scheme, **pH (at the surface)**.

The **Electrode** group holds the disc radius or area and Simulate's **Capacitance**
([Capacitance in Simulate](#capacitance-in-simulate-c_dl-or-cpe)).

Every couple in the sidebar form has n = 1: the form has no n field.

| Regime | What it represents | Its own fields | Limits |
|---|---|---|---|
| Langmuir layer | Ideal adsorbed layer: no interactions between molecules, one E⁰′ per couple (Laviron, 1979) | none | — |
| Frumkin interactions (one couple) | Lateral interactions between adsorbed molecules; past νGθ_T = 2, a phase transition (mean field) | β·θ_T, γ·θ_T, λ·θ_T, μ·θ_T | One couple; not with Marcus kinetics; νGθ_T at most 1.99 with a Nernstian couple; with Butler–Volmer kinetics up to 10 |
| Gaussian E⁰′ dispersion | A layer whose E⁰′ is spread by a Gaussian of width σ (heterogeneous sites) | σ(E⁰′) (V) | Not with interactions |
| Finite film (Aoki) | A film of finite thickness through which charge diffuses, τ = d²/D_ct, with a Nernstian, Butler–Volmer or Marcus boundary at the electrode | τ = d²/D_ct (s); with finite kinetics k_s = k⁰/d (s⁻¹) | No interactions, dispersion or square scheme |
| 1e⁻/1H⁺ square scheme (Laviron, 1980) | Ox/Red and HOx/HRed on the surface, joined by two protonations | pKa of HOx, pKa of HRed; with finite kinetics also k_s and α of HOx/HRed and the two k_H (M⁻¹ s⁻¹) | One one-electron couple; not with Marcus kinetics; either every rate (both k_s, both k_H) finite or every one infinite; pH and both pKa in −20 to 40 (the sidebar's pH field takes −2 to 16) |

**The finite film with kinetics.** With *Butler–Volmer* or *Marcus* the film's
electron transfer happens at the electrode/film boundary only; charge then moves through
the film by diffusion, as in the Nernstian film. The sidebar asks for **k_s = k⁰/d
(s⁻¹)**, the boundary rate constant k⁰ (cm/s) divided by the film thickness d (cm), so a
fit.yaml written for a film keeps its keys and a Nernstian film is the limit k_s → ∞.
Under the fields the sidebar gives **κ = k_s·τ**, the boundary rate against transport
through the film: when κ is well above the sweep's w = nfvτ (and √w), the boundary is in
equilibrium and the film behaves as the Nernstian one. A Nernstian film shows no κ.

When a film's ΔE_p does not close at slow scan rates, the cause is either the boundary
(finite k_s) or R_u. The film with kinetics lets a fit tell the two apart, but they are
strongly correlated, so give R_u from impedance when you can.

Frumkin shows the combined interaction parameter under its fields:

```text
νGθ_T = λ − γ − μ + β = 0.5 (> 0 attraction, < 0 repulsion; 2 is the critical point). Up to 1.99 with a Nernstian couple; past 2 with finite k_s, up to 10: a phase transition (mean field). Reversible data identify only νGθ_T and sθ_T.
```

**Past νGθ_T = 2: a phase transition.** Above the critical point (Laviron, 1974) the
attraction is strong enough for the layer to separate into an oxidised and a reduced
phase (a miscibility gap: Scholz et al., 2005, §5.11.6). The isotherm then has two
metastable branches, and a sweep stays on its branch until the branch ends at a
spinodal, where the layer converts in a jump. The two jumps are held apart by the
slow-scan hysteresis W₀ = 2|φ(u_s)|·RT/nF, which does not depend on the scan rate: 21,
55, 93, 134, 177 and 221 mV for νGθ_T = 3 to 8 at 25 °C. Each jump lags its spinodal by
a delay that grows as (v/k_s)^⅔, so ΔE_p is W₀ at slow scans and widens slowly with v.
With β = λ = 3.5 (νGθ_T = 7) the model gives peaks about 180 mV apart that barely move
with the scan rate: a deposited film whose peak separation stays wide and nearly constant
at slow scans can be read this way, where R_u or slow kinetics would make it close as v
falls. For such a model the caption reads, for example:

```text
νGθ_T = λ − γ − μ + β = 7: phase transition (mean field). Slow-scan hysteresis 177 mV, the spinodals at -0.088 and 0.088 V; each jump lags its spinodal more as v/k_s grows. The current is averaged over each output interval.
```

Three limits come with it. A Nernstian couple past νGθ_T = 1.99 is refused (the jump
needs finite kinetics): give k_s. νGθ_T above 10 is refused (W₀ above 0.31 V per
electron). R_u > 0 past 1.99 is refused for now: set R_u to 0. A scan that starts inside
the bistable window must start on the reactant side of its centre E_c; otherwise the page
says `the scan starts inside the bistable window (…) on the product side of its centre`
and asks you to move E_start. The example `examples/synthetic_frumkin_phase_series/`
holds three CVs of such a layer (νGθ_T = 7, k_s = 1e3 s⁻¹) and its fit.yaml.

**The current of a surface layer** is the average over each output interval: the charge
the layer passed between the midpoints of neighbouring points, divided by the time
between them, not the current at the point itself. A jump past νGθ_T = 2 is often far
narrower than the spacing between points, and a sampled current would miss it or catch
it at random; the average keeps the charge of every interval exactly, which is what a
charge- or current-integrating potentiostat records. This holds for every surface layer:
Langmuir, Frumkin at any νGθ_T, chains, dispersion, the square scheme and the film,
Nernstian or with a Butler–Volmer or Marcus boundary (whose charge is the integral of its
profile), so the curve does not change definition when an interaction coefficient leaves 0.
Intervals narrower than 10 pV of sweep are widened to 10 pV (below that rounding, not the
layer, decides the charge).

The square scheme shows the E⁰′ of the protonated couple that the thermodynamic cycle
fixes (Laviron, 1980, eq. 30) and the apparent E_r at the chosen pH (eq. 41). The pH is an
input, not a fitted value; in Fit data each file takes the pH in its name.

**R_u on the surface.** Simulate charges no double layer unless the Electrode group's
**Capacitance** adds a C_dl or a CPE
([Capacitance in Simulate](#capacitance-in-simulate-c_dl-or-cpe)). Behind R_u, for a
single couple outside the square scheme, the tab gives Roullier & Laviron's (1983)
λ = (nF/RT)·Q₀·v·R_u; λ ≈ 0.01 V already separates the peaks by 10.8 mV at the smallest
μ = v·C·R_u of the paper's table, 0.25 mV (Roullier & Laviron, 1983, Table 2, p. 196).
For a film this is the thin-film limit.

**The solver engine.** echem-lab's native solver, with the layer as a boundary block; a
repulsive Frumkin layer, some layers behind R_u and some D(θ) films still run on their own
integrator in `surface.py`, and a reversible layer without R_u has a closed form
([11.10](11_methods_references.md#1110-simulation-methods)). Surface models have no
Numerics group and no engine choice, and the Simulate tab offers no convergence check for
them.

A combination the solver does not support stops the page with
`Surface model not supported: <reason>` and the reason from the list above, for example
`Surface model not supported: Marcus kinetics is not combined with Frumkin interactions`.
Change the regime or the kinetics in the sidebar.

## 3.4 Mixed surface–solution models

### What it is for

A mixed model puts a surface layer and species in solution on the same electrode, behind
one R_u, and lets surface states and dissolved species exchange material at finite rates.
The layer follows any law a surface model does (Langmuir, Frumkin interactions, E⁰′
dispersion, the square scheme, Butler–Volmer or Marcus couples), or is a finite film;
[chapter 13](13_mixed_models.md) is the reference for each law, the electrode shapes,
what is refused and how the solver was checked. An exchange follows

```text
dΓ/dt = k_ads·c(0)·(Γ_max − ΣΓ) − k_des·Γ
```

where c(0) is the dissolved species' concentration at the electrode. Use it when
material crosses between the electrode and the solution during the scan:

- **A deposited layer that dissolves.** A drop-cast Med film is oxidised to Med•+, which
  leaves for the solution, where it can be oxidised again to Med²⁺. The mixed model was
  built for this case: neither the solution model (an EE: everything dissolved from the
  start) nor the surface model (two couples in a chain: nothing ever leaves) describes
  it. The Med model was built and checked on tetrathiafulvalene (TTF), the compound of
  the cited papers (Shaw, Marken & Bond, 1996; Wooster et al., 2001; Zhao & Luong, 1993).
- **A dissolved species that adsorbs** before or after it reacts (uptake, k_ads > 0, with
  site blocking).
- **Parallel couples**: the same couple adsorbed and dissolved, with no exchange.
- **A finite film that loses material** (see *A finite film that loses material* below):
  a thick redox film whose charge moves by diffusion (the surface model's finite film,
  3.3) and whose states leave through its outer face, as Med²⁺ leaves a Med film past
  the second wave, so the charge falls from cycle to cycle.

An exchange carries no charge: only electron transfers make current.

### The forms above the tabs

The sidebar holds only the **Electrode** (planar, as an area or a disc radius, or a
sphere, hemisphere or cylinder: [13.3](13_mixed_models.md#133-geometry); and Simulate's
**Capacitance**), the **Technique** (CV, LSV, a staircase, CA or chronocoulometry) and the
**Numerics** preset. You set the model in three groups above the tabs:

1. **Mixed model: layer and exchanges.** **Load a mixed model (.yaml; from a fit.yaml,
   its model and electrode)** fills every part of the model at once. A fit.yaml's
   waveform, capacitance and fit choices load only through the sidebar's *Session: save
   or load every input*. Then:
   - **Surface side**: **Langmuir layer** (the default, and what every file without
     `tau_film_s` holds) or **Finite film (Aoki)**. A film asks for **τ = d²/D_ct (s)** in
     place of site blocking, and names its table **Film couples** (see *A finite film
     that loses material* below).
   - **Layer couples**, one row per couple Sj−1 ⇌ Sj + n e⁻: E⁰′ (V), n (1 to 4), k_s
     (s⁻¹), α and λ (eV); a λ makes the couple Marcus–Hush–Chidsey, an empty λ is
     Butler–Volmer. An empty k_s is a reversible couple, run as Butler–Volmer at
     k_s = 1.0e+06 s⁻¹. Leave k_s empty in every row or fill it in every row: a chain
     mixing the two is refused (*mixed reversible and finite-ks couples are not
     supported …*).
   - **Γ_T at the start (mol/cm²)**: the layer's initial amount, split by Nernst at
     E_start. A state exchanging with a species absent from the bulk starts empty, and
     its share goes to the other states (if every state exchanges with such a species,
     the Nernst split is kept).
   - **Site blocking (Γ_max)**: on, uptake needs free sites, Γ_max − ΣΓ, and you give
     **Γ_max (mol/cm²)**; off, there is no site limit, which the app accepts for pure
     release only (k_ads = 0).
   - **R_u, uncompensated resistance (Ω)**: one for the whole cell. The layer, the
     solution and C_dl all see E − i·R_u, solved together with everything else (no
     iteration).
   - **T, temperature (K)**: one for the whole cell, the layer's and the solution's
     (200 to 400 K, default 298.15). As everywhere, it enters F/RT only
     ([2.2](02_conventions.md#22-temperature)).
   - **Layer law** (a layer only, not a film): *Langmuir layer* (the default), *Frumkin
     interactions* (β·θ_T, γ·θ_T, λ·θ_T, μ·θ_T, with the νGθ_T caption), *Gaussian E⁰′
     dispersion* (σ(E⁰′)) or the *1e⁻/1H⁺ square scheme* (the surface pH, both pKa, and
     with kinetic couples k_s and α of HOx/HRed and both k_H). The fields are the
     surface sidebar's (3.3); [13.1](13_mixed_models.md#131-the-layer-laws) says what
     each does to the exchanges. A square has four states, S0 Red, S1 Ox, S2 HRed and
     S3 HOx, and the exchanges' state list offers all four.
2. **Mixed model: solution side (mechanism builder).** A second copy of the builder of
   [chapter 4](04_mechanism_files.md), with its own **Start from** template list and
   **Load template** button, kept apart from the solution model's builder. Every bulk
   concentration may be 0 here: the material can all start on the electrode. An R_u in a
   file loaded here is not used (the caption says so): set the mixed model's own.
3. **Mixed model: exchanges**, one row per exchange: the surface **state** (S0, S1, …),
   the dissolved **species**, **k_ads (M⁻¹ s⁻¹)** and **k_des (s⁻¹)**. An empty or zero
   k_ads is pure release. Below it, **Dissolution of solid states**, one row per solid
   state that dissolves at its solubility (see *Dissolution of a solid* below): the
   **state**, the dissolved **species**, the **law** (`solubility` or `ksp`), **k_dis
   (cm/s)**, then **S₀ (mM)** for `solubility`, or **Ksp (M^(1+ν))**, **counter-ion
   (mM)** and **ν** (empty: 1) for `ksp`, and **reprecipitate**. The cells of the other
   law are ignored, so switching the law back keeps them.

When everything is filled in, the form says `Mixed model complete: <description>` and
offers **Save mixed model (.yaml)**. Until then it lists what is missing, or says
`Mixed model not supported: <reason>`.

### Example: a Med film that dissolves

The layer starts as Med (S0). Couple 1 oxidises it to Med•+ (S1); exchange X1 releases S1
to the solution as `Medp`, where the solution side oxidises it to `Med2p`. The solution
starts empty. **Save mixed model (.yaml)** writes this file for it, and **Load a mixed
model** reads it back. The numbers are round placeholders that show the format, not
literature values for any real mediator:

```yaml
# manual: mixed
# echem-lab mixed surface–solution model. Load it in the app's mixed-model form.
# Units: D cm²/s, c mM, E0 V, k0 cm/s, ks_s s⁻¹, Γ mol/cm², k_ads M⁻¹ s⁻¹,
# k_des s⁻¹, Ru Ω. ks_s .inf = reversible couple.
schema: 2
mixed:
  solution:
    name: Med+ in solution
    species:
    - name: Medp
      D_cm2_s: 1.0e-05
      c_mM: 0.0
    - name: Med2p
      D_cm2_s: 1.0e-05
      c_mM: 0.0
    transfers:
    - ox: Med2p
      red: Medp
      E0: 0.75
      n: 1
      k0_cm_s: 1.0e-02
      alpha: 0.5
      protons: 0
    chemistry: []
    pH: null
    pH_ref: 0.0
    notes: ''
  surface:
    couples:
    - E0: 0.35
      n: 1
      ks_s: 10.0
      alpha: 0.5
    Gamma_mol_cm2: 1.0e-09
    beta: 0.0
    gamma: 0.0
    lam: 0.0
    mu: 0.0
    sigma_E0_V: 0.0
    tau_film_s: null
    T_K: 298.15
  exchanges:
  - state: 1
    species: Medp
    k_ads_M_s: 0.0
    k_des_s: 1.0
  Gamma_max_mol_cm2: null
  Ru_ohm: 0.0
```

`solution` is a mechanism in the format of [chapter 4](04_mechanism_files.md) (without
`Ru_ohm`); `surface` is the layer; `Gamma_max_mol_cm2: null` is no site blocking;
`state: 1` is S1. The same keys can be written in flow style, `{name: Medp, D_cm2_s:
1.0e-05, c_mM: 0.0}`. Turning the release into uptake (k_ads > 0) without site blocking
is refused when the file loads:

```yaml
# manual: mixed error: X1: uptake (k_ads > 0) needs Gamma_max
schema: 2
mixed:
  solution:
    name: Med+ in solution
    species:
    - {name: Medp, D_cm2_s: 1.0e-05, c_mM: 0.0}
    - {name: Med2p, D_cm2_s: 1.0e-05, c_mM: 0.0}
    transfers:
    - {ox: Med2p, red: Medp, E0: 0.75, n: 1, k0_cm_s: 1.0e-02, alpha: 0.5}
  surface:
    couples:
    - {E0: 0.35, n: 1, ks_s: 10.0, alpha: 0.5}
    Gamma_mol_cm2: 1.0e-09
  exchanges:
  - {state: 1, species: Medp, k_ads_M_s: 1.0e+05, k_des_s: 1.0}
```

Give `Gamma_max_mol_cm2` a value (at least `Gamma_mol_cm2`), or set `k_ads_M_s` back to 0.

### A finite film that loses material

With **Surface side** on **Finite film (Aoki)** the surface is the finite film of 3.3: a
film of thickness d through which charge diffuses with D_ct, τ = d²/D_ct, with the
electrode at one face and the solution at the other. Here every state of the film, and
the room it leaves, diffuses with the same D_ct, and material leaves only through the
outer face, where the solution's semi-infinite diffusion starts. The film then empties
from outside in, and the inside refills the face.

- A **release** (a row of the exchanges table) takes a state out at k_des·Γ_T0·x_j(1),
  x_j(1) the state's fraction at the outer face and Γ_T0 the film's starting amount:
  k_des keeps its unit (s⁻¹) and, in a thin film, its layer meaning. k_ads must stay
  empty or 0: a film only releases.
- A **dissolution** (a row of the dissolutions table) dissolves a state at
  k_dis·(S₀·x_j(1) − c(0)). In a film the state is one component of a mixed phase, so
  its activity is its fraction at the face, not 1 as for the solid of a layer;
  **reprecipitate** is refused.
- **Site blocking** is not offered (a film has no Γ_max), and Marcus kinetics, Frumkin
  interactions and E⁰′ dispersion are refused as on the layer. An empty k_s is the
  Nernstian film (exact), not Butler–Volmer at 10⁶ s⁻¹; a filled k_s is k⁰/d, as in 3.3.
- The solution's own electron transfers run at x = 0 as on a bare electrode, and the
  film is taken as thin against the solution's diffusion layer.

The Damköhler number of each exchange, Da = k_des·τ for a release or k_dis·S₀·τ/Γ_T0 for
a dissolution, compares the loss with transport across the film: Da ≪ 1, the film stays
uniform as it empties; Da ≫ 1, the loss is limited by transport to the face. Simulate and
the fit card show it. Fit keys: `ads.S.tau_film` (shown as *film: τ = d²/D_ct (s)*)
joins `ads.S.Gamma` and the couples' keys; the exchanges keep theirs. A two-couple chain
film releasing S2 to an electro-inactive species `P`:

```yaml
# manual: mixed
schema: 2
mixed:
  solution:
    name: released P
    species:
    - {name: P, D_cm2_s: 6.6e-06, c_mM: 0.0}
    - {name: Q, D_cm2_s: 6.6e-06, c_mM: 0.0}
    transfers:
    - {ox: P, red: Q, E0: -0.8, n: 1, k0_cm_s: null, alpha: 0.5}
  surface:
    couples:
    - {E0: 0.18, n: 1, ks_s: .inf, alpha: 0.5}
    - {E0: 0.52, n: 1, ks_s: .inf, alpha: 0.5}
    Gamma_mol_cm2: 2.0e-09
    tau_film_s: 1.0
  exchanges:
  - {state: 2, species: P, k_ads_M_s: 0.0, k_des_s: 0.03}
```

Uptake into a film is refused when the file loads:

```yaml
# manual: mixed error: X1: a finite film only releases (k_ads = 0)
schema: 2
mixed:
  solution:
    name: released P
    species:
    - {name: P, D_cm2_s: 6.6e-06, c_mM: 0.0}
    - {name: Q, D_cm2_s: 6.6e-06, c_mM: 0.0}
    transfers:
    - {ox: P, red: Q, E0: -0.8, n: 1, k0_cm_s: null, alpha: 0.5}
  surface:
    couples:
    - {E0: 0.18, n: 1, ks_s: .inf, alpha: 0.5}
    Gamma_mol_cm2: 2.0e-09
    tau_film_s: 1.0
  exchanges:
  - {state: 1, species: P, k_ads_M_s: 1.0e+03, k_des_s: 0.03}
  Gamma_max_mol_cm2: null
```

The example folder `examples/synthetic_film_dissolution_series` holds three multi-cycle
CVs of this film (three cycles at 50, 100 and 200 mV/s, the charge falling cycle by
cycle) and its fit.yaml. **Fit data** fits the first cycle of each file only; to fit
every cycle at once, as the loss needs, run `fit_folder.py` with that fit.yaml (chapter
5, *Multi-cycle files in fit_folder.py*); its README gives the true values and what the
fit returns.

### Dissolution of a solid

A Langmuir exchange releases a state in proportion to its amount, k_des·Γ. A solid does
not dissolve that way: its activity is 1 however much is left, so it dissolves at a rate
set by how far the solution at the electrode is from saturation (Noyes & Whitney, 1897):

r = k_dis·(S₀ − c(0))

in mol per area per time, with c(0) the dissolved species' concentration at the
electrode and S₀ its solubility. k_dis (cm/s) is a mass-transfer-like constant. The rate
stops when c(0) reaches S₀, and it is switched off smoothly (over the last millionth of
the layer's starting amount) once the solid is gone. With **reprecipitate** on, c(0)
above S₀ grows the solid back, onto solid that is still there (no nucleation); the app
then needs **Site blocking** off. Without it, c(0) above S₀ does nothing (it can happen
when another reaction makes the dissolved species at the electrode, for example Med⁺
reduced in solution).

For a salt M Xν whose counter-ion X is a buffer anion in large excess, law `ksp` takes
the solubility product and the counter-ion's concentration instead of S₀:
S₀ = Ksp / c_Xν. The same state is both the solid and the reduced form of the layer's
couple: a phenomenological film model, not a thermodynamically complete one.

In a file, a dissolution is an entry of `exchanges:` with `kind: solubility` or
`kind: ksp`; an entry without `kind` is a Langmuir exchange, as before. Fit keys:
`X<j>.k_dis` and `X<j>.S0` (or `X<j>.Ksp`), numbered with the exchanges. The form
numbers the exchanges table first, then the dissolutions. In this example Med (solubility
≈ 5 µM in water, Zhao & Luong, 1993) dissolves from S0 while S1 releases Med⁺; the E⁰, D
and rate-constant values are illustrative, not taken from that paper:

```yaml
# manual: mixed
schema: 2
mixed:
  solution:
    name: Med in solution
    species:
    - {name: Med, D_cm2_s: 6.9e-06, c_mM: 0.0}
    - {name: Medp, D_cm2_s: 6.6e-06, c_mM: 0.0}
    - {name: Med2p, D_cm2_s: 6.6e-06, c_mM: 0.0}
    transfers:
    - {ox: Medp, red: Med, E0: 0.21, n: 1, k0_cm_s: 5.0e-03, alpha: 0.5}
    - {ox: Med2p, red: Medp, E0: 0.415, n: 1, k0_cm_s: 5.0e-03, alpha: 0.5}
  surface:
    couples:
    - {E0: 0.17, n: 1, ks_s: 5.0, alpha: 0.5}
    Gamma_mol_cm2: 1.0e-09
  exchanges:
  - {state: 1, species: Medp, k_ads_M_s: 0.0, k_des_s: 0.05}
  - {state: 0, species: Med, kind: solubility, k_dis_cm_s: 1.0e-02, S0_mM: 5.0e-03}
```

A key of the other law is refused when the file loads:

```yaml
# manual: mixed error: X2: Ksp and counter_mM belong to kind 'ksp'
schema: 2
mixed:
  solution:
    name: Med in solution
    species:
    - {name: Med, D_cm2_s: 6.9e-06, c_mM: 0.0}
    - {name: Medp, D_cm2_s: 6.6e-06, c_mM: 0.0}
    transfers:
    - {ox: Medp, red: Med, E0: 0.21, n: 1, k0_cm_s: 5.0e-03, alpha: 0.5}
  surface:
    couples:
    - {E0: 0.17, n: 1, ks_s: 5.0, alpha: 0.5}
    Gamma_mol_cm2: 1.0e-09
  exchanges:
  - {state: 1, species: Medp, k_ads_M_s: 0.0, k_des_s: 0.05}
  - {state: 0, species: Med, kind: solubility, k_dis_cm_s: 1.0e-02, S0_mM: 5.0e-03,
     Ksp: 1.0e-07}
```

### Current limits

The layer takes every surface law, on every electrode shape the sidebar offers
([chapter 13](13_mixed_models.md)). What a mixed model still refuses, with the message in
brackets:

- in the layer: repulsive Frumkin interactions (*repulsive Frumkin interactions (νGθ_T =
  … < 0) in a mixed model … not yet planned*); an uptake that would take νGθ_T·Γ_max/Γ_T
  past 10, or past 1.99 with a reversible couple (*uptake onto Gamma_max = …·Gamma takes
  νGθ_T to …*); Frumkin interactions with reprecipitation onto a Henry layer (*Frumkin
  interactions with reprecipitation onto a Henry layer (no Gamma_max) …*); and the
  surface model's own combinations (3.3), such as Marcus with Frumkin or the square
  ([13.4](13_mixed_models.md#134-what-is-refused));
- on a finite film: Marcus couples (*a finite film in a mixed model takes Butler–Volmer
  couples*), uptake (*a finite film only releases (k_ads = 0) …*), Γ_max (*a finite film
  in a mixed model takes no Gamma_max*) and reprecipitation (*reprecipitation onto a
  finite film is not modelled …*), and a film with two diffusion coefficients (*a film in
  a mixed model takes one D_ct: tau_ratio must be 1*); a film also runs CV and LSV only
  (*a finite film in a mixed model runs ramps only for now …*);
- off a ramp (a staircase, CA or chronocoulometry), two layer classes the surface model
  refuses there too (*… of this mixed model: … not yet planned: …*): a reversible couple
  (k_s = ∞) behind R_u, and, behind R_u with C_dl = 0, a feedback K = R_u·k_s·C_ads past
  10⁴ ([13.4](13_mixed_models.md#134-what-is-refused));
- a pH-dependent solution side, so the Dopamine and Square scheme templates (*pH-dependent
  solution mechanisms are not built into mixed models*); the layer's own square scheme is
  allowed;
- second-order, dimerization or disproportionation steps in solution (*the native engine
  takes first-order and reversible steps only*), and steps marked fast (*fast (lumped)
  equilibria are not built into mixed models: unmark the step and give its rates*);
- infinite exchange rates: an exchange is always a finite rate, never an isotherm at
  equilibrium;
- uptake (k_ads > 0) without Γ_max; a Γ_T above Γ_max;
- two dissolutions of one solid state (*… already dissolves (one law per solid)*), and
  reprecipitation with Γ_max (*reprecipitation needs Gamma_max None (Henry)*). There is
  no stirred (Nernst-layer) transport yet: the solution is semi-infinite and unstirred.

It runs on the native solver only and has no Series tab yet. Its Simulate tab has no
closed-form check, edge-effect note or figure download; it has **Check convergence**,
partial for this kind ([3.7](#37-numerics-presets-and-the-convergence-check)) (see
[3.6](#36-what-the-simulate-tab-shows)).

### What its Simulate tab shows

- The **total current** and its two Faradaic parts, the **layer**'s electron transfers
  and the **solution**'s (no double layer in Simulate). Behind R_u every part is driven
  by the same E − i·R_u.
- **Γ_j(t)** for each surface state, and ΣΓ. For a film, Γ_j is the film's content of
  state j, Γ_T0·∫x_j dξ, and a second chart gives the **amount each exchange has
  released** (X1, X2, …; content + released = Γ_T at the start). **Show the film's
  profiles** draws the fraction of each state across the film (ξ = 0 the electrode, 1 the
  outer face) at the time of the slider. The card adds the **Film Damköhler numbers**,
  and, for kinetic couples, w, κ and Λ_f (3.3).
- **ΣΓ at the start** and at the end: a loss is material released to the solution (or a
  gain, taken up from it); the **net charge through the layer**, beside F·A·Γ_T, one
  electron per molecule of the starting layer, for scale.
- With R_u, the largest ohmic drop |i·R_u| in mV.
- A **Time index** slider with the concentration profiles and the Γ_j at that time.
- The model card (assumptions and references), and the curve (CSV, with the partial
  currents, Γ_j, for a film the released amounts `released_X<j>_mol_cm2`, and the
  concentrations at the electrode) and the manifest (for a film also `film_damkohler`)
  as downloads.

The currents of a mixed model, total, layer and solution, are averages over each output
interval, as for a surface layer (3.3): the charge passed between the midpoints of
neighbouring points divided by the time between them, so the charge of every interval is
kept and a mixed model with no exchange gives the surface model's curve on any spacing.
The double-layer charging current is the value at the point.

## 3.5 Techniques

The **Technique** group sets the potential programme. Potentials are in V against your
reference electrode.

| Technique | Fields | Model kinds |
|---|---|---|
| CV | E_start, E_vertex / E_end, Scan rate (V/s), Cycles (1 to 10), optional second vertex | all |
| LSV | E_start, E_vertex / E_end (the end potential), Scan rate (V/s) | all |
| CA | E_rest, E_step, Duration (s): one potential step, held for the duration | all |

**Three-segment CVs.** Tick **Second vertex (three segments)** for a scan that starts
between its two vertices, as PSTrace and NOVA run it: E_start → E_vertex → E_vertex2 →
E_start. The default E_vertex2 is as far past E_start as E_vertex is on the other side.
The second vertex must differ from the first (*the two vertices must differ*) and lie on
the other side of E_start from E_vertex (*the second vertex must lie on the other side of
E_start from E_vertex*). With E_vertex2 equal to E_start the scan is the ordinary
two-segment one.

Other refusals: *start and vertex potentials must differ*, *scan rate must be positive*,
*step duration must be positive*.

**What the current is, per technique.** The simulated current is what the instrument
reports for that technique. In a sweep (CV, LSV) it is the average over each output
interval: the charge passed between the midpoints of neighbouring points, divided by the
time between them, as an integrating potentiostat (or one that averages over the interval)
records it. This holds for every model kind, solution, surface and mixed, on both engines;
the double-layer charging current C_dl·dE/dt is the value at the point. Inside a sweep the
average differs from the current at the point by about i″Δt²/24 (for a reversible wave,
1.3 × 10⁻⁵ of the peak current with a point every 1 mV, 8 × 10⁻⁵ at 2.5 mV, 3 × 10⁻⁴ at
5 mV, 1.3 × 10⁻³ at 10 mV); at the first and last points by about i′Δt/4, and at a vertex
inside the wave by more (4 × 10⁻³ of i_p at 1 mV), since the current turns sharply there. After a
potential step (CA) the current is the value at each time, as the instrument samples it:
averaging from the step would put the fall of the current into the point. For a Cottrell
transient the average over the first interval is **twice** the current at its end, a
factor no instrument reports.

**Where a CA starts.** At R_u = 0 a solution model's step begins with every species at
its bulk concentration and holds E_step from t = 0: E_rest does not change the faradaic
current. It is recorded, and the closed-form check uses it to judge whether the step
crosses E½; give the bulk concentrations of the state your rest potential holds. Behind
R_u > 0 the cell starts at rest at E_rest (the bulk is put at equilibrium with it, so no
current flows at t = 0), and the step's current depends on it. A surface layer, alone or
in a mixed model, rests at equilibrium with E_rest before the step in either case.

## 3.6 What the Simulate tab shows

**Load literature case**, at the top of the tab for every model kind: a published result
with its cited model and conditions, loaded as a session is; its manifests then record the
case ([chapter 8](08_literature_cases.md)).

### Solution models

**The curve**, I against E (CV, LSV) or against t (CA), on the left. Currents follow the
sign convention set in the sidebar's **Display: reference electrode, current sign,
figures** group ([chapter 2](02_conventions.md)); the app chooses the current's unit
prefix (mA, µA, nA) from the data.

**Sanity check**, on the right:

#### Closed-form checks

For a quick-form model (E, EC, EC') without R_u, the tab shows the closed-form value that
applies to the geometry and technique, beside the simulated one and their deviation:

| Geometry | CV, LSV | CA |
|---|---|---|
| planar | Randles–Ševčík \|i_p\| (reversible), against the forward peak of the first sweep | Cottrell \|I\| at t = duration/2 |
| sphere, hemisphere | Steady-state \|I_lim\| | Steady-state \|I_lim\| |
| cylinder | none | none |

A chip judges the agreement, *agrees within 2%* or *check off by more than 2%: a coarse
preset, or inputs outside the closed form's assumptions*, **only where the closed form is
exact for these inputs**: a planar Nernstian E mechanism with one species in the bulk, no
R_u, and a window (or a rest and a step) reaching 8RT/nF past E½ on both sides, in the
direction the bulk species reacts. Elsewhere the tab shows the deviation without a chip,
because a deviation there is expected and is not a fault: kinetics and chemical steps move
the simulation away from the closed form by design, and a CV's maximum on a sphere can sit
above the steady state.

With R_u > 0, or a builder mechanism, there is no closed form (the tab says so). With R_u
it reports how the drop was handled instead: in the native solver's boundary condition.

#### Edge effect

The planar model is one-dimensional: it ignores the extra diffusion at the rim of a real
disc. When the electrode is a planar disc given by its radius, the tab estimates how much
more current a real disc of that radius would give, from Aoki et al. (1984) for CV and LSV
and Shoup & Szabo (1982) for CA. With the app's default inputs (E, D = 7.0e-06 cm²/s, a
1.5 mm disc, CV at 0.1 V/s):

```text
Edge effect: a real disc of radius 1.5 mm gives 1.4% more current than this planar 1D model (p = (nFa²v/RTD)^½ = 112; Aoki, Akimoto, Tokuda, Matsuda & Osteryoung, J. Electroanal. Chem. 171 (1984) 219, eq. (10)).
```

Above 5 % it becomes a warning: currents, and D or k⁰ read from them, carry this bias,
which shrinks with a larger radius or a shorter time scale (faster sweep, shorter step).
The papers' case is a reversible E wave with equal D; for anything else the app adds
*Computed for a reversible E wave with equal D: read it as the scale*. No estimate is
given for an area-only electrode or a non-planar geometry.

#### Lumped equilibria

When the mechanism has steps marked fast ([chapter 4](04_mechanism_files.md), `fast`),
the tab lists the equilibria that were lumped, or, with Fast equilibria set to Algebraic
rows, the steps held as rows. It warns when an equilibrium is outside the screened regime
(Λ < 50, where Λ = K·√((k_f + k_b)·τ) for a single equilibrium; in a chain of fast steps
the rate is capped at the chain's slowest relaxation): the equilibrium may not keep up
with the electrode and the kinetic current can be lower. Compare with the step un-marked.

#### Concentration profile

A **Time index** slider shows each species' concentration against the distance from the
electrode (µm) at that time, with its t and E.

#### Downloads

Under the panels: **Check convergence** ([3.7](#37-numerics-presets-and-the-convergence-check)),
then **Curve (CSV)**, **Manifest (JSON)** (every input, the engine and the numerics, to
trace the result: [chapter 7](07_traceability.md#72-manifests)) and **Figure**.

### Surface models

**The curve**, I against E, and a **Sanity check** with:

- **Complete conversion, ΣnFAΓ (C)**, against the charge of the first sweep. It equals it
  only if the sweep converts the whole layer: the window must clear every E⁰′ by more than
  the peak width (wider with dispersion or repulsion, shifted by interactions), and k_s or
  1/τ must be fast against v·nF/RT. A slow layer or a thick film converts only part of it
  in one sweep: a lower simulated charge is then physics, not error.
- **Peak current, n²F²vAΓ/4RT (A)**, for one reversible couple without interactions,
  dispersion, film or R_u. It carries the *agrees*/*check* chip when the sweep clears the
  wave by 8RT/nF on both sides.
- **Peak potential, E_r of Laviron 1980 eq. 41 (V)**, for a reversible square scheme
  without R_u. With finite kinetics the tab gives E_r and, for α = ½ on both couples,
  k_s,app (eq. 42a) as context, which hold only while the protonations stay at
  equilibrium.
- The ohmic-drop note of [3.3](#33-surface-confined-models) when R_u > 0.
- **The model card**: the regime, what it assumes, and the papers its equations are read
  from. A film with a kinetic boundary adds **Film groups**, one row per couple: w = nfvτ
  (≪ 1 thin, the layer's response; ≫ 1 thick, semi-infinite), κ = k_s·τ, and
  Λ_f = κ/min(w, √w) (≫ 1 a reversible boundary, ≪ 1 an irreversible one; a guide, not a
  sharp limit). The manifest records them as `film_groups`.

Then **Curve (CSV)**, **Manifest (JSON)** and **Figure**.

### Capacitance in Simulate: C_dl or CPE

Simulate computes the Faradaic current and charges no double layer unless you ask for one.
**Capacitance (Simulate)**, the last field of the sidebar's **Electrode** group in every
model kind, chooses:

- *None* (the default).
- *C_dl*: an ideal double-layer capacitor, **C_dl (µF)**, charged by the programme from
  rest: i = C_dl·dE/dt. The starting value, 1 µF, is ~20 µF cm⁻² on the default 3 mm
  disc.
- *CPE*: a constant phase element charged from rest, i = Q·ψ_α(t), with
  **Q (µF s^(α−1))** and **α** (0.5 to 1). Below α = 1 the background rises as v^α and
  bends after each vertex instead of jumping. At α = 1 it is the C_dl Q, the same current
  as *C_dl* with C_dl = Q.

This setting is Simulate's alone: a fit fits its own C_dl or CPE in Fit data, step 3
([5.5](05_fit_data.md#capacitance-c_dl-or-cpe)). It applies to a CV or LSV ramp. For a
staircase, a step (CA, chronocoulometry) or a pulse technique the choice is shown
disabled, with *Simulate adds a capacitance to a CV or LSV ramp only …* under it; the
values are kept for when you go back to a ramp.

- The curve and its CSV show the total. At R_u = 0 with no R_u law or R_p, the CSV keeps
  `faradaic_A` and `cdl_A` (or `cpe_A`) beside `current_A`, the mixed model shows the
  capacitive current as one more part (*C_dl* or *CPE*), and the sanity checks read the
  Faradaic current alone. The manifest records it under `capacitance`: `kind: cdl` with
  `C_dl_uF`, or `kind: cpe` with Q and α.
- Behind R_u > 0, or behind an R_u law (see *The cell: an R_u law and R_p* below), the
  capacitive current also drops across R_u and runs inside the library's `current_A`. A
  C_dl (or a CPE at α = 1) is the ideal capacitor on the cell's Kirchhoff row (the native
  core); a CPE below α = 1 is its R–C ladder from rest on that row, which is slower. A caption under the curve's controls says which. The CSV then has
  no separate `faradaic_A` and `cdl_A` or `cpe_A`, the manifest's `capacitance` says
  *simulated by the library, through R_u when behind one*, and the surface checks stand
  aside (*No closed-form check with the cell's R_u law or R_p, or a CPE inside the
  library's current …*). The same holds beside R_p at R_u = 0. A C_dl behind R_u is also
  how Simulate gives a layer behind an R_u law the capacitance some layers need (the
  library refuses a fast layer behind a law at C_dl = 0, with *… give C_dl > 0*).
- Behind R_u with a C_dl the run starts at once: the button of
  [12.4](12_known_limitations.md#124-app-behaviour-worth-knowing) is for C_dl = 0 (and for
  a CPE below α = 1).
- The fields are saved in a session file. A session saved before this field (with
  *Add a CPE current to the simulation* on) opens on *CPE* with its Q and α; one with it
  off opens on *None*.

### The cell: an R_u law and R_p

The sidebar's group **Cell: R_u law and R_p (optional)**, for every model kind, sits below
the model's own groups. **R_u** chooses:

- **Constant R_u (the R_u field)**: the model's own R_u field, as before. The default.
- **Mixing law R(θ) = R_red·(1 − θ) + R_ox·θ**: θ is the block content named in
  **Reads**, `S1` the oxidised fraction of a layer (on a film its mean: `mean.S1`, or
  `mean.theta` when tau_ratio ≠ 1). Surface and mixed models with a layer. A solution
  model has no content to read and a mixed film's content holds amounts: the run refuses
  both with its own message.
- **Sigmoid law in E_eff**: R_red below **E_s**, R_ox above it, across a width **w**:
  R = R_red + (R_ox − R_red)·σ((E_eff − E_s)/w). Every model kind.

A law takes the place of the constant R_u: leave the R_u field at 0, or the group shows
*Cell resistance: an R_u law replaces the model's Ru_ohm: give one or the other* and
nothing is simulated or fitted. **Parallel resistance R_p** adds R_p from E_eff to ground
(its current E_eff/R_p is in the total; in a mixed model it is not in the layer or
solution parts), with or without R_u. Behind R_u, a law or R_p runs on the native core,
and a solution or mixed model behind them is simulated on request, as a Kirchhoff-root
run is (not with Simulate's C_dl, whose row is differential). Every refusal is the
library's message, shown where the run would be. The manifest stores the record as
`resistance`, with the fit.yaml block's fields. The fields are saved in a session file, and a session or fit.yaml writes
the record as its `resistance:` block ([5.6](05_fit_data.md#56-step-4-fit)).

R_red, R_ox, E_s, w and R_p start at 100 Ω, 1 kΩ, 0 V, 50 mV and 1 MΩ: starting values,
not data.

### Noise in Simulate

A simulated curve is smooth; a measured one is not. The expander **Noise (optional)**,
above the curve in every model kind and for every technique, adds measurement-like noise
to the simulated current, so you can try a fit, a start value or a peak diagnostic on the
data your potentiostat would give before you measure. Turn on **Add noise to the simulated
current**.

- **Level as** **% of max |i|** (σ as a share of the largest current before noise, i_p for
  most CVs; a CPE current, when added, counts) or **nA** (an absolute σ, an instrument's
  noise floor). **σ** is the standard deviation of white Gaussian noise.
  On a CA the largest current is the first point after the step, so a relative level
  there is mostly the spike's: use nA.
- **Seed** fixes the random numbers: the same inputs and seed give the same noisy curve
  every time. Change it to see another draw of the same noise.
- **Seed per curve** (on by default) draws each curve's noise from its own seed, the
  *curve seed*: a SHA-256 hash of the seed you enter and the curve's parameters (model,
  electrode, waveform: technique, window, scan rate, cycles…, and the C_dl or CPE), as the
  manifest records them under `parameters`. One seed then serves a whole series: two CVs
  that differ only in scan rate carry independent noise, so a joint fit of the series sees
  uncorrelated residuals, which its ±1σ assumes. The same parameters and seed give the same
  curve seed, so the same curve, on any machine. Turned off, every curve draws from the
  seed itself, and two curves with the same number of points get the same noise vector:
  the rule of sessions saved before this option existed, kept so such a session still
  makes the files it made (it loads with the box off).
- **1/f drift, RMS** (same unit as σ) adds a slow wander with a 1/f spectrum over the
  samples, mean zero; 0 = none.
- **ADC step (nA)** rounds the noisy current to the potentiostat's resolution in that
  current range (one least significant bit); 0 = not quantised.
- The noise is added to the output only: the engine never sees it, and the sanity checks
  read the noise-free current.
- The curve shows the noisy total (in a mixed model the total only; its parts stay
  clean). The CSV keeps the noise-free current as `noiseless_A` beside `current_A` and
  starts with one line, `# echem-lab simulation with noise: …`, naming the kind, the
  level, σ in A, the seed and the curve seed (**Fit data** reads the file as it is; in
  pandas use `comment="#"`). The manifest records the same under `noise` (`seed`,
  `curve_seed`, `seed_rule`), with the generator: numpy's `default_rng(curve_seed)`, white
  noise first, then the drift, then the ADC rounding. The curve seed reproduces the file on
  its own: `add_noise(noiseless_A, NoiseSpec(level, seed=seed, curve_seed=curve_seed))`. A
  record without `curve_seed` (written before the rule, or with the box off) draws from
  `default_rng(seed)`, as it always did.
- The fields are saved in a session file.

The example generators in `examples/` add their noise with the same function
(`echemlab.noise.add_noise`), with a seed per file and no curve seed, so a level and seed
there mean the same as here with **Seed per curve** off.

### Mixed models

See [What its Simulate tab shows](#what-its-simulate-tab-shows) in 3.4. When uptake grew an
interacting layer past its Γ_T, the run's note on the interaction it reached
(`g_eff = g·Σx reached …`) is a caption under the currents and the manifest's `g_eff`
key.

## 3.7 Numerics presets and the convergence check

A wrong integrator tolerance gives a plausible, wrong voltammogram with no warning. The
app therefore offers three presets under **Numerics → Accuracy**, not free numbers:

| Preset | Integrator rtol | Mesh | Use |
|---|---|---|---|
| Fast | 1.0e-06 | ×1 | A quick look. It broke the reverse wave on wide windows before the 2.0 fix below; check before you report. |
| Normal (default) | 1.0e-08 | ×1 | Validated against Nicholson's and Laviron's tables. |
| Strict | 1.0e-10 | ×2 (twice as fine) | About 2–4× slower. |

The preset applies to solution and mixed models. Surface models ignore it and show no
Numerics group. Raw values are reachable only through fit.yaml, for scripts; the manifest
records the preset by name when rtol and mesh match one, and `custom` otherwise.

**Check convergence**, below the plot of a solution model, reruns the simulation at
rtol ÷ 100 (never below 1.0e-10: tighter is round-off) and a mesh twice as fine, and
reports how much the whole curve moves, and for CV and LSV its peak readings: forward
i_p and E_p, and for a CV the reverse i_p and ΔE_p. The run is *converged* when every
quantity moves less than 0.1 mV (potentials) or 0.1 % (currents). The whole curve is compared at every point,
t = 0 included, and its change is the largest difference between the two runs divided by
the largest current of the finer run over every time, t = 0 included. When the run does
not start at rest (E_start close to an E⁰ whose product is not in the bulk, without R_u),
the current at t = 0 is a potential step's spike and is usually the largest of the run, so
it sets that scale: the comparison is then more lenient on the rest of the curve than one
scaled by the peak (in a 1 V/s CV started 130 mV from E⁰, 0.0073 % against 0.020 %).
The current at t = 0 converges with the rest of the curve because the solver counts the
charge of that start. Without it, for a reversible couple without R_u that does not start
at rest, as in the Polcyn–Shain EE case, the current at t = 0 would read low by an amount
that shrinks only slowly with the mesh.

```text
Converged: a finer run changes nothing you would report.
```

Otherwise:

```text
Not converged at this preset: pick a stricter one under Numerics in the sidebar and check again.
```

The check reruns the native solver ([3.2](#engine-echem-labs-native-solver)). Its result
belongs to the inputs it was run for: change any input and the table disappears until you
check again.

It is a **resolution** check, not an accuracy check, and its footer says so: it tells you
whether a finer run moves the result, not whether the result (or the model) is right.
Kätelhön & Compton (2015, Fig. 2, p. 2596) show errors against analytical values (and the
spread of the molecule count) that stall, or grow up to threefold, as one grid parameter
is refined with the others held; a curve that matches an experiment need not have
converged.

**The manifest records it.** Every manifest has a `numerics.convergence` block. After a
check of the inputs on screen, the Manifest (JSON) download carries its table (quantity,
value, refined value, change, unit, verdict per row), the refined numerics, the
tolerances, the verdict, the version and the date; without one, or after any input has
changed, it says `"checked": false` and why ([7.1](07_traceability.md#71-what-each-tab-exports)).
The check covers solution models, in the sweep and step views and in the pulse view
(NPV, DPV, SWV: the whole curve only, as pulse data have no sweep peaks). The mixed tab
has it too, below its plots: there it is partial, and its caption and the manifest's
`scope` say so (the solution side's tolerance and mesh are refined; the layer's own rows
keep their fixed tolerance and a film's grid is not refined). A surface model has no
button, and its manifest says `not checked`: the surface module integrates at its own
fixed tolerances and takes no numerics, so a rerun "finer" would be the same run.

**Why there is no mass-balance (conservation) check.** An obvious second test beside the
rerun would add up each conserved quantity over the diffusion layer (Ox + Red for a
simple couple) and check that it changes only by what crosses the outer boundary.
echem-lab does not offer it, because it cannot tell a coarse run from a good one. The
solver's grid passes every flux from one cell to the next, so these totals balance on a
coarse mesh as well as on a fine one, and the time stepper keeps them to a small
fraction of what crosses the far edge of the domain, which is itself tiny. On the
coarse case above (Fast, whole curve 66 % off the refined run) the imbalance is 4e-15 of
the moles electrolysed, the same as at Normal. A clear imbalance points to a defect
rather than to too coarse a grid: a bug, or a loosely integrated reversible surface layer
(whose fraction total drifts with the tolerance: ~1e-9 in the case measured, at the
settings the app uses). The test suite checks these balances. To judge resolution, use the refined rerun in this
section. The integrators, their tolerances and the check's source:
[11.10](11_methods_references.md#1110-simulation-methods).

### Fixed in 2.0: a bent return sweep on wide windows

**What it was.** Before this fix the native solver could return a wrong current on the
return sweep of a CV that runs far past E⁰, then snap back to the right curve in one sample. The
solver reuses its Jacobian (the matrix of how each rate depends on each concentration)
while its iterations converge; on a sweep the electrode rates change as
exp(±αnF(E − E⁰)/RT), so a Jacobian taken at a vertex far past E⁰ went stale, and the
solver's error estimate stopped seeing the electrode. The Jacobian is now renewed at
least every 0.1 V of sweep, in place and with no restart, both by MassMatrixRadau and by
the default plain-run integrator, BDF (see *BDF renews its Jacobian without restarting*
below).

**Which runs were affected.** Simulations and fits on the native solver (the default
since 2.0) of a CV or LSV whose sweep goes far past E⁰ and comes back, at Normal or Fast:

| Couple | Window that was affected (Normal) | Size of the error |
|---|---|---|
| n = 1, any k⁰ (Butler–Volmer, or reversible on BDF) | about ±0.9 V around E⁰ and wider | 5e-4 of i_p at ±0.9 V; 2–7 % at ±1 V |
| n = 2 | about ±0.5 V and wider | 3 % at ±0.5 V; several times i_p at ±0.6–0.7 V |

EC, EC′, EC₂, R_u and C_dl did not change this. Fast was worse (up to twice i_p at ±1 V).
Strict, holds (CA, staircases, pulses) and Marcus kinetics were not affected.

**How to recognise it in an older result.** Look at the return sweep 0.1–0.4 V before it
recrosses E⁰: a current that bends away from its neighbours and then jumps back in one
sample. The convergence check shows it as a *Whole curve* row that fails (6.5 % on the
±1 V, ψ = 10 case) while every peak row converges. Rerun such a result on 2.0 with this
fix: if the return sweep moves by more than your noise, the old one was affected. A fit
of such data may have fitted the bend; refit it.

**Limit.** Runs at C_dl = 0 behind R_u keep their own step limit (0.2 RT/F of sweep per
step) and are left without the renewal: their accuracy was measured under that limit, not
surveyed for this artefact. Couples with n·|E − E⁰| beyond about 2 V (n = 3 over ±0.7 V
and wider) can still stop on BDF with a step-size error
([12.2](12_known_limitations.md#122-accuracy)).

**BDF renews its Jacobian without restarting.** *What it is.* The plain-run
integrator (BDF, used for a CV, LSV or CA without algebraic rows, block states or a row of
its own tolerance) is echem-lab's own copy of SciPy's BDF (`echemlab/bdf.py`, the same
steps as SciPy's) with one option added: it renews its Jacobian once it is 0.1 V of sweep
old, at an accepted step, as MassMatrixRadau does. Renewing in place, rather than
restarting the solver every 0.2 V as a first version of the fix did, adds no restart
noise; to keep the bound those restarts put on BDF's step, a BDF step on a sweep also
spans at most 0.2 V. *What it is for.* Without that bound BDF's steps grew to 0.3 V and
more over the quiet start of a wide sweep, and the step that entered the wave's foot
missed it: an n = 2 couple over ±0.8 V was 1.4e-3 of i_p off at one sample, and n = 2–3
couples over ±1–1.2 V were several times i_p off with no error.
*When it matters.* Wide windows and n ≥ 2; ordinary n = 1 CVs move only by integration
noise (≤ 1e-6 of i_p at Normal). *How to use it.* Nothing to set: the app, `engine.run`,
fits and `fit_folder.py` use it whenever the run is on BDF. *Example* (from a script, a
case that restarts alone did not fix):

```python
import math
from echemlab import engine
from echemlab.params import NUMERICS_PRESETS, Chemistry, Electrode, Waveform

k0 = 10 * math.sqrt(math.pi * 1e-5 * 96485.33212 / (8.314462618 * 298.15))  # ψ = 10 at 1 V/s
chem = Chemistry(D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5, kinetics="butler_volmer", k0_cm_s=k0, n=2)
sim = engine.run(
    chem,
    Electrode(area_mm2=1.0),
    Waveform(E_start=1.0, E_vertex=-1.0, scan_rate_V_s=1.0),
    numerics=NUMERICS_PRESETS["Normal"],
)
print(sim.metadata["integrator"]["method"])  # BDF
```

It prints `BDF` and returns a curve within 6e-7 of i_p of a MassMatrixRadau run at
rtol 1e-10; with BDF restarted every 0.2 V instead, the same call stopped with
`Required step size is less than spacing between numbers`. *Source:* the BDF/NDF method
of Shampine & Reichelt (1997), as SciPy implements it
([11.12](11_methods_references.md#1112-numerical-methods)). The step bound is echem-lab's,
set from the measurements above. So is the 0.1 V age cap: a cap of 0.5 V leaves an n = 2
couple 7e-3 of i_p off, 0.2 V already holds it, and 0.1 V costs nothing measurable.


## 3.8 Known gaps

What the app does today that may surprise you; each is recorded for a later fix.

- **Surface couples are one-electron in the sidebar.** The Surface layer form has no n
  field; the mixed form's couples table has one.
- **The Surface layer form offers combinations it then refuses**: *Frumkin* or the
  square scheme with Marcus kinetics. The page then says *Surface model not supported*
  and why.
- **Builder mechanisms get no closed-form check**, even when the mechanism is a single
  reversible couple; the tab then says *No closed-form limit for this geometry and
  technique*, which is about the mechanism, not the geometry. Use the quick form (E) for
  the check.
- **At R_u = 0 a solution CA ignores E_rest**: the step starts from the bulk
  concentrations, not from a state held at E_rest; behind R_u it starts at rest there
  ([3.5](#35-techniques)).
- **The mixed Simulate tab** has no figure download, no edge-effect note and no
  closed-form check.

## References

Amatore, C.; Klymenko, O.; Svir, I. (2010). A new strategy for simulation of electrochemical mechanisms involving acute reaction fronts in solution: Principle. *Electrochem. Commun.* 12, 1170–1173. [doi:10.1016/j.elecom.2010.06.009](https://doi.org/10.1016/j.elecom.2010.06.009)

Andrieux, C. P.; Savéant, J.-M. (1980). Electron transfer through redox polymer films. *J. Electroanal. Chem.* 111, 377–381. [doi:10.1016/S0022-0728(80)80058-1](https://doi.org/10.1016/S0022-0728%2880%2980058-1)

Aoki, K.; Akimoto, K.; Tokuda, K.; Matsuda, H.; Osteryoung, J. (1984). Linear sweep voltammetry at very small stationary disk electrodes. *J. Electroanal. Chem.* 171, 219–230. [doi:10.1016/0022-0728(84)80115-1](https://doi.org/10.1016/0022-0728%2884%2980115-1)

Bard, A. J.; Faulkner, L. R.; White, H. S. (2022). *Electrochemical Methods: Fundamentals and Applications*, 3rd ed. Wiley. ISBN 9781119334064

Bieniasz, L. K. (1996a). Automatic derivation of the governing equations that describe a transient electrochemical experiment, given a reaction mechanism of arbitrary complexity. Part 1. Problem parameters and initial conditions. *J. Electroanal. Chem.* 406, 33–43. [doi:10.1016/0022-0728(95)04448-5](https://doi.org/10.1016/0022-0728%2895%2904448-5)

Compton, R. G.; Laborda, E.; Ward, K. R. (2014). *Understanding Voltammetry: Simulation of Electrode Processes*, 1st ed. Imperial College Press. ISBN 978-1-78326-323-3

Creager, S. (2007). Solvents and supporting electrolytes. In Zoski, C. G. (ed.), *Handbook of Electrochemistry*, ch. 3, pp. 57–72. Elsevier.

Eigen, M. (1964). Proton transfer, acid-base catalysis, and enzymatic hydrolysis. Part I: Elementary processes. *Angew. Chem. Int. Ed. Engl.* 3, 1–19. [doi:10.1002/anie.196400011](https://doi.org/10.1002/anie.196400011)

Kätelhön, E.; Compton, R. G. (2015). Testing and validating electroanalytical simulations. *Analyst* 140, 2592–2598. [doi:10.1039/c4an02276a](https://doi.org/10.1039/c4an02276a)

Laviron, E. (1974). Surface linear potential sweep voltammetry. Equation of the peaks for a reversible reaction when interactions between the adsorbed molecules are taken into account. *J. Electroanal. Chem.* 52, 395–402. [doi:10.1016/S0022-0728(74)80449-3](https://doi.org/10.1016/S0022-0728%2874%2980449-3)

Laviron, E. (1979). General expression of the linear potential sweep voltammogram in the case of diffusionless electrochemical systems. *J. Electroanal. Chem.* 101, 19–28. [doi:10.1016/S0022-0728(79)80075-3](https://doi.org/10.1016/S0022-0728%2879%2980075-3)

Laviron, E. (1980). Theoretical study of a 1e, 1H⁺ surface electrochemical reaction (four-member square scheme) when the protonation reactions are at equilibrium. *J. Electroanal. Chem.* 109, 57–67. [doi:10.1016/S0022-0728(80)80106-9](https://doi.org/10.1016/S0022-0728%2880%2980106-9)

Lovrić, M. (2010). Square-wave voltammetry. In Scholz, F. (ed.), *Electroanalytical Methods: Guide to Experiments and Applications*, 2nd ed., ch. II.3, pp. 121–145. Springer. [doi:10.1007/978-3-642-02915-8_6](https://doi.org/10.1007/978-3-642-02915-8_6)

Noyes, A. A.; Whitney, W. R. (1897). The rate of solution of solid substances in their own solutions. *J. Am. Chem. Soc.* 19, 930–934. [doi:10.1021/ja02086a003](https://doi.org/10.1021/ja02086a003)

Rodríguez, O. (2022). Soft Potato: an open source electrochemical simulator and toolkit. *ChemRxiv*. [doi:10.26434/chemrxiv-2022-4bs3w](https://doi.org/10.26434/chemrxiv-2022-4bs3w)

Roullier, L.; Laviron, E. (1983). Effect of uncompensated ohmic drop in surface linear potential sweep voltammetry. Application to the determination of surface rate constants. *J. Electroanal. Chem.* 157, 193–203. [doi:10.1016/S0022-0728(83)80350-7](https://doi.org/10.1016/S0022-0728%2883%2980350-7)

Rudolph, M. (2004). Digital simulations on unequally spaced grids. Part 3. Attaining exponential convergence for the discretisation error of the flux as a new strategy in digital simulations of electrochemical experiments. *J. Electroanal. Chem.* 571, 289–307. [doi:10.1016/j.jelechem.2004.05.017](https://doi.org/10.1016/j.jelechem.2004.05.017)

Scholz, F.; Schröder, U.; Gulaboski, R. (2005). *Electrochemistry of Immobilized Particles and Droplets*, §5.11.6 "Redox Mixed Phases and Miscibility Gaps", pp. 171–178. Springer. [doi:10.1007/b137048](https://doi.org/10.1007/b137048)

Shampine, L. F.; Reichelt, M. W. (1997). The MATLAB ODE Suite. *SIAM J. Sci. Comput.* 18, 1–22. [doi:10.1137/S1064827594276424](https://doi.org/10.1137/S1064827594276424)

Shaw, S. J.; Marken, F.; Bond, A. M. (1996). Detection of new features associated with the oxidation of microcrystalline tetrathiafulvalene attached to gold electrodes by the simultaneous application of electrochemical and quartz crystal microbalance techniques. *Electroanalysis* 8, 732–741. [doi:10.1002/elan.1140080806](https://doi.org/10.1002/elan.1140080806)

Shoup, D.; Szabo, A. (1982). Chronoamperometric current at finite disk electrodes. *J. Electroanal. Chem.* 140, 237–245. [doi:10.1016/0022-0728(82)85171-1](https://doi.org/10.1016/0022-0728%2882%2985171-1)

Weber, K.; Creager, S. E. (1994). Voltammetry of redox-active groups irreversibly adsorbed onto electrodes. Treatment using the Marcus relation between rate and overpotential. *Anal. Chem.* 66, 3164–3172. [doi:10.1021/ac00091a027](https://doi.org/10.1021/ac00091a027)

Wooster, T. J.; Bond, A. M.; Honeychurch, M. J. (2001). Resistance transitions detected by analysis of the voltammetry of tetrathiafulvalene microparticles adhered to electrode surfaces under conditions of dynamic resistance compensation. *Electrochem. Commun.* 3, 746–752. [doi:10.1016/S1388-2481(01)00254-5](https://doi.org/10.1016/S1388-2481%2801%2900254-5)

Zhao, S.; Luong, J. H. T. (1993). Bioelectrocatalysis of a water-soluble tetrathiafulvalene–2-hydroxypropyl-β-cyclodextrin complex. *Anal. Chim. Acta* 282, 319–327. [doi:10.1016/0003-2670(93)80217-9](https://doi.org/10.1016/0003-2670%2893%2980217-9)
