# 12. Known limitations

What echem-lab does not do yet, does more slowly than you might expect, or has not yet
verified, in one place. Each chapter's *Known gaps* section lists the surprises of its
own tab ([9.9](09_troubleshooting.md#99-known-gaps-by-symptom) collects them by
symptom); this chapter lists the limits that cut across tabs: combinations the app
refuses by name, accuracy that is weaker than usual or not yet checked, and runs that are
slow on purpose.

**This chapter grows.** Every change to echem-lab that leaves a limitation, or lifts one,
updates it in the same change. An entry gives what you meet (the app's message, quoted,
where there is one), its scope, why it is there or what was measured, and what would lift
it. "Planned for 2.1" or "planned for 2.x" means the work is decided for that release, not
that it has a date; "a 2.x candidate" means it is not in 2.0 and may come in a later 2.x
release, undecided; "research only, parked" means a research question set aside, neither
scheduled nor dropped; "not scheduled" and "none planned" mean no work is decided. Times
depend on the machine and its load; an entry gives the load where it matters.

## Temperature enters F/RT only

Read this before you change **T** away from 25 °C. echem-lab simulates one uniform,
fixed temperature per run (**T, temperature (K)**, 200 to 400 K, in every model kind;
[2.2](02_conventions.md#22-temperature)). T enters through f = F/RT and nowhere else:

- **What T changes:** the Nernst ratio of every couple, the Butler–Volmer exponents
  −αnfη and (1 − α)nfη, the Marcus–Hush–Chidsey overpotential and λ in units of k_BT,
  the pH slope ln10·RT/F and the RHE term, the ln K of an E⁰ in a thermodynamic cycle
  (a pKa a square scheme derives), and the voltage scale of a surface layer (peak width,
  Frumkin νGθ_T).
- **What T does not change:** D (no Stokes–Einstein), k⁰ and k_s (no Arrhenius, no
  activation energy), E⁰′ (no reaction entropy, dE⁰′/dT), α and λ, homogeneous rate
  constants and pKa (no van 't Hoff), Langmuir and exchange constants, film transport,
  C_dl and R_u. All of them are the values you type, and they must be **the values at
  the run's temperature**. Frumkin's interaction coefficients are dimensionless, in
  units of RT: holding them fixed while T changes does not hold the interaction energy
  fixed. The tabulated reference electrodes stay at their 25 °C values ([2.4](02_conventions.md#24-reference-electrode)); give a
  measured offset (*Custom*) away from 25 °C.
- **So:** a fit at one temperature is self-consistent and returns D, k⁰, E⁰′… at that
  temperature. A series of simulations at several temperatures with the same parameters
  shows what F/RT alone does, not how your system behaves: it predicts no temperature
  dependence of the parameters themselves. There is no global fit across temperatures
  (one k⁰ and an activation energy for CVs at several T), no thermal gradient and no
  heating by the current.
- **Fixed at 25 °C:** the tabulated diffusion tail of the peak table (`DIFFUSION_TAIL_N1`)
  is offered within 5 K of 298.15 K only. The ΔE_p working curves are dimensionless and
  are rescaled to the run's T.

Scope: every model kind, Simulate, Fit data and the Python API. Lifted by: temperature
laws for the parameters (Stokes–Einstein or an activation energy for D, Arrhenius for
k⁰, dE⁰′/dT) and a global fit across temperatures, not scheduled.

## 12.1 Refused combinations

- **A predicted LOD (`api.predict_lod`, 16.8) takes absolute noise only, varies a bulk
  concentration only, reads CV, DPV or SWV, and runs without a C_dl.** `scale="relative"`
  is refused by name: its σ grows with the signal, so a blank would carry none. A surface
  or mixed model (no bulk concentration), LSV, CA and NPV are refused by name. There is no
  `Cdl_uF`, so a blank carries no capacitive background. Scope: the predicted LOD. Lifted
  by: a C_dl (and so a blank's background) planned for 2.1; the rest none planned (by design).

- **A calibration reads text exports only, in molar units, and a standard addition takes no
  blank.** `api.calibrate` and `calibrate_folder.py` (chapter 16) leave a PalmSens session
  or a DropView file out by name ("export its curves as text"). They refuse a file whose name holds no
  concentration, two different ones, a non-molar unit (ppm, mg/L, %) or a blank with a
  concentration, and in `mode="standard_addition"` a file called a blank. The rest of the
  folder is calibrated. Scope: calibration only. Lifted by: sessions planned for 2.1; units
  by design (rename the files, or give `concentrations=` from Python).

- **The peak charge after a fit (Γ_Q, 5.7) is not available with a CPE, behind R_u,
  with R_p, for a mixed model, or for a pulse, staircase or CA fit.** The report says
  which, by name (`peak_charge` in `results.csv`, `fit.peak_charge.reason` in the
  manifest, one line in the app). The app's CA (Cottrell) fit has its own results and
  manifest, without a peak-charge block. With a CPE there is no constant C_dl·dE/dt term
  (first version); behind R_u the fit does not separate the faradaic current; R_p's
  E/R_p is inside the model current; a mixed fit keeps the total current, not the
  layer's. A solution model gets Q but no Γ_Q (a diffusive charge is not an amount).
  Lifted by: none planned; possible if asked for (CPE at R_u = 0 and the mixed
  model's layer current are the two within reach).

- **A fit with the adaptive grid runs solution models without R_u only.** The grid is
  frozen per Jacobian on the plain fit path; behind R_u, and for surface and mixed
  models, the fit stops with **`the adaptive grid (numerics.grid adaptive) fits solution
  models without R_u only; use the fixed grid here`**. A simulation with a surface layer,
  film or mixed model runs on the fixed grid whatever `numerics.grid` says (its metadata
  `grid` says so): the adaptive grid is validated on solution models only. Lifted by:
  none planned.

- **A sweep far past a fast couple's E⁰ behind R_u with C_dl = 0 can be refused.** With no
  double-layer capacitance the potential at the electrode is solved exactly from R_u at
  every step; once a fast couple is ~0.8 V or more past its E⁰ its minor form is ~1e-14 of
  the total, and a round-off in it can stop the run. The default C_dl = 0 path is the exact
  algebraic form, which runs the shipped `mixed_model.yaml` with an R_u of 300 Ω to 10 kΩ
  typed in (~0.9–1.5 s; the Kirchhoff root, the path before, refused 300 Ω, 1 kΩ, 3 kΩ and
  10 kΩ with a step-size failure and took ~26 s at 500 Ω), and the extreme case (R_u 10 kΩ,
  k_s 1e6 s⁻¹, a CV to 3 V at 1 V/s) on a mixed model. Where the algebraic form fails, the
  run is repeated on the root (and the result's metadata keeps the first message). If both
  fail (the extreme case on a solution couple, for one), it stops with the exact form's
  error, which names its class: **`native solver failed: Required step size is less than
  spacing between numbers. ... (refused class: C = 0 behind R_u on the algebraic E_eff row;
  ...; enter a C_dl > 0)`**, or, where the leg at the vertex cannot start (a depleted form a
  round-off below zero at 3 V leaves no root), **`no root of (E - E_eff)/R_u = i_F within
  10 V ... (refused class: C_dl = 0 behind R_u, E_eff from the Kirchhoff root; ...)`**.
  Which of the two, and whether that extreme couple runs at all, depends on the processor's
  round-off (on an x86 processor it ran before 2.0, which made the ohmic drop the algebraic
  row's state (11.10.3), and stops at the vertex now; on an ARM processor (Apple M2) it
  stopped). Surface layers, chains and squares run the extreme case. A C_dl of 1 nF or
  0.1 µF runs `mixed_model.yaml` at 1 kΩ (measured); other cases are not certified. Lifted
  by: none planned for the solution couple's extreme case (give a C_dl > 0).
- **A boundary law with negative differential conductance steeper than −1/R_u is refused at
  C_dl = 0 when the solver meets it.** Where ∂i/∂E_eff ≤ −1/R_u the ohmic drop can have
  several solutions; when a solve of the drop on an accepted state evaluates such a slope
  (a check of what it meets, not a proof that none is there), instead of picking one the
  run stops with **`KirchhoffSlopeError: ... met ∂i_F/∂E_eff ≤ −1/R_u ...; refused at C_dl
  = 0 rather than one picked; give C_dl > 0`**. With C_dl > 0 it runs and follows the
  stable branches, jumping where one ends. The C_dl = 0 default is the exact algebraic
  form, where such a run stops with **`KirchhoffSlopeError: ... the algebraic E_eff row ...
  met ∂i_F/∂E_eff ≤ −1/R_u at an accepted state ...`** (a check at every output and
  Jacobian refresh), or fails with a message naming the algebraic E_eff row and a possible
  loss of index 1 near a fold. Scope: library blocks only (every law the app builds has
  ∂i/∂E_eff ≥ 0). Lifted by: none planned (the C_dl = 0 problem is ill-posed there).

- **Two index-2 constraints that read E_eff cannot share C_dl = 0 behind R_u.** The native
  core runs a block with algebraic rows (an exact Nernst multiplier at the electrode), and
  it moves node 0's content onto several such constraints at once (two reversible couples
  on one species, EE). Behind R_u with C_dl = 0, though, one E_eff cannot make two of them
  index 1: two reversible couples in solution then run on the fast Butler–Volmer stand-in
  (12.2) (so does one beside a library block with such a row), and a library block with two
  such rows stops with **`the index-1 rows are singular`**. BDF refuses any algebraic row,
  and an R_u law that reads E_eff is refused on the algebraic E_eff row (C_dl = 0 with such
  a block: give a C_dl > 0; its uniqueness check is the root's). Lifted by: none planned.
- **A film in a mixed model on a curved electrode assumes d ≪ r₀.** The film's thickness
  against the electrode radius is not checked: the model treats the film as a thin layer
  on the electrode face, and the assumption text of the run names the geometry. A
  cylinder is infinite: its ends are neglected. Scope: mixed models with a finite film on
  a sphere, hemisphere or cylinder (library and command line). Why: the layer is solved
  per unit electrode area on the radial electrode. Lifted by: none planned.
- **A mixed model's layer takes no repulsive Frumkin interactions.** A mixed model runs
  every surface law the layer alone runs (Frumkin at 0 ≤ νGθ_T ≤ 10, the phase law past 2,
  E0' dispersion, the square, Marcus), except repulsion: a layer with νGθ_T < 0 is refused
  with **`repulsive Frumkin interactions (νGθ_T = … < 0) in a mixed model: the layer alone
  runs them on a separate path, which mixed models do not have; not yet planned`**. Scope:
  mixed models (library, command line, fits). Why: the layer alone holds repulsive layers
  on an older integrator that the mixed solver does not have. Lifted by: a 2.x candidate.
- **Frumkin interactions with reprecipitation onto a Henry layer are refused.** A mixed
  model whose interacting layer has no Γ_max and a dissolution with reprecipitation is
  refused with **`Frumkin interactions with reprecipitation onto a Henry layer (no
  Gamma_max): Γ can grow past any site capacity, and the Frumkin isotherm is a monolayer
  model …`**; an uptake that would take νGθ_T·Γ_max/Γ past 10 (or past 1.99 with a
  reversible couple) is refused too, naming the value. Scope: mixed models with an
  interacting layer. Why: the Frumkin isotherm is a monolayer lattice-gas model on a fixed
  site density (Laviron, 1974); no source extends it past the monolayer. Lifted by: none
  planned.
- **The app's text mode refuses a square scheme on a mixed layer.** The mixed form enters
  every surface law (Frumkin coefficients, E⁰′ dispersion, the square with its pKa, k_H and
  pH, Marcus λ per couple) and its session keeps them; the notation box keeps a layer's
  interactions and dispersion through a text edit (a chain drops them, with a note) but
  refuses a square on a mixed layer both ways (**`mixed models take no square scheme on the
  layer`**; from the tables, **`a mixed model's layer takes no square scheme in the text
  yet`**). Scope: the app's text mode for mixed models; the form, the library and the
  command line take the square. Why: the notation has no square syntax for a mixed layer.
  Lifted by: not scheduled.
- **The app has no Series tab for mixed models.** In mixed mode the tabs are Simulate,
  Fit data, Manual and About: a series of one parameter (scan rate, a rate constant, the
  square's pH) is run by hand, one Simulate at a time. Scope: the app; the library's
  `series.py` takes solution and surface models only. Why: `series.py` was written before
  mixed models. This also leaves out Anson's own case, a species both dissolved and
  adsorbed read as q against t^½ over c (Γ_Anson against c rebuilds its isotherm): it
  needs this tab and a way to hold the layer in equilibrium with each c (a coupled key
  Γ_T = Γ_max·βc/(1 + βc)). Lifted by: Anson's case on a mixed model (with that coupled
  key) is planned for 2.1; the rest is not scheduled.
- **A layer's potential step is read in Series only as chronocoulometry.** With a surface
  model and CA (a current) the Series tab says **`A series of potential steps of currents
  reads Cottrell's line, which a surface layer has not: choose Chronocoulometry (its
  charge, read as q against t^½), run the layer's CA in Simulate, or choose CV or LSV for
  a series.`** From the library (`series.run`, `api.run_series`) such a series runs, but
  every row's status says **`a surface layer has no Cottrell line: read its charge
  (observation 'charge', Anson)`**, and a Nernstian layer's rows carry the engine's Dirac
  refusal. Scope: a CA of currents of a surface model in a series. Why: a layer's current
  is not I ∝ t^-½. Lifted by: none planned (chronocoulometry is the reading, 6.5.1).
- **The command line fits every file at the model's own pH.** In Fit data a square scheme
  (surface or a mixed layer's) or a pH-dependent mechanism takes each file's pH from its
  name, editable in the file table; `fit_folder.py` and `batch` build each sweep without a
  pH, so every file runs at the pH the fit.yaml's model holds. Scope: CLI/batch fits of
  pH-dependent models (mixed layers' squares, surface squares and mechanisms alike). Why:
  `batch` reads no per-file pH. Lifted by: not scheduled.
- **A mixed model is not fitted to a CA.** A fit.yaml with a mixed model and a CA is
  refused with **`mixed models are fitted to CV or LSV, not CA`** (a staircase CV or LSV
  and a pulse technique, NPV, DPV or SWV, are fitted); the app's Fit data says *Fitting a
  potential step (CA or chronocoulometry) is offered for solution models only*, and the
  library's `fit.fit_sweeps` refuses any CA sweep with **`only CV or LSV can be fitted by
  simulation`** (checked). Surface models are refused the same way. Scope: fits
  on every path; Simulate still runs the mixed model's CA. Why: a fit by simulation reads
  sweeps (potential-indexed CVs, LSVs, staircases and pulses); a step is fitted only for
  a solution model, on Cottrell's line in the app. Lifted by: none planned.
- **A film behind R_u sampled very early after a potential step is refused.** A CA (one
  potential step) of a finite film with R_u > 0 whose first output comes earlier than 1e-4
  of the step's duration is refused with **`a film CA behind R_u first sampled <t> s after
  its step is refused (earlier than 0.0001 of the step's duration): its grid there makes
  the run take past 10 min (measured); start sampling at <t_min> s or later after the step
  (0.0001 of its <duration> s), or set R_u = 0`**. Scope: finite films, one-step
  programmes, R_u > 0; at R_u = 0 the same run goes through. Why: the film's grid near the
  face is sized from the first output time and stiffens against the R_u coupling.
  Re-measured on the 2.0 core (200 Ω, τ 0.02–5 s, steps of 0.1–10 s): with the first output
  at 1e-4 of the step's duration a run took 3–80 s; at 1e-5, 25–271 s with C_dl 1e-7 F and,
  with C_dl = 0, 755 s to past 15 min for τ 0.02–0.2 s (51 s at τ 5 s). The bound stays.
  Lifted by: none planned.
- **Instrument pulse files are not read as pulse data.** NPV, DPV, SWV and cyclic SWV
  run in the app, a fit.yaml and `fit_folder.py`, but a PalmSens session's pulse
  curves, and NOVA or EC-Lab pulse exports, are not imported: Fit data and
  `fit_folder.py` read text files of the potential and the datum, with the programme
  typed in the sidebar or the fit.yaml. Scope: import only. Why: each instrument's
  technique codes, method keys, sampling and amplitude convention must be read from its
  own files, not guessed. Lifted by: a 2.x candidate, once real instrument files are at hand.
- **Series reads no NPV.** With an NPV the Series tab says **`An NPV is a wave with no peak
  to read: a series reads DPV, SWV, CV, LSV or a step. Simulate each NPV in Simulate.`**,
  and `series.run` refuses it (`a series reads CV, LSV, CA, DPV or SWV runs (an NPV is a
  wave, with no peak to read)`). Scope: Series, NPV only (DPV and SWV series run). Why: the
  series reads peaks or lines, and an NPV is a sigmoidal wave; a plateau or E₁/₂ reader
  would be a new diagnostic. Lifted by: none planned.
- **A pulse series in the app runs without C_dl.** The Series tab's DPV and SWV series
  run without a double layer, as Simulate's pulses do (Simulate takes a capacitance on a
  CV or LSV ramp only), so `background_A` is 0 there and `signal_to_background` empty.
  The capacitive background is read from a script: `echemlab.api.run_series(...,
  Cdl_uF=...)` or `series.run` with a simulate function that runs C_dl (6.9). Scope: the
  app's Series and Simulate tabs, pulses. Lifted by: none planned (an app task, after a C_dl
  for pulses in Simulate).
- **A pulse fit in the app or a fit.yaml has no potential window.** It fits every datum
  of the file; segments, windows, background and cycles are refused for pulses. Scope:
  the app and fit.yaml only: the library's `fit.Sweep(window=(lo, hi))` already limits a
  pulse fit to one potential window. Lifted by: none planned; possible if asked for.
- **A mixed model with a finite film runs CV and LSV only.** A staircase, a step or a
  pulse of a mixed model whose layer is a finite film is refused with **`a finite film in
  a mixed model runs ramps only for now (its film block, built for sweeps, is not
  measured on programmes): simulate or fit it as a CV/LSV`**. Scope: mixed models only;
  a surface film runs all of them. Why: its film block reads the scan rate for its grid.
  Lifted by: none planned.
- **A finite film is not fitted on a staircase or a pulse.** The fit is refused with
  **`a staircase fit of a finite film is held: …`** or **`a <technique> fit of a finite
  film is held: its legs run as a staircase's do …`**; simulating them works. Why: a
  film's constant legs restart the integrator one by one (no exact holds for a film), and
  a film staircase measured 17–50 times a ramp per simulation, above the 20× a fit
  allows; pulses were not measured and follow the staircase's rule. Cheaper restarts do
  not lift it: a leg's cost is its step-response transient (~90 steps a leg), not the
  restart (reusing a leg's Jacobian and first step saved ≤ 5 %), and 2.0's
  pure-NumPy speed-up (~1.3× behind R_u at C_dl = 0) is far from the 17–50× gap. Lifted
  by: research only, parked (a hold propagator with an implicit boundary).
- **A pulse scan above 2,500 legs is refused.** It says **`<technique>: <n> legs is
  above the limit of 2500 (about <t> s per simulation before cheap restarts): use a
  larger step or a shorter scan`**. Scope: every pulse technique; the scan is refused,
  never cut short. The estimate takes 35 ms per leg, or 80 ms per leg behind R_u when the
  run goes through `engine.run` (which passes the model's R_u; elsewhere it quotes the
  35 ms figure). Why: each leg restarts the integrator, which is costly behind R_u (see
  [12.3](#123-performance)). Provisional limit. Cheaper restarts do not lift it (a leg's
  cost is its step-response transient); a pure-NumPy speed-up made a leg behind R_u at
  C_dl = 0 about 1.3× cheaper without changing the limit. Lifted by: research only, parked.
- **A sigmoid R_u(E_eff) with several Kirchhoff roots is refused at C_dl = 0.** Where the
  film's resistance drops steeply enough with E_eff, (E − E_eff)/R_u(E_eff) = i(E_eff) can
  have two or three solutions (a bistable ohmic drop). With C_dl = 0 the core would have to
  pick one, so it stops with **`the R_u law SigmoidResistance gives the Kirchhoff residual
  ... N roots in [lo, hi] V at E = ... V (bistable ohmic drop): refused at C_dl = 0 rather
  than one picked; give C_dl > 0`**. Scope: the core's `resistance=` and
  `surface.simulate`'s (layers and films), `mixed.simulate`'s and `engine.run`'s, and a
  fit.yaml's `resistance: {law: sigmoid}`, on every technique. With C_dl > 0 the run goes
  through: it follows one branch and jumps where it ends (hysteresis), and its metadata
  records that E_eff jumped. Lifted by: none planned; give a C_dl > 0.
- **The Series tab runs without the cell's R_u law and R_p.** The sidebar's cell group
  reaches Simulate (its convergence check too), Fit data, the manifests and the
  session; the Series tab runs each value with the model's constant R_u only and says so
  above its plot (*This series runs without the cell group's R_u law and R_p …*).
  Scope: the Series tab. Lifted by: a 2.x candidate (an app task).
- **Two R_u-law combinations run without an independent check.** NPV, DPV and SWV with
  R_p behind R_u, and a mixed model with an R_u law and a CPE together, run on the core
  and pass its equal-ends and record tests, but no closed form or hand integration checks
  them (the staircase, step and sweep cases have one). Scope: those two combinations.
  Lifted by: none planned (a test task, judged minor).
- **An R_u law that reads the film's state in a mixed model is refused.** A mixed model's
  film block holds amounts, not a fraction, so `MixingResistance` on it stops with **`an
  R_u law that reads the film's state in a mixed model: its film block's content holds
  amounts (mol m⁻²), no fraction to read; use SigmoidResistance (E_eff) or a layer`**.
  Scope: mixed models with `tau_film_s`; a mixed layer and surface films take it.
  Lifted by: not scheduled.
- **An R_u law or R_p behind R_u on a repulsive Frumkin layer, or at C_dl = 0 with strong
  ohmic feedback, is refused.** Behind R_u, a law or R_p runs on the native core only (the
  older layer path has no law), and the core does not take these two classes. A layer with
  g < 0 is refused with **`an R_u law or R_p on a repulsive Frumkin layer (g < 0): the core
  misses the accuracy target there (~6e-6 of i_p) …; not yet planned`**; one at C_dl = 0
  whose feedback K = R_max·k_s·C_ads exceeds 300 with **`… K = R_max·k_s·C_ads = <K> > 300:
  the core's step collapses there …; give C_dl > 0`**. Scope: surface layers with a law (K
  judged at the law's R_max) or with R_p behind a constant R_u, where R_u is too large for
  the R_u → 0 limit: a tiny R_u runs the R_u = 0 path (these classes included) when an
  a-priori bound on the current error is ≤ 1e-5 of the faradaic peak
  (`metadata["cell_route"]` records the bound; on a layer of Γ 1e-8 mol cm⁻² at 0.1 V/s, up
  to R_u ≈ 4e-4 Ω). The bound needs two or more output times (one time is a sampled
  current, not an interval mean) and, at C_dl > 0, a Nernstian layer without a film: a
  kinetic layer's start-up makes the sampled charging's R_u·C_dl·di/dt unbounded; a kinetic
  layer with interaction coefficients (β, γ, λ, μ) has no bound at all (its peak can be far
  sharper than the bound assumes), so a repulsive kinetic layer is refused however small
  R_u; a repulsive Nernstian one takes the limit. Between the limit's reach and the core's
  the run is refused. R_p without R_u is E/R_p added to any run. Why: the core misses its
  accuracy target on a repulsive layer, and its step collapses under strong feedback at
  C_dl = 0; the R_u → 0 limit takes over only where its error is bounded. Lifted by: g < 0,
  a 2.x candidate; K > 300 at C_dl = 0, none planned (give a C_dl > 0).
- **An R_u law that reads the layer's state is refused on a dispersed layer (σ > 0).** It
  says **`an R_u law that reads the layer's state on a dispersed layer (σ > 0): its block
  holds per-site fractions and Γ-weighted amounts, no mean fraction to read`**; a law
  that reads an amount (`Gamma.*`) is refused on any layer. The sigmoid (it reads E_eff)
  runs. Why: the frozen block interface gives a dispersed layer's fractions per
  site only. Lifted by: none planned.
- **A CPE under a pulse technique is refused (use C_dl).** A constant-phase element
  (α < 1, Q > 0) in place of C_dl runs on sweeps, staircases, CA and chronocoulometry,
  but an NPV, DPV or SWV with a CPE is refused with **`a CPE under a pulse technique
  (NPV, DPV, SWV) is not modelled yet: use C_dl`** (every model kind, with or without
  R_u); a pulse fit refuses a CPE by its own message. α = 1 is the
  capacitor C_dl = Q and follows C_dl's support. Why: the CPE ladder was designed for
  staircases and steps only; a pulse samples short legs of very different lengths, whose
  ladder resolution and cost were not measured. Lifted by: none planned.
- **A CPE's α and Q take no fit limits.** In a CV, LSV or staircase fit with a CPE
  background, limits [lo, hi] on the exponent are refused, from the library with
  **`CPE.alpha takes no limits: its range is [0.5, 1]`** and from a fit.yaml with
  **`limits for 'CPE.alpha': only fitted shared parameters take limits`**; limits on Q
  (fitted through `Cdl_uF`, per file or shared) with **`limits for 'Cdl_uF': only fitted
  shared parameters take limits`**. With α free, a fit can drive it to about 0.60 and Q
  to unphysical values: the CPE absorbs part of the faradaic current (its Warburg-like
  tail). Scope: fits with a CPE. Workaround: hold α
  at a value measured independently (EIS) instead of fitting it. Lifted by: planned for
  2.x (limits on α inside [0.5, 1] and on Q, shared and per file, like other shared
  parameters).
- **Some fast equilibria are refused unless they run as algebraic rows.** Lumping (the
  default for steps marked fast) cannot reduce Marcus kinetics on a form of a fast
  equilibrium, parallel Butler–Volmer transfers between the same two groups with
  unequal α, or a slower step between two forms of one group; the builder says so,
  ending with **`(lumping cannot reduce this; it runs with the fast steps as algebraic
  rows: numerics.equilibrium 'algebraic', in the app Numerics → Fast equilibria)`**.
  Numerics → Fast equilibria → Algebraic rows runs them on the native solver
  ([3.2](03_simulate.md#fast-equilibria-lumped-or-algebraic-rows)), on a sphere,
  hemisphere or cylinder too, and a reversible second-order step marked fast
  too (library models and the builder; the notation refuses `[fast]` on a
  second-order line, **`only reversible (A = B) and protonation steps can be [fast]`**,
  because its check runs lumped). Lumping stays the default. Lifted by: none
  planned for the default; the option is the remedy.
- **The builder's k_b column is headed s⁻¹ whatever the step.** On a reversible
  second-order row k_b is in M^(1−p) s⁻¹ (p the products: s⁻¹ for one, M⁻¹ s⁻¹ for two,
  as in A + C ⇌ 2 B); the units table beside the editor gives the row's unit, the column
  title does not (renaming it would change the tables sessions store). A k_b left in a
  second-order row of a session saved by an earlier version, which ignored it, now makes the
  step reversible (the summary shows ⇌). Lifted by: none planned.
- **A second-order equilibrium as algebraic rows is refused beside a surface block.**
  `solution.simulate` stops with **`a second-order equilibrium as algebraic rows beside a
  surface block is not modelled; leave the step kinetic`**. Beside such rows a Nernstian
  transfer (k⁰ empty) runs on the fast Butler–Volmer stand-in (12.2), not on an exact
  Nernst row. One whose two sides both vanish in the bulk to second order (2 B ⇌ P + Q
  with no B, P or Q at the start) is refused with **`... degenerate in the bulk ...; leave
  it kinetic`**. Lifted by: none planned.
- **Steps marked fast are refused in mixed models, on either form.** A mixed model's
  solution side with a step marked fast stops with **`fast (lumped) equilibria are not
  built into mixed models: unmark the step and give its rates`**, whatever Fast
  equilibria says (the mixed form has no such choice). Why: the layer's own constraints
  at node 0 beside equilibrium rows are not projected jointly yet.
  Lifted by: none planned.
- **The Python API's resolution check refuses pulse techniques.** `echemlab.api.simulate(...,
  resolution_check=True)` on an NPV, DPV or SWV stops with **`the resolution check of a
  pulse technique is offered in the app only (it compares the plotted datum)`**: the app's
  check compares the datum it plots (Δi of an SWV), which the API does not build yet. Run
  the check in the Simulate tab, or leave it off. `run_series` does not vary a mixed model
  (neither does the app). See [14.10](14_python_api.md#1410-known-gaps). Lifted by: a 2.x
  candidate (the pulse datum built in the library).
- **Inputs past a resource budget are refused, and only Python raises a budget.** A data
  file, model file or run larger than its budget (`echemlab.api.Limits`: ten times the
  largest case shipped or tested, chapter 15.3) stops with **`LimitError`**, naming the
  budget: e.g. *max_rows: 250001 exceeds the budget of 200000 (lines of a text export)*. A
  script raises it with `limits=api.Limits(...)`; `fit_folder.py` and the app cannot, by
  design (a budget never comes from a file). A file `fit_folder.py` finds through a
  symbolic link is left out (15.5). Lifted by: none planned (by design).
- **No hard timeout.** `timeout_s` (14.11) is cooperative: a run, a fit's round or its
  end-of-fit resolution check in progress is not cut off, so a deadline is noticed up to
  one unit of work late (15.4). Lifted by: none planned (measured; run the call
  in a child process to have one).
- **Manifests withhold the instrument's identity and paths by default.** Since 2.0 a
  manifest records each input file's base name and SHA-256 and the instrument's method
  values, not a session's serial number, start time or measurement title, nor a data
  folder (15.8). `fit_folder.py --manifest-include instrument,paths` and
  `api.write_manifest(..., include=...)` record them; the app has no switch. A withheld
  title also leaves the curve labels built from it (`[title withheld] · scan 2`). A file
  name itself can identify a person: it is kept. Only the API's manifests carry the
  `untrusted_text` block. Lifted by: none planned (by design).

## 12.2 Accuracy

- **A predicted LOD covers the noise you give it and nothing else.** `api.predict_lod`
  (16.8) adds white noise, 1/f drift over the sample index and ADC steps to a noise-free
  run. It leaves out what often sets a real LOD: an unclean blank, drift between
  measurements, fouling, electrode-to-electrode variation and the double-layer
  background. Read it as a lower bound, or to rank designs. Its σ is per reported value
  (a DPV's δi, an SWV's Δi), so an instrument's per-sample σ needs √2 for a difference of
  two samples. Scope: the predicted LOD. Lifted by: none planned (by design); C_dl
  planned for 2.1.

- **A blank is read by linear interpolation at 5 mV steps and coarser**, by both
  `api.calibrate` and `api.predict_lod`: fewer than 5 data fall within ±10 mV of the
  standards' E_p (at 5 mV, for 99.5 % of the positions E_p can take between data; at 4 mV
  for 0.5 %), so the parabola is not used and the blank's SD is about σ, against 0.49σ at 2
  mV steps (measured on a 5 mV DPV: σ_blank/σ = 0.98 pooled over experiments). This roughly
  doubles the LOD at coarse steps. Scope: blanks of a pulse or CV calibration. Lifted by:
  none planned (use steps ≤ 2 mV; a three-point reading, as the standards get, is a
  possible follow-up).

- **A calibration's ±1σ and 95 % intervals are statistical only, and auto weights from 3
  replicates cover a little less than 95 %.** The peak reader's own systematic error is not
  in them: on synthetic DPVs (5 nA white noise, 2 mV steps, a sloping background) it moved
  the slope by −0.12 %, more than the slope's standard error. The slope's interval then
  covered the truth 74–77 % of the time (300 seeds). With the true peak heights fed to the
  line, the coverage was 95 %. The variance-function weights that `weights="auto"` chooses
  with 3 replicates per level covered 90 % on homoscedastic data and 89–92 % on
  heteroscedastic data (unweighted: 95 % and 73–75 %). The lack-of-fit p assumes one
  variance at every level; it is marked `approximate` otherwise. Scope: chapter 16's
  intervals and p, not its values. Lifted by: none planned (a reader bias is the
  baseline's; read chapter 16.2).

- **The pulse peak references are for a reversible couple at planar diffusion, and the DPV
  one is the effective-bulk approximation of Bard et al. (2022).** The Peak table's caption
  and `pulse_peaks.reference` give W½ and E_p − E₁/₂ of a Nernstian couple; a slow electron
  transfer, a coupled reaction, a layer, a film or a disc rim gives other values by design.
  The DPV width assumes the base period re-establishes the bulk (Bard et al., 2022,
  §8.4.2): a stationary electrode without renewal reads it 0.12 mV narrower at
  t_pulse/period = 0.02, ΔE_pulse = −2 mV and 2 mV steps. W½ is interpolated linearly
  between data: on the exact reversible datum at ΔE_pulse = −50 mV the reading is within
  0.05 mV of the closed form at 2–5 mV steps and 0.23 mV at 10 mV steps (measured). Scope:
  the references and the reading of very coarse data. Lifted by: none planned (2.0 added
  series of pulse variables, not other closed forms).

- **k_s from the SWV quasi-reversible maximum carries the table's own scheme.** The Series
  tab's k_s = κ_max·f_max uses Lovrić's (2010) κ_max (Table II.3.3), which his book
  computed with its own step scheme: the exact Langmuir layer read the same way peaks at κ
  = 0.8408 (point sampling, 5 mV steps) or 0.8579 (averaged over the last t_p/25) against
  the table's 0.88 at α 0.5 and nE_sw 50 mV, so the estimate reads 2–5 % high on an exact
  layer at those settings (measured, `test_pulse_series.py`); at other α, amplitudes, steps
  or windows no bound is measured. f_max itself comes from a parabola through three points
  of the series: a coarse grid adds its own error (the app's five-point example reads 10.9
  s⁻¹ for 10 s⁻¹). κ_max is given only on the table's nodes (α 0.1–0.9, nE_sw 15, 25, 30,
  40, 50 mV), in the row α on a reductive scan and 1 − α on an oxidative one (the table is
  for a reduction; earlier versions read the row α on both, so an oxidative scan at α ≠ 0.5
  took the wrong row: 0.97 for 0.94 at α 0.3, 50 mV). On an oxidative scan at α ≤ 0.3 the
  row read is 0.7–0.9, the table's least reliable (they miss Lovrić's own eq. II.3.69 by up
  to 0.077; Lovrić, 2010): II.3.69 itself gives 0.962 at α 0.3, 50 mV, between the old 0.97
  and the new 0.94, so there the corrected value is about as uncertain as the old one was
  wrong. The table also assumes the layer starts wholly in the scan's reactant form;
  echem-lab's starts at equilibrium at E_start, and the caption only notes it when more
  than 1 % is already converted (no bound on the error measured). The app gives k_s only
  for one Butler–Volmer couple on a Langmuir layer without square scheme, film,
  interactions, E⁰′ dispersion, Marcus kinetics or R_u. Scope: the Series tab's caption and
  `series.kappa_max`. Lifted by: none planned (a κ_max computed for the model's own α,
  amplitude, step and sampling would be a new diagnostic).

- **Point-sampled pulse currents behind R_u are bounded at 2e-8 of ΔE/R_u, not 1e-8.**
  The solver's point current is a backward difference over 1e-7 of the leg, so it reads
  about 1 ns early; on an RC transient that puts a sample off by up to 1.8e-8 of ΔE/R_u
  (at a leg as long as R_u·C_dl). The pulse test of a capacitor behind R_u therefore
  passes at 2e-8, an accepted exception to the usual bound.
  Averaged sampling and R_u = 0 are not affected. Lifted by: none planned.
- **Plain solution runs integrate on BDF, with a larger time error than before.** A run
  without algebraic rows, block states or a row of its own tolerance (a plain CV, LSV or CA
  with R_u = 0, or behind R_u with C_dl > 0) runs on BDF, about twice as fast. Its
  time-integration error at the preset is 1.1–25× MassMatrixRadau's: at most 3e-7 of the
  peak current, 1.5e-6 behind 2 kΩ with C_dl, far inside every accuracy test. Other runs,
  and every run with sensitivities, stay on MassMatrixRadau. The larger error is accepted
  for the speed. In an earlier version a BDF sweep restarted every 0.2 V for a fresh
  Jacobian moved the averaged sample there by up to ~2e-5 of the peak current at Normal;
  BDF is therefore a vendored copy that renews its Jacobian every 0.1 V of sweep without
  restarting, and limits its sweep steps to 0.2 V, so that noise is gone
  ([3.7](03_simulate.md#37-numerics-presets-and-the-convergence-check)).
- **Two kinds of simulated-current sensitivity are bounded at 1e-3, not 1e-4.** The
  core's derivatives of the current with respect to the fit's parameters (used by the
  fit) agree with refined finite differences to 1e-4 of each column's
  maximum, except: the C_dl column behind R_u at C_dl > 0 (up to 2.6e-4, at R_u·C_dl
  0.5–10 ms), and a kinetic couple's E⁰, k0 and α beside a reversible (Nernst) couple
  (up to 6.5e-4). Why: the sensitivities ride on the steps the current's own error
  control chose and do not change them, so on a long step where such a column changes
  fast its fixed-step derivative is less accurate. Both reach ≤ 2.2e-5 at rtol 1e-9 and
  stay 10–100× better than the finite differences they replace, so the looser bound is
  accepted. Lifted by: none planned.
- **A mixed model's film behind R_u: sensitivities bounded at 3e-3.** For a film losing
  material to the solution, behind R_u at C_dl = 0 (absolute form), the fit's analytic
  columns agree with refined finite differences to 3e-3 of each column's maximum, not
  1e-4: up to 2.2e-3 measured (τ; k_dis 2.0e-3, E⁰ 1.1e-3), for the same reason as the
  previous item (≤ 7.8e-5 at rtol 1e-10). The finite differences the fit would use there are
  worse (2e-3 to 1.8e-2), so the looser bound is accepted. The deviation form (C_dl > 0)
  keeps 1e-4. Lifted by: none planned.
- **Some models have no analytic sensitivities; their fit columns are differenced.** The
  core's derivatives of the simulated data cover solution models on ramps,
  staircases and pulses with or without R_u, and Langmuir and Frumkin surface layers in
  absolute form and in deviation form (the default for a fast Langmuir layer),
  Frumkin's coefficients started from 0 on a Langmuir layer included (both
  forms). They are not available for a reversible layer held by
  constraints, a finite film's own parameters, a layer inside a mixed model, the surface
  square scheme, E⁰ dispersion σ, Marcus λ, a block with algebraic rows, an R_u law, R_p
  or a CPE. For those parameters
  the fit falls back to finite differences, as before: slower and about 100× less
  accurate, but correct. Lifted by: none planned.
- **Some fits keep finite differences, or difference some of their parameters.** A fit
  (solution models on CV/LSV; surface layers, films, mixed models, staircases, CA currents
  and pulses) takes its Jacobian from the native core's sensitivities. Kept on finite
  differences, the whole fit: a surface layer that runs on an old path (the held classes
  behind R_u, such as a slow layer below k_s·t_scale 1, the coupled surface fit of 12.3's
  speed targets), the reversible closed forms and the negligible-drop shortcut; an R_u law,
  R_p or a CPE; chronocoulometry (charge data); lumped fast steps, or fast steps run as
  algebraic rows (Fast equilibria → Algebraic rows). Differenced parameter by parameter
  inside an otherwise analytic Jacobian: a mixed model's diffusion coefficients and bulk
  concentration, a D(θ) film's τ ratio, Marcus λ, a dispersion's σ, a square scheme's keys,
  the surface area, and every parameter of the previous item. A film's own parameters and a
  mixed layer's and exchanges' parameters are analytic, and so are those of a mixed model's
  film losing material to the solution (behind R_u at the 3e-3 bound above). The results
  are the same within the differences' noise; only cost and Jacobian accuracy differ.
  Lifted by: a follow-up for D and the bulk in mixed models (the core has to add a block's
  share to its own, a solution.py change; not scheduled); for second-order steps, which run
  on the native solver, their rate constants are still differenced (a model with a
  second-order step has no constant chemistry matrix to differentiate; none planned).
- **SWV against Table 2.3 of Mirčeski et al. (2007): the table carries the book's step scheme.**
  The simulated quasireversible maximum of a surface layer lies 2.5 % below the tabulated
  value with their sampling (4.5 % at 50 mV with point samples). The book's first-order
  scheme, its eq. 2.97 at 25 increments per half-period, reproduces the table's 0.88 and
  1.19 (Mirčeski et al., 2007, eq. 2.97, printed p. 61; Table 2.3, printed p. 66); the exact
  model gives 0.8581 and 1.1602, and the slow tests hold echem-lab to those. Do not use the
  table as a check of an SWV result at better than a few per cent.
- **A strongly self-accelerating kinetic layer has no narrowest-width bound.** In a kinetic
  one-couple layer with interaction coefficients, the reduction rate's exponent grows by c
  = 2(β − γ) per unit conversion and the oxidation's by c = 2(λ − μ). Past c ≈ 3.2 the peak
  runs away: λ = γ = 5 draws a 0.18 mV anodic spike. The step limit's width scale
  (`peak_scale_V`) then stays at a floor of 0.25 × 2.45 RT/nF and bounds nothing, unless
  the layer's Frumkin attraction (g > 0) narrows the scale below the runaway width anyway
  (then it still bounds; past c = 8 never). The adaptive step still resolves the spike (8×
  finer limits move the current by 3e-10 of i_p). But a tiny R_u is no longer taken as
  negligible: such a layer runs on the native core behind it (λ = γ = 5 at 1e-9 Ω: 1.4e-10
  of i_p from R_u = 0). Why: the width falls as ~e^(−c), and a scale that followed it would
  cost unbounded steps. Lifted by: none planned.
- **The sigmoid R_u's root-count check samples at w/8.** When its analytic bound fails,
  the C_dl = 0 root counts the roots of the Kirchhoff residual from its signs at points
  w/8 apart (w the sigmoid's width) in the window where the residual can rise. Two roots
  closer than that (a fold met almost tangentially) can go unseen, and one of them is then
  returned without a refusal. Lifted by: none planned.
- **A jump of E_eff under a sigmoid R_u at C_dl > 0 is detected at output times only.** The
  metadata flag `resistance.e_eff_jumped` is set when the jump is seen at a sample; a jump
  and return between two output samples is not recorded. Sample more finely to catch it.
  Lifted by: none planned.
- **An R_u law that reads E_eff at C_dl = 0 on a reversible layer runs at 1.1e-4 of i_p,
  not 1e-5.** In this case a Nernstian layer behind R_u runs as Butler–Volmer at
  k_s = 1e6 s⁻¹, measured 0.9–1.1e-4 of i_p off Nernst at 10 V/s (the accuracy target
  behind R_u is 1e-5); the metadata says so (`surface_path_held`). Otherwise (a constant
  R_u, a law that reads the layer or nothing, a law reading E_eff with C_dl > 0, and R_p) it
  runs as exact Nernst constraints. A law reading E_eff is not run beside algebraic rows
  at C = 0 (its uniqueness check is the root's). Give a finite k_s if you know it, or
  C_dl > 0. Lifted by: none planned (the core's refusal stays).
- **A reversible layer behind R_u on a staircase, a step or a pulse is refused.** The
  message reads **`a Nernstian (reversible) step behind R_u: the core runs it as
  Butler–Volmer at k_s = 1e6 s⁻¹, ~1e-4 of i_p off; not yet planned`**. The
  Nernst-constraint block was measured there: on a staircase it runs behind 100 Ω (its
  averaged data equal the R_u = 0 closed form to 8e-12, ~30 s per CV) but stops behind
  ≤ 1 Ω, where each jump's transient R_u·C_layer (down to 1e-14 s) leaves the multiplier
  at round-off. Scope: surface layers (and mixed models) with every step reversible,
  R_u > 0. Workaround: simulate or fit it as a CV/LSV, give a finite k_s, or set R_u = 0.
  Lifted by: a 2.x candidate (projecting the layer at a jump whose transient is far
  shorter than the first sample; how the core would learn the layer's largest
  capacitance is not yet designed).
- **A reversible layer behind R_u carries a content floor of 1e-9.** A layer whose every
  step is reversible runs behind R_u (constant, a law, or with R_p) as exact Nernst
  constraints in ln-content states (`layers.ReversibleLayerBlock`). Once a state's fraction
  falls below ε = `layers.LAYER_CONTENT_FLOOR` = 1e-9 (a spent layer behind a large R_u, or
  the minority far ahead of the wave), its ln-content moves as if its content were ε:
  without this the spent layer's relaxation (time scales down to n·f·R_u·FAΓ·e⁻⁴⁵) falls
  below the double spacing of t and the run stops. The floor does not apply to an R_u law
  reading E_eff at C_dl = 0 (above), which runs the layer as Butler–Volmer, not as Nernst
  constraints. Bounds, tested: the layer's books are off by at most ε per unit of ln-content
  travelled below ln ε, per state (a CV from 6 V ahead of E⁰ books 2.2e-7 of Γ less, moving
  i_p by 1e-7); once settled where a content is below ε (ahead of the wave, the spent tail;
  not during the collapse itself) the current is at most 4ε × the R_u = 0 Langmuir peak
  n²F²AΓ|v|/4RT (tested on one couple). ε = 1e-10 instead of 1e-9 moves the i_p of the
  validation case E4 (`test_e4_feldberg_asymptote`) by 1e-7; 1e-6 would move it by 1e-4 (the
  books' bound at that ε). Lifted by: none planned (it is the model's choice, not a gap).
- **A Frumkin layer past νGθ_T = 2 under a pulse is checked away from its spinodals
  only.** Such a layer runs NPV, DPV and SWV (and staircases and steps) and its result
  carries the flag **`Frumkin g > 2 on constant legs (a staircase or a step): the phase
  switch inside a constant leg is time-driven …`**. An NPV of it matched the isotherm's
  branch to 1e-8 of FAΓ/t_p at pulses 20 mV or more past the upper spinodal or 50 mV
  below the lower one; between them the switch is slow and time-driven, and nothing has
  checked the solver's steps there. Treat data within a few tens of mV of a spinodal as
  unverified. Lifted by: none planned.

- **A mixed model's layer at k_s ≳ 1e4 s⁻¹ is outside the accuracy target (1e-5 of i_p).**
  The layer of a mixed model integrates its absolute fractions (an exchange changes its
  total, so the deviation form the layer alone uses does not apply), and the error of that
  form in the current grows as k_s·t·rtol. Its rows run at rtol 1e-10, which keeps a
  Langmuir layer within that target of the layer alone up to k_s 1e3 s⁻¹ (on a CV at 0.1
  V/s: 5e-8 of i_p at k_s 50 s⁻¹, 1.2e-6 at 1e3 s⁻¹), but not beyond: 2.7e-5 at 1e4 s⁻¹ and
  4.9e-5 at 1e5 s⁻¹ (at the core's default rtol, 1.1e-4 and 8.9e-5). Behind R_u (200 Ω) the
  error is smaller (1e-7 at 1e3 s⁻¹). Scope: mixed models with a kinetic couple of k_s
  above ~1e4 s⁻¹ (a slower scan helps: the error scales with k_s·t). Lifted by: a 2.x
  candidate (the relative form of the mixed layer).

- **The exchanges of an interacting mixed layer are Langmuir.** In a mixed model whose
  layer has Frumkin interactions, the layer's own redox equilibrium is Frumkin's, but its
  uptake and release rates carry no Frumkin factor (metadata `exchange_activity`). Laviron
  (1974, eqs. 1–2) puts each species' own interaction term in its adsorption equilibrium
  with the solution; the four coefficients β, γ, λ, μ the model takes (Laviron & Roullier, 1980)
  do not determine those terms, so they cannot be filled in from them. Scope: mixed models
  with an interacting layer and an exchange; with fast exchange the layer's equilibrium
  with the solution is Langmuir's, not Laviron's. Lifting it needs per-species interaction
  constants (a_O, a_R, a_OR). Lifted by: a 2.x candidate (the test reference's
  `Exchange.activity` hook is ready to check it).
- **A reversible layer in a mixed model runs at k_s 1e6 s⁻¹.** Its couples (a reversible
  square: its one lumped couple) are Butler–Volmer at 1e6 s⁻¹ on the mixed layer's absolute
  form, so they fall under the row above on k_s ≳ 1e4 s⁻¹: 6.8e-5 of i_p against the layer
  alone on a CV at 0.1 V/s (R_u 0), 1.1e-7 behind R_u. The layer alone runs as Nernst
  constraints; a mixed model does not: its block carries the exchange and dissolution
  channels into the solution, which the constraint block has not, and a Nernstian solution
  couple beside it shares node 0 in a block whose internal constraints the core does not
  project. Its exchanges on a protonated or bare form act on the form's pool with the
  form's share at the square's pH (protonation at equilibrium, exact only when protonation
  is faster than the exchange). Lifted by: a 2.x candidate.

- **A three-electron couple swept far past E⁰ can fail on the default integrator.** A plain
  CV of an n = 3 Butler–Volmer couple with n·|E − E⁰| beyond about 2 V (±0.7 V and wider)
  can stop with the solver's `Required step size` error, depending on k⁰ and the scan rate
  (2 of the 20 n = 3 cases surveyed; 8 failed before the current BDF), and at ±1.2 V (n·|E
  − E⁰| = 3.6 V) the curve is 1e-4 to 8e-4 of i_p off. Why: such a run is class (c), on
  BDF, and its electrode rates change by up to e^±140 over the window. n = 2 over ±1 V,
  which failed before the current BDF, now runs within 6e-7 of i_p
  ([3.7](03_simulate.md#37-numerics-presets-and-the-convergence-check)). Scope: n ≥ 3 on
  very wide windows. Workaround: a narrower window. Lifted by: none planned.

- **A mixed model at ±2 V windows with k_s ≈ 1e6 s⁻¹ behind R_u with C_dl = 0 fails to
  converge.** The run stops with the solver's `Required step size` error, with or without
  exchange channels; the earlier mixed-layer block failed the same way. Scope: mixed models with
  a very fast kinetic couple on a wide window behind R_u and no double-layer capacitance.
  Workaround: give C_dl > 0. Lifted by: a 2.x candidate.

- **Behind a few milliohms at C_dl = 0, round-off can stop the exact form.** With no
  double-layer capacitance the potential at the electrode, E_eff = E − (ohmic drop), is
  known only to the last bit of E (5.6e-17 V at 0.3 V); behind R_u of milliohms one bit
  is a current of ~5e-14 A through R_u, hundreds of times what the state of a reversible
  couple may move within its tolerance. Since 2.0 the C = 0 row carries the drop itself
  (11.10.3), which cured the failure found behind 0.05 Ω and most of those behind 1–3 Ω (next
  entry), but not this scale.
  Two cases are known. (a) A reversible solution couple (on its exact Nernst condition)
  on a 5 mV staircase behind 1–10 mΩ can fail on the exact form; the run is then repeated
  on the Kirchhoff root, which runs it, and its metadata `kirchhoff_fallback` keeps the
  first message. Behind 10 mΩ (CV staircase 0.3 → −0.3 V at 0.1 V/s, 1 mM, 7 mm²) the
  root's result is 5.5e-6 of i_p from the exact form's before 2.0, which ran it; from 1 to
  5 mΩ both fell back. (b) A reversible Frumkin layer (g = 1.8, Γ 1e-10 mol cm⁻², 1 mm²,
  CV ±0.3 V at 0.1 V/s) behind 1–2 mΩ can stop on isolated values of R_u with
  **`Newton on the index-1 rows did not converge in 30 iterations (refused class: C = 0
  behind R_u on the algebraic E_eff row; ...)`** at the vertex (t = 6 s). Which values
  stop depends on the processor's round-off: on an x86 processor, of 1.00–1.50 mΩ in steps of
  0.05 mΩ, only 1.50 mΩ stops; on an ARM processor (Apple M2) 1 mΩ stops and 1.212 mΩ runs
  (1.21 mΩ stopped on x86 before 2.0). Where it runs, the drop moves the curve by less than 1e-6 of
  i_p (4.7e-7 at 1 mΩ). Workaround: R_u = 0 (the drop is below 1e-6 of i_p) or a
  C_dl > 0. Scope: C_dl = 0 behind R_u of milliohms. Lifted by: none planned.

- **An ideal (Langmuir) layer at C_dl = 0 behind ohms can stop at its first leg.** The
  gallery's `01_ideal_layer` (CV −0.1 → 0.5 V at 0.1 V/s) can stop with **`native solver
  failed: Required step size is less than spacing between numbers. (piece 1 of 1, from t =
  0.0 s) (refused class: C = 0 behind R_u on the algebraic E_eff row; ...)`**. Measured on
  an x86 processor: on 1 mm² it stops at every R_u tried from 0.45 to 8 Ω and at 12 and
  15 Ω, and runs at 0.4 Ω and below, at 10 Ω and from 20 Ω (before 2.0 made the drop the
  row's state it stopped from 0.5 to 30 Ω). On its own 7.07 mm² (and on 7.0 mm²), behind
  1–3 Ω in steps of 0.1 Ω, it runs at 14 of the 21 values (before: 2 and 3 of 21); isolated
  values stop (1.0–1.3, 1.9, 2.1 and 2.6 Ω on 7.07 mm²; 1.2, 1.3, 1.6, 1.8, 2.1, 2.6 and
  2.9 Ω on 7.0 mm²), and where it runs it is within 6e-6 of i_p of a 1 pF run. Why: the
  layer reads E_eff = E − (drop) rounded to the last bit of E, and its algebraic state moves
  by many of its tolerances per bit; the drop as the row's state removed one of the two
  roundings, not this one. Workaround: a C_dl > 0 (1 pF runs it). Scope: reversible layers
  at C_dl = 0 behind ohms; which R_u fail depends on the area, Γ and the processor's
  round-off, so another machine stops at other values. Lifted by: planned for 2.x (reading
  the overpotential without rounding E_eff changes the interface between the electrode row
  and the surface layer).

- **Some reversible couples still run as fast Butler–Volmer (1.5e-5 of i_p).** A
  reversible (Nernstian) couple in solution is an exact Nernst condition at the
  electrode; it stays Butler–Volmer at k₀ = max(1 m/s, 1e5·D/L) (the 1.x stand-in, within
  ~1.5e-5 of i_p of the exact curve on the planar CV, inside the usual 5e-5) for two or
  more reversible couples behind R_u with C_dl = 0 (or one beside a library block with
  algebraic rows there, 12.1), for a cycle of transfers (A/B, B/C,
  A/C), with an R_u law that reads E_eff at C_dl = 0, on BDF, and on a staircase or
  pulse without R_u beside fast steps run as algebraic rows whose transfers' electron
  counts do not close over the fast steps (the rate form, where a Nernst row would be
  refused on a CV; with no library block with algebraic rows in the run). The run's metadata says
  which: `nernst_rows` lists the couples on the exact condition. Fitting runs of one model
  where one takes the stand-in and another the exact form mixes the two (a difference of
  the stand-in's size). Staircases and pulses without R_u (SWV, DPV, NPV,
  staircase CV) take the exact form, except the rate-form case above. Lifted by: none
  planned (several couples at C_dl = 0 and a cycle need a different constraint form).
- **A chronocoulometric step on a reversible couple reads a small charge at t = 0.** The
  sample at t = 0 (just after the step) holds the charge of the electrode's first mesh
  cell, converted at once by the exact Nernst condition: −0.79 nC for 1 mm² and
  1 mM at the default mesh, halving with each mesh refinement, against −91 nC at 1 ms.
  Every later sample is as before (the fast Butler–Volmer of earlier versions spent the
  same charge in ~1e-11 s). Without R_u the charge from the bulk to E_start is counted too,
  so from an E_start that is not at rest q(t) is the same as from one
  that is. Leave the t = 0 point out of an Anson plot (the Series tab's
  chronocoulometry reading always does, 6.5.1). Lifted by: none planned.
- **A chronocoulometry series reads its Anson window from a first-order rate exact for one
  couple only, and the app sets no window.** The status *window too short* compares the
  window's start with 5/κ, κ the Butler–Volmer relaxation of one Langmuir couple after the
  step (exact there: in 6.5.1's example k_s = 10 s⁻¹ is flagged for a window from 1 ms
  against 1.46 ms advised, and reads Γ 3e-4 low). With several couples, interactions,
  dispersion, a square scheme or Marcus kinetics κ is an estimate (k_s alone for the last
  two; interactions and slow protonations can relax more slowly still), and the status says
  **`advised window is an estimate for this layer`**: check the window yourself by moving
  t_min. Behind R_u with C_dl = 0 a layer's own RC-like charging is not in the threshold
  (only R_u·C_dl is). In the app the series runs without C_dl (Q_dl = 0) and fits every
  point after the first; `series.run(..., t_min=, t_max=, Cdl_F=)` sets them. Double-step
  chronocoulometry (Christie et al., 1967), which separates adsorbed reactant from adsorbed
  product, is not offered: it needs a second step in the waveform. Scope: chronocoulometry
  series (6.5.1). Lifted by: a 2.x candidate (noted for 2.1).
- **A mixed model whose layer starts emptied reads its start-up current at t = 0 only on
  a sweep.** Behind R_u with C_dl = 0, a layer state exchanging with a species absent
  from the bulk starts emptied, so the cell is not at rest at E_start. On a CV or LSV the
  sampled (point) current at t = 0 reports that start's current, (E_start − E_eff(0))/R_u
  (4.12 mA on mixed_model.yaml at 100 Ω, 1.6 µA one sample later); the default
  interval-averaged current reads the charge passed over the first interval instead
  (0.27 mA there). A programme whose first leg steps at t = 0 (CA, a staircase) and a
  cell with R_p still read the usual t = 0 value (0, or E_eff(0)/R_p) there. Leave the
  t = 0 point out when comparing such runs. Lifted by: none planned.

## 12.3 Performance

- **The adaptive grid is slower and larger than the fixed grid, not faster.** With
  `numerics.grid: adaptive`
  ([3.2](03_simulate.md#spatial-grid-fixed-or-adaptive-scripts-and-fityaml)) a run is made
  twice, and the patched grid is never coarser than the fixed one. On the EE front of the
  validation case D9 it reached the fixed grid's accuracy class with 757 to 970 points
  against 493 to 592, and took longer (its node-count target not met). A coarse first-run
  grid without the fixed grid as floor met that node count on D9 but failed C10 (2.7e-5
  against 5e-6). Coarsening the grid is a separate, measured step. Lifted by: none planned
  (the adaptive grid stays an opt-in for robustness, its node-count target accepted unmet).
- **Staircases on second-order chemistry are integrated hold by hold.** Exact propagation
  of a staircase's holds needs a model linear in the concentrations, so a
  staircase, SWV, DPV or NPV of a model with a second-order step runs every hold on the
  integrator: a 240-step CV staircase of EC₂ took 14.8 s against 8.7 s for the same
  staircase with a first-order step (one run each, on a loaded machine). A PalmSens CV of
  such a model still fits on the staircase by default, as a first-order model does: the
  slower fit is accepted. Lifted by: none planned.
- **An extreme reaction front in solution is about 10× slower than other second-order
  runs.** Comproportionation A + C ⇌ 2 B at k_f = 5·10¹⁰ M⁻¹ s⁻¹ with D_B = 4D (the EE
  front of the validation case D9, 1 V/s) takes 3.3 s on the default integrator, against
  0.35–1.7 s for EC₂, DISP1 and a catalysis front (loaded machine); its time bound is
  10 s. Why: the time steps follow the front as it moves away from the electrode (14.8 k
  RHS), not the mesh. Lifted by: none planned (the adaptive grid is not faster: see 12.3).

- **Three speed targets of 2.0 are not reached (they are no slower than 1.x).** A run
  against 1.x measured: the coupled surface fit at 12.1 s against its ≤ 5 s target (1.x:
  12.3 s); a 242-step SWV at 3.13 s against ≤ 2 s (Soft Potato's SWV: 10.4 s); the app
  loading `fit_simple_ec.yaml` at 23 s against ≤ 5 s (1.x: 23 s, the load's own fit).
  They are targets not reached, not regressions. Lifted by: a faster path, a 2.x
  candidate (the adaptive grid is not faster).
- **Two surface runs are slower than in 1.x.** A finite-rate layer at R_u = 0 (k_s
  0.1 s⁻¹, one 0.7 V CV, 2,801 points) takes 0.173 s against 1.x's 0.098 s
  (its bound 0.15 s); the app loading `fit_surface_film.yaml` takes 1.96 s against
  1.16 s (within its 5 s target). Cause (profiled once): both run on the native
  core's mass-matrix Radau, whose cost here is per step and per right-hand side, not per
  state. The layer has one state, but each of the core's ~880 steps solves the collocation
  system and each of ~6,800 right-hand sides assembles the generic block (1.x's
  `_kinetic_layer` integrated the one deviation directly). The film fixture's Nernstian
  film (τ 0.8 s, 200 cells) takes ~1,170 steps and ~17,000 block evaluations, each
  recomputing the Nernst populations of every couple: 2.2 s for the curve against 0.21 s
  on 1.x's path, most of the load's difference. Lifted by: a faster path, a 2.x
  candidate.

- **Fast equilibria as algebraic rows cost ~1.7× a lumped run.** With Numerics → Fast
  equilibria → Algebraic rows every form keeps its own state and each fast step adds a
  row per mesh point: a CE CV took 0.26 s against 0.15 s lumped (2,813 against 2,175
  right-hand-side evaluations). A fit multiplies it. Lumped stays the default for
  the steps it can reduce. On a staircase or pulse without R_u the gap is wider: the
  lumped model holds every step exactly, while with algebraic rows no step is held
  exactly and every one runs on the integrator. A CE staircase CV of 200 steps (5 mV,
  0.1 V/s) took 7.1 s against 1.7 s lumped (×4.3, the same currents to 3e-9 of the
  peak). Where lumping reduces the model, keep it for staircases and pulses. Lifted
  by: none planned (the per-run cost).

- **A staircase or pulse on a reversible couple without R_u costs ~1.3× what it did with
  the fast Butler–Volmer stand-in.** Such a run holds the exact Nernst condition on every
  step (12.2) instead of the stand-in; the exact-hold solver then also eliminates the
  condition's multiplier on each step. An SWV, DPV or NPV of 242 steps measured 1.0–1.2 s
  against 0.7–0.9 s (median of 3, interleaved, same machine and load); EE, ECE and an EC
  with a reversible chemical step 1.1–1.5× (single runs, the machine loaded). A fit
  multiplies it. Lifted by: none planned (the difference is the elimination's own cost per
  step).

- **A mixed model with a finite film fits more slowly.** The film of a mixed model (which
  can lose material at its outer face by release or dissolution) is simulated in
  deviation form, which costs 1.3–1.7× the time of the absolute form per fit: the
  shipped example fit took 308–312 s against 179–185 s (serial runs). The fits take the
  same number of iterations; the cost is per simulation. The deviation form was kept for
  its accuracy on thin, fast films. A fit of one file in the app now runs its Jacobian
  columns in parallel; the batch fit (`fit_folder.py`) still fits one file per process
  and is unchanged. Lifted by: none planned (the per-simulation cost).
- **A CPE behind R_u runs 1.8–3.9× slower than in 1.x on layers and films.** A surface
  layer or finite film with a constant-phase element (α < 1) behind R_u > 0 now runs on
  the same solver as with C_dl (which is what lets the Frumkin phase layer take a CPE
  behind R_u); one CV measured 1.2–1.8 s against 0.4–0.6 s in 1.x (a BV layer at k_s 10
  and at 1e4 s⁻¹, a Nernstian film). The CPE itself adds 1.1–1.25× to the same run with
  C_dl; the rest is that solver's cost with C_dl, already in 2.0. A fit multiplies it.
  Lifted by: a faster path, a 2.x candidate.
- **A CPE behind R_u on a staircase costs more than the same run with C_dl.** A
  staircase or step behind R_u > 0 with a constant-phase element (α < 1) carries its R–C
  ladder (44–49 branches) through every potential jump: on a staircase CV of 180 steps
  it took 1.16× the integrator's work (right-hand-side evaluations) of the same run with
  a capacitor equal to the ladder's C_∞ (averaged, or sampled at the step's end) and
  1.56× sampled in a 2 ms window, where the ladder must resolve the window; other
  programmes were not measured. The run with C_dl is itself slow behind R_u (each step restarts the
  integrator: ~150,000 right-hand-side evaluations for that CV, against ~6,000 for a
  swept CV). The extra cost is the ladder's steps per leg (its branch time constants span
  decades), which cheaper restarts do not remove (12.1, pulse scans). Lifted by: research
  only, parked.
- **The Frumkin phase transition runs 2.0–2.4× slower than on its earlier dedicated path
  (before 2.0).** A one-couple Frumkin layer past νGθ_T = 1.99 now runs on the same solver
  as every other layer (which is what lets it run behind R_u); on the cases measured it
  takes 2.0–2.4× the time of the retired dedicated path (still at most 1.2 s per CV there).
  Lifted by: none planned.
- **Mixed models with a layer run 1.6–2.0× slower than with their earlier layer block.**
  The layer now runs on the surface models' layer block, with its step pieces and
  stiffness cuts, and its rows at rtol 1e-10 (for accuracy: 12.2): one CV of the cases
  measured took 0.75–1.38 s against 0.45–0.84 s with the old block (same machine, same
  run; the tighter rtol alone accounts for 1.1–1.6×). A fit multiplies it. Lifted by:
  none planned.
- **Pulse runs behind R_u cost 29–78 ms per leg.** At R_u = 0 a pulse leg costs about
  1.4 ms (an SWV of 242 legs: 0.34 s); behind R_u each leg restarts the integrator: the
  same SWV behind 100 Ω and 1 µF took 6.97 s, a DPV of 480 legs 13.7 s and an NPV of 480
  legs 37.6 s (78 ms per leg, the restart after its long base leg). The cost is each
  leg's step-response transient (~90 steps from 1e-7 s on), not the restart: reusing a
  leg's Jacobian and first step saved ≤ 5 %. A pure-NumPy speed-up makes a leg behind
  R_u at C_dl = 0 cost ~1.3× less with the same result bit for bit (the SWV at 100 Ω
  8.9 s against 11.6 s, at 1 kΩ 13.4 s against 16.8 s, median of 3 on a machine at load
  ~6.5); with C_dl > 0 it is ~1.1× cheaper (the SWV at 100 Ω and 1 µF 6.98 s against
  7.87 s, median of 3, interleaved, quiet machine at load 2.3–2.9, same counts, same data
  bit for bit). Pulses behind R_u have no speed target. Lifted by: research only, parked
  (a hold propagator with an implicit boundary).
- **A D(θ) film's step behind R_u can take minutes.** The slowest run measured, a CA of
  a D(θ) film at τ 5 s behind R_u with r = 0.1, took 355 s (r = 10: 10 s; r = 100:
  33 s; 478 s at r = 0.1 on a loaded machine). Its charge is within 5.3e-6
  of a refined reference. It finishes and is not refused. Lifted by: none planned.
- **R_u laws and R_p have no analytic fit sensitivities.** The fit varies R_red, R_ox,
  E_s, w and R_p (`Ru.R_red`, `Ru.R_ox`, `Ru.E_s`, `Ru.w`, `R_p`) by finite differences,
  one extra simulation per parameter per iteration, and a law is fitted with C_dl through
  R_u (one optimiser variable per file). A fit with a law or R_p differences all its
  columns (12.2). Lifted by: none planned.
- **An R_u law or R_p on a slow layer runs on the core, ~13 % slower.** A layer whose
  fastest k_s·t_scale is below 1 stays on its older path behind a constant R_u, for speed
  only (the core ran the coupled surface fit's case 13 % slower); with a law or R_p it
  runs on the core, noted in `surface_path_held`. Lifted by: none planned.
- **A layer or film behind a mixing R_u law runs ~1.5–1.7× slower than behind a constant
  R_u.** One CV of a BV finite film (τ 0.5 s, Γ 1e-8 mol cm⁻², C_dl 1.4 µF, 401 points)
  took 1.22 s behind MixingResistance(300, 150) against 0.72 s behind R_u = 300 Ω (×1.7;
  it was ×5.9 before the law's ∂θ/∂z was batched), and a layer 0.68 against 0.47 s
  (×1.46). Step and RHS counts are the same; the rest is reading θ from the block's content
  at every RHS. A sigmoid in E_eff costs ×1.2, R_p ×1.1. A fit multiplies it. Lifted by:
  none planned.
- **The sigmoid R_u's root-count check is costly on thick films at C_dl = 0.** Where the
  analytic bound fails, the C_dl = 0 root samples the Kirchhoff residual; on a thick film
  (R·i_p ≈ 0.3 V) 16 % of the root solves sample, and a run takes ×1.63 (sigmoid width w
  20 mV) to ×2.3 (w 5 mV) the time without the check. Thin layers are unaffected. Give
  C_dl > 0 to avoid it. Lifted by: none planned.

- **Analytic sensitivities do not make every fit cheaper.** A run with the fit's
  sensitivities costs ρ times the plain run, and the fit takes them only where its counted
  rule says they beat the finite differences in total simulations, given the parameters and
  sweeps (never the workers). A reversible couple's staircase (Nernst rows on exact holds)
  costs ×3.9–5.1 with 3 parameters (3.5 s plain, 18.1 s with sensitivities), about as much
  as or more than three finite-difference runs even one after another, so such a fit keeps
  differences. Surface-layer CVs cost ×5–6.5 too, so a one-sweep layer fit with up to 4
  parameters keeps differences when run serially; the measured solution CVs (×2.2–2.4) and
  BV and layer staircases and SWV (×2.5–3.7) take the sensitivities more often. A fit whose
  plain runs are on BDF weighs them at their own, lower cost (about half): a fit that takes
  sensitivities runs everything on MassMatrixRadau, one that keeps differences runs on BDF,
  so fits with few parameters per file keep differences (every fit measured for this).
  Results do not depend on the choice. Lifted by: none planned (the cost is the hold
  propagator's four calls per Talbot node).
- **A pool can make a fit slower than its differences would be.** The fit's choice between
  sensitivities and differences counts total simulations, not the pool's wall, so that a
  fit gives the same result for any number of workers. With as many workers as the
  Jacobian's columns × files, differences would take one wall per Jacobian and
  sensitivities take ρ (1.3–4 measured); where sensitivities are possible at all, such a
  fit also pays a start probe (one extra round) even when it keeps differences. Results are
  unaffected. Lifted by: none planned (decided trade-off).

- **The first fit with a pool pays its start-up, 1–2 s on an Apple M2.** A fit runs
  each Jacobian's simulations at once in a pool of `min(columns × files, cores)` processes,
  so one-file fits start a pool too. Each process imports echem-lab first: 1.1–1.3 s for 2–4
  processes on an Apple M2 at load ~4, ~2 s at load ~8. The pool is kept between fits,
  so only the first fit pays it, or the first after two idle minutes, a stop, or a fit that
  needs another number of processes (another count of parameters or files). Measured at
  load 27–47 (provisional): five short one-file fits in a row 26–27 s → 2.3–2.7 s; the
  coupled surface fit run after them on the warm pool 19.6–20.8 s → 13.8–15.3 s
  (×1.3–1.5). A fit run alone still pays it, and the coupled surface fit's ≤ 5 s target
  stays open (not reached in 2.0, above). Already
  lifted for series of fits (the kept pool); none planned for a single fit.
- **An idle kept pool holds memory.** About 200 MB per process once it has simulated
  (measured on macOS), up to one per core (~1.6 GB on an 8-core machine), for two minutes after
  the last fit (`fit.POOL_IDLE_S`; lower it, or set 0 for one pool per fit, to trade start-up
  for memory). Lifted by: none planned (a decided trade-off).
- **On scipy older than 1.16 the Jacobian columns run one after another.** Parallel columns
  use `least_squares(workers=…)`, new in scipy 1.16; an install that resolves an older
  scipy (Python 3.10 does) keeps serial columns, and behind R_u its columns
  still move the E_eff warm start. Results are correct either way. Lifted by: none
  planned (the SciPy floor stays, a decided point).

## 12.4 App behaviour worth knowing

- **Calibration has no panel in the app.** `api.calibrate` and `calibrate_folder.py`
  (chapter 16) are the routes; Fit data has no calibration step. Scope: the app. Lifted by:
  planned for 2.1 (a calibration panel).

- **A predicted LOD has no panel in the app.** `api.predict_lod` (16.8) is the route;
  the Series tab does not offer it on a `c.<species>` series. Scope: the app. Lifted by:
  planned for 2.1 (a Predicted LOD expander in Series).

- **A pulse fit shows no peak table, and the caption's reference is for n = 1.** Fit
  data's results for a DPV or SWV fit plot the measured and fitted datum but read no
  peak from either (the CV fit's Diagnose table reads CVs only); read them from a script
  with `pulse_peaks.measure` on `DatasetFit.potential_V` and `measured_A` or `fitted_A`
  (an SWV fitted with a stacked residual: rebuild Δi with `pulse_peaks.datum_of`).
  Simulate's caption quotes the reversible W½ at n = 1; for n electrons call
  `pulse_peaks.reference(wave, n)`. NPV has no peak and no table. Scope: the app.
  Lifted by: planned for 2.1 (a measured-against-fitted peak table in Fit data's
  results).

- **A fit stopped by its time limit gives no evaluated outcome.** When `time_limit_s`
  stops a fit, `fit.FitStopped` carries the best point so far and its RMS
  (`.progress.best_values`, `.progress.best_rms`); `FitStoppedError` from `echemlab.api`
  carries the point only (`best_values`; its RMS is reached through
  `__cause__.progress`, which is None, and `best_values` empty, when no round finished).
  Neither carries fitted curves, residuals or ±1σ; the app shows the best point's table
  after a CV, LSV or staircase fit, and a warning only after a pulse fit. To see the
  curves, put the best point into the model by hand (its labels are lab-unit fit names
  such as `k0`, `Ru_ohm`, `Cdl_uF[1: name]`, `CPE.Q_uF[shared]` or `CPE.alpha`; R_u goes
  into the model's `Ru_ohm`, as `resistance=` takes only an R_u law or R_p), then, for
  each file of a CV, LSV or staircase fit, call `api.simulate(..., Cdl_uF=...` or
  `cpe=api.ConstantPhase(Q_uF, alpha), pH=..., times=<the file's times>)`. Behind R_u
  this is the fit's own simulation. At R_u = 0 the fit adds the capacitance, and any
  background, as fitted columns: call it without a capacitance, and it reproduces the
  fit's faradaic simulation, not the fitted curve. A pulse fit takes no capacitance
  (`api.simulate` refuses `cpe=` on a pulse): `api.simulate(model, <the pulse waveform>,
  ..., pH=...)`, without `times`, returns the fit's simulated data, one per potential.
  Scope: any fit stopped by its time limit, with or without a CPE.
  Workaround: a longer time limit. Lifted by: planned for 2.x (an evaluated outcome,
  without ±1σ, on a stopped fit).

- **A series in t_p or f keeps an averaging window in seconds.** With *averaged*
  sampling, the window `w` is absolute, so a series in `W.t_pulse_s`
  or `W.frequency_Hz` keeps it as the pulse shortens: a value whose pulse is shorter than
  `w` is a row with **`error: the averaging window must lie in (0, <t>] s, the shortest
  sampled leg`**, and the others average a different fraction of their pulse. Scope: DPV
  and SWV series in t_p or f with averaged sampling (point sampling is unaffected). Lifted
  by: none planned (a window as a fraction of the pulse would be a new Pulse option, not
  decided).

- **Chemical-sense warnings assume water.** Whenever a model has a pH, the square-scheme
  warnings (pKa −2…16, protonation ≤ 10¹¹ M⁻¹ s⁻¹, the aqueous E⁰ window, pH 0–14;
  [3.2](03_simulate.md#chemical-sense-warnings-in-square-schemes)) read the medium as
  water: echem-lab has no solvent field. In a non-aqueous medium with an apparent pH they
  may warn about sensible values; they never block a run. The E⁰ window is indicative
  (Creager, 2007, Fig. 3.2), not the window of your electrode. Lifted by: a solvent field,
  none planned.
- **A model its network cannot hold exactly is saved in its legacy form.** A
  builder mechanism, a surface, film or mixed model, and simple
  E/EC/EC′ mode (its network marked `simple:`) is written as its `network:` whenever that
  network reads back to exactly the same model; a model whose network would lose something
  keeps its legacy form (a draft step naming an unknown species, a k_b typed on a one-way
  first-order step, an α on a Nernstian transfer or couple, `A + A` as a second-order
  step, notes on a mixed model's sides, two references in one mixed model, a simple model
  with `Ru_ohm: null`). Every form loads in every reader; a network that is not exactly
  what its model writes is refused with the reason
  ([4.5](04_mechanism_files.md#45-loading-saving-and-sharing)). Lifted by: none planned
  (the legacy forms are what those models need).

- **Behind R_u with C_dl = 0, Simulate waits for its button.** A solution model on the
  native engine or a mixed model with R_u > 0 (or behind an R_u law or R_p) and no C_dl
  shows *Behind R_u with C_dl = 0 the native solver finds E_eff exactly from R_u at every
  step, which can take long: this model is simulated on request, not on load.* and runs
  when you press **Simulate**. With Simulate's C_dl (or a CPE at α = 1) from the Electrode
  group's **Capacitance** the row is differential, not the root, and the run starts at once
  (0.25 s against the root's 0.38 s on the default E at 100 Ω and 1 kΩ). Measured on every
  shipped model with R_u 100 Ω and 1 kΩ typed in (idle machine): ≤ 2.5 s for all but SWV
  (7.7 s at 100 Ω, 11.0 s at 1 kΩ; 0.3 s at R_u = 0) and the film-dissolution series at 1
  kΩ (5.3 s); the Frumkin uptake series takes 4.9 s, as at R_u = 0. The bar for running on
  load is 5 s, so the rule stays. Re-measured after a pure-NumPy speed-up (load ~6.5,
  median of 3, interleaved with the code before it): SWV 8.9 s at 100 Ω (was 11.6 s on the
  same machine state) and 13.4 s at 1 kΩ (was 16.8 s); 0.5 s at R_u = 0. Scaled to the idle
  figures above that is ~5.9 s and ~8.8 s, still above 5 s, so the rule stays. Lifted by:
  research only, parked.
- **Behind R_u, the phase-transition caption still gives the layer's own hysteresis.**
  Under the Frumkin fields, past νGθ_T = 2, the caption gives the slow-scan hysteresis
  W₀ and the two spinodal potentials of the layer at its effective potential. With
  R_u > 0 it adds *Behind R_u the peaks separate further by the iR drop.*: the measured
  ΔE_p is then larger than W₀ by the iR drop at each jump, so do not read W₀ off a
  ΔE_p measured behind an uncompensated resistance. Kept visible on purpose.

## References

Bard, A. J.; Faulkner, L. R.; White, H. S. (2022). *Electrochemical Methods: Fundamentals and Applications*, 3rd ed. Wiley. ISBN 9781119334064

Christie, J. H.; Osteryoung, R. A.; Anson, F. C. (1967). Application of double potential-step chronocoulometry to the study of reactant adsorption. Theory. *J. Electroanal. Chem.* 13, 236–244. [doi:10.1016/0022-0728(67)80121-9](https://doi.org/10.1016/0022-0728%2867%2980121-9)

Creager, S. (2007). Solvents and supporting electrolytes. In Zoski, C. G. (ed.), *Handbook of Electrochemistry*, ch. 3, pp. 57–72. Elsevier.

Laviron, E. (1974). Surface linear potential sweep voltammetry. Equation of the peaks for a reversible reaction when interactions between the adsorbed molecules are taken into account. *J. Electroanal. Chem.* 52, 395–402. [doi:10.1016/S0022-0728(74)80449-3](https://doi.org/10.1016/S0022-0728%2874%2980449-3)

Laviron, E.; Roullier, L. (1980). General expression of the linear potential sweep voltammogram for a surface redox reaction with interactions between the adsorbed molecules. Applications to modified electrodes. *J. Electroanal. Chem.* 115, 65–74. [doi:10.1016/S0022-0728(80)80496-7](https://doi.org/10.1016/S0022-0728%2880%2980496-7)

Lovrić, M. (2010). Square-wave voltammetry. In Scholz, F. (ed.), *Electroanalytical Methods: Guide to Experiments and Applications*, 2nd ed., ch. II.3, pp. 121–145. Springer. [doi:10.1007/978-3-642-02915-8_6](https://doi.org/10.1007/978-3-642-02915-8_6)

Mirčeski, V.; Komorsky-Lovrić, Š.; Lovrić, M. (2007). *Square-Wave Voltammetry: Theory and Application*. Springer. ISBN 978-3-540-73739-1
