# 6. Series, and k⁰ from ΔE_p

The **Series** tab shows how one parameter changes the voltammetric response, which makes
it a good way to learn. It runs the model in the sidebar several times, changing one input
each time, and reads every run the way you would read a stack of measured curves: peak
currents and potentials for CV and LSV, the line of I against t^-½ for chronoamperometry
(CA), the line of q against t^½ (Anson's plot) for chronocoulometry, and the pulse peak
(E_p, i_p, W½) for DPV and SWV. It then plots them against the input and compares them
with the closed forms where one applies. For a scan-rate series of a simple couple it also
estimates k⁰ (solution) or k_s (surface layer) from the peak separation ΔE_p, as you would
from measured CVs.

The tab exists for the solution model (the quick E/EC/EC′ form and every builder
mechanism) and for the surface model. The *Mixed surface–solution* model has no Series tab
yet: its tabs are Simulate, Fit data, Manual and About.

Sections: running a series ([6.1](#61-running-a-series)), what can be varied
([6.2](#62-what-can-be-varied)), how peaks are read ([6.3](#63-cv-and-lsv-how-the-peaks-are-read)),
the diagnostic plots and closed-form checks ([6.4](#64-diagnostic-plots-and-closed-form-checks)),
CA series ([6.5](#65-ca-series-i-against-t-)) and chronocoulometry series
([6.5.1](#651-chronocoulometry-series-q-against-t-anson)), k⁰ and k_s from ΔE_p
([6.6](#66-k-and-k_s-from-δe_p)), exports ([6.7](#67-exports)), known gaps
([6.8](#68-known-gaps)) and DPV and SWV series
([6.9](#69-dpv-and-swv-series-calibration-background-and-the-quasi-reversible-maximum)).

## 6.1 Running a series

1. Set up the model, electrode and technique in the sidebar (and the builder, if you use
   one) as for a single simulation. The technique decides what is read: CV and LSV give
   peaks, CA gives I against t^-½, chronocoulometry gives q against t^½ (Anson), DPV and
   SWV give the pulse peak (6.9). An NPV is a wave with no peak: the tab says so.
2. Pick **Parameter to vary**. Each entry says what the parameter is, then its symbol and
   unit, for example *Scan rate — v (V/s)* or *Rate constant of chemical step C1 (B → C)
   — k (s⁻¹)*.
3. Choose **Values**:
   - *Range*: **From**, **To**, **Points** (2 to 30, default 7) and **Log spacing**. The
     app proposes a range for each parameter (below); change it freely.
   - *List*: **Values, comma-separated**, in the order you type them (commas, semicolons
     or new lines separate them).
4. Read the caption, which lists the runs, for example:

   ```text
   7 runs: 0.01, 0.02154, 0.04642, 0.1, 0.2154, 0.4642, 1. Every other input comes from the sidebar.
   ```

5. Press **Run series**. A progress bar counts the runs (*Run 3 of 7*). The runs go one
   after another, in the foreground: 30 CVs behind an uncompensated resistance can take
   minutes. A run with exactly the same inputs as one of the last 32 (in Simulate or an
   earlier series) is taken from the app's cache instead of being simulated again.

A solution model's series uses the sidebar's Numerics preset on echem-lab's native solver,
and the manifest records the preset and the engine that ran. A surface model
runs on the surface module's own integrator, which has no Numerics settings: its manifest
has no `numerics` entry.

**Proposed ranges.** Scan rate: 0.01 to 1 V/s, log. Switching potential E_λ: from 0.1 to
0.5 V past E⁰′ on the sweep's side (E⁰′ of the first electron transfer). Step potential
(CA): from 0.1 V before E⁰′ to 0.3 V past it, on the step's side. pH: the current pH ± 3.
Any α: 0.3 to 0.7. λ (Marcus): a decade each side of its value, kept within 0.01–100 eV.
Every other parameter: a decade each side of its current value, log; if it has no
positive value yet, 10 to 1000 Ω for R_u and 0 to 1 (linear) for the rest.

**Messages when the values are not accepted** (shown in red, nothing runs):

```text
a series needs 2 to 30 values
start and stop must be finite and different
a logarithmic range needs positive start and stop
this parameter must stay positive
not a number in the list: <the reader's message>
every value must be finite
values repeat
```

*This parameter must stay positive* applies to the scan rate, diffusion coefficients,
k⁰ and k_s, λ of the quick form, Γ and τ of a film. The model itself checks the other
limits (α between 0 and 1, R_u ≥ 0, a concentration ≥ 0, pH) for each value: a value it refuses
becomes a row whose status starts with `error:` and gives the model's reason, and the
series carries on with the next value.

**After a change in the sidebar** the tab keeps the last series and says so:

```text
The inputs changed since this series ran: what is shown and exported below is the earlier run, with its own inputs. Press Run series to update it.
```

The curves, table, manifest and figure below that warning all describe the earlier run,
with its own inputs, not the sidebar's current ones.

## 6.2 What can be varied

The list depends on the model and the technique. E⁰ values are never offered: in a fixed
window they only move the wave.

| Model | CV, LSV | CA | DPV, SWV |
|---|---|---|---|
| Quick form (E, EC, EC′) | scan rate, E_λ (CV only), c_Ox, c_Red, D_Ox, D_Red; k⁰ and α (Butler–Volmer) or k⁰ and λ (Marcus); k_chem (EC, EC′); R_u | E_step, then the same model parameters without R_u | the pulse keys (below), then the same model parameters with R_u |
| Builder mechanism | scan rate, E_λ (CV only), the bulk concentration of each species, pH (when the mechanism depends on pH), every fittable value but E⁰ (D, k⁰, α, k, k_b, pKa…), R_u | E_step, then the same without R_u | the pulse keys, then the same with R_u |
| Surface model | scan rate, E_λ (CV only), pH (square scheme), every fittable value but E⁰ (Γ, k_s, α, σ, τ, Frumkin coefficients, the square's pKa and rates…), R_u | chronocoulometry only (6.5.1) | the pulse keys, then the same with R_u |

The pulse keys: on a DPV the pulse height ΔE (`W.pulse_V`, signed, with the scan), the
pulse width t_p (`W.t_pulse_s`) and the step ΔE_s (`W.step_V`); on an SWV the frequency f
= 1/(2t_p) (`W.frequency_Hz`), the amplitude ΔE_p (`W.amplitude_V`, half the
peak-to-peak), t_p and ΔE_s. The waveform stores t_p; f is offered beside it because the
SWV diagnostics are read against f. Proposed ranges: ΔE from a fifth to twice its value
(linear, on the pulse's side), ΔE_p 5 to 100 mV (linear), ΔE_s from half to twice its
value (log: finer steps soon pass the 2,500-leg limit), f and t_p a decade each side
(log).

On CA, R_u is left out because the engines take R_u only with CV and LSV. The units of a
chemical step's rate constant follow its order: s⁻¹ for first order, M⁻¹ s⁻¹ for a
second-order or protonation step's k (the list shows which).

## 6.3 CV and LSV: how the peaks are read

Peaks are read on the **first cycle** only.

- **Forward peak.** The largest current in the direction of the sweep (anodic for a sweep
  towards positive potentials), measured **from zero current**. E_p and i_p come from the
  parabola through the three points around the maximum, so E_p is resolved below the
  ~2 mV spacing of the points.
- **A peak must stand out.** It must rise above both ends of its sweep by at least 1 % of
  that sweep's largest |i|. Otherwise the status says `no forward peak (plateau or window
  cut)`: a steady-state plateau (a small sphere or hemisphere at a slow scan) or a window
  that cuts the wave. A maximum of current flowing against the sweep is not a wave: the
  status says `no forward peak in the sweep direction`.
- **Reverse peak, species in solution.** The reverse peak sits on the decaying forward
  current, so its height is not read from zero. The app uses Nicholson's relation
  (Nicholson, 1966, eq. 1):

  ```text
  ipa/ipc = (ipa)₀/ipc + 0.485·(isp)₀/ipc + 0.086
  ```

  with (ipa)₀ the reverse peak read from zero and (isp)₀ the current at the switching
  potential. The relation is semi-empirical. Nicholson derived it for an EC reaction
  (reversible electron transfer followed by a chemical step): it maps the zero-axis
  reading onto Nicholson & Shain's (1964) extended-baseline ratio within 1 % for
  kτ = 0.05–1.25 with the switch at least 60/n mV past the peak (2 % at kτ > 1 with the switch at
  60/n mV). The E mechanism is its kτ → 0 end, which the letter does not state on its
  own; there echem-lab's simulations read 1.00–1.04 as the switch moves 0.2–0.8 V past
  E⁰′. Anywhere else (radial diffusion, other chemistry, a switch close to the peak) it is
  an estimate.
- **Reverse peak, surface model.** The layer has no diffusion tail, so the baseline is
  zero and the reverse peak is read directly; it must be current in the reverse
  direction, or the status says `no reverse peak`.
- **LSV** has a forward peak only: the reverse columns stay empty.
- **Behind R_u** the potential is the applied one, as a potentiostat records it, so E_p
  and ΔE_p include the ohmic shift.

**The results table** has one row per value. The first column is the parameter (with its
symbol and unit), then:

| Column | Meaning |
|---|---|
| `ip_f_A` | forward peak current, A, signed |
| `Ep_f_V` | forward peak potential, V |
| `ip_r_A` | reverse peak height, A, with the sign of the reverse current; in solution it is ratio × forward peak (Nicholson's baseline), not the height from zero |
| `Ep_r_V` | reverse peak potential, V |
| `dEp_V` | peak separation \|E_p,r − E_p,f\|, V |
| `ratio` | reverse/forward peak ratio (Nicholson's in solution, direct on a layer) |
| `i_switch_A` | current at the switching potential, A |
| `status` | `ok`, or why a peak or the whole row is missing |

Currents in the table are in plain A with four significant figures (not with an SI
prefix like the plots). With *Current sign on plots* set to cathodic positive (Sidebar →
Display), the signed currents are flipped on screen and the caption says so; the CSV keeps
the IUPAC sign. A missing peak is an empty cell, never a guessed value. When a step lumped
as a fast equilibrium falls outside the screened regime, the status adds `; lumped
equilibrium outside the screened regime (Λ < 50, see lumping.screen)`.

## 6.4 Diagnostic plots and closed-form checks

The left panel overlays the curves (one colour and dash per value, the legend titled with
the parameter). The right panel shows one **Diagnostic plot**, chosen from a list that
depends on the parameter:

| Parameter | Plots offered |
|---|---|
| Scan rate | \|i_p\| vs v½ (diffusion: straight line); \|i_p\| vs v (surface layer: straight line); log\|i_p\| vs log v (slope 0.5 or 1); E_p vs log v; ΔE_p vs log v |
| Switching potential | ΔE_p vs E_λ; ipa/ipc vs E_λ; E_p vs E_λ; \|i_p\| vs E_λ |
| pH | \|i_p\| vs x; log\|i_p\| vs log x; E_p vs x (with a line: the Pourbaix slope); ΔE_p vs x |
| Anything else | \|i_p\| vs x; log\|i_p\| vs log x; E_p vs x; ΔE_p vs x |

Plots of |i_p| show the forward and reverse peaks, and the closed form where one applies.
Plots with a line fit (every |i_p| and log–log plot except those against E_λ, and E_p
against pH) fit the **forward** points by least squares and print, under the plot:

```text
Forward peaks, least-squares line (7 points, SI units): slope …, intercept …, R² ….
```

The slope and intercept are in SI base units (A, V, s), whatever prefix the plot's axis
shows: an |i_p| vs v½ slope is in A per (V/s)^½, an E_p vs pH slope in V per pH unit.

**Which kind of transport.** Under the log–log plot of a scan-rate series the app reminds
you:

```text
Slope 0.5: diffusing species (Randles–Ševčík). Slope 1: surface-confined layer (i_p = n²F²vAΓ/4RT). In between: a film, kinetics, a following chemical step or ohmic drop; read it with the model, not alone.
```

**Closed forms.** Where a closed form applies, each point gets its reference and the
caption gives the largest deviation of the forward peak (*Closed form: largest deviation
of the forward peak 0.02%*):

- **Randles–Ševčík** (reversible |i_p|): quick-form E mechanism, Nernstian, R_u = 0,
  planar electrode.
- **Reversible layer**, |i_p| = n²F²vAΓ/4RT: a surface model with one reversible couple,
  no R_u, no film, no Frumkin interactions, no E⁰′ dispersion.

No reference is drawn for any other model: kinetics, a chemical step or R_u move the peak
away from Randles–Ševčík (lower for slow kinetics or R_u, higher for catalytic EC′
regeneration), so the closed form is no longer a check. The tests hold the simulated
|i_p| within 0.1 % of Randles–Ševčík from 0.01 to 1 V/s.

**Switching potential.** Nicholson (1965) found that E_λ moves the reverse wave only
slightly once n·|E_λ − E_1/2| > 90 mV; the proposed range starts just past that. A series
over E_λ shows how ΔE_p and ipa/ipc depend on it for your model.

## 6.5 CA series: I against t^-½

With CA in the sidebar each transient is read as a straight line of I against t^-½, by
least squares over every point after the step (t > 0; the point at t = 0 is left out).
The table holds:

| Column | Meaning |
|---|---|
| `slope_A_s05` | slope of I against t^-½, A·s½, signed (a reduction step has a negative slope) |
| `intercept_A` | intercept, A |
| `r2` | R² of the line |
| `i_end_A` | current at the end of the step, A |
| `cottrell_slope_A_s05` | closed-form slope, where it applies |
| `deviation` | slope / Cottrell slope − 1 |
| `disc_slope_A_s05`, `disc_intercept_A` | the line a real disc of the electrode's radius would give over the same times (below) |
| `status` | `ok`, `no line: fewer than two points after the step`, or `error: …` |

**Closed form**, planar Nernstian E step only (quick form, E mechanism, Nernstian
kinetics, planar electrode, R_u = 0: a CA runs behind the model's R_u, which delays and
lowers the current):

```text
slope = −nFA·√(D_O/π)·(C_O* − θ·C_R*)/(1 + ξθ),   θ = exp(nF(E_step − E⁰′)/RT),   ξ = √(D_O/D_R)
```

Far past E⁰′ this is Cottrell, nFAc√(D/π), for whichever form is in the bulk; short of the
plateau it is the sampled-current wave (Bard et al., 2022, eq. 6.2.8,
extended to R also in the bulk). A Cottrell transient is a line through zero: an
intercept or a low R² points to kinetics, a chemical step or a non-planar electrode. For
any other model the line is shown as simulated and the tab says *No closed form for this
model*. A step to the rest potential has a Cottrell slope of zero: the deviation is then
undefined, and the caption says to compare the simulated slope with zero.

**The disc rim.** The simulation is one-dimensional, so its line goes through zero at any
radius. When the closed form applies and the electrode is a disc of known radius, each
row also carries the line of Shoup & Szabo's (1982) eq. (8) over the same times: the rim adds an intercept of about
πnFDca at short times, and the tail bends towards the steady state 4nFDca. That line is
exact for equal D, or for a step on its plateau; with unequal D short of the plateau it is
a scale only, and the caption says to read those rows as the scale. Otherwise, when the
app can estimate it, the caption gives the extra current a disc rim would add at the end
of the step, to read as a scale.

**Plots on CA:** I vs t^-½ (every transient); |slope| vs x; |slope| vs √x (slope ∝ √D);
log|slope| vs log x (0.5 for D, 1 for c); intercept vs x. The |slope| plots show the
simulated, Cottrell and disc slopes.

A surface layer has no Cottrell line: with CA (a current) and a surface model the tab says
*A series of potential steps of currents reads Cottrell's line, which a surface layer has
not* and runs nothing. Choose **Chronocoulometry** instead (6.5.1). From the library, a
layer's CA series of currents runs but every row's `status` carries *a surface layer has
no Cottrell line*.

### 6.5.1 Chronocoulometry series: q against t^½ (Anson)

**What it is.** With **Chronocoulometry** in the sidebar the series reads each run's
charge, q(t) − q(0⁻), against t^½. After a step to the limiting potential the charge has
three parts (Bard et al., 2022, eq. 6.6.2, p. 296):

```text
Q = 2nFAD^½C*t^½/π^½ + Q_dl + nFAΓ
```

The first grows with t^½ (the species that diffuses in from solution), the other two are
passed at once (the double layer, Q_dl, and the adsorbed layer, nFAΓ). So the plot is a
line: its **slope** gives D (or c) of what diffuses, its **intercept** gives Γ of what is
adsorbed. Anson applied this reading to an adsorbed reactant (Anson, 1964, p. 933; the
method itself is Christie et al., 1963). Anson prints no equation, so echem-lab cites the
textbook for the closed form (Bard et al., 2022, eq. 6.6.2, p. 296). The series compares
what the line gives back with what went into the model, so you can see what the Anson
reading measures, which term of the charge each number comes from, and when the reading
stops working (Example 2).

**When to use it.** To learn how an Anson plot behaves before trusting one on measured
data: how the intercept grows with Γ, how a slow layer bends the line at short times, how
large Γ from a solution species alone comes out. **When not:** a finite film (its charge
crosses the film by diffusion, so the intercept is not Γ: the row says so); a step that
stops short of the plateau of a layer (the row says what fraction converts); a mixed
model (dissolved plus adsorbed species, Anson's own case) has no Series tab yet
([12.1](12_known_limitations.md#121-refused-combinations)).

**How, in the app.** Surface or solution model, **Chronocoulometry** as the technique,
a step that reaches the plateau (E_step well past E⁰′), then **Parameter to vary** and
**Run series** as in 6.1. The tab draws one figure, q against t^½ for every value: the
simulated charge (solid), the fitted line over its window (dashed), its extrapolation
to t^½ = 0 (dotted) and the expected intercept (a diamond at t^½ = 0). Beside it, one
diagnostic against the parameter: intercept, Γ_Anson or slope, each with its input or
closed form. The table:

| Column | Meaning |
|---|---|
| `slope_C_s05`, `intercept_C`, `r2` | the line of q against t^½ (C·s^-½, C); R² reads 1 on a line flat to round-off |
| `q_end_C` | charge at the end of the step, C |
| `slope_ref_C_s05` | 2nFAc√(D/π) (twice the Cottrell slope of 6.5) for a planar Nernstian E step in solution; 0 for a layer; empty elsewhere |
| `intercept_ref_C` | Q_dl + the charge the layer passes from equilibrium at E_start to equilibrium at E_step (nFAΓ when it converts whole) |
| `Q_dl_C` | C_dl·(E_step − E_start); the Series tab runs without C_dl, so 0 there |
| `Gamma_anson_mol_cm2`, `Gamma_mol_cm2` | Γ_Anson = ±(intercept − Q_dl)/nFA in mol cm⁻², signed so that the step's own direction is positive (a reduction's negative charge gives a positive Γ); the Γ of the model (0 for a solution) |
| `D_anson_cm2_s`, `D_cm2_s` | D from the slope, D·(slope/slope_ref)², where slope_ref applies; D of the species the step consumes |
| `t_min_s`, `t_max_s` | the window fitted |
| `t_min_advised_s` | where the window should start: 5 relaxation times of the layer (below) or of R_u·C_dl |
| `deviation_Gamma`, `deviation_D` | Γ_Anson/Γ − 1, D_Anson/D − 1 |
| `status` | `ok`; `window too short: …`; `the step converts …% of the layer`; `advised window is an estimate …`; `behind R_u: no closed form …`; the film's note; `no line: …`; `no step: …`; `error: …` |

**The window.** The first sample is always left out: at t = 0 a step holds the charge of
the first mesh cell or none at all ([12.2](12_known_limitations.md#122-accuracy)). The
line is fitted over every later point. A kinetic layer converts as q∞(1 − e^(−κt)), with
κ = k_s·(e^(−αnfη) + e^((1−α)nfη)) and η = E_step − E⁰′ (Butler–Volmer, one Langmuir
couple: exact; with interactions or a chain, an estimate; for Marcus couples and a
square scheme k_s alone, a safe bound). When the window starts before 5/κ (or before
5·R_u·C_dl), the layer is still converting at its start, the line bends and the
intercept falls short; the status then begins with *window too short*. κ is k_s times
a large factor at the limiting potential (343 at 0.3 V past E⁰′, α = 0.5), so
5/k_s would ask for a much later start than needed. Starting late is not enough on its
own: a window that is also very short extrapolates the remaining transient (5 to 5.01
relaxation times reads 7 % low), so the row is also flagged when the relaxation left in
the window would move the intercept by more than 1 %. For several couples,
interactions, dispersion, a square scheme or Marcus kinetics κ is only an estimate, and
the status says *advised window is an estimate*: move t_min later and check that the
intercept holds. Behind R_u a solution step has no closed form (the status says so) and
5·R_u·C_dl joins the advised start. From the library, `t_min` and `t_max` set the window
(below); the app fits every point after the first.

**Example 1 (the intercept is Γ).** Default Nernstian layer (one couple, E⁰′ = 0,
Γ = 1e-10 mol cm⁻²), 1 mm², chronocoulometry from 0.3 V to −0.3 V for 1 s, series in
Γ from 2e-11 to 2e-10 mol cm⁻². Every row: slope 0 to round-off, R² 1, status `ok`; the
intercept against Γ is a line of slope −nFA·0.99998 = −0.0964837 C per mol m⁻² (the
step converts all but 1.7e-5 of the layer), so Γ_Anson/Γ − 1 = −1.7e-5.

**Example 2 (when it stops working).** The same layer with Butler–Volmer kinetics, series
in k_s from 0.01 to 1000 s⁻¹, from a script:

```python
from echemlab import api
from echemlab.params import Electrode, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

layer = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=1.0),), Gamma_mol_cm2=1e-10)
cc = Waveform("CA", E_start=0.3, E_step=-0.3, duration_s=1.0, observation="charge")
res = api.run_series(layer, cc, Electrode(area_mm2=1.0), "ET1.ks", [0.01, 0.1, 1, 10, 100, 1000])
print(res.table[["value", "deviation_Gamma", "t_min_advised_s", "status"]])
```

| k_s (s⁻¹) | Γ_Anson/Γ − 1 | t_min advised (s) | status |
|---|---|---|---|
| 0.01 | −0.992 | 1.46 | window too short |
| 0.1 | −0.206 | 0.146 | window too short |
| 1 | −0.020 | 0.0146 | window too short |
| 10 | −3.1e-4 | 0.00146 | window too short |
| 100 | −1.7e-5 | 1.5e-4 | ok |
| 1000 | −1.7e-5 | 1.5e-5 | ok |

The fitted window starts at 1 ms (the second sample). Started at the advised time
instead (`series.run(..., t_min=series.anson_advised_t_min(model, wave))`), the k_s = 1 s⁻¹
row reads Γ within 1 %.

**Example 3 (solution only).** Quick form, 1 mM Ox, D = 7e-6 cm² s⁻¹, the same step: the
slope is 2nFAc√(D/π) (D_Anson/D − 1 = −2.6e-7), and Γ_Anson is −1e-14 mol cm⁻² (a
monolayer is ~1e-10): no adsorption is read where there is none.

**From a script.** `series.run(model, electrode, wave, key, values, simulate,
observation="charge", Cdl_F=…, t_min=…, t_max=…)`: `observation="charge"` turns a CA of
currents into chronocoulometry; `Cdl_F` is the C_dl your `simulate` runs with, which
sets Q_dl; `series.anson_line(t, q, model, electrode, wave)` reads one transient.
`echemlab.api.run_series` takes a chronocoulometry waveform as it is (no C_dl). Tests:
`tests/test_anson_series.py`.

**Source.** Bard et al. (2022, eq. 6.6.2, p. 296; Bard writes the charge cathodic
positive; echem-lab keeps IUPAC, a reduction negative). Anson (1964): Γ from the
intercept above the double-layer charge measured in supporting electrolyte alone, which
Anson says makes Γ slightly low (p. 934); no equation. The relaxation q∞(1 − e^(−κt)) is
the first-order Langmuir layer's, the same closed form the Simulate
tab checks a layer's step against.

## 6.6 k⁰ and k_s from ΔE_p

The classic quick estimate, without a fit: read ΔE_p at several scan rates and invert a
working curve. In the Series tab it appears as an expander under the plots, *k⁰ from ΔE_p
of this series (Laviron / Nicholson, Matsuda–Ayabe)* (or *k_s from ΔE_p…* on a layer),
when all of these hold:

- the parameter varied is the scan rate and the technique is CV;
- the model is either
  - **solution:** the quick form, E mechanism, planar electrode, Butler–Volmer or Nernstian
    kinetics (not Marcus: Nicholson's curve is Butler–Volmer); or
  - **surface:** one couple on a Langmuir layer, no square scheme, no film, no Frumkin
    interactions, no E⁰′ dispersion, not Marcus.

Builder mechanisms, chemical steps and radial electrodes get no estimate: ΔE_p is then not
a function of one kinetic parameter. (Fit data has its own ΔE_p estimate for measured CVs;
see [chapter 5](05_fit_data.md#54-step-2-diagnose).)

**How it works.**

- **Solution** (Nicholson, 1965): n·ΔE_p is a function of ψ = γ^α·k⁰/(π·D_O·nFv/RT)^½, with
  γ = (D_O/D_R)^½. Λ = √π·ψ is Matsuda & Ayabe's (1955) parameter, whose value sets the
  regime.
- **Surface** (Laviron, 1979): n·ΔE_p is a function of 1/m, with m = (RT/F)(k_s/nv).
- The **working curve is simulated** by the app for the model's α and n and the series'
  own window (the start and switching potentials, and the second vertex of a
  three-segment scan), not read from a printed table, so it holds for any α and switching
  potential. It reproduces Nicholson's (1965) Table I within 1.4 mV and Laviron's (1979)
  Table 1 within 0.3 mV.
- With D_O ≠ D_R the window is taken around E_1/2 = E⁰′ − (RT/nF)·ln γ, where the
  equal-D curve holds.

**The table**, one row per scan rate:

| Column | Solution | Surface |
|---|---|---|
| scan rate (V/s), ΔE_p (V) | yes | yes |
| ψ, Λ | yes | — |
| 1/m | — | yes |
| k⁰ (cm/s) or k_s (s⁻¹) | yes | yes |
| status | yes | yes |
| regime (Matsuda–Ayabe) | `reversible`, `quasi-reversible` or `totally irreversible`, for `ok` rows | — |

The **status** of a row:

- `ok`: ΔE_p falls on the informative part of the curve.
- `lower bound`: ΔE_p is too close to its reversible value. The rate constant is only
  known to exceed the value shown. The caption says how many rows are bounds and that
  faster scan rates move ΔE_p into the informative range.
- `beyond curve`: ΔE_p is larger than the curve covers (or the curve has no informative
  part for this window); no value.
- `no ΔE_p`: the series has no peak separation for that scan rate (a missing peak).

The **result** (green box) is the geometric mean of the `ok` rows, with its spread as a
factor (×/÷) when there are two or more, and, when the model has a finite value, that value
and the ratio of the estimate to it. In a series this is a check of the method on a model
whose answer you know; on measured data the same estimate is in Fit data
([section 5.4](05_fit_data.md#54-step-2-diagnose)).

**Validity limits** (the caption under the table states the working curve's origin, the
regime limits and the effect of R_u; the rest is here):

- **Informative range.** The curve is inverted only where n·ΔE_p changes by at least
  10 mV per decade of ψ (or 1/m): there 1 mV of error on n·ΔE_p moves k⁰ by at most
  about 26 % (for n = 2, 1 mV on ΔE_p is 2 mV on n·ΔE_p, up to about 58 %). Near the
  reversible limit the curve flattens: hence `lower bound`.
- **Regime limits.** Matsuda & Ayabe's (1955) limits, reversible for Λ ≥ 15 and totally
  irreversible for Λ ≤ 10^(−2(1+α)), were derived for the forward peak of a single sweep;
  the app applies them to the CV by extension.
- **α is an input, not a result.** The estimate uses the model's α. Nicholson's ΔE_p
  depends little on α for 0.3 < α < 0.7.
- **Uncompensated resistance** widens ΔE_p and reads as slower kinetics. The series
  includes R_u if the model has it, so its estimate is then low. On measured curves,
  correcting E − i·R_u removes about 80 % of the widening, not all (the drop also bends the
  sweep): when R_u·i_p is a sizeable part of ΔE_p, fit with R_u in the global fit instead.
- **Temperature.** The curves are simulated at 298.15 K; a surface model's own T is
  scaled to it. The solution estimate assumes 298.15 K, as the solution engines do.

## 6.7 Exports

Under the table:

- **Peaks (CSV)** (`series_peaks.csv`), or **CA lines (CSV)** (`series_ca_lines.csv`) on
  CA, or **Anson lines (CSV)** (`series_anson_lines.csv`) on chronocoulometry: the table
  as computed, in A, C, V, s, with the IUPAC sign (anodic positive).
- **Curves (CSV)** (`series_curves.csv`): every curve, every point, with the value of the
  parameter in the first column (and `charge_C` on chronocoulometry). On DPV and SWV the
  points are the data as run (an SWV with a stacked residual alternates i_f and i_r; the
  plot shows Δi).
- **Manifest (JSON)** (`series_manifest.json`): the inputs of the run, the parameter and
  its values, and how the peaks or lines were read (on chronocoulometry an `anson_line`
  block: the reading, its source, every column and the largest deviations; on DPV and
  SWV a `pulse_peaks` block: the reading and every row's E_p, i_p, W½, faradaic peak and
  background, 6.9).
- **Curves figure (SVG)** (or PNG/PDF, chosen in Sidebar → Display): the overlay in the
  publication style. Not on chronocoulometry (6.8).

What the manifest records, and what it does not, is in
[chapter 7](07_traceability.md#72-manifests).

## 6.8 Known gaps

- The **Mixed surface–solution** model has no Series tab.
- The table shows currents in plain A, not with the SI prefixes the plots use.
- The **ΔE_p estimate is not exported**: no CSV, and it is not in the series manifest.
  Copy the table if you need it (or rerun the series, which is reproducible from its
  manifest).
- Only one parameter at a time: there is no family of lines over two parameters.
- **Chronocoulometry series (6.5.1):** no figure export of the q-against-t^½ plot; the
  app fits every point after the first (the window is set from the library only); the
  series runs without C_dl, so Q_dl = 0; no double-step chronocoulometry (Christie
  et al., 1967), which needs a second step in the waveform; and no mixed model,
  so the classic case (a species both dissolved and adsorbed, Γ against c rebuilding its
  isotherm) is not offered yet.
- **DPV and SWV series (6.9):** no NPV series (a wave, no peak); the app runs pulses
  without C_dl, so the background columns are 0 there (the library and the API take one);
  an averaging window stays in seconds in a t_p or f series; κ_max for k_s only on the
  nodes of Lovrić's table (chapter 12).

## 6.9 DPV and SWV series: calibration, background and the quasi-reversible maximum

**What it is.** With DPV or SWV chosen in the sidebar, the Series tab runs the pulse
technique once per value and reads every run with the pulse peak reader of Simulate
([3.2](03_simulate.md#pulse-techniques-npv-dpv-swv-and-cyclic-swv)): E_p, i_p and the full
width at half height W½ of δi (DPV) or Δi (SWV), above a line drawn between two windows
near the ends of the scan. A cyclic SWV adds its return sweep (`Ep_return_V`,
`ip_return_A`, `W_half_return_V`). Three questions of sensor design are read this way:

- **A simulated calibration curve.** A series in a concentration (`P.c_ox_mM`, or
  `c.<species>` of a builder mechanism) gives i_p against c. A reversible couple gives a
  line through zero: its slope is the sensitivity your mechanism predicts for this
  waveform, and curvature shows where something else (R_u, a coupled reaction, a layer's
  saturation) bends it.
- **Signal over the capacitive background.** Each row also reads the faradaic datum alone
  (`ip_faradaic_A`, `Ep_faradaic_V`) and the capacitive datum (total − faradaic) under it
  (`background_A`), and their ratio `signal_to_background`. A series in the SWV frequency
  or amplitude then shows which setting gives the most signal over the double layer's
  current. This needs a C_dl in the run: from a script (below). The app runs pulses
  without one, so there background_A is 0 and the ratio empty.
- **k_s of an adsorbed couple from the SWV quasi-reversible maximum** (Lovrić, 2010;
  Mirčeski et al., 2007). On a surface model, a series in the frequency f gives Δi_p/f
  against log f. For a quasi-reversible layer it rises to a maximum at f_max and falls
  again; k_s = κ_max·f_max, with κ_max from Lovrić's (2010) Table II.3.3 (it depends on α
  and nE_sw: 0.88 at α 0.5, 50 mV). It also depends on the scan direction. The table is for the reduction of
  a layer that starts oxidised, with α the cathodic transfer coefficient (echem-lab's
  convention too). An oxidation at α is the same reduction at 1 − α, so a reductive scan
  reads the row α and an oxidative scan the row 1 − α: at α 0.3 and 50 mV, 0.97 and 0.94.
  At α 0.5 the two rows are one. The chapter shows the same asymmetry on a split surface
  response: its cathodic and anodic peaks differ unless α = 0.5 (Lovrić, 2010, p. 133,
  eq. II.3.9 and Fig. II.3.7a). This is the classic route to kinetics from SWV alone.

**When to use it, and when not.** Use it to choose a waveform before you measure, to see
what your mechanism does to a calibration line, and to try the f_max route to k_s on a
simulated layer before trusting it on data. Not for an NPV (a wave: the tab says so).
The peak is read from one most prominent extreme per sweep; two waves of comparable size
give a warning in `status`. The k_s from the maximum inherits the table's own step scheme:
on an exact layer at α 0.5, nE_sw 50 mV and 5 mV steps it reads 2–5 % high (the settings
measured; no bound is measured elsewhere, [12.2](12_known_limitations.md#122-accuracy)),
and a coarse frequency grid adds its own error. An averaging window stays in seconds when
t_p or f changes (chapter 12): use point sampling for a frequency series.

**How, in the app.** Choose DPV, SWV or Cyclic SWV in the sidebar's Technique, then in
Series pick the parameter:

- DPV: *DPV pulse height — ΔE (V)* (signed: it stays on the pulse's side), *Pulse width —
  t_p (s)*, *Staircase step — ΔE_s (V)*, then the model's parameters;
- SWV: *SWV frequency, f = 1/(2t_p) — f (Hz)*, *SWV amplitude — ΔE_p (V)*, *Pulse width
  (SWV: the half-period) — t_p (s)*, *Staircase step — ΔE_s (V)*, then the model's
  parameters.

After **Run series** the tab shows the curves (the datum against potential, one colour
per value), the peak table and a diagnostic plot: |i_p|, log|i_p|, E_p or W½ against the
value, with the first sweep's least-squares line where it applies. On an SWV frequency
series the first plot offered is **Δi_p/f vs log f (quasi-reversible maximum)**; its
caption gives f_max and, for one Butler–Volmer couple on a Langmuir layer (no square
scheme, film, interactions, E⁰′ dispersion, Marcus kinetics or R_u, which the table does
not describe) at a tabulated α and nE_sw, k_s = κ_max·f_max next to the model's own k_s,
with the table row it read and why (row 1 − α on an oxidative scan); otherwise it says why
it gives none. The layer starts at equilibrium at E_start, and the table assumes it starts
wholly in the scan's reactant form: when more than 1 % of it is already converted there
(within about 0.12 V of E⁰′ at n = 1), the caption says so. A Nernstian layer gives no SWV
peak at all when the current is sampled at the pulse's end (its current has decayed by
then): choose Butler–Volmer.

**Example in the app.** Surface model, Electron transfer *Butler–Volmer (finite k_s)*
(k_s = 10 s⁻¹, α 0.5), Technique SWV with its defaults (ΔE_sw 25 mV, 5 mV steps, point
sampling; its scan runs up, −0.2 → 0.9 V, an oxidation). Series: *SWV frequency*,
List `3, 5, 8.4, 14, 24`. The caption reads

```text
Quasi-reversible maximum at f_max = 9.188 Hz (parabola in log f through the largest Δi_p/f and its neighbours). With κ_max = 1.19 (row α 0.5, oxidative scan: the table is for a reduction, and an oxidation at α 0.5 is a reduction at 1 − α; nE_sw 25 mV; Lovrić 2010, Table II.3.3), k_s = κ_max·f_max = 10.93 s⁻¹; this model's k_s is 10 s⁻¹. ...
```

(10.93 against 10: the table's scheme and a five-point grid; a finer grid around f_max
narrows the second.)

**From a script.** `echemlab.api.run_series` takes the same keys, and `Cdl_uF` on a DPV or
SWV series (refused on the other techniques, whose readers take the total current):

```python
from echemlab import api, series
from echemlab.params import Chemistry, Electrode, Pulse, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

el = Electrode(area_mm2=1.0)
couple = Chemistry(E0=0.0, kinetics="butler_volmer", k0_cm_s=1e3, c_ox_mM=1.0, c_red_mM=0.0)
swv = Waveform(
    "SWV", E_start=0.3, pulse=Pulse(E_end=-0.3, step_V=0.005, t_pulse_s=0.01, amplitude_V=0.05)
)
cal = api.run_series(couple, swv, el, "P.c_ox_mM", [0.2, 1.0, 3.0])
line = series.line_fit(cal.table["value"], cal.table["ip_A"])
print(f"slope {line.slope:.4g} A/mM, intercept {line.intercept:.2g} A, R² {line.r2:.6f}")

layer = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=100.0, alpha=0.5),), Gamma_mol_cm2=1e-10)
qr = Waveform(
    "SWV", E_start=0.4, pulse=Pulse(E_end=-0.4, step_V=0.005, t_pulse_s=0.005, amplitude_V=0.05)
)
res = api.run_series(layer, qr, el, "W.frequency_Hz", [70, 85, 100, 119, 140, 165, 200])
top = series.qr_maximum(res.table["value"], res.table["ip_A"])
kappa = series.kappa_max(0.5, 0.05, qr.pulse.direction(qr.E_start))  # row 1 − α if oxidative
print(f"f_max {top['f_max_Hz']:.1f} Hz, k_s = {kappa} × f_max = {kappa * top['f_max_Hz']:.1f} s⁻¹")
```

prints

```text
slope -1.321e-05 A/mM, intercept 1.3e-12 A, R² 1.000000
f_max 119.6 Hz, k_s = 0.88 × f_max = 105.3 s⁻¹
```

The slope is nFA√(D/πt_p)·0.9186 per mM to 0.13 % (Bard et al., 2022, Table 8.5.1,
nΔE_p = 50 mV, nΔE_s = 5 mV; negative: a reduction, IUPAC). The layer's k_s reads 105.3 for 100 s⁻¹: the exact
layer under the same reading peaks at κ = 0.8408, not 0.88. For the background, add
`Cdl_uF=20.0` to a series in `W.amplitude_V` with `sampling="averaged"` and `window_s`
equal to t_p: at R_u = 0 each jump moves C_dl·ΔE when its leg starts, so `background_A` is
2fsC_dl(ΔE_s + 4ΔE_p) (s = −1 for a scan towards negative potentials), and the faradaic
peak is the C_dl-free one. Behind R_u, sampled at the pulse's end, the background decays
as e^(−t_p/R_uC_dl): it rises faster with f than the faradaic peak (∝ √f), so
`signal_to_background` falls as f rises.

**What is recorded.** The series manifest's `series` block carries a `pulse_peaks` block:
how the rows were read (`reading`), the reader (`source`) and every column of the table,
per row (NaN as null); with `Cdl_uF`, a `capacitance` block as `api.simulate` writes it.

**Sources.** The reader: [3.2](03_simulate.md#pulse-techniques-npv-dpv-swv-and-cyclic-swv)
and [11.4](11_methods_references.md#114-peak-diagnostics-of-measured-data). Calibration
slopes: Bard et al. (2022, eq. 8.4.9 (DPV) and Table 8.5.1 (SWV, printed
p. 380)). The quasi-reversible maximum: Lovrić (2010, ch. II.3, Table II.3.3, printed
p. 132, and k_s = κ_max·f_max, p. 133); Mirčeski et al. (2007, Table 2.3, printed
p. 66). Methods and tests: [11.5](11_methods_references.md#115-series-and-k-or-k_s-from-δe_p).

## References

Anson, F. C. (1964). Application of potentiostatic current integration to the study of the adsorption of cobalt(III)–(ethylenedinitrilo)tetraacetate on mercury electrodes. *Anal. Chem.* 36, 932–934. [doi:10.1021/ac60210a068](https://doi.org/10.1021/ac60210a068)

Bard, A. J.; Faulkner, L. R.; White, H. S. (2022). *Electrochemical Methods: Fundamentals and Applications*, 3rd ed. Wiley. ISBN 9781119334064

Christie, J. H.; Lauer, G.; Osteryoung, R. A.; Anson, F. C. (1963). Determination of charge passed following application of potential step in study of electrode processes. *Anal. Chem.* 35, 1979. [doi:10.1021/ac60205a003](https://doi.org/10.1021/ac60205a003)

Christie, J. H.; Osteryoung, R. A.; Anson, F. C. (1967). Application of double potential-step chronocoulometry to the study of reactant adsorption. Theory. *J. Electroanal. Chem.* 13, 236–244. [doi:10.1016/0022-0728(67)80121-9](https://doi.org/10.1016/0022-0728%2867%2980121-9)

Laviron, E. (1979). General expression of the linear potential sweep voltammogram in the case of diffusionless electrochemical systems. *J. Electroanal. Chem.* 101, 19–28. [doi:10.1016/S0022-0728(79)80075-3](https://doi.org/10.1016/S0022-0728%2879%2980075-3)

Lovrić, M. (2010). Square-wave voltammetry. In Scholz, F. (ed.), *Electroanalytical Methods: Guide to Experiments and Applications*, 2nd ed., ch. II.3, pp. 121–145. Springer. [doi:10.1007/978-3-642-02915-8_6](https://doi.org/10.1007/978-3-642-02915-8_6)

Matsuda, H.; Ayabe, Y. (1955). Zur Theorie der Randles-Ševčikschen Kathodenstrahl-Polarographie. *Z. Elektrochem.* 59, 494–503 (in German). [doi:10.1002/bbpc.19550590605](https://doi.org/10.1002/bbpc.19550590605)

Mirčeski, V.; Komorsky-Lovrić, Š.; Lovrić, M. (2007). *Square-Wave Voltammetry: Theory and Application*. Springer. ISBN 978-3-540-73739-1

Nicholson, R. S.; Shain, I. (1964). Theory of stationary electrode polarography. Single scan and cyclic methods applied to reversible, irreversible, and kinetic systems. *Anal. Chem.* 36, 706–723; correction *Anal. Chem.* 36, 1212. [doi:10.1021/ac60210a007](https://doi.org/10.1021/ac60210a007); correction [doi:10.1021/ac60213a053](https://doi.org/10.1021/ac60213a053)

Nicholson, R. S. (1965). Theory and application of cyclic voltammetry for measurement of electrode reaction kinetics. *Anal. Chem.* 37, 1351–1355. [doi:10.1021/ac60230a016](https://doi.org/10.1021/ac60230a016)

Nicholson, R. S. (1966). Semiempirical procedure for measuring with stationary electrode polarography rates of chemical reactions involving the product of electron transfer. *Anal. Chem.* 38, 1406. [doi:10.1021/ac60242a030](https://doi.org/10.1021/ac60242a030)

Shoup, D.; Szabo, A. (1982). Chronoamperometric current at finite disk electrodes. *J. Electroanal. Chem.* 140, 237–245. [doi:10.1016/0022-0728(82)85171-1](https://doi.org/10.1016/0022-0728%2882%2985171-1)
