# 2. Conventions

Every tab follows these rules: the units you type and the units the app computes and
exports in ([2.1](#21-units)), the temperature ([2.2](#22-temperature)), the sign of the
current ([2.3](#23-current-sign)), the reference electrode
([2.4](#24-reference-electrode)), pH and the reference pH of E⁰ ([2.5](#25-ph-and-ph_ref))
and how numbers are shown ([2.6](#26-how-numbers-are-shown)). Unless the text says
otherwise, the settings named here are in the sidebar's **Display: reference electrode,
current sign, figures** group.

## 2.1 Units

You type values in the units of a lab notebook. The app converts them to SI once, inside
the program, and computes in SI. Every field label names its unit.

| Quantity | You type | Converted to (×) |
|---|---|---|
| Potentials (E⁰, E⁰′, E_start, E_vertex, E_step, σ(E⁰′)) | V | V |
| Scan rate | V/s | V/s |
| Time (duration of a step, film τ = d²/D_ct) | s | s |
| Diffusion coefficient D | cm²/s | m²/s (× 1e-4) |
| Concentration c | mM | mol/m³ (× 1: 1 mM = 1 mol/m³) |
| Standard rate constant k⁰ (solution) | cm/s | m/s (× 1e-2) |
| First-order k, k_b, k_chem; surface k_s; k_des | s⁻¹ | s⁻¹ |
| Second-order k (second order, dimerization, disproportionation), protonation k, k_ads | M⁻¹ s⁻¹ | m³ mol⁻¹ s⁻¹ (× 1e-3) |
| Planar area | mm² | m² (× 1e-6) |
| Disc radius | mm | area πr², then m² |
| Sphere, hemisphere, cylinder radius | µm | m (× 1e-6) |
| Cylinder length | mm | m |
| Surface coverage Γ_T, Γ_max | mol/cm² | (surface module) |
| Reorganisation energy λ | eV | (kinetics) |
| Uncompensated resistance R_u | Ω | Ω |
| Double-layer capacitance C_dl (fitted) | µF | F |

α, n, protons, pKa, pH and the Frumkin products (β·θ_T, γ·θ_T, …) have no unit. In a
mechanism builder the read-only units table under *Chemistry* names the unit of each
step's k from its kind; [chapter 4](04_mechanism_files.md#42-field-reference) does the
same for the file format.

**What comes out.** Computed and exported curves are in SI: potential in V, current in
A, time in s, concentrations in mM (manifests say so under `units`); parameters keep
their lab units ([2.6](#26-how-numbers-are-shown)). Fitted values are reported in the
unit of their label (k⁰ in cm/s, D in cm²/s, C_dl in µF, …), the same units you type.

**Measured files** (*Fit data*): the potential column must be in V and the time column in
s. You choose the current unit, under the column choice, from A, mA, µA and nA. The app
detects it from the column name (`Current (µA)`, `WE(1).Current (A)`), and when the name
has no unit, it warns:

```text
The unit of 'I' is not in its name: check that A is right.
```

A wrong unit rescales the data and can badly bias the fitted values, so the choice
stays visible. The scan rate is read from the file header, the time column or the file
name (`cv_50mVs.txt`, in V/s or mV/s) and shown in the waveform table, in V/s, for you
to check.

## 2.2 Temperature

Every model kind has a temperature, one value for the whole cell: **T, temperature (K)**
in the Electrode group for solution models, **T (K)** for a surface-confined model, and
one **T, temperature (K)** in the mixed form for both sides of a mixed model (200 to
400 K, default 298.15 K = 25 °C). It is uniform and fixed during a run.

T enters through f = F/RT only: the Nernst equation, the Butler–Volmer and
Marcus–Hush–Chidsey exponents (λ is read in units of k_BT), the pH slope ln10·RT/F
(59.16 mV per pH unit at 25 °C, [2.5](#25-ph-and-ph_ref)), the RHE term and the ln K of
an E⁰ in a thermodynamic cycle. **Every other parameter is yours, at that temperature:**
D, k⁰ and k_s, E⁰′, α, λ, rate constants, pKa and C_dl are not converted from 25 °C.
Changing T and keeping them shows what F/RT alone does, not how your system behaves at
the new temperature. The limits are in [12, *Temperature*](12_known_limitations.md#temperature-enters-frt-only).

## 2.3 Current sign

echem-lab uses the **IUPAC convention: anodic (oxidation) current is positive**,
cathodic current negative. Every computed curve, every exported CSV, every fit and every
manifest is IUPAC, whatever the plots show.

**Current sign on plots** has two choices:

- *Anodic positive (IUPAC)*, the default;
- *Cathodic positive (US)*: every signed current on screen and in the figures is negated
  (Simulate, the Series curves and table, the Fit data working plot and fitted curves,
  the peak table and its baselines), and the current axis title says so, e.g.
  `I / µA (cathodic positive)`. The residuals of a CV or LSV fit follow it too; those of
  a chronoamperometry fit do not. Magnitudes (|i_p|, |slope|, |Q|) stay as they are, and
  the potential axis is not reversed.

This setting changes what you see, never what is computed or saved: the exported curve is
byte for byte the same under both choices. Each manifest records the choice under
`display`, with a note that the exported numbers ignore it.

**Measured files must be IUPAC on input.** The app never flips the sign of your data.
When the current–potential loop of a CV runs the way a cathodic-positive export would,
*Fit data* warns:

```text
The i–E loop of <file> runs the way cathodic-positive currents do. The model is IUPAC
(anodic > 0): if the instrument writes cathodic currents positive, the fit will not match.
```

and when files in one fit disagree, it names which run which way. Nucleation and
adsorption loops can trigger these warnings on genuine data: read them as a reason to
check, not as a verdict. If your instrument writes cathodic currents positive, change
the sign in the export (or in the instrument software) before uploading.

## 2.4 Reference electrode

Every potential you type (E⁰, E⁰′, the potential window, E_step) and every potential in a
measured file is taken against **your working reference electrode**, chosen in
**Reference electrode**. All of them must be against the same one: the app never shifts a
number you typed or loaded.

**Choices.**

| Choice | Potential against SHE | What it does |
|---|---|---|
| SHE | 0 V, by definition (a_H⁺ = 1, p_H₂ = 1 bar) | labels, and converts |
| SCE (saturated KCl) | +0.241 V at 25 °C | labels, and converts |
| Ag/AgCl (sat. KCl) | +0.197 V at 25 °C | labels, and converts |
| Ag/AgCl (3 M KCl) | +0.209 V at 25 °C | labels, and converts |
| Hg/Hg₂SO₄ (sat. K₂SO₄) | +0.640 V at 25 °C | labels, and converts |
| RHE | −(ln10·RT/F)·pH = −59.16 mV × pH at 25 °C | labels, converts at a known pH, and moves with the pH of each run (below) |
| Custom (default) | the value you type in **Its potential vs SHE (V)**, or none | your label (**Custom reference (label)**, free text, e.g. `Ag/AgCl (3.5 M KCl)` or `Fc⁺/Fc`); with no value it only labels |

The four tabulated potentials come from Smith & Stevenson (2007, Table 4.1, p. 75). SCE means
saturated KCl, as in that table. Two electrodes are not in the list: Ag/AgCl in 3.5 M KCl
(the chapter tabulates no potential for it) and Hg/HgO (its only value, 0.098 V, is the standard
potential, printed again under a "1 M NaOH" label although eq. 4.5 of Smith & Stevenson (2007)
puts a 1 M NaOH electrode elsewhere). For those, and for any other electrolyte, pick
Custom, type the name and, if you want conversion, the value from your own source.
Fc⁺/Fc has no fixed value (it depends on the solvent), so it is always Custom. A Custom
label left empty reads
`E / V (reference unspecified)` on the axes and `unspecified` in the manifests. An empty
value is not 0 V (0 V against SHE is SHE): it means no conversion. A Custom label that
reads like a built-in (`SHE`, `RHE`, any case) is still only a label: files record it as
`RHE (Custom)`, and it never moves with the pH. Pick the built-in in the list to use it.

**Changing it relabels.** Every potential axis reads `E / V vs <reference>` and every
manifest records the choice. Switching from one reference to another changes no number
already typed or loaded: if your files are against SCE, choose SCE and type everything
against SCE.

**Conversion happens once, on load, and only for potentials that declare another
reference.** A mechanism file may carry `reference` ([chapter 4](04_mechanism_files.md#42-field-reference)).
Loaded into the builder while the working reference is a different one, its E⁰ values
are converted: E(vs B) = E(vs A) + E_A(vs SHE) − E_B(vs SHE). A note says by how much:

```text
E⁰ values converted from RHE to SHE: -414.1 mV each, RHE evaluated at pH 7 (pH_ref).
```

The same holds for a mixed-model file loaded in the mixed form (each side). When either
side has no known value (a Custom label without one, or RHE without a pH), the file
loads as written with a warning. A file opened through **Session** instead sets
the working reference to the one it declares, and converts nothing (a mixed-model file
whose surface side declares a different reference from its solution side has the
surface side converted to the solution's, or loaded as written with a note). A
mechanism the builder saves declares the working reference (none when it is
unspecified).

**RHE and pH.** SHE does not depend on the pH; RHE does. The pH dependence of a
proton-coupled couple is a different thing, the pH layer of
[2.5](#25-ph-and-ph_ref); with RHE the two are terms of one expression, each applied
once. Against RHE, E⁰ is the value against RHE at the **reference pH of E⁰**, and each
run's potentials are against RHE at that run's pH, so for m protons and n electrons

```text
E⁰′(pH) vs RHE = E⁰ + 59.16 mV · (1 − m/n) · (pH − pH_ref)
```

A 1H⁺/1e⁻ couple stays put against RHE across a pH series and moves −59.16 mV per pH
against SHE. This holds wherever the pH changes from run to run: the pH series of the
Series tab and the per-file pH of a fit. A surface square scheme's E⁰′ typed against RHE
refers to its own **pH (at the surface)**, at the layer's temperature. The Nernstian line
of the peak trends against pH (*Fit data* → Diagnose) follows too: 59.16 mV · (1 − m/n)
per pH against RHE. A mechanism without any pH dependence has no pH and no pH series:
against RHE it is a fixed frame, and the app refuses conversions that need the RHE
value.

**Fitted E⁰.** Fit results give E⁰ in the working reference and, when its value is known
(not SHE itself), also against SHE, evaluated at the reference pH of E⁰ for RHE. Manifests
record the reference, its value against SHE, where that value comes from, the temperature
and, for RHE, the pH used (one per run in a pH series or a fit at several pH;
[chapter 7](07_traceability.md)).

**Limits.** Conversion is good to a few mV, not exact: the liquid-junction potential and
the temperature drift of the reference electrode are not modelled. The tabulated values
are at 25 °C and they do not include the junction between the electrode's filling solution
and yours. The SCE drifts −0.661 mV/K at 25 °C (Smith & Stevenson, 2007, Table 4.14), so
10 K away from 25 °C shifts the reference by about 7 mV; the chapter gives no usable drift
for the KCl-filled Ag/AgCl electrodes or for Hg/Hg₂SO₄, and advises against calomel
electrodes above 70 °C. The RHE term uses the model's temperature, as its pH layer
does; the other tabulated references stay at their 25 °C values.

Manifests written by `fit_folder.py` (batch fits) carry no Display choice and record
`reference_electrode: unspecified`.

## 2.5 pH and pH_ref

pH enters only where a model asks for it.

**Mechanism builder (solution models).** Tick
**pH-dependent**; then set **pH** (the solution pH) and **Reference pH of E⁰** (the pH at
which the E⁰ values you type hold; called `pH_ref` in files). Both fields take 0 to 14.
For an electron transfer with m protons and n electrons,

```text
E⁰′(pH) = E⁰ − 59.16 mV · (m/n) · (pH − pH_ref)
```

so with pH_ref = 0 (the default) you type E⁰ at pH 0, and with pH_ref = 7 the value at
pH 7. A step gated by a pKa runs at its rate times the fraction of the reacting form at
that pH, and a protonation step's equilibrium follows the pH. The model assumes a
buffered solution: the pH is the same everywhere and does not change during the scan.
[Chapter 4](04_mechanism_files.md) gives the full rules
([4.2](04_mechanism_files.md#42-field-reference)) and the ranges a file may hold.

> **Known gap.** Loading a mechanism file whose `pH` is `0.0` sets the builder's pH field
> to 7. Set it back to 0 after loading
> ([chapter 4](04_mechanism_files.md#42-field-reference) records the same).

> **Known gap.** The mixed model's copy of the builder shows the same pH controls, but a
> mixed model does not take a pH-dependent solution mechanism. A solution side with a
> transfer that carries protons, a pKa gate or a protonation step gets `Mixed model not
> supported: pH-dependent solution mechanisms are not built into mixed models`.

**Surface square scheme.** The surface-confined 1e⁻/1H⁺ square scheme has its own
**pH (at the surface)** field (−2 to 16). It is an input, never fitted.

**Fit data.** For a pH-dependent mechanism or a surface square scheme, the waveform
table of *Fit data* has a **pH** column, one value per file. It is read from the file
name (`DA_pH7.4.txt`, `pH_5`, `pH7p4`; values 0 to 14) or, when the name has none, taken
from the sidebar or builder; you can edit it. A pH series is then fitted globally, e.g.
E⁰ at pH_ref and a pKa from CVs at several pH.

## 2.6 How numbers are shown

**One SI prefix per plot.** A plot of currents uses one prefix for everything it shows,
and so does the peak table of *Diagnose* for each of its quantities (I_p, Q): the largest
finite magnitude decides, so every trace of an overlay shares the scale and that largest
value reads between 1 and 1000 (smaller ones may read below 1; below 1 pA or above
1000 A there is no further prefix). The Series results table is the exception: its
currents are in A, unscaled. The prefixes run from p to the plain unit (pA, nA, µA, mA,
A), with no kilo. A plot with nothing to scale by (all zero) uses µ. The app picks the
prefix from the value as printed at four significant figures, so 999.96 nA reads `1 µA`,
not `1000 nA`. Potentials are plotted in V and times in s, unscaled.

**Single values** carry their own prefix, at four significant figures: the *Sanity check*
reads e.g. `15.89 µA`. Potentials there are in V with four decimals, and a deviation from
the closed form is given in % for currents and charges and in mV for potentials (`—` where
there is no reference value).

**Concentration profiles** are plotted in mM against distance in µm, without prefixes.

**Input fields.** In the solution quick form, D and k⁰ show scientific notation with
three decimals (`7.000e-06`), potentials three decimals (`0.500`, i.e. to the mV), λ three
significant figures, and the other fields four. In the surface form, Γ_T, k_s, τ and the
protonation rates use the same scientific notation, E⁰′ three decimals, R_u four
significant figures, and the other constants three. In the builder tables, E⁰ shows
three decimals and the other numbers three significant figures.

**Fit results.** Each shared fitted value is shown with four significant figures and its
±1σ with two, in the unit of its label, not with a prefix. C_dl per file has three
significant figures and its ±1σ one, e.g. `12.3 ± 0.4` µF. ±1σ comes from the Jacobian
and assumes the model is right and the noise white: read it as a lower bound, not as the
full uncertainty ([chapter 5](05_fit_data.md#57-step-5-results)).

**Exports are not rounded or scaled.** Exported curves keep full values in A, V and s
(a mixed model's CSV also has coverages in mol/cm²) with the IUPAC sign. Parameters in
`fit.yaml`, session files and manifests keep the lab units their names carry
(`D_cm2_s`, `k0_cm_s`, `area_mm2`, `Cdl_uF`, …), at full precision. A manifest's
`display` block records what the screen showed (reference electrode, sign convention,
the units shown, e.g. `current: µA`). The
**Figure** buttons draw the plot as on screen (same units, axis titles and sign) in one
fixed publication style; **Figure file format** chooses SVG, PNG (600 dpi) or PDF.

**Numbers in files you write.** In a mechanism file, write numbers in exponent notation
with a decimal point and a signed exponent, `1.0e-05`, `1.0e+10`; `1e-5` is read as text.
[Chapter 4](04_mechanism_files.md) explains why ([Step 4 of the tutorial](04_mechanism_files.md#step-4-the-values)).

## References

Smith, T. J.; Stevenson, K. J. (2007). Reference electrodes. In Zoski, C. G. (ed.), *Handbook of Electrochemistry*, ch. 4, pp. 73–110. Elsevier.
