# 10. Choosing and defining a surface model

Chapter 3 describes how to write each surface model; this chapter says when to use which.
It puts the models side by side: what each assumes about the material on the electrode,
what it does to a cyclic voltammogram, how to define it in the form, in the text and in a
fit.yaml, and how to start its parameters. It ends with how to decide between two
candidates (fit both) and with the traps that make a diagnostic look like proof when it is
not.

The app does not choose a model for you, and this chapter gives no ranking rule. On
measured data the baseline, R_u and the capacitive background move the same diagnostics
the models are told apart by, and two models can give the same peak at one scan rate.
The signatures below say which models are worth fitting; the fits decide.

Sections: what each model assumes ([10.1](#101-what-each-model-assumes)), what each does
to a CV ([10.2](#102-what-each-model-does-to-a-cv)), defining and starting each
([10.3](#103-defining-each-model)), what is refused
([10.4](#104-what-is-refused)), deciding by fitting
([10.5](#105-deciding-between-candidates-fit-both)), caveats
([10.6](#106-caveats)) and known gaps ([10.7](#107-known-gaps)).

## 10.1 What each model assumes

Three questions sort the models. Answer them from what you know of the material before
you look at a CV; the CV then tests the answer.

**A monolayer or a thick film?** A monolayer (`(ads)` in the text, *Langmuir layer*,
*Frumkin interactions* or *Gaussian E⁰′ dispersion* in the form) is converted all at once:
every molecule touches the electrode, so its state follows the potential with no
transport. A thick film (`(film)`, *Finite film (Aoki)*) passes charge from site to site
by electron hopping or ion motion, which behaves as diffusion with a coefficient D_ct
across a thickness d; τ = d²/D_ct is the time charge takes to cross it. At a scan slow
against τ the film converts as a layer; at a fast one only the part near the electrode
does. A rough guide to which you have is Γ_T = Q/(nFA) at the slowest rate against a
monolayer: a molecule with a footprint of 1 nm² packs at 1.7 × 10⁻¹⁰ mol/cm², so a Γ_T ten
times that is not one layer.

**A pure solid or a miscible phase?** In a Langmuir layer the oxidised and reduced forms
mix ideally on the same sites, and every coverage between 0 and 1 is stable. Attraction
between neighbours (Frumkin, νGθ_T > 0) narrows the peak, and past νGθ_T = 2 the layer
separates into an oxidised and a reduced phase, a miscibility gap, which converts in
jumps held apart by a hysteresis ([3.3](03_simulate.md#33-surface-confined-models)). A
deposit that dissolves is the same question again: a pure solid has activity 1 however
much is left, and dissolves at k_dis·(S₀ − c(0)) (the `[solubility]` law); a state that is
one component of a film is a mixed phase, so its activity is its fraction at the outer face
and it dissolves at k_dis·(S₀·x − c(0)) ([3.4](03_simulate.md#dissolution-of-a-solid)).
A solid that reacts by ion insertion with nucleation and growth (`(solid)`) is not
modelled yet.

**Kinetics or equilibrium?** A Nernstian couple is at equilibrium with the potential at
every instant; a Butler–Volmer or Marcus–Hush–Chidsey couple converts at a finite rate
k_s, so its peaks separate as the scan rate grows (Laviron, 1979). In a film the rate acts
at the electrode/film boundary and competes with transport through the film: κ = k_s·τ
compares the two. Exchanges with the solution (release, uptake, dissolution) are always
finite rates in echem-lab, never an isotherm at equilibrium.

| Model | Monolayer or film | Phases | Electron transfer | Reach for it when |
|---|---|---|---|---|
| Langmuir layer, Nernstian | monolayer | ideal mixing | equilibrium | the reference every other model is compared with |
| Frumkin interactions | monolayer | interacting; past νGθ_T = 2 two phases | equilibrium up to νGθ_T 1.99; finite k_s past it | peaks narrower or wider than 90.6/n mV, or a ΔE_p already open at slow scans and nearly constant |
| Gaussian E⁰′ dispersion | monolayer | ideal mixing, many sites | equilibrium or kinetics | wide, symmetric peaks at every rate |
| Langmuir layer, Butler–Volmer or Marcus | monolayer | ideal mixing | finite k_s | ΔE_p that opens with the scan rate while I_p stays ∝ v |
| Finite film | film | one mixed phase | Nernstian, or a kinetic boundary | I_p that goes from ∝ v to ∝ v^½ across the rates, Γ_T above a monolayer |
| Mixed model: layer or film + release or dissolution | either | layer or film plus solution | as the layer or film | a charge that falls from cycle to cycle, more at slow scans |
| Solution model | none on the electrode | dissolved | as chosen | I_p ∝ v^½ and Q ∝ v^−½ at every rate |

## 10.2 What each model does to a CV

The gallery in `examples/surface_model_gallery/`
([README](../../examples/surface_model_gallery/README.md)) writes one couple, S0 ⇌ S1 + e⁻,
as each model: the same E⁰′ (0.2 V), the same amount (Γ_T = 1 × 10⁻¹⁰ mol/cm², 0.68 µC on
a 3 mm disc), n = 1, 298.15 K, no R_u and no double layer, swept −0.2 → 0.6 → −0.2 V for
four cycles at 10, 30, 100, 300 and 1000 mV/s. The values are chosen to make each
signature visible, not taken from a measurement. Its `make_gallery.py` makes the figures
and the table below; regenerate them there, not here.

The first cycle of every variant at every rate, with the current divided by v: the curves
of a layer fall on one another; those of diffusion shrink as v^−½; kinetics and transport
through a film pull them apart.

![First cycle of every gallery variant at 10–1000 mV/s, current divided by the scan rate](../../examples/surface_model_gallery/cvs_by_rate.png)

Every variant at 100 mV/s, with the ideal layer dashed in each panel (the phase
transition's jumps are clipped and labelled):

![Every gallery variant at 100 mV/s, the ideal layer dashed](../../examples/surface_model_gallery/overlay_100mVs.png)

The four cycles of the two variants that lose S1 to the solution, at 10 and 100 mV/s:

![Four cycles of the layer and the film losing S1, at 10 and 100 mV/s](../../examples/surface_model_gallery/cycles_loss.png)

The signature table (`signatures.md` in the gallery, rounded; `signatures.csv` has every
digit). It is measured with echem-lab's own peak diagnostics (`peaks.measure_cycles`,
no baseline: the curves are faradaic and noiseless) and their slopes across the rates, the
same numbers *Fit data → Diagnose* gives for measured files
([5.4](05_fit_data.md#peak-diagnostics-surface-confined-or-diffusion-controlled)):

| Variant | dlog I_p/dlog v | dlog Q/dlog v | E_p − E_p/2, 10 mV/s (mV) | E_p − E_p/2, 1 V/s (mV) | ΔE_p, 10 mV/s (mV) | ΔE_p, 1 V/s (mV) | dE_p,f/dlog v (mV) | Q_f, 10 mV/s (µC) | Q₄/Q₁, 10 mV/s | Q₄/Q₁, 1 V/s |
|---|---|---|---|---|---|---|---|---|---|---|
| Ideal Langmuir layer | 1.000 | 0.000 | 45.3 | 45.3 | 0.0 | 0.0 | -0.0 | 0.682 | 1.000 | 1.000 |
| Attractive Frumkin (νGθ_T = 1.5) | 1.000 | 0.000 | 8.4 | 8.4 | 0.0 | 0.0 | -0.1 | 0.682 | 1.000 | 1.000 |
| Frumkin phase transition (νGθ_T = 7) | 0.952 | -0.000 | 1.6 | 2.9 | 179.8 | 242.3 | 15.0 | 0.682 | 1.000 | 1.000 |
| E⁰′ dispersion (σ = 50 mV) | 1.000 | 0.000 | 77.4 | 77.4 | 0.0 | 0.0 | -0.0 | 0.682 | 1.000 | 1.000 |
| Butler–Volmer layer (k_s = 1 s⁻¹) | 0.932 | -0.000 | 47.7 | 74.4 | 14.5 | 305.4 | 73.1 | 0.682 | 1.000 | 1.000 |
| Nernstian finite film (τ = 1 s) | 0.729 | -0.066 | 45.6 | 56.8 | 6.5 | 58.2 | 13.9 | 0.682 | 1.000 | 0.669 |
| Kinetic finite film (τ = 1 s, k_s = 1 s⁻¹) | 0.685 | -0.084 | 48.2 | 89.9 | 20.2 | 233.4 | 55.3 | 0.682 | 1.000 | 0.597 |
| Layer losing S1 (k_des = 0.01 s⁻¹) | 0.998 | -0.000 | 45.1 | 45.3 | 1.3 | 0.0 | 0.3 | 0.682 | 0.091 | 0.976 |
| Film losing S1 (τ = 1 s, k_des = 0.01 s⁻¹) | 0.728 | -0.066 | 45.4 | 56.8 | 5.2 | 58.2 | 14.1 | 0.682 | 0.092 | 0.657 |
| Dissolved couple (diffusion, 0.035 mM) | 0.500 | -0.500 | 56.8 | 56.8 | 57.9 | 57.9 | 0.0 | 5.38 | 0.687 | 0.687 |

How to read it, column by column:

- **dlog I_p/dlog v and dlog Q/dlog v.** A layer gives 1 and 0, planar diffusion 0.5 and
  −0.5. A film lies between and moves from the first towards the second as the scan
  outruns τ: over 10–1000 mV/s the τ = 1 s film averages 0.73. Kinetics alone lowers the
  I_p slope a little (0.93) and leaves the charge alone.
- **E_p − E_p/2**, the half-width on the side the sweep comes from. The ideal layer gives
  45.3 mV, so its full width at half height is W½ = 2·(E_p − E_p/2) = 90.6/n mV (Laviron,
  1979); Nernstian diffusion gives 56.5 mV. Attraction narrows the peak (8.4 mV at
  νGθ_T = 1.5), dispersion widens it (77.4 mV at σ = 50 mV), and kinetics widens it more
  as v grows (47.7 → 74.4 mV).
- **ΔE_p and dE_p,f/dlog v.** A ΔE_p that opens with v is kinetics (14.5 → 305 mV for
  k_s = 1 s⁻¹) or transport through a film (6.5 → 58 mV for the Nernstian film, which has
  no kinetics at all). A ΔE_p already open at the slowest rate and nearly constant is the
  phase transition's hysteresis: 180 mV at 10 mV/s, the W₀ = 177 mV of νGθ_T = 7 plus the
  delay of each jump, which grows slowly with v.
- **Q_f and Q₄/Q₁**, the forward charge, and the fourth cycle's forward charge over the
  first's. Every surface variant passes the same 0.682 µC at 10 mV/s; the dissolved couple
  passes more, and less at each faster rate (Q ∝ v^−½). A loss to the solution makes
  Q₄/Q₁ small, and smaller at slow scans (0.09 at 10 mV/s, 0.98 at 1 V/s), where the
  material has more time to leave per cycle. A Nernstian film at fast scans (0.67) and the dissolved couple (0.69) also give
  Q₄/Q₁ < 1 with no loss: see [10.6](#106-caveats).

What the table does not show: the half-width and I_p of the phase transition are set by
the 1 mV point spacing, not by the layer (its jumps are narrower than one interval, whose
current is averaged), so its 1.6 mV and its I_p slope of 0.95 are not properties of the
model; its ΔE_p and charge are exact. Repulsion (νGθ_T < 0) widens the peak as dispersion
does and is not in the gallery: a wide symmetric peak is a candidate for both.

## 10.3 Defining each model

Each gallery variant has a folder in `models/` with the model in both forms:

- `fit.yaml`, the variant as a fit configuration with its values and a choice of keys to
  fit. Load it in the app (sidebar → Session → Load) to get the model in the forms, or
  apply it to a folder of your own files with `fit_folder.py`. Its values are the
  gallery's, not starting values for your data: replace them as below.
- `model.txt`, the same model in the text notation
  ([4.6](04_mechanism_files.md#46-the-mechanism-as-text)), with the values of the
  variables list as comments.

| Model | Form | Text | fit.yaml | Fit keys |
|---|---|---|---|---|
| Langmuir layer | Surface-confined → Regime *Langmuir layer* | `S0(ads) = S1(ads) + e` | `surface:` with every interaction, `sigma_E0_V` 0 and `tau_film_s: null` | `S.Gamma`, `ET1.E0` (+ `ET1.ks`, `ET1.alpha` with kinetics) |
| Frumkin interactions | Regime *Frumkin interactions*: β·θ_T, γ·θ_T, λ·θ_T, μ·θ_T | `(ads)` as above; the interactions have no syntax: set them in the form | `beta`, `gamma`, `lam`, `mu` | `S.lambda` (and `S.beta`, `S.gamma`, `S.mu`), `ET1.ks` past νGθ_T = 2 |
| E⁰′ dispersion | Regime *Gaussian E⁰′ dispersion*: σ(E⁰′) | `(ads)`; σ has no syntax: set it in the form | `sigma_E0_V` > 0 | `S.sigma_E0` |
| Kinetic layer | *Electron transfer: Butler–Volmer* (or *Marcus–Hush–Chidsey*) | `(ads)`, and the kinetics selector of the variables list | `ks_s` finite (`.inf` is Nernstian) | `ET1.ks`, `ET1.alpha` |
| Finite film | Regime *Finite film (Aoki)*: τ = d²/D_ct; with kinetics k_s = k⁰/d | `S0(film) = S1(film) + e` | `tau_film_s` a number | `S.tau_film` (+ `ET1.ks`) |
| Layer or film + release | Mixed surface–solution: exchanges table, k_des | the couple in `(ads)` or `(film)`, a dissolved couple for the released species, and `P(ads) = P(sol)` | `mixed:` with an entry of `exchanges:` | `ads.S.Gamma`, `ads.ET1.E0`, `X1.k_des` (+ `ads.S.tau_film`) |
| Solid dissolving at its solubility | Mixed: dissolutions table, k_dis and S₀ (or Ksp) | `S0(ads) = S0(sol) [solubility]` (or `[ksp]`) | an exchange with `kind: solubility` | `X<j>.k_dis`, `X<j>.S0` |
| Dissolved couple | Solution | `S0 = S1 + e` | `mechanism:` or the quick form | `ET1.E0`, `D.all` (+ k⁰) |

The fit.yaml column names the keys of the legacy `surface:` body, which every reader
still loads and hand-written files use; since 2.0 the app and the gallery write the same
model as its reaction network instead (*How a surface model is saved*, below). A Nernstian
film in the legacy form, as the gallery wrote `models/06_nernstian_film/fit.yaml` before
2.0, with the sections the app does not need cut:

```yaml
# manual: fit
schema: 2
surface:
  couples:
  - {E0: 0.2, n: 1, ks_s: .inf, alpha: 0.5}
  Gamma_mol_cm2: 1.0e-10
  tau_film_s: 1.0
electrode: {geometry: planar, area_mm2: 7.07}
waveform: {technique: CV}
fit: [S.Gamma, ET1.E0, S.tau_film]
```

### What each parameter means, and how to start it

*Suggested fit start values* in step 2 of Fit data reads several of these from the peaks
([5.4](05_fit_data.md#starting-values-from-the-diagnostics)). Use it first and type the
rest from the rules below. Each is a start for the fit, not a result.

- **Γ_T (mol/cm²)**, the total amount of the couple per geometric area. Start from
  Q_f/(nFA) at the slowest scan rate, where conversion is most complete; step 2 suggests
  it for a layer when the forward and reverse charges agree within 10 %. For a film it
  gives no value (a fast scan converts only part of it): read Q at the slowest rate by
  hand.
- **E⁰′ (V)**, the formal potential. Start from the median E₁/₂ = (E_p,a + E_p,c)/2 of
  the slow scans; step 2 suggests it for one couple. For a Frumkin layer E₁/₂ is the
  centre E_c, and the suggestion takes the interaction terms off.
- **k_s (s⁻¹) and α**, the rate constant of the couple at E⁰′ and the transfer
  coefficient. Start k_s from ΔE_p on Laviron's (1979) working curve: step 2's **Read k⁰ / k_s
  from ΔE_p**, for a Langmuir layer with one Butler–Volmer couple. Start α at 0.5 and
  free it only when the anodic and cathodic peaks shift unequally with v.
- **νGθ_T = λ − γ − μ + β**, the net interaction (> 0 attraction, < 0 repulsion; 2 is the
  critical point). Reversible data fix only νGθ_T and one other combination (sθ_T), so fit
  one coefficient (`S.lambda`, as the gallery does) and hold the others. Past 2, start
  νGθ_T and k_s from step 2's phase-transition row and its **Refine νGθ_T and k_s by
  simulation**: a fit started more than about one point spacing from the jumps does not
  find them.
- **σ(E⁰′) (V)**, the width of the Gaussian spread of E⁰′ over the sites. Start from how
  much wider the peak is than the ideal 45.3/n mV half-width: in the gallery σ = 50 mV
  turns it into 77.4 mV.
- **τ = d²/D_ct (s)**, the time charge takes to cross the film. The film behaves as a
  layer while w = nFvτ/RT is small and as diffusion when it is large; in the gallery w
  runs from 0.39 to 39 for τ = 1 s. Start τ at about RT/(nF·v*), with v* the scan rate
  around which the I_p slope bends below 1, and refine by fitting several rates at once:
  τ is fixed by the change with v, not by one curve.
- **k_s = k⁰/d (s⁻¹) of a film**, the boundary rate constant divided by the thickness.
  Step 2 gives no value. Fit the Nernstian film first, then add k_s if ΔE_p at the slow
  scans stays above the Nernstian film's; κ = k_s·τ well above w means the boundary does
  not limit.
- **k_des (s⁻¹)**, the first-order rate at which a state leaves for the solution. For a
  thin layer or film (Da = k_des·τ ≪ 1), Q₄/Q₁ ≈ exp(−k_des·t), with t the time the
  state is held over the three cycles between the two forward sweeps (roughly, the time
  spent past E⁰′). In the gallery, S1 holds above E⁰′ for 80 s per cycle at 10 mV/s:
  exp(−0.01 × 240) = 0.091, the table's 0.091. Start k_des = −ln(Q₄/Q₁)/t from your
  slowest rate.
- **k_dis (cm/s) and S₀ (mM)** of a solubility law: S₀ from the literature where there is
  one (≈ 5 µM in water for the mediator of [3.4](03_simulate.md#dissolution-of-a-solid),
  Zhao & Luong, 1993), k_dis as a mass-transfer constant to be fitted. The Med model was
  built and checked on tetrathiafulvalene (TTF), the compound of the cited papers (Shaw,
  Marken & Bond, 1996; Wooster et al., 2001; Zhao & Luong, 1993).
- **D (cm²/s) and c (mM)** of a dissolved couple: step 2 suggests D from Randles–Ševčík
  for the quick form E when the peaks are close to reversible.

### How a surface model is saved: the reaction network

**What it is.** Since echem-lab 2.0 **Export config (fit.yaml)** and **Save
session** write a surface layer or film as a reaction network (`network:`), the same
saved format as a builder mechanism ([4.5](04_mechanism_files.md#45-loading-saving-and-sharing)).
It holds the same model, field by field, in one format for every model kind; its parameter
names are the fit keys of this chapter's table, so a file says what can be fitted. The
simulation does not change.

**What it holds.** The layer's states are species of phase `ads` (a film's, `film`),
named `S0` (most reduced), `S1`, … for a chain, or `Red`, `Ox`, `HRed`, `HOx` for the
1e⁻/1H⁺ square. Each couple is a reaction `ETj`, `S_j + n e⁻ = S_(j−1)`, under the law
`bv` (with `k0` and `alpha`: Butler–Volmer, `k0` being k_s in s⁻¹; without them: a
Nernstian couple) or `marcus` (`k0` and `lambda`). Everything that is not a reaction is
the phase's, under `phases:`: `Gamma` (Γ_T), the four Frumkin coefficients `beta`,
`gamma`, `lambda`, `mu` (written together when any is non-zero), `sigma_E0` (dispersion),
and for a film `tau` (d²/D_ct) and `tau_ratio`. The network treats interactions, a site
distribution and charge transport as properties of a phase, not as reactions. R_u (`Ru_ohm`), the reference electrode, notes and a temperature other than
25 °C (`T_K`) travel beside them. A Frumkin layer past νGθ_T = 2 (the gallery's
`03_frumkin_phase`), as a fit.yaml:

```yaml
# manual: fit
schema: 2
network:
  rate_convention: IUPAC
  pH: null
  pH_ref: 0.0
  species:
  - {name: S0, phase: ads}
  - {name: S1, phase: ads}
  phases:
    ads: {Gamma: S.Gamma, beta: S.beta, gamma: S.gamma, lambda: S.lambda, mu: S.mu}
  reactions:
  - {label: ET1, lhs: {S1: 1}, rhs: {S0: 1}, electrons: 1, protons: 0, law: bv,
     params: {E0: ET1.E0, k0: ET1.ks, alpha: ET1.alpha}}
  values: {ET1.E0: 0.2, ET1.ks: 1000.0, ET1.alpha: 0.5, S.Gamma: 1.0e-10, S.beta: 3.5,
           S.gamma: 0.0, S.lambda: 3.5, S.mu: 0.0}
electrode: {geometry: planar, area_mm2: 7.07}
waveform: {technique: CV}
fit: [S.Gamma, ET1.E0, S.lambda]
```

The square adds its HOx/HRed couple, whose E⁰′ is `null` because the free-energy cycle
fixes it (Laviron, 1980, eq. 30), and its two protonations as reactions with H⁺ at the
surface pH (`pH:`), each with its `kf` (kH, M⁻¹ s⁻¹) and `pKa`:

```yaml
# manual: fit
schema: 2
network:
  rate_convention: IUPAC
  pH: 6.5
  pH_ref: 0.0
  species:
  - {name: Red, phase: ads}
  - {name: Ox, phase: ads}
  - {name: HRed, phase: ads}
  - {name: HOx, phase: ads}
  phases:
    ads: {Gamma: S.Gamma}
  reactions:
  - {label: ET1, lhs: {Ox: 1}, rhs: {Red: 1}, electrons: 1, protons: 0, law: bv,
     params: {E0: ET1.E0, k0: ET1.ks, alpha: ET1.alpha}}
  - {label: ET2, lhs: {HOx: 1}, rhs: {HRed: 1}, electrons: 1, protons: 0, law: bv,
     params: {E0: SQ.E0, k0: SQ.ks, alpha: SQ.alpha}}
  - {label: C1, lhs: {Ox: 1}, rhs: {HOx: 1}, electrons: 0, protons: 1, law: mass_action,
     params: {kf: SQ.kH_ox, pKa: SQ.pKa_ox}}
  - {label: C2, lhs: {Red: 1}, rhs: {HRed: 1}, electrons: 0, protons: 1, law: mass_action,
     params: {kf: SQ.kH_red, pKa: SQ.pKa_red}}
  values: {ET1.E0: 0.15, ET1.ks: 40.0, ET1.alpha: 0.55, SQ.E0: null, SQ.ks: 30.0,
           SQ.alpha: 0.5, SQ.kH_ox: 1.0e+9, SQ.pKa_ox: 4.5, SQ.kH_red: 1.0e+9,
           SQ.pKa_red: 8.5, S.Gamma: 2.0e-10}
electrode: {geometry: planar, area_mm2: 7.07}
waveform: {technique: CV}
fit: [S.Gamma, ET1.E0, SQ.pKa_ox]
```

A film is the same with `phase: film` on its states and `film: {Gamma: S.Gamma, tau:
S.tau_film}` under `phases:`. A CPE (`capacitance:`) and an R_u law (`resistance:`) stay
beside the model, as in any fit.yaml.

**How old files are read.** A fit.yaml or session holding the legacy `surface:` body (1.x
or early 2.0 versions, including the gallery's and the examples' previous files, kept in
`tests/fixtures/v2_0/legacy_examples/`) loads as before, to the same model and the same
curve. Saving it again writes the network.

**When it stays `surface:`.** A model is written as a network only when the network reads
back to exactly the same model; otherwise the file keeps the legacy body, which loads the
same. In practice this happens for an α typed on a Nernstian couple (a Nernstian couple
has no α in the network) and for notes holding values YAML cannot give back as they were.

**Limits.** A surface model has no file of its own: its network travels in a fit.yaml or
session (*Load a session* refuses a surface network alone, saying so). A hand-edited
network is loaded only when it is exactly what the model writes (state names, labels,
parameter names, the Frumkin coefficients together, no Γ_max on a layer alone); anything
else is refused with the reason, never read as another model.

## 10.4 What is refused

The app refuses a combination the solver does not support, at load or on the page, with
the reason; it never approximates it. The surface model's own limits are in the regime
table of [3.3](03_simulate.md#33-surface-confined-models); those that bear on choosing:

- **A Nernstian couple past νGθ_T = 1.99.** The phase transition's jump needs finite
  kinetics: give k_s.

```yaml
# manual: fit error: νGθ_T = 7 > 1.99 with a reversible couple
schema: 2
surface:
  couples:
  - {E0: 0.2, n: 1, ks_s: .inf, alpha: 0.5}
  Gamma_mol_cm2: 1.0e-10
  beta: 3.5
  lam: 3.5
electrode: {geometry: planar, area_mm2: 7.07}
waveform: {technique: CV}
fit: [S.Gamma, ET1.E0, S.lambda]
```

- **νGθ_T above 10** (W₀ above 0.31 V per electron), and **R_u > 0 past 1.99**.
- **Interactions or dispersion in a film**, and interactions with dispersion: each regime
  is one assumption at a time.

```yaml
# manual: fit error: the finite film model has no interactions or dispersion
schema: 2
surface:
  couples:
  - {E0: 0.2, n: 1, ks_s: .inf, alpha: 0.5}
  Gamma_mol_cm2: 1.0e-10
  beta: 0.5
  lam: 0.5
  tau_film_s: 1.0
electrode: {geometry: planar, area_mm2: 7.07}
waveform: {technique: CV}
fit: [S.Gamma, ET1.E0, S.tau_film]
```

- **A fit key of another regime**, for example `S.tau_film` on a layer: the message lists
  the keys the regime takes.
- **Marcus kinetics with Frumkin interactions or a square scheme.**
- In a mixed model: repulsive Frumkin interactions, an uptake that takes νGθ_T·Γ_max/Γ_T
  past the limits, Frumkin interactions with reprecipitation onto a Henry layer, Marcus,
  uptake, Γ_max, reprecipitation or tau_ratio ≠ 1 on a film, and two dissolutions of one
  solid state; off a ramp, a reversible couple behind R_u and, at C_dl = 0, a feedback K
  past 10⁴ ([13.4](13_mixed_models.md#134-what-is-refused)). Every other law runs in a
  mixed model.
- In the text: an `(ads)` layer and a `(film)` in one text, and the reserved `(solid)`
  phase ([4.6](04_mechanism_files.md#46-the-mechanism-as-text)).

## 10.5 Deciding between candidates: fit both

When the signatures leave two models standing, fit each to the same files and compare the
fits. This is the only test that uses every point of every curve, and the one that holds
when a diagnostic depends on the baseline.

1. **Fix the data side once.** The same files, blanks, segments, fit windows, background
   and capacitance (C_dl or CPE) for every candidate: a difference in the fits must come
   from the model, not from the treatment.
2. **Use several scan rates in one fit.** Most of the models differ in how the curve
   changes with v (a film against a layer, kinetics against a phase transition), not in one
   curve. A fit of one rate rarely tells them apart.
3. **Fit candidate A** from its starting values (10.3) and save its results: step 5's
   Fit manifest, the parameters CSV and the residuals figure
   ([5.7](05_fit_data.md#57-step-5-results)). Changing the model hides the result on
   screen, so save it before you switch.
4. **Fit candidate B** the same way. Where B contains A (a kinetic layer contains the
   Nernstian one as k_s → ∞; a kinetic film the Nernstian film; a layer with release the
   layer with k_des = 0), start B from A's fitted values.
5. **Compare**, in this order:
   - the **residuals** over the whole sweep: a trend (a slope, a wave at the peak, a step
     at the vertex) that one model leaves and the other does not is the strongest
     evidence there is;
   - the **RMSE** of each fit on the same points; a model with more parameters always
     fits at least as well, so a small gain is no reason to prefer it;
   - the **parameters**: values that are physical (a Γ_T compatible with what was
     deposited, a τ compatible with the film's thickness), no parameter stopped at a bound,
     no identifiability warning, no correlation near ±1 among the ones that distinguish the
     models;
   - **stability**: the same values from different starts and from a subset of the
     rates.
6. **Report both** when the data do not separate them, with what would (another rate,
   another Γ_T, R_u from impedance).

A loss to the solution is seen across cycles, and Fit data fits the first cycle of each
file only. Fit every cycle at once with `fit_folder.py` and a fit.yaml with `cycles:`
([5.6](05_fit_data.md#multi-cycle-files-in-fit_folderpy)).

## 10.6 Caveats

- **The baseline can change the conclusion.** On measured films almost every diagnostic
  can depend on the baseline: the reverse sweep has no clean stretch before its peak, and
  a line extrapolated from the forward wave's tail makes a false peak. Read the
  diagnostics under **Compare baselines**
  ([5.4](05_fit_data.md#peak-diagnostics-surface-confined-or-diffusion-controlled)) and
  trust only the conclusions every baseline shares
  ([setting baselines](05_fit_data.md#setting-peak-baselines-reverse-sweep-first)).
- **ΔE_p at slow scans alone does not prove kinetics.** Four things open it: finite k_s,
  R_u (behind R_u, λ = (nF/RT)·Q₀·v·R_u ≈ 0.01 V already separates the peaks by about
  10 mV), transport through a film (6.5 mV at 10 mV/s in the gallery's Nernstian film),
  and a phase transition (≈ W₀ = 177 mV at slow scans, 180 mV at 10 mV/s in the gallery,
  widening slowly with v: 242 mV at 1 V/s). A finite k_s and R_u are strongly correlated
  in a fit: give R_u from impedance when you can, and look at how ΔE_p changes with v, not
  at one value.
- **The capacitive background moves the slopes.** A double-layer current grows as v (or
  v^α for a CPE, [5.5](05_fit_data.md#capacitance-c_dl-or-cpe)) and adds to I_p if the
  baseline does not take it off, pulling a diffusion slope up towards a layer's. A CPE
  cannot be fitted behind R_u > 0 in the app yet; a fit.yaml run by `fit_folder.py` can,
  for surface models and for solution and mixed models.
- **Q₄/Q₁ < 1 alone does not prove a loss.** The Nernstian film at 1 V/s (0.67) and the
  dissolved couple (0.69) lose nothing: the reverse sweep does not restore the starting
  state (the film is not fully re-reduced; the diffusion layer is depleted). A loss falls
  more at slow scans; compare Q₄/Q₁ across rates.
- **The width and I_p of a phase transition are sampling-limited.** Its jumps are often
  narrower than the spacing between points, and the current is averaged over each
  interval, so E_p − E_p/2 and I_p follow the spacing; ΔE_p and Q do not.
- **W½ = 2·(E_p − E_p/2) only for a symmetric peak.** The diagnostics measure the
  half-width on the side the sweep comes from; a kinetic, film or diffusion peak is not
  symmetric, and doubling that half-width is not its full width.
- **The gallery has no noise, background or R_u.** Its numbers are what each model does
  alone; on measured data each is moved by the treatment.

## 10.7 Known gaps

- No helper ranks the models from the diagnostics, by decision: signatures are often
  ambiguous on real data, and the fits decide.
- The gallery's loss variants use the first-order release (k_des); the `[solubility]` and
  `[ksp]` laws are described in [3.4](03_simulate.md#dissolution-of-a-solid) but not
  simulated there.
- Solid deposits that react by ion insertion with nucleation and growth (`(solid)`) are
  not modelled.
- A mixed model has no Series tab, so a scan-rate series of one is made with Simulate, one
  rate at a time, or with `make_gallery.py` as a template.

## References

Laviron, E. (1979). General expression of the linear potential sweep voltammogram in the case of diffusionless electrochemical systems. *J. Electroanal. Chem.* 101, 19–28. [doi:10.1016/S0022-0728(79)80075-3](https://doi.org/10.1016/S0022-0728%2879%2980075-3)

Laviron, E. (1980). Theoretical study of a 1e, 1H⁺ surface electrochemical reaction (four-member square scheme) when the protonation reactions are at equilibrium. *J. Electroanal. Chem.* 109, 57–67. [doi:10.1016/S0022-0728(80)80106-9](https://doi.org/10.1016/S0022-0728%2880%2980106-9)

Shaw, S. J.; Marken, F.; Bond, A. M. (1996). Detection of new features associated with the oxidation of microcrystalline tetrathiafulvalene attached to gold electrodes by the simultaneous application of electrochemical and quartz crystal microbalance techniques. *Electroanalysis* 8, 732–741. [doi:10.1002/elan.1140080806](https://doi.org/10.1002/elan.1140080806)

Wooster, T. J.; Bond, A. M.; Honeychurch, M. J. (2001). Resistance transitions detected by analysis of the voltammetry of tetrathiafulvalene microparticles adhered to electrode surfaces under conditions of dynamic resistance compensation. *Electrochem. Commun.* 3, 746–752. [doi:10.1016/S1388-2481(01)00254-5](https://doi.org/10.1016/S1388-2481%2801%2900254-5)

Zhao, S.; Luong, J. H. T. (1993). Bioelectrocatalysis of a water-soluble tetrathiafulvalene–2-hydroxypropyl-β-cyclodextrin complex. *Anal. Chim. Acta* 282, 319–327. [doi:10.1016/0003-2670(93)80217-9](https://doi.org/10.1016/0003-2670%2893%2980217-9)
