# 13. Mixed models: layer laws, exchanges and geometry

[Section 3.4](03_simulate.md#34-mixed-surfacesolution-models) says what a mixed model is
and how to fill in its form. This chapter is the reference behind it: which law the
layer can follow and what each one's numbers mean, how uptake, release and dissolution
act under each law, which electrode shapes the model runs on, what is still refused, and
how closely the solver was checked. It ends with two examples of the newest cases: a
Frumkin layer that takes up material, and a Med-like layer that releases it from a
microsphere.

Sections: the layer laws ([13.1](#131-the-layer-laws)), exchanges under each law
([13.2](#132-uptake-release-and-dissolution-under-each-law)), geometry
([13.3](#133-geometry)), what is refused ([13.4](#134-what-is-refused)), accuracy
([13.5](#135-accuracy-against-the-reference-solutions)) and the examples
([13.6](#136-examples)).

## 13.1 The layer laws

A mixed model's layer follows any law a surface model follows on its own
([3.3](03_simulate.md#33-surface-confined-models)), with its exchanges acting on it, within
the refusals of [13.4](#134-what-is-refused). In the mixed form the **Layer law** radio,
under the couples table, picks one of four and draws the surface sidebar's own fields for
it. A finite film takes no law: the radio is hidden when **Surface side** is *Finite film
(Aoki)*.

| Layer law | Its fields (form) | Its keys (file) | Fit keys | Source |
|---|---|---|---|---|
| Langmuir layer | none | none | — | Laviron, 1979 |
| Frumkin interactions | β·θ_T, γ·θ_T, λ·θ_T, μ·θ_T | `beta`, `gamma`, `lam`, `mu` | `ads.S.beta`, `ads.S.gamma`, `ads.S.lambda`, `ads.S.mu` | Laviron, 1974; Laviron & Roullier, 1980 |
| Gaussian E⁰′ dispersion | σ(E⁰′) (V) | `sigma_E0_V` | `ads.S.sigma_E0` | Clark & Bowden, 1997 |
| 1e⁻/1H⁺ square scheme | pH (at the surface), pKa of HOx, pKa of HRed; with kinetic couples also k_s and α of HOx/HRed and the two k_H | `square: {pH, pKa_ox, pKa_red, ks_s, alpha, kH_ox, kH_red}` | `ads.SQ.pKa_ox`, `ads.SQ.pKa_red` (kinetic: `ads.SQ.ks`, `ads.SQ.alpha`, `ads.SQ.kH_ox`, `ads.SQ.kH_red`) | Laviron, 1980 |

Independently of the law, a couple with a value in the **λ (eV)** column of the couples
table runs Marcus–Hush–Chidsey kinetics instead of Butler–Volmer (`lambda_eV` on the
couple in a file, fit key `ads.ET<j>.lambda_eV`; Weber & Creager, 1994). The fit keys of
the layer always start with `ads.`; [5.6](05_fit_data.md#56-step-4-fit) lists the rest.

### Langmuir

Ideal adsorbed states with no interactions, one E⁰′ per couple, Butler–Volmer kinetics
with a potential-independent α (Laviron, 1979). A chain of couples (S0 ⇌ S1 ⇌ S2 …, one
row per couple) is allowed. Every mixed-model file without the keys above holds this
law.

### Frumkin interactions

Lateral interactions between adsorbed molecules, on one couple. The form takes the four
coefficients of Laviron & Roullier (1980), each times θ_T, and shows the combined
interaction parameter under them, as the surface sidebar does:

```text
νGθ_T = λ − γ − μ + β
```

νGθ_T > 0 is attraction (a narrower, taller peak), < 0 repulsion. In Laviron's treatment
the interaction term of the isotherm is νGθ_T(1 − 2f), with G = a_O + a_R − 2a_OR and
θ_T = Γ_T/Γ_m the layer's coverage of the site capacity (Laviron, 1974, eqs. 9 and 11–12,
pp. 396–397), and the reversible peak's width diverges at νGθ_T = 2 (eq. 15,
Ψ_p = (4 − 2νGθ_T)⁻¹, p. 400). Bard et al. (2022, eqs. 17.2.16–17.2.17,
p. 761) state the same parameter. The limits are the surface model's:

- **0 ≤ νGθ_T ≤ 1.99 with a reversible couple** (empty k_s). Past 1.99 the page says
  `νGθ_T = … > 1.99 with a reversible couple: too close to the phase transition at νGθ_T =
  2 (Laviron 1974), or past it. …`: give k_s.
- **Up to νGθ_T = 10 with a finite k_s.** Past 2 the layer runs the phase law: two
  metastable branches, a jump at each spinodal and a slow-scan hysteresis W₀ that does not
  depend on the scan rate ([3.3](03_simulate.md#33-surface-confined-models), *Past
  νGθ_T = 2*; Scholz et al., 2005, §5.11.6). The caption gives W₀ and the
  spinodals, as for the layer alone.
- **νGθ_T < 0 (repulsion) is refused in a mixed model** ([13.4](#134-what-is-refused)).

**The interaction follows the layer's amount.** The coefficients you type are taken at
the layer's starting amount Γ_T and act on fractions of it. When an exchange changes the
amount, the interaction changes with it: at a total ΣΓ the layer behaves with

```text
g_eff = νGθ_T · ΣΓ/Γ_T
```

which is Laviron's νGθ_T with θ_T taken at the current amount (his θ_T is a variable of
the isotherm: Laviron, 1974, pp. 400–401). Release weakens the interaction; uptake onto
free sites (Γ_max > Γ_T) strengthens it, up to νGθ_T·Γ_max/Γ_T. The model card says so in its first
line (for example `uptake takes g = 0.8 to g_eff = 1.6 at Γ_max`), and when a run's uptake
has grown the amount past Γ_T, a library or command-line result also carries
`metadata["g_eff"]`, a sentence giving the largest amount (× Γ_T) and the g_eff the run
reached (no key when the amount never passed Γ_T, nor on a pulse, which has no Γ); the
app's Simulate tab does not show it. That largest reachable value must stay within the
limits above, or the model is refused (13.4). Where it can pass 2, the layer is
graded for the phase law over every amount it can reach.

**The exchanges themselves are Langmuir.** The layer's own redox equilibrium is Frumkin's,
but its uptake and release rates carry no Frumkin factor. Laviron (1974, eqs. 1–2, p. 395)
puts each species' own interaction term, exp(−2a_Oθ_O − 2a_ORθ_R) for O, in its
adsorption equilibrium with the solution; the four coefficients β, γ, λ, μ fix only the
O/R activity ratio, not each species' own term, so they cannot fill it in. The model card
lists this as an assumption, and the result carries `metadata["exchange_activity"]`. With
fast exchanges the layer then comes to Langmuir's equilibrium with the solution, not
Laviron's. Lifting it needs per-species constants (a_O, a_R, a_OR), which echem-lab
does not have and does not plan
([12.2](12_known_limitations.md#122-accuracy)).

**The start.** A Frumkin layer starts at its own interacting equilibrium at E_start; a
phase layer (νGθ_T > 2) by the rule the layer alone uses. A state that exchanges with a
species absent from the bulk starts empty, as in a Langmuir layer
([3.4](03_simulate.md#the-forms-above-the-tabs)); a phase layer so emptied cannot use that
rule, starts with everything in the other state, and says so (`metadata["phase_start"]`).

### Gaussian E⁰′ dispersion

A layer whose E⁰′ is spread by a Gaussian of width σ (heterogeneous sites; Clark & Bowden,
1997), with Butler–Volmer or Marcus couples. Not combined with interactions (the page says
`interactions and E0' dispersion cannot be combined`). Each exchange acts on every site
group with the same rates, and a dissolution acts on each group with its share of the
layer.

### The 1e⁻/1H⁺ square scheme

Ox/Red is couple 1; HOx/HRed are added, joined to them by two protonations (Laviron, 1980).
The E⁰′ of HOx/HRed is not a parameter: the thermodynamic cycle fixes it from E⁰′(Ox/Red)
and the two pKa (eq. 30), and the caption gives it with the apparent E_r at the chosen pH
(eq. 41). The square takes one one-electron couple, no interactions, no dispersion and no
Marcus kinetics; its rates are either all finite or all infinite, as couple 1 is (the
square's own messages, [3.3](03_simulate.md#33-surface-confined-models)).

**Its four states**, numbered for the exchanges as the form's state list numbers them:

| State | S0 | S1 | S2 | S3 |
|---|---|---|---|---|
| Form | Red | Ox | HRed | HOx |

An exchange or a dissolution can name any of them (`state: 0` to `3` in a file).

- **A kinetic square** (finite k_s and k_H) runs all four states, and an exchange acts on
  its own state.
- **A reversible square** (every rate empty or infinite) runs as one couple at its
  apparent E_r, with two pools: Red + HRed and Ox + HOx. Within a pool, protonation is at
  equilibrium at the surface pH: the protonated share is φ_H = 1/(1 + 10^(pH − pKa)) (pKa
  of HRed for the reduced pool, of HOx for the oxidised one), the bare share 1 − φ_H. An
  exchange on one form acts on its pool with that share: a release takes k_des·φ·Γ_pool
  (φ the form's share), an uptake puts its whole flux into the pool (the form protonates
  or deprotonates at once), and a dissolution of the form is switched off as the form's
  amount φ·Γ_pool runs out. This mapping is exact only when protonation is faster than
  the exchange. The reversible square's couple runs as Butler–Volmer at
  k_s = 1e6 s⁻¹ ([12.2](12_known_limitations.md#122-accuracy)).

The pH is an input, not a fitted value. In Fit data each file takes the pH in its name
(editable in the file table); `fit_folder.py` fits every file at the fit.yaml's pH
([12.1](12_known_limitations.md#121-refused-combinations)). The app's text mode refuses a
square on a mixed layer (the form, the files and the library take it).

A reversible square with a protonated state released to the solution, as a file:

```yaml
# manual: mixed
schema: 2
mixed:
  solution:
    name: released HRed
    species:
    - {name: A, D_cm2_s: 7.0e-06, c_mM: 0.0}
    - {name: B, D_cm2_s: 7.0e-06, c_mM: 0.0}
    transfers:
    - {ox: A, red: B, E0: -0.8, n: 1, k0_cm_s: .inf, alpha: 0.5}
  surface:
    couples:
    - {E0: 0.15, n: 1, ks_s: .inf, alpha: 0.5}
    Gamma_mol_cm2: 5.0e-11
    square: {pH: 7.0, pKa_ox: 5.0, pKa_red: 9.0}
  exchanges:
  - {state: 2, species: A, k_ads_M_s: 0.0, k_des_s: 0.05}
```

A state number past the square's four is refused:

```yaml
# manual: mixed error: X1: state must be 0..3
schema: 2
mixed:
  solution:
    name: released HRed
    species:
    - {name: A, D_cm2_s: 7.0e-06, c_mM: 0.0}
    - {name: B, D_cm2_s: 7.0e-06, c_mM: 0.0}
    transfers:
    - {ox: A, red: B, E0: -0.8, n: 1, k0_cm_s: .inf, alpha: 0.5}
  surface:
    couples:
    - {E0: 0.15, n: 1, ks_s: .inf, alpha: 0.5}
    Gamma_mol_cm2: 5.0e-11
    square: {pH: 7.0, pKa_ox: 5.0, pKa_red: 9.0}
  exchanges:
  - {state: 4, species: A, k_ads_M_s: 0.0, k_des_s: 0.05}
```

### Marcus–Hush–Chidsey kinetics

A value in a couple's **λ (eV)** column makes that couple Marcus–Hush–Chidsey (Weber &
Creager, 1994): k_s is the rate at E⁰′, and the rate levels off beyond an overpotential of
about λ; α is not used. It needs a one-electron couple and a finite k_s (`couple 1: Marcus
kinetics needs a finite ks`, `… is defined for n = 1 only`), and it is not combined with
Frumkin interactions (`Marcus kinetics is not combined with Frumkin interactions`) or the
square (`Marcus kinetics is not built for the square scheme`). On a finite film in a mixed
model it is refused (`a finite film in a mixed model takes Butler–Volmer couples`), though
a surface film alone takes it. An empty λ column is Butler–Volmer; a session or file
saved without the column reads as Butler–Volmer.

## 13.2 Uptake, release and dissolution under each law

The exchange laws are the same under every layer law ([3.4](03_simulate.md#what-it-is-for)):

```text
exchange     dΓ_j/dt = k_ads·c(0)·(Γ_max − ΣΓ) − k_des·Γ_j
dissolution  dΓ_j/dt = −k_dis·(S₀ − c(0))      (switched off over the last 1e-6 of the solid)
```

The first is Wopschall & Shain's adsorption coupling (1967, eq. 7) with finite rates, the
second a Noyes–Whitney-type rate set by the undersaturation at the electrode (Noyes &
Whitney, 1897). c(0) is the dissolved species' concentration at the electrode. An exchange
carries no charge.

| | Langmuir | Frumkin | Dispersion | Square (kinetic) | Square (reversible) | Finite film |
|---|---|---|---|---|---|---|
| Release (k_ads = 0) | yes | yes; weakens g_eff | yes, every site group | yes, its state | yes, × the form's share φ | yes, through the outer face |
| Uptake (k_ads > 0, needs Γ_max) | yes | yes, while νGθ_T·Γ_max/Γ_T stays within the limits | yes | yes | yes, the whole flux into the pool | refused |
| Dissolution | yes | yes | yes, each group by its share | yes | yes, gated on the form's amount | yes, at the face fraction |
| Reprecipitation (Γ_max off) | yes | refused (no site capacity) | yes | yes | yes | refused |

Site blocking (Γ_max) is the same switch in every law: on, uptake needs the free sites
Γ_max − ΣΓ; off (Henry), only release and dissolution are allowed. A layer's Γ_T must not
exceed Γ_max.

## 13.3 Geometry

The mixed form's sidebar has the **Electrode** group of the solution models: **Geometry**
*planar* (an area, or a disc given by its radius), *sphere*, *hemisphere* or *cylinder*,
with **Radius (µm)** and, for a cylinder, **Length (mm)**. A fit.yaml's `electrode:`
(`geometry`, `radius_um`, `length_mm`) is read into it when the file is loaded, in the
mixed form or as a session.

The solution side diffuses on the electrode's geometry (semi-infinite, one-dimensional:
planar, spherical or cylindrical), and the layer sits at the electrode surface. Every
amount on the surface (Γ_T, Γ_max) is **per unit electrode area A₀**:

| Geometry | A₀ |
|---|---|
| planar | the area you give (or πr² of the disc) |
| sphere | 4πr₀² |
| hemisphere | 2πr₀² (the sphere's flux density on half its area) |
| cylinder | 2πr₀L (its ends are neglected: L ≫ r₀) |

So the layer's charge is n·F·A₀·Γ_T on every shape (F·A₀·Γ_T for a one-electron
couple), and only the solution feels the curvature: a species released from the layer of a 10 µm sphere leaves the electrode in
about r₀²/D (0.15 s for D = 6.6 × 10⁻⁶ cm²/s), and little of it returns
([13.6](#136-examples)). A finite film on a curved electrode is taken as planar at each
point of the surface, which assumes its thickness d ≪ r₀; only τ = d²/D_ct is known, so
this is not checked ([12.1](12_known_limitations.md#121-refused-combinations)).

Every technique the mixed sidebar offers runs on every geometry: CV, LSV, a staircase, CA
and chronocoulometry, except that a film runs CV and LSV only, and off a ramp two layer
classes are refused as on the surface model alone (a reversible couple behind R_u; behind
R_u with C_dl = 0, a feedback K past 10⁴; [13.4](#134-what-is-refused)). A mixed model is
fitted to CV, LSV, a staircase and a pulse technique; a CA fit is refused on every path:
Fit data, a fit.yaml and the library's `fit.fit_sweeps`
([12.1](12_known_limitations.md#121-refused-combinations)).

A mixed fit.yaml on a 10 µm sphere (the example's model, the sections the app does not
need cut):

```yaml
# manual: fit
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
  - {state: 1, species: Medp, k_ads_M_s: 0.0, k_des_s: 0.5}
electrode: {geometry: sphere, radius_um: 10.0}
waveform: {technique: CV}
numerics: {engine: native}
fit: [ads.S.Gamma, ads.ET1.E0, ads.ET1.ks, X1.k_des]
```

## 13.4 What is refused

Each of these stops the form with `Mixed model not supported: <reason>`, and a file or
fit.yaml when it is read, with the reason quoted here.

- **Repulsive Frumkin interactions** (νGθ_T < 0): `repulsive Frumkin interactions (νGθ_T =
  … < 0) in a mixed model: the layer alone runs them on a separate path, which mixed models do
  not have; not yet planned`. The surface model alone takes them.
- **Uptake that takes the interaction past its limits**: with Γ_max > Γ_T the largest
  interaction is νGθ_T·Γ_max/Γ_T, and it must stay at or below 10 (1.99 with a reversible
  couple): `uptake onto Gamma_max = …·Gamma takes νGθ_T to … > 10.0: beyond the accepted
  phase range`, or `… > 1.99 with a reversible couple: a phase transition needs finite
  kinetics (give k_s), or a smaller Gamma_max`.
- **Frumkin interactions with reprecipitation onto a Henry layer** (no Γ_max): `Frumkin
  interactions with reprecipitation onto a Henry layer (no Gamma_max): Γ can grow past any
  site capacity, and the Frumkin isotherm is a monolayer model on a fixed site density
  (Laviron 1974); …`. The isotherm is a monolayer lattice model on a fixed site density
  (Laviron, 1974, eqs. 1–2; Bard et al., 2022, eq. 14.5.11, p. 632); neither source
  extends it past the site capacity.
- **The surface model's own combinations**: interactions on a chain, interactions with
  dispersion, Marcus with Frumkin or the square, a square that is not one one-electron
  couple, a film with interactions, dispersion or a square.
- **On a finite film**: Marcus couples, uptake, Γ_max and reprecipitation
  ([3.4](03_simulate.md#current-limits)), and two diffusion coefficients: `a film in a
  mixed model takes one D_ct: tau_ratio must be 1` (the surface film alone takes
  tau_ratio ≠ 1).
- **Off a ramp** (a staircase, CA or chronocoulometry; the message starts with the
  technique, `Staircase CV of this mixed model: …`), as on the surface model alone
  (`surface.programme_refusal`; none of these is planned yet):
  - a reversible couple (k_s = ∞, or an infinite rate in the square) behind R_u: `a
    Nernstian (reversible) step behind R_u: the core runs it as Butler–Volmer at k_s =
    1e6 s⁻¹, ~1e-4 of i_p off; not yet planned: simulate or fit it as a CV/LSV,
    give a finite k_s, or set R_u = 0`;
  - behind R_u with C_dl = 0 (and no CPE), a feedback K = R_u·k_s·C_ads above 10⁴, with
    k_s the fastest rate, C_ads taken at the larger of Γ_T and Γ_max and at A₀: `behind
    R_u with C_dl = 0 at K = R_u·k_s·C_ads = … > 10000: past the measured range of the
    core on a programme (K ≤ 1e4); not yet planned: simulate or fit it
    as a CV/LSV, or give C_dl > 0`. K depends on the area, R_u, k_s and Γ, and the refusal
    on C_dl as well, so it is judged when a run starts, and in a fit on each trial.
  - a finite film runs ramps only (above).

The examples below are each refused when read. A repulsive layer:

```yaml
# manual: mixed error: repulsive Frumkin interactions (νGθ_T = -0.4 < 0) in a mixed model
schema: 2
mixed:
  solution:
    name: adsorbing A
    species:
    - {name: A, D_cm2_s: 7.0e-06, c_mM: 0.05}
    - {name: B, D_cm2_s: 7.0e-06, c_mM: 0.0}
    transfers:
    - {ox: A, red: B, E0: -0.8, n: 1, k0_cm_s: .inf, alpha: 0.5}
  surface:
    couples:
    - {E0: 0.15, n: 1, ks_s: 50.0, alpha: 0.5}
    Gamma_mol_cm2: 5.0e-11
    gamma: 0.4
  exchanges:
  - {state: 0, species: A, k_ads_M_s: 1.0e+03, k_des_s: 5.0e-03}
  Gamma_max_mol_cm2: 1.0e-10
```

An attractive layer (νGθ_T = 6, finite k_s) whose uptake onto Γ_max = 2·Γ_T would double
it:

```yaml
# manual: mixed error: uptake onto Gamma_max = 2·Gamma takes νGθ_T to 12 > 10.0
schema: 2
mixed:
  solution:
    name: adsorbing A
    species:
    - {name: A, D_cm2_s: 7.0e-06, c_mM: 0.05}
    - {name: B, D_cm2_s: 7.0e-06, c_mM: 0.0}
    transfers:
    - {ox: A, red: B, E0: -0.8, n: 1, k0_cm_s: .inf, alpha: 0.5}
  surface:
    couples:
    - {E0: 0.15, n: 1, ks_s: 50.0, alpha: 0.5}
    Gamma_mol_cm2: 5.0e-11
    beta: 3.0
    lam: 3.0
  exchanges:
  - {state: 0, species: A, k_ads_M_s: 1.0e+03, k_des_s: 5.0e-03}
  Gamma_max_mol_cm2: 1.0e-10
```

The same with a reversible couple at νGθ_T = 1.2 (2.4 at Γ_max):

```yaml
# manual: mixed error: takes νGθ_T to 2.4 > 1.99 with a reversible couple
schema: 2
mixed:
  solution:
    name: adsorbing A
    species:
    - {name: A, D_cm2_s: 7.0e-06, c_mM: 0.05}
    - {name: B, D_cm2_s: 7.0e-06, c_mM: 0.0}
    transfers:
    - {ox: A, red: B, E0: -0.8, n: 1, k0_cm_s: .inf, alpha: 0.5}
  surface:
    couples:
    - {E0: 0.15, n: 1, ks_s: .inf, alpha: 0.5}
    Gamma_mol_cm2: 5.0e-11
    beta: 0.6
    lam: 0.6
  exchanges:
  - {state: 0, species: A, k_ads_M_s: 1.0e+03, k_des_s: 5.0e-03}
  Gamma_max_mol_cm2: 1.0e-10
```

An interacting layer with reprecipitation and no site blocking:

```yaml
# manual: mixed error: Frumkin interactions with reprecipitation onto a Henry layer
schema: 2
mixed:
  solution:
    name: adsorbing A
    species:
    - {name: A, D_cm2_s: 7.0e-06, c_mM: 0.05}
    - {name: B, D_cm2_s: 7.0e-06, c_mM: 0.0}
    transfers:
    - {ox: A, red: B, E0: -0.8, n: 1, k0_cm_s: .inf, alpha: 0.5}
  surface:
    couples:
    - {E0: 0.15, n: 1, ks_s: 50.0, alpha: 0.5}
    Gamma_mol_cm2: 5.0e-11
    beta: 0.4
    lam: 0.4
  exchanges:
  - {state: 0, species: A, kind: solubility, k_dis_cm_s: 1.0e-02, S0_mM: 5.0e-03,
     reprecipitate: true}
```

Marcus kinetics on a film:

```yaml
# manual: mixed error: a finite film in a mixed model takes Butler–Volmer couples
schema: 2
mixed:
  solution:
    name: adsorbing A
    species:
    - {name: A, D_cm2_s: 7.0e-06, c_mM: 0.0}
    - {name: B, D_cm2_s: 7.0e-06, c_mM: 0.0}
    transfers:
    - {ox: A, red: B, E0: -0.8, n: 1, k0_cm_s: .inf, alpha: 0.5}
  surface:
    couples:
    - {E0: 0.15, n: 1, ks_s: 50.0, alpha: 0.5, lambda_eV: 0.8}
    Gamma_mol_cm2: 5.0e-11
    tau_film_s: 1.0
  exchanges:
  - {state: 1, species: A, k_ads_M_s: 0.0, k_des_s: 0.05}
```

The other limits that cut across tabs (no Series tab for mixed models, a film's
programmes, a CA fit, the command line's pH, fast couples on the absolute form) are in
[chapter 12](12_known_limitations.md).

## 13.5 Accuracy against the reference solutions

Every law was checked in a mixed model against independent references: the layer alone
(`surface.simulate`) where no exchange acts, and, with exchanges, a separate reference
solver written for the tests that shares no code with echem-lab (integral equations for
the solution, Nicholson (1965) for the plane and the shapes' own kernels otherwise, and ODEs
for the layer, each law written out from its source). Errors are relative to the largest
current (i_p); "strict" is the strict Numerics preset.

| Case | Reference | Measured |
|---|---|---|
| Each law, no exchange, R_u 0 (Frumkin νGθ_T = 1, phase law νGθ_T = 4, dispersion, Marcus, kinetic square, reversible square) | layer alone | 2.6e-8, 3.6e-9, 2.1e-9, 5.2e-8, 9.0e-8; reversible square 6.8e-5 |
| The same behind R_u = 200 Ω, C_dl 1 µF | layer alone behind R_u | 1e-9 to 1.6e-7; reversible square 1.1e-7 |
| Uptake and release at rest, R_u 0 and 5e4 Ω, each law | reference solver | strict 1.0e-6 to 1.5e-6; Normal 1.6e-5 to 2.2e-5 |
| The Frumkin case of the row above on a 10 µm sphere, and on a 10 µm × 1 mm cylinder | reference solver with the shape's kernel | sphere 5.9e-7 (R_u 0), 7.9e-7 (behind R_u); cylinder 3.3e-6, 3.9e-6 |
| Phase law with a draining release, two cycles at 10 mV/s, νGθ_T = 3 and 4 | reference solver, extrapolated from two grids | 2.9e-7, 3.2e-7 |
| A kinetic Langmuir couple releasing into an electroactive species, CA on plane, sphere, hemisphere and cylinder | Laplace-domain closed form | 4e-8 (strict) to 1.5e-6 (Normal) |

Two cases are weaker. The **reversible square** (and any couple with k_s above ~1e4 s⁻¹)
runs on the mixed layer's absolute form, which is 6.8e-5 of i_p off the layer alone at
R_u 0 on a CV at 0.1 V/s ([12.2](12_known_limitations.md#122-accuracy)). The **phase law
at νGθ_T = 7** with a release was checked only against itself with its step limits halved
(4.6e-9): the reference solver did not converge on affordable grids there. Normal is
limited by the solution's grid (≈2e-5); use strict to compare runs at better than 1e-4.

## 13.5a How a mixed model is saved

**What it is.** Since echem-lab 2.0 **Save mixed model (.yaml)**, **Export config
(fit.yaml)** and **Save session** write a mixed model as one reaction network (`network:`,
[4.5](04_mechanism_files.md#45-loading-saving-and-sharing)): the solution mechanism, the
layer or film ([10.3](10_surface_models.md#how-a-surface-model-is-saved-the-reaction-network))
and the exchanges between them, in one file whose parameter names are the mixed model's
fit keys. The mixed form's **Load a mixed model** and *Load a session* read it; the model,
and so the simulation, are the same as from the legacy `mixed:` file.

**What it holds.** The solution's reactions keep their mechanism form with labels and
names prefixed `sol.` (`sol.ET1`, `sol.ET1.E0`), the surface's are prefixed `ads.` (also
for a film), and each exchange is a reaction `X1`, `X2`… between a surface state and a
dissolved species:

- `langmuir`, written dissolved species = surface state, with `k_ads` (M⁻¹ s⁻¹, 0 for
  pure release) and `k_des` (s⁻¹); Γ_max, when uptake needs it, is `Gamma_max: S.Gamma_max`
  under the surface phase;
- `dissolution`, written surface state = dissolved species, with `k_dis` (cm/s) and `S0`
  (mM), or `Ksp` (M^(1+ν)) and `counter` (mM) for a salt, whose `nu` (when not 1) and
  `reprecipitate: true` sit on the reaction.

The cell's R_u is `Ru_ohm`. A finite film losing its reduced state by dissolution (the
case of `examples/synthetic_film_dissolution_series/`, smaller):

```yaml
# manual: mixed
schema: 2
network:
  rate_convention: IUPAC
  name: released P
  pH: null
  pH_ref: 0.0
  species:
  - {name: P, phase: sol, D_cm2_s: 1.0e-05, amount: 0.0}
  - {name: Q, phase: sol, D_cm2_s: 1.0e-05, amount: 0.0}
  - {name: S0, phase: film}
  - {name: S1, phase: film}
  phases:
    film: {Gamma: ads.S.Gamma, tau: ads.S.tau_film}
  reactions:
  - {label: sol.ET1, lhs: {P: 1}, rhs: {Q: 1}, electrons: 1, protons: 0, law: bv,
     params: {E0: sol.ET1.E0}}
  - {label: ads.ET1, lhs: {S1: 1}, rhs: {S0: 1}, electrons: 1, protons: 0, law: bv,
     params: {E0: ads.ET1.E0}}
  - {label: X1, lhs: {S0: 1}, rhs: {P: 1}, electrons: 0, protons: 0, law: dissolution,
     params: {k_dis: X1.k_dis, S0: X1.S0}}
  values: {sol.ET1.E0: -0.8, ads.ET1.E0: 0.2, ads.S.Gamma: 3.0e-09, ads.S.tau_film: 0.5,
           X1.k_dis: 0.001, X1.S0: 0.005}
```

**How old files are read.** Every `mixed:` file and fit.yaml (1.x, and early 2.0 versions,
including the four example series' previous fit.yaml, kept in
`tests/fixtures/v2_0/legacy_examples/`) loads as before, to the same model.

**When it stays `mixed:`.** When the network would not read back to exactly the same
model the legacy file is written, and loads the same: notes on the mixed model or on its
surface side (the network has a place for the solution's notes only), the two sides on
different reference electrodes, a surface state named like a dissolved species (the names
share one list), a solution pH beside a square (a network has one pH), or a Nernstian
couple with an α typed. **Limits:** a hand-edited network loads only when it is exactly
what the model writes; anything else is refused with the reason.

## 13.6 Examples

Two example folders cover the cases this chapter adds. Each holds the CHI-like text files
its script writes, a fit.yaml whose start values are 20–40 % off, and a README with the
true values, what to look at and what the fit returned. Both are synthetic: values chosen
to exercise the model, not measured.

- **`examples/synthetic_frumkin_uptake_series/`** (script
  `examples/make_synthetic_frumkin_uptake.py`): a Frumkin layer (β = λ = 0.4, νGθ_T = 0.8,
  k_s 50 s⁻¹) on a 3 mm disc, half full at the start, whose reduced state takes up a
  dissolved species (0.05 mM, k_ads 1e3 M⁻¹ s⁻¹, k_des 5e-3 s⁻¹) onto Γ_max = 2·Γ_T. Three
  CVs of three cycles each at 20, 50 and 100 mV/s: the peaks grow from cycle to cycle as the
  layer fills, and narrow as they grow, since g_eff rises with the amount (to 1.6 at
  Γ_max).
- **`examples/synthetic_med_sphere_release_series/`** (script
  `examples/make_synthetic_med_sphere_release.py`): a Med-like layer (E⁰′ 0.17 V, k_s
  5 s⁻¹) on a 10 µm sphere that releases Med•+ (k_des 0.5 s⁻¹) into a solution where Med•+
  can be oxidised to Med²⁺ or reduced back to Med. Three CVs at 50, 200 and 1000 mV/s. The
  README compares each with the same layer on a plane of the same area: the layer loses the
  same amount on both, but on the sphere the released ions diffuse away and the return
  peak almost vanishes at slow scans.

Load a fit.yaml in the app as a session (sidebar → Session → Load) to open the model in
the mixed form with its law, its geometry and its exchanges; Simulate then draws it.
`examples/synthetic_film_dissolution_series/` (a finite film losing material) is the
film's example ([3.4](03_simulate.md#a-finite-film-that-loses-material)).

## References

Bard, A. J.; Faulkner, L. R.; White, H. S. (2022). *Electrochemical Methods: Fundamentals and Applications*, 3rd ed. Wiley. ISBN 9781119334064

Clark, R. A.; Bowden, E. F. (1997). Voltammetric peak broadening for cytochrome c/alkanethiolate monolayer structures: dispersion of formal potentials. *Langmuir* 13, 559–565. [doi:10.1021/la960650+](https://doi.org/10.1021/la960650+)

Laviron, E. (1974). Surface linear potential sweep voltammetry. Equation of the peaks for a reversible reaction when interactions between the adsorbed molecules are taken into account. *J. Electroanal. Chem.* 52, 395–402. [doi:10.1016/S0022-0728(74)80449-3](https://doi.org/10.1016/S0022-0728%2874%2980449-3)

Laviron, E. (1979). General expression of the linear potential sweep voltammogram in the case of diffusionless electrochemical systems. *J. Electroanal. Chem.* 101, 19–28. [doi:10.1016/S0022-0728(79)80075-3](https://doi.org/10.1016/S0022-0728%2879%2980075-3)

Laviron, E. (1980). Theoretical study of a 1e, 1H⁺ surface electrochemical reaction (four-member square scheme) when the protonation reactions are at equilibrium. *J. Electroanal. Chem.* 109, 57–67. [doi:10.1016/S0022-0728(80)80106-9](https://doi.org/10.1016/S0022-0728%2880%2980106-9)

Laviron, E.; Roullier, L. (1980). General expression of the linear potential sweep voltammogram for a surface redox reaction with interactions between the adsorbed molecules. Applications to modified electrodes. *J. Electroanal. Chem.* 115, 65–74. [doi:10.1016/S0022-0728(80)80496-7](https://doi.org/10.1016/S0022-0728%2880%2980496-7)

Nicholson, R. S. (1965). Theory and application of cyclic voltammetry for measurement of electrode reaction kinetics. *Anal. Chem.* 37, 1351–1355. [doi:10.1021/ac60230a016](https://doi.org/10.1021/ac60230a016)

Noyes, A. A.; Whitney, W. R. (1897). The rate of solution of solid substances in their own solutions. *J. Am. Chem. Soc.* 19, 930–934. [doi:10.1021/ja02086a003](https://doi.org/10.1021/ja02086a003)

Scholz, F.; Schröder, U.; Gulaboski, R. (2005). *Electrochemistry of Immobilized Particles and Droplets*, §5.11.6 "Redox Mixed Phases and Miscibility Gaps", pp. 171–178. Springer. [doi:10.1007/b137048](https://doi.org/10.1007/b137048)

Weber, K.; Creager, S. E. (1994). Voltammetry of redox-active groups irreversibly adsorbed onto electrodes. Treatment using the Marcus relation between rate and overpotential. *Anal. Chem.* 66, 3164–3172. [doi:10.1021/ac00091a027](https://doi.org/10.1021/ac00091a027)

Wopschall, R. H.; Shain, I. (1967). Effects of adsorption of electroactive species in stationary electrode polarography. *Anal. Chem.* 39, 1514–1527. [doi:10.1021/ac50156a018](https://doi.org/10.1021/ac50156a018)
