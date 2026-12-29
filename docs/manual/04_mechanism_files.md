# 4. Mechanism files

A mechanism file is a short text file that describes a reaction scheme: which species
there are, which electron transfers link them at the electrode, and which chemical steps
link them in solution. The app's **mechanism builder** reads it, shows it as three
tables, draws the scheme, and tells you what is still missing. You can also build the
mechanism in the tables and save it as a file.

This chapter first builds an ECE mechanism from an empty file, one part at a time
([4.1](#41-tutorial-an-ece-mechanism-step-by-step)). Then it lists every field
([4.2](#42-field-reference)), the messages the app shows when something is missing or
wrong ([4.3](#43-what-the-app-reports)), five worked examples
([4.4](#44-worked-examples)), how to load, save and share a file
([4.5](#45-loading-saving-and-sharing)), and how to write the mechanism as text instead
of tables ([4.6](#46-the-mechanism-as-text)).

Where to find the builder: set **Model** (under the page title) to *Solution*, the
default, and **Mechanism** (first in the sidebar) to one of the schemes
(ECE, EE, Square scheme) or to *Custom (builder)*. The builder opens above
the tabs. (E, EC and EC′ use the quick form in the sidebar instead, without a builder.) The *Mixed surface–solution* model has a second copy
of the builder for its solution side.

> **Values in this chapter.** The tutorial's final step and the square-scheme arithmetic
> use round numbers chosen to show how the file works. They are not literature values.
> The worked examples carry structure only: every constant is `.nan`, to be filled in
> from your own sources (the "Open square" refusal in 4.4.2 is the exception: it carries
> values to show the cycle check). The app's templates carry values instead: illustrative
> ones (a small molecule in water, not a compound's) for the generic schemes, and the values of
> its literature case for the dopamine template. They run as loaded.

## 4.1 Tutorial: an ECE mechanism, step by step

The scheme is a reduction ECE:

```text
A + e⁻ ⇌ B        (electron transfer 1, at the electrode)
B → C             (first-order chemical step, in solution)
C + e⁻ ⇌ D        (electron transfer 2, at the electrode)
```

Only A is present at the start. Write each step below in a text editor, save it as
`my_ece.yaml`, and load it in the builder with **…or load a mechanism (.yaml, also a
fit.yaml exported in builder mode)**. A file loaded under a template entry switches the
Mechanism selector to *Custom (builder)*: the template keeps its own tables.

The first line of every block in this manual (`# manual: ...`) is a comment for the
manual's own test (see the [index](index.md#for-contributors)). The app ignores it; keep
it or delete it. The app's Manual tab hides these lines, so a block copied from
there starts with its first line of YAML.

### Step 1: name and species

```yaml
# manual: mechanism error: at least one electron transfer is needed; fill in: D.A, D.B, D.C, D.D
schema: 2
mechanism:
  name: My ECE
  species:
  - name: A
    D_cm2_s: .nan
    c_mM: 1.0
  - name: B
    D_cm2_s: .nan
    c_mM: 0.0
  - name: C
    D_cm2_s: .nan
    c_mM: 0.0
  - name: D
    D_cm2_s: .nan
    c_mM: 0.0
```

- `schema: 2` is the version of the file format (echem-lab 2.0). Files saved by
  echem-lab 1.x say `schema: 1` and still load; a file saved by 2.0 may not open in 1.x.
- `name` is required. It is shown in the summary line ("My ECE (builder, incomplete)")
  and gives the saved file its name. The builder has no field to change it: edit it in
  the file.
- Each species has a name, a diffusion coefficient `D_cm2_s` in cm²/s and a bulk
  concentration `c_mM` in mM. `.nan` means "not filled in yet". A concentration of 0
  means the species is not there at the start.

**What the app shows.** The Species table with four rows (D shown as "—"), empty
transfer and chemistry tables, and a warning:

> **Still to fill in**
> - *Species*: D of species A (cm²/s) · required; D of species B (cm²/s) · required; …
>
> **To fix**
> - at least one electron transfer is needed

### Step 2: the electron transfers

Add a `transfers` list under the species (same indentation as `species:`):

```yaml
# manual: mechanism error: fill in: D.A, D.B, D.C, D.D, ET1.E0, ET2.E0
schema: 2
mechanism:
  name: My ECE
  species:
  - name: A
    D_cm2_s: .nan
    c_mM: 1.0
  - name: B
    D_cm2_s: .nan
    c_mM: 0.0
  - name: C
    D_cm2_s: .nan
    c_mM: 0.0
  - name: D
    D_cm2_s: .nan
    c_mM: 0.0
  transfers:
  - ox: A
    red: B
    E0: .nan
    n: 1
    k0_cm_s: null
  - ox: C
    red: D
    E0: .nan
    n: 1
    k0_cm_s: null
```

Each transfer is written as a reduction, `ox + n e⁻ ⇌ red`, whatever the direction of
the sweep. `k0_cm_s: null` makes it Nernstian (reversible); a number would make it
Butler–Volmer (step 4). Transfers are numbered in the order written: ET1, ET2.

**What the app shows.** The Electron transfers table with two rows, kinetics
*Nernstian*, and under the tables one line per transfer:

```text
ET1: A + 1 e⁻ ⇌ B   (E⁰ = ? V, Nernstian)
ET2: C + 1 e⁻ ⇌ D   (E⁰ = ? V, Nernstian)
```

The warning now lists only values to fill in (the four D values, and *Electron
transfers*: ET1 · E⁰ (V) · required; ET2 · E⁰ (V) · required). Just above the warning, a
grey caption says which cells each transfer does not use ("Not used: ET1 · Nernstian: k⁰
(cm/s), α = 0.5, λ (eV) not used; …"; the α of 0.5 is the default the file carries).
Nothing is structurally wrong any more.

### Step 3: the chemical step

Add a `chemistry` list:

```yaml
# manual: mechanism error: fill in: D.A, D.B, D.C, D.D, ET1.E0, ET2.E0, C1.k
schema: 2
mechanism:
  name: My ECE
  species:
  - name: A
    D_cm2_s: .nan
    c_mM: 1.0
  - name: B
    D_cm2_s: .nan
    c_mM: 0.0
  - name: C
    D_cm2_s: .nan
    c_mM: 0.0
  - name: D
    D_cm2_s: .nan
    c_mM: 0.0
  transfers:
  - ox: A
    red: B
    E0: .nan
    n: 1
    k0_cm_s: null
  - ox: C
    red: D
    E0: .nan
    n: 1
    k0_cm_s: null
  chemistry:
  - kind: first_order
    reactants: [B]
    products: [C]
    k: .nan
```

`reactants` and `products` are lists, even with one name: write `[B]`, not `B`. The
units of `k` follow the kind: s⁻¹ for a first-order step.

**What the app shows.** A third line, `C1: B → C   (k = ? s⁻¹)`, the chemistry table
with one row, a small units table (step C1, kind first_order, k in s⁻¹, k_b not used), and
*Chemical steps*: C1 · k (s⁻¹) · required in the warning. The scheme diagram above the
tables now shows the whole ECE.

### Step 4: the values

Fill in every `.nan`. Here the first transfer is made Butler–Volmer, to show its two
extra fields:

```yaml
# manual: mechanism
schema: 2
mechanism:
  name: My ECE
  species:
  - name: A
    D_cm2_s: 1.0e-05
    c_mM: 1.0
  - name: B
    D_cm2_s: 1.0e-05
    c_mM: 0.0
  - name: C
    D_cm2_s: 1.0e-05
    c_mM: 0.0
  - name: D
    D_cm2_s: 1.0e-05
    c_mM: 0.0
  transfers:
  - ox: A
    red: B
    E0: -0.4
    n: 1
    k0_cm_s: 0.01
    alpha: 0.5
  - ox: C
    red: D
    E0: -0.1
    n: 1
    k0_cm_s: null
  chemistry:
  - kind: first_order
    reactants: [B]
    products: [C]
    k: 1.0
  notes: Illustrative values only.
```

**What the app shows.** "Mechanism complete." in green, the lines

```text
ET1: A + 1 e⁻ ⇌ B   (E⁰ = -0.400 V, k⁰ = 0.01 cm/s, Butler–Volmer α = 0.5)
ET2: C + 1 e⁻ ⇌ D   (E⁰ = -0.100 V, Nernstian)
C1: B → C   (k = 1 s⁻¹)
```

and the notes as a caption at the top of the builder. The Simulate, Series and Fit data
tabs open. E⁰(C/D) is above E⁰(A/B): C is easier to reduce than A, so wherever B turns
into C during the first wave, C is reduced too. That is the classic ECE case, in which the
second electron adds to the first wave when the chemical step is fast on the time scale
of the sweep.

> **Write numbers with a dot and a signed exponent: `1.0e-05`, `1.0e+10`.** The YAML
> reader takes `1e-5` and `1.0e10` as text, not as numbers, and the app does not always
> say so when the file loads. The app writes numbers this way when it saves a file.

The order of the fields inside each block does not matter; the app writes them in the
order of [4.2](#42-field-reference).

## 4.2 Field reference

This is every field of a `schema: 2` mechanism file (the fields are those of `schema: 1`), as the app writes it with **Save
mechanism (.yaml)**. A field you leave out takes its default. Inside `mechanism:`, a
field the app does not know is refused when the file loads (see
[4.3](#43-what-the-app-reports)), so a misspelt field there never passes silently. The
mechanism loader ignores keys outside `mechanism:` other than `schema`.

### `.nan` and `null`

They mean different things:

- **`.nan`**: a number not filled in yet. In a field the transfer or step uses, the
  builder lists it under *Still to fill in*, and nothing runs until it has a value. In a
  field it does not use (the `alpha` of a Nernstian transfer, the `kb` of a non-reversible
  step), it is ignored. A file that gives only the structure uses it for every constant
  (the worked examples of [4.4](#44-worked-examples)); the app's templates carry values.
- **`null`**: "none" or "not this option". Its meaning depends on the field: a Nernstian
  transfer (`k0_cm_s`), no backward rate (`kb`), no pH gate or a pKa derived from the
  square scheme (`pKa`), no pH (`pH`). Each is listed below.

### Top level

| Field | Meaning |
|---|---|
| `schema` | Format version; the app writes `2`. `1` (echem-lab 1.x) and a file without it load the same fields; a higher number is refused (a newer echem-lab wrote it). |
| `mechanism` | The mechanism itself: every field below. Required: a file without it is refused. |

### `mechanism`

| Field | Unit | Default | Meaning |
|---|---|---|---|
| `name` | — | required | Shown in the summary line; the saved file is named after its first word. |
| `species` | — | `[]` | List of species (below). |
| `transfers` | — | `[]` | List of electron transfers (below), numbered ET1, ET2… in order. At least one is needed. |
| `chemistry` | — | `[]` | List of chemical steps (below), numbered C1, C2… in order. |
| `pH` | — | `null` | Solution pH. Needed when any step depends on pH (a transfer with `protons` > 0, a step with a `pKa`, any `protonation` step); otherwise kept but unused. `null`: no pH. |
| `pH_ref` | — | `0.0` | The pH at which the `E0` of proton-coupled transfers are given. |
| `notes` | — | `""` | Free text, shown as a caption at the top of the builder. |
| `Ru_ohm` | Ω | `0` | Uncompensated resistance. Written only when it is above 0. See [4.5](#45-loading-saving-and-sharing). |
| `reference` | — | absent | The reference electrode the file's potentials are against, by name (`SHE`, `RHE`, or any label such as `Ag/AgCl (3 M KCl)`). Written only when the working reference is set. Loaded into the builder under a different working reference, the `E0` values are converted when both potentials against SHE are known (RHE at `pH_ref` for a pH-dependent mechanism, else at `pH`), and a note says by how much; otherwise they load as written, with a warning. Absent: taken as the working reference, nothing converted. See [2.4](02_conventions.md#24-reference-electrode). |

A file's `pH` must lie between −20 and 40. The builder's own *pH* and *Reference pH of
E⁰* fields go from 0 to 14: keep files meant for the builder inside that range. **Known
gap:** the builder loads `pH: 0.0` as pH 7; set the pH field back to 0 after loading.

### `species`

| Field | Unit | Default | Meaning |
|---|---|---|---|
| `name` | — | required | Unique. Used by the transfers and steps. |
| `D_cm2_s` | cm²/s | `.nan` | Diffusion coefficient. Required. |
| `c_mM` | mM | `0.0` | Bulk concentration at the start; ≥ 0, and at least one species above 0. For forms joined by `protonation` steps, the family's `c_mM` values are added up and the sum is split between the forms at the run's pH (see [4.4.2](#442-square-scheme-1e1h)). |

### `transfers`

Each is `ox + n e⁻ (+ protons H⁺) ⇌ red` at the electrode.

| Field | Unit | Default | Meaning |
|---|---|---|---|
| `ox`, `red` | — | required | Names of two different species. |
| `E0` | V | `.nan` | Standard potential vs the file's `reference` (else your working reference). With `protons` > 0, its value at `pH_ref`; against RHE, the value against RHE at `pH_ref` for every transfer of a pH-dependent mechanism. |
| `n` | — | `1` | Electrons transferred, ≥ 1. |
| `k0_cm_s` | cm/s | `null` | `null`: Nernstian (reversible). A number: Butler–Volmer, or Marcus–Hush–Chidsey with `lambda_eV`. `.nan`: kinetic, value to fill in. |
| `alpha` | — | `0.5` | Transfer coefficient. Enters the Butler–Volmer rate only, but must lie between 0 and 1 (exclusive) for Marcus transfers too; ignored for Nernstian ones. The app writes it for every transfer. |
| `protons` | — | `0` | H⁺ taken up with the electrons. With `protons` = m > 0, E⁰′(pH) = E0 − 59.16 mV·(m/n)·(pH − pH_ref). In the builder this is the **H⁺** column; an empty cell is read as 0 (see below). |
| `pKa_ox` | — | absent | Lower end of the range where the `protons` slope holds (the builder's **pKa Ox**; below). A warning only, never in the calculation. Written only when set. |
| `pKa_red` | — | absent | Upper end of that range (**pKa Red**). Written only when set. |
| `lambda_eV` | eV | absent | Reorganisation energy. Present: Marcus–Hush–Chidsey kinetics, which needs a number in `k0_cm_s` and `n` = 1. Written only for Marcus transfers. With `k0_cm_s: null`, the builder reads the transfer as Nernstian and drops `lambda_eV`. |

The 59.16 mV is ln10·RT/F at 25 °C; the mechanism's pH layer uses ln10·RT/F at the
model's temperature (`T_K`, [2.2](02_conventions.md#22-temperature)).

**Where the straight line holds.** That slope is a straight line at every pH, but a real
proton-coupled couple has it only between two pKa values: the pKa of the oxidised form
(below it Ox is protonated too) and the pKa of the reduced form (above it Red loses its
proton). Outside them E⁰′ levels off. When you know both pKa, the square scheme
([4.4.2](#442-square-scheme-1e1h)) describes the couple at every pH; the transfer with
`protons` is the shorter description inside the range.

The builder's transfers table has two optional columns for this, **pKa Ox** and
**pKa Red**, after **H⁺**. They declare the range only and never enter the calculation:

- both empty: no check, as before;
- one filled: a one-sided bound (pKa Ox a lower one, pKa Red an upper one);
- both: a range.

When the solution pH, a pH in a pH series (Series tab) or a file's pH in a multi-pH fit lies
outside, the app warns and still runs, for example `ET1: linear pH dependence assumed
outside pKa (pKa Ox 4 – pKa Red 9): pH 10 is above pKa Red`. A fit lists the files each
warning applies to, in the Fit data tab before the fit and in its result. With pKa Ox ≥ pKa
Red the app warns that no pH lies inside the range (`ET1: pKa Ox 9 ≥ pKa Red 4: no pH lies
inside this range; check the two values`), and still runs. Text that is not a number in
either cell is reported like any other cell (`ET1: pKa Red must be a finite number, not
'nine'`). The two columns travel in mechanism files as `pKa_ox` and `pKa_red`, written only
when filled, so a file without them reads as before. An echem-lab older than 1.2 refuses a
file that carries one (`unknown ElectronTransfer keys: ['pKa_ox']`): clear the cells to
share it with one.

**H⁺ empty or 0.** An empty **H⁺** cell is read as 0 protons, as before. In a
pH-dependent mechanism (the builder's *pH-dependent* box ticked) the builder then says
so, `H⁺ empty in ET1 is taken as 0: no pH dependence`, in case you forgot the cell;
type 0 to say it on purpose and the warning goes.

### `chemistry`

| Field | Unit | Default | Meaning |
|---|---|---|---|
| `kind` | — | required | One of the kinds in the table below. |
| `reactants` | — | required | List of species names. |
| `products` | — | `[]` | List of species names. An empty list: an inactive product, not followed. |
| `k` | s⁻¹ or M⁻¹ s⁻¹ | `.nan` | Forward rate constant, ≥ 0; units by kind (below). |
| `kb` | s⁻¹ | `null` | Backward rate constant of a `reversible` step (required there). Other kinds ignore it; the app writes `null`. |
| `pKa` | — | `null` | For a `protonation` step: the pKa of the acid it forms; `null` = derived from the square scheme it closes. For any other step: a pH gate on the rate (with `active_form`); `null` = not gated. |
| `active_form` | — | `base` | `base` or `acid`: the form of the reactant that reacts, when `pKa` gates the step. The app writes it for every step. |
| `fast` | — | absent | `true` on a `reversible` or `protonation` step: treated as an equilibrium (lumped, or held as algebraic rows with `numerics.equilibrium: algebraic`; [3.2](03_simulate.md#fast-equilibria-lumped-or-algebraic-rows)), so its `k` is not fitted. Written only when true. |

The kinds, with the number of reactants and products each takes:

| `kind` | Scheme | Reactants | Products | Units of `k` |
|---|---|---|---|---|
| `first_order` | A → B | 1 | 0 or 1 | s⁻¹ |
| `reversible` | A ⇌ B (`k` forward, `kb` backward) | 1 | 1 | s⁻¹ (both) |
| `second_order` | A + B → C (also C + D, or 2 C as products `[C, C]`) | 2 | 0, 1 or 2 | M⁻¹ s⁻¹ |
| `dimerization` | 2 A → A₂ | 1 | 0 or 1 | M⁻¹ s⁻¹ |
| `disproportionation` | 2 B → A + C | 1 | 2 | M⁻¹ s⁻¹ |
| `protonation` | base + H⁺ ⇌ acid | 1 (the base) | 1 (the acid) | M⁻¹ s⁻¹ (by H⁺) |

A second-order, dimerization or disproportionation step with a `kb` is reversible: `kb` is the reverse rate, in M^(1−p) s⁻¹ with p its number of products (s⁻¹ for
2 A ⇌ A₂, M⁻¹ s⁻¹ for A + C ⇌ 2 B), and it needs products. Rates are IUPAC rates of
reaction, v = k·Π c^ν (2 B → B₂ gives d[B]/dt = −2k[B]²). Without `kb` the step is
one-way, as in 1.x.

How the pH enters, in a buffered solution:

- **pH gate** (`pKa` on a non-protonation step): the step runs at k·f, with
  f = 1/(1 + 10^(pKa − pH)) when `active_form` is `base` and 1 − f when it is `acid`. A
  reversible step's `kb` is scaled by the same f.
- **Protonation step**: at the solution pH it runs as a reversible step with
  k_f = k·10^(−pH) and k_b = k·10^(−pKa), so its equilibrium follows the pH. The bulk
  concentration of each family of acid/base forms is split at equilibrium at that pH,
  keeping the total.

Both are single-pKa approximations that assume a buffer sets the protonation equilibria.
Several pKa values in range, or a slow proton transfer, call for an explicit
square scheme ([4.4.2](#442-square-scheme-1e1h)).

## 4.3 What the app reports

### When the file is refused

If a file cannot be read, the builder shows a red box with the file name and the reason,
and keeps what it held before. The reasons come from the reader:

| Message | Cause |
|---|---|
| `no 'mechanism' in this file (a simple-mode fit.yaml has none)` | No `mechanism:` key: for example a fit.yaml exported from E, EC or EC′, or a surface model. |
| `unknown SpeciesSpec keys: [...]` (also `ElectronTransfer`, `ChemicalStep`, `MechanismSpec`) | A misspelt or unsupported field, in a species, a transfer, a step or the mechanism itself. |
| `Ru_ohm must be a number (Ω), not ...` / `Ru_ohm must be finite and ≥ 0 Ω, not ...` | An unusable `Ru_ohm`. |
| `not a readable YAML file: …` with a line number | The text is not valid YAML: usually indentation, or a tab character. |

A misspelt field, for example `E0_V` instead of `E0`:

```yaml
# manual: mechanism error: unknown ElectronTransfer keys: ['E0_V']
schema: 2
mechanism:
  name: Typo
  species:
  - name: A
    D_cm2_s: 1.0e-05
    c_mM: 1.0
  - name: B
    D_cm2_s: 1.0e-05
  transfers:
  - ox: A
    red: B
    E0_V: 0.1
```

> **Known gap.** The builder's loader does not yet refuse with a readable message a file
> missing the mechanism's `name`, a species' `name`, a transfer's `ox` or `red`, or a
> step's `kind`: always give them. (A step without `reactants` is reported:
> "C1: name the reactant(s) of this first_order step".)

### When the file loads but the mechanism is not complete

A file with missing or inconsistent values still loads: you finish it in the tables.
The builder shows a yellow warning in two parts.

**Still to fill in**, grouped by table, one item per value:

| Item | When |
|---|---|
| `D of species A (cm²/s) · required` | `D_cm2_s` is `.nan` |
| `ET1 · E⁰ (V) · required` | `E0` is `.nan` |
| `ET1 · k⁰ (cm/s) · required for Butler–Volmer` (or `for Marcus–Hush–Chidsey`) | `k0_cm_s` is `.nan` |
| `ET1 · α · required for Butler–Volmer` | Butler–Volmer with `alpha` `.nan` |
| `ET1 · λ (eV) · required for Marcus–Hush–Chidsey` | `lambda_eV` is `.nan` |
| `C1 · k (s⁻¹) · required` (`k_f (s⁻¹)` for a reversible step, `k (M⁻¹ s⁻¹)` for second-order kinds) | `k` is `.nan` |
| `C1 · k_b (s⁻¹) · required` | a `reversible` step without `kb` |
| `C1 · pKa · required` | `pKa` is `.nan` |
| `C2 · pKa · required: no single square to derive it from` | a `protonation` step with `pKa: null` that closes no square with a given partner pKa |

**To fix**, the structural problems, in the app's words. The builder reads the file into
its tables first, so for a few faults it gives its own wording (noted in the table):

| Message | Cause |
|---|---|
| `at least one electron transfer is needed` | no `transfers` |
| `species names must be unique` | two species with one name |
| `ET1: unknown species 'X'` / `C1: unknown species 'X'` | a name not in `species` |
| `ET1: ox and red must differ` | |
| `ET1: n must be a whole number ≥ 1` | `n` below 1 or not whole (the builder's wording) |
| `ET1: alpha must lie in (0, 1)` | a kinetic transfer with α ≤ 0 or ≥ 1 |
| `ET1: Marcus kinetics is defined for n = 1 only`, `ET1: lambda_eV must lie in [...] eV` | Marcus–Hush–Chidsey limits. (`ET1: Marcus kinetics needs a finite k0 (not reversible)` comes from the reader's own check, e.g. `fit_folder.py`; the builder instead reads such a transfer as Nernstian and drops λ.) |
| `C1: choose a kind from [...]` | a `kind` not in the table of [4.2](#chemistry) (the builder's wording; the step is left out of the scheme) |
| `C1 (first_order): needs 1 reactant(s) and 0 or 1 product(s), got 2 and 1` | wrong number of names for the kind |
| `C1: reacting form must be one of ['any', 'base', 'acid', 'cycle']` | an unrecognised `active_form` on a pH-gated step (the builder's wording). `active_form: any` removes the pH gate without a message; `cycle` gets "C1: reacting form 'cycle' applies to protonation steps only" |
| `C1: base and acid must differ` | a protonation step from a form to itself |
| `C1: only reversible and protonation steps can be marked fast (an equilibrium), not '...'` | `fast: true` on another kind |
| `C1: k must be finite and ≥ 0` (also `kb`) | a negative or infinite rate |
| `no species has a bulk concentration` | every `c_mM` is 0 |
| `concentrations cannot be negative` | |
| `this mechanism depends on pH: set a pH` | `pH: null` with a proton-coupled transfer, a pKa gate or a protonation step |
| `pH must lie in [-20, 40]`, `C1: pKa must lie in [-20, 40]` | |
| `ET1/ET2/C1/C2: the thermodynamic cycle does not close (its E⁰, pKa and K values disagree by ... mV per electron); leave one constant empty to derive it` | any thermodynamic cycle with all its constants given and inconsistent: a square scheme, two couples between the same species with different E0, a loop of reversible steps (echem-lab 2.0 checks every cycle, not only the square) |
| `fill in: C2.pKa` (an empty pKa that no cycle fixes) | a protonation outside any cycle; two empty constants in one cycle; a square whose transfer proton counts do not balance around the loop (`protons` on one couple only: not a cycle; with the same `protons` on both couples it is a cycle and the pKa is derived) |
| `C1/C2: these reversible steps form a closed loop of forms that takes up H⁺ at every turn (no equilibrium bulk exists)` | protonation steps that close a loop of acid/base forms |

When you edit the tables, the builder adds its own problems for cells it cannot read: a
number column holding text (`ET1: E⁰ (V) must be a finite number, not 'abc'`), a row with
only one of ox and red (`ET1: name both the oxidised and the reduced species`), an
unchosen kind (`C1: choose a kind from [...]`), and so on.

Two example files and the messages they get. A pH-dependent step with no pH:

```yaml
# manual: mechanism error: this mechanism depends on pH: set a pH
schema: 2
mechanism:
  name: No pH
  species:
  - name: A
    D_cm2_s: 1.0e-05
    c_mM: 1.0
  - name: B
    D_cm2_s: 1.0e-05
  - name: P
    D_cm2_s: 1.0e-05
  transfers:
  - ox: A
    red: B
    E0: 0.1
  chemistry:
  - kind: first_order
    reactants: [B]
    products: [P]
    k: 1.0
    pKa: 8.0
    active_form: base
  pH: null
```

A reversible step whose backward rate is missing, and a negative rate:

```yaml
# manual: mechanism error: C1: k must be finite and ≥ 0; fill in: C1.kb
schema: 2
mechanism:
  name: Bad rates
  species:
  - name: A
    D_cm2_s: 1.0e-05
    c_mM: 1.0
  - name: B
    D_cm2_s: 1.0e-05
  - name: C
    D_cm2_s: 1.0e-05
  transfers:
  - ox: A
    red: B
    E0: 0.1
  chemistry:
  - kind: reversible
    reactants: [B]
    products: [C]
    k: -1.0
```

Just above the warning (or the green "Mechanism complete."), a grey caption explains blank
cells that are *not* missing: "Not used: …" for cells a transfer's kinetics or a step's
kind ignores (and any value typed in them), and "Derived: C2 · pKa · derived from the
square = …" for a pKa that follows from a square scheme.

## 4.4 Worked examples

Each example below is a complete file with every constant left as `.nan`. Apart from
4.4.1 (EC is a quick-form entry, with no template), each is the scheme of the matching
template with its transfers Nernstian (`k0_cm_s: null`) and no values. The app's templates
carry values: the generic ones are quasi-reversible (k⁰ 0.01 cm/s), the Dopamine one
Nernstian, as in its paper. Each file loads in the builder, which lists the values to fill
in.

### 4.4.1 EC

A reversible reduction followed by a first-order decay of the product to an inactive
species:

```yaml
# manual: mechanism error: fill in: D.Ox, D.Red, ET1.E0, C1.k
schema: 2
mechanism:
  name: EC
  species:
  - name: Ox
    D_cm2_s: .nan
    c_mM: 1.0
  - name: Red
    D_cm2_s: .nan
    c_mM: 0.0
  transfers:
  - ox: Ox
    red: Red
    E0: .nan
    n: 1
    k0_cm_s: null
    alpha: 0.5
    protons: 0
  chemistry:
  - kind: first_order
    reactants: [Red]
    products: []
    k: .nan
    kb: null
    pKa: null
    active_form: base
  pH: null
  pH_ref: 0.0
  notes: EC with an inactive product; fill in the constants from your own sources.
```

The *EC* entry of the sidebar's quick form runs the same scheme, with a product species P
that takes the D of Red. Use a file when you need a D for each species, more steps, or a
pH gate. For an oxidation, put the bulk concentration on `Red` and make the chemical step
act on `Ox` (`reactants: [Ox]`).

### 4.4.2 Square scheme (1e⁻/1H⁺)

Two couples, Ox/Red and HOx/HRed, joined by two protonation steps. This is the
*Square scheme (1e⁻/1H⁺)* template's scheme, Nernstian, constants left as `.nan`:

```yaml
# manual: mechanism error: fill in: D.Ox, D.Red, D.HOx, D.HRed, ET1.E0, ET2.E0, C1.k, C1.pKa, C2.k
schema: 2
mechanism:
  name: Square scheme (1e⁻/1H⁺)
  species:
  - name: Ox
    D_cm2_s: .nan
    c_mM: 1.0
  - name: Red
    D_cm2_s: .nan
    c_mM: 0.0
  - name: HOx
    D_cm2_s: .nan
    c_mM: 0.0
  - name: HRed
    D_cm2_s: .nan
    c_mM: 0.0
  transfers:
  - ox: Ox
    red: Red
    E0: .nan
    n: 1
    k0_cm_s: null
    alpha: 0.5
    protons: 0
  - ox: HOx
    red: HRed
    E0: .nan
    n: 1
    k0_cm_s: null
    alpha: 0.5
    protons: 0
  chemistry:
  - kind: protonation
    reactants:
    - Ox
    products:
    - HOx
    k: .nan
    kb: null
    pKa: .nan
    active_form: base
  - kind: protonation
    reactants:
    - Red
    products:
    - HRed
    k: .nan
    kb: null
    pKa: null
    active_form: base
  pH: 7.0
  pH_ref: 0.0
  notes: Fill in both E0, the pKa of HOx and the protonation rate constants k (M⁻¹
    s⁻¹, by H⁺) from your own sources. The pKa of HRed follows from the cycle; the
    Ox + HOx total is split at the pH of each run.
```

Points to note:

- **The four constants of a square are not independent.** Going round the square
  (reduce Ox, protonate Red; or protonate Ox, reduce HOx) must give the same free
  energy, so

  pKa(HRed) = pKa(HOx) + n·(E0(HOx/HRed) − E0(Ox/Red)) / 59.16 mV  (at 25 °C; ln10·RT/F
  at the model's `T_K`)

  (Laviron, 1980, eq. 30). That is why the second
  protonation has `pKa: null` (in the builder, reacting form *cycle*): the app derives
  it. For example, with E0(Ox/Red) = −0.20 V, E0(HOx/HRed) = +0.10 V and pKa(HOx) = 4.0,
  the builder shows `C2: Red + H⁺ ⇌ HRed   (k = … M⁻¹ s⁻¹, pKa 9.07 (from the square))`.
  Protonation makes the reduction easier by 0.30 V, so the reduced form is 5.07 pKa
  units more basic.
- **Giving all four is allowed only if they close the cycle.** If they disagree by more
  than a rounding margin (10⁻⁶ V per electron), the file loads but the builder refuses to
  run it:

```yaml
# manual: mechanism error: ET1/ET2/C1/C2: the thermodynamic cycle does not close (its E⁰, pKa and K values disagree by 63.36 mV per electron); leave one constant empty to derive it
schema: 2
mechanism:
  name: Open square
  species:
  - name: Ox
    D_cm2_s: 1.0e-05
    c_mM: 1.0
  - name: Red
    D_cm2_s: 1.0e-05
  - name: HOx
    D_cm2_s: 1.0e-05
  - name: HRed
    D_cm2_s: 1.0e-05
  transfers:
  - ox: Ox
    red: Red
    E0: -0.2
  - ox: HOx
    red: HRed
    E0: 0.1
  chemistry:
  - kind: protonation
    reactants: [Ox]
    products: [HOx]
    k: 1.0e+10
    pKa: 4.0
  - kind: protonation
    reactants: [Red]
    products: [HRed]
    k: 1.0e+10
    pKa: 8.0
  pH: 7.0
```

- **The transfers of a square carry no protons of their own** (`protons: 0` on both):
  the protons are in the protonation steps. Both couples need the same `n`.
- **Bulk concentration is a total.** At each run the app adds up the `c_mM` of Ox and HOx
  (here 1.0 + 0.0) and splits the sum between the two at equilibrium at the run's pH.
- **E0 values here are not shifted with pH.** The pH acts through the protonation steps.

### 4.4.3 Dopamine (2e⁻/2H⁺, cyclization)

Dopamine (DA) is oxidised to its o-quinone (DAQ), which cyclizes, if its amine is
deprotonated, to leucodopaminechrome (LDAC), itself oxidised to dopaminechrome (DAC).
This is the *Dopamine* template's structure with its constants left as `.nan`, with
`reactants` and `products` written on one line; the file
`examples/mechanisms/dopamine_template.yaml` carries the values of the literature case
([8.14](08_literature_cases.md#814-dopamine-the-quinones-cyclization-against-ph-young--babbitt-1983)).
Its E⁰ are vs SCE, as in the paper. When the template is loaded they are converted to
your working reference electrode if that electrode's offset is known, with a note saying by
how much; with the working reference unspecified (the default) they load as written, and
the note says so. It is a chemical system rather than a generic scheme, so the sidebar's
*Mechanism* selector does not list it: load
`examples/mechanisms/dopamine_template.yaml` into the builder under *Custom (builder)*
(or pick it in *Start from* of the mixed model's builder).

```yaml
# manual: mechanism error: fill in: D.DA, D.DAQ, D.LDAC, D.DAC, ET1.E0, ET2.E0, C1.k, C1.pKa
schema: 2
mechanism:
  name: Dopamine (2e⁻/2H⁺, cyclization)
  species:
  - name: DA
    D_cm2_s: .nan
    c_mM: 1.0
  - name: DAQ
    D_cm2_s: .nan
    c_mM: 0.0
  - name: LDAC
    D_cm2_s: .nan
    c_mM: 0.0
  - name: DAC
    D_cm2_s: .nan
    c_mM: 0.0
  transfers:
  - ox: DAQ
    red: DA
    E0: .nan
    n: 2
    k0_cm_s: null
    alpha: 0.5
    protons: 2
  - ox: DAC
    red: LDAC
    E0: .nan
    n: 2
    k0_cm_s: null
    alpha: 0.5
    protons: 2
  chemistry:
  - kind: first_order
    reactants: [DAQ]
    products: [LDAC]
    k: .nan
    kb: null
    pKa: .nan
    active_form: base
  pH: 7.0
  pH_ref: 0.0
  notes: E0 values are at pH_ref (0 by default). Fill in E0, k and the amine pKa from
    your literature source. Adsorption on carbon is not modelled.
```

Points to note:

- The transfers are written as reductions (`ox: DAQ`, `red: DA`), although the
  experiment oxidises dopamine. DA, the species in the bulk, is the `red` of ET1.
- `protons: 2` with `n: 2`: each E⁰′ moves by −59.16 mV per pH unit. `E0` is the value at
  `pH_ref` (0 here), so a value read at pH 7 goes in as E⁰′(7) + 7 × 59.16 mV.
- The cyclization is gated: `pKa` is the amine's pKa and `active_form: base` says only
  the deprotonated form cyclizes, so it runs at k/(1 + 10^(pKa − pH)).
- Because the mechanism depends on pH, `pH` must be set (7.0 here); with `pH: null` the
  builder reports "this mechanism depends on pH: set a pH".

### 4.4.4 EC₂ (dimerization)

The scheme of the sidebar's **EC₂** entry: a reduction whose product dimerizes. Here it
is as a mechanism file with every constant `.nan` and a Nernstian transfer; the entry
itself carries values and a quasi-reversible transfer:

```yaml
# manual: mechanism error: fill in: D.A, D.B, D.B2, ET1.E0, C1.k
schema: 2
mechanism:
  name: EC₂
  species:
  - {name: A, D_cm2_s: .nan, c_mM: 1.0}
  - {name: B, D_cm2_s: .nan, c_mM: 0.0}
  - {name: B2, D_cm2_s: .nan, c_mM: 0.0}
  transfers:
  - {ox: A, red: B, E0: .nan, n: 1, k0_cm_s: null, alpha: 0.5, protons: 0}
  chemistry:
  - {kind: dimerization, reactants: [B], products: [B2], k: .nan, kb: null, pKa: null,
     active_form: base}
  pH: null
  pH_ref: 0.0
  notes: Reduction followed by dimerization, 2 B → B2.
```

Points to note:

- `k` is the rate of reaction: d[B]/dt = −2k[B]². Papers on dimerization (Olmstead et al., 1969;
  Andrieux et al., 1970) define k by the loss of B, −d[B]/dt = k[B]², which is twice echem-lab's:
  enter half the paper's value. A network file can carry the paper's value as written,
  with `rate_convention: loss`; echem-lab halves it on reading
  ([chapter 8](08_literature_cases.md), 8.2).
- `products: [B2]` keeps the dimer as a species; `products: []` drops it (inactive).
- In the pure kinetic zone E_p moves 19.7 mV per decade of v and of concentration
  ([8.4](08_literature_cases.md#84-ec-radical-dimerization-olmstead-1969-and-andrieux-1970)).

### 4.4.5 DISP (disproportionation)

The scheme of the sidebar's **DISP** entry (Bard et al., 2022, §13.3.7), here with every
constant `.nan` and a Nernstian transfer; the entry carries values and a quasi-reversible
transfer:

```yaml
# manual: mechanism error: fill in: D.A, D.B, D.C, D.D, ET1.E0, C1.k, C1.kb, C2.k
schema: 2
mechanism:
  name: DISP
  species:
  - {name: A, D_cm2_s: .nan, c_mM: 1.0}
  - {name: B, D_cm2_s: .nan, c_mM: 0.0}
  - {name: C, D_cm2_s: .nan, c_mM: 0.0}
  - {name: D, D_cm2_s: .nan, c_mM: 0.0}
  transfers:
  - {ox: A, red: B, E0: .nan, n: 1, k0_cm_s: null, alpha: 0.5, protons: 0}
  chemistry:
  - {kind: reversible, reactants: [B], products: [C], k: .nan, kb: .nan, pKa: null,
     active_form: base}
  - {kind: second_order, reactants: [B, C], products: [A, D], k: .nan, kb: null,
     pKa: null, active_form: base}
  pH: null
  pH_ref: 0.0
  notes: A + e ⇌ B, B ⇌ C, B + C → A + D in solution.
```

Points to note:

- C1 is B ⇌ C with `k` forward and `kb` backward, K = k/kb (Bard's notation; Savéant's
  book names them the other way round). `kb: 0` makes it one-way.
- **DISP1**: C1 limits and C2 is fast (C is reduced by B as soon as it forms). **DISP2**:
  C1 is fast with K small, and C2 limits; B is then lost at 2·k₂·K·[B]², a second-order
  rate (k₂ the `k` of C2).
- The `disproportionation` kind (2 B → A + C, one step) is the DISP2 limit lumped into one
  rate constant; this template keeps the two steps, so DISP1 and DISP2 are its two limits.
- To let C also take its electron at the electrode (the ECE path, and its competition with
  DISP), add a transfer C + e⁻ ⇌ D.

## 4.5 Loading, saving and sharing

**Loading.** In the builder, **…or load a mechanism (.yaml, also a fit.yaml exported in
builder mode)** takes a mechanism file, a reaction-network file, or a fit.yaml exported
from a builder mechanism (its `mechanism:` or `network:` part is read; the rest is ignored
there; `numerics.engine` is read and kept, but 2.0 has one engine). The tables, the pH fields and the scheme are replaced by
the file's. Under a template entry, the selector switches to *Custom (builder)* and the
template keeps its tables. The sidebar's **Session** box (*Load a session*) also accepts a
mechanism or network file: it replaces every input, sets the model to *Solution* and
the entry to *Custom (builder)*, and loads the file into the builder.

**R_u.** A mechanism file can carry the cell's uncompensated resistance, `Ru_ohm`. On
loading in the builder, the sidebar's R_u field is set to the file's value when it
differs, with a note ("Sidebar R_u set
to 25 Ω from my_ece.yaml."); a file that names none sets it to 0 ("…: the file names no
R_u"). The builder runs with the sidebar's value, and saving writes it into the file when
it is above 0. The mixed model's solution side does not use a file's R_u: the mixed model
has its own.

**Reference electrode.** A file may declare the reference its potentials are against,
`reference`. Loaded in the builder under another working reference (Sidebar → Display),
its `E0` values are converted once, with a note ("E⁰ values converted from RHE to SHE:
-414.1 mV each, RHE evaluated at pH 7 (pH_ref). …"), or loaded as written with a warning
when a potential against SHE is unknown. Opened through *Load a session* instead, the
file sets the working reference to its own. Saving writes the working reference
([2.4](02_conventions.md#24-reference-electrode)).

**Saving.** **Save mechanism (.yaml)**, below the builder's tables, writes the mechanism
the tables describe, complete or not. Since echem-lab 2.0 it is written as its reaction
network (below, *The reaction-network file*) whenever the network reads back to exactly
the same mechanism; otherwise, and for every file written before, in the `mechanism:`
form this section describes. Both load the same way. A required value left empty is written as `.nan`,
an empty concentration as `0.0`; cells the transfer's kinetics or the step's kind does not
use are cleared (`k0_cm_s`, `lambda_eV`, `kb` written as `null` or left out; `alpha` is
always written, 0.5 when empty), and blank rows are dropped. The file is named after the
first word of the mechanism's name (`my_mechanism.yaml` for "My ECE"). A file in
the `mechanism:` form starts with three comment lines that give the units:

```text
# echem-lab mechanism. Load it in the app's mechanism builder.
# Units: D cm²/s, c mM, E0 V (at pH_ref when H⁺ > 0), k0 cm/s,
# k s⁻¹ (first order) or M⁻¹ s⁻¹ (second order). .nan = still to fill in.
```

**Sharing.** A mechanism file is plain text with no data and no results: send it, put it in
a repository, or keep it beside a paper's data. Whoever loads it gets the same tables. Its
`E0` values are against the working reference set in Sidebar → Display, and the file records
it as `reference`. If you left that reference empty the file names none: say which electrode
you used in `notes`.

**Mechanism file, fit.yaml and session file.** All three are YAML and start with
`schema: 2` (`schema: 1` when echem-lab 1.x wrote them). When the model is a builder
mechanism, all three hold it in the same form, `network:` (or `mechanism:`, see
*Saving*); beyond that they hold different amounts:

| File | Made by | Holds | Loaded by |
|---|---|---|---|
| Mechanism file | **Save mechanism (.yaml)** in the builder | `network:` (or `mechanism:`) only | the builder; *Load a session* |
| fit.yaml | **Export config (fit.yaml)** in Fit data | the model (`network:` for a builder mechanism, a surface or a mixed model, or E/EC/EC′ simple mode; or their legacy forms `mechanism:`, `surface:`, `mixed:`, `chemistry:`), electrode, waveform, numerics, what to fit, how to read the files | `fit_folder.py`; *Load a session*; the builder or the mixed form (its model part) |
| Session file | **Save session (.yaml)** in the sidebar | everything the app's inputs hold, the fit.yaml part when the model is complete, and the name, size and SHA-256 of each data file (never the data) | *Load a session* |

Use a mechanism file to share or reuse a scheme; a fit.yaml to apply one fit setup to a
folder of files; a session file to come back to where you left the app. Chapters [5](05_fit_data.md#56-step-4-fit) and
[7](07_traceability.md#74-the-session-file) cover the other two.

**The reaction-network file (echem-lab 2.0).** echem-lab 2.0 stores a model as its
reaction network: a `network:` key holding the species (with a phase), the reactions
(each side as `{species: stoichiometry}`, electrons, H⁺, a rate law and the names of its
parameters) and the values of those names, beside `schema: 2`. The file declares how its
rate constants are defined: `rate_convention: IUPAC`, the rate of reaction, so a
dimerization `2 B = B2` with k removes B at 2k·c_B², the k that mechanism files have
always meant. A file may declare `loss` instead (k given by the rate of loss of the first
reactant, as many radical-recombination papers quote it); it is converted to IUPAC on
reading, so the value is halved for a dimerization.

Every reader loads it: the builder, *Load a session*, `fit_folder.py` (a fit.yaml whose
model is a `network:`), and in Python `config.mechanism_from_yaml`, `engine.as_spec` and
`fit.fit_sweeps` (a loaded `model_file.NetworkFile`). In the builder it loads as the
mechanism it encodes: electrode reactions become transfers and the others chemical steps, so
fit names stay `ET1.E0`, `C1.k`. It must be exactly the network a mechanism writes
(transfers `ET1`, `ET2`… first, then steps `C1`, `C2`…, parameters named after them);
anything else is refused with the reason: an equilibrium given as `K`, a reaction taking
more than one H⁺, a renamed or shared parameter name, a `null` where a mechanism needs a
number (only a protonation's pKa may be empty).

**Surface, film and mixed models in the network.** A layer's states are species
of phase `ads` (a film's, `film`), named `S0` (most reduced) … `Sk`, or `Red`, `Ox`,
`HRed`, `HOx` for the square. Each couple is a reaction `ETj`, `S_j + n e⁻ = S_(j−1)`,
under `bv` (no `k0`: Nernstian; `k0` and `alpha`: Butler–Volmer) or `marcus`; on a
surface `k0` is k_s in s⁻¹. A square adds `ET2` (HOx/HRed, its E0 `null`: the cycle fixes
it) and the protonations `C1` (Ox + H⁺ = HOx) and `C2` (Red + H⁺ = HRed), with `kf` and
`pKa`, at the network's `pH`. What is not a reaction sits under `phases:`, one entry per
surface phase: `Gamma` (Γ_T), Frumkin's `beta`, `gamma`, `lambda`, `mu`, `sigma_E0`
(dispersion), a film's `tau` and `tau_ratio`, and a mixed model's `Gamma_max`. A mixed
model joins the solution mechanism's reactions (labels and names `sol.ET1`, `sol.ET1.E0`),
the surface's (`ads.`) and its exchanges `X1`, `X2`…: `langmuir` (dissolved species =
surface state, `k_ads`, `k_des`) or `dissolution` (surface state = dissolved species,
`k_dis` with `S0`, or `Ksp` with `counter`; `nu` and `reprecipitate` beside them). The
parameter names are the model's fit names (`S.Gamma`, `ET1.ks`, `ads.S.tau_film`,
`X1.k_des`). A temperature other than 25 °C travels as `T_K`, in every kind of model
file (mechanism, simple form, surface, mixed); a file without it reads at 298.15 K. A Nernstian layer that
releases its oxidised state into solution, as **Save mixed model** writes it:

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
  - {name: S0, phase: ads}
  - {name: S1, phase: ads}
  phases:
    ads: {Gamma: ads.S.Gamma}
  reactions:
  - {label: sol.ET1, lhs: {P: 1}, rhs: {Q: 1}, electrons: 1, protons: 0, law: bv,
     params: {E0: sol.ET1.E0}}
  - {label: ads.ET1, lhs: {S1: 1}, rhs: {S0: 1}, electrons: 1, protons: 0, law: bv,
     params: {E0: ads.ET1.E0}}
  - {label: X1, lhs: {P: 1}, rhs: {S1: 1}, electrons: 0, protons: 0, law: langmuir,
     params: {k_ads: X1.k_ads, k_des: X1.k_des}}
  values: {sol.ET1.E0: -0.8, ads.ET1.E0: 0.2, ads.S.Gamma: 1.0e-10, X1.k_ads: 0.0,
           X1.k_des: 0.01}
```

These load in every reader (*Load a session*, `fit_folder.py`, the mixed form's
**Load a mixed model**) into the surface or mixed model they are, under the same rule: the
file must be exactly the network that model writes, or it is refused with the reason. A
surface model has no file of its own: its network travels in a fit.yaml or session.
Legacy `surface:` and `mixed:` files load as before, and are written again as networks.
Examples for a Frumkin layer, the square and a dissolving film:
[10.3](10_surface_models.md#how-a-surface-model-is-saved-the-reaction-network) and
[13.5a](13_mixed_models.md#135a-how-a-mixed-model-is-saved).

**Simple E/EC/EC′ mode in the network.** The simple form of the sidebar (Ox + n e⁻ ⇌
Red, with an optional EC or EC′ step) is saved as its network too, with one extra key,
`simple:`, that marks it as the simple form and holds what the network does not: the
form's `mechanism` (E, EC, EC′) and `kinetics` (nernst, butler_volmer, marcus), and the
values the form keeps but does not use, so that switching the kinetics back in the app
shows the value you typed before. Those are k⁰ (`k0_cm_s`) of a Nernstian couple, α
(`alpha`) unless Butler–Volmer, λ (`lambda_eV`) unless Marcus, and k_chem (`k_chem_s`)
of an E mechanism. Everything else is the network: E⁰′ and the rate constants under
`values:` (`ET1.E0`, `ET1.k0`, `ET1.alpha`, `ET1.lambda_eV`, `C1.k`), n as ET1's
`electrons`, D and the bulk concentrations on the species `Ox` and `Red`. An EC step
makes a third species `P`, which diffuses with D_Red; an EC′ step returns the
electrogenerated species to the one in the bulk. R_u, when there is one, is `Ru_ohm`.

The file loads back into the simple form, not the builder: *Load a session* sets the
form's mechanism, kinetics and fields, unused values included, and the fit names stay
the form's own (`E0`, `k0_cm_s`, `D_cm2_s`, `k_chem_s`, `Ru_ohm`...), not `ET1.E0`. A
fit.yaml for `fit_folder.py` written by **Export config**, an EC couple on a
Butler–Volmer electrode:

```yaml
# manual: fit
schema: 2
network:
  rate_convention: IUPAC
  name: EC
  simple: {mechanism: EC, kinetics: butler_volmer, lambda_eV: 1.0}
  pH: null
  pH_ref: 0.0
  species:
  - {name: Ox, phase: sol, D_cm2_s: 6.5e-06, amount: 1.0}
  - {name: Red, phase: sol, D_cm2_s: 6.5e-06, amount: 0.0}
  - {name: P, phase: sol, D_cm2_s: 6.5e-06, amount: 0.0}
  reactions:
  - {label: ET1, lhs: {Ox: 1}, rhs: {Red: 1}, electrons: 1, protons: 0, law: bv,
     params: {E0: ET1.E0, k0: ET1.k0, alpha: ET1.alpha}}
  - {label: C1, lhs: {Red: 1}, rhs: {P: 1}, electrons: 0, protons: 0, law: mass_action,
     params: {kf: C1.k}}
  values: {ET1.E0: 0.2, ET1.k0: 0.01, ET1.alpha: 0.5, C1.k: 2.0}
electrode:
  area_mm2: 7.07
waveform:
  technique: CV
fit: [E0, k0_cm_s, k_chem_s]
```

`fit_folder.py --config fit.yaml` reads it as the EC model of the form and fits E⁰′, k⁰ and
k_chem by their form names; the results table has the columns `E0`, `k0_cm_s`, `k_chem_s`.
An unused value left out of `simple:` takes the form's default (k⁰ 0.01 cm/s, α 0.5, λ 1 eV,
k_chem 1 s⁻¹). The same rule as for the other models applies: the file must be exactly
the network the form writes, or it is refused with the reason. A `simple:` whose
`kinetics` says Nernstian beside a reaction with `k0` and `alpha`, an EC whose `P` does not
diffuse with D_Red, a value given both in `values:` and in `simple:` (`k0_cm_s` of a
Butler–Volmer couple), a misspelt key, a `name` other than the mechanism, notes or a pH
are all refused. Without the `simple:` key, the same network is an ordinary mechanism: it
loads in the builder with fit names `ET1.E0`, `ET1.k0`. A simple-mode network alone (only
`schema` and `network`) is not a file the app saves: the builder, the mixed form and
*Load a session* say it is the simple form and ask for the fit.yaml or session that holds
it.

**Old files.** A `chemistry:` fit.yaml or session (echem-lab 1.x, or an early 2.0 build) loads
unchanged, into the same model, field for field; saved again it is written as its network.
The SWV example (`examples/synthetic_swv/fit.yaml`) was rewritten this way; its old form
is kept in `tests/fixtures/v2_0/legacy_examples/synthetic_swv.yaml`, and a test checks the
two load to the same fit. A simple model whose network would not read back exactly is
still written as `chemistry:` (an `Ru_ohm: null`, an unknown mechanism).

What is written in which form:

| Model | Written as |
|---|---|
| Builder mechanism: first order, second order (`A + B = C + D`, `A + C = 2 B`, reversible steps), behind R_u | `network:` |
| The same, when the network would not read back to it exactly: a draft step naming an unknown species, a k_b on a one-way first-order step, an α typed on a Nernstian transfer, `A + A` written as a second-order step (it reads back as a dimerization) | `mechanism:` |
| E/EC/EC′ (simple mode), behind R_u | `network:` with `simple:` |
| The same, when the network would not read back to it exactly (an `Ru_ohm: null`, an unknown mechanism or kinetics) | `chemistry:` |
| Surface layer, film, chain, square, Frumkin, dispersion, Marcus, behind R_u | `network:` |
| Mixed model: a layer or film with exchanges or dissolutions, behind R_u | `network:` (also **Save mixed model**) |
| The same, when the network would not read back to it exactly: an α typed on a Nernstian couple, notes on a mixed model or its surface side, the two sides on different references, a surface state named as a dissolved species, a solution pH beside a square | `surface:` or `mixed:` |

A CPE (`capacitance:`) and
an R_u law (`resistance:`) stay beside the model in a fit.yaml, whatever its form. Files
written before, in any form, load unchanged.

## 4.6 The mechanism as text

You can also write a mechanism as text instead of tables, one reaction per line, as in
DigiSim or KISSA. Choose **Define the mechanism: Text** beside **Model**, above the page.
The text holds the structure; every number goes in a **variables list** that the text
generates under it. *Tables* brings the forms back. Either way the app stores the same
mechanism: files, fit.yaml, sessions and manifests do not change.

### Writing the text

```text
# notation
A + e = B
B = C [irreversible]   # the chemical step of an ECE
C + e = D
```

- One reaction per line; `#` starts a comment.
- `=` for every step. Electrons are `e` (or `2e`, `2 e`), protons `H+`, stoichiometry
  `2 B`. Terms are separated by ` + ` with spaces; a `+` stuck to a name is a charge
  (`Med2+`; Med is a generic mediator).
- An electron transfer may be written either way, `A + e = B` or `B = A + e`: the side
  with the electrons is the oxidised one, and the protons on that side are the transfer's
  H⁺ (`Ox + H+ + e = HRed`).
- A chemical step's kind follows from what it reads: `A = B` reversible (k_f and k_b),
  `A = B [irreversible]` first order, `A =` a decay to an inactive product, `A + B = C`
  second order (also `A + B = C + D` and `A + C = 2 B`), `2 A = A2` dimerization,
  `2 B = A + C` disproportionation, `B + H+ = HB` a protonation (k and pKa). A
  second-order line is one-way unless marked `[reversible]` (k_f and k_b).
- Attributes, in brackets at the end of a line: `[irreversible]`; `[reversible]` (a
  second-order step with its reverse rate); `[fast]` (a reversible or protonation step
  lumped as an equilibrium); `[base]` or `[acid]` (only that form of
  the reactant reacts, gated by a pKa); `[cycle]` (a protonation of a square scheme whose
  pKa follows from the cycle).
- No numbers in the text. A one-way step is marked `[irreversible]`, never inferred from
  an empty k_b.

The square scheme of 4.4.2 as text:

```text
# notation
Ox + e = Red
Ox + H+ = HOx
HOx + e = HRed
Red + H+ = HRed [cycle]
```

### Phases, and the model kind they give

A suffix gives each species its phase: none, `(sol)` or `(aq)` for a dissolved species;
`(ads)` for an adsorbed monolayer; `(film)` for a thick film with diffusional charge
transport (the finite film of the surface model). The **Model** above the page follows
the text, with a notice ("Model set to Surface-confined: …"):

| Phases in the text | Model |
|---|---|
| all dissolved | Solution |
| all `(ads)`, or all `(film)` | Surface-confined (Langmuir chain, the 1e⁻/1H⁺ square, or the finite film) |
| dissolved and `(ads)` | Mixed surface–solution; `X(ads) = Y(sol)` is a Langmuir exchange (k_ads, k_des); `X(ads) = Y(sol) [solubility]` or `[ksp]` a solid state dissolving at its solubility ([3.4](03_simulate.md#34-mixed-surfacesolution-models)) |
| dissolved and `(film)` | Mixed surface–solution with a finite film; `X(film) = Y(sol)` releases X through the film's outer face (k_des only), `[solubility]` or `[ksp]` dissolves it at its fraction there (no reprecipitation) ([3.4](03_simulate.md#a-finite-film-that-loses-material)) |

The Med system of [3.4](03_simulate.md#34-mixed-surfacesolution-models) is a mixed model.
The Med model was built and checked on tetrathiafulvalene (TTF), the compound of the cited
papers (Shaw, Marken & Bond, 1996; Wooster et al., 2001; Zhao & Luong, 1993). As text:

```text
# notation
Med(ads) = Med+(ads) + e
Med+(ads) = Med+(sol)
Med+(sol) = Med2+(sol) + e
```

The Med that stays on the electrode as a solid can also dissolve at its solubility: an
exchange line ending in `[solubility]` (or `[ksp]` for a salt whose counter-ion is held
fixed) is that dissolution law, r = k_dis·(S₀ − c(0)), instead of a Langmuir exchange.
It asks for k_dis and S₀ (or Ksp, the counter-ion's concentration and ν), and offers
*reprecipitation* (no or yes) as a selector:

```text
# notation
Med(ads) = Med+(ads) + e
Med+(ads) = Med+(sol)
Med+(sol) = Med2+(sol) + e
Med(ads) = Med(sol)  [solubility]
```

`[solubility]` and `[ksp]` go on an exchange only:

```text
# notation error: line 2: [solubility] is for an exchange X(ads) = Y(sol) (a solid surface state dissolving), not for a step in one phase
A + e = B
B = C  [solubility]
```

The state written with `(ads)` is then a solid: the `(solid)` phase below stays reserved
for deposits that grow by nucleation.

A finite film that loses material ([3.4](03_simulate.md#a-finite-film-that-loses-material))
is written with `(film)` couples and `X(film) = Y(sol)` lines. The film's variables are
Γ_T at the start and τ = d²/D_ct; a release asks for k_des only (a film takes nothing
up), a dissolution for k_dis and S₀ (or Ksp, the counter-ion and ν) without the
reprecipitation selector, and the couples offer Nernstian or Butler–Volmer kinetics.
The Med-like chain film releasing Med²⁺:

```text
# notation
Med(film) = Med+(film) + e
Med+(film) = Med2+(film) + e
P + e = Q
Med2+(film) = P(sol)
```

A text is either an `(ads)` layer or a `(film)`, not both:

```text
# notation error: lines 1, 3: a text is either an (ads) monolayer or a (film), not both
A(film) = B(film) + e
C + e = D
B(ads) = C
```

`(solid)` is reserved: solid deposits that react by ion insertion, with nucleation and
growth (Med microcrystals, for instance), are not modelled yet, and the text says so
instead of treating them as adsorbed. `(s)` is refused as ambiguous. What a model cannot
do yet is refused line by line, never approximated: for example a mixed model takes no
square scheme on its layer.

```text
# notation error: line 1: (solid) is reserved: solid deposits reacting by ion insertion with nucleation and growth (e.g. Med microcrystals) are not modelled yet; write (ads) only for an adsorbed monolayer
Med(solid) = Med+(ads) + e
```

### The variables list

Under the text, one table per phase lists every value the text asks for, with its unit:
D and c bulk of each dissolved species; E⁰, k⁰, α, λ and the optional pKa Ox and pKa Red of
each electron transfer in solution; k (k_f, k_b) or pKa of each chemical step, by its
kind; for a layer Γ_T (Γ_T at the start, and the optional Γ_max, in a mixed model), and
E⁰′, k_s, α (λ for Marcus–Hush–Chidsey) of each couple; for a film Γ_T and τ = d²/D_ct,
and with a kinetic boundary k_s = k⁰/d, α or λ of each couple (a `(film)` couple takes
Nernstian, Butler–Volmer or Marcus–Hush–Chidsey);
the constants of a square; k_ads and k_des of each exchange; k_dis and S₀ (or Ksp, the
counter-ion and ν) of each dissolution. The kinetics of each transfer or couple, and the
reprecipitation of each dissolution, is a selector above the tables; the values it does not use are marked
*not used*, and optional ones *optional*. Type numbers as in the tables (`1e-5`). Empty
means still to fill in: below the list the app says what is missing, as the builder does,
and draws the scheme of a solution mechanism.

Settings the text has no syntax for are fields under the text: *pH-dependent*, the pH and
the reference pH of E⁰ (solution and mixed models), the mixed model's R_u, a surface
model's T, R_u and the square's pH. The solution model's R_u stays in the sidebar.
Frumkin interactions and E⁰′ dispersion are set in the surface form (Tables); the text
keeps them where its structure allows, and says so.
A Frumkin layer past νGθ_T = 2 (a phase transition,
[3.3](03_simulate.md#33-surface-confined-models)) has no fields of its own: the same four
coefficients carry it, written in fit.yaml as `beta`, `gamma`, `lam` and `mu` under
`surface:` and fitted as `S.beta`, `S.gamma`, `S.lambda` and `S.mu`, as below 2.

### Editing the text keeps the values

- A variable that is still in the text keeps its value; one the edit adds starts empty;
  one the edit removes goes. Values belong to a reaction, not to a line, so reordering or
  inserting lines moves nothing. Changing a transfer's n or H⁺ keeps its values, with a
  notice to check them.
- A species that left the text while another came in may be a rename. The app asks
  ("B (dissolved) left the text and Bx came in. Is Bx B renamed?"): **Yes** gives the new
  name the old one's values, only where nothing was typed since; **No** leaves it empty.
  Nothing moves until you answer.
- A line with an error is named with its reason, and the last valid mechanism, its
  diagram and its values stay meanwhile:

```text
# notation error: line 2: no '='
A + e = B
B C
```

### Switching between Text and Tables

Switching never loses anything. **Tables → Text** writes what the tables of the current
model hold (complete or not) as text, with their values in the list; a text you wrote
before for the same structure comes back as you wrote it, comments included. A mechanism
the text has no form for (a species name with a space or a `/`, for instance) stays in
the tables, with the reason. **Text → Tables** fills the tables with the text's mechanism
and values: a solution mechanism goes to the builder as *Custom (builder)* (a template
entry keeps its own tables), a surface model to the sidebar's **Surface layer** group, a
mixed model to its forms. Going back to Tables without an edit leaves the tables as they
were (E, EC and EC′ stay in the quick form). Choosing another **Model** by hand while
in Text writes the text to its own model's tables and shows the chosen model's mechanism
as text.

To load or save a mechanism file, use Tables: the file buttons are the builder's
([4.5](#45-loading-saving-and-sharing)). A session file remembers the mode, the text and
its values ([7.4](07_traceability.md#74-the-session-file)).

## References

Andrieux, C. P.; Nadjo, L.; Savéant, J.-M. (1970). Electrodimerization. I. One-electron irreversible dimerization. Diagnostic criteria and rate determination procedures for voltammetric studies. *J. Electroanal. Chem.* 26, 147–186. [doi:10.1016/S0022-0728(70)80072-9](https://doi.org/10.1016/S0022-0728%2870%2980072-9)

Bard, A. J.; Faulkner, L. R.; White, H. S. (2022). *Electrochemical Methods: Fundamentals and Applications*, 3rd ed. Wiley. ISBN 9781119334064

Laviron, E. (1980). Theoretical study of a 1e, 1H⁺ surface electrochemical reaction (four-member square scheme) when the protonation reactions are at equilibrium. *J. Electroanal. Chem.* 109, 57–67. [doi:10.1016/S0022-0728(80)80106-9](https://doi.org/10.1016/S0022-0728%2880%2980106-9)

Olmstead, M. L.; Hamilton, R. G.; Nicholson, R. S. (1969). Theory of cyclic voltammetry for a dimerization reaction initiated electrochemically. *Anal. Chem.* 41, 260–267. [doi:10.1021/ac60271a032](https://doi.org/10.1021/ac60271a032)

Shaw, S. J.; Marken, F.; Bond, A. M. (1996). Detection of new features associated with the oxidation of microcrystalline tetrathiafulvalene attached to gold electrodes by the simultaneous application of electrochemical and quartz crystal microbalance techniques. *Electroanalysis* 8, 732–741. [doi:10.1002/elan.1140080806](https://doi.org/10.1002/elan.1140080806)

Wooster, T. J.; Bond, A. M.; Honeychurch, M. J. (2001). Resistance transitions detected by analysis of the voltammetry of tetrathiafulvalene microparticles adhered to electrode surfaces under conditions of dynamic resistance compensation. *Electrochem. Commun.* 3, 746–752. [doi:10.1016/S1388-2481(01)00254-5](https://doi.org/10.1016/S1388-2481%2801%2900254-5)

Zhao, S.; Luong, J. H. T. (1993). Bioelectrocatalysis of a water-soluble tetrathiafulvalene–2-hydroxypropyl-β-cyclodextrin complex. *Anal. Chim. Acta* 282, 319–327. [doi:10.1016/0003-2670(93)80217-9](https://doi.org/10.1016/0003-2670%2893%2980217-9)
