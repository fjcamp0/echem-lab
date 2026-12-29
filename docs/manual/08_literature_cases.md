# 8. Literature cases

Literature cases are published results that echem-lab reproduces: the paper's model and
values, its technique and conditions, and the numbers it printed, all in one file. Each
case teaches one mechanism through the measurement it is known for, and each is a test:
the app's engine has to give the printed numbers, within the tolerance the case states.

The cases live in `examples/literature/`, one folder each, with the file `case.yaml` and a
short `README.md` naming the source. Every value in a case file says where it comes from,
and is one of three things: **printed** in the paper (page, table or equation),
**inferred** from what the paper prints (Nicholson's D, from his own Table II), or
**chosen** where the theory is dimensionless or the paper is silent (a concentration and
scan rate that put a run at a printed kinetic parameter; Chidsey's surface coverage, which
no target depends on). Templates (the sidebar's schemes, [chapter
4](04_mechanism_files.md)) carry illustrative values; the dopamine template carries the
values of its case (8.14).

## 8.1 Loading a case

**In the app.** The Simulate tab opens with **Load literature case**. Choose a case: its
one-line description, its citation and the table it reproduces appear under the selector.
Each entry starts with the case's mechanism type, then the paper (*EC — Nicholson & Shain
1964, Case VI*). The list runs solution models first, then surface layers, then mixed
models; within each, by type (E, EC, EC′, EC′ enzymatic, EC₂, DISP, EE, the 2e⁻/2H⁺ ECE,
the 2e⁻/2H⁺ square; for layers Frumkin, then MHC), then by year.
**Load case** replaces every input, as Session → Load does
([chapter 7](07_traceability.md)): the model (in the sidebar's quick form for a single
couple, otherwise in the builder under *Custom (builder)*), the electrode, the technique
with the paper's scan rate and window, and the numerics. The Display group (reference
electrode, current sign, figures) keeps your settings. Simulate then runs it.

From then on every Simulate manifest of the same kind of model (solution, surface) has
a `literature_case` entry: the case, its citation, the source of its targets, the file,
and `model_as_cited`, true while the model is still the one the case loaded (false once you
change a value or load another mechanism into the builder; the reference electrode label
does not count). Switching to another kind of model leaves the case out of its manifests;
loading a session forgets it.

**Reference electrode.** A case whose potentials are against a reference electrode declares
it in its model. On loading, its potentials, the waveform's included, are converted to the
Display group's working reference, and a note says by how much ([chapter
2](02_conventions.md)). Four cases do: the quinone (8.10, vs NHE, declared SHE), the EE
copper case (8.12), the glucose oxidase case (8.13) and dopamine (8.14), the last three vs
SCE as the papers print them. The others are dimensionless theory, overpotentials (Chidsey,
1991), or a paper that does not print E⁰′ (Nicholson, 1965): their potentials are measured
from E⁰′ and declare no reference, so nothing is converted.

**In Python.** A case file is a fit.yaml with one extra block, `case:`, which the fit.yaml
readers skip. `echemlab.api.load_model` reads its model; `echemlab.literature.read_case`
reads the whole case, conditions and targets; `literature.check` runs every target:

```python
from echemlab import api, literature

path = literature.CASES_DIR / "nicholson1965_table2" / "case.yaml"
model = api.load_model(path=path)  # the model with the cited values
case = literature.read_case(path=path)  # its waveform, electrode, numerics and targets
cfg = case.config
res = api.run_series(
    model,
    cfg.waveform,
    cfg.electrode,
    "W.scan_rate",
    [48.0, 60.0, 90.0, 120.0],
    numerics=cfg.numerics,
)
print((2e3 * res.table["dEp_V"]).round(1).tolist())  # n·ΔE_p (mV) at the file's k_s
for row in literature.check(case):  # each printed row at its own k_s
    print(row.label, row.observable, row.expected, round(row.measured, 1), row.ok)
```

**The test.** `tests/test_literature_cases.py` runs every target row of every case and
compares it with the printed value; the numbers come from the case file, so they live in
one place.

## 8.2 The case file

The top of the file is an ordinary fit.yaml ([chapter 5](05_fit_data.md)): the model
(`chemistry:` for the quick form, or a `network:`), `electrode`, `waveform`, `numerics`,
and under `fit:` the constants the paper determined. The `case:` block adds:

| Key | Meaning |
|---|---|
| `key`, `title`, `caption` | The case's name, its title (in the app's notes and the manifest) and its one-line description. |
| `type`, `label` | The selector's entry, *type — label*: the mechanism type, one of `literature.TYPES`, which also sets the order, and a short name (authors, year). |
| `citation`, `doi` | The paper (or papers). |
| `source` | Page and table, figure or equation of every target. |
| `short_citation` | The paper, in short form (authors, journal, year, pages). |
| `potentials` | What the potentials are measured against. |
| `sample_mV` | Spacing of the output points of the runs that measure the targets. |
| `tolerance` | The default tolerance of each observable, absolute, with the reason in a comment. |
| `targets` | The printed rows: `label`, `set` (keys changed for that row, as in a series: `W.scan_rate`, `c.A`, `P.k0_cm_s`, `C1.k` …), `expect` (observable: printed value) and, optionally, `tol`. |
| `parameters` | Where every constant comes from: `name: "printed: …"`, `"inferred: …"` or `"chosen: …"`, by parameter name or a pattern (`D.*`, `c.*`). Every constant needs one. |
| `slopes` | Optional: the change of an observable per decade of a key between two rows (`per_decade`), or per unit of a key that is already a logarithm, such as the pH (`per_unit`). |

The observables are read on the first forward peak: `Ep_mV` (E_p − E⁰, signed),
`E0_minus_Ep_n_mV` (n(E⁰ − E_p), as Nicholson and Olmstead print it), `Ep_half_mV`,
`width_mV` (|E_p − E_p/2|), `psi_p` (the peak current function, |i_p|/(nFAc√(DnFv/RT)),
√π χ_p in the papers' notation), and on a CV `n_dEp_mV` (n ΔE_p) and `ratio`
(|i_pa/i_pc| with the baseline of Nicholson, 1966), and `E_mid_mV`, the CV's midpoint
(E_pa + E_pc)/2 in mV against the case's own potentials (absolute, not from E⁰: it is the
apparent E⁰′ of a reversible multi-step couple). For a catalytic plateau, `psi_end` (the
current function at the end of the forward sweep) and `E_half_end_mV` (where the current is
half that, minus E⁰). Runs are at 25 °C. For a surface couple at the overpotential a row
sets with `eta_V`: `log10_kf_kb`, log₁₀(k_f + k_b) from the rate law (not simulated), and
`log10_k_step`, the same measured on a simulated potential step, as the decay rate of the
current.

Added for the cases of 8.11 and 8.12: `Ep1_mV` and `psi_p1`, the first forward peak where a
sweep has two (an EE: the default peak is the largest), and `dEp12_mV`, the gap between the
first two forward peaks; `fwhm_mV`, the full width at half height of the forward peak; for
a surface layer (run by `surface.simulate`), `psi_p_ads`, Laviron's Ψ_p =
|i_p|/(n²F²vAΓ/RT), with `Ep_mV` and `fwhm_mV`; and for a square-wave case (none in this
chapter), the net peak read by the pulse reader
([chapter 3, pulse peaks](03_simulate.md#pulse-peaks-e_p-i_p-and-w-of-a-dpv-or-swv)):
`Ep_mV` on the staircase axis, `W_half_mV`, and `dI_DL_p`, the dimensionless net peak of
Miles & Compton (2000, eq. A1, p. 5341), Δi_p√(πτ)/(nFAc√D) with τ = 2t_p, the
square-wave period.

**Rate constants by loss.** Papers on second-order steps often define k by the rate at
which the radical disappears, −d[B]/dt = k[B]²; echem-lab's k is the rate of reaction
(IUPAC), which for 2 B → B₂ gives −d[B]/dt = 2k[B]². A case states the paper's own k and
writes `rate_convention: loss` in its network; echem-lab reads it as k/2.

Each section below, and each case's README, ends with the case's **scheme** (every
reaction of its network) and a **parameters** table (every constant: value, unit, and
printed, inferred or chosen). Both are generated from `case.yaml` by
`literature.case_tables`; after editing a case, run `python -m echemlab.literature` to
rewrite them. A test fails when they differ from the file.

## 8.3 Quasi-reversible electron transfer: Nicholson 1965

**What it is.** Cd²⁺ + 2e⁻ ⇌ Cd(Hg) at a hanging mercury drop, CVs at 48 to 120 V/s. As
the scan gets faster than electron transfer, the peaks move apart; Nicholson's working
curve turns n·ΔE_p into the kinetic parameter ψ, and ψ into k_s.

**What it teaches.** The k⁰-from-ΔE_p method ([chapter 6](06_series.md)) on the data it was
made for; and that ΔE_p measures k_s only when ohmic drop is small (the paper's ±1 mV).

**Load it.** *E — Nicholson 1965, quasi-reversible*. The model is the quick form's E,
Butler–Volmer, n = 2, c = 0.2 mM, k_s = 0.24 cm/s, at 48 V/s.

**What the test checks.** Each row of Table II at its own scan rate and printed k_s: n·ΔE_p
within 3 mV of the printed value, tighter than the experiment's own error (ΔE_p read to ±2
mV, ±4 mV in n·ΔE_p; D inferred). Simulated: 92.7, 96.3, 105.3 and 113.4 mV against 94, 98,
108 and 115.

**Choices the paper leaves open.** D = 1.1 × 10⁻⁵ cm²/s is not printed (the paper used
Okinaka's values); it follows from Table II itself. α = 0.5, the α of the working curve
the paper read ψ from; the paper's estimate for Cd, α = 0.25, runs 1.9 to 4.0 mV lower.
The paper's experiment started at −0.370 V vs. SCE, but E_1/2 of Cd is not printed, so the
case's window is Table I's, around E⁰′.

**Source.** Nicholson (1965): Table II, p. 1354; Table I and Figure 3, p. 1353.

<!-- case-tables:nicholson1965_table2:begin (generated from case.yaml by literature.case_tables: run `python -m echemlab.literature` after editing the case, never by hand) -->
**Scheme** (every reaction of `case.yaml`, the network its quick form (`chemistry:`) stands for):

```text
ET1  Ox + 2e⁻ ⇌ Red   Butler–Volmer
```

**Parameters** (printed in the paper, inferred from it, or chosen):

| Parameter | Value | Unit | Source |
|---|---|---|---|
| `D.Ox` | 1.1e-05 | cm²/s | inferred: from Table II's k_s/(ψ√v) through eq. 17; not printed |
| `c.Ox` | 0.2 | mM | printed: "ca. 2 × 10⁻⁴ M" CdSO₄, p. 1354 |
| `D.Red` | 1.1e-05 | cm²/s | inferred: from Table II's k_s/(ψ√v) through eq. 17; not printed |
| `c.Red` | 0 | mM | chosen: none in the bulk |
| `ET1.E0` | 0 | V | chosen: potentials from E⁰′ (the theory's E_1/2) |
| `ET1.k0` | 0.24 | cm/s | printed: k_s of Table II, p. 1354 (0.23–0.25; each row sets its own) |
| `ET1.alpha` | 0.5 | – | chosen: the α of the working curve the paper read ψ from (Fig. 3, Table I) |

The target rows set: `P.k0_cm_s`, `W.scan_rate`.
<!-- case-tables:nicholson1965_table2:end -->

## 8.4 EC₂, radical dimerization: Olmstead 1969 and Andrieux 1970

**What it is.** A + e⁻ ⇌ B, 2 B → B₂: the radical made at the electrode dimerizes. The
sidebar's **EC₂** entry is the same scheme with illustrative constants.

**What it teaches.** How to tell a second-order follow-up from a first-order one. In the
pure kinetic zone the peak moves (RT/3F) ln 10 = 19.7 mV per decade: cathodically as v
grows and **anodically as the concentration grows**. A first-order EC moves 29.6 mV per
decade of v and not at all with concentration. And the factor 2 between the papers' k and
echem-lab's (8.2).

**Load it.** *EC₂ — Olmstead 1969, dimerization*. The theory is dimensionless: k₂ = 1000 M⁻¹
s⁻¹ by loss of B, C* = 1 mM and D = 10⁻⁵ cm²/s, so the kinetic parameter ψ = λ =
k₂C*/(Fv/RT) is set by the scan rate alone.

**What the test checks.** Olmstead et al.'s (1969) Table II, planar column: the peak current
function at ψ = 0.005, 0.1, 1, 6 and 24 within 0.003, and n(E⁰ − E_p) where the table prints
it (ψ = 0.005, 1, 6) within 1 mV (simulated within 0.0006 and 0.07 mV). Andrieux et al.'s
(1970) pure-kinetic peak, E_p − E⁰ = (RT/F)[⅓ ln(2λ/3) − 0.902], at λ = 24 (2 mV: log λ =
1.38 is inside the zone where it holds to 2 mV, log λ ≥ 0.11), 100 and 1000 (0.5 mV), the
current function 0.527 at λ = 1000, and the slopes −19.7 mV per decade of v and +19.7 per
decade of C⁰ within 0.5 mV.

**Source.** Olmstead et al. (1969): Table II, p. 263. Andrieux et al. (1970): pp. 160–161
(the printed E_p has a misprint in its second term; the case uses the corrected form) and p.
166. Nadjo & Savéant (1973) print the same peak with the correct prefactor (eq. 30 and the
19.7 mV per decade, p. 127; Table 5, p. 126: 0.902, 0.527; eq. 31's 0.502 is a misprint) and
the zone limit as log λ = 0.13.

<!-- case-tables:olmstead1969_dimerization:begin (generated from case.yaml by literature.case_tables: run `python -m echemlab.literature` after editing the case, never by hand) -->
**Scheme** (every reaction of `case.yaml`, as its `network:` writes it):

```text
ET1  A + e⁻ ⇌ B   Nernstian
C1   2 B → B2
```

Rate constants are written by loss of the reactant (`rate_convention: loss`); echem-lab reads a dimerization's k as k/2.

**Parameters** (printed in the paper, inferred from it, or chosen):

| Parameter | Value | Unit | Source |
|---|---|---|---|
| `D.A` | 1e-05 | cm²/s | chosen: equal, as the theory takes them |
| `c.A` | 1 | mM | chosen: 1 mM, so k₂C* = 1 s⁻¹ (rows change it for the concentration slope) |
| `D.B` | 1e-05 | cm²/s | chosen: equal, as the theory takes them |
| `c.B` | 0 | mM | chosen: none in the bulk |
| `D.B2` | 1e-05 | cm²/s | chosen: equal, as the theory takes them |
| `c.B2` | 0 | mM | chosen: none in the bulk |
| `ET1.E0` | 0 | V | chosen: potentials from E⁰ |
| `C1.k` | 1000 | M⁻¹ s⁻¹ | chosen: k₂ by loss of B; puts each row at a printed ψ = k₂C*/a (Olmstead eq. 7) |

The target rows set: `W.scan_rate`, `c.A`.
<!-- case-tables:olmstead1969_dimerization:end -->

## 8.5 DISP, disproportionation: Olmstead & Nicholson 1969

**What it is.** A + e⁻ ⇌ B, B ⇌ C, and then C takes its electron from B in solution,
B + C → A + D, instead of at the electrode (the ECE path). The sidebar's **DISP** entry
is this scheme, with illustrative constants. Two limits have names: **DISP1**, where B → C is
slow and limits (first order: 29.6 mV per decade of v, like ECE, and a wave that tends to
two electrons), and **DISP2**, where B ⇌ C stays at equilibrium and B + C limits (second
order: 19.7 mV per decade, and the peak moves with concentration).

**What it teaches.** That the second electron need not come from the electrode. In the pure
kinetic limit DISP1 and ECE give the same current function (0.992) and the same slope, and
differ only in position, by (RT/2F) ln 2 = 8.9 mV (echem-lab's derivation, tested; Nadjo &
Savéant (1973) print the DISP1 limit, ξ_p → 0.783 − ½ ln(λ/2) and ψ_p 0.992, p. 135, which
gives the same shift): one LSV cannot tell them apart. DISP2 is told by its concentration
dependence.

**Load it.** *DISP — Olmstead & Nicholson 1969*. The case runs the DISP scheme in its DISP2
regime: K = 10⁻³, k_b = 10⁷ s⁻¹ (the equilibrium holds), k_d = 5 × 10⁵ M⁻¹ s⁻¹. B is then
lost at 2k_dK[B]², which is the paper's 2R → O + Z with k₂ = 2k_dK = 1000 M⁻¹ s⁻¹.

**What the test checks.** Table III, planar column, at its seven ψ from 0.005 to 24: the
peak current function within 0.004 and n(E⁰ − E_p) within 1 mV (simulated within 0.001
and 0.11 mV). The paper does not say how k₂ is defined; read by loss of B, every row
agrees; read as the rate of reaction, the rows miss by up to 6.6 mV.

**Source.** Olmstead & Nicholson (1969): scheme (I) and eqs. 2–3, 7, p. 862; Table III, p.
864. The scheme and its two limits: Bard et al. (2022), §13.3.7, eqs. 13.3.38–13.3.41 and
pp. 581–582. Its footnote 18 warns that Savéant's book names the two rate constants of B ⇌ C
the other way round.

<!-- case-tables:olmstead_nicholson1969_disp:begin (generated from case.yaml by literature.case_tables: run `python -m echemlab.literature` after editing the case, never by hand) -->
**Scheme** (every reaction of `case.yaml`, as its `network:` writes it):

```text
ET1  A + e⁻ ⇌ B      Nernstian
C1   B ⇌ C
C2   B + C → A + D
```

**Parameters** (printed in the paper, inferred from it, or chosen):

| Parameter | Value | Unit | Source |
|---|---|---|---|
| `D.A` | 1e-05 | cm²/s | chosen: equal (dimensionless theory) |
| `c.A` | 1 | mM | chosen: 1 mM |
| `D.B` | 1e-05 | cm²/s | chosen: equal (dimensionless theory) |
| `c.B` | 0 | mM | chosen: none in the bulk |
| `D.C` | 1e-05 | cm²/s | chosen: equal (dimensionless theory) |
| `c.C` | 0 | mM | chosen: none in the bulk |
| `D.D` | 1e-05 | cm²/s | chosen: equal (dimensionless theory) |
| `c.D` | 0 | mM | chosen: none in the bulk |
| `ET1.E0` | 0 | V | chosen: potentials from E⁰ |
| `C1.k` | 10000 | s⁻¹ | chosen: K = k/k_b = 1e-3, the DISP2 regime |
| `C1.kb` | 10000000 | s⁻¹ | chosen: 1e7 s⁻¹ ≫ k_d[B], so B ⇌ C holds at equilibrium |
| `C2.k` | 500000 | M⁻¹ s⁻¹ | chosen: k_d, so k₂ = 2k_dK = 1000 M⁻¹ s⁻¹ by loss of B; the scan rate sets each printed ψ |

The target rows set: `W.scan_rate`.
<!-- case-tables:olmstead_nicholson1969_disp:end -->

## 8.6 EC, a follow-up reaction: Nicholson & Shain 1964, Case VI

**What it is.** O + e⁻ ⇌ R, then R → Z, first order and irreversible: the quick form's EC.

**What it teaches.** The two diagnostics of a following reaction. The forward peak moves
anodically as k_f grows against the scan rate (29.6 mV per decade of v in the pure kinetic
zone), while its height barely changes (about 10 % over three decades); and the reverse
peak shrinks, i_a/i_c falling from 1 as k_fτ grows (τ the time from E_1/2 to the switch).

**Load it.** *EC — Nicholson & Shain 1964, Case VI*. D = 10⁻⁵ cm²/s for both forms, CV from
+0.3 to −0.2 V at 0.1 V/s (τ = 2 s); each row sets k_f.

**What the test checks.** Table X, E_p at k_f/a = 0.05 to 10 (−27.7 to +9.8 mV): within
1 mV (simulated within 0.4 mV). Table XI, i_a/i_c at k_fτ = 0.066 to 1.05: within 0.02
(simulated within 0.011). The paper measures i_a from the extended cathodic curve; the case
reads the ratio with Nicholson's (1966) formula, which echem-lab's peak tables report and
which holds to 1–2 % for k_fτ 0.05–1.25, so only those rows are targets.

**Source.** Nicholson & Shain (1964): Tables X and XI, p. 719; eq. 83, p. 718.

<!-- case-tables:nicholson_shain1964_ec:begin (generated from case.yaml by literature.case_tables: run `python -m echemlab.literature` after editing the case, never by hand) -->
**Scheme** (every reaction of `case.yaml`, the network its quick form (`chemistry:`) stands for):

```text
ET1  Ox + e⁻ ⇌ Red   Nernstian
C1   Red → P
```

**Parameters** (printed in the paper, inferred from it, or chosen):

| Parameter | Value | Unit | Source |
|---|---|---|---|
| `D.Ox` | 1e-05 | cm²/s | chosen: equal, so E_1/2 = E⁰ (eq. 24; dimensionless theory) |
| `c.Ox` | 1 | mM | chosen: 1 mM (dimensionless theory) |
| `D.Red` | 1e-05 | cm²/s | chosen: equal, so E_1/2 = E⁰ (eq. 24; dimensionless theory) |
| `c.Red` | 0 | mM | chosen: none in the bulk |
| `D.P` | 1e-05 | cm²/s | chosen: equal, so E_1/2 = E⁰ (eq. 24; dimensionless theory) |
| `c.P` | 0 | mM | chosen: none in the bulk |
| `ET1.E0` | 0 | V | chosen: potentials from E⁰ |
| `C1.k` | 3.892175 | s⁻¹ | chosen: each row sets k_f to a printed k_f/a or k_fτ (Case VI) |

The target rows set: `P.k_chem_s`.
<!-- case-tables:nicholson_shain1964_ec:end -->

## 8.7 EC′, catalytic regeneration: Nicholson & Shain 1964, Case VII

**What it is.** O + e⁻ ⇌ R, and R returns to O through a substrate in excess (pseudo-first
order k_f): the quick form's EC′.

**What it teaches.** How a catalytic wave turns from a peak into an S-shaped plateau as
k_f/a grows, and that the plateau, nFAC√(Dk_f), does not depend on scan rate: the way to
measure k_f.

**Load it.** *EC′ — Nicholson & Shain 1964, Case VII*. LSV from +0.3 to −0.3 V at 0.1 V/s;
each row sets k_f.

**What the test checks.** Table XII, the half-peak potential at k_f/a = 0.04 to 10 (27.3 to
1.0 mV): within 1 mV (simulated within 0.3 mV). Up to k_f/a = 0.6 it is read on the wave's
maximum (a shallow one at 0.6, as in the table); from k_f/a = 1 the wave only rises and it
is read at half the plateau, as the paper defines it for large k_f/a (p. 720). The plateau
√πχ = √(k_f/a) of eq. 85 at k_f/a = 1, 3.16 and 10: within 1 % (simulated within 10⁻⁴).

**Source.** Nicholson & Shain (1964): Table XII and eq. 85, p. 720.

<!-- case-tables:nicholson_shain1964_catalytic:begin (generated from case.yaml by literature.case_tables: run `python -m echemlab.literature` after editing the case, never by hand) -->
**Scheme** (every reaction of `case.yaml`, the network its quick form (`chemistry:`) stands for):

```text
ET1  Ox + e⁻ ⇌ Red   Nernstian
C1   Red → Ox
```

**Parameters** (printed in the paper, inferred from it, or chosen):

| Parameter | Value | Unit | Source |
|---|---|---|---|
| `D.Ox` | 1e-05 | cm²/s | chosen: equal, so E_1/2 = E⁰ (dimensionless theory) |
| `c.Ox` | 1 | mM | chosen: 1 mM (dimensionless theory) |
| `D.Red` | 1e-05 | cm²/s | chosen: equal, so E_1/2 = E⁰ (dimensionless theory) |
| `c.Red` | 0 | mM | chosen: none in the bulk |
| `ET1.E0` | 0 | V | chosen: potentials from E⁰ |
| `C1.k` | 3.892175 | s⁻¹ | chosen: each row sets k_f to a printed k_f/a (Case VII) |

The target rows set: `P.k_chem_s`.
<!-- case-tables:nicholson_shain1964_catalytic:end -->

## 8.8 Redox catalysis, the zone diagram: Savéant & Su 1984

**What it is.** A catalyst P + e⁻ ⇌ Q reduces a substrate in solution, Q + A → P + B, with
a second-order k₁. Two numbers decide the CV: λ₁ = (RT/F)k₁c_P°/v (how fast catalysis is
against the scan) and γ = c_A°/c_P° (how much substrate there is per catalyst). Savéant &
Su (1984) map them to zones, each with its own limiting CV.

**What it teaches.** The zone diagram every catalysis student meets, through three of its
zones: **D**, no catalysis, the catalyst's own reversible wave; **KS**, the pure kinetic
plateau when the substrate does not run out, (λ₁γ)^½, centred on E⁰; **KT**, total
catalysis, where the substrate is used up next to the electrode and the wave becomes a peak
well before E⁰, its height set by the substrate's diffusion (0.609γ).

**Load it.** *EC′ — Savéant & Su 1984, zone diagram*. c_P° = 1 mM and v = 0.1 V/s; each row
sets c_A° (γ) and k₁ (λ₁) to one point deep inside a zone. The file's own model is the KT1
point.

**What the test checks.** Table 1 at (log γ, log λ₁): D (−2.5, 0), Ψ_p 0.446, ξ_p 1.11 and
ξ_p − ξ_p/2 = 2.20 within 0.003, 1 mV and 1 mV; KS (3, −1), the plateau within 2 % and its
half-wave at E⁰ within 2 mV (simulated 1.6 % low and +0.8 mV: some substrate is used); KT1
(1.8, 4.1), Ψ_p = 0.609γ within 3 %, ξ_p = 0.409 − ½ ln(λ₁/γ) within 5 mV and
ξ_p − ξ_p/2 = 1.41 within 2 mV (simulated −2.7 %, −1.4 mV, +1.4 mV: the point is half a
decade from two zone boundaries). K and KD have no closed form in the paper (curves only).

**Source.** Savéant & Su (1984): Table 1, p. 344; Fig. 1, p. 343. The text on p. 345
misprints the KT peak current and potential: use Table 1. This is the zone diagram paper;
Costentin & Savéant (2014), sometimes cited for it, treats two-electron catalysis and
catalytic Tafel plots.

<!-- case-tables:saveant_su1984_catalysis:begin (generated from case.yaml by literature.case_tables: run `python -m echemlab.literature` after editing the case, never by hand) -->
**Scheme** (every reaction of `case.yaml`, as its `network:` writes it):

```text
ET1  P + e⁻ ⇌ Q      Nernstian
C1   Q + A → P + B
```

**Parameters** (printed in the paper, inferred from it, or chosen):

| Parameter | Value | Unit | Source |
|---|---|---|---|
| `D.P` | 1e-05 | cm²/s | chosen: equal (dimensionless theory) |
| `c.P` | 1 | mM | chosen: c_P° = 1 mM |
| `D.Q` | 1e-05 | cm²/s | chosen: equal (dimensionless theory) |
| `c.Q` | 0 | mM | chosen: none in the bulk |
| `D.A` | 1e-05 | cm²/s | chosen: equal (dimensionless theory) |
| `c.A` | 63.0957 | mM | chosen: γ = c_A°/c_P°, set by each row to a point of the zone diagram (Fig. 1) |
| `D.B` | 1e-05 | cm²/s | chosen: equal (dimensionless theory) |
| `c.B` | 0 | mM | chosen: none in the bulk |
| `ET1.E0` | 0 | V | chosen: potentials from E⁰ |
| `C1.k` | 48999600 | M⁻¹ s⁻¹ | chosen: k₁ = λ₁ · 3892.17 M⁻¹ s⁻¹, set by each row (Fig. 1, Table 1) |

The target rows set: `C1.k`, `c.A`.
<!-- case-tables:saveant_su1984_catalysis:end -->

## 8.9 Marcus–Hush–Chidsey kinetics on a monolayer: Chidsey 1991

**What it is.** Ferrocene tethered to gold through a long alkanethiol, in 1 M HClO₄. Its
rate constant, measured by potential steps from about 3 to 3 × 10⁴ s⁻¹, levels off at
large overpotential.

**What it teaches.** Why Butler–Volmer fails at large driving force: electron transfer from
a metal sums over the electrode's states, and the rate approaches a plateau set by λ, here
0.85 eV. It is the rate law behind echem-lab's Marcus–Hush–Chidsey option
([chapter 10](10_surface_models.md)).

**Load it.** *Layer, MHC — Chidsey 1991*: a surface model with λ = 0.85 eV and k_s = 1.30
s⁻¹, A = 0.70 cm², a CV at 120 mV/s. The surface coverage is not printed; its value only
scales the current.

**What the test checks.** The three rate constants printed in the Fig. 3 caption (p. 920)
for one sample, at η = 0, +0.323 and −0.577 V: 2.33, 276 and 2980 s⁻¹. Each is checked twice,
as the rate law k_f + k_b(η) the simulator uses and as the paper measured it, on a simulated
potential step of the layer (the decay rate of its current). Both ways echem-lab's value
sits +0.048, −0.052 and +0.078 decade from the printed one, within 0.10 decade. The
tolerance is that wide because the caption's values come from one sample, while the fit is
the paper's over four samples at 25 °C. The case carries no digitised data: Fig. 4A (the
measured points and the λ = 0.85 eV curve) is plotted, not printed as numbers, and is not
used.

**Source.** Chidsey (1991): the three rate constants in the Fig. 3 caption, p. 920; λ and
υρ of the 25 °C fit, p. 921; eqs. 7–8 as corrected by the erratum. k_s = 1.30 s⁻¹ is the
printed fit (υρ = 6.73 × 10⁴ s⁻¹ eV⁻¹) in echem-lab's normalisation; the paper rounds the
rate at E⁰′ to 2.5 s⁻¹ (k_s 1.25).

<!-- case-tables:chidsey1991_mhc:begin (generated from case.yaml by literature.case_tables: run `python -m echemlab.literature` after editing the case, never by hand) -->
**Scheme** (every reaction of `case.yaml`, as its `network:` writes it):

```text
ET1  S1 + e⁻ ⇌ S0   Marcus–Hush–Chidsey, adsorbed
```

**Parameters** (printed in the paper, inferred from it, or chosen):

| Parameter | Value | Unit | Source |
|---|---|---|---|
| `ET1.E0` | 0 | V | chosen: potentials from E⁰′ (the paper's η = E − E⁰′) |
| `ET1.ks` | 1.30134 | s⁻¹ | inferred: k_s of the printed fit λ = 0.85 eV, υρ = 6.73e4 s⁻¹ eV⁻¹ (p. 921) in echem-lab's normalisation; the paper rounds to 1.25 |
| `ET1.lambda_eV` | 0.85 | eV | printed: the 25 °C fit, p. 921 |
| `S.Gamma` | 1e-10 | mol/cm² | chosen: not printed; scales a CV's current, not the targets |

The target rows set: `eta_V`.
<!-- case-tables:chidsey1991_mhc:end -->

## 8.10 Quinone 2e⁻/2H⁺, the apparent E⁰′ against pH: Laviron 1983–84

**What it is.** p-Benzoquinone takes two electrons and two protons, Q + 2e⁻ + 2H⁺ ⇌ QH₂,
by any path through Laviron's nine-member square scheme: three rows (Q, QH⁺, QH₂²⁺ …),
three columns (oxidised, semiquinone, reduced), six one-electron couples and six
protonations. With every protonation at equilibrium the whole scheme behaves as two
apparent one-electron steps whose potentials E_r1 and E_r2 follow from the six pKa, and
the couple's E° is their mean.

**What it teaches.** A Pourbaix line read off a CV. The midpoint of the reversible wave
falls 59 mV per pH while two protons go with the two electrons, 29.6 mV per pH between
pKa5 (QH₂/QH⁻, 9.85) and pKa6 (QH⁻/Q²⁻, 11.4) where one does, and stops moving above
pKa6. And how the cycles work: of the four couples in the file, only one potential is
Laviron's own number for that couple; the cycle relations give the others from his two
E° and the pKa.

**Load it.** *2e⁻/2H⁺ square — Laviron 1983–84, quinone*. The file is the nine-member scheme
less QH⁺ and QH₂²⁺, whose pKa (−7 adopted, and below −10) make them absent at any pH ≥ 0
(Laviron neglects them for pH 0–7) and lie outside what water can show: kept in, they would
raise the chemical-sense warnings of
[3.2](03_simulate.md#chemical-sense-warnings-in-square-schemes). Seven species, four
Nernstian couples, four fast protonations; potentials against NHE, declared as SHE, so the
app converts them into your working reference. Set the pH in the builder to move along the
line.

**What the test checks.** The midpoint of a CV at 0.1 V/s against Laviron's closed form
E° = ½(E_r1 + E_r2) at pH 0, 3, 7, 10.3, 10.95, 13 and 14, within 1 mV (simulated within
0.45 mV); the slopes −59.16, −29.58 and −0.29 mV/pH between those rows (the last tends to
0); and Laviron's measured line, 0.700 V at pH 0, within 10 mV: his own constants give
0.692 V there, 8 mV below the line he calls in good agreement. No warning from the
chemical-sense check at any of these pH. Above pH 10 the closed form is theory: Laviron
notes OH⁻ addition to the quinone there.

**Source.** Laviron (1983): Fig. 1; cycle relations eqs. 18–21, p. 18; eqs. 81–82,
p. 30. Laviron (1984): eq. 11, p. 215; constants pp. 216–218; eqs. 18–19, p. 218,
where "pKa3 = −1" is a misprint for −7.

<!-- case-tables:laviron1984_quinone:begin (generated from case.yaml by literature.case_tables: run `python -m echemlab.literature` after editing the case, never by hand) -->
**Scheme** (every reaction of `case.yaml`, as its `network:` writes it):

```text
ET1  Q + e⁻ ⇌ Q_rad       Nernstian
ET2  Q_rad + e⁻ ⇌ Q2m     Nernstian
ET3  QH + e⁻ ⇌ QHm        Nernstian
ET4  QH2_rad + e⁻ ⇌ QH2   Nernstian
C1   Q_rad + H⁺ ⇌ QH      fast: at equilibrium
C2   Q2m + H⁺ ⇌ QHm       fast: at equilibrium
C3   QH + H⁺ ⇌ QH2_rad    fast: at equilibrium
C4   QHm + H⁺ ⇌ QH2       fast: at equilibrium
```

**Parameters** (printed in the paper, inferred from it, or chosen):

| Parameter | Value | Unit | Source |
|---|---|---|---|
| `D.Q` | 1e-05 | cm²/s | chosen: equal, as the theory takes them (1983 p. 16) |
| `c.Q` | 1 | mM | chosen: 1 mM |
| `D.Q_rad` | 1e-05 | cm²/s | chosen: equal, as the theory takes them (1983 p. 16) |
| `c.Q_rad` | 0 | mM | chosen: none in the bulk |
| `D.Q2m` | 1e-05 | cm²/s | chosen: equal, as the theory takes them (1983 p. 16) |
| `c.Q2m` | 0 | mM | chosen: none in the bulk |
| `D.QH` | 1e-05 | cm²/s | chosen: equal, as the theory takes them (1983 p. 16) |
| `c.QH` | 0 | mM | chosen: none in the bulk |
| `D.QHm` | 1e-05 | cm²/s | chosen: equal, as the theory takes them (1983 p. 16) |
| `c.QHm` | 0 | mM | chosen: none in the bulk |
| `D.QH2_rad` | 1e-05 | cm²/s | chosen: equal, as the theory takes them (1983 p. 16) |
| `c.QH2_rad` | 0 | mM | chosen: none in the bulk |
| `D.QH2` | 1e-05 | cm²/s | chosen: equal, as the theory takes them (1983 p. 16) |
| `c.QH2` | 0 | mM | chosen: none in the bulk |
| `pH` | 7 | – | chosen: the file's pH; each row sets its own |
| `ET1.E0` | 0.0993312185 | V | inferred: E3° = E2° − 59.16 mV·(pKa4 − pKa3), 1983 eq. 19, with E2° = 0.756 V (1984 p. 218); printed 0.099 V (p. 216) |
| `ET2.E0` | 0.0271367473 | V | inferred: E6° = E5° − 59.16 mV·(pKa6 − pKa4), 1983 eq. 21 |
| `ET3.E0` | 0.459 | V | printed: E5° = 0.459 V vs NHE, 1984 p. 218 |
| `ET4.E0` | 1.100878944 | V | inferred: E4° = E5° + 59.16 mV·(pKa5 − pKa2), 1983 eq. 20 |
| `C1.k` | 1e+10 | M⁻¹ s⁻¹ | chosen: plays no part while the step is fast (at equilibrium) |
| `C1.pKa` | 4.1 | – | printed: pKa4 = 4.1, 1984 p. 216 |
| `C2.k` | 1e+10 | M⁻¹ s⁻¹ | chosen: plays no part while the step is fast (at equilibrium) |
| `C2.pKa` | 11.4 | – | printed: pKa6 = 11.4, 1984 p. 216 |
| `C3.k` | 1e+10 | M⁻¹ s⁻¹ | chosen: plays no part while the step is fast (at equilibrium) |
| `C3.pKa` | -1 | – | printed: pKa2 = −1 adopted, 1984 p. 216 |
| `C4.k` | 1e+10 | M⁻¹ s⁻¹ | chosen: plays no part while the step is fast (at equilibrium) |
| `C4.pKa` | 9.85 | – | printed: pKa5 = 9.85, 1984 p. 216 |

The target rows set: `pH`.
<!-- case-tables:laviron1984_quinone:end -->

## 8.11 Frumkin interactions in an adsorbed layer: Laviron 1974

**What it is.** A reversible couple with both forms adsorbed, a closed layer, and
interactions between the adsorbed molecules (a Frumkin isotherm). Laviron's closed forms
give the peak's height, width and position from two numbers: νGθ_T, the net interaction,
and (a_R − a_O)νθ_T, the difference between the two forms.

**What it teaches.** Why a surface peak can be taller and narrower than the ideal
90.6/n mV (attraction, νGθ_T > 0), or broader and flatter (repulsion), and why it can sit
away from E⁰′ with no change of shape (a_R ≠ a_O). echem-lab writes the interactions as
Laviron and Roullier do ([chapter 10](10_surface_models.md)): νGθ_T = λ − γ − μ + β and
(a_R − a_O)νθ_T = λ − γ + μ − β.

**Load it.** *Layer, Frumkin — Laviron 1974*: the surface form, νGθ_T = 1 (λ = β = 0.5), CV
±0.5 V at 0.1 V/s.

**What the test checks.** Ψ_p = (4 − 2νGθ_T)⁻¹ (eq. 15) and the width at half height
(eqs. 18–19) at νGθ_T = −1, 0, 1 and 1.5 (Ψ_p 0.1667 to 1; width 145.8 to 15.0 mV), and
eq. 16's shift of RT/F = 25.69 mV: within 0.001, 0.2 mV and 0.1 mV (simulated within
1e-5 and 0.001 mV). The same closed forms the surface tests have checked since 1.0; the
case packages them. It is theory: Laviron's own experiments (methylene blue) are a
re-reading of earlier data, with no table to reproduce.

**Source.** Laviron (1974): eqs. 13–16, p. 397; eqs. 17–19 and Fig. 2, p. 398.

<!-- case-tables:laviron1974_frumkin:begin (generated from case.yaml by literature.case_tables: run `python -m echemlab.literature` after editing the case, never by hand) -->
**Scheme** (every reaction of `case.yaml`, as its `network:` writes it):

```text
ET1  S1 + e⁻ ⇌ S0   Nernstian, adsorbed
```

**Parameters** (printed in the paper, inferred from it, or chosen):

| Parameter | Value | Unit | Source |
|---|---|---|---|
| `ET1.E0` | 0 | V | chosen: potentials from E⁰′ (b_O = b_R, so E_p = E⁰′ without a shift) |
| `S.Gamma` | 1e-10 | mol/cm² | chosen: Ψ is dimensionless (eq. 13); 1e-10 mol/cm², about a monolayer |
| `S.beta` | 0.5 | – | chosen: half of g = νGθ_T = 1 (Laviron–Roullier β); rows set their own |
| `S.gamma` | 0 | – | chosen: 0 |
| `S.lambda` | 0.5 | – | chosen: half of g = νGθ_T = 1 (Laviron–Roullier λ); rows set their own |
| `S.mu` | 0 | – | chosen: 0; the shift row sets μ = 0.5 |

The target rows set: `S.beta`, `S.lambda`, `S.mu`.
<!-- case-tables:laviron1974_frumkin:end -->

## 8.12 Two electrons in a row, EE: Polcyn & Shain 1966

**What it is.** A + e⁻ ⇌ B, B + e⁻ ⇌ C, both reversible, all three species in solution:
how the voltammogram changes with ΔE⁰ = E⁰₂ − E⁰₁. The file is the paper's own system,
Cu(II) → Cu(I) → Cu(Hg) in 1 M ammonia/ammonium chloride, E⁰ −0.24 and −0.50 V vs SCE.

**What it teaches.** Two separate one-electron waves when the second electron is much harder
to add; one broad wave as the two meet; a two-electron wave, 2^3/2 times as tall and half as
wide, when it is easier. And the statistical case (Flanagan et al., 1978): two identical,
independent centres have ΔE⁰ = −(RT/F) ln 4 = −35.6 mV, and their CV is exactly a
one-electron wave carrying twice the current. A CV that looks like one electron does not
prove one electron.

**Load it.** *EE — Polcyn & Shain 1966*: the builder's network, potentials vs SCE (converted
into your working reference), CV from −0.11 to −0.75 V at 1.16 V/s (Fig. 6 of the paper).
The EE template in the sidebar is the same scheme written as two quasi-reversible
oxidations, with illustrative constants: replace them with your own.

**What the test checks.** Copper: the forward peaks 258 ± 5 mV apart (p. 375; simulated
257.8 mV). ΔE⁰ = −180 mV: the first wave is the one-electron wave, E_p − E⁰ = −28.5 mV and
√πχ_p = 0.4463, within 1 mV and 0.01 (simulated −29.3 mV and 0.449: the second wave's foot
under the first; the paper measures the second wave on the first one's descending branch).
ΔE⁰ = 0: E_p − E⁰ "about 21 mV" (simulated 20.3). The statistical ΔE⁰: E_p 46.3 mV below
E⁰₁, √πχ_p 0.8926 (twice 0.4463) and nΔE_p 58 mV (simulated 46.30 mV, 0.8926, 57.3 mV).
ΔE⁰ = +300 mV: the two-electron wave, 14.25 mV before the mean E⁰, √πχ_p 1.2623
(simulated 14.26 mV and 1.2612).

**Choices.** D is not printed: one D for every species, as the theory takes it. The drop's
area is not printed (a planar 1 mm² here; at 1.16 V/s the paper calls the spherical
correction negligible). Cu(Hg) dissolves in the mercury; here, as in the theory, C is a
solution species. No comproportionation step: with equal D it leaves reversible CVs
unchanged.

**Source.** Polcyn & Shain (1966): pp. 371, 373–375, Figs. 2 and 6. Flanagan et al. (1978):
eq. 5, p. 4249; eq. 9, p. 4250.

<!-- case-tables:polcyn_shain1966_ee:begin (generated from case.yaml by literature.case_tables: run `python -m echemlab.literature` after editing the case, never by hand) -->
**Scheme** (every reaction of `case.yaml`, as its `network:` writes it):

```text
ET1  A + e⁻ ⇌ B   Nernstian
ET2  B + e⁻ ⇌ C   Nernstian
```

**Parameters** (printed in the paper, inferred from it, or chosen):

| Parameter | Value | Unit | Source |
|---|---|---|---|
| `D.A` | 1e-05 | cm²/s | chosen: one D for every species, as the theory (eqs. 17–19); not printed |
| `c.A` | 2.5 | mM | printed: 2.5 × 10⁻³ M Cu(II), Figs. 5–6 and Table IV, p. 374 |
| `D.B` | 1e-05 | cm²/s | chosen: one D for every species, as the theory (eqs. 17–19); not printed |
| `c.B` | 0 | mM | chosen: none in the bulk |
| `D.C` | 1e-05 | cm²/s | chosen: one D for every species, as the theory (eqs. 17–19); not printed |
| `c.C` | 0 | mM | chosen: none in the bulk |
| `ET1.E0` | -0.24 | V | printed: E_1/2 of Cu(II)/Cu(I), −0.24 V vs SCE (Lingane), p. 374; rows set their own |
| `ET2.E0` | -0.5 | V | printed: E_1/2 of Cu(I)/Cu(Hg), −0.50 V vs SCE, p. 374; rows set ΔE⁰ |

The target rows set: `ET1.E0`, `ET2.E0`.
<!-- case-tables:polcyn_shain1966_ee:end -->

## 8.13 Glucose oxidase with a ferrocene mediator: Bourdillon et al. 1993

**What it is.** A biosensor's chemistry: the mediator P (a ferrocene) is oxidised at the
electrode to Q, and glucose oxidase, kept reduced by glucose, returns Q to P. With glucose
in large excess and little mediator, the enzyme's whole cycle acts on Q as one first-order
step, k′ = 2k₃C_E⁰: an EC′ (8.7).

**What it teaches.** How the catalytic plateau, i = FSC_P⁰√(D·2k₃C_E⁰), measures an
enzyme's rate constant, and that it does not depend on scan rate. Bourdillon and
co-workers read k₃ against pH for several mediators; each row of the case is one of their
k₃, and the plateau gives it back.

**Load it.** *EC′ enzymatic — Bourdillon 1993, GOx*: ferrocenemethanol (E⁰ 0.190 V vs SCE),
10 µM, D 7 × 10⁻⁶ cm²/s, k′ for pH 7 (k₃ = 6 × 10⁶ M⁻¹ s⁻¹) with the 2.7 µM enzyme of Fig.
1, CV at 0.08 V/s from −0.1 to 0.9 V vs SCE.

**What the test checks.** Without enzyme, the mediator's reversible wave, 0.4463 (the
paper's 0.446). Then nine printed k₃, three mediators, pH 4.25 to 8.4: the current
function at the end of the sweep equals √λ, λ = 2k₃C_E⁰RT/(Fv) (eq. VIII at σ → 0),
within 0.003 (simulated within 0.0005, and 0.0019 at the slowest, λ = 0.095, where the
plateau is not quite reached). No warning from the chemical-sense check
([3.2](03_simulate.md#chemical-sense-warnings-in-square-schemes)): the model has no pH.

**What it cannot do.** The paper's full analysis, eq. I with σ > 0, has a reductive
half-reaction that saturates in glucose (Michaelis–Menten, ping-pong) and reoxidises the
enzyme in two one-electron steps through the semiquinone. echem-lab has no Michaelis–Menten
step, and a second-order step takes at most one product, so neither is expressible; Table II
(k₁, k₂) and the σ > 0 working curves of Fig. 2 have no case. Section 8.15 lists it for
echem-lab 2.1.

**Source.** Bourdillon et al. (1993): eq. I and its first-order limit, p. 3; eqs.
II, III, VIII, p. 4; Table I and Fig. 3, p. 5; Figs. 4–5, p. 6. The article starts on
p. 2 (p. 1 is an editorial).

<!-- case-tables:bourdillon1993_gox:begin (generated from case.yaml by literature.case_tables: run `python -m echemlab.literature` after editing the case, never by hand) -->
**Scheme** (every reaction of `case.yaml`, as its `network:` writes it):

```text
ET1  Q + e⁻ ⇌ P   Nernstian
C1   Q → P
```

**Parameters** (printed in the paper, inferred from it, or chosen):

| Parameter | Value | Unit | Source |
|---|---|---|---|
| `D.Q` | 7e-06 | cm²/s | printed: "around 7 × 10⁻⁶ cm² s⁻¹" for the ferrocenes, p. 4 |
| `c.Q` | 0 | mM | chosen: none in the bulk (P is the reduced form, p. 2) |
| `D.P` | 7e-06 | cm²/s | printed: "around 7 × 10⁻⁶ cm² s⁻¹" for the ferrocenes, p. 4 |
| `c.P` | 0.01 | mM | chosen: 10 µM, within the paper's C_P⁰ = 2.5–100 µM (p. 4) |
| `ET1.E0` | 0.19 | V | printed: ferrocenemethanol 0.190 V vs SCE, Table I p. 5; rows set their mediator's |
| `C1.k` | 32.4 | s⁻¹ | inferred: 2k₃C_E⁰ (p. 3) with k₃ = 6.0 × 10⁶ M⁻¹ s⁻¹ (ferrocenemethanol, pH 7, Fig. 3 caption p. 5) and C_E⁰ = 2.7 µM (Fig. 1, p. 3); rows set their own |

The target rows set: `C1.k`, `ET1.E0`.
<!-- case-tables:bourdillon1993_gox:end -->

## 8.14 Dopamine, the quinone's cyclization against pH: Young & Babbitt 1983

Dopamine's o-quinone closes to leucodopaminechrome only through its free amine, so the
observed rate falls about ten-fold per pH unit below the amine's pKa. The case gates the
step by that fraction, with the paper's kc (25.6 s⁻¹, 25 °C; Young & Babbitt, 1983, Table
IV, p. 564) and the pKa it pairs with (9.58; Young & Babbitt, 1983, p. 564), and checks the
observed rate against the paper's observed rates (Young & Babbitt, 1983, Table III, p. 564).
Both E⁰ are inferred from peak midpoints: the paper prints none. The Dopamine template
carries the same values. Details:
`examples/literature/young_babbitt1983_dopamine/README.md`.

<!-- case-tables:young_babbitt1983_dopamine:begin (generated from case.yaml by literature.case_tables: run `python -m echemlab.literature` after editing the case, never by hand) -->
**Scheme** (every reaction of `case.yaml`, as its `network:` writes it):

```text
ET1  DAQ + 2e⁻ + 2H⁺ ⇌ DA     Nernstian
ET2  DAC + 2e⁻ + 2H⁺ ⇌ LDAC   Nernstian
C1   DAQ → LDAC
```

**Parameters** (printed in the paper, inferred from it, or chosen):

| Parameter | Value | Unit | Source |
|---|---|---|---|
| `D.DA` | 5.4e-06 | cm²/s | printed: 0.54e-5 cm²/s, chronoamperometry in 1 M HClO₄, 25 °C, p. 562 |
| `c.DA` | 1 | mM | inferred: 1 mM, as printed for 1b in 1 M HClO₄ (p. 562); the paper's i_pa for dopamine (114.8 µA, p. 562) is reproduced with 1.0 mM |
| `D.DAQ` | 5.4e-06 | cm²/s | chosen: equal to dopamine's (none measured) |
| `c.DAQ` | 0 | mM | chosen: none in the bulk |
| `D.LDAC` | 5.4e-06 | cm²/s | chosen: equal to dopamine's (none measured) |
| `c.LDAC` | 0 | mM | chosen: none in the bulk |
| `D.DAC` | 5.4e-06 | cm²/s | chosen: equal to dopamine's (none measured) |
| `c.DAC` | 0 | mM | chosen: none in the bulk |
| `pH` | 7.01 | – | chosen: the file's pH (7.01, a Table III row); each row sets its own |
| `ET1.E0` | 0.594496 | V | inferred: peak midpoint in 1 M HClO₄, (0.648 + 0.470)/2 = 0.559 V vs SCE at pH 0.60 (p. 562), to pH 0 by 59.16 mV/pH |
| `ET2.E0` | 0.172878 | V | inferred: peaks B/B′ read off Fig. 4 (p. 563, pH 6.81), −0.23 V vs SCE, to pH 0 by 59.16 mV/pH (assumed) |
| `C1.k` | 25.6 | s⁻¹ | printed: kc = 25.6 s⁻¹ at 25 °C, Table IV, p. 564 |
| `C1.pKa` | 9.58 | – | printed: 9.58, titration of the 3,4-dimethoxy analogue of dopamine, taken as the microscopic Ka of the quinone's ammonium, p. 564 |

The target rows set: `pH`.
<!-- case-tables:young_babbitt1983_dopamine:end -->

## 8.15 Not yet a case

- **Quinones in unbuffered solution** (Quan et al., 2007, context only): the pH at the
  electrode moves with the current there, and echem-lab holds the pH fixed (protons are not
  a diffusing species). Not modelled.
- **The quinone kinetics** of Laviron (1984): k_h against pH from Vetter's Tafel plots on
  Pt, figures, not printed CV data; 8.10 uses the paper's equilibrium constants only.
- **ECE against DISP** (Mastragostino et al., 1968; Amatore & Savéant, 1977): their LSV
  relationships are curves, not tables; the DISP case above covers DISP2, and DISP1 is
  tested against its derived limit.
- **Glucose oxidase beyond the first-order limit** (Bourdillon et al., 1993, eq. I with
  σ > 0, Table II): needs a saturable (Michaelis–Menten) step and second-order steps with
  two products. 2.1.
- **The descending-branch baseline** of Polcyn & Shain's (1966) peak ratios (I/II 1.00 ±
  0.04): each wave measured on the extrapolated decay of the one before; not a reading
  echem-lab has.

## References

Amatore, C.; Savéant, J.-M. (1977). ECE and disproportionation. Part V. Stationary state general solution. Application to linear sweep voltammetry. *J. Electroanal. Chem.* 85, 27–46. [doi:10.1016/S0022-0728(77)80150-2](https://doi.org/10.1016/S0022-0728%2877%2980150-2)

Andrieux, C. P.; Nadjo, L.; Savéant, J.-M. (1970). Electrodimerization. I. One-electron irreversible dimerization. Diagnostic criteria and rate determination procedures for voltammetric studies. *J. Electroanal. Chem.* 26, 147–186. [doi:10.1016/S0022-0728(70)80072-9](https://doi.org/10.1016/S0022-0728%2870%2980072-9)

Bard, A. J.; Faulkner, L. R.; White, H. S. (2022). *Electrochemical Methods: Fundamentals and Applications*, 3rd ed. Wiley. ISBN 9781119334064

Bourdillon, C.; Demaille, C.; Moiroux, J.; Savéant, J.-M. (1993). New insights into the enzymatic catalysis of the oxidation of glucose by native and recombinant glucose oxidase mediated by electrochemically generated one-electron redox cosubstrates. *J. Am. Chem. Soc.* 115, 2–10. [doi:10.1021/ja00054a001](https://doi.org/10.1021/ja00054a001)

Chidsey, C. E. D. (1991). Free energy and temperature dependence of electron transfer at the metal-electrolyte interface. *Science* 251, 919–922. [doi:10.1126/science.251.4996.919](https://doi.org/10.1126/science.251.4996.919). Erratum: *Science* 252, 631. [doi:10.1126/science.252.5006.631.c](https://doi.org/10.1126/science.252.5006.631.c)

Costentin, C.; Savéant, J.-M. (2014). Multielectron, multistep molecular catalysis of electrochemical reactions: benchmarking of homogeneous catalysts. *ChemElectroChem* 1, 1226–1236. [doi:10.1002/celc.201300263](https://doi.org/10.1002/celc.201300263)

Flanagan, J. B.; Margel, S.; Bard, A. J.; Anson, F. C. (1978). Electron transfer to and from molecules containing multiple, noninteracting redox centers. Electrochemical oxidation of poly(vinylferrocene). *J. Am. Chem. Soc.* 100, 4248–4253. [doi:10.1021/ja00481a040](https://doi.org/10.1021/ja00481a040)

Laviron, E. (1974). Surface linear potential sweep voltammetry. Equation of the peaks for a reversible reaction when interactions between the adsorbed molecules are taken into account. *J. Electroanal. Chem.* 52, 395–402. [doi:10.1016/S0022-0728(74)80449-3](https://doi.org/10.1016/S0022-0728%2874%2980449-3)

Laviron, E. (1983). Electrochemical reactions with protonations at equilibrium. Part VIII. The 2e, 2H⁺ reaction (nine-member square scheme) for a surface or for a heterogeneous reaction in the absence of disproportionation and dimerization reactions. *J. Electroanal. Chem.* 146, 15–36. [doi:10.1016/S0022-0728(83)80110-7](https://doi.org/10.1016/S0022-0728%2883%2980110-7)

Laviron, E. (1984). Electrochemical reactions with protonations at equilibrium. Part X. The kinetics of the p-benzoquinone/hydroquinone couple on a platinum electrode. *J. Electroanal. Chem.* 164, 213–227. [doi:10.1016/S0022-0728(84)80207-7](https://doi.org/10.1016/S0022-0728%2884%2980207-7)

Mastragostino, M.; Nadjo, L.; Savéant, J.-M. (1968). Disproportionation and ECE mechanisms. I. Theoretical analysis. Relationships for linear sweep voltammetry. *Electrochim. Acta* 13, 721–749. [doi:10.1016/0013-4686(68)85007-8](https://doi.org/10.1016/0013-4686%2868%2985007-8)

Miles, A. B.; Compton, R. G. (2000). Simulation of square-wave voltammetry: EC and ECE electrode processes. *J. Phys. Chem. B* 104, 5331–5342. [doi:10.1021/jp0006882](https://doi.org/10.1021/jp0006882)

Nadjo, L.; Savéant, J.-M. (1973). Linear sweep voltammetry: kinetic control by charge transfer and/or secondary chemical reactions. I. Formal kinetics. *J. Electroanal. Chem.* 48, 113–145. [doi:10.1016/S0022-0728(73)80300-6](https://doi.org/10.1016/S0022-0728%2873%2980300-6)

Nicholson, R. S.; Shain, I. (1964). Theory of stationary electrode polarography. Single scan and cyclic methods applied to reversible, irreversible, and kinetic systems. *Anal. Chem.* 36, 706–723; correction *Anal. Chem.* 36, 1212. [doi:10.1021/ac60210a007](https://doi.org/10.1021/ac60210a007); correction [doi:10.1021/ac60213a053](https://doi.org/10.1021/ac60213a053)

Nicholson, R. S. (1965). Theory and application of cyclic voltammetry for measurement of electrode reaction kinetics. *Anal. Chem.* 37, 1351–1355. [doi:10.1021/ac60230a016](https://doi.org/10.1021/ac60230a016)

Nicholson, R. S. (1966). Semiempirical procedure for measuring with stationary electrode polarography rates of chemical reactions involving the product of electron transfer. *Anal. Chem.* 38, 1406. [doi:10.1021/ac60242a030](https://doi.org/10.1021/ac60242a030)

Olmstead, M. L.; Hamilton, R. G.; Nicholson, R. S. (1969). Theory of cyclic voltammetry for a dimerization reaction initiated electrochemically. *Anal. Chem.* 41, 260–267. [doi:10.1021/ac60271a032](https://doi.org/10.1021/ac60271a032)

Olmstead, M. L.; Nicholson, R. S. (1969). Cyclic voltammetry theory for the disproportionation reaction and spherical diffusion. *Anal. Chem.* 41, 862–864. [doi:10.1021/ac60275a004](https://doi.org/10.1021/ac60275a004)

Polcyn, D. S.; Shain, I. (1966). Multistep charge transfers in stationary electrode polarography. *Anal. Chem.* 38, 370–375. [doi:10.1021/ac60235a002](https://doi.org/10.1021/ac60235a002)

Quan, M.; Sanchez, D.; Wasylkiw, M. F.; Smith, D. K. (2007). Voltammetry of quinones in unbuffered aqueous solution: reassessing the roles of proton transfer and hydrogen bonding in the aqueous electrochemistry of quinones. *J. Am. Chem. Soc.* 129, 12847–12856. [doi:10.1021/ja0743083](https://doi.org/10.1021/ja0743083)

Savéant, J.-M.; Su, K. B. (1984). Homogeneous redox catalysis of electrochemical reaction. Part VI. Zone diagram representation of the kinetic regimes. *J. Electroanal. Chem.* 171, 341–349. [doi:10.1016/0022-0728(84)80125-4](https://doi.org/10.1016/0022-0728%2884%2980125-4)

Young, T. E.; Babbitt, B. W. (1983). Electrochemical study of the oxidation of α-methyldopamine, α-methylnoradrenaline, and dopamine. *J. Org. Chem.* 48, 562–566. [doi:10.1021/jo00152a029](https://doi.org/10.1021/jo00152a029)
