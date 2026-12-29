# Redox catalysis, the zone diagram: Savéant & Su 1984

Source: Savéant, J.-M.; Su, K. B. *Homogeneous redox catalysis of electrochemical
reaction. Part VI. Zone diagram representation of the kinetic regimes.* J. Electroanal.
Chem. 171 (1984) 341–349, DOI 10.1016/0022-0728(84)80125-4. Table 1, p. 344; Fig. 1,
p. 343. Checked on the page renders.

Why this paper and not Costentin & Savéant 2014, sometimes cited for it: the EC′
zone diagram is here; the 2014 paper treats two-electron catalysis and catalytic Tafel
plots. The KT formulas in the text of p. 345 are misprinted; the case uses
Table 1.

P + e⁻ ⇌ Q, Q + A → P + B. One point deep inside three zones, each checked against its
closed form:

| Zone (log γ, log λ₁) | Target (Table 1) | Tolerance |
|---|---|---|
| D (−2.5, 0) | Ψ_p 0.446, ξ_p 1.11, ξ_p − ξ_p/2 2.20 | 0.003, 1 mV, 1 mV |
| KS (3, −1) | plateau (λ₁γ)^½ = 10, half-wave at E⁰ | 2 %, 2 mV |
| KT1 (1.8, 4.1) | Ψ_p 0.609γ, ξ_p 0.409 − ½ ln(λ₁/γ), ξ_p − ξ_p/2 1.41 | 3 %, 5 mV, 2 mV |

Measured: D within 0.0013, 0.02 mV and 0.09 mV; KS plateau 1.6 % low and
half-wave +0.8 mV (substrate depletion, the zone is drawn at 5 %); KT1 Ψ_p 2.7 % low,
E_p −1.4 mV, width +1.4 mV (the point is ~0.5 log unit from two boundaries).

K and KD have no closed form in the paper (Figs. 2, 3, curves only) and are not targets.

## Scheme and parameters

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
