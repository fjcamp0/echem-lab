# EC: Nicholson & Shain 1964, Case VI

Source: Nicholson, R. S.; Shain, I. Anal. Chem. 36 (1964) 706–723, DOI
10.1021/ac60210a007 (correction p. 1212 concerns eq. 87 only). Table X and Table XI,
p. 719; eq. 83, p. 718. Checked on the page renders.

O + e⁻ ⇌ R followed by R → Z, in the quick form's EC. Dimensionless theory: each row of
`case.yaml` sets k_f to reach a printed k_f/a or k_fτ at 0.1 V/s.

| Target | Printed | Simulated | Tolerance |
|---|---|---|---|
| Table X, E_p at k_f/a 0.05 … 10 | −27.7 … +9.8 mV | within 0.4 mV | 1 mV |
| Table XI, i_a/i_c at k_fτ 0.066 … 1.05 | 0.937 … 0.486 | within 0.011 | 0.02 |

Table XI measures the anodic peak from the extended cathodic curve; the case reads it with
Nicholson's 1966 algebraic ratio (Nicholson, Anal. Chem. 38 (1966) 1406, good to 1–2 %), which is
what echem-lab's peak tables report. Only the rows inside that formula's validated range,
k_fτ 0.05–1.25, are targets.

## Scheme and parameters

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
