# EC′, catalytic regeneration: Nicholson & Shain 1964, Case VII

Source: Nicholson, R. S.; Shain, I. Anal. Chem. 36 (1964) 706–723, DOI
10.1021/ac60210a007. Table XII and eq. 85, p. 720. Checked on the page renders.

O + e⁻ ⇌ R, R → O with a pseudo-first-order k_f (a substrate in excess), in the quick form's
EC′. Each row sets k_f to a printed k_f/a at 0.1 V/s.

| Target | Printed | Simulated | Tolerance |
|---|---|---|---|
| Table XII, E_p/2 at k_f/a 0.04 … 10 | 27.3 … 1.0 mV | within 0.31 mV | 1 mV |
| eq. 85, plateau √πχ = √(k_f/a) at k_f/a 1, 3.16, 10 | 1, 1.778, 3.162 | within 1e-4 | 1 % |

Up to k_f/a = 0.6 the half-peak potential is read on the wave's maximum (at 0.6 a shallow
one, as in the table). From k_f/a = 1 the wave only rises, and it is read at half the
plateau, which is how the paper defines it for large k_f/a (p. 720).

## Scheme and parameters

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
