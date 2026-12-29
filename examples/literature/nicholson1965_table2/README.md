# Nicholson 1965, Table II: k_s of Cd²⁺ from ΔE_p

Source: Nicholson, R. S. *Theory and application of cyclic voltammetry for measurement of
electrode reaction kinetics.* Anal. Chem. 37 (1965) 1351–1355, DOI 10.1021/ac60230a016.
Table II, p. 1354 (checked on the page render).

`case.yaml` is the reduction of Cd²⁺ at mercury as the paper models it: a quasi-reversible
two-electron couple, planar diffusion, four scan rates (48–120 V/s), each row at the paper's
own k_s. The test (`tests/test_literature_cases.py`) simulates each row and compares n·ΔE_p
with the printed value within 3 mV, a regression bound tighter than the experiment's own
error (ΔE_p read to ±2 mV, i.e. ±4 mV in n·ΔE_p; D inferred).

| v (V/s) | k_s (cm/s) | n·ΔE_p printed (mV) | simulated (mV) |
|---|---|---|---|
| 48 | 0.25 | 94 | 92.7 |
| 60 | 0.25 | 98 | 96.3 |
| 90 | 0.24 | 108 | 105.3 |
| 120 | 0.23 | 115 | 113.4 |

Choices the paper does not settle: D = 1.1 × 10⁻⁵ cm²/s is inferred from the table (the
paper used Okinaka's values, not printed); α = 0.5 is the working curve's, from which the
paper read ψ (its estimate for Cd, α = 0.25, gives 90.8, 94.5, 104.0, 113.1 mV: 1.9–4.0 mV
low); the potentials are measured from E⁰′, since E_1/2 of Cd is not printed.

## Scheme and parameters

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
