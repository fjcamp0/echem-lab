# Frumkin interactions in an adsorbed layer: Laviron 1974

Source: Laviron, E. J. Electroanal. Chem. 52 (1974) 395–402, DOI
10.1016/S0022-0728(74)80449-3. Eqs. 13–16, p. 397; eqs. 17–19 and Fig. 2, p. 398. Checked
on the page renders.

A reversible couple, both forms adsorbed (a closed, Nernstian layer), with Frumkin
interactions. echem-lab's Laviron–Roullier coefficients: νGθ_T = λ − γ − μ + β, and the
shift term (a_R − a_O)νθ_T = λ − γ + μ − β. Each row sets its νGθ_T (λ = β = g/2) or the
shift (λ = μ = 0.5). Theory only: the targets are the paper's closed forms at 25 °C.

| Target | Printed (closed form) | Simulated | Tolerance |
|---|---|---|---|
| eq. 15, Ψ_p at νGθ_T −1, 0, 1, 1.5 | 0.16667, 0.25, 0.5, 1 | within 1e-5 | 0.001 |
| eqs. 18–19, nδ at the same | 145.833, 90.579, 38.005, 14.984 mV | within 0.001 mV | 0.2 mV |
| eq. 16, E_p − E⁰′ at (a_R − a_O)νθ_T = 1, G = 0 | 25.693 mV | 25.6926 mV | 0.1 mV |

The suite has checked the same closed forms since 1.0
(`tests/test_surface.py::test_frumkin_peak_height_and_width`, `::test_frumkin_shift`); the
case packages them for the selector and the manual (ch. 8.11).

## Scheme and parameters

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
