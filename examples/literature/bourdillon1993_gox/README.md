# Glucose oxidase with a ferrocene mediator: Bourdillon et al. 1993

Source: Bourdillon, C.; Demaille, C.; Moiroux, J.; Savéant, J.-M. J. Am. Chem. Soc. 115
(1993) 2–10, DOI 10.1021/ja00054a001 (the article starts on p. 2; p. 1 is an editorial).
Eq. I and its first-order limit, p. 3; eqs. II, III, VIII, p. 4; Table I and Fig. 3
caption, p. 5; Figs. 4–5 captions, p. 6. Scan, read on the page renders.

The pseudo-first-order (σ → 0) limit: the mediator P − e⁻ ⇌ Q at the electrode, and the
enzyme's whole cycle as one first-order step Q → P, k′ = 2k₃C_E⁰ (p. 3). Each row is one
printed k₃ at Fig. 1's C_E⁰ = 2.7 µM and v = 0.08 V/s; its target is the paper's plateau,
i/(FSC_P⁰√(DFv/RT)) = λ^½, λ = 2k₃C_E⁰RT/(Fv) (eq. VIII at σ → 0).

| Target | Printed | Simulated | Tolerance |
|---|---|---|---|
| No enzyme: the mediator's wave, √πχ_p (p. 4) | 0.446 | 0.4463 | 0.002 |
| Ferrocenemethanol, k₃ at pH 4.25, 6.0, 7.0, 8.4 (Fig. 3) | λ^½ 0.3484 … 4.5619 | within 0.0005 | 0.003 |
| Ferrocenecarboxylate, pH 5.6, 7.85 (Fig. 4) | 0.3088, 0.6177 | +0.0019, 0.0000 | 0.003 |
| (Dimethylammonio)methylferrocene, pH 5.0, 6.0, 7.0 (Fig. 5) | 0.9766 … 4.1644 | within 0.0001 | 0.003 |

0.003 in the current function is at most 2 % in k₃ (at λ = 0.095, the slowest row, where
the end of the sweep is still 0.6 % above the plateau). No chemical-sense warning: the
model has no pH (the pH enters through each row's k₃).

**Not expressible (2.1):** the full eq. I with σ > 0, a reductive half-reaction that
saturates in glucose (Michaelis–Menten, ping-pong), and the enzyme's two one-electron
steps through the semiquinone (second-order steps with two products). Table II and the
σ > 0 working curves of Fig. 2 have no case.

## Scheme and parameters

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
