# Quinone 2e⁻/2H⁺: apparent E⁰′ against pH (Laviron 1983-84)

Sources:
- Laviron, E. *Electrochemical reactions with protonations at equilibrium. Part VIII. The
  2e, 2H⁺ reaction (nine-member square scheme) …* J. Electroanal. Chem. 146 (1983) 15–36,
  DOI 10.1016/S0022-0728(83)80110-7: the scheme, the cycle relations (eqs. 18–21, p. 18),
  E_r1 and E_r2 (eqs. 81–82, p. 30).
- Laviron, E. *Part X. The kinetics of the p-benzoquinone/hydroquinone couple on a platinum
  electrode.* J. Electroanal. Chem. 164 (1984) 213–227, DOI 10.1016/S0022-0728(84)80207-7:
  the constants (pp. 216–218), E° = 0.5(E_r1 + E_r2) (eq. 11, p. 215), eqs. 18–19 (p. 218).

Both read on page renders (the PDFs are scans whose OCR garbles the maths). The misprint on
p. 218 is "pKa3 = −1" for −7.

**What is built.** Laviron's nine-member square scheme less its two cations, QH⁺ and
QH₂²⁺: their pKa (−7 adopted, and "probably less than −10") keep them below 10⁻⁷ of their
family at any pH ≥ 0, Laviron neglects their terms for pH 0–7, and both pKa are outside the
−2…16 that water can show, so echem-lab's chemical-sense check would flag them. Seven
species remain, four Nernstian couples and four protonations at equilibrium (fast, lumped).
The two squares left close by the cycle relations: E3°, E6° and E4° are inferred from
E2° = 0.756 V, E5° = 0.459 V and the pKa, and written to 0.1 nV so they close.

**Chosen:** D = 10⁻⁵ cm²/s for all (the theory takes equal D), c = 1 mM of Q, a planar
1 mm² electrode, a CV from +1.0 to −0.3 V at 0.1 V/s, and the protonations' k (10¹⁰ M⁻¹ s⁻¹),
which play no part while the steps are fast.

What the test checks: the CV's midpoint (E_pa + E_pc)/2 against Laviron's closed form for
E° at pH 0, 3, 7, 10.3, 10.95, 13 and 14 within 1 mV (simulated within 0.45 mV); the
slopes −59.16 mV/pH (pH 0–7), −29.58 (pH 10.3–10.95, symmetric about the midpoint of pKa5
and pKa6) and −0.29 (pH 13–14, tending to 0); and Laviron's measured line, 0.700 V at pH 0,
within 10 mV: his own constants give 691.8 mV, 8.2 mV below it.

## Scheme and parameters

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
