# Two electrons in a row, EE: Polcyn & Shain 1966

Source: Polcyn, D. S.; Shain, I. Anal. Chem. 38 (1966) 370–375, DOI 10.1021/ac60235a002
(pp. 371, 373–375; Figs. 2 and 6). Statistical limit: Flanagan, J. B.; Margel, S.; Bard,
A. J.; Anson, F. C. J. Am. Chem. Soc. 100 (1978) 4248–4253, DOI 10.1021/ja00481a040 (eq. 5,
p. 4249; eq. 9 and the 58 mV, p. 4250). Both scans, read on the page renders.

A + e⁻ ⇌ B, B + e⁻ ⇌ C, both Nernstian, one D. The file is the paper's Cu(II) system
(E⁰ −0.24 and −0.50 V vs SCE, 2.5 mM, CV from −0.11 V at 1.16 V/s); the theory rows set
ΔE⁰ = E⁰₂ − E⁰₁ (negative: B harder to reduce, the paper's sign).

| Target | Printed | Simulated | Tolerance |
|---|---|---|---|
| Cu(II), forward peaks I–II (p. 375) | 258 ± 5 mV | 257.8 mV | 5 mV |
| ΔE⁰ = −180 mV, first wave: E_p − E⁰, √πχ_p (p. 373) | −28.5 mV, 0.4463 | −29.3 mV, 0.4492 | 1 mV, 0.01 |
| ΔE⁰ = 0: E_p − E⁰ (p. 371) | "about" −21 mV | −20.3 mV | 1 mV |
| ΔE⁰ = −(RT/F) ln 4: E_p − E⁰₁, √πχ_p, nΔE_p (Flanagan) | −46.30 mV, 0.8926, 58 mV | −46.30, 0.8926, 57.3 | 1 mV, 0.01, 1 mV |
| ΔE⁰ = +300 mV: E_p − E⁰₁ (mean E⁰ −14.25 mV, p. 371), √πχ_p = 2^3/2 × 0.4463 | 135.75 mV, 1.2623 | 135.74 mV, 1.2612 | 1 mV, 0.01 |

At ΔE⁰ = −180 mV the second wave's foot adds −0.8 mV and +0.6 % to the first (within
0.01 mV at −560 mV); the paper reads the second wave on the first one's descending branch,
which echem-lab does not do, so its I/II ratio of 1.00 ± 0.04 is not a target. D and the
drop's area are not printed (equal D, planar 1 mm² chosen). The EE template has the same
scheme (two quasi-reversible oxidations) with illustrative E⁰ (0.20 and 0.50 V), not this
paper's.

## Scheme and parameters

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
