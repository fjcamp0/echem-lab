# DISP: disproportionation after electron transfer (Olmstead & Nicholson 1969)

Sources:
- Olmstead, M. L.; Nicholson, R. S. *Cyclic voltammetry theory for the disproportionation
  reaction and spherical diffusion.* Anal. Chem. 41 (1969) 862–864, DOI
  10.1021/ac60275a004. Scheme (I) and eqs. 2–3, 7, p. 862; Table III, p. 864, column ρ = 0.
- The DISP scheme and DISP1/DISP2: Bard, Faulkner & White, *Electrochemical Methods*, 3rd
  ed. (Wiley, 2022), §13.3.7, eqs. 13.3.38–13.3.41 (p. 576) and pp. 581–582.

Both checked on the page renders.

`case.yaml` is echem-lab's DISP scheme (A + e⁻ ⇌ B, B ⇌ C, B + C → A + D) in its DISP2
regime: B ⇌ C at equilibrium (K = 10⁻³, k_b = 10⁷ s⁻¹), B + C → A + D rate-determining.
Then B is lost at 2k_dK[B]², the paper's 2R → O + Z with k₂ = 2k_dK = 1000 M⁻¹ s⁻¹; the
scan rate sets each printed ψ = k₂C*/a.

**k₂ is read by loss of B.** The paper does not define it; with that reading every row of
Table III is reproduced within 0.11 mV and 0.001 in √πχ_p, with the rate of reaction it
misses by up to 6.6 mV and 0.06 (measured, direct 2R → O + Z on the native core).
That is the same convention as Olmstead, Hamilton & Nicholson's dimerization paper.

What the test checks: √πχ_p and n(E⁰ − E_p) at the seven printed ψ, 0.005 to 24, within
0.004 and 1 mV.

## Scheme and parameters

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
