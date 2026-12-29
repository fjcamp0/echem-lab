# EC₂, radical dimerization: Olmstead 1969 and Andrieux 1970

Sources:
- Olmstead, M. L.; Hamilton, R. G.; Nicholson, R. S. Anal. Chem. 41 (1969) 260–267,
  DOI 10.1021/ac60271a032. Table II, p. 263, column ρ = 0 (planar).
- Andrieux, C. P.; Nadjo, L.; Savéant, J.-M. J. Electroanal. Chem. 26 (1970) 147–186,
  DOI 10.1016/S0022-0728(70)80072-9. Pure-kinetic peak, pp. 160–161; zone limits, p. 166.

Both checked on the page renders. Andrieux's printed E_p has a misprint in its second term;
the case uses the corrected form, which reproduces his −0.058 V at 25 °C.

The theory is dimensionless: `case.yaml` fixes k₂ = 1000 M⁻¹ s⁻¹ and C* = 1 mM and reaches
each printed ψ = k₂C*/a by the scan rate (ψ = RT/(Fv)). **k₂ is the papers' rate constant,
defined by the loss of B** (−d[B]/dt = k₂[B]²); the file says `rate_convention: loss` and
echem-lab reads it as the rate of reaction, k = k₂/2 = 500 M⁻¹ s⁻¹.

What the test checks: √πχ_p of Table II at ψ = 0.005, 0.1, 1, 6, 24, and n(E⁰ − E_p)
where printed (ψ = 0.005, 1, 6) (simulated within 0.0006 and 0.07 mV); Andrieux's closed form E_p − E⁰ = (RT/F)[⅓ ln(2λ/3)
− 0.902] at λ = 24, 100, 1000 and ψ_p → 0.527; and the slopes, −19.7 mV per decade of v and
+19.7 mV per decade of C⁰ (simulated ∓19.87 between λ = 100 and 1000).

## Scheme and parameters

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
