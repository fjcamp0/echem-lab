# Marcus–Hush–Chidsey kinetics on a ferrocene monolayer: Chidsey 1991

Source: Chidsey, C. E. D. *Free energy and temperature dependence of electron transfer at
the metal-electrolyte interface.* Science 251 (1991) 919–922, DOI
10.1126/science.251.4996.919; erratum Science 252 (1991) 631 (eq. 8, Fig. 3B axis). The fit
on p. 921; three rate constants in the Fig. 3 caption, p. 920. Checked on the page renders.
Fig. 4A (the measured points and the λ = 0.85 eV curve) is plotted, not printed as numbers,
and is not used.

`case.yaml` is the monolayer as a surface model with Marcus–Hush–Chidsey kinetics,
λ = 0.85 eV and k_s = 1.30134 s⁻¹ (the printed υρ = 6.73 × 10⁴ s⁻¹ eV⁻¹ in echem-lab's
normalisation). The three rate constants of the Fig. 3 caption are measured as the paper
did, on a simulated potential step of the layer (the decay rate of the current), and
compared with the rate law k_f + k_b at their η, computed with the function the simulator
uses (`surface.marcus_log_kred`).

| Target | Rows | Simulated against printed | Tolerance |
|---|---|---|---|
| Rate constants of the Fig. 3 caption, rate law and simulated step | 3 | +0.048, −0.052, +0.078 decade (both) | 0.10 |

The caption's values are one sample's, the fit the paper's over four samples at 25 °C.

Γ is not printed; the file's 10⁻¹⁰ mol/cm² only scales a CV's current.

## Scheme and parameters

<!-- case-tables:chidsey1991_mhc:begin (generated from case.yaml by literature.case_tables: run `python -m echemlab.literature` after editing the case, never by hand) -->
**Scheme** (every reaction of `case.yaml`, as its `network:` writes it):

```text
ET1  S1 + e⁻ ⇌ S0   Marcus–Hush–Chidsey, adsorbed
```

**Parameters** (printed in the paper, inferred from it, or chosen):

| Parameter | Value | Unit | Source |
|---|---|---|---|
| `ET1.E0` | 0 | V | chosen: potentials from E⁰′ (the paper's η = E − E⁰′) |
| `ET1.ks` | 1.30134 | s⁻¹ | inferred: k_s of the printed fit λ = 0.85 eV, υρ = 6.73e4 s⁻¹ eV⁻¹ (p. 921) in echem-lab's normalisation; the paper rounds to 1.25 |
| `ET1.lambda_eV` | 0.85 | eV | printed: the 25 °C fit, p. 921 |
| `S.Gamma` | 1e-10 | mol/cm² | chosen: not printed; scales a CV's current, not the targets |

The target rows set: `eta_V`.
<!-- case-tables:chidsey1991_mhc:end -->
