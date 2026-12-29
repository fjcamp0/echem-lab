# Dopamine: the quinone cyclizes through its free amine (Young & Babbitt 1983)

Source: Young, T. E.; Babbitt, B. W. *Electrochemical study of the oxidation of
α-methyldopamine, α-methylnoradrenaline, and dopamine.* J. Org. Chem. 48 (1983) 562–566,
DOI 10.1021/jo00152a029. Read on page renders.

**What is built.** Dopamine's ECE: DA ⇌ DAQ (2e⁻/2H⁺), DAQ → LDAC (the amine adds to the
ring, only when it is deprotonated), LDAC ⇌ DAC (2e⁻/2H⁺). The cyclization is gated by the
free-amine fraction of the quinone, with kc = 25.6 s⁻¹ (25 °C, Table IV) and pKa 9.58, the
value the paper uses for the quinone's ammonium. The two go together: the data fix
Ka·kc (not each separately). The gate reduces to the paper's eq. 1 below the pKa when the
deprotonation is fast. The paper names the sequence ECC (p. 563): its last step is the
homogeneous exchange DAQ + LDAC → DA + DAC (Scheme I, p. 565). The case oxidizes LDAC at the electrode
only (ECE), a choice; the rate targets do not depend on it, but a simulated
chronoamperogram would.

**Inferred:** both E⁰. The paper prints no E⁰′. DA/DAQ is the midpoint of the peaks in
1 M HClO₄ (0.648 and 0.470 V vs SCE, pH 0.60), where the quinone does not cyclize; LDAC/DAC
is the midpoint of peaks B and B′ read off Fig. 4 (p. 563, pH 6.81). Both are moved to pH 0 with
59.16 mV/pH.

**Chosen:** the D of dopamine (0.54e-5 cm²/s) for every species; both couples Nernstian
(no k⁰ in the paper); 0.37 cm² and 0.050 V/s, as the paper's; 1 mM (inferred: printed for
1b; Fig. 4 used 3.0 mM).

What the test checks: the observed cyclization rate against Table III at 25 °C, pH 6.33 to
7.26, within 0.15 in log₁₀ (the gate leaves out the paper's finite deprotonation rate,
which matters most at pH 7.26); and the CV's midpoint in 1 M HClO₄, a check of the file
rather than of the paper (the simulated separation is Nernstian, about 29 mV, not 178 mV).

The `Dopamine (2e⁻/2H⁺, cyclization)` template carries these values.

<!-- case-tables:young_babbitt1983_dopamine:begin (generated from case.yaml by literature.case_tables: run `python -m echemlab.literature` after editing the case, never by hand) -->
**Scheme** (every reaction of `case.yaml`, as its `network:` writes it):

```text
ET1  DAQ + 2e⁻ + 2H⁺ ⇌ DA     Nernstian
ET2  DAC + 2e⁻ + 2H⁺ ⇌ LDAC   Nernstian
C1   DAQ → LDAC
```

**Parameters** (printed in the paper, inferred from it, or chosen):

| Parameter | Value | Unit | Source |
|---|---|---|---|
| `D.DA` | 5.4e-06 | cm²/s | printed: 0.54e-5 cm²/s, chronoamperometry in 1 M HClO₄, 25 °C, p. 562 |
| `c.DA` | 1 | mM | inferred: 1 mM, as printed for 1b in 1 M HClO₄ (p. 562); the paper's i_pa for dopamine (114.8 µA, p. 562) is reproduced with 1.0 mM |
| `D.DAQ` | 5.4e-06 | cm²/s | chosen: equal to dopamine's (none measured) |
| `c.DAQ` | 0 | mM | chosen: none in the bulk |
| `D.LDAC` | 5.4e-06 | cm²/s | chosen: equal to dopamine's (none measured) |
| `c.LDAC` | 0 | mM | chosen: none in the bulk |
| `D.DAC` | 5.4e-06 | cm²/s | chosen: equal to dopamine's (none measured) |
| `c.DAC` | 0 | mM | chosen: none in the bulk |
| `pH` | 7.01 | – | chosen: the file's pH (7.01, a Table III row); each row sets its own |
| `ET1.E0` | 0.594496 | V | inferred: peak midpoint in 1 M HClO₄, (0.648 + 0.470)/2 = 0.559 V vs SCE at pH 0.60 (p. 562), to pH 0 by 59.16 mV/pH |
| `ET2.E0` | 0.172878 | V | inferred: peaks B/B′ read off Fig. 4 (p. 563, pH 6.81), −0.23 V vs SCE, to pH 0 by 59.16 mV/pH (assumed) |
| `C1.k` | 25.6 | s⁻¹ | printed: kc = 25.6 s⁻¹ at 25 °C, Table IV, p. 564 |
| `C1.pKa` | 9.58 | – | printed: 9.58, titration of the 3,4-dimethoxy analogue of dopamine, taken as the microscopic Ka of the quinone's ammonium, p. 564 |

The target rows set: `pH`.
<!-- case-tables:young_babbitt1983_dopamine:end -->
