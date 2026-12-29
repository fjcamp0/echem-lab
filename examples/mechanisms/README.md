# Mechanism templates

Species, electron transfers (n, protons) and chemical steps, with values. The ECE and EE
files carry illustrative constants (a small molecule in water, not a compound's): replace
them with your own. The dopamine file carries the values of the literature case
`examples/literature/young_babbitt1983_dopamine/case.yaml`. A constant left as `.nan` is
still to fill in, and the app lists what is missing. Load a file in the mechanism builder
(*Mechanism → Custom (builder)*, or any scheme entry) → *load a mechanism*, fill the tables,
then *Save mechanism* to keep your filled-in version. The sidebar's *Mechanism* selector
offers the generic schemes (ECE, EE, square scheme); the dopamine template is a chemical
system, so it is loaded from its file here (or from *Start from* in the mixed model's
builder).

| File | Scheme |
|---|---|
| `ece_template.yaml` | A + e⁻ ⇌ B, B → C, C + e⁻ ⇌ D |
| `ee_template.yaml` | A ⇌ B + e⁻ ⇌ C + 2e⁻ (two one-electron oxidations in a row) |
| `dopamine_template.yaml` | DA ⇌ DAQ + 2e⁻ + 2H⁺; DAQ → LDAC (amine base form only); LDAC ⇌ DAC + 2e⁻ + 2H⁺ |

Regenerate from `echemlab/mechanism.py` (`TEMPLATES`) with `legacy_mechanism_to_yaml`, the
form `test_tables` compares them against.
