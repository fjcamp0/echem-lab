# Synthetic Frumkin layer taking up material — not measured data

Three multi-cycle cyclic voltammograms (three cycles each) of one simulated mixed model on a
planar electrode. The layer has one kinetic couple S0 ⇌ S1 + e⁻ with attractive
Frumkin interactions (β·θ_T = λ·θ_T = 0.4, so νGθ_T = λ − γ − μ + β = 0.8 at the starting
amount), and its reduced state S0 takes up a dissolved species A onto free sites while it
is scanned (Langmuir exchange with site blocking). The layer starts half full and fills
over the cycles, so the peaks grow from cycle to cycle; they also narrow as they grow,
because the interaction acts on the layer's amount: g_eff = νGθ_T·ΣΓ/Γ_T, up to 1.6 at
Γ_max (manual 13.1). A is taken as electro-inactive in the window (its couple A/B sits at
−0.8 V with A the oxidised form, stable at every potential scanned): it only diffuses to
the electrode and adsorbs. Written in the same CHI-like text format as
`../synthetic_scan_rate_series` by `../make_synthetic_frumkin_uptake.py` (echem-lab's native
solver, not Soft Potato). The values were chosen to exercise the model; they are not taken
from a paper or a measurement.

True values, for checking a fit:

| | |
|---|---|
| Model | mixed: Frumkin layer (one couple), uptake of A into S0 with site blocking |
| Γ_T at the start | 5.0 × 10⁻¹¹ mol/cm² (half of Γ_max) |
| Γ_max | 1.0 × 10⁻¹⁰ mol/cm² |
| Layer couple S0/S1 | E⁰′ 0.15 V, k_s 50 s⁻¹, α 0.5 |
| Interactions | β·θ_T 0.4, λ·θ_T 0.4, γ = μ = 0 (νGθ_T 0.8; 1.6 at Γ_max) |
| Exchange X1 (S0 ⇌ A) | k_ads 1.0 × 10³ M⁻¹ s⁻¹, k_des 5.0 × 10⁻³ s⁻¹ |
| Solution | A 0.05 mM in the bulk, B none, both D = 7.0 × 10⁻⁶ cm²/s; A/B at −0.8 V |
| R_u, C_dl | 0, none |
| Electrode | planar, 7.07 mm² |
| Waveform | −0.2 → 0.5 → −0.2 V, three cycles from rest, 5 mV sampling |
| Scan rates | 20, 50, 100 mV/s |
| Noise | Gaussian, 0.5 % of each file's largest current |

Current column is in µA.

All reduced, at equilibrium with the bulk, the layer would hold k_ads·c/(k_ads·c + k_des)
= 10/11 of Γ_max; the free sites fill on a scale of 1/(k_ads·c) = 20 s. The anodic peak of each cycle
(noise-free) and the most the layer held in it, as a multiple of Γ_T:

| mV/s | cycle 1 | cycle 2 | cycle 3 | ΣΓ/Γ_T at the end |
|---|---|---|---|---|
| 20 | 0.243 µA (1.90) | 0.399 µA (1.97) | 0.405 µA (1.97) | 1.88 |
| 50 | 0.415 µA (1.68) | 0.851 µA (1.86) | 1.016 µA (1.91) | 1.88 |
| 100 | 0.691 µA (1.46) | 1.184 µA (1.68) | 1.522 µA (1.79) | 1.79 |

The layer comes close to Γ_max without reaching it: at most 1.97 Γ_T = 0.984 Γ_max (20
mV/s). That is past the all-reduced 10/11, because uptake onto free sites goes on whatever the
layer's state, but only S0 desorbs: on each anodic sweep part of the layer is S1, which
loses nothing to the solution; it
stops short of Γ_max because A is depleted near the electrode and each cycle returns the
layer to S0. So g_eff stays below 1.6 (at most 0.8 × 1.97 = 1.58). The model
card says `uptake takes g = 0.8 to g_eff = 1.6 at Γ_max`; a library run's
`metadata["g_eff"]` gives what the run reached, and `metadata["exchange_activity"]` says
that the exchange rates carry no Frumkin factor (manual 13.1).

## Fitting it

Every cycle of a file must be fitted at once: the uptake shows in how the cycles differ.
`fit.yaml` starts 20–40 % off Γ_T, β·θ_T, k_ads and k_des, and fits those four with
`cycles: all` (the default); E⁰′, k_s, λ·θ_T and Γ_max are held at their true values.
Its waveform (three cycles at 50 mV/s) is what the app's Simulate tab draws; `fit_folder.py`
takes the cycles and the scan rate from each file:

```bash
cd echem-lab
uv run python fit_folder.py --data-dir examples/synthetic_frumkin_uptake_series \
    --config examples/synthetic_frumkin_uptake_series/fit.yaml
```

Each file, fitted on its own with its three cycles,
returned (319 s for the three files in parallel on a loaded machine):

| file | Γ_T (mol/cm²) | β·θ_T | k_ads (M⁻¹ s⁻¹) | k_des (s⁻¹) | R² |
|---|---|---|---|---|---|
| 20 mV/s | 5.006 × 10⁻¹¹ | 0.3999 | 994 | 4.91 × 10⁻³ | 0.99851 |
| 50 mV/s | 5.022 × 10⁻¹¹ | 0.4006 | 1002 | 4.85 × 10⁻³ | 0.99842 |
| 100 mV/s | 5.014 × 10⁻¹¹ | 0.4005 | 1000 | 4.88 × 10⁻³ | 0.99864 |

which is what synthetic data with a correct model should give: k_des is the least well
defined (2–3 % off), since release acts only on S0 and is ten times slower than uptake.

In the app, load `fit.yaml` as a session (sidebar → Session → Load): it opens the mixed
model with **Layer law** on *Frumkin interactions*, the νGθ_T caption, the uptake of A and
Γ_max. Simulate then shows ΣΓ rising over the cycles. In *Fit data*, choose **All cycles,
one fit** under *Cycles to fit* (manual 5.3): the first cycle alone cannot tell the uptake
rates apart well.
