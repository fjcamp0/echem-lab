# Synthetic Med-like layer releasing Med•+ from a 10 µm sphere — not measured data

Three cyclic voltammograms (one cycle each) of one simulated mixed model on a spherical
microelectrode of radius 10 µm. The layer holds a Med-like couple S0 ⇌ S1 + e⁻
(adsorbed Med ⇌ Med•+); its oxidised state leaves the electrode for the solution (a
release, k_ads = 0), where Med•+ can be oxidised again to Med²⁺ or reduced back to Med at
the electrode. On a 10 µm sphere the released ions diffuse away in about r₀²/D ≈ 0.15 s,
so little comes back: at slow scans the return peak almost vanishes, where the same layer
on a plane keeps a large one. Written in the same CHI-like text format as
`../synthetic_scan_rate_series` by `../make_synthetic_med_sphere_release.py` (echem-lab's
native solver, not Soft Potato). The solution side is the Med example of manual 3.4; the
values were chosen to exercise the model, not taken from a paper or a measurement.

True values, for checking a fit:

| | |
|---|---|
| Model | mixed: Langmuir layer, one kinetic couple, release of S1 to Medp |
| Γ_T at the start | 1.0 × 10⁻⁹ mol/cm² (per unit electrode area A₀ = 4πr₀²) |
| Layer couple S0/S1 | E⁰′ 0.17 V, k_s 5 s⁻¹, α 0.5 |
| k_des of S1 (X1) | 0.5 s⁻¹ |
| Solution | Med (D 6.9 × 10⁻⁶ cm²/s), Medp and Med2p (6.6 × 10⁻⁶ cm²/s), none in the bulk; Medp/Med at 0.21 V and Med2p/Medp at 0.415 V, both k⁰ 5 × 10⁻³ cm/s, α 0.5 |
| R_u, C_dl | 0, none |
| Electrode | sphere, r₀ = 10 µm (A₀ = 1.26 × 10⁻³ mm²) |
| Waveform | −0.1 → 0.7 → −0.1 V, one cycle, 5 mV sampling |
| Scan rates | 50, 200, 1000 mV/s |
| Noise | Gaussian, 0.5 % of each file's largest current |

Current column is in nA.

## What to look at: the sphere against a plane

`summary()` in the script simulates each scan rate on the sphere and on a plane of the
same area A₀ (noise-free; each output's current is its bin's average, so current × bin
width is that bin's charge). Charges are over the layer's own charge Q₀ = F·A₀·Γ_T (a
one-electron couple); "left" is the fraction of Γ_T still on the electrode at the end of
the cycle.

| mV/s | electrode | anodic / Q₀ | cathodic / Q₀ | left |
|---|---|---|---|---|
| 50 | sphere | 0.955 | 0.008 | 2.5 × 10⁻⁵ |
| 50 | plane | 1.628 | 0.659 | 2.5 × 10⁻⁵ |
| 200 | sphere | 1.385 | 0.130 | 0.071 |
| 200 | plane | 1.671 | 0.777 | 0.071 |
| 1000 | sphere | 1.201 | 0.674 | 0.589 |
| 1000 | plane | 1.250 | 0.903 | 0.589 |

The layer loses the same amount on both electrodes (the release does not depend on the
solution), but what the solution does with it does. On the plane the released Med•+ stays
near the electrode, is oxidised to Med²⁺ past 0.415 V (anodic charge above Q₀) and
reduced back on the return; on the sphere it diffuses away before the electrode can turn
it over, and at 50 mV/s the return charge is under 1 % of Q₀. At 1 V/s little is released
during the scan and the two electrodes come close.

## Fitting it

`fit.yaml` starts 20–40 % off Γ_T, k_s and k_des and 20 mV off E⁰′, and fits those four on
the sphere:

```bash
cd echem-lab
uv run python fit_folder.py --data-dir examples/synthetic_med_sphere_release_series \
    --config examples/synthetic_med_sphere_release_series/fit.yaml
```

Each file, fitted on its own, returned (49 s for the three
files in parallel):

| file | Γ_T (mol/cm²) | E⁰′ (V) | k_s (s⁻¹) | k_des (s⁻¹) | R² |
|---|---|---|---|---|---|
| 50 mV/s | 1.0018 × 10⁻⁹ | 0.1697 | 4.86 | 0.498 | 0.99929 |
| 200 mV/s | 0.9983 × 10⁻⁹ | 0.1702 | 5.05 | 0.496 | 0.99949 |
| 1000 mV/s | 1.0000 × 10⁻⁹ | 0.1700 | 5.00 | 0.497 | 0.99966 |

which is what synthetic data with a correct model should give: k_s is least well defined
at 50 mV/s, where the couple is nearly reversible (k_s/(fv) ≈ 2.6) and most of the layer
has gone before the return.

In the app, load `fit.yaml` as a session (sidebar → Session → Load): it opens the mixed
model with the sphere in the sidebar's Electrode group, the layer couple and the release
of S1. Simulate then shows Γ_j(t) falling and the solution's Med•+ at the electrode.
