# Synthetic Med-like film losing its dication — not measured data

Three multi-cycle cyclic voltammograms of one simulated finite film (Aoki) holding a
two-couple chain S0 ⇌ S1 + e⁻ ⇌ S2 + e⁻, like Med ⇌ Med•+ ⇌ Med²⁺, whose doubly oxidised
state S2 leaves the film through its outer face into the solution (a mixed model with a
finite film). The anodic charge falls from cycle to cycle, and faster at slow
scan rates, which spend longer past the second wave: the signature of a film losing
Med²⁺. The released species P is taken as electro-inactive in the window (its couple sits
at −0.8 V): it only diffuses away. Written in the same CHI-like text format as
`../synthetic_scan_rate_series` by `../make_synthetic_film_dissolution.py` (echem-lab's
native solver, not Soft Potato). The values were chosen to exercise the model; they are
not taken from a paper or a measurement.

True values, for checking a fit:

| | |
|---|---|
| Model | mixed: finite film (Aoki), two Nernstian couples, release of S2 to P |
| Γ_T at the start | 2.0 × 10⁻⁹ mol/cm² |
| E⁰′ | 0.18 V (S0/S1), 0.52 V (S1/S2) |
| τ = d²/D_ct | 1.0 s |
| k_des of S2 (X1) | 0.03 s⁻¹ (Da = k_des·τ = 0.03: the film stays uniform as it empties) |
| Solution | P and Q, D = 6.6 × 10⁻⁶ cm²/s, none in the bulk; P/Q at −0.8 V |
| R_u, C_dl | 0, none |
| Electrode | planar, 7.07 mm² |
| Waveform | −0.1 → 0.8 → −0.1 V, three cycles from rest, 5 mV sampling |
| Scan rates | 50, 100, 200 mV/s (w = fvτ ≈ 1.9, 3.9, 7.8) |
| Noise | Gaussian, 0.5 % of each file's largest current |

Current column is in µA. Anodic charge per cycle falls by about 28 %, 15 % and 8 %
per cycle at 50, 100 and 200 mV/s.

## Fitting it

Every cycle of a file must be fitted at once: the loss shows only in how the cycles
differ. `fit.yaml` starts 20–40 % off Γ_T, τ and k_des and 20 mV off each E⁰′, and fits
those five with `cycles: all` (the default):

```bash
cd echem-lab
uv run python fit_folder.py --data-dir examples/synthetic_film_dissolution_series \
    --config examples/synthetic_film_dissolution_series/fit.yaml
```

Each file, fitted on its own with its
three cycles, returned every true value within 0.3 % (R² ≥ 0.9997, about 10 min for the
three files in parallel on a loaded machine):

| file | Γ_T (mol/cm²) | τ (s) | E⁰′₁ (V) | E⁰′₂ (V) | k_des (s⁻¹) |
|---|---|---|---|---|---|
| 50 mV/s | 2.0006 × 10⁻⁹ | 1.0000 | 0.1800 | 0.5201 | 0.02994 |
| 100 mV/s | 2.0000 × 10⁻⁹ | 1.0014 | 0.1800 | 0.5200 | 0.02991 |
| 200 mV/s | 1.9998 × 10⁻⁹ | 1.0002 | 0.1800 | 0.5199 | 0.03000 |

which is what synthetic data with a correct model should give. The fit card of each file
names the film and gives Da per exchange.

In the app, load `fit.yaml` as a session (sidebar → Session → Load): it opens the mixed
model with **Surface side** on *Finite film (Aoki)*, τ, the release of S2 and the fit
choices. Simulate then shows the film's content falling, the amount released and the
film's profiles. In *Fit data*, choose **All cycles, one fit** under *Cycles to fit*
(manual 5.3): `fit.yaml` has no `cycles` key, which the app reads as cycle 1 (and
`fit_folder.py` as `all`), and the first cycle alone cannot tell the loss apart from the
film's own charge well.
