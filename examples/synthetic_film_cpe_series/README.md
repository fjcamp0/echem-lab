# Synthetic kinetic film on a CPE background — not measured data

Three cyclic voltammograms of one simulated finite film whose electrode/film boundary has
Butler–Volmer kinetics, on a constant phase element background, written in
the same CHI-like text format as `../synthetic_scan_rate_series`. They show what the two
features added after echem-lab 1.1 are for: peaks that separate as the scan rate grows although
there is no R_u, and a background whose slope grows as v^α instead of v. Generated with
`../make_synthetic_film_cpe.py` (echem-lab's own surface solver, not Soft Potato). The
values were chosen to exercise the model; they are not taken from a paper or a measurement.

True values, for checking a fit:

| | |
|---|---|
| Model | surface, finite film (Aoki), one couple, Butler–Volmer boundary |
| Γ_T | 2.0 × 10⁻⁹ mol/cm² |
| E⁰′ | 0.17 V |
| k_s = k⁰/d | 0.5 s⁻¹, α = 0.5 |
| τ = d²/D_ct | 2.0 s (so κ = k_s·τ = 1) |
| R_u | 0 |
| Electrode | planar, 7.07 mm² |
| Waveform | −0.2 → 0.55 → −0.2 V, one cycle from rest |
| Scan rates | 20, 100, 500 mV/s (w = nfvτ = 1.6, 7.8, 39) |
| CPE | Q = 20 µF s^(α−1), α = 0.80, the same in every file |
| Noise | Gaussian, 0.5 % of each file's largest current |

Current column is in µA.

## Fitting it

In the app: *Model* → *Surface-confined*, regime *Finite film (Aoki)*, *Butler–Volmer*;
or load `fit.yaml` (sidebar → Session → Load), which sets the model, the fit choices and
the CPE. Attach the three files in Fit data. In step 3, *Capacitance: C_dl or CPE* holds
the CPE with α starting at 0.9 and one Q for every file; step 4 fits Γ_T, E⁰′, k_s, τ, the
CPE's Q and α. With the data generated from the
interval-averaged film current, the global fit of the three files returned
every true value within 0.1 % (Γ_T 2.001 × 10⁻⁹, E⁰′ 0.1700 V, k_s 0.4998 s⁻¹, τ 1.999 s,
Q 19.99 µF s^(α−1), α 0.8002; R² 0.99992), which is what synthetic data with a correct
model should give. *Film groups* under the model card give w, κ and Λ_f per file.

`fit.yaml` also runs from the command line, one file at a time (each file then gets its
own Q, and six free parameters on one file are less well determined than the global
fit):

```bash
cd echem-lab
uv run python fit_folder.py --data-dir examples/synthetic_film_cpe_series \
    --config examples/synthetic_film_cpe_series/fit.yaml
```
