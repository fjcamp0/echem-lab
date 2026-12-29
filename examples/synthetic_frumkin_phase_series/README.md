# Synthetic Frumkin layer past the critical point — not measured data

Three cyclic voltammograms of one simulated Frumkin layer with νGθ_T = 7, past the critical
point νGθ_T = 2, where the layer converts by a mean-field phase transition, written
in the same CHI-like text format as `../synthetic_scan_rate_series`. The model is
a Frumkin layer for solid Med ⇌ Med⁺X⁻ moved past the critical point: β = λ = 3.5 and k_s = 1e3 s⁻¹. Each peak is a jump,
narrower than the 1 mV between points, and the two jumps stay 177–199 mV apart from 10 to
200 mV/s: a separation that hardly depends on the scan rate. Generated
with `../make_synthetic_frumkin_phase.py` (echem-lab's own surface solver, not Soft
Potato). The values were chosen to exercise the model; they are not fitted to a
measurement.

True values, for checking a fit:

| | |
|---|---|
| Model | surface, Frumkin layer, one couple, Butler–Volmer |
| Γ_T | 1.0 × 10⁻¹⁰ mol/cm² (a monolayer; a 1e-8 mol/cm² drop-cast film needs R_u, refused past νGθ_T = 1.99 for now) |
| E⁰′ | 0.17 V |
| β·θ_T, λ·θ_T (γ = μ = 0) | 3.5, 3.5, so νGθ_T = 7 and sθ_T = 0 |
| k_s | 1e3 s⁻¹, α = 0.5 |
| T | 295.15 K (slow-scan hysteresis W₀ = 175 mV) |
| R_u | 0 |
| Electrode | planar, 12.57 mm² |
| Waveform | −0.2 → 0.55 → −0.2 V, one cycle from rest |
| Scan rates | 10, 50, 200 mV/s |
| Noise | Gaussian, 0.05 % of each file's largest current (the jump's spike) |

Current column is in µA. `fit.yaml` holds the true model.

## Start values and fitting

With the default peak settings (Fit data, step 2), *Suggested fit start values* reads
νGθ_T and k_s from the three ΔE_p through the closed form (ΔE_p = W₀ + both jump delays,
[manual 5](../../docs/manual/05_fit_data.md)): νGθ_T = 6.9998, k_s = 1.15e3 s⁻¹, E⁰′ =
0.1701 V. The closed form overstates the delays, so that k_s is 15 % high, and a fit of these
jumps (each narrower than the 1 mV between points) needs k_s within about 3 %. Press
**Refine νGθ_T and k_s by simulation** (a few seconds): νGθ_T = 6.9957, k_s = 979 s⁻¹. Its
Γ row is off by a third (the noise on the spikes spoils the charge balance), so leave Γ
unticked.

**What a fit does with them** (fitting
E⁰′, λ and k_s, Γ held at the truth):

| Start | Result |
|---|---|
| The true values (`fit.yaml`) | stays: E⁰′ 0.17000 V, νGθ_T 6.99998, k_s 999.9 s⁻¹, R² 0.9998 |
| The refined start (νGθ_T 6.9957, k_s 979 s⁻¹) | the truth: E⁰′ 0.1699 V, νGθ_T 6.99995, k_s 999.7 s⁻¹, R² 0.99982 |
| The truth with k_s 3 % off (970 or 1030 s⁻¹) | the truth (`tests/test_frumkin_phase_app.py`) |
| The closed-form start (k_s 1.15e3 s⁻¹) | does **not** reach the truth: νGθ_T 6.977, k_s 1139 s⁻¹, R² < 0 |
| νGθ_T = 0.5, k_s = 100 s⁻¹ | does not either (R² ≈ 0.01) |

Each jump is a single point: a least-squares fit only sees a simulated jump when it falls in
the same interval as the measured one, and the sum of squares is flat otherwise, so the
start decides. A finer step or less noise does not change that (tried from 500 to
10000 points per volt, and noise from 0 to 0.05 %). With fast kinetics and points 1 mV
apart, refine the start before fitting a layer past νGθ_T = 2, and check the fit against
the suggested start and the peak table, not against R² alone.
