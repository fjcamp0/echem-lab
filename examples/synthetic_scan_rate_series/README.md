# Synthetic scan-rate series — not measured data

Five cyclic voltammograms of one simulated quasi-reversible couple, written in a
CHI-like text format so the app's reader, scan-rate detection and global fit can be
tried without real data. Generated with `../make_synthetic_series.py` on echem-lab's
default engine: its native solver (the Soft Potato 3.4.2
curves of the first version differ by at most 2.2 × 10⁻⁴ of the peak current, under the
1 % noise).

True values, for checking a fit:

| | |
|---|---|
| k⁰ | 3.0 × 10⁻³ cm/s (Butler–Volmer, α = 0.5) |
| D_Ox = D_Red | 6.5 × 10⁻⁶ cm²/s |
| E⁰′ | 0.22 V |
| c_Ox* | 1 mM, c_Red* = 0 |
| Electrode | planar, 7.07 mm² |
| Waveform | 0.6 → −0.2 → 0.6 V |
| Scan rates | 20, 50, 100, 200, 500 mV/s |
| C_dl | 7, 8, 8, 9, 10 µF (one per file) |
| Noise | Gaussian, 1 % of each file's peak current |

Current column is in µA.

## Fitting it

No `fit.yaml` here: in the app, *Fit data* → **Load the synthetic scan-rate series**, and
follow [manual 5.9](../../docs/manual/05_fit_data.md#59-walk-through-the-synthetic-scan-rate-series),
which gives the model, the steps and the values a fit returns.
