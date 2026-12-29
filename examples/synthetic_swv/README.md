# Synthetic square-wave voltammograms — not measured data

Two replicate SWVs of one simulated quasi-reversible solution couple, as the net current
Δi = i_f − i_r against the tread potential, written in the CHI-like text format of
`../synthetic_scan_rate_series`. Generated with `../make_synthetic_swv.py` (echem-lab's
pulse compiler). The values were chosen to exercise the model; they are not taken
from a paper or a measurement.

True values, for checking a fit:

| | |
|---|---|
| Model | solution, E mechanism, Butler–Volmer, 1 mM Ox, D = 7 × 10⁻⁶ cm²/s |
| E⁰′ | 0.05 V |
| k⁰ | 5 × 10⁻³ cm/s, α = 0.5 |
| R_u, C_dl | 0, 0 |
| Electrode | 3 mm disc |
| Waveform | SWV, 0.35 → −0.25 V, ΔE_s = 5 mV, ΔE_sw = 25 mV, t_pulse = 20 ms (25 Hz) |
| Noise | Gaussian, 1 % of the largest \|Δi\|, seed 0 (`_a`) and 1 (`_b`) |

Current column is in µA; one row per tread (121 rows), in programme order.

## Fitting it

`fit.yaml` holds the same SWV programme and starts E⁰′ at 0 V and k⁰ at 2 × 10⁻² cm/s.
In the app: sidebar → Session → Load `fit.yaml` (it sets the model, the SWV fields and the
fit choice), then attach the two files in Fit data and press Fit. From the command line,
one file at a time:

```bash
cd echem-lab
uv run python fit_folder.py --data-dir examples/synthetic_swv \
    --config examples/synthetic_swv/fit.yaml
```

The batch returned E⁰′ = 0.04995 V for both files and
k⁰ = 4.99 and 5.02 × 10⁻³ cm/s (R² 0.9991 and 0.9993), what synthetic data with a
correct model should give. Files at another frequency or step need their own fit.yaml:
the programme is the config's, a datum more than half a step off it is refused, and a
file at another frequency would be fitted as if it were 25 Hz.
