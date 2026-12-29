"""
make_synthetic_series.py — regenerate examples/synthetic_scan_rate_series.

Five CHI-like CVs of one quasi-reversible couple at different scan rates, with a
per-file double-layer capacitance and 1 % noise. True values are listed in the
README next to the files. Simulated on the default engine (the native core; Soft
Potato 3.4.2 in earlier versions, ≤ 2.2e-4 of i_p apart on these runs), on 1001 output times
as before.

Run:  uv run python examples/make_synthetic_series.py
"""

from pathlib import Path

import numpy as np

from echemlab import engine
from echemlab.noise import NoiseSpec, add_noise
from echemlab.params import Chemistry, Electrode, Waveform

OUT = Path(__file__).parent / "synthetic_scan_rate_series"
TRUTH = Chemistry(
    kinetics="butler_volmer", k0_cm_s=3e-3, D_ox_cm2_s=6.5e-6, D_red_cm2_s=6.5e-6, E0=0.22
)
SERIES = [(20, 7e-6), (50, 8e-6), (100, 8e-6), (200, 9e-6), (500, 10e-6)]  # mV/s, C_dl in F


def main() -> None:
    """Simulate, add capacitance and noise, write one text file per scan rate."""
    for k, (mv, cdl) in enumerate(SERIES):
        wave = Waveform(E_start=0.6, E_vertex=-0.2, scan_rate_V_s=mv / 1000)
        # 1001 times, Soft Potato's default grid: the files keep their rows (the native
        # default is 2000 per volt of travel)
        t = np.linspace(0.0, 2 * (wave.E_start - wave.E_vertex) / wave.scan_rate_V_s, 1001)
        sim = engine.run(TRUTH, Electrode(area_mm2=7.07), wave, t_eval=t)
        i = sim.current + cdl * np.gradient(sim.potential, sim.time)
        # Seeded per file so the examples are byte-for-byte reproducible (noise.py).
        i = add_noise(i, NoiseSpec(0.01, seed=k))
        # Explicit encoding and newline: the platform defaults would give other bytes on Windows.
        with open(OUT / f"ferro_{mv}mVs.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write(
                f"Nov. 28, 2026\nCyclic Voltammetry\nScan Rate (V/s) = {mv / 1000:g}\n\n"
                "Potential/V, Current/µA\n"
            )
            f.writelines(f"{e:.3f}, {c:.4e}\n" for e, c in zip(sim.potential, i * 1e6))


if __name__ == "__main__":
    main()
