"""
make_synthetic_swv.py — regenerate examples/synthetic_swv.

Two replicate square-wave voltammograms (net current Δi = i_f − i_r against the tread
potential) of one quasi-reversible solution couple, with 1 % noise seeded per file, written
as CHI-like text. The fit.yaml beside them holds the same SWV programme and starts E⁰′ and
k⁰ away from the truth; fit_folder.py or Fit data then fits them back. True values are in
the README. Not measured data: values chosen to exercise the model, not taken from any
paper or measurement.

Run:  uv run python examples/make_synthetic_swv.py
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from echemlab import engine
from echemlab.config import FitConfig, ReadSpec, to_yaml
from echemlab.noise import NoiseSpec, add_noise
from echemlab.params import Chemistry, Electrode, Pulse, Waveform

OUT = Path(__file__).parent / "synthetic_swv"
ELECTRODE = Electrode.disc(1.5)  # a 3 mm disc
# k⁰ = 5·10⁻³ cm/s at 25 Hz: λ = k⁰/√(D f) ≈ 0.4 (f = 1/τ = 25 Hz), between reversible
# and irreversible, so the net peak's height and position carry k⁰ (Lovrić 2010, p. 126:
# λ = k_s(D_o f)^−½(D_o/D_r)^α/2, quasi-reversible for −1.5 < log λ < 0.5; equal D here)
TRUTH = Chemistry(E0=0.05, kinetics="butler_volmer", k0_cm_s=5e-3)
# 25 Hz (half period t_pulse = 20 ms), ΔE_sw = 25 mV, ΔE_s = 5 mV, reductive scan
WAVE = Waveform("SWV", E_start=0.35, pulse=Pulse(E_end=-0.25, step_V=0.005, t_pulse_s=0.02,
                                                 amplitude_V=0.025))  # fmt: skip
START = replace(TRUTH, E0=0.0, k0_cm_s=2e-2)  # the fit's starting values
NOISE = 0.01  # of each file's largest |Δi|
FILES = ("swv_25Hz_a.txt", "swv_25Hz_b.txt")


def fit_config() -> FitConfig:
    """The fit.yaml written beside the data: E⁰′ and k⁰ from the starting values."""
    read = ReadSpec(potential=0, current=1, time=None, current_unit="µA", pattern="swv_*.txt")
    return FitConfig(START, ELECTRODE, WAVE, fit=["E0", "k0_cm_s"], max_iterations=60,
                     read=read)  # fmt: skip


def main(out: Path = OUT) -> None:
    """Simulate the SWV once, add seeded noise per replicate, write the files and fit.yaml."""
    out.mkdir(exist_ok=True)
    sim = engine.run(TRUTH, ELECTRODE, WAVE)
    for seed, name in enumerate(FILES):
        # Seeded per file so the example is byte-for-byte reproducible (noise.py).
        i = add_noise(sim.current, NoiseSpec(NOISE, seed=seed))
        # Explicit encoding and newline: the platform defaults would give other bytes on Windows.
        with open(out / name, "w", encoding="utf-8", newline="\n") as f:
            f.write("Dec. 13, 2026\nSquare Wave Voltammetry\nFrequency (Hz) = 25\n\n"
                    "Potential/V, Current/µA\n")  # fmt: skip
            f.writelines(f"{e:.4f}, {c:.5e}\n" for e, c in zip(sim.potential, i * 1e6))
    with open(out / "fit.yaml", "w", encoding="utf-8", newline="\n") as f:
        f.write(to_yaml(fit_config()))


if __name__ == "__main__":
    main()
