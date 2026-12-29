"""
make_synthetic_frumkin_phase.py — regenerate examples/synthetic_frumkin_phase_series.

Three CHI-like CVs of one Frumkin layer past νGθ_T = 2 (a mean-field phase
transition), at three scan rates, with 0.05 % noise. The layer is a Frumkin layer for solid
Med moved past the critical point: β = λ = 3.5 (νGθ_T = 7, slow-scan hysteresis ≈ 175 mV at
295.15 K) and k_s = 1e3 s⁻¹. The peaks are jumps, narrower than the 1 mV between points,
held ≈ 175–200 mV apart at every rate: a peak separation that hardly depends on scan rate.
Not measured data: values chosen to exercise the model, not fitted to any measurement.

Run:  uv run python examples/make_synthetic_frumkin_phase.py
"""

from pathlib import Path

from echemlab import surface
from echemlab.noise import NoiseSpec, add_noise
from echemlab.params import Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

OUT = Path(__file__).parent / "synthetic_frumkin_phase_series"
AREA_M2 = 12.57e-6  # a 4 mm disc
TRUTH = SurfaceModel(
    couples=(SurfaceCouple(E0=0.17, ks_s=1e3, alpha=0.5),),
    Gamma_mol_cm2=1e-10,
    beta=3.5,
    lam=3.5,
    T_K=295.15,
)
# The two fold delays stay under 20 % of ΔE_p up to ~0.2 V/s at k_s = 1e3 s⁻¹, where the
# suggested start values read νGθ_T and k_s from ΔE_p (start_values.PHASE_DELAY_SHARE).
RATES_MV = (10, 50, 200)
POINTS_PER_VOLT = 1000
# Noise as a share of each file's largest current, the jump's spike. Away from the jumps
# the layer passes almost no current, so more noise than this makes the peak table's
# baseline and charge checks fail and leaves no row to read start values from.
NOISE = 0.0005


def main() -> None:
    """Simulate the layer, add noise, write one text file per scan rate."""
    OUT.mkdir(exist_ok=True)
    for k, mv in enumerate(RATES_MV):
        wave = Waveform("CV", E_start=-0.2, E_vertex=0.55, scan_rate_V_s=mv / 1000)
        sim = surface.simulate(TRUTH, AREA_M2, wave, points_per_volt=POINTS_PER_VOLT)
        i = sim.current.copy()
        # Seeded per file so the examples are byte-for-byte reproducible (noise.py).
        i = add_noise(i, NoiseSpec(NOISE, seed=k))
        # Explicit encoding and newline: the platform defaults would give other bytes on Windows.
        with open(OUT / f"frumkin_{mv}mVs.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write(
                f"Dec. 6, 2026\nCyclic Voltammetry\nScan Rate (V/s) = {mv / 1000:g}\n\n"
                "Potential/V, Current/µA\n"
            )
            f.writelines(f"{e:.4f}, {c:.5e}\n" for e, c in zip(sim.potential, i * 1e6))


if __name__ == "__main__":
    main()
