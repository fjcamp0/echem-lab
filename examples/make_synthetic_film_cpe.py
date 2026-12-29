"""
make_synthetic_film_cpe.py — regenerate examples/synthetic_film_cpe_series.

Three CHI-like CVs of one finite film with a Butler–Volmer boundary on a CPE
background, at three scan rates, with 0.5 % noise: the kind of curve a drop-cast
redox film on a printed electrode gives (broad, separated peaks; a background whose slope
grows as v^α). True values are listed in the README next to the files, and the fit.yaml
there fits Γ_T, E⁰′, k_s, τ, Q and α. Not measured data: values chosen to exercise the
model, not taken from any paper or measurement.

Run:  uv run python examples/make_synthetic_film_cpe.py
"""

from pathlib import Path

from echemlab import background, surface
from echemlab.noise import NoiseSpec, add_noise
from echemlab.params import Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

OUT = Path(__file__).parent / "synthetic_film_cpe_series"
AREA_M2 = 7.07e-6  # a 3 mm disc
# κ = k_s·τ = 1: the boundary is neither reversible nor irreversible over these rates
TRUTH = SurfaceModel(
    couples=(SurfaceCouple(E0=0.17, ks_s=0.5, alpha=0.5),),
    Gamma_mol_cm2=2e-9,
    tau_film_s=2.0,
)
Q_F, ALPHA = 20e-6, 0.8  # CPE: Q in F s^(α−1), α
RATES_MV = (20, 100, 500)
POINTS_PER_VOLT = 1000


def main() -> None:
    """Simulate film + CPE, add noise, write one text file per scan rate."""
    OUT.mkdir(exist_ok=True)
    for k, mv in enumerate(RATES_MV):
        wave = Waveform("CV", E_start=-0.2, E_vertex=0.55, scan_rate_V_s=mv / 1000)
        sim = surface.simulate(TRUTH, AREA_M2, wave, points_per_volt=POINTS_PER_VOLT)
        i = sim.current + background.cpe_current(wave, sim.time, Q_F, ALPHA)
        # Seeded per file so the examples are byte-for-byte reproducible (noise.py).
        i = add_noise(i, NoiseSpec(0.005, seed=k))
        # Explicit encoding and newline: the platform defaults would give other bytes on Windows.
        with open(OUT / f"film_{mv}mVs.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write(
                f"Dec. 6, 2026\nCyclic Voltammetry\nScan Rate (V/s) = {mv / 1000:g}\n\n"
                "Potential/V, Current/µA\n"
            )
            f.writelines(f"{e:.4f}, {c:.5e}\n" for e, c in zip(sim.potential, i * 1e6))


if __name__ == "__main__":
    main()
