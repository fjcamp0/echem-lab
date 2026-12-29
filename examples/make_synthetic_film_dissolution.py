"""
make_synthetic_film_dissolution.py — regenerate examples/synthetic_film_dissolution_series.

Three CHI-like multi-cycle CVs (three cycles each, at three scan rates, 0.5 % noise) of a
finite film holding a Med-like chain S0 ⇌ S1 + e⁻ ⇌ S2 + e⁻ (Nernstian, E⁰′ 0.18 and
0.52 V) that releases its doubly oxidised state S2 to the solution through its outer face
(mixed.FilmBlock), as Med²⁺ is lost from a Med film past the second wave. The
anodic charge falls from cycle to cycle, faster at slow scan rates, which spend longer
past the second wave. The released species P is taken as electro-inactive in the window
(its couple at -0.8 V): it diffuses away. True values are in the README next to the
files; fit.yaml starts 20–40 % off them and fits Γ_T, τ, both E⁰′ and k_des, every cycle of
a file at once (fit_folder.py's default, `cycles: all`). Not measured data: values chosen
to exercise the model, not taken from any paper or measurement.

Run:  uv run python examples/make_synthetic_film_dissolution.py
"""

from dataclasses import replace
from pathlib import Path

import numpy as np

from echemlab import mixed, surface
from echemlab.config import FitConfig, ReadSpec, to_yaml
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.mixed import Exchange, MixedModel
from echemlab.noise import NoiseSpec, add_noise
from echemlab.params import Electrode, Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

OUT = Path(__file__).parent / "synthetic_film_dissolution_series"
ELECTRODE = Electrode(area_mm2=7.07)  # a 3 mm disc
# The released state's solution side: P, with its couple far outside the window, so the
# solution carries no current and P only diffuses away (D of a Med ion, 6.6e-6 cm²/s).
SOLUTION = MechanismSpec(
    "released P (electro-inactive in the window)",
    (SpeciesSpec("P", 6.6e-6, 0.0), SpeciesSpec("Q", 6.6e-6, 0.0)),
    (ElectronTransfer("P", "Q", -0.8, 1, None),),
)
# τ = 1 s: w = fvτ ≈ 2–8 over these rates, a film between thin and semi-infinite.
# k_des = 0.03 s⁻¹: Da = k_des·τ = 0.03, the film stays uniform as it loses S2, and the
# anodic charge falls by ~10–30 % per cycle.
TRUTH = MixedModel(
    SOLUTION,
    SurfaceModel(
        couples=(SurfaceCouple(E0=0.18), SurfaceCouple(E0=0.52)),
        Gamma_mol_cm2=2e-9,
        tau_film_s=1.0,
    ),
    (Exchange(2, "P", 0.0, 0.03),),
)
FIT_KEYS = ["ads.S.Gamma", "ads.S.tau_film", "ads.ET1.E0", "ads.ET2.E0", "X1.k_des"]
# Start values a user might type: 20–40 % off Γ, τ and k_des, 20 mV off each E⁰′.
START = {"ads.S.Gamma": 1.5e-9, "ads.S.tau_film": 0.6, "ads.ET1.E0": 0.2,
         "ads.ET2.E0": 0.5, "X1.k_des": 0.04}  # fmt: skip
RATES_MV = (50, 100, 200)
N_CYCLES = 3
E_START, E_VERTEX = -0.1, 0.8
STEP_V = 0.005  # sampling interval in potential, as a potentiostat's E step


def start_model() -> MixedModel:
    """The truth with the fitted parameters moved to their start values."""
    model = TRUTH
    for key, value in START.items():
        model = model.with_value(key, value)
    return model


def main() -> None:
    """Simulate the film losing S2, add noise, write one file per scan rate and fit.yaml."""
    OUT.mkdir(exist_ok=True)
    for k, mv in enumerate(RATES_MV):
        wave = Waveform("CV", E_START, E_VERTEX, mv / 1000, n_cycles=N_CYCLES)
        n = round(N_CYCLES * 2 * (E_VERTEX - E_START) / STEP_V)
        t = np.linspace(0.0, surface.duration(wave), n + 1)
        sim = mixed.simulate(TRUTH, ELECTRODE, wave, t)
        i = sim.current.copy()
        # Seeded per file so the examples are byte-for-byte reproducible (noise.py).
        i = add_noise(i, NoiseSpec(0.005, seed=k))
        # Explicit encoding and newline: the platform defaults would give other bytes on Windows.
        with open(OUT / f"med_film_{mv}mVs.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write(
                f"Dec. 7, 2026\nCyclic Voltammetry\nScan Rate (V/s) = {mv / 1000:g}\n\n"
                "Potential/V, Current/µA\n"
            )
            f.writelines(f"{e:.4f}, {c:.5e}\n" for e, c in zip(sim.potential, i * 1e6))
    cfg = FitConfig(
        chemistry=start_model(),
        electrode=ELECTRODE,
        waveform=Waveform("CV", E_START, E_VERTEX, 0.1),
        fit=list(FIT_KEYS),
        max_iterations=60,
        read=ReadSpec(potential=0, current=1, current_unit="µA", pattern="med_film_*.txt"),
        numerics=replace(Numerics(), engine="native"),
    )
    (OUT / "fit.yaml").write_text(to_yaml(cfg), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
