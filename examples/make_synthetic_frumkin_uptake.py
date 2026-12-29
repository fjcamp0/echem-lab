"""
make_synthetic_frumkin_uptake.py — regenerate examples/synthetic_frumkin_uptake_series.

Three CHI-like multi-cycle CVs (three cycles each, at three scan rates, 0.5 % noise) of a
mixed model whose layer has attractive Frumkin interactions (β = λ = 0.4, so νGθ_T =
λ − γ − μ + β = 0.8 at the starting amount) and takes up more material from the solution
while it is scanned: its reduced state S0 exchanges with a dissolved species A at finite
Langmuir rates onto free sites, dΓ0/dt = k_ads·c_A(0)·(Γ_max − ΣΓ) − k_des·Γ0. The layer
starts half full (Γ_T = Γ_max/2) and fills towards Γ_max (to 0.984 of it at 20 mV/s: past
the all-reduced equilibrium k_ads·c/(k_ads·c + k_des) = 10/11, since only S0 desorbs and
part of the layer is S1 on each anodic sweep; short of Γ_max, since A is depleted near the
electrode and each cycle returns the layer to S0), so the peaks grow from cycle to cycle,
and narrow as they grow: the interaction acts on the layer's amount (g_eff = g·ΣΓ/Γ_T, up
to 1.6 at Γ_max, below the critical 2; 1.58 reached here). A is taken as
electro-inactive in the window (its couple at −0.8 V, A the oxidised form, stable at every
potential scanned): it only diffuses to the electrode and adsorbs. The exchange rates are
Langmuir, without a Frumkin factor (the run's metadata says so, `exchange_activity`; manual
13.2). True values are in the README next to the files; fit.yaml starts 20–40 % off Γ_T,
β, k_ads and k_des and fits those four, every cycle of a file at once. Not measured data:
values chosen to exercise the model, not taken from any paper or measurement.

Run:  uv run python examples/make_synthetic_frumkin_uptake.py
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

OUT = Path(__file__).parent / "synthetic_frumkin_uptake_series"
ELECTRODE = Electrode(area_mm2=7.07)  # a 3 mm disc
# The adsorbing species A, 0.05 mM in the bulk; its couple A/B sits at −0.8 V with A the
# oxidised form, so A is stable over the whole window and the solution carries no current.
SOLUTION = MechanismSpec(
    "adsorbing A (electro-inactive in the window)",
    (SpeciesSpec("A", 7e-6, 0.05), SpeciesSpec("B", 7e-6, 0.0)),
    (ElectronTransfer("A", "B", -0.8, 1, None),),
)
# k_s = 50 s⁻¹: k_s/(fv) ≈ 13–64 at these rates, so the couple is near reversible (small
# peak separation), well inside the mixed layer's accuracy (manual 12.2: k_s ≲ 1e3 s⁻¹).
# k_ads·c = 1e3 M⁻¹ s⁻¹ × 5e-5 M = 0.05 s⁻¹ against k_des = 5e-3 s⁻¹: the free sites fill on
# a 20 s scale; all reduced, the layer's equilibrium would be 10/11 of Γ_max.
TRUTH = MixedModel(
    SOLUTION,
    SurfaceModel(
        couples=(SurfaceCouple(E0=0.15, ks_s=50.0),),
        Gamma_mol_cm2=5e-11,
        beta=0.4,
        lam=0.4,
    ),
    (Exchange(0, "A", 1e3, 5e-3),),
    Gamma_max_mol_cm2=1e-10,
)
FIT_KEYS = ["ads.S.Gamma", "ads.S.beta", "X1.k_ads", "X1.k_des"]
# Start values a user might type: 20–40 % off each fitted value.
START = {"ads.S.Gamma": 4e-11, "ads.S.beta": 0.3, "X1.k_ads": 1.4e3, "X1.k_des": 7e-3}
RATES_MV = (20, 50, 100)
N_CYCLES = 3
E_START, E_VERTEX = -0.2, 0.5
STEP_V = 0.005  # sampling interval in potential, as a potentiostat's E step


def start_model() -> MixedModel:
    """The truth with the fitted parameters moved to their start values."""
    model = TRUTH
    for key, value in START.items():
        model = model.with_value(key, value)
    return model


def simulate(mv: int) -> mixed.MixedResult:
    """The noise-free multi-cycle CV of the true model at `mv` mV/s, 5 mV sampling."""
    wave = Waveform("CV", E_START, E_VERTEX, mv / 1000, n_cycles=N_CYCLES)
    n = round(N_CYCLES * 2 * (E_VERTEX - E_START) / STEP_V)
    t = np.linspace(0.0, surface.duration(wave), n + 1)
    return mixed.simulate(TRUTH, ELECTRODE, wave, t)


def main() -> None:
    """Simulate the layer filling, add noise, write one file per scan rate and fit.yaml."""
    OUT.mkdir(exist_ok=True)
    for k, mv in enumerate(RATES_MV):
        sim = simulate(mv)
        # Seeded per file so the examples are byte-for-byte reproducible (noise.py).
        i = add_noise(sim.current.copy(), NoiseSpec(0.005, seed=k))
        # Explicit encoding and newline: the platform defaults would give other bytes on Windows.
        with open(OUT / f"frumkin_uptake_{mv}mVs.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write(
                f"Dec. 13, 2026\nCyclic Voltammetry\nScan Rate (V/s) = {mv / 1000:g}\n\n"
                "Potential/V, Current/µA\n"
            )
            f.writelines(f"{e:.4f}, {c:.5e}\n" for e, c in zip(sim.potential, i * 1e6))
    cfg = FitConfig(
        chemistry=start_model(),
        electrode=ELECTRODE,
        # the files' three cycles, so that Simulate shows them; fit_folder takes the cycles
        # and the scan rate from each file (batch._cycle_cut, io.detect_scan_rate)
        waveform=Waveform("CV", E_START, E_VERTEX, 0.05, n_cycles=N_CYCLES),
        fit=list(FIT_KEYS),
        max_iterations=60,
        read=ReadSpec(potential=0, current=1, current_unit="µA", pattern="frumkin_uptake_*.txt"),
        numerics=replace(Numerics(), engine="native"),
    )
    (OUT / "fit.yaml").write_text(to_yaml(cfg), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
