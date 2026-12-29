"""
make_synthetic_med_sphere_release.py — regenerate examples/synthetic_med_sphere_release_series.

Three CHI-like CVs (one cycle each, at three scan rates, 0.5 % noise) of a Med-like layer on
a spherical microelectrode of radius 10 µm. The layer's couple S0 ⇌ S1 + e⁻ (E⁰′ 0.17 V,
k_s 5 s⁻¹) oxidises adsorbed Med to Med•+, which leaves the electrode for the solution
(release, k_des 0.5 s⁻¹, k_ads 0), where it can be oxidised again to Med²⁺ (E⁰ 0.415 V) or
reduced back to Med (E⁰ 0.21 V). On a 10 µm sphere the released Med•+ diffuses away in
r₀²/D ≈ 0.15 s, so little comes back: the return (cathodic) charge is a small fraction of
what the same layer gives on a plane of the same area, where the released ions stay near
the electrode. `summary()` computes those charges on both electrodes (noise-free), and the
README quotes them. Γ is per unit electrode area A₀ = 4πr₀². True values are in the README
next to the files; fit.yaml starts 20–40 % off Γ_T, k_s and k_des (and 20 mV off E⁰′) and
fits those four. Not measured data: the solution side reuses the Med example of manual 3.4,
and the values were chosen to exercise the model, not taken from a paper or a measurement.

Run:  uv run python examples/make_synthetic_med_sphere_release.py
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
from echemlab.surface import FARADAY, MOL_CM2_TO_MOL_M2, SurfaceCouple, SurfaceModel

OUT = Path(__file__).parent / "synthetic_med_sphere_release_series"
ELECTRODE = Electrode(geometry="sphere", radius_um=10.0)
# A plane of the sphere's area A₀ = 4πr₀² (1.26e-3 mm²), for the comparison in summary().
PLANE = Electrode(area_mm2=ELECTRODE.area_m2 * 1e6)
# Med in solution, none in the bulk (the Med example of manual 3.4): every dissolved ion
# comes from the layer.
SOLUTION = MechanismSpec(
    "Med in solution",
    (
        SpeciesSpec("Med", 6.9e-6, 0.0),
        SpeciesSpec("Medp", 6.6e-6, 0.0),
        SpeciesSpec("Med2p", 6.6e-6, 0.0),
    ),
    (
        ElectronTransfer("Medp", "Med", 0.21, 1, 5e-3),
        ElectronTransfer("Med2p", "Medp", 0.415, 1, 5e-3),
    ),
)
# k_des = 0.5 s⁻¹: about half the layer leaves during the oxidation half of a 200 mV/s scan,
# most of it at 50 mV/s, little at 1 V/s.
TRUTH = MixedModel(
    SOLUTION,
    SurfaceModel(couples=(SurfaceCouple(E0=0.17, ks_s=5.0),), Gamma_mol_cm2=1e-9),
    (Exchange(1, "Medp", 0.0, 0.5),),
)
FIT_KEYS = ["ads.S.Gamma", "ads.ET1.E0", "ads.ET1.ks", "X1.k_des"]
# Start values a user might type: 20–40 % off Γ, k_s and k_des, 20 mV off E⁰′.
START = {"ads.S.Gamma": 1.3e-9, "ads.ET1.E0": 0.19, "ads.ET1.ks": 3.5, "X1.k_des": 0.35}
RATES_MV = (50, 200, 1000)
E_START, E_VERTEX = -0.1, 0.7
STEP_V = 0.005  # sampling interval in potential, as a potentiostat's E step


def start_model() -> MixedModel:
    """The truth with the fitted parameters moved to their start values."""
    model = TRUTH
    for key, value in START.items():
        model = model.with_value(key, value)
    return model


def simulate(mv: int, electrode: Electrode = ELECTRODE) -> mixed.MixedResult:
    """The noise-free CV of the true model at `mv` mV/s on `electrode`, 5 mV sampling."""
    wave = Waveform("CV", E_START, E_VERTEX, mv / 1000)
    n = round(2 * (E_VERTEX - E_START) / STEP_V)
    t = np.linspace(0.0, surface.duration(wave), n + 1)
    return mixed.simulate(TRUTH, electrode, wave, t)


def summary(rates: tuple[int, ...] = RATES_MV) -> list[dict]:
    """Per scan rate (mV/s) and electrode: anodic and cathodic charge over the layer's charge
    F·A₀·Γ_T (n = 1), and the fraction of Γ_T left on the electrode at the end (noise-free)."""
    rows = []
    q0 = FARADAY * ELECTRODE.area_m2 * TRUTH.surface.Gamma_mol_cm2 * MOL_CM2_TO_MOL_M2
    for mv in rates:
        for name, electrode in (("sphere", ELECTRODE), ("plane", PLANE)):
            sim = simulate(mv, electrode)
            # the current is each output time's bin average (mixed module docstring):
            # bins between midpoints of neighbouring times, closed by the first and last
            # times, so current × bin width is each bin's charge exactly
            t = sim.time
            edges = np.concatenate([t[:1], (t[1:] + t[:-1]) / 2, t[-1:]])
            dq = np.diff(edges) * sim.current
            left = sim.gamma[-1].sum() / (TRUTH.surface.Gamma_mol_cm2 * MOL_CM2_TO_MOL_M2)
            rows.append({"mV/s": mv, "electrode": name, "anodic/Q0": dq[dq > 0].sum() / q0,
                         "cathodic/Q0": -dq[dq < 0].sum() / q0, "left": left})  # fmt: skip
    return rows


def main() -> None:
    """Simulate the release on the sphere, add noise, write one file per rate and fit.yaml."""
    OUT.mkdir(exist_ok=True)
    for k, mv in enumerate(RATES_MV):
        sim = simulate(mv)
        # Seeded per file so the examples are byte-for-byte reproducible (noise.py).
        i = add_noise(sim.current.copy(), NoiseSpec(0.005, seed=k))
        # Explicit encoding and newline: the platform defaults would give other bytes on Windows.
        with open(OUT / f"med_sphere_{mv}mVs.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write(
                f"Dec. 13, 2026\nCyclic Voltammetry\nScan Rate (V/s) = {mv / 1000:g}\n\n"
                "Potential/V, Current/nA\n"
            )
            f.writelines(f"{e:.4f}, {c:.5e}\n" for e, c in zip(sim.potential, i * 1e9))
    cfg = FitConfig(
        chemistry=start_model(),
        electrode=ELECTRODE,
        waveform=Waveform("CV", E_START, E_VERTEX, 0.2),
        fit=list(FIT_KEYS),
        max_iterations=60,
        read=ReadSpec(potential=0, current=1, current_unit="nA", pattern="med_sphere_*.txt"),
        numerics=replace(Numerics(), engine="native"),
    )
    (OUT / "fit.yaml").write_text(to_yaml(cfg), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
    for row in summary():
        print(row)
