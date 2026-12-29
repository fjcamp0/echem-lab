"""
make_gallery.py — regenerate examples/surface_model_gallery.

One redox couple S0 ⇌ S1 + e⁻ (E⁰′ = 0.2 V, Γ_T = 1e-10 mol/cm², a 3 mm disc, 298.15 K)
written as nine surface models plus the same couple dissolved, simulated by echem-lab at
10, 30, 100, 300 and 1000 mV/s (four cycles each, -0.2 → 0.6 → -0.2 V), and read with
echem-lab's own peak diagnostics (echemlab.peaks, no baseline: the curves are faradaic
only and noiseless). Writes, next to this script:

  models/<variant>/fit.yaml   the variant as a fit configuration (its true values)
  models/<variant>/model.txt  the variant as text notation, its values as comments
  signatures.csv, .md         the signature table (peaks.measure_cycles, series_slopes)
  cvs_by_rate.png, .svg       first cycle at every rate, current divided by v
  overlay_100mVs.png, .svg    first cycle at 100 mV/s, the variants side by side
  cycles_loss.png, .svg       the four cycles of the two variants that lose material

Not measured data: values chosen to show each model's signature, not taken from any paper.

Run:  uv run python examples/surface_model_gallery/make_gallery.py
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from echemlab import batch, engine, mixed, notation, peaks, surface  # noqa: E402
from echemlab.config import FitConfig, ReadSpec, to_yaml  # noqa: E402
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec  # noqa: E402
from echemlab.mixed import Exchange, MixedModel  # noqa: E402
from echemlab.params import Electrode, Numerics, Waveform  # noqa: E402
from echemlab.surface import SurfaceCouple, SurfaceModel  # noqa: E402

OUT = Path(__file__).parent
ELECTRODE = Electrode(area_mm2=7.07)  # a 3 mm disc
AREA_M2 = ELECTRODE.area_mm2 * 1e-6
E0 = 0.2  # V, every variant's formal potential
GAMMA = 1e-10  # mol/cm², every layer's and film's total amount (the same charge, 0.68 µC)
T_K = 298.15
E_START, E_VERTEX = -0.2, 0.6  # ±0.4 V around E⁰′: past the reach of every wave
RATES_MV = (10, 30, 100, 300, 1000)
N_CYCLES = 4
OVERLAY_MV = 100
POINTS_PER_VOLT = 1000  # 1 mV between points
NATIVE = replace(Numerics(), engine="native")
F_RT = 96485.33212 / (8.314462618 * T_K)
D_SOL = 1e-5  # cm²/s, the dissolved couple and the released species
# The dissolved couple's concentration that gives the ideal layer's peak current at
# OVERLAY_MV: Laviron's I_p = F²vAΓ/4RT against Randles–Ševčík's 0.4463·FAc·√(FvD/RT).
_V = OVERLAY_MV / 1000
C_SOL_MM = round(F_RT * _V * GAMMA / 4 / (0.4463 * math.sqrt(F_RT * _V * D_SOL)) * 1e6, 3)

LAYER = SurfaceModel(couples=(SurfaceCouple(E0=E0),), Gamma_mol_cm2=GAMMA, T_K=T_K)
# The released species: P, electro-inactive in the window (its couple at -0.8 V), so it
# only diffuses away and the solution carries no current.
RELEASED = MechanismSpec(
    "released P (electro-inactive in the window)",
    (SpeciesSpec("P", D_SOL, 0.0), SpeciesSpec("Q", D_SOL, 0.0)),
    (ElectronTransfer("P", "Q", -0.8, 1, None),),
)
K_DES = 0.01  # s⁻¹: S1 lost by ~8 % per cycle at 100 mV/s, ~55 % at 10 mV/s
TAU = 1.0  # s, film: w = fvτ from 0.39 (10 mV/s, thin) to 39 (1 V/s, semi-infinite)
KS_SLOW = 1.0  # s⁻¹: Laviron's m = RTk_s/Fv from 2.6 (10 mV/s) to 0.026 (1 V/s)


@dataclass(frozen=True)
class Variant:
    """One way of writing the couple: its folder name, label, model and fitted keys."""

    slug: str
    title: str
    model: SurfaceModel | MixedModel | MechanismSpec
    fit: tuple[str, ...]
    form: str = ""  # settings the text has no syntax for (set in the surface form)


VARIANTS = (
    Variant("01_ideal_layer", "Ideal Langmuir layer", LAYER, ("S.Gamma", "ET1.E0")),
    Variant(
        "02_frumkin_attractive",
        "Attractive Frumkin (νGθ_T = 1.5)",
        replace(LAYER, beta=0.75, lam=0.75),
        ("S.Gamma", "ET1.E0", "S.lambda"),
        "Frumkin interactions β·θ_T = λ·θ_T = 0.75 (νGθ_T = 1.5)",
    ),
    Variant(
        "03_frumkin_phase",
        "Frumkin phase transition (νGθ_T = 7)",
        replace(LAYER, couples=(SurfaceCouple(E0=E0, ks_s=1e3),), beta=3.5, lam=3.5),
        ("S.Gamma", "ET1.E0", "S.lambda", "ET1.ks"),
        "Frumkin interactions β·θ_T = λ·θ_T = 3.5 (νGθ_T = 7)",
    ),
    Variant(
        "04_e0_dispersion",
        "E⁰′ dispersion (σ = 50 mV)",
        replace(LAYER, sigma_E0_V=0.05),
        ("S.Gamma", "ET1.E0", "S.sigma_E0"),
        "Gaussian E⁰′ dispersion σ = 0.05 V",
    ),
    Variant(
        "05_kinetic_layer",
        "Butler–Volmer layer (k_s = 1 s⁻¹)",
        replace(LAYER, couples=(SurfaceCouple(E0=E0, ks_s=KS_SLOW),)),
        ("S.Gamma", "ET1.E0", "ET1.ks", "ET1.alpha"),
    ),
    Variant(
        "06_nernstian_film",
        "Nernstian finite film (τ = 1 s)",
        replace(LAYER, tau_film_s=TAU),
        ("S.Gamma", "ET1.E0", "S.tau_film"),
    ),
    Variant(
        "07_kinetic_film",
        "Kinetic finite film (τ = 1 s, k_s = 1 s⁻¹)",
        replace(LAYER, couples=(SurfaceCouple(E0=E0, ks_s=KS_SLOW),), tau_film_s=TAU),
        ("S.Gamma", "ET1.E0", "S.tau_film", "ET1.ks"),
    ),
    Variant(
        "08a_layer_loss",
        "Layer losing S1 (k_des = 0.01 s⁻¹)",
        MixedModel(RELEASED, LAYER, (Exchange(1, "P", 0.0, K_DES),)),
        ("ads.S.Gamma", "ads.ET1.E0", "X1.k_des"),
    ),
    Variant(
        "08b_film_loss",
        "Film losing S1 (τ = 1 s, k_des = 0.01 s⁻¹)",
        MixedModel(RELEASED, replace(LAYER, tau_film_s=TAU), (Exchange(1, "P", 0.0, K_DES),)),
        ("ads.S.Gamma", "ads.ET1.E0", "ads.S.tau_film", "X1.k_des"),
    ),
    Variant(
        "09_dissolved",
        f"Dissolved couple (diffusion, {C_SOL_MM:g} mM)",
        MechanismSpec(
            "S0/S1 dissolved",
            (SpeciesSpec("S0", D_SOL, C_SOL_MM), SpeciesSpec("S1", D_SOL, 0.0)),
            (ElectronTransfer("S1", "S0", E0, 1, None),),
        ),
        ("ET1.E0", "D.all"),
    ),
)
SPEC = peaks.BaselineSpec(method="none")  # faradaic, noiseless curves: nothing to remove

# Sequential blues for the scan rates (light → dark = slow → fast); categorical slots for
# the overlay, the ideal layer in grey as every panel's reference.
RATE_COLOURS = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e")
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")
REFERENCE_GREY = "#666666"
OVERLAY_GROUPS = (
    ("Interactions and dispersion", ("02_frumkin_attractive", "03_frumkin_phase",
                                     "04_e0_dispersion")),
    ("Kinetics and film transport", ("05_kinetic_layer", "06_nernstian_film",
                                     "07_kinetic_film")),
    ("Loss and diffusion", ("08a_layer_loss", "08b_film_loss", "09_dissolved")),
)  # fmt: skip
COLUMNS = (
    ("variant", "Variant"),
    ("dlogIp_dlogv", "dlog I_p/dlog v"),
    ("dlogQ_dlogv", "dlog Q/dlog v"),
    ("Ep_half_mV_slow", "E_p − E_p/2, 10 mV/s (mV)"),
    ("Ep_half_mV_fast", "E_p − E_p/2, 1 V/s (mV)"),
    ("dEp_mV_slow", "ΔE_p, 10 mV/s (mV)"),
    ("dEp_mV_fast", "ΔE_p, 1 V/s (mV)"),
    ("dEpf_dlogv_mV", "dE_p,f/dlog v (mV)"),
    ("Q_uC_slow", "Q_f, 10 mV/s (µC)"),
    ("Q4_Q1_slow", "Q₄/Q₁, 10 mV/s"),
    ("Q4_Q1_fast", "Q₄/Q₁, 1 V/s"),
)


def simulate(model, mv: float, points_per_volt: int, n_cycles: int):
    """Potential (V) and current (A) of n_cycles CVs at mv mV/s."""
    wave = Waveform("CV", E_START, E_VERTEX, mv / 1000, n_cycles=n_cycles)
    if isinstance(model, SurfaceModel):
        sim = surface.simulate(model, AREA_M2, wave, points_per_volt=points_per_volt)
        return sim.potential, sim.current
    n = round(n_cycles * 2 * (E_VERTEX - E_START) * points_per_volt)
    t = np.linspace(0.0, surface.duration(wave), n + 1)
    if isinstance(model, MixedModel):
        sim = mixed.simulate(model, ELECTRODE, wave, t)
    else:
        sim = engine.run(model, ELECTRODE, wave, t, numerics=NATIVE)
    return sim.potential, sim.current


def signature(variant: Variant, curves: dict) -> dict:
    """The variant's row of the signature table, from peaks.measure_cycles on each rate."""
    rows = {}
    for mv, (E, i) in curves.items():
        rows[mv] = peaks.measure_cycles(E, i, mv / 1000, [SPEC])
    first = [r[0] for r in rows.values()]
    slopes = peaks.series_slopes(first)
    slow, fast = min(rows), max(rows)

    def get(mv, key, scale=1.0, cycle=0):
        r = rows[mv][cycle] if cycle < len(rows[mv]) else {}
        x = r.get(key)
        return x * scale if x is not None and np.isfinite(x) else math.nan

    return {
        "slug": variant.slug,
        "variant": variant.title,
        "dlogIp_dlogv": slopes["dlogIp_dlogv"],
        "dlogQ_dlogv": slopes["dlogQ_dlogv"],
        "Ep_half_mV_slow": get(slow, "f_Ep_half_V", 1e3),
        "Ep_half_mV_fast": get(fast, "f_Ep_half_V", 1e3),
        "dEp_mV_slow": get(slow, "dEp_V", 1e3),
        "dEp_mV_fast": get(fast, "dEp_V", 1e3),
        "dEpf_dlogv_mV": slopes["dEpf_dlogv_V"] * 1e3,
        "Q_uC_slow": get(slow, "f_Q_C", 1e6),
        "Q4_Q1_slow": get(slow, "Q_fwd_vs_first", cycle=-1),
        "Q4_Q1_fast": get(fast, "Q_fwd_vs_first", cycle=-1),
    }


def _fmt(key: str, x) -> str:
    """A table cell: slopes and ratios to 2–3 decimals, potentials to 0.1 mV."""
    if isinstance(x, str):
        return x
    if not np.isfinite(x):
        return "—"
    if key.startswith(("dlog", "Q4")):
        return f"{x:.3f}"
    return f"{x:.3g}" if key.startswith("Q_") else f"{x:.1f}"


def write_table(table: list[dict], out: Path) -> None:
    """signatures.csv (every digit) and signatures.md (rounded) from the rows."""
    keys = ["slug", *(k for k, _ in COLUMNS)]
    with open(out / "signatures.csv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(keys)
        for row in table:
            w.writerow([row[k] if isinstance(row[k], str) else f"{row[k]:.6g}" for k in keys])
    lines = [
        "| " + " | ".join(label for _, label in COLUMNS) + " |",
        "|" + "---|" * len(COLUMNS),
    ]
    lines += ["| " + " | ".join(_fmt(k, row[k]) for k, _ in COLUMNS) + " |" for row in table]
    (out / "signatures.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_model(variant: Variant, out: Path) -> None:
    """models/<slug>/fit.yaml and model.txt."""
    folder = out / "models" / variant.slug
    folder.mkdir(parents=True, exist_ok=True)
    m = variant.model
    native = not isinstance(m, SurfaceModel)
    cfg = FitConfig(
        chemistry=m,
        electrode=ELECTRODE,
        waveform=Waveform("CV", E_START, E_VERTEX, OVERLAY_MV / 1000),
        fit=list(variant.fit),
        read=ReadSpec(potential=0, current=1, current_unit="µA", pattern="*.txt"),
        numerics=NATIVE if native else Numerics(),
    )
    head = (f"# Surface model gallery (examples/surface_model_gallery): {variant.title}.\n"
            "# The gallery's values, not fitted to any data: start values to edit.\n")  # fmt: skip
    (folder / "fit.yaml").write_text(head + to_yaml(cfg), encoding="utf-8", newline="\n")
    r = notation.from_model(m)
    if r.problems:
        raise RuntimeError(f"{variant.slug}: {r.problems}")
    labels = {v.key: (v.label, v.unit) for v in notation.variables(r.scheme)}
    lines = [f"# {variant.title}", r.text.rstrip(), "#", "# The variables list:"]
    unused = notation.inactive(r.scheme, r.values)  # α of a Nernstian couple...
    for key, value in r.values.items():
        if key in unused or (isinstance(value, float) and math.isnan(value)):
            continue  # not used by this variant, or optional and empty (a pKa, Γ_max)
        label, unit = labels.get(key, (key, ""))
        if isinstance(value, str):  # a choice: the kinetics
            lines.append(f"#   {label} ({key}): {value}")
        else:
            lines.append(f"#   {label} ({key}) = {value:g}{' ' + unit if unit else ''}")
    if variant.form:
        lines += ["# Set in the Surface layer form (Tables), not in the text:",
                  f"#   {variant.form}"]  # fmt: skip
    (folder / "model.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _svg_png(fig, out: Path, name: str) -> None:
    """Save a figure as PNG and as SVG without a date, so reruns give the same SVG."""
    fig.savefig(out / f"{name}.png", dpi=100)
    fig.savefig(out / f"{name}.svg", metadata={"Date": None})
    plt.close(fig)


def plot(curves: dict, out: Path) -> None:
    """The three figures: CVs by rate, the overlay at OVERLAY_MV, the loss cycles."""
    plt.rcParams.update({"svg.hashsalt": "surface-model-gallery", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False})  # fmt: skip
    titles = {v.slug: v.title for v in VARIANTS}

    def cycles(E, i):
        """(E, i) of each complete cycle (batch.count_cycles)."""
        return [(E[a : b + 1], i[a : b + 1]) for a, b in batch.count_cycles(E)[0]]

    def first_cycle(E, i):
        return cycles(E, i)[0]

    fig, axes = plt.subplots(2, 5, figsize=(13, 5.4), sharex=True, layout="constrained")
    for ax, v in zip(axes.flat, VARIANTS):
        for colour, (mv, (E, i)) in zip(RATE_COLOURS, curves[v.slug].items()):
            e, c = first_cycle(E, i)
            ax.plot(e, c / (mv / 1000) * 1e6, color=colour, lw=1.2, label=f"{mv} mV/s")
        ax.set_title(titles[v.slug], fontsize=8)
        ax.axhline(0, color="#cccccc", lw=0.6)
    for ax in axes[-1]:
        ax.set_xlabel("E (V)")
    for ax in axes[:, 0]:
        ax.set_ylabel("i / v (µA·s/V)")
    axes.flat[0].legend(frameon=False, fontsize=7)
    fig.suptitle("First cycle at each scan rate, current divided by v: a layer's curves "
                 "coincide, diffusion's shrink as v^-½ (simulated)", fontsize=9)  # fmt: skip
    _svg_png(fig, out, "cvs_by_rate")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), layout="constrained")
    ideal = curves["01_ideal_layer"][OVERLAY_MV]
    for ax, (name, slugs) in zip(axes, OVERLAY_GROUPS):
        e, c = first_cycle(*ideal)
        ax.plot(e, c * 1e6, color=REFERENCE_GREY, lw=1.2, ls="--", label=titles["01_ideal_layer"])
        for colour, slug in zip(SERIES, slugs):
            e, c = first_cycle(*curves[slug][OVERLAY_MV])
            ax.plot(e, c * 1e6, color=colour, lw=1.4, label=titles[slug])
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("E (V)")
        ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    # The phase transition's jumps are ~10× the attractive layer's peak: clip the panel to
    # the smooth peaks and say how far the jumps reach.
    e, c = first_cycle(*curves["03_frumkin_phase"][OVERLAY_MV])
    lim = 1.3 * np.abs(first_cycle(*curves["02_frumkin_attractive"][OVERLAY_MV])[1]).max() * 1e6
    axes[0].set_ylim(-lim, lim)
    axes[0].text(0.02, 0.97, f"phase-transition jumps reach {c.max() * 1e6:.0f} and "
                 f"{c.min() * 1e6:.0f} µA (off scale)", transform=axes[0].transAxes,
                 fontsize=7, va="top", color="#666666")  # fmt: skip
    for ax in axes:
        ax.set_ylabel("i (µA)")
    fig.suptitle(f"First cycle at {OVERLAY_MV} mV/s, the same Γ_T and E⁰′ (simulated)", fontsize=9)
    _svg_png(fig, out, "overlay_100mVs")

    loss = ("08a_layer_loss", "08b_film_loss")
    shown = (min(RATES_MV), OVERLAY_MV)
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.4), sharex=True, layout="constrained")
    for row, slug in zip(axes, loss):
        for ax, mv in zip(row, shown):
            E, i = curves[slug][mv]
            for k, (e, c) in enumerate(cycles(E, i)):
                ax.plot(e, c / (mv / 1000) * 1e6, color=RATE_COLOURS[min(k + 1, 4)],
                        lw=1.2, label=f"cycle {k + 1}")  # fmt: skip
            ax.set_title(f"{titles[slug]}, {mv} mV/s", fontsize=8)
            ax.axhline(0, color="#cccccc", lw=0.6)
    for ax in axes[-1]:
        ax.set_xlabel("E (V)")
    for ax in axes[:, 0]:
        ax.set_ylabel("i / v (µA·s/V)")
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("Charge lost cycle by cycle: faster at slow scans, which spend longer "
                 "oxidised (simulated)", fontsize=9)  # fmt: skip
    _svg_png(fig, out, "cycles_loss")


def main(out: Path = OUT, rates=RATES_MV, points_per_volt: int = POINTS_PER_VOLT,
         n_cycles: int = N_CYCLES, figures: bool = True) -> list[dict]:  # fmt: skip
    """Simulate every variant, write the models, the table and the figures; the rows."""
    out.mkdir(parents=True, exist_ok=True)
    curves, table = {}, []
    for v in VARIANTS:
        write_model(v, out)
        curves[v.slug] = {mv: simulate(v.model, mv, points_per_volt, n_cycles) for mv in rates}
        table.append(signature(v, curves[v.slug]))
    write_table(table, out)
    if figures:
        plot(curves, out)
    return table


if __name__ == "__main__":
    main()
