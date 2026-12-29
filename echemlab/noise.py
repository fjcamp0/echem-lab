"""
noise.py — measurement-like noise added to a simulated current.

Purpose: one function that turns a clean simulated current into one that looks recorded, so
a fit, a peak diagnostic or a lesson can be tried on realistic data before measuring. Used
by Simulate in the app and by every example generator in `examples/`.

Inputs: a current array (A), a NoiseSpec (white Gaussian σ, relative to max |i| or absolute
in A; a seed, and optionally the curve's own seed derived from it; optional slow 1/f-like
drift and ADC quantisation).
Outputs: the noisy current (A), and `record`, the dict the manifests and file headers carry.

The noise is added to the output only: no engine, mesh or model sees it.

Order, fixed so a seed always gives the same numbers:
1. white Gaussian noise, σ = level·max|i| (relative) or level (absolute, A), drawn first
   from numpy's default_rng(seed) (PCG64): with drift and quantum off, add_noise returns
   exactly i + level·max|i|·default_rng(seed).standard_normal(i.size), the expression the
   example generators used before this module existed, so their files did not change;
2. drift, drawn next from the same generator: white noise shaped to a 1/f power spectrum
   over the sample index, mean removed and scaled to RMS = drift (same scale as level);
3. quantisation last, to the nearest multiple of quantum_A (the potentiostat's current
   resolution reads the noisy signal, as an ADC does).

Which seed draws: with `curve_seed` set, the generator is default_rng(curve_seed), where
curve_seed is `curve_seed(seed, parameters)`, a SHA-256 of the user's seed and the curve's own
parameters (model, electrode, waveform, CPE as Simulate records them). Files of a series (scan
rates, windows, cycle counts…) then carry uncorrelated noise under one user seed, and the
record and the CSV header carry curve_seed, so each file reproduces on its own. Without it (a
record written before the rule, the example generators) the generator is default_rng(seed), as
before: old files and records reproduce bit for bit.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
from dataclasses import asdict, dataclass

import numpy as np

SCALES = ("relative", "absolute")
# How curve_seed is derived, as the record states it.
SEED_RULE = (
    "curve_seed = first 53 bits of SHA-256 over the canonical JSON of the seed and the "
    "curve's parameters (echemlab.noise.curve_seed)"
)


def _seed_ok(value) -> bool:
    """True for a non-negative integer that is not a bool (True is a typo, not a seed)."""
    return (isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
            and value >= 0)  # fmt: skip


def curve_seed(seed: int, parameters: dict) -> int:
    """The seed one curve's noise is drawn from: a stable hash of `seed` and `parameters`.

    SHA-256, not Python's hash() (salted per process). The parameters are dumped as JSON with
    sorted keys, so the same model, electrode and waveform give the same number on any
    machine; 53 bits so any JSON reader holds it exactly.
    """
    text = json.dumps({"seed": int(seed), "curve": parameters}, sort_keys=True,
                      ensure_ascii=True, default=repr)  # fmt: skip
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big") >> 11


@dataclass(frozen=True)
class NoiseSpec:
    """What add_noise adds: white Gaussian σ, its scale, the seed, drift and quantum."""

    # σ of the white noise: a fraction of max |i| (relative; 0.01 = 1 %) or A (absolute)
    level: float
    scale: str = "relative"
    seed: int = 0
    # RMS of the 1/f-like drift, on the same scale as level; 0 = none
    drift: float = 0.0
    # ADC current resolution in A (one least significant bit); 0 = not quantised
    quantum_A: float = 0.0
    # the curve's own seed (curve_seed(seed, parameters)); None = draw from seed (old rule)
    curve_seed: int | None = None

    def validate(self) -> None:
        """Raise ValueError on a spec add_noise cannot honour."""
        if self.scale not in SCALES:
            raise ValueError(f"noise scale must be one of {SCALES}, not {self.scale!r}")
        for name in ("level", "drift", "quantum_A"):
            v = getattr(self, name)
            # numbers.Real takes numpy scalars; a bool is a typo here, as for the seed
            real = isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))
            if not (real and math.isfinite(v) and v >= 0):
                raise ValueError(f"noise {name} must be a finite number ≥ 0, not {v!r}")
        if not _seed_ok(self.seed):
            raise ValueError(f"noise seed must be an integer ≥ 0, not {self.seed!r}")
        if self.curve_seed is not None and not _seed_ok(self.curve_seed):
            raise ValueError(f"noise curve_seed must be an integer ≥ 0, not {self.curve_seed!r}")

    @property
    def seed_used(self) -> int:
        """The seed the generator starts from: curve_seed when set, else seed."""
        return self.seed if self.curve_seed is None else self.curve_seed

    def sigma_A(self, current: np.ndarray) -> float:
        """The white noise σ in A for this current (level·max|i| or level)."""
        if self.scale == "absolute":
            return float(self.level)
        return float(self.level * np.abs(current).max()) if current.size else 0.0

    @property
    def active(self) -> bool:
        """True when the spec changes the current at all."""
        return self.level > 0 or self.drift > 0 or self.quantum_A > 0


def pink(rng: np.random.Generator, n: int) -> np.ndarray:
    """n samples of zero-mean noise with a 1/f power spectrum over the index, RMS 1.

    White Gaussian noise is shaped in the frequency domain: amplitude ∝ 1/√k at index
    frequency k ≥ 1, the k = 0 term (the mean) set to 0. On a uniform time grid (a CV) this
    is 1/f in time; on a non-uniform one (a CA's grid) it is 1/f per sample.
    """
    if n < 2:
        return np.zeros(n)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    k = np.arange(spectrum.size)
    spectrum[0] = 0.0
    spectrum[1:] /= np.sqrt(k[1:])
    out = np.fft.irfft(spectrum, n)
    rms = float(np.sqrt(np.mean(out**2)))
    return out / rms if rms > 0 else out


def add_noise(current, spec: NoiseSpec) -> np.ndarray:
    """current (A) plus the noise spec describes; a new array, the input untouched."""
    spec.validate()
    i = np.asarray(current, dtype=float)
    if not spec.active:
        return i.copy()
    rng = np.random.default_rng(spec.seed_used)
    # White first, as the example generators drew it: their files stay the same.
    out = i + spec.sigma_A(i) * rng.standard_normal(i.size)
    if spec.drift > 0:
        scale = 1.0 if spec.scale == "absolute" else float(np.abs(i).max())
        out = out + spec.drift * scale * pink(rng, i.size)
    if spec.quantum_A > 0:
        out = np.round(out / spec.quantum_A) * spec.quantum_A
    return out


def record(spec: NoiseSpec, current) -> dict:
    """The manifest's record of the noise: kind, level, seed, σ in A and how it was drawn."""
    i = np.asarray(current, dtype=float)
    # plain float/int: a numpy scalar spec (accepted by validate) must still dump to JSON
    # no curve_seed key when unset: such a record reads back as the old rule
    plain = {k: (v if isinstance(v, str) else int(v) if k in ("seed", "curve_seed") else float(v))
             for k, v in asdict(spec).items() if v is not None}  # fmt: skip
    rec = {"kind": "white Gaussian" + (" + 1/f drift" if spec.drift > 0 else ""),
           **plain, "sigma_A": spec.sigma_A(i)}  # fmt: skip
    if spec.scale == "relative":
        rec["level_means"] = "σ as a fraction of max |current| before noise"
        rec["drift_rms_A"] = spec.drift * float(np.abs(i).max()) if i.size else 0.0
    else:
        rec["level_means"] = "σ in A"
        rec["drift_rms_A"] = spec.drift
    if spec.curve_seed is None:
        rec["generator"] = "numpy.random.default_rng(seed) (PCG64); white, then drift, then ADC"
    else:
        rec["generator"] = (
            "numpy.random.default_rng(curve_seed) (PCG64); white, then drift, then ADC"
        )
        rec["seed_rule"] = SEED_RULE
    rec["added_to"] = "current_A (the noise-free current kept as noiseless_A)"
    return rec


# How header_line starts: a file that opens with it was simulated with added noise.
HEADER_START = "# echem-lab simulation with noise: "


def header_line(spec: NoiseSpec, current) -> str:
    """One comment line for a text export: what noise the current carries."""
    r = record(spec, current)
    text = (f"{HEADER_START}{r['kind']}, {spec.scale} level "
            f"{spec.level:g} (σ = {r['sigma_A']:.4g} A), seed {spec.seed}")  # fmt: skip
    if spec.curve_seed is not None:  # what reproduces this file: default_rng(curve_seed)
        text += f", curve seed {spec.curve_seed}"
    if spec.drift > 0:
        text += f", drift RMS {r['drift_rms_A']:.4g} A"
    if spec.quantum_A > 0:
        text += f", quantised to {spec.quantum_A:.4g} A"
    return text
