"""
params.py — simulation inputs in laboratory units, and their conversion to SI.

The interface speaks the units people write in a lab notebook (cm²/s, mM, cm/s,
mm², µm). The solvers work in SI, so every conversion happens here, once, and nowhere
else.

Inputs:  values typed in the app or read from a saved manifest.
Outputs: frozen dataclasses with `.to_si()` helpers used by engine.py.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal

# Unit factors to SI. 1 mM = 1 mol/m³, so concentration needs no factor.
CM2_S_TO_M2_S = 1e-4
CM_S_TO_M_S = 1e-2
MM2_TO_M2 = 1e-6
UM_TO_M = 1e-6

Mechanism = Literal["E", "EC", "EC'"]
Kinetics = Literal["nernst", "butler_volmer", "marcus"]
GeometryName = Literal["planar", "sphere", "hemisphere", "cylinder"]
TechniqueName = Literal["CV", "LSV", "CA", "NPV", "DPV", "SWV"]
# Pulse techniques: a programme of constant legs compiled from a `Pulse` block,
# sampled per leg (echemlab.pulse); native engine only
PULSE_TECHNIQUES = ("NPV", "DPV", "SWV")
# "auto" (the default) and "native": the native core for every model (second-order
# steps included); engine.resolve_engine decides
EngineName = Literal["auto", "native"]
ENGINES = ("auto", "native")
# Engines retired, and what a saved file (fit.yaml, session) that names one reads as
# (retired_engine): Soft Potato, the 1.x engine and 2.0-dev cross-check, left the runtime in
# 2.0; echem-lab was built on and validated against it, and its files run on the native
# core, which agrees with it within 1e-4 of i_p on the closed-form tests.
RETIRED_ENGINES = {"softpotato": "auto"}
RETIRED_ENGINE_NOTE = (
    "Soft Potato engine retired in echem-lab 2.0: the file's numerics.engine "
    "'softpotato' reads as 'auto' (echem-lab native)"
)
# How a step marked fast runs: "lumped" (the default) merges its forms into one
# species split by K before the engine sees it (lumping.py); "algebraic" keeps every form
# and holds the step at equilibrium by a multiplier row per node, on the native core
# (solution.simulate(equilibrium="algebraic")): it runs what lumping refuses.
EquilibriumName = Literal["lumped", "algebraic"]
EQUILIBRIA = ("lumped", "algebraic")
# Spatial grid policy of the native core (echemlab.grid): "fixed", the a-priori
# geometric mesh (the default), or "adaptive", opt-in: a first run on it, then the run on a
# static patch refined where the first run's profiles need it.
GridName = Literal["fixed", "adaptive"]
GRID_POLICIES = ("fixed", "adaptive")
# Numerics.grid_plan of an adaptive run's own first run (grid.first_run_spec's mesh)
GRID_FIRST_RUN = "first run"


@dataclass(frozen=True)
class Chemistry:
    """Redox couple Ox + n e⁻ ⇌ Red, its kinetics and an optional coupled chemical step."""

    E0: float = 0.0  # formal potential, V vs. the reference used in the experiment
    n: int = 1
    D_ox_cm2_s: float = 7.0e-6  # ferricyanide in 0.1 M KCl is ~7e-6 cm²/s
    D_red_cm2_s: float = 7.0e-6
    c_ox_mM: float = 1.0
    c_red_mM: float = 0.0
    kinetics: Kinetics = "nernst"
    k0_cm_s: float = 1.0e-2
    alpha: float = 0.5  # Butler–Volmer only
    # Marcus–Hush–Chidsey only: reorganisation energy, eV (outer-sphere couples ~0.3-2 eV)
    lambda_eV: float = 1.0
    mechanism: Mechanism = "E"
    # EC: first-order decay of the electrogenerated species (s⁻¹).
    # EC': pseudo-first-order regeneration of the starting species (s⁻¹).
    k_chem_s: float = 1.0
    Ru_ohm: float = 0.0  # uncompensated resistance, Ω; 0 = none (engine iterates E - i·R_u)
    # Temperature, K: enters F/RT only; D, k0, E0, α, λ are the values at this temperature.
    T_K: float = 298.15

    def validate(self) -> None:
        """Raise ValueError when the inputs cannot describe a physical system."""
        if self.n < 1:
            raise ValueError("n must be a positive integer")
        if min(self.D_ox_cm2_s, self.D_red_cm2_s) <= 0:
            raise ValueError("diffusion coefficients must be positive")
        if self.c_ox_mM < 0 or self.c_red_mM < 0:
            raise ValueError("concentrations cannot be negative")
        if self.c_ox_mM == 0 and self.c_red_mM == 0:
            raise ValueError("at least one of Ox or Red needs a bulk concentration")
        if self.kinetics in ("butler_volmer", "marcus") and not self.k0_cm_s > 0:
            raise ValueError("k0 must be positive")
        if self.kinetics == "marcus":
            from .surface import MARCUS_LAMBDA_RANGE_EV  # surface imports params

            lo, hi = MARCUS_LAMBDA_RANGE_EV
            if not lo <= self.lambda_eV <= hi:
                raise ValueError(f"lambda must lie in [{lo}, {hi}] eV")
            if self.n != 1:
                raise ValueError("Marcus kinetics is defined for n = 1 only")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must lie strictly between 0 and 1")
        if self.mechanism != "E" and self.k_chem_s < 0:
            raise ValueError("chemical rate constant cannot be negative")
        if not (math.isfinite(self.Ru_ohm) and self.Ru_ohm >= 0):
            raise ValueError("Ru must be finite and ≥ 0 Ω")
        if not (math.isfinite(self.T_K) and self.T_K > 0):
            raise ValueError("T must be finite and > 0 K")

    @property
    def starts_reduced(self) -> bool:
        """True when Red is the bulk species, so the first sweep is anodic."""
        return self.c_ox_mM == 0


DEFAULT_AREA_MM2 = 7.07  # 3 mm diameter disc, the usual glassy carbon / SPE size


def _positive(x: float) -> bool:
    """True for a finite, strictly positive number (NaN and inf are not lengths)."""
    return math.isfinite(x) and x > 0


@dataclass(frozen=True)
class Electrode:
    """Working electrode geometry; only the fields of the chosen geometry are used."""

    geometry: GeometryName = "planar"
    area_mm2: float = DEFAULT_AREA_MM2
    radius_um: float = 5.0
    length_mm: float = 1.0  # cylinder (wire, fibre) only
    # Planar disc given by its radius: area_mm2 is then πr², set here and never typed, so
    # the radius a user measured is what the manifest records. None = area given directly.
    disc_radius_mm: float | None = None

    def __post_init__(self) -> None:
        """Derive the planar area from the disc radius when one is given."""
        if self.disc_radius_mm is None:
            return
        area = math.pi * self.disc_radius_mm**2
        # replace(disc, area_mm2=x) would otherwise be overwritten silently by πr²; an
        # area that is neither the default nor πr² says the caller meant both, which is
        # ambiguous.
        given = self.area_mm2
        if given != DEFAULT_AREA_MM2 and not math.isclose(given, area, rel_tol=1e-12):
            raise ValueError(
                "give disc_radius_mm or area_mm2, not both (a new radius: Electrode.disc(r))"
            )
        object.__setattr__(self, "area_mm2", area)

    @classmethod
    def disc(cls, radius_mm: float) -> Electrode:
        """Planar disc electrode of the given radius (mm)."""
        return cls(geometry="planar", disc_radius_mm=radius_mm)

    @property
    def area_m2(self) -> float:
        """Active area A₀ in m²: planar as given, sphere 4πr₀², hemisphere 2πr₀², cylinder
        2πr₀L (its ends neglected)."""
        r0 = self.radius_um * UM_TO_M
        if self.geometry == "planar":
            return self.area_mm2 * MM2_TO_M2
        if self.geometry == "sphere":
            return 4.0 * math.pi * r0**2
        if self.geometry == "hemisphere":
            return 2.0 * math.pi * r0**2
        return 2.0 * math.pi * r0 * self.length_mm * 1e-3

    def validate(self) -> None:
        """Raise ValueError when the geometry is not physical."""
        if self.disc_radius_mm is not None and self.geometry != "planar":
            raise ValueError("a disc radius applies to the planar geometry only")
        if self.disc_radius_mm is not None and not _positive(self.disc_radius_mm):
            raise ValueError("disc radius must be positive and finite")
        if self.geometry == "planar" and not _positive(self.area_mm2):
            raise ValueError("area must be positive and finite")
        if self.geometry != "planar" and not _positive(self.radius_um):
            raise ValueError("radius must be positive and finite")
        if self.geometry == "cylinder" and not _positive(self.length_mm):
            raise ValueError("length must be positive and finite")


AcquisitionMode = Literal["ramp", "staircase"]
Sampling = Literal["averaged", "sampled"]
ACQUISITION_MODES = ("ramp", "staircase")
SAMPLINGS = ("averaged", "sampled")
# What a datum is: the current (every technique) or, for a CA, the
# charge passed since the step, q(t) − q(0⁻) (chronocoulometry: a charge observation of a
# CA programme, not a technique of its own). A file without the key reads "current".
ObservationName = Literal["current", "charge"]
OBSERVATIONS = ("current", "charge")
# Import defaults per instrument: PalmSens samples the current at the
# end of each potential step. Autolab and BioLogic are named so that asking for them says
# why there is no default (their modes are not confirmed yet): never a guessed one.
INSTRUMENTS_WITHOUT_DEFAULT = ("autolab", "biologic")


@dataclass(frozen=True)
class Acquisition:
    """How the instrument made each datum of a CV or LSV (echem-lab 2.0).

    mode "ramp" (the default, and what every file without this block reads as): the
    potential is a linear ramp and each datum is a bin average (programme.ramp_windows,
    1.x's rule). "staircase": one constant step of `step_V` per Δt = ΔE/v, each datum one
    step, "averaged" over the whole step or "sampled" at t0 + γ·Δt (a point when `window_s`
    is 0, else the mean over the `window_s` seconds ending there). programme.compile_waveform
    turns this block into rows. A path that cannot run a staircase refuses it by name
    (Waveform.require_ramp).

    end_of_step_sampling: provenance, not a reading rule. The data come from an instrument
    that samples at the end of each step (PalmSens), yet are read as a ramp, as 1.x read
    them; their results are unchanged, and a refit on the staircase model may move them.
    Set by the translator on old PalmSens-origin files (config.py); allowed with "ramp"
    only.
    """

    mode: AcquisitionMode = "ramp"
    sampling: Sampling = "averaged"
    step_V: float | None = None  # ΔE of a staircase, V
    gamma: float = 1.0  # where a sampled datum sits in its step, (0, 1]; 1 = its end
    window_s: float = 0.0  # width of a sampled datum's window, s (0: a point)
    end_of_step_sampling: bool = False

    def validate(self, technique: str = "CV") -> None:
        """Raise ValueError for a mode, sampling or setting that does not apply."""
        if self.mode not in ACQUISITION_MODES:
            raise ValueError(f"acquisition mode must be one of {ACQUISITION_MODES}")
        if self.sampling not in SAMPLINGS:
            raise ValueError(f"acquisition sampling must be one of {SAMPLINGS}")
        if not isinstance(self.end_of_step_sampling, bool):
            raise ValueError("end_of_step_sampling must be true or false")
        if technique == "CA":
            if self != Acquisition():
                raise ValueError(
                    "the acquisition block applies to a CV or LSV: a CA is sampled at its times"
                )
            return
        if self.mode == "ramp":
            if self.sampling != "averaged" or self.step_V is not None:
                raise ValueError("a ramp is read with bin averages: no sampling or step")
            if self.gamma != 1.0 or self.window_s != 0.0:
                raise ValueError("γ and the window apply to a sampled staircase only")
            return
        if self.end_of_step_sampling:
            raise ValueError("end_of_step_sampling marks data read as a ramp, not a staircase")
        if self.step_V is None or not _positive(self.step_V):
            raise ValueError("a staircase needs its step, step_V > 0 V")
        if self.sampling == "averaged" and (self.gamma != 1.0 or self.window_s != 0.0):
            raise ValueError("an averaged staircase reads whole steps: no γ or window")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("γ must lie in (0, 1]")
        if not (math.isfinite(self.window_s) and self.window_s >= 0):
            raise ValueError("the sampling window must be a finite time ≥ 0 s")


# Whether a fit's per-file default for a PalmSens session is the staircase of
# `import_acquisition` (True) or 1.x's ramp with bin averages (False). Master switch; on
# for solution models at R_u = 0 only, whose staircase runs by exact propagation (a staircase CV
# costs 11× a ramp simulation of the same data; the default requires ≤ 20×). Behind
# R_u the staircase still runs on Radau restarted per step (~31 ms per step), so those
# sessions keep the ramp and the Fit tab says the staircase is selectable per file
# (app_parts.fit_cv.default_acquisition, staircase_note). Simulate never read this default.
PALMSENS_FIT_DEFAULT_STAIRCASE = True


def import_acquisition(instrument: str, step_V: float) -> Acquisition:
    """The acquisition an imported file of `instrument` defaults to, selectable per
    instrument, never inferred from the data. PalmSens: a staircase sampled at
    the end of each step of `step_V` (the method's E step). Autolab and BioLogic: refused,
    their modes are not confirmed; the acquisition must be given explicitly."""
    name = instrument.strip().lower()
    if name == "palmsens":
        acq = Acquisition("staircase", "sampled", step_V=float(step_V))
        acq.validate()
        return acq
    if name in INSTRUMENTS_WITHOUT_DEFAULT:
        raise ValueError(
            f"{instrument}: its acquisition mode is not known yet (sampled or averaged, "
            "current integration): give the acquisition block explicitly"
        )
    raise ValueError(f"no acquisition default for instrument {instrument!r}")


# Most legs a pulse programme may have: refused above it, never capped. Measured 20-35 ms
# per restarted leg, so 2,500 legs are 50-90 s per simulation before the own integrator's
# cheap restarts; the per-leg cost measured later on the core kept the limit at 2,500.
MAX_PULSE_LEGS = 2500
PULSE_LEG_COST_S = 0.035  # upper per-leg cost measured, for the refusal's estimate
# Per-leg cost behind R_u > 0: measured 29-78 ms per leg
# there; the limit stays 2,500 legs, only the refusal's estimate changes.
PULSE_LEG_COST_RU_S = 0.080
SWV_RESIDUALS = ("net", "stacked")


@dataclass(frozen=True)
class Pulse:
    """The pulse family's parameters (an own class, not more
    `Waveform` fields), in Bard, Faulkner & White 2022 §§8.2-8.5's notation.

    The data run from `Waveform.E_start` towards `E_end` in steps of `step_V`
    (ΔE_step for NPV and DPV, ΔE_s for SWV); the direction s = ±1 is the sign of
    E_end − E_start, and the last datum is the last step not past E_end.

    - NPV: per datum k a base leg at `E_base` (t_base_s), then a pulse leg at
      E_k = E_start + s·(k−1)·ΔE_step (t_pulse_s); datum = S(pulse); x = E_k. RPV is
      NPV with E_base in the limiting region (Bard §8.3).
    - DPV: per datum a base leg at E_k (t_base_s), then a pulse at E_k + `pulse_V`
      (t_pulse_s; signed, with the scan unless `pulse_against_scan`); datum
      δi = S(pulse) − S(base) (Bard eq. 8.4.7); x = E_k, the base potential.
    - SWV (Osteryoung): per tread E_k = E_start + s·(k−1)·ΔE_s a forward half-cycle at
      E_k + s·`amplitude_V` and a reverse one at E_k − s·`amplitude_V`, each t_pulse_s
      (Bard's t_p; f = 1/(2t_p)); amplitude_V is Bard's ΔE_p, half the peak-to-peak.
      Data i_f, i_r and Δi = i_f − i_r (Bard eq. 8.5.1, §8.5.1); x = E_k. `cyclic`:
      the staircase reverses at the last tread and returns to E_start (CSWV, Bard
      §8.5.4, p. 381), the pulses following the new direction (p. 376's definition of
      the forward pulse, which §8.5.4 does not restate). `residual`: what a fit compares, Δi
      ("net", the default) or i_f and i_r stacked.

    An optional quiet leg (t_quiet_s > 0) at the rest potential comes first: E_base for
    NPV, E_start otherwise; the cell rests there before t = 0. Each sample S(leg) is the
    current at the leg's end (`sampling` "sampled", a point, its left limit) or its mean
    over the last `window_s` seconds ("averaged"; absolute seconds for every leg). Currents
    carry the IUPAC sign: a reductive DPV or SWV reads a negative δi or Δi peak (Bard plots
    them cathodic up).
    """

    E_end: float = -0.5
    step_V: float = 0.005
    t_pulse_s: float = 0.05
    t_base_s: float | None = None  # NPV, DPV
    E_base: float | None = None  # NPV
    pulse_V: float | None = None  # DPV, signed
    amplitude_V: float | None = None  # SWV, > 0
    t_quiet_s: float = 0.0
    sampling: Sampling = "sampled"
    window_s: float = 0.0
    pulse_against_scan: bool = False  # DPV
    cyclic: bool = False  # SWV (CSWV)
    residual: str = "net"  # SWV: "net" (Δi) or "stacked" (i_f and i_r)

    def direction(self, E_start: float) -> float:
        """s = ±1, the scan direction from E_start to E_end."""
        return math.copysign(1.0, self.E_end - E_start)

    def n_data(self, E_start: float) -> int:
        """Number of potentials E_k from E_start towards E_end (not past it), one way."""
        return int(math.floor(abs(self.E_end - E_start) / self.step_V + 1e-9)) + 1

    def n_legs(self, technique: str, E_start: float) -> int:
        """Legs of the programme, the quiet leg included."""
        n = self.n_data(E_start)
        if technique == "SWV" and self.cyclic:
            n = 2 * n - 1
        return 2 * n + (self.t_quiet_s > 0)

    def validate(self, technique: str, E_start: float, Ru_ohm: float = 0.0) -> None:
        """Raise ValueError for a value that does not describe this pulse technique.
        `Ru_ohm` > 0 only sets the per-leg cost quoted by the leg-limit refusal."""
        if technique not in PULSE_TECHNIQUES:
            raise ValueError(f"a pulse block applies to {', '.join(PULSE_TECHNIQUES)} only")
        floats = [self.E_end, self.step_V, self.t_pulse_s, self.t_quiet_s, self.window_s]
        if not all(math.isfinite(float(v)) for v in floats + [E_start]):
            raise ValueError("pulse values must be finite")
        if not self.step_V > 0:
            raise ValueError("the potential step must be > 0 V (the direction comes "
                             "from E_start → E_end)")  # fmt: skip
        if self.E_end == E_start:
            raise ValueError("E_end must differ from E_start")
        if self.n_data(E_start) < 2:
            raise ValueError("a pulse scan needs at least two data: E_end is less than one "
                             "step from E_start")  # fmt: skip
        if not self.t_pulse_s > 0:
            raise ValueError("the pulse duration must be > 0 s")
        if not self.t_quiet_s >= 0:
            raise ValueError("the quiet time must be ≥ 0 s")
        for flag in ("pulse_against_scan", "cyclic"):
            if not isinstance(getattr(self, flag), bool):
                raise ValueError(f"{flag} must be true or false")
        based = technique in ("NPV", "DPV")
        given = {"t_base_s": based, "E_base": technique == "NPV",
                 "pulse_V": technique == "DPV", "amplitude_V": technique == "SWV"}  # fmt: skip
        for name, needed in given.items():
            value = getattr(self, name)
            if needed and value is None:
                raise ValueError(f"{technique} needs {name}")
            if not needed and value is not None:
                raise ValueError(f"{name} does not apply to {technique}")
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if based and not self.t_base_s > 0:
            raise ValueError("the base duration must be > 0 s")
        if technique == "DPV":
            if self.pulse_V == 0:
                raise ValueError("the DPV pulse height must not be 0 V")
            with_scan = math.copysign(1.0, self.pulse_V) == self.direction(E_start)
            if not with_scan and not self.pulse_against_scan:
                raise ValueError("the DPV pulse goes against the scan direction: set "
                                 "pulse_against_scan if that is meant")  # fmt: skip
            if with_scan and self.pulse_against_scan:
                raise ValueError("pulse_against_scan is set but the pulse follows the scan")
        elif self.pulse_against_scan:
            raise ValueError("pulse_against_scan applies to DPV only")
        if technique == "SWV" and not self.amplitude_V > 0:
            raise ValueError("the SWV amplitude (ΔE_p, half the peak-to-peak) must be > 0 V")
        if self.cyclic and technique != "SWV":
            raise ValueError("cyclic applies to SWV only")
        if self.residual not in SWV_RESIDUALS:
            raise ValueError(f"residual must be one of {SWV_RESIDUALS}")
        if self.residual != "net" and technique != "SWV":
            raise ValueError("a stacked residual applies to SWV only")
        if self.sampling not in SAMPLINGS:
            raise ValueError(f"pulse sampling must be one of {SAMPLINGS}")
        sampled_legs = [self.t_pulse_s] + ([self.t_base_s] if technique == "DPV" else [])
        if self.sampling == "sampled":
            if self.window_s != 0:
                raise ValueError("a sampled pulse datum is a point: window_s must be 0 "
                                 "(or choose averaged)")  # fmt: skip
        elif not 0 < self.window_s <= min(sampled_legs) * (1 + 1e-12):
            raise ValueError(f"the averaging window must lie in (0, {min(sampled_legs):g}] s, "
                             "the shortest sampled leg")  # fmt: skip
        legs = self.n_legs(technique, E_start)
        leg_cost = PULSE_LEG_COST_RU_S if Ru_ohm > 0 else PULSE_LEG_COST_S
        if legs > MAX_PULSE_LEGS:
            raise ValueError(
                f"{technique}: {legs} legs is above the limit of {MAX_PULSE_LEGS} (about "
                f"{legs * leg_cost:.0f} s per simulation before cheap restarts): use "
                "a larger step or a shorter scan"
            )


@dataclass(frozen=True)
class Waveform:
    """Potential programme: CV, LSV or a single potential step (CA), and how its data
    were acquired (`acquisition`; the default is 1.x's ramp with bin averages)."""

    technique: TechniqueName = "CV"
    E_start: float = 0.5
    E_vertex: float = -0.5  # CV switching potential, or LSV end potential
    scan_rate_V_s: float = 0.1
    n_cycles: int = 1
    E_step: float = -0.5  # CA only
    duration_s: float = 2.0  # CA only
    # CV second vertex: E_start → E_vertex → E_vertex2 → E_start, the three-segment scan
    # PSTrace and NOVA run when E_start lies between the vertices. None (or E_start) is
    # the two-segment E_start → E_vertex → E_start.
    E_vertex2: float | None = None
    acquisition: Acquisition = Acquisition()
    # "charge": chronocoulometry, q(t) − q(0⁻) of a CA (C), the integration origin the
    # rest before the step (programme.Charge); "current" otherwise
    observation: ObservationName = "current"
    # NPV, DPV and SWV: the pulse family's own block; None for every other technique
    pulse: Pulse | None = None

    def __post_init__(self) -> None:
        """Accept the acquisition and pulse blocks as mappings (a saved file, a manifest)."""
        pulse = self.pulse
        if isinstance(pulse, dict):
            known = {f.name for f in fields(Pulse)}
            unknown = set(pulse) - known
            if unknown:
                raise ValueError(f"unknown pulse keys: {sorted(unknown)}")
            object.__setattr__(self, "pulse", Pulse(**pulse))
        elif pulse is not None and not isinstance(pulse, Pulse):
            raise ValueError("pulse must be a mapping of its keys to values")
        acq = self.acquisition
        if acq is None:
            object.__setattr__(self, "acquisition", Acquisition())
        elif isinstance(acq, dict):
            known = {f.name for f in fields(Acquisition)}
            unknown = set(acq) - known
            if unknown:
                raise ValueError(f"unknown acquisition keys: {sorted(unknown)}")
            object.__setattr__(self, "acquisition", Acquisition(**acq))
        elif not isinstance(acq, Acquisition):
            raise ValueError("acquisition must be a mapping of its keys to values")

    @property
    def is_ramp(self) -> bool:
        """True when the data are read as 1.x read them: a ramp (or a CA of currents)."""
        return (self.acquisition.mode == "ramp" and self.observation == "current"
                and not self.is_pulse)  # fmt: skip

    @property
    def is_pulse(self) -> bool:
        """True for NPV, DPV and SWV (the pulse family)."""
        return self.technique in PULSE_TECHNIQUES

    def require_ramp(self, where: str) -> None:
        """Raise ValueError when `where` cannot read this waveform's staircase."""
        if not self.is_ramp:
            what = ("a pulse technique" if self.is_pulse
                    else "a staircase" if self.acquisition.mode != "ramp"
                    else "chronocoulometry")  # fmt: skip
            raise ValueError(
                f"{where} reads a ramp only: {what} runs on the native core "
                "(engine.run for solution models; surface.simulate and mixed.simulate "
                "for layers)"
            )

    @property
    def three_segment(self) -> bool:
        """True for a CV whose second vertex is not the start potential."""
        return (self.technique == "CV" and self.E_vertex2 is not None
                and self.E_vertex2 != self.E_start)  # fmt: skip

    def cycle_path(self) -> tuple[float, ...]:
        """Potentials one cycle passes through, in order (LSV: start and end)."""
        if self.technique == "LSV":
            return (self.E_start, self.E_vertex)
        if self.three_segment:
            return (self.E_start, self.E_vertex, self.E_vertex2, self.E_start)
        return (self.E_start, self.E_vertex, self.E_start)

    @property
    def travel_V(self) -> float:
        """Total potential travelled by the whole CV/LSV programme, V."""
        path = self.cycle_path()
        per_cycle = sum(abs(b - a) for a, b in zip(path, path[1:]))
        return per_cycle * (self.n_cycles if self.technique == "CV" else 1)

    def validate(self, Ru_ohm: float = 0.0) -> None:
        """Raise ValueError when the programme is empty or reversed on itself. `Ru_ohm`
        only sets the cost estimate in a pulse's leg-limit refusal."""
        if self.is_pulse or self.pulse is not None:
            self._validate_pulse(Ru_ohm)
            return
        if self.technique in ("CV", "LSV"):
            if not (math.isfinite(self.scan_rate_V_s) and self.scan_rate_V_s > 0):
                raise ValueError("scan rate must be positive")
            if self.E_start == self.E_vertex:
                raise ValueError("start and vertex potentials must differ")
            if self.n_cycles < 1:
                raise ValueError("at least one cycle is needed")
            if self.E_vertex2 is not None:
                if self.technique != "CV":
                    raise ValueError("a second vertex applies to CV only")
                if not math.isfinite(self.E_vertex2):
                    raise ValueError("second vertex must be a finite potential")
                if self.E_vertex2 == self.E_vertex:
                    raise ValueError("the two vertices must differ")
                # Only E_start between the vertices is a three-segment scan; a second
                # vertex on E_vertex's side would make E_vertex no turning point, and
                # every reading of the forward and reverse sweeps relies on it.
                if self.E_vertex2 != self.E_start and (
                    (self.E_vertex2 - self.E_start) * (self.E_vertex - self.E_start) > 0
                ):
                    raise ValueError(
                        "the second vertex must lie on the other side of E_start from E_vertex"
                    )
        elif self.duration_s <= 0:
            raise ValueError("step duration must be positive")
        if self.observation not in OBSERVATIONS:
            raise ValueError(f"observation must be one of {OBSERVATIONS}")
        if self.observation == "charge" and self.technique != "CA":
            raise ValueError("a charge observation (chronocoulometry) is made on a CA")
        self.acquisition.validate(self.technique)

    def _validate_pulse(self, Ru_ohm: float = 0.0) -> None:
        """A pulse technique carries its block and nothing of the other families'."""
        if not self.is_pulse:
            raise ValueError(f"a pulse block applies to {', '.join(PULSE_TECHNIQUES)} only, "
                             f"not {self.technique}")  # fmt: skip
        if self.pulse is None:
            raise ValueError(f"{self.technique} needs its pulse block")
        if self.acquisition != Acquisition():
            raise ValueError("a pulse technique is sampled through its pulse block: no "
                             "acquisition block")  # fmt: skip
        if self.observation != "current":
            raise ValueError("a pulse technique observes currents")
        if self.E_vertex2 is not None:
            raise ValueError("a second vertex applies to CV only")
        self.pulse.validate(self.technique, self.E_start, Ru_ohm)


# Tightest integrator tolerance that still helps. Measured on the wide-window
# case of engine.SOLVER_RTOL (n·E = ±1 V, ψ = 10, ΔE_p 59.85 mV): 1e-8 to 1e-10 agree to
# 0.01 mV at any mesh; 1e-11 drifts by 0.02 mV and 1e-12 reads 59.42 mV (58.93 on a mesh
# four times finer): below 1e-10 round-off wins, and a convergence check that went
# there would report a converged run as unconverged.
RTOL_FLOOR = 1e-10


@dataclass(frozen=True)
class Numerics:
    """How a solution-phase run is computed: engine, integrator tolerance, mesh refinement.

    The app offers only the presets in NUMERICS_PRESETS; raw values go through fit.yaml,
    for scripts. mesh_refine = 2 halves the first mesh step and the growth of the steps.
    engine "auto" (the default) and "native" run echem-lab's own solver (solution.py)
    for every model (engine.resolve_engine); "softpotato" was retired
    (RETIRED_ENGINES: a saved file that names it reads as "auto", retired_engine).
    It travels here because Numerics already reaches every run (fits, batch, series,
    convergence check) and every manifest. `equilibrium` (EQUILIBRIA) says how the
    steps marked fast run: lumped (the default) or as algebraic rows on the native core,
    whatever `engine` says (engine.run notes it), for the same reason.
    `grid` (GRID_POLICIES) is the native core's spatial grid: "fixed" (the default)
    or "adaptive" (echemlab.grid: a first run, then a static refined patch). `grid_plan` is
    not a user option: a frozen patched grid (grid.GridPlan) that a fit hands to the
    perturbed runs of one Jacobian; it is left out of equality, hashing and every record.
    """

    rtol: float = 1e-8  # see engine.SOLVER_RTOL for why 1e-8 and not the 1e-6 default
    mesh_refine: float = 1.0
    engine: EngineName = "auto"
    equilibrium: EquilibriumName = "lumped"
    grid: GridName = "fixed"
    grid_plan: Any = field(default=None, compare=False, repr=False)

    def validate(self) -> None:
        """Raise ValueError for a tolerance or refinement that cannot be run."""
        if not (math.isfinite(self.rtol) and RTOL_FLOOR <= self.rtol < 1):
            raise ValueError(f"rtol must be in [{RTOL_FLOOR:g}, 1): tighter is round-off")
        if not (math.isfinite(self.mesh_refine) and 1 <= self.mesh_refine <= 8):
            # Above 8 the mesh grows past ~800 points per species for no measured gain.
            raise ValueError("mesh_refine must be between 1 and 8")
        if self.engine in RETIRED_ENGINES:
            raise ValueError(f"{RETIRED_ENGINE_NOTE.split(':')[0]}: use engine 'auto'")
        if self.engine not in ENGINES:
            raise ValueError(f"engine must be one of {', '.join(ENGINES)}")
        if self.equilibrium not in EQUILIBRIA:
            raise ValueError(f"equilibrium must be one of {', '.join(EQUILIBRIA)}")
        if self.grid not in GRID_POLICIES:
            raise ValueError(f"grid must be one of {', '.join(GRID_POLICIES)}")
        plan = self.grid_plan
        if plan is not None and plan != GRID_FIRST_RUN and not hasattr(plan, "dphi_face"):
            raise ValueError("grid_plan is set by a fit (grid.GridPlan), not from a file")

    def refined(self) -> Numerics:
        """The run a convergence check compares against: rtol ÷ 100 (not past RTOL_FLOOR),
        mesh twice as fine (not past the validate() limit); the same grid policy, its plan
        made anew at the finer mesh (a frozen plan is the coarse run's grid)."""
        return Numerics(rtol=max(self.rtol / 100, RTOL_FLOOR),
                        mesh_refine=min(self.mesh_refine * 2, 8.0),
                        engine=self.engine, equilibrium=self.equilibrium,
                        grid=self.grid)  # fmt: skip


# Fast: 1.x's Soft Potato default tolerance, which breaks the reverse wave on wide n·E
# windows (engine.SOLVER_RTOL); for a quick look. Strict: what a convergence check runs
# against from Normal.
NUMERICS_PRESETS = {
    "Fast": Numerics(rtol=1e-6),
    "Normal": Numerics(),
    "Strict": Numerics(rtol=1e-10, mesh_refine=2.0),
}


def retired_engine(body: dict | None) -> dict | None:
    """A saved numerics block with a retired engine (RETIRED_ENGINES) read as its successor,
    so a 1.x or 2.0-dev file that names Soft Potato still loads; anything else as
    given. The caller records RETIRED_ENGINE_NOTE where it keeps notes."""
    if not isinstance(body, dict) or body.get("engine") not in RETIRED_ENGINES:
        return body
    return {**body, "engine": RETIRED_ENGINES[body["engine"]]}


def numerics_record(numerics: Numerics, requested: str | None = None) -> dict:
    """Numerics as manifests record them: the preset name ("custom" from fit.yaml) and values.

    The grid policy only when "adaptive", as the equilibrium form.
    The preset is recognised on rtol and mesh alone: the engine is recorded beside it, as
    the one the run used; `requested`, when given, is the engine asked for
    ("auto", say), recorded as `engine_requested` beside the one that ran. The
    form of the fast steps only when not the default "lumped", as fit.yaml writes
    it: a record without it is lumped, and records of lumped runs stay as they were.
    """
    same = (numerics.rtol, numerics.mesh_refine)
    name = next(
        (k for k, v in NUMERICS_PRESETS.items() if (v.rtol, v.mesh_refine) == same), "custom"
    )
    out = {"preset": name, **asdict(replace_plan(numerics))}
    del out["grid_plan"]  # a fit's internal frozen grid, never recorded
    if requested is not None:
        out["engine_requested"] = requested
    if out["equilibrium"] == "lumped":
        del out["equilibrium"]
    if out["grid"] == "fixed":  # the default: records of fixed-grid runs unchanged
        del out["grid"]
    return out


def replace_plan(numerics: Numerics) -> Numerics:
    """`numerics` without a frozen grid plan (asdict would copy its arrays)."""
    if numerics.grid_plan is None:
        return numerics
    return Numerics(rtol=numerics.rtol, mesh_refine=numerics.mesh_refine,
                    engine=numerics.engine, equilibrium=numerics.equilibrium,
                    grid=numerics.grid)  # fmt: skip


def as_dict(*objs: Chemistry | Electrode | Waveform) -> dict:
    """Flatten parameter objects into one JSON-ready dict keyed by class name."""
    return {type(o).__name__.lower(): asdict(o) for o in objs}
