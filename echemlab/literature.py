"""
literature.py — literature cases: cited models that reproduce a printed result.

A case is one self-contained YAML file, `examples/literature/<folder>/case.yaml`: a fit.yaml
(the model with the paper's values, the electrode, the waveform, numerics, and under `fit:`
the keys the paper determined) plus a `case:` block that the fit.yaml readers skip
(config.CASE_KEY). So the same file loads in the app (Simulate → *Load literature case*,
and Session → Load), in fit_folder.py, and through `echemlab.api.load_model`; the block
holds what only a case has:

    case:
      type, label           the selector's entry, "<type> — <label>": the mechanism type
                            (one of TYPES, which also orders the list) and a short name
                            (authors, year, what); label defaults to the title
      title, caption        one line each (the title names the case in the app's notes
                            and the manifest; the caption shows under the selector)
      citation, doi         the paper
      source                page, table or equation of each target
      short_citation        the paper(s) the case reproduces in short form (authors,
                            journal, volume, year, pages); files written before 2.0 call
                            it `card`, still read
      potentials            what the potentials are measured against
      public                optional, default true; false marks a case kept out of the
                            public repository (built on data that may not be published):
                            manual chapter 8 holds no section for it
      sample_mV             output spacing of the runs that measure the targets
      tolerance             {observable: absolute tolerance}, the default of every row
      targets               rows: {label, set: {series key: value}, expect: {observable:
                            value}, tol: {observable: tolerance} (optional)}
      parameters            {parameter or glob: "printed|inferred|chosen: where"}, the
                            provenance of every constant of the model (case_tables)
      slopes                optional: {observable, from, to, key, per_decade, tol}, the
                            change of an observable per decade of `key` between two rows;
                            `per_unit` in place of `per_decade` takes the change per unit
                            of a key that is already a logarithm (pH: mV per pH, the quinone case)

A row's `set` uses the series keys (series.apply: W.scan_rate, c.<species>, C1.k, P.k0_cm_s
…), applied in order to the file's model and waveform. Observables (`measure`), read on the
first forward peak of an LSV or CV of the case's first electron transfer:

- Ep_mV: E_p − E⁰ (mV, signed: a reduction peak below E⁰ is negative);
- E0_minus_Ep_n_mV: n(E⁰ − E_p) (mV), as Olmstead & Nicholson print it;
- Ep_half_mV: E_p/2 − E⁰ (mV); width_mV: |E_p − E_p/2| (mV);
- psi_p: |i_p|/(nFAc√(D nFv/RT)), c and D of the transfer's bulk species (√π χ_p);
- n_dEp_mV: n ΔE_p of a CV (mV); ratio: |i_pa/i_pc| with Nicholson's 1966 baseline;
- E_mid_mV: (E_pa + E_pc)/2 of a CV in mV, absolute (against the case's potentials, not
  E⁰ of the first transfer): the apparent E⁰′ of a reversible multi-step couple (the
  p-benzoquinone case, examples/literature/laviron1984_quinone; Laviron 1984 eq. 11);
- psi_end: the current function at the end of the forward sweep (a catalytic plateau);
  E_half_end_mV: where the forward current is half that, minus E⁰ (an S-shaped wave);
- Ep1_mV, psi_p1: the first (least extreme) forward peak, E_p − E⁰ and its current
  function, where a sweep has two (EE: series.peaks reads the largest); dEp12_mV: |E_p2 −
  E_p1|, the gap between the first two forward peaks (Polcyn & Shain 1966). Peaks are
  local maxima of prominence ≥ PEAK_PROMINENCE of the largest current, each refined on a
  parabola through its three points;
- fwhm_mV: full width at half height of the forward peak (Laviron 1974's δ);
  psi_p_ads: a surface layer's peak, |i_p|/(n²F²vAΓ/RT) (Laviron 1974 eq. 13; 1/4 for a
  Langmuir layer). A surface model runs through surface.simulate;
- SWV: Ep_mV, the net peak's E_p − E⁰ on the staircase (tread) axis, as
  pulse_peaks reads it with its default baseline; W_half_mV, its full width at half
  height; dI_DL_p, Miles & Compton's dimensionless net peak Δi_p·√(πτ)/(nFAc√D), τ = 2t_p
  the square-wave period (their eq. A1), c and D of the first transfer's bulk species;
- log10_kf_kb: not simulated. log₁₀[(k_f + k_b)/s⁻¹] of a surface model's first couple at
  the overpotential the row sets with `eta_V` (rate_law; Chidsey 1991's Fig. 4);
  log10_k_step: the same rate measured on a simulated potential step of the layer to that
  η, the decay of its current (step_decay; Chidsey's Fig. 3);
- log10_k_obs: not simulated. log₁₀(k_obs/s⁻¹), the observed first-order rate of the
  mechanism's first pH-gated first-order step at the row's pH: k times the fraction of
  its reactant in the active form (mechanism.ChemicalStep.pKa; observed_rate). A row that
  expects only this is not run (Young & Babbitt 1983's Table III, dopamine).

Runs are at 25 °C (the solution engine's temperature) on the case's own numerics.

Documentation: `case_tables(case)` writes the case's scheme, every
reaction as its network holds it, and a table of every constant (value, unit, and whether
it is printed, inferred or chosen, from `parameters`). The block sits between markers in
the case's README.md and in its section of manual chapter 8; `update_docs()` (or `python
-m echemlab.literature`) rewrites both, and tests/test_literature_cases.py checks that they
match the YAML.

Inputs:  a case file's text or path; examples/literature/ for `cases()`.
Outputs: Case (the FitConfig and the block), the model and waveform of a row, the measured
observables, and `check(case)`: one CheckRow per target and slope.
"""

from __future__ import annotations

import fnmatch
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import config, engine, model_file, series, solution
from . import reference as refel
from .params import Chemistry, Waveform

CASES_DIR = Path(__file__).resolve().parents[1] / "examples" / "literature"
CASE_FILE = "case.yaml"
FARADAY = 96485.33212  # C mol⁻¹
OBSERVABLES = ("Ep_mV", "E0_minus_Ep_n_mV", "Ep_half_mV", "width_mV", "psi_p", "n_dEp_mV",
               "ratio", "psi_end", "E_half_end_mV", "log10_kf_kb", "log10_k_step",
               "E_mid_mV", "Ep1_mV", "psi_p1", "dEp12_mV", "fwhm_mV", "psi_p_ads",
               "dI_DL_p", "W_half_mV", "log10_k_obs")  # fmt: skip
PULSES = ("SWV",)  # the pulse techniques a case runs (Miles & Compton 2000)
# a forward peak is a local maximum at least this fraction of the sweep's largest current
# above its surroundings (scipy's prominence): two-wave EE cases
PEAK_PROMINENCE = 0.01
# Not simulated: the rate law of the first couple at one overpotential (`set: {eta_V: …}`)
RATE_LAW = "log10_kf_kb"
# Simulated: a potential step of the surface layer to η, the decay rate of its current
STEP = "log10_k_step"
# Not simulated: the observed rate of the first pH-gated first-order step at the row's pH
K_OBS = "log10_k_obs"
ETA_KEY = "eta_V"
STEP_FROM_V = 0.2  # the step starts this far from η, on the side away from E⁰′
_REQUIRED = ("key", "type", "title", "caption", "citation", "source", "targets")
# The mechanism types a case declares (`case: type:`), in the selector's order within a
# group (solution, surface, mixed). A new kind of case adds its
# tag here, where it should sit.
TYPES = ("E", "EC", "EC′", "EC′ enzymatic", "EC₂", "DISP", "EE", "2e⁻/2H⁺ ECE", "2e⁻/2H⁺ square",
         "SWV EC", "SWV ECE", "Layer, Frumkin", "Layer, MHC")  # fmt: skip


@dataclass(frozen=True)
class Target:
    """One printed row: the keys it sets, the values it expects, their tolerances."""

    label: str
    set: dict
    expect: dict
    tol: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Slope:
    """The change of `observable` per decade of `key` from row `start` to row `end`; per
    unit of `key` when `linear` (a key that is already a logarithm, such as the pH)."""

    observable: str
    start: str
    end: str
    key: str
    per_decade: float
    tol: float
    linear: bool = False


@dataclass(frozen=True)
class Case:
    """A literature case: the fit.yaml it is (`config`) and its `case:` block."""

    key: str
    title: str
    caption: str
    citation: str
    doi: str
    source: str
    short_citation: str
    potentials: str
    config: config.FitConfig
    targets: tuple[Target, ...]
    slopes: tuple[Slope, ...] = ()
    tolerance: dict = field(default_factory=dict)
    sample_mV: float = 0.5
    path: Path | None = None
    text: str = ""
    parameters: dict = field(default_factory=dict)
    type: str = ""
    label: str = ""
    public: bool = True

    @property
    def entry(self) -> str:
        """The selector's line: the mechanism type, then the short name."""
        return f"{self.type} — {self.label or self.title}"

    @property
    def year(self) -> int:
        """The year of the first paper the citation names (its first "(YYYY)")."""
        found = re.search(r"\((\d{4})\)", self.citation)
        return int(found.group(1)) if found else 0

    @property
    def model(self):
        """The model with the cited values, as the file holds it."""
        return self.config.chemistry

    def target(self, label: str) -> Target:
        """The row named `label`."""
        for t in self.targets:
            if t.label == label:
                return t
        raise KeyError(f"case {self.key}: no target row '{label}'")

    def origin(self) -> dict:
        """What a manifest records of a run loaded from this case."""
        return {"kind": "literature case", "key": self.key, "title": self.title,
                "citation": self.citation, "doi": self.doi, "source": self.source,
                "file": _shown(self.path)}  # fmt: skip


def _shown(path: Path | None) -> str:
    """The case file as the repository names it."""
    if path is None:
        return ""
    try:
        # as_posix: the manifest names the file the same on Windows (no backslashes)
        return path.resolve().relative_to(CASES_DIR.parents[1]).as_posix()
    except ValueError:
        return path.name


def _mapping(x, what: str) -> dict:
    """x, or a ValueError naming `what` when it is not a mapping."""
    if not isinstance(x, dict):
        raise ValueError(f"case: {what} must be a mapping, not {x!r}")
    return x


def _numbers(x, what: str) -> dict:
    """{key: float} of a mapping of numbers."""
    out = {}
    for k, v in _mapping(x or {}, what).items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"case: {what}.{k} must be a number, not {v!r}")
        out[str(k)] = float(v)
    return out


def _target(row) -> Target:
    """A Target from one entry of `targets`."""
    row = _mapping(row, "a target row")
    label = str(row.get("label", ""))
    if not label:
        raise ValueError("case: every target row needs a label")
    expect = _numbers(row.get("expect"), f"targets[{label}].expect")
    unknown = set(expect) - set(OBSERVABLES)
    if not expect or unknown:
        raise ValueError(f"case: targets[{label}].expect must name observables of "
                         f"{OBSERVABLES}, not {sorted(unknown) or 'none'}")  # fmt: skip
    return Target(label, _numbers(row.get("set"), f"targets[{label}].set"), expect,
                  _numbers(row.get("tol"), f"targets[{label}].tol"))  # fmt: skip


def read_case(text: str | None = None, path=None) -> Case:
    """The Case a file holds (its fit.yaml validated by config.from_yaml); text or path."""
    if (text is None) == (path is None):
        raise ValueError("give text or path, exactly one")
    if path is not None:
        path = Path(path)
        text = path.read_text(encoding="utf-8")
    data = config.load_yaml(text)
    if not isinstance(data, dict) or config.CASE_KEY not in data:
        raise ValueError("not a literature case: no 'case' block")
    block = _mapping(data[config.CASE_KEY], "the case block")
    missing = [k for k in _REQUIRED if not block.get(k)]
    if missing:
        raise ValueError(f"case: missing {missing}")
    if block["type"] not in TYPES:
        raise ValueError(f"case: type must be one of {TYPES}, not {block['type']!r}")
    targets = tuple(_target(r) for r in block["targets"])
    labels = [t.label for t in targets]
    if len(set(labels)) != len(labels):
        raise ValueError("case: target labels must be unique")
    slopes = []
    for s in block.get("slopes") or ():
        s = _mapping(s, "a slope")
        if ("per_decade" in s) == ("per_unit" in s):
            raise ValueError("case: a slope takes per_decade or per_unit, exactly one")
        linear = "per_unit" in s
        slope = Slope(str(s["observable"]), str(s["from"]), str(s["to"]), str(s["key"]),
                      float(s["per_unit" if linear else "per_decade"]), float(s["tol"]),
                      linear)  # fmt: skip
        if slope.start not in labels or slope.end not in labels:
            raise ValueError(f"case: slope rows {slope.start}, {slope.end} must be targets")
        slopes.append(slope)
    public = block.get("public", True)
    if not isinstance(public, bool):
        raise ValueError("case: public must be true or false")
    # `card` is the key's name in files written before 2.0
    short_citation = str(block.get("short_citation", block.get("card", "")))
    cfg = config.from_yaml(text)
    return Case(
        key=str(block["key"]), title=str(block["title"]), caption=str(block["caption"]),
        citation=str(block["citation"]), doi=str(block.get("doi", "")),
        source=str(block["source"]), short_citation=short_citation,
        potentials=str(block.get("potentials", "")), config=cfg, targets=targets,
        slopes=tuple(slopes), tolerance=_numbers(block.get("tolerance"), "tolerance"),
        sample_mV=float(block.get("sample_mV", 0.5)), path=path, text=text,
        parameters=_provenance(block.get("parameters")), type=str(block["type"]),
        label=str(block.get("label", "")), public=public,
    )  # fmt: skip


def _provenance(x) -> dict[str, str]:
    """{parameter or glob: "printed|inferred|chosen: where"} of the `parameters` mapping."""
    out = {}
    for name, text in _mapping(x or {}, "parameters").items():
        text = str(text)
        if text.split(":")[0].strip() not in PROVENANCE:
            raise ValueError(f"case: parameters.{name} must start with one of "
                             f"{PROVENANCE}, not {text!r}")  # fmt: skip
        out[str(name)] = text
    return out


def cases(folder: Path = CASES_DIR) -> dict[str, Case]:
    """Every case under `folder` (one sub-folder each), by key, in folder order."""
    out: dict[str, Case] = {}
    for path in sorted(folder.glob(f"*/{CASE_FILE}")):
        case = read_case(path=path)
        if case.key in out:
            raise ValueError(f"two cases with key {case.key}")
        out[case.key] = case
    return out


def conditions(case: Case, target: Target):
    """(model, waveform) of one row: the file's, with the row's keys set in order."""
    model, wave = case.model, case.config.waveform
    for key, value in target.set.items():
        model, wave = series.apply(model, wave, key, value)
    return model, wave


def _sweep_time(wave: Waveform) -> float:
    """Duration of a single LSV or the first cycle of a CV, s."""
    legs = abs(wave.E_vertex - wave.E_start)
    if wave.technique == "CV":
        path = wave.cycle_path()
        legs = sum(abs(b - a) for a, b in zip(path[:-1], path[1:]))
    return legs / wave.scan_rate_V_s


def run(case: Case, target: Target):
    """Simulate one row on the case's electrode and numerics, a point every sample_mV."""
    model, wave = conditions(case, target)
    if wave.technique in PULSES:  # the pulse programme sets its own times
        if _is_surface(model):
            raise ValueError("literature.run runs a pulse on a solution model only")
        return model, wave, engine.run(model, case.config.electrode, wave,
                                       numerics=case.config.numerics)  # fmt: skip
    if wave.technique not in ("LSV", "CV") or wave.n_cycles != 1:
        raise ValueError("literature.run measures one LSV or one CV cycle, or one SWV")
    t_end = _sweep_time(wave)
    n = int(round(t_end * wave.scan_rate_V_s / (case.sample_mV * 1e-3))) + 1
    t = np.linspace(0.0, t_end, n)
    if _is_surface(model):  # a layer runs on surface.simulate (engine.run takes solutions)
        from .surface import simulate as surface_simulate

        area = engine.electrode_area_m2(case.config.electrode)
        return model, wave, surface_simulate(model, area, wave, t_eval=t)
    sim = engine.run(model, case.config.electrode, wave, t_eval=t,
                     numerics=case.config.numerics)  # fmt: skip
    return model, wave, sim


def _is_surface(model) -> bool:
    """True for a surface-confined layer (surface.SurfaceModel)."""
    from .surface import SurfaceModel

    return isinstance(model, SurfaceModel)


def _couple(model):
    """(E⁰ V, n, c mM, D cm²/s) of the first transfer, its bulk species' c and D (a
    surface layer: its first couple's E⁰ and n, c and D NaN)."""
    if _is_surface(model):
        c = model.couples[0]
        return c.E0, c.n, math.nan, math.nan
    spec = engine.as_spec(model) if isinstance(model, Chemistry) else model
    et = spec.transfers[0]
    by = {s.name: s for s in spec.species}
    bulk = by[et.ox] if by[et.ox].c_mM > 0 else by[et.red]
    return et.E0, et.n, bulk.c_mM, bulk.D_cm2_s


def _half(E: np.ndarray, y: np.ndarray, y_ref: float, j: int) -> float:
    """Potential before index j where y rises through y_ref/2 (linear interpolation)."""
    k = np.nonzero(y[: j + 1] < y_ref / 2)[0][-1]
    return float(E[k] + (y_ref / 2 - y[k]) * (E[k + 1] - E[k]) / (y[k + 1] - y[k]))


def _vertex(E: np.ndarray, y: np.ndarray, j: int) -> tuple[float, float]:
    """(E, y) of the parabola through the three points around index j (j itself at an end)."""
    if not 0 < j < len(y) - 1:
        return float(E[j]), float(y[j])
    a, b, c = y[j - 1], y[j], y[j + 1]
    den = a - 2 * b + c
    u = 0.5 * (a - c) / den if den else 0.0  # vertex offset in steps, |u| ≤ ½ at a maximum
    return float(E[j] + u * (E[j + 1] - E[j])), float(b - 0.25 * (a - c) * u)


def _forward_peaks(E: np.ndarray, y: np.ndarray) -> list[tuple[float, float]]:
    """(E_p, y_p) of every forward local maximum of prominence ≥ PEAK_PROMINENCE·max(y), in
    the order the sweep meets them."""
    from scipy.signal import find_peaks

    top = float(np.max(y))
    if not top > 0:
        return []
    idx, _ = find_peaks(y, prominence=PEAK_PROMINENCE * top)
    return [_vertex(E, y, int(j)) for j in idx]


def _fwhm(E: np.ndarray, y: np.ndarray, j: int) -> float:
    """Full width (V) at half height of the maximum at index j, linear between the points
    that bracket each crossing; NaN when either side never falls to half."""
    half = 0.5 * y[j]
    left = np.nonzero(y[: j + 1] < half)[0]
    right = np.nonzero(y[j:] < half)[0]
    if not len(left) or not len(right):
        return math.nan
    k, m = left[-1], j + right[0]
    e1 = E[k] + (half - y[k]) * (E[k + 1] - E[k]) / (y[k + 1] - y[k])
    e2 = E[m - 1] + (half - y[m - 1]) * (E[m] - E[m - 1]) / (y[m] - y[m - 1])
    return float(abs(e2 - e1))


def measure(case: Case, model, wave: Waveform, sim) -> dict:
    """Every observable this run gives (see the module docstring); NaN where none."""
    e0, n, c_mM, d = _couple(model)
    if _is_surface(model):
        return _measure_layer(case, model, wave, sim, e0, n)
    if wave.technique in PULSES:
        return _measure_pulse(case, wave, sim, e0, n, c_mM, d)
    out = dict.fromkeys(OBSERVABLES, math.nan)
    area = engine.electrode_area_m2(case.config.electrode)
    f = n * solution.F_RT  # nF/RT at 25 °C
    scale = n * FARADAY * area * c_mM * math.sqrt(d * 1e-4 * f * wave.scan_rate_V_s)
    t_sw = abs(wave.E_vertex - wave.E_start) / wave.scan_rate_V_s
    fwd = sim.time <= t_sw * (1 + 1e-9)
    sign = 1.0 if wave.E_vertex > wave.E_start else -1.0
    y, E = sign * sim.current[fwd], sim.potential[fwd]
    # the forward sweep's last point: a plateau (catalysis) where there is no peak
    out["psi_end"] = float(y[-1]) / scale
    if y[-1] > 0:
        out["E_half_end_mV"] = 1e3 * (_half(E, y, float(y[-1]), len(y) - 1) - e0)
    peaks = _forward_peaks(E, y)
    if peaks:
        out.update(Ep1_mV=1e3 * (peaks[0][0] - e0), psi_p1=peaks[0][1] / scale)
    if len(peaks) >= 2:
        out["dEp12_mV"] = 1e3 * abs(peaks[1][0] - peaks[0][0])
    p = series.peaks(sim.time, sim.potential, sim.current, wave, "nicholson")
    j = int(np.argmax(y))
    if p["status"].startswith("no forward"):
        # A shallow maximum below series.peaks's 1 % prominence (Nicholson & Shain's Case VII
        # at k_f/a = 0.6, Table XII: 0.782 then 0.777) is still the paper's peak: its
        # half-peak potential is read on it. A plateau that only rises has none.
        if not 0 < j < len(y) - 1 or not y[j] > 0:
            return out
        out["Ep_half_mV"] = 1e3 * (_half(E, y, float(y[j]), j) - e0)
        return out
    ep, ip = p["Ep_f_V"], abs(p["ip_f_A"])
    e_half = _half(E, y, float(y[j]), j)
    out.update(Ep_mV=1e3 * (ep - e0), E0_minus_Ep_n_mV=1e3 * n * (e0 - ep),
               Ep_half_mV=1e3 * (e_half - e0), width_mV=1e3 * abs(ep - e_half),
               psi_p=ip / scale, fwhm_mV=1e3 * _fwhm(E, y, j))  # fmt: skip
    if wave.technique == "CV" and p["status"] == "ok":
        out.update(n_dEp_mV=1e3 * n * p["dEp_V"], ratio=abs(p["ratio"]),
                   E_mid_mV=1e3 * 0.5 * (p["Ep_f_V"] + p["Ep_r_V"]))  # fmt: skip
    return out


def _measure_pulse(
    case: Case, wave: Waveform, sim, e0: float, n: int, c_mM: float, d: float
) -> dict:
    """The observables of an SWV's forward sweep (series.pulse_peak_row, pulse_peaks'
    default reading): Ep_mV, W_half_mV and dI_DL_p (Miles & Compton 2000 eq. A1)."""
    out = dict.fromkeys(OBSERVABLES, math.nan)
    row = series.pulse_peak_row(sim.potential, sim.current, wave)
    if not math.isfinite(row["Ep_V"]):
        return out
    area = engine.electrode_area_m2(case.config.electrode)
    tau = 2.0 * wave.pulse.t_pulse_s  # the square-wave period
    # c mM = mol/m³, D cm²/s → m²/s: Δi√(πτ)/(nFAc√D) is dimensionless
    scale = n * FARADAY * area * c_mM * math.sqrt(d * 1e-4) / math.sqrt(math.pi * tau)
    out.update(Ep_mV=1e3 * (row["Ep_V"] - e0), W_half_mV=1e3 * row["W_half_V"],
               dI_DL_p=abs(row["ip_A"]) / scale)  # fmt: skip
    return out


def _measure_layer(case: Case, model, wave: Waveform, sim, e0: float, n: int) -> dict:
    """The observables of a surface layer's forward sweep: Ep_mV, fwhm_mV and psi_p_ads
    (|i_p| over n²F²vAΓ/RT, Laviron 1974 eq. 13), the peak on a three-point parabola."""
    out = dict.fromkeys(OBSERVABLES, math.nan)
    t_sw = abs(wave.E_vertex - wave.E_start) / wave.scan_rate_V_s
    fwd = sim.time <= t_sw * (1 + 1e-9)
    sign = 1.0 if wave.E_vertex > wave.E_start else -1.0
    y, E = sign * sim.current[fwd], sim.potential[fwd]
    j = int(np.argmax(y))
    if not 0 < j < len(y) - 1:
        return out
    ep, ip = _vertex(E, y, j)
    area = engine.electrode_area_m2(case.config.electrode)
    gamma = model.Gamma_mol_cm2 * 1e4  # mol/m²
    f = FARADAY / (refel.GAS_CONSTANT * model.T_K)  # F/RT at the layer's temperature
    scale = n**2 * FARADAY * f * wave.scan_rate_V_s * area * gamma
    out.update(Ep_mV=1e3 * (ep - e0), fwhm_mV=1e3 * _fwhm(E, y, j), psi_p_ads=ip / scale)
    return out


def rate_law(case: Case, target: Target) -> float:
    """log₁₀[(k_f + k_b)/s⁻¹] of the first surface couple at η = E − E⁰′ = set.eta_V:
    Marcus–Hush–Chidsey (surface.marcus_log_kred, k_ox/k_red = e^η) or Butler–Volmer."""
    from .surface import SurfaceModel, marcus_log_kred

    model = case.model
    for key, value in target.set.items():  # every other key of the row
        if key != ETA_KEY:
            model, _ = series.apply(model, case.config.waveform, key, value)
    if not isinstance(model, SurfaceModel):
        raise ValueError(f"case {case.key}: {RATE_LAW} needs a surface model")
    c = model.couples[0]
    eta = target.set[ETA_KEY] * c.n * FARADAY / (refel.GAS_CONSTANT * model.T_K)
    if c.lambda_eV is not None:
        lam = c.lambda_eV * FARADAY / (refel.GAS_CONSTANT * model.T_K)  # λ in units of kT
        ln_red = float(marcus_log_kred(eta, lam)[0])
    else:
        ln_red = -c.alpha * eta
    # k_f + k_b = k_s e^L (1 + e^η): k_ox = k_red e^η for both laws (detailed balance)
    return (math.log(c.ks_s) + ln_red + math.log1p(math.exp(eta))) / math.log(10)


def step_decay(case: Case, target: Target) -> float:
    """log₁₀ of the decay rate (s⁻¹) of the current after a potential step of the surface
    layer to η = set.eta_V, from η ∓ STEP_FROM_V, as Chidsey measured k_f + k_b (Fig. 3):
    the slope of ln|i| where |i| falls from ½ to 1/100 of its first sample."""
    from .surface import SurfaceModel
    from .surface import simulate as surface_simulate

    model = case.model
    for key, value in target.set.items():
        if key != ETA_KEY:
            model, _ = series.apply(model, case.config.waveform, key, value)
    if not isinstance(model, SurfaceModel):
        raise ValueError(f"case {case.key}: {STEP} needs a surface model")
    eta = target.set[ETA_KEY]
    k_est = 10.0 ** rate_law(case, target)  # sets the run's length: 8 decay times
    rest = eta + STEP_FROM_V if eta <= 0 else eta - STEP_FROM_V
    t = np.linspace(0.0, 8.0 / k_est, 2001)
    wave = Waveform("CA", E_start=model.couples[0].E0 + rest,
                    E_step=model.couples[0].E0 + eta, duration_s=8.0 / k_est)  # fmt: skip
    sim = surface_simulate(model, engine.electrode_area_m2(case.config.electrode), wave, t_eval=t)
    i = np.abs(sim.current)
    window = (t > 0) & (i < 0.5 * i[1]) & (i > 0.01 * i[1])
    slope = np.polyfit(t[window], np.log(i[window]), 1)[0]
    return math.log10(-slope)


def observed_rate(case: Case, target: Target) -> float:
    """log₁₀(k_obs/s⁻¹) of the first pH-gated first-order step at the row's pH: k times
    the fraction of its reactant in the active form, as the run gates it."""
    from .mechanism import MechanismSpec, _gate_fraction

    model, _ = conditions(case, target)
    if not isinstance(model, MechanismSpec) or model.pH is None:
        raise ValueError(f"case {case.key}: {K_OBS} needs a mechanism with a pH")
    gated = [c for c in model.chemistry if c.kind == "first_order" and c.pKa is not None]
    if not gated:
        raise ValueError(f"case {case.key}: {K_OBS} needs a pH-gated first-order step")
    step = gated[0]
    return math.log10(step.k * _gate_fraction(step, model.pH))


@dataclass(frozen=True)
class CheckRow:
    """One comparison: what the paper prints, what the run gives, and the tolerance."""

    label: str
    observable: str
    expected: float
    measured: float
    tol: float

    @property
    def ok(self) -> bool:
        """Within the tolerance (NaN never is)."""
        return abs(self.measured - self.expected) <= self.tol


def tolerance(case: Case, target: Target, observable: str) -> float:
    """The row's own tolerance for `observable`, else the case's default."""
    tol = target.tol.get(observable, case.tolerance.get(observable))
    if tol is None:
        raise ValueError(f"case {case.key}: no tolerance for {observable}")
    return tol


def check_target(case: Case, target: Target) -> tuple[list[CheckRow], dict]:
    """(the rows of one target, everything it measured)."""
    if ETA_KEY in target.set:  # a rate-law row, and a potential step where it asks for one
        got = dict.fromkeys(OBSERVABLES, math.nan) | {RATE_LAW: rate_law(case, target)}
        if STEP in target.expect:
            got[STEP] = step_decay(case, target)
    elif set(target.expect) == {K_OBS}:  # a rate row: nothing to simulate
        got = dict.fromkeys(OBSERVABLES, math.nan) | {K_OBS: observed_rate(case, target)}
    else:
        model, wave, sim = run(case, target)
        got = measure(case, model, wave, sim)
    rows = [CheckRow(target.label, obs, val, got[obs], tolerance(case, target, obs))
            for obs, val in target.expect.items()]  # fmt: skip
    return rows, got


def check_slope(case: Case, slope: Slope, measured: dict[str, dict]) -> CheckRow:
    """A slope from two rows' measurements ({label: measure()})."""
    a, b = case.target(slope.start), case.target(slope.end)
    xa = _value(case, a, slope.key)
    xb = _value(case, b, slope.key)
    decades = (xb - xa) if slope.linear else math.log10(xb / xa)
    got = (measured[b.label][slope.observable] - measured[a.label][slope.observable]) / decades
    per = "d" if slope.linear else "dlog "
    return CheckRow(f"{a.label} → {b.label}", f"d{slope.observable}/{per}{slope.key}",
                    slope.per_decade, got, slope.tol)  # fmt: skip


def _value(case: Case, target: Target, key: str) -> float:
    """The value `key` takes in this row (its own `set`, else the file's)."""
    if key in target.set:
        return target.set[key]
    model, wave = conditions(case, target)
    return float(series.get(model, wave, key))


def check(case: Case) -> list[CheckRow]:
    """Every target row and slope of the case, run and compared."""
    rows, measured = [], {}
    for target in case.targets:
        got_rows, measured[target.label] = check_target(case, target)
        rows += got_rows
    rows += [check_slope(case, s, measured) for s in case.slopes]
    return rows


def rebased(case: Case, working: refel.Working) -> tuple[config.FitConfig, str | None]:
    """The case's fit.yaml with its potentials in the working reference: a model
    that declares its reference is converted by reference.rebase_mechanism, and the
    waveform's potentials move by the same offset. (fit.yaml, note); no declared reference,
    or the same one: unchanged, no note. A conversion that cannot be made leaves both as
    written, and the note says so."""
    cfg = case.config
    model = cfg.chemistry
    if not getattr(model, "reference", None):
        return cfg, None
    moved, note = refel.rebase_mechanism(model, working)
    before = model.transfers if hasattr(model, "transfers") else model.couples
    after = moved.transfers if hasattr(moved, "transfers") else moved.couples
    delta = after[0].E0 - before[0].E0 if before else 0.0
    wave = cfg.waveform
    if delta and not math.isnan(delta):
        shifted = {k: getattr(wave, k) + delta for k in ("E_start", "E_vertex", "E_step")}
        if wave.E_vertex2 is not None:
            shifted["E_vertex2"] = wave.E_vertex2 + delta
        wave = replace(wave, **shifted)
        note = f"{note} The case's waveform moved by the same {1e3 * delta:+.1f} mV."
    return replace(cfg, chemistry=moved, waveform=wave), note


def same_model(a, b) -> bool:
    """True when two models are the same network with the same values, whatever reference
    each declares (the app re-labels a loaded model with the working reference)."""

    def body(m):
        if hasattr(m, "reference"):
            m = replace(m, reference=None)
        return model_file.network_body(model_file.translate(m))

    try:
        return type(a) is type(b) and body(a) == body(b)
    except (TypeError, ValueError):
        return False


# ------------------------------------------------------------------ documentation tables
PROVENANCE = ("printed", "inferred", "chosen")
MANUAL = CASES_DIR.parents[1] / "docs" / "manual" / "08_literature_cases.md"
_BEGIN = "<!-- case-tables:{key}:begin (generated from case.yaml by literature.case_tables: "
_BEGIN_TAIL = "run `python -m echemlab.literature` after editing the case, never by hand) -->"
_END = "<!-- case-tables:{key}:end -->"
_LAWS = {"marcus": "Marcus–Hush–Chidsey"}
# a layer's Laviron–Roullier interaction coefficients (dimensionless; the Frumkin layer case,
# Laviron 1974)
FRUMKIN_KEYS = ("S.beta", "S.gamma", "S.lambda", "S.mu")


def network_mapping(case: Case) -> dict:
    """The case's `network` mapping as case.yaml writes it; for a quick-form (`chemistry:`)
    case, the network its model translates to (model_file.translate)."""
    raw = config.load_yaml(case.text)
    if isinstance(raw, dict) and isinstance(raw.get("network"), dict):
        return raw["network"]
    return model_file.network_body(model_file.translate(case.model))


def _side(terms: dict) -> str:
    """'2 B + C' of a {species: stoichiometry} mapping."""
    return " + ".join(f"{n} {sp}" if n != 1 else str(sp) for sp, n in terms.items())


def scheme_lines(case: Case) -> list[str]:
    """Every reaction of the case's network, one line each: label, equation, kinetics."""
    net = network_mapping(case)
    ads = {s["name"] for s in net.get("species") or () if s.get("phase") == "ads"}
    rows = []
    for r in net.get("reactions") or ():
        lhs, rhs = _side(r.get("lhs") or {}), _side(r.get("rhs") or {}) or "(inactive)"
        params = r.get("params") or {}
        e, h = int(r.get("electrons") or 0), int(r.get("protons") or 0)
        extra = (f" + {e if e > 1 else ''}e⁻" if e else "") + (f" + {h if h > 1 else ''}H⁺"
                                                               if h else "")  # fmt: skip
        reversible = bool(e) or "kb" in params or "pKa" in params
        eq = f"{lhs}{extra} {'⇌' if reversible else '→'} {rhs}"
        if e:
            law = _LAWS.get(r.get("law"), "Butler–Volmer" if "k0" in params else "Nernstian")
        else:
            law = "fast: at equilibrium" if r.get("fast") else ""
        if (set(r.get("lhs") or {}) | set(r.get("rhs") or {})) & ads:
            law = ", ".join(x for x in (law, "adsorbed") if x)
        rows.append((str(r.get("label", "")), eq, law))
    w = max(len(eq) for _, eq, _ in rows)
    return [f"{lab:<4} {eq:<{w}}   {law}".rstrip() for lab, eq, law in rows]


def _unit(role: str, r: dict, ads: set) -> str:
    """The unit of a reaction parameter of `role` (E0, k0, alpha, lambda, kf, kb, pKa,
    gate_pKa)."""
    if role == "E0":
        return "V"
    if role == "lambda":
        return "eV"
    if role in ("alpha", "pKa", "gate_pKa"):  # a gated step's pKa too
        return "–"
    if role == "k0":
        surface = (set(r.get("lhs") or {}) | set(r.get("rhs") or {})) & ads
        return "s⁻¹" if surface else "cm/s"
    side = r.get("lhs" if role == "kf" else "rhs") or {}
    order = sum(int(n) for n in side.values())
    if role == "kf" and r.get("protons"):
        order += 1  # protonation: k by H⁺, M⁻¹ s⁻¹
    if order == 1:
        return "s⁻¹"
    return "M⁻¹ s⁻¹" if order == 2 else f"M^{1 - order} s⁻¹"


def constant_rows(case: Case) -> list[tuple[str, float, str]]:
    """(name, value, unit) of every constant of the case's model, as case.yaml writes it:
    each species' D and bulk amount, the pH, and every value of the network."""
    net = network_mapping(case)
    ads = {s["name"] for s in net.get("species") or () if s.get("phase") == "ads"}
    rows = []
    for s in net.get("species") or ():
        if "D_cm2_s" in s:
            rows.append((f"D.{s['name']}", float(s["D_cm2_s"]), "cm²/s"))
        if "amount" in s:
            unit = "mol/cm²" if s.get("phase") == "ads" else "mM"
            rows.append((f"c.{s['name']}", float(s["amount"]), unit))
    if net.get("pH") is not None:
        rows.append(("pH", float(net["pH"]), "–"))
    roles = {}
    for r in net.get("reactions") or ():
        for role, key in (r.get("params") or {}).items():
            roles[key] = _unit(role, r, ads)
    for key, value in (net.get("values") or {}).items():
        unit = roles.get(key, "mol/cm²" if key == "S.Gamma" else
                         "–" if key in FRUMKIN_KEYS else "")  # fmt: skip
        rows.append((str(key), float(value) if value is not None else math.nan, unit))
    return rows


def provenance(case: Case, name: str) -> str:
    """The `parameters` entry for a constant: its exact name first, then the first glob
    that matches (D.*, c.*); "" when none does."""
    if name in case.parameters:
        return case.parameters[name]
    return next((v for k, v in case.parameters.items() if fnmatch.fnmatchcase(name, k)), "")


def case_tables(case: Case) -> str:
    """The generated block: the scheme, the table of constants, the keys rows vary."""
    net = network_mapping(case)
    raw = config.load_yaml(case.text)
    quick = not (isinstance(raw, dict) and isinstance(raw.get("network"), dict))
    how = ("the network its quick form (`chemistry:`) stands for" if quick
           else "as its `network:` writes it")  # fmt: skip
    lines = [f"**Scheme** (every reaction of `case.yaml`, {how}):", "",
             "```text", *scheme_lines(case), "```", ""]  # fmt: skip
    if net.get("rate_convention") == "loss":
        lines += ["Rate constants are written by loss of the reactant "
                  "(`rate_convention: loss`); echem-lab reads a dimerization's k as k/2.",
                  ""]  # fmt: skip
    lines += ["**Parameters** (printed in the paper, inferred from it, or chosen):", "",
              "| Parameter | Value | Unit | Source |", "|---|---|---|---|"]  # fmt: skip
    for name, value, unit in constant_rows(case):
        source = provenance(case, name).replace("|", "/")
        lines.append(f"| `{name}` | {value:.10g} | {unit} | {source} |")
    varied = sorted({k for t in case.targets for k in t.set})
    if varied:
        lines += ["", "The target rows set: " + ", ".join(f"`{k}`" for k in varied) + "."]
    return "\n".join(lines)


def _markers(key: str) -> tuple[str, str]:
    """The begin and end markers of a case's block."""
    return _BEGIN.format(key=key) + _BEGIN_TAIL, _END.format(key=key)


def tables_in(text: str, key: str) -> str | None:
    """The block between a case's markers in `text`, or None without markers."""
    begin, end = _markers(key)
    if begin not in text or end not in text:
        return None
    return text.split(begin, 1)[1].split(end, 1)[0].strip("\n")


def with_tables(text: str, case: Case) -> str:
    """`text` with the case's block (re)written between its markers (which must exist)."""
    begin, end = _markers(case.key)
    if tables_in(text, case.key) is None:
        raise ValueError(f"no case-tables markers for {case.key}")
    head, rest = text.split(begin, 1)
    tail = rest.split(end, 1)[1]
    return f"{head}{begin}\n{case_tables(case)}\n{end}{tail}"


def update_docs(folder: Path = CASES_DIR, manual: Path = MANUAL) -> list[Path]:
    """Rewrite every case's block in its README.md and, for a public case, in manual
    chapter 8; the files changed."""
    changed = []
    text = manual.read_text(encoding="utf-8")
    for case in cases(folder).values():
        readme = case.path.parent / "README.md"
        old = readme.read_text(encoding="utf-8")
        new = with_tables(old, case)
        if new != old:
            readme.write_text(new, encoding="utf-8")
            changed.append(readme)
        if case.public:  # a private case has no section in the manual
            text = with_tables(text, case)
    if text != manual.read_text(encoding="utf-8"):
        manual.write_text(text, encoding="utf-8")
        changed.append(manual)
    return changed


__all__ = [
    "CASES_DIR",
    "Case",
    "CheckRow",
    "OBSERVABLES",
    "Slope",
    "Target",
    "case_tables",
    "cases",
    "update_docs",
    "check",
    "check_slope",
    "check_target",
    "conditions",
    "measure",
    "read_case",
    "rebased",
    "run",
    "same_model",
]


if __name__ == "__main__":
    for path in update_docs():
        print(f"rewrote {path}")
