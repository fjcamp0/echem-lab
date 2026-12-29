"""Frozen curves of the surface paths that were retired (the references of the core-block
comparisons), and their reader.

Purpose: the one-coefficient film integrators of surface.py (`_film`, `_ohmic_film`,
`_kinetic_film`, `_ohmic_kinetic_film`) and the kinetic square at R_u = 0 (`_square_layer`)
were deleted. The tests that compared a core block with those paths (the comparisons at
R_u = 0 and behind R_u, and the refined reference of a few blocks) read their curves from
the CSVs in tests/fixtures/retired_paths/ instead. capture_retired.py in that folder
wrote them on the last commit that still had the paths (it cannot run on the current code).
layer_square_r0 (test_layer_blocks' square row at R_u = 0) was captured the same way a
little later, on a commit that still had the square (capture_retired.py's docstring).

Inputs: the CASES table below (echemlab.surface objects only). Outputs of the capture: one
`<case>.csv` per case, `# key: value` header lines (echem-lab commit, Python, SciPy and NumPy
versions, preset, the retired path, every parameter as JSON, the own error) then the
columns time_s, potential_V, current_A, own_error_A.

Preset (the strict one of the Soft Potato fixtures): rtol 1e-10 (FILM_RTOL; OHMIC_FILM_RTOL
1e-11, the setting of the comparisons behind R_u) on films.film_grid refined
4x (mesh_refine 4), and once more refined 2x; refine 2 minus refine 4 is each fixture's own
error, per point (own_error_A) and as max |di| / i_p in the header (own_error_max_rel_ip).
The square has no mesh: its own error is the run at KINETIC_RTOL 1e-9 minus the one at
1e-10 (atol 1e-13 and 1e-14). The current is surface.simulate's, interval-averaged on its
default output times, as the comparison tests compared it.

The old paths' atol (surface._film_atol) is replaced by `film_atol(refine)`: the shipped
rule with g0 taken on the unrefined grid, floored at FILM_ATOL_FLOOR. The rule scales as 1/g0
(g0 the conductance to the first cell centre) and times min(1, w), so on the refined grids of
a thin film it fell to 5e-19, below the deviation's round-off: one leg took over 10^6 RHS
calls (a thin kinetic film at FILM_RTOL 1e-10 still ~3.6e4 per leg on the unrefined
grid). At the floor (1e-12, fractions of Γ) a leg takes 10^3–10^4 calls; floors of 1e-12
and 1e-14 give curves ≤ 1.4e-8 of i_p apart (kinetic films k_s·t_scale 1 and 1e6, w 1e-3,
refine 1), and 1e-13 and 1e-14 2.7e-11 (Nernst film, w 1e-3, refine 4): far below every
own error and the 3e-6 of the R_u = 0 comparisons. The
capture and a consumer that runs a kept old path (the D(θ) film) on the fixture's grid use it.

A consumer compares the core on the same grid (films.make_film_block(..., refine=4)) with
the fixture at its own tolerance, and prints the fixture's own error beside it.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from echemlab.params import Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

FOLDER = Path(__file__).parent / "fixtures" / "retired_paths"
REFINE = 4.0  # mesh_refine of the fixture
ERROR_REFINE = 2.0  # the coarser run whose difference is the own error
FILM_RTOL = 1e-10  # surface.FILM_RTOL during the capture
OHMIC_FILM_RTOL = 1e-11  # surface.OHMIC_FILM_RTOL during the capture (the setting behind R_u)
SQUARE_RTOL, SQUARE_ATOL = 1e-10, 1e-14  # surface.KINETIC_RTOL / _ATOL for the square
SQUARE_ERROR_RTOL, SQUARE_ERROR_ATOL = 1e-9, 1e-13  # the square's own-error run
HEADER_KEYS = (
    "fixture", "group", "note", "retired_path", "echemlab_commit", "scipy_version",
    "numpy_version", "python_version", "preset", "parameters", "error_reference",
    "own_error_max_rel_ip", "own_error_definition", "units", "columns",
)  # fmt: skip
COLUMNS = ("time_s", "potential_V", "current_A", "own_error_A")

T = 298.15
f = FARADAY / (GAS_CONSTANT * T)


@dataclass(frozen=True)
class Case:
    """One frozen curve: a model on the retired path it ran on, and who reads it."""

    group: str  # the consumer test module(s)
    note: str  # one line for the header
    path: str  # the retired surface.py function that computed it
    model: SurfaceModel
    area_m2: float
    wave: Waveform
    Cdl_F: float = 0.0
    cpe: tuple[float, float] | None = None
    extra: dict = field(default_factory=dict)  # other surface.simulate keywords

    def parameters(self) -> dict:
        """Every input of the run, as the header's JSON records it."""
        return {
            "model": asdict(self.model),
            "area_m2": self.area_m2,
            "wave": asdict(self.wave),
            "Cdl_F": self.Cdl_F,
            "cpe": None if self.cpe is None else list(self.cpe),
            "extra": self.extra,
        }


FILM_ATOL_FLOOR = 1e-12  # fractions of Γ: above the deviation's round-off (module docstring)


def film_atol(refine: float):
    """surface._film_atol with g0 on the unrefined grid, floored at FILM_ATOL_FLOOR (module
    docstring); refine only names the grid it stands in for."""
    from echemlab import films, surface

    orig = surface._film_atol

    def atol(model, w_max, g0):
        """The shipped atol, as if on films.film_grid(w_max) unrefined."""
        g0_1 = 1.0 / films.film_grid(w_max)[1][0]
        return max(orig(model, w_max, g0_1), FILM_ATOL_FLOOR)

    return atol


def _blocks_film(kts, w, Ru=0.0, n=1, alpha=0.5, v=0.1) -> SurfaceModel:
    """test_film_blocks._film: one couple at w = n·f·v·τ, k_s·t_scale = kts or 'nernst'."""
    tau = w / (n * f * v)
    ks = math.inf if kts == "nernst" else kts * f * v
    return SurfaceModel(couples=(SurfaceCouple(ks_s=ks, alpha=alpha, n=n),),
                        Gamma_mol_cm2=1e-9, tau_film_s=tau, Ru_ohm=Ru)  # fmt: skip


def _kfield_film(kts, w, k=1, Ru=0.0, v=0.1) -> SurfaceModel:
    """test_film_kfield._film: k couples 0.1 V apart at w = f·v·τ."""
    tau = w / (f * v)
    ks = math.inf if kts == "nernst" else kts * f * v
    cs = tuple(SurfaceCouple(ks_s=ks, alpha=0.5, n=1, E0=0.1 * j - 0.05 * (k - 1))
               for j in range(k))  # fmt: skip
    return SurfaceModel(couples=cs, Gamma_mol_cm2=1e-9, tau_film_s=tau, Ru_ohm=Ru)


def _transport_film(w, ks=math.inf, v=0.1, gamma=1e-9, Ru=0.0, **kw) -> SurfaceModel:
    """test_film_transport._film at r = 1 (the single-τ film its r → 1 limit must give)."""
    return SurfaceModel(couples=(SurfaceCouple(ks_s=ks, **kw),), Gamma_mol_cm2=gamma,
                        tau_film_s=w / (f * v), Ru_ohm=Ru)  # fmt: skip


def _slug(x) -> str:
    """A file-name-safe token of a case value."""
    return str(x).replace(".", "p").replace("-", "m").replace("+", "")


def blocks_name(kts, w, Ru=0.0, Cdl=0.0) -> str:
    """Case name of a test_film_blocks row (R_u = 0, behind R_u, or the refined reference)."""
    return f"blocks_kts{_slug(kts)}_w{_slug(w)}_ru{_slug(Ru)}_cdl{_slug(Cdl)}"


def kfield_name(w, Ru, Cdl, k) -> str:
    """Case name of a test_film_kfield J3_UNHELD row."""
    return f"kfield_w{_slug(w)}_ru{_slug(Ru)}_cdl{_slug(Cdl)}_k{k}"


def transport_name(w, ks, behind=False, marcus=False) -> str:
    """Case name of a test_film_transport r = 1 reference."""
    tag = "marcus" if marcus else ("nernst" if ks == math.inf else f"ks{_slug(ks)}")
    return f"transport_r1_w{_slug(w)}_{tag}" + ("_ru500" if behind else "")


# the rows of the consumers, copied from them (test_retired_fixtures checks the copies)
BLOCKS_E10 = [("nernst", 1.0), ("nernst", 10.0), (0.01, 10.0)]
BLOCKS_J2 = [
    ("nernst", 1e-3), ("nernst", 1e-2), ("nernst", 1.0), ("nernst", 10.0),
    (1.0, 1e-3), (1e2, 1e-2), (1e4, 1e-3), (1e6, 1e-3), (1e6, 0.1), (1e4, 1.0), (1.0, 10.0),
    (0.01, 1.0), (1e-3, 0.1),
]  # fmt: skip
BLOCKS_J3 = [
    (1e2, 1e-2, 200.0, 0.0), (1e6, 1e-2, 2000.0, 0.0), (1e4, 1.0, 200.0, 1e-9),
    (1e6, 1.0, 2000.0, 1e-9), (1e6, 1e-3, 200.0, 0.0),
    ("nernst", 1.0, 200.0, 0.0), ("nernst", 1.0, 2000.0, 1e-9), ("nernst", 1e-2, 200.0, 1e-9),
]  # fmt: skip
KFIELD_J3 = [  # (w, Ru, Cdl, k)
    (1e-2, 200.0, 1e-9, 1), (1e-2, 200.0, 1e-9, 2), (1e-2, 200.0, 0.0, 1), (1.0, 2e4, 0.0, 1),
    (1e-2, 200.0, 0.0, 2), (1e-3, 200.0, 1e-9, 1), (1e-3, 2000.0, 0.0, 1),
    (1e-3, 200.0, 0.0, 2),
]  # fmt: skip
TRANSPORT_R0 = [(w, ks) for ks in (math.inf, 30.0) for w in (0.25, 1.0, 25.0)]
TRANSPORT_RU = [(w, ks) for ks in (math.inf, 30.0) for w in (0.25, 25.0)]
CPE_TAU = 5 / (f * 0.1)  # test_cpe_ru_core: w = 5 at 0.1 V/s
CPE_FILMS = {
    "path 8 Nernstian film": SurfaceModel(Gamma_mol_cm2=1e-8, tau_film_s=CPE_TAU,
                                          Ru_ohm=500.0),
    "path 9 kinetic film": SurfaceModel(couples=(SurfaceCouple(ks_s=1.0),),
                                        Gamma_mol_cm2=1e-8, tau_film_s=CPE_TAU, Ru_ohm=500.0),
}  # fmt: skip
CPE = (1e-5, 0.8)


def cpe_name(label: str) -> str:
    """Case name of a test_cpe_ru_core film row."""
    return "cpe_" + label.split()[1]


def _path(model: SurfaceModel) -> str:
    """The retired surface.py function that ran a one-coefficient film."""
    ohmic = "_ohmic" if model.Ru_ohm > 0 else ""
    return f"{ohmic}_kinetic_film" if not model.reversible else f"{ohmic}_film"


# test_film_wide's R_u = 0 CVs (against the old path on the same grid): (key, kwargs)
WIDE_CVS = {
    "±2 V n 1": dict(),
    "±2 V n 2": dict(n=2),
    "±2 V α 0.1": dict(alpha=0.1),
    "1 mV/s from −2 V, k_s 1e-3": dict(ks=1e-3, w=0.01, v=1e-3, lo=-2.0, hi=0.5),
}


def wide_name(key: str) -> str:
    """Case name of a test_film_wide CV."""
    return "wide_" + {"±2 V n 1": "n1", "±2 V n 2": "n2", "±2 V α 0.1": "alpha0p1",
                      "1 mV/s from −2 V, k_s 1e-3": "slow_ks1em3"}[key]  # fmt: skip


def wide_case(kts=1e6, n=1, alpha=0.5, w=1.0, v=0.1, lo=-2.0, hi=2.0, ks=None):
    """(model, wave) of a test_film_wide CV at R_u = 0 (its child's model)."""
    tau = w / (n * f * v)
    ks = ks if ks is not None else kts * f * v
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=ks, alpha=alpha, n=n, E0=0.0),),
                         Gamma_mol_cm2=1e-9, tau_film_s=tau)  # fmt: skip
    return model, Waveform("CV", E_start=lo, E_vertex=hi, scan_rate_V_s=v)


def square_case() -> Case:
    """The v1.0 square fixture without R_u (test_layer_routing's "4 square")."""
    from echemlab import config, engine

    yaml = Path(__file__).parent / "fixtures" / "v1_0" / "fit_surface_square.yaml"
    cfg = config.from_yaml(yaml.read_text(encoding="utf-8"))
    from dataclasses import replace

    return Case("test_layer_routing (J2)", "the v1.0 square fixture at R_u = 0 (path 4)",
                "_square_layer", replace(cfg.chemistry, Ru_ohm=0.0),
                engine.electrode_area_m2(cfg.electrode), cfg.waveform)  # fmt: skip


def layer_square_case() -> Case:
    """test_layer_blocks' "square" law (test_ohmic_layer_speed.LAWS) at R_u = 0 on its CV:
    its square row for the R_u = 0 comparison."""
    from echemlab.surface import SurfaceSquare

    model = SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),),
                         square=SurfaceSquare(ks_s=20.0, kH_ox=1e9, kH_red=1e10))  # fmt: skip
    return Case("test_layer_blocks (J2)", 'LAWS["square"] at R_u = 0 (path 4)',
                "_square_layer", model, 7e-6, Waveform("CV", -0.4, 0.6, 0.1))  # fmt: skip


def _build() -> dict[str, Case]:
    """Every case, deduplicated by name (the refined-reference rows are R_u = 0 rows too)."""
    cv = Waveform("CV", E_start=-0.4, E_vertex=0.4, scan_rate_V_s=0.1)
    wide = Waveform("CV", -0.6, 0.6, 0.1)
    out: dict[str, Case] = {}
    for kts, w in BLOCKS_E10 + BLOCKS_J2:
        m = _blocks_film(kts, w)
        out[blocks_name(kts, w)] = Case("test_film_blocks (E10, J2)", f"k_s·t_scale {kts}, "
                                        f"w {w}, R_u 0", _path(m), m, 1e-6, cv)  # fmt: skip
    for kts, w, Ru, Cdl in BLOCKS_J3:
        m = _blocks_film(kts, w, Ru=Ru)
        out[blocks_name(kts, w, Ru, Cdl)] = Case(
            "test_film_blocks (J3)", f"k_s·t_scale {kts}, w {w}, R_u {Ru}, C_dl {Cdl}",
            _path(m), m, 1e-6, cv, Cdl_F=Cdl)  # fmt: skip
    for w, Ru, Cdl, k in KFIELD_J3:
        m = _kfield_film("nernst", w, k=k, Ru=Ru)
        out[kfield_name(w, Ru, Cdl, k)] = Case(
            "test_film_kfield (J3)", f"Nernst film, {k} couple(s), w {w}, R_u {Ru}, C_dl {Cdl}",
            _path(m), m, 1e-6, cv, Cdl_F=Cdl)  # fmt: skip
    for label, m in CPE_FILMS.items():
        out[cpe_name(label)] = Case("test_cpe_ru_core (J3)", f"{label}, CPE {CPE} behind R_u",
                                    _path(m), m, 1e-5, cv, cpe=CPE)  # fmt: skip
    for w, ks in TRANSPORT_R0:
        m = _transport_film(w, ks)
        out[transport_name(w, ks)] = Case("test_film_transport (r → 1)", f"w {w}, k_s {ks}",
                                          _path(m), m, 1e-6, wide)  # fmt: skip
    m = _transport_film(1.0, 30.0, lambda_eV=0.5)
    out[transport_name(1.0, 30.0, marcus=True)] = Case(
        "test_film_transport (r → 1)", "w 1, k_s 30, Marcus λ 0.5 eV", _path(m), m, 1e-6, wide
    )
    for w, ks in TRANSPORT_RU:
        m = _transport_film(w, ks, gamma=1e-8, Ru=500.0)
        out[transport_name(w, ks, behind=True)] = Case(
            "test_film_transport (r → 1, behind R_u)", f"w {w}, k_s {ks}, R_u 500, C_dl 1e-6",
            _path(m), m, 1e-6, wide, Cdl_F=1e-6)  # fmt: skip
    for key, kw in WIDE_CVS.items():
        m, wave = wide_case(**kw)
        out[wide_name(key)] = Case("test_film_wide (J2, R_u 0)", f"{key}, w {kw.get('w', 1.0)}",
                                   _path(m), m, 1e-6, wave)  # fmt: skip
    out["square_r0"] = square_case()
    out["layer_square_r0"] = layer_square_case()
    return out


CASES = _build()


def fixture_path(name: str) -> Path:
    """Path of one case's CSV."""
    return FOLDER / f"{name}.csv"


def read(name: str) -> tuple[dict, pd.DataFrame]:
    """(header dict, data frame) of one fixture."""
    header = {}
    with fixture_path(name).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("# "):
                break
            key, _, value = line[2:].rstrip("\n").partition(": ")
            header[key] = value
    df = pd.read_csv(fixture_path(name), comment="#")
    return header, df


def compare(name: str, current: np.ndarray, bound: float) -> float:
    """max |current − fixture| / i_p, printed beside the bound and the fixture's own error;
    the caller asserts it."""
    header, df = read(name)
    ref = df["current_A"].to_numpy()
    ip = np.max(np.abs(ref))
    dev = float(np.max(np.abs(np.asarray(current) - ref)) / ip)
    own = float(header["own_error_max_rel_ip"])
    print(f"{name}: {dev:.2e} of i_p <= {bound:g} (fixture's own error {own:.2e})")
    return dev


def header_parameters(name: str) -> dict:
    """The header's parameters JSON, parsed (inf written as Infinity)."""
    return json.loads(read(name)[0]["parameters"])
