"""Capture Soft Potato 3.4.2 reference curves as frozen CSV test fixtures.

Purpose: Soft Potato left echem-lab's runtime dependencies in 2.0. Before it did, the curves
it computes for the cases below are written next to this file, so that later tests read
frozen data instead of calling it. Two groups:

  * golden-only cases (nothing else covers them):
    radial + second order (dimerization, second-order catalysis, disproportionation, on a
    sphere), radial + Marcus-Hush-Chidsey, radial + R_u, cylinder CV;
  * the inputs and outputs of the four parity tests of tests/test_native_solver.py
    (test_native_matches_soft_potato_at_strict, test_three_segment_cv_matches_soft_potato,
    test_ru_start_agrees_with_soft_potato_at_t0, test_t0_current_follows_soft_potato_convention).

Usage (from echem-lab/, with the `crosscheck` extra; it is NOT part of the test suite):

    env -u VIRTUAL_ENV uv run --frozen --extra crosscheck \
        python tests/fixtures/softpotato_3_4_2/capture_softpotato.py
    ... capture_softpotato.py --only radial_marcus      # one or more case names
    ... capture_softpotato.py --list

Inputs: the CASES table below (echemlab.params / echemlab.mechanism objects only).
Outputs: one `<case>.csv` per case in this directory. Each starts with `# key: value`
header lines (Soft Potato, echem-lab commit, Python, SciPy and NumPy versions, preset, every
parameter as JSON, the output-time grid, the fixture's own error) and then the columns
time_s, potential_V, current_A, own_error_A. The module imports without softpotato (the
tests use CASES and `fixture_path`); only `run_case` and `capture` need it.

Preset: every case is captured at the
strict preset, rtol 1e-10 and mesh_refine 4, and once more at mesh_refine 2 (the repo's
"Strict"). The refine 2 minus refine 4 current is the fixture's own error estimate: per
point in the column own_error_A, and as max |di| / i_p in the header line
own_error_max_rel_ip (i_p = max |current_A| of the fixture).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from echemlab.mechanism import (
    ChemicalStep,
    ElectronTransfer,
    MechanismSpec,
    SpeciesSpec,
)
from echemlab.params import NUMERICS_PRESETS, Chemistry, Electrode, Numerics, Waveform

HERE = Path(__file__).resolve().parent
EXPECTED_SOFTPOTATO = "3.4.2"
N_POINTS = 801  # output times of the parity tests; sampled (average=False), as they do
# own_error_A = i(mesh_refine 2) - i(mesh_refine 4) at the same rtol: the error estimate.
CSV_COLUMNS = ("time_s", "potential_V", "current_A", "own_error_A")

# Soft Potato named: Numerics() is "auto" (native) since M6a, and these are its fixtures
STRICT = replace(NUMERICS_PRESETS["Strict"], engine="softpotato")  # rtol 1e-10, mesh 2
NORMAL = Numerics(engine="softpotato")
# The "strict" preset: rtol 1e-10, mesh_refine 4. Every fixture is at it.
P9_STRICT = Numerics(rtol=1e-10, mesh_refine=4.0, engine="softpotato")
# The coarser run whose difference from P9_STRICT is stored as each fixture's own error.
ERROR_REFERENCE = STRICT
PLANAR = Electrode(area_mm2=7.07)
CV = Waveform("CV", 0.5, -0.5, 0.1)
BV = dict(kinetics="butler_volmer")

# ---- radial parameter sets (closest defensible values) ------
# The sets are only named by reference (the D12 rows, the A11 couple, the F2 case, the B3
# cylinder), and the prototypes use planar electrodes, so:
#   radius 5 um sphere (B4's radius); cylinder r0 = 10 um, length 1 mm (B3's r0);
#   D = 1e-5 cm2/s, c = 1 mM, E0 = 0, 0.1 V/s, as in the P3/P4 scripts.
SPHERE = Electrode(geometry="sphere", radius_um=5.0)
CYLINDER = Electrode(geometry="cylinder", radius_um=10.0, length_mm=1.0)
D = 1.0e-5  # cm2/s


def _species(*items: tuple[str, float]) -> tuple[SpeciesSpec, ...]:
    """SpeciesSpec tuple from (name, c_mM) pairs, all with D = 1e-5 cm2/s."""
    return tuple(SpeciesSpec(n, D, c) for n, c in items)


def _ec_spec(name: str, species, step: ChemicalStep, k0_cm_s: float = 100.0) -> MechanismSpec:
    """E (Ox + e <-> Red, k0 = 100 cm/s: the 'reversible' convention of P4) + one step."""
    return MechanismSpec(name, species, (ElectronTransfer("Ox", "Red", 0.0, 1, k0_cm_s),), (step,))


# Conventions: dimerization with k_loss = 4e7 M-1 s-1 (lambda = k_loss c RT/(F v)
# ~ 1e4 at 0.1 V/s), stored as k = k_loss/2 (rate-of-reaction convention, which is
# also what Soft Potato's DimerizationReaction takes: d[B]/dt = -2 k [B]^2).
DIMERIZATION = _ec_spec(
    "EC2 dimerization",
    _species(("Ox", 1.0), ("Red", 0.0), ("P", 0.0)),
    ChemicalStep("dimerization", ("Red",), ("P",), 2.0e7),
)
# Catalysis Red + Y -> Ox, Y in 10-fold excess (10 mM): k c_Y = 1e3 s-1 (D7's value).
CATALYSIS = _ec_spec(
    "EC' second order",
    _species(("Ox", 1.0), ("Red", 0.0), ("Y", 10.0)),
    ChemicalStep("second_order", ("Red", "Y"), ("Ox",), 1.0e5),
)
# Disproportionation 2 Red -> Ox + P, k = 1e6 M-1 s-1 (k c = 1e3 s-1).
DISPROPORTIONATION = _ec_spec(
    "E + disproportionation",
    _species(("Ox", 1.0), ("Red", 0.0), ("P", 0.0)),
    ChemicalStep("disproportionation", ("Red",), ("Ox", "P"), 1.0e6),
)
SECOND_ORDER_WAVE = Waveform("CV", 0.5, -0.3, 0.1)  # P4's window for the E + C cases

# A11: the couple of tests/test_marcus_solution.py (k0 1e-3 cm/s, lambda 0.3 eV), on a sphere.
MARCUS_CHEM = Chemistry(kinetics="marcus", k0_cm_s=1e-3, lambda_eV=0.3, D_ox_cm2_s=D, D_red_cm2_s=D)
# F2: P3's case (BV, k0 0.01 cm/s, D 1e-5, CV 0.4 -> -0.4 V at 0.1 V/s, C_dl 0), R_u = 1e7 ohm.
# P3 used 2000 ohm on a 7.07 mm2 disc (i_p ~ 19 uA, drop ~ 38 mV); a 5 um sphere carries
# ~ 4 nA, so R_u is scaled to the same drop (~ 40 mV): 2000 ohm there would change nothing.
RU_CHEM = Chemistry(**BV, k0_cm_s=0.01, D_ox_cm2_s=D, D_red_cm2_s=D, Ru_ohm=1.0e7)
RU_WAVE = Waveform("CV", 0.4, -0.4, 0.1)
# B3: the cylinder with a CV (not an LSV), BV k0 0.01 cm/s.
CYLINDER_CHEM = Chemistry(**BV, k0_cm_s=0.01, D_ox_cm2_s=D, D_red_cm2_s=D)

# ---- the parity tests' inputs (copied from tests/test_native_solver.py; a test checks that
# the copy has not drifted) ------------------------------------------------------------------
PARITY_CASES = {
    "E-reversible": (Chemistry(), CV),
    **{f"BV-k0={k:g}": (Chemistry(**BV, k0_cm_s=k), CV) for k in (1e-4, 1e-3, 1e-2, 1e-1)},
    "BV-alpha=0.3": (Chemistry(**BV, k0_cm_s=1e-3, alpha=0.3), CV),
    "BV-unequal-D": (Chemistry(**BV, k0_cm_s=1e-3, D_ox_cm2_s=1e-5, D_red_cm2_s=4e-6), CV),
    "anodic-reduced-bulk": (Chemistry(c_ox_mM=0.0, c_red_mM=1.0), Waveform("CV", -0.5, 0.5)),
    **{f"EC-k={k:g}": (Chemistry(mechanism="EC", k_chem_s=k), CV) for k in (0.1, 1, 10)},
    **{f"EC'-k={k:g}": (Chemistry(mechanism="EC'", k_chem_s=k), CV) for k in (0.1, 1, 10)},
    "Marcus-0.5eV": (Chemistry(kinetics="marcus", k0_cm_s=1e-3, lambda_eV=0.5), CV),
    "two-cycles": (Chemistry(**BV, k0_cm_s=1e-3), replace(CV, n_cycles=2)),
    "LSV": (Chemistry(**BV, k0_cm_s=1e-3), Waveform("LSV", 0.5, -0.5, 0.1)),
    "CA": (Chemistry(), Waveform("CA", E_step=-0.5, duration_s=2.0)),
}


@dataclass(frozen=True)
class Case:
    """One frozen curve: what to run, at which preset, on which output times."""

    name: str  # CSV file stem
    group: str  # "golden" (uncovered case) or "parity" (input of a parity test)
    note: str  # what it is for, one line (goes into the header)
    model: Chemistry | MechanismSpec
    electrode: Electrode
    wave: Waveform
    numerics: Numerics = P9_STRICT
    Cdl_F: float = 0.0
    t_end_s: float | None = None  # None: the programme's length (_duration)
    n_points: int = N_POINTS


def _slug(name: str) -> str:
    """File-name stem of a parity case ('EC'-k=1' -> 'EC-prime-k-1')."""
    return name.replace("'", "-prime").replace("=", "-")


def duration(wave: Waveform) -> float:
    """Length (s) of a programme, every leg of a multi-segment CV included."""
    from echemlab import solution  # light import; kept local so `--list` stays instant

    return solution._programme(wave)[-1][1]


def _build_cases() -> dict[str, Case]:
    """The full table, in capture order."""
    cases: list[Case] = [
        Case("radial_second_order_dimerization", "golden",
             "radial + second order: EC2 dimerization on a sphere (D12)",
             DIMERIZATION, SPHERE, SECOND_ORDER_WAVE),
        Case("radial_second_order_catalysis", "golden",
             "radial + second order: Red + Y -> Ox catalysis on a sphere (D12)",
             CATALYSIS, SPHERE, SECOND_ORDER_WAVE),
        Case("radial_second_order_disproportionation", "golden",
             "radial + second order: 2 Red -> Ox + P on a sphere (D12)",
             DISPROPORTIONATION, SPHERE, SECOND_ORDER_WAVE),
        Case("radial_marcus", "golden",
             "radial + Marcus-Hush-Chidsey: A11's couple on a sphere",
             MARCUS_CHEM, SPHERE, CV),
        Case("radial_ru", "golden",
             "radial + R_u: F2's case on a sphere (R_u scaled to the same drop)",
             RU_CHEM, SPHERE, RU_WAVE),
        Case("cylinder_cv", "golden",
             "cylinder CV (B3's cylinder), Butler-Volmer",
             CYLINDER_CHEM, CYLINDER, CV),
    ]  # fmt: skip
    for name, (chem, wave) in PARITY_CASES.items():
        cases.append(Case(f"parity_{_slug(name)}", "parity",
                          f"test_native_matches_soft_potato_at_strict[{name}]"
                          + ("; also test_t0_current_follows_soft_potato_convention"
                             if name == "E-reversible" else ""),
                          chem, PLANAR, wave,
                          t_end_s=None))  # fmt: skip
    three = Waveform("CV", 0.0, -0.5, 0.1, E_vertex2=0.5)
    for kin in ("butler_volmer", "marcus"):
        chem = Chemistry(kinetics=kin, k0_cm_s=1e-3, lambda_eV=0.5)
        cases.append(Case(f"parity_three_segment_{kin}", "parity",
                          f"test_three_segment_cv_matches_soft_potato[{kin}]",
                          chem, PLANAR, three))  # fmt: skip
    # test_ru_start_agrees_with_soft_potato_at_t0: R_u = 1e-3 ohm (negligible on the Soft
    # Potato path), C_dl = 1e-5 F, CV 0.4 -> -0.4 V, 401 times on [0, 16] s. The test runs
    # at Normal; the fixture is at the strict preset like every other one.
    ru_start = Chemistry(**BV, k0_cm_s=0.01, D_ox_cm2_s=D, D_red_cm2_s=D, Ru_ohm=1e-3)
    cases.append(Case("parity_ru_start", "parity",
                      "test_ru_start_agrees_with_soft_potato_at_t0 (the test runs at Normal)",
                      ru_start, PLANAR, Waveform("CV", 0.4, -0.4, 0.1),
                      Cdl_F=1e-5, t_end_s=16.0, n_points=401))  # fmt: skip
    return {c.name: c for c in cases}


CASES = _build_cases()


def output_times(case: Case) -> np.ndarray:
    """The output times of a case: linspace(0, t_end, n_points)."""
    end = case.t_end_s if case.t_end_s is not None else duration(case.wave)
    return np.linspace(0.0, end, case.n_points)


def fixture_path(case: Case | str) -> Path:
    """Path of a case's CSV."""
    return HERE / f"{case if isinstance(case, str) else case.name}.csv"


def _jsonable(obj):
    """Dataclass / tuple / NaN-safe structure for json.dumps (NaN is written as null)."""
    if isinstance(obj, Numerics):
        # defaults left out, as params.numerics_record does, so headers captured before
        # each field read the same: the form of fast steps, the grid; a
        # fit's frozen grid plan is never recorded
        skip = {"grid_plan"} | {k for k, d in (("equilibrium", "lumped"), ("grid", "fixed"))
                                if getattr(obj, k) == d}  # fmt: skip
        return {f.name: _jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)
                if f.name not in skip}  # fmt: skip
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _jsonable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _wave_record(wave) -> dict:
    """The waveform as the frozen headers record it: the default acquisition block (1.x's
    ramp, M0c-2b) is left out, as config.to_yaml leaves it out, so headers captured before
    the block existed still describe the same inputs; likewise the default observation and
    an absent pulse block."""
    record = _jsonable(wave)
    if wave.acquisition == type(wave.acquisition)():
        record.pop("acquisition", None)
    if getattr(wave, "observation", "current") == "current":  # currents, as before
        record.pop("observation", None)
    if getattr(wave, "pulse", None) is None:  # no pulse block, as config.to_yaml
        record.pop("pulse", None)
    return record


def parameters(case: Case) -> dict:
    """Every input of a case as plain JSON data (what the header records)."""
    model = _jsonable(case.model)
    # T_K came after the capture, which ran at Soft Potato's fixed 298.15 K: recorded only
    # away from it, as model files write it
    if isinstance(model, dict) and model.get("T_K") == 298.15:
        model.pop("T_K")
    return {
        "model": model,
        "electrode": _jsonable(case.electrode),
        "waveform": _wave_record(case.wave),
        "numerics": _jsonable(case.numerics),
        "Cdl_F": case.Cdl_F,
        "average": False,
        "output_times": {"kind": "linspace", "start_s": 0.0,
                         "stop_s": float(output_times(case)[-1]), "n": case.n_points},
    }  # fmt: skip


def _git(*args: str) -> str:
    """Output of a git command run in this repository ('' if it fails)."""
    try:
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True,
                              check=True).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return ""


def preset_name(numerics: Numerics) -> str:
    """Name of a capture preset as the header records it."""
    for name, value in (("P9 strict", P9_STRICT), ("Strict", STRICT), ("Normal", NORMAL)):
        if numerics == value:
            return name
    return "custom"


def header(case: Case, sp_version: str, own_error: float) -> list[str]:
    """The `# key: value` header lines of a case's CSV (own_error: max |di| / i_p)."""
    import numpy
    import scipy

    commit = _git("rev-parse", "HEAD") or "unknown"
    dirty = _git("status", "--porcelain", "--", str(HERE.parent.parent / "echemlab"))
    cols = ",".join(CSV_COLUMNS)
    lines = {
        "fixture": case.name,
        "group": case.group,
        "note": case.note,
        "softpotato_version": sp_version,
        "echemlab_commit": commit + ("+dirty" if dirty else ""),
        "scipy_version": scipy.__version__,
        "numpy_version": numpy.__version__,
        "python_version": sys.version.split()[0],
        "preset": preset_name(case.numerics),
        "parameters": json.dumps(parameters(case), sort_keys=True),
        "error_reference": json.dumps(_jsonable(ERROR_REFERENCE), sort_keys=True),
        "own_error_max_rel_ip": f"{own_error:.3e}",
        "own_error_definition": ("max |i(error_reference) - i(preset)| / i_p, i_p = max "
                                 "|current_A|; per point in own_error_A"),
        "units": ("time_s s, potential_V V, current_A A (sampled, not bin-averaged), "
                  "own_error_A A"),
        "columns": cols,
    }  # fmt: skip
    return [f"# {k}: {v}" for k, v in lines.items()]


def _live():
    """tests/softpotato_live.py (imports softpotato), the 1.x Soft Potato adapter until 2.0;
    tests/ is put on sys.path when this file runs as a script."""
    tests = str(HERE.parents[1])
    if tests not in sys.path:
        sys.path.insert(0, tests)
    import softpotato_live

    return softpotato_live


def run_case(case: Case, numerics: Numerics | None = None) -> np.ndarray:
    """Run Soft Potato on a case; return (time, potential, current), shape (n, 3).

    numerics defaults to the case's own preset. Needs softpotato (the `crosscheck` extra)
    and the 1.x engine path, which moved to tests/softpotato_live.py (it ran as
    engine.run with Numerics(engine="softpotato") when the fixtures were captured). Raises
    RuntimeError if the Soft Potato version is not 3.4.2.
    """
    live = _live()
    if live.SOFTPOTATO_VERSION != EXPECTED_SOFTPOTATO:
        raise RuntimeError(f"Soft Potato {live.SOFTPOTATO_VERSION} installed, "
                           f"{EXPECTED_SOFTPOTATO} expected")  # fmt: skip
    res = live.run(case.model, case.electrode, case.wave, t_eval=output_times(case),
                     Cdl_F=case.Cdl_F, average=False,
                     numerics=numerics or case.numerics)  # fmt: skip
    return np.column_stack([res.time, res.potential, res.current])


def capture(case: Case) -> tuple[list[str], np.ndarray]:
    """Run a case at its preset and at ERROR_REFERENCE; return (header, array (n, 4)).

    The fourth column is i(ERROR_REFERENCE) - i(preset), the fixture's own error.
    """
    data = run_case(case)
    coarse = run_case(case, ERROR_REFERENCE)
    if not np.array_equal(coarse[:, 0], data[:, 0]):
        raise RuntimeError(f"{case.name}: output times differ between the two runs")
    err = coarse[:, 2] - data[:, 2]
    own = float(np.max(np.abs(err)) / np.max(np.abs(data[:, 2])))
    return header(case, _live().SOFTPOTATO_VERSION, own), np.column_stack([data, err])


def write_csv(case: Case, lines: list[str], data: np.ndarray) -> Path:
    """Write header + data to the case's CSV (17 significant digits: lossless doubles)."""
    path = fixture_path(case)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n" + ",".join(CSV_COLUMNS) + "\n")
        for row in data:  # the error column is an estimate: 7 significant digits are enough
            fh.write(",".join(f"{x:.17g}" for x in row[:3]) + f",{row[3]:.6e}\n")
    return path


def main(argv: list[str] | None = None) -> int:
    """Command line: capture every case, or the ones named with --only."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="+", metavar="CASE", help="case names to capture")
    ap.add_argument("--list", action="store_true", help="list the case names and exit")
    args = ap.parse_args(argv)
    if args.list:
        print("\n".join(f"{c.group:7s} {c.name}" for c in CASES.values()))
        return 0
    names = args.only or list(CASES)
    unknown = [n for n in names if n not in CASES]
    if unknown:
        ap.error(f"unknown case(s): {', '.join(unknown)}")
    try:
        import softpotato  # noqa: F401
    except ImportError:
        print("softpotato is not importable: nothing captured", file=sys.stderr)
        return 1
    import time

    for name in names:
        t0 = time.perf_counter()
        lines, data = capture(CASES[name])
        path = write_csv(CASES[name], lines, data)
        own = next(x for x in lines if x.startswith("# own_error_max_rel_ip"))
        print(f"{name}: {len(data)} rows, {time.perf_counter() - t0:.1f} s "
              f"({own[2:]}) -> {path.name}", flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
