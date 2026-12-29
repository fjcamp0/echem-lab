"""Frozen Soft Potato 3.4.2 reference curves (tests/fixtures/softpotato_3_4_2/).

The CSVs were captured by capture_softpotato.py in that folder, at the strict preset
(rtol 1e-10, mesh_refine 4; the headers call it "P9 strict"), each with its own error
estimate (refine 2 minus refine 4, per point and as max |di| / i_p in the header). What
is tested here:

a. every fixture is well-formed: header with Soft Potato version, echem-lab commit,
   Python/SciPy/NumPy versions, preset, every parameter and the own error; the parameters in
   the header are the ones the capture script defines (the table and the files cannot drift
   apart); the header's own error matches the own_error_A column; finite data on the
   recorded output times; no missing and no stray file;
b. the parity inputs the script copies from test_native_solver.py have not drifted from it;
c. when softpotato is importable (and is 3.4.2), re-running the capture reproduces each
   fixture, tiered: to 1e-8 of i_p when the running
   Python and SciPy versions are the header's (only round-off may differ); otherwise to
   3e-5 of i_p, with a warning that names the change (a different SciPy may take other
   integrator steps; 3e-5 is ten times below the core's 3e-4 tolerance).

Not here, on purpose: the comparison of echem-lab's core with these curves at 3e-4 of i_p,
which the solver tests that read these fixtures make. The four parity tests of
test_native_solver.py still call Soft Potato and are not rewired.
"""

import importlib.util
import json
import re
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FIXTURES = Path(__file__).parent / "fixtures" / "softpotato_3_4_2"


def _load_capture():
    """Import capture_softpotato.py by path (the fixtures folder is not a package)."""
    path = FIXTURES / "capture_softpotato.py"
    spec = importlib.util.spec_from_file_location("capture_softpotato", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["capture_softpotato"] = module  # dataclasses resolve annotations through it
    spec.loader.exec_module(module)
    return module


cap = _load_capture()
HEADER_KEYS = {
    "fixture", "group", "note", "softpotato_version", "echemlab_commit", "scipy_version",
    "numpy_version", "python_version", "preset", "parameters", "error_reference",
    "own_error_max_rel_ip", "own_error_definition", "units", "columns",
}  # fmt: skip
SAME_ENVIRONMENT_RTOL = 1e-8  # of i_p: same code, same Python and SciPy, round-off only
OTHER_ENVIRONMENT_RTOL = 3e-5  # of i_p: 10x below 2.0's 3e-4 tolerance against the fixtures


def running_versions() -> dict[str, str]:
    """Python and SciPy versions of the running interpreter, keyed as in the CSV header."""
    import scipy

    return {"python_version": sys.version.split()[0], "scipy_version": scipy.__version__}


def reproduction_tolerance(header: dict, running: dict[str, str]) -> tuple[float, str | None]:
    """(tolerance relative to i_p, warning text or None) for re-running a fixture's capture."""
    changed = [f"{k.split('_')[0]} {header[k]} (fixture) -> {v} (running)"
               for k, v in running.items() if header[k] != v]  # fmt: skip
    if not changed:
        return SAME_ENVIRONMENT_RTOL, None
    return OTHER_ENVIRONMENT_RTOL, (
        f"{header['fixture']}: environment differs from the capture ({'; '.join(changed)}); "
        f"reproduction checked to {OTHER_ENVIRONMENT_RTOL:g} of i_p instead of "
        f"{SAME_ENVIRONMENT_RTOL:g}"
    )


def read_fixture(name: str) -> tuple[dict, pd.DataFrame]:
    """(header dict, data frame) of one fixture CSV."""
    header = {}
    with cap.fixture_path(name).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("# "):
                break
            key, _, value = line[2:].rstrip("\n").partition(": ")
            header[key] = value
    return header, pd.read_csv(cap.fixture_path(name), comment="#")


def test_the_four_uncovered_cases_and_the_parity_inputs_are_all_there():
    """Golden cases: radial + second order (three kinds), radial + Marcus, radial + R_u,
    cylinder CV. Parity: 18 strict cases, 2 three-segment CVs, the R_u start-up."""
    golden = {n for n, c in cap.CASES.items() if c.group == "golden"}
    assert golden == {"radial_second_order_dimerization", "radial_second_order_catalysis",
                      "radial_second_order_disproportionation", "radial_marcus", "radial_ru",
                      "cylinder_cv"}  # fmt: skip
    parity = [n for n, c in cap.CASES.items() if c.group == "parity"]
    assert len(parity) == len(cap.PARITY_CASES) + 3
    assert cap.CASES["radial_ru"].electrode.geometry == "sphere"
    assert cap.CASES["cylinder_cv"].wave.technique == "CV"


def test_no_missing_and_no_stray_fixture():
    """The folder holds exactly one CSV per case (macOS '* 2.csv' copies would show here)."""
    on_disk = {p.stem for p in FIXTURES.glob("*.csv")}
    assert on_disk == set(cap.CASES)


@pytest.mark.parametrize("name", list(cap.CASES))
def test_fixture_header_and_data_are_well_formed(name):
    """Header complete and consistent with the capture table; data finite on the recorded
    output times; the potential starts at E_start; the time column strictly increases."""
    case = cap.CASES[name]
    header, df = read_fixture(name)
    assert set(header) == HEADER_KEYS
    assert header["fixture"] == name and header["group"] == case.group
    assert header["softpotato_version"] == cap.EXPECTED_SOFTPOTATO
    assert re.fullmatch(r"[0-9a-f]{40}(\+dirty)?", header["echemlab_commit"])
    assert re.fullmatch(r"\d+\.\d+(\.\d+)?", header["scipy_version"])
    assert re.fullmatch(r"\d+\.\d+(\.\d+)?", header["numpy_version"])
    assert re.fullmatch(r"\d+\.\d+\.\d+", header["python_version"])
    assert header["preset"] == "P9 strict" and case.numerics == cap.P9_STRICT
    assert json.loads(header["parameters"]) == json.loads(
        json.dumps(cap.parameters(case), sort_keys=True)
    )
    assert json.loads(header["error_reference"]) == cap._jsonable(cap.ERROR_REFERENCE)
    assert tuple(df.columns) == cap.CSV_COLUMNS == tuple(header["columns"].split(","))
    assert len(df) == case.n_points
    assert np.isfinite(df.to_numpy()).all()
    assert np.array_equal(df["time_s"].to_numpy(), cap.output_times(case))
    assert np.all(np.diff(df["time_s"].to_numpy()) > 0)
    wave = case.wave
    start = wave.E_step if wave.technique == "CA" else wave.E_start
    assert df["potential_V"].iloc[0] == pytest.approx(start, abs=1e-12)
    ip = np.max(np.abs(df["current_A"]))
    assert ip > 0
    own = float(header["own_error_max_rel_ip"])  # 4 significant digits in the header
    assert own == pytest.approx(np.max(np.abs(df["own_error_A"])) / ip, rel=1e-3)


def test_parity_inputs_copied_by_the_capture_script_match_test_native_solver():
    """The script keeps its own copy of CASES and of the three-segment / R_u-start inputs;
    this fails if test_native_solver.py changes them and the fixtures are not recaptured."""
    import test_native_solver as tns

    assert cap.PARITY_CASES == tns.CASES
    # the capture's presets carry Soft Potato's engine name as a label (the 1.x
    # adapter, tests/softpotato_live.py, reads only rtol, mesh_refine and equilibrium)
    assert cap.PLANAR == tns.PLANAR and cap.STRICT == replace(tns.STRICT, engine="softpotato")
    assert cap.STRICT.rtol == 1e-10 and cap.STRICT.mesh_refine == 2.0
    assert cap.P9_STRICT.rtol == 1e-10 and cap.P9_STRICT.mesh_refine == 4.0
    assert cap.P9_STRICT.engine == "softpotato" and cap.ERROR_REFERENCE == cap.STRICT
    for kin in ("butler_volmer", "marcus"):  # test_three_segment_cv_matches_soft_potato
        case = cap.CASES[f"parity_three_segment_{kin}"]
        assert case.model.kinetics == kin and case.model.k0_cm_s == 1e-3
        assert case.model.lambda_eV == 0.5
        w = case.wave
        assert (w.technique, w.E_start, w.E_vertex, w.scan_rate_V_s, w.E_vertex2) == (
            "CV", 0.0, -0.5, 0.1, 0.5)  # fmt: skip
    ru = cap.CASES["parity_ru_start"]  # test_ru_start_agrees_with_soft_potato_at_t0
    assert ru.model == tns._ohmic_chem(1e-3) and ru.Cdl_F == 1e-5
    # The test runs at Normal; the fixture is at the strict preset like the others.
    assert ru.wave == tns.RC_WAVE and ru.numerics == cap.P9_STRICT
    assert np.array_equal(cap.output_times(ru), np.linspace(0, 16, 401))
    t = np.linspace(0.0, tns._duration(tns.CV), 801)
    assert np.array_equal(cap.output_times(cap.CASES["parity_E-reversible"]), t)


def _softpotato_342():
    """Skip unless Soft Potato 3.4.2 is importable (the capture environment)."""
    sp = pytest.importorskip("softpotato")
    if sp.__version__ != cap.EXPECTED_SOFTPOTATO:
        pytest.skip(f"softpotato {sp.__version__} installed, fixtures are from 3.4.2")


def test_reproduction_tolerance_is_tiered_on_the_header_versions():
    """Same Python and SciPy: 1e-8 of i_p, no warning. Either one changed: 3e-5 of i_p and a
    warning naming the header and running versions (faked here)."""
    header, _ = read_fixture("parity_E-reversible")
    same = {k: header[k] for k in ("python_version", "scipy_version")}
    assert reproduction_tolerance(header, same) == (1e-8, None)
    tol, msg = reproduction_tolerance(header, {**same, "scipy_version": "9.9.9"})
    assert tol == 3e-5
    assert f"scipy {header['scipy_version']} (fixture) -> 9.9.9 (running)" in msg
    assert "python" not in msg
    tol, msg = reproduction_tolerance(header, {"python_version": "3.99.0", "scipy_version": "0.1"})
    assert tol == 3e-5 and "python" in msg and "scipy" in msg


def _check_reproduction(name: str, running: dict[str, str]) -> None:
    """Re-run a fixture's capture at its preset; compare at the tier the versions select."""
    header, frozen = read_fixture(name)
    tol, msg = reproduction_tolerance(header, running)
    if msg:
        warnings.warn(msg, stacklevel=2)
    data = cap.run_case(cap.CASES[name])
    assert np.array_equal(data[:, 0], frozen["time_s"].to_numpy())
    ip = np.max(np.abs(frozen["current_A"]))
    dev = np.max(np.abs(data[:, 2] - frozen["current_A"].to_numpy())) / ip
    assert dev <= tol, f"{name}: |di| = {dev:.2e} of i_p > {tol:g}"
    assert np.max(np.abs(data[:, 1] - frozen["potential_V"].to_numpy())) <= 1e-12


@pytest.mark.slow
@pytest.mark.parametrize("name", list(cap.CASES))
def test_rerunning_the_capture_reproduces_the_fixture(name):
    """Re-running the capture at the strict preset reproduces the fixture: 1e-8 of i_p when Python
    and SciPy are the header's, else 3e-5 of i_p with a warning (not a skip).

    Only the preset run is repeated, not the refine-2 error run. radial_ru runs Soft
    Potato's R_u fixed point and is the longest case.
    """
    _softpotato_342()
    _check_reproduction(name, running_versions())


@pytest.mark.slow
def test_reproduction_in_another_environment_warns_and_uses_the_loose_tier():
    """The fallback path end to end, with the running SciPy version faked: the rerun is
    compared at 3e-5 of i_p and a UserWarning names the environment change."""
    _softpotato_342()
    fake = {**running_versions(), "scipy_version": "0.0.0-fake"}
    with pytest.warns(UserWarning, match=r"scipy .* \(fixture\) -> 0\.0\.0-fake \(running\)"):
        _check_reproduction("parity_E-reversible", fake)
