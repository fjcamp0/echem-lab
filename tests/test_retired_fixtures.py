"""Frozen curves of the surface paths that were retired: tests/fixtures/retired_paths/.

Every fixture is well-formed (header keys, the preset, finite data), its header's
parameters are the case table's (tests/_retired_fixtures.py: the table and the files cannot
drift apart), its own error matches its own_error_A column, and there is one file per case,
no stray one. The comparisons themselves are in the consumer tests (test_film_blocks,
test_film_kfield, test_cpe_ru_core, test_film_transport, test_film_wide, test_layer_routing).
"""

import json

import _retired_fixtures as rf
import numpy as np
import pytest


def test_one_file_per_case_and_no_stray_file():
    """The folder holds exactly the cases' CSVs."""
    have = {p.stem for p in rf.FOLDER.glob("*.csv")}
    assert have == set(rf.CASES)


@pytest.mark.parametrize("name", sorted(rf.CASES))
def test_fixture_is_well_formed_and_matches_its_case(name):
    """Header keys in order, the preset, the parameters, the own error, finite data."""
    header, df = rf.read(name)
    assert tuple(header) == rf.HEADER_KEYS
    assert header["fixture"] == name
    assert header["retired_path"] == f"surface.{rf.CASES[name].path}"
    want = json.loads(json.dumps(rf.CASES[name].parameters(), sort_keys=True))
    assert rf.header_parameters(name) == want
    if rf.CASES[name].path == "_square_layer":
        assert f"KINETIC_RTOL {rf.SQUARE_RTOL:g}" in header["preset"]
    else:
        assert f"mesh_refine {rf.REFINE:g}" in header["preset"]
        assert json.loads(header["error_reference"]) == {"mesh_refine": rf.ERROR_REFINE}
    assert tuple(df.columns) == rf.COLUMNS
    assert np.all(np.isfinite(df.to_numpy())) and np.all(np.diff(df["time_s"]) >= 0)
    ip = np.max(np.abs(df["current_A"]))
    own = float(header["own_error_max_rel_ip"])
    assert own == pytest.approx(np.max(np.abs(df["own_error_A"])) / ip, rel=1e-3)
