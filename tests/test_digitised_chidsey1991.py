"""Chidsey 1991's Fig. 4A, digitised, against the literature case's rate law.

Inputs: the digitised points and curve of Fig. 4A (two CSV files, ``E_minus_E0_V`` and
``log10_k`` columns), kept out of the public repository; the case
``examples/literature/chidsey1991_mhc``. Every test skips when the files are absent.
Outputs: none; the rate law ``literature.rate_law`` must follow the figure.
"""

import csv
from pathlib import Path

import pytest

from echemlab import literature

DATA = Path(__file__).resolve().parents[1] / "references"
POINTS, CURVE = DATA / "chidsey1991_fig4a.csv", DATA / "chidsey1991_fig4a_curve.csv"


def _rows(path: Path) -> list[tuple[float, float]]:
    """(η / V, log10 (k_f + k_b) / s⁻¹) of a digitised file, comments skipped."""
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line[:1] != "#"]
    return [(float(r["E_minus_E0_V"]), float(r["log10_k"])) for r in csv.DictReader(lines)]


def _residuals(path: Path) -> list[float]:
    """Rate law minus the digitised log10 k at each digitised η."""
    case = literature.cases()["chidsey1991_mhc"]
    return [
        literature.rate_law(case, literature.Target("x", {"eta_V": eta}, {"log10_kf_kb": 0.0}))
        - log_k
        for eta, log_k in _rows(path)
    ]


@pytest.mark.skipif(not CURVE.is_file(), reason="digitised Fig. 4A curve not present")
def test_rate_law_follows_the_printed_curve():
    """The printed λ = 0.85 eV curve, 28 rows: within 0.12 decade, twice the digitising
    error (0.06); measured 0.059."""
    res = _residuals(CURVE)
    assert len(res) == 28
    assert max(map(abs, res)) < 0.12


@pytest.mark.skipif(not POINTS.is_file(), reason="digitised Fig. 4A points not present")
def test_rate_law_follows_the_measured_points():
    """The measured points (cluster centroids of four samples), 20 rows: within 0.25 decade,
    their 0.13 scatter about the paper's fit plus twice the digitising error; measured
    0.126."""
    res = _residuals(POINTS)
    assert len(res) == 20
    assert max(map(abs, res)) < 0.25
