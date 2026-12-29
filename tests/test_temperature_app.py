"""Temperature in the app: the sidebar, the mixed form, sessions and text mode keep T.

Regressions: a session, a model file or a fit.yaml loaded through Session → Load restores
T; a session at 25 °C carries no T key; text mode keeps T across model kinds and writes it
only away from 25 °C.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import yaml
from test_app import capture_downloads
from test_session import SAVE, _app, _load

from echemlab import mixed
from echemlab.config import FitConfig, mechanism_to_yaml, mixed_to_yaml, to_yaml
from echemlab.mechanism import TEMPLATES
from echemlab.mixed import MixedModel
from echemlab.params import Chemistry, Electrode, Waveform
from echemlab.surface import SurfaceModel

HOT = 330.0


def _sol_T(at) -> float:
    """The solution sidebar's temperature field."""
    return at.sidebar.number_input(key="sol_T").value


def _mixed_T(at) -> float:
    """The mixed form's temperature field (its key carries the form's version)."""
    return next(n for n in at.number_input if n.key.startswith("m_T")).value


# ------------------------------------------------------------------ text mode (no app)
def test_text_settings_write_T_only_away_from_25_C():
    """A text session at 25 °C reads and writes as before; a hot one keeps T_K."""
    from app_parts import text_mode as tm
    from app_parts.common import SOLUTION

    assert "T_K" not in tm._settings_of(TEMPLATES["EE"]())
    hot = replace(TEMPLATES["EE"](), T_K=HOT)
    assert tm._settings_of(hot)["T_K"] == HOT
    assert tm._base_of(SOLUTION, tm._settings_of(hot)).T_K == HOT


def test_text_surface_to_mixed_keeps_the_cell_temperature():
    """Adding dissolved species to a hot surface text keeps T on both sides."""
    from app_parts import text_mode as tm
    from app_parts.common import MIXED

    base = tm._base(MIXED, {"base": SurfaceModel(T_K=HOT, Ru_ohm=5.0)})
    assert isinstance(base, MixedModel)
    assert base.solution.T_K == HOT and base.surface.T_K == HOT and base.Ru_ohm == 5.0


# ------------------------------------------------------------------ app
@pytest.mark.slow
def test_a_solution_session_keeps_its_temperature(monkeypatch):
    """Saved at 330 K, a session reloads at 330 K; saved at 25 °C it has no sol_T."""
    downloads = capture_downloads(monkeypatch)
    at = _app()
    assert _sol_T(at) == 298.15
    assert "sol_T" not in yaml.safe_load(downloads[SAVE])["app"]["widgets"]
    at.sidebar.number_input(key="sol_T").set_value(HOT).run()
    text = downloads[SAVE]
    assert yaml.safe_load(text)["app"]["widgets"]["sol_T"] == HOT
    fresh = _load(_app(), "hot.yaml", text)
    assert _sol_T(fresh) == HOT
    # a 25 °C session loaded into a hot app goes back to 25 °C
    cold = _load(fresh, "cold.yaml", session_cold())
    assert _sol_T(cold) == 298.15


def session_cold() -> str:
    """A session saved by a fresh app (25 °C)."""
    from app_parts.common import SOLUTION
    from echemlab.config import session_to_yaml

    return session_to_yaml({"model_kind": SOLUTION, "widgets": {}}, {}, None)


@pytest.mark.slow
def test_model_files_and_fit_yaml_set_the_sidebar_temperature():
    """A hot mechanism file or solution fit.yaml loaded through Session → Load sets T."""
    spec = replace(TEMPLATES["ECE"](), T_K=HOT)
    at = _load(_app(), "ece.yaml", mechanism_to_yaml(spec))
    assert _sol_T(at) == HOT
    cfg = FitConfig(Chemistry(kinetics="butler_volmer", T_K=HOT), Electrode(),
                    Waveform(), fit=["ET1.E0"])  # fmt: skip
    at = _load(_app(), "fit.yaml", to_yaml(cfg))
    assert _sol_T(at) == HOT


@pytest.mark.slow
def test_a_mixed_session_keeps_its_temperature(monkeypatch):
    """A hot mixed model file fills the form's T; a session of it reloads at that T."""
    downloads = capture_downloads(monkeypatch)
    m = mixed.med_model(E0_1=0.2, Gamma0_mol_cm2=1e-10, Gamma_max_mol_cm2=2e-10)
    m = replace(m, solution=replace(m.solution, T_K=HOT), surface=replace(m.surface, T_K=HOT))
    at = _load(_app(), "mixed.yaml", mixed_to_yaml(m))
    assert _mixed_T(at) == HOT
    text = downloads[SAVE]
    assert yaml.safe_load(text)["app"]["mixed"]["form"]["T_K"] == HOT
    assert _mixed_T(_load(_app(), "s.yaml", text)) == HOT
