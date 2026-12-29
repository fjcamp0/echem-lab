"""echem-lab 2.0: finite-film closed forms through the core's film blocks.

The existing closed-form film tests (Aoki 1983 exact and eq. 18, the thin and thick limits;
the kinetic film's thin-layer, Laviron and Nicholson limits; Andrieux–Savéant; the fast-face
and vanishing-R_u identities), re-run unchanged with every film routed (there is no other
route), so surface.simulate sends every eligible film to films.simulate (the existing tests
and tolerances). Tests that call an old integrator by name (`surface._kinetic_film`, ...)
are not imported: they test the old path (the vanishing-R_u identity has a core version in
test_film_blocks.py); the convolution test's `_sampled` helper is pointed at
films.simulate(average=False) here (since the vertex rule its sampled current at a leg end
is the electrode-side flux: test_film_blocks' test_sampled_current_at_a_leg_end), and every
test must run a film block (two imports once bypassed the core).
"""

import pytest
import test_surface
from test_film_kinetics import (  # noqa: F401
    test_andrieux_saveant_fig3_right,
    test_fast_boundary_behind_ru_is_todays_ohmic_film,
    test_fast_boundary_is_todays_nernstian_film,
    test_large_lambda_marcus_film_approaches_butler_volmer_half,
    test_thick_film_follows_nicholson_working_curve,
    test_thick_irreversible_film_follows_nicholson_shain,
    test_thin_film_is_the_kinetic_layer,
    test_thin_irreversible_film_follows_laviron_eqs_20_21,
    test_thin_irreversible_separation_slope,
    test_thin_marcus_film_is_the_marcus_layer,
)
from test_surface import (  # noqa: F401
    test_film_charge_is_conserved_over_a_full_cycle,
    test_film_limits,
    test_film_matches_exact_finite_diffusion,
    test_film_peak_current_matches_aoki_approximation,
    test_film_reversal_and_second_cycle_match_convolution,
)

from echemlab import films, surface


@pytest.fixture(autouse=True)
def _films_routed(monkeypatch):
    """Every test in this module runs its films on the core (the only route: the film
    routing switches are gone); test_surface's sampled-current helper runs films on
    the core; and the test must reach films.simulate."""
    calls = []  # films.simulate calls
    run = films.simulate

    def counted(*a, **k):
        """films.simulate, counted."""
        calls.append(1)
        return run(*a, **k)

    monkeypatch.setattr(films, "simulate", counted)
    old = test_surface._sampled

    def sampled(model, wave, times, cdl=0.0):
        """The sampled current of a film at R_u = 0 on the core (else the old helper)."""
        if model.tau_film_s is None or model.Ru_ohm > 0:
            return old(model, wave, times, cdl)
        res = films.simulate(model, test_surface.AREA, wave, t_eval=times, average=False)
        return res.current + cdl * surface._sweep_rate(wave, times)

    monkeypatch.setattr(test_surface, "_sampled", sampled)
    yield
    assert calls, "the test never ran a film block"
