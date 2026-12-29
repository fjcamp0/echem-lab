"""Edge-effect estimate at a disc (echemlab.edge) against the papers' printed numbers."""

import math

import pytest
from _drafts import blank

from echemlab import edge
from echemlab.mechanism import TEMPLATES
from echemlab.params import Chemistry, Electrode, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel


@pytest.mark.parametrize("p, printed", [(17, 0.10), (33, 0.05), (55, 0.03), (150, 0.01)])
def test_aoki_edge_contribution_matches_page_223(p, printed):
    """Aoki et al. 1984 p. 223: edge contribution 10, 5, 3, 1 % at p = 17, 33, 55, 150."""
    assert edge.aoki_ratio(p) - 1 == pytest.approx(printed, abs=0.003)


@pytest.mark.parametrize(
    "tau, printed",
    [(0.01, 9.647), (0.04, 5.221), (0.09, 3.755), (0.25, 2.603), (0.64, 1.974),
     (1.21, 1.696), (2.25, 1.504), (4.00, 1.374), (6.76, 1.285)],
)  # fmt: skip
def test_shoup_szabo_eq8_matches_table_1(tau, printed):
    """Shoup & Szabo 1982 Table I, column eq. (8)."""
    assert edge.shoup_szabo_f(tau) == pytest.approx(printed, abs=1.5e-3)


def test_limits():
    """Short times / fast sweeps tend to the planar model; long times to their asymptotes."""
    assert edge.shoup_szabo_ratio(1e-8) == pytest.approx(1.0, abs=1e-3)  # Cottrell
    assert edge.aoki_ratio(1e5) == pytest.approx(1.0, abs=1e-4)  # Randles–Ševčík
    # Shoup–Szabo eq. (4), exact for τ > 1, against eq. (8): within its 0.6 %.
    for tau in (2.0, 10.0, 100.0):
        eq4 = 1 + 0.71835 * tau**-0.5 + 0.05626 * tau**-1.5
        assert edge.shoup_szabo_f(tau) == pytest.approx(eq4, rel=6e-3)
    # Aoki eq. (10) tends to the steady state 4nFc*Da (eq. 8) as p → 0.
    assert 0.351 * 1e-3 * edge.aoki_ratio(1e-3) == pytest.approx(1.0, abs=2e-3)
    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            edge.aoki_ratio(bad)
        with pytest.raises(ValueError):
            edge.shoup_szabo_f(bad)


def test_estimate_for_a_disc():
    """p from the run's inputs; excess grows as the disc shrinks or the sweep slows."""
    chem = Chemistry(D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5)
    wave = Waveform(scan_rate_V_s=0.1)
    est = edge.estimate(chem, Electrode.disc(1.5), wave)
    f = 96485.33212 / (8.314462618 * 298.15)
    p = math.sqrt(f * 0.0015**2 * 0.1 / 1e-9)
    assert est.parameter.endswith(f"{p:.3g}")
    assert est.excess == pytest.approx(edge.aoki_ratio(p) - 1)
    assert 0.015 < est.excess < 0.025 and not est.warn  # 3 mm disc at 0.1 V/s: ~2 %
    assert est.exact_model
    small = edge.estimate(chem, Electrode.disc(0.05), wave)
    assert small.warn and small.excess > est.excess
    slow = edge.estimate(chem, Electrode.disc(1.5), Waveform(scan_rate_V_s=0.001))
    assert slow.excess > est.excess
    ca = edge.estimate(chem, Electrode.disc(0.05), Waveform(technique="CA", duration_s=1.0))
    assert ca.source == edge.SHOUP_1982
    assert ca.excess == pytest.approx(edge.shoup_szabo_ratio(4 * 1e-9 * 1.0 / 0.05e-3**2) - 1)
    # Not the paper's case: still an estimate, flagged as such.
    assert not edge.estimate(Chemistry(kinetics="butler_volmer"), Electrode.disc(1.5),
                             wave).exact_model  # fmt: skip


def test_no_estimate_where_it_does_not_apply():
    """Area given, exact 1D geometries, surface layers and incomplete mechanisms: None."""
    chem, wave = Chemistry(), Waveform()
    assert edge.estimate(chem, Electrode(area_mm2=7.07), wave) is None
    assert edge.estimate(chem, Electrode(geometry="sphere", radius_um=5), wave) is None
    layer = SurfaceModel(couples=(SurfaceCouple(),))
    assert edge.estimate(layer, Electrode.disc(1.5), wave) is None
    # blank: NaN values until the user fills them
    template = blank(next(iter(TEMPLATES.values()))())
    assert edge.estimate(template, Electrode.disc(1.5), wave) is None


def test_edge_estimate_is_none_for_half_typed_inputs_and_nan_d():
    """Half-typed inputs give None, not a crash; NaN D is order-independent."""
    from dataclasses import replace

    chem, disc = Chemistry(), Electrode.disc(1.5)
    for wave in (Waveform(scan_rate_V_s=0.0), Waveform(scan_rate_V_s=math.nan),
                 Waveform(technique="CA", duration_s=0.0),
                 Waveform(technique="CA", duration_s=math.nan)):  # fmt: skip
        assert edge.estimate(chem, disc, wave) is None
    assert edge.estimate(replace(chem, n=0), disc, Waveform()) is None
    assert edge.estimate(chem, Electrode.disc(0.0), Waveform(technique="CA")) is None
    assert edge.estimate(chem, Electrode.disc(math.nan), Waveform()) is None
    spec = next(iter(TEMPLATES.values()))()
    filled = [replace(sp, D_cm2_s=1e-5, c_mM=1.0) for sp in spec.species]
    good = replace(spec, species=tuple(filled))
    for k in range(len(filled)):  # one NaN D, wherever it sits, means no estimate
        bad = list(filled)
        bad[k] = replace(bad[k], D_cm2_s=math.nan)
        assert edge.estimate(replace(spec, species=tuple(bad)), disc, Waveform()) is None
    if all(math.isfinite(t.n) for t in good.transfers):
        assert edge.estimate(good, disc, Waveform()) is not None
