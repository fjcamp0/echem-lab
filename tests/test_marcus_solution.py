"""Marcus–Hush–Chidsey kinetics for species in solution (the native core's transfers).

The Soft Potato engine used to read the rate through engine.MarcusHushChidsey; that class
moved with Soft Potato's path to tests/softpotato_live.py, and the three tests of it below
run only with the `crosscheck` extra (they skip without it): the rate itself is checked here
without it (test_log_rate_matches_the_chidsey_table) and in tests/test_surface.py (Weber's
integrals), the native CVs against the independent method of lines.

The rate is the one surface.py uses for a layer (Weber & Creager 1994, eqs. 1A-1B). The
checks here are independent of the code under test: the printed integrals by quad, an
independent method-of-lines solver whose surface rates come from those integrals, and two
closed-form limits (Butler–Volmer with α = ½ as λ → ∞; the reversible Randles–Ševčík peak
at large k0). No published solution-phase MHC result is reproduced here.
"""

import math

import numpy as np
import pytest
import yaml
from scipy import sparse
from scipy.integrate import quad, solve_ivp

from echemlab import config, engine, fit
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec, from_chemistry
from echemlab.params import Chemistry, Electrode, Waveform
from echemlab.surface import marcus_log_kred

FARADAY = 96485.33212
GAS_CONSTANT = 8.314462618
T = 298.15
F_RT = FARADAY / (GAS_CONSTANT * T)
KT_EV = 1 / F_RT  # kT/e in V
AREA_MM2 = 7.07
D_CM2_S = 1e-5
ELECTRODE = Electrode(area_mm2=AREA_MM2)


def _weber_rate(eta_V: float, lam_eV: float, oxidation: bool) -> float:
    """Eq. (1A) or (1B) of Weber & Creager 1994 as printed, ε - ε_F in eV, by quad.

    The same transcription as tests/test_surface.py, kept here so this file stands alone:
    exp[-(ε_F - ε + η ∓ λ)²/(4λkT)] times the Fermi factor of the electrode states.
    """
    sign = -1.0 if oxidation else 1.0

    def integrand(e):
        gauss = math.exp(-((-e + eta_V + sign * lam_eV) ** 2) / (4 * lam_eV * KT_EV))
        u = max(min(e / KT_EV, 700.0), -700.0)
        fermi = 1 / (1 + math.exp(-u)) if oxidation else 1 / (1 + math.exp(u))
        return gauss * fermi

    centre = eta_V + sign * lam_eV
    width = math.sqrt(4 * lam_eV * KT_EV) * 10
    return quad(integrand, centre - width - 2, centre + width + 2, points=[0.0], limit=400,
                epsabs=0, epsrel=1e-12)[0]  # fmt: skip


def _chem(**kw) -> Chemistry:
    """Reduction of 1 mM Ox, equal D, Marcus kinetics unless overridden."""
    base = dict(kinetics="marcus", k0_cm_s=1e-3, lambda_eV=0.3, D_ox_cm2_s=D_CM2_S,
                D_red_cm2_s=D_CM2_S)  # fmt: skip
    return Chemistry(**{**base, **kw})


# ------------------------------------------------------------------- rate constants
@pytest.mark.parametrize("lam", [0.3, 1.0, 5.0])
def test_rate_constants_match_the_weber_integrals(lam, softpotato_live):
    """ln(k_f/k0) is eq. (1B) normalised at E0'; k_b/k_f is the exact Nernst ratio."""
    kin = softpotato_live.MarcusHushChidsey(k0=2e-5, lambda_eV=lam, E0=0.1)
    ref0 = _weber_rate(0.0, lam, False)
    for E in np.linspace(-0.5, 0.7, 13):
        kf, kb = kin.rate_constants(E)
        expect = math.log(_weber_rate(E - 0.1, lam, False) / ref0)
        assert math.log(kf / 2e-5) == pytest.approx(expect, abs=1e-7)  # spline ~1e-8
        assert math.log(kb / kf) == pytest.approx(F_RT * (E - 0.1), abs=1e-10)
    assert kin.rate_constants(0.1) == pytest.approx((2e-5, 2e-5), rel=1e-12)


# Chidsey 1991 eq. 8 (corrected factor Cπ; Science 251 (1991) 919–922, erratum Science 252
# (1991) 631), normalised at E0': L = ln(k_red/k0) by mpmath at 30 digits, two independent
# forms of the integral, in dimensionless η̃ and λ̃ (λ = 0.85 and 0.5 eV at 298.15 K). Rows:
# η̃, L(0.85 eV), L(0.5 eV).
CHIDSEY_LAMBDAS = (33.0834838, 19.4608728)
CHIDSEY_L = [
    (-38.92174568, 9.930269169, 6.573279767),
    (-19.46087284, 7.232299505, 5.881528818),
    (-7.784349136, 3.488769129, 3.254815055),
    (-3.892174568, 1.845114616, 1.786084575),
    (3.892174568, -2.047059952, -2.106089993),
    (7.784349136, -4.295580007, -4.529534081),
    (19.46087284, -12.22857334, -13.57934402),
    (38.92174568, -28.99147651, -32.34846591),
]


def test_log_rate_matches_the_chidsey_table():
    """surface.marcus_log_kred, the rate the native core's transfers read, against the
    high-precision table of Chidsey 1991 eq. 8 (≤ 2e-8 in L, table rounding)."""
    eta = np.array([row[0] for row in CHIDSEY_L])
    for j, lam in enumerate(CHIDSEY_LAMBDAS):
        expect = np.array([row[1 + j] for row in CHIDSEY_L])
        assert np.allclose(marcus_log_kred(eta, lam), expect, rtol=0, atol=2e-8)


def test_rate_constants_take_arrays_and_widen_the_table(softpotato_live):
    """Arrays keep their shape; |η| beyond the first table (R_u can push E_eff) is exact."""
    kin = softpotato_live.MarcusHushChidsey(k0=1e-4, lambda_eV=0.8)
    E = np.array([[-3.0, -0.2], [0.2, 3.0]])
    kf, kb = kin.rate_constants(E)
    assert kf.shape == kb.shape == E.shape
    lam_kt = 0.8 * F_RT
    direct = 1e-4 * np.exp(marcus_log_kred(F_RT * E.ravel(), lam_kt))
    assert np.allclose(kf.ravel(), direct, rtol=1e-7)
    assert isinstance(kin.rate_constants(0.05)[0], float)


def test_large_lambda_rates_approach_butler_volmer(softpotato_live):
    """λ → ∞: ln k_f → -η/2 - η²/(4λ) (kT units), so λ = 100 eV is α = ½ to that term."""
    bv = softpotato_live.sp.ButlerVolmer(k0=1e-4, alpha=0.5)
    for lam in (20.0, 100.0):
        kin = softpotato_live.MarcusHushChidsey(k0=1e-4, lambda_eV=lam)
        for E in (-0.3, 0.2):
            gap = math.log(kin.rate_constants(E)[0] / bv.rate_constants(E)[0])
            lead = -((F_RT * E) ** 2) / (4 * lam * F_RT)
            assert gap == pytest.approx(lead, rel=10 / lam)


# ------------------------------------------------------------------------ voltammetry
def _reference_cv(wave: Waveform, k0_cm_s: float, lam: float, times: np.ndarray) -> np.ndarray:
    """Faradaic current (A) by an independent method of lines; Ox + e ⇌ Red, E0' = 0.

    Planar diffusion, equal D, c_O + c_R = c*; node 0 the surface with a half control
    volume; geometric grid (2e-8 m, ratio 1.04) out to 6√(DT). Surface rates from the
    printed integrals (quad on a 1 mV grid, ln k interpolated linearly: the interpolation
    error in ln k is below 1e-6 for λ ≥ 0.1 eV).
    """
    D, c, k0 = D_CM2_S * 1e-4, 1.0, k0_cm_s * 1e-2
    area = AREA_MM2 * 1e-6
    span = abs(wave.E_vertex - wave.E_start)
    t_leg = span / wave.scan_rate_V_s
    n_legs = 2 * wave.n_cycles
    total = n_legs * t_leg
    grid = np.arange(min(wave.E_start, wave.E_vertex) - 0.01,
                     max(wave.E_start, wave.E_vertex) + 0.011, 1e-3)  # fmt: skip
    ref0 = _weber_rate(0.0, lam, False)
    log_kred = np.log([_weber_rate(e, lam, False) / ref0 for e in grid])
    w = [2e-8]
    while sum(w) < 6 * np.sqrt(D * total):
        w.append(w[-1] * 1.04)
    x = np.concatenate([[0.0], np.cumsum(w)])
    h = np.diff(x)
    vol = np.concatenate([[h[0] / 2], (h[:-1] + h[1:]) / 2, [h[-1] / 2]])
    sign = np.sign(wave.E_vertex - wave.E_start)

    def applied(t):
        """Triangle potential, any number of cycles."""
        k = min(int(t // t_leg), n_legs - 1)
        tau = t - k * t_leg
        return wave.E_start + sign * wave.scan_rate_V_s * (tau if k % 2 == 0 else t_leg - tau)

    def rates(t):
        """(k_red, k_ox) in m/s at time t."""
        E = applied(t)
        kred = k0 * math.exp(np.interp(E, grid, log_kred))
        return kred, kred * math.exp(F_RT * E)

    def rate(t, c0):
        """Net reduction flux at the surface, mol m⁻² s⁻¹."""
        kred, kox = rates(t)
        return kred * c0 - kox * (c - c0)

    # The system is linear in c_O, so its Jacobian is exact and tridiagonal: diffusion
    # couplings, plus d(rate)/dc_O(0) = k_red + k_ox at the surface node.
    g = D / h
    diag = np.zeros(len(x))
    diag[:-1] -= g
    diag[1:] -= g
    base = sparse.diags([g / vol[1:], diag / vol, g / vol[:-1]], [-1, 0, 1], format="lil")
    base[-1, :] = 0.0  # the far node is held at the bulk value

    def jac(t, cO):
        kred, kox = rates(t)
        m = base.copy()
        m[0, 0] -= (kred + kox) / vol[0]
        return m.tocsr()

    def rhs(t, cO):
        flux = D * np.diff(cO) / h
        d = np.zeros_like(cO)
        d[:-1] += flux
        d[1:] -= flux
        d[0] -= rate(t, cO[0])
        d /= vol
        d[-1] = 0.0
        return d

    y0 = np.full(len(x), c)
    out = []
    for k in range(n_legs):
        a, b = k * t_leg, (k + 1) * t_leg
        sel = times[(times >= a) & (times <= b)] if k == 0 else times[(times > a) & (times <= b)]
        ask = np.union1d(sel, [b])  # the leg's end, so the next leg starts at the vertex
        sol = solve_ivp(rhs, (a, b), y0, method="Radau", t_eval=ask, rtol=1e-9, atol=1e-12,
                        max_step=(b - a) / 400, jac=jac)  # fmt: skip
        assert sol.success and sol.t[-1] == b
        keep = np.isin(ask, sel)
        out.append([-FARADAY * area * rate(t, cs) for t, cs in zip(ask[keep], sol.y[0][keep])])
        y0 = sol.y[:, -1]
    return np.concatenate(out)


@pytest.mark.slow
def test_marcus_cv_matches_an_independent_method_of_lines(numerics):
    """engine.run with Marcus kinetics agrees with the reference to 3e-4 of i_p (measured
    8e-5), while
    λ = 0.3 eV moves the curve away from Butler–Volmer α = ½ by far more than that.
    The reference is sampled, so is the run (average=False)."""
    wave = Waveform("CV", 0.4, -0.4, 1.0)
    times = np.linspace(0, 1.6, 321)
    ref = _reference_cv(wave, 1e-3, 0.3, times)
    sim = engine.run(_chem(), ELECTRODE, wave, t_eval=times, numerics=numerics, average=False)
    bv = engine.run(_chem(kinetics="butler_volmer"), ELECTRODE, wave, t_eval=times,
                    numerics=numerics)  # fmt: skip
    ip = np.max(np.abs(ref))
    assert np.max(np.abs(sim.current - ref)) <= 3e-4 * ip
    assert np.max(np.abs(bv.current - ref)) > 0.2 * ip  # measured 0.28


def test_large_lambda_cv_tends_to_butler_volmer(numerics):
    """The CV gap to Butler–Volmer α = ½ falls as 1/λ (the leading Marcus term)."""
    wave = Waveform("CV", 0.4, -0.4, 1.0)
    times = np.linspace(0, 1.6, 161)
    bv = engine.run(_chem(kinetics="butler_volmer"), ELECTRODE, wave, t_eval=times,
                    numerics=numerics).current  # fmt: skip
    gaps = []
    for lam in (5.0, 25.0):
        cur = engine.run(_chem(lambda_eV=lam), ELECTRODE, wave, t_eval=times,
                         numerics=numerics).current  # fmt: skip
        gaps.append(np.max(np.abs(cur - bv)) / np.max(np.abs(bv)))
    assert gaps[0] / gaps[1] == pytest.approx(5.0, rel=0.15)
    assert gaps[1] < 5e-3


def test_fast_marcus_couple_is_reversible(numerics):
    """k0 = 1 cm/s at 0.1 V/s: the Randles–Ševčík peak and a ~59 mV ΔE_p, whatever λ."""
    wave = Waveform("CV", 0.4, -0.4, 0.1)
    rev = engine.run(_chem(kinetics="nernst"), ELECTRODE, wave, numerics=numerics)
    for lam in (0.3, 2.0):
        res = engine.run(_chem(k0_cm_s=1.0, lambda_eV=lam), ELECTRODE, wave, numerics=numerics)
        ip = np.min(res.current)
        rs = 0.4463 * FARADAY * AREA_MM2 * 1e-6 * 1.0 * math.sqrt(F_RT * 0.1 * D_CM2_S * 1e-4)
        assert -ip == pytest.approx(rs, rel=0.01)
        assert np.max(np.abs(res.current - rev.current)) < 2e-3 * rs
        dEp = res.potential[np.argmax(res.current)] - res.potential[np.argmin(res.current)]
        assert 0.055 < dEp < 0.062


# ------------------------------------------------------------------ model and config
def test_validation_refuses_what_marcus_does_not_define():
    """n = 2, a reversible transfer, λ out of range or not a number are refused."""
    with pytest.raises(ValueError, match="n = 1"):
        _chem(n=2).validate()
    with pytest.raises(ValueError, match="lambda"):
        _chem(lambda_eV=500.0).validate()
    with pytest.raises(ValueError, match="k0"):
        _chem(k0_cm_s=0.0).validate()
    spec = MechanismSpec(
        "m",
        (SpeciesSpec("A", 1e-5, 1.0), SpeciesSpec("B", 1e-5, 0.0)),
        (ElectronTransfer("A", "B", 0.0, 1, None, lambda_eV=1.0),),
    )
    with pytest.raises(ValueError, match="finite k0"):
        spec.validate()
    for bad, msg in ((2, "n = 1"), ("1", "number"), (0.001, r"\[0.01")):
        n, lam = (bad, 1.0) if msg == "n = 1" else (1, bad)
        t = ElectronTransfer("A", "B", 0.0, n, 1e-3, lambda_eV=lam)
        with pytest.raises(ValueError, match=msg):
            MechanismSpec("m", spec.species, (t,)).validate()


def test_marcus_transfer_fits_lambda_instead_of_alpha():
    """param_keys offer ET1.lambda_eV, not ET1.alpha; get and with_value reach the field."""
    spec = from_chemistry(_chem())
    keys = spec.param_keys()
    assert "ET1.lambda_eV" in keys and "ET1.alpha" not in keys and "ET1.k0" in keys
    assert spec.get("ET1.lambda_eV") == 0.3
    assert spec.with_value("ET1.lambda_eV", 0.7).transfers[0].lambda_eV == 0.7
    assert "ET1.alpha" in from_chemistry(_chem(kinetics="butler_volmer")).param_keys()
    assert from_chemistry(_chem(kinetics="butler_volmer")).transfers[0].lambda_eV is None


def test_simple_fit_refuses_mismatched_kinetic_parameters():
    """alpha only with Butler–Volmer, lambda only with Marcus, k0 with either."""
    sweep = [object()]
    with pytest.raises(ValueError, match="alpha"):
        fit.fit_sweeps(sweep, _chem(), ELECTRODE, ["alpha"])
    with pytest.raises(ValueError, match="lambda"):
        fit.fit_sweeps(sweep, _chem(kinetics="butler_volmer"), ELECTRODE, ["lambda_eV"])
    with pytest.raises(ValueError, match="k0"):
        fit.fit_sweeps(sweep, _chem(kinetics="nernst"), ELECTRODE, ["k0_cm_s"])


def _cfg(model) -> config.FitConfig:
    """A minimal fit config around a model."""
    return config.FitConfig(chemistry=model, electrode=ELECTRODE,
                            waveform=Waveform("CV", 0.4, -0.4, 0.1), fit=["E0"])  # fmt: skip


def test_fit_yaml_writes_lambda_only_for_marcus():
    """Marcus round-trips its λ; Butler–Volmer files carry no lambda_eV key."""
    text = config.to_yaml(_cfg(_chem(lambda_eV=0.45)))
    assert "lambda_eV: 0.45" in text
    assert config.from_yaml(text).chemistry == _chem(lambda_eV=0.45)
    # the legacy `chemistry:` body writes λ for Marcus only; the network keeps a
    # Butler–Volmer form's λ as an unused value of `simple`, never as a rate parameter
    bv_text = config.to_yaml(_cfg(_chem(kinetics="butler_volmer")))
    bv_net = yaml.safe_load(bv_text)["network"]
    assert "ET1.lambda_eV" not in bv_net["values"] and "lambda_eV" in bv_net["simple"]
    assert "lambda_eV" not in config.legacy_to_yaml(_cfg(_chem(kinetics="butler_volmer")))
    spec = from_chemistry(_chem(lambda_eV=0.45))
    cfg = _cfg(spec)
    cfg.fit = ["ET1.E0"]
    assert config.from_yaml(config.to_yaml(cfg)).chemistry == spec
    bv = from_chemistry(_chem(kinetics="butler_volmer"))
    assert "lambda_eV" not in config.mechanism_to_yaml(bv)
    assert config.mechanism_from_yaml(config.mechanism_to_yaml(spec)) == spec


@pytest.mark.slow
def test_global_fit_recovers_k0_and_lambda():
    """Three scan rates of a simulated Marcus CV give back k0 and λ within 3 %."""
    true = _chem(k0_cm_s=1e-3, lambda_eV=0.4)
    sweeps = []
    for v in (0.1, 1.0, 10.0):
        wave = Waveform("CV", 0.4, -0.4, v)
        times = np.linspace(0, 1.6 / v, 241)
        res = engine.run(true, ELECTRODE, wave, t_eval=times)
        sweeps.append(fit.Sweep(f"{v} V/s", res.potential, res.current, wave, res.time))
    start = _chem(k0_cm_s=3e-3, lambda_eV=0.8)
    out = fit.fit_sweeps(sweeps, start, ELECTRODE, ["k0_cm_s", "lambda_eV"])
    assert out.values["k0_cm_s"] == pytest.approx(1e-3, rel=0.03)
    assert out.values["lambda_eV"] == pytest.approx(0.4, rel=0.03)
