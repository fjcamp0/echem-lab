"""Suggested fit start values from the peak diagnostics: no fit, only closed forms.

The global fit starts from the model's values (fit._start_vector). A start far from the
answer costs iterations or ends in a local minimum, and the measured peaks already say
where the answer is. This module turns the peak table of Diagnose (peaks.measure_waves
rows) into suggested starting values; the app shows them and applies only the rows the user
ticks. Never applied automatically, and starting values are not results.

Which rows count: the measured data (not the last fit's curves), the first
cycle, wave 1, overall status "ok", no baseline warning on either sweep and a clean pair.
A flagged row suggests nothing, and the reason is said.

Mappings, each only where it is direct:
- E⁰ (solution) / E⁰′ (surface) ← median E₁/₂ = (E_pa + E_pc)/2. A solution couple adds
  -(RT/2nF)·ln(D_Red/D_Ox) (E₁/₂ = E⁰′ + (RT/nF)·ln(D_R/D_O)^½:
  Matsuda and Ayabe, Z. Elektrochem. 59 (1955) 494–503, eq. 9; Nicholson and Shain,
  Anal. Chem. 36 (1964) 706–723, eq. 24).
  One proton-coupled transfer: each file's E⁰ at pH_ref = E₁/₂ + 59.16 mV·(m/n)·(pH -
  pH_ref), the inverse of MechanismSpec.at_pH. Against RHE the frame moves too:
  E⁰ = E₁/₂ - 59.16 mV·(1 - m/n)·(pH - pH_ref), for every transfer of a pH-dependent
  mechanism (also one without H⁺); m = n stays put vs RHE. Models with several transfers,
  protonation steps (square schemes) or a mixed model: nothing (which wave is which
  transfer is not established by the data).
- D (simple E couple, planar) ← Randles–Ševčík, reversible form, I_p = 0.4463·nFAC·
  (nFvD/RT)^½: least-squares slope of |I_p,fwd| against v^½ through the origin over at
  least two scan rates, only rows with n·ΔE_p ≤ 90 mV (at 298.15 K; scaled with T), where
  the reversible form holds. C is the bulk concentration of the species the forward sweep
  consumes. Applied to D_Ox and D_Red both (the fit's single D sets both). Never from the
  reverse I_p.
- k⁰ (simple E couple, Butler–Volmer, planar) ← ΔE_p through Nicholson's working curve
  (deltaep.estimate_solution): ψ per file, k⁰ = ψ·(πD_O·nFv/RT)^½/γ^α with the D that will
  apply. Geometric mean of the "ok" files; a lower bound only (ΔE_p near reversible)
  suggests nothing, and a mean below some file's bound conflicts and suggests nothing.
- k_s (one Butler–Volmer couple on a Langmuir layer) ← Laviron 1979 (deltaep.
  estimate_surface), geometric mean of the "ok" files.
- k_s (one Butler–Volmer couple on a finite film) ← per file, only where one limiting
  working curve holds at the start τ (Aoki 1983's limits for E_p within 3 mV): Laviron when
  w = nfvτ ≤ FILM_THIN_W, Nicholson when w ≥ FILM_THICK_W (20, not Aoki's 7.8: with finite
  k_s the thick limit needs a thicker film), there k_s = ψ·√π·√(nfv/τ) (Λ = κ/√w =
  ψ√π, κ = k_s·τ). Between 7.8 and 20 only a near-reversible ΔE_p (fast kinetics: a lower
  bound) is kept. Files in the crossover suggest nothing.
- Γ (one couple on a layer: Langmuir, Frumkin, dispersion; not a finite film) ← median
  |Q_fwd|/(nFA), only rows whose reverse charge balances the forward one within 10 %
  (complete conversion both ways).
- νGθ_T past 2 (one Butler–Volmer couple on a Frumkin layer, R_u = 0) ← ΔE_p through
  the closed forms of the phase transition: ΔE_p = W₀(g) + ΔE_s,a + ΔE_s,c, the
  slow-scan hysteresis plus both dynamic-fold delays (∝ (v/k_s)^⅔). With two or more scan
  rates g and k_s are fitted together (the k_s row then comes from it too); with one, k_s
  is the sidebar's. Only rows whose delays are at most 20 % of their ΔE_p count, where the
  asymptote holds; with none, the slowest file's ΔE_p read as W₀ alone
  gives an upper estimate. Applied as one change: β and λ each move by half of Δg, so
  λ − β, sθ_T and E_c stay (key G_KEY, expanded by `updates`).
- νGθ_T and k_s refined by simulation (`phase_refine`, on a button):
  the closed form overstates growing fold delays, so its k_s is 15–20 % high, outside
  the fit's ~3 % basin when the jumps are narrower than the data's grid. Each used row's
  ΔE_p is simulated with the layer alone (no diffusion, R_u = 0) on a fine grid, and the
  closed form is solved again for ΔE_p minus the bias simulation − closed form, until g and
  k_s stop moving (defect correction: a few simulations per row, seconds).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import brentq, least_squares

from . import deltaep, peaks
from . import reference as refel
from . import surface as surf
from .mechanism import MechanismSpec
from .mixed import MixedModel
from .params import Chemistry, Electrode, Waveform
from .surface import FARADAY, GAS_CONSTANT, SurfaceModel

# Randles–Ševčík, reversible planar diffusion: √π·χ at the peak, Nicholson and Shain 1964,
# Table I, p. 708 (Anal. Chem. 36 (1964) 706–723); 0.447 in Matsuda and Ayabe 1955, eq. 19.
RS_COEFF = 0.4463
PH_SLOPE_V = math.log(10) * GAS_CONSTANT * 298.15 / FARADAY  # 59.16 mV at 25 °C (at_pH's)
# n·ΔE_p up to which the reversible Randles–Ševčík form is used for D: the
# reversible 57–59 mV plus a margin for noise and slight slowness, at 298.15 K.
D_MAX_N_DEP_V = 0.090
D_MIN_RATES = 2  # a slope over the series, not one file
Q_BALANCE = 0.10  # |Q_rev/Q_fwd| within 1 ± this: the layer converted completely both ways
MM_TO_MOL_CM3 = 1e-6  # 1 mM = 1e-6 mol/cm³
MM2_TO_CM2 = 1e-2
# A finite film's ΔE_p maps to k_s only inside an asymptotic region: the thin layer (Laviron)
# for w ≤ 0.3 and the semi-infinite film (Nicholson) for w ≥ 7.8, where E_p is within 3 mV of
# each limit (Aoki 1983). Aoki's limits are for a reversible film: with finite k_s the
# reverse peak at w = 7.8 meets a partly drained film and k_s reads 13-41 % high, within 6 %
# only from w ≈ 20 (manual ch. 11 §11.6). So a kinetic reading needs w ≥ FILM_THICK_W;
# between FILM_THICK_W_FAST and FILM_THICK_W only a near-reversible ΔE_p (fast kinetics,
# where Aoki's 7.8 holds) is kept, as the lower bound it is.
FILM_THIN_W = 0.3
FILM_THICK_W_FAST = 7.8
FILM_THICK_W = 20.0
# νGθ_T from the split. G_KEY is not a model key: `updates` turns it into β and λ.
G_KEY = "S.g"
G_LABEL = "νGθ_T (β and λ, half each)"
# Largest share of a row's ΔE_p the two fold delays may take: beyond it the asymptote of
# phase_fold_delay_V errs by > 1 mV in the checks (a heuristic screen).
PHASE_DELAY_SHARE = 0.20
# Below this g the fold law is not uniform (|g - 2| ≫ (ε/Q_c)^(2/5) fails at usual rates):
# no closed-form start there.
PHASE_G_MIN = 2.5
ROOT_TOL_V = 1e-9  # a split within 1 nV of an end of [PHASE_G_MIN, G_PHASE_MAX] is that end
PHASE_RMS_MAX_V = 2e-3  # closed form against the rows used: above this rms, not a start
# The refinement by simulation. The jump is located to 1/PHASE_SIM_PPV V on the
# simulated curve, well under the data's own quantization (a jump narrower than its grid sits
# in one interval; 1 mV in the example); on the example 10000 and 20000 points/V converged to
# the same k_s within 0.3 %.
PHASE_SIM_PPV = 20000
PHASE_REFINE_ITER = 5  # the example settles in 2-3
PHASE_REFINE_KS_TOL = 0.005  # relative change of k_s at which the iteration stops
PHASE_REFINE_G_TOL = 1e-3  # change of g at which the iteration stops
PHASE_SIM_AREA_M2 = 1e-6  # any area: ΔE_p of a layer without R_u does not depend on it
REFINED_TAG = "refined by simulated ΔE_p"  # in a refined row's source


READ_HINT = "press *Read k⁰ / k_s from ΔE_p* (simulates the working curve)"


@dataclass
class Suggestion:
    """One row of the suggested-start table. value None: nothing suggested (source says why)."""

    parameter: str  # what the user reads, e.g. "E⁰′ (V)"
    key: str  # the fit name: simple names for Chemistry, model keys otherwise
    value: float | None
    source: str  # which diagnostic and which files, or why nothing is suggested
    warning: str = ""  # e.g. outside the search range (shown, never clipped)
    files: list[str] = field(default_factory=list)

    def record(self) -> dict:
        """What manifests and the session file keep of an applied row."""
        return {
            "parameter": self.parameter,
            "key": self.key,
            "value": self.value,
            "source": self.source,
            "files": list(self.files),
        }


def usable(row: dict) -> str | None:
    """None when a peak-table row may suggest a start value, else why not."""
    if row.get("source", "data") != "data":
        return "a fitted curve"
    if int(row.get("cycle") or 1) != 1:
        return "not the first cycle"
    if int(row.get("wave") or 1) != 1:
        return "not wave 1"
    if row.get("status") != "ok":
        return f"status: {row.get('status')}"
    for tag, name in (("f", "forward"), ("r", "reverse")):
        if row.get(f"{tag}_warning"):
            return f"suspect {name} baseline"
    if row.get("pairing", "paired") != "paired":
        return f"pairing: {row.get('pairing')}"
    return None


def split_rows(rows: list[dict] | None) -> tuple[list[dict], list[str]]:
    """(rows that count, one 'file: why' per measured first-cycle wave-1 row left out)."""
    good, left = [], []
    for r in rows or []:
        why = usable(r)
        if why is None:
            good.append(r)
        elif why not in ("a fitted curve", "not the first cycle", "not wave 1"):
            left.append(f"{r.get('file')}: {why}")
    return good, left


def _files(rows: list[dict]) -> list[str]:
    return [str(r.get("file")) for r in rows]


def _why_none(left: list[str]) -> str:
    return "no usable peak row" + (f" ({'; '.join(left)})" if left else "")


def e0_value(
    rows: list[dict],
    n: int,
    T_K: float = 298.15,
    D_ox: float | None = None,
    D_red: float | None = None,
    protons: int = 0,
    pH_ref: float = 0.0,
    rhe: bool = False,
) -> tuple[float | None, str]:
    """E⁰ (V) from the rows' E₁/₂: (value, how). See the module docstring.

    rhe: the model is pH-dependent and declared against RHE, whose frame moves +slope per pH
    (MechanismSpec.at_pH's RHE term), so the per-file slope is (m/n - 1), not m/n.
    """
    per_pH = protons / n - (1.0 if rhe else 0.0)  # in units of the slope
    slope = PH_SLOPE_V * T_K / 298.15  # ln10·RT/F at the model's T, as at_pH
    vals = []
    for r in rows:
        e = float(r.get("E_half_V", math.nan))
        if per_pH:
            pH = r.get("pH")
            if pH is None or not math.isfinite(float(pH)):
                continue  # this file has no pH: it cannot be referred to pH_ref
            e += slope * per_pH * (float(pH) - pH_ref)
        if math.isfinite(e):
            vals.append(e)
    if not vals:
        return None, "no finite E₁/₂" + (" with a pH" if per_pH else "")
    e0 = float(np.median(vals))
    how = f"median E₁/₂ of {len(vals)} file{'s' * (len(vals) > 1)}"
    if per_pH:
        how += f", each referred to pH_ref = {pH_ref:g} at {1e3 * slope:.2f} mV·" + (
            f"({protons}/{n} − 1) per pH, against RHE" if rhe else f"{protons}/{n} per pH"
        )
    elif rhe and protons:
        how += " (m = n: E₁/₂ stays put against RHE)"
    if D_ox and D_red and D_ox != D_red:
        e0 -= GAS_CONSTANT * T_K / (2 * n * FARADAY) * math.log(D_red / D_ox)
        how += ", − (RT/2nF)·ln(D_Red/D_Ox)"
    return e0, how


def d_value(
    rows: list[dict], n: int, area_cm2: float, c_ox_mM: float, c_red_mM: float, T_K: float = 298.15
) -> tuple[float | None, str, list[str]]:
    """D (cm²/s) by Randles–Ševčík over the series: (value, how, files used)."""
    gate = D_MAX_N_DEP_V * T_K / 298.15
    near = [
        r
        for r in rows
        if math.isfinite(float(r.get("dEp_V", math.nan)))
        and n * float(r["dEp_V"]) <= gate
        and math.isfinite(float(r.get("f_Ip_A", math.nan)))
        and float(r["f_Ip_A"]) != 0
    ]
    if not near:
        return (
            None,
            (
                f"no file with n·ΔE_p ≤ {1e3 * gate:.0f} mV: the kinetics are too slow "
                "for the reversible Randles–Ševčík form"
            ),
            [],
        )
    signs = {math.copysign(1.0, float(r["f_Ip_A"])) for r in near}
    if len(signs) > 1:
        return None, "forward peaks of both signs: not one forward process", []
    rates = {round(float(r["v_Vs"]), 9) for r in near}
    if len(rates) < D_MIN_RATES:
        return (
            None,
            (
                f"n·ΔE_p ≤ {1e3 * gate:.0f} mV at only one scan rate: a slope over "
                "the series needs two or more"
            ),
            [],
        )
    cathodic = signs.pop() < 0  # IUPAC: a cathodic forward peak reduces Ox
    c_mM = c_ox_mM if cathodic else c_red_mM
    species = "c_Ox" if cathodic else "c_Red"
    if not c_mM or c_mM <= 0:
        return None, f"{species} = 0: the forward sweep consumes a species with no bulk", []
    v = np.array([float(r["v_Vs"]) for r in near])
    ip = np.abs(np.array([float(r["f_Ip_A"]) for r in near]))
    slope = float((ip * np.sqrt(v)).sum() / v.sum())  # A/(V/s)^½, least squares through 0
    f = FARADAY / (GAS_CONSTANT * T_K)
    D = (slope / (RS_COEFF * n * FARADAY * area_cm2 * c_mM * MM_TO_MOL_CM3)) ** 2 / (n * f)
    how = (
        f"Randles–Ševčík (reversible) on forward I_p vs v^½ over {len(near)} files "
        f"(n·ΔE_p ≤ {1e3 * gate:.0f} mV), {species} = {c_mM:g} mM, A = "
        f"{area_cm2 * 100:.4g} mm²; sets D_Ox = D_Red"
    )
    return D, how, _files(near)


def gamma_value(rows: list[dict], n: int, area_cm2: float) -> tuple[float | None, str, list]:
    """Γ (mol/cm²) = median |Q_fwd|/(nFA) over rows whose charges balance."""
    ok = []
    for r in rows:
        qf, qr = float(r.get("f_Q_C", math.nan)), float(r.get("r_Q_C", math.nan))
        if (
            math.isfinite(qf)
            and math.isfinite(qr)
            and qf != 0
            and abs(abs(qr / qf) - 1.0) <= Q_BALANCE
        ):
            ok.append(r)
    if not ok:
        return (
            None,
            (
                f"no file whose reverse charge matches the forward one within "
                f"{100 * Q_BALANCE:.0f} %: conversion not shown complete"
            ),
            [],
        )
    q = float(np.median([abs(float(r["f_Q_C"])) for r in ok]))
    how = (
        f"median |Q_fwd| of {len(ok)} file{'s' * (len(ok) > 1)} / (nFA), A = "
        f"{area_cm2 * 100:.4g} mm², charges balanced within {100 * Q_BALANCE:.0f} %"
    )
    return q / (n * FARADAY * area_cm2), how, _files(ok)


def k0_from_psi(
    psi: float, v: float, n: int, alpha: float, D_ox: float, D_red: float, T_K: float = 298.15
) -> float:
    """Nicholson: k⁰ = ψ·(πD_O·nFv/RT)^½/γ^α, γ = (D_O/D_R)^½ (as deltaep.estimate_solution)."""
    a = n * FARADAY / (GAS_CONSTANT * T_K) * v
    return psi * math.sqrt(math.pi * D_ox * a) / math.sqrt(D_ox / D_red) ** alpha


def rate_estimates(model, rows: list[dict], windows: dict[str, tuple]) -> list[dict]:
    """Working-curve reading of each row's ΔE_p, for k⁰ (ψ) or k_s: one dict per row.

    windows: {file: (E_start, E_vertex, E_vertex2 or None)} in V, as the waveform table has
    them. Every window is referred to one E_1/2, the median of the rows' E₁/₂ (as the ΔE_p
    quick estimate does): files with one waveform then share one working curve (cached in
    deltaep), where a per-file reference simulated one curve per file (~80 s each under load,
    measured). Run on a button, not on every rerun.
    """
    halves = [float(r.get("E_half_V", math.nan)) for r in rows]
    halves = [x for x in halves if math.isfinite(x)]
    if not halves:
        return []
    e_half = float(np.median(halves))
    out = []
    for r in rows:
        w = windows.get(r.get("file"))
        dep, v = (float(r.get(k, math.nan)) for k in ("dEp_V", "v_Vs"))
        if w is None or not all(math.isfinite(x) for x in (dep, v)):
            continue
        e_s, e_v, e_v2 = w
        if isinstance(model, SurfaceModel) and model.tau_film_s is not None:
            out.append(_film_rate_estimate(model, r["file"], v, dep, e_s, e_v, e_v2, e_half))
        elif isinstance(model, SurfaceModel):
            c = model.couples[0]
            n, alpha = c.n, c.alpha
            t = deltaep.estimate_surface(
                [v],
                [dep],
                n=n,
                alpha=alpha,
                n_start=n * (e_s - e_half),
                n_vertex=n * (e_v - e_half),
                T_K=model.T_K,
                n_vertex2=None if e_v2 is None else n * (e_v2 - e_half),
            )
            row = t.iloc[0]
            out.append(
                {"file": r["file"], "v": v, "status": row["status"], "k_s": float(row["k_s (s⁻¹)"])}
            )
        else:
            n, alpha = model.n, model.alpha
            t = deltaep.estimate_solution(
                [v],
                [dep],
                T_K=float(getattr(model, "T_K", 298.15)),
                n=n,
                alpha=alpha,
                D_ox_cm2_s=model.D_ox_cm2_s,
                D_red_cm2_s=model.D_red_cm2_s,
                n_start=n * (e_s - e_half),
                n_vertex=n * (e_v - e_half),
                n_vertex2=None if e_v2 is None else n * (e_v2 - e_half),
            )
            row = t.iloc[0]
            out.append({"file": r["file"], "v": v, "status": row["status"], "psi": float(row["ψ"])})
    return out


def _film_rate_estimate(model, name, v, dep, e_s, e_v, e_v2, e_half) -> dict:
    """k_s of a film from one file's ΔE_p: Laviron (thin), Nicholson (thick) or nothing."""
    c = model.couples[0]
    n, alpha = c.n, c.alpha
    nfv = n * FARADAY / (GAS_CONSTANT * model.T_K) * v
    w = nfv * model.tau_film_s
    window = dict(n_start=n * (e_s - e_half), n_vertex=n * (e_v - e_half),
                  n_vertex2=None if e_v2 is None else n * (e_v2 - e_half))  # fmt: skip
    if w <= FILM_THIN_W:
        row = deltaep.estimate_surface([v], [dep], n=n, alpha=alpha, T_K=model.T_K, **window)
        row = row.iloc[0]
        return {"file": name, "v": v, "status": row["status"], "k_s": float(row["k_s (s⁻¹)"]),
                "film": f"w = {w:.3g}, Laviron"}  # fmt: skip
    if w >= FILM_THICK_W_FAST:
        # equal D in the film (D_ct for every state): γ = 1, any D gives the same ψ
        row = deltaep.estimate_solution(
            [v], [dep], n=n, alpha=alpha, D_ox_cm2_s=1.0, D_red_cm2_s=1.0, T_K=model.T_K, **window
        ).iloc[0]
        ks = float(row["ψ"]) * math.sqrt(math.pi * nfv / model.tau_film_s)
        if w >= FILM_THICK_W or row["status"] == "lower bound":
            return {"file": name, "v": v, "status": row["status"], "k_s": ks,
                    "film": f"w = {w:.3g}, Nicholson"}  # fmt: skip
        why = f"film crossover (w = {w:.3g}; a kinetic film needs w ≥ {FILM_THICK_W:g})"
        return {"file": name, "v": v, "status": why, "k_s": math.nan}
    return {"file": name, "v": v, "status": f"film crossover (w = {w:.3g})", "k_s": math.nan}


def _rate_value(est: list[dict], value_of) -> tuple[float | None, str, list[str]]:
    """Geometric mean of the 'ok' estimates; nothing from bounds only or a conflict."""
    ok = [(e["file"], value_of(e)) for e in est if e["status"] == "ok"]
    bounds = [(e["file"], value_of(e)) for e in est if e["status"] == "lower bound"]
    ok = [(f, x) for f, x in ok if math.isfinite(x) and x > 0]
    if not ok:
        if bounds:
            top = max(x for _, x in bounds)
            return (
                None,
                (
                    f"ΔE_p near reversible in every file: only a lower bound "
                    f"(> {top:.3g}); faster scans would tell"
                ),
                [],
            )
        other = sorted({e["status"] for e in est})
        return (
            None,
            "no file on the working curve" + (f" ({', '.join(other)})" if other else ""),
            [],
        )
    mean = float(np.exp(np.mean(np.log([x for _, x in ok]))))
    over = [f for f, x in bounds if x > mean]
    if over:
        return (
            None,
            (
                f"geometric mean {mean:.3g} lies below the lower bound of "
                f"{', '.join(over)}: estimates conflict"
            ),
            [],
        )
    how = f"geometric mean of {len(ok)} file{'s' * (len(ok) > 1)}"
    if bounds:
        how += f"; {len(bounds)} lower bound{'s' * (len(bounds) > 1)} below it"
    return mean, how, [f for f, _ in ok]


def phase_regime(model) -> str | None:
    """None when νGθ_T may be read from ΔE_p as a phase transition, else why not."""
    if not isinstance(model, SurfaceModel) or not model.has_interactions:
        return "not a Frumkin layer"
    c = model.couples[0]
    if len(model.couples) != 1 or model.square is not None or model.tau_film_s is not None:
        return "not a one-couple Frumkin layer"
    if c.reversible or c.marcus:
        return "the phase transition needs a Butler–Volmer couple with finite k_s"
    if model.Ru_ohm > 0:
        # the simulation runs behind R_u; the closed-form ΔE_p reading does not
        return "the ΔE_p estimate of νGθ_T past 2 is closed-form at R_u = 0 only"
    return None


def _with_g(model: SurfaceModel, g: float, ks: float | None = None) -> SurfaceModel:
    """The model with νGθ_T = g by moving β and λ by half of Δg each (λ - β kept)."""
    half = 0.5 * (g - model.g)
    out = replace(model, beta=model.beta + half, lam=model.lam + half)
    if ks is not None:
        out = replace(out, couples=(replace(model.couples[0], ks_s=ks),))
    return out


def _phase_split(model: SurfaceModel, g: float, ks: float, v: float) -> tuple[float, float]:
    """(closed-form ΔE_p, share of it taken by the two fold delays) at g, ks and v."""
    m = _with_g(model, g, ks)
    delays = surf.phase_fold_delay_V(m, v, True) + surf.phase_fold_delay_V(m, v, False)
    split = surf.phase_hysteresis_V(m) + delays
    return split, delays / split


def _g_for_split(model, split: float, ks: float, v: float) -> float | None:
    """g in (PHASE_G_MIN, G_PHASE_MAX] whose closed-form ΔE_p at ks, v is `split`; or None."""
    lo, hi = PHASE_G_MIN, surf.G_PHASE_MAX

    def gap(g):
        return _phase_split(model, g, ks, v)[0] - split

    return _root_in(gap, lo, hi)


def _root_in(gap, lo: float, hi: float) -> float | None:
    """Root of the increasing `gap` (V) on [lo, hi], endpoints included; None outside."""
    a, b = gap(lo), gap(hi)
    if abs(a) <= ROOT_TOL_V:  # a split exactly at an end of the range
        return lo
    if abs(b) <= ROOT_TOL_V:
        return hi
    if not a < 0 < b:
        return None
    return brentq(gap, lo, hi, xtol=1e-9)


def phase_value(model, rows: list[dict]) -> tuple[float | None, float | None, str, list[str]]:
    """(g, k_s or None, how, files): the phase-transition start from each row's ΔE_p.

    Rows with a finite ΔE_p and v count. Two or more distinct scan rates: g and ln k_s by
    least squares on the closed form (k_s returned); one: g by root finding at the sidebar
    k_s (None returned for k_s). Rows whose delays exceed PHASE_DELAY_SHARE of ΔE_p at the
    answer are dropped, or the fastest rate when the closed form does not fit, and the rest
    solved again; with none left, the slowest row's ΔE_p read as W₀(g) alone gives an
    upper estimate of g.
    """
    pts = []
    for r in rows:
        dep, v = (float(r.get(k, math.nan)) for k in ("dEp_V", "v_Vs"))
        if math.isfinite(dep) and math.isfinite(v) and dep > 0 and v > 0:
            pts.append((str(r.get("file")), v, dep))
    if not pts:
        return None, None, "no row with ΔE_p and v", []
    ks0 = model.couples[0].ks_s
    used = list(pts)
    while used:
        g, ks = _phase_solve(model, used, ks0)
        if g is not None:  # every row used must sit on the closed form
            res = [_phase_split(model, g, ks, v)[0] - dep for _, v, dep in used]
            if math.sqrt(float(np.mean(np.square(res)))) > PHASE_RMS_MAX_V:
                g = None
        if g is None:  # off the closed form: the fastest rate is the likeliest culprit
            fastest = max(p[1] for p in used)
            used = [p for p in used if p[1] < fastest]
            continue
        keep = [p for p in used if _phase_split(model, g, ks, p[1])[1] <= PHASE_DELAY_SHARE]
        if len(keep) < len(used):
            used = keep
            continue
        n_v = len({p[1] for p in used})
        how = (
            f"ΔE_p = W₀(g) + both fold delays (closed form) on {len(used)} file"
            f"{'s' * (len(used) > 1)}"
        )
        if n_v > 1:
            how += ", g and k_s fitted together"
        else:
            how += f", at the sidebar k_s = {ks0:.3g} s⁻¹"
        if len(used) < len(pts):
            how += (
                f"; {len(pts) - len(used)} faster file(s) left out (delays > 20 % of ΔE_p "
                "or off the closed form)"
            )
        return g, (ks if n_v > 1 else None), how, [p[0] for p in used]
    slow = min(pts, key=lambda p: p[1])
    g = _g_upper(model, slow[2])
    if g is not None:
        how = (
            f"upper estimate: the slowest file's ΔE_p read as the slow-scan hysteresis "
            f"W₀(g) alone (fold delays ignored; no file fits the closed form within "
            f"20 % delays at k_s = {ks0:.3g} s⁻¹)"
        )
        return g, None, how, [slow[0]]
    return (
        None,
        None,
        (
            f"no phase-transition start: ΔE_p does not match νGθ_T between {PHASE_G_MIN} and "
            f"{surf.G_PHASE_MAX:g} (near g = 2 or below it the closed form does not hold); "
            "fit from the sidebar value"
        ),
        [],
    )


def _frumkin_e0(model, row: Suggestion, rows: list[dict], phase) -> Suggestion:
    """E⁰′ of a Frumkin layer: E₁/₂ is about the centre E_c, not E⁰′.

    E_c = E⁰′ + ((μ - β) + (λ - γ))·RT/nF (the shift s·θ_T of Laviron and Roullier 1980, eq. 8,
    p. 66; J. Electroanal. Chem. 115 (1980) 65–74), unchanged by the νGθ_T row (it
    keeps λ - β). Past 2, with a closed-form phase reading, each jump also lags its own
    spinodal: E₁/₂ = E_c + (ΔE_s,a - ΔE_s,c)/2, the delays at the read g and k_s (the
    sidebar's k_s from one rate). Then E⁰′ is the median over the files the reading used
    of E₁/₂ - shift - skew, file by file: the files it left out are those
    whose delays the closed form does not describe. An upper estimate of g (W₀ alone)
    takes no skew: it says the closed form describes none of the delays.
    """
    c = model.couples[0]
    nf = c.n * FARADAY / (GAS_CONSTANT * model.T_K)
    shift = ((model.mu - model.beta) + (model.lam - model.gamma)) / nf
    how = row.source + "; minus the Frumkin centre shift ((μ - β) + (λ - γ))·RT/nF"
    if phase is None or phase[0] is None:
        return replace(row, value=row.value - shift, source=how)
    if phase[2].startswith("upper estimate"):
        how += " (no jump-delay skew: νGθ_T is an upper estimate, the delays are not described)"
        return replace(row, value=row.value - shift, source=how)
    ks = phase[1] if phase[1] is not None else c.ks_s
    m = _with_g(model, phase[0], ks)
    used = set(phase[3])
    vals, files = [], []
    for r in rows:
        v, e = (float(r.get(k, math.nan)) for k in ("v_Vs", "E_half_V"))
        if str(r.get("file")) in used and math.isfinite(v) and v > 0 and math.isfinite(e):
            skew = 0.5 * (
                surf.phase_fold_delay_V(m, v, True) - surf.phase_fold_delay_V(m, v, False)
            )
            vals.append(e - skew)
            files.append(str(r.get("file")))
    if not vals:  # cannot happen with a reading (its files have E₁/₂); kept for safety
        return replace(row, value=row.value - shift, source=how)
    how = (
        f"median of E₁/₂ - half the difference of the two jump delays over the "
        f"{len(vals)} file{'s' * (len(vals) > 1)} of the νGθ_T reading; minus the Frumkin "
        "centre shift ((μ - β) + (λ - γ))·RT/nF"
    )
    return replace(row, value=float(np.median(vals)) - shift, source=how, files=files)


def _g_upper(model, split: float) -> float | None:
    """g in (PHASE_G_MIN, G_PHASE_MAX) whose slow-scan hysteresis W₀ alone is `split`."""

    def gap(g):
        return surf.phase_hysteresis_V(_with_g(model, g)) - split

    return _root_in(gap, PHASE_G_MIN, surf.G_PHASE_MAX)


def _phase_solve(model, pts, ks0: float) -> tuple[float | None, float]:
    """(g, ks) from (file, v, ΔE_p) points: joint fit over several rates, else at ks0."""
    rates = {p[1] for p in pts}
    if len(rates) == 1:
        gs = [_g_for_split(model, dep, ks0, v) for _, v, dep in pts]
        gs = [g for g in gs if g is not None]
        return (float(np.median(gs)) if gs else None), ks0
    # start: g from the slowest ΔE_p read as W₀ alone (an upper estimate), ks0 from the sidebar
    lo, hi = surf.SURFACE_BOUNDS["ks"][1:]
    g0 = _g_upper(model, min(pts, key=lambda p: p[1])[2])
    g0 = 0.5 * (PHASE_G_MIN + surf.G_PHASE_MAX) if g0 is None else g0
    x0 = [g0, math.log(min(max(ks0, lo), hi))]

    def resid(x):
        return [(_phase_split(model, x[0], math.exp(x[1]), v)[0] - dep) * 1e3 for _, v, dep in pts]

    try:
        sol = least_squares(
            resid,
            x0,
            bounds=([PHASE_G_MIN, math.log(lo)], [surf.G_PHASE_MAX, math.log(hi)]),
            x_scale=[1.0, 1.0],
        )
    except ValueError:
        return None, ks0
    # a fit pinned at a bound is no point estimate (separations that shrink
    # with v drive k_s to its 1e6 bound); the rms check is in phase_value
    if not sol.success or np.any(sol.active_mask != 0):
        return None, ks0
    return float(sol.x[0]), float(math.exp(sol.x[1]))


def phase_key(model, phase) -> str:
    """What a refinement depends on: the closed-form reading and the layer's fixed shape.

    Rounded, so applying the suggested νGθ_T (β and λ moved by half each, float rounding in
    λ - β and in the reading) keeps the refinement; the sidebar k_s enters only when the
    reading used it (one scan rate).
    """
    c = model.couples[0]
    vals = (phase[0], phase[1] if phase[1] is not None else c.ks_s, c.alpha, model.T_K,
            model.lam - model.beta, model.gamma, model.mu)  # fmt: skip
    return repr((c.n, tuple(phase[3]), tuple(f"{x:.8g}" for x in vals)))


def default_measure(E: np.ndarray, i: np.ndarray, v: float) -> float:
    """ΔE_p as the peak table measures it with its default settings (one wave)."""
    return float(peaks.measure_waves(E, i, v, [peaks.BaselineSpec()])[0].get("dEp_V", math.nan))


def phase_sim_split(
    model, g: float, ks: float, e0: float, v: float, window: tuple, measure=default_measure
) -> float:
    """ΔE_p of the layer alone at g, ks (E⁰′ = e0), simulated over one file's window.

    Measured as the data's peaks were (`measure(E, i, v)`, the peak table's settings), on a
    grid of 1/PHASE_SIM_PPV V: the smoothing places a jump's peak on its precursor side,
    1.3 mV before the jump itself at 200 mV/s in the example, so the jump's own
    position would bias k_s.
    """
    m = _with_g(model, g, ks)
    m = replace(m, couples=(replace(m.couples[0], E0=e0),))
    e_s, e_v, e_v2 = window
    wave = Waveform("CV", E_start=e_s, E_vertex=e_v, scan_rate_V_s=v, E_vertex2=e_v2)
    r = surf.simulate(m, PHASE_SIM_AREA_M2, wave, points_per_volt=PHASE_SIM_PPV)
    return float(measure(r.potential, r.current, v))


def phase_refine(model, rows: list[dict] | None, windows: dict[str, tuple], measure=None) -> dict:
    """νGθ_T and k_s from the closed-form reading, corrected by simulated ΔE_p.

    Defect correction: at the current (g, k_s) each used row's ΔE_p is simulated
    (phase_sim_split) and the bias against the closed form is taken off the measured ΔE_p;
    the closed form is solved again on those targets (phase_value's own solver: g and k_s
    from several rates, g at the sidebar k_s from one), until both stop moving. Returns
    {"key", "g", "ks" (None from one rate), "how", "files", "rms_V"} or {"status": why not};
    rms_V is that of the returned values, and `how` says when the steps ran out unsettled.
    A window the engine refuses, or a solver failure, is a status too.
    windows: {file: (E_start, E_vertex, E_vertex2 or None)} in V (the waveform table);
    measure(E, i, v) → ΔE_p: the peak table's measurement (default_measure when None).
    """
    measure = measure or default_measure
    why = phase_regime(model)
    if why:
        return {"status": f"not refined: {why}"}
    good, left = split_rows(rows)
    if not good:
        return {"status": f"not refined: {_why_none(left)}"}
    phase = phase_value(model, good)
    g, ks_read, how, files = phase
    if g is None or how.startswith("upper estimate"):
        return {"status": "not refined: no closed-form reading to start from"}
    by_file = {str(r.get("file")): r for r in good}
    if any(f not in windows for f in files):
        return {"status": "not refined: a file without its waveform window"}
    pts = [(f, float(by_file[f]["v_Vs"]), float(by_file[f]["dEp_V"])) for f in files]
    c = model.couples[0]
    nf = c.n * FARADAY / (GAS_CONSTANT * model.T_K)
    halves = [float(by_file[f].get("E_half_V", math.nan)) for f in files]
    halves = [x for x in halves if math.isfinite(x)]
    # E⁰′ only places the jumps inside the window; the centre shift keeps them where measured
    e0 = (float(np.median(halves)) if halves else c.E0) - (
        (model.mu - model.beta) + (model.lam - model.gamma)
    ) / nf
    ks0 = c.ks_s
    ks = ks_read if ks_read is not None else ks0
    res, settled = None, False
    # one simulation more than corrections: the last one is at the returned (g, k_s), so
    # the rms reported is theirs
    for step in range(PHASE_REFINE_ITER + 1):
        try:
            sim = [phase_sim_split(model, g, ks, e0, v, windows[f], measure) for f, v, _ in pts]
        except (ValueError, RuntimeError) as exc:
            # the engine refuses the window (a scan starting inside the bistable window
            # on the product side) or its solver fails: a status, never a traceback
            return {"status": f"not refined: {exc}"}
        if not all(math.isfinite(x) for x in sim):
            return {"status": "not refined: no peak pair on a simulated curve"}
        res = [s - dep for s, (_, _, dep) in zip(sim, pts)]
        if settled or step == PHASE_REFINE_ITER:
            break
        bias = [s - _phase_split(model, g, ks, v)[0] for s, (_, v, _) in zip(sim, pts)]
        target = [(f, v, dep - b) for (f, v, dep), b in zip(pts, bias)]
        g_new, ks_new = _phase_solve(model, target, ks if ks_read is not None else ks0)
        if g_new is None:
            return {"status": "not refined: the corrected ΔE_p left the closed form's range"}
        settled = abs(g_new - g) < PHASE_REFINE_G_TOL and abs(math.log(ks_new / ks)) < (
            PHASE_REFINE_KS_TOL
        )
        g, ks = g_new, ks_new
    rms = math.sqrt(float(np.mean(np.square(res))))
    if rms > PHASE_RMS_MAX_V:
        return {"status": f"not refined: simulated ΔE_p {rms * 1e3:.2g} mV rms off the data"}
    how = (
        f"{how}; {REFINED_TAG} of the layer alone (no diffusion), "
        f"{rms * 1e3:.2g} mV rms from the data"
    )
    if not settled:
        how += f" (not settled after {PHASE_REFINE_ITER} steps)"
    return {
        "key": phase_key(model, phase),
        "g": g,
        "ks": ks if ks_read is not None else None,
        "how": how,
        "files": list(files),
        "rms_V": rms,
    }


def refinable(suggestions: list[Suggestion]) -> bool:
    """Whether the νGθ_T row is a closed-form reading that phase_refine can sharpen."""
    return any(
        s.key == G_KEY and s.value is not None and REFINED_TAG not in s.source
        and not s.source.startswith("upper estimate")
        for s in suggestions
    )  # fmt: skip


def single_transfer(model) -> tuple[int, int, float, bool] | str:
    """(n, protons, pH_ref, rhe) of a model's one transfer, or why E⁰ is not mapped.

    rhe: a pH-dependent mechanism declared against RHE; surface models without a
    square and the simple form carry no pH term, so never.
    """
    if isinstance(model, MixedModel):
        return "a mixed model: which wave is the layer's and which the solution's is yours"
    if isinstance(model, Chemistry):
        return model.n, 0, 0.0, False
    if isinstance(model, SurfaceModel):
        if model.square is not None:
            return "a square scheme: E₁/₂ against pH is not linear (it needs the pKas)"
        if len(model.couples) != 1:
            return "several couples: which wave is which couple is yours to decide"
        return model.couples[0].n, 0, 0.0, False
    if isinstance(model, MechanismSpec):
        if len(model.transfers) != 1:
            return "several transfers: which wave is which transfer is yours to decide"
        if any(c.kind == "protonation" for c in model.chemistry):
            return "protonation steps (a square scheme): E₁/₂ against pH is not linear"
        t = model.transfers[0]
        dep = model.pH_dependent
        rhe = dep and refel.is_rhe(model.reference)
        return t.n, (t.protons if dep else 0), float(model.pH_ref), rhe
    return "this model kind"


def suggest(
    model,
    electrode: Electrode,
    rows: list[dict] | None,
    estimates: list[dict] | None = None,
    d_applied: bool = True,
    refined: dict | None = None,
) -> list[Suggestion]:
    """The suggested-start rows for `model` from the peak table `rows`.

    estimates: rate_estimates' output for these rows, or None when not read yet (the k⁰ or
    k_s row then says so). d_applied: whether the D row will be applied, which changes the
    D_Ox/D_Red that E⁰'s correction and k⁰ use (use the D that will apply).
    refined: phase_refine's output; used when its key matches this reading.
    """
    good, left = split_rows(rows)
    out: list[Suggestion] = []
    surface = isinstance(model, SurfaceModel)
    simple = isinstance(model, Chemistry)
    one = single_transfer(model)
    e0_label = "E⁰′ (V)" if surface else "E⁰ (V)"
    e0_key = "E0" if simple else "ET1.E0"
    if isinstance(one, str):
        out.append(Suggestion(e0_label, e0_key, None, f"not mapped: {one}"))
        return out
    n, protons, pH_ref, rhe = one
    if not good:
        out.append(Suggestion(e0_label, e0_key, None, _why_none(left)))
        return out
    T_K = float(getattr(model, "T_K", 298.15))  # the model's temperature (spec.T_K)
    area_cm2 = electrode.area_mm2 * MM2_TO_CM2
    planar = electrode.geometry == "planar"

    D_new = None
    d_row = None
    if simple and model.mechanism == "E":
        if planar:
            D_new, how, files = d_value(good, n, area_cm2, model.c_ox_mM, model.c_red_mM, T_K)
            d_row = Suggestion("D (cm²/s)", "D_cm2_s", D_new, how, files=files)
        else:
            d_row = Suggestion(
                "D (cm²/s)",
                "D_cm2_s",
                None,
                "not mapped: Randles–Ševčík here is for a planar electrode",
            )
    D_ox, D_red = (getattr(model, "D_ox_cm2_s", None), getattr(model, "D_red_cm2_s", None))
    if isinstance(model, MechanismSpec):  # the transfer's own species
        t = model.transfers[0]
        D_of = {sp.name: sp.D_cm2_s for sp in model.species}
        D_ox, D_red = D_of.get(t.ox), D_of.get(t.red)
        if not all(d is not None and math.isfinite(d) and d > 0 for d in (D_ox, D_red)):
            D_ox = D_red = None
    if d_applied and D_new is not None:
        D_ox = D_red = D_new
    value, how = e0_value(good, n, T_K, D_ox, D_red, protons, pH_ref, rhe)
    if simple and model.mechanism != "E":
        how += f"; approximate with the {model.mechanism} chemistry"
    out.append(Suggestion(e0_label, e0_key, value, how, files=_files(good)))
    if d_row is not None:
        out.append(d_row)

    if simple and model.mechanism == "E" and model.kinetics == "butler_volmer":
        if not planar:
            out.append(
                Suggestion(
                    "k⁰ (cm/s)", "k0_cm_s", None, "not mapped: Nicholson's working curve is planar"
                )
            )
        elif estimates is None:
            out.append(Suggestion("k⁰ (cm/s)", "k0_cm_s", None, READ_HINT))
        else:
            k0, how, files = _rate_value(
                [e for e in estimates if "psi" in e],
                lambda e: (
                    k0_from_psi(e["psi"], e["v"], n, model.alpha, D_ox, D_red, T_K)
                    if math.isfinite(e["psi"])
                    else math.nan
                ),
            )
            if k0 is not None:
                which = "the suggested D" if d_applied and D_new is not None else "the sidebar D"
                how = f"Nicholson's working curve on ΔE_p, {how}, with {which}"
            out.append(Suggestion("k⁰ (cm/s)", "k0_cm_s", k0, how, files=files))

    if surface:
        layer_kind = model.tau_film_s is None
        why_not = phase_regime(model)
        phase = None if why_not else phase_value(model, good)
        if (phase is not None and phase[0] is not None and refined
                and refined.get("key") == phase_key(model, phase)):  # fmt: skip
            phase = (refined["g"], refined["ks"], refined["how"], refined["files"])
        if phase is not None:
            g, _, how, files = phase
            out.append(Suggestion(G_LABEL, G_KEY, g, how, files=files))
        elif model.has_interactions:  # a Frumkin layer the phase reading does not cover
            out.append(Suggestion(G_LABEL, G_KEY, None, f"not mapped: {why_not}"))
        if model.has_interactions and out[0].key == e0_key and out[0].value is not None:
            out[0] = _frumkin_e0(model, out[0], good, phase)
        if "ET1.ks" in model.param_keys():
            plain = (
                not model.has_interactions and model.sigma_E0_V == 0 and not model.couples[0].marcus
            )
            if phase is not None and phase[1] is not None:
                out.append(
                    Suggestion(
                        "k_s (s⁻¹)",
                        "ET1.ks",
                        phase[1],
                        f"with νGθ_T: {phase[2]}",
                        files=phase[3],
                    )
                )
            elif not plain:
                out.append(
                    Suggestion(
                        "k_s (s⁻¹)",
                        "ET1.ks",
                        None,
                        "not mapped: the working curves (Laviron, Nicholson) are for one "
                        "Butler–Volmer couple without interactions or dispersion",
                    )
                )
            elif estimates is None:
                out.append(Suggestion("k_s (s⁻¹)", "ET1.ks", None, READ_HINT))
            else:
                ks, how, files = _rate_value(
                    [e for e in estimates if "k_s" in e], lambda e: e["k_s"]
                )
                if ks is not None and layer_kind:
                    how = f"Laviron's working curve on ΔE_p, {how}"
                elif ks is not None:
                    how = (f"film: Laviron (w ≤ {FILM_THIN_W}) or Nicholson (w ≥ {FILM_THICK_W}) "
                           f"working curve on ΔE_p at the start τ, {how}")  # fmt: skip
                out.append(Suggestion("k_s (s⁻¹)", "ET1.ks", ks, how, files=files))
        if layer_kind:
            g, how, files = gamma_value(good, n, area_cm2)
            out.append(Suggestion("Γ (mol/cm²)", "S.Gamma", g, how, files=files))
        else:
            out.append(
                Suggestion(
                    "Γ (mol/cm²)",
                    "S.Gamma",
                    None,
                    "not mapped: a finite film's charge at speed is what diffusion reached, not Γ",
                )
            )
    return out


def resolve(
    model, electrode: Electrode, rows, estimates, ticked: set[str], refined: dict | None = None
) -> list[Suggestion]:
    """The rows to apply: those ticked with a value, computed with the D that will apply."""
    applied = suggest(
        model, electrode, rows, estimates, d_applied="D_cm2_s" in ticked, refined=refined
    )
    return [s for s in applied if s.key in ticked and s.value is not None]


def updates(model, key: str, value: float) -> dict[str, float]:
    """The model keys and values one suggested row writes (G_KEY: β and λ together)."""
    if key == G_KEY:
        m = _with_g(model, value)
        return {"S.beta": m.beta, "S.lambda": m.lam}
    return {key: value}


def current_value(model, key: str) -> float | None:
    """The model's current start value of a suggested key."""
    if key == G_KEY:
        return float(model.g) if isinstance(model, SurfaceModel) else None
    if isinstance(model, Chemistry):
        attr = {"E0": "E0", "D_cm2_s": "D_ox_cm2_s", "k0_cm_s": "k0_cm_s"}.get(key)
        # a key of another model kind (a session's, or one applied before a switch): none
        return None if attr is None else float(getattr(model, attr))
    try:
        return float(model.get(key))
    except (KeyError, ValueError, TypeError):
        return None
