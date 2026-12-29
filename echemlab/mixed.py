"""
mixed.py — a surface-confined layer coupled to species in solution.

A MixedModel joins

- a solution mechanism (MechanismSpec: diffusing species, their electron transfers),
- a surface layer (SurfaceModel: a Langmuir chain S0 ⇌ S1 ⇌ ... with Laviron kinetics),
- Exchanges between surface states and dissolved species, with finite Langmuir rates

      dΓ_j/dt|ex = k_ads·c_i(0)·(Γ_max - ΣΓ) - k_des·Γ_j      (k_ads M⁻¹ s⁻¹, k_des s⁻¹),

  k_ads = 0 being pure release (the Med⁺ loss),
- Dissolutions of a solid surface state, limited by its solubility

      dΓ_j/dt|dis = -k_dis·(S₀ - c_i(0))·g(Γ_j)        (k_dis cm s⁻¹, S₀ mM),

  no growth when c(0) > S₀ unless reprecipitation is asked, g a C¹ gate that switches
  the law off over the last 1e-6 of the solid; S₀ = Ksp/c_X^ν for a salt with its
  counter-ion held fixed, or the plain solubility of a neutral solid (Med⁰ in water,
  S₀ ≈ 5 µM, from the ≈ 1 mg L⁻¹ of Zhao & Luong 1993),

behind one uncompensated resistance shared by every channel and the double layer. It runs
on the native solver (solution.py) through its BoundaryBlock (LawLayerBlock:
the core's layer block, layers.SurfaceLayerBlock, plus the exchange channels): the layer's
fractions are extra states at x = 0, the exchanges send their flux into node 0, and the
layer's current flows through the same E_eff = E - i·R_u as the solution's (u = i·R_u is
an ODE state solved with everything else at every step; Roullier & Laviron 1983, eq. 4;
Britz 2005 ch. 11 does the same with a per-step Newton). With R_u > 0 parallel channels
are not additive.

Coupling at x = 0 (Wopschall & Shain 1967, eq. 7, generalised; the boundary-state pattern
of Britz 2005, ch. 10, kept as finite-rate ODEs rather than an isotherm DAE):
-D_i ∂c_i/∂x = heterogeneous flux into i - Σ exchange uptake of i. Only electron transfers
carry current; an exchange moves no charge.

Phases of a couple, as configurations of this one model:
- Red(surf)/Ox(surf): the layer alone (no exchange) is Laviron's.
- Red(sol)/Ox(sol): the solution mechanism alone.
- Red(surf)/Ox(sol), oxidative dissolution (Med⁰(s) → Med⁺(aq) + e⁻): the surface couple
  S0/S1 plus an Exchange of S1 with the dissolved species. With fast exchange at fixed
  K = k_ads/k_des the adsorbed S1 is in Langmuir equilibrium with c(0), and the couple's
  rate becomes ks·Γ_max·[f_ox θ0 - f_red·K·c(0)·θ_free]: KISSA-1D's "adsorption with
  charge transfer" (k_Ads s⁻¹, β = K M⁻¹), which tests/test_mixed.py checks against
  KISSA-1D outputs.
- Red(sol)/Ox(surf): an Exchange of S0 with the dissolved reactant (deposition before
  oxidation), or of S1 with an insoluble product's dissolved precursor.
- Parallel couples (the same couple in solution and adsorbed): no exchange.

Surface laws: every law the core's layer block
runs alone runs here: Langmuir chains, Frumkin interactions at g = νGθ_T from 0 to
G_PHASE_MAX (the phase law past G_LIMIT), E0' dispersion, the 1e⁻/1H⁺ square (kinetic, or
reversible: one lumped couple whose exchanges on a protonated state are mapped onto its
pool with the protonated fraction φ_H) and Marcus–Hush–Chidsey couples; or a finite
film. The interaction exponents act on fractions of the layer's Γ_T, so an
exchange that changes the layer's amount changes the interaction with it: g_eff = g·Σx.
Refused: repulsive Frumkin (g < 0, not yet planned), and interactions where Γ can pass the
site capacity (Henry with reprecipitation: the Frumkin isotherm is a monolayer model). A
reversible surface couple (ks = inf) is Butler–Volmer at REVERSIBLE_KS_S. The layer starts
at its Nernst (Frumkin, square) split at E_start (as surface.py; the phase law by
surface._phase_start's rule), the solution at its bulk (as solution.py). Γ_max None means
Henry (no site blocking), allowed only for pure release (k_ads = 0), since the uptake term
needs the free sites.

Geometry: the solution diffuses on the electrode's
geometry (planar, sphere, hemisphere, cylinder: the core's radial grid), and the layer
or film is per unit electrode area A₀ (Electrode.area_m2) at x = 0, where the metric weight
is 1, as every core block. A film is planar at each point of the surface (d ≪ r₀, assumed:
only τ = d²/D_ct is known).

Finite film: a
surface with tau_film_s runs as FilmBlock, a film with a series conductance at the
electrode whose every state diffuses with one
D_ct, losing material only through its outer face (the solution's x = 0) by release
(k_des·Γ_T0·x_j(1)) or by dissolution at the state's fraction there,
k_dis·(S₀·x_j(1) - c(0)). No Γ_max, uptake, reprecipitation or Marcus on a film.
MixedResult.gamma is then the film's content per state; film_profiles and released give
the profiles and what each exchange took out. The film runs in deviation
form (DevFilmBlock: a total per cell and k deviations from a lagged Nernst split) where
`film_form` says so, as films' blocks do; FilmBlock (absolute amounts) stays for a Nernst
face behind R_u at C_dl 0 and a slow kinetic face.

Observed current (the rule of the surface layers): the
faradaic current returned, the layer's and the solution's, is the charge passed over each
output interval divided by its length (surface._interval_average's bins), from the charge
the native engine integrates with everything else (solution.simulate(charge=True): q_F of
every transfer and the block, q_B of the block alone). Behind R_u the faradaic part is
averaged at E_eff and the charging part (the reported total less i_F at the output time)
stays sampled, as surface._ohmic_layer does; without R_u, C_dl·dE/dt is sampled. Any
BoundaryBlock is averaged this way through its evaluate() current (and its Jacobian
dcur_*), with nothing block-specific here. `average=False` gives the sampled currents
(tests against sampled references).

Inputs:  MixedModel (lab units), Electrode (any geometry), Waveform, optional C_dl (F)
         and Numerics (rtol, mesh_refine; the engine is always the native one).
Outputs: MixedResult (s, V, A IUPAC, anodic > 0): total current, the layer's current,
         Γ_j(t), c_i(0, t), the dissolved profiles, E_eff behind R_u.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import sparse
from scipy.special import expit

from . import layers, rates, solution, surface
from .elements import CPELadderElement, cell_parts, cpe_ladder
from .mechanism import MechanismSpec
from .mechanism import bounds_for as mechanism_bounds
from .params import Electrode, Numerics, Waveform
from .programme import Programme
from .surface import EXP_CAP, FARADAY, GAS_CONSTANT, MOL_CM2_TO_MOL_M2, SurfaceModel

M_PER_MOL_M3 = 1e-3  # c in M from mol/m³ (k_ads is per M)
# A "reversible" surface couple is Butler–Volmer at this ks: the upper end of
# surface.SURFACE_BOUNDS, "reversible at any usual v" (m = ks/(nfv) = 2.6e3 at 10 V/s).
REVERSIBLE_KS_S = 1e6
# Absolute tolerance on Γ_j, as a fraction of the layer's reference amount (Γ_max, or Γ_T).
GAMMA_ATOL = 1e-11
EXCHANGE_BOUNDS = {
    "k_ads": (True, 1e-3, 1e12),
    "k_des": (True, 1e-6, 1e9),
    "k_dis": (True, 1e-10, 1e2),  # cm/s; D/k_dis ≥ 1e-7 cm, so 1e2 is transport-limited
    "S0": (True, 1e-7, 1e3),  # mM
    "Ksp": (True, 1e-40, 1.0),  # M^(1+ν)
}
DISSOLUTION_KINDS = ("solubility", "ksp")
# The dissolution gate g(u) = 3u² - 2u³ on u = Γ_j/Γ_ε in [0, 1] (0 below, 1 above: C¹),
# Γ_ε this fraction of the layer's reference amount (Γ_max, or Γ_T), 1e5 × GAMMA_ATOL so the
# solver resolves it. It acts only on the last 1e-6 of a solid (a smoothstep
# rather than tanh, which never reaches 1 and kinks at 0).
DISSOLUTION_GATE = 1e-6
# The rtol of a mixed layer's rows, on the core's vector rtol, with or without R_u. An exchange
# changes the layer's total, so it runs in absolute form, whose error in the current is
# ~k_s·t_scale·rtol: at the core's 1e-8 a Langmuir layer on a 0.1 V/s CV was 4.4e-6 of i_p off at
# k_s 50 s⁻¹ and 4.6e-5 at 1e3 (accuracy target 1e-5 of i_p); at 1e-10, 5e-8 and 1.2e-6. As
# layers.FRUMKIN_LAYER_RTOL; the phase law keeps surface.PHASE_RTOL.
MIXED_LAYER_RTOL = 1e-10
# With an exchange or a dissolution, and one transition per site, the layer block's rate cap
# (layers.RATE_CAP_T/t_scale) rises to this factor times the fastest channel's rate
# (LawLayerBlock._channel_rate): a couple capped at k_cap feeds a channel at k_ch from its major
# state with a relative lag ~k_ch/k_cap, 1e-6 (k_des 1e7 s⁻¹ against a couple capped at 3.9e5 s⁻¹
# gave 93 % less current). No cap at all brings back a wide-window problem: ±2 V CVs at k_s 1e6
# s⁻¹ with a dissolution failed ('Required step size'), a hold 2 V past E⁰ at α 0.1 took 64k
# evaluations instead of 404. A chain or the square with a channel runs uncapped.
CHANNEL_CAP_FACTOR = 1e6
# the layer's Frumkin coefficients (surface keys), answered by LawLayerBlock.dparams
FRUMKIN_KEYS = ("S.beta", "S.gamma", "S.lambda", "S.mu")
# With uptake onto Γ_max > Γ_T a layer's amount can grow past the Γ_T its g was entered
# against, and its interaction with it (g_eff = g·Σx); the result then says so in
# metadata["g_eff"].
# False drops the note (the run is the same).
G_EFF_WARNING = True
# Σx samples of the phase grading envelope (LawLayerBlock.breakpoints): the frozen-coverage
# grading of every Σx in [0, Σx_max] with an exchange (Σx moves, so the grading must hold at every
# Σx). The centre E_c(Σx) moves linearly in Σx and the spinodals with it; each sample's graded
# shells (step ∝ distance) cover the gap to its neighbours.
ENVELOPE_SAMPLES = 33
# Repulsive Frumkin in a mixed model: the layer alone holds g < 0 on a separate path
# (surface._held_back) that a mixed model does not have (not yet planned).
REPULSIVE_REFUSAL = (
    "repulsive Frumkin interactions (νGθ_T = {g:.4g} < 0) in a mixed model: the layer "
    "alone runs them on a separate path, which mixed models do not have; not yet planned"
)
# The Frumkin isotherm is a monolayer lattice-gas model on a fixed site density
# (Laviron 1974, eqs. 1–2; Laviron & Roullier 1980, eq. 1, θ = Γ/Γ_m ≤ 1).
MONOLAYER_REFUSAL = (
    "Frumkin interactions with reprecipitation onto a Henry layer (no Gamma_max): Γ can "
    "grow past any site capacity, and the Frumkin isotherm is a monolayer model on a fixed "
    "site density (Laviron 1974); give the layer no interactions, or no reprecipitation"
)
# Laviron 1974's eqs. 1–2 put each
# species' own Frumkin factor, exp(−2a_O θ_O − 2a_OR θ_R) for O, in its adsorption
# equilibrium with the solution. The four coefficients β, γ, λ, μ of Laviron & Roullier
# 1980 eq. 3 fix only the O/R activity ratio (they mix a_O, a_R, a_OR with the transition
# complex's interactions, L&R p. 66), not each species' own factor, so the exchange rates
# stay Langmuir (factors 1) and an interacting layer with an exchange says so.
EXCHANGE_ACTIVITY_NOTE = (
    "the exchanges of this interacting layer are Langmuir (no Frumkin factor in the uptake "
    "and release rates): Laviron 1974 eqs. 1–2 would need each species' own interaction "
    "constants (a_O, a_R, a_OR), which the four coefficients β, γ, λ, μ (Laviron & "
    "Roullier 1980 eq. 3) do not determine; the redox equilibrium inside the layer is "
    "Frumkin's, the exchange equilibrium Langmuir's (an approximation)"
)
# A phase layer whose state is emptied at the start (it exchanges with a species absent
# from the bulk) does not start by the phase law's start rule (surface._phase_start).
PHASE_EMPTIED_START_NOTE = (
    "the phase layer starts with its exchanged state emptied (the species is absent from "
    "the bulk), all of it in the other state: out of equilibrium unless far from E0', and "
    "not by the phase law's start rule (which judges the start of a full layer)"
)

MIXED_CITATIONS = {
    "laviron1979": surface.SURFACE_CITATIONS["laviron1979"],
    "roullier_laviron1983": surface.SURFACE_CITATIONS["roullier_laviron1983"],
    "wopschall1967": "Wopschall, R. H.; Shain, I. Anal. Chem. 39 (1967) 1514-1527. "
    "https://doi.org/10.1021/ac50156a018",
    "britz2005": "Britz, D. Digital Simulation in Electrochemistry, 3rd ed., Springer, "
    "Berlin 2005 (Lecture Notes in Physics 666), chs. 6, 10, 11. "
    "https://doi.org/10.1007/b97996",
}
# Cited only by a model with a Dissolution (describe).
DISSOLUTION_CITATIONS = {
    "noyes_whitney1897": "Noyes, A. A.; Whitney, W. R. J. Am. Chem. Soc. 19 (1897) 930-934. "
    "https://doi.org/10.1021/ja02086a003",
    "carslaw_jaeger1959": "Carslaw, H. S.; Jaeger, J. C. Conduction of Heat in Solids, 2nd "
    "ed., Clarendon Press, Oxford 1959, ch. II (semi-infinite solid, radiation at x = 0).",
}
MIXED_ASSUMPTIONS = [
    "a Langmuir surface chain (Laviron 1979: Butler–Volmer, potential-independent α, no "
    "lateral interactions) and species in solution (semi-infinite diffusion on the "
    "electrode's geometry, native engine) on one electrode; Γ is per unit electrode area "
    "A₀ (planar as given, sphere 4πr₀², hemisphere 2πr₀², cylinder 2πr₀L)",
    "surface states exchange with dissolved species only through finite-rate Langmuir "
    "kinetics k_ads·c(0)·(Γ_max - ΣΓ) - k_des·Γ_j (Wopschall & Shain 1967, eq. 7, "
    "generalised); exchanges carry no charge; Γ_max None = no site blocking, pure release "
    "only",
    "the layer starts at its Nernst split at E_start, the solution at its bulk",
    "the area is held at its given (geometric) value: Γ and c both scale with it",
    "the faradaic current returned (the layer's and the solution's) is the average over "
    "each output interval, the charge passed across it divided by its length, as a "
    "charge- or current-integrating potentiostat reports it (surface layers alike); "
    "it differs from the value at the output time by O(Δt²) inside a sweep and O(Δt) at "
    "the ends and vertices, and the first interval carries any start-up transient; the "
    "double-layer charging current is its value at the output time; a single output time "
    "gets the instantaneous current",
]
# MIXED_ASSUMPTIONS[0] for a layer that is not a Langmuir Butler–Volmer chain: its
# law's own lines follow (surface.SURFACE_ASSUMPTIONS, as the layer alone states them).
MIXED_LAW_ASSUMPTION = (
    "a surface layer on the core's layer law (lines below; Γ_T its initial amount, the "
    "interaction coefficients acting on fractions of it) and species in solution "
    "(semi-infinite diffusion on the electrode's geometry, native engine) on one "
    "electrode; Γ is per unit electrode area A₀ (planar as given, sphere 4πr₀², hemisphere "
    "2πr₀², cylinder 2πr₀L)"
)
# MIXED_ASSUMPTIONS[2] for such a layer: it starts at its law's
# equilibrium, not at a Langmuir Nernst split.
MIXED_LAW_START = (
    "the layer starts at its law's equilibrium at E_start (Frumkin's interacting split, the "
    "square's at its pH, the phase law's start rule), a state exchanging with a species absent "
    "from the bulk emptied; a phase layer so emptied skips that rule and may start out of "
    "equilibrium (metadata phase_start); the solution at its bulk"
)
DISSOLUTION_ASSUMPTIONS = [
    "a solid state dissolves at k_dis·(S₀ - c(0)) (unit activity of the solid: the rate is "
    "set by the undersaturation at the electrode, not by Γ), gated off smoothly over the "
    "last 1e-6 of the layer's reference amount; a salt's S₀ = Ksp/c_X^ν with the counter-ion "
    "held fixed; the same Γ is the Langmuir couple's state (a phenomenological film model, "
    "not a solid-phase activity in the couple's rate); no nucleation, reprecipitation only "
    "onto solid already there, and only if asked",
]
# A finite film in place of the layer: replaces MIXED_ASSUMPTIONS[0].
FILM_ASSUMPTIONS = [
    "a finite film (Aoki 1983) of thickness d, τ = d²/D_ct, whose every state (and its "
    "vacancies) diffuses with one D_ct, so material lost through the outer face is "
    "refilled from inside; Nernstian or Butler–Volmer (k_s = k⁰/d) at the "
    "electrode (Andrieux & Savéant 1980), species in solution as semi-infinite diffusion "
    "on the electrode's geometry (native engine) starting at the film's outer face, with "
    "d ≪ √(D·t); on a curved electrode the film is planar at each point, d ≪ r₀ (assumed: "
    "only τ = d²/D_ct is known), and Γ is per unit electrode area A₀",
    "material leaves the film only through its outer face; a release acts on the "
    "face amount, k_des·Γ_T0·x_j(1) (k_des in s⁻¹, the layer's in the thin limit); "
    "no uptake, Γ_max or reprecipitation on a film",
    "the solution's own electron transfers run at x = 0 as on a bare electrode (the film "
    "porous or thin against the diffusion layer)",
]
FILM_DISSOLUTION_ASSUMPTIONS = [
    "a state of the film dissolves at k_dis·(S₀·x_j(1) - c(0)): its activity in the "
    "film, one miscible phase, is its fraction at the outer face (a separate pure "
    "solid has unit activity); no growth when c(0) > S₀·x_j(1); a salt's "
    "S₀ = Ksp/c_X^ν with the counter-ion held fixed",
]
FILM_CITATIONS = {
    "aoki1983": surface.SURFACE_CITATIONS["aoki1983"],
    "andrieux_saveant1980": surface.SURFACE_CITATIONS["andrieux_saveant1980"],
}
OHMIC_ASSUMPTIONS = [
    "uncompensated resistance R_u in series with every channel and the double layer: all "
    "driven by the same E_eff = E - i·R_u (Roullier & Laviron 1983, eq. 4, with i_F the "
    "sum of the layer's and the solution's currents); u = i·R_u is an ODE state",
    "potential-independent C_dl, one per sweep, charged through R_u; the current starts at "
    "zero at E_start (u = 0)",
]
NO_OHMIC_ASSUMPTIONS = [
    "no uncompensated resistance: parallel channels are independent and their currents add",
    "double-layer charging only as i_c = C_dl·dE/dt, potential-independent C_dl",
]


@dataclass(frozen=True)
class Exchange:
    """Surface state S_j (0-based) ⇌ dissolved species, finite Langmuir rates."""

    state: int
    species: str
    k_ads_M_s: float = 0.0  # M⁻¹ s⁻¹; 0 = pure release
    k_des_s: float = 1.0  # s⁻¹


@dataclass(frozen=True)
class Dissolution:
    """Solid surface state S_j (0-based) dissolving into a species, limited by solubility.

    r = k_dis·(S₀ - c(0))·g(Γ_j) leaves the surface for the species (mol m⁻² s⁻¹): a solid
    has unit activity, so the rate is set by the undersaturation at the electrode, not by
    Γ (Noyes–Whitney; Carslaw & Jaeger's radiation boundary condition). g gates it off
    smoothly once the solid is gone (DISSOLUTION_GATE). Without `reprecipitate` the drive
    is max(S₀ - c(0), 0); with it, c(0) > S₀ grows the solid back (onto solid already
    there: no nucleation). kind 'ksp': a salt M Xν with the counter-ion held at counter_mM
    (buffer anion in excess), Ksp - c·c_Xν = c_Xν·(S₀ - c) with S₀ = Ksp/c_Xν.
    """

    state: int
    species: str
    k_dis_cm_s: float
    S0_mM: float | None = None  # kind 'solubility'
    kind: str = "solubility"  # or "ksp"
    Ksp: float | None = None  # M^(1+ν), kind 'ksp'
    counter_mM: float | None = None  # the counter-ion X, kind 'ksp'
    nu: int = 1  # X per M in the salt
    reprecipitate: bool = False

    def saturation_mM(self) -> float:
        """S₀ in mM: given, or Ksp/c_Xν for a salt."""
        if self.kind == "ksp":
            # in logs: Ksp and c_X^ν can each under/overflow where their ratio does not
            ln_mM = math.log(1e3)  # mM per M, kept inside the logs
            log_s = math.log(self.Ksp) - self.nu * (math.log(self.counter_mM) - ln_mM) + ln_mM
            try:
                return math.exp(log_s)
            except OverflowError:
                return math.inf
        return float(self.S0_mM)


@dataclass(frozen=True)
class MixedModel:
    """Solution mechanism + surface layer + exchanges, one shared R_u."""

    solution: MechanismSpec
    surface: SurfaceModel
    exchanges: tuple[Exchange | Dissolution, ...] = ()
    Gamma_max_mol_cm2: float | None = None
    Ru_ohm: float = 0.0
    notes: dict = field(default_factory=dict, compare=False)

    def validate(self) -> None:
        """Raise ValueError for what this first step does not model."""
        spec = self.solution
        if all(s.c_mM == 0 for s in spec.species):
            # an empty bulk is fine here: the material can start on the electrode
            spec = replace(spec, species=(replace(spec.species[0], c_mM=1.0), *spec.species[1:]))
        spec.validate()
        if self.solution.pH_dependent:
            raise ValueError("pH-dependent solution mechanisms are not built into mixed models")
        if self.solution.chemistry and any(
            c.kind not in ("first_order", "reversible") for c in self.solution.chemistry
        ):
            raise ValueError("the native engine takes first-order and reversible steps only")
        if any(c.fast for c in self.solution.chemistry):
            # simulate() hands the solution spec to solution.py as given, without
            # lumping.reduce, while param_keys() already drops a fast step's rates: running
            # it would use k kinetically yet keep it out of the fit.
            raise ValueError(
                "fast (lumped) equilibria are not built into mixed models: unmark the step "
                "and give its rates"
            )
        lay = self.surface
        # the surface's own combinations (interactions × dispersion or a chain, g past
        # G_PHASE_MAX, a reversible couple past G_LIMIT, dispersion past g = 2, the square's)
        lay.validate()
        film = lay.tau_film_s is not None
        if film and any(c.marcus for c in lay.couples):
            # a film in a mixed model takes Butler–Volmer couples only: Marcus is refused
            raise ValueError("a finite film in a mixed model takes Butler–Volmer couples")
        if lay.has_interactions and lay.g < 0:
            raise ValueError(REPULSIVE_REFUSAL.format(g=lay.g))
        if lay.tau_ratio != 1:
            # D(θ) in FilmBlock would also need the vacancies' mobility
            raise ValueError("a film in a mixed model takes one D_ct: tau_ratio must be 1")
        if lay.Ru_ohm != 0 or self.solution.Ru_ohm != 0:
            raise ValueError("give R_u once, as MixedModel.Ru_ohm (the cell's)")
        if abs(lay.T_K - self.solution.T_K) > 1e-9:  # one cell, one temperature
            raise ValueError(
                f"the layer ({lay.T_K:g} K) and the solution "
                f"({self.solution.T_K:g} K) must share one temperature"
            )
        if not (math.isfinite(self.Ru_ohm) and self.Ru_ohm >= 0):
            raise ValueError("Ru must be finite and ≥ 0 Ω")
        gm = self.Gamma_max_mol_cm2
        if film and gm is not None:
            # a mobile film defines no site capacity per cell (uptake is refused too)
            raise ValueError("a finite film in a mixed model takes no Gamma_max")
        if gm is not None and not (math.isfinite(gm) and gm > 0):
            raise ValueError("Gamma_max must be positive and finite (or None)")
        if gm is not None and lay.Gamma_mol_cm2 > gm * (1 + 1e-12):
            raise ValueError("the layer's Gamma exceeds Gamma_max")
        names = {s.name for s in self.solution.species}
        # a square's states are Red, Ox, HRed, HOx (layers.SQUARE_NAMES), reversible or not
        n_states = 4 if lay.square is not None else len(lay.couples) + 1
        solids = set()
        for j, x in enumerate(self.exchanges, 1):
            if not (isinstance(x.state, (int, np.integer)) and 0 <= x.state < n_states):
                raise ValueError(f"X{j}: state must be 0..{n_states - 1}")
            if x.species not in names:
                raise ValueError(f"X{j}: unknown species '{x.species}'")
            if isinstance(x, Dissolution):
                if x.state in solids:
                    raise ValueError(f"X{j}: S{x.state} already dissolves (one law per solid)")
                solids.add(x.state)
                _validate_dissolution(j, x)
                if film and x.reprecipitate:
                    raise ValueError(f"X{j}: reprecipitation onto a finite film is not "
                                     "modelled (no site capacity per cell)")  # fmt: skip
                if x.reprecipitate and gm is not None:
                    # growth ignores site capacity: ΣΓ could pass Γ_max and drive a Langmuir
                    # state negative
                    raise ValueError(f"X{j}: reprecipitation needs Gamma_max None (Henry)")
                continue
            for label, k in (("k_ads", x.k_ads_M_s), ("k_des", x.k_des_s)):
                if not (math.isfinite(k) and k >= 0):
                    raise ValueError(f"X{j}: {label} must be finite and ≥ 0 (no isotherm "
                                     "at equilibrium in this step)")  # fmt: skip
            if film and x.k_ads_M_s > 0:
                raise ValueError(f"X{j}: a finite film only releases (k_ads = 0): uptake "
                                 "into a film is not modelled")  # fmt: skip
            if x.k_ads_M_s > 0 and gm is None:
                raise ValueError(f"X{j}: uptake (k_ads > 0) needs Gamma_max")
        if lay.has_interactions:
            self._validate_interactions()

    def _validate_interactions(self) -> None:
        """Raise ValueError for an interacting layer whose amount can leave what its law
        defines: past any site capacity, or, by uptake onto Γ_max > Γ_T, to an
        interaction g·Γ_max/Γ_T past the surface's own limits (G_LIMIT for a
        reversible couple, G_PHASE_MAX with finite k_s)."""
        lay = self.surface
        if self.Gamma_max_mol_cm2 is None and any(
            isinstance(x, Dissolution) and x.reprecipitate for x in self.exchanges
        ):
            raise ValueError(MONOLAYER_REFUSAL)
        g_hi = g_eff_max(self)
        if g_hi <= lay.g * (1 + 1e-12):
            return  # surface.validate judged the entered g
        rho = coverage_max(self)
        if lay.couples[0].reversible and g_hi > surface.G_LIMIT * (1 + 1e-12):
            raise ValueError(
                f"uptake onto Gamma_max = {rho:.4g}·Gamma takes νGθ_T to {g_hi:.4g} > "
                f"{surface.G_LIMIT} with a reversible couple: a phase transition needs "
                "finite kinetics (give k_s), or a smaller Gamma_max"
            )
        if g_hi > surface.G_PHASE_MAX * (1 + 1e-12):
            raise ValueError(
                f"uptake onto Gamma_max = {rho:.4g}·Gamma takes νGθ_T to {g_hi:.4g} > "
                f"{surface.G_PHASE_MAX}: beyond the accepted phase range"
            )

    # ------------------------------------------------------------- fit keys
    def param_keys(self) -> list[str]:
        """sol.<solution key>, ads.<surface key>, Xj.k_ads/k_des, S.Gamma_max, S.Ru_ohm."""
        sol = [k for k in self.solution.param_keys() if k != "S.Ru_ohm"]
        if any(s.c_mM > 0 for s in self.solution.species):
            sol.append("S.c_mM")
        keys = [f"sol.{k}" for k in sol]
        # every key of the surface's regime (interactions, dispersion, the square's,
        # Marcus λ), but its R_u (the cell's, S.Ru_ohm below) and a film's τ ratio (1 here)
        keys += [f"ads.{k}" for k in self.surface.param_keys()
                 if k not in ("S.Ru_ohm", "S.tau_ratio")]  # fmt: skip
        for j, x in enumerate(self.exchanges, 1):
            if isinstance(x, Dissolution):
                keys += [f"X{j}.k_dis", f"X{j}.{'Ksp' if x.kind == 'ksp' else 'S0'}"]
                continue
            if x.k_ads_M_s > 0:
                keys.append(f"X{j}.k_ads")
            keys.append(f"X{j}.k_des")
        if self.Gamma_max_mol_cm2 is not None:
            keys.append("S.Gamma_max")
        if self.Ru_ohm > 0:
            keys.append("S.Ru_ohm")
        return keys

    def _exchange(self, key: str) -> tuple[int, str]:
        head, _, attr = key.partition(".")
        j = int(head[1:]) - 1
        if not (head[1:].isdigit() and 0 <= j < len(self.exchanges)):
            raise KeyError(key)
        if isinstance(self.exchanges[j], Dissolution):
            names = {"k_dis": "k_dis_cm_s"}
            names.update({"Ksp": "Ksp"} if self.exchanges[j].kind == "ksp" else {"S0": "S0_mM"})
        else:
            names = {"k_ads": "k_ads_M_s", "k_des": "k_des_s"}
        if attr not in names:
            raise KeyError(key)
        return j, names[attr]

    def get(self, key: str) -> float:
        """Value of a key, lab units."""
        if key.startswith("sol."):
            return float(self.solution.get(key[4:]))
        if key.startswith("ads."):
            return float(self.surface.get(key[4:]))
        if key.startswith("X"):
            j, attr = self._exchange(key)
            return float(getattr(self.exchanges[j], attr))
        if key == "S.Gamma_max":
            return math.nan if self.Gamma_max_mol_cm2 is None else float(self.Gamma_max_mol_cm2)
        if key == "S.Ru_ohm":
            return float(self.Ru_ohm)
        raise KeyError(f"unknown mixed-model key {key!r}")

    def with_value(self, key: str, value: float) -> MixedModel:
        """Copy with one key set (lab units)."""
        value = float(value)
        if key.startswith("sol."):
            return replace(self, solution=self.solution.with_value(key[4:], value))
        if key.startswith("ads."):
            return replace(self, surface=self.surface.with_value(key[4:], value))
        if key.startswith("X"):
            j, attr = self._exchange(key)
            xs = list(self.exchanges)
            xs[j] = replace(xs[j], **{attr: value})
            return replace(self, exchanges=tuple(xs))
        if key == "S.Gamma_max":
            return replace(self, Gamma_max_mol_cm2=value)
        if key == "S.Ru_ohm":
            return replace(self, Ru_ohm=value)
        raise KeyError(f"unknown mixed-model key {key!r}")

    def bounds_for(self, key: str) -> tuple[bool, float, float]:
        """(log-scaled, lower, upper) from the solution, surface or exchange table."""
        if key.startswith("sol."):
            return mechanism_bounds(key[4:])
        if key.startswith("ads."):
            return surface.bounds_for(key[4:])
        if key.startswith("X"):
            self._exchange(key)  # a key of this exchange's law only
            return EXCHANGE_BOUNDS[key.partition(".")[2]]
        if key == "S.Gamma_max":
            return surface.SURFACE_BOUNDS["Gamma"]
        if key == "S.Ru_ohm":
            return surface.SURFACE_BOUNDS["Ru_ohm"]
        raise KeyError(f"unknown mixed-model key {key!r}")

    def analyte_mM(self) -> float:
        """Largest bulk concentration (fit.py checks it only for its own S.c_mM key)."""
        return max(s.c_mM for s in self.solution.species)

    def at_pH(self, pH: float | None) -> MixedModel:
        """Copy at another surface pH (a pH series): the square's (SurfaceModel.at_pH;
        unchanged without a square or pH); the solution side has no pH (validate)."""
        lay = self.surface.at_pH(pH)
        return self if lay is self.surface else replace(self, surface=lay)


def coverage_max(model: MixedModel) -> float:
    """Largest Σx (the layer's amount over its Γ_T) a site can reach: Γ_max/Γ_T with an
    uptake (never below 1), else 1 (a release or a dissolution only drains it; growth past
    any capacity, Henry with reprecipitation, is refused with interactions)."""
    gm = model.Gamma_max_mol_cm2
    uptake = any(isinstance(x, Exchange) and x.k_ads_M_s > 0 for x in model.exchanges)
    if not uptake or gm is None:
        return 1.0
    return max(1.0, gm / model.surface.Gamma_mol_cm2)


def g_eff_max(model: MixedModel) -> float:
    """The largest interaction the run can reach, g·Σx_max (the exponents act
    on fractions of Γ_T, so g_eff = g·Σx); g itself without uptake."""
    return model.surface.g * coverage_max(model)


def _validate_dissolution(j: int, x: Dissolution) -> None:
    """Raise ValueError for a dissolution law outside its domain."""
    if x.kind not in DISSOLUTION_KINDS:
        raise ValueError(f"X{j}: dissolution kind must be one of {DISSOLUTION_KINDS}")
    if not isinstance(x.reprecipitate, (bool, np.bool_)):  # "False" or NaN would be truthy
        raise ValueError(f"X{j}: reprecipitate must be true or false")
    for label, val in (("k_dis", x.k_dis_cm_s), ("S0", x.S0_mM), ("Ksp", x.Ksp),
                       ("counter_mM", x.counter_mM)):  # fmt: skip
        if isinstance(val, (bool, np.bool_)):  # YAML `true` is 1.0 to math
            raise ValueError(f"X{j}: {label} must be a number, not {val}")
    if not (math.isfinite(x.k_dis_cm_s) and x.k_dis_cm_s >= 0):
        raise ValueError(f"X{j}: k_dis must be finite and ≥ 0")
    if x.kind == "solubility":
        if x.S0_mM is None or not (math.isfinite(x.S0_mM) and x.S0_mM > 0):
            raise ValueError(f"X{j}: S0 (mM) must be positive and finite")
        if x.Ksp is not None or x.counter_mM is not None:
            raise ValueError(f"X{j}: Ksp and counter_mM belong to kind 'ksp'")
        return
    for label, val in (("Ksp", x.Ksp), ("counter_mM", x.counter_mM)):
        if val is None or not (math.isfinite(val) and val > 0):
            raise ValueError(f"X{j}: {label} must be positive and finite (kind 'ksp')")
    if isinstance(x.nu, (bool, np.bool_)) or not (
        isinstance(x.nu, (int, np.integer)) and x.nu >= 1
    ):
        raise ValueError(f"X{j}: nu must be an integer ≥ 1")
    if x.S0_mM is not None:
        raise ValueError(f"X{j}: kind 'ksp' derives S0 from Ksp; do not give S0_mM")
    s0 = x.saturation_mM()
    if not (math.isfinite(s0) and s0 > 0):
        raise ValueError(f"X{j}: S0 = Ksp/c_X^ν = {s0:.3g} mM is not positive and finite")


def _emptied_states(model: MixedModel, c_bulk, lump=None) -> set[int]:
    """The states `_emptied_start` empties: those exchanging (uptake or release) with a
    species absent from the bulk, less the dissolving solids; `lump` maps a state to the
    block's (a reversible square's lumped pool, LawLayerBlock._lump)."""
    names = [s.name for s in model.solution.species]
    at = (lambda j: j) if lump is None else (lambda j: lump(j)[0])
    solids = {at(x_.state) for x_ in model.exchanges if isinstance(x_, Dissolution)}
    return {at(x_.state) for x_ in model.exchanges if not isinstance(x_, Dissolution)
            and c_bulk[names.index(x_.species)] == 0} - solids  # fmt: skip


def _emptied_start(model: MixedModel, x: np.ndarray, c_bulk: np.ndarray, lump=None) -> np.ndarray:
    """The start split x (n_sites, n_states; each site's fractions) with every state that
    exchanges (uptake or release) with a species absent from the bulk emptied, its share
    given to the site's other states in their proportions: with k_des ≫ 1 it would be
    drained in ~1/k_des anyway, and KISSA's Med runs start with all Med⁰. A dissolving
    solid is not emptied (it is there to dissolve); a site with no state left, or whose
    kept states hold nothing, keeps its split (the layer block's own start, site by
    site). `lump`: as _emptied_states."""
    empty = _emptied_states(model, c_bulk, lump)
    x = np.array(x, float)
    keep = [j for j in range(x.shape[1]) if j not in empty]
    if not empty or not keep:
        return x
    left = x[:, keep].sum(axis=1)
    on = left > 0
    y = x[on]
    y[:, sorted(empty)] = 0.0
    x[on] = y / y.sum(axis=1, keepdims=True)
    return x


def _envelope_pieces(lay: SurfaceModel, sx_max: float, t0, t1, E0, slope):
    """(ta, tb, max_step) pieces of one leg for an interacting layer whose amount Σx moves
    in [0, sx_max]: at a frozen Σx
    the law is the layer's with every coefficient × Σx (the exponents act on x = Σx·χ), so
    g_eff = g·Σx and the centre E_c(Σx) = E0' + Σx·((μ − β) + (λ − γ))·RT/nF move with the
    same factor. Each of ENVELOPE_SAMPLES values of Σx (and Σx = 1, the start) is graded as
    the layer alone would be (surface._phase_step_pieces past G_LIMIT, else
    surface._step_pieces) and the smallest step limit wins at every point: sampled, not
    the end points only, since the spinodals' path in Σx can turn."""
    samples = np.union1d(np.linspace(0.0, sx_max, ENVELOPE_SAMPLES)[1:], [1.0])
    sets = []
    for sx in samples:
        m = replace(lay, beta=lay.beta * sx, gamma=lay.gamma * sx, lam=lay.lam * sx,
                    mu=lay.mu * sx)  # fmt: skip
        if m.g > surface.G_LIMIT * (1 + 1e-12):
            sets.append(surface._phase_step_pieces(m, t0, t1, E0, slope))
        else:
            sets.append(surface._step_pieces(m, t0, t1, E0, slope))
    # every piece boundary of every sample, slivers (< 1e-9 of the leg) dropped
    cuts = np.unique(np.concatenate([[p[0] for p in ps[1:]] for ps in sets] + [[]]))
    cuts = cuts[(cuts > t0) & (cuts < t1)]
    if cuts.size:
        keep = np.concatenate([[True], np.diff(cuts) > 1e-9 * (t1 - t0)])
        cuts = cuts[keep]
        cuts = cuts[(cuts - t0 > 1e-9 * (t1 - t0)) & (t1 - cuts > 1e-9 * (t1 - t0))]
    edges = np.concatenate([[t0], cuts, [t1]])
    mids = 0.5 * (edges[:-1] + edges[1:])
    step = np.full(mids.size, np.inf)
    for ps in sets:
        starts = np.array([p[0] for p in ps])
        lim = np.array([p[2] for p in ps])
        k = np.clip(np.searchsorted(starts, mids, side="right") - 1, 0, lim.size - 1)
        step = np.minimum(step, lim[k])
    return [(a, b, h) for a, b, h in zip(edges[:-1], edges[1:], step)]


def layer_owns_key(model: MixedModel, key: str) -> bool:
    """True when the run's LawLayerBlock.dparams answers this model key (fit._core_key):
    _sens_want's keys less what dparams or _law_dparams leaves unanswered, read off the
    model without building the block; for a film, FilmBlock._sens_want's. A
    kinetic square's law (K0, its protonations) owns none; a reversible square runs as one
    apparent couple. Kept exact so that the fit probes only where a column can come back
    (a probe that answers nothing still costs its two counted rounds)."""
    s = model.surface
    if s.tau_film_s is not None:
        return _film_owns_key(model, key)
    if s.square is not None and not s.reversible:
        return False
    if key == "S.Gamma_max":
        return model.Gamma_max_mol_cm2 is not None
    if key.startswith("X"):
        try:
            model._exchange(key)
        except (KeyError, ValueError):
            return False
        return True
    if not key.startswith("ads."):
        return False
    sub = key[4:]
    if sub == "S.Gamma":
        return True
    if sub in FRUMKIN_KEYS:
        return s.has_interactions
    head, _, attr = sub.partition(".")
    if not re.fullmatch(r"ET[1-9][0-9]{0,8}", head):
        return False
    j = int(head[2:])
    if j > len(s.couples):
        return False
    c = s.couples[j - 1]
    if attr in ("E0", "ks"):  # ks: the block runs a reversible couple at REVERSIBLE_KS_S
        return True
    return attr == "alpha" and not c.reversible and not c.marcus  # _law_dparams' rule


# A film behind R_u owns its keys too: in
# the absolute form at C_dl = 0 its columns miss whole-run differences by up to 2.2e-3 of
# their maximum at the default rtol (τ; ≤ 7.8e-5 at rtol 1e-10: partial error control),
# within the 3e-3 of the column maximum accepted for this class, against 2e-3 to 1.8e-2
# for the fit's own differences; the deviation form (C_dl > 0) measured ≤ 8e-5.
# layer_owns_key, which sees the model only, need not tell the two forms apart.
def _film_owns_key(model: MixedModel, key: str) -> bool:
    """layer_owns_key for a film (FilmBlock._sens_want, read off the model): E⁰, Γ, τ,
    k_s and α of a kinetic couple on a kinetic face, an exchange's own law (no k_ads);
    behind R_u as without it (the note above)."""
    s = model.surface
    if key in ("ads.S.Gamma", "ads.S.tau_film"):
        return True
    if key.startswith("X"):
        try:
            return model._exchange(key)[1] != "k_ads_M_s"
        except (KeyError, ValueError):
            return False
    if not key.startswith("ads."):
        return False
    head, _, attr = key[4:].partition(".")
    if not re.fullmatch(r"ET[1-9][0-9]{0,8}", head) or int(head[2:]) > len(s.couples):
        return False
    kinetic = not s.reversible and not s.couples[int(head[2:]) - 1].reversible
    return attr == "E0" or (attr in ("ks", "alpha") and kinetic)


class LawLayerBlock(layers.SurfaceLayerBlock):
    """solution.BoundaryBlock of a mixed model's layer: the core's layer block
    (layers.SurfaceLayerBlock on surface._LayerLaw: its rate law, stiffness cuts, grading
    and atol; its rate cap, raised to CHANNEL_CAP_FACTOR times the fastest channel; the
    rows at MIXED_LAYER_RTOL) plus the exchange and dissolution channels, site by site.

    States are the law's: fractions of the layer's Γ_T, site by site,
    x_{s,j} = Γ_{s,j}/(w_s·Γ_T) (one site, w 1, without dispersion). With an exchange a
    site's fractions do not sum to 1. Per site s and exchanged state j (ρ = Γ_max/Γ_T):

        dx_{s,j}/dt|ex  = k_ads·c_i(0)·(ρ − Σ_j x_{s,j})·A_s − k_des·x_{s,j}·D_s
        dx_{s,j}/dt|dis = −k_dis·(S₀ − c_i(0))·g(Γ_T·x_{s,j}/Γ_ε)/Γ_T

    so each E⁰′ class has the site capacity w_s·Γ_max and dissolves over its area share
    w_s; with one site it is the plain Langmuir law exactly (ρ·Γ_T = Γ_max).
    Henry (Γ_max None): free = 1 (release only, validate). A_s, D_s are the exchange's
    activity factors (`_exchange_activity`): 1 here (Langmuir uptake and release), the
    hook for Laviron's Frumkin factors (Laviron 1974 eqs. 1–2); an interacting layer keeps 1
    and flags the approximation. One flux channel per exchange, then per dissolution,
    summed over sites (the solution never sees the site count), into its species,
    weighted by the law's N_j (electrons removed from the fully reduced state).

    The Jacobian is the law's per-transition fill (`_fill`, first in the pattern) plus, per
    exchange and site, the site's row (∂/∂x of the site's states, for the free sites and
    the activity factors), one ∂/∂c(0) entry, and the channel's ∂flux/∂z row: O(m), no
    dense m×m matrix.
    """

    def __init__(self, model: MixedModel, area_m2: float, wave: Waveform | Programme):
        # the layer's rows take MIXED_LAYER_RTOL (rtol below), with or without R_u
        super().__init__(replace(model.surface, Ru_ohm=float(model.Ru_ohm)), area_m2, wave)
        self.m = model
        self._dcap_cache = {}  # _dcap's, per key: this model's cap
        law = self.law
        self.species = [s.name for s in model.solution.species]
        gm = model.Gamma_max_mol_cm2
        self.gmax = None if gm is None else gm * MOL_CM2_TO_MOL_M2
        self.rho = None if gm is None else self.gmax / self.gamma  # Γ_max/Γ_T
        self.g_ref = self.gmax or self.gamma
        self.g_eps = DISSOLUTION_GATE * self.g_ref
        ns, nst = law.n_sites, law.n_states
        self.ns, self.nst = ns, nst
        self._w = np.asarray(law.weights, float)
        self._base = np.arange(ns) * nst  # first state of each site
        one, zero = np.ones(ns), np.zeros((ns, nst))
        self._langmuir = (one, one, zero, zero)  # _exchange_activity's factors (read only)
        self._phi = self._square_fractions(model.surface)
        # (block state, species index, k_ads per mol/m³, k_des): a reversible square's
        # release from a protonated (or bare) form is k_des·φ of its pool (_lump); uptake
        # enters the pool with its full flux
        self.ex = []
        for x in model.exchanges:
            if not isinstance(x, Dissolution):
                st, phi = self._lump(x.state)
                self.ex.append((st, self.species.index(x.species), x.k_ads_M_s * M_PER_MOL_M3,
                                x.k_des_s * phi))  # fmt: skip
        # (block state, species index, k_dis m/s, S₀ mol/m³ (= mM), reprecipitate), and the
        # share φ of the block state's amount the solid is (1 but on a reversible square)
        self.dis, self._dis_phi = [], []
        for x in model.exchanges:
            if isinstance(x, Dissolution):
                st, phi = self._lump(x.state)
                self.dis.append((st, self.species.index(x.species), x.k_dis_cm_s * 1e-2,
                                 x.saturation_mM(), x.reprecipitate))  # fmt: skip
                self._dis_phi.append(phi)
        # an interacting layer with an exchange: its Σx moves, and its interaction with it
        # (g_eff = g·Σx), so `breakpoints` grades the envelope over Σx in [0, Σx_max]
        lay = model.surface
        self._sx_max = coverage_max(model)
        self._envelope = lay.has_interactions and bool(self.ex or self.dis)
        # uptake can carry a Frumkin layer past g = 2 (g·Σx_max): the phase law's atol
        self._phase_reach = lay.has_interactions and g_eff_max(model) > surface.G_LIMIT
        # a phase layer with a state emptied at the start skips the phase law's start rule
        c_bulk = np.array([s_.c_mM for s_ in model.solution.species], float)
        empty = _emptied_states(model, c_bulk, self._lump)
        self.d3_skipped = self.phase and bool(empty) and len(empty) < nst
        states = [s for s, *_ in self.ex] + [d[0] for d in self.dis]
        channels = [i for _, i, *_ in self.ex] + [d[1] for d in self.dis]
        if states:
            # The rate cap (layers.RATE_CAP_T) keeps k_ox/k_red, so it leaves the layer's own
            # equilibrium alone, but not the turnover against a faster channel. One transition
            # per site: the cap rises to CHANNEL_CAP_FACTOR times the fastest channel's rate
            # (never above EXP_CAP); the couple feeds the channel from the major state. More
            # (a chain, the square): no cap, as the layer alone. A flux through a rare
            # intermediate x_m is k_cap·x_m, which no finite factor keeps above the channel's
            # (1e6-fold less current at x_m 5e-13).
            if law.src.size == ns:
                k_cap = CHANNEL_CAP_FACTOR * self._channel_rate(model)
                ch_cap = np.clip(np.log(max(k_cap, 1e-300) / law.ks), 0.0, EXP_CAP)
            else:
                ch_cap = np.full(law.src.size, EXP_CAP)
            law.cap = np.maximum(law.cap, ch_cap)
            if self._small is not None:
                self._small = [(*row[:7], float(law.cap[k])) for k, row in enumerate(self._small)]
        site_cols = self._base[:, None] + np.arange(nst)[None, :]  # (ns, nst)
        zz_r, zz_c = [self.pattern.zz[0]], [self.pattern.zz[1]]
        zc, fz, fc = [[], []], [[], []], [[], []]
        for q, s in enumerate(states):
            rows = self._base + s
            if q < len(self.ex):  # the whole site's row: free sites, activity factors
                zz_r.append(np.repeat(rows, nst))
                zz_c.append(site_cols.ravel())
                fz[0].append(np.full(ns * nst, q))
                fz[1].append(site_cols.ravel())
            else:  # a dissolution reads its own state only
                zz_r.append(rows)
                zz_c.append(rows)
                fz[0].append(np.full(ns, q))
                fz[1].append(rows)
            zc[0].append(rows)
            zc[1].append(np.full(ns, q))
            fc[0].append([q])
            fc[1].append([q])

        def cat(p):
            """(rows, cols) of lists of arrays, concatenated."""
            return (np.concatenate(p[0]) if p[0] else np.zeros(0, int),
                    np.concatenate(p[1]) if p[1] else np.zeros(0, int))  # fmt: skip

        self.pattern = solution.BlockPattern.build(
            channels, np.asarray(law.N, float)[states], (np.concatenate(zz_r),
            np.concatenate(zz_c)), cat(zc), cat(fz), cat(fc),
        )  # fmt: skip

    @staticmethod
    def _square_fractions(lay: SurfaceModel):
        """((1 − φ_H, φ_H) of the reduced pool, (1 − φ_H, φ_H) of the oxidised pool) of a
        reversible square: bare and protonated fractions, φ_H = 1/(1 + 10^(pH − pKa)) at
        its pH, each from its own expit (1 − φ_H rounds a rare bare form to 0); None otherwise."""
        sq = lay.square
        if sq is None or not lay.reversible:
            return None
        return tuple((float(expit(-surface.LN10 * (pka - sq.pH))),
                      float(expit(surface.LN10 * (pka - sq.pH))))
                     for pka in (sq.pKa_red, sq.pKa_ox))  # fmt: skip

    def _lump(self, state: int) -> tuple[int, float]:
        """(block state, fraction of it) of a model state: itself and 1, but on a reversible
        square, collapsed to one couple (layers.SurfaceLayerBlock), whose pools are Red +
        HRed (0) and Ox + HOx (1): Red, HRed are 1 − φ_red, φ_red of pool 0 and Ox, HOx
        1 − φ_ox, φ_ox of pool 1 (protonation at equilibrium, Laviron 1980)."""
        if self._phi is None:
            return state, 1.0
        pool = state % 2  # SQUARE_NAMES: Red, Ox, HRed, HOx
        return pool, self._phi[pool][1 if state >= 2 else 0]

    # ------------------------------------------------------------- frozen interface
    def rtol(self) -> float | None:
        """MIXED_LAYER_RTOL on the layer's rows, with or without R_u; the
        phase law keeps the layer block's surface.PHASE_RTOL."""
        return super().rtol() if self.phase else MIXED_LAYER_RTOL

    def atol(self) -> np.ndarray:
        """The layer block's, and surface.PHASE_ATOL where uptake can carry a Frumkin
        layer past G_LIMIT (g·Σx_max) though its entered g is below it."""
        if self._phase_reach and not self.phase:
            return np.full(self.size, surface.PHASE_ATOL)
        return super().atol()

    def initial(self, E_start: float, c_bulk: np.ndarray) -> np.ndarray:
        """The layer block's start (Nernst, Frumkin, the square's, or the phase law's start rule),
        then a state exchanging with a species absent from the bulk emptied
        (_emptied_start, site by site). A phase layer with such a state (one couple: the
        other state takes everything) skips that rule, whose product-side refusal judges a full
        layer's start (metadata "phase_start")."""
        # judged on the bulk the run starts from (a solution equilibrium may fill a species
        # the model's c_mM leaves at 0); __init__'s value is its estimate
        empty = _emptied_states(self.m, c_bulk, self._lump)
        self.d3_skipped = self.phase and bool(empty) and len(empty) < self.nst
        if self.d3_skipped:
            x = np.array([0.0 if j in empty else 1.0 for j in range(self.nst)])
            return x / x.sum()
        x = super().initial(E_start, c_bulk).reshape(self.ns, self.nst)
        return _emptied_start(self.m, x, c_bulk, self._lump).ravel()

    def breakpoints(self, t0, t1, E0, slope) -> tuple[np.ndarray, np.ndarray]:
        """The layer block's (step pieces and stiffness cuts), but for an interacting
        layer with an exchange: the envelope of the frozen-coverage gradings
        (_envelope_pieces) in place of the full-coverage one."""
        if not self._envelope:
            return super().breakpoints(t0, t1, E0, slope)
        if slope == 0 or not t1 > t0:
            return np.zeros(0), np.array([np.inf])
        pieces = _envelope_pieces(self.model, self._sx_max, t0, t1, E0, slope)
        cuts = np.array([p[0] for p in pieces[1:]])
        steps = np.array([p[2] for p in pieces])
        extra = self._stiffness_cuts(t0, t1, E0, slope, cuts, steps)
        if extra.size == 0:
            return cuts, steps
        # as SurfaceLayerBlock.breakpoints: each merged piece keeps its base piece's limit
        edges = np.concatenate([[t0], cuts, [t1]])
        merged = np.union1d(cuts, extra)
        mids = 0.5 * (np.concatenate([[t0], merged]) + np.concatenate([merged, [t1]]))
        return merged, steps[np.searchsorted(edges, mids, side="right") - 1]

    def scales(self, area_m2: float, t_scale: float, D_min: float | None) -> tuple[float, float]:
        """(c, i): the layer dissolved over the diffusion length √(D_min·t/n_max), and the
        layer block's peak per electron, n_max·F·A·Γ·n_max/t; no c scale without species."""
        rate = self.n_max / t_scale  # s⁻¹: n_max·f·v on a sweep
        c = 0.0 if D_min is None else self.gamma / math.sqrt(D_min / rate)
        return c, self.n_max * FARADAY * area_m2 * self.gamma * rate

    def amounts(self, z: np.ndarray) -> np.ndarray:
        """Γ_j summed over sites (mol m⁻²), (n_states,) for z (m,) or (n, n_states) for
        z (n, m): MixedResult.gamma."""
        z = np.asarray(z, float)
        x = z.reshape(z.shape[:-1] + (self.ns, self.nst))
        return self.gamma * np.einsum("s,...sj->...j", self._w, x)

    def _channel_rate(self, model: MixedModel) -> float:
        """The fastest channel's rate per unit fraction (s⁻¹), for the rate cap: k_des; k_ads·c;
        k_dis·(S₀ + c)/Γ_ε (the gate's scale, where the loss per remaining amount peaks).
        c is an estimate of c_i(0) from above: the largest bulk concentration, or the
        layer's reference amount over the diffusion length √(D_i·τ), τ the shorter of
        t_scale and the fastest release's 1/k_des (what a release can put at the
        electrode)."""
        sp = model.solution.species
        bulk = max((s.c_mM for s in sp), default=0.0)  # mM = mol/m³
        tau = self.t_scale
        k_rel = max((kd for *_, kd in self.ex), default=0.0)
        if k_rel > 0:
            tau = min(tau, 1.0 / k_rel)

        def c_ref(i):
            """Estimate of c_i(0) from above, mol/m³."""
            return max(bulk, self.g_ref / math.sqrt(sp[i].D_cm2_s * 1e-4 * tau))

        rates_ = [max(kd, ka * c_ref(i)) for _, i, ka, kd in self.ex]
        rates_ += [kd * (csat + c_ref(i)) / self.g_eps for _, i, kd, csat, _ in self.dis]
        return max(rates_, default=0.0)

    def _exchange_activity(self, q: int, z: np.ndarray):
        """(A, D, dA/dx, dD/dx) of exchange q per site: the factors on its uptake and
        release terms, (ns,) and their gradients in the site's states (ns, nst). Langmuir:
        1 and 0. The hook for the Frumkin factors (Laviron 1974 eqs. 1–2 put them in
        each species' adsorption equilibrium)."""
        return self._langmuir

    def _dissolve(self, d: int, c: float, amount: float):
        """(r, ∂r/∂Γ, ∂r/∂c(0)) of dissolution d on one site's amount Γ_T·x (mol m⁻², per
        its area share): rates.dissolution, the solid at unit activity."""
        _, _, kd, csat, rep = self.dis[d]
        return rates.dissolution(kd, csat, c, amount, self.g_eps, rep)

    def evaluate(self, t, E, c0, z, out, jac: bool) -> None:
        """The law (`_fill`), then each exchange and dissolution per site: rates
        (fractions s⁻¹), fluxes (mol m⁻² s⁻¹ per channel), and with jac their entries
        after the law's (class docstring). Exchanges carry no charge: the current and its
        partials are the law's."""
        self._fill(E, z, out, jac)
        ns, nst, g, w = self.ns, self.nst, self.gamma, self._w
        n_ex = len(self.ex)
        xs = np.asarray(z, float).reshape(ns, nst)
        free = np.ones(ns) if self.rho is None else self.rho - xs.sum(axis=1)
        k = self._n_zz
        i_zc = i_fz = 0
        if jac:
            out.dflux_dE[:] = 0.0
            out.dcur_dc[:] = 0.0
        for q, (s, i, kads, kdes) in enumerate(self.ex):
            rows = self._base + s
            A, D, dA, dD = self._exchange_activity(q, z)
            c = float(c0[i])
            xr = xs[:, s]
            up = kads * c * free * A - kdes * xr * D  # fraction s⁻¹, into the surface
            out.dz[rows] += up
            out.flux[q] = -g * float(w @ up)
            if not jac:
                continue
            # ∂up/∂x_{s,j}: the free sites (−1 each with Γ_max), the factors, the release
            d = kads * c * (free[:, None] * dA) - kdes * xr[:, None] * dD
            if self.rho is not None:
                d -= kads * c * A[:, None]
            d[:, s] -= kdes * D
            out.zz[k : k + ns * nst] = d.ravel()
            k += ns * nst
            out.fz[i_fz : i_fz + ns * nst] = (-g * w[:, None] * d).ravel()
            i_fz += ns * nst
            d_c = kads * free * A
            out.zc[i_zc : i_zc + ns] = d_c
            i_zc += ns
            out.fc[q] = -g * float(w @ d_c)
        for d_, (s, i, *_) in enumerate(self.dis):
            q = n_ex + d_
            rows = self._base + s
            r, dr_dg, dr_dc = (np.empty(ns) for _ in range(3))
            phi = self._dis_phi[d_]  # the solid's share of its block state (1 but _lump)
            for site in range(ns):  # per site on its own amount, φ·Γ_T·x (its area share)
                amount = phi * g * xs[site, s]
                r[site], dr_dg[site], dr_dc[site] = self._dissolve(d_, float(c0[i]), amount)
            dr_dg *= phi  # ∂r/∂(Γ_T·x) through the solid's amount φ·Γ_T·x
            out.dz[rows] -= r / g
            out.flux[q] = float(w @ r)
            if not jac:
                continue
            out.zz[k : k + ns] = -dr_dg
            k += ns
            out.fz[i_fz : i_fz + ns] = g * w * dr_dg
            i_fz += ns
            out.zc[i_zc : i_zc + ns] = -dr_dc / g
            i_zc += ns
            out.fc[q] = float(w @ dr_dc)

    # ------------------------------------------------------------- sensitivities
    def _sens_want(self, keys) -> dict:
        """q → (kind, data) of the mixed model's keys this block may own (dparams): the
        layer's `ads.*` (the law's E⁰, α and Frumkin coefficients through _law_dparams,
        `ads.ET<j>.ks`, `ads.S.Gamma`), `X<j>.*` of its exchanges and `S.Gamma_max`."""
        want = {}
        n_c = len(self.model.couples)
        for q, key in enumerate(keys):
            if key.startswith("ads."):
                sub = key[4:]
                head, _, attr = sub.partition(".")
                if sub == "S.Gamma":
                    want[q] = ("Gamma", None)
                elif attr == "ks" and re.fullmatch(r"ET[1-9][0-9]{0,8}", head):
                    j = int(head[2:])
                    if j <= n_c and not self.model.couples[j - 1].reversible:
                        want[q] = ("ks", j)
                elif attr in ("E0", "alpha") or (
                    sub in FRUMKIN_KEYS and self.model.has_interactions
                ):
                    # a Frumkin key moved from 0 would change the pattern (the core drops
                    # it), so a Langmuir layer owns none
                    want[q] = ("law", sub)
            elif key == "S.Gamma_max" and self.gmax is not None:
                want[q] = ("gmax", None)
            elif key.startswith("X"):
                try:
                    want[q] = ("x", self.m._exchange(key))
                except (KeyError, ValueError):
                    continue
        return want

    def _dcap(self, key: str) -> np.ndarray:
        """∂(law.cap)/∂key per transition (0 where it does not move), by the block rebuilt
        at key ± δ (relative 1e-6), once per key: the cap reads ks and t_scale, and the
        channel cap CHANNEL_CAP_FACTOR·_channel_rate reads the exchanges' rates, Γ_T or
        Γ_max, D and the bulk (a max and two clips: piecewise smooth)."""
        cache = self._dcap_cache
        if key not in cache:
            value = self.m.get(key)
            h = 1e-6 * abs(value) if value else 1e-6
            wave = self._source[2]
            try:
                caps = [LawLayerBlock(self.m.with_value(key, v), self.area, wave).law.cap
                        for v in (value + h, value - h)]  # fmt: skip
                cache[key] = (caps[0] - caps[1]) / (2 * h)
            except (ValueError, ArithmeticError):  # the core's rebuild drops such a key
                cache[key] = np.zeros(self.law.src.size)
        return cache[key]

    def dparams(self, t, E, c0, z, out) -> bool:
        """∂dz/∂p, ∂flux/∂p and ∂i/∂p for the mixed model's layer keys (_sens_want; a
        subclass owns none: False). The law's E⁰, α and Frumkin coefficients are
        layers.SurfaceLayerBlock._law_dparams' (the cap does not read them). Every other
        key moves the rates R of the capped transitions through the cap, R·∂cap/∂p
        (_dcap), and ks its couple's R/ks below it; Γ_T scales the current (i/Γ_T), the
        free sites (ρ = Γ_max/Γ_T), a dissolving amount Γ_T·x (and its gate Γ_ε when
        Γ_max is None) and the channels' Γ_T·w·rate; Γ_max the free sites and the gate;
        an exchange's k_ads, k_des, k_dis and S₀ (or Ksp) its own terms
        (_exchange_dparams). ∂z₀/∂p and the electrons from `rebuild`."""
        if type(self) is not LawLayerBlock or self.law.K0 is not None:
            return False
        want = self._sens_want(out.keys)
        if not want:
            return False
        E = float(E)
        z = np.asarray(z, float)
        law, m = self.law, self._m
        owned = False
        law_q = {q: d for q, (kind, d) in want.items() if kind == "law"}
        if law_q:
            sub = solution.ParamTerms(tuple(law_q.values()), m, 0)
            got = set(self._law_dparams(E, z, sub))
            for r, q in enumerate(law_q):
                if r in got:
                    out.dz[q] = sub.dz[r]
                    out.flux[q] = 0.0
                    out.current[q] = sub.current[r]
                    owned = True
        others = {q: v for q, v in want.items() if v[0] != "law"}
        if not others:
            return owned
        R, over = (lambda r: (r[6], r[8]))(self._rate_terms(E, z))
        for q, (kind, data) in others.items():
            dR = np.zeros(R.size)
            if kind == "ks":
                sl = law.groups[data - 1][0]
                dR[sl] = R[sl] / law.ks[sl]
            dR += np.where(over, R * self._dcap(out.keys[q]), 0.0)
            dz = np.bincount(law.dst, dR, m) - np.bincount(law.src, dR, m)
            cur = self.fg * float(law.cw @ dR)
            flux = np.zeros(out.flux.shape[1])
            if kind == "Gamma":
                cur += self.fg * float(law.cw @ R) / self.model.Gamma_mol_cm2
            self._exchange_dparams(kind, data, c0, z, dz, flux)
            out.dz[q], out.flux[q], out.current[q] = dz, flux, cur
        return True

    def _exchange_dparams(self, kind: str, data, c0, z, dz, flux) -> None:
        """The exchanges' and dissolutions' explicit terms of one key, added to dz (m,) and
        flux (channels,) in place (dparams): uptake k_ads·c·(ρ − Σx)·A − k_des·x·D per
        site, release k_des (= k_des,s·φ), loss k·(S₀ − c)·g(Γ/Γ_ε) on the amount φ·Γ_T·x,
        r depending on Γ and Γ_ε through Γ/Γ_ε only (∂r/∂Γ_ε = −(Γ/Γ_ε)·∂r/∂Γ)."""
        ns, nst, g, w = self.ns, self.nst, self.gamma, self._w
        xs = z.reshape(ns, nst)
        free = np.ones(ns) if self.rho is None else self.rho - xs.sum(axis=1)
        to_m2 = MOL_CM2_TO_MOL_M2
        mine = None  # (list, index) of the exchange an X<j> key names
        if kind == "x":
            j, attr = data
            k_ex = sum(1 for x in self.m.exchanges[:j] if not isinstance(x, Dissolution))
            dis = isinstance(self.m.exchanges[j], Dissolution)
            # (list, index in it, attribute, the model's own exchange index j)
            mine = ("dis", j - k_ex, attr, j) if dis else ("ex", k_ex, attr, j)
        for q, (s, i, kads, kdes) in enumerate(self.ex):
            A, D, _, _ = self._exchange_activity(q, z)
            c, xr = float(c0[i]), xs[:, s]
            dup = np.zeros(ns)
            if mine is not None and mine[:2] == ("ex", q):
                if mine[2] == "k_ads_M_s":
                    dup = M_PER_MOL_M3 * c * free * A
                else:  # k_des_s: the release is k_des,s·φ (a square's pool share)
                    dup = -self._lump(self._ex_state(q))[1] * xr * D
            elif kind == "gmax":
                dup = kads * c * A * (to_m2 / g)
            elif kind == "Gamma":
                if self.rho is not None:
                    dup = kads * c * A * (-self.rho / self.model.Gamma_mol_cm2)
                up = kads * c * free * A - kdes * xr * D
                flux[q] -= to_m2 * float(w @ up)
            dz[self._base + s] += dup
            flux[q] -= g * float(w @ dup)
        n_ex = len(self.ex)
        for d_, (s, i, kd, csat, rep) in enumerate(self.dis):
            phi = self._dis_phi[d_]
            c = float(c0[i])
            dr = np.zeros(ns)
            r_all = np.zeros(ns)
            for site in range(ns):
                amount = phi * g * xs[site, s]
                r, dr_da, dr_dc = self._dissolve(d_, c, amount)
                r_all[site] = r
                dr_deps = -(amount / self.g_eps) * dr_da
                if mine is not None and mine[:2] == ("dis", d_):
                    if mine[2] == "k_dis_cm_s":  # kd = k_dis·1e-2 m/s
                        dr[site] = rates.dissolution(1e-2, csat, c, amount, self.g_eps, rep)[0]
                    elif mine[2] == "S0_mM":  # the drive S₀ − c: ∂/∂S₀ = −∂/∂c
                        dr[site] = -dr_dc
                    else:  # Ksp: S₀ = Ksp/c_X^ν
                        dr[site] = -dr_dc * csat / self.m.exchanges[mine[3]].Ksp
                elif kind == "gmax":
                    dr[site] = dr_deps * DISSOLUTION_GATE * to_m2
                elif kind == "Gamma":
                    dr[site] = dr_da * phi * xs[site, s] * to_m2
                    if self.gmax is None:  # the gate's Γ_ε = DISSOLUTION_GATE·Γ_T
                        dr[site] += dr_deps * DISSOLUTION_GATE * to_m2
            rows = self._base + s
            dz[rows] -= dr / g
            if kind == "Gamma":
                dz[rows] += r_all * to_m2 / g**2
            flux[n_ex + d_] += float(w @ dr)

    def _ex_state(self, q: int) -> int:
        """The model state of the block's exchange q (the q-th exchange that is not a
        dissolution)."""
        return [x.state for x in self.m.exchanges if not isinstance(x, Dissolution)][q]

    def rebuild(self) -> layers.BlockRebuild:
        """solution.simulate's `sens_block` for this block: the block on the
        mixed model with one key moved (layers.BlockRebuild)."""
        return layers.BlockRebuild(LawLayerBlock, self.m, self.area, self._source[2])


class FilmBlock(solution.BlockBase):
    """solution.BoundaryBlock for a finite film losing material through its outer face.

    States: y_ij = Γ_T0·x_ij (mol m⁻² per unit ξ), the amount of state j in cell i of the
    one film grid `films.film_grid(w)` (mirrored about ξ = ½, so graded toward the outer
    face too), field-major (all cells of S0,
    then S1, ...), then
    one counter R_e = ∫ r_e dt per exchange (mol m⁻², no feedback, atol ∞: it rides as the
    charge states do). Every state diffuses with one D_ct: dy_j/dt = A·y_j plus the
    electrode injection into cell 0 and the outer loss from the last cell.

    Electrode (ξ = 0): the series conductance, flux into the film G·y_0/τ per state, G =
    `_KineticFilm.coupling` for Butler–Volmer couples, the exact Nernst limit
    g0·(p·1ᵀ - I) for reversible ones. Outer face (ξ = 1, the solution's x = 0): each
    law is linear in the face value y_f, r_e = a_e·y_f - b_e (release a = k_des, b = 0;
    dissolution at the activity x_j(1): a = k_dis·S₀/Γ_T0, b = k_dis·c(0), off while its
    drive would be negative, no reprecipitation), and y_f is eliminated exactly from
    flux continuity (g_m/τ)·(y_m - y_f) = Σ r_e: y_f = (g_m·y_m + τ·Σb)/(g_m + τ·Σa).
    The current is the electrode-side flux F·Σ_j L_j·(G·y_0)_j/τ (rate form, `evaluate`);
    electrons(z) = Σ_j L_j·content_j, and one flux channel per exchange weighted by L_j of
    its state, so the sampled current F·Σ_j L_j·(d content_j/dt + r_out,j) follows from
    the core's rule.
    """

    _grid = None  # (h, xc) given by MixedFilmRebuild in place of film_grid's

    def __init__(self, model: MixedModel, area_m2: float, wave: Waveform):
        self.m = model
        lay = model.surface
        self.f = FARADAY / (GAS_CONSTANT * lay.T_K)
        self.k = len(lay.couples)
        self.n_st = self.k + 1
        self.species = [s.name for s in model.solution.species]
        self.gamma_T = lay.Gamma_mol_cm2 * MOL_CM2_TO_MOL_M2
        self.g_ref = self.gamma_T
        self.area = area_m2
        self.tau = tau = float(lay.tau_film_s)
        n_max = max(c.n for c in lay.couples)
        self.w_max = n_max * self.f * wave.scan_rate_V_s * tau
        # the one film grid: films.FilmLawBlock's, mirrored about ½. The absolute form misses
        # the 3e-6-of-i_p accuracy target (R_u = 0) on a thin fast film there (≤ 7.2e-5 of
        # i_p); simulate runs DevFilmBlock on that class (≤ 1e-6)
        from . import films  # lazily: films imports layers, which imports this module

        # MixedFilmRebuild freezes the grid (`_grid`): a moved τ would move it
        h, xc = films.film_grid(self.w_max) if self._grid is None else self._grid
        self._wave = wave  # as given: `rebuild`
        self.h, self.xc, self.cells = h, xc, len(h)
        self.g0 = 1.0 / xc[0]  # conductance electrode → first centre (1/ξ)
        self.g_out = 1.0 / (1.0 - xc[-1])  # last centre → outer face
        A = surface._film_noflux_operator(h, xc, tau)
        self.n_film = self.n_st * self.cells
        self.rows0 = np.arange(self.n_st) * self.cells
        self.rowsm = self.rows0 + self.cells - 1
        self.levels = surface._cumulative_n(lay)
        self.nf = np.array([c.n for c in lay.couples], float) * self.f
        self.e0s = np.array([c.E0 for c in lay.couples])
        self.nernst = lay.reversible
        self.kin = None
        if not self.nernst:
            # on this block's grid (as films.FilmLawBlock passes its own)
            self.kin = surface._KineticFilm(lay, wave, fields=self.n_st, grid=(h, xc))
        # (state, species index, a s⁻¹, k_dis m/s (0 for a release)) per exchange
        self.ex = []
        for x in model.exchanges:
            i = self.species.index(x.species)
            if isinstance(x, Dissolution):
                k = x.k_dis_cm_s * 1e-2
                self.ex.append((x.state, i, k * x.saturation_mM() / self.gamma_T, k))
            else:
                self.ex.append((x.state, i, x.k_des_s, 0.0))
        self.n_ex = len(self.ex)
        solids = [s for s, _, _, kd in self.ex if kd > 0]
        if len(solids) != len(set(solids)):
            # outer() settles the switch-off in two passes, exact only with one dissolution
            # per solid (MixedModel.validate refuses more)
            raise ValueError("two dissolutions of one state (one law per solid)")
        self.size = self.n_film + self.n_ex
        self.names = tuple(f"S{j}[{c}]" for j in range(self.n_st) for c in range(self.cells))
        self.names += tuple(f"R{e + 1}" for e in range(self.n_ex))
        diag_film = sparse.block_diag([A] * self.n_st, format="csr")
        self.A_all = sparse.block_diag(
            [diag_film, sparse.csr_matrix((self.n_ex, self.n_ex))], format="csr"
        )
        coo = self.A_all.tocoo()
        self._a_vals = coo.data
        rr, cc = np.meshgrid(self.rows0, self.rows0, indexing="ij")
        # Pattern: one channel per exchange. Its rate depends on c(0) of every species
        # released or dissolved from the same state (through y_f): one column per distinct
        # such species (`self._cols[e]`, channels standing for their species).
        ch_species = [i for _, i, _, _ in self.ex]
        self._cols = []
        for s, _, _, _ in self.ex:
            first = {}
            for e2, (s2, i2, _, _) in enumerate(self.ex):
                if s2 == s:
                    first.setdefault(i2, e2)
            self._cols.append(np.array(sorted(first.values()), int))
        zz = [[coo.row, rr.ravel()], [coo.col, cc.ravel()]]
        zc, fz, fc = [[], []], [[], []], [[], []]
        for e, (s, _, _, _) in enumerate(self.ex):
            row, cnt, cols = self.rowsm[s], self.n_film + e, self._cols[e]
            zz[0].append([row, cnt])
            zz[1].append([row, row])
            zc[0] += [row] * len(cols) + [cnt] * len(cols)
            zc[1] += list(cols) * 2
            fz[0].append(e)
            fz[1].append(row)
            fc[0] += [e] * len(cols)
            fc[1] += list(cols)
        self.pattern = solution.BlockPattern.build(
            ch_species, [self.levels[s] for s, *_ in self.ex],
            (np.concatenate(zz[0]), np.concatenate(zz[1])), zc, fz, fc,
        )  # fmt: skip

    def initial(self, E_start: float, c_bulk: np.ndarray) -> np.ndarray:
        """A uniform film at the layer's start split (Nernst at E_start, a state released
        to a species absent from the bulk empty: _emptied_start), no counter yet."""
        p = surface._nernst_fractions(self.m.surface, np.array([E_start]))[0]
        p = _emptied_start(self.m, p[None, :], c_bulk)[0]
        return np.concatenate([np.repeat(self.gamma_T * p, self.cells), np.zeros(self.n_ex)])

    def atol(self) -> np.ndarray:
        """GAMMA_ATOL·Γ_T0 on the film; the counters ride (∞)."""
        return np.concatenate([np.full(self.n_film, GAMMA_ATOL * self.g_ref),
                               np.full(self.n_ex, np.inf)])  # fmt: skip

    def scales(self, area_m2: float, t_scale: float, D_min: float | None) -> tuple[float, float]:
        """(c, i) scales as LawLayerBlock's: the film is a layer of Γ_T0 to the solution."""
        n_max = max(c.n for c in self.m.surface.couples)
        rate = n_max / t_scale
        c = 0.0 if D_min is None else self.gamma_T / math.sqrt(D_min / rate)
        return c, n_max * FARADAY * area_m2 * self.gamma_T * rate

    def coupling(self, E: float):
        """G (k+1, k+1) and dG/dE at the electrode: flux into the film = G·y_0/τ."""
        if self.kin is not None:
            G, dG = self.kin.coupling(E, derivative=True)
            return G[0], dG[0]
        logs = np.concatenate([[0.0], np.cumsum(self.nf * (E - self.e0s))])
        p = np.exp(logs - logs.max())
        p /= p.sum()
        dp = self.f * p * (self.levels - p @ self.levels)
        one = np.ones(self.n_st)
        return self.g0 * (np.outer(p, one) - np.eye(self.n_st)), self.g0 * np.outer(dp, one)

    def outer(self, c0: np.ndarray, z: np.ndarray):
        """Outer-face loss per exchange: r (e,), ∂r/∂y_m (e,), ∂r/∂c(0) (e, n_s).

        y_m is the last cell of the exchange's state. A dissolution whose drive would be
        negative is off (no reprecipitation); the switch is continuous, since its rate
        is 0 there either way.
        """
        ns = len(self.species)
        r = np.zeros(self.n_ex)
        dr_dy = np.zeros(self.n_ex)
        dr_dc = np.zeros((self.n_ex, ns))
        for s in {e[0] for e in self.ex}:
            act, den, b, yf = self._face(c0, s, z[self.rowsm[s]])
            dyf_dy = self.g_out / den
            dyf_dc = np.zeros(ns)
            for e in act:
                dyf_dc[self.ex[e][1]] += self.tau * self.ex[e][3] / den
            for e in act:
                _, i, a, kd = self.ex[e]
                r[e] = a * yf - b[e]
                dr_dy[e] = a * dyf_dy
                dr_dc[e] = a * dyf_dc
                dr_dc[e, i] -= kd
        return r, dr_dy, dr_dc

    def _face(self, c0: np.ndarray, s: int, ym: float):
        """(laws on, g_out + τ·Σa over them, b per law on, y_f) of state s's outer face at
        its last cell's y_m (outer). Two passes suffice: with one dissolution per state
        (validate, checked in __init__), the drive with the law on, g_out·(a·y_m −
        b)/(g_out + τa), has the sign of the drive with it off, so one switch settles it.
        With two, switching one off lowers y_f and could turn the other negative on the
        last pass: loop until no new `neg` if that rule is ever relaxed."""
        on = {e: True for e in range(self.n_ex) if self.ex[e][0] == s}
        for _ in range(2):
            act = [e for e in on if on[e]]
            den = self.g_out + self.tau * sum(self.ex[e][2] for e in act)
            b = {e: self.ex[e][3] * c0[self.ex[e][1]] for e in act}
            yf = (self.g_out * ym + self.tau * sum(b.values())) / den
            neg = [e for e in act if self.ex[e][3] > 0 and self.ex[e][2] * yf - b[e] < 0]
            if not neg:
                break
            for e in neg:
                on[e] = False
        return act, den, b, yf

    def absolute(self, z: np.ndarray) -> np.ndarray:
        """This layout (amounts y, then the counters) of z (…, size): z itself here;
        DevFilmBlock rebuilds it."""
        return np.asarray(z)

    def amounts(self, z: np.ndarray) -> np.ndarray:
        """Film content per state, Σ_i h_i·y_ij (mol m⁻²), for states (…, size)."""
        Y = np.asarray(z)[..., : self.n_film].reshape(*np.shape(z)[:-1], self.n_st, self.cells)
        return Y @ self.h

    def content(self, z: np.ndarray) -> dict:
        """Content per state S<j> (mol m⁻²) and taken out per exchange R<e>; z (m,) or (m, n)."""
        z = np.asarray(z)
        amt = self.amounts(z.T).T  # (n_st,) or (n_st, n)
        out = {f"S{j}": amt[j] for j in range(self.n_st)}
        out.update({f"R{e + 1}": z[self.n_film + e] for e in range(self.n_ex)})
        return out

    def electrons(self, z: np.ndarray):
        """Σ_j L_j·content_j (mol e⁻ m⁻²), electrons removed from S0; z (m,) or (m, n)."""
        z = np.asarray(z)
        if z.ndim == 1:
            return float(self.levels @ self.amounts(z))
        return self.amounts(z.T) @ self.levels

    def current(self, t, E, c0, z) -> tuple[float, float]:
        """Electrode-side current F·Σ L_j·(G·y_0)_j/τ and its E_eff-derivative."""
        G, dG = self.coupling(E)
        y0 = z[self.rows0]
        return (FARADAY * float(self.levels @ (G @ y0)) / self.tau,
                FARADAY * float(self.levels @ (dG @ y0)) / self.tau)  # fmt: skip

    def evaluate(self, t, E, c0, z, out, jac: bool) -> None:
        """Rates, fluxes (per exchange), current (A m⁻²) and Jacobian values."""
        nf, h0, hm = self.n_film, self.h[0], self.h[-1]
        G, dG = self.coupling(E)
        y0 = z[self.rows0]
        into = G @ y0 / self.tau  # mol m⁻² s⁻¹ into the film at ξ = 0, per state
        dz = self.A_all @ z
        dz[self.rows0] += into / h0
        r, dr_dy, dr_dc = self.outer(c0, z)
        for e, (s, _, _, _) in enumerate(self.ex):
            dz[self.rowsm[s]] -= r[e] / hm
            dz[nf + e] = r[e]
        out.dz[:] = dz
        out.flux[:] = r
        out.current = FARADAY * float(self.levels @ into)
        if not jac:
            return
        dinto_dE = dG @ y0 / self.tau
        out.dz_dE[:] = 0.0
        out.dz_dE[self.rows0] = dinto_dE / h0
        out.dcur_dz[:] = 0.0
        out.dcur_dz[self.rows0] = FARADAY * (self.levels @ G) / self.tau
        out.dcur_dE = FARADAY * float(self.levels @ dinto_dE)
        exz, exc = [], []
        for e, (s, _, _, _) in enumerate(self.ex):
            exz.append([-dr_dy[e] / hm, dr_dy[e]])
            d = dr_dc[e, self.pattern.species[self._cols[e]]]
            exc.append(np.concatenate([-d / hm, d]))
        out.zz[:] = np.concatenate([self._a_vals, (G / (self.tau * h0)).ravel(), *exz])
        sp_c = [dr_dc[e, self.pattern.species[self._cols[e]]] for e in range(self.n_ex)]
        out.zc[:] = np.concatenate(exc) if exc else 0.0
        out.fz[:] = dr_dy
        out.fc[:] = np.concatenate(sp_c) if sp_c else 0.0
        out.dflux_dE[:] = 0.0
        out.dcur_dc[:] = 0.0

    # ------------------------------------------------------------- sensitivities
    def _sens_want(self, keys) -> dict:
        """q → (attr, data) of the mixed model's keys this film owns (dparams; the set
        layer_owns_key names): `ads.ET<j>.E0`; `ads.ET<j>.ks` and `ads.ET<j>.alpha` of a
        kinetic couple on a kinetic face (Butler–Volmer: validate refuses Marcus here);
        `ads.S.Gamma`, `ads.S.tau_film`; and an exchange's outer-face law, `X<j>.k_des`
        (release), `X<j>.k_dis` and `X<j>.S0` or `X<j>.Ksp` (dissolution), behind R_u
        too (the note above _film_owns_key)."""
        want = {}
        for q, key in enumerate(keys):
            if key == "ads.S.Gamma":
                want[q] = ("Gamma", None)
            elif key == "ads.S.tau_film":
                want[q] = ("tau", None)
            elif key.startswith("ads."):
                head, _, attr = key[4:].partition(".")
                if not re.fullmatch(r"ET[1-9][0-9]{0,8}", head) or int(head[2:]) > self.k:
                    continue
                j = int(head[2:])
                kinetic = self.kin is not None and not self.m.surface.couples[j - 1].reversible
                if attr == "E0" or (attr in ("ks", "alpha") and kinetic):
                    want[q] = (attr, j)
            elif key.startswith("X"):
                try:
                    e, attr = self.m._exchange(key)
                except (KeyError, ValueError):
                    continue
                if attr != "k_ads_M_s":  # validate refuses uptake into a film
                    want[q] = ("x", (e, attr))
        return want

    def _p_dE0(self, E: float, j: int) -> tuple[np.ndarray, np.ndarray]:
        """(ξ, ξ') = ∂(p, p')/∂E⁰_j (k+1,) of the Nernst split at E (films.FilmLawBlock's
        _p_dE0): E⁰_j enters the log-populations of the states past couple j as
        g_i = −n_j·f·[i ≥ j], so ξ = p·Σ_l p_l (g_i − g_l), ξ' = f·(ξ·(L − ⟨L⟩) − p·Σ ξ·L)."""
        logs = np.concatenate([[0.0], np.cumsum(self.nf * (E - self.e0s))])
        p = np.exp(logs - logs.max())
        p /= p.sum()
        g = np.where(np.arange(self.n_st) >= j, -self.nf[j - 1], 0.0)
        xi = p * (p @ (g[None, :] - g[:, None]))
        L = self.levels
        xi_p = self.f * (xi * (L - p @ L) - p * float(xi @ L))
        return xi, xi_p

    def _coupling_dparam(self, E: float, attr: str, j, fac) -> np.ndarray | None:
        """∂G/∂key (k+1, k+1) of the electrode face at E, None where G does not move
        (films.FilmLawBlock._coupling_dparam without its rate cap or Marcus clamp: this
        face keeps _KineticFilm's EXP_CAP, which reads neither k_s nor τ). The Nernst face
        g0·(p·1ᵀ − I) moves with E⁰ only; the kinetic face along the direction of its
        factors κ·k_ox/k_s, κ·k_red/k_s (κ = k_s·τ; films._kinetic_direction): E⁰_j
        −∂/∂E of couple j's, k_s,j its factors over k_s,j, α_j −arg times them (0 above
        the cap), τ every factor over τ."""
        if attr in ("Gamma", "x"):
            return None
        if self.kin is None:
            if attr != "E0":
                return None
            return self.g0 * np.outer(self._p_dE0(E, j)[0], np.ones(self.n_st))
        from . import films  # lazily: films imports layers, which imports this module

        kin = self.kin
        ox, red, dox, dred = fac
        sox, sred = np.zeros_like(ox), np.zeros_like(red)
        if attr == "tau":
            sox, sred = ox / self.tau, red / self.tau
        else:
            i = j - 1
            if attr == "E0":
                sox[i], sred[i] = -dox[i], -dred[i]
            elif attr == "ks":
                ks = self.m.surface.couples[i].ks_s
                sox[i], sred[i] = ox[i] / ks, red[i] / ks
            else:  # α: both exponents and their top move by −arg; above the cap nothing
                arg = kin.nf[i] * (np.atleast_1d(float(E)) - kin.e0s[i])
                a_ox, a_red = kin.exps[i](arg)
                if not np.max(np.maximum(a_ox, a_red)) > kin.cap[i]:
                    sox[i], sred[i] = -arg * ox[i], -arg * red[i]
        return films._kinetic_direction(kin, ox, red, sox, sred)

    def _law_dparam(self, attr: str, data, c0) -> tuple[np.ndarray, np.ndarray]:
        """(∂a, ∂b) (n_ex,) of the outer-face laws r_e = a_e·y_f − b_e for one key: a
        release a = k_des; a dissolution a = k_dis·S₀/Γ_T0, b = k_dis·c(0) (k_dis in
        cm/s, ×1e-2; S₀ = Ksp/c_X^ν moves as Ksp); Γ_T0 every dissolution's a as −a/Γ."""
        da, db = np.zeros(self.n_ex), np.zeros(self.n_ex)
        if attr == "Gamma":
            for e, (_, _, a, kd) in enumerate(self.ex):
                if kd > 0:
                    da[e] = -a / self.m.surface.Gamma_mol_cm2
        elif attr == "x":
            e, name = data
            _, i, a, kd = self.ex[e]
            if name == "k_des_s":
                da[e] = 1.0
            elif name == "k_dis_cm_s":
                da[e] = 1e-2 * self.m.exchanges[e].saturation_mM() / self.gamma_T
                db[e] = 1e-2 * float(c0[i])
            elif name == "S0_mM":
                da[e] = kd / self.gamma_T
            else:  # Ksp: S₀ ∝ Ksp
                da[e] = a / self.m.exchanges[e].Ksp
        return da, db

    def _outer_dparam(self, c0, y, da, db, dtau: float, dym) -> np.ndarray:
        """∂r/∂p (n_ex,) of `outer` along one key, at its switches (an exchange off stays
        off: its rate is 0 on both sides): the laws' ∂a, ∂b (n_ex,), ∂τ (0 or 1) and the
        last cells' ∂y_m per state (n_st,). From y_f·(g_out + τΣa) = g_out·y_m + τΣb,
        ∂y_f = (g_out·∂y_m + ∂τ·Σb + τ·Σ∂b − y_f·(∂τ·Σa + τ·Σ∂a))/(g_out + τΣa) and
        ∂r_e = ∂a_e·y_f + a_e·∂y_f − ∂b_e."""
        dr = np.zeros(self.n_ex)
        for s in {e[0] for e in self.ex}:
            act, den, b, yf = self._face(c0, s, y[self.rowsm[s]])
            sa = sum(self.ex[e][2] for e in act)
            num = (self.g_out * dym[s] + dtau * sum(b.values())
                   + self.tau * sum(db[e] for e in act)
                   - yf * (dtau * sa + self.tau * sum(da[e] for e in act)))  # fmt: skip
            dyf = num / den
            for e in act:
                dr[e] = da[e] * yf + self.ex[e][2] * dyf - db[e]
        return dr

    def dparams(self, t, E, c0, z, out) -> bool:
        """∂dz/∂p, ∂flux/∂p and ∂i/∂p for the film's keys (_sens_want; a subclass other
        than DevFilmBlock owns none: False). Electrode face, into = G·y_0/τ:
            ∂into/∂p = ∂G/∂p·y_0/τ  (− into/τ for τ),
        feeding cell 0 and the current F·L·into; τ also scales the diffusion, −A·y/τ;
        the outer face through _outer_dparam (the laws' a, b and τ), into the last cell,
        the counter and the channel. ∂y₀/∂p (Γ_T0, E⁰ at the start) and the electrons'
        own dependence come from `rebuild`."""
        if type(self) is not FilmBlock:
            return False
        want = self._sens_want(out.keys)
        if not want:
            return False
        E = float(E)
        z = np.asarray(z, float)
        nf, h0, hm, tau = self.n_film, self.h[0], self.h[-1], self.tau
        G = self.coupling(E)[0]
        y0 = z[self.rows0]
        into = G @ y0 / tau
        fac = None if self.kin is None else self.kin.factors(E)
        no_dy = np.zeros(self.n_st)
        for q, (attr, data) in want.items():
            dz = np.zeros(self.size)
            d_into = np.zeros(self.n_st)
            if attr == "tau":
                dz[:nf] = -(self.A_all @ z)[:nf] / tau
                d_into = -into / tau
            dG = self._coupling_dparam(E, attr, data, fac)
            if dG is not None:
                d_into = d_into + dG @ y0 / tau
            dz[self.rows0] += d_into / h0
            da, db = self._law_dparam(attr, data, c0)
            dr = self._outer_dparam(c0, z, da, db, float(attr == "tau"), no_dy)
            for e, (s, _, _, _) in enumerate(self.ex):
                dz[self.rowsm[s]] -= dr[e] / hm
                dz[nf + e] = dr[e]
            out.dz[q], out.flux[q] = dz, dr
            out.current[q] = FARADAY * float(self.levels @ d_into)
        return True

    def rebuild(self) -> MixedFilmRebuild:
        """solution.simulate's `sens_block` for this block: MixedFilmRebuild."""
        return MixedFilmRebuild(self)


class MixedFilmRebuild(layers.BlockRebuild):
    """A mixed film block rebuilt with one key moved (solution.simulate's `sens_block`), on the
    block's own grid (films.FilmRebuild's reason: τ moves w_max and so the grid). With the grid
    frozen only the start reads a key (Γ_T0; E⁰ the Nernst start), and the electrons only through
    the deviation form's x = u + p(e_r) (E⁰)."""

    def __init__(self, block: FilmBlock):
        super().__init__(type(block), block.m, block.area, block._wave)
        self.grid = (block.h, block.xc)

    def __call__(self, key: str, value: float):
        """The block on the model with `key` at `value`, on the frozen grid."""
        blk = self.cls.__new__(self.cls)
        blk._grid = self.grid
        blk.__init__(self.model.with_value(key, value), self.area_m2, self.wave)
        return blk


def film_form(model: MixedModel, wave: Waveform, Cdl_F: float = 0.0) -> str:
    """'dev' or 'abs' for a film with loss to solution: films.form's rule, read with the cell's R_u
    (MixedModel.Ru_ohm; the layer's is 0 here) and with k_field=True. The one point specific to
    mixed films: DevFilmBlock always carries k deviation fields (state 0 eliminated), so a Nernst
    face behind R_u at C_dl > 0 takes the deviation form whatever films.K_FIELD_FILMS says; that
    switch picks films' own block classes and, off, falls back to the rule for their two-field
    deviation form, which DevFilmBlock is not. The absolute side (FilmBlock) stays k+1 amounts per
    cell, not films' k-field KFilmLawBlock (not redesigned here)."""
    from . import films  # lazily: films imports layers, which imports this module

    return films.form(replace(model.surface, Ru_ohm=model.Ru_ohm), wave, Cdl_F, k_field=True)


FILM_FORM_NOTE = {
    "dev": "deviation: total per cell and k deviations from p(E_ref) (DevFilmBlock)",
    "abs": "absolute amounts per state (FilmBlock)",
}


def make_film_block(model: MixedModel, area_m2: float, wave: Waveform,
                    Cdl_F: float = 0.0) -> FilmBlock:  # fmt: skip
    """The film block `simulate` runs, in the form `film_form` gives."""
    cls = DevFilmBlock if film_form(model, wave, Cdl_F) == "dev" else FilmBlock
    return cls(model, area_m2, wave)


class DevFilmBlock(FilmBlock):
    """FilmBlock in deviation form.

    States: z = [T (m cells), u_1..u_k (m each), e_r, R_1..R_nex], with the amounts
        y_ij = u_ij + p_j(e_r)·T_i (j ≥ 1),   y_i0 = p_0(e_r)·T_i − Σ_j u_ij,
    so Σ_j y_ij = T_i exactly (state 0 eliminated, as films' k-field block). p is the
    Nernst split, e_r a lagged reference, ė = σ(t) + (E − e_r)/τ_r (films.DeviationFilmBlock):
        dT/dt   = A·T − l_tot/h_m·[last cell]                     (G's columns sum to 0)
        du_j/dt = A·u_j − ė·p_j'·T + into_j/h_0·[cell 0] + (p_j·l_tot − l_j)/h_m·[last cell]
    with into = (G·p)·T_0/τ + G_r·u_0/τ (rows 1..k), G_r = G[1:, 1:] − G[1:, :1], l_j the
    loss of state j through FilmBlock.outer at the rebuilt y_m, l_tot = Σ l_j. The p_j·A·T
    terms cancel analytically (A·p_j·T = p_j·A·T), so nothing is left to cancel
    numerically. Integrating u puts rtol on the lag instead of on fractions near 1: the
    absolute block missed the 3e-6-of-i_p accuracy target on a thin fast film by up to
    3.7e-5 of i_p, this form ≤ 1e-6. electrons(z) is a function of z alone and the exchanges' flux
    channels are FilmBlock's, so the core's charge rule is unchanged.
    """

    def __init__(self, model: MixedModel, area_m2: float, wave: Waveform):
        from . import films  # lazily, as FilmBlock
        from .programme import as_programme

        super().__init__(model, area_m2, wave)
        k, m = self.k, self.cells
        self.legs = np.array(as_programme(wave).legs, float)
        self.t_scale = 1.0 / (self.f * float(np.max(np.abs(self.legs[:, 3]))))
        self.tau_r = films.DEVIATION_TAU * self.t_scale
        self._dev_atol_v = films.DEVIATION_ATOL_V
        self._leg = None  # (t0, t1, slope) of the leg `breakpoints` was last asked for
        self.ie = self.n_film  # e_r's index; the counters follow it
        self.size = self.n_film + 1 + self.n_ex
        self.names = (
            tuple(f"T[{c}]" for c in range(m))
            + tuple(f"u{j + 1}[{c}]" for j in range(k) for c in range(m))
            + ("E_ref",)
            + tuple(f"R{e + 1}" for e in range(self.n_ex))
        )
        A = self.A_all[:m, :m].tocsr()
        self._A = A
        coo = A.tocoo()
        self._a_one = coo.data
        rows = [coo.row + fld * m for fld in range(k + 1)]  # diffusion of T and every u
        cols = [coo.col + fld * m for fld in range(k + 1)]
        u0 = (1 + np.arange(k)) * m  # cell 0 of each u
        rr, cc = np.meshgrid(u0, u0, indexing="ij")
        rows += [rr.ravel(), u0]  # face: G_r·u_0 and (G·p)·T_0
        cols += [cc.ravel(), np.zeros(k, int)]
        ui = m + np.arange(k * m)  # every u row
        rows += [ui, ui, np.array([self.ie])]  # −ė·p_j'·T_i; the e_r column; e_r's diagonal
        cols += [np.tile(np.arange(m), k), np.full(k * m, self.ie), np.array([self.ie])]
        # exchanges: y_m,s depends on T_m, every u_m (s = 0) or u_m,s, and e_r; one shared
        # dependency set keeps the pattern simple (a zero where s ≥ 1 skips some u_m)
        last = m - 1
        self._ex_rows = np.array([last] + [last + (j + 1) * m for j in range(k)])
        self._dep = np.concatenate([self._ex_rows, [self.ie]])
        zc, fz, fc = [[], []], [[], []], [[], []]
        for e in range(self.n_ex):
            cnt, cols_c = self.ie + 1 + e, self._cols[e]
            for r in [*self._ex_rows, cnt]:
                rows.append(np.full(self._dep.size, r))
                cols.append(self._dep)
                zc[0] += [r] * len(cols_c)
                zc[1] += list(cols_c)
            fz[0] += [e] * self._dep.size
            fz[1] += list(self._dep)
            fc[0] += [e] * len(cols_c)
            fc[1] += list(cols_c)
        self.pattern = solution.BlockPattern.build(
            [i for _, i, _, _ in self.ex], [self.levels[s] for s, *_ in self.ex],
            (np.concatenate(rows), np.concatenate(cols)), zc, fz, fc,
        )  # fmt: skip

    # ------------------------------------------------------------------ the law
    def p(self, E):
        """Nernst populations p (k+1,) at E (or (..., k+1) for an array of E), no overflow."""
        E = np.asarray(E, float)
        logs = np.cumsum(self.nf * (E[..., None] - self.e0s), axis=-1)
        logs = np.concatenate([np.zeros(E.shape + (1,)), logs], axis=-1)
        p = np.exp(logs - logs.max(axis=-1, keepdims=True))
        return p / p.sum(axis=-1, keepdims=True)

    def p_derivs(self, E: float):
        """p, p', p'' (k+1,) at the scalar E: p_j' = f·p_j·(L_j − ⟨L⟩)."""
        p = self.p(float(E))
        dev = self.levels - p @ self.levels
        dp = self.f * p * dev
        ddp = self.f * (dp * dev - p * self.f * float(p @ dev**2))
        return p, dp, ddp

    def breakpoints(self, t0, t1, E0, slope) -> tuple[np.ndarray, np.ndarray]:
        """No split, no step limit (FilmBlock's); the leg is remembered for σ."""
        self._leg = (float(t0), float(t1), float(slope))
        return np.zeros(0), np.array([np.inf])

    def _slope(self, t: float) -> float:
        """The sweep's slope at t (films.DeviationFilmBlock._slope)."""
        if self._leg is not None and self._leg[0] <= t <= self._leg[1]:
            return self._leg[2]
        k = int(np.clip(np.searchsorted(self.legs[:, 0], t, side="right") - 1, 0,
                        len(self.legs) - 1))  # fmt: skip
        return float(self.legs[k, 3])

    # ------------------------------------------------------------------ the layout
    def absolute(self, z: np.ndarray) -> np.ndarray:
        """FilmBlock's layout (amounts y, then the counters) of z (..., size)."""
        z = np.asarray(z, float)
        k, m, lead = self.k, self.cells, z.shape[:-1]
        T = z[..., :m]
        U = z[..., m : self.n_film].reshape(lead + (k, m))
        Y = self.p(z[..., self.ie])[..., :, None] * T[..., None, :]  # (..., k+1, m)
        Y[..., 1:, :] += U
        Y[..., 0, :] -= U.sum(axis=-2)
        return np.concatenate([Y.reshape(lead + (self.n_film,)), z[..., self.ie + 1 :]], -1)

    def from_absolute(self, y: np.ndarray, e_r: float) -> np.ndarray:
        """z (size,) of FilmBlock's state y (n_film + n_ex,) with the reference at e_r."""
        y = np.asarray(y, float)
        m = self.cells
        Y = y[: self.n_film].reshape(self.n_st, m)
        T = Y.sum(axis=0)
        U = Y[1:] - self.p(float(e_r))[1:, None] * T[None]
        return np.concatenate([T, U.ravel(), [float(e_r)], y[self.n_film :]])

    def initial(self, E_start: float, c_bulk: np.ndarray) -> np.ndarray:
        """FilmBlock's uniform start, with e_r = E_start (u = 0 at a Nernst start)."""
        return self.from_absolute(super().initial(E_start, c_bulk), E_start)

    def atol(self) -> np.ndarray:
        """GAMMA_ATOL·Γ_T0 on T and u, DEVIATION_ATOL_V on e_r; the counters ride (∞)."""
        return np.concatenate([np.full(self.n_film, GAMMA_ATOL * self.g_ref),
                               [self._dev_atol_v], np.full(self.n_ex, np.inf)])  # fmt: skip

    def amounts(self, z: np.ndarray) -> np.ndarray:
        """Film content per state (mol m⁻²) for states (…, size)."""
        return FilmBlock.amounts(self, self.absolute(z))

    def content(self, z: np.ndarray) -> dict:
        """FilmBlock's content of the rebuilt amounts, and E_ref; z (size,) or (size, n)."""
        z = np.asarray(z, float)
        ya = self.absolute(z.T).T
        amt = FilmBlock.amounts(self, ya.T).T
        out = {f"S{j}": amt[j] for j in range(self.n_st)}
        out.update({f"R{e + 1}": ya[self.n_film + e] for e in range(self.n_ex)})
        out["E_ref"] = z[self.ie]
        return out

    # ------------------------------------------------------------------ the RHS
    def _into(self, E: float, z: np.ndarray, p: np.ndarray):
        """G, G_r, (G·p)[1:], into (k,) and d into/dE at the electrode."""
        m = self.cells
        G, dG = self.coupling(E)
        Gr = G[1:, 1:] - G[1:, :1]
        dGr = dG[1:, 1:] - dG[1:, :1]
        u0 = z[m : self.n_film : m]
        Gp = (G @ p)[1:]
        into = (Gp * z[0] + Gr @ u0) / self.tau
        dinto = ((dG @ p)[1:] * z[0] + dGr @ u0) / self.tau
        return G, Gr, Gp, into, dinto

    def current(self, t, E, c0, z) -> tuple[float, float]:
        """Electrode-side current F·Σ_j≥1 L_j·into_j and its E_eff-derivative."""
        z = np.asarray(z, float)
        _, _, _, into, dinto = self._into(float(E), z, self.p(float(z[self.ie])))
        L = self.levels[1:]
        return FARADAY * float(L @ into), FARADAY * float(L @ dinto)

    def evaluate(self, t, E, c0, z, out, jac: bool) -> None:
        """dT/dt, du/dt, ė and the counters (class docstring); with jac the chain rule
        through y = u + p(e_r)·T into FilmBlock.outer."""
        k, m, nf, ie = self.k, self.cells, self.n_film, self.ie
        h0, hm, tau, L = self.h[0], self.h[-1], self.tau, self.levels[1:]
        e = float(z[ie])
        p, dp, ddp = self.p_derivs(e)
        G, Gr, Gp, into, dinto = self._into(float(E), z, p)
        T = z[:m]
        U = z[m:nf].reshape(k, m)
        rate = self._slope(float(t)) + (float(E) - e) / self.tau_r
        r, dr_dy, dr_dc = self.outer(c0, self.absolute(z))
        lj = np.zeros(self.n_st)
        for ex, (s, _, _, _) in enumerate(self.ex):
            lj[s] += r[ex]
        lt = lj.sum()
        dT = self._A @ T
        dT[-1] -= lt / hm
        dU = (self._A @ U.T).T - rate * dp[1:, None] * T[None]
        dU[:, 0] += into / h0
        dU[:, -1] += (p[1:] * lt - lj[1:]) / hm
        out.dz[:m] = dT
        out.dz[m:nf] = dU.ravel()
        out.dz[ie] = rate
        out.dz[ie + 1 :] = r
        out.flux[:] = r
        out.current = FARADAY * float(L @ into)
        if not jac:
            return
        Gdp = (G @ dp)[1:]
        Tk = np.tile(T, k)
        ecol = (np.repeat(dp[1:] / self.tau_r, m) - rate * np.repeat(ddp[1:], m)) * Tk
        ecol[0::m] += Gdp * z[0] / (tau * h0)
        ecol[m - 1 :: m] += dp[1:] * lt / hm  # p_j'·l_tot at the last cell (r held)
        vals = [np.tile(self._a_one, k + 1), (Gr / (tau * h0)).ravel(), Gp / (tau * h0),
                np.repeat(-rate * dp[1:], m), ecol, np.array([-1.0 / self.tau_r])]  # fmt: skip
        fzv, zcv, fcv = [], [], []
        for ex, (s, _, _, _) in enumerate(self.ex):
            dy = np.zeros(k + 2)  # dy_m,s / d(T_m, u_m,1..k, e_r)
            dy[0] = p[s]
            if s == 0:
                dy[1 : k + 1] = -1.0
            else:
                dy[s] = 1.0
            dy[k + 1] = dp[s] * T[-1]
            drv = dr_dy[ex] * dy
            # rows T_m: −r/h_m; u_m,j: (p_j·r − [s = j]·r)/h_m; the counter: r
            coefs = [-1.0 / hm, *((p[1:] - (np.arange(1, k + 1) == s)) / hm), 1.0]
            d = dr_dc[ex, self.pattern.species[self._cols[ex]]]
            for c in coefs:
                vals.append(c * drv)
                zcv.append(c * d)
            fzv.append(drv)
            fcv.append(d)
        out.zz[:] = np.concatenate(vals)
        out.zc[:] = np.concatenate(zcv) if zcv else 0.0
        out.fz[:] = np.concatenate(fzv) if fzv else 0.0
        out.fc[:] = np.concatenate(fcv) if fcv else 0.0
        out.dz_dE[:] = 0.0
        out.dz_dE[m:nf] = -np.repeat(dp[1:] / self.tau_r, m) * Tk
        out.dz_dE[m:nf:m] += dinto / h0
        out.dz_dE[ie] = 1.0 / self.tau_r
        out.dflux_dE[:] = 0.0
        out.dcur_dz[:] = 0.0
        out.dcur_dz[0] = FARADAY * float(L @ Gp) / tau
        out.dcur_dz[m:nf:m] = FARADAY * (L @ Gr) / tau
        out.dcur_dz[ie] = FARADAY * float(L @ Gdp) * z[0] / tau
        out.dcur_dE = FARADAY * float(L @ dinto)
        out.dcur_dc[:] = 0.0

    def dparams(self, t, E, c0, z, out) -> bool:
        """∂dz/∂p, ∂flux/∂p and ∂i/∂p for the film's keys (FilmBlock._sens_want) in
        deviation form (a subclass owns none: False). At fixed z the amounts
        y = u + p(e_r)·T move with E⁰ (∂y = ξ(e_r)·T, ξ = ∂p/∂E⁰), so E⁰ moves the face
        injection (G·ξ·T_0), the lag term −ė·ξ'·T, the last cells' p_j·l_tot and the
        outer laws through y_m; every key moves G (FilmBlock._coupling_dparam):
            ∂into = ((∂G·p)[1:]·T_0 + ∂G_r·u_0 + (G·ξ)[1:]·T_0)/τ  (− into/τ for τ);
        τ also scales the diffusion of T and u (−A·/τ); the outer laws as FilmBlock's
        (_outer_dparam), into dT_m (−∂l_tot), du_m (p·∂l_tot − ∂l_j), the counters and
        the channels. ∂y₀/∂p and the electrons' own dependence come from `rebuild`."""
        if type(self) is not DevFilmBlock:
            return False
        want = self._sens_want(out.keys)
        if not want:
            return False
        E = float(E)
        z = np.asarray(z, float)
        k, m, nf, ie = self.k, self.cells, self.n_film, self.ie
        h0, hm, tau = self.h[0], self.h[-1], self.tau
        e = float(z[ie])
        p = self.p(e)
        G, _, _, into, _ = self._into(E, z, p)
        T = z[:m]
        U = z[m:nf].reshape(k, m)
        u0 = z[m:nf:m]
        rate = self._slope(float(t)) + (E - e) / self.tau_r
        y = self.absolute(z)
        r = self.outer(c0, y)[0]
        lt = float(r.sum())
        fac = None if self.kin is None else self.kin.factors(E)
        no_dy = np.zeros(self.n_st)
        L = self.levels[1:]
        for q, (attr, data) in want.items():
            dT, dU = np.zeros(m), np.zeros((k, m))
            d_into, dym, dp = np.zeros(k), no_dy, np.zeros(self.n_st)
            if attr == "tau":
                dT = -(self._A @ T) / tau
                dU = -(self._A @ U.T).T / tau
                d_into = -into / tau
            elif attr == "E0":
                dp, dp_p = self._p_dE0(e, data)  # ∂p, ∂p' at e_r
                d_into = d_into + (G @ dp)[1:] * z[0] / tau
                dU -= rate * dp_p[1:, None] * T[None]
                dym = dp * T[-1]
            dG = self._coupling_dparam(E, attr, data, fac)
            if dG is not None:
                dGr = dG[1:, 1:] - dG[1:, :1]
                d_into = d_into + ((dG @ p)[1:] * z[0] + dGr @ u0) / tau
            dU[:, 0] += d_into / h0
            da, db = self._law_dparam(attr, data, c0)
            dr = self._outer_dparam(c0, y, da, db, float(attr == "tau"), dym)
            dlj = np.zeros(self.n_st)
            for ex, (s, _, _, _) in enumerate(self.ex):
                dlj[s] += dr[ex]
            dlt = float(dlj.sum())
            dT[-1] -= dlt / hm
            dU[:, -1] += (dp[1:] * lt + p[1:] * dlt - dlj[1:]) / hm
            dz = np.zeros(self.size)
            dz[:m], dz[m:nf], dz[ie + 1 :] = dT, dU.ravel(), dr
            out.dz[q], out.flux[q] = dz, dr
            out.current[q] = FARADAY * float(L @ d_into)
        return True


@dataclass
class MixedResult:
    """Output of one mixed run, SI except profiles (mM), IUPAC current (anodic > 0)."""

    time: np.ndarray
    potential: np.ndarray
    current: np.ndarray
    current_surface: np.ndarray  # the layer's electron transfers, A
    current_solution: np.ndarray | None  # without R_u: total - layer - C_dl·dE/dt
    gamma: np.ndarray  # (t, states), mol m⁻²
    c_surface: dict[str, np.ndarray]  # mol m⁻³ at x = 0
    x: np.ndarray
    profiles: dict[str, np.ndarray]  # mM, (t, x)
    potential_eff: np.ndarray | None
    metadata: dict = field(default_factory=dict)
    # a finite film: its profiles Γ_T0·x (t, cells, states; mol m⁻² per unit ξ) on
    # film_cells (ξ of the centres; widths film_widths), and the amount each exchange has
    # taken out (t, exchanges; mol m⁻²). None for a layer. `gamma` is the film's content.
    film_profiles: np.ndarray | None = None
    film_cells: np.ndarray | None = None
    film_widths: np.ndarray | None = None
    released: np.ndarray | None = None
    charge: np.ndarray | None = None  # chronocoulometry: q(t) − q(0⁻), C
    # with sens_keys: ∂current/∂key (solution.Sensitivities.routed), else None
    sens: object | None = None


def simulate(
    model: MixedModel,
    electrode: Electrode,
    wave: Waveform,
    t_eval: np.ndarray | None = None,
    Cdl_F: float = 0.0,
    numerics: Numerics = Numerics(),
    average: bool = True,
    cpe: tuple[float, float] | None = None,
    resistance=None,
    R_p_ohm: float = math.inf,
    *,
    sens_keys: tuple[str, ...] | None = None,
) -> MixedResult:
    """One CV/LSV of a mixed model on the native engine (C_dl through R_u if any).

    The faradaic currents are interval averages (module docstring); `average=False`
    returns them at the output times (tests against sampled references). A staircase
    CV/LSV, a CA or chronocoulometry runs as `_simulate_programme` says, and so
    does an NPV, DPV or SWV.

    `cpe` = (Q in F s^(α−1), α) puts a constant phase element in C_dl's place (then
    Cdl_F must be 0), as engine.run's: behind R_u its R–C ladder as the series
    element of the core's Kirchhoff row (elements.CPELadderElement), at R_u = 0
    Q·ψ_α is added to the total (`current_solution` stays without it). α = 1 is C_dl = Q.
    A staircase, a CA or chronocoulometry takes it too (engine._run_programme); a
    pulse with a CPE is refused (engine.CPE_PULSE_REFUSAL).

    `resistance` (elements.SeriesResistance) is an R_u law in place of
    model.Ru_ohm (then 0; a ConstantResistance(R) is Ru_ohm = R): MixingResistance reads
    the layer's oxidised fraction ("S1"), SigmoidResistance E_eff. `R_p_ohm` is a parallel
    resistance from E_eff to ground (inf = none), its current sampled. Every technique
    takes them (programmes and pulses through engine._run_programme), with a CPE's ladder
    behind a law as behind a constant R_u; a film's content holds amounts, so a law that
    reads it is refused (CELL_REFUSALS). `current_solution` excludes R_p's current.

    `sens_keys`: the core's keys (the solution's own, `ET1.E0`, not the model's
    `sol.ET1.E0`; S.Ru_ohm, Cdl_uF): the result's `sens` is ∂current/∂key, averaged as the
    current, without an R_u law, R_p or a CPE (else None). The layer's LawLayerBlock also
    answers the model's own layer and exchange keys (`ads.*`, `X<j>.*`, `S.Gamma_max`);
    a film's blocks its film and exchange keys (`ads.ET<j>.*`, `ads.S.Gamma`,
    `ads.S.tau_film`, `X<j>.*`).
    """
    Cdl_F, cpe = _cpe_or_capacitor(cpe, Cdl_F, wave)
    model.validate()
    model, law, R_p = _cell_parts(model, resistance, R_p_ohm)
    if law is not None or R_p < math.inf or cpe is not None:
        sens_keys = None
    if wave.technique == "CA" or not wave.is_ramp:
        return _simulate_programme(model, electrode, wave, t_eval, Cdl_F, numerics, cpe,
                                   law, R_p, sens_keys=sens_keys)  # fmt: skip
    if wave.technique not in ("CV", "LSV"):
        raise ValueError("mixed models simulate CV or LSV")
    spec = replace(model.solution, Ru_ohm=float(model.Ru_ohm))
    area = electrode.area_m2  # A₀ by geometry: Γ is per unit A₀, as in the core
    film = model.surface.tau_film_s is not None
    behind = model.Ru_ohm > 0 or law is not None  # a drop across R_u (a law: up to R_max)
    bound = _at_bound(model, law)  # blocks, grids and the card read R_u's bound
    series = _cpe_series(cpe, wave, t_eval) if cpe is not None and behind else None
    c_row = series.capacitance() if series is not None else Cdl_F  # C_∞ is the row's C
    block = (make_film_block(bound, area, wave, c_row) if film
             else LawLayerBlock(bound, area, wave))  # fmt: skip
    sim = solution.simulate(spec, electrode, wave, t_eval=t_eval, Cdl_F=Cdl_F,
                            numerics=numerics, boundary=block, charge=average,
                            series=series, resistance=law, R_p_ohm=R_p,
                            **layers.sens_kwargs(block, sens_keys))  # fmt: skip
    current, i_lay, note = (
        _averaged(sim, wave) if average else (sim.current, sim.current_boundary, None)
    )
    sens = None
    if sim.sens is not None:
        d = layers._averaged_sens(sim, wave) if average else sim.sens.current
        sens = sim.sens.routed(d, sim.metadata.get("integrator"))
    i_sol = None
    if not behind:
        slopes = surface._sweep_rate(wave, sim.time)
        i_sol = current - i_lay - Cdl_F * slopes
        if R_p < math.inf:  # E_eff = E: R_p's sampled E/R_p is no solution current
            i_sol = i_sol - np.asarray(sim.potential, float) / R_p
    c0 = {k: v[:, 0].copy() for k, v in sim.profiles.items()}
    meta = {**_cell_describe(bound, law, R_p), "engine": "native", **sim.metadata}
    if cpe is not None:
        current, meta["cpe"] = _with_cpe(current, cpe, series, wave, sim.time)
    if note:
        meta["mixed_current"] = note
    meta.pop("assumptions", None)
    meta["assumptions"] = describe(bound)["assumptions"]
    states = sim.boundary_states
    extra = {}
    if film:
        groups = surface.film_groups(model.surface, wave)
        if groups is not None:
            meta["film_groups"] = groups
        meta["film_damkohler"] = film_damkohler(model)
        meta["film_form"] = FILM_FORM_NOTE["dev" if isinstance(block, DevFilmBlock) else "abs"]
        ya = block.absolute(states)  # amounts and counters, in either form
        prof = ya[:, : block.n_film].reshape(len(sim.time), block.n_st, block.cells)
        extra = dict(film_profiles=np.swapaxes(prof, 1, 2).copy(),
                     film_cells=np.cumsum(block.h) - block.h / 2, film_widths=block.h.copy(),
                     released=ya[:, block.n_film:].copy())  # fmt: skip
    states = block.amounts(states)  # Γ_j in mol m⁻² (a layer's sites summed)
    if not film:
        _law_notes(model, block, states, wave, meta)
    return MixedResult(
        time=sim.time,
        potential=sim.potential,
        current=current,
        current_surface=i_lay,
        current_solution=i_sol,
        gamma=states,
        c_surface=c0,
        x=sim.x,
        profiles=sim.profiles,
        potential_eff=sim.potential_eff,
        metadata=meta,
        sens=sens,
        **extra,
    )


# What an R_u law cannot read in a mixed model
CELL_REFUSALS = {
    "film": "an R_u law that reads the film's state in a mixed model: its film block's "
    "content holds amounts (mol m⁻²), no fraction to read; use SigmoidResistance (E_eff) "
    "or a layer",
    "amount": "an R_u law reads a fraction: {key!r} is an amount (Γ·x, mol m⁻²); read the "
    "fraction ('S1')",
}


def _cell_parts(model: MixedModel, resistance, R_p_ohm) -> tuple:
    """(model, law, R_p) of mixed.simulate's `resistance` and `R_p_ohm`, checked: one R_u
    (elements.cell_parts; a ConstantResistance is model.Ru_ohm), a state-reading law on a
    layer's fraction only, and the model's own rules behind R_u's bound (validate)."""
    ru, law, R_p = cell_parts(model.Ru_ohm, resistance, R_p_ohm)
    if law is None:
        return (model if ru == model.Ru_ohm else replace(model, Ru_ohm=ru)), None, R_p
    key = law.reads
    if key is not None:
        if model.surface.tau_film_s is not None:
            raise ValueError(CELL_REFUSALS["film"])
        if key.startswith("Gamma."):
            raise ValueError(CELL_REFUSALS["amount"].format(key=key))
    _at_bound(model, law).validate()
    return model, law, R_p


def _at_bound(model: MixedModel, law) -> MixedModel:
    """The model as its blocks, grids, refusals and card read it: with an R_u law, Ru_ohm at
    the law's R_max (the slowest relaxation, as surface's routed model); else itself."""
    return model if law is None else replace(model, Ru_ohm=float(law.r_max))


def _cell_describe(model: MixedModel, law, R_p: float) -> dict:
    """describe(model) with an R_u law and R_p named in the regime (model at its bound)."""
    out = describe(model)
    if law is not None:
        out["regime"] = out["regime"].replace(
            f"shared R_u = {model.Ru_ohm:.4g} Ω",
            f"shared R_u law {type(law).__name__} ({law.r_min:.4g}–{law.r_max:.4g} Ω)",
        )
    if R_p < math.inf:
        out["regime"] += f"; R_p = {R_p:.4g} Ω to ground"
    return out


def _cpe_or_capacitor(cpe, Cdl_F: float, wave: Waveform):
    """(Cdl_F, cpe) checked as engine.run's: α = 1 or Q = 0 is the capacitor C_dl = Q (cpe
    None); a CPE with C_dl, or under a pulse technique, is refused (staircases and steps
    are accepted)."""
    if cpe is None:
        return Cdl_F, None
    from .engine import CPE_PULSE_REFUSAL

    if not (math.isfinite(Cdl_F) and Cdl_F >= 0):  # before α = 1 overwrites it
        raise ValueError("C_dl must be finite and ≥ 0")

    Q, alpha = (float(x) for x in cpe)
    if not (math.isfinite(Q) and Q >= 0 and 0.5 <= alpha <= 1.0):
        raise ValueError("a CPE needs a finite Q ≥ 0 and 0.5 ≤ α ≤ 1")
    if Cdl_F > 0:
        raise ValueError("a CPE replaces C_dl: give one or the other")
    if alpha == 1.0 or Q == 0.0:
        return Q, None
    if wave.is_pulse:
        raise ValueError(CPE_PULSE_REFUSAL)
    return Cdl_F, (Q, alpha)


def _cpe_series(cpe, wave: Waveform, t_eval) -> CPELadderElement:
    """The CPE's ladder as the core's series element, resolved to the shortest output
    interval over the whole programme (as engine._run_cpe and surface.simulate build it)."""
    t_out = solution._output_times(wave, solution._programme(wave), t_eval)
    ladder = cpe_ladder(cpe[0], cpe[1], surface.duration(wave), surface._output_dt(t_out, wave))
    return CPELadderElement(ladder)


def _with_cpe(current, cpe, series, wave: Waveform, t) -> tuple[np.ndarray, dict]:
    """(total current, metadata "cpe") of a run with a CPE: behind R_u the ladder's current
    is already in the total (sampled, as C_dl·dE_eff/dt); at R_u = 0 Q·ψ_α is added."""
    from .engine import CPE_COLUMN_NOTE, CPE_LADDER_NOTE

    Q, alpha = cpe
    if series is None:
        return current + Q * surface._cpe_column(wave, t, alpha), {
            "Q": Q, "alpha": alpha, "form": CPE_COLUMN_NOTE}  # fmt: skip
    ladder = series.ladder
    return current, {"Q": Q, "alpha": alpha, "branches": ladder.n, "C_inf_F": ladder.c_inf,
                     "form": CPE_LADDER_NOTE}  # fmt: skip


def programme_refusal(
    model: MixedModel, area_m2: float | None = None, Cdl_F: float | None = None
) -> str | None:
    """Why mixed.simulate cannot run this model on a staircase, a step or chronocoulometry; None if
    it can (a layer, LawLayerBlock, runs them on the core). The layer's classes
    surface.programme_refusal refuses (a reversible couple behind R_u; at C_dl = 0 a feedback K past
    surface.STAIRCASE_MAX_K_CDL0, judged at the layer's reference amount, Γ_max if given) are
    refused here too: the same block runs them. A repulsive Frumkin layer never reaches this:
    MixedModel.validate refuses it on every technique (REPULSIVE_REFUSAL, not yet planned); a phase
    layer runs, flagged on constant legs (metadata "phase_constant_legs", _law_notes)."""
    if model.surface.tau_film_s is not None:
        # a film with loss to solution (FilmBlock): on the one film grid, but built for
        # sweeps (its grid and rate cap read the scan rate) and not measured on
        # programmes; surface films (D(θ) too) run programmes
        return (
            "a finite film in a mixed model runs ramps only for now (its film block, "
            "built for sweeps, is not measured on programmes): simulate or fit it as a CV/LSV"
        )
    lay = model.surface
    gamma = max(lay.Gamma_mol_cm2, model.Gamma_max_mol_cm2 or 0.0)
    return surface.programme_refusal(
        replace(lay, Ru_ohm=float(model.Ru_ohm), Gamma_mol_cm2=gamma), None, area_m2, Cdl_F
    )


def _simulate_programme(model, electrode, wave, t_eval, Cdl_F, numerics, cpe=None, law=None,
                        R_p=math.inf, sens_keys=None) -> MixedResult:  # fmt: skip
    """A staircase CV/LSV, a CA or chronocoulometry of a mixed model with a layer, on the
    core through engine._run_programme's rows, or an NPV, DPV or SWV through its
    pulse branch (each datum's parts observed as the datum is): `current` the
    total ("total": C_dl as a charge), `current_surface` the layer's own rows (q_B),
    `current_solution` the rest of the faradaic part; `charge` for chronocoulometry. A
    film is refused by name. A pulse has no profiles, γ or E_eff (its data are
    differences of samples). `cpe` = (Q, α < 1) in C_dl's place: behind R_u its
    ladder on the core's row, at R_u = 0 its closed form added to the total
    (engine._run_programme); `current_solution` stays faradaic. `law` and `R_p`: an R_u
    law (model.Ru_ohm then 0) and R_p, judged and built at the law's R_max."""
    from . import engine

    bound = _at_bound(model, law)
    area = engine.electrode_area_m2(electrode)  # A₀ by geometry: K ∝ A, judged at A₀
    # a CPE's C_∞ (or Q) > 0 is a capacitance on the row: judged as C_dl > 0, as surface's
    refusal = programme_refusal(bound, area, Cdl_F + (cpe[0] if cpe is not None else 0.0))
    if refusal:
        raise ValueError(f"{engine.technique_label(wave)} of this mixed model: {refusal}")
    surface.check_programme_times(wave, t_eval)
    spec = replace(model.solution, Ru_ohm=float(model.Ru_ohm))
    block = LawLayerBlock(bound, area, surface._compiled(wave))
    sim = engine._run_programme(spec, electrode, wave, t_eval, Cdl_F, numerics,
                                boundary=block, cpe=cpe, resistance=law,
                                R_p_ohm=R_p, **layers.sens_kwargs(block, sens_keys))  # fmt: skip
    i_lay = sim.current_boundary
    i_sol = None if bound.Ru_ohm > 0 else sim.current_faradaic - i_lay
    meta = {**_cell_describe(bound, law, R_p), "engine": "native", **sim.metadata,
            "technique": engine.technique_label(wave)}  # fmt: skip
    meta["assumptions"] = describe(bound)["assumptions"]
    c0 = {k: v[:, 0].copy() for k, v in sim.profiles.items()}
    gamma = None if sim.boundary_states is None else block.amounts(sim.boundary_states)
    _law_notes(model, block, gamma, wave, meta)
    return MixedResult(time=sim.time, potential=sim.potential, current=sim.current,
                       current_surface=i_lay, current_solution=i_sol,
                       gamma=gamma,
                       c_surface=c0, x=sim.x, profiles=sim.profiles,
                       potential_eff=sim.potential_eff, metadata=meta,
                       charge=sim.charge, sens=sim.sens)  # fmt: skip


def _law_notes(model: MixedModel, block: LawLayerBlock, gamma, wave, meta: dict) -> None:
    """The layer law's notes in a result's metadata: "phase_constant_legs" for a
    layer that can pass g = 2 on a programme with constant legs (as the layer alone);
    "phase_start" when a phase layer skipped the phase law's start rule; "exchange_activity" for an
    interacting layer with an exchange (Langmuir exchange rates, EXCHANGE_ACTIVITY_NOTE);
    "g_eff" (G_EFF_WARNING) when its amount grew past Γ_T, so its interaction past the
    entered g. `gamma`: Γ_j (t, states) in mol m⁻², None for a pulse."""
    lay = model.surface
    ramp = wave.technique != "CA" and wave.is_ramp  # a CV/LSV: no constant leg
    if not ramp and lay.has_interactions and g_eff_max(model) > surface.G_MAX:
        if any(leg.slope == 0 for leg in surface._compiled(wave).legs):
            meta["phase_constant_legs"] = surface.PHASE_CONSTANT_LEG_FLAG
    if block.d3_skipped:
        meta["phase_start"] = PHASE_EMPTIED_START_NOTE
    if not (lay.has_interactions and model.exchanges):
        return
    meta["exchange_activity"] = EXCHANGE_ACTIVITY_NOTE
    if not G_EFF_WARNING or gamma is None or not len(gamma):
        return
    sx = float(np.max(np.sum(gamma, axis=-1))) / block.gamma
    if sx > 1 + 1e-9:
        meta["g_eff"] = (
            f"the layer's amount grew to {sx:.4g} × its Gamma by uptake, and its Frumkin "
            f"interaction with it: g_eff = g·Σx reached {lay.g * sx:.4g} (entered "
            f"νGθ_T = {lay.g:.4g}; the coefficients act on fractions of Gamma)"
        )


def film_damkohler(model: MixedModel) -> list[float]:
    """Da per exchange of a film: k_des·τ for a release, k_dis·S₀·τ/Γ_T0 for a
    dissolution. Da ≪ 1: the film stays uniform against the loss; Da ≫ 1: the loss is
    limited by transport across the film."""
    tau = float(model.surface.tau_film_s)
    gam = model.surface.Gamma_mol_cm2 * MOL_CM2_TO_MOL_M2
    out = []
    for x in model.exchanges:
        if isinstance(x, Dissolution):
            out.append(x.k_dis_cm_s * 1e-2 * x.saturation_mM() * tau / gam)
        else:
            out.append(x.k_des_s * tau)
    return out


def _averaged(sim: solution.SimResult, wave: Waveform):
    """(total, block current, note) with the faradaic parts averaged over each output
    interval: Δq/Δt over surface._interval_average's bins, q from the engine's charge
    states. The rest of the total (C_dl·dE/dt, or behind R_u the reported current less
    i_F) stays sampled. One output time: the sampled currents and a note.

    The hook for a second block type (a film): q_B integrates the evaluate() current
    of whatever BoundaryBlock solution.simulate was given, so a block is averaged as soon
    as its current and dcur_* partials are right; electrons() and the pattern's
    flux_electrons serve the sampled path.
    """
    i_tot = surface._interval_average(sim.time, lambda tq: sim.charge_at(tq)[0], wave)
    if i_tot is None:
        return sim.current, sim.current_boundary, surface.SINGLE_TIME_NOTE
    i_blk = surface._interval_average(sim.time, lambda tq: sim.charge_at(tq)[1], wave)
    return sim.current - sim.current_faradaic + i_tot, i_blk, None


def _law(x: Exchange | Dissolution) -> str:
    """The exchange law in a few words, for the model card."""
    if isinstance(x, Dissolution):
        rep = ", reprecipitates" if x.reprecipitate else ""
        what = "Ksp" if x.kind == "ksp" else "solubility"
        return f"{what}-limited dissolution, S₀ = {x.saturation_mM():.3g} mM{rep}"
    return "release" if x.k_ads_M_s == 0 else "Langmuir"


def _langmuir_bv(lay: SurfaceModel) -> bool:
    """True for a plain Langmuir chain of Butler–Volmer couples."""
    return not (lay.has_interactions or lay.sigma_E0_V > 0 or lay.square is not None
                or any(c.marcus for c in lay.couples))  # fmt: skip


def _reached_layer(model: MixedModel) -> SurfaceModel:
    """The surface at the largest interaction the run can reach (g_eff_max): β, γ, λ, μ
    scaled by coverage_max, so describe() names the regime uptake takes it to.
    The surface itself otherwise."""
    lay = model.surface
    rho = coverage_max(model)
    if not lay.has_interactions or rho <= 1.0:
        return lay
    return replace(lay, beta=lay.beta * rho, gamma=lay.gamma * rho, lam=lay.lam * rho,
                   mu=lay.mu * rho)  # fmt: skip


def _law_assumptions(lay: SurfaceModel) -> list[str]:
    """The surface law's own assumptions (surface.describe), less what the mixed model
    states itself (constant Γ_T and the start, R_u, the averaged current)."""
    own = {a for part in ("common", "no_ohmic", "ohmic", "current")
           for a in surface.SURFACE_ASSUMPTIONS[part]}  # fmt: skip
    asm = surface.describe(replace(lay, Ru_ohm=0.0))["assumptions"]
    return [a for a in asm if a not in own]


def _law_citations(lay: SurfaceModel) -> dict:
    """References of the surface law beyond Laviron 1979 (MIXED_CITATIONS): Frumkin
    (Laviron 1974, Laviron & Roullier 1980; Scholz 2005 past g = 2), dispersion (Clark &
    Bowden 1997), the square (Laviron 1980), Marcus (Weber & Creager 1994)."""
    keys = []
    if lay.has_interactions:
        keys += ["laviron1974", "laviron_roullier1980"]
        if lay.g > surface.G_MAX:
            keys.append("scholz2005")
    if lay.sigma_E0_V > 0:
        keys.append("clark_bowden1997")
    if lay.square is not None:
        keys.append("laviron1980_square")
    if any(c.marcus for c in lay.couples):
        keys.append("weber_creager1994")
    return {k: surface.SURFACE_CITATIONS[k] for k in keys}


def describe(model: MixedModel) -> dict:
    """Regime, assumptions and references (model card for fits and manifests)."""
    xs = ", ".join(
        f"X{j}: S{x.state}⇌{x.species} ({_law(x)})" for j, x in enumerate(model.exchanges, 1)
    )
    lay = model.surface
    film = lay.tau_film_s is not None
    if film:
        bnd = "Nernstian" if lay.reversible else "Butler–Volmer"
        regime = (f"mixed: solution '{model.solution.name}' + finite film (Aoki 1983) of "
                  f"{len(lay.couples)} couple(s), τ = {lay.tau_film_s:.4g} s, {bnd} "
                  "boundary (Andrieux & Savéant 1980), exchange through its outer "
                  "face")  # fmt: skip
    elif _langmuir_bv(lay):
        regime = (f"mixed: solution '{model.solution.name}' + Langmuir layer of "
                  f"{len(lay.couples)} couple(s)")  # fmt: skip
    else:  # the surface's own regime (Frumkin, phase, dispersion, square, Marcus)
        reached = _reached_layer(model)
        law = surface.describe(replace(reached, Ru_ohm=0.0))["regime"]
        regime = (f"mixed: solution '{model.solution.name}' + layer of "
                  f"{len(lay.couples)} couple(s), {law}")  # fmt: skip
        if reached is not lay:
            regime += (f" (uptake takes g = {lay.g:.4g} to g_eff = {reached.g:.4g} at "
                       f"Γ_max)")  # fmt: skip
        if lay.sigma_E0_V > 0:
            regime += f", E0' dispersion σ = {lay.sigma_E0_V * 1e3:.3g} mV (Clark & Bowden 1997)"
    regime += f"; exchanges {xs}" if xs else "; no exchange (parallel channels)"
    if model.Ru_ohm > 0:
        regime += f"; shared R_u = {model.Ru_ohm:.4g} Ω (Roullier & Laviron 1983)"
    ohm = OHMIC_ASSUMPTIONS if model.Ru_ohm > 0 else NO_OHMIC_ASSUMPTIONS
    dis = any(isinstance(x, Dissolution) for x in model.exchanges)
    dis_lines = FILM_DISSOLUTION_ASSUMPTIONS if film else DISSOLUTION_ASSUMPTIONS
    refs = {**MIXED_CITATIONS, **(FILM_CITATIONS if film else {}),
            **(DISSOLUTION_CITATIONS if dis else {}),
            **({} if film else _law_citations(_reached_layer(model)))}  # fmt: skip
    if film:
        first = FILM_ASSUMPTIONS
    elif _langmuir_bv(lay):
        first = MIXED_ASSUMPTIONS[:1]
    else:
        first = [MIXED_LAW_ASSUMPTION, *_law_assumptions(_reached_layer(model))]
        if lay.has_interactions and model.exchanges:
            first.append(EXCHANGE_ACTIVITY_NOTE)
    rest = MIXED_ASSUMPTIONS[1:]
    if not film and not _langmuir_bv(lay):
        rest = [MIXED_ASSUMPTIONS[1], MIXED_LAW_START, *MIXED_ASSUMPTIONS[3:]]
    card = {
        "model": "mixed",
        "regime": regime,
        "assumptions": [
            *first,
            *rest,
            *(dis_lines if dis else []),
            *ohm,
            *solution.ASSUMPTIONS,
        ],
        "cite": [*refs],
        "references": refs,
    }
    if not film and lay.has_interactions and model.exchanges:
        # the flag simulate's metadata carries, on fit cards too
        card["exchange_activity"] = EXCHANGE_ACTIVITY_NOTE
    return card


def med_model(
    E0_1: float,
    Gamma0_mol_cm2: float,
    Gamma_max_mol_cm2: float,
    ks1_s: float = 100.0,
    K_M: float = 1.0,
    k_des_s: float = 1e7,
    D_cm2_s: float = 6.6e-6,
    alpha1: float = 0.5,
    E0_2: float = 0.44,
    k0_2_cm_s: float | None = 5e-3,
    alpha2: float = 0.5,
    Ru_ohm: float = 0.0,
) -> MixedModel:
    """Med⁰(s) ⇌ Med⁺(aq) + e⁻, then Med⁺ ⇌ Med²⁺ + e⁻ in solution (KISSA-1D's direct form
    is the fast-exchange limit, K = k_ads/k_des = β).

    The surface couple is S0 = Med⁰ ⇌ S1 = Med⁺(ads); X1 releases S1 to Med⁺(aq) at k_des
    and re-adsorbs it at k_ads = K·k_des onto free sites. k_des must outrun the back
    transfer ks·exp(αnf(E0' - E)) for that limit to hold: at ks = 100 s⁻¹ and 0.45 V below
    E0', 1e7 s⁻¹ is within 2e-3 of i_p of 1e6 and 5e-4 of 1e8 (1e5 is 1.6 % off).
    """
    from .mechanism import ElectronTransfer, SpeciesSpec

    sol = MechanismSpec(
        name="Med+/Med2+",
        species=(SpeciesSpec("Med+", D_cm2_s, 0.0), SpeciesSpec("Med2+", D_cm2_s, 0.0)),
        transfers=(ElectronTransfer("Med2+", "Med+", E0_2, 1, k0_2_cm_s, alpha2),),
    )
    lay = SurfaceModel(couples=(surface.SurfaceCouple(E0=E0_1, ks_s=ks1_s, alpha=alpha1),),
                       Gamma_mol_cm2=Gamma0_mol_cm2)  # fmt: skip
    ex = (Exchange(1, "Med+", K_M * k_des_s, k_des_s),)
    return MixedModel(sol, lay, ex, Gamma_max_mol_cm2, Ru_ohm)


__all__ = [
    "DISSOLUTION_ASSUMPTIONS",
    "DISSOLUTION_CITATIONS",
    "FILM_ASSUMPTIONS",
    "FILM_CITATIONS",
    "FILM_DISSOLUTION_ASSUMPTIONS",
    "MIXED_ASSUMPTIONS",
    "MIXED_CITATIONS",
    "FILM_FORM_NOTE",
    "DevFilmBlock",
    "Dissolution",
    "Exchange",
    "FilmBlock",
    "LawLayerBlock",
    "MixedModel",
    "MixedResult",
    "describe",
    "film_damkohler",
    "film_form",
    "make_film_block",
    "programme_refusal",
    "simulate",
    "med_model",
]
