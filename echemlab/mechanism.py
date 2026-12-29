"""
mechanism.py — general reaction mechanisms in lab units, with an optional pH layer.

A mechanism is a set of named species, electron transfers between pairs of them, and
homogeneous chemical steps. E, EC, EC', ECE, EE, DISP, and proton-coupled
schemes (e.g. dopamine) are all instances. The simple E/EC/EC' mode of the app is
converted to this form by `from_chemistry`, so the engine has one path to Soft Potato.

pH layer (buffered solution, protonation equilibria fast):
- an electron transfer with m protons per n electrons has
  E0'(pH) = E0 - (ln10·RT/F)·(m/n)·(pH - pH_ref), i.e. -59 mV/pH·(m/n) at 25 °C;
  E0 is the value at pH_ref. The slope is linear only between the pKa of Ox and of Red
  (oxidised form deprotonated above pKa Ox, reduced form protonated below pKa Red); a
  transfer may declare them (`pKa_ox`, `pKa_red`) as its validity range, which is never
  used in the calculation: `pH_range_warnings` names a pH outside it.
- a chemical step that only the base (or acid) form of a reactant can undergo runs at
  k_eff = k·f, with f = 1/(1 + 10^(pKa - pH)) for the base form, 1 - f for the acid.
Both are single-pKa, single-slope approximations: outside them (several pKa in range,
slow proton transfer) an explicit square scheme with protonated species is needed:
- a `protonation` step, base + H⁺ ⇌ acid, has k (M⁻¹ s⁻¹, protonation by H⁺) and pKa;
  at a pH it runs as a reversible step with k_f = k·[H⁺] = k·10^(-pH) and
  k_b = k·Ka = k·10^(-pKa), so K = k_f/k_b = 10^(pKa - pH) moves with the pH. The bulk
  of each acid/base family is redistributed to its equilibrium at that pH (the total
  given in the species table is kept), because a buffered solution starts equilibrated.
- two couples X/Y and HX/HY (n e⁻ each, no H⁺ of their own) joined by the protonations
  X ⇌ HX and Y ⇌ HY form a square, whose free-energy cycle fixes one constant:
  E0(HX/HY) - E0(X/Y) = (ln10·RT/nF)·(pKa(HY) - pKa(HX)) (the γ² = Ka2/Ka1 of Laviron,
  J. Electroanal. Chem. 109 (1980) 57, eq. 30, https://doi.org/10.1016/S0022-0728(80)80106-9).
  Leave one pKa of the square empty
  (None) and it is derived; giving all four and breaking the cycle is refused, since it
  would drive a perpetual current around the square.

Values left as NaN are "to be filled in": `validate` names each one, so a template can
carry the structure of a mechanism without inventing its constants.

Inputs:  dataclasses built by the app, a template or a YAML config.
Outputs: validated, pH-resolved MechanismSpec consumed by engine.py; named fittable
         parameters (`param_keys`, `get`, `with_value`) consumed by fit.py.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, replace

from . import reference as refel
from .params import Chemistry
from .surface import MARCUS_LAMBDA_RANGE_EV, SURFACE_BOUNDS

T_25C_K = 298.15
F_RT_25C = 96485.33212 / (8.314462618 * T_25C_K)  # 1/V; ln10/F_RT = 59.16 mV


def f_at(T_K: float) -> float:
    """F/RT (1/V) at T_K, with the CODATA constants of F_RT_25C."""
    return 96485.33212 / (8.314462618 * T_K)


M_TO_MOL_M3 = 1e3  # 1 M = 1000 mol/m³: second-order k in M⁻¹s⁻¹ -> m³ mol⁻¹ s⁻¹ is ×1e-3

# kind -> (number of reactants, allowed numbers of products, uses kb)
CHEMICAL_KINDS = {
    "first_order": (1, (0, 1), False),  # A -> B (or -> inactive)
    "reversible": (1, (1,), True),  # A <-> B
    # A + B -> C (k in M⁻¹ s⁻¹); also two products (A + B -> C + D, A + C -> 2 B)
    # (the retired Soft Potato engine took neither)
    "second_order": (2, (0, 1, 2), False),
    "dimerization": (1, (0, 1), False),  # 2A -> A2 (k in M⁻¹ s⁻¹)
    "disproportionation": (1, (2,), False),  # 2B -> A + C (k in M⁻¹ s⁻¹)
    "protonation": (1, (1,), False),  # base + H⁺ ⇌ acid (k in M⁻¹ s⁻¹; k_b from pKa)
}
SECOND_ORDER_KINDS = {"second_order", "dimerization", "disproportionation"}


def reversible_second_order(c) -> bool:
    """A second-order step with a reverse rate k_b (native engine only): k_b in
    M^(1−p) s⁻¹, p the number of products counted with repetition (A + C ⇌ 2 B: M⁻¹ s⁻¹)."""
    return c.kind in SECOND_ORDER_KINDS and c.kb is not None


# Steps that may be marked fast and lumped as equilibria (lumping.py): first-order
# equilibria only; a second-order equilibrium (EC') does not lump into one species.
FAST_KINDS = {"reversible", "protonation"}
# Appended to a lumping refusal that the equilibrium rows would run: the option
# that runs it, as fit.yaml and the app name it
ALGEBRAIC_HINT = (
    " (lumping cannot reduce this; it runs with the fast steps as algebraic rows: "
    "numerics.equilibrium 'algebraic', in the app Numerics → Fast equilibria)"
)
# A square whose four constants are all given must close to within this (V): a rounding
# margin, not a physical tolerance; any real mismatch means leaving one pKa empty.
CYCLE_TOL_V = 1e-6
# pH and pKa accepted wherever they enter 10**x (protonation rates, bulk split): far
# beyond any aqueous or surface value, and 10**±40 times k ≤ 1e10 stays representable
# (a wider range lets pH = -400 pass validate and overflow 10**400).
PH_RANGE = (-20.0, 40.0)


@dataclass(frozen=True)
class SpeciesSpec:
    """A diffusing species: name, D (cm²/s) and bulk concentration (mM)."""

    name: str
    D_cm2_s: float = math.nan
    c_mM: float = 0.0


@dataclass(frozen=True)
class ElectronTransfer:
    """ox + n e⁻ (+ m H⁺) ⇌ red at the electrode; k0 None means reversible."""

    ox: str
    red: str
    E0: float = math.nan  # V, at pH_ref when protons > 0
    n: int = 1
    k0_cm_s: float | None = None
    alpha: float = 0.5  # Butler–Volmer only; unused with Marcus kinetics
    protons: int = 0
    # Reorganisation energy, eV: a number selects Marcus–Hush–Chidsey kinetics (the rate of
    # surface.marcus_log_kred, Weber & Creager 1994) instead of Butler–Volmer; needs k0.
    lambda_eV: float | None = None
    # Validity range of the linear pH dependence of E0: pKa of the oxidised form (a
    # lower bound) and of the reduced form (an upper bound). Warnings only, never used in
    # the calculation; None (or NaN) = not given. A known pair is better written as a
    # square scheme.
    pKa_ox: float | None = None
    pKa_red: float | None = None

    @property
    def marcus(self) -> bool:
        """True when this transfer uses Marcus–Hush–Chidsey kinetics."""
        return self.lambda_eV is not None


@dataclass(frozen=True)
class ChemicalStep:
    """Homogeneous step; k in s⁻¹ (first order) or M⁻¹ s⁻¹ (second order)."""

    kind: str
    reactants: tuple[str, ...]
    products: tuple[str, ...] = ()
    k: float = math.nan
    kb: float | None = None  # reversible only, s⁻¹
    # Gate the rate by the acid/base fraction of the reactant; for a protonation step,
    # the pKa of its acid (None: derived from the square it closes).
    pKa: float | None = None
    active_form: str = "base"  # "base" or "acid": the form that reacts
    # A reversible or protonation step marked fast is lumped as an equilibrium
    # (lumping.py): its forms become one species split by K, and its k is not fittable.
    fast: bool = False


@dataclass(frozen=True)
class MechanismSpec:
    """A complete mechanism; pH is the solution pH, pH_ref the pH the E0 values refer to."""

    name: str
    species: tuple[SpeciesSpec, ...]
    transfers: tuple[ElectronTransfer, ...]
    chemistry: tuple[ChemicalStep, ...] = ()
    pH: float | None = None
    pH_ref: float = 0.0
    notes: str = ""
    # Uncompensated resistance, Ω (a cell property, kept here so it travels with the model
    # into fits, fit.yaml and manifests, as surface.SurfaceModel.Ru_ohm); 0 = none.
    Ru_ohm: float = 0.0
    # Reference electrode the potentials are against (reference.py): None = not
    # declared. With RHE, at_pH adds the RHE term (E⁰ refers to RHE at pH_ref, a run to RHE
    # at its own pH); any other name only labels.
    reference: str | None = None
    # Temperature, K, uniform and fixed during a run. It enters only f = F/RT (Nernst,
    # Butler–Volmer, Marcus–Hush–Chidsey, the pH slope, ln K of an E⁰ in a cycle); every
    # other parameter (D, k⁰, E⁰, α, λ, k, pKa) is the user's value at this temperature.
    T_K: float = T_25C_K

    @property
    def f(self) -> float:
        """F/RT at the mechanism's temperature, 1/V."""
        return f_at(self.T_K)

    # ------------------------------------------------------------------ checks
    @property
    def pH_dependent(self) -> bool:
        """True when any step needs a pH to be resolved."""
        return any(t.protons for t in self.transfers) or any(
            c.pKa is not None or c.kind == "protonation" for c in self.chemistry
        )

    def missing(self) -> list[str]:
        """Parameters still to be filled in (NaN), by their fittable key."""
        out = [f"D.{s.name}" for s in self.species if _nan(s.D_cm2_s)]
        for i, t in enumerate(self.transfers, 1):
            if _nan(t.E0):
                out.append(f"ET{i}.E0")
            if t.k0_cm_s is not None and _nan(t.k0_cm_s):
                out.append(f"ET{i}.k0")
            # Kinetics chosen but its own constant empty (the builder's kinetics column):
            # Butler–Volmer needs α, Marcus–Hush–Chidsey λ. An empty λ is missing,
            # never a silent switch to Butler–Volmer.
            if t.k0_cm_s is not None and not t.marcus and _nan(t.alpha):
                out.append(f"ET{i}.alpha")
            if t.marcus and _nan(t.lambda_eV):
                out.append(f"ET{i}.lambda_eV")
        for i, c in enumerate(self.chemistry, 1):
            if _nan(c.k):
                out.append(f"C{i}.k")
            if (c.kind == "reversible" and (c.kb is None or _nan(c.kb))) or (
                reversible_second_order(c) and _nan(c.kb)
            ):
                out.append(f"C{i}.kb")
            if c.pKa is not None and _nan(c.pKa):
                out.append(f"C{i}.pKa")
            elif c.kind == "protonation" and c.pKa is None:
                if self.cycle_pKa(i - 1) is None:
                    out.append(f"C{i}.pKa")  # empty, and no cycle to derive it from
        return out

    def validate(self, equilibrium: str = "lumped") -> None:
        """Raise ValueError naming every structural problem or missing value; `equilibrium`
        as problems() takes it."""
        problems = self.problems(equilibrium=equilibrium)
        if problems:
            raise ValueError(f"mechanism '{self.name}': " + "; ".join(problems))

    def problems(self, include_missing: bool = True, equilibrium: str = "lumped") -> list[str]:
        """Every structural problem, and (include_missing) the 'fill in: ...' list of
        missing values; validate() raises on them. The builder asks without the missing
        values, which it shows as a readable checklist instead (tables.checklist).

        `equilibrium` (params.EQUILIBRIA, the run's Numerics.equilibrium) is how the
        steps marked fast will run: "lumped" checks that lumping can reduce them, and a
        refusal the equilibrium rows would run names that option; "algebraic" checks the
        rows instead (network.equilibrium_refusal), not lumping."""
        if equilibrium not in ("lumped", "algebraic"):
            raise ValueError("equilibrium must be one of lumped, algebraic")
        names = [s.name for s in self.species]
        problems = []
        if len(set(names)) != len(names):
            problems.append("species names must be unique")
        if not self.transfers:
            problems.append("at least one electron transfer is needed")
        known = set(names)
        for i, t in enumerate(self.transfers, 1):
            for ref in (t.ox, t.red):
                if ref not in known:
                    problems.append(f"ET{i}: unknown species '{ref}'")
            if t.ox == t.red:
                problems.append(f"ET{i}: ox and red must differ")
            if t.n < 1:
                problems.append(f"ET{i}: n must be ≥ 1")
            # A Nernstian transfer runs at α 0.5 whatever the field holds (solution.py,
            # engine.py), so its α is not checked. Marcus has no α in
            # its rate, but lumping's path choice still reads it: it must stay a number in
            # (0, 1). An empty Butler–Volmer α is missing (missing()), not out of range.
            bv_draft = t.k0_cm_s is not None and not t.marcus and _nan(t.alpha)
            if t.k0_cm_s is not None and not bv_draft and not 0 < t.alpha < 1:
                problems.append(f"ET{i}: alpha must lie in (0, 1)")
            if t.marcus:
                problems += _marcus_problems(i, t)
            for label, pk in (("pKa Ox", t.pKa_ox), ("pKa Red", t.pKa_red)):
                if pk is None or _nan(pk):
                    continue  # optional: empty is no bound
                if isinstance(pk, bool) or not isinstance(pk, numbers.Real):
                    problems.append(f"ET{i}: {label} must be a number or empty, not {pk!r}")
                elif not PH_RANGE[0] <= pk <= PH_RANGE[1]:
                    problems.append(f"ET{i}: {label} must lie in [{PH_RANGE[0]:g}, "
                                    f"{PH_RANGE[1]:g}]")  # fmt: skip
        for i, c in enumerate(self.chemistry, 1):
            if c.kind not in CHEMICAL_KINDS:
                problems.append(f"C{i}: unknown kind '{c.kind}', use {sorted(CHEMICAL_KINDS)}")
                continue
            n_r, n_p, _ = CHEMICAL_KINDS[c.kind]
            if len(c.reactants) != n_r or len(c.products) not in n_p:
                problems.append(
                    f"C{i} ({c.kind}): needs {n_r} reactant(s) and {' or '.join(map(str, n_p))} "
                    f"product(s), got {len(c.reactants)} and {len(c.products)}"
                )
            for ref in (*c.reactants, *c.products):
                if ref not in known:
                    problems.append(f"C{i}: unknown species '{ref}'")
            if c.active_form not in ("base", "acid"):
                problems.append(f"C{i}: active_form must be 'base' or 'acid'")
            if c.kind == "protonation" and c.reactants == c.products:
                problems.append(f"C{i}: base and acid must differ")
            if reversible_second_order(c) and not c.products:
                # a reverse rate of order 0 (k_b in M s⁻¹) is not modelled
                problems.append(f"C{i}: a reverse rate k_b needs products")
            if c.fast and c.kind in SECOND_ORDER_KINDS:
                # a reversible second-order step is held at equilibrium by an algebraic
                # row; it never lumps into one species
                if not reversible_second_order(c):
                    problems.append(f"C{i}: a second-order step marked fast (an equilibrium) "
                                    "needs a k_b")  # fmt: skip
                elif equilibrium != "algebraic":
                    problems.append(f"C{i}: a fast second-order equilibrium does not lump into "
                                    f"one species{ALGEBRAIC_HINT}")  # fmt: skip
            elif c.fast and c.kind not in FAST_KINDS:
                problems.append(f"C{i}: only reversible and protonation steps can be marked "
                                f"fast (an equilibrium), not '{c.kind}'")  # fmt: skip
            # NaN is "not filled in yet" (missing() reports it); a value must be a rate.
            # A negative k used to reach Soft Potato unchecked.
            for label, k in (("k", c.k), ("kb", c.kb)):
                if k is not None and not _nan(k) and not (math.isfinite(k) and k >= 0):
                    problems.append(f"C{i}: {label} must be finite and ≥ 0")
        problems += self._cycle_problems()
        if all(s.c_mM == 0 for s in self.species):
            problems.append("no species has a bulk concentration")
        if any(s.c_mM < 0 for s in self.species):
            problems.append("concentrations cannot be negative")
        if self.pH_dependent and self.pH is None:
            problems.append("this mechanism depends on pH: set a pH")
        lo, hi = PH_RANGE
        if self.pH is not None and not lo <= self.pH <= hi:
            problems.append(f"pH must lie in [{lo:g}, {hi:g}]")
        for i, c in enumerate(self.chemistry, 1):
            if c.pKa is not None and not _nan(c.pKa) and not lo <= c.pKa <= hi:
                problems.append(f"C{i}: pKa must lie in [{lo:g}, {hi:g}]")
        ru = self.Ru_ohm
        if isinstance(ru, bool) or not isinstance(ru, numbers.Real):  # numpy scalars are Real
            problems.append("Ru must be a number (Ω)")
        elif not (math.isfinite(ru) and ru >= 0):
            problems.append("Ru must be finite and ≥ 0 Ω")
        tk = self.T_K
        if isinstance(tk, bool) or not isinstance(tk, numbers.Real):
            problems.append("T must be a number (K)")
        elif not (math.isfinite(tk) and tk > 0):
            problems.append("T must be finite and > 0 K")
        missing = self.missing()
        if missing and include_missing:
            problems.append("fill in: " + ", ".join(missing))
        if not problems and not missing and any(c.fast for c in self.chemistry):
            from .lumping import reduce  # lumping imports this module
            from .network import equilibrium_refusal

            resolved = self.at_pH()
            if equilibrium == "algebraic":  # the rows hold the fast steps: no lumping
                refusal = equilibrium_refusal(resolved)
                if refusal:
                    problems.append(f"{refusal} (fast equilibria as algebraic rows)")
            else:
                try:  # the lumped model must exist: closed squares, mergeable transfers
                    reduce(resolved)
                except ValueError as exc:
                    hint = "" if equilibrium_refusal(resolved) else ALGEBRAIC_HINT
                    problems.append(str(exc) + hint)
        return problems

    def pH_range_warnings(self, pH: float | None = None) -> list[str]:
        """Transfers whose linear pH dependence is used outside their declared pKa range at
        `pH` (default: this mechanism's pH); [] without a pH or without bounds.

        pKa Ox is a lower bound, pKa Red an upper one; each warns on its own side only, and
        a pair with pKa Ox ≥ pKa Red is named as inverted. Never blocks a run.
        """
        pH = self.pH if pH is None else pH
        out = []
        for i, t in enumerate(self.transfers, 1):
            lo, hi = _bound(t.pKa_ox), _bound(t.pKa_red)
            if lo is not None and hi is not None and lo >= hi:
                out.append(f"ET{i}: pKa Ox {lo:g} ≥ pKa Red {hi:g}: no pH lies inside this "
                           "range; check the two values")  # fmt: skip
            if pH is None or isinstance(pH, bool) or not isinstance(pH, numbers.Real):
                continue
            bounds = " – ".join(
                f"{label} {x:g}" for label, x in (("pKa Ox", lo), ("pKa Red", hi)) if x is not None
            )
            if lo is not None and pH < lo:
                out.append(f"ET{i}: linear pH dependence assumed outside pKa ({bounds}): pH "
                           f"{pH:g} is below pKa Ox")  # fmt: skip
            if hi is not None and pH > hi:
                out.append(f"ET{i}: linear pH dependence assumed outside pKa ({bounds}): pH "
                           f"{pH:g} is above pKa Red")  # fmt: skip
        return out

    # ------------------------------------------------------------------ cycles
    def _cycle_report(self):
        """Wegscheider analysis of this mechanism's network (network.wegscheider): every
        thermodynamic cycle (E⁰, pKa and K alike, e⁻ and H⁺ counted), the empty pKa it
        derives, and the given constants that cannot move alone."""
        if self.unresolved is not self:  # judged on the network before resolution
            return self.unresolved._cycle_report()
        from .network import from_mechanism, wegscheider

        return wegscheider(*from_mechanism(self))

    def cycle_pKa(self, i: int) -> float | None:
        """pKa of protonation step i (0-based): given, or derived from the thermodynamic
        cycles it closes (NaN while a value it needs is still to fill in); None when it is
        empty and no cycle fixes it."""
        c = self.chemistry[i]
        if c.pKa is not None:
            return c.pKa
        return self._cycle_report().derived.get(f"C{i + 1}.pKa")

    def _cycle_problems(self) -> list[str]:
        """Cycles whose given constants disagree, and loops of reversible steps that take
        up H⁺ at every turn (no equilibrium bulk)."""
        if self.unresolved is not self:  # judged on the network before resolution
            return self.unresolved._cycle_problems()
        from .network import from_mechanism, reversible_loops

        problems = list(self._cycle_report().problems)
        problems += reversible_loops(from_mechanism(self)[0])
        return problems

    def network_warnings(self) -> list[str]:
        """The reaction network's compiler warnings (network.Compiled.warnings: no positive
        conservation law, illegal loops, a loop the check could not finish, duplicates, a
        non-stationary bulk); never a refusal. Display and provenance only: nothing a run
        computes reads them.

        The structure is judged on the network before pH resolution, as its cycles are
        (with H⁺ counted, A + H⁺ ⇌ AH beside AH → A is no loop, as EC′ is none), but on
        the bulk the run starts from: at_pH's, every reversible step at equilibrium
        (solution.simulate starts there), so a step fed by a reversible one is seen to
        run in the bulk. A mechanism with no such bulk (no pH set, loop
        constants that disagree) is judged on its typed bulk; the run refuses it anyway.
        [] when the network does not compile (problems() says why); an error while the
        warnings themselves are computed propagates."""
        from .network import compile_network, from_mechanism

        src = self.unresolved
        try:
            species = (self if self is not src else src.at_pH()).species
        except ValueError:
            species = src.species
        try:
            compiled = compile_network(*from_mechanism(replace(src, species=species)),
                                       check_cycles=False)  # fmt: skip
        except ValueError:
            return []
        return list(compiled.warnings)

    # ------------------------------------------------------------------ pH
    def at_pH(self, pH: float | None = None) -> MechanismSpec:
        """Copy with E0 and k replaced by their values at this pH (default: self.pH).

        The copy remembers the mechanism it came from (`unresolved`): resolving it again at
        its own pH returns it unchanged, at another pH resolves the original, and its
        cycles are judged on the original network, where the H⁺ are still counted (a
        resolved copy's H⁺ reservoir can close a loop that was no cycle)."""
        if self.unresolved is not self:
            if pH is None or pH == self.pH:
                return self
            return self.unresolved.at_pH(pH)
        pH = self.pH if pH is None else pH
        if not self.pH_dependent:
            return _resolved(self, _equilibrated(self, self))
        if pH is None:
            raise ValueError(f"mechanism '{self.name}' depends on pH: set a pH")
        slope = math.log(10) / self.f  # V per pH unit per proton/electron, 59.16 mV at 25 °C
        # Against RHE the frame itself moves +slope per pH: E⁰ is typed vs RHE at
        # pH_ref and the run's potentials vs RHE at its pH. One term beside the pH layer's,
        # each applied once: m = n stays put vs RHE, the slope is slope·(1 - m/n).
        rhe = slope if refel.is_rhe(self.reference) else 0.0
        transfers = tuple(
            replace(
                t, E0=t.E0 + (rhe - slope * (t.protons / t.n)) * (pH - self.pH_ref), protons=0
            )  # fmt: skip
            for t in self.transfers
        )
        derived = self._cycle_report().derived
        pKas = {i: c.pKa if c.pKa is not None else derived.get(f"C{i + 1}.pKa")
                for i, c in enumerate(self.chemistry) if c.kind == "protonation"}  # fmt: skip
        chemistry = []
        for i, c in enumerate(self.chemistry):
            if c.kind == "protonation":
                # base + H⁺ ⇌ acid at a buffered [H⁺] = 10^-pH M: pseudo-first order.
                kf = c.k * 10.0 ** (-pH)
                kb = c.k * 10.0 ** (-pKas[i])  # k_b = k·Ka, so k_f/k_b = 10^(pKa - pH)
                chemistry.append(
                    ChemicalStep("reversible", c.reactants, c.products, kf, kb=kb, fast=c.fast)
                )
                continue
            if c.pKa is None:
                chemistry.append(c)
                continue
            f = _gate_fraction(c, pH)
            kb = None if c.kb is None else c.kb * f
            chemistry.append(replace(c, k=c.k * f, kb=kb, pKa=None))
        resolved = replace(self, transfers=transfers, chemistry=tuple(chemistry), pH=pH)
        # The bulk from the unresolved network at this pH: a protonation keeps its K from
        # the pKa even when its rate constant is 0 (frozen equilibria).
        # The original as resolved: at this pH, each empty pKa written in as its cycle
        # derived it (the resolved k_b carries it, so an edit of the copy that moves an E⁰
        # alone must open that cycle, not re-derive the pKa).
        written = tuple(replace(c, pKa=pKas[i]) if c.kind == "protonation" and c.pKa is None
                        else c for i, c in enumerate(self.chemistry))  # fmt: skip
        source = replace(self, chemistry=written, pH=pH)
        return _resolved(source, _equilibrated(source, resolved))

    @property
    def unresolved(self) -> MechanismSpec:
        """The mechanism this copy was resolved from by at_pH (at the copy's pH, derived pKa
        written in); self when it is no resolved copy. Kept outside the dataclass fields
        (not compared, not saved). with_value and with_bulk carry it, changed alike; any
        other replace() of the copy makes a new mechanism, judged on its own."""
        return self.__dict__.get("_unresolved", self)

    # ------------------------------------------------------------------ parameters
    def param_keys(self, equilibrium: str = "lumped") -> list[str]:
        """Every parameter that can be fitted, as 'D.<sp>', 'D.all', 'ET1.E0', 'C1.k'...

        `equilibrium` as problems() takes it: on "algebraic" nothing is merged, so the keys
        lumping's merges lock (lumping.merged_locked_keys) stay free."""
        keys = ["D.all"] + [f"D.{s.name}" for s in self.species]
        for i, t in enumerate(self.transfers, 1):
            keys.append(f"ET{i}.E0")
            if t.k0_cm_s is not None:
                # Marcus has no α: its symmetry is fixed and λ sets the curvature
                keys += [f"ET{i}.k0", f"ET{i}.lambda_eV" if t.marcus else f"ET{i}.alpha"]
        for i, c in enumerate(self.chemistry, 1):
            # A lumped (fast) step acts only through K: its rates are not fittable, but a
            # pKa, which sets K, is.
            if not c.fast:
                keys.append(f"C{i}.k")
            if (c.kind == "reversible" or reversible_second_order(c)) and not c.fast:
                keys.append(f"C{i}.kb")
            if c.pKa is not None:
                keys.append(f"C{i}.pKa")
        # A square whose four constants are all given cannot move one of them without
        # opening the cycle (validate refuses, and a fit would abort on its first step).
        # Leave one pKa empty to fit them.
        if self.Ru_ohm > 0:  # start from a measured R_u > 0 to fit it
            keys.append("S.Ru_ohm")
        locked = self._locked_cycle_keys()
        if equilibrium != "algebraic" and any(c.fast for c in self.chemistry):
            from .lumping import merged_locked_keys  # lumping imports this module

            locked |= merged_locked_keys(self)
        return [k for k in keys if k not in locked]

    def _locked_cycle_keys(self) -> set[str]:
        """E0, pKa and k keys that cannot move alone without opening a thermodynamic
        cycle (all its constants given, none left empty to absorb the change)."""
        try:
            return set(self._cycle_report().locked)
        except (TypeError, ValueError):  # a draft value that is not a number
            return set()

    def get(self, key: str) -> float:
        """Current value of a parameter key."""
        kind, _, attr = key.partition(".")
        if kind == "D":
            if attr == "all":
                return self.species[0].D_cm2_s
            return _by_name(self.species, attr).D_cm2_s
        if kind == "S":
            if attr == "c_mM":
                return self.analyte_mM()
            return {"Ru_ohm": self.Ru_ohm}[attr]
        obj = self._step(kind)
        return getattr(obj, ATTR[attr])

    def with_value(self, key: str, value: float) -> MechanismSpec:
        """Copy with one parameter changed; a resolved copy keeps its original with the
        same change (_on_original), so the fit's trial values are judged on it."""
        out = self._with_value(key, value)
        if self.unresolved is not self:
            _resolved(_on_original(self, key, value), out)
        return out

    def with_bulk(self, name: str, c_mM: float) -> MechanismSpec:
        """Copy with the bulk concentration of one species changed (a concentration
        series); a resolved copy keeps its original with the same change."""

        def bulk(spec):
            return replace(spec, species=tuple(replace(s, c_mM=c_mM) if s.name == name else s
                                               for s in spec.species))  # fmt: skip

        out = bulk(self)
        src = self.unresolved
        if src is not self:  # the edited copy's whole bulk: its conserved totals, not the
            # original's typed bulk with one species set
            _resolved(replace(src, species=tuple(replace(s, c_mM=o.c_mM)
                                                 for s, o in zip(src.species, out.species))),
                      out)  # fmt: skip
        return out

    def _with_value(self, key: str, value: float) -> MechanismSpec:
        """Copy with one parameter changed (no provenance)."""
        kind, _, attr = key.partition(".")
        if kind == "D":
            species = tuple(
                replace(s, D_cm2_s=value) if attr in ("all", s.name) else s for s in self.species
            )
            return replace(self, species=species)
        if kind == "S":
            if attr == "c_mM":
                # every species present in the bulk scales with the analyte: their ratios
                # are a property of the solution as made up, the dilution is what is fitted
                f = float(value) / self.analyte_mM()
                return replace(self, species=tuple(replace(s, c_mM=s.c_mM * f)
                                                   for s in self.species))  # fmt: skip
            return replace(self, **{{"Ru_ohm": "Ru_ohm"}[attr]: float(value)})
        idx = int(kind[2:] if kind.startswith("ET") else kind[1:]) - 1
        if kind.startswith("ET"):
            steps = list(self.transfers)
            steps[idx] = replace(steps[idx], **{ATTR[attr]: value})
            return replace(self, transfers=tuple(steps))
        steps = list(self.chemistry)
        steps[idx] = replace(steps[idx], **{ATTR[attr]: value})
        return replace(self, chemistry=tuple(steps))

    def analyte_mM(self) -> float:
        """Bulk concentration of the first species present (mM), the one S.c_mM fits; NaN
        when no species is present in the bulk."""
        return next((s.c_mM for s in self.species if s.c_mM > 0), math.nan)

    def _step(self, kind: str):
        """ElectronTransfer or ChemicalStep from 'ET2' / 'C1'."""
        if kind.startswith("ET"):
            return self.transfers[int(kind[2:]) - 1]
        if kind.startswith("C"):
            return self.chemistry[int(kind[1:]) - 1]
        raise KeyError(kind)


ATTR = {
    "E0": "E0",
    "k0": "k0_cm_s",
    "alpha": "alpha",
    "lambda_eV": "lambda_eV",
    "k": "k",
    "kb": "kb",
    "pKa": "pKa",
}

# attribute -> (log-scaled?, lower, upper) in lab units, for the optimiser.
BOUNDS = {
    # cm²/s. Upper: H⁺ in water (~9e-5) is the fastest species in a liquid electrolyte, so
    # 1e-4 leaves margin; anything above is a scaling error (area, concentration) that the
    # fit should report at the bound, not absorb into D. Lower: proteins, nanoparticles
    # and most ionic liquids sit at 1e-6 to 1e-8.
    "D": (True, 1e-8, 1e-4),
    "E0": (False, -3.0, 3.0),
    "k0": (True, 1e-7, 10.0),
    "alpha": (False, 0.05, 0.95),
    "lambda_eV": SURFACE_BOUNDS["lambda_eV"],  # eV, the same range as on the surface
    "k": (True, 1e-4, 1e10),
    "kb": (True, 1e-4, 1e10),
    "pKa": (False, 0.0, 14.0),
    "Ru_ohm": (True, 1e-3, 1e6),  # Ω, as surface.SURFACE_BOUNDS
    # mM, bulk concentration of the analyte (S.c_mM): from trace to a saturated solution.
    "c_mM": (True, 1e-6, 1e4),
}


def bounds_for(key: str) -> tuple[bool, float, float]:
    """(log-scaled, lower, upper) for a parameter key."""
    kind, _, attr = key.partition(".")
    return BOUNDS["D" if kind == "D" else attr]


def _marcus_problems(i: int, t: ElectronTransfer) -> list[str]:
    """What stops transfer ET{i} from using Marcus–Hush–Chidsey kinetics."""
    lo, hi = MARCUS_LAMBDA_RANGE_EV
    lam = t.lambda_eV
    if isinstance(lam, bool) or not isinstance(lam, numbers.Real):
        return [f"ET{i}: lambda_eV must be a number (or empty for Butler–Volmer)"]
    problems = []
    if not _nan(lam) and not lo <= lam <= hi:  # NaN: still to fill in (missing())
        problems.append(f"ET{i}: lambda_eV must lie in [{lo}, {hi}] eV")
    if t.k0_cm_s is None:
        problems.append(f"ET{i}: Marcus kinetics needs a finite k0 (not reversible)")
    if t.n != 1:
        # Weber & Creager's eqs. (1A)-(1B) are for one electron; a concerted n-electron
        # Marcus rate is not the same integral.
        problems.append(f"ET{i}: Marcus kinetics is defined for n = 1 only")
    return problems


def _bound(x) -> float | None:
    """A transfer's optional pKa bound as a float; None when empty, NaN or not a number
    (problems() reports the last)."""
    if x is None or isinstance(x, bool) or not isinstance(x, numbers.Real) or _nan(x):
        return None
    return float(x)


def _nan(x) -> bool:
    """True for NaN floats (and None where a value is required)."""
    return x is None or (isinstance(x, float) and math.isnan(x))


def _by_name(items, name: str):
    """Species by name."""
    for it in items:
        if it.name == name:
            return it
    raise KeyError(name)


def _resolved(source: MechanismSpec | None, out: MechanismSpec) -> MechanismSpec:
    """`out` (at_pH's result) marked as resolved from `source`; a mechanism that needed no
    change, or no source (an edit with no image in the original), is returned unmarked."""
    if source is not None and out is not source:
        object.__setattr__(out, "_unresolved", source)  # frozen: not a field, see unresolved
    return out


def _on_original(res: MechanismSpec, key: str, value: float) -> MechanismSpec | None:
    """The original of resolved copy `res` with the change with_value(key, value) makes to
    the copy; None when the change has no image there (a pKa set on a resolved step)."""
    src = res.unresolved
    kind, _, attr = key.partition(".")
    try:
        if value == res.get(key):  # a no-op edit (0 → 0 included) keeps the original
            return src
        if key == "S.c_mM":  # the same dilution of the solution as made up
            return src._with_value(key, src.analyte_mM() * value / res.analyte_mM())
        if kind in ("D", "S") or attr in ("k0", "alpha", "lambda_eV"):
            return src._with_value(key, value)
        if attr == "E0":  # the pH shift of at_pH is a constant offset per transfer
            return src._with_value(key, src.get(key) + (value - res.get(key)))
        if attr not in ("k", "kb"):
            return None
        i = int(kind[1:]) - 1
        step, done = src.chemistry[i], res.chemistry[i]
        if step.kind == "protonation":  # at_pH: k_f = k·10^-pH, k_b = k·10^-pKa
            kf, kb = (value, done.kb) if attr == "k" else (done.k, value)
            k = kf * 10.0**res.pH
            new = replace(step, k=k, pKa=math.log10(k / kb))
        elif step.pKa is not None:  # pH-gated: the copy's rate is the typed one times f
            # f from the gate itself, not the rate ratio: a zero rate keeps its image
            new = replace(step, **{ATTR[attr]: value / _gate_fraction(step, res.pH)})
        else:
            return src._with_value(key, value)
    except (ArithmeticError, TypeError, ValueError, KeyError, IndexError):
        return None  # a value with no image (0, NaN, None): the edit is judged on its own
    return replace(src, chemistry=src.chemistry[:i] + (new,) + src.chemistry[i + 1 :])


def _gate_fraction(step: ChemicalStep, pH: float) -> float:
    """Fraction of a pH-gated step's reactant in its active form at this pH."""
    # Each form's fraction computed directly: 1 - f_base cancels to 0.0 for the acid at
    # pH - pKa >= ~17, and a zero fraction drops the resolved copy's original.
    x = step.pKa - pH if step.active_form == "base" else pH - step.pKa
    return _logistic10(x)


def _logistic10(x: float) -> float:
    """1 / (1 + 10^x) without overflow: a large x underflows to 0.0 instead of raising."""
    if x > 0:
        t = 10.0 ** (-x)
        return t / (1.0 + t)
    return 1.0 / (1.0 + 10.0**x)


def _equilibrated(source: MechanismSpec, target: MechanismSpec) -> MechanismSpec:
    """`target` with its bulk at the equilibrium of `source`'s reversible steps (the same
    mechanism before pH resolution), each conserved total kept (network.equilibrium_bulk;
    always, old models included). It generalises the protonation-family split
    (Henderson–Hasselbalch) to any reversible step; a bulk already at
    equilibrium is returned unchanged."""
    if not any(c.kind in ("reversible", "protonation") for c in source.chemistry):
        return target
    import numpy as np

    from .network import compile_network, from_mechanism

    compiled = compile_network(*from_mechanism(source))
    c0 = np.array([s.c_mM for s in target.species], float)
    c = compiled.equilibrium_bulk(c0)
    if c is c0 or np.array_equal(c, c0):
        return target
    species = tuple(replace(s, c_mM=float(x)) for s, x in zip(target.species, c))
    return replace(target, species=species)


# ---------------------------------------------------------------------- conversions
def from_chemistry(chem: Chemistry) -> MechanismSpec:
    """The simple E / EC / EC' mode as a MechanismSpec (Ox + n e⁻ ⇌ Red)."""
    k0 = chem.k0_cm_s if chem.kinetics in ("butler_volmer", "marcus") else None
    lam = chem.lambda_eV if chem.kinetics == "marcus" else None
    species = [
        SpeciesSpec("Ox", chem.D_ox_cm2_s, chem.c_ox_mM),
        SpeciesSpec("Red", chem.D_red_cm2_s, chem.c_red_mM),
    ]
    # The chemical step acts on whatever the electrode generates: Red when the bulk
    # holds Ox (cathodic first sweep), Ox when the bulk holds Red.
    generated, starting = ("Ox", "Red") if chem.starts_reduced else ("Red", "Ox")
    steps: list[ChemicalStep] = []
    if chem.mechanism == "EC":
        species.append(SpeciesSpec("P", chem.D_red_cm2_s, 0.0))
        steps.append(ChemicalStep("first_order", (generated,), ("P",), chem.k_chem_s))
    elif chem.mechanism == "EC'":
        # Substrate in large excess: pseudo-first-order regeneration, k' = k·c_Z*.
        steps.append(ChemicalStep("first_order", (generated,), (starting,), chem.k_chem_s))
    return MechanismSpec(
        name=chem.mechanism,
        species=tuple(species),
        transfers=(ElectronTransfer("Ox", "Red", chem.E0, chem.n, k0, chem.alpha, lambda_eV=lam),),
        chemistry=tuple(steps),
        Ru_ohm=chem.Ru_ohm,
        T_K=chem.T_K,
    )


# Simple-mode fit names -> MechanismSpec keys, so the app's E/EC/EC' fits keep their names.
SIMPLE_KEYS = {
    "k0_cm_s": "ET1.k0",
    "alpha": "ET1.alpha",
    "lambda_eV": "ET1.lambda_eV",
    "D_cm2_s": "D.all",
    "E0": "ET1.E0",
    "k_chem_s": "C1.k",
    "Ru_ohm": "S.Ru_ohm",
    "c_mM": "S.c_mM",
    "area_mm2": "E.area_mm2",
}


# ---------------------------------------------------------------------- templates
# The generic templates run as soon as they are loaded, on invented but ordinary values:
# a small molecule in water (D 1e-5 cm²/s), 1 mM bulk, a quasi-reversible transfer
# (k⁰ 0.01 cm/s, α 0.5). They show the mechanism's shape, not any compound; the dopamine
# template instead carries its literature case's values.
TPL_D = 1e-5  # cm²/s
TPL_C = 1.0  # mM
TPL_K0 = 0.01  # cm/s: quasi-reversible at 0.1 V/s (Nicholson ψ ≈ 0.9, Matsuda Λ ≈ 1.6)
TPL_NOTE = "Illustrative values, not a compound's: replace them with your own."


def _sp(name: str, c_mM: float = 0.0) -> SpeciesSpec:
    """A template species with the illustrative D."""
    return SpeciesSpec(name, TPL_D, c_mM)


def _et(ox: str, red: str, E0: float) -> ElectronTransfer:
    """A one-electron template transfer with the illustrative k⁰ and α."""
    return ElectronTransfer(ox, red, E0, k0_cm_s=TPL_K0, alpha=0.5)


def _tpl_ece() -> MechanismSpec:
    """A + e ⇌ B, B → C, C + e ⇌ D (reduction; C easier to reduce than A)."""
    return MechanismSpec(
        name="ECE",
        species=(_sp("A", TPL_C), _sp("B"), _sp("C"), _sp("D")),
        transfers=(_et("A", "B", -0.40), _et("C", "D", -0.10)),
        chemistry=(ChemicalStep("first_order", ("B",), ("C",), 1.0),),
        notes="Reduction ECE. For an oxidation, put the bulk species as 'red' of ET1. "
        + TPL_NOTE,
    )  # fmt: skip


def _tpl_ee() -> MechanismSpec:
    """A ⇌ B + e⁻ ⇌ C + 2e⁻, two one-electron oxidations in a row (generic EE)."""
    return MechanismSpec(
        name="EE",
        species=(_sp("A", TPL_C), _sp("B"), _sp("C")),
        transfers=(_et("B", "A", 0.20), _et("C", "B", 0.50)),
        notes="Two one-electron oxidations in a row, A → B → C. For a reduction, put the "
        "bulk species as 'ox' of ET1. " + TPL_NOTE,
    )  # fmt: skip


def _tpl_dopamine() -> MechanismSpec:
    """Dopamine: 2e⁻/2H⁺ oxidation, base-gated cyclization, 2e⁻/2H⁺ oxidation (ECE)."""
    # The literature case's values, and nothing else (examples/literature/
    # young_babbitt1983_dopamine/case.yaml):
    # tests/test_literature_cases.py checks that the two agree.
    D = 0.54e-5  # cm²/s, dopamine's (p. 562); the others' taken equal
    return MechanismSpec(
        name="Dopamine (2e⁻/2H⁺, cyclization)",
        species=(
            SpeciesSpec("DA", D, 1.0),  # dopamine
            SpeciesSpec("DAQ", D),  # dopamine-o-quinone
            SpeciesSpec("LDAC", D),  # leucodopaminechrome (cyclized)
            SpeciesSpec("DAC", D),  # dopaminechrome
        ),
        transfers=(
            # E⁰ vs SCE at pH 0, both inferred (peak midpoints; see the case file)
            ElectronTransfer("DAQ", "DA", 0.594496, n=2, protons=2),
            ElectronTransfer("DAC", "LDAC", 0.172878, n=2, protons=2),
        ),
        chemistry=(
            # Intramolecular 1,4-Michael addition needs the deprotonated amine: kc of the
            # free-amine quinone at 25 °C with the quinone's ammonium pKa (the two go together).
            ChemicalStep("first_order", ("DAQ",), ("LDAC",), 25.6, pKa=9.58, active_form="base"),
        ),
        pH=7.0,  # the template's own; the case runs at each row's pH
        pH_ref=0.0,
        reference="SCE",
        notes="Young & Babbitt 1983 (J. Org. Chem. 48, 562): kc 25.6 s⁻¹ at 25 °C with the "
        "quinone's amine pKa 9.58, D 0.54e-5 cm²/s; E⁰ vs SCE at pH 0 inferred from peak "
        "midpoints. Both couples Nernstian (no k⁰ in the paper); adsorption on carbon is not "
        "modelled. Literature case: Young & Babbitt 1983, dopamine.",
    )


def _tpl_square() -> MechanismSpec:
    """Square scheme, 1e⁻/1H⁺: Ox/Red and HOx/HRed joined by two protonations."""
    return MechanismSpec(
        name="Square scheme (1e⁻/1H⁺)",
        species=(
            _sp("Ox", TPL_C),  # total of Ox + HOx; split by pH at run time
            _sp("Red"),
            _sp("HOx"),
            _sp("HRed"),
        ),
        transfers=(_et("Ox", "Red", 0.00), _et("HOx", "HRed", 0.24)),
        chemistry=(
            # Protonation by H⁺ near the diffusion limit, M⁻¹ s⁻¹.
            ChemicalStep("protonation", ("Ox",), ("HOx",), 1e10, pKa=5.0),
            # pKa left empty: it follows from the cycle, 5 + 0.24/0.05916 ≈ 9.1.
            ChemicalStep("protonation", ("Red",), ("HRed",), 1e10),
        ),
        pH=7.0,
        notes="Protonation rate constants k are M⁻¹ s⁻¹, by H⁺. The pKa of HRed follows "
        "from the cycle; the Ox + HOx total is split at the pH of each run. " + TPL_NOTE,
    )


def _tpl_ec2() -> MechanismSpec:
    """EC₂: A + e ⇌ B, 2 B → B₂ (radical dimerization)."""
    return MechanismSpec(
        name="EC₂",
        species=(_sp("A", TPL_C), _sp("B"), _sp("B2")),
        transfers=(_et("A", "B", -0.50),),
        chemistry=(ChemicalStep("dimerization", ("B",), ("B2",), 1e4),),
        notes="Reduction followed by dimerization, 2 B → B2. k is the rate of reaction "
        "(IUPAC, d[B]/dt = −2k[B]²): half the k of papers that define it by the loss of B "
        "(Andrieux 1970, Olmstead 1969). For an oxidation, put the bulk species as 'red'. "
        + TPL_NOTE,
    )  # fmt: skip


def _tpl_disp() -> MechanismSpec:
    """ECE/DISP: A + e ⇌ B, B ⇌ C, B + C → A + D in solution (Bard 2022 §13.3.7)."""
    return MechanismSpec(
        name="DISP",
        species=(_sp("A", TPL_C), _sp("B"), _sp("C"), _sp("D")),
        transfers=(_et("A", "B", -0.50),),
        chemistry=(ChemicalStep("reversible", ("B",), ("C",), 1.0, kb=0.1),
                   ChemicalStep("second_order", ("B", "C"), ("A", "D"), 1e5)),
        notes="Disproportionation: C, made from B in solution, takes its electron from B "
        "(B + C → A + D) instead of at the electrode. DISP1: B → C limits (K = k/k_b "
        "large; k_b 0 makes it one-way). DISP2: B ⇌ C stays at equilibrium and B + C "
        "limits. Bard 2022 names k, k_b as here; Savéant's book swaps them. " + TPL_NOTE,
    )  # fmt: skip


TEMPLATES = {
    "ECE": _tpl_ece,
    "EE": _tpl_ee,
    "Dopamine (2e⁻/2H⁺, cyclization)": _tpl_dopamine,
    "Square scheme (1e⁻/1H⁺)": _tpl_square,
    "EC₂": _tpl_ec2,
    "DISP": _tpl_disp,
}

__all__ = [
    "BOUNDS",
    "CHEMICAL_KINDS",
    "ChemicalStep",
    "ElectronTransfer",
    "MechanismSpec",
    "SIMPLE_KEYS",
    "SpeciesSpec",
    "TEMPLATES",
    "bounds_for",
    "from_chemistry",
]
