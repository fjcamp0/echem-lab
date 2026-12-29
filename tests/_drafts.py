"""Draft mechanisms for tests whose subject is an unfilled model.

The shipped templates carry values (illustrative ones, or a literature case's). A test about
what the app does with a draft (missing constants, "?" cells, checklists, dashed styling,
NaN round trips, an underivable pKa) builds its draft with `blank`, which returns the
template as it was before they carried values.
"""

import math
from dataclasses import replace

from echemlab.mechanism import MechanismSpec

# The `notes` the empty templates had; the shipped ones now say the values are illustrative
# or a literature case's, which would be wrong on a draft.
DRAFT_NOTES = {
    "ECE": "Reduction ECE. For an oxidation, put the bulk species as 'red' of ET1.",
    "EE": "Two one-electron oxidations in a row, A → B → C. Fill in E0 of each couple "
    "vs. your reference. For a reduction, put the bulk species as 'ox' of ET1.",
    "Dopamine (2e⁻/2H⁺, cyclization)": "E0 values are at pH_ref (0 by default). Fill in E0, "
    "k and the amine pKa from your literature source. Adsorption on carbon is not modelled.",
    "Square scheme (1e⁻/1H⁺)": "Fill in both E0, the pKa of HOx and the protonation rate "
    "constants k (M⁻¹ s⁻¹, by H⁺) from your own sources. The pKa of HRed follows from the "
    "cycle; the Ox + HOx total is split at the pH of each run.",
    "EC₂": "Reduction followed by dimerization, 2 B → B2. k is the rate of reaction "
    "(IUPAC, d[B]/dt = −2k[B]²): half the k of papers that define it by the loss of B "
    "(Andrieux 1970, Olmstead 1969). For an oxidation, put the bulk species as 'red'.",
    "DISP": "Disproportionation: C, made from B in solution, takes its electron from B "
    "(B + C → A + D) instead of at the electrode. DISP1: B → C limits (K = k/k_b "
    "large; k_b 0 makes it one-way). DISP2: B ⇌ C stays at equilibrium and B + C "
    "limits. Bard 2022 names k, k_b as here; Savéant's book swaps them.",
}


def blank(spec: MechanismSpec) -> MechanismSpec:
    """The template as an empty draft: every constant NaN, k0 unset, first bulk 1 mM.

    D of every species, E0, k, kb (where the step has one) and pKa (where the step has one)
    become NaN; k0 goes back to None; the first species' bulk is 1 mM and the others 0;
    notes and reference are those of the empty template.
    """
    nan = math.nan
    species = tuple(
        replace(s, D_cm2_s=nan, c_mM=1.0 if i == 0 else 0.0) for i, s in enumerate(spec.species)
    )
    transfers = tuple(replace(t, E0=nan, k0_cm_s=None) for t in spec.transfers)
    chemistry = tuple(
        replace(
            c,
            k=nan,
            kb=None if c.kb is None else nan,
            pKa=None if c.pKa is None else nan,
        )
        for c in spec.chemistry
    )
    return replace(
        spec,
        species=species,
        transfers=transfers,
        chemistry=chemistry,
        notes=DRAFT_NOTES.get(spec.name, spec.notes),
        reference=None,
    )
