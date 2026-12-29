"""`blank` (tests/_drafts.py) returns the templates as they were before they carried values."""

import math

from _drafts import blank

from echemlab.mechanism import (
    TEMPLATES,
    ChemicalStep,
    ElectronTransfer,
    MechanismSpec,
    SpeciesSpec,
)

nan = math.nan
S, T, C = SpeciesSpec, ElectronTransfer, ChemicalStep

OLD_NOTES = {  # written out here, not read from _drafts.py: an independent copy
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


def _old_templates() -> dict[str, MechanismSpec]:
    """The six templates as echemlab/mechanism.py defined them when every constant was NaN."""
    return {
        "ECE": MechanismSpec(
            name="ECE",
            species=(S("A", nan, 1.0), S("B", nan), S("C", nan), S("D", nan)),
            transfers=(T("A", "B", nan), T("C", "D", nan)),
            chemistry=(C("first_order", ("B",), ("C",), nan),),
            notes=OLD_NOTES["ECE"],
        ),
        "EE": MechanismSpec(
            name="EE",
            species=(S("A", nan, 1.0), S("B", nan), S("C", nan)),
            transfers=(T("B", "A", nan), T("C", "B", nan)),
            notes=OLD_NOTES["EE"],
        ),
        "Dopamine (2e⁻/2H⁺, cyclization)": MechanismSpec(
            name="Dopamine (2e⁻/2H⁺, cyclization)",
            species=(S("DA", nan, 1.0), S("DAQ", nan), S("LDAC", nan), S("DAC", nan)),
            transfers=(T("DAQ", "DA", nan, n=2, protons=2), T("DAC", "LDAC", nan, n=2, protons=2)),
            chemistry=(C("first_order", ("DAQ",), ("LDAC",), nan, pKa=nan, active_form="base"),),
            pH=7.0,
            pH_ref=0.0,
            notes=OLD_NOTES["Dopamine (2e⁻/2H⁺, cyclization)"],
        ),
        "Square scheme (1e⁻/1H⁺)": MechanismSpec(
            name="Square scheme (1e⁻/1H⁺)",
            species=(S("Ox", nan, 1.0), S("Red", nan), S("HOx", nan), S("HRed", nan)),
            transfers=(T("Ox", "Red", nan), T("HOx", "HRed", nan)),
            chemistry=(
                C("protonation", ("Ox",), ("HOx",), nan, pKa=nan),
                C("protonation", ("Red",), ("HRed",), nan),
            ),
            pH=7.0,
            notes=OLD_NOTES["Square scheme (1e⁻/1H⁺)"],
        ),
        "EC₂": MechanismSpec(
            name="EC₂",
            species=(S("A", nan, 1.0), S("B", nan), S("B2", nan)),
            transfers=(T("A", "B", nan),),
            chemistry=(C("dimerization", ("B",), ("B2",), nan),),
            notes=OLD_NOTES["EC₂"],
        ),
        "DISP": MechanismSpec(
            name="DISP",
            species=(S("A", nan, 1.0), S("B", nan), S("C", nan), S("D", nan)),
            transfers=(T("A", "B", nan),),
            chemistry=(
                C("reversible", ("B",), ("C",), nan, kb=nan),
                C("second_order", ("B", "C"), ("A", "D"), nan),
            ),
            notes=OLD_NOTES["DISP"],
        ),
    }


def test_blank_template_is_the_old_all_nan_template():
    """NaN != NaN, so the specs are compared by repr (which spells every field)."""
    old = _old_templates()
    assert set(old) == set(TEMPLATES)
    for name, make in TEMPLATES.items():
        assert repr(blank(make())) == repr(old[name]), name
        assert blank(make()).missing(), name  # a draft: something is left to fill in
