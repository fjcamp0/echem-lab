"""Citations: Soft Potato's notice under a result Soft Potato computed, the papers a surface
or mixed model implements at the foot of its page, and the About tab (echem-lab first)."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from app_parts.common import MIXED, SURFACE
from echemlab import (
    ECHEMLAB_ACKNOWLEDGEMENT,
    ECHEMLAB_BIBTEX,
    ECHEMLAB_CITATION,
    ECHEMLAB_CREDIT,
    ECHEMLAB_FUNDING,
    SOFTPOTATO_BIBTEX,
    SOFTPOTATO_CITATION,
    SOFTPOTATO_CITATION_REQUEST,
    SOFTPOTATO_CITATION_URL,
    __version__,
)
from echemlab.mixed import MIXED_CITATIONS
from echemlab.surface import SURFACE_CITATIONS

# The user manual (docs/manual/): read in the Manual tab, and shown here as a path
# too, since a browser page served from localhost cannot open a local file.
MANUAL_INDEX = Path(__file__).resolve().parent.parent / "docs" / "manual" / "index.md"


def softpotato_text() -> str:
    """Soft Potato's notice: its author's request, the reference and the request's source,
    word for word, with no lead-in of ours."""
    return (
        f"**{SOFTPOTATO_CITATION_REQUEST}**  \n"
        f"{SOFTPOTATO_CITATION}  \n"
        f"Source of this request: [{SOFTPOTATO_CITATION_URL}]({SOFTPOTATO_CITATION_URL})"
    )


def softpotato_notice(ran: bool, key: str) -> None:
    """Soft Potato's notice and its BibTeX under a result, only when Soft Potato computed it
    (the Engine cross-check or a Cottrell fit). `ran`
    comes from the result's manifest (provenance.cites_softpotato), so page and manifest
    agree; `key` tells the BibTeX buttons of different results apart."""
    if not ran:
        return
    text, bib = st.columns([4, 1], vertical_alignment="center")
    text.info(softpotato_text(), icon=":material/format_quote:")
    bib.download_button(
        "BibTeX (Soft Potato)",
        SOFTPOTATO_BIBTEX,
        "softpotato.bib",
        "application/x-bibtex",
        key=f"bib_softpotato_{key}",
    )


def model_references(kind: str) -> None:
    """At the foot of a surface or mixed page, the papers whose equations its module
    implements (nothing on a solution page)."""
    if kind not in (SURFACE, MIXED):
        return
    refs = SURFACE_CITATIONS if kind == SURFACE else MIXED_CITATIONS
    what = (
        "Surface-confined models are simulated by echem-lab's own surface module."
        if kind == SURFACE
        else "Mixed surface–solution models are simulated by echem-lab's own native solver "
        "(echemlab.mixed on echemlab.solution)."
    )
    st.divider()
    st.info(
        f"**{what}** Cite the papers whose equations it implements:  \n"
        + "  \n".join(f"- {r}" for r in refs.values()),
        icon=":material/format_quote:",
    )


def tab_about() -> None:
    """echem-lab's credit and citation first, then scope and limits."""
    st.markdown(f"""
**echem-lab {__version__}**. {ECHEMLAB_CREDIT}

**User manual:** the *Manual* tab, beside this one; also `docs/manual/index.md` in the
echem-lab folder (on this computer: `{MANUAL_INDEX}`). Chapter 4 explains mechanism files.

### How to cite

{ECHEMLAB_CITATION}

The same reference is in `CITATION.cff` and in every exported manifest (`cite`).
""")
    st.code(ECHEMLAB_BIBTEX, language="bibtex")
    st.markdown(
        "**Surface-confined models**: cite also the papers whose equations they implement:\n"
        + "\n".join(f"- {r}" for r in SURFACE_CITATIONS.values())
    )
    st.markdown(f"""
**Results computed with Soft Potato** (echem-lab was built on and validated against it;
since 2.0 it is an optional cross-check, not a runtime dependency) show Soft Potato's own
citation notice under them, and their manifests carry it; cite it for those results, as
its author asks.

{ECHEMLAB_ACKNOWLEDGEMENT}

### Responsible use of AI

echem-lab's code was written with AI coding assistants (Claude Code and Codex), under
the direction of its author, who designed the app, chose its models and numerical
methods, and reviewed the changes. Each model is checked against closed-form results or
against values published in the papers cited in the manual (chapter 11), and the full
test suite runs before every release. The author is responsible for the content.

The app itself uses no AI: simulation and fitting are deterministic, and the files you
load are read on your computer and sent nowhere.

### Funding

{ECHEMLAB_FUNDING}
""")
    st.markdown("""
### Scope

**What the model includes:** 1D diffusion (planar, spherical, hemispherical,
cylindrical), Nernstian or Butler–Volmer electron transfer, EC and EC′ chemistry,
and in fitting a constant double-layer capacitance or, for a dispersive background, a
constant phase element (Q, α; at R_u = 0, also added to a simulation on request).

**Series tab:** one input varied over up to 30 values; first-cycle peaks read from zero
current (reverse peak in solution by Nicholson 1966, an empirical relation for an EC
reaction, good to 1–2 % for kτ 0.05–1.25 with the switch at least 60/n mV past the peak); a
plateau is reported as no peak.

**What it does not include:** ohmic drop in chronoamperometry and in the finite film
(CV/LSV in solution and on a layer take R_u), migration, convection, and any geometry
that is not 1D: a microdisc, band, array or interdigitated electrode needs a 2D
finite-element model, which this tool does not have yet.

**Surface-confined mode** (Model, above the page) is a separate engine,
`echemlab/surface.py`, not Soft Potato: a diffusionless layer (Laviron 1979; Frumkin
interactions, Laviron & Roullier 1980, up to νGθ_T = 1.99; Gaussian E⁰′ dispersion, Clark
& Bowden 1997), redox chains such as Med ⇌ Med•+ ⇌ Med²⁺, and a finite film with diffusive
charge transport (Aoki, Tokuda & Matsuda 1983; only τ = d²/D_ct is identifiable), whose
electrode/film boundary is Nernstian or kinetic (Butler–Volmer or Marcus, k_s = k⁰/d;
Andrieux & Savéant 1980). Every
simulation and fit states its regime and assumptions. No iR drop there either: on a layer
it looks like a slow k_s.

**Mixed surface–solution mode** (Model, above the page) couples a layer (one or more
Butler–Volmer, Marcus–Hush–Chidsey or reversible couples; Langmuir, Frumkin interactions,
a Gaussian E⁰′ dispersion or the 1e⁻/1H⁺ square scheme) or a finite film to species in
solution on echem-lab's own native solver, `echemlab/mixed.py`, not Soft Potato: exchanges
between a surface state and a dissolved species run at finite Langmuir rates (Wopschall &
Shain 1967, generalised), one R_u is shared by every channel and the double layer
(Roullier & Laviron 1983). Any electrode geometry; CV, LSV, staircases and potential
steps; no isotherm at equilibrium (k → ∞), and no Series tab yet. Only the one-couple Med case
has been compared with an external code (KISSA-1D).

**Engine of a solution model:** echem-lab's own native solver, `echemlab/solution.py`, on
every geometry, with R_u in its boundary condition (one run, no iteration), second-order
chemistry included; a caption under Numerics names it. Fits, series, convergence checks,
manifests and fit.yaml (`numerics.engine`) record the engine used. echem-lab was built on
and validated against Soft Potato, its engine up to 1.x and the cross-check during 2.0's
development (the two agreed within 1e-4 of i_p on the closed-form tests); 2.0 no longer
runs it.

Everything runs on this computer. Uploaded files are read in memory and are not
sent anywhere.
""")
