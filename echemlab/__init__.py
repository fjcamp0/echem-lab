"""echem-lab — electrochemical simulation and parameter fitting."""

__version__ = "2.0.0"

# echem-lab's own credit: the approved wording, word for word,
# and how to cite echem-lab. The same data as echem-lab/CITATION.cff (authors, version,
# repository, abstract); tests/test_citation.py keeps the two in step.
ECHEMLAB_CREDIT = (
    "echem-lab is an electrochemical simulator designed by F. Javier del Campo "
    "(BCMaterials). Code developed with Claude Code (Anthropic) and Codex (OpenAI)."
)
ECHEMLAB_ACKNOWLEDGEMENT = "echem-lab started on Soft Potato (Rodríguez, 2022)."
# AEI's required acknowledgement for the grant that funded echem-lab (MICIU/AEI and ERDF/EU).
ECHEMLAB_FUNDING = (
    "Grant PID2023-148218OB-C21 (HERMES), funded by MICIU/AEI/10.13039/501100011033 and by ERDF/EU."
)
ECHEMLAB_AUTHOR = "F. Javier del Campo"
ECHEMLAB_ORCID = "https://orcid.org/0000-0002-3637-5782"
ECHEMLAB_REPOSITORY = "https://github.com/fjcamp0/echem-lab"
# Zenodo concept DOI: one DOI for every version, resolving to the latest (Javier,
# 2026-12-25; CITATION.cff's `doi`). The version itself is in the citation text.
ECHEMLAB_DOI = "10.5281/zenodo.25595830"
ECHEMLAB_YEAR = 2026  # the year of this version's citation (CITATION.cff's copyright year)
ECHEMLAB_CITATION = (
    f"del Campo, F. J. ({ECHEMLAB_YEAR}). echem-lab (version {__version__}) [Computer "
    f"software]. BCMaterials. https://doi.org/{ECHEMLAB_DOI}"
)
ECHEMLAB_BIBTEX = f"""@software{{delcampo_echemlab,
  author       = {{del Campo, F. Javier}},
  title        = {{echem-lab}},
  version      = {{{__version__}}},
  year         = {{{ECHEMLAB_YEAR}}},
  organization = {{BCMaterials}},
  doi          = {{{ECHEMLAB_DOI}}},
  url          = {{{ECHEMLAB_REPOSITORY}}}
}}
"""

# How the Soft Potato author asks to be cited, shown and recorded only where Soft Potato
# computed (the Engine cross-check). Copied from
# the "Citation" section of https://softpotato.xyz/stable/#citation (also in the GitHub
# README and on PyPI), checked 2026-11-28 for softpotato 3.4.2. Re-check when the pin in
# pyproject.toml moves: if a journal version or a software DOI appears there, it replaces
# this.
SOFTPOTATO_CITATION_URL = "https://softpotato.xyz/stable/#citation"
SOFTPOTATO_CITATION_REQUEST = (
    "If you use Soft Potato in your research or teaching, please cite the ChemRxiv preprint:"
)
SOFTPOTATO_CITATION = (
    "Rodríguez, O. (2022). Soft Potato: an open source electrochemical simulator and "
    "toolkit. ChemRxiv. https://doi.org/10.26434/chemrxiv-2022-4bs3w"
)
SOFTPOTATO_BIBTEX = r"""@article{rodriguez2022softpotato,
  author    = {Rodr{\'i}guez, Oliver},
  title     = {Soft Potato: an open source electrochemical simulator and toolkit},
  journal   = {ChemRxiv},
  year      = {2022},
  doi       = {10.26434/chemrxiv-2022-4bs3w},
  url       = {https://chemrxiv.org/doi/full/10.26434/chemrxiv-2022-4bs3w}
}
"""
