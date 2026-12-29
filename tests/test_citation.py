"""echem-lab's own credit and Soft Potato's citation only where it ran (M6a-1d).

CITATION.cff against the ECHEMLAB_* constants, LICENSE, README.md and CITATION.md, and the
manifests' `cite`: echem-lab always, Soft Potato only for a run Soft Potato computed. A
manifest written before (Soft Potato's block as `cite` itself) still reads.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

import echemlab
from echemlab import provenance
from echemlab.mechanism import ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Chemistry, Electrode, Numerics, Waveform

ROOT = Path(__file__).resolve().parents[1]
CREDIT = (
    "echem-lab is an electrochemical simulator designed by F. Javier del Campo "
    "(BCMaterials). Code developed with Claude Code (Anthropic) and Codex (OpenAI)."
)
CV = Waveform(technique="CV", E_start=0.3, E_vertex=-0.3, scan_rate_V_s=0.1)
DISC = Electrode()


def _flat(text: str) -> str:
    """Whitespace and blockquote markers collapsed, so a wrapped paragraph or quotation
    reads as one line."""
    lines = (line.removeprefix(">").strip() for line in text.splitlines())
    return " ".join(" ".join(lines).split())


def _cff() -> dict:
    """CITATION.cff, parsed."""
    return yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))


def test_the_approved_wording_is_the_constant():
    """The author's wording, word for word."""
    assert echemlab.ECHEMLAB_CREDIT == CREDIT
    assert (
        echemlab.ECHEMLAB_ACKNOWLEDGEMENT == "echem-lab started on Soft Potato (Rodríguez, 2022)."
    )


def test_citation_cff_is_valid_cff_1_2_and_matches_the_constants():
    """No CFF schema offline: the keys CFF 1.2.0 requires, their types, and the data the
    constants (and so every manifest) carry. The AI tools are in the abstract, not authors."""
    cff = _cff()
    for key in ("cff-version", "message", "title", "authors"):
        assert key in cff, key
    assert cff["cff-version"] == "1.2.0" and cff["type"] == "software"
    assert cff["title"] == "echem-lab" and isinstance(cff["message"], str)
    assert cff["version"] == echemlab.__version__
    assert cff["license"] == "GPL-3.0-only"
    assert cff["repository-code"] == echemlab.ECHEMLAB_REPOSITORY
    assert cff["doi"] == echemlab.ECHEMLAB_DOI
    assert _flat(cff["abstract"]) == CREDIT
    (author,) = cff["authors"]  # sole author
    assert author == {
        "family-names": "del Campo",
        "given-names": "F. Javier",
        "affiliation": "BCMaterials",
        "orcid": echemlab.ECHEMLAB_ORCID,
    }
    assert echemlab.ECHEMLAB_ORCID == "https://orcid.org/0000-0002-3637-5782"
    names = json.dumps(cff["authors"])
    assert "Claude" not in names and "Codex" not in names
    assert echemlab.__version__ in echemlab.ECHEMLAB_CITATION
    assert echemlab.ECHEMLAB_REPOSITORY in echemlab.ECHEMLAB_BIBTEX
    assert echemlab.ECHEMLAB_DOI in echemlab.ECHEMLAB_BIBTEX
    assert echemlab.ECHEMLAB_DOI in echemlab.ECHEMLAB_CITATION


def test_the_repository_url_is_the_git_remote():
    """repository-code names the remote this checkout pushes to (skipped outside git, and in
    a development copy whose repository has another name than the public one)."""
    try:
        url = subprocess.run(
            ["git", "-C", str(ROOT), "remote", "get-url", "origin"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        pytest.skip("no git remote")
    slug = url.removesuffix(".git").replace("git@github.com:", "https://github.com/")
    public_name = echemlab.ECHEMLAB_REPOSITORY.rsplit("/", 1)[-1]
    if slug.rsplit("/", 1)[-1] != public_name:
        pytest.skip(f"the remote is a development copy, not the {public_name} repository")
    assert slug == echemlab.ECHEMLAB_REPOSITORY


def test_license_is_gpl_3_only_as_pyproject_declares():
    """LICENSE is the GPL v3 text, as pyproject.toml's license says (Javier, 2026-12-27)."""
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert text.lstrip().startswith("GNU GENERAL PUBLIC LICENSE")
    assert "Version 3, 29 June 2007" in text
    assert 'license = { text = "GPL-3.0-only" }' in (ROOT / "pyproject.toml").read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize("name", ["README.md", "CITATION.md"])
def test_readme_and_citation_credit_echem_lab_first(name):
    """The approved wording verbatim, ahead of any mention of Soft Potato; Soft Potato's
    request, where quoted, verbatim, and said to apply only to results it computed."""
    text = (ROOT / name).read_text(encoding="utf-8")
    flat = _flat(text)
    assert CREDIT in flat
    assert flat.index(CREDIT) < flat.index("Soft Potato")
    assert echemlab.ECHEMLAB_ACKNOWLEDGEMENT in flat
    if name == "CITATION.md":
        assert echemlab.SOFTPOTATO_CITATION_REQUEST in flat
        assert _flat(echemlab.SOFTPOTATO_CITATION) in flat
        assert echemlab.SOFTPOTATO_BIBTEX.strip() in text
        assert echemlab.ECHEMLAB_BIBTEX.strip() in text
        assert "only if your results used it" in flat and "numerics.engine" in flat


@pytest.mark.parametrize("name", ["README.md", "CITATION.md", "CITATION.cff", "app_parts/about.py"])
def test_funding_acknowledgement_is_the_constant(name):
    """HERMES's acknowledgement (AEI's required wording) reads the same wherever it is shown."""
    text = (ROOT / name).read_text(encoding="utf-8")
    if name == "app_parts/about.py":
        assert "{ECHEMLAB_FUNDING}" in text
    else:
        flat = _flat(text.replace("\n# ", " ")) if name == "CITATION.cff" else _flat(text)
        assert echemlab.ECHEMLAB_FUNDING in flat


def _second_order() -> MechanismSpec:
    """A dimerization after the transfer: Soft Potato computes it under "auto"."""
    return MechanismSpec(
        "dimer",
        (SpeciesSpec("Ox", 1e-5, 1.0), SpeciesSpec("Red", 1e-5), SpeciesSpec("P", 1e-5)),
        (ElectronTransfer("Ox", "Red", 0.0, k0_cm_s=1e-2),),
        (ChemicalStep("dimerization", ("Red",), ("P",), 1e3),),
    )


def test_native_manifest_cites_echem_lab_alone():
    """A run on echem-lab's native solver ("auto" resolved) carries no Soft Potato notice,
    a second-order model's too."""
    second = provenance.manifest(_second_order(), DISC, CV, kind="simulation", numerics=Numerics())
    assert list(second["cite"]) == ["echem-lab"] and not provenance.cites_softpotato(second)
    man = provenance.manifest(Chemistry(), DISC, CV, kind="simulation", numerics=Numerics())
    assert man["numerics"]["engine"] == "native"
    assert list(man["cite"]) == ["echem-lab"]
    assert man["cite"]["echem-lab"] == provenance.ECHEMLAB_CITE
    assert not provenance.cites_softpotato(man)
    assert list(man)[:4] == ["kind", "created_utc", "software", "cite"]  # place kept


@pytest.mark.parametrize("model", [Chemistry(), _second_order()], ids=["E", "second-order"])
def test_soft_potato_manifest_carries_its_notice_verbatim(model):
    """Where Soft Potato computed (`ran`: the engine cross-check and second-order steps until
    2.0, which retired both; the machinery stays for such a record), echem-lab first, then
    the author's request as written. A retired engine in `numerics` is refused."""
    man = provenance.manifest(model, DISC, CV, kind="simulation", numerics=Numerics(),
                              ran="softpotato")  # fmt: skip
    assert list(man["cite"]) == ["echem-lab", "softpotato"]
    assert man["cite"]["softpotato"] == {
        "request": echemlab.SOFTPOTATO_CITATION_REQUEST,
        "reference": echemlab.SOFTPOTATO_CITATION,
        "bibtex": echemlab.SOFTPOTATO_BIBTEX,
        "source": echemlab.SOFTPOTATO_CITATION_URL,
    }
    assert provenance.cites_softpotato(man)


def test_the_engine_that_ran_decides_over_the_one_chosen():
    """`ran` (a SimResult's engine_choice) overrides the numerics: a run that ran on the
    native core cites echem-lab alone; a staircase is native; a fit whose model card is the
    native engine's too. Since 2.0 a retired engine in `numerics` is refused outright:
    no manifest records an engine that cannot run."""
    num = Numerics()
    man = provenance.manifest(Chemistry(), DISC, CV, kind="simulation", numerics=num, ran="native")
    assert not provenance.cites_softpotato(man)
    swv = Waveform(technique="SWV", E_start=0.3, E_vertex=-0.3)
    man = provenance.manifest(Chemistry(), DISC, swv, kind="simulation", numerics=num)
    assert not provenance.cites_softpotato(man)
    card = {"model": "solution", "regime": "species in solution, planar (echemlab.solution, "
            "native engine)"}  # fmt: skip
    man = provenance.manifest(Chemistry(), DISC, CV, kind="fit", numerics=num, fit={"model": card})
    assert not provenance.cites_softpotato(man)
    with pytest.raises(ValueError, match="retired"):
        provenance.manifest(Chemistry(), DISC, CV, kind="simulation",
                            numerics=Numerics(engine="softpotato"))  # fmt: skip


def test_a_cottrell_fit_cites_soft_potato():
    """`ran="softpotato"` cites Soft Potato: the app and fit_folder passed it for a Cottrell
    fit while fit.fit_cottrell_transient ran Soft Potato's fit_cottrell;
    since 2.0 the fit is echem-lab's own and they pass ran="native", which cites echem-lab
    alone, as a record without numerics or `ran` (nothing simulated) does."""
    man = provenance.manifest(Chemistry(), DISC, CV, kind="fit", fit={"method": "Cottrell"},
                              ran="softpotato")  # fmt: skip
    assert list(man["cite"]) == ["echem-lab", "softpotato"]
    man = provenance.manifest(Chemistry(), DISC, CV, kind="fit", fit={"method": "Cottrell"})
    assert list(man["cite"]) == ["echem-lab"]
    man = provenance.manifest(Chemistry(), DISC, CV, kind="fit", fit={"method": "Cottrell"},
                              ran="native")  # fmt: skip
    assert list(man["cite"]) == ["echem-lab"]


def test_a_manifest_written_before_still_reads():
    """In older manifests `cite` was Soft Potato's block itself: it still loads and reads as Soft
    Potato's citation; a manifest without `cite`, or with a malformed one, cites nothing."""
    old = json.loads(
        json.dumps(
            {
                "kind": "simulation",
                "software": {"echem-lab": "1.1.0", "softpotato": "3.4.2"},
                "cite": {
                    "request": echemlab.SOFTPOTATO_CITATION_REQUEST,
                    "reference": echemlab.SOFTPOTATO_CITATION,
                    "bibtex": echemlab.SOFTPOTATO_BIBTEX,
                    "source": echemlab.SOFTPOTATO_CITATION_URL,
                },
            }
        )
    )
    assert provenance.cites_softpotato(old)
    assert not provenance.cites_softpotato({"kind": "simulation"})
    assert not provenance.cites_softpotato({"cite": ["softpotato"]})
    assert not provenance.cites_softpotato(None)
