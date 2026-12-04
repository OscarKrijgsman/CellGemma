"""Building the perturbation text CellGemma expects.

The model card fixes these formats (Best Practices 4) and the model degrades if
they change, so both the CLI and the web UI build them here rather than each
spelling them out. Importing this does not load the model.
"""
import json
import urllib.error
import urllib.parse
import urllib.request

from rdkit import Chem, RDLogger

from userdata import load_hf_json

RDLogger.DisableLog("rdApp.*")

_KG = None


class PubChemError(Exception):
    """PubChem could not be reached, or knows no such compound."""


def kg_sentences() -> dict:
    """Gene -> knowledge-graph sentence, loaded once."""
    global _KG
    if _KG is None:
        _KG = load_hf_json("kg_sentences.json")
    return _KG


def kg_sentence(gene: str) -> str:
    kg = kg_sentences()
    g = gene.strip().upper()
    if g not in kg:
        raise ValueError(f"No knowledge-graph sentence for {g!r}, so CellGemma cannot take it as a perturbation")
    return kg[g].strip()


def canonical_smiles(smiles: str) -> str:
    """RDKit's canonical form, which is what the model card's examples use."""
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    return Chem.MolToSmiles(mol)


def pubchem_smiles(name: str) -> tuple[str, int]:
    """Look a drug name up on PubChem. This sends the name to NCBI, nothing else."""
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{urllib.parse.quote(name.strip())}/property/SMILES/JSON"
    )
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            props = json.load(r)["PropertyTable"]["Properties"][0]
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise PubChemError(f"PubChem has no compound named {name!r}") from e
        raise PubChemError(f"PubChem returned HTTP {e.code}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise PubChemError(f"Could not reach PubChem: {e}") from e
    return canonical_smiles(props["SMILES"]), int(props["CID"])


def drug_text(name: str, smiles: str, concentration: float, unit: str) -> str:
    if unit not in ("nM", "uM", "mM"):
        raise ValueError(f"Concentration unit must be nM, uM or mM, not {unit!r}")
    return (
        f"Drug name: {name}\n"
        f"Drug SMILES: {canonical_smiles(smiles)}\n"
        f"Concentration: {concentration:g} {unit}"
    )


def knockdown_text(genes) -> str:
    """One full entry per gene, in order: that is how the card writes a combination."""
    return "\n".join(f"Gene knockdown: {kg_sentence(g)}" for g in genes)


def cytokine_text(genes) -> str:
    """A cytokine is its gene name followed by its sentence, with no label; the
    sentence already opens with the gene name."""
    return "\n".join(kg_sentence(g) for g in genes)


def parse_concentration(text: str) -> tuple[float, str]:
    """'0.5uM', '0.5 uM' and '500 nM' all parse; the unit is required so a bare
    number can never be silently read as micromolar."""
    s = "".join(text.split())
    for unit in ("nM", "uM", "mM", "nm", "um", "mm", "NM", "UM", "MM"):
        if s.endswith(unit):
            value = s[: -len(unit)]
            try:
                return float(value), {"n": "nM", "u": "uM", "m": "mM"}[unit[0].lower()]
            except ValueError:
                break
    raise ValueError(f"Could not read a concentration from {text!r}; write it like 0.5uM or 500nM")
