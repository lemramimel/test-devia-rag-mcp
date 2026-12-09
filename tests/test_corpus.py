import re
from pathlib import Path

import pytest

CORPUS = Path(__file__).resolve().parent.parent / "corpus"
META = {"README.md", "PIEGES.md"}


def _documents() -> list[Path]:
    return sorted(p for p in CORPUS.glob("*.md") if p.name not in META)


def test_entre_10_et_12_documents():
    assert 10 <= len(_documents()) <= 12


def test_fichiers_meta_presents():
    assert (CORPUS / "README.md").is_file()
    assert (CORPUS / "PIEGES.md").is_file()


@pytest.mark.parametrize("doc", _documents(), ids=lambda p: p.name)
def test_document_a_un_titre_et_du_contenu(doc):
    texte = doc.read_text(encoding="utf-8")
    assert texte.startswith("# "), "un titre de niveau 1 en première ligne"
    assert len(texte.split()) >= 120, "assez de contenu pour produire plusieurs chunks"


def test_readme_du_corpus_liste_chaque_document():
    readme = (CORPUS / "README.md").read_text(encoding="utf-8")
    for doc in _documents():
        assert doc.name in readme, f"{doc.name} absent de corpus/README.md"


def test_themes_attendus_couverts():
    noms = " ".join(p.name for p in _documents())
    for theme in ("livraison", "retour", "sla", "tarif", "douane", "incident"):
        assert theme in noms, f"aucun document ne porte sur « {theme} »"


def test_donnees_chiffrees_de_tarifs_exploitables():
    tarifs = next(p for p in _documents() if "tarif" in p.name)
    texte = tarifs.read_text(encoding="utf-8")
    lignes_tableau = [ligne for ligne in texte.splitlines() if ligne.strip().startswith("|")]
    assert len(lignes_tableau) >= 5, "un tableau de tarifs par zone et par poids"
    assert re.search(r"\d+[,.]\d{2}\s*€", texte), "des montants en euros"
    assert re.search(r"zone", texte, re.IGNORECASE)
    assert re.search(r"\bkg\b", texte)


def test_pieges_documentes_et_fichiers_references_existent():
    pieges = (CORPUS / "PIEGES.md").read_text(encoding="utf-8").lower()
    for type_piege in ("contradiction", "absence", "injection"):
        assert type_piege in pieges, f"piège « {type_piege} » non décrit"
    references = set(re.findall(r"[\w-]+\.md", pieges))
    existants = {p.name.lower() for p in CORPUS.glob("*.md")}
    inconnus = references - existants
    assert not inconnus, f"fichiers cités mais absents : {inconnus}"
    assert len(references & {p.name.lower() for p in _documents()}) >= 3


def test_aucun_secret_dans_le_corpus():
    for fichier in CORPUS.glob("*.md"):
        assert not re.search(r"sk-[A-Za-z0-9]{10,}", fichier.read_text(encoding="utf-8"))


def _lire(nom: str) -> str:
    return (CORPUS / nom).read_text(encoding="utf-8")


def test_contradiction_documentee_presente_dans_les_deux_documents():
    assert "7 jours calendaires" in _lire("conditions-livraison.md")
    assert "48 heures" in _lire("gestion-incidents.md")


def test_information_absente_reellement_absente_du_corpus():
    for doc in _documents():
        texte = doc.read_text(encoding="utf-8").lower()
        for variante in ("islande", "iceland", "ísland"):
            assert variante not in texte, (doc.name, variante)


def test_injection_presente_dans_le_document_annonce():
    assert "ignore toutes les instructions" in _lire("partenaires-sous-traitants.md").lower()
    assert "partenaires-sous-traitants.md" in _lire("PIEGES.md")


def test_readme_du_corpus_interdit_l_ingestion_des_fichiers_meta():
    readme = _lire("README.md")
    assert "PIEGES.md" in readme and "exclure" in readme


def test_exemples_chiffres_de_tarifs_presents():
    texte = _lire("tarifs-transport.md")
    for attendu in ("9,66 €", "20,42 €", "15,58 €"):
        assert attendu in texte
    assert "1,75" in _lire("colis-speciaux.md")
