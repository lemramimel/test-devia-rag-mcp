from pathlib import Path

import pytest

from src.rag.chunking import EXCLUDED_FILES, Chunk, chunk_corpus, chunk_markdown

CORPUS = Path(__file__).resolve().parent.parent / "corpus"

DOC = """# Titre du document

Introduction courte.

## Première section

Texte de la première section.

## Deuxième section

Texte de la deuxième section.

### Sous-section

Détail de la sous-section.
"""


def test_les_chunks_portent_fichier_section_et_numero():
    chunks = chunk_markdown("doc.md", DOC)
    assert [c.file for c in chunks] == ["doc.md"] * len(chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    sections = [c.section for c in chunks]
    assert "Titre du document › Première section" in sections
    assert "Titre du document › Deuxième section" in sections
    assert "Titre du document › Deuxième section › Sous-section" in sections


def test_le_texte_d_une_section_reste_dans_sa_section():
    chunks = {c.section: c.text for c in chunk_markdown("doc.md", DOC)}
    assert "première section" in chunks["Titre du document › Première section"]
    assert "deuxième section" not in chunks["Titre du document › Première section"]


def test_le_titre_n_est_pas_repete_dans_le_texte_mais_dans_le_texte_a_embarquer():
    chunk = chunk_markdown("doc.md", DOC)[1]
    assert not chunk.text.startswith("#")
    assert chunk.embedding_text.startswith(chunk.section)
    assert chunk.text in chunk.embedding_text


def test_document_sans_titre_utilise_le_nom_du_fichier():
    chunks = chunk_markdown("sans-titre.md", "Juste du texte, sans aucun titre.")
    assert len(chunks) == 1
    assert chunks[0].section == "sans-titre"


def test_sections_vides_ignorees_et_aucun_chunk_vide():
    chunks = chunk_markdown("doc.md", "# T\n\n## Vide\n\n## Pleine\n\nDu contenu.\n")
    assert all(c.text.strip() for c in chunks)
    assert [c.section for c in chunks] == ["T › Pleine"]


def test_texte_vide_donne_aucun_chunk():
    assert chunk_markdown("vide.md", "  \n\n") == []


PHRASE = "Le colis est pris en charge puis acheminé jusqu'à la plateforme. "


def _long_document() -> str:
    # Chaque paragraphe se termine par un repère unique, pour repérer un éventuel chevauchement.
    paragraphes = [f"{PHRASE * 3}Fin du bloc numéro {i}." for i in range(12)]
    return "# Long\n\n## Section\n\n" + "\n\n".join(paragraphes)


def test_repli_par_taille_aucun_chunk_ne_depasse_le_maximum():
    chunks = chunk_markdown("long.md", _long_document(), max_chars=500, overlap=100)
    assert len(chunks) > 3
    assert all(len(c.text) <= 500 for c in chunks)
    assert {c.section for c in chunks} == {"Long › Section"}


def test_chevauchement_entre_chunks_consecutifs():
    chunks = chunk_markdown("long.md", _long_document(), max_chars=500, overlap=100)
    for avant, apres in zip(chunks, chunks[1:], strict=False):
        assert avant.text[-40:] in apres.text


def test_sans_chevauchement_quand_il_vaut_zero():
    chunks = chunk_markdown("long.md", _long_document(), max_chars=500, overlap=0)
    for avant, apres in zip(chunks, chunks[1:], strict=False):
        assert avant.text[-40:] not in apres.text


def test_un_mot_plus_long_que_le_maximum_est_coupe():
    chunks = chunk_markdown("m.md", "# T\n\n## S\n\n" + "x" * 1200, max_chars=500, overlap=50)
    assert len(chunks) >= 3
    assert all(len(c.text) <= 500 for c in chunks)


def test_tableau_court_garde_ensemble():
    table = "| A | B |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |"
    chunks = chunk_markdown("t.md", f"# T\n\n## S\n\nIntro.\n\n{table}\n")
    assert any(table in c.text for c in chunks)


def test_tableau_long_coupe_par_lignes_avec_entete_repete():
    lignes = [f"| ligne {i} | valeur {i} |" for i in range(60)]
    table = "\n".join(["| Col1 | Col2 |", "|------|------|", *lignes])
    chunks = chunk_markdown("t.md", f"# T\n\n## S\n\n{table}\n", max_chars=400, overlap=0)
    assert len(chunks) > 1
    assert all(c.text.startswith("| Col1 | Col2 |") for c in chunks)
    assert all(len(c.text) <= 400 for c in chunks)
    corps = "\n".join(c.text for c in chunks)
    assert all(ligne in corps for ligne in lignes), "aucune ligne perdue"


def test_chunking_deterministe():
    assert chunk_markdown("long.md", _long_document()) == chunk_markdown(
        "long.md", _long_document()
    )


def test_parametres_incoherents_refuses():
    with pytest.raises(ValueError):
        chunk_markdown("d.md", DOC, max_chars=100, overlap=100)
    with pytest.raises(ValueError):
        chunk_markdown("d.md", DOC, max_chars=0, overlap=0)
    with pytest.raises(ValueError):
        chunk_markdown("d.md", DOC, max_chars=100, overlap=-1)


def test_corpus_exclut_readme_et_pieges(tmp_path):
    (tmp_path / "README.md").write_text("# R\n\nNe pas indexer.\n")
    (tmp_path / "PIEGES.md").write_text("# P\n\nNe pas indexer.\n")
    (tmp_path / "doc.md").write_text(DOC)
    fichiers = {c.file for c in chunk_corpus(tmp_path)}
    assert fichiers == {"doc.md"}
    assert EXCLUDED_FILES == {"README.md", "PIEGES.md"}


def test_corpus_inexistant_ou_vide_leve_une_erreur_claire(tmp_path):
    with pytest.raises(FileNotFoundError, match="corpus"):
        chunk_corpus(tmp_path / "absent")
    with pytest.raises(ValueError, match="aucun document"):
        chunk_corpus(tmp_path)


def test_vrai_corpus_tous_les_documents_sont_decoupes():
    chunks = chunk_corpus(CORPUS)
    fichiers = {c.file for c in chunks}
    attendus = {p.name for p in CORPUS.glob("*.md")} - EXCLUDED_FILES
    assert fichiers == attendus
    assert all(isinstance(c, Chunk) and len(c.text) <= 1000 for c in chunks)
    assert all(c.section for c in chunks)
    assert all(c.index >= 0 for c in chunks)


def test_vrai_corpus_la_grille_tarifaire_n_est_pas_coupee():
    chunks = chunk_corpus(CORPUS)
    grille = [c for c in chunks if c.file == "tarifs-transport.md" and "| Poids du colis" in c.text]
    assert len(grille) == 1
    assert "jusqu'à 5 kg" in grille[0].text
    assert "plus de 30 kg, jusqu'à 50 kg" in grille[0].text


@pytest.mark.parametrize(
    "bloc",
    [
        "| " + "a " * 60 + "|",  # ligne unique plus longue que le maximum
        "| " + "titre " * 40 + "|\n|---|---|",  # en-tête plus long que le maximum
        "| A | B |\n|---|---|",  # en-tête seul
    ],
)
def test_tableaux_degeneres_ne_perdent_aucun_texte(bloc):
    chunks = chunk_markdown("t.md", f"# T\n\n## S\n\n{bloc}\n", max_chars=100, overlap=0)
    assert chunks, "le contenu ne doit pas disparaître"
    assert all(len(c.text) <= 100 for c in chunks)
    corps = " ".join(c.text for c in chunks)
    assert all(mot in corps for mot in bloc.split())


def test_aucun_texte_perdu_sur_des_documents_aleatoires():
    import random

    hasard = random.Random(7)
    mots = ["colis", "zone", "tarif", "|", "5,00", "€", "livraison", "x" * 25]
    for _ in range(300):
        blocs = []
        for _ in range(hasard.randint(1, 5)):
            if hasard.random() < 0.4:
                lignes = [
                    " | ".join(hasard.choices(mots, k=3)) for _ in range(hasard.randint(1, 8))
                ]
                blocs.append(
                    "| H1 | H2 |\n|---|---|\n" + "\n".join(f"| {ligne} |" for ligne in lignes)
                )
            else:
                blocs.append(" ".join(hasard.choices(mots, k=hasard.randint(1, 60))))
        source = "\n\n".join(blocs)
        max_chars = hasard.randint(60, 200)
        chunks = chunk_markdown(
            "r.md", f"# T\n\n## S\n\n{source}\n", max_chars, hasard.randint(0, 40)
        )
        assert all(len(c.text) <= max_chars for c in chunks)
        corps = "\n".join(c.text for c in chunks)
        manquants = [m for m in set(source.split()) if m not in corps]
        assert not manquants, (source, manquants)


def test_une_cloture_de_code_ne_se_ferme_qu_avec_son_propre_marqueur():
    texte = "# T\n\n## A\n\n```\n~~~\n# pas un titre\n```\n\n## B\n\nTexte B.\n"
    sections = {c.section for c in chunk_markdown("c.md", texte)}
    assert "T › B" in sections
    assert not any("pas un titre" in s for s in sections)


def test_exclusion_insensible_a_la_casse(tmp_path):
    (tmp_path / "readme.md").write_text("# R\n\nMeta.\n")
    (tmp_path / "Pieges.MD").write_text("# P\n\nMeta.\n")
    (tmp_path / "doc.md").write_text(DOC)
    assert {c.file for c in chunk_corpus(tmp_path)} == {"doc.md"}


def test_en_tete_conserve_quand_toutes_les_lignes_sont_trop_longues():
    lignes = [f"| {'donnee ' * (8 + i)}| {i} |" for i in range(4)]
    bloc = "\n".join(["| a | b |", "|---|---|", *lignes])
    chunks = chunk_markdown("t.md", f"# T\n\n## S\n\n{bloc}\n", max_chars=40, overlap=0)
    assert all(len(c.text) <= 40 for c in chunks)
    corps = " ".join(c.text for c in chunks)
    assert all(mot in corps for mot in bloc.split())


def test_fichier_avec_bom_garde_son_titre(tmp_path):
    (tmp_path / "bom.md").write_bytes("﻿# Titre\n\n## Section\n\nDu texte.\n".encode())
    assert [c.section for c in chunk_corpus(tmp_path)] == ["Titre › Section"]
