import pytest

from src.ingest import IngestError, chunk_id, main, run_ingest
from src.rag.chunking import chunk_corpus
from src.rag.store import VectorStore
from tests.conftest import FakeEmbedder

DOC_A = """# Alpha

## Livraison

Le colis est livré sous deux jours ouvrés en France métropolitaine.

## Retours

Le retour est possible pendant quatorze jours après la livraison.
"""
DOC_B = """# Beta

## Tarifs

Le tarif dépend de la zone et du poids du colis expédié.
"""


@pytest.fixture
def corpus(tmp_path):
    d = tmp_path / "corpus"
    d.mkdir()
    (d / "alpha.md").write_text(DOC_A, encoding="utf-8")
    (d / "beta.md").write_text(DOC_B, encoding="utf-8")
    (d / "README.md").write_text("# Meta\n\nNe pas indexer.\n", encoding="utf-8")
    (d / "PIEGES.md").write_text("# Pièges\n\nNe pas indexer.\n", encoding="utf-8")
    return d


@pytest.fixture
def index(tmp_path):
    return tmp_path / "index"


def _ingest(corpus, index, embedders, models=("primary",)):
    return run_ingest(corpus, index, models, lambda m: embedders[m])


def test_premiere_ingestion_remplit_l_index_avec_les_metadonnees(corpus, index):
    emb = FakeEmbedder("primary")
    rapport = _ingest(corpus, index, {"primary": emb})
    attendus = chunk_corpus(corpus)
    assert rapport.chunks == rapport.added == len(attendus) > 0
    assert (rapport.unchanged, rapport.removed, rapport.files) == (0, 0, 2)
    with VectorStore(index) as store:
        assert store.count() == len(attendus)
        assert store.model == "primary"
        payloads = store.payloads()
    assert {p["file"] for p in payloads} == {"alpha.md", "beta.md"}
    for p in payloads:
        assert set(p) >= {"file", "section", "chunk", "text"}
    assert any(p["section"] == "Alpha › Retours" for p in payloads)


def test_readme_et_pieges_ne_sont_pas_indexes(corpus, index):
    _ingest(corpus, index, {"primary": FakeEmbedder("primary")})
    with VectorStore(index) as store:
        assert {p["file"] for p in store.payloads()}.isdisjoint({"README.md", "PIEGES.md"})


def test_relancer_est_idempotent_sans_doublon_ni_appel(corpus, index):
    emb = FakeEmbedder("primary")
    _ingest(corpus, index, {"primary": emb})
    appels = emb.texts_embedded
    rapport = _ingest(corpus, index, {"primary": emb})
    assert rapport.added == 0 and rapport.removed == 0
    assert rapport.unchanged == rapport.chunks
    assert emb.texts_embedded == appels, "aucun embedding recalculé"
    with VectorStore(index) as store:
        assert store.count() == rapport.chunks


def test_fichier_modifie_seuls_les_chunks_changes_sont_recalcules(corpus, index):
    emb = FakeEmbedder("primary")
    avant = _ingest(corpus, index, {"primary": emb})
    (corpus / "beta.md").write_text(DOC_B.replace("poids", "volume"), encoding="utf-8")
    emb.calls.clear()
    rapport = _ingest(corpus, index, {"primary": emb})
    assert rapport.added == 1 and rapport.removed == 1
    assert rapport.unchanged == avant.chunks - 1
    assert emb.texts_embedded == 1
    with VectorStore(index) as store:
        assert store.count() == avant.chunks
        assert any("volume" in p["text"] for p in store.payloads())
        assert not any("poids du colis" in p["text"] for p in store.payloads())


def test_fichier_supprime_ses_chunks_disparaissent(corpus, index):
    emb = FakeEmbedder("primary")
    _ingest(corpus, index, {"primary": emb})
    (corpus / "beta.md").unlink()
    rapport = _ingest(corpus, index, {"primary": emb})
    assert rapport.removed >= 1 and rapport.added == 0
    with VectorStore(index) as store:
        assert {p["file"] for p in store.payloads()} == {"alpha.md"}


def test_repli_sur_le_second_modele_quand_le_premier_echoue(corpus, index):
    embedders = {
        "primary": FakeEmbedder("primary", fail=True),
        "repli": FakeEmbedder("repli", dim=4),
    }
    rapport = _ingest(corpus, index, embedders, models=("primary", "repli"))
    assert rapport.model == "repli"
    with VectorStore(index) as store:
        assert store.model == "repli"
        assert store.count() == rapport.chunks


def test_changement_de_modele_reconstruit_l_index(corpus, index):
    _ingest(corpus, index, {"a": FakeEmbedder("a", dim=8)}, models=("a",))
    rapport = _ingest(corpus, index, {"b": FakeEmbedder("b", dim=4)}, models=("b",))
    assert rapport.rebuilt is True
    assert rapport.added == rapport.chunks and rapport.unchanged == 0
    with VectorStore(index) as store:
        assert store.model == "b"
        assert store.count() == rapport.chunks


def test_les_deux_modeles_en_echec_leve_une_erreur_et_garde_l_index(corpus, index):
    bons = {"primary": FakeEmbedder("primary")}
    _ingest(corpus, index, bons)
    pannes = {
        "primary": FakeEmbedder("primary", fail=True),
        "repli": FakeEmbedder("repli", fail=True),
    }
    (corpus / "gamma.md").write_text(
        "# Gamma\n\n## Nouveau\n\nContenu nouveau.\n", encoding="utf-8"
    )
    with pytest.raises(IngestError, match="embeddings"):
        _ingest(corpus, index, pannes, models=("primary", "repli"))
    with VectorStore(index) as store:
        assert store.model == "primary"
        assert {p["file"] for p in store.payloads()} == {"alpha.md", "beta.md"}


def test_corpus_absent_ou_vide_erreur_claire(tmp_path, index):
    emb = {"primary": FakeEmbedder("primary")}
    with pytest.raises(IngestError, match="corpus"):
        _ingest(tmp_path / "absent", index, emb)
    vide = tmp_path / "vide"
    vide.mkdir()
    with pytest.raises(IngestError, match="aucun document"):
        _ingest(vide, index, emb)


def test_identifiant_stable_et_sensible_au_contenu():
    a, b = chunk_corpus_from("Texte un"), chunk_corpus_from("Texte deux")
    assert chunk_id(a) == chunk_id(chunk_corpus_from("Texte un"))
    assert chunk_id(a) != chunk_id(b)


def chunk_corpus_from(texte: str):
    from src.rag.chunking import chunk_markdown

    return chunk_markdown("x.md", f"# T\n\n## S\n\n{texte}\n")[0]


def test_cli_affiche_un_resume_lisible(corpus, index, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    emb = FakeEmbedder("qwen/qwen3-embedding-8b")
    code = main(
        ["--corpus", str(corpus), "--index", str(index)],
        embedder_factory=lambda model: emb,
        env_file=None,
    )
    sortie = capsys.readouterr().out
    assert code == 0
    assert "chunks" in sortie
    assert "qwen/qwen3-embedding-8b" in sortie


def test_cli_sans_cle_echoue_proprement(corpus, index, monkeypatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    code = main(["--corpus", str(corpus), "--index", str(index)], env_file=None)
    assert code == 2
    assert "OPENROUTER_API_KEY" in capsys.readouterr().err


def test_cli_corpus_absent_code_de_sortie_non_nul(tmp_path, index, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    code = main(
        ["--corpus", str(tmp_path / "absent"), "--index", str(index)],
        embedder_factory=lambda model: FakeEmbedder(model),
        env_file=None,
    )
    assert code == 1
    assert "corpus" in capsys.readouterr().err


def test_inserer_une_section_en_tete_ne_recalcule_que_la_nouvelle(corpus, index):
    emb = FakeEmbedder("primary")
    _ingest(corpus, index, {"primary": emb})
    nouveau = DOC_A.replace(
        "## Livraison", "## Contacts\n\nÉcrire au service client.\n\n## Livraison"
    )
    (corpus / "alpha.md").write_text(nouveau, encoding="utf-8")
    emb.calls.clear()
    rapport = _ingest(corpus, index, {"primary": emb})
    assert emb.texts_embedded == 1
    assert rapport.added == 1 and rapport.removed == 0
    attendus = {(c.file, c.section): c.index for c in chunk_corpus(corpus)}
    with VectorStore(index) as store:
        reels = {(p["file"], p["section"]): p["chunk"] for p in store.payloads()}
    assert reels == attendus, "les numéros de chunk des chunks inchangés sont remis à jour"


def test_deux_chunks_identiques_gardent_deux_points(corpus, index):
    (corpus / "gamma.md").write_text(
        "# G\n\n## S\n\nMême texte.\n\n## S\n\nMême texte.\n", encoding="utf-8"
    )
    rapport = _ingest(corpus, index, {"primary": FakeEmbedder("primary")})
    with VectorStore(index) as store:
        assert store.count() == rapport.chunks == len(chunk_corpus(corpus))


def test_corpus_sans_contenu_erreur_claire_et_index_intact(corpus, index):
    emb = {"primary": FakeEmbedder("primary")}
    _ingest(corpus, index, emb)
    for f in ("alpha.md", "beta.md"):
        (corpus / f).write_text("   \n\n", encoding="utf-8")
    with pytest.raises(IngestError, match="aucun contenu"):
        _ingest(corpus, index, emb)
    with VectorStore(index) as store:
        assert store.count() > 0


def test_index_orphelin_sans_collection_est_reconstruit(corpus, index):
    import shutil

    emb = FakeEmbedder("primary")
    _ingest(corpus, index, {"primary": emb})
    shutil.rmtree(index / "qdrant")
    rapport = _ingest(corpus, index, {"primary": emb})
    assert rapport.added == rapport.chunks


def test_dimension_differente_pour_le_meme_modele_erreur_claire(corpus, index):
    _ingest(corpus, index, {"primary": FakeEmbedder("primary", dim=8)})
    (corpus / "gamma.md").write_text("# G\n\n## S\n\nNouveau.\n", encoding="utf-8")
    with pytest.raises(IngestError, match="--rebuild"):
        _ingest(corpus, index, {"primary": FakeEmbedder("primary", dim=4)})


def test_rebuild_force_la_reconstruction_et_autorise_le_retour_au_modele_principal(corpus, index):
    _ingest(
        corpus,
        index,
        {"primary": FakeEmbedder("primary", fail=True), "repli": FakeEmbedder("repli")},
        models=("primary", "repli"),
    )
    with VectorStore(index) as store:
        assert store.model == "repli"
    rapport = run_ingest(
        corpus,
        index,
        ("primary", "repli"),
        lambda m: FakeEmbedder(m),
        rebuild=True,
    )
    assert rapport.model == "primary" and rapport.rebuilt is True


def test_dossier_d_index_verrouille_erreur_claire(corpus, index):
    with VectorStore(index), pytest.raises(IngestError, match="verrouill"):
        _ingest(corpus, index, {"primary": FakeEmbedder("primary")})


def test_cli_rebuild_et_avertissement_repli(corpus, index, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("EMBEDDING_MODEL", "principal/x")
    monkeypatch.setenv("EMBEDDING_FALLBACK_MODEL", "repli/y")
    embedders = {
        "principal/x": FakeEmbedder("principal/x", fail=True),
        "repli/y": FakeEmbedder("repli/y"),
    }
    code = main(
        ["--corpus", str(corpus), "--index", str(index)],
        embedder_factory=lambda m: embedders[m],
        env_file=None,
    )
    sortie = capsys.readouterr().out
    assert code == 0 and "repli/y" in sortie and "--rebuild" in sortie
    embedders["principal/x"].fail = False
    code = main(
        ["--corpus", str(corpus), "--index", str(index), "--rebuild"],
        embedder_factory=lambda m: embedders[m],
        env_file=None,
    )
    sortie = capsys.readouterr().out
    assert code == 0 and "principal/x" in sortie and "--rebuild" not in sortie


def test_index_d_un_ancien_format_est_reconstruit_automatiquement(corpus, index):
    import json

    emb = FakeEmbedder("primary")
    _ingest(corpus, index, {"primary": emb})
    meta = index / "meta.json"
    donnees = json.loads(meta.read_text())
    del donnees["schema"]
    meta.write_text(json.dumps(donnees))
    rapport = _ingest(corpus, index, {"primary": FakeEmbedder("primary")})
    assert rapport.added == rapport.chunks and rapport.unchanged == 0
    with VectorStore(index) as store:
        assert store.model == "primary" and store.count() == rapport.chunks
