import pytest

from src.ingest import run_ingest
from src.rag.errors import RagError
from src.rag.retrieval import BM25, Retriever, rrf_fuse, tokenize
from tests.conftest import BagEmbedder

DOCS = {
    "livraison.md": (
        "# Livraison\n\n## Dommages\n\nTout dommage doit être signalé dans les sept jours "
        "après la livraison avec des photos.\n\n## Absence\n\nEn cas d'absence du destinataire "
        "le colis est déposé en point relais.\n"
    ),
    "tarifs.md": (
        "# Tarifs\n\n## Zones\n\nLa zone un couvre la France métropolitaine.\n\n"
        "## Carburant\n\nLe supplément carburant représente huit virgule cinq pour cent "
        "du transport.\n"
    ),
    "douane.md": (
        "# Douane\n\n## Documents\n\nLa facture commerciale et le numéro EORI sont "
        "obligatoires pour le Royaume-Uni.\n"
    ),
}


@pytest.fixture
def index(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for nom, texte in DOCS.items():
        (corpus / nom).write_text(texte, encoding="utf-8")
    run_ingest(corpus, tmp_path / "index", ("bag/model",), lambda m: BagEmbedder(m))
    return tmp_path / "index"


# --- Tokenisation et BM25 -------------------------------------------------------------


def test_tokenisation_insensible_a_la_casse_et_aux_accents():
    assert tokenize("Délai") == tokenize("DELAI") == tokenize("délai")


def test_tokenisation_retire_les_mots_vides_et_normalise_le_pluriel():
    assert tokenize("le délai de la livraison") == tokenize("délais livraison")
    assert tokenize("d'un colis") == ["coli"]


def test_bm25_le_document_qui_contient_le_terme_passe_devant():
    docs = [tokenize(t) for t in ("colis perdu", "tarif zone", "douane eori")]
    scores = BM25(docs).scores(tokenize("eori"))
    assert scores[2] > 0 and scores[0] == scores[1] == 0


def test_bm25_terme_inconnu_ou_requete_vide_donne_zero():
    bm25 = BM25([tokenize("colis perdu"), tokenize("tarif zone")])
    assert bm25.scores(tokenize("islande")) == [0.0, 0.0]
    assert bm25.scores([]) == [0.0, 0.0]


def test_bm25_un_terme_rare_pese_plus_qu_un_terme_courant():
    docs = [tokenize("colis livraison"), tokenize("colis retour"), tokenize("colis eori")]
    bm25 = BM25(docs)
    assert bm25.scores(tokenize("eori"))[2] > bm25.scores(tokenize("colis"))[2]


def test_bm25_un_document_court_passe_devant_a_frequence_egale():
    docs = [tokenize("zone"), tokenize("zone " + "mot " * 30)]
    court, long_ = BM25(docs).scores(tokenize("zone"))
    assert court > long_


def test_bm25_corpus_vide():
    assert BM25([]).scores(tokenize("zone")) == []


# --- Fusion RRF -----------------------------------------------------------------------


def test_rrf_formule_et_ordre():
    fusion = rrf_fuse([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert [i for i, _ in fusion] == ["a", "b", "c", "d"]
    scores = dict(fusion)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["c"] == pytest.approx(1 / 63)


def test_rrf_un_element_present_dans_les_deux_listes_passe_devant():
    fusion = rrf_fuse([["x", "y"], ["y"]])
    assert fusion[0][0] == "y"


def test_rrf_listes_vides():
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []


# --- Retriever ------------------------------------------------------------------------


def test_le_retriever_utilise_le_modele_de_l_index(index):
    modeles = []

    def fabrique(modele):
        modeles.append(modele)
        return BagEmbedder(modele)

    with Retriever.from_index(index, fabrique) as retriever:
        retriever.search("dommage livraison")
    assert modeles == ["bag/model"]


def test_recherche_renvoie_la_section_pertinente_avec_ses_metadonnees(index):
    with Retriever.from_index(index, lambda m: BagEmbedder(m)) as retriever:
        resultat = retriever.search("signaler un dommage après la livraison", top_k=3)
    premier = resultat.hits[0]
    assert (premier.file, premier.section) == ("livraison.md", "Livraison › Dommages")
    assert "sept jours" in premier.text
    assert premier.citation == "[livraison.md › Livraison › Dommages]"
    assert premier.dense is not None and premier.score > 0


def test_top_k_configurable(index):
    with Retriever.from_index(index, lambda m: BagEmbedder(m)) as retriever:
        assert len(retriever.search("livraison colis", top_k=1).hits) == 1
        assert len(retriever.search("livraison colis", top_k=3).hits) == 3
        assert len(retriever.search("livraison colis", top_k=50).hits) <= 5


def test_resultats_tries_par_score_rrf_decroissant(index):
    with Retriever.from_index(index, lambda m: BagEmbedder(m)) as retriever:
        scores = [h.score for h in retriever.search("livraison colis zone", top_k=5).hits]
    assert scores == sorted(scores, reverse=True)


def test_un_terme_lexical_rare_remonte_son_chunk(index):
    with Retriever.from_index(index, lambda m: BagEmbedder(m)) as retriever:
        hits = retriever.search("EORI", top_k=2).hits
    assert hits[0].file == "douane.md"
    assert hits[0].bm25 is not None


def test_meilleure_similarite_est_celle_du_premier_chunk_dense(index):
    with Retriever.from_index(index, lambda m: BagEmbedder(m)) as retriever:
        proche = retriever.search("signaler un dommage après la livraison")
        loin = retriever.search("Islande aurores boréales")
    assert proche.best_similarity > 0.3
    assert loin.best_similarity < 0.15
    assert 0.0 <= loin.best_similarity <= proche.best_similarity <= 1.0


def test_question_vide_refusee(index):
    with Retriever.from_index(index, lambda m: BagEmbedder(m)) as retriever:
        with pytest.raises(ValueError):
            retriever.search("   ")
        with pytest.raises(ValueError):
            retriever.search("ok", top_k=0)


def test_index_absent_ou_vide_erreur_claire(tmp_path):
    with pytest.raises(RagError, match="ingest"):
        Retriever.from_index(tmp_path / "vide", lambda m: BagEmbedder(m))


def test_index_verrouille_par_un_autre_processus_erreur_claire(index):
    from src.rag.store import VectorStore

    with VectorStore(index), pytest.raises(RagError, match="verrouill"):
        Retriever.from_index(index, lambda m: BagEmbedder(m))


# --- Durcissement après relecture ----------------------------------------------------


class FauxIndex:
    """Index factice : des enregistrements et des scores denses imposés."""

    def __init__(self, scores):
        self._payloads = {
            f"id{i}": {"file": f"d{i}.md", "section": f"S{i}", "text": f"texte numéro {i} colis"}
            for i in range(3)
        }
        self._scores = scores

    def records(self):
        return self._payloads

    def search(self, vector, limit):
        return [(f"id{i}", s, self._payloads[f"id{i}"]) for i, s in self._scores]

    def close(self):
        pass


def test_les_negations_gardent_leur_signal_lexical():
    assert tokenize("sans signature") != tokenize("signature")
    assert tokenize("pas de frais")[0] == "pas"
    assert tokenize("plus de 30 kg")[0].startswith("plu")


def test_score_dense_non_fini_ecarte_et_negatif_ramene_a_zero():
    faux = FauxIndex([(0, float("nan")), (1, -0.2), (2, 0.5)])
    resultat = Retriever(faux, BagEmbedder()).search("question sans lien", top_k=5)
    denses = {h.id: h.dense for h in resultat.hits if h.dense is not None}
    assert denses == {"id1": 0.0, "id2": 0.5}, "NaN écarté, cosinus négatif ramené à 0"
    assert resultat.best_similarity == 0.5


def test_sans_resultat_dense_les_extraits_lexicaux_ont_dense_none():
    resultat = Retriever(FauxIndex([]), BagEmbedder()).search("texte numéro 1", top_k=3)
    assert resultat.hits, "BM25 seul suffit à retrouver l'extrait"
    assert all(h.dense is None and h.bm25 for h in resultat.hits)
    assert resultat.best_similarity == 0.0
