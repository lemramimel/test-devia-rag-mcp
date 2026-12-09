"""Reranking des candidats : client OpenRouter, mode de recherche, repli, mesure."""

import json
import logging
import os

import httpx
import pytest

from src.config import ConfigError, load_settings
from src.rag.errors import RagError
from src.rag.rerank import OpenRouterReranker, RerankError
from src.rag.retrieval import Retriever
from tests.conftest import BagEmbedder
from tests.test_evaluation import ENV, lancer
from tests.test_retrieval import DOCS, index  # noqa: F401  (fixture)


class FauxReranker:
    """Classe les documents par un score choisi ; garde les appels pour les vérifier."""

    def __init__(self, score=None, erreur: Exception | None = None):
        self.score = score or (lambda requete, doc: -len(doc))
        self.erreur = erreur
        self.appels: list[tuple[str, list[str]]] = []

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        self.appels.append((query, list(documents)))
        if self.erreur:
            raise self.erreur
        return [self.score(query, d) for d in documents]


def _client(handler) -> OpenRouterReranker:
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenRouterReranker("cle-de-test", "cohere/rerank-5-fast", client=http)


# --- Client OpenRouter ------------------------------------------------------------------


def test_le_client_envoie_la_requete_et_range_les_scores_par_position():
    vu = {}

    def handler(req: httpx.Request) -> httpx.Response:
        vu["url"], vu["auth"], vu["json"] = str(req.url), req.headers["authorization"], req.read()
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.1},
                ]
            },
        )

    scores = _client(handler).rerank("délai ?", ["a", "b"])
    assert scores == [0.1, 0.9]
    assert vu["url"] == "https://openrouter.ai/api/v1/rerank"
    assert vu["auth"] == "Bearer cle-de-test"
    corps = json.loads(vu["json"])
    assert corps["model"] == "cohere/rerank-5-fast"
    assert corps["query"] == "délai ?" and corps["documents"] == ["a", "b"]


@pytest.mark.parametrize(
    "reponse",
    [
        httpx.Response(500, text="panne"),
        httpx.Response(200, text="pas du json"),
        httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.5}]}),  # manque 1
        httpx.Response(200, json={"results": [{"index": 5, "relevance_score": 0.5}] * 2}),
        httpx.Response(
            200,
            json={
                "results": [
                    {"index": 0, "relevance_score": "x"},
                    {"index": 1, "relevance_score": 1},
                ]
            },
        ),
        httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 1}] * 2}),  # doublon
        httpx.Response(200, json={"data": []}),
    ],
)
def test_reponse_inutilisable_leve_rerank_error(reponse):
    with pytest.raises(RerankError):
        _client(lambda req: reponse).rerank("q", ["a", "b"])


def test_delai_ou_reseau_coupe_leve_rerank_error():
    def handler(req):
        raise httpx.ConnectTimeout("trop long")

    with pytest.raises(RerankError):
        _client(handler).rerank("q", ["a"])


def test_liste_vide_ou_requete_vide_refusees():
    r = _client(lambda req: httpx.Response(200, json={"results": []}))
    assert r.rerank("q", []) == []
    with pytest.raises(ValueError):
        r.rerank(" ", ["a"])


# --- Mode de recherche -------------------------------------------------------------------


def test_mode_rerank_classe_les_candidats_selon_le_reranker(index):  # noqa: F811
    faux = FauxReranker(lambda q, d: 1.0 if "carburant" in d.lower() else 0.0)
    with Retriever.from_index(index, lambda m: BagEmbedder(m), reranker=faux) as r:
        res = r.search("zone", top_k=2, mode="rerank")
    assert res.hits[0].section.endswith("Carburant")
    assert len(res.hits) == 2


def test_le_reranker_recoit_les_candidats_hybrides_avec_leur_section(index):  # noqa: F811
    faux = FauxReranker()
    with Retriever.from_index(index, lambda m: BagEmbedder(m), reranker=faux) as r:
        hybride = r.search("supplément carburant", top_k=3, mode="hybrid")
        r.search("supplément carburant", top_k=3, mode="rerank")
    requete, docs = faux.appels[0]
    assert requete == "supplément carburant"
    assert len(docs) >= 3
    assert any(hybride.hits[0].section in d and hybride.hits[0].text in d for d in docs)


def test_le_seuil_reste_fonde_sur_la_similarite_dense(index):  # noqa: F811
    faux = FauxReranker(lambda q, d: 0.99)
    with Retriever.from_index(index, lambda m: BagEmbedder(m), reranker=faux) as r:
        rerank = r.search("supplément carburant", top_k=3, mode="rerank")
        dense = r.search("supplément carburant", top_k=3, mode="dense")
    assert rerank.best_similarity == dense.best_similarity


def test_mode_rerank_sans_reranker_est_refuse(index):  # noqa: F811
    with Retriever.from_index(index, lambda m: BagEmbedder(m)) as r:
        with pytest.raises(ValueError, match="reranker"):
            r.search("carburant", mode="rerank")


def test_sans_reranker_la_recherche_par_defaut_est_hybride(index):  # noqa: F811
    with Retriever.from_index(index, lambda m: BagEmbedder(m)) as r:
        assert [h.id for h in r.search("carburant", top_k=3).hits] == [
            h.id for h in r.search("carburant", top_k=3, mode="hybrid").hits
        ]


def test_avec_reranker_la_recherche_par_defaut_est_rerankee(index):  # noqa: F811
    faux = FauxReranker(lambda q, d: 1.0 if "relais" in d else 0.0)
    with Retriever.from_index(index, lambda m: BagEmbedder(m), reranker=faux) as r:
        assert r.search("zone", top_k=1).hits[0].text.count("relais") == 1


def test_panne_du_reranker_repli_sur_l_hybride_et_journalise(index, caplog):  # noqa: F811
    faux = FauxReranker(erreur=RerankError("panne simulée"))
    with Retriever.from_index(index, lambda m: BagEmbedder(m), reranker=faux) as r:
        with caplog.at_level(logging.WARNING, logger="rag"):
            res = r.search("supplément carburant", top_k=3)
        attendu = r.search("supplément carburant", top_k=3, mode="hybrid")
    assert [h.id for h in res.hits] == [h.id for h in attendu.hits]
    assert any(
        "panne simulée" in rec.getMessage() or "rerank" in rec.getMessage().lower()
        for rec in caplog.records
    )


def test_panne_du_reranker_en_mode_explicite_est_une_erreur(index):  # noqa: F811
    faux = FauxReranker(erreur=RerankError("panne simulée"))
    with Retriever.from_index(index, lambda m: BagEmbedder(m), reranker=faux) as r:
        with pytest.raises(RagError, match="panne simulée"):
            r.search("carburant", mode="rerank")


# --- Configuration -----------------------------------------------------------------------


def _settings(tmp_path, extra="", monkeypatch=None):
    for nom in ("RERANK_MODEL", "RERANK_CANDIDATES"):
        os.environ.pop(nom, None)
    f = tmp_path / ".env"
    f.write_text("OPENROUTER_API_KEY=k\n" + extra)
    return load_settings(env_file=str(f))


def test_configuration_par_defaut_et_desactivation(tmp_path):
    s = _settings(tmp_path)
    assert s.rerank_model == "cohere/rerank-5-fast" and s.rerank_candidates == 20
    assert _settings(tmp_path, "RERANK_MODEL=\n").rerank_model == ""


def test_candidats_du_reranking_positifs(tmp_path):
    with pytest.raises(ConfigError, match="RERANK_CANDIDATES"):
        _settings(tmp_path, "RERANK_CANDIDATES=0\n")


# --- Mesure par le script d'évaluation ---------------------------------------------------


def test_le_rapport_compare_hybride_et_hybride_reranke(tmp_path):
    sortie = tmp_path / "r.md"
    f = tmp_path / ".env"
    f.write_text(ENV)
    code = lancer(["--output", str(sortie), "--skip-agent"], str(f), reranker=FauxReranker())
    assert code == 0
    texte = sortie.read_text(encoding="utf-8")
    assert "hybride + reranking" in texte
    assert "dense" in texte and "| hybride |" in texte


def test_sans_reranker_le_rapport_reste_celui_d_avant(tmp_path):
    sortie = tmp_path / "r.md"
    f = tmp_path / ".env"
    f.write_text(ENV)
    assert lancer(["--output", str(sortie), "--skip-agent"], str(f)) == 0
    assert "reranking" not in sortie.read_text(encoding="utf-8")


# --- Relecture : bornes, anti-hallucination de bout en bout, balayage du seuil -----------


def test_nombre_de_candidats_respecte(index):  # noqa: F811
    faux = FauxReranker()
    with Retriever.from_index(
        index, lambda m: BagEmbedder(m), reranker=faux, rerank_candidates=2
    ) as r:
        res = r.search("supplément carburant", top_k=1, mode="rerank")
    assert len(faux.appels[0][1]) == 2 and len(res.hits) == 1


def test_candidats_non_positifs_refuses(index):  # noqa: F811
    with pytest.raises(ValueError, match="rerank_candidates"):
        Retriever.from_index(index, lambda m: BagEmbedder(m), rerank_candidates=0)


def test_nombre_de_scores_inattendu_est_une_erreur(index):  # noqa: F811
    class Court:
        def rerank(self, query, documents):
            return [1.0]

    with Retriever.from_index(index, lambda m: BagEmbedder(m), reranker=Court()) as r:
        with pytest.raises(RagError, match="scores"):
            r.search("carburant", top_k=3, mode="rerank")


def test_le_client_ignore_proxy_et_redirections():
    reranker = OpenRouterReranker("k", "m")
    assert reranker._client.follow_redirects is False
    assert reranker._client.trust_env is False


def test_un_reranker_enthousiaste_ne_leve_pas_le_refus_hors_corpus(index):  # noqa: F811
    from src.rag.answer import NOT_FOUND_MESSAGE, RagAnswerer
    from tests.conftest import FakeLLM

    llm = FakeLLM()  # aucun appel attendu : le refus précède toute génération
    faux = FauxReranker(lambda q, d: 0.99)
    with Retriever.from_index(index, lambda m: BagEmbedder(m), reranker=faux) as r:
        rep = RagAnswerer(r, llm, "m", threshold=0.9, top_k=3).answer("zzz qqq xxx www")
    assert rep.in_corpus is False and rep.sources == [] and rep.answer == NOT_FOUND_MESSAGE
    assert llm.calls == []


def test_le_balayage_du_seuil_n_appelle_pas_le_reranker(tmp_path):
    faux = FauxReranker()
    f = tmp_path / ".env"
    f.write_text(ENV)
    assert lancer(["--output", str(tmp_path / "r.md"), "--skip-agent"], str(f), reranker=faux) == 0
    nb_questions = len(
        [q for q in __import__("src.evaluation.__main__", fromlist=["x"])._questions_du_corpus()]
    )
    # un appel par question du corpus et par modèle d'embeddings (2), jamais pour le seuil
    assert len(faux.appels) == nb_questions * 2
