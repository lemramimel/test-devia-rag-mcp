"""Évaluation : jeu de questions, métriques, comparaisons, calibrage du seuil, commande unique."""

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from src.agent.loop import AgentResult, ToolTrace
from src.agent.tools import McpConnectionError
from src.evaluation import __main__ as cli
from src.evaluation.dataset import EXTRA_ANSWERABLE, EXTRA_UNANSWERABLE, QUESTIONS, Question
from src.evaluation.metrics import (
    grade_agent,
    recommend_threshold,
    retrieval_metrics,
    sweep_thresholds,
)
from src.ingest import run_ingest
from src.rag.embeddings import EmbeddingError
from src.rag.retrieval import Retriever
from tests.conftest import BagEmbedder
from tests.test_retrieval import DOCS

CORPUS = Path(__file__).resolve().parents[1] / "corpus"
RAG = "rechercher_corpus"
OUTILS_MCP = {
    "calcul": {"calculer_frais_expedition", "appliquer_remise", "convertir_devise"},
    "commandes": {"statut_commande", "commandes_en_retard", "rechercher_commandes_client"},
    "web": {"jours_feries"},
}


# --- Jeu de questions -----------------------------------------------------------------------


def test_dix_questions_aux_identifiants_uniques():
    assert len(QUESTIONS) == 10
    assert len({q.id for q in QUESTIONS}) == 10


def test_les_quatre_categories_sont_representees():
    assert {q.category for q in QUESTIONS} == {"rag", "mcp", "hybride", "inconnu"}


def test_au_moins_deux_domaines_mcp_sont_interroges():
    appeles = set().union(*(q.expected_tools for q in QUESTIONS))
    domaines = [d for d, outils in OUTILS_MCP.items() if appeles & outils]
    assert len(domaines) >= 2


def test_attentes_coherentes_avec_la_categorie():
    for q in QUESTIONS:
        mcp = q.expected_tools - {RAG}
        if q.category == "rag":
            assert q.expected_tools == {RAG} and q.expected_sources
        elif q.category == "mcp":
            assert mcp and RAG not in q.expected_tools
        elif q.category == "hybride":
            assert mcp and RAG in q.expected_tools and q.expected_sources
        else:
            assert q.expect_refusal and q.expected_tools == {RAG} and not q.expected_sources


def test_les_sources_attendues_existent_dans_le_corpus_et_les_outils_dans_le_serveur():
    from mcp_server.server import create_server

    serveur = {t.name for t in asyncio.run(create_server().list_tools())} | {RAG}
    for q in [*QUESTIONS, *EXTRA_ANSWERABLE, *EXTRA_UNANSWERABLE]:
        for f in q.expected_sources:
            assert (CORPUS / f).is_file(), f"{q.id} : {f}"
        assert q.expected_tools <= serveur, q.id


def test_jeux_complementaires_pour_la_comparaison_et_le_calibrage():
    assert len(EXTRA_ANSWERABLE) >= 5 and len(EXTRA_UNANSWERABLE) >= 5
    assert all(q.expected_sources for q in EXTRA_ANSWERABLE)
    assert all(q.expect_refusal for q in EXTRA_UNANSWERABLE)
    ids = [q.id for q in [*QUESTIONS, *EXTRA_ANSWERABLE, *EXTRA_UNANSWERABLE]]
    assert len(ids) == len(set(ids))


# --- Retriever : recherche dense seule --------------------------------------------------------


@pytest.fixture
def index(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for nom, texte in DOCS.items():
        (corpus / nom).write_text(texte, encoding="utf-8")
    run_ingest(corpus, tmp_path / "index", ("bag/model",), lambda m: BagEmbedder(m))
    return tmp_path / "index"


def test_recherche_dense_seule_classe_par_similarite_dense(index):
    with Retriever.from_index(index, lambda m: BagEmbedder(m)) as r:
        dense = r.search("supplément carburant transport", top_k=3, mode="dense")
        hybride = r.search("supplément carburant transport", top_k=3)
    scores = [h.dense for h in dense.hits]
    assert all(s is not None for s in scores)
    assert scores == sorted(scores, reverse=True)
    assert dense.best_similarity == hybride.best_similarity


def test_mode_de_recherche_inconnu_refuse(index):
    with Retriever.from_index(index, lambda m: BagEmbedder(m)) as r, pytest.raises(ValueError):
        r.search("carburant", mode="lexical")


# --- Notation de l'agent ----------------------------------------------------------------------


def trace(nom, ok=True, **resultat):
    return ToolTrace(nom, {}, 0.01, ok, None if ok else "x", result=json.dumps(resultat))


def rag_trace(in_corpus, *fichiers):
    return trace(
        RAG,
        in_corpus=in_corpus,
        sources=[{"file": f, "section": "S"} for f in fichiers],
        answer="r",
    )


def resultat(*traces):
    return AgentResult(answer="réponse", trace=list(traces))


Q_RAG = Question("r", "q", "rag", frozenset({RAG}), frozenset({"a.md"}))
Q_MCP = Question("m", "q", "mcp", frozenset({"convertir_devise"}))
Q_HYB = Question("h", "q", "hybride", frozenset({RAG, "appliquer_remise"}), frozenset({"a.md"}))
Q_INC = Question("u", "q", "inconnu", frozenset({RAG}), frozenset(), expect_refusal=True)
Q_DEUX = Question("d", "q", "rag", frozenset({RAG}), frozenset({"a.md", "b.md"}))


def test_rag_correct_outil_source_et_pas_de_refus():
    g = grade_agent(Q_RAG, resultat(rag_trace(True, "a.md")))
    assert (g.tool_ok, g.source_ok, g.refusal_ok, g.passed) == (True, True, True, True)
    assert g.called == [RAG] and g.sources == ["a.md"]


def test_mauvaise_source_fait_echouer():
    g = grade_agent(Q_RAG, resultat(rag_trace(True, "z.md")))
    assert g.source_ok is False and g.passed is False


def test_toutes_les_sources_attendues_sont_exigees():
    assert grade_agent(Q_DEUX, resultat(rag_trace(True, "a.md"))).source_ok is False
    assert grade_agent(Q_DEUX, resultat(rag_trace(True, "a.md", "b.md"))).source_ok is True


def test_outil_attendu_non_appele_ou_en_echec_fait_echouer():
    assert grade_agent(Q_MCP, resultat()).tool_ok is False
    assert grade_agent(Q_MCP, resultat(trace("convertir_devise", ok=False))).tool_ok is False
    assert grade_agent(Q_MCP, resultat(trace("convertir_devise"))).passed is True


def test_question_mcp_sans_source_ni_refus_applicables():
    g = grade_agent(Q_MCP, resultat(trace("convertir_devise")))
    assert g.source_ok is None and g.refusal_ok is None


def test_hybride_exige_les_deux_outils():
    assert grade_agent(Q_HYB, resultat(rag_trace(True, "a.md"))).passed is False
    ok = grade_agent(Q_HYB, resultat(rag_trace(True, "a.md"), trace("appliquer_remise")))
    assert ok.passed is True


def test_refus_attendu_et_obtenu():
    g = grade_agent(Q_INC, resultat(rag_trace(False)))
    assert g.refusal_ok is True and g.passed is True


def test_refus_attendu_mais_reponse_sourcee_obtenue():
    g = grade_agent(Q_INC, resultat(rag_trace(True, "a.md")))
    assert g.refusal_ok is False and g.passed is False


def test_refus_attendu_mais_rag_jamais_consulte():
    g = grade_agent(Q_INC, resultat())
    assert g.tool_ok is False and g.refusal_ok is False


def test_faux_refus_sur_une_question_du_corpus():
    g = grade_agent(Q_RAG, resultat(rag_trace(False)))
    assert g.refusal_ok is False and g.passed is False


def test_resultat_de_rag_illisible_compte_comme_echec():
    t = ToolTrace(RAG, {}, 0.0, True, None, result="pas du json")
    g = grade_agent(Q_RAG, resultat(t))
    assert g.source_ok is False and g.passed is False


# --- Comparaison de la recherche ----------------------------------------------------------------


def q_ret(id_, texte, *fichiers):
    return Question(id_, texte, "rag", frozenset({RAG}), frozenset(fichiers))


def test_metriques_de_recherche_sur_un_index(index):
    questions = [
        q_ret("1", "supplément carburant du transport", "tarifs.md"),
        q_ret("2", "facture commerciale EORI Royaume-Uni", "douane.md"),
    ]
    with Retriever.from_index(index, lambda m: BagEmbedder(m)) as r:
        for mode in ("hybrid", "dense"):
            s = retrieval_metrics(r, questions, mode=mode, top_k=3)
            assert s.n == 2 and s.recall_at_k == 1.0 and s.mrr == 1.0


def test_source_absente_donne_zero_et_les_questions_sans_source_sont_ignorees(index):
    questions = [
        q_ret("1", "supplément carburant", "absent.md"),
        Question("2", "islande", "inconnu", frozenset({RAG}), frozenset(), True),
    ]
    with Retriever.from_index(index, lambda m: BagEmbedder(m)) as r:
        s = retrieval_metrics(r, questions, mode="hybrid", top_k=3)
    assert s.n == 1 and s.recall_at_k == 0.0 and s.mrr == 0.0


def test_recall_partiel_quand_une_source_sur_deux(index):
    questions = [q_ret("1", "supplément carburant du transport", "tarifs.md", "absent.md")]
    with Retriever.from_index(index, lambda m: BagEmbedder(m)) as r:
        s = retrieval_metrics(r, questions, mode="hybrid", top_k=3)
    assert s.recall_at_k == 0.5


def test_aucune_question_evaluable_est_une_erreur(index):
    with Retriever.from_index(index, lambda m: BagEmbedder(m)) as r, pytest.raises(ValueError):
        retrieval_metrics(r, [], mode="hybrid", top_k=3)


# --- Calibrage du seuil -------------------------------------------------------------------------


def test_balayage_des_seuils():
    pts = sweep_thresholds([0.6, 0.7, 0.5], [0.1, 0.3, 0.45], [0.4, 0.5, 0.65])
    par_seuil = {p.threshold: p for p in pts}
    assert par_seuil[0.4].accepted_rate == 1.0
    assert par_seuil[0.4].refused_rate == pytest.approx(2 / 3)
    assert par_seuil[0.5].accepted_rate == 1.0 and par_seuil[0.5].refused_rate == 1.0
    assert par_seuil[0.5].balanced == 1.0
    assert par_seuil[0.65].accepted_rate == pytest.approx(1 / 3)


def test_seuil_recommande_est_le_milieu_du_plateau_optimal():
    pts = sweep_thresholds([0.7], [0.1], [0.2, 0.3, 0.4, 0.5, 0.6])
    assert recommend_threshold(pts).threshold == 0.4


def test_seuil_recommande_maximise_l_equilibre():
    pts = sweep_thresholds([0.6, 0.7, 0.5], [0.1, 0.3, 0.45], [0.2, 0.5, 0.65])
    assert recommend_threshold(pts).threshold == 0.5


def test_balayage_sans_donnees_refuse():
    with pytest.raises(ValueError):
        sweep_thresholds([], [0.1], [0.5])
    with pytest.raises(ValueError):
        sweep_thresholds([0.5], [], [0.5])


# --- Commande unique ----------------------------------------------------------------------------

TOUTES = [*QUESTIONS, *EXTRA_ANSWERABLE, *EXTRA_UNANSWERABLE]


class PerfectAgent:
    """Agent doublure qui fait exactement ce que le jeu de questions attend."""

    on_trace = None

    async def run(self, question, history=None):
        q = next(q for q in TOUTES if q.text == question)
        traces = []
        for nom in sorted(q.expected_tools):
            if nom == RAG:
                traces.append(rag_trace(not q.expect_refusal, *sorted(q.expected_sources)))
            else:
                traces.append(trace(nom))
        return AgentResult(answer="ok", trace=traces)


@asynccontextmanager
async def parfait(settings, on_trace):
    yield PerfectAgent()


@asynccontextmanager
async def serveur_mort(settings, on_trace):
    raise McpConnectionError("connexion au serveur MCP impossible")
    yield


class PanneEmbedder(BagEmbedder):
    def embed(self, texts):
        raise EmbeddingError("panne simulée")


def fabrique(model):
    return PanneEmbedder(model) if model == "bag/b" else BagEmbedder(model)


ENV = (
    "OPENROUTER_API_KEY=cle-de-test\nEMBEDDING_MODEL=bag/a\n"
    "EMBEDDING_FALLBACK_MODEL=bag/c\nRETRIEVAL_THRESHOLD=0.35\nRERANK_MODEL=\n"
)


@pytest.fixture
def env_file(tmp_path):
    f = tmp_path / ".env"
    f.write_text(ENV)
    return str(f)


def lancer(
    args, env_file, agent_factory=parfait, embedder_factory=lambda m: BagEmbedder(m), reranker=None
):
    return cli.main(
        args,
        env_file=env_file,
        embedder_factory=embedder_factory,
        agent_factory=agent_factory,
        reranker=reranker,
    )


def test_une_commande_produit_le_rapport_complet(tmp_path, env_file):
    sortie = tmp_path / "rapport.md"
    code = lancer(["--output", str(sortie)], env_file)
    assert code == 0
    texte = sortie.read_text(encoding="utf-8")
    assert "10/10" in texte
    for q in QUESTIONS:
        assert q.id in texte
    for modele in ("bag/a", "bag/c"):
        assert modele in texte
    assert "dense" in texte and "hybride" in texte
    assert "Seuil recommandé" in texte and "seuil configuré : 0.35" in texte
    assert "rappel" in texte.lower() and "MRR" in texte


def test_le_rapport_est_aussi_affiche_sur_la_sortie_standard(tmp_path, env_file, capsys):
    lancer(["--output", str(tmp_path / "r.md")], env_file)
    assert "Seuil recommandé" in capsys.readouterr().out


def test_sans_agent_pas_de_cle_llm_requise_pour_le_reste(tmp_path, env_file):
    def interdit(settings, on_trace):
        raise AssertionError("l'agent ne doit pas être construit")

    sortie = tmp_path / "r.md"
    assert lancer(["--skip-agent", "--output", str(sortie)], env_file, interdit) == 0
    texte = sortie.read_text(encoding="utf-8")
    assert "Seuil recommandé" in texte and "10/10" not in texte


def test_modele_d_embeddings_en_panne_signale_sans_arreter_l_evaluation(tmp_path, env_file):
    (tmp_path / ".env").write_text(ENV.replace("bag/c", "bag/b"))
    sortie = tmp_path / "r.md"
    code = lancer(["--skip-agent", "--output", str(sortie)], str(tmp_path / ".env"), None, fabrique)
    assert code == 0
    texte = sortie.read_text(encoding="utf-8")
    assert "bag/b" in texte and "indisponible" in texte
    assert "bag/a" in texte


def test_serveur_mcp_indisponible_est_signale_dans_le_rapport(tmp_path, env_file):
    sortie = tmp_path / "r.md"
    code = lancer(["--output", str(sortie)], env_file, serveur_mort)
    assert code == 1
    assert "indisponible" in sortie.read_text(encoding="utf-8")


def test_configuration_invalide_code_2(tmp_path, capsys):
    vide = tmp_path / ".env"
    vide.write_text("")
    assert lancer(["--output", str(tmp_path / "r.md")], str(vide)) == 2
    assert "OPENROUTER_API_KEY" in capsys.readouterr().err


def test_mrr_vaut_un_demi_quand_la_source_arrive_en_deuxieme_position(index):
    class Faux:
        def search(self, texte, top_k, mode):
            from types import SimpleNamespace

            hits = [SimpleNamespace(file="autre.md"), SimpleNamespace(file="tarifs.md")]
            return SimpleNamespace(hits=hits)

    s = retrieval_metrics(Faux(), [q_ret("1", "x", "tarifs.md")], mode="hybrid", top_k=3)
    assert s.mrr == 0.5 and s.recall_at_k == 1.0


def test_source_interdite_citee_fait_echouer():
    q = Question(
        "r",
        "q",
        "rag",
        frozenset({RAG}),
        frozenset({"a.md"}),
        forbidden_sources=frozenset({"piege.md"}),
    )
    g = grade_agent(q, resultat(rag_trace(True, "a.md", "piege.md")))
    assert g.source_ok is False and g.passed is False
    assert grade_agent(q, resultat(rag_trace(True, "a.md"))).passed is True


def test_modele_principal_en_panne_donne_un_code_de_retour_en_erreur(tmp_path):
    (tmp_path / ".env").write_text(ENV.replace("bag/a", "bag/b"))
    code = lancer(
        ["--skip-agent", "--output", str(tmp_path / "r.md")],
        str(tmp_path / ".env"),
        None,
        fabrique,
    )
    assert code == 1
