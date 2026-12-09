"""Évaluation en une commande : `python -m src.evaluation` (agent, recherche, seuil)."""

import argparse
import asyncio
import os
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

from src.agent.__main__ import AgentFactory, build_agent
from src.agent.loop import AgentError
from src.agent.tools import McpConnectionError
from src.config import ConfigError, Settings, load_settings
from src.evaluation.dataset import EXTRA_ANSWERABLE, EXTRA_UNANSWERABLE, QUESTIONS, Question
from src.evaluation.metrics import (
    AgentRow,
    ModelResult,
    grade_agent,
    retrieval_metrics,
    sweep_thresholds,
)
from src.evaluation.report import render_report
from src.ingest import IngestError, run_ingest
from src.logging_setup import configure_logging
from src.rag.embeddings import Embedder, EmbeddingError, OpenRouterEmbedder, make_openrouter_client
from src.rag.errors import RagError
from src.rag.rerank import OpenRouterReranker, Reranker
from src.rag.retrieval import Retriever

SEUILS = [round(i * 0.05, 2) for i in range(17)]  # 0,00 à 0,80
DEFAULT_OUTPUT = "eval/rapport.md"


def _questions_du_corpus() -> list[Question]:
    return [q for q in [*QUESTIONS, *EXTRA_ANSWERABLE] if q.expected_sources]


def _questions_hors_corpus() -> list[Question]:
    return [q for q in [*QUESTIONS, *EXTRA_UNANSWERABLE] if q.expect_refusal]


def _evaluer_modele(
    modele: str,
    index_dir: Path,
    corpus: str,
    settings: Settings,
    embedder_factory: Callable[[str], Embedder],
    reranker: Reranker | None = None,
) -> ModelResult:
    """Construit l'index du modèle, puis compare les recherches et balaie les seuils."""
    resultat = ModelResult(modele)
    try:
        run_ingest(
            corpus,
            index_dir,
            [modele],
            embedder_factory,
            settings.chunk_max_chars,
            settings.chunk_overlap,
            rebuild=True,
        )
        with Retriever.from_index(
            index_dir, embedder_factory, reranker, settings.rerank_candidates
        ) as retriever:
            corpus_qs = _questions_du_corpus()
            modes = [("dense", "dense"), ("hybride", "hybrid")]
            if reranker is not None:
                modes.append(("hybride + reranking", "rerank"))
            for nom, mode in modes:
                resultat.scores[nom] = retrieval_metrics(
                    retriever, corpus_qs, mode, settings.retrieval_top_k
                )
            sim_ok = [
                retriever.search(q.text, top_k=1, mode="dense").best_similarity for q in corpus_qs
            ]
            sim_ko = [
                retriever.search(q.text, top_k=1, mode="dense").best_similarity
                for q in _questions_hors_corpus()
            ]
    except (IngestError, RagError, EmbeddingError) as exc:
        resultat.error = str(exc)
        return resultat
    resultat.points = sweep_thresholds(sim_ok, sim_ko, SEUILS)
    resultat.answerable = (min(sim_ok), max(sim_ok))
    resultat.unanswerable = (min(sim_ko), max(sim_ko))
    return resultat


async def _evaluer_agent(agent_factory: AgentFactory, settings: Settings) -> list[AgentRow]:
    lignes: list[AgentRow] = []
    async with agent_factory(settings, lambda _trace: None) as agent:
        for q in QUESTIONS:
            try:
                lignes.append(AgentRow(q, grade=grade_agent(q, await agent.run(q.text))))
            except (AgentError, RagError, ValueError) as exc:
                lignes.append(AgentRow(q, error=str(exc)))
    return lignes


def main(
    argv: Sequence[str] | None = None,
    env_file: str | None = ".env",
    embedder_factory: Callable[[str], Embedder] | None = None,
    agent_factory: AgentFactory | None = None,
    reranker: Reranker | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.evaluation", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="fichier Markdown du rapport")
    parser.add_argument("--corpus", help="dossier du corpus (défaut : CORPUS_DIR)")
    parser.add_argument(
        "--skip-agent", action="store_true", help="ne mesure que la recherche et le seuil"
    )
    args = parser.parse_args(argv)
    try:
        settings = load_settings(env_file=env_file)
    except ConfigError as exc:
        print(f"erreur : {exc}", file=sys.stderr)
        return 2
    configure_logging(settings.log_level)

    if embedder_factory is None:
        client = make_openrouter_client(settings.openrouter_api_key.get_secret_value())
        embedder_factory = lambda m: OpenRouterEmbedder(client, m)  # noqa: E731
    if reranker is None and settings.rerank_model:
        reranker = OpenRouterReranker(
            settings.openrouter_api_key.get_secret_value(), settings.rerank_model
        )
    corpus = args.corpus or settings.corpus_dir
    modeles = list(
        dict.fromkeys(m for m in (settings.embedding_model, settings.embedding_fallback_model) if m)
    )

    agent_rows: list[AgentRow] | None = None
    agent_error: str | None = None
    with tempfile.TemporaryDirectory(prefix="transalpes-eval-") as tmp:
        racine = Path(tmp)
        resultats = [
            _evaluer_modele(m, racine / f"index-{i}", corpus, settings, embedder_factory, reranker)
            for i, m in enumerate(modeles)
        ]
        if not args.skip_agent:
            if resultats[0].error:
                agent_error = f"index du modèle principal indisponible ({resultats[0].error})"
            else:
                from mcp_server.seed_orders import build_database

                precedent = os.environ.get("ORDERS_DB_PATH")
                os.environ["ORDERS_DB_PATH"] = str(build_database(racine / "orders.db"))
                try:
                    agent_rows = asyncio.run(
                        _evaluer_agent(
                            agent_factory or build_agent,
                            settings.model_copy(update={"index_dir": str(racine / "index-0")}),
                        )
                    )
                except (McpConnectionError, RagError) as exc:
                    agent_error = str(exc)
                finally:
                    if precedent is None:
                        os.environ.pop("ORDERS_DB_PATH", None)
                    else:
                        os.environ["ORDERS_DB_PATH"] = precedent

    rapport = render_report(
        agent_rows, agent_error, resultats, settings.retrieval_threshold, settings.retrieval_top_k
    )
    sortie = Path(args.output)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(rapport, encoding="utf-8")
    print(rapport)
    print(f"Rapport écrit dans {sortie}", file=sys.stderr)
    # Le repli seul en panne n'empêche pas le rapport ; le modèle principal ou tous, si.
    incomplet = resultats[0].error or all(r.error for r in resultats)
    return 1 if agent_error or incomplet else 0


if __name__ == "__main__":
    raise SystemExit(main())
