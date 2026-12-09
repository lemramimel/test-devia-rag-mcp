"""CLI interactive : `python -m src.agent`. L'agent choisit entre le RAG et les outils MCP."""

import argparse
import asyncio
import logging
import sys
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any

import openai

from src.agent.loop import Agent, AgentError, ToolTrace
from src.agent.tools import McpConnectionError, McpToolset, RagTool
from src.config import ConfigError, Settings, load_settings
from src.logging_setup import configure_logging, request_context
from src.rag.answer import RagAnswerer
from src.rag.embeddings import OpenRouterEmbedder, make_openrouter_client
from src.rag.errors import RagError
from src.rag.rerank import OpenRouterReranker
from src.rag.retrieval import Retriever

log = logging.getLogger("agent")

QUITTER = {"quit", "quitter", "exit"}

AgentFactory = Callable[[Settings, Callable[[ToolTrace], None]], AbstractAsyncContextManager[Any]]


@asynccontextmanager
async def build_agent(
    settings: Settings, on_trace: Callable[[ToolTrace], None]
) -> AsyncIterator[Agent]:
    client = make_openrouter_client(settings.openrouter_api_key.get_secret_value())
    reranker = (
        OpenRouterReranker(settings.openrouter_api_key.get_secret_value(), settings.rerank_model)
        if settings.rerank_model
        else None
    )
    with Retriever.from_index(
        settings.index_dir,
        lambda modele: OpenRouterEmbedder(client, modele),
        reranker,
        settings.rerank_candidates,
    ) as retriever:
        answerer = RagAnswerer(
            retriever,
            client,
            settings.openrouter_model,
            settings.retrieval_threshold,
            settings.retrieval_top_k,
            settings.max_tokens,
        )
        async with McpToolset.stdio() as mcp:
            yield Agent(
                client,
                settings.openrouter_model,
                [RagTool(answerer), mcp],
                on_trace=on_trace,
                max_tokens=settings.max_tokens,
            )


def _afficher_trace(trace: ToolTrace) -> None:
    print(f"  → {trace.format()}", flush=True)


async def _session(
    agent_cm: AbstractAsyncContextManager[Any], input_fn: Callable[[str], str]
) -> None:
    historique: list[dict[str, Any]] | None = None
    async with agent_cm as agent:
        print("Assistant TransAlpes : posez votre question (« quitter » pour sortir).")
        while True:
            try:
                saisie = input_fn("> ").strip()  # mono-utilisateur : Ctrl-C reste immédiat
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if not saisie:
                continue
            if saisie.lower() in QUITTER:
                return
            try:
                with request_context():
                    resultat = await agent.run(saisie, history=historique)
            except (AgentError, RagError) as exc:
                print(f"erreur : {exc}", file=sys.stderr)
                continue
            except Exception as exc:
                # Une panne imprévue ne doit pas fermer la session ; le détail reste dans les logs.
                log.exception("erreur inattendue pendant le traitement d'une question")
                print(f"erreur inattendue ({type(exc).__name__}) : réessayez.", file=sys.stderr)
                continue
            historique = resultat.messages
            print(resultat.answer)


def main(
    argv: Sequence[str] | None = None,
    agent_factory: AgentFactory | None = None,
    input_fn: Callable[[str], str] = input,
    env_file: str | None = ".env",
) -> int:
    argparse.ArgumentParser(
        prog="python -m src.agent", description=__doc__.split("\n")[0]
    ).parse_args(argv)
    try:
        settings = load_settings(env_file=env_file)
    except ConfigError as exc:
        print(f"erreur : {exc}", file=sys.stderr)
        return 2
    configure_logging(settings.log_level)
    fabrique = agent_factory or build_agent
    try:
        asyncio.run(_session(fabrique(settings, _afficher_trace), input_fn))
    except (RagError, McpConnectionError, OSError, openai.OpenAIError) as exc:
        print(f"erreur : {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
