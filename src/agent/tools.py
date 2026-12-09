"""Outils de l'agent : le RAG et les outils du serveur MCP, derrière une même interface."""

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any, Protocol

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client
from mcp.shared.exceptions import McpError
from mcp.types import TextContent

from src.rag.answer import RagAnswerer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONNECT_TIMEOUT_S = 20.0
# Réglages du serveur MCP transmis tels quels ; le reste de l'environnement (clé OpenRouter
# comprise) ne lui est pas communiqué.
_ENV_SERVEUR = ("MCP_TOOL_TIMEOUT_S", "ORDERS_DB_PATH")


class ToolError(Exception):
    """Erreur d'outil dont le message est écrit pour le modèle et peut lui être transmis."""


class McpConnectionError(Exception):
    """Le serveur MCP n'a pas pu être lancé ou ne répond pas."""


class Toolset(Protocol):
    specs: list[dict[str, Any]]

    async def call(self, name: str, arguments: dict[str, Any]) -> str: ...


class RagTool:
    """Expose la recherche documentaire (seuil, citations validées) comme un outil."""

    NAME = "rechercher_corpus"

    def __init__(self, answerer: RagAnswerer):
        self._answerer = answerer
        self.specs: list[dict[str, Any]] = [
            {
                "type": "function",
                "function": {
                    "name": self.NAME,
                    "description": (
                        "Cherche dans le corpus documentaire interne de TransAlpes (livraison, "
                        "retours, SLA, tarifs, douane, incidents…) et renvoie une réponse sourcée "
                        "avec ses citations [fichier › section], un indicateur in_corpus et la "
                        "confiance de la recherche. À utiliser pour les règles, politiques, "
                        "délais et conditions. Si in_corpus est faux, l'information n'est pas "
                        "dans le corpus : ne pas la deviner."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "question": {
                                "type": "string",
                                "description": "Question autonome, en français, sur le corpus.",
                            }
                        },
                        "required": ["question"],
                    },
                },
            }
        ]

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        question = arguments.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("l'argument question est obligatoire et doit être un texte non vide")
        reponse = await asyncio.to_thread(self._answerer.answer, question)
        d = reponse.model_dump(mode="json")
        # in_corpus et sources d'abord : une troncature éventuelle ne doit pas les perdre.
        ordonne = {k: d[k] for k in ("in_corpus", "sources", "confidence", "answer")}
        return json.dumps(ordonne, ensure_ascii=False)


class McpToolset:
    """Client d'un serveur MCP lancé en sous-processus stdio, ses outils vus comme ceux du LLM."""

    def __init__(self, session: ClientSession, specs: list[dict[str, Any]]):
        self._session = session
        self.specs = specs

    @classmethod
    @asynccontextmanager
    async def stdio(
        cls, command: str | None = None, args: Sequence[str] | None = None
    ) -> AsyncIterator["McpToolset"]:
        env = get_default_environment()
        env.update({k: os.environ[k] for k in _ENV_SERVEUR if k in os.environ})
        params = StdioServerParameters(
            command=command or sys.executable,
            args=list(args) if args is not None else ["-m", "mcp_server"],
            env=env,
            cwd=PROJECT_ROOT,
        )
        # Les erreurs sont gardées puis relancées après la fermeture du sous-processus : sinon le
        # groupe de tâches du transport les envelopperait dans un ExceptionGroup.
        echec_connexion: Exception | None = None
        echec_corps: BaseException | None = None
        async with AsyncExitStack() as stack:
            try:
                lecture, ecriture = await stack.enter_async_context(stdio_client(params))
                session = await stack.enter_async_context(ClientSession(lecture, ecriture))
                async with asyncio.timeout(CONNECT_TIMEOUT_S):
                    await session.initialize()
                    outils = (await session.list_tools()).tools
            except Exception as exc:
                echec_connexion = exc
            else:
                specs = [
                    {
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description or "",
                            "parameters": t.inputSchema,
                        },
                    }
                    for t in outils
                ]
                try:
                    yield cls(session, specs)
                except BaseException as exc:
                    echec_corps = exc
        if echec_connexion is not None:
            raise McpConnectionError(
                f"connexion au serveur MCP impossible ({type(echec_connexion).__name__}) : "
                "vérifier que `python -m mcp_server` démarre"
            ) from echec_connexion
        if echec_corps is not None:
            raise echec_corps

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        try:
            resultat = await self._session.call_tool(name, arguments)
        except McpError as exc:
            raise ToolError(f"{name} : {exc.error.message}") from exc
        texte = "\n".join(c.text for c in resultat.content if isinstance(c, TextContent))
        if resultat.isError:
            raise ToolError(texte or f"{name} : erreur sans détail")
        return texte
