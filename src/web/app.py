"""API HTTP et page de chat : une fine couche au-dessus de l'agent (sans logique de routage)."""

import asyncio
import json
import logging
import re
from collections import OrderedDict
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.agent.loop import AgentError, ToolTrace
from src.agent.tools import RagTool
from src.config import Settings
from src.logging_setup import request_context
from src.rag.errors import RagError

log = logging.getLogger("web")

STATIC = Path(__file__).parent / "static"
MAX_QUESTION_CHARS = 2000
MAX_SESSIONS = 50
_SESSION_ID = re.compile(r"^[A-Za-z0-9-]{8,64}$")

# Tout vient de ce serveur : aucune ressource externe, aucun script ni style en ligne.
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; font-src 'self'; "
    "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'self'; "
    "frame-ancestors 'none'"
)

AgentFactory = Callable[[Settings, Callable[[ToolTrace], None]], AbstractAsyncContextManager[Any]]


class _EnTetesSecurite(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        reponse = await call_next(request)
        reponse.headers["Content-Security-Policy"] = CSP
        reponse.headers["X-Content-Type-Options"] = "nosniff"
        reponse.headers["Referrer-Policy"] = "no-referrer"
        return reponse


def _erreur(message: str, statut: int) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=statut)


def _trace_publique(trace: list[ToolTrace]) -> list[dict[str, Any]]:
    # Le résultat brut des outils n'est pas exposé : seulement nom, arguments, durée, état.
    return [
        {
            "name": t.name,
            "arguments": t.arguments,
            "duration_ms": round(t.duration_s * 1000),
            "ok": t.ok,
            "error": t.error,
        }
        for t in trace
    ]


def _sources(trace: list[ToolTrace]) -> list[dict[str, str]]:
    """Sources validées par le RAG : lues dans les résultats réussis de rechercher_corpus."""
    vues: dict[tuple[str, str], dict[str, str]] = {}
    for t in trace:
        if t.name != RagTool.NAME or not t.ok or not t.result:
            continue
        try:
            donnees = json.loads(t.result)
        except ValueError:
            continue
        brutes = donnees.get("sources") if isinstance(donnees, dict) else None
        if not isinstance(brutes, list):
            continue
        for s in brutes:
            if not isinstance(s, dict):
                continue
            fichier, section = s.get("file"), s.get("section")
            if isinstance(fichier, str) and isinstance(section, str):
                vues.setdefault((fichier, section), {"file": fichier, "section": section})
    return list(vues.values())


def create_app(settings: Settings, agent_factory: AgentFactory | None = None) -> Starlette:
    if agent_factory is None:
        from src.agent.__main__ import build_agent

        agent_factory = build_agent
    historiques: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    verrou = asyncio.Lock()  # un seul agent partagé : une question à la fois

    @asynccontextmanager
    async def lifespan(app: Starlette):
        # La trace de chaque tour est lue dans le résultat : pas de rappel global.
        async with agent_factory(settings, lambda trace: None) as agent:
            app.state.agent = agent
            yield

    async def accueil(request: Request) -> FileResponse:
        return FileResponse(STATIC / "index.html", media_type="text/html")

    async def chat(request: Request) -> JSONResponse:
        try:
            corps = await request.json()
        except ValueError:
            return _erreur("Le corps doit être du JSON.", 400)
        if not isinstance(corps, dict):
            return _erreur("Un objet JSON est attendu.", 422)
        question, session = corps.get("question"), corps.get("session_id")
        if not isinstance(question, str) or not question.strip():
            return _erreur("La question est obligatoire.", 422)
        if len(question) > MAX_QUESTION_CHARS:
            return _erreur(f"La question dépasse {MAX_QUESTION_CHARS} caractères.", 422)
        if not isinstance(session, str) or not _SESSION_ID.fullmatch(session):
            return _erreur("Identifiant de session invalide.", 422)

        async with verrou:
            # L'historique ne vient jamais du client : il serait falsifiable.
            historique = historiques.get(session)
            try:
                with request_context():
                    resultat = await request.app.state.agent.run(question, history=historique)
            except (AgentError, RagError) as exc:
                return _erreur(str(exc), 502)
            except Exception:
                log.exception("erreur inattendue pendant le traitement d'une question")
                return _erreur("Erreur interne : réessayez.", 500)
            historiques[session] = resultat.messages
            historiques.move_to_end(session)
            while len(historiques) > MAX_SESSIONS:
                historiques.popitem(last=False)
        return JSONResponse(
            {
                "answer": resultat.answer,
                "sources": _sources(resultat.trace),
                "trace": _trace_publique(resultat.trace),
            }
        )

    return Starlette(
        routes=[
            Route("/", accueil),
            Route("/api/chat", chat, methods=["POST"]),
            Mount("/static", StaticFiles(directory=STATIC), name="static"),
        ],
        middleware=[Middleware(_EnTetesSecurite)],
        lifespan=lifespan,
    )
