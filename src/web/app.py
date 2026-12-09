"""API HTTP et page de chat : une fine couche au-dessus de l'agent (sans logique de routage)."""

import asyncio
import functools
import json
import logging
import re
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import openai
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.agent.loop import AgentError, ToolTrace
from src.agent.tools import RagTool
from src.config import Settings
from src.logging_setup import request_context
from src.rag.errors import RagError
from src.web.markdown import parse as parse_markdown
from src.web.store import MAX_MESSAGE_CHARS, ConversationIntrouvable, LimiteAtteinte, Store

log = logging.getLogger("web")

STATIC = Path(__file__).parent / "static"
MAX_QUESTION_CHARS = 2000
MAX_MESSAGES_PAR_SESSION = 20  # 10 tours rejoués à l'agent : chaque tour coûte des jetons
MAX_CORPS_OCTETS = 32 * 1024  # 2 000 caractères, même échappés en \uXXXX
MAX_ATTENTE = 5  # requêtes en cours ou en file (le tour actif compte), au-delà : 429
DELAI_TOUR_S = 180.0
HOTES_AUTORISES = ("127.0.0.1", "localhost", "[::1]")
MESSAGE_OUTIL = "L'outil a échoué (détail dans les journaux du serveur)."
MESSAGE_FOURNISSEUR = "Le modèle n'a pas pu répondre : réessayez dans un instant."
_ID_CONVERSATION = re.compile(r"^[A-Za-z0-9-]{8,64}$")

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
        reponse.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        if request.url.path.startswith("/api/"):
            reponse.headers["Cache-Control"] = "no-store"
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
            # Le détail d'un échec d'outil peut citer le fournisseur : il reste dans les logs.
            "error": None if t.ok else MESSAGE_OUTIL,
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
        if not isinstance(donnees, dict) or donnees.get("in_corpus") is not True:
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


def _refus_origine(request: Request) -> JSONResponse | None:
    """Une page d'un autre site ne doit pas pouvoir agir ; l'Origin doit être celui du serveur."""
    origine = request.headers.get("origin")
    if origine is not None and urlsplit(origine).netloc != request.headers.get("host"):
        return _erreur("Origine refusée.", 403)
    return None


def _message_public(exc: Exception) -> str:
    """Les erreurs du fournisseur (corps, identifiants, crédit) restent dans les logs."""
    if isinstance(exc.__cause__, openai.OpenAIError):
        return MESSAGE_FOURNISSEUR
    return str(exc)


async def _lire_json(request: Request) -> Any:
    """Corps JSON borné ; Content-Type exigé, ce qui impose un preflight aux pages tierces."""
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise _Refus("Content-Type application/json obligatoire.", 415)
    annonce = request.headers.get("content-length")
    if annonce and annonce.isdigit() and int(annonce) > MAX_CORPS_OCTETS:
        raise _Refus("Requête trop volumineuse.", 413)
    corps = bytearray()
    async for morceau in request.stream():
        corps += morceau
        if len(corps) > MAX_CORPS_OCTETS:
            raise _Refus("Requête trop volumineuse.", 413)
    try:
        return json.loads(corps)
    except (ValueError, RecursionError):
        raise _Refus("Le corps doit être du JSON.", 400) from None


class _Refus(Exception):
    def __init__(self, message: str, statut: int):
        super().__init__(message)
        self.message, self.statut = message, statut


def create_app(
    settings: Settings,
    agent_factory: AgentFactory | None = None,
    extra_hosts: Sequence[str] = (),
    delai_tour_s: float = DELAI_TOUR_S,
) -> Starlette:
    if agent_factory is None:
        from src.agent.__main__ import build_agent

        agent_factory = build_agent
    store = Store(settings.web_db_path)
    verrou = asyncio.Lock()  # un seul agent partagé : une question à la fois
    attente = [0]  # requêtes en cours ou en file

    @asynccontextmanager
    async def lifespan(app: Starlette):
        # La trace de chaque tour est lue dans le résultat : pas de rappel global.
        try:
            async with agent_factory(settings, lambda trace: None) as agent:
                app.state.agent = agent
                yield
        finally:
            store.close()

    async def accueil(request: Request) -> FileResponse:
        return FileResponse(STATIC / "index.html", media_type="text/html")

    async def chat(request: Request) -> JSONResponse:
        if refus := _refus_origine(request):
            return refus
        try:
            corps = await _lire_json(request)
        except _Refus as refus:
            return _erreur(refus.message, refus.statut)
        if not isinstance(corps, dict):
            return _erreur("Un objet JSON est attendu.", 422)
        question, cid = corps.get("question"), corps.get("conversation_id")
        if not isinstance(question, str) or not question.strip():
            return _erreur("La question est obligatoire.", 422)
        if len(question) > MAX_QUESTION_CHARS:
            return _erreur(f"La question dépasse {MAX_QUESTION_CHARS} caractères.", 422)
        if not isinstance(cid, str) or not _ID_CONVERSATION.fullmatch(cid):
            return _erreur("Identifiant de conversation invalide.", 422)

        if attente[0] >= MAX_ATTENTE:
            return _erreur("Trop de questions en attente : réessayez dans un instant.", 429)
        attente[0] += 1
        try:
            async with verrou:
                if await request.is_disconnected():
                    return _erreur("Requête abandonnée.", 499)
                try:
                    # Refuser avant de payer l'agent si une borne de stockage est atteinte.
                    await asyncio.to_thread(store.verifier, cid)
                    existait = await asyncio.to_thread(store.exists, cid)
                    # L'historique vient de la base, jamais du client : il serait falsifiable.
                    historique = await asyncio.to_thread(
                        store.history, cid, MAX_MESSAGES_PAR_SESSION
                    )
                except LimiteAtteinte as limite:
                    return _erreur(str(limite), 409)
                except Exception:
                    log.exception("lecture de la conversation impossible")
                    return _erreur("Erreur interne : réessayez.", 500)
                try:
                    with request_context():
                        resultat = await asyncio.wait_for(
                            request.app.state.agent.run(question, history=historique),
                            timeout=delai_tour_s,
                        )
                except TimeoutError:
                    return _erreur(
                        f"L'agent n'a pas répondu en {delai_tour_s:g} s ; la question peut encore "
                        "être en cours de traitement : patientez avant de réessayer.",
                        504,
                    )
                except (AgentError, RagError) as exc:
                    log.warning("échec de l'agent : %s", exc)
                    return _erreur(_message_public(exc), 502)
                except Exception:
                    log.exception("erreur inattendue pendant le traitement d'une question")
                    return _erreur("Erreur interne : réessayez.", 500)
                sources, trace = _sources(resultat.trace), _trace_publique(resultat.trace)
                # Même texte à l'écran et en base : la réouverture ne diffère pas.
                reponse = resultat.answer[:MAX_MESSAGE_CHARS]
                try:
                    titre = await asyncio.to_thread(
                        store.add_turn,
                        cid,
                        question,
                        reponse,
                        sources,
                        trace,
                        creer=not existait,
                    )
                except ConversationIntrouvable:
                    return _erreur("La conversation a été supprimée pendant le traitement.", 404)
                except LimiteAtteinte as limite:
                    return _erreur(str(limite), 409)
                except Exception:
                    log.exception("échec de l'enregistrement de la conversation")
                    return _erreur("Erreur interne : réessayez.", 500)
        finally:
            attente[0] -= 1
        return JSONResponse(
            {
                "conversation_id": cid,
                "title": titre,
                "answer": reponse,
                "blocks": await asyncio.to_thread(parse_markdown, reponse),
                "sources": sources,
                "trace": trace,
            }
        )

    def _id_valide(request: Request) -> str | None:
        cid = request.path_params["cid"]
        return cid if _ID_CONVERSATION.fullmatch(cid) else None

    def protege(route):
        """Une panne de la base donne un 500 JSON sans détail, et reste dans les logs."""

        @functools.wraps(route)
        async def enveloppe(request: Request) -> Response:
            try:
                return await route(request)
            except Exception:
                log.exception("erreur de la base des conversations")
                return _erreur("Erreur interne : réessayez.", 500)

        return enveloppe

    @protege
    async def liste(request: Request) -> JSONResponse:
        return JSONResponse(await asyncio.to_thread(store.list))

    @protege
    async def conversation(request: Request) -> Response:
        cid = _id_valide(request)
        if cid is None:
            return _erreur("Identifiant de conversation invalide.", 422)
        if request.method != "GET":
            if refus := _refus_origine(request):
                return refus
        if request.method == "DELETE":
            if not await asyncio.to_thread(store.delete, cid):
                return _erreur("Conversation introuvable.", 404)
            return Response(status_code=204)
        if request.method == "PATCH":
            try:
                corps = await _lire_json(request)
            except _Refus as refus:
                return _erreur(refus.message, refus.statut)
            titre = corps.get("title") if isinstance(corps, dict) else None
            if not isinstance(titre, str) or not titre.strip():
                return _erreur("Le titre est obligatoire.", 422)
            if not await asyncio.to_thread(store.rename, cid, titre):
                return _erreur("Conversation introuvable.", 404)
            conv = await asyncio.to_thread(store.get, cid)
            if conv is None:  # supprimée entre le renommage et la relecture
                return _erreur("Conversation introuvable.", 404)
            return JSONResponse({"id": cid, "title": conv["title"]})
        conv = await asyncio.to_thread(store.get, cid)
        if conv is None:
            return _erreur("Conversation introuvable.", 404)
        for m in conv["messages"]:
            if m["role"] == "assistant":
                m["blocks"] = parse_markdown(m["content"])
        return JSONResponse(conv)

    app = Starlette(
        routes=[
            Route("/", accueil),
            Route("/api/chat", chat, methods=["POST"]),
            Route("/api/conversations", liste, methods=["GET"]),
            Route("/api/conversations/{cid}", conversation, methods=["GET", "PATCH", "DELETE"]),
            Mount("/static", StaticFiles(directory=STATIC), name="static"),
        ],
        middleware=[
            Middleware(TrustedHostMiddleware, allowed_hosts=[*HOTES_AUTORISES, *extra_hosts]),
            Middleware(_EnTetesSecurite),
        ],
        lifespan=lifespan,
    )
    app.state.store = store
    return app
