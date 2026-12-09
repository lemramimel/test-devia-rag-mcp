"""Stockage SQLite des conversations de l'interface web.

Une seule connexion partagée, protégée par un verrou (appels depuis des threads). Tout passe par des
requêtes paramétrées. Un tour (question + réponse) s'écrit en une transaction : tout ou rien.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MAX_CONVERSATIONS = 200
MAX_MESSAGES_PAR_CONVERSATION = 200
MAX_MESSAGE_CHARS = 20_000
MAX_TITRE_CHARS = 80
TITRE_PAR_DEFAUT = "Nouvelle conversation"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    maj INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    sources TEXT NOT NULL DEFAULT '[]',
    trace TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, id);
"""


class StoreError(Exception):
    """La base des conversations est inaccessible ou illisible."""


class ConversationIntrouvable(Exception):
    """La conversation n'existe pas (ou plus)."""


class LimiteAtteinte(Exception):
    """Une borne de stockage est atteinte ; le message dit quoi faire."""


def _titre(texte: str) -> str:
    propre = " ".join(texte.split())
    if not propre:
        return TITRE_PAR_DEFAUT
    if len(propre) > MAX_TITRE_CHARS:
        return propre[: MAX_TITRE_CHARS - 1].rstrip() + "…"
    return propre


def _json_liste(texte: str) -> list[Any]:
    """Une ligne corrompue ne doit pas rendre la conversation inouvrable."""
    try:
        valeur = json.loads(texte)
    except ValueError:
        return []
    return valeur if isinstance(valeur, list) else []


def _maintenant() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


class Store:
    def __init__(self, chemin: str):
        en_memoire = chemin == ":memory:"
        self._verrou = threading.RLock()
        self._connexion: sqlite3.Connection | None = None
        try:
            if not en_memoire:
                Path(chemin).parent.mkdir(parents=True, exist_ok=True)
            self._connexion = sqlite3.connect(chemin, check_same_thread=False, timeout=5.0)
            self._connexion.row_factory = sqlite3.Row
            self._connexion.execute("PRAGMA foreign_keys = ON")
            if not en_memoire:
                self._connexion.execute("PRAGMA journal_mode = WAL")
            self._connexion.executescript(_SCHEMA)
        except (sqlite3.Error, OSError) as exc:
            if self._connexion is not None:
                self._connexion.close()
            raise StoreError(f"base des conversations inaccessible ({chemin}) : {exc}") from exc

    def close(self) -> None:
        with self._verrou:
            self._connexion.close()

    # --- lecture ---------------------------------------------------------------------------

    def exists(self, cid: str) -> bool:
        with self._verrou:
            ligne = self._connexion.execute("SELECT 1 FROM conversations WHERE id = ?", (cid,))
            return ligne.fetchone() is not None

    def list(self) -> list[dict[str, str]]:
        with self._verrou:
            lignes = self._connexion.execute(
                "SELECT id, title, updated_at FROM conversations ORDER BY maj DESC LIMIT ?",
                (MAX_CONVERSATIONS,),
            ).fetchall()
        return [{"id": r["id"], "title": r["title"], "updated_at": r["updated_at"]} for r in lignes]

    def get(self, cid: str) -> dict[str, Any] | None:
        with self._verrou:
            conv = self._connexion.execute(
                "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?", (cid,)
            ).fetchone()
            if conv is None:
                return None
            lignes = self._connexion.execute(
                "SELECT role, content, sources, trace, created_at FROM messages "
                "WHERE conversation_id = ? ORDER BY id",
                (cid,),
            ).fetchall()
        return {
            "id": conv["id"],
            "title": conv["title"],
            "created_at": conv["created_at"],
            "updated_at": conv["updated_at"],
            "messages": [
                {
                    "role": r["role"],
                    "content": r["content"],
                    "sources": _json_liste(r["sources"]),
                    "trace": _json_liste(r["trace"]),
                    "created_at": r["created_at"],
                }
                for r in lignes
            ],
        }

    def history(self, cid: str, limite: int) -> list[dict[str, str]]:
        """Derniers messages (texte seul) à rejouer à l'agent, du plus ancien au plus récent."""
        with self._verrou:
            lignes = self._connexion.execute(
                "SELECT role, content FROM messages WHERE conversation_id = ? "
                "ORDER BY id DESC LIMIT ?",
                (cid, limite),
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(lignes)]

    # --- écriture --------------------------------------------------------------------------

    def verifier(self, cid: str) -> None:
        """Lève LimiteAtteinte si un tour de plus ne tiendrait pas (avant de payer l'agent)."""
        with self._verrou:
            self._verifier(cid)

    def _verifier(self, cid: str) -> None:
        existe = self._connexion.execute("SELECT 1 FROM conversations WHERE id = ?", (cid,))
        if existe.fetchone() is None:
            total = self._connexion.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            if total >= MAX_CONVERSATIONS:
                raise LimiteAtteinte(
                    f"Limite de {MAX_CONVERSATIONS} conversations atteinte : "
                    "supprimez une conversation avant d'en ouvrir une autre."
                )
            return
        n = self._connexion.execute(
            "SELECT COUNT(*) FROM messages WHERE conversation_id = ?", (cid,)
        ).fetchone()[0]
        if n + 2 > MAX_MESSAGES_PAR_CONVERSATION:
            raise LimiteAtteinte(
                f"Cette conversation est pleine ({MAX_MESSAGES_PAR_CONVERSATION} messages) : "
                "ouvrez une nouvelle conversation."
            )

    def add_turn(
        self,
        cid: str,
        question: str,
        reponse: str,
        sources: list[dict[str, Any]],
        trace: list[dict[str, Any]],
        creer: bool = True,
    ) -> str:
        """Ajoute une question et sa réponse ; crée la conversation si besoin. Rend son titre."""
        with self._verrou:
            try:
                # Verrou d'écriture avant les contrôles : plusieurs processus ne se doublent pas.
                self._connexion.execute("BEGIN IMMEDIATE")
                ligne = self._connexion.execute(
                    "SELECT title FROM conversations WHERE id = ?", (cid,)
                ).fetchone()
                if ligne is None and not creer:
                    raise ConversationIntrouvable(cid)
                self._verifier(cid)
                maintenant = _maintenant()
                maj = self._connexion.execute(
                    "SELECT COALESCE(MAX(maj), 0) + 1 FROM conversations"
                ).fetchone()[0]
                if ligne is None:
                    titre = _titre(question)
                    self._connexion.execute(
                        "INSERT INTO conversations (id, title, created_at, updated_at, maj) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (cid, titre, maintenant, maintenant, maj),
                    )
                else:
                    titre = ligne["title"]
                    self._connexion.execute(
                        "UPDATE conversations SET updated_at = ?, maj = ? WHERE id = ?",
                        (maintenant, maj, cid),
                    )
                for role, contenu, src, tr in (
                    ("user", question, [], []),
                    ("assistant", reponse, sources, trace),
                ):
                    self._connexion.execute(
                        "INSERT INTO messages (conversation_id, role, content, sources, trace, "
                        "created_at) VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            cid,
                            role,
                            contenu[:MAX_MESSAGE_CHARS],
                            json.dumps(src, ensure_ascii=False),
                            json.dumps(tr, ensure_ascii=False),
                            maintenant,
                        ),
                    )
                self._connexion.commit()
                return titre
            except BaseException:
                self._connexion.rollback()
                raise

    def rename(self, cid: str, titre: str) -> bool:
        propre = _titre(titre)
        if not titre.strip():
            raise ValueError("le titre est vide")
        with self._verrou:
            try:
                curseur = self._connexion.execute(
                    "UPDATE conversations SET title = ? WHERE id = ?", (propre, cid)
                )
                self._connexion.commit()
                return curseur.rowcount > 0
            except BaseException:
                self._connexion.rollback()  # sinon la transaction resterait ouverte
                raise

    def delete(self, cid: str) -> bool:
        with self._verrou:
            try:
                curseur = self._connexion.execute("DELETE FROM conversations WHERE id = ?", (cid,))
                self._connexion.commit()
                return curseur.rowcount > 0
            except BaseException:
                self._connexion.rollback()
                raise
