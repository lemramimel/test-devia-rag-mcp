"""Doublures partagées : aucun test ne dépend du réseau ni de la clé OpenRouter."""

import hashlib
import math
import re
import unicodedata
import zlib
from types import SimpleNamespace

import pytest

from src.rag.embeddings import EmbeddingError


class FakeEmbedder:
    """Embedder déterministe : le vecteur ne dépend que du texte."""

    def __init__(self, model: str = "fake/model", dim: int = 8, fail: bool = False):
        self.model = model
        self.dim = dim
        self.fail = fail
        self.calls: list[list[str]] = []
        self.queries: list[str] = []

    @property
    def texts_embedded(self) -> int:
        return sum(len(c) for c in self.calls)

    def _vecteur(self, texte: str) -> list[float]:
        octets = hashlib.sha256(texte.encode("utf-8")).digest()
        return [(b + 1) / 256 for b in octets[: self.dim]]

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise EmbeddingError(f"{self.model} : panne simulée")
        self.calls.append(list(texts))
        return [self._vecteur(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        if self.fail:
            raise EmbeddingError(f"{self.model} : panne simulée")
        self.queries.append(text)
        return self._vecteur(text)


class BagEmbedder:
    """Sac de mots hachés : deux textes sans mot commun ont une similarité proche de 0."""

    def __init__(self, model: str = "bag/model", dim: int = 256):
        self.model = model
        self.dim = dim
        self.queries: list[str] = []

    def _vecteur(self, texte: str) -> list[float]:
        sans_accent = unicodedata.normalize("NFKD", texte.lower())
        sans_accent = "".join(c for c in sans_accent if not unicodedata.combining(c))
        vec = [0.0] * self.dim
        for mot in re.findall(r"[a-z0-9]+", sans_accent):
            if len(mot) > 3:  # ignore les mots-outils courts
                vec[zlib.crc32(mot.encode()) % self.dim] += 1.0
        norme = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norme for v in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vecteur(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return self._vecteur(text)


class FakeLLM:
    """Client de chat : renvoie les réponses prévues, dans l'ordre, ou lève l'exception prévue."""

    def __init__(self, *replies: str | Exception):
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, model, messages, **kwargs):
        self.calls.append({"model": model, "messages": messages, **kwargs})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        message = SimpleNamespace(content=reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture(autouse=True)
def _base_web_en_memoire(monkeypatch):
    """Aucun test n'écrit la base des conversations dans le dépôt."""
    monkeypatch.setenv("WEB_DB_PATH", ":memory:")
