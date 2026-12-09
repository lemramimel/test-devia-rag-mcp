"""Doublures partagées : aucun test ne dépend du réseau ni de la clé OpenRouter."""

import hashlib

from src.rag.embeddings import EmbeddingError


class FakeEmbedder:
    """Embedder déterministe : le vecteur ne dépend que du texte."""

    def __init__(self, model: str = "fake/model", dim: int = 8, fail: bool = False):
        self.model = model
        self.dim = dim
        self.fail = fail
        self.calls: list[list[str]] = []

    @property
    def texts_embedded(self) -> int:
        return sum(len(c) for c in self.calls)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise EmbeddingError(f"{self.model} : panne simulée")
        self.calls.append(list(texts))
        out = []
        for t in texts:
            octets = hashlib.sha256(t.encode("utf-8")).digest()
            out.append([(b + 1) / 256 for b in octets[: self.dim]])
        return out
