"""Embeddings via l'API compatible OpenAI d'OpenRouter."""

from typing import Protocol

import openai

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class EmbeddingError(Exception):
    """Le fournisseur d'embeddings a échoué ou renvoyé une réponse inutilisable."""


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def make_openrouter_client(api_key: str) -> openai.OpenAI:
    """Client avec réessais automatiques (délais de relance exponentiels) et délai maximal."""
    return openai.OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL, max_retries=3, timeout=60.0)


class OpenRouterEmbedder:
    def __init__(self, client: openai.OpenAI, model: str, batch_size: int = 32):
        if batch_size < 1:
            raise ValueError("batch_size doit être positif")
        self._client = client
        self.model = model
        self._batch_size = batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecteurs: list[list[float]] = []
        for debut in range(0, len(texts), self._batch_size):
            vecteurs.extend(self._embed_batch(texts[debut : debut + self._batch_size]))
        if len({len(v) for v in vecteurs}) > 1:
            raise EmbeddingError(f"{self.model} : vecteurs de dimensions différentes")
        return vecteurs

    def _embed_batch(self, lot: list[str]) -> list[list[float]]:
        try:
            reponse = self._client.embeddings.create(
                model=self.model, input=lot, encoding_format="float"
            )
        except openai.OpenAIError as exc:
            raise EmbeddingError(f"{self.model} : {exc}") from exc
        donnees = getattr(reponse, "data", None)
        if not donnees or len(donnees) != len(lot):
            recus = len(donnees) if donnees else 0
            raise EmbeddingError(f"{self.model} : {recus} vecteurs reçus pour {len(lot)} textes")
        vecteurs = [list(d.embedding) for d in sorted(donnees, key=lambda d: d.index)]
        if any(not v for v in vecteurs):
            raise EmbeddingError(f"{self.model} : vecteur vide reçu")
        return vecteurs
