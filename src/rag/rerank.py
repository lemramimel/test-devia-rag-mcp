"""Reranking des candidats via l'endpoint /rerank d'OpenRouter (aucun modèle local)."""

import math
from typing import Protocol

import httpx

from src.rag.embeddings import OPENROUTER_BASE_URL


class RerankError(Exception):
    """Le service de reranking a échoué ou renvoyé une réponse inutilisable."""


class Reranker(Protocol):
    def rerank(self, query: str, documents: list[str]) -> list[float]:
        """Score de chaque document, dans l'ordre reçu (plus haut = plus pertinent)."""
        ...


class OpenRouterReranker:
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ):
        if not model:
            raise ValueError("le modèle de reranking est obligatoire")
        self.model = model
        self._api_key = api_key
        # Aucune redirection, variables de proxy ignorées : la clé ne part que vers OpenRouter.
        self._client = client or httpx.Client(timeout=timeout, trust_env=False)

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        if not query.strip():
            raise ValueError("la requête est vide")
        if not documents:
            return []
        try:
            reponse = self._client.post(
                f"{OPENROUTER_BASE_URL}/rerank",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"model": self.model, "query": query, "documents": documents},
            )
            reponse.raise_for_status()
            donnees = reponse.json()
        except httpx.HTTPStatusError as exc:
            raise RerankError(f"{self.model} : statut HTTP {exc.response.status_code}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise RerankError(f"{self.model} : {type(exc).__name__}") from exc
        resultats = donnees.get("results") if isinstance(donnees, dict) else None
        if not isinstance(resultats, list) or len(resultats) != len(documents):
            raise RerankError(f"{self.model} : réponse incomplète")
        scores: list[float | None] = [None] * len(documents)
        for r in resultats:
            i = r.get("index") if isinstance(r, dict) else None
            s = r.get("relevance_score") if isinstance(r, dict) else None
            if (
                not isinstance(i, int)
                or isinstance(i, bool)
                or not 0 <= i < len(documents)
                or scores[i] is not None
                or isinstance(s, bool)
                or not isinstance(s, int | float)
                or not math.isfinite(s)
            ):
                raise RerankError(f"{self.model} : résultat invalide")
            scores[i] = float(s)
        return [s for s in scores if s is not None]
