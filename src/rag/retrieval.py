"""Recherche hybride : dense (cosinus) + BM25 lexical, fusionnées par RRF."""

import logging
import math
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from src.rag.embeddings import Embedder, EmbeddingError
from src.rag.errors import RagError
from src.rag.rerank import Reranker, RerankError
from src.rag.store import IndexLockedError, VectorStore

log = logging.getLogger("rag")

_MOTS_VIDES = frozenset(
    "le la les l un une des de du d et ou en au aux a ce ces cet cette ca que qui quoi "
    "dans sur par pour avec est sont etre il elle ils elles on je tu nous vous "
    "se sa son ses leur leurs mon ma mes ne y s c j m n t qu".split()
)
_MOT = re.compile(r"[a-z0-9]+")
_RRF_K = 60


def tokenize(texte: str) -> list[str]:
    """Minuscules, sans accents ni mots vides ; pluriel retiré (« colis » devient « coli »)."""
    sans_accent = "".join(
        c for c in unicodedata.normalize("NFKD", texte.lower()) if not unicodedata.combining(c)
    )
    jetons = []
    for mot in _MOT.findall(sans_accent):
        if mot in _MOTS_VIDES:
            continue
        if len(mot) > 3 and mot.endswith("s"):
            mot = mot[:-1]
        jetons.append(mot)
    return jetons


class BM25:
    """BM25 Okapi sur des documents déjà tokenisés."""

    def __init__(self, documents: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self._k1, self._b = k1, b
        self._tf = [{} for _ in documents]
        self._len = [len(d) for d in documents]
        df: dict[str, int] = {}
        for tf, doc in zip(self._tf, documents, strict=True):
            for mot in doc:
                tf[mot] = tf.get(mot, 0) + 1
            for mot in tf:
                df[mot] = df.get(mot, 0) + 1
        n = len(documents)
        self._idf = {m: math.log(1 + (n - c + 0.5) / (c + 0.5)) for m, c in df.items()}
        self._avg = (sum(self._len) / n) if n else 0.0

    def scores(self, requete: Sequence[str]) -> list[float]:
        resultat = []
        for tf, longueur in zip(self._tf, self._len, strict=True):
            score = 0.0
            for mot in set(requete):
                freq = tf.get(mot)
                if not freq:
                    continue
                norme = 1 - self._b + self._b * (longueur / self._avg if self._avg else 1.0)
                score += self._idf[mot] * freq * (self._k1 + 1) / (freq + self._k1 * norme)
            resultat.append(score)
        return resultat


def rrf_fuse(classements: Sequence[Sequence[str]], k: int = _RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion : somme de 1 / (k + rang) ; égalités dans l'ordre d'apparition."""
    scores: dict[str, float] = {}
    for classement in classements:
        for rang, id_ in enumerate(classement, start=1):
            scores[id_] = scores.get(id_, 0.0) + 1 / (k + rang)
    return sorted(scores.items(), key=lambda t: t[1], reverse=True)


@dataclass(frozen=True)
class Hit:
    id: str
    file: str
    section: str
    text: str
    score: float  # score RRF : ne mesure que des rangs, jamais comparé à un seuil
    dense: float | None  # similarité cosinus (0 à 1), None si absent de la recherche dense
    bm25: float | None  # score BM25, None si aucun terme en commun

    @property
    def citation(self) -> str:
        """Référence `[fichier › section]` ; les crochets du titre deviennent des parenthèses."""
        fichier = self.file.replace("[", "(").replace("]", ")")
        section = self.section.replace("[", "(").replace("]", ")")
        return f"[{fichier} › {section}]"


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]
    best_similarity: float  # meilleur cosinus dense, entre 0 et 1


class Retriever:
    """Garde l'index ouvert : le mode embarqué verrouille le dossier."""

    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
        rerank_candidates: int = 20,
    ):
        if rerank_candidates < 1:
            raise ValueError("rerank_candidates doit être positif")
        self._store = store
        self._embedder = embedder
        self._reranker = reranker
        self._rerank_candidates = rerank_candidates
        self._payloads: dict[str, dict] = store.records()
        self._ids = list(self._payloads)
        self._bm25 = BM25(
            [
                tokenize(
                    f"{self._payloads[i].get('section', '')} {self._payloads[i].get('text', '')}"
                )
                for i in self._ids
            ]
        )

    @classmethod
    def from_index(
        cls,
        index_dir: Path | str,
        embedder_factory: Callable[[str], Embedder],
        reranker: Reranker | None = None,
        rerank_candidates: int = 20,
    ) -> "Retriever":
        if not Path(index_dir).is_dir():
            raise RagError(f"index absent : lancer `uv run python -m src.ingest` ({index_dir})")
        try:
            store = VectorStore(index_dir)
        except IndexLockedError as exc:
            raise RagError(str(exc)) from exc
        try:
            modele = store.model
            if modele is None or store.count() == 0:
                raise RagError(
                    "index absent, vide ou d'un ancien format : "
                    f"lancer `uv run python -m src.ingest` ({index_dir})"
                )
            return cls(store, embedder_factory(modele), reranker, rerank_candidates)
        except BaseException:
            store.close()
            raise

    def __enter__(self) -> "Retriever":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._store.close()

    def search(
        self,
        question: str,
        top_k: int = 5,
        mode: Literal["hybrid", "dense", "rerank"] | None = None,
    ) -> SearchResult:
        """`dense` ne classe que par similarité (sert à comparer avec la recherche hybride).

        `rerank` reclasse les candidats hybrides par le reranker (erreur s'il échoue). Sans `mode`,
        la recherche est rerankée si un reranker est configuré (repli sur l'hybride, journalisé,
        s'il échoue), hybride sinon. Le seuil ne dépend que de la similarité dense.
        """
        if not question.strip():
            raise ValueError("la question est vide")
        if top_k < 1:
            raise ValueError("top_k doit être positif")
        if mode not in (None, "hybrid", "dense", "rerank"):
            raise ValueError("mode inconnu : hybrid, dense ou rerank")
        if mode == "rerank" and self._reranker is None:
            raise ValueError("mode rerank : aucun reranker configuré")
        explicite = mode is not None
        if mode is None:
            mode = "rerank" if self._reranker is not None else "hybrid"
        try:
            vecteur = self._embedder.embed_query(question)
        except EmbeddingError as exc:
            raise RagError(f"embedding de la question impossible : {exc}") from exc
        candidats = max(top_k * 4, 20)
        denses = {
            id_: min(max(score, 0.0), 1.0)  # un cosinus négatif vaut « aucune proximité »
            for id_, score, _ in self._store.search(vecteur, limit=candidats)
            if math.isfinite(score)  # NaN ou infini : point écarté
        }
        lexicaux = {
            id_: s
            for id_, s in zip(self._ids, self._bm25.scores(tokenize(question)), strict=True)
            if s > 0
        }
        classement_lexical = sorted(lexicaux, key=lexicaux.__getitem__, reverse=True)[:candidats]
        if mode == "dense":
            fusion = sorted(denses.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        else:
            fusion = rrf_fuse([list(denses), classement_lexical])
            fusion = fusion[: max(top_k, self._rerank_candidates) if mode == "rerank" else top_k]
        hits = self._hits(fusion, denses, lexicaux)
        if mode == "rerank":
            try:
                hits = self._reclasser(question, hits)[:top_k]
            except RerankError as exc:
                if explicite:
                    raise RagError(f"reranking impossible : {exc}") from exc
                log.warning("reranking indisponible, repli sur la recherche hybride : %s", exc)
                hits = hits[:top_k]
        return SearchResult(hits=hits, best_similarity=max(denses.values(), default=0.0))

    def _hits(
        self,
        fusion: list[tuple[str, float]],
        denses: dict[str, float],
        lexicaux: dict[str, float],
    ) -> list[Hit]:
        hits = []
        for id_, score in fusion:
            payload = self._payloads.get(id_, {})
            hits.append(
                Hit(
                    id=id_,
                    file=payload.get("file", ""),
                    section=payload.get("section", ""),
                    text=payload.get("text", ""),
                    score=score,
                    dense=denses.get(id_),
                    bm25=lexicaux.get(id_),
                )
            )
        return hits

    def _reclasser(self, question: str, hits: list[Hit]) -> list[Hit]:
        assert self._reranker is not None
        scores = self._reranker.rerank(question, [f"{h.section}\n\n{h.text}" for h in hits])
        if len(scores) != len(hits):
            raise RerankError("nombre de scores inattendu")
        ordre = sorted(range(len(hits)), key=lambda i: scores[i], reverse=True)  # stable
        return [hits[i] for i in ordre]
