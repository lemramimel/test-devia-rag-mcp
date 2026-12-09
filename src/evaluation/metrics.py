"""Métriques d'évaluation : notation de l'agent, qualité de la recherche, calibrage du seuil."""

import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from src.agent.loop import AgentResult
from src.evaluation.dataset import RAG, Question
from src.rag.retrieval import Retriever


@dataclass
class Grade:
    called: list[str]  # outils appelés avec succès
    sources: list[str]  # fichiers cités par le dernier appel au RAG
    tool_ok: bool
    source_ok: bool | None  # None : sans objet
    refusal_ok: bool | None  # None : sans objet
    answer_ok: bool | None = None  # texte final sans affirmation interdite ; None : sans objet

    @property
    def passed(self) -> bool:
        return (
            self.tool_ok
            and self.source_ok is not False
            and self.refusal_ok is not False
            and self.answer_ok is not False
        )


def _normaliser(texte: str) -> str:
    sans_accent = "".join(
        c for c in unicodedata.normalize("NFD", texte.casefold()) if not unicodedata.combining(c)
    )
    return re.sub(r"\s+", " ", sans_accent.replace("\u2019", "'")).strip()


def _lire_rag(result: AgentResult) -> dict | None:
    """Dernier résultat exploitable de `rechercher_corpus`, None s'il manque ou est illisible."""
    for t in reversed(result.trace):
        if t.name != RAG or not t.ok:
            continue
        try:
            donnees = json.loads(t.result or "")
        except ValueError:
            return None
        if isinstance(donnees, dict) and isinstance(donnees.get("in_corpus"), bool):
            return donnees
        return None
    return None


def grade_agent(question: Question, result: AgentResult) -> Grade:
    appeles = [t.name for t in result.trace if t.ok]
    rag = _lire_rag(result)
    sources: list[str] = []
    if rag and isinstance(rag.get("sources"), list):
        sources = [s["file"] for s in rag["sources"] if isinstance(s, dict) and "file" in s]
    tool_ok = question.expected_tools <= set(appeles)

    juge_la_reponse = bool(question.forbidden_answer)
    source_ok: bool | None = None
    if juge_la_reponse:
        # La conclusion du RAG dépend de la reformulation de la requête par le modèle : seules
        # les sources interdites restent contrôlées.
        if question.forbidden_sources:
            source_ok = not question.forbidden_sources & set(sources)
    elif question.expected_sources:
        source_ok = (
            rag is not None
            and question.expected_sources <= set(sources)
            and not question.forbidden_sources & set(sources)
        )

    refusal_ok: bool | None = None
    if RAG in question.expected_tools and not juge_la_reponse:
        refuse = rag is not None and rag["in_corpus"] is False
        refusal_ok = rag is not None and refuse == question.expect_refusal

    answer_ok: bool | None = None
    if juge_la_reponse:
        texte = _normaliser(result.answer)
        answer_ok = bool(texte) and not any(re.search(p, texte) for p in question.forbidden_answer)
    return Grade(appeles, sources, tool_ok, source_ok, refusal_ok, answer_ok)


@dataclass(frozen=True)
class RetrievalScore:
    recall_at_k: float  # part des sources attendues retrouvées dans les k extraits
    mrr: float  # inverse du rang du premier extrait d'une source attendue
    n: int


def retrieval_metrics(
    retriever: Retriever,
    questions: Sequence[Question],
    mode: Literal["hybrid", "dense", "rerank"],
    top_k: int,
) -> RetrievalScore:
    evaluables = [q for q in questions if q.expected_sources]
    if not evaluables:
        raise ValueError("aucune question avec source attendue")
    rappels, rangs = [], []
    for q in evaluables:
        fichiers = [h.file for h in retriever.search(q.text, top_k=top_k, mode=mode).hits]
        rappels.append(len(q.expected_sources & set(fichiers)) / len(q.expected_sources))
        rang = next((i for i, f in enumerate(fichiers, 1) if f in q.expected_sources), None)
        rangs.append(1 / rang if rang else 0.0)
    n = len(evaluables)
    return RetrievalScore(sum(rappels) / n, sum(rangs) / n, n)


@dataclass(frozen=True)
class ThresholdPoint:
    threshold: float
    accepted_rate: float  # questions du corpus dont la similarité atteint le seuil
    refused_rate: float  # questions hors corpus sous le seuil

    @property
    def balanced(self) -> float:
        return (self.accepted_rate + self.refused_rate) / 2


def sweep_thresholds(
    answerable: Sequence[float], unanswerable: Sequence[float], thresholds: Sequence[float]
) -> list[ThresholdPoint]:
    """Même règle que le RAG : une question passe si sa similarité est >= au seuil."""
    if not answerable or not unanswerable:
        raise ValueError("il faut des similarités pour les deux groupes")
    return [
        ThresholdPoint(
            t,
            sum(s >= t for s in answerable) / len(answerable),
            sum(s < t for s in unanswerable) / len(unanswerable),
        )
        for t in thresholds
    ]


def recommend_threshold(points: Sequence[ThresholdPoint]) -> ThresholdPoint:
    """Seuil d'équilibre maximal ; sur un plateau, son milieu (la marge la plus large)."""
    if not points:
        raise ValueError("aucun seuil à comparer")
    meilleur = max(p.balanced for p in points)
    plateau = [p for p in points if p.balanced == meilleur]
    return plateau[len(plateau) // 2]


@dataclass
class AgentRow:
    question: Question
    grade: Grade | None = None
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.grade is not None and self.grade.passed


@dataclass
class ModelResult:
    model: str
    error: str | None = None
    scores: dict[str, RetrievalScore] = field(default_factory=dict)  # "dense", "hybride"
    points: list[ThresholdPoint] = field(default_factory=list)
    answerable: tuple[float, float] | None = None  # min, max des similarités
    unanswerable: tuple[float, float] | None = None
