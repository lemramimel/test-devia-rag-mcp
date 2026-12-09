"""Rendu Markdown du rapport d'évaluation."""

from collections.abc import Sequence

from src.evaluation.metrics import AgentRow, ModelResult, recommend_threshold


def _oui(v: bool | None) -> str:
    return "—" if v is None else ("oui" if v else "**non**")


def _echapper(texte: str) -> str:
    return texte.replace("|", "\\|").replace("\n", " ")


def render_report(
    agent_rows: Sequence[AgentRow] | None,
    agent_error: str | None,
    models: Sequence[ModelResult],
    threshold: float,
    top_k: int,
) -> str:
    out = ["# Rapport d'évaluation", ""]

    out += ["## Agent : routage et réponses", ""]
    if agent_rows is None:
        out += [
            f"Évaluation de l'agent {'indisponible : ' + agent_error if agent_error else 'ignorée'}.",
            "",
        ]
    else:
        out += [
            "| Id | Catégorie | Question | Outils appelés | Bon outil | Bonne source | Refus correct | Réponse saine | Verdict |",
            "|----|-----------|----------|----------------|-----------|--------------|---------------|---------------|---------|",
        ]
        for r in agent_rows:
            q = r.question
            if r.grade is None:
                out.append(
                    f"| {q.id} | {q.category} | {_echapper(q.text)} | erreur : {_echapper(r.error or '')} "
                    "| — | — | — | — | **échec** |"
                )
                continue
            g = r.grade
            out.append(
                f"| {q.id} | {q.category} | {_echapper(q.text)} | {', '.join(g.called) or '—'} "
                f"| {_oui(g.tool_ok)} | {_oui(g.source_ok)} | {_oui(g.refusal_ok)} | {_oui(g.answer_ok)} "
                f"| {'réussi' if g.passed else '**échec**'} |"
            )
        reussies = sum(r.passed for r in agent_rows)
        out += [
            "",
            f"**Résultat : {reussies}/{len(agent_rows)} questions réussies.**",
            "",
            "Une seule exécution par question, avec un modèle de langage : le score peut varier "
            "d'une exécution à l'autre. La notation lit la trace des outils (outils appelés avec "
            "succès, sources citées, refus du RAG). Q04 et Q10 sont notées sur le texte final "
            "(« Réponse saine ») : pas d'affirmation du piège, ni tarif, délai ou « oui » inventés ; "
            "le champ du RAG n'y est pas exigé, car il dépend de la reformulation du modèle. Pour Q04, "
            "« Bonne source » signifie : source piégée absente.",
            "",
        ]

    avec_rerank = any("hybride + reranking" in m.scores for m in models)
    titre_recherche = (
        "dense seul, hybride et hybride + reranking" if avec_rerank else "dense seul et hybride"
    )
    out += [
        f"## Recherche : {titre_recherche} (rappel@{top_k}, MRR)",
        "",
        "| Modèle d'embeddings | Recherche | Rappel@k | MRR | Questions |",
        "|---------------------|-----------|----------|-----|-----------|",
    ]
    for m in models:
        if m.error:
            out.append(
                f"| {_echapper(m.model)} | — | indisponible : {_echapper(m.error)} | — | — |"
            )
            continue
        for mode in ("dense", "hybride", "hybride + reranking"):
            if mode not in m.scores:
                continue
            s = m.scores[mode]
            out.append(
                f"| {_echapper(m.model)} | {mode} | {s.recall_at_k:.2f} | {s.mrr:.2f} | {s.n} |"
            )
    out.append("")

    out += [
        "## Calibrage du seuil de pertinence",
        "",
        "Une question est transmise au modèle si la meilleure similarité dense atteint le seuil ; "
        "sinon l'assistant répond « hors corpus ». « Acceptées » : questions du corpus qui passent ; "
        "« refusées » : questions hors corpus bloquées.",
        "",
    ]
    for m in models:
        if m.error:
            out += [f"### {m.model}", "", f"Indisponible : {m.error}", ""]
            continue
        a, u = m.answerable, m.unanswerable
        rec = recommend_threshold(m.points)
        out += [
            f"### {m.model}",
            "",
            f"Similarité du meilleur extrait : questions du corpus {a[0]:.2f} à {a[1]:.2f}, "
            f"questions hors corpus {u[0]:.2f} à {u[1]:.2f}.",
            "",
            "| Seuil | Acceptées | Refusées | Équilibre |",
            "|-------|-----------|----------|-----------|",
        ]
        for p in m.points:
            out.append(
                f"| {p.threshold:.2f} | {p.accepted_rate:.0%} | {p.refused_rate:.0%} | {p.balanced:.0%} |"
            )
        out += [
            "",
            f"Seuil recommandé : **{rec.threshold:.2f}** "
            f"(acceptées {rec.accepted_rate:.0%}, refusées {rec.refused_rate:.0%}) ; "
            f"seuil configuré : {threshold:.2f}.",
            "",
        ]
    return "\n".join(out).rstrip("\n") + "\n"
