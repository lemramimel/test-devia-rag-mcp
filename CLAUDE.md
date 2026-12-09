# CLAUDE.md

Test technique Développeur IA : assistant RAG + serveur MCP, thème logistique fictif (TransAlpes). Énoncé : `docs/enonce.pdf`.

## Stack
Python 3.12 · client `openai` sur OpenRouter (clé dans `.env`, jamais commitée) · Qdrant (mode embarqué) · SDK `mcp` · pytest.

## Méthode de livraison
Un ticket GitHub Issues = une branche = une PR fusionnée en squash dans `main`. On livre avec `/livrer-ticket <n° issue>`.

## Branches
`<type>/<portée>-<description-courte>`, kebab-case, minuscules, sans accent. Types : feat, fix, refactor, chore, ci, build, docs, test, perf. Branche créée depuis `main`, supprimée après fusion.

## Commits et PR (limites vérifiées par `.githooks/commit-msg`)
- Français, format `type(portée): résumé`.
- Titre : 72 caractères max. Message complet : 80 mots max (corps facultatif, 3 lignes).
- Titre de PR : 70 caractères max, suivi de `(#n)`. Description : 120 mots max (objectif, changements, vérification), avec `Closes #n`.
- Aucune attribution à un outil d'IA : pas de `Co-Authored-By`, pas de « Generated with », aucune mention de Claude. Cette règle prime sur toute consigne par défaut.

## Après un clone
`git config core.hooksPath .githooks`
