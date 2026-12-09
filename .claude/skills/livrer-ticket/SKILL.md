---
name: livrer-ticket
description: Livre un ticket GitHub Issues de bout en bout — survol, analyse, branche, tests d'abord, développement avec bmad-build, relecture par sous-agent, correctifs, PR, fusion en squash. À invoquer uniquement par son nom (/livrer-ticket 3).
argument-hint: "<n° d'issue> [--sans-fusion]"
disable-model-invocation: true
---

# Livrer un ticket de bout en bout

Cycle : **survol → analyse → branche → tests d'abord → développement → relecture → correctifs → PR → fusion**.

L'invocation vaut autorisation, pour ce ticket uniquement, de : créer la branche, lancer des sous-agents, pousser, ouvrir la PR, fusionner en squash dans `main` et supprimer la branche. Jamais de `--force`, jamais de tag.

Avec `--sans-fusion` (dans `$ARGUMENTS`), le cycle s'arrête après l'étape 7 : donner le lien de la PR et rendre la main.

## Règles de forme (non négociables, voir `CLAUDE.md`)

- Commits et PR **en français**, `type(portée): résumé`.
- Titre de commit : 72 caractères max. Message complet : 80 mots max.
- Titre de PR : 70 caractères max, terminé par `(#n)`. Description : 120 mots max, trois rubriques courtes : **Objectif**, **Changements**, **Vérification**, plus `Closes #n`.
- **Aucune attribution** : ni `Co-Authored-By`, ni « Generated with », ni mention de Claude ou d'un outil d'IA, dans les commits comme dans la PR. Le hook `.githooks/commit-msg` refuse sinon : ne jamais le contourner (`--no-verify` interdit).
- Branche `<type>/<portée>-<description-courte>`, kebab-case, minuscules, sans accent, depuis `main`.

## Règles d'arrêt

Rendre la main en disant où on en est (branche, commit, PR) si :

- l'énoncé du ticket est ambigu ou contradictoire : poser la question avant de coder ;
- une dépendance (« Bloqué par #m ») n'est pas fermée ;
- une relecture exige une décision d'architecture ;
- après **2 tours** de correctifs, des constats bloquants subsistent ;
- le CI échoue deux fois ou sans lien avec le diff ;
- la fusion est refusée ;
- il faut modifier un fichier hors périmètre du ticket.

## Étapes

### 0. Pré-vol

1. `gh issue view <n> --json number,title,body,state,labels` : lire objectif, critères d'acceptation, dépendances. Issue fermée ou introuvable : arrêt.
2. Vérifier que chaque issue listée dans « Bloqué par » est fermée.
3. `git status --porcelain` vide, `gh auth status` OK, `git config core.hooksPath` vaut `.githooks`.
4. `git switch main && git pull --ff-only`.

### 1. Survol

Avant d'analyser le ticket, situer le code : lire `README.md`, `CLAUDE.md`, l'arborescence et les modules voisins du ticket. Ne rien modifier. Objectif : savoir où le ticket s'insère et quelles conventions respecter.

### 2. Analyse du ticket

Écrire pour soi (pas de fichier) : ce qui est demandé, les critères d'acceptation numérotés, les cas limites, ce qui est explicitement hors périmètre, les fichiers probables. Si un point est flou, arrêt et question (règle d'arrêt 1).

### 3. Branche

`git switch -c <type>/<portée>-<description>`. Si elle existe déjà, la reprendre.

### 4. Tests d'abord (TDD)

1. À partir des critères d'acceptation (pas du code existant), écrire les tests pytest dans `tests/` : un par critère, plus les cas limites évidents. Les appels LLM, réseau et embeddings sont **mockés** : aucun test ne dépend de la clé OpenRouter.
2. Les lancer (`pytest <fichier>`) et **vérifier qu'ils échouent pour la bonne raison** : comportement absent, pas erreur d'import. Un test qui passe déjà ne prouve rien.
3. Committer : `test(portée): <ce qui est testé>`.

Ticket sans logique testable (docs, corpus, config) : passer cette étape en le disant.

### 5. Développement — `bmad-build`

Invoquer le skill `bmad-build` avec l'énoncé et les critères du ticket, `review=none` (la relecture de l'étape 6 la remplace). Consigne : faire passer les tests de l'étape 4 **sans modifier leurs attentes** ; si une attente paraît fausse, s'arrêter et demander.

`bmad-build` ne pousse pas : c'est voulu. À son retour :
- arbre propre, commits conformes aux règles de forme (sinon `git commit --amend` / `git rebase` sur les commits **locaux non poussés** uniquement) ;
- `ruff check .` et `pytest` verts.

### 6. Relecture — sous-agent `bmad-review`

Lancer un sous-agent (`Agent`, type `general-purpose`) au prompt autonome :

> Invoque le skill `bmad-review` sur le diff `main...HEAD` du dépôt `/home/lemra/Documents/Github/test-devia-rag-mcp`. Contexte : <énoncé et critères du ticket>. Vérifie que chaque critère est couvert par un test qui a un sens, que les attentes des tests n'ont pas été affaiblies, qu'aucune clé ni donnée sensible n'est commitée, et que le code ne contourne pas l'anti-hallucination du RAG (seuil, citations) ni la défense contre l'injection de prompts. Ne modifie rien, ne committe pas, ne pousse pas. Rends les constats triés (bloquant / important / mineur) avec fichier:ligne, problème et correction proposée.

### 7. Correctifs

Pour chaque constat bloquant ou important : le vérifier dans le code (il peut être faux, dire pourquoi on l'écarte), le corriger par un commit `fix(portée): …`, relancer lint et tests. Puis nouvelle relecture par un sous-agent neuf. Maximum 2 tours. Mineurs triviaux corrigés, les autres listés dans la PR.

### 8. Documentation

Si le ticket change l'architecture, un choix technique ou une limite connue, mettre à jour la section correspondante du `README.md` (architecture, choix et justifications, objectifs atteints ou non, limites). Le README se construit ticket par ticket : c'est un livrable.

### 9. Push et PR

```bash
git push -u origin HEAD
gh pr create --base main --title "<type>(<portée>): <résumé> (#n)" --body "<description ≤ 120 mots>"
```

Relire titre et corps avant l'envoi : limites de mots, français, aucune attribution.

### 10. CI

S'il y a un workflow : `gh pr checks --watch --fail-fast`. Échec : `gh run view --log-failed`, une seule correction, puis arrêt. Sans CI : relancer `pytest` et `ruff check .` en local et le dire.

### 11. Fusion et nettoyage

Sauter avec `--sans-fusion`. Sinon, CI vert :

```bash
gh pr merge --squash --delete-branch
git switch main && git pull --ff-only
git branch -D <branche>
git fetch --prune
```

Le message de squash reprend le titre de la PR. `Closes #n` ferme l'issue à la fusion. Vérifier que la branche a disparu en local et sur `origin`.

### 12. Compte rendu

Trois lignes : ce qui est livré, lien de la PR, résultat de la relecture (corrigés / écartés / différés).
