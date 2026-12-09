# Test technique DevIA : assistant RAG + MCP

Assistant sur le thème logistique fictif TransAlpes : RAG sur un corpus interne et
serveur MCP d'outils. Énoncé : `docs/enonce.pdf`.

## Lancement

```bash
uv sync                      # installe les dépendances depuis uv.lock
cp .env.example .env         # puis renseigner OPENROUTER_API_KEY
uv run pytest                # tests
uv run ruff check .          # lint
```

La configuration est validée au démarrage : une variable manquante ou invalide
produit un message qui cite son nom.

## Corpus

`corpus/` contient 11 documents fictifs de l'entreprise TransAlpes (livraison, retours, SLA, tarifs, douane, incidents…), avec des chiffres exploitables par les outils de calcul. Trois pièges volontaires y sont placés : une contradiction, une information absente et une injection de prompt. Ils sont décrits dans `corpus/PIEGES.md`, qui, comme `corpus/README.md`, ne doit pas être indexé.

(le reste du README sera complété ticket par ticket)
