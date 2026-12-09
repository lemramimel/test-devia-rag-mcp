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

## Ingestion du corpus (RAG)

```bash
uv run python -m src.ingest      # découpe, vectorise (OpenRouter) et indexe corpus/
```

La commande est idempotente : chaque chunk a un identifiant dérivé de son contenu, donc relancer
n'ajoute rien, ne recalcule que les chunks modifiés et supprime ceux qui ont disparu. Elle affiche
un résumé (documents, chunks nouveaux, inchangés, supprimés). `README.md` et `PIEGES.md` du corpus
ne sont jamais indexés.

### Choix techniques

- **Chunking** : par sections Markdown (étiquette « Document › Section », reprise dans les
  citations), puis repli par taille (1 000 caractères) avec chevauchement de 150 caractères sur
  une limite de mot. Les tableaux restent entiers quand ils tiennent, sinon l'en-tête est répété.
  1 000 caractères tiennent dans les 512 jetons du modèle de repli.
- **Embeddings** : `qwen/qwen3-embedding-8b` via OpenRouter, multilingue et long contexte ;
  `intfloat/multilingual-e5-large` en repli. Le repli ne joue qu'à la création de l'index : mélanger
  deux modèles dans un même index n'a pas de sens, et une panne passagère ne remplace jamais un
  index existant. Changer de modèle reconstruit l'index.
- **Stockage vectoriel** : Qdrant en mode embarqué (un dossier `data/index/`, aucun serveur),
  similarité cosinus. Le texte des chunks est conservé dans l'index pour la recherche lexicale.

### Limites connues

- Le mode embarqué verrouille le dossier : un seul processus à la fois l'ouvre.
- Pour repartir de zéro, supprimer `data/index/`.
- Une vingtaine de chunks sont très courts (lignes de version, sections d'une phrase) ; leur effet sur
  le retrieval sera mesuré avec le script d'évaluation.

(le reste du README sera complété ticket par ticket)
