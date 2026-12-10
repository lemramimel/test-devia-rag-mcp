# RAG : ingestion, recherche, reranking

Détail du système de recherche documentaire (retrieval-augmented generation) : comment le corpus est lu et indexé, comment une question trouve ses extraits, comment la réponse reste sourcée. Vue d'ensemble et schémas : [README, section 2](../README.md#22-workflow-rag).

## Ingestion du corpus (RAG)

Formats lus dans `corpus/` (un seul niveau, sans sous-dossier) : Markdown, texte brut, HTML,
Word (`.docx`) et PDF avec couche texte. Le corpus fourni est en Markdown parce qu'il est fictif et
écrit pour l'exercice ; les autres formats sont ceux qu'on rencontre en entreprise.

```bash
uv run python -m src.ingest              # découpe, vectorise (OpenRouter) et indexe corpus/
uv run python -m src.ingest --rebuild    # repart d'un index vide
```

La commande est idempotente : chaque chunk a un identifiant dérivé de son contenu (fichier, section,
texte), donc relancer n'ajoute rien, ne recalcule que les chunks dont le texte change (et leur voisin immédiat, à cause du
chevauchement) et supprime ceux qui ont disparu. Elle affiche
un résumé (documents, chunks nouveaux, inchangés, supprimés). `README.md` et `PIEGES.md` du corpus
ne sont jamais indexés.

### Formats et sections

Chaque format est converti en sections `(étiquette, texte)` par `src/rag/loaders.py`, puis passe par
le même chunking : les citations restent de la forme `[fichier.ext › section]`.

| Format | Sections |
|---|---|
| `.md` | titres `#` (comportement historique, chunks identiques) |
| `.html`, `.htm` | titres `h1`-`h6` ; tableaux gardés en lignes `\| a \| b \|` |
| `.docx` | styles « Titre n » (reconnus aussi par leur nom dans `styles.xml`, ou niveau de plan) |
| `.pdf` | signets du PDF s'il y en a, sinon une section « Page n » par page |
| `.txt` | une seule section, nommée d'après le fichier (les `#` restent du texte) |

Ce qu'un lecteur ne voit pas n'est jamais extrait : scripts, styles, commentaires HTML, éléments
`hidden`, `aria-hidden`, `<dialog>` fermé, styles en ligne qui cachent (`display:none`,
`font-size:0`, `opacity:0`, texte repoussé hors de l'écran), texte masqué de Word (propriété, style
de paragraphe ou de caractère, taille nulle). Les caractères invisibles (caractères « balises », sélecteurs de variation, sens d'écriture, largeur nulle) sont retirés de tous les formats, Markdown compris. Le HTML mal fermé (cellules, rangées, `<head>`, listes) est interprété comme le ferait un navigateur. Ce qui n'est pas détecté : une classe CSS définie
ailleurs, du texte de la couleur du fond, tout le texte caché d'un PDF ; la neutralisation des
extraits à la réponse reste la défense de dernier recours. Un fichier inutilisable (PDF chiffré
ou scanné sans texte, archive corrompue, format inconnu, fichier vide) est ignoré avec sa raison ; il
n'arrête pas les autres et apparaît dans le résumé (`ignoré : nom (raison)`). Bornes : 20 Mo par
fichier, 300 pages par PDF, 20 Mo décompressés par partie d'un `.docx`, 512 niveaux d'imbrication HTML,
`DOCTYPE` et entités XML refusés, liens symboliques hors du dossier ignorés.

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

- **Pas d'OCR** : un PDF scanné (images) est refusé. Un PDF sans signets est découpé par page, pas
  par titre : ses titres ne sont pas reconnus. Les images, notes de bas de page et en-têtes ne sont pas
  extraits. Le texte caché d'un PDF (blanc sur blanc, corps nul) ne peut pas être distingué du reste ;
  la défense contre l'injection s'applique ensuite comme pour tout extrait.
- Un fichier qui devient illisible (ex. PDF remplacé par un scan) est signalé comme ignoré, et ses
  chunks sont retirés de l'index à la réindexation : l'index reflète ce qui est lisible aujourd'hui.
- Pas d'import de fichiers depuis l'interface web : on dépose les documents dans `corpus/` et on
  relance `python -m src.ingest`. Deux fichiers de même nom et d'extensions différentes (`a.pdf`,
  `a.docx`) restent distincts (l'extension fait partie de la citation).

- Le mode embarqué verrouille le dossier : un seul processus à la fois l'ouvre.
- Les embeddings sont tous calculés avant la première écriture : une panne du fournisseur laisse
  l'index intact. Une interruption pendant l'écriture laisse un index partiel, complété à la
  relance (`--rebuild` pour repartir de zéro).
- Un index créé avec le modèle de repli (panne au premier lancement) le garde ; `--rebuild`
  permet de revenir au modèle principal.
- Une vingtaine de chunks sont très courts (lignes de version, sections d'une phrase) ; leur effet sur
  le retrieval sera mesuré avec le script d'évaluation.

## Recherche et réponse sourcée

Recherche hybride : similarité dense (Qdrant, cosinus) et BM25 maison (minuscules, sans accents,
mots vides et pluriels retirés), fusionnées par RRF. `RETRIEVAL_TOP_K` (5) extraits sont transmis
au modèle dans un prompt strict : réponse tirée des seuls extraits, délimiteurs `<extrait>`,
consigne d'ignorer toute instruction qu'ils contiennent et de signaler une contradiction. La sortie
est un JSON validé par Pydantic (`RagAnswer`) ; les sources sont déduites des citations
`[fichier › section]` vérifiées contre les extraits, jamais d'une liste fournie par le modèle. Une
sortie invalide est redemandée une fois, puis `RagError`.

- **Seuil** : le RRF ne mesure que des rangs. Si la meilleure similarité dense est sous
  `RETRIEVAL_THRESHOLD`, aucune génération : réponse « hors corpus » (`in_corpus` faux). Sinon les
  k extraits passent tous. `confidence` est cette similarité (0 à 1), calculée par le code.
- **Préfixes d'embeddings** : `passage:` / `query:` pour e5, instruction de requête pour qwen3,
  appliqués par l'embedder ; le modèle de l'index sert aussi à vectoriser la question.

Limites : 0,35 est une valeur initiale, à calibrer avec `python -m src.evaluation` (e5 compresse les
cosinus) ; le `Retriever` garde l'index ouvert, donc ingestion et recherche ne peuvent pas tourner
en même temps ; l'injection de prompt est traitée par la défense décrite dans [Protection contre l'injection de prompts](securite.md) ;
`confidence` mesure la proximité du meilleur extrait, pas l'exactitude de la réponse.

- La validation vérifie qu'une citation désigne l'un des extraits transmis, pas que l'affirmation en
  provient : le modèle reste libre de mal attribuer un fait à un extrait voisin.
- Quand le modèle répond `in_corpus` faux (extraits pertinents mais sans la réponse), son phrasé est
  conservé ; seul le prompt lui interdit d'ajouter des informations.
- Les citations sont l'unique source des `sources` : une fausse citation copiée dans un extrait est
  neutralisée (parenthèses), et tous les chevrons d'un extrait sont échappés.
- Le BM25 retire le « s » final par heuristique (« temps » devient « temp »), sans effet sur le
  classement puisque la requête et les documents sont traités de la même façon.
- Un index créé avant l'ajout des préfixes d'embeddings est reconnu comme ancien format et
  reconstruit par `python -m src.ingest`, avec le modèle principal même si l'ancien index utilisait
  le modèle de repli.

## Reranking des candidats

Après la recherche hybride, les 20 meilleurs candidats (`RERANK_CANDIDATES`) sont reclassés par un
reranker, et les 5 premiers sont transmis au modèle. Le reranker est servi par OpenRouter
(`/rerank`, `RERANK_MODEL=cohere/rerank-5-fast`, environ 0,02 $ le million de jetons) : aucun
modèle ni dépendance locale à télécharger. `RERANK_MODEL=` (vide) le désactive.

**Mesure** (`python -m src.evaluation`, 13 questions à source connue, rappel@5 / MRR) :

| Embeddings | dense | hybride | hybride + reranking |
|---|---|---|---|
| `qwen/qwen3-embedding-8b` (principal) | 0,85 / 0,85 | 0,92 / 0,87 | **1,00 / 0,91** |
| `intfloat/multilingual-e5-large` | 1,00 / 0,94 | 0,92 / 0,88 | 1,00 / 0,91 |

Un essai préalable avec `qwen/qwen3-reranker-8b` donne le même rappel (1,00) et un MRR voisin (0,92) :
l'écart avec Cohere tient à un rang sur une question. Côté agent (Haiku 5.5, 10 questions), le score
reste de 8/10, sans lien établi avec le reranking : les échecs diffèrent d'une exécution à l'autre
(Q10 refuse bien l'Islande 4 fois sur 4, avec ou sans reranking, lorsque le RAG est interrogé
directement). Le reranking a donc été gardé pour son gain de recherche, pas pour un gain de réponse.

- **Seuil inchangé** : le seuil « hors corpus » reste fondé sur la similarité dense du meilleur
  extrait ; le score du reranker ne sert qu'à ordonner, jamais à décider de répondre.
- **Panne tolérée** : si le service de reranking échoue, la recherche retombe sur l'ordre hybride
  (avertissement du logger `rag`) ; dans l'évaluation, l'échec est une erreur explicite.

Limites : 13 questions, c'est peu (un seul rang change le résultat) ; avec l'embedding de repli e5,
la recherche dense seule fait mieux que l'hybride reranké sur le MRR (0,94 contre 0,91) ; un appel
réseau de plus par recherche (environ 0,9 s pour 20 candidats mesuré) ; les textes des extraits sont
envoyés à un fournisseur tiers (pour un corpus confidentiel, désactiver avec `RERANK_MODEL=`) ; le reranker ne voit pas le seuil et peut remonter un extrait peu
pertinent si tous le sont.

## Schémas

Les schémas de `docs/schemas/` sont des sources PlantUML versionnées (`*.puml`) avec leur rendu SVG.
Pour les régénérer : `java -jar plantuml.jar -tsvg docs/schemas/*.puml` (Graphviz requis pour
l'architecture).
