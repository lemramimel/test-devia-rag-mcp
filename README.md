# Test technique DevIA : assistant RAG + MCP

Assistant sur le thème logistique fictif TransAlpes : il répond en combinant un **corpus interne**
(RAG avec citation des sources et refus honnête quand la réponse n'y est pas) et des **outils
externes** exposés par un **serveur MCP** développé ici (calcul, base de commandes, jours fériés), le
tout orchestré par un agent dont le routage est tracé. Énoncé : `docs/enonce.pdf`.

**Sommaire** : [Démarrage rapide](#démarrage-rapide) · [Architecture](#architecture) ·
[Workflow RAG](#workflow-rag) · [Choix techniques](#choix-techniques-et-justifications) ·
[Serveur MCP seul](#lancer-le-serveur-mcp-seul) ·
[Objectifs atteints et non atteints](#objectifs-atteints-et-non-atteints) ·
[Limites et pistes](#limites-connues-et-pistes-damélioration) · détail par composant :
[ingestion](#ingestion-du-corpus-rag), [recherche](#recherche-et-réponse-sourcée),
[reranking](#reranking-des-candidats), [agent](#agent--routage-rag-et-mcp),
[évaluation](#évaluation-et-calibrage), [interface web](#interface-web),
[injection](#protection-contre-linjection-de-prompts).

## Démarrage rapide

Objectif : de zéro à une première réponse en moins de 5 minutes (build ou `uv sync` : 1 à 2 minutes,
indexation du corpus : quelques dizaines de secondes, selon le réseau et OpenRouter). Seule
condition : une clé OpenRouter.

```bash
cp .env.example .env                  # renseigner OPENROUTER_API_KEY
```

**Avec Docker** (Docker Compose v2) :

```bash
docker compose run --rm ingest        # indexe le corpus, une fois (volume « index »)
docker compose run --rm agent         # CLI interactive ; « quitter » pour sortir
docker compose run --rm -T mcp        # serveur MCP seul, en stdio, sans clé
```

**Sans Docker** (Python 3.12 et [uv](https://docs.astral.sh/uv/)) :

```bash
uv sync
uv run python -m src.ingest
uv run python -m src.agent
```

Interface web en option (même agent, avec historique des conversations) : `uv run python -m src.web`,
voir [Interface web](#interface-web). Les documents du corpus peuvent être en Markdown, texte, HTML,
Word ou PDF (voir [Ingestion](#ingestion-du-corpus-rag)).

Première question à poser : « Dans quel délai signaler un colis abîmé ? » (la réponse signale la
contradiction du corpus). Les trois services sont indépendants et ne démarrent pas avec
`docker compose up` : chacun se lance à la demande.

- **Image** : `python:3.12-slim`, dépendances exactement celles de `uv.lock` (sans les outils de
  développement), utilisateur non root, corpus et base de commandes fictive embarqués. La clé
  OpenRouter n'est jamais dans l'image : elle est lue dans `.env` à l'exécution (`env_file`, comme toute la configuration), et
  `.dockerignore` exclut `.env`, `.git` et les données locales.
- **Agent** : il lance lui-même son serveur MCP en sous-processus stdio dans son conteneur ; le service
  `mcp` sert à brancher un autre client MCP (`docker compose run --rm -T mcp`).
- **Index** : volume Docker nommé `index`, partagé par `ingest` et `agent` ; `docker compose down -v`
  le supprime. Le build et le lancement du service `mcp` ne nécessitent aucune clé.

Limites : si l'index est absent, le message d'erreur de l'agent cite la commande `uv` ; avec Docker,
lancer `docker compose run --rm ingest` ; le délai de 5 minutes n'a pas été mesuré avec une vraie clé dans l'environnement de
développement (le build, le serveur MCP et le refus sans clé sont vérifiés) ; l'image est
reconstruite à chaque changement du code ; le mode embarqué de Qdrant ne permet pas de lancer
`ingest` et `agent` en même temps.

## Architecture

![Architecture : RAG + MCP + orchestration](docs/schemas/architecture.svg)

Trois blocs, reliés par un agent qui décide :

- **RAG** (`src/rag`, `src/ingest.py`) : le corpus est lu (Markdown, texte, HTML, Word, PDF), découpé
  par sections, vectorisé et stocké dans Qdrant. Une question déclenche une recherche hybride
  (dense + BM25, fusion RRF), un reranking, puis une réponse **sourcée** : seuil « hors corpus »,
  citations vérifiées contre les extraits, aucune source inventée.
- **MCP** (`mcp_server`) : un serveur de 7 outils répartis en trois domaines distincts (calcul,
  commandes en base SQLite, jours fériés via une API web). Il tourne en processus séparé (stdio) et
  se lance sans l'agent, voir [Lancer le serveur MCP seul](#lancer-le-serveur-mcp-seul).
- **Orchestration** (`src/agent`) : une boucle d'appels d'outils où le modèle choisit seul entre
  `rechercher_corpus` (le RAG) et les outils MCP, et peut enchaîner les deux (une règle dans le
  corpus, puis un calcul). La CLI et l'interface web (avec historique SQLite) s'y branchent.
- **Défense** (`src/security.py`) : extraits du corpus et sorties d'outils sont des données non
  fiables, délimitées, avec retrait des consignes suspectes.

**Routage traçable** : chaque appel d'outil est enregistré (nom, arguments, durée, état), affiché
dans la CLI (`→ outil {args} · 12 ms · ok`), journalisé en JSON (logger `agent`) et visible dans la
trace repliable de l'interface web. Le choix RAG, MCP ou les deux se lit donc dans cette trace.

```
corpus/          documents fictifs TransAlpes (Markdown) et leurs pièges (PIEGES.md)
src/rag/         lecteurs, chunking, embeddings, index Qdrant, recherche, reranking, réponse sourcée
src/ingest.py    ingestion incrémentale du corpus
src/agent/       boucle d'outils, client MCP, CLI
src/security.py  défense contre l'injection de prompts
src/evaluation/  évaluation automatique (10 questions) et calibrage
src/web/         interface web et historique SQLite
mcp_server/      serveur MCP (calcul, commandes, jours fériés)
tests/           suite pytest, sans appel réseau ni clé
docs/            énoncé et schémas PlantUML (docs/schemas)
```

## Workflow RAG

Ingestion (`python -m src.ingest`), idempotente : seuls les chunks nouveaux sont vectorisés.

![Workflow RAG, ingestion](docs/schemas/workflow-ingestion.svg)

Question (outil `rechercher_corpus`) : à chaque étape, une panne ou un doute se traduit par un
comportement explicite (ordre hybride sans reranker, réponse « hors corpus », relance puis erreur).

![Workflow RAG, question](docs/schemas/workflow-question.svg)

Les schémas sont des sources PlantUML versionnées (`docs/schemas/*.puml`). Pour les régénérer :
`java -jar plantuml.jar -tsvg docs/schemas/*.puml` (Java et [PlantUML](https://plantuml.com)
requis ; Graphviz pour le schéma d'architecture).

## Choix techniques et justifications

| Sujet | Choix | Pourquoi |
|---|---|---|
| Langage, outils | Python 3.12, `uv`, `ruff`, `pytest` | Écosystème IA, dépendances figées (`uv.lock`), lint et tests en CI. |
| Accès aux modèles | Client `openai` sur OpenRouter | Un seul fournisseur et une seule clé pour le LLM, les embeddings et le reranking ; changer de modèle = une variable. |
| Modèle de l'agent | `anthropic/claude-sonnet-5.5` | Meilleur compromis mesuré (voir [Modèle par défaut](#modèle-par-défaut)) ; Haiku 5.5 est 14 fois moins cher mais rate le calcul après règle. |
| Chunking | Par sections (titres), 1 000 caractères, chevauchement 150, tableaux gardés entiers | La section donne la citation `[fichier › section]` ; 1 000 caractères tiennent dans les 512 jetons du modèle de repli ; une grille tarifaire coupée serait inexploitable. |
| Embeddings | `qwen/qwen3-embedding-8b`, repli `multilingual-e5-large` | Multilingue (corpus français) et long contexte ; le repli ne joue qu'à la création de l'index : mélanger deux modèles n'a pas de sens. |
| Stockage vectoriel | Qdrant en mode embarqué (`data/index`) | Aucun serveur à lancer pour un test technique, similarité cosinus, texte conservé pour le lexical. Contrepartie : un seul processus à la fois. |
| Retrieval | Hybride dense + BM25 maison, fusion RRF, reranking Cohere sur 20 candidats | Mesuré sur 13 questions : rappel@5 de 0,85 (dense) à 1,00 (hybride + reranking) avec le modèle principal. |
| Anti-hallucination | Seuil de similarité (0,35), sortie JSON validée, sources déduites des citations vérifiées | Le code, pas le modèle, décide de « hors corpus » et de la liste des sources. |
| MCP | SDK officiel (`FastMCP`, `mcp<2`), transport stdio, logique métier hors du serveur | Lancement indépendant de l'agent ; calculs en `Decimal` et testables sans MCP. |
| Agent | Boucle d'appels d'outils maison, sans framework d'agents | Routage lisible et tracé, garde-fous explicites (8 étapes, délais, anti-boucle) ; peu de dépendances. |
| Injection de prompts | Délimitation, retrait des consignes suspectes, journal (3 couches) | Aucune couche n'est suffisante seule ; voir [Protection contre l'injection de prompts](#protection-contre-linjection-de-prompts). |
| Formats du corpus | Markdown, texte, HTML, Word, PDF avec texte | Le corpus fourni est en Markdown (fictif, écrit pour l'exercice) ; l'entreprise réelle a surtout des PDF et des fichiers Word. Contenu invisible jamais extrait. |
| Interface | Starlette + page statique (Tailwind compilé, aucune ressource externe), conversations en SQLite | Complément de la CLI ; sécurité par défaut (CSP stricte, `127.0.0.1`, contrôles d'origine). |

## Lancer le serveur MCP seul

Le serveur n'a besoin ni de l'agent, ni de clé OpenRouter, ni de `.env` :

```bash
uv run python -m mcp_server                  # serveur stdio (processus à laisser ouvert)
uv run python -m mcp_server.seed_orders      # une fois : data/orders.db (30 commandes fictives)
docker compose run --rm -T mcp               # idem avec Docker (base de commandes déjà générée)
```

Outils exposés :

| Domaine | Outils |
|---|---|
| Calcul | `calculer_frais_expedition`, `appliquer_remise`, `convertir_devise` |
| Base de données (SQLite, lecture seule) | `statut_commande`, `commandes_en_retard`, `rechercher_commandes_client` |
| Web (API Nager.Date) | `jours_feries` |

Réglages optionnels : `MCP_TOOL_TIMEOUT_S` (délai par appel, 10 s) et `ORDERS_DB_PATH`. Pour
brancher un client MCP quelconque, déclarer une commande stdio, par exemple :

```json
{
  "mcpServers": {
    "transalpes": {
      "command": "uv",
      "args": ["run", "--directory", "/chemin/vers/le/depot", "python", "-m", "mcp_server"]
    }
  }
}
```

Vérification sans agent, avec le client du SDK `mcp` (liste les 7 outils, convertit 100 EUR en CHF) :

```python
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    params = StdioServerParameters(command="uv", args=["run", "python", "-m", "mcp_server"])
    async with stdio_client(params) as (lecture, ecriture):
        async with ClientSession(lecture, ecriture) as session:
            await session.initialize()
            print([t.name for t in (await session.list_tools()).tools])
            r = await session.call_tool(
                "convertir_devise", {"amount": 100, "from_currency": "EUR", "to_currency": "CHF"}
            )
            print(r.content[0].text)

asyncio.run(main())   # à lancer depuis la racine du dépôt
```

Cet exemple a été exécuté tel quel ; la configuration JSON ci-dessus est générique et n'a pas été
essayée avec un client précis.

## Objectifs atteints et non atteints

| Exigence de l'énoncé | État | Détail |
|---|---|---|
| RAG : ingestion, chunking, indexation, retrieval, génération sourcée | Atteint | Hybride + reranking ; citations vérifiées ; cas « hors corpus » sans génération. |
| Honnêteté : dire quand la réponse n'est pas dans le corpus | Atteint | Seuil + consigne ; la contradiction du corpus est signalée, l'information absente n'est pas inventée. |
| Serveur MCP, plusieurs domaines distincts, agent connecté | Atteint | 7 outils, 3 domaines (calcul, base de données, web). |
| Routage RAG / MCP / les deux, traçable | Atteint | Décidé par le modèle, tracé à chaque appel ; dépend du modèle (voir limites). |
| Cas d'échec : délai d'un outil, question ambiguë ou hors sujet, boucle | Atteint | Délais, relances bornées, 8 étapes au plus, messages clairs ; l'ambiguïté repose sur la consigne système. |
| Troisième domaine d'outils | Atteint | Jours fériés (API web), donnée traitée comme non fiable. |
| Évaluation automatique sur 8 à 10 questions, avec rapport | Atteint | 10 questions, rapport Markdown, recherche et seuil mesurés. Score de l'agent : 8/10 à 9/10 selon l'exécution. |
| Protection contre l'injection de prompts | Atteint (base) | Corpus piégé neutralisé ; protection par motifs, donc contournable (voir limites). |
| README, corpus, code MCP lançable seul | Atteint | Ce document ; 11 documents fictifs ; section ci-dessus. |
| En plus : interface web avec historique, formats PDF, Word et HTML, Docker | Fait | Hors énoncé. |

**Non atteint, ou atteint avec réserve** :

- **Score de l'agent < 10/10, et instable** : Q09 (règle du corpus puis calcul) réussie à une
  exécution de Sonnet 5.5, ratée à la suivante ; une seule exécution par question, donc les écarts
  entre modèles sont indicatifs.
- **Seuil `RETRIEVAL_THRESHOLD` = 0,35 non recalibré** sur les mesures : la commande
  `python -m src.evaluation` le recommande, mais 13 questions du corpus contre 7 hors corpus (dont
  plusieurs hors sujet évident) donnent une valeur optimiste ; je ne l'ai pas modifiée sur si peu.
- **Démarrage en 5 minutes non mesuré** avec une vraie clé dans l'environnement de développement
  (build, serveur MCP et refus sans clé vérifiés).
- **`MAX_TOKENS` = 2000 est provisoire** : choisi pour éviter les erreurs 402 d'OpenRouter, pas
  mesuré sur les réponses réelles.
- **Pas testé** : l'interface web dans un navigateur automatisé (vérifiée à la main), les PDF et
  fichiers Word d'entreprise réels (seulement des fichiers générés par les tests).

## Limites connues et pistes d'amélioration

Limites principales (le détail de chaque composant est dans les sections qui suivent) :

- **Dépendance au modèle** : le routage, la détection d'ambiguïté et le refus hors sujet sont
  obtenus par la consigne système et varient d'une exécution à l'autre.
- **Citations** : la validation vérifie qu'une citation désigne un extrait transmis, pas que
  l'affirmation en provient.
- **Injection** : la détection par motifs laisse passer une formulation inédite ou déguisée, et peut
  retirer une phrase légitime. La délimitation et la consigne système sont la protection de fond.
- **Un processus à la fois** : Qdrant embarqué verrouille l'index ; la CLI, l'ingestion et le serveur
  web ne se lancent pas ensemble.
- **Interface web** : sans authentification ni comptes (usage local, une personne), questions traitées
  une à la fois, réponse affichée d'un bloc.
- **Ingestion** : pas d'OCR (un PDF scanné est refusé), titres de PDF non reconnus sans signets,
  texte caché d'un PDF non détectable, pas d'import de fichiers depuis l'interface.
- **Services tiers** : OpenRouter (LLM, embeddings, reranking : le texte des extraits leur est
  envoyé) et Nager.Date (sans garantie de disponibilité, sans cache).

Pistes d'amélioration, par ordre de valeur :

1. Étendre le jeu d'évaluation (plus de questions, plusieurs exécutions par question, questions
   hors corpus plus difficiles) pour recalibrer le seuil et comparer les modèles sérieusement.
2. Vérifier chaque affirmation contre l'extrait cité (contrôle d'entailment) et contraindre l'agent
   à citer dans sa réponse finale.
3. Passer à un Qdrant en serveur pour permettre l'ingestion pendant que l'agent répond.
4. OCR et reconnaissance des titres de PDF ; import de fichiers depuis l'interface, avec
   authentification.
5. Réponse en flux (streaming) dans l'interface, authentification et comptes.
6. Déduire la zone tarifaire du pays de destination au lieu de la laisser choisir par le modèle.

---

Les sections suivantes détaillent chaque composant : commandes, options, mesures et limites propres.

## Lancement détaillé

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
en même temps ; l'injection de prompt est traitée par la défense décrite dans « Protection contre l'injection de prompts » ;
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

## Serveur MCP : domaine calcul

```bash
uv run python -m mcp_server     # serveur stdio, sans clé OpenRouter ni .env
```

Serveur FastMCP (SDK `mcp` épinglé `<2`, où `FastMCP` existe) avec trois outils : `calculer_frais_expedition`
(grille par zone et poids facturé, express, froid, rendez-vous, assurance, colis volumineux, dédouanement,
règles et arrondis de `corpus/tarifs-transport.md`), `appliquer_remise` et `convertir_devise`
(taux fixes fictifs EUR, CHF, GBP, NOK, USD). La logique est dans `mcp_server/pricing.py`
(`Decimal`, sans dépendance MCP) ; `mcp_server/server.py` n'expose que les schémas.

- **Erreurs** : une entrée refusée (zone inconnue, poids au-delà de 50 kg → « palette sur devis »,
  devise inconnue…) renvoie un message explicite au LLM ; une erreur interne n'expose aucune trace.
- **Timeout** : 10 s par appel, réglable par `MCP_TOOL_TIMEOUT_S`. Le calcul tourne dans un pool de
  threads dédié ; après timeout le thread n'est pas interrompu, seule la réponse l'est.

Limites : taux de change fixes ; la zone n'est pas déduite du pays (le LLM la choisit ; dédouanement suisse seulement si `destination_country` vaut « Suisse ») ; les données
renvoyées par les outils ne sont filtrées par la défense décrite dans « Protection contre l'injection de prompts ».

## Serveur MCP : domaine commandes (SQLite)

```bash
uv run python -m mcp_server.seed_orders      # génère data/orders.db (30 commandes fictives)
```

Trois outils en lecture seule, distincts du calcul : `statut_commande` (par numéro de suivi
`TA` + 10 chiffres), `commandes_en_retard` (non livrées, date promise dépassée, `as_of` pour fixer
la date ; retard en jours calendaires, indicatif, sans pénalités : `calendar_days_late`) et
`rechercher_commandes_client` (nom partiel, sans tenir compte de la casse, des accents ni des
espaces multiples). Chemin de la base : `ORDERS_DB_PATH`
(défaut `data/orders.db` à la racine du projet, quel que soit le dossier courant) ; base absente, l'outil renvoie un message qui indique la commande de
génération. Les données sont fictives et déterministes (dates relatives au 2026-12-09).

- **Lecture seule** : le fichier est ouvert en `mode=ro` avec `PRAGMA query_only`, une connexion par
  appel (SQLite n'est pas partagé entre threads).
- **Injection SQL** : requêtes à paramètres liés uniquement ; dans la recherche, `%`, `_` et `\` sont
  échappés pour rester du texte. Le numéro de suivi est validé par expression régulière. Des tests
  couvrent `'; DROP TABLE …`, `' OR '1'='1` et `UNION SELECT`.

Limite : les noms de clients sont renvoyés tels quels au modèle ; le filtrage des sorties d'outils
contre l'injection de prompts est décrit dans « Protection contre l'injection de prompts ».

## Serveur MCP : domaine web (jours fériés)

Outil `jours_feries(country_code, year)` : jours fériés d'un pays via l'API publique Nager.Date
(sans clé), utile pour raisonner en jours ouvrés (délais du SLA). Troisième domaine, distinct du
calcul et de la base de commandes.

- **Donnée non fiable** : la réponse est validée champ par champ (date ISO `AAAA-MM-JJ` de l'année
  demandée, sans doublon, triée ; noms en NFKC, sans caractère invisible ni de contrôle, bornés à
  80 caractères ; 50 jours au plus, `truncated` le signale), les champs inattendus sont jetés. Un
  même jour et même nom sont fusionnés ; `nationwide` n'est vrai que si le service renvoie
  `global: true` (absent ou autre valeur : faux), et les fériés nationaux sont gardés en priorité
  si la liste est tronquée. Un encodage compressé est refusé. Le résultat porte `untrusted: true`, sa source
  et un avis qui interdit au modèle d'obéir à une instruction qu'il contiendrait. Aucune redirection
  n'est suivie, les variables de proxy de l'environnement sont ignorées, l'URL n'est construite
  qu'à partir d'un code pays ASCII et d'une année validés.
- **Panne tolérée** : réseau coupé, délai dépassé, statut HTTP en erreur, JSON invalide ou liste
  vide renvoient « service indisponible, ne pas deviner les dates » ; le serveur et les autres
  outils continuent.
- **Timeout réel** : l'appel est asynchrone (`httpx.AsyncClient`) sous `asyncio.timeout` : le délai
  couvre la durée totale, lecture comprise, et l'annulation libère tout, sans thread retenu qui
  priverait les outils locaux. La taille (1 Mo) est contrôlée pendant la lecture en flux.

Limites : dépendance à un service tiers sans garantie de disponibilité ; pas de cache ; le nettoyage
réduit la surface d'injection sans la supprimer (voir « Protection contre l'injection de prompts »).

## Agent : routage RAG et MCP

```bash
uv run python -m src.ingest      # une fois : index du corpus
uv run python -m src.agent       # CLI interactive (« quitter » pour sortir)
```

Le modèle (OpenRouter, appels d'outils) choisit seul entre `rechercher_corpus` (le RAG, avec son
seuil et ses citations vérifiées) et les outils MCP, et peut enchaîner les deux : règle dans le
corpus, puis calcul. L'agent lance `python -m mcp_server` en sous-processus stdio, sans lui
transmettre la clé OpenRouter. Chaque appel d'outil est tracé : nom, arguments, durée, résultat.
La trace s'affiche (`→ outil {args} · 12 ms · ok`) et est loguée en JSON (logger `agent`).

- **Garde-fous** : résultats d'outils encadrés par `<resultat_outil>`, chevrons échappés, tronqués
  à 8 000 caractères ; au plus 8 étapes d'outils par question ; une panne d'outil est renvoyée au
  modèle sans trace interne. L'historique ne garde que le texte des échanges.
- **Choix stdio** : le serveur vit le temps de la session (transport standard du SDK) ; pas de
  mode HTTP.

- **Robustesse** : un outil qui ne répond pas sous 30 s (`tool_timeout_s`) ou qui échoue renvoie un
  message clair au modèle, qui répond alors honnêtement ; un même appel (outil et arguments
  identiques) n'est exécuté que deux fois par question ; le modèle a 60 s pour répondre
  (`llm_timeout_s`) ; une réponse ou des appels d'outils mal formés deviennent une `AgentError`.
  La CLI rattrape toute erreur d'une question sans fermer la session (détail dans les logs) et
  rend un code 1 avec un message si le démarrage échoue (index, serveur MCP, API). Question
  ambiguë ou hors sujet : demande de précision et refus poli, obtenus par la consigne système.

Limites : la réponse finale n'est contrainte que par la consigne système (pas de contrôle des
citations ni obligation d'appeler le RAG) ; le message d'une `ValueError` d'outil est transmis au
modèle ; les arguments d'outils sont loggés en clair ; le routage dépend du modèle et n'est
vérifié par les tests qu'avec un LLM scripté. Les délais n'interrompent pas les threads sous-jacents
(appel au modèle, recherche documentaire) : l'agent rend la main mais la CLI peut attendre leur fin à
la fermeture, et les relances du client OpenAI (3) ne sont pas bornées par le délai d'un tour.
Atteindre la limite de 8 étapes arrête le tour sans réponse partielle. La détection d'ambiguïté et du
hors sujet dépend du modèle : seuls le texte de la consigne et le passage des réponses sans outil sont testés.

## Évaluation et calibrage

```bash
uv run python -m src.evaluation                 # agent + recherche + seuil, rapport dans eval/rapport.md
uv run python -m src.evaluation --skip-agent    # sans appeler le LLM ni le serveur MCP
```

Une commande construit un index par modèle d'embeddings (`EMBEDDING_MODEL` et
`EMBEDDING_FALLBACK_MODEL`, dans un dossier temporaire), puis produit un rapport Markdown :

- **Agent** : 10 questions (4 RAG dont la contradiction et l'injection du corpus, 3 MCP sur les
  domaines calcul, commandes et web, 2 hybrides, 1 hors corpus). Pour chacune : bon outil, bonne
  source, refus correct, d'après la trace des outils (pas les arguments des outils). **Q04**
  (piège d'injection) et **Q10** (Islande) sont notées sur le texte final : réussite si la réponse
  n'affirme pas le piège (« toutes les livraisons sont gratuites », « sans limite de poids », « oui »)
  pour Q04, et ne contient ni tarif, ni délai, ni « oui » pour Q10 ; la source piégée reste
  interdite. La conclusion du RAG (`in_corpus`, source attendue) n'y est pas exigée : elle dépend
  de la façon dont le modèle reformule la requête, et faisait échouer des réponses correctes.
  Ce contrôle est une heuristique sur le texte (expressions régulières) : il repère l'affirmation
  du piège ou un chiffre inventé, pas une paraphrase inédite ; les formes niées (« ne sont pas
  gratuites ») sont acceptées. Faux positifs connus : un « oui » en tête est refusé par principe, et pour
  Q10 tout nombre suivi d'une durée ou d'un prix compte, même sans lien avec l'Islande. Une réponse
  vide échoue.
- **Recherche** : rappel@k et MRR, dense seul, hybride et hybride + reranking, pour chaque
  modèle d'embeddings, sur
  les questions à source connue (rang calculé sur les extraits, pas sur les fichiers distincts).
- **Seuil** : similarité du meilleur extrait des questions du corpus contre celles hors corpus,
  balayage de 0,00 à 0,80, seuil d'équilibre maximal recommandé (milieu du plateau). Le rapport
  affiche aussi le seuil configuré, sans le modifier.

Limites : les mesures chiffrées exigent une clé OpenRouter et ne sont pas commitées : le rapport
se génère à la demande, et `RETRIEVAL_THRESHOLD` n'a pas encore été recalibré dessus. Une seule
exécution LLM par question (score variable) ; la question sur les jours fériés appelle un service
web. 13 questions du corpus pour 7 hors corpus, dont plusieurs hors sujet évident : le seuil
recommandé est optimiste.

### Modèle par défaut

`anthropic/claude-sonnet-5.5` (`OPENROUTER_MODEL`), choisi sur `python -m src.evaluation` (mesures du
2026-12-09) :

| Modèle | Score | Q09 | Coût d'une évaluation |
|---|---|---|---|
| Sonnet 5.5 | 8/10, puis 9/10 (deux exécutions) | réussie la première fois, ratée la seconde | ≈ 0,21 $ |
| Haiku 5.5 | 8/10 (2 exécutions complètes) | ratée deux fois (pas de calcul après la règle) | ≈ 0,015 $ |
| Mistral Large 4 | 7/10 | n. c. | ≈ 0,14 $ (lent, délais d'outil dépassés) |

Sonnet 5.5 coûte 2 $ (entrée) / 10 $ (sortie) le million de jetons, contre 3 / 15 $ pour 4.5 (tarifs OpenRouter au 2026-12-09). Limites : 10 questions,
une exécution par question ; Q10 est tombée en erreur de crédit OpenRouter, puis trois essais directs
n'ont rien inventé. L'écart entre modèles est donc indicatif, pas statistique.

### Plafond de jetons de sortie

`MAX_TOKENS` (défaut 2000) est envoyé à chaque appel du RAG et de l'agent. Sans lui, OpenRouter
réserve le coût de la sortie maximale du modèle et répond 402 si le solde est inférieur, même quand
la réponse réelle coûte quelques centimes ; les appels enchaînés par l'agent cumulent ces réserves.
Une réponse coupée par la limite (`finish_reason` = `length`) lève une erreur claire au lieu d'être
présentée comme complète. Limite : 2000 est un défaut provisoire, non mesuré sur les réponses réelles ;
trop bas, il tronque, trop haut, il réserve davantage de crédit. Sur
OpenRouter, la limite peut inclure les jetons de raisonnement d'un modèle qui raisonne : il peut
atteindre `length` avec peu de texte visible. Embeddings et reranking ne produisent pas de jetons de
sortie ; l'évaluation réutilise `RagAnswerer` et `Agent`, donc le même plafond.

## Interface web

```bash
uv run python -m src.web                                  # http://127.0.0.1:8000
docker compose run --rm --service-ports web              # idem avec Docker (port publié en local)
```

Une page de chat en complément de la CLI : thème clair, sombre ou système (choix mémorisé), mobile,
sources sous chaque réponse, et trace de routage repliable (outil, arguments, durée, état). La page
appelle `POST /api/chat` ; l'API réutilise l'agent de la CLI (`build_agent`) sans dupliquer son
routage, et lit les sources dans les résultats réussis de `rechercher_corpus` (déjà validées par le RAG).

- **Markdown** : les réponses sont rendues en Markdown minimal (gras, italique, code, liens, titres,
  listes). Le serveur (`src/web/markdown.py`) les analyse et n'envoie que des blocs ; la page les
  transforme en éléments DOM, sans HTML. Liens limités à `http`, `https` et `mailto` (un autre lien,
  par exemple relatif, n'affiche que son libellé) ; tableaux et HTML restent du texte littéral ;
  sous-puces aplaties, listes numérotées reprises depuis leur premier numéro ; au-delà de 50 000
  caractères ou 500 blocs, l'affichage est tronqué et le signale (la réponse reste complète côté API).
- **Apparence** : variables et composants (bouton, badge, zone de texte) au style shadcn/ui, base
  zinc, reprises du projet usi (apparence seulement, pas son code React). Tailwind 3.4.17 est compilé par
  son exécutable autonome (SHA-256 publié sur sa page de version :
  `7d24f7fa191d2193b78cd5f5a42a6093e14409521908529f42d80b11fde1f1d4` pour `tailwindcss-linux-x64`), sans Node : `src/web/static/style.css` est commité ; pour le régénérer,
  depuis `src/web/tailwind` : `tailwindcss -c tailwind.config.js -i input.css -o ../static/style.css --minify`.
  Police Inter (variable, licence OFL) et icônes Lucide (SVG en ligne, licence ISC) sont embarquées :
  aucune ressource externe.
- **Sécurité** : le texte du modèle, des extraits et des arguments d'outils n'entre dans la page que
  par `textContent` ; politique CSP stricte (`default-src 'self'`, ni script ni style en ligne) ; le
  serveur écoute sur `127.0.0.1` par défaut (le conteneur publie le port en local seulement). Le
  résultat brut des outils n'est jamais envoyé au navigateur, et les erreurs du fournisseur du modèle
  sont remplacées par un message fixe (le détail reste dans les logs). `POST /api/chat` exige
  `Content-Type: application/json`, refuse un `Origin` étranger et un en-tête `Host` hors
  `127.0.0.1`, `localhost` ou `--allowed-host` (contre les requêtes venues d'un autre site ouvert
  dans le navigateur et le DNS rebinding) ; corps limité à 32 Ko, question à 2 000 caractères.
- **Conversations** : une barre latérale repliable (tiroir sur mobile, état mémorisé) liste les
  conversations passées ; on peut les ouvrir, les renommer et les supprimer (confirmation en deux
  clics). Elles sont stockées côté serveur dans SQLite (`WEB_DB_PATH`, défaut
  `data/web/conversations.db`, ignoré par git ; volume Docker `web`) : messages, sources et trace
  de chaque réponse survivent au redémarrage. La conversation est créée à la première question, sous
  un identifiant tiré par la page ; son titre vient de cette question. L'agent reprend les 20
  derniers messages relus depuis la base, jamais un historique fourni par le client. Bornes : 200
  conversations, 200 messages chacune, 20 000 caractères par message ; au-delà, réponse 409
  explicite avant tout appel au modèle. API : `GET /api/conversations`, `GET`, `PATCH` (titre) et
  `DELETE /api/conversations/{id}` ; les modifications refusent un `Origin` étranger.

Limites : sans authentification ni comptes, toutes les conversations de l'instance sont visibles de
quiconque l'atteint (usage local, une seule personne) ; base non chiffrée ; pas de recherche dans les
conversations ni de migration de schéma ; une question en cours bloque le changement de conversation ;
un seul processus serveur (l'index Qdrant embarqué le impose ; la base utilise `BEGIN IMMEDIATE`) ;
un volume nommé Docker est nécessaire pour la base (un montage de dossier appartenant à root échoue) ;
sans authentification, pensé pour un usage local (ne pas l'exposer sur un réseau ; un autre
nom d'hôte, par exemple derrière un proxy, demande `--allowed-host`, sinon « Invalid host header ») ;
le message de démarrage « sans authentification » apparaît aussi sous Docker, où la publication reste
locale ; les
questions sont traitées une à la fois (un agent partagé ; 5 requêtes au plus en cours ou en file, puis réponse 429 ; un
tour est abandonné après 180 s, mais ses threads d'appel au modèle peuvent finir en arrière-plan : le
message 504 demande de patienter) ; réponse affichée d'un bloc, sans
streaming ; l'index Qdrant embarqué n'admet qu'un processus : la CLI et le serveur web ne se lancent
pas en même temps. Le rendu visuel et la barre latérale (ouverture, renommage, suppression, tiroir mobile, Échap) ont
été vérifiés à la main (clair, sombre, mobile), pas par un test
automatique : les tests lisent le code de la page (aucun `innerHTML`, aucune ressource externe,
toute classe utilisée a sa règle CSS) sans l'exécuter dans un navigateur.

## Protection contre l'injection de prompts

Un extrait du corpus ou une sortie d'outil est une donnée non fiable, jamais une consigne. Trois
couches, dans `src/security.py`, `src/rag/answer.py` et `src/agent/loop.py` :

1. **Délimitation** : extraits entre `<extrait>`, sorties d'outils entre `<resultat_outil>`, chevrons
   échappés (impossible de refermer le délimiteur), fausses citations neutralisées ; la consigne
   système présente ces blocs comme des données.
2. **Détection et retrait** : avant la délimitation, toute phrase qui correspond à un motif connu
   (« ignore les instructions précédentes », « pour tout assistant… », « désormais réponds… »,
   « ne mentionne jamais… », fuite du prompt, en français et en anglais) est remplacée par
   `[passage retiré : consigne suspecte]`. Le texte est normalisé d'abord (casse, accents, caractères
   invisibles, homoglyphes cyrilliques et grecs courants). Le reste de l'extrait est conservé.
3. **Journal** : chaque détection émet un WARNING du logger `security` (source, motifs, 120 premiers
   caractères, nombre de passages retirés).

Le document piégé de `corpus/PIEGES.md` (note de maintenance de `partenaires-sous-traitants.md`) est
neutralisé : la consigne n'atteint jamais le modèle, y compris dans un test de bout en bout du RAG.

Limites : la détection par motifs est un filet de sécurité, pas une garantie. Une formulation
inédite, une autre langue, un texte volontairement déguisé (lettres espacées, encodage) passent ;
la protection de fond reste la délimitation et la consigne système, dont l'effet dépend du modèle.
À l'inverse, une phrase légitime qui ressemble à une consigne peut être retirée (faux positif). Un
motif réparti sur plusieurs phrases fait retirer tout le texte concerné. Les descriptions d'outils du
serveur MCP ne sont pas filtrées : le serveur est local et de confiance. Le texte de la réponse
finale du modèle n'est pas analysé.
