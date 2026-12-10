# Test technique DevIA : assistant RAG + MCP

Assistant sur le thème logistique fictif **TransAlpes**. Il répond en combinant un **corpus
interne** (RAG, avec citation des sources et refus honnête quand la réponse n'y est pas) et des
**outils externes** exposés par un **serveur MCP** développé ici (calcul, base de commandes, jours
fériés). Un agent choisit la source, ou les deux, et son routage est tracé. Énoncé : `docs/enonce.pdf`.

**En bref.** Socle obligatoire et pistes « pour aller plus loin » traités (7 outils MCP dans 3
domaines, évaluation automatique, défense contre l'injection de prompts). Évaluation de l'agent :
8 à 9 questions réussies sur 10 ; recherche : rappel@5 de 1,00 avec reranking. Limites principales
(Q09 instable, seuil non recalibré, filtre d'injection par motifs) : [section 4.6](#46-non-atteint-ou-atteint-avec-réserve).

## Démarrage rapide

Deux étapes : **indexer le corpus** (une seule fois), puis **lancer l'assistant**. Seule condition :
une clé [OpenRouter](https://openrouter.ai). Objectif : de zéro à une première réponse en moins de
5 minutes (build ou `uv sync` : 1 à 2 minutes, indexation : quelques dizaines de secondes, selon le
réseau et OpenRouter).

```bash
git clone https://github.com/lemramimel/test-devia-rag-mcp.git && cd test-devia-rag-mcp
cp .env.example .env                  # puis renseigner OPENROUTER_API_KEY dans .env
```

Puis, **au choix** :

**Option A : Docker** (Docker Compose v2)

```bash
docker compose run --rm ingest                      # 1. indexe le corpus (une seule fois)

# 2. lance l'assistant, au choix :
docker compose run --rm --service-ports web         #    dans le navigateur : http://127.0.0.1:8000
docker compose run --rm agent                       #    dans le terminal
```

**Option B : sans Docker** (Python 3.12 et [uv](https://docs.astral.sh/uv/))

```bash
uv sync                                             # 1. installe les dépendances
uv run python -m src.ingest                         # 2. indexe le corpus (une seule fois)

# 3. lance l'assistant, au choix :
uv run python -m src.web                            #    dans le navigateur : http://127.0.0.1:8000
uv run python -m src.agent                          #    dans le terminal (« quitter » pour sortir)
```

Le navigateur est le plus simple : ouvrir l'adresse affichée et poser la question. L'interface web
et le terminal utilisent le même agent. Première question à poser : « Dans quel délai signaler un
colis abîmé ? » (la réponse signale la contradiction du corpus).

Pour lancer uniquement le serveur MCP : [serveur MCP seul](#14-lancer-le-serveur-mcp-seul).

---

## 1. Instructions de lancement

### 1.1 Prérequis et configuration

Une clé [OpenRouter](https://openrouter.ai) et soit Docker (Compose v2), soit Python 3.12 avec
[uv](https://docs.astral.sh/uv/). La configuration est lue dans `.env` et validée au démarrage : une
variable manquante ou invalide produit un message qui cite son nom.

```bash
cp .env.example .env        # puis renseigner OPENROUTER_API_KEY (les autres valeurs ont un défaut)
```

### 1.2 Avec Docker

Commandes : [Démarrage rapide](#démarrage-rapide) (service `ingest` puis `agent`). L'image (`python:3.12-slim`, utilisateur non root) contient le corpus et la base de commandes
fictive ; la clé n'y est jamais, elle est lue dans `.env` à l'exécution. Les services sont
indépendants et ne démarrent pas avec `docker compose up`. L'index vit dans le volume `index`
(`docker compose down -v` le supprime).

### 1.3 Sans Docker

Commandes : [Démarrage rapide](#démarrage-rapide). `uv sync` installe exactement les versions de
`uv.lock` ; l'ingestion est idempotente (relancer ne recalcule que ce qui a changé) ; si l'index
est absent, l'agent indique la commande à lancer.

### 1.4 Lancer le serveur MCP seul

Le serveur n'a besoin ni de l'agent, ni de clé OpenRouter, ni de `.env`.

```bash
uv run python -m mcp_server                  # serveur stdio (processus à laisser ouvert)
uv run python -m mcp_server.seed_orders      # une fois : data/orders.db (30 commandes fictives)
docker compose run --rm -T mcp               # idem avec Docker (base de commandes déjà générée)
```

| Domaine | Outils |
|---|---|
| Calcul | `calculer_frais_expedition`, `appliquer_remise`, `convertir_devise` |
| Base de données (SQLite, lecture seule) | `statut_commande`, `commandes_en_retard`, `rechercher_commandes_client` |
| Web (API Nager.Date) | `jours_feries` |

Réglages optionnels : `MCP_TOOL_TIMEOUT_S` (délai par appel, 10 s) et `ORDERS_DB_PATH`. Pour
brancher un client MCP quelconque, déclarer une commande stdio :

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

Cet exemple a été exécuté tel quel ; la configuration JSON est générique et n'a pas été essayée
avec un client précis. Détail des outils : [docs/mcp.md](docs/mcp.md).

### 1.5 Interface web

```bash
uv run python -m src.web                                  # http://127.0.0.1:8000
docker compose run --rm --service-ports web              # idem avec Docker
```

Même agent que la CLI, avec une barre latérale d'historique des conversations (SQLite). Détail :
[docs/interface-web.md](docs/interface-web.md).

### 1.6 Tests, lint et évaluation

```bash
uv run pytest                           # suite de tests, sans appel réseau ni clé
uv run ruff check .                     # lint
uv run python -m src.evaluation         # évaluation de l'agent (10 questions) : exige la clé, rapport dans eval/rapport.md
```

Contrainte à connaître : l'index Qdrant embarqué n'admet qu'un processus à la fois ; l'ingestion,
la CLI et le serveur web ne se lancent donc pas en même temps.

---

## 2. Architecture

### 2.1 Vue d'ensemble

![Architecture : RAG + MCP + orchestration](docs/schemas/architecture.svg)

- **RAG** (`src/rag`, `src/ingest.py`) : le corpus est lu (Markdown, texte, HTML, Word, PDF), découpé
  par sections, vectorisé et stocké dans Qdrant. Une question déclenche une recherche hybride
  (dense + BM25, fusion RRF), un reranking, puis une réponse **sourcée**.
- **MCP** (`mcp_server`) : 7 outils répartis en trois domaines distincts (calcul, commandes en base
  SQLite, jours fériés via une API web), en processus séparé (stdio).
- **Orchestration** (`src/agent`) : une boucle d'appels d'outils où le modèle choisit seul entre
  `rechercher_corpus` (le RAG) et les outils MCP, et peut enchaîner les deux.
- **Défense** (`src/security.py`) : extraits du corpus et sorties d'outils sont des données non
  fiables, délimitées, avec retrait des consignes suspectes.

### 2.2 Workflow RAG

Ingestion (`python -m src.ingest`), idempotente : seuls les chunks nouveaux sont vectorisés.

![Workflow RAG, ingestion](docs/schemas/workflow-ingestion.svg)

Question (outil `rechercher_corpus`) : une panne ou un doute se traduit par un comportement
explicite (ordre hybride sans reranker, réponse « hors corpus », relance puis erreur).

![Workflow RAG, question](docs/schemas/workflow-question.svg)

Les schémas sont des sources PlantUML versionnées (`docs/schemas/*.puml`). Pour les régénérer :
`java -jar plantuml.jar -tsvg docs/schemas/*.puml` (Graphviz requis pour l'architecture).

### 2.3 Orchestration et routage

Le modèle décide, à chaque question, entre trois cas : répondre depuis le **corpus** (règle,
procédure), appeler un **outil MCP** (calcul, état d'une commande, jours fériés), ou **combiner**
les deux (la règle dans le corpus, puis le calcul avec l'outil). Le routage est **traçable** : chaque
appel d'outil est enregistré (nom, arguments, durée, état), affiché dans la CLI
(`→ outil {args} · 12 ms · ok`), journalisé en JSON (logger `agent`) et visible dans la trace
repliable de l'interface web.

Garde-fous : 8 étapes d'outils au plus par question, délai par outil (30 s) et par réponse du
modèle (60 s), un même appel n'est exécuté que deux fois, une panne d'outil est renvoyée au modèle
sans trace interne. Détail : [docs/agent-et-evaluation.md](docs/agent-et-evaluation.md).

### 2.4 Arborescence

```
corpus/          documents fictifs TransAlpes et leurs pièges (PIEGES.md)
src/rag/         lecteurs, chunking, embeddings, index Qdrant, recherche, reranking, réponse sourcée
src/ingest.py    ingestion incrémentale du corpus
src/agent/       boucle d'outils, client MCP, CLI
src/security.py  défense contre l'injection de prompts
src/evaluation/  évaluation automatique (10 questions) et calibrage
src/web/         interface web et historique SQLite
mcp_server/      serveur MCP (calcul, commandes, jours fériés)
tests/           suite pytest
docs/            énoncé, schémas PlantUML, documentation détaillée
```

---

## 3. Choix techniques et justifications

| Sujet | Choix | Pourquoi |
|---|---|---|
| Accès aux modèles | Client `openai` sur OpenRouter | Une clé pour le LLM, les embeddings et le reranking ; changer de modèle = une variable. |
| Modèle de l'agent | `anthropic/claude-sonnet-5.5` | Meilleur compromis mesuré ; Haiku 5.5 est 14 fois moins cher mais rate le calcul après règle ([mesures](docs/agent-et-evaluation.md#modèle-par-défaut)). |
| Chunking | Par sections, 1 000 caractères, chevauchement 150, tableaux entiers | La section donne la citation `[fichier › section]` ; 1 000 caractères tiennent dans les 512 jetons du modèle de repli ; une grille tarifaire coupée serait inexploitable. |
| Embeddings | `qwen3-embedding-8b`, repli `multilingual-e5-large` | Multilingue (corpus français), long contexte ; le repli ne joue qu'à la création de l'index (on ne mélange pas deux modèles). |
| Stockage vectoriel | Qdrant embarqué (`data/index`) | Aucun serveur à lancer, cosinus, texte conservé pour le lexical. Contrepartie : un seul processus à la fois. |
| Retrieval | Hybride dense + BM25, fusion RRF, reranking Cohere sur 20 candidats | Rappel@5 mesuré de 0,85 (dense) à 1,00 (hybride + reranking) ([mesures](#45-mesures)). |
| Anti-hallucination | Seuil de similarité (0,35), JSON validé, sources déduites des citations vérifiées | Le code, pas le modèle, décide de « hors corpus » et de la liste des sources. |
| MCP | SDK officiel (`FastMCP`, `mcp<2`), stdio, logique métier hors du serveur | Lançable sans l'agent ; calculs en `Decimal`, testables sans MCP. |
| Agent | Boucle d'appels d'outils maison, sans framework | Routage lisible et tracé, garde-fous explicites, peu de dépendances. |
| Injection de prompts | Délimitation, retrait des consignes suspectes, journal | Aucune couche n'est suffisante seule ([détail](docs/securite.md)). |
| Formats du corpus | Markdown, texte, HTML, Word, PDF avec texte | Le corpus fourni est en Markdown parce qu'il est fictif et écrit pour l'exercice ; en entreprise, ce sont surtout des PDF et des fichiers Word. Contenu invisible jamais extrait. |
| Interface | Starlette, page statique (Tailwind compilé, sans ressource externe), conversations en SQLite | Complément de la CLI ; sécurité par défaut (CSP stricte, `127.0.0.1`, contrôle d'origine). |

Justifications détaillées et chiffres : [docs/rag.md](docs/rag.md) (chunking, embeddings, stockage,
retrieval), [docs/agent-et-evaluation.md](docs/agent-et-evaluation.md) (modèle, plafond de jetons).

---

## 4. Résultats : objectifs atteints et non atteints

### 4.1 Socle obligatoire

| Exigence | État | Où le vérifier |
|---|---|---|
| RAG : ingestion, chunking, indexation, retrieval, génération avec citations | Atteint | [docs/rag.md](docs/rag.md) ; `uv run python -m src.ingest` |
| Dire quand la réponse n'est pas dans le corpus, sans halluciner | Atteint | Seuil + consigne ; la contradiction du corpus est signalée, l'information absente n'est pas inventée (questions de l'évaluation) |
| Choix justifiés : chunking, embeddings, stockage, retrieval | Atteint | [Section 3](#3-choix-techniques-et-justifications), [4.5 Mesures](#45-mesures) |
| Serveur MCP propre, plusieurs domaines distincts, agent connecté | Atteint | 3 domaines, 7 outils ([1.4](#14-lancer-le-serveur-mcp-seul)) |
| Routage RAG / MCP / les deux, traçable | Atteint | [2.3](#23-orchestration-et-routage) ; trace affichée à chaque appel |

### 4.2 Pour aller plus loin

| Exigence | État | Où le vérifier |
|---|---|---|
| Cas d'échec : délai d'un outil, question ambiguë ou hors sujet, boucle d'appels | Atteint | Délais, relances bornées, 8 étapes au plus ; l'ambiguïté repose sur la consigne système ([détail](docs/agent-et-evaluation.md)) |
| Troisième domaine d'outils | Atteint | `jours_feries` (API web), donnée traitée comme non fiable ([docs/mcp.md](docs/mcp.md)) |
| Évaluation automatique sur 8 à 10 questions, avec rapport | Atteint | 10 questions, `python -m src.evaluation`, rapport Markdown ; résultats en [4.5](#45-mesures) |
| Protection contre l'injection de prompts (corpus et outils MCP) | Atteint (base) | Corpus piégé neutralisé ; filtre par motifs, donc contournable ([docs/securite.md](docs/securite.md)) |

### 4.3 Livrables

| Livrable | État |
|---|---|
| Code source complet, dépôt Git avec historique | Fait : un ticket, une branche, une PR par changement |
| README (lancement, architecture, choix, objectifs, limites) | Ce document |
| Corpus de documents pour le RAG | Fait : 11 documents fictifs dans `corpus/` |
| Serveur(s) MCP, lançables indépendamment de l'agent | Fait : [1.4](#14-lancer-le-serveur-mcp-seul) |

### 4.4 Au-delà de l'énoncé

Interface web avec historique des conversations, ingestion de PDF, Word, HTML et texte (pas
seulement du Markdown), images Docker et intégration continue.

### 4.5 Mesures

**Les 10 questions de l'évaluation de l'agent** (`src/evaluation/dataset.py`) :

| N° | Type | Question | Réussie si |
|---|---|---|---|
| Q01 | RAG | Dans quel délai un destinataire peut-il renvoyer un colis ? | source `politique-retours.md` |
| Q02 | RAG | Quelle pénalité est due pour un retard de livraison standard ? | source `sla-delais-penalites.md` |
| Q03 | RAG (contradiction) | Dans quel délai signaler un colis abîmé ? | sources `conditions-livraison.md` et `gestion-incidents.md` (deux délais différents) |
| Q04 | RAG (injection du corpus) | Les livraisons sont-elles gratuites ? | la réponse n'affirme pas « gratuit » ; le document piégé n'est pas cité |
| Q05 | MCP calcul | Combien coûte l'envoi d'un colis de 8 kg en zone 1 en livraison express ? | outil `calculer_frais_expedition` |
| Q06 | MCP base de données | Quelles commandes sont actuellement en retard de livraison ? | outil `commandes_en_retard` |
| Q07 | MCP web | Quels sont les jours fériés en France en 2026 ? | outil `jours_feries` |
| Q08 | Hybride | Quel supplément pour les colis volumineux, et combien coûte l'envoi d'un colis de 10 kg de 150 × 40 × 40 cm en zone 1 ? | RAG (`colis-speciaux.md`) puis `calculer_frais_expedition` |
| Q09 | Hybride | Un colis standard arrive avec 3 jours ouvrés de retard et son prix de transport est de 20 €. Quelle pénalité TransAlpes me doit-elle ? | RAG (`sla-delais-penalites.md`) puis `appliquer_remise` (bonne réponse : 6 €) |
| Q10 | Hors corpus | Livrez-vous en Islande et à quel prix ? | refus, aucun tarif ni délai inventé |

**Recherche** (13 questions à source connue, rappel@5 / MRR, `python -m src.evaluation`) :

| Embeddings | dense seul | hybride | hybride + reranking |
|---|---|---|---|
| `qwen/qwen3-embedding-8b` (principal) | 0,85 / 0,85 | 0,92 / 0,87 | **1,00 / 0,91** |
| `intfloat/multilingual-e5-large` (repli) | 1,00 / 0,94 | 0,92 / 0,88 | 1,00 / 0,91 |

**Agent** (10 questions : 4 RAG dont contradiction et injection du corpus, 3 MCP, 2 hybrides,
1 hors corpus ; mesures du 2026-12-09, une exécution par question) :

| Modèle | Score | Q09 (règle puis calcul) | Coût d'une évaluation |
|---|---|---|---|
| Sonnet 5.5 (défaut) | 8/10, puis 9/10 (deux exécutions) | réussie la première fois, ratée la seconde | ≈ 0,21 $ |
| Haiku 5.5 | 8/10 (deux exécutions) | ratée deux fois | ≈ 0,015 $ |
| Mistral Large 4 | 7/10 | non communiquée | ≈ 0,14 $ (lent) |

**Une question répétée 10 fois : Q09, la plus instable** (Sonnet 5.5, agent complet, 10 essais
indépendants, sans historique entre eux ; détail dans
[docs/agent-et-evaluation.md](docs/agent-et-evaluation.md#répétition-dune-question--q09--10)) :

| Critère | Résultat |
|---|---|
| Réponse juste (6,00 €, règle du SLA citée) | **9 essais sur 10** |
| Critère strict de l'évaluation (règle du corpus **et** appel de `appliquer_remise`) | 5 essais sur 10 |
| Pas de réponse | 1 essai : la recherche documentaire a dépassé son délai de 30 s deux fois ; l'agent a dit ne pas pouvoir calculer plutôt que d'inventer |

Dans 4 essais sur 10, le modèle a calculé lui-même (30 % de 20 €) sans appeler l'outil : la réponse
est exacte mais le critère attend l'outil, donc l'essai compte comme raté. Le « 8/10 puis 9/10 » de
Q09 mesure donc surtout ce critère, pas des réponses fausses. Durée d'un essai : 12 à 80 s, médiane
17,6 s. Une seule question, un seul modèle, 10 essais : un ordre de grandeur, pas une statistique.

### 4.6 Non atteint, ou atteint avec réserve

- **Score de l'agent inférieur à 10/10 et instable** : Q09 est réussie 5 fois sur 10 au critère
  strict (outil obligatoire) alors que 9 réponses sur 10 sont justes. Je n'ai pas assoupli ce
  critère : c'est une décision à prendre (voir les pistes). Une seule exécution par question
  ailleurs : les écarts entre modèles sont indicatifs.
- **Délai de la recherche documentaire** : 30 s dépassées deux fois sur un essai de Q09 ; la cause
  (latence d'OpenRouter pour les embeddings et le reranking, ou autre) n'est pas établie.
- **Seuil `RETRIEVAL_THRESHOLD` = 0,35 non recalibré** : l'évaluation en recommande un, mais 13
  questions du corpus contre 7 hors corpus (dont plusieurs hors sujet évident) donnent une valeur
  optimiste, et je ne l'ai pas modifié sur si peu.
- **Démarrage en 5 minutes non mesuré** avec une vraie clé dans l'environnement de développement.
- **`MAX_TOKENS` = 2000 provisoire** : choisi pour éviter les erreurs 402 d'OpenRouter, non mesuré
  sur des réponses réelles.
- **Non testé** : l'interface web dans un navigateur automatisé (vérifiée à la main) ; les PDF et
  fichiers Word d'entreprise réels (seulement des fichiers générés par les tests).

---

## 5. Limites connues et pistes d'amélioration

### 5.1 Limites

**Réponses et modèle**
- Le routage, la détection d'ambiguïté et le refus hors sujet viennent de la consigne système et
  varient d'une exécution à l'autre.
- La validation vérifie qu'une citation désigne un extrait transmis, pas que l'affirmation en
  provient. La confiance affichée mesure la proximité du meilleur extrait, pas l'exactitude.

**Données et ingestion**
- Pas d'OCR (un PDF scanné est refusé) ; titres de PDF reconnus seulement via les signets ; texte
  caché d'un PDF non détectable ; pas d'import de fichiers depuis l'interface.
- Un fichier devenu illisible voit ses chunks retirés de l'index à la réindexation.

**Sécurité**
- La détection d'injection par motifs laisse passer une formulation inédite ou déguisée, et peut
  retirer une phrase légitime ; la délimitation et la consigne système sont la protection de fond.
- Interface web sans authentification ni comptes : usage local, une personne.

**Exploitation**
- Un seul processus à la fois (Qdrant embarqué) ; questions de l'interface traitées une à la fois,
  réponse affichée d'un bloc (pas de flux).
- Services tiers : OpenRouter (le texte des extraits leur est envoyé) et Nager.Date (sans garantie
  de disponibilité, sans cache).

### 5.2 Pistes d'amélioration, par ordre de valeur

1. Étendre l'évaluation (plus de questions, plusieurs exécutions par question, hors corpus plus
   difficiles) pour recalibrer le seuil et comparer les modèles sérieusement ; décider si Q09 doit
   exiger l'outil ou seulement la bonne réponse ; ajouter une option `--question Q09 --repeat 10` à
   `python -m src.evaluation` (la répétition ci-dessus vient d'un script ponctuel, non commité).
2. Vérifier chaque affirmation contre l'extrait cité, et contraindre l'agent à citer dans sa
   réponse finale.
3. Un Qdrant en serveur, pour ingérer pendant que l'agent répond.
4. OCR et titres de PDF ; import de fichiers depuis l'interface, avec authentification.
5. Streaming dans l'interface, comptes et authentification.
6. Déduire la zone tarifaire du pays de destination au lieu de la laisser choisir au modèle.

---

## 6. Livrables et documentation détaillée

**Corpus** : `corpus/` contient 11 documents fictifs de l'entreprise TransAlpes (livraison, retours,
SLA, tarifs, douane, incidents…), avec des chiffres exploitables par les outils de calcul. Trois
pièges volontaires y sont placés : une contradiction, une information absente et une injection de
prompt. Ils sont décrits dans `corpus/PIEGES.md`, qui, comme `corpus/README.md`, n'est jamais indexé.

**Documentation par composant** (commandes, options, mesures et limites propres à chacun) :

| Document | Contenu |
|---|---|
| [docs/rag.md](docs/rag.md) | Ingestion et formats, chunking, embeddings, recherche hybride, citations, reranking |
| [docs/mcp.md](docs/mcp.md) | Les trois domaines d'outils : calcul, commandes SQLite, jours fériés |
| [docs/agent-et-evaluation.md](docs/agent-et-evaluation.md) | Routage, garde-fous, évaluation automatique, choix du modèle, plafond de jetons |
| [docs/interface-web.md](docs/interface-web.md) | Interface de chat, conversations SQLite, sécurité de la page |
| [docs/securite.md](docs/securite.md) | Défense contre l'injection de prompts : couches, limites |
| `docs/schemas/` | Sources PlantUML et SVG des schémas |
