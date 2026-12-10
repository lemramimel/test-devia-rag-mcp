# Serveur MCP : les trois domaines d'outils

Détail des outils exposés par `mcp_server`. Lancement indépendant de l'agent : [README, section 1.2](../README.md#12-lancer-le-serveur-mcp-seul).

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
renvoyées par les outils ne sont filtrées par la défense décrite dans [Protection contre l'injection de prompts](securite.md).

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
contre l'injection de prompts est décrit dans [Protection contre l'injection de prompts](securite.md).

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
réduit la surface d'injection sans la supprimer (voir [Protection contre l'injection de prompts](securite.md)).

## Lancer le serveur et brancher un client

Le serveur n'a besoin ni de l'agent, ni de clé OpenRouter, ni de `.env`.

```bash
uv run python -m mcp_server                  # serveur stdio (processus à laisser ouvert)
uv run python -m mcp_server.seed_orders      # une fois : data/orders.db (30 commandes fictives)
docker compose run --rm -T mcp               # idem avec Docker (base de commandes déjà générée)
```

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
avec un client précis.
