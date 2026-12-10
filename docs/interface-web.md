# Interface web et historique des conversations

Page de chat en complément de la CLI. Lancement : [README, section 1.3](../README.md#13-interface-web-tests-et-évaluation).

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
