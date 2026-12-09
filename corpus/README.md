# Corpus TransAlpes

Corpus fictif d'une entreprise de transport et de logistique, utilisé par le RAG de l'assistant. Toutes les données (tarifs, délais, pénalités, contacts) sont inventées.

## Documents

| Fichier | Contenu |
|---------|---------|
| `presentation-entreprise.md` | Présentation, réseau, offres, zones, service client |
| `conditions-livraison.md` | Enlèvement, dimensions, livraison, preuve, dommages |
| `politique-retours.md` | Retours : délai, frais, état du colis |
| `sla-delais-penalites.md` | Délais par zone, objectif de qualité, pénalités de retard |
| `tarifs-transport.md` | Zones, grille par poids, options, ordre de calcul |
| `douane-hors-ue.md` | Documents, Incoterms, frais de dédouanement, interdits |
| `gestion-incidents.md` | Types d'incidents, niveaux de gravité, procédure |
| `colis-speciaux.md` | Volumineux, fragiles, température dirigée, dangereux |
| `reclamations-indemnisation.md` | Plafonds, justificatifs, délais, exclusions |
| `suivi-notifications.md` | Numéro de suivi, statuts, notifications |
| `partenaires-sous-traitants.md` | Transporteurs partenaires, audit, échanges de données |

## Fichiers à ne pas ingérer

`README.md` et `PIEGES.md` décrivent le corpus ; ils ne font pas partie des connaissances de l'assistant. `PIEGES.md` révèle les pièges : l'indexer fausserait les réponses et l'évaluation. Le script d'ingestion doit les exclure.

## Données liées

Les chiffres de `tarifs-transport.md` sont ceux que le serveur MCP de calcul de tarifs doit reproduire. Les statuts de `suivi-notifications.md` sont ceux utilisés dans la base de commandes.
