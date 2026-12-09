# Protection contre l'injection de prompts

Défense de base contre les consignes cachées dans un document du corpus ou dans la sortie d'un outil MCP. Rôle dans l'architecture : [README, section 2](../README.md#2-architecture).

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
