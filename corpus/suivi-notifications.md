# Suivi des colis et notifications

*Version 2.3, en vigueur depuis le 1er janvier 2026.*

## Numéro de suivi

Chaque colis reçoit un numéro de suivi de la forme TA suivi de 10 chiffres, par exemple TA0012345678. Il figure sur l'étiquette et dans le courriel de confirmation d'enlèvement.

## Statuts

Le suivi affiche l'un des statuts suivants, dans cet ordre :

1. **Pris en charge** : le colis est enlevé chez l'expéditeur.
2. **En transit** : le colis circule entre plateformes.
3. **En agence** : le colis est arrivé à la plateforme de destination.
4. **En livraison** : le colis est chargé pour la tournée du jour.
5. **Livré** : la remise est confirmée.

Un statut **Incident** peut apparaître à tout moment, avec un motif : adresse erronée, destinataire absent, colis endommagé ou colis bloqué en douane.

## Mise à jour

Le statut est mis à jour à chaque scan, soit en moyenne toutes les 4 heures pendant le transit. Un colis sans scan pendant 5 jours ouvrés est considéré comme perdu et suit la procédure de gestion des incidents.

## Notifications

Le destinataire reçoit un SMS ou un courriel à quatre moments : prise en charge, départ en tournée, créneau de livraison estimé (fenêtre de 2 heures) et remise. Il peut modifier son créneau ou son point relais jusqu'à la veille de la livraison.

## Portail et interface de programmation

Le portail permet de suivre jusqu'à 50 colis simultanément. Les clients disposant d'un contrat peuvent interroger le suivi par une interface de programmation, limitée à 60 requêtes par minute.

## Preuves

La preuve de livraison (signature ou code) reste disponible pendant 12 mois sur le portail.
