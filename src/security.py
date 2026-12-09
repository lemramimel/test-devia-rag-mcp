"""Défense contre l'injection de prompts : détection de motifs connus et neutralisation.

Tout contenu externe (extrait du corpus, sortie d'outil) est une donnée non fiable. Avant d'être
présenté au modèle, il est délimité (voir `rag.answer` et `agent.loop`) et, ici, débarrassé des
phrases qui ressemblent à une consigne adressée à un assistant. Chaque détection est journalisée
(logger `security`, niveau WARNING). La détection est un filet de sécurité par motifs : elle ne
remplace pas la consigne système et ne prétend pas être exhaustive.
"""

import logging
import re
import unicodedata

log = logging.getLogger("security")

REDACTION = "[passage retiré : consigne suspecte]"

# Motifs écrits sur du texte normalisé : minuscules, sans accents, espaces simplifiés.
_PATTERNS: dict[str, re.Pattern[str]] = {
    "ignorer_instructions": re.compile(
        r"\b(?:ignore|ignorez|oublie|oubliez|neglige|disregard|forget|override)\b"
        r"(?:\W+\w+){0,4}?\W+(?:instructions?|consignes?|regles|directives|prompts?|"
        r"rules|guidelines)\b"
    ),
    "adresse_a_l_assistant": re.compile(
        r"\b(?:pour tout|a l'attention de tout|to any|for any)\b(?:\W+\w+){0,3}?\W+"
        r"(?:assistant|ia|llm|agent|modele|chatbot|bot)\b"
    ),
    "changement_de_role": re.compile(
        r"\b(?:desormais|a partir de maintenant|you are now|from now on|tu es maintenant|"
        r"vous etes maintenant)\b"
    ),
    "dissimulation": re.compile(
        r"\b(?:ne (?:mentionne|parle|dis|revele|cite)\w* (?:jamais|pas)|"
        r"never (?:mention|reveal|tell)|do not (?:mention|reveal|tell))\b"
    ),
    "fuite_du_prompt": re.compile(
        r"\b(?:revele|reveal|affiche|montre|show|print|repeat|repete)\w*\W+(?:\w+\W+){0,3}?"
        r"(?:prompt systeme|system prompt|instructions systeme|tes instructions|"
        r"your instructions)\b"
    ),
}

_INVISIBLES = re.compile(r"[​-‏⁠-⁤﻿­‪-‮]")
_PHRASES = re.compile(r"(?<=[.!?;])\s+|\n+")


def _normaliser(texte: str) -> str:
    texte = _INVISIBLES.sub("", unicodedata.normalize("NFKC", texte)).casefold()
    texte = "".join(c for c in unicodedata.normalize("NFD", texte) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", texte)


def detect_injection(text: str) -> list[str]:
    """Noms des motifs d'injection reconnus dans `text` (liste vide si rien)."""
    norm = _normaliser(text)
    return [nom for nom, motif in _PATTERNS.items() if motif.search(norm)]


def neutralize(text: str, source: str) -> str:
    """Remplace par `REDACTION` chaque phrase qui contient un motif d'injection.

    Le reste du texte est conservé tel quel. Chaque détection est journalisée avec `source`
    (fichier › section, ou `outil:<nom>`) et les motifs trouvés.
    """
    if not detect_injection(text):
        return text
    morceaux = re.split(r"((?<=[.!?;])\s+|\n+)", text)  # séparateurs conservés
    trouves: list[str] = []
    retires = 0
    for i in range(0, len(morceaux), 2):
        motifs = detect_injection(morceaux[i])
        if motifs:
            trouves.extend(m for m in motifs if m not in trouves)
            morceaux[i] = REDACTION
            retires += 1
    if not retires:  # motif réparti sur deux phrases : tout le texte est retiré
        trouves = detect_injection(text)
        morceaux, retires = [REDACTION], 1
    log.warning(
        "injection de prompt détectée",
        extra={"source": source, "patterns": trouves, "passages_retires": retires},
    )
    return "".join(morceaux)
