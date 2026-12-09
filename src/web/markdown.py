"""Markdown minimal vers une structure de blocs que la page transforme en nœuds DOM.

Le serveur n'envoie jamais de HTML : un bloc ne contient que du texte et des types connus, et les
liens sont limités à http, https et mailto. Gras, italique, code, liens, titres, listes, code en
bloc ; le reste (tableaux, HTML) reste du texte littéral.
"""

import re
from typing import Any

MAX_BLOCS = 500
MAX_LIGNES = 5000
MAX_CARACTERES = 50_000
TRONQUE = "(affichage tronqué : réponse trop longue)"

_FENCE = re.compile(r"^\s*```")
_PUCE = re.compile(r"^\s*[-*+]\s+(.*)$")
_NUMERO = re.compile(r"^\s*(\d{1,3})[.)]\s+(.*)$")
_TITRE = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$")
_SUITE = re.compile(r"^\s{2,}\S")
_LIEN_SUR = re.compile(
    r"(?:https?://|mailto:)[^\s<>\"'\x00-\x1f\x7f\u200b-\u200f\u061c\ufeff\u202a-\u202e\u2066-\u2069]+",
    re.IGNORECASE,
)

# Un seul jeu de jetons, sans imbrication : le code d'abord, puis le gras, le lien, l'italique.
_INLINE = re.compile(
    r"`(?P<code>[^`\n]+)`"
    r"|\*\*(?P<b>[^*\n]+?)\*\*"
    r"|\[(?P<lien>[^\[\]\n]{1,300})\]\((?P<href>(?:[^()\s]|\([^()\s]*\)){1,2000})\)"
    r"|(?<![\w*])\*(?P<i>[^\s*][^*\n]*?)(?<![\s*])\*(?![\w*])"
)


def _inline(texte: str) -> list[dict[str, Any]]:
    noeuds: list[dict[str, Any]] = []
    position = 0
    for m in _INLINE.finditer(texte):
        if m.start() > position:
            noeuds.append({"t": "text", "v": texte[position : m.start()]})
        if m.group("code") is not None:
            noeuds.append({"t": "code", "v": m.group("code")})
        elif m.group("b") is not None:
            noeuds.append({"t": "b", "v": m.group("b")})
        elif m.group("lien") is not None:
            if _LIEN_SUR.fullmatch(m.group("href")):
                noeuds.append({"t": "a", "v": m.group("lien"), "href": m.group("href")})
            else:  # lien dangereux ou relatif : seul le libellé reste
                noeuds.append({"t": "text", "v": m.group("lien")})
        else:
            noeuds.append({"t": "i", "v": m.group("i")})
        position = m.end()
    if position < len(texte):
        noeuds.append({"t": "text", "v": texte[position:]})
    # Fusionne les textes voisins (un libellé de lien dangereux touche le texte autour).
    fusion: list[dict[str, Any]] = []
    for n in noeuds:
        if n["t"] == "text" and fusion and fusion[-1]["t"] == "text":
            fusion[-1]["v"] += n["v"]
        else:
            fusion.append(n)
    return fusion


def parse(texte: str) -> list[dict[str, Any]]:
    tronque = len(texte) > MAX_CARACTERES
    lignes = texte[:MAX_CARACTERES].splitlines()
    if len(lignes) > MAX_LIGNES:
        lignes, tronque = lignes[:MAX_LIGNES], True
    blocs: list[dict[str, Any]] = []
    paragraphe: list[str] = []
    liste: dict[str, Any] | None = None  # items : lignes brutes, analysées une fois à la fermeture
    code: list[str] | None = None

    def fermer_paragraphe() -> None:
        if paragraphe:
            blocs.append({"type": "p", "inline": _inline("\n".join(paragraphe))})
            paragraphe.clear()

    def fermer_liste() -> None:
        nonlocal liste
        if liste is not None:
            bloc: dict[str, Any] = {
                "type": liste["type"],
                "items": [_inline("\n".join(item)) for item in liste["items"]],
            }
            if liste["debut"] != 1:
                bloc["start"] = liste["debut"]
            blocs.append(bloc)
            liste = None

    for ligne in lignes:
        if len(blocs) >= MAX_BLOCS - 1:
            tronque = True
            break
        if code is not None:
            if _FENCE.match(ligne):
                blocs.append({"type": "code", "text": "\n".join(code)})
                code = None
            else:
                code.append(ligne)
            continue
        if _FENCE.match(ligne):
            fermer_paragraphe()
            fermer_liste()
            code = []
            continue
        puce, numero = _PUCE.match(ligne), _NUMERO.match(ligne)
        if puce or numero:
            fermer_paragraphe()
            genre = "ul" if puce else "ol"
            if liste is not None and liste["type"] != genre:
                fermer_liste()
            if liste is None:
                debut = int(numero.group(1)) if numero else 1
                liste = {"type": genre, "items": [], "debut": debut}
            liste["items"].append([puce.group(1) if puce else numero.group(2)])
            continue
        if liste is not None and _SUITE.match(ligne):  # suite d'un élément de liste
            liste["items"][-1].append(ligne.strip())
            continue
        if not ligne.strip():
            fermer_paragraphe()  # la liste reste ouverte : une ligne vide ne la coupe pas
            continue
        fermer_liste()
        if titre := _TITRE.match(ligne):
            fermer_paragraphe()
            blocs.append({"type": "h", "inline": _inline(titre.group(1))})
            continue
        paragraphe.append(ligne)
    if code is not None:
        blocs.append({"type": "code", "text": "\n".join(code)})
    fermer_paragraphe()
    fermer_liste()
    if len(blocs) > MAX_BLOCS - 1:  # les fermetures finales peuvent dépasser la borne d'un coup
        tronque = True
    blocs = blocs[: MAX_BLOCS - 1]
    if tronque:
        blocs.append({"type": "p", "inline": [{"t": "text", "v": TRONQUE}]})
    return blocs
