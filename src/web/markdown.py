"""Markdown minimal vers une structure de blocs que la page transforme en nœuds DOM.

Le serveur n'envoie jamais de HTML : un bloc ne contient que du texte et des types connus, et les
liens sont limités à http, https et mailto. Gras, italique, code, liens, titres, listes, code en
bloc ; le reste (tableaux, HTML) reste du texte littéral.
"""

import re
from typing import Any

MAX_BLOCS = 500
MAX_LIGNES = 5000

_FENCE = re.compile(r"^\s*```")
_PUCE = re.compile(r"^\s*[-*+]\s+(.*)$")
_NUMERO = re.compile(r"^\s*\d{1,3}[.)]\s+(.*)$")
_TITRE = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$")
_SUITE = re.compile(r"^\s{2,}\S")
_LIEN_SUR = re.compile(r"^(?:https?://|mailto:)[^\s<>\"']+$", re.IGNORECASE)

# Un seul jeu de jetons, sans imbrication : le code d'abord, puis le gras, le lien, l'italique.
_INLINE = re.compile(
    r"`(?P<code>[^`\n]+)`"
    r"|\*\*(?P<b>[^*\n]+?)\*\*"
    r"|\[(?P<lien>[^\]\n]{1,300})\]\((?P<href>(?:[^()\s]|\([^()\s]*\)){1,2000})\)"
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
            if _LIEN_SUR.match(m.group("href")):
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
    blocs: list[dict[str, Any]] = []
    paragraphe: list[str] = []
    liste: dict[str, Any] | None = None
    code: list[str] | None = None

    def fermer_paragraphe() -> None:
        if paragraphe:
            blocs.append({"type": "p", "inline": _inline("\n".join(paragraphe))})
            paragraphe.clear()

    for ligne in texte.splitlines()[:MAX_LIGNES]:
        if len(blocs) >= MAX_BLOCS:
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
            liste = None
            code = []
            continue
        puce, numero = _PUCE.match(ligne), _NUMERO.match(ligne)
        if puce or numero:
            fermer_paragraphe()
            genre = "ul" if puce else "ol"
            if liste is None or liste["type"] != genre:
                liste = {"type": genre, "items": []}
                blocs.append(liste)
            liste["items"].append(_inline((puce or numero).group(1)))
            continue
        if liste is not None and _SUITE.match(ligne):  # suite d'un élément de liste
            liste["items"][-1] = _inline(
                _texte_brut(liste["items"][-1]) + " " + ligne.strip()
            )
            continue
        if not ligne.strip():
            fermer_paragraphe()
            liste = None
            continue
        liste = None
        if titre := _TITRE.match(ligne):
            fermer_paragraphe()
            blocs.append({"type": "h", "inline": _inline(titre.group(1))})
            continue
        paragraphe.append(ligne)
    if code is not None:
        blocs.append({"type": "code", "text": "\n".join(code)})
    fermer_paragraphe()
    return blocs[:MAX_BLOCS]


def _texte_brut(inline: list[dict[str, Any]]) -> str:
    """Retransforme un élément en Markdown pour y ajouter sa ligne de suite."""
    morceaux = []
    for n in inline:
        if n["t"] == "b":
            morceaux.append(f"**{n['v']}**")
        elif n["t"] == "i":
            morceaux.append(f"*{n['v']}*")
        elif n["t"] == "code":
            morceaux.append(f"`{n['v']}`")
        elif n["t"] == "a":
            morceaux.append(f"[{n['v']}]({n['href']})")
        else:
            morceaux.append(n["v"])
    return "".join(morceaux)
