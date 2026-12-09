"""Lecture des documents du corpus : chaque format devient une liste de sections.

Une section est un couple `(étiquette, texte)`, l'étiquette étant le chemin des titres
(« Document › Partie ») qui sert de citation. Le chunking ne connaît ensuite que ces sections.

Formats : Markdown, texte brut, HTML, Word (.docx) et PDF avec couche texte. Le contenu qu'un
lecteur humain ne voit pas (scripts, styles, commentaires, texte masqué) n'est jamais extrait :
il n'a pas à atteindre le modèle. L'OCR des PDF scannés est hors périmètre.
"""

from __future__ import annotations

import codecs
import io
import re
import zipfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

from pypdf import PdfReader

SUPPORTED_SUFFIXES = frozenset({".md", ".txt", ".html", ".htm", ".docx", ".pdf"})

# Bornes : un document hors normes est refusé avec un message, jamais lu jusqu'au bout.
MAX_OCTETS_FICHIER = 20 * 1024 * 1024
MAX_OCTETS_DECOMPRESSES = 20 * 1024 * 1024  # par partie d'une archive .docx
MAX_PAGES = 300
MAX_PROFONDEUR_HTML = 512  # la limite des navigateurs

Section = tuple[str, str]
_SEP = " › "


class DocumentError(Exception):
    """Le document ne peut pas être lu ; le message, sans détail interne, dit pourquoi."""


def load_sections(path: Path | str) -> list[Section]:
    """Lit un document et le découpe en sections. Lève `DocumentError` s'il est inutilisable."""
    path = Path(path)
    suffixe = path.suffix.lower()
    if suffixe not in SUPPORTED_SUFFIXES:
        raise DocumentError(f"format non pris en charge ({suffixe or 'sans extension'})")
    try:
        taille = path.stat().st_size
        if taille > MAX_OCTETS_FICHIER:
            raise DocumentError(
                f"fichier trop volumineux ({taille / 2**20:.0f} Mo, "
                f"maximum {MAX_OCTETS_FICHIER // 2**20} Mo)"
            )
        donnees = path.read_bytes()
    except OSError as exc:
        raise DocumentError("fichier illisible") from exc
    lecteur = {
        ".md": _markdown,
        ".txt": _texte,
        ".html": _html,
        ".htm": _html,
        ".docx": _docx,
        ".pdf": _pdf,
    }[suffixe]
    nettoyer = str.strip if suffixe == ".md" else _nettoyer  # le Markdown reste tel quel
    try:
        brutes = lecteur(path.stem, donnees)
    except DocumentError:
        raise
    except Exception as exc:  # RecursionError, MemoryError… : un fichier ne doit rien arrêter
        raise DocumentError("document illisible") from exc
    sections = [(etiquette, corps) for etiquette, texte in brutes if (corps := nettoyer(texte))]
    if not sections:
        raise DocumentError("document vide")
    return sections


# --- Outils communs ---------------------------------------------------------------------------

# Contrôles, puis caractères sans largeur ou de direction (invisibles, ils servent à tromper).
_CONTROLES = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200e\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]"
)
_BLANCS_FINAUX = re.compile(r"[ \t]+$", re.MULTILINE)
_SAUTS = re.compile(r"\n{3,}")


def _nettoyer(texte: str) -> str:
    texte = _CONTROLES.sub("", texte.replace("\r\n", "\n").replace("\r", "\n"))
    return _SAUTS.sub("\n\n", _BLANCS_FINAUX.sub("", texte)).strip()


def _decoder(donnees: bytes) -> str:
    """UTF-8 (avec ou sans BOM), à défaut Windows-1252 : l'encodage des fichiers français."""
    for bom, codec in (
        (codecs.BOM_UTF32_LE, "utf-32"),
        (codecs.BOM_UTF32_BE, "utf-32"),
        (codecs.BOM_UTF16_LE, "utf-16"),
        (codecs.BOM_UTF16_BE, "utf-16"),
    ):
        if donnees.startswith(bom):
            return donnees.decode(codec, errors="replace")
    try:
        return donnees.decode("utf-8-sig")
    except UnicodeDecodeError:
        return donnees.decode("cp1252", errors="replace")


class _Sections:
    """Accumule titres et paragraphes ; l'étiquette est la pile des titres, comme en Markdown."""

    def __init__(self, racine: str) -> None:
        self._pile: list[tuple[int, str]] = []
        self._etiquette = racine
        self._paragraphes: list[str] = []
        self.sections: list[Section] = []

    def titre(self, niveau: int, texte: str) -> None:
        texte = texte.strip()
        if not texte:
            return
        self.clore()
        while self._pile and self._pile[-1][0] >= niveau:
            self._pile.pop()
        self._pile.append((niveau, texte))
        self._etiquette = _SEP.join(t for _, t in self._pile)

    def paragraphe(self, texte: str) -> None:
        if texte.strip():
            self._paragraphes.append(texte.strip())

    def clore(self) -> None:
        if self._paragraphes:
            self.sections.append((self._etiquette, "\n\n".join(self._paragraphes)))
        self._paragraphes = []

    def resultat(self) -> list[Section]:
        self.clore()
        return self.sections


def _ligne_de_tableau(cellules: list[str]) -> str:
    return "| " + " | ".join(c.strip() for c in cellules) + " |"


# --- Markdown et texte brut -------------------------------------------------------------------


def _markdown(nom: str, donnees: bytes) -> list[Section]:
    from src.rag.chunking import markdown_sections  # import tardif : chunking importe ce module

    return markdown_sections(nom, _decoder(donnees))


def _texte(nom: str, donnees: bytes) -> list[Section]:
    """Texte brut : aucune convention de titre, donc une seule section (les « # » restent)."""
    return [(nom, _decoder(donnees))]


# --- HTML -------------------------------------------------------------------------------------

_VIDES = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}
)
_IGNORES = frozenset(
    {
        "head",
        "title",
        "script",
        "style",
        "noscript",
        "template",
        "svg",
        "iframe",
        "object",
        "dialog",
    }
)
_BLOCS = frozenset(
    {"p", "div", "section", "article", "main", "aside", "header", "footer", "nav", "ul", "ol",
     "dl", "dt", "dd", "blockquote", "pre", "figure", "figcaption", "address", "form", "body"}
)  # fmt: skip
_TITRES = {f"h{i}": i for i in range(1, 7)}
_CACHE = re.compile(
    r"display\s*:\s*none|visibility\s*:\s*hidden"
    r"|font-size\s*:\s*0(?:px|pt|em|rem|%)?\s*(?:;|!|$)"
    r"|opacity\s*:\s*0(?:\.0+)?\s*(?:;|!|$)"
    r"|(?:left|top|text-indent|margin-left)\s*:\s*-\d{3,}"
    r"|height\s*:\s*0(?:px)?\s*;[^\"]*overflow\s*:\s*hidden",
    re.IGNORECASE,
)
_FERME_P = _BLOCS | frozenset({"table", "li", "ul", "ol", *(f"h{i}" for i in range(1, 7))})
_BLANCS = re.compile(r"\s+")


class _AnalyseurHtml(HTMLParser):
    def __init__(self, racine: str) -> None:
        super().__init__(convert_charrefs=True)
        self.sections = _Sections(racine)
        self._pile: list[tuple[str, bool]] = []  # (balise, contenu masqué)
        self._ouvertes: Counter[str] = Counter()
        self._masque = 0
        self._tampon: list[str] = []
        self._titre: int | None = None
        self._puce = False
        self._cellules: list[str] | None = None
        self._cellule: list[str] | None = None
        self._rangees: list[str] = []

    # Le texte courant : celui d'une cellule de tableau s'il y en a une ouverte.
    def _ecrire(self, texte: str) -> None:
        (self._cellule if self._cellule is not None else self._tampon).append(texte)

    def _vider(self) -> None:
        texte = _BLANCS.sub(" ", "".join(self._tampon)).strip()
        self._tampon = []
        if not texte:
            return
        if self._titre:
            self.sections.titre(self._titre, texte)
        else:
            self.sections.paragraphe(("- " if self._puce else "") + texte)

    def _fin_de_tableau(self) -> None:
        if self._rangees:
            self.sections.paragraphe("\n".join(self._rangees))
        self._rangees = []

    def handle_starttag(self, tag, attrs):
        if tag in _VIDES:
            if tag == "br" and not self._masque:
                self._ecrire(" ")
            return
        attributs = {k: (v or "") for k, v in attrs}
        if tag != "title" and self._ouvertes["head"] and tag not in _IGNORES | {"html", "meta"}:
            self._fermer_jusqu("head")  # <head> jamais fermé : le corps commence ici
        if tag in _FERME_P and self._ouvertes["p"]:
            self._fermer_jusqu("p")  # un bloc ferme implicitement le paragraphe ouvert
        if tag == "li" and self._li_ouvert_directement():
            self._fermer_jusqu("li")
        cache = (
            (tag in _IGNORES and not (tag == "dialog" and "open" in attributs))
            or "hidden" in attributs
            or attributs.get("aria-hidden", "").lower() == "true"
            or bool(_CACHE.search(attributs.get("style", "")))
        )
        if len(self._pile) >= MAX_PROFONDEUR_HTML:
            raise DocumentError("HTML trop profondément imbriqué")
        self._pile.append((tag, cache))
        self._ouvertes[tag] += 1
        if cache:
            self._masque += 1
        if self._masque:
            return
        if tag in _TITRES:
            self._vider()
            self._titre = _TITRES[tag]
        elif tag == "li":
            self._vider()
            self._titre = None  # un titre jamais fermé ne contamine pas la suite
            self._puce = True
        elif tag == "table":
            self._vider()
            self._titre = None
        elif tag == "tr":
            self._cellules = []
        elif tag in ("td", "th") and self._cellules is not None:
            self._cellule = []
        elif tag in _BLOCS:
            self._vider()
            self._titre = None

    def _li_ouvert_directement(self) -> bool:
        """Vrai si l'élément de liste le plus proche est un <li> (et non une sous-liste)."""
        for tag, _ in reversed(self._pile):
            if tag == "li":
                return True
            if tag in ("ul", "ol"):
                return False
        return False

    def _fermer_jusqu(self, tag: str) -> None:
        """Ferme `tag` et tout ce qu'il contient encore d'ouvert (balises mal imbriquées)."""
        while self._pile:
            ouverte, cache = self._pile.pop()
            self._ouvertes[ouverte] -= 1
            if cache:
                self._masque -= 1
            if not self._masque:
                self._fermer(ouverte)
            if ouverte == tag:
                break

    def handle_endtag(self, tag):
        if tag in _VIDES or not self._ouvertes[tag]:
            return
        self._fermer_jusqu(tag)

    def _fermer(self, tag: str) -> None:
        if tag in _TITRES:
            self._vider()
            self._titre = None
        elif tag in ("td", "th") and self._cellule is not None:
            if self._cellules is not None:
                self._cellules.append(_BLANCS.sub(" ", "".join(self._cellule)).strip())
            self._cellule = None
        elif tag == "tr" and self._cellules is not None:
            if any(self._cellules):
                self._rangees.append(_ligne_de_tableau(self._cellules))
            self._cellules = None
        elif tag == "table":
            self._fin_de_tableau()
        elif tag == "li":
            self._vider()
            self._puce = False
        elif tag in _BLOCS:
            self._vider()

    def handle_data(self, data):
        if not self._masque:
            self._ecrire(data)

    # Les commentaires (handle_comment) et déclarations ne sont volontairement pas extraits.

    def fin(self) -> list[Section]:
        self._vider()
        self._fin_de_tableau()
        return self.sections.resultat()


def _html(nom: str, donnees: bytes) -> list[Section]:
    analyseur = _AnalyseurHtml(nom)
    try:
        analyseur.feed(_decoder(donnees))
        analyseur.close()
    except DocumentError:
        raise
    except Exception as exc:  # HTMLParser tolère presque tout ; ceci reste un filet de sécurité
        raise DocumentError("HTML illisible") from exc
    return analyseur.fin()


# --- Word (.docx) -----------------------------------------------------------------------------

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_TITRE_WORD = re.compile(r"^(?:heading|titre)\s*([1-9])$", re.IGNORECASE)


def _membre(archive: zipfile.ZipFile, nom: str) -> bytes:
    """Lit une partie de l'archive sans se fier à la taille annoncée (archive piégée)."""
    info = archive.getinfo(nom)
    if info.file_size > MAX_OCTETS_DECOMPRESSES:
        raise DocumentError("document Word trop volumineux une fois décompressé")
    with archive.open(info) as flux:
        contenu = flux.read(MAX_OCTETS_DECOMPRESSES + 1)
    if len(contenu) > MAX_OCTETS_DECOMPRESSES:
        raise DocumentError("document Word trop volumineux une fois décompressé")
    return contenu


def _xml(contenu: bytes) -> ElementTree.Element:
    # Word n'écrit jamais de DOCTYPE : en trouver un, c'est une tentative d'expansion d'entités.
    # Un XML en UTF-16/32 cacherait ces mots à une recherche d'octets : Word écrit de l'UTF-8.
    majuscules = contenu.upper()
    if (
        contenu.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE, codecs.BOM_UTF32_LE))
        or b"\x00" in contenu[:4096]
        or b"<!DOCTYPE" in majuscules
        or b"<!ENTITY" in majuscules
    ):
        raise DocumentError("document Word illisible")
    return ElementTree.fromstring(contenu)


def _styles(archive: zipfile.ZipFile) -> tuple[dict[str, str], set[str]]:
    """Styles : identifiant → nom (pour reconnaître « Titre 1 »), et identifiants masqués."""
    try:
        racine = _xml(_membre(archive, "word/styles.xml"))
    except (KeyError, ElementTree.ParseError, DocumentError):
        return {}, set()
    noms: dict[str, str] = {}
    caches: set[str] = set()
    for style in racine.iter(f"{_W}style"):
        identifiant = style.get(f"{_W}styleId", "")
        nom = style.find(f"{_W}name")
        if nom is not None:
            noms[identifiant] = nom.get(f"{_W}val", "")
        if _propriete_masquante(style.find(f"{_W}rPr")):
            caches.add(identifiant)
    return noms, caches


def _niveau_word(paragraphe: ElementTree.Element, noms: dict[str, str]) -> int | None:
    ppr = paragraphe.find(f"{_W}pPr")
    if ppr is None:
        return None
    style = ppr.find(f"{_W}pStyle")
    if style is not None:
        identifiant = style.get(f"{_W}val", "")
        for candidat in (noms.get(identifiant, ""), identifiant):
            trouve = _TITRE_WORD.match(candidat.strip())
            if trouve:
                return int(trouve.group(1))
            if candidat.strip().lower() in ("title", "titre"):
                return 1
    plan = ppr.find(f"{_W}outlineLvl")
    if plan is not None and plan.get(f"{_W}val", "").isdigit():
        return min(int(plan.get(f"{_W}val")) + 1, 9)
    return None


def _propriete_masquante(rpr: ElementTree.Element | None) -> bool:
    """Texte masqué (`vanish`, `specVanish`) ou de taille nulle, d'après les propriétés du run."""
    if rpr is None:
        return False
    for nom in ("vanish", "specVanish"):
        balise = rpr.find(f"{_W}{nom}")
        if balise is not None and balise.get(f"{_W}val", "true").lower() not in (
            "0",
            "false",
            "off",
        ):
            return True
    taille = rpr.find(f"{_W}sz")
    return taille is not None and taille.get(f"{_W}val", "") == "0"


def _style_de(element: ElementTree.Element, balise: str) -> str:
    style = element.find(f"{_W}{balise}/{_W}{'pStyle' if balise == 'pPr' else 'rStyle'}")
    return style.get(f"{_W}val", "") if style is not None else ""


def _texte_word(
    paragraphe: ElementTree.Element, caches: frozenset[str] | set[str] = frozenset()
) -> str:
    if _style_de(paragraphe, "pPr") in caches:
        return ""
    morceaux = []
    for run in paragraphe.iter(f"{_W}r"):
        if _propriete_masquante(run.find(f"{_W}rPr")) or _style_de(run, "rPr") in caches:
            continue
        for element in run:
            if element.tag == f"{_W}t":
                morceaux.append(element.text or "")
            elif element.tag in (f"{_W}tab", f"{_W}br"):
                morceaux.append(" ")
    return _BLANCS.sub(" ", "".join(morceaux)).strip()


def _blocs_word(parent: ElementTree.Element):
    for element in parent:
        if element.tag in (f"{_W}p", f"{_W}tbl"):
            yield element
        elif element.tag in (f"{_W}sdt", f"{_W}sdtContent"):  # contrôles de contenu
            yield from _blocs_word(element)


def _docx(nom: str, donnees: bytes) -> list[Section]:
    try:
        with zipfile.ZipFile(io.BytesIO(donnees)) as archive:
            racine = _xml(_membre(archive, "word/document.xml"))
            noms, caches = _styles(archive)
    except DocumentError:
        raise
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError, OSError, RuntimeError) as exc:
        raise DocumentError("document Word illisible ou corrompu") from exc
    corps = racine.find(f"{_W}body")
    if corps is None:
        raise DocumentError("document Word illisible ou corrompu")
    sections = _Sections(nom)
    for bloc in _blocs_word(corps):
        if bloc.tag == f"{_W}tbl":
            rangees = []
            for rangee in bloc.findall(f"{_W}tr"):
                cellules = [
                    " ".join(t for p in c.findall(f"{_W}p") if (t := _texte_word(p, caches)))
                    for c in rangee.findall(f"{_W}tc")
                ]
                if any(cellules):
                    rangees.append(_ligne_de_tableau(cellules))
            sections.paragraphe("\n".join(rangees))
            continue
        texte = _texte_word(bloc, caches)
        niveau = _niveau_word(bloc, noms)
        if niveau:
            sections.titre(niveau, texte)
        else:
            sections.paragraphe(texte)
    return sections.resultat()


# --- PDF --------------------------------------------------------------------------------------


def _signets(lecteur: PdfReader) -> dict[int, list[tuple[int, str]]]:
    """Signets du PDF : numéro de page (depuis 0) → [(profondeur, titre)], dans l'ordre."""
    trouves: dict[int, list[tuple[int, str]]] = {}

    def parcourir(elements, profondeur: int) -> None:
        for element in elements:
            if isinstance(element, list):
                parcourir(element, profondeur + 1)
                continue
            page = lecteur.get_destination_page_number(element)
            titre = _BLANCS.sub(" ", str(getattr(element, "title", "") or "")).strip()
            if page is not None and titre:
                trouves.setdefault(page, []).append((profondeur, titre))

    try:
        parcourir(lecteur.outline, 1)
    except Exception:  # signets mal formés : on retombe sur « Page n »
        return {}
    return trouves


def _pdf(nom: str, donnees: bytes) -> list[Section]:
    try:
        lecteur = PdfReader(io.BytesIO(donnees))
        if lecteur.is_encrypted and not lecteur.decrypt(""):
            raise DocumentError("PDF protégé par un mot de passe")
        nombre = len(lecteur.pages)
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError("PDF illisible ou corrompu") from exc
    if nombre > MAX_PAGES:
        raise DocumentError(f"PDF trop long ({nombre} pages, maximum {MAX_PAGES})")
    signets = _signets(lecteur)
    sections = _Sections(nom)
    sections.titre(1, nom)
    lu = False
    for numero in range(nombre):
        try:
            texte = (lecteur.pages[numero].extract_text() or "").strip()
        except Exception:  # une page illisible ne condamne pas le reste du document
            texte = ""
        if not texte:
            continue
        lu = True
        if signets:
            for profondeur, titre in signets.get(numero, []):
                sections.titre(profondeur + 1, titre)
        else:
            sections.titre(2, f"Page {numero + 1}")
        sections.paragraphe(texte)
    if not lu:
        raise DocumentError("PDF sans texte exploitable (scan ? l'OCR n'est pas pris en charge)")
    return sections.resultat()
