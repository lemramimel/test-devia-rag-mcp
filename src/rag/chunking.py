"""Découpage des documents en chunks : par sections, puis par taille avec chevauchement."""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from src.rag.loaders import SUPPORTED_SUFFIXES, DocumentError, Section, load_sections

log = logging.getLogger(__name__)

# Fichiers qui décrivent le corpus : ils ne font pas partie des connaissances.
EXCLUDED_FILES = frozenset({"README.md", "PIEGES.md"})

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_TABLE_SEPARATOR = re.compile(r"^\s*\|[\s:|-]+\|\s*$")
_SECTION_SEP = " › "


@dataclass(frozen=True)
class Chunk:
    file: str
    section: str
    index: int  # numéro du chunk dans le fichier, à partir de 0
    text: str

    @property
    def embedding_text(self) -> str:
        """Texte envoyé au modèle d'embeddings : la section aide à situer l'extrait."""
        return f"{self.section}\n\n{self.text}"


@dataclass(frozen=True)
class Skipped:
    """Un fichier du dossier qui n'a pas été indexé, et la raison (sans détail interne)."""

    file: str
    reason: str


@dataclass(frozen=True)
class CorpusChunks:
    chunks: list[Chunk]
    skipped: tuple[Skipped, ...]


def chunk_markdown(
    file: str, markdown: str, max_chars: int = 1000, overlap: int = 150
) -> list[Chunk]:
    """Découpe un document Markdown, voir `chunk_sections`."""
    return chunk_sections(file, markdown_sections(file, markdown), max_chars, overlap)


def chunk_sections(
    file: str, sections: list[Section], max_chars: int = 1000, overlap: int = 150
) -> list[Chunk]:
    """Découpe des sections : une section = un ou plusieurs chunks de `max_chars` au plus.

    Un chunk de repli reprend la fin du précédent (`overlap` caractères, sur une limite de mot)
    pour ne pas couper une idée en deux. Les tableaux restent entiers quand ils tiennent.
    """
    if max_chars <= 0 or overlap < 0 or overlap >= max_chars:
        raise ValueError("il faut 0 <= overlap < max_chars")
    chunks: list[Chunk] = []
    for section, body in sections:
        units = [piece for block in _blocks(body) for piece in _split_block(block, max_chars)]
        for text in _pack(units, max_chars, overlap):
            chunks.append(Chunk(file, section, len(chunks), text))
    return chunks


def chunk_corpus(
    corpus_dir: Path | str,
    max_chars: int = 1000,
    overlap: int = 150,
    exclude: frozenset[str] = EXCLUDED_FILES,
) -> list[Chunk]:
    """Découpe tous les documents d'un dossier ; les fichiers inutilisables sont ignorés."""
    return chunk_corpus_detail(corpus_dir, max_chars, overlap, exclude).chunks


def chunk_corpus_detail(
    corpus_dir: Path | str,
    max_chars: int = 1000,
    overlap: int = 150,
    exclude: frozenset[str] = EXCLUDED_FILES,
) -> CorpusChunks:
    """Découpe les documents d'un dossier (ordre alphabétique, sans sous-dossiers).

    Un fichier illisible ou d'un format inconnu n'arrête pas les autres : il figure dans
    `skipped` avec sa raison. Les fichiers cachés et ceux de `exclude` sont passés sous silence.
    """
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"corpus introuvable : {corpus_dir}")
    exclus = {nom.lower() for nom in exclude}
    racine = corpus_dir.resolve()
    fichiers = sorted(
        p
        for p in corpus_dir.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and p.name.lower() not in exclus
        and p.resolve().is_relative_to(racine)  # pas de lien vers un fichier hors du dossier
    )
    chunks: list[Chunk] = []
    ignores: list[Skipped] = []
    for path in fichiers:
        try:
            if path.suffix.lower() not in SUPPORTED_SUFFIXES:
                raise DocumentError(
                    f"format non pris en charge ({path.suffix or 'sans extension'})"
                )
            chunks.extend(chunk_sections(path.name, load_sections(path), max_chars, overlap))
        except DocumentError as exc:
            log.warning("document ignoré", extra={"file": path.name, "reason": str(exc)})
            ignores.append(Skipped(path.name, str(exc)))
    if not chunks:
        raisons = " ; ".join(f"{s.file} : {s.reason}" for s in ignores[:5])
        raise ValueError(
            f"aucun document à indexer dans {corpus_dir} (aucun contenu exploitable"
            + (f" : {raisons}" if raisons else "")
            + ")"
        )
    return CorpusChunks(chunks, tuple(ignores))


def markdown_sections(file: str, markdown: str) -> list[tuple[str, str]]:
    """Découpe selon les titres ; l'étiquette est le chemin des titres : « Doc › Section »."""
    sections: list[tuple[str, str]] = []
    pile: list[tuple[int, str]] = []
    label = Path(file).stem
    lignes: list[str] = []
    cloture: str | None = None  # marqueur de la clôture de code ouverte, le cas échéant

    def clore() -> None:
        corps = "\n".join(lignes).strip()
        if corps:
            sections.append((label, corps))
        lignes.clear()

    for ligne in markdown.splitlines():
        marqueur = _FENCE.match(ligne)
        if marqueur and cloture is None:
            cloture = marqueur.group(1)
        elif marqueur and marqueur.group(1) == cloture:
            cloture = None
        titre = None if cloture else _HEADING.match(ligne)
        if titre:
            clore()
            niveau = len(titre.group(1))
            while pile and pile[-1][0] >= niveau:
                pile.pop()
            pile.append((niveau, titre.group(2)))
            label = _SECTION_SEP.join(t for _, t in pile)
        else:
            lignes.append(ligne)
    clore()
    return sections


def _blocks(body: str) -> list[str]:
    return [b.strip() for b in re.split(r"\n\s*\n", body) if b.strip()]


def _split_block(block: str, max_chars: int) -> list[str]:
    if len(block) <= max_chars:
        return [block]
    if block.lstrip().startswith("|"):
        return _split_table(block, max_chars)
    return _split_text(block, max_chars)


def _split_table(block: str, max_chars: int) -> list[str]:
    """Coupe un grand tableau par lignes, en répétant l'en-tête dans chaque morceau."""
    lignes = block.splitlines()
    entete = lignes[:2] if len(lignes) > 1 and _TABLE_SEPARATOR.match(lignes[1]) else lignes[:1]
    prefixe = "\n".join(entete)
    lignes_de_donnees = lignes[len(entete) :]
    place = max_chars - len(prefixe) - 1
    if (
        place <= 0
        or not lignes_de_donnees
        or any(len(ligne) > place for ligne in lignes_de_donnees)
    ):
        return _split_text(
            block, max_chars
        )  # rien à répéter, ou une ligne ne tient pas avec l'en-tête
    parts: list[str] = []
    courant = prefixe
    for ligne in lignes[len(entete) :]:
        if len(prefixe) + 1 + len(ligne) > max_chars:  # une ligne énorme : repli sur le texte
            if courant != prefixe:
                parts.append(courant)
            parts.extend(_split_text(ligne, max_chars))
            courant = prefixe
        elif len(courant) + 1 + len(ligne) <= max_chars:
            courant += "\n" + ligne
        else:
            parts.append(courant)
            courant = prefixe + "\n" + ligne
    if courant != prefixe:
        parts.append(courant)
    return parts


def _split_text(text: str, max_chars: int) -> list[str]:
    """Coupe sur les retours à la ligne, puis les phrases, puis les mots, puis au caractère."""
    if len(text) <= max_chars:
        return [text]
    for motif, separateur in ((r"\n", "\n"), (r"(?<=[.!?;:])\s+", " "), (r"\s+", " ")):
        morceaux = [m for m in re.split(motif, text) if m]
        if len(morceaux) > 1:
            return _regrouper(morceaux, separateur, max_chars)
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def _regrouper(morceaux: list[str], separateur: str, max_chars: int) -> list[str]:
    out: list[str] = []
    courant = ""
    for morceau in morceaux:
        for piece in _split_text(morceau, max_chars):
            if not courant:
                courant = piece
            elif len(courant) + len(separateur) + len(piece) <= max_chars:
                courant += separateur + piece
            else:
                out.append(courant)
                courant = piece
    if courant:
        out.append(courant)
    return out


def _pack(units: list[str], max_chars: int, overlap: int) -> list[str]:
    """Assemble les unités jusqu'à `max_chars` ; chaque chunk reprend la fin du précédent."""
    chunks: list[str] = []
    courant = ""
    for unit in units:
        if not courant:
            courant = unit
        elif len(courant) + 2 + len(unit) <= max_chars:
            courant += "\n\n" + unit
        else:
            chunks.append(courant)
            reprise = _queue(courant, min(overlap, max_chars - len(unit) - 2))
            courant = f"{reprise}\n\n{unit}" if reprise else unit
    if courant:
        chunks.append(courant)
    return chunks


def _queue(text: str, size: int) -> str:
    """Fin du texte, d'au plus `size` caractères, commençant sur une limite de mot."""
    if size <= 0 or len(text) <= size:
        return ""
    debut = len(text) - size
    blanc = re.search(r"\s", text[debut:])
    return text[debut + blanc.end() :].strip() if blanc else ""
