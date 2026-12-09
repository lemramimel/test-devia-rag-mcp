"""Ingestion du corpus : `uv run python -m src.ingest`.

Découpe les documents, calcule les embeddings des chunks nouveaux et met l'index à jour.
Relancer la commande est sans effet si le corpus n'a pas changé.
"""

import argparse
import hashlib
import logging
import sys
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from src.config import ConfigError, load_settings
from src.logging_setup import configure_logging, request_context
from src.rag.chunking import Chunk, Skipped, chunk_corpus_detail
from src.rag.embeddings import (
    Embedder,
    EmbeddingError,
    OpenRouterEmbedder,
    make_openrouter_client,
)
from src.rag.store import IndexLockedError, VectorStore

log = logging.getLogger(__name__)


class IngestError(Exception):
    """L'ingestion ne peut pas aboutir ; le message dit pourquoi."""


@dataclass(frozen=True)
class IngestReport:
    files: int
    chunks: int
    added: int
    unchanged: int
    removed: int
    model: str
    rebuilt: bool
    skipped: tuple[Skipped, ...] = ()


def chunk_id(chunk: Chunk, occurrence: int = 0) -> str:
    """Identifiant stable, fondé sur le contenu : fichier, section et texte.

    Le rang du chunk n'y entre pas : insérer un paragraphe en tête d'un fichier ne doit pas
    invalider les chunks suivants. `occurrence` départage deux chunks strictement identiques.
    """
    contenu = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
    cle = "|".join([chunk.file, chunk.section, contenu, str(occurrence)])
    return str(uuid.uuid5(uuid.NAMESPACE_URL, cle))


def _payload(chunk: Chunk) -> dict:
    return {
        "file": chunk.file,
        "section": chunk.section,
        "chunk": chunk.index,
        "text": chunk.text,
    }


def _indexer_par_id(chunks: Sequence[Chunk]) -> dict[str, Chunk]:
    vus: Counter[tuple[str, str, str]] = Counter()
    items: dict[str, Chunk] = {}
    for c in chunks:
        cle = (c.file, c.section, c.text)
        items[chunk_id(c, vus[cle])] = c
        vus[cle] += 1
    return items


def run_ingest(
    corpus_dir: Path | str,
    index_dir: Path | str,
    models: Sequence[str],
    embedder_factory: Callable[[str], Embedder],
    max_chars: int = 1000,
    overlap: int = 150,
    rebuild: bool = False,
) -> IngestReport:
    """Met l'index à jour. `models` : modèle principal puis modèles de repli, par ordre.

    Les embeddings sont tous calculés avant la première écriture : un échec à ce stade laisse
    l'index intact. Pendant l'écriture, une interruption laisse un index partiel que la
    prochaine exécution complète. Un index déjà construit avec l'un des `models` continue de
    l'utiliser ; on ne bascule jamais sur une panne passagère. `rebuild` repart de zéro, ce qui
    permet de revenir au modèle principal.
    """
    try:
        decoupe = chunk_corpus_detail(corpus_dir, max_chars, overlap)
    except (FileNotFoundError, ValueError) as exc:
        raise IngestError(str(exc)) from exc
    chunks = decoupe.chunks
    items = _indexer_par_id(chunks)
    if not items:
        raise IngestError(f"aucun contenu à indexer dans {corpus_dir}")

    try:
        store = VectorStore(index_dir)
    except IndexLockedError as exc:
        raise IngestError(str(exc)) from exc
    with store:
        existants = store.records()
        modele_actuel = None if rebuild else store.model
        candidats = [modele_actuel] if modele_actuel in models else list(models)
        echecs: list[str] = []
        for modele in candidats:
            reconstruire = modele_actuel != modele
            conserves = set() if reconstruire else set(existants)
            nouveaux = [i for i in items if i not in conserves]
            try:
                vecteurs = embedder_factory(modele).embed(
                    [items[i].embedding_text for i in nouveaux]
                )
            except EmbeddingError as exc:
                log.warning("embeddings en échec", extra={"model": modele, "error": str(exc)})
                echecs.append(str(exc))
                continue
            if reconstruire:
                if existants:
                    log.warning(
                        "reconstruction de l'index",
                        extra={"previous": store.model, "model": modele},
                    )
                store.reset(modele, dim=len(vecteurs[0]))
            elif vecteurs and len(vecteurs[0]) != store.dimension:
                raise IngestError(
                    f"{modele} renvoie des vecteurs de dimension {len(vecteurs[0])}, "
                    f"l'index en attend {store.dimension} : relancer avec --rebuild"
                )
            store.upsert(
                (i, vec, _payload(items[i])) for i, vec in zip(nouveaux, vecteurs, strict=True)
            )
            for i in conserves & set(items):  # le rang d'un chunk inchangé a pu bouger
                if existants[i] != _payload(items[i]):
                    store.set_payload(i, _payload(items[i]))
            obsoletes = set(existants) - set(items)
            store.delete(obsoletes)
            return IngestReport(
                files=len({c.file for c in chunks}),
                chunks=len(items),
                added=len(nouveaux),
                unchanged=len(items) - len(nouveaux),
                removed=len(existants) if reconstruire else len(obsoletes),
                model=modele,
                rebuilt=reconstruire and bool(existants),
                skipped=decoupe.skipped,
            )
    raise IngestError("échec des embeddings avec tous les modèles : " + " ; ".join(echecs))


def main(
    argv: Sequence[str] | None = None,
    embedder_factory: Callable[[str], Embedder] | None = None,
    env_file: str | None = ".env",
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.ingest", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--corpus", help="dossier des documents (défaut : CORPUS_DIR)")
    parser.add_argument("--index", help="dossier de l'index (défaut : INDEX_DIR)")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="repart d'un index vide, avec le modèle principal si disponible",
    )
    args = parser.parse_args(argv)

    try:
        settings = load_settings(env_file=env_file)
    except ConfigError as exc:
        print(f"erreur : {exc}", file=sys.stderr)
        return 2
    configure_logging(settings.log_level)

    if embedder_factory is None:
        client = make_openrouter_client(settings.openrouter_api_key.get_secret_value())
        embedder_factory = lambda modele: OpenRouterEmbedder(client, modele)  # noqa: E731
    modeles = list(
        dict.fromkeys(m for m in (settings.embedding_model, settings.embedding_fallback_model) if m)
    )
    index_dir = args.index or settings.index_dir

    with request_context():
        try:
            rapport = run_ingest(
                args.corpus or settings.corpus_dir,
                index_dir,
                modeles,
                embedder_factory,
                settings.chunk_max_chars,
                settings.chunk_overlap,
                rebuild=args.rebuild,
            )
        except IngestError as exc:
            print(f"erreur : {exc}", file=sys.stderr)
            return 1

    if rapport.model != modeles[0]:
        print(
            f"attention : l'index utilise le modèle de repli {rapport.model} ; "
            f"relancer avec --rebuild pour passer à {modeles[0]}"
        )
    print(f"Index à jour avec {rapport.model}" + (" (reconstruit)" if rapport.rebuilt else ""))
    print(
        f"  {rapport.files} documents, {rapport.chunks} chunks : {rapport.added} nouveaux, "
        f"{rapport.unchanged} inchangés, {rapport.removed} supprimés"
    )
    for ignore in rapport.skipped:
        print(f"  ignoré : {ignore.file} ({ignore.reason})")
    if rapport.skipped:
        print(
            "  un fichier ignoré n'a aucun chunk dans l'index (ceux d'une version lisible partent)"
        )
    print(f"  index : {index_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
