"""Ingestion du corpus : `uv run python -m src.ingest`.

Découpe les documents, calcule les embeddings des chunks nouveaux et met l'index à jour.
Relancer la commande est sans effet si le corpus n'a pas changé.
"""

import argparse
import hashlib
import logging
import sys
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from src.config import ConfigError, load_settings
from src.logging_setup import configure_logging, request_context
from src.rag.chunking import Chunk, chunk_corpus
from src.rag.embeddings import (
    Embedder,
    EmbeddingError,
    OpenRouterEmbedder,
    make_openrouter_client,
)
from src.rag.store import VectorStore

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


def chunk_id(chunk: Chunk) -> str:
    """Identifiant stable : change si le fichier, la section, le rang ou le texte change."""
    contenu = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
    cle = "|".join([chunk.file, chunk.section, str(chunk.index), contenu])
    return str(uuid.uuid5(uuid.NAMESPACE_URL, cle))


def run_ingest(
    corpus_dir: Path | str,
    index_dir: Path | str,
    models: Sequence[str],
    embedder_factory: Callable[[str], Embedder],
    max_chars: int = 1000,
    overlap: int = 150,
) -> IngestReport:
    """Met l'index à jour. `models` : modèle principal puis modèles de repli, par ordre.

    Rien n'est écrit tant que les embeddings ne sont pas tous calculés : un échec laisse
    l'index intact. Un index déjà construit avec l'un des `models` continue de l'utiliser ;
    on ne bascule jamais d'un modèle à l'autre sur une panne passagère.
    """
    try:
        chunks = chunk_corpus(corpus_dir, max_chars, overlap)
    except (FileNotFoundError, ValueError) as exc:
        raise IngestError(str(exc)) from exc
    items = {chunk_id(c): c for c in chunks}

    with VectorStore(index_dir) as store:
        existants = store.ids()
        modele_actuel = store.model
        candidats = [modele_actuel] if modele_actuel in models else list(models)
        echecs: list[str] = []
        for modele in candidats:
            reconstruire = modele_actuel != modele
            conserves = set() if reconstruire else existants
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
                store.reset(modele, dim=len(vecteurs[0]))
            store.upsert(
                (
                    i,
                    vec,
                    {
                        "file": items[i].file,
                        "section": items[i].section,
                        "chunk": items[i].index,
                        "text": items[i].text,
                    },
                )
                for i, vec in zip(nouveaux, vecteurs, strict=True)
            )
            obsoletes = existants - set(items)
            store.delete(obsoletes)
            return IngestReport(
                files=len({c.file for c in chunks}),
                chunks=len(items),
                added=len(nouveaux),
                unchanged=len(items) - len(nouveaux),
                removed=len(existants) if reconstruire else len(obsoletes),
                model=modele,
                rebuilt=reconstruire and modele_actuel is not None,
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
            )
        except IngestError as exc:
            print(f"erreur : {exc}", file=sys.stderr)
            return 1

    if rapport.model != modeles[0]:
        print(f"attention : modèle de repli utilisé ({rapport.model})")
    print(f"Index à jour avec {rapport.model}" + (" (reconstruit)" if rapport.rebuilt else ""))
    print(
        f"  {rapport.files} documents, {rapport.chunks} chunks : {rapport.added} nouveaux, "
        f"{rapport.unchanged} inchangés, {rapport.removed} supprimés"
    )
    print(f"  index : {index_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
