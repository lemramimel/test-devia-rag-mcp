"""Index vectoriel Qdrant en mode embarqué : un dossier local, aucun serveur."""

import json
import os
from collections.abc import Iterable
from pathlib import Path

from qdrant_client import QdrantClient, models

COLLECTION = "transalpes_corpus"
# À incrémenter quand la nature des vecteurs change (préfixes de modèle…) : reconstruction.
INDEX_SCHEMA = 2
_LOT = 64

Item = tuple[str, list[float], dict]


class IndexLockedError(RuntimeError):
    """Le dossier de l'index est déjà ouvert par un autre processus (mode embarqué)."""


class VectorStore:
    """Collection unique ; le modèle d'embeddings utilisé est mémorisé dans `meta.json`.

    Le mode embarqué verrouille le dossier : un seul processus à la fois peut l'ouvrir.
    """

    def __init__(self, index_dir: Path | str, collection: str = COLLECTION):
        self._dir = Path(index_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._collection = collection
        self._meta_path = self._dir / "meta.json"
        try:
            self._client = QdrantClient(path=str(self._dir / "qdrant"))
        except RuntimeError as exc:
            if "already accessed" in str(exc):
                raise IndexLockedError(
                    f"index verrouillé : {self._dir} est ouvert par un autre processus"
                ) from exc
            raise

    def __enter__(self) -> "VectorStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _meta(self) -> dict | None:
        """Métadonnées de l'index, ou None s'il est absent, corrompu ou incohérent."""
        try:
            meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
            if not self._client.collection_exists(self._collection):
                return None
            vecteurs = self._client.get_collection(self._collection).config.params.vectors
            if getattr(vecteurs, "size", None) != meta["dimension"]:
                return None
            if meta.get("schema") != INDEX_SCHEMA:
                return None
            return meta if meta.get("embedding_model") else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    @property
    def model(self) -> str | None:
        meta = self._meta()
        return meta["embedding_model"] if meta else None

    @property
    def dimension(self) -> int | None:
        meta = self._meta()
        return meta["dimension"] if meta else None

    def reset(self, model: str, dim: int) -> None:
        """Repart d'un index vide : les vecteurs de modèles différents sont incomparables.

        Les métadonnées sont écrites en dernier : une interruption laisse un index sans modèle,
        reconstruit entièrement à la prochaine exécution.
        """
        self._meta_path.unlink(missing_ok=True)
        if self._client.collection_exists(self._collection):
            self._client.delete_collection(self._collection)
        self._client.create_collection(
            self._collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        meta = {"embedding_model": model, "dimension": dim, "schema": INDEX_SCHEMA}
        tmp = self._meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(tmp, self._meta_path)

    def upsert(self, items: Iterable[Item]) -> None:
        if self.model is None or not self._client.collection_exists(self._collection):
            raise RuntimeError("index non initialisé : appeler reset() avant upsert()")
        points = [models.PointStruct(id=i, vector=v, payload=p) for i, v, p in items]
        for debut in range(0, len(points), _LOT):
            self._client.upsert(self._collection, points=points[debut : debut + _LOT])

    def delete(self, ids: Iterable[str]) -> None:
        ids = list(ids)
        if ids:
            self._client.delete(self._collection, points_selector=models.PointIdsList(points=ids))

    def count(self) -> int:
        if not self._client.collection_exists(self._collection):
            return 0
        return self._client.count(self._collection, exact=True).count

    def set_payload(self, id: str, payload: dict) -> None:
        self._client.set_payload(self._collection, payload=payload, points=[id])

    def search(self, vector: list[float], limit: int) -> list[tuple[str, float, dict]]:
        """Les `limit` points les plus proches (cosinus), du plus au moins proche."""
        if not self._client.collection_exists(self._collection):
            return []
        reponse = self._client.query_points(
            self._collection, query=vector, limit=limit, with_payload=True
        )
        return [(str(p.id), p.score, p.payload or {}) for p in reponse.points]

    def ids(self) -> set[str]:
        return {str(r.id) for r in self._scroll(with_payload=False)}

    def records(self) -> dict[str, dict]:
        return {str(r.id): r.payload or {} for r in self._scroll(with_payload=True)}

    def payloads(self) -> list[dict]:
        return [r.payload or {} for r in self._scroll(with_payload=True)]

    def _scroll(self, with_payload: bool) -> list[models.Record]:
        if not self._client.collection_exists(self._collection):
            return []
        records: list[models.Record] = []
        offset = None
        while True:
            lot, offset = self._client.scroll(
                self._collection, limit=256, offset=offset, with_payload=with_payload
            )
            records.extend(lot)
            if offset is None:
                return records
