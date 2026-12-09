"""Logs JSON structurés, avec un identifiant de requête porté par le contexte."""

import json
import logging
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)

# Attributs standard d'un LogRecord : tout le reste vient de `extra=`.
_STANDARD = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "taskName"}
_MARQUEUR = "_transalpes_json_handler"


def get_request_id() -> str | None:
    return _request_id.get()


@contextmanager
def request_context(request_id: str | None = None) -> Iterator[str]:
    """Associe un identifiant de requête à tous les logs émis dans le bloc."""
    rid = request_id or uuid.uuid4().hex[:12]
    token = _request_id.set(rid)
    try:
        yield rid
    finally:
        _request_id.reset(token)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": get_request_id(),
        }
        for cle, valeur in record.__dict__.items():
            if cle not in _STANDARD:
                data[f"extra_{cle}" if cle in data else cle] = valeur
        if record.stack_info:
            data["stack"] = record.stack_info
        if record.exc_info:
            data["exception"] = self.formatException(record.exc_info)
        return json.dumps(data, ensure_ascii=False, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Envoie les logs JSON sur stderr ; peut être appelée plusieurs fois."""
    root = logging.getLogger()
    for handler in [h for h in root.handlers if getattr(h, _MARQUEUR, False)]:
        root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    setattr(handler, _MARQUEUR, True)
    root.addHandler(handler)
    root.setLevel(level.upper())
