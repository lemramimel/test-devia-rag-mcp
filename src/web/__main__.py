"""Lancement : `python -m src.web` sert la page de chat et l'API sur http://127.0.0.1:8000."""

import argparse
import sys
from collections.abc import Callable, Sequence
from typing import Any

import uvicorn

from src.config import ConfigError, load_settings
from src.logging_setup import configure_logging
from src.web.app import AgentFactory, create_app
from src.web.store import StoreError


def main(
    argv: Sequence[str] | None = None,
    env_file: str | None = ".env",
    serve: Callable[..., Any] = uvicorn.run,
    agent_factory: AgentFactory | None = None,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.web", description=__doc__.split("\n")[0])
    parser.add_argument(
        "--host", default="127.0.0.1", help="interface d'écoute (défaut : boucle locale)"
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        help="nom d'hôte supplémentaire accepté dans l'en-tête Host (répétable)",
    )
    args = parser.parse_args(argv)
    try:
        settings = load_settings(env_file=env_file)
    except ConfigError as exc:
        print(f"erreur : {exc}", file=sys.stderr)
        return 2
    configure_logging(settings.log_level)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            f"attention : écoute sur {args.host}, sans authentification ; "
            "ne pas exposer cette page sur un réseau non fiable.",
            file=sys.stderr,
        )
    try:
        app = create_app(settings, agent_factory, extra_hosts=args.allowed_host)
    except StoreError as exc:
        print(f"erreur : {exc}", file=sys.stderr)
        return 1
    serve(app, host=args.host, port=args.port, log_config=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
