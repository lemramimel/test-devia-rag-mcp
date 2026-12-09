"""Lancement autonome : `python -m mcp_server` (transport stdio, aucune clé requise)."""

import logging
import sys

from mcp_server.server import create_server


def main() -> None:
    # Sur stdio, stdout porte le protocole : les logs vont sur stderr.
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    create_server().run(transport="stdio")


if __name__ == "__main__":
    main()
