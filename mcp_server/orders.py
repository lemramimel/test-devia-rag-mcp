"""Accès en lecture seule à la base fictive des commandes (SQLite).

Toutes les requêtes sont des constantes à paramètres liés : aucune valeur venue du LLM n'est
jamais concaténée dans le SQL.
"""

import re
import sqlite3
import unicodedata
from datetime import date
from pathlib import Path
from typing import Self

from pydantic import BaseModel

from mcp_server.errors import ToolInputError

STATUTS = ("Pris en charge", "En transit", "En agence", "En livraison", "Livré", "Incident")
LIMITE_MAX = 100
_ECHAPPEMENT = "\\"  # caractère d'échappement de LIKE, passé en paramètre
_SUIVI = re.compile(r"TA[0-9]{10}")


def _replier(texte: str) -> str:
    """Casse, accents et espaces repliés (é = É = e) ; appliqué au motif et à la colonne."""
    nfkd = unicodedata.normalize("NFKD", texte.casefold())
    # Marques combinantes et caractères de format invisibles (U+200B, U+00AD…) sont ignorés.
    sans_marques = "".join(
        c for c in nfkd if unicodedata.category(c) not in ("Mn", "Me", "Cf")
    )
    return " ".join(sans_marques.split())


SCHEMA = """
CREATE TABLE carriers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    zones_served TEXT
);
CREATE TABLE orders (
    tracking_number TEXT PRIMARY KEY,
    customer TEXT NOT NULL,
    carrier_id INTEGER NOT NULL REFERENCES carriers(id),
    zone INTEGER NOT NULL,
    status TEXT NOT NULL,
    promised_date TEXT NOT NULL,
    incident_reason TEXT
);
CREATE INDEX idx_orders_status_date ON orders(status, promised_date);
"""

_COLONNES = (
    "o.tracking_number, o.customer, c.name, o.zone, o.status, o.promised_date, o.incident_reason"
)
_FROM = " FROM orders o JOIN carriers c ON c.id = o.carrier_id"
SQL_STATUT = "SELECT " + _COLONNES + _FROM + " WHERE o.tracking_number = ?"
_RETARD = " WHERE o.status <> 'Livré' AND o.promised_date < ?"
_ORDRE_RETARD = " ORDER BY o.promised_date, o.tracking_number LIMIT ?"
SQL_RETARD = "SELECT " + _COLONNES + _FROM + _RETARD + _ORDRE_RETARD
SQL_RETARD_TOTAL = "SELECT COUNT(*)" + _FROM + _RETARD
_CLIENT = " WHERE fold(o.customer) LIKE ? ESCAPE ?"
_ORDRE_CLIENT = " ORDER BY o.customer, o.tracking_number LIMIT ?"
SQL_CLIENT = "SELECT " + _COLONNES + _FROM + _CLIENT + _ORDRE_CLIENT
SQL_CLIENT_TOTAL = "SELECT COUNT(*)" + _FROM + _CLIENT


class Order(BaseModel):
    tracking_number: str
    customer: str
    carrier: str
    zone: int
    status: str
    promised_date: date
    incident_reason: str | None = None


class LateOrder(Order):
    calendar_days_late: int


class LateOrders(BaseModel):
    as_of: date
    count: int
    orders: list[LateOrder]


class CustomerOrders(BaseModel):
    query: str
    count: int
    orders: list[Order]


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


def parse_date(valeur: str, nom: str) -> date:
    try:
        return date.fromisoformat(valeur.strip())
    except ValueError:
        raise ToolInputError(f"{nom} doit être une date ISO AAAA-MM-JJ.") from None


def _limite(limit: int) -> int:
    if not 1 <= limit <= LIMITE_MAX:
        raise ToolInputError(f"limit doit être compris entre 1 et {LIMITE_MAX}.")
    return limit


def _ligne(r: tuple) -> dict:
    return {
        "tracking_number": r[0], "customer": r[1], "carrier": r[2], "zone": r[3],
        "status": r[4], "promised_date": date.fromisoformat(r[5]), "incident_reason": r[6],
    }


_AUTORISES = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}


def _autoriser(action: int, *_: object) -> int:
    return sqlite3.SQLITE_OK if action in _AUTORISES else sqlite3.SQLITE_DENY


class OrderStore:
    """Connexion en lecture seule : le fichier est ouvert `mode=ro` et `query_only` est actif."""

    def __init__(self, path: str | Path):
        chemin = Path(path)
        if not chemin.is_file():
            raise ToolInputError(
                "Base de commandes introuvable : la générer avec "
                "`python -m mcp_server.seed_orders` (ou fixer ORDERS_DB_PATH)."
            )
        self.connection = sqlite3.connect(f"{chemin.resolve().as_uri()}?mode=ro", uri=True)
        self.connection.execute("PRAGMA query_only = ON")
        # LIKE ne replie la casse que pour l'ASCII : on compare des textes repliés (é = É = e).
        self.connection.create_function(
            "fold", 1, lambda t: _replier(t) if isinstance(t, str) else t, deterministic=True
        )
        # Seuls SELECT, lecture de colonnes et fonctions passent (ni ATTACH ni PRAGMA).
        self.connection.set_authorizer(_autoriser)

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def order_status(self, tracking_number: str) -> Order:
        numero = tracking_number.strip().upper()
        if not _SUIVI.fullmatch(numero):
            raise ToolInputError(
                "Numéro de suivi invalide : attendu TA suivi de 10 chiffres (ex. TA0012345678)."
            )
        ligne = self.connection.execute(SQL_STATUT, (numero,)).fetchone()
        if ligne is None:
            raise ToolInputError(f"Aucune commande avec le numéro de suivi {numero}.")
        return Order(**_ligne(ligne))

    def late_orders(self, as_of: date | None = None, limit: int = 20) -> LateOrders:
        _limite(limit)
        jour = as_of or date.today()
        param = jour.isoformat()
        lignes = self.connection.execute(SQL_RETARD, (param, limit)).fetchall()
        total = self.connection.execute(SQL_RETARD_TOTAL, (param,)).fetchone()[0]
        retards = [
            LateOrder(**_ligne(r), calendar_days_late=(jour - date.fromisoformat(r[5])).days)
            for r in lignes
        ]
        return LateOrders(as_of=jour, count=total, orders=retards)

    def search_by_customer(self, query: str, limit: int = 20) -> CustomerOrders:
        _limite(limit)
        texte = query.strip()
        if any(c == "\x00" or unicodedata.category(c) == "Cs" for c in texte):
            raise ToolInputError("query contient un caractère interdit (NUL ou surrogate).")
        if len(texte) > 100:  # borne brute avant le repli, dont le coût dépend de la taille
            raise ToolInputError("query doit contenir de 2 à 100 caractères.")
        # Repli d'abord, échappement ensuite : le repli (NFKD) peut produire `%`, `_` ou `\`
        # (formes pleine largeur), qui doivent rester des caractères ordinaires.
        plie = _replier(texte)
        echappe = plie.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        # Longueur mesurée sur le motif réellement cherché : un `\` seul compte pour 2, des
        # marques seules ou « e + accent » ne passent pas.
        if not 2 <= len(echappe) <= 100:
            raise ToolInputError(
                "query doit contenir de 2 à 100 caractères après normalisation "
                "(accents, casse et caractères invisibles retirés)."
            )
        motif = f"%{echappe}%"
        lignes = self.connection.execute(SQL_CLIENT, (motif, _ECHAPPEMENT, limit)).fetchall()
        total = self.connection.execute(SQL_CLIENT_TOTAL, (motif, _ECHAPPEMENT)).fetchone()[0]
        return CustomerOrders(
            query=texte, count=total, orders=[Order(**_ligne(r)) for r in lignes]
        )
