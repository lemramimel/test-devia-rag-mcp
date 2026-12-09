"""Génère la base SQLite fictive des commandes : `python -m mcp_server.seed_orders [chemin]`.

Les données sont déterministes (aucun aléa) ; les dates sont relatives à REFERENCE_DATE.
"""

import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

from mcp_server import orders

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "orders.db"
REFERENCE_DATE = date(2026, 12, 9)

TRANSPORTEURS = [
    (1, "TransAlpes (flotte propre)", "1,2,3"),
    (2, "Rhône Fret", "1,2"),
    (3, "Helvetia Logistik", "2"),
    (4, "Piémont Cargo", "2,3,4"),
]
CLIENTS = [
    "Alpes Outillage", "Boulangerie Dupont", "Cycles Léman", "Atelier O'Brien",
    "Pharmacie du Mont-Blanc", "Fromagerie Savoie", "Librairie 100% Livres", "Garage Martin",
]
# (statut, écart en jours entre la date promise et REFERENCE_DATE)
MOTIFS = [
    ("Livré", -6), ("Livré", -3), ("En transit", 2), ("En transit", -3), ("En agence", 1),
    ("En livraison", 0), ("Pris en charge", 3), ("Incident", -2), ("Pris en charge", -1),
    ("Livré", -1),
]
INCIDENTS = ["adresse erronée", "destinataire absent", "colis endommagé", "colis bloqué en douane"]
TRANSPORTEUR_PAR_ZONE = {1: (1, 2), 2: (2, 3, 4), 3: (1, 4), 4: (4,)}


def build_database(path: str | Path = DEFAULT_PATH, nb_commandes: int = 30) -> Path:
    chemin = Path(path)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.unlink(missing_ok=True)
    conn = sqlite3.connect(chemin)
    try:
        orders.create_schema(conn)
        conn.executemany("INSERT INTO carriers VALUES (?, ?, ?)", TRANSPORTEURS)
        lignes = []
        for i in range(nb_commandes):
            statut, ecart = MOTIFS[i % len(MOTIFS)]
            zone = i % 4 + 1
            choix = TRANSPORTEUR_PAR_ZONE[zone]
            lignes.append((
                f"TA{1000 + i:010d}",
                CLIENTS[i % len(CLIENTS)],
                choix[i % len(choix)],
                zone,
                statut,
                (REFERENCE_DATE + timedelta(days=ecart)).isoformat(),
                INCIDENTS[i % len(INCIDENTS)] if statut == "Incident" else None,
            ))
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)", lignes)
        conn.commit()
    finally:
        conn.close()
    return chemin


def main() -> None:
    cible = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH
    build_database(cible)
    print(f"Base générée : {cible}")


if __name__ == "__main__":
    main()
