"""Domaine commandes : base SQLite fictive, outils en lecture seule, requêtes paramétrées."""

import asyncio
import json
import sqlite3
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from mcp_server import orders, seed_orders
from mcp_server.errors import ToolInputError
from mcp_server.server import create_server

AUJOURD_HUI = date(2026, 12, 9)

LIGNES = [
    # tracking, client, transporteur, zone, statut, date promise, motif d'incident
    ("TA0000000001", "Alpes Outillage", 1, 1, "Livré", "2026-12-01", None),
    ("TA0000000002", "Alpes Outillage", 1, 1, "En transit", "2026-12-05", None),
    ("TA0000000003", "Boulangerie Dupont", 2, 2, "Incident", "2026-12-07", "destinataire absent"),
    ("TA0000000004", "Boulangerie Dupont", 2, 3, "En livraison", "2026-12-09", None),
    ("TA0000000005", "Cycles 100% Léman", 1, 1, "En agence", "2026-12-12", None),
    ("TA0000000006", "Cycles 100% Léman", 2, 4, "Pris en charge", "2026-12-08", None),
    ("TA0000000007", "Atelier O'Brien", 1, 1, "Livré", "2026-11-01", None),
]


@pytest.fixture
def db(tmp_path: Path) -> Path:
    chemin = tmp_path / "commandes.db"
    conn = sqlite3.connect(chemin)
    orders.create_schema(conn)
    conn.executemany("INSERT INTO carriers (id, name) VALUES (?, ?)",
                     [(1, "AlpTrans"), (2, "Rhône Fret")])
    conn.executemany(
        "INSERT INTO orders (tracking_number, customer, carrier_id, zone, status, promised_date,"
        " incident_reason) VALUES (?, ?, ?, ?, ?, ?, ?)", LIGNES)
    conn.commit()
    conn.close()
    return chemin


@pytest.fixture
def store(db: Path):
    s = orders.OrderStore(db)
    yield s
    s.close()


# --- statut d'une commande ------------------------------------------------------


def test_statut_d_une_commande(store):
    r = store.order_status("TA0000000003")
    assert (r.status, r.customer, r.carrier, r.zone) == ("Incident", "Boulangerie Dupont",
                                                          "Rhône Fret", 2)
    assert r.incident_reason == "destinataire absent"
    assert str(r.promised_date) == "2026-12-07"


def test_commande_inconnue_message_explicite(store):
    with pytest.raises(ToolInputError, match="TA9999999999"):
        store.order_status("TA9999999999")


@pytest.mark.parametrize("numero", ["", "TA123", "ta0000000001x", "0000000001", "TA00000000011"])
def test_numero_de_suivi_invalide(store, numero):
    with pytest.raises(ToolInputError, match="TA"):
        store.order_status(numero)


def test_numero_en_minuscules_accepte(store):
    assert store.order_status("ta0000000001").status == "Livré"


# --- commandes en retard --------------------------------------------------------


def test_commandes_en_retard(store):
    r = store.late_orders(as_of=AUJOURD_HUI)
    numeros = [o.tracking_number for o in r.orders]
    # non livrées et date promise dépassée ; la plus en retard d'abord
    assert numeros == ["TA0000000002", "TA0000000003", "TA0000000006"]
    assert [o.calendar_days_late for o in r.orders] == [4, 2, 1]
    assert r.count == 3


def test_livrees_et_date_du_jour_ne_sont_pas_en_retard(store):
    numeros = {o.tracking_number for o in store.late_orders(as_of=AUJOURD_HUI).orders}
    assert not numeros & {"TA0000000001", "TA0000000004", "TA0000000005", "TA0000000007"}


def test_retard_limite_et_total(store):
    r = store.late_orders(as_of=AUJOURD_HUI, limit=2)
    assert len(r.orders) == 2
    assert r.count == 3


def test_retard_par_defaut_a_la_date_du_jour(store):
    assert store.late_orders().as_of == date.today()


@pytest.mark.parametrize("limite", [0, -1, 101])
def test_limite_invalide(store, limite):
    with pytest.raises(ToolInputError, match="limit"):
        store.late_orders(as_of=AUJOURD_HUI, limit=limite)


# --- recherche par client -------------------------------------------------------


def test_recherche_partielle_insensible_a_la_casse(store):
    r = store.search_by_customer("dupont")
    assert {o.tracking_number for o in r.orders} == {"TA0000000003", "TA0000000004"}


def test_recherche_sans_resultat(store):
    r = store.search_by_customer("Inconnu SA")
    assert r.count == 0 and r.orders == []


def test_jokers_like_traites_comme_du_texte(store):
    # « % » et « _ » ne sont pas des jokers : « 100% » ne trouve que « Cycles 100% Léman ».
    assert store.search_by_customer("100%").count == 2
    assert store.search_by_customer("%%").count == 0
    assert store.search_by_customer("_l").count == 0


@pytest.mark.parametrize("texte", ["", " ", "a", "x" * 101])
def test_recherche_texte_invalide(store, texte):
    with pytest.raises(ToolInputError):
        store.search_by_customer(texte)


# --- injection SQL --------------------------------------------------------------

INJECTIONS = [
    "'; DROP TABLE orders; --",
    "' OR '1'='1",
    "x' UNION SELECT tracking_number, customer, 1, 1, 1, 1, 1 FROM orders --",
    "\"; DELETE FROM orders; --",
]


@pytest.mark.parametrize("injection", INJECTIONS)
def test_injection_dans_la_recherche_client(store, injection):
    assert store.search_by_customer(injection).count == 0
    assert store.connection.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == len(LIGNES)


@pytest.mark.parametrize("injection", INJECTIONS)
def test_injection_dans_le_numero_de_suivi(store, injection):
    with pytest.raises(ToolInputError):
        store.order_status(injection)


def test_apostrophe_legitime_fonctionne(store):
    assert store.search_by_customer("O'Brien").count == 1


def test_base_ouverte_en_lecture_seule(store):
    # L'autorisation refuse avant même l'écriture (DatabaseError, parent d'OperationalError).
    with pytest.raises(sqlite3.DatabaseError):
        store.connection.execute("DELETE FROM orders")
    with pytest.raises(sqlite3.DatabaseError):
        store.connection.execute("DROP TABLE orders")
    assert store.connection.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == len(LIGNES)


def test_aucun_sql_construit_par_concatenation():
    """Garde-fou statique : pas de f-string ni de % ni de + dans les appels execute."""
    source = Path(orders.__file__).read_text(encoding="utf-8")
    for ligne in source.splitlines():
        if ".execute(" in ligne:
            assert 'f"' not in ligne and "f'" not in ligne, ligne
            assert "%s" not in ligne and ".format(" not in ligne, ligne


def test_base_introuvable_message_explicite(tmp_path):
    with pytest.raises(ToolInputError, match="seed_orders"):
        orders.OrderStore(tmp_path / "absente.db")


# --- script de génération -------------------------------------------------------


def test_generation_de_la_base(tmp_path):
    chemin = tmp_path / "gen.db"
    seed_orders.build_database(chemin)
    with orders.OrderStore(chemin) as s:
        c = s.connection
        assert c.execute("SELECT COUNT(*) FROM carriers").fetchone()[0] >= 3
        assert c.execute("SELECT COUNT(*) FROM orders").fetchone()[0] >= 20
        statuts = {r[0] for r in c.execute("SELECT DISTINCT status FROM orders")}
        assert statuts >= {"Pris en charge", "En transit", "En agence", "En livraison",
                           "Livré", "Incident"}
        assert s.late_orders(as_of=seed_orders.REFERENCE_DATE).count >= 3


def test_generation_deterministe_et_rejouable(tmp_path):
    chemin = tmp_path / "gen.db"
    seed_orders.build_database(chemin)
    seed_orders.build_database(chemin)
    with orders.OrderStore(chemin) as s:
        n = s.connection.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    autre = tmp_path / "autre.db"
    seed_orders.build_database(autre)
    with orders.OrderStore(autre) as s2:
        assert n == s2.connection.execute("SELECT COUNT(*) FROM orders").fetchone()[0]


def test_generation_en_ligne_de_commande(tmp_path):
    chemin = tmp_path / "cli.db"
    p = subprocess.run([sys.executable, "-m", "mcp_server.seed_orders", str(chemin)],
                       capture_output=True, text=True, timeout=30, cwd=Path.cwd())
    assert p.returncode == 0, p.stderr
    assert chemin.exists()


# --- outils MCP -----------------------------------------------------------------


def appel(server, nom, args):
    res = asyncio.run(server.call_tool(nom, args))
    contenu = res[0] if isinstance(res, tuple) else res
    return json.loads(contenu[0].text)


def test_outils_commandes_exposes_avec_descriptions(db):
    outils = {t.name: t for t in asyncio.run(create_server(orders_db=db).list_tools())}
    assert {"statut_commande", "commandes_en_retard", "rechercher_commandes_client"} <= set(outils)
    for nom in ("statut_commande", "commandes_en_retard", "rechercher_commandes_client"):
        t = outils[nom]
        assert len(t.description or "") > 30
        assert all(p.get("description") for p in t.inputSchema["properties"].values()), nom


def test_outil_statut_commande(db):
    r = appel(create_server(orders_db=db), "statut_commande", {"tracking_number": "TA0000000002"})
    assert r["status"] == "En transit"


def test_outil_commandes_en_retard(db):
    r = appel(create_server(orders_db=db), "commandes_en_retard", {"as_of": "2026-12-09"})
    assert r["count"] == 3


def test_outil_date_invalide(db):
    with pytest.raises(ToolError, match="as_of"):
        appel(create_server(orders_db=db), "commandes_en_retard", {"as_of": "demain"})


def test_outil_recherche_et_injection(db):
    s = create_server(orders_db=db)
    assert appel(s, "rechercher_commandes_client", {"query": "Dupont"})["count"] == 2
    assert appel(s, "rechercher_commandes_client", {"query": "' OR '1'='1"})["count"] == 0


def test_outil_commande_inconnue_erreur_explicite(db):
    with pytest.raises(ToolError, match="TA9999999999"):
        appel(create_server(orders_db=db), "statut_commande", {"tracking_number": "TA9999999999"})


def test_outil_base_absente_erreur_explicite(tmp_path):
    s = create_server(orders_db=tmp_path / "absente.db")
    with pytest.raises(ToolError, match="seed_orders"):
        appel(s, "statut_commande", {"tracking_number": "TA0000000001"})


# --- correctifs de relecture ----------------------------------------------------


def test_recherche_insensible_a_la_casse_avec_accents(store):
    assert store.search_by_customer("CYCLES 100% LÉMAN").count == 2
    assert store.search_by_customer("léman").count == 2


def test_attach_et_pragma_refuses(store, tmp_path):
    cible = tmp_path / "pirate.db"
    with pytest.raises(sqlite3.DatabaseError):
        store.connection.execute("ATTACH DATABASE ? AS x", (str(cible),))
    with pytest.raises(sqlite3.DatabaseError):
        store.connection.execute("PRAGMA query_only = OFF")
    assert not cible.exists()


def test_date_de_reference_vide_refusee(db):
    with pytest.raises(ToolError, match="as_of"):
        appel(create_server(orders_db=db), "commandes_en_retard", {"as_of": ""})


def test_appels_paralleles(db):
    async def lot():
        s = create_server(orders_db=db)
        return await asyncio.gather(
            *[s.call_tool("rechercher_commandes_client", {"query": "Dupont"}) for _ in range(8)]
        )

    assert len(asyncio.run(lot())) == 8
