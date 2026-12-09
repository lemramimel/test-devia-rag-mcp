"""Correctifs de la relecture de rattrapage : domaine commandes."""

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest

from mcp_server import orders, seed_orders, server
from mcp_server.errors import ToolInputError
from mcp_server.server import create_server

RACINE = Path(__file__).resolve().parents[1]


@pytest.fixture
def db(tmp_path: Path) -> Path:
    chemin = tmp_path / "c.db"
    conn = sqlite3.connect(chemin)
    orders.create_schema(conn)
    conn.execute("INSERT INTO carriers (id, name) VALUES (1, 'AlpTrans')")
    conn.executemany(
        "INSERT INTO orders (tracking_number, customer, carrier_id, zone, status, promised_date)"
        " VALUES (?, ?, 1, 1, 'En transit', '2026-12-01')",
        [("TA0000000001", "Cycles Léman"), ("TA0000000002", "Pharmacie du Mont-Blanc"),
         ("TA0000000003", "Straße Logistik"), ("TA0000000004", "Alpes Outillage"),
         ("TA0000000005", "Dupont \\ Fils")],
    )
    conn.commit()
    conn.close()
    return chemin


@pytest.fixture
def store(db):
    with orders.OrderStore(db) as s:
        yield s


@pytest.mark.parametrize(
    ("requete", "attendu"),
    [("leman", 1), ("LÉMAN", 1), ("Leman", 1), ("pharmacie du mont blanc", 0),
     ("Mont-Blanc", 1), ("STRASSE", 1), ("straße", 1), ("alpes  outillage", 1),
     ("Cafe", 0), ("\\", 1), ("fils", 1)],
)
def test_recherche_sans_accents_ni_casse(store, requete, attendu):
    assert store.search_by_customer(requete).count == attendu


@pytest.mark.parametrize("requete", ["Dupont\x00", "ab\ud800cd", "\x00\x00"])
def test_recherche_caracteres_pathologiques_refuses(store, requete):
    with pytest.raises(ToolInputError, match="query"):
        store.search_by_customer(requete)


def test_numero_de_suivi_chiffres_non_ascii_invalide(store):
    with pytest.raises(ToolInputError, match="invalide"):
        store.order_status("TA" + "١٢٣٤٥٦٧٨٩٠")


def test_retard_en_jours_calendaires_nomme_comme_tel(store):
    from datetime import date

    r = store.late_orders(as_of=date(2026, 12, 9))
    assert r.orders[0].calendar_days_late == 8
    assert "days_late" not in r.orders[0].model_dump()


def test_description_de_l_outil_precise_jours_calendaires(db):
    outils = {t.name: t for t in asyncio.run(create_server(orders_db=db).list_tools())}
    d = outils["commandes_en_retard"].description.lower()
    assert "calendaire" in d and "indicatif" in d


def test_chemins_par_defaut_ancres_sur_la_racine():
    attendu = RACINE / "data" / "orders.db"
    assert server.DB_DEFAUT == attendu
    assert seed_orders.DEFAULT_PATH == attendu


def test_serveur_trouve_la_base_par_defaut_depuis_un_autre_dossier(tmp_path, monkeypatch):
    monkeypatch.delenv("ORDERS_DB_PATH", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(server, "DB_DEFAUT", seed_orders.build_database(tmp_path / "x.db"))
    res = asyncio.run(create_server().call_tool("statut_commande",
                                                {"tracking_number": "TA0000001000"}))
    contenu = res[0] if isinstance(res, tuple) else res
    assert json.loads(contenu[0].text)["tracking_number"] == "TA0000001000"


def test_mode_ro_suffit_seul_a_interdire_l_ecriture(store):
    """Sans autorisation ni query_only, le fichier ouvert en `mode=ro` refuse encore d'écrire."""
    store.connection.set_authorizer(None)
    store.connection.execute("PRAGMA query_only = OFF")
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        store.connection.execute("UPDATE orders SET status = 'Livré'")
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        store.connection.execute("INSERT INTO carriers (id, name) VALUES (9, 'x')")


def test_autorisation_suffit_seule_a_interdire_l_ecriture(db):
    """Sans `mode=ro`, l'autorisation refuse toute écriture."""
    conn = sqlite3.connect(db)
    conn.set_authorizer(orders._autoriser)
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("UPDATE orders SET status = 'Livré'")
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("INSERT INTO carriers (id, name) VALUES (9, 'x')")
    conn.close()


def test_aucune_requete_sql_construite_dynamiquement():
    """Les constantes SQL_* ne contiennent que des `?` : aucune donnée n'y est insérée."""
    for nom in dir(orders):
        if nom.startswith("SQL_"):
            sql = getattr(orders, nom)
            assert isinstance(sql, str)
            assert "{" not in sql and "%s" not in sql and "'" not in sql.replace("'Livré'", "")


def test_appels_paralleles_contenu(db):
    async def lot():
        s = create_server(orders_db=db)
        res = await asyncio.gather(
            *[s.call_tool("rechercher_commandes_client", {"query": "Alpes"}) for _ in range(8)]
        )
        return [json.loads((r[0] if isinstance(r, tuple) else r)[0].text) for r in res]

    assert all(r["count"] == 1 for r in asyncio.run(lot()))


def test_generation_identique_octet_pour_octet_sur_le_contenu(tmp_path):
    def dump(chemin):
        seed_orders.build_database(chemin)
        conn = sqlite3.connect(chemin)
        try:
            return list(conn.iterdump())
        finally:
            conn.close()

    assert dump(tmp_path / "a.db") == dump(tmp_path / "b.db")


# --- seconde passe de relecture -------------------------------------------------


@pytest.fixture
def db2(tmp_path: Path) -> Path:
    chemin = tmp_path / "c2.db"
    conn = sqlite3.connect(chemin)
    orders.create_schema(conn)
    conn.execute("INSERT INTO carriers (id, name) VALUES (1, 'AlpTrans')")
    conn.executemany(
        "INSERT INTO orders (tracking_number, customer, carrier_id, zone, status, promised_date)"
        " VALUES (?, ?, 1, 1, 'En transit', '2026-12-01')",
        [("TA0000000001", "Remise 100% bio"), ("TA0000000002", "Remise 100 bio"),
         ("TA0000000003", "A_B Frères"), ("TA0000000004", "AxB Services")],
    )
    conn.commit()
    conn.close()
    return chemin


@pytest.fixture
def store2(db2):
    with orders.OrderStore(db2) as s:
        yield s


def numeros(r):
    return [o.tracking_number for o in r.orders]


def test_pourcent_et_souligne_litteraux_avec_liste(store2):
    assert numeros(store2.search_by_customer("100%")) == ["TA0000000001"]
    assert numeros(store2.search_by_customer("a_b")) == ["TA0000000003"]
    assert numeros(store2.search_by_customer("freres")) == ["TA0000000003"]


@pytest.mark.parametrize("requete", ["％％", "＿＿", "＼＼", "x％", "％y"])
def test_jokers_pleine_largeur_restent_litteraux(store2, requete):
    assert store2.search_by_customer(requete).count == 0


@pytest.mark.parametrize("requete", ["́́", "é", "​​", "­­"])
def test_motif_trop_court_apres_repli_refuse(store2, requete):
    with pytest.raises(ToolInputError, match="query"):
        store2.search_by_customer(requete)


def test_borne_haute_de_la_requete(store2):
    store2.search_by_customer("a" * 100)
    with pytest.raises(ToolInputError, match="query"):
        store2.search_by_customer("a" * 101)


def test_antislash_seul_reste_cherchable(store):
    assert store.search_by_customer("\\").count == 1


# --- relecture finale -----------------------------------------------------------


def test_texte_brut_trop_long_refuse_avant_le_repli(store2):
    import time

    debut = time.monotonic()
    with pytest.raises(ToolInputError, match="query"):
        store2.search_by_customer("ﷺ" * 200_000)
    assert time.monotonic() - debut < 0.2


def test_message_apres_allongement_par_le_repli(store2):
    with pytest.raises(ToolInputError, match="normalisation"):
        store2.search_by_customer("ﷺ" * 6)  # 6 caractères bruts, 108 après repli


@pytest.mark.parametrize("requete", ["️️", "͏͏"])
def test_marques_invisibles_sans_classe_combinante_refusees(store2, requete):
    with pytest.raises(ToolInputError, match="query"):
        store2.search_by_customer(requete)
