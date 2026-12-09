"""Stockage SQLite des conversations : persistance, bornes, entrées hostiles."""

import sqlite3

import pytest

from src.web.store import (
    MAX_CONVERSATIONS,
    MAX_MESSAGE_CHARS,
    MAX_MESSAGES_PAR_CONVERSATION,
    MAX_TITRE_CHARS,
    ConversationIntrouvable,
    LimiteAtteinte,
    Store,
)

CID = "6f0c1d2e-3a4b-4c5d-8e9f-0a1b2c3d4e5f"
SOURCES = [{"file": "retours.md", "section": "Retours › Délais"}]
TRACE = [
    {
        "name": "rechercher_corpus",
        "arguments": {"question": "q"},
        "duration_ms": 12,
        "ok": True,
        "error": None,
    }
]


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


def tour(store, cid=CID, question="Quel délai ?", reponse="Sous 14 jours."):
    return store.add_turn(cid, question, reponse, SOURCES, TRACE)


def test_une_conversation_est_creee_au_premier_tour(store):
    assert store.list() == []
    titre = tour(store)
    assert titre == "Quel délai ?"
    [c] = store.list()
    assert c["id"] == CID and c["title"] == "Quel délai ?" and c["updated_at"]


def test_les_messages_gardent_roles_sources_et_trace(store):
    tour(store)
    conv = store.get(CID)
    assert [m["role"] for m in conv["messages"]] == ["user", "assistant"]
    assert conv["messages"][0]["content"] == "Quel délai ?"
    assert conv["messages"][1]["content"] == "Sous 14 jours."
    assert conv["messages"][1]["sources"] == SOURCES
    assert conv["messages"][1]["trace"] == TRACE
    assert conv["messages"][0]["sources"] == [] and conv["messages"][0]["trace"] == []


def test_conversation_inconnue(store):
    assert store.get(CID) is None
    assert store.history(CID, 20) == []
    assert store.rename(CID, "x") is False
    assert store.delete(CID) is False


def test_le_titre_vient_de_la_premiere_question_normalisee_et_borne(store):
    longue = "  Bonjour\n\n   tout   le monde " + "x" * 300
    titre = tour(store, question=longue)
    assert titre.startswith("Bonjour tout le monde x")
    assert len(titre) <= MAX_TITRE_CHARS and titre.endswith("…")
    titre2 = tour(store, question="Autre question")
    assert titre2 == titre  # le titre ne change pas aux tours suivants


def test_historique_pour_l_agent_texte_seul_et_borne(store):
    for i in range(5):
        tour(store, question=f"q{i}", reponse=f"r{i}")
    h = store.history(CID, 4)
    assert h == [
        {"role": "user", "content": "q3"},
        {"role": "assistant", "content": "r3"},
        {"role": "user", "content": "q4"},
        {"role": "assistant", "content": "r4"},
    ]
    assert all(set(m) == {"role", "content"} for m in h)


def test_liste_triee_de_la_plus_recente_a_la_plus_ancienne(store):
    tour(store, "aaaaaaaa-0000-4000-8000-000000000001", "premier")
    tour(store, "aaaaaaaa-0000-4000-8000-000000000002", "second")
    tour(store, "aaaaaaaa-0000-4000-8000-000000000001", "relance")
    assert [c["title"] for c in store.list()] == ["premier", "second"]


def test_renommer_borne_et_nettoie(store):
    tour(store)
    assert store.rename(CID, "  Mon   titre\n ") is True
    assert store.get(CID)["title"] == "Mon titre"
    store.rename(CID, "y" * 500)
    assert len(store.get(CID)["title"]) <= MAX_TITRE_CHARS
    with pytest.raises(ValueError):
        store.rename(CID, "   ")


def test_supprimer_efface_aussi_les_messages(store):
    tour(store)
    assert store.delete(CID) is True
    assert store.get(CID) is None and store.list() == []
    assert store._connexion.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0


def test_les_donnees_survivent_a_un_redemarrage(tmp_path):
    chemin = str(tmp_path / "sous" / "dossier" / "c.db")  # le dossier est créé
    a = Store(chemin)
    tour(a)
    a.close()
    b = Store(chemin)
    assert b.get(CID)["messages"][1]["content"] == "Sous 14 jours."
    b.close()


def test_les_entrees_hostiles_restent_des_donnees(store):
    piege = "x'); DROP TABLE messages; --"
    tour(store, cid="bbbbbbbb-0000-4000-8000-000000000001", question=piege, reponse=piege)
    assert store.get("bbbbbbbb-0000-4000-8000-000000000001")["messages"][0]["content"] == piege
    assert store.get("0' OR '1'='1") is None
    assert store.delete("%") is False
    assert len(store.list()) == 1


def test_un_message_trop_long_est_borne(store):
    tour(store, question="q", reponse="r" * (MAX_MESSAGE_CHARS + 500))
    contenu = store.get(CID)["messages"][1]["content"]
    assert len(contenu) <= MAX_MESSAGE_CHARS


def test_limite_du_nombre_de_conversations(store):
    for i in range(MAX_CONVERSATIONS):
        tour(store, cid=f"{i:08d}-0000-4000-8000-000000000000")
    with pytest.raises(LimiteAtteinte):
        tour(store, cid="ffffffff-0000-4000-8000-000000000000")
    tour(store, cid="00000000-0000-4000-8000-000000000000", question="suite")  # existante : ok
    assert len(store.list()) == MAX_CONVERSATIONS


def test_limite_du_nombre_de_messages_par_conversation(store):
    for _ in range(MAX_MESSAGES_PAR_CONVERSATION // 2):
        tour(store)
    with pytest.raises(LimiteAtteinte):
        tour(store)
    assert len(store.get(CID)["messages"]) == MAX_MESSAGES_PAR_CONVERSATION


def test_un_tour_est_atomique(store, monkeypatch):
    class Cassee:
        def __init__(self, vraie):
            self._vraie, self.n = vraie, 0

        def execute(self, sql, *a):
            if sql.lstrip().upper().startswith("INSERT INTO MESSAGES"):
                self.n += 1
                if self.n == 2:  # la réponse échoue : la question ne doit pas rester
                    raise sqlite3.OperationalError("disque plein")
            return self._vraie.execute(sql, *a)

        def __getattr__(self, nom):
            return getattr(self._vraie, nom)

    monkeypatch.setattr(store, "_connexion", Cassee(store._connexion))
    with pytest.raises(sqlite3.OperationalError):
        tour(store)
    monkeypatch.undo()
    assert store.get(CID) is None and store.list() == []


def test_acces_depuis_plusieurs_threads(store):
    import threading

    erreurs = []

    def agir(i):
        try:
            store.add_turn(f"{i:08d}-0000-4000-8000-000000000000", "q", "r", [], [])
            store.list()
        except Exception as exc:  # pragma: no cover
            erreurs.append(exc)

    fils = [threading.Thread(target=agir, args=(i,)) for i in range(20)]
    [f.start() for f in fils]
    [f.join() for f in fils]
    assert erreurs == [] and len(store.list()) == 20


def test_ajouter_un_tour_sans_creation_echoue_si_la_conversation_a_disparu(store):
    assert store.exists(CID) is False
    with pytest.raises(ConversationIntrouvable):
        store.add_turn(CID, "q", "r", [], [], creer=False)
    assert store.list() == []
    tour(store)
    assert store.exists(CID) is True
    store.add_turn(CID, "suite", "r2", [], [], creer=False)
    assert len(store.get(CID)["messages"]) == 4


def test_un_renommage_ou_une_suppression_en_echec_ne_bloque_pas_les_tours_suivants(
    store, monkeypatch
):
    tour(store)

    class CommitEnEchec:
        def __init__(self, vraie):
            self._vraie, self.echecs = vraie, 1

        def commit(self):
            if self.echecs:
                self.echecs -= 1
                raise sqlite3.OperationalError("disque plein")
            return self._vraie.commit()

        def __getattr__(self, nom):
            return getattr(self._vraie, nom)

    for action in (lambda: store.rename(CID, "x"), lambda: store.delete(CID)):
        monkeypatch.setattr(store, "_connexion", CommitEnEchec(store._connexion))
        with pytest.raises(sqlite3.OperationalError):
            action()
        monkeypatch.undo()
        assert store._connexion.in_transaction is False  # aucune transaction orpheline
        tour(store, question="encore")  # BEGIN IMMEDIATE ne doit pas échouer
    assert store.get(CID) is not None


def test_une_ligne_json_corrompue_ne_rend_pas_la_conversation_inouvrable(store):
    tour(store)
    store._connexion.execute("UPDATE messages SET sources = 'pas du json', trace = '{}'")
    store._connexion.commit()
    messages = store.get(CID)["messages"]
    assert messages[1]["content"] == "Sous 14 jours."
    assert messages[1]["sources"] == [] and messages[1]["trace"] == []
