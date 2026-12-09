"""API des conversations et barre latérale : stockage côté serveur, page repliable."""

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from src.agent.loop import AgentResult, ToolTrace
from src.config import load_settings
from src.web.app import create_app as _create_app
from src.web.store import MAX_CONVERSATIONS, MAX_MESSAGES_PAR_CONVERSATION

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "web" / "static"
A = "aaaaaaaa-0000-4000-8000-000000000001"
B = "bbbbbbbb-0000-4000-8000-000000000002"

RAG = json.dumps(
    {"in_corpus": True, "sources": [{"file": "retours.md", "section": "Retours › Délais"}]}
)


class Agent:
    def __init__(self):
        self.appels = []

    async def run(self, question, history=None):
        self.appels.append((question, history))
        return AgentResult(
            answer=f"**réponse** à {question}",
            trace=[ToolTrace("rechercher_corpus", {"question": question}, 0.2, True, result=RAG)],
        )


def reglages(monkeypatch, chemin=":memory:"):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("WEB_DB_PATH", str(chemin))
    return load_settings(env_file=None)


def fabrique_pour(agent):
    @asynccontextmanager
    async def fabrique(settings, on_trace):
        yield agent

    return fabrique


@pytest.fixture
def agent():
    return Agent()


@pytest.fixture
def client(monkeypatch, agent):
    app = _create_app(reglages(monkeypatch), fabrique_pour(agent), extra_hosts=["testserver"])
    with TestClient(app) as c:
        yield c


def chat(client, question="Quel délai ?", cid=A):
    return client.post("/api/chat", json={"question": question, "conversation_id": cid})


# --- Création et lecture -----------------------------------------------------------------


def test_la_liste_est_vide_au_depart(client):
    r = client.get("/api/conversations")
    assert r.status_code == 200 and r.json() == []


def test_la_premiere_question_cree_la_conversation(client):
    corps = chat(client).json()
    assert corps["conversation_id"] == A and corps["title"] == "Quel délai ?"
    [c] = client.get("/api/conversations").json()
    assert c["id"] == A and c["title"] == "Quel délai ?" and c["updated_at"]


def test_ouvrir_une_conversation_restitue_messages_sources_et_trace(client):
    chat(client)
    conv = client.get(f"/api/conversations/{A}").json()
    assert conv["id"] == A and conv["title"] == "Quel délai ?"
    utilisateur, assistant = conv["messages"]
    assert utilisateur["role"] == "user" and utilisateur["content"] == "Quel délai ?"
    assert assistant["role"] == "assistant"
    assert assistant["content"] == "**réponse** à Quel délai ?"
    assert assistant["blocks"][0]["inline"][0] == {"t": "b", "v": "réponse"}
    assert assistant["sources"] == [{"file": "retours.md", "section": "Retours › Délais"}]
    assert assistant["trace"][0]["name"] == "rechercher_corpus"
    assert "result" not in assistant["trace"][0] and "SECRET" not in json.dumps(conv)


def test_conversation_inconnue_ou_identifiant_invalide(client):
    assert client.get(f"/api/conversations/{A}").status_code == 404
    assert client.get("/api/conversations/..%2F..%2Fetc").status_code in (404, 422)
    assert client.get("/api/conversations/a'b").status_code == 422
    assert client.patch(f"/api/conversations/{A}", json={"title": "x"}).status_code == 404
    assert client.delete(f"/api/conversations/{A}").status_code == 404


# --- Historique repris depuis la base -------------------------------------------------------


def test_l_agent_reprend_l_historique_relu_en_base(client, agent):
    chat(client, "première")
    chat(client, "seconde")
    historique = agent.appels[1][1]
    assert [m["content"] for m in historique] == ["première", "**réponse** à première"]
    assert all(set(m) == {"role", "content"} for m in historique)


def test_deux_conversations_restent_separees(client, agent):
    chat(client, "a", cid=A)
    chat(client, "b", cid=B)
    assert agent.appels[1][1] in (None, [])
    assert len(client.get("/api/conversations").json()) == 2


def test_les_conversations_survivent_a_un_redemarrage(monkeypatch, tmp_path):
    chemin = tmp_path / "web" / "c.db"
    agent1 = Agent()
    app1 = _create_app(
        reglages(monkeypatch, chemin), fabrique_pour(agent1), extra_hosts=["testserver"]
    )
    with TestClient(app1) as c:
        chat(c, "avant")
    agent2 = Agent()
    app2 = _create_app(
        reglages(monkeypatch, chemin), fabrique_pour(agent2), extra_hosts=["testserver"]
    )
    with TestClient(app2) as c:
        assert [x["id"] for x in c.get("/api/conversations").json()] == [A]
        chat(c, "après")
    assert [m["content"] for m in agent2.appels[0][1]] == ["avant", "**réponse** à avant"]


def test_une_erreur_de_l_agent_ne_stocke_rien(monkeypatch):
    class Casse:
        async def run(self, question, history=None):
            raise RuntimeError("boom")

    app = _create_app(reglages(monkeypatch), fabrique_pour(Casse()), extra_hosts=["testserver"])
    with TestClient(app) as c:
        assert chat(c).status_code == 500
        assert c.get("/api/conversations").json() == []


# --- Renommer et supprimer ------------------------------------------------------------------


def test_renommer(client):
    chat(client)
    r = client.patch(f"/api/conversations/{A}", json={"title": "  Retours colis "})
    assert r.status_code == 200 and r.json() == {"id": A, "title": "Retours colis"}
    assert client.get("/api/conversations").json()[0]["title"] == "Retours colis"
    assert chat(client, "suite").json()["title"] == "Retours colis"


@pytest.mark.parametrize(
    "corps", [{}, {"title": ""}, {"title": "   "}, {"title": 5}, {"title": "x" * 500}, []]
)
def test_renommer_refuse_les_titres_invalides(client, corps):
    chat(client)
    r = client.patch(f"/api/conversations/{A}", json=corps)
    assert r.status_code in (200, 422)
    if corps == {"title": "x" * 500}:
        assert len(r.json()["title"]) <= 80
    else:
        assert r.status_code == 422 and r.json()["error"]


def test_supprimer(client):
    chat(client)
    chat(client, cid=B)
    assert client.delete(f"/api/conversations/{A}").status_code == 204
    assert [c["id"] for c in client.get("/api/conversations").json()] == [B]
    assert client.get(f"/api/conversations/{A}").status_code == 404


def test_question_apres_suppression_repart_d_une_conversation_neuve(client, agent):
    chat(client, "ancienne")
    client.delete(f"/api/conversations/{A}")
    chat(client, "neuve")
    assert agent.appels[1][1] in (None, [])


# --- Bornes -------------------------------------------------------------------------------


def test_limite_de_conversations_donne_409_lisible(client):
    for i in range(MAX_CONVERSATIONS):
        assert chat(client, "q", cid=f"{i:08d}-0000-4000-8000-000000000000").status_code == 200
    r = chat(client, "q", cid="ffffffff-0000-4000-8000-000000000000")
    assert r.status_code == 409 and "supprimez" in r.json()["error"].lower()
    assert chat(client, "q", cid="00000000-0000-4000-8000-000000000000").status_code == 200


def test_conversation_pleine_donne_409(client):
    for _ in range(MAX_MESSAGES_PAR_CONVERSATION // 2):
        assert chat(client).status_code == 200
    r = chat(client)
    assert r.status_code == 409 and "nouvelle conversation" in r.json()["error"].lower()


def test_conversation_supprimee_pendant_le_tour_donne_404_sans_rien_stocker(monkeypatch):
    holder = {}

    class Supprimeur:
        async def run(self, question, history=None):
            if question == "second":
                holder["app"].state.store.delete(A)  # supprimée pendant que l'agent travaille
            return AgentResult(answer="ok")

    app = _create_app(
        reglages(monkeypatch), fabrique_pour(Supprimeur()), extra_hosts=["testserver"]
    )
    holder["app"] = app
    with TestClient(app) as c:
        assert chat(c, "premier").status_code == 200
        r = chat(c, "second")
        assert r.status_code == 404 and "supprimée" in r.json()["error"]
        assert c.get("/api/conversations").json() == []


# --- Garde-fous des routes qui modifient ------------------------------------------------------


def test_modifications_refusees_depuis_une_origine_etrangere(client):
    chat(client)
    evil = {"origin": "https://evil.example"}
    assert (
        client.patch(f"/api/conversations/{A}", json={"title": "x"}, headers=evil).status_code
        == 403
    )
    assert client.delete(f"/api/conversations/{A}", headers=evil).status_code == 403
    assert client.get(f"/api/conversations/{A}").status_code == 200


def test_renommer_exige_du_json(client):
    chat(client)
    r = client.patch(
        f"/api/conversations/{A}", content=b'{"title":"x"}', headers={"content-type": "text/plain"}
    )
    assert r.status_code == 415


def test_les_reponses_des_conversations_ne_sont_pas_mises_en_cache(client):
    chat(client)
    for r in (client.get("/api/conversations"), client.get(f"/api/conversations/{A}")):
        assert r.headers["cache-control"] == "no-store"


# --- Barre latérale (structure de la page) ---------------------------------------------------


def test_la_page_a_une_barre_laterale_repliable_et_accessible():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert re.search(r"<aside\b[^>]*id=\"barre\"", html)
    assert re.search(r"<nav\b[^>]*aria-label=\"Conversations\"", html)
    bouton = re.search(r"<button\b[^>]*id=\"bascule-barre\"[^>]*>", html).group(0)
    assert (
        'aria-controls="barre"' in bouton and "aria-expanded" in bouton and "aria-label" in bouton
    )
    assert 'id="nouvelle"' in html and "Nouvelle conversation" in html


def test_le_script_gere_l_historique_sans_html_brut():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for interdit in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
        assert interdit not in js
    for attendu in ("/api/conversations", "PATCH", "DELETE", "localStorage", "aria-expanded"):
        assert attendu in js


def test_la_barre_latérale_devient_un_tiroir_sur_mobile():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    aside = re.search(r"<aside\b[^>]*>", html).group(0)
    assert "fixed" in aside and "md:static" in aside
    assert 'id="fond-barre"' in html  # voile derrière le tiroir


def test_aucune_icone_ni_police_externe_ajoutee():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert not re.findall(r"https?://(?!www\.w3\.org/2000/svg)", html)


def test_les_conversations_sont_sur_un_volume_docker_et_hors_du_depot():
    from tests.test_docker import _lire, _services

    compose = _lire("docker-compose.yml")
    assert "web:/app/data/web" in _services(compose)["web"]
    assert re.search(r"^volumes:\n(?:  \w+:\n)*  web:", compose, re.MULTILINE)
    assert "mkdir -p /app/data/index /app/data/web" in _lire("Dockerfile")
    assert "data/web/" in (ROOT / ".gitignore").read_text()
    assert "data/web" in (ROOT / ".dockerignore").read_text()


# --- Seconde série : erreurs de base, démarrage, bornes cohérentes -------------------------


def test_une_erreur_sqlite_ne_fuit_pas_dans_les_routes_de_lecture_et_de_modification(
    monkeypatch, agent
):
    import sqlite3

    app = _create_app(reglages(monkeypatch), fabrique_pour(agent), extra_hosts=["testserver"])
    with TestClient(app, raise_server_exceptions=False) as c:
        chat(c)

        def casse(*a, **k):
            raise sqlite3.OperationalError("unable to open /home/secret/chemin.db")

        for nom in ("list", "get", "delete", "rename"):
            monkeypatch.setattr(app.state.store, nom, casse)
        reponses = [
            c.get("/api/conversations"),
            c.get(f"/api/conversations/{A}"),
            c.patch(f"/api/conversations/{A}", json={"title": "x"}),
            c.delete(f"/api/conversations/{A}"),
        ]
    for r in reponses:
        assert r.status_code == 500
        assert r.headers["content-type"].startswith("application/json")
        assert r.json()["error"]
        assert "secret" not in r.text and "sqlite" not in r.text.lower()


def test_la_conversation_supprimee_entre_renommage_et_relecture_donne_404(monkeypatch, agent):
    app = _create_app(reglages(monkeypatch), fabrique_pour(agent), extra_hosts=["testserver"])
    with TestClient(app) as c:
        chat(c)
        vrai_get = app.state.store.get
        monkeypatch.setattr(app.state.store, "get", lambda cid: None)
        assert c.patch(f"/api/conversations/{A}", json={"title": "x"}).status_code == 404
        monkeypatch.setattr(app.state.store, "get", vrai_get)


def test_la_reponse_est_identique_a_l_ecran_et_en_base_meme_tronquee(monkeypatch):
    from src.web.store import MAX_MESSAGE_CHARS

    class Bavard:
        async def run(self, question, history=None):
            return AgentResult(answer="m" * (MAX_MESSAGE_CHARS + 900))

    app = _create_app(reglages(monkeypatch), fabrique_pour(Bavard()), extra_hosts=["testserver"])
    with TestClient(app) as c:
        corps = chat(c).json()
        stockee = c.get(f"/api/conversations/{A}").json()["messages"][1]["content"]
    assert len(corps["answer"]) == MAX_MESSAGE_CHARS and corps["answer"] == stockee


def test_les_limites_refusent_avant_d_appeler_l_agent(client, agent):
    for _ in range(MAX_MESSAGES_PAR_CONVERSATION // 2):
        chat(client)
    avant = len(agent.appels)
    assert chat(client).status_code == 409
    assert len(agent.appels) == avant  # aucun appel (donc aucun coût) pour un tour refusé


def test_base_illisible_ou_inaccessible_donne_une_erreur_claire_au_demarrage(tmp_path, monkeypatch):
    from src.web.store import Store, StoreError

    corrompue = tmp_path / "c.db"
    corrompue.write_bytes(b"ceci n'est pas une base SQLite" * 50)
    with pytest.raises(StoreError, match="inaccessible"):
        Store(str(corrompue))
    fichier = tmp_path / "fichier"
    fichier.write_text("x")
    with pytest.raises(StoreError, match="inaccessible"):
        Store(str(fichier / "sous" / "c.db"))  # le « dossier » parent est un fichier
    app_cassee = None
    with pytest.raises(StoreError):
        app_cassee = _create_app(reglages(monkeypatch, corrompue), fabrique_pour(Agent()))
    assert app_cassee is None


def test_le_lancement_affiche_l_erreur_de_base_sans_trace(monkeypatch, tmp_path, capsys):
    from src.web.__main__ import main

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("WEB_DB_PATH", str(tmp_path))  # un dossier : illisible comme base
    code = main([], env_file=None, serve=lambda *a, **k: pytest.fail("ne doit pas démarrer"))
    assert code == 1
    erreur = capsys.readouterr().err
    assert "erreur" in erreur and "Traceback" not in erreur


def test_chemin_de_base_vide_refuse(monkeypatch):
    from src.config import ConfigError

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("WEB_DB_PATH", "")
    with pytest.raises(ConfigError, match="WEB_DB_PATH"):
        load_settings(env_file=None)


# --- Page : courses et accessibilité ---------------------------------------------------------


def test_non_regression_textuelle_du_script_courses_et_reseau():
    """Garde-fou par lecture du code : le comportement réel a été vérifié à la main (README)."""
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "navigation" in js and "enCours || navigation" in js
    assert "numero !== derniereListe" in js  # réponses de liste reçues dans le désordre
    assert "statut: 0" in js  # un réseau coupé ne lève pas de promesse rejetée
    assert "> 400" in js  # le second clic de suppression doit être délibéré


def test_le_tiroir_a_un_nom_accessible_et_les_actions_ne_dependent_pas_du_survol_tactile():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert re.search(r'<aside\b[^>]*aria-label="[^"]+"', html)
    css = (STATIC / "style.css").read_text(encoding="utf-8").replace(" ", "")
    assert "@media(hover:hover)" in css
    assert "visibility:hidden" in css


def test_une_panne_de_base_avant_l_agent_donne_un_500_json_sans_appeler_l_agent(monkeypatch, agent):
    import sqlite3

    app = _create_app(reglages(monkeypatch), fabrique_pour(agent), extra_hosts=["testserver"])
    with TestClient(app, raise_server_exceptions=False) as c:

        def casse(*a, **k):
            raise sqlite3.OperationalError("unable to open /home/secret/x.db")

        for nom in ("verifier", "exists", "history"):
            vrai = getattr(app.state.store, nom)
            monkeypatch.setattr(app.state.store, nom, casse)
            r = chat(c)
            monkeypatch.setattr(app.state.store, nom, vrai)
            assert r.status_code == 500 and r.json()["error"] and "secret" not in r.text
    assert agent.appels == []


def test_le_script_ne_ecrase_pas_la_conversation_si_la_liste_est_indisponible():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "Array.isArray(conversations)" in js
    assert "finally" in js[js.index("async function demarrer") :]
    assert "reinitialiser" in js and "navigation = false;\n      nouvelle()" not in js
    assert "AbortSignal.timeout" in js


# --- Ticket #45 : titre dans la barre latérale, colonne plus large, réponses sans bordure ----


def _balise(html: str, motif: str) -> str:
    return re.search(motif, html, re.DOTALL).group(0)


def test_le_titre_est_dans_la_barre_laterale_et_non_dans_l_entete():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    aside = _balise(html, r"<aside\b.*?</aside>")
    assert re.search(r"<h1\b[^>]*>\s*Assistant TransAlpes\s*</h1>", aside)
    entete = _balise(html, r"<header\b.*?</header>")
    assert "<h1" not in entete and "Assistant TransAlpes" not in entete
    assert html.count("<h1") == 1


def test_le_bouton_de_repli_est_a_droite_du_titre_dans_la_barre():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    aside = _balise(html, r"<aside\b.*?</aside>")
    assert aside.index("<h1") < aside.index('id="bascule-barre"')
    assert aside.index('id="bascule-barre"') < aside.index('id="nouvelle"')
    bouton = _balise(aside, r"<button\b[^>]*id=\"bascule-barre\"[^>]*>")
    assert 'aria-controls="barre"' in bouton and "aria-expanded" in bouton
    assert "aria-label" in bouton


def test_un_bouton_d_ouverture_reste_dans_l_entete_quand_la_barre_est_repliee():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    entete = _balise(html, r"<header\b.*?</header>")
    bouton = _balise(entete, r"<button\b[^>]*id=\"ouvrir-barre\"[^>]*>")
    assert 'aria-controls="barre"' in bouton and "aria-expanded" in bouton
    assert "aria-label" in bouton
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    corps = _balise(js, r"function appliquerBarre\(ouverte\) \{.*?\n  \}")
    assert 'basculeBarre.setAttribute("aria-expanded"' in corps
    assert 'ouvrirBarre.setAttribute("aria-expanded"' in corps
    assert 'ouvrirBarre.classList.toggle("hidden", ouverte)' in corps


def test_le_focus_suit_le_repli_et_l_ouverture_de_la_barre():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    repli = _balise(js, r"basculeBarre\.addEventListener\(\"click\".*?\n  \}\);")
    assert "appliquerBarre(false)" in repli and "ouvrirBarre.focus()" in repli
    # Le bouton est masqué tant que la barre est ouverte : il faut l'afficher avant de le focaliser.
    assert repli.index("appliquerBarre(false)") < repli.index("ouvrirBarre.focus()")
    ouverture = _balise(js, r"ouvrirBarre\.addEventListener\(\"click\".*?\n  \}\);")
    assert "appliquerBarre(true)" in ouverture and "basculeBarre.focus()" in ouverture
    fond = _balise(js, r"fondBarre\.addEventListener\(\"click\".*?\n  \}\);")
    assert fond.index("appliquerBarre(false)") < fond.index("ouvrirBarre.focus()")
    echap = _balise(js, r"evt\.key === \"Escape\" && !grandEcran.*?\n    \}")
    assert echap.index("appliquerBarre(false)") < echap.index("ouvrirBarre.focus()")


def test_la_colonne_des_reponses_est_plus_large_que_3xl():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "max-w-3xl" not in html
    messages = _balise(html, r'<div id="messages"[^>]*>')
    formulaire = _balise(html, r"<form\b.*?</form>")
    for zone in (messages, formulaire):
        assert "max-w-4xl" in zone and "w-full" in zone  # reste fluide sur mobile


def test_les_reponses_n_ont_pas_de_bordure():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for modele in ("tpl-message", "tpl-attente", "tpl-erreur"):
        article = _balise(html, rf'<template id="{modele}">.*?</template>')
        bulle = _balise(article, r'<div class="bulle[^"]*"')
        assert not re.search(r"(?<![\w-])border(?![\w-])", bulle), modele
        if modele != "tpl-attente":
            assert "max-w-[90%]" in bulle, modele
    erreur = _balise(html, r'<template id="tpl-erreur">.*?</template>')
    assert "bg-destructive/10" in _balise(erreur, r'<div class="bulle[^"]*"')
    assert "border-transparent" not in js
