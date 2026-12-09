"""Rendu Markdown minimal : le serveur produit des blocs, la page ne construit que des nœuds DOM."""

import json
import re
from pathlib import Path

import pytest

from src.web.markdown import parse

STATIC = Path(__file__).resolve().parents[1] / "src" / "web" / "static"


def p(*inline):
    return {"type": "p", "inline": list(inline)}


def t(v):
    return {"t": "text", "v": v}


def test_texte_simple_un_paragraphe():
    assert parse("Bonjour") == [p(t("Bonjour"))]


def test_texte_vide_ou_blanc_sans_bloc():
    assert parse("") == [] and parse("  \n\n ") == []


def test_le_gras_n_affiche_plus_les_etoiles():
    assert parse("Les **règles** et **tarifs**") == [
        p(t("Les "), {"t": "b", "v": "règles"}, t(" et "), {"t": "b", "v": "tarifs"})
    ]


def test_italique_code_en_ligne_et_lien():
    blocs = parse("*vite*, `x = 1` et [doc](https://exemple.fr/a)")
    assert blocs == [
        p(
            {"t": "i", "v": "vite"},
            t(", "),
            {"t": "code", "v": "x = 1"},
            t(" et "),
            {"t": "a", "v": "doc", "href": "https://exemple.fr/a"},
        )
    ]


def test_liste_a_puces_avec_gras():
    texte = "- **Les règles** : livraison\n- **Les tarifs** : calcul\n* autre puce"
    assert parse(texte) == [
        {
            "type": "ul",
            "items": [
                [{"t": "b", "v": "Les règles"}, t(" : livraison")],
                [{"t": "b", "v": "Les tarifs"}, t(" : calcul")],
                [t("autre puce")],
            ],
        }
    ]


def test_liste_numerotee():
    assert parse("1. un\n2) deux") == [{"type": "ol", "items": [[t("un")], [t("deux")]]}]


def test_paragraphe_puis_liste_puis_paragraphe():
    blocs = parse("Intro :\n\n- a\n- b\n\nFin.")
    assert [b["type"] for b in blocs] == ["p", "ul", "p"]


def test_titre_devient_un_bloc_titre_sans_diese():
    assert parse("## Délais") == [{"type": "h", "inline": [t("Délais")]}]


def test_bloc_de_code_garde_son_contenu_tel_quel():
    blocs = parse("Avant\n```python\n**pas gras**\n<b>x</b>\n```\nAprès")
    assert blocs[1] == {"type": "code", "text": "**pas gras**\n<b>x</b>"}
    assert [b["type"] for b in blocs] == ["p", "code", "p"]


def test_bloc_de_code_non_ferme_est_garde():
    assert parse("```\nabc") == [{"type": "code", "text": "abc"}]


def test_retours_a_la_ligne_conserves_dans_un_paragraphe():
    assert parse("ligne 1\nligne 2") == [p(t("ligne 1\nligne 2"))]


def test_les_citations_entre_crochets_restent_du_texte():
    citation = "[livraison.md › Livraison › Dommages]"
    assert parse(f"Sous 48 h {citation}.") == [p(t(f"Sous 48 h {citation}."))]


def test_les_underscores_des_noms_de_fichiers_ne_font_pas_d_italique():
    assert parse("voir tarifs_transport_v2.md") == [p(t("voir tarifs_transport_v2.md"))]


def test_multiplication_et_etoiles_isolees_restent_du_texte():
    assert parse("5 * 3 = 15 et 2 * 4") == [p(t("5 * 3 = 15 et 2 * 4"))]


@pytest.mark.parametrize(
    "href",
    [
        "javascript:alert(1)",
        "JaVaScRiPt:alert(1)",
        "data:text/html,<b>x",
        "//evil.example",
        "/rel",
        "vbscript:x",
    ],
)
def test_les_liens_dangereux_deviennent_du_texte(href):
    blocs = parse(f"[clic]({href})")
    assert blocs == [p(t("clic"))]
    assert href not in json.dumps(blocs)


@pytest.mark.parametrize("href", ["http://a.fr", "https://a.fr/x?y=1", "mailto:a@b.fr"])
def test_liens_http_https_et_mailto_acceptes(href):
    assert parse(f"[ok]({href})")[0]["inline"][0]["href"] == href


def test_le_html_est_garde_comme_texte_litteral():
    blocs = parse("<img src=x onerror=alert(1)> <script>x</script>")
    assert blocs == [p(t("<img src=x onerror=alert(1)> <script>x</script>"))]


def test_entrees_pathologiques_sans_planter_ni_exploser():
    for texte in ("*" * 5000, "**" * 5000, "[" * 5000, "- " * 5000, "`" * 5001, "[a](" * 2000):
        blocs = parse(texte)
        assert isinstance(blocs, list) and 0 < len(blocs) <= 500


def test_borne_du_nombre_de_blocs():
    assert len(parse("\n\n".join(["x"] * 5000))) <= 500


# --- Intégration : API et page -----------------------------------------------------------


def test_l_api_renvoie_les_blocs_en_plus_du_texte(monkeypatch):
    from contextlib import asynccontextmanager

    from starlette.testclient import TestClient

    from src.agent.loop import AgentResult
    from src.config import load_settings
    from src.web.app import create_app

    class Agent:
        async def run(self, question, history=None):
            return AgentResult(answer="- **A** : b")

    @asynccontextmanager
    async def fabrique(settings, on_trace):
        yield Agent()

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    app = create_app(load_settings(env_file=None), fabrique, extra_hosts=["testserver"])
    with TestClient(app) as c:
        corps = c.post("/api/chat", json={"question": "q", "conversation_id": "s-0001-xxxx"}).json()
    assert corps["answer"] == "- **A** : b"
    assert corps["blocks"][0]["type"] == "ul"
    assert corps["blocks"][0]["items"][0][0] == {"t": "b", "v": "A"}


def test_la_page_construit_les_blocs_sans_html_brut():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "blocks" in js and "createElement" in js
    assert "innerHTML" not in js and "javascript:" not in js
    assert "LIEN_SUR" in js  # le navigateur revalide les liens reçus


# --- Mise en page : en-tête pleine largeur, défilement à droite, barre discrète ---------------


def test_l_entete_est_hors_de_la_colonne_centree():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    entete = re.search(r"<header\b[^>]*>", html).group(0)
    assert "max-w-" not in entete and "w-full" in entete
    avant = html[: html.index("<header")]
    assert "max-w-4xl" not in avant  # aucun conteneur étroit ne l'enveloppe


def test_le_defilement_est_sur_un_conteneur_pleine_largeur():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    main = re.search(r"<main\b[^>]*>", html).group(0)
    assert "overflow-y-auto" in main and "max-w-" not in main
    messages = re.search(r'<div id="messages"[^>]*>', html).group(0)
    assert "max-w-4xl" in messages and "overflow-y-auto" not in messages


def test_barre_de_defilement_fine_et_discrete():
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert "scrollbar-width:thin" in css.replace(" ", "")
    assert "scrollbar-color" in css
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert 'getElementById("defilement")' in js and "defilement.scrollTop" in js


# --- Seconde relecture : listes, coût, fidélité --------------------------------------------


def test_liste_numerotee_aeree_reste_une_seule_liste():
    assert parse("1. a\n\n2. b\n\n3. c") == [
        {"type": "ol", "items": [[t("a")], [t("b")], [t("c")]]}
    ]


def test_le_numero_de_depart_est_conserve():
    assert parse("3. x\n4. y") == [{"type": "ol", "items": [[t("x")], [t("y")]], "start": 3}]


def test_une_liste_a_puces_aeree_reste_une_seule_liste():
    assert [b["type"] for b in parse("- a\n\n- b")] == ["ul"]


def test_un_paragraphe_apres_une_ligne_vide_ferme_la_liste():
    assert [b["type"] for b in parse("- a\n\nTexte\n\n- b")] == ["ul", "p", "ul"]


def test_ligne_de_suite_dans_un_item():
    assert parse("- a\n  suite") == [{"type": "ul", "items": [[t("a\nsuite")]]}]


def test_une_ligne_de_suite_est_lue_comme_dans_un_paragraphe():
    # Les marqueurs ne traversent pas les lignes : même lecture dans un item et un paragraphe.
    assert parse("- **a\n  b**") == [{"type": "ul", "items": [[t("**a\nb**")]]}]
    assert parse("**a\nb**") == [p(t("**a\nb**"))]


def test_chaque_element_n_est_analyse_qu_une_fois(monkeypatch):
    import src.web.markdown as md

    appels = []
    reel = md._inline
    monkeypatch.setattr(md, "_inline", lambda texte: appels.append(texte) or reel(texte))
    md.parse("- a\n" + "  x\n" * 3000)
    assert len(appels) == 1  # pas une analyse par ligne de suite
    appels.clear()
    md.parse("\n".join(f"- item {i}\n  suite" for i in range(200)))
    assert len(appels) == 200


def test_entrees_hostiles_restent_rapides_sans_seuil_fragile():
    import time

    for texte in ("- a\n" + "  *b\n" * 5000, "[" * 100_000, "*" * 100_000, "[a](" * 20_000):
        debut = time.perf_counter()
        parse(texte)
        assert time.perf_counter() - debut < 2.0  # garde-fou contre un coût explosif seulement


def test_cas_limites_des_listes():
    assert parse("0. a")[0]["start"] == 0
    assert [b["type"] for b in parse("- a\n  - b\n1. c")] == ["ul", "ol"]
    assert parse("1. a\n\n   texte") == [{"type": "ol", "items": [[t("a\ntexte")]]}]
    assert parse("10000. a")[0]["type"] == "p"  # numéro trop long : texte littéral
    assert parse("- ")[0]["type"] in ("ul", "p")  # item vide : sans erreur


def test_la_troncature_par_les_fermetures_finales_est_signalee():
    from src.web.markdown import TRONQUE

    blocs = parse("\n\n".join(["x"] * 498) + "\n\ny\n# T")
    assert any(b.get("inline") == [t("T")] for b in blocs) or blocs[-1] == p(t(TRONQUE))


def test_une_reponse_trop_longue_est_signalee_pas_coupee_en_silence():
    from src.web.markdown import MAX_BLOCS, MAX_CARACTERES, TRONQUE

    for texte in ("x" * (MAX_CARACTERES + 1), "\n\n".join(["x"] * 2000)):
        blocs = parse(texte)
        assert len(blocs) <= MAX_BLOCS
        assert blocs[-1] == p(t(TRONQUE))
    assert TRONQUE not in json.dumps(parse("court"))


@pytest.mark.parametrize(
    "href",
    [
        "http://a.fr/" + chr(0),
        "http://a.fr/" + chr(0x1B),
        "http://a.fr/" + chr(0x7F),
        "https://a.fr/" + chr(0x202E) + "evil",
        "http://a.fr/" + chr(0x2066) + "x",
        "http://a.fr/" + chr(0x200E),
        "http://a.fr/" + chr(0x200B),
        "http://a.fr/" + chr(0xFEFF),
    ],
)
def test_caracteres_de_controle_et_bidi_refuses_dans_les_liens(href):
    # Le jeton lien se forme (aucun espace) : c'est bien la liste blanche qui le refuse.
    assert parse(f"[x]({href})") == [p(t("x"))]


def test_la_page_gere_les_blocs_vides_ou_inconnus():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "blocs.length === 0" in js and "noeuds || []" in js


def test_le_conteneur_de_defilement_est_accessible_au_clavier():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert re.search(r'<main id="defilement"[^>]*tabindex="0"[^>]*aria-label="Messages"', html)
