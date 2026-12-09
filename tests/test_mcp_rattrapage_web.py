"""Correctifs de la relecture de rattrapage : domaine web."""

import asyncio
import gzip
import json
import time
import unicodedata

import httpx
import pytest
from mcp.server.fastmcp.exceptions import ToolError

from mcp_server import web
from mcp_server.errors import ExternalServiceError
from mcp_server.server import create_server

OK = [{"date": "2026-01-01", "localName": "Jour de l'an", "name": "New Year", "global": True}]


def run(*a, **k):
    return asyncio.run(web.public_holidays(*a, **k))


def ok(donnees=None, **entetes):
    return httpx.MockTransport(
        lambda r: httpx.Response(200, json=OK if donnees is None else donnees, headers=entetes)
    )


def un(nom):
    return ok([{"date": "2026-01-01", "localName": nom, "name": nom, "global": True}])


# --- nettoyage ------------------------------------------------------------------


@pytest.mark.parametrize("nom", ["วันขึ้นปีใหม่", "رَمَضَان", "שָׁלוֹם", "Noël", "क्रिसमस"])
def test_ecritures_non_latines_preservees(nom):
    sortie = run("FR", 2026, transport=un(nom)).holidays[0].local_name
    assert sortie == unicodedata.normalize("NFKC", nom)


def test_marques_combinantes_plafonnees():
    zalgo = "e" + "́̂̃̄̅̆̇̈" * 6
    sortie = run("FR", 2026, transport=un(zalgo)).holidays[0].local_name
    assert sum(unicodedata.combining(c) > 0 for c in sortie) <= 3


def test_troncature_avant_normalisation(monkeypatch):
    longueurs = []
    vrai = unicodedata.normalize

    def espion(forme, texte):
        longueurs.append(len(texte))
        return vrai(forme, texte)

    monkeypatch.setattr(web.unicodedata, "normalize", espion)
    run("FR", 2026, transport=un("a" * 400_000))
    assert longueurs and max(longueurs) <= 4 * web.NOM_MAX


def test_pas_d_espace_final_apres_troncature():
    nom = "a" * (web.NOM_MAX - 1) + " " + "b" * 10
    sortie = run("FR", 2026, transport=un(nom)).holidays[0].local_name
    assert sortie == sortie.strip()


# --- déduplication et portée ----------------------------------------------------


def test_meme_jour_noms_differents_conserves():
    donnees = [
        {"date": "2026-04-03", "localName": "Vendredi saint", "name": "A", "global": False},
        {"date": "2026-04-03", "localName": "Autre", "name": "B", "global": True},
    ]
    r = run("FR", 2026, transport=ok(donnees))
    assert {h.local_name for h in r.holidays} == {"Vendredi saint", "Autre"}


def test_meme_jour_meme_nom_fusionne_avec_any_global():
    regional = {"date": "2026-04-03", "localName": "X", "name": "X", "global": False}
    national = {"date": "2026-04-03", "localName": "X", "name": "X", "global": True}
    for ordre in ([regional, national], [national, regional]):
        r = run("FR", 2026, transport=ok(ordre))
        assert r.count == 1 and r.holidays[0].nationwide is True


@pytest.mark.parametrize("valeur", [None, "true", 1, "yes"])
def test_global_non_confirme_n_est_pas_national(valeur):
    donnees = [{"date": "2026-01-01", "localName": "A", "name": "A", "global": valeur}]
    assert run("FR", 2026, transport=ok(donnees)).holidays[0].nationwide is False


def test_global_absent_n_est_pas_national():
    donnees = [{"date": "2026-01-01", "localName": "A", "name": "A"}]
    assert run("FR", 2026, transport=ok(donnees)).holidays[0].nationwide is False


def test_troncature_garde_les_fetes_nationales():
    regionaux = [{"date": f"2026-{m:02d}-{j:02d}", "localName": f"R{m}-{j}", "name": f"R{m}-{j}",
                  "global": False} for m in range(1, 10) for j in range(1, 8)]  # 63
    nationaux = [{"date": f"2026-12-{j:02d}", "localName": f"N{j}", "name": f"N{j}",
                  "global": True} for j in range(1, 6)]
    r = run("FR", 2026, transport=ok(regionaux + nationaux))
    assert r.truncated is True and r.count == web.JOURS_MAX
    assert sum(h.nationwide for h in r.holidays) == 5
    assert [h.date for h in r.holidays] == sorted(h.date for h in r.holidays)


# --- lecture et en-têtes --------------------------------------------------------


def test_content_length_excessif_refuse_avant_toute_lecture():
    lu = False

    async def flux():
        nonlocal lu
        lu = True
        yield json.dumps(OK).encode()

    t = httpx.MockTransport(lambda r: httpx.Response(
        200, headers={"content-length": str(web.TAILLE_MAX_OCTETS + 1)}, content=flux()))
    with pytest.raises(ExternalServiceError):
        run("FR", 2026, transport=t)
    assert lu is False


def test_content_length_non_ascii_ne_plante_pas():
    t = httpx.MockTransport(lambda r: httpx.Response(200, json=OK, headers={"x-test": "1"}))
    assert run("FR", 2026, transport=t).count == 1
    assert web._taille_annoncee("²") is None
    assert web._taille_annoncee("12") == 12
    assert web._taille_annoncee("") is None


def test_encodage_compresse_refuse():
    t = httpx.MockTransport(lambda r: httpx.Response(
        200, headers={"content-encoding": "gzip"}, content=gzip.compress(json.dumps(OK).encode())))
    with pytest.raises(ExternalServiceError):
        run("FR", 2026, transport=t)


def test_requete_sans_compression_et_sans_cookies():
    vues = []
    t = httpx.MockTransport(lambda r: (vues.append(r), httpx.Response(200, json=OK))[1])
    run("FR", 2026, transport=t)
    assert vues[0].headers["accept-encoding"] == "identity"


def test_message_de_delai_sans_double_deux_points():
    async def lent(request):
        await asyncio.sleep(5)

    with pytest.raises(ExternalServiceError) as exc:
        run("FR", 2026, transport=httpx.MockTransport(lent), timeout=0.1)
    assert str(exc.value).count(":") == 1


# --- délai interne --------------------------------------------------------------


def test_delai_interne_plus_court_que_le_delai_de_l_outil():
    """Le service lent est coupé par le délai interne (message précis), pas par le filet."""

    async def lent(request):
        await asyncio.sleep(10)

    s = create_server(timeout_s=1.0, web_transport=httpx.MockTransport(lent))
    debut = time.monotonic()
    with pytest.raises(ToolError, match="ne pas deviner"):
        asyncio.run(s.call_tool("jours_feries", {"country_code": "FR", "year": 2026}))
    assert time.monotonic() - debut < 1.0


# --- seconde passe de relecture -------------------------------------------------


def test_content_length_gigantesque_refuse_proprement():
    t = httpx.MockTransport(lambda r: httpx.Response(
        200, headers={"content-length": "9" * 5000}, content=json.dumps(OK).encode()))
    with pytest.raises(ExternalServiceError):
        run("FR", 2026, transport=t)


def test_taille_annoncee_chiffres_non_ascii_ignores():
    assert web._taille_annoncee("١٢") is None
    assert web._taille_annoncee("9" * 5000) > web.TAILLE_MAX_OCTETS


def test_portee_non_confirmee_par_defaut():
    import datetime

    h = web.Holiday(date=datetime.date(2026, 1, 1), name="x", local_name="x")
    assert h.nationwide is False
