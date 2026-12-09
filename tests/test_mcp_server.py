"""Serveur MCP : outils exposés, schémas, erreurs renvoyées au LLM, timeout, lancement."""

import asyncio
import json
import subprocess
import sys
import time

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from mcp_server import pricing
from mcp_server.server import create_server

OUTILS = {
    "calculer_frais_expedition",
    "appliquer_remise",
    "convertir_devise",
    "statut_commande",
    "commandes_en_retard",
    "rechercher_commandes_client",
    "jours_feries",
}


def call(server, name, args):
    return asyncio.run(server.call_tool(name, args))


def payload(result) -> dict:
    contenu = result[0] if isinstance(result, tuple) else result
    return json.loads(contenu[0].text)


def test_outils_exposes_avec_descriptions():
    server = create_server()
    outils = asyncio.run(server.list_tools())
    assert {t.name for t in outils} == OUTILS
    for t in outils:
        assert len(t.description or "") > 30
        for nom, prop in t.inputSchema["properties"].items():
            assert prop.get("description"), f"{t.name}.{nom} sans description"


def test_appel_nominal_renvoie_le_detail():
    r = payload(call(create_server(), "calculer_frais_expedition", {"zone": 1, "weight_kg": 8}))
    assert r["total_ht_eur"] in (9.66, "9.66")


def test_remise_et_devise_via_le_serveur():
    s = create_server()
    r = payload(call(s, "appliquer_remise", {"amount_eur": 8.9, "percent": 20}))
    assert r["final_eur"] in (7.12, "7.12")
    c = payload(call(s, "convertir_devise", {"amount": 100, "from_currency": "EUR",
                                             "to_currency": "CHF"}))
    assert c["converted"] in (94.0, "94.00")


def test_erreur_metier_explicite():
    with pytest.raises(ToolError, match="devis"):
        call(create_server(), "calculer_frais_expedition", {"zone": 1, "weight_kg": 80})


def test_erreur_de_schema_explicite():
    with pytest.raises(ToolError):
        call(create_server(), "calculer_frais_expedition", {"zone": 9, "weight_kg": 8})


def test_erreur_interne_ne_fuit_pas_la_trace(monkeypatch):
    def boom(**_):
        raise RuntimeError("secret interne /etc/passwd")

    monkeypatch.setattr(pricing, "apply_discount", boom)
    with pytest.raises(ToolError) as exc:
        call(create_server(), "appliquer_remise", {"amount_eur": 1, "percent": 1})
    assert "passwd" not in str(exc.value)
    assert "appliquer_remise" in str(exc.value)


def test_timeout_par_outil(monkeypatch):
    def lent(**_):
        time.sleep(1)

    monkeypatch.setattr(pricing, "convert_currency", lent)
    server = create_server(timeout_s=0.1)
    debut = time.monotonic()
    with pytest.raises(ToolError, match="délai"):
        call(server, "convertir_devise",
             {"amount": 1, "from_currency": "EUR", "to_currency": "CHF"})
    assert time.monotonic() - debut < 0.9


def test_timeout_configurable_par_variable_d_environnement(monkeypatch):
    monkeypatch.setenv("MCP_TOOL_TIMEOUT_S", "0.1")
    monkeypatch.setattr(pricing, "convert_currency", lambda **_: time.sleep(1))
    with pytest.raises(ToolError, match="délai"):
        call(create_server(), "convertir_devise",
             {"amount": 1, "from_currency": "EUR", "to_currency": "CHF"})


def test_timeout_invalide_refuse(monkeypatch):
    monkeypatch.setenv("MCP_TOOL_TIMEOUT_S", "abc")
    with pytest.raises(ValueError, match="MCP_TOOL_TIMEOUT_S"):
        create_server()


def test_lancement_seul_sans_cle_openrouter(tmp_path):
    """`python -m mcp_server` démarre et répond à `initialize` sans aucune configuration."""
    requete = json.dumps({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                   "clientInfo": {"name": "t", "version": "0"}},
    })
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(__import__("pathlib").Path.cwd())}
    p = subprocess.run([sys.executable, "-m", "mcp_server"], input=requete + "\n",
                       capture_output=True, text=True, timeout=20, env=env, cwd=tmp_path)
    premiere = json.loads(p.stdout.splitlines()[0])
    assert premiere["result"]["serverInfo"]["name"]
