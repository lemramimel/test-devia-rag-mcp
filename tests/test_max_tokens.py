"""Plafond de jetons de sortie : évite le 402 d'OpenRouter (réserve du coût maximal)."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from src.agent.loop import Agent, AgentError
from src.config import ConfigError, load_settings
from src.rag.answer import RagAnswerer
from src.rag.errors import RagError
from tests.test_agent import StubTools
from tests.test_answer import CITATION, FauxRetriever, _hit


class LLM:
    """Client de chat qui enregistre les arguments et fixe le motif d'arrêt."""

    def __init__(self, contenu, finish_reason="stop"):
        self.contenu = contenu
        self.finish_reason = finish_reason
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content=self.contenu, tool_calls=None)
        choix = SimpleNamespace(message=message, finish_reason=self.finish_reason)
        return SimpleNamespace(choices=[choix])


REPONSE = json.dumps({"in_corpus": True, "answer": f"Sous sept jours {CITATION}."})


def _rag(llm, **kw):
    retriever = FauxRetriever([_hit(file="livraison.md", section="Livraison › Dommages")])
    return RagAnswerer(retriever, llm, model="t/m", threshold=0.3, top_k=3, **kw)


def _agent(llm, **kw):
    return Agent(llm=llm, model="t/m", toolsets=[StubTools()], **kw)


@pytest.fixture(autouse=True)
def _env_propre(monkeypatch):
    monkeypatch.delenv("MAX_TOKENS", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")


# --- Configuration -------------------------------------------------------------------


def test_defaut_2000_sans_variable():
    assert load_settings(env_file=None).max_tokens == 2000


def test_variable_d_environnement(monkeypatch):
    monkeypatch.setenv("MAX_TOKENS", "500")
    assert load_settings(env_file=None).max_tokens == 500


@pytest.mark.parametrize("valeur", ["0", "-5", "abc"])
def test_valeur_invalide_refusee(monkeypatch, valeur):
    monkeypatch.setenv("MAX_TOKENS", valeur)
    with pytest.raises(ConfigError, match="MAX_TOKENS"):
        load_settings(env_file=None)


# --- Transmission aux appels ---------------------------------------------------------


def test_le_rag_transmet_max_tokens_par_defaut():
    llm = LLM(REPONSE)
    _rag(llm).answer("Dommages ?")
    assert llm.calls[0]["max_tokens"] == 2000


def test_le_rag_transmet_la_valeur_configuree():
    llm = LLM(REPONSE)
    _rag(llm, max_tokens=300).answer("Dommages ?")
    assert llm.calls[0]["max_tokens"] == 300


def test_l_agent_transmet_max_tokens_par_defaut():
    llm = LLM("Bonjour")
    asyncio.run(_agent(llm).run("Salut"))
    assert llm.calls[0]["max_tokens"] == 2000


def test_l_agent_transmet_la_valeur_configuree():
    llm = LLM("Bonjour")
    asyncio.run(_agent(llm, max_tokens=300).run("Salut"))
    assert llm.calls[0]["max_tokens"] == 300


@pytest.mark.parametrize("valeur", [0, -1])
def test_max_tokens_non_positif_refuse(valeur):
    with pytest.raises(ValueError, match="max_tokens"):
        _agent(LLM("x"), max_tokens=valeur)
    with pytest.raises(ValueError, match="max_tokens"):
        _rag(LLM("x"), max_tokens=valeur)


# --- Réponse tronquée ----------------------------------------------------------------


def test_reponse_rag_tronquee_donne_une_erreur_claire_sans_nouvel_essai():
    llm = LLM(REPONSE[:20], finish_reason="length")
    with pytest.raises(RagError, match="tronquée"):
        _rag(llm).answer("Dommages ?")
    assert len(llm.calls) == 1


def test_reponse_agent_tronquee_donne_une_erreur_claire():
    llm = LLM("Le supplément est de", finish_reason="length")
    with pytest.raises(AgentError, match="tronquée"):
        asyncio.run(_agent(llm).run("Salut"))
