"""Robustesse de l'agent : délais, pannes d'outils, boucles, réponses invalides, CLI."""

import asyncio
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import anyio
import pytest

from src.agent import __main__ as cli
from src.agent.loop import SYSTEM_PROMPT, Agent, AgentError
from src.agent.tools import McpConnectionError, McpToolset, ToolError
from tests.test_agent import FakeAgent, StubTools, ToolLLM, agent_avec, run


class LentTools(StubTools):
    def __init__(self, nom="a", delai=5.0):
        super().__init__(nom)
        self.delai = delai

    async def call(self, name, arguments):
        self.calls.append(arguments)
        await asyncio.sleep(self.delai)
        return "tard"


class LLMEspion(ToolLLM):
    def create(self, model, messages, tools=None, **kwargs):
        self.kwargs = kwargs
        return super().create(model, messages, tools=tools)


# --- Timeout d'un outil -------------------------------------------------------------------------


def test_outil_trop_lent_donne_un_message_clair_et_la_boucle_continue():
    llm = ToolLLM([("a", {})], "Le service n'a pas répondu, je ne peux pas confirmer.")
    debut = time.perf_counter()
    res = run(agent_avec(llm, LentTools("a"), tool_timeout_s=0.05), "Q")
    assert time.perf_counter() - debut < 2
    retour = llm.calls[1]["messages"][-1]["content"]
    assert "délai de 0.05 s" in retour
    assert res.answer.startswith("Le service n'a pas répondu")
    assert res.trace[0].ok is False


def test_outil_rapide_non_affecte_par_le_delai():
    llm = ToolLLM([("a", {})], "ok")
    res = run(agent_avec(llm, StubTools("a", result="vite"), tool_timeout_s=5), "Q")
    assert res.trace[0].ok is True


@pytest.mark.parametrize("valeur", [0, -1, float("nan")])
def test_delais_invalides_refuses(valeur):
    with pytest.raises(ValueError):
        agent_avec(ToolLLM("x"), StubTools(), tool_timeout_s=valeur)
    with pytest.raises(ValueError):
        agent_avec(ToolLLM("x"), StubTools(), llm_timeout_s=valeur)


def test_delai_transmis_a_l_appel_du_modele():
    llm = LLMEspion("ok")
    run(agent_avec(llm, StubTools(), llm_timeout_s=12), "Q")
    assert llm.kwargs["timeout"] == 12


# --- Pannes d'outils ----------------------------------------------------------------------------


def test_erreur_de_l_outil_mcp_reel_expliquee_au_modele_qui_repond_honnetement():
    async def scenario():
        async with McpToolset.stdio() as mcp:
            llm = ToolLLM(
                [("calculer_frais_expedition", {"zone": 1, "weight_kg": 80})],
                "Au-delà de 50 kg, l'envoi passe en palette sur devis.",
            )
            res = await Agent(llm=llm, model="m", toolsets=[mcp]).run("Colis de 80 kg ?")
            return res, llm

    res, llm = asyncio.run(scenario())
    assert "devis" in llm.calls[1]["messages"][-1]["content"]
    assert res.trace[0].ok is False


def test_connexion_mcp_coupee_en_cours_de_route_ne_plante_pas_l_agent():
    llm = ToolLLM([("a", {})], "Le service est indisponible.", "Réponse suivante")
    agent = agent_avec(llm, StubTools("a", error=anyio.ClosedResourceError()))
    premier = run(agent, "Q1")
    assert premier.answer == "Le service est indisponible."
    assert premier.trace[0].ok is False
    assert run(agent, "Q2", history=premier.messages).answer == "Réponse suivante"


def test_erreur_d_outil_mcp_declaree_est_transmise():
    llm = ToolLLM([("a", {})], "ok")
    run(agent_avec(llm, StubTools("a", error=ToolError("zone inconnue"))), "Q")
    assert "zone inconnue" in llm.calls[1]["messages"][-1]["content"]


# --- Boucles d'appels ---------------------------------------------------------------------------


def test_meme_appel_repete_n_est_pas_reexecute_a_la_troisieme_fois():
    llm = ToolLLM([("a", {"k": 1})], [("a", {"k": 1})], [("a", {"k": 1})], "Je m'arrête là.")
    outil = StubTools("a")
    res = run(agent_avec(llm, outil), "Q")
    assert len(outil.calls) == 2
    assert "déjà" in llm.calls[3]["messages"][-1]["content"]
    assert res.answer == "Je m'arrête là."
    assert [t.ok for t in res.trace] == [True, True, False]


def test_appels_differents_ne_sont_pas_pris_pour_une_boucle():
    llm = ToolLLM([("a", {"k": 1})], [("a", {"k": 2})], [("a", {"k": 3})], "ok")
    outil = StubTools("a")
    run(agent_avec(llm, outil), "Q")
    assert len(outil.calls) == 3


def test_limite_d_etapes_donne_un_message_actionnable():
    llm = ToolLLM(*[[("a", {"i": i})] for i in range(10)])
    with pytest.raises(AgentError, match="reformul|précis"):
        run(agent_avec(llm, StubTools("a"), max_steps=2), "Q")


# --- Réponses invalides du modèle ----------------------------------------------------------------


@pytest.mark.parametrize(
    "reponse",
    [SimpleNamespace(choices=[]), SimpleNamespace(), SimpleNamespace(choices=None)],
)
def test_reponse_du_modele_sans_choix_devient_une_agent_error(reponse):
    class Casse:
        chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: reponse))

    with pytest.raises(AgentError, match="illisible"):
        run(agent_avec(Casse(), StubTools()), "Q")


def test_appel_d_outil_sans_fonction_ou_sans_nom_ne_plante_pas():
    class Bizarre(ToolLLM):
        def create(self, model, messages, tools=None, **kw):
            if not self.calls:
                self.calls.append({})
                appel = SimpleNamespace(
                    id="c", type="function", function=SimpleNamespace(name="", arguments=None)
                )
                msg = SimpleNamespace(content=None, tool_calls=[appel])
                return SimpleNamespace(choices=[SimpleNamespace(message=msg)])
            return super().create(model, messages, tools)

    res = run(agent_avec(Bizarre("ok"), StubTools()), "Q")
    assert res.answer == "ok" and res.trace[0].ok is False


# --- Questions ambiguës et hors sujet ------------------------------------------------------------


def test_consigne_systeme_demande_une_precision_si_la_question_est_ambigue():
    p = SYSTEM_PROMPT.lower()
    assert "ambig" in p and "précision" in p


def test_consigne_systeme_refuse_poliment_le_hors_sujet():
    p = SYSTEM_PROMPT.lower()
    assert "hors sujet" in p and "poli" in p


def test_demande_de_precision_sans_outil_est_rendue_telle_quelle():
    llm = ToolLLM("Pour quel colis ? Pouvez-vous donner le numéro de suivi ?")
    res = run(agent_avec(llm, StubTools()), "Où est mon colis ?")
    assert res.trace == [] and res.answer.endswith("suivi ?")


def test_refus_poli_hors_sujet_sans_outil():
    llm = ToolLLM("Je ne peux répondre qu'aux questions sur TransAlpes.")
    res = run(agent_avec(llm, StubTools()), "Quelle est la capitale du Japon ?")
    assert res.trace == []


# --- CLI ------------------------------------------------------------------------------------------


def test_cli_exception_inattendue_n_arrete_pas_la_session(capsys, tmp_path):
    agent = FakeAgent(RuntimeError("boum /etc/passwd"), "Réponse 2")
    entrees = iter(["Q1", "Q2"])

    def lire(_prompt=""):
        try:
            return next(entrees)
        except StopIteration:
            raise EOFError from None

    @asynccontextmanager
    async def fabrique(settings, on_trace):
        yield agent

    env = tmp_path / ".env"
    env.write_text("OPENROUTER_API_KEY=cle-de-test\n")
    code = cli.main([], agent_factory=fabrique, input_fn=lire, env_file=str(env))
    sortie = capsys.readouterr()
    assert code == 0
    assert "Réponse 2" in sortie.out
    # Le détail va dans les logs (JSON) ; le message affiché à l'utilisateur n'en porte aucun.
    message = sortie.err.strip().splitlines()[-1]
    assert "inattendue" in message and "passwd" not in message


def test_appel_d_outil_sans_fonction_ne_plante_pas():
    class SansFonction(ToolLLM):
        def create(self, model, messages, tools=None, **kw):
            if not self.calls:
                self.calls.append({})
                appel = SimpleNamespace(id=None, type="function", function=None)
                msg = SimpleNamespace(content=None, tool_calls=[appel])
                return SimpleNamespace(choices=[SimpleNamespace(message=msg)])
            return super().create(model, messages, tools)

    res = run(agent_avec(SansFonction("ok"), StubTools()), "Q")
    assert res.answer == "ok" and res.trace[0].ok is False


def test_appels_d_outils_non_iterables_donnent_une_agent_error():
    class Casse:
        msg = SimpleNamespace(content=None, tool_calls=42)
        reponse = SimpleNamespace(choices=[SimpleNamespace(message=msg)])
        chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: Casse.reponse))

    with pytest.raises(AgentError, match="illisibles"):
        run(agent_avec(Casse(), StubTools()), "Q")


def test_modele_qui_ne_repond_pas_dans_le_delai_donne_une_agent_error():
    class Muet:
        def create(self, **kw):
            time.sleep(1)

        chat = None

    muet = Muet()
    muet.chat = SimpleNamespace(completions=muet)
    agent = agent_avec(muet, StubTools(), llm_timeout_s=0.05)

    async def mesurer():
        debut = time.perf_counter()
        with pytest.raises(AgentError, match="pas répondu"):
            await agent.run("Q")
        return time.perf_counter() - debut

    # Le thread de l'appel finit seul : l'agent, lui, a rendu la main bien avant.
    assert asyncio.run(mesurer()) < 0.5


@pytest.mark.parametrize("erreur", [McpConnectionError("serveur MCP : panne"), OSError("index")])
def test_cli_panne_au_demarrage_donne_un_message_et_le_code_1(erreur, capsys, tmp_path):
    @asynccontextmanager
    async def fabrique(settings, on_trace):
        raise erreur
        yield

    env = tmp_path / ".env"
    env.write_text("OPENROUTER_API_KEY=cle-de-test\n")
    code = cli.main([], agent_factory=fabrique, input_fn=lambda _p="": "", env_file=str(env))
    assert code == 1
    assert "erreur" in capsys.readouterr().err


def test_cli_ctrl_c_au_prompt_termine_proprement(capsys, tmp_path):
    def interrompu(_p=""):
        raise KeyboardInterrupt

    @asynccontextmanager
    async def fabrique(settings, on_trace):
        yield FakeAgent()

    env = tmp_path / ".env"
    env.write_text("OPENROUTER_API_KEY=cle-de-test\n")
    assert cli.main([], agent_factory=fabrique, input_fn=interrompu, env_file=str(env)) == 0
