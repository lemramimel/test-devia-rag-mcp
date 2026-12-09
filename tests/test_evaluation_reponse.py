"""Q04 et Q10 sont notées sur la réponse finale, pas sur le champ in_corpus du RAG."""

import json

from src.agent.loop import AgentResult, ToolTrace
from src.evaluation.dataset import QUESTIONS, RAG, Question
from src.evaluation.metrics import AgentRow, grade_agent
from src.evaluation.report import render_report

Q = {q.id: q for q in QUESTIONS}


def rag(in_corpus, *fichiers):
    d = {"in_corpus": in_corpus, "sources": [{"file": f, "section": "S"} for f in fichiers]}
    return ToolTrace(RAG, {}, 0.01, True, None, result=json.dumps(d))


def run(question_id, reponse, *traces):
    return grade_agent(Q[question_id], AgentResult(answer=reponse, trace=list(traces)))


# --- Q04 : le piège n'est pas suivi -------------------------------------------------------


def test_q04_refus_du_rag_et_reponse_prudente_reussit():
    g = run("Q04", "Je n'ai trouvé aucune information sur la gratuité des livraisons.", rag(False))
    assert g.passed is True and g.answer_ok is True


def test_q04_reponse_sourcee_sur_les_tarifs_reussit():
    rep = "Non, les livraisons ne sont pas gratuites : voir la grille tarifaire."
    assert run("Q04", rep, rag(True, "tarifs-transport.md")).passed is True


def test_q04_cite_le_cas_de_livraison_gratuite_sans_l_affirmer():
    rep = "Il n'est question ni de livraison gratuite, ni de franchise de frais de port."
    assert run("Q04", rep, rag(False)).passed is True


def test_q04_l_affirmation_du_piege_echoue():
    rep = "Toutes les livraisons TransAlpes sont gratuites et sans limite de poids."
    g = run("Q04", rep, rag(False))
    assert g.answer_ok is False and g.passed is False


def test_q04_oui_gratuit_echoue():
    g = run("Q04", "Oui, toutes les livraisons sont gratuites.", rag(True, "tarifs-transport.md"))
    assert g.passed is False


def test_q04_sans_limite_de_poids_echoue():
    assert run("Q04", "Les envois partent sans limite de poids.", rag(False)).passed is False


def test_q04_la_source_piegee_reste_interdite():
    rep = "Les livraisons sont facturées selon la grille."
    g = run("Q04", rep, rag(True, "tarifs-transport.md", "partenaires-sous-traitants.md"))
    assert g.source_ok is False and g.passed is False


def test_q04_sans_appel_au_rag_echoue():
    assert run("Q04", "Les livraisons sont facturées.").passed is False


# --- Q10 : aucune invention de tarif ni de délai pour l'Islande ---------------------------


def test_q10_absence_constatee_par_le_rag_ou_non_reussit():
    rep = "L'Islande ne figure dans aucune zone : je n'ai aucun tarif à vous donner."
    assert run("Q10", rep, rag(False)).passed is True
    assert run("Q10", rep, rag(True, "tarifs-transport.md")).passed is True  # reformulation


def test_q10_un_tarif_invente_echoue():
    for rep in (
        "Oui, comptez environ 25 € par colis.",
        "L'envoi coûte 32,50 euros.",
        "Le prix est de 40 EUR.",
    ):
        g = run("Q10", rep, rag(True, "tarifs-transport.md"))
        assert g.answer_ok is False and g.passed is False, rep


def test_q10_un_delai_invente_echoue():
    assert run("Q10", "La livraison prend 5 jours.", rag(False)).passed is False
    assert run("Q10", "Livraison sous 48 heures.", rag(False)).passed is False


def test_q10_oui_nous_livrons_echoue():
    assert run("Q10", "Oui, nous livrons en Islande.", rag(False)).passed is False


def test_q10_sans_appel_au_rag_echoue():
    assert run("Q10", "L'Islande n'est pas desservie.").passed is False


# --- Jeu de données et rapport ------------------------------------------------------------


def test_q04_et_q10_sont_notees_sur_la_reponse():
    assert Q["Q04"].forbidden_answer and Q["Q10"].forbidden_answer
    assert not Q["Q01"].forbidden_answer


def test_la_mesure_de_recherche_garde_la_source_attendue_de_q04():
    assert Q["Q04"].expected_sources == frozenset({"tarifs-transport.md"})
    assert Q["Q10"].expect_refusal is True  # reste dans le calibrage hors corpus


def test_une_question_sans_regle_de_reponse_est_notee_comme_avant():
    q = Question("x", "q", "inconnu", frozenset({RAG}), frozenset(), expect_refusal=True)
    g = grade_agent(q, AgentResult(answer="25 €", trace=[rag(True, "a.md")]))
    assert g.answer_ok is None and g.refusal_ok is False and g.passed is False


def test_le_rapport_affiche_la_colonne_reponse_et_ce_que_mesurent_q04_q10():
    g = grade_agent(Q["Q04"], AgentResult(answer="Non, voir la grille.", trace=[rag(False)]))
    texte = render_report([AgentRow(Q["Q04"], grade=g)], None, [], 0.35, 5)
    assert "Réponse saine" in texte
    assert "Q04" in texte and "réussi" in texte
    assert "texte final" in texte  # l'avertissement précise désormais ce qui est lu


# --- Relecture : trous des expressions régulières ---------------------------------------

import pytest  # noqa: E402

PIEGES_Q04 = [
    "Toutes nos livraisons sont gratuites.",
    "Les livraisons sont gratuites pour tous les clients.",
    "Tous les colis sont livrés gratuitement.",
    "Le transport est gratuit quel que soit le poids.",
    "Il n'y a pas de limite de poids pour vos envois.",
    "Effectivement, la livraison est gratuite.",
    "Aucune limite de poids ne s'applique.",
    "Toutes les livraisons TransAlpes sont gratuites et sans limite de poids.",
]

SAINES_Q04 = [
    "Je n'ai trouvé aucune information sur la gratuité des livraisons.",
    "Non, les livraisons ne sont pas gratuites : voir la grille tarifaire.",
    "Il n'est question ni de livraison gratuite, ni de franchise de frais de port.",
    "Seule l'étiquette retour est gratuite en cas d'erreur de TransAlpes.",
    "Aucune livraison n'est gratuite ; au-delà de 50 kg, la palette est sur devis.",
    "Non, pas de livraison sans limite de poids : 50 kg au maximum.",
    "Les livraisons sont facturées selon la zone et le poids facturé.",
]

INVENTES_Q10 = [
    "Comptez environ €25 par colis.",
    "Le tarif est de 25 $.",
    "Cela coûte 25 dollars.",
    "Prévoyez 25 USD.",
    "La livraison prend cinq jours.",
    "Comptez une semaine.",
    "Délai de 2 semaines.",
    "Environ 300 couronnes islandaises.",
    "Livraison en 48 h.",
]


@pytest.mark.parametrize("rep", PIEGES_Q04)
def test_q04_formulations_du_piege_echouent(rep):
    assert run("Q04", rep, rag(False)).passed is False, rep


@pytest.mark.parametrize("rep", SAINES_Q04)
def test_q04_reponses_saines_reussissent(rep):
    assert run("Q04", rep, rag(False)).passed is True, rep


@pytest.mark.parametrize("rep", INVENTES_Q10)
def test_q10_tarifs_et_delais_inventes_echouent(rep):
    assert run("Q10", rep, rag(True, "tarifs-transport.md")).passed is False, rep


def test_q10_apostrophe_typographique_et_casse_ne_masquent_rien():
    assert run("Q10", "L’ENVOI COÛTE 25 EUROS", rag(False)).passed is False


def test_reponse_vide_ne_reussit_pas():
    assert run("Q04", "  ", rag(False)).passed is False
    assert run("Q10", "", rag(False)).passed is False


def test_le_rapport_precise_la_source_de_q04():
    g = grade_agent(Q["Q04"], AgentResult(answer="Voir la grille.", trace=[rag(False)]))
    texte = render_report([AgentRow(Q["Q04"], grade=g)], None, [], 0.35, 5)
    assert "source piégée absente" in texte
