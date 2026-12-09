import json
import logging

from src.logging_setup import configure_logging, get_request_id, request_context


def _derniere_ligne(capsys) -> dict:
    sortie = capsys.readouterr().err.strip().splitlines()
    return json.loads(sortie[-1])


def test_log_est_du_json_valide(capsys):
    configure_logging("INFO")
    logging.getLogger("test").info("bonjour")
    ligne = _derniere_ligne(capsys)
    assert ligne["message"] == "bonjour"
    assert ligne["level"] == "INFO"
    assert ligne["logger"] == "test"
    assert "timestamp" in ligne


def test_identifiant_de_requete_dans_le_contexte(capsys):
    configure_logging("INFO")
    with request_context() as rid:
        assert get_request_id() == rid
        logging.getLogger("test").info("dans le contexte")
    ligne = _derniere_ligne(capsys)
    assert ligne["request_id"] == rid
    assert len(rid) >= 8


def test_identifiant_fourni_est_conserve(capsys):
    configure_logging("INFO")
    with request_context("req-abc"):
        logging.getLogger("test").info("x")
    assert _derniere_ligne(capsys)["request_id"] == "req-abc"


def test_hors_contexte_pas_d_identifiant(capsys):
    configure_logging("INFO")
    logging.getLogger("test").info("seul")
    assert _derniere_ligne(capsys)["request_id"] is None
    assert get_request_id() is None


def test_champs_supplementaires_et_exception(capsys):
    configure_logging("INFO")
    log = logging.getLogger("test")
    log.info("outil", extra={"tool": "tarif", "duration_ms": 12})
    ligne = _derniere_ligne(capsys)
    assert ligne["tool"] == "tarif"
    assert ligne["duration_ms"] == 12
    try:
        raise ValueError("boom")
    except ValueError:
        log.exception("échec")
    assert "ValueError" in _derniere_ligne(capsys)["exception"]


def test_niveau_respecte(capsys):
    configure_logging("WARNING")
    logging.getLogger("test").info("ignoré")
    assert capsys.readouterr().err == ""


def test_configure_logging_est_idempotent(capsys):
    configure_logging("INFO")
    configure_logging("INFO")
    logging.getLogger("test").info("une fois")
    assert len(capsys.readouterr().err.strip().splitlines()) == 1
