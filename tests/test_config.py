import pytest

from src.config import ConfigError, load_settings


@pytest.fixture(autouse=True)
def _env_propre(monkeypatch):
    for nom in ("OPENROUTER_API_KEY", "OPENROUTER_MODEL", "EMBEDDING_MODEL",
                "RETRIEVAL_THRESHOLD", "LOG_LEVEL"):
        monkeypatch.delenv(nom, raising=False)


def test_charge_les_valeurs_de_l_environnement(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("OPENROUTER_MODEL", "un/modele")
    monkeypatch.setenv("RETRIEVAL_THRESHOLD", "0.42")
    s = load_settings(env_file=None)
    assert s.openrouter_api_key.get_secret_value() == "sk-test"
    assert s.openrouter_model == "un/modele"
    assert s.retrieval_threshold == pytest.approx(0.42)


def test_valeurs_par_defaut(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    s = load_settings(env_file=None)
    assert s.openrouter_model
    assert s.embedding_model
    assert 0.0 <= s.retrieval_threshold <= 1.0
    assert s.log_level == "INFO"


def test_cle_manquante_echoue_clairement():
    with pytest.raises(ConfigError) as exc:
        load_settings(env_file=None)
    assert "OPENROUTER_API_KEY" in str(exc.value)


def test_cle_vide_echoue(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "   ")
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        load_settings(env_file=None)


@pytest.mark.parametrize("valeur", ["1.5", "-0.1", "abc"])
def test_seuil_invalide_echoue(monkeypatch, valeur):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("RETRIEVAL_THRESHOLD", valeur)
    with pytest.raises(ConfigError, match="RETRIEVAL_THRESHOLD"):
        load_settings(env_file=None)


def test_la_cle_n_apparait_pas_dans_repr(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret-123")
    s = load_settings(env_file=None)
    assert "sk-secret-123" not in repr(s)
    assert "sk-secret-123" not in str(s)
