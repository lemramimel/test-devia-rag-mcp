from pathlib import Path

import pytest
from dotenv import dotenv_values

from src.config import ConfigError, load_settings


@pytest.fixture(autouse=True)
def _env_propre(monkeypatch):
    for nom in (
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
        "EMBEDDING_MODEL",
        "RETRIEVAL_THRESHOLD",
        "LOG_LEVEL",
        "WEB_DB_PATH",
    ):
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


@pytest.mark.parametrize("valeur", ["0", "0.0", "1", "1.0"])
def test_bornes_du_seuil_acceptees(monkeypatch, valeur):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("RETRIEVAL_THRESHOLD", valeur)
    assert 0.0 <= load_settings(env_file=None).retrieval_threshold <= 1.0


def test_niveau_de_log_en_minuscules_accepte(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    assert load_settings(env_file=None).log_level == "DEBUG"


def test_niveau_de_log_invalide_echoue(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("LOG_LEVEL", "verbose")
    with pytest.raises(ConfigError, match="LOG_LEVEL"):
        load_settings(env_file=None)


def test_message_d_erreur_sans_prefixe_pydantic(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("RETRIEVAL_THRESHOLD", "1.5")
    with pytest.raises(ConfigError) as exc:
        load_settings(env_file=None)
    assert "Value error" not in str(exc.value)


def test_lecture_du_fichier_env(tmp_path):
    fichier = tmp_path / ".env"
    fichier.write_text("OPENROUTER_API_KEY=sk-fichier\nOPENROUTER_MODEL=depuis/fichier\n")
    s = load_settings(env_file=str(fichier))
    assert s.openrouter_api_key.get_secret_value() == "sk-fichier"
    assert s.openrouter_model == "depuis/fichier"


def test_env_example_synchronise_avec_settings():
    from pathlib import Path

    from src.config import Settings

    racine = Path(__file__).resolve().parent.parent
    cles = {
        ligne.split("=", 1)[0]
        for ligne in (racine / ".env.example").read_text().splitlines()
        if "=" in ligne and not ligne.startswith("#")
    }
    assert cles == {nom.upper() for nom in Settings.model_fields}


def test_defauts_de_env_example_identiques_au_code(monkeypatch):
    from pathlib import Path

    from src.config import Settings

    racine = Path(__file__).resolve().parent.parent
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    depuis_exemple = load_settings(env_file=str(racine / ".env.example"))
    for nom in ("openrouter_model", "embedding_model", "retrieval_threshold", "log_level"):
        assert getattr(depuis_exemple, nom) == Settings.model_fields[nom].default


@pytest.mark.parametrize("nom", ["OPENROUTER_MODEL", "EMBEDDING_MODEL"])
def test_nom_de_modele_vide_echoue(monkeypatch, nom):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv(nom, "")
    with pytest.raises(ConfigError, match=nom):
        load_settings(env_file=None)


def test_modeles_d_embeddings_par_defaut(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    s = load_settings(env_file=None)
    assert s.embedding_model == "qwen/qwen3-embedding-8b"
    assert s.embedding_fallback_model == "intfloat/multilingual-e5-large"


def test_parametres_d_ingestion_par_defaut(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    s = load_settings(env_file=None)
    assert s.corpus_dir == "corpus"
    assert s.index_dir == "data/index"
    assert 0 <= s.chunk_overlap < s.chunk_max_chars <= 1500


@pytest.mark.parametrize(
    ("max_chars", "overlap"), [("500", "500"), ("500", "600"), ("0", "0"), ("500", "-1")]
)
def test_chevauchement_incoherent_refuse(monkeypatch, max_chars, overlap):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("CHUNK_MAX_CHARS", max_chars)
    monkeypatch.setenv("CHUNK_OVERLAP", overlap)
    with pytest.raises(ConfigError, match="CHUNK"):
        load_settings(env_file=None)


def test_top_k_de_recherche_par_defaut_et_validation(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    assert load_settings(env_file=None).retrieval_top_k == 5
    monkeypatch.setenv("RETRIEVAL_TOP_K", "0")
    with pytest.raises(ConfigError, match="RETRIEVAL_TOP_K"):
        load_settings(env_file=None)


def test_modele_par_defaut_sans_variable(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    s = load_settings(env_file=None)
    assert s.openrouter_model == "anthropic/claude-sonnet-5.5"


def test_env_example_declare_le_meme_modele_par_defaut(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    chemin = Path(__file__).resolve().parent.parent / ".env.example"
    attendu = load_settings(env_file=None).openrouter_model
    assert dotenv_values(chemin)["OPENROUTER_MODEL"] == attendu


def test_chemin_de_la_base_web_par_defaut(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    assert load_settings(env_file=None).web_db_path == "data/web/conversations.db"
