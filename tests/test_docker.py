"""Lancement conteneurisé : fichiers présents, sobres (aucun secret), services indépendants."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _lire(nom: str) -> str:
    chemin = ROOT / nom
    assert chemin.is_file(), f"{nom} est absent"
    return chemin.read_text(encoding="utf-8")


def _services(compose: str) -> dict[str, str]:
    """Bloc de texte de chaque service de premier niveau de docker-compose.yml."""
    bloc = compose.split("\nservices:\n", 1)[1]
    bloc = re.split(r"\n(?=\S)", bloc, maxsplit=1)[0]  # s'arrête au prochain bloc racine
    morceaux = re.split(r"\n(?=  [a-z][\w-]*:\s*$)", "\n" + bloc, flags=re.MULTILINE)
    return {m.strip().split(":", 1)[0]: m for m in morceaux if m.strip()}


def test_dockerfile_installe_depuis_le_verrou_et_ne_tourne_pas_en_root():
    d = _lire("Dockerfile")
    assert re.search(r"^FROM python:3\.12", d, re.MULTILINE)
    assert "uv sync" in d and "--frozen" in d and "--no-dev" in d
    assert re.search(r"^USER (?!root)\S+", d, re.MULTILINE)


def test_dockerfile_ne_copie_ni_secret_ni_index():
    d = _lire("Dockerfile")
    assert not re.search(r"COPY\s+.*\.env\b(?!\.example)", d)
    assert "OPENROUTER_API_KEY" not in d  # jamais figée dans l'image
    assert "seed_orders" in d  # base de commandes fictive embarquée


def test_dockerignore_exclut_secrets_et_donnees_locales():
    lignes = {ligne.strip() for ligne in _lire(".dockerignore").splitlines()}
    for motif in (".env", ".env.*", ".git", ".venv", "data/index", "data/orders.db"):
        assert motif in lignes, motif
    assert "corpus/PIEGES.md" in lignes  # liste des pièges réservée aux développeurs


def test_compose_declare_agent_serveur_mcp_et_ingestion():
    services = _services(_lire("docker-compose.yml"))
    assert {"agent", "mcp", "ingest"} <= set(services)


def test_serveur_mcp_independant_sans_cle():
    services = _services(_lire("docker-compose.yml"))
    mcp = services["mcp"]
    assert "mcp_server" in mcp
    assert "OPENROUTER_API_KEY" not in mcp
    assert "depends_on" not in mcp
    assert "depends_on" not in services["agent"]  # l'agent lance son propre serveur MCP


def test_cle_lue_dans_env_a_l_execution_jamais_ecrite():
    compose = _lire("docker-compose.yml")
    services = _services(compose)
    for nom in ("agent", "ingest"):
        assert re.search(r"env_file:\n\s+- path: \.env\n\s+required: false", services[nom])
    assert "env_file" not in services["mcp"]
    assert "OPENROUTER_API_KEY" not in compose and not re.search(r"sk-[A-Za-z0-9]", compose)
    assert "src.agent" in services["agent"] and "src.ingest" in services["ingest"]
    assert "stdin_open: true" in services["agent"] and "tty: true" in services["agent"]


def test_sans_cle_le_conteneur_refuse_en_citant_la_variable(monkeypatch):
    import pytest

    from src.config import ConfigError, load_settings

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        load_settings(env_file=None)


def test_modules_lances_par_docker_et_uv_existent():
    import importlib.util

    for module in ("src.agent", "src.ingest", "mcp_server", "mcp_server.seed_orders"):
        assert importlib.util.find_spec(module), module


def test_commandes_du_readme_correspondent_aux_services():
    services = _services(_lire("docker-compose.yml"))
    readme = _lire("README.md")
    for nom, module in (("ingest", "src.ingest"), ("agent", "src.agent"), ("mcp", "mcp_server")):
        assert f'"-m", "{module}"' in services[nom]
    assert "uv run python -m src.agent" in readme


def test_dockerfile_image_uv_epinglee():
    assert re.search(r"/uv:\d+\.\d+\.\d+ ", _lire("Dockerfile"))


def test_index_partage_par_un_volume_nomme():
    compose = _lire("docker-compose.yml")
    services = _services(compose)
    assert "index:/app/data/index" in services["agent"]
    assert "index:/app/data/index" in services["ingest"]
    assert re.search(r"^volumes:\n\s+index:", compose, re.MULTILINE)


def test_readme_demarrage_docker_et_uv_en_moins_de_5_minutes():
    readme = _lire("README.md")
    assert "## Démarrage rapide" in readme
    section = readme.split("## Démarrage rapide", 1)[1].split("\n## ", 1)[0]
    for attendu in (
        "docker compose run --rm ingest",
        "docker compose run --rm agent",
        "docker compose run --rm -T mcp",
        "uv run python -m src.ingest",
        "uv run python -m src.agent",
        "5 minutes",
    ):
        assert attendu in section, attendu
