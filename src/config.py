"""Configuration typée, chargée depuis l'environnement ou le fichier .env."""

from typing import Literal

from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(Exception):
    """Configuration absente ou invalide, avec un message lisible."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    openrouter_api_key: SecretStr
    openrouter_model: str = Field("anthropic/claude-sonnet-4.5", min_length=1)
    embedding_model: str = Field("openai/text-embedding-3-small", min_length=1)
    # Similarité minimale (0 à 1, plus haut = plus proche) ; 0 désactive le seuil.
    retrieval_threshold: float = 0.35
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    @field_validator("openrouter_api_key")
    @classmethod
    def _cle_non_vide(cls, v: SecretStr) -> SecretStr:
        if not v.get_secret_value().strip():
            raise ValueError("ne doit pas être vide")
        return v

    @field_validator("retrieval_threshold")
    @classmethod
    def _seuil_entre_0_et_1(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("doit être compris entre 0 et 1")
        return v

    @field_validator("log_level", mode="before")
    @classmethod
    def _niveau_en_majuscules(cls, v: object) -> object:
        return v.upper() if isinstance(v, str) else v


def load_settings(env_file: str | None = ".env") -> Settings:
    """Charge la configuration ; lève ConfigError en citant chaque variable fautive."""
    try:
        return Settings(_env_file=env_file)
    except ValidationError as exc:
        lignes = []
        for err in exc.errors():
            nom = str(err["loc"][0]).upper() if err["loc"] else "?"
            if err["type"] == "missing":
                lignes.append(f"{nom} : variable obligatoire manquante")
            else:
                lignes.append(f"{nom} : {err['msg'].removeprefix('Value error, ')}")
        raise ConfigError(
            "Configuration invalide (voir .env.example) :\n- " + "\n- ".join(lignes)
        ) from None
