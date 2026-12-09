"""Configuration typée, chargée depuis l'environnement ou le fichier .env."""

from typing import Literal

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(Exception):
    """Configuration absente ou invalide, avec un message lisible."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    openrouter_api_key: SecretStr
    openrouter_model: str = Field("anthropic/claude-sonnet-5.5", min_length=1)
    # Plafond de sortie : OpenRouter réserve le coût maximal et répond 402 si le solde est trop bas.
    max_tokens: int = Field(2000, gt=0)
    embedding_model: str = Field("qwen/qwen3-embedding-8b", min_length=1)
    # Utilisé seulement si le modèle principal échoue lors de la création de l'index.
    embedding_fallback_model: str = "intfloat/multilingual-e5-large"
    corpus_dir: str = "corpus"
    # Conversations de l'interface web (SQLite) ; ":memory:" pour ne rien écrire sur disque.
    web_db_path: str = Field("data/web/conversations.db", min_length=1)
    index_dir: str = "data/index"
    # Le modèle de repli lit au plus 512 jetons : environ 1 000 caractères de français.
    chunk_max_chars: int = Field(1000, gt=0)
    chunk_overlap: int = Field(150, ge=0)
    # Similarité minimale (0 à 1, plus haut = plus proche) ; 0 désactive le seuil.
    retrieval_threshold: float = 0.35
    # Nombre d'extraits fusionnés transmis au modèle.
    retrieval_top_k: int = Field(5, ge=1)
    # Reranking des candidats de la recherche hybride ; vide = désactivé.
    rerank_model: str = "cohere/rerank-5-fast"
    rerank_candidates: int = Field(20, ge=1)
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

    @model_validator(mode="after")
    def _chevauchement_inferieur_a_la_taille(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_max_chars:
            raise ValueError("CHUNK_OVERLAP doit être strictement inférieur à CHUNK_MAX_CHARS")
        return self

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
            nom = str(err["loc"][0]).upper() if err["loc"] else "CONFIGURATION"
            if err["type"] == "missing":
                lignes.append(f"{nom} : variable obligatoire manquante")
            else:
                lignes.append(f"{nom} : {err['msg'].removeprefix('Value error, ')}")
        raise ConfigError(
            "Configuration invalide (voir .env.example) :\n- " + "\n- ".join(lignes)
        ) from None
