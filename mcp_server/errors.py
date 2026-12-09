"""Erreurs partagées par les outils : le message est destiné au LLM."""


class ToolInputError(ValueError):
    """Entrée refusée ou donnée introuvable : le message dit quoi corriger."""


class ExternalServiceError(ToolInputError):
    """Service externe injoignable ou réponse inexploitable : ne pas inventer la donnée."""
