"""Erreurs du RAG, avec un message lisible par l'utilisateur."""


class RagError(Exception):
    """La recherche ou la génération ne peut pas aboutir ; le message dit pourquoi."""
