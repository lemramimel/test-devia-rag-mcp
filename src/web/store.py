"""Stockage SQLite des conversations (squelette)."""

MAX_CONVERSATIONS = 200
MAX_MESSAGES_PAR_CONVERSATION = 200
MAX_MESSAGE_CHARS = 20_000
MAX_TITRE_CHARS = 80


class ConversationIntrouvable(Exception):
    pass


class LimiteAtteinte(Exception):
    pass


class Store:
    def __init__(self, chemin: str):
        raise NotImplementedError
