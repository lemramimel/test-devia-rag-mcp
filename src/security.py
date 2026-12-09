"""Défense contre l'injection de prompts (squelette)."""

REDACTION = "[passage retiré : consigne suspecte]"


def detect_injection(text: str) -> list[str]:
    return []


def neutralize(text: str, source: str) -> str:
    return text
