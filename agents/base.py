"""Classe de base commune aux agents."""
from __future__ import annotations
from abc import ABC, abstractmethod
from llm_router import LLMRouter


class BaseAgent(ABC):
    def __init__(self, router: LLMRouter, phase: str, *, language="fr"):
        if not phase:
            raise ValueError("phase doit être renseignée.")
        self.router = router
        self.phase = phase
        self.language = language or "fr"

    @abstractmethod
    def system_prompt(self) -> str:
        """Instructions permanentes de l'agent."""

    def ask(self, prompt, *, system_prompt=None, max_output_tokens=None, temperature=None):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt doit être une chaîne non vide.")
        return self.router.generate(
            phase=self.phase,
            system_prompt=system_prompt or self.system_prompt(),
            prompt=prompt,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
        )

    @staticmethod
    def require_text(value, name):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} doit être une chaîne non vide.")
        return value.strip()
