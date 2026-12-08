"""Planification d'une expérience ML reproductible."""
from __future__ import annotations
import json
import re
from typing import Any
from agents.base import BaseAgent


class PlanificateurAgent(BaseAgent):
    def __init__(self, router, *, language="fr"):
        super().__init__(router, "planification", language=language)

    def system_prompt(self):
        return f"""
Tu es méthodologiste en apprentissage automatique. Réponds en {self.language}.
N'invente ni données ni résultats. Retourne uniquement un JSON valide avec :
question, task_type, hypotheses, baseline, variants, metrics, data_protocol,
random_seeds, reproducibility, analysis_steps, risks_and_limitations.
Le protocole doit préciser la séparation des données avant tout ajustement de
prétraitement ou rééchantillonnage; indique clairement les informations manquantes.
""".strip()

    def create_plan(self, research_question, *, context="", constraints="", researcher_feedback=""):
        question = self.require_text(research_question, "research_question")
        prompt = (
            f"Question :\n{question}\n\nContexte/données :\n{context or 'Non précisés.'}"
            f"\n\nContraintes :\n{constraints or 'Non précisées.'}"
            f"\n\nRemarques :\n{researcher_feedback or 'Aucune.'}"
        )
        raw = self.ask(prompt, temperature=0.2)
        match = re.search(r"```(?:json)?\s*(.*?)```", raw, re.I | re.S)
        try:
            plan = json.loads(match.group(1) if match else raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Réponse du planificateur non JSON : {exc}") from exc
        if not isinstance(plan, dict):
            raise ValueError("Le plan doit être un objet JSON.")
        required = ("question", "task_type", "baseline", "variants", "metrics",
                    "data_protocol", "random_seeds")
        missing = [key for key in required if key not in plan]
        if missing:
            raise ValueError(f"Champs manquants dans le plan : {missing}")
        if not isinstance(plan["random_seeds"], list) or not plan["random_seeds"]:
            raise ValueError("Le plan doit contenir au moins une graine.")
        plan.setdefault("original_question", question)
        return plan
