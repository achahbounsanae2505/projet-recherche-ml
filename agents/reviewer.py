"""Relecture structurée du rapport selon des critères de revue scientifique."""
from __future__ import annotations

import json
import re
from typing import Any, Mapping

from agents.base import BaseAgent


class ReviewerAgent(BaseAgent):
    CRITERIA = (
        "clarte_methodologique", "validite_statistique",
        "menaces_a_la_validite", "reproductibilite",
    )

    def __init__(self, router, *, language="fr"):
        super().__init__(router, "review", language=language)

    def system_prompt(self):
        return f"""
Tu es un comité de relecture critique de revue scientifique Q1. Évalue le
rapport selon la clarté méthodologique, la validité statistique, les menaces
à la validité et la reproductibilité. Signale les limites et ne présume pas
de résultats absents. Réponds uniquement en JSON valide avec les clés :
clarte_methodologique, validite_statistique, menaces_a_la_validite,
reproductibilite, verdict, commentaires. Valeurs textuelles uniquement.
Langue : {self.language}.
""".strip()

    def review(self, report: str, plan: Mapping[str, Any],
               results: Mapping[str, Any]) -> dict[str, Any]:
        if self.router.models[self.router.phases[self.phase]].provider == "mock":
            return {
                "clarte_methodologique": "Démo synthétique, non évaluée scientifiquement.",
                "validite_statistique": "Non évaluable pour des résultats fictifs.",
                "menaces_a_la_validite": "La démonstration ne teste aucune hypothèse.",
                "reproductibilite": "La graine et les artefacts de démo sont consignés.",
                "verdict": "non évaluable — mode démonstration",
                "commentaires": ["Ne pas présenter la démo comme une preuve scientifique."],
            }
        raw = self.ask(
            "Rapport à relire :\n"
            f"{report}\n\nPlan :\n{json.dumps(plan, ensure_ascii=False, default=str)}"
            "\n\nRésultats structurés :\n"
            f"{json.dumps(results, ensure_ascii=False, default=str)}",
            temperature=0.1,
        )
        match = re.search(r"```(?:json)?\s*(.*?)```", raw, re.I | re.S)
        review = json.loads(match.group(1) if match else raw)
        if not isinstance(review, dict) or any(
            not isinstance(review.get(key), str) or not review[key].strip()
            for key in (*self.CRITERIA, "verdict")
        ):
            raise ValueError("La relecture doit fournir les quatre critères et un verdict.")
        return review
