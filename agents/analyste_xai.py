"""Analyse déterministe des artefacts d'explicabilité et d'erreurs."""
from __future__ import annotations

from typing import Any, Mapping

from agents.base import BaseAgent


class AnalysteXAIAgent(BaseAgent):
    def __init__(self, router, *, language="fr"):
        super().__init__(router, "analyse_xai", language=language)

    def system_prompt(self):
        return f"Analyse les artefacts XAI fournis sans extrapoler. Réponds en {self.language}."

    def analyze(self, results: Mapping[str, Any]) -> dict[str, Any]:
        confusion = results.get("confusion_matrix")
        error_analysis = {"false_positives": None, "false_negatives": None}
        if (isinstance(confusion, list) and len(confusion) == 2
                and all(isinstance(row, list) and len(row) == 2 for row in confusion)):
            error_analysis = {
                "false_positives": int(confusion[0][1]),
                "false_negatives": int(confusion[1][0]),
                "true_negatives": int(confusion[0][0]),
                "true_positives": int(confusion[1][1]),
            }
        importances = results.get("feature_importance") or []
        sorted_importances = sorted(
            importances,
            key=lambda item: float(item.get("importance", 0)),
            reverse=True,
        )
        calibration = results.get("calibration") or {}
        return {
            "feature_importance": sorted_importances[:10],
            "calibration": calibration,
            "error_analysis": error_analysis,
            "figure_paths": results.get("figures", {}),
            "interpretation": (
                "Importance descriptive, non causale; consulter les erreurs "
                "et les métriques de calibration avant toute conclusion."
            ),
        }
