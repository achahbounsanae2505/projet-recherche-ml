"""Rédaction fondée sur les artefacts structurés et contrôle lexical des nombres."""
from __future__ import annotations
from decimal import Decimal, InvalidOperation
import json
import re
from pathlib import Path
from typing import Any, Mapping
from agents.base import BaseAgent


class ReportVerificationError(ValueError):
    pass


class RedacteurAgent(BaseAgent):
    IGNORED = {"code", "script", "raw_log", "log", "description", "notes",
               "comment", "comments", "message", "error", "stdout", "stderr"}

    def __init__(self, router, *, language="fr"):
        super().__init__(router, "redaction_rapport", language=language)

    def system_prompt(self):
        return f"""
Rédige en {self.language} un rapport scientifique à partir exclusivement
du plan et des résultats structurés. N'invente aucun chiffre, calcul,
référence ou résultat. Si une information manque, indique-le. Distingue
observations, interprétation et limites. Pas de chiffres dans les titres.
""".strip()

    def write_report(self, research_question, plan: Mapping[str, Any],
                     results: Mapping[str, Any], *, output_format="markdown",
                     researcher_notes="", verify_numbers=True):
        if output_format.lower() not in {"markdown", "latex"}:
            raise ValueError("output_format doit être markdown ou latex.")
        if not self._trusted_numbers(results):
            raise ValueError("Aucune valeur numérique structurée dans les résultats.")
        prompt = (
            f"Format : {output_format}\nQuestion : {research_question}\n"
            f"Plan :\n{json.dumps(plan, ensure_ascii=False, indent=2, default=str)}\n"
            f"Résultats réels (source des chiffres) :\n"
            f"{json.dumps(results, ensure_ascii=False, indent=2, default=str)}\n"
            f"Notes : {researcher_notes or 'aucune'}"
        )
        report = self.ask(prompt, temperature=0.1).strip()
        report = re.sub(r"^```(?:markdown|md|latex|tex)?\s*\n(.*?)\n```\s*$",
                        r"\1", report, flags=re.I | re.S).strip()
        if not report:
            raise ValueError("Le rapport généré est vide.")
        if verify_numbers:
            self.verify_report_numbers(report, results)
        return report

    @classmethod
    def _trusted_numbers(cls, value):
        found = set()
        if isinstance(value, bool) or value is None:
            return found
        if isinstance(value, (int, float, Decimal)):
            try:
                found.add(Decimal(str(value)).normalize())
            except InvalidOperation:
                pass
        elif isinstance(value, Mapping):
            for key, child in value.items():
                if str(key).lower() not in cls.IGNORED:
                    found.update(cls._trusted_numbers(child))
        elif isinstance(value, (list, tuple)):
            for child in value:
                found.update(cls._trusted_numbers(child))
        return found

    @classmethod
    def verify_report_numbers(cls, report, results):
        trusted = cls._trusted_numbers(results)
        pattern = re.compile(r"(?<![\w])[-+]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][-+]?\d+)?(?![\w])")
        unmatched = []
        for match in pattern.finditer(report):
            token = match.group(0)
            try:
                value = Decimal(token.replace(",", ".")).normalize()
            except InvalidOperation:
                continue
            if value not in trusted:
                unmatched.append(token)
        if unmatched:
            raise ReportVerificationError(
                "Chiffres absents des résultats structurés : "
                + ", ".join(dict.fromkeys(unmatched))
            )

    def save_report(self, report, output_path, *, results):
        self.verify_report_numbers(report, results)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report.rstrip() + "\n", encoding="utf-8")
