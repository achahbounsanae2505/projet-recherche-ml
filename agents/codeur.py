"""Génération d'un script Python; le script n'est pas exécuté par cet agent."""
from __future__ import annotations
import ast
import json
import re
from typing import Mapping, Any
from agents.base import BaseAgent


class CodeurAgent(BaseAgent):
    def __init__(self, router, *, language="fr"):
        super().__init__(router, "generation_code", language=language)

    def system_prompt(self):
        return f"""
Tu es ingénieur ML. Réponds uniquement avec un bloc ```python complet.
Respecte strictement le plan; n'invente aucune donnée ni aucun résultat.
Le code doit être autonome, utiliser la graine déclarée, séparer les données
avant fit de tout prétraitement, ne jamais régler sur le test, ne pas accéder
au réseau sans autorisation et écrire les valeurs réellement calculées dans
le JSON indiqué par --output. Si des informations manquent, échoue clairement
plutôt que de les inventer. Commentaires en {self.language}.
""".strip()

    def generate_script(self, research_question, plan: Mapping[str, Any], *,
                        data_description="", data_path="", target_column="",
                        output_path="results/raw_results.json",
                        researcher_feedback=""):
        question = self.require_text(research_question, "research_question")
        prompt = (
            f"Question :\n{question}\n\nPlan validé :\n"
            f"{json.dumps(plan, ensure_ascii=False, indent=2, default=str)}\n\n"
            f"Données : {data_description or 'non précisées'}\n"
            f"Chemin : {data_path or 'non fourni'}\nCible : {target_column or 'non précisée'}\n"
            f"Fichier JSON de sortie : {output_path}\nRemarques : {researcher_feedback or 'aucune'}"
        )
        raw = self.ask(prompt, temperature=0.1)
        blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", raw, re.I | re.S)
        if len(blocks) != 1 or not blocks[0].strip():
            raise ValueError("La réponse doit contenir exactement un bloc Python non vide.")
        script = blocks[0].strip() + "\n"
        try:
            ast.parse(script)
        except SyntaxError as exc:
            raise ValueError(f"Erreur de syntaxe ligne {exc.lineno}: {exc.msg}") from exc
        return script
