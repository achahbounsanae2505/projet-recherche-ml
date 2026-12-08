"""Génération d'un script Python; le script n'est pas exécuté par cet agent."""
from __future__ import annotations
import ast
import json
import math
import re
import statistics
from pathlib import Path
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
le JSON indiqué par --output. Évalue le protocole sur les graines configurées
(au moins 3, recommandation 5), rapporte pour chaque métrique la moyenne et
l'écart-type d'échantillon calculés sur les graines, et réalise un test
apparié (ttest_rel ou Wilcoxon) contre la baseline avec sa p-value réelle.
Compare les modèles sur les mêmes splits. Enregistre des figures PNG ROC/PR,
matrice de confusion et importance des variables ou SHAP si disponible,
toutes à 300 DPI, sous le dossier figures adjacent au JSON. Le JSON doit
contenir seed_results, aggregate_metrics (mean/std), statistical_tests
(test, p_value, model_scores, baseline_scores), figures, feature_importance
(si disponible), confusion_matrix et calibration. Vérifie les fichiers
OpenML (fetch_openml avec l'identifiant configuré) si aucun CSV local
n'est fourni; ne télécharge que cette source explicitement configurée.
Si les informations manquent, échoue clairement plutôt que de les inventer.
Commentaires en {self.language}.
""".strip()

    def generate_script(self, research_question, plan: Mapping[str, Any], *,
                        data_description="", data_path="", target_column="",
                        output_path="results/raw_results.json",
                researcher_feedback="", openml_data_id=None):
        question = self.require_text(research_question, "research_question")
        prompt = (
            f"Question :\n{question}\n\nPlan validé :\n"
            f"{json.dumps(plan, ensure_ascii=False, indent=2, default=str)}\n\n"
            f"Données : {data_description or 'non précisées'}\n"
            f"Chemin : {data_path or 'non fourni'}\nCible : {target_column or 'non précisée'}\n"
            f"Identifiant OpenML de repli : {openml_data_id or 'non configuré'}\n"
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

    @staticmethod
    def validate_results(results: Mapping[str, Any], run_dir, *, expected_seeds=None) -> None:
        seed_results = results.get("seed_results")
        if not isinstance(seed_results, list) or not 3 <= len(seed_results) <= 5:
            raise ValueError("Il faut entre trois et cinq résultats expérimentaux par graine.")
        seeds = [item.get("seed") for item in seed_results if isinstance(item, dict)]
        if len(seeds) != len(seed_results) or len(set(seeds)) != len(seeds):
            raise ValueError("Chaque résultat doit avoir une graine unique.")
        if expected_seeds is not None and seeds != list(expected_seeds):
            raise ValueError("Les résultats doivent suivre exactement les graines configurées.")

        metric_names = set(seed_results[0].get("metrics", {}))
        if not metric_names:
            raise ValueError("Aucune métrique par graine n'a été fournie.")
        aggregates = results.get("aggregate_metrics")
        if not isinstance(aggregates, dict):
            raise ValueError("Les agrégats mean/std sont obligatoires.")
        for metric in metric_names:
            values = [float(item.get("metrics", {}).get(metric, math.nan))
                      for item in seed_results]
            aggregate = aggregates.get(metric)
            if (not all(math.isfinite(value) for value in values)
                    or not isinstance(aggregate, dict)
                    or not {"mean", "std"} <= aggregate.keys()):
                raise ValueError(f"Agrégat mean/std absent ou invalide : {metric}.")
            if not math.isclose(float(aggregate["mean"]), statistics.mean(values),
                                rel_tol=1e-7, abs_tol=1e-9):
                raise ValueError(f"La moyenne de {metric} ne correspond pas aux graines.")
            if not math.isclose(float(aggregate["std"]), statistics.stdev(values),
                                rel_tol=1e-7, abs_tol=1e-9):
                raise ValueError(f"L'écart-type de {metric} ne correspond pas aux graines.")
            if any(set(item.get("metrics", {})) != metric_names for item in seed_results):
                raise ValueError("Les métriques doivent être identiques pour chaque graine.")

        tests = results.get("statistical_tests")
        if not isinstance(tests, list) or not tests:
            raise ValueError("Un test statistique apparié avec p-value est obligatoire.")
        from scipy.stats import ttest_rel, wilcoxon
        for test in tests:
            if not isinstance(test, dict):
                raise ValueError("Format de test statistique invalide.")
            model_scores = test.get("model_scores")
            baseline_scores = test.get("baseline_scores")
            if (not isinstance(model_scores, list) or not isinstance(baseline_scores, list)
                    or len(model_scores) != len(baseline_scores)
                    or len(model_scores) < 3):
                raise ValueError("Les scores statistiques doivent être appariés par graine.")
            metric = test.get("metric")
            if metric not in metric_names or any(
                not math.isclose(
                    float(score), float(result["metrics"][metric]),
                    rel_tol=1e-7, abs_tol=1e-9,
                )
                for score, result in zip(model_scores, seed_results)
            ):
                raise ValueError("Les scores du test doivent correspondre aux résultats par graine.")
            if not all(
                math.isfinite(float(value))
                for value in [*model_scores, *baseline_scores]
            ):
                raise ValueError("Les scores statistiques doivent être finis.")
            test_name = str(test.get("test", "")).lower()
            if test_name == "paired_t_test":
                expected = float(ttest_rel(model_scores, baseline_scores).pvalue)
            elif test_name == "wilcoxon":
                expected = float(wilcoxon(model_scores, baseline_scores).pvalue)
            else:
                raise ValueError("Utilisez paired_t_test ou wilcoxon.")
            p_value = float(test.get("p_value", math.nan))
            if (not math.isfinite(p_value) or not 0 <= p_value <= 1
                    or not math.isclose(p_value, expected, rel_tol=1e-6, abs_tol=1e-9)):
                raise ValueError("La p-value ne correspond pas aux scores appariés.")

        figures = results.get("figures")
        if not isinstance(figures, dict):
            raise ValueError("Les chemins des figures doivent être fournis dans le JSON.")
        for required in ("roc_pr", "confusion_matrix"):
            if required not in figures:
                raise ValueError(f"Figure obligatoire absente : {required}.")
        base = Path(run_dir).resolve()
        from PIL import Image
        for name, value in figures.items():
            path = (base / value).resolve()
            if (base not in path.parents or not path.is_file()
                    or path.suffix.lower() != ".png"):
                raise ValueError(f"Fichier de figure absent ou hors du dossier de run : {name}.")
            with Image.open(path) as image:
                dpi = image.info.get("dpi")
                if not dpi or min(dpi) < 299:
                    raise ValueError(f"La figure {name} n'est pas enregistrée à 300 DPI.")
