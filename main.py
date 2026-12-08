"""Orchestrateur CLI du MVP. Le sous-processus n'est pas un sandbox."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping

from agents import (
    AnalysteXAIAgent, AuditeurFuiteAgent, BibliographeAgent, CodeurAgent,
    PlanificateurAgent, RedacteurAgent, ReviewerAgent,
)
from llm_router import LLMRouter


class WorkflowError(RuntimeError):
    pass


def load_config(path):
    try:
        import yaml
    except ImportError as exc:
        raise WorkflowError("Installez PyYAML : pip install pyyaml") from exc
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def is_mock(config):
    models, phases = config.get("models", {}), config.get("phases", {})
    return bool(phases) and all(
        models.get(alias, {}).get("provider") == "mock"
        for alias in phases.values()
    )


def approval(title, body, enabled):
    print(f"\n--- {title} ---\n{body}")
    if not enabled:
        return
    answer = input("\nValider ? [o]ui / [n]on : ").strip().lower()
    if answer not in {"o", "oui", "y", "yes"}:
        raise WorkflowError(f"Étape non validée : {title}")


def mock_plan(question):
    return {
        "question": question, "original_question": question,
        "task_type": "démonstration synthétique hors ligne",
        "hypotheses": ["Aucune hypothèse scientifique n'est testée."],
        "baseline": {"name": "règle démo", "description": "Exemple synthétique uniquement."},
        "variants": [],
        "metrics": [{"name": "accuracy", "role": "illustrative"}],
        "data_protocol": {
            "split_strategy": "Split déterministe des données synthétiques.",
            "validation_strategy": "Démonstration uniquement.",
        },
        "random_seeds": [42, 43, 44, 45, 46],
        "reproducibility": ["Cinq graines fixes pour la démonstration."],
        "analysis_steps": ["Exécuter le test local."],
        "risks_and_limitations": ["Ne répond pas à la question sur des données réelles."],
        "mock_demo": True,
    }


def mock_script(seeds=None):
    # Expérience synthétique hors ligne : les artefacts suivent le contrat V2.
    return '''import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_rel
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True)
args = parser.parse_args()
output = Path(args.output)
figure_dir = output.parent / "figures"
figure_dir.mkdir(parents=True, exist_ok=True)
X, y = make_classification(
    n_samples=300, n_features=8, n_informative=5, n_redundant=2,
    weights=[0.6, 0.4], flip_y=0.06, random_state=900,
)
seeds = SEED_LIST
seed_results, model_scores, baseline_scores = [], [], []
confusions, importances, brier_scores = [], [], []
roc_grid, recall_grid = np.linspace(0, 1, 101), np.linspace(0, 1, 101)
roc_curves, pr_curves = [], []
for seed in seeds:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )
    model = RandomForestClassifier(n_estimators=60, random_state=seed, n_jobs=1)
    baseline = DummyClassifier(strategy="most_frequent")
    model.fit(X_train, y_train)
    baseline.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = model.predict(X_test)
    baseline_predictions = baseline.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
    }
    seed_results.append({"seed": seed, "metrics": metrics})
    model_scores.append(metrics["accuracy"])
    baseline_scores.append(float(accuracy_score(y_test, baseline_predictions)))
    confusions.append(confusion_matrix(y_test, predictions, labels=[0, 1]))
    importances.append(model.feature_importances_)
    brier_scores.append(float(brier_score_loss(y_test, probabilities)))
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    roc_curves.append(np.interp(roc_grid, fpr, tpr))
    pr_curves.append(np.interp(recall_grid, recall[::-1], precision[::-1]))

aggregate_metrics = {}
for metric in seed_results[0]["metrics"]:
    values = np.asarray([item["metrics"][metric] for item in seed_results])
    aggregate_metrics[metric] = {
        "mean": float(values.mean()), "std": float(values.std(ddof=1))
    }

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].plot(roc_grid, np.mean(roc_curves, axis=0), label="Random forest")
axes[0].plot([0, 1], [0, 1], linestyle="--", color="grey", label="Hasard")
axes[0].set(xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs",
            title="Courbe ROC moyenne")
axes[1].plot(recall_grid, np.mean(pr_curves, axis=0), label="Random forest")
axes[1].set(xlabel="Rappel", ylabel="Précision", title="Courbe précision-rappel")
for axis in axes:
    axis.legend()
fig.tight_layout()
fig.savefig(figure_dir / "roc_pr.png", dpi=300, bbox_inches="tight")
plt.close(fig)

mean_confusion = np.sum(confusions, axis=0).astype(int)
fig, axis = plt.subplots(figsize=(5, 4))
image = axis.imshow(mean_confusion, cmap="Blues")
axis.set(xticks=[0, 1], yticks=[0, 1], xlabel="Prédit", ylabel="Réel",
         title="Matrice de confusion agrégée")
for row in range(2):
    for column in range(2):
        axis.text(column, row, str(int(mean_confusion[row, column])),
                  ha="center", va="center")
fig.colorbar(image, ax=axis)
fig.tight_layout()
fig.savefig(figure_dir / "confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.close(fig)

mean_importance = np.mean(importances, axis=0)
feature_importance = [
    {"feature": f"feature_{index}", "importance": float(value)}
    for index, value in enumerate(mean_importance)
]
fig, axis = plt.subplots(figsize=(7, 4))
order = np.argsort(mean_importance)
axis.barh(np.asarray([item["feature"] for item in feature_importance])[order],
          mean_importance[order])
axis.set(title="Importance moyenne des variables", xlabel="Importance")
fig.tight_layout()
fig.savefig(figure_dir / "feature_importance.png", dpi=300, bbox_inches="tight")
plt.close(fig)

test_result = ttest_rel(model_scores, baseline_scores)
result = {
    "demo_only": True,
    "scientific_claim": False,
    "dataset_description": "jeu synthétique intégré à la démonstration mock",
    "data_source": "sklearn.datasets.make_classification (synthétique)",
    "n_samples": int(len(y)),
    "seed_count": len(seeds),
    "seeds": seeds,
    "seed_results": seed_results,
    "aggregate_metrics": aggregate_metrics,
    "statistical_tests": [{
        "test": "paired_t_test",
        "comparison": "RandomForestClassifier vs DummyClassifier",
        "metric": "accuracy",
        "model_scores": model_scores,
        "baseline_scores": baseline_scores,
        "p_value": float(test_result.pvalue),
    }],
    "confusion_matrix": mean_confusion.tolist(),
    "feature_importance": feature_importance,
    "calibration": {"brier_score": float(np.mean(brier_scores))},
    "figures": {
        "roc_pr": "figures/roc_pr.png",
        "confusion_matrix": "figures/confusion_matrix.png",
        "feature_importance": "figures/feature_importance.png",
    },
    "figure_dpi": 300,
}
output.write_text(json.dumps(result, indent=2), encoding="utf-8")
print("Démo synthétique terminée; pas de résultat scientifique.")
'''.replace("SEED_LIST", json.dumps(seeds or [42, 43, 44, 45, 46]))


def mock_report(question, results, output_format="markdown"):
    accuracy = results["aggregate_metrics"]["accuracy"]
    if output_format.lower() == "latex":
        return (
            "\\section{Question}\n" + question + "\n\n"
            "\\section{Méthodologie}\n"
            "Une forêt aléatoire et une baseline majoritaire ont été comparées "
            f"sur {results['seed_count']} graines avec des partitions appariées.\n\n"
            "\\section{Résultats}\n"
            "Démonstration synthétique : accuracy moyenne "
            f"{accuracy['mean']} et écart-type {accuracy['std']}. "
            "La p-value est consignée dans les résultats structurés.\n\n"
            "\\section{Menaces à la validité}\n"
            "Les données sont entièrement synthétiques; aucune conclusion "
            "scientifique ni généralisation n'est possible.\n\n"
            "\\section{Reproductibilité}\n"
            "Les graines, résultats par graine et figures sont disponibles "
            "dans les artefacts du run."
        )
    return (
        "# Rapport de démonstration hors ligne\n\n"
        f"## Question\n\n{question}\n\n"
        "## Méthodologie\n\n"
        "Une forêt aléatoire et une baseline majoritaire ont été comparées sur "
        f"{results['seed_count']} graines avec des partitions appariées.\n\n"
        "## Résultats\n\n"
        "Cette démonstration synthétique rapporte une accuracy moyenne de "
        f"{accuracy['mean']} avec un écart-type de {accuracy['std']}. "
        "La p-value est consignée dans les résultats structurés.\n\n"
        "## Menaces à la validité\n\n"
        "Les données sont entièrement synthétiques; aucune conclusion scientifique "
        "ni généralisation n'est possible.\n\n"
        "## Reproductibilité\n\n"
        "Les graines, résultats par graine et figures sont disponibles dans les "
        "artefacts du run."
    )


def run_script(script_path, output_path, run_dir, timeout):
    # Environnement minimal : les clés API usuelles ne sont pas transmises.
    safe_env = {
        key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR")
        if key in os.environ
    }
    safe_env.update({
        "HOME": str(run_dir / "_home"),
        "TMPDIR": str(run_dir / "_tmp"),
        "TEMP": str(run_dir / "_tmp"),
        "MPLCONFIGDIR": str(run_dir / "_matplotlib"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        safe_env.pop(key, None)
    (run_dir / "_home").mkdir(exist_ok=True)
    (run_dir / "_tmp").mkdir(exist_ok=True)
    (run_dir / "_matplotlib").mkdir(exist_ok=True)

    command = [
        sys.executable, "-I", str(script_path.resolve()),
        "--output", str(output_path.resolve()),
    ]
    try:
        proc = subprocess.run(
            command, cwd=run_dir, env=safe_env, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise WorkflowError(f"Temps maximal dépassé ({timeout}s).") from exc
    (run_dir / "stdout.txt").write_text(proc.stdout or "", encoding="utf-8")
    (run_dir / "stderr.txt").write_text(proc.stderr or "", encoding="utf-8")
    if proc.returncode:
        raise WorkflowError(
            f"Le script a échoué (code {proc.returncode}); voir stderr.txt."
        )
    if not output_path.is_file():
        raise WorkflowError("Le script n'a pas écrit le JSON de résultats.")
    data = json.loads(output_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise WorkflowError("Le JSON de résultats doit être un objet non vide.")
    return data


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--question")
    parser.add_argument("--data")
    parser.add_argument("--data-description")
    parser.add_argument("--target")
    parser.add_argument("--no-copilot", action="store_true",
                        help="Exécuter sans validations interactives.")
    args = parser.parse_args()

    config = load_config(args.config)
    copilot = bool(config.get("copilot", {}).get("enabled", True)) and not args.no_copilot
    question = (args.question or input("Question de recherche : ")).strip()
    if not question:
        raise WorkflowError("La question de recherche est obligatoire.")
    data_path = args.data
    if data_path is None and copilot:
        data_path = input("Chemin des données (facultatif) : ").strip()
    data_path = data_path or ""
    data_description = args.data_description
    if data_description is None and copilot:
        data_description = input("Description des données (facultatif) : ").strip()
    data_description = data_description or ""
    target = args.target or (
        input("Colonne cible (facultatif) : ").strip() if copilot else ""
    )
    target = target or config.get("dataset", {}).get("target_column", "")

    if data_path and not Path(data_path).expanduser().exists():
        raise WorkflowError(f"Fichier de données introuvable : {data_path}")

    output_root = Path(config.get("project", {}).get("output_dir", "results"))
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / time.strftime("run_%Y%m%d_%H%M%S")
    suffix = 1
    while run_dir.exists():
        run_dir = output_root / (time.strftime("run_%Y%m%d_%H%M%S") + f"_{suffix}")
        suffix += 1
    run_dir.mkdir(parents=True)

    router = LLMRouter.from_yaml(args.config)
    language = config.get("project", {}).get("language", "fr")
    mock = is_mock(config)
    plan_agent = PlanificateurAgent(router, language=language)
    coder = CodeurAgent(router, language=language)
    bibliographer = BibliographeAgent(
        timeout=config.get("bibliography", {}).get("timeout_seconds", 15),
        max_results=config.get("bibliography", {}).get("max_results_per_source", 8),
    )
    xai_agent = AnalysteXAIAgent(router, language=language)
    reviewer = ReviewerAgent(router, language=language)
    auditor = AuditeurFuiteAgent(
        router, language=language, protocol=config.get("protocol", {})
    )
    writer = RedacteurAgent(router, language=language)

    plan = mock_plan(question) if mock else plan_agent.create_plan(
        question,
        context=f"Données: {data_description or 'non précisées'}; cible: {target or 'non précisée'}",
    )
    seeds = config.get("protocol", {}).get("random_seeds", [42, 43, 44, 45, 46])
    if (not isinstance(seeds, list) or not 3 <= len(seeds) <= 5
            or any(not isinstance(seed, int) or isinstance(seed, bool) for seed in seeds)):
        raise WorkflowError("protocol.random_seeds doit contenir de 3 à 5 graines.")
    if len(set(seeds)) != len(seeds):
        raise WorkflowError("Les graines aléatoires doivent être uniques.")
    plan["random_seeds"] = seeds
    write_json(run_dir / "plan.json", plan)
    approval("Validation du plan", json.dumps(plan, ensure_ascii=False, indent=2), copilot)

    bibliography = bibliographer.search(question, offline=mock)
    bibliographer.write_artifacts(bibliography, run_dir)
    write_json(run_dir / "bibliography.json", bibliography)
    approval(
        "Bibliographie vérifiée",
        (run_dir / "etat_de_lart.md").read_text(encoding="utf-8"),
        copilot,
    )

    results_path = run_dir / "raw_results.json"
    script = mock_script(seeds) if mock else coder.generate_script(
        question, plan, data_description=data_description or "",
        data_path=str(Path(data_path).resolve()) if data_path else "",
        target_column=target or "", output_path=str(results_path.resolve()),
        openml_data_id=config.get("dataset", {}).get("openml_data_id"),
    )

    protocol = dict(config.get("protocol", {}))
    if mock:
        # La démo n'évalue pas un vrai modèle : elle valide seulement le chemin.
        protocol.update(require_split=True, require_seed=True)

    max_fixes = int(config.get("workflow", {}).get("max_audit_revisions", 3))
    for attempt in range(max_fixes + 1):
        audit = auditor.audit_code(script, protocol=protocol)
        print(audit)
        write_json(run_dir / f"audit_{attempt + 1}.json", audit.to_dict())
        if audit.passed:
            break
        if mock or attempt == max_fixes:
            raise WorkflowError("L'audit a échoué; le code ne sera pas exécuté.")
        feedback = input("Remarques à transmettre au codeur (Entrée pour défaut) : ").strip()
        script = coder.generate_script(
            question, plan, data_description=data_description or "",
            data_path=str(Path(data_path).resolve()) if data_path else "",
            target_column=target or "", output_path=str(results_path.resolve()),
            openml_data_id=config.get("dataset", {}).get("openml_data_id"),
            researcher_feedback=feedback or str(audit),
        )

    script_path = run_dir / "experiment.py"
    script_path.write_text(script, encoding="utf-8")
    approval(
        "Validation du code avant exécution",
        f"Code enregistré dans {script_path}\n"
        "Attention : sous-processus ne signifie pas sandbox; le script conserve "
        "les permissions du compte courant.",
        copilot,
    )
    if copilot and input("Confirmer l'exécution locale ? [o/N] : ").strip().lower() not in {"o", "oui"}:
        raise WorkflowError("Exécution annulée.")

    timeout = int(config.get("execution", {}).get(
        "mock_timeout_seconds" if mock else "timeout_seconds",
        120 if mock else 300,
    ))
    results = run_script(script_path, results_path, run_dir, timeout)
    coder.validate_results(results, run_dir, expected_seeds=seeds)
    results["xai_analysis"] = xai_agent.analyze(results)
    results["bibliography"] = {
        "citation_keys": [record["citation_key"] for record in bibliography["records"]],
        "record_count": len(bibliography["records"]),
        "sources": bibliography["sources"],
    }
    write_json(results_path, results)
    write_json(run_dir / "execution_summary.json", results)
    approval("Validation des résultats", json.dumps(results, ensure_ascii=False, indent=2), copilot)

    report_format = config.get("report", {}).get("format", "markdown").lower()
    citation_keys = [record["citation_key"] for record in bibliography["records"]]
    if mock:
        report = mock_report(question, results, report_format)
        report = writer._append_evidence(report, report_format, citation_keys, results["figures"])
        writer._validate_citations(report, report_format, citation_keys)
    else:
        report = writer.write_report(
            question, plan, results,
            output_format=report_format,
            citation_keys=citation_keys,
            figures=results["figures"],
            researcher_notes=(
                "Analyse XAI structurée : "
                + json.dumps(results["xai_analysis"], ensure_ascii=False, default=str)
            ),
        )
    review = reviewer.review(report, plan, results)
    write_json(run_dir / "review.json", review)
    approval("Relecture critique du comité", json.dumps(review, ensure_ascii=False, indent=2), copilot)

    extension = "tex" if report_format == "latex" else "md"
    report_path = run_dir / f"rapport_final.{extension}"
    writer.save_report(
        report, str(report_path), results=results, trusted_context=(question,)
    )
    approval("Validation du rapport", report, copilot)

    budget = router.budget_report()
    write_json(run_dir / "budget.json", budget)
    print(f"\nTerminé. Résultats : {run_dir}")
    print(f"Rapport : {report_path}")
    print(f"Coût API estimé : ${budget['spent_usd_estimate']:.6f}")
    if mock:
        print("Mode mock : aucun appel API, coût fournisseur 0,00 $.")
        print("Les chiffres portent uniquement sur les données synthétiques de démo.")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterruption.", file=sys.stderr)
        raise SystemExit(130)
    except (WorkflowError, ValueError, KeyError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        raise SystemExit(1)
