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
    AuditeurFuiteAgent, CodeurAgent, PlanificateurAgent, RedacteurAgent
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
        "random_seeds": [42], "reproducibility": ["Graine fixe."],
        "analysis_steps": ["Exécuter le test local."],
        "risks_and_limitations": ["Ne répond pas à la question sur des données réelles."],
        "mock_demo": True,
    }


def mock_script():
    # Un split et une graine réels, détectables par l'audit AST.
    return '''import argparse
import json
import random
from pathlib import Path

def train_test_split(items, test_size=0.25):
    cut = max(1, int(len(items) * (1 - test_size)))
    return items[:cut], items[cut:]

random.seed(42)
parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True)
args = parser.parse_args()
examples = [(0, 0), (0, 0), (1, 1), (1, 0)]
train, test = train_test_split(examples)
correct = sum(int(y == pred) for y, pred in test)
accuracy = correct / len(test)
result = {
    "demo_only": True,
    "dataset_description": "jeu synthétique intégré au test mock",
    "n_samples": len(test),
    "n_correct": correct,
    "accuracy": accuracy,
    "seed": 42,
    "scientific_claim": False
}
path = Path(args.output)
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(result, indent=2), encoding="utf-8")
print("Démo synthétique terminée; pas de résultat scientifique.")
'''


def mock_report(question, results):
    return (
        "# Rapport de démonstration hors ligne\n\n"
        f"## Question\n\n{question}\n\n"
        "Ce rapport ne constitue pas une conclusion scientifique. Le script "
        "a calculé sur un jeu synthétique intégré à la démo "
        f"{results['n_correct']} prédictions correctes sur {results['n_samples']}, "
        f"avec une accuracy de {results['accuracy']} et la graine {results['seed']}.\n\n"
        "Aucune donnée utilisateur n'a été analysée."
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
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        safe_env.pop(key, None)
    (run_dir / "_home").mkdir(exist_ok=True)
    (run_dir / "_tmp").mkdir(exist_ok=True)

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
    args = parser.parse_args()

    config = load_config(args.config)
    copilot = bool(config.get("copilot", {}).get("enabled", True))
    question = (args.question or input("Question de recherche : ")).strip()
    if not question:
        raise WorkflowError("La question de recherche est obligatoire.")
    data_path = args.data
    if data_path is None:
        data_path = input("Chemin des données (facultatif) : ").strip()
    data_description = args.data_description
    if data_description is None:
        data_description = input("Description des données (facultatif) : ").strip()
    target = args.target or input("Colonne cible (facultatif) : ").strip()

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
    auditor = AuditeurFuiteAgent(
        router, language=language, protocol=config.get("protocol", {})
    )
    writer = RedacteurAgent(router, language=language)

    plan = mock_plan(question) if mock else plan_agent.create_plan(
        question,
        context=f"Données: {data_description or 'non précisées'}; cible: {target or 'non précisée'}",
    )
    write_json(run_dir / "plan.json", plan)
    approval("Validation du plan", json.dumps(plan, ensure_ascii=False, indent=2), copilot)

    results_path = run_dir / "raw_results.json"
    script = mock_script() if mock else coder.generate_script(
        question, plan, data_description=data_description or "",
        data_path=str(Path(data_path).resolve()) if data_path else "",
        target_column=target or "", output_path=str(results_path.resolve()),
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

    timeout = 15 if mock else int(config.get("execution", {}).get("timeout_seconds", 300))
    results = run_script(script_path, results_path, run_dir, timeout)
    write_json(run_dir / "execution_summary.json", results)
    approval("Validation des résultats", json.dumps(results, ensure_ascii=False, indent=2), copilot)

    if mock:
        report = mock_report(question, results)
    else:
        report = writer.write_report(
            question, plan, results,
            output_format=config.get("report", {}).get("format", "markdown"),
        )
    report_path = run_dir / "rapport_final.md"
    writer.save_report(report, str(report_path), results=results)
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
