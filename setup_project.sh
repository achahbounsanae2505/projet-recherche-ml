#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-projet-recherche-ml}"
mkdir -p "$PROJECT_DIR/agents"
cd "$PROJECT_DIR"

cat <<'EOF' > config.yaml
project:
  name: "Mon laboratoire de recherche ML"
  language: "fr"
  output_dir: "results"

copilot:
  enabled: true

budget:
  max_usd: 5.00
  alert_thresholds_usd: [1.00, 3.00]
  estimation_safety_factor: 1.25

models:
  mock:
    provider: "mock"
    model: "mock"

  openai_reasoning:
    provider: "openai"
    model: "o3-mini"
    api_key_env: "OPENAI_API_KEY"
    input_usd_per_million: null
    output_usd_per_million: null

  openai_fast:
    provider: "openai"
    model: "gpt-4o-mini"
    api_key_env: "OPENAI_API_KEY"
    input_usd_per_million: null
    output_usd_per_million: null

  anthropic_claude:
    provider: "anthropic"
    model: "claude-3-5-sonnet-latest"
    api_key_env: "ANTHROPIC_API_KEY"
    input_usd_per_million: null
    output_usd_per_million: null

  deepseek_chat:
    provider: "deepseek"
    model: "deepseek-chat"
    api_key_env: "DEEPSEEK_API_KEY"
    base_url: "https://api.deepseek.com"
    input_usd_per_million: null
    output_usd_per_million: null

phases:
  planification: "mock"
  audit: "mock"
  generation_code: "mock"
  interpretation_resultats: "mock"
  redaction_rapport: "mock"
  relecture: "mock"

llm:
  max_output_tokens: 2048
  timeout_seconds: 60
  retries: 2
  temperature: 0.2

workflow:
  max_revisions: 2
  max_audit_revisions: 3

execution:
  timeout_seconds: 300

protocol:
  require_split: true
  require_seed: true
  require_random_state_on_split: false
  block_on_warnings: false

report:
  format: "markdown"
EOF

cat <<'EOF' > llm_router.py
"""Routeur LLM pour Claude, OpenAI, DeepSeek et un mode mock gratuit."""
from __future__ import annotations

from dataclasses import dataclass
import os
import threading
import time
from typing import Any, Mapping


class BudgetExceededError(RuntimeError):
    """Le budget configuré ne permet pas de lancer l'appel."""


class ModelConfigurationError(ValueError):
    """Configuration de modèle incomplète ou incorrecte."""


@dataclass(frozen=True)
class ModelConfig:
    alias: str
    provider: str
    model: str
    api_key_env: str | None = None
    base_url: str | None = None
    input_usd_per_million: float | None = None
    output_usd_per_million: float | None = None


class LLMRouter:
    SUPPORTED_PROVIDERS = {"mock", "openai", "anthropic", "deepseek"}

    def __init__(
        self,
        *,
        models: Mapping[str, Mapping[str, Any]],
        phases: Mapping[str, str],
        max_budget_usd: float = 5.0,
        alert_thresholds_usd=(),
        estimation_safety_factor: float = 1.25,
        max_output_tokens: int = 2048,
        timeout_seconds: float = 60,
        retries: int = 2,
        temperature: float | None = 0.2,
    ) -> None:
        self.models = {
            alias: self._normalize_model(alias, raw)
            for alias, raw in models.items()
        }
        self.phases = dict(phases)
        self.max_budget_usd = float(max_budget_usd)
        self.alert_thresholds_usd = tuple(sorted(map(float, alert_thresholds_usd)))
        self.estimation_safety_factor = float(estimation_safety_factor)
        self.max_output_tokens = int(max_output_tokens)
        self.timeout_seconds = float(timeout_seconds)
        self.retries = max(1, int(retries))
        self.temperature = temperature
        self._lock = threading.Lock()
        self._spent = 0.0
        self._reserved = 0.0
        self._calls: list[dict[str, Any]] = []
        self._alerts: set[float] = set()

        missing = set(self.phases.values()) - set(self.models)
        if missing:
            raise ModelConfigurationError(f"Alias de modèle absent : {sorted(missing)}")

    @classmethod
    def _normalize_model(cls, alias, raw) -> ModelConfig:
        provider = str(raw.get("provider", "")).lower()
        if provider not in cls.SUPPORTED_PROVIDERS:
            raise ModelConfigurationError(f"Fournisseur invalide pour {alias}: {provider}")
        model = str(raw.get("model", "")).strip()
        if not model:
            raise ModelConfigurationError(f"Le modèle {alias} n'a pas d'identifiant.")
        def price(field):
            value = raw.get(field)
            if value is None:
                return None
            value = float(value)
            if value < 0:
                raise ModelConfigurationError(f"{field} ne peut pas être négatif.")
            return value
        return ModelConfig(
            alias=alias, provider=provider, model=model,
            api_key_env=raw.get("api_key_env"),
            base_url=raw.get("base_url"),
            input_usd_per_million=price("input_usd_per_million"),
            output_usd_per_million=price("output_usd_per_million"),
        )

    @classmethod
    def from_yaml(cls, path="config.yaml"):
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("Installez PyYAML : python -m pip install pyyaml") from exc
        with open(path, encoding="utf-8") as stream:
            config = yaml.safe_load(stream) or {}
        budget, llm = config.get("budget", {}), config.get("llm", {})
        return cls(
            models=config.get("models", {}),
            phases=config.get("phases", {}),
            max_budget_usd=budget.get("max_usd", 5),
            alert_thresholds_usd=budget.get("alert_thresholds_usd", []),
            estimation_safety_factor=budget.get("estimation_safety_factor", 1.25),
            max_output_tokens=llm.get("max_output_tokens", 2048),
            timeout_seconds=llm.get("timeout_seconds", 60),
            retries=llm.get("retries", 2),
            temperature=llm.get("temperature", 0.2),
        )

    @staticmethod
    def _tokens(text):
        return max(1, (len(text) + 2) // 3) if text else 0

    @staticmethod
    def _mock(phase, prompt):
        del prompt
        return (
            f"[MOCK — {phase}] Réponse locale de démonstration. "
            "Aucun fournisseur distant n'a été appelé."
        )

    def _cost(self, model, input_tokens, output_tokens):
        if model.provider == "mock":
            return 0.0
        if model.input_usd_per_million is None or model.output_usd_per_million is None:
            raise ModelConfigurationError(
                f"Tarifs non configurés pour {model.alias}; renseignez les prix "
                "actuels entrée/sortie dans config.yaml."
            )
        return (
            input_tokens * model.input_usd_per_million
            + output_tokens * model.output_usd_per_million
        ) / 1_000_000

    def _reserve(self, amount, phase):
        with self._lock:
            if self._spent + self._reserved + amount > self.max_budget_usd:
                raise BudgetExceededError(
                    f"Budget insuffisant pour {phase}: plafond "
                    f"${self.max_budget_usd:.2f}."
                )
            self._reserved += amount

    def _settle(self, reservation, cost, phase, model, in_tokens, out_tokens, estimated):
        with self._lock:
            self._reserved = max(0.0, self._reserved - reservation)
            self._spent += cost
            self._calls.append({
                "phase": phase, "provider": model.provider, "model": model.model,
                "input_tokens": in_tokens, "output_tokens": out_tokens,
                "cost_usd_estimate": round(cost, 8),
                "usage_was_estimated": estimated,
            })
            for threshold in self.alert_thresholds_usd:
                if self._spent >= threshold and threshold not in self._alerts:
                    self._alerts.add(threshold)
                    print(f"[budget] Coût estimé : ${self._spent:.4f}")

    def _call(self, model, system_prompt, prompt, output_limit, temperature):
        if model.provider == "anthropic":
            try:
                import anthropic
            except ImportError as exc:
                raise RuntimeError("Installez anthropic : pip install anthropic") from exc
            env_name = model.api_key_env or "ANTHROPIC_API_KEY"
            key = os.getenv(env_name)
            if not key:
                raise RuntimeError(f"Variable manquante : {env_name}")
            client = anthropic.Anthropic(
                api_key=key, timeout=self.timeout_seconds, max_retries=0
            )
            params = {
                "model": model.model, "system": system_prompt,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": output_limit,
            }
            if temperature is not None:
                params["temperature"] = temperature
            response = client.messages.create(**params)
            text = "".join(
                part.text for part in response.content
                if getattr(part, "type", None) == "text"
            )
            usage = response.usage
            return text, getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None)

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Installez openai : python -m pip install openai") from exc

        env_name = model.api_key_env or (
            "DEEPSEEK_API_KEY" if model.provider == "deepseek" else "OPENAI_API_KEY"
        )
        key = os.getenv(env_name)
        if not key:
            raise RuntimeError(f"Variable manquante : {env_name}")
        client = OpenAI(
            api_key=key, base_url=model.base_url,
            timeout=self.timeout_seconds, max_retries=0,
        )
        params = {
            "model": model.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        # o1/o3 utilisent max_completion_tokens; modèles ordinaires et
        # compatibles OpenAI (dont DeepSeek) utilisent max_tokens.
        if model.model.lower().startswith(("o1", "o3")):
            params["max_completion_tokens"] = output_limit
        else:
            params["max_tokens"] = output_limit
            if temperature is not None:
                params["temperature"] = temperature
        response = client.chat.completions.create(**params)
        text = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        return (
            text,
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
        )

    def generate(
        self, *, phase, system_prompt, prompt,
        max_output_tokens=None, temperature=None,
    ):
        if phase not in self.phases:
            raise KeyError(f"Phase inconnue : {phase}")
        model = self.models[self.phases[phase]]
        output_limit = int(max_output_tokens or self.max_output_tokens)
        temp = self.temperature if temperature is None else temperature
        input_est = self._tokens(system_prompt + "\n" + prompt)
        output_est = output_limit
        estimate = self._cost(model, input_est, output_est)
        if model.provider != "mock":
            estimate *= self.estimation_safety_factor
        self._reserve(estimate, phase)

        try:
            if model.provider == "mock":
                answer = self._mock(phase, prompt)
                in_used, out_used = input_est, self._tokens(answer)
                estimated = True
            else:
                last_error = None
                for attempt in range(self.retries):
                    try:
                        answer, in_used, out_used = self._call(
                            model, system_prompt, prompt, output_limit, temp
                        )
                        break
                    except Exception as exc:
                        last_error = exc
                        if attempt + 1 < self.retries:
                            time.sleep(min(2 ** attempt, 8))
                else:
                    raise RuntimeError(
                        f"Échec après {self.retries} tentative(s): {last_error}"
                    )
                estimated = in_used is None or out_used is None
                in_used = input_est if in_used is None else int(in_used)
                out_used = self._tokens(answer) if out_used is None else int(out_used)

            actual = self._cost(model, int(in_used), int(out_used))
            self._settle(
                estimate, actual, phase, model, int(in_used), int(out_used), estimated
            )
            return answer
        except Exception:
            with self._lock:
                self._reserved = max(0.0, self._reserved - estimate)
            raise

    def budget_report(self):
        with self._lock:
            return {
                "spent_usd_estimate": round(self._spent, 8),
                "reserved_usd_estimate": round(self._reserved, 8),
                "max_budget_usd": self.max_budget_usd,
                "remaining_usd_estimate": round(
                    max(0.0, self.max_budget_usd - self._spent - self._reserved), 8
                ),
                "calls_count": len(self._calls),
                "calls": list(self._calls),
            }
EOF

cat <<'EOF' > agents/__init__.py
"""Agents spécialisés du projet de recherche ML."""
from agents.auditeur_fuite import AuditReport, AuditeurFuiteAgent
from agents.base import BaseAgent
from agents.codeur import CodeurAgent
from agents.planificateur import PlanificateurAgent
from agents.redacteur import RedacteurAgent, ReportVerificationError

__all__ = [
    "AuditReport", "AuditeurFuiteAgent", "BaseAgent", "CodeurAgent",
    "PlanificateurAgent", "RedacteurAgent", "ReportVerificationError",
]
EOF

cat <<'EOF' > agents/base.py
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
EOF

cat <<'EOF' > agents/planificateur.py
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
EOF

cat <<'EOF' > agents/auditeur_fuite.py
"""Audit AST heuristique avant exécution; ce n'est pas une preuve d'absence de fuite."""
from __future__ import annotations
import ast
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping
from agents.base import BaseAgent


@dataclass
class AuditReport:
    passed: bool
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checked_rules: list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)

    def __str__(self):
        lines = [f"Audit d'intégrité : {'PASS' if self.passed else 'FAIL'}"]
        lines += [f"VIOLATION : {x}" for x in self.violations]
        lines += [f"AVERTISSEMENT : {x}" for x in self.warnings]
        lines.append("Un audit statique ne prouve pas l'absence de fuite.")
        return "\n".join(lines)


class _Inspector(ast.NodeVisitor):
    splits = {"train_test_split", "stratifiedkfold", "kfold", "timeseriessplit",
              "groupkfold", "stratifiedgroupkfold"}
    preprocessors = {"standardscaler", "minmaxscaler", "robustscaler",
                     "onehotencoder", "ordinalencoder", "simpleimputer",
                     "knnimputer", "pca", "selectkbest"}
    resamplers = {"smote", "smotenc", "adasyn", "randomoversampler",
                  "randomundersampler"}

    def __init__(self):
        self.split_lines, self.fit_lines, self.resample_lines = [], [], []
        self.seeds, self.random_states = [], []

    @staticmethod
    def name(node):
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            return _Inspector.name(node.value) + "." + node.attr
        if isinstance(node, ast.Call):
            return _Inspector.name(node.func)
        return ""

    def visit_Call(self, node):
        short = self.name(node.func).rsplit(".", 1)[-1].lower()
        line = getattr(node, "lineno", 0)
        if short in self.splits or short == "split":
            self.split_lines.append(line)
        if short in {"seed", "manual_seed", "set_seed"}:
            self.seeds.append(line)
        if any(k.arg == "random_state" for k in node.keywords if k.arg):
            self.random_states.append(line)
        if short in self.preprocessors and isinstance(node.func, ast.Attribute):
            self.fit_lines.append((line, short))
        if short in self.resamplers:
            self.resample_lines.append((line, short))
        if isinstance(node.func, ast.Attribute):
            receiver = self.name(node.func.value).rsplit(".", 1)[-1].lower()
            method = node.func.attr.lower()
            if receiver in self.preprocessors and method in {"fit", "fit_transform"}:
                self.fit_lines.append((line, receiver + "." + method))
            if receiver in self.resamplers and method in {"fit_resample", "fit"}:
                self.resample_lines.append((line, receiver + "." + method))
        self.generic_visit(node)


class AuditeurFuiteAgent(BaseAgent):
    def __init__(self, router, *, language="fr", protocol: Mapping[str, Any] | None = None):
        super().__init__(router, "audit", language=language)
        self.protocol = dict(protocol or {})

    def system_prompt(self):
        return f"Audite le code ML avec prudence. Réponds en {self.language}."

    def audit_code(self, code, *, protocol=None):
        if not isinstance(code, str) or not code.strip():
            return AuditReport(False, ["Code vide ou invalide."])
        cfg = {**self.protocol, **(protocol or {})}
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return AuditReport(False, [f"Syntaxe invalide ligne {exc.lineno}: {exc.msg}"])
        visitor = _Inspector()
        visitor.visit(tree)
        violations, warnings = [], []
        split = min(visitor.split_lines) if visitor.split_lines else None
        if cfg.get("require_split", True) and split is None:
            violations.append("Aucun split ou appel de validation croisée connu repéré.")
        for line, operation in visitor.fit_lines + visitor.resample_lines:
            if split is not None and line < split:
                violations.append(
                    f"{operation} ligne {line} apparaît avant le split ligne {split}."
                )
        if cfg.get("require_seed", True) and not (visitor.seeds or visitor.random_states):
            violations.append("Aucune graine explicite repérée.")
        if cfg.get("require_random_state_on_split", False) and split is not None:
            if not visitor.random_states:
                violations.append("random_state requis mais non repéré.")
        if not visitor.fit_lines and not visitor.resample_lines:
            warnings.append("Aucun préprocesseur connu repéré; couverture limitée.")
        if cfg.get("block_on_warnings") and warnings:
            violations.extend("Avertissement bloquant : " + x for x in warnings)
        return AuditReport(not violations, violations, warnings,
                           ["syntaxe", "ordre split/prétraitement", "graine"])
EOF

cat <<'EOF' > agents/codeur.py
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
EOF

cat <<'EOF' > agents/redacteur.py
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
EOF

cat <<'EOF' > main.py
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
EOF

cat <<'EOF' > .env.example
# Copiez ce fichier en .env pour référence locale.
# Le programme lit les variables d'environnement du shell; il ne charge pas
# automatiquement le fichier .env.
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
DEEPSEEK_API_KEY=
EOF

cat <<'EOF' > .gitignore
.env
.env.*
!.env.example
results/
data/
*.csv
*.parquet
*.pkl
*.pickle
__pycache__/
*.py[cod]
.venv/
venv/
env/
.pytest_cache/
.mypy_cache/
.ruff_cache/
.vscode/
.idea/
.DS_Store
Thumbs.db
EOF

cat <<'EOF' > README.md
# Laboratoire de recherche ML

Projet autonome d'assistance à la recherche en apprentissage automatique :
planification, génération de code, audit statique anti-fuite, exécution locale
avec confirmation humaine et rédaction basée sur des résultats structurés.

Ce projet s'inspire d'Agent Laboratory de Schmidgall et al. (2025). Toute
réutilisation de code de ce projet doit respecter sa licence MIT et conserver
les avis de copyright et de licence applicables.

## Prérequis et installation

Python 3.10 ou plus récent est recommandé.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install pyyaml openai anthropic
```
EOF