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
