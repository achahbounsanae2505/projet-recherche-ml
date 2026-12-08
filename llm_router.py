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
    SUPPORTED_PROVIDERS = {"mock", "openai", "anthropic", "deepseek", "ollama"}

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
        if model.provider in {"mock", "ollama"}:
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

        if model.provider == "ollama":
            key = "ollama"
            base_url = model.base_url or "http://localhost:11434/v1"
        else:
            env_name = model.api_key_env or (
                "DEEPSEEK_API_KEY" if model.provider == "deepseek" else "OPENAI_API_KEY"
            )
            key = os.getenv(env_name)
            if not key:
                raise RuntimeError(f"Variable manquante : {env_name}")
            base_url = model.base_url
        client = OpenAI(
            api_key=key, base_url=base_url,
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
