"""Load and validate config.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    name: str                      # display name, also used as results filename
    provider: str                  # "ollama" | "openai_compatible" | "mock"
    model: str                     # model tag / id sent to the provider
    base_url: str | None = None
    api_key_env: str | None = None
    concurrency: int = 1
    repeats: int = 1               # >1 measures run-to-run determinism
    temperature: float = 0.0
    max_tokens: int = 64
    seed: int | None = 42
    timeout: float = 120.0
    extra: dict[str, Any] = field(default_factory=dict)  # provider-specific options

    @property
    def api_key(self) -> str | None:
        if not self.api_key_env:
            return None
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(
                f"Model '{self.name}' needs env var {self.api_key_env} (put it in .env or export it)."
            )
        return key


@dataclass
class Config:
    questions_path: Path
    results_dir: Path
    report_dir: Path
    templates: list[str]
    models: list[ModelConfig]
    bootstrap_samples: int = 2000
    bootstrap_seed: int = 0
    alpha: float = 0.05
    examples_per_model: int = 3


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader so we don't need python-dotenv."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_config(path: str | Path) -> Config:
    path = Path(path)
    root = path.parent
    _load_dotenv(root / ".env")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))

    defaults = raw.get("model_defaults", {}) or {}
    models = []
    known = set(ModelConfig.__dataclass_fields__) - {"extra"}
    for m in raw["models"]:
        if not m.get("enabled", True):
            continue
        merged = {**defaults, **m}
        merged.pop("enabled", None)
        extra = merged.pop("extra", {}) or {}
        unknown = {k: merged.pop(k) for k in list(merged) if k not in known}
        extra.update(unknown)
        models.append(ModelConfig(**merged, extra=extra))

    names = [m.name for m in models]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate model names in config: {names}")

    a = raw.get("analysis", {}) or {}
    return Config(
        questions_path=root / raw.get("questions_path", "data/questions.jsonl"),
        results_dir=root / raw.get("results_dir", "results"),
        report_dir=root / raw.get("report_dir", "report"),
        templates=raw.get("templates", ["T1", "T2", "T3", "T4", "T5"]),
        models=models,
        bootstrap_samples=a.get("bootstrap_samples", 2000),
        bootstrap_seed=a.get("bootstrap_seed", 0),
        alpha=a.get("alpha", 0.05),
        examples_per_model=a.get("examples_per_model", 3),
    )
