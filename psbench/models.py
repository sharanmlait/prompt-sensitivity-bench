"""Model providers. Every provider exposes the same method:

    generate(prompt: Prompt, meta: dict) -> Generation

Supported:
  ollama             local models via http://localhost:11434 (free)
  openai_compatible  OpenRouter, Groq, Gemini (OpenAI endpoint), Together, vLLM, LM Studio, ...
  mock               simulated models for testing the pipeline offline (NOT real results)
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from psbench.config import ModelConfig
from psbench.templates import Prompt


class RetryableError(Exception):
    """Rate limits, 5xx, timeouts: worth retrying with backoff."""


class FatalError(Exception):
    """Bad model name, bad API key, malformed request: retrying won't help."""


@dataclass
class Generation:
    text: str
    latency_s: float
    usage: dict[str, Any] = field(default_factory=dict)


def _post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    try:
        r = requests.post(url, json=body, headers=headers, timeout=timeout)
    except (requests.ConnectionError, requests.Timeout) as e:
        raise RetryableError(f"network: {e}") from e
    if r.status_code == 429 or r.status_code >= 500:
        raise RetryableError(f"HTTP {r.status_code}: {r.text[:300]}")
    if r.status_code >= 400:
        raise FatalError(f"HTTP {r.status_code}: {r.text[:500]}")
    try:
        return r.json()
    except ValueError as e:
        raise RetryableError(f"invalid JSON from server: {r.text[:200]}") from e


class OllamaModel:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.url = (cfg.base_url or "http://localhost:11434").rstrip("/") + "/api/chat"

    def generate(self, prompt: Prompt, meta: dict) -> Generation:
        c = self.cfg
        options = {"temperature": c.temperature, "num_predict": c.max_tokens}
        if c.seed is not None:
            options["seed"] = c.seed
        body: dict[str, Any] = {
            "model": c.model,
            "messages": prompt.messages(),
            "stream": False,
            "options": options,
        }
        if "think" in c.extra:  # for reasoning models (qwen3, deepseek-r1): think: false
            body["think"] = c.extra["think"]
        t0 = time.perf_counter()
        data = _post(self.url, body, {}, c.timeout)
        dt = time.perf_counter() - t0
        if "error" in data:
            raise FatalError(data["error"])
        text = (data.get("message") or {}).get("content") or ""
        usage = {"prompt_tokens": data.get("prompt_eval_count"),
                 "completion_tokens": data.get("eval_count")}
        return Generation(text, dt, usage)


class OpenAICompatibleModel:
    def __init__(self, cfg: ModelConfig):
        if not cfg.base_url:
            raise ValueError(f"Model '{cfg.name}': openai_compatible needs base_url")
        self.cfg = cfg
        self.url = cfg.base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Content-Type": "application/json"}
        key = cfg.api_key
        if key:
            self.headers["Authorization"] = f"Bearer {key}"
        self.headers.update(cfg.extra.get("headers", {}) or {})

    def generate(self, prompt: Prompt, meta: dict) -> Generation:
        c = self.cfg
        body: dict[str, Any] = {
            "model": c.model,
            "messages": prompt.messages(),
            "temperature": c.temperature,
            "max_tokens": c.max_tokens,
        }
        if c.seed is not None:
            body["seed"] = c.seed
        body.update(c.extra.get("body", {}) or {})
        t0 = time.perf_counter()
        data = _post(self.url, body, self.headers, c.timeout)
        dt = time.perf_counter() - t0
        if "error" in data:
            raise RetryableError(str(data["error"])[:300])
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError) as e:
            raise RetryableError(f"unexpected response: {str(data)[:300]}") from e
        text = msg.get("content") or ""
        return Generation(text, dt, data.get("usage") or {})


# --------------------------------------------------------------------------- mock

def _u(*parts: Any) -> float:
    """Deterministic uniform(0,1) from any hashable parts."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:13], 16) / float(16 ** 13)


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


class MockModel:
    """Simulated model so the whole pipeline can be tested without a GPU or API key.

    extra params:
      skill:        base accuracy-ish (0..1)
      sensitivity:  how much templates shift accuracy and how independent answers are
      format_fail:  {template: probability of an unparseable reply}
      position_bias: probability a wrong answer goes to the first option
    """

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        e = cfg.extra
        self.skill = float(e.get("skill", 0.7))
        self.sens = float(e.get("sensitivity", 0.3))
        self.format_fail = e.get("format_fail", {}) or {}
        self.position_bias = float(e.get("position_bias", 0.3))
        self.noise = float(e.get("nondeterminism", 0.0))

    def generate(self, prompt: Prompt, meta: dict) -> Generation:
        q = meta["question"]
        name, tpl, qid = self.cfg.name, prompt.template, q["id"]
        rep = meta.get("repeat", 0) if _u(name, qid, tpl, "nd") < self.noise else 0

        if _u(name, qid, tpl, rep, "fmt") < float(self.format_fail.get(tpl, 0.0)):
            text = "This one is tricky. Several options could be argued depending on context."
            return Generation(text, 0.0, {})

        difficulty = (_u("difficulty", qid) - 0.5) * 3.0
        offset = (_u(name, tpl, "offset") - 0.5) * 2.0 * self.sens * 2.0
        p = 1 / (1 + math.exp(-(_logit(self.skill) + offset - difficulty)))
        shared = _u(name, qid, "shared")
        own = _u(name, qid, tpl, rep, "own")
        mix = min(0.9, self.sens)
        correct = ((1 - mix) * shared + mix * own) < p

        index_to_label = {i: lab for lab, i in prompt.label_to_index.items()}
        if correct:
            label = index_to_label[q["answer"]]
        else:
            wrong = [lab for lab in prompt.labels if prompt.label_to_index[lab] != q["answer"]]
            if prompt.labels[0] in wrong and _u(name, qid, tpl, rep, "pos") < self.position_bias:
                label = prompt.labels[0]
            else:
                label = wrong[int(_u(name, qid, tpl, rep, "w") * len(wrong))]

        choice_text = q["choices"][prompt.label_to_index[label]]
        style = _u(name, qid, tpl, "style")
        if prompt.output == "json":
            text = f'{{"answer": "{label}"}}' if style < 0.7 else f'```json\n{{"answer": "{label}"}}\n```'
        elif style < 0.5:
            text = label
        elif style < 0.75:
            text = f"The answer is {label}."
        elif style < 0.9:
            text = f"**{label}) {choice_text}**"
        else:
            text = f"{label}. {choice_text}"
        return Generation(text, 0.0, {})


PROVIDERS = {
    "ollama": OllamaModel,
    "openai_compatible": OpenAICompatibleModel,
    "mock": MockModel,
}


def build_model(cfg: ModelConfig):
    if cfg.provider not in PROVIDERS:
        raise ValueError(f"Unknown provider '{cfg.provider}'. Use one of {list(PROVIDERS)}")
    return PROVIDERS[cfg.provider](cfg)
