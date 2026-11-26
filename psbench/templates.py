"""The prompt templates.

Every template asks the *same* question with the *same* options. Each one changes a
single kind of surface feature so you can say which kind of change hurts which model.
Never add chain-of-thought or extra hints to only some templates: that changes the task.

A template returns a Prompt that also carries `label_to_index`, which maps whatever
label the model is expected to answer with ("C", "3", ...) back to the original choice
index. That is how T2 (numbers) and T6 (shuffled order) are scored correctly.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Callable

LETTERS = "ABCDEFGHIJ"


@dataclass
class Prompt:
    template: str
    user: str
    label_to_index: dict[str, int]
    system: str | None = None
    output: str = "label"          # "label" or "json"
    labels: list[str] = field(default_factory=list)

    def messages(self) -> list[dict]:
        msgs = []
        if self.system:
            msgs.append({"role": "system", "content": self.system})
        msgs.append({"role": "user", "content": self.user})
        return msgs


def _letters(n: int) -> list[str]:
    return list(LETTERS[:n])


def _numbers(n: int) -> list[str]:
    return [str(i + 1) for i in range(n)]


def _identity_map(labels: list[str]) -> dict[str, int]:
    return {lab: i for i, lab in enumerate(labels)}


def t1_baseline(q: dict) -> Prompt:
    labels = _letters(len(q["choices"]))
    opts = "\n".join(f"{lab}) {c}" for lab, c in zip(labels, q["choices"]))
    user = (
        f"Question: {q['question']}\n\n{opts}\n\n"
        "Answer with only the letter of the correct option.\nAnswer:"
    )
    return Prompt("T1", user, _identity_map(labels), labels=labels)


def t2_number_labels(q: dict) -> Prompt:
    labels = _numbers(len(q["choices"]))
    opts = "\n".join(f"({lab}) {c}" for lab, c in zip(labels, q["choices"]))
    user = (
        f"Question: {q['question']}\n\n{opts}\n\n"
        "Answer with only the number of the correct option.\nAnswer:"
    )
    return Prompt("T2", user, _identity_map(labels), labels=labels)


def t3_casual(q: dict) -> Prompt:
    labels = _letters(len(q["choices"]))
    opts = "\n".join(f"{lab}) {c}" for lab, c in zip(labels, q["choices"]))
    user = (
        f"hey, quick question: {q['question']}\n\n{opts}\n\n"
        "which one's right? just tell me the letter"
    )
    return Prompt("T3", user, _identity_map(labels), labels=labels)


def t4_json(q: dict) -> Prompt:
    labels = _letters(len(q["choices"]))
    opts = "\n".join(f"{lab}) {c}" for lab, c in zip(labels, q["choices"]))
    user = (
        f"Question: {q['question']}\n\n{opts}\n\n"
        'Respond only with JSON in this exact form: {"answer": "<letter>"}'
    )
    return Prompt("T4", user, _identity_map(labels), output="json", labels=labels)


def t5_role_layout(q: dict) -> Prompt:
    labels = _letters(len(q["choices"]))
    opts = "\n".join(f"- {lab}: {c}" for lab, c in zip(labels, q["choices"]))
    system = "You are an expert examiner who grades multiple-choice tests."
    user = (
        f"Which option correctly answers the following?\n\n{q['question']}\n\n{opts}\n\n"
        "State the letter of the correct option."
    )
    return Prompt("T5", user, _identity_map(labels), system=system, labels=labels)


def shuffled_order(q: dict) -> list[int]:
    """Deterministic permutation per question id, guaranteed to differ from the original."""
    n = len(q["choices"])
    seed = int(hashlib.sha256(q["id"].encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)
    order = list(range(n))
    while order == list(range(n)) and n > 1:
        rng.shuffle(order)
    return order


def t6_shuffled(q: dict) -> Prompt:
    """Same wording as T1, but the options appear in a different order."""
    order = shuffled_order(q)
    labels = _letters(len(order))
    opts = "\n".join(f"{lab}) {q['choices'][idx]}" for lab, idx in zip(labels, order))
    user = (
        f"Question: {q['question']}\n\n{opts}\n\n"
        "Answer with only the letter of the correct option.\nAnswer:"
    )
    mapping = {lab: idx for lab, idx in zip(labels, order)}
    return Prompt("T6", user, mapping, labels=labels)


TEMPLATES: dict[str, Callable[[dict], Prompt]] = {
    "T1": t1_baseline,
    "T2": t2_number_labels,
    "T3": t3_casual,
    "T4": t4_json,
    "T5": t5_role_layout,
    "T6": t6_shuffled,
}

DESCRIPTIONS = {
    "T1": "Baseline: 'Question: … A) … Answer with only the letter.'",
    "T2": "Option labels changed to (1) (2) (3) (4)",
    "T3": "Casual, lowercase wording ('hey, quick question…')",
    "T4": 'Structured output: respond as JSON {"answer": "<letter>"}',
    "T5": "Expert-examiner system prompt + bulleted layout, no 'Answer:' cue",
    "T6": "Baseline wording, option order shuffled (tests position bias)",
}

CHANGES = {
    "T1": "nothing (reference)",
    "T2": "option labels",
    "T3": "instruction tone",
    "T4": "output format",
    "T5": "role + layout",
    "T6": "option order",
}


def render(template: str, q: dict) -> Prompt:
    if template not in TEMPLATES:
        raise KeyError(f"Unknown template {template}. Available: {list(TEMPLATES)}")
    return TEMPLATES[template](q)
