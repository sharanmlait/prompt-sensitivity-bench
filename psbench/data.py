"""Build the fixed question set (data/questions.jsonl).

Each line:
  {"id": "mmlu_00042", "source": "mmlu", "subject": "college_biology",
   "question": "...", "choices": ["...", "...", "...", "..."], "answer": 2}

`answer` is the 0-based index into `choices`. Templates assign labels (A/B/C or 1/2/3)
at prompt time, so the stored data is label-free.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path

DEFAULT_MIX = {"mmlu": 100, "arc": 50, "csqa": 50}


def _need_datasets():
    try:
        from datasets import load_dataset  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise SystemExit(
            "The 'datasets' package is needed to download questions: pip install datasets"
        ) from e
    from datasets import load_dataset
    return load_dataset


def _load_mmlu(n: int, rng: random.Random) -> list[dict]:
    load_dataset = _need_datasets()
    ds = load_dataset("cais/mmlu", "all", split="test")
    rows = list(ds)
    rng.shuffle(rows)
    subjects = {r["subject"] for r in rows}
    cap = max(1, math.ceil(n / len(subjects)))  # spread across subjects
    taken, per_subject = [], Counter()
    for r in rows:
        if per_subject[r["subject"]] >= cap:
            continue
        per_subject[r["subject"]] += 1
        taken.append(r)
        if len(taken) == n:
            break
    return [
        {
            "id": f"mmlu_{i:05d}",
            "source": "mmlu",
            "subject": r["subject"],
            "question": r["question"].strip(),
            "choices": [c.strip() for c in r["choices"]],
            "answer": int(r["answer"]),
        }
        for i, r in enumerate(taken)
    ]


def _load_labelled(name: str, config: str | None, split: str, source: str, n: int,
                   rng: random.Random) -> list[dict]:
    load_dataset = _need_datasets()
    ds = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
    rows = [r for r in ds if r["answerKey"] in r["choices"]["label"]]
    rng.shuffle(rows)
    out = []
    for r in rows[:n]:
        labels = r["choices"]["label"]
        out.append(
            {
                "id": f"{source}_{r['id']}",
                "source": source,
                "subject": r.get("question_concept") or source,
                "question": r["question"].strip(),
                "choices": [t.strip() for t in r["choices"]["text"]],
                "answer": labels.index(r["answerKey"]),
            }
        )
    return out


def build_real(mix: dict[str, int], seed: int) -> list[dict]:
    rng = random.Random(seed)
    questions: list[dict] = []
    if mix.get("mmlu"):
        questions += _load_mmlu(mix["mmlu"], rng)
    if mix.get("arc"):
        questions += _load_labelled("allenai/ai2_arc", "ARC-Challenge", "test", "arc", mix["arc"], rng)
    if mix.get("csqa"):
        # test split has no labels, so validation is the standard choice
        questions += _load_labelled("tau/commonsense_qa", None, "validation", "csqa", mix["csqa"], rng)
    return questions


def build_synthetic(n: int, seed: int) -> list[dict]:
    """Placeholder questions for testing the pipeline offline. Not real benchmark data."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        k = rng.choice([4, 4, 4, 5])
        out.append(
            {
                "id": f"syn_{i:05d}",
                "source": rng.choice(["mmlu", "arc", "csqa"]),
                "subject": "synthetic",
                "question": f"Synthetic question #{i}: which option is the correct one?",
                "choices": [f"Synthetic option {i}-{j}" for j in range(k)],
                "answer": rng.randrange(k),
            }
        )
    return out


def validate(questions: list[dict]) -> None:
    ids = [q["id"] for q in questions]
    dupes = [i for i, c in Counter(ids).items() if c > 1]
    if dupes:
        raise ValueError(f"Duplicate question ids: {dupes[:5]}")
    for q in questions:
        if not (2 <= len(q["choices"]) <= 10):
            raise ValueError(f"{q['id']}: needs 2-10 choices, has {len(q['choices'])}")
        if not (0 <= q["answer"] < len(q["choices"])):
            raise ValueError(f"{q['id']}: answer index out of range")


def save(questions: list[dict], path: Path) -> None:
    validate(questions)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")


def load_questions(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: python -m psbench prepare")
    qs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    validate(qs)
    return qs
