"""Extract the chosen option from a raw model reply.

Rules, tried in order (the first that matches wins):
  1. <think>…</think> blocks are removed (reasoning models).
  2. JSON object with an "answer" key.
  3. The whole reply is just a label:            "C", "(3)", "**B**"
  4. The reply starts with a label + delimiter:  "C) Paris", "2. Paris", "**B** because…"
  5. An explicit phrase:                         "The answer is C", "correct option: (2)"
  6. Exactly one option's full text appears in the reply.
  7. Exactly one distinct label appears as a standalone token followed by ) . or :
Anything else is UNPARSEABLE. We never guess: a parse failure is reported separately
from a wrong answer, because "can't follow the format" is a different finding from
"doesn't know the answer".
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from psbench.templates import Prompt

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
JSON_OBJ_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


@dataclass
class ParseResult:
    label: str | None
    index: int | None          # original choice index, None if unparseable
    method: str

    @property
    def ok(self) -> bool:
        return self.index is not None


def _alt(labels: list[str]) -> str:
    # longest first so "10" wins over "1"
    return "|".join(re.escape(lab) for lab in sorted(labels, key=len, reverse=True))


def _norm_label(value: object, labels: list[str]) -> str | None:
    s = str(value).strip().strip("*()[]{}\"'`.:,").strip()
    if s in labels:
        return s
    if s.upper() in labels:
        return s.upper()
    return None


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def clean(text: str) -> str:
    text = THINK_RE.sub("", text or "")
    if re.match(r"\s*<think>", text, re.IGNORECASE):  # unclosed: ran out of tokens while thinking
        return ""
    return text.strip()


def parse_answer(text: str, prompt: Prompt, choices: list[str] | None = None) -> ParseResult:
    labels = prompt.labels
    mapping = prompt.label_to_index
    t = clean(text)

    def done(label: str | None, method: str) -> ParseResult:
        if label is None or label not in mapping:
            return ParseResult(None, None, "unparseable")
        return ParseResult(label, mapping[label], method)

    if not t:
        return done(None, "empty")

    # 2. JSON
    for m in JSON_OBJ_RE.finditer(t):
        try:
            obj = json.loads(m.group(0))
        except ValueError:
            continue
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k).lower() == "answer":
                    lab = _norm_label(v, labels)
                    if lab:
                        return done(lab, "json")

    L = _alt(labels)

    # 3. whole reply is a label (case-insensitive is safe here)
    m = re.fullmatch(rf"[\s*(\[\"'`]*({L})[\s*)\]\"'`.:]*", t, re.IGNORECASE)
    if m:
        return done(_norm_label(m.group(1), labels), "bare")

    # 4. leading label followed by a delimiter (case-sensitive: "A cat..." must not match)
    m = re.match(rf"[\s*(\[]*({L})\s*[)\].:\-*]", t)
    if m:
        return done(m.group(1), "leading")

    # 5. explicit phrase; take the last one (conclusions come at the end)
    phrase = re.compile(
        rf"(?i:answer|option|choice)\s*(?i:is|would be|should be)?\s*[:=\-]?\s*[*(\[\"'`]*"
        rf"({L})(?![A-Za-z0-9])"
    )
    found = phrase.findall(t)
    if found:
        return done(_norm_label(found[-1], labels), "phrase")

    # 6. option text match
    if choices:
        nt = _norm_text(t)
        hits = []
        for lab in labels:
            ct = _norm_text(choices[mapping[lab]])
            if len(ct) >= 2 and re.search(rf"(?<!\w){re.escape(ct)}(?!\w)", nt):
                hits.append(lab)
        if len(hits) == 1:
            return done(hits[0], "choice_text")

    # 7. a single distinct standalone label with a delimiter
    #    ...and no OTHER label appears anywhere ("Either A or B." stays unparseable)
    tokens = set(re.findall(rf"(?<![A-Za-z0-9])({L})(?=[).:])", t))
    anywhere = set(re.findall(rf"(?<![A-Za-z0-9])({L})(?![A-Za-z0-9])", t))
    if len(tokens) == 1 and anywhere == tokens:
        return done(tokens.pop(), "token")

    return done(None, "unparseable")
