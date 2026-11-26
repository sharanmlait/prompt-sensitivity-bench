"""Turn raw replies into scores, stability metrics and significance tests.

Metrics per model (computed on questions answered under EVERY template, so it's paired):
  accuracy per template   unparseable replies count as wrong (reported separately too)
  spread                  max - min template accuracy, with a bootstrap 95% CI
  std                     population std of the per-template accuracies
  consistency             % of questions with the identical (parsed) answer in every template
  flip rate               mean over template pairs of P(correct under one, wrong under other)
  McNemar                 exact paired test for every template pair, Holm-corrected
  determinism             if repeats > 1: % of calls whose answer matched across repeats
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from psbench.config import Config
from psbench.data import load_questions
from psbench.parse import parse_answer
from psbench.runner import prompt_hash, raw_path, read_records
from psbench.stats import bootstrap_indices, holm, mcnemar_exact, percentile_ci
from psbench.templates import CHANGES, DESCRIPTIONS, render


def _latest_ok(records: list[dict]) -> dict[tuple, dict]:
    out = {}
    for r in records:  # file is append-only, so later lines win
        if r.get("error") or r.get("response") is None:
            continue
        out[(r["template"], r["qid"], r.get("repeat", 0))] = r
    return out


def analyze_model(cfg: Config, name: str, questions: list[dict], templates: list[str],
                  long_rows: list[dict]) -> dict | None:
    records = read_records(raw_path(cfg.results_dir, name))
    if not records:
        return None
    latest = _latest_ok(records)
    qmap = {q["id"]: q for q in questions}
    prompts = {(t, q["id"]): render(t, q) for q in questions for t in templates}
    hashes = {k: prompt_hash(p) for k, p in prompts.items()}

    stale = 0
    parsed: dict[tuple, dict] = {}
    for (t, qid, rep), r in latest.items():
        if t not in templates or qid not in qmap:
            continue
        if r.get("prompt_hash") and r["prompt_hash"] != hashes[(t, qid)]:
            stale += 1
            continue
        q = qmap[qid]
        pr = parse_answer(r["response"], prompts[(t, qid)], q["choices"])
        parsed[(t, qid, rep)] = {
            "index": pr.index, "method": pr.method, "label": pr.label,
            "correct": pr.index == q["answer"], "response": r["response"],
            "latency": r.get("latency_s"),
        }
        long_rows.append({
            "model": name, "template": t, "qid": qid, "repeat": rep, "source": q["source"],
            "parsed_label": pr.label, "parsed_index": pr.index, "answer_index": q["answer"],
            "correct": int(pr.index == q["answer"]), "parse_method": pr.method,
        })

    complete = [q for q in questions if all((t, q["id"], 0) in parsed for t in templates)]
    n = len(complete)
    if n == 0:
        return {"model": name, "n": 0, "stale": stale,
                "warning": "No question has results for every template yet."}

    T = len(templates)
    correct = np.zeros((T, n), bool)
    ok = np.zeros((T, n), bool)
    ans = np.full((T, n), -1, int)
    methods: dict[str, Counter] = {t: Counter() for t in templates}
    for j, q in enumerate(complete):
        for i, t in enumerate(templates):
            p = parsed[(t, q["id"], 0)]
            correct[i, j] = p["correct"]
            ok[i, j] = p["index"] is not None
            ans[i, j] = -1 if p["index"] is None else p["index"]
            methods[t][p["method"]] += 1

    idx = bootstrap_indices(n, cfg.bootstrap_samples, cfg.bootstrap_seed)
    boot_acc = correct[:, idx].mean(axis=2)          # (T, samples)
    acc = correct.mean(axis=1)

    per_template = []
    sources = sorted({q["source"] for q in complete})
    src_arr = np.array([q["source"] for q in complete])
    for i, t in enumerate(templates):
        lo, hi = percentile_ci(boot_acc[i], cfg.alpha)
        n_ok = int(ok[i].sum())
        per_template.append({
            "template": t,
            "accuracy": float(acc[i]),
            "ci": [lo, hi],
            "parse_fail_rate": float(1 - ok[i].mean()),
            "accuracy_on_parsed": float(correct[i][ok[i]].mean()) if n_ok else None,
            "parse_methods": dict(methods[t]),
            "by_source": {s: float(correct[i][src_arr == s].mean()) for s in sources},
        })

    boot_spread = boot_acc.max(axis=0) - boot_acc.min(axis=0)
    spread_ci = percentile_ci(boot_spread, cfg.alpha)

    same = np.all(ans == ans[0:1, :], axis=0) & np.all(ok, axis=0)
    consistency = float(same.mean())
    boot_consistency = same[idx].mean(axis=1)

    pairs, pvals = [], []
    flip_rates = []
    for a, b in combinations(range(T), 2):
        res = mcnemar_exact(correct[a], correct[b])
        flip = float(np.mean(correct[a] != correct[b]))
        flip_rates.append(flip)
        pairs.append({"a": templates[a], "b": templates[b],
                      "acc_a": float(acc[a]), "acc_b": float(acc[b]),
                      "diff": float(acc[b] - acc[a]), "flip_rate": flip, **res})
        pvals.append(res["p"])
    for pr_, adj in zip(pairs, holm(pvals)):
        pr_["p_holm"] = adj
        pr_["significant"] = adj < cfg.alpha

    # run-to-run determinism (only if repeats were collected)
    det = None
    reps = defaultdict(list)
    for (t, qid, rep), p in parsed.items():
        reps[(t, qid)].append((rep, p))
    multi = [v for v in reps.values() if len(v) > 1]
    if multi:
        same_ans = [len({p["index"] for _, p in v}) == 1 for v in multi]
        same_txt = [len({p["response"] for _, p in v}) == 1 for v in multi]
        det = {"calls_checked": len(multi),
               "same_answer_rate": float(np.mean(same_ans)),
               "same_text_rate": float(np.mean(same_txt))}

    # most instructive examples: questions where templates disagree most
    per_q_correct = correct.sum(axis=0)
    split_order = sorted(range(n), key=lambda j: (abs(per_q_correct[j] - T / 2), complete[j]["id"]))
    examples = []
    for j in split_order[: cfg.examples_per_model]:
        if per_q_correct[j] in (0, T):
            break
        q = complete[j]
        examples.append({
            "qid": q["id"], "source": q["source"], "question": q["question"],
            "choices": q["choices"], "answer_index": q["answer"],
            "by_template": [{
                "template": t,
                "response": (parsed[(t, q["id"], 0)]["response"] or "")[:300],
                "parsed_index": parsed[(t, q["id"], 0)]["index"],
                "correct": bool(parsed[(t, q["id"], 0)]["correct"]),
            } for t in templates],
        })

    lat = [p["latency"] for p in parsed.values() if p.get("latency")]
    first = records[0]
    return {
        "model": name,
        "provider": first.get("provider"),
        "model_id": first.get("model_id"),
        "n": n,
        "n_questions_total": len(questions),
        "stale": stale,
        "templates": per_template,
        "mean_accuracy": float(acc.mean()),
        "min_accuracy": float(acc.min()),
        "max_accuracy": float(acc.max()),
        "best_template": templates[int(acc.argmax())],
        "worst_template": templates[int(acc.argmin())],
        "spread": float(acc.max() - acc.min()),
        "spread_ci": list(spread_ci),
        "std": float(acc.std()),
        "consistency": consistency,
        "consistency_ci": list(percentile_ci(boot_consistency, cfg.alpha)),
        "all_correct_rate": float(np.all(correct, axis=0).mean()),
        "all_wrong_rate": float(np.all(~correct, axis=0).mean()),
        "flip_rate": float(np.mean(flip_rates)) if flip_rates else 0.0,
        "parse_fail_rate": float(1 - ok.mean()),
        "pairs": pairs,
        "significant_pairs": int(sum(p["significant"] for p in pairs)),
        "determinism": det,
        "examples": examples,
        "mean_latency_s": float(np.mean(lat)) if lat else None,
        "run_dates": [min(r["ts"] for r in records), max(r["ts"] for r in records)],
    }


def analyze(cfg: Config, log=print) -> dict:
    questions = load_questions(cfg.questions_path)
    templates = cfg.templates
    long_rows: list[dict] = []
    models = []
    for m in cfg.models:
        res = analyze_model(cfg, m.name, questions, templates, long_rows)
        if res is None:
            log(f"[{m.name}] no results yet, skipped")
            continue
        if res.get("stale"):
            log(f"[{m.name}] WARNING: {res['stale']} replies were produced by an older version "
                f"of a template and were ignored. Rerun `run` to regenerate them.")
        if res["n"] < len(questions):
            log(f"[{m.name}] WARNING: only {res['n']}/{len(questions)} questions have all "
                f"templates; metrics use those {res['n']}.")
        models.append(res)

    models = [m for m in models if m["n"] > 0]
    models.sort(key=lambda m: m["mean_accuracy"], reverse=True)
    for rank, m in enumerate(sorted(models, key=lambda m: (m["spread"], -m["consistency"])), 1):
        m["stability_rank"] = rank

    template_summary = []
    for i, t in enumerate(templates):
        accs = [m["templates"][i]["accuracy"] for m in models]
        base = [m["templates"][0]["accuracy"] for m in models]
        template_summary.append({
            "template": t, "description": DESCRIPTIONS[t], "changes": CHANGES[t],
            "mean_accuracy": float(np.mean(accs)) if accs else None,
            "mean_delta_vs_first": float(np.mean(np.array(accs) - np.array(base))) if accs else None,
            "worst_for": [m["model"] for m in models if m["worst_template"] == t],
        })

    summary = {
        "templates": templates,
        "template_summary": template_summary,
        "n_questions": len(questions),
        "sources": dict(Counter(q["source"] for q in questions)),
        "synthetic_data": any(q["id"].startswith("syn_") for q in questions),
        "simulated_models": [m["model"] for m in models if m["provider"] == "mock"],
        "alpha": cfg.alpha,
        "bootstrap_samples": cfg.bootstrap_samples,
        "models": models,
    }
    write_outputs(cfg, summary, long_rows)
    return summary


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_outputs(cfg: Config, summary: dict, long_rows: list[dict]) -> None:
    d = cfg.results_dir
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), "utf-8")
    pct = lambda x: None if x is None else round(100 * x, 2)  # noqa: E731
    _write_csv(d / "leaderboard.csv", [{
        "model": m["model"], "model_id": m["model_id"], "n": m["n"],
        "mean_acc": pct(m["mean_accuracy"]), "min_acc": pct(m["min_accuracy"]),
        "max_acc": pct(m["max_accuracy"]), "spread": pct(m["spread"]),
        "spread_ci_lo": pct(m["spread_ci"][0]), "spread_ci_hi": pct(m["spread_ci"][1]),
        "std": pct(m["std"]), "consistency": pct(m["consistency"]),
        "flip_rate": pct(m["flip_rate"]), "parse_fail": pct(m["parse_fail_rate"]),
        "significant_pairs": m["significant_pairs"], "stability_rank": m["stability_rank"],
    } for m in summary["models"]])
    _write_csv(d / "per_template.csv", [{
        "model": m["model"], "template": t["template"], "accuracy": pct(t["accuracy"]),
        "ci_lo": pct(t["ci"][0]), "ci_hi": pct(t["ci"][1]),
        "parse_fail": pct(t["parse_fail_rate"]), "acc_on_parsed": pct(t["accuracy_on_parsed"]),
    } for m in summary["models"] for t in m["templates"]])
    _write_csv(d / "pairwise.csv", [{"model": m["model"], **{k: v for k, v in p.items()}}
                                    for m in summary["models"] for p in m["pairs"]])
    _write_csv(d / "parsed.csv", long_rows)
