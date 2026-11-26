"""Command line interface.

  python -m psbench prepare                 download + sample the 200 questions
  python -m psbench preview --qid mmlu_00000 show all templates for one question
  python -m psbench check                   ping every enabled model once
  python -m psbench run [--limit 20]        run the benchmark (resumable)
  python -m psbench analyze                 compute metrics -> results/
  python -m psbench report                  build report/index.html
  python -m psbench all                     run + analyze + report
"""

from __future__ import annotations

import argparse
import sys

from psbench import data
from psbench.config import load_config
from psbench.templates import DESCRIPTIONS, render


def _print_table(summary: dict) -> None:
    rows = summary["models"]
    if not rows:
        print("No models with complete results.")
        return
    head = f"{'model':<24}{'mean':>8}{'min':>8}{'max':>8}{'spread':>9}{'consist':>9}{'parse✗':>8}{'sig':>5}"
    print("\n" + head + "\n" + "-" * len(head))
    for m in rows:
        print(f"{m['model'][:23]:<24}{100*m['mean_accuracy']:>7.1f}%{100*m['min_accuracy']:>7.1f}%"
              f"{100*m['max_accuracy']:>7.1f}%{100*m['spread']:>8.1f}p{100*m['consistency']:>8.1f}%"
              f"{100*m['parse_fail_rate']:>7.1f}%{m['significant_pairs']:>5}")
    print()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="psbench", description="Prompt Sensitivity Benchmark")
    ap.add_argument("--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="build data/questions.jsonl")
    p.add_argument("--mmlu", type=int, default=100)
    p.add_argument("--arc", type=int, default=50)
    p.add_argument("--csqa", type=int, default=50)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--synthetic", type=int, metavar="N",
                   help="write N fake questions instead (offline pipeline testing)")
    p.add_argument("--force", action="store_true", help="overwrite an existing questions file")

    p = sub.add_parser("preview", help="print every template for one question")
    p.add_argument("--qid", help="question id (default: first question)")

    sub.add_parser("check", help="send one test prompt to each enabled model")

    for name in ("run", "all"):
        p = sub.add_parser(name)
        p.add_argument("--models", nargs="+", help="only these model names")
        p.add_argument("--templates", nargs="+", help="only these templates")
        p.add_argument("--limit", type=int, help="only the first N questions (pilot run)")

    sub.add_parser("analyze")
    sub.add_parser("report")

    args = ap.parse_args(argv)
    cfg = load_config(args.config)

    if args.cmd == "prepare":
        if cfg.questions_path.exists() and not args.force:
            sys.exit(f"{cfg.questions_path} already exists. The question set should stay fixed; "
                     f"use --force to rebuild it.")
        if args.synthetic:
            qs = data.build_synthetic(args.synthetic, args.seed)
        else:
            qs = data.build_real({"mmlu": args.mmlu, "arc": args.arc, "csqa": args.csqa}, args.seed)
        data.save(qs, cfg.questions_path)
        from collections import Counter
        print(f"Wrote {len(qs)} questions to {cfg.questions_path}: {dict(Counter(q['source'] for q in qs))}")
        return

    if args.cmd == "preview":
        qs = data.load_questions(cfg.questions_path)
        q = next((x for x in qs if x["id"] == args.qid), None) if args.qid else qs[0]
        if q is None:
            sys.exit(f"No question {args.qid}")
        print(f"Question {q['id']}  correct = {q['choices'][q['answer']]!r}\n")
        for t in cfg.templates:
            pr = render(t, q)
            right = next(lab for lab, i in pr.label_to_index.items() if i == q["answer"])
            print(f"===== {t}: {DESCRIPTIONS[t]}   (expected answer: {right})")
            for msg in pr.messages():
                print(f"--- {msg['role']}\n{msg['content']}")
            print()
        return

    if args.cmd == "check":
        from psbench.models import build_model
        from psbench.parse import parse_answer
        demo = {"id": "check", "question": "What is 2 + 2?", "choices": ["3", "4", "5", "22"], "answer": 1,
                "source": "check"}
        pr = render(cfg.templates[0], demo)
        bad = 0
        for m in cfg.models:
            try:
                g = build_model(m).generate(pr, {"question": demo, "repeat": 0})
                res = parse_answer(g.text, pr, demo["choices"])
                status = "OK " if res.index == 1 else "?? "
                print(f"{status} {m.name:<24} {g.latency_s:6.2f}s  reply={g.text.strip()[:60]!r}")
            except Exception as e:  # noqa: BLE001
                bad += 1
                print(f"ERR {m.name:<24} {e}")
        sys.exit(1 if bad else 0)

    if args.cmd in ("run", "all"):
        from psbench.runner import run_all
        qs = data.load_questions(cfg.questions_path)
        if args.limit:
            qs = qs[: args.limit]
        run_all(cfg, qs, args.models, args.templates)
        if args.cmd == "run":
            print("Done. Next: python -m psbench analyze && python -m psbench report")
            return

    if args.cmd in ("analyze", "all"):
        from psbench.analyze import analyze
        summary = analyze(cfg)
        _print_table(summary)
        print(f"Wrote {cfg.results_dir}/summary.json, leaderboard.csv, per_template.csv, pairwise.csv, parsed.csv")
        if args.cmd == "analyze":
            return
        from psbench.report import build_report
        print(f"Report: {build_report(cfg, summary)}")
        return

    if args.cmd == "report":
        from psbench.report import build_report
        print(f"Report: {build_report(cfg)}")
