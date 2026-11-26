"""Build a single self-contained HTML report (no server, no CDN) from summary.json."""

from __future__ import annotations

import json
from pathlib import Path

from psbench.config import Config

TEMPLATE = Path(__file__).with_name("report_template.html")


def build_report(cfg: Config, summary: dict | None = None) -> Path:
    if summary is None:
        p = cfg.results_dir / "summary.json"
        if not p.exists():
            raise SystemExit("No results/summary.json yet. Run: python -m psbench analyze")
        summary = json.loads(p.read_text(encoding="utf-8"))
    payload = json.dumps(summary, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", payload)
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.report_dir / "index.html"
    out.write_text(html, encoding="utf-8")
    return out
