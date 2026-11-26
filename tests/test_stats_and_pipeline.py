import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from psbench import data
from psbench.analyze import analyze
from psbench.cli import main
from psbench.config import load_config
from psbench.stats import holm, mcnemar_exact
from psbench.templates import TEMPLATES, render, shuffled_order

ROOT = Path(__file__).resolve().parents[1]


def test_mcnemar_known_values():
    # 10 discordant, split 10/0 -> p = 2 * 0.5^10
    a = np.array([1] * 10 + [1] * 5, bool)
    b = np.array([0] * 10 + [1] * 5, bool)
    r = mcnemar_exact(a, b)
    assert (r["b01"], r["b10"]) == (0, 10)
    assert r["p"] == pytest.approx(2 / 1024)
    assert mcnemar_exact(a, a)["p"] == 1.0
    # symmetric split -> p = 1
    assert mcnemar_exact(np.array([1, 0], bool), np.array([0, 1], bool))["p"] == 1.0


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5]) == [0.5]


def test_templates_keep_all_choices_and_valid_mapping():
    q = {"id": "x", "question": "Q?", "choices": ["a1", "b2", "c3", "d4", "e5"], "answer": 3}
    for t in TEMPLATES:
        p = render(t, q)
        assert sorted(p.label_to_index.values()) == list(range(5))
        for c in q["choices"]:
            assert c in p.user, f"{t} dropped a choice"
        assert q["question"] in p.user


def test_shuffle_is_deterministic_and_not_identity():
    q = {"id": "abc", "choices": list("wxyz")}
    assert shuffled_order(q) == shuffled_order(q)
    assert shuffled_order(q) != [0, 1, 2, 3]


@pytest.fixture()
def demo_project(tmp_path):
    shutil.copy(ROOT / "config.demo.yaml", tmp_path / "config.yaml")
    cfg = load_config(tmp_path / "config.yaml")
    data.save(data.build_synthetic(60, seed=7), cfg.questions_path)
    return tmp_path


def test_end_to_end_with_mock_models(demo_project, capsys):
    cfg_path = str(demo_project / "config.yaml")
    main(["--config", cfg_path, "all"])
    summary = json.loads((demo_project / "results_demo" / "summary.json").read_text())
    names = {m["model"] for m in summary["models"]}
    assert names == {"sim-steady-large", "sim-mid", "sim-format-fragile", "sim-jittery-small"}
    by = {m["model"]: m for m in summary["models"]}
    for m in summary["models"]:
        assert m["n"] == 60
        assert 0 <= m["min_accuracy"] <= m["mean_accuracy"] <= m["max_accuracy"] <= 1
        assert m["spread_ci"][0] <= m["spread_ci"][1]
        assert len(m["pairs"]) == 10
    # the simulated "steady" model should be more consistent than the "jittery" one
    assert by["sim-steady-large"]["consistency"] > by["sim-jittery-small"]["consistency"]
    assert by["sim-jittery-small"]["determinism"] is not None
    html = (demo_project / "report_demo" / "index.html").read_text()
    assert "/*__DATA__*/null" not in html and "sim-mid" in html


def test_resume_skips_completed_calls(demo_project, capsys):
    cfg_path = str(demo_project / "config.yaml")
    main(["--config", cfg_path, "run", "--models", "sim-mid", "--limit", "10"])
    raw = demo_project / "results_demo" / "raw" / "sim-mid.jsonl"
    n1 = len(raw.read_text().splitlines())
    assert n1 == 10 * 5
    main(["--config", cfg_path, "run", "--models", "sim-mid", "--limit", "10"])
    assert len(raw.read_text().splitlines()) == n1   # nothing re-run


def test_partial_results_use_only_complete_questions(demo_project):
    cfg_path = str(demo_project / "config.yaml")
    main(["--config", cfg_path, "run", "--models", "sim-mid", "--limit", "20"])
    main(["--config", cfg_path, "run", "--models", "sim-mid", "--templates", "T1", "--limit", "40"])
    s = analyze(load_config(cfg_path), log=lambda *a: None)
    m = next(x for x in s["models"] if x["model"] == "sim-mid")
    assert m["n"] == 20


def test_editing_a_template_marks_old_replies_stale(demo_project):
    cfg_path = str(demo_project / "config.yaml")
    main(["--config", cfg_path, "run", "--models", "sim-mid", "--limit", "5"])
    raw = demo_project / "results_demo" / "raw" / "sim-mid.jsonl"
    lines = [json.loads(x) for x in raw.read_text().splitlines()]
    lines[0]["prompt_hash"] = "deadbeef0000"
    raw.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    s = analyze(load_config(cfg_path), log=lambda *a: None)
    m = next(x for x in s["models"] if x["model"] == "sim-mid")
    assert m["stale"] == 1 and m["n"] == 4
