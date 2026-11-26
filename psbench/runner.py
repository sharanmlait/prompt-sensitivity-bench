"""Run every question x template x model, saving every raw reply.

- Results go to results/raw/<model name>.jsonl, one JSON object per call.
- Resumable: calls that already succeeded are skipped, so you can Ctrl+C and rerun.
- Failed calls are logged with an "error" field and retried on the next run.
- Each record stores a hash of the exact prompt, so if you edit a template later,
  `analyze` can warn you that old replies were produced by a different prompt.
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from psbench.config import Config, ModelConfig
from psbench.models import FatalError, RetryableError, build_model
from psbench.templates import Prompt, render

MAX_ATTEMPTS = 6


def prompt_hash(p: Prompt) -> str:
    raw = json.dumps(p.messages(), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def raw_path(results_dir: Path, model_name: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in model_name)
    return results_dir / "raw" / f"{safe}.jsonl"


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            continue  # a half-written line from a crash; safe to skip
    return out


def _call_with_retries(model, prompt: Prompt, meta: dict) -> tuple[object | None, str | None]:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return model.generate(prompt, meta), None
        except FatalError as e:
            return None, f"fatal: {e}"
        except RetryableError as e:
            if attempt == MAX_ATTEMPTS:
                return None, f"retryable (gave up after {attempt}): {e}"
            time.sleep(min(60.0, 2 ** attempt + random.random()))
    return None, "unreachable"


def run_model(cfg: Config, mcfg: ModelConfig, questions: list[dict], templates: list[str],
              log=print) -> dict:
    path = raw_path(cfg.results_dir, mcfg.name)
    path.parent.mkdir(parents=True, exist_ok=True)

    done = {
        (r["template"], r["qid"], r.get("repeat", 0))
        for r in read_records(path)
        if not r.get("error")
    }
    jobs = []
    for q in questions:
        for t in templates:
            for rep in range(mcfg.repeats):
                if (t, q["id"], rep) not in done:
                    jobs.append((q, t, rep))

    total = len(questions) * len(templates) * mcfg.repeats
    log(f"[{mcfg.name}] {total - len(jobs)}/{total} already done, {len(jobs)} to run "
        f"(provider={mcfg.provider}, model={mcfg.model}, concurrency={mcfg.concurrency})")
    if not jobs:
        return {"model": mcfg.name, "ran": 0, "errors": 0}

    model = build_model(mcfg)

    # Preflight: one quick call so a stopped server or wrong model name fails in seconds,
    # not after minutes of backoff on every call.
    q0, t0, _ = jobs[0]
    for attempt in (1, 2):
        try:
            model.generate(render(t0, q0), {"question": q0, "repeat": 0})
            break
        except (RetryableError, FatalError) as e:
            if attempt == 2 or isinstance(e, FatalError):
                hint = (" Is Ollama running (`ollama serve`) and the model pulled "
                        f"(`ollama pull {mcfg.model}`)?" if mcfg.provider == "ollama" else "")
                log(f"[{mcfg.name}] SKIPPED: preflight call failed: {str(e)[:200]}.{hint}")
                return {"model": mcfg.name, "ran": 0, "errors": 0, "skipped": True}
            time.sleep(3)

    lock = threading.Lock()
    stats = {"ok": 0, "errors": 0, "fatal": 0}
    abort = threading.Event()
    t_start = time.time()

    def work(job):
        q, t, rep = job
        if abort.is_set():
            return
        prompt = render(t, q)
        gen, err = _call_with_retries(model, prompt, {"question": q, "repeat": rep})
        rec = {
            "model": mcfg.name,
            "provider": mcfg.provider,
            "model_id": mcfg.model,
            "template": t,
            "qid": q["id"],
            "repeat": rep,
            "prompt_hash": prompt_hash(prompt),
            "response": gen.text if gen else None,
            "latency_s": round(gen.latency_s, 3) if gen else None,
            "usage": gen.usage if gen else None,
            "error": err,
            "temperature": mcfg.temperature,
            "max_tokens": mcfg.max_tokens,
            "seed": mcfg.seed,
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if err:
                stats["errors"] += 1
                if err.startswith("fatal"):
                    stats["fatal"] += 1
                    if stats["fatal"] >= 3 and stats["ok"] == 0:
                        log(f"[{mcfg.name}] aborting: repeated fatal errors. Last: {err}")
                        abort.set()
            else:
                stats["ok"] += 1
            n = stats["ok"] + stats["errors"]
            if n % 50 == 0 or n == len(jobs):
                rate = n / max(time.time() - t_start, 1e-6)
                eta = (len(jobs) - n) / rate if rate else 0
                log(f"[{mcfg.name}] {n}/{len(jobs)}  errors={stats['errors']}  "
                    f"{rate:.1f} calls/s  eta {eta/60:.1f} min")

    try:
        with ThreadPoolExecutor(max_workers=max(1, mcfg.concurrency)) as ex:
            futures = [ex.submit(work, j) for j in jobs]
            for fut in as_completed(futures):
                fut.result()
    except KeyboardInterrupt:
        abort.set()
        log(f"[{mcfg.name}] interrupted; progress is saved, rerun to resume.")
        raise

    if stats["errors"]:
        log(f"[{mcfg.name}] finished with {stats['errors']} failed calls. "
            f"Rerun the same command to retry them.")
    return {"model": mcfg.name, "ran": stats["ok"], "errors": stats["errors"]}


def run_all(cfg: Config, questions: list[dict], model_names: list[str] | None = None,
            templates: list[str] | None = None, log=print) -> list[dict]:
    templates = templates or cfg.templates
    models = [m for m in cfg.models if not model_names or m.name in model_names]
    if model_names:
        missing = set(model_names) - {m.name for m in models}
        if missing:
            raise SystemExit(f"Not in config (or disabled): {sorted(missing)}")
    return [run_model(cfg, m, questions, templates, log) for m in models]
