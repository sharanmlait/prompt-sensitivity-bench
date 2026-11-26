# Prompt Sensitivity Benchmark

**Same 200 questions, 5 different phrasings. How much does each model's score move?**

Benchmarks usually report one number per model, measured with one prompt. Change
"A/B/C/D" to "1/2/3/4" or ask for JSON instead of a letter, and the same model on the
same questions can gain or lose several points. This project measures that directly:
it asks every model the same multiple-choice questions under several templates that keep
the meaning identical and change one surface feature each. It then reports how stable
each model is, with confidence intervals and significance tests so that noise isn't
mistaken for a real effect.

## What's inside

| | |
|---|---|
| `psbench/data.py` | Samples 100 MMLU + 50 ARC-Challenge + 50 CommonsenseQA questions with a fixed seed |
| `psbench/templates.py` | The templates (T1–T5, plus optional T6 shuffled order) |
| `psbench/models.py` | Ollama (local), any OpenAI-compatible API (Groq, OpenRouter, Gemini, vLLM, LM Studio), and a mock provider |
| `psbench/runner.py` | Resumable, concurrent runner with retries. Saves every raw reply |
| `psbench/parse.py` | Rule-based answer extraction. Never guesses; unparseable is its own outcome |
| `psbench/analyze.py` | Accuracy, spread, consistency, flip rate, bootstrap CIs, exact McNemar + Holm |
| `psbench/report.py` | One self-contained HTML report (no server, no CDN) |
| `tests/` | 44 tests: parser cases, statistics, templates, HTTP providers against a fake server, full pipeline |

## The templates

| | Changes | Prompt shape |
|---|---|---|
| T1 | nothing (reference) | `Question: … A) … B) … Answer with only the letter of the correct option. Answer:` |
| T2 | option labels | `(1) … (2) …` and "answer with only the number" |
| T3 | instruction tone | `hey, quick question: … which one's right? just tell me the letter` |
| T4 | output format | `Respond only with JSON in this exact form: {"answer": "<letter>"}` |
| T5 | role + layout | system prompt "You are an expert examiner…", bulleted options, no `Answer:` cue |
| T6 *(optional)* | option order | T1 wording with options shuffled (tests position bias) |

Run `python -m psbench preview` to see the exact text of every template for one question.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. See the whole thing work offline in ~2 seconds (simulated models, fake questions)
python -m psbench --config config.demo.yaml prepare --synthetic 200
python -m psbench --config config.demo.yaml all
open report_demo/index.html          # or just double-click it

# 2. Real run
python -m psbench prepare            # downloads + samples the 200 questions (once)
ollama pull llama3.1:8b && ollama pull qwen2.5:7b   # ...for each model in config.yaml
python -m psbench check              # one test call per model: catches typos/keys early
python -m psbench run --limit 20     # PILOT: 20 questions x 5 templates
python -m psbench analyze            # read results/parsed.csv: any parser misses?
python -m psbench run                # full run; Ctrl+C any time, rerun to resume
python -m psbench analyze && python -m psbench report
```

Other options: `run --models qwen2.5-7b`, `run --templates T4`, `--config other.yaml`.

### Adding hosted models

Copy `.env.example` to `.env`, add your key, and set `enabled: true` on the model in
`config.yaml`. Any OpenAI-compatible endpoint works by changing `base_url` and `model`.
Set `repeats: 2` for API models: hosted backends are not always deterministic at
temperature 0, and the report shows how often repeated calls agreed.

**Reasoning models** (qwen3, deepseek-r1, Gemini 2.5) think before answering. Turn
thinking off (`think: false` for Ollama, `reasoning_effort` for some APIs) or raise
`max_tokens` a lot, or the replies get cut off and show up as parse failures.

## Outputs

- `results/raw/<model>.jsonl`: every call, with the raw reply, latency, the settings used and a hash of the exact prompt
- `results/parsed.csv`: one row per call with the extracted answer and how it was extracted
- `results/leaderboard.csv`, `per_template.csv`, `pairwise.csv`, `summary.json`
- `report/index.html`: leaderboard, dot plot, heatmap, consistency chart, significance tables, and real examples where only the phrasing changed and the answer flipped

## Metrics

All metrics use only questions answered under **every** template, so comparisons are paired.

- **Accuracy per template.** Unparseable replies count as wrong. The parse-failure rate is reported separately, because "can't follow the format" is a different finding from "doesn't know the answer".
- **Spread** = best template − worst template, with a 95% bootstrap CI (2,000 resamples of questions).
- **Std**: population standard deviation of the per-template accuracies.
- **Consistency**: % of questions where the model gave the identical answer under every template. Two templates can both score 70% while getting different questions right.
- **Flip rate**: average over template pairs of the share of questions that were right under one and wrong under the other.
- **Significance**: exact McNemar test for every template pair (paired data, so McNemar rather than a two-proportion test), with Holm correction across the 10 pairs.
- **Stability rank**: by spread (ties broken by consistency).

**Read with care:** with 200 questions, one accuracy number has roughly ±3 points of sampling
noise. A 3-point spread alone doesn't prove anything; check the interval and the
significance table.

## Reproducibility

- The question set is sampled once with a fixed seed. `prepare` refuses to overwrite it unless you pass `--force`.
- Temperature 0, fixed `max_tokens` and seed, all stored with each call.
- If you edit a template after running, `analyze` detects that old replies came from a different prompt (by hash), ignores them, and tells you to rerun.
- Record exact model tags and the run date in your write-up. Both are in the report footer and in `summary.json`.

## How to extend

- Turn on T6 in `config.yaml` to measure position bias.
- Add a template: write a function in `templates.py`, register it in `TEMPLATES`, `DESCRIPTIONS`, `CHANGES`.
- More phrasings (e.g. 20 paraphrases checked by hand) give a much tighter estimate of spread.
- Compare a base model with its instruct version, or test whether few-shot examples reduce sensitivity.

## Related work

- Sclar et al., *Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design* (FormatSpread), 2023
- Mizrahi et al., *State of What Art? A Call for Multi-Prompt LLM Evaluation*, 2024
