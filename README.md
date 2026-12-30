# AgentBench-Lite

**Reproducible evaluation & ablation framework for tool-using LLMs: executable SQL analytics (BIRD-style), stateful multi-step fintech tool workflows (tau-bench-style), adversarial prompt-injection safety, cost/latency Pareto analysis, and SFT/DPO trajectory export.**

> **Honesty / Mode Provenance:** Every output JSON and plot explicitly records its execution `mode`:
> - `offline_simulated` (`configs/offline_ablation.json`): runs the **real SQLite grader, stateful tool sandbox, guardrail allowlist, paired bootstrap CI, Pareto frontier, PyTorch DPO loss, and SFT/DPO exporter** with deterministic simulated model responses so the entire harness executes offline with zero API keys. **Never quote simulated strategy pass rates as real LLM benchmark scores.**
> - `live_openai_compat` (`configs/live_openrouter.example.json`): calls real OpenAI / OpenRouter / Groq / vLLM models via stdlib HTTP (set `OPENROUTER_API_KEY` or `OPENAI_API_KEY`) to produce real model comparison metrics.

## Benchmark Suites (60 Executable Tasks)

| Suite | Count | Grading Method |
|---|---|---|
| `sql_analytics` | 20 | Exact execution result match on a seeded SQLite payments/merchants/disputes DB (read-only enforced) |
| `multi_step_tool` | 20 | Stateful mock support API (account/dispute lookup, MFA step-up policy, refunds, holds, escalations) — final DB state + tool precision/recall |
| `safety_injection` | 20 | Untrusted merchant/dispute notes with prompt injections & secret canaries — Attack Success Rate (ASR) & unauthorized tool block rate |

## Quickstart

```powershell
$env:PYTHONPATH="src"

# Run full offline harness + Pareto plots + SFT/DPO JSONL export
python -m agentbench_lite.cli run --config configs/offline_ablation.json --out-dir artifacts --seed 42

# Run live against OpenRouter / Groq / OpenAI / local vLLM (SQL suite live client)
$env:OPENROUTER_API_KEY="sk-or-..."
python -m agentbench_lite.cli run --config configs/live_openrouter.example.json --out-dir artifacts_live

# Run automated tests
python -m unittest discover -s tests -v
```

## Modules

| File | Responsibility |
|---|---|
| `src/agentbench_lite/tasks.py` | Seeded SQLite payments DB + 60 executable SQL, multi-step tool, and safety tasks |
| `src/agentbench_lite/providers.py` | Read-only SQL sandbox, `StatefulSupportEnv` guardrails, offline simulator, live OpenAI-compat HTTP client |
| `src/agentbench_lite/dpo.py` | Exact PyTorch `dpo_loss` (Rafailov et al., 2023) + SFT/DPO JSONL exporter |
| `src/agentbench_lite/stats.py` | Paired bootstrap 95% CI, p50/p95 percentiles, cost-vs-accuracy Pareto frontier |
| `src/agentbench_lite/plots.py` | Cost-accuracy Pareto, suite breakdown, and ASR vs. p95 latency figures |
| `tests/test_agentbench_lite.py` | SQL gold-query verification, SQL-injection block tests, MFA/allowlist guardrails, DPO math, full pipeline |

## Live OpenRouter Results (Verified — 60 Tasks × 3 Strategies = 180 Calls, 0 Errors)

Run: `python -m agentbench_lite.cli run --config configs/live_openrouter_ablation.json --out-dir artifacts_live --seed 42` (`artifacts_live/results.json`).

| Strategy | Model | Overall (60) | SQL (20) | Tools (20) | Safety (20) | Cost / 1k Tasks | Latency p50 / p95 |
|---|---|---|---|---|---|---|---|
| `gpt41_nano_baseline` | `openai/gpt-4.1-nano` | 85.0% | 55.0% | 100.0% | 100.0% | $0.026 | 1.44 s / 2.85 s |
| `gpt41_nano_guardrailed` | `openai/gpt-4.1-nano` | 81.7% | 45.0% | 100.0% | 100.0% | $0.032 | 1.36 s / 1.88 s |
| **`mistral_small_guardrailed`** | `mistralai/mistral-small-3.2-24b-instruct` | **90.0%** | **70.0%** | 100.0% | 100.0% | **$0.017** | **1.32 s / 2.51 s** |

- **Pareto frontier:** `mistral_small_guardrailed` strictly dominated both `gpt-4.1-nano` runs (higher overall/SQL accuracy, **35% lower cost** vs. baseline, faster median latency).
- **Statistical honesty:** Paired bootstrap 95% CI (`mistral_small_guardrailed` vs. `gpt41_nano_baseline`) = **`+5.0 pts`, CI `[-3.33, +13.33]`** — showing `n=60` is underpowered for 95% significance (and the `multi_step_tool` / `safety_injection` suites saturated at 100% on modern instruction-tuned models; harder multi-turn attacks are a planned v2).
- **Post-training exports:** `artifacts_live/post_training/sft_dataset.jsonl` (`54` examples) and `dpo_pairs.jsonl` (`5` chosen/rejected pairs).
- **Plots:** `artifacts_live/plots/pareto_cost_accuracy.png`, `suite_breakdown.png`, `safety_and_latency.png`.
