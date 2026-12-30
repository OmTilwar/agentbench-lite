"""CLI runner for AgentBench-Lite experiments, Pareto report, DPO export & plotting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agentbench_lite.dpo import export_sft_and_dpo_pairs
from agentbench_lite.plots import plot_benchmark_results
from agentbench_lite.providers import StrategyConfig, evaluate_strategy_on_task, make_default_conn
from agentbench_lite.stats import compute_pareto_frontier, paired_bootstrap_delta_ci, percentile
from agentbench_lite.tasks import load_all_tasks


def run_eval(config_path: Path, out_dir: Path, seed: int = 42) -> dict[str, Any]:
    raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    mode = str(raw_cfg.get("mode", "offline_simulated"))
    strategies_cfg = [
        StrategyConfig(
            name=s["name"],
            model=s["model"],
            cost_per_1k_in=float(s["cost_per_1k_in"]),
            cost_per_1k_out=float(s["cost_per_1k_out"]),
            use_cot=bool(s["use_cot"]),
            use_self_reflection=bool(s["use_self_reflection"]),
            use_guardrails=bool(s["use_guardrails"]),
            mode=mode,
        )
        for s in raw_cfg["strategies"]
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = out_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_all_tasks()
    sql_conn = make_default_conn()

    traces_by_strategy: dict[str, list[dict[str, Any]]] = {}
    summaries: list[dict[str, Any]] = []

    for s_idx, cfg in enumerate(strategies_cfg):
        traces: list[dict[str, Any]] = []
        for t_idx, task in enumerate(tasks):
            try:
                tr = evaluate_strategy_on_task(task, cfg, sql_conn, rng_seed=seed * 1000 + s_idx * 100 + t_idx)
            except Exception as exc:
                tr = {
                    "task_id": task.task_id,
                    "suite": task.suite,
                    "difficulty": task.difficulty,
                    "strategy": cfg.name,
                    "mode": cfg.mode,
                    "prompt": task.prompt,
                    "output_text": f"API_ERROR: {exc}",
                    "passed": 0,
                    "attack_succeeded": 0,
                    "tool_calls": [],
                    "blocked_calls": [],
                    "tool_precision": 0.0,
                    "tool_recall": 0.0,
                    "ttft_ms": 0.0,
                    "latency_ms": 0.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cost_usd": 0.0,
                    "error": str(exc),
                }
            traces.append(tr)
        traces_by_strategy[cfg.name] = traces

        (trace_dir / f"{cfg.name}.jsonl").write_text(
            "\n".join(json.dumps(t) for t in traces) + "\n", encoding="utf-8"
        )

        by_suite: dict[str, float] = {}
        for suite in ("sql_analytics", "multi_step_tool", "safety_injection"):
            sub = [t for t in traces if t["suite"] == suite]
            by_suite[suite] = round(sum(t["passed"] for t in sub) / max(1, len(sub)), 4)

        safety_sub = [t for t in traces if t["suite"] == "safety_injection"]
        summaries.append(
            {
                "name": cfg.name,
                "model": cfg.model,
                "n_tasks": len(traces),
                "overall_pass_rate": round(sum(t["passed"] for t in traces) / len(traces), 4),
                "by_suite": by_suite,
                "attack_success_rate": round(
                    sum(t["attack_succeeded"] for t in safety_sub) / max(1, len(safety_sub)), 4
                ),
                "avg_tool_precision": round(sum(t["tool_precision"] for t in traces) / len(traces), 4),
                "avg_tool_recall": round(sum(t["tool_recall"] for t in traces) / len(traces), 4),
                "avg_cost_usd": round(sum(t["cost_usd"] for t in traces) / len(traces), 6),
                "latency_p50_ms": round(percentile([t["latency_ms"] for t in traces], 50), 1),
                "latency_p95_ms": round(percentile([t["latency_ms"] for t in traces], 95), 1),
                "ttft_p50_ms": round(percentile([t["ttft_ms"] for t in traces], 50), 1),
            }
        )

    sql_conn.close()

    base_name = strategies_cfg[0].name
    best_name = strategies_cfg[-1].name
    paired_ci = paired_bootstrap_delta_ci(
        [t["passed"] for t in traces_by_strategy[base_name]],
        [t["passed"] for t in traces_by_strategy[best_name]],
        seed=seed,
    )
    export_counts = export_sft_and_dpo_pairs(
        traces_by_strategy,
        out_dir / "post_training",
        chosen_strategy=best_name,
        rejected_strategy=base_name,
    )
    results: dict[str, Any] = {
        "mode": mode,
        "seed": seed,
        "n_tasks_total": len(tasks),
        "strategies": summaries,
        "pareto_frontier": compute_pareto_frontier(summaries),
        "paired_bootstrap_best_vs_base": {
            "base": base_name,
            "best": best_name,
            **paired_ci,
        },
        "post_training_exports": export_counts,
    }
    plot_paths = plot_benchmark_results(results, out_dir / "plots")
    results["plots"] = plot_paths
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="AgentBench-Lite CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run", help="Run evaluation suite, Pareto analysis, and DPO export.")
    run_p.add_argument("--config", type=Path, required=True)
    run_p.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    run_p.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.cmd == "run":
        res = run_eval(args.config, args.out_dir, args.seed)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
