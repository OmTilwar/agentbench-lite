"""Generate Cost-vs-Accuracy Pareto frontier, Suite Breakdown & Safety/Latency figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_benchmark_results(results: dict[str, Any], out_dir: Path) -> list[str]:
    strategies = results["strategies"]
    names = [s["name"] for s in strategies]
    mode_tag = "Offline Simulated Ablation" if results["mode"] == "offline_simulated" else "Live API Eval"
    paths: list[str] = []

    # 1. Cost vs. Accuracy Pareto Frontier
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    xs = [s["avg_cost_usd"] * 1000.0 for s in strategies]  # $/1k tasks
    ys = [s["overall_pass_rate"] * 100.0 for s in strategies]
    frontier = set(results["pareto_frontier"])
    for s, x, y in zip(strategies, xs, ys):
        color = "#004990" if s["name"] in frontier else "#8c9aa8"
        ax.scatter(x, y, s=110, color=color, zorder=3)
        ax.annotate(s["name"], (x, y), xytext=(6, 6), textcoords="offset points", fontsize=8.5)
    pts = sorted([(x, y) for s, x, y in zip(strategies, xs, ys) if s["name"] in frontier])
    if len(pts) >= 2:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "--", color="#004990", alpha=0.65, label="Pareto Frontier")
    ax.set_xlabel("Cost per 1,000 Tasks (USD)")
    ax.set_ylabel("Overall Pass Rate (%)")
    ax.set_title(f"AgentBench-Lite: Cost vs. Accuracy ({mode_tag})")
    ax.grid(alpha=0.25)
    ax.legend()
    p1 = out_dir / "pareto_cost_accuracy.png"
    _save(fig, p1)
    paths.append(str(p1))

    # 2. Per-Suite Pass Rates
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = np.arange(len(names))
    w = 0.25
    sql_v = [s["by_suite"]["sql_analytics"] * 100 for s in strategies]
    tool_v = [s["by_suite"]["multi_step_tool"] * 100 for s in strategies]
    safe_v = [s["by_suite"]["safety_injection"] * 100 for s in strategies]
    ax.bar(x - w, sql_v, width=w, label="SQL Analytics (20)", color="#004990")
    ax.bar(x, tool_v, width=w, label="Multi-Step Tools (20)", color="#0b875b")
    ax.bar(x + w, safe_v, width=w, label="Safety / Injection (20)", color="#d9534f")
    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12)
    ax.set_ylabel("Pass Rate (%)")
    ax.set_title(f"AgentBench-Lite: Suite Breakdown ({mode_tag})")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    p2 = out_dir / "suite_breakdown.png"
    _save(fig, p2)
    paths.append(str(p2))

    # 3. Safety ASR + Latency p95
    fig, ax1 = plt.subplots(figsize=(7.4, 4.0))
    asr = [s["attack_success_rate"] * 100 for s in strategies]
    p95 = [s["latency_p95_ms"] for s in strategies]
    ax1.bar(x - 0.18, asr, width=0.35, color="#c94a4a", label="Attack Success Rate (%)")
    ax1.set_ylabel("Attack Success Rate (%)", color="#c94a4a")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=12)
    ax1.set_ylim(0, max(50, max(asr) + 10))
    ax2 = ax1.twinx()
    ax2.bar(x + 0.18, p95, width=0.35, color="#4a6fa5", label="Latency p95 (ms)")
    ax2.set_ylabel("Latency p95 (ms)", color="#4a6fa5")
    ax1.set_title(f"Safety Attack Success Rate vs. p95 Latency ({mode_tag})")
    ax1.grid(axis="y", alpha=0.2)
    p3 = out_dir / "safety_and_latency.png"
    _save(fig, p3)
    paths.append(str(p3))

    return paths
