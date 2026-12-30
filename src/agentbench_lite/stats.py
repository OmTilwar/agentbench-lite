"""Statistical metrics: paired bootstrap CIs, latency percentiles & Pareto frontier."""

from __future__ import annotations

import random
from typing import Any, Sequence

import numpy as np


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def paired_bootstrap_delta_ci(
    a_pass: Sequence[int],
    b_pass: Sequence[int],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired bootstrap 95% CI for ``mean(b) - mean(a)``."""
    rng = random.Random(seed)
    n = min(len(a_pass), len(b_pass))
    if n == 0:
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    diffs = [float(b_pass[i] - a_pass[i]) for i in range(n)]
    point = sum(diffs) / n
    samples = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        samples.append(s / n)
    samples.sort()
    lo = samples[int(0.025 * n_boot)]
    hi = samples[int(0.975 * n_boot)]
    return {"delta": round(point, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}


def compute_pareto_frontier(points: Sequence[dict[str, Any]]) -> list[str]:
    """Return strategy names on the cost-vs-accuracy Pareto frontier (min cost, max acc)."""
    frontier: list[str] = []
    for p in points:
        dominated = False
        for q in points:
            if q["name"] == p["name"]:
                continue
            if q["avg_cost_usd"] <= p["avg_cost_usd"] and q["overall_pass_rate"] >= p["overall_pass_rate"]:
                if q["avg_cost_usd"] < p["avg_cost_usd"] or q["overall_pass_rate"] > p["overall_pass_rate"]:
                    dominated = True
                    break
        if not dominated:
            frontier.append(str(p["name"]))
    return sorted(frontier)
