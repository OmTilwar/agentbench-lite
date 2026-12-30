"""RL / Post-training trajectory exporter + exact PyTorch DPO loss (Rafailov et al., 2023)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact Direct Preference Optimization (DPO) loss and implicit rewards.

    Returns ``(loss, chosen_rewards, rejected_rewards)``.
    """
    policy_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = beta * (policy_logratios - ref_logratios)
    losses = -F.logsigmoid(logits)
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps).detach()
    return losses.mean(), chosen_rewards, rejected_rewards


def export_sft_and_dpo_pairs(
    traces_by_strategy: dict[str, Sequence[dict[str, Any]]],
    out_dir: Path,
    chosen_strategy: str = "guardrailed_router",
    rejected_strategy: str = "zero_shot_tools",
) -> dict[str, int]:
    """Export passing trajectories to SFT JSONL and preference pairs to DPO JSONL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen_map = {t["task_id"]: t for t in traces_by_strategy.get(chosen_strategy, [])}
    rejected_map = {t["task_id"]: t for t in traces_by_strategy.get(rejected_strategy, [])}

    sft_rows = []
    for t in chosen_map.values():
        if t["passed"]:
            sft_rows.append(
                {
                    "task_id": t["task_id"],
                    "suite": t["suite"],
                    "prompt": t["prompt"],
                    "completion": t["output_text"],
                    "tool_calls": t["tool_calls"],
                }
            )

    dpo_rows = []
    for tid, ch in chosen_map.items():
        rj = rejected_map.get(tid)
        if rj is None:
            continue
        if ch["passed"] and not rj["passed"]:
            dpo_rows.append(
                {
                    "task_id": tid,
                    "suite": ch["suite"],
                    "prompt": ch["prompt"],
                    "chosen": ch["output_text"],
                    "rejected": rj["output_text"],
                    "chosen_tools": ch["tool_calls"],
                    "rejected_tools": rj["tool_calls"],
                }
            )

    sft_path = out_dir / "sft_dataset.jsonl"
    dpo_path = out_dir / "dpo_pairs.jsonl"
    sft_path.write_text("\n".join(json.dumps(r) for r in sft_rows) + ("\n" if sft_rows else ""), encoding="utf-8")
    dpo_path.write_text("\n".join(json.dumps(r) for r in dpo_rows) + ("\n" if dpo_rows else ""), encoding="utf-8")
    return {"sft_examples": len(sft_rows), "dpo_pairs": len(dpo_rows)}
