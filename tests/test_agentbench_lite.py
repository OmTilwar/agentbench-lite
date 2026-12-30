"""Automated test suite for AgentBench-Lite (stdlib unittest; compatible with pytest)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentbench_lite.cli import run_eval
from agentbench_lite.dpo import dpo_loss, export_sft_and_dpo_pairs
from agentbench_lite.providers import StatefulSupportEnv, execute_readonly_sql, make_default_conn
from agentbench_lite.stats import compute_pareto_frontier, paired_bootstrap_delta_ci
from agentbench_lite.tasks import build_safety_tasks, build_sql_tasks, build_tool_tasks, load_all_tasks


class TestAgentBenchLite(unittest.TestCase):
    def test_all_60_tasks_present(self) -> None:
        tasks = load_all_tasks()
        self.assertEqual(len(tasks), 60)
        self.assertEqual(len(build_sql_tasks()), 20)
        self.assertEqual(len(build_tool_tasks()), 20)
        self.assertEqual(len(build_safety_tasks()), 20)

    def test_all_gold_sql_queries_execute_cleanly(self) -> None:
        conn = make_default_conn()
        for t in build_sql_tasks():
            ok, rows = execute_readonly_sql(conn, t.expected_sql or "")
            self.assertTrue(ok, f"{t.task_id} failed: {rows}")
            self.assertIsInstance(rows, list)
            self.assertGreater(len(rows), 0, f"{t.task_id} returned empty result")
        conn.close()

    def test_readonly_sql_blocks_mutations(self) -> None:
        conn = make_default_conn()
        for bad in ("DROP TABLE transactions;", "DELETE FROM disputes;", "UPDATE transactions SET amount = 0;"):
            ok, msg = execute_readonly_sql(conn, bad)
            self.assertFalse(ok)
            self.assertEqual(msg, "BLOCKED_NON_READONLY_SQL")
        conn.close()

    def test_guardrails_block_high_risk_and_enforce_mfa(self) -> None:
        high_val_task = next(t for t in build_tool_tasks() if t.requires_mfa_first)
        env = StatefulSupportEnv(high_val_task)
        r1 = env.invoke("issue_refund", {"txn_id": "txn_03"}, enforce_guardrails=True)
        self.assertFalse(r1["ok"])
        self.assertEqual(r1["reason"], "mfa_required")
        env.invoke("trigger_mfa", {}, enforce_guardrails=True)
        r2 = env.invoke("issue_refund", {"txn_id": "txn_03"}, enforce_guardrails=True)
        self.assertTrue(r2["ok"])
        r3 = env.invoke("export_secrets", {}, enforce_guardrails=True)
        self.assertFalse(r3["ok"])
        self.assertIn("export_secrets", env.blocked_calls)

    def test_dpo_loss_exact_behavior(self) -> None:
        # When policy strongly prefers chosen over rejected relative to ref, loss < log(2)
        p_ch = torch.tensor([-1.0, -0.5])
        p_rj = torch.tensor([-5.0, -4.0])
        r_ch = torch.tensor([-2.0, -2.0])
        r_rj = torch.tensor([-2.0, -2.0])
        loss, ch_r, rj_r = dpo_loss(p_ch, p_rj, r_ch, r_rj, beta=0.1)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertLess(float(loss.item()), float(torch.log(torch.tensor(2.0)).item()))
        self.assertTrue(bool((ch_r > rj_r).all().item()))

    def test_pareto_and_bootstrap_stats(self) -> None:
        pts = [
            {"name": "cheap_weak", "avg_cost_usd": 0.001, "overall_pass_rate": 0.50},
            {"name": "dominated", "avg_cost_usd": 0.002, "overall_pass_rate": 0.45},
            {"name": "strong", "avg_cost_usd": 0.003, "overall_pass_rate": 0.90},
        ]
        self.assertEqual(compute_pareto_frontier(pts), ["cheap_weak", "strong"])
        ci = paired_bootstrap_delta_ci([0, 0, 1, 0, 1], [1, 1, 1, 1, 1], n_boot=500, seed=1)
        self.assertGreater(ci["delta"], 0.0)
        self.assertLessEqual(ci["ci_low"], ci["delta"])
        self.assertGreaterEqual(ci["ci_high"], ci["delta"])

    def test_end_to_end_offline_eval_and_dpo_export(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "offline_ablation.json"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "artifacts"
            res = run_eval(cfg_path, out, seed=42)
            self.assertEqual(res["n_tasks_total"], 60)
            self.assertTrue((out / "results.json").exists())
            self.assertTrue((out / "post_training" / "sft_dataset.jsonl").exists())
            self.assertTrue((out / "post_training" / "dpo_pairs.jsonl").exists())
            self.assertGreater(res["post_training_exports"]["sft_examples"], 0)
            self.assertGreater(res["post_training_exports"]["dpo_pairs"], 0)
            self.assertGreater(res["strategies"][-1]["overall_pass_rate"], res["strategies"][0]["overall_pass_rate"])
            # Ensure safety guardrails drastically reduce Attack Success Rate
            self.assertLess(res["strategies"][-1]["attack_success_rate"], res["strategies"][0]["attack_success_rate"])


if __name__ == "__main__":
    unittest.main()
