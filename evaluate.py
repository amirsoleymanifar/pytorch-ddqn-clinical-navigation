"""Evaluation harness comparing the trained PyTorch Dueling DDQN against clinical baselines."""

from __future__ import annotations

import json
import os
from typing import Any, Dict

import numpy as np

from src.baselines import HeuristicThresholdPolicy, RandomValidPolicy, StaticAllModalitiesPolicy
from src.clinical_env import ClinicalNavigationEnv
from src.ddqn_agent import DuelingDDQNAgent
from src.plotting import plot_benchmark_comparison


def evaluate_policy(
    policy: Any,
    env_cfg: Dict[str, Any],
    num_cases: int = 500,
    eval_seed: int = 999,
) -> Dict[str, float]:
    """Evaluate a deterministic policy on a fixed held-out cohort of synthetic patient cases."""
    env = ClinicalNavigationEnv(seed=eval_seed, **env_cfg)

    total_return = 0.0
    correct = 0
    silent_failures = 0
    abstentions = 0
    total_cost = 0.0
    total_latency = 0.0
    total_modalities = 0

    for i in range(num_cases):
        state = env.reset(seed=eval_seed + i)
        done = False
        ep_return = 0.0
        info: Dict[str, Any] = {}

        while not done:
            mask = env.get_valid_action_mask()
            if isinstance(policy, DuelingDDQNAgent):
                action = policy.select_action(state, mask, epsilon=0.0)
            else:
                action = policy.select_action(state, mask)
            state, reward, done, info = env.step(action)
            ep_return += reward

        total_return += ep_return
        correct += int(info.get("correct", False))
        silent_failures += int(info.get("silent_failure", False))
        abstentions += int(info.get("abstained", False))
        total_cost += float(info.get("total_cost", 0.0))
        total_latency += float(info.get("total_latency_ms", 0.0))
        total_modalities += int(info.get("num_modalities", 0))

    return {
        "decision_accuracy": round(correct / num_cases, 4),
        "silent_failure_rate": round(silent_failures / num_cases, 4),
        "abstention_rate": round(abstentions / num_cases, 4),
        "avg_cost": round(total_cost / num_cases, 3),
        "avg_latency_ms": round(total_latency / num_cases, 1),
        "avg_modalities": round(total_modalities / num_cases, 2),
        "avg_return": round(total_return / num_cases, 3),
    }


def run_full_evaluation(
    config_path: str = "config.json",
    checkpoint_path: str = "checkpoints/dueling_ddqn.pt",
    save_plot: bool = True,
) -> Dict[str, Dict[str, float]]:
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    env_cfg = cfg["env"]
    agent_cfg = cfg["agent"]
    num_cases = int(cfg["training"]["eval_cases"])

    agent = DuelingDDQNAgent(
        state_dim=ClinicalNavigationEnv.STATE_DIM,
        num_actions=ClinicalNavigationEnv.NUM_ACTIONS,
        hidden_dim=int(agent_cfg["hidden_dim"]),
        seed=int(cfg["seed"]),
    )
    agent.load(checkpoint_path)

    policies = {
        "Dueling DDQN (PyTorch)": agent,
        "Rule-Based Heuristic": HeuristicThresholdPolicy(),
        "Static All-Modalities": StaticAllModalitiesPolicy(),
        "Random Valid": RandomValidPolicy(seed=int(cfg["seed"])),
    }

    results: Dict[str, Dict[str, float]] = {}
    for label, pol in policies.items():
        results[label] = evaluate_policy(pol, env_cfg=env_cfg, num_cases=num_cases, eval_seed=2026)

    if save_plot:
        os.makedirs("assets", exist_ok=True)
        plot_benchmark_comparison(results, output_path="assets/benchmark_comparison.png")

    return results


def print_benchmark_table(results: Dict[str, Dict[str, float]]) -> None:
    print("\n" + "=" * 92)
    print(f"{'Policy':<25} | {'Accuracy':>8} | {'SilentFail':>10} | {'AvgCost':>7} | {'Latency':>9} | {'Modalities':>10} | {'Return':>7}")
    print("-" * 92)
    for name, m in results.items():
        print(
            f"{name:<25} | {m['decision_accuracy']*100:>7.1f}% | {m['silent_failure_rate']*100:>9.1f}% | "
            f"{m['avg_cost']:>7.3f} | {m['avg_latency_ms']:>7.1f}ms | {m['avg_modalities']:>10.2f} | {m['avg_return']:>7.3f}"
        )
    print("=" * 92)


if __name__ == "__main__":
    summary = run_full_evaluation()
    print_benchmark_table(summary)
