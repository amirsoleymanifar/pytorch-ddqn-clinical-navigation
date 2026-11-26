"""Publication-quality plotting utilities for training diagnostics and benchmark comparisons."""

from __future__ import annotations

from typing import Dict, List
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _moving_average(values: List[float], window: int = 50) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if len(arr) < window:
        return arr
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(arr, kernel, mode="valid")


def plot_training_curves(
    episode_rewards: List[float],
    episode_losses: List[float],
    epsilons: List[float],
    output_path: str = "assets/training_curves.png",
) -> None:
    """Save 3-panel training diagnostics plot (Reward, TD Loss, Epsilon schedule)."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=160)
    fig.patch.set_facecolor("white")

    # 1. Episode Reward
    ax = axes[0]
    ax.plot(episode_rewards, color="#90CAF9", alpha=0.35, linewidth=0.8, label="Raw Episode Reward")
    ma_rew = _moving_average(episode_rewards, window=80)
    ax.plot(
        np.arange(len(ma_rew)) + 79,
        ma_rew,
        color="#0D47A1",
        linewidth=2.2,
        label="Moving Avg (80 ep)",
    )
    ax.set_title("Episode Return Convergence", fontsize=11, fontweight="bold")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Cumulative Reward")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8.5)

    # 2. TD Loss
    ax = axes[1]
    valid_losses = [x for x in episode_losses if x is not None]
    ma_loss = _moving_average(valid_losses, window=60)
    ax.plot(valid_losses, color="#FFCC80", alpha=0.4, linewidth=0.8)
    ax.plot(
        np.arange(len(ma_loss)) + 59,
        ma_loss,
        color="#E65100",
        linewidth=2.0,
        label="Huber TD Loss (MA-60)",
    )
    ax.set_title("Dueling DDQN Temporal-Difference Loss", fontsize=11, fontweight="bold")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Smooth L1 Loss")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8.5)

    # 3. Exploration Schedule
    ax = axes[2]
    ax.plot(epsilons, color="#2E7D32", linewidth=2.2)
    ax.set_title("Exploration Schedule (Epsilon Decay)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Epsilon (ε)")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_benchmark_comparison(
    results: Dict[str, Dict[str, float]],
    output_path: str = "assets/benchmark_comparison.png",
) -> None:
    """Save 2x2 quantitative comparison across accuracy, safety, cost, and return."""
    names = list(results.keys())
    colors = ["#0D47A1", "#2E7D32", "#EF6C00", "#757575"][: len(names)]

    metrics = [
        ("decision_accuracy", "Decision Accuracy (%)", 100.0, (0, 108)),
        ("silent_failure_rate", "Silent Failure Rate (%) ↓ Lower is Safer", 100.0, (0, 60)),
        ("avg_cost", "Average Acquisition Cost ↓", 1.0, None),
        ("avg_return", "Mean Episode Utility / Return ↑", 1.0, None),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.6), dpi=160)
    fig.patch.set_facecolor("white")

    for ax, (key, title, scale, ylim) in zip(axes.flat, metrics):
        vals = [results[n][key] * scale for n in names]
        bars = ax.bar(names, vals, color=colors, width=0.55, edgecolor="#222222", linewidth=0.6)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.tick_params(axis="x", labelsize=8.8)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if key == "avg_return":
            ax.axhline(0.0, color="#333333", linewidth=0.8)

        for bar, v in zip(bars, vals):
            offset = (max(abs(x) for x in vals) * 0.03) if vals else 0.1
            y_pos = v + offset if v >= 0 else v - offset * 2.5
            fmt = f"{v:.1f}%" if scale == 100.0 else f"{v:.2f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                fmt,
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
