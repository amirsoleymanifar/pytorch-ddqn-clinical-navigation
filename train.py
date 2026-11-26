"""End-to-end training script for the PyTorch Dueling DDQN Clinical Navigation Agent."""

from __future__ import annotations

import json
import os
from typing import List

import numpy as np

from evaluate import print_benchmark_table, run_full_evaluation
from src.clinical_env import ClinicalNavigationEnv
from src.ddqn_agent import DuelingDDQNAgent
from src.plotting import plot_training_curves


def train(config_path: str = "config.json") -> dict:
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    seed = int(cfg["seed"])
    env_cfg = cfg["env"]
    agent_cfg = cfg["agent"]
    train_cfg = cfg["training"]

    env = ClinicalNavigationEnv(seed=seed, **env_cfg)
    agent = DuelingDDQNAgent(
        state_dim=ClinicalNavigationEnv.STATE_DIM,
        num_actions=ClinicalNavigationEnv.NUM_ACTIONS,
        hidden_dim=int(agent_cfg["hidden_dim"]),
        learning_rate=float(agent_cfg["learning_rate"]),
        gamma=float(agent_cfg["gamma"]),
        batch_size=int(agent_cfg["batch_size"]),
        buffer_capacity=int(agent_cfg["buffer_capacity"]),
        tau=float(agent_cfg["tau"]),
        grad_clip_norm=float(agent_cfg["grad_clip_norm"]),
        seed=seed,
    )

    episodes = int(train_cfg["episodes"])
    warmup_steps = int(train_cfg["warmup_steps"])
    log_interval = int(train_cfg["log_interval"])

    eps_start = float(agent_cfg["epsilon_start"])
    eps_end = float(agent_cfg["epsilon_end"])
    eps_decay = int(agent_cfg["epsilon_decay_episodes"])

    episode_rewards: List[float] = []
    episode_losses: List[float] = []
    epsilons: List[float] = []
    total_env_steps = 0

    print(f"Training PyTorch Dueling DDQN on device: {agent.device} ({episodes} episodes)...")

    for ep in range(1, episodes + 1):
        frac = min(1.0, (ep - 1) / max(1, eps_decay))
        epsilon = eps_start + frac * (eps_end - eps_start)
        epsilons.append(epsilon)

        state = env.reset()
        done = False
        ep_reward = 0.0
        losses_in_ep: List[float] = []

        while not done:
            mask = env.get_valid_action_mask()
            action = agent.select_action(state, mask, epsilon=epsilon)
            next_state, reward, done, _ = env.step(action)
            next_mask = env.get_valid_action_mask()

            agent.replay_buffer.push(state, action, reward, next_state, done, next_mask)
            state = next_state
            ep_reward += reward
            total_env_steps += 1

            if total_env_steps >= warmup_steps:
                loss_val = agent.update()
                if loss_val is not None:
                    losses_in_ep.append(loss_val)

        episode_rewards.append(ep_reward)
        episode_losses.append(float(np.mean(losses_in_ep)) if losses_in_ep else 0.0)

        if ep % log_interval == 0 or ep == episodes:
            recent_r = float(np.mean(episode_rewards[-log_interval:]))
            recent_l = float(np.mean(episode_losses[-log_interval:]))
            print(
                f"  Episode {ep:>4}/{episodes} | Mean Return: {recent_r:>6.3f} | "
                f"Mean TD Loss: {recent_l:>6.4f} | Epsilon: {epsilon:.3f}"
            )

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("assets", exist_ok=True)

    ckpt_path = os.path.join("checkpoints", "dueling_ddqn.pt")
    agent.save(ckpt_path)
    plot_training_curves(episode_rewards, episode_losses, epsilons, output_path="assets/training_curves.png")
    print(f"\n[+] Saved trained model checkpoint to: {ckpt_path}")
    print("[+] Saved training curves to: assets/training_curves.png")

    results = run_full_evaluation(config_path=config_path, checkpoint_path=ckpt_path, save_plot=True)
    print_benchmark_table(results)
    print("[+] Saved benchmark comparison chart to: assets/benchmark_comparison.png")
    return results


if __name__ == "__main__":
    train()
