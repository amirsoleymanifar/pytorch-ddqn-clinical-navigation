"""Dueling Double Deep Q-Network (DDQN) Agent implemented in PyTorch.

Key algorithmic components:
- Dueling Q-Network architecture separating state-value V(s) and action-advantage A(s, a)
- Double Q-Learning target decouples action selection (online net) from evaluation (target net)
- Valid-action masking applied both during exploration/exploitation and Bellman target bootstrapping
- Experience Replay Buffer, Huber (Smooth L1) loss, gradient norm clipping, and Polyak soft updates
"""

from __future__ import annotations

from collections import deque
import random
from typing import Deque, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DuelingQNetwork(nn.Module):
    """Dueling MLP architecture with LayerNorm for stable Q-value estimation."""

    def __init__(self, state_dim: int, num_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.feature_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.advantage_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_actions),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        features = self.feature_net(state)
        value = self.value_head(features)
        advantage = self.advantage_head(features)
        return value + (advantage - advantage.mean(dim=-1, keepdim=True))


class ReplayBuffer:
    """Fixed-capacity experience replay buffer storing masked MDP transitions."""

    def __init__(self, capacity: int = 20000, seed: int = 42) -> None:
        self._buffer: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool, np.ndarray]] = deque(
            maxlen=capacity
        )
        self._rng = random.Random(seed)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        next_valid_mask: np.ndarray,
    ) -> None:
        self._buffer.append(
            (
                state.astype(np.float32),
                int(action),
                float(reward),
                next_state.astype(np.float32),
                bool(done),
                next_valid_mask.astype(bool),
            )
        )

    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        batch = self._rng.sample(self._buffer, batch_size)
        states, actions, rewards, next_states, dones, next_masks = zip(*batch)
        return (
            np.stack(states),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.stack(next_states),
            np.array(dones, dtype=np.float32),
            np.stack(next_masks),
        )

    def __len__(self) -> int:
        return len(self._buffer)


class DuelingDDQNAgent:
    """PyTorch Dueling Double DQN agent with action masking and Polyak soft target updates."""

    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        hidden_dim: int = 128,
        learning_rate: float = 1e-3,
        gamma: float = 0.98,
        batch_size: int = 64,
        buffer_capacity: int = 20000,
        tau: float = 0.01,
        grad_clip_norm: float = 5.0,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.tau = tau
        self.grad_clip_norm = grad_clip_norm
        self._rng = random.Random(seed)

        torch.manual_seed(seed)
        np.random.seed(seed)

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.online_net = DuelingQNetwork(state_dim, num_actions, hidden_dim).to(self.device)
        self.target_net = DuelingQNetwork(state_dim, num_actions, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.AdamW(self.online_net.parameters(), lr=learning_rate, weight_decay=1e-4)
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity, seed=seed)

    def select_action(
        self,
        state: np.ndarray,
        valid_mask: np.ndarray,
        epsilon: float = 0.0,
    ) -> int:
        """Select a valid action via masked epsilon-greedy exploration."""
        valid_actions = np.where(valid_mask)[0]
        if len(valid_actions) == 0:
            raise ValueError("No valid actions available in mask.")

        if epsilon > 0.0 and self._rng.random() < epsilon:
            return int(self._rng.choice(valid_actions.tolist()))

        with torch.no_grad():
            state_t = torch.from_numpy(state).unsqueeze(0).to(self.device)
            q_values = self.online_net(state_t).squeeze(0)
            mask_t = torch.from_numpy(valid_mask).to(self.device)
            masked_q = q_values.masked_fill(~mask_t, float("-inf"))
            return int(torch.argmax(masked_q).item())

    def update(self) -> Optional[float]:
        """Sample a minibatch from replay memory and perform one Double DQN gradient step."""
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones, next_masks = self.replay_buffer.sample(self.batch_size)

        states_t = torch.from_numpy(states).to(self.device)
        actions_t = torch.from_numpy(actions).unsqueeze(1).to(self.device)
        rewards_t = torch.from_numpy(rewards).unsqueeze(1).to(self.device)
        next_states_t = torch.from_numpy(next_states).to(self.device)
        dones_t = torch.from_numpy(dones).unsqueeze(1).to(self.device)
        next_masks_t = torch.from_numpy(next_masks).to(self.device)

        current_q = self.online_net(states_t).gather(1, actions_t)

        with torch.no_grad():
            # Double DQN: select best valid next action using online_net, evaluate via target_net
            next_online_q = self.online_net(next_states_t).masked_fill(~next_masks_t, float("-inf"))
            best_next_actions = next_online_q.argmax(dim=1, keepdim=True)
            next_target_q = self.target_net(next_states_t).gather(1, best_next_actions)
            td_target = rewards_t + (1.0 - dones_t) * self.gamma * next_target_q

        loss = F.smooth_l1_loss(current_q, td_target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), self.grad_clip_norm)
        self.optimizer.step()

        # Soft Polyak target network update
        with torch.no_grad():
            for target_param, online_param in zip(self.target_net.parameters(), self.online_net.parameters()):
                target_param.data.mul_(1.0 - self.tau).add_(self.tau * online_param.data)

        return float(loss.item())

    def save(self, path: str) -> None:
        torch.save(
            {
                "online_state_dict": self.online_net.state_dict(),
                "target_state_dict": self.target_net.state_dict(),
                "state_dim": self.state_dim,
                "num_actions": self.num_actions,
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt: Dict[str, object] = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(ckpt["online_state_dict"])  # type: ignore[arg-type]
        self.target_net.load_state_dict(ckpt["target_state_dict"])  # type: ignore[arg-type]
        self.online_net.eval()
        self.target_net.eval()
