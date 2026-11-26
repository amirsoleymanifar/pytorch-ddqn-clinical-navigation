"""Unit tests for the Clinical Navigation POMDP environment and PyTorch Dueling DDQN."""

from __future__ import annotations

import os
import tempfile
import unittest
import numpy as np
import torch

from src.clinical_env import ClinicalNavigationEnv
from src.ddqn_agent import DuelingDDQNAgent
from src.baselines import StaticAllModalitiesPolicy, HeuristicThresholdPolicy


class TestClinicalNavigationDDQN(unittest.TestCase):
    def test_environment_state_shape_and_action_masking(self) -> None:
        env = ClinicalNavigationEnv(seed=7)
        state = env.reset()
        self.assertEqual(state.shape, (ClinicalNavigationEnv.STATE_DIM,))

        # Initially, terminal diagnostic decisions are masked until >=1 modality is observed
        init_mask = env.get_valid_action_mask()
        self.assertTrue(np.all(init_mask[:4]))
        self.assertFalse(np.any(init_mask[4:]))

        # Acquiring modality 0 masks modality 0 and enables terminal actions
        next_state, reward, done, _ = env.step(0)
        self.assertFalse(done)
        self.assertLess(reward, 0.0)
        self.assertEqual(next_state.shape, (ClinicalNavigationEnv.STATE_DIM,))
        mask_after = env.get_valid_action_mask()
        self.assertFalse(mask_after[0])
        self.assertTrue(np.all(mask_after[4:]))

    def test_ddqn_forward_and_gradient_step(self) -> None:
        env = ClinicalNavigationEnv(seed=11)
        agent = DuelingDDQNAgent(
            state_dim=ClinicalNavigationEnv.STATE_DIM,
            num_actions=ClinicalNavigationEnv.NUM_ACTIONS,
            hidden_dim=64,
            batch_size=16,
            seed=11,
            device="cpu",
        )

        # Populate replay buffer with masked transitions
        for _ in range(20):
            s = env.reset()
            done = False
            while not done:
                m = env.get_valid_action_mask()
                a = agent.select_action(s, m, epsilon=1.0)
                ns, r, done, _ = env.step(a)
                nm = env.get_valid_action_mask()
                agent.replay_buffer.push(s, a, r, ns, done, nm)
                s = ns

        loss = agent.update()
        self.assertIsNotNone(loss)
        self.assertTrue(np.isfinite(loss))

    def test_checkpoint_save_and_load_determinism(self) -> None:
        agent = DuelingDDQNAgent(
            state_dim=ClinicalNavigationEnv.STATE_DIM,
            num_actions=ClinicalNavigationEnv.NUM_ACTIONS,
            hidden_dim=64,
            seed=99,
            device="cpu",
        )
        sample_state = np.random.default_rng(1).random(ClinicalNavigationEnv.STATE_DIM).astype(np.float32)
        with torch.no_grad():
            q_before = agent.online_net(torch.from_numpy(sample_state).unsqueeze(0)).numpy()

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = os.path.join(tmpdir, "model.pt")
            agent.save(ckpt)
            loaded = DuelingDDQNAgent(
                state_dim=ClinicalNavigationEnv.STATE_DIM,
                num_actions=ClinicalNavigationEnv.NUM_ACTIONS,
                hidden_dim=64,
                seed=123,
                device="cpu",
            )
            loaded.load(ckpt)
            with torch.no_grad():
                q_after = loaded.online_net(torch.from_numpy(sample_state).unsqueeze(0)).numpy()

        np.testing.assert_allclose(q_before, q_after, atol=1e-6)

    def test_baselines_produce_valid_episodes(self) -> None:
        env = ClinicalNavigationEnv(seed=5)
        for policy in (StaticAllModalitiesPolicy(), HeuristicThresholdPolicy()):
            s = env.reset()
            done = False
            steps = 0
            while not done:
                mask = env.get_valid_action_mask()
                action = policy.select_action(s, mask)
                self.assertTrue(mask[action])
                s, _, done, _ = env.step(action)
                steps += 1
            self.assertLessEqual(steps, 5)


if __name__ == "__main__":
    unittest.main()
