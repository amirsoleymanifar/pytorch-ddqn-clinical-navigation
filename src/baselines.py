"""Baseline diagnostic policies for benchmarking against the PyTorch Dueling DDQN agent."""

from __future__ import annotations

import numpy as np
from src.clinical_env import ClinicalNavigationEnv


class StaticAllModalitiesPolicy:
    """Exhaustive baseline: acquires all 4 modalities and predicts via weighted fusion (no abstention)."""

    name = "Static All-Modalities"

    def select_action(self, state: np.ndarray, valid_mask: np.ndarray) -> int:
        for modality_idx in range(ClinicalNavigationEnv.NUM_MODALITIES):
            if valid_mask[modality_idx]:
                return modality_idx
        weighted_mean = float(state[12])
        return (
            ClinicalNavigationEnv.ACTION_PREDICT_HIGH
            if weighted_mean >= 0.5
            else ClinicalNavigationEnv.ACTION_PREDICT_LOW
        )


class HeuristicThresholdPolicy:
    """Rule-based clinical heuristic: starts cheap, escalates on ambiguity, abstains on high spread."""

    name = "Rule-Based Heuristic"

    def select_action(self, state: np.ndarray, valid_mask: np.ndarray) -> int:
        # Always acquire EHR and Biomarkers first
        if valid_mask[0]:
            return 0
        if valid_mask[1]:
            return 1

        weighted_mean = float(state[12])
        spread = float(state[13])
        mean_qual = float(state[14])

        # Confident enough from cheap modalities
        if mean_qual >= 0.80 and spread <= 0.25 and abs(weighted_mean - 0.5) >= 0.22:
            return (
                ClinicalNavigationEnv.ACTION_PREDICT_HIGH
                if weighted_mean >= 0.5
                else ClinicalNavigationEnv.ACTION_PREDICT_LOW
            )

        # Escalate to MRI radiomics if not yet acquired
        if valid_mask[2]:
            return 2

        if spread >= 0.35 or mean_qual < 0.62:
            return ClinicalNavigationEnv.ACTION_ABSTAIN

        return (
            ClinicalNavigationEnv.ACTION_PREDICT_HIGH
            if weighted_mean >= 0.5
            else ClinicalNavigationEnv.ACTION_PREDICT_LOW
        )


class RandomValidPolicy:
    """Uniform random selection over valid masked actions (lower-bound sanity check)."""

    name = "Random Valid Policy"

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)

    def select_action(self, state: np.ndarray, valid_mask: np.ndarray) -> int:
        valid = np.where(valid_mask)[0]
        return int(self.rng.choice(valid))
