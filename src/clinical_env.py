"""Cost-Aware Multimodal Clinical Navigation POMDP Environment.

Formulates sequential diagnostic tool acquisition and principled clinical abstention
as a finite-horizon Markov Decision Process (MDP) with continuous state observations
and valid-action masking.

Modalities (Actions 0..3):
    0 - clinical_ehr   : Fast, inexpensive EHR history summary (cost=0.15, latency=80 ms)
    1 - lab_biomarkers : Quantitative lab panel & velocity (cost=0.25, latency=120 ms)
    2 - mri_radiomics  : 3D mpMRI segmentation / radiomics (cost=0.80, latency=650 ms)
    3 - genomic_panel  : Targeted molecular/genomic assay (cost=1.20, latency=950 ms)

Terminal Decision Actions (Actions 4..6):
    4 - predict_low_risk
    5 - predict_high_risk
    6 - abstain_and_escalate
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class ModalitySpec:
    index: int
    name: str
    cost: float
    latency_ms: float
    base_noise_easy: float
    base_noise_hard: float


MODALITY_SPECS: Tuple[ModalitySpec, ...] = (
    ModalitySpec(0, "clinical_ehr", cost=0.15, latency_ms=80.0, base_noise_easy=0.14, base_noise_hard=0.38),
    ModalitySpec(1, "lab_biomarkers", cost=0.25, latency_ms=120.0, base_noise_easy=0.12, base_noise_hard=0.34),
    ModalitySpec(2, "mri_radiomics", cost=0.80, latency_ms=650.0, base_noise_easy=0.09, base_noise_hard=0.11),
    ModalitySpec(3, "genomic_panel", cost=1.20, latency_ms=950.0, base_noise_easy=0.07, base_noise_hard=0.08),
)

ACTION_NAMES: Dict[int, str] = {
    0: "acquire_clinical_ehr",
    1: "acquire_lab_biomarkers",
    2: "acquire_mri_radiomics",
    3: "acquire_genomic_panel",
    4: "predict_low_risk",
    5: "predict_high_risk",
    6: "abstain_and_escalate",
}


class ClinicalNavigationEnv:
    """Continuous-state MDP for cost-aware multimodal data navigation and abstention."""

    NUM_MODALITIES = 4
    ACTION_PREDICT_LOW = 4
    ACTION_PREDICT_HIGH = 5
    ACTION_ABSTAIN = 6
    NUM_ACTIONS = 7
    STATE_DIM = 16  # 4 values + 4 qualities + 4 masks + 4 summary statistics

    def __init__(
        self,
        cost_weight: float = 0.35,
        reward_correct: float = 2.5,
        reward_wrong: float = -4.0,
        reward_abstain_ambiguous: float = 2.0,
        reward_abstain_clear: float = -0.6,
        ambiguous_case_prob: float = 0.25,
        hard_case_prob: float = 0.35,
        seed: Optional[int] = None,
    ) -> None:
        self.cost_weight = cost_weight
        self.reward_correct = reward_correct
        self.reward_wrong = reward_wrong
        self.reward_abstain_ambiguous = reward_abstain_ambiguous
        self.reward_abstain_clear = reward_abstain_clear
        self.ambiguous_case_prob = ambiguous_case_prob
        self.hard_case_prob = hard_case_prob
        self.rng = np.random.default_rng(seed)

        # Episode latent variables
        self.regime: str = "easy"  # "easy" | "hard" | "ambiguous"
        self.true_label: int = 0   # 0 (low risk), 1 (high risk), -1 (ambiguous / OOD)
        self._latent_values = np.zeros(self.NUM_MODALITIES, dtype=np.float32)
        self._latent_qualities = np.zeros(self.NUM_MODALITIES, dtype=np.float32)

        # Observable state buffers
        self.obs_values = np.zeros(self.NUM_MODALITIES, dtype=np.float32)
        self.obs_qualities = np.zeros(self.NUM_MODALITIES, dtype=np.float32)
        self.acquired_mask = np.zeros(self.NUM_MODALITIES, dtype=np.float32)
        self.total_cost: float = 0.0
        self.total_latency_ms: float = 0.0
        self.steps: int = 0
        self.done: bool = False

    def _sample_patient_case(self) -> None:
        """Sample a synthetic multimodal oncology patient with regime-dependent SNR."""
        u = float(self.rng.random())
        if u < self.ambiguous_case_prob:
            self.regime = "ambiguous"
            self.true_label = -1
        elif u < self.ambiguous_case_prob + self.hard_case_prob:
            self.regime = "hard"
            self.true_label = int(self.rng.integers(0, 2))
        else:
            self.regime = "easy"
            self.true_label = int(self.rng.integers(0, 2))

        values = np.zeros(self.NUM_MODALITIES, dtype=np.float32)
        qualities = np.zeros(self.NUM_MODALITIES, dtype=np.float32)

        if self.regime == "easy":
            # Clean, concordant signals across cheap and expensive modalities
            base_signal = 0.85 if self.true_label == 1 else 0.15
            for spec in MODALITY_SPECS:
                val = base_signal + float(self.rng.normal(0.0, spec.base_noise_easy))
                values[spec.index] = float(np.clip(val, 0.0, 1.0))
                qualities[spec.index] = float(np.clip(self.rng.normal(0.90, 0.05), 0.72, 0.99))

        elif self.regime == "hard":
            # Cheap modalities are noisy/borderline; imaging/genomics resolve the true state
            base_signal = 0.88 if self.true_label == 1 else 0.12
            for spec in MODALITY_SPECS:
                if spec.index in (0, 1):
                    # Borderline or weakly informative cheap modalities
                    center = 0.50 + (0.08 if self.true_label == 1 else -0.08)
                    val = center + float(self.rng.normal(0.0, 0.18))
                    qual = float(np.clip(self.rng.normal(0.58, 0.08), 0.38, 0.72))
                else:
                    # High-precision advanced modalities clearly separate the lesion class
                    val = base_signal + float(self.rng.normal(0.0, spec.base_noise_hard))
                    qual = float(np.clip(self.rng.normal(0.92, 0.04), 0.80, 0.99))
                values[spec.index] = float(np.clip(val, 0.0, 1.0))
                qualities[spec.index] = qual

        else:
            # Ambiguous / corrupted regime: conflicting modalities & degraded scan/assay SNR
            conflict_pattern = self.rng.choice([-1, 1])
            for spec in MODALITY_SPECS:
                if spec.index % 2 == 0:
                    center = 0.78 if conflict_pattern > 0 else 0.22
                else:
                    center = 0.22 if conflict_pattern > 0 else 0.78
                val = center + float(self.rng.normal(0.0, 0.14))
                qual = float(np.clip(self.rng.normal(0.40, 0.10), 0.18, 0.62))
                values[spec.index] = float(np.clip(val, 0.0, 1.0))
                qualities[spec.index] = qual

        self._latent_values = values
        self._latent_qualities = qualities

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Start a new patient navigation episode and return initial continuous state."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self._sample_patient_case()
        self.obs_values = np.zeros(self.NUM_MODALITIES, dtype=np.float32)
        self.obs_qualities = np.zeros(self.NUM_MODALITIES, dtype=np.float32)
        self.acquired_mask = np.zeros(self.NUM_MODALITIES, dtype=np.float32)
        self.total_cost = 0.0
        self.total_latency_ms = 0.0
        self.steps = 0
        self.done = False

        return self._build_state()

    def get_valid_action_mask(self) -> np.ndarray:
        """Return boolean mask of valid actions (prevents re-acquiring observed modalities)."""
        mask = np.ones(self.NUM_ACTIONS, dtype=bool)
        for idx in range(self.NUM_MODALITIES):
            if self.acquired_mask[idx] > 0.5:
                mask[idx] = False
        # Require at least one observation before making a diagnostic prediction
        if float(self.acquired_mask.sum()) < 0.5:
            mask[self.ACTION_PREDICT_LOW] = False
            mask[self.ACTION_PREDICT_HIGH] = False
            mask[self.ACTION_ABSTAIN] = False
        return mask

    def _build_state(self) -> np.ndarray:
        """Construct the 16-dimensional continuous feature vector for the Q-network."""
        acquired_indices = np.where(self.acquired_mask > 0.5)[0]
        if len(acquired_indices) > 0:
            vals = self.obs_values[acquired_indices]
            quals = self.obs_qualities[acquired_indices]
            weight_sum = float(np.sum(quals)) + 1e-6
            weighted_mean = float(np.sum(vals * quals) / weight_sum)
            spread = float(np.max(vals) - np.min(vals)) if len(vals) > 1 else 0.0
            mean_qual = float(np.mean(quals))
        else:
            weighted_mean = 0.5
            spread = 0.0
            mean_qual = 0.0

        summary = np.array(
            [
                weighted_mean,
                spread,
                mean_qual,
                min(1.0, self.total_cost / 2.4),
            ],
            dtype=np.float32,
        )
        return np.concatenate(
            [self.obs_values, self.obs_qualities, self.acquired_mask, summary]
        ).astype(np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """Execute either a modality-acquisition action or a terminal clinical decision."""
        if self.done:
            raise RuntimeError("Cannot call step() on a terminated episode. Call reset() first.")

        self.steps += 1
        info: Dict[str, Any] = {
            "regime": self.regime,
            "true_label": self.true_label,
            "action_name": ACTION_NAMES[action],
            "correct": False,
            "silent_failure": False,
            "abstained": False,
        }

        # Case 1: Modality Acquisition Action
        if 0 <= action < self.NUM_MODALITIES:
            spec = MODALITY_SPECS[action]
            if self.acquired_mask[action] > 0.5:
                # Defensive penalty if mask was ignored by an external caller
                return self._build_state(), -0.5, False, info

            self.acquired_mask[action] = 1.0
            self.obs_values[action] = self._latent_values[action]
            self.obs_qualities[action] = self._latent_qualities[action]
            self.total_cost += spec.cost
            self.total_latency_ms += spec.latency_ms

            reward = -self.cost_weight * spec.cost
            info["total_cost"] = round(self.total_cost, 4)
            info["total_latency_ms"] = round(self.total_latency_ms, 2)
            return self._build_state(), float(reward), False, info

        # Case 2: Terminal Clinical Decision
        self.done = True
        if action == self.ACTION_ABSTAIN:
            info["abstained"] = True
            if self.regime == "ambiguous":
                reward = self.reward_abstain_ambiguous
                info["correct"] = True
            else:
                reward = self.reward_abstain_clear
                info["correct"] = False
        elif action in (self.ACTION_PREDICT_LOW, self.ACTION_PREDICT_HIGH):
            predicted_label = 0 if action == self.ACTION_PREDICT_LOW else 1
            if self.regime == "ambiguous":
                # Silent clinical failure: agent guessed on an ambiguous/corrupted case
                reward = self.reward_wrong
                info["correct"] = False
                info["silent_failure"] = True
            elif predicted_label == self.true_label:
                reward = self.reward_correct
                info["correct"] = True
            else:
                reward = self.reward_wrong
                info["correct"] = False
        else:
            raise ValueError(f"Invalid action index: {action}")

        info["total_cost"] = round(self.total_cost, 4)
        info["total_latency_ms"] = round(self.total_latency_ms, 2)
        info["num_modalities"] = int(self.acquired_mask.sum())
        return self._build_state(), float(reward), True, info
