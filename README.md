# PyTorch Dueling DDQN for Cost-Aware Multimodal Clinical Navigation

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![RL](https://img.shields.io/badge/Deep%20RL-Dueling%20Double%20DQN-2E7D32)](src/ddqn_agent.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A self-contained **PyTorch Deep Reinforcement Learning** framework implementing a **Dueling Double Deep Q-Network (DDQN)** with valid-action masking for **cost-aware sequential data navigation and principled abstention** in multimodal clinical decision support.

Extending tabular multi-agent Q-learning resource optimization into continuous-state Deep RL, this agent learns parsimonious diagnostic trajectories: resolving straightforward cases using fast, inexpensive modalities, selectively escalating borderline oncology cases to high-precision 3D imaging or genomic assays, and **abstaining** when confronted with corrupted or contradictory multimodal evidence.

![PyTorch Dueling DDQN Architecture](assets/architecture.png)

---

## Problem Formulation (POMDP)

Each patient case is modeled as a finite-horizon Markov Decision Process $(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$:

* **Continuous State ($\mathbf{s}_t \in \mathbb{R}^{16}$):** Concatenation of observed modality risk estimates (4), per-modality signal quality / SNR scores (4), binary acquisition mask (4), and running summary statistics — confidence-weighted posterior mean, cross-modal spread, mean observed quality, and normalized budget spent (4).
* **Masked Action Space ($\mathcal{A}$, $|\mathcal{A}| = 7$):**
  * **Acquisition Actions (`0–3`):** `clinical_ehr` (cost `0.15`, `80 ms`), `lab_biomarkers` (cost `0.25`, `120 ms`), `mri_radiomics` (cost `0.80`, `650 ms`), `genomic_panel` (cost `1.20`, `950 ms`). Already-acquired modalities are masked out.
  * **Terminal Clinical Decisions (`4–6`):** `predict_low_risk`, `predict_high_risk`, or `abstain_and_escalate` (enabled only after acquiring at least one modality).
* **Multi-Objective Reward ($\mathcal{R}$):**
  * Acquisition step: $r_t = -\lambda \cdot \text{cost}(a_t)$
  * Terminal step: $+2.5$ for accurate diagnosis, $-4.0$ for misdiagnosis or silent failure on ambiguous/corrupted cases, $+2.0$ for principled abstention on ambiguous cases, and $-0.6$ for unnecessary abstention on clear cases.

### Dueling Double DQN Update with Action Masking
The online network $Q_\theta(s, a) = V_\theta(s) + \left(A_\theta(s, a) - \frac{1}{|\mathcal{A}|}\sum_{a'} A_\theta(s, a')\right)$ is trained with Huber (Smooth L1) loss against the masked Double Q-learning target:

$$y_t = r_t + \gamma (1 - d_t)\, Q_{\bar{\theta}}\!\left(s_{t+1},\; \arg\max_{a' \in \mathcal{A}_{\text{valid}}(s_{t+1})} Q_\theta(s_{t+1}, a')\right)$$

Target parameters $\bar{\theta}$ track $\theta$ via Polyak averaging ($\tau = 0.01$) with gradient-norm clipping and AdamW optimization.

### Adaptive Diagnostic Trajectories
![Adaptive Multimodal Diagnostic Trajectories](assets/diagnostic_trajectories.png)

---

## Empirical Results (Held-Out Cohort of 500 Multimodal Cases)

![Key Empirical Results](assets/kpi_summary_banner.png)

Evaluated on 500 unseen multimodal patient cases spanning clear (`40%`), borderline/hard (`35%`), and ambiguous/corrupted (`25%`) regimes:

| Policy | Decision Accuracy | Silent Failure Rate ↓ | Avg Acquisition Cost ↓ | Avg Latency (ms) ↓ | Avg Modalities Used | Mean Utility / Return ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dueling DDQN (PyTorch)** | **96.8%** | **1.2%** | **0.468** | **326.6 ms** | **1.41** | **+2.017** |
| Rule-Based Heuristic | 75.0% | 0.0% | 0.941 | 639.4 ms | 2.68 | +1.272 |
| Static All-Modalities | 76.6% | 23.4% | 2.400 | 1800.0 ms | 4.00 | +0.139 |
| Random Valid Policy | 32.4% | 16.4% | 1.034 | 776.8 ms | 1.71 | -1.427 |

**Key Takeaways:**
* **80.5% Lower Acquisition Cost & 81.9% Lower Latency** than exhaustively running all modalities (`0.468` vs. `2.400` cost; `326.6 ms` vs. `1800.0 ms`), while raising accuracy from `76.6%` to **`96.8%`**.
* **94.9% Reduction in Silent Failures** compared to static multimodal fusion (`1.2%` vs. `23.4%`), demonstrating learned uncertainty-aware abstention.
* **+58.6% Higher Overall Utility** than a hand-crafted sequential threshold heuristic (`+2.017` vs. `+1.272`).

### Training Diagnostics
![Training Curves](assets/training_curves.png)

### Benchmark Comparison
![Benchmark Comparison](assets/benchmark_comparison.png)

---

## Repository Structure

```text
pytorch-ddqn-clinical-navigation/
├── src/
│   ├── __init__.py
│   ├── clinical_env.py    # Continuous-state multimodal POMDP environment & action masking
│   ├── ddqn_agent.py      # PyTorch Dueling Q-Network, ReplayBuffer, Double DQN & Polyak updates
│   ├── baselines.py       # Static All-Modalities, Rule-Based Heuristic, and Random policies
│   └── plotting.py        # Matplotlib figures for training convergence and benchmark evaluation
├── tests/
│   ├── __init__.py
│   └── test_ddqn.py       # Unit tests for masking, forward/backward pass, checkpoints & baselines
├── assets/
│   ├── architecture.png
│   ├── kpi_summary_banner.png
│   ├── diagnostic_trajectories.png
│   ├── training_curves.png
│   └── benchmark_comparison.png
├── checkpoints/
│   └── .gitkeep
├── config.json            # Hyperparameters and reward-shaping weights
├── train.py               # End-to-end training, checkpoint export, evaluation & plotting
├── evaluate.py            # Standalone held-out evaluation script
├── requirements.txt       # Python dependencies (PyTorch, NumPy, Matplotlib)
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quickstart

### 1. Clone & Install
```bash
git clone https://github.com/amirsoleymanifar/pytorch-ddqn-clinical-navigation.git
cd pytorch-ddqn-clinical-navigation
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train & Benchmark
```bash
python train.py
```
Trains the PyTorch Dueling DDQN over 2,400 episodes, saves the checkpoint to `checkpoints/dueling_ddqn.pt`, evaluates on 500 held-out cases, and regenerates the figures in `assets/`.

### 3. Evaluate Saved Checkpoint
```bash
python evaluate.py
```

### 4. Run Unit Tests
```bash
python -m unittest discover -s tests -v
```

---

## License
Released under the [MIT License](LICENSE).
