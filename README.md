# AP-DRC: Delayed-Feedback Safe Online Residual Calibration for Frozen Black-Box Time-Series Forecasters

This repository provides the **anonymized code, evaluation protocols, and complete summary tables** accompanying the paper *"AP-DRC: Delayed-Feedback Safe Online Residual Calibration for Frozen Black-Box Time-Series Forecasters"* (implementation codename: `Shared V6.5`).

---

## 1. Repository Structure

```text
Reviewer_Artifact/
├── README.md
├── .gitignore
├── code/
│   ├── core/                        # Core AP-DRC (v65) calibration engine & benchmark runners
│   │   ├── v65/                     # Default delta-mode causal replay, rolling ridge, shrinkage
│   │   ├── phase2_server/           # Core ridge regression, causal features, and metrics
│   │   ├── v6matrix/                # Supervised backbone (Track A) matrix evaluation harness
│   │   └── v6x/                     # Efficiency, memory, and CRC diagnostic utilities
│   └── ablation/                    # Long-horizon (H=336, 720) component ablation & audit scripts
│       ├── run_reproduce_ablation.py
│       ├── prior_audit/             # Cluster exposure & reference verification
│       └── reproduction/            # Bounded audit, shared replay, evaluation & summarization
└── results/
    ├── 01_Track_A/
    │   └── summary/                 # Track A (5 public datasets × 3 supervised backbones × 4 horizons)
    ├── 02_Track_B/
    │   ├── summary/                 # Track B (6 public datasets × 2 foundation models × 4 horizons)
    │   └── electricity_diagnostics/ # Native 321-variate latency, memory & scale audit
    ├── 03_Long_Horizon_Ablation/
    │   ├── summary/                 # Combined H=336/720 ablation, HLN-DM + BH-FDR, 95% Bootstrap CI,
    │   │                            # covariance rank diagnostics, and parity/zero-leakage audit
    │   ├── track_a/summary/         # Per-setting Track A ablation tables
    │   └── track_b/summary/         # Per-setting Track B ablation tables
    ├── 04_Track_C_Industrial/
    │   ├── protocol/                # Sanitized evaluation protocol & public promotion calendar
    │   ├── linear_summary/          # Slice-level summary metrics on the industrial warehouse benchmark
    │   └── weighting_27_variants/   # 27-variant weighting ablation outputs
    └── paper_tables/                # Publication-ready Markdown/LaTeX tables and audit reports
```

---

## 2. Mapping Between Paper Tables and Artifact Files

| Paper Experiment / Table | Artifact Location |
|---|---|
| **Track A** (Supervised backbones: PatchTST, TimeXer, TimesNet across 5 public datasets) | `results/01_Track_A/summary/` & `results/paper_tables/track_a/` |
| **Track B** (Frozen foundation models: TimesFM, Chronos-2 across 6 public datasets) | `results/02_Track_B/summary/` & `results/paper_tables/track_b/` |
| **Electricity Efficiency & Joint Inference Probes** | `results/02_Track_B/summary/track_b_electricity_*.csv` & `results/02_Track_B/electricity_diagnostics/` |
| **Long-Horizon Component Ablation (`H ∈ {336, 720}`)** | `results/03_Long_Horizon_Ablation/summary/` |
| **Track C** (Industrial logistics warehouse workload, linear & `log1p` scales) | `results/04_Track_C_Industrial/` & `results/paper_tables/track_c*` |

---

## 3. Core Algorithm Entry Points

The core AP-DRC (`Shared V6.5`) calibration logic resides in `code/core/v65/`:
- `code/core/v65/core.py`: Online rolling ridge regression anchored to the frozen offline prior, with block-cluster robust covariance estimation.
- `code/core/v65/features.py`: Block-wise maturity boundary handling and 26-dimensional strictly causal feature construction.
- `code/core/v65/replay.py`: Strictly causal online replay (`delta` mode) with two-stage shrinkage (position-level shrinkage $\rho_{0,h,v}$ and trajectory-level risk-budgeted shrinkage $\rho_{h,v}$ with proxy budget $B$).

---

## 4. Datasets, Foundation Models, and Large Artifacts

To comply with GitHub file-size limits and double-blind / data-governance requirements, large binary artifacts and proprietary business records are excluded from this repository:

1. **Public Benchmarks (Tracks A & B)**:
   - **ETT-small** (`ETTh1`, `ETTh2`, `ETTm1`, `ETTm2`), **Weather**, and **Electricity (ECL)** are standard public time-series benchmarks available from the official [Autoformer / Time-Series-Library](https://github.com/thuml/Time-Series-Library) repositories.
2. **Pretrained Foundation Models (Track B)**:
   - **TimesFM** and **Chronos-2** are publicly available via Hugging Face.
3. **Trained Supervised Checkpoints & Full Test Trajectories (~5.5 GB)**:
   - Full checkpoints (`PatchTST`, `TimeXer`, `TimesNet`) and per-task test trajectories (`.npz` / `.npy`) can be hosted on **Zenodo** or **OSF** (insert anonymous download link here if required by the venue: `<ZENODO_OR_OSF_LINK>`).
4. **Industrial Logistics Data (Track C)**:
   - Raw transaction workbooks and raw warehouse aggregates are proprietary enterprise data protected by a non-disclosure agreement (NDA) and are therefore **not** included.
   - We provide the full sanitized evaluation protocol (`results/04_Track_C_Industrial/protocol/benchmark_protocol.json`), public promotion schedule (`public_promo_schedule_2024_2026.json`), and complete slice-level / ablation summary outputs for verification.

---

## 5. Environment Requirements

- Python `>= 3.10`
- Core dependencies: `numpy`, `scipy`, `pandas`, `scikit-learn`, `torch` (for backbone inference in Tracks A & B)
