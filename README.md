<div align="center">

<img src="docs/assets/astronova-hero.svg" alt="ASTRONOVA — AI-Powered Space Weather Intelligence Banner" width="100%"/>

<br/>

<img src="docs/assets/astronova-typing.svg" alt="ASTRONOVA Animated Title" width="82%"/>

<br/>

# ASTRONOVA

### **AI-Powered Space Weather Intelligence System & Solar Flare Forecasting Platform**

*Watching the Sun with authentic multi-instrument telemetry, causal machine learning, and verified multimodal AI.*

<br/>

[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js 16](https://img.shields.io/badge/Next.js-16-000000?style=for-the-badge&logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![TypeScript 5](https://img.shields.io/badge/TypeScript-5-3178C6?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Kaggle T4 GPU](https://img.shields.io/badge/Kaggle-Tesla%20T4%20GPU-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/)
[![SHA-256 Verified](https://img.shields.io/badge/Checkpoints-SHA--256%20Verified-16A34A?style=for-the-badge&logo=checkmarx&logoColor=white)](docs/SECURITY.md)

<br/>

[**Explore Models**](docs/AI_MODELS.md) •
[**Architecture**](docs/ARCHITECTURE.md) •
[**Datasets**](docs/DATASETS.md) •
[**Validation**](docs/SCIENTIFIC_VALIDATION.md) •
[**Training Pipeline**](docs/TRAINING_PIPELINE.md) •
[**API Reference**](docs/API_REFERENCE.md) •
[**Security**](docs/SECURITY.md) •
[**Limitations**](docs/KNOWN_LIMITATIONS.md)

</div>

---

## Table of Contents

<details open>
<summary><strong>Click to expand / collapse navigation</strong></summary>

1. [Project Overview](#1-project-overview)
2. [Problem Statement & Research Motivation](#2-problem-statement--research-motivation)
3. [Project Objectives & Key Features](#3-project-objectives--key-features)
4. [ASTRONOVA AI Model Ecosystem (15 Models)](#4-astronova-ai-model-ecosystem-15-models)
5. [Mathematical Foundations](#5-mathematical-foundations)
6. [Scientific Results & Model Comparison](#6-scientific-results--model-comparison)
7. [Forecasting Methodology, Temporal Learning & Sensor Fusion](#7-forecasting-methodology-temporal-learning--sensor-fusion)
8. [Authentic Data Sources & Processing Pipeline](#8-authentic-data-sources--processing-pipeline)
9. [Model Training, Unified Registry & Inference Architecture](#9-model-training-unified-registry--inference-architecture)
10. [Explainable AI, Impact Assessment & AI Copilot](#10-explainable-ai-impact-assessment--ai-copilot)
11. [System Architecture & Microservices](#11-system-architecture--microservices)
12. [API Reference Summary](#12-api-reference-summary)
13. [Technology Stack](#13-technology-stack)
14. [Repository Structure](#14-repository-structure)
15. [Installation, Configuration & Execution](#15-installation-configuration--execution)
16. [Testing, Security & Data Integrity](#16-testing-security--data-integrity)
17. [Scientific Limitations, Known Issues & Future Scope](#17-scientific-limitations-known-issues--future-scope)
18. [Contributors, Acknowledgements & License](#18-contributors-acknowledgements--license)

</details>

---

## 1. Project Overview

**ASTRONOVA** is a research-grade, end-to-end **space weather intelligence and solar flare forecasting platform** built around **authentic, contemporaneous solar observations** from:

- **NOAA GOES XRS** (1-minute soft & hard X-ray flux, `2024-10-01` to `2025-01-01`),
- **ISRO Aditya-L1 SoLEXS** (Solar Low Energy X-ray Spectrometer, 1–15 keV soft X-ray light curves),
- **ISRO Aditya-L1 HEL1OS** (High Energy L1 Orbiting X-ray Spectrometer, 10–150 keV hard X-ray observations), and
- **NOAA / NASA DONKI Solar Flare Catalog** (307 verified Solar Cycle 25 flare events).

The platform spans **15 publicly documented AI models** across **Classical Machine Learning (5)**, **Temporal Deep Learning (6)**, and **Multimodal Sensor Fusion (4)**, served behind **11 FastAPI microservices**, a **SHA-256-verified Unified Model Registry**, **validation-only post-hoc temperature calibration**, **Explainable AI**, and a **Next.js 16 operational dashboard**.

> **Scope Note:** Public documentation presents ASTRONOVA's selected **15-model published ecosystem** independently of additional historical research artifacts stored in the repository. All historical source code, datasets, checkpoints, and reports remain preserved on disk.

<div align="center">
  <img src="docs/assets/astronova-workflow.svg" alt="ASTRONOVA Scientific Research-to-Inference Workflow" width="100%"/>
</div>

---

## 2. Problem Statement & Research Motivation

Solar flares release vast quantities of electromagnetic radiation and energetic particles capable of disrupting:

- **HF radio communications** and aviation navigation across polar routes,
- **GNSS / GPS positioning accuracy** via sudden ionospheric disturbances,
- **LEO/GEO satellite electronics, star trackers, and drag profiles**, and
- **High-latitude power grids** during geomagnetic storms.

Yet operational solar flare forecasting remains scientifically challenging because:

1. **Severe Class Imbalance:** Strong M- and X-class flares are rare compared to quiet solar intervals (e.g., `14.69%` positive at the `1h` horizon during the Solar Cycle 25 maximum test window, and far lower during solar minimum).
2. **Temporal Leakage Hazards:** Naive random splits, bidirectional smoothing (`bfill`), or `nearest`-neighbor sensor merges leak future flare signatures into inputs and produce artificially inflated accuracy.
3. **Heterogeneous Multi-Instrument Cadence:** Combining 1-minute GOES XRS with 1-second SoLEXS and sub-second HEL1OS observations requires strict UTC backward-only alignment and explicit missing-modality masks.
4. **Calibration Drift:** Imbalance-aware losses (such as focal loss) improve ranking skill while pushing raw predicted probabilities away from true event frequencies, inflating Expected Calibration Error (ECE).

ASTRONOVA addresses these challenges with **strictly causal feature engineering**, **chronological 70/10/20 splits with a 6-hour embargo gap**, **explicit missing-modality masking**, **independent scientific audits with bootstrap confidence intervals**, and **SHA-256-verified unified inference**.

---

## 3. Project Objectives & Key Features

| Objective | ASTRONOVA Implementation |
|---|---|
| **Authentic Science** | Strict three-tier dataset registry isolating verified observations from synthetic/invalid files. |
| **Zero Data Leakage** | Backward-only rolling features, `searchsorted(side="left")` event history, `merge_asof(direction="backward")`, train-only scaling, and 6-hour split gaps. |
| **Model Diversity** | 15 publicly documented architectures spanning linear models, ensembles, RNNs, causal CNNs, Transformers, multi-horizon networks, and multimodal fusion. |
| **Honest Evaluation** | Reported alongside **Climatology** and **Persistence** baselines using ROC-AUC, PR-AUC, TSS, HSS, F1, Brier score, ECE, and confusion matrices. |
| **Reliable Deployment** | Unified Model Registry with SHA-256 verification before loading any checkpoint, explicit refusal (`HTTP 403`) for failed/blocked models, and validation-only temperature scaling. |
| **Interpretability & Risk** | Dedicated XAI, Earth Impact, Satellite Risk, RAG, and AI Copilot microservices. |

---

## 4. ASTRONOVA AI Model Ecosystem (15 Models)

<div align="center">
  <img src="docs/assets/astronova-model-ecosystem.svg" alt="ASTRONOVA 15-Model Public AI Ecosystem" width="100%"/>
</div>

### Complete Public Model Registry Summary

| # | Category | Model | Registry ID | Lifecycle Status | Inference |
|---:|---|---|---|---|---|
| 1 | Classical ML | **Logistic Regression** | `ASTRONOVA-LOGREG-v1.0-TASK_A-h1h` | `CONDITIONALLY_VALIDATED` | Enabled |
| 2 | Classical ML | **Calibrated Linear SVM** | `ASTRONOVA-SVM-v1.0-TASK_A-h1h` | `TRAINED_BUT_NOT_VALIDATED` | Enabled |
| 3 | Classical ML | **Random Forest** | `ASTRONOVA-RF-v1.0-TASK_A-h1h` | `CONDITIONALLY_VALIDATED` | Enabled |
| 4 | Classical ML | **XGBoost** | `ASTRONOVA-XGB-v1.0-TASK_A-h1h` | `TRAINED_BUT_NOT_VALIDATED` | Enabled |
| 5 | Classical ML | **LightGBM** | `ASTRONOVA-LGB-v1.0-TASK_A-h1h` | `TRAINED_BUT_NOT_VALIDATED` | Enabled |
| 6 | Deep Learning | **BiLSTM** (`SolarBiLSTMNet`) | `ASTRONOVA-BILSTM-v1.0-TASK_A-h1h` | `CONDITIONALLY_VALIDATED` | Enabled |
| 7 | Deep Learning | **GRU** (`SolarGRUNet`) | `ASTRONOVA-GRU-v1.0-TASK_A-h1h` | `CONDITIONALLY_VALIDATED` | Enabled |
| 8 | Deep Learning | **TCN** (`SolarTCN`) | `ASTRONOVA-TCN-v1.0-TASK_A-h1h` | `CONDITIONALLY_VALIDATED` | Enabled |
| 9 | Deep Learning | **Baseline Transformer** | `ASTRONOVA-BASE-TRANS-v1.0-TASK_A-h1h` | `CONDITIONALLY_VALIDATED` | Enabled |
| 10 | Deep Learning | **Optimized Transformer** | `ASTRONOVA-OPT-TRANS-v1.0-TASK_A-h1h` | `CONDITIONALLY_VALIDATED` | Enabled |
| 11 | Deep Learning | **Multi-Horizon Net** | `ASTRONOVA-MULTIHORIZON-v1.0-TASK_C-all6` | `CONDITIONALLY_VALIDATED` | Enabled |
| 12 | Multimodal AI | **Early Fusion GRU** | `ASTRONOVA-EARLY-FUSION-v1.0` | `CONDITIONALLY_VALIDATED` | Enabled |
| 13 | Multimodal AI | **Intermediate Fusion GRU** | `ASTRONOVA-INTERMEDIATE-FUSION-v1.0` | `CONDITIONALLY_VALIDATED` | Enabled |
| 14 | Multimodal AI | **Attention Fusion Network** | `ASTRONOVA-ATTENTION-FUSION-v1.0` | **`FAILED_AUDIT — RETRAINING_REQUIRED`** | **Blocked (HTTP 403)** |
| 15 | Multimodal AI | **Multimodal Transformer** | `ASTRONOVA-MULTIMODAL-TRANSFORMER-v1.0` | `CONDITIONALLY_VALIDATED` | Enabled |

> For full architectural breakdowns, hyperparameters, confusion matrices, training methodology, advantages, and limitations of every single model, see **[`docs/AI_MODELS.md`](docs/AI_MODELS.md)**.

<details>
<summary><strong>Category A — Classical Machine Learning (Models 1–5)</strong></summary>

Trained on **65 causal GOES XRS + NOAA event-history features** (`Dataset_A_GOES_NOAA_Oct2024`, `TASK_A h1h`).

1. **Logistic Regression (`C=0.1, class_weight="balanced", max_iter=1000`)** — Linear maximum-likelihood classifier estimating flare probabilities via the sigmoid function. Statistically tied for top `h1h` discrimination (`ROC-AUC = 0.7785`, `PR-AUC = 0.3804`) with very high recall (`0.9868`), driven primarily by `ev_m_plus_count_past_24h` and `goes_log10_xrsa`.
2. **Calibrated Linear SVM (`C=0.1, class_weight="balanced", max_iter=2000`)** — Maximum-margin linear hyperplane with probability calibration. Strong probability ranking (`ROC-AUC = 0.7770`, `PR-AUC = 0.3762`), but validation-regime shift pushed the selected threshold to `0.275`, collapsing test recall to `0.0015` (`TSS = 0.0006`).
3. **Random Forest (`n_estimators=200, max_depth=16, min_samples_leaf=5, class_weight="balanced_subsample"`)** — Bagged ensemble of decorrelated trees. Best raw probability calibration among all 15 models (`ECE = 0.0295`, `Brier = 0.1193`), with lower discrimination (`ROC-AUC = 0.6893`) due in part to splitting on calendar-proxy features (`time_doy_*`).
4. **XGBoost (`n_estimators=250, max_depth=6, lr=0.03, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=8.287, eval_metric="aucpr"`)** — Regularized sequential gradient-boosted trees. Experienced temporal drift on the 93-day Solar Max split (`ROC-AUC = 0.6278`, `TSS = 0.2048`).
5. **LightGBM (`n_estimators=200, max_depth=5, num_leaves=31, lr=0.05, class_weight="balanced"`)** — Histogram-based, leaf-wise gradient boosting. Fast inference and compact checkpoint (`604 KB`), but weakest tree discrimination (`ROC-AUC = 0.6160`) due to overfitting monotonic `time_doy_*` proxies.

</details>

<details>
<summary><strong>Category B — Deep Learning Time-Series Models (Models 6–11)</strong></summary>

Trained on **NVIDIA Tesla T4 GPUs** using PyTorch `2.11.0+cu130` with CUDA AMP and focal loss (`alpha=0.75, gamma=2.0`) over strictly causal temporal sequences (`input_dim=65`).

6. **BiLSTM (`SolarBiLSTMNet`, `174,977` params)** — 2-layer bidirectional LSTM (`hidden_dim=64`, bidirectional → 128), **mean pooling** over sequence, `LayerNorm → Dropout(0.2) → Linear(128→64) → GELU → Linear(64→1)`. (`h1h ROC-AUC = 0.7599`, `PR-AUC = 0.3709`, `TSS = 0.2703`.)
7. **GRU (`SolarGRUNet`, `133,377` params)** — 2-layer **bidirectional** GRU (`hidden_dim=64`), mean pooling, same LayerNorm/MLP head. Fewer gating parameters than BiLSTM. (`h1h ROC-AUC = 0.7328`, `PR-AUC = 0.3047`, `TSS = 0.2540`.)
8. **TCN (`SolarTCN`, `78,721` params)** — 3 strictly causal `_CausalResidualBlock` layers `(64, 64, 64)` with `kernel_size=3`, exponential dilations `(1, 2, 4)`, left-only padding `(k-1)*d`, reading final timestep `h[:, :, -1]`. Compact & strong `TSS = 0.2723` (`ROC-AUC = 0.7518`).
9. **Baseline Transformer (`BaselineTemporalTransformer`, `71,233` params)** — `Linear(65→64)` + **fixed sinusoidal** positional encoding + 2-layer **Post-LN** `TransformerEncoder` (`nhead=4, d_ff=128, dropout=0.1`) + mean pooling + single linear head. (`h1h ROC-AUC = 0.7146`, `ECE = 0.3022`.)
10. **Optimized Transformer (`OptimizedTemporalTransformer`, `260,450` params)** — Verified architectural upgrades over Baseline: `Linear(65→96) + LayerNorm` + **learnable positional embeddings** (`max_len=256`) + 3-layer **Pre-LN** (`norm_first=True`) `TransformerEncoder` (`d_model=96, nhead=4, d_ff=192, dropout=0.15, activation="gelu"`, final `LayerNorm`) + **learnable attention pooling** + 2-layer MLP head (`96→48→GELU→Dropout→1`). Gains **`+0.0424` ROC-AUC** and **`-0.0842` ECE** over Baseline (`ROC-AUC = 0.7570`).
11. **Multi-Horizon Temporal Forecasting Network (`MultiHorizonTemporalNet`, `62,918` params)** — 2-layer **unidirectional (causal)** GRU (`hidden_dim=64`), reading final state `out[:, -1, :]` → `LayerNorm(64)` → **6 dedicated per-horizon MLP heads** (`h15m, h30m, h1h, h6h, h12h, h24h`). Highest `h1h` ranking score across all 15 models (`ROC-AUC = 0.7799`, `PR-AUC = 0.3847`, `TSS = 0.2962`). *(CPU warm latency: `11.16 ms`.)*

</details>

<details>
<summary><strong>Category C — Multimodal AI & Sensor Fusion (Models 12–15)</strong></summary>

Trained on **authentic contemporaneous Oct–Dec 2024 observations** (`GOES XRS` 61 features + `Aditya-L1 SoLEXS` 7 features + `Aditya-L1 HEL1OS` 8 features), strictly synchronized with `pd.merge_asof(direction="backward")` and explicit binary availability masks `[B, T]`.

12. **Early Fusion GRU (`EarlyFusionNetwork`, `486,646 B`)** — Concatenates masked raw features and binary availability flags per timestep → `Linear + LayerNorm + GELU` → 2-layer `GRU(96)` → 6-horizon head. Strongest multimodal `h1h ROC-AUC = 0.7790` and `h24h ROC-AUC = 0.8739`.
13. **Intermediate Fusion GRU (`IntermediateFusionNetwork`, `465,909 B`)** — Independent per-instrument `Linear + LayerNorm + GELU → GRU(64)` encoders → masked temporal mean pooling → zeroing unavailable modalities → MLP fusion (`3*64 → 128 → 64`) → 6-horizon head. (`h1h ROC-AUC = 0.7513`, `h24h TSS = 0.5928`.)
14. **Attention Fusion Network (`AttentionFusionNetwork`, `409,909 B`) — `FAILED_AUDIT — RETRAINING_REQUIRED`** — Per-instrument `GRU(64)` encoders + `nn.MultiheadAttention` + gated attention weights. During training, samples where all 3 modalities were simultaneously masked produced `NaN` validation loss in `MultiheadAttention(key_padding_mask=all True)`, leaving `best_epoch = 0` (`h1h TSS = 0.0000, HSS = 0.0000`). **Safeguard implemented** in `training/multimodal/models/fusion_models.py` (unmasks slot 0 temporarily and zeroes output; verified NaN-free in unit tests), **but the v1 checkpoint remains strictly disabled (`HTTP 403`) pending Kaggle GPU retraining and independent scientific audit.**
15. **Multimodal Transformer (`MultimodalTransformerNetwork`, `308,661 B`)** — Per-instrument projections + learnable modality embeddings + `[CLS]` token → 2-layer Pre-LN `TransformerEncoder` (`d_model=64, nhead=4, d_ff=128, dropout=0.15, gelu`) with `src_key_padding_mask` → 6-horizon head. **Best `h1h` `TSS = 0.3938`, `HSS = 0.2079`, and `F1 = 0.3850` across all 15 models**, and the **only model to beat Persistence on `HSS` (`0.2079` vs `0.2046`)**. *(CPU warm latency: `7.57 ms`.)*

</details>

---

## 5. Mathematical Foundations

Every equation below connects directly to ASTRONOVA's training losses, attention layers, calibration modules, and space-weather verification scripts.

### Logistic Function & Probability Estimation
$$P(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad z = w^\top x + b$$
Used in **Logistic Regression** to map 65 standardized causal features $x$ to flare probability $P \in (0,1)$, and inside every PyTorch binary/multi-horizon classification head to convert raw logits $z$ to probabilities.

### Binary Cross-Entropy & Focal Loss
$$\mathcal{L}_{\text{BCE}}(y, p) = -\left[y \log(p) + (1 - y)\log(1 - p)\right]$$
$$\mathcal{L}_{\text{Focal}}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
Standard BCE penalizes confident misclassifications, while **Focal Loss** ($\alpha = 0.75, \gamma = 2.0$ in ASTRONOVA's deep learning and multimodal trainers) down-weights abundant quiet-Sun negatives so gradients concentrate on hard, rare M/X flare precursors.

### Scaled Dot-Product Self-Attention
$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V$$
Where $Q, K, V$ are Query, Key, and Value projections, $d_k$ prevents vanishing softmax gradients for large head dimensions, and $M$ applies $-\infty$ masking to unavailable instrument tokens via `src_key_padding_mask` inside **Multimodal Transformer** and **Attention Fusion Network**.

### Space Weather Verification Metrics
From confusion-matrix counts $TP, FP, FN, TN$:

$$\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall (POD)} = \frac{TP}{TP + FN}, \qquad \text{Specificity} = \frac{TN}{TN + FP}$$

$$F_1 = 2 \cdot \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

$$\text{TSS} = \text{Recall} + \text{Specificity} - 1 = \frac{TP}{TP + FN} - \frac{FP}{FP + TN} \in [-1, +1]$$

$$\text{HSS} = \frac{2(TP \cdot TN - FN \cdot FP)}{(TP + FN)(FN + TN) + (TP + FP)(FP + TN)} \in (-\infty, +1]$$

- **TSS (True Skill Statistic)** is **invariant to class prevalence**, making it essential when comparing solar flare forecasts across solar maximum vs. solar minimum.
- **HSS (Heidke Skill Score)** measures fractional improvement over random chance ($0$ = random, $1$ = perfect), heavily penalizing false alarms.

### Probabilistic Calibration: Brier Score, ECE & Temperature Scaling
$$\text{Brier} = \frac{1}{N} \sum_{i=1}^{N} (p_i - y_i)^2, \qquad \text{ECE} = \sum_{b=1}^{B} \frac{|B_b|}{N} \left|\text{acc}(B_b) - \text{conf}(B_b)\right|$$

$$p_{\text{cal}} = \sigma\!\left(\frac{z}{T}\right)$$

Where temperature $T > 0$ is fitted **strictly on the validation split** (`scripts/fit_phase8_calibrators.py`) to correct focal-loss overconfidence without touching the test split.

---

## 6. Scientific Results & Model Comparison

### Reference Benchmark — `TASK_A h1h` (M/X Flare Within Next 1 Hour, Oct–Dec 2024 Test Split)

All models were evaluated on the chronological **Dec 14, 2024 – Jan 01, 2025 test split** (`14.69%` positive class rate, `n = 8,795` aligned rows for ML/DL, `n = 8,799` for Multimodal; zero data leakage verified).

| Model / Baseline | Family | Thr | ROC-AUC | PR-AUC | TSS | HSS | Brier (Raw) | ECE (Raw) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Persistence (`xrsb >= M1`) | Baseline | 0.500 | 0.5771 | 0.2089 | 0.1543 | 0.2046 | 0.1503 | 0.1503 | Reference |
| **Logistic Regression** | Classical ML | 0.200 | 0.7785 | 0.3804 | 0.1772 | 0.0602 | 0.1729 | 0.2474 | `CONDITIONALLY_VALIDATED` |
| Calibrated Linear SVM | Classical ML | 0.275 | 0.7770 | 0.3762 | 0.0006 | 0.0010 | 0.1280 | 0.0957 | `TRAINED_BUT_NOT_VALIDATED` |
| Random Forest | Classical ML | 0.175 | 0.6893 | 0.2591 | 0.2714 | 0.1507 | **0.1193** | **0.0295** | `CONDITIONALLY_VALIDATED` |
| XGBoost | Classical ML | 0.050 | 0.6278 | 0.1926 | 0.2048 | 0.0829 | 0.1381 | 0.0850 | `TRAINED_BUT_NOT_VALIDATED` |
| LightGBM | Classical ML | 0.100 | 0.6160 | 0.1818 | 0.1927 | 0.0935 | 0.1519 | 0.1071 | `TRAINED_BUT_NOT_VALIDATED` |
| BiLSTM (`05a`) | Deep Learning | 0.325 | 0.7599 | 0.3709 | 0.2703 | 0.1094 | 0.1679 | 0.2324 | `CONDITIONALLY_VALIDATED` |
| GRU (`05b`) | Deep Learning | 0.325 | 0.7328 | 0.3047 | 0.2540 | 0.1036 | 0.1793 | 0.2453 | `CONDITIONALLY_VALIDATED` |
| TCN (`05c`) | Deep Learning | 0.325 | 0.7518 | 0.3423 | 0.2723 | 0.1100 | 0.1613 | 0.2178 | `CONDITIONALLY_VALIDATED` |
| Baseline Transformer (`05d`) | Deep Learning | 0.400 | 0.7146 | 0.2929 | 0.2340 | 0.0934 | 0.2111 | 0.3022 | `CONDITIONALLY_VALIDATED` |
| Optimized Transformer (`05e`) | Deep Learning | 0.275 | 0.7570 | 0.3547 | 0.2508 | 0.0973 | 0.1599 | 0.2180 | `CONDITIONALLY_VALIDATED` |
| **Multi-Horizon Net (`h1h`)** | Deep Learning | 0.300 | **0.7799** | **0.3847** | 0.2962 | 0.1213 | 0.1573 | 0.2166 | `CONDITIONALLY_VALIDATED` |
| Early Fusion GRU | Multimodal | 0.300 | 0.7790 | 0.3635 | 0.2187 | 0.0786 | 0.1659 | 0.2317 | `CONDITIONALLY_VALIDATED` |
| Intermediate Fusion GRU | Multimodal | 0.275 | 0.7513 | 0.2924 | 0.1837 | 0.0625 | 0.1765 | 0.2476 | `CONDITIONALLY_VALIDATED` |
| Attention Fusion *(v1)* | Multimodal | 0.325 | 0.5933 | 0.1707 | 0.0000 | 0.0000 | 0.2247 | 0.3155 | **`FAILED_AUDIT`** |
| **Multimodal Transformer** | Multimodal | 0.425 | 0.7527 | 0.2947 | **0.3938** | **0.2079** | 0.1796 | 0.2535 | `CONDITIONALLY_VALIDATED` |

### Key Scientific Takeaways

- **Statistically Tied Top Ranking Tier:** `Multi-Horizon Net` (`0.7799`), `Early Fusion GRU` (`0.7790`), `Logistic Regression` (`0.7785`), and `Linear SVM` (`0.7770`) have overlapping 95% bootstrap confidence intervals on `ROC-AUC`.
- **Best Operational Skill Balance:** `Multimodal Transformer` achieves **`TSS = 0.3938`**, **`HSS = 0.2079`**, and **`F1 = 0.3850`**, making it the **only model to beat Persistence (`HSS = 0.2046`)** at its validation-selected threshold.
- **Validation-Only Post-Hoc Calibration Works:** Fitting temperature $T$ strictly on validation reduced `Multi-Horizon Net h1h` ECE from **`0.2166 → 0.0661`**, `TCN` from **`0.2178 → 0.0788`**, `Optimized Transformer` from **`0.2180 → 0.0879`**, and `Early Fusion GRU` from **`0.2317 → 0.0928`**.
- **Modality Ablation (`Multimodal Transformer`, `h1h`):** Dropping **GOES XRS** collapses `ROC-AUC` by **`-0.2020`** (`0.7527 → 0.5507`); dropping **SoLEXS** reduces `TSS` by **`-0.0598`**; dropping **HEL1OS** reduces `TSS` by **`-0.0408`** — confirming genuine multi-instrument synergy.

> Full per-horizon tables (`h15m`–`h24h`), confusion matrices, bootstrap CIs, and explanations of why accuracy alone is misleading are documented in **[`docs/SCIENTIFIC_VALIDATION.md`](docs/SCIENTIFIC_VALIDATION.md)**.

---

## 7. Forecasting Methodology, Temporal Learning & Sensor Fusion

<div align="center">
  <img src="docs/assets/astronova-data-flow.svg" alt="ASTRONOVA Multimodal Sensor Fusion Data Flow" width="100%"/>
</div>

### Strict Temporal Integrity

1. **Backward-Only Alignment:** All instruments are aligned onto the 1-minute GOES UTC grid via `pd.merge_asof(..., direction="backward")` (`1.0 min` tolerance for GOES, `2.0 min` for Aditya-L1 SoLEXS/HEL1OS).
2. **Explicit Missingness Masks:** Binary masks (`mask_goes`, `mask_solexs`, `mask_helios`) inform every fusion architecture which instruments are genuinely observed at each timestep.
3. **Chronological Split with 6-Hour Embargo Gap:**
   - **Train (70%):** `2024-10-01` → `2024-12-05`
   - **Embargo Gap:** `360 minutes` (prevents autocorrelation bleed across boundaries)
   - **Validation (10%):** `2024-12-05` → `2024-12-14`
   - **Embargo Gap:** `360 minutes`
   - **Test (20%):** `2024-12-14` → `2025-01-01`
4. **Right-Censored Labels:** Forecast targets cover strictly future windows $(t, t + H]$ using NOAA flare `onset_time`. Any row where $t + H > t_{\max}$ is marked `NaN`, never negative.
5. **No Cross-Era Fusion:** Historical SDO imagery (`2012–2017`) is **explicitly masked (`0.0%`)** and never fused with Oct–Dec 2024 Aditya-L1 / GOES observations.

---

## 8. Authentic Data Sources & Processing Pipeline

| Source | Era | Raw Volume | 1-Min Coverage | Role |
|---|---|---:|---:|---|
| **NOAA GOES XRS** | `2024-10-01` – `2025-01-01` | `133,920` rows | `99.21%` | Soft/hard X-ray flux (`xrsa`, `xrsb`) & 61 causal features |
| **ISRO Aditya-L1 SoLEXS** | `2024-10-01` – `2025-01-01` | `6,365,845` rows (`2.56 GB`) | `79.36%` | Soft X-ray (1–15 keV) aggregates (7 features) |
| **ISRO Aditya-L1 HEL1OS** | `2024-10-01` – `2024-12-31` | `152,777,503` rows (`1.88 GB`) | `86.43%` | Hard X-ray (10–150 keV) count rate, SNR, high-energy frac (8 features) |
| **NOAA / DONKI Flares** | `2024-10-01` – `2025-01-01` | `307` events (`14 X, 276 M, 17 C`) | `100%` | Ground-truth labels (`h15m`–`h24h`) |
| **NASA DONKI CME / GST / SEP** | `2024–2025` | `474` CME / `26` GST / `30` SEP | Event-based | Earth impact & satellite radiation-risk validation context |

> Full dataset classification (Category A `AUTHENTIC_VERIFIED`, Category B `AUTHENTIC_UNVERIFIED`, Category C `SYNTHETIC_OR_INVALID` blocked) is in **[`docs/DATASETS.md`](docs/DATASETS.md)**.

---

## 9. Model Training, Unified Registry & Inference Architecture

- **Reproducible Training Pipeline:** See **[`docs/TRAINING_PIPELINE.md`](docs/TRAINING_PIPELINE.md)** and **[`docs/KAGGLE_TRAINING_GUIDE.md`](docs/KAGGLE_TRAINING_GUIDE.md)** for local CPU ML training and Kaggle Tesla T4 GPU training (`CUDA AMP`, early stopping, LR scheduling).
- **Unified Model Registry (`model_registry/unified_registry.json`):** Stores metadata, hyperparameter specs, calibration paths, lifecycle status, and **SHA-256 checksums** for every checkpoint.
- **Verified Inference Layer (`backend/inference/`):** Computes SHA-256 before loading any `.pt` or `.joblib` artifact (`HTTP 403` on tamper), refuses blocked/failed models (`HTTP 403`), enforces Pydantic schemas (`HTTP 422`), and blocks all-missing multimodal inputs.

```mermaid
flowchart LR
    REQ["Client / UI\nPOST /api/v1/unified/predict/*"] --> GW["API Gateway (:8000)\nCORS + Schema Validation"]
    GW --> FC["Forecasting Service (:8004)\nUnified Router"]
    FC --> REG["Unified Registry\nLookup by model_id"]
    REG -->|"enabled == false"| BLK["HTTP 403\nModelUnavailableError"]
    REG -->|"enabled == true"| SHA["SHA-256 Check\nBefore Load"]
    SHA -->|"mismatch"| TAM["HTTP 403\nChecksumMismatchError"]
    SHA -->|"verified"| INF["Run Inference\n(CPU PyTorch / sklearn)"]
    INF --> CAL["Validation-Only\nTemp. Calibration"]
    CAL --> RESP["JSON Response\nProb + Latency + Status"]
```

---

## 10. Explainable AI, Impact Assessment & AI Copilot

- **Explainable AI (`:8005`):** Computes feature importances, SHAP explanations, Integrated Gradients, and exposes learned modality attribution weights for attention-based fusion models.
- **Earth Impact Assessment (`:8006`):** Maps predicted flare classes and DONKI CME/GST context into regional geomagnetic & ionospheric impact estimates.
- **Satellite Risk Assessment (`:8007`):** Evaluates operational risk indicators informed by solar X-ray flux and SEP radiation-storm catalogs.
- **RAG (`:8008`) & AI Copilot (`:8009`):** Retrieval-augmented Q&A layer providing space-weather explanations grounded in project documentation and telemetry context.
- **Notifications (`:8010`):** Multi-channel alert routing endpoint for elevated flare risk thresholds.

---

## 11. System Architecture & Microservices

<div align="center">
  <img src="docs/assets/astronova-system-architecture.svg" alt="ASTRONOVA System Architecture Diagram" width="100%"/>
</div>

### Native Mermaid Architecture Diagram

```mermaid
flowchart TB
    subgraph DATA["Authentic Space Weather Sources"]
        GOES["NOAA GOES XRS\n1-min Flux"]
        SOL["Aditya-L1 SoLEXS\nSoft X-Ray"]
        HEL["Aditya-L1 HEL1OS\nHard X-Ray"]
        NOAA["NOAA Flare Catalog\n307 Events"]
    end

    subgraph PIPE["Data Pipeline Services"]
        ING["Ingestion (:8001)"]
        PROC["Processing (:8002)"]
        FEAT["Features (:8003)"]
    end

    subgraph AI["AI & Verification Core"]
        FORE["Forecasting (:8004)\n15 Public Models / Unified API"]
        XAI["Explainable AI (:8005)"]
    end

    subgraph INTEL["Intelligence Services"]
        EI["Earth Impact (:8006)"]
        SR["Satellite Risk (:8007)"]
        RAG["RAG (:8008)"]
        COP["AI Copilot (:8009)"]
        NOT["Notifications (:8010)"]
    end

    GW["API Gateway (:8000)"]
    UI["Next.js 16 Dashboard (:3000)"]

    GOES & SOL & HEL & NOAA --> ING --> PROC --> FEAT --> FORE
    FORE --> XAI & EI & SR & NOT
    UI <--> GW
    GW <--> FORE & XAI & EI & SR & COP
    COP <--> RAG
```

### Verified Microservice Ports (`scripts/run_multiservice_uvicorn.py`)

| Port | Service | Module Path | Responsibility |
|---:|---|---|---|
| `8000` | **API Gateway** | `services.gateway.main:app` | Hardened CORS, routing, unified inference proxy |
| `8001` | **Data Ingestion** | `services.ingestion.main:app` | Telemetry ingestion & validation |
| `8002` | **Data Processing** | `services.processing.main:app` | Cleaning, UTC aggregation, backward-only sync |
| `8003` | **Feature Engineering** | `services.features.main:app` | 65 causal physics/X-ray/event features |
| `8004` | **Forecasting** | `services.forecasting.main:app` | Unified registry, calibrated inference & predictions |
| `8005` | **Explainable AI** | `services.xai.main:app` | SHAP, Integrated Gradients, attribution reports |
| `8006` | **Earth Impact** | `services.earth_impact.main:app` | Geomagnetic & regional impact scoring |
| `8007` | **Satellite Risk** | `services.satellite_risk.main:app` | Orbital & radiation risk assessment |
| `8008` | **RAG** | `services.rag.main:app` | Retrieval-augmented knowledge service |
| `8009` | **AI Copilot** | `services.copilot.main:app` | Conversational space-weather assistant |
| `8010` | **Notifications** | `services.notifications.main:app` | Alert delivery service |
| `3000` | **Frontend** | `frontend/` (Next.js 16) | Interactive space-weather & model explorer UI |

> Detailed diagrams for ingestion, processing, training, fusion, XAI, Earth impact, and satellite risk are in **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)**.

---

## 12. API Reference Summary

Mounted on **Forecasting (`:8004`)** and proxied through **API Gateway (`:8000`)**:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/v1/unified/registry` | List registered models (optional `?family=` filter) |
| `GET` | `/api/v1/unified/health` | Registry integrity, verified checkpoint count & blocked IDs |
| `GET` | `/api/v1/unified/calibration` | Validation-only temperature-scaling report |
| `GET` | `/api/v1/unified/dataset-status` | Coverage & provenance of authentic Oct–Dec 2024 sources |
| `POST` | `/api/v1/unified/predict/ml` | Tabular Classical ML inference (`MLUnifiedRequest`) |
| `POST` | `/api/v1/unified/predict/dl` | Temporal Deep Learning inference (`DLUnifiedRequest`) |
| `POST` | `/api/v1/unified/predict/multimodal` | Masked multimodal sensor-fusion inference (`MultimodalUnifiedRequest`) |

> Complete request/response schemas and HTTP error codes (`403`, `422`) are documented in **[`docs/API_REFERENCE.md`](docs/API_REFERENCE.md)**.

---

## 13. Technology Stack

<div align="center">
  <img src="docs/assets/astronova-tech-stack.svg" alt="ASTRONOVA Verified Technology Stack" width="100%"/>
</div>

Only technologies verified in `frontend/package.json`, `pyproject.toml`, and active source code are listed:

- **Frontend:** Next.js `16.2.9`, React `19.2.4`, TypeScript `5`, Tailwind CSS `4`, Recharts `3.8.1`, Lucide React.
- **Backend & APIs:** Python `3.12+`, FastAPI, Pydantic v2, Uvicorn (single-process ASGI supervisor), SQLAlchemy 2.x.
- **ML / DL & Scientific:** PyTorch `2.x` (`2.11.0+cu130` on Kaggle T4), Scikit-learn, XGBoost, LightGBM, NumPy, Pandas, SciPy, Astropy.
- **Compute & QA:** Kaggle Tesla T4 GPU (`CUDA AMP`), `pytest`, SHA-256 checksums, `ruff`, `mypy`, Git & GitHub.

---

## 14. Repository Structure

```text
ASTRONOVA/
├── backend/inference/         # Unified SHA-256-verified inference loader, router & schemas
├── checkpoints/               # Local model checkpoints (gitignored; preserved locally)
├── data_registry/             # Three-tier dataset catalog & manifest
├── docs/                      # Technical documentation & animated SVG assets
│   ├── assets/                # GitHub-compatible animated SVGs
│   ├── AI_MODELS.md           # Full 15-model technical guide
│   ├── API_REFERENCE.md       # Verified REST API schemas & examples
│   ├── ARCHITECTURE.md        # System & microservice Mermaid diagrams
│   ├── DATASETS.md            # Authentic data provenance & sync methodology
│   ├── KAGGLE_TRAINING_GUIDE.md
│   ├── KNOWN_LIMITATIONS.md   # Honest limitations & blocked components
│   ├── SECURITY.md            # Security controls, CORS & SHA-256 integrity
│   ├── SCIENTIFIC_VALIDATION.md
│   ├── TRAINING_PIPELINE.md
│   └── DOCUMENTATION_RELEASE_REPORT.md
├── frontend/                  # Next.js 16 + React 19 + TypeScript 5 dashboard
├── model_registry/            # Unified registry JSON & validation-only calibrators
├── reports/                   # Scientific audit JSON/MD reports & diagnostic plots
├── scripts/                   # ASGI supervisor, preprocessing, calibration & audit scripts
├── services/                  # 11 FastAPI microservices (ports 8000–8010)
├── shared/astronova_core/     # Shared config, schemas, logging, security & physics utils
├── tests/                     # Automated pytest suites
├── training/                  # Causal preprocessing, ML, DL & multimodal training packages
├── start_astronova.ps1        # Starts 11-service backend supervisor + Next.js frontend
├── status_astronova.ps1       # Health status check
└── stop_astronova.ps1         # Graceful shutdown
```

---

## 15. Installation, Configuration & Execution

### Prerequisites

- **Python 3.12+** with virtual environment (`venv`)
- **Node.js 20+** and `npm` (for Next.js frontend)
- **Git**

### 1. Clone & Configure

```bash
git clone https://github.com/sachinyaduvanshi553-debug/ASTRONOVA.git
cd ASTRONOVA

cp .env.example .env
# Edit .env locally — NEVER commit real secrets or API keys
```

### 2. Python Environment

```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Install dependencies (see requirements.lock / pyproject.toml)
pip install -r requirements.lock
```

### 3. Frontend Setup

```bash
cd frontend
npm install
```

### 4. Start the Complete Local System (Windows PowerShell)

```powershell
# Starts all 11 FastAPI microservices (:8000–:8010) + Next.js frontend (:3000)
.\start_astronova.ps1

# Check health of all services
.\status_astronova.ps1

# Stop all services gracefully
.\stop_astronova.ps1
```

### 5. Local Endpoints

| Interface | URL |
|---|---|
| Dashboard UI | `http://localhost:3000` |
| API Gateway | `http://localhost:8000` |
| Swagger Docs | `http://localhost:8000/docs` |
| Unified Registry | `http://localhost:8000/api/v1/unified/registry` |
| Unified Health | `http://localhost:8000/api/v1/unified/health` |

### 6. Kaggle GPU Training

For reproducing deep learning and multimodal training on free **NVIDIA Tesla T4 GPUs**, follow **[`docs/KAGGLE_TRAINING_GUIDE.md`](docs/KAGGLE_TRAINING_GUIDE.md)** and **[`docs/TRAINING_PIPELINE.md`](docs/TRAINING_PIPELINE.md)**.

---

## 16. Testing, Security & Data Integrity

### Running Automated Tests

```bash
pytest tests/test_phase7_multimodal.py tests/test_phase8_integration.py -v
```

Latest recorded audit run: **12 passed, 0 failed** (`23.62s`), verifying unified registry integrity, SHA-256 tamper rejection, `HTTP 403` refusal of blocked models, NaN-free Attention Fusion safeguard, calibrated DL & masked multimodal inference, and live FastAPI `TestClient` routing.

### Security Highlights

- **Zero committed secrets:** `.env` files are gitignored; no live Kaggle tokens or JWT secrets in source code.
- **Hardened CORS:** `services/gateway/main.py` restricts origins to explicit local dev origins (`http://localhost:3000`, `http://127.0.0.1:3000`).
- **SHA-256 Verification:** Every checkpoint is cryptographically checked before deserialization.
- **Path Traversal Prevention:** Models are resolved solely by registry dictionary lookup.

> See **[`docs/SECURITY.md`](docs/SECURITY.md)** for full details and remaining production hardening recommendations.

---

## 17. Scientific Limitations, Known Issues & Future Scope

1. **Short Solar-Max Corpus:** Primary time-series benchmarks span ~93 days near Solar Cycle 25 maximum (`Oct–Dec 2024`). Multi-year expansion across solar minimum and declining phases is required before operational claims.
2. **Validation Regime Shift:** A calmer 9-day validation window (`Dec 5–14`, `8.31%` positive vs `14.69%` test) shifted validation-selected thresholds, lowering `SVM` recall and raising false alarm rates on high-recall models.
3. **Attention Fusion (`v1`) Disabled:** `ASTRONOVA-ATTENTION-FUSION-v1.0` remains **`FAILED_AUDIT — RETRAINING_REQUIRED` (`HTTP 403`)** until retrained with the implemented all-masked attention guard and independently audited.
4. **Calendar-Proxy Drift Features:** `time_doy_sin/cos` and `time_hour_sin/cos` degraded tree-model generalization and should be removed in future retraining iterations.
5. **Local Execution Only:** Services are verified locally via ASGI supervisor and `TestClient`; public cloud deployment is not claimed.

> Full list in **[`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md)**.

### Future Scope

- Multi-year **GOES-16/18** & **SWAN-SF (HMI SHARP)** cross-cycle evaluation with active-region-level splits.
- Retraining & re-auditing **Attention Fusion v2** with the all-masked safeguard on Kaggle GPU.
- Removing calendar-proxy features and deduplicating collinear X-ray pairs before retraining tree baselines.
- Adding authentication (`Depends(get_current_user)`), rate limiting, and `weights_only=True` tensor serialization for public deployment.

---

## 18. Contributors, Acknowledgements & License

- **Project Author & Maintainer:** [@sachinyaduvanshi553-debug](https://github.com/sachinyaduvanshi553-debug)
- **Data Acknowledgements:**
  - **NOAA National Centers for Environmental Information (NCEI)** — GOES XRS telemetry & Solar Flare Catalog.
  - **ISRO / ISSDC (PRADAN)** — Aditya-L1 **SoLEXS** and **HEL1OS** scientific observations.
  - **NASA DONKI** — CME, Geomagnetic Storm (GST), and Solar Energetic Particle (SEP) catalogs.
- **License:** MIT License is referenced in repository documentation. *(Note: No standalone `LICENSE` file is currently present in the repository root.)*

---

<div align="center">

**ASTRONOVA — Authentic Solar Observations • Causal AI • Verified Space Weather Intelligence**

*If this research project helps your work, consider starring the repository!*

</div>
