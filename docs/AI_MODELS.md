# ASTRONOVA — Public AI Model Ecosystem (15 Models)

> Complete technical reference for all **15 publicly documented ASTRONOVA models** across Classical Machine Learning, Deep Learning, and Multimodal Sensor Fusion. Every hyperparameter, architecture detail, SHA-256 prefix, and metric is verified directly from repository source code and `model_registry/unified_registry.json`.

**Scope Note:** Public documentation presents ASTRONOVA's 15-model published ecosystem independently of other historical research artifacts stored on disk.

---

## Category A — Classical Machine Learning (Models 1–5)

All 5 models were trained on **`Dataset_A_GOES_NOAA_Oct2024`** using **65 strictly causal GOES XRS + NOAA event-history features** (`phase3_causal_v1`), evaluated on `TASK_A h1h` (`n = 8,805` raw Phase 4 test rows; `n = 8,795` aligned audit rows, `14.69%` positive).

### 1. Logistic Regression (`ASTRONOVA-LOGREG-v1.0-TASK_A-h1h`)

- **Fundamentals:** Linear binary classifier mapping feature vector $x \in \mathbb{R}^{65}$ through the logistic sigmoid:
  $$P(y=1 \mid x) = \frac{1}{1 + e^{-(w^\top x + b)}}$$
  Parameters $(w, b)$ minimize L2-regularized binary cross-entropy with balanced class weights.
- **Hyperparameters:** `C=0.1`, `class_weight="balanced"`, `max_iter=1000`, `random_state=42`.
- **Top Features (by coefficient magnitude):** `ev_m_plus_count_past_24h` (`1.1279`), `goes_log10_xrsa` (`0.4909`), `goes_log_xrsa` (`0.4909`), `ev_count_past_24h` (`0.4847`), `goes_bg_xrsb` (`0.4081`).
- **Checkpoint:** `checkpoints/ml/logistic_regression/TASK_A_h1h/model.joblib` (`5.4 KB`, SHA-256 prefix `04f39e25bcab`).
- **Aligned `h1h` Audit Results (`thr = 0.200`):** `ROC-AUC = 0.7785`, `PR-AUC = 0.3804`, `TSS = 0.1772`, `HSS = 0.0602`, `Recall = 0.9868`, `Precision = 0.1734`, `Brier = 0.1729`, `ECE = 0.2474`.
- **Confusion Matrix (registry, `n=8,805`):** `[[1434, 6079], [17, 1275]]`.
- **Advantages:** Fast, interpretable, strong linear baseline, statistically tied for top `h1h` AUC.
- **Limitations:** High false alarm rate (`FAR = 0.8265`) and elevated ECE at validation-selected `thr = 0.200`.
- **Status:** `CONDITIONALLY_VALIDATED` — **Enabled**.

### 2. Calibrated Linear SVM (`ASTRONOVA-SVM-v1.0-TASK_A-h1h`)

- **Fundamentals:** Finds the maximum-margin linear hyperplane $w^\top x + b = 0$ separating flare and non-flare states, wrapped with probability calibration to map margins into probabilities.
- **Hyperparameters:** `C=0.1`, `class_weight="balanced"`, `max_iter=2000`, `dual="auto"`, `random_state=42`.
- **Checkpoint:** `checkpoints/ml/svm/TASK_A_h1h/model.joblib` (`7.6 KB`, SHA-256 prefix `0e4551a9743e`).
- **Aligned `h1h` Audit Results (`thr = 0.275`):** `ROC-AUC = 0.7770`, `PR-AUC = 0.3762`, `TSS = 0.0006`, `HSS = 0.0010`, `Recall = 0.0015`, `Precision = 0.2857`, `Brier = 0.1280`, `ECE = 0.0957`.
- **Confusion Matrix (registry, `n=8,805`):** `[[7508, 5], [1290, 2]]`.
- **Advantages:** Strong ranking skill (`ROC-AUC = 0.7770`) and compact linear footprint.
- **Limitations:** Validation-regime shift caused `find_best_tss_threshold` to select `thr = 0.275`, collapsing operational recall to near zero (`0.0015`).
- **Status:** `TRAINED_BUT_NOT_VALIDATED` — **Enabled (threshold requires recalibration)**.

### 3. Random Forest (`ASTRONOVA-RF-v1.0-TASK_A-h1h`)

- **Fundamentals:** Bagged ensemble of `200` decision trees trained on bootstrap samples with random feature subsets per split; outputs the mean class probability across trees.
- **Hyperparameters:** `n_estimators=200`, `max_depth=16`, `min_samples_leaf=5`, `class_weight="balanced_subsample"`, `random_state=42`.
- **Top Features:** `ev_minutes_since_last_flare` (`0.0909`), `time_doy_sin` (`0.0707`), `time_doy_cos` (`0.0691`), `ev_m_plus_count_past_24h` (`0.0591`).
- **Checkpoint:** `checkpoints/ml/random_forest/TASK_A_h1h/model.joblib` (`19.9 MB`, SHA-256 prefix `532fd3b75f80`).
- **Aligned `h1h` Audit Results (`thr = 0.175`):** `ROC-AUC = 0.6893`, `PR-AUC = 0.2591`, `TSS = 0.2714`, `HSS = 0.1507`, **`Brier = 0.1193`**, **`ECE = 0.0295`**.
- **Confusion Matrix (registry, `n=8,805`):** `[[4552, 2961], [432, 860]]`.
- **Advantages:** **Best raw probability calibration** across all 15 models (`ECE = 0.0295`) and highest Classical ML `HSS` (`0.1507`).
- **Limitations:** Calendar-proxy features (`time_doy_sin/cos`) ranked in top 3, degrading cross-split discrimination; largest checkpoint size (`19.9 MB`).
- **Status:** `CONDITIONALLY_VALIDATED` — **Enabled**.

### 4. XGBoost (`ASTRONOVA-XGB-v1.0-TASK_A-h1h`)

- **Fundamentals:** Regularized sequential gradient boosting where each tree fits negative gradients (residuals) of the logistic loss under depth, subsampling, and column-sampling regularization.
- **Hyperparameters:** `n_estimators=250`, `max_depth=6`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=0.8`, `scale_pos_weight=8.287`, `eval_metric="aucpr"`.
- **Checkpoint:** `checkpoints/ml/xgboost/TASK_A_h1h/model.joblib` (`840 KB`, SHA-256 prefix `193e1232a4fb`).
- **Aligned `h1h` Audit Results (`thr = 0.050`):** `ROC-AUC = 0.6278`, `PR-AUC = 0.1926`, `TSS = 0.2048`, `HSS = 0.0829`, `Brier = 0.1381`, `ECE = 0.0850`.
- **Confusion Matrix (registry, `n=8,805`):** `[[2719, 4794], [209, 1083]]`.
- **Limitations:** Overfit monotonic calendar proxies (`time_doy_*`) on the 93-day Solar Max split.
- **Status:** `TRAINED_BUT_NOT_VALIDATED` — **Enabled**.

### 5. LightGBM (`ASTRONOVA-LGB-v1.0-TASK_A-h1h`)

- **Fundamentals:** Histogram-based gradient boosting using leaf-wise tree growth for fast training and low memory footprint.
- **Hyperparameters:** `n_estimators=200`, `max_depth=5`, `num_leaves=31`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `class_weight="balanced"`.
- **Checkpoint:** `checkpoints/ml/lightgbm/TASK_A_h1h/model.joblib` (`604 KB`, SHA-256 prefix `be3da8ec13a2`).
- **Aligned `h1h` Audit Results (`thr = 0.100`):** `ROC-AUC = 0.6160`, `PR-AUC = 0.1818`, `TSS = 0.1927`, `HSS = 0.0935`, `Brier = 0.1519`, `ECE = 0.1071`.
- **Confusion Matrix (registry, `n=8,805`):** `[[3797, 3716], [407, 885]]`.
- **Limitations:** Weakest tree-based discrimination on the Oct–Dec 2024 split due to `time_doy_*` drift.
- **Status:** `TRAINED_BUT_NOT_VALIDATED` — **Enabled**.

---

## Category B — Deep Learning Time-Series Models (Models 6–11)

Trained on **Kaggle NVIDIA Tesla T4 GPUs** (`PyTorch 2.11.0+cu130`, CUDA AMP enabled) with **Focal Loss** ($\alpha=0.75, \gamma=2.0$) over strictly causal sequences (`input_dim=65`, `n=8,795` aligned test samples).

### 6. BiLSTM (`SolarBiLSTMNet` — `ASTRONOVA-BILSTM-v1.0-TASK_A-h1h`)

- **Source:** `training/deep_learning/models/bilstm.py`
- **Architecture:** 2-layer bidirectional LSTM (`hidden_dim=64`, bidirectional → `128`, `dropout=0.2`) → **mean pooling** over sequence → `LayerNorm(128) → Dropout(0.2) → Linear(128→64) → GELU → Linear(64→1)`.
- **Parameters / Size:** `174,977` params / `705 KB` (SHA-256 prefix `beabd05dfdca`).
- **`h1h` Test Metrics (`thr = 0.325`):** `ROC-AUC = 0.7599`, `PR-AUC = 0.3709`, `TSS = 0.2703`, `HSS = 0.1094`, `F1 = 0.3239`, `Recall = 0.8994`, `Brier = 0.1679`, `ECE = 0.2324` (calibrated ECE: `0.1376`).
- **Confusion Matrix:** `[[2783, 4720], [130, 1162]]`.
- **Status:** `CONDITIONALLY_VALIDATED` — **Enabled**.

### 7. GRU (`SolarGRUNet` — `ASTRONOVA-GRU-v1.0-TASK_A-h1h`)

- **Source:** `training/deep_learning/models/gru.py`
- **Architecture:** 2-layer **bidirectional** GRU (`hidden_dim=64`, bidirectional → `128`, `dropout=0.2`) with update/reset gates → **mean pooling** → `LayerNorm(128) → Dropout(0.2) → Linear(128→64) → GELU → Linear(64→1)`.
- **Parameters / Size:** `133,377` params / `539 KB` (SHA-256 prefix `424a514d035f`).
- **`h1h` Test Metrics (`thr = 0.325`):** `ROC-AUC = 0.7328`, `PR-AUC = 0.3047`, `TSS = 0.2540`, `HSS = 0.1036`, `F1 = 0.3191`, `Recall = 0.8793`, `Brier = 0.1793`, `ECE = 0.2453` (calibrated ECE: `0.1849`).
- **Confusion Matrix:** `[[2812, 4691], [156, 1136]]`.
- **Status:** `CONDITIONALLY_VALIDATED` — **Enabled**.

### 8. Temporal Convolutional Network (`SolarTCN` — `ASTRONOVA-TCN-v1.0-TASK_A-h1h`)

- **Source:** `training/deep_learning/models/tcn.py`
- **Architecture:** 3 strictly causal `_CausalResidualBlock` layers `(64, 64, 64)` with `kernel_size=3`, exponential dilations `d = 1, 2, 4`, left-only padding `(kernel_size - 1) * dilation`, residual skip/1x1 downsample, `GELU`, `Dropout(0.2)`, final timestep readout `h[:, :, -1]` → `LayerNorm(64) → Linear(64→1)`.
- **Parameters / Size:** `78,721` params / `322 KB` (SHA-256 prefix `50e1f003a7fb`).
- **`h1h` Test Metrics (`thr = 0.325`):** `ROC-AUC = 0.7518`, `PR-AUC = 0.3423`, `TSS = 0.2723`, `HSS = 0.1100`, `F1 = 0.3245`, `Recall = 0.9033`, `Brier = 0.1613`, `ECE = 0.2178` (calibrated ECE: **`0.0788`**).
- **Confusion Matrix:** `[[2769, 4734], [125, 1167]]`.
- **Status:** `CONDITIONALLY_VALIDATED` — **Enabled**.

### 9. Baseline Transformer (`BaselineTemporalTransformer` — `ASTRONOVA-BASE-TRANS-v1.0-TASK_A-h1h`)

- **Source:** `training/deep_learning/models/baseline_transformer.py`
- **Architecture:** `Linear(65→64)` + **fixed sinusoidal** positional encoding (`_SinusoidalPE`) → 2-layer **Post-LN** `TransformerEncoder` (`d_model=64, nhead=4, d_ff=128, dropout=0.1`) → **mean pooling** → single `Linear(64→1)`.
- **Parameters / Size:** `71,233` params / `427 KB` (SHA-256 prefix `cd6dd20bcf26`).
- **`h1h` Test Metrics (`thr = 0.400`):** `ROC-AUC = 0.7146`, `PR-AUC = 0.2929`, `TSS = 0.2340`, `HSS = 0.0934`, `F1 = 0.3125`, `Recall = 0.8808`, `Brier = 0.2111`, `ECE = 0.3022`.
- **Confusion Matrix:** `[[2650, 4853], [154, 1138]]`.
- **Status:** `CONDITIONALLY_VALIDATED` — **Enabled (baseline benchmark)**.

### 10. Optimized Transformer (`OptimizedTemporalTransformer` — `ASTRONOVA-OPT-TRANS-v1.0-TASK_A-h1h`)

- **Source:** `training/deep_learning/models/optimized_transformer.py`
- **Verified Architectural Improvements Over Baseline (inspected directly in code):**
  1. Input projection adds `LayerNorm` (`Linear(65→96) + LayerNorm`) and increases `d_model` from `64` → `96`.
  2. **Learnable positional embeddings** (`nn.Parameter`, `max_len=256`) replacing fixed sinusoidal encoding.
  3. **Pre-LN (`norm_first=True`)** 3-layer encoder (vs. 2-layer Post-LN) with **GELU** activation and final encoder `LayerNorm`.
  4. **Learnable attention pooling** (`softmax(Linear(96→1))`) replacing uniform mean pooling.
  5. **2-layer MLP head** (`96 → 48 → GELU → Dropout(0.15) → 1`) replacing single linear layer.
- **Parameters / Size:** `260,450` params / `1.06 MB` (SHA-256 prefix `19f35178f3e2`).
- **`h1h` Test Metrics (`thr = 0.275`):** `ROC-AUC = 0.7570` (**`+0.0424`** over Baseline), `PR-AUC = 0.3547`, `TSS = 0.2508`, `HSS = 0.0973`, `F1 = 0.3169`, `Recall = 0.9211`, `Brier = 0.1599`, `ECE = 0.2180` (calibrated ECE: **`0.0879`**).
- **Confusion Matrix:** `[[2474, 5029], [102, 1190]]`.
- **Status:** `CONDITIONALLY_VALIDATED` — **Enabled**.

### 11. Multi-Horizon Temporal Forecasting Network (`MultiHorizonTemporalNet` — `ASTRONOVA-MULTIHORIZON-v1.0-TASK_C-all6`)

- **Source:** `training/deep_learning/models/multi_horizon_network.py`
- **Actual Implementation:** 2-layer **unidirectional (causal)** GRU (`hidden_dim=64`, `dropout=0.2`), extracting final timestep `out[:, -1, :]` → `LayerNorm(64)` → **6 dedicated per-horizon MLP heads** (`64 → 32 → GELU → Dropout(0.2) → 1`) for `h15m, h30m, h1h, h6h, h12h, h24h`. *(Note: Although the source file docstring briefly mentions "self-attention trunk", the implemented forward pass is purely a unidirectional GRU + LayerNorm + 6 MLP heads.)*
- **Parameters / Size:** `62,918` params / `263 KB` (SHA-256 prefix `c13ace650c31`).
- **Measured CPU Warm Inference Latency:** **`11.16 ms`**.
- **Per-Horizon Test Results:**

| Horizon | Thr | ROC-AUC | PR-AUC | TSS | HSS | F1 | Brier (Raw) | ECE (Raw → Cal) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `h15m` | 0.250 | 0.7593 | 0.1397 | 0.2598 | 0.0340 | 0.1108 | 0.1005 | `0.2463 → 0.0116` |
| `h30m` | 0.425 | 0.7714 | 0.2372 | 0.4088 | 0.2649 | 0.3462 | 0.1293 | `0.2455 → 0.0465` |
| **`h1h`** | 0.300 | **0.7799** | **0.3847** | 0.2962 | 0.1213 | 0.3327 | 0.1573 | **`0.2166 → 0.0661`** |
| `h6h` | 0.325 | 0.7980 | 0.8021 | 0.2128 | 0.2118 | 0.7047 | 0.1963 | `0.1024 → 0.1870` |
| `h12h` | 0.600 | 0.7668 | 0.8566 | 0.3392 | 0.2803 | 0.6085 | 0.2012 | `0.1171 → 0.1708` |
| `h24h` | 0.550 | 0.7468 | 0.9262 | 0.4169 | 0.2935 | 0.7690 | 0.1743 | `0.1823 → 0.1496` |

- **Status:** `CONDITIONALLY_VALIDATED` — **Enabled**.

---

## Category C — Multimodal AI & Sensor Fusion (Models 12–15)

All 4 architectures (`training/multimodal/models/fusion_models.py`) consume synchronized Oct–Dec 2024 observations (`GOES XRS` 61 features + `SoLEXS` 7 features + `HEL1OS` 8 features) with explicit binary availability masks `[B, T]`.

### 12. Early Fusion GRU (`EarlyFusionNetwork` — `ASTRONOVA-EARLY-FUSION-v1.0`)

- **Architecture:** Concatenates masked raw features and explicit availability flags per timestep → `Linear + LayerNorm + GELU` → 2-layer `GRU(96)` → `LayerNorm + Dropout(0.2) + Linear(96→6)`.
- **Checkpoint:** `486,646 B` (SHA-256 prefix `8290fa0feb26`).
- **`h1h` Test Metrics (`thr = 0.300`):** `ROC-AUC = 0.7790`, `PR-AUC = 0.3635`, `TSS = 0.2187`, `HSS = 0.0786`, `F1 = 0.3068`, `Brier = 0.1659`, `ECE = 0.2317` (calibrated ECE: **`0.0928`**).
- **Multi-Horizon Highlights:** `h6h ROC = 0.8302`, `h12h ROC = 0.8579 / TSS = 0.5476 / HSS = 0.5738`, `h24h ROC = 0.8739`.
- **Status:** `CONDITIONALLY_VALIDATED` — **Enabled**.

### 13. Intermediate Fusion GRU (`IntermediateFusionNetwork` — `ASTRONOVA-INTERMEDIATE-FUSION-v1.0`)

- **Architecture:** Independent per-instrument `Linear + LayerNorm + GELU → GRU(64)` encoders → `_pool_masked_seq` masked temporal mean pooling → zeroing unavailable modalities → MLP fusion (`3×64 → 128 → 64`) → `Linear(64→6)`.
- **Checkpoint:** `465,909 B` (SHA-256 prefix `d223cd7e3d39`).
- **`h1h` Test Metrics (`thr = 0.275`):** `ROC-AUC = 0.7513`, `PR-AUC = 0.2924`, `TSS = 0.1837`, `HSS = 0.0625`, `Recall = 0.9938`, `Brier = 0.1765`, `ECE = 0.2476` (calibrated ECE: `0.1556`).
- **Multi-Horizon Highlights:** `h24h ROC = 0.8651 / TSS = 0.5928`.
- **Status:** `CONDITIONALLY_VALIDATED` — **Enabled**.

### 14. Attention Fusion Network (`AttentionFusionNetwork` — `ASTRONOVA-ATTENTION-FUSION-v1.0`)

> **STATUS: `FAILED_AUDIT — RETRAINING_REQUIRED` (DISABLED / HTTP 403 FOR INFERENCE)**

- **Architecture:** Per-instrument `GRU(64)` encoders → `nn.MultiheadAttention(d_model=64, num_heads=4)` → gated soft-attention pooling exposing `last_modality_weights`.
- **Root Cause of Failure:** During Kaggle training, samples where all 3 modalities were simultaneously masked (`0.0`) caused `nn.MultiheadAttention(key_padding_mask=all True)` to produce `NaN` validation loss, preventing checkpoint updates past `best_epoch = 0` (`h1h ROC = 0.5933`, `TSS = 0.0000`, `HSS = 0.0000`).
- **Implemented Safeguard (`training/multimodal/models/fusion_models.py:137-155`):** Checks `any_avail = (av_mask.sum(dim=1) > 0)`, temporarily unmasks slot 0 for all-masked rows to prevent NaN softmax, then zeroes `attn_out` and attention weights via `torch.where`. Verified NaN-free in automated unit tests (`tests/test_phase8_integration.py`).
- **Operational Policy:** The existing **v1 checkpoint (`409,909 B`, SHA-256 prefix `d8e851a94018`) remains strictly blocked (`HTTP 403`)** until retrained on Kaggle GPU and independently re-audited.

### 15. Multimodal Transformer (`MultimodalTransformerNetwork` — `ASTRONOVA-MULTIMODAL-TRANSFORMER-v1.0`)

- **Architecture:** Per-instrument `Linear + LayerNorm + GELU` projections + masked temporal mean pooling + learnable modality embeddings + `[CLS]` token → 2-layer Pre-LN `TransformerEncoder` (`d_model=64, nhead=4, d_ff=128, dropout=0.15, gelu`) with `src_key_padding_mask` → `LayerNorm + Dropout + Linear(64→6)`.
- **Checkpoint:** `308,661 B` (SHA-256 prefix `c16129b314d8`).
- **Measured CPU Warm Inference Latency:** **`7.57 ms`**.
- **`h1h` Test Metrics (`thr = 0.425`):** `ROC-AUC = 0.7527`, `PR-AUC = 0.2947`, **`TSS = 0.3938`**, **`HSS = 0.2079`**, **`F1 = 0.3850`**, `Recall = 0.8011`, `Precision = 0.2534`, `Brier = 0.1796`, `ECE = 0.2535` (calibrated ECE: `0.1392`).
- **Modality Ablation (`h1h`):**
  - Full (`GOES+SoLEXS+HEL1OS`): `ROC = 0.7527`, `PR = 0.2947`, `TSS = 0.3938`, `HSS = 0.2079`
  - Drop `GOES`: `ROC = 0.5507` (`-0.2020`), `TSS = 0.0397` (`-0.3541`)
  - Drop `SoLEXS`: `ROC = 0.7415` (`-0.0112`), `TSS = 0.3340` (`-0.0598`)
  - Drop `HEL1OS`: `ROC = 0.7339` (`-0.0188`), `TSS = 0.3530` (`-0.0408`)
- **Highlight:** **Highest `h1h` `TSS`, `HSS`, and `F1` across all 15 models**, and the **only model to outperform Persistence (`HSS = 0.2046`)** at its validation-selected threshold.
- **Status:** `CONDITIONALLY_VALIDATED` — **Enabled**.
