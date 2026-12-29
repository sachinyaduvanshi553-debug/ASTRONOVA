# ASTRONOVA — Training Pipeline & Reproducibility

> End-to-end guide covering causal preprocessing, chronological splitting, local ML training, Kaggle Tesla T4 GPU training, post-hoc calibration, and SHA-256 registry updates.

---

## 1. Pipeline Overview

```mermaid
flowchart LR
    D["Category A Datasets\n(Oct–Dec 2024 UTC)"] --> P["Causal Preprocessing\n& 1-Min Aggregation"]
    P --> S["Chronological 70/10/20\n+ 360-Min Embargo Gap"]
    S --> T1["Local CPU Training\n5 Classical ML Models"]
    S --> T2["Kaggle T4 GPU Training\n6 DL + 4 Multimodal"]
    T1 & T2 --> A["Scientific Audit\n& Bootstrap CIs"]
    A --> C["Validation-Only\nTemperature Scaling"]
    C --> R["Unified Registry\n(SHA-256 Checksums)"]
```

---

## 2. Step-by-Step Pipeline Execution

### Step 1 — Causal Preprocessing & Feature Construction
- Generates `65` backward-looking GOES XRS + NOAA event-history features (`training/preprocessing/`, `training/feature_engineering/`).
- Builds 1-minute UTC streaming aggregates for Aditya-L1 **SoLEXS** (`2.56 GB` CSV) and **HEL1OS** (`1.88 GB` Parquet) via `scripts/build_phase7_1min_aggregates.py`.
- Applies strict `np.searchsorted(ev_onsets, ts, side="left")` for prior flare counts so current/future flares cannot leak.

### Step 2 — Chronological Splitting & Train-Only Scaling
- **Train (70%):** `2024-10-01` → `2024-12-05`
- **Embargo Gap:** `360 minutes`
- **Validation (10%):** `2024-12-05` → `2024-12-14`
- **Embargo Gap:** `360 minutes`
- **Test (20%):** `2024-12-14` → `2025-01-01`
- Scalers/imputers (`RobustScaler`, median/IQR) are fitted **exclusively on the training split**.

### Step 3 — Classical ML Training (Local CPU)
```bash
python scripts/run_phase4_ml.py
```
Outputs scikit-learn/XGBoost/LightGBM pipelines under `checkpoints/ml/<model>/TASK_A_h1h/model.joblib` and benchmarks to `reports/phase4_ml_benchmark.json`.

### Step 4 — Deep Learning & Multimodal Training (Kaggle Tesla T4 GPU)
- **Hardware:** NVIDIA Tesla T4 (`14.56 GB VRAM`), PyTorch `2.11.0+cu130`, CUDA AMP enabled.
- **Loss Function:** Focal Loss ($\alpha = 0.75, \gamma = 2.0$).
- **Optimization:** Early stopping on validation loss/metric, learning-rate scheduling, explicit best-epoch checkpointing (`best_model.pt`).
- See **[`KAGGLE_TRAINING_GUIDE.md`](KAGGLE_TRAINING_GUIDE.md)** for full Kaggle Web UI and CLI steps.

### Step 5 — Validation-Only Post-Hoc Calibration
```bash
python scripts/fit_phase8_calibrators.py
```
Fits scalar temperature $T > 0$ per model (and per horizon for multi-horizon models) strictly on validation logits, writing JSON calibrators to `model_registry/calibrators/` and summary metrics to `reports/phase8/calibration_report.json`.

### Step 6 — Unified Model Registry & Integrity Verification
`model_registry/registry_manager.py` records each model's checkpoint path, hyperparameters, metrics, calibration path, lifecycle status, enabled flag, and **SHA-256 checksum** inside `model_registry/unified_registry.json`.
