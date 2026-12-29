# ASTRONOVA — Known Limitations & Open Issues

> Transparent record of current scientific caveats, disabled models, feature issues, and deployment boundaries.

---

## 1. Blocked / Disabled Model

- **Attention Fusion Network (`ASTRONOVA-ATTENTION-FUSION-v1.0`) — `FAILED_AUDIT — RETRAINING_REQUIRED`:**
  - The v1 checkpoint achieved `best_epoch = 0` (`h1h TSS = 0.0000, HSS = 0.0000`) because all-masked rows caused `nn.MultiheadAttention(key_padding_mask=all True)` to emit `NaN` validation loss.
  - The all-masked safeguard has been patched and unit-tested in `training/multimodal/models/fusion_models.py`, **but the v1 checkpoint remains strictly disabled (`HTTP 403`) until retrained on Kaggle GPU and independently audited.**

---

## 2. Scientific & Data Limitations

1. **Short Solar Cycle 25 Maximum Corpus:** Primary benchmarks cover ~93 days (`2024-10-01` to `2025-01-01`, `3.12` M/X flares/day). Long-horizon positive prevalence reaches `75.71%` at `h24h`. Multi-year expansion across solar minimum and declining phases is required before operational claims.
2. **Validation Regime Shift:** The calmer 9-day validation window (`Dec 5–14`, `8.31%` positive vs `14.69%` test) shifted validation-selected thresholds, collapsing **Calibrated Linear SVM** recall (`0.0015`) and elevating false alarm rates (`FAR ≈ 0.80`) on high-recall DL models.
3. **Calendar-Proxy Drift Features:** `time_doy_sin`, `time_doy_cos`, `time_hour_sin`, and `time_hour_cos` acted as monotonic date proxies on a 93-day split, degrading **Random Forest**, **XGBoost**, and **LightGBM** generalization.
4. **Collinear Duplicate Features:** Three exact duplicate pairs exist between preprocessing and X-ray feature modules (`goes_log_xrsb`/`goes_log10_xrsb`, `goes_log_xrsa`/`goes_log10_xrsa`, `goes_hardness_ratio`/`goes_xrsa_xrsb_ratio`).
5. **Disjoint-Era Imagery:** Historical SDOBenchmark (`2012–2017`) is explicitly masked (`0.0%`) and not fused with Oct–Dec 2024 Aditya-L1 / GOES telemetry.
6. **Residual Long-Horizon Calibration Error:** Validation-only temperature scaling dramatically reduced `h15m`/`h30m`/`h1h` ECE (`Multi-Horizon Net h1h: 0.2166 → 0.0661`), while `h6h`/`h12h` temperatures extrapolated poorly due to regime shift.

---

## 3. Infrastructure & Repository Limitations

- **Local Execution Only:** Microservices are verified via `TestClient` and local PowerShell scripts (`start_astronova.ps1`); no public cloud deployment is claimed.
- **Standalone `LICENSE` File:** MIT License is referenced in documentation, but no root `LICENSE` file is currently present in the repository.
- **Local Checkpoints:** Model weights under `checkpoints/` are gitignored and preserved locally (see `README.md` / `TRAINING_PIPELINE.md` for reproduction).
