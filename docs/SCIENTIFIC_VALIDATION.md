# ASTRONOVA — Scientific Validation & Verification

> Complete evaluation methodology, baseline comparisons, leakage audits, bootstrap confidence intervals, post-hoc calibration results, and interpretation guidelines.

---

## 1. Evaluation Protocol

- **Reference Task:** `TASK_A h1h` — predicting whether an M- or X-class solar flare occurs within the next 60 minutes $(t, t + 60\text{ min}]$.
- **Evaluation Period (Untouched Test Split):** `2024-12-14` to `2025-01-01` (`14.69%` positive class rate).
- **Aligned Sample Counts:** `n = 8,795` (`1,292` pos / `7,503` neg) across Classical ML & Deep Learning independent audit; `n = 8,799` across Multimodal sensor-fusion test windows.
- **Reproducibility:** Every enabled checkpoint reproduces its reported `h1h ROC-AUC` to **`0.000000` difference** when reloaded from disk.

---

## 2. Why Multiple Metrics Are Required

1. **Why Accuracy Alone Is Insufficient:** On an imbalanced dataset (`14.69%` positive), predicting "no flare" everywhere achieves **`85.31%` accuracy** while missing 100% of flares (`TSS = 0.0000`, `HSS = 0.0000`).
2. **ROC-AUC vs. PR-AUC:** ROC-AUC measures ranking ability across false-positive rates (`FPR = FP / (FP + TN)`), which can look optimistic when negatives dominate. **PR-AUC** evaluates precision directly against recall and is therefore much more sensitive to false alarms on rare flare events.
3. **Why TSS Matters:** $\text{TSS} = \text{Recall} + \text{Specificity} - 1$ is **prevalence-invariant**, enabling fair comparison across quiet and active solar-cycle phases.
4. **Why HSS Matters:** Heidke Skill Score measures skill relative to random chance and heavily penalizes excessive false alarms.
5. **Why Calibration Matters:** Ranking metrics (`ROC-AUC`, `PR-AUC`) do not guarantee that a predicted `0.80` probability corresponds to an 80% real-world flare frequency. **Brier score** and **ECE** quantify probability reliability.
6. **Why Persistence & Climatology Baselines Matter:** Any useful ML model must beat trivial climatology (`ROC = 0.5000`, `PR = 0.1469`) and persistence (`xrsb >= M1`: `ROC = 0.5771`, `HSS = 0.2046`).
7. **Why Validation & Test Splits Must Stay Separate:** Decision thresholds and temperature-scaling parameters $T$ are fitted **strictly on the validation split**, never on test data.

---

## 3. Complete `TASK_A h1h` Comparison

| Model / Baseline | Thr | ROC-AUC | PR-AUC | TSS | HSS | Brier (Raw) | ECE (Raw) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Climatology | 0.500 | 0.5000 | 0.1469 | 0.0000 | 0.0000 | 0.1269 | 0.0392 |
| Persistence (`xrsb >= M1`) | 0.500 | 0.5771 | 0.2089 | 0.1543 | 0.2046 | 0.1503 | 0.1503 |
| Logistic Regression | 0.200 | 0.7785 | 0.3804 | 0.1772 | 0.0602 | 0.1729 | 0.2474 |
| Calibrated Linear SVM | 0.275 | 0.7770 | 0.3762 | 0.0006 | 0.0010 | 0.1280 | 0.0957 |
| Random Forest | 0.175 | 0.6893 | 0.2591 | 0.2714 | 0.1507 | **0.1193** | **0.0295** |
| XGBoost | 0.050 | 0.6278 | 0.1926 | 0.2048 | 0.0829 | 0.1381 | 0.0850 |
| LightGBM | 0.100 | 0.6160 | 0.1818 | 0.1927 | 0.0935 | 0.1519 | 0.1071 |
| BiLSTM (`05a`) | 0.325 | 0.7599 | 0.3709 | 0.2703 | 0.1094 | 0.1679 | 0.2324 |
| GRU (`05b`) | 0.325 | 0.7328 | 0.3047 | 0.2540 | 0.1036 | 0.1793 | 0.2453 |
| TCN (`05c`) | 0.325 | 0.7518 | 0.3423 | 0.2723 | 0.1100 | 0.1613 | 0.2178 |
| Baseline Transformer (`05d`) | 0.400 | 0.7146 | 0.2929 | 0.2340 | 0.0934 | 0.2111 | 0.3022 |
| Optimized Transformer (`05e`) | 0.275 | 0.7570 | 0.3547 | 0.2508 | 0.0973 | 0.1599 | 0.2180 |
| **Multi-Horizon Net (`h1h`)** | 0.300 | **0.7799** | **0.3847** | 0.2962 | 0.1213 | 0.1573 | 0.2166 |
| Early Fusion GRU | 0.300 | 0.7790 | 0.3635 | 0.2187 | 0.0786 | 0.1659 | 0.2317 |
| Intermediate Fusion GRU | 0.275 | 0.7513 | 0.2924 | 0.1837 | 0.0625 | 0.1765 | 0.2476 |
| Attention Fusion *(v1, FAILED)* | 0.325 | 0.5933 | 0.1707 | 0.0000 | 0.0000 | 0.2247 | 0.3155 |
| **Multimodal Transformer** | 0.425 | 0.7527 | 0.2947 | **0.3938** | **0.2079** | 0.1796 | 0.2535 |

---

## 4. Validation-Only Post-Hoc Temperature Scaling (`h1h`)

From `reports/phase8/calibration_report.json`:

| Model ID | Temperature $T$ | Brier Before → After | ECE Before → After |
|---|---:|---:|---:|
| `ASTRONOVA-MULTIHORIZON-v1.0-TASK_C-all6` | `0.2924` | `0.1573 → 0.1143` | **`0.2166 → 0.0661`** |
| `ASTRONOVA-TCN-v1.0-TASK_A-h1h` | `0.2864` | `0.1613 → 0.1229` | **`0.2178 → 0.0788`** |
| `ASTRONOVA-OPT-TRANS-v1.0-TASK_A-h1h` | `0.2511` | `0.1599 → 0.1258` | **`0.2180 → 0.0879`** |
| `ASTRONOVA-EARLY-FUSION-v1.0` | `0.3530` | `0.1659 → 0.1190` | **`0.2317 → 0.0928`** |
| `ASTRONOVA-MULTIMODAL-TRANSFORMER-v1.0` | `0.3694` | `0.1796 → 0.1357` | `0.2535 → 0.1392` |
| `ASTRONOVA-BILSTM-v1.0-TASK_A-h1h` | `0.2948` | `0.1679 → 0.1454` | `0.2324 → 0.1376` |
| `ASTRONOVA-INTERMEDIATE-FUSION-v1.0` | `0.4031` | `0.1765 → 0.1439` | `0.2476 → 0.1556` |
| `ASTRONOVA-GRU-v1.0-TASK_A-h1h` | `0.3119` | `0.1793 → 0.1816` | `0.2453 → 0.1849` |
| `ASTRONOVA-BASE-TRANS-v1.0-TASK_A-h1h` | `0.2078` | `0.2111 → 0.2446` | `0.3022 → 0.2754` |

---

## 5. Multi-Horizon Performance (`h15m` – `h24h`)

| Model | `h15m` ROC / TSS | `h30m` ROC / TSS | `h1h` ROC / TSS | `h6h` ROC / TSS | `h12h` ROC / TSS | `h24h` ROC / TSS |
|---|---|---|---|---|---|---|
| **Multi-Horizon Net** | `0.7593 / 0.2598` | `0.7714 / 0.4088` | `0.7799 / 0.2962` | `0.7980 / 0.2128` | `0.7668 / 0.3392` | `0.7468 / 0.4169` |
| **Early Fusion GRU** | `0.7651 / 0.3579` | `0.7644 / 0.2127` | `0.7790 / 0.2187` | **`0.8302`** / `0.2326` | **`0.8579 / 0.5476`** | **`0.8739`** / `0.5358` |
| **Intermediate Fusion GRU** | `0.7434 / 0.3530` | `0.7520 / 0.3172` | `0.7513 / 0.1837` | `0.7871 / 0.0676` | `0.7957 / 0.4934` | `0.8651` / **`0.5928`** |
| **Multimodal Transformer** | `0.7553` / **`0.4071`** | `0.7532` / **`0.4055`** | `0.7527` / **`0.3938`** | `0.8116 / 0.0311` | `0.8151 / 0.2973` | `0.8672 / 0.0000` |

> **Important:** Never compare metrics across different forecast horizons (e.g., `h24h` vs `h1h`) as though they share the same base rate. At `h24h`, positive prevalence reaches `75.71%` near Solar Maximum.

---

## 6. Leakage & Integrity Audit Summary

| Check | Status | Verification |
|---|---|---|
| Future rolling/lag/diff leakage | **PASS** | Backward-only ops; zero `bfill` or `np.gradient` |
| Event-history leakage | **PASS** | `np.searchsorted(ev_onsets, ts, side="left")` |
| Label window leakage | **PASS** | Strictly `(t, t + H]`; right-censored tails set to `NaN` |
| Split & embargo gap | **PASS** | Chronological 70/10/20 + `360 min` gap |
| Scaling leakage | **PASS** | Fit strictly on train split |
| Cross-era fusion guard | **PASS** | SDO (`2012–2017`) masked `0.0%` during 2024 fusion |
| Calendar drift risk | **RISK (HIGH)** | `time_doy_*` features degraded RF/XGB/LGB generalization |
| Duplicate collinear features | **ISSUE (MED)** | 3 exact duplicate feature pairs identified for future cleanup |
