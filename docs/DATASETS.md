# ASTRONOVA — Authentic Datasets & Provenance

> Three-tier dataset classification, temporal coverage, synchronization rules, and scientific provenance verified from `data_registry/DATASET_CATALOG.md`.

---

## 1. Three-Tier Data Governance

| Tier | Classification | Policy | Count |
|---|---|---|---:|
| **Category A** | `AUTHENTIC_VERIFIED` | Verified scientific provenance; eligible for preprocessing & training | 13 |
| **Category B** | `AUTHENTIC_UNVERIFIED` | Candidate external/community datasets requiring provenance checks before use | 9 |
| **Category C** | `SYNTHETIC_OR_INVALID` | Synthetic, corrupted, or masquerade files **strictly blocked** from training (kept on disk for audit only) | 5 |

---

## 2. Primary Oct–Dec 2024 Contemporaneous Corpus

| Instrument / Catalog | Local Source Path | Raw Records / Size | 1-Min UTC Output | Coverage on GOES Grid | Max Tolerance | License / Policy |
|---|---|---|---|---:|---:|---|
| **NOAA GOES XRS** | `data/cleaned/goes/goes_xrs_oct2024_jan2025.csv` | `133,920` rows | `133,920` rows (`61` features) | `99.21%` | `1.0 min` | NOAA Public Domain |
| **ISRO Aditya-L1 SoLEXS** | `data/cleaned/solexs/solexs_ml_ready.csv` | `6,365,845` rows (`2.56 GB`) | `106,190` rows (`7` features) | `79.36%` | `2.0 min` | ISRO / ISSDC Data Policy |
| **ISRO Aditya-L1 HEL1OS** | `data/cleaned/helios/helios_filtered.parquet` | `152,777,503` rows (`1.88 GB`) | `115,678` rows (`8` features) | `86.43%` | `2.0 min` | ISRO / ISSDC Data Policy |
| **NOAA / DONKI Flares** | `data/cleaned/noaa_labels/noaa_flares.csv` | `307` events (`14 X, 276 M, 17 C`) | Event labels (`h15m`–`h24h`) | `100%` (right-censored `NaN`) | — | Public Domain |

### Auxiliary Context Catalogs (Impact & Validation)

- **NASA DONKI CME (`local_donki_cme_oct2024`):** `474` CME records (`2024-10-01` to `2025-01-01`).
- **NASA DONKI GST (`local_donki_gst_oct2024`):** `26` geomagnetic storm events (`2024-10-07` to `2025-12-10`).
- **NASA DONKI SEP (`local_donki_sep_oct2024`):** `30` solar energetic particle events (`2024-10-09` to `2024-12-21`).

---

## 3. Synchronization & Anti-Leakage Rules

1. **Backward-Only UTC Alignment:** All instrument tables are normalized to `datetime64[ns, UTC]` and aligned via `pd.merge_asof(..., direction="backward")`. Future observations can never leak into timestamp $t$.
2. **Explicit Missingness Masks:** Missing rows (`1,061` GOES NaN rows, `0.79%`; instrument downlink gaps in SoLEXS and HEL1OS) are preserved as `NaN` / masked `0.0` with explicit binary masks (`mask_goes`, `mask_solexs`, `mask_helios`).
3. **Disjoint-Era Guard:** Historical **SDOBenchmark (`2012–2017`)** and **SWAN-SF (`2010–2018`)** belong to Solar Cycle 24 and are **NEVER cross-era fused** with Oct–Dec 2024 Aditya-L1 / GOES observations.
4. **Right-Censored Labels:** Targets evaluate strictly future windows $(t, t + H]$ from `onset_time`. Any window where $t + H > t_{\max}$ is marked `NaN` rather than negative.
5. **Known Sampling Bias:** Oct–Dec 2024 occurred near Solar Cycle 25 maximum (`3.12` M/X flares/day), causing high positive prevalence at long horizons (`h24h = 75.71%`).
