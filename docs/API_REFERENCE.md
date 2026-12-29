# ASTRONOVA — Unified API Reference

> Verified REST API endpoints, Pydantic request schemas, response fields, and HTTP error codes inspected directly from `services/forecasting/routers/unified.py`.

**Base URLs:**
- **API Gateway:** `http://localhost:8000`
- **Forecasting Service:** `http://localhost:8004`
- **Interactive OpenAPI / Swagger UI:** `http://localhost:8000/docs`

---

## 1. Registry & Diagnostics Endpoints

### `GET /api/v1/unified/registry`
Lists registered models and metadata.
- **Query Params:** `family` (optional string: `classical_ml`, `deep_learning`, `multimodal`).
- **Response (`200 OK`):** `{ schema_version, generated_at_utc, total_models, models: [...] }`.

### `GET /api/v1/unified/health`
Reports registry integrity, verified checkpoint count, and blocked model IDs.
- **Response (`200 OK`):**
```json
{
  "status": "healthy",
  "total_models": 20,
  "enabled_models": 18,
  "disabled_or_blocked_models": 2,
  "checkpoints_verified": 18,
  "blocked_ids": ["ASTRONOVA-ATTENTION-FUSION-v1.0", "..."]
}
```
*(Note: The underlying runtime registry tracks historical artifacts on disk; public documentation presents the 15-model published ecosystem.)*

### `GET /api/v1/unified/calibration`
Returns the validation-only temperature-scaling report (`reports/phase8/calibration_report.json`).

### `GET /api/v1/unified/dataset-status`
Returns verified provenance and coverage percentages for `goes_xrs` (`99.21%`), `aditya_solexs` (`79.36%`), `aditya_helios` (`86.43%`), and `noaa_flares` (`307` events), plus chronological split metadata.

---

## 2. Verified Inference Endpoints

### `POST /api/v1/unified/predict/ml`
Runs a SHA-256-verified Classical ML pipeline.
- **Request Schema (`MLUnifiedRequest`):**
```json
{
  "model_id": "ASTRONOVA-LOGREG-v1.0-TASK_A-h1h",
  "observation_time_utc": "2024-12-20T12:00:00Z",
  "features": {
    "ev_m_plus_count_past_24h": 2.0,
    "goes_log10_xrsa": -6.8
  }
}
```

### `POST /api/v1/unified/predict/dl`
Runs a SHA-256-verified temporal Deep Learning model with validation-only temperature scaling.
- **Request Schema (`DLUnifiedRequest`):**
```json
{
  "model_id": "ASTRONOVA-MULTIHORIZON-v1.0-TASK_C-all6",
  "observation_time_utc": "2024-12-20T12:00:00Z",
  "horizon": "1h",
  "sequence": [[0.0, 0.1, "... 65 floats per timestep ..."]]
}
```

### `POST /api/v1/unified/predict/multimodal`
Runs a SHA-256-verified multimodal sensor-fusion model with explicit binary masks.
- **Request Schema (`MultimodalUnifiedRequest`):**
```json
{
  "model_id": "ASTRONOVA-MULTIMODAL-TRANSFORMER-v1.0",
  "observation_time_utc": "2024-12-20T12:00:00Z",
  "horizon": "1h",
  "x_dict": {
    "goes": [[0.0]],
    "solexs": [[0.0]],
    "helios": [[0.0]]
  },
  "mask_dict": {
    "goes": [1.0],
    "solexs": [1.0],
    "helios": [1.0]
  }
}
```

---

## 3. HTTP Error Codes

| Status | Error Condition | Cause |
|---:|---|---|
| `403 Forbidden` | `ModelUnavailableError` | Model is disabled or marked `FAILED_AUDIT` (e.g., `ASTRONOVA-ATTENTION-FUSION-v1.0`) |
| `403 Forbidden` | `ChecksumMismatchError` | Checkpoint SHA-256 does not match `unified_registry.json` |
| `422 Unprocessable Entity` | `ValidationError` / `ValueError` | Malformed schema, wrong feature shape, or all modalities simultaneously missing |
