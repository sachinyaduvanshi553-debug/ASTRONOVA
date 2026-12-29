# ASTRONOVA — Security & Data Integrity

> Verified security controls, credential hygiene, CORS hardening, SHA-256 checkpoint integrity, and production hardening recommendations from `reports/phase8/SECURITY_AUDIT.md`.

---

## 1. Verified Security Controls

| Control | Status | Details |
|---|---|---|
| **Credential & Token Hygiene** | **PASS** | `.env` is gitignored; zero Kaggle API tokens, JWT secrets, or DB passwords committed in source code or frontend bundles. |
| **CORS Policy Hardening** | **ENFORCED** | `services/gateway/main.py` restricts origins to explicit local dev origins (`http://localhost:3000`, `http://127.0.0.1:3000`) and explicit HTTP methods. |
| **SHA-256 Checkpoint Integrity** | **ENFORCED** | `backend/inference/loader.py` computes SHA-256 before loading any `.pt` or `.joblib` artifact and raises `ChecksumMismatchError` (`HTTP 403`) on mismatch. |
| **Blocked-Model Enforcement** | **ENFORCED** | `ModelUnavailableError` (`HTTP 403`) blocks `ASTRONOVA-ATTENTION-FUSION-v1.0` (`FAILED_AUDIT`). |
| **Schema & Input Validation** | **ENFORCED** | Pydantic request models (`MLUnifiedRequest`, `DLUnifiedRequest`, `MultimodalUnifiedRequest`) reject malformed payloads (`HTTP 422`). |
| **All-Modality Missingness Guard** | **ENFORCED** | Refuses to fabricate predictions when all observational modalities are unavailable (`HTTP 422`). |
| **Path Traversal Protection** | **PASS** | Model IDs are resolved exclusively via `unified_registry.json` dictionary lookup rather than raw filesystem paths. |
| **Dataset Provenance Guard** | **PASS** | Category C (`SYNTHETIC_OR_INVALID`) datasets are strictly blocked from scientific training. |

---

## 2. Production Hardening Recommendations

Before exposing ASTRONOVA to the public internet:

1. **Authenticate Unified Routes:** Wrap `/api/v1/unified/predict/*` with `Depends(get_current_user)` and add rate limiting.
2. **PyTorch `weights_only=True`:** Separate tensor weights from metadata dicts (`model_config`, `per_horizon_thresholds`) inside `.pt` checkpoints.
3. **TLS & Secrets Management:** Terminate TLS at a reverse proxy (Nginx/Caddy) and inject credentials from a secrets vault rather than local `.env` files.
