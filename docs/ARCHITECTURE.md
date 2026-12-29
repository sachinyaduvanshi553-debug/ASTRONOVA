# ASTRONOVA — System Architecture

> Comprehensive architectural overview of ASTRONOVA's 11 FastAPI microservices, Next.js 16 dashboard, causal data pipelines, multimodal sensor fusion, and SHA-256-verified unified inference layer.

---

## 1. High-Level Architecture

```mermaid
flowchart TB
    subgraph SOURCES["Authentic Space Weather Sources (Oct–Dec 2024)"]
        GOES["NOAA GOES XRS\n1-min Flux (99.21% cov.)"]
        SOL["ISRO Aditya-L1 SoLEXS\n1–15 keV Soft X-Ray (79.36% cov.)"]
        HEL["ISRO Aditya-L1 HEL1OS\n10–150 keV Hard X-Ray (86.43% cov.)"]
        CAT["NOAA Flare Catalog\n307 Events"]
        DONKI["NASA DONKI\nCME / GST / SEP"]
    end

    subgraph PIPELINE["Data Pipeline Services"]
        ING["Ingestion (:8001)"]
        PROC["Processing (:8002)"]
        FEAT["Feature Engineering (:8003)"]
    end

    subgraph CORE["AI & Explainability Core"]
        FC["Forecasting (:8004)\nUnified Registry & Inference"]
        XAI["Explainable AI (:8005)"]
    end

    subgraph INTEL["Downstream Intelligence"]
        EI["Earth Impact (:8006)"]
        SR["Satellite Risk (:8007)"]
        RAG["RAG (:8008)"]
        COP["AI Copilot (:8009)"]
        NOT["Notifications (:8010)"]
    end

    GW["API Gateway (:8000)\nCORS + Routing"]
    UI["Next.js 16 Dashboard (:3000)"]

    GOES & SOL & HEL & CAT & DONKI --> ING --> PROC --> FEAT --> FC
    FC --> XAI & EI & SR & NOT
    UI <--> GW
    GW <--> FC & XAI & EI & SR & COP
    COP <--> RAG
```

---

## 2. Verified Service Inventory (`scripts/run_multiservice_uvicorn.py`)

ASTRONOVA runs all 11 backend microservices inside a single memory-efficient asyncio Uvicorn supervisor (`scripts/run_multiservice_uvicorn.py`) on Windows, avoiding duplicated PyTorch/NumPy virtual-memory overhead while preserving every service's exact port, FastAPI app, routes, and health endpoint.

| Port | Service | Module | Primary Role |
|---:|---|---|---|
| `8000` | API Gateway | `services.gateway.main:app` | Hardened CORS, unified inference proxy, API routing |
| `8001` | Data Ingestion | `services.ingestion.main:app` | Authentic telemetry ingestion & schema validation |
| `8002` | Data Processing | `services.processing.main:app` | Cleaning, 1-min UTC aggregation, backward-only sync |
| `8003` | Feature Engineering | `services.features.main:app` | 65 causal X-ray & prior-event feature extraction |
| `8004` | Forecasting | `services.forecasting.main:app` | Unified registry, calibrated inference & predictions |
| `8005` | Explainable AI | `services.xai.main:app` | SHAP, Integrated Gradients, feature & modality attributions |
| `8006` | Earth Impact | `services.earth_impact.main:app` | Regional geomagnetic & ionospheric impact assessment |
| `8007` | Satellite Risk | `services.satellite_risk.main:app` | Orbital drag & radiation-storm risk scoring |
| `8008` | RAG | `services.rag.main:app` | Retrieval-augmented scientific knowledge store |
| `8009` | AI Copilot | `services.copilot.main:app` | Conversational assistant grounded via RAG |
| `8010` | Notifications | `services.notifications.main:app` | Alert delivery routing |
| `3000` | Frontend | `frontend/` (Next.js 16) | Dashboard, charts & model explorer UI |

---

## 3. Data Ingestion Flow

```mermaid
flowchart LR
    G["GOES XRS CSV\n133,920 rows"] --> V["Provenance & Unit Check\nW/m^2 • UTC"]
    S["SoLEXS CSV\n6,365,845 rows"] --> V
    H["HEL1OS Parquet\n152,777,503 rows"] --> V
    N["NOAA Flare Catalog\n307 events"] --> V
    V --> R{"Three-Tier\nData Registry"}
    R -->|"Category A"| OK["AUTHENTIC_VERIFIED\nAllowed for Training"]
    R -->|"Category B"| WARN["AUTHENTIC_UNVERIFIED\nRequires Inspection"]
    R -->|"Category C"| BLK["SYNTHETIC_OR_INVALID\nStrictly Blocked"]
```

---

## 4. Causal Data Processing Flow

```mermaid
flowchart LR
    RAW["Verified 1-min / 1s / Sub-s\nInstrument Streams"] --> AGG["1-Minute UTC\nStreaming Aggregation"]
    AGG --> SYNC["pd.merge_asof\ndirection='backward'\n(1m GOES / 2m Aditya-L1)"]
    SYNC --> MASK["Explicit Binary\nAvailability Masks [B, T]"]
    MASK --> FEAT["65 Causal Features\n(No bfill / No future diff)"]
    FEAT --> SPLIT["Chronological 70 / 10 / 20\n+ 360-Min Embargo Gap"]
    SPLIT --> SCALE["Train-Only Robust Scaling\n(Median / IQR)"]
```

---

## 5. Multimodal Sensor Fusion Flow

```mermaid
flowchart LR
    G["GOES XRS\n[B, T, 61] + mask_goes"] --> FUS{"Fusion Architecture"}
    S["SoLEXS\n[B, T, 7] + mask_solexs"] --> FUS
    H["HEL1OS\n[B, T, 8] + mask_helios"] --> FUS
    FUS --> M12["Early Fusion GRU\nConcat + GRU(96)"]
    FUS --> M13["Intermediate Fusion GRU\nPer-Modality GRU(64) + Pool"]
    FUS --> M15["Multimodal Transformer\n[CLS] + Modality Emb + Pre-LN"]
    M12 & M13 & M15 --> OUT["6-Horizon Raw Logits\n(15m, 30m, 1h, 6h, 12h, 24h)"]
```

> **Important:** `AttentionFusionNetwork` (`v1`) is excluded from operational inference (`FAILED_AUDIT — RETRAINING_REQUIRED`). Historical SDO imagery (`2012–2017`) is explicitly masked (`0.0%`) and never cross-era fused with Oct–Dec 2024 telemetry.

---

## 6. Unified Model Inference Architecture

```mermaid
sequenceDiagram
    participant C as Client / UI
    participant GW as Gateway (:8000)
    participant FC as Forecasting (:8004)
    participant REG as UnifiedRegistry
    participant LDR as VerifiedLoader
    participant CAL as ValOnlyCalibrator

    C->>GW: POST /api/v1/unified/predict/{ml|dl|multimodal}
    GW->>FC: Proxy validated Pydantic request
    FC->>REG: Lookup model_id in unified_registry.json
    alt Model disabled or FAILED_AUDIT
        FC-->>C: HTTP 403 ModelUnavailableError
    else Model enabled
        FC->>LDR: Compute SHA-256 of checkpoint file
        alt Hash mismatch
            LDR-->>C: HTTP 403 ChecksumMismatchError
        else Hash verified
            LDR->>CAL: Run forward pass + apply val-only T
            CAL-->>C: JSON {probability, calibrated, latency_ms, status}
        end
    end
```

---

## 7. Explainable AI, Earth Impact & Satellite Risk Flows

```mermaid
flowchart LR
    PRED["Calibrated Forecast\n& Raw Logits"] --> XAI["XAI Service (:8005)\nSHAP • Integrated Gradients\nModality Weights"]
    PRED --> EI["Earth Impact (:8006)\nCME / GST Context\nRegional Risk Score"]
    PRED --> SR["Satellite Risk (:8007)\nSEP / Flux Context\nOrbital Risk Score"]
    XAI & EI & SR --> UI["Dashboard (:3000)\n& Copilot (:8009)"]
```

---

## 8. End-to-End Forecasting Workflow

```mermaid
flowchart TD
    A["1. Authentic Raw Telemetry\n(GOES, SoLEXS, HEL1OS, NOAA)"] --> B["2. Causal Preprocessing & UTC Sync"]
    B --> C["3. Chronological Split (+6h Embargo Gap)"]
    C --> D["4. Model Training (CPU ML / Kaggle T4 GPU)"]
    D --> E["5. Independent Scientific Audit & Bootstrap CIs"]
    E --> F["6. Validation-Only Temperature Calibration"]
    F --> G["7. SHA-256 Unified Model Registry"]
    G --> H["8. Operational Inference, XAI & Impact Intelligence"]
```
