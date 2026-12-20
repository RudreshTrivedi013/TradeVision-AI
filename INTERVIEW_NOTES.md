# 📋 TradeVision AI — Python Interview Notes

> **For:** Final-year student | Python Trainee (Backend) | 15-min conceptual interview
> **Rule:** Every point is grounded in actual code. "Not found in code" if absent.

---

## Section 1 — Project Summary + 60-Second Pitch

### 5-Line Summary
TradeVision AI is an end-to-end machine learning system that fetches daily stock price data, engineers technical indicators (RSI, MACD, Bollinger Bands), trains three classifiers (Random Forest, XGBoost, Logistic Regression) plus an anomaly detector (Isolation Forest), and serves predictions through a FastAPI backend.
The API gives users a direction prediction (UP/DOWN), a confidence score, a market-anomaly flag, and live fundamental data (P/E ratio, EPS, market cap) for any stock ticker.
A Streamlit dashboard and a drift-monitoring module round out the system, detecting when the model starts going stale so it can be retrained.
All settings — model hyperparameters, API config, monitoring thresholds — live in a single `config/config.yaml` file so nothing is hardcoded.
The whole system runs locally or in Docker, is tested with pytest, and every training run is versioned in MLflow.

### 60-Second Pitch (speak this out loud)

> "The problem is simple to state: can we predict whether a stock will go up or down tomorrow?
> My approach was to build a **production-grade ML pipeline** — not just a notebook — using **Python, FastAPI, and scikit-learn / XGBoost**.
> I fetched three years of daily OHLCV data for five tickers (AAPL, MSFT, TSLA, AMZN, GOOGL) through the TwelveData API, engineered technical indicators like RSI and MACD, and trained three classification models.
> I exposed predictions through a **REST API** with three endpoints: `/analyze`, `/fundamentals/{ticker}`, and `/anomalies/{ticker}`.
> On top of that I built a **drift detector** using the Kolmogorov-Smirnov test to detect when feature distributions shift, and a Streamlit dashboard for monitoring.
> The honest result? Accuracy sits around 51% — consistent with the Efficient Market Hypothesis. But the real outcome is the **engineering discipline**: leak-free time-ordered splits, a shared feature pipeline used in both training and serving, automated tests on every push, and full MLflow experiment tracking."

---

## Section 2 — Architecture

### One Line Per Folder

| Folder | What lives there |
|---|---|
| `api/` | FastAPI app — the REST backend users call |
| `src/` | Core logic: data fetching, feature engineering, model training |
| `config/` | Single `config.yaml` — every number and setting lives here |
| `data/` | Raw OHLCV parquets, feature parquets, per-run metadata JSON |
| `models/` | Trained model files saved as `.pkl` (joblib format) |
| `monitoring/` | `DriftDetector` class — KS test, prediction drift, retrain trigger |
| `dashboard/` | Streamlit app for visual monitoring and stock exploration |
| `tests/` | pytest test suite — leakage, metric correctness, indicator checks |
| `logs/` | `predictions.jsonl` — one JSON line per API prediction |
| `mlruns/` | MLflow experiment tracking (auto-generated on first train run) |
| `docs/` | Architecture diagram image |

### Request Flow: Client → Response

```
User (curl / Streamlit / browser)
        │
        │  POST /analyze  {"ticker":"AAPL","start_date":"...","end_date":"..."}
        ▼
┌──────────────────────────────────────┐
│  FastAPI  (api/app.py)               │
│  - Pydantic validates request body   │
│  - CORS middleware allows all origins│
└───────────────┬──────────────────────┘
                │
                ▼
┌──────────────────────────────────────┐
│  DataPipeline  (src/data_pipeline)   │
│  fetch()  → TwelveData API (cached)  │
│  clean()  → forward-fill, cap outliers│
│  preprocess() → log returns          │
└───────────────┬──────────────────────┘
                │
                ▼
┌──────────────────────────────────────┐
│  FeatureStore  (src/feature_store)   │
│  engineer_features():                │
│   RSI, MACD, Bollinger, volatility   │
│   volume ratio, lag returns          │
└───────────────┬──────────────────────┘
                │
                ▼
┌──────────────────────────────────────┐
│  Models (loaded once at app startup) │
│  XGBoost       → direction + conf.   │
│  IsolationForest → anomaly flag      │
│  TwelveData API  → fundamentals      │
└───────────────┬──────────────────────┘
                │
                ▼
┌──────────────────────────────────────┐
│  log_prediction() → logs/pred.jsonl  │
└───────────────┬──────────────────────┘
                │
                ▼
         JSON Response to User
   { ticker, direction_prediction,
     confidence, anomaly_flag,
     technical_signals, fundamentals,
     model_used, analysis_date }
```

---

## Section 3 — Backend Concepts in the Code

### 3.1 Routing
- **Framework:** FastAPI (`api/app.py` line 170)
- Routes are registered using **decorators**:
  - `@app.post("/analyze")` → `analyze()` — line 187
  - `@app.get("/fundamentals/{ticker}")` → `get_fundamentals()` — line 369
  - `@app.get("/anomalies/{ticker}")` → `get_anomalies()` — line 382
  - `@app.get("/health")` → `health()` — line 445
- **Path parameters:** `{ticker}` is extracted from the URL and injected into the function automatically by FastAPI.

### 3.2 REST and Status Codes

Each endpoint follows REST — one clear action, correct HTTP verb:
- `POST /analyze` — creates a new analysis result (sends body)
- `GET /fundamentals/{ticker}` — read-only fetch of live data
- `GET /anomalies/{ticker}` — read-only anomaly detection
- `GET /health` — server liveness probe

**HTTP Status Codes in the code:**

| Code | Where in `api/app.py` | Meaning |
|---|---|---|
| `200` | Implicit on success | OK — FastAPI returns this automatically |
| `400` | lines 374, 389 | Bad Request — ticker format invalid |
| `422` | lines 204, 207, 215, 406, 417 | Unprocessable Entity — valid format, bad data (< 30 days) |
| `503` | lines 200, 392, 412 | Service Unavailable — external API failed or model not loaded |

### 3.3 Validation
- **Library:** Pydantic v2 — `from pydantic import BaseModel, Field, field_validator`
- **`AnalyzeRequest`** — `api/app.py` line 76:
  - `@field_validator("ticker")` (line 81) — strips, uppercases, rejects non-letter or > 5-char tickers via regex `^[A-Z]{1,5}$`
  - `@field_validator("end_date")` (line 89) — checks end > start and end not in future
- **Response models** — `AnalyzeResponse`, `TechnicalSignals`, `Fundamentals`, `AnomaliesResponse`, `AnomalyItem` — guarantee the exact JSON shape returned
- Manual regex also in `get_fundamentals()` and `get_anomalies()` — lines 373, 388

### 3.4 Auth
**Not found in code.** No authentication or authorization layer exists. The only secret is `TWELVEDATA_API_KEY` in `.env` — a server-side credential, not client auth.

### 3.5 Middleware
- **CORS Middleware** — `api/app.py` lines 176–181:

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
```

This runs **before every request handler**. Allows any browser origin to call the API (required for the Streamlit dashboard). No custom middleware class is written.

### 3.6 ORM / SQL and Schema
**ORM and SQL: Not found in code.** No database. Persistence uses:
- **Parquet files** — `data/raw/`, `data/features/` — binary columnar storage for DataFrames
- **JSON / JSONL files** — `data/metadata/`, `logs/predictions.jsonl`
- **Pickle files** — `models/*.pkl` (saved with `joblib.dump`)

**Schema** is enforced by Pydantic models — `AnalyzeRequest`, `AnalyzeResponse`, etc. — acting as the data shape contract.

### 3.7 Error Handling
- **Pattern:** try/except around every external call → convert to `HTTPException`.
- `api/app.py` line 197–200 (fetch failure → 503):

```python
try:
    df = PIPELINE.fetch(ticker, request.start_date, request.end_date)
except Exception as e:
    raise HTTPException(status_code=503, detail=f"Data fetch failed for {ticker}: {str(e)}")
```

- **`_safe_float()`** (`api/app.py` line 358) — wraps `float()` in try/except, returns `None` on failure. Prevents one bad API field from crashing the whole response.
- **`DataPipeline.clean()`** (`src/data_pipeline.py` line 223) — returns `None` if data is too sparse; callers check for `None` before proceeding.

### 3.8 Logging
- **Library:** Python's built-in `logging` module — identical setup in every file.
- Same pattern at the top of `api/app.py` (line 40), `src/data_pipeline.py` (line 22), `src/feature_store.py` (line 17), `src/train.py` (line 34), `monitoring/drift.py` (line 22):

```python
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s")
logger = logging.getLogger(__name__)
```

- **`log_prediction()`** (`api/app.py` line 152) — appends one JSON dict to `logs/predictions.jsonl` after every API call. Structured logs that the `DriftDetector` reads later for prediction drift analysis.

### 3.9 Config / Env
- **`.env`** — holds `TWELVEDATA_API_KEY`; loaded with `load_dotenv(override=True)` in `src/data_pipeline.py` line 17
- **`os.environ.get("TWELVEDATA_API_KEY", "")`** — reads key at runtime (`api/app.py` line 66, `src/data_pipeline.py` line 57)
- **`config/config.yaml`** — loaded with `yaml.safe_load(f)` — every hyperparameter, path, threshold, model parameter lives here
- **Pattern:** config dict passed into every constructor: `DataPipeline(config)`, `FeatureStore(config)`, `DriftDetector(config)`; classes read their own section: `self.cfg = config["features"]`

### 3.10 Async
**Not found in code.** All FastAPI route functions are regular `def`, not `async def`. FastAPI runs them in a thread pool automatically. No `asyncio`, `await`, or `async with` anywhere in the project.

### 3.11 OOP — Classes

| Class | File (line) | Purpose |
|---|---|---|
| `DataPipeline` | `src/data_pipeline.py` line 33 | fetch → validate → clean → preprocess → save |
| `FeatureStore` | `src/feature_store.py` line 28 | Compute all ML features from raw OHLCV |
| `DriftDetector` | `monitoring/drift.py` line 33 | KS test, prediction drift, retrain decision |
| Pydantic models | `api/app.py` lines 76–146 | Request/response shape contracts |

Private helpers use `_` prefix: `_add_rsi()`, `_add_macd()` (FeatureStore lines 125, 142), `_fetch_fundamentals()`, `_safe_float()` (app.py lines 301, 358).

### 3.12 Decorators
- **`@app.post("/analyze")`**, **`@app.get("/...")`** — register route handlers. Lines 187, 369, 382, 445.
- **`@field_validator("ticker")`**, **`@field_validator("end_date")`** — run automatically during Pydantic parsing. Lines 81, 89.
- **`@classmethod`** — paired with `@field_validator` (lines 82, 90); Pydantic v2 requires this.
- **`@pytest.fixture(scope="session")`** — `tests/conftest.py` lines 22, 82; creates shared test data once per test session.

### 3.13 Generators
**Not found in code.** No `yield` statements anywhere.

### 3.14 Context Managers
- **`with open(...) as f:`** — file I/O throughout:
  - `api/app.py` line 51: load `config.yaml` at startup
  - `api/app.py` line 163: append JSON line to `predictions.jsonl`
  - `src/data_pipeline.py` line 323: write per-run metadata JSON
  - `src/train.py` lines 319, 328, 673: write temporary JSON artifacts
- **`with mlflow.start_run(run_name=...):`** — `src/train.py` lines 260, 374, 676. Logs all params, metrics, and artifacts for one training run; automatically closes the run when the block exits.

---

## Section 4 — Core Python Concepts in the Code

| Concept | Where | What it does here |
|---|---|---|
| **Classes & `__init__`** | `DataPipeline`, `FeatureStore`, `DriftDetector`, Pydantic models | Groups related data and methods; `__init__` reads config and sets instance variables |
| **Decorators** | `@app.post`, `@app.get`, `@field_validator`, `@classmethod`, `@pytest.fixture` | Wrap functions to add routing, validation, or test setup without changing the function body |
| **try / except / raise** | `api/app.py` lines 197–215, 316–355; `data_pipeline.py` line 111; `train.py` lines 407–409 | Catch failures from external calls and re-raise as clean `HTTPException` or log them |
| **List comprehensions** | `api/app.py` line 220: `[c for c in df_feat.columns if c not in exclude]` | Build filtered column lists in a single readable line |
| **f-strings** | Every file | Readable string formatting: `f"Loaded model: {name}"` |
| **`pathlib.Path`** | `api/app.py` line 33; `data_pipeline.py` line 44 | Cross-platform file paths using the `/` operator |
| **`with` (context managers)** | `open()` calls and `mlflow.start_run()` throughout | Guarantees files are closed and MLflow runs ended even if an exception occurs |
| **Type hints** | Every function signature: `def fetch(self, ticker: str, ...) -> pd.DataFrame:` | Self-documenting code; Pydantic uses them at runtime to validate and coerce types |
| **`Optional` type** | `api/app.py` line 20, 67; `monitoring/drift.py` line 51 | Marks a value as potentially `None` — e.g., `Optional[TDClient]` when no API key |
| **`hasattr()`** | `api/app.py` line 235; `src/train.py` line 292 | Checks at runtime if a model has `predict_proba` before calling it (not all models do) |
| **`argparse`** | `data_pipeline.py` line 374; `feature_store.py` line 229; `train.py` line 454 | Lets scripts accept CLI args: `--config config/config.yaml --ticker AAPL` |
| **Dict comprehensions** | `src/train.py` line 648: `{r["model_name"]: r["y_pred"] for r in results}` | Build name→prediction lookup dicts efficiently |
| **`for` + `.iterrows()`** | `api/app.py` line 426: `for idx, row in anomalies.head(20).iterrows()` | Iterate DataFrame rows to build the anomaly response list |
| **Module-level code** | `api/app.py` lines 50–70: config load, model load, FeatureStore init | Runs once on import (app startup) — used for expensive one-time initialisation |
| **`sys.path.insert`** | `api/app.py` line 34; `tests/conftest.py` line 18 | Adds project root to Python's import search path so `from src.feature_store import FeatureStore` works without pip install |
| **`if __name__ == "__main__":`** | `data_pipeline.py` line 420; `feature_store.py` line 267; `train.py` line 740 | Runs `main()` only when the script is executed directly, not when imported as a module |

---

## Section 5 — Top 10 Files / Functions to Revise

### 1. `api/app.py` — `analyze()` (line 187)
**What:** The main POST endpoint — chains fetch → clean → features → predict → anomaly → log and returns one JSON response body.
**Why revise:** This is the heart of the backend. Walking through it step-by-step answers "take me through a full request life-cycle" confidently.

### 2. `api/app.py` — `AnalyzeRequest` Pydantic model (line 76)
**What:** A class with `@field_validator` decorators that validate ticker format (regex) and date logic before the route function even runs.
**Why revise:** Pydantic validation is the #1 FastAPI interview topic. Know what `@field_validator` does, why `@classmethod` is required with it in Pydantic v2, and what the caller sees on failure (auto-422 response).

### 3. `src/feature_store.py` — `FeatureStore.engineer_features()` (line 51)
**What:** Computes RSI, MACD, Bollinger Bands, volatility, volume ratio, lag returns, and the target label. This exact function runs in **both** training (`src/train.py`) and serving (`api/app.py`).
**Why revise:** Feature engineering is your biggest technical talking point. Be able to explain RSI (overbought = >70, oversold = <30) and why sharing one function between train and serve prevents training-serving skew.

### 4. `src/data_pipeline.py` — `DataPipeline` class (line 33)
**What:** Four-step pipeline: `fetch()` (TwelveData + diskcache), `validate()` (gaps, nulls, negatives), `clean()` (forward-fill, cap outliers), `preprocess()` (log returns, normalised volume).
**Why revise:** Demonstrates real-world data engineering discipline — caching to save API credits, handling missing trading days, capping outliers. Perfect answer to "how did you handle data quality?"

### 5. `src/train.py` — `train_and_log_classifier()` (line 241)
**What:** Trains one classifier on the train+val set, evaluates on the held-out test set (accuracy, F1, ROC-AUC), and logs everything to MLflow inside a `with mlflow.start_run()` context manager.
**Why revise:** Shows you understand the full ML training loop, how to evaluate models correctly, and what experiment tracking looks like. The `with` block is a clear context manager example.

### 6. `src/train.py` — 3-way time-ordered split (lines 509–520)
**What:** `train_test_split(..., shuffle=False)` called twice — 64% train / 16% val / 20% test, all in chronological order, never shuffled.
**Why revise:** "How did you prevent data leakage?" — this is the direct answer. Know why `shuffle=False` is critical: shuffling would allow future dates into the training set (look-ahead leakage).

### 7. `monitoring/drift.py` — `DriftDetector.check_feature_drift()` (line 50)
**What:** Runs a Kolmogorov-Smirnov (KS) 2-sample test per feature — compares the last 30 days vs the training distribution. Flags drift when p-value < 0.05.
**Why revise:** Shows production ML maturity. Speak-ready explanation: "The KS test checks whether two samples come from the same statistical distribution. A low p-value means they probably don't — the model may have gone stale."

### 8. `monitoring/drift.py` — `DriftDetector.should_retrain()` (line 182)
**What:** Checks three triggers — feature drift, prediction drift (>15% shift in UP proportion), rolling accuracy (<55%) — returns `True` if any one fires.
**Why revise:** Clean decision function showing how to consolidate multiple conditions. Proves you built the system to be production-maintainable, not just functional.

### 9. `api/app.py` — `log_prediction()` + `_safe_float()` (lines 152, 358)
**What:** `log_prediction()` appends one JSON dict to `.jsonl` using `with open(..., "a") as f`. `_safe_float()` wraps `float()` in try/except, returns `None` on failure.
**Why revise:** Two tiny functions covering file I/O with context managers, structured logging, and defensive error handling — three interview favourites in under 25 lines total.

### 10. `config/config.yaml` + `.env` (project root)
**What:** YAML file holds every hyperparameter, path, and monitoring threshold. `.env` holds the API key, loaded by `python-dotenv`.
**Why revise:** "How do you manage config and secrets?" is nearly certain. Know the flow: `.env` → `load_dotenv()` → `os.environ.get("TWELVEDATA_API_KEY")`. And: `config.yaml` → `yaml.safe_load(f)` → `config["training"]["random_seed"]`.

---

> ✅ End of Section 5. Waiting for your next instruction.

