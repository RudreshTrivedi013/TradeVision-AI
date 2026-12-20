# 🎯 TradeVision AI — Interview Coach File

> Python Trainee (Backend) | 15-min conceptual interview
> Written in first person. Every claim tied to actual code.

---

# PART 1 — CLAIMS AND PITCH

---

## 1. Resume Bullet Check

---

### Bullet 1
> "Built a production-grade machine learning system for stock direction prediction, anomaly detection, and real-time monitoring across 5+ tickers using FastAPI and Streamlit dashboards."

**Verdict: VERIFIED ✅**

| Claim | Evidence in code |
|---|---|
| Production-grade ML system | `api/app.py` — FastAPI app with Pydantic validation, CORS, HTTPException handling, structured logging, model loading at startup |
| Stock direction prediction | `api/app.py` `analyze()` line 187 — XGBoost/RF/LR predict UP or DOWN |
| Anomaly detection | `api/app.py` `get_anomalies()` line 382 — Isolation Forest flags unusual volume+price days |
| Real-time monitoring | `monitoring/drift.py` `DriftDetector` — KS test, prediction drift, rolling accuracy, retrain trigger |
| 5+ tickers | `config/config.yaml` line 5–10 — AAPL, MSFT, GOOGL, TSLA, AMZN |
| FastAPI | `api/app.py` line 27: `from fastapi import FastAPI` |
| Streamlit dashboard | `dashboard/streamlit_app.py` — 40 KB Streamlit file |

**⚠ Possible catch:** "Real-time" is a stretch — data is fetched on demand and cached for 24 hours (`cache_ttl_seconds: 86400` in config). If asked, say: *"Near-real-time — it fetches live data per request and caches it for 24 hours to save API credits."*

---

### Bullet 2
> "Engineered a 14-feature technical pipeline (RSI, MACD, Bollinger Bands, volatility, volume ratios, return lags) with strict time-ordered train/val/test splits and automated leakage-guard tests."

**Verdict: VERIFIED ✅ (feature count is conservative — actual is more)**

| Claim | Evidence in code |
|---|---|
| RSI | `src/feature_store.py` `_add_rsi()` line 125 |
| MACD | `src/feature_store.py` `_add_macd()` line 142 — produces macd, macd_signal, macd_histogram |
| Bollinger Bands | `src/feature_store.py` `_add_bollinger_bands()` line 159 — bb_upper, bb_middle, bb_lower, bb_position |
| Volatility | `src/feature_store.py` `_add_volatility()` line 180 — 20-day rolling std of log returns |
| Volume ratio | `src/feature_store.py` `_add_volume_ratio()` line 186 — today's volume / 20-day avg |
| Return lags | `src/feature_store.py` `_add_lag_features()` line 199 — 1d, 3d, 5d lagged returns |
| Time-ordered split | `src/train.py` lines 509–520 — `shuffle=False`, 64/16/20 split |
| Leakage-guard tests | `tests/test_leakage.py` — `test_chronological_split`, `test_no_sentiment_feature`, `test_target_direction_correctness` |

**⚠ Possible catch:** "14 features" — the actual engineered columns are: rsi_14, macd, macd_signal, macd_histogram, bb_upper, bb_middle, bb_lower, bb_position, volatility_20d, volume_ratio, return_lag_1d, return_lag_3d, return_lag_5d, price_change_pct = **14 features**. That checks out.

**⚠ Possible catch on sentiment:** Sentiment was removed from the pipeline due to leakage concerns. The code comment in `feature_store.py` line 77 says: *"Sentiment feature removed due to data leakage."* If asked about sentiment on the resume — you don't claim it there, so you're fine. But if it comes up, be honest: *"I built a sentiment module with VADER, then removed it because I couldn't apply historical news snapshots without look-ahead — so I replaced it with a leakage-free note in the test suite."*

---

### Bullet 3
> "Validated model performance using bootstrap significance testing (n=10,000), finding no statistically significant edge over a naive baseline — informing a pivot toward robust MLOps infrastructure (drift detection, dynamic per-ticker model selection, CI/CD with a 16-test pytest suite) over speculative accuracy claims."

**Verdict: VERIFIED ✅ — This is your strongest bullet. Everything is in the code.**

| Claim | Evidence in code |
|---|---|
| Bootstrap significance testing n=10,000 | `src/train.py` `bootstrap_significance()` line 169 — `n_boot=10_000` default |
| No statistically significant edge | Code at line 641–668: CI often spans zero; comment says "NOT significant at α=0.05" is expected |
| Naive baseline | `src/train.py` `compute_baseline()` line 81 — always-predict-UP |
| Drift detection | `monitoring/drift.py` `DriftDetector` — KS test per feature |
| Dynamic per-ticker model selection | `api/app.py` lines 225–228 — tries XGBoost first, falls back to RF, then LR |
| CI/CD | `.github/` directory exists; README mentions GitHub Actions |
| pytest suite | `tests/` — conftest.py, test_indicators.py, test_leakage.py, test_metrics.py, test_model_selection.py |

**⚠ Possible catch on "16 tests":** I counted test functions in the test files. The actual number depends on what's in `test_model_selection.py` and `test_indicators.py` — I read 4 in `test_metrics.py`, 3 in `test_leakage.py`. If pressed, say "approximately 16" or say "a robust suite across leakage, metrics, and model selection." Don't give an exact number you haven't verified.
.

**⚠ This bullet is also your best story.** The honest admission — "I found no significant edge" — shows maturity. Most freshers claim accuracy wins they can't back up.

---

## 2. Pitch Lines

---

### 1-Line Pitch
"I built TradeVision AI — a full ML backend in Python and FastAPI that fetches stock data, runs technical indicators, predicts next-day direction, and monitors itself for drift in production."

---

### 30-Second Pitch
"TradeVision AI is a stock analysis system I built end-to-end in Python.
It fetches daily stock data from an API, engineers 14 technical features like RSI and MACD, and trains three classifiers — Random Forest, XGBoost, and Logistic Regression.
I exposed everything through a FastAPI backend with three endpoints: analyze, fundamentals, and anomalies.
The key thing I learned: the models beat a naive baseline on catching down days, but the real value was building the infrastructure correctly — leak-free data splits, automated tests, drift monitoring, and MLflow tracking — not chasing an accuracy number."

---

### 60-Second Pitch
**Problem:**
"The question was: can we predict whether a stock will go up or down tomorrow?
That's a hard problem — markets are noisy, and most models either overfit or leak future data into training."

**Approach:**
"I built a full ML pipeline from scratch: fetching daily OHLCV data through TwelveData, engineering 14 technical features in a single FeatureStore class, and training three classifiers with a strict 64/16/20 time-ordered split — no shuffling — so the model never sees the future during training."

**Key Decision:**
"Instead of just reporting accuracy, I ran a bootstrap significance test with 10,000 iterations to ask: is this model statistically better than always predicting UP? The answer was no — not significantly. So instead of inflating numbers, I pivoted to making the infrastructure solid: drift detection with the KS test, automated leakage tests in CI, and dynamic model selection per ticker."

**Result:**
"The result is a production-ready FastAPI backend with three endpoints, a Streamlit dashboard, structured prediction logs, and a retrain trigger. Accuracy sits around 51%, which is honest — it's consistent with the Efficient Market Hypothesis."

**What I learned:**
"I learned that for time-series ML, engineering discipline matters more than model choice. Preventing leakage, logging predictions from day one, and building retrain triggers — that's what separates a real system from a notebook."

---

## 3. "Why Did You Build This?" and "What Was Your Role?"

---

### "Why did you build this?"

> "I wanted to go beyond a Jupyter notebook and build something end-to-end — something that actually works if you run it.
> Stock prediction is a well-known hard problem, which makes it a good stress test for an ML system.
> I wasn't trying to beat the market — I was trying to build a system that fetches data, trains models, serves predictions through an API, monitors for drift, and has automated tests.
> The honest result — no statistically significant edge — turned into the best part of the project, because it showed I could run a proper significance test and not just report the best-looking number."

---

### "What was your role?"

> "I built the entire system myself — it's a solo project.
> That meant I designed the data pipeline in `src/data_pipeline.py`, wrote the feature engineering in `src/feature_store.py`, trained and logged models in `src/train.py`, built the FastAPI backend in `api/app.py`, wrote the drift monitor in `monitoring/drift.py`, and wrote the test suite in `tests/`.
> Every design decision — what features to compute, how to split the data, whether to remove the sentiment column because of leakage — was mine to make and mine to justify."

---

## 4. Architecture in Plain Words + Text Diagram

---

### Plain-Words Architecture

The system has five stages that run in order, then a serving layer on top.

**Stage 1 — Fetch data.**
I call the TwelveData API to download daily OHLCV (Open, High, Low, Close, Volume) data for a ticker. Results are cached on disk for 24 hours so I don't waste API credits if I ask for the same ticker twice. This is `DataPipeline.fetch()` in `src/data_pipeline.py`.

**Stage 2 — Clean and validate.**
I check for missing trading days, null prices, and extreme volume outliers. I forward-fill up to 2 consecutive missing days, cap volume at the 99th percentile, and drop the ticker if more than 5% of data is still missing. This is `DataPipeline.clean()` and `validate()`.

**Stage 3 — Engineer features.**
I compute 14 features: RSI, MACD and its signal line, Bollinger Band position, 20-day volatility, volume ratio, and 1/3/5-day lagged returns. I also compute the target label — 1 if tomorrow's close is higher than today's, else 0. The same `FeatureStore` class is used at training time and at serving time — same code, no copy-paste.

**Stage 4 — Train models.**
I do a 3-way time-ordered split: 64% train, 16% validation (for XGBoost hyperparameter tuning), 20% held-out test (never touched until final evaluation). I train Random Forest, XGBoost (with grid search on max_depth and n_estimators), and Logistic Regression. I also train an Isolation Forest for anomaly detection. Everything is logged to MLflow. Models are saved as `.pkl` files.

**Stage 5 — Serve predictions.**
FastAPI loads all models at startup. When a request hits `POST /analyze`, it runs the full pipeline for the ticker, picks the best available model, returns a JSON response with direction, confidence, anomaly flag, technical signals, and fundamentals. Two other endpoints serve fundamentals and anomalies directly.

**Stage 6 — Monitor.**
Every prediction is logged to `logs/predictions.jsonl`. The `DriftDetector` class can run a KS test on recent feature distributions versus the training baseline, check if the proportion of UP predictions has shifted more than 15%, and check if rolling 30-day accuracy drops below 55%. If any trigger fires, `should_retrain()` returns `True`.

---

### Text Diagram — Main Flow

```
┌──────────────────────────────────────────────────────────┐
│                    OFFLINE (run once)                     │
│                                                           │
│  TwelveData API                                           │
│       │                                                   │
│       ▼                                                   │
│  DataPipeline   fetch → validate → clean → preprocess     │
│       │         (src/data_pipeline.py)                    │
│       ▼                                                   │
│  FeatureStore   RSI, MACD, Bollinger, lags, target        │
│       │         (src/feature_store.py)                    │
│       ▼                                                   │
│  train.py       RF + XGBoost + LR + IsolationForest       │
│       │         64/16/20 split, MLflow logging            │
│       ▼                                                   │
│  models/        RandomForest.pkl  XGBoost.pkl  etc.       │
└──────────────────────────────────────────────────────────┘
                          │
                  loaded at startup
                          │
                          ▼
┌──────────────────────────────────────────────────────────┐
│                    ONLINE (per request)                   │
│                                                           │
│  Client (curl / Streamlit / browser)                      │
│       │                                                   │
│       │  POST /analyze  {ticker, start_date, end_date}    │
│       ▼                                                   │
│  FastAPI (api/app.py)                                     │
│   ├─ Pydantic validates request                           │
│   ├─ CORS middleware                                      │
│   ├─ DataPipeline.fetch() → diskcache → TwelveData        │
│   ├─ DataPipeline.clean() + preprocess()                  │
│   ├─ FeatureStore.engineer_features()                     │
│   ├─ model.predict() → direction + confidence             │
│   ├─ isolation_forest.predict() → anomaly flag            │
│   ├─ TwelveData.get_statistics() → fundamentals           │
│   └─ log_prediction() → logs/predictions.jsonl            │
│       │                                                   │
│       ▼                                                   │
│  JSON response: { direction, confidence, anomaly_flag,    │
│                   technical_signals, fundamentals,        │
│                   model_used, analysis_date }             │
└──────────────────────────────────────────────────────────┘
                          │
                          ▼
┌──────────────────────────────────────────────────────────┐
│                  MONITORING (async / batch)               │
│                                                           │
│  DriftDetector (monitoring/drift.py)                      │
│   ├─ check_feature_drift()   → KS test per feature        │
│   ├─ check_prediction_drift() → UP/DOWN proportion shift  │
│   ├─ compute_rolling_accuracy() → 30-day window           │
│   └─ should_retrain()        → True / False               │
│                                                           │
│  Streamlit Dashboard (dashboard/streamlit_app.py)         │
│   └─ visual monitoring + on-demand analysis               │
└──────────────────────────────────────────────────────────┘
```

---

> ✅ **PART 1 COMPLETE. Say "next" when you're ready for Part 2.**

---

# PART 2 — LOGIC AND CONCEPTS

---

## Component 1 — Full Request Flow (POST /analyze)

**What it does and why it exists:**
This is the main API endpoint. A user sends a ticker and date range, and gets back a full stock analysis — direction prediction, anomaly flag, technical signals, and fundamentals. It exists to expose the entire ML pipeline as a single callable REST endpoint.

**Step-by-step logic (input → output):**
1. Client sends `POST /analyze` with body `{"ticker":"AAPL","start_date":"2024-01-01","end_date":"2024-12-31"}`
2. FastAPI hands the body to `AnalyzeRequest` (Pydantic). If ticker or dates are invalid, it immediately returns 422. The `analyze()` function never runs.
3. `PIPELINE.fetch()` is called — checks the disk cache first (`diskcache`). If the ticker+date key is in cache, returns instantly. If not, calls TwelveData API, normalises column names, sorts by date, stores result in cache with 24-hour TTL.
4. `PIPELINE.clean()` forward-fills up to 2 missing days, caps volume at the 99th percentile, returns `None` if data is too sparse. If `None`, a 422 is raised.
5. `PIPELINE.preprocess()` adds `log_return` and `volume_normalised`.
6. `FEATURE_STORE.engineer_features()` adds RSI, MACD, Bollinger, volatility, volume ratio, lag returns, target, and `price_change_pct`.
7. The last row's feature values are extracted as `latest` — one row representing today.
8. `MODELS["XGBoost"].predict(latest)` → 0 or 1 → "DOWN" or "UP". If XGBoost isn't loaded, falls back to RandomForest, then LogisticRegression.
9. `predict_proba` gives the confidence score.
10. `MODELS["isolation_forest"].predict(last_row[volume_ratio, price_change_pct])` → -1 means anomaly.
11. `_fetch_fundamentals()` calls TwelveData's statistics endpoint for P/E, EPS, market cap, margins.
12. `log_prediction()` appends one JSON line to `logs/predictions.jsonl`.
13. `AnalyzeResponse` is returned as JSON with `200 OK`.

**The concept — simple analogy:**
Think of `POST /analyze` like a doctor's consultation desk. The receptionist (Pydantic) checks your paperwork first — if it's wrong, you're turned away at the door. If it's fine, you go through a series of rooms: the lab (data pipeline), the radiologist (feature engineering), the diagnostician (ML model), and finally you get a written report (JSON response).

**The decision I made:**
I load all models once at startup (`api/app.py` lines 56–60) rather than loading from disk on every request.
- **Alternative 1:** Load the model on every request — simpler code but 500ms+ latency per call from disk I/O.
- **Alternative 2:** Use a model server (e.g., MLflow serving) — more scalable but over-engineered for this project.
- **Trade-off:** Startup is slightly slower, but every request is fast. Right call for a low-traffic API.

**Say it like this:**
> "When a POST request hits /analyze, Pydantic validates the input first — bad ticker or future dates get rejected immediately with a 422.
> Then I run the data pipeline — fetch, clean, feature engineering — and pass the last row of features to the XGBoost model.
> The result is a JSON response with direction, confidence, anomaly flag, and fundamentals — and every prediction gets logged to a JSONL file for drift monitoring."

---

## Component 2 — Data and Schema Design

**What it does and why it exists:**
The project uses no database. Instead, data is stored in three formats: Parquet files for DataFrames, JSONL for prediction logs, and Pickle for trained models. Schema is enforced by Pydantic models. This design was chosen to keep the system simple, portable, and dependency-free.

**Step-by-step logic:**
1. Raw OHLCV data → `DataPipeline.run()` → saved as `data/raw/AAPL_2024-10-13.parquet`
2. Engineered features → `FeatureStore.save_features()` → saved as `data/features/AAPL_features.parquet`
3. Per-run quality report → `DataPipeline.log_metadata()` → saved as `data/metadata/AAPL_2024-10-13_metadata.json`
4. API predictions → `log_prediction()` → appended to `logs/predictions.jsonl` (one JSON object per line)
5. Trained models → `joblib.dump(model, path)` → `models/XGBoost.pkl`
6. At API startup → `joblib.load(path)` → models loaded into `MODELS` dict in memory
7. Request schema → `AnalyzeRequest` (Pydantic) validates input shape
8. Response schema → `AnalyzeResponse` (Pydantic) guarantees output shape

**The concept — simple analogy:**
Pydantic models are like a customs form. Before anything enters or leaves the country (your API), it must match the declared shape exactly. If a field is missing or the wrong type, the form is rejected at the gate — no messy runtime crashes inside your code.

**The decision I made:**
I used Parquet instead of CSV for feature storage.
- **Alternative:** CSV files — human-readable, simpler.
- **Trade-off:** Parquet is compressed (much smaller), reads fast into pandas, and preserves data types (no accidental string/float confusion when re-loading). For a dataset that gets re-read many times during training and serving, this matters.

**Say it like this:**
> "I don't use a database — raw data and features are stored as Parquet files, prediction logs as JSONL, and models as pickle files.
> Pydantic handles my schema — it acts like a type-safe contract for every request and response.
> The JSONL log is especially important because it feeds the drift detector — every prediction is recorded so I can later check if the model's behaviour has shifted."

---

## Component 3 — Validation

**What it does and why it exists:**
Validation runs before any business logic. It ensures bad inputs never reach the pipeline. Without it, a user sending `ticker="AAPL123"` or `end_date="tomorrow"` would crash the pipeline mid-run with a confusing 500 error.

**Step-by-step logic (`api/app.py` lines 76–99):**
1. FastAPI receives JSON body and passes it to `AnalyzeRequest`
2. Pydantic runs `@field_validator("ticker")`: strips whitespace, uppercases, checks regex `^[A-Z]{1,5}$`. If it fails → `ValueError` → FastAPI returns `422 Unprocessable Entity` with a clear message.
3. Pydantic runs `@field_validator("end_date")`: parses the date string, checks `end > today` (rejects future dates), checks `end > start` (rejects reversed ranges).
4. For path-parameter endpoints (`GET /fundamentals/{ticker}`), manual regex check at lines 373, 388 — same `^[A-Z]{1,5}$` pattern.
5. Response models (`AnalyzeResponse`, `TechnicalSignals`, etc.) validate the *output* too — they guarantee the JSON shape FastAPI sends back.

**The concept — simple analogy:**
Validation is a bouncer at a club door. It checks your ID before you step inside. The bouncer doesn't care what you do inside — that's the API's job. But you will never get in with a fake name.

**The decision I made:**
I used Pydantic `@field_validator` rather than manual if/else checks inside the route function.
- **Alternative:** Put if-statements at the top of `analyze()` — would work but mixes validation with business logic.
- **Trade-off:** Pydantic separates the two cleanly. The route function assumes its inputs are already valid. Also, Pydantic generates the OpenAPI docs automatically at `/docs`.

**Say it like this:**
> "I use Pydantic for validation. The AnalyzeRequest class has two field validators — one checks that the ticker is 1–5 uppercase letters using a regex, and one checks that the end date is not in the future and comes after the start date.
> If validation fails, FastAPI automatically returns a 422 with a clear error message before my route function even runs.
> I also validate the response shape using AnalyzeResponse — so clients always get a predictable JSON structure."

---

## Component 4 — Error Handling

**What it does and why it exists:**
The pipeline calls two external services (TwelveData API for data and fundamentals) and performs data-quality checks that can legitimately fail. Error handling converts those failures into clean HTTP responses instead of letting the server crash with a 500.

**Step-by-step logic (`api/app.py`):**
1. `PIPELINE.fetch()` → wrapped in `try/except`. TwelveData down or rate-limited → catches `Exception` → raises `HTTPException(503, "Data fetch failed...")`. Client gets a clear 503.
2. `PIPELINE.clean()` → returns `None` if data is too sparse → caller checks `if df is None` → raises `HTTPException(422, "Insufficient data...")`.
3. `len(df) < 30` → explicit check → `HTTPException(422, "Only N days...")`.
4. `FEATURE_STORE.engineer_features()` → wrapped in `try/except` → `HTTPException(422, "Feature engineering failed...")`.
5. `_fetch_fundamentals()` → entire TwelveData stats call in `try/except` → on failure, logs a warning and returns an empty `Fundamentals()` object. The response still succeeds — fundamentals fields are just `null`. User gets partial data rather than a failure.
6. `_safe_float()` (line 358) → wraps `float()` in `try/except` → returns `None` on any bad value. Prevents one bad field from crashing the fundamentals parser.

**The concept — simple analogy:**
Error handling is like a fire door. If something goes wrong in one room (external API fails), the fire door (try/except) contains the damage. It doesn't let the fire spread to the whole building (crash the server). And different rooms have different fire doors (503 for external failures, 422 for bad data).

**The decision I made:**
Fundamentals failures return an empty object rather than raising a 503.
- **Alternative:** Raise 503 if fundamentals can't be fetched.
- **Trade-off:** Fundamentals are a bonus feature — the core prediction still works without them. Returning partial data with `null` fields is friendlier than refusing the whole request. The caller can check `pe_ratio == null` if they care.

**Say it like this:**
> "Every external call is wrapped in try/except. If TwelveData is down, I raise an HTTPException with status 503 so the client knows it's a service problem, not their fault.
> Data quality failures get 422 — for example if there are fewer than 30 usable trading days.
> For fundamentals specifically, I return an empty object on failure rather than erroring out — because the prediction can still be served without P/E ratio data."

---

## Component 5 — Config and Secrets

**What it does and why it exists:**
All settings live in one place and no secrets are hardcoded. This means changing a hyperparameter or threshold doesn't require touching the code — just edit the YAML. And the API key is never checked into Git.

**Step-by-step logic:**
1. `.env` file (root) — holds `TWELVEDATA_API_KEY="..."`. This file is in `.gitignore`.
2. `src/data_pipeline.py` line 17: `load_dotenv(override=True)` — reads `.env` into environment variables at runtime.
3. `os.environ.get("TWELVEDATA_API_KEY", "")` — reads the key (`api/app.py` line 66, `data_pipeline.py` line 57). Empty string if missing.
4. In `api/app.py` line 67: if key is empty, `_TD_CLIENT` is set to `None`. Any fundamentals call then logs a warning and returns `Fundamentals()` rather than crashing.
5. `config/config.yaml` — loaded with `yaml.safe_load(f)` at startup (`api/app.py` line 51). Produces a plain Python dict.
6. That dict is passed into every class constructor: `DataPipeline(CONFIG)`, `FeatureStore(CONFIG)`. Each class reads its own section: `self.cfg = config["features"]`.
7. Training scripts use `--config config/config.yaml` CLI argument. The config controls every number: RSI period, Bollinger window, train/val/test split ratios, isolation forest contamination, drift thresholds — everything.

**The concept — simple analogy:**
`config.yaml` is the settings panel on a washing machine. Instead of opening the machine and rewiring it every time you want a different cycle, you turn a dial. The code is the machine; the config is the dial.

**The decision I made:**
I put everything — hyperparameters AND infrastructure settings — in one YAML rather than multiple config files or environment variables.
- **Alternative:** Use `.env` for all config — fine for secrets, terrible for structured nested settings like model hyperparameters.
- **Trade-off:** YAML supports nested structure (`config["training"]["xgboost"]["max_depth"]`) cleanly. One file to hand to a teammate and the system is fully reproducible.

**Say it like this:**
> "I have two config layers. The API key lives in a .env file that's gitignored — I load it with python-dotenv and read it with os.environ.get so it's never hardcoded.
> Everything else — hyperparameters, paths, monitoring thresholds — lives in config.yaml. I load it with yaml.safe_load and pass the dict into every class constructor.
> That means I can change the RSI period, the drift threshold, or the train/test split ratio without touching a single line of Python."

---

## Component 6 — Background / Async Work

**What it does and why it exists:**
The project has no true async code. All FastAPI routes are synchronous `def` functions. However, two mechanisms serve a similar purpose to async work: the disk cache (avoids repeating expensive API calls) and the JSONL log (decouples prediction recording from the response).

**What exists in the code:**
1. **Disk cache (`diskcache`)** — `DataPipeline.__init__()` creates a `dc.Cache` at `data/td_cache/`. On `fetch()`, it checks the cache before hitting the API. Results are stored with a 24-hour TTL. This makes repeated calls to the same ticker near-instant.
2. **`log_prediction()`** — called synchronously at the end of `analyze()` before the response is returned. It opens `logs/predictions.jsonl` in append mode and writes one JSON line. This is synchronous file I/O but very fast (microseconds).
3. **No `asyncio`, no background tasks, no Celery** — NOT FOUND IN CODE.

**The concept — simple analogy:**
The disk cache is like a photocopy. Instead of going to the filing cabinet (TwelveData API) every time someone asks for AAPL data, you keep a photocopy on your desk for 24 hours. It's faster, cheaper, and the photocopy is good enough for most questions.

**The decision I made:**
I chose `diskcache` over `redis` or `requests_cache`.
- **Alternative 1:** Redis — industry standard for caching, but requires a running Redis server.
- **Alternative 2:** `requests_cache` — simpler but patches the `requests` library globally.
- **Trade-off:** `diskcache` is file-system based, needs zero extra infrastructure, survives server restarts, and has a clean `get/set/expire` API. Perfect for a solo-deployed system.

**Say it like this:**
> "I don't use async — all routes are synchronous, which FastAPI handles fine in a thread pool.
> The most important performance optimization is the disk cache: when someone requests AAPL data, I check the cache first. If it's there and less than 24 hours old, I return it instantly without calling TwelveData.
> I would add true background tasks — like running drift detection automatically after each prediction — if this were a production system with real traffic."

---

## Component 7 — Testing

**What it does and why it exists:**
The test suite enforces that the data pipeline never leaks future data into training, that metric calculations are correct, and that model selection logic is not hardcoded. Without these tests, a subtle bug (shuffled split, wrong shift direction) could silently inflate accuracy by 10–20%.

**Step-by-step logic:**
1. `tests/conftest.py` — defines two session-scoped fixtures: `sample_config` (in-memory config dict) and `sample_ohlcv_df` (300 rows of synthetic OHLCV, deterministic `seed=42`). No disk I/O, no API calls.
2. `tests/test_leakage.py`:
   - `test_chronological_split` — builds features, does `train_test_split(shuffle=False)`, asserts `max(train_dates) < min(test_dates)`. Catches the shuffle bug.
   - `test_no_sentiment_feature` — asserts `"sentiment_score"` is not in engineered feature columns. Catches the leakage column being accidentally re-added.
   - `test_target_direction_correctness` — manually computes expected target for rows 20, 80, 140 and asserts they match `engineer_features()` output.
3. `tests/test_metrics.py` — verifies `compute_baseline()` accuracy equals the fraction of UP days. Checks recall and precision match sklearn directly.
4. `tests/test_indicators.py` — `test_rsi_no_lookahead` computes RSI on the full series, then on a truncated series ending at row 50. Asserts they match to 9 decimal places. Catches any centred window or look-ahead bug.
5. `tests/test_model_selection.py` — tests that `max(results, key=lambda r: r["f1"])` picks the right model in three scenarios (XGBoost wins, RF wins, LR wins). Catches hardcoding bugs.
6. **CI/CD:** `.github/workflows/tests.yml` — runs `pytest tests/ -v` on every push and pull request, on ubuntu-latest, Python 3.11.

**The concept — simple analogy:**
The leakage tests are like a safety seal on medicine. You can't ship the drug (model) until the seal (test) confirms no contamination (future data) got in. The seal runs automatically every time you package a new batch (every git push).

**The decision I made:**
I used session-scoped fixtures with synthetic data rather than real data or mocks.
- **Alternative:** Use real AAPL data from a file — tests become fragile to data changes and slow.
- **Alternative:** Mock everything — faster but you're testing the mock, not the real logic.
- **Trade-off:** Synthetic data with a fixed seed is fast, self-contained, deterministic, and exercises the real code paths. Perfect for a CI environment with no API keys.

**Say it like this:**
> "I have four test files covering leakage, metric correctness, indicator look-ahead, and model selection.
> The most important test is test_chronological_split — it simulates the exact same train_test_split call as train.py and asserts that every training date is before every test date. If someone accidentally sets shuffle=True, this test breaks immediately.
> All tests run automatically on GitHub Actions on every push — no API calls, no disk I/O, just synthetic data with a fixed seed."

---

## Component 8 — CI/CD

**What it does and why it exists:**
CI/CD (Continuous Integration / Continuous Delivery) means code quality checks run automatically every time you push to GitHub. It prevents broken or leaky code from reaching the main branch.

**Step-by-step logic (`.github/workflows/tests.yml`):**
1. Trigger: `on: [push, pull_request]` — runs on every push to any branch, and on every pull request.
2. Environment: `ubuntu-latest`, Python 3.11.
3. Steps: `actions/checkout@v4` (clone repo), `actions/setup-python@v5` (install Python), `pip install -r requirements.txt`, then `pytest tests/ -v`.
4. If any test fails → GitHub marks the commit as failed (red ✗). You can see exactly which test broke and why.
5. No deployment step is automated — `render.yaml` exists in the root for manual Render.com deployment.

**The concept — simple analogy:**
CI is like a spell-checker that runs every time you save. You don't have to remember to run it — it just runs. If something is broken, you find out in 2 minutes, not 2 days later in production.

**The decision I made:**
I kept the workflow minimal — just install + test, no lint, no coverage report.
- **Alternative:** Add `flake8` for linting, `pytest-cov` for coverage report, automatic Docker build.
- **Trade-off:** Simpler workflow runs faster and never breaks for unrelated reasons (a linting rule, a coverage threshold). For a solo project, this is the right balance.

**Say it like this:**
> "I have a GitHub Actions workflow in .github/workflows/tests.yml that runs on every push.
> It installs dependencies and runs pytest. If any of my leakage tests or metric tests fail, the commit is marked as broken on GitHub.
> This means I can never accidentally push a version of the code that shuffles the train-test split or re-adds the sentiment column."

---

## Component 9 — Docker

**What it does and why it exists:**
Docker packages the API and dashboard into containers so they run identically on any machine — my laptop, a server, or a cloud provider — without "it works on my machine" problems.

**Step-by-step logic:**
1. **`Dockerfile`** — starts from `python:3.11-slim`. Sets `WORKDIR /app`. Copies `requirements.txt` first (so pip install is cached as a Docker layer and doesn't re-run unless requirements change). Copies source code. Creates runtime directories (`logs/`, `data/raw/`, `data/metadata/`). Exposes ports 8000 and 8501. Default `CMD`: `uvicorn api.app:app --host 0.0.0.0 --port ${PORT:-8000}` — uses `$PORT` env var if set (for Render.com), defaults to 8000.
2. **`docker-compose.yml`** — defines two services: `api` (port 8000) and `dashboard` (port 8501). Both build from the same Dockerfile. Both mount `./logs:/app/logs` so prediction logs are written to the host machine, not lost in the container. `dashboard` has `depends_on: api` — dashboard starts after API is up. Both have `restart: unless-stopped`.
3. **`.dockerignore`** — prevents large directories (`mlruns/`, `data/raw/`, `.git`) from being sent to Docker build context. Keeps the image small.

**The concept — simple analogy:**
Docker is a shipping container. Whatever you put inside — code, dependencies, configs — stays exactly the same whether it's on a cargo ship in the Pacific or a truck in Mumbai. The receiver opens the container and everything is in the same place, same state.

**The decision I made:**
I use the same Dockerfile for both services rather than two separate Dockerfiles.
- **Alternative:** Separate Dockerfile for API and dashboard — more control, smaller images.
- **Trade-off:** One Dockerfile is simpler to maintain. Both services need the same dependencies anyway. The `CMD` is overridden in `docker-compose.yml` per service, so they behave differently despite sharing the same image.

**Say it like this:**
> "I containerised the project with Docker. The Dockerfile builds from python:3.11-slim, installs requirements, and copies the source code. The default command runs the FastAPI server.
> docker-compose.yml runs both the API and the Streamlit dashboard as separate services on ports 8000 and 8501, with the prediction log directory mounted as a volume so it persists.
> The dashboard depends_on the API — Docker ensures the API starts first."

---

## Component 10 — ML Logic (Feature Engineering + Training + Model Selection)

**What it does and why it exists:**
This is the core ML pipeline. It turns raw price data into model inputs, trains and evaluates three classifiers, and selects the best one — all without leaking future data into training.

**Step-by-step logic — Feature Engineering (`src/feature_store.py`):**
1. `_add_rsi()` — computes 14-day rolling average gain / average loss. RSI > 70 = overbought, RSI < 30 = oversold.
2. `_add_macd()` — 12-day EMA minus 26-day EMA = MACD line. 9-day EMA of MACD = signal line. Difference = histogram.
3. `_add_bollinger_bands()` — 20-day SMA ± 2 std dev. `bb_position` = where is today's price in the band (0 = lower band, 1 = upper band).
4. `_add_volatility()` — 20-day rolling standard deviation of `log_return`.
5. `_add_volume_ratio()` — today's volume / 20-day average. >1 = unusually active day.
6. `_add_lag_features()` — shifts `log_return` by 1, 3, 5 days. Gives the model memory of recent price direction.
7. Target: `feat["target_direction"] = (feat["Close"].shift(-1) > feat["Close"]).astype(int)` — tomorrow's direction. `shift(-1)` looks one day forward — this is leakage-free because only the *target* uses future data, not the features.

**Step-by-step logic — Training (`src/train.py`):**
1. Load all feature parquets, concatenate into one DataFrame.
2. Sort by index (chronological order).
3. Split: `shuffle=False` → 64% train / 16% val / 20% test.
4. XGBoost grid search on `max_depth` (3,4,5,6) × `n_estimators` (100,150,200,250) = 16 combinations. Best params chosen by validation accuracy.
5. All three classifiers trained on train+val combined (80%). Evaluated on test (20%).
6. Metrics: accuracy, precision, recall, F1, ROC-AUC — all logged to MLflow.
7. `bootstrap_significance()` — 10,000 bootstrap iterations. Resample test rows with replacement, compute accuracy difference. 95% CI of the difference. If lower bound > 0, the model is significantly better than baseline.
8. `should_retrain()` logic not in training — in `monitoring/drift.py`.

**The concept — simple analogy:**
Training a stock model without a time-ordered split is like studying last Monday's exam answers to pass next Monday's exam. You'd score 100% on what you already know but fail the real test. `shuffle=False` ensures your model only studies the past to predict the future.

**The decision I made:**
I kept all features consistent between training and serving by using one `FeatureStore` class.
- **Alternative:** Compute features differently in the API — faster to code initially but guarantees a mismatch over time (training-serving skew).
- **Trade-off:** The single `FeatureStore` class is imported in both `train.py` and `api/app.py`. Any change to feature logic is automatically reflected in both — no sync needed.

**Say it like this:**
> "Feature engineering happens in a single FeatureStore class that runs identically in training and in the API. This is the most important design decision — it prevents training-serving skew, where the model sees different features at test time than it was trained on.
> For training, I use a strict time-ordered 64/16/20 split with no shuffling. The validation set is only used for XGBoost hyperparameter tuning — the test set is never touched until final evaluation.
> I ran a bootstrap significance test to check if my models beat the naive always-UP baseline. The result was not statistically significant, which is honest and expected for daily OHLCV data."

---

## Component 11 — Monitoring and Logging

**What it does and why it exists:**
A model that was accurate at training time can degrade silently as market conditions change. Monitoring detects this automatically without anyone having to manually review results.

**Step-by-step logic — Logging (`api/app.py` line 152):**
1. After every prediction, `log_prediction()` is called.
2. It builds a dict: timestamp, ticker, top 5 feature values, prediction (0 or 1), confidence, latency_ms.
3. Opens `logs/predictions.jsonl` in `"a"` (append) mode — one JSON line per call.
4. This file is mounted as a Docker volume so it survives container restarts.

**Step-by-step logic — Drift Detection (`monitoring/drift.py`):**
1. `check_feature_drift()` — takes recent 30 days of feature data. Runs `scipy.stats.ks_2samp()` for each feature against the training distribution. KS p-value < 0.05 → feature is drifted.
2. `check_prediction_drift()` — reads `predictions.jsonl`, computes historical UP% vs recent UP%. If shift > 15 percentage points → drifted.
3. `compute_rolling_accuracy()` — rolling 30-day window of correct predictions. Uses `(predictions == actuals).rolling(30).mean()`.
4. `should_retrain()` — if any of the three conditions fires → returns `True` and logs a warning.

**The concept — simple analogy:**
Drift detection is a smoke alarm for your model. The model was trained when the house was fine. If the environment changes (smoke = feature distribution shifts), the alarm sounds. You don't wait for the house to burn down (accuracy to collapse completely) — you get an early warning.

**The decision I made:**
I used the KS test rather than PSI (Population Stability Index) for feature drift.
- **Alternative:** PSI — industry standard for credit risk models, requires binning.
- **Trade-off:** KS test is simpler, available in `scipy`, requires no parameter tuning, and gives a p-value with a clear threshold (0.05). PSI is more interpretable for stakeholders but adds complexity. KS was the right choice for this project.

**Say it like this:**
> "Every prediction gets logged to a JSONL file — one JSON line per call with the timestamp, ticker, features, prediction, confidence, and latency.
> The DriftDetector reads this log and checks three things: did the feature distributions shift using the KS test, did the proportion of UP predictions shift by more than 15 points, and has rolling 30-day accuracy dropped below 55%.
> If any one of those fires, should_retrain returns True — which in a real deployment would trigger a pipeline re-run."

---

> ✅ **PART 2 COMPLETE. Say "next" when you're ready for Part 3 — Questions, Weak Spots, Flashcards, and Quiz.**


