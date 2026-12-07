# PowerPredict — run in this order

Follow this file from top to bottom on a new machine. The other `README.md` is unchanged; this copy is the execution order.

Two different data sources show up in the UI. They are started by different commands.

| Source | How it gets into the app | Badge in the UI |
| --- | --- | --- |
| BDG2 historical electricity (2016–2017, three Hog education buildings) | Steps 6–8, then models in steps 9–12 | **BDG2 archive** (`data_origin=historical`) |
| Fake “current” sensors for the viva | Step 13 only | **Simulated IoT** (`data_origin=simulated_iot`) |

The API never trains models and never downloads BDG2. Every number on the dashboard comes from a command below. Until that command has been run on **this** PC, the matching page stays empty. Phase 2 and Phase 3 code is already in the repo. The CSVs, parquet files, and model files are gitignored, so they are not in the checkout. `docs/PHASE2_DATA.md` describes a run from 23 Aug 2026; those files are not on this machine.

Use the **same** `DATABASE_URL` in every terminal (API, ingest, train, anomalies, simulator). The steps below use the SQLite file so Docker is not required.

---

## Step 1 — Environment file (once)

**Why:** the API will not start without a JWT secret, an admin login, and an allowed frontend origin.

```powershell
cd E:\PowerPredict
copy .env.example .env
```

Edit `.env`:

- `JWT_SECRET` — 32 or more characters
- `SEED_ADMIN_EMAIL` / `SEED_ADMIN_PASSWORD` — what you type on the login page
- `ALLOWED_ORIGINS=http://localhost:5173,http://127.0.0.1:5173`
- SQLite, no Docker:

```env
DATABASE_URL=sqlite:///E:/PowerPredict/powerpredict-dev.sqlite3
MQTT_ENABLED=false
```

**UI:** nothing yet. Do not commit `.env`.

---

## Step 2 — Python environment (once)

**Why:** one venv holds the API, the data pipeline, training, SHAP, anomalies, and the IoT simulator.

```powershell
cd E:\PowerPredict
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r backend\requirements.txt -r ml\requirements.txt -r iot\requirements.txt
```

After this, call `python` from the activated venv (or `E:\PowerPredict\.venv\Scripts\python.exe`). `py -3.11` can ignore the venv. If Windows blocks `uvicorn.exe`, use `python -m uvicorn`.

**UI:** nothing yet.

---

## Step 3 — Frontend packages (once)

**Why:** installs React, Vite, and the chart library.

```powershell
cd E:\PowerPredict\frontend
npm install
```

**UI:** nothing yet. Leave this terminal; the next steps use other terminals.

---

## Step 4 — Start the API (leave it running)

**Why:** the website only talks to FastAPI. On startup the API creates the SQLite tables and inserts the admin user from `SEED_ADMIN_*`.

```powershell
cd E:\PowerPredict\backend
$env:DATABASE_URL = "sqlite:///E:/PowerPredict/powerpredict-dev.sqlite3"
E:\PowerPredict\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Check http://127.0.0.1:8000/health — it should answer.

**UI:** none of the charts have data yet. Login will work once step 5 is up. Health is public; every other route needs the token from login.

---

## Step 5 — Start the website (leave it running)

**Why:** this is the dashboard you present.

```powershell
cd E:\PowerPredict\frontend
npm run dev
```

Open http://127.0.0.1:5173 and sign in with `SEED_ADMIN_EMAIL` / `SEED_ADMIN_PASSWORD`.

**UI right now:** you can move between pages, and they stay empty on purpose.

| Page | Route | What you see before steps 6–13 |
| --- | --- | --- |
| Overview | `/overview` | No building, no history, no forecast, no current reading |
| Forecasting | `/forecast` | No actual-vs-predicted series |
| What-if | `/predict` | Building list empty, so a prediction cannot be requested |
| Models | `/models` | Empty table. Scores are never filled in as placeholders |
| Explain | `/explain` | Empty. Missing SHAP files return 404 |
| Anomalies | `/anomalies` | Empty |
| IoT | `/iot` | Status **OFFLINE** until step 13 |
| Historical | `/buildings` | Empty catalog |

Keep the API and this site running. Later commands write the database and artifact files; refresh the page to see them.

---

## Step 6 — Download the BDG2 subset

**Why:** this fetches the real dataset the project forecasts on: cleaned electricity for a few Education/Office buildings, plus metadata and weather. It does not train anything and it does not touch the UI database.

New terminal, repo root, venv active:

```powershell
cd E:\PowerPredict
.\.venv\Scripts\activate
python -m ml download
```

**Writes (gitignored):** `data/raw/metadata.csv`, `data/raw/weather.csv`, `data/raw/electricity_selected.csv`, `data/raw/download_manifest.json`.

**UI:** still empty. The site does not read `data/raw`.

If the download fails, stop and use the fixture note at the bottom. Do not invent a dataset.

---

## Step 7 — Build the feature tables

**Why:** turns the raw CSVs into the hourly table the models train on: UTC timestamps, lags, rolling means, weather, a **simulated** occupancy profile (`occupancy_source=simulated`), and the next-hour target. Splits are chronological 70% / 15% / 15%. Rows are never shuffled.

```powershell
python -m ml prepare
```

**Writes (gitignored):** `data/processed/` (`buildings`, `readings_hourly`, `features`, `features_train`, `features_val`, `features_test`, `pipeline_summary.json`).

**UI:** still empty. Training (step 9) reads this folder. The website still reads the database, which is empty until step 8.

---

## Step 8 — Load history into the database

**Why:** copies buildings and historical meter rows into the same SQLite file the API is using, labeled `data_origin=historical`. This is the step that makes the archive visible.

The API process must already be using this URL (step 4). Set it in this terminal too:

```powershell
$env:DATABASE_URL = "sqlite:///E:/PowerPredict/powerpredict-dev.sqlite3"
python -m ml ingest
```

`python -m ml ingest --dry-run` only prints counts and writes nothing.

`python -m ml run` is download + prepare + ingest in one go. Use it only if you have not already finished steps 6 and 7.

**UI after a refresh:**

| Page | What changes |
| --- | --- |
| Historical | Building list and hourly energy charts for the ingested meters (documented selection: `Hog_education_Casandra`, `Hog_education_Donnie`, `Hog_education_Jewel`). Badge **BDG2 archive**. |
| Overview | Building picker and the historical energy trace. Current tiles stay empty until step 13. Forecast stays empty until step 9. |
| Forecasting, What-if, Anomalies | Building dropdown is populated. Charts and scores stay empty until the later steps. |
| Models, Explain | Still empty. |
| IoT | Still offline. Ingest does not publish MQTT and does not write simulated rows. |

---

## Step 9 — Train the five models

**Why:** fits next-hour electricity models on the step 7 tables and writes the files the API loads. The running API does not do this. Order inside the CLI: linear regression, random forest, XGBoost, LSTM, CNN-LSTM. The same chronological test window is used for every model.

Needs `data/processed` from step 7. Needs `DATABASE_URL` if you want the Forecasting page (the CLI inserts `model_metrics` and test `forecasts` into SQLite). If the database is down, training still writes files and the Models page can fall back to `artifacts/metrics.json`.

```powershell
$env:DATABASE_URL = "sqlite:///E:/PowerPredict/powerpredict-dev.sqlite3"
python -m ml.train --config ml/configs/default.yaml
```

LSTM and CNN-LSTM are the slow part. A first look at the three tabular models only:

```powershell
python -m ml.train --config ml/configs/default.yaml --models linear_regression,random_forest,xgboost
```

`--smoke` is a tiny sanity run for tests. Do not present those scores as the project result.

**Writes:** `artifacts/metrics.json`, `artifacts/feature_scaler.joblib`, one folder per model (`model.joblib` or `model.pt`), and `test_predictions.csv`. With the database reachable, also rows in `model_metrics` and `forecasts`.

**UI after a refresh:**

| Page | What changes |
| --- | --- |
| Models | MAE, RMSE, R², MAPE for each model that finished. Numbers come from this run. |
| Forecasting | Actual vs predicted on the test window, per building and model. This series is the rows inserted into `forecasts`. |
| Overview | Forecast snippet for the selected building, once those rows exist. |
| What-if | You can submit a feature vector. The API loads the saved model from `artifacts/` and returns one next-hour kWh plus a local explanation for that request. |
| Explain | Still empty until step 11. What-if explanations are computed for the form you submit. The Explain page shows the stored offline SHAP run. |
| Historical | Unchanged (step 8). |
| Anomalies, IoT | Still empty / offline. |

---

## Step 10 — Save evaluation plots

**Why:** redraws MAE/RMSE/R² from the prediction CSVs and writes PNG charts for the report. It does not train again and it does not push a new series into the website. The Forecasting page already uses the database rows from step 9.

```powershell
python -m ml.evaluate --config ml/configs/default.yaml
```

**Writes:** `artifacts/plots/actual_vs_pred_*.png`, `residuals_*.png`, `comparison_table.png`, `comparison.csv`.

**UI:** no new widgets. The Models and Forecasting pages do not read these PNGs.

---

## Step 11 — Explain the trained models (SHAP)

**Why:** attributes each stored prediction to features (lags, weather, calendar, simulated occupancy). The Explain page only displays this JSON. It does not run SHAP when you open the page.

Requires step 9 artifacts and step 7 `data/processed`.

```powershell
$env:DATABASE_URL = "sqlite:///E:/PowerPredict/powerpredict-dev.sqlite3"
python -m ml.explain --artifacts-dir artifacts --processed-dir data/processed
```

**Writes:** `artifacts/explanations/manifest.json` and, per model, `global.json`, `local.json`, plus importance/summary PNGs.

**UI after a refresh:**

| Page | What changes |
| --- | --- |
| Explain | Global ranking (mean absolute SHAP) and one stored local example per model. Occupancy is described as a simulated profile. |
| What-if | Unchanged in role: its bars are for the inputs you type, not this stored example. |

---

## Step 12 — Flag anomalies

**Why:** fits Isolation Forest on the **train** window only, scores later hours, and stores severity (`normal` / `warning` / `critical`). The API does not fit this model.

```powershell
$env:DATABASE_URL = "sqlite:///E:/PowerPredict/powerpredict-dev.sqlite3"
python -m ml.anomaly
```

**Writes:** `artifacts/anomaly/scores.parquet`, `summary.json`, `isolation_forest.joblib`, and anomaly rows in the database when `DATABASE_URL` works.

**UI after a refresh:**

| Page | What changes |
| --- | --- |
| Anomalies | Flagged hours for the selected building, with the severity string from the API. |
| Overview | Anomaly list for the selected building. |

These flags are on the historical BDG2 series from step 8. They are a second check after BDG2’s own cleaning. They are not live meter alarms.

---

## Step 13 — Simulated IoT (viva only, after the archive is loaded)

**Why:** puts moving “current” readings on Overview and a day/night curve on the IoT page. The program invents energy, temperature, humidity, and occupancy and writes `sensor_readings` with `data_origin=simulated_iot`. It does not download BDG2, does not train, and does not replace the historical charts.

API must be running. Same database URL:

```powershell
cd E:\PowerPredict
.\.venv\Scripts\activate
$env:DATABASE_URL = "sqlite:///E:/PowerPredict/powerpredict-dev.sqlite3"
```

Pick a building that step 8 actually loaded, then select that same building in the UI. After a real download that is `Hog_education_Casandra` (also `Hog_education_Donnie` and `Hog_education_Jewel`).

**IoT page curve** — 24 fast hourly steps, then the process exits:

```powershell
python -m iot.simulator --direct-db --ticks 24 --accelerate --buildings Hog_education_Casandra
```

**Overview current tiles** — leave this running; Ctrl+C when you are done. Timestamps are wall-clock now, with a small jitter about once a second. `--live-now` already means “write straight to the database”.

```powershell
python -m iot.simulator --live-now --buildings Hog_education_Casandra
```

**UI:**

| Page | What changes |
| --- | --- |
| IoT | Status **SIMULATED**. Chart of the simulated series. The 24-tick command is the one that draws a day/night curve. A few seconds of `--live-now` stay in the same hour, so that chart looks flat. |
| Overview | Current energy, temperature, humidity, and occupancy update from the latest simulated row (the page polls about every 2 seconds). Badge **Simulated IoT**. The historical trace from step 8 is still there as archive data. |

`--dry-run` prints one payload and writes nothing.

Docker and Mosquitto are optional. `--direct-db` / `--live-now` never need them. The MQTT path is in `README.md` under “Optional: Docker + Mosquitto”.

---

## Suggested viva order

1. Steps 1–5 once, until you can sign in.
2. Steps 6–8 once, then show **Historical**.
3. Steps 9–12 once (step 10 is for report images). Then show **Models**, **Forecasting**, **Explain**, **Anomalies**, **What-if**.
4. Step 13 while the browser is open: IoT curve first, then `--live-now` on **Overview**.

Repeat step 13 any time you demo. Repeat steps 6–12 only if `data/` or `artifacts/` was deleted or you are on another machine.

---

## If the BDG2 download fails

```powershell
python -m ml prepare --fixture
```

That builds a labeled **TEST FIXTURE**, not BDG2. You can keep going through ingest, train, explain, and anomaly to see the wiring, and the UI will show fixture buildings. Do not describe those scores or charts as the Hog campus result. Say “test fixture” anywhere a number came from that path.

---

## Page checklist (everything above has been run)

| Page | Filled by |
| --- | --- |
| Login | Step 4 (admin seeded from `.env`) |
| Historical | Step 8 |
| Models | Step 9 |
| Forecasting and the Overview forecast | Step 9, with `DATABASE_URL` pointing at the same file as the API |
| What-if | Step 8 (building list) and step 9 (model files on disk) |
| Explain | Step 11 |
| Anomalies and the Overview anomaly list | Step 12 |
| IoT and Overview “current” tiles | Step 13 |
| Evaluation PNGs | Step 10, on disk under `artifacts/plots/`, not in the website |
