# PowerPredict

4th-year academic project: **smart-building electricity forecasting** on Building Data Genome Project 2 (BDG2), with a FastAPI backend, React dashboard, offline ML training, and MQTT IoT (simulator labeled as simulated).

Phase 1 is the runnable shell: health check, JWT login, empty dashboard.

Phase 2 adds BDG2 subset download, preprocessing, features, and historical Postgres ingest (`python -m ml`). See [docs/PHASE2.md](docs/PHASE2.md).

Phase 3 adds an **offline** training CLI (`python -m ml.train` / `python -m ml.evaluate`) for five next-hour models. It writes `artifacts/metrics.json` only after a real fit. See [docs/PHASE3_MODELS.md](docs/PHASE3_MODELS.md).

Phase 6 adds a **simulated** MQTT publisher and FastAPI consumer. See [docs/PHASE6_MQTT.md](docs/PHASE6_MQTT.md). Simulator traffic is never labeled live.

Phase 8 is the React operations desk (overview, forecasting, model comparison, SHAP, anomalies, IoT poll, historical analytics). See [docs/PHASE8_DASHBOARD.md](docs/PHASE8_DASHBOARD.md). Tiles stay empty until the APIs return rows — scores and SHAP are never invented.

## Stack

| Layer | Choice |
| --- | --- |
| Frontend | React, Vite, TypeScript, Tailwind CSS, Recharts |
| Backend | Python, FastAPI, Pydantic, SQLAlchemy, Postgres |
| ML | pandas / scikit-learn / XGBoost / PyTorch (training is an offline CLI: `python -m ml.train`) |
| IoT | Eclipse Mosquitto + Python simulator (`data_origin=simulated_iot`) |
| Local infra | Docker Compose: **Postgres 15** and **Mosquitto** only |

API and Vite run on the host, not in Compose.

## Prerequisites

- Python 3.11 (recommended)
- Node.js 20+
- **Docker Desktop is optional.** Without it, use SQLite + the **direct-db** IoT simulator (below). Docker is only needed if you want Postgres + Mosquitto the “classic” MQTT way.

## Setup (no Docker required)

### 1. Environment

```bash
copy .env.example .env
```

Edit `.env`:

- `JWT_SECRET` (32+ characters)
- `SEED_ADMIN_EMAIL` / `SEED_ADMIN_PASSWORD`
- `ALLOWED_ORIGINS=http://localhost:5173,http://127.0.0.1:5173`
- For no Docker / no Postgres:

```env
DATABASE_URL=sqlite:///E:/PowerPredict/powerpredict-dev.sqlite3
MQTT_ENABLED=false
```

Do not commit `.env`.

### 2. Python venv + deps

```bash
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r backend\requirements.txt -r ml\requirements.txt -r iot\requirements.txt
```

On Windows, if `uvicorn.exe` is blocked by Application Control, always use `python -m uvicorn` (not the `.exe`). Prefer `python` from the venv — **not** `py -3.11`, which can ignore the venv.

### 3. Backend

```bash
cd backend
E:\PowerPredict\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- Health: http://127.0.0.1:8000/health  
- Login uses `SEED_ADMIN_*` from `.env`

### 4. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://127.0.0.1:5173 and sign in.

### 5. Simulated IoT on the dashboard (no Mosquitto / no Docker)

You do **not** need Docker or Mosquitto for the viva demo. The IoT “sensors” are a **Python CLI** that invents readings and saves them into the **same database** the API already uses. The UI never talks to the CLI directly — it only reads the DB through FastAPI.

#### What each piece is (plain language)

| Piece                             | What it is                                                                                                                                                                                                                       |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `**iot.simulator` (the CLI)**     | A small program that invents fake building readings: energy, temperature, humidity, occupancy. Always tags them `data_origin=simulated_iot` so the UI can badge **Simulated IoT** and never call them LIVE.                      |
| `**--direct-db**`                 | “Skip the MQTT broker.” Instead of publish → Mosquitto → API consumer, the CLI **opens `DATABASE_URL` and inserts rows** into `sensor_readings` itself (same ingest function the MQTT path would use).                           |
| `**--live-now**`                  | Showcase mode for **Overview**. Turns on `--direct-db`, stamps each row with **wall-clock now**, writes about **every 1 second**, and adds **small jitter** so Current energy / temp / humidity visibly move. Runs until Ctrl+C. |
| `**--accelerate` + `--ticks 24**` | Showcase mode for the **IoT chart**. Still `--direct-db`, but each tick jumps the **simulated clock +1 hour** so you get a day/night curve in ~24 fast steps, then the CLI exits.                                                |
| **API + Overview / IoT pages**    | FastAPI serves `/api/iot/latest` (and history). Overview **polls about every 2s** and prefers the latest Simulated IoT row for **Current energy**. IoT page charts the simulated series.                                         |

#### How the CLI talks to the DB (simple flow)

```
  python -m iot.simulator --live-now   (or --direct-db …)
              │
              ▼
     invent one fake reading
     (energy, temp, humidity, occupancy)
              │
              ▼
     write row into sensor_readings
     via DATABASE_URL  (SQLite or Postgres)
     label: simulated_iot
              │
              ▼
     FastAPI  GET /api/iot/latest
              │
              ▼
     Overview “Current energy” tile
     (and IoT page chart)
```

No Mosquitto, no Docker in this path. MQTT + Mosquitto remain an *optional* classic publish/subscribe demo later — you do not need them (or to delete that code) for the viva.

**Prerequisites:** API running (step 3), **same** `DATABASE_URL` in the terminal where you run the simulator.

```powershell
cd E:\PowerPredict
.\.venv\Scripts\activate
$env:DATABASE_URL = "sqlite:///E:/PowerPredict/powerpredict-dev.sqlite3"
```

#### Showcase A — IoT page: 24-hour curve (then stops)

Use this when you want the **IoT chart** to show day/night shape (not a flat line).

```powershell
python -m iot.simulator --direct-db --ticks 24 --accelerate --buildings Hog_education_Casandra
```

| Part | What it does |
| --- | --- |
| `--direct-db` | CLI writes to DB — no Mosquitto / Docker |
| `--ticks 24` | **24** hourly steps, then **exit** (~one simulated day) |
| `--accelerate` | Fast pacing **and** jump simulated clock **+60 min per tick** so energy/occupancy change |
| `--buildings …` | Building to write (select the **same** one in the UI) |

Open **IoT** → building `Hog_education_Casandra` → status **SIMULATED**, curve over ~24h (curve ends near wall-clock now).

#### Showcase B — Overview: “live” current updates (keep running)

Use this while presenting **Overview**: timestamps are **now**, values update about every second (small jitter). Still simulated — not a real meter.

```powershell
python -m iot.simulator --live-now --buildings Hog_education_Casandra
```

| Part | What it does |
| --- | --- |
| `--live-now` | Implies `--direct-db`; wall-clock time; ~1s interval; jitter so Current tiles move |
| (no `--ticks`) | Runs until **Ctrl+C** |
| (no `--accelerate`) | Does **not** jump hours — stays on “current time” for Overview |

Keep **Overview** open on the same building. It polls `/api/iot/latest` ~every 2s → Current energy / temperature / humidity / occupancy move, badge **Simulated IoT**, status **SIMULATED**.

#### ++Typical demo order++

1. ++Run **Showcase A** once → show IoT day curve.++
2. ++Start **Showcase B** → leave it running → stay on **Overview** and watch current tiles update.++
3. ++Ctrl+C when done with B.++

#### Why a straight line happens

Energy follows **hour of day**. Wall-clock ticks a few seconds apart without a clock jump stay in the same hour → flat IoT series. Use **Showcase A** for curves; use **Showcase B** for Overview current-time updates.

#### Other flags

| Flag | What it does |
| --- | --- |
| `--dry-run` | Print one payload — **no** DB write |
| `--interval 2` | Seconds between ticks (override) |
| `--tick-minutes 60` | Manual simulated clock jump |
| `--help` | Full CLI help |

More detail: [docs/PHASE6_MQTT.md](docs/PHASE6_MQTT.md).

### ******Optional: Docker + Mosquitto (classic MQTT path)*****

Only if Docker Desktop is installed — **not required** for Showcase A/B above.

```bash
# set MQTT_USERNAME / MQTT_PASSWORD in .env
.\.venv\Scripts\python.exe iot\mosquitto\write_passwd.py
docker compose up -d
# then: python -m iot.simulator   (without --direct-db)
```

That path is: CLI → Mosquitto → API MQTT consumer → same `sensor_readings` table. Postgres + Mosquitto only. API and Vite still run on the host.

## Tests (no live Postgres required)

```bash
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r backend\requirements.txt -r ml\requirements.txt
pip install pytest ruff
pytest
cd frontend
npm install
npm test
npm run build
```

## Data origin

Every energy reading is labeled:

| `data_origin` | Meaning |
| --- | --- |
| `historical` | BDG2 CSV ingest (not MQTT) |
| `simulated_iot` | IoT simulator (`--direct-db` or MQTT → Mosquitto) |
| `real_iot` | Real sensor path |

Occupancy in the Phase 2 feature table is **simulated** (`occupancy_source=simulated`) from primary use + local hour. It is not a measured sensor.

## Phase 2 data pipeline

```bash
pip install -r ml\requirements.txt
python -m ml download          # BDG2 subset → data/raw (gitignored)
python -m ml prepare           # features → data/processed
python -m ml ingest            # buildings + sensor_readings, data_origin=historical (no MQTT)
python -m ml ingest --dry-run  # counts only
```

If BDG2 cannot be downloaded:

```bash
python -m ml prepare --fixture   # TEST FIXTURE, not BDG2
```

`python -m ml run` tries download + prepare + ingest; ingest dry-runs when `DATABASE_URL` is unreachable.

Splits are chronological **70/15/15** on unique timestamps (same cuts for all selected buildings). Time-series rows are never shuffled.

Offline training (`python -m ml.train`) is a later CLI; it loads processed features and does not run during Phase 2 prepare. SHAP and Isolation Forest fitting are separate CLIs. MQTT is a simulated publisher (`python -m iot.simulator`); it is not a live meter.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/PHASE2.md](docs/PHASE2.md), [docs/PHASE2_DATA.md](docs/PHASE2_DATA.md), and [docs/PHASE6_MQTT.md](docs/PHASE6_MQTT.md).

## Which page uses which data

BDG2 (download → prepare → ingest → `python -m ml.train`) is the 2016–2017 archive and everything trained on it. `python -m iot.simulator` is a separate fake “current” stream so Overview and IoT can move during a demo. The simulator is not training data. The IoT page never shows the historical CSV.

| Page | What it shows |
| --- | --- |
| Historical | Ingested BDG2 hourly meters (`data_origin=historical`) |
| Models | Test MAE, RMSE, R², MAPE from `python -m ml.train` on those features |
| Forecasting | Stored next-hour predictions from that training run (the test window, not “now”) |
| What-if | One prediction from a saved model file; you type the inputs |
| Explain | SHAP JSON from `python -m ml.explain` on the trained models |
| Anomalies | Isolation Forest flags from `python -m ml.anomaly` on the historical series |
| Overview chart and forecast | The same BDG2 history and stored forecast |
| Overview current tiles (energy, temperature, humidity, occupancy) | Latest simulator row when one exists (`data_origin=simulated_iot`) |
| IoT | Simulator rows only |

`python -m ml.evaluate` writes PNG charts under `artifacts/plots/` for the report. The website does not read those images.

Occupancy inside the training table is a schedule (`occupancy_source=simulated`) because BDG2 has no occupancy sensor. That column is a model input. It is separate from the IoT simulator.
