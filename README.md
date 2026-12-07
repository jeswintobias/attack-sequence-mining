# AttackCast

> Where the intrusion goes next, ranked by evidence.

An analyst knows an intrusion is underway and has seen a few ATT&CK techniques —
PowerShell, say, or a valid account being abused — but not where in the campaign
the attacker is or what is coming. AttackCast ranks the plausible next
techniques, shows where the intrusion sits on the kill chain, and scores
possible orderings of what has already been seen. Each answer comes with the
past incidents behind it.

This repository has two parts:

| Part | What it is | Who needs it |
| :--- | :--- | :--- |
| **[1. The web application](#1-run-the-web-application)** | FastAPI + React app serving a trained model | anyone who wants to use or review AttackCast |
| **[2. Model creation](#2-model-creation-research)** | data processing, training, cross-validation, experiments | only to retrain or reproduce the research |

**The trained model is included in the repository**, so the application runs
straight after cloning. You do not need the training data or Part 2.

---

## 1. Run the web application

### Option A: Docker (recommended)

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/).

For a local demo, Compose starts without an `.env` file. Both published ports
bind to loopback, and the seed service provisions a separate, restricted web
login. To override the local credentials, copy `.env.example` to a private
`.env` and set distinct `POSTGRES_PASSWORD` and `ATTACKCAST_RUNTIME_PASSWORD`
values. Generate each fresh credential with `openssl rand -hex 32`.
For an existing PostgreSQL volume initialized with a custom owner password,
set `POSTGRES_PASSWORD` to that password. Changing the variable alone does not
rotate the stored password. Set custom credentials and use HTTPS through a
trusted reverse proxy before enabling remote access.

```bash
git clone https://github.com/jeswintobias/attack-sequence-mining.git
cd attack-sequence-mining
docker compose up --build -d
docker compose ps
```

Open **http://localhost:8000** and create an account (it stays on your
machine). The first build takes a few minutes; later starts take seconds. Stop it with `docker compose down`. If startup fails, run
`docker compose logs --tail=80 db seed attackcast`.

Compose starts three services in order: **PostgreSQL**, a one-shot **seed**
job that creates the schema and loads the ATT&CK reference data and the 2,721
sightings sequences, then the **app**. The data lives in a Docker volume;
`docker compose down -v` deletes it, and the next `up` seeds it again.

### Option B: Run locally

Requires **Python 3.12** and **Node.js 20.19+ or 22.12+**.

```bash
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
npm install --prefix frontend
npm run build --prefix frontend
python -m uvicorn src.serve.app:app
```

Open **http://127.0.0.1:8000** and create an account. API documentation is
at `/docs`.

This runs without a database server: accounts go to a local SQLite file
(`data/app/attackcast.db`). To use PostgreSQL instead, as Docker does, start
only the database and point the app at it:

```bash
docker compose up -d db
export DATABASE_URL='postgresql+psycopg://attackcast:<URL-encoded-owner-password>@127.0.0.1:5432/attackcast'
python src/db/load.py                  # schema, reference data, sequences; safe to rerun
python -m uvicorn src.serve.app:app
```

`.env.example` lists every setting; copy it to `.env` to change the password or
ports.

### For frontend development (hot reload)

Run the API and the Vite dev server in two terminals:

```bash
python -m uvicorn src.serve.app:app --reload
```

```bash
npm run dev --prefix frontend
```

Open **http://localhost:5173**. Vite forwards `/api` requests to port 8000.

### Check it works

```bash
curl http://127.0.0.1:8000/api/health
python tests/test_api.py               # 66 checks
python tests/test_serve_artifacts.py   # 68 checks
curl http://127.0.0.1:8000/api/health  # "database" says postgresql or sqlite
python tests/test_api.py               # 111 checks, accounts on SQLite
python tests/test_serve_artifacts.py   # 49 checks
npm run typecheck --prefix frontend
```

With the database running (`docker compose up -d db`) and `DATABASE_URL` set as
above, two more runs cover PostgreSQL. Both create a temporary database and
drop it afterwards, so your data is never touched:

```bash
python tests/test_api.py               # the same 111 checks, accounts on PostgreSQL
python tests/test_db.py                # 26 checks: schema, loader, integrity, transitions
```

### Troubleshooting

| Problem | Fix |
| :--- | :--- |
| Port 8000 already in use | `docker compose` → set `ATTACKCAST_PORT=8080` in `.env`; locally → add `--port 8080` |
| Port 5432 already in use (another PostgreSQL) | set `POSTGRES_PORT=5433` in `.env`, and use that port in `DATABASE_URL` |
| `No artifacts in .../artifacts` | the model files are missing; re-clone, or rebuild them (Part 2) |
| Error loading the model after upgrading packages | the model is pickled; install the exact versions in `requirements.txt` |
| Blank page at :8000 when running locally | run `npm run build --prefix frontend` first |
| Forgot a password | `python src/serve/accounts.py reset-password <email>` (in Docker: `docker compose exec attackcast python src/serve/accounts.py reset-password <email>`) |
| Start again with no accounts | SQLite: delete `data/app/attackcast.db`. Docker: `docker compose down -v` (also clears sequences, which the next `up` reloads) |
| `Load refused, nothing committed` | the database disagrees with `data/processed`; the message names the mismatch, and nothing was changed |

---

## Using AttackCast

**Sign in.** Forecasting and the Explore tab need an account. Create one on
the sign-in page. Docker stores accounts in PostgreSQL. A local launch without
PostgreSQL uses `data/app/attackcast.db`. New accounts are analysts. Manage
accounts from the repository root:

```bash
python src/serve/accounts.py list
python src/serve/accounts.py set-role <email> reviewer     # analyst | reviewer | admin
python src/serve/accounts.py reset-password <email>
```

Passwords need 12 or more characters (a short phrase works) and are hashed
with scrypt; sessions last 12 idle hours, at most 7 days. If a session expires
mid-investigation, signing back in restores what you had entered.

**Forecast tab.** Add observed techniques in order, by name or ATT&CK ID.

- **What’s Next** shows ranked predictions, confidence, and historical evidence.
- **Get Ahead** shows MITRE ATT&CK mitigations and detection guidance.
- **Trace the Path** shows the kill-chain position and possible orderings.

**Save observation** stores the sequence and any reported outcome after showing
the training-use notice. **My submissions** lets you reopen saved sequences in
Forecast.

**Explore tab.** Charts of the training data, and the model's evaluation,
including the approaches that were tried and did not help.

### How to read the numbers

| Metric | Cross-validated | Held-out test | Meaning |
| :--- | :--- | :--- | :--- |
| Top-5 accuracy | **0.756** | **0.762** | the true next technique is in the shortlist 3 times in 4 |
| Top-1 accuracy | 0.369 | 0.391 | first place alone is right more than a third of the time |
| MRR | 0.539 | 0.556 (95% CI 0.539–0.573) | mean reciprocal rank |

*Cross-validated*: 5-fold over the 2,178 development sequences. *Held-out
test*: 543 sequences that were set aside before any modelling and opened once,
after the model was frozen (DEC-26). On the test split the model beats the
best Markov baseline by +0.089 MRR (95% CI 0.074–0.103), matching the +0.090
measured in cross-validation.

Top-1 is low because the task is genuinely multi-modal: a repeated
two-technique context is followed by about 6 different techniques on average.
**Read the shortlist, not the first row.** AttackCast is decision support;
its predictions can be wrong.

### Architecture

```
src/serve/          FastAPI service
  contract.py       request/response schemas
  artifacts.py      model build (with a reproducibility gate) and load
  predictor.py      forecasting, kill-chain placement, orderings
  accounts.py       accounts, password hashing, sessions, sign-in throttle
  app.py            API endpoints; also serves the built frontend at /
src/db/             PostgreSQL store (DEC-29)
  engine.py         connection from DATABASE_URL, SQLite fallback
  migrations/       schema as numbered SQL files, applied once each
  migrate.py        migration runner
  load.py           ETL: reference data and sequences, checked before commit
frontend/           Vite + React 19 + TypeScript + Tailwind CSS 4
artifacts/          the trained model shipped with the app
results/eda/        data behind the Explore charts
data/reference/     ATT&CK technique names and tactics
```

**Data store.** PostgreSQL holds everything the app reads and writes; the model
itself stays in memory, so forecasting never waits on the database.

| Tables | Holds |
| :--- | :--- |
| `users`, `sessions` | accounts (DEC-28) |
| `technique`, `tactic`, `mitigation`, `detection_strategy` and their link tables | MITRE ATT&CK reference data, including revoked and legacy ids |
| `sequence` | one row per attack sequence: an array of technique ids (GIN-indexed for "contains T1059"), occurrence count, original split, and a unique SHA-256 that catches duplicates and guards the sealed test split |
| `sequence_step` | the same sequences, one row per technique, with foreign keys to `technique` |
| `transition_counts` | materialised view of what followed what, over the development splits only; it reproduces the shipped model's evidence counts exactly |

Endpoints marked * need a signed-in session (an HttpOnly cookie set by
`/api/auth/login` or `/api/auth/register`).

| Endpoint | Purpose |
| :--- | :--- |
| `POST /api/auth/register`, `/login`, `/logout` | create an account, sign in, sign out |
| `GET /api/auth/me` | the signed-in account |
| `POST /api/predict` * | ranked next techniques with evidence |
| `POST /api/stage` * | kill-chain placement |
| `POST /api/reconstruct` * | likely orderings of observed techniques |
| `GET /api/catalogue` * | the 109 known techniques |
| `GET /api/meta` | model card and evaluation |
| `GET /api/eda[/{id}]` * | exploratory charts |
| `GET /api/health` | liveness |

---

## 2. Model creation (research)

Everything below is optional. It is needed only to retrain the model or
reproduce the experiments.

### Setup

```bash
pip install -r requirements-research.txt
```

`requirements-research.txt` includes the app requirements plus XGBoost,
Optuna, PyTorch, mlxtend, gensim, PySpark, plotting and notebook tools. The Spark
pipeline also needs a **Java 17 or 21** runtime (for example Eclipse Temurin).

### Data (not redistributed)

| Dataset | Place it at | Source |
| :--- | :--- | :--- |
| MITRE CTID Sightings v2 (2024 release) | `data/sightings_v2_public.csv` | [CTID download](https://ctidpublic.blob.core.windows.net/sightings/sightings_v2_public.csv) (25.7 MiB, 1,048,575 rows) |
| CPTC-2018 alerts (second dataset) | `data/cptc_2018/` | [tudelft-cda-lab/SAGE](https://github.com/tudelft-cda-lab/SAGE) |
| AIT-ADS alerts (Spark pipeline only, 2.7 GB) | `data/ait_ads/` | [AIT Alert Data Set](https://zenodo.org/records/8263181) |

The sightings file is the official release, byte for byte (same size and MD5 as
MITRE's published copy). Its 1,048,575 rows are exactly Excel's row limit, so
the public export itself appears capped; more rows cannot be recovered here.

### Mitigation reference data

The mitigations panel reads `data/reference/attack_mitigations.csv` and
`attack_detections.csv`, extracted from MITRE's ATT&CK STIX bundle. To refresh
them for a new ATT&CK release, download `enterprise-attack.json` from
[mitre-attack/attack-stix-data](https://github.com/mitre-attack/attack-stix-data)
and run:

```bash
python src/core/build_mitigation_reference.py path/to/enterprise-attack.json
```

Use the 2024 release linked above. On 2026-11-20 CTID published a larger
re-release (2.4M rows) in the
[Sightings Ecosystem](https://github.com/center-for-threat-informed-defense/sightings_ecosystem)
repository; it produces a different split and does **not** reproduce
`data/processed/` (DEC-27).

### Pipeline

```bash
python src/core/preprocessing.py     # clean sightings, build sequences
python src/core/split.py             # grouped train / val / test split
python src/eda/eda_charts.py         # Explore-tab charts 01-13
python src/eda/order_signal.py       # order permutation test (chart 14)
python src/eda/order_signal_control.py   # its control (chart 15)
python src/serve/artifacts.py        # train the shipped model (~65 s)
```

`artifacts.py` **re-runs the documented 5-fold cross-validation before writing
anything** and refuses to continue unless it reproduces MRR 0.5386. If it
writes, the shipped model is provably the evaluated model.

The sealed test split has been **spent once** (DEC-26):

```bash
python src/eval/test_evaluation.py --rerun   # reproduces results/test/ (~3 min)
```

It re-runs the CV for five pre-declared models, opens the test split only if
LightGBM reproduces 0.5386, scores every model on the 543 test sequences, and
checks that the shipped artifact ranks every test prefix identically. Without
`--rerun` it refuses, because the split may only be used once.

Experiments, each documented with its result in `docs/`:

```bash
python src/eval/diagnostics.py             # what limits accuracy
python src/eval/tactic_experiments.py --full
python src/eval/pipeline_final.py          # mined-pattern + graph feature pipeline
python src/core/cptc_loader.py && python src/eval/cptc_evaluate.py
python tests/test_prefixspan.py            # our PrefixSpan vs the reference package
python tests/test_negative_rules.py
```

### Architecture comparison

Across five development folds, sequence-balanced top-3 accuracy was 63.60%
for LightGBM, 59.21% for the Spark MLP with last-two-position features, 59.18%
for the causal Transformer, 56.63% for the presence-and-length Spark MLP,
and 54.60% for Markov-2. AttackCast serves LightGBM. See the
[comparison summary](results/comparison/architecture_comparison_summary.csv)
for ranking metrics and timings.

### Spark pipeline (data lake)

The same preprocessing and mining at scale, as a Parquet data lake built with
PySpark in local mode (DEC-30):

```bash
python src/spark/pipeline.py                 # every stage
python src/spark/pipeline.py sightings mining  # or chosen stages
python src/spark/benchmark.py                # PrefixSpan scaling, ~5 minutes
python tests/test_spark.py                   # Spark against every independent reference
```

| Stage | Reads | Writes to `data/lake/` (git-ignored) |
| :--- | :--- | :--- |
| `sightings` | raw sightings CSV | `bronze/sightings` (parsed, by year), `silver/sequences`, `gold/examples`, `gold/transitions` |
| `alerts` | AIT-ADS and CPTC-2018 JSON | `silver/ait_alerts`, `silver/cptc_alerts`, `gold/*_alert_volume` |
| `mining` | `silver/sequences` | `gold/itemsets`, `gold/patterns`; `results/spark/mining_comparison.csv` |
| `publish` | the lake | sighting dates, itemsets and patterns into PostgreSQL (needs `DATABASE_URL`) |

Spark's output is checked against the original pandas code run on the raw
file, the pickled training examples, the shipped model's transition table, the
committed mining results and the AIT-ADS feasibility counts; every check must
match exactly. Results and the scaling chart are in `results/spark/`.

### OLTP, OLAP, ETL and ELT

| Pattern | How AttackCast uses it |
| :--- | :--- |
| **OLTP** (online transaction processing) | Registration, sign-in and sign-out read or write individual account and session records. The app uses PostgreSQL with Docker or SQLite for local accounts. |
| **OLAP** (online analytical processing) | PostgreSQL serves aggregate queries over previously loaded data. The `development_sequence_summary` view groups sequences by split and length and includes subtotals. The existing `transition_counts` materialized view stores precomputed transition aggregates. |
| **ETL** (extract, transform, load) | Spark reads the sightings and alert files, parses and cleans records, and writes the transformed Parquet datasets. Spark computes mining results before the publisher loads them into PostgreSQL. |
| **ELT** (extract, load, transform) | The sequence loader reads the prepared research data and loads it into a PostgreSQL staging table. SQL then expands the arrays into ordered `sequence_step` rows. PostgreSQL also computes the OLAP rollups from the loaded sequences when queried. |

With the Docker stack running, query the OLAP view from the project directory:

```bash
docker compose exec db psql -U attackcast -d attackcast -c \
  "SELECT * FROM development_sequence_summary ORDER BY grouping_level, split, sequence_length;"
```

Grouping level `0` shows one row per split and length, `1` shows split subtotals,
and `3` shows the grand total. `distinct_sequences` counts stored sequences and
`sightings` sums their occurrence counts. The report covers train and validation
data. The PostgreSQL seed job creates the view as part of the normal migrations.

### Documentation

| Document | Contents |
| :--- | :--- |
| `docs/ACCURACY_INVESTIGATION.md` | what limits accuracy, with reproduction commands |
| `docs/DECISIONS_LOG.md` | every design decision and its rationale |
| `docs/RESULTS.md` | dataset statistics, model comparisons and the held-out test result |
| `docs/WEB_APP_PLAN.md` | the application's design and build log |

Four approaches were measured and did not improve the model: mined pattern
features, tactic abstraction, graph embeddings (Node2Vec) and fixed-weight
ensembling. They are reported in the app under Explore → The evaluation.

---

## Data licence

Training data is the Center for Threat-Informed Defense Sightings dataset, not
redistributed here. ATT&CK technique names and tactic mappings in
`data/reference/` derive from the MITRE ATT&CK knowledge base.
