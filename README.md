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

```bash
git clone <this-repository-url>
cd attack-sequence-mining
docker compose up --build
```

Open **http://localhost:8000**. The first build takes a few minutes; later
starts take seconds. Stop with `Ctrl+C`, or `docker compose down`.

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

Open **http://127.0.0.1:8000**. API documentation is at `/docs`.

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
npm run typecheck --prefix frontend
```

### Troubleshooting

| Problem | Fix |
| :--- | :--- |
| Port 8000 already in use | `docker compose` → change `"8000:8000"` to `"8080:8000"` in `docker-compose.yml`; locally → add `--port 8080` |
| `No artifacts in .../artifacts` | the model files are missing; re-clone, or rebuild them (Part 2) |
| Error loading the model after upgrading packages | the model is pickled; install the exact versions in `requirements.txt` |
| Blank page at :8000 when running locally | run `npm run build --prefix frontend` first |

---

## Using AttackCast

**Forecast tab.** Add the techniques you have observed, in order, by name or
ATT&CK ID. You get:

- **What may come next**: a ranked shortlist of five. Expand a row to see how
  often it followed the same techniques in past incidents.
- **Confidence**: how many past incidents match your context. Few matches
  means the percentages are less reliable.
- **Possible orderings**: if you are unsure of the order you saw things in
  (exploratory).
- **Kill chain**: the 14 ATT&CK tactics; filled dots are tactics already seen,
  bars show where the predicted next step lands.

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
  app.py            API endpoints; also serves the built frontend at /
frontend/           Vite + React 19 + TypeScript + Tailwind CSS 4
artifacts/          the trained model shipped with the app
results/eda/        data behind the Explore charts
data/reference/     ATT&CK technique names and tactics
```

| Endpoint | Purpose |
| :--- | :--- |
| `POST /api/predict` | ranked next techniques with evidence |
| `POST /api/stage` | kill-chain placement |
| `POST /api/reconstruct` | likely orderings of observed techniques |
| `GET /api/catalogue` | the 109 known techniques |
| `GET /api/meta` | model card and evaluation |
| `GET /api/eda[/{id}]` | exploratory charts |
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
Optuna, mlxtend, gensim, plotting and notebook tools.

### Data (not redistributed)

| Dataset | Place it at | Source |
| :--- | :--- | :--- |
| MITRE CTID Sightings v2 (2024 release) | `data/sightings_v2_public.csv` | [CTID download](https://ctidpublic.blob.core.windows.net/sightings/sightings_v2_public.csv) (25.7 MiB, 1,048,575 rows) |
| CPTC-2018 alerts (second dataset) | `data/cptc_2018/` | [tudelft-cda-lab/SAGE](https://github.com/tudelft-cda-lab/SAGE) |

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
