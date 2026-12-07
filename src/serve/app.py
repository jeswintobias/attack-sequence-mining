"""AttackCast API — where the intrusion goes next, ranked by evidence.

Run from the repository root:
  python src/serve/artifacts.py          # once, to build artifacts
  uvicorn src.serve.app:app --reload     # http://127.0.0.1:8000/docs

Design notes
------------
Artifacts are loaded once in the lifespan handler, so a request never pays for
model loading and the process fails fast at startup if artifacts are missing.

Forecasting and exploration endpoints need a signed-in account (DEC-28);
`/api/health`, `/api/meta` and the `/api/auth/*` endpoints do not, so the
sign-in page can show what the model is before anyone has an account.

Every prediction response carries the model card's caveats and a `context` block
describing how much training support the prefix had. That is deliberate: the
most likely way this API misleads a caller is by returning a confident-looking
probability over a context the training data barely covers, so the support
travels with the answer rather than being discoverable only via `/api/meta`.

The interactive docs at `/docs` are generated from the Pydantic contract and are
a usable demonstration surface on their own, before any frontend exists.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime, timezone
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for p in [str(ROOT), str(SRC), str(SRC / "core"), str(SRC / "models"),
          str(SRC / "mining"), str(SRC / "eval"), str(SRC / "serve")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import text
from starlette.exceptions import HTTPException as StarletteHTTPException

import config
from accounts import (ABSOLUTE_TIMEOUT, MAX_EMAIL, MAX_NAME, MAX_PASSWORD, SESSION_COOKIE,
                      Account, AccountError, AccountStore, LoginThrottle, normalise_email)
from artifacts import ARTIFACT_DIR
from db.engine import is_postgres, make_engine
from db.migrate import MIGRATIONS_DIR, migrate
from contract import (PredictRequest, PredictResponse, ReconstructRequest,
                      ReconstructResponse, StageRequest, StageResponse)
from predictor import AttackPathPredictor

EDA_DIR = config.EDA_RESULTS_DIR / "figures"
FRONTEND_DIST = ROOT / "frontend" / "dist"

# Human titles for the EDA assets, so the Explore tab does not show filenames.
EDA_TITLES = {
    "01_length_class_share": "Sequence length distribution (all rows)",
    "02_length_hist_ge4": "Length histogram, multi-stage sequences",
    "03_top20_techniques": "Twenty most frequent techniques",
    "04_zipf_rank_freq": "Technique frequency against rank (Zipf)",
    "05_monthly_volume": "Sighting volume by month",
    "06_length_by_year": "Sequence length by year",
    "07_top10_repeated_seqs": "Ten most repeated sequences",
    "08_first_last_techniques": "Opening and closing techniques",
    "09_cooccurrence_lift": "Technique co-occurrence lift",
    "10_transition_asymmetry": "Transition asymmetry between technique pairs",
    "10_transition_count": "Transition counts between techniques",
    "11_next_label_dist": "Next-technique label distribution",
    "12_subtechnique_depth": "Sub-technique depth",
    "13_diversity_ratio": "Technique diversity per sequence",
    "14_order_signal_pair_details": "Order-signal permutation test, pair detail",
    "14_order_signal_results": "Order-signal permutation test, results",
    "15_order_control_pair_details": "Order control (monotonic dropped), pair detail",
    "15_order_control_results": "Order control, results",
}

STATE: dict[str, object] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not (ARTIFACT_DIR / "model_card.json").exists():
        raise RuntimeError(
            f"No artifacts in {ARTIFACT_DIR}. Run: python src/serve/artifacts.py"
        )
    predictor = AttackPathPredictor()
    STATE["predictor"] = predictor
    # PostgreSQL when DATABASE_URL is set (schema migrated here, so a fresh
    # database works), otherwise the SQLite fallback for accounts (DEC-29).
    engine = make_engine()
    applied = migrate(engine) if is_postgres(engine) and os.getenv("ATTACKCAST_DB_USER") != "attackcast_web" else []
    STATE["engine"] = engine
    STATE["accounts"] = AccountStore(engine)
    if not is_postgres(engine):
        schema = (MIGRATIONS_DIR / "0006_submissions.sql").read_text()
        with engine.begin() as conn:
            conn.exec_driver_sql("BEGIN IMMEDIATE")
            for statement in schema.strip().rstrip(";").split(";"):
                conn.execute(text(statement))
            columns = conn.exec_driver_sql("PRAGMA table_info(sequence_submission)").mappings()
            if "training_opt_in" not in {column["name"] for column in columns}:
                update = (MIGRATIONS_DIR / "0007_observation_consent.sql").read_text()
                for statement in update.strip().rstrip(";").split(";"):
                    conn.execute(text(statement))
    STATE["throttle"] = LoginThrottle()
    STATE["registration_throttle"] = LoginThrottle({"client": 10})
    STATE["password_slots"] = threading.BoundedSemaphore(2)
    card = predictor.artifacts.card
    print(f"AttackCast ready: {card['sequences']:,} sequences, "
          f"{card['label_classes']} classes, "
          f"seq MRR {card['evaluation']['measured']['seq_mrr']:.4f}, "
          f"calibration T={predictor.temperature:.3f}")
    print(f"Accounts on {engine.dialect.name}"
          + (f"; migrations applied: {', '.join(applied)}" if applied else ""))
    yield
    engine.dispose()
    STATE.clear()


app = FastAPI(
    title="AttackCast",
    summary="Where the intrusion goes next, ranked by evidence.",
    description=(
        "Ranks plausible next ATT&CK techniques from a partially observed "
        "intrusion, locates the campaign on the kill chain, and scores possible "
        "orderings of what has already been seen.\n\n"
        "**Read the shortlist, not the top answer.** Measured top-1 accuracy is "
        "0.369 against top-5 of 0.756, and a reused two-technique context is "
        "followed by 6.02 distinct techniques on average. Every response carries "
        "its caveats and the training support behind the context."
    ),
    version="0.2.0",
    lifespan=lifespan,
    contact={"name": "attack-sequence-mining"},
    license_info={"name": "See repository"},
)

# The Vite dev server runs on a different origin during development.
DEV_ORIGINS = {"http://localhost:5173", "http://127.0.0.1:5173"}
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(DEV_ORIGINS),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, error: RequestValidationError):
    # FastAPI includes the rejected input by default, which can echo passwords.
    details = [{"loc": item["loc"], "msg": item["msg"], "type": item["type"]}
               for item in error.errors()]
    return JSONResponse({"detail": details}, status_code=422)


@app.middleware("http")
async def same_origin_writes(request: Request, call_next):
    """Refuse state-changing API calls sent from another site.

    The session cookie is SameSite=Lax, so browsers already withhold it from
    cross-site POSTs; this checks the Origin header as a second line, as the
    OWASP CSRF cheat sheet recommends. Requests without an Origin header (curl,
    the test client) are not browser cross-site requests and pass.
    """
    origin = request.headers.get("origin")
    if (origin and request.method not in ("GET", "HEAD", "OPTIONS")
            and request.url.path.startswith("/api/")
            and origin not in DEV_ORIGINS
            and origin != f"{request.url.scheme}://{request.headers.get('host', '')}"):
        return JSONResponse({"detail": "Cross-site request refused."}, status_code=403)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "same-origin"
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def _predictor() -> AttackPathPredictor:
    predictor = STATE.get("predictor")
    if predictor is None:
        raise HTTPException(503, "Model artifacts are not loaded")
    return predictor


def _accounts() -> AccountStore:
    store = STATE.get("accounts")
    if store is None:
        raise HTTPException(503, "The account store is not open")
    return store


def require_account(request: Request) -> Account:
    """Dependency for every endpoint that needs a signed-in analyst."""
    account = _accounts().session_account(request.cookies.get(SESSION_COOKIE))
    if account is None:
        raise HTTPException(401, "Sign in to use AttackCast.")
    return account


SIGNED_IN = [Depends(require_account)]


# ---------------------------------------------------------------- schemas
class HealthResponse(BaseModel):
    status: str
    application: str
    model_loaded: bool
    database: str = Field(description="'postgresql', or 'sqlite' for the accounts-only fallback")
    label_classes: int
    calibration_temperature: float


class CatalogueEntry(BaseModel):
    technique: str
    name: str | None
    tactics: list[str]
    predictable: bool
    train_frequency: float


class EdaChart(BaseModel):
    id: str
    title: str
    kind: str = Field(
        description="'matrix' for square heatmap data, 'indexed_table' for a "
                    "table with row labels, 'table' for plain columns")
    rows: int
    has_image: bool


class EdaChartData(BaseModel):
    id: str
    title: str
    kind: str
    columns: list[str]
    records: list[dict]
    index: list[str] | None = Field(
        default=None, description="Row labels, for matrix charts only")


def _classify(fieldnames: list[str], index: list[str]) -> str:
    """Distinguish a square heatmap from a table that merely has row labels.

    A leading unnamed column alone is not enough: `04_zipf_rank_freq` has one but
    is a curve, not a heatmap. A matrix is identified by its column names being
    largely the same set as its row labels, which is true of the transition
    matrices and of nothing else here.
    """
    if not index:
        return "table"
    if fieldnames and len(set(fieldnames) & set(index)) >= max(2, len(fieldnames) // 2):
        return "matrix"
    return "indexed_table"


def _read_chart(path: Path) -> tuple[list[str], list[dict], list[str] | None, str]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        records = list(reader)
    index = None
    if fieldnames and fieldnames[0] == "":
        label = fieldnames[0]
        index = [row.pop(label) for row in records]
        fieldnames = fieldnames[1:]
    return fieldnames, records, index, _classify(fieldnames, index or [])


class AccountOut(BaseModel):
    id: int
    email: str
    name: str
    role: str = Field(description="analyst, reviewer or admin")
    created_at: str


class SignInRequest(BaseModel):
    email: str = Field(max_length=MAX_EMAIL)
    password: str = Field(max_length=MAX_PASSWORD)


class CreateAccountRequest(SignInRequest):
    name: str = Field(max_length=MAX_NAME)


def _open_session(account: Account, request: Request, response: Response) -> None:
    token = _accounts().start_session(account)
    response.set_cookie(
        SESSION_COOKIE, token,
        max_age=int(ABSOLUTE_TIMEOUT.total_seconds()),
        httponly=True, samesite="lax", path="/",
        secure=request.url.scheme == "https",
    )


def password_slot():
    """Bound concurrent memory-intensive password operations in this process."""
    slots = STATE["password_slots"]
    if not slots.acquire(blocking=False):
        raise HTTPException(429, "Sign-in service is busy. Try again shortly.", headers={"Retry-After": "2"})
    try:
        yield
    finally:
        slots.release()


# ---------------------------------------------------------------- accounts
@app.post("/api/auth/register", response_model=AccountOut, status_code=201, tags=["accounts"], dependencies=[Depends(password_slot)],
          summary="Create an analyst account and sign in")
def register(body: CreateAccountRequest, request: Request, response: Response):
    """New accounts are analysts. A reviewer or admin role is granted from the
    command line (`python src/serve/accounts.py set-role`), never by sign-up."""
    wait = STATE["registration_throttle"].reserve({"client": request.client.host if request.client else "unknown"})
    if wait:
        raise HTTPException(429, "Too many registration attempts.", headers={"Retry-After": str(wait)})
    try:
        account = _accounts().create_account(body.name, body.email, body.password)
    except AccountError as error:
        raise HTTPException(error.status, error.message) from None
    _open_session(account, request, response)
    return account.public()


@app.post("/api/auth/login", response_model=AccountOut, tags=["accounts"], dependencies=[Depends(password_slot)],
          summary="Sign in with email and password")
def login(body: SignInRequest, request: Request, response: Response):
    """One message for an unknown email and a wrong password, so the form does
    not reveal who has an account. Repeated failures are throttled."""
    throttle: LoginThrottle = STATE["throttle"]
    keys = {"email": normalise_email(body.email),
            "client": request.client.host if request.client else "unknown"}
    wait = throttle.reserve(keys)
    if wait:
        minutes = max(1, round(wait / 60))
        raise HTTPException(
            429, f"Too many sign-in attempts. Try again in {minutes} minute"
                 f"{'' if minutes == 1 else 's'}.",
            headers={"Retry-After": str(wait)})
    account = _accounts().authenticate(body.email, body.password)
    if account is None:
        raise HTTPException(401, "That email and password don't match.")
    throttle.clear("email", keys["email"])
    _open_session(account, request, response)
    return account.public()


@app.post("/api/auth/logout", status_code=204, tags=["accounts"], summary="Sign out")
def logout(request: Request):
    _accounts().end_session(request.cookies.get(SESSION_COOKIE))
    response = Response(status_code=204)
    response.delete_cookie(SESSION_COOKIE, path="/", httponly=True, samesite="lax")
    return response


@app.get("/api/auth/me", response_model=AccountOut, tags=["accounts"],
         summary="The signed-in account")
def me(account: Account = Depends(require_account)):
    return account.public()


# ---------------------------------------------------------------- endpoints
@app.get("/api/health", response_model=HealthResponse, tags=["meta"])
def health():
    predictor = _predictor()
    return HealthResponse(
        status="ok",
        application="AttackCast",
        model_loaded=True,
        database=STATE["engine"].dialect.name,
        label_classes=predictor.artifacts.card["label_classes"],
        calibration_temperature=predictor.temperature,
    )


@app.get("/api/meta", tags=["meta"],
         summary="Model card: metrics, calibration, limitations, provenance")
def meta():
    """The full model card.

    Includes the documented negative results. They are part of the record: a
    reader should be able to see what was tried and did not work, not only what
    shipped.
    """
    return _predictor().artifacts.card


class SubmissionRequest(BaseModel):
    id: UUID
    observed: list[str] = Field(min_length=1, max_length=32)
    next_technique: str | None = None
    evidence: str | None = Field(default=None, max_length=500)
    training_opt_in: bool = Field(default=False, strict=True)


class SubmissionOut(SubmissionRequest):
    created_at: str


def submission_out(row) -> dict:
    return {**row, "observed": json.loads(row["observed"]), "training_opt_in": bool(row["training_opt_in"])}


@app.post("/api/submissions", response_model=SubmissionOut)
def submit_observations(body: SubmissionRequest, account: Account = Depends(require_account)):
    known = _predictor().known
    if any(technique not in known for technique in body.observed) or (
        body.next_technique is not None and body.next_technique not in known
    ):
        raise HTTPException(422, "Select technique IDs from the AttackCast catalogue.")

    fields = body.model_dump(mode="json")
    fields["observed"] = json.dumps(body.observed)
    fields["user_id"] = account.id
    fields["created_at"] = datetime.now(timezone.utc).isoformat()
    with STATE["engine"].begin() as conn:
        conn.execute(text("""
            INSERT INTO sequence_submission (id, user_id, observed, next_technique, evidence, training_opt_in, created_at)
            VALUES (:id, :user_id, :observed, :next_technique, :evidence, :training_opt_in, :created_at)
            ON CONFLICT (id) DO NOTHING
        """), fields)
        row = conn.execute(text("""
            SELECT id, observed, next_technique, evidence, created_at, training_opt_in
            FROM sequence_submission WHERE id = :id AND user_id = :user_id
        """), fields).mappings().one_or_none()
        if row is None or any(row[key] != fields[key] for key in ("observed", "next_technique", "evidence", "training_opt_in")):
            raise HTTPException(409, "This submission ID was already used.")
        return submission_out(row)


@app.get("/api/submissions", response_model=list[SubmissionOut])
def my_submissions(account: Account = Depends(require_account)):
    with STATE["engine"].connect() as conn:
        rows = conn.execute(text("""
            SELECT id, observed, next_technique, evidence, created_at, training_opt_in
            FROM sequence_submission WHERE user_id = :user_id
            ORDER BY created_at DESC LIMIT 50
        """), {"user_id": account.id}).mappings()
        return [submission_out(row) for row in rows]


@app.post("/api/predict", response_model=PredictResponse, tags=["predict"],
          dependencies=SIGNED_IN,
          summary="Rank plausible next techniques")
def predict(request: PredictRequest):
    """Rank the techniques that might come next.

    Fewer than two observed techniques routes to the first-order transition
    model, because every training prefix has length two or more; the response
    declares this in `context.source`. Techniques already observed are excluded,
    which is a property of the training data's deduplication rather than of real
    attacker behaviour.
    """
    predictor = _predictor()
    unknown = [t for t in request.observed if t not in predictor.known]
    if len(unknown) == len(request.observed):
        raise HTTPException(
            422,
            f"None of the submitted techniques appear in the training vocabulary: "
            f"{unknown}. See /api/catalogue for the {len(predictor.vocabulary)} "
            f"techniques this model knows.",
        )
    return predictor.predict_next(request.observed, top_k=request.top_k)


@app.post("/api/stage", response_model=StageResponse, tags=["predict"],
          dependencies=SIGNED_IN,
          summary="Locate the campaign on the ATT&CK kill chain")
def stage(request: StageRequest):
    """Kill-chain position from observed and predicted tactics.

    Display only. Tactic features were measured not to improve prediction
    accuracy, so this orients an analyst rather than adding evidence.
    """
    return _predictor().localise_stage(request.observed)


@app.post("/api/reconstruct", response_model=ReconstructResponse, tags=["predict"],
          dependencies=SIGNED_IN,
          summary="Score plausible orderings of an observed technique set")
def reconstruct(request: ReconstructRequest):
    """Beam search over orderings of an unordered observation set.

    There are k! orderings, so the search is bounded. The response reports
    whether the beam was wide enough to cover every permutation. Unlike
    next-step prediction, this capability has no measured accuracy.
    """
    return _predictor().reconstruct_path(
        request.observed, top_n=request.top_n, beam_width=request.beam_width)


@app.get("/api/catalogue", response_model=list[CatalogueEntry], tags=["reference"],
         dependencies=SIGNED_IN,
         summary="Techniques the model accepts, with names and tactics")
def catalogue():
    """Everything the technique picker needs, including names.

    Names matter for usability: nobody recalls that T1086 is PowerShell.
    """
    return _predictor().catalogue()


@app.get("/api/eda", response_model=list[EdaChart], tags=["explore"],
         dependencies=SIGNED_IN,
         summary="List the available exploratory-analysis charts")
def eda_index():
    charts = []
    for path in sorted(EDA_DIR.glob("*.csv")):
        fieldnames, records, index, kind = _read_chart(path)
        charts.append(EdaChart(
            id=path.stem,
            title=EDA_TITLES.get(path.stem, path.stem.replace("_", " ")),
            kind=kind,
            rows=len(records),
            has_image=(EDA_DIR / f"{path.stem}.png").exists(),
        ))
    return charts


@app.get("/api/eda/{chart_id}", response_model=EdaChartData, tags=["explore"],
         dependencies=SIGNED_IN,
         summary="Chart data as records")
def eda_chart(chart_id: str):
    path = EDA_DIR / f"{chart_id}.csv"
    if not path.exists() or path.parent != EDA_DIR:
        raise HTTPException(404, f"No such chart: {chart_id}")
    fieldnames, records, index, kind = _read_chart(path)
    return EdaChartData(
        id=chart_id,
        title=EDA_TITLES.get(chart_id, chart_id.replace("_", " ")),
        kind=kind,
        columns=fieldnames,
        records=records,
        index=index,
    )


@app.get("/api/eda/{chart_id}/image", tags=["explore"],
         dependencies=SIGNED_IN,
         summary="Pre-rendered chart image, as a fallback")
def eda_image(chart_id: str):
    path = EDA_DIR / f"{chart_id}.png"
    if not path.exists() or path.parent != EDA_DIR:
        raise HTTPException(404, f"No image for chart: {chart_id}")
    return FileResponse(path, media_type="image/png")


class SinglePageApp(StaticFiles):
    """Static files, falling back to index.html for client-side routes such as
    /sign-in, so reloading one of them does not 404. Unknown /api paths still
    404: they never reach here as pages."""

    async def get_response(self, path: str, scope):
        try:
            response = await super().get_response(path, scope)
        except StarletteHTTPException as error:
            if error.status_code != 404 or path.startswith("api"):
                raise
            response = await super().get_response("index.html", scope)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; script-src-attr 'none'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
        return response


# The built frontend is served from the same process. Mounted last so it never
# shadows an /api route, and only when a build is present.
if FRONTEND_DIST.exists():
    app.mount("/", SinglePageApp(directory=FRONTEND_DIST, html=True), name="frontend")
