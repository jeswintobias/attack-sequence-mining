"""Tests for the AttackCast API.

Run from the repository root:
  python tests/test_api.py

Uses FastAPI's TestClient, so no server needs to be running. The lifespan
handler runs inside the client context, which also exercises artifact loading.

These tests guard the contract the frontend will be written against, plus the
disclosure behaviours that keep the API honest: caveats on every prediction,
training support reported alongside probabilities, and the out-of-distribution
fallback declared rather than hidden.

Accounts (DEC-28) are tested first, against a throwaway database, and leave the
client signed in, so every later test also exercises the protected routes.

The backend follows DATABASE_URL, as the app does (DEC-29). Without it the
accounts use a temporary SQLite file; with it, a temporary database is created
on that PostgreSQL server and dropped afterwards, so run the suite both ways:
  python tests/test_api.py
  DATABASE_URL=postgresql+psycopg://attackcast:attackcast-dev@127.0.0.1:5432/attackcast \
      python tests/test_api.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in [str(ROOT), str(SRC), str(SRC / "core"), str(SRC / "models"),
          str(SRC / "mining"), str(SRC / "eval"), str(SRC / "serve")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi.testclient import TestClient

from sqlalchemy import text

from accounts import IDLE_TIMEOUT, SESSION_COOKIE, _now, _token_hash, password_problems
from app import STATE, app
from db.engine import temporary_database

FAILURES: list[str] = []


def check(condition: bool, message: str):
    if condition:
        print(f"  PASS  {message}")
    else:
        print(f"  FAIL  {message}")
        FAILURES.append(message)


ANALYST = {"name": "Test Analyst", "email": "analyst@example.test",
           "password": "orange kettle drifts north"}


def test_accounts(client):
    print("\naccounts")
    check(client.post("/api/predict", json={"observed": ["T1078"]}).status_code == 401,
          "forecasting needs a signed-in account")
    check(client.get("/api/eda").status_code == 401, "exploration needs a signed-in account")
    check(client.get("/api/health").status_code == 200, "health stays public")
    check(client.get("/api/meta").status_code == 200,
          "model card stays public, for the sign-in page")
    check(client.get("/api/auth/me").status_code == 401, "no account before sign-in")

    weak = [
        ({**ANALYST, "password": "short pass"}, "a password under 12 characters"),
        ({**ANALYST, "password": "analyst-and-more-words"}, "a password containing the email name"),
        ({**ANALYST, "password": "my password is long"}, "a password built on 'password'"),
        ({**ANALYST, "email": "not-an-email"}, "a malformed email"),
        ({**ANALYST, "name": "   "}, "an empty name"),
    ]
    for body, label in weak:
        response = client.post("/api/auth/register", json=body)
        check(response.status_code == 422, f"refuses {label} ({response.status_code})")
    check(password_problems("orange kettle drifts north", "analyst@example.test") == [],
          "a long passphrase passes without composition rules")

    created = client.post("/api/auth/register", json=ANALYST)
    check(created.status_code == 201, "creates an account")
    body = created.json()
    check(body["role"] == "analyst", "new accounts are analysts")
    check("password" not in str(body).lower(), "no password material in the response")
    cookie = created.headers.get("set-cookie", "").lower()
    check(SESSION_COOKIE in cookie and "httponly" in cookie and "samesite=lax" in cookie,
          "session cookie is HttpOnly and SameSite=Lax")
    check(client.get("/api/auth/me").json()["email"] == ANALYST["email"],
          "signed in straight after creating the account")

    duplicate = client.post("/api/auth/register",
                            json={**ANALYST, "email": "  Analyst@Example.TEST "})
    check(duplicate.status_code == 409, "the same email, differently cased, is refused")

    store = STATE["accounts"]
    with store.engine.connect() as conn:
        stored = list(conn.execute(text("SELECT token_hash FROM sessions")).scalars())
        hashes = list(conn.execute(text("SELECT password_hash FROM users")).scalars())
    token = client.cookies.get(SESSION_COOKIE)
    check(token not in stored and len(stored) == 1, "only a hash of the session token is stored")
    check(hashes[0].startswith("scrypt$131072$8$1$"), "password stored as an scrypt hash")

    check(client.post("/api/auth/logout").status_code == 204, "signs out")
    check(client.get("/api/auth/me").status_code == 401, "signed out means no account")
    check(client.post("/api/predict", json={"observed": ["T1078"]}).status_code == 401,
          "signed out means no forecasts")

    oversized = "sensitive-input" * 16
    invalid = client.post("/api/auth/login", json={**ANALYST, "password": oversized})
    check(invalid.status_code == 422 and oversized not in invalid.text,
          "validation failures omit the submitted password")
    check(invalid.headers.get("cache-control") == "no-store",
          "account responses disable caching")

    wrong = client.post("/api/auth/login", json={**ANALYST, "password": "orange kettle drifts south"})
    unknown = client.post("/api/auth/login", json={**ANALYST, "email": "nobody@example.test"})
    check(wrong.status_code == unknown.status_code == 401, "wrong password and unknown email are 401")
    check(wrong.json()["detail"] == unknown.json()["detail"],
          "wrong password and unknown email read the same, so accounts are not revealed")

    cross_site = client.post("/api/auth/login", json=ANALYST,
                             headers={"Origin": "https://attacker.example"})
    check(cross_site.status_code == 403, "a sign-in posted from another site is refused")

    for _ in range(5):
        client.post("/api/auth/login",
                    json={"email": "target@example.test", "password": "guess guess guess"})
    throttled = client.post("/api/auth/login",
                            json={"email": "target@example.test", "password": "guess guess guess"})
    check(throttled.status_code == 429 and int(throttled.headers["retry-after"]) > 0,
          "the sixth failure in a row for one email is throttled")

    signed_in = client.post("/api/auth/login",
                            json={**ANALYST, "email": " ANALYST@example.test"})
    check(signed_in.status_code == 200, "signs in, ignoring email case and spacing")
    check(client.get("/api/auth/me").status_code == 200, "the session is live after sign-in")

    # Idle expiry, on a second session so the client's own stays live.
    account = store.authenticate(ANALYST["email"], ANALYST["password"])
    idle = store.start_session(account)
    stale = store.timestamp(_now() - IDLE_TIMEOUT - timedelta(minutes=1))
    with store.engine.begin() as conn:
        conn.execute(text("UPDATE sessions SET last_seen = :stale WHERE token_hash = :key"),
                     {"stale": stale, "key": _token_hash(idle)})
    check(store.session_account(idle) is None, "a session idle for over 12 hours has ended")
    check(client.get("/api/auth/me").status_code == 200, "other sessions are unaffected")


def test_private_history(client):
    observation = {"id": str(uuid4()), "observed": ["T1078"],
                   "evidence": "Analyst's incident record", "training_opt_in": False}
    saved = client.post("/api/submissions", json=observation)
    check(saved.status_code == 200 and saved.json()["evidence"] == observation["evidence"],
          "quoted evidence round-trips as data")
    client.post("/api/auth/logout")
    check(client.get("/api/submissions").status_code == 401, "history requires sign-in")
    other = client.post("/api/auth/register", json={**ANALYST, "name": "O'Connor",
                                                    "email": "second@example.test"})
    check(other.status_code == 201, "a second analyst can register")
    check(client.get("/api/submissions").json() == [], "observations are private to their owner")
    check(client.post("/api/submissions", json=observation).status_code == 409,
          "another account cannot claim an existing observation")


def test_meta(client):
    print("\nmeta endpoints")
    health = client.get("/api/health")
    check(health.status_code == 200, "health returns 200")
    body = health.json()
    check(body["application"] == "AttackCast", "application is named AttackCast")
    check(body["model_loaded"] is True, "model reports loaded")
    backend = "postgresql" if os.environ.get("DATABASE_URL") else "sqlite"
    check(body["database"] == backend, f"health names the account backend ({body['database']})")
    check(body["calibration_temperature"] > 1.0,
          f"calibration temperature exposed ({body['calibration_temperature']})")

    card = client.get("/api/meta")
    check(card.status_code == 200, "meta returns 200")
    body = card.json()
    check(body["application"] == "AttackCast", "card carries the application name")
    check(abs(body["evaluation"]["measured"]["seq_mrr"] - 0.5386) < 0.0015,
          "card exposes the evaluated metric")
    check(body["test_data_loaded"] is False, "card states no test data was used to fit the model")
    check(body.get("held_out_test", {}).get("sequences") == 543,
          "card exposes the held-out test result (DEC-26)")
    check(len(body["known_negative_results"]) >= 4,
          "card publishes the negative results")
    check(body["calibration"]["ece_after"] < body["calibration"]["ece_before"],
          "card shows calibration improved")


def test_predict(client):
    print("\nPOST /api/predict")
    response = client.post("/api/predict",
                           json={"observed": ["T1078", "T1059", "T1082"], "top_k": 5})
    check(response.status_code == 200, "returns 200 for a valid prefix")
    body = response.json()
    check(len(body["candidates"]) == 5, "returns top_k candidates")
    probabilities = [c["probability"] for c in body["candidates"]]
    check(probabilities == sorted(probabilities, reverse=True), "ranked descending")
    check(body["context"]["source"] == "learned_model",
          "three techniques use the learned model")
    check(body["context"]["confidence"] in ("high", "medium", "low"),
          f"support-based confidence reported ({body['context']['confidence']})")
    check(len(body["caveats"]) >= 4, "caveats returned with the prediction")
    check(all(c["technique"] not in {"T1078", "T1059", "T1082"}
              for c in body["candidates"]),
          "observed techniques are excluded from candidates")
    check(body["context"]["excluded_already_observed"] != [],
          "exclusions are reported, not silent")
    names = [c for c in body["candidates"] if c.get("name")]
    check(len(names) >= 3, f"candidates carry names ({len(names)}/5)")


def test_predict_validation(client):
    print("\nrequest validation")
    check(client.post("/api/predict", json={"observed": []}).status_code == 422,
          "empty observation list is rejected")
    check(client.post("/api/predict",
                      json={"observed": ["powershell"]}).status_code == 422,
          "non-ATT&CK identifiers are rejected")
    check(client.post("/api/predict",
                      json={"observed": ["T1059"], "top_k": 99}).status_code == 422,
          "top_k above the cap is rejected")
    unknown = client.post("/api/predict", json={"observed": ["T9999"]})
    check(unknown.status_code == 422,
          "an entirely unknown vocabulary is rejected with guidance")
    check("catalogue" in unknown.json()["detail"],
          "the rejection points at /api/catalogue")
    lower = client.post("/api/predict",
                        json={"observed": ["t1078", "t1059.001"], "top_k": 3})
    check(lower.status_code == 200,
          "lowercase and sub-technique input is normalised, not rejected")


def test_predict_fallback(client):
    print("\nout-of-distribution fallback")
    response = client.post("/api/predict", json={"observed": ["T1059"], "top_k": 5})
    check(response.status_code == 200, "single technique is accepted")
    body = response.json()
    check(body["context"]["source"] == "first_order_fallback",
          "fallback is declared in the response")
    check(body["context"]["observed_count"] == 1, "observed count reported")
    for candidate in body["candidates"]:
        order1 = next((t for t in candidate["transitions"] if t["order"] == 1), None)
        if order1:
            check(abs(candidate["probability"] - order1["probability"]) < 0.01,
                  f"{candidate['technique']} probability equals its empirical rate")


def test_response_plan(client):
    print("\nresponse plan (MITRE mitigations and detections)")
    body = client.post("/api/predict", json={"observed": ["T1078", "T1059"], "top_k": 5}).json()
    plan = body["response"]
    check(plan["source"].startswith("MITRE ATT&CK"), f"source is named ({plan['source']})")
    check(len(plan["actions"]) >= 1, f"mitigations recommended ({len(plan['actions'])})")
    coverages = [a["coverage"] for a in plan["actions"]]
    check(coverages == sorted(coverages, reverse=True), "actions ranked by coverage")
    shortlisted = {c["technique"] for c in body["candidates"]}
    check(all(set(a["covers"]) <= shortlisted for a in plan["actions"]),
          "actions only cover shortlisted techniques")
    by_technique = {c["technique"]: c for c in body["candidates"]}
    for action in plan["actions"]:
        expected = sum(by_technique[t]["probability"] for t in action["covers"])
        check(abs(action["coverage"] - min(expected, 1.0)) < 1e-6,
              f"{action['id']} coverage is the summed probability of what it covers")
    check(all(m["guidance"] for c in body["candidates"] for m in c["mitigations"]),
          "every mitigation carries MITRE's technique-specific guidance")
    check(len(plan["watch"]) >= 1 and all(w["covers"] for w in plan["watch"]),
          "telemetry to watch is listed with the techniques it detects")

    revoked = client.post("/api/predict", json={"observed": ["T1059", "T1106"], "top_k": 20}).json()
    t1562 = next((c for c in revoked["candidates"] if c["technique"] == "T1562"), None)
    if t1562 is not None:
        check(t1562["mitigations"] and all(m["relation"] == "replacement" and m["via"] == "T1685"
                                           for m in t1562["mitigations"]),
              "T1562, revoked in ATT&CK v20, inherits T1685's mitigations and says so")
    discovery = client.post("/api/predict", json={"observed": ["T1078", "T1059"], "top_k": 20}).json()
    without = [c["technique"] for c in discovery["candidates"] if not c["mitigations"]]
    disclosed = discovery["response"]["no_mitigation"] + discovery["response"]["not_in_attack"]
    check(set(without) == set(disclosed),
          f"techniques without a MITRE mitigation are disclosed ({without})")
    legacy = client.post("/api/predict", json={"observed": ["T1078", "T1082"]}).json()["response"]
    check("T1368" in legacy["not_in_attack"] and "T1368" not in legacy["no_mitigation"],
          "a legacy id is reported as outside ATT&CK, not as unmitigable")


def test_stage(client):
    print("\nPOST /api/stage")
    response = client.post("/api/stage", json={"observed": ["T1078", "T1059"]})
    check(response.status_code == 200, "returns 200")
    body = response.json()
    check(len(body["tactics"]) == 14, "all 14 tactics returned")
    check([t["index"] for t in body["tactics"]] == list(range(14)),
          "tactics in kill-chain order")
    total = sum(t["predicted_weight"] for t in body["tactics"])
    check(abs(total - 1.0) < 1e-6 or total == 0.0, "weights form a distribution")
    check(any("DEC-20" in c for c in body["caveats"]),
          "stage view discloses that tactics do not improve accuracy")


def test_reconstruct(client):
    print("\nPOST /api/reconstruct")
    response = client.post("/api/reconstruct",
                           json={"observed": ["T1059", "T1078", "T1082"], "top_n": 3})
    check(response.status_code == 200, "returns 200")
    body = response.json()
    check(len(body["orderings"]) == 3, "returns top_n orderings")
    check(body["exhaustive"] is True, "3 techniques with default beam is exhaustive")
    for ordering in body["orderings"]:
        check(sorted(ordering["sequence"]) == ["T1059", "T1078", "T1082"],
              "each ordering permutes the input")
    check(client.post("/api/reconstruct",
                      json={"observed": ["T1059"]}).status_code == 422,
          "fewer than two techniques is rejected")
    check(client.post("/api/reconstruct",
                      json={"observed": [f"T10{i:02d}" for i in range(9)]}
                      ).status_code == 422,
          "more than eight techniques is rejected")


def test_catalogue(client):
    print("\nGET /api/catalogue")
    response = client.get("/api/catalogue")
    check(response.status_code == 200, "returns 200")
    body = response.json()
    check(len(body) > 100, f"covers the vocabulary ({len(body)})")
    powershell = [row for row in body if row["technique"] == "T1059"]
    check(bool(powershell), "T1059 present")
    check(powershell[0]["name"] == "Command and Scripting Interpreter",
          "T1059 resolves to its ATT&CK name")
    check(all("tactics" in row and "predictable" in row for row in body),
          "entries carry tactics and predictability")


def test_eda(client):
    print("\nGET /api/eda")
    index = client.get("/api/eda")
    check(index.status_code == 200, "index returns 200")
    charts = index.json()
    check(len(charts) >= 15, f"all EDA assets listed ({len(charts)})")
    kinds = {c["kind"] for c in charts}
    check(kinds <= {"table", "indexed_table", "matrix"},
          f"kinds are from the declared set ({kinds})")
    matrices = [c for c in charts if c["kind"] == "matrix"]
    check(len(matrices) == 3,
          f"only genuinely square data is marked matrix ({len(matrices)})")
    check(all(c["id"].startswith(("09", "10")) for c in matrices),
          "the matrices are the co-occurrence and transition charts")

    data = client.get("/api/eda/10_transition_count")
    check(data.status_code == 200, "matrix chart data returns 200")
    body = data.json()
    check(len(body["columns"]) == len(body["index"]),
          "transition matrix is square")
    check(body["title"] != body["id"], "chart carries a human title")

    zipf = client.get("/api/eda/04_zipf_rank_freq").json()
    check(zipf["kind"] == "indexed_table",
          "a curve with row labels is not mistaken for a heatmap")

    check(client.get("/api/eda/does_not_exist").status_code == 404,
          "unknown chart returns 404")
    check(client.get("/api/eda/01_length_class_share/image").status_code == 200,
          "chart image is served")


def test_openapi(client):
    print("\nOpenAPI surface")
    spec = client.get("/openapi.json")
    check(spec.status_code == 200, "openapi.json is served")
    body = spec.json()
    check(body["info"]["title"] == "AttackCast", "spec is titled AttackCast")
    paths = set(body["paths"])
    expected = {"/api/health", "/api/meta", "/api/predict", "/api/stage",
                "/api/reconstruct", "/api/catalogue", "/api/eda",
                "/api/eda/{chart_id}", "/api/eda/{chart_id}/image",
                "/api/auth/register", "/api/auth/login", "/api/auth/logout",
                "/api/auth/me"}
    check(expected <= paths, f"all endpoints documented ({len(expected)})")


@contextmanager
def throwaway_backend():
    """A fresh account database for this run, on whichever backend DATABASE_URL picks."""
    server = os.environ.get("DATABASE_URL")
    if server:
        with temporary_database(server) as url:
            os.environ["DATABASE_URL"] = url
            try:
                yield "PostgreSQL (temporary database)"
            finally:
                os.environ["DATABASE_URL"] = server
    else:
        with tempfile.TemporaryDirectory() as scratch:
            os.environ["ATTACKCAST_DB"] = str(Path(scratch) / "accounts.db")
            yield "SQLite (temporary file)"


def main():
    print("=" * 70)
    print("ATTACKCAST API TESTS")
    print("=" * 70)
    with throwaway_backend() as backend:
        print(f"Accounts backend: {backend}")
        with TestClient(app) as client:
            test_accounts(client)  # leaves the client signed in
            test_meta(client)
            test_predict(client)
            test_predict_validation(client)
            test_predict_fallback(client)
            test_response_plan(client)
            test_stage(client)
            test_reconstruct(client)
            test_catalogue(client)
            test_eda(client)
            test_openapi(client)
            test_private_history(client)

    print("\n" + "=" * 70)
    if FAILURES:
        print(f"{len(FAILURES)} FAILED:")
        for message in FAILURES:
            print(f"  - {message}")
        sys.exit(1)
    print("ALL API TESTS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
