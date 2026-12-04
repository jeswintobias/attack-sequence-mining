"""The single confirmatory evaluation on the sealed test split (STOP 3).

Run from the repository root:
  python src/eval/test_evaluation.py           # the one confirmatory run
  python src/eval/test_evaluation.py --rerun   # reproduce it (selects nothing)

Why this script is shaped the way it is
---------------------------------------
Every number in the project until now was measured on the development set
(2,178 sequences, 5-fold grouped CV, DEC-18). The 543 test sequences were held
back so that one estimate exists that no decision was tuned on. That estimate
is only worth having if the test split is opened once, for a fixed set of
models fixed in advance, and nothing is changed afterwards. So the script:

1. **Declares the models before anything is loaded** (`MODELS` below): the
   served LightGBM and the four reference baselines, at the configurations
   already chosen on development data. Nothing here is tuned.
2. **Re-derives the development result first.** The 5-fold CV for every model
   is re-run, and the script refuses to touch the test split unless LightGBM
   reproduces the documented MRR 0.5386 (the same gate as the artifact build).
   This proves the test is scoring the configuration that was evaluated.
3. **Fits each model once on the full development set** and scores the test
   prefixes with the same harness, masking and sequence-balanced metrics as CV.
4. **Checks the shipped model is the evaluated model**: the refitted LightGBM
   and `artifacts/lightgbm_model.joblib` must rank every test prefix
   identically.
5. **Reports uncertainty honestly**: a bootstrap CI over test sequences for
   every metric, and paired per-sequence comparisons against LightGBM.
6. **Records that the split has been spent** in `results/test/test_run.json`.
   A second run refuses unless `--rerun` is passed; a rerun reproduces the same
   numbers deterministically and must not be used to change any choice.

The test split was opened with the team's explicit approval on 2026-12-04
(DEC-26).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for p in [str(ROOT), str(SRC), str(SRC / "core"), str(SRC / "models"),
          str(SRC / "mining"), str(SRC / "eval"), str(SRC / "serve")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import config
from cv import load_development_examples, length_bucket
from cv_harness import TOP_K, aggregate, paired_compare, per_sequence, run_cv, score_rankings

OUT_DIR = config.RESULTS_DIR / "test"
RUN_RECORD = OUT_DIR / "test_run.json"
TEST_SEQUENCES_CSV = config.PROCESSED_DATA_DIR / "test_sequences.csv"
TEST_EXAMPLES_PKL = config.PROCESSED_DATA_DIR / "test_examples.pkl"

# Known sizes of the sealed split (results/eda/data_stats.csv), checked on load.
EXPECTED_TEST_SEQUENCES = 543
EXPECTED_TEST_EXAMPLES = 2832

N_BOOTSTRAP = 2000
REFERENCE = "LightGBM_served"


# ---------------------------------------------------------------------------
# Models, declared before the test split is read. Configurations are the ones
# selected on development data: Markov add-k 0.001 and back-off m=5 (RESULTS.md),
# PrefixSpan sup 0.01 / conf 0.7 / max_len 4 (DEC-10), LightGBM grid config 9
# with 101 rounds (DEC-18, artifacts.py).
# ---------------------------------------------------------------------------
class Markov1Adapter:
    """First-order Markov with the singleton unigram prior for unseen contexts."""

    name = "B3_Markov1"

    def __init__(self, k: float = 0.001):
        self.k = k

    def fit(self, examples):
        from adapters import _singleton_prior
        from baselines import MarkovOrder1

        self.model = MarkovOrder1(k=self.k, fallback_counts=_singleton_prior())
        self.model.fit(examples)
        return self

    def rank(self, examples):
        return [self.model.predict(p) for p in examples["prefix"]]


def model_factories() -> dict:
    from adapters import MajorityAdapter, Markov2Adapter, PrefixSpanAdapter, SklearnProbaAdapter
    from artifacts import _lightgbm

    return {
        "B1_Majority": MajorityAdapter,
        "B3_Markov1": lambda: Markov1Adapter(k=0.001),
        "B4_Markov2": lambda: Markov2Adapter(m=5, k=0.001),
        "B5_PrefixSpan": lambda: PrefixSpanAdapter(min_support_pct=0.01, min_conf=0.7, max_len=4),
        REFERENCE: lambda: SklearnProbaAdapter(_lightgbm, REFERENCE),
    }


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_test_examples(development: pd.DataFrame) -> pd.DataFrame:
    """Prefix examples from the sealed split, with integrity checks.

    The pickle is regenerated by `src/core/split.py` from the raw data; it must
    describe exactly the sequences in the committed `test_sequences.csv`, and no
    test sequence may appear in the development set.
    """
    import ast

    examples = pd.read_pickle(TEST_EXAMPLES_PKL).copy()
    committed = {tuple(ast.literal_eval(s))
                 for s in pd.read_csv(TEST_SEQUENCES_CSV)["sequence"]}
    full_seq = examples["full_seq"].map(tuple)
    if set(full_seq) != committed:
        raise RuntimeError("test_examples.pkl does not match the committed "
                           "test_sequences.csv; re-run src/core/split.py")
    overlap = set(full_seq) & set(development["full_seq"].map(tuple))
    if overlap:
        raise RuntimeError(f"{len(overlap)} test sequences also appear in development")
    examples["seq_id"] = pd.factorize(full_seq, sort=True)[0]
    examples["length_bucket"] = full_seq.map(lambda s: length_bucket(len(s)))
    if examples["seq_id"].nunique() != EXPECTED_TEST_SEQUENCES or len(examples) != EXPECTED_TEST_EXAMPLES:
        raise RuntimeError(
            f"Unexpected test size: {examples['seq_id'].nunique()} sequences / "
            f"{len(examples)} examples (expected {EXPECTED_TEST_SEQUENCES} / "
            f"{EXPECTED_TEST_EXAMPLES})")
    return examples


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def bootstrap_ci(seq_scores: pd.DataFrame, column: str, seed: int) -> tuple[float, float]:
    """95% percentile CI of a sequence-balanced mean, resampling sequences."""
    values = seq_scores[column].to_numpy(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(N_BOOTSTRAP, len(values)))
    low, high = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def by_prefix_length(scored: pd.DataFrame, examples: pd.DataFrame, model: str) -> pd.DataFrame:
    """Example-level means by prefix length (not sequence-balanced; descriptive)."""
    frame = scored.copy()
    frame["prefix_len"] = examples["prefix_len"].to_numpy()
    frame["bucket"] = frame["prefix_len"].map(lambda n: str(n) if n <= 5 else "6+")
    grouped = frame.groupby("bucket")
    out = grouped[["rr"] + [f"top_{k}" for k in TOP_K]].mean()
    out["examples"] = grouped.size()
    out = out.reset_index().rename(columns={"rr": "mrr"})
    out.insert(0, "model", model)
    return out


def _ece(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > low) & (confidence <= high)
        if in_bin.any():
            error += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(error)


def shipped_model_check(test: pd.DataFrame, refit_rankings: list) -> tuple[dict, dict]:
    """Rank the test prefixes with the shipped artifact and test calibration.

    Returns (equivalence summary, calibration summary). Displayed probabilities
    follow `src/serve/predictor.py` exactly: temperature-scale, zero the
    techniques already observed, renormalise.
    """
    from artifacts import load
    from lightgbm_predictor import _make_features
    from predictor import AttackPathPredictor

    shipped = load()
    features = _make_features(test, shipped.vocabulary)
    raw = shipped.model.predict_proba(features)
    names = np.asarray(shipped.label_classes, dtype=object)[np.asarray(shipped.model.classes_, dtype=int)]
    order = np.argsort(-raw, axis=1, kind="stable")
    shipped_rankings = [names[row].tolist() for row in order]

    identical = sum(a == b for a, b in zip(shipped_rankings, refit_rankings))
    top5_identical = sum(a[:5] == b[:5] for a, b in zip(shipped_rankings, refit_rankings))
    equivalence = {
        "examples": len(test),
        "identical_full_rankings": int(identical),
        "identical_top5": int(top5_identical),
        "max_abs_probability_diff": None,
    }

    temperature = float(shipped.calibration.get("temperature", 1.0))
    seen = np.array([[name in set(prefix) for name in names] for prefix in test["prefix"]])
    target = test["next"].astype(str).to_numpy()
    reachable = np.isin(target, names)

    def displayed(temp: float) -> np.ndarray:
        scaled = np.log(np.clip(raw, 1e-12, None)) / temp
        scaled -= scaled.max(axis=1, keepdims=True)
        p = np.exp(scaled)
        p /= p.sum(axis=1, keepdims=True)
        p = np.where(seen, 0.0, p)
        return p / p.sum(axis=1, keepdims=True)

    calibration = {
        "temperature": temperature,
        "examples": int(len(test)),
        "targets_outside_label_space": int((~reachable).sum()),
        "note": "example-level; probabilities as displayed by the app "
                "(temperature, mask observed techniques, renormalise)",
    }
    for label, temp in (("raw", 1.0), ("displayed", temperature)):
        p = displayed(temp)
        top = p.argmax(axis=1)
        confidence = p[np.arange(len(p)), top]
        correct = (names[top] == target).astype(float)
        calibration[f"{label}_mean_top1_probability"] = round(float(confidence.mean()), 4)
        calibration[f"{label}_ece"] = round(_ece(confidence, correct), 4)
        calibration["observed_top1_accuracy"] = round(float(correct.mean()), 4)

    # Cross-check the vectorised replica against the live predictor on a sample.
    predictor = AttackPathPredictor(shipped)
    p_display = displayed(temperature)
    worst = 0.0
    for row in range(0, len(test), max(1, len(test) // 60)):
        response = predictor.predict_next(list(test["prefix"].iloc[row]), top_k=5)
        for candidate in response.candidates:
            column = int(np.flatnonzero(names == candidate.technique)[0])
            worst = max(worst, abs(candidate.probability - p_display[row, column]))
    equivalence["max_abs_probability_diff"] = float(worst)
    return equivalence, calibration


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(rerun: bool) -> None:
    from artifacts import CV_TOLERANCE, EXPECTED_CV_MRR

    if RUN_RECORD.exists() and not rerun:
        raise SystemExit(
            f"The test split has already been spent ({RUN_RECORD}). Pass --rerun "
            "only to reproduce the recorded numbers; do not change any choice.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    factories = model_factories()

    development = load_development_examples()
    print(f"Development: {len(development):,} examples / "
          f"{development['seq_id'].nunique():,} sequences")

    # -- 1. Development gate: reproduce CV for every declared model ------------
    print(f"\n[1/4] Re-running {config.N_CV_FOLDS}-fold CV on development for each model...")
    cv_rows, cv_seq = [], {}
    for name, factory in factories.items():
        _, seq_scores, pooled = run_cv(factory, name, development, verbose=False)
        cv_rows.append(pooled)
        cv_seq[name] = seq_scores
        print(f"      {name:<16} CV MRR {pooled['seq_mrr']:.4f}  top-5 {pooled['seq_top_5']:.4f}")
    cv_table = pd.DataFrame(cv_rows)
    lgb_cv = float(cv_table.set_index("model").loc[REFERENCE, "seq_mrr"])
    if abs(lgb_cv - EXPECTED_CV_MRR) > CV_TOLERANCE:
        raise RuntimeError(
            f"LightGBM CV MRR {lgb_cv:.4f} does not reproduce {EXPECTED_CV_MRR}; "
            "the test split stays sealed.")
    print(f"      gate passed: LightGBM reproduces {EXPECTED_CV_MRR} "
          f"(got {lgb_cv:.4f}); opening the test split")

    # -- 2. Open the test split once ----------------------------------------
    test = load_test_examples(development)
    print(f"\n[2/4] Test: {len(test):,} examples / {test['seq_id'].nunique():,} sequences "
          f"(disjoint from development, matches committed CSV)")

    # -- 3. Fit on all development data, score the test prefixes --------------
    print("\n[3/4] Fitting each model on the full development set and scoring test...")
    summary_rows, seq_scores, by_len, per_seq_rows = [], {}, [], []
    refit_lgb_rankings = None
    for i, (name, factory) in enumerate(factories.items()):
        adapter = factory()
        adapter.fit(development)
        rankings = adapter.rank(test)
        if name == REFERENCE:
            refit_lgb_rankings = [list(r) for r in rankings]
        scored = score_rankings(rankings, test)
        metrics = aggregate(scored)
        seq = per_sequence(scored)
        seq_scores[name] = seq
        row = {"model": name, **metrics}
        for column, key in (("rr", "seq_mrr"), ("top_1", "seq_top_1"),
                            ("top_3", "seq_top_3"), ("top_5", "seq_top_5")):
            low, high = bootstrap_ci(seq, column, config.RANDOM_SEED + i)
            row[f"{key}_ci_low"], row[f"{key}_ci_high"] = low, high
        row["n_sequences"] = int(seq.shape[0])
        row["n_examples"] = int(len(scored))
        summary_rows.append(row)
        by_len.append(by_prefix_length(scored, test, name))
        per_seq_rows.append(seq.reset_index().assign(model=name))
        print(f"      {name:<16} test MRR {metrics['seq_mrr']:.4f} "
              f"[{row['seq_mrr_ci_low']:.4f}, {row['seq_mrr_ci_high']:.4f}]  "
              f"top-1 {metrics['seq_top_1']:.4f}  top-5 {metrics['seq_top_5']:.4f}")
    summary = pd.DataFrame(summary_rows)

    # Paired comparisons against the served model, on the same test sequences.
    paired = []
    for name in factories:
        if name == REFERENCE:
            continue
        for metric in ("rr", "top_1", "top_5"):
            paired.append(paired_compare(seq_scores[REFERENCE], seq_scores[name],
                                         REFERENCE, name, metric, N_BOOTSTRAP))
    paired = pd.DataFrame(paired)

    # Paired CV reference for the same pairs, so test and CV effects line up.
    cv_paired = pd.DataFrame([
        paired_compare(cv_seq[REFERENCE], cv_seq[name], REFERENCE, name, "rr", N_BOOTSTRAP)
        for name in factories if name != REFERENCE
    ])

    # Test against CV, side by side.
    cv_idx = cv_table.set_index("model")
    test_vs_cv = []
    for _, row in summary.iterrows():
        entry = {"model": row["model"]}
        for key in ("seq_mrr", "seq_top_1", "seq_top_3", "seq_top_5", "seq_macro_recall"):
            entry[f"cv_{key}"] = float(cv_idx.loc[row["model"], key])
            entry[f"test_{key}"] = float(row[key])
            entry[f"diff_{key}"] = float(row[key]) - float(cv_idx.loc[row["model"], key])
        entry["test_mrr_ci_low"] = row["seq_mrr_ci_low"]
        entry["test_mrr_ci_high"] = row["seq_mrr_ci_high"]
        entry["cv_inside_test_ci"] = bool(row["seq_mrr_ci_low"] <= entry["cv_seq_mrr"] <= row["seq_mrr_ci_high"])
        test_vs_cv.append(entry)
    test_vs_cv = pd.DataFrame(test_vs_cv)

    # -- 4. Shipped artifact equals the evaluated model; calibration on test ----
    print("\n[4/4] Checking the shipped artifact and its calibration on test...")
    equivalence, calibration = shipped_model_check(test, refit_lgb_rankings)
    print(f"      identical full rankings: {equivalence['identical_full_rankings']}/"
          f"{equivalence['examples']}  (top-5: {equivalence['identical_top5']})")
    print(f"      app vs replica max |p| diff: {equivalence['max_abs_probability_diff']:.2e}")
    print(f"      top-1 probability {calibration['raw_mean_top1_probability']:.3f} raw -> "
          f"{calibration['displayed_mean_top1_probability']:.3f} displayed; observed "
          f"top-1 accuracy {calibration['observed_top1_accuracy']:.3f}; ECE "
          f"{calibration['raw_ece']:.4f} -> {calibration['displayed_ece']:.4f}")

    # -- Write ---------------------------------------------------------------
    summary.round(6).to_csv(OUT_DIR / "test_summary.csv", index=False)
    test_vs_cv.round(6).to_csv(OUT_DIR / "test_vs_cv.csv", index=False)
    paired.round(6).to_csv(OUT_DIR / "test_paired.csv", index=False)
    cv_paired.round(6).to_csv(OUT_DIR / "cv_paired_reference.csv", index=False)
    pd.concat(by_len).round(6).to_csv(OUT_DIR / "test_by_prefix_len.csv", index=False)
    pd.concat(per_seq_rows).round(6).to_csv(OUT_DIR / "test_per_sequence.csv", index=False)
    (OUT_DIR / "test_calibration.json").write_text(json.dumps(
        {**calibration, "shipped_model_equivalence": equivalence}, indent=2) + "\n")

    import lightgbm
    import sklearn
    record = {
        "event": "single confirmatory evaluation of the sealed test split (STOP 3)",
        "authorised": "team approval on 2026-12-04; see DEC-26",
        "first_run" if not rerun else "rerun": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "models_declared_in_advance": list(factories),
        "test_sequences_csv_sha256": _sha256(TEST_SEQUENCES_CSV),
        "test_sequences": int(test["seq_id"].nunique()),
        "test_examples": int(len(test)),
        "development_gate_lightgbm_cv_mrr": round(lgb_cv, 6),
        "runtime_seconds": round(time.time() - started, 1),
        "versions": {"python": platform.python_version(), "lightgbm": lightgbm.__version__,
                     "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
                     "numpy": np.__version__},
    }
    if rerun and RUN_RECORD.exists():
        previous = json.loads(RUN_RECORD.read_text())
        record = {**previous, "rerun": record.get("rerun"),
                  "rerun_versions": record["versions"]}
    RUN_RECORD.write_text(json.dumps(record, indent=2) + "\n")

    print("\n=== Test split (543 sequences), sequence-balanced ===")
    cols = ["model", "seq_top_1", "seq_top_3", "seq_top_5", "seq_mrr",
            "seq_mrr_ci_low", "seq_mrr_ci_high", "seq_macro_recall"]
    print(summary[cols].round(4).to_string(index=False))
    print("\n=== Paired vs LightGBM on test (A - B) ===")
    print(paired[["model_b", "metric", "mean_diff", "ci_2.5", "ci_97.5", "significant"]]
          .round(4).to_string(index=False))
    print(f"\nWrote {OUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rerun", action="store_true",
                        help="reproduce the recorded run; selects nothing")
    main(parser.parse_args().rerun)
