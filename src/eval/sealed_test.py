"""One confirmatory run on the sealed test split (DEC-26).

Run from the repository root:
  python src/eval/sealed_test.py

Every number reported elsewhere in this project is cross-validated on the
development set (original train + validation splits). The 543 test sequences
were held back from all of it, so they give the only estimate untouched by any
model-selection decision. That property survives exactly one look, so this
script:

* evaluates a protocol fixed in advance in `docs/DECISIONS_LOG.md` (DEC-26):
  the shipped LightGBM artifact and three baselines, the same masked,
  sequence-balanced metrics as the cross-validated protocol, and three
  pre-registered predictions;
* fits the baselines on the full development set only, and uses the served
  model exactly as shipped, never refitting it on test data;
* refuses to run a second time unless `--force` is passed, because a second
  look turns a confirmatory estimate back into a tuning one.
"""

from __future__ import annotations

import argparse
import json
import sys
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
from adapters import MajorityAdapter, Markov2Adapter, PrefixSpanAdapter
from artifacts import ARTIFACT_DIR, EXPECTED_CV_MRR, _expected_calibration_error, load
from cv import PROCESSED_DIR, load_development_examples
from cv_harness import aggregate, paired_compare, per_sequence, score_rankings
from lightgbm_predictor import _make_features

OUT_DIR = config.RESULTS_DIR / "test"
MARKER = OUT_DIR / "SEALED_TEST_RUN.json"

# Pre-registered in DEC-26 before the run.
TEST_HALF_WIDTH = 0.0176  # 95% CI half-width of a 543-sequence estimate
CONSISTENCY_BAND = (EXPECTED_CV_MRR - TEST_HALF_WIDTH, EXPECTED_CV_MRR + TEST_HALF_WIDTH)


def load_sealed_test(development: pd.DataFrame) -> pd.DataFrame:
    """The sealed split, with sequence ids, after checking it shares nothing with
    the development set."""
    (split,) = config.SEALED_SPLITS
    test = pd.read_pickle(PROCESSED_DIR / f"{split}_examples.pkl").copy()
    full_seq = test["full_seq"].map(tuple)
    overlap = set(full_seq) & set(development["full_seq"].map(tuple))
    if overlap:
        raise RuntimeError(f"{len(overlap)} test sequences also occur in development")
    test["seq_id"] = pd.factorize(full_seq, sort=True)[0]
    return test


class ShippedModel:
    """The served LightGBM artifact behind the evaluation interface."""

    name = "LightGBM_shipped"

    def __init__(self, artifacts):
        self.artifacts = artifacts

    def probabilities(self, examples: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = _make_features(examples, self.artifacts.vocabulary)
        probabilities = self.artifacts.model.predict_proba(X)
        names = np.asarray(self.artifacts.label_classes, dtype=object)[
            np.asarray(self.artifacts.model.classes_, dtype=int)]
        return probabilities, names

    def rank(self, examples: pd.DataFrame):
        probabilities, names = self.probabilities(examples)
        order = np.argsort(-probabilities, axis=1, kind="stable")
        return [names[row].tolist() for row in order]


def calibration_on_test(model: ShippedModel, examples: pd.DataFrame, temperature: float) -> dict:
    """ECE of the top candidate before and after the served temperature, with the
    same prefix masking the application applies."""
    probabilities, names = model.probabilities(examples)
    seen = np.array([[name in set(prefix) for name in names] for prefix in examples["prefix"]])
    masked = np.where(seen, 0.0, probabilities)
    masked /= masked.sum(axis=1, keepdims=True)

    def scaled(temp: float) -> np.ndarray:
        logits = np.log(np.clip(masked, 1e-12, None)) / temp
        logits -= logits.max(axis=1, keepdims=True)
        exponentiated = np.where(seen, 0.0, np.exp(logits))
        return exponentiated / exponentiated.sum(axis=1, keepdims=True)

    targets = examples["next"].astype(str).to_numpy()
    correct = (names[masked.argmax(axis=1)] == targets).astype(float)
    after = scaled(temperature)
    return {
        "temperature": temperature,
        "ece_before": round(_expected_calibration_error(masked, correct), 4),
        "ece_after": round(_expected_calibration_error(after, correct), 4),
        "mean_confidence_before": round(float(masked.max(axis=1).mean()), 4),
        "mean_confidence_after": round(float(after.max(axis=1).mean()), 4),
        "observed_accuracy": round(float(correct.mean()), 4),
        "n_examples": int(len(examples)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="run again despite an earlier run (must be recorded in DEC-26)")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if MARKER.exists() and not args.force:
        previous = json.loads(MARKER.read_text())
        raise SystemExit(f"The sealed test was already run at {previous['run_at']}. "
                         "A second look is not confirmatory; see DEC-26.")

    artifacts = load(ARTIFACT_DIR)
    card = artifacts.card
    if card.get("test_data_loaded") is not False:
        raise RuntimeError("The shipped model card does not certify a test-free build")
    print(f"Shipped model built {card['built_at']} on {card['sequences']:,} development "
          f"sequences (CV seq MRR {card['evaluation']['measured']['seq_mrr']:.4f})")

    development = load_development_examples()
    test = load_sealed_test(development)
    print(f"Development: {development['seq_id'].nunique():,} sequences  |  "
          f"sealed test: {test['seq_id'].nunique():,} sequences, {len(test):,} examples\n")

    unseen_labels = sorted(set(test["next"].astype(str)) - set(artifacts.label_classes))
    models = {
        "B1_Majority": MajorityAdapter().fit(development),
        "B4_Markov2": Markov2Adapter().fit(development),
        "B5_PrefixSpan": PrefixSpanAdapter().fit(development),
        "LightGBM_shipped": ShippedModel(artifacts),
    }

    summary_rows, seq_scores = [], {}
    for name, model in models.items():
        scored = score_rankings(model.rank(test), test)
        seq_scores[name] = per_sequence(scored)
        metrics = aggregate(scored)
        summary_rows.append({"model": name, **{k: round(v, 4) for k, v in metrics.items()}})
        print(f"  {name:<18} seq_mrr={metrics['seq_mrr']:.4f}  top1={metrics['seq_top_1']:.4f}  "
              f"top3={metrics['seq_top_3']:.4f}  top5={metrics['seq_top_5']:.4f}  "
              f"macro_recall={metrics['seq_macro_recall']:.4f}")
    summary = pd.DataFrame(summary_rows)

    paired = pd.DataFrame([
        paired_compare(seq_scores["LightGBM_shipped"], seq_scores[b], "LightGBM_shipped", b)
        for b in ("B4_Markov2", "B5_PrefixSpan", "B1_Majority")
    ])
    calibration = calibration_on_test(models["LightGBM_shipped"], test,
                                      float(artifacts.calibration.get("temperature", 1.0)))

    lgb_mrr = float(summary.set_index("model").loc["LightGBM_shipped", "seq_mrr"])
    primary = paired.iloc[0]
    verdicts = {
        "primary_lightgbm_beats_markov2": bool(primary["ci_2.5"] > 0),
        "consistency_within_band": bool(CONSISTENCY_BAND[0] <= lgb_mrr <= CONSISTENCY_BAND[1]),
        "calibration_improves": bool(calibration["ece_after"] < calibration["ece_before"]),
    }

    print("\nPaired over test sequences (LightGBM minus baseline, seq MRR):")
    for _, row in paired.iterrows():
        print(f"  vs {row['model_b']:<14} {row['mean_diff']:+.4f}  "
              f"95% CI [{row['ci_2.5']:+.4f}, {row['ci_97.5']:+.4f}]")
    print(f"\nCalibration on test: ECE {calibration['ece_before']:.4f} -> "
          f"{calibration['ece_after']:.4f}; stated {calibration['mean_confidence_after']:.3f} "
          f"vs observed {calibration['observed_accuracy']:.3f}")
    print(f"Test labels outside the model's classes: {len(unseen_labels)} {unseen_labels}")
    print("\nPre-registered predictions (DEC-26):")
    print(f"  1. LightGBM beats Markov-2, CI excludes zero:    {verdicts['primary_lightgbm_beats_markov2']}")
    print(f"  2. Test MRR {lgb_mrr:.4f} in [{CONSISTENCY_BAND[0]:.4f}, {CONSISTENCY_BAND[1]:.4f}]: "
          f"{verdicts['consistency_within_band']}")
    print(f"  3. Temperature scaling lowers ECE on test:       {verdicts['calibration_improves']}")

    summary.to_csv(OUT_DIR / "sealed_test_summary.csv", index=False)
    paired.to_csv(OUT_DIR / "sealed_test_paired.csv", index=False)
    record = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "forced": bool(args.force),
        "decision": "DEC-26",
        "model_built_at": card["built_at"],
        "cv_seq_mrr": EXPECTED_CV_MRR,
        "test_sequences": int(test["seq_id"].nunique()),
        "test_examples": int(len(test)),
        "unseen_test_labels": unseen_labels,
        "summary": summary_rows,
        "paired": paired.to_dict(orient="records"),
        "calibration": calibration,
        "consistency_band": list(CONSISTENCY_BAND),
        "verdicts": verdicts,
    }
    MARKER.write_text(json.dumps(record, indent=2) + "\n")
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
