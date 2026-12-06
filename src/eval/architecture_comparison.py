"""5-fold offline model comparison: Markov-2, LightGBM, PySpark MLP, Causal Transformer.

Run from the repository root:
  python -m src.eval.architecture_comparison

Evaluates whether learning whole-prefix order (Causal Transformer) improves
next-technique ranking beyond presence + length (SparkMLP_PresenceLen) and
presence + length + last-two (SparkMLP_PresenceLenLast2, LightGBM_grid9).

Strict split isolation:
  - Calls ``assert_test_sealed()`` before loading development data.
  - Rebuilds vocabularies, encoders, and weights strictly from each fold's
    training split.
  - Records candidate coverage, training time, single-request latency, and
    prefix-length breakdowns alongside sequence-balanced metrics.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for p in [str(ROOT), str(SRC), str(SRC / "core"), str(SRC / "models"),
          str(SRC / "mining"), str(SRC / "eval")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import config
from adapters import Markov2Adapter, SklearnProbaAdapter
from causal_transformer_predictor import CausalTransformerAdapter, load_silver_sequences
from cv import assert_test_sealed, development_folds, load_development_examples
from cv_harness import aggregate, score_rankings
from diagnostics import _lightgbm
from spark_mlp_predictor import SparkMLPAdapter, get_spark_session


def _candidate_coverage(vocab: set[str], score_df: pd.DataFrame) -> float:
    """Sequence-weighted fraction of targets in model vocab minus prefix."""
    weights = 1.0 / score_df.groupby("seq_id")["seq_id"].transform("size").to_numpy(float)
    covered = np.array(
        [
            str(nxt) in (vocab - set(pfx))
            for pfx, nxt in zip(score_df["prefix"], score_df["next"])
        ],
        dtype=float,
    )
    return float(np.sum(weights * covered) / np.sum(weights))


def _measure_single_latency_ms(adapter, prefixes: list[list[str]], n_warmup: int = 3) -> float:
    """Median single-request inference latency (ms) over sampled prefixes."""
    for p in prefixes[:n_warmup]:
        if hasattr(adapter, "predict_single"):
            adapter.predict_single(p)
        else:
            adapter.rank(pd.DataFrame({"prefix": [p]}))

    times_ms = []
    for p in prefixes:
        t0 = time.perf_counter()
        if hasattr(adapter, "predict_single"):
            adapter.predict_single(p)
        else:
            adapter.rank(pd.DataFrame({"prefix": [p]}))
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times_ms))


def _adapter_vocab(adapter) -> set[str]:
    if hasattr(adapter, "vocab"):
        return set(adapter.vocab)
    if hasattr(adapter, "m2"):
        return set(adapter.m2.vocab)
    if hasattr(adapter, "encoder"):
        return set(adapter.encoder.classes_.tolist())
    raise AttributeError(f"Cannot determine vocabulary for {adapter.name}")


def _length_breakdown(scored_all: pd.DataFrame) -> pd.DataFrame:
    """Pooled 5-fold breakdown by prefix length."""
    rows = []
    buckets = [
        ("len_2", scored_all["prefix_len"] == 2),
        ("len_3_4", (scored_all["prefix_len"] >= 3) & (scored_all["prefix_len"] <= 4)),
        ("len_5plus", scored_all["prefix_len"] >= 5),
        ("len_3plus_all", scored_all["prefix_len"] >= 3),
    ]
    for model_name, grp in scored_all.groupby("model", sort=False):
        for bucket_name, mask in buckets:
            sub = grp.loc[mask[grp.index]]
            if sub.empty:
                continue
            seq_grp = sub.groupby("seq_id", sort=True)[["rr", "top_3", "covered"]].mean()
            rows.append({
                "model": model_name,
                "length_bucket": bucket_name,
                "n_examples": int(len(sub)),
                "n_sequences": int(len(seq_grp)),
                "seq_top_3": round(float(seq_grp["top_3"].mean()), 4),
                "seq_mrr": round(float(seq_grp["rr"].mean()), 4),
                "seq_coverage": round(float(seq_grp["covered"].mean()), 4),
            })
    return pd.DataFrame(rows)


def main():
    assert_test_sealed()
    examples = load_development_examples()
    spark = get_spark_session("attackcast_arch_comparison")
    silver_sequences = load_silver_sequences(spark=spark)

    factories = [
        ("B4_Markov2", lambda: Markov2Adapter(m=5, k=0.001)),
        ("LightGBM_grid9", lambda: SklearnProbaAdapter(_lightgbm, "LightGBM_grid9")),
        ("SparkMLP_PresenceLen", lambda: SparkMLPAdapter("presence_len", hidden_dim=64, max_iter=100, spark=spark)),
        ("SparkMLP_PresenceLenLast2", lambda: SparkMLPAdapter("presence_len_last2", hidden_dim=64, max_iter=100, spark=spark)),
        ("CausalTransformer", lambda: CausalTransformerAdapter(silver_sequences=silver_sequences)),
    ]

    fold_rows = []
    scored_pieces = []
    latencies: dict[str, float] = {}

    try:
        for fold, fit_idx, score_idx in development_folds(examples):
            fit_df = examples.iloc[fit_idx].reset_index(drop=True)
            score_df = examples.iloc[score_idx].reset_index(drop=True)
            sample_prefixes = [list(p) for p in score_df["prefix"].iloc[:30]]

            for name, factory in factories:
                adapter = factory()
                t0 = time.perf_counter()
                adapter.fit(fit_df)
                train_time_s = time.perf_counter() - t0

                rankings = adapter.rank(score_df)
                scored = score_rankings(rankings, score_df)
                vocab = _adapter_vocab(adapter)
                scored["covered"] = [
                    str(nxt) in (vocab - set(pfx))
                    for pfx, nxt in zip(score_df["prefix"], score_df["next"])
                ]
                scored["prefix_len"] = score_df["prefix_len"].to_numpy()
                scored["model"] = name
                scored["fold"] = fold
                scored_pieces.append(scored)

                metrics = aggregate(scored)
                cov = _candidate_coverage(vocab, score_df)
                if fold == 0:
                    latencies[name] = _measure_single_latency_ms(adapter, sample_prefixes)

                fold_rows.append({
                    "model": name,
                    "fold": fold,
                    "seq_top_1": round(metrics["seq_top_1"], 4),
                    "seq_top_3": round(metrics["seq_top_3"], 4),
                    "seq_top_5": round(metrics["seq_top_5"], 4),
                    "seq_mrr": round(metrics["seq_mrr"], 4),
                    "seq_macro_recall": round(metrics["seq_macro_recall"], 4),
                    "seq_macro_f1": round(metrics["seq_macro_f1"], 4),
                    "seq_coverage": round(cov, 4),
                    "train_time_s": round(train_time_s, 3),
                })
                print(
                    f"[fold {fold}] {name:26s} | top3={metrics['seq_top_3']:.4f} "
                    f"mrr={metrics['seq_mrr']:.4f} cov={cov:.4f} time={train_time_s:.2f}s"
                )
    finally:
        spark.stop()

    cv_df = pd.DataFrame(fold_rows)
    scored_all = pd.concat(scored_pieces, ignore_index=True)
    length_df = _length_breakdown(scored_all)

    metric_cols = [
        "seq_top_1", "seq_top_3", "seq_top_5", "seq_mrr",
        "seq_macro_recall", "seq_macro_f1", "seq_coverage", "train_time_s",
    ]
    summary_df = (
        cv_df.groupby("model", sort=False)[metric_cols]
        .agg(["mean", "std"])
    )
    summary_flat = pd.DataFrame({"model": summary_df.index})
    for col in metric_cols:
        summary_flat[f"{col}_mean"] = summary_df[(col, "mean")].round(4).to_numpy()
        summary_flat[f"{col}_std"] = summary_df[(col, "std")].round(4).to_numpy()
    summary_flat["infer_latency_ms_fold0"] = [
        round(latencies[m], 3) for m in summary_flat["model"]
    ]

    out_dir = config.COMPARISON_RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cv_df.to_csv(out_dir / "architecture_comparison_cv.csv", index=False)
    summary_flat.to_csv(out_dir / "architecture_comparison_summary.csv", index=False)
    length_df.to_csv(out_dir / "architecture_comparison_by_length.csv", index=False)

    print("\n=== 5-Fold CV Summary ===")
    print(summary_flat[[
        "model", "seq_top_3_mean", "seq_top_3_std", "seq_mrr_mean",
        "seq_macro_recall_mean", "seq_coverage_mean", "train_time_s_mean",
        "infer_latency_ms_fold0",
    ]].to_string(index=False))

    print("\n=== Pooled 5-Fold Prefix-Length Breakdown ===")
    print(length_df.to_string(index=False))
    print(f"\nSaved comparison CSVs to {out_dir}")


if __name__ == "__main__":
    main()
