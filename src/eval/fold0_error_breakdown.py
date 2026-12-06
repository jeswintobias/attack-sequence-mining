"""Fold-0 error and coverage breakdown: Markov-2 vs LightGBM_grid9.

Run from the repository root:
  python -m src.eval.fold0_error_breakdown

Diagnoses the 10.23 percentage-point top-3 accuracy gap on development fold 0
(Markov-2: 55.48% vs LightGBM_grid9: 65.71%) by answering three questions:
1. When the true next technique misses top-3, how often was it outside the
   model's candidate set?
2. When both models can predict the answer, how often does each win while the
   other misses?
3. Do those differences concentrate in long prefixes (>= 3) or in low-support
   contexts / transitions?

Strict split isolation: fits on fold-0 training split only, scores on fold-0
validation split only. Never touches the sealed test split.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for p in [str(ROOT), str(SRC), str(SRC / "core"), str(SRC / "models"),
          str(SRC / "mining"), str(SRC / "eval")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import config
from baselines import MarkovOrder1, MarkovOrder2, build_singleton_prior, mask_seen
from cv import assert_test_sealed, development_folds, load_development_examples
from cv_harness import aggregate, score_rankings
from diagnostics import OUT_DIR, _lightgbm
from lightgbm_predictor import (_class_names, _make_features, _ranked_labels,
                                _seen_mask, _sequence_weights)


def _fit_and_score_fold0(examples: pd.DataFrame):
    """Fit Markov-2 and LightGBM_grid9 on fold-0 train and score fold-0 val."""
    fold, fit_idx, score_idx = next(development_folds(examples))
    fit = examples.iloc[fit_idx].reset_index(drop=True)
    score = examples.iloc[score_idx].reset_index(drop=True)
    if set(fit["seq_id"]) & set(score["seq_id"]):
        raise ValueError("Sequence overlap between fit and score in fold 0")

    # 1. LightGBM_grid9 (exact setup from diagnostics.py)
    encoder = LabelEncoder().fit(fit["next"].astype(str))
    y = encoder.transform(fit["next"].astype(str))
    techniques = sorted(
        set(fit["next"].astype(str)) | {t for p in fit["prefix"] for t in p}
    )
    X_fit = _make_features(fit, techniques)
    X_score = _make_features(score, techniques)
    weights = _sequence_weights(fit)
    names = np.asarray(encoder.classes_, dtype=object)

    lgb_model = _lightgbm()
    lgb_model.fit(X_fit, y, sample_weight=weights)
    class_names = _class_names(lgb_model.classes_, names)
    proba = lgb_model.predict_proba(X_score)
    lgb_ranked = _ranked_labels(proba, class_names, _seen_mask(X_score, class_names))
    lgb_rankings = [row.tolist() for row in lgb_ranked]
    lgb_scored = score_rankings(lgb_rankings, score)

    # 2. Markov-2 (exact setup from diagnostics.py / verify_phase1.py)
    prior = build_singleton_prior(config.SIGHTINGS_DATA_PATH)
    m1 = MarkovOrder1(k=0.001, fallback_counts=prior)
    m1.fit(fit)
    m2 = MarkovOrder2(m=5, k1=0.001, fallback_counts=prior)
    m2.fit(fit, markov1=m1)
    m2_rankings = [mask_seen(m2.predict(p), p) for p in score["prefix"]]
    m2_scored = score_rankings(m2_rankings, score)

    # Verify exact agreement with recorded baseline metrics
    recorded = pd.read_csv(OUT_DIR / "naive_bayes_and_references.csv")
    for model_name, scored_df in [("LightGBM_grid9", lgb_scored), ("B4_Markov2", m2_scored)]:
        metrics = aggregate(scored_df)
        expected = recorded.query("fold == @fold and model == @model_name").iloc[0]
        for metric_key in ("seq_mrr", "seq_top_1", "seq_top_3", "seq_top_5"):
            if round(metrics[metric_key], 4) != expected[metric_key]:
                raise ValueError(
                    f"{model_name} {metric_key}={metrics[metric_key]:.4f} "
                    f"disagrees with recorded {expected[metric_key]}"
                )

    return fit, score, m1, m2, set(class_names.tolist()), m2_rankings, lgb_rankings, m2_scored, lgb_scored


def _build_per_example_frame(
    fit: pd.DataFrame,
    score: pd.DataFrame,
    m1: MarkovOrder1,
    m2: MarkovOrder2,
    lgb_vocab: set[str],
    m2_rankings: list[list[str]],
    lgb_rankings: list[list[str]],
    m2_scored: pd.DataFrame,
    lgb_scored: pd.DataFrame,
) -> pd.DataFrame:
    """Build per-example diagnostic table with coverage, hits, length, and support."""
    # Sequence weight: each unique sequence contributes 1.0 total across its prefixes
    seq_sizes = score.groupby("seq_id")["seq_id"].transform("size").to_numpy(dtype=float)
    seq_weights = 1.0 / seq_sizes

    # Training-set transition counts (raw example counts and dup_count-weighted)
    unigram_trans_weighted = Counter()
    for pfx, nxt, w in zip(fit["prefix"], fit["next"], fit["dup_count"]):
        unigram_trans_weighted[(pfx[-1], str(nxt))] += float(w)

    rows = []
    for i, row in enumerate(score.itertuples()):
        prefix = list(row.prefix)
        prefix_set = set(prefix)
        target = str(row.next)

        # Candidate sets after masking seen techniques
        m2_cands = m2.vocab - prefix_set
        lgb_cands = lgb_vocab - prefix_set

        m2_covered = target in m2_cands
        lgb_covered = target in lgb_cands

        m2_top3 = bool(m2_scored.iloc[i]["top_3"])
        lgb_top3 = bool(lgb_scored.iloc[i]["top_3"])

        # Bigram context support in fit (dup_count-weighted, matching MarkovOrder2.m=5)
        if len(prefix) >= 2:
            ctx = (prefix[-2], prefix[-1])
            bigram_ctx_obs = float(sum(m2.trans2[ctx].values())) if ctx in m2.trans2 else 0.0
            bigram_trans_obs = float(m2.trans2[ctx].get(target, 0)) if ctx in m2.trans2 else 0.0
        else:
            bigram_ctx_obs = -1.0  # length-1 prefix has no bigram
            bigram_trans_obs = 0.0

        unigram_ctx_obs = float(sum(m1.trans[prefix[-1]].values())) if prefix[-1] in m1.trans else 0.0
        unigram_trans_obs = unigram_trans_weighted.get((prefix[-1], target), 0.0)

        if len(prefix) == 1:
            ctx_regime = "len_1_no_bigram"
        elif bigram_ctx_obs == 0:
            ctx_regime = "unseen_bigram_0"
        elif bigram_ctx_obs < m2.m:
            ctx_regime = "low_bigram_1_to_4"
        else:
            ctx_regime = "supported_bigram_5plus"

        if unigram_trans_obs == 0:
            trans_bucket = "0_unseen"
        elif unigram_trans_obs == 1:
            trans_bucket = "1_single"
        elif unigram_trans_obs < 5:
            trans_bucket = "2_to_4"
        else:
            trans_bucket = "5plus"

        rows.append({
            "seq_id": row.seq_id,
            "seq_weight": seq_weights[i],
            "prefix_len": int(row.prefix_len),
            "len_bucket": "1" if row.prefix_len == 1 else ("2" if row.prefix_len == 2 else "3+"),
            "target": target,
            "target_in_prefix": target in prefix_set,
            "m2_covered": m2_covered,
            "lgb_covered": lgb_covered,
            "both_covered": m2_covered and lgb_covered,
            "m2_top3": m2_top3,
            "lgb_top3": lgb_top3,
            "m2_top1": bool(m2_scored.iloc[i]["top_1"]),
            "lgb_top1": bool(lgb_scored.iloc[i]["top_1"]),
            "m2_rr": float(m2_scored.iloc[i]["rr"]),
            "lgb_rr": float(lgb_scored.iloc[i]["rr"]),
            "bigram_ctx_obs": bigram_ctx_obs,
            "bigram_trans_obs": bigram_trans_obs,
            "unigram_ctx_obs": unigram_ctx_obs,
            "unigram_trans_obs": unigram_trans_obs,
            "ctx_regime": ctx_regime,
            "trans_bucket": trans_bucket,
        })
    return pd.DataFrame(rows)


def _coverage_and_miss_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Q1: Candidate coverage, covered top-3 accuracy, and miss decomposition."""
    total_w = df["seq_weight"].sum()
    rows = []
    for name, cov_col, hit_col in [
        ("B4_Markov2", "m2_covered", "m2_top3"),
        ("LightGBM_grid9", "lgb_covered", "lgb_top3"),
    ]:
        cov = df[cov_col]
        hit = df[hit_col]
        miss = ~hit
        miss_oob = miss & (~cov)
        miss_in = miss & cov

        n_ex = len(df)
        n_cov = int(cov.sum())
        n_hit = int(hit.sum())
        n_miss = int(miss.sum())
        n_miss_oob = int(miss_oob.sum())
        n_miss_in = int(miss_in.sum())

        w_cov = df.loc[cov, "seq_weight"].sum()
        w_hit = df.loc[hit, "seq_weight"].sum()
        w_miss = df.loc[miss, "seq_weight"].sum()
        w_miss_oob = df.loc[miss_oob, "seq_weight"].sum()
        w_miss_in = df.loc[miss_in, "seq_weight"].sum()

        rows.append({
            "model": name,
            "n_examples": n_ex,
            "n_sequences": round(total_w, 1),
            "ex_coverage": round(n_cov / n_ex, 4),
            "ex_top3": round(n_hit / n_ex, 4),
            "ex_top3_when_covered": round(n_hit / n_cov, 4) if n_cov else 0.0,
            "ex_misses": n_miss,
            "ex_miss_outside_cand": n_miss_oob,
            "ex_miss_outside_cand_pct": round(n_miss_oob / n_miss, 4) if n_miss else 0.0,
            "ex_miss_in_cand": n_miss_in,
            "ex_miss_in_cand_pct": round(n_miss_in / n_miss, 4) if n_miss else 0.0,
            "seq_coverage": round(w_cov / total_w, 4),
            "seq_top3": round(w_hit / total_w, 4),
            "seq_top3_when_covered": round(w_hit / w_cov, 4) if w_cov else 0.0,
            "seq_miss_outside_cand_pct": round(w_miss_oob / w_miss, 4) if w_miss else 0.0,
            "seq_miss_in_cand_pct": round(w_miss_in / w_miss, 4) if w_miss else 0.0,
        })
    return pd.DataFrame(rows)


def _pairwise_overlap(df: pd.DataFrame, subset_name: str) -> dict:
    """Q2: 2x2 top-3 hit overlap between LightGBM_grid9 and B4_Markov2."""
    n = len(df)
    w_tot = df["seq_weight"].sum()
    lgb = df["lgb_top3"]
    m2 = df["m2_top3"]

    both = lgb & m2
    only_lgb = lgb & (~m2)
    only_m2 = (~lgb) & m2
    neither = (~lgb) & (~m2)

    return {
        "subset": subset_name,
        "n_examples": n,
        "seq_weight_sum": round(float(w_tot), 2),
        "ex_both_right": round(float(both.mean()), 4),
        "ex_only_lightgbm": round(float(only_lgb.mean()), 4),
        "ex_only_markov2": round(float(only_m2.mean()), 4),
        "ex_neither": round(float(neither.mean()), 4),
        "ex_union_top3": round(float((both | only_lgb | only_m2).mean()), 4),
        "seq_both_right": round(float(df.loc[both, "seq_weight"].sum() / w_tot), 4),
        "seq_only_lightgbm": round(float(df.loc[only_lgb, "seq_weight"].sum() / w_tot), 4),
        "seq_only_markov2": round(float(df.loc[only_m2, "seq_weight"].sum() / w_tot), 4),
        "seq_neither": round(float(df.loc[neither, "seq_weight"].sum() / w_tot), 4),
        "seq_union_top3": round(float(df.loc[both | only_lgb | only_m2, "seq_weight"].sum() / w_tot), 4),
        "seq_gap_lgb_minus_m2": round(
            float((df.loc[only_lgb, "seq_weight"].sum() - df.loc[only_m2, "seq_weight"].sum()) / w_tot),
            4,
        ),
    }


def _slice_breakdown(df: pd.DataFrame, group_col: str, order: list[str]) -> pd.DataFrame:
    """Q3: Accuracy and pairwise win/loss rates across prefix length or support."""
    total_w = df["seq_weight"].sum()
    rows = []
    for val in order:
        sub = df[df[group_col] == val]
        if sub.empty:
            continue
        w = sub["seq_weight"].sum()
        lgb = sub["lgb_top3"]
        m2 = sub["m2_top3"]
        only_lgb = lgb & (~m2)
        only_m2 = (~lgb) & m2
        both = lgb & m2

        # Also compute on both_covered within this slice
        cov_sub = sub[sub["both_covered"]]
        w_cov = cov_sub["seq_weight"].sum()
        cov_only_lgb = cov_sub["lgb_top3"] & (~cov_sub["m2_top3"])
        cov_only_m2 = (~cov_sub["lgb_top3"]) & cov_sub["m2_top3"]

        rows.append({
            "dimension": group_col,
            "bucket": val,
            "n_examples": len(sub),
            "seq_share": round(float(w / total_w), 4),
            "seq_m2_cov": round(float(sub.loc[sub["m2_covered"], "seq_weight"].sum() / w), 4),
            "seq_lgb_cov": round(float(sub.loc[sub["lgb_covered"], "seq_weight"].sum() / w), 4),
            "seq_m2_top3": round(float(sub.loc[m2, "seq_weight"].sum() / w), 4),
            "seq_lgb_top3": round(float(sub.loc[lgb, "seq_weight"].sum() / w), 4),
            "seq_gap_lgb_minus_m2": round(
                float((sub.loc[lgb, "seq_weight"].sum() - sub.loc[m2, "seq_weight"].sum()) / w),
                4,
            ),
            "seq_both_right": round(float(sub.loc[both, "seq_weight"].sum() / w), 4),
            "seq_only_lgb": round(float(sub.loc[only_lgb, "seq_weight"].sum() / w), 4),
            "seq_only_m2": round(float(sub.loc[only_m2, "seq_weight"].sum() / w), 4),
            "cov_only_lgb": round(float(cov_sub.loc[cov_only_lgb, "seq_weight"].sum() / w_cov), 4) if w_cov else 0.0,
            "cov_only_m2": round(float(cov_sub.loc[cov_only_m2, "seq_weight"].sum() / w_cov), 4) if w_cov else 0.0,
        })
    return pd.DataFrame(rows)


def main():
    assert_test_sealed()
    examples = load_development_examples()
    fit, score, m1, m2, lgb_vocab, m2_rankings, lgb_rankings, m2_scored, lgb_scored = (
        _fit_and_score_fold0(examples)
    )
    df = _build_per_example_frame(
        fit, score, m1, m2, lgb_vocab, m2_rankings, lgb_rankings, m2_scored, lgb_scored
    )

    q1 = _coverage_and_miss_breakdown(df)
    q2 = pd.DataFrame([
        _pairwise_overlap(df, "all_fold0_examples"),
        _pairwise_overlap(df[df["both_covered"]], "both_covered_examples"),
    ])
    q3_len = _slice_breakdown(df, "len_bucket", ["1", "2", "3+"])
    q3_ctx = _slice_breakdown(
        df,
        "ctx_regime",
        ["len_1_no_bigram", "unseen_bigram_0", "low_bigram_1_to_4", "supported_bigram_5plus"],
    )
    q3_trans = _slice_breakdown(
        df,
        "trans_bucket",
        ["0_unseen", "1_single", "2_to_4", "5plus"],
    )
    q3 = pd.concat([q3_len, q3_ctx, q3_trans], ignore_index=True)

    q1.to_csv(OUT_DIR / "fold0_coverage.csv", index=False)
    q2.to_csv(OUT_DIR / "fold0_overlap_top3.csv", index=False)
    q3.to_csv(OUT_DIR / "fold0_slices.csv", index=False)

    print("=== Q1: Candidate coverage & top-3 miss breakdown (fold 0) ===")
    print(q1.to_string(index=False))
    print("\n=== Q2: Top-3 pairwise overlap (all vs both_covered, fold 0) ===")
    print(q2.to_string(index=False))
    print("\n=== Q3: Breakdown by prefix length & training support (fold 0) ===")
    print(q3.to_string(index=False))
    print(f"\nAny target already in prefix: {int(df['target_in_prefix'].sum())}")
    print(f"Saved breakdown CSVs to {OUT_DIR}")


if __name__ == "__main__":
    main()
