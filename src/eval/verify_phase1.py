"""Check development Parquet against the training examples and reproduce fold 0.

Run from the project root with python -m src.eval.verify_phase1.
"""
from collections import Counter

import pandas as pd

from src.eval.diagnostics import (
    ROOT, MarkovOrder1, MarkovOrder2, aggregate, build_singleton_prior, config,
    development_folds, load_development_examples, mask_seen, score_rankings,
)
from db.load import seq_hash


def main():
    reference = load_development_examples()
    gold = pd.read_parquet(ROOT / "data/lake/gold/examples",
                           filters=[("split", "in", list(config.DEV_SPLITS))])
    expected = Counter((seq_hash(row.full_seq), row.prefix_len, tuple(row.prefix),
                        row.next, row.source_split, row.dup_count)
                       for row in reference.itertuples())
    actual = Counter((row.seq_hash, row.prefix_len, tuple(row.prefix), row.next,
                      row.split, row.dup_count) for row in gold.itertuples())
    if actual != expected or any(n != 1 for n in expected.values()):
        raise ValueError("Prefix examples disagree or contain duplicate records")

    fold, fit_idx, score_idx = next(development_folds(reference))
    fit, score = reference.iloc[fit_idx], reference.iloc[score_idx]
    if set(fit.seq_id) & set(score.seq_id):
        raise ValueError("Sequence overlap in fold 0")
    prior = build_singleton_prior(config.SIGHTINGS_DATA_PATH)
    first = MarkovOrder1(k=0.001, fallback_counts=prior)
    first.fit(fit)
    second = MarkovOrder2(m=5, k1=0.001, fallback_counts=prior)
    second.fit(fit, markov1=first)
    rankings = [mask_seen(second.predict(prefix), prefix) for prefix in score.prefix]
    metrics = aggregate(score_rankings(rankings, score))
    recorded = pd.read_csv(ROOT / "results/diagnostics/naive_bayes_and_references.csv")
    baseline = recorded.query("fold == @fold and model == 'B4_Markov2'").iloc[0]
    for metric, value in metrics.items():
        if round(value, 4) != baseline[metric]:
            raise ValueError(f"{metric}: {value} disagrees with {baseline[metric]}")
    print(f"Matched {len(gold)} examples from {reference.seq_id.nunique()} sequences.")
    for label, frame in [("Fit", fit), ("Score", score)]:
        print(f"{label}: {len(frame)} examples, {frame.seq_id.nunique()} sequences")
    print({metric: round(value, 4) for metric, value in metrics.items()})
    sample = gold[gold.seq_hash == seq_hash(reference.iloc[0].full_seq)]
    print(sample.sort_values("prefix_len")[["prefix", "next"]].to_string(index=False))


if __name__ == "__main__":
    main()
