"""Development-fold evaluation of variable-history predictors for defensive forecasting."""
from collections import Counter, defaultdict
import pandas as pd
from src.eval import diagnostics as d


def fit_tables(fit, prior):
    tables = defaultdict(Counter)
    vocab = set(prior)
    for row in fit.itertuples():
        prefix = tuple(row.prefix)
        vocab.update((prefix[-1], row.next))
        for depth in range(1, min(8, len(prefix)) + 1):
            tables[prefix[-depth:]][row.next] += row.dup_count
    return tables, vocab


def evaluate(tables, vocab, score, prior, fold=0):
    records = []
    for name, depths, interpolate in [
        ("Fixed Markov-2", [1, 2], False),
        ("Longest supported history", [1, 2, 4, 8], False),
        ("Interpolated history (1,2)", [1, 2], True),
        ("Interpolated history (1,2,4,8)", [1, 2, 4, 8], True),
    ]:
        rankings = []
        for prefix in score.prefix:
            prefix = tuple(prefix)
            scores = {t: n / prior.total() for t, n in prior.items()}
            for depth in depths:
                if depth > len(prefix):
                    break
                counts = tables.get(prefix[-depth:])
                if not counts:
                    continue
                support = counts.total()
                if interpolate:
                    # Five observations of prior strength at each history length.
                    scores = {t: (counts[t] + 5 * scores.get(t, 0)) / (support + 5)
                              for t in vocab}
                elif depth == 1 or support >= 5:
                    scores = {t: counts[t] for t in vocab}
            rankings.append(sorted(scores, key=lambda t: (-scores[t], t)))
        metrics = d.aggregate(d.score_rankings(rankings, score))
        records.append({"model": name, "fold": fold, **metrics})
    return pd.DataFrame(records)


def main():
    examples = d.load_development_examples()
    prior = d.build_singleton_prior(d.config.SIGHTINGS_DATA_PATH)
    frames = []
    for fold, train, valid in d.development_folds(examples):
        fit, score = examples.iloc[train], examples.iloc[valid]
        tables, vocab = fit_tables(fit, prior)
        frames.append(evaluate(tables, vocab, score, prior, fold))
    results = pd.concat(frames, ignore_index=True)
    baseline = pd.read_csv(d.OUT_DIR / "naive_bayes_and_references.csv").set_index("model")
    for metric in results.filter(like="seq_").columns:
        if round(results.iloc[0][metric], 4) != baseline.loc["B4_Markov2", metric]:
            raise ValueError(f"Reference mismatch: {metric}")
    results.to_csv(d.OUT_DIR / "history_predictors_cv.csv", index=False)
    print(results.groupby("model")[list(results.filter(like="seq_").columns)].mean().round(4))
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
