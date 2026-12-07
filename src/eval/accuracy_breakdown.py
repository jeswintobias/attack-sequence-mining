"""Reproduce fold 0 and diagnose top-three misses. Run with python -m src.eval.accuracy_breakdown."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.eval import diagnostics as d


def summarize(rows):
    weights = rows.weight
    both = rows.markov_covered & rows.tree_covered
    summary = {"examples": len(rows), "sequences": rows.seq_id.nunique(),
               "jointly_covered": int(both.sum())}
    for model in ("markov", "tree"):
        covered, hit = rows[f"{model}_covered"], rows[f"{model}_hit"]
        summary[f"{model}_coverage"] = np.average(covered, weights=weights)
        summary[f"{model}_top3"] = np.average(hit, weights=weights)
        summary[f"{model}_top3_if_covered"] = weights[hit].sum() / weights[covered].sum() if covered.any() else np.nan
        summary[f"{model}_uncovered_misses"] = int((~covered).sum())
        summary[f"{model}_total_misses"] = int((~hit).sum())
    for label, mask in {"both": rows.tree_hit & rows.markov_hit,
                        "tree_only": rows.tree_hit & ~rows.markov_hit,
                        "markov_only": rows.markov_hit & ~rows.tree_hit,
                        "neither": ~rows.tree_hit & ~rows.markov_hit}.items():
        summary[label + "_count"] = int((both & mask).sum())
        summary[label + "_rate"] = weights[both & mask].sum() / weights[both].sum() if both.any() else np.nan
    return summary


def main():
    examples = d.load_development_examples()
    _, train, validation = next(d.development_folds(examples))
    fit, score = (examples.iloc[i].reset_index(drop=True) for i in (train, validation))
    labels = LabelEncoder().fit(fit.next)
    vocabulary = sorted(set(labels.classes_) | {t for prefix in fit.prefix for t in prefix})
    tree = d._lightgbm()
    tree.fit(d._make_features(fit, vocabulary), labels.transform(fit.next),
             sample_weight=d._sequence_weights(fit))
    features = d._make_features(score, vocabulary)
    names = d._class_names(tree.classes_, labels.classes_)
    tree_ranks = d._ranked_labels(tree.predict_proba(features), names, d._seen_mask(features, names))
    prior = d.build_singleton_prior(d.config.SIGHTINGS_DATA_PATH)
    first = d.MarkovOrder1(k=0.001, fallback_counts=prior)
    first.fit(fit)
    second = d.MarkovOrder2(m=5, k1=0.001, fallback_counts=prior)
    second.fit(fit, markov1=first)
    rows = score[["seq_id", "prefix_len"]].copy()
    rows["weight"] = 1 / rows.groupby("seq_id").seq_id.transform("size")
    rows["support"] = [sum(second.trans2.get(tuple(p[-2:]), {}).values()) for p in score.prefix]
    recorded = pd.read_csv(d.OUT_DIR / "naive_bayes_and_references.csv").set_index("model")
    for model, label, rankings in [
        ("tree", "LightGBM_grid9", tree_ranks),
        ("markov", "B4_Markov2", [second.predict(p) for p in score.prefix]),
    ]:
        scored = d.score_rankings(rankings, score)
        for metric, value in d.aggregate(scored).items():
            if round(value, 4) != recorded.loc[label, metric]:
                raise ValueError(f"{label} baseline mismatch: {metric}")
        rows[model + "_covered"] = scored.rr > 0
        rows[model + "_hit"] = scored.top_3.astype(bool)

    groups = {"all": rows}
    for name, values, edges, labels in [
        ("length", rows.prefix_len, [1, 2, 4, np.inf], ["2", "3-4", "5+"]),
        ("support", rows.support, [-1, 0, 4, 49, np.inf], ["0", "1-4", "5-49", "50+"]),
    ]:
        for band, part in rows.groupby(pd.cut(values, edges, labels=labels), observed=True):
            groups[f"{name} {band}"] = part
    table = pd.DataFrame.from_dict({key: summarize(part) for key, part in groups.items()}, orient="index")
    table.to_csv(d.OUT_DIR / "fold0_accuracy_breakdown.csv", index_label="group")
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
