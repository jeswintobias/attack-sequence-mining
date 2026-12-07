"""Reproduce the fold-0 Markov-2 and LightGBM comparison on local PySpark.

Run with python -m src.spark.compare_models. Spark SQL fits the Markov counts.
A single Spark Python worker fits the existing LightGBM estimator; the trees
are not distributed across workers. This preserves the reference trainer.
"""
import os
from time import perf_counter

import pandas as pd
from pyspark.sql import functions as F

from src.eval import diagnostics as d
from db.load import seq_hash
from src.spark.session import RESULTS, layer, spark_session


def fit_tree_partition(rows):
    from src.eval import diagnostics as diag
    from sklearn.preprocessing import LabelEncoder

    frame = pd.DataFrame([row.asDict() for row in rows]).sort_values("row_id")
    train = frame[frame.is_fit].copy()
    score = frame[~frame.is_fit]
    train["full_seq"] = train["seq_hash"]
    labels = LabelEncoder().fit(train.next)
    vocabulary = sorted(set(labels.classes_) | {t for p in train.prefix for t in p})
    model = diag._lightgbm()
    model.fit(diag._make_features(train, vocabulary), labels.transform(train.next),
              sample_weight=diag._sequence_weights(train))
    features = diag._make_features(score, vocabulary)
    names = diag._class_names(model.classes_, labels.classes_)
    ranks = diag._ranked_labels(model.predict_proba(features), names, diag._seen_mask(features, names))
    for row_id, ranking in zip(score.row_id, ranks):
        yield int(row_id), ranking.tolist()


def main():
    reference = d.load_development_examples()
    _, fit_ids, score_ids = next(d.development_folds(reference))
    score = reference.iloc[score_ids]
    fit_hashes = {seq_hash(reference.iloc[i].full_seq) for i in fit_ids}
    row_map = [(seq_hash(row.full_seq), int(row.prefix_len), int(i))
               for i, row in enumerate(reference.itertuples())]
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(d.ROOT), os.environ.get("PYTHONPATH")]))
    spark = spark_session(app="fold0-model-comparison", cores="4")
    try:
        mapping = spark.createDataFrame([(h, n, i, h in fit_hashes) for h, n, i in row_map],
                                        ["seq_hash", "prefix_len", "row_id", "is_fit"])
        examples = (spark.read.parquet(str(layer("gold") / "examples"))
                    .where(F.col("split").isin(list(d.config.DEV_SPLITS)))
                    .join(F.broadcast(mapping), ["seq_hash", "prefix_len"]).cache())
        if examples.count() != len(reference) or examples.select("row_id").distinct().count() != len(reference):
            raise ValueError("Gold rows do not align with the development folds")
        prior = d.build_singleton_prior(d.config.SIGHTINGS_DATA_PATH)
        start = perf_counter()
        counts = (examples.where("is_fit")
                  .selectExpr("element_at(prefix,-2) as prev", "element_at(prefix,-1) as last",
                              "next", "dup_count")
                  .groupBy("prev", "last", "next").agg(F.sum("dup_count").alias("n")))
        first = d.MarkovOrder1(k=0.001, fallback_counts=prior)
        second = d.MarkovOrder2(m=5, k1=0.001, fallback_counts=prior)
        first.vocab.update(prior)
        for row in counts.collect():
            second.trans2[row.prev, row.last][row.next] = row.n
            first.trans[row.last][row.next] += row.n
            first.vocab.update([row.last, row.next])
        second.markov1, second.vocab = first, first.vocab
        markov = [second.predict(p) for p in score.prefix]
        markov_time = perf_counter() - start
        start = perf_counter()
        predictions = dict(examples.coalesce(1).rdd.mapPartitions(fit_tree_partition).collect())
        tree = [predictions[i] for i in score_ids]
        tree_time = perf_counter() - start
        baseline = pd.read_csv(d.OUT_DIR / "naive_bayes_and_references.csv").set_index("model")
        records = []
        for name, rankings, elapsed in [("B4_Markov2", markov, markov_time),
                                        ("LightGBM_grid9", tree, tree_time)]:
            values = d.aggregate(d.score_rankings(rankings, score))
            if any(round(v, 4) != baseline.loc[name, k] for k, v in values.items()):
                raise ValueError(f"{name}: mismatch against recorded reference: {values}")
            records.append({"model": name, "fold": 0, "seconds": elapsed, **values})
        table = pd.DataFrame(records)
        RESULTS.mkdir(exist_ok=True, parents=True)
        table.to_csv(RESULTS / "fold0_model_comparison.csv", index=False)
        print(table.to_string(index=False))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
