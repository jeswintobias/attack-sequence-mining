"""Compare presence and positional features with Spark MLlib on development fold 0."""
from time import perf_counter

import numpy as np
import pandas as pd
from pyspark.ml.classification import MultilayerPerceptronClassifier
from pyspark.ml.linalg import Vectors

from src.eval import diagnostics as d
from src.spark.session import RESULTS, spark_session
from src.spark.transformer_fold0 import load_spark_rows


def main():
    reference = d.load_development_examples()
    _, fit_ids, score_ids = next(d.development_folds(reference))
    examples = load_spark_rows(reference)
    fit, score = examples.iloc[fit_ids], examples.iloc[score_ids]
    labels = sorted(set(fit.next))
    target = {label: i for i, label in enumerate(labels)}
    vocabulary = sorted({token for prefix in fit.prefix for token in prefix} | set(labels))
    train_features, score_features = (d._make_features(rows, vocabulary)
                                      for rows in (fit, score))
    spark = spark_session(app="mlp-fold0", cores="10")
    results = []
    try:
        for name, blocks in [("presence", 1), ("presence_last_two", 3)]:
            width = len(vocabulary) * blocks
            columns = [*train_features.columns[:width], "prefix_length"]
            train = spark.createDataFrame([
                (Vectors.dense(row), float(target[label]))
                for row, label in zip(train_features[columns].to_numpy(), fit.next)
            ], ["features", "label"]).cache()
            validation = spark.createDataFrame([
                (i, Vectors.dense(row))
                for i, row in enumerate(score_features[columns].to_numpy())
            ], ["id", "features"]).cache()
            train.count()
            validation.count()
            start = perf_counter()
            model = MultilayerPerceptronClassifier(layers=[width + 1, 32, len(labels)],
                                                  maxIter=60, seed=42).fit(train)
            fit_seconds = perf_counter() - start
            start = perf_counter()
            prediction = sorted(model.transform(validation).select("id", "probability").collect(),
                                key=lambda row: row.id)
            probabilities = np.stack([row.probability.toArray() for row in prediction])
            ranked = d._ranked_labels(probabilities, labels, d._seen_mask(score_features, labels))
            scoring_seconds = perf_counter() - start
            scored = d.score_rankings(ranked, reference.iloc[score_ids])
            results.append({"model": name, "fold": 0, "fit_seconds": fit_seconds,
                            "batch_score_seconds": scoring_seconds,
                            "candidate_coverage": float((scored.rr > 0).mean()),
                            **d.aggregate(scored)})
            train.unpersist()
            validation.unpersist()
    finally:
        spark.stop()
    table = pd.DataFrame(results)
    RESULTS.mkdir(exist_ok=True, parents=True)
    table.to_csv(RESULTS / "mlp_fold0.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
