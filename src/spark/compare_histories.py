"""Compare Python and local Spark SQL history fitting on identical fold-0 rows."""
from collections import Counter, defaultdict
from statistics import median
from time import perf_counter

import pandas as pd
from pyspark.sql import functions as F

from src.eval import history_predictors as history
from src.spark.session import RESULTS, spark_session


def spark_tables(frame, prior):
    counts = (frame.selectExpr("prefix", "next", "dup_count",
                               "explode(sequence(1, least(8, size(prefix)))) AS depth")
              .selectExpr("slice(prefix, -depth, depth) AS context", "next", "dup_count")
              .groupBy("context", "next").agg(F.sum("dup_count").alias("n")))
    tables = defaultdict(Counter)
    vocab = set(prior)
    for row in counts.collect():
        tables[tuple(row.context)][row.next] = row.n
        vocab.update((row.context[-1], row.next))
    return tables, vocab


def main():
    d = history.d
    examples = d.load_development_examples()
    _, train, valid = next(d.development_folds(examples))
    fit, score = examples.iloc[train], examples.iloc[valid]
    prior = d.build_singleton_prior(d.config.SIGHTINGS_DATA_PATH)
    spark = spark_session(app="history-comparison", cores="4")
    try:
        rows = [(list(r.prefix), r.next, int(r.dup_count)) for r in fit.itertuples()]
        frame = spark.createDataFrame(rows, ["prefix", "next", "dup_count"]).cache()
        assert frame.count() == len(fit)
        outputs = []
        for engine, train_model in [("Python", lambda: history.fit_tables(fit, prior)),
                                    ("Spark SQL", lambda: spark_tables(frame, prior))]:
            times = []
            for repeat in range(4):
                start = perf_counter()
                tables, vocab = train_model()
                if repeat:
                    times.append(perf_counter() - start)
            if engine == "Python":
                reference = tables, vocab
            elif (tables, vocab) != reference:
                raise ValueError("Fitted histories differ")
            result = history.evaluate(tables, vocab, score, prior)
            result["engine"] = engine
            result["shared_fit_median_s"] = median(times)
            outputs.append(result)
        table = pd.concat(outputs, ignore_index=True)
        RESULTS.mkdir(parents=True, exist_ok=True)
        table.to_csv(RESULTS / "fold0_history_comparison.csv", index=False)
        print(table.round(4).to_string(index=False))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
