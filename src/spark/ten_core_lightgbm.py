"""Local ten-core LightGBM benchmark. Run python -m src.spark.ten_core_lightgbm."""
import os
import socket
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from pyspark import BarrierTaskContext
from sklearn.preprocessing import LabelEncoder

from src.eval import diagnostics as d
from src.spark.session import RESULTS, spark_session


def train_shard(iterator, params, rounds, workers):
    """One native data-parallel learner per Spark barrier task."""
    ctx = BarrierTaskContext.get()
    shard = list(iterator)
    X, y, weights = zip(*shard)
    data = lgb.Dataset(np.stack(X), label=np.asarray(y), weight=np.asarray(weights))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        addresses = ctx.allGather(f"127.0.0.1:{port}")
    ctx.barrier()
    settings = dict(params, num_threads=10 // workers, tree_learner="data",
                    num_machines=workers, time_out=1, local_listen_port=port, machines=",".join(addresses))
    model = lgb.train(settings, data, num_boost_round=rounds)
    try:
        if ctx.partitionId() == 0:
            yield model.model_to_string()
    finally:
        model.free_network()


def main():
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(d.ROOT), os.getenv("PYTHONPATH")]))
    examples = d.load_development_examples()
    _, train, valid = next(d.development_folds(examples))
    fit, score = examples.iloc[train], examples.iloc[valid]
    labels = LabelEncoder().fit(fit.next)
    vocab = sorted(set(labels.classes_) | {t for p in fit.prefix for t in p})
    X = d._make_features(fit, vocab).to_numpy()
    features = d._make_features(score, vocab)
    y, weights = labels.transform(fit.next), d._sequence_weights(fit)
    params = d._base_params(dict(d.LGB_GRID9), d.LGB_ROUNDS)
    rounds = params.pop("n_estimators")
    params.pop("n_jobs")
    params["num_class"] = len(labels.classes_)
    spark = spark_session(app="LightGBM-ten-cores", cores="10")
    records = []
    try:
        print("Spark task slots:", spark.sparkContext.defaultParallelism, flush=True)
        for workers in (0, 1, 2, 5):
            shards = None
            if workers:
                shards = spark.sparkContext.parallelize(list(zip(X, y, weights)), workers).cache()
                assert shards.count() == len(fit)
            start = perf_counter()
            if workers < 2:
                def single(iterator):
                    rows, targets, w = zip(*iterator)
                    model = lgb.train(dict(params, num_threads=10),
                                      lgb.Dataset(np.stack(rows), label=np.asarray(targets), weight=np.asarray(w)),
                                      num_boost_round=rounds)
                    yield model.model_to_string()
                if workers:
                    model = lgb.Booster(model_str=shards.mapPartitions(single).first())
                else:
                    model = lgb.train(dict(params, num_threads=10),
                                      lgb.Dataset(X, label=np.asarray(y), weight=np.asarray(weights)), num_boost_round=rounds)
            else:
                trained = shards.barrier().mapPartitions(
                    lambda rows: train_shard(rows, params, rounds, workers)).collect()
                model = lgb.Booster(model_str=trained[0])
            elapsed = perf_counter() - start
            probabilities = model.predict(features.to_numpy(), num_threads=10)
            ranked = d._ranked_labels(probabilities, labels.classes_, d._seen_mask(features, labels.classes_))
            metrics = d.aggregate(d.score_rankings(ranked, score))
            records.append(dict(engine="spark" if workers else "native", workers=workers or 1,
                                threads=10 // (workers or 1), fit_seconds=elapsed, **metrics))
            RESULTS.mkdir(exist_ok=True, parents=True)
            pd.DataFrame(records).to_csv(RESULTS / "ten_core_lightgbm.csv", index=False)
            print(records[-1], flush=True)
            if shards is not None:
                shards.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
