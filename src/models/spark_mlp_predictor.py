"""PySpark MultilayerPerceptronClassifier next-technique baseline.

Supports two feature sets over the same fold-train vocabulary:
  - ``presence_len``: unordered prefix presence + prefix length
  - ``presence_len_last2``: presence + prefix length + last1 + last2 techniques

Note: PySpark 4.3.0's MultilayerPerceptronClassifier has no ``weightCol``
parameter, so it trains unweighted over prefix rows (explicitly noted when
comparing against sequence-weighted LightGBM).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.ml.classification import MultilayerPerceptronClassifier
from pyspark.ml.linalg import Vectors
from pyspark.sql import SparkSession
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for p in [str(ROOT), str(SRC), str(SRC / "core"), str(SRC / "models")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import config


def get_spark_session(app_name: str = "attackcast_mlp") -> SparkSession:
    """Return a local SparkSession tuned for small-corpus MLlib runs."""
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName(app_name)
        .config("spark.ui.enabled", "false")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def load_gold_examples_spark(spark: SparkSession) -> pd.DataFrame:
    """Read development prefix examples from gold/examples Parquet via Spark."""
    sdf = spark.read.parquet(str(ROOT / "data/lake/gold/examples"))
    dev_sdf = sdf.filter(sdf["split"].isin(list(config.DEV_SPLITS)))
    return dev_sdf.toPandas()


def build_mlp_features(
    examples: pd.DataFrame,
    techniques: list[str],
    feature_set: str = "presence_len_last2",
) -> np.ndarray:
    """Build dense float32 feature matrix for Spark MLP."""
    if feature_set not in ("presence_len", "presence_len_last2"):
        raise ValueError(f"Unknown feature_set: {feature_set}")

    n_tech = len(techniques)
    tech_to_i = {t: i for i, t in enumerate(techniques)}
    include_last2 = feature_set == "presence_len_last2"
    n_cols = (n_tech * 3 + 1) if include_last2 else (n_tech + 1)

    X = np.zeros((len(examples), n_cols), dtype=np.float32)
    for row_i, prefix in enumerate(examples["prefix"]):
        for t in set(prefix):
            idx = tech_to_i.get(t)
            if idx is not None:
                X[row_i, idx] = 1.0
        if include_last2:
            if len(prefix) >= 1:
                idx1 = tech_to_i.get(prefix[-1])
                if idx1 is not None:
                    X[row_i, n_tech + idx1] = 1.0
            if len(prefix) >= 2:
                idx2 = tech_to_i.get(prefix[-2])
                if idx2 is not None:
                    X[row_i, n_tech * 2 + idx2] = 1.0
        X[row_i, -1] = float(len(prefix))
    return X


class SparkMLPAdapter:
    """Adapter for PySpark MultilayerPerceptronClassifier on one CV fold."""

    def __init__(
        self,
        feature_set: str = "presence_len_last2",
        hidden_dim: int = 64,
        max_iter: int = 100,
        seed: int = config.RANDOM_SEED,
        spark: SparkSession | None = None,
    ):
        self.feature_set = feature_set
        self.hidden_dim = hidden_dim
        self.max_iter = max_iter
        self.seed = seed
        self.spark = spark
        self.name = (
            "SparkMLP_PresenceLen"
            if feature_set == "presence_len"
            else "SparkMLP_PresenceLenLast2"
        )

    def fit(self, fit_examples: pd.DataFrame):
        spark = self.spark or get_spark_session()
        self.spark = spark

        self.encoder = LabelEncoder().fit(fit_examples["next"].astype(str))
        self.class_names = np.asarray(self.encoder.classes_, dtype=object)
        self.vocab = set(self.class_names.tolist())
        self.techniques = sorted(
            self.vocab | {t for p in fit_examples["prefix"] for t in p}
        )

        X = build_mlp_features(fit_examples, self.techniques, self.feature_set)
        y = self.encoder.transform(fit_examples["next"].astype(str)).astype(float)

        rows = [
            (Vectors.dense(X[i].tolist()), float(y[i]))
            for i in range(len(fit_examples))
        ]
        train_df = spark.createDataFrame(rows, ["features", "label"]).cache()

        layers = [X.shape[1], self.hidden_dim, len(self.class_names)]
        clf = MultilayerPerceptronClassifier(
            layers=layers,
            maxIter=self.max_iter,
            seed=self.seed,
            solver="l-bfgs",
            blockSize=128,
        )
        self.model = clf.fit(train_df)
        train_df.unpersist()
        return self

    def _probabilities(self, examples: pd.DataFrame) -> np.ndarray:
        X = build_mlp_features(examples, self.techniques, self.feature_set)
        rows = [(int(i), Vectors.dense(X[i].tolist())) for i in range(len(examples))]
        score_df = self.spark.createDataFrame(rows, ["row_id", "features"])
        preds = (
            self.model.transform(score_df)
            .select("row_id", "probability")
            .orderBy("row_id")
            .collect()
        )
        return np.vstack([np.asarray(r["probability"].toArray()) for r in preds])

    def rank(self, score_examples: pd.DataFrame) -> list[list[str]]:
        proba = self._probabilities(score_examples)
        order = np.argsort(-proba, axis=1, kind="stable")
        return [self.class_names[idx].tolist() for idx in order]

    def predict_single(self, prefix) -> list[str]:
        """Score a single prefix through the Spark model for latency benchmarking."""
        one = pd.DataFrame({"prefix": [list(prefix)]})
        return self.rank(one)[0]
