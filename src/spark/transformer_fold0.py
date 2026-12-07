"""Offline fold-0 forecast experiment. Run python -m src.spark.transformer_fold0."""
import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.eval import diagnostics as d
from db.load import seq_hash
from src.spark.session import RESULTS, layer, spark_session


class PrefixTransformer(nn.Module):
    def __init__(self, vocabulary_size, labels, max_length):
        super().__init__()
        self.tokens = nn.Embedding(vocabulary_size, 32, padding_idx=0)
        self.positions = nn.Embedding(max_length, 32)
        self.block = nn.TransformerEncoderLayer(32, 2, 64, dropout=0.1, batch_first=True)
        self.output = nn.Linear(32, labels)

    def position_logits(self, tokens):
        positions = torch.arange(tokens.size(1))
        causal = positions[None, :] > positions[:, None]
        hidden = self.block(self.tokens(tokens) + self.positions(positions),
                            src_mask=causal, src_key_padding_mask=tokens.eq(0))
        return self.output(hidden)

    def forward(self, tokens):
        last = tokens.ne(0).sum(dim=1) - 1
        return self.position_logits(tokens)[torch.arange(len(tokens)), last]


def load_spark_rows(reference):
    from pyspark.sql import functions as F

    mapping = [(seq_hash(r.full_seq), int(r.prefix_len), int(i))
               for i, r in enumerate(reference.itertuples())]
    spark = spark_session(app="transformer-fold0", cores="10")
    try:
        keys = spark.createDataFrame(mapping, ["seq_hash", "prefix_len", "row_id"])
        rows = (spark.read.parquet(str(layer("gold") / "examples"))
                .where(F.col("split").isin(list(d.config.DEV_SPLITS)))
                .join(F.broadcast(keys), ["seq_hash", "prefix_len"])
                .select("row_id", "prefix", "next", "dup_count", "split").collect())
    finally:
        spark.stop()
    rows.sort(key=lambda row: row.row_id)
    expected = [(i, tuple(r.prefix), r.next, r.dup_count, r.source_split)
                for i, r in enumerate(reference.itertuples())]
    if [(r.row_id, tuple(r.prefix), r.next, r.dup_count, r.split) for r in rows] != expected:
        raise ValueError("Spark examples disagree with the reference")
    return pd.DataFrame([r.asDict() for r in rows])


def load_python_rows(reference):
    gold = pd.read_parquet(layer("gold") / "examples",
                           filters=[("split", "in", list(d.config.DEV_SPLITS))])
    actual = {(r.seq_hash, r.prefix_len): (tuple(r.prefix), r.next, r.dup_count, r.split)
              for r in gold.itertuples()}
    expected = {(seq_hash(r.full_seq), r.prefix_len):
                (tuple(r.prefix), r.next, r.dup_count, r.source_split)
                for r in reference.itertuples()}
    if len(gold) != len(expected) or actual != expected:
        raise ValueError("Parquet examples disagree with the reference")
    return pd.DataFrame(actual[key] for key in expected).set_axis(
        ["prefix", "next", "dup_count", "split"], axis=1)


def train_sequences(model, optimizer, train, targets, weights, sequence_ids):
    # The longest observed prefix supplies the inputs. The recorded prefix
    # examples supply one target and one weight at each eligible position.
    groups = pd.Series(sequence_ids).groupby(sequence_ids).indices
    lengths = train.ne(0).sum(dim=1)
    inputs, labels, loss_weights = [], [], []
    for indices in groups.values():
        positions = lengths[indices] - 1
        longest = indices[int(positions.argmax())]
        tokens = train[longest]
        if len(set(positions.tolist())) != len(indices) or any(
            not torch.equal(train[i, :lengths[i]], tokens[:lengths[i]]) for i in indices
        ):
            raise ValueError("Invalid full-sequence prefix group")
        y = torch.full_like(tokens, -100)
        w = torch.zeros_like(tokens, dtype=torch.float32)
        y[positions], w[positions] = targets[indices], weights[indices]
        inputs.append(tokens)
        labels.append(y)
        loss_weights.append(w)
    inputs, labels, loss_weights = map(torch.stack, (inputs, labels, loss_weights))
    average_rows = len(train) / len(inputs)
    for _ in range(20):
        for batch in torch.randperm(len(inputs)).split(32):
            optimizer.zero_grad()
            logits = model.position_logits(inputs[batch])
            losses = nn.functional.cross_entropy(logits.transpose(1, 2), labels[batch],
                                                  reduction="none", ignore_index=-100)
            loss = (losses * loss_weights[batch]).sum() / (len(batch) * average_rows)
            loss.backward()
            optimizer.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("spark", "python"), default="spark")
    parser.add_argument("--full-sequences", action="store_true")
    args = parser.parse_args()
    engine = args.engine
    torch.manual_seed(42)
    torch.set_num_threads(10)
    reference = d.load_development_examples()
    _, fit_ids, score_ids = next(d.development_folds(reference))
    if set(reference.iloc[fit_ids].seq_id) & set(reference.iloc[score_ids].seq_id):
        raise ValueError("Fold contains overlapping sequences")
    start = perf_counter()
    loader = load_spark_rows if engine == "spark" else load_python_rows
    examples = loader(reference)
    prep_seconds = perf_counter() - start
    fit = examples.iloc[fit_ids]
    labels = sorted(set(fit.next))
    label_index = {label: i for i, label in enumerate(labels)}
    vocab = {token: i + 2 for i, token in enumerate(sorted({t for p in fit.prefix for t in p}))}
    max_length = max(map(len, fit.prefix))
    encoded = torch.zeros((len(examples), max_length), dtype=torch.long)
    for i, prefix in enumerate(examples.prefix):
        indices = [vocab.get(t, 1) for t in prefix[-max_length:]]
        encoded[i, :len(indices)] = torch.tensor(indices)
    model = PrefixTransformer(len(vocab) + 2, len(labels), max_length)
    optim = torch.optim.AdamW(model.parameters(), lr=0.002)
    targets = torch.tensor([label_index[t] for t in fit.next])
    weights = torch.tensor(d._sequence_weights(reference.iloc[fit_ids]), dtype=torch.float32)
    weights /= weights.mean()
    train = encoded[fit_ids]
    start = perf_counter()
    if args.full_sequences:
        train_sequences(model, optim, train, targets, weights,
                        reference.iloc[fit_ids].seq_id.to_numpy())
    else:
        for epoch in range(20):
            for batch in torch.randperm(len(train)).split(128):
                optim.zero_grad()
                loss = nn.functional.cross_entropy(model(train[batch]), targets[batch], reduction="none")
                (loss * weights[batch]).mean().backward()
                optim.step()
    fit_seconds = perf_counter() - start
    start = perf_counter()
    model.eval()
    with torch.inference_mode():
        logits = torch.cat([model(batch) for batch in encoded[score_ids].split(128)]).numpy()
    score = reference.iloc[score_ids]
    ranked = np.asarray(labels)[np.argsort(-logits, axis=1, kind="stable")]
    metrics = d.aggregate(d.score_rankings(ranked, score))
    record = {"fold": 0, "epochs": 20, "train_examples": len(fit), "score_examples": len(score),
              "engine": engine, "prep_seconds": prep_seconds, "fit_seconds": fit_seconds,
              "score_seconds": perf_counter() - start, **metrics}
    RESULTS.mkdir(exist_ok=True, parents=True)
    record["training_mode"] = "sequence" if args.full_sequences else "prefix"
    record["candidate_coverage"] = float(np.isin(score.next, labels).mean())
    filename = "transformer_fold0" + ("_full" if args.full_sequences else "")
    if engine == "python":
        filename += "_python"
    pd.DataFrame([record]).to_csv(RESULTS / f"{filename}.csv", index=False)
    print(record, flush=True)


if __name__ == "__main__":
    main()
