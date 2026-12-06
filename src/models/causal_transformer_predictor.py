"""Causal, decoder-only Transformer for next-technique prediction.

Reads cleaned, ordered sequences from ``data/lake/silver/sequences`` and trains
a 1-block causal Transformer with full-sequence masked cross-entropy loss:
  - Position 0 (prefix length 1 -> 2nd technique) is excluded from loss to
    match AttackCast's minimum-prefix rule (prefix_len >= 2).
  - Padded positions are excluded from both attention and loss.
  - Loss is averaged per sequence first, giving each unique sequence equal
    weight (1.0) regardless of length.
  - Early stopping uses an inner sequence-grouped split of the fold's fit set.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for p in [str(ROOT), str(SRC), str(SRC / "core"), str(SRC / "models")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import config
from db.load import seq_hash

PAD_ID = 0
UNK_ID = 1


def load_silver_sequences(spark=None) -> pd.DataFrame:
    """Load development sequences from silver/sequences Parquet (Spark if given)."""
    path = ROOT / "data/lake/silver/sequences"
    if spark is not None:
        sdf = spark.read.parquet(str(path))
        return sdf.filter(sdf["split"].isin(list(config.DEV_SPLITS))).toPandas()
    return pd.read_parquet(path, filters=[("split", "in", list(config.DEV_SPLITS))])


class CausalSequenceModel(nn.Module):
    """Single-block causal Transformer over MITRE ATT&CK technique tokens."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 32,
        nhead: int = 2,
        dim_feedforward: int = 64,
        dropout: float = 0.1,
        max_len: int = 32,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.block = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return logits of shape (B, T, num_classes) using causal + pad masks."""
        _, seq_len = tokens.shape
        pos = torch.arange(seq_len, device=tokens.device).unsqueeze(0)
        x = self.drop(self.tok_emb(tokens) + self.pos_emb(pos))

        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=tokens.device),
            diagonal=1,
        )
        pad_mask = tokens == PAD_ID
        h = self.block(
            x,
            src_mask=causal_mask,
            src_key_padding_mask=pad_mask,
        )
        return self.head(self.norm(h))


class _SequenceDataset(Dataset):
    """Full-sequence dataset with eligible-position mask (prefix_len >= 2)."""

    def __init__(self, sequences: list[list[str]], tok_to_id: dict[str, int], cls_to_id: dict[str, int]):
        self.inputs = []
        self.targets = []
        self.masks = []
        for seq in sequences:
            # Input is seq[:-1], target is seq[1:]
            inp = [tok_to_id.get(t, UNK_ID) for t in seq[:-1]]
            tgt = [cls_to_id.get(t, -100) for t in seq[1:]]
            # Position 0 predicts seq[1] from [seq[0]] (len 1 < 2) -> exclude
            mask = [False] + [t != -100 for t in tgt[1:]]
            tgt = [t if m else 0 for t, m in zip(tgt, mask)]
            self.inputs.append(inp)
            self.targets.append(tgt)
            self.masks.append(mask)

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int):
        return self.inputs[idx], self.targets[idx], self.masks[idx]


def _collate_sequences(batch):
    max_len = max(len(x[0]) for x in batch)
    bsz = len(batch)
    inp_t = torch.full((bsz, max_len), PAD_ID, dtype=torch.long)
    tgt_t = torch.zeros((bsz, max_len), dtype=torch.long)
    mask_t = torch.zeros((bsz, max_len), dtype=torch.bool)
    for i, (inp, tgt, msk) in enumerate(batch):
        L = len(inp)
        inp_t[i, :L] = torch.tensor(inp, dtype=torch.long)
        tgt_t[i, :L] = torch.tensor(tgt, dtype=torch.long)
        mask_t[i, :L] = torch.tensor(msk, dtype=torch.bool)
    return inp_t, tgt_t, mask_t


def sequence_balanced_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Mean cross-entropy per sequence, then averaged across sequences."""
    bsz, seq_len, num_cls = logits.shape
    per_tok = nn.functional.cross_entropy(
        logits.view(bsz * seq_len, num_cls),
        targets.view(bsz * seq_len),
        reduction="none",
    ).view(bsz, seq_len)
    mask_f = mask.float()
    per_seq_denom = mask_f.sum(dim=1).clamp(min=1.0)
    per_seq_loss = (per_tok * mask_f).sum(dim=1) / per_seq_denom
    valid_seqs = (mask_f.sum(dim=1) > 0).float()
    return (per_seq_loss * valid_seqs).sum() / valid_seqs.sum().clamp(min=1.0)


class CausalTransformerAdapter:
    """Adapter for the PyTorch causal Transformer on one CV fold."""

    name = "CausalTransformer"

    def __init__(
        self,
        d_model: int = 32,
        nhead: int = 2,
        dim_feedforward: int = 64,
        dropout: float = 0.1,
        lr: float = 3e-3,
        weight_decay: float = 1e-2,
        batch_size: int = 64,
        max_epochs: int = 60,
        patience: int = 8,
        seed: int = config.RANDOM_SEED,
        silver_sequences: pd.DataFrame | None = None,
    ):
        self.d_model = d_model
        self.nhead = nhead
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed
        self.silver_sequences = silver_sequences

    def fit(self, fit_examples: pd.DataFrame):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        silver = (
            self.silver_sequences
            if self.silver_sequences is not None
            else load_silver_sequences()
        )
        fit_hashes = set(fit_examples["full_seq"].map(seq_hash))
        fit_seqs_df = silver[silver["seq_hash"].isin(fit_hashes)].sort_values("seq_hash")
        sequences = [list(s) for s in fit_seqs_df["techniques"]]

        # Vocabulary and target classes built strictly from fold-train examples
        self.encoder = LabelEncoder().fit(fit_examples["next"].astype(str))
        self.class_names = np.asarray(self.encoder.classes_, dtype=object)
        self.vocab = set(self.class_names.tolist())
        cls_to_id = {c: i for i, c in enumerate(self.class_names)}

        train_tokens = sorted(
            self.vocab | {t for p in fit_examples["prefix"] for t in p}
        )
        self.tok_to_id = {t: i + 2 for i, t in enumerate(train_tokens)}
        vocab_size = len(self.tok_to_id) + 2

        # Inner sequence-grouped split for early stopping
        splitter = ShuffleSplit(n_splits=1, test_size=0.15, random_state=self.seed)
        tr_idx, val_idx = next(splitter.split(sequences))
        tr_seqs = [sequences[i] for i in tr_idx]
        val_seqs = [sequences[i] for i in val_idx]

        tr_ds = _SequenceDataset(tr_seqs, self.tok_to_id, cls_to_id)
        val_ds = _SequenceDataset(val_seqs, self.tok_to_id, cls_to_id)
        tr_loader = DataLoader(
            tr_ds, batch_size=self.batch_size, shuffle=True, collate_fn=_collate_sequences
        )
        val_loader = DataLoader(
            val_ds, batch_size=self.batch_size, shuffle=False, collate_fn=_collate_sequences
        )

        max_seq_len = max(len(s) for s in sequences) + 4
        self.model = CausalSequenceModel(
            vocab_size=vocab_size,
            num_classes=len(self.class_names),
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            max_len=max_seq_len,
        )
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        best_val_loss = float("inf")
        best_state = None
        stale = 0

        for _epoch in range(self.max_epochs):
            self.model.train()
            for inp, tgt, msk in tr_loader:
                optimizer.zero_grad()
                logits = self.model(inp)
                loss = sequence_balanced_ce_loss(logits, tgt, msk)
                loss.backward()
                optimizer.step()

            self.model.eval()
            val_losses = []
            with torch.no_grad():
                for inp, tgt, msk in val_loader:
                    logits = self.model(inp)
                    val_losses.append(float(sequence_balanced_ce_loss(logits, tgt, msk).item()))
            mean_val = float(np.mean(val_losses))
            if mean_val < best_val_loss - 1e-4:
                best_val_loss = mean_val
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return self

    def _predict_batch(self, prefixes: list[list[str]]) -> np.ndarray:
        max_len = max(len(p) for p in prefixes)
        bsz = len(prefixes)
        inp = torch.full((bsz, max_len), PAD_ID, dtype=torch.long)
        lengths = []
        for i, p in enumerate(prefixes):
            ids = [self.tok_to_id.get(t, UNK_ID) for t in p]
            inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            lengths.append(len(ids) - 1)
        with torch.no_grad():
            logits = self.model(inp)
            last_idx = torch.tensor(lengths, dtype=torch.long)
            last_logits = logits[torch.arange(bsz), last_idx]
            probs = torch.softmax(last_logits, dim=-1).numpy()
        return probs

    def rank(self, score_examples: pd.DataFrame) -> list[list[str]]:
        prefixes = [list(p) for p in score_examples["prefix"]]
        probs = self._predict_batch(prefixes)
        order = np.argsort(-probs, axis=1, kind="stable")
        return [self.class_names[idx].tolist() for idx in order]

    def predict_single(self, prefix) -> list[str]:
        """Score a single prefix in-process for latency benchmarking."""
        probs = self._predict_batch([list(prefix)])[0]
        order = np.argsort(-probs, kind="stable")
        return self.class_names[order].tolist()
