"""Unit tests for Spark MLP features and Causal Transformer masking/loss."""

from __future__ import annotations

import pandas as pd
import torch

from src.models.causal_transformer_predictor import (
    CausalSequenceModel,
    _SequenceDataset,
    sequence_balanced_ce_loss,
)
from src.models.spark_mlp_predictor import build_mlp_features


def test_causal_mask_blocks_future_tokens():
    torch.manual_seed(0)
    model = CausalSequenceModel(vocab_size=10, num_classes=6, d_model=16, nhead=2, dim_feedforward=32, dropout=0.0)
    model.eval()
    seq_a = torch.tensor([[2, 3, 4, 5]], dtype=torch.long)
    seq_b = torch.tensor([[2, 3, 9, 8]], dtype=torch.long)
    with torch.no_grad():
        out_a = model(seq_a)
        out_b = model(seq_b)
    # Positions 0 and 1 must be identical because future positions 2 and 3 are masked
    assert torch.allclose(out_a[:, :2, :], out_b[:, :2, :], atol=1e-6)
    # Position 2 differs
    assert not torch.allclose(out_a[:, 2, :], out_b[:, 2, :], atol=1e-4)


def test_minimum_prefix_loss_mask_excludes_position_zero():
    ds = _SequenceDataset(
        sequences=[["A", "B", "C", "D"]],
        tok_to_id={"A": 2, "B": 3, "C": 4, "D": 5},
        cls_to_id={"A": 0, "B": 1, "C": 2, "D": 3},
    )
    inp, tgt, msk = ds[0]
    assert inp == [2, 3, 4]
    # Position 0 (A -> B, prefix_len=1) must be masked out; positions 1 and 2 included
    assert msk == [False, True, True]
    assert tgt[1:] == [2, 3]

    # Verify loss ignores position 0 even if its logits are huge/wrong
    logits = torch.zeros((1, 3, 4), dtype=torch.float32)
    logits[0, 0, 0] = 100.0
    targets = torch.tensor([tgt], dtype=torch.long)
    mask = torch.tensor([msk], dtype=torch.bool)
    loss_a = sequence_balanced_ce_loss(logits, targets, mask)
    logits_b = logits.clone()
    logits_b[0, 0, 0] = -100.0
    loss_b = sequence_balanced_ce_loss(logits_b, targets, mask)
    assert torch.isclose(loss_a, loss_b)


def test_spark_mlp_feature_dimensions_and_values():
    df = pd.DataFrame({"prefix": [["T1", "T2", "T3"]]})
    techs = ["T1", "T2", "T3", "T4"]

    X_pres = build_mlp_features(df, techs, "presence_len")
    assert X_pres.shape == (1, 5)
    assert list(X_pres[0]) == [1.0, 1.0, 1.0, 0.0, 3.0]

    X_last2 = build_mlp_features(df, techs, "presence_len_last2")
    assert X_last2.shape == (1, 13)
    # seen=[1,1,1,0], last1=T3=[0,0,1,0], last2=T2=[0,1,0,0], len=3
    assert list(X_last2[0]) == [
        1.0, 1.0, 1.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        3.0,
    ]
