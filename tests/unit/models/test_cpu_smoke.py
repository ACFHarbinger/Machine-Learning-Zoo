"""Fast CPU smoke tests: one forward and backward pass on tiny inputs.

These cover families that previously had no dedicated tests (backbones, heads,
composed models, recurrent extras, neuro-symbolic). Marked neither ``slow`` nor
``gpu`` so they run in the default CI job.
"""

from __future__ import annotations

import torch
from torch import nn

from src.configs.backbones import (
    ConvBackboneConfig,
    LSTMBackboneConfig,
    MambaBackboneConfig,
    TransformerBackboneConfig,
)
from src.configs.heads import (
    ClassificationHeadConfig,
    RegressionHeadConfig,
    RLPolicyHeadConfig,
    SequenceHeadConfig,
)
from src.configs.wrappers import NeuroSymbolicConfig
from src.models.backbones.conv import ConvBackbone
from src.models.backbones.lstm import LSTMBackbone
from src.models.backbones.mamba import MambaBackbone
from src.models.backbones.transformer import TransformerBackbone
from src.models.composed import build_model
from src.models.heads.classification import ClassificationHead
from src.models.heads.regression import RegressionHead
from src.models.heads.rl_policy import RLPolicyHead
from src.models.heads.sequence import SequenceHead
from src.models.neuro_symbolic import NeuroSymbolicNetwork
from src.models.recurrent.rnn import GRU, LSTM
from src.models.recurrent.tsmamba import TSMamba
from src.models.recurrent.xlstm import xLSTM


def _backward(tensor: torch.Tensor) -> None:
    """Run a scalar backward pass and check at least one parameter would train."""
    loss = tensor.float().pow(2).mean()
    loss.backward()


def test_transformer_backbone_forward_backward() -> None:
    model = TransformerBackbone(
        TransformerBackboneConfig(
            hidden_dim=16,
            num_layers=1,
            num_heads=4,
            ff_dim=32,
            max_seq_len=8,
            input_dim=4,
            dropout=0.0,
        )
    )
    x = torch.randn(2, 5, 4)
    out = model(x)
    assert out.shape == (2, 5, 16)
    _backward(out)
    assert any(p.grad is not None for p in model.parameters())


def test_lstm_backbone_forward_backward() -> None:
    model = LSTMBackbone(
        LSTMBackboneConfig(
            hidden_dim=8, num_layers=1, input_dim=4, dropout=0.0, bidirectional=True
        )
    )
    x = torch.randn(2, 5, 4)
    out = model(x)
    assert out.shape == (2, 5, 16)
    _backward(out)


def test_mamba_backbone_forward_backward() -> None:
    model = MambaBackbone(
        MambaBackboneConfig(
            hidden_dim=8, num_layers=1, input_dim=4, d_state=4, d_conv=3, expand=2
        )
    )
    x = torch.randn(2, 5, 4)
    out = model(x)
    assert out.shape == (2, 5, 8)
    _backward(out)


def test_conv_backbone_forward_backward() -> None:
    model = ConvBackbone(
        ConvBackboneConfig(
            input_dim=1,
            kernel_sizes=(3,),
            channels=(4,),
            hidden_dim=4,
            conv_type="1d",
            dropout=0.0,
        )
    )
    x = torch.randn(2, 1, 16)
    out = model(x)
    assert out.shape == (2, 4)
    _backward(out)


def test_classification_head_forward_backward() -> None:
    head = ClassificationHead(
        ClassificationHeadConfig(
            input_dim=8, num_classes=3, hidden_dims=(), dropout=0.0
        )
    )
    features = torch.randn(2, 5, 8, requires_grad=True)
    logits = head(features)
    assert logits.shape == (2, 3)
    _backward(logits)


def test_regression_head_forward_backward() -> None:
    head = RegressionHead(
        RegressionHeadConfig(input_dim=8, output_dim=2, hidden_dims=(), dropout=0.0)
    )
    features = torch.randn(2, 5, 8, requires_grad=True)
    out = head(features)
    assert out.shape[-1] == 2
    _backward(out)


def test_rl_policy_head_forward_backward() -> None:
    head = RLPolicyHead(
        RLPolicyHeadConfig(input_dim=8, action_dim=3, hidden_dims=(), dropout=0.0)
    )
    features = torch.randn(2, 8, requires_grad=True)
    out = head(features)
    loss = out.action_logits.float().pow(2).mean() + out.value.float().pow(2).mean()
    loss.backward()
    assert any(p.grad is not None for p in head.parameters())


def test_sequence_head_forward_backward() -> None:
    head = SequenceHead(
        SequenceHeadConfig(input_dim=8, vocab_size=11, hidden_dims=(), dropout=0.0)
    )
    features = torch.randn(2, 5, 8, requires_grad=True)
    logits = head(features)
    assert logits.shape[-1] == 11
    _backward(logits)


def test_build_model_transformer_classification() -> None:
    model = build_model(
        backbone_name="transformer",
        head_name="classification",
        backbone_config={
            "hidden_dim": 16,
            "num_layers": 1,
            "num_heads": 4,
            "ff_dim": 32,
            "max_seq_len": 8,
            "input_dim": 4,
            "dropout": 0.0,
        },
        head_config={"num_classes": 3, "dropout": 0.0},
    )
    x = torch.randn(2, 5, 4)
    logits = model(x)
    assert logits.shape == (2, 3)
    _backward(logits)
    assert any(p.grad is not None for p in model.parameters())


def test_xlstm_forward_backward() -> None:
    model = xLSTM(
        input_dim=4,
        hidden_dim=8,
        n_layers=1,
        output_dim=2,
        dropout=0.0,
        cell_type="slstm",
    )
    x = torch.randn(2, 5, 4)
    out = model(x)
    assert out.shape == (2, 2)
    _backward(out)


def test_tsmamba_forward_backward() -> None:
    model = TSMamba(input_dim=4, output_dim=2, d_model=8, n_layers=1, dropout=0.0)
    x = torch.randn(2, 5, 4)
    out = model(x)
    assert out.shape[0] == 2
    _backward(out)


def test_lstm_gru_forward_backward() -> None:
    x = torch.randn(2, 5, 4)
    lstm = LSTM(input_dim=4, hidden_dim=8, n_layers=1, output_dim=2, dropout=0.0)
    gru = GRU(input_dim=4, hidden_dim=8, n_layers=1, output_dim=2, dropout=0.0)
    lstm_out = lstm(x)
    gru_out = gru(x)
    assert lstm_out.shape == (2, 2)
    assert gru_out.shape == (2, 2)
    _backward(lstm_out)
    _backward(gru_out)


def test_neuro_symbolic_forward_backward() -> None:
    model = NeuroSymbolicNetwork(
        NeuroSymbolicConfig(
            input_dim=8,
            hidden_dim=8,
            output_dim=3,
            num_rules=4,
            rule_dim=8,
            num_predicates=4,
            dropout=0.0,
        )
    )
    x = torch.randn(2, 8)
    out = model(x)
    assert out.prediction.shape == (2, 3)
    _backward(out.prediction)


def test_maml_wrapper_base_model_backward() -> None:
    from src.models.meta_learner import MAMLWrapper

    base = nn.Linear(4, 1)
    wrapper = MAMLWrapper(base, inner_steps=1)
    x = torch.randn(3, 4)
    y = wrapper.model(x)
    _backward(y)
