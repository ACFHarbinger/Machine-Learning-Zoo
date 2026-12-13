"""Golden-config factory smoke tests so registry wiring cannot silently break."""

from __future__ import annotations

import pytest

from src.models.backbones.base import BACKBONE_REGISTRY
from src.models.composed import build_model
from src.models.heads.base import HEAD_REGISTRY
from src.models.registry import MODEL_REGISTRY, get_model

TINY_BACKBONE_HEADS = (
    (
        "transformer",
        "classification",
        {
            "hidden_dim": 16,
            "num_layers": 1,
            "num_heads": 4,
            "ff_dim": 32,
            "max_seq_len": 8,
            "input_dim": 4,
            "dropout": 0.0,
        },
        {"num_classes": 2, "dropout": 0.0},
    ),
    (
        "lstm",
        "regression",
        {
            "hidden_dim": 8,
            "num_layers": 1,
            "input_dim": 4,
            "dropout": 0.0,
            "bidirectional": False,
        },
        {"output_dim": 1, "dropout": 0.0},
    ),
    (
        "mamba",
        "classification",
        {"hidden_dim": 8, "num_layers": 1, "input_dim": 4, "dropout": 0.0},
        {"num_classes": 2, "dropout": 0.0},
    ),
)


@pytest.mark.parametrize("backbone,head,bb_cfg,head_cfg", TINY_BACKBONE_HEADS)
def test_build_model_registry_wiring(backbone, head, bb_cfg, head_cfg) -> None:
    assert backbone in BACKBONE_REGISTRY
    assert head in HEAD_REGISTRY
    model = build_model(backbone, head, bb_cfg, head_cfg)
    import torch

    x = torch.randn(2, 5, 4)
    out = model(x)
    assert out.shape[0] == 2


def test_get_model_lookup_for_registered_families() -> None:
    # Importing src.models registers the 2026 families.
    import src.models  # noqa: F401

    for name in (
        "deep_sets",
        "set_transformer",
        "perceiver",
        "slot_attention",
        "cnp",
        "conditional_flow_matching",
        "ncsn",
        "vqvae",
        "gp_regressor",
        "split_conformal",
        "lstm",
        "xlstm",
    ):
        cls = get_model(name)
        assert cls is MODEL_REGISTRY.get(name)
        assert cls is not None


def test_unknown_backbone_lists_available() -> None:
    with pytest.raises(ValueError, match="Unknown backbone"):
        build_model("not-a-backbone", "classification")
