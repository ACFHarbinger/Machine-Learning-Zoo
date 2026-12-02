"""create_deep_model wiring for the c1 linear-recurrent and continuous-time models."""

from __future__ import annotations

import pytest
import torch
from src.enums.models import DeepModelType
from src.models.deep_factory import create_deep_model
from src.models.recurrent import RWKV, GatedDeltaNet, MinGRU, MinLSTM, NeuralCDE, RetNet

CASES = [
    (DeepModelType.RWKV, RWKV),
    (DeepModelType.RETNET, RetNet),
    (DeepModelType.GATED_DELTANET, GatedDeltaNet),
    (DeepModelType.MINGRU, MinGRU),
    (DeepModelType.MINLSTM, MinLSTM),
    (DeepModelType.NEURAL_CDE, NeuralCDE),
]


class TestDeepFactoryC1:
    @pytest.mark.parametrize(("model_type", "cls"), CASES, ids=[c[0].value for c in CASES])
    def test_builds_and_runs(self, model_type: DeepModelType, cls: type) -> None:
        torch.manual_seed(0)
        cfg = {"feature_dim": 3, "hidden_dim": 16, "num_layers": 1, "output_dim": 2, "output_type": "prediction"}
        model = create_deep_model(model_type.value, cfg)
        assert isinstance(model, cls)
        x = torch.randn(2, 6, 3)
        assert model(x).shape == (2, 2)
        assert model(x, return_sequence=True).shape == (2, 6, 2)
