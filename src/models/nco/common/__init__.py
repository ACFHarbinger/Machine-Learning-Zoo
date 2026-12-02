"""Model-agnostic parts of the NCO models: policy bases, decoding, policy contract, critic, timing wrapper.

Attributes:
    AutoregressivePolicy, AutoregressiveEncoder, AutoregressiveDecoder, ConstructivePolicy: Constructive bases.
    NonAutoregressivePolicy, NonAutoregressiveEncoder, NonAutoregressiveDecoder: Heatmap bases.
    ImprovementPolicy, ImprovementEncoder, ImprovementDecoder: Improvement bases.
    CriticNetwork, create_critic_from_actor: Value network.
    TimeTrackingPolicy: Inference timing wrapper.
    STRATEGIES, check_policy_output: Policy contract.
    get_decoding_strategy, register_decoding_strategy: Decoding strategies.
"""

from __future__ import annotations

from .autoregressive import (
    AutoregressiveDecoder,
    AutoregressiveEncoder,
    AutoregressivePolicy,
    ConstructivePolicy,
    forced_action_log_prob,
)
from .critic_network import CriticNetwork, create_critic_from_actor
from .decoding import (
    DECODING_STRATEGY_REGISTRY,
    BeamSearch,
    DecodingStrategy,
    Evaluate,
    Greedy,
    Sampling,
    batchify,
    get_decoding_strategy,
    register_decoding_strategy,
    unbatchify,
)
from .improvement import ImprovementDecoder, ImprovementEncoder, ImprovementPolicy
from .non_autoregressive import NonAutoregressiveDecoder, NonAutoregressiveEncoder, NonAutoregressivePolicy
from .policy_contract import STRATEGIES, check_policy_output
from .time_tracking_policy import TimeTrackingPolicy

__all__ = [
    "DECODING_STRATEGY_REGISTRY",
    "STRATEGIES",
    "AutoregressiveDecoder",
    "AutoregressiveEncoder",
    "AutoregressivePolicy",
    "BeamSearch",
    "ConstructivePolicy",
    "CriticNetwork",
    "DecodingStrategy",
    "Evaluate",
    "Greedy",
    "ImprovementDecoder",
    "ImprovementEncoder",
    "ImprovementPolicy",
    "NonAutoregressiveDecoder",
    "NonAutoregressiveEncoder",
    "NonAutoregressivePolicy",
    "Sampling",
    "TimeTrackingPolicy",
    "batchify",
    "check_policy_output",
    "create_critic_from_actor",
    "forced_action_log_prob",
    "get_decoding_strategy",
    "register_decoding_strategy",
    "unbatchify",
]
