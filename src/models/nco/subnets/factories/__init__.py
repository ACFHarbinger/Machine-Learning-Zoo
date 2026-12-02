"""Neural component factories: build the NCO encoders (and decoders) by name.

Adapted from WSmart-Route ``logic/src/models/subnets/factories``. The GFACS factory is not ported here (it belongs
to the GFACS model).

Attributes:
    NeuralComponentFactory: Abstract factory.
    AttentionComponentFactory, GACComponentFactory, GCNComponentFactory, GGACComponentFactory,
    MLPComponentFactory, TGCComponentFactory: Factories of the graph encoders of this package.
    MoEComponentFactory, MDAMComponentFactory, NARComponentFactory: Factories whose encoders live in other model
        packages (imported by name on first use).
    COMPONENT_FACTORY_REGISTRY, get_component_factory, register_component_factory, list_component_factories,
    create_encoder: Lookup by name.
    DECODER_TARGETS, register_decoder_target, create_decoder_by_type: Decoders by name.
    GraphEncoderAdapter: Runs a graph encoder on a routing state (``AutoregressiveEncoder``).

Example:
    >>> from src.models.nco.subnets.factories import create_encoder
    >>> encoder = create_encoder("gac", n_heads=8, embed_dim=128, n_layers=3)
"""

from __future__ import annotations

from .adapter import GraphEncoderAdapter
from .attention import AttentionComponentFactory
from .base import (
    DECODER_TARGETS,
    GENERIC_KEYWORDS,
    KNOWN_DECODER_TYPES,
    NeuralComponentFactory,
    build_component,
    create_decoder_by_type,
    import_target,
    register_decoder_target,
)
from .gac import GACComponentFactory
from .gcn import GCNComponentFactory
from .ggac import GGACComponentFactory
from .mdam import MDAM_ENCODER_TARGET, MDAMComponentFactory
from .mlp import MLPComponentFactory
from .moe import MOE_ENCODER_TARGET, MoEComponentFactory
from .nar import NAR_ENCODER_TARGET, NARComponentFactory
from .registry import (
    COMPONENT_FACTORY_REGISTRY,
    create_encoder,
    get_component_factory,
    list_component_factories,
    register_component_factory,
)
from .tgc import TGCComponentFactory

__all__ = [
    "COMPONENT_FACTORY_REGISTRY",
    "DECODER_TARGETS",
    "GENERIC_KEYWORDS",
    "KNOWN_DECODER_TYPES",
    "MDAM_ENCODER_TARGET",
    "MOE_ENCODER_TARGET",
    "NAR_ENCODER_TARGET",
    "AttentionComponentFactory",
    "GACComponentFactory",
    "GCNComponentFactory",
    "GGACComponentFactory",
    "GraphEncoderAdapter",
    "MDAMComponentFactory",
    "MLPComponentFactory",
    "MoEComponentFactory",
    "NARComponentFactory",
    "NeuralComponentFactory",
    "TGCComponentFactory",
    "build_component",
    "create_decoder_by_type",
    "create_encoder",
    "get_component_factory",
    "import_target",
    "list_component_factories",
    "register_component_factory",
    "register_decoder_target",
]
