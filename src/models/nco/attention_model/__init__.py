"""Attention Model and Sym-NCO policies.

Adapted from WSmart-Route ``logic/src/models/core/attention_model`` and ``logic/src/models/subnets/decoders/glimpse``.
Importing the package registers ``"nco_attention_model"`` and ``"nco_symnco"`` with the zoo model registry and the
pdp/spctsp embeddings (:mod:`src.models.nco.subnets.embeddings.pdp_spctsp`).

Not ported (see docs/nco.md): the legacy ``AttentionModel`` wrapper (checkpoint key remapping, legacy problem-state
decoding, component factory, ``sample_many``), ``DecodingMixin``, ``DeepDecoderPolicy`` (deferred, not out of scope: it is an ``AttentionModelPolicy`` whose decoder is upstream's
``subnets/decoders/gat.DeepGATDecoder``, which the zoo does not have yet; port it with that decoder)
and the execution-trace instrumentation (``trace.py``).

Attributes:
    AttentionModelPolicy, AttentionModelEncoder: Attention Model.
    SymNCOPolicy: Attention Model with the Sym-NCO projection head.
    GlimpseDecoder, one_to_many_logits, make_heads: Decoder.
"""

from __future__ import annotations

from .glimpse import GlimpseDecoder, make_heads, one_to_many_logits
from .policy import AttentionModelEncoder, AttentionModelPolicy, upstream_activation
from .symnco_policy import SymNCOPolicy

__all__ = [
    "AttentionModelEncoder",
    "AttentionModelPolicy",
    "GlimpseDecoder",
    "SymNCOPolicy",
    "make_heads",
    "one_to_many_logits",
    "upstream_activation",
]
