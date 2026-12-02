"""NCO decoder subnets (model-specific decoders live with their models).

``multi_solution.MultiSolutionPolicyMixin`` is not re-exported; import it by module path.
"""

from __future__ import annotations

from .glimpse_pointer import GlimpsePointerDecoder

__all__ = ["GlimpsePointerDecoder"]
