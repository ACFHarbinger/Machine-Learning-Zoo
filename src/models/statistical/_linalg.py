"""
Small numerically careful linear-algebra helpers shared by the statistical-model modules.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ...exceptions import DataError

__all__ = ["inv_softplus", "positive", "safe_cholesky", "symmetrize"]


def symmetrize(mat: torch.Tensor) -> torch.Tensor:
    """Return ``(M + M^T) / 2`` over the last two dimensions."""
    return 0.5 * (mat + mat.transpose(-1, -2))


def safe_cholesky(mat: torch.Tensor, jitter: float = 1e-9, max_tries: int = 8) -> torch.Tensor:
    """Cholesky factor with escalating diagonal jitter.

    The exact factor is returned when ``mat`` is numerically positive-definite. Otherwise ``jitter * mean(diag)`` is
    added to the diagonal and multiplied by ten on each retry.

    Args:
        mat: Symmetric matrix or batch of matrices (..., n, n).
        jitter: Initial relative jitter.
        max_tries: Number of jitter escalations before giving up.

    Returns:
        Lower-triangular factor with the same shape as ``mat``.

    Raises:
        DataError: If the matrix is not positive-definite even after the largest jitter.
    """
    chol, info = torch.linalg.cholesky_ex(mat)
    if not bool((info > 0).any()):
        return chol
    eye = torch.eye(mat.shape[-1], dtype=mat.dtype, device=mat.device)
    scale = mat.diagonal(dim1=-2, dim2=-1).abs().mean(-1).clamp_min(torch.finfo(mat.dtype).tiny)[..., None, None]
    eps = jitter
    for _ in range(max_tries):
        chol, info = torch.linalg.cholesky_ex(mat + eps * scale * eye)
        if not bool((info > 0).any()):
            return chol
        eps *= 10.0
    raise DataError("matrix is not positive-definite even with diagonal jitter")


def inv_softplus(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable inverse of ``softplus``: ``log(exp(x) - 1)`` for ``x > 0``."""
    return x + torch.log(-torch.expm1(-x))


def positive(raw: torch.Tensor, minimum: float = 0.0) -> torch.Tensor:
    """Softplus constraint used for every positive hyperparameter: ``softplus(raw) + minimum``."""
    return F.softplus(raw) + minimum
