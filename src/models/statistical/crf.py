"""
Linear-chain conditional random field.

From "An Introduction to Conditional Random Fields" (2010, arXiv:1011.4088), Section 2.3 / 4.1: per-token emission
scores (from any feature extractor or sequence backbone) plus learned tag-transition scores define

    p(y | x) = exp(score(x, y)) / Z(x),
    score(x, y) = start[y_1] + sum_t emission_t[y_t] + sum_{t>1} transition[y_{t-1}, y_t] + end[y_T].

``log Z(x)`` is computed exactly by the forward recursion and the best labelling by Viterbi, both in log space.
Training maximises the conditional log-likelihood by gradient ascent (autograd through the forward recursion gives
the expected-feature-count gradient of Section 5.1). Variable-length batches use a left-aligned boolean mask; hard
transition constraints (e.g. BIO validity) are applied as ``-inf`` scores, so forbidden transitions get zero
probability and never appear in decodes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import nn

from ...exceptions import ConfigurationError, DataError
from ...utils.registry import register_model

__all__ = ["CRFConfig", "CRFTagger", "LinearChainCRF", "bio_transition_constraints"]

Reduction = Literal["mean", "sum", "token_mean", "none"]


@dataclass
class CRFConfig:
    """Configuration of :class:`CRFTagger`.

    Attributes:
        input_dim: Backbone feature dimension.
        num_tags: Number of tags ``K``.
        hidden_dims: Optional MLP hidden sizes before the emission layer.
        dropout: Dropout of the MLP.
        reduction: Default reduction of the log-likelihood.
    """

    input_dim: int = 16
    num_tags: int = 5
    hidden_dims: list[int] = field(default_factory=list)
    dropout: float = 0.0
    reduction: Reduction = "mean"


def bio_transition_constraints(tag_names: tuple[str, ...] | list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Allowed-transition masks for the BIO tagging scheme.

    ``I-X`` may only follow ``B-X`` or ``I-X``; a sequence may not start with ``I-X``. Every other transition, and every
    end tag, is allowed. Tags not starting with ``B-``/``I-`` (such as ``O``) are treated as outside tags.

    Args:
        tag_names: Tag strings in label-index order, e.g. ``("O", "B-PER", "I-PER")``.

    Returns:
        Tuple ``(allowed_transitions, allowed_start)`` of bool tensors with shapes (K, K) and (K,).
    """
    k = len(tag_names)
    allowed = torch.ones(k, k, dtype=torch.bool)
    allowed_start = torch.ones(k, dtype=torch.bool)
    for j, to_tag in enumerate(tag_names):
        if not to_tag.startswith("I-"):
            continue
        entity = to_tag[2:]
        allowed_start[j] = False
        for i, from_tag in enumerate(tag_names):
            allowed[i, j] = from_tag in (f"B-{entity}", f"I-{entity}")
    return allowed, allowed_start


@register_model("linear_chain_crf")
class LinearChainCRF(nn.Module):
    """
    Linear-chain CRF over emission scores.

    ``forward(emissions, tags, mask)`` returns the conditional log-likelihood ``log p(tags | x)`` (maximise it, or
    minimise its negative); :meth:`decode` returns Viterbi labellings, :meth:`marginals` per-token posteriors and
    :meth:`log_partition` the exact ``log Z(x)``. Emissions have shape (B, T, K); masks are (B, T) left-aligned.
    """

    def __init__(
        self,
        num_tags: int,
        allowed_transitions: torch.Tensor | None = None,
        allowed_start: torch.Tensor | None = None,
        allowed_end: torch.Tensor | None = None,
        reduction: Reduction = "sum",
        init_scale: float = 0.1,
    ) -> None:
        """Initialize the CRF.

        Args:
            num_tags: Number of tags ``K``.
            allowed_transitions: Optional (K, K) bool mask, ``True`` where ``i -> j`` is allowed.
            allowed_start: Optional (K,) bool mask of tags allowed at the first position.
            allowed_end: Optional (K,) bool mask of tags allowed at the last position.
            reduction: Default reduction of :meth:`forward`: ``"sum"`` over sequences, ``"mean"``, ``"token_mean"``
                (sum / number of valid tokens) or ``"none"``.
            init_scale: Transition scores start uniform in ``[-init_scale, init_scale]``.

        Raises:
            ConfigurationError: If ``num_tags`` < 1 or the constraints are inconsistent.
        """
        super().__init__()
        if num_tags < 1:
            raise ConfigurationError(f"num_tags must be >= 1, got {num_tags}")
        self.num_tags = num_tags
        self.reduction: Reduction = reduction
        k = num_tags
        self.transitions = nn.Parameter(torch.empty(k, k).uniform_(-init_scale, init_scale))
        self.start_transitions = nn.Parameter(torch.empty(k).uniform_(-init_scale, init_scale))
        self.end_transitions = nn.Parameter(torch.empty(k).uniform_(-init_scale, init_scale))
        self.register_buffer("allowed_transitions", torch.ones(k, k, dtype=torch.bool))
        self.register_buffer("allowed_start", torch.ones(k, dtype=torch.bool))
        self.register_buffer("allowed_end", torch.ones(k, dtype=torch.bool))
        if allowed_transitions is not None or allowed_start is not None or allowed_end is not None:
            self.set_transition_constraints(allowed_transitions, allowed_start, allowed_end)

    # ------------------------------------------------------------------ constraints
    def set_transition_constraints(
        self,
        allowed_transitions: torch.Tensor | None = None,
        allowed_start: torch.Tensor | None = None,
        allowed_end: torch.Tensor | None = None,
    ) -> None:
        """Set hard constraints; ``None`` leaves the corresponding mask unchanged.

        Args:
            allowed_transitions: (K, K) bool mask, ``True`` where ``i -> j`` is allowed.
            allowed_start: (K,) bool mask of allowed first tags.
            allowed_end: (K,) bool mask of allowed last tags.

        Raises:
            ConfigurationError: On a shape mismatch or if a mask forbids every path.
        """
        k = self.num_tags
        for name, value, shape in (
            ("allowed_transitions", allowed_transitions, (k, k)),
            ("allowed_start", allowed_start, (k,)),
            ("allowed_end", allowed_end, (k,)),
        ):
            if value is None:
                continue
            if tuple(value.shape) != shape:
                raise ConfigurationError(f"{name} must have shape {shape}, got {tuple(value.shape)}")
            getattr(self, name).copy_(value.to(torch.bool))
        if not bool(self.allowed_start.any()) or not bool(self.allowed_end.any()):
            raise ConfigurationError("constraints forbid every start or every end tag")

    def constrained_scores(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Start, transition and end scores with forbidden entries set to ``-inf``.

        Returns:
            Tuple ``(start (K,), transitions (K, K), end (K,))``.
        """
        neg_inf = float("-inf")
        start = self.start_transitions.masked_fill(~self.allowed_start, neg_inf)
        trans = self.transitions.masked_fill(~self.allowed_transitions, neg_inf)
        end = self.end_transitions.masked_fill(~self.allowed_end, neg_inf)
        return start, trans, end

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _prepare_mask(emissions: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        bsz, steps = emissions.shape[:2]
        if steps < 1:
            raise DataError("sequences must contain at least one step")
        if mask is None:
            return torch.ones(bsz, steps, dtype=torch.bool, device=emissions.device)
        mask = mask.to(device=emissions.device, dtype=torch.bool)
        if mask.shape != (bsz, steps):
            raise DataError(f"mask shape {tuple(mask.shape)} does not match emissions {(bsz, steps)}")
        if not bool(mask[:, 0].all()):
            raise DataError("every sequence needs a valid first step (mask must be a left-aligned prefix)")
        return mask

    # ------------------------------------------------------------------ inference on emissions
    def log_partition(self, emissions: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Exact ``log Z(x)`` by the forward recursion.

        Args:
            emissions: (B, T, K) emission scores.
            mask: Optional (B, T) left-aligned validity mask.

        Returns:
            (B,) log-partition values.
        """
        mask = self._prepare_mask(emissions, mask)
        emissions = emissions.masked_fill(~mask.unsqueeze(-1), 0.0)
        start, trans, end = self.constrained_scores()
        alpha = start + emissions[:, 0]
        for t in range(1, emissions.shape[1]):
            nxt = torch.logsumexp(alpha.unsqueeze(-1) + trans, dim=-2) + emissions[:, t]
            alpha = torch.where(mask[:, t : t + 1], nxt, alpha)
        return torch.logsumexp(alpha + end, dim=-1)

    def path_score(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Unnormalised score of a labelling.

        Args:
            emissions: (B, T, K) emission scores.
            tags: (B, T) integer tags; values at padded positions are ignored.
            mask: Optional (B, T) left-aligned validity mask.

        Returns:
            (B,) path scores.
        """
        mask = self._prepare_mask(emissions, mask)
        emissions = emissions.masked_fill(~mask.unsqueeze(-1), 0.0)
        tags = tags.long().masked_fill(~mask, 0)
        start, trans, end = self.constrained_scores()
        emit = emissions.gather(-1, tags.unsqueeze(-1)).squeeze(-1)  # (B, T)
        score = start[tags[:, 0]] + emit[:, 0]
        if tags.shape[1] > 1:
            step = trans[tags[:, :-1], tags[:, 1:]] + emit[:, 1:]
            score = score + torch.where(mask[:, 1:], step, torch.zeros_like(step)).sum(-1)
        last = mask.long().sum(-1) - 1
        return score + end[tags.gather(1, last.unsqueeze(-1)).squeeze(-1)]

    def viterbi_decode(
        self, emissions: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Highest-scoring labelling by the Viterbi recursion.

        Args:
            emissions: (B, T, K) emission scores.
            mask: Optional (B, T) left-aligned validity mask.

        Returns:
            Tuple ``(paths, scores)``: (B, T) long tags with ``-1`` at padded positions and (B,) best path scores.
        """
        mask = self._prepare_mask(emissions, mask)
        emissions = emissions.masked_fill(~mask.unsqueeze(-1), 0.0)
        start, trans, end = self.constrained_scores()
        bsz, steps, k = emissions.shape
        delta = start + emissions[:, 0]
        identity = torch.arange(k, device=emissions.device).expand(bsz, k)
        backpointers = []
        for t in range(1, steps):
            best, arg = (delta.unsqueeze(-1) + trans).max(dim=-2)
            valid = mask[:, t : t + 1]
            delta = torch.where(valid, best + emissions[:, t], delta)
            backpointers.append(torch.where(valid, arg, identity))
        scores, last = (delta + end).max(dim=-1)
        path = [last]
        for bp in reversed(backpointers):
            last = bp.gather(-1, last.unsqueeze(-1)).squeeze(-1)
            path.append(last)
        path.reverse()
        return torch.stack(path, dim=1).masked_fill(~mask, -1), scores

    def marginals(self, emissions: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Per-token posterior tag marginals by forward-backward.

        Args:
            emissions: (B, T, K) emission scores.
            mask: Optional (B, T) left-aligned validity mask.

        Returns:
            (B, T, K) marginals, zero at padded positions.
        """
        mask = self._prepare_mask(emissions, mask)
        emissions = emissions.masked_fill(~mask.unsqueeze(-1), 0.0)
        start, trans, end = self.constrained_scores()
        steps = emissions.shape[1]
        alphas = [start + emissions[:, 0]]
        for t in range(1, steps):
            nxt = torch.logsumexp(alphas[-1].unsqueeze(-1) + trans, dim=-2) + emissions[:, t]
            alphas.append(torch.where(mask[:, t : t + 1], nxt, alphas[-1]))
        # beta at the last valid position is the end score; padded positions carry it backwards unchanged.
        betas = [end.expand_as(alphas[-1])]
        for t in range(steps - 2, -1, -1):
            nxt = torch.logsumexp(trans + (emissions[:, t + 1] + betas[-1]).unsqueeze(-2), dim=-1)
            betas.append(torch.where(mask[:, t + 1 : t + 2], nxt, betas[-1]))
        betas.reverse()
        log_alpha, log_beta = torch.stack(alphas, 1), torch.stack(betas, 1)
        log_z = torch.logsumexp(log_alpha[:, -1] + end, dim=-1)
        return torch.exp(log_alpha + log_beta - log_z[:, None, None]) * mask.unsqueeze(-1)

    # ------------------------------------------------------------------ public API
    @staticmethod
    def _reduce(values: torch.Tensor, mask: torch.Tensor, reduction: Reduction) -> torch.Tensor:
        if reduction == "none":
            return values
        if reduction == "sum":
            return values.sum()
        if reduction == "token_mean":
            return values.sum() / mask.sum().clamp_min(1)
        if reduction == "mean":
            return values.mean()
        raise ConfigurationError(f"unknown reduction {reduction!r}")

    def forward(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor | None = None,
        reduction: Reduction | None = None,
    ) -> torch.Tensor:
        """Conditional log-likelihood ``log p(tags | x) = score(x, tags) - log Z(x)``.

        Args:
            emissions: (B, T, K) emission scores.
            tags: (B, T) gold tags. Gold paths must satisfy the transition constraints (otherwise the value is -inf).
            mask: Optional (B, T) left-aligned validity mask.
            reduction: Overrides the default reduction set at construction.

        Returns:
            Reduced log-likelihood (scalar), or (B,) values for ``reduction="none"``.
        """
        mask = self._prepare_mask(emissions, mask)
        ll = self.path_score(emissions, tags, mask) - self.log_partition(emissions, mask)
        return self._reduce(ll, mask, reduction or self.reduction)

    def neg_log_likelihood(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor | None = None,
        reduction: Reduction | None = None,
    ) -> torch.Tensor:
        """Negative of :meth:`forward`, convenient as a training loss."""
        return -self.forward(emissions, tags, mask, reduction)

    @torch.no_grad()
    def decode(self, emissions: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Viterbi labelling.

        Args:
            emissions: (B, T, K) emission scores.
            mask: Optional (B, T) left-aligned validity mask.

        Returns:
            (B, T) long tags with ``-1`` at padded positions.
        """
        return self.viterbi_decode(emissions, mask)[0]


@register_model("crf_tagger")
class CRFTagger(nn.Module):
    """
    Sequence-labelling head: optional MLP + linear emission layer on backbone features, followed by a CRF.

    Put it on top of any sequence backbone that yields (B, T, D) features (an RNN, a transformer encoder, ...).
    """

    def __init__(self, config: CRFConfig, crf: LinearChainCRF | None = None) -> None:
        """Initialize the tagger.

        Args:
            config: Tagger configuration.
            crf: Optional pre-built CRF (e.g. with transition constraints); built from ``config`` otherwise.

        Raises:
            ConfigurationError: If ``crf.num_tags`` differs from ``config.num_tags``.
        """
        super().__init__()
        self.config = config
        layers: list[nn.Module] = []
        current = config.input_dim
        for hidden in config.hidden_dims:
            layers.extend([nn.Linear(current, hidden), nn.GELU(), nn.Dropout(config.dropout)])
            current = hidden
        layers.append(nn.Linear(current, config.num_tags))
        self.emission_proj = nn.Sequential(*layers)
        self.crf = crf if crf is not None else LinearChainCRF(config.num_tags, reduction=config.reduction)
        if self.crf.num_tags != config.num_tags:
            raise ConfigurationError(f"crf has {self.crf.num_tags} tags, config says {config.num_tags}")

    def emissions(self, features: torch.Tensor) -> torch.Tensor:
        """Emission scores (B, T, K) from features (B, T, D)."""
        return self.emission_proj(features)

    def forward(
        self,
        features: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor | None = None,
        reduction: Reduction | None = None,
    ) -> torch.Tensor:
        """Conditional log-likelihood of ``tags`` given backbone ``features`` (see :meth:`LinearChainCRF.forward`)."""
        return self.crf(self.emissions(features), tags, mask, reduction)

    @torch.no_grad()
    def decode(self, features: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Viterbi labelling (B, T) of backbone features."""
        return self.crf.decode(self.emissions(features), mask)
