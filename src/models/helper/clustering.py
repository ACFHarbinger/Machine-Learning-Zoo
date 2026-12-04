
"""
Clustering models for NGLab.
"""

from __future__ import annotations

from typing import Any

from ...utils.registry import register_model
from ..mac.base import ClassicalModel
from .clustering_algorithm.affinity_propagation import AffinityPropagationAlgorithm
from .clustering_algorithm.dbscan import DBSCANAlgorithm
from .clustering_algorithm.gmm import GMMAlgorithm
from .clustering_algorithm.hierarchical import HierarchicalClusteringAlgorithm
from .clustering_algorithm.kmeans import KMeansAlgorithm
from .clustering_algorithm.kmedians import KMediansAlgorithm
from .clustering_algorithm.spectral import SpectralClusteringAlgorithm


class ClusteringModel(ClassicalModel):
    """Base class for clustering models."""

    def __init__(self, **kwargs: Any) -> None:
        """Initialize ClusteringModel."""
        super().__init__(output_type="cluster")


class KMeansModel(ClusteringModel):
    """K-Means clustering model wrapper."""

    def __init__(self, n_clusters: int = 8, **kwargs: Any) -> None:
        """Initialize KMeansModel."""
        super().__init__()
        self.model = KMeansAlgorithm(n_clusters=n_clusters, **kwargs)


class HierarchicalClusteringModel(ClusteringModel):
    """Hierarchical clustering model wrapper."""

    def __init__(self, n_clusters: int = 2, **kwargs: Any) -> None:
        """Initialize HierarchicalClusteringModel."""
        super().__init__()
        self.model = HierarchicalClusteringAlgorithm(n_clusters=n_clusters, **kwargs)


class DBSCANModel(ClusteringModel):
    """DBSCAN clustering model wrapper."""

    def __init__(self, eps: float = 0.5, min_samples: int = 5, **kwargs: Any) -> None:
        """Initialize DBSCANModel."""
        super().__init__()
        self.model = DBSCANAlgorithm(eps=eps, min_samples=min_samples, **kwargs)


class GMMModel(ClusteringModel):
    """Gaussian Mixture Model (GMM) clustering wrapper."""

    def __init__(self, n_components: int = 1, **kwargs: Any) -> None:
        """Initialize GMMModel."""
        super().__init__()
        self.model = GMMAlgorithm(n_components=n_components, **kwargs)


class EMModel(GMMModel):
    """Expectation Maximisation (EM) clustering. Alias for Gaussian Mixture Model."""


class KMediansModel(ClusteringModel):
    """K-Medians clustering model wrapper."""

    def __init__(self, n_clusters: int = 8, **kwargs: Any) -> None:
        """Initialize KMediansModel."""
        super().__init__()
        self.model = KMediansAlgorithm(n_clusters=n_clusters, **kwargs)


@register_model("spectral_clustering")
class SpectralClusteringModel(ClusteringModel):
    """Normalised spectral clustering (``L_sym`` + row normalisation + k-means) wrapper.

    ``forward`` on new points returns the label of the nearest training sample.
    """

    def __init__(self, n_clusters: int = 8, **kwargs: Any) -> None:
        """Initialise SpectralClusteringModel.

        Args:
            n_clusters: Number of clusters.
            **kwargs: Forwarded to :class:`SpectralClusteringAlgorithm` (``affinity``, ``n_neighbors``, ``gamma``,
                ``mutual``, ``eigen_solver``, ``n_init``, ``random_state``).
        """
        super().__init__()
        self.model = SpectralClusteringAlgorithm(n_clusters=n_clusters, **kwargs)


@register_model("affinity_propagation")
class AffinityPropagationModel(ClusteringModel):
    """Affinity Propagation (exemplar message passing) wrapper; new points go to their nearest exemplar."""

    def __init__(self, damping: float = 0.5, preference: float | None = None, **kwargs: Any) -> None:
        """Initialise AffinityPropagationModel.

        Args:
            damping: Message damping factor in ``[0.5, 1)``.
            preference: Self-similarity; ``None`` uses the median similarity.
            **kwargs: Forwarded to :class:`AffinityPropagationAlgorithm`.
        """
        super().__init__()
        self.model = AffinityPropagationAlgorithm(damping=damping, preference=preference, **kwargs)
