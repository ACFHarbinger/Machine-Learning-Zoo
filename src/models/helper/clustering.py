
"""
Clustering models for NGLab.
"""

from __future__ import annotations

from typing import Any

from ...utils.registry import register_model
from ..competitive.art import FuzzyART, FuzzyARTMAP
from ..competitive.neural_gas import GrowingNeuralGas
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


@register_model("fuzzy_art")
class FuzzyARTModel(ClusteringModel):
    """Fuzzy ART incremental category learner wrapper (inputs in ``[0, 1]`` unless ``normalize=True``)."""

    def __init__(self, rho: float = 0.75, alpha: float = 0.001, beta: float = 1.0, **kwargs: Any) -> None:
        """Initialise FuzzyARTModel.

        Args:
            rho: Vigilance.
            alpha: Choice parameter.
            beta: Learning rate (``1`` is fast learning).
            **kwargs: Forwarded to :class:`FuzzyART` (``complement_coding``, ``max_categories``,
                ``n_epochs``, ``normalize``, ``shuffle``, ``random_state``).
        """
        super().__init__()
        self.model = FuzzyART(rho=rho, alpha=alpha, beta=beta, **kwargs)


@register_model("fuzzy_artmap")
class FuzzyARTMAPModel(ClassicalModel):
    """Fuzzy ARTMAP supervised classifier wrapper; ``fit(X, y)`` trains, ``forward`` returns class labels."""

    def __init__(self, rho: float = 0.0, alpha: float = 0.001, beta: float = 1.0, **kwargs: Any) -> None:
        """Initialise FuzzyARTMAPModel.

        Args:
            rho: Baseline ART_a vigilance.
            alpha: Choice parameter.
            beta: Learning rate (``1`` is fast learning).
            **kwargs: Forwarded to :class:`FuzzyARTMAP` (``epsilon``, ``complement_coding``, ``max_categories``,
                ``n_epochs``, ``normalize``, ``shuffle``, ``random_state``).
        """
        super().__init__(output_type="prediction")
        self.model = FuzzyARTMAP(rho=rho, alpha=alpha, beta=beta, **kwargs)


@register_model("growing_neural_gas")
class GrowingNeuralGasModel(ClusteringModel):
    """Growing Neural Gas wrapper; ``forward`` returns the graph-component label of the nearest unit.

    The learned graph is available as ``model.model.nodes_``, ``edges_`` and ``ages_``. ``fit`` runs from scratch;
    call ``model.model.partial_fit`` to keep growing the network on a stream.
    """

    def __init__(self, max_nodes: int = 100, **kwargs: Any) -> None:
        """Initialise GrowingNeuralGasModel.

        Args:
            max_nodes: Maximum number of units.
            **kwargs: Forwarded to :class:`GrowingNeuralGas` (``eps_b``, ``eps_n``, ``a_max``,
                ``lambda_``, ``alpha``, ``d``, ``n_epochs``, ``random_state``).
        """
        super().__init__()
        self.model = GrowingNeuralGas(max_nodes=max_nodes, **kwargs)
