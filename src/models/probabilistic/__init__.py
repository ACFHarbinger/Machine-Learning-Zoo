"""
Probabilistic Models Package.

Contains implementations of generative and probabilistic models such as:
- TimeGAN (Generative Adversarial Networks)
- Normalizing Flows
- Boltzmann Machines (RBM, DBN)
- Hopfield Networks
- Markov Chains
- Denoising Diffusion Probabilistic Models (DDPM)
- Conditional Flow Matching / rectified flow
- Noise-Conditional Score Network (NCSN) with annealed Langevin dynamics
- Joint Energy-based Model (JEM) with an SGLD replay buffer

``FlowMatching`` is importable from this package, but ``__all__`` lists it only as
``ConditionalFlowMatching`` (its registry id is ``conditional_flow_matching``) so that the
star-import in ``src.models`` cannot shadow another family's ``FlowMatching``.
"""

from .boltzmann import BoltzmannMachine
from .dbn import DeepBeliefNetwork
from .diffusion_unet import DiffusionUNet1D
from .flow import NormalizingFlow
from .flow_matching import FlowMatching as ConditionalFlowMatching

# Package-level names kept out of __all__ (redundant aliases mark them as deliberate re-exports).
from .flow_matching import FlowMatching as FlowMatching
from .flow_matching import FlowMatchingConfig as FlowMatchingConfig
from .gan import TimeGANDiscriminator, TimeGANGenerator
from .hopfield import HopfieldNetwork
from .jem import JEM, JEMConfig, ReplayBuffer
from .markov_chain import MarkovChain
from .rbm import RBM
from .score_network import NCSN, NCSNConfig

__all__ = [
    "JEM",
    "NCSN",
    "RBM",
    "BoltzmannMachine",
    "ConditionalFlowMatching",
    "DeepBeliefNetwork",
    "DiffusionUNet1D",
    "HopfieldNetwork",
    "JEMConfig",
    "MarkovChain",
    "NCSNConfig",
    "NormalizingFlow",
    "ReplayBuffer",
    "TimeGANDiscriminator",
    "TimeGANGenerator",
]
