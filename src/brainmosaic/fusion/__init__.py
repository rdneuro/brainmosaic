"""Fusion of HKS/WKS scales: balancing (MFA), learned weights (MKKM), distances,
and Stage-3 topological / optimal-transport cross-checks."""
from .mfa import FusionResult, fuse_mfa, fuse_concatenate
from .mkl import MKKMResult, fuse_mkkm, build_block_kernels
from .distance import (
    descriptor_distance, build_hybrid_distance, affinity_from_distance,
)
from .topological import multipers_available, bifiltration_vectorization
from .optimal_transport import pot_available, d2_clustering, wasserstein_distance_matrix

__all__ = [
    "FusionResult", "fuse_mfa", "fuse_concatenate", "MKKMResult", "fuse_mkkm",
    "build_block_kernels", "descriptor_distance", "build_hybrid_distance",
    "affinity_from_distance", "multipers_available", "bifiltration_vectorization",
    "pot_available", "d2_clustering", "wasserstein_distance_matrix",
]
