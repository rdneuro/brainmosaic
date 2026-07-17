"""Core spectral geometry: LBO operator, eigendecomposition, descriptors."""
from .geometry import (
    triangle_areas, vertex_areas, adjacency_matrix, adjacency_list,
    geodesic_distance_matrix, edge_distances, adjacency_with_distances,
)
from .laplacian import cotangent_laplacian, laplacian_operator
from .decompose import Eigensystem, decompose_laplacian
from .descriptors import (
    Eigensystem as _Eigensystem,  # re-export convenience
    heat_kernel_signature, wave_kernel_signature, si_hks,
    default_time_scales, hks_scalar_summary,
)

__all__ = [
    "triangle_areas", "vertex_areas", "adjacency_matrix", "adjacency_list",
    "geodesic_distance_matrix", "edge_distances", "adjacency_with_distances",
    "cotangent_laplacian", "laplacian_operator",
    "Eigensystem", "decompose_laplacian", "heat_kernel_signature",
    "wave_kernel_signature", "si_hks", "default_time_scales", "hks_scalar_summary",
]
