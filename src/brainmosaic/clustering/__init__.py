"""Clustering: spatial (contiguous) and spacetime (functional) subdivisions,
plus consensus/ensemble aggregation."""
from . import spatial, spacetime
from .consensus import (
    co_association_matrix, consensus_partition, stability_per_vertex,
)

__all__ = [
    "spatial", "spacetime", "co_association_matrix", "consensus_partition",
    "stability_per_vertex",
]
