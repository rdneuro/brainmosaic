"""Spatial (contiguous) clustering on a single mesh."""
from .ddcrp import (
    NIWPrior, DDCRP, DDCRPResult, cluster_ddcrp, niw_log_marginal, make_decay,
)
from .louvain import cluster_louvain
from .density import cluster_hdbscan
from .contiguous import cluster_ward_spatial, cluster_gmm_mrf

__all__ = [
    "NIWPrior", "DDCRP", "DDCRPResult", "cluster_ddcrp", "niw_log_marginal",
    "make_decay", "cluster_louvain", "cluster_hdbscan", "cluster_ward_spatial",
    "cluster_gmm_mrf",
]
