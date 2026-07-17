"""brainmosaic -- spectral mesh parcellation, fusion & spatially-aware partition inference.

brainmosaic turns Laplace-Beltrami spectral shape descriptors (HKS/WKS) on brain
surface meshes into spatially-contiguous parcellations and validates them with
spatially-honest statistics. It is organised around three method fronts:

A. **Fusion** of HKS/WKS scales -- block-balanced MFA (default) and learned-weight
   multiple-kernel k-means, with optional topological / optimal-transport
   cross-checks (:mod:`brainmosaic.fusion`).
B. **Spatially-aware inference** -- spARI/spRI, eigenstrapping & variogram nulls
   for bounded surfaces, paired ipsi/contra tests (:mod:`brainmosaic.statistics`).
C. **Functional contiguous ddCRP** with a correct NIW collapsed marginal
   likelihood, on fPCA-compressed descriptor curves (:mod:`brainmosaic.clustering`).

Subpackages
-----------
backend, io, core, preprocessing, fusion, clustering, statistics, eda, viz, utils

Heavy dependencies (torch/jax/cupy, pymc/nutpie/numpyro/blackjax, nibabel,
pyvista, multipers, POT, eigenstrapping, brainsmash, scikit-fda, hdbscan) are
imported lazily; the CPU reference path runs with only numpy/scipy/scikit-learn/
matplotlib/networkx installed.
"""

from ._version import __version__

from . import (
    backend, core, fusion, clustering, statistics, preprocessing, eda, viz,
    io, utils, tuning,
)

# Most-used entry points, re-exported for convenience.
from .core import (
    decompose_laplacian, heat_kernel_signature, wave_kernel_signature,
    cotangent_laplacian, adjacency_list,
)
from .fusion import fuse_mfa, fuse_mkkm
from .clustering.spatial import cluster_ddcrp, NIWPrior
from .clustering.spacetime import cluster_ddcrp_functional
from .clustering import consensus_partition, co_association_matrix
from .tuning import autotune_ddcrp, autotune_ddcrp_functional
from .io import (
    load_surface, load_hippunfold, load_freesurfer_surface,
    segmentation_to_surface, assign_volume_labels_to_mesh,
)
from .statistics import (
    compare_partitions, cluster_atlas_concordance, homogeneity_vs_null,
)

__all__ = [
    "__version__", "backend", "core", "fusion", "clustering", "statistics",
    "preprocessing", "eda", "viz", "io", "utils", "tuning",
    "decompose_laplacian", "heat_kernel_signature", "wave_kernel_signature",
    "cotangent_laplacian", "adjacency_list", "fuse_mfa", "fuse_mkkm",
    "cluster_ddcrp", "NIWPrior", "cluster_ddcrp_functional",
    "consensus_partition", "co_association_matrix",
    "autotune_ddcrp", "autotune_ddcrp_functional",
    "load_surface", "load_hippunfold", "load_freesurfer_surface",
    "segmentation_to_surface", "assign_volume_labels_to_mesh",
    "compare_partitions", "cluster_atlas_concordance", "homogeneity_vs_null",
]
