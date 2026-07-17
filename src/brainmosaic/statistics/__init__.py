"""Statistical analysis of partitions: spatially-aware indices, SA-preserving
nulls, cluster quality, paired tests, and Bayesian confirmation."""
from .partition import (
    adjusted_rand_index, normalized_mutual_info, variation_of_information,
    spatial_rand_index,
)
from .nulls import (
    eigenstrapping_surrogates, brainsmash_surrogates, paired_label_permutation,
)
from .cluster_stats import (
    intra_inter_homogeneity, spatial_silhouette, energy_distance, rsa_compare,
    mantel_test,
)
from .paired import wilcoxon_paired, benjamini_hochberg, paired_permutation_map
from . import bayesian, atlas
from .atlas import (
    compare_partitions, parcel_overlap, spectral_homogeneity,
    random_parcellation, homogeneity_vs_null, cluster_atlas_concordance,
    aggregate_across_subjects,
)

__all__ = [
    "adjusted_rand_index", "normalized_mutual_info", "variation_of_information",
    "spatial_rand_index", "eigenstrapping_surrogates", "brainsmash_surrogates",
    "paired_label_permutation", "intra_inter_homogeneity", "spatial_silhouette",
    "energy_distance", "rsa_compare", "mantel_test", "wilcoxon_paired",
    "benjamini_hochberg", "paired_permutation_map", "bayesian", "atlas",
    "compare_partitions", "parcel_overlap", "spectral_homogeneity",
    "random_parcellation", "homogeneity_vs_null", "cluster_atlas_concordance",
    "aggregate_across_subjects",
]
