"""Data-driven hyperparameter optimisation for brainmosaic clusterers.

Picks ddCRP hyperparameters (decay, alpha, and the NIW prior scale that controls
the K=1 collapse) from the data, via optuna / hyperopt / botorch backends with a
random-search fallback.
"""
from .objective import score_partition, VALID_OBJECTIVES, DEGENERATE_SCORE
from .optimize import (
    SearchSpace, TuningResult, autotune_ddcrp, autotune_ddcrp_functional,
    VALID_TUNERS,
)

__all__ = [
    "score_partition", "VALID_OBJECTIVES", "DEGENERATE_SCORE",
    "SearchSpace", "TuningResult", "autotune_ddcrp", "autotune_ddcrp_functional",
    "VALID_TUNERS",
]
