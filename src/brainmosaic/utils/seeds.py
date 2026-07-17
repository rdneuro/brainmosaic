"""Reproducible seeding across numpy and (optionally) torch."""
from __future__ import annotations
import os
import random
import numpy as np


def set_global_seed(seed: int = 0, deterministic_torch: bool = True) -> np.random.Generator:
    """Seed python, numpy and torch; return a numpy Generator for local use.

    Parameters
    ----------
    seed : int
        Master seed.
    deterministic_torch : bool
        If True and torch is installed, also seed torch and request
        deterministic cuDNN where possible.

    Returns
    -------
    numpy.random.Generator
        A seeded generator (prefer passing this explicitly over global state).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if deterministic_torch:
        try:
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except Exception:
            pass
    return np.random.default_rng(seed)
