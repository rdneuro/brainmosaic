"""Tabular I/O: clinical CSVs and descriptor matrices."""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional
import numpy as np

logger = logging.getLogger("brainmosaic.io.tables")


def load_clinical_csv(path, index_col: Optional[str] = None):
    """Load a clinical table as a pandas DataFrame (pandas imported lazily)."""
    import pandas as pd  # lazy
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, index_col=index_col)


def save_descriptors(path, **arrays) -> None:
    """Save named descriptor arrays (e.g. hks=..., wks=...) to ``.npz``."""
    np.savez_compressed(Path(path), **arrays)


def load_descriptors(path) -> dict:
    """Load a descriptor ``.npz`` into a plain dict of arrays."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path) as d:
        return {k: d[k] for k in d.files}
