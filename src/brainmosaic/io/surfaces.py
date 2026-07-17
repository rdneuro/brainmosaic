"""Surface mesh and scalar-map I/O (GIFTI / FreeSurfer / npz).

All heavyweight readers (nibabel) are imported lazily so importing brainmosaic does
not require nibabel. HippUnfold outputs are GIFTI and load through
:func:`load_surface`.
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional, Tuple
import numpy as np

logger = logging.getLogger("brainmosaic.io.surfaces")


def load_surface(path) -> Tuple[np.ndarray, np.ndarray]:
    """Load a triangle mesh; returns (vertices (V,3), faces (F,3)).

    Supports GIFTI ``.surf.gii`` / ``.gii`` and FreeSurfer geometry
    (e.g. ``lh.white``) via nibabel, and ``.npz`` with ``vertices``/``faces``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix == ".npz":
        d = np.load(path)
        return d["vertices"].astype(float), d["faces"].astype(np.int64)
    import nibabel as nib  # lazy
    if path.name.endswith(".gii"):
        gii = nib.load(str(path))
        verts = gii.darrays[0].data.astype(float)
        faces = gii.darrays[1].data.astype(np.int64)
        return verts, faces
    # FreeSurfer geometry
    verts, faces = nib.freesurfer.read_geometry(str(path))
    return np.asarray(verts, float), np.asarray(faces, np.int64)


def load_scalar(path) -> np.ndarray:
    """Load a per-vertex scalar map (GIFTI func/shape, FreeSurfer morph, npy)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix == ".npy":
        return np.load(path)
    import nibabel as nib  # lazy
    if path.name.endswith(".gii"):
        gii = nib.load(str(path))
        return np.concatenate([d.data.ravel() for d in gii.darrays])
    return nib.freesurfer.read_morph_data(str(path))


def save_surface(path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Save a mesh to ``.npz`` (portable, dependency-free)."""
    path = Path(path)
    np.savez_compressed(path, vertices=np.asarray(vertices, float),
                        faces=np.asarray(faces, np.int64))
