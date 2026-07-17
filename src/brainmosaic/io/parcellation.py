"""Parcellation-agnostic label transfer between atlases, volumes, and meshes.

These functions let you put ANY atlas onto a brainmosaic mesh so you can later
compare brainmosaic's data-driven clusters against the atlas ROIs
(see :mod:`brainmosaic.statistics.atlas`). They are atlas-agnostic by
construction: nothing here is specific to Schaefer/Brainnetome/AAL.

Three directions are supported:

- :func:`assign_volume_labels_to_mesh` -- a labelled volume (NIfTI/MGZ atlas,
  e.g. Schaefer projected to a subject volume, or ``aparc+aseg``) onto an
  arbitrary mesh, via the volume affine (inverse-affine each vertex to voxel
  space, nearest-voxel lookup or neighbourhood majority vote).
- :func:`transfer_surface_labels` -- per-vertex labels from a source surface
  (e.g. a FreeSurfer ``.annot``, possibly fsaverage-resampled) onto an arbitrary
  target mesh, via nearest-neighbour.
- :func:`project_surface_parcellation_to_volume` -- the inverse of the user's
  Schaefer-200 script, generalised to any per-vertex parcellation: fill the
  cortical ribbon by nearest white-surface vertex.

References
----------
- mri_aparc2aseg (FreeSurfer): cortical ribbon fill by nearest surface vertex.
- nilearn.surface.vol_to_surf with ``interpolation='nearest_most_frequent'``
  (nilearn >= 0.12) is the reference implementation for volume->surface label
  sampling; used here as an optional backend.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

logger = logging.getLogger("brainmosaic.io.parcellation")


def _load_labeled_volume(atlas) -> Tuple[np.ndarray, np.ndarray]:
    """Return (data, affine) from a path, nibabel image, or (data, affine)."""
    if isinstance(atlas, (str, Path)):
        import nibabel as nib  # lazy
        img = nib.load(str(atlas))
        data = np.asarray(img.dataobj)
        return np.rint(data).astype(np.int64), np.asarray(img.affine, float)
    if isinstance(atlas, tuple) and len(atlas) == 2:
        data, affine = atlas
        return np.rint(np.asarray(data)).astype(np.int64), np.asarray(affine, float)
    # assume a nibabel image
    data = np.asarray(atlas.dataobj)
    return np.rint(data).astype(np.int64), np.asarray(atlas.affine, float)


def assign_volume_labels_to_mesh(vertices_world: np.ndarray, atlas,
                                 neighborhood: int = 0, background: int = 0,
                                 backend: str = "scipy",
                                 faces: Optional[np.ndarray] = None,
                                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Assign atlas labels from a labelled volume to mesh vertices.

    Parameters
    ----------
    vertices_world : np.ndarray, shape (V, 3)
        Mesh vertices in the SAME world frame as the atlas affine. For meshes in
        FreeSurfer tkr/surface-RAS, convert to world first (or pass an atlas
        whose affine is the tkr transform).
    atlas : path-like, nibabel image, or (data, affine) tuple
        Integer-labelled volume (any atlas).
    neighborhood : int
        If 0, use nearest-voxel lookup. If >0, take the majority nonzero label in
        a cube of half-width ``neighborhood`` voxels around each vertex (robust
        at parcel boundaries).
    background : int
        Label treated as background / unlabelled (kept as-is; flagged in mask).
    backend : {"scipy", "nilearn"}
        ``"nilearn"`` uses ``vol_to_surf(interpolation='nearest_most_frequent')``
        and requires ``faces`` (a full mesh); ``"scipy"`` is dependency-light.
    faces : np.ndarray, optional
        Required for ``backend="nilearn"``.

    Returns
    -------
    labels : np.ndarray, shape (V,)
        Assigned parcel label per vertex.
    assigned_mask : np.ndarray of bool, shape (V,)
        True where a non-background label was assigned (False at medial wall /
        out-of-volume / background vertices).
    """
    vertices_world = np.asarray(vertices_world, float)
    if vertices_world.ndim != 2 or vertices_world.shape[1] != 3:
        raise ValueError(f"vertices_world must be (V, 3); got {vertices_world.shape}.")

    if backend == "nilearn":
        if faces is None:
            raise ValueError("backend='nilearn' requires `faces`.")
        try:
            from nilearn.surface import vol_to_surf  # lazy
        except Exception as exc:
            raise ImportError(
                "backend='nilearn' requires nilearn>=0.12 "
                "(interpolation='nearest_most_frequent').") from exc
        if isinstance(atlas, (str, Path)):
            import nibabel as nib
            atlas_img = nib.load(str(atlas))
        else:
            atlas_img = atlas
        try:
            labels = vol_to_surf(atlas_img, (vertices_world, np.asarray(faces)),
                                 interpolation="nearest_most_frequent")
        except (TypeError, ValueError) as exc:
            raise ImportError(
                "backend='nilearn' needs nilearn>=0.12 for "
                "interpolation='nearest_most_frequent'. Your nilearn lacks it "
                "(note: eigenstrapping pins nilearn<=0.10.2). Use the default "
                "backend='scipy' instead.") from exc
        labels = np.rint(np.asarray(labels)).astype(np.int64)
        return labels, labels != background

    data, affine = _load_labeled_volume(atlas)
    inv = np.linalg.inv(affine)
    homog = np.c_[vertices_world, np.ones(len(vertices_world))]      # (V, 4)
    vox = (inv @ homog.T).T[:, :3]                                   # continuous ijk
    ijk = np.rint(vox).astype(np.int64)
    shape = np.array(data.shape)
    in_bounds = np.all((ijk >= 0) & (ijk < shape), axis=1)

    labels = np.full(vertices_world.shape[0], background, dtype=np.int64)
    valid = np.where(in_bounds)[0]
    vi, vj, vk = ijk[valid, 0], ijk[valid, 1], ijk[valid, 2]

    if neighborhood <= 0:
        labels[valid] = data[vi, vj, vk]
    else:
        r = int(neighborhood)
        for idx, (i, j, k) in zip(valid, zip(vi, vj, vk)):
            i0, i1 = max(i - r, 0), min(i + r + 1, shape[0])
            j0, j1 = max(j - r, 0), min(j + r + 1, shape[1])
            k0, k1 = max(k - r, 0), min(k + r + 1, shape[2])
            cube = data[i0:i1, j0:j1, k0:k1].ravel()
            cube = cube[cube != background]
            if cube.size:
                vals, counts = np.unique(cube, return_counts=True)
                labels[idx] = vals[np.argmax(counts)]
            else:
                labels[idx] = background

    return labels, labels != background


def transfer_surface_labels(source_vertices: np.ndarray, source_labels: np.ndarray,
                            target_vertices: np.ndarray) -> np.ndarray:
    """Nearest-neighbour transfer of per-vertex labels between two surfaces.

    Use for: a FreeSurfer ``.annot`` (already resampled to the subject, or on a
    matching surface) -> an arbitrary brainmosaic mesh; or fsaverage-sphere
    transfer when the two vertex sets live in the same frame.

    Parameters
    ----------
    source_vertices : np.ndarray, shape (S, 3)
    source_labels : np.ndarray, shape (S,)
    target_vertices : np.ndarray, shape (T, 3)

    Returns
    -------
    np.ndarray, shape (T,)
        Label per target vertex (nearest source vertex).
    """
    from scipy.spatial import cKDTree
    source_vertices = np.asarray(source_vertices, float)
    source_labels = np.asarray(source_labels)
    target_vertices = np.asarray(target_vertices, float)
    if source_vertices.shape[0] != source_labels.shape[0]:
        raise ValueError("source_vertices and source_labels length mismatch.")
    tree = cKDTree(source_vertices)
    _, nn = tree.query(target_vertices, k=1)
    return source_labels[nn]


def project_surface_parcellation_to_volume(
    reference, surface_parcels: Sequence[Tuple[np.ndarray, np.ndarray]],
    offsets: Optional[Sequence[int]] = None,
    cortex_masks: Optional[Sequence[np.ndarray]] = None,
    background: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fill a reference volume by nearest white-surface vertex (ribbon fill).

    Generalises the user's Schaefer-200 projection to ANY per-vertex
    parcellation and any number of surfaces. Each provided surface contributes
    its parcels to the voxels of its cortical mask via nearest-vertex lookup,
    with an optional per-surface label offset (e.g. RH offset by +N).

    Parameters
    ----------
    reference : path-like or nibabel image
        Reference volume providing geometry + (optionally) the cortex masks. For
        FreeSurfer the vertices are in tkr space, so the reference's
        ``vox2ras-tkr`` transform is used to map vertices to voxels.
    surface_parcels : sequence of (vertices, parcels)
        One ``(vertices (Vh,3) in tkrRAS, parcels (Vh,))`` per surface
        (e.g. LH then RH).
    offsets : sequence of int, optional
        Label offset added to each surface's parcels (default all 0).
    cortex_masks : sequence of (N_h, 3) voxel-index arrays, optional
        Cortical-ribbon voxels per surface. If None, derived from an
        ``aparc+aseg`` reference via the 1000/2000 ranges (lh then rh order
        assumed for two surfaces).
    background : int
        Background label.

    Returns
    -------
    volume : np.ndarray (int32), same shape as the reference
    affine : np.ndarray (4, 4)
        World affine of the reference (for saving a NIfTI).
    """
    import nibabel as nib  # lazy
    from scipy.spatial import cKDTree
    from .freesurfer import cortex_ribbon_voxels

    if isinstance(reference, (str, Path)):
        img = nib.load(str(reference))
    else:
        img = reference
    aseg = np.asarray(img.dataobj).astype(np.int64)
    if aseg.ndim == 4:
        aseg = aseg[..., 0]
    try:
        vox2ras_tkr = img.header.get_vox2ras_tkr()
    except AttributeError as exc:
        raise ValueError("reference must be an MGH/MGZ with a vox2ras-tkr "
                         "transform (vertices are in tkr space).") from exc
    inv_tkr = np.linalg.inv(vox2ras_tkr)

    out = np.full(aseg.shape, background, dtype=np.int32)
    n_surf = len(surface_parcels)
    offsets = list(offsets) if offsets is not None else [0] * n_surf
    if len(offsets) != n_surf:
        raise ValueError("offsets length must match number of surfaces.")
    default_hemis = ["lh", "rh"] if n_surf == 2 else [None] * n_surf

    for s, (verts, parcels) in enumerate(surface_parcels):
        verts = np.asarray(verts, float)
        parcels = np.asarray(parcels)
        # vertices (tkrRAS) -> continuous voxel coords
        homog = np.c_[verts, np.ones(len(verts))]
        vox = (inv_tkr @ homog.T).T[:, :3]

        if cortex_masks is not None:
            ribbon = np.asarray(cortex_masks[s])
        elif default_hemis[s] is not None:
            ribbon = cortex_ribbon_voxels(aseg, default_hemis[s])
        else:
            raise ValueError("Provide cortex_masks when #surfaces != 2.")
        if ribbon.shape[0] == 0:
            logger.warning("Surface %d: no cortical voxels found; skipping.", s)
            continue

        tree = cKDTree(vox)
        _, nn = tree.query(ribbon.astype(float), k=1)
        nn_parcel = parcels[nn]
        labelled = nn_parcel != background
        ijk = ribbon[labelled]
        out[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = nn_parcel[labelled] + offsets[s]

    return out, np.asarray(img.affine, float)
