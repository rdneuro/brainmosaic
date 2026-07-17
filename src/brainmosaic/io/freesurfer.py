"""FreeSurfer whole-brain I/O: surfaces, morphometry, annotations, and
volumetric-segmentation -> surface meshing via marching cubes.

All heavy readers (nibabel, scikit-image, trimesh) are imported lazily so that
importing brainmosaic does not require them. This module lets brainmosaic move
beyond the hippocampus to whole cortical hemispheres (``?h.white``/``?h.pial``)
and to subcortical structures extracted from ``aseg.mgz``.

Conventions
-----------
- Surface vertex coordinates are in FreeSurfer "surface RAS" (tkrRAS / Torig
  frame). To place them in the scanner/world frame of a volume, or to map them
  to voxel indices, use the volume's ``vox2ras-tkr`` transform
  (``MGHHeader.get_vox2ras_tkr()``).
- Cortical-ribbon label blocks in ``aparc+aseg``: left cortex ``1000-1999``,
  right cortex ``2000-2999`` (per FreeSurferColorLUT / ``mri_aparc2aseg``).

References
----------
- Fischl, Sereno, Tootell & Dale (1999), High-resolution intersubject averaging
  and a coordinate system for the cortical surface, HBM 8(4):272-284.
- Lewiner, Lopes, Vieira & Tavares (2003), Efficient implementation of Marching
  Cubes' cases with topological guarantees, J. Graphics Tools 8(2):1-15.
- Taubin (1995), Curve and surface smoothing without shrinkage, ICCV '95.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

logger = logging.getLogger("brainmosaic.io.freesurfer")

# Cortical ribbon label ranges in aparc+aseg (FreeSurferColorLUT).
LH_CORTEX_RANGE = (1000, 2000)
RH_CORTEX_RANGE = (2000, 3000)

# A few common aseg subcortical label ids (FreeSurferColorLUT), for convenience.
ASEG_LABELS: Dict[str, int] = {
    "Left-Thalamus": 10, "Left-Caudate": 11, "Left-Putamen": 12,
    "Left-Pallidum": 13, "Left-Hippocampus": 17, "Left-Amygdala": 18,
    "Left-Accumbens": 26, "Left-VentralDC": 28,
    "Right-Thalamus": 49, "Right-Caudate": 50, "Right-Putamen": 51,
    "Right-Pallidum": 52, "Right-Hippocampus": 53, "Right-Amygdala": 54,
    "Right-Accumbens": 58, "Right-VentralDC": 60,
}


def load_freesurfer_surface(subjects_dir, subject, hemi, surf="white",
                            ) -> Tuple[np.ndarray, np.ndarray]:
    """Load a FreeSurfer geometry surface.

    Parameters
    ----------
    subjects_dir : path-like
        FreeSurfer SUBJECTS_DIR.
    subject : str
        Subject id (the directory under ``subjects_dir``).
    hemi : {"lh", "rh"}
    surf : str
        Surface name (e.g. ``"white"``, ``"pial"``, ``"midthickness"``,
        ``"inflated"``, ``"sphere"``).

    Returns
    -------
    vertices : np.ndarray, shape (V, 3)  (tkrRAS / surface RAS)
    faces : np.ndarray, shape (F, 3)
    """
    import nibabel as nib  # lazy
    path = Path(subjects_dir) / subject / "surf" / f"{hemi}.{surf}"
    if not path.exists():
        raise FileNotFoundError(f"FreeSurfer surface not found: {path}")
    verts, faces = nib.freesurfer.read_geometry(str(path))
    return np.asarray(verts, np.float64), np.asarray(faces, np.int64)


def load_freesurfer_morph(subjects_dir, subject, hemi, measure="thickness",
                          ) -> np.ndarray:
    """Load a per-vertex FreeSurfer morphometry scalar (thickness/curv/sulc/...)."""
    import nibabel as nib  # lazy
    path = Path(subjects_dir) / subject / "surf" / f"{hemi}.{measure}"
    if not path.exists():
        raise FileNotFoundError(f"FreeSurfer morph data not found: {path}")
    return np.asarray(nib.freesurfer.read_morph_data(str(path)), np.float64)


def load_freesurfer_annot(annot_path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Read a FreeSurfer ``.annot`` parcellation.

    Returns
    -------
    labels : np.ndarray, shape (V,)
        Per-vertex parcel index into ``names`` (FreeSurfer fills unknown with 0;
        any negative values are clamped to 0).
    ctab : np.ndarray
        Colour table (RGBA + annotation value) as returned by nibabel.
    names : list of str
        Parcel names (decoded from bytes).
    """
    import nibabel as nib  # lazy
    annot_path = Path(annot_path)
    if not annot_path.exists():
        raise FileNotFoundError(f"annot not found: {annot_path}")
    labels, ctab, names = nib.freesurfer.read_annot(str(annot_path))
    labels = np.asarray(labels, np.int64).copy()
    labels[labels < 0] = 0
    names = [n.decode() if isinstance(n, (bytes, bytearray)) else str(n) for n in names]
    return labels, np.asarray(ctab), names


def resample_annot_to_subject(annot_path, subject_sphere_reg, fsaverage_sphere,
                              ) -> Tuple[np.ndarray, List[str]]:
    """Nearest-neighbour transfer of an fsaverage ``.annot`` onto a subject.

    The subject's ``?h.sphere.reg`` lives in the same spherical frame as the
    fsaverage ``?h.sphere``; for each subject vertex the nearest fsaverage vertex
    on the unit sphere carries the parcel label -- the categorical-label
    behaviour of ``mri_surf2surf`` (nearest-neighbour, ``--mapmethod nnf``).

    Parameters
    ----------
    annot_path : path-like
        fsaverage-space annot.
    subject_sphere_reg : path-like
        Subject ``?h.sphere.reg`` geometry.
    fsaverage_sphere : path-like
        fsaverage ``?h.sphere`` geometry (must match the annot's vertex count).

    Returns
    -------
    parcels : np.ndarray, shape (n_subject_vertices,)
    names : list of str
    """
    import nibabel as nib  # lazy
    from scipy.spatial import cKDTree

    labels, _, names = load_freesurfer_annot(annot_path)
    coords_fsavg, _ = nib.freesurfer.read_geometry(str(fsaverage_sphere))
    coords_subj, _ = nib.freesurfer.read_geometry(str(subject_sphere_reg))
    if coords_fsavg.shape[0] != labels.shape[0]:
        raise ValueError(
            f"fsaverage sphere has {coords_fsavg.shape[0]} vertices but the annot "
            f"has {labels.shape[0]}; mismatched fsaverage resolution.")

    def _unit(x):
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

    tree = cKDTree(_unit(np.asarray(coords_fsavg, float)))
    _, nn = tree.query(_unit(np.asarray(coords_subj, float)), k=1)
    parcels = labels[nn].copy()
    parcels[parcels < 0] = 0
    return parcels.astype(np.int64), names


def _taubin_smooth(vertices, faces, iterations=20, lamb=0.5, nu=-0.53):
    """Taubin lambda|mu smoothing (shrink-free) via trimesh if available."""
    try:
        import trimesh  # lazy
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        trimesh.smoothing.filter_taubin(mesh, lamb=lamb, nu=nu, iterations=iterations)
        return np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
    except Exception:
        logger.info("trimesh unavailable; skipping Taubin smoothing.")
        return vertices, faces


def segmentation_to_surface(segmentation, label_ids, smooth_sigma: float = 1.0,
                            level: float = 0.5, taubin_iterations: int = 20,
                            return_frame: str = "world",
                            ) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a triangulated surface from a volumetric label via marching cubes.

    Builds a binary mask for ``label_ids`` (extract ONE structure at a time to
    avoid non-manifold edges at label junctions), lightly Gaussian-smooths the
    mask to suppress voxel staircasing, runs the topologically-guaranteed Lewiner
    marching cubes, and maps the resulting vertices into the requested coordinate
    frame using the volume's affine.

    Parameters
    ----------
    segmentation : path-like or nibabel image
        Integer label volume (e.g. ``aseg.mgz``).
    label_ids : int or sequence of int
        Label value(s) forming the structure (use one structure per call).
    smooth_sigma : float
        Gaussian sigma (in voxels) applied to the binary mask before meshing.
        0 disables smoothing (sharper but more staircased).
    level : float
        Iso-level for marching cubes on the smoothed mask (0.5 for a binary mask).
    taubin_iterations : int
        Taubin smoothing iterations (0 disables). Taubin avoids the shrinkage of
        plain Laplacian smoothing.
    return_frame : {"world", "tkr", "voxel"}
        ``"world"`` applies the scanner affine; ``"tkr"`` applies the
        vox2ras-tkr transform (FreeSurfer surface RAS, matches ``?h.white``);
        ``"voxel"`` returns raw voxel-index coordinates.

    Returns
    -------
    vertices : np.ndarray, shape (V, 3)
    faces : np.ndarray, shape (F, 3)

    Notes
    -----
    Validate topology (Euler characteristic via
    :func:`brainmosaic.eda.mesh_quality`) before LBO spectral analysis: HKS/WKS
    assume a clean 2-manifold.
    """
    import nibabel as nib  # lazy
    from scipy import ndimage
    from skimage.measure import marching_cubes  # lazy

    if isinstance(segmentation, (str, Path)):
        img = nib.load(str(segmentation))
    else:
        img = segmentation
    data = np.asarray(img.dataobj)
    if data.ndim == 4:
        data = data[..., 0]

    ids = np.atleast_1d(np.asarray(label_ids)).ravel()
    mask = np.isin(data, ids).astype(np.float64)
    if mask.sum() == 0:
        raise ValueError(f"No voxels found for label_ids={label_ids!r}.")

    if smooth_sigma and smooth_sigma > 0:
        mask = ndimage.gaussian_filter(mask, sigma=float(smooth_sigma))

    # Lewiner marching cubes (topological guarantees). Vertices come out in
    # voxel-index coordinates (i, j, k) matching array indexing. allow_degenerate
    # is disabled so the result is a clean 2-manifold (HKS/WKS assume this).
    verts_vox, faces, _normals, _vals = marching_cubes(mask, level=level,
                                                       method="lewiner",
                                                       allow_degenerate=False)

    if return_frame == "voxel":
        verts = verts_vox
    else:
        if return_frame == "tkr":
            try:
                affine = img.header.get_vox2ras_tkr()
            except AttributeError as exc:
                raise ValueError(
                    "return_frame='tkr' requires an MGH/MGZ image with a "
                    "vox2ras-tkr transform.") from exc
        elif return_frame == "world":
            affine = img.affine
        else:
            raise ValueError("return_frame must be 'world', 'tkr', or 'voxel'.")
        homog = np.c_[verts_vox, np.ones(len(verts_vox))]          # (V, 4)
        verts = (affine @ homog.T).T[:, :3]                        # (V, 3) world

    verts = np.asarray(verts, np.float64)
    faces = np.asarray(faces, np.int64)
    if taubin_iterations and taubin_iterations > 0:
        verts, faces = _taubin_smooth(verts, faces, iterations=taubin_iterations)
    return verts, faces


def cortex_ribbon_voxels(aseg: np.ndarray, hemi: str) -> np.ndarray:
    """Voxel ijk indices of one hemisphere's cortical ribbon from aparc+aseg."""
    aseg = np.asarray(aseg)
    if hemi == "lh":
        mask = (aseg >= LH_CORTEX_RANGE[0]) & (aseg < LH_CORTEX_RANGE[1]) & (aseg != 1000)
        if not mask.any():
            mask = aseg == 3                      # Left-Cerebral-Cortex fallback
    elif hemi == "rh":
        mask = (aseg >= RH_CORTEX_RANGE[0]) & (aseg < RH_CORTEX_RANGE[1]) & (aseg != 2000)
        if not mask.any():
            mask = aseg == 42                     # Right-Cerebral-Cortex fallback
    else:
        raise ValueError("hemi must be 'lh' or 'rh'.")
    return np.argwhere(mask)
