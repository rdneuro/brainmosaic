"""Convenience loader for HippUnfold outputs.

HippUnfold produces per-hemisphere hippocampal surfaces (GIFTI ``.surf.gii``)
plus per-vertex metric overlays (thickness, curvature, gyrification, surface
area) on a topology that is **fixed and corresponding across subjects** at a
given density -- so vertex ``i`` is the same anatomical location in every
subject, which makes group-level co-association and consensus trivial.

This module assembles the (long) BIDS-style file names and returns the mesh plus
a dict of metric blocks ready for :func:`brainmosaic.fusion.fuse_mfa`.

References
----------
DeKraker et al. (2022), Automated hippocampal unfolding for morphometry and
subfield segmentation with HippUnfold, eLife 11:e77945.
"""

from __future__ import annotations

import glob
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger("brainmosaic.io.hippunfold")

DEFAULT_METRICS = ("thickness", "curvature", "gyrification")


def _find_one(folder: Path, pattern: str) -> Optional[Path]:
    hits = sorted(glob.glob(str(folder / pattern)))
    return Path(hits[0]) if hits else None


def load_hippunfold(hippunfold_dir, subject: str, hemi: str,
                    density: str = "0p5mm", space: str = "T1w",
                    surface: str = "midthickness",
                    metrics: Sequence[str] = DEFAULT_METRICS,
                    label: str = "hipp") -> Dict[str, object]:
    """Load a HippUnfold surface and its metric overlays for one hemisphere.

    Parameters
    ----------
    hippunfold_dir : path-like
        The HippUnfold output root (the directory containing ``hippunfold/`` or
        the ``sub-*/surf`` tree directly).
    subject : str
        Subject label WITHOUT the ``sub-`` prefix (e.g. ``"001"``).
    hemi : {"L", "R"}
    density : str
        Surface density (e.g. ``"0p5mm"``, ``"2mm"``, ``"unfoldiso"``).
    space : str
        Surface space (``"T1w"`` native recommended for spectral/shape work;
        ``"unfold"``/``"canonical"`` flatten away the geometry HKS/WKS capture).
    surface : str
        Surface type (``"midthickness"``, ``"inner"``, ``"outer"``).
    metrics : sequence of str
        Metric overlays to load as blocks (``.shape.gii``/``.func.gii``).
    label : str
        Structure label (``"hipp"`` or ``"dentate"``).

    Returns
    -------
    dict
        ``{"vertices": (V,3), "faces": (F,3), "metrics": {name: (V,)},
        "surface_path": Path, "metric_paths": {name: Path}}``.

    Notes
    -----
    File names vary slightly across HippUnfold versions; this loader globs on the
    key BIDS entities (sub, hemi, den, label, suffix) to stay robust. If nothing
    matches, it raises with the directory it searched so paths can be corrected.
    """
    from .surfaces import load_surface, load_scalar

    root = Path(hippunfold_dir)
    # Accept either the output root or a direct surf/ dir.
    search_dirs = [
        root / "hippunfold" / f"sub-{subject}" / "surf",
        root / f"sub-{subject}" / "surf",
        root / "surf",
        root,
    ]
    surf_dir = next((d for d in search_dirs if d.is_dir()), None)
    if surf_dir is None:
        raise FileNotFoundError(
            f"Could not locate a HippUnfold surf/ dir under {root}. "
            f"Tried: {[str(d) for d in search_dirs]}")

    surf_pat = (f"sub-{subject}_hemi-{hemi}_space-{space}_den-{density}_"
                f"label-{label}_{surface}.surf.gii")
    surf_path = _find_one(surf_dir, surf_pat)
    if surf_path is None:
        # looser glob: drop space, allow any midthickness for this hemi/den/label
        surf_path = _find_one(
            surf_dir, f"sub-{subject}_hemi-{hemi}_*den-{density}_label-{label}_{surface}.surf.gii")
    if surf_path is None:
        raise FileNotFoundError(
            f"No HippUnfold surface matching hemi-{hemi} den-{density} "
            f"label-{label} {surface} in {surf_dir}")

    vertices, faces = load_surface(surf_path)

    metric_blocks: Dict[str, np.ndarray] = {}
    metric_paths: Dict[str, Path] = {}
    for m in metrics:
        mp = None
        for suffix in ("shape.gii", "func.gii"):
            mp = _find_one(
                surf_dir,
                f"sub-{subject}_hemi-{hemi}_*den-{density}_label-{label}_{m}.{suffix}")
            if mp is not None:
                break
        if mp is None:
            logger.info("HippUnfold metric %r not found for hemi-%s; skipping.", m, hemi)
            continue
        arr = np.asarray(load_scalar(mp)).ravel()
        if arr.shape[0] != vertices.shape[0]:
            logger.warning("Metric %r has %d values but surface has %d vertices; skipping.",
                           m, arr.shape[0], vertices.shape[0])
            continue
        metric_blocks[m] = arr
        metric_paths[m] = mp

    return {"vertices": vertices, "faces": faces, "metrics": metric_blocks,
            "surface_path": surf_path, "metric_paths": metric_paths}
