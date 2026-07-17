"""Surface rendering: matplotlib 3D trisurf (always available) and lazy pyvista.

For a quick, dependency-light render use :func:`plot_surface_matplotlib`. For
publication-grade interactive/offscreen rendering use :func:`plot_surface_pyvista`
(requires pyvista). Designed for scalar maps and discrete partitions on
hippocampal / cortical meshes.
"""
from __future__ import annotations
import logging
from typing import Optional
import numpy as np
import matplotlib.pyplot as plt

from .style import publication_style, discrete_cmap, SEQUENTIAL_CMAP

logger = logging.getLogger("brainmosaic.viz.surfaces")


def plot_surface_matplotlib(vertices: np.ndarray, faces: np.ndarray,
                            scalars: Optional[np.ndarray] = None,
                            discrete: bool = False, cmap: Optional[str] = None,
                            ax=None, title: str = "", elev: float = 20,
                            azim: float = -60, clim=None):
    """Render a mesh with optional per-vertex scalars via matplotlib trisurf.

    Parameters
    ----------
    vertices : np.ndarray, shape (V, 3)
    faces : np.ndarray, shape (F, 3)
    scalars : np.ndarray, shape (V,), optional
        Per-vertex values; face colour = mean of its vertices.
    discrete : bool
        If True, treat scalars as integer labels (categorical colormap).
    cmap : str, optional
    ax : matplotlib 3D axis, optional
    title : str
    elev, azim : float
        View angles.
    clim : tuple, optional
        Colour limits for continuous maps.

    Returns
    -------
    matplotlib axis
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    vertices = np.asarray(vertices, float)
    faces = np.asarray(faces, np.int64)
    if ax is None:
        fig = plt.figure(figsize=(5, 4))
        ax = fig.add_subplot(111, projection="3d")
    tris = vertices[faces]                         # (F, 3, 3)
    coll = Poly3DCollection(tris, linewidths=0.0)
    if scalars is not None:
        scalars = np.asarray(scalars).ravel()
        face_vals = scalars[faces].mean(axis=1)
        if discrete:
            labels = scalars[faces].astype(int)
            face_lab = labels[:, 0]
            k = int(scalars.max()) + 1
            cm = discrete_cmap(max(k, 1))
            coll.set_facecolor(cm(face_lab % cm.N))
        else:
            cm = plt.get_cmap(cmap or SEQUENTIAL_CMAP)
            lo, hi = (clim if clim is not None
                      else (np.nanpercentile(face_vals, 2), np.nanpercentile(face_vals, 98)))
            norm = plt.Normalize(lo, hi)
            coll.set_facecolor(cm(norm(face_vals)))
    else:
        coll.set_facecolor((0.7, 0.7, 0.7))
        coll.set_edgecolor((0.3, 0.3, 0.3))
    ax.add_collection3d(coll)
    mins, maxs = vertices.min(0), vertices.max(0)
    ax.set_xlim(mins[0], maxs[0]); ax.set_ylim(mins[1], maxs[1]); ax.set_zlim(mins[2], maxs[2])
    try:
        ax.set_box_aspect(maxs - mins)
    except Exception:
        pass
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    return ax


def plot_surface_pyvista(vertices: np.ndarray, faces: np.ndarray,
                         scalars: Optional[np.ndarray] = None,
                         cmap: str = SEQUENTIAL_CMAP, off_screen: bool = True,
                         screenshot: Optional[str] = None):
    """Publication render via pyvista (lazy). Returns the plotter.

    Raises
    ------
    ImportError
        If pyvista is not installed.
    """
    try:
        import pyvista as pv  # lazy
    except Exception as exc:
        raise ImportError("plot_surface_pyvista requires pyvista.") from exc
    vertices = np.asarray(vertices, float)
    faces = np.asarray(faces, np.int64)
    padded = np.hstack([np.full((faces.shape[0], 1), 3, np.int64), faces]).ravel()
    mesh = pv.PolyData(vertices, padded)
    if scalars is not None:
        mesh["scalars"] = np.asarray(scalars).ravel()
    pl = pv.Plotter(off_screen=off_screen)
    pl.add_mesh(mesh, scalars="scalars" if scalars is not None else None,
                cmap=cmap, smooth_shading=True)
    if screenshot:
        pl.show(screenshot=screenshot)
    return pl
