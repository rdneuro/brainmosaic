"""Input/output: surfaces, scalar maps, clinical tables, descriptors,
FreeSurfer whole-brain I/O, HippUnfold, and parcellation-agnostic label transfer."""
from .surfaces import load_surface, load_scalar, save_surface
from .tables import load_clinical_csv, save_descriptors, load_descriptors
from .freesurfer import (
    load_freesurfer_surface, load_freesurfer_morph, load_freesurfer_annot,
    resample_annot_to_subject, segmentation_to_surface, cortex_ribbon_voxels,
    ASEG_LABELS,
)
from .hippunfold import load_hippunfold
from .parcellation import (
    assign_volume_labels_to_mesh, transfer_surface_labels,
    project_surface_parcellation_to_volume,
)

__all__ = [
    "load_surface", "load_scalar", "save_surface", "load_clinical_csv",
    "save_descriptors", "load_descriptors", "load_freesurfer_surface",
    "load_freesurfer_morph", "load_freesurfer_annot", "resample_annot_to_subject",
    "segmentation_to_surface", "cortex_ribbon_voxels", "ASEG_LABELS",
    "load_hippunfold", "assign_volume_labels_to_mesh", "transfer_surface_labels",
    "project_surface_parcellation_to_volume",
]
