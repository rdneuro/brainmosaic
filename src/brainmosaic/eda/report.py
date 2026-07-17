"""Assemble QC reports across the pipeline (pre vs post)."""
from __future__ import annotations
import logging
from typing import Dict, Optional
import numpy as np
from .qc import mesh_quality, descriptor_quality, partition_quality

logger = logging.getLogger("brainmosaic.eda.report")


def pipeline_report(vertices=None, faces=None, descriptors: Optional[Dict] = None,
                    labels=None) -> Dict[str, dict]:
    """Build a combined QC report dict from whatever stages are provided.

    Parameters
    ----------
    vertices, faces : optional mesh
    descriptors : dict of name -> (V, d) array, optional
    labels : np.ndarray, optional

    Returns
    -------
    dict
        Nested QC results keyed by ``mesh``, ``descriptors``, ``partition``.
    """
    report: Dict[str, dict] = {}
    if vertices is not None and faces is not None:
        report["mesh"] = mesh_quality(vertices, faces)
    if descriptors:
        report["descriptors"] = {
            name: descriptor_quality(arr, name=name) for name, arr in descriptors.items()
        }
    if labels is not None:
        report["partition"] = partition_quality(labels)
    return report


def print_report(report: Dict[str, dict]) -> None:
    """Pretty-print a QC report using rich if available."""
    try:
        from rich.console import Console
        from rich.table import Table
        console = Console()
        for section, content in report.items():
            table = Table(title=f"QC: {section}")
            table.add_column("metric"); table.add_column("value")
            items = content.items() if isinstance(content, dict) else []
            for k, v in items:
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        table.add_row(f"{k}.{kk}", str(vv))
                else:
                    table.add_row(str(k), str(v))
            console.print(table)
    except Exception:
        import json
        print(json.dumps(report, indent=2, default=str))
