"""Array-namespace backend dispatch for brainmosaic.

brainmosaic supports four numerical backends for its most expensive routines:

- ``"cpu"``    : NumPy / SciPy (always available, the reference path)
- ``"torch"``  : PyTorch (GPU via CUDA, autograd)
- ``"cupy"``   : CuPy (NVIDIA GPU drop-in for NumPy)
- ``"jax"``    : JAX (XLA JIT, functional)

Heavy dependencies are imported lazily so that importing brainmosaic never requires
torch/cupy/jax to be installed. Use :func:`get_backend` to resolve a backend
name to a small namespace object exposing the handful of operations brainmosaic
needs, and :func:`available_backends` to discover what is installed.

Notes
-----
The default backend is ``"cpu"``. Per project convention the eigensolver never
defaults to ``lobpcg``; the torch backend uses dense symmetric eigendecomposition
(``torch.linalg.eigh``) on the symmetrised operator unless an explicit sparse
solver is requested.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("brainmosaic.backend")

VALID_BACKENDS = ("cpu", "torch", "cupy", "jax")
DEFAULT_BACKEND = "cpu"

# How often to force a CUDA stream synchronisation during long SpMV loops.
# On some Ryzen/X570 + RTX 3090 configurations a flood of un-synchronised
# sparse-matrix-vector launches can hang the PCIe bus; synchronising every
# 4-12 launches avoids it. See :class:`SyncCounter`.
SPMV_SYNC_EVERY = 8


def _module_available(name: str) -> bool:
    """Return True if a module can be imported, without importing it eagerly."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def available_backends() -> List[str]:
    """List numerical backends that are importable in the current environment.

    Returns
    -------
    list of str
        Always contains ``"cpu"``; contains ``"torch"``, ``"cupy"`` and/or
        ``"jax"`` if those packages are installed.
    """
    backends = ["cpu"]
    if _module_available("torch"):
        backends.append("torch")
    if _module_available("cupy"):
        backends.append("cupy")
    if _module_available("jax"):
        backends.append("jax")
    return backends


def resolve_backend(backend: Optional[str]) -> str:
    """Validate a requested backend, falling back to CPU with a warning.

    Parameters
    ----------
    backend : str or None
        Requested backend name, or None to use :data:`DEFAULT_BACKEND`.

    Returns
    -------
    str
        A backend name guaranteed to be available.
    """
    if backend is None:
        return DEFAULT_BACKEND
    backend = backend.lower()
    if backend not in VALID_BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}; choose from {VALID_BACKENDS}."
        )
    if backend not in available_backends():
        logger.warning(
            "Backend %r requested but not installed; falling back to 'cpu'.",
            backend,
        )
        return "cpu"
    return backend


class _CpuNamespace:
    """NumPy/SciPy backend namespace (the reference implementation)."""

    name = "cpu"

    def __init__(self) -> None:
        self.xp = np

    def asarray(self, a, dtype=None):
        return np.asarray(a, dtype=dtype)

    def to_numpy(self, a) -> np.ndarray:
        return np.asarray(a)

    def free_memory(self) -> None:  # no-op on CPU
        return None

    def device_info(self) -> Dict[str, Any]:
        return {"backend": "cpu", "device": "cpu"}


class _TorchNamespace:
    """PyTorch backend namespace (lazy import)."""

    name = "torch"

    def __init__(self, device: Optional[str] = None) -> None:
        import torch  # lazy

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

    def asarray(self, a, dtype=None):
        torch = self.torch
        torch_dtype = None
        if dtype is not None:
            torch_dtype = {
                np.float32: torch.float32,
                np.float64: torch.float64,
                np.int64: torch.int64,
            }.get(np.dtype(dtype).type, None)
        if isinstance(a, torch.Tensor):
            t = a
        else:
            t = torch.as_tensor(np.asarray(a), dtype=torch_dtype)
        return t.to(self.device)

    def to_numpy(self, a) -> np.ndarray:
        if hasattr(a, "detach"):
            return a.detach().cpu().numpy()
        return np.asarray(a)

    def free_memory(self) -> None:
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def device_info(self) -> Dict[str, Any]:
        torch = self.torch
        info: Dict[str, Any] = {"backend": "torch", "device": str(self.device)}
        if torch.cuda.is_available() and self.device.type == "cuda":
            idx = self.device.index or 0
            props = torch.cuda.get_device_properties(idx)
            # NOTE: attribute is `total_memory` (never `total_mem`).
            info["gpu_name"] = props.name
            info["total_memory_gb"] = props.total_memory / 1024**3
            info["reserved_gb"] = torch.cuda.memory_reserved(idx) / 1024**3
            info["allocated_gb"] = torch.cuda.memory_allocated(idx) / 1024**3
        return info


class _CupyNamespace:
    """CuPy backend namespace (lazy import)."""

    name = "cupy"

    def __init__(self) -> None:
        import cupy as cp  # lazy

        self.cp = cp
        self.xp = cp

    def asarray(self, a, dtype=None):
        return self.cp.asarray(a, dtype=dtype)

    def to_numpy(self, a) -> np.ndarray:
        return self.cp.asnumpy(a)

    def free_memory(self) -> None:
        self.cp.get_default_memory_pool().free_all_blocks()

    def device_info(self) -> Dict[str, Any]:
        dev = self.cp.cuda.Device()
        free, total = dev.mem_info
        return {
            "backend": "cupy",
            "device": dev.id,
            "total_memory_gb": total / 1024**3,
            "free_gb": free / 1024**3,
        }


class _JaxNamespace:
    """JAX backend namespace (lazy import)."""

    name = "jax"

    def __init__(self) -> None:
        import jax  # lazy
        import jax.numpy as jnp

        self.jax = jax
        self.xp = jnp

    def asarray(self, a, dtype=None):
        return self.xp.asarray(a, dtype=dtype)

    def to_numpy(self, a) -> np.ndarray:
        return np.asarray(a)

    def free_memory(self) -> None:
        return None

    def device_info(self) -> Dict[str, Any]:
        return {"backend": "jax", "device": str(self.jax.devices()[0])}


def get_backend(backend: Optional[str] = None, device: Optional[str] = None):
    """Return a backend namespace object for the requested backend.

    Parameters
    ----------
    backend : str or None
        One of ``"cpu"``, ``"torch"``, ``"cupy"``, ``"jax"``. None -> CPU.
    device : str or None
        Device hint for the torch backend (e.g. ``"cuda:0"``). Ignored by others.

    Returns
    -------
    namespace
        Object exposing ``asarray``, ``to_numpy``, ``free_memory`` and
        ``device_info``.
    """
    backend = resolve_backend(backend)
    if backend == "cpu":
        return _CpuNamespace()
    if backend == "torch":
        return _TorchNamespace(device=device)
    if backend == "cupy":
        return _CupyNamespace()
    if backend == "jax":
        return _JaxNamespace()
    raise RuntimeError(f"Unreachable backend {backend!r}")


class SyncCounter:
    """Force CUDA stream synchronisation every ``every`` launches.

    Guards against PCIe bus hangs observed on some workstation configurations
    when many sparse-matrix-vector products are launched back-to-back without
    synchronisation. Use inside hot SpMV / eigensolver loops::

        sync = SyncCounter(backend="torch", every=8)
        for _ in range(n_iter):
            y = spmv(...)
            sync.tick()

    On non-CUDA backends ``tick`` is a cheap no-op.
    """

    def __init__(self, backend: Optional[str] = None, every: int = SPMV_SYNC_EVERY) -> None:
        if not 1 <= every <= 64:
            raise ValueError("`every` should be a small positive integer (1-64).")
        self.every = int(every)
        self._count = 0
        self._torch = None
        if resolve_backend(backend) == "torch":
            import torch  # lazy

            if torch.cuda.is_available():
                self._torch = torch

    def tick(self) -> None:
        """Advance the counter and synchronise when the interval elapses."""
        self._count += 1
        if self._torch is not None and (self._count % self.every == 0):
            self._torch.cuda.synchronize()

    def reset(self) -> None:
        self._count = 0
