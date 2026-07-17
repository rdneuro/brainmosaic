import numpy as np
from brainmosaic.backend import (
    available_backends, resolve_backend, get_backend, SyncCounter,
    available_bayes_backends, DRAWS, TUNES,
)


def test_cpu_always_available():
    assert "cpu" in available_backends()


def test_resolve_unknown_raises():
    import pytest
    with pytest.raises(ValueError):
        resolve_backend("quantum")


def test_unavailable_falls_back_to_cpu():
    # asking for an uninstalled backend resolves to cpu, not an error
    assert resolve_backend("cupy") in available_backends()


def test_cpu_namespace_roundtrip():
    ns = get_backend("cpu")
    a = np.arange(5.0)
    assert np.allclose(ns.to_numpy(ns.asarray(a)), a)
    assert ns.device_info()["backend"] == "cpu"


def test_sync_counter_noop_on_cpu():
    sync = SyncCounter(backend="cpu", every=4)
    for _ in range(10):
        sync.tick()   # must not raise without CUDA


def test_fixed_bayes_budget():
    assert DRAWS == 6000 and TUNES == 2000
    assert isinstance(available_bayes_backends(), list)
