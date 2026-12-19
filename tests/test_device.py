import pytest
import torch

from studio.runner.check import smoke_test
from studio.runner.device import resolve_device


def test_auto_returns_a_valid_device():
    assert resolve_device("auto") in ("cuda", "mps", "cpu")


def test_cpu_always_works():
    assert resolve_device("cpu") == "cpu"
    assert smoke_test("cpu", size=64) >= 0


def test_unknown_device_rejected():
    with pytest.raises(ValueError):
        resolve_device("tpu")


def test_unavailable_device_gives_clear_error():
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="no CUDA GPU"):
            resolve_device("cuda")


@pytest.mark.gpu
def test_gpu_smoke():
    device = resolve_device("auto")
    if device == "cpu":
        pytest.skip("no GPU on this machine")
    assert smoke_test(device, size=64) >= 0
