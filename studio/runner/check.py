"""`studio check`: report this machine's training device and prove PyTorch works on it."""

from __future__ import annotations

import platform
import sys
import time

from studio.runner.device import describe, resolve_device


def smoke_test(device: str, size: int = 512) -> float:
    """Run a small matrix multiply on `device`; return seconds taken."""
    import torch

    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)
    start = time.perf_counter()
    c = a @ b
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()
    _ = c.sum().item()  # forces the result back, so the op really ran
    return time.perf_counter() - start


def main() -> int:
    import torch

    device = resolve_device("auto")
    info = describe(device)
    print(f"Python     : {platform.python_version()} ({sys.platform}, {platform.machine()})")
    print(f"PyTorch    : {torch.__version__}")
    print(f"Device     : {info.device}")
    print(f"Hardware   : {info.name}" + (f" Â· {info.memory_gb} GB" if info.memory_gb else ""))
    try:
        secs = smoke_test(device)
    except Exception as exc:  # report clearly instead of a raw traceback
        print(f"Smoke test : FAILED on {device}: {exc}")
        return 1
    print(f"Smoke test : OK (512x512 matmul in {secs * 1000:.1f} ms)")
    if device == "cpu":
        print("Note       : no GPU found. Fine for coding and tests; train on Kaggle, cloud or a GPU machine.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
