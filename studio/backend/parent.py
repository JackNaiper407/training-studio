"""Stop the backend when the program that started it is gone.

The desktop app (Step 7) starts `studio serve` and normally asks it to shut down cleanly
(`POST /api/shutdown`). If the app crashes or is killed, nobody asks, and on Windows the
backend would keep running with no window. `studio serve --exit-with-parent PID` watches that
process and shuts the backend down the same clean way (trainings save a checkpoint) once it ends.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable


def process_alive(pid: int) -> bool:
    """True while the process `pid` is running. Works on Windows, macOS and Linux."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        SYNCHRONIZE = 0x00100000
        handle = kernel32.OpenProcess(SYNCHRONIZE, False, pid)
        if not handle:
            return False   # no such process (or it ended and its id was released)
        try:
            WAIT_TIMEOUT = 0x102
            return kernel32.WaitForSingleObject(handle, 0) == WAIT_TIMEOUT
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True        # exists, owned by someone else
    return True


def watch_parent(pid: int, on_gone: Callable[[], None], interval: float = 2.0) -> threading.Thread:
    """Call `on_gone` once, from a background thread, when process `pid` has ended."""

    def loop() -> None:
        while process_alive(pid):
            time.sleep(interval)
        print(f"The program that started this backend (process {pid}) has ended: shutting down.",
              file=sys.stderr, flush=True)
        on_gone()

    thread = threading.Thread(target=loop, name="studio-parent-watch", daemon=True)
    thread.start()
    return thread
