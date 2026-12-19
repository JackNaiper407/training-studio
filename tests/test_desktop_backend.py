"""What the desktop app (Step 7) needs from the backend: a clean shutdown on request, and
shutting down by itself when the app that started it is gone."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from fastapi.testclient import TestClient

from studio.backend.app import BackendSettings, create_app
from studio.backend.parent import process_alive, watch_parent
from studio.cli import SHUTDOWN_TOKEN_ENV


def make_client(tmp_path, **settings):
    app = create_app(BackendSettings(home=tmp_path, start_worker=False, **settings))
    return TestClient(app)


def test_shutdown_is_off_unless_the_backend_was_given_a_token(tmp_path):
    with make_client(tmp_path) as client:
        r = client.post("/api/shutdown", headers={"X-Studio-Shutdown": "anything"})
        assert r.status_code == 404


def test_shutdown_needs_the_right_token(tmp_path):
    calls = []
    with make_client(tmp_path, shutdown_token="s3cret", request_shutdown=lambda: calls.append(1)) as client:
        assert client.post("/api/shutdown").status_code == 403
        assert client.post("/api/shutdown", headers={"X-Studio-Shutdown": "wrong"}).status_code == 403
        assert calls == []
        r = client.post("/api/shutdown", headers={"X-Studio-Shutdown": "s3cret"})
        assert r.status_code == 202 and calls == [1]


def test_shutdown_from_another_website_is_refused(tmp_path):
    calls = []
    with make_client(tmp_path, shutdown_token="s3cret", request_shutdown=lambda: calls.append(1)) as client:
        r = client.post("/api/shutdown", headers={"X-Studio-Shutdown": "s3cret", "Origin": "https://evil.example"})
        assert r.status_code == 403 and calls == []


def test_process_alive():
    assert process_alive(os.getpid())
    assert not process_alive(0)
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    assert not process_alive(child.pid)


def test_watch_parent_calls_back_once_the_process_ends():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1)"])
    gone = threading.Event()
    watch_parent(child.pid, gone.set, interval=0.1)
    assert not gone.wait(0.3)          # still running
    child.wait()
    assert gone.wait(5)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_health(port: int, proc: subprocess.Popen, timeout: float = 90) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise AssertionError(f"studio serve ended early:\n{proc.stdout.read()}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            time.sleep(0.3)
    raise AssertionError("studio serve didn't answer in time")


def serve(tmp_path, *extra, token=None):
    port = free_port()
    env = {k: v for k, v in os.environ.items() if k != SHUTDOWN_TOKEN_ENV}
    if token:
        env[SHUTDOWN_TOKEN_ENV] = token
    proc = subprocess.Popen([sys.executable, "-m", "studio.cli", "serve", "--port", str(port), "--home", str(tmp_path),
                             *extra], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc, port


def test_studio_serve_shuts_down_cleanly_when_asked(tmp_path):
    proc, port = serve(tmp_path, token="desktop-token")
    try:
        wait_for_health(port, proc)
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/shutdown", method="POST",
                                     headers={"X-Studio-Shutdown": "desktop-token"})
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.status == 202
        assert proc.wait(timeout=30) == 0
    finally:
        if proc.poll() is None:
            proc.kill()


def test_studio_serve_ends_when_its_parent_ends(tmp_path):
    parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    proc, port = serve(tmp_path, "--exit-with-parent", str(parent.pid))
    try:
        wait_for_health(port, proc)
        parent.kill()
        parent.wait()
        assert proc.wait(timeout=30) == 0
        assert "has ended: shutting down" in proc.stdout.read()
    finally:
        for p in (parent, proc):
            if p.poll() is None:
                p.kill()
