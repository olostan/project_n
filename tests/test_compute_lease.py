"""Lease client tests against a synthetic daemon on a temporary Unix socket."""

import json
import socket
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from compute.lease import LeaseBusyError, LeaseUnavailableError, lease

GRANT = {"acquired": True, "env": {"CUDA_VISIBLE_DEVICES": "1", "LD_PRELOAD": "unwanted"}}


class FakeDaemon:
    def __init__(self, path: Path, replies: list[dict[str, object]], drop: bool = False) -> None:
        self.request: dict[str, object] = {}
        self.client_closed = threading.Event()
        self._replies, self._drop = replies, drop
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.bind(str(path))
        self._server.listen(1)
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        client, _ = self._server.accept()
        with client, client.makefile("rb") as reader:
            length = 0
            while (line := reader.readline().strip()) != b"":
                if line.lower().startswith(b"content-length:"):
                    length = int(line.split(b":")[1])
            self.request = json.loads(reader.read(length))
            body = "".join(json.dumps(reply) + "\n" for reply in self._replies)
            client.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n" + body.encode())
            if not self._drop and reader.read() == b"":
                self.client_closed.set()


Start = Callable[..., FakeDaemon]


@pytest.fixture
def daemon(monkeypatch: pytest.MonkeyPatch) -> Iterator[Start]:
    # macOS limits socket paths to 104 bytes, which pytest's tmp_path exceeds.
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        path = Path(directory) / "d.sock"
        monkeypatch.setenv("PROJECT_N_COMPUTE_COORDINATOR", "resource-leased")
        monkeypatch.setenv("RLEASE_SOCKET", str(path))
        yield lambda replies, drop=False: FakeDaemon(path, replies, drop)


def test_default_needs_no_daemon(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PROJECT_N_COMPUTE_COORDINATOR", raising=False)
    with lease("llm") as held:
        assert held.env == {}
        assert not held.lost.is_set()


def test_waits_in_queue_then_releases(daemon: Start) -> None:
    fake = daemon([{"queued": True, "position": 1}, GRANT])
    with lease("llm", use="qwen4-vision", wait_sec=5) as held:
        assert held.env == {"CUDA_VISIBLE_DEVICES": "1"}
        assert not fake.client_closed.is_set()
    assert fake.client_closed.wait(5)
    assert not held.lost.is_set()
    assert fake.request["use"] == "qwen4-vision"
    assert fake.request["owner"] == "project-n"
    assert fake.request["hold_connection"] is True


def test_reports_a_lost_lease(daemon: Start) -> None:
    daemon([GRANT], drop=True)
    with lease("gpu0") as held:
        assert held.lost.wait(5)


@pytest.mark.parametrize(
    ("replies", "error"),
    [
        ([{"error": "busy"}], LeaseBusyError),
        ([{"error": "unload_failed"}], LeaseUnavailableError),
        ([], LeaseUnavailableError),
    ],
)
def test_no_grant_means_no_gpu_work(
    daemon: Start, replies: list[dict[str, object]], error: type[Exception]
) -> None:
    daemon(replies, drop=True)
    with pytest.raises(error), lease("gpu0"):
        pytest.fail("the block must not run without a lease")


@pytest.mark.usefixtures("daemon")
def test_unreachable_or_unknown_coordinator_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(LeaseUnavailableError), lease("gpu0"):
        pytest.fail("the block must not run without a lease")
    monkeypatch.setenv("PROJECT_N_COMPUTE_COORDINATOR", "typo")
    with pytest.raises(LeaseUnavailableError), lease("gpu0"):
        pytest.fail("the block must not run without a lease")
