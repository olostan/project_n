"""Take turns on shared GPUs through a local resource-leased daemon.

Set ``PROJECT_N_COMPUTE_COORDINATOR=resource-leased`` on a host shared with other programs.
The default, ``none``, always grants. Leases are cooperative scheduling, not isolation.
See https://github.com/olostan/resource-leased.
"""

import http.client
import json
import os
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field

OWNER = "project-n"
# The daemon may choose devices. It may not change anything else about our processes.
_DEVICE_VARIABLES = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")
# An unload hook may run for up to 60 seconds after the queue wait.
_UNLOAD_MARGIN_SEC = 90


class LeaseBusyError(Exception):
    """Someone else holds the resource. Try again later; this is not a failure."""


class LeaseUnavailableError(Exception):
    """The configured coordinator could not grant a lease, so no GPU work may start."""


@dataclass
class Lease:
    """A granted lease. Stop GPU work when ``lost`` is set."""

    env: dict[str, str] = field(default_factory=dict)
    lost: threading.Event = field(default_factory=threading.Event)


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


def _socket_path() -> str:
    if path := os.getenv("RLEASE_SOCKET"):
        return path
    if runtime_dir := os.getenv("XDG_RUNTIME_DIR"):
        return os.path.join(runtime_dir, "resource-leased.sock")
    return f"/tmp/resource-leased-{os.getuid()}.sock"


def _await_grant(response: http.client.HTTPResponse, resource: str) -> dict[str, str]:
    while line := response.readline():
        reply = json.loads(line)
        if reply.get("acquired"):
            env = reply.get("env") or {}
            return {key: str(env[key]) for key in _DEVICE_VARIABLES if key in env}
        if reply.get("error") == "busy":
            raise LeaseBusyError(f"{resource} is busy")
        if not reply.get("queued"):
            raise LeaseUnavailableError(f"lease refused: {reply.get('error', 'unknown')}")
    raise LeaseUnavailableError("coordinator closed the connection before granting")


@contextmanager
def lease(
    resource: str, *, use: str = "", wait_sec: int = 0, ttl_sec: int = 300, priority: str = "low"
) -> Iterator[Lease]:
    """Hold ``resource`` for the duration of the block.

    ``use`` names the model preset, so programs using the same one can share it. It is visible to
    other local programs: never put personal content in it. Lease one bounded unit of work at a
    time, because priority orders the queue but never interrupts a holder.
    """
    coordinator = os.getenv("PROJECT_N_COMPUTE_COORDINATOR", "none")
    if coordinator == "none":
        yield Lease()
        return
    if coordinator != "resource-leased":
        raise LeaseUnavailableError(f"unknown coordinator: {coordinator}")

    request = {
        "resource": resource,
        "use": use,
        "owner": OWNER,
        "priority": priority,
        "ttl": f"{ttl_sec}s",
        "wait": f"{wait_sec}s",
        "hold_connection": True,
        "progress": True,
    }
    connection = _UnixConnection(_socket_path(), timeout=wait_sec + _UNLOAD_MARGIN_SEC)
    try:
        connection.request("POST", "/v1/acquire", json.dumps(request))
        stream = connection.sock
        response = connection.getresponse()
        env = _await_grant(response, resource)
    except (LeaseBusyError, LeaseUnavailableError):
        connection.close()
        raise
    except (OSError, http.client.HTTPException, ValueError) as error:
        connection.close()
        raise LeaseUnavailableError(f"coordinator unreachable: {type(error).__name__}") from error

    held = Lease(env=env)
    releasing = threading.Event()
    stream.settimeout(None)

    def watch() -> None:
        with suppress(OSError, http.client.HTTPException, ValueError):
            response.readline()  # Any line, or the end of the stream, means the lease is gone.
        if not releasing.is_set():
            held.lost.set()

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        yield held
    finally:
        releasing.set()
        with suppress(OSError):
            stream.shutdown(socket.SHUT_RDWR)  # Closing the stream releases the lease.
        watcher.join(timeout=5)
        response.close()
        connection.close()
