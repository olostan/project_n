"""Take turns on shared GPUs through a local resource-leased daemon.

Set ``PROJECT_N_COMPUTE_COORDINATOR=resource-leased`` on a host shared with other programs.
The default, ``none``, always grants. Leases are cooperative scheduling, not isolation.
See https://github.com/olostan/resource-leased.
"""

import os
import threading
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field

import rlease

OWNER = "project-n"
# The daemon may choose devices. It may not change anything else about our processes.
_DEVICE_VARIABLES = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")


class LeaseBusyError(Exception):
    """Someone else holds the resource. Try again later; this is not a failure."""


class LeaseUnavailableError(Exception):
    """The configured coordinator could not grant a lease, so no GPU work may start."""


@dataclass
class Lease:
    """A granted lease. Stop GPU work when ``lost`` is set."""

    env: dict[str, str] = field(default_factory=dict)
    lost: threading.Event = field(default_factory=threading.Event)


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

    with ExitStack() as stack:
        try:
            held = stack.enter_context(
                rlease.lease(
                    resource,
                    use=use,
                    wait=wait_sec,
                    ttl=ttl_sec,
                    priority=priority,
                    owner=OWNER,
                )
            )
        except rlease.Busy as error:
            raise LeaseBusyError(f"{resource} is busy") from error
        except rlease.Error as error:
            raise LeaseUnavailableError(f"no lease for {resource}: {error}") from error
        env = {key: held.env[key] for key in _DEVICE_VARIABLES if key in held.env}
        yield Lease(env=env, lost=held.lost)
