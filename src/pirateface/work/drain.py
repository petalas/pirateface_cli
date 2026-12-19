"""Stop one local worker at the next lease boundary, without signalling its process."""

import contextlib
import json
import sys
import time
import uuid

from pirateface.work import checkpoint, state


def _read(path):
    try:
        with path.open("rb") as stream:
            return json.loads(stream.read(64))
    except (FileNotFoundError, ValueError):
        return None


@contextlib.contextmanager
def running(name):
    """Publish a fresh token under the worker lock. Never inherit a previous run's drain."""
    active = checkpoint._path(name, "run")
    request = checkpoint._path(name, "drain")
    token = uuid.uuid4().hex
    checkpoint._write(active, token)
    try:
        yield lambda: _read(request) == token
    finally:
        active.unlink(missing_ok=True)
        request.unlink(missing_ok=True)


def request(name):
    label = name or "(unnamed)"
    active = checkpoint._path(name, "run")
    token = _read(active)
    if isinstance(token, str) and len(token) == 32:
        try:
            # A killed worker can leave its token behind, but its lock is gone.
            with state.lock(name):
                pass
        except state.CheckpointLocked:
            checkpoint._write(checkpoint._path(name, "drain"), token)
            if _read(active) == token:
                print(f"Drain requested for {label}.")
                return 0
    print(f"Worker {label} is not running or has already exited.", file=sys.stderr)
    return 1


def wait(seconds, requested):
    """An idle worker can exit promptly. Retry delays for a held lease are never shortened."""
    for _ in range(seconds):
        if requested():
            return
        time.sleep(1)
