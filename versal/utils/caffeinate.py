"""
Keep macOS awake during a run without changing its display or sleep settings.
"""

import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager

from versal.utils.logging import Logger


def _stop(process: subprocess.Popen[bytes]) -> None:
    """
    Reap the helper with bounded waits, preserving the run's outcome on cleanup errors.
    """

    try:
        try:
            process.terminate()
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            process.wait(timeout=1.0)
    except (OSError, subprocess.SubprocessError) as error:
        Logger.get_logger().warning("Could not stop caffeinate cleanly: %s", error)


@contextmanager
def keep_awake(*, enabled: bool = True) -> Iterator[None]:
    """
    Prevent idle system sleep on macOS until the run and its cleanup have finished.
    """

    if not enabled or sys.platform != "darwin":
        yield
        return

    try:
        process = subprocess.Popen(
            ["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            # Ctrl-C belongs to the application; keep the assertion during its final saves.
            start_new_session=True,
        )
    except OSError as error:
        Logger.get_logger().warning("Could not prevent idle sleep with caffeinate; continuing the run: %s", error)
        process = None

    try:
        yield
    finally:
        if process is not None:
            _stop(process)
