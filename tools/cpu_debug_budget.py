"""Memory-aware process supervision for local CANN CPU Debug verification."""

import logging
import os
from pathlib import Path
import signal
import subprocess


def headroom(meminfo=Path("/proc/meminfo"), cgroup=Path("/proc/self/cgroup"),
             root=Path("/sys/fs/cgroup")):
    """Bytes left before reaching 80% use, accounting for other workloads."""
    fields = {line.split(":")[0]: int(line.split()[1]) * 1024
              for line in meminfo.read_text().splitlines()
              if line.startswith(("MemTotal:", "MemAvailable:"))}
    remaining = fields["MemAvailable"] - fields["MemTotal"] // 5
    # A container may be tighter than the host. Check existing limits without
    # changing any cgroup settings. Swap does not count as available RAM.
    if cgroup.exists():
        for line in cgroup.read_text().splitlines():
            if not line.startswith("0::"):
                continue
            group = root / line[3:].lstrip("/")
            while group.is_relative_to(root):
                limit = group / "memory.max"
                if limit.is_file():
                    value = limit.read_text().strip()
                    if value != "max":
                        used = int((group / "memory.current").read_text())
                        remaining = min(remaining, int(value) * 4 // 5 - used)
                if group == root:
                    break
                group = group.parent
    return remaining


def check_budget(cancel=None):
    if cancel is not None and cancel.is_set():
        raise InterruptedError("local verification cancelled")
    if headroom() <= 0:
        if cancel is not None:
            cancel.set()
        raise MemoryError("80% memory budget reached, stopping local verification")


def run_checked(command, *, cancel=None, **kwargs):
    """Monitor the entire host and cancel only the process group we started."""
    check_budget(cancel)
    with subprocess.Popen(command, start_new_session=True, **kwargs) as proc:
        try:
            while proc.poll() is None:
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    check_budget(cancel)
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, command)
        except BaseException:
            if cancel is not None:
                cancel.set()
            # The simulator forks a process per actor. Stopping only the
            # driver can leave the expensive workers alive.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                logging.getLogger(__name__).debug("Verification group %s already exited", proc.pid)
            raise
