"""Resource controls for local verification, without launching a simulator."""
import signal
import subprocess
from threading import Event

import pytest

from tools import cpu_debug_budget as budget
from tools import verify_official_cpu_pair as pair


def test_deducts_other_host_workloads_and_obeys_parent_cgroup(tmp_path):
    info = tmp_path / "meminfo"
    info.write_text("MemTotal: 1000 kB\nMemAvailable: 750 kB\nSwapFree: 99999 kB\n")
    group = tmp_path / "cgroup"
    group.write_text("0::/tenant/session\n")
    parent = tmp_path / "tenant"
    leaf = parent / "session"
    leaf.mkdir(parents=True)
    (leaf / "memory.max").write_text("max")
    assert budget.headroom(info, group, tmp_path) == 550 * 1024
    (parent / "memory.max").write_text("10000")
    (parent / "memory.current").write_text("7000")
    assert budget.headroom(info, group, tmp_path) == 1000
    info.write_text("MemTotal: 1000 kB\nMemAvailable: 199 kB\n")
    assert budget.headroom(info, group, tmp_path) == -1024


def test_high_pressure_refuses_new_work(monkeypatch):
    monkeypatch.setattr(budget, "headroom", lambda: 0)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("unexpected launch"))
    with pytest.raises(MemoryError, match="80%"):
        budget.run_checked(["not-a-command"])


@pytest.mark.parametrize("failed_driver", [False, True])
def test_pressure_or_failed_driver_cancels_only_the_owned_process_group(monkeypatch, failed_driver):
    remaining = iter([100, 0])
    monkeypatch.setattr(budget, "headroom", lambda: next(remaining))
    killed = []
    monkeypatch.setattr(budget.os, "killpg", lambda pid, sig: killed.append((pid, sig)))

    class Process:
        pid = 987
        returncode = -9 if failed_driver else None

        def __init__(self, command, *, start_new_session):
            assert start_new_session

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def poll(self):
            return self.returncode

        def wait(self, timeout):
            raise subprocess.TimeoutExpired("fake", timeout)

    monkeypatch.setattr(subprocess, "Popen", Process)
    cancel = Event()
    with pytest.raises(subprocess.CalledProcessError if failed_driver else MemoryError):
        budget.run_checked(["fake"], cancel=cancel)
    assert cancel.is_set()
    assert killed == [(Process.pid, signal.SIGKILL)]
    with pytest.raises(InterruptedError):
        budget.run_checked(["sibling"], cancel=cancel)
    assert killed == [(Process.pid, signal.SIGKILL)]


@pytest.mark.parametrize("case,gib", [("c16:0:two:serving", 36), ("c16:1:multi:fault:serving", 36),
                                      ("c16:0:hk2:serving", 36), ("q4:0:full", 12)])
def test_wave_requires_headroom_for_even_one_simulation(case, gib):
    estimate = gib * 1024**3
    for amount in (1024**2, estimate - 1):
        with pytest.raises(MemoryError):
            pair.wave_width(case, 4, amount)
    assert pair.wave_width(case, 4, estimate) == 1
    assert pair.wave_width(case, 4, 2 * estimate) == 2


def test_pair_rechecks_headroom_before_each_wave(tmp_path, monkeypatch):
    # The control and eleven C16 ablation arms span eight waves.
    remaining = iter([90, 50, 80, 50] * 2)
    widths = []
    monkeypatch.setattr(pair, "headroom", lambda: next(remaining) * 1024**3)
    monkeypatch.setattr(pair, "check_budget", lambda: None)
    monkeypatch.setattr(pair, "prepare_inputs", lambda *args: None)
    monkeypatch.setattr(pair, "run_arm", lambda *args: None)
    monkeypatch.setattr(pair, "compare", lambda *args: {"status": "test"})
    executor = pair.ThreadPoolExecutor

    def tracked(max_workers):
        widths.append(max_workers)
        return executor(max_workers=max_workers)

    monkeypatch.setattr(pair, "ThreadPoolExecutor", tracked)
    pair.verify_cases(tmp_path, ["c16:1:multi:serving"], 31, {"cases": {}}, tmp_path / "report", workers=8)
    assert widths == [2, 1, 2, 1] * 2
