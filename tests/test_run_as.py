import getpass
import subprocess
from unittest.mock import MagicMock

import pytest

from trainq import executor, gpu_monitor
from trainq.schema import Job
from trainq.watcher import daemon

OTHER = "not-the-daemon-user"


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def fake_run(argv, **kwargs):
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return seen


def _job(user):
    return Job(command="c", ckpt_dir="/c", log_path="/l", user=user,
               on_complete="echo {ckpt_dir}", on_checkpoint="echo {name}")


def test_on_complete_runs_as_submitter(calls, monkeypatch):
    monkeypatch.setenv("PATH", "/daemon/bin")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    executor._run_on_complete(_job(OTHER), "failed")
    assert calls == [["sudo", "-n", "-u", OTHER, "-E", "-H",
                      "env", "PATH=/daemon/bin", "TRAINQ_JOB_STATUS=failed", "timeout", "-k", "10", "600", "bash", "-c", "echo /c"]]


@pytest.mark.parametrize("user", ["", getpass.getuser()])
def test_no_sudo_for_daemon_user(calls, user):
    executor._run_on_complete(_job(user), "completed")
    assert calls == [["bash", "-c", "echo /c"]]


class FakePopen:
    pid = 1
    started = []

    def __init__(self, argv, **kwargs):
        self.started.append(argv)


@pytest.fixture
def started(monkeypatch):
    monkeypatch.setattr(FakePopen, "started", [])
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    return FakePopen.started


def test_job_and_watcher_run_as_submitter(started, monkeypatch, tmp_path):
    monkeypatch.setattr(gpu_monitor, "query_gpus",
                        lambda: [gpu_monitor.GpuInfo(0, "gpu", 48000, 0, 48000, 0)])
    job = _job(OTHER)
    job.log_path = str(tmp_path / "job.log")
    job.watch_gpu = 3
    monkeypatch.setattr(executor, "_prepare_log", lambda job: None)  # uses sudo
    executor.start_job(MagicMock(), job, {})
    job_argv, watcher_argv = started
    assert job_argv[:4] == watcher_argv[:4] == ["sudo", "-n", "-u", OTHER]
    assert "--watch-gpu 3" in watcher_argv[-1]


def test_watcher_keeps_running_while_job_pid_belongs_to_another_user(monkeypatch, tmp_path):
    # With sudo, the tracked PID is a root process the watcher may not signal.
    monkeypatch.setattr(daemon.os, "kill", MagicMock(side_effect=[PermissionError, ProcessLookupError]))
    sleeps = []
    monkeypatch.setattr(daemon.time, "sleep", sleeps.append)
    daemon.watch(daemon.WatchConfig(ckpt_dir=str(tmp_path), poll_interval=77), training_pid=1)
    assert sleeps[0] == 77  # polled again instead of stopping at the first check


def test_prepare_log_runs_as_submitter(calls):
    assert executor._prepare_log(_job(OTHER)) is None
    assert calls[0][:4] == ["sudo", "-n", "-u", OTHER]


def test_prepare_log(tmp_path):
    job = _job("")
    job.log_path = str(tmp_path / "new dir" / "it's.log")
    (tmp_path / "new dir").mkdir()
    stale = tmp_path / "new dir" / "it's.log.exit"
    stale.write_text("0")
    assert executor._prepare_log(job) is None
    assert (tmp_path / "new dir" / "it's.log").exists() and not stale.exists()

    (tmp_path / "file").write_text("")
    job.log_path = str(tmp_path / "file" / "l")  # parent is a file
    assert executor._prepare_log(job)


def test_job_output_goes_to_log(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu_monitor, "query_gpus",
                        lambda: [gpu_monitor.GpuInfo(0, "gpu", 48000, 0, 48000, 0)])
    job = Job(command="echo out; echo err >&2; exit 3", ckpt_dir=str(tmp_path),
              log_path=str(tmp_path / "it's.log"))
    procs = {}
    executor.start_job(MagicMock(), job, procs)
    procs[job.job_id].wait(timeout=10)
    assert (tmp_path / "it's.log").read_text() == "out\nerr\n"
    assert executor.read_exit_code(job) == 3
