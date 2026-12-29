"""GPU placement with --exclusive."""

import sys
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from trainq import client, executor, scheduler
from trainq.config import JOB_DETAIL_KEY, RUNNING_KEY
from trainq.gpu_monitor import GpuInfo
from trainq.schema import Job, JobStatus


def _job(job_id, **kw):
    return Job(command="c", ckpt_dir="/c", log_path="/l", job_id=job_id, **kw)


def _running(job_id, gpus, **kw):
    return _job(job_id, status=JobStatus.RUNNING, assigned_gpus=gpus,
                started_at="2026-12-23T00:00:00+00:00", **kw)


def _gpu(index, used_mb=0, procs=0):
    return GpuInfo(index, "gpu", 48000, used_mb, 48000 - used_mb, procs)


def _redis(*jobs):
    store = {f"{JOB_DETAIL_KEY}:{j.job_id}": j.to_json() for j in jobs}
    r = MagicMock()
    r.get.side_effect = store.get
    r.smembers.side_effect = lambda k: {
        j.job_id for j in jobs if k == RUNNING_KEY and j.status == JobStatus.RUNNING}
    r.zrange.return_value = [j.job_id for j in jobs if j.status == JobStatus.PENDING]
    return r


def _find(job, gpus, *running):
    with patch("trainq.gpu_monitor.query_gpus", return_value=gpus):
        return scheduler.find_gpus_for_job(_redis(*running), job)


@pytest.mark.parametrize("vram", [0, 10000])
def test_others_cannot_join_exclusive_gpu(vram):
    """Holds even with free VRAM and before the owner shows up in nvidia-smi."""
    owner = _running("own", [0], exclusive=True)
    job = _job("new", estimated_vram_mb=vram)
    assert _find(job, [_gpu(0)], owner) is None
    assert _find(job, [_gpu(0), _gpu(1)], owner) == [1]


def test_exclusive_waits_until_gpu_is_empty():
    job = _job("ex", exclusive=True, estimated_vram_mb=10000)
    assert _find(job, [_gpu(0, 5000, 1)]) is None       # enough VRAM, but in use
    assert _find(job, [_gpu(0)], _running("a", [0])) is None  # assigned, no process yet
    assert _find(job, [_gpu(0)]) == [0]


def test_sharing_unchanged_without_exclusive():
    job = _job("new", estimated_vram_mb=10000)
    assert _find(job, [_gpu(0, 20000, 1)], _running("a", [0], estimated_vram_mb=20000)) == [0]


def test_waiting_exclusive_does_not_block_disjoint_job():
    ex = _job("ex", exclusive=True, gpu_ids=[0], priority=1)
    other = _job("other", gpu_ids=[1], estimated_vram_mb=10000)
    r = _redis(ex, other, _running("a", [0]))
    gpus = [_gpu(0, 20000, 1), _gpu(1, 20000, 1)]
    with patch("trainq.gpu_monitor.query_gpus", return_value=gpus), \
         patch.object(scheduler, "query_gpus", return_value=gpus):
        assert scheduler.pick_next_job(r).job_id == "other"


def test_shareable_gpu_is_not_counted_as_free_for_exclusive():
    ex = _job("ex", exclusive=True, estimated_vram_mb=10000)
    with patch.object(scheduler, "query_gpus", return_value=[_gpu(0, 5000, 1)]):
        assert scheduler._estimate_top_gpu_available_hours(_redis(), ex) == float("inf")


def test_running_exclusive_does_not_stop_backfill_on_other_gpus():
    """Free VRAM on an exclusive GPU must not count as a slot the top job gets soon."""
    now = datetime.now(timezone.utc).isoformat()
    owner = _running("own", [0], exclusive=True, estimated_hours=10)
    shared = _running("a", [1], estimated_hours=1, estimated_vram_mb=20000)
    owner.started_at = shared.started_at = now
    top = _job("top", priority=1, estimated_vram_mb=30000, estimated_hours=5)
    short = _job("short", priority=5, estimated_vram_mb=15000, estimated_hours=0.2)
    gpus = [_gpu(0, 10000, 1), _gpu(1, 23000, 1)]
    with patch("trainq.gpu_monitor.query_gpus", return_value=gpus), \
         patch.object(scheduler, "query_gpus", return_value=gpus):
        assert scheduler.pick_next_job(_redis(owner, shared, top, short)).job_id == "short"


def test_start_job_respects_exclusive_owner(tmp_path):
    r = _redis(_running("own", [0], exclusive=True))
    job = _job("new", estimated_vram_mb=1000)
    job.log_path = str(tmp_path / "l")
    with patch("trainq.gpu_monitor.query_gpus", return_value=[_gpu(0)]), \
         patch.object(executor.subprocess, "Popen") as popen:
        executor.start_job(r, job, {})
    popen.assert_not_called()


@pytest.mark.parametrize("flags,expected", [([], False), (["--exclusive"], True)])
def test_submit_flag(flags, expected):
    r = MagicMock()
    argv = ["trainq", "submit", "--command", "c", "--ckpt-dir", "/c",
            "--log-path", "/l", "--description", "d", *flags]
    with patch.object(client, "_redis_client", return_value=r), patch.object(sys, "argv", argv):
        client.main()
    assert Job.from_json(r.set.call_args[0][1]).exclusive is expected
