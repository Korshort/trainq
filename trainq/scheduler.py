"""GPU scheduling and job prioritization (aging + backfill)."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import redis

from trainq.config import QUEUE_KEY, JOB_DETAIL_KEY, RUNNING_KEY, POLL_INTERVAL_SEC
from trainq.gpu_monitor import (
    VRAM_MARGIN_MB,
    find_available_gpus,
    query_gpus,
    _reserved_mb_for,
)
from trainq.progress import parse_training_progress
from trainq.schema import Job, JobStatus

log = logging.getLogger("trainq")

AGING_HOURS_PER_POINT = 30.0  # priority -1 per 30h waited (gentle aging so explicit priorities stay meaningful)
UNKNOWN_EST_HOURS = 24.0  # conservative estimate when estimated_hours=0 (unset)


def _effective_priority(job: Job) -> float:
    """Aging-adjusted effective priority. Lower runs first.

    For a job with started_at set (running/completed/etc.), the value is frozen
    at the started_at moment.
    """
    if job.started_at is not None:
        wait_hours = (
            datetime.fromisoformat(job.started_at)
            - datetime.fromisoformat(job.created_at)
        ).total_seconds() / 3600
    else:
        wait_hours = (
            datetime.now(timezone.utc) - datetime.fromisoformat(job.created_at)
        ).total_seconds() / 3600
    return job.priority - (wait_hours / AGING_HOURS_PER_POINT)


def _load_job(r: redis.Redis, job_id: str) -> Job | None:
    """Load a job object from Redis."""
    raw = r.get(f"{JOB_DETAIL_KEY}:{job_id}")
    if raw is None:
        return None
    return Job.from_json(raw)


def _save_job(r: redis.Redis, job: Job) -> None:
    """Save a job object to Redis."""
    r.set(f"{JOB_DETAIL_KEY}:{job.job_id}", job.to_json())


def _get_pending_jobs(r: redis.Redis) -> list[Job]:
    """Return all pending jobs sorted by effective priority."""
    items = r.zrange(QUEUE_KEY, 0, -1)
    jobs = []
    for job_id in items:
        job = _load_job(r, job_id)
        if job is None or job.status != JobStatus.PENDING:
            r.zrem(QUEUE_KEY, job_id)
            continue
        jobs.append(job)
    jobs.sort(key=_effective_priority)
    return jobs


def _gpus_blocked_by_exclusive(r: redis.Redis, job: Job) -> set[int]:
    """GPUs the job can't use because of the exclusive rule.

    Decided from running jobs in Redis, not nvidia-smi, so the rule holds before a
    process shows up on the GPU, while it briefly leaves, and across daemon restarts.
    """
    excluded: set[int] = set()
    for job_id in r.smembers(RUNNING_KEY):
        other = _load_job(r, job_id)
        if other is None or other.status != JobStatus.RUNNING:
            continue
        if job.exclusive or other.exclusive:
            excluded.update(other.assigned_gpus or [])
    return excluded


def find_gpus_for_job(r: redis.Redis, job: Job) -> list[int] | None:
    """Find GPUs for the job with the exclusive rule applied, or None if not possible."""
    # an exclusive job uses idle GPUs only, even with a VRAM estimate
    vram_mb = 0 if job.exclusive else job.estimated_vram_mb
    return find_available_gpus(job.gpu_count, job.gpu_ids, vram_mb, _gpus_blocked_by_exclusive(r, job))


def _estimate_job_remaining_hours(job: Job) -> float:
    """Estimate remaining time for a single running job."""
    if job.started_at is None:
        return UNKNOWN_EST_HOURS

    elapsed = (
        datetime.now(timezone.utc) - datetime.fromisoformat(job.started_at)
    ).total_seconds() / 3600

    # 1) estimate from actual progress via log parsing
    progress = parse_training_progress(job.log_path)
    if progress is not None and progress.progress > 0:
        return progress.estimate_remaining_hours(elapsed)

    # 2) estimated_hours fallback
    est = job.estimated_hours if job.estimated_hours > 0 else UNKNOWN_EST_HOURS
    return max(0, est - elapsed)


def _estimate_running_remaining_hours(r: redis.Redis) -> float:
    """Estimate the remaining time of the soonest-to-finish running job."""
    running_ids = r.smembers(RUNNING_KEY)
    min_remaining = float("inf")
    for job_id in running_ids:
        job = _load_job(r, job_id)
        if job is None or job.started_at is None:
            continue
        remaining = _estimate_job_remaining_hours(job)
        if remaining < min_remaining:
            min_remaining = remaining
    return min_remaining if min_remaining != float("inf") else 0


def _estimate_top_gpu_available_hours(r: redis.Redis, top: Job) -> float:
    """Estimated time until enough GPUs are free for the top job."""
    blocked = _gpus_blocked_by_exclusive(r, top)
    gpus = [g for g in query_gpus() if g.index not in blocked]
    free_count = sum(
        1
        for g in gpus
        if g.is_idle
        or (
            not top.exclusive
            and top.estimated_vram_mb > 0
            and (g.free_mb - _reserved_mb_for(g.index)) >= top.estimated_vram_mb + VRAM_MARGIN_MB
        )
    )
    needed = top.gpu_count - free_count
    if needed <= 0:
        return 0  # already available

    # remaining times of running jobs, ascending
    running_ids = r.smembers(RUNNING_KEY)
    remaining_list = []
    for job_id in running_ids:
        job = _load_job(r, job_id)
        if job is None or job.started_at is None:
            continue
        remaining_list.append(_estimate_job_remaining_hours(job))

    remaining_list.sort()
    if len(remaining_list) >= needed:
        return remaining_list[needed - 1]  # GPUs free once the needed-th job finishes
    return float("inf")  # cannot be satisfied


def _blocks_top_job(top: Job, gpus: list[int]) -> bool:
    """Whether the GPUs a backfill candidate would take overlap the GPUs the top job is waiting on.

    If they don't overlap, the top job's wait time doesn't increase at all, so
    reservation protection is unnecessary. If top.gpu_ids is None, the top job
    can use any GPU → always treated as overlapping.
    """
    if top.gpu_ids is None:
        return True
    return bool(set(gpus) & set(top.gpu_ids))


def pick_next_job(r: redis.Redis) -> Job | None:
    """Pick the next job via aging + backfill scheduling.

    1. sort by effective priority
    2. top job has enough GPUs → return the top job
    3. top job short on GPUs → look for a backfill candidate:
       - if it doesn't overlap the GPUs the top job waits on, allow unconditionally (no delay)
       - only if it overlaps, apply reservation protection: wait if it's lower
         priority than top and top will get GPUs soon
    """
    pending = _get_pending_jobs(r)
    if not pending:
        return None

    top = pending[0]
    free_gpus = find_gpus_for_job(r, top)
    if free_gpus is not None:
        return top  # top job can run

    # top job short on GPUs → search for backfill
    remaining_h = _estimate_running_remaining_hours(r)
    top_gpu_avail_h = _estimate_top_gpu_available_hours(r, top)

    for job in pending[1:]:
        gpus = find_gpus_for_job(r, job)
        if gpus is None:
            continue

        # doesn't overlap the GPUs the top job waits on → doesn't delay top, so start unconditionally.
        # (reservation protection means "don't take the resources top waits on", not "keep other GPUs idle too")
        if not _blocks_top_job(top, gpus):
            log.info(
                "Backfill: %s on GPU %s (top job %s waits on GPU %s, disjoint)",
                job.job_id, gpus, top.job_id, top.gpu_ids,
            )
            return job

        # no running jobs and top can't start soon → start unconditionally
        if remaining_h == 0 and top_gpu_avail_h == float("inf"):
            log.info("Backfill: %s (no running jobs, top cannot start)", job.job_id)
            return job

        # est=0 (unset) → allow unconditionally
        if job.estimated_hours <= 0:
            log.info(
                "Backfill: %s (est not set, backfill allowed unconditionally)", job.job_id
            )
            return job

        # top job will get GPUs soon + top is higher priority than me → keep the GPU idle
        if top_gpu_avail_h < job.estimated_hours and _effective_priority(
            top
        ) < _effective_priority(job):
            log.info(
                "Skip backfill %s: top job %s GPU available in %.1fh (< est %.1fh), higher priority",
                job.job_id,
                top.job_id,
                top_gpu_avail_h,
                job.estimated_hours,
            )
            continue

        # backfill condition: this job finishes before the top job gets its GPUs
        if job.estimated_hours <= top_gpu_avail_h:
            log.info(
                "Backfill: %s (est=%.1fh) fits before top GPU available (%.1fh)",
                job.job_id,
                job.estimated_hours,
                top_gpu_avail_h,
            )
            return job

    return None  # nothing can start
