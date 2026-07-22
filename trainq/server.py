"""Job queue server daemon.

Usage:
    python -m trainq.server

Jobs run via Popen and operate independently of the daemon. On restart, the
daemon re-tracks running jobs by PID and updates their status.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import time
from datetime import datetime, timezone

import redis

from trainq.config import (
    REDIS_HOST,
    REDIS_PORT,
    REDIS_DB,
    REDIS_PASSWORD,
    RUNNING_KEY,
    POLL_INTERVAL_SEC,
)
from trainq.executor import (
    check_running_jobs,
    on_failure,
    on_success,
    start_job,
)
from trainq.scheduler import pick_next_job
from trainq.schema import JobStatus

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("trainq")

_shutdown = False

# processes this daemon launched directly via Popen
_active_procs: dict[str, subprocess.Popen] = {}  # job_id → Popen


def _handle_signal(signum, _frame):
    global _shutdown
    log.info("Received signal %s, shutting down after current cycle...", signum)
    _shutdown = True


def _redis_client() -> redis.Redis:
    return redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        db=REDIS_DB,
        password=REDIS_PASSWORD,
        decode_responses=True,
    )


def _is_pid_alive(pid: int) -> bool:
    """Check whether a PID is still alive."""
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


# ── Re-track running jobs on startup ────────────────────────────


def _recover_running_jobs(r: redis.Redis) -> None:
    """On daemon restart, check the PIDs of running jobs and update their status."""
    from trainq.executor import _load_job, _resolve_dead_job

    running_ids = r.smembers(RUNNING_KEY)
    if not running_ids:
        return

    for job_id in running_ids:
        job = _load_job(r, job_id)
        if job is None:
            r.srem(RUNNING_KEY, job_id)
            continue

        if job.status != JobStatus.RUNNING:
            r.srem(RUNNING_KEY, job_id)
            continue

        if job.pid is not None and _is_pid_alive(job.pid):
            log.info(
                "Job %s still running (PID %d), continuing to monitor.",
                job.job_id,
                job.pid,
            )
        else:
            # process is dead → judge the result from the log
            log.warning("Job %s (PID %s) not alive, checking log...", job.job_id, job.pid)
            _resolve_dead_job(r, job)


# ── Main loop ─────────────────────────────────────────────


def main() -> None:
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    r = _redis_client()
    r.ping()
    log.info("trainq queue server started (poll=%ds)", POLL_INTERVAL_SEC)

    # re-track running jobs on restart
    _recover_running_jobs(r)

    while not _shutdown:
        try:
            # 1) check status of running jobs
            check_running_jobs(r, _active_procs)

            # 2) start a new job (from the pending queue)
            job = pick_next_job(r)
            if job is not None:
                start_job(r, job, _active_procs)

            time.sleep(POLL_INTERVAL_SEC)
        except redis.ConnectionError:
            log.warning("Redis connection lost, retrying in %ds...", POLL_INTERVAL_SEC)
            time.sleep(POLL_INTERVAL_SEC)
        except Exception:
            log.exception("Unexpected error in main loop")
            time.sleep(POLL_INTERVAL_SEC)

    log.info("Server shut down. Active jobs continue independently.")


if __name__ == "__main__":
    main()
