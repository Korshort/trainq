"""Job execution and process management."""

from __future__ import annotations

import getpass
import logging
import os
import shlex
import subprocess
from datetime import datetime, timezone

import redis

from trainq.config import RUNNING_KEY, JOB_DETAIL_KEY
from trainq.gpu_monitor import (
    VRAM_MARGIN_MB,
    maybe_release_reservation,
    release_reservation,
    reserve_vram,
)
from trainq.schema import Job, JobStatus

log = logging.getLogger("trainq")


def _load_job(r: redis.Redis, job_id: str) -> Job | None:
    """Load a job object from Redis."""
    raw = r.get(f"{JOB_DETAIL_KEY}:{job_id}")
    if raw is None:
        return None
    return Job.from_json(raw)


def _save_job(r: redis.Redis, job: Job) -> None:
    """Save a job object to Redis."""
    r.set(f"{JOB_DETAIL_KEY}:{job.job_id}", job.to_json())


def exit_code_path(job: Job) -> str:
    """Path of the file that records the job's exit code.

    Keyed off log_path rather than ckpt_dir because ckpt_dir may be shared by
    several jobs (same --ckpt-dir for sharded parallel runs), whereas log_path
    is always unique per job.
    """
    return job.log_path + ".exit"


def read_exit_code(job: Job) -> int | None:
    """The recorded exit code, or None if the file is missing or malformed."""
    path = exit_code_path(job)
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def _is_pid_alive(pid: int) -> bool:
    """Check whether a PID is still alive."""
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


def _resolve_hf_token() -> str | None:
    """Resolve HF_TOKEN (env > cwd/.env > ~/.env > HF cache)."""
    from trainq.watcher.hf_uploader import resolve_hf_token

    return resolve_hf_token()


def _run_on_complete(job: Job, status: str) -> None:
    """Run the user-specified completion command after a job ends (optional).

    Substitutes {ckpt_dir} {log_path} and injects env TRAINQ_JOB_STATUS=completed|failed.
    """
    if not job.on_complete:
        return
    cmd = (
        job.on_complete
        .replace("{ckpt_dir}", job.ckpt_dir)
        .replace("{log_path}", job.log_path)
    )
    env = os.environ.copy()
    env["TRAINQ_JOB_STATUS"] = status
    log.info("Running on_complete hook (%s): %s", status, cmd)
    try:
        result = subprocess.run(
            ["bash", "-c", cmd], env=env, capture_output=True, text=True, timeout=600,
        )
        if result.returncode == 0:
            log.info("on_complete hook done.")
        else:
            log.warning("on_complete hook exit %d: %s", result.returncode, result.stderr.strip()[:200])
    except Exception as e:
        log.warning("on_complete hook error: %s", e)


def start_job(
    r: redis.Redis, job: Job, active_procs: dict[str, subprocess.Popen]
) -> None:
    """Allocate GPUs → start the job process via Popen (non-blocking)."""
    from trainq.gpu_monitor import find_available_gpus
    from trainq.config import QUEUE_KEY

    gpus = find_available_gpus(job.gpu_count, job.gpu_ids, job.estimated_vram_mb)
    if gpus is None:
        return  # not enough GPUs, retry next cycle

    # remove from queue + mark running
    r.zrem(QUEUE_KEY, job.job_id)
    r.sadd(RUNNING_KEY, job.job_id)

    gpu_str = ",".join(str(g) for g in gpus)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_str

    # redirect stdout/stderr to job.log_path
    log_dir = os.path.dirname(job.log_path)
    try:
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        log_file = open(job.log_path, "a")
    except OSError as e:
        # daemon user can't write log_path (e.g. a submitter-only directory).
        # Fail just this job and return → prevents one bad job from blocking the whole queue.
        log.error(f"Job {job.job_id} log_path not writable ({e}); FAILED. Use a shared path the submitting user can access.")
        job.status = JobStatus.FAILED
        job.error_msg = f"log_path not writable by daemon user ({getpass.getuser()}): {e}"
        r.srem(RUNNING_KEY, job.job_id)
        _save_job(r, job)
        return

    # Record the exit code in a file. If the daemon restarts, the Popen handle is
    # lost along with the exit code; guessing success/failure from log strings at
    # that point causes misjudgment (spurious retries).
    status_path = exit_code_path(job)
    try:
        os.remove(status_path)  # avoid misreading a previous run's code on retry
    except OSError:
        pass  # missing (FileNotFound) or cross-user (Permission) — ignore; the trap below overwrites it
    # Why an EXIT trap: appending a line after the command won't run if the command
    # ends with `exit`/`exec`. A trap fires in both cases.
    # (If killed by SIGKILL the trap doesn't run and no file exists → treated as
    # undetermined. This is intended.)
    wrapped = f"trap 'echo $? > {shlex.quote(status_path)}' EXIT\n{job.command}\n"

    # Run as the submitting user. If it differs from the daemon user, drop with
    # sudo -u (standard scheduler pattern). sudo resets env, so inject
    # CUDA_VISIBLE_DEVICES explicitly via the env command. If empty (or same as
    # the daemon user), run as the daemon user without sudo.
    run_as = job.user or getpass.getuser()
    if run_as != getpass.getuser():
        argv = ["sudo", "-n", "-u", run_as,
                "env", f"CUDA_VISIBLE_DEVICES={gpu_str}", "bash", "-c", wrapped]
    else:
        argv = ["bash", "-c", wrapped]

    proc = subprocess.Popen(
        argv,
        env=env,
        stdout=log_file,
        stderr=log_file,
        start_new_session=True,  # independent session from the daemon
    )

    job.status = JobStatus.RUNNING
    job.assigned_gpus = gpus
    job.pid = proc.pid
    job.started_at = datetime.now(timezone.utc).isoformat()
    _save_job(r, job)

    # There's a lag of minutes before CUDA memory is actually allocated. Reserve it.
    if job.estimated_vram_mb > 0:
        reserve_vram(job.job_id, gpus, job.estimated_vram_mb + VRAM_MARGIN_MB)

    active_procs[job.job_id] = proc
    log.info(
        "Started job %s on GPU [%s] (PID %d): %s",
        job.job_id,
        gpu_str,
        proc.pid,
        job.command,
    )

    # auto-start the checkpoint watcher (when an on_checkpoint hook or HF backup is set)
    if job.on_checkpoint or job.hf_repo_id:
        start_checkpoint_watcher(job)


# watcher processes this daemon launched
_active_watchers: dict[str, subprocess.Popen] = {}  # job_id → Popen


def start_checkpoint_watcher(job: Job) -> None:
    """Start the checkpoint watcher for a job in a separate process.

    Handles the on_checkpoint hook and (optional) HF backup. The watcher exits
    when training-pid dies.
    """
    watcher_cmd = [
        "python",
        "-m",
        "trainq.checkpoint_watcher",
        "--ckpt-dir",
        job.ckpt_dir,
        "--training-pid",
        str(job.pid),
    ]
    if job.checkpoint_glob:
        watcher_cmd.extend(["--checkpoint-glob", job.checkpoint_glob])
    if job.on_checkpoint:
        watcher_cmd.extend(["--on-checkpoint", job.on_checkpoint])
    if job.watch_gpu is not None:
        watcher_cmd.extend(["--watch-gpu", str(job.watch_gpu)])

    # HF auto-backup (repo id is provided by the submitter)
    if job.hf_repo_id:
        hf_token = _resolve_hf_token()
        if hf_token:
            watcher_cmd.extend(["--hf-repo-id", job.hf_repo_id])
            log.info("Watcher HF backup enabled: %s", job.hf_repo_id)
        else:
            log.warning("hf_repo_id set but HF_TOKEN missing — skipping HF backup")

    watcher_log = job.log_path.replace(".log", "_watcher.log").replace(".txt", "_watcher.txt")
    if watcher_log == job.log_path:
        watcher_log = job.log_path + ".watcher"
    watcher_lf = open(watcher_log, "a")

    watcher_proc = subprocess.Popen(
        watcher_cmd,
        stdout=watcher_lf,
        stderr=watcher_lf,
        start_new_session=True,
    )
    _active_watchers[job.job_id] = watcher_proc
    log.info(
        "Started checkpoint watcher for %s (PID %d, watch_gpu=%s)",
        job.job_id,
        watcher_proc.pid,
        job.watch_gpu,
    )


def on_success(r: redis.Redis, job: Job) -> None:
    """Handle job success."""
    job.status = JobStatus.COMPLETED
    job.finished_at = datetime.now(timezone.utc).isoformat()
    _save_job(r, job)
    r.srem(RUNNING_KEY, job.job_id)
    release_reservation(job.job_id)
    log.info("Job %s completed.", job.job_id)

    _run_on_complete(job, "completed")


def on_failure(r: redis.Redis, job: Job, error: str, cleanup: bool = True) -> None:
    """Handle job failure.

    cleanup=False: used when failure is not certain (undetermined). In that case
    the on_complete hook is NOT run — this prevents a cleanup hook from deleting
    outputs of a job that may have finished normally. When undetermined, leave it
    as-is for a human to check.
    """
    # Mark FAILED immediately without re-queuing (prevents a killed job from auto-restarting).
    r.srem(RUNNING_KEY, job.job_id)
    release_reservation(job.job_id)
    log.error("Job %s failed: %s", job.job_id, error)
    job.status = JobStatus.FAILED
    job.error_msg = error
    job.pid = None
    job.finished_at = datetime.now(timezone.utc).isoformat()
    _save_job(r, job)
    # Run the on_complete hook only when failure is certain (see the cleanup parameter)
    if cleanup:
        _run_on_complete(job, "failed")


def check_running_jobs(
    r: redis.Redis, active_procs: dict[str, subprocess.Popen]
) -> None:
    """Check whether running processes have finished."""
    finished = []

    # 1) processes this daemon launched directly
    for job_id, proc in list(active_procs.items()):
        retcode = proc.poll()
        if retcode is None:
            # still running — if it has actually claimed VRAM, release the
            # reservation early so the next job on the same GPU doesn't wait for the TTL.
            job = _load_job(r, job_id)
            if job is not None and maybe_release_reservation(
                job_id, job.pid, job.estimated_vram_mb
            ):
                log.info(
                    "Reservation released early: %s (VRAM confirmed, GPU %s)",
                    job_id, job.assigned_gpus,
                )
            continue
        finished.append(job_id)
        job = _load_job(r, job_id)
        if job is None:
            continue
        if retcode == 0:
            on_success(r, job)
        else:
            on_failure(r, job, f"exit code {retcode}")

    for job_id in finished:
        active_procs.pop(job_id, None)

    # 2) processes launched by a previous daemon (tracked by PID after restart)
    running_ids = r.smembers(RUNNING_KEY)
    for job_id in running_ids:
        if job_id in active_procs:
            continue  # already handled above
        job = _load_job(r, job_id)
        if job is None or job.status != JobStatus.RUNNING:
            r.srem(RUNNING_KEY, job_id)
            continue
        if job.pid is not None and not _is_pid_alive(job.pid):
            log.info("Job %s (PID %d) finished (from previous daemon).", job.job_id, job.pid)
            _resolve_dead_job(r, job)


def _resolve_dead_job(r: redis.Redis, job: Job) -> None:
    """Determine the result of a running job whose PID has died (e.g. Popen lost on daemon restart).

    Decision order:
      1) exit-code file → 0 is success, otherwise failure
      2) if missing, a "Best: <val> (step <N>)" pattern in the log → success (optional heuristic)
      3) if neither, undetermined → mark failed but **do NOT run the on_complete hook**

    (3) matters. Treating "undetermined" as failure and running a cleanup hook
    could delete the outputs of a job that finished normally. When undetermined,
    leave it for a human to check. The Best-pattern in (2) is only a rescue for a
    job whose exit-code file was lost, not grounds to declare failure when absent.
    """
    ec = read_exit_code(job)
    if ec is not None:
        if ec == 0:
            log.info("Job %s: exit code 0 → completed.", job.job_id)
            on_success(r, job)
        else:
            log.warning("Job %s: exit code %d → failed.", job.job_id, ec)
            on_failure(r, job, f"exit code {ec}")
        return

    if os.path.exists(job.log_path):
        import re

        pattern = re.compile(r"Best:\s*[\d.]+\s*\(step\s*(\d+)\)")
        best_step = None
        with open(job.log_path, "r") as f:
            for line in f:
                m = pattern.search(line)
                if m:
                    best_step = int(m.group(1))

        if best_step is not None:
            log.info(
                "Job %s: found Best step %d in log → marking completed.",
                job.job_id,
                best_step,
            )
            on_success(r, job)
            return

    # undetermined → mark failed but don't run the on_complete hook (leave for a human to check)
    log.warning(
        "Job %s: no exit code and no Best pattern → undetermined. "
        "Marking failed without running the on_complete hook.",
        job.job_id,
    )
    on_failure(r, job, "process died, exit code unknown (hook skipped)", cleanup=False)
