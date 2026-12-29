"""Job data model."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, fields, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Job:
    """Job specification."""

    # Required
    command: str                          # command to run (e.g. "python train.py ...")
    ckpt_dir: str                         # checkpoint / output root path
    log_path: str                         # log file path
    description: str = field(default="(no desc)")  # job description (shown in `trainq list`)

    # GPU resources
    gpu_count: int = 1                    # number of GPUs needed
    gpu_ids: Optional[list[int]] = None   # specific GPUs (None = auto-select)

    # Queue control
    priority: int = 5                     # 0 (highest) .. 9 (lowest); lower runs first
    max_retries: int = 1                  # retry count on failure
    estimated_hours: float = 1.0          # estimated runtime (hours); scheduling hint
    estimated_vram_mb: int = 0             # estimated VRAM (MB). 0 = threshold-based decision

    # Runtime owner: the submitting user. The executor runs the process as this
    # user (sudo -u). Empty = the daemon user.
    user: str = ""

    # Checkpoint hook (optional): fires automatically on each new checkpoint during training.
    checkpoint_glob: Optional[str] = None     # glob for new checkpoints under ckpt_dir
    on_checkpoint: Optional[str] = None       # shell command run per new checkpoint
                                              #   ({checkpoint} {name} {step} {ckpt_dir} substituted)
    hf_repo_id: Optional[str] = None          # if set, auto-upload each new checkpoint to this HF Hub repo
    watch_gpu: Optional[int] = None           # dedicated GPU for the on_checkpoint command (separate from job GPUs)

    # Completion hook (optional): shell command run after the job ends.
    #   ({ckpt_dir} {log_path} substituted, env TRAINQ_JOB_STATUS=completed|failed)
    on_complete: Optional[str] = None

    # Metadata (auto-generated)
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: JobStatus = JobStatus.PENDING
    retry_count: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    error_msg: Optional[str] = None
    assigned_gpus: Optional[list[int]] = None  # GPU ids actually assigned
    pid: Optional[int] = None                  # process PID (for re-tracking)

    # --- Serialization ---

    def to_json(self) -> str:
        d = asdict(self)
        d["status"] = self.status.value
        return json.dumps(d, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str | bytes) -> Job:
        d = json.loads(raw)
        d["status"] = JobStatus(d["status"])
        # Records in Redis may come from another trainq version; one unknown field
        # must not stop the daemon from reading the queue.
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})
