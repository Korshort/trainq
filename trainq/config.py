"""Queue system configuration constants."""

import os

# Redis
REDIS_HOST = os.getenv("TRAINQ_REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("TRAINQ_REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("TRAINQ_REDIS_DB", "0"))
REDIS_PASSWORD = os.getenv("TRAINQ_REDIS_PASSWORD", None)

# Redis key prefix
KEY_PREFIX = "trainq"
QUEUE_KEY = f"{KEY_PREFIX}:jobs"          # sorted set (priority)
JOB_DETAIL_KEY = f"{KEY_PREFIX}:job"      # hash per job  → {KEY_PREFIX}:job:{job_id}
RUNNING_KEY = f"{KEY_PREFIX}:running"     # set of running job_ids

# Server polling
POLL_INTERVAL_SEC = int(os.getenv("TRAINQ_POLL_SEC", "10"))

# GPU
GPU_VRAM_FREE_THRESHOLD_MB = int(os.getenv("TRAINQ_VRAM_THRESHOLD_MB", "1000"))
