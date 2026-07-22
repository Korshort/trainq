"""Checkpoint watcher CLI entry point.

    python -m trainq.checkpoint_watcher --ckpt-dir DIR [--on-checkpoint CMD] [--hf-repo-id REPO]

The implementation lives in the trainq.watcher package.
"""

from trainq.watcher import (
    WatchConfig,
    checkpoint_name,
    extract_step,
    find_checkpoints,
    load_state,
    save_state,
    upload_checkpoint,
    watch,
)
from trainq.watcher.daemon import main

__all__ = [
    "WatchConfig",
    "watch",
    "find_checkpoints",
    "checkpoint_name",
    "extract_step",
    "load_state",
    "save_state",
    "upload_checkpoint",
    "main",
]


if __name__ == "__main__":
    main()
