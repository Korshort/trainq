"""Detect new checkpoints and track processed state (framework-agnostic)."""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Optional

# Default glob pattern. When unset, detects checkpoint-* directories directly
# under ckpt_dir (HF Trainer convention). For other layouts (e.g. fairseq2),
# pass --checkpoint-glob (e.g. "ws_*/checkpoints/step_*", "epoch_*", "*.pt").
DEFAULT_GLOB = "checkpoint-*"

_STATE_FILE = "trainq_watcher_state.json"


def find_checkpoints(ckpt_dir: str, pattern: Optional[str] = None) -> list[str]:
    """List checkpoint paths under ckpt_dir matching pattern (sorted by name).

    Recursive glob if pattern contains '**'. Both files and directories match.
    """
    pat = pattern or DEFAULT_GLOB
    full = os.path.join(ckpt_dir, pat)
    matches = glob.glob(full, recursive="**" in pat)
    return sorted(matches, key=checkpoint_name)


def checkpoint_name(path: str) -> str:
    """Extract the identifying name (basename) from a checkpoint path."""
    return os.path.basename(path.rstrip("/"))


def extract_step(name: str) -> Optional[int]:
    """Extract the trailing integer as the step number (checkpoint-500, step_500, epoch10, etc.). None if absent."""
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else None


def recent_mtime(path: str) -> float:
    """Most recent modification time (epoch) of path (file or directory tree). 0 if unavailable.

    A directory-style checkpoint matches right after mkdir, so this is used by a
    debounce (the daemon's stabilize check) to tell whether writing has finished."""
    try:
        if os.path.isfile(path):
            return os.path.getmtime(path)
        newest = os.path.getmtime(path)
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    newest = max(newest, os.path.getmtime(os.path.join(root, name)))
                except OSError:
                    continue
        return newest
    except OSError:
        return 0.0


def load_state(ckpt_dir: str) -> dict:
    """Load processed state ({"processed": [name, ...]})."""
    path = os.path.join(ckpt_dir, _STATE_FILE)
    if os.path.exists(path):
        try:
            with open(path) as f:
                d = json.load(f)
            d.setdefault("processed", [])
            return d
        except Exception:
            pass
    return {"processed": []}


def save_state(ckpt_dir: str, state: dict) -> None:
    """Save processed state."""
    path = os.path.join(ckpt_dir, _STATE_FILE)
    try:
        with open(path, "w") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
    except Exception:
        pass
