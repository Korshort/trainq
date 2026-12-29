"""Checkpoint watcher — run a user hook and/or (optionally) upload to HF on each new checkpoint.

Framework-agnostic. Whenever a new checkpoint matching --checkpoint-glob appears
under ckpt_dir:
  1. if --hf-repo-id is set, upload the checkpoint to the HF Hub
  2. if --on-checkpoint is set, run a shell command ({checkpoint} {name} {step} {ckpt_dir} substituted)

When the --training-pid process exits, the watcher does a final sweep and stops.
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import time
from dataclasses import dataclass
from typing import Optional

from trainq.watcher.checkpoint_tracker import (
    DEFAULT_GLOB,
    checkpoint_name,
    extract_step,
    find_checkpoints,
    load_state,
    recent_mtime,
    save_state,
)
from trainq.watcher.hf_uploader import upload_checkpoint

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [WATCHER] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("checkpoint_watcher")

POLL_INTERVAL = 30  # seconds


@dataclass
class WatchConfig:
    ckpt_dir: str
    checkpoint_glob: str = DEFAULT_GLOB
    on_checkpoint: Optional[str] = None          # shell command run per new checkpoint
    hf_repo_id: Optional[str] = None             # if set, upload each new checkpoint to the HF Hub
    hf_path_template: str = "checkpoints/{name}"  # upload path template within the repo
    watch_gpu: Optional[int] = None              # dedicated GPU for the on_checkpoint command
    poll_interval: int = POLL_INTERVAL
    stabilize_sec: int = 10                      # process only after this many seconds since the last change
                                                 # (avoids grabbing a checkpoint still being written). 0 = disabled


def _substitute(template: str, *, checkpoint: str, name: str, step, ckpt_dir: str) -> str:
    """Substitute placeholders in a hook command / path template. Uses explicit
    replace instead of str.format because shell commands may contain braces."""
    step_str = "" if step is None else str(step)
    return (
        template
        .replace("{checkpoint}", checkpoint)
        .replace("{name}", name)
        .replace("{step}", step_str)
        .replace("{ckpt_dir}", ckpt_dir)
    )


def _process_checkpoint(cfg: WatchConfig, path: str) -> None:
    name = checkpoint_name(path)
    step = extract_step(name)
    log.info("New checkpoint: %s (step=%s)", name, step)

    # 1) HF upload (optional)
    if cfg.hf_repo_id:
        path_in_repo = _substitute(
            cfg.hf_path_template, checkpoint=path, name=name, step=step, ckpt_dir=cfg.ckpt_dir
        )
        upload_checkpoint(path, cfg.hf_repo_id, path_in_repo)

    # 2) user hook command (optional)
    if cfg.on_checkpoint:
        cmd = _substitute(
            cfg.on_checkpoint, checkpoint=path, name=name, step=step, ckpt_dir=cfg.ckpt_dir
        )
        env = os.environ.copy()
        if cfg.watch_gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(cfg.watch_gpu)
        log.info("Running on_checkpoint hook: %s", cmd)
        try:
            result = subprocess.run(["bash", "-c", cmd], env=env, timeout=3600)
            if result.returncode != 0:
                log.warning("on_checkpoint hook exit %d for %s", result.returncode, name)
        except Exception as e:  # noqa: BLE001
            log.warning("on_checkpoint hook error for %s: %s", name, e)


def watch(cfg: WatchConfig, training_pid: Optional[int] = None) -> None:
    """Main watch loop."""
    log.info(
        "Watching %s (glob=%s, hf=%s, hook=%s)",
        cfg.ckpt_dir, cfg.checkpoint_glob, cfg.hf_repo_id, bool(cfg.on_checkpoint),
    )

    state = load_state(cfg.ckpt_dir)
    processed: set[str] = set(state.get("processed", []))

    def sweep(force: bool = False) -> None:
        """Process new checkpoints. force=True skips the stabilize check (for the final sweep)."""
        for path in find_checkpoints(cfg.ckpt_dir, cfg.checkpoint_glob):
            name = checkpoint_name(path)
            if name in processed:
                continue
            # avoid a checkpoint still being written: only process once stabilize_sec has
            # passed since the last change. If not, skip this round and retry next poll.
            if not force and cfg.stabilize_sec > 0:
                mt = recent_mtime(path)
                if mt and (time.time() - mt) < cfg.stabilize_sec:
                    log.info("Checkpoint %s changed recently, defer to next poll", name)
                    continue
            _process_checkpoint(cfg, path)
            processed.add(name)
            state["processed"] = sorted(processed)
            save_state(cfg.ckpt_dir, state)

    while True:
        sweep()

        # check whether the tracked process ended → final sweep then stop
        if training_pid is not None:
            try:
                os.kill(training_pid, 0)
            except PermissionError:
                pass  # alive, owned by another user (the job's sudo process)
            except OSError:
                log.info("Tracked process (PID %d) ended. Final sweep.", training_pid)
                time.sleep(max(5, cfg.stabilize_sec))
                sweep(force=True)
                log.info("Watcher done. Processed %d checkpoint(s).", len(processed))
                return

        time.sleep(cfg.poll_interval)


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="trainq checkpoint watcher")
    parser.add_argument("--ckpt-dir", required=True, help="checkpoint / output root")
    parser.add_argument("--checkpoint-glob", default=DEFAULT_GLOB,
                        help=f"glob for new checkpoints (relative to ckpt_dir, default: {DEFAULT_GLOB!r})")
    parser.add_argument("--on-checkpoint", default=None,
                        help="shell command run per new checkpoint ({checkpoint} {name} {step} {ckpt_dir} substituted)")
    parser.add_argument("--hf-repo-id", default=None,
                        help="if set, upload each new checkpoint to this HF Hub repo")
    parser.add_argument("--hf-path-template", default="checkpoints/{name}",
                        help="upload path template within the repo ({name} {step} substituted)")
    parser.add_argument("--watch-gpu", type=int, default=None,
                        help="dedicated GPU for the on_checkpoint command (CUDA_VISIBLE_DEVICES)")
    parser.add_argument("--poll-interval", type=int, default=POLL_INTERVAL)
    parser.add_argument("--stabilize-sec", type=int, default=10,
                        help="process only after this many seconds since the last change (avoids partial writes). 0 = disabled")
    parser.add_argument("--training-pid", type=int, default=None,
                        help="the watcher exits when this PID ends")
    args = parser.parse_args()

    cfg = WatchConfig(
        ckpt_dir=args.ckpt_dir,
        checkpoint_glob=args.checkpoint_glob,
        on_checkpoint=args.on_checkpoint,
        hf_repo_id=args.hf_repo_id,
        hf_path_template=args.hf_path_template,
        watch_gpu=args.watch_gpu,
        poll_interval=args.poll_interval,
        stabilize_sec=args.stabilize_sec,
    )
    watch(cfg, training_pid=args.training_pid)


if __name__ == "__main__":
    main()
