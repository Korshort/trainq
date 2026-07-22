"""Estimate progress / remaining time by parsing training logs.

fairseq2 logs:
  - 'num_steps': N  (in the config dump)
  - Train Metrics (step M) ...

HF Trainer logs:
  - {'loss': ..., 'epoch': X.Y}
  - XX%|███| 100/500 [MM:SS<MM:SS, ...]
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class TrainingProgress:
    current_step: int
    total_steps: int
    progress: float  # 0.0 ~ 1.0

    def remaining_ratio(self) -> float:
        """Remaining fraction (0.0 = done, 1.0 = not started)."""
        return max(0.0, 1.0 - self.progress)

    def estimate_remaining_hours(self, elapsed_hours: float) -> float:
        """Estimate remaining time from elapsed time."""
        if self.progress <= 0:
            return float("inf")
        return elapsed_hours * self.remaining_ratio() / self.progress


# ── fairseq2 log parsing ───────────────────────────────────────

_RE_NUM_STEPS = re.compile(r"'num_steps':\s*(\d+)")
_RE_TRAIN_STEP = re.compile(r"Train Metrics \(step (\d+)\)")
_RE_END_TRAINING = re.compile(r"End of training reached at step (\d+)")


def _parse_fairseq2(log_path: str) -> Optional[TrainingProgress]:
    """Extract progress from a fairseq2 training log."""
    total_steps = 0
    last_step = 0

    with open(log_path, "r", errors="replace") as f:
        for line in f:
            m = _RE_NUM_STEPS.search(line)
            if m:
                total_steps = int(m.group(1))

            m = _RE_TRAIN_STEP.search(line)
            if m:
                last_step = max(last_step, int(m.group(1)))

            m = _RE_END_TRAINING.search(line)
            if m:
                last_step = int(m.group(1))

    if total_steps <= 0:
        return None

    progress = min(1.0, last_step / total_steps)
    return TrainingProgress(
        current_step=last_step,
        total_steps=total_steps,
        progress=progress,
    )


# ── HF Trainer log parsing ────────────────────────────────────

# {'loss': 1.234, 'learning_rate': 5e-05, 'epoch': 0.5}
_RE_HF_EPOCH = re.compile(r"'epoch':\s*([\d.]+)")
# {'eval_loss': ..., 'epoch': 2.0}  → used to estimate total_epochs
_RE_HF_TOTAL_EPOCHS = None  # epochs requires command parsing

# HF progress bar:  50%|████      | 100/200 [01:30<01:30, 1.11it/s]
_RE_HF_PROGRESS = re.compile(r"(\d+)%\|.*?\|\s*(\d+)/(\d+)")

# HF Trainer step log: Step: 100/500
_RE_HF_STEP = re.compile(r"(\d+)/(\d+)")


def _parse_hf_trainer(log_path: str) -> Optional[TrainingProgress]:
    """Extract progress from an HF Trainer training log."""
    last_step = 0
    total_steps = 0
    last_epoch = 0.0
    total_epochs = 0

    # extract --epochs N from the command
    with open(log_path, "r", errors="replace") as f:
        first_lines = []
        for i, line in enumerate(f):
            first_lines.append(line)
            if i > 20:
                break
        content_head = "".join(first_lines)
        m = re.search(r"--epochs?\s+(\d+)", content_head)
        if m:
            total_epochs = int(m.group(1))

    with open(log_path, "r", errors="replace") as f:
        for line in f:
            # progress-bar pattern
            m = _RE_HF_PROGRESS.search(line)
            if m:
                last_step = int(m.group(2))
                total_steps = int(m.group(3))

            # epoch pattern
            m = _RE_HF_EPOCH.search(line)
            if m:
                last_epoch = float(m.group(1))

    if total_steps > 0:
        progress = min(1.0, last_step / total_steps)
        return TrainingProgress(
            current_step=last_step,
            total_steps=total_steps,
            progress=progress,
        )

    if total_epochs > 0 and last_epoch > 0:
        progress = min(1.0, last_epoch / total_epochs)
        return TrainingProgress(
            current_step=int(last_epoch * 100),
            total_steps=total_epochs * 100,
            progress=progress,
        )

    return None


# ── Bracket-step format: line starting with [N] + --max-iters in the command ──

_RE_BRACKET_STEP = re.compile(r"^\[(\d+)\]")
_RE_CMD_TOTAL = re.compile(r"--(?:max[-_]iters|max[-_]steps|num[-_]steps|max[-_]iter|total[-_]steps)\s+(\d+)")


def _parse_bracket_step(log_path: str, command: Optional[str]) -> Optional[TrainingProgress]:
    """Custom logs whose lines start with [N] (custom iter logs). Total comes from --max-iters-style flags in the command."""
    if not command:
        return None
    m = _RE_CMD_TOTAL.search(command)
    if not m:
        return None
    total_steps = int(m.group(1))
    last_step = 0
    with open(log_path, "r", errors="replace") as f:
        for line in f:
            mm = _RE_BRACKET_STEP.match(line)
            if mm:
                last_step = max(last_step, int(mm.group(1)))
    if last_step <= 0 or total_steps <= 0:
        return None
    return TrainingProgress(last_step, total_steps, min(1.0, last_step / total_steps))


# ── Recommended convention: progress.json = {"step":N,"total":M} (format-agnostic, top priority) ──


def _parse_progress_json(ckpt_dir: Optional[str], command: Optional[str]) -> Optional[TrainingProgress]:
    """Recommended convention. If the training script periodically writes progress.json,
    ETA is real-time regardless of log format.
    Location: {--ckpt-dir}/progress.json first, else {--out-dir}/progress.json.
    Content: {"step": <current>, "total": <total>} (the current_step/total_steps keys are also accepted)."""
    import json as _json
    cands = []
    if ckpt_dir:
        cands.append(os.path.join(ckpt_dir, "progress.json"))
    if command:
        mo = _RE_CMD_OUTDIR.search(command)
        if mo:
            cands.append(os.path.join(mo.group(1), "progress.json"))
    for path in cands:
        if not os.path.exists(path):
            continue
        try:
            d = _json.load(open(path, "r", errors="replace"))
            step = int(d.get("step", d.get("current_step", 0)))
            total = int(d.get("total", d.get("total_steps", 0)))
            if step > 0 and total > 0:
                return TrainingProgress(step, total, min(1.0, step / total))
        except Exception:
            continue
    return None


# ── metrics.jsonl: the iter field in {--out-dir}/metrics.jsonl (independent of stdout buffering) ──

_RE_CMD_OUTDIR = re.compile(r"--out[-_]dir\s+(\S+)")


def _parse_metrics_jsonl(log_path: str, command: Optional[str]) -> Optional[TrainingProgress]:
    """Last iter in --out-dir/metrics.jsonl + --max-iters-style flag in the command.
    Real-time even when a running job's stdout is buffered and the .log is empty, since metrics.jsonl is flushed."""
    if not command:
        return None
    mo = _RE_CMD_OUTDIR.search(command)
    mt = _RE_CMD_TOTAL.search(command)
    if not mo or not mt:
        return None
    metrics_path = os.path.join(mo.group(1), "metrics.jsonl")
    if not os.path.exists(metrics_path):
        return None
    total_steps = int(mt.group(1))
    last_iter = 0
    import json as _json
    with open(metrics_path, "r", errors="replace") as f:
        for line in f:
            try:
                d = _json.loads(line)
                v = d.get("iter")
                if v is not None:
                    last_iter = max(last_iter, int(v))
            except Exception:
                continue
    if last_iter <= 0 or total_steps <= 0:
        return None
    return TrainingProgress(last_iter, total_steps, min(1.0, last_iter / total_steps))


# ── PaddleOCR: 'epoch: [6/30]' ──

_RE_PADDLE_EPOCH = re.compile(r"epoch:\s*\[(\d+)/(\d+)\]")


def _parse_paddle_epoch(log_path: str, command: Optional[str] = None) -> Optional[TrainingProgress]:
    """PaddleOCR 'epoch: [M/N]' → epoch-based progress (mid-value for the in-progress epoch)."""
    cur = tot = 0
    with open(log_path, "r", errors="replace") as f:
        for line in f:
            m = _RE_PADDLE_EPOCH.search(line)
            if m:
                cur, tot = int(m.group(1)), int(m.group(2))
    if tot <= 0 or cur <= 0:
        return None
    progress = min(1.0, max(0.0, cur - 0.5) / tot)
    return TrainingProgress(cur, tot, progress)


# ── Generic: 'step 100/500', 'iter 100/500', 'iteration 100 of 500' ──

_RE_GENERIC_STEP = re.compile(r"(?:step|iter|iteration)s?[:=\s]+(\d+)\s*(?:/|of)\s*(\d+)", re.IGNORECASE)


def _parse_generic_step(log_path: str, command: Optional[str] = None) -> Optional[TrainingProgress]:
    """Common 'step X/Y'-style logs."""
    last_step = total_steps = 0
    with open(log_path, "r", errors="replace") as f:
        for line in f:
            m = _RE_GENERIC_STEP.search(line)
            if m:
                last_step, total_steps = int(m.group(1)), int(m.group(2))
    if total_steps <= 0 or last_step <= 0:
        return None
    return TrainingProgress(last_step, total_steps, min(1.0, last_step / total_steps))


# ── Common interface ──────────────────────────────────────────

def parse_training_progress(
    log_path: str, command: Optional[str] = None, ckpt_dir: Optional[str] = None
) -> Optional[TrainingProgress]:
    """Extract training progress from logs/files. Priority:
    progress.json convention → fairseq2 → HF Trainer → PaddleOCR(epoch) →
    metrics.jsonl(iter) → bracket-step([N]) → generic(step X/Y).
    If all fail, returns None → the caller keeps its estimated_hours-based fallback.
    The recommended convention (progress.json) is first, specific formats next,
    generic last (to avoid false positives)."""
    parsers = (
        lambda: _parse_progress_json(ckpt_dir, command),
        lambda: _parse_fairseq2(log_path) if os.path.exists(log_path) else None,
        lambda: _parse_paddle_epoch(log_path) if os.path.exists(log_path) else None,
        lambda: _parse_hf_trainer(log_path) if os.path.exists(log_path) else None,
        lambda: _parse_metrics_jsonl(log_path, command),
        lambda: _parse_bracket_step(log_path, command) if os.path.exists(log_path) else None,
        lambda: _parse_generic_step(log_path) if os.path.exists(log_path) else None,
    )
    for parse in parsers:
        try:
            result = parse()
            if result is not None and result.total_steps > 0:
                return result
        except Exception:
            continue
    return None
