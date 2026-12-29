"""GPU availability from nvidia-smi."""

from __future__ import annotations

import subprocess
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from trainq.config import GPU_VRAM_FREE_THRESHOLD_MB


@dataclass
class GpuInfo:
    index: int
    name: str
    total_mb: int
    used_mb: int
    free_mb: int
    process_count: int

    @property
    def is_idle(self) -> bool:
        return self.process_count == 0 and self.free_mb >= GPU_VRAM_FREE_THRESHOLD_MB


# ── VRAM reservation ─────────────────────────────────────────────
# Why: after Popen there's a lag (tens of seconds to minutes of model loading)
# before the process actually claims CUDA memory. Meanwhile another job can land
# on the same GPU and double-count free_mb → OOM once training really starts.
# Fix: on launch, record the job's expected VRAM as a reservation, and
# find_available_gpus subtracts it from free_mb.

# job_id → list[(gpu_idx, reserved_mb, reserved_at_ts)]
_reservations: dict[str, list[tuple[int, int, float]]] = {}

# The primary release trigger is measured VRAM (maybe_release_reservation).
# The TTL is only a fallback for when a process dies and the reservation would
# otherwise never clear. 600s made even normal jobs look like they over-occupied
# the GPU for 10 minutes, delaying a second job on the same GPU.
_RESERVATION_TTL_SEC = 300.0

# If measured VRAM exceeds this fraction of the estimate, treat the process as
# having claimed memory and release the reservation. Not 1.0 because the estimate
# is a peak figure, so falling short early in training is normal.
RESERVATION_RELEASE_RATIO = 0.5


def reserve_vram(job_id: str, gpu_indices: list[int], mb: int) -> None:
    """Reserve VRAM on the given GPUs right after a job starts; later subtracted in find_available_gpus."""
    now = time.time()
    _reservations[job_id] = [(g, mb, now) for g in gpu_indices]


def release_reservation(job_id: str) -> None:
    """Release the reservation when a job ends (completed/failed/retry)."""
    _reservations.pop(job_id, None)


def _expire_old_reservations() -> None:
    now = time.time()
    expired = [
        jid for jid, entries in _reservations.items()
        if entries and now - entries[0][2] > _RESERVATION_TTL_SEC
    ]
    for jid in expired:
        _reservations.pop(jid, None)


def _descendant_pids(pid: int) -> set[int]:
    """pid and all of its descendant PIDs. trainq launches via `bash -c ...`/torchrun,
    so the CUDA context is held by a child process, not job.pid itself."""
    seen = {pid}
    frontier = [pid]
    while frontier:
        cur = frontier.pop()
        try:
            out = subprocess.run(
                ["ps", "-o", "pid=", "--ppid", str(cur)],
                capture_output=True, text=True, timeout=5,
            ).stdout
        except Exception:  # noqa: BLE001
            continue
        for tok in out.split():
            child = int(tok)
            if child not in seen:
                seen.add(child)
                frontier.append(child)
    return seen


def pid_vram_mb(pid: int) -> int:
    """Total VRAM (MB) that pid (+ descendants) actually holds across all GPUs. 0 if none."""
    pids = _descendant_pids(pid)
    try:
        result = subprocess.run(
            ["nvidia-smi", "-q", "-x"], capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            return 0
        root = ET.fromstring(result.stdout)
    except Exception:  # noqa: BLE001 — on query failure, keeping the reservation is safer
        return 0

    total = 0
    for gpu_elem in root.findall("gpu"):
        procs = gpu_elem.find("processes")
        if procs is None:
            continue
        for p in procs.findall("process_info"):
            pid_elem = p.find("pid")
            mem_elem = p.find("used_memory")
            if pid_elem is None or mem_elem is None:
                continue
            if int(pid_elem.text) in pids:
                total += _parse_mib(mem_elem.text)
    return total


def maybe_release_reservation(job_id: str, pid: int | None, estimated_vram_mb: int) -> bool:
    """Release the reservation early once the process has actually claimed VRAM.

    Releasing on TTL (a fixed time) alone means fast jobs block the GPU longer
    than needed, while slow large jobs get their reservation released before
    they've claimed memory (OOM risk). Keying off measured VRAM fixes both.
    """
    if job_id not in _reservations or pid is None or estimated_vram_mb <= 0:
        return False
    if pid_vram_mb(pid) >= estimated_vram_mb * RESERVATION_RELEASE_RATIO:
        release_reservation(job_id)
        return True
    return False


def _reserved_mb_for(gpu_idx: int) -> int:
    _expire_old_reservations()
    total = 0
    for entries in _reservations.values():
        for g, mb, _ in entries:
            if g == gpu_idx:
                total += mb
    return total


def query_gpus() -> list[GpuInfo]:
    """Parse nvidia-smi XML output and return the list of GPUs."""
    result = subprocess.run(
        ["nvidia-smi", "-q", "-x"],
        capture_output=True, text=True, timeout=10,
    )
    if result.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {result.stderr}")

    root = ET.fromstring(result.stdout)
    gpus: list[GpuInfo] = []

    for i, gpu_elem in enumerate(root.findall("gpu")):
        mem = gpu_elem.find("fb_memory_usage")
        total = _parse_mib(mem.find("total").text)
        used = _parse_mib(mem.find("used").text)
        free = _parse_mib(mem.find("free").text)

        procs = gpu_elem.find("processes")
        proc_count = len(procs.findall("process_info")) if procs is not None else 0

        gpus.append(GpuInfo(
            index=i,
            name=gpu_elem.find("product_name").text.strip(),
            total_mb=total,
            used_mb=used,
            free_mb=free,
            process_count=proc_count,
        ))

    return gpus


VRAM_MARGIN_MB = 3000  # 3GB safety margin for mid-training VRAM spikes (validation steps, etc.); 2GB previously caused OOM.


def find_available_gpus(
    count: int,
    preferred_ids: list[int] | None = None,
    estimated_vram_mb: int = 0,
    excluded_ids: set[int] | None = None,
) -> list[int] | None:
    """Find available GPUs and return their IDs, or None if not possible.

    estimated_vram_mb > 0: pick GPUs with free VRAM >= estimated + margin (sharing allowed)
    estimated_vram_mb == 0: idle-only mode (is_idle, exclusive GPU)
    excluded_ids: GPUs to leave out (unavailable because of an exclusive job)
    """
    gpus = [g for g in query_gpus() if g.index not in (excluded_ids or ())]

    if estimated_vram_mb > 0:
        # Adaptive margin: adjusts to GPU total (handles small GPUs like a 22GB card).
        # Large GPUs (80GB+) are fine with a 3GB margin. On a small GPU, if the
        # estimate is close to total, a fixed 3GB margin makes it permanently
        # unschedulable → shrink down to 1GB.
        gpu_total_max = max((g.total_mb for g in gpus), default=0)
        adaptive_margin = VRAM_MARGIN_MB
        if estimated_vram_mb + VRAM_MARGIN_MB > gpu_total_max and gpu_total_max > 0:
            adaptive_margin = max(1000, gpu_total_max - estimated_vram_mb - 100)
        required = estimated_vram_mb + adaptive_margin
        # Subtract already-reserved VRAM (another job's, just after Popen, not yet claimed by the OS) from free_mb
        effective = [(g, g.free_mb - _reserved_mb_for(g.index)) for g in gpus]
        candidates = [(g, eff) for g, eff in effective if eff >= required]
        # Sort by most effective free VRAM first
        candidates.sort(key=lambda x: x[1], reverse=True)

        if preferred_ids is not None:
            candidates = [(g, eff) for g, eff in candidates if g.index in preferred_ids]

        if len(candidates) >= count:
            return [g.index for g, _ in candidates[:count]]
        return None

    # estimated_vram_mb == 0: idle mode (exclusive GPU)
    if preferred_ids is not None:
        candidates = [g for g in gpus if g.index in preferred_ids and g.is_idle]
        if len(candidates) >= count:
            return [g.index for g in candidates[:count]]
        return None

    idle = [g for g in gpus if g.is_idle]
    if len(idle) >= count:
        return [g.index for g in idle[:count]]
    return None


def _parse_mib(text: str) -> int:
    """'12345 MiB' → 12345"""
    return int(text.strip().split()[0])
