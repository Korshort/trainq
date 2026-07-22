"""HuggingFace Hub upload (framework-agnostic, optional feature).

Uploads a checkpoint file or directory as-is to a given HF Hub repo.
No-op (with a warning) if huggingface_hub isn't installed.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

log = logging.getLogger("checkpoint_watcher")

_UPLOAD_MAX_RETRIES = 3       # retries on upload failure
_UPLOAD_BACKOFF_BASE = 1.0    # exponential backoff base (1s → 2s → 4s)


def resolve_hf_token() -> Optional[str]:
    """Resolve HF_TOKEN in order: env > cwd/.env > ~/.env > HF cache."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    for p in [
        os.path.join(os.getcwd(), ".env"),
        os.path.expanduser("~/.env"),
    ]:
        if os.path.exists(p):
            try:
                for line in open(p).read().splitlines():
                    line = line.strip()
                    if line.startswith("HF_TOKEN="):
                        tok = line.split("=", 1)[1].strip().strip('"').strip("'")
                        if tok:
                            return tok
            except Exception:
                continue
    p = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.exists(p):
        try:
            tok = open(p).read().strip()
            if tok:
                return tok
        except Exception:
            pass
    return None


def _retry(fn, what: str) -> bool:
    """Run fn with retries + exponential backoff. True on success, False on final failure."""
    for attempt in range(_UPLOAD_MAX_RETRIES):
        try:
            fn()
            return True
        except Exception as e:  # noqa: BLE001
            wait = _UPLOAD_BACKOFF_BASE * (2 ** attempt)
            log.warning(
                "HF %s retry %d/%d failed (%s) — wait %.1fs",
                what, attempt + 1, _UPLOAD_MAX_RETRIES, e, wait,
            )
            if attempt < _UPLOAD_MAX_RETRIES - 1:
                time.sleep(wait)
    return False


def upload_checkpoint(
    src_path: str,
    repo_id: str,
    path_in_repo: str,
    *,
    token: Optional[str] = None,
    repo_type: str = "model",
    private: bool = True,
) -> bool:
    """Upload a checkpoint (file or directory) to an HF Hub repo.

    upload_file for a file, upload_folder for a directory. Creates the repo
    (private) if it doesn't exist. Swallows exceptions and returns False so a
    failure never blocks training.
    """
    try:
        from huggingface_hub import HfApi, create_repo
    except Exception as e:  # noqa: BLE001
        log.warning("huggingface_hub import failed (%s) — skipping HF upload. `pip install huggingface_hub`", e)
        return False

    token = token or resolve_hf_token()
    if not token:
        log.warning("HF_TOKEN missing — skipping HF upload")
        return False

    if not os.path.exists(src_path):
        log.warning("upload source not found: %s", src_path)
        return False

    api = HfApi(token=token)
    try:
        create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True, token=token)
    except Exception:
        pass

    is_dir = os.path.isdir(src_path)
    if is_dir:
        ok = _retry(
            lambda: api.upload_folder(
                folder_path=src_path,
                repo_id=repo_id,
                repo_type=repo_type,
                path_in_repo=path_in_repo,
                token=token,
                commit_message=f"auto: {path_in_repo}",
            ),
            what="upload_folder",
        )
    else:
        ok = _retry(
            lambda: api.upload_file(
                path_or_fileobj=src_path,
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type=repo_type,
                token=token,
                commit_message=f"auto: {path_in_repo}",
            ),
            what="upload_file",
        )

    if ok:
        log.info("HF upload done: %s → %s/%s", os.path.basename(src_path), repo_id, path_in_repo)
    else:
        log.warning("HF upload failed after %d retries — continuing", _UPLOAD_MAX_RETRIES)
    return ok
