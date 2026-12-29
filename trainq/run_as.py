"""Build the argv that runs a job's shell script as the submitting user."""

from __future__ import annotations

import getpass
import os


def shell_argv(
    user: str,
    script: str,
    env: dict[str, str],
    timeout_sec: int | None = None,
    inherit_env: bool = False,
) -> list[str]:
    """argv running `script` in bash as `user`. Empty `user` = the daemon user.

    If the user differs from the daemon user, drop with sudo -u (standard
    scheduler pattern). sudo resets env, so `env` is injected via the env command.
    Without sudo, the caller's subprocess env applies.
    inherit_env=True also passes the daemon's environment, with HOME set to the user's.
    """
    if not user or user == getpass.getuser():
        return ["bash", "-c", script]
    argv = ["sudo", "-n", "-u", user]
    if inherit_env:
        argv += ["-E", "-H"]
        # sudo replaces or drops these even with -E
        kept = ("PATH", "PYTHONPATH", "LD_LIBRARY_PATH")
        env = {**{k: os.environ[k] for k in kept if k in os.environ}, **env}
    argv += ["env", *(f"{k}={v}" for k, v in env.items())]
    if timeout_sec is not None:
        # Killing sudo leaves the script running, so the limit must apply below sudo.
        argv += ["timeout", "-k", "10", str(timeout_sec)]
    return [*argv, "bash", "-c", script]
