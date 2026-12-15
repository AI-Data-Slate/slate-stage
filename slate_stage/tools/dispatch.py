"""Shared media-run pool plumbing (stdlib only; control host never renders).

``slice_render`` and ``stage_build`` both split a scene into shots, balance the shots over a host
pool with longest-processing-time-first (LPT) and run each host's queue strictly in order through
``media-run run --target <host>``. The pieces that are identical live here:

- ``Job``: one shot to render (a TypedDict, so callers keep their own richer dataclass).
- ``lpt_assign``: weight-aware balancing; all jobs of one shot land on the same host.
- ``media_argv``: the exact ``media-run run --target <host> --dir <repo> ... -- <cmd>`` argv.
- ``dispatch_host``: run one host's queue; a non-zero exit is returned, never raised.
- ``start_of``: the ``--start`` argument, ``repr(t_start)`` verbatim (bit-exact float round-trip).
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypedDict, TypeVar

MEDIA_RUN = Path(os.environ.get("SLATE_LAB_ROOT") or Path.home() / "lab") / "bin" / "media-run"
FREE_GPU_HOSTS = frozenset({"gaming"})


class Job(TypedDict):
    shot: int  # 1-based shot index; jobs sharing it are never split across hosts
    frames: int
    t_start: float
    rel_dir: str  # repo-relative output directory pulled back from the host


def start_of(job: Mapping[str, Any]) -> str:
    """``--start`` value for ``job``: ``repr`` of the float, so the host re-reads it bit-for-bit."""
    return repr(job["t_start"])


def lpt_assign(
    jobs: Sequence[Job], hosts: Sequence[str], sec_per_frame: Mapping[str, float]
) -> dict[str, list[Job]]:
    """Longest shot first; each shot (all its jobs) to the host with the earliest projected finish.

    Ties on the projected finish go to the host listed first. Within a host the jobs keep their
    assignment order (longest first, then shot index), which is also the execution order.
    """
    host_list = list(hosts)
    queues: dict[str, list[Job]] = {h: [] for h in host_list}
    done = dict.fromkeys(host_list, 0)
    by_shot: dict[int, list[Job]] = {}
    for job in jobs:
        by_shot.setdefault(job["shot"], []).append(job)
    order = sorted(by_shot, key=lambda s: (-sum(j["frames"] for j in by_shot[s]), s))
    for shot in order:
        group = by_shot[shot]
        frames = sum(j["frames"] for j in group)
        host = min(
            host_list,
            key=lambda h: ((done[h] + frames) * sec_per_frame[h], host_list.index(h)),
        )
        queues[host].extend(group)
        done[host] += frames
    return queues


def media_argv(
    host: str,
    repo: Path,
    *flags: str,
    cmd: Sequence[str],
    media_run: Path | str | None = None,
) -> list[str]:
    """``media-run run --target <host> --dir <repo> <flags> -- <cmd>``."""
    return [
        str(media_run or MEDIA_RUN), "run", "--target", host, "--dir", str(repo),
        *flags, "--", *cmd,
    ]  # fmt: skip


def render_flags(
    host: str,
    job: Job,
    *,
    env: Sequence[str] = (),
    sync: Sequence[str] = (),
) -> list[str]:
    """Flags for one job: ``--free-gpu`` on gaming, env, syncs, ``--pull`` + ``--force-pull``."""
    flags: list[str] = ["--free-gpu"] if host in FREE_GPU_HOSTS else []
    for item in env:
        flags += ["--env", item]
    for rel in sync:
        flags += ["--sync", rel]
    flags += ["--pull", job["rel_dir"], "--force-pull"]
    return flags


J = TypeVar("J")


def dispatch_host(
    runner: Callable[..., Any],
    host: str,
    queue: Sequence[J],
    argv_for: Callable[[str, J], Sequence[str]],
) -> tuple[int, J | None, float]:
    """Run ``queue`` on ``host`` strictly in order.

    Returns ``(rc, failed_job, wall_s)``. The first non-zero exit stops the queue and is returned,
    not raised; ``(0, None, wall_s)`` when every job succeeded. Exceptions from the runner itself
    propagate (a dying runner is a harness fault, not a render failure).
    """
    t0 = time.monotonic()
    for job in queue:
        res = runner([str(a) for a in argv_for(host, job)])
        if res.returncode != 0:
            return res.returncode, job, time.monotonic() - t0
    return 0, None, time.monotonic() - t0
