"""Host QA orchestrator: renders the QA scenes on a render host and gates the pulled frames.

    python -m slate_stage.tools.qa_suite --host <mbp|gaming|felix> --out <qa_report.json>
        [--work-dir out/qa_suite] [--cues PATH --performance PATH] [--device-json JSON]
        [--dry-run]

Live run, in order (every remote step goes through ``media-run``; ``gaming`` adds ``--free-gpu``
to each, and every pull target is deleted locally first and pulled with ``--force-pull``):

1. one ``--site-only`` preflight (``media-run run ... tools/render_scene.py <host> --site-only``);
2. ``optics_check``: ``media-run blender ... -P blender/optics_check.py``;
3. ``post_check`` + ``post_delta``: ``blender/post_check.py`` renders ``on.png``/``off.png``, then
   ``post_delta.compare`` runs in-process;
4. ``bare_plate_parity``: bare ``cog_wide`` frame vs the staged plate (``plate_parity.compare``);
   a missing plate FAILS (this gate is mandatory);
5. ``set_gates``: 48-frame ``show`` render of ``cog_wide``; exactly ``preview0001..0048`` regular
   non-empty files must come back before ``set_gates.analyze`` runs;
6. ``sync`` (only with ``--cues`` + ``--performance``): ``sync.analyze`` in-process.

Report: ``{"host", "passed", "checks": [{"name", "passed", "rc", "details"}]}`` where ``name`` is
one of ``optics_check|post_check|post_delta|bare_plate_parity|set_gates|sync``. Nothing is ever
skipped: a missing pull, frame, plate or analyzer error is a failed check, not a pass.
``--device-json`` (a ``blender/profiles.py::device_check`` record or a ``bench/results/*.json``)
adds device evidence to ``optics_check``: no GPU claim passes without it being a real GPU.
``--dry-run`` prints the plan as one JSON object and writes and runs nothing.

Exit 0 all checks passed, 1 a check failed, 2 usage error. Env ``MEDIA_RUN`` overrides the binary.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from slate_stage.qa import plate_parity, post_delta, set_gates, sync
from slate_stage.qa.ssim import UsageError

REPO_ROOT = Path(__file__).resolve().parents[2]
HOSTS = ("mbp", "gaming", "felix")
JOB_NAMES = ("optics_check", "post_check", "post_delta", "bare_plate_parity", "set_gates", "sync")
SHOW_FRAMES = 48
FEED_SCENE = "scenes/set_reliquary_cog_feed.yaml"
WIDE_SCENE = "scenes/set_reliquary_cog_wide.yaml"
SOFTWARE = ("llvmpipe", "software", "softpipe", "swrast")
CPU_BACKENDS = ("CPU", "NONE", "SOFTWARE", "")
GPU_BACKENDS = ("OPTIX", "CUDA", "HIP", "ONEAPI", "VULKAN", "OPENGL", "METAL")
MANDATORY_CHECKS = ("black_frame", "flicker")  # a skip of these is a failed gate
REQUIRED_KEYS = ("backend", "device", "blender")

Runner = Callable[[list[str]], int]


def check_device(path: Path | None, platform: str | None = None) -> dict:
    """Validate recorded device telemetry; ``platform`` defaults to the current host."""
    if path is None:
        return {"passed": False, "reason": "no device telemetry (--device-json) was provided"}
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UsageError(f"cannot read device json {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise UsageError(f"device json {path} is not an object")
    picked = {k: doc.get(k) for k in REQUIRED_KEYS}
    missing = [k for k in REQUIRED_KEYS if not str(doc.get(k) or "").strip()]
    if missing:
        return {"passed": False, "reason": f"device json lacks {', '.join(missing)}", **picked}
    device = str(doc["device"])
    lowered = device.lower()
    if any(word in lowered for word in SOFTWARE):
        return {"passed": False, "reason": f"software renderer: {device}", **picked}
    backend = str(doc["backend"]).strip().upper()
    if backend in CPU_BACKENDS or "cpu" in lowered:
        return {"passed": False, "reason": f"CPU render, not a GPU: {backend} {device}", **picked}
    plat = platform or sys.platform
    if plat == "linux" and "nvidia" not in lowered and backend != "OPTIX":
        return {"passed": False, "reason": f"non-NVIDIA device on linux: {device}", **picked}
    if plat == "darwin" and backend != "METAL":
        return {"passed": False, "reason": f"expected METAL on macOS, got {backend}", **picked}
    if plat == "win32" and backend not in GPU_BACKENDS:
        return {"passed": False, "reason": f"unexpected GPU backend {backend} on Windows", **picked}
    return {"passed": True, **picked}


def _media_run() -> str:
    return os.environ.get("MEDIA_RUN", "media-run")


def _remote(
    sub: str, host: str, repo_root: Path, syncs: list[str], pulls: list[str], tail: list[str]
) -> list[str]:
    cmd = [_media_run(), sub, "--target", host, "--dir", str(repo_root)]
    if host == "gaming":
        cmd.append("--free-gpu")
    for item in syncs:
        cmd += ["--sync", item]
    for item in pulls:
        cmd += ["--pull", item, "--force-pull"]
    return [*cmd, "--", *tail]


def plan(
    host: str,
    repo_root: Path,
    work_dir: Path,
    cues: Path | None,
    perf: Path | None,
    run_id: str = "<run-id>",
) -> dict:
    """The deterministic job list (also what ``--dry-run`` prints).

    Every output lives under ``<work-dir>/<run-id>/`` so an earlier run's remote or local files
    can never satisfy this run's checks.
    """
    try:
        work_rel = (work_dir / run_id).resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError as exc:
        raise UsageError(f"--work-dir {work_dir} must be inside {repo_root}") from exc
    code = ["blender", "slate_stage"]
    art = ["scenes", "assets", "cache/set_art"]
    blender_flags = ["--background", "--factory-startup", "--python-exit-code", "1"]
    render = ["python", "tools/render_scene.py", host]
    run_syncs = [*code, "tools", "bench", "assets", "scenes", "cache/set_art"]
    jobs: list[dict] = [
        {
            "name": "optics_check",
            "host": host,
            "cmd": _remote(
                "blender",
                host,
                repo_root,
                code,
                [],
                [*blender_flags, "-P", "blender/optics_check.py"],
            ),
            "pull": [],
        },
        {
            "name": "post_check",
            "host": host,
            "cmd": _remote(
                "blender",
                host,
                repo_root,
                [*code, *art],
                [f"{work_rel}/post"],
                [
                    *blender_flags,
                    "-P",
                    "blender/post_check.py",
                    "--",
                    FEED_SCENE,
                    f"{work_rel}/post",
                ],
            ),
            "pull": [f"{work_rel}/post"],
        },  # fmt: skip
        {"name": "post_delta", "host": host, "cmd": [], "pull": []},
        {
            "name": "bare_plate_parity",
            "host": host,
            "cmd": _remote(
                "run",
                host,
                repo_root,
                run_syncs,
                [f"{work_rel}/bare_wide"],
                [
                    *render,
                    WIDE_SCENE,
                    f"{work_rel}/bare_wide",
                    "--profile",
                    "preview",
                    "--frames",
                    "1",
                    "--hide-cast",
                    "--bare-set",
                ],
            ),
            "pull": [f"{work_rel}/bare_wide"],
        },  # fmt: skip
        {
            "name": "set_gates",
            "host": host,
            "cmd": _remote(
                "run",
                host,
                repo_root,
                run_syncs,
                [f"{work_rel}/show_wide"],
                [
                    *render,
                    WIDE_SCENE,
                    f"{work_rel}/show_wide",
                    "--profile",
                    "show",
                    "--frames",
                    str(SHOW_FRAMES),
                    "--hide-cast",
                ],
            ),
            "pull": [f"{work_rel}/show_wide"],
        },  # fmt: skip
    ]
    if cues is not None and perf is not None:
        jobs.append({"name": "sync", "host": host, "cmd": [], "pull": []})
    preflight = _remote("run", host, repo_root, ["tools", "bench"], [], [*render, "--site-only"])
    return {
        "host": host,
        "repo_root": str(repo_root),
        "work_dir": str(work_dir),
        "run_id": run_id,
        "preflight": preflight,
        "jobs": jobs,
        "probed": False,
    }


def _open(path: Path) -> Image.Image:
    image = Image.open(path)
    image.load()
    return image


def _fresh(path: Path, since: float = 0.0) -> bool:
    """Regular, non-empty file not older than ``since`` (a pull never keeps an earlier mtime)."""
    if path.is_symlink() or not path.is_file():
        return False
    stat = path.stat()
    return stat.st_size > 0 and stat.st_mtime >= since


def frame_sequence(directory: Path, count: int, since: float = 0.0) -> str | None:
    """``None`` if ``preview0001..count.png`` are all present, fresh and regular; else why not."""
    for i in range(1, count + 1):
        path = directory / f"preview{i:04d}.png"
        if not _fresh(path, since):
            return f"missing, empty, stale or non-regular {path.name}"
    extra = sorted(p.name for p in directory.glob("preview*.png"))
    if extra != [f"preview{i:04d}.png" for i in range(1, count + 1)]:
        return f"expected exactly preview0001..{count:04d}, found {len(extra)} frames"
    return None


def _check(name: str, passed: bool, rc: int, details: str) -> dict:
    return {"name": name, "passed": bool(passed), "rc": int(rc), "details": details}


def _pull_clean(repo_root: Path, job: dict) -> None:
    for rel in job["pull"]:
        shutil.rmtree(repo_root / rel, ignore_errors=True)


def run_suite(
    host: str,
    repo_root: Path,
    work_dir: Path,
    runner: Runner,
    cues: Path | None = None,
    perf: Path | None = None,
    device_json: Path | None = None,
    platform: str | None = None,
) -> dict:
    """Execute the plan and return the report (never raises on a failed gate)."""
    run_id = f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{uuid.uuid4().hex[:8]}"
    started = time.time() - 2.0  # small allowance for clock rounding
    spec = plan(host, repo_root, work_dir, cues, perf, run_id)
    work_dir = work_dir / run_id
    jobs = {j["name"]: j for j in spec["jobs"]}
    checks: list[dict] = []
    wide = repo_root / WIDE_SCENE

    def dispatch(job: dict) -> int:
        _pull_clean(repo_root, job)
        return runner(job["cmd"])

    pre_rc = runner(spec["preflight"])

    # 1. optics_check (+ device evidence)
    rc = dispatch(jobs["optics_check"]) if pre_rc == 0 else pre_rc
    details = "ok" if rc == 0 else f"rc {rc}" + (" (site preflight failed)" if pre_rc else "")
    ok: bool = rc == 0
    if device_json is not None:
        try:
            dev: dict = check_device(device_json, platform)
        except UsageError as exc:
            dev = {"passed": False, "reason": str(exc)}
        ok = ok and bool(dev["passed"])
        details += f"; device {dev.get('device')!r} " + (
            "ok" if dev["passed"] else str(dev["reason"])
        )
    else:
        details += "; no device evidence supplied"
    checks.append(_check("optics_check", ok, rc, details))

    # 2. post_check + post_delta
    rc = dispatch(jobs["post_check"])
    post = work_dir / "post"
    checks.append(_check("post_check", rc == 0, rc, "ok" if rc == 0 else f"rc {rc}"))
    try:
        if rc != 0:
            raise UsageError("post_check did not run cleanly")
        for name in ("on.png", "off.png"):
            if not _fresh(post / name, started):
                raise UsageError(f"{name} missing, empty or stale in {post}")
        res = post_delta.compare(_open(post / "on.png"), _open(post / "off.png"))
        checks.append(
            _check(
                "post_delta",
                res["passed"],
                0 if res["passed"] else 1,
                f"ratio_drop {res['ratio_drop']:.4f}, mad {res['mean_abs_luma_diff']:.3f}",
            )
        )
    except (UsageError, OSError) as exc:
        checks.append(_check("post_delta", False, 1, str(exc)))

    # 3. bare plate parity (mandatory)
    rc = dispatch(jobs["bare_plate_parity"])
    bare = work_dir / "bare_wide" / "preview0001.png"
    try:
        if rc != 0:
            raise UsageError(f"render rc {rc}")
        if not _fresh(bare, started):
            raise UsageError(f"{bare.name} missing, empty or stale")
        if not Path(plate_parity.DEFAULT_PLATE).is_file():
            raise UsageError(f"plate {plate_parity.DEFAULT_PLATE} not staged")
        res = plate_parity.compare(_open(bare), _open(Path(plate_parity.DEFAULT_PLATE)), "cog_wide")
        checks.append(
            _check(
                "bare_plate_parity",
                res["passed"],
                rc,
                f"ssim {res['ssim']:.4f}, luma ratio {res['mean_luma_ratio']:.3f}",
            )
        )
    except (UsageError, OSError) as exc:
        checks.append(_check("bare_plate_parity", False, rc or 1, str(exc)))

    # 4. set_gates over 48 fresh show frames
    rc = dispatch(jobs["set_gates"])
    show = work_dir / "show_wide"
    try:
        if rc != 0:
            raise UsageError(f"render rc {rc}")
        problem = frame_sequence(show, SHOW_FRAMES, started)
        if problem:
            raise UsageError(problem)
        res = set_gates.analyze(show, wide)
        skipped = [
            n for n in MANDATORY_CHECKS if (res.get("checks") or {}).get(n, {}).get("skipped")
        ]
        if skipped:
            res = {
                **res,
                "passed": False,
                "reasons": [
                    *res.get("reasons", []),
                    *(
                        f"{n} skipped: {res['checks'][n].get('reason', 'no reason')}"
                        for n in skipped
                    ),
                ],
            }
        checks.append(
            _check(
                "set_gates", res["passed"], rc, "ok" if res["passed"] else "; ".join(res["reasons"])
            )
        )
    except Exception as exc:  # noqa: BLE001 - an analyzer crash is a failed gate, not a pass
        checks.append(_check("set_gates", False, rc or 1, f"{type(exc).__name__}: {exc}"))

    # 5. optional sync
    if "sync" in jobs:
        try:
            res = sync.analyze(cues, perf)  # type: ignore[arg-type]
            passed = bool(res.get("passed", False))
            checks.append(
                _check("sync", passed, 0 if passed else 1, json.dumps(res, default=str)[:400])
            )
        except Exception as exc:  # noqa: BLE001
            checks.append(_check("sync", False, 1, f"{type(exc).__name__}: {exc}"))

    return {"host": host, "passed": all(c["passed"] for c in checks), "checks": checks}


def _subprocess_runner(cmd: list[str]) -> int:
    print("qa_suite: $", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=False).returncode


def main(argv: list[str] | None = None, runner: Runner | None = None) -> int:
    parser = argparse.ArgumentParser(prog="slate_stage.tools.qa_suite", description=__doc__)
    parser.add_argument("--host", required=True, choices=HOSTS)
    parser.add_argument("--out", required=True, type=Path, help="report JSON path")
    parser.add_argument("--work-dir", type=Path, default=Path("out/qa_suite"))
    parser.add_argument("--cues", type=Path, default=None)
    parser.add_argument("--performance", type=Path, default=None)
    parser.add_argument("--device-json", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    if (args.cues is None) != (args.performance is None):
        print("qa_suite: --cues and --performance must be given together", file=sys.stderr)
        return 2
    work_dir = args.work_dir if args.work_dir.is_absolute() else REPO_ROOT / args.work_dir
    try:
        if args.dry_run:
            print(
                json.dumps(
                    plan(args.host, REPO_ROOT, work_dir, args.cues, args.performance), indent=2
                )
            )
            return 0
        report = run_suite(
            args.host, REPO_ROOT, work_dir, runner or _subprocess_runner,
            args.cues, args.performance, args.device_json,
        )  # fmt: skip
    except UsageError as exc:
        print(f"qa_suite: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for check in report["checks"]:
        print(
            f"qa_suite: {'PASS' if check['passed'] else 'FAIL'} {check['name']}: {check['details']}"
        )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
