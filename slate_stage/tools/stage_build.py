"""Build a whole scene on the media-run pool: shot jobs over mbp/gaming, atomic staging, resume.

    python -m slate_stage.tools.stage_build --scene scenes/ep09_s02.yaml --out out/ep09
        [--target mbp+gaming|mbp|gaming|colab] [--profile show] [--resolution WxH]
        [--no-audio] [--dry-run] [--resume] [--jobs N] [--repo .]
    python -m slate_stage.tools.stage_build --merge-qa OUT_DIR [--json PATH]

The control host only talks to ``media-run run --target <host> --dir <repo>`` (see ``dispatch``).
Each shot renders into ``<out>/.stage/shot_N`` and is renamed to ``<out>/shots/shot_N`` only after
the host reported success and the frame count matches, so a failed shot never touches a prior valid
output. ``--resume`` skips shots whose ``shot_N/.receipt.json`` still matches the plan.

Exit 0 ok, 1 render/QA failure, 2 bad input or budget refusal (nothing dispatched).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from slate_stage import budget
from slate_stage.tools import dispatch

HOSTS = ("mbp", "gaming")
HOST_SEC_PER_FRAME = {"mbp": 0.23, "gaming": 0.34}
COLAB_CU_PER_FRAME = 0.002  # planning estimate only; colab is dry-run/mocked in this repo
SYNC_FILES = ["slate_stage", "blender", "tools", "scenes", "assets"]
RECEIPT = ".receipt.json"
WALL_SEMANTICS = "blender_wall_s = sum of per-shot render subprocess durations (CPU-seconds-like)"


class StageJob(dispatch.Job):
    beat_id: str
    setup_id: str
    final_rel: str


class BuildError(Exception):
    def __init__(self, msg: str, code: int = 1):
        super().__init__(msg)
        self.code = code


def parse_target(target: str) -> list[str]:
    parts = [p for p in target.split("+") if p]
    if parts == ["colab"]:
        return ["colab"]
    if not parts or any(p not in HOSTS for p in parts) or len(set(parts)) != len(parts):
        raise BuildError(f"bad --target {target!r}: want mbp, gaming, mbp+gaming or colab", 2)
    return parts


def parse_resolution(text: str | None, default: tuple[int, int]) -> tuple[int, int]:
    if not text:
        return default
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise BuildError(f"bad --resolution {text!r}: want WxH", 2) from None
    if w < 2 or h < 2:
        raise BuildError(f"bad --resolution {text!r}", 2)
    return w, h


def plan_shots(scene, out_rel: str) -> list[StageJob]:
    """One shot per beat, tiling the timeline; the caller asserts ``sum(frames) == nf``."""
    shots = []
    fps = scene.meta.fps
    beats = list(scene.beats)
    # Shots tile the timeline: each runs to the next beat's start, so gaps between beats are
    # rendered (as the previous shot's tail) and sum(frames) == the scene's frame count.
    edges = [round(x.t_start * fps) for x in beats] + [round(beats[-1].t_end * fps)]
    for i, beat in enumerate(beats, 1):
        frames = edges[i] - edges[i - 1]
        if frames < 1:
            raise BuildError(f"beat {beat.id!r} has no frames", 2)
        shots.append({
            "shot": i, "beat_id": beat.id, "setup_id": beat.setup_id or "",
            "frames": frames, "t_start": float(beat.t_start),
            "rel_dir": f"{out_rel}/.stage/shot_{i}",
            "final_rel": f"{out_rel}/shots/shot_{i}",
        })  # fmt: skip
    return shots


def render_cmd(
    host: str, job: StageJob, scene_rel: str, profile: str, res: tuple[int, int]
) -> list:
    return [
        "python", "tools/render_scene.py", host, scene_rel, job["rel_dir"],
        "--start", dispatch.start_of(job), "--frames", str(job["frames"]),
        "--profile", profile, "--resolution", f"{res[0]}x{res[1]}",
    ]  # fmt: skip


def job_argv(
    host: str, job: StageJob, repo: Path, scene_rel: str, profile: str, res, media_run=None
) -> list[str]:
    flags = dispatch.render_flags(host, job, sync=SYNC_FILES)
    cmd = render_cmd(host, job, scene_rel, profile, res)
    return dispatch.media_argv(host, repo, *flags, cmd=cmd, media_run=media_run)


def _count_frames(d: Path) -> int:
    return len(list(d.glob("preview*.png"))) if d.is_dir() else 0


def receipt_ok(final: Path, job: StageJob) -> bool:
    try:
        rec = json.loads((final / RECEIPT).read_text())
    except (OSError, ValueError):
        return False
    return (
        rec.get("frames") == job["frames"]
        and rec.get("start") == dispatch.start_of(job)
        and _count_frames(final) == job["frames"]
    )


def promote(stage: Path, final: Path, job: StageJob) -> None:
    """Stage -> final. The previous valid output is parked and restored if the swap fails."""
    n = _count_frames(stage)
    if n != job["frames"]:
        raise BuildError(f"shot_{job['shot']}: {n} frames rendered, plan says {job['frames']}")
    (stage / RECEIPT).write_text(
        json.dumps({"frames": job["frames"], "start": dispatch.start_of(job)})
    )
    final.parent.mkdir(parents=True, exist_ok=True)
    parked = final.with_name(final.name + ".prev")
    if parked.exists():
        shutil.rmtree(parked)
    if final.exists():
        final.rename(parked)
    try:
        stage.rename(final)
    except OSError:
        if parked.exists():
            parked.rename(final)
        raise
    if parked.exists():
        shutil.rmtree(parked)


def discard_stage(stage: Path) -> None:
    if stage.exists():
        shutil.rmtree(stage)


def estimate_cu(shots: list[StageJob]) -> float:
    return round(sum(s["frames"] for s in shots) * COLAB_CU_PER_FRAME, 6)


def run_pool(
    runner: Callable,
    queues: dict[str, list[StageJob]],
    repo: Path,
    scene_rel: str,
    profile: str,
    res,
    out: Path,
    *,
    jobs: int = 0,
    media_run=None,
) -> tuple[dict[str, float], dict[int, float], list[str]]:
    """Hosts run concurrently (``jobs`` caps how many), each host's queue strictly in order."""
    errors: list[str] = []
    host_wall: dict[str, float] = {}
    shot_wall: dict[int, float] = {}
    lock = threading.Lock()
    gate = threading.Semaphore(jobs if jobs > 0 else max(1, len(queues)))

    def work(host: str, queue: list[StageJob]) -> None:
        with gate:
            for job in queue:
                stage = repo / job["rel_dir"]
                discard_stage(stage)  # a stale half-render from a crashed run
                argv = job_argv(host, job, repo, scene_rel, profile, res, media_run)
                t0 = time.monotonic()
                try:
                    rc, _, _ = dispatch.dispatch_host(runner, host, [job], lambda h, j, a=argv: a)
                except BaseException as exc:  # noqa: BLE001 - a dying thread must fail the run
                    rc, msg = 1, f"{host}: {type(exc).__name__}: {exc}"
                else:
                    msg = f"{host} shot_{job['shot']}: exit {rc}"
                dt = time.monotonic() - t0
                with lock:
                    shot_wall[job["shot"]] = dt
                    host_wall[host] = host_wall.get(host, 0.0) + dt
                if rc != 0:
                    discard_stage(stage)
                    with lock:
                        errors.append(msg)
                    return  # later shots of this host stay queued for --resume
                try:
                    promote(stage, repo / job["final_rel"], job)
                except (BuildError, OSError) as exc:
                    discard_stage(stage)
                    with lock:
                        errors.append(f"{host} shot_{job['shot']}: {exc}")
                    return

    threads = [threading.Thread(target=work, args=(h, q)) for h, q in queues.items() if q]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return host_wall, shot_wall, errors


def write_metrics(out: Path, shots: list[StageJob], shot_wall: dict[int, float], host_wall) -> dict:
    nf = sum(s["frames"] for s in shots)
    blender = round(sum(shot_wall.values()), 6)
    data = {
        "frames": nf,
        "blender_wall_s": blender,
        "sec_per_frame": round(blender / nf, 6) if nf else 0.0,
        "host_wall_s": {h: round(v, 6) for h, v in sorted(host_wall.items())},
        "wall_semantics": WALL_SEMANTICS,
    }
    (out / "render_metrics.json").write_text(json.dumps(data, indent=2) + "\n")
    return data


def merge_qa(out: Path, extra_json: Path | None = None) -> tuple[int, dict]:
    """Merge render_metrics.json + qa_*.json into OUT_DIR/qa.json; exit 1 on any failure."""
    metrics = out / "render_metrics.json"
    if not metrics.is_file():
        raise BuildError(f"{metrics} missing: nothing to merge", 2)
    try:
        render = json.loads(metrics.read_text())
    except ValueError as exc:
        raise BuildError(f"{metrics}: {exc}", 2) from None
    checks: dict[str, dict] = {}
    for p in sorted(out.glob("qa_*.json")):
        try:
            d = json.loads(p.read_text())
        except ValueError:
            checks[p.stem] = {"passed": False, "reasons": ["unreadable receipt"]}
            continue
        if not isinstance(d, dict):
            checks[p.stem] = {"passed": False, "reasons": ["malformed receipt"]}
            continue
        ok = d.get("passed") is True
        checks[p.stem] = {"passed": ok, "reasons": [] if ok else d.get("reasons") or ["failed"]}
    passed = bool(checks) and all(c["passed"] for c in checks.values())
    verdict = {"passed": passed, "checks": checks, "render": render}
    if not checks:
        verdict["reasons"] = ["no qa_*.json receipts found"]
    text = json.dumps(verdict, indent=2) + "\n"
    (out / "qa.json").write_text(text)
    if extra_json:
        extra_json.write_text(text)
    return (0 if passed else 1), verdict


def build_plan(args, scene, repo: Path) -> dict:
    out_rel = _rel(args.out, repo)
    res = parse_resolution(args.resolution, tuple(scene.meta.resolution))
    targets = parse_target(args.target)
    shots = plan_shots(scene, out_rel)
    nf = sum(s["frames"] for s in shots)
    expect = round((scene.beats[-1].t_end - scene.beats[0].t_start) * scene.meta.fps)
    if nf != expect:
        raise BuildError(f"shot frames {nf} != scene frames {expect}", 2)
    est = estimate_cu(shots)
    hosts = [h for h in targets if h != "colab"]
    queues = dispatch.lpt_assign(shots, hosts, HOST_SEC_PER_FRAME) if hosts else {}
    first = next((j for q in queues.values() for j in q), None)
    host0 = next(iter(queues), "")
    sample = (
        job_argv(host0, first, repo, _rel(args.scene, repo), args.profile, res) if first else []
    )
    return {
        "scene": str(args.scene), "out_dir": str(args.out), "profile": args.profile,
        "target": args.target, "resolution": list(res), "shots": shots, "frames": nf,
        "steps": ["plan", "budget", "render", "promote", "metrics"]
        + ([] if args.no_audio else ["audio"]),
        "est_colab_cu": est if "colab" in targets else 0.0,
        "dir": str(repo), "cmd": sample,
        "actual_cu_spent": 0.0, "est_cu": est, "probed": False,
        "queues": {h: [j["shot"] for j in q] for h, q in queues.items()},
    }  # fmt: skip


def _rel(p: Path, repo: Path) -> str:
    p = Path(p)
    try:
        return str(p.resolve().relative_to(repo.resolve())) if p.is_absolute() else str(p)
    except ValueError:
        raise BuildError(f"{p} is not under the repo {repo}", 2) from None


def _real_runner(argv, **kw):
    if Path(argv[0]) != dispatch.MEDIA_RUN:
        raise BuildError(f"refusing to exec {argv[0]!r} on the control host", 2)
    return subprocess.run(argv, check=False, **kw)  # noqa: S603


def main(argv=None, runner: Callable = _real_runner) -> int:
    p = argparse.ArgumentParser(description="Pool-render a scene")
    p.add_argument("--scene", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--target", default="mbp+gaming")
    p.add_argument("--profile", default="show", choices=("preview", "show", "hero"))
    p.add_argument("--resolution", default=None, metavar="WxH")
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--jobs", type=int, default=0, help="max hosts rendering at once (0 = all)")
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--merge-qa", type=Path, metavar="OUT_DIR")
    p.add_argument("--json", type=Path, help="extra copy of the --merge-qa verdict")
    try:
        args = p.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    try:
        if args.merge_qa:
            code, verdict = merge_qa(args.merge_qa, args.json)
            print(json.dumps({"passed": verdict["passed"], "qa": str(args.merge_qa / "qa.json")}))
            return code
        if not args.scene or not args.out:
            raise BuildError("--scene and --out are required", 2)
        from slate_stage.validate import load_scene

        repo = args.repo.resolve()
        scene, errors = load_scene(args.scene if args.scene.is_absolute() else repo / args.scene)
        if errors or scene is None:
            raise BuildError("\n".join(errors) or "scene failed to load", 2)
        plan = build_plan(args, scene, repo)
        targets = parse_target(args.target)
        if "colab" in targets:
            try:
                budget.check_colab(budget.current_month(), plan["est_cu"])
            except budget.BudgetError as exc:
                raise BuildError(str(exc), 2) from None
            if not args.dry_run:
                raise BuildError("--target colab is dry-run only in this repo", 2)
        if args.dry_run:
            print(json.dumps({k: v for k, v in plan.items() if k != "queues"}, indent=2))
            return 0
        out = (repo / args.out).resolve() if not args.out.is_absolute() else args.out
        out.mkdir(parents=True, exist_ok=True)
        todo = [
            s for s in plan["shots"]
            if not (args.resume and receipt_ok(repo / s["final_rel"], s))
        ]  # fmt: skip
        hosts = [h for h in targets if h != "colab"]
        queues = dispatch.lpt_assign(todo, hosts, HOST_SEC_PER_FRAME)
        host_wall, shot_wall, errors = run_pool(
            runner, queues, repo, _rel(args.scene, repo), args.profile,
            tuple(plan["resolution"]), out, jobs=args.jobs,
            media_run=dispatch.MEDIA_RUN,
        )  # fmt: skip
        write_metrics(out, plan["shots"], shot_wall, host_wall)
        for e in errors:
            print(f"stage_build: {e}", file=sys.stderr)
        return 1 if errors else 0
    except BuildError as exc:
        print(f"stage_build: {exc}", file=sys.stderr)
        return exc.code


if __name__ == "__main__":
    raise SystemExit(main())
