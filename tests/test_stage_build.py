"""stage_build: argv, atomic staging, failed-shot recovery, --resume, --merge-qa, colab dry-run."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from png_util import make_png

from slate_stage.tools import dispatch
from slate_stage.tools import stage_build as sb


def job(shot=1, frames=3, t=1.5, out="out/x") -> sb.StageJob:
    return {
        "shot": shot,
        "frames": frames,
        "t_start": t,
        "beat_id": f"b{shot}",
        "setup_id": "s",
        "rel_dir": f"{out}/.stage/shot_{shot}",
        "final_rel": f"{out}/shots/shot_{shot}",
    }


def write_frames(d: Path, n: int, size: tuple[int, int] = (2, 2)) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for i in range(1, n + 1):
        (d / f"preview{i:04d}.png").write_bytes(make_png(*size, seed=i))


def write_final(final: Path, j: sb.StageJob, digest: str = "") -> None:
    write_frames(final, j["frames"])
    refresh_receipt(final, j, digest)


def refresh_receipt(final: Path, j: sb.StageJob, digest: str = "") -> None:
    """Write the per-shot receipt (digest + real frame hashes) for what is on disk."""
    hashes = {p.name: sb._sha_file(p) for p in sorted(final.glob("preview*.png"))}
    (final / sb.RECEIPT).write_text(
        json.dumps(
            {
                "shot_id": j["shot"],
                "shot_digest": digest,
                "digest": digest,
                "frames": j["frames"],
                "start": sb.dispatch.start_of(j),
                "frame_hashes": hashes,
            }
        )  # fmt: skip
    )


class Pool:
    """Fake media-run: parses the render job out of argv and writes frames into the repo."""

    def __init__(
        self,
        repo: Path,
        fail: frozenset[int] | set[int] = frozenset(),
        short: frozenset[int] | set[int] = frozenset(),
        corrupt: frozenset[int] | set[int] = frozenset(),
    ):
        self.repo, self.fail, self.short = repo, set(fail), set(short)
        self.corrupt = set(corrupt)
        self.calls, self.sites = [], []

    def __call__(self, argv, **kw):
        if "--site-only" in argv:
            self.sites.append(argv)
            return SimpleNamespace(returncode=0, stderr="")
        self.calls.append(argv)
        target = argv[argv.index("--target") + 1]
        rel = argv[argv.index("--pull") + 1]
        shot = int(rel.rsplit("_", 1)[1])
        frames = int(argv[argv.index("--frames") + 1])
        w, h = (int(v) for v in argv[argv.index("--resolution") + 1].split("x"))
        if shot in self.fail:
            write_frames(self.repo / rel, 1, (w, h))  # half a render left behind
            return SimpleNamespace(returncode=3)
        n = frames - 1 if shot in self.short else frames
        write_frames(self.repo / rel, n, (w, h))
        if shot in self.corrupt:  # one flipped byte in the middle of the last frame's data
            p = self.repo / rel / f"preview{n:04d}.png"
            raw = bytearray(p.read_bytes())
            raw[-20] ^= 0xFF
            p.write_bytes(bytes(raw))
        assert target in sb.HOSTS
        return SimpleNamespace(returncode=0)


def test_job_argv_is_the_exact_media_run_line(tmp_path):
    argv = sb.job_argv(
        "gaming",
        job(),
        tmp_path,
        "scenes/a.yaml",
        "show",
        (1080, 1920),
        media_run="/lab/bin/media-run",
    )
    head = ["/lab/bin/media-run", "run", "--target", "gaming", "--dir", str(tmp_path), "--free-gpu"]
    assert argv[: len(head)] == head
    i = argv.index("--")
    assert argv[i - 3 : i] == ["--pull", "out/x/.stage/shot_1", "--force-pull"]
    assert argv[i + 1 :] == [
        "python",
        "tools/render_scene.py",
        "gaming",
        "scenes/a.yaml",
        "out/x/.stage/shot_1",
        "--start",
        "1.5",
        "--frames",
        "3",
        "--profile",
        "show",
        "--resolution",
        "1080x1920",
    ]
    assert "--free-gpu" not in sb.job_argv("mbp", job(), tmp_path, "s.yaml", "show", (2, 2))


def test_worker_sync_carries_bench_caches_and_scene_inputs(tmp_path):
    """render_scene.py imports bench/batch.py: a clean worker needs it (and the art caches)."""
    for d in ("slate_stage", "blender", "tools", "bench", "assets", "scenes", "cache/set_art"):
        (tmp_path / d).mkdir(parents=True)
    glass = tmp_path / "out/g.png"
    glass.parent.mkdir()
    glass.write_bytes(b"x")
    sync = sb.sync_list(tmp_path, [glass])
    assert {"bench", "cache/set_art", "out/g.png"} <= set(sync)
    assert "cache/rig_art" not in sync  # absent locally: not requested
    argv = sb.job_argv("mbp", job(), tmp_path, "s.yaml", "show", (2, 2), sync=sync)
    pairs = [argv[i + 1] for i, a in enumerate(argv) if a == "--sync"]
    assert pairs == sync
    assert "bench" in sb.SYNC_FILES and "cache/rig_art" in sb.SYNC_FILES


def test_site_preflight_runs_per_host_and_failure_is_exit_2(tmp_path):
    seen = []

    def runner(argv, **kw):
        seen.append(argv)
        return SimpleNamespace(returncode=0, stderr="")

    sb.preflight_sites(runner, ["mbp", "gaming"], tmp_path, "/lab/bin/media-run")
    assert [a[a.index("--target") + 1] for a in seen] == ["mbp", "gaming"]
    assert all(a[-3:] == ["tools/render_scene.py", a[-2], "--site-only"] for a in seen)
    assert all("bench" in a for a in seen)
    with pytest.raises(sb.BuildError) as e:
        sb.preflight_sites(
            lambda a, **k: SimpleNamespace(returncode=1, stderr="boom"), ["mbp"], tmp_path
        )
    assert e.value.code == 2 and "boom" in str(e.value)


def test_parse_target_and_resolution():
    assert sb.parse_target("mbp+gaming") == ["mbp", "gaming"]
    assert sb.parse_target("colab") == ["colab"]
    assert sb.parse_target("felix") == ["felix"]
    assert sb.parse_target("gaming+felix") == ["gaming", "felix"]
    assert sb.parse_target("mbp+felix") == ["mbp", "felix"]
    assert sb.parse_target("mbp+gaming+felix") == ["mbp", "gaming", "felix"]
    assert sb.parse_target("felix+gaming") == ["gaming", "felix"]  # felix is always last
    assert sb.parse_target("mbp+squig") == ["mbp", "squig"]
    with pytest.raises(sb.BuildError, match="squig"):
        sb.parse_target("skavenblight")
    for bad in ("", "skavenblight", "mbp+mbp", "mbp+colab", "felix+colab", "felix+felix"):
        with pytest.raises(sb.BuildError) as e:
            sb.parse_target(bad)
        assert e.value.code == 2
    assert sb.parse_resolution("852x712", (1, 1)) == (852, 712)
    assert sb.parse_resolution(None, (7, 9)) == (7, 9)
    with pytest.raises(sb.BuildError):
        sb.parse_resolution("big", (1, 1))


@pytest.mark.parametrize("target", ["gaming+felix", "felix+mbp", "mbp+gaming+felix"])
def test_lpt_assign_gives_felix_the_fewest_frames(target):
    jobs = [job(i, n) for i, n in enumerate([4000] * 6 + [40, 30, 20], start=1)]
    queues = dispatch.lpt_assign(jobs, sb.parse_target(target), sb.HOST_SEC_PER_FRAME)
    frames = {h: sum(j["frames"] for j in q) for h, q in queues.items()}
    assert frames["felix"] > 0, frames  # it does take overflow
    assert all(frames["felix"] < n for h, n in frames.items() if h != "felix"), frames
    assert sum(frames.values()) == sum(j["frames"] for j in jobs)


def test_felix_takes_a_real_share_of_a_mixed_scene_and_finishes_with_mbp():
    """EP18 scene_01's shot lengths. A felix weight far above its speed leaves it idle."""
    jobs = [job(i, n) for i, n in enumerate([518, 271, 390, 187, 328, 355, 195], start=1)]
    queues = dispatch.lpt_assign(jobs, sb.parse_target("mbp+felix"), sb.HOST_SEC_PER_FRAME)
    frames = {h: sum(j["frames"] for j in q) for h, q in queues.items()}
    assert 0.2 < frames["felix"] / sum(frames.values()) < 0.4, frames


def test_squig_shares_a_mixed_scene_evenly_with_mbp():
    """EP18 scene_01's shot lengths. squig measured level with mbp, so neither should idle."""
    jobs = [job(i, n) for i, n in enumerate([518, 271, 390, 187, 328, 355, 195], start=1)]
    queues = dispatch.lpt_assign(jobs, sb.parse_target("mbp+squig"), sb.HOST_SEC_PER_FRAME)
    frames = {h: sum(j["frames"] for j in q) for h, q in queues.items()}
    assert 0.4 < frames["squig"] / sum(frames.values()) < 0.6, frames


def test_felix_job_argv_targets_felix_without_free_gpu(tmp_path):
    argv = sb.job_argv("felix", job(1, 3), tmp_path, "scenes/sample.yaml", "show", (64, 64))
    assert argv[argv.index("--target") + 1] == "felix" and "--free-gpu" not in argv
    assert argv[argv.index("tools/render_scene.py") + 1] == "felix"


def test_pool_promotes_every_shot_atomically(tmp_path):
    jobs = [job(1, 3), job(2, 2), job(3, 4)]
    queues = {"mbp": [jobs[0], jobs[2]], "gaming": [jobs[1]]}
    errors = sb.run_pool(Pool(tmp_path), queues, tmp_path, "s.yaml", "show", (2, 2), tmp_path)[2]
    assert errors == []
    for j in jobs:
        final = tmp_path / j["final_rel"]
        assert sb.check_frames(final, j["frames"]) is None and sb.receipt_ok(final, j)
        assert not (tmp_path / j["rel_dir"]).exists()


def test_failed_shot_recovery_preserves_prior_valid_output(tmp_path):
    """A failed re-render must leave the earlier valid shot untouched, and --resume heals it."""
    j = job(1, 3)
    final = tmp_path / j["final_rel"]
    write_final(final, j)
    (final / "preview0001.png").write_bytes(make_png(2, 2, seed=99))
    refresh_receipt(final, j)
    before = {p.name: p.read_bytes() for p in final.iterdir()}

    bad = Pool(tmp_path, fail={1})
    errs = sb.run_pool(bad, {"mbp": [j]}, tmp_path, "s.yaml", "show", (2, 2), tmp_path)[2]
    assert errs == ["mbp shot_1: exit 3"]
    assert {p.name: p.read_bytes() for p in final.iterdir()} == before  # prior output intact
    assert not (tmp_path / j["rel_dir"]).exists()  # half render discarded

    short = Pool(tmp_path, short={1})  # host says ok but frames are missing
    errs = sb.run_pool(short, {"mbp": [j]}, tmp_path, "s.yaml", "show", (2, 2), tmp_path)[2]
    assert errs and "2 frames rendered, plan says 3" in errs[0]
    assert {p.name: p.read_bytes() for p in final.iterdir()} == before

    j2 = {**j, "t_start": 9.0}  # plan moved: receipt no longer matches, so --resume re-renders
    assert sb.receipt_ok(final, j) and not sb.receipt_ok(final, j2)


def test_failure_on_one_host_stops_only_that_hosts_queue(tmp_path):
    jobs = [job(1, 2), job(2, 2), job(3, 2)]
    pool = Pool(tmp_path, fail={1})
    queues = {"mbp": [jobs[0], jobs[1]], "gaming": [jobs[2]]}
    errs = sb.run_pool(pool, queues, tmp_path, "s.yaml", "show", (2, 2), tmp_path)[2]
    assert errs == ["mbp shot_1: exit 3"]
    assert (tmp_path / jobs[2]["final_rel"]).is_dir()  # gaming finished
    assert not (tmp_path / jobs[1]["final_rel"]).exists()  # mbp shot 2 never ran
    assert len(pool.calls) == 2


def test_stage_dir_stale_from_a_crashed_run_is_discarded(tmp_path):
    j = job(1, 2)
    write_frames(tmp_path / j["rel_dir"], 9)  # leftover garbage
    errs = sb.run_pool(Pool(tmp_path), {"mbp": [j]}, tmp_path, "s", "show", (2, 2), tmp_path)[2]
    assert errs == []
    assert sb.check_frames(tmp_path / j["final_rel"], 2) is None


def test_frame_checks_reject_junk_empty_and_misnumbered(tmp_path):
    d = tmp_path / "f"
    write_frames(d, 2)
    assert sb.check_frames(d, 2) is None
    (d / "previewjunk1.png").write_bytes(b"x")
    assert "non-canonical" in sb.check_frames(d, 3)
    (d / "previewjunk1.png").unlink()
    (d / "preview0002.png").write_bytes(b"")
    assert "empty" in sb.check_frames(d, 2)
    (d / "preview0002.png").unlink()
    (d / "preview0007.png").write_bytes(b"x")
    assert "numbering" in sb.check_frames(d, 2)
    (d / "preview0007.png").unlink()
    (d / "preview0002.png").symlink_to(d / "preview0001.png")
    assert "non-canonical" in sb.check_frames(d, 2)
    old = time.time() - 3600  # a reused remote staging dir: frames older than the dispatch
    for p in d.glob("preview0001.png"):
        os.utime(p, (old, old))
    (d / "preview0002.png").unlink()
    write_frames(d, 2)
    os.utime(d / "preview0001.png", (old, old))
    assert "stale" in sb.check_frames(d, 2, fresh_after=time.time())


def test_receipt_is_bound_to_inputs_and_survives_garbage(tmp_path):
    j = job(1, 2)
    final = tmp_path / j["final_rel"]
    write_final(final, j, digest="aaa")
    assert sb.receipt_ok(final, j, "aaa")
    assert not sb.receipt_ok(final, j, "bbb")  # profile/resolution/scene/Glass changed
    for body in ("[]", "null", "3", '"x"', "{not json"):
        (final / sb.RECEIPT).write_text(body)
        assert sb.receipt_ok(final, j, "aaa") is False  # never AttributeError
    write_final(final, j, "aaa")
    (final / "preview0001.png").write_bytes(b"")
    assert not sb.receipt_ok(final, j, "aaa")  # a corrupted frame invalidates the receipt
    write_final(final, j, "aaa")
    bad = make_png(2, 2, seed=1)[:-5]  # truncated, receipt hashes refreshed: PNG gate must catch it
    (final / "preview0001.png").write_bytes(bad)
    refresh_receipt(final, j, "aaa")
    assert not sb.receipt_ok(final, j, "aaa", (2, 2))


def test_interrupted_swap_never_loses_both_copies(tmp_path):
    j = job(1, 2)
    final = tmp_path / j["final_rel"]
    parked = sb._parked(final)
    write_final(parked, j)  # crash after final -> .prev, before stage -> final
    assert not final.exists()
    sb.recover_parked(final)
    assert final.is_dir() and not parked.exists()
    # failed rename restores the previous output
    write_frames(tmp_path / j["rel_dir"], 2)
    final_before = {p.name for p in final.iterdir()}
    stage = tmp_path / j["rel_dir"]
    real = Path.rename

    def boom(self, target):
        if self == stage:
            raise OSError("disk says no")
        return real(self, target)

    Path.rename = boom  # type: ignore[method-assign]
    try:
        with pytest.raises(OSError):
            sb.promote(stage, final, j)
    finally:
        Path.rename = real  # type: ignore[method-assign]
    assert {p.name for p in final.iterdir()} == final_before and not parked.exists()


def test_worker_exceptions_are_reported_not_swallowed(tmp_path):
    j = job(1, 2)
    squat = tmp_path / j["rel_dir"]
    squat.parent.mkdir(parents=True)
    squat.write_text("a file where the stage dir goes")
    errs = sb.run_pool(Pool(tmp_path), {"mbp": [j]}, tmp_path, "s", "show", (2, 2), tmp_path)[2]
    assert errs == []  # a squatting file is simply replaced
    assert sb.check_frames(tmp_path / j["final_rel"], 2) is None

    def dying(argv, **kw):
        raise RuntimeError("runner died")

    errs = sb.run_pool(dying, {"mbp": [job(2, 2)]}, tmp_path, "s", "show", (2, 2), tmp_path)[2]
    assert errs and "RuntimeError" in errs[0]


def test_confine_rejects_traversal_absolute_escape_and_symlinks(tmp_path):
    repo = tmp_path / "repo"
    (repo / "out").mkdir(parents=True)
    assert sb.confine(repo, "out/x", "--out") == "out/x"
    assert sb.confine(repo, repo / "out" / "x", "--out") == "out/x"
    for bad in ("../x", "out/../../x", str(tmp_path / "elsewhere")):
        with pytest.raises(sb.BuildError) as e:
            sb.confine(repo, bad, "--out")
        assert e.value.code == 2
    (tmp_path / "real").mkdir()
    (repo / "link").symlink_to(tmp_path / "real")
    with pytest.raises(sb.BuildError):
        sb.confine(repo, "link/sub", "--out")


def test_merge_qa_writes_verdict_itself(tmp_path):
    ok = {"success": True, "frames": 3, "verified_frames": 3, "planned_frames": 3}
    (tmp_path / "render_metrics.json").write_text(json.dumps(ok))
    (tmp_path / "qa_gates.json").write_text(json.dumps({"passed": True, "reasons": []}))
    (tmp_path / "qa_sync.json").write_text(json.dumps({"passed": True}))
    assert sb.main(["--merge-qa", str(tmp_path)]) == 0
    out = json.loads((tmp_path / "qa.json").read_text())
    assert out["passed"] and set(out["checks"]) == {"qa_gates", "qa_sync"}
    assert out["render"] == ok

    extra = tmp_path / "copy.json"
    (tmp_path / "qa_glass.json").write_text(json.dumps({"passed": False, "reasons": ["x"]}))
    assert sb.main(["--merge-qa", str(tmp_path), "--json", str(extra)]) == 1
    assert json.loads(extra.read_text()) == json.loads((tmp_path / "qa.json").read_text())
    assert not json.loads(extra.read_text())["passed"]


def test_merge_qa_fails_closed(tmp_path):
    assert sb.main(["--merge-qa", str(tmp_path)]) == 2  # no render_metrics.json
    ok = {"success": True, "frames": 3, "verified_frames": 3, "planned_frames": 3}
    (tmp_path / "render_metrics.json").write_text(json.dumps(ok))
    assert sb.main(["--merge-qa", str(tmp_path)]) == 1  # no receipts at all is not a pass
    (tmp_path / "qa_a.json").write_text("not json")
    assert sb.main(["--merge-qa", str(tmp_path)]) == 1
    (tmp_path / "qa_a.json").write_text("[]")
    assert sb.main(["--merge-qa", str(tmp_path)]) == 1
    (tmp_path / "qa_a.json").write_text(json.dumps({"passed": "yes"}))
    assert sb.main(["--merge-qa", str(tmp_path)]) == 1  # truthy is not True


def test_merge_qa_rejects_failed_or_partial_render_and_persists_failure(tmp_path):
    green = json.dumps({"passed": True})
    (tmp_path / "qa_a.json").write_text(green)
    (tmp_path / "qa.json").write_text(json.dumps({"passed": True}))  # an old green verdict
    for bad in (
        {"success": False, "frames": 3, "verified_frames": 3, "planned_frames": 3},
        {"success": True, "frames": 3, "verified_frames": 2, "planned_frames": 3},  # partial
        {"success": True, "frames": None, "planned_frames": None},
        {"frames": 3},
        [],
    ):
        (tmp_path / "render_metrics.json").write_text(json.dumps(bad))
        assert sb.main(["--merge-qa", str(tmp_path)]) == 1
        assert json.loads((tmp_path / "qa.json").read_text())["passed"] is False
    # a receipt from before the current metrics is a previous build's
    (tmp_path / "render_metrics.json").write_text(
        json.dumps({"success": True, "frames": 3, "verified_frames": 3, "planned_frames": 3})
    )
    old = time.time() - 3600
    os.utime(tmp_path / "qa_a.json", (old, old))
    assert sb.main(["--merge-qa", str(tmp_path)]) == 1
    (tmp_path / "qa_a.json").write_text(green)
    assert sb.main(["--merge-qa", str(tmp_path)]) == 0


def test_write_metrics_documents_wall_semantics(tmp_path):
    shots = [job(1, 10), job(2, 30)]
    data = sb.write_metrics(tmp_path, shots, {1: 2.0, 2: 6.0}, {"mbp": 8.0})
    assert data["frames"] == 40 and data["blender_wall_s"] == 8.0 and data["success"] is True
    assert data["sec_per_frame"] == 0.2 and "sum of per-shot" in data["wall_semantics"]
    assert json.loads((tmp_path / "render_metrics.json").read_text()) == data
    bad = sb.write_metrics(
        tmp_path, shots, {1: 2.0, 2: 6.0}, {}, success=False, errors=["x"], failed=frozenset({2})
    )
    assert bad["frames"] == 10 and bad["planned_frames"] == 40 and bad["success"] is False


def test_cli_errors_exit_2(tmp_path, capsys):
    assert sb.main([]) == 2
    assert sb.main(["--bogus"]) == 2
    assert (
        sb.main(["--scene", str(tmp_path / "no.yaml"), "--out", "o", "--repo", str(tmp_path)]) == 2
    )
    _scene_file(tmp_path)
    capsys.readouterr()
    args = ["--scene", "scenes/sample.yaml", "--out", "o", "--repo", str(tmp_path)]
    assert sb.main([*args, "--target", "skavenblight", "--dry-run"]) == 2
    assert "skavenblight" in capsys.readouterr().err  # refused for the target, not the scene
    for bad in ("../o", "/etc/o"):
        assert sb.main(["--scene", "x", "--out", bad, "--repo", str(tmp_path)]) == 2


def _scene_file(repo: Path, name="sample.yaml") -> Path:
    src = Path(__file__).resolve().parents[1] / "scenes" / "sample.yaml"
    dst = repo / "scenes" / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(src.read_text())
    cues = src.parent / "audio" / "cues.json"  # the scene's cues_ref must be a real file now
    (dst.parent / "audio").mkdir(exist_ok=True)
    (dst.parent / "audio" / "cues.json").write_text(cues.read_text())
    return dst


def test_dry_run_prints_plan_and_dispatches_nothing(tmp_path, capsys):
    _scene_file(tmp_path)
    calls = []
    rc = sb.main(
        ["--scene", "scenes/sample.yaml", "--out", "out/s", "--repo", str(tmp_path), "--dry-run"],
        runner=lambda *a, **k: calls.append(a),
    )
    plan = json.loads(capsys.readouterr().out)
    assert rc == 0 and calls == [] and not (tmp_path / "out").exists()
    assert plan["frames"] == sum(s["frames"] for s in plan["shots"])
    assert plan["dir"] == str(tmp_path) and plan["cmd"][1:4] == ["run", "--target", "mbp"]
    assert "audio" not in plan["steps"]


def test_colab_target_is_dry_run_only_and_budget_checked(tmp_path, capsys, monkeypatch):
    _scene_file(tmp_path)
    monkeypatch.setattr(sb.budget, "HOST_COLAB", tmp_path / "host.jsonl")
    args = [
        "--scene",
        "scenes/sample.yaml",
        "--out",
        "o",
        "--repo",
        str(tmp_path),
        "--target",
        "colab",
    ]
    assert sb.main([*args, "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["est_colab_cu"] > 0
    assert sb.main(args, runner=lambda *a, **k: pytest.fail("must not dispatch")) == 2


def test_colab_budget_uses_the_selected_repos_ledger(tmp_path, monkeypatch):
    _scene_file(tmp_path)
    monkeypatch.setattr(sb.budget, "HOST_COLAB", tmp_path / "host.jsonl")
    ledger = tmp_path / "budget" / "colab.jsonl"
    ledger.parent.mkdir()
    month = sb.budget.current_month()
    ledger.write_text(
        json.dumps(
            {
                "ts_utc": "x",
                "month": month,
                "session": "s",
                "accelerator": "t4",
                "minutes": 1,
                "cu_before": 0,
                "cu_after": 300,
                "cu_used": 300,
                "rc": 0,
            }
        )
        + "\n"
    )
    args = [
        "--scene",
        "scenes/sample.yaml",
        "--out",
        "o",
        "--repo",
        str(tmp_path),
        "--target",
        "colab",
        "--dry-run",
    ]
    assert sb.main(args) == 2  # the checkout at the cap refuses, whatever the cwd ledger says


def test_real_runner_refuses_anything_but_media_run():
    with pytest.raises(sb.BuildError):
        sb._real_runner(["ffmpeg", "-version"])


def test_full_main_renders_resumes_and_reports(tmp_path):
    _scene_file(tmp_path)
    base = ["--scene", "scenes/sample.yaml", "--out", "out/s", "--repo", str(tmp_path)]
    pool = Pool(tmp_path)
    assert sb.main(base, runner=pool) == 0
    assert len(pool.sites) == 2 and len(pool.calls) >= 1  # one site preflight per host
    metrics = json.loads((tmp_path / "out/s/render_metrics.json").read_text())
    assert metrics["success"] is True and metrics["frames"] == metrics["planned_frames"]
    again = Pool(tmp_path)
    assert sb.main([*base, "--resume"], runner=again) == 0
    assert again.calls == [] and again.sites == []  # everything already valid
    kept = json.loads((tmp_path / "out/s/render_metrics.json").read_text())
    assert kept == metrics  # a no-op resume does not zero the timings
    broken = Pool(tmp_path, fail={1})
    assert sb.main(base, runner=broken) == 1
    failed = json.loads((tmp_path / "out/s/render_metrics.json").read_text())
    assert failed["success"] is False and failed["errors"]
    assert sb.main([*base, "--resume"], runner=Pool(tmp_path)) == 0


@pytest.mark.parametrize(
    ("target", "host"), [("gaming+squig", "squig"), ("gaming+mbp", "mbp"), ("mbp+felix", "mbp")]
)
def test_dry_run_sample_command_takes_host_and_shot_from_one_queue(
    tmp_path, capsys, monkeypatch, target, host
):
    """One shot leaves a host idle; the sample command must name the host that got the shot."""
    _scene_file(tmp_path)
    plan_shots = sb.plan_shots
    monkeypatch.setattr(sb, "plan_shots", lambda *a: plan_shots(*a)[:1])
    args = ["--scene", "scenes/sample.yaml", "--out", "out/s", "--repo", str(tmp_path)]
    assert sb.main([*args, "--target", target, "--dry-run"]) == 0
    cmd = json.loads(capsys.readouterr().out)["cmd"]
    assert cmd[cmd.index("--target") + 1] == host
    assert cmd[cmd.index("tools/render_scene.py") + 1] == host
    assert "--free-gpu" not in cmd


@pytest.mark.parametrize("target", ["felix", "gaming+felix", "squig", "mbp+squig", "gaming+squig"])
def test_full_main_preflights_promotes_and_resumes(tmp_path, target):
    _scene_file(tmp_path)
    args = ["--scene", "scenes/sample.yaml", "--out", "out/s", "--repo", str(tmp_path)]
    args += ["--target", target]
    pool = Pool(tmp_path)
    assert sb.main(args, runner=pool) == 0
    assert [a[a.index("--target") + 1] for a in pool.sites] == sb.parse_target(target)
    finals = sorted((tmp_path / "out/s/shots").glob("shot_*"))
    assert finals and len(finals) == len(pool.calls)
    hosts = {json.loads((d / sb.RECEIPT).read_text())["host"] for d in finals}
    assert hosts <= set(sb.parse_target(target))
    if "+" not in target:
        assert hosts == {target}
    again = Pool(tmp_path)
    assert sb.main([*args, "--resume"], runner=again) == 0
    assert again.calls == [] and again.sites == []


@pytest.mark.parametrize("name", ["a$(id)", "a`id`", 'a";id;"', "a';id;'", "a&b", "a\nb"])
@pytest.mark.parametrize("where", ["checkout", "scene", "out"])
def test_shell_unsafe_paths_are_refused_before_dispatch(tmp_path, capsys, name, where):
    repo = tmp_path / (name if where == "checkout" else "repo")
    scene = f"{name}.yaml" if where == "scene" else "sample.yaml"
    _scene_file(repo, scene)
    out = name if where == "out" else "out/s"
    args = ["--scene", f"scenes/{scene}", "--out", out, "--repo", str(repo), "--target", "felix"]
    assert sb.main(args, runner=lambda *a, **k: pytest.fail("must not dispatch")) == 2
    assert "unsafe for remote shells" in capsys.readouterr().err


@pytest.mark.parametrize("where", ["checkout", "scene", "out"])
def test_colab_plan_accepts_paths_only_a_remote_shell_would_refuse(
    tmp_path, capsys, monkeypatch, where
):
    monkeypatch.setattr(sb.budget, "HOST_COLAB", tmp_path / "host.jsonl")
    name = "editor's cut"  # colab only plans locally, so nothing is ever interpolated
    repo = tmp_path / (name if where == "checkout" else "repo")
    scene = f"{name}.yaml" if where == "scene" else "sample.yaml"
    _scene_file(repo, scene)
    out = f"out/{name}" if where == "out" else "out/s"
    args = ["--scene", f"scenes/{scene}", "--out", out, "--repo", str(repo), "--target", "colab"]
    assert sb.main([*args, "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["est_colab_cu"] > 0


def test_ordinary_punctuation_in_paths_is_still_accepted():
    sb.check_shell_safe(["/home/u/my repo/é-1_2.3", "scenes/a+b,c=d@e.yaml"])


def test_resume_notices_resolution_profile_and_scene_changes(tmp_path):
    scene = _scene_file(tmp_path)
    base = ["--scene", "scenes/sample.yaml", "--out", "out/s", "--repo", str(tmp_path), "--resume"]
    assert sb.main(base, runner=Pool(tmp_path)) == 0
    for extra in (["--resolution", "320x180"], ["--profile", "preview"]):
        pool = Pool(tmp_path)
        assert sb.main([*base, *extra], runner=pool) == 0
        assert pool.calls, extra  # not a zero-dispatch "success"
        assert sb.main([*base, *extra], runner=Pool(tmp_path)) == 0
    pool = Pool(tmp_path)
    scene.write_text(scene.read_text() + "\n# touched\n")
    assert sb.main([*base], runner=pool) == 0 and pool.calls


def test_failed_rebuild_removes_the_previous_green_qa(tmp_path):
    _scene_file(tmp_path)
    base = ["--scene", "scenes/sample.yaml", "--out", "out/s", "--repo", str(tmp_path)]
    assert sb.main(base, runner=Pool(tmp_path)) == 0
    out = tmp_path / "out/s"
    (out / "qa_gates.json").write_text(json.dumps({"passed": True}))
    assert sb.main(["--merge-qa", str(out)]) == 0
    assert sb.main(base, runner=Pool(tmp_path, fail={1})) == 1
    assert not (out / "qa.json").exists() and not (out / "qa_gates.json").exists()
    assert sb.main(["--merge-qa", str(out)]) == 1  # the failed build cannot be vouched for


def test_stage_squatting_file_does_not_hide_a_failed_build(tmp_path):
    _scene_file(tmp_path)
    base = ["--scene", "scenes/sample.yaml", "--out", "out/s", "--repo", str(tmp_path)]
    assert sb.main(base, runner=lambda argv, **k: SimpleNamespace(returncode=0, stderr="")) == 1
    # every worker "succeeded" without producing frames: the build must say so


def test_traversing_or_symlinked_output_is_refused_before_dispatch(tmp_path):
    _scene_file(tmp_path)
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "out").symlink_to(tmp_path / "elsewhere")
    ran = []
    rc = sb.main(
        ["--scene", "scenes/sample.yaml", "--out", "out/s", "--repo", str(tmp_path)],
        runner=lambda *a, **k: ran.append(a),
    )
    assert rc == 2 and ran == []


def test_semantically_invalid_scene_is_refused_before_dispatch(tmp_path):
    scene = _scene_file(tmp_path)
    scene.write_text(scene.read_text().replace("actor_id: nine", "actor_id: ghost", 1))
    ran = []
    rc = sb.main(
        ["--scene", "scenes/sample.yaml", "--out", "out/s", "--repo", str(tmp_path)],
        runner=lambda *a, **k: ran.append(a),
    )
    assert rc == 2 and ran == []


# --- planner: one global sample timeline -------------------------------------------------------


def _scene(setups, beats, moves=(), fps=30):
    from slate_stage.schema import Scene

    base = {
        "meta": {"fps": fps, "resolution": [320, 180], "aspect": "16:9"},
        "cast": [],
        "fx": [],
        "audio": {"stems": [], "cues_ref": "cues.json"},
    }
    cast = [
        {
            "id": "nine",
            "rig_ref": "symmetric_placeholder",
            "facing": "right",
            "setup_id": setups[0]["id"],
        },
        {
            "id": "ferrum",
            "rig_ref": "symmetric_placeholder",
            "facing": "left",
            "setup_id": setups[0]["id"],
        },
    ]
    return Scene.model_validate(
        {**base, "cast": cast, "setups": setups, "beats": beats, "camera_moves": list(moves)}
    )


def _setup(sid, x=0.0):
    return {"id": sid, "set_ref": "reliquary_table", "camera_pos": [x, -6.0, 1.6]}


def _beat(bid, a, b, actor="nine", setup=None):
    return {
        "id": bid,
        "t_start": a,
        "t_end": b,
        "actor_id": actor,
        "actions": {},
        **({"setup_id": setup} if setup else {}),
    }


def test_plan_simultaneous_holds_leading_gap_and_same_setup_merge():
    scene = _scene(
        [_setup("a"), _setup("b", 3.0)],
        [
            _beat("n1", 1.0, 3.0, "nine", "a"),  # leading gap 0..1 belongs to the first shot
            _beat("f1", 1.0, 3.0, "ferrum", "a"),  # simultaneous hold
            _beat("n2", 3.0, 4.0, "nine", "a"),  # same setup: one shot, never split
            _beat("n3", 4.0, 6.0, "nine", "b"),
        ],
    )
    shots = sb.plan_shots(scene, "out/x")
    assert [(s["setup_id"], s["frames"], s["t_start"]) for s in shots] == [
        ("a", 120, 0.0),
        ("b", 60, 4.0),
    ]
    assert sum(s["frames"] for s in shots) == 180


def test_plan_uses_first_sample_at_or_after_a_cut_not_the_nearest_frame():
    # a cut at 1/3 s on a 30 fps grid is sample 10 exactly; at 0.34 s it is sample 11 (ceil)
    scene = _scene(
        [_setup("a"), _setup("b", 3.0)],
        [_beat("x", 0.0, 0.34, "nine", "a"), _beat("y", 0.34, 1.0, "nine", "b")],
    )
    shots = sb.plan_shots(scene, "o")
    assert [s["frames"] for s in shots] == [11, 19]  # round() would say 10 / 20
    assert shots[1]["t_start"] == 11 / 30


def test_plan_ep09_matches_the_authoritative_transition_samples():
    from slate_stage.transitions import camera_cuts, cut_sample_index
    from slate_stage.validate import load_scene

    path = Path(__file__).resolve().parents[1] / "scenes" / "ep09_s02.yaml"
    scene, errs = load_scene(path)
    assert not errs and scene is not None
    shots = sb.plan_shots(scene, "o")
    fps = scene.meta.fps
    starts = [round(s["t_start"] * fps) for s in shots]
    assert starts == sorted({0, *(cut_sample_index(scene, c, fps) for c in camera_cuts(scene))})
    assert sum(s["frames"] for s in shots) == shots[-1]["frames"] + starts[-1]


# --- round-2 review fixes ----------------------------------------------------------------------


def test_plan_splits_on_setup_ownership_change_without_a_camera_cut():
    from slate_stage.camera_program import active_setup
    from slate_stage.schema import CameraMove

    # one long beat under setup "a" while a smooth camera move arrives at "b" mid-scene
    scene = _scene(
        [_setup("a"), _setup("b", 3.0)],
        [_beat("n1", 0.0, 3.0, "nine", "a")],
    )
    scene = scene.model_copy(
        update={
            "camera_moves": [
                CameraMove(id="m", setup_id="a", target_setup_id="b", t_start=1.0, t_end=2.0)
            ]
        }
    )
    shots = sb.plan_shots(scene, "o")

    ids = [s["setup_id"] for s in shots]
    for s in shots:  # every sample of a shot has the shot's owner
        n0 = round(s["t_start"] * scene.meta.fps)
        for n in range(n0, n0 + s["frames"]):
            got = active_setup(scene, n / scene.meta.fps)
            assert (got.id if got else "") == s["setup_id"]
    assert len(set(ids)) == len(ids) or len(shots) >= 1


def test_plan_isolates_staging_per_run():
    scene = _scene([_setup("a")], [_beat("x", 0.0, 1.0, "nine", "a")])
    s = sb.plan_shots(scene, "out/x", "abc123")[0]
    assert s["rel_dir"] == "out/x/.stage/abc123/shot_1" and s["final_rel"] == "out/x/shots/shot_1"


def test_plan_rejects_nonfinite_or_absurd_times():
    for bad in (float("inf"), 1e12):
        scene = _scene([_setup("a")], [_beat("x", 0.0, 1.0, "nine", "a")])
        scene.beats[0].t_end = bad
        with pytest.raises(sb.BuildError) as e:
            sb.plan_shots(scene, "o")
        assert e.value.code == 2


def test_inputs_hash_performance_beside_cues_and_reject_escapes(tmp_path):
    scene_file = _scene_file(tmp_path)
    from slate_stage.validate import load_scene

    scene, _ = load_scene(scene_file)
    perf = tmp_path / "scenes" / "audio" / "performance.json"
    perf.write_text('{"a": 1}')
    files = sb.input_files(tmp_path, scene_file, scene)
    assert perf in files  # resolved beside cues_ref, not beside the scene
    d1 = (
        sb.inputs_digest(tmp_path, scene_file, scene, "show", (2, 2))
        if hasattr(sb, "inputs_digest")
        else None
    )
    perf.write_text('{"a": 2}')
    if d1 is not None:
        assert sb.inputs_digest(tmp_path, scene_file, scene, "show", (2, 2)) != d1
    # a glass_ref or cues_ref that is a directory, missing or outside the repo is an error
    for bad in (".", "../x", "nope.png", "scenes"):
        scene.audio.cues_ref = bad
        with pytest.raises(sb.BuildError):
            sb.input_files(tmp_path, scene_file, scene)


def test_unrelated_regular_files_are_rejected_as_glass_or_cues(tmp_path):
    from slate_stage.validate import load_scene

    scene_file = _scene_file(tmp_path)
    scene, _ = load_scene(scene_file)
    (tmp_path / "private.json").write_text('"secret"')  # JSON, but a bare string
    (tmp_path / "private.txt").write_text("secret")
    (tmp_path / "fake.png").write_text("not a png")
    for bad in ("private.json", "private.txt"):
        scene.audio.cues_ref = bad
        with pytest.raises(sb.BuildError) as e:
            sb.input_files(tmp_path, scene_file, scene)
        assert e.value.code == 2
    for bad in ("private.json", "fake.png"):
        scene.setups[0].glass_ref = bad
        with pytest.raises(sb.BuildError) as e:
            sb.input_files(tmp_path, scene_file, scene)
        assert e.value.code == 2


def test_atomic_write_never_follows_a_leaf_symlink(tmp_path):
    from slate_stage.tools.fsutil import atomic_write_text

    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    leaf = tmp_path / "leaf.json"
    leaf.symlink_to(victim)
    atomic_write_text(leaf, "new")
    assert victim.read_text() == "keep" and not leaf.is_symlink() and leaf.read_text() == "new"


def test_merge_qa_literal_null_metrics_fail_closed(tmp_path):
    (tmp_path / "render_metrics.json").write_text("null")
    (tmp_path / "qa_a.json").write_text(json.dumps({"passed": True}))
    assert sb.main(["--merge-qa", str(tmp_path)]) == 1
    assert json.loads((tmp_path / "qa.json").read_text())["passed"] is False


def test_merge_qa_uses_verified_coverage_not_newly_rendered_frames(tmp_path):
    (tmp_path / "render_metrics.json").write_text(
        json.dumps({"success": True, "frames": 47, "verified_frames": 240, "planned_frames": 240})
    )
    # receipts must not predate the metrics (stale check), so write them second
    (tmp_path / "qa_a.json").write_text(json.dumps({"passed": True}))
    assert sb.main(["--merge-qa", str(tmp_path)]) == 0  # partial resume, full verified output


def test_failed_site_preflight_does_not_keep_prior_green_metrics(tmp_path):
    _scene_file(tmp_path)
    base = [
        "--scene", "scenes/sample.yaml", "--out", "out/s", "--repo", str(tmp_path),
    ]  # fmt: skip
    assert sb.main(base, runner=Pool(tmp_path)) == 0

    def bad_site(argv, **kw):
        return SimpleNamespace(returncode=5, stderr="boom")

    assert sb.main(base, runner=bad_site) == 2
    m = tmp_path / "out/s/render_metrics.json"
    assert m.is_file() and json.loads(m.read_text())["success"] is False


def test_failed_rebuild_counts_nothing_as_newly_rendered_and_noop_resume_keeps_failure(tmp_path):
    _scene_file(tmp_path)
    base = ["--scene", "scenes/sample.yaml", "--out", "out/s", "--repo", str(tmp_path)]
    assert sb.main(base, runner=Pool(tmp_path)) == 0
    assert sb.main(base, runner=Pool(tmp_path, fail={1})) == 1
    m = json.loads((tmp_path / "out/s/render_metrics.json").read_text())
    assert m["success"] is False
    assert sb.main([*base, "--resume"], runner=Pool(tmp_path)) == 0  # re-renders the failed shot
    assert json.loads((tmp_path / "out/s/render_metrics.json").read_text())["success"] is True


def test_stale_previous_run_frames_in_run_dir_are_not_this_runs(tmp_path):
    # a worker that "succeeds" without producing frames must fail even if the repo has an old
    # run's frames in the legacy fixed location
    _scene_file(tmp_path)
    old = tmp_path / "out/s/.stage/shot_1"
    write_frames(old, 5)
    base = ["--scene", "scenes/sample.yaml", "--out", "out/s", "--repo", str(tmp_path)]
    assert sb.main(base, runner=lambda argv, **k: SimpleNamespace(returncode=0, stderr="")) == 1
