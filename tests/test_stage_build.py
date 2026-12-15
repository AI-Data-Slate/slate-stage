"""stage_build: argv, atomic staging, failed-shot recovery, --resume, --merge-qa, colab dry-run."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from slate_stage.tools import stage_build as sb


def job(shot=1, frames=3, t=1.5, out="out/x") -> sb.StageJob:
    return {
        "shot": shot, "frames": frames, "t_start": t, "beat_id": f"b{shot}", "setup_id": "s",
        "rel_dir": f"{out}/.stage/shot_{shot}", "final_rel": f"{out}/shots/shot_{shot}",
    }  # fmt: skip


def write_frames(d: Path, n: int) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for i in range(1, n + 1):
        (d / f"preview{i:04d}.png").write_bytes(b"png")


class Pool:
    """Fake media-run: parses the render job out of argv and writes frames into the repo."""

    def __init__(self, repo: Path, fail: set[int] = frozenset(), short: set[int] = frozenset()):
        self.repo, self.fail, self.short, self.calls = repo, set(fail), set(short), []

    def __call__(self, argv, **kw):
        self.calls.append(argv)
        target = argv[argv.index("--target") + 1]
        rel = argv[argv.index("--pull") + 1]
        shot = int(rel.rsplit("_", 1)[1])
        frames = int(argv[argv.index("--frames") + 1])
        if shot in self.fail:
            write_frames(self.repo / rel, 1)  # half a render left behind
            return SimpleNamespace(returncode=3)
        write_frames(self.repo / rel, frames - 1 if shot in self.short else frames)
        assert target in sb.HOSTS
        return SimpleNamespace(returncode=0)


def test_job_argv_is_the_exact_media_run_line(tmp_path):
    argv = sb.job_argv("gaming", job(), tmp_path, "scenes/a.yaml", "show", (1080, 1920),
                       media_run="/lab/bin/media-run")  # fmt: skip
    head = ["/lab/bin/media-run", "run", "--target", "gaming", "--dir", str(tmp_path),
            "--free-gpu"]  # fmt: skip
    assert argv[: len(head)] == head
    i = argv.index("--")
    assert argv[i - 3 : i] == ["--pull", "out/x/.stage/shot_1", "--force-pull"]
    assert argv[i + 1 :] == [
        "python", "tools/render_scene.py", "gaming", "scenes/a.yaml", "out/x/.stage/shot_1",
        "--start", "1.5", "--frames", "3", "--profile", "show", "--resolution", "1080x1920",
    ]  # fmt: skip
    assert "--free-gpu" not in sb.job_argv("mbp", job(), tmp_path, "s.yaml", "show", (2, 2))


def test_parse_target_and_resolution():
    assert sb.parse_target("mbp+gaming") == ["mbp", "gaming"]
    assert sb.parse_target("colab") == ["colab"]
    for bad in ("", "felix", "mbp+mbp", "mbp+colab"):
        with pytest.raises(sb.BuildError) as e:
            sb.parse_target(bad)
        assert e.value.code == 2
    assert sb.parse_resolution("852x712", (1, 1)) == (852, 712)
    assert sb.parse_resolution(None, (7, 9)) == (7, 9)
    with pytest.raises(sb.BuildError):
        sb.parse_resolution("big", (1, 1))


def test_pool_promotes_every_shot_atomically(tmp_path):
    jobs = [job(1, 3), job(2, 2), job(3, 4)]
    queues = {"mbp": [jobs[0], jobs[2]], "gaming": [jobs[1]]}
    errors = sb.run_pool(Pool(tmp_path), queues, tmp_path, "s.yaml", "show", (2, 2), tmp_path)[2]
    assert errors == []
    for j in jobs:
        final = tmp_path / j["final_rel"]
        assert sb._count_frames(final) == j["frames"] and sb.receipt_ok(final, j)
        assert not (tmp_path / j["rel_dir"]).exists()


def test_failed_shot_recovery_preserves_prior_valid_output(tmp_path):
    """A failed re-render must leave the earlier valid shot untouched, and --resume heals it."""
    j = job(1, 3)
    final = tmp_path / j["final_rel"]
    write_frames(final, 3)
    (final / "preview0001.png").write_bytes(b"GOOD")
    (final / sb.RECEIPT).write_text(json.dumps({"frames": 3, "start": "1.5"}))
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
    assert (
        sb.run_pool(Pool(tmp_path), {"mbp": [j]}, tmp_path, "s", "show", (2, 2), tmp_path)[2] == []
    )
    assert sb._count_frames(tmp_path / j["final_rel"]) == 2


def test_merge_qa_writes_verdict_itself(tmp_path):
    (tmp_path / "render_metrics.json").write_text(json.dumps({"frames": 3}))
    (tmp_path / "qa_gates.json").write_text(json.dumps({"passed": True, "reasons": []}))
    (tmp_path / "qa_sync.json").write_text(json.dumps({"passed": True}))
    assert sb.main(["--merge-qa", str(tmp_path)]) == 0
    out = json.loads((tmp_path / "qa.json").read_text())
    assert out["passed"] and set(out["checks"]) == {"qa_gates", "qa_sync"}
    assert out["render"] == {"frames": 3}

    extra = tmp_path / "copy.json"
    (tmp_path / "qa_glass.json").write_text(json.dumps({"passed": False, "reasons": ["x"]}))
    assert sb.main(["--merge-qa", str(tmp_path), "--json", str(extra)]) == 1
    assert json.loads(extra.read_text()) == json.loads((tmp_path / "qa.json").read_text())
    assert not json.loads(extra.read_text())["passed"]


def test_merge_qa_fails_closed(tmp_path):
    assert sb.main(["--merge-qa", str(tmp_path)]) == 2  # no render_metrics.json
    (tmp_path / "render_metrics.json").write_text("{}")
    assert sb.main(["--merge-qa", str(tmp_path)]) == 1  # no receipts at all is not a pass
    (tmp_path / "qa_a.json").write_text("not json")
    assert sb.main(["--merge-qa", str(tmp_path)]) == 1
    (tmp_path / "qa_a.json").write_text("[]")
    assert sb.main(["--merge-qa", str(tmp_path)]) == 1
    (tmp_path / "qa_a.json").write_text(json.dumps({"passed": "yes"}))
    assert sb.main(["--merge-qa", str(tmp_path)]) == 1  # truthy is not True


def test_write_metrics_documents_wall_semantics(tmp_path):
    shots = [job(1, 10), job(2, 30)]
    data = sb.write_metrics(tmp_path, shots, {1: 2.0, 2: 6.0}, {"mbp": 8.0})
    assert data["frames"] == 40 and data["blender_wall_s"] == 8.0
    assert data["sec_per_frame"] == 0.2 and "sum of per-shot" in data["wall_semantics"]
    assert json.loads((tmp_path / "render_metrics.json").read_text()) == data


def test_cli_errors_exit_2(tmp_path, capsys):
    assert sb.main([]) == 2
    assert sb.main(["--bogus"]) == 2
    assert (
        sb.main(["--scene", str(tmp_path / "no.yaml"), "--out", "o", "--repo", str(tmp_path)]) == 2
    )
    assert sb.main(["--scene", "x", "--out", "o", "--target", "felix"]) == 2


def _scene_file(repo: Path) -> Path:
    src = Path(__file__).resolve().parents[1] / "scenes" / "sample.yaml"
    dst = repo / "scenes" / "sample.yaml"
    dst.parent.mkdir(parents=True)
    dst.write_text(src.read_text())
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


def test_colab_target_is_dry_run_only_and_budget_checked(tmp_path, capsys, monkeypatch):
    _scene_file(tmp_path)
    monkeypatch.setattr(sb.budget, "HOST_COLAB", tmp_path / "host.jsonl")
    monkeypatch.setattr(sb.budget, "COLAB", tmp_path / "colab.jsonl")
    args = ["--scene", "scenes/sample.yaml", "--out", "o", "--repo", str(tmp_path),
            "--target", "colab"]  # fmt: skip
    assert sb.main([*args, "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["est_colab_cu"] > 0
    assert sb.main(args, runner=lambda *a, **k: pytest.fail("must not dispatch")) == 2


def test_real_runner_refuses_anything_but_media_run():
    with pytest.raises(sb.BuildError):
        sb._real_runner(["ffmpeg", "-version"])


def test_full_main_renders_resumes_and_reports(tmp_path):
    _scene_file(tmp_path)
    base = ["--scene", "scenes/sample.yaml", "--out", "out/s", "--repo", str(tmp_path)]
    pool = Pool(tmp_path)
    assert sb.main(base, runner=pool) == 0
    n = len(pool.calls)
    assert n >= 1 and (tmp_path / "out/s/render_metrics.json").is_file()
    again = Pool(tmp_path)
    assert sb.main([*base, "--resume"], runner=again) == 0
    assert again.calls == []  # everything already valid
    assert len(Pool(tmp_path, fail={1}).calls) == 0
    broken = Pool(tmp_path, fail={1})
    assert sb.main(base, runner=broken) == 1
    assert sb.main([*base, "--resume"], runner=Pool(tmp_path)) == 0


def test_plan_shots_tile_the_timeline_across_beat_gaps():
    beats = [
        SimpleNamespace(id="a", setup_id="s", t_start=0.0, t_end=1.0),
        SimpleNamespace(id="b", setup_id="s", t_start=2.0, t_end=3.0),  # 1 s gap before b
        SimpleNamespace(id="c", setup_id="s", t_start=3.0, t_end=3.5),
    ]
    scene = SimpleNamespace(beats=beats, meta=SimpleNamespace(fps=30))
    shots = sb.plan_shots(scene, "out/x")
    assert [s["frames"] for s in shots] == [60, 30, 15]
    assert sum(s["frames"] for s in shots) == round(3.5 * 30)
    assert [s["t_start"] for s in shots] == [0.0, 2.0, 3.0]
