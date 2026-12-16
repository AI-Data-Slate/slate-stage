"""dispatch: LPT balancing, media-run argv, return-not-raise exits, bit-exact --start."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from slate_stage.tools import dispatch

SPF = {"mbp": 0.23, "gaming": 0.34}


def job(shot: int, frames: int, t: float = 0.0) -> dispatch.Job:
    return {"shot": shot, "frames": frames, "t_start": t, "rel_dir": f"out/shot_{shot}"}


def test_lpt_balances_by_host_weight():
    jobs = [job(1, 40), job(2, 323), job(3, 330), job(4, 62), job(5, 397)]
    q = dispatch.lpt_assign(jobs, ["mbp", "gaming"], SPF)
    assert [j["shot"] for j in q["mbp"]] == [5, 2]
    assert [j["shot"] for j in q["gaming"]] == [3, 4, 1]


def test_lpt_favours_the_faster_host():
    q = dispatch.lpt_assign([job(i, 100) for i in range(1, 7)], ["mbp", "gaming"], SPF)
    assert len(q["mbp"]) > len(q["gaming"])


def test_lpt_never_splits_a_shots_jobs():
    jobs = [
        {**job(1, 100), "rel_dir": "a"}, {**job(1, 100), "rel_dir": "b"},
        job(2, 150), job(3, 90),
    ]  # fmt: skip
    q = dispatch.lpt_assign(jobs, ["mbp", "gaming"], SPF)
    homes = {h: {j["shot"] for j in js} for h, js in q.items()}
    assert not homes["mbp"] & homes["gaming"]
    host = next(h for h, s in homes.items() if 1 in s)
    assert [j["rel_dir"] for j in q[host] if j["shot"] == 1] == ["a", "b"]


def test_lpt_tie_goes_to_first_listed_host():
    spf = {"mbp": 0.25, "gaming": 0.25}
    assert dispatch.lpt_assign([job(1, 10)], ["gaming", "mbp"], spf)["gaming"]
    assert dispatch.lpt_assign([job(1, 10)], ["mbp", "gaming"], spf)["mbp"]


def test_media_argv_exact():
    argv = dispatch.media_argv(
        "gaming", Path("/repo"), "--free-gpu", "--force-pull", cmd=["python", "x.py"],
        media_run="/lab/bin/media-run",
    )  # fmt: skip
    assert argv == [
        "/lab/bin/media-run", "run", "--target", "gaming", "--dir", "/repo",
        "--free-gpu", "--force-pull", "--", "python", "x.py",
    ]  # fmt: skip


def test_render_flags_free_gpu_only_on_gaming_and_force_pull_always():
    j = job(1, 5)
    g = dispatch.render_flags("gaming", j, env=["A=1"], sync=["tools"])
    m = dispatch.render_flags("mbp", j, env=["A=1"], sync=["tools"])
    assert g == ["--free-gpu", "--env", "A=1", "--sync", "tools", "--pull", "out/shot_1",
                 "--force-pull"]  # fmt: skip
    assert "--free-gpu" not in m
    assert m[-3:] == ["--pull", "out/shot_1", "--force-pull"]


def test_dispatch_host_runs_in_order_and_returns_nonzero_rc():
    seen = []

    def runner(argv):
        seen.append(argv)
        return SimpleNamespace(returncode=7 if argv == ["j2"] else 0)

    queue = [job(1, 1), job(2, 1), job(3, 1)]
    rc, failed, wall = dispatch.dispatch_host(runner, "mbp", queue, lambda h, j: [f"j{j['shot']}"])
    assert (rc, failed["shot"]) == (7, 2)  # returned, not raised
    assert seen == [["j1"], ["j2"]]  # job 3 never ran
    assert wall >= 0


def test_dispatch_host_all_ok():
    rc, failed, _ = dispatch.dispatch_host(
        lambda argv: SimpleNamespace(returncode=0), "mbp", [job(1, 1)], lambda h, j: ["x"]
    )
    assert (rc, failed) == (0, None)


def test_start_of_is_repr_verbatim():
    t = 407 / 30 + 0.1
    assert dispatch.start_of(job(1, 1, t)) == repr(t)
    assert float(dispatch.start_of(job(1, 1, t))) == t
