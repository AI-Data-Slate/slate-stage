"""slate_stage.budget: USD cap, Colab CU month cap, media-run row schema."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from slate_stage import budget as b

JUNE = datetime(2026, 6, 15, tzinfo=UTC)


def test_caps_are_the_briefed_values():
    assert b.USD_CAP == 30.0 and b.CU_MONTH_CAP == 300.0
    assert b.LEDGER.parts[-2:] == ("budget", "ledger.jsonl")
    assert b.COLAB.parts[-2:] == ("budget", "colab.jsonl")


def test_usd_records_and_sums(tmp_path):
    p = tmp_path / "ledger.jsonl"
    b.record_usd("textures", 12.5, p)
    b.record_usd("hdri", 7.5, p)
    assert b.usd_spent(p) == 20.0 and b.usd_remaining(p) == 10.0
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    assert [r["item"] for r in rows] == ["textures", "hdri"]


def test_usd_exactly_at_cap_ok_over_cap_refused_and_unwritten(tmp_path):
    p = tmp_path / "l.jsonl"
    b.record_usd("a", 30.0, p)
    before = p.read_text()
    with pytest.raises(b.BudgetError, match="exceeds"):
        b.record_usd("b", 0.01, p)
    assert p.read_text() == before


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), "x", None])
def test_usd_rejects_bad_amounts(tmp_path, bad):
    with pytest.raises(b.BudgetError):
        b.record_usd("a", bad, tmp_path / "l.jsonl")
    assert not (tmp_path / "l.jsonl").exists()


def test_usd_requires_item(tmp_path):
    with pytest.raises(b.BudgetError):
        b.record_usd("  ", 1, tmp_path / "l.jsonl")


def test_ledger_skips_garbage_lines(tmp_path):
    p = tmp_path / "l.jsonl"
    p.write_text('not json\n[1]\n{"usd": "x"}\n{"usd": -3}\n{"usd": 2.5}\n')
    assert b.usd_spent(p) == 2.5


def test_colab_month_used_only_counts_month(tmp_path):
    p = tmp_path / "c.jsonl"
    rows = [
        {"ts": "2026-06-01T00:00:00Z", "cu_used": 10.5},
        {"ts": "2026-06-30T23:59:59Z", "cu_used": 4.5},
        {"ts": "2026-05-31T23:59:59Z", "cu_used": 100},
        {"month": "2026-06", "cu_used": 1},
        {"ts": "2026-06-02T00:00:00Z", "cu_used": -5},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\nbroken\n")
    assert b.colab_month_used(p, "2026-06") == 16.0
    assert b.colab_month_used(tmp_path / "missing.jsonl", "2026-06") == 0.0


def test_check_colab_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "_now", lambda: JUNE)
    p = tmp_path / "c.jsonl"
    p.write_text(json.dumps({"ts": "2026-06-02T00:00:00Z", "cu_used": 250}) + "\n")
    assert b.check_colab(50, p) == 0.0
    with pytest.raises(b.BudgetError, match="exceeds"):
        b.check_colab(50.01, p)
    p.write_text(json.dumps({"ts": "2026-06-02T00:00:00Z", "cu_used": 300}) + "\n")
    with pytest.raises(b.BudgetError, match="cap reached"):
        b.check_colab(0, p)


def test_record_colab_matches_media_run_row_schema(tmp_path):
    p = tmp_path / "c.jsonl"
    row = b.record_colab(
        session="s1",
        gpu="L4",
        cu_used=1.25,
        cu_source="estimated",
        minutes=15.0,
        script="tools/colab_render.py",
        rc=0,
        path=p,
        now=JUNE,
    )
    assert set(row) == {"ts", "session", "gpu", "cu_used", "cu_source", "minutes", "script", "rc"}
    assert row["ts"] == "2026-06-15T00:00:00Z"
    assert json.loads(p.read_text()) == row
    assert b.colab_month_used(p, "2026-06") == 1.25


def test_record_colab_refuses_zero_and_unknown_source(tmp_path):
    p = tmp_path / "c.jsonl"
    kw = dict(session="s", gpu="L4", minutes=1, script="x.py", rc=0, path=p)
    with pytest.raises(b.BudgetError, match="0.0"):
        b.record_colab(cu_used=0.0, cu_source="estimated", **kw)
    with pytest.raises(b.BudgetError, match="cu_source"):
        b.record_colab(cu_used=1.0, cu_source="guess", **kw)
    with pytest.raises(b.BudgetError, match="cu_source"):
        b.record_colab(cu_used=1.0, cu_source="none", **kw)
    assert not p.exists()


def test_cli(tmp_path, capsys):
    base = ["--ledger", str(tmp_path / "l.jsonl"), "--colab-ledger", str(tmp_path / "c.jsonl")]
    assert b.main(base + ["usd", "tex", "5"]) == 0
    assert b.main(base + ["usd", "tex", "26"]) == 1
    assert b.main(base + ["check-colab", "10"]) == 0
    assert b.main(base + ["check-colab", "301"]) == 1
    capsys.readouterr()
    assert b.main(base + ["status"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["usd"]["spent"] == 5.0 and st["colab_cu"]["cap"] == 300.0
    assert b.main(base + ["bogus"]) == 2
