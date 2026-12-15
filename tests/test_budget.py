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
    assert [r["category"] for r in rows] == ["textures", "hdri"]
    assert set(rows[0]) == {"ts_utc", "category", "provider", "usd", "note"}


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


@pytest.fixture(autouse=True)
def _isolated_host_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "HOST_COLAB", tmp_path / "no-host.jsonl")


@pytest.mark.parametrize("text", ["not json\n", "[1]\n", '{"usd": "x"}\n', '{"usd": -3}\n'])
def test_unreadable_or_bad_ledger_fails_closed(tmp_path, text):
    p = tmp_path / "l.jsonl"
    p.write_text(text)
    with pytest.raises(b.BudgetError):
        b.usd_spent(p)
    with pytest.raises(b.BudgetError):
        b.record_usd("a", 1, p)
    assert p.read_text() == text


def test_directory_as_ledger_fails_closed(tmp_path):
    with pytest.raises(b.BudgetError, match="unreadable"):
        b.art_usd(tmp_path)


def test_concurrent_spends_are_serialised(tmp_path):
    import threading

    p = tmp_path / "l.jsonl"
    results = []

    def spend():
        try:
            b.append_art(category="c", provider="p", usd=20, path=p)
            results.append("ok")
        except b.BudgetError:
            results.append("refused")

    threads = [threading.Thread(target=spend) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count("ok") == 1 and b.art_usd(p) == 20.0


def test_check_art_projects_and_refuses(tmp_path):
    p = tmp_path / "l.jsonl"
    b.append_art(category="c", provider="p", usd=25, note="n", path=p)
    assert b.check_art(5, path=p) == 30.0
    with pytest.raises(b.BudgetError, match="exceeds"):
        b.check_art(5.01, path=p)


def test_check_colab_uses_max_of_checkout_and_host(tmp_path):
    local, host = tmp_path / "c.jsonl", tmp_path / "h.jsonl"
    host.write_text(json.dumps({"ts_utc": "2026-06-02T00:00:00Z", "cu_used": 299}) + "\n")
    assert b.check_colab("2026-06", 1, path=local, host_path=host) == 300.0
    with pytest.raises(b.BudgetError, match="exceeds"):
        b.check_colab("2026-06", 2, path=local, host_path=host)
    local.write_text(json.dumps({"ts_utc": "2026-06-02T00:00:00Z", "cu_used": 100}) + "\n")
    assert b.check_colab("2026-06", 1, path=local, host_path=host) == 300.0  # max, not sum
    assert b.status(tmp_path / "x", local, host, "2026-06")["colab_cu"]["used"] == 299.0


def test_unreadable_host_ledger_fails_closed(tmp_path):
    with pytest.raises(b.BudgetError):
        b.check_colab("2026-06", 1, path=tmp_path / "c.jsonl", host_path=tmp_path)


def test_append_colab_canonical_row_and_validation(tmp_path):
    p = tmp_path / "c.jsonl"
    row = {
        "ts_utc": "2026-06-15T00:00:00Z", "session": "s", "accelerator": "L4",
        "minutes": 3, "cu_before": 10, "cu_after": 11, "cu_used": 1.0, "rc": 0,
    }  # fmt: skip
    out = b.append_colab(row, path=p)
    assert out["month"] == "2026-06" and b.month_cu("2026-06", p) == 1.0
    with pytest.raises(b.BudgetError, match="lacks"):
        b.append_colab({"session": "s"}, path=p)
    with pytest.raises(b.BudgetError, match="0.0"):
        b.append_colab({**row, "cu_used": 0}, path=p)


def test_colab_month_used_only_counts_month(tmp_path):
    p = tmp_path / "c.jsonl"
    rows = [
        {"ts": "2026-06-01T00:00:00Z", "cu_used": 10.5},
        {"ts": "2026-06-30T23:59:59Z", "cu_used": 4.5},
        {"ts": "2026-05-31T23:59:59Z", "cu_used": 100},
        {"month": "2026-06", "cu_used": 1},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert b.colab_month_used(p, "2026-06") == 16.0
    for bad in ("broken\n", json.dumps({"ts": "2026-06-02T00:00:00Z", "cu_used": -5}) + "\n"):
        with p.open("a") as fh:
            fh.write(bad)
        with pytest.raises(b.BudgetError):  # fail closed, never skip a bad row
            b.colab_month_used(p, "2026-06")
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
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
    assert set(row) == {
        "ts_utc", "month", "session", "accelerator", "cu_used", "cu_source", "minutes", "script",
        "rc", "cu_before", "cu_after",
    }  # fmt: skip
    assert row["ts_utc"] == "2026-06-15T00:00:00Z" and row["month"] == "2026-06"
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
    assert b.main(base + ["art", "tex", "prov", "1", "--note", "n"]) == 0


def test_malformed_months_are_refused_not_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "_now", lambda: JUNE)
    p = tmp_path / "c.jsonl"
    bad = {"ts_utc": "2026-06-02T00:00:00Z", "month": "2026-99", "cu_used": 299}
    p.write_text(json.dumps(bad) + "\n")
    with pytest.raises(b.BudgetError):
        b.check_colab("2026-06", 2, path=p)
    p.write_text(json.dumps({"ts_utc": "2026-06-02T00:00:00Z", "cu_used": 299}) + "\n")
    with pytest.raises(b.BudgetError, match="requested month"):
        b.check_colab("2026-6", 2, path=p)
    with pytest.raises(b.BudgetError):
        b.check_colab("2026-13", 2, path=p)


def test_append_colab_canonicalizes_legacy_gpu_and_balances(tmp_path):
    p = tmp_path / "c.jsonl"
    row = {
        "ts_utc": "2026-06-15T00:00:00Z", "month": "2026-06", "session": "s", "gpu": "T4",
        "cu_used": 2, "cu_source": "estimated", "minutes": 5, "script": "x", "rc": 0,
    }  # fmt: skip
    out = b.append_colab(row, path=p)
    assert out["accelerator"] == "T4" and "gpu" not in out
    assert "cu_before" in out and "cu_after" in out
    with pytest.raises(b.BudgetError):
        b.append_colab({**row, "month": "2026-99"}, path=p)
