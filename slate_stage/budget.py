"""Art-USD and Colab compute-unit ledgers for slate-stage.

Two append-only JSONL files under ``budget/`` (gitignored):

* ``budget/ledger.jsonl``: art spend in USD, hard cap ``USD_CAP`` (30 USD) over the file.
* ``budget/colab.jsonl``: Colab compute units, hard cap ``CU_MONTH_CAP`` (300 CU) per UTC month.
  Rows have the shape ``media-run run --target colab`` writes:
  ``{"ts", "session", "gpu", "cu_used", "cu_source", "minutes", "script", "rc"}``.

This is NOT ``youtube-pilot/scripts/budget.py`` (episode token/voice spend); it shares no code,
file or state with it.

CLI: ``python -m slate_stage.budget status|usd|check-colab`` (exit 0 ok, 1 cap breach, 2 usage).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "budget" / "ledger.jsonl"
COLAB = ROOT / "budget" / "colab.jsonl"
USD_CAP = 30.0
CU_MONTH_CAP = 300.0
CU_SOURCES = ("colab-usage", "estimated")


class BudgetError(Exception):
    """A spend would breach a cap, or a ledger row is malformed."""


def _now() -> datetime:
    return datetime.now(UTC)


def _stamp(now: datetime | None = None) -> str:
    return (now or _now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def _finite_nonneg(value: object, label: str) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise BudgetError(f"{label} must be a number (got {value!r})") from exc
    if not math.isfinite(number) or number < 0:
        raise BudgetError(f"{label} must be finite and >= 0 (got {number})")
    return number


def _rows(path: Path) -> list[dict]:
    """Rows of a JSONL ledger; unreadable or non-object lines are skipped."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return []
    rows = []
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _append(path: Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


# --- art USD ---------------------------------------------------------------------------


def usd_spent(path: Path = LEDGER) -> float:
    total = 0.0
    for row in _rows(path):
        try:
            total += _finite_nonneg(row["usd"], "usd")
        except (KeyError, BudgetError):
            continue
    return round(total, 6)


def usd_remaining(path: Path = LEDGER, cap: float = USD_CAP) -> float:
    return round(max(cap - usd_spent(path), 0.0), 6)


def record_usd(
    item: str, usd: float, path: Path = LEDGER, cap: float = USD_CAP, now: datetime | None = None
) -> dict:
    """Append a spend row; raise ``BudgetError`` (writing nothing) if it would pass the cap."""
    if not item or not str(item).strip():
        raise BudgetError("item is required")
    amount = _finite_nonneg(usd, "usd")
    spent = usd_spent(path)
    if spent + amount > cap + 1e-9:
        raise BudgetError(f"art budget cap: {spent} + {amount} USD exceeds {cap} USD")
    row = {"ts": _stamp(now), "item": str(item).strip(), "usd": amount}
    _append(path, row)
    return row


# --- Colab CU --------------------------------------------------------------------------


def colab_month_used(path: Path = COLAB, month: str | None = None) -> float:
    """Sum of ``cu_used`` for rows in ``month`` (UTC ``YYYY-MM``, default now); bad rows skipped."""
    month = month or _now().strftime("%Y-%m")
    total = 0.0
    for row in _rows(path):
        stamp = str(row.get("ts") or row.get("month") or "")
        try:
            cu = _finite_nonneg(row["cu_used"], "cu_used")
        except (KeyError, BudgetError):
            continue
        if stamp[:7] == month:
            total += cu
    return round(total, 6)


def check_colab(planned_cu: float, path: Path = COLAB, cap: float = CU_MONTH_CAP) -> float:
    """Return CU left after ``planned_cu``; raise ``BudgetError`` when it would pass the cap."""
    planned = _finite_nonneg(planned_cu, "planned_cu")
    used = colab_month_used(path)
    if used >= cap:
        raise BudgetError(f"colab monthly cap reached: {used} >= {cap} CU")
    if used + planned > cap:
        raise BudgetError(f"colab plan {planned} CU + month used {used} exceeds {cap} CU")
    return round(cap - used - planned, 6)


def record_colab(
    *,
    session: str,
    gpu: str,
    cu_used: float,
    cu_source: str,
    minutes: float,
    script: str,
    rc: int,
    path: Path = COLAB,
    now: datetime | None = None,
) -> dict:
    """Append a media-run-shaped CU row. ``cu_source`` is mandatory and a live run is never 0.0."""
    if cu_source not in CU_SOURCES:
        raise BudgetError(f"cu_source must be one of {CU_SOURCES} (got {cu_source!r})")
    cu = _finite_nonneg(cu_used, "cu_used")
    if cu == 0.0:
        raise BudgetError(
            "cu_used 0.0 is not a measurement; use the estimate (cu_source=estimated)"
        )
    row = {
        "ts": _stamp(now),
        "session": session,
        "gpu": gpu,
        "cu_used": cu,
        "cu_source": cu_source,
        "minutes": round(_finite_nonneg(minutes, "minutes"), 3),
        "script": script,
        "rc": int(rc),
    }
    _append(path, row)
    return row


def status(usd_path: Path = LEDGER, colab_path: Path = COLAB) -> dict:
    used = colab_month_used(colab_path)
    return {
        "usd": {"spent": usd_spent(usd_path), "cap": USD_CAP, "remaining": usd_remaining(usd_path)},
        "colab_cu": {
            "month": _now().strftime("%Y-%m"),
            "used": used,
            "cap": CU_MONTH_CAP,
            "remaining": round(max(CU_MONTH_CAP - used, 0.0), 6),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="slate_stage.budget", description=__doc__)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--colab-ledger", type=Path, default=COLAB)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    usd = sub.add_parser("usd", help="record an art spend")
    usd.add_argument("item")
    usd.add_argument("amount", type=float)
    chk = sub.add_parser("check-colab", help="would this many CU fit the month?")
    chk.add_argument("planned_cu", type=float)
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    try:
        if args.cmd == "status":
            print(json.dumps(status(args.ledger, args.colab_ledger), indent=2))
        elif args.cmd == "usd":
            print(json.dumps(record_usd(args.item, args.amount, args.ledger)))
        else:
            left = check_colab(args.planned_cu, args.colab_ledger)
            print(json.dumps({"ok": True, "remaining_after": left}))
    except BudgetError as exc:
        print(f"budget: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
