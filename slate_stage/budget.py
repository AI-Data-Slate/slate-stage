"""Art-USD and Colab compute-unit ledgers for slate-stage (pure Python, no ``bpy``).

Two append-only JSONL files under ``budget/`` (gitignored):

* ``LEDGER`` (``budget/ledger.jsonl``): art/3D spend, ``ART_CAP_USD`` (30 USD) over the file.
  Rows: ``ts_utc, category, provider, usd, note``.
* ``COLAB`` (``budget/colab.jsonl``): Colab compute units, ``COLAB_CAP_CU`` (300 CU) per UTC
  calendar month. Rows are exactly what ``media-run run --target colab`` appends:
  ``ts_utc, month, session, accelerator, minutes, cu_before, cu_after, cu_used, rc`` plus an
  optional ``cu_source``. The older media-run shape (``ts``, ``gpu``, ``script``) is still read.

``HOST_COLAB`` (``~/.local/state/media-run/colab.jsonl``) is media-run's host mirror;
``check_colab`` uses ``max(month_cu(checkout), month_cu(host))`` so this cap is never weaker than
the runtime one.

Every check fails CLOSED: an unreadable ledger or a malformed row raises ``BudgetError`` instead of
counting as empty, and spends are read-check-append under an exclusive ``flock`` so concurrent
writers cannot overspend. This is NOT ``youtube-pilot/scripts/budget.py`` (episode token/voice
spend); it shares no code, file or state with it.

CLI: ``python -m slate_stage.budget status|art|usd|check-colab`` (exit 0 ok, 1 breach or
unreadable ledger, 2 usage). ``usd ITEM AMOUNT`` is the pre-contract spelling of ``art``.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LEDGER = REPO_ROOT / "budget" / "ledger.jsonl"
COLAB = REPO_ROOT / "budget" / "colab.jsonl"
HOST_COLAB = Path.home() / ".local" / "state" / "media-run" / "colab.jsonl"
ART_CAP_USD = 30.0
COLAB_CAP_CU = 300.0
USD_CAP = ART_CAP_USD  # pre-contract names, kept for existing callers
CU_MONTH_CAP = COLAB_CAP_CU
CU_SOURCES = ("usage", "estimated", "colab-usage")
COLAB_REQUIRED = ("session", "minutes", "cu_used", "rc")
_EPS = 1e-9


class BudgetError(RuntimeError):
    """A spend would breach a cap, a ledger is unreadable, or a row is malformed."""


def _now() -> datetime:
    return datetime.now(UTC)


def _stamp(now: datetime | None = None) -> str:
    return (now or _now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def _finite_nonneg(value: Any, label: str) -> float:
    if isinstance(value, bool) or value is None:
        raise BudgetError(f"{label} must be a number (got {value!r})")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise BudgetError(f"{label} must be a number (got {value!r})") from exc
    if not math.isfinite(number) or number < 0:
        raise BudgetError(f"{label} must be finite and >= 0 (got {number})")
    return number


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Exclusive advisory lock serialising read/check/append on ``path`` (sidecar ``.lock``)."""
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = (path.parent / (path.name + ".lock")).open("a")
    except OSError as exc:
        raise BudgetError(f"cannot lock ledger {path}: {exc}") from exc
    with handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _rows(path: Path) -> list[dict]:
    """All rows of a JSONL ledger. Missing file is empty; anything unreadable raises."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except (OSError, UnicodeDecodeError) as exc:
        raise BudgetError(f"ledger {path} is unreadable: {exc}") from exc
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise BudgetError(f"ledger {path} line {number} is not JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise BudgetError(f"ledger {path} line {number} is not an object")
        rows.append(row)
    return rows


def _append(path: Path, row: dict) -> None:
    """Append one row; the caller already holds ``_locked(path)``."""
    with Path(path).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
        fh.flush()


# --- art USD ---------------------------------------------------------------------------


def art_usd(path: Path = LEDGER) -> float:
    """Lifetime art spend in ``path`` (raises ``BudgetError`` on an unreadable/bad row)."""
    total = 0.0
    for row in _rows(path):
        total += _finite_nonneg(row.get("usd"), "usd")
    return round(total, 6)


def check_art(usd: float, *, path: Path = LEDGER, cap: float = ART_CAP_USD) -> float:
    """Return the projected total after ``usd``; ``BudgetError`` if it would pass the cap."""
    projected = art_usd(path) + _finite_nonneg(usd, "usd")
    if projected > cap + _EPS:
        raise BudgetError(f"art ledger {path}: projected {projected:.2f} USD exceeds {cap} USD")
    return round(projected, 6)


def append_art(
    *, category: str, provider: str, usd: float, note: str = "", path: Path = LEDGER,
    now: datetime | None = None, cap: float = ART_CAP_USD,
) -> dict:  # fmt: skip
    """Atomically check the cap and append ``{ts_utc, category, provider, usd, note}``."""
    for label, value in (("category", category), ("provider", provider)):
        if not value or not str(value).strip():
            raise BudgetError(f"{label} is required")
    amount = _finite_nonneg(usd, "usd")
    with _locked(path):
        check_art(amount, path=path, cap=cap)
        row = {
            "ts_utc": _stamp(now),
            "category": str(category).strip(),
            "provider": str(provider).strip(),
            "usd": amount,
            "note": str(note),
        }
        _append(path, row)
    return row


# --- Colab CU --------------------------------------------------------------------------


def _row_month(row: dict) -> str:
    for key in ("month", "ts_utc", "ts"):
        value = row.get(key)
        if isinstance(value, str) and len(value) >= 7 and value[4] == "-":
            return value[:7]
    raise BudgetError(f"colab row has no month/ts_utc: {row!r}")


def month_cu(month: str, path: Path) -> float:
    """Sum of ``cu_used`` for rows of ``month`` (``YYYY-MM``) in this one file; 0.0 if missing."""
    total = 0.0
    for row in _rows(path):
        if _row_month(row) == month:
            total += _finite_nonneg(row.get("cu_used"), "cu_used")
    return round(total, 6)


def current_month() -> str:
    return _now().strftime("%Y-%m")


def check_colab(
    month: str | float,
    cu: float | Path | None = None,
    *,
    path: Path = COLAB,
    host_path: Path | None = None,
    cap: float = COLAB_CAP_CU,
) -> float:
    """Projected month CU = ``max(checkout, host) + cu``; ``BudgetError`` if over the cap.

    The pre-contract spelling ``check_colab(planned_cu, path)`` (first argument a number) still
    works: it checks the current month and returns the CU *remaining* afterwards.
    """
    if isinstance(month, str):
        projected = max(month_cu(month, path), month_cu(month, host_path or HOST_COLAB))
        projected += _finite_nonneg(cu, "cu")
        if projected > cap + _EPS:
            raise BudgetError(f"colab {month}: projected {projected:.2f} CU exceeds {cap} CU")
        return round(projected, 6)
    planned = _finite_nonneg(month, "planned_cu")
    legacy_path = Path(cu) if isinstance(cu, (str, Path)) else path
    this_month = current_month()
    used = max(month_cu(this_month, legacy_path), month_cu(this_month, host_path or HOST_COLAB))
    if used >= cap - _EPS:
        raise BudgetError(f"colab {this_month}: cap reached ({used:.2f} of {cap} CU)")
    if used + planned > cap + _EPS:
        raise BudgetError(
            f"colab {this_month}: {planned:.2f} CU exceeds the {cap - used:.2f} CU remaining"
        )
    return round(cap - used - planned, 6)


def usd_spent(path: Path = LEDGER) -> float:
    return art_usd(path)


def usd_remaining(path: Path = LEDGER, cap: float = ART_CAP_USD) -> float:
    return round(max(cap - art_usd(path), 0.0), 6)


def record_usd(
    item: str,
    usd: float,
    path: Path = LEDGER,
    cap: float = ART_CAP_USD,
    now: datetime | None = None,
) -> dict:
    """Pre-contract spelling of ``append_art`` (``item`` becomes the category)."""
    if not item or not str(item).strip():
        raise BudgetError("item is required")
    return append_art(
        category=item, provider="manual", usd=usd, note="", path=path, now=now, cap=cap
    )


def colab_month_used(path: Path = COLAB, month: str | None = None) -> float:
    """Pre-contract spelling of ``month_cu`` (checkout ledger only, current month default)."""
    return month_cu(month or current_month(), path)


def record_colab(
    *,
    session: str,
    gpu: str,
    cu_used: float,
    cu_source: str,
    minutes: float,
    script: str = "",
    rc: int = 0,
    path: Path = COLAB,
    now: datetime | None = None,
) -> dict:
    """Pre-contract spelling of ``append_colab``; writes the canonical media-run row shape."""
    row = {
        "ts_utc": _stamp(now),
        "session": session,
        "accelerator": gpu,
        "minutes": minutes,
        "cu_used": cu_used,
        "cu_source": cu_source,
        "rc": rc,
    }
    if script:
        row["script"] = script
    return append_colab(row, path=path)


def append_colab(row: dict, *, path: Path = COLAB) -> dict:
    """Validate a media-run row, normalise ``ts_utc``/``month`` and append it under the lock.

    A completed run is never ``cu_used`` 0.0. Recording a past overrun is allowed: it is a
    measurement, and ``check_colab`` is what refuses the next run.
    """
    if not isinstance(row, dict):
        raise BudgetError("colab row must be an object")
    missing = [k for k in COLAB_REQUIRED if k not in row]
    if "accelerator" not in row and "gpu" not in row:
        missing.append("accelerator")
    if missing:
        raise BudgetError(f"colab row lacks {', '.join(missing)}")
    cu = _finite_nonneg(row["cu_used"], "cu_used")
    if cu == 0.0:
        raise BudgetError("cu_used 0.0 is not a measurement; use cu_source=estimated")
    source = row.get("cu_source")
    if source is not None and source not in CU_SOURCES:
        raise BudgetError(f"cu_source must be one of {CU_SOURCES} (got {source!r})")
    out = dict(row)
    out["cu_used"] = cu
    out["minutes"] = round(_finite_nonneg(row["minutes"], "minutes"), 3)
    out["rc"] = int(row["rc"])
    out["ts_utc"] = str(row.get("ts_utc") or row.get("ts") or _stamp())
    out["month"] = _row_month(out)
    with _locked(path):
        _rows(path)  # fail closed: never append onto an unreadable ledger
        _append(path, out)
    return out


def status(
    path: Path = LEDGER, colab_path: Path = COLAB, host_path: Path | None = None,
    month: str | None = None,
) -> dict:  # fmt: skip
    month = month or current_month()
    local, host = month_cu(month, colab_path), month_cu(month, host_path or HOST_COLAB)
    used = max(local, host)
    spent = art_usd(path)
    return {
        "usd": {
            "spent": spent,
            "cap": ART_CAP_USD,
            "remaining": round(max(ART_CAP_USD - spent, 0.0), 6),
        },
        "colab_cu": {
            "month": month,
            "checkout": local,
            "host": host,
            "used": used,
            "cap": COLAB_CAP_CU,
            "remaining": round(max(COLAB_CAP_CU - used, 0.0), 6),
        },
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="slate_stage.budget", description=__doc__)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--colab-ledger", type=Path, default=COLAB)
    parser.add_argument("--host-ledger", type=Path, default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    art = sub.add_parser("art", help="record an art spend")
    art.add_argument("category")
    art.add_argument("provider")
    art.add_argument("amount", type=float)
    art.add_argument("--note", default="")
    usd = sub.add_parser("usd", help="record an art spend (pre-contract spelling of art)")
    usd.add_argument("item")
    usd.add_argument("amount", type=float)
    chk = sub.add_parser("check-colab", help="would this many CU fit the month?")
    chk.add_argument("planned_cu", type=float)
    chk.add_argument("--month", default=None)
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    try:
        if args.cmd == "status":
            print(json.dumps(status(args.ledger, args.colab_ledger, args.host_ledger), indent=2))
        elif args.cmd == "art":
            row = append_art(
                category=args.category, provider=args.provider, usd=args.amount,
                note=args.note, path=args.ledger,
            )  # fmt: skip
            print(json.dumps(row))
        elif args.cmd == "usd":
            print(json.dumps(record_usd(args.item, args.amount, args.ledger)))
        else:
            projected = check_colab(
                args.month or current_month(), args.planned_cu,
                path=args.colab_ledger, host_path=args.host_ledger,
            )  # fmt: skip
            print(json.dumps({"ok": True, "projected_cu": projected}))
    except BudgetError as exc:
        print(f"budget: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
