"""The lease commands live in docs/HOSTS.md only; partial copies elsewhere have gone stale."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
POINTER_DOCS = ["PLAN.md", "ARCHITECTURE.md", "docs/SKILL-DRAFT.md"]


@pytest.mark.parametrize("name", POINTER_DOCS)
def test_lease_docs_point_to_hosts_without_copying_commands(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    assert "farm run" not in text
    assert "claim and release" not in text
    assert "`docs/HOSTS.md`, Leases" in text
