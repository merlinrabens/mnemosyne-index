"""Basic package tests (no large model download beyond first embed)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

# Use a temp DB for all tests
@pytest.fixture()
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = tmp_path / "t.db"
    monkeypatch.setenv("MNEMOSYNE_DB", str(path))
    return str(path)


def test_index_search_roundtrip(db: str):
    from mnemosyne_index import connect, hybrid_search, init_schema, upsert_doc

    conn = connect(db)
    init_schema(conn)
    r = upsert_doc(
        conn,
        source="notes",
        doc_id="notes:alpha.md",
        text="# Alpha\n\nThe launch window is Tuesday morning.",
        path="/tmp/alpha.md",
        rel_path="alpha.md",
        title="Alpha",
        mtime=1.0,
        kind="markdown",
    )
    assert r in {"indexed", "skipped"}
    hits = hybrid_search(conn, "when is the launch window", k=3)
    assert hits, "expected at least one hit"
    top = hits[0]
    assert "alpha" in (top.get("rel_path") or "").lower() or "launch" in (top.get("content") or "").lower()
    conn.close()


def test_adapter_mem_add_and_search(db: str):
    from mnemosyne_index.adapter import MnemosyneMemory

    m = MnemosyneMemory(db_path=db)
    status = m.add_memory("User prefers concise German replies.")
    assert status in {"indexed", "skipped"}
    hits = m.search("preferred reply language", k=5)
    assert any("concise" in h.content.lower() or "german" in h.content.lower() for h in hits)
    block = m.prefetch_block("preferred reply language", k=3)
    assert "Memory" in block or "memory" in block.lower() or hits
    m.close()


def test_cli_stats(db: str, capsys):
    from mnemosyne_index.__main__ import main

    code = main(["stats"])
    assert code == 0
    out = capsys.readouterr().out
    assert "chunks" in out
