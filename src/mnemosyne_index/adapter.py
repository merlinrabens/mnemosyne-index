"""Minimal Hermes-style memory provider adapter (example).

This is a reference implementation, not a drop-in for Merlin's private
Hermes install. It shows how an agent runtime can wrap mnemosyne_index:

  mem_search(query) -> hybrid hits
  mem_add(content)  -> durable memory fact
  prefetch(query)   -> short context block for per-turn injection

Copy into your agent framework and wire tool schemas accordingly.
"""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from mnemosyne_index import connect, corpus_stats, delete_doc, hybrid_search, init_schema, upsert_doc


def _db_path() -> str:
    return os.environ.get(
        "MNEMOSYNE_DB",
        os.environ.get("NOTES_MCP_DB", str(Path.home() / ".mnemosyne" / "index.db")),
    )


@dataclass
class Hit:
    doc_id: str
    source: str
    path: Optional[str]
    rel_path: Optional[str]
    title: Optional[str]
    content: str
    score: float


class MnemosyneMemory:
    """Thin adapter over mnemosyne_index for agent tool surfaces."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or _db_path()
        Path(self.db_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self._conn = connect(self.db_path)
        init_schema(self._conn)

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    def search(self, query: str, *, k: int = 8) -> list[Hit]:
        rows = hybrid_search(self._conn, query, k=k)
        out: list[Hit] = []
        for r in rows:
            out.append(
                Hit(
                    doc_id=str(r.get("doc_id") or ""),
                    source=str(r.get("source") or ""),
                    path=r.get("path"),
                    rel_path=r.get("rel_path"),
                    title=r.get("title"),
                    content=str(r.get("content") or ""),
                    score=float(r.get("score") or 0.0),
                )
            )
        return out

    def add_memory(self, content: str) -> str:
        """Store a durable fact under source=memory. Idempotent by content hash."""
        body = (content or "").strip()
        if not body:
            return "empty"
        digest = hashlib.sha1(body.encode("utf-8")).hexdigest()[:16]
        doc_id = f"memory:{digest}"
        return upsert_doc(
            self._conn,
            source="memory",
            doc_id=doc_id,
            text=body,
            path=None,
            rel_path=doc_id,
            title="memory fact",
            mtime=time.time(),
            kind="fact",
        )

    def forget(self, doc_id: str) -> int:
        return delete_doc(self._conn, doc_id)

    def prefetch_block(self, query: str, *, k: int = 6, max_chars: int = 3500) -> str:
        """Render a compact context block suitable for prompt injection."""
        hits = self.search(query, k=k)
        if not hits:
            return ""
        lines = ["## Memory (unified recall)"]
        used = 0
        for h in hits:
            snippet = " ".join((h.content or "").split())
            if len(snippet) > 280:
                snippet = snippet[:277] + "..."
            where = h.rel_path or h.doc_id
            line = f"- [{h.source}] {where}: {snippet}"
            if used + len(line) > max_chars:
                break
            lines.append(line)
            used += len(line)
        return "\n".join(lines)

    def stats(self) -> dict[str, Any]:
        return corpus_stats(self._conn)


# Optional tool schemas for OpenAI-style function calling
MEM_SEARCH_SCHEMA = {
    "name": "mem_search",
    "description": (
        "Hybrid keyword+semantic recall over the local knowledge index "
        "(notes, wiki, memory facts). Cite source paths in answers."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer", "default": 8},
        },
        "required": ["query"],
    },
}

MEM_ADD_SCHEMA = {
    "name": "mem_add",
    "description": "Store a durable fact for later hybrid recall.",
    "parameters": {
        "type": "object",
        "properties": {"content": {"type": "string"}},
        "required": ["content"],
    },
}


def tool_mem_search(query: str, limit: int = 8, db_path: Optional[str] = None) -> list[dict]:
    m = MnemosyneMemory(db_path=db_path)
    try:
        return [
            {
                "doc_id": h.doc_id,
                "source": h.source,
                "path": h.path,
                "rel_path": h.rel_path,
                "title": h.title,
                "score": h.score,
                "content": h.content,
            }
            for h in m.search(query, k=limit)
        ]
    finally:
        m.close()


def tool_mem_add(content: str, db_path: Optional[str] = None) -> dict:
    m = MnemosyneMemory(db_path=db_path)
    try:
        status = m.add_memory(content)
        return {"status": status}
    finally:
        m.close()
