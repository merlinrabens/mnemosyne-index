"""CLI: python -m mnemosyne_index index|search|stats|selftest"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import core


def _db() -> str:
    return os.environ.get(
        "MNEMOSYNE_DB",
        os.environ.get("NOTES_MCP_DB", str(Path.cwd() / "mnemosyne-index.db")),
    )


def cmd_stats(_: argparse.Namespace) -> int:
    conn = core.connect(_db())
    try:
        core.init_schema(conn)
        print(core.corpus_stats(conn))
    finally:
        conn.close()
    return 0


def cmd_search(ns: argparse.Namespace) -> int:
    conn = core.connect(_db())
    try:
        core.init_schema(conn)
        hits = core.hybrid_search(conn, ns.query, k=ns.k)
        for h in hits:
            print(
                f"{h.get('score', 0):.5f}\t{h.get('source')}\t"
                f"{h.get('rel_path') or h.get('doc_id')}\t{(h.get('title') or '')[:60]}"
            )
            if ns.snippets:
                body = (h.get("content") or "").replace("\n", " ")
                print(f"  {body[:180]}")
    finally:
        conn.close()
    return 0


def cmd_index(ns: argparse.Namespace) -> int:
    """Index one or more markdown roots. source name defaults from folder name."""
    conn = core.connect(_db())
    try:
        core.init_schema(conn)
        total = 0
        for root in ns.roots:
            root_p = Path(root).expanduser().resolve()
            source = ns.source or root_p.name
            for path in root_p.rglob("*.md"):
                if any(part.startswith(".") for part in path.parts):
                    continue
                rel = str(path.relative_to(root_p))
                text = path.read_text(encoding="utf-8", errors="replace")
                title = path.stem
                for line in text.splitlines()[:30]:
                    if line.startswith("# "):
                        title = line[2:].strip()
                        break
                doc_id = f"{source}:{rel}"
                r = core.upsert_doc(
                    conn,
                    source=source if source in core.SOURCES else "notes",
                    doc_id=doc_id,
                    text=text,
                    path=str(path),
                    rel_path=rel,
                    title=title,
                    mtime=path.stat().st_mtime,
                    kind="markdown",
                )
                if r == "indexed":
                    total += 1
                    print(f"indexed {doc_id}")
                else:
                    print(f"skip {doc_id} ({r})")
        print(f"done indexed_or_updated={total}")
        print(core.corpus_stats(conn))
    finally:
        conn.close()
    return 0


def cmd_selftest(_: argparse.Namespace) -> int:
    # core exposes module-level selftest via python core.py selftest historically
    if hasattr(core, "_selftest"):
        return int(core._selftest())
    print("no selftest")
    return 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mnemosyne-index")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("stats", help="corpus stats")
    s.set_defaults(func=cmd_stats)

    s = sub.add_parser("search", help="hybrid search")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=8)
    s.add_argument("--snippets", action="store_true")
    s.set_defaults(func=cmd_search)

    s = sub.add_parser("index", help="index markdown roots")
    s.add_argument("roots", nargs="+", help="folders of .md files")
    s.add_argument("--source", default=None, help="source label (default: folder name)")
    s.set_defaults(func=cmd_index)

    s = sub.add_parser("selftest", help="run embedded selftest")
    s.set_defaults(func=cmd_selftest)

    ns = p.parse_args(argv)
    return ns.func(ns)


if __name__ == "__main__":
    raise SystemExit(main())
