#!/usr/bin/env python3
"""Sketch: dirty-only reindex loop for cron.

Not production Hermes wiring. Shows the ops pattern:
- content SHA short-circuit lives inside upsert_doc
- wall clock + cap so a 600s scheduler kill does not strand work
- prefer high-value roots first
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from mnemosyne_index import connect, init_schema, upsert_doc

DB = os.environ.get("MNEMOSYNE_DB", "./mnemosyne-index.db")
ROOTS = [Path(p).expanduser() for p in os.environ.get("MNEMOSYNE_ROOTS", "").split(":") if p]
WALL_S = int(os.environ.get("MNEMOSYNE_WALL_S", "480"))
CAP = int(os.environ.get("MNEMOSYNE_CAP", "40"))


def main() -> None:
    if not ROOTS:
        raise SystemExit("set MNEMOSYNE_ROOTS=/path/wiki:/path/notes")
    t0 = time.time()
    indexed = 0
    conn = connect(DB)
    init_schema(conn)
    try:
        for root in ROOTS:
            source = root.name if root.name in {"memory", "wiki", "obsidian", "observation", "notes"} else "notes"
            paths = sorted(root.rglob("*.md"), key=lambda p: (0 if "wiki" in root.name else 1, len(str(p))))
            for path in paths:
                if indexed >= CAP or (time.time() - t0) >= WALL_S:
                    print({"indexed": indexed, "stopped": "cap_or_wall"})
                    return
                if any(part.startswith(".") for part in path.parts):
                    continue
                rel = str(path.relative_to(root))
                text = path.read_text(encoding="utf-8", errors="replace")
                r = upsert_doc(
                    conn,
                    source=source,
                    doc_id=f"{source}:{rel}",
                    text=text,
                    path=str(path),
                    rel_path=rel,
                    title=path.stem,
                    mtime=path.stat().st_mtime,
                    kind="markdown",
                )
                if r == "indexed":
                    indexed += 1
                    print("indexed", rel)
        print({"indexed": indexed, "stopped": "done"})
    finally:
        conn.close()


if __name__ == "__main__":
    main()
