#!/usr/bin/env python3
"""Sketch health probe: silent if healthy, print alert if not.

Cron pattern: empty stdout = nothing to deliver.
"""
from __future__ import annotations

import os
import sys
import time

from mnemosyne_index import connect, corpus_stats, init_schema

DB = os.environ.get("MNEMOSYNE_DB", "./mnemosyne-index.db")
MAX_AGE_MIN = int(os.environ.get("MNEMOSYNE_MAX_AGE_MIN", "180"))


def main() -> int:
    try:
        conn = connect(DB)
        init_schema(conn)
        st = corpus_stats(conn)
        row = conn.execute("SELECT MAX(indexed_at) FROM chunks").fetchone()
        conn.close()
        age_min = (time.time() - row[0]) / 60 if row and row[0] else 1e9
        if st.get("chunks", 0) == 0:
            print(f"mnemosyne DEGRADED: empty corpus in {DB}")
            return 0
        if age_min > MAX_AGE_MIN:
            print(f"mnemosyne DEGRADED: newest chunk {age_min:.0f}m old (>{MAX_AGE_MIN}m)")
            return 0
        return 0  # silent healthy
    except Exception as e:
        print(f"mnemosyne DEGRADED: {e}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
