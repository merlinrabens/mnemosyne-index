#!/usr/bin/env python3
"""
unified_index — shared local-first hybrid (FTS5 + neural-vector, RRF-fused)
retrieval core for the Hermes agent.

ONE SQLite file (default: $MNEMOSYNE_DB or ./mnemosyne-index.db) holds:
  • optional legacy notes-search tables (files / files_fts) if present
  • a unified chunk index over sources such as:
        memory   — durable agent facts
        wiki     — evergreen markdown truth
        obsidian — capture vault markdown
    as chunks  +  chunks_fts (BM25)  +  chunks_vec (sqlite-vec vec0).

This file is the sanitized extract of Merlin's live Hermes unified_index.
Hermes-specific paths remain overridable via env:
  NOTES_MCP_DB / MNEMOSYNE_DB, HERMES_HOME, etc.

Embeddings: fastembed `mixedbread-ai/mxbai-embed-large-v1` (ONNX, **zero torch**),
dim 1024, output is L2-normalised → vec0 default L2 distance is monotonic with
cosine similarity (no manual normalisation needed).

This module is intentionally side-effect-free on import (no model load, no DB
write) so Phase 2 (the notes-search 300s sweep) and Phase 3 (the mnemosyne
memory provider) can both import it cheaply and share one retrieval code path.

Standalone check:  python unified_index.py selftest
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Iterable, Optional, Sequence

# Pinned to the versions verified working on this Intel x86_64 box.
# (zero torch — fastembed is ONNX/onnxruntime; this is the whole point.)
_PINNED_DEPS = ("fastembed==0.8.0", "sqlite-vec==0.1.9")
_HEAL_FLAG = Path(os.environ.get("MNEMOSYNE_DB", os.environ.get("NOTES_MCP_DB", "./mnemosyne-index.db"))
                  ).expanduser().parent / ".mnemosyne_heal_attempt"
# Failure breadcrumb: when deps can't load, the exact reason is written here
# (logs didn't capture it before). The health-watchdog cron reads this so
# its alert says WHY, instead of a generic "memory down". Written only on
# failure / recovery transitions — never on the happy path (no per-call IO).
_HEALTH = _HEAL_FLAG.with_name(".mnemosyne_health")


def _write_health(status: str, detail: str = "") -> None:
    import json as _json
    try:
        _HEALTH.parent.mkdir(parents=True, exist_ok=True)
        _HEALTH.write_text(_json.dumps(
            {"status": status, "ts": time.time(), "detail": str(detail)[:600]}
        ))
    except OSError:
        pass


def _ensure_deps() -> None:
    """Self-heal: if a Hermes upgrade regenerated the venv and wiped our
    pip deps, reinstall them ONCE into *this* interpreter's environment,
    then continue. Idempotent, lazy, never loops (one attempt per
    interpreter process; a daily flag throttles cross-process retries).

    This is the structural guarantee that a venv-regenerating `hermes`
    update degrades to 'slower first call after upgrade', not 'semantic
    memory silently gone until someone notices'.
    """
    try:
        import sqlite_vec  # noqa: F401
        import fastembed  # noqa: F401
        return
    except Exception as _e:
        _import_error = _e  # captured so the failure breadcrumb says WHY
    if getattr(_ensure_deps, "_tried", False):
        _write_health("down", f"deps missing; self-heal already tried this "
                              f"process: {_import_error!r}")
        raise ImportError("mnemosyne deps missing and self-heal already "
                           "attempted this process")
    _ensure_deps._tried = True
    # Cross-process throttle: don't hammer pip on every call if heal keeps
    # failing — but keep the window SHORT. A 24h window turned a single
    # transient import failure (e.g. a gateway-restart race) into a 24h
    # outage; 30 min means a transient self-recovers fast instead. The
    # happy path (deps importable) returned above and never reaches here.
    _THROTTLE_SECONDS = 1800
    try:
        if _HEAL_FLAG.exists():
            age = time.time() - _HEAL_FLAG.stat().st_mtime
            if age >= _THROTTLE_SECONDS:
                _HEAL_FLAG.unlink()  # STALE → remove proactively, never linger
            else:
                _write_health("down", f"deps missing; heal throttled, "
                              f"{int(_THROTTLE_SECONDS - age)}s left: {_import_error!r}")
                raise ImportError("mnemosyne deps missing; recent heal attempt "
                                  "failed (throttled 30min, self-recovers)")
    except OSError:
        pass
    try:
        _HEAL_FLAG.parent.mkdir(parents=True, exist_ok=True)
        _HEAL_FLAG.touch()
    except OSError:
        pass
    sys.stderr.write("[unified_index] deps missing — self-healing: pip install "
                     f"{' '.join(_PINNED_DEPS)}\n")
    sys.stderr.flush()
    # Prefer uv (fast, what built the venv); fall back to pip -m.
    for cmd in (["uv", "pip", "install", *_PINNED_DEPS],
                [sys.executable, "-m", "pip", "install", *_PINNED_DEPS]):
        try:
            env = dict(os.environ)
            env.setdefault("VIRTUAL_ENV", str(Path(sys.executable).parent.parent))
            r = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=600, env=env)
            if r.returncode == 0:
                break
        except (FileNotFoundError, subprocess.SubprocessError):
            continue
    import importlib
    importlib.invalidate_caches()
    try:
        import sqlite_vec  # noqa: F401
        import fastembed  # noqa: F401
    except Exception as _he:
        _write_health("down", f"self-heal pip install did not fix it: {_he!r}")
        raise
    _write_health("ok", "recovered via self-heal")
    try:
        _HEAL_FLAG.unlink()  # success → clear the throttle
    except OSError:
        pass

# ── Constants ────────────────────────────────────────────────────────────────
MODEL_ID = "mixedbread-ai/mxbai-embed-large-v1"
EMBED_DIM = 1024
SCHEMA_VERSION = 1
RRF_K = 60  # sqlite-vec author's published hybrid-fusion constant
SOURCES = ("memory", "wiki", "obsidian", "observation", "notes")

# Recency tie-breaker: a fresh log.md entry should edge out a stale wiki claim
# on the same entity WITHOUT a LINT cron. Bounded so it only flips near-ties —
# max contribution ≈ 30% of one RRF rank step, never enough to surface an
# irrelevant-but-fresh doc. Half-life in days; mtime=None (e.g. memory) = neutral.
_RECENCY_HALFLIFE_DAYS = 30.0
_RECENCY_W = 0.3  # × (1/RRF_K) is the peak additive boost

# token≈chars/4 heuristic; mxbai context is 512 tok → ~2048 chars target,
# ~256-char (~64 tok) overlap between adjacent chunks of an oversized section.
_CHUNK_TARGET_CHARS = 2048
_CHUNK_OVERLAP_CHARS = 256

# Retrieval down-weight for LINT-flagged chunks (Phase 2 feeds lint_flag).
# Index-with-down-weight, never exclude (weekly LINT = 7-day blind spot).
_LINT_WEIGHT = {None: 1.0, "": 1.0, "orphan": 0.9, "stale": 0.7, "contradiction": 0.6}

DB_PATH = Path(os.environ.get("MNEMOSYNE_DB", os.environ.get("NOTES_MCP_DB", "./mnemosyne-index.db"))).expanduser()


def _fts_query(user_query: str) -> str:
    """Return a safe FTS5 MATCH expression for arbitrary user text.

    FTS5 treats punctuation-heavy raw input as syntax. Queries like
    ``cash-out`` or ``ga4-reader`` can be parsed as column filters and raise
    ``no such column: out`` / ``no such column: reader``. Mnemosyne search is
    user-facing recall, not an advanced FTS console, so extract words and quote
    each token. Spaces between quoted terms keep the existing AND-ish behavior
    while avoiding FTS operators, hyphens, colons, and bare column names.
    """
    terms = re.findall(r"[\w]+", user_query or "", flags=re.UNICODE)
    return " ".join(f'"{t.replace(chr(34), chr(34) * 2)}"' for t in terms)


# ── Embedder (lazy, thread-safe singleton) ───────────────────────────────────
_embedder = None
_embedder_lock = threading.Lock()


def get_embedder():
    """fastembed singleton. First call downloads the ONNX model (~0.64 GB)."""
    global _embedder
    if _embedder is None:
        with _embedder_lock:
            if _embedder is None:
                _ensure_deps()
                from fastembed import TextEmbedding

                _embedder = TextEmbedding(
                    model_name=MODEL_ID,
                    threads=int(os.environ.get("HERMES_EMBED_THREADS", "4")),
                    # Persistent cache so the ~0.6 GB ONNX model is downloaded ONCE,
                    # not re-fetched per process. A venv rebuild / missing default
                    # cache otherwise stalls every reindex on a slow re-download
                    # (this is what kept the 2026-06-23 obsidian recovery stuck).
                    cache_dir=os.environ.get(
                        "FASTEMBED_CACHE_PATH",
                        os.path.expanduser("~/.hermes/.fastembed_cache")),
                )
    return _embedder


def embed_texts(texts: Sequence[str]) -> list[bytes]:
    """Embed a batch → list of vec0-serialisable little-endian float32 blobs."""
    if not texts:
        return []
    vecs = get_embedder().embed(list(texts))
    return [_serialize_f32(v) for v in vecs]


def _serialize_f32(vec) -> bytes:
    v = list(vec)
    return struct.pack(f"{len(v)}f", *v)


# ── Connection ───────────────────────────────────────────────────────────────
def connect(db_path: Optional[os.PathLike | str] = None) -> sqlite3.Connection:
    """Open the unified DB with WAL + the sqlite-vec extension loaded.

    WAL lets the gateway prefetch read while the sweep upserts (multi-reader,
    single-writer). The extension only loads on a Python whose sqlite3 was
    built with enable_load_extension (the Hermes uv-standalone python — NOT
    Apple system python); callers run under the Hermes venv so this holds.
    """
    _ensure_deps()
    import sqlite_vec

    conn = sqlite3.connect(str(db_path or DB_PATH))
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


# ── Schema (additive — legacy files/files_fts are NOT referenced here) ────────
def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        f"""
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id      TEXT NOT NULL,        -- stable per-source doc key
            source      TEXT NOT NULL,        -- memory | wiki | obsidian
            path        TEXT,                 -- absolute fs path (NULL for memory)
            rel_path    TEXT,                 -- root-relative (for read_note compat)
            title       TEXT,
            ord         INTEGER NOT NULL,     -- chunk order within doc
            content     TEXT NOT NULL,
            doc_sha     TEXT NOT NULL,        -- sha256 of whole doc (change guard)
            mtime       REAL,
            lint_flag   TEXT,                 -- NULL|orphan|stale|contradiction
            indexed_at  REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_doc    ON chunks(doc_id);
        CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source);

        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            content,
            chunk_id UNINDEXED,
            tokenize = 'porter unicode61'
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
            embedding float[{EMBED_DIM}]
        );

        CREATE TABLE IF NOT EXISTS index_meta (
            key TEXT PRIMARY KEY,
            value TEXT
        );
        """
    )
    meta = dict(conn.execute("SELECT key, value FROM index_meta").fetchall())
    if not meta:
        conn.executemany(
            "INSERT OR REPLACE INTO index_meta(key,value) VALUES(?,?)",
            [
                ("schema_version", str(SCHEMA_VERSION)),
                ("model_id", MODEL_ID),
                ("embed_dim", str(EMBED_DIM)),
            ],
        )
    elif meta.get("model_id") != MODEL_ID or meta.get("embed_dim") != str(EMBED_DIM):
        raise RuntimeError(
            f"unified_index: model/dim mismatch — DB built with "
            f"{meta.get('model_id')}/{meta.get('embed_dim')}, code expects "
            f"{MODEL_ID}/{EMBED_DIM}. Re-embed required before reuse."
        )
    conn.commit()


# ── Chunking ─────────────────────────────────────────────────────────────────
_HEADING_RE = re.compile(r"^(#{1,6})\s+\S", re.MULTILINE)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _window(text: str) -> list[str]:
    """Sliding-window split for a single oversized section."""
    out, i, n = [], 0, len(text)
    step = _CHUNK_TARGET_CHARS - _CHUNK_OVERLAP_CHARS
    while i < n:
        out.append(text[i : i + _CHUNK_TARGET_CHARS])
        i += step
    return out


def chunk_text(text: str, kind: str = "markdown") -> list[str]:
    """Heading-aware markdown chunking; a memory fact is a single chunk.

    `log.md` / journal sections are `## [date]` blocks — the generic heading
    splitter already keeps each `##` section intact, so no special-case needed.
    """
    text = text.strip()
    if not text:
        return []
    if kind == "fact":
        return [text] if len(text) <= _CHUNK_TARGET_CHARS else _window(text)

    # Split at heading boundaries, keep heading with its body.
    bounds = [m.start() for m in _HEADING_RE.finditer(text)]
    if not bounds or bounds[0] != 0:
        bounds = [0] + bounds
    sections = [
        text[bounds[i] : (bounds[i + 1] if i + 1 < len(bounds) else len(text))].strip()
        for i in range(len(bounds))
    ]
    sections = [s for s in sections if s]

    chunks: list[str] = []
    buf = ""
    for sec in sections:
        if len(sec) > _CHUNK_TARGET_CHARS:
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.extend(_window(sec))
        elif len(buf) + len(sec) + 2 <= _CHUNK_TARGET_CHARS:
            buf = f"{buf}\n\n{sec}" if buf else sec
        else:
            if buf:
                chunks.append(buf)
            buf = sec
    if buf:
        chunks.append(buf)
    return chunks or [text[:_CHUNK_TARGET_CHARS]]


# ── Upsert / delete (vec0 has no UPSERT → delete-by-doc then re-insert) ───────
def _chunk_ids_for_doc(conn: sqlite3.Connection, doc_id: str) -> list[int]:
    return [r[0] for r in conn.execute(
        "SELECT chunk_id FROM chunks WHERE doc_id = ?", (doc_id,)
    )]


def delete_doc(conn: sqlite3.Connection, doc_id: str) -> int:
    """Purge all chunks for a doc from all three tables. Returns #removed."""
    ids = _chunk_ids_for_doc(conn, doc_id)
    if not ids:
        return 0
    conn.execute("BEGIN IMMEDIATE")
    try:
        qm = ",".join("?" * len(ids))
        conn.execute(f"DELETE FROM chunks_vec WHERE rowid IN ({qm})", ids)
        conn.execute(f"DELETE FROM chunks_fts WHERE chunk_id IN ({qm})", ids)
        conn.execute(f"DELETE FROM chunks WHERE chunk_id IN ({qm})", ids)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return len(ids)


def upsert_doc(
    conn: sqlite3.Connection,
    *,
    doc_id: str,
    source: str,
    text: str,
    path: Optional[str] = None,
    rel_path: Optional[str] = None,
    title: Optional[str] = None,
    mtime: Optional[float] = None,
    lint_flag: Optional[str] = None,
    kind: str = "markdown",
) -> str:
    """Idempotent re-index of one doc. Returns 'skipped' | 'indexed' | 'empty'.

    Content-SHA guard: unchanged body + unchanged lint_flag → no re-embed
    (the expensive step). Everything is one IMMEDIATE txn so a crashed sweep
    never leaves the three tables out of sync.
    """
    assert source in SOURCES, f"bad source {source!r}"
    doc_sha = _sha(text)
    existing = conn.execute(
        "SELECT doc_sha, lint_flag FROM chunks WHERE doc_id = ? LIMIT 1", (doc_id,)
    ).fetchone()
    if existing and existing[0] == doc_sha and (existing[1] or None) == (lint_flag or None):
        return "skipped"

    pieces = chunk_text(text, kind=kind)
    if not pieces:
        delete_doc(conn, doc_id)
        return "empty"

    blobs = embed_texts(pieces)  # outside the txn — the slow part
    old_ids = _chunk_ids_for_doc(conn, doc_id)
    now = time.time()

    conn.execute("BEGIN IMMEDIATE")
    try:
        if old_ids:
            qm = ",".join("?" * len(old_ids))
            conn.execute(f"DELETE FROM chunks_vec WHERE rowid IN ({qm})", old_ids)
            conn.execute(f"DELETE FROM chunks_fts WHERE chunk_id IN ({qm})", old_ids)
            conn.execute(f"DELETE FROM chunks WHERE chunk_id IN ({qm})", old_ids)
        for ordn, (piece, blob) in enumerate(zip(pieces, blobs)):
            cur = conn.execute(
                """INSERT INTO chunks
                   (doc_id, source, path, rel_path, title, ord, content,
                    doc_sha, mtime, lint_flag, indexed_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (doc_id, source, path, rel_path, title, ordn, piece,
                 doc_sha, mtime, lint_flag, now),
            )
            cid = cur.lastrowid
            conn.execute(
                "INSERT INTO chunks_fts(content, chunk_id) VALUES (?,?)", (piece, cid)
            )
            conn.execute(
                "INSERT INTO chunks_vec(rowid, embedding) VALUES (?,?)", (cid, blob)
            )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return "indexed"


# ── Hybrid retrieval — single SELECT, 3 CTEs, RRF k=60 ───────────────────────
def hybrid_search(
    conn: sqlite3.Connection,
    query: str,
    *,
    sources: Optional[Iterable[str]] = None,
    k: int = 10,
    pool: int = 50,
    w_fts: float = 1.0,
    w_vec: float = 1.0,
    lint_downweight: bool = True,
) -> list[dict]:
    """Keyword (BM25) ⊕ neural-vector results fused by Reciprocal Rank Fusion.

        score = w_fts/(K + fts_rank) + w_vec/(K + vec_rank)        (K = 60)

    Each arm independently retrieves `pool` candidates; RRF needs only the
    rank, not the raw score, so BM25 and L2 distance never have to be
    normalised onto a common scale — that scale-invariance is the whole
    point of RRF and why it beats score-weighted fusion here.
    """
    query = (query or "").strip()
    if not query:
        return []
    src = tuple(sources) if sources else SOURCES
    src_ph = ",".join(f":s{i}" for i in range(len(src)))
    qvec = embed_texts([query])[0]
    fts_q = _fts_query(query)

    sql = f"""
    WITH
    v AS (
        SELECT rowid AS chunk_id,
               ROW_NUMBER() OVER (ORDER BY distance) AS rnk
        FROM chunks_vec
        WHERE embedding MATCH :qvec AND k = :pool
    ),
    f AS (
        SELECT chunk_id,
               ROW_NUMBER() OVER (ORDER BY bm25(chunks_fts)) AS rnk
        FROM chunks_fts
        WHERE chunks_fts MATCH :q
        LIMIT :pool
    ),
    fused AS (
        SELECT COALESCE(v.chunk_id, f.chunk_id) AS chunk_id,
               (CASE WHEN f.rnk IS NULL THEN 0 ELSE :wf / (:rk + f.rnk) END) +
               (CASE WHEN v.rnk IS NULL THEN 0 ELSE :wv / (:rk + v.rnk) END)
                   AS rrf
        FROM v
        FULL OUTER JOIN f ON v.chunk_id = f.chunk_id
    )
    SELECT c.chunk_id, c.doc_id, c.source, c.path, c.rel_path, c.title,
           c.ord, c.content, c.lint_flag, fused.rrf, c.mtime
    FROM fused
    JOIN chunks c ON c.chunk_id = fused.chunk_id
    WHERE c.source IN ({src_ph})
    ORDER BY fused.rrf DESC
    LIMIT :poollim
    """
    params = {
        "qvec": qvec, "q": fts_q, "pool": pool,
        "wf": w_fts, "wv": w_vec, "rk": RRF_K,
        "poollim": max(k * 4, pool),
    }
    for i, s in enumerate(src):
        params[f"s{i}"] = s
    cur = conn.execute(sql, params)
    now = time.time()
    peak_recency = _RECENCY_W / RRF_K
    results = []
    for r in cur.fetchall():
        flag = r[8]
        weight = _LINT_WEIGHT.get(flag, 0.8) if lint_downweight else 1.0
        source = r[2] or ""
        rel_path = (r[4] or "").replace("\\", "/")
        # Source/path prior: evergreen wiki + memory beat raw transcript dumps.
        if source == "wiki":
            weight *= 1.20
        elif source == "memory":
            weight *= 1.10
        elif source == "observation":
            weight *= 1.00
        elif source == "obsidian":
            if "/Meetings/Transcripts/" in f"/{rel_path}" or rel_path.endswith(" - Transcript.md"):
                weight *= 0.70
            elif "/Meetings/" in f"/{rel_path}":
                weight *= 0.90
            else:
                weight *= 0.95
        mtime = r[10]
        if mtime:
            age_days = max(0.0, (now - mtime) / 86400.0)
            recency = peak_recency * (0.5 ** (age_days / _RECENCY_HALFLIFE_DAYS))
        else:
            recency = 0.0
        results.append(
            {
                "chunk_id": r[0], "doc_id": r[1], "source": r[2],
                "path": r[3], "rel_path": r[4], "title": r[5],
                "ord": r[6], "content": r[7], "lint_flag": flag,
                "score": r[9] * weight + recency,
            }
        )
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:k]


# ── Stats ────────────────────────────────────────────────────────────────────
def corpus_stats(conn: sqlite3.Connection) -> dict:
    out = {"chunks": 0, "by_source": {}, "docs": 0}
    try:
        out["chunks"] = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        out["docs"] = conn.execute(
            "SELECT COUNT(DISTINCT doc_id) FROM chunks"
        ).fetchone()[0]
        for s, n in conn.execute(
            "SELECT source, COUNT(*) FROM chunks GROUP BY source"
        ):
            out["by_source"][s] = n
    except sqlite3.OperationalError:
        pass
    return out


# ── DB-only source durability ────────────────────────────────────────────────
# 'memory' and 'observation' chunks have NO file on disk (path IS NULL): the
# mnemosyne plugin / KG synthesis write them straight into the DB. A full-DB
# rebuild that re-walks only the filesystem roots (wiki + obsidian) silently
# orphans them — exactly how conversation capture was lost on 2026-06-22. These
# helpers snapshot those sources to a sidecar JSONL and restore them idempotently,
# so a filesystem re-walk is never the sole authority for a source that has no
# filesystem.
DB_ONLY_SOURCES = ("memory", "observation")


def export_db_only(conn: sqlite3.Connection, out_path: os.PathLike | str,
                   sources: Sequence[str] = DB_ONLY_SOURCES) -> int:
    """Snapshot every DB-only doc (full text reconstructed from its chunks, in
    chunk order) to a JSONL file via an atomic rename. Read-only on the DB.
    Returns the number of docs written."""
    qm = ",".join("?" * len(sources))
    rows = conn.execute(
        f"""SELECT doc_id, MAX(source) AS source, MAX(title) AS title,
                   MAX(rel_path) AS rel_path, MAX(mtime) AS mtime,
                   group_concat(content, char(10)) AS text
            FROM (SELECT doc_id, source, title, rel_path, mtime, content
                  FROM chunks WHERE source IN ({qm}) ORDER BY doc_id, ord)
            GROUP BY doc_id""",
        tuple(sources),
    ).fetchall()
    tmp = f"{out_path}.tmp"
    n = 0
    with open(tmp, "w") as f:
        for doc_id, source, title, rel_path, mtime, text in rows:
            if not (text or "").strip():
                continue
            f.write(json.dumps({
                "doc_id": doc_id, "source": source, "title": title,
                "rel_path": rel_path, "mtime": mtime, "text": text,
            }, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, out_path)
    return n


def import_db_only(conn: sqlite3.Connection, in_path: os.PathLike | str) -> dict:
    """Re-upsert DB-only docs from a JSONL snapshot. Idempotent: upsert_doc's
    content-SHA guard 'skip's unchanged docs (no re-embed). Returns a tally."""
    tally = {"indexed": 0, "skipped": 0, "empty": 0, "error": 0}
    with open(in_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                if d.get("source") not in SOURCES or not (d.get("text") or "").strip():
                    continue
                r = upsert_doc(conn, doc_id=d["doc_id"], source=d["source"],
                               text=d["text"], title=d.get("title"),
                               rel_path=d.get("rel_path"), mtime=d.get("mtime"))
                tally[r] = tally.get(r, 0) + 1
            except Exception:
                tally["error"] += 1
    return tally


# ── Selftest ─────────────────────────────────────────────────────────────────
def _selftest() -> int:
    print("unified_index selftest — in-memory, real fastembed + vec0")
    conn = connect(":memory:")
    init_schema(conn)
    docs = [
        ("wiki", "wiki:primal500/churn.md",
         "# Primal500 Churn\nCohort retention drops sharply after day 7. "
         "First-purchase lag tracking feeds the auto-approve cleanup cron."),
        ("obsidian", "obsidian:Babylon/equity.md",
         "# Babylon Equity Memo\nUS-LLC + Spanish-resident holder; SL structure "
         "and Modelo 720 reporting obligations under the Beckham regime."),
        ("memory", "memory:fact:42",
         "Merlin prefers agent-native Printing Press CLIs over MCPs for external "
         "service integration."),
    ]
    for source, did, txt in docs:
        st = upsert_doc(conn, doc_id=did, source=source, text=txt,
                        title=did, kind="fact" if source == "memory" else "markdown")
        print(f"  upsert {did:32s} -> {st}")
    print("  stats:", corpus_stats(conn))

    ok = True
    cases = [
        ("retention after day 7", "wiki:primal500/churn.md"),
        ("Spanish tax Beckham SL", "obsidian:Babylon/equity.md"),
        ("Printing Press over MCP", "memory:fact:42"),
    ]
    for q, want in cases:
        res = hybrid_search(conn, q, k=3)
        top = res[0]["doc_id"] if res else None
        flag = "OK " if top == want else "FAIL"
        if top != want:
            ok = False
        print(f"  [{flag}] q={q!r:34s} top={top}")

    # idempotency: re-upsert unchanged → skipped
    st = upsert_doc(conn, doc_id=docs[0][1], source="wiki", text=docs[0][2],
                    kind="markdown")
    print(f"  idempotent re-upsert -> {st} (expect 'skipped')")
    ok = ok and st == "skipped"

    # source filter isolates the corpus
    only_mem = hybrid_search(conn, "integration", sources=["memory"], k=5)
    iso = all(r["source"] == "memory" for r in only_mem)
    print(f"  source-filter isolation: {'OK' if iso else 'FAIL'}")
    ok = ok and iso

    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        raise SystemExit(_selftest())
    print(__doc__)
