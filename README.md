# mnemosyne-index

Local-first **hybrid memory** for agents and personal knowledge bases.

- **Keyword arm:** SQLite FTS5 / BM25  
- **Vector arm:** [`sqlite-vec`](https://github.com/asg017/sqlite-vec)  
- **Fusion:** Reciprocal Rank Fusion (k=60)  
- **Embeddings:** local [`fastembed`](https://github.com/qdrant/fastembed) `mixedbread-ai/mxbai-embed-large-v1` (1024-d, ONNX, no Torch)  
- **No hosted vector DB required**

This is a sanitized extract of the retrieval core used in Merlin's Hermes/mnemosyne stack. It is **single-user / local**. For multi-tenant product work, see Company Brain patterns (Postgres + RLS + typed objects), not this package as-is.

## Install

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .
```

System Python on macOS often cannot `enable_load_extension`. Prefer a normal CPython venv (or any build with extension loading enabled).

## Quickstart

```bash
export MNEMOSYNE_DB=./demo.db

# index one or more markdown folders
mnemosyne-index index ~/notes ~/wiki --source notes

# hybrid search
mnemosyne-index search "how does billing work" -k 5 --snippets

# stats
mnemosyne-index stats
```

Python API:

```python
from mnemosyne_index import connect, init_schema, upsert_doc, hybrid_search

conn = connect("./demo.db")
init_schema(conn)
upsert_doc(
    conn,
    source="notes",
    doc_id="notes:hello.md",
    content="# Hello\n\nBilling runs on the 1st.",
    path="/tmp/hello.md",
    rel_path="hello.md",
    title="Hello",
    mtime=0,
    kind="markdown",
)
for hit in hybrid_search(conn, "billing schedule", k=5):
    print(hit["score"], hit["rel_path"], hit["title"])
```

## Design notes

### Dual-vault contract (recommended)

| Store | Role |
|---|---|
| Capture vault | meetings, journals, raw notes |
| Evergreen wiki | current operating truth, revise in place |

Do not rank raw transcripts equal to curated truth. This package includes source/path priors in `hybrid_search` (wiki > memory > normal notes > transcripts).

### Ops lessons baked into the parent stack

1. Dirty-only re-embed via content SHA  
2. Worker wall-clock under scheduler timeout  
3. Single-instance flock  
4. Loud healthchecks (silent success, noisy failure)  
5. Index is recall; open the source file for full text  

See `docs/architecture.md` and `examples/cron/`.

## What this is not

- Multi-tenant ACL / RLS  
- Company Brain object store  
- Automatic truth rewriting  
- A hosted SaaS  

## Status

**0.1.0 Phase 0/1 extract.** Core search + upsert + CLI work. Hermes plugin adapter and polished dirty-only worker examples are next.

## License

MIT
