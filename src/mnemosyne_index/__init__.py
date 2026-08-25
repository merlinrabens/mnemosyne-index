"""mnemosyne-index: local-first hybrid memory (FTS5 + sqlite-vec + RRF)."""

from .core import (
    EMBED_DIM,
    MODEL_ID,
    RRF_K,
    connect,
    corpus_stats,
    delete_doc,
    embed_texts,
    hybrid_search,
    init_schema,
    upsert_doc,
)
from .adapter import MnemosyneMemory

__all__ = [
    "MODEL_ID",
    "EMBED_DIM",
    "RRF_K",
    "connect",
    "init_schema",
    "upsert_doc",
    "delete_doc",
    "hybrid_search",
    "corpus_stats",
    "embed_texts",
    "MnemosyneMemory",
]

__version__ = "0.1.0"
