# Architecture

## Shape

```
markdown folders / agent facts
        |
        v
  upsert_doc (chunk + embed)
        |
        v
 SQLite: chunks + chunks_fts + chunks_vec
        |
        v
 hybrid_search (BM25 + vector + RRF + weights)
        |
        v
 agent / CLI opens source path for full text
```

## Why hybrid

- Exact IDs, slugs, product names → lexical  
- Paraphrase / “how do we…” → vector  
- RRF fuses ranks without brittle score calibration  

## Weights (current defaults in core)

- wiki ×1.20  
- memory ×1.10  
- observation ×1.00  
- normal capture notes ×0.95  
- meeting notes ×0.90  
- raw transcripts ×0.70  
- light recency tie-break  

## Failure modes to design against

1. Fresh docs, stale index → filesystem fallback or shorter reindex cadence  
2. Transcript mass drowns truth → weights + dual-vault discipline  
3. Worker timeout on full re-embed → dirty-only + wall clock  
4. Wrong interpreter without `load_extension` → vector arm dead  

## Porting to multi-tenant products

Copy principles, not this SQLite file:

- hybrid retrieval  
- capture vs truth  
- type/status weights  
- dirty-only indexing  
- loud freshness health  

Implement with Postgres + `pgvector` + `pg_trgm` + RLS.
