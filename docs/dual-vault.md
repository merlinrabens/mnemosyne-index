# Dual-vault pattern

## Idea

Two stores, opposite jobs:

1. **Capture** — high volume, append-friendly, messy, human PARA / meetings  
2. **Evergreen** — low volume, revise-in-place, current operating truth  

Agents may read both. Writes to capture go through structured pipelines. Writes to evergreen revise the current page, not dated status dumps.

## Why it matters for retrieval

If you dump everything into one unweighted vector index, meeting transcripts win by volume. Your “system of record” pages lose.

## Practical rules

- Index both  
- Weight evergreen higher  
- Downweight `Meetings/Transcripts`  
- Answer from evergreen first when the question is “what is true now?”  
- Use capture when the question is “what was said / when?”  

## Company Brain translation

| Dual vault | Brain |
|---|---|
| Capture | Signals / raw transcripts |
| Evergreen | typed Objects (Decision, Risk, Action) |
| Weighting | type + status priors |
| Lint gate | schema + approval workflow |
