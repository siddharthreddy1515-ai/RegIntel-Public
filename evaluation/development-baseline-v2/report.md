# First development retrieval benchmark

Frozen revision `iam-policy-eval-v2`. Both reviewed exports matched the development tasks, document/version IDs, source hashes, ordered inventory fingerprints and L6 index contents. Five cases per policy, all AI-assisted human reviews. Nine positives, one CMU document-specific no-match, zero requirement-policy reviews.

Document-filtered retrieval searches 9 CMU or 39 Texas State chunks. Split-wide retrieval searches their union of 48 using the same stored vectors. Sparse corpus statistics follow each search scope. Split-wide scores give credit only for designated document evidence. Other-document hits are unjudged for general semantic relevance.

The existing TF-IDF, BM25, exact cosine, RRF (k=60, depth 20) and optional L2 cross-encoder over the fused shortlist were run unchanged on CPU. The JSON records model revisions, hashes, software versions, scores and per-query diagnostics.

## Positive retrieval and warm latency

Each row averages nine answerable queries equally. Precision divides by requested k even when fewer chunks are available. MRR and nDCG use the repository’s binary metrics. Latency uses all ten queries, one warm-up per query/mode/scope/k followed by five timed searches each (50 samples per cell). Median and nearest-rank p95 include query encoding and reranking when applicable. All repetitions matched the recorded ranking prefixes.

### Document search

| Mode | k | Recall | Precision | MRR | nDCG | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| tfidf | 1 | 0.278 | 0.333 | 0.333 | 0.333 | 0.055 | 0.107 |
| tfidf | 3 | 0.944 | 0.333 | 0.648 | 0.696 | 0.054 | 0.067 |
| tfidf | 5 | 1.000 | 0.222 | 0.648 | 0.726 | 0.055 | 0.082 |
| tfidf | 10 | 1.000 | 0.111 | 0.648 | 0.726 | 0.055 | 0.072 |
| bm25 | 1 | 0.500 | 0.556 | 0.556 | 0.556 | 0.067 | 0.157 |
| bm25 | 3 | 1.000 | 0.370 | 0.759 | 0.813 | 0.068 | 0.152 |
| bm25 | 5 | 1.000 | 0.222 | 0.759 | 0.813 | 0.070 | 0.172 |
| bm25 | 10 | 1.000 | 0.111 | 0.759 | 0.813 | 0.064 | 0.165 |
| dense | 1 | 0.722 | 0.778 | 0.778 | 0.778 | 16.708 | 19.574 |
| dense | 3 | 1.000 | 0.370 | 0.889 | 0.918 | 16.089 | 18.968 |
| dense | 5 | 1.000 | 0.222 | 0.889 | 0.918 | 16.634 | 20.856 |
| dense | 10 | 1.000 | 0.111 | 0.889 | 0.918 | 16.480 | 19.500 |
| hybrid | 1 | 0.944 | 1.000 | 1.000 | 1.000 | 16.254 | 20.563 |
| hybrid | 3 | 1.000 | 0.370 | 1.000 | 1.000 | 14.913 | 20.861 |
| hybrid | 5 | 1.000 | 0.222 | 1.000 | 1.000 | 17.414 | 22.323 |
| hybrid | 10 | 1.000 | 0.111 | 1.000 | 1.000 | 17.197 | 20.782 |
| reranked | 1 | 0.833 | 0.889 | 0.889 | 0.889 | 254.140 | 557.145 |
| reranked | 3 | 0.889 | 0.333 | 0.889 | 0.889 | 248.291 | 569.091 |
| reranked | 5 | 1.000 | 0.222 | 0.917 | 0.937 | 257.040 | 543.122 |
| reranked | 10 | 1.000 | 0.111 | 0.917 | 0.937 | 248.582 | 568.125 |

### Split search

| Mode | k | Recall | Precision | MRR | nDCG | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| tfidf | 1 | 0.167 | 0.222 | 0.222 | 0.222 | 0.112 | 0.167 |
| tfidf | 3 | 0.889 | 0.333 | 0.519 | 0.605 | 0.106 | 0.162 |
| tfidf | 5 | 1.000 | 0.222 | 0.546 | 0.653 | 0.105 | 0.164 |
| tfidf | 10 | 1.000 | 0.111 | 0.546 | 0.653 | 0.109 | 0.164 |
| bm25 | 1 | 0.389 | 0.444 | 0.444 | 0.444 | 0.100 | 0.166 |
| bm25 | 3 | 1.000 | 0.370 | 0.704 | 0.771 | 0.109 | 0.175 |
| bm25 | 5 | 1.000 | 0.222 | 0.704 | 0.771 | 0.095 | 0.170 |
| bm25 | 10 | 1.000 | 0.111 | 0.704 | 0.771 | 0.100 | 0.189 |
| dense | 1 | 0.722 | 0.778 | 0.778 | 0.778 | 16.706 | 19.101 |
| dense | 3 | 0.889 | 0.333 | 0.833 | 0.848 | 15.934 | 18.493 |
| dense | 5 | 1.000 | 0.222 | 0.856 | 0.891 | 14.481 | 19.103 |
| dense | 10 | 1.000 | 0.111 | 0.856 | 0.891 | 15.768 | 19.508 |
| hybrid | 1 | 0.833 | 0.889 | 0.889 | 0.889 | 15.841 | 19.545 |
| hybrid | 3 | 1.000 | 0.370 | 0.944 | 0.959 | 15.391 | 20.519 |
| hybrid | 5 | 1.000 | 0.222 | 0.944 | 0.959 | 14.673 | 18.662 |
| hybrid | 10 | 1.000 | 0.111 | 0.944 | 0.959 | 15.772 | 19.046 |
| reranked | 1 | 0.722 | 0.778 | 0.778 | 0.778 | 500.782 | 570.763 |
| reranked | 3 | 0.889 | 0.333 | 0.833 | 0.848 | 508.675 | 608.199 |
| reranked | 5 | 1.000 | 0.222 | 0.861 | 0.896 | 508.336 | 578.644 |
| reranked | 10 | 1.000 | 0.111 | 0.861 | 0.896 | 506.628 | 617.793 |

## Completeness, no-match and failure cases

CMU r05 requires both the agent definition and its applicability clause. Each entry below is the first tested cutoff with both facets. A single highly ranked facet counts as incomplete. The no-match column lists the number of hits for CMU r04 at k=1/3/5/10. In split-wide search this tests behavior on a document-specific no-match prompt; corpus-wide absence has not been judged.

| Scope | Mode | Both facets by k | No-match hits | Missed evidence at k=10 |
|---|---|---:|---|---|
| document | tfidf | 5 | 1/3/5/6 | none |
| document | bm25 | 3 | 1/3/5/6 | none |
| document | dense | 3 | 1/3/5/9 | none |
| document | hybrid | 3 | 1/3/5/9 | none |
| document | reranked | 3 | 1/3/5/9 | none |
| split | tfidf | 3 | 1/3/5/10 | none |
| split | bm25 | 3 | 1/3/5/10 | none |
| split | dense | 3 | 1/3/5/10 | none |
| split | hybrid | 3 | 1/3/5/10 | none |
| split | reranked | 3 | 1/3/5/10 | none |

Review-rationale distractors tracked in results.json are CMU r04 (policy maintenance and exception reviews), Texas State r01 (contractor versus guest) and Texas State r03 (general shared-account controls versus membership authority). Each query records which of these was returned at each cutoff. This diagnostic list is non-exhaustive. Null relevant ranks mean absent from the returned top ten.

## Setup and reproducibility

Single-process setup seconds, outside all warm measurements:

- `load_npz_cmu-information-security`: 0.0063
- `load_npz_txstate-iam`: 0.0038
- `assemble_split_dense`: 0.0005
- `load_encoder`: 14.8484
- `load_reranker`: 0.0946
- `build_sparse_cmu-information-security`: 0.0018
- `build_sparse_txstate-iam`: 0.0158
- `build_sparse_split`: 0.0138

Dense corpus encoding was reused from the frozen indexes. The revision 2 corpus build previously measured 0.2314 s (CMU) and 1.1898 s (Texas State) for combined chunking, embedding and sparse indexing. Those historical costs are separate from this run’s snapshot load, split assembly and sparse index construction.

From the repository root, with the reviewed development pack and cached models:

```powershell
$env:HF_HOME = "$PWD\models\huggingface"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe scripts\benchmark_development.py
```

Timings depend on this host, cache and execution order. Five repetitions per query give a descriptive latency distribution. A single no-match and a single multi-passage case cannot estimate population performance. Only development judgments were used.

## Selected query diagnostics

- Document search: the contractor notice-period evidence ranked 1 with hybrid and 4 after reranking. For group membership authority, BM25 ranked the general shared-account controls distractor 1.
- Split search: the contractor notice-period evidence ranked 1 with hybrid and 4 after reranking. For group membership authority, BM25 ranked the general shared-account controls distractor 1.
