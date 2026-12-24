# Retrieval experiments

## SciFact test results

![Document retrieval quality and warm end-to-end latency](assets/quality.svg)

| Method | nDCG@10 | Recall@10 | Precision@10 | MRR@10 | Live p50 / p95 ms |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.6419 | 0.7645 | 0.0843 | 0.6067 | 11.6 / 18.0 |
| L3 | 0.5671 | 0.7150 | 0.0790 | 0.5299 | 62.5 / 272.8 |
| L6 | 0.6649 | 0.8083 | 0.0910 | 0.6255 | 66.3 / 265.1 |
| R10-10 | 0.6916 | 0.8382 | 0.0933 | 0.6487 | 82.1 / 276.0 |
| R20-20 | 0.6882 | 0.8344 | 0.0927 | 0.6469 | control only |
| CE2-10 | 0.6776 | 0.8382 | 0.0933 | 0.6313 | 191.9 / 378.2 |
| control | 0.6687 | 0.8241 | 0.0917 | 0.6268 | control only |
| CE6-10 | 0.7003 | 0.8382 | 0.0933 | 0.6637 | 383.2 / 559.5 |

R denotes sparse and dense fusion depths. CE uses R10-10 and scores ten
documents. The control reranks 20 from R20-20 with L2. At cap ten,
reranking cannot improve Recall@10 because the candidate set is fixed.
The aggregate JSON contains every cutoff, group and comparison. The
TREC checker agreed within 1e-10 across 55,440 per-query metric values
including train, sensitivity, test and frozen document-filtered IAM.
All 120 warm top-ten replay lists matched.

| nDCG@10 comparison | Difference | Relative | 95% paired interval | Wins / ties / losses |
|---|---:|---:|---|---|
| L6 minus L3 | +0.0978 | +17.3% | +0.0649 to +0.1323 | 86 / 175 / 39 |
| L6 minus BM25 | +0.0230 | +3.6% | -0.0149 to +0.0611 | 77 / 163 / 60 |
| R10-10 minus BM25 | +0.0498 | +7.8% | +0.0260 to +0.0740 | 71 / 194 / 35 |
| R10-10 minus L6 | +0.0267 | +4.0% | +0.0042 to +0.0493 | 62 / 186 / 52 |
| R20-20 minus R10-10 | -0.0034 | -0.5% | -0.0103 to +0.0032 | 11 / 265 / 24 |
| CE2-10 minus R10-10 | -0.0140 | -2.0% | -0.0375 to +0.0091 | 48 / 188 / 64 |
| CE6-10 minus R10-10 | +0.0086 | +1.2% | -0.0146 to +0.0315 | 51 / 198 / 51 |
| CE6-10 minus CE2-10 | +0.0227 | +3.3% | +0.0042 to +0.0403 | 53 / 215 / 32 |

**Decision.** Prefer L6 fusion with 10 candidates per leg and return ten
for this corpus. Recall falls from .838 to .777 at five and .704 at
three. Keep BM25 for CPU latency and the existing IAM hybrid depth 20
with three initial passages for review. The depth difference is uncertain.
L6 beat L3 here, but architecture, pretraining and objectives differ.
L6 alone did not clearly beat BM25. Fusion beat both on average. L2
regressed on both benchmarks. CE6 beat CE2 but its gain over fusion is
uncertain at nearly five times the median cost. Leave reranking off
unless a separately validated workflow values early placement enough.
No inference about assessment accuracy or change-impact accuracy follows.

## Query groups

Test has 339 positives for 300 queries (4 / 12 / 29 terms, median overlap
.571). No normalized duplicate pairs within test, three near pairs and
two normalized matches against train, neither in the 60 selection queries.
No query exceeded 128 tokens. Neither split labels no-match cases or hard
negatives. Thirty test queries had no credited top-ten hit under any run.

| Group | n | BM25 | L3 | L6 | RRF | CE2 | CE6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| low | 101 | 0.275 | 0.387 | 0.460 | 0.407 | 0.431 | 0.445 |
| medium | 108 | 0.728 | 0.567 | 0.677 | 0.747 | 0.697 | 0.730 |
| high | 91 | 0.947 | 0.767 | 0.878 | 0.942 | 0.928 | 0.949 |
| shortQ | 170 | 0.656 | 0.541 | 0.651 | 0.693 | 0.683 | 0.700 |
| longQ | 130 | 0.623 | 0.601 | 0.683 | 0.690 | 0.671 | 0.700 |
| shortD | 151 | 0.603 | 0.548 | 0.644 | 0.661 | 0.674 | 0.683 |
| longD | 149 | 0.681 | 0.586 | 0.686 | 0.722 | 0.681 | 0.718 |
| single | 277 | 0.655 | 0.576 | 0.672 | 0.704 | 0.687 | 0.708 |
| multiple | 23 | 0.479 | 0.462 | 0.582 | 0.546 | 0.568 | 0.607 |

These descriptive nDCG@10 slices overlap. L6 leads fusion at low overlap,
but low overlap alone does not establish semantic difficulty. Multiple
positives are uncommon and repeated topics may weaken query independence.

## Frozen protocol

Does dense beat BM25, does fusion beat either component, does reranking pay
for its cost, does larger mean better, how sensitive are results to depth,
which query groups differ and does the IAM ordering transfer to science?

Use [BEIR SciFact](https://github.com/beir-cellar/beir) archive MD5
5f7d1de60b170fc8027bb7898e2efca1, SHA256
536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165.
IAM v2 frozen results SHA256 e64d8d17d8bd872d02f94eb44723c8ffc5d2f333e15d95fa0c8248718b9027b9
for results.json. No IAM tuning. Seed 42, sorted IDs shuffled
with Python random. Pilot first 3 train queries on 100 documents, then
first 60 train queries against all documents for bounded CPU sensitivity.
Test all official test queries once after saving depth choices.

| CPU model | Hugging Face revision |
|---|---|
| sentence-transformers/paraphrase-MiniLM-L3-v2 | 4ca70771034acceecb2e72475f72050fcdde4ddc |
| sentence-transformers/all-MiniLM-L6-v2 | 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 |
| cross-encoder/ms-marco-MiniLM-L2-v2 | 1b5cd67b15209f24824c50370e0397743aa9b787 |
| cross-encoder/ms-marco-MiniLM-L6-v2 | 233902d25c440f23af6f7d6e94d2946bac0bee0a |

Windows 11 Ryzen 7 7445HS, 16 GB installed, Python 3.12.16, NumPy 2.5.5,
Sentence Transformers 5.7.0, Transformers 4.57.6, Torch 2.15.0 CPU four threads,
OpenBLAS one, batches 16. Title, newline, abstract. BM25 full documents
(k1 1.5, b .75), exact cosine max over shared contiguous word windows
within 128 WordPieces including specials. Cross-encoders score the
highest L6 cosine window per candidate, even for lexical-only candidates.
No query truncation. Lexicographic ID ties. RRF 60, BM25 + L6.
Vary each leg separately at 10/20/50 holding the other at 20, also vary
both together. Choose smallest symmetric depth within .005 mean nDCG@10
of best symmetric train result. At that fusion depth choose smallest
L2 shortlist within .005 of best across 10/20/50 (capped by union).
Use same pool for both rerankers. Smaller pools proxy lower cost.
Retain 20/20 fusion and L2 depth 20 as controls.

Binary macro nDCG@10 primary, precision (requested denominator), recall,
reciprocal rank and log2-discounted normalized gain at 1/3/5/10.
No-match separate. Paired query bootstrap percentile 95% intervals,
2,000 draws, seed 42, exploratory without multiplicity correction.
Train tertiles of mean fraction of unique RegIntel query terms covered
by relevant documents and train medians for query and mean relevant
document term lengths define groups (ties go lower). Also single vs
multiple positives. Sparse judgments, unjudged treated as zero credit.
First 20 shuffled test queries, one warm-up then live component timings
with perf_counter, summed per query before percentiles. Cached scores
only for quality reuse. Report Windows process peak working set.
No application default changes.

## Retrieval audit and scope

RegIntel counts casefolded alphanumeric terms using the ingestion tokenizer.
TF-IDF uses smoothed IDF and raw counts, BM25 positive log IDF and document
length normalization. Both use postings and repeated query terms. A scoped
retriever rebuilds postings and statistics on matching metadata only. Exact
NumPy cosine scores every row but excludes IDs **before** sorting and cutting.
Hybrid fuses the two scoped lists and reranks only their shortlist. Higher
scores win, then ascending IDs. Assessment rejects a mismatched source or
version before provider invocation. The filter controls returned evidence,
not access to underlying index bytes. No ranking defect required a change.

SciFact uses original document IDs. Dense ties use the composite document ID and zero-padded source offset and each
document contributes once. Same 128-token envelope for both encoders
isolates the comparison from window size but underuses L6's 256-token limit.
The rerankers have 512-token pair limits. All encoded inputs are length
checked. Max pooling can favor long abstracts, and a single best window
may omit a qualification. These are document retrieval results only.

## Coverage

Length summaries give minimum / median / maximum RegIntel terms. Near pairs
have at least 0.90 unique-term Jaccard including normalized exact duplicates.
This screening ignores meaning. Lexical coverage includes common terms.

- SciFact documents 34 / 206 / 1541. Without splitting, 5,073 of 5,183
  (97.9%) exceed L3 and 3,681 (71.0%) exceed L6. No near document pairs.
  The 16,434 windows preserve every character. Train has 809 queries
  (3 / 12 / 39), 919 positive links, 732 single and 77 multi, median
  lexical coverage .571, two normalized duplicate and 17 near pairs.
  Thresholds from all train queries are .468 and .667, 12 query terms
  and 190 relevant document terms.
- [IAM v2](../evaluation/development-baseline-v2/report.md) has five
  policies, two development policies (442 and 4,135 indexed terms).
  Their 48 chunks span 13 / 79 / 211 terms. 19 exceed L3, none L6.
  Ten queries (8 / 10.5 / 15) include eight single positives, one double
  and one document-specific no-match. Ten positive links, four diagnostic
  hard-negative links, median positive overlap .462. No near chunk or
  query pairs. AI-assisted human reviews are incomplete across policies.
  Every method returned hits on the no-match. Hybrid found both required
  passages by three. L2 demoted the notice-period passage from 1 to 4.
  The [aggregate file](../evaluation/scifact.json) includes descriptive
  IAM groups using its own positive tertiles and medians. Groups this
  small cannot support a comparative inference.

## Training sensitivity

| BM25 / L6 depth | nDCG@10 | Recall@10 |
|---|---:|---:|
| 10 / 10 | .694 | .867 |
| 10 / 20 | .695 | .867 |
| 20 / 10 | .692 | .867 |
| 20 / 20 | .686 | .850 |
| 20 / 50 | .681 | .833 |
| 50 / 20 | .684 | .842 |
| 50 / 50 | .681 | .833 |

The predeclared symmetric choice was **10 / 10**. One exception is train
query 606, relevant document 712078. Fused ranks at 10, 20 and 50 were
18, 18 and 7. A second rank contribution at greater depth could explain
the promotion. Reranking 10 versus the entire selected union (13–20
documents) scored .6941 versus .6965. Both larger caps exhausted that
union. The .005 tolerance selected **10**. A supplemental train-only
check used 50 / 50 to permit three distinct reranking depths without
revisiting the decision.

| L2 cap on fixed 50 / 50 | nDCG@10 | Recall@10 | Live rerank p50 / p95 ms |
|---|---:|---:|---:|
| 10 | .690 | .833 | 100 / 125 |
| 20 | .684 | .842 | 198 / 223 |
| 50 | .667 | .842 | 497 / 514 |

These rankings reuse the 50 scores per query. Timing uses fresh inference
at each depth on ten train queries following a warm-up. A slightly better
recall at 20 coincided with worse early placement.

## Examples from test

Each example has one positive. A dash means outside ten. CE columns use
the selected fusion pool. Possible mechanisms are hypotheses.

| Query / positive | BM25 | L3 | L6 | RRF | CE2 | CE6 | Interpretation |
|---|---:|---:|---:|---:|---:|---:|---|
| 294 / 10874408 | 1 | - | - | 1 | 2 | 2 | Seven of twelve terms match. Specific terms may distinguish the target better than a pooled representation. |
| 478 / 14767844 | - | 1 | 1 | 1 | 2 | 3 | Seven of 22 terms match. Related phrasing may help dense search. |
| 185 / 18340282 | 2 | - | 4 | 1 | 5 | 3 | Two votes lift the target. A partial window may hurt reranking. |
| 514 / 16256507 | - | 1 | 1 | 5 | 3 | 5 | BM25 rank 14 contributes nothing at depth ten. Shared distractors can outrank a single vote. |
| 415 / 6309659 | 5 | - | 7 | 5 | 3 | 1 | Joint query and passage scoring may help discriminate among neighbors. |
| 54 / 49556906 | 2 | 1 | 1 | 1 | 8 | 8 | Both rerankers demote the same window. Evidence outside that window may matter. |
| 1100 / 7662206 | 2 | 5 | 10 | 3 | 1 | 4 | A four-term query may underspecify intent even for the larger reranker. |
| 13 / 1606628 | - | - | - | - | - | - | L6 rank 26 and BM25 outside 50 exclude it from both test pools. A 408-term paper may dilute the signal. |

## Resource measurements

The offline pilot used 314 windows and three training queries. Scoring
20 pairs took 203 to 219 ms for L2 and 525 to 614 ms for L6. With four CPU
threads the full window preparation took 4.66 s, embedding took 194.6 s
for L3 and 356.5 s for L6. These one-time observations include concurrent
development activity. Each raw vector file occupies 24.1 MiB, or 48.1 MiB
for raw plus normalized arrays in memory. Sparse postings are memory-only.
Network transfers, imports and process startup are outside model load
and search intervals. An initial pilot with Hub retries was discarded.
The offline rerun used only cached files. All four vocabularies had
identical SHA-256 hashes. No input was silently shortened.

Test process peak working set was 740 MiB. Sparse build took 3.87 s
and RSS increased about 77 MiB. Cached model loads took 140 / 138 / 63 /
80 ms (L3, L6, CE2, CE6). Vector array builds took 58 / 66 ms plus
12 / 10 ms reads. First query embedding took 17 / 21 ms. Warm stage
p50 / p95 in ms were 8.6 / 13.3 for BM25, 8.6 / 10.1 and 14.4 / 18.5
for embedding, 52 / 250 and 52 / 257 for exact search including sorting
and collapse, .030 / .046 for fusion and 107 / 124 and 289 / 336 for
reranking. The JSON includes stage sums. The headline table uses a
separate contiguous replay on the same 20 queries. Tail estimates are
noisy and include Python overhead. No UI or network latency is included.

## Reproduction

Run from the checkout root with Python 3.12
and uv. Use an empty experiment folder for a new run. Keep Python assertions
enabled. The optional TREC checker lives outside the application environment.

```powershell
uv sync --locked --extra dense --extra ui
$py = ".\.venv\Scripts\python.exe"
$env:HF_HOME = "$PWD\models\huggingface"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "4"
$env:TOKENIZERS_PARALLELISM = "false"
Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
& $py scripts/scifact.py download
uv pip install --target data/evaluation/scifact-run/reference --no-deps pytrec-eval-terrier==0.5.11
$env:HF_HUB_OFFLINE = "1"
& $py scripts/scifact.py pilot
& $py scripts/scifact.py prepare
& $py scripts/scifact_report.py audit
& $py scripts/scifact.py train
& $py scripts/scifact.py sensitivity
& $py scripts/scifact.py test
& $py scripts/scifact.py replay
& $py scripts/scifact_report.py report
```

The ignored data/evaluation/scifact-run folder contains choice.json,
rankings and raw timings in train.json and test.json, per-query metrics,
live.json and summary.json. Compare ranking digests, not elapsed times.
Only the original archive with approved local development artifacts can
add `--iam` to the audit step. No IAM validation or test inputs are used.

[BEIR](https://github.com/beir-cellar/beir) by Thakur et al. packages
[SciFact](https://huggingface.co/datasets/allenai/scifact) by Wadden et al.
for retrieval. Respect CC BY-NC 2.0 and underlying publication rights.
No abstracts, claims, qrels or weights are distributed. The four pinned
model cards declare Apache-2.0. The aggregate measurements do not license
reuse of the underlying collections.

### Distribution boundary

This source tree contains dependency declarations and original benchmark
code. No dependency wheels are bundled. [PyMuPDF](https://pymupdf.readthedocs.io/en/latest/about.html)
is directly imported. [Artifex](https://artifex.com/licensing) offers AGPLv3
and commercial routes. The recommended open-source option requires owner
approval of AGPLv3, corresponding source, license and notice preservation
and review of network source-offer obligations. No license is assigned here.
Windows dependency metadata shows predominantly permissive BSD, Apache and
MIT terms including the main numerical and inference libraries. Check
file-level MPL obligations for certifi and tqdm, regex's combined terms
and bundled native notices before any binary distribution. The metadata
review cannot clear arbitrary future builds.
