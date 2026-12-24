# Evaluation

These historical runs are listed in implementation order. See the [final report](FINAL_REPORT.md) for the consolidated findings and completed assisted review.

Phase 1 validation on Windows, Python 3.12.16, PyMuPDF 1.28.2. Recorded on
2026-12-09. Tests use synthetic fixtures except for the four explicitly selected
genuine-source cases.

Final automated suite: **63 passed**, including all four real-source integration
cases. Ruff lint and format checks pass. Locked environment synchronization and
source/wheel builds succeed; the wheel was installed into a separate Python 3.12
environment and its bundled source catalog and isolated parser were smoke-tested.

## Real-source acceptance results

The metadata-only [record](../evaluation/phase1_results.json) contains exact hashes,
retrieval timestamps, source metadata, configuration IDs and check results.

| Genuine source | Format | Bytes | Segments | Fixed chunks | Structure chunks |
| --- | --- | ---: | ---: | ---: | ---: |
| [NIST CSF 2.0](https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf) | PDF | 1,518,858 | 32 pages | 57 | 67 |
| [CMU Information Security Policy](https://www.cmu.edu/policies/information-technology/information-security-policy.html) | HTML | 65,838 | 9 sections | 6 | 12 |

Both use 256-token windows with 32-token overlap. All 142 chunks across the four
processing runs carried parent/version references, provenance and page/section
spans. Every chunk reconstructed exactly from stored normalized segment slices.
Raw bytes matched the collected snapshots. Repeating every run preserved identifiers,
chunks and record counts: 2 documents, 2 versions, 4 processing runs, 142 chunks.
These counts describe ingestion output, not evidence relevance or semantic accuracy.

## Reproduction

The Phase 1 record used the original collection and parser. For a separate replay, use the [locked installation](../README.md#run-locally) and run `.\.venv\Scripts\regintel.exe collect` in a scratch checkout. The verification script writes the historical results path. Do not replace the frozen record.

```powershell
$env:REGINTEL_REAL_SOURCES = '1'
.\.venv\Scripts\python.exe -m pytest -q
Remove-Item Env:REGINTEL_REAL_SOURCES
.\.venv\Scripts\python.exe scripts\verify_phase1.py
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
```

The default offline suite skips four real-source cases. Enabling them makes missing,
changed or malformed local source files fail explicitly. Live website content can
change, so future counts/hashes need not match this record. Collection binds metadata
verification to the inspected byte hashes. To retain the original snapshots, keep
the ignored `data/raw/<source>/<sha256>/` folders.

Tests cover PDF/HTML/text parsing, Unicode and tokens, fixed/structure spans, coverage,
stable IDs, content/configuration changes, provenance, persisted duplicates, metadata
conflicts, transaction rollback, malformed/unsupported inputs, encrypted/image-only
PDFs, file/page/character/segment/chunk limits, parser timeout/crash, download failure
reporting, redirect restrictions, snapshot verification and CLI exit status.

## Future evaluation status

Five policy snapshots and their development, validation, and test assignments are
frozen in the [IAM evaluation corpus](../evaluation/iam/corpus.json). The starter
files have 25 unlabelled retrieval prompts and 25 unlabelled requirement-policy
pairs. Approximately 100 reviewed pairs, 30 verified impact cases and 30 separate
stress tests remain future targets.

## Phase 2 sparse retrieval

The Phase 2 suite passed all 73 tests, including the four genuine-source ingestion
cases. It checks hand-calculated TF-IDF and BM25 scores, an independent BM25 scorer
with matching IDF, corpus and query edge cases, and CLI search and evaluation.

The local Windows run used Python 3.12.16, the two Phase 1 source snapshots,
and their 79 structure-aware chunks. Six [unlabelled queries](../evaluation/phase2_latency_queries.json)
were timed at k=10 with 100 repetitions per query and method. Each query had one
warm-up. Timings include query preprocessing, scoring, sorting and hit creation.
Database loading, index construction and JSON serialization are outside the timed
section. The [recorded results](../evaluation/phase2_latency_results.json) are in milliseconds.

| Method | p50 (ms) | p95 (ms) |
| --- | ---: | ---: |
| Boolean AND | 0.01345 | 0.0252 |
| Boolean OR | 0.0200 | 0.0475 |
| TF-IDF | 0.0227 | 0.0671 |
| BM25 | 0.0224 | 0.0501 |

Quality evaluation is blocked because the corpus has no human-reviewed chunk
relevance judgments. The evaluator reports macro-averaged Recall@K, Precision@K,
MRR@K and binary nDCG@K for reviewed cases when supplied. Each query file is a JSON
array of objects with a `query` string. Reviewed cases also supply
`relevant_chunk_ids` and `reviewed_by`. Omit the IDs for unlabelled queries.
An explicit empty list is a reviewed no-match case. The evaluator reports those
cases separately from the four ranking metrics. Precision divides by K even
when fewer hits are returned. Use
independent human judgments, split by source document, and freeze test data
before tuning. The evaluator checks the presence of reviewer attribution and that
all judged chunk IDs belong to the selected corpus.

To reproduce the latency run from the repository root with the recorded Phase 1
ingestion runs in the database:

```powershell
$report = Get-Content evaluation/phase1_results.json -Raw | ConvertFrom-Json
$runArgs = @()
foreach ($source in $report.sources) {
    $run = $source.strategies | Where-Object { $_.configuration.strategy -eq 'structure' }
    $runArgs += @('--run', $run.version_id, $run.processing_id)
}
.\.venv\Scripts\regintel.exe evaluate evaluation/phase2_latency_queries.json --repetitions 100 @runArgs
```

## Phase 3 dense retrieval

Both pinned CPU models processed the same 79 structure-aware chunks and six
unlabelled Phase 2 queries on Windows, at batch size 16 with two PyTorch threads.
Each model ran in a fresh process. Index time is the median of three warm
embedding and in-memory builds. Query time includes embedding and cosine
search at k=10 over 60 warm samples. Peak memory is the Windows process peak
working set and includes the runtime and model.

| Model | Index build | Query p50 / p95 | Exact search p95 | Peak memory | Truncated chunks |
| --- | ---: | ---: | ---: | ---: | ---: |
| [MiniLM L3](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2) | 1.34 s | 6.02 / 7.32 ms | 0.254 ms | 491 MiB | 62 of 79 |
| [MiniLM L6](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 5.24 s | 10.92 / 13.69 ms | 0.242 ms | 576 MiB | 44 of 79 |

The raw and normalized 384-dimensional matrices occupy 242,688 bytes for each
model. The snapshot occupies about 0.91 MB with chunk text and provenance.
L6 is the default based on input coverage. The models use native limits of
128 and 256 tokens respectively. The latency run has no verified relevance
judgments, so retrieval quality remains unmeasured.

[L3 measurements](../evaluation/phase3_minilm-l3.json) ·
[L6 measurements](../evaluation/phase3_minilm-l6.json)

All 87 tests passed with `REGINTEL_DENSE_MODELS=1` and `REGINTEL_REAL_SOURCES=1`.
The opt-in model tests load both snapshots offline. The real-source CLI smoke
test builds a default index from SQLite, reloads it and returns source spans.

## Phase 4 tokenizer alignment and hybrid RAG

The original 79 chunks used the ingestion tokenizer's 256-token windows.
Counting each input with the actual embedding tokenizer, including special
tokens, gave a median of 265 and maximum of 334 tokens for both models.
The aligned build split the stored pages and sections, preserving the exact
normalized text via adjacent spans. Lengths were verified again before encoding.

| Model | Limit | Old over limit | Aligned chunks | Aligned max | Aligned over limit | Build median | Query p95 | Peak memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniLM L3 | 128 | 62 of 79 | 149 | 128 | 0 | 2.45 s | 8.32 ms | 502 MiB |
| MiniLM L6 | 256 | 44 of 79 | 85 | 256 | 0 | 5.01 s | 14.08 ms | 571 MiB |

Median build includes encoding and vector index construction, with separate
chunking timings of 0.080 s for L3 and 0.075 s for L6. Each model used its native
limit and the same underlying source snapshots. These are resource measurements,
and the default remains provisional. [Aligned L3](../evaluation/phase4_aligned_minilm-l3.json) ·
[Aligned L6](../evaluation/phase4_aligned_minilm-l6.json)

The five retrieval configurations ran on the same 85 aligned L6 chunks.
The existing six unlabelled CPU queries each ran once to warm up and ten
times to measure latency. Top k was 10, with 20 candidates per branch for
fusion and up to 20 fused candidates for reranking. Timings include query
embedding and reranking where used and exclude loading, indexing, and LLM calls.

| Mode | p50 (ms) | p95 (ms) |
| --- | ---: | ---: |
| TF-IDF | 0.0263 | 0.0448 |
| BM25 | 0.0298 | 0.0448 |
| Dense | 13.45 | 14.48 |
| Hybrid | 13.39 | 14.76 |
| Hybrid + reranker | 486.90 | 543.95 |

No human-verified relevance judgments were available. No quality scores or quality
improvements are reported. A live OpenAI response was not tested because the
environment had no key. The provider contract, failures, abstentions and citation
propagation were exercised with controlled responses. The real models and corpus
were tested with `REGINTEL_REAL_SOURCES=1`, `REGINTEL_DENSE_MODELS=1` and
`REGINTEL_HYBRID_MODELS=1`. All 93 tests passed.

With the models cached, use the run selection from Phase 2 above:

```powershell
$env:HF_HOME = "$PWD\models\huggingface"
.\.venv\Scripts\python.exe scripts\benchmark_dense.py minilm-l3 --output evaluation\phase4_aligned_minilm-l3.json
.\.venv\Scripts\python.exe scripts\benchmark_dense.py minilm-l6 --output evaluation\phase4_aligned_minilm-l6.json
.\.venv\Scripts\regintel.exe dense-build indexes\phase4.npz --offline @runArgs
.\.venv\Scripts\regintel.exe hybrid-evaluate evaluation\phase2_latency_queries.json indexes\phase4.npz --offline --repetitions 10
```

The benchmark used the pinned
[MiniLM L2 cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L2-v2)
on CPU. [Raw hybrid timings](../evaluation/phase4_hybrid_results.json)

## Pre-Phase 5 evaluation preparation

The frozen corpus contains five organizational documents. Four directly cover
IAM or logical access, and the existing CMU policy provides a broader
information-security baseline. All five passed hash checks and built review
indexes, with 119 chunks in total. The shared official NIST CSF 2.0 is a
reference only. See the [manual review workflow](../evaluation/iam/README.md).

The attempted Columbia access policy (`https://universitypolicies.columbia.edu/content/information-resource-access-control-and-log-management-policy`)
download returned HTTP 403 and is outside this corpus. Adding it in a future
corpus version would require manually downloading that exact publisher URL in a
browser and reviewing the resulting snapshot. The separately sourced Old
Dominion policy is included instead.

Unreviewed cases have null relevance. A reviewed empty relevance list means that
no chunk is relevant within the document being evaluated. Recall@K, Precision@K,
MRR@K, and nDCG@K use reviewed queries with at least one relevant chunk. For
reviewed no-match queries, each mode separately reports how many returned any
hits and the fraction returning zero hits. This measures retrieval behavior at
K. In particular, an exact dense top-K search can return candidates without
evidence, and this count does not measure grounded answer abstention.
Latency can use all supplied queries. A mode's ranking quality remains null
when no reviewed answerable queries are available.

All 50 annotation tasks are unlabelled. No accuracy, relevance, or reranking
improvement is established. Reranking stays explicitly opt-in for evaluation
and normal retrieval pending reviewed comparisons.

## Phase 5 policy assessment

Run the human review workflow before scoring a split. Supply a JSON array of
assess-command findings with one prediction per reviewed pair. Matching uses
document ID, version ID, framework version and outcome ID. Missing reviewed
predictions, duplicate findings and out-of-split findings raise errors.

```powershell
regintel assess-evaluate data/evaluation/iam/development/requirement_policy.json findings.json --split development
```

The confusion matrix uses human judgments as rows and predictions as columns,
including abstention. Accuracy counts exact matches across all four outcomes.
Per-class precision, recall and F1 cover the three alignment classes. Macro-F1
averages classes present in predictions or judgments. Coverage is the fraction
of reviewed pairs receiving a substantive classification. Selective accuracy
uses those classified pairs as its denominator. False assessment rate is the
number of incorrect substantive classifications divided by all reviewed pairs.
Undefined ratios are null.

Running the evaluator on the frozen tasks found zero reviewed pairs in each
split (10 development, 5 validation, 10 test unlabelled). Classification and
abstention performance are unmeasured. All 25 retrieval judgments also remain
unlabelled. Controlled fixtures test arithmetic and decision rules, including
a literal invoice excerpt marked irrelevant and opposed policy clauses. They
do not measure the provider's ability to identify either relation. A live
OpenAI assessment and human-verified semantic support accuracy remain unmeasured.

The full suite passed 110 tests in 51.96 seconds with real-source checks and
both cached-model test flags enabled. Fourteen controlled Phase 5 tests passed.
Ruff lint and formatting checks passed for the changed Python files.

## Corpus and evaluation revision 2

The [corpus audit](CORPUS_AUDIT.md) records before-and-after structural checks and CPU measurements. The [revision 2 review protocol](../evaluation/iam-v2/README.md) defines binary relevance, document-specific absence, multi-passage completeness and annotation provenance. These measures do not establish ranking quality.

## Frozen development baseline

Only the aggregate report is distributed. The original ranking JSON remains private. SHA-256:

- report.md: b23bc3af63192b68738c68606ac7052eab2933da8cb46191dedbdbddb37d10d0
- results.json: e64d8d17d8bd872d02f94eb44723c8ffc5d2f333e15d95fa0c8248718b9027b9

External review reported agreement on 160 aggregate quality metrics and 240 displayed cells, with no duplicate IDs in 100 rankings. New runs write to data/evaluation/development-baseline-replay. Hybrid remains the provisional default, BM25 the lightweight baseline, and reranking opt-in. No parameter tuning on this ten-query pilot.

Deferred: generalized evidence-facet completeness, more diverse benchmarks, improved latency measurement with raw sample retention, memory and scalability measurement, and contextual heading retrieval experiments.

## Development assessment calibration

Use the prepared revision 2 development captures, inventories, NPZ indexes and cached
MiniLM L6 model. From the repository root, generate the single local file and show its path.

```powershell
$env:HF_HOME = "$PWD\models\huggingface"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe scripts\prepare_assessment_review.py
Resolve-Path .\data\evaluation\iam-v2\development\assessment-calibration.md
```

Only **Texas State PR.AA-03** and **CMU PR.AA-02** are included. The generator
reads the pinned CSF 2.0 PDF and both HTML captures, verifies complete ordered
coverage and displays original nonblank lines with outer whitespace trimmed.
It refuses mismatched inventories, empty searches, completed calibration cases
or replacement of an edited file. Keep the older worksheet separate.

Three authentication questions and four proofing and binding questions each use
the existing document/version-filtered hybrid defaults. Ranked links point into
the complete policies. A passage appears once regardless of how many questions
retrieve it. Review adjacent text, scope, exceptions and references. Any passage
can be selected. These searches are separate from the frozen retrieval pilot.

Record evidence, the initial whole-outcome judgment and reasoning in a working
copy before seeking a classification suggestion. Record prior exposure, any AI
assistance and revisions. The file includes no suggestions or automatic submission.
The generator never writes annotations. Complete policy text stays in ignored local
storage. Reuse permission requires confirmation.

For later human review validation, the existing evidence list permits multiple
entries with optional `relation` values `SUPPORTS`, `CONTRADICTS` or `CONTEXT`.
The short keys resolve to full chunk IDs. Human `NOT_ADDRESSED` requires reviewer,
date, rationale and `full_policy_review_version_id` matching the document on export.
This records an attestation. It cannot prove the review was adequate. The automated
assessor abstains on proposed absence. See the [rubric](ASSESSMENT_AUDIT.md#proposed-human-decision-rules).

Set `$env:REGINTEL_CALIBRATION = "1"` with the same model cache settings to include
the prepared-source tests in `tests/test_assessment_calibration.py`.

## Development assessment batch 2

With the same model cache settings, run the generator from the repository root.

```powershell
.\.venv\Scripts\python.exe scripts\prepare_assessment_review.py --batch-2
notepad.exe .\data\evaluation\iam-v2\development\assessment-batch-2.md
```

The file covers Texas State PR.AA-02 and PR.AA-05 only. Ten question-specific
hybrid searches link to one shared appendix of 39 verified policy passages.
The reviewer records all evidence selections, classifications and rationales.
The private calibration record
retains its separate reviewer provenance.

Outcome extraction now follows structural markers across pages of the pinned CSF
2.0 PDF. It omits the running header and printed page number and tracks the first
and last pages containing outcome text. Regression checks cover PR.AA-01 through
PR.AA-05 and a page break through the authentic PR.AA-05 text.

## NIST CSF IAM change impact

Fresh public downloads on 2026-12-17 matched the local bytes. The report includes
the URLs, full SHA-256 digests, versions and dates. The workbook date is its
revision date as named by NIST and recorded in the workbook metadata.

| Local source filename | Publication or artifact date | Official source |
| --- | --- | --- |
| `nist-csf-1.1.pdf` | 2018-04-16 | [CSF 1.1 PDF](https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.04162018.pdf) |
| `nist-csf-2.0.pdf` | 2024-02-26 | [CSF 2.0 PDF](https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf) |
| `nist-crosswalk.xlsx` | 2024-02-20 artifact revision | [NIST CSF crosswalk](https://csrc.nist.gov/csrc/media/Projects/olir/documents/submissions/CSFv1.1_to_CSFv2.0_CROSSWALK_20240220.xlsx) |

Place the three files under `data/raw` or pass their directory as `--sources`.
The exact URL is reported if a snapshot is missing or its SHA-256 differs.
NIST is the publisher. Verify reuse terms before redistributing source artifacts.

The scope covers CSF 1.1 PR.AC and CSF 2.0 PR.AA, including direct crosswalk
neighbors PR.PT-4 and PR.IR-01. All 11 links and one explicit new-outcome row
were validated against the framework PDFs. The resulting inventory has eight old
outcomes and seven current outcomes, with zero unresolved entries in this scope
and no explicit removal. The code distinguishes missing references from explicitly
recorded removals. Split and merge describe one-to-many and many-to-one link
cardinality, including cases where both apply. This was lookup coverage and
source validation. Semantic mapping accuracy was unmeasured.

The Texas State issue 11 demonstration generated seven review entries with
21 verbatim policy quotations verified against the stored extraction. PR.AA-01
retrieved the service-account definition. PR.AA-05 retrieved application-level
authorization and suspension provisions. For PR.AA-04, the retrieved material
included password and student identity text. These passages need semantic review
against the assertion-handling obligations. The top-three search also surfaced
general account provisions on physical access, illustrating the limits of ranking
for this policy. Historical findings were absent from the demo input. The
calibration records have separate provenance.

The demo uses the cached L6 index and the matching Texas State processing run.
From the repository root, with the usual local model cache configured:

```powershell
$env:HF_HOME = "$PWD\models\huggingface"
$env:HF_HUB_OFFLINE = "1"
$pack = "data/evaluation/iam-v2/development"
$version = "ver_06ce22c2be78291b0d5dd6b3c3cea6fdb4c0ea5869d2c95186021d9069ba19f4"
$processing = "proc_7fc42c79961e2f6aaa922de6b035419362f9b9fded2a64c4a1c4c58602b2b15d"
.\.venv\Scripts\python.exe -m regintel.cli change-impact --index "$pack/txstate-iam.npz" --database "$pack/corpus.db" --run $version $processing --offline --format markdown --output "$pack/change-impact-txstate.md"
```

The parallel JSON report uses `--format json` and a `.json` output path.
Optional `--reassess-model` runs one bounded full-policy request per eligible
changed outcome. The demonstration used zero generation calls. The mapping and
hybrid evidence search cannot confirm a policy gap or establish operational
implementation. The prepared-source test is enabled with
`$env:REGINTEL_NIST_SOURCES = "1"`.

The regression run passed 137 tests, with six opt-in tests skipped and three
cross-split or historical corpus checks deselected. All four change impact tests
passed with the pinned NIST sources present. Ruff lint and formatting passed.
Both frozen retrieval artifacts matched the bytes at `803a872`.

## Local analyst UI verification

The Phase 8 regression run passed 145 tests, with six opt-in tests skipped and
three cross-split or historical corpus checks deselected. Eight Streamlit workflow
tests covered all upload formats, duplicate and malformed inputs, filtering, source
context, missing provider credentials, explicit grounded generation, assessment
abstention, human confirmation, cache invalidation and both report download payloads.
Assessment and grounded generation tests used controlled provider replies.

The loopback browser check rendered the Texas State impact comparison and hybrid
search, opened a source context panel and downloaded a JSON comparison report.
All five search modes returned results in a local development-corpus smoke check
with cached models. Ruff lint and formatting passed. Both frozen retrieval artifacts
matched the bytes at `64e3082`.

## Local Ollama validation

2026-12-18 · Ollama 0.40.18 on Windows, RTX 3050 4 GB and 16 GB system RAM.
Installed model `qwen3:4b-instruct-2507-q4_K_M`, digest
`0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`.
Native chat used temperature 0, structured output, a 4,096-token request
window and a 1,024-token generation reserve. No GPU split was forced or
measured. Retrieval and reranking remain on CPU.

The development checks used the two pinned iam-policy-eval-v2 HTML captures
and verified L6 indexes. Hybrid retrieval used three passages for questions
and up to ten for the exact CSF 2.0 outcome. Full review used the complete
stored extraction independent of retrieval. No judgments were used as prompts.
The final UI check used a copy of the reprocessed CMU store.

### Timing and verification

Times in seconds. In/out are reported token counts. Rates divide each count
by its respective Ollama evaluation duration. Server is total_duration.
Wall measures the structured provider call including local checks, tokenizer
initialization on cache miss and HTTP, excluding retrieval and UI rendering.
Prompt caching and machine load may affect these single observations.

The first request started with no resident model in /api/ps. All other
requests were warm. The initial run preceded a shorter-output instruction
and replacement of the nonblank regex with a minimum length in the generation
grammar. The original Pydantic constraints still apply after decoding.

| Initial check | In/out | Load | Prompt | Prompt tok/s | Generate tok/s | Server | Wall | Validation |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| CMU last review, cold | 468/63 | 3.786 | .602 | 777.0 | 17.8 | 7.938 | 8.534 | Schema passed, abstained |
| CMU password length | 405/15 | .007 | .398 | 1017.2 | 18.5 | 1.256 | 1.295 | Schema passed, abstained |
| CMU PR.AA-02 | 900/1024 | .007 | .722 | 1246.0 | 16.1 | 64.255 | 64.284 | Output limit, rejected before validation |
| CMU full PR.AA-02 | 1073/516 | .006 | .993 | 1080.3 | 16.1 | 33.170 | 33.199 | Schema passed, citation rejected |
| Texas State PR.AA-03 | 1672/959 | .007 | 1.602 | 1043.7 | 14.5 | 67.943 | 67.969 | Schema passed, citation rejected |

All seven warm responses below passed schema validation. Only the exceptions
answer passed the exact quotation check, including its repeat through Streamlit.

| Revised check | In/out | Load | Prompt | Prompt tok/s | Generate tok/s | Server | Wall | Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| CMU last review | 508/53 | .006 | .383 | 1327.1 | 18.2 | 3.636 | 4.090 | Rejected quote |
| CMU password length | 445/13 | .005 | .306 | 1454.4 | 19.7 | 1.020 | 1.045 | Abstained, empty claims |
| CMU PR.AA-02 | 940/192 | .007 | .728 | 1291.1 | 17.4 | 11.826 | 11.853 | Rejected citation |
| CMU full PR.AA-02 | 1113/386 | .007 | 1.000 | 1112.6 | 16.2 | 24.912 | 24.948 | Rejected citation |
| Texas State PR.AA-03 | 1712/216 | .006 | 1.537 | 1113.6 | 15.6 | 15.507 | 15.544 | Rejected citation |
| CMU exceptions | 485/54 | .006 | .326 | 1487.7 | 19.4 | 3.364 | 3.830 | Verified |
| CMU date only | 485/53 | .006 | .338 | 1436.8 | 18.2 | 3.304 | 3.330 | Rejected quote |
| CMU exceptions, Streamlit AppTest | 485/54 | .006 | .165 | 2932.1 | 18.3 | 3.334 | 3.842 | Verified |

- “Who approves exceptions to the Information Security Policy?” returned the
  Information Security Office. The complete supporting sentence matched the
  stored original. “What password length in characters is required?” returned
  no claims. This establishes no document-wide absence.
- “What is the date of last review of the Information Security Policy?” and
  “What is the date of last review? Quote only the date.” produced a date
  with a flattened label and line break in the excerpt. The verifier refused
  both even though the date itself was present.
- CMU PR.AA-02 cited the requirement as contrary policy evidence and proposed
  absence from retrieved passages. Full review added unrelated obligations,
  section prefixes and ellipses. Texas State PR.AA-03 quoted source IDs and
  gave inconsistent statements about service and hardware authentication.
  Each revised assessment returned INSUFFICIENT_EVIDENCE.
- Texas State full review exceeded the existing 12,000-character serialized
  policy gate in both runs. It abstained before inference, with no token or
  model timing observations. CMU full review fit. Controlled tests exercised
  the separate token-budget gate.

### Boundaries

RegIntel counts instructions, compact input and the structured schema with the
installed model's Qwen byte BPE, plus 128 tokens for chat framing and the
output reserve. The schema is sent as an output constraint. Reported prompt
counts exceeded the instruction and input estimate by 13 tokens in these calls.
Other tokenizer families are unsupported. Explicit truncation disabling,
completion status and count checks supplement the preflight. No automatic
retry or policy slicing occurs. Calls serialize within one Python process.
The configured timeout applies to socket operations. The local service must
be trusted. See the [launch settings](../README.md#local-inference-with-ollama).

These are development diagnostics only. Quotation authenticity cannot prove
semantic support, exhaustive review, operational implementation or accuracy.
No assessment labels or performance scores were derived from this sample.

## Phase 9.1 local evidence selection

### Method

Development only, 2026-12-18. Replayed the quotation path from a6d6e68 and
compared it with local ID selection on the same machine and verified CMU and
Texas State snapshots, L6 indexes and NIST wording as Phase 9. Used the
installed Qwen3 4B model above and qwen2.5:3b (digest
357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b).
Both passed the local Qwen tokenizer preflight. Each used temperature zero,
4,096 context tokens, 1,024 reserved for generation and the existing budget
for framing and schema. Models ran sequentially. One observation per condition.

Cases in the timing table are ordered as follows.

1. CMU “Who approves exceptions to the Information Security Policy?”
2. CMU “What is the date of last review of the Information Security Policy?”
3. CMU “What password length in characters is required?”
4. CMU PR.AA-02, retrieved.
5. CMU PR.AA-02, complete policy.
6. Texas State PR.AA-03, retrieved.
7. Texas State PR.AA-03, complete policy.

Hybrid retrieval used three results for questions and up to ten for outcomes.
No reranking or retrieval changes. The ID path kept nonblank lines and their
normalized offsets within each ranked passage. Each E ID refers to an original
chunk or segment with its version, page or section and source metadata. A fresh
scope value binds the response to that request. For pairing only, the harness
used the same seeded scope sequence for both models. All six revised message
hashes matched between models. The two approaches had different instructions,
schemas and evidence formatting. No reference judgments entered the prompts.

The local answer is an extract from the selected lines. Assessment uses the
worksheet decomposition for PR.AA-02, 03 and 05 plus questions for 01, 04
and 06. One call must cover every expected O ID once. Python requires supporting
IDs for support, explicit shortfall or conflict. Unresolved and missing entries
take no IDs. Only full review allows missing entries. All obligations supported
can yield SATISFIED. A supported subset and established shortfall after full
review can yield PARTIALLY_SATISFIED. Only complete, unblocked review with all
obligations missing can establish automated NOT_ADDRESSED. Conflicts, unknown
coverage and invalid selections abstain. Human confirmation remains separate.

### Results and denominators

| Check | 4B original | 4B IDs | 3B original | 3B IDs |
|---|---:|---:|---:|---:|
| Completed schema-valid responses / calls | 6/6 | 6/6 | 4/6 | 6/6 |
| Valid source or evidence IDs / references | 15/16 | 33/34 | 9/9 | 45/59 |
| Exact original matches / valid IDs | 1/15 | 33/33 | 0/9 | 45/45 |
| Complete O ID sets / assessment calls | n/a | 3/3 | n/a | 2/3 |
| Expected obligation IDs present exactly once | n/a | 11/11 | n/a | 8/11 |
| Correct segment inventory / full calls | 1/1 | 1/1 | 0/1 | 0/1 |
| Input budget refusals / cases | 1/7 | 1/7 | 1/7 | 1/7 |
| Output limit failures / calls | 0/6 | 0/6 | 2/6 | 0/6 |
| INSUFFICIENT_EVIDENCE / cases | 6/7 | 5/7 | 5/7 | 5/7 |
| Usable substantive responses / cases | 1/7 | 2/7 | 0/7 | 1/7 |

Case 7 always exceeded the existing 12,000-character full-policy gate before
a model call. No additional tokenizer overflow occurred in 6/6 requests per
condition. The original 3B retrieval assessments hit the output cap and raised
errors, counted separately from abstentions. Both ID workflows abstained on
all four assessment cases. Original prompts did not require fixed obligation IDs.

An independent mechanical pass reconstructed each proposed reference from
the ranked inventory or full segments and checked the original extraction with
verify_quote, including rejected responses and repeated IDs per obligation.
Incomplete JSON contributed no references. Counting invalid IDs as failures
gives 1/25 exact references originally and 78/93 with IDs. Nonliteral quotes
among valid IDs fell from 23/24 to 0/78. This measures source resolution only.

Usable here means a returned substantive answer or finding whose citations
were exact, directly addressed the question and included no unsupported extra
selection in this diagnostic inspection. Abstentions and errors do not qualify.
The 4B exception answer qualified in both runs, and its date answer qualified
only with IDs. Only the date qualified for 3B with IDs. This qualitative check
is AI-assisted, without independent human labels. No classification accuracy
or general improvement in semantic reasoning can be inferred.

### Failures and safeguards

- Original 4B flattened a date line break, inserted section labels, proposed
  extra obligations and used S identifiers as quotations. Original 3B marked
  the full obligation missing while labeling nine passages supportive.
- Revised 4B returned one invalid password ID (E_6) and 12 unrelated valid
  selections. On retrieved CMU it attached 14 references across two unresolved
  obligations despite saying direct evidence was lacking. Both responses failed
  validation. Full CMU listed all nine segments but reported uncertainty.
- Revised 4B selected five authentic Texas State lines. The service account
  provision was pertinent. An MFA definition alone gives limited support.
  Three alleged hardware-gap references described access or account ownership.
  They did not establish a hardware shortfall.
- Revised 3B selected a policy issuance record alongside exception approval
  and returned all 13 password candidates. It used eight references to two
  definitions as retrieved CMU gaps, then 20 references to headings and
  definitions for full review. It listed segments 1–35 instead of 0–8.
  Its Texas State response used the outcome ID instead of three O IDs and
  14 nonexistent numeric evidence IDs. Valid JSON did not prevent these errors.
- Conservatively counting the unrelated or unsupported selections described
  above gives at least 29/33 valid references for 4B and 42/45 for 3B. Repeated
  references are counted. This is diagnostic inspection of raw proposals,
  including rejected ones. An authentic but irrelevant line can still pass.
- An exploratory 4B draft wrote IDs as answers and cited headings. The paired
  comparison uses the subsequent extractive prompt. Two final deterministic
  safeguards were checked by replaying the paired raw responses with identical
  message hashes. They changed the 3B blanket password answer and 4B proposed
  Texas State partial finding to abstentions. Counts use the replayed decisions.
  Blanket selection across multiple passages may also reject a broad valid
  answer. A retrieved gap now requires complete review for local partial
  classification. No second model request runs automatically.

Prefer Qwen3 4B provisionally for assisted review. It selected the relevant
exception provision without the unrelated issuance record, covered the expected
obligation IDs and reported the correct CMU segment inventory. Qwen2.5 3B was
faster on warm generation. Neither is recommended for unattended assessment.

### Live timings

Seconds except token counts and rates. Cases 1 include first-request loading.
Cases 2–6 are warm. Wall measures retrieval where applicable, local inference
and initial validation. It excludes model/tokenizer preflight, index and
document preparation, offline verification and subsequent guard replay.
Rates use Ollama's reported token counts and evaluation durations. The first
3B original request was unusually slow. Cache state, loading and system load
limit comparisons. No repeated-run speedup claim is supported.

| Model and path | Case | In/out | Load | Prompt | Prompt tok/s | Generation | Gen tok/s | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4B original | 1 | 485/54 | 4.713 | 0.584 | 830.3 | 2.928 | 18.4 | 8.319 |
| 4B original | 2 | 508/53 | 0.006 | 0.324 | 1565.8 | 2.994 | 17.7 | 3.409 |
| 4B original | 3 | 445/13 | 0.007 | 0.310 | 1436.2 | 0.766 | 17.0 | 1.181 |
| 4B original | 4 | 940/192 | 0.008 | 0.745 | 1261.0 | 11.098 | 17.3 | 11.952 |
| 4B original | 5 | 1113/386 | 0.006 | 1.028 | 1083.0 | 26.919 | 14.3 | 28.072 |
| 4B original | 6 | 1712/216 | 0.008 | 1.751 | 977.7 | 15.975 | 13.5 | 17.898 |
| 4B original | 7 | — | — | — | — | — | — | 0.0045 |
| 4B IDs | 1 | 450/21 | 6.366 | 0.663 | 679.2 | 1.194 | 17.6 | 8.309 |
| 4B IDs | 2 | 473/21 | 0.007 | 0.425 | 1112.5 | 1.199 | 17.5 | 1.726 |
| 4B IDs | 3 | 390/62 | 0.010 | 0.390 | 998.9 | 3.353 | 18.5 | 3.849 |
| 4B IDs | 4 | 983/177 | 0.009 | 0.823 | 1193.8 | 11.307 | 15.7 | 12.238 |
| 4B IDs | 5 | 998/328 | 0.009 | 0.851 | 1172.7 | 20.199 | 16.2 | 21.179 |
| 4B IDs | 6 | 1724/129 | 0.007 | 1.514 | 1139.0 | 8.504 | 15.2 | 10.164 |
| 4B IDs | 7 | — | — | — | — | — | — | 0.0056 |
| 3B original | 1 | 485/12 | 19.453 | 17.474 | 27.8 | 13.871 | 0.9 | 50.872 |
| 3B original | 2 | 508/12 | 0.006 | 0.139 | 3652.2 | 0.211 | 56.8 | 0.437 |
| 3B original | 3 | 445/12 | 0.005 | 0.123 | 3630.8 | 0.210 | 57.1 | 0.388 |
| 3B original | 4 | 940/1024 | 0.005 | 0.338 | 2779.8 | 16.714 | 61.3 | 17.130 |
| 3B original | 5 | 1113/909 | 0.007 | 0.481 | 2315.0 | 15.401 | 59.0 | 15.956 |
| 3B original | 6 | 1712/1024 | 0.007 | 0.719 | 2381.6 | 17.869 | 57.3 | 18.685 |
| 3B original | 7 | — | — | — | — | — | — | 0.0032 |
| 3B IDs | 1 | 450/31 | 5.011 | 0.398 | 1132.1 | 0.476 | 65.1 | 5.973 |
| 3B IDs | 2 | 473/23 | 0.006 | 0.191 | 2481.6 | 0.340 | 67.6 | 0.587 |
| 3B IDs | 3 | 390/62 | 0.006 | 0.172 | 2261.0 | 0.907 | 68.4 | 1.140 |
| 3B IDs | 4 | 983/194 | 0.005 | 0.395 | 2488.8 | 2.998 | 64.7 | 3.481 |
| 3B IDs | 5 | 998/411 | 0.008 | 0.353 | 2825.1 | 6.210 | 66.2 | 6.617 |
| 3B IDs | 6 | 1724/127 | 0.007 | 0.630 | 2735.5 | 2.036 | 62.4 | 2.741 |
| 3B IDs | 7 | — | — | — | — | — | — | 0.0028 |

## Phase 9.2 local versus hosted benchmark

### Provider and scope

Official Groq documentation was checked on 2026-12-18/19. The client uses
HTTPS POST /openai/v1/chat/completions on api.groq.com, with the
openai/gpt-oss-120b model, temperature 0, low reasoning effort, strict JSON
schema and a 1,024-token completion cap. Strict mode is used for the installed
ID-response schemas and Python still validates every response. Reasoning tokens
may consume part of that completion allowance. Sources:

- [Chat API](https://console.groq.com/docs/api-reference)
- [Structured outputs](https://console.groq.com/docs/structured-outputs)
- [Model details](https://console.groq.com/docs/model/openai/gpt-oss-120b)
- [Free-plan limits](https://console.groq.com/docs/rate-limits)

The published free-plan limits for this model were 10 requests/minute,
100 requests/day, 8,000 tokens/minute and 200,000 tokens/day. Actual account
limits can vary. The runner reserves a shared 4,096-token window, spaces hosted
attempts by 61 seconds, caps retries at two on HTTP 429 and stops retrying if
Retry-After exceeds 60 seconds. A per-run limit of 48 hosted attempts bounds
reserved daily tokens. User confirmation of free-plan status is required
because the client cannot verify account billing or usage before the run.

Only two pinned public development captures are eligible. SHA-256 verification,
version checks, verified chunk inventories and the pinned NIST PDF establish
the source. The runner reads development policy artifacts and the manifest,
without reading judgments. Each case retrieves candidates once. One scope ID,
identical prompt instructions, ordered evidence, and the same JSON schema are
prepared for both models per repetition. A structured client rejects prompt
drift before dispatch. General Groq inference is disabled in the app and CLI
because the external authorization covers only these benchmark requests.
Existing OpenAI and Ollama behavior is preserved.

Shared budget uses the installed Qwen tokenizer, schema and framing reserve
exactly as Ollama. Groq uses a different tokenizer and chat template, so its
native preflight count is unavailable locally. The hosted client rejects
reported usage exceeding the shared input/output allowances. The provider
reports total completion usage, including reasoning where counted, and
server timings where provided. Local load duration is measurable. Hosted
cold-load state cannot be established. First/subsequent observations and
client attempt durations are recorded separately. Latency includes any pacing/retry
wait, with per-attempt time stored separately.

### Execution and local observation

The authenticated Groq key was absent from both accessible execution contexts.
No hosted inference was attempted. Run the script from the existing
authenticated PowerShell session using the benchmark command below. The local run
completed one repetition of the seven cases on Qwen3 4B.
Results are saved locally in
data/evaluation/iam-v2/development/model-comparison/20261218T194846-600249Z/.
The generated review worksheets remain unlabelled.

| Measure | Qwen3 4B local | GPT-OSS 120B hosted |
|---|---:|---:|
| Executed eligible calls | 6/6 | 0/6 |
| Schema validity | 6/6 | Unmeasured |
| Valid E IDs / references, repeated IDs included | 15/15 | Unmeasured |
| Exact original quotes / valid IDs | 15/15 | Unmeasured |
| Expected O IDs covered | 11/11 | Unmeasured |
| Complete O ID sets | 3/3 | Unmeasured |
| Complete CMU reported segment inventory | 1/1 | Unmeasured |
| Abstentions / executed cases | 3/6 | Unmeasured |
| Context-budget refusal | 1/7 | Shared preflight 1/7 |
| Technical validation failures | 1/6 | Unmeasured |
| Substantive responses awaiting review | 3/6 | Unmeasured |
| Total prompt/completion tokens | 5017/692 | Unmeasured |
| Median elapsed seconds | 8.299 | Unmeasured |
| First request elapsed seconds | 6.836 | Unmeasured |
| Subsequent median seconds | 9.762 | Unmeasured |
| Provider errors / executed calls | 0/6 | No calls |

| Case | Status | Input / output | Wall seconds |
|---|---|---:|---:|
| CMU exception approval | ANSWERED | 450/21 | 6.836 |
| CMU password length | INSUFFICIENT_EVIDENCE | 389/22 | 1.514 |
| CMU review date | ANSWERED | 472/20 | 1.499 |
| Texas State PR.AA-03 | SATISFIED, unverified semantic proposal | 1723/138 | 9.762 |
| CMU PR.AA-02 | INSUFFICIENT_EVIDENCE, rejected selection | 984/162 | 10.535 |
| CMU full PR.AA-02 | INSUFFICIENT_EVIDENCE | 999/329 | 22.214 |
| Texas State full PR.AA-03 | Context refusal before inference | — | — |

First local load took 5.100 seconds. Subsequent local model load durations
were about 0.006–0.007 seconds. The observations are individual timings, not
repeated-run performance estimates.

AI-assisted inspection found one unsupported substantive classification
among three substantive responses: Texas State PR.AA-03 cited access
restrictions, MFA and password definitions and concluded that a user NetID
and password authenticated hardware. The source text concerns account-owner
identity and does not establish the hardware obligation. It also cited a
pertinent service-account provision. All selections resolved exactly.
The retrieved CMU assessment assigned nine references to unresolved
obligations contrary to the selection contract, so the gate rejected it.
CMU full review included every segment and all four obligations with unresolved
status. Password length returned no supporting IDs. Exception approval and
review date selected directly relevant source text. These are diagnostic
observations, with independent correctness, contradictory reasoning totals
and usable-response counts pending manual review. There are no hosted
semantic or performance results and no classification accuracy estimate.

The [restricted comparison](../README.md#local-versus-hosted-benchmark) accepts one to three paired repetitions. For a separately authorized run with the pinned captures, cached models, local Ollama, a configured GROQ_API_KEY and confirmed free plan, the command is `.\.venv\Scripts\python.exe scripts\benchmark_models.py --hosted --confirm-free-tier --repetitions 3`. All reports are ignored local artifacts.
The blinded worksheet omits model identifiers and measurement fields. It
has empty human judgment and rationale fields and a separately stored provider
mapping. Repetitions are checkpointed as case pairs complete.

## Phase 9.3 paired development results

The subsequent [completed three-repetition comparison](BENCHMARK_DIAGNOSTICS.md)
separates pacing from provider timings and technical failures from validated
abstentions. It preserves the Phase 9.2 local observation above. The seven
cases produced 35 structured responses in 21 distinct review groups.

The local worksheet is `data/evaluation/iam-v2/development/model-comparison-review.md`.
With the existing model cache and offline settings, `scripts/prepare_benchmark_review.py`
reconstructs it from the pinned paired run and original anonymous key.
It requires the development captures and indexes, makes no LLM calls and
refuses to overwrite an edited worksheet. Prior exposure limits independence.

## Phase 10 development review

The [21 completed groups](FINAL_REPORT.md#completed-development-review) matched the original run and source appendix. The six assisted judgments and fifteen AI-only judgments are excluded from independent evaluation. All rationales were AI-written.
