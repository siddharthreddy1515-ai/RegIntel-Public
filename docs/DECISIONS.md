# Decisions

## 2026-12-09 — Phase 1

- Use Python 3.12 and `uv`; the host initially provided only Python 3.13 and no `uv`.
  Bootstrap `uv` locally and keep environment/cache downloads outside Git. Lock all
  resolved dependencies. Only Pydantic, PyMuPDF, Pytest and Ruff are needed now.
- Use a local CLI rather than implement the Phase 7 FastAPI/UI work early. No LLM,
  embedding model, GPU assumption or API key is involved.
- Introduce minimal SQLite ingestion persistence now to meet Phase 1 persistent
  duplicate detection and original-text retention. Application findings, human review
  and audit persistence remain Phase 7 work.
- Keep raw bytes and pre-normalization extraction beside normalized segments. Store
  exact source spans so chunks remain traceable across fixed windows.
- Start with PDF pages, HTML headings and plain-text paragraphs as structure. Avoid
  unvalidated heading inference, OCR and complex layout reconstruction.
- Run parsing in a subprocess because Python loop checks cannot interrupt a hung
  native PDF extraction on Windows. Explicit resource counts supplement the deadline;
  no OS-level memory isolation is claimed.
- Treat byte-identical content at one source URL as the same document version. Keep
  processing configuration separate from source identity. Changes in metadata need
  explicit review rather than silently replacing persisted provenance.
- Collect the official NIST CSF 2.0 PDF and CMU Information Security Policy only for
  this phase. CSF 1.1/crosswalk imports and five-policy evaluation collection are later
  work. Public corpus bytes never enter Git; metadata-only hashes/results can.
- Bind verified catalog claims to the inspected download hash. A future changed
  snapshot gets unverified claims until someone checks it. Licensing remains marked
  for human confirmation even for publicly accessible documents.
- Use generated and explicitly labelled synthetic fixtures for offline tests; keep
  genuine-source integration checks opt-in and fail them if real files are missing.
- Consulted [VisionQuest](https://github.com/akshaykasturi/HCLTECH_Hackathon_VisionQuest)
  for evaluation reporting conventions only: identify data splits, separate measured
  results from estimates, and disclose limitations. No implementation was copied.

Implementation and test development were AI-assisted through Codex. No human
annotations, regulatory documents, benchmark results or policy-impact labels were
generated and represented as genuine evidence.

## Phase 2

- Build a sparse index in memory from selected ingestion runs. One run per document
  in the CLI avoids mixing alternate chunkings and versions in corpus statistics.
- Use positive BM25 IDF so matching common terms still contribute to the score.
  Compare against [rank-bm25](https://pypi.org/project/rank-bm25/) in tests by
  aligning its IDF and retaining its scoring implementation. It is a dev dependency.
- Keep latency and quality results distinct. Only supplied relevance judgments with
  a named reviewer enter quality metrics. The included latency queries are unlabelled.

## Phase 3

- Use exact NumPy search. Both tested models spent more time embedding a query
  than scoring the 79-chunk corpus.
- Default to MiniLM L6. Its larger context preserved all tokens in 18 more chunks
  at a query p95 of 13.69 ms. MiniLM L3 remains available for lower latency and
  memory usage. Quality comparison requires verified relevance judgments.
- Persist model identity, vectors and provenance in one NPZ snapshot. The CPU
  inference runtime is optional, so sparse retrieval does not require PyTorch.

## Phase 4

- Build tokenizer-specific chunks directly from stored segments. Each contiguous
  slice stays within one page, heading section or paragraph and retains normalized
  offsets. This avoids silently truncating content or changing prior ingestion IDs.
- Keep L6 as the provisional default. Both models now cover every source character
  without truncation. L6 uses fewer chunks and L3 has lower measured CPU cost.
  Model preference for retrieval remains open pending human-reviewed judgments.
- Fuse BM25 and dense with equal-weight RRF. Make cross-encoder reranking explicit
  because it adds measurable latency and the quality effect is unverified.
- Use the OpenAI Responses API with structured output, no tools, and stored
  responses disabled. Validate cited excerpts locally and surface provider failures
  separately from evidence abstention.

## Phase 5

Use the configured OpenAI model for a zero-shot baseline and keep the assessment
rules outside retrieval. Require complete review of the exact version for
NOT_ADDRESSED, with distinct automated coverage or human attestation.
A retrieved gap or contrary rule alone
cannot establish document-wide absence. Supporting and contrary passages together
trigger conservative abstention. Literal verification can reject a passage
whose whitespace or Unicode changed during normalization. An analyst can
inspect the retained original in such cases.

Following the [assessment rubric](ASSESSMENT_AUDIT.md), keep the original outcome
as the decision target. Use per-question hybrid results as optional navigation
and display every passage once in source order. Omit classification suggestions
from the calibration file to avoid anchoring the initial decision.

## Corpus and evaluation revision 2

Use whitespace-delimited words as the lowest-priority permissible cut, even when the tokenizer supplies subword offsets. Reject an unsplittable over-budget word. Use zero overlap to keep offsets contiguous. See the [corpus audit](CORPUS_AUDIT.md) for the parser scope and its limitations.
