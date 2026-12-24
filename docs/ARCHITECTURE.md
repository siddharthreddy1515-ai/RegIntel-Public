# Architecture

RegIntel uses one Python package and CLI with a SQLite ingestion store,
an in-memory sparse index, and a reloadable dense index.

```text
Reviewed source catalog -> bounded HTTPS download -> immutable local snapshots
Local PDF / HTML / text + provenance JSON
    -> bounded byte read -> parser subprocess (deadline)
    -> original text + normalized segments
    -> token offsets -> fixed or structure-aware windows
    -> atomic SQLite transaction -> document / version / processing / chunk IDs
```

## Contracts and provenance

Pydantic contracts reject extra fields and invalid configurations. `SourceMetadata`
records source URL, publisher, document kind, retrieval timestamp, publication
version/date, verified field names, metadata notes and licensing status. Unknown
dates are null; unknown publication versions are the literal `unknown`.

Each `DocumentVersion` contains original extracted segment text, normalized segment
text, content hash and parser signature. Raw input bytes are retained in SQLite,
including HTML markup and original PDF bytes. Extracted text is not claimed to be
a byte-for-byte representation of the file; normalization never overwrites it.

Each chunk carries document/version/processing IDs, full provenance, ordered source
spans, token count and text. Span offsets refer to normalized segment text, not raw
PDF bytes or the pre-normalization extraction. Joining span slices with two newlines
exactly reconstructs chunk text. Phase 5 uses these offsets to locate literal quotations in the retained extraction.

## Segmentation and chunking

- PDF: physical one-based page references; extraction uses PyMuPDF reading-order sort.
- HTML: heading hierarchy plus deterministic section ordinals; table cells retain
  text separators. Unheaded content receives a Preamble reference.
- Plain text: deterministic paragraph references.
- Structure strategy: token windows stay within each segment, overlapping only
  inside that segment. PDF pages are the initial structural boundary.
- Fixed strategy: windows span the complete token stream, including segment boundaries;
  each affected segment has its own source span.

Tokenization uses Unicode word tokens (including internal hyphens/apostrophes) and
individual punctuation tokens. Values are casefolded; original offsets are retained.
These counts are not an LLM provider's token counts.

## Identity and persistence

SHA-256 over canonical JSON tuples defines:

| Identifier | Inputs |
| --- | --- |
| Document | Pydantic-normalized source URL |
| Version | Document ID and SHA-256 of original file bytes |
| Processing | Pipeline/parser signature, media type and chunk configuration |
| Chunk | Version ID, processing ID and ordinal |

The parser signature includes the pipeline revision and PyMuPDF version. Parser,
normalizer or tokenizer behavior changes must bump the pipeline revision.
Processing limits do not affect IDs because they either accept or reject a result.
Changes in bytes produce a new version even if extracted text is unchanged. Separate
URLs preserve separate provenance even for identical content; URL aliases are not
automatically merged. Keep the same canonical source URL when a file is renamed.

`documents`, `versions`, `ingestions` and `chunks` have primary/unique keys and foreign
keys. A transaction locks before duplicate checks. Repeated ingestion preserves the
first retrieval timestamp; conflicting metadata for an existing version raises an
explicit error. There is no metadata correction workflow yet. Different processing
configurations coexist without duplicating raw version bytes.

## Input boundaries

File sizes are bounded before parsing. The parser subprocess is terminated on
timeout; extracted characters, page/segment counts and output chunk counts are
bounded. Parsing does not execute HTML/JavaScript or fetch embedded resources.
The collector permits reviewed URLs and same-host HTTPS redirects only. Failures
never become empty successful ingestions. Transactions prevent partial records.

The subprocess is a timeout boundary, not a security sandbox or hard memory cap.
PDF visual layout, OCR, partial-image text coverage and general HTML validity are
not solved in this phase. Original bytes remain available for later verification.

## Sparse retrieval

Search and evaluation load explicitly selected ingestion runs through a read-only
SQLite snapshot. The CLI rebuilds the index per invocation. The Python API accepts
an iterable of chunks and lets callers reuse the index across queries.

The forward index stores term counts by chunk ID. The inverted index maps each
term to chunk IDs and frequencies. Queries and chunks use the same Unicode
normalization and casefolding as ingestion, retaining only tokens that contain
letters or digits. There is no stemming or stopword list. Boolean AND requires
all distinct query terms, and OR requires any. Both assign matching chunks score 1.

TF-IDF uses raw counts, smoothed inverse document frequency
`1 + ln((N + 1) / (df + 1))`, and cosine similarity. BM25 uses
`ln(1 + (N - df + 0.5) / (df + 0.5))`, with `k1=1.5` and `b=0.75`.
Repeated terms contribute repeatedly to ranked queries. Unknown terms contribute
no score and prevent a Boolean AND match. Results sort by descending score and
ascending chunk ID. Each hit returns its stored chunk and provenance.

## Dense retrieval

The optional Sentence Transformers adapter loads a pinned model on CPU and
embeds selected chunks in batches. The index checks row counts, dimensions and
finite values. Text queries use the model and revision stored with the index.
Cosine uses normalized vectors and rejects zero vectors. Raw dot product uses
the original model output. NumPy scores every chunk, with ties ordered by chunk ID.

A versioned NPZ snapshot atomically stores raw vectors, model identity and
provenance-bearing chunks. Reloading avoids pickle and recomputes normalized
vectors. Search uses the snapshot independently of the ingestion database.

## Hybrid RAG

The dense build reads the original normalized pages or sections from SQLite.
Tokenizer offsets guide a contiguous split within each segment. Each final
slice is tokenized again with special tokens and sized against the model's
effective limit. The standalone snapshot preserves exact normalized offsets,
document versions and provenance. Aligned chunk IDs include the model and revision
through the processing ID. Legacy ingestion records remain addressable.

Sparse and dense modes share an aligned snapshot in hybrid comparisons.
Metadata filters restrict candidate membership before ranking and determine the
corpus for sparse statistics. The hybrid mode fuses BM25 and dense ranks with
RRF k=60. Optional cross-encoder scoring reranks the fused shortlist. The
evaluator can run any of the five retrieval configurations independently.

Grounded generation sends only the question and bounded full chunk excerpts
with local source IDs to the Responses API. The application validates a
structured reply, resolves cited IDs back to stored provenance, and checks
excerpt text against the cited normalized slice. It abstains for missing,
rejected, or invented evidence. A valid excerpt alone does not establish
that the provider's paraphrase is semantically supported.

## Policy assessment

The quotation workflow below describes OpenAI. The [local and paired ID workflow](FINAL_REPORT.md#grounded-answers-and-assessment) adds scoped evidence selection, fixed IAM questions and deterministic validation. Groq is restricted to explicitly approved public benchmark inputs.

The CLI loads the selected ingestion run read-only and restricts the existing
retriever to its document and version. The zero-shot assessment uses the existing
Responses API transport with a separate schema and prompt. It evaluates the
whole outcome and tags cited passages as supporting, contrary, explicitly
documenting a gap, or irrelevant. Search failures yield an abstention with a
reason. Input, index-loading and provider failures surface as errors.

Quotes must occur literally in the stored pre-normalization segment and resolve
inside the cited normalized span. The verifier also checks chunk text, section
and page. If a citation fails, the entire draft is rejected. Each accepted quote
carries its chunk ID and normalized character range. The parent finding supplies
the policy metadata, content-version ID and requirement. Review status stays
unreviewed. Semantic relations are provider judgments subject to human review.
The retrieval-based path abstains on proposed absence. The human review validator
requires a full-review attestation for absence and checks the version against
the frozen document on export.

The local calibration script queries each development index separately with the
review questions. It checks the pinned PDF and HTML, the index and inventory,
then maps each ranked result to a single passage in a complete source appendix.
This workflow is separate from the whole-outcome provider request and scoring.

## Full-policy absence review

`assess --full-policy` reads the selected ingestion run directly. It verifies
contiguous segment IDs, consistency with the retained original extraction and
normalized segment text before sending all segments in one request. The provider
reports reviewed segment IDs, each obligation's status and evidence, and blockers
such as controlling references that are unavailable. Code requires exact segment
coverage, validates all supplied quotations and derives the label. Conflicting
evidence, missing citations for support or unresolved obligations require abstention.
Automated silence can produce `NOT_ADDRESSED` with no citations, with document hash,
parser signature, model and coverage recorded in the finding. Model judgments of
semantics and obligation decomposition require human review. Coverage checks cannot
recover source content omitted during ingestion.

The complete serialized policy and requirement input must fit 12,000 characters.
The OpenAI request disables truncation and limits output to 1,200 tokens. Ollama uses a separate tokenizer preflight and reserves 1,024 tokens for output. Oversized input abstains before a call. Provider rejection or
incomplete output abstains after one attempt. Cost depends on the model and
complete input and output lengths. There is no automatic retry or batching.

`confirm-absence` validates a separately authored human attestation. It requires
the exact requirement object, document and version IDs, every stored segment ID,
reviewer, date, rationale and `ABSENT_AFTER_FULL_POLICY_REVIEW` conclusion. The
rationale should describe the material obligations, relevant scope, possible
conflicts and external references. Use the attestation only after resolving
controlling dependencies. The command checks attribution and coverage against the
stored version and emits a finding. The attestation and finding are separate from
evaluation annotations.

## NIST CSF IAM change impact

The CLI hash-checks two English framework PDFs and the NIST OLIR workbook.
It extracts CSF 1.1 wording from the Appendix A subcategory column and reuses
the CSF 2.0 Core extractor from the assessment worksheet. Each in-scope crosswalk
description must match its PDF and each relationship retains the workbook row.
Structural movement and mapping cardinality are computed separately from
deterministic word differences. An explicit NIST new-outcome designation is
recorded separately from missing relationships.

Policy impact uses the selected ingestion run and its aligned hybrid index.
Each candidate quotation is checked for a literal occurrence and source offsets.
History matching uses exact requirement, policy identity and version. A wording
change can trigger opt-in full-policy reassessment, with automated findings
shown separately from passage leads and carried-forward history.

## Local analyst workspace

The Streamlit entry point calls the existing ingestion, retrieval, assessment and
change impact APIs. The SQLite store supplies version and run metadata to the
document library. Browser uploads pass through the same byte limits and parser
as filesystem inputs. Text is displayed as text, with provenance beside excerpts
instead of rendering uploaded HTML.

The session caches models and indexes. Index cache keys include the selected run
IDs and the database and WAL file revisions. Explicit button actions produce
search and provider results tied to their input and session. OpenAI configuration
stays on the server. Local search, framework comparison and attributed absence
confirmation use local data. The workspace does not write evaluation annotations.

## Corpus and evaluation revision 2

The policy parser records section hierarchy and ordered-list positions as location metadata. The embedding input remains a literal slice of one normalized segment. The revised parser signature and chunking strategy produce new processing and chunk IDs. Re-ingest original captures to apply extraction changes before rebuilding indexes. Existing saved runs remain readable.
