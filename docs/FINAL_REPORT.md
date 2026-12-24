# RegIntel technical report

**Can an analyst trace a changed NIST outcome to the exact text that warrants review?**
RegIntel demonstrates this workflow for identity and access management (IAM) in
NIST CSF 1.1 and 2.0. It links an official transition row, the two published
outcomes, a versioned organizational policy and candidate excerpts in one report.

The strongest result is traceability. The Texas State demonstration produced
seven review entries with 21 verified quotations. The clearest limitation is
interpretation. In a separate assessment experiment a model repeatedly cited
real account-owner provisions as proof of hardware authentication. A reviewer
still has to decide whether a passage establishes the claimed obligation.

[Workspace and screenshots](../README.md) · [Demo](DEMO.md) · [Measurement record](EVALUATION.md) · [Benchmark diagnostics](BENCHMARK_DIAGNOSTICS.md)

## Scope and system design

Security analysts and governance teams often have to revisit assessments when
framework authors split, combine or rewrite requirements. A renumbered outcome
may preserve the same duty. A familiar passage may cover only one of several
entities in the revised wording. RegIntel shows both distinctions. Its scope is
documented policy alignment. Operational testing, legal opinions, continuous
monitoring and automated compliance certification are outside the project.

The [Streamlit workspace](../src/regintel/analyst.py) and [CLI](../src/regintel/cli.py)
call the same Python package. SQLite retains the input and processing history.
Search runs in process. The workspace caches models and indexes using the
selected runs and database revisions. The CLI can reload an NPZ dense snapshot.
The application keeps findings in the session or in explicit exports. It has
no multi-user access control or durable approval service.

### From document to citation

1. A bounded subprocess parses text-layer PDFs with PyMuPDF, inert HTML by
   section and text by paragraph. Default limits include 20 MiB, 500 PDF pages,
   two million extracted characters and 30 seconds for parsing. This boundary
   does not limit operating-system memory or reconstruct scanned pages.
2. The store preserves raw bytes, original extracted text and normalized
   segments. The URL identifies the document. The document ID and file hash
   identify the version. Parser signature, media type and chunk settings
   identify processing. Reprocessing can coexist with the old run.
3. Chunks carry version, processing ID, ordinal, publisher metadata and page or
   section spans. Normalized offsets locate the candidate. The assessment
   verifier also requires a literal match in the original extraction at the
   corresponding location. Metadata records which publication claims were
   verified and whether reuse terms need review.
4. The analyst can inspect the surrounding section and publisher link.
   A missing section in the source extraction cannot be recovered by validating
   the stored offsets. See [architecture and limits](ARCHITECTURE.md).

### Ranking and evidence selection

The [custom sparse index](../src/regintel/retrieval/__init__.py) stores term
counts in a forward index and postings in an inverted index. Documents and
queries use casefolded Unicode terms. Boolean search tests membership.
TF-IDF uses raw counts, smoothed IDF and cosine similarity. BM25 uses positive
log IDF, `k1 = 1.5` and `b = 0.75`. Chunk IDs resolve ties deterministically.

Sentence Transformers produces 384-dimensional MiniLM vectors on CPU. NumPy
scores every eligible vector by cosine by default, with raw dot product
available. This makes ranking inspectable at small scale. Search work grows
linearly with the eligible inventory. The evaluation provides no large-scale
index comparison.

[Hybrid search](../src/regintel/retrieval/hybrid.py) filters by metadata before
ranking. BM25 and dense search each supply up to 20 candidates by default,
or more for a larger requested cutoff. Reciprocal rank fusion adds
`1 / (60 + rank)` for each list containing the chunk. The optional MiniLM L2
cross-encoder rescores query and passage pairs from the fused shortlist.
It cannot recover an item excluded from that shortlist.

The frozen comparison gives every method the same tokenizer-aligned chunks.
The interactive workspace uses ingestion chunks for standalone BM25 and TF-IDF.
For example, Texas State has 38 stored chunks and 39 aligned L6 passages.
A workspace search is therefore not a replay of the frozen ranking experiment.

### Grounded answers and assessment

OpenAI uses structured answers with generated quotations and local source IDs.
Local Ollama and the restricted Groq comparison use request-scoped evidence IDs.
The application numbers nonblank lines, retains source offsets and resolves
selections locally. The local question-answering path returns the selected text.
Unknown or repeated IDs, stale scope, invalid evidence roles and failed quote
checks can invalidate a response. Copying every line across several passages
also triggers abstention. This safeguard can reject a genuinely broad answer.

For [assessment](../src/regintel/assessment.py), the official outcome remains
the decision target. The ID path uses [review questions](../src/regintel/obligations.py)
for PR.AA-01 through PR.AA-06 and expects each obligation ID exactly once.
Support, explicit shortfall and conflict require citations. Unresolved or
missing decisions take no evidence IDs. Only complete review permits silence
to count as missing. The model assigns meaning and Python enforces the contract.

| Decision | Basis on the evidence-ID path |
|---|---|
| SATISFIED | Every material obligation has reported support and passes citation checks. |
| PARTIALLY_SATISFIED | Full review establishes both supported obligations and a concrete shortfall, without unresolved blockers. |
| NOT_ADDRESSED | Complete, unblocked review establishes absence across the outcome. A search miss cannot establish this. |
| INSUFFICIENT_EVIDENCE | Uncertainty, conflicting material, invalid selections, a missing dependency or insufficient review coverage prevents a reliable conclusion. |

Full review bypasses retrieval. It checks the stored version and segment
continuity, sends all eligible sections together and requires complete reported
coverage. The serialized input must fit 12,000 characters. Ollama additionally
checks the installed tokenizer, schema, framing and output reserve. The
application refuses oversized reviews without silently dropping text. An
automated finding stays unreviewed. Human confirmation requires a separate
version-bound attestation with every segment, reviewer, date and rationale.

### Framework changes and policy impact

The [change analyzer](../src/regintel/change_impact.py) hash-checks the
[official PDFs and crosswalk](EVALUATION.md#nist-csf-iam-change-impact),
compares the workbook descriptions with PDF wording and preserves page and
row references. Cardinality identifies splits and merges. Identifier movement
and word-level edits are recorded separately. An unlinked outcome remains
unresolved unless NIST explicitly states its disposition.

The scoped inventory covers PR.AC, PR.AA and direct neighbors PR.PT-4 and
PR.IR-01. Eight previous and seven current outcomes produced **11 validated
links and one explicit new outcome**, PR.AA-04. None were unresolved or
explicitly removed. This measures official lookup coverage. No mapping
predictor was evaluated.

For each current requirement the report offers candidate passages and a
reassessment focus. Prior findings can be flagged using the exact policy
version and previous requirement. Reassessment is opt-in. The Texas State
issue 11 example used three passages per entry and no model calls. PR.AA-01
surfaced a service-account definition. PR.AA-04 surfaced password and student
identity material that still requires review for assertion handling. No
historical findings were supplied in that demonstration. Impact precision
and recall remain unmeasured.

## Engineering experiments

The tables below describe separate historical runs. Document versions,
chunk inventories, questions and measurement boundaries differ. The only
quality scores here are retrieval metrics on assisted development judgments.
No held-out documents or judgments were opened for this report.

### Chunking and embeddings

In the [original ingestion check](../evaluation/phase1_results.json), fixed
256-token windows with 32-token overlap produced 57 NIST CSF 2.0 chunks and
6 CMU chunks. Structure-aware windows produced 67 and 12 respectively by
keeping pages and sections separate. All 142 chunks reconstructed from source
spans. This checked provenance. No relevance judgments compared those splits.

The ingestion tokenizer counted words and punctuation differently from the
embedding tokenizers. The 79 structure-aware chunks had a median of 265 model
tokens and a maximum of 334. The revised builder tokenizes each segment with
the selected model, reserves special tokens, and rechecks the final slices.
The subsequent corpus revision also preferred paragraph, sentence and whole-word
boundaries. Oversized single words fail explicitly.

| CPU model | Limit | Original over limit | Aligned over limit | Median build s, original → aligned | Query p95 ms, original → aligned |
|---|---:|---:|---:|---:|---:|
| MiniLM L3 | 128 | 62/79 | 0/149 | 1.34 → 2.45 | 7.32 → 8.32 |
| MiniLM L6 | 256 | 44/79 | 0/85 | 5.24 → 5.01 | 13.69 → 14.08 |

Each [embedding experiment](EVALUATION.md#phase-3-dense-retrieval) used two
CPU threads, three warm builds and 60 query embedding plus exact search samples
from six unlabelled queries. L3 built faster. L6 required fewer pieces and
remains provisional. The [aligned measurements](EVALUATION.md#phase-4-tokenizer-alignment-and-hybrid-rag)
establish input coverage, with no comparative relevance result for L3 versus L6.

Separately, the [five-policy extraction audit](CORPUS_AUDIT.md) recorded
119 → 111 aligned chunks, eight → zero chunks with known HTML boilerplate
markers, and three → zero detected cuts between alphanumeric characters.
Those detectors cannot certify a clean extraction for every document.

### Retrieval pilot

The frozen [revision 2 baseline](../evaluation/development-baseline-v2/report.md)
used five queries per development document. All ten had AI-assisted human
review. Nine answerable queries contribute equally to quality. The CMU
no-match query is separate. Document search used only the designated policy
(9 CMU or 39 Texas State chunks). Split search used all 48. Other-policy hits
received no credit and their broader relevance was unjudged.

At k = 3, recall measures relevant IDs recovered, precision divides hits by
three, MRR rewards the first relevant rank and binary nDCG rewards earlier
placement of all relevant IDs. Each latency cell includes one warm-up per
query followed by five timed searches per query, 50 samples including the
no-match query. Query encoding and optional reranking are included. Index
construction and model loading are excluded.

| Scope | Method | Recall | Precision | MRR | nDCG | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Document | TF-IDF | 0.944 | 0.333 | 0.648 | 0.696 | 0.054 | 0.067 |
| Document | BM25 | 1.000 | 0.370 | 0.759 | 0.813 | 0.068 | 0.152 |
| Document | Dense | 1.000 | 0.370 | 0.889 | 0.918 | 16.089 | 18.968 |
| Document | Hybrid | 1.000 | 0.370 | 1.000 | 1.000 | 14.913 | 20.861 |
| Document | Reranked | 0.889 | 0.333 | 0.889 | 0.889 | 248.291 | 569.091 |
| Split | TF-IDF | 0.889 | 0.333 | 0.519 | 0.605 | 0.106 | 0.162 |
| Split | BM25 | 1.000 | 0.370 | 0.704 | 0.771 | 0.109 | 0.175 |
| Split | Dense | 0.889 | 0.333 | 0.833 | 0.848 | 15.934 | 18.493 |
| Split | Hybrid | 1.000 | 0.370 | 0.944 | 0.959 | 15.391 | 20.519 |
| Split | Reranked | 0.889 | 0.333 | 0.833 | 0.848 | 508.675 | 608.199 |

Hybrid placed relevant evidence first for every positive document-filtered
query. The cross-encoder moved Texas State's contractor notice period from
first to fourth in both scopes. BM25 recovered all relevant IDs by three but
sometimes ranked a distractor first. Retain hybrid provisionally, BM25 as the
lightweight baseline and reranking as an option. This small set cannot support
a general ranking claim or further tuning.

The multi-passage CMU question needed both a definition and its scope clause.
Document-filtered hybrid found both by three, TF-IDF by five. All methods
returned hits on the document-specific no-match probe, even at one. A ranked
hit alone cannot show answerability. Privately saved rankings
cover k = 1, 3, 5 and 10. The earlier unlabelled
[85-chunk timing run](../evaluation/phase4_hybrid_results.json) measured
13.39 ms hybrid versus 486.90 ms reranked median at k = 10 and supplies no
additional quality judgments.

### Generated quotations versus selected IDs

In the [local evidence experiment](EVALUATION.md#phase-91-local-evidence-selection),
each model ran once per condition on three CMU questions and two policy-outcome
pairs, each assessed with retrieval and full text. One of the seven cases
exceeded the input gate in every condition. Both models used a 4,096-token
window and a 1,024-token generation reserve. The revised path changed the
prompt, evidence representation and schema together.

| Model and output | Schema-valid calls | Valid IDs / references | Exact text / valid IDs | Complete obligation sets |
|---|---:|---:|---:|---:|
| Qwen3 4B, quotations | 6/6 | 15/16 | 1/15 | Not requested |
| Qwen3 4B, IDs | 6/6 | 33/34 | 33/33 | 3/3 |
| Qwen2.5 3B, quotations | 4/6 | 9/9 | 0/9 | Not requested |
| Qwen2.5 3B, IDs | 6/6 | 45/59 | 45/45 | 2/3 |

The original models flattened line breaks or inserted labels into quotations.
The ID path reconstructed all 78 valid selections exactly. Counting invalid
IDs as failures gives 1/25 original versus 78/93 revised references, including
repeated selections and rejected proposals. The original 3B model also hit
the output cap twice. Incomplete output supplied no reference list.

Qwen2.5 generated faster on the warm ID requests. For example, the retrieved
Texas State case generated 127 tokens in 2.036 s versus Qwen3's 129 in 8.504 s.
The 3B response missed the expected obligation identifiers. Qwen3 covered
all 11 expected IDs across three assessment calls, versus 8/11 for Qwen2.5.
Both ID paths abstained on all four assessment conditions in this experiment.
These single observations motivated a provisional preference for Qwen3 in
assisted review. They do not establish a model quality ranking.

### Paired local and hosted run

The [completed comparison](BENCHMARK_DIAGNOSTICS.md) used the existing Qwen3
4B model through loopback Ollama and GPT-OSS 120B through Groq. It excludes the
[earlier local-only observation](EVALUATION.md#execution-and-local-observation).
The pair shared the ordered evidence, scope, instructions and schema within
each repetition. Groq was limited to these public inputs. OpenAI was outside
the comparison. Tokenizers differ. The shared Qwen estimate cannot predict
exact hosted usage.

Seven distinct cases × three repetitions × two models produced 42 scheduled
slots. Three paired Texas State full reviews stopped before dispatch, leaving
36 calls. One hosted call failed. The remaining 35 responses cover six cases.

| Observed quantity | Qwen3 4B | GPT-OSS 120B |
|---|---:|---:|
| Structured responses / calls | 18/18 | 17/18 |
| Exact selections / references | 59/59 | 18/18 |
| Substantive application results | 9 | 6 |
| Validated abstentions | 5 | 11 |
| Rejected selections | 4 | 0 |
| Provider failures | 0 | 1 |
| Reported prompt / completion tokens | 15,043 / 1,998 | 16,880 / 2,862 |
| Median end-to-end time, 18 executions each | 8.028 s | 51.192 s |
| Median provider total, 18 local and 17 hosted | 7.992 s | 0.197 s |

The four local rejections and the hosted error also produced application
abstentions. They are separated above to avoid treating technical failures as
model decisions. The failing request has no token measurements.

**Timing.** The runner spaced hosted starts 61 seconds apart. Its end-to-end
clock included the remaining wait after the intervening local work. Across 18
hosted executions the median transport time outside attempts was 50.207 s.
The historical run did not isolate exact sleep time. No retries occurred.
The 17 successful hosted attempts had a median of 0.802 s including connection
and response handling. The median reported queue was 0.309 s. Groq's provider
total excludes queue time and Ollama's includes loading. A matching local
HTTP-only duration is unavailable. The revised harness measures pacing,
requests and validation separately without rewriting the historical data.

**Provider failure.** The third retrieved CMU assessment received HTTP 400.
The previous two calls used the same schema and evidence, differing in scope
token. The body was discarded, so the cause remains unknown. Subsequent
diagnostics retain only allowlisted categories. A 400 is never retried.

## Completed development review

The local `data/evaluation/iam-v2/development/model-comparison-reviewed.md`
was checked against run `20261218T201136-261670Z`. The [worksheet generator](../scripts/prepare_benchmark_review.py)
verified the original result digest, reconstructed the anonymous groups and
matched the inventories to the two pinned policies and cached retrieval results.
After removing judgment and rationale text, the reviewed case sections and
source appendix matched that reconstruction. All 21 entries were present and
their cited line IDs resolved. One shared judgment can cover several identical
responses. Different reasoning, blockers or selections stayed separate.

**Attribution.** A human reviewer reviewed entries 1–6 with ChatGPT assistance, including a
revision to case 4 B1. ChatGPT reviewed entries 7–21 and wrote all 21 rationales.
Both had prior exposure to results. These are assisted development observations.
They provide no independent ground truth, human absence confirmation or
classification accuracy estimate.

| Worksheet judgment | Human assisted | AI only | Total groups |
|---|---:|---:|---:|
| Correct answer | 2 | 0 | 2 |
| Justified abstention on supplied passages | 2 | 4 | 6 |
| Technical failure with safe fallback | 1 | 3 | 4 |
| Unsupported SATISFIED | 1 | 2 | 3 |
| Overly cautious abstention under document-only scope | 0 | 6 | 6 |
| Total | 6 | 15 | 21 |

- **CMU questions.** Both models repeatedly selected the approving office
  and last review date. The available password evidence gave no numeric
  minimum. One local response returned the wrong scope and selected every
  line. The application rejected it.
- **Texas State PR.AA-03.** The model received separate questions about users,
  services and hardware. In all three local repetitions it inferred device
  authentication from account ownership, limited access and user credentials.
  The service-account rule was pertinent. The MFA definition alone could not
  establish deployment. All three hosted proposals left hardware unresolved,
  though one overstated MFA use. The three unsupported decisions repeat one
  case. The validator can check provenance and structure but cannot tell which
  entity the credential authenticates.
- **CMU PR.AA-02.** Retrieved and full inputs contained the same 35 lines.
  The three local retrieved proposals attached evidence to unresolved
  obligations and failed validation. The two returned hosted proposals
  abstained. Both models reported all nine segments in full review and left
  proofing, binding and their interaction-dependent conditions unresolved.
  The six full-review entries reflect one AI-only recommendation to consider
  absence within the capture. Unseen controlling procedures could change
  that interpretation. No finding was relabeled.
- **Context refusal.** The serialized Texas State input occupied 42,507
  characters versus CMU's 4,466. The application stopped the larger case
  before tokenizer checks or inference. No semantic judgment applies.

The earlier private calibration record has separate
provenance and passage numbering. Its assisted full-document conclusions
cannot substitute for independent assessment labels or a completed human
attestation.

## Limits and priorities

1. Freeze the rubric and configuration before independent review of unseen
   documents. Include policies with direct device requirements, conditional
   controls and conflicting provisions. Report results by document and separate
   coverage, semantic support and classification. Two development policies
   cannot establish generalization.
2. Evaluate larger-policy review against explicit coverage and conflict checks
   before changing the input limit. Preserve abstention whenever a material
   section or controlling reference is unavailable.
3. Profile memory, indexing and warm queries on larger corpora before changing
   exact search. Retain raw timing samples and compare identical boundaries.
4. Keep private documents and credentials outside Git. The [manifest](../evaluation/iam-v2/corpus.json)
   records licensing uncertainty. Public availability alone does not establish
   permission to redistribute the policies or excerpts. Review screenshot and
   benchmark excerpt rights and choose a repository license before public
   redistribution. The final GitHub repository uses private visibility.

AI-assisted development tools supported engineering, tests and documentation.
The final report consolidates existing measurements and the verified local demo.
