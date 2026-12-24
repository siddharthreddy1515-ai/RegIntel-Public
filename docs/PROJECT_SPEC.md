# RegIntel — Project Specification

## 1. Project overview

**Name:** RegIntel

**Title:** Evidence-Grounded Security Policy Assessment and Framework Change Impact Engine

**Objective:** Build an AI-powered decision-support application that assesses organizational security policies against NIST cybersecurity outcomes, identifies potential alignment gaps and determines which policies require reassessment when cybersecurity frameworks change.

The application is intended for security analysts, compliance analysts and Governance, Risk and Compliance (GRC) professionals.

It is not a generic RAG chatbot.

## 2. Project scope

- Primary framework: NIST CSF 2.0.
- Historical framework: NIST CSF 1.1.
- Supporting references: Selected NIST SP 800-53 controls.
- Initial domain: Identity management, authentication and access control.
- Real public organizational security policies.
- Custom hybrid retrieval engine.
- Evidence-grounded policy assessment.
- Framework change impact analysis.
- Minimal analyst interface.
- Human review.
- Reproducible evaluation.

The project must remain a single application with independently testable modules.

## 3. Core functionality

### A. Document ingestion

- Support PDF, HTML and plain-text documents.
- Extract and normalize text.
- Preserve document structure.
- Support fixed-size and structure-aware chunking.
- Preserve source metadata and version information.
- Generate deterministic document, document-version and chunk identifiers.
- Preserve page numbers or section references.
- Detect duplicate document versions.
- Reject unsupported or malformed inputs explicitly.
- Enforce reasonable file size and processing limits.

### B. Hybrid RAG engine

Implement:

- Tokenization and preprocessing.
- Forward and inverted indexes.
- Vocabulary and posting lists.
- Boolean retrieval.
- Term frequency and inverse document frequency.
- TF-IDF.
- BM25.
- Dense embeddings.
- Cosine similarity and dot-product similarity.
- Exact vector search.
- Metadata filtering.
- Reciprocal Rank Fusion.
- Cross-encoder reranking.
- Context construction.
- Grounded LLM generation.
- Source citations.

Compare the following retrieval configurations:

1. TF-IDF.
2. BM25.
3. Dense retrieval.
4. Hybrid retrieval.
5. Hybrid retrieval with reranking.

Keep retrieval independently usable and testable.

### C. Policy assessment

Given a cybersecurity outcome and relevant organizational policy evidence, classify documented alignment as:

- SATISFIED
- PARTIALLY_SATISFIED
- NOT_ADDRESSED

Maintain INSUFFICIENT_EVIDENCE as a separate abstention state.

Implement:

- Structured requirement representation.
- Structured assessment outputs.
- Semantic evidence matching.
- Contradiction detection.
- Deterministic validation where applicable.
- Evidence sufficiency checks.
- Abstention mechanism.

### D. Evidence verification

Each assessment must preserve:

- Framework version.
- Outcome identifier.
- Organizational policy identifier and version.
- Supporting policy excerpts.
- Source URL.
- Page or section reference.
- Assessment classification.
- Assessment rationale.
- Evidence verification status.
- Human review status.

Verify every quoted excerpt against the stored source text.

Do not equate quotation authenticity with semantic correctness.

### E. Change impact analysis

This is the headline product feature.

- Ingest NIST CSF 1.1 and CSF 2.0.
- Integrate the official NIST crosswalk.
- Identify added, removed, modified, split and merged outcomes where supported by available evidence.
- Identify organizational policies potentially affected by framework changes.
- Reassess affected policies.
- Preserve historical assessment results.
- Generate evidence-backed change impact findings.

Evaluate framework mapping correctness separately from organizational policy impact correctness.

### F. Analyst interface

Build a minimal interface that supports:

- Document upload and management.
- Policy assessment execution.
- Alignment findings with source citations.
- Framework version comparison.
- Change impact findings.
- Human review and approval.

Prioritize usability and functionality over visual complexity.

## 4. Data sources

Authoritative sources:

- NIST Cybersecurity Framework:
  https://www.nist.gov/cyberframework

- NIST OSCAL content:
  https://github.com/usnistgov/oscal-content

- NIST Cybersecurity and Privacy Reference Tool:
  https://csrc.nist.gov/Projects/cprt/catalog

- Official NIST CSF 1.1 to 2.0 crosswalk.

Organizational sources:

- Public university information security policies.
- Public institutional access control policies.
- Public organizational security handbooks.

Record the provenance and licensing status of every collected document.

Initial evaluation targets:

- At least 5 real organizational policy documents.
- Approximately 100 manually labelled requirement-policy pairs.
- Approximately 30 manually verified change impact cases.
- Approximately 30 separately labelled synthetic stress tests.

Create annotation schemas and lightweight annotation tooling when required.

Records requiring human annotation must remain explicitly unlabelled until verified.

## 5. Architecture

Use a modular monolith.

```text
NIST Frameworks + Organizational Policies
                  |
         Document Ingestion
                  |
      Preprocessing and Chunking
                  |
       Hybrid Retrieval Engine
          /               \
     BM25 Search       Dense Search
          \               /
        Reciprocal Rank Fusion
                  |
              Reranking
                  |
        Context Construction
                  |
        Policy Assessment
                  |
       Evidence Verification
                  |
         Structured Findings
          /               \
     Gap Analysis     Change Impact
          \               /
           FastAPI Backend
                  |
          Analyst Interface
```

Proposed repository structure:

```text
regintel/
├── AGENTS.md
├── README.md
├── pyproject.toml
├── .gitignore
├── .env.example
├── src/
│   └── regintel/
│       ├── ingestion/
│       ├── retrieval/
│       ├── assessment/
│       ├── evidence/
│       ├── change_impact/
│       ├── storage/
│       └── api/
├── tests/
├── data/
│   ├── raw/
│   ├── processed/
│   └── evaluation/
├── evaluation/
├── experiments/
├── docs/
└── frontend/
```

This structure is provisional. Create modules and directories only when needed. Do not populate the repository with unnecessary empty abstractions.

## 6. Implementation phases and acceptance criteria

### Phase 1 — Foundation and ingestion

Implement:

- Repository initialization.
- Python environment and dependency management.
- Initial authoritative document collection.
- Document and chunk data contracts.
- PDF, HTML and text parsing.
- Text normalization.
- Tokenization.
- Fixed-size and structure-aware chunking.
- Metadata preservation.
- Stable identifiers.
- Duplicate detection.
- Explicit error handling.
- Ingestion tests.

Acceptance criteria:

- Project environment installs successfully using documented commands.
- Ingestion executes against at least one genuine authoritative NIST document and one genuine public organizational policy, or reports precise external download blockers.
- PDF, HTML and plain-text ingestion tests pass.
- Re-ingestion of identical content with identical processing configuration produces identical identifiers and chunks.
- Changed document content produces a distinct document-version identifier.
- Every chunk references its parent document and document version.
- Every real-source chunk carries source provenance and a page or section reference.
- Unknown publication versions are recorded as unknown rather than invented.
- Duplicate ingestion does not produce duplicate records.
- Malformed and unsupported documents fail explicitly.
- File size and processing limits are enforced.
- Original source text remains available for future citation verification.
- All tests pass.
- Documentation reflects actual implementation status.

### Phase 2 — Sparse retrieval

Implement:

- Forward and inverted indexes.
- Posting lists.
- Boolean retrieval.
- TF-IDF.
- BM25.
- Sparse retrieval evaluation.

Acceptance criteria:

- Ranking calculations pass hand-computed test cases.
- BM25 is cross-checked against a compatible reference implementation.
- Empty queries, missing terms and empty corpora are handled correctly.
- Ranking is deterministic.
- Retrieval quality and latency are measured on available verified evaluation data.
- Missing ground-truth labels are reported as an evaluation blocker.

### Phase 3 — Dense retrieval

Implement:

- Embedding generation.
- Embedding model comparison.
- Cosine similarity and dot product.
- Exact vector search.
- Embedding persistence.
- Optional optimized indexing if justified.

Acceptance criteria:

- Similarity calculations pass deterministic tests.
- Document and query embedding dimensions are validated.
- Index persistence and reloading are tested.
- Embedding model selection is supported by measurements.
- Memory consumption, indexing time and query latency are recorded.

### Phase 4 — Hybrid RAG

Implement:

- Sparse and dense retrieval integration.
- Reciprocal Rank Fusion.
- Metadata filtering.
- Cross-encoder reranking.
- Context construction.
- Grounded answer generation.
- Citation propagation.

Acceptance criteria:

- RRF passes deterministic ranking tests.
- Metadata filters restrict retrieval correctly.
- Retrieved results preserve provenance.
- Retrieval configurations can be evaluated independently.
- Grounded generation abstains when evidence is insufficient.
- Provider failures are handled explicitly.
- No evaluation improvement is claimed without supporting measurements.

### Phase 5 — Policy assessment

Implement:

- Requirement representation.
- Zero-shot LLM baseline.
- Alignment classification.
- Contradiction detection.
- Evidence verification.
- Abstention.

Acceptance criteria:

- Assessment outputs conform to validated schemas.
- Retrieval failure results in abstention rather than NOT_ADDRESSED.
- Fabricated quotations are rejected.
- Genuine but irrelevant citations are distinguishable from supporting evidence during evaluation.
- Classification and abstention metrics are computed against verified labels.
- Findings preserve source provenance.

### Phase 6 — Full-policy absence verification

Review complete stored policy coverage within a bounded automated request or
validate an attributed human attestation. Record scope and abstain on unresolved evidence.

### Phase 7 — Regulatory change impact

Implement:

- Framework version ingestion.
- Official crosswalk integration.
- Framework change classification.
- Affected-policy identification.
- Targeted policy reassessment.
- Historical assessment preservation.

Acceptance criteria:

- Official mappings are imported and validated against their source.
- One-to-many and many-to-one mappings are supported.
- Potentially affected policies are identifiable.
- Unaffected policies are not unnecessarily reassessed.
- Historical findings remain accessible.
- Policy impact accuracy is evaluated against manually verified cases.

### Phase 8 — Minimal compliance analyst UI

The local Streamlit workspace covers document ingestion, search, evidence
inspection, assessment, human absence attestation and change impact reporting.
It reuses the existing Python APIs and SQLite store.

### Later application and deployment work

Implement:

- FastAPI endpoints.
- SQLite persistence.
- Minimal analyst interface.
- Human review workflow.
- Audit history.
- Docker configuration.
- GitHub Actions.

Acceptance criteria:

- End-to-end document assessment works.
- Findings and citations are accessible through the interface.
- Human review decisions persist.
- Invalid requests and processing failures return appropriate errors.
- Docker execution succeeds.
- CI runs automated tests.
- Secrets are excluded from version control.

### Phase 9 — Final evaluation

Implement and execute:

- Held-out evaluation.
- Baseline comparisons.
- Ablation studies.
- Performance profiling.
- Error analysis.
- Security tests.
- Final documentation.

Acceptance criteria:

- Evaluation datasets and configurations are versioned.
- Test data remains independent of tuning data.
- Reported metrics are reproducible.
- Confidence intervals are included where statistically appropriate.
- Known limitations and failure modes are documented.
- AI-assisted development is disclosed accurately.
- README contains working setup and execution instructions.

## 7. Evaluation metrics

Retrieval:

- Recall@K
- Precision@K
- MRR
- nDCG@K

Classification:

- Macro-F1
- Precision
- Recall
- Confusion matrix

Abstention:

- Coverage
- Selective accuracy
- False assessment rate

Evidence:

- Citation authenticity
- Semantic support accuracy

Change impact:

- Precision
- Recall
- F1

Performance:

- p50 and p95 latency
- Memory consumption
- Indexing time
- Inference cost

Only report metrics that have actually been measured.

## 8. Engineering reference

VisionQuest:

https://github.com/akshaykasturi/HCLTECH_Hackathon_VisionQuest

Consult this repository for evaluation methodology and documentation standards only if accessible.

Do not copy its implementation or speculate about inaccessible repository content.

## Final implementation status

The local workspace, CLI, full-policy review and IAM change comparison are
implemented. The [final report](FINAL_REPORT.md) summarizes completed development
experiments and assisted review. Held-out evaluation, independently verified
classification and policy-impact metrics, and deployment remain outside
the delivered prototype.
The prototype is complete. The GitHub repository remains private while
third-party reuse rights and licensing clearance remain unresolved.

## Corpus and evaluation revision 2

The active five-policy corpus and split-specific retrieval tasks use `iam-policy-eval-v2`. See the [corpus audit](CORPUS_AUDIT.md) for the measured comparison and the [review protocol](../evaluation/iam-v2/README.md) for annotation provenance. Historical v1 judgments are excluded. The ten-query development retrieval baseline is frozen. [Assessment calibration](EVALUATION.md#development-assessment-calibration) covers two development pairs only. Human full-policy confirmation remains pending.
