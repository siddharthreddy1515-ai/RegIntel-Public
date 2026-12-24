# Corpus and evaluation remediation audit

All five original snapshots were reused locally. Questions were audited against policy text in source order without retrieval rankings. Every split has a separate question ledger containing original and revised wording, reason, category, scope, proposed answerability and pending status. All 25 questions remain candidates for human acceptance.

| Severity / defect | Root cause and consequence | Change and acceptance check |
|---|---|---|
| High: divided words and possessions | The model chunker treated WordPiece end offsets as permissible cut points. Actual token counts prevented truncation but allowed incomplete terms. | Use only whitespace-delimited word endings. Prefer paragraph and then sentence endings within each section and the actual encoder budget. A single oversized word raises an error. Check exact source slices, capacity and cut positions. |
| High: menu and footer retrieval | The HTML parser treated nav, header and footer as ordinary block breaks and traversed the entire site template. | Prefer main content and skip navigation/search landmarks. For the three exact reviewed HTML captures select the policy-body container: CMU content, Texas State policyContent and Stanford node-stanford-policy-body. Hash-scoping prevents applying template assumptions to changed versions. Verify substantive clauses and track known boilerplate markers. |
| High: disconnected list qualifications and headings | Heading-only segmentation flattened nested list boundaries. Token packing ignored newlines and sentences. | Retain nested list introductions and headings as section metadata; attach short introductory labels to the next provision. Preserve source order, paragraph breaks and individual source spans. No duplicated overlap or synthetic text is embedded. |
| Medium: PDF running text | PDFs expose pages and visual line wraps, with no reliable HTML-style clause hierarchy. | Preserve original page extractions and page references. Retain running headers/footers when removal could also remove a provision; residual PDF furniture remains a limitation. |
| High: ambiguous questions | The initial questions often asked about broad concepts or implied details accessible only through other policies. Binary relevance then depended on how broadly a reviewer interpreted the question. | Specify actor, condition and answer unit. Replace the broad Texas State eligibility question with guest sponsorship. Replace CMU's remote-sign-in question with two complementary facts about contracted agents and scope. Keep document-specific no-match probes. |
| High: accidental ground truth and stale IDs | v1 accepted attribution without distinguishing AI-assisted review. A mutable working pack could reference a superseded index. | Archive the five CMU judgments, start fresh, verify the ordered inventory fingerprint and source identity, reject pending judgments during export and retain provenance in scored results. |
| Medium: annotation effort and split exposure | Reviewers had separate inventories and broad questions without answer boundaries. The shared task file included held-out questions. | Store separate split ledgers. Development-only proposals join passages, quotations, candidate IDs and original-source locations. Reviewers can inspect all chunks; no ranked pooling. |

## Measurements

One CPU run per version over the same five verified snapshots. Model loading was outside timings. Ingestion used a fresh temporary SQLite store per document. Indexing includes model chunking, dense embedding and sparse index construction. Timings are observations, not comparative speed claims.

| Policy | Chunks v1 → v2 | v1 tokens min / median / p95 / max | v2 tokens min / median / p95 / max |
|---|---:|---|---|
| Carnegie Mellon | 12 → 9 | 31 / 71.5 / 256 / 256 | 16 / 53 / 121.2 / 146 |
| Texas State | 26 → 39 | 10 / 256 / 256 / 256 | 19 / 104 / 242.9 / 254 |
| Old Dominion | 7 → 7 | 13 / 253 / 256 / 256 | 45 / 185 / 252.7 / 253 |
| Richmond | 14 → 15 | 55 / 256 / 256 / 256 | 71 / 223 / 249 / 256 |
| Stanford | 60 → 41 | 4 / 41 / 115.85 / 255 | 25 / 46 / 85 / 255 |
| Total | 119 → 111 | | |

Detected alphanumeric-to-alphanumeric cuts fell from 3 to 0. The original Texas State chunks also broke a possessive after its apostrophe, a defect that the alphanumeric counter misses. Revised ordinal 15 contains “automatic deactivation of the account” and ordinal 22 contains “sponsor’s supervisor NetIDs”. The stronger regression requires every interior split to occur at whitespace.

Known HTML boilerplate markers occurred in 8 old chunks and 0 revised chunks. Detected standalone headings fell from 13 to 0. These are detector counts, not audited totals for every possible layout. All embeddings passed untruncated input length checks (0 over budget in either revision). Ingested documents: 5/5 each. Source-span/version/URL check failures: 0 in both. Total ingestion took 2.730 s then 2.785 s. Index construction took 3.903 s then 3.498 s. See before.json and after.json in evaluation/iam-v2 for per-policy BM25 latency, timing and ordered inventory hashes.

Run scripts/measure_corpus.py with iam-v2 using the offline L6 cache. To reproduce v1, run the same measurement script and corpus files with the src directory from Git revision 78eff0b first on PYTHONPATH (including parser subprocesses), passing iam. The latency probe is an unlabelled fixed string, with 20 in-memory BM25 queries per document. No final evaluation or model selection used these results.

Remaining limitations include PDF line breaks and page-spanning clauses, abbreviation ambiguity, rendered list numbering supplied by CSS, template changes outside the pinned captures, and manual review of answerability. Parent headings and list context are exposed as provenance; retrieval uses literal evidence text. Source publisher/version/licensing data are manifest metadata. On-page substantive policy metadata, such as the approval authority, can still be evidence when relevant to a question.

The full offline suite passed 114 tests in 47.39 seconds with the cached dense and reranking models and real-source checks enabled. Ruff passed. All three revision 2 exports contained zero completed reviews.
