> Archived revision 1. Use the [revision 2 workflow](../iam-v2/README.md) for active review. Instructions below describe the historical version of the script.

The archived task files `retrieval.json` and `requirement_policy.json` are
local-only. Restore the exact original files in this directory for an
authorized historical replay. The corpus manifest remains tracked.

# IAM evaluation review

The [corpus manifest](corpus.json) freezes five policy snapshots by source URL,
document ID and SHA-256. It also records publisher versions, dates and licensing
status. The shared NIST CSF 2.0 PDF provides outcome definitions and stays outside
the policy retrieval corpus.

| Split | Policy documents | Retrieval prompts | Requirement-policy pairs |
| --- | --- | ---: | ---: |
| Development | Carnegie Mellon, Texas State | 10 | 10 |
| Validation | Old Dominion | 5 | 5 |
| Test | Richmond, Stanford | 10 | 10 |

Use development for iteration and validation for choosing settings. Keep the
test documents and judgments out of tuning, prompt design, threshold selection,
and model selection. Review the test set independently of those decisions.
Freeze the completed human-reviewed test judgments before running the final test.
Record their file hashes, the manifest revision, and the chosen configurations.
Keep earlier versions of judgments when corrections are needed. A changed source
snapshot needs a new corpus version. The source document keeps its split.

## Prepare a review pack

Install the optional CPU model runtime as described in the [project README](../../README.md).
Run from the repository root. The original files are in the local
`data/raw/evaluation-capture/` directory. To restore a missing file, download its
publisher URL from the manifest into that directory with the listed `snapshot`
filename. Preparation checks size and SHA-256 against the frozen capture.
If the publisher serves changed bytes, recover the original snapshot or create a
new corpus version before proceeding. A different download cannot replace the
frozen bytes. PDFs and HTML are kept out of Git.

```powershell
$env:HF_HOME = "$PWD\models\huggingface"
.\.venv\Scripts\python.exe scripts/review_annotations.py prepare --split development --offline
```

Use `--split validation` or `--split test` when preparing the corresponding
review. Omit `--offline` on the first run if the pinned MiniLM L6 model is
uncached. Each pack contains the selected split's two editable case files and
a chunk inventory and index per policy under `data/evaluation/iam/<split>/`.
Re-running preparation preserves edited case files. Chunk inventories include
normalized text, IDs and page or section spans. Use the original policy
snapshot for context, including where a page refers to another policy.

## Review and export

1. Review one case against its assigned document. Use the full policy, then use
   the chunk inventory to identify exact supporting passages. Exclude site
   navigation, related-policy link lists, and text from documents outside scope.
   Avoid using ranker output to decide which portions deserve review.
2. In the local `retrieval.json`, leave `judgment` null until reviewed. A completed
   judgment contains `reviewed_by` (reviewer ID), `reviewed_on` (ISO date),
   `rationale`, and `relevant_chunk_ids` (all supporting chunk IDs for that
   question in this document). Use an empty list only after checking the full
   assigned policy and confirming there are no relevant chunks. Keep uncertain
   cases pending for another reviewer.
3. In the local `requirement_policy.json`, compare the cited NIST outcome against
   the document's stated obligations. A completed judgment has the same reviewer,
   date, and rationale fields plus `label` and `evidence`. The labels are
   `SATISFIED`, `PARTIALLY_SATISFIED`, `NOT_ADDRESSED`, and
   `INSUFFICIENT_EVIDENCE`. Evidence is a list of objects with `chunk_id` and an
   exact `normalized_excerpt`. Positive alignment labels require supporting
   excerpts. Reserve `NOT_ADDRESSED` for absence after full policy review, and
   abstain when exclusions, inaccessible dependencies, or ambiguity leave the
   evidence insufficient. These judgments concern documented alignment.
4. Resolve disagreements with another human reviewer before releasing judgments.
   Record the adjudicating reviewer and rationale. Export only reviewed retrieval
   cases and run validation on requirement evidence with the command below.
   The script checks task definitions, chunk membership, and excerpt authenticity.
   Semantic judgments remain the reviewer's responsibility.

```powershell
.\.venv\Scripts\python.exe scripts/review_annotations.py export --split development
.\.venv\Scripts\regintel.exe hybrid-evaluate data/evaluation/iam/development/exports/txstate-iam-queries.json data/evaluation/iam/development/txstate-iam.npz --offline
```

The evaluator requires a nonempty query file, so wait for completed human reviews
before scoring. Run against the policy's own snapshot because relevance is scoped
to that document. Add `--mode hybrid --mode reranked` to compare those two
configurations explicitly. Reranking is optional in search and evaluation.
The current relevance tasks use a fixed L6 chunk inventory for comparison across
retrieval methods. An alternative segmentation needs its own checked chunk
judgments before quality scores can be compared.
