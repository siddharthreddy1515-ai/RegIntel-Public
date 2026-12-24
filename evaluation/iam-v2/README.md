# IAM retrieval review, revision 2

Corpus and question revision: `iam-policy-eval-v2`. The manifest retains the v1 source hashes, versions, licensing notes and document assignments. The NIST reference is outside the searchable policy set. Only the selected split is opened by the preparation script. Five CMU decisions survive in the local `historical-cmu.json` archive with original attribution and an AI-assisted designation. Never reuse their IDs as revision 2 labels.

The frozen `retrieval.json` and `requirement_policy.json` inputs for each split
are local-only because the packs include policy-derived anchors or held-out task
definitions. An authorized evaluation replay requires the original unmodified
files in `evaluation/iam-v2/<split>/` as well as the pinned source captures.
The public-facing manifest, numeric benchmark record and application do not
require redistribution of those packs. Never substitute a different task file
for the frozen evaluation.

## Start development review

From the repository root, using the existing frozen captures and model cache:

```powershell
$env:HF_HOME = "$PWD\models\huggingface"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe scripts\review_annotations.py prepare --split development --offline
explorer.exe data\evaluation\iam-v2\development
```

Open a policy's **-proposals.json** alongside **retrieval.json**. Each proposal gives the bounded scope, extractive candidate answer, candidate IDs, full chunk text, quotations, source metadata, section or page and any suggested hard negatives. Read the original file at the snapshot path and inspect the complete **-chunks.json** inventory in source order. The display can contain the same sentence in different evidence contexts. Review one policy at a time. Proposal IDs and excerpts are suggestions. Check for omitted alternatives and exceptions before accepting.

Edit only the local retrieval.json. For a completed case set status to accepted or revised, provenance to AI-assisted human review for development, and judgment to an object with reviewed_by, reviewed_on (ISO date), rationale and relevant_chunk_ids. Enter your own attribution and date. Copy accepted IDs, remove wrong ones and add missed ones. Use an empty list only after confirming document-specific absence. For uncertain, rejected or defective cases leave judgment null, set the corresponding status and explain in reviewer_note. An answerability disagreement calls for question review. Keep the frozen wording and scope intact. Repreparation preserves review edits.

```powershell
.\.venv\Scripts\python.exe scripts\review_annotations.py export --split development
```

Exports contain only completed judgments and explicitly retain annotation provenance. Empty exports mean no completed judgments. Validation and test packs have full inventories but no proposed answers or passage IDs. Keep those directories outside development tuning. A human who independently searches the document can attribute an independent *judgment*. All questions still have AI authorship. Freeze reviewed held-out files before evaluation. Requirement-policy judgments stay in separate files.

## Binary relevance rubric

- **Direct** evidence states the fact, condition, deadline, actor or action in scope. Mark relevant.
- **Necessary support** supplies an applicable definition, antecedent or exception without which the answer would be incomplete. Mark relevant. Record the facet it supplies in the rationale.
- **Alternative** evidence independently establishes the same facet. Mark each valid alternative. One alternative suffices for facet coverage.
- **Topical** passages share a subject but add nothing required by the question. Exclude. A **hard negative** has a plausible answer for the wrong actor, account type, action or interval. For example, reviewing the policy annually does not establish an interval for reviewing privileged permissions.
- **No match** requires a full review of the designated policy. A cross-reference answers a request for the name of a standard, but does not establish procedures inside that standard. A document-level absence makes no claim about the other four documents.

For ordinary answerable cases, Recall@k counts retrieved relevant IDs divided by all relevant IDs. Precision@k divides by k even for short result lists. MRR@k uses the first relevant rank. Binary nDCG@k rewards all relevant results with discounted positions. All four exclude confirmed zero-relevance cases; report returned-any and empty-result rates separately for those. Pending cases are unscored. Retain binary metrics while data is sparse: graded judgments would introduce extra distinctions requiring reviewer calibration.

For a bounded multi-passage question record complementary facets and interchangeable IDs per facet in the rationale. Report complete evidence only if every required facet has at least one retrieved representative. MRR or finding a single relevant passage does not measure this. Facet completeness requires manual inspection for this revision. Score independent and assisted judgments separately.
