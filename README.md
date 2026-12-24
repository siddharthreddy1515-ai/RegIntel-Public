# RegIntel

Created and maintained by **Siddharth Reddy**.

RegIntel is a local security policy assessment and regulatory change-impact
workspace. It compares NIST CSF 1.1 and 2.0, retrieves evidence from versioned
identity and access management (IAM) policies, and identifies provisions that
may require reassessment. Findings describe documented policy alignment.
Operational implementation and legal compliance require separate verification.

[Four-minute demo](docs/DEMO.md) · [Technical report](docs/FINAL_REPORT.md) · [Retrieval results](evaluation/development-baseline-v2/report.md) · [Failure analysis](docs/BENCHMARK_DIAGNOSTICS.md)

![Policy assessment showing the full-policy budget abstention](docs/assets/policy-assessment.png)

The screenshot displays official NIST CSF 2.0 wording and RegIntel's
assessment status. NIST wording is republished courtesy of the National
Institute of Standards and Technology.

## What an analyst can do

| Workspace | Functionality |
|---|---|
| Documents | Inspect extracted text and source versions. |
| Evidence search | Filter by policy and open the complete cited section. |
| Policy assessment | Check obligations, conflicting evidence and abstention reasons. |
| Change impact | Compare framework outcomes and inspect potentially affected passages. |

The change report separates renumbering, splits and merges from wording changes.
Analysts can inspect the official mapping, follow a candidate passage to its source,
and export JSON or Markdown. A change alone cannot establish a gap.

## How it works

```mermaid
flowchart TD
    A["PDF, HTML or text"] --> B["Bounded parsing and source spans"]
    B --> C[("SQLite policy versions")]
    C --> D["BM25 and TF-IDF"]
    C --> E["MiniLM and exact NumPy search"]
    D -->|BM25| F["Reciprocal rank fusion"]
    E --> F
    F --> G["Ranked evidence and optional reranking"]
    H["NIST PDFs and official crosswalk"] --> I["IAM changes"]
    I -->|Current outcome| F
    G --> J["Citation checks and analyst review"]
    I --> J
    C -->|Complete policy| K["Optional structured assessment"]
    G --> K
    K --> J
```

One Python 3.12 package serves Streamlit and the CLI. PyMuPDF extracts PDF text,
Pydantic validates records, SQLite preserves versions and Sentence Transformers
runs on CPU. The CLI can persist vectors and source spans in NPZ files.
The workspace rebuilds session indexes when the selected documents change.

## What the experiments showed

On [BEIR SciFact](docs/RETRIEVAL_EXPERIMENTS.md), BM25 + MiniLM L6 fusion
scored **.692 nDCG@10**, .838 Recall@10 and .649 MRR@10 across 300 test
queries. Its paired nDCG gain over BM25 was .050 (95% bootstrap interval
.026 to .074). Median CPU time was 82 ms versus 12 ms on 20 queries.
L6 reranking reached .700 at 383 ms with an uncertain gain over fusion.
This measures scientific document retrieval. Policy evidence has a
separate, much smaller benchmark.

On two public development policies, nine answerable queries had AI-assisted
human relevance judgments. A tenth query tested document-specific absence.
These are **document-filtered** results at k = 3. Warm latency includes all
ten queries, five timed repetitions each.

| Search | Recall@3 | MRR@3 | Median ms |
|---|---:|---:|---:|
| BM25 | 1.000 | 0.759 | 0.068 |
| Hybrid | 1.000 | 1.000 | 14.913 |
| Hybrid + cross-encoder | 0.889 | 0.889 | 248.291 |

BM25 is the lightweight baseline. Hybrid is the provisional default. Reranking
added latency and moved one relevant passage from first to fourth in this pilot.
[All five methods and both scopes](docs/FINAL_REPORT.md#retrieval-pilot) are reported separately.

In a separate paired model run, all 77 selected references resolved exactly.
Qwen3 still treated account-owner credentials as proof of device authentication.
RegIntel checks the quote and leaves its meaning open to review. Independent
classification and policy-impact accuracy remain unmeasured.

## Run locally

Use PowerShell 7 from the repository root with `uv` on PATH. Initial installation
and model downloads require internet access.

```powershell
uv sync --locked --extra ui --extra dense
$env:HF_HOME = "$PWD\models\huggingface"
$env:REGINTEL_UI_DOWNLOAD_MODELS = "1"
.\.venv\Scripts\python.exe -m streamlit run src\regintel\analyst.py
```

Open [the local workspace](http://127.0.0.1:8501). For the opening **Change impact** view, place the
[three pinned NIST files](docs/EVALUATION.md#nist-csf-iam-change-impact) in
`data/raw` first. The [demo setup](docs/DEMO.md#prepare-the-workspace) also
loads the two public policies. With no framework files, use **Documents** to
import a local policy and **Evidence search** to try BM25 or TF-IDF.
Neither requires an API key or model weights. Set `REGINTEL_UI_DOWNLOAD_MODELS`
to `0` after caching the models. Keep the unauthenticated workspace on loopback.

### Local inference with Ollama

For optional local answers and assessments, start Ollama and install the model
if absent. Set the environment variables before starting Streamlit.

```powershell
ollama pull qwen3:4b-instruct-2507-q4_K_M
$env:REGINTEL_LLM_PROVIDER = "ollama"
$env:OLLAMA_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
$env:OLLAMA_NUM_CTX = "4096"
ollama list
```

Ollama selects numbered source lines. Python resolves their original text and
checks the evidence roles. Oversized complete reviews abstain before inference.

### Optional hosted inference

For OpenAI, set `REGINTEL_LLM_PROVIDER=openai`, `OPENAI_MODEL` to a structured
output model and `OPENAI_API_KEY` in the server environment before launch.
An explicit generation action sends selected text or the full policy to the
provider and may incur charges. Use approved data only. See
[environment variables](.env.example). The application does not load a dotenv file.

### Local versus hosted benchmark

Groq is limited to an explicitly authorized comparison on pinned public
development inputs. It cannot assess uploads. The [benchmark protocol](docs/EVALUATION.md#phase-92-local-versus-hosted-benchmark)
covers credentials, free-tier confirmation and pacing. No hosted call is needed for the demo.

## CLI and verification

With the demo sources prepared, run from the same shell. The sample uses the
version and processing IDs returned by ingestion. Repeated ingestion is idempotent.

```powershell
$cli = ".\.venv\Scripts\regintel.exe"
$db = "data\processed\demo.db"
$run = & $cli ingest data\raw\evaluation-capture\cmu-information-security.html --metadata data\raw\demo-cmu-information-security.json --database $db | ConvertFrom-Json
& $cli search "policy exceptions" --method bm25 --limit 1 --database $db --run $run.version_id $run.processing_id
& $cli change-impact --sources data\raw --format markdown
```

```powershell
.\.venv\Scripts\python.exe -m pytest -q -k "not test_all_revised_tasks_pending_and_split_is_frozen and not test_frozen_corpus_and_starter_cases"
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
```

The filter keeps two cross-split checks out of development runs. Tests requiring
private annotation packs skip when those files are absent. Real-source and
cached-model tests are opt-in. See [evaluation notes](docs/EVALUATION.md).

## Repository guide

| Path | Contents |
|---|---|
| [src/regintel](src/regintel) | CLI, Streamlit workspace, ingestion, retrieval, assessment and change analysis |
| [scripts](scripts) | Reproducible checks, benchmarks and review preparation |
| [tests](tests) | Controlled fixtures and opt-in integration checks |
| [evaluation](evaluation) | Source manifests and frozen measurements |
| [docs](docs) | [Architecture](docs/ARCHITECTURE.md), [decisions](docs/DECISIONS.md) and [scope](docs/PROJECT_SPEC.md) |

**Limits and attribution.** Text-layer PDFs only. Exact vector search targets
small corpora. The full-policy gate is 12,000 serialized characters. Source
documents, model files, databases and completed worksheets stay local.
Confirm reuse rights before redistributing excerpts or screenshots.

## License

Copyright (C) 2026 Siddharth Reddy. Original RegIntel code is licensed under
the [GNU Affero General Public License, version 3 only](LICENSE)
(`AGPL-3.0-only`) and provided without warranty. Dependencies, model weights,
datasets and external publications retain their own terms. See the
[third-party notices](THIRD_PARTY_NOTICES.md).

## AI assistance

AI-assisted development tools were used for implementation, testing and documentation. Evaluation included six AI-assisted human reviews and fifteen AI-only reviews, with AI-generated rationales. Independent assessment accuracy remains unmeasured.
