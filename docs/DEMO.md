# RegIntel · four-minute analyst demo

**Question** — When NIST changes an identity requirement, which provisions
should an analyst reopen, and what can those provisions establish?

## Prepare the workspace

Allow separate setup time. Use PowerShell 7 at the repository root after the
[locked installation](../README.md#run-locally). The demo uses public
development snapshots only. Keep all five files local.

- Place the [three NIST files](EVALUATION.md#nist-csf-iam-change-impact)
  in `data/raw` with the exact filenames listed there. The comparison verifies
  their SHA-256 hashes.
- For exact replay, use the original HTML captures for [CMU](https://www.cmu.edu/policies/information-technology/information-security-policy.html)
  and [Texas State](https://policies.txst.edu/university-policies/04-01-02.html)
  under `data/raw/evaluation-capture` as `cmu-information-security.html` and
  `txstate-iam.html`. These files are excluded from Git. Both publisher pages
  returned different bytes during final verification.
- For the final screen use the [local Ollama setup](../README.md#local-inference-with-ollama).
  No hosted account is required. Without Ollama, use the linked assessment
  screenshot for the last step.

**If you have only current copies**, skip the ingestion block below. Set
`$env:REGINTEL_UI_DATABASE = "data\processed\current-demo.db"`, then use the
launch block. Under **Documents → Import document**, upload each HTML file as
an organizational policy with its current title, publisher, source URL and
verified issue if available. Inspect the extraction before proceeding.
The same workflow applies, but sections, rankings and review outcomes can
differ. Keep these versions separate from the benchmark.

**Exact replay.** The following uses the frozen source metadata only after matching the original
bytes. It creates a separate demo store. The capture timestamps describe the
original snapshots. Use an unused demo path for the first run.

```powershell
$cli = ".\.venv\Scripts\regintel.exe"
$env:REGINTEL_UI_DATABASE = "data\processed\demo.db"
$manifest = Get-Content evaluation\iam-v2\corpus.json -Raw | ConvertFrom-Json
foreach ($doc in ($manifest.documents | Where-Object split -eq "development")) {
    $file = Join-Path data\raw\evaluation-capture $doc.snapshot
    if ((Get-FileHash $file -Algorithm SHA256 -ErrorAction Stop).Hash -ne $doc.sha256) {
        throw "Different version of $($doc.key). Check $($doc.source.source_url)"
    }
    $metadata = "data\raw\demo-$($doc.key).json"
    $doc.source | ConvertTo-Json -Depth 8 | Set-Content $metadata -Encoding utf8NoBOM
    & $cli ingest $file --metadata $metadata --database $env:REGINTEL_UI_DATABASE
    if ($LASTEXITCODE) { throw "Ingestion failed" }
}
& $cli change-impact --sources data\raw --format markdown
if ($LASTEXITCODE) { throw "Check the pinned NIST files" }
```

**Launch** from the same shell.

```powershell
$env:HF_HOME = "$PWD\models\huggingface"
$env:REGINTEL_UI_DOWNLOAD_MODELS = "1"
$env:REGINTEL_LLM_PROVIDER = "ollama"
$env:OLLAMA_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
$env:OLLAMA_NUM_CTX = "4096"
.\.venv\Scripts\python.exe -m streamlit run src\regintel\analyst.py
```

Open `http://127.0.0.1:8501`. Run the impact search once before presenting
to cache MiniLM L6 and prepare the index. With the model already cached,
`REGINTEL_UI_DOWNLOAD_MODELS=0` keeps retrieval offline.

## Walkthrough

| Elapsed | Action | What to inspect |
|---|---|---|
| 0:00–1:25 | Change impact · Select **PR.AA-01** and Texas State issue 11. Leave automatic reassessment off. Choose **Find potentially affected passages**. | Compare PR.AC-1 with PR.AA-01. Open **Official mapping provenance** and the first candidate's source context. The service-account definition warrants review. It cannot settle how hardware credentials are managed. Download the Markdown report. |
| 1:25–2:05 | Documents · Select CMU's **Information Security Policy** and its **Exceptions** section. | Check the extracted approval clause. Expand **Document provenance** to identify this exact version. CMU has no numbered issue. |
| 2:05–3:05 | Evidence search · Filter to CMU, leave Hybrid and top five selected, and search **Who approves exceptions to the Information Security Policy?** | The first result identifies the Information Security Office and the documentation requirement. Open **Source context for result 1**. The time shown covers ranking after index preparation. No generation is needed. |
| 3:05–4:00 | [Policy assessment](assets/policy-assessment.png) · Choose Texas State, **PR.AA-03** and **Complete stored policy**. With Ollama selected, choose **Run automated assessment**. | The serialized input exceeds the 12,000-character gate. The application returns **Insufficient evidence** before inference. Open **Finding provenance**. No one has confirmed absence, so leave the human attestation blank. |

The retained assessment screenshot shows the live local workspace with the pinned
December 2026 capture. NIST wording is republished courtesy of the National
Institute of Standards and Technology. The other three captures contain university
policy excerpts and are reserved for local review pending reuse permission.
The Documents screen counts stored ingestion chunks. Hybrid search
builds a separate tokenizer-aligned index, so Texas State has 38 stored chunks
and 39 L6 passages. Timing varies by machine and cache state.
