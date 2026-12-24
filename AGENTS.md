# Repository engineering instructions

- Use Python 3.12, uv, explicit data contracts and the existing modular Python
  architecture. Maintain Windows and CPU-first compatibility.
- Reuse existing ingestion, SQLite, retrieval, assessment and Streamlit
  components. Keep retrieval independent of assessment. Measure before
  introducing dependencies or optimizations.
- Treat external documents as untrusted input. Preserve original text, source
  offsets, metadata, versions, hashes and licensing provenance. Handle failures
  explicitly.
- Evaluate documented alignment. Keep INSUFFICIENT_EVIDENCE explicit, require
  complete policy review before confirming absence, and check citation
  authenticity separately from semantic support.
- Preserve frozen evaluation inputs, source-document splits and benchmark
  artifacts. Keep held-out material separate. Distinguish AI-assisted review,
  independent human review and controlled test fixtures. Report measured results
  and uncertainty accurately.
- Run relevant pytest and Ruff checks. Document behavioral changes and
  limitations. Keep edits focused and avoid unnecessary refactoring.
- Inspect Git state before editing. Preserve unrelated changes. Exclude secrets,
  copyrighted source captures, private annotations, databases, model weights and
  generated indexes. Respect third-party license terms. Commit or push only
  within the authorized scope.
