"""Performance-only benchmark. Run each candidate in a fresh CPU process."""

import argparse
import json
import os
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import psutil

from regintel.retrieval.dense import DenseIndex
from regintel.retrieval.embeddings import DEFAULT_BATCH_SIZE, MODELS, SentenceTransformerEmbedder
from regintel.retrieval.model_chunks import model_chunks
from regintel.storage import load_retrieval_chunks, load_retrieval_documents


def peak_rss_bytes() -> int:
    if os.name == "nt":
        return psutil.Process().memory_info().peak_wset
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if platform.system() == "Darwin" else peak * 1024


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--database", type=Path, default=Path("data/processed/regintel.db"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    # Reuse the exact Phase 2 corpus and query workload.
    manifest = json.loads(Path("evaluation/phase1_results.json").read_text(encoding="utf-8"))
    runs = [
        (run["version_id"], run["processing_id"])
        for source in manifest["sources"]
        for run in source["strategies"]
        if run["configuration"]["strategy"] == "structure"
    ]
    legacy_chunks = load_retrieval_chunks(args.database, runs)
    documents = load_retrieval_documents(args.database, runs)
    queries = [
        row["query"]
        for row in json.loads(
            Path("evaluation/phase2_latency_queries.json").read_text(encoding="utf-8")
        )
    ]
    encoder = SentenceTransformerEmbedder(MODELS[args.model], threads=args.threads, offline=True)
    start = perf_counter()
    chunks = model_chunks(documents, encoder)
    chunking_seconds = perf_counter() - start
    encoder.encode([queries[0]])  # Warm up the CPU model before indexing.
    build_times = []
    for _ in range(3):
        start = perf_counter()
        index = DenseIndex.build(chunks, encoder)
        build_times.append(perf_counter() - start)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "dense.npz"
        index.save(path)
        index_bytes = path.stat().st_size
        reloaded = DenseIndex.load(path)
        if index.search_text(queries[0], encoder) != reloaded.search_text(queries[0], encoder):
            raise RuntimeError("Reloaded index changed search results")
        del reloaded

    timings, search_timings = [], []
    for query in queries:
        vector = encoder.encode([query])[0]
        index.search(vector)
        for _ in range(10):
            start = perf_counter()
            vector = encoder.encode([query])[0]
            encoded = perf_counter()
            index.search(vector)
            end = perf_counter()
            timings.append((end - start) * 1000)
            search_timings.append((end - encoded) * 1000)
    peak_bytes = peak_rss_bytes()
    token_counts = encoder.token_lengths([chunk.text for chunk in chunks])
    legacy_counts = encoder.token_lengths([chunk.text for chunk in legacy_chunks])
    max_tokens = encoder.max_tokens
    assert max(token_counts) <= max_tokens

    def summary(samples: list[float]) -> dict:
        return {"p50_ms": median(samples), "p95_ms": sorted(samples)[ceil(len(samples) * 0.95) - 1]}

    report = {
        "measured_at": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "cpu": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
        "python": platform.python_version(),
        "versions": {
            name: version(name)
            for name in ("numpy", "torch", "sentence-transformers", "transformers")
        },
        "model": encoder.model.repository,
        "revision": encoder.model.revision,
        "dimension": encoder.model.dimension,
        "cpu_threads": args.threads,
        "batch_size": DEFAULT_BATCH_SIZE,
        "runs": runs,
        "chunks": len(chunks),
        "max_model_tokens": max_tokens,
        "legacy_chunks": len(legacy_counts),
        "legacy_max_tokens": max(legacy_counts),
        "legacy_median_tokens": median(legacy_counts),
        "legacy_truncated_chunks": sum(n > max_tokens for n in legacy_counts),
        "aligned_max_tokens": max(token_counts),
        "aligned_median_tokens": median(token_counts),
        "chunking_seconds": chunking_seconds,
        "truncated_chunks": sum(n > max_tokens for n in token_counts),
        "build_seconds": build_times,
        "peak_process_rss_bytes": peak_bytes,
        "in_memory_vector_bytes": index.vector_bytes,
        "index_file_bytes": index_bytes,
        "search_metric": "cosine",
        "k": 10,
        "queries": len(queries),
        "latency_samples": len(timings),
        "query_embedding_and_search": summary(timings),
        "exact_search_only": summary(search_timings),
        "quality_blocker": "No human-verified relevance judgments",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
