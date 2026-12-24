"""Development-only retrieval pilot. Run from the repository root with cached models."""

import hashlib
import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from pydantic import TypeAdapter
from review_annotations import (
    RAW,
    REVIEW_MODEL,
    TRACKED,
    WORK,
    check_file,
    check_inventory,
    read_cases,
    write_json,
)

from regintel.ingestion.models import Chunk
from regintel.retrieval.annotations import Corpus, validate_document_reviews
from regintel.retrieval.dense import DenseIndex
from regintel.retrieval.embeddings import SentenceTransformerEmbedder
from regintel.retrieval.evaluation import QueryCase, evaluate_modes
from regintel.retrieval.hybrid import (
    DEFAULT_CANDIDATES,
    HYBRID_MODES,
    RERANKER_MODEL,
    RERANKER_REVISION,
    RRF_K,
    CrossEncoderReranker,
    HybridRetriever,
)

OUTPUT = Path("data/evaluation/development-baseline-replay")
KS = (1, 3, 5, 10)
REPEATS = 5
# Ordinals explicitly distinguished in the reviewed rationales. These are diagnostic,
# non-exhaustive distractors, not exhaustively annotated negative qrels.
NEAR_MISSES = {
    "cmu-information-security-r04": (4, 6),
    "txstate-iam-r01": (18,),
    "txstate-iam-r03": (3,),
}


def record_ranking(replay, query, hits):
    if query in replay:
        raise ValueError(f"Duplicate query in benchmark replay: {query}")
    replay[query] = hits


def timed(fn, *args, **kwargs):
    start = perf_counter()
    value = fn(*args, **kwargs)
    return value, perf_counter() - start


def main():
    folder = WORK / "development"
    corpus = Corpus.model_validate_json((TRACKED / "corpus.json").read_bytes())
    policies = [p for p in corpus.documents if p.split == "development"]
    tasks, assessments = read_cases(folder, {p.key for p in policies}, "development")
    if len(tasks) != 10 or any(t.judgment is None for t in tasks):
        raise ValueError("Expected ten completed development reviews")
    indices, vectors, cost, fingerprints = {}, [], {}, {}
    for p in policies:
        check_file(p, RAW)
        path = folder / f"{p.key}.npz"
        index, cost[f"load_npz_{p.key}"] = timed(DenseIndex.load, path)
        if index.model != REVIEW_MODEL:
            raise ValueError("Wrong model revision")
        check_inventory(p.key, index.chunks)
        inventory = folder / f"{p.key}-chunks.json"
        if TypeAdapter(tuple[Chunk, ...]).validate_json(inventory.read_bytes()) != index.chunks:
            raise ValueError("Inventory contents differ from snapshot")
        expected = validate_document_reviews(p, index.chunks, tasks, assessments)
        for row, task in zip(expected, (t for t in tasks if t.document_key == p.key), strict=True):
            row["relevant_chunk_ids"] = list(row["relevant_chunk_ids"])
            row["annotation_provenance"] = task.provenance
        export = folder / "exports" / f"{p.key}-queries.json"
        if json.loads(export.read_bytes()) != expected or len(expected) != 5:
            raise ValueError("Export differs from reviewed development judgments")
        for file in [path, inventory, export, folder / "retrieval.json", TRACKED / "corpus.json"]:
            fingerprints[str(file)] = hashlib.sha256(file.read_bytes()).hexdigest()
        indices[p.key] = index
        with np.load(path, allow_pickle=False) as archive:
            vectors.append(archive["vectors"])

    chunks = tuple(c for index in indices.values() for c in index.chunks)
    joined, cost["assemble_split_dense"] = timed(
        lambda: DenseIndex(REVIEW_MODEL, chunks, np.concatenate(vectors))
    )
    encoder, cost["load_encoder"] = timed(SentenceTransformerEmbedder, REVIEW_MODEL, offline=True)
    reranker, cost["load_reranker"] = timed(CrossEncoderReranker, offline=True)
    engines = {}
    for key, index in {**indices, "split": joined}.items():
        engines[key], cost[f"build_sparse_{key}"] = timed(HybridRetriever, index, encoder, reranker)
    conditions = {}
    for scope in ("document", "split"):
        summaries, details = {}, {}
        for mode in HYBRID_MODES:
            details[mode] = {}
            replay = {}
            samples = {k: [] for k in KS}
            for task in tasks:
                index = indices[task.document_key]
                engine = engines[task.document_key if scope == "document" else "split"]
                gold = set(task.judgment.relevant_chunk_ids)
                distractors = {index.chunks[i].chunk_id for i in NEAR_MISSES.get(task.case_id, ())}
                hits = engine.search(task.query, mode, limit=10)
                ids = [h.chunk.chunk_id for h in hits]
                record_ranking(replay, task.query, hits)
                metrics = {}
                for k in KS:
                    engine.search(task.query, mode, limit=k)
                    for _ in range(REPEATS):
                        repeat, seconds = timed(engine.search, task.query, mode, limit=k)
                        if [h.chunk.chunk_id for h in repeat] != ids[:k]:
                            raise ValueError("Ranking differs across repetitions or cutoffs")
                        samples[k].append(seconds * 1000)
                    metrics[k] = dict(
                        missed=sorted(gold - set(ids[:k])),
                        hard_negatives=[i for i in ids[:k] if i in distractors],
                        returned=len(ids[:k]),
                    )
                details[mode][task.case_id] = dict(
                    query=task.query,
                    relevant_ranks={
                        i: ids.index(i) + 1 if i in ids else None for i in sorted(gold)
                    },
                    reviewed_by=task.judgment.reviewed_by,
                    annotation_provenance=task.provenance,
                    hard_negative_ids=sorted(distractors),
                    ranking=[
                        dict(
                            id=h.chunk.chunk_id,
                            document=h.chunk.document_id,
                            ordinal=h.chunk.ordinal,
                            score=h.score,
                        )
                        for h in hits
                    ],
                    at_k=metrics,
                )
            summaries[mode] = {}
            for k in KS:
                cases = [
                    QueryCase(
                        query=t.query,
                        relevant_chunk_ids=t.judgment.relevant_chunk_ids,
                        reviewed_by=t.judgment.reviewed_by,
                        annotation_provenance=t.provenance,
                    )
                    for t in tasks
                ]
                # Reuse the production quality evaluator. Replay timings are discarded.
                result = evaluate_modes(
                    frozenset(c.chunk_id for c in chunks),
                    cases,
                    {mode: lambda q, n, replay=replay: replay[q][:n]},
                    k=k,
                    repetitions=1,
                )["methods"][mode]
                sample = samples[k]
                multi = [t for t in tasks if t.category == "multi-passage"]
                summaries[mode][k] = dict(
                    **result["quality"],
                    no_match=result["no_match"],
                    complete_multi=sum(
                        not details[mode][t.case_id]["at_k"][k]["missed"] for t in multi
                    ),
                    multi_cases=len(multi),
                    warm_p50_ms=median(sample),
                    warm_p95_ms=sorted(sample)[ceil(0.95 * len(sample)) - 1],
                    latency_samples=len(sample),
                )
        conditions[scope] = dict(summary=summaries, queries=details)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(
        OUTPUT / "results.json",
        dict(
            corpus=corpus.id,
            documents={k: len(v.chunks) for k, v in indices.items()},
            embedding=asdict(REVIEW_MODEL),
            reranker=[RERANKER_MODEL, RERANKER_REVISION],
            rrf_k=RRF_K,
            candidates=DEFAULT_CANDIDATES,
            repetitions=REPEATS,
            requirement_reviews=sum(t.judgment is not None for t in assessments),
            setup_seconds=cost,
            input_sha256=fingerprints,
            environment=dict(
                cpu=platform.processor(),
                python=platform.python_version(),
                packages={
                    p: version(p)
                    for p in ["numpy", "torch", "sentence-transformers", "transformers"]
                },
            ),
            conditions=conditions,
        ),
    )

    write_report(json.loads((OUTPUT / "results.json").read_bytes()))


def write_report(data):
    lines = [
        "# First development retrieval benchmark",
        "",
        "Frozen revision `iam-policy-eval-v2`. Both reviewed exports matched the development "
        "tasks, document/version IDs, source hashes, ordered inventory fingerprints and L6 "
        "index contents. Five cases per policy, all AI-assisted human reviews. Nine positives, "
        "one CMU document-specific no-match, zero requirement-policy reviews.",
        "",
        "Document-filtered retrieval searches 9 CMU or 39 Texas State chunks. Split-wide "
        "retrieval searches their union of 48 using the same stored vectors. Sparse corpus "
        "statistics follow each search scope. Split-wide scores give credit only for designated "
        "document evidence. Other-document hits are unjudged for general semantic relevance.",
        "",
        "The existing TF-IDF, BM25, exact cosine, RRF (k=60, depth 20) and optional L2 "
        "cross-encoder over the fused shortlist were run unchanged on CPU. The JSON records "
        "model revisions, hashes, software versions, scores and per-query diagnostics.",
        "",
        "## Positive retrieval and warm latency",
        "",
        "Each row averages nine answerable queries equally. Precision divides by requested k "
        "even when fewer chunks are available. MRR and nDCG use the repository’s binary metrics. "
        "Latency uses all ten queries, one warm-up per query/mode/scope/k followed by five timed "
        "searches each (50 samples per cell). Median and nearest-rank p95 include query encoding "
        "and reranking when applicable. All repetitions matched the recorded ranking prefixes.",
    ]
    for scope, condition in data["conditions"].items():
        lines.extend(
            [
                "",
                f"### {scope.capitalize()} search",
                "",
                "| Mode | k | Recall | Precision | MRR | nDCG | p50 ms | p95 ms |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for mode, summary in condition["summary"].items():
            for k, row in summary.items():
                values = [
                    row[s]
                    for s in (
                        "recall_at_k",
                        "precision_at_k",
                        "mrr_at_k",
                        "ndcg_at_k",
                        "warm_p50_ms",
                        "warm_p95_ms",
                    )
                ]
                lines.append(f"| {mode} | {k} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
    lines.extend(
        [
            "",
            "## Completeness, no-match and failure cases",
            "",
            "CMU r05 requires both the agent definition and its applicability clause. Each entry "
            "below is the first tested cutoff with both facets. A single highly ranked facet "
            "counts as incomplete. The no-match column lists the number of hits for CMU r04 "
            "at k=1/3/5/10. In split-wide search this tests behavior on a document-specific "
            "no-match prompt; corpus-wide absence has not been judged.",
            "",
            "| Scope | Mode | Both facets by k | No-match hits | Missed evidence at k=10 |",
            "|---|---|---:|---|---|",
        ]
    )
    for scope, condition in data["conditions"].items():
        for mode, summary in condition["summary"].items():
            qs = condition["queries"][mode]
            complete = next((k for k, r in summary.items() if r["complete_multi"]), ">10")
            counts = qs["cmu-information-security-r04"]["at_k"].values()
            misses = [qid for qid, q in qs.items() if q["at_k"]["10"]["missed"]]
            lines.append(
                f"| {scope} | {mode} | {complete} | "
                + "/".join(str(r["returned"]) for r in counts)
                + " | "
                + (", ".join(misses) or "none")
                + " |"
            )
    lines.extend(
        [
            "",
            "Review-rationale distractors tracked in results.json are CMU r04 "
            "(policy maintenance and exception reviews), Texas State r01 (contractor versus guest) "
            "and Texas State r03 (general shared-account controls versus membership authority). "
            "Each query records which of these was returned at each cutoff. This diagnostic list "
            "is non-exhaustive. Null relevant ranks mean absent from the returned top ten.",
            "",
            "## Setup and reproducibility",
            "",
            "Single-process setup seconds, outside all warm measurements:",
            "",
        ]
    )
    for name, value in data["setup_seconds"].items():
        lines.append(f"- `{name}`: {value:.4f}")
    lines.extend(
        [
            "",
            "Dense corpus encoding was reused from the frozen indexes. The revision 2 "
            "corpus build previously measured 0.2314 s (CMU) and 1.1898 s (Texas State) for "
            "combined chunking, embedding and sparse indexing. Those historical costs are separate "
            "from this run’s snapshot load, split assembly and sparse index construction.",
            "",
            "From the repository root, with the reviewed development pack and cached models:",
            "",
            "```powershell",
            '$env:HF_HOME = "$PWD\\models\\huggingface"',
            '$env:HF_HUB_OFFLINE = "1"',
            r".\.venv\Scripts\python.exe scripts\benchmark_development.py",
            "```",
            "",
            "Timings depend on this host, cache and execution order. Five repetitions per query "
            "give a descriptive latency distribution. A single no-match and a single multi-passage "
            "case cannot estimate population performance. Only development judgments were used.",
        ]
    )
    lines.extend(["", "## Selected query diagnostics", ""])
    for scope, condition in data["conditions"].items():
        q = condition["queries"]
        contractor = "txstate-iam-r05"
        ranks = [
            next(iter(q[m][contractor]["relevant_ranks"].values())) for m in ("hybrid", "reranked")
        ]
        membership = q["bm25"]["txstate-iam-r03"]
        distractor = next(
            (
                i
                for i, h in enumerate(membership["ranking"], 1)
                if h["id"] in membership["hard_negative_ids"]
            ),
            None,
        )
        lines.append(
            f"- {scope.capitalize()} search: the contractor notice-period evidence "
            f"ranked {ranks[0]} with hybrid and {ranks[1]} after reranking. "
            f"For group membership authority, BM25 ranked the general shared-account "
            f"controls distractor {distractor}."
        )
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
