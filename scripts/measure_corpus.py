"""Measure the frozen source-order inventories. Run once per code revision (see audit)."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from regintel.ingestion.pipeline import ingest
from regintel.retrieval import SparseIndex
from regintel.retrieval.annotations import Corpus
from regintel.retrieval.dense import DenseIndex
from regintel.retrieval.embeddings import MODELS, SentenceTransformerEmbedder
from regintel.retrieval.model_chunks import model_chunks
from regintel.storage import IngestionStore


def measure() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("revision", choices=("iam", "iam-v2"))
    args = parser.parse_args()
    corpus = Corpus.model_validate_json(
        Path("evaluation", args.revision, "corpus.json").read_bytes()
    )
    encoder = SentenceTransformerEmbedder(MODELS["minilm-l6"], offline=True)
    rows = []
    for policy in corpus.documents:
        path = Path("data/raw/evaluation-capture", policy.snapshot)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == policy.sha256
        with TemporaryDirectory() as tmp, IngestionStore(Path(tmp) / "bench.db") as db:
            start = perf_counter()
            run = ingest(path, policy.source, db)
            doc = db.get_document(run.version_id, run.processing_id)
            ingestion_s = perf_counter() - start
        start = perf_counter()
        chunks = model_chunks((doc,), encoder)
        dense = DenseIndex.build(chunks, encoder)
        sparse = SparseIndex(chunks)
        indexing_s = perf_counter() - start
        lengths = encoder.token_lengths([c.text for c in chunks])
        midword = failed = orphan = boiler = 0
        for c in chunks:
            span = c.spans[0]
            seg = doc.segments[span.segment_index]
            failed += (
                c.text != seg.normalized_text[span.start : span.end]
                or not span.section
                or c.version_id != policy.version_id
                or c.source.source_url != policy.source.source_url
            )
            midword += bool(
                span.start
                and seg.normalized_text[span.start - 1].isalnum()
                and seg.normalized_text[span.start].isalnum()
            )
            orphan += bool(
                len(c.text.split()) <= 12
                and not re.search(r"[.!?;]$", c.text.strip())
                and c.text.strip() in span.section
            )
            boiler += bool(
                re.search(
                    r"(?im)^\s*(site map|search terms|skip to main content|"
                    r"university policies|close search dialog|website feedback|"
                    r"related policies)\s*$",
                    c.text,
                )
            )
        # Timing probe only; never used in question construction or judgment preparation.
        start = perf_counter()
        for _ in range(20):
            sparse.search("policy review")
        bm25_ms = (perf_counter() - start) * 50
        result = dict(
            document=policy.key,
            chunks=len(chunks),
            lengths=[
                int(min(lengths)),
                float(np.median(lengths)),
                float(np.percentile(lengths, 95)),
                int(max(lengths)),
            ],
            over_limit=sum(n > encoder.max_tokens for n in lengths),
            midword=midword,
            orphan=orphan,
            boilerplate=boiler,
            provenance_failures=failed,
            ingestion_s=round(ingestion_s, 4),
            indexing_s=round(indexing_s, 4),
            bm25_ms=round(bm25_ms, 4),
            inventory_sha256=hashlib.sha256(
                "\n".join(c.chunk_id for c in dense.chunks).encode()
            ).hexdigest(),
        )
        rows.append(result)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    measure()
