"""Prepare local document review packs and export human-reviewed relevance judgments."""

import argparse
import hashlib
import json
from pathlib import Path

from pydantic import TypeAdapter

from regintel.ingestion.pipeline import ingest
from regintel.retrieval.annotations import (
    Corpus,
    RequirementCase,
    ReviewTask,
    Snapshot,
    validate_document_reviews,
)
from regintel.retrieval.dense import DenseIndex
from regintel.retrieval.embeddings import MODELS, SentenceTransformerEmbedder
from regintel.retrieval.model_chunks import model_chunks
from regintel.storage import IngestionStore

TRACKED = Path("evaluation/iam-v2")
RAW = Path("data/raw/evaluation-capture")
WORK = Path("data/evaluation/iam-v2")
REVIEW_MODEL = MODELS["minilm-l6"]


def check_file(snapshot: Snapshot, raw: Path) -> Path:
    path = raw / snapshot.snapshot
    if not path.is_file() or path.stat().st_size != snapshot.bytes:
        raise ValueError(
            f"Missing or changed snapshot {path}; publisher: {snapshot.source.source_url}"
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != snapshot.sha256:
        raise ValueError(f"Snapshot hash differs from frozen corpus: {path}")
    return path


def read_cases(
    folder: Path, keys: set[str], split: str
) -> tuple[list[ReviewTask], list[RequirementCase]]:
    retrieval_path = folder / "retrieval.json"
    requirements_path = folder / "requirement_policy.json"
    retrieval = TypeAdapter(list[ReviewTask]).validate_json(retrieval_path.read_bytes())
    requirements = TypeAdapter(list[RequirementCase]).validate_json(requirements_path.read_bytes())
    rows = [*retrieval, *requirements]
    if any(row.document_key not in keys for row in rows):
        raise ValueError("Annotation case references a document outside the selected split")
    if len({row.case_id for row in rows}) != len(rows):
        raise ValueError("Annotation case IDs must be globally unique")
    # Reviewers may edit judgments only; the unreviewed task definitions are frozen.
    for path, cases, schema in (
        (retrieval_path, retrieval, ReviewTask),
        (requirements_path, requirements, RequirementCase),
    ):
        originals = TypeAdapter(list[schema]).validate_json(
            (TRACKED / split / path.name).read_bytes()
        )
        editable = {"judgment", "provenance", "status", "reviewer_note"}
        if [row.model_dump(exclude=editable) for row in cases] != [
            row.model_dump(exclude=editable) for row in originals if row.document_key in keys
        ]:
            raise ValueError(f"Task definitions differ from the frozen starter: {path.name}")
    if split == "development" and any(
        row.provenance == "independent human judgment" for row in retrieval
    ):
        raise ValueError("Development reviewers see AI proposals; mark their judgments assisted")
    return retrieval, requirements


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def check_inventory(policy_key, chunks):
    reports = json.loads((TRACKED / "after.json").read_bytes())
    expected = next(row for row in reports if row["document"] == policy_key)
    digest = hashlib.sha256("\n".join(c.chunk_id for c in chunks).encode()).hexdigest()
    if expected["inventory_sha256"] != digest:
        raise ValueError(f"Unexpected chunk inventory revision: {policy_key}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "export"))
    parser.add_argument("--split", required=True, choices=("development", "validation", "test"))
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument(
        "--offline", action="store_true", help="Use a cached public embedding model"
    )
    args = parser.parse_args()
    corpus = Corpus.model_validate_json((TRACKED / "corpus.json").read_bytes())
    selected = [policy for policy in corpus.documents if policy.split == args.split]
    keys = {policy.key for policy in selected}
    review_dir = args.work / args.split
    try:
        if args.action == "prepare":
            check_file(corpus.reference, args.raw)
            paths = [check_file(policy, args.raw) for policy in selected]
            review_dir.mkdir(parents=True, exist_ok=True)
            for name in ("retrieval.json", "requirement_policy.json"):
                output = review_dir / name
                if not output.exists():
                    rows = json.loads((TRACKED / args.split / name).read_bytes())
                    write_json(output, [row for row in rows if row["document_key"] in keys])
            tasks, _ = read_cases(review_dir, keys, args.split)
            encoder = SentenceTransformerEmbedder(REVIEW_MODEL, offline=args.offline)
            with IngestionStore(review_dir / "corpus.db") as store:
                for policy, path in zip(selected, paths, strict=True):
                    run = ingest(path, policy.source, store)
                    if (run.document_id, run.version_id) != (policy.document_id, policy.version_id):
                        raise ValueError(f"Ingestion identity differs for {policy.key}")
                    doc = store.get_document(run.version_id, run.processing_id)
                    chunks = model_chunks((doc,), encoder)
                    check_inventory(policy.key, chunks)
                    DenseIndex.build(chunks, encoder).save(review_dir / f"{policy.key}.npz")
                    write_json(
                        review_dir / f"{policy.key}-chunks.json",
                        [chunk.model_dump(mode="json") for chunk in chunks],
                    )
                    if args.split == "development":
                        proposals = []
                        for task in tasks:
                            if task.document_key != policy.key:
                                continue
                            evidence = []
                            for anchor in task.proposal_anchors:
                                found = False
                                for chunk in chunks:
                                    for line in chunk.text.strip().splitlines():
                                        if anchor.casefold() in line.casefold():
                                            segment = doc.segments[chunk.spans[0].segment_index]
                                            if line not in segment.original_text:
                                                raise ValueError(
                                                    f"Nonliteral quotation: {task.case_id}"
                                                )
                                            evidence.append(
                                                dict(
                                                    chunk=chunk.model_dump(mode="json"),
                                                    quotation=line,
                                                )
                                            )
                                            found = True
                                if not found:
                                    raise ValueError(f"Proposal anchor missing for {task.case_id}")
                            proposals.append(
                                dict(
                                    case=task.model_dump(mode="json"),
                                    snapshot=str(path),
                                    inventory=f"{policy.key}-chunks.json",
                                    candidate_answer=" ".join(e["quotation"] for e in evidence)
                                    or "No interval specified in this policy (proposal).",
                                    candidate_relevant_chunk_ids=sorted(
                                        {e["chunk"]["chunk_id"] for e in evidence}
                                    ),
                                    candidate_hard_negatives=[
                                        c.model_dump(mode="json")
                                        for c in chunks
                                        if task.hard_negative_anchor
                                        and task.hard_negative_anchor.casefold()
                                        in c.text.casefold()
                                        and all(
                                            e["chunk"]["chunk_id"] != c.chunk_id for e in evidence
                                        )
                                    ],
                                    evidence=evidence,
                                )
                            )
                        write_json(review_dir / f"{policy.key}-proposals.json", proposals)
                    print(f"{policy.key}: {len(chunks)} review chunks")
        else:
            retrieval, requirements = read_cases(review_dir, keys, args.split)
            review_dir.joinpath("exports").mkdir(exist_ok=True)
            exports = {}
            for policy in selected:
                index = DenseIndex.load(review_dir / f"{policy.key}.npz")
                if index.model != REVIEW_MODEL:
                    raise ValueError("Review index uses a different embedding model or revision")
                check_inventory(policy.key, index.chunks)
                rows = validate_document_reviews(
                    policy,
                    index.chunks,
                    retrieval,
                    requirements,
                )
                reviews = [r for r in retrieval if r.document_key == policy.key and r.judgment]
                for query, task in zip(rows, reviews, strict=True):
                    query["annotation_provenance"] = task.provenance
                exports[policy.key] = rows
            for key, rows in exports.items():
                out = review_dir / "exports" / f"{key}-queries.json"
                write_json(out, rows)
                print(f"{key}: {len(rows)} reviewed retrieval cases exported")
            reviewed = sum(
                row.judgment is not None for row in requirements if row.document_key in exports
            )
            print(f"{reviewed} requirement-policy reviews validated in {args.split}")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
