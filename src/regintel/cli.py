"""Local document ingestion, search and evaluation."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from pydantic import TypeAdapter

from regintel.assessment import (
    AbsenceReview,
    Finding,
    Requirement,
    assess_policy,
    confirm_absence,
    review_full_policy,
    structured_assessor,
    verified_answer,
)
from regintel.assessment_evaluation import evaluate_assessments
from regintel.change_impact import (
    check_policy_chunks,
    framework_report,
    markdown_report,
    policy_impact,
)
from regintel.collection import collect
from regintel.ingestion.errors import IngestionError
from regintel.ingestion.models import ProcessingConfig, SourceMetadata
from regintel.ingestion.pipeline import ingest
from regintel.llm import provider, selection
from regintel.retrieval import METHODS, SparseIndex
from regintel.retrieval.annotations import Corpus, RequirementCase
from regintel.retrieval.dense import METRICS, DenseIndex
from regintel.retrieval.embeddings import DEFAULT_MODEL, MODELS, SentenceTransformerEmbedder
from regintel.retrieval.evaluation import QueryCase, evaluate, evaluate_modes
from regintel.retrieval.grounded import generate_grounded
from regintel.retrieval.hybrid import (
    DEFAULT_CANDIDATES,
    HYBRID_MODES,
    CrossEncoderReranker,
    HybridRetriever,
    MetadataFilter,
)
from regintel.retrieval.model_chunks import model_chunks
from regintel.storage import (
    IngestionStore,
    list_document_runs,
    load_retrieval_chunks,
    load_retrieval_documents,
)

DEFAULT_DATABASE = Path("data/processed/regintel.db")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="regintel", description="RegIntel ingestion and retrieval"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser(
        "collect", help="Download reviewed NIST and public policy sources"
    )
    download.add_argument("--output", type=Path, default=Path("data/raw"))
    ingestion = commands.add_parser("ingest", help="Ingest a local PDF, HTML or text file")
    ingestion.add_argument("path", type=Path)
    ingestion.add_argument("--metadata", type=Path, required=True, help="SourceMetadata JSON")
    ingestion.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    ingestion.add_argument("--strategy", choices=("fixed", "structure"), default="structure")
    ingestion.add_argument("--chunk-size", type=int, default=256)
    ingestion.add_argument("--overlap", type=int, default=32)
    search = commands.add_parser("search", help="Search stored ingestion runs")
    search.add_argument("query")
    search.add_argument("--method", choices=METHODS, default="bm25")
    evaluation = commands.add_parser("evaluate", help="Measure sparse retrieval on a query file")
    evaluation.add_argument("queries", type=Path)
    evaluation.add_argument("--repetitions", type=int, default=10)
    dense_build = commands.add_parser("dense-build", help="Embed and save selected ingestion runs")
    dense_build.add_argument("index", type=Path)
    dense_build.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    dense_search = commands.add_parser("dense-search", help="Search a stored dense index")
    dense_search.add_argument("index", type=Path)
    dense_search.add_argument("query")
    dense_search.add_argument("--metric", choices=METRICS, default="cosine")
    hybrid_search = commands.add_parser("hybrid-search", help="Search an aligned dense snapshot")
    hybrid_search.add_argument("query")
    hybrid_search.add_argument("--mode", choices=HYBRID_MODES, default="hybrid")
    hybrid_eval = commands.add_parser("hybrid-evaluate", help="Evaluate retrieval configurations")
    hybrid_eval.add_argument("queries", type=Path)
    hybrid_eval.add_argument("--mode", choices=HYBRID_MODES, action="append")
    hybrid_eval.add_argument("--repetitions", type=int, default=10)
    ask = commands.add_parser(
        "ask", help="Send the question and selected evidence to the selected provider"
    )
    ask.add_argument("query")
    ask.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    ask.add_argument("--mode", choices=HYBRID_MODES, default="hybrid")
    ask.add_argument("--llm-model")
    assess = commands.add_parser(
        "assess", help="Assess one stored policy using the selected provider"
    )
    assess.add_argument("requirement", type=Path, help="Requirement JSON")
    assess.add_argument("--run", nargs=2, required=True, metavar=("VERSION_ID", "PROCESSING_ID"))
    assess.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    assess.add_argument("--mode", choices=HYBRID_MODES, default="hybrid")
    assess.add_argument("--llm-model")
    assess.add_argument(
        "--full-policy", action="store_true", help="Review the complete stored policy"
    )
    confirm = commands.add_parser(
        "confirm-absence", help="Validate an analyst's absence attestation"
    )
    confirm.add_argument("review", type=Path)
    confirm.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    confirm.add_argument("--run", nargs=2, required=True, metavar=("VERSION_ID", "PROCESSING_ID"))
    impact = commands.add_parser("change-impact", help="Compare NIST CSF IAM outcomes")
    impact.add_argument("--sources", type=Path, default=Path("data/raw"))
    impact.add_argument("--format", choices=("json", "markdown"), default="json")
    impact.add_argument("--output", type=Path)
    impact.add_argument("--run", nargs=2, metavar=("VERSION_ID", "PROCESSING_ID"))
    impact.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    impact.add_argument("--index", type=Path, help="Aligned index for the selected policy version")
    impact.add_argument("--limit", type=int, default=3)
    impact.add_argument("--offline", action="store_true", help="Use the cached embedding model")
    impact.add_argument("--history", type=Path, help="Optional JSON array of historical findings")
    impact.add_argument("--reassess-model", help="Opt in to automated full-policy reassessment")
    scoring = commands.add_parser("assess-evaluate", help="Score one human-reviewed split")
    scoring.add_argument("cases", type=Path, help="Requirement-policy review file")
    scoring.add_argument("findings", type=Path, help="JSON array of findings for this split")
    scoring.add_argument("--split", choices=("development", "validation", "test"), required=True)
    scoring.add_argument("--corpus", type=Path, default=Path("evaluation/iam/corpus.json"))
    for command in (hybrid_search, hybrid_eval, ask, assess):
        if command == assess:
            command.add_argument("index", type=Path, nargs="?")
        else:
            command.add_argument("index", type=Path)
        command.add_argument("--offline", action="store_true", help="Use cached retrieval models")
        command.add_argument("--candidates", type=int, default=DEFAULT_CANDIDATES)
    for command in (hybrid_search, hybrid_eval, ask):
        command.add_argument("--document-id")
        command.add_argument("--version-id")
        command.add_argument("--source-url")
        command.add_argument(
            "--kind",
            choices=("framework", "organizational_policy", "reference", "synthetic_fixture"),
        )
    for command in (dense_build, dense_search):
        command.add_argument("--offline", action="store_true", help="Use only cached model files")
    for command in (search, evaluation, dense_build):
        command.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
        command.add_argument(
            "--run",
            nargs=2,
            action="append",
            required=True,
            metavar=("VERSION_ID", "PROCESSING_ID"),
        )
    for command in (search, evaluation, dense_search, hybrid_search, hybrid_eval, ask, assess):
        command.add_argument("--limit", type=int, default=10)
    args = parser.parse_args(argv)
    try:
        if args.command in ("ask", "assess"):
            backend, args.llm_model = selection(model=args.llm_model)
        if args.command == "change-impact":
            if bool(args.run) != bool(args.index) or (
                not args.run and (args.history or args.reassess_model)
            ):
                raise ValueError("Policy impact requires both --run and --index")
            report = framework_report(args.sources)
            if args.run:
                (doc,) = load_retrieval_documents(args.database, [args.run])
                index = DenseIndex.load(args.index)
                if index.model not in MODELS.values():
                    raise ValueError("Dense index uses an unsupported model or revision")
                encoder = SentenceTransformerEmbedder(index.model, offline=args.offline)
                retriever = HybridRetriever(
                    index,
                    encoder,
                    filters=MetadataFilter(document_id=doc.document_id, version_id=doc.version_id),
                )
                if not retriever.chunk_ids:
                    raise ValueError("Index does not contain the selected policy version")
                check_policy_chunks(doc, retriever.chunks)
                prior = (
                    TypeAdapter(list[Finding]).validate_json(args.history.read_bytes())
                    if args.history
                    else []
                )
                report = policy_impact(
                    report,
                    doc,
                    lambda query: retriever.search(query, limit=args.limit),
                    prior,
                    (lambda req: review_full_policy(req, doc, args.reassess_model))
                    if args.reassess_model
                    else None,
                )
            output = (
                markdown_report(report)
                if args.format == "markdown"
                else json.dumps(
                    report,
                    indent=2,
                    ensure_ascii=False,
                )
            )
            if args.output:
                args.output.write_text(output + "\n", encoding="utf-8")
            else:
                print(output)
            return 0
        if args.command == "confirm-absence":
            (doc,) = load_retrieval_documents(args.database, [args.run])
            review = AbsenceReview.model_validate_json(args.review.read_bytes())
            print(confirm_absence(doc, review).model_dump_json(indent=2))
            return 0
        if args.command == "assess" and args.full_policy:
            if args.index is not None:
                raise ValueError("Full-policy review uses the stored run without a retrieval index")
            (doc,) = load_retrieval_documents(args.database, [args.run])
            requirement = Requirement.model_validate_json(args.requirement.read_bytes())
            print(review_full_policy(requirement, doc, args.llm_model).model_dump_json(indent=2))
            return 0
        if args.command == "assess" and args.index is None:
            raise ValueError("Retrieval-based assessment requires an index")
        if args.command == "collect":
            results = collect(args.output)
            print(json.dumps(results, indent=2))
            return 1 if any(item["status"] == "blocked" for item in results) else 0
        if args.command == "dense-build":
            documents = load_retrieval_documents(args.database, args.run)
            encoder = SentenceTransformerEmbedder(MODELS[args.model], offline=args.offline)
            chunks = model_chunks(documents, encoder)
            dense = DenseIndex.build(chunks, encoder)
            dense.save(args.index)
            print(
                json.dumps(
                    {
                        "chunks": len(chunks),
                        "dimension": dense.model.dimension,
                        "model": dense.model.repository,
                        "revision": dense.model.revision,
                    }
                )
            )
            return 0
        if args.command == "dense-search":
            dense = DenseIndex.load(args.index)
            if dense.model not in MODELS.values():
                raise ValueError("Dense index uses an unsupported model or revision")
            encoder = SentenceTransformerEmbedder(dense.model, offline=args.offline)
            hits = dense.search_text(args.query, encoder, args.metric, limit=args.limit)
            print(
                json.dumps(
                    [
                        {"score": hit.score, "chunk": hit.chunk.model_dump(mode="json")}
                        for hit in hits
                    ],
                    indent=2,
                )
            )
            return 0
        if args.command == "assess-evaluate":
            output = evaluate_assessments(
                Corpus.model_validate_json(args.corpus.read_bytes()).documents,
                TypeAdapter(list[RequirementCase]).validate_json(args.cases.read_bytes()),
                TypeAdapter(list[Finding]).validate_json(args.findings.read_bytes()),
                args.split,
            )
            print(json.dumps(output, indent=2))
            return 0
        if args.command in ("hybrid-search", "hybrid-evaluate", "ask", "assess"):
            dense = DenseIndex.load(args.index)
            if dense.model not in MODELS.values():
                raise ValueError("Dense index uses an unsupported model or revision")
            if any(not chunk.processing_id.startswith("embed_") for chunk in dense.chunks):
                raise ValueError(
                    "Rebuild the snapshot with dense-build for tokenizer-aligned chunks"
                )
            modes = (
                (args.mode or HYBRID_MODES[:-1])
                if args.command == "hybrid-evaluate"
                else (args.mode,)
            )
            encoder = (
                SentenceTransformerEmbedder(dense.model, offline=args.offline)
                if any(mode not in ("bm25", "tfidf") for mode in modes)
                else None
            )
            reranker = CrossEncoderReranker(offline=args.offline) if "reranked" in modes else None
            if args.command == "assess":
                (doc,) = load_retrieval_documents(args.database, [args.run])
                filters = MetadataFilter(document_id=doc.document_id, version_id=doc.version_id)
            else:
                filters = MetadataFilter(
                    args.document_id, args.version_id, args.source_url, args.kind
                )
            retriever = HybridRetriever(
                dense,
                encoder,
                reranker,
                filters=filters,
            )
            if args.command == "assess":
                requirement = Requirement.model_validate_json(args.requirement.read_bytes())
                output = assess_policy(
                    requirement,
                    doc,
                    lambda query: retriever.search(
                        query, args.mode, limit=args.limit, candidates=args.candidates
                    ),
                    provider(backend, args.llm_model)
                    if backend in {"ollama", "groq"}
                    else lambda req, evidence: structured_assessor(
                        provider(backend, args.llm_model), req, evidence
                    ),
                ).model_dump(mode="json")
            elif args.command == "hybrid-evaluate":
                cases = TypeAdapter(list[QueryCase]).validate_json(args.queries.read_bytes())
                output = evaluate_modes(
                    retriever.chunk_ids,
                    cases,
                    {
                        mode: lambda query, limit, mode=mode: retriever.search(
                            query,
                            mode,
                            limit=limit,
                            candidates=args.candidates,
                        )
                        for mode in modes
                    },
                    k=args.limit,
                    repetitions=args.repetitions,
                )
            else:
                hits = retriever.search(
                    args.query, args.mode, limit=args.limit, candidates=args.candidates
                )
                if args.command == "ask":
                    answer = generate_grounded(args.query, hits, provider(backend, args.llm_model))
                    if backend in {"ollama", "groq"} and answer.claims:
                        needed = {item.version_id for item in answer.citations}
                        documents = {
                            r.version_id: load_retrieval_documents(args.database, [r.ids])[0]
                            for r in list_document_runs(args.database)
                            if r.version_id in needed
                        }
                        answer = verified_answer(answer, documents)
                    output = answer.model_dump(mode="json")
                else:
                    output = [
                        {"score": hit.score, "chunk": hit.chunk.model_dump(mode="json")}
                        for hit in hits
                    ]
            print(json.dumps(output, indent=2))
            return 0
        if args.command in ("search", "evaluate"):
            index = SparseIndex(load_retrieval_chunks(args.database, args.run))
            if args.command == "search":
                hits = index.search(args.query, args.method, limit=args.limit)
                output = [
                    {"score": hit.score, "chunk": hit.chunk.model_dump(mode="json")} for hit in hits
                ]
            else:
                cases = TypeAdapter(list[QueryCase]).validate_json(args.queries.read_bytes())
                output = evaluate(index, cases, k=args.limit, repetitions=args.repetitions)
            print(json.dumps(output, indent=2))
            return 0
        source = SourceMetadata.model_validate_json(args.metadata.read_text(encoding="utf-8"))
        config = ProcessingConfig(
            strategy=args.strategy, chunk_size=args.chunk_size, overlap=args.overlap
        )
        with IngestionStore(args.database) as store:
            result = ingest(args.path, source, store, config)
        print(result.model_dump_json(indent=2))
        return 0
    except (IngestionError, ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
