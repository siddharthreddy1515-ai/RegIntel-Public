"""Paired, public-development-only inference checks. No annotation files are read."""

import argparse
import hashlib
import json
import os
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import perf_counter

from prepare_assessment_review import CALIBRATION, prepare_policy
from review_annotations import RAW, REVIEW_MODEL, TRACKED, WORK, check_file

from regintel import llm
from regintel.assessment import (
    ABSTAIN,
    PassageJudgment,
    assess_policy,
    review_full_policy,
    verified_answer,
    verify_quote,
)
from regintel.change_impact import extract_outcomes, pinned_source
from regintel.ingestion.chunking import stable_id
from regintel.ingestion.models import DocumentVersion, ProcessingLimits, SourceSpan
from regintel.ingestion.parsers import PARSER_SIGNATURE
from regintel.ingestion.pipeline import parse_isolated
from regintel.retrieval.annotations import PolicySnapshot
from regintel.retrieval.embeddings import SentenceTransformerEmbedder
from regintel.retrieval.grounded import (
    ContextOverflow,
    Evidence,
    ProviderError,
    build_context,
    generate_grounded,
    numbered,
)

PUBLIC_HASHES = {
    "cmu-information-security": "8570e88c3450e1a2257d48c28008f243f9f4cabbc0e25ac8fd95deabdafaca4d",
    "txstate-iam": "75717545b1c896d5a3bdc3153e39c9abee2b07ecc567f4319010919b57f1f018",
}
QUERIES = (
    "Who approves exceptions to the Information Security Policy?",
    "What password length in characters is required?",
    "What is the date of last review of the Information Security Policy?",
)


@dataclass
class Case:
    name: str
    doc: DocumentVersion
    query: str
    hits: list
    requirement: object = None
    full: bool = False

    def run(self, client):
        if self.full:
            return review_full_policy(self.requirement, self.doc, client.model, provider=client)
        if self.requirement:
            return assess_policy(self.requirement, self.doc, lambda _: self.hits, client)
        return verified_answer(
            generate_grounded(self.query, self.hits, client), {self.doc.version_id: self.doc}
        )

    def evidence(self):
        if self.full:
            context = tuple(
                Evidence(
                    source_id=f"S{s.index + 1}",
                    chunk_id=stable_id(
                        "segment", self.doc.version_id, self.doc.parser_signature, str(s.index)
                    ),
                    document_id=self.doc.document_id,
                    version_id=self.doc.version_id,
                    source=self.doc.source,
                    spans=(
                        SourceSpan(
                            segment_index=s.index,
                            start=0,
                            end=len(s.normalized_text),
                            page=s.page,
                            section=s.section,
                        ),
                    ),
                    normalized_excerpt=s.normalized_text,
                )
                for s in self.doc.segments
            )
        else:
            context = build_context(self.hits)
        return {item.source_id: item for item in numbered(context)}


class PairedClient(llm.SelectionProvider):
    """Record an exact prepared request, or execute it once and retain validated output."""

    def __init__(self, scope, transport=None, prepared=None):
        self.scope = scope
        self.transport = transport
        self.prepared = prepared
        self.model = transport.model if transport else "prepare"
        self.request = None
        self.raw = None
        self.error = None
        self.context_overflow = False
        self.response_at = None

    def new_scope(self):
        return self.scope

    def structured(self, instructions, data, schema):
        request = (instructions, llm.compact(data), llm.compact(llm.generation_schema(schema)))
        self.request = request
        if self.transport is None:
            raise ProviderError("Request prepared locally.")
        if request != self.prepared:
            raise ProviderError("Paired request differs from prepared evidence.")
        try:
            response = self.transport.structured(instructions, data, schema)
            self.response_at = perf_counter()
            self.raw = response.model_dump(mode="json")
        except (ProviderError, ValueError) as exc:
            self.error = str(exc)
            self.context_overflow = isinstance(exc, ContextOverflow)
            raise
        return schema.model_validate(self.raw)


def build_cases():
    manifest = json.loads((TRACKED / "corpus.json").read_bytes())
    if manifest["id"] != "iam-policy-eval-v2":
        raise ValueError("Unexpected corpus revision.")
    policies = {}
    encoder = SentenceTransformerEmbedder(REVIEW_MODEL, offline=True)
    pdf = pinned_source(Path("data/raw"), "2.0")
    outcomes = extract_outcomes(pdf, "2.0")
    for key, oid, prefix in reversed(CALIBRATION):
        row = next(
            p for p in manifest["documents"] if p["key"] == key and p["split"] == "development"
        )
        policy = PolicySnapshot.model_validate(row)
        if policy.sha256 != PUBLIC_HASHES[key]:
            raise ValueError("Unapproved public capture hash.")
        if stable_id("ver", policy.document_id, policy.sha256) != policy.version_id:
            raise ValueError("Unexpected document version.")
        path = check_file(policy, RAW)
        retriever, _ = prepare_policy(policy, prefix, encoder)
        segments = parse_isolated(path.read_bytes(), "text/html", ProcessingLimits())
        doc = DocumentVersion(
            document_id=policy.document_id,
            version_id=policy.version_id,
            content_sha256=policy.sha256,
            source=policy.source,
            media_type="text/html",
            segments=segments,
            original_text="\n\n".join(s.original_text for s in segments),
            parser_signature=PARSER_SIGNATURE,
        )
        requirement = outcomes[oid].requirement()
        policies[prefix] = (doc, retriever, requirement)
    doc, retriever, req = policies["C"]
    cases = [
        Case(f"CMU Q{i}", doc, q, retriever.search(q, "hybrid", limit=3))
        for i, q in enumerate(QUERIES, 1)
    ]
    for prefix in ("T", "C"):
        doc, retriever, req = policies[prefix]
        cases.append(
            Case(
                f"{prefix} {req.outcome_id}",
                doc,
                req.text,
                retriever.search(req.text, "hybrid", limit=10),
                req,
            )
        )
    for prefix in ("C", "T"):
        doc, _, req = policies[prefix]
        cases.append(Case(f"{prefix} {req.outcome_id} full", doc, req.text, [], req, True))
    return cases


def inspect_response(raw, inventory, doc, expected):
    if raw is None:
        return {}
    decisions = raw.get("obligations", [])
    ids = raw.get("evidence_ids", []) + [e for d in decisions for e in d["evidence_ids"]]
    resolved = []
    for key in ids:
        item = inventory.get(key)
        citation = (
            verify_quote(
                doc,
                item,
                PassageJudgment(
                    source_id=key, excerpt=item.normalized_excerpt, relation="IRRELEVANT"
                ),
            )
            if item
            else None
        )
        resolved.append(
            {
                "id": key,
                "valid_id": item is not None,
                "exact_quote": citation.excerpt if citation else None,
                "citation": citation.model_dump(mode="json") if citation else None,
            }
        )
    actual = [d["id"] for d in decisions]
    return {
        "references": resolved,
        "valid_ids": sum(r["valid_id"] for r in resolved),
        "exact_quotes": sum(r["exact_quote"] is not None for r in resolved),
        "expected_obligations": len(expected),
        "covered_obligations": sum(actual.count(k) == 1 for k in expected),
        "complete_obligations": sorted(actual) == sorted(expected),
        "semantic_review": "PENDING",
    }


def execute(case, prepared, scope, transport, inventory):
    client = PairedClient(scope, transport, prepared)
    transport.metrics = {}
    if isinstance(transport, llm.GroqProvider):
        instructions, data, spec = prepared
        transport._approved = instructions, data.replace("<", r"\u003c"), spec
    start = perf_counter()
    try:
        result = case.run(client).model_dump(mode="json")
    except (ProviderError, ValueError) as exc:
        result = {"error": str(exc)}
    finally:
        if isinstance(transport, llm.GroqProvider):
            transport._approved = None
    end = perf_counter()
    if client.response_at is not None:
        transport.metrics["result_validation_s"] = end - client.response_at
    payload = json.loads(prepared[1])
    row = {
        "status": "executed",
        "result": result,
        "raw": client.raw,
        "error": client.error,
        "metrics": transport.metrics,
        "latency_s": end - start,
    }
    row.update(inspect_response(client.raw, inventory, case.doc, payload.get("questions", {})))
    row["expected_obligations"] = len(payload.get("questions", {}))
    if client.error or "error" in result:
        row["validation"] = "technical failure"
    elif result.get("verification") == "REJECTED":
        row["validation"] = "technical validation failure"
    elif result.get("classification", result.get("status")) == ABSTAIN:
        row["validation"] = "abstention; semantic review pending"
    else:
        row["validation"] = "substantive response; semantic review pending"
    # Grounded ID checks occur inside SelectionProvider and can return an abstention.
    if row.get("references") and row["valid_ids"] != len(row["references"]):
        row["validation"] = "technical validation failure"
    if client.raw and client.raw.get("scope") != scope:
        row["validation"] = "technical validation failure"
    if client.raw and "evidence_ids" in client.raw:
        ids = client.raw["evidence_ids"]
        if len(ids) != len(set(ids)) or (ids and result.get("status") == ABSTAIN):
            row["validation"] = "technical validation failure"
    if (
        client.raw
        and "obligations" in client.raw
        and case.full
        and not result.get("automated_review")
    ):
        row["validation"] = "technical validation failure"
    if client.context_overflow:
        row["validation"] = "context budget refusal"
    if client.raw and "reviewed_segments" in client.raw:
        row["segment_coverage_valid"] = sorted(client.raw["reviewed_segments"]) == list(
            range(len(case.doc.segments))
        )
    return row


def summarize(rows):
    completed = [r for r in rows if r["status"] == "executed"]
    schema = [r for r in completed if r["raw"] is not None]
    refs = sum(len(r.get("references", [])) for r in schema)
    times = [r["latency_s"] for r in completed]

    def timing(key, local_ns=None):
        values = []
        for row in completed:
            metrics = row["metrics"]
            if key in metrics:
                values.append(metrics[key])
            elif local_ns and local_ns in metrics:
                values.append(metrics[local_ns] / 1e9)
        return median(values) if values else None

    return {
        "scheduled_runs": len(rows),
        "executed": len(completed),
        "substantive_responses_pending_review": sum(
            r["validation"].startswith("substantive") for r in completed
        ),
        "not_executed": sum(r["status"].startswith("not executed") for r in rows),
        "schema_valid": len(schema),
        "references": refs,
        "valid_ids": sum(r.get("valid_ids", 0) for r in schema),
        "invalid_ids": sum(len(r.get("references", [])) - r.get("valid_ids", 0) for r in schema),
        "api_attempts": sum(r["metrics"].get("attempts", 0) for r in completed),
        "api_failures": sum(bool(r.get("error")) for r in completed),
        "complete_obligation_sets": sum(
            bool(r.get("expected_obligations") and r.get("complete_obligations")) for r in schema
        ),
        "unsupported_semantic_conclusions": "PENDING human review",
        "contradictory_reasoning": "PENDING human review",
        "exact_quotes": sum(r.get("exact_quotes", 0) for r in schema),
        "expected_obligations": sum(r.get("expected_obligations", 0) for r in completed),
        "covered_obligations": sum(r.get("covered_obligations", 0) for r in schema),
        "application_abstentions": sum(
            r.get("result", {}).get("classification", r.get("result", {}).get("status")) == ABSTAIN
            for r in completed
        ),
        "validated_abstentions": sum(r["validation"].startswith("abstention") for r in completed),
        "context_refusals": sum(
            r["status"] == "context refusal" or r.get("validation") == "context budget refusal"
            for r in rows
        ),
        "technical_failures": sum(
            r.get("validation", "").startswith("technical") for r in completed
        ),
        "input_tokens": sum(r["metrics"].get("prompt_eval_count", 0) for r in completed),
        "output_tokens": sum(r["metrics"].get("eval_count", 0) for r in completed),
        "retries": sum(r["metrics"].get("retries", 0) for r in completed),
        "median_rate_limit_wait_s": timing("rate_limit_wait_s"),
        "median_request_s": timing("request_s"),
        "median_load_s": timing("load_s", "load_duration"),
        "median_queue_s": timing("queue_time"),
        "median_prompt_s": timing("prompt_time", "prompt_eval_duration"),
        "median_generation_s": timing("completion_time", "eval_duration"),
        "median_provider_total_s": timing("total_time", "total_duration"),
        "median_schema_validation_s": timing("schema_validation_s"),
        "median_result_validation_s": timing("result_validation_s"),
        "median_end_to_end_s": median(times) if times else None,
        "first_end_to_end_s": times[0] if times else None,
        "subsequent_median_end_to_end_s": median(times[1:]) if len(times) > 1 else None,
        "usable_substantive_responses": "PENDING human review",
    }


def render(records, mapping, blind=False):
    lines = [
        "# "
        + ("Blinded development review" if blind else "Local vs hosted development comparison"),
        "",
        "Semantic judgments remain pending. Review exact source context and every obligation.",
        "Classify each result as correct abstention, unnecessary abstention, technical failure, "
        "context refusal, unsupported classification or successful evidence-backed response.",
        "",
    ]
    for record in records:
        lines += [
            f"## {record['case']} / repetition {record['repeat']}",
            "",
            record["query"],
            "",
            f"Policy version: {record['version_id']}",
            f"Publisher source: {record['source']['source_url']}",
            "",
        ]
        if record["request"]:
            data = record["request"]["data"]
            for key, question in data.get("questions", {}).items():
                lines.append(f"- {key} — {question}")
        lines += ["", "### Candidate evidence", ""]
        for key, item in record["inventory"].items():
            span = item["spans"][0]
            lines += [
                f"- {key} · {span['section']} · offsets {span['start']}–{span['end']} · "
                f"{item['normalized_excerpt']}"
            ]
        for code, name in mapping.items():
            row = record["results"][name]
            lines += ["", f"### {code if blind else name}", ""]
            if row["status"] != "executed":
                lines.append(
                    row["status"]
                    if not blind
                    else (
                        "No response available"
                        if row["status"] != "context refusal"
                        else row["status"]
                    )
                )
                if not blind:
                    lines.append(row.get("reason", ""))
            else:
                result = row["result"]
                lines += [
                    str(result.get("classification", result.get("status", "ERROR"))),
                    row["validation"],
                    (
                        "Technical error recorded"
                        if blind and row.get("error")
                        else row.get("error") or ""
                    ),
                    "" if blind else result.get("rationale", result.get("error", "")),
                ]
                # Raw structured decisions contain reasons and selected IDs; no model name.
                lines += [
                    "",
                    "Structured response",
                    "~~~json",
                    json.dumps(row["raw"], ensure_ascii=False, indent=2),
                    "~~~",
                ]
                for ref in row.get("references", []):
                    lines.append(f"- {ref['id']} — {ref['exact_quote'] or 'unresolved'}")
                if not blind:
                    lines += [
                        "",
                        f"End to end including pacing and retries {row['latency_s']:.3f} s",
                        json.dumps(row["metrics"], ensure_ascii=False),
                    ]
            if blind:
                lines += [
                    "",
                    "Human judgment: ",
                    "",
                    "Supporting / irrelevant / contradictory IDs: ",
                    "",
                    "Rationale: ",
                    "",
                ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument(
        "--hosted", action="store_true", help="Authorize public benchmark transmission"
    )
    parser.add_argument("--confirm-free-tier", action="store_true")
    args = parser.parse_args()
    if args.hosted and (not args.confirm_free_tier or not os.getenv("GROQ_API_KEY", "").strip()):
        parser.error("Hosted run requires free-tier confirmation and GROQ_API_KEY in this session.")
    local = llm.OllamaProvider(llm.DEFAULT_MODEL)
    if local.context != 4096:
        parser.error("Set OLLAMA_NUM_CTX=4096 for the shared primary budget.")
    counter = llm.token_counter(local.host, local.port, local.model, local.check(), local.timeout)
    hosted = llm.GroqProvider(llm.GROQ_MODEL) if args.hosted else None
    if hosted and llm.selection("groq")[1] != llm.GROQ_MODEL:
        parser.error("Unexpected GROQ_MODEL.")
    cases = build_cases()
    records = []
    mapping = dict(
        zip(
            ("Model A", "Model B"),
            secrets.SystemRandom().sample(["Ollama", "Groq"], 2),
            strict=True,
        )
    )
    output = (
        WORK / "development" / "model-comparison" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S-%fZ")
    )
    output.mkdir(parents=True)
    print(f"Results directory: {output.resolve()}", flush=True)
    for repeat in range(1, args.repetitions + 1):
        for case in cases:
            scope = secrets.token_hex(4)
            capture = PairedClient(scope)
            try:
                preparation = case.run(capture)
            except ProviderError:
                if capture.request is None:
                    raise
                preparation = None
            prepared = capture.request
            inventory = case.evidence() if prepared else {}
            if prepared and any(
                item.document_id != case.doc.document_id
                or item.version_id != case.doc.version_id
                or item.source != case.doc.source
                for item in inventory.values()
            ):
                raise ValueError("Out-of-scope candidate evidence.")
            row = {
                "case": case.name,
                "repeat": repeat,
                "query": case.query,
                "version_id": case.doc.version_id,
                "source": case.doc.source.model_dump(mode="json"),
                "source_sha256": case.doc.content_sha256,
                "requirement": case.requirement.model_dump(mode="json")
                if case.requirement
                else None,
                "request": None,
                "inventory": {k: v.model_dump(mode="json") for k, v in inventory.items()},
                "results": {},
            }
            if prepared:
                instructions, data, spec = prepared
                supplied = json.loads(data)
                supplied_lines = supplied.get("evidence") or {
                    key: line
                    for group in supplied.get("segments", {}).values()
                    for key, line in group.items()
                }
                if supplied_lines != {
                    key: item.normalized_excerpt for key, item in inventory.items()
                }:
                    raise ValueError("Prepared evidence differs from verified source inventory.")
                budget = (
                    counter(instructions)
                    + counter(data.replace("<", r"\u003c"))
                    + counter(spec)
                    + llm.CHAT_MARGIN
                    + llm.OUTPUT_RESERVE
                )
                row["request"] = {
                    "instructions": instructions,
                    "data": json.loads(data),
                    "schema": json.loads(spec),
                    "hash": hashlib.sha256(llm.compact(list(prepared)).encode()).hexdigest(),
                    "shared_qwen_budget": budget,
                }
            elif "budget" not in getattr(preparation, "rationale", ""):
                raise ValueError(f"No benchmark request prepared for {case.name}")
            for name, transport in (("Ollama", local), ("Groq", hosted)):
                if not prepared or budget > 4096:
                    result = {
                        "status": "context refusal",
                        "reason": getattr(preparation, "rationale", "Shared budget exceeded"),
                    }
                elif transport is None:
                    result = {
                        "status": "not executed: hosted credentials/authorization unavailable"
                    }
                else:
                    result = execute(case, prepared, scope, transport, inventory)
                row["results"][name] = result
                print(repeat, case.name, name, result["status"], flush=True)
            records.append(row)
            save_reports(output, records, mapping)
    print(output.resolve())


def save_reports(output, records, mapping):
    summary = {name: summarize([r["results"][name] for r in records]) for name in mapping.values()}
    for stats in summary.values():
        stats["distinct_cases"] = len({r["case"] for r in records})
    (output / "model-comparison.json").write_text(
        json.dumps(
            dict(
                models={"Ollama": llm.DEFAULT_MODEL, "Groq": llm.GROQ_MODEL},
                summary=summary,
                records=records,
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf8",
    )
    (output / "model-comparison.md").write_text(
        "# Summary\n\n~~~json\n"
        + json.dumps(summary, indent=2)
        + "\n~~~\n\n"
        + render(records, mapping),
        encoding="utf8",
    )
    (output / "model-comparison-blind-review.md").write_text(
        render(records, mapping, True), encoding="utf8"
    )
    (output / "provider-mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
