"""Contracts and validation for human-authored evaluation judgments."""

from datetime import date
from typing import Literal

from pydantic import Field, model_validator

from regintel.ingestion.chunking import stable_id
from regintel.ingestion.models import Chunk, Contract, SourceMetadata

Alignment = Literal["SATISFIED", "PARTIALLY_SATISFIED", "NOT_ADDRESSED", "INSUFFICIENT_EVIDENCE"]
Split = Literal["development", "validation", "test"]
OUTCOME_PAGES = {f"PR.AA-0{i}": 24 if i < 5 else 25 for i in range(1, 6)}


class Snapshot(Contract):
    snapshot: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]+\.(pdf|html)$")
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    bytes: int = Field(gt=0)
    source: SourceMetadata


class PolicySnapshot(Snapshot):
    key: str = Field(pattern=r"^[a-z0-9-]+$")
    split: Split
    document_id: str
    version_id: str


class Corpus(Contract):
    id: str
    frozen_on: date
    reference: Snapshot
    documents: tuple[PolicySnapshot, ...]

    @model_validator(mode="after")
    def check_split(self) -> "Corpus":
        if len(self.documents) < 5 or {p.split for p in self.documents} != {
            "development",
            "validation",
            "test",
        }:
            raise ValueError("Corpus requires at least five policies and all three splits")
        for attribute in ("key", "document_id", "sha256", "snapshot"):
            if len({getattr(p, attribute) for p in self.documents}) != len(self.documents):
                raise ValueError(f"Policy {attribute} appears more than once")
        for policy in self.documents:
            document_id = stable_id("doc", str(policy.source.source_url))
            if (
                policy.source.kind != "organizational_policy"
                or document_id != policy.document_id
                or stable_id("ver", document_id, policy.sha256) != policy.version_id
            ):
                raise ValueError(f"Invalid frozen identity for {policy.key}")
        if self.reference.source.kind != "framework":
            raise ValueError("The shared reference must be a framework source")
        return self


class Review(Contract):
    reviewed_by: str
    reviewed_on: date
    rationale: str

    @model_validator(mode="after")
    def check_attribution(self) -> "Review":
        if not self.reviewed_by.strip() or not self.rationale.strip():
            raise ValueError("A human reviewer and rationale are required")
        return self


class RetrievalReview(Review):
    relevant_chunk_ids: tuple[str, ...]

    @model_validator(mode="after")
    def check_unique_chunks(self) -> "RetrievalReview":
        if len(set(self.relevant_chunk_ids)) != len(self.relevant_chunk_ids):
            raise ValueError("Relevant chunk IDs must be unique")
        return self


class PolicyEvidence(Contract):
    chunk_id: str
    normalized_excerpt: str
    relation: Literal["SUPPORTS", "CONTRADICTS", "CONTEXT"] | None = None


class RequirementReview(Review):
    label: Alignment
    evidence: tuple[PolicyEvidence, ...]
    full_policy_review_version_id: str | None = Field(default=None, pattern=r"\S")

    @model_validator(mode="after")
    def check_support(self) -> "RequirementReview":
        if self.label == "NOT_ADDRESSED":
            if not self.full_policy_review_version_id:
                raise ValueError("Absence requires full policy review of the exact version")
            if any(item.relation == "SUPPORTS" for item in self.evidence):
                raise ValueError("Supporting evidence conflicts with confirmed absence")
        if self.label in {"SATISFIED", "PARTIALLY_SATISFIED"} and not any(
            item.relation in {None, "SUPPORTS"} for item in self.evidence
        ):
            raise ValueError("Positive alignment judgments require policy evidence")
        return self


class RetrievalCase(Contract):
    case_id: str
    document_key: str
    query: str = Field(pattern=r"\S")
    judgment: RetrievalReview | None


class ReviewTask(RetrievalCase):
    original_question: str
    category: str
    answer_scope: str = Field(pattern=r"\S")
    audit_reason: str
    answerability: Literal["answerable", "absent_from_document"]
    revision: Literal["iam-policy-eval-v2"]
    status: Literal["pending", "accepted", "revised", "rejected", "uncertain", "defective"]
    provenance: Literal[
        "AI-authored question; unverified", "AI-assisted human review", "independent human judgment"
    ]
    proposal_anchors: tuple[str, ...]
    hard_negative_anchor: str = ""
    reviewer_note: str = ""

    @model_validator(mode="after")
    def check_decision(self) -> "ReviewTask":
        if (self.status in {"accepted", "revised"}) != (self.judgment is not None):
            raise ValueError("Only accepted or revised decisions may contain a judgment")
        if self.judgment and bool(self.judgment.relevant_chunk_ids) != (
            self.answerability == "answerable"
        ):
            raise ValueError("Judgment conflicts with proposed answerability; flag the question")
        if self.judgment and self.provenance == "AI-authored question; unverified":
            raise ValueError("Record how the judgment was prepared")
        return self


class RequirementCase(Contract):
    case_id: str
    document_key: str
    framework_version: Literal["2.0"]
    outcome_id: str
    framework_page: int
    judgment: RequirementReview | None

    @model_validator(mode="after")
    def check_outcome(self) -> "RequirementCase":
        if OUTCOME_PAGES.get(self.outcome_id) != self.framework_page:
            raise ValueError("Invalid IAM outcome or PDF page")
        return self


def validate_document_reviews(
    policy: PolicySnapshot,
    chunks: tuple[Chunk, ...],
    retrieval: list[RetrievalCase],
    requirements: list[RequirementCase],
) -> list[dict]:
    """Validate reviews against this document only and export reviewed retrieval rows."""
    if not chunks or any(
        c.document_id != policy.document_id or c.version_id != policy.version_id for c in chunks
    ):
        raise ValueError(f"Index does not match frozen document {policy.key}")
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    queries = []
    for row in retrieval:
        if row.document_key != policy.key or row.judgment is None:
            continue
        if set(row.judgment.relevant_chunk_ids) - by_id.keys():
            raise ValueError(f"{row.case_id} cites chunks outside the document")
        queries.append(
            {
                "query": row.query,
                "relevant_chunk_ids": row.judgment.relevant_chunk_ids,
                "reviewed_by": row.judgment.reviewed_by,
            }
        )
    for row in requirements:
        if row.document_key != policy.key or row.judgment is None:
            continue
        reviewed_version = row.judgment.full_policy_review_version_id
        if reviewed_version is not None and reviewed_version != policy.version_id:
            raise ValueError(f"{row.case_id} confirms review of a different policy version")
        for evidence in row.judgment.evidence:
            chunk = by_id.get(evidence.chunk_id)
            excerpt = evidence.normalized_excerpt
            if chunk is None or not excerpt.strip() or excerpt not in chunk.text:
                raise ValueError(f"{row.case_id} has an invalid policy evidence excerpt")
    return queries
