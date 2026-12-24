"""Score findings on one frozen document split using attributed human judgments."""

from collections.abc import Sequence
from typing import get_args

from regintel.assessment import ABSTAIN, Finding
from regintel.retrieval.annotations import Alignment, PolicySnapshot, RequirementCase, Split


def evaluate_assessments(
    documents: Sequence[PolicySnapshot],
    cases: Sequence[RequirementCase],
    findings: Sequence[Finding],
    split: Split,
) -> dict:
    known_keys = {p.key for p in documents}
    policies = {p.key: p for p in documents if p.split == split}
    expected = {}
    labels = get_args(Alignment)
    matrix = {label: dict.fromkeys(labels, 0) for label in labels}
    for case in cases:
        if case.document_key not in known_keys:
            raise ValueError(f"Unknown document for {case.case_id}")
        if case.document_key not in policies:
            continue
        policy = policies[case.document_key]
        key = (policy.document_id, policy.version_id, case.framework_version, case.outcome_id)
        if key in expected:
            raise ValueError(f"Duplicate requirement-policy case: {case.case_id}")
        expected[key] = case.judgment
    seen = set()
    for finding in findings:
        key = (
            finding.document_id,
            finding.version_id,
            finding.requirement.framework_version,
            finding.requirement.outcome_id,
        )
        if key not in expected or key in seen:
            raise ValueError("Duplicate or out-of-split finding")
        seen.add(key)
        review = expected[key]
        if review is not None:
            matrix[review.label][finding.classification] += 1
    if any(key not in seen for key, review in expected.items() if review is not None):
        raise ValueError("Missing finding for a reviewed requirement-policy pair")
    total = sum(sum(row.values()) for row in matrix.values())
    assessed = total - sum(row[ABSTAIN] for row in matrix.values())
    correct = sum(matrix[label][label] for label in labels if label != ABSTAIN)
    per_class = {}
    f1s = []
    for label in labels:
        if label == ABSTAIN:
            continue
        predicted = sum(row[label] for row in matrix.values())
        actual = sum(matrix[label].values())
        tp = matrix[label][label]
        f1 = 2 * tp / (actual + predicted) if actual + predicted else None
        if f1 is not None:
            f1s.append(f1)
        per_class[label] = dict(
            precision=tp / predicted if predicted else None,
            recall=tp / actual if actual else None,
            f1=f1,
        )
    return dict(
        split=split,
        reviewed=total,
        unlabelled=len(expected) - total,
        confusion_matrix=matrix,
        per_class=per_class,
        macro_f1=sum(f1s) / len(f1s) if f1s else None,
        accuracy=(correct + matrix[ABSTAIN][ABSTAIN]) / total if total else None,
        coverage=assessed / total if total else None,
        selective_accuracy=correct / assessed if assessed else None,
        false_assessment_rate=(assessed - correct) / total if total else None,
    )
