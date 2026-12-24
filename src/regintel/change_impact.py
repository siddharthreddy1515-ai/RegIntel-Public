"""NIST CSF IAM transition comparison and policy review leads."""

import hashlib
import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from difflib import SequenceMatcher
from io import BytesIO
from pathlib import Path
from typing import Literal
from xml.etree import ElementTree
from zipfile import ZipFile

import pymupdf

from regintel.assessment import Finding, PassageJudgment, Requirement, verify_quote
from regintel.csf import official_text
from regintel.ingestion.models import Chunk, Contract, DocumentVersion
from regintel.retrieval import SearchHit
from regintel.retrieval.grounded import build_context

NIST_SOURCES = {
    "1.1": {
        "version": "1.1",
        "publication_date": "2018-04-16",
        "filename": "nist-csf-1.1.pdf",
        "url": "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.04162018.pdf",
        "record": "https://csrc.nist.gov/pubs/cswp/6/cybersecurity-framework-v11/final",
        "sha256": "0f3ca796610ab024cbc3484cbd6799e19b4d9159d3634972a2a76af83f15fb92",
    },
    "2.0": {
        "version": "2.0",
        "publication_date": "2024-02-26",
        "filename": "nist-csf-2.0.pdf",
        "url": "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf",
        "record": "https://csrc.nist.gov/pubs/cswp/29/the-nist-cybersecurity-framework-csf-20/final",
        "sha256": "3c31f46fee98cac0c4323453e5109291a213b4de7fef8c058af9bf67f717433c",
    },
    "transition": {
        "version": "1.1 to 2.0",
        "artifact_date": "2024-02-20",
        "filename": "nist-crosswalk.xlsx",
        "url": (
            "https://csrc.nist.gov/csrc/media/Projects/olir/documents/submissions/"
            "CSFv1.1_to_CSFv2.0_CROSSWALK_20240220.xlsx"
        ),
        "record": "https://www.nist.gov/cyberframework/faqs",
        "sha256": "3c0f2edc9206a828f6795241af2cf6e2bf390522ca97ff01dfc5156f5d9e52a4",
    },
}
VERIFIED_ON = "2026-12-17"
OLD_PAGES = {**{f"PR.AC-{i}": 36 if i < 4 else 37 for i in range(1, 8)}, "PR.PT-4": 44}
NEW_PAGES = {**{f"PR.AA-0{i}": 24 if i < 5 else 25 for i in range(1, 7)}, "PR.IR-01": 25}
OUTCOME = re.compile(r"[A-Z]{2}\.[A-Z]{2}-\d{1,2}")
FOCUS = {
    "PR.AA-01": "Check organizational management of identities and credentials for each entity.",
    "PR.AA-02": "Check how interaction context governs identity proofing and credential binding.",
    "PR.AA-03": "Check authentication coverage for users, services and hardware.",
    "PR.AA-04": "Check how identity assertions are protected, conveyed and verified.",
    "PR.AA-05": "Check policy definition, management, enforcement and review of access rights, "
    "including least privilege and separation of duties.",
    "PR.AA-06": "Check monitoring and enforcement of physical access commensurate with risk.",
    "PR.IR-01": "Check protection from unauthorized logical access and usage in relevant networks.",
}


class Outcome(Requirement):
    page: int
    last_page: int
    url: str

    def requirement(self) -> Requirement:
        return Requirement(
            framework_version=self.framework_version, outcome_id=self.outcome_id, text=self.text
        )


class TransitionRow(Contract):
    old_id: str
    new_id: str
    row: int
    comment: str = ""
    disposition: Literal["mapped", "new", "removed", "unresolved"]


def pinned_source(folder: Path, key: str) -> bytes:
    record = NIST_SOURCES[key]
    path = folder / record["filename"]
    if not path.is_file():
        raise ValueError(f"Missing {path}. Obtain the official source from {record['url']}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"Unexpected revision of {path}. Source: {record['url']}")
    return data


def extract_outcomes(pdf_bytes: bytes, version: str) -> dict[str, Outcome]:
    if version not in {"1.1", "2.0"}:
        raise ValueError("Expected CSF 1.1 or CSF 2.0")
    outcomes = {}
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        cover = " ".join(pdf[0].get_text().split())
        marker = "Version 1.1" if version == "1.1" else "Framework (CSF) 2.0"
        if marker not in cover:
            raise ValueError(f"PDF cover does not match CSF {version}")
        for oid, page in (OLD_PAGES if version == "1.1" else NEW_PAGES).items():
            if version == "2.0":
                wording, last_page = official_text(pdf, oid, page)
            else:
                # Appendix A landscape table, subcategory column only. The fixed
                # layout belongs to the hash-pinned English 1.1 publication.
                column = pdf[page - 1].get_text(clip=pymupdf.Rect(313, 100, 497, 560))
                starts = list(re.finditer(rf"(?m)^({OUTCOME.pattern}):\s*", column))
                match, end = next(
                    (
                        (m, starts[i + 1].start() if i + 1 < len(starts) else len(column))
                        for i, m in enumerate(starts)
                        if m[1] == oid
                    ),
                    (None, 0),
                )
                if match is None:
                    raise ValueError(f"Missing {oid} on CSF {version} PDF page {page}")
                raw = re.sub(r"-[ \t]*\n(?=[a-z])", "-", column[match.end() : end])
                wording, last_page = " ".join(raw.split()), page
            if not wording:
                raise ValueError(f"Empty framework outcome {oid}")
            outcomes[oid] = Outcome(
                framework_version=version,
                outcome_id=oid,
                text=wording,
                page=page,
                last_page=last_page,
                url=f"{NIST_SOURCES[version]['url']}#page={page}",
            )
    return outcomes


def crosswalk_rows(
    workbook: bytes, old: dict[str, Outcome], new: dict[str, Outcome]
) -> list[TransitionRow]:
    # Read the fixed NIST workbook's Relationships sheet without evaluating formulas.
    with ZipFile(BytesIO(workbook)) as zip_file:
        strings = [
            "".join(si.itertext())
            for si in ElementTree.fromstring(zip_file.read("xl/sharedStrings.xml"))
        ]
        sheet = ElementTree.fromstring(zip_file.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.findall(".//{*}row"):
        number = int(row.attrib["r"])
        cells = {
            c.attrib["r"].rstrip("0123456789"): strings[int(c.findtext("{*}v"))].strip()
            for c in row
            if c.get("t") == "s" and c.find("{*}v") is not None
        }
        current, previous = cells.get("A", ""), cells.get("C", "")
        if number == 1:
            if not cells.get("A", "").startswith("Focal Document") or not cells.get(
                "C", ""
            ).startswith("Reference Document"):
                raise ValueError("Unexpected NIST workbook columns")
            continue
        if not (re.fullmatch(r"PR\.AC-\d+", previous) or re.fullmatch(r"PR\.AA-\d+", current)):
            continue
        for oid, catalog, column in ((previous, old, "D"), (current, new, "B")):
            if oid and (
                oid not in catalog or " ".join(cells.get(column, "").split()) != catalog[oid].text
            ):
                raise ValueError(f"Crosswalk row {number} disagrees with pinned PDF for {oid}")
        comment = cells.get("E", "")
        disposition = "unresolved"
        if previous and current:
            disposition = "mapped"
        elif current and comment == "Conceptually new in 2.0":
            disposition = "new"
        elif previous and comment == "Removed in 2.0":
            disposition = "removed"
        rows.append(
            TransitionRow(
                old_id=previous,
                new_id=current,
                row=number,
                comment=comment,
                disposition=disposition,
            )
        )
    return rows


def wording_delta(old: str, new: str) -> list[dict]:
    before, after = old.split(), new.split()
    return [
        {"old": " ".join(before[i:j]), "new": " ".join(after[start:end])}
        for op, i, j, start, end in SequenceMatcher(
            None, before, after, autojunk=False
        ).get_opcodes()
        if op != "equal"
    ]


def compare(
    old: dict[str, Outcome], new: dict[str, Outcome], rows: Iterable[TransitionRow]
) -> list[dict]:
    if any(
        o.framework_version != version or o.outcome_id != oid
        for version, outcomes in (("1.1", old), ("2.0", new))
        for oid, o in outcomes.items()
    ):
        raise ValueError("Expected correctly keyed CSF 1.1 and CSF 2.0 outcomes")
    outgoing, incoming = defaultdict(list), defaultdict(list)
    seen = set()
    for row in rows:
        previous, current = row.old_id, row.new_id
        if (previous, current) in seen or not (previous or current):
            raise ValueError("Duplicate or empty crosswalk link")
        if (previous and previous not in old) or (current and current not in new):
            raise ValueError("Crosswalk references an unknown outcome")
        expected = {
            "mapped": bool(previous and current),
            "new": bool(current and not previous),
            "removed": bool(previous and not current),
            "unresolved": bool(previous) != bool(current),
        }
        if not expected[row.disposition]:
            raise ValueError("Crosswalk disposition disagrees with its endpoints")
        seen.add((previous, current))
        if previous:
            outgoing[previous].append(row)
        if current:
            incoming[current].append(row)

    changes = []
    for current, outcome in sorted(new.items()):
        refs = incoming[current]
        mapped = [r for r in refs if r.disposition == "mapped"]
        if mapped and len(mapped) != len(refs):
            raise ValueError("Mapped outcome also has an incompatible disposition")
        structure = []
        if not mapped:
            structure.append("new" if any(r.disposition == "new" for r in refs) else "unresolved")
        else:
            if len(mapped) > 1:
                structure.append("merge")
            if any(sum(r.disposition == "mapped" for r in outgoing[m.old_id]) > 1 for m in mapped):
                structure.append("split")
            if not structure:
                structure.append("same_identifier" if mapped[0].old_id == current else "relocated")
        predecessors = []
        for row in mapped:
            previous = old[row.old_id]
            if any(r.disposition != "mapped" for r in outgoing[row.old_id]):
                raise ValueError("Mapped outcome also has an incompatible disposition")
            delta = wording_delta(previous.text, outcome.text)
            predecessors.append(
                {
                    "outcome": previous.model_dump(),
                    "wording": "modified" if delta else "unchanged",
                    "differences": delta,
                    "mapped_destinations": sorted(r.new_id for r in outgoing[row.old_id]),
                    "crosswalk_row": row.row,
                }
            )
        changes.append(
            {
                "current": outcome.model_dump(),
                "previous": predecessors,
                "structure": structure,
                "reference_rows": [r.model_dump() for r in refs],
                "reassessment_focus": FOCUS.get(current, "Review the current outcome and scope."),
            }
        )
    for previous, outcome in sorted(old.items()):
        refs = outgoing[previous]
        if any(r.disposition == "mapped" for r in refs):
            continue
        changes.append(
            {
                "current": None,
                "previous": [{"outcome": outcome.model_dump()}],
                "structure": [
                    "removed" if any(r.disposition == "removed" for r in refs) else "unresolved"
                ],
                "reference_rows": [r.model_dump() for r in refs],
                "reassessment_focus": "Review the historical outcome and confirm its disposition.",
            }
        )
    return changes


def framework_report(folder: Path) -> dict:
    old = extract_outcomes(pinned_source(folder, "1.1"), "1.1")
    new = extract_outcomes(pinned_source(folder, "2.0"), "2.0")
    rows = crosswalk_rows(pinned_source(folder, "transition"), old, new)
    changes = compare(old, new, rows)
    return {
        "scope": "PR.AC and PR.AA subcategories plus their direct crosswalk neighbors",
        "sources": NIST_SOURCES,
        "source_bytes_verified_on": VERIFIED_ON,
        "mapping_origin": "NIST OLIR Relationships worksheet",
        "source_publisher": "National Institute of Standards and Technology",
        "coverage": {
            "old_outcomes": len(old),
            "new_outcomes": len(new),
            "mapped_links": sum(r.disposition == "mapped" for r in rows),
            "reference_rows": len(rows),
            "unresolved_entries": sum("unresolved" in c["structure"] for c in changes),
        },
        "changes": changes,
        "limitations": [
            "Split and merge describe link cardinality in this scope.",
            "Wording differences flag text changes for review. Semantic equivalence is unverified.",
            "Missing links remain unresolved unless the source records a disposition.",
            "Potential impact identifies review leads for documented policy alignment.",
        ],
    }


def check_policy_chunks(doc: DocumentVersion, chunks: Iterable[Chunk]) -> None:
    for chunk in chunks:
        if (chunk.document_id, chunk.version_id, chunk.source) != (
            doc.document_id,
            doc.version_id,
            doc.source,
        ):
            raise ValueError("Retrieved passage belongs to a different policy version")
        if len(chunk.spans) != 1 or not chunk.processing_id.startswith("embed_"):
            raise ValueError("Change impact requires a tokenizer-aligned policy index")
        (span,) = chunk.spans
        if span.segment_index >= len(doc.segments):
            raise ValueError("Index passage is outside the selected ingestion run")
        segment = doc.segments[span.segment_index]
        if (
            (span.segment_index, span.page, span.section)
            != (segment.index, segment.page, segment.section)
            or span.end > len(segment.normalized_text)
            or segment.normalized_text[span.start : span.end] != chunk.text
        ):
            raise ValueError("Index passage does not match the selected ingestion run")


def policy_impact(
    report: dict,
    doc: DocumentVersion,
    search: Callable[[str], list[SearchHit]],
    historical: Iterable[Finding] = (),
    reassess: Callable[[Requirement], Finding] | None = None,
) -> dict:
    if doc.source.kind not in {"organizational_policy", "synthetic_fixture"}:
        raise ValueError("Change impact requires a policy")
    prior = list(historical)
    changes = []
    for change in report["changes"]:
        current = change["current"]
        changed = change["structure"] != ["same_identifier"] or any(
            p.get("wording") != "unchanged" for p in change["previous"]
        )
        wording_changed = not change["previous"] or any(
            p.get("wording") == "modified" for p in change["previous"]
        )
        requirement = Outcome.model_validate(current).requirement() if current else None
        old_targets = [
            Outcome.model_validate(p["outcome"]).requirement() for p in change["previous"]
        ]
        candidates = []
        if changed:
            query = requirement or old_targets[0]
            hits = search(query.text)
            check_policy_chunks(doc, (hit.chunk for hit in hits))
            for item in build_context(hits):
                # Use a complete, verifiable source line as an unclassified review lead.
                quotes = (line.strip() for line in item.normalized_excerpt.splitlines())
                for quote in sorted(filter(None, quotes), key=len, reverse=True):
                    citation = verify_quote(
                        doc,
                        item,
                        PassageJudgment(
                            source_id=item.source_id, excerpt=quote, relation="IRRELEVANT"
                        ),
                    )
                    if citation:
                        data = citation.model_dump()
                        del data["relation"]
                        candidates.append(data)
                        break
        stale = [
            {
                "requirement": f.requirement.model_dump(),
                "version_id": f.version_id,
                "classification": f.classification,
                "human_review": f.human_review,
            }
            for f in prior
            if changed
            and f.document_id == doc.document_id
            and f.version_id == doc.version_id
            and f.requirement in old_targets
        ]
        action = "Retain the current assessment."
        if changed:
            if not requirement or "unresolved" in change["structure"]:
                action = "Have a reviewer resolve the mapping before carrying findings forward."
            elif wording_changed:
                action = "Reassess the current obligations against the complete policy."
            else:
                action = "Review identifier or mapping migration. Wording is unchanged."
        finding = None
        if (
            reassess
            and changed
            and requirement
            and wording_changed
            and "unresolved" not in change["structure"]
        ):
            finding = reassess(requirement)
            if (finding.requirement, finding.document_id, finding.version_id, finding.source) != (
                requirement,
                doc.document_id,
                doc.version_id,
                doc.source,
            ):
                raise ValueError("Reassessment returned a different outcome or policy version")
        changes.append(
            {
                **change,
                "impact": "POTENTIAL_REVIEW" if changed else "NO_CHANGE_INDICATED",
                "candidate_evidence": candidates,
                "possibly_stale_assessments": stale,
                "action": action,
                "automated_reassessment": finding.model_dump(mode="json") if finding else None,
            }
        )
    return {
        **report,
        "changes": changes,
        "policy": {
            "document_id": doc.document_id,
            "version_id": doc.version_id,
            "content_sha256": doc.content_sha256,
            "source": doc.source.model_dump(mode="json"),
        },
        "historical_findings_supplied": len(prior),
    }


def markdown_report(report: dict) -> str:
    lines = ["# NIST CSF IAM change impact", "", report["scope"], ""]
    if policy := report.get("policy"):
        source = policy["source"]
        lines.extend(
            [
                f"[{source['title']}]({source['source_url']}) · version `{policy['version_id']}`",
                "",
                f"Historical findings supplied · {report['historical_findings_supplied']}",
                "",
            ]
        )
    lines.extend(["## Source verification", ""])
    for key, source in report["sources"].items():
        date = source.get("publication_date") or source["artifact_date"]
        lines.append(f"- [NIST {key}]({source['url']}) · {date} · SHA-256 `{source['sha256']}`")
    stats = report["coverage"]
    lines.extend(
        [
            "",
            f"{stats['mapped_links']} mapped links across {stats['old_outcomes']} old and "
            f"{stats['new_outcomes']} current outcomes. "
            f"{stats['unresolved_entries']} unresolved entries.",
            "",
        ]
    )

    def reference(outcome: dict) -> str:
        return f"[{outcome['outcome_id']} · PDF p. {outcome['page']}]({outcome['url']})"

    for change in report["changes"]:
        current = change["current"]
        title = current["outcome_id"] if current else change["previous"][0]["outcome"]["outcome_id"]
        lines.extend([f"## {title}", "", f"Structure · {', '.join(change['structure'])}", ""])
        for previous in change["previous"]:
            outcome = previous["outcome"]
            lines.extend([f"Previous · {reference(outcome)}", "", f"> {outcome['text']}", ""])
            if "wording" in previous:
                lines.append(f"Wording · {previous['wording']}")
                if len(previous["mapped_destinations"]) > 1:
                    lines.append(f" · Destinations {', '.join(previous['mapped_destinations'])}")
                for delta in previous["differences"]:
                    lines.append(f"- {delta['old'] or '(none)'} → {delta['new'] or '(none)'}")
                lines.append("")
        if current:
            lines.extend([f"Current · {reference(current)}", "", f"> {current['text']}", ""])
        if rows := change["reference_rows"]:
            ids = ", ".join(str(r["row"]) for r in rows)
            lines.extend(
                [
                    f"[NIST Relationships rows {ids}]({report['sources']['transition']['url']})",
                    "",
                ]
            )
            lines.extend(f"- {r['comment']}" for r in rows if r["comment"])
        lines.extend([change["reassessment_focus"], ""])
        if "impact" in change:
            lines.extend([change["action"], "", "Retrieved review leads", ""])
            for evidence in change["candidate_evidence"]:
                span = evidence["span"]
                location = f"PDF p. {span['page']}" if span["page"] else span["section"]
                lines.extend(
                    [
                        f"- {location}, segment {span['segment_index']}, "
                        f"offsets {span['start']}–{span['end']} · `{evidence['chunk_id']}`",
                        f"  > {evidence['excerpt']}",
                    ]
                )
            if not change["candidate_evidence"]:
                lines.append("- No verified passage surfaced for this entry.")
            for stale in change["possibly_stale_assessments"]:
                lines.append(
                    f"- Historical finding to revisit · {stale['requirement']['outcome_id']}"
                )
            if finding := change["automated_reassessment"]:
                lines.append(
                    f"- Automated reassessment · {finding['classification']} · "
                    f"{finding['rationale']}"
                )
            lines.append("")
    lines.extend(["## Limitations", "", *(f"- {item}" for item in report["limitations"]), ""])
    return "\n".join(lines)
