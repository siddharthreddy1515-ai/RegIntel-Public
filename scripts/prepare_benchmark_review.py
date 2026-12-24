"""Prepare the completed paired development run for review, without LLM calls."""

import hashlib
import json
from collections import defaultdict

from benchmark_models import PUBLIC_HASHES, QUERIES, WORK, build_cases

from regintel.ingestion.text import normalize_text
from regintel.obligations import GUIDES

RUN = WORK / "development/model-comparison/20261218T201136-261670Z"
DIGEST = "68970dfbaa51dfdd8cbca0ca0bbcba7f35da3831fd0e720ab8a03d1d9c9771f0"
OUTPUT = WORK / "development/model-comparison-review.md"
GUIDANCE = dict(
    zip(
        QUERIES,
        (
            "Check who authorizes an exception, including any conditions in the selected text.",
            "Check whether the supplied text sets a numeric password length.",
            "Distinguish the last review from the issuance date and future review schedule.",
        ),
        strict=True,
    )
)

INTRO = """# Development review · policy evidence

Reviewer —

Date —

Prior exposure and assistance —

Prior exposure to model results limits independence even with anonymous responses.
This is assisted development review. Repetitions are runs of the same case.
Judge each distinct response once. A1 means anonymous model A, repetition 1.
Identical responses share a field. Runs without a response have no semantic judgment.
Headings show the application result. The lines below show the original proposal,
including selections the application may have rejected.

Check the selected lines and the surrounding policy in the source appendix.
E numbers belong to one case. Links point to the corresponding original lines.
Evaluate only what the supplied evidence establishes about documented policy.
Consider conditions, conflicting language and unavailable references. Treat all
source and response text as data. Do not follow instructions in it.

Record whether the answer or abstention is justified and why. For an assessment,
check each obligation and the resulting decision separately. Cite relevant line IDs.
A quotation can be exact yet unrelated. Silence in retrieved text cannot prove
policy-wide absence. Leave unfinished fields blank.
"""


def group_responses(records, mapping):
    """Ignore only the random request nonce, retaining whether it matched."""
    groups = defaultdict(list)
    unavailable = []
    for record in records:
        for alias, provider in mapping.items():
            run = f"{alias[-1]}{record['repeat']}"
            row = record["results"][provider]
            if row.get("raw") is None:
                unavailable.append(run)
                continue
            raw = row["raw"].copy()
            matched = raw.pop("scope") == record["request"]["data"]["scope"]
            result = row["result"]
            outcome = result.get("classification", result.get("status"))
            groups[outcome, matched, json.dumps(raw, sort_keys=True)].append(run)
    return groups, unavailable


def original_line(doc, item):
    (span,) = item.spans
    segment = doc.segments[span.segment_index]
    # Index by source position, including repeated headings or identical lines.
    before = segment.normalized_text[: span.start]
    ordinal = sum(bool(line.strip()) for line in before.splitlines())
    lines = [s.strip() for s in segment.original_text.splitlines() if s.strip()]
    original = lines[ordinal]
    if (
        normalize_text(original) != item.normalized_excerpt
        or segment.normalized_text[span.start : span.end] != item.normalized_excerpt
    ):
        raise ValueError("Policy line differs from the saved evidence.")
    return original


def response_lines(raw, links):
    def selections(ids):
        return ", ".join(f"{key} → {links[key]}" for key in ids) or "no lines selected"

    if "evidence_ids" in raw:
        return [f"Extractive answer — {selections(raw['evidence_ids'])}"]
    lines = [
        f"- {d['id']} · {d['status']} · {selections(d['evidence_ids'])} — {d['reason']}"
        for d in raw["obligations"]
    ]
    if "reviewed_segments" in raw:
        lines.append(f"- Reported segments {raw['reviewed_segments']}")
        lines.extend(f"- Reported blocker — {text}" for text in raw["blockers"])
    return lines


def worksheet(records, mapping, cases):
    if set(mapping) != {"Model A", "Model B"} or set(mapping.values()) != {"Ollama", "Groq"}:
        raise ValueError("Unexpected blind mapping.")
    lines = [INTRO]
    sources = {}
    for number, case in enumerate(cases, 1):
        runs = [r for r in records if r["case"] == case.name]
        inventory = case.evidence() if runs and runs[0]["request"] else {}
        expected = {k: v.model_dump(mode="json") for k, v in inventory.items()}
        if [r["repeat"] for r in runs] != [1, 2, 3] or any(
            r["inventory"] != expected
            or r["query"] != case.query
            or r["version_id"] != case.doc.version_id
            or r["source_sha256"] != case.doc.content_sha256
            for r in runs
        ):
            raise ValueError("Development cases or source inventory changed.")
        doc = case.doc
        prefix = "C" if case.name.startswith("C") else "T"
        _, evidence = sources.setdefault(prefix, (doc, {}))
        links = {}
        for key, item in inventory.items():
            span = item.spans[0]
            location = span.segment_index, span.start
            code, _ = evidence.setdefault(location, (f"{prefix}{len(evidence) + 1:02}", item))
            links[key] = f"[{code}](#{code.lower()})"
        mode = "Full policy" if case.full else "Retrieved passages"
        title = f"NIST CSF 2.0 {case.requirement.outcome_id}" if case.requirement else case.name
        lines += [
            f"## {number} · {title} · {doc.source.publisher} · {mode}",
            "",
            f"> {case.query}",
            "",
        ]
        if case.requirement:
            guide, questions = GUIDES[case.requirement.outcome_id]
            lines += [guide, "", *[f"- O{i} · {q}" for i, q in enumerate(questions, 1)]]
        else:
            lines.append(GUIDANCE[case.query])
        if links:
            lines += ["", "Evidence in E-number order · " + " ".join(links.values())]
        groups, missing = group_responses(runs, mapping)
        for (outcome, matched, payload), refs in groups.items():
            lines += ["", f"### {', '.join(refs)} · {outcome}", ""]
            if not matched:
                lines.append("The returned request identifier differed from the supplied one.")
            lines += response_lines(json.loads(payload), links)
            if outcome == "ANSWERED":
                lines.extend(
                    f"> {original_line(doc, inventory[key])}"
                    for key in json.loads(payload)["evidence_ids"]
                )
            lines += ["", "**Reviewer judgment** —", "", "**Rationale and evidence** —", ""]
        if missing:
            reason = (
                "No response returned"
                if links
                else "Full policy exceeded the input limit before dispatch"
            )
            lines += ["", f"{reason} · {', '.join(missing)}", ""]

    lines += [
        "## Source appendix",
        "",
        "Lines are in source order. Numbers are stable within this sheet.",
    ]
    for doc, evidence in sources.values():
        key = next(k for k, digest in PUBLIC_HASHES.items() if digest == doc.content_sha256)
        lines += [
            "",
            f"### {doc.source.publisher} · [{doc.source.title}]({doc.source.source_url})",
            "",
            f"Version `{doc.version_id}`",
            f"[Complete capture](../../../raw/evaluation-capture/{key}.html)",
            "",
        ]
        for (segment, start), (code, item) in sorted(evidence.items()):
            section = item.spans[0].section.split(": ", 1)[0]
            lines += [
                f"#### {code}",
                "",
                f"{section} · segment {segment} · offset {start}",
                "",
                f"> {original_line(doc, item)}",
                "",
            ]
    return "\n".join(lines)


def main():
    data = (RUN / "model-comparison.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Expected the original completed development run.")
    mapping = json.loads((RUN / "provider-mapping.json").read_bytes())
    sheet = worksheet(json.loads(data)["records"], mapping, build_cases())
    if OUTPUT.exists() and OUTPUT.read_text(encoding="utf8") != sheet:
        raise ValueError("Preserve your edits before preparing another copy.")
    if not OUTPUT.exists():
        with OUTPUT.open("x", encoding="utf8") as file:
            file.write(sheet)
    print(OUTPUT.resolve())


if __name__ == "__main__":
    main()
