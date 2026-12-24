"""Fixed token windows or section-bounded windows with reconstructable source spans."""

import hashlib
import json
from itertools import groupby

from regintel.ingestion.errors import ProcessingLimitError
from regintel.ingestion.models import (
    Chunk,
    DocumentVersion,
    ProcessingConfig,
    ProcessingLimits,
    SourceSpan,
)
from regintel.ingestion.text import Token, tokenize


def stable_id(prefix: str, *parts: str) -> str:
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return f"{prefix}_{hashlib.sha256(payload).hexdigest()}"


def processing_id(document: DocumentVersion, config: ProcessingConfig) -> str:
    return stable_id(
        "proc", document.parser_signature, document.media_type, config.model_dump_json()
    )


def chunk_document(
    document: DocumentVersion,
    config: ProcessingConfig,
    limits: ProcessingLimits,
) -> tuple[str, tuple[Chunk, ...]]:
    identifier = processing_id(document, config)
    token_groups: list[list[tuple[int, Token]]] = []
    for segment in document.segments:
        token_groups.append([(segment.index, token) for token in tokenize(segment.normalized_text)])
    if config.strategy == "fixed":
        token_groups = [[item for group in token_groups for item in group]]
    chunks = []
    step = config.chunk_size - config.overlap
    for tokens in token_groups:
        for start in range(0, len(tokens), step):
            window = tokens[start : start + config.chunk_size]
            spans = []
            texts = []
            for segment_index, group in groupby(window, key=lambda item: item[0]):
                members = list(group)
                segment = document.segments[segment_index]
                first, last = members[0][1].start, members[-1][1].end
                spans.append(
                    SourceSpan(
                        segment_index=segment_index,
                        start=first,
                        end=last,
                        page=segment.page,
                        section=segment.section,
                    )
                )
                texts.append(segment.normalized_text[first:last])
            if len(chunks) >= limits.max_chunks:
                raise ProcessingLimitError("Chunk limit exceeded")
            ordinal = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=stable_id("chunk", document.version_id, identifier, str(ordinal)),
                    document_id=document.document_id,
                    version_id=document.version_id,
                    processing_id=identifier,
                    ordinal=ordinal,
                    text="\n\n".join(texts),
                    token_count=len(window),
                    source=document.source,
                    spans=tuple(spans),
                )
            )
            if start + config.chunk_size >= len(tokens):
                break
    return identifier, tuple(chunks)
