"""Split stored normalized sections with the embedding tokenizer, retaining exact spans."""

import re
from bisect import bisect_right

from regintel.ingestion.chunking import stable_id
from regintel.ingestion.models import Chunk, DocumentVersion, SourceSpan
from regintel.retrieval.embeddings import SentenceTransformerEmbedder


def model_chunks(
    documents: tuple[DocumentVersion, ...],
    encoder: SentenceTransformerEmbedder,
) -> tuple[Chunk, ...]:
    tokenizer = encoder.encoder.tokenizer
    capacity = encoder.max_tokens - tokenizer.num_special_tokens_to_add(pair=False)
    if capacity < 1 or not tokenizer.is_fast:
        raise ValueError("Model chunking requires a fast tokenizer and a positive token budget")
    result = []
    for doc in documents:
        processing = stable_id(
            "embed",
            "structure-word-v2",
            doc.parser_signature,
            doc.media_type,
            encoder.model.repository,
            encoder.model.revision,
            str(encoder.max_tokens),
        )
        ordinal = 0
        for segment in doc.segments:
            text = segment.normalized_text
            offsets = tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False,
                verbose=False,
            )["offset_mapping"]
            token_ends = [end for _, end in offsets]
            words = [m.end() for m in re.finditer(r"\S+\s*", text)]
            start = 0
            while start < len(text):
                token_start = bisect_right(token_ends, start)
                last = min(token_start + capacity, len(token_ends))
                ceiling = len(text) if last == len(token_ends) else offsets[last][0]
                # Include whitespace after the final complete word.
                while ceiling < len(text) and text[ceiling].isspace():
                    ceiling += 1
                candidates = words[bisect_right(words, start) : bisect_right(words, ceiling)]
                if not candidates:
                    candidates = words[bisect_right(words, start) : bisect_right(words, start) + 1]

                def priority(end: int, text: str = text, start: int = start) -> tuple[int, int]:
                    if end == len(text):
                        return (4, end)
                    if "\n\n" in text[max(start, end - 3) : end]:
                        return (3, end)
                    if text[start:end].rstrip().endswith((".", "?", "!", ";")):
                        return (2, end)
                    return (1, end)

                for end in sorted(candidates, key=priority, reverse=True):
                    piece = text[start:end]
                    (count,) = encoder.token_lengths([piece])
                    if count <= encoder.max_tokens:
                        break
                else:
                    raise ValueError(f"One word in segment {segment.index} exceeds model budget")
                result.append(
                    Chunk(
                        chunk_id=stable_id("chunk", doc.version_id, processing, str(ordinal)),
                        document_id=doc.document_id,
                        version_id=doc.version_id,
                        processing_id=processing,
                        ordinal=ordinal,
                        text=piece,
                        token_count=count,
                        source=doc.source,
                        spans=(
                            SourceSpan(
                                segment_index=segment.index,
                                start=start,
                                end=end,
                                page=segment.page,
                                section=segment.section,
                            ),
                        ),
                    )
                )
                ordinal += 1
                start = end
    return tuple(result)
