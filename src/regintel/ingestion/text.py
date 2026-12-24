"""Deterministic Unicode normalization and token offsets (not LLM tokens)."""

import re
import unicodedata
from dataclasses import dataclass

TOKEN_PATTERN = re.compile(r"\w+(?:['’\-]\w+)*|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class Token:
    value: str
    start: int
    end: int


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = text.replace("\u00ad", "")
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def tokenize(text: str) -> list[Token]:
    """Casefold tokens without modifying the source text used by offsets."""
    return [Token(m.group().casefold(), m.start(), m.end()) for m in TOKEN_PATTERN.finditer(text)]
