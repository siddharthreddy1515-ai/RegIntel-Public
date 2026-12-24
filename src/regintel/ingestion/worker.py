"""Private parser subprocess entry point, so a native parser can be terminated."""

import json
import sys

from regintel.ingestion.errors import IngestionError
from regintel.ingestion.models import ProcessingLimits
from regintel.ingestion.parsers import parse


def main() -> int:
    media_type = sys.argv[1]
    limits = ProcessingLimits.model_validate_json(sys.argv[2])
    raw = sys.stdin.buffer.read(limits.max_file_bytes + 1)
    try:
        if len(raw) > limits.max_file_bytes:
            from regintel.ingestion.errors import ProcessingLimitError

            raise ProcessingLimitError("File byte limit exceeded")
        segments = parse(raw, media_type, limits)
        result = {"segments": [segment.model_dump() for segment in segments]}
    except IngestionError as exc:
        result = {"error": type(exc).__name__, "message": str(exc)}
    sys.stdout.buffer.write(json.dumps(result, ensure_ascii=False).encode("utf-8"))
    return 0 if "segments" in result else 2


if __name__ == "__main__":
    raise SystemExit(main())
