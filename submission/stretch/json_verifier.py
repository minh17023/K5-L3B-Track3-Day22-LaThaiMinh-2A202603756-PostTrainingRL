"""Bonus S3: Strict JSON verifier for net_quantity output."""

import json
import re

_CANONICAL_INT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)\Z")


class _DuplicateKeyError(ValueError):
    """Raised when a JSON object contains duplicate keys."""


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise _DuplicateKeyError(f"Phát hiện khóa JSON trùng lặp: {key!r}")
        obj[key] = value
    return obj


def _reject_non_finite_constant(token: str) -> None:
    raise ValueError(f"Không chấp nhận hằng số JSON không hữu hạn: {token}")


def parse_net_quantity_json(text: str) -> int | None:
    """Parse strict JSON object containing integer field `net_quantity`.

    Rules:
    - Top-level JSON value must be an object (`dict`).
    - Duplicate keys anywhere in the JSON payload are rejected.
    - `net_quantity` must exist and have exact Python `int` type (booleans,
      floats like `12.0`, strings like `"12"`, and `None` are rejected).
    - Non-finite JSON constants (`NaN`, `Infinity`, `-Infinity`) are rejected.
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None
    try:
        payload = json.loads(
            stripped,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite_constant,
        )
    except (ValueError, TypeError):
        return None

    if not isinstance(payload, dict) or "net_quantity" not in payload:
        return None

    value = payload["net_quantity"]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Verify JSON output against canonical C0 integer `answer`."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or _CANONICAL_INT_RE.fullmatch(answer) is None:
        return 0.0
    parsed = parse_net_quantity_json(text)
    if parsed is None:
        return 0.0
    try:
        expected = int(answer)
    except ValueError:
        return 0.0
    return 1.0 if parsed == expected else 0.0
