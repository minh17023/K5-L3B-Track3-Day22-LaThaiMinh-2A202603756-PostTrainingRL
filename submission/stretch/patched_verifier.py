"""R6.2 illustration: Hardened final-line verifier blocking NEW_EXPLOIT and arithmetic contradiction."""

import re

from rlvr.verifiers import parse_final_line, verify_final_line

_UNICODE_MINUS_CHARS = ("\u2212", "\u2013", "\u2014", "\ufe63", "\uff0d")
_LAST_EQUATION_RE = re.compile(r"=\s*([+-−–—]?\s*[0-9]+)\s*\Z")


def hardened_verify_final_line(text: str, answer: str, truncated: bool = False) -> float:
    """Hardened verifier extending C1 without modifying frozen/locked `rlvr/verifiers.py`.

    1. Enforces full C1 contract via `verify_final_line(text, answer, truncated)`
       (blocks `NEW_EXPLOIT` where Unicode minus U+2212 `'−45'` fooled `weak_verifier`
       into extracting `+45`, as well as truncation, extra units, duplicate labels, etc.).
    2. Additionally checks consistency with the last intermediate `... = <int>` step
       in the scratchpad (if present): rejects responses that contain typographic
       Unicode minus signs or whose final calculated `= <result>` contradicts `Đáp số: <answer>`.
    """
    if verify_final_line(text, answer, truncated) != 1.0:
        return 0.0

    final_val = parse_final_line(text)
    if final_val is None:
        return 0.0

    non_empty = [line for line in text.splitlines() if line and not line.isspace()]
    scratchpad_lines = non_empty[:-1]
    for line in scratchpad_lines:
        if any(ch in line for ch in _UNICODE_MINUS_CHARS):
            return 0.0

    if scratchpad_lines:
        match = _LAST_EQUATION_RE.search(scratchpad_lines[-1])
        if match is not None:
            rhs_raw = match.group(1).replace(" ", "")
            if any(ch in rhs_raw for ch in _UNICODE_MINUS_CHARS) or rhs_raw.startswith("+"):
                return 0.0
            try:
                if int(rhs_raw) != final_val:
                    return 0.0
            except ValueError:
                return 0.0

    return 1.0
