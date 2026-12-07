"""Exact source-span choices used by bounded outcome-evaluator repairs."""

import re

_SOURCE_SPAN_PATTERN = re.compile(r"[^.!?\n]+(?:[.!?]+|$)")


def repair_evidence_spans(source: str) -> tuple[str, ...]:
    """Return stable, exact sentence-like spans without interpreting content."""

    spans = tuple(
        match.group(0).strip()
        for match in _SOURCE_SPAN_PATTERN.finditer(source)
        if match.group(0).strip()
    )
    return tuple(dict.fromkeys(spans))
