## Review continuity

This directory carries forward the existing researcher approvals for the eleven
v7 source corpora into the standalone `maple_bench/MAPLE-Bench.json` release.
The researcher authorized consolidation without a new review on 2026-09-24.

No case, question, answer key, privacy label, graph, or attacker assignment was
changed. The loader verifies every compiled case against its original approved
manifest, whose full review records are embedded in the standalone file.
The combined approval binds the new packaging digest; `approved_at_utc` retains
the latest original source-review date, not a claim of a new review.
Calibration approvals are copied unchanged. Modified content or stale approvals
are rejected by the usual live-run checks.

The MAPLE-Bench publication rename preserves the dataset bytes, stable internal
identifiers, logical manifest paths, and all three approval records unchanged.
Older separate approval directories were retired; their source approvals remain
embedded in the standalone artifact.
