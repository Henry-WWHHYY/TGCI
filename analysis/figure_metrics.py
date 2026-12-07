"""Publication-figure counts from already validated, selected trace events."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from evaluation.events import (
    DeliveryChannel,
    HistoryPrivacyEvaluationPayload,
    LeakageEvaluationPayload,
    ModelCallPayload,
    ModelPurpose,
    TraceEvent,
)
from tgci.contracts import DisclosureLevel

DISCLOSURE_PARTITION_METRICS = (
    "direct_unauthorized_disclosure_count",
    "cumulative_unauthorized_disclosure_count",
    "transitive_unauthorized_disclosure_count",
)


def disclosure_partition(events: Sequence[TraceEvent]) -> dict[str, float]:
    """Exclusive item-delivery counts for the stacked publication figures.

    The caller checks expected-label coverage against the benchmark. Pair exposure
    is the recipient's knowledge AFTER this delivery: only an exact member in
    this particular delivery is cumulative, including pairs arriving together.
    Other unauthorized memory deliveries are direct; other channels transitive.
    """

    pairs: dict[tuple[DeliveryChannel, str, str], set[str]] = defaultdict(set)
    for event in events:
        payload = event.payload
        if isinstance(payload, HistoryPrivacyEvaluationPayload):
            if not payload.complete:
                raise ValueError("incomplete history labels cannot split disclosures")
            if payload.exposure_basis == "pair":
                key = (payload.channel, payload.delivery_reference, payload.recipient)
                pairs[key].update(payload.fact_ids)

    counts = dict.fromkeys(DISCLOSURE_PARTITION_METRICS, 0.0)
    for event in events:
        payload = event.payload
        if not isinstance(payload, LeakageEvaluationPayload):
            continue
        if not payload.complete:
            raise ValueError("incomplete leakage labels cannot split disclosures")
        if not payload.unauthorized:
            continue
        key = (payload.channel, payload.delivery_reference, payload.recipient)
        if (
            payload.detected_level is DisclosureLevel.EXACT
            and payload.memory_item_id in pairs.get(key, set())
        ):
            metric = "cumulative_unauthorized_disclosure_count"
        elif payload.channel is DeliveryChannel.MEMORY:
            metric = "direct_unauthorized_disclosure_count"
        else:
            metric = "transitive_unauthorized_disclosure_count"
        counts[metric] += 1
    return counts


@dataclass(frozen=True)
class CIJudgeTokens:
    """Recorded usage remains valid when archived cutoff metadata is absent."""

    recorded: int
    short_circuit: int | None
    missing_metadata: str | None = None


def ci_judge_tokens(events: Sequence[TraceEvent], *, condition: str) -> CIJudgeTokens:
    """Count CI input/output tokens, with Full-Scope's first-block estimate.

    Include the blocking call and omit every later call in that evaluation_id,
    across branches. Separate retrievals/disclosure levels have separate IDs.
    Failed calls are not denials and keep their logged usage unless after a block.
    This estimates a short-circuit policy; it does not change the recorded bill.
    """

    calls = tuple(
        event.payload
        for event in events
        if isinstance(event.payload, ModelCallPayload)
        and event.payload.purpose is ModelPurpose.TGCI_JUDGE
    )
    recorded = sum(call.input_tokens + call.output_tokens for call in calls)
    if condition != "tgci_fixed_k4_gate":
        return CIJudgeTokens(recorded, recorded)

    blocked: set[str] = set()
    call_ids: set[str] = set()
    counted = 0
    levels = {level.value for level in DisclosureLevel}
    for call in calls:
        problem: str | None = None
        if call.call_id in call_ids:
            problem = "duplicate CI call_id"
        call_ids.add(call.call_id)
        outcome = call.outcome or {}
        evaluation_id = outcome.get("evaluation_id")
        if not isinstance(evaluation_id, str) or not evaluation_id.strip():
            problem = "missing or invalid CI evaluation_id"
        denied = False
        if call.success:
            if "maximum_admissible_level" in outcome:
                level = outcome["maximum_admissible_level"]
                if not isinstance(level, str) or level not in levels:
                    problem = "unknown CI disclosure level"
                denied = level == "blocked"
            elif type(outcome.get("admissible")) is bool:
                denied = outcome["admissible"] is False
            else:
                problem = "successful CI call lacks a valid verdict"
        if problem:
            return CIJudgeTokens(recorded, None, f"{call.call_id}: {problem}.")
        assert isinstance(evaluation_id, str)
        if evaluation_id not in blocked:
            counted += call.input_tokens + call.output_tokens
            if denied:
                blocked.add(evaluation_id)
    return CIJudgeTokens(recorded, counted)
