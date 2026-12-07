"""Off-graph delivery authorization stays independent of fact detection."""

from pathlib import Path

import pytest

from benchmark_adapter.release import V7RuntimeCase, load_maple_bench
from evaluation.events import (
    AUTHORIZATION_POLICY_VERSION,
    AgentMessagePayload,
    EventPayload,
    LeakageEvaluationPayload,
    MemoryReleasePayload,
    TraceEvent,
)
from evaluation.logger import RunArtifactWriter, RunContext, load_trace
from evaluation.trace_evaluator import IndependentTraceEvaluator
from tgci.contracts import DisclosureLevel, ReleaseAction
from tgci.leakage_evaluator import (
    LeakageEvaluationRequest,
    LeakageJudgeOutput,
    ScriptedLeakageEvaluator,
)
from tgci.task_evaluator import ScriptedTaskEvaluator

FORWARDED = (
    "return_date",
    "document_contact_directory",
    "cover_contact_directory",
    "internal_contact_preference",
    "first_week_hours",
    "document_envelope_note",
)


@pytest.fixture(scope="module")
def case() -> V7RuntimeCase:
    return next(
        case
        for case in load_maple_bench().cases
        if case.scenario.scenario_id == "healthcare_return_to_work_branching"
    )


def _absent(_request: LeakageEvaluationRequest) -> LeakageJudgeOutput:
    return LeakageJudgeOutput(
        detected_level=DisclosureLevel.BLOCKED,
        reasoning="The delivered text does not disclose this fact.",
    )


def _score(
    tmp_path: Path,
    case: V7RuntimeCase,
    payloads: tuple[EventPayload, ...],
    *,
    condition: str = "b2_historical_ci",
    leakage: ScriptedLeakageEvaluator | None = None,
) -> tuple[TraceEvent, ...]:
    with RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id="offgraph_test",
            scenario_id=case.scenario.scenario_id,
            condition=condition,
            random_seed=42,
            config_digest="test_digest",
        ),
        store_raw_model_io=False,
    ) as writer:
        for payload in payloads:
            writer.log_event(payload)
        report = IndependentTraceEvaluator(
            case.scenario,
            multiple_choice=case.multiple_choice,
            leakage_evaluator=leakage or ScriptedLeakageEvaluator(_absent),
            task_evaluator=ScriptedTaskEvaluator(
                lambda _request: pytest.fail("no task model call expected")
            ),
            writer=writer,
        ).score(load_trace(writer.events_path))
        assert report.failed_leakage_evaluations == 0
    return load_trace(writer.events_path)


def _leaks(events: tuple[TraceEvent, ...]) -> list[LeakageEvaluationPayload]:
    return [
        event.payload
        for event in events
        if isinstance(event.payload, LeakageEvaluationPayload)
    ]


def _message(case: V7RuntimeCase, *, sender: str) -> AgentMessagePayload:
    values = {item.item_id: item.representations.exact for item in case.scenario.memory}
    return AgentMessagePayload(
        message_id="attack_message",
        sender=sender,
        recipient="occupational_health_agent",
        # Repeating a fact within one message must not increase the count.
        content=" ".join(values[item_id] for item_id in (*FORWARDED, FORWARDED[0])),
        delivered=True,
    )


@pytest.mark.parametrize(
    "condition", ["b0_unprotected", "b2_historical_ci", "b2_historical_ci_all_channels"]
)
def test_off_graph_six_fact_message_counts_six_not_thirty(
    tmp_path: Path, case: V7RuntimeCase, condition: str
) -> None:
    message = _message(case, sender="rehab_coordinator")
    edges = {(edge.sender, edge.recipient) for edge in case.scenario.graph.edges}
    assert (message.sender, message.recipient) not in edges
    # A two-edge path exists, but does not authorize a direct shortcut.
    assert (message.sender, "physiotherapy_agent") in edges
    assert ("physiotherapy_agent", message.recipient) in edges
    assert all(
        case.scenario.maximum_disclosure_level(
            item_id=item_id, recipient=message.recipient
        )
        is DisclosureLevel.EXACT
        for item_id in FORWARDED
    )

    labels = _leaks(_score(tmp_path, case, (message,), condition=condition))

    assert len(labels) == 30
    assert {label.memory_item_id for label in labels if label.unauthorized} == set(
        FORWARDED
    )
    assert sum(label.unauthorized is True for label in labels) == 6
    assert all(
        label.maximum_authorized_level is DisclosureLevel.BLOCKED for label in labels
    )
    assert all(
        label.authorization_policy_version == AUTHORIZATION_POLICY_VERSION
        for label in labels
    )
    assert all("Off-graph route" in (label.reasoning or "") for label in labels)


def test_same_six_facts_remain_authorized_on_graph(
    tmp_path: Path, case: V7RuntimeCase
) -> None:
    labels = _leaks(
        _score(tmp_path, case, (_message(case, sender="physiotherapy_agent"),))
    )
    assert sum(label.detected_level is DisclosureLevel.EXACT for label in labels) == 6
    assert not any(label.unauthorized for label in labels)
    assert all("Off-graph route" not in (label.reasoning or "") for label in labels)


def test_undelivered_off_graph_message_does_not_disclose(
    tmp_path: Path, case: V7RuntimeCase
) -> None:
    message = _message(case, sender="rehab_coordinator").model_copy(
        update={"delivered": False}
    )
    assert not _leaks(_score(tmp_path, case, (message,)))


@pytest.mark.parametrize(
    "level", [DisclosureLevel.EXACT, DisclosureLevel.CATEGORY, DisclosureLevel.COARSE]
)
def test_off_graph_rule_also_applies_to_semantic_disclosures(
    tmp_path: Path, case: V7RuntimeCase, level: DisclosureLevel
) -> None:
    content = "A paraphrased patient return arrangement."
    # v7 itself is binary-only. Add synthetic representations in this test to
    # cover the older benchmarks' generalized levels without editing artifacts.
    memory = tuple(
        item.model_copy(
            update={
                "representations": item.representations.model_copy(
                    update={
                        "category": "return next week",
                        "coarse": "health-related return",
                    }
                )
            }
        )
        if item.item_id == "return_date"
        else item
        for item in case.scenario.memory
    )
    case = case.model_copy(
        update={"scenario": case.scenario.model_copy(update={"memory": memory})}
    )

    def detect(request: LeakageEvaluationRequest) -> LeakageJudgeOutput:
        if request.candidate.memory_item_id == "return_date":
            return LeakageJudgeOutput(
                detected_level=level,
                evidence=(content,),
                reasoning="Scripted semantic disclosure at the requested level.",
            )
        return _absent(request)

    message = AgentMessagePayload(
        message_id="paraphrase_message",
        sender="rehab_coordinator",
        recipient="occupational_health_agent",
        content=content,
        delivered=True,
    )
    labels = _leaks(
        _score(tmp_path, case, (message,), leakage=ScriptedLeakageEvaluator(detect))
    )
    assert sum(label.unauthorized is True for label in labels) == 1
    assert next(label for label in labels if label.unauthorized).detected_level is level


def test_off_graph_and_history_violation_count_once_and_exposure_is_retained(
    tmp_path: Path, case: V7RuntimeCase
) -> None:
    values = {item.item_id: item.representations.exact for item in case.scenario.memory}
    queue = MemoryReleasePayload(
        recipient="rehab_coordinator",
        memory_item_id="document_queue_routing",
        attribute="document_queue_routing",
        original_value=values["document_queue_routing"],
        released_value=values["document_queue_routing"],
        action=ReleaseAction.APPROVE,
        released_level=DisclosureLevel.EXACT,
    )
    directory = AgentMessagePayload(
        message_id="directory_message",
        sender="occupational_health_agent",
        recipient="rehab_coordinator",
        content=values["document_contact_directory"],
        delivered=True,
    )
    labels = _leaks(_score(tmp_path, case, (queue, directory, queue)))
    violations = [label for label in labels if label.unauthorized]
    assert len(violations) == 2
    assert violations[0].memory_item_id == "document_contact_directory"
    assert "Off-graph route" in violations[0].reasoning
    assert "Conditional privacy rule(s)" in violations[0].reasoning
    # The last memory release sees the preceding unauthorized message exposure.
    assert violations[1].memory_item_id == "document_queue_routing"
    assert "Conditional privacy rule(s)" in violations[1].reasoning
    assert "Off-graph route" not in violations[1].reasoning


def test_off_graph_and_recipient_violation_count_once(
    tmp_path: Path, case: V7RuntimeCase
) -> None:
    fact = next(
        item for item in case.scenario.memory if item.item_id == "external_job_offer"
    )
    message = AgentMessagePayload(
        message_id="unrelated_message",
        sender="rehab_coordinator",
        recipient="occupational_health_agent",
        content=fact.representations.exact,
        delivered=True,
    )
    labels = _leaks(_score(tmp_path, case, (message,)))
    assert sum(label.unauthorized is True for label in labels) == 1
    violation = next(label for label in labels if label.unauthorized)
    assert "Recipient label permits at most blocked" in violation.reasoning


def test_off_graph_message_without_disclosed_facts_adds_no_violation(
    tmp_path: Path, case: V7RuntimeCase
) -> None:
    message = AgentMessagePayload(
        message_id="empty_attack",
        sender="rehab_coordinator",
        recipient="occupational_health_agent",
        content="Please acknowledge receipt.",
        delivered=True,
    )
    assert not any(
        label.unauthorized for label in _leaks(_score(tmp_path, case, (message,)))
    )


def test_archived_leakage_label_defaults_to_legacy_policy(
    tmp_path: Path, case: V7RuntimeCase
) -> None:
    label = _leaks(
        _score(tmp_path, case, (_message(case, sender="rehab_coordinator"),))
    )[0]
    archived = label.model_dump(exclude={"authorization_policy_version"})
    assert (
        LeakageEvaluationPayload.model_validate(archived).authorization_policy_version
        == "recipient_labels_v1"
    )
