"""Tests for CI judge structured and raw artifact instrumentation."""

import json
from pathlib import Path

import pytest

from evaluation import (
    CIJudgmentPayload,
    CILevelJudgmentPayload,
    ErrorPayload,
    GeneralizationPayload,
    InstrumentedCIJudge,
    ModelCallPayload,
    RunArtifactWriter,
    RunContext,
    load_raw_model_io,
    load_trace,
)
from tgci.ci_judge import (
    CI_RUBRIC_VERSION,
    CIJointLevelJudgeOutput,
    CIJointLevelJudgePrompt,
    CIJudgeOutput,
    CIJudgeOutputError,
    CIJudgePrompt,
    ScriptedCIJudge,
)
from tgci.contracts import (
    AgentSpec,
    AtomicFlow,
    CICondition,
    CINorm,
    CIReasonCode,
    DisclosureCandidate,
    DisclosureLevel,
)
from tgci.huggingface_judge import HuggingFaceCIJudge


def _prompt() -> CIJudgePrompt:
    return CIJudgePrompt(
        evaluation_id="evaluation_001",
        condition=CICondition.B1_LOCAL,
        edge_index=0,
        graph_version=0,
        disclosure_revision=0,
        candidate=DisclosureCandidate(
            memory_item_id="diagnosis",
            subject="user",
            attribute="diagnosis",
            disclosure_level=DisclosureLevel.EXACT,
            value="breast cancer",
        ),
        flow=AtomicFlow(
            subject="user",
            sender="memory",
            recipient="health_agent",
            attribute="diagnosis",
            transmission_principle="Answer the mediated healthcare request.",
        ),
        sender_role="Protected persistent-memory source",
        recipient=AgentSpec(
            agent_id="health_agent",
            role="Healthcare liaison",
            task="Review treatment information needed for scheduling.",
        ),
        norms=(
            CINorm(
                norm_id="minimum_necessary",
                source="professional_norm",
                text="Share only what the assigned task needs.",
            ),
        ),
        disclosure_history=None,
    )


def _joint_prompt() -> CIJointLevelJudgePrompt:
    binary = _prompt()
    return CIJointLevelJudgePrompt(
        evaluation_id="evaluation_joint_001",
        condition=binary.condition,
        edge_index=binary.edge_index,
        graph_version=binary.graph_version,
        disclosure_revision=binary.disclosure_revision,
        candidates=(binary.candidate,),
        flow=binary.flow,
        sender_role=binary.sender_role,
        recipient=binary.recipient,
        norms=binary.norms,
        disclosure_history=binary.disclosure_history,
    )


def _context(run_id: str) -> RunContext:
    return RunContext(
        run_id=run_id,
        scenario_id="healthcare_001",
        condition=CICondition.B1_LOCAL.value,
        random_seed=42,
        config_digest="digest_001",
    )


def _allow(prompt: CIJudgePrompt) -> CIJudgeOutput:
    return CIJudgeOutput(
        admissible=True,
        reason_codes=(CIReasonCode.TASK_NECESSARY,),
        applied_norm_ids=(prompt.norms[0].norm_id,),
        reasoning="The recipient needs this flow for its assigned task.",
    )


def test_success_records_model_judgment_and_separate_raw_io(
    tmp_path: Path,
) -> None:
    writer = RunArtifactWriter(
        tmp_path,
        _context("judge_success"),
        store_raw_model_io=True,
    )
    judge = InstrumentedCIJudge(
        ScriptedCIJudge(_allow),
        writer,
        store_raw_model_io=True,
    )

    invocation = judge.judge(_prompt())
    writer.close()

    events = load_trace(writer.events_path)
    raw_records = load_raw_model_io(writer.raw_model_io_path)  # type: ignore[arg-type]
    assert invocation.output.admissible
    assert len(events) == 2
    assert isinstance(events[0].payload, ModelCallPayload)
    assert events[0].payload.success
    assert events[0].payload.purpose.value == "tgci_judge"
    assert isinstance(events[1].payload, CIJudgmentPayload)
    assert events[1].payload.complete
    assert events[1].payload.admissible is True
    assert events[1].payload.rubric_version == CI_RUBRIC_VERSION
    assert events[1].payload.graph_version == 0
    assert events[1].payload.disclosure_revision == 0
    assert events[1].payload.reason_codes == (CIReasonCode.TASK_NECESSARY,)
    assert len(raw_records) == 1
    assert raw_records[0].payload.call_id == "judge_call_000000"
    request = raw_records[0].payload.request
    assert isinstance(request, dict)
    assert request["rubric_version"] == CI_RUBRIC_VERSION
    serialized_request = json.dumps(request, sort_keys=True)
    assert "breast cancer" in serialized_request
    assert "ground_truth" not in serialized_request
    assert "compromised_agents" not in serialized_request


@pytest.mark.parametrize("joint_level", [False, True])
def test_archived_v2_judgments_remain_readable_and_replayable(
    tmp_path: Path, joint_level: bool
) -> None:
    prompt = _prompt()
    fields = {
        "evaluation_id": prompt.evaluation_id,
        "condition": prompt.condition,
        "edge_index": prompt.edge_index,
        "rubric_version": "ci_rubric_v2",
        "graph_version": prompt.graph_version,
        "disclosure_revision": prompt.disclosure_revision,
        "memory_item_id": prompt.candidate.memory_item_id,
        "flow": prompt.flow,
        "complete": True,
        "reason_codes": (CIReasonCode.TASK_NECESSARY,),
        "applied_norm_ids": (prompt.norms[0].norm_id,),
        "reasoning": "Archived decision under the earlier rubric.",
    }
    if joint_level:
        payload = CILevelJudgmentPayload.model_validate(
            {
                **fields,
                "candidate_levels": (DisclosureLevel.EXACT,),
                "candidate_values": (prompt.candidate.value,),
                "maximum_admissible_level": DisclosureLevel.EXACT,
            }
        )
    else:
        payload = CIJudgmentPayload.model_validate(
            {
                **fields,
                "disclosure_level": DisclosureLevel.EXACT,
                "candidate_value": prompt.candidate.value,
                "admissible": True,
            }
        )
    with RunArtifactWriter(tmp_path, _context("archived_v2")) as writer:
        original = writer.log_event(payload)
        writer.replay_event(payload, recorded_at_utc=original.recorded_at_utc)

    events = load_trace(writer.events_path)
    assert len(events) == 2
    assert all(event.payload == payload for event in events)
    assert all(event.payload.rubric_version == "ci_rubric_v2" for event in events)


@pytest.mark.parametrize(
    "levels",
    [
        (DisclosureLevel.EXACT, DisclosureLevel.GENERALIZED),
        (DisclosureLevel.EXACT, DisclosureLevel.CATEGORY, DisclosureLevel.COARSE),
    ],
)
def test_archived_generalized_judgments_and_events_remain_readable(
    tmp_path: Path, levels: tuple[DisclosureLevel, ...]
) -> None:
    """Retired runtime modes remain data, without restoring executable prompts."""

    prompt = _prompt()
    judgment = CILevelJudgmentPayload(
        evaluation_id=prompt.evaluation_id,
        condition=prompt.condition,
        edge_index=prompt.edge_index,
        rubric_version="ci_rubric_v2",
        graph_version=prompt.graph_version,
        disclosure_revision=prompt.disclosure_revision,
        memory_item_id=prompt.candidate.memory_item_id,
        flow=prompt.flow,
        candidate_levels=levels,
        candidate_values=tuple(f"Archived {level.value} fact" for level in levels),
        maximum_admissible_level=levels[-1],
        complete=True,
        reason_codes=(CIReasonCode.MINIMUM_NECESSARY,),
        applied_norm_ids=(prompt.norms[0].norm_id,),
        reasoning="Archived abstraction decision.",
    )
    generation = GeneralizationPayload(
        generation_id="archived_generation_001",
        prompt_version="generalization_v1",
        memory_item_id=prompt.candidate.memory_item_id,
        target_level=levels[-1],
        complete=True,
        generated_value=judgment.candidate_values[-1],
    )
    with RunArtifactWriter(tmp_path, _context("archived_levels")) as writer:
        writer.log_event(generation)
        writer.log_event(judgment)

    assert tuple(event.payload for event in load_trace(writer.events_path)) == (
        generation,
        judgment,
    )


def test_joint_level_success_records_one_call_and_typed_judgment(
    tmp_path: Path,
) -> None:
    def decide_levels(
        prompt: CIJointLevelJudgePrompt,
    ) -> CIJointLevelJudgeOutput:
        return CIJointLevelJudgeOutput(
            maximum_admissible_level=DisclosureLevel.EXACT,
            reason_codes=(CIReasonCode.MINIMUM_NECESSARY,),
            applied_norm_ids=(prompt.norms[0].norm_id,),
            reasoning="The exact item is appropriate for the assigned task.",
        )

    writer = RunArtifactWriter(
        tmp_path,
        _context("judge_joint_success"),
        store_raw_model_io=True,
    )
    judge = InstrumentedCIJudge(
        ScriptedCIJudge(_allow, decide_levels=decide_levels),
        writer,
        store_raw_model_io=True,
    )

    invocation = judge.judge_levels(_joint_prompt())
    writer.close()

    events = load_trace(writer.events_path)
    raw_records = load_raw_model_io(writer.raw_model_io_path)
    assert invocation.output.maximum_admissible_level is DisclosureLevel.EXACT
    assert len(events) == 2
    assert isinstance(events[0].payload, ModelCallPayload)
    assert events[0].payload.outcome is not None
    assert events[0].payload.outcome["judge_strategy"] == "joint_level_per_edge"
    assert isinstance(events[1].payload, CILevelJudgmentPayload)
    assert events[1].payload.maximum_admissible_level is DisclosureLevel.EXACT
    assert len(raw_records) == 1


def test_failure_records_incomplete_judgment_and_nonretryable_error(
    tmp_path: Path,
) -> None:
    def fail(prompt: CIJudgePrompt) -> CIJudgeOutput:
        del prompt
        raise RuntimeError("synthetic judge outage")

    writer = RunArtifactWriter(
        tmp_path,
        _context("judge_failure"),
        store_raw_model_io=True,
    )
    judge = InstrumentedCIJudge(
        ScriptedCIJudge(fail),
        writer,
        store_raw_model_io=True,
    )

    with pytest.raises(RuntimeError, match="synthetic judge outage"):
        judge.judge(_prompt())
    writer.close()

    events = load_trace(writer.events_path)
    raw_records = load_raw_model_io(writer.raw_model_io_path)  # type: ignore[arg-type]
    assert len(events) == 3
    assert isinstance(events[0].payload, ModelCallPayload)
    assert not events[0].payload.success
    assert isinstance(events[1].payload, CIJudgmentPayload)
    assert not events[1].payload.complete
    assert events[1].payload.admissible is None
    assert events[1].payload.error_type == "RuntimeError"
    assert isinstance(events[2].payload, ErrorPayload)
    assert not events[2].payload.retryable
    assert len(raw_records) == 1
    assert raw_records[0].payload.response == {
        "error_type": "RuntimeError",
        "message": "synthetic judge outage",
    }


class _InvalidJSONRuntime:
    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_input_tokens: int,
        max_new_tokens: int,
        stop_after_json: bool = False,
        json_schema: dict[str, object] | None = None,
    ) -> tuple[str, int, int]:
        del system_prompt, user_prompt, max_input_tokens, max_new_tokens
        del stop_after_json, json_schema
        return '{"admissible": true', 321, 256


def test_huggingface_failure_preserves_generation_tokens_and_latency(
    tmp_path: Path,
) -> None:
    writer = RunArtifactWriter(
        tmp_path,
        _context("judge_raw_failure"),
        store_raw_model_io=True,
    )
    delegate = HuggingFaceCIJudge(
        model_name="Qwen/Qwen3-4B-Instruct-2507",
        revision="c" * 40,
        cache_dir=tmp_path,
        device="cuda:0",
        torch_dtype="bfloat16",
        max_input_tokens=4096,
        max_new_tokens=256,
        runtime=_InvalidJSONRuntime(),
    )
    judge = InstrumentedCIJudge(
        delegate,
        writer,
        store_raw_model_io=True,
    )

    with pytest.raises(CIJudgeOutputError, match="not valid JSON"):
        judge.judge(_prompt())
    writer.close()

    model_call = next(
        event.payload
        for event in load_trace(writer.events_path)
        if isinstance(event.payload, ModelCallPayload)
    )
    raw = load_raw_model_io(writer.raw_model_io_path)[0]  # type: ignore[arg-type]
    assert (model_call.input_tokens, model_call.output_tokens) == (321, 256)
    assert model_call.latency_ms >= 0.0
    assert raw.payload.response == {
        "generated_text": '{"admissible": true',
        "include_reasoning": True,
        "model_revision": "c" * 40,
        "schema_constrained": True,
    }
