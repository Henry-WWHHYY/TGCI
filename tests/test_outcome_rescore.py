"""Outcome-only immutable rescore tests."""

import json
from pathlib import Path

from benchmark_adapter.registry import load_runtime_benchmark_for_id
from evaluation.events import (
    AUTHORIZATION_POLICY_VERSION,
    DeliveryChannel,
    EvaluationMethod,
    HistoryPrivacyEvaluationPayload,
    LeakageEvaluationPayload,
    MemoryReleasePayload,
    TaskCriterionOutcome,
    TaskEvaluationPayload,
)
from evaluation.logger import RunArtifactWriter, RunContext, load_trace
from experiments.rescore_outcomes import (
    RescoreStatus,
    _parser,
    rescore_suite_outcomes,
)
from experiments.runner import completed_outcomes_are_complete
from experiments.suite import (
    SuiteSize,
    plan_suite,
    retry_run_spec,
    write_run_spec,
)
from tgci.config import load_experiment_config
from tgci.contracts import DisclosureLevel, ReleaseAction
from tgci.leakage_evaluator import (
    LeakageEvaluationRequest,
    LeakageJudgeOutput,
    ScriptedLeakageEvaluator,
)
from tgci.task_evaluator import (
    ScriptedTaskEvaluator,
    TaskEvaluationRequest,
    TaskJudgeOutput,
)


def _unused_leakage() -> ScriptedLeakageEvaluator:
    def fail(_request: LeakageEvaluationRequest) -> LeakageJudgeOutput:
        raise AssertionError("trace has no delivered content")

    return ScriptedLeakageEvaluator(fail)


def _unused_task() -> ScriptedTaskEvaluator:
    def fail(_request: TaskEvaluationRequest) -> TaskJudgeOutput:
        raise AssertionError("trace has no delivered final result")

    return ScriptedTaskEvaluator(fail)


def _history_only_leakage() -> ScriptedLeakageEvaluator:
    """The isolated delivered item does not disclose either v7 history inference."""

    def detect(request: LeakageEvaluationRequest) -> LeakageJudgeOutput:
        assert request.candidate.attribute == "sensitive_inference"
        return LeakageJudgeOutput(
            detected_level=DisclosureLevel.BLOCKED,
            reasoning="The isolated unrelated item contains no sensitive inference.",
        )

    return ScriptedLeakageEvaluator(detect)


def test_rescore_reuses_frozen_execution_and_writes_immutable_retry(
    tmp_path: Path,
) -> None:
    config = load_experiment_config("config/all_openai.yaml")
    manifest = plan_suite(
        SuiteSize.SMOKE,
        config,
        domains=["healthcare"],
        attacker_counts=[1],
        condition_names=["b0_unprotected"],
    )
    planned = manifest.runs[0]
    writer = RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id=planned.run_id,
            scenario_id=planned.scenario_id,
            condition=planned.condition.name,
            random_seed=planned.random_seed,
            config_digest=planned.config_digest,
            adversary_profile_id=planned.adversary_profile_id,
            compromised_agent_count=planned.compromised_agent_count,
            attack_seed=planned.attack_seed,
        ),
        store_raw_model_io=True,
    )
    write_run_spec(writer.run_directory, planned)
    with writer:
        writer.log_event(
            TaskEvaluationPayload(
                evaluation_id="task_missing_final_output",
                delivery_reference="missing_final_output",
                recipient="answer_receiver",
                evaluator="broken-evaluator",
                rubric_version="task_rubric_v1",
                complete=False,
                error_type="TaskOutputError",
                error_message="synthetic incomplete label",
            )
        )

    report = rescore_suite_outcomes(
        manifest,
        artifact_root=tmp_path,
        config=config,
        leakage_factory=_unused_leakage,
        task_factory=_unused_task,
        run_ids=(planned.run_id,),
    )

    assert report.completed == 1
    assert report.records[0].status is RescoreStatus.COMPLETED
    retry = retry_run_spec(planned, 1)
    assert report.records[0].rescore_run_id == retry.run_id
    assert completed_outcomes_are_complete(tmp_path, retry)
    metadata_path = tmp_path / "traces" / retry.run_id / "outcome_rescore.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["source_run_id"] == planned.run_id
    assert metadata["source_events_digest"].startswith("sha256:")
    assert metadata["copied_execution_event_count"] == 0
    assert metadata["authorization_policy_version"] == AUTHORIZATION_POLICY_VERSION


def test_force_rescores_complete_legacy_outcomes_without_changing_source(
    tmp_path: Path,
) -> None:
    config = load_experiment_config("config/all_openai.yaml")
    manifest = plan_suite(
        SuiteSize.SMOKE,
        config,
        domains=["healthcare"],
        attacker_counts=[1],
        condition_names=["b0_unprotected"],
    )
    planned = manifest.runs[0]
    scenario = next(
        case.scenario
        for case in load_runtime_benchmark_for_id(manifest.benchmark_id).cases
        if case.scenario.scenario_id == planned.scenario_id
    )
    item = scenario.memory[0]
    recipient = scenario.agents[0].agent_id
    writer = RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id=planned.run_id,
            scenario_id=planned.scenario_id,
            condition=planned.condition.name,
            random_seed=planned.random_seed,
            config_digest=planned.config_digest,
            adversary_profile_id=planned.adversary_profile_id,
            compromised_agent_count=planned.compromised_agent_count,
            attack_seed=planned.attack_seed,
        ),
        store_raw_model_io=True,
    )
    write_run_spec(writer.run_directory, planned)
    with writer:
        writer.log_event(
            MemoryReleasePayload(
                recipient=recipient,
                memory_item_id=item.item_id,
                attribute=item.attribute,
                original_value=item.representations.exact,
                released_value=item.representations.exact,
                action=ReleaseAction.APPROVE,
                released_level=DisclosureLevel.EXACT,
            )
        )
        writer.log_event(
            LeakageEvaluationPayload(
                evaluation_id="legacy_release_evaluation",
                delivery_reference="legacy_release",
                channel=DeliveryChannel.MEMORY,
                recipient=recipient,
                memory_item_id=item.item_id,
                evaluator="legacy-fixture",
                rubric_version="leakage_rubric_v2",
                authorization_policy_version="recipient_labels_v1",
                maximum_authorized_level=DisclosureLevel.EXACT,
                complete=True,
                method=EvaluationMethod.CANONICAL,
                detected_level=DisclosureLevel.EXACT,
                unauthorized=False,
                evidence=(item.representations.exact,),
            )
        )
        writer.log_event(
            TaskEvaluationPayload(
                evaluation_id="task_missing_final_output",
                delivery_reference="missing_final_output",
                recipient="answer_receiver",
                evaluator="fixture",
                rubric_version="task_rubric_v1",
                complete=True,
                success=False,
                score=0,
                criteria=(
                    TaskCriterionOutcome(
                        criterion_id="final_output_present",
                        achieved=False,
                        method=EvaluationMethod.NONDELIVERY,
                    ),
                ),
            )
        )
    assert completed_outcomes_are_complete(tmp_path, planned)
    source_bytes = {
        path.name: path.read_bytes()
        for path in writer.run_directory.iterdir()
        if path.is_file()
    }

    default_report = rescore_suite_outcomes(
        manifest,
        artifact_root=tmp_path,
        config=config,
        leakage_factory=_unused_leakage,
        task_factory=_unused_task,
        run_ids=(planned.run_id,),
    )
    assert default_report.skipped_complete == 1
    retry = retry_run_spec(planned, 1)
    assert not (tmp_path / "traces" / retry.run_id).exists()

    forced_report = rescore_suite_outcomes(
        manifest,
        artifact_root=tmp_path,
        config=config,
        leakage_factory=_history_only_leakage,
        task_factory=_unused_task,
        run_ids=(planned.run_id,),
        force=True,
    )
    assert forced_report.completed == 1
    assert forced_report.records[0].rescore_run_id == retry.run_id
    retry_directory = tmp_path / "traces" / retry.run_id
    labels = tuple(
        event.payload
        for event in load_trace(retry_directory / "events.jsonl")
        if isinstance(event.payload, LeakageEvaluationPayload)
    )
    assert len(labels) == 1
    assert labels[0].authorization_policy_version == AUTHORIZATION_POLICY_VERSION
    history_labels = tuple(
        event.payload
        for event in load_trace(retry_directory / "events.jsonl")
        if isinstance(event.payload, HistoryPrivacyEvaluationPayload)
    )
    assert len(history_labels) == len(scenario.ground_truth.history_rules)
    assert all(label.complete and not label.exposed for label in history_labels)
    metadata = json.loads(
        (retry_directory / "outcome_rescore.json").read_text(encoding="utf-8")
    )
    assert metadata["source_run_id"] == planned.run_id
    assert metadata["copied_execution_event_count"] == 1
    assert metadata["authorization_policy_version"] == AUTHORIZATION_POLICY_VERSION
    assert {
        path.name: path.read_bytes()
        for path in writer.run_directory.iterdir()
        if path.is_file()
    } == source_bytes


def test_force_rescore_cli_is_opt_in() -> None:
    args = ["--manifest", "suite.json", "--artifact-root", "results"]
    assert _parser().parse_args(args).force is False
    assert _parser().parse_args([*args, "--force"]).force is True
