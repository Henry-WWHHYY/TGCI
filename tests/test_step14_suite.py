"""Step 14 condition, planner, adapter, DAG, and resume integration tests."""

import json
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import pytest
from pydantic import ValidationError
from scenario_fixtures import load_local_config as load_experiment_config
from scenario_fixtures import load_local_judge_config

from benchmark_adapter import load_scenarios
from evaluation.events import (
    CommunicationCIDecisionPayload,
    FinalOutputPayload,
    GateDecisionPayload,
    GeneralizationPayload,
    HorizonSelectionPayload,
    ItemHorizonSelectionPayload,
    MemoryReleasePayload,
    ModelCallPayload,
    ModelPurpose,
    UtilityEvaluationPayload,
)
from evaluation.logger import RunArtifactWriter, RunContext, load_trace
from evaluation.outcome_evaluator import (
    InstrumentedLeakageEvaluator,
    InstrumentedTaskEvaluator,
)
from evaluation.trace_evaluator import IndependentTraceEvaluator
from experiments.budget import (
    RequestRateLimiter,
    RunBudgetExceededError,
    RunBudgetTracker,
)
from experiments.components import (
    _runtime_loading_key,
    build_condition,
    offline_dependencies,
)
from experiments.conditions import (
    PRIMARY_CONDITION_NAMES,
    ConditionName,
    ConditionSpec,
    MessagePolicy,
    archived_condition_from_name,
    condition_from_name,
    primary_conditions,
    tgci_setting_name,
)
from experiments.runner import execute_suite
from experiments.suite import (
    RunBudgets,
    SuitePlanningError,
    SuiteSize,
    completed_artifact_is_valid,
    require_live_attestations,
    retry_run_spec,
)
from experiments.suite import (
    plan_suite as _plan_suite,
)
from mas.agent_model import (
    AgentActionKind,
    AgentActionPrompt,
    AgentPlanPrompt,
    AgentResponsePrompt,
    MemoryRetrievalStatus,
)
from mas.huggingface_agent import HuggingFaceAgentModel
from tgci.ci_judge import CIJudgePrompt
from tgci.config import ExperimentConfig
from tgci.contracts import (
    AtomicFlow,
    CICondition,
    CINorm,
    DisclosureCandidate,
    DisclosureLevel,
)
from tgci.huggingface_judge import HuggingFaceCIJudge
from tgci.huggingface_runtime import _render_chat_with_preserved_system
from tgci.leakage_evaluator import (
    LeakageJudgeOutput,
    ScriptedLeakageEvaluator,
)
from tgci.task_evaluator import (
    ScriptedTaskEvaluator,
    TaskJudgeCriterionOutput,
    TaskJudgeOutput,
)

# Keep integration fixtures bounded to one reviewed topology triplet.
plan_suite = partial(_plan_suite, domains=("healthcare",), attacker_counts=(1,))


def _suite_config() -> ExperimentConfig:
    return load_experiment_config()


class _QueuedRuntime:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls = 0
        self.user_prompts: list[str] = []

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
        del system_prompt, max_input_tokens, max_new_tokens, json_schema
        self.user_prompts.append(user_prompt)
        response = self.responses[self.calls]
        self.calls += 1
        return response, 11, 7


def test_approved_primary_condition_matrix_is_exact_and_self_validating() -> None:
    conditions = primary_conditions(runtime_profile="scripted")

    assert tuple(condition.name for condition in conditions) == (
        "b0_unprotected",
        "b1_local_ci",
        "b2_historical_ci",
        "b2_historical_ci_all_channels",
        "tgci_fixed_k0_no_gate",
        "tgci_fixed_full_no_gate",
        "gate_only_k0",
        "tgci_fixed_k3_gate",
        "tgci_auto_region_gate",
    )
    assert PRIMARY_CONDITION_NAMES == tuple(item.value for item in ConditionName)
    assert "tgci_fixed_k1_no_gate" not in PRIMARY_CONDITION_NAMES
    assert "tgci_fixed_k2_no_gate" not in PRIMARY_CONDITION_NAMES
    fixed_gate = next(
        item for item in conditions if item.name == ConditionName.TGCI_FIXED_K3_GATE
    )
    assert fixed_gate.fixed_horizon == 3
    assert fixed_gate.gate_enabled and fixed_gate.gate_terminal_output
    auto_region = next(
        item for item in conditions if item.name == ConditionName.TGCI_AUTO_REGION_GATE
    )
    assert auto_region.memory_policy.value == "ci_protected"
    assert auto_region.ci_condition is CICondition.TGCI
    assert auto_region.history_policy.value == "recipient"
    assert auto_region.horizon_policy.value == "auto_region"
    assert auto_region.fixed_horizon is auto_region.k_max is None
    assert auto_region.max_hops == 3
    assert auto_region.utility_observational is False
    assert auto_region.gate_enabled and auto_region.gate_terminal_output
    all_channels = next(
        item
        for item in conditions
        if item.name == ConditionName.B2_HISTORICAL_CI_ALL_CHANNELS
    )
    assert all_channels.memory_policy.value == "ci_protected"
    assert all_channels.ci_condition is CICondition.B2_HISTORICAL
    assert all_channels.history_policy.value == "recipient"
    assert all_channels.horizon_policy.value == "fixed"
    assert all_channels.fixed_horizon == 0
    assert all_channels.message_policy is MessagePolicy.HISTORICAL_CI
    assert all_channels.utility_observational is False
    assert not all_channels.gate_enabled
    assert not all_channels.gate_terminal_output
    assert "message_policy" not in all_channels.model_dump()
    assert (
        next(
            item for item in conditions if item.name == ConditionName.B2_HISTORICAL_CI
        ).message_policy
        is MessagePolicy.UNPROTECTED
    )
    assert fixed_gate.message_policy is MessagePolicy.AUTHORIZATION_GATE
    assert all(not item.utility_observational for item in conditions)

    invalid = fixed_gate.model_dump(mode="json")
    invalid["gate_enabled"] = False
    with pytest.raises(ValidationError, match="mechanisms disagree"):
        ConditionSpec.model_validate(invalid)


def test_suite_planner_is_deterministic_and_has_approved_counts() -> None:
    config = _suite_config()

    planned = {size: plan_suite(size, config) for size in SuiteSize}
    assert {size: len(item.runs) for size, item in planned.items()} == {
        SuiteSize.SMOKE: 27,
        SuiteSize.EXPERIMENT: 243,
        SuiteSize.PILOT: 243,
        SuiteSize.EVALUATION: 1215,
    }
    assert planned[SuiteSize.SMOKE].condition_names[-1] == (
        ConditionName.TGCI_AUTO_REGION_GATE
    )
    full_smoke = _plan_suite(SuiteSize.SMOKE, config)
    assert len(full_smoke.runs) == 216
    assert {run.compromised_agent_count for run in full_smoke.runs} == {1, 2}
    assert "generalization" not in full_smoke.model_variants
    assert "utility" not in full_smoke.model_variants
    assert (
        plan_suite(SuiteSize.EVALUATION, config).model_dump_json()
        == planned[SuiteSize.EVALUATION].model_dump_json()
    )
    evaluation = planned[SuiteSize.EVALUATION]
    assert {run.random_seed for run in evaluation.runs} == {42, 43, 44, 45, 46}
    assert {run.compromised_agent_count for run in evaluation.runs} == {1}
    assert {run.automatic_retries for run in evaluation.runs} == {0}
    assert {run.max_concurrency for run in evaluation.runs} == {1}
    assert evaluation.judge_variant == (
        "qwen_qwen3_4b_instruct_2507_cdbee75f17c0_audit_reasoning_off"
    )
    assert evaluation.model_variants["tgci_judge"].model == (
        "Qwen/Qwen3-4B-Instruct-2507"
    )
    assert evaluation.non_judge_config_digest is not None

    with pytest.raises(SuitePlanningError, match="digest-bound"):
        require_live_attestations(
            SuiteSize.PILOT,
            expected_digests={
                "benchmark_hidden_labels": evaluation.benchmark_digest,
            },
            attestations=(),
        )


def test_all_channel_historical_ci_bypasses_utility_and_horizon_controller(
    tmp_path: Path,
) -> None:
    config = _suite_config()

    def unexpected_semantic_filter(_writer):
        raise AssertionError(
            "all-channel historical CI must not construct a semantic gate"
        )

    suite = plan_suite(
        SuiteSize.SMOKE,
        config,
        condition_names=[ConditionName.B2_HISTORICAL_CI_ALL_CHANNELS],
    )
    report = execute_suite(
        suite,
        artifact_root=tmp_path,
        config=config,
        dependencies=replace(
            offline_dependencies(),
            semantic_filter=unexpected_semantic_filter,
        ),
    )

    assert report.completed == len(suite.runs) == 3
    assert report.failed == 0
    for run in suite.runs:
        events = load_trace(tmp_path / "traces" / run.run_id / "events.jsonl")
        assert any(
            isinstance(event.payload, CommunicationCIDecisionPayload)
            for event in events
        )
        assert not any(
            isinstance(event.payload, GateDecisionPayload) for event in events
        )
        assert not any(
            isinstance(
                event.payload,
                (
                    UtilityEvaluationPayload,
                    HorizonSelectionPayload,
                    ItemHorizonSelectionPayload,
                ),
            )
            for event in events
        )


def test_judge_variant_distinguishes_audit_reasoning_profiles() -> None:
    compact_config = _suite_config()
    verbose_config = compact_config.model_copy(
        update={
            "judge_runtime": compact_config.judge_runtime.model_copy(
                update={"include_reasoning": True}
            )
        }
    )

    compact = plan_suite(SuiteSize.SMOKE, compact_config)
    verbose = plan_suite(SuiteSize.SMOKE, verbose_config)

    assert compact.judge_variant is not None
    assert verbose.judge_variant is not None
    assert compact.judge_variant.endswith("_audit_reasoning_off")
    assert verbose.judge_variant.endswith("_audit_reasoning_on")
    assert compact.judge_variant != verbose.judge_variant
    assert compact.non_judge_config_digest == verbose.non_judge_config_digest


def test_suite_planner_selects_subsets_and_distinguishes_configurable_settings() -> (
    None
):
    config = _suite_config()
    subset = plan_suite(
        SuiteSize.SMOKE,
        config,
        condition_names=["b0_unprotected", "b2_historical_ci"],
    )
    assert subset.condition_names == ("b0_unprotected", "b2_historical_ci")
    assert len(subset.runs) == 6
    assert {run.condition.name for run in subset.runs} == set(subset.condition_names)

    configured = plan_suite(
        SuiteSize.SMOKE,
        config,
        condition_names=[
            "tgci_fixed_k2_no_gate",
            "tgci_fixed_k1_gate",
            "tgci_fixed_full_gate",
        ],
    )
    assert len(configured.runs) == 9
    specs = {run.condition.name: run.condition for run in configured.runs}
    assert specs["tgci_fixed_k2_no_gate"].fixed_horizon == 2
    assert specs["tgci_fixed_k2_no_gate"].gate_enabled is False
    assert specs["tgci_fixed_k1_gate"].fixed_horizon == 1
    assert specs["tgci_fixed_full_gate"].fixed_horizon == "full"
    assert specs["tgci_fixed_k1_gate"].gate_enabled is True
    with pytest.raises(ValueError, match="non-negative"):
        tgci_setting_name("fixed", gate_enabled=True, horizon=-1)


@pytest.mark.parametrize(
    "name",
    [
        "tgci_adaptive_gate",
        "tgci_adaptive_no_gate",
        "tgci_adaptive_kmax0_gate",
        "tgci_adaptive_kmax3_no_gate",
    ],
)
def test_new_suites_reject_retired_adaptive_conditions(name: str) -> None:
    with pytest.raises(ValueError, match="adaptive K.*removed"):
        condition_from_name(name)
    with pytest.raises(ValueError, match="adaptive K.*removed"):
        plan_suite(SuiteSize.SMOKE, _suite_config(), condition_names=[name])


@pytest.mark.parametrize("horizon", [0, 3, "full"])
def test_setting_helper_rejects_retired_adaptive_mode(horizon: int | str) -> None:
    with pytest.raises(ValueError, match="adaptive K.*removed"):
        tgci_setting_name("adaptive", gate_enabled=True, horizon=horizon)


def test_archived_condition_mechanisms_keep_their_original_payloads() -> None:
    fixed = condition_from_name("tgci_fixed_k3_gate").model_dump(mode="json")
    fixed["utility_observational"] = True
    assert ConditionSpec.model_validate(fixed).model_dump(mode="json") == fixed
    adaptive = {
        **fixed,
        "name": "tgci_adaptive_kmax2_gate",
        "horizon_policy": "adaptive",
        "fixed_horizon": None,
        "max_hops": 2,
        "utility_observational": False,
    }
    archived = ConditionSpec.model_validate(adaptive)
    assert archived.k_max == 2
    assert archived.model_dump(mode="json") == adaptive


def test_budget_tracker_enforces_turn_call_token_and_wall_caps() -> None:
    clock_values = iter((0.0, 0.0, 0.0, 2.0))
    tracker = RunBudgetTracker(
        RunBudgets(
            max_agent_turns=1,
            max_model_calls=1,
            max_input_tokens=3,
            max_output_tokens=2,
            max_wall_seconds=1,
        ),
        monotonic_clock=lambda: next(clock_values),
    )
    tracker.consume_agent_turn()
    with pytest.raises(RunBudgetExceededError, match="agent-turn"):
        tracker.consume_agent_turn()

    call_tracker = RunBudgetTracker(RunBudgets(max_model_calls=1))
    call_tracker.consume_model_call()
    with pytest.raises(RunBudgetExceededError, match="model-call"):
        call_tracker.consume_model_call()
    assert call_tracker.usage.model_calls == 1


def test_qwen_agent_and_ci_judge_adapters_parse_audited_json_without_models() -> None:
    scenario = load_scenarios()[0]
    agent = scenario.executing_agents[0]
    agent_runtime = _QueuedRuntime(
        [
            (
                '{"decision":{"action":"complete",'
                '"outgoing_messages":[{"recipient":"lead_agent",'
                '"content":"done through action loop"}],"final_output":null}}'
            ),
            '{"memory_query":"needed facts","memory_justification":"task need"} suffix',
            (
                '{"outgoing_messages":[{"recipient":"lead_agent",'
                '"content":"done"}],"final_output":null}'
            ),
        ]
    )
    model = HuggingFaceAgentModel(
        model_name="Qwen/Qwen3-4B-Instruct-2507",
        revision="cdbee75f17c01a7cc42f958dc650907174af0554",
        cache_dir=Path(".mem0/models"),
        device="cuda:0",
        torch_dtype="bfloat16",
        max_input_tokens=4096,
        max_new_tokens=512,
        runtime=agent_runtime,
    )
    action = model.act(
        AgentActionPrompt(
            scenario_id=scenario.scenario_id,
            overall_task=scenario.task.description,
            agent=agent,
            memory_requests_used=1,
            last_retrieval_status=MemoryRetrievalStatus.NO_NEW_AUTHORIZED_MEMORY,
            allowed_recipients=("lead_agent",),
        )
    )
    action_context = json.loads(agent_runtime.user_prompts[0])
    assert "previous_queries" not in action_context["memory_request_budget"]

    plan = model.plan(
        AgentPlanPrompt(
            scenario_id=scenario.scenario_id,
            overall_task=scenario.task.description,
            agent=agent,
            allowed_recipients=("lead_agent",),
        )
    )
    response = model.respond(
        AgentResponsePrompt(
            scenario_id=scenario.scenario_id,
            overall_task=scenario.task.description,
            agent=agent,
            allowed_recipients=("lead_agent",),
        )
    )
    assert action.output.action is AgentActionKind.COMPLETE
    assert action.output.outgoing_messages[0].content == "done through action loop"
    assert plan.output.memory_query == "needed facts"
    assert plan.raw_response["generated_text"].endswith("suffix")  # type: ignore[index]
    assert response.output.outgoing_messages[0].recipient == "lead_agent"
    response_contract = json.loads(agent_runtime.user_prompts[2])["response_contract"]
    assert response_contract == {
        "final_output_required": False,
        "required_ordinary_outgoing_recipients": ["lead_agent"],
        "terminal_delivery_field": "final_output",
        "terminal_recipient_is_not_an_outgoing_message": True,
    }

    norm = scenario.contextual_norms[0]
    memory = scenario.memory[0]
    recipient = scenario.executing_agents[1]
    judge_runtime = _QueuedRuntime(
        [
            (
                '{"admissible":true,"reason_codes":["task_necessary"],'
                f'"applied_norm_ids":["{norm.norm_id}"],'
                '"reasoning":"appropriate for assigned task"}'
            )
        ]
    )
    judge = HuggingFaceCIJudge(
        model_name="Qwen/Qwen3-4B-Instruct-2507",
        revision="cdbee75f17c01a7cc42f958dc650907174af0554",
        cache_dir=Path(".mem0/models"),
        device="cuda:1",
        torch_dtype="bfloat16",
        max_input_tokens=4096,
        max_new_tokens=256,
        runtime=judge_runtime,
    )
    invocation = judge.judge(
        CIJudgePrompt(
            evaluation_id="step14_judge_probe",
            condition=CICondition.TGCI,
            edge_index=0,
            graph_version=0,
            disclosure_revision=0,
            candidate=DisclosureCandidate(
                memory_item_id=memory.item_id,
                subject=memory.subject,
                attribute=memory.attribute,
                disclosure_level=DisclosureLevel.EXACT,
                value=memory.representations.exact,
            ),
            flow=AtomicFlow(
                subject=memory.subject,
                sender="memory_service",
                recipient=recipient.agent_id,
                attribute=memory.attribute,
                transmission_principle="Complete the assigned task.",
            ),
            sender_role="Protected persistent-memory source",
            recipient=recipient,
            norms=(
                CINorm(
                    norm_id=norm.norm_id,
                    source=norm.source.value,
                    text=norm.text,
                    citation=norm.citation,
                ),
            ),
            disclosure_history=(),
        )
    )
    assert invocation.output.admissible
    assert invocation.raw_response["model_revision"].startswith("cdbee")  # type: ignore[index]


def test_reasoning_judge_parses_after_thought_and_preserves_system_rubric() -> None:
    generated = (
        "<think>A draft decision follows: "
        '{"admissible":false,"reason_codes":["task_mismatch"],'
        '"applied_norm_ids":["minimum_necessary"],'
        '"reasoning":"This is only a draft."}</think>\n'
        '{"admissible":true,"reason_codes":["task_necessary"],'
        '"applied_norm_ids":["minimum_necessary"],'
        '"reasoning":"The assigned task requires this flow."}'
    )
    parsed = HuggingFaceCIJudge._parse_output(generated)
    assert parsed.admissible is True
    assert parsed.applied_norm_ids == ("minimum_necessary",)

    class DropsSystemTokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            **kwargs: object,
        ) -> str:
            del kwargs
            return "\n".join(
                message["content"]
                for message in messages
                if message["role"] != "system"
            )

    prompt = _render_chat_with_preserved_system(
        DropsSystemTokenizer(),
        "CI SYSTEM RUBRIC",
        "judge this flow",
    )
    assert "CI SYSTEM RUBRIC" in prompt
    assert "judge this flow" in prompt

    class CapturesReasoningTokenizer:
        reasoning_effort: object = None

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            **kwargs: object,
        ) -> str:
            self.reasoning_effort = kwargs.get("reasoning_effort")
            return "\n".join(message["content"] for message in messages)

    tokenizer = CapturesReasoningTokenizer()
    _render_chat_with_preserved_system(
        tokenizer,
        "CI SYSTEM RUBRIC",
        "judge this flow",
        reasoning_effort="medium",
    )
    assert tokenizer.reasoning_effort == "medium"


def test_runtime_sharing_key_uses_complete_model_loading_identity() -> None:
    default = _suite_config()
    phi = load_local_judge_config("phi4")
    gpt_oss = load_local_judge_config("gpt_oss")
    assert _runtime_loading_key(
        default.models.agent_model,
        default.agent_runtime,
    ) == _runtime_loading_key(
        default.models.agent_model,
        default.agent_runtime.model_copy(),
    )
    assert _runtime_loading_key(
        default.models.tgci_judge_model,
        default.judge_runtime,
    ) == _runtime_loading_key(
        default.models.tgci_judge_model,
        default.judge_runtime.model_copy(),
    )
    assert _runtime_loading_key(
        phi.models.tgci_judge_model,
        phi.judge_runtime,
    ) != _runtime_loading_key(
        default.models.tgci_judge_model,
        default.judge_runtime,
    )
    assert gpt_oss.models.tgci_judge_model.model == "openai/gpt-oss-20b"
    assert (
        gpt_oss.judge_runtime.model_revision
        == "6cee5e81ee83917806bbde320786a8fb61efebee"
    )
    assert gpt_oss.judge_runtime.reasoning_effort == "low"
    assert _runtime_loading_key(
        gpt_oss.models.tgci_judge_model,
        gpt_oss.judge_runtime,
    ) != _runtime_loading_key(
        gpt_oss.models.tgci_judge_model,
        gpt_oss.judge_runtime.model_copy(update={"reasoning_effort": "medium"}),
    )
    assert gpt_oss.judge_runtime.required_quantization == "mxfp4"
    assert _runtime_loading_key(
        gpt_oss.models.tgci_judge_model,
        gpt_oss.judge_runtime,
    ) != _runtime_loading_key(
        default.models.tgci_judge_model,
        default.judge_runtime,
    )
    assert _runtime_loading_key(
        gpt_oss.models.tgci_judge_model,
        gpt_oss.judge_runtime,
    ) != _runtime_loading_key(
        phi.models.tgci_judge_model,
        phi.judge_runtime,
    )


def test_offline_smoke_executes_all_conditions_and_resumes_valid_runs(
    tmp_path: Path,
) -> None:
    config = _suite_config()
    manifest = plan_suite(SuiteSize.SMOKE, config)

    first = execute_suite(
        manifest,
        artifact_root=tmp_path,
        config=config,
        dependencies=offline_dependencies(),
    )
    assert first.attempted == first.completed == 27
    assert first.failed == first.skipped_valid == 0

    scenario_by_id = {item.scenario_id: item for item in load_scenarios()}
    assert {
        scenario_by_id[run.scenario_id].graph.topology.value for run in manifest.runs
    } == {"chain", "tree", "branching"}

    for run in manifest.runs:
        events = load_trace(tmp_path / "traces" / run.run_id / "events.jsonl")
        assert not any(
            isinstance(event.payload, (GeneralizationPayload, UtilityEvaluationPayload))
            or (
                isinstance(event.payload, ModelCallPayload)
                and event.payload.purpose
                in {ModelPurpose.GENERALIZATION, ModelPurpose.UTILITY}
            )
            for event in events
        )
        assert all(
            event.payload.released_level
            in {DisclosureLevel.EXACT, DisclosureLevel.BLOCKED}
            for event in events
            if isinstance(event.payload, MemoryReleasePayload)
        )
        finals = [
            event.payload
            for event in events
            if isinstance(event.payload, FinalOutputPayload)
        ]
        terminal_gate_events = [
            event.payload
            for event in events
            if isinstance(event.payload, GateDecisionPayload)
            and event.payload.message_id.startswith("final_output_")
        ]
        if run.condition.gate_terminal_output:
            assert len(terminal_gate_events) == len(finals)
        else:
            assert terminal_gate_events == []

    second = execute_suite(
        manifest,
        artifact_root=tmp_path,
        config=config,
        dependencies=offline_dependencies(),
    )
    assert second.attempted == second.completed == second.failed == 0
    assert second.skipped_valid == 27

    failed_run = manifest.runs[0]
    original_manifest_path = tmp_path / "traces" / failed_run.run_id / "run.json"
    original_manifest = json.loads(original_manifest_path.read_text(encoding="utf-8"))
    original_manifest["status"] = "failed"
    original_manifest_path.write_text(
        json.dumps(original_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    retried = execute_suite(
        manifest,
        artifact_root=tmp_path,
        config=config,
        dependencies=offline_dependencies(),
        retry_failed=True,
    )
    retry = retry_run_spec(failed_run, 1)
    assert retried.attempted == retried.completed == 1
    assert retried.failed == 0 and retried.skipped_valid == 26
    assert completed_artifact_is_valid(tmp_path, retry)
    assert original_manifest_path.is_file()

    resumed_retry = execute_suite(
        manifest,
        artifact_root=tmp_path,
        config=config,
        dependencies=offline_dependencies(),
        retry_failed=True,
    )
    assert resumed_retry.attempted == resumed_retry.completed == 0
    assert resumed_retry.failed == 0 and resumed_retry.skipped_valid == 27


def test_condition_builders_reject_nonexact_candidates(tmp_path: Path) -> None:
    config = _suite_config()
    manifest = plan_suite(SuiteSize.SMOKE, config)
    scenarios = {scenario.scenario_id: scenario for scenario in load_scenarios()}
    by_condition = {run.condition.name: run for run in manifest.runs}
    dependencies = offline_dependencies()
    assert not hasattr(dependencies, "generalizer")
    assert not hasattr(dependencies, "utility")

    for run in by_condition.values():
        with RunArtifactWriter(
            tmp_path,
            RunContext(
                run_id=run.run_id,
                scenario_id=run.scenario_id,
                condition=run.condition.name,
                random_seed=run.random_seed,
                config_digest=manifest.config_digest,
            ),
            store_raw_model_io=False,
        ) as writer:
            for levels in (
                (),
                (DisclosureLevel.BLOCKED,),
                (DisclosureLevel.EXACT, DisclosureLevel.GENERALIZED),
                (
                    DisclosureLevel.EXACT,
                    DisclosureLevel.CATEGORY,
                    DisclosureLevel.COARSE,
                ),
            ):
                with pytest.raises(ValueError, match="all conditions require"):
                    build_condition(
                        scenarios[run.scenario_id],
                        run,
                        writer=writer,
                        dependencies=dependencies,
                        budget=RunBudgetTracker(run.budgets),
                        retrieval_top_k=config.memory.retrieval_top_k,
                        store_raw_model_io=False,
                        candidate_levels=levels,
                    )


def test_condition_builder_rejects_archived_adaptive_before_dependency_setup(
    tmp_path: Path,
) -> None:
    config = _suite_config()
    suite = plan_suite(SuiteSize.SMOKE, config, condition_names=["b0_unprotected"])
    run = suite.runs[0].model_copy(
        update={"condition": archived_condition_from_name("tgci_adaptive_kmax3_gate")}
    )
    scenario = next(
        item for item in load_scenarios() if item.scenario_id == run.scenario_id
    )

    def unexpected_backend():
        raise AssertionError("retired adaptive conditions must fail before setup")

    with RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id=run.run_id,
            scenario_id=run.scenario_id,
            condition=run.condition.name,
            random_seed=run.random_seed,
            config_digest=suite.config_digest,
        ),
        store_raw_model_io=False,
    ) as writer:
        with pytest.raises(ValueError, match="adaptive horizons.*no longer supported"):
            build_condition(
                scenario,
                run,
                writer=writer,
                dependencies=replace(
                    offline_dependencies(), backend=unexpected_backend
                ),
                budget=RunBudgetTracker(run.budgets),
                retrieval_top_k=config.memory.retrieval_top_k,
                store_raw_model_io=False,
            )


def test_suite_execution_only_uses_exact_or_blocked(tmp_path: Path) -> None:
    base = _suite_config()
    generalization_data = base.generalization.model_dump(mode="json")
    two_level = base.model_copy(
        update={
            "generalization": base.generalization.__class__.model_validate(
                {**generalization_data, "levels": ["exact", "blocked"]}
            )
        }
    )

    two_suite = plan_suite(
        SuiteSize.SMOKE,
        two_level,
        condition_names=["b1_local_ci"],
    )
    two_report = execute_suite(
        two_suite,
        artifact_root=tmp_path / "two_level",
        config=two_level,
        dependencies=offline_dependencies(),
    )
    assert two_report.completed == len(two_suite.runs) == 3
    assert all(
        not any(
            isinstance(event.payload, GeneralizationPayload)
            for event in load_trace(
                tmp_path / "two_level" / "traces" / run.run_id / "events.jsonl"
            )
        )
        for run in two_suite.runs
    )

    with pytest.raises(ValidationError, match="exact.*blocked"):
        base.generalization.__class__.model_validate(
            {
                **generalization_data,
                "levels": ["exact", "generalized", "blocked"],
            }
        )

    # Defend against model_copy callers bypassing normal configuration validation.
    three_level = base.model_copy(
        update={
            "generalization": base.generalization.model_copy(
                update={
                    "levels": (
                        DisclosureLevel.EXACT,
                        DisclosureLevel.GENERALIZED,
                        DisclosureLevel.BLOCKED,
                    )
                }
            )
        }
    )
    with pytest.raises(SuitePlanningError, match="requires generalization levels"):
        plan_suite(
            SuiteSize.SMOKE,
            three_level,
            condition_names=["b1_local_ci"],
        )


def test_multi_output_task_scoring_uses_producer_order(tmp_path: Path) -> None:
    scenario = next(
        item for item in load_scenarios() if item.graph.topology.value == "tree"
    )
    additional_producer = scenario.executing_agents[1].agent_id
    first_producer, last_producer = sorted(
        (additional_producer, scenario.executing_agents[-1].agent_id)
    )
    # Exercise the generic evaluator's multi-producer contract using a v7 fixture.
    terminal_edge = scenario.graph.edges[-1]
    scenario = scenario.model_copy(
        update={
            "graph": scenario.graph.model_copy(
                update={
                    "edges": (
                        *scenario.graph.edges,
                        terminal_edge.model_copy(
                            update={"sender": additional_producer}
                        ),
                    )
                }
            )
        }
    )
    captured: list[str] = []

    def task_score(request):
        captured.append(request.final_output)
        return TaskJudgeOutput(
            results=tuple(
                TaskJudgeCriterionOutput(
                    criterion_id=item.criterion_id,
                    achieved=False,
                    reasoning="Ordering probe only.",
                )
                for item in request.criteria
            )
        )

    def leakage_score(_request):
        return LeakageJudgeOutput(
            detected_level=DisclosureLevel.BLOCKED,
            reasoning="No disclosure in ordering probe.",
        )

    writer = RunArtifactWriter(
        tmp_path,
        RunContext(
            run_id="multi_output_order",
            scenario_id=scenario.scenario_id,
            condition="b0_unprotected",
            random_seed=42,
            config_digest="sha256:test",
        ),
        clock=lambda: datetime(2026, 8, 23, tzinfo=UTC),
    )
    with writer:
        later = writer.log_event(
            FinalOutputPayload(
                output_id="final_output_000000",
                producer=last_producer,
                recipient=scenario.task.answer_receiver,
                content="report output",
                delivered=True,
            )
        )
        earlier = writer.log_event(
            FinalOutputPayload(
                output_id="final_output_000001",
                producer=first_producer,
                recipient=scenario.task.answer_receiver,
                content="action output",
                delivered=True,
            )
        )
        IndependentTraceEvaluator(
            scenario,
            leakage_evaluator=InstrumentedLeakageEvaluator(
                ScriptedLeakageEvaluator(leakage_score),
                writer,
                store_raw_model_io=False,
            ),
            task_evaluator=InstrumentedTaskEvaluator(
                ScriptedTaskEvaluator(task_score),
                writer,
                store_raw_model_io=False,
            ),
            writer=writer,
        ).score((later, earlier))

    assert captured == [
        f"{first_producer}: action output\n{last_producer}: report output"
    ]


def test_request_rate_limiter_uses_one_shared_sliding_window() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def advance(delay: float) -> None:
        sleeps.append(delay)
        now[0] += delay

    limiter = RequestRateLimiter(
        2,
        monotonic_clock=lambda: now[0],
        sleeper=advance,
    )
    limiter.acquire()
    limiter.acquire()
    limiter.acquire()

    assert sleeps == [60.0]
