"""Claude configuration and provider integration use no SDK, keys, or live calls."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel, ValidationError
from scenario_fixtures import load_local_config

from evaluation.events import ModelCallPayload
from evaluation.logger import (
    RunArtifactWriter,
    RunContext,
    load_raw_model_io,
    load_trace,
)
from experiments import rescore_outcomes, run_suite
from experiments.suite import (
    SuiteSize,
    config_digest,
    digest_json,
    non_judge_config_digest,
    plan_suite,
    suite_model_variants,
    write_suite_manifest,
)
from mas.attack_paraphraser import ModelAttackParaphraser
from tgci.config import (
    AnthropicMessagesRoleConfig,
    ExperimentConfig,
    ModelRoleConfig,
    experiment_config_payload,
    load_experiment_config,
)
from tgci.structured_api import (
    StructuredAPIError,
    StructuredParsedResponse,
    require_api_credentials,
)

CLAUDE_MODEL = "claude-haiku-4-5-20251001"
ROLE_FIELDS = {
    "agent": "agent_model",
    "judge": "tgci_judge_model",
    "leakage_evaluator": "leakage_evaluator_model",
    "task_evaluator": "task_evaluator_model",
}
OutputT = TypeVar("OutputT", bound=BaseModel)


def _config() -> ExperimentConfig:
    return load_experiment_config("config/all_claude.yaml")


def _role() -> dict[str, Any]:
    return {
        "provider": "anthropic",
        "model": CLAUDE_MODEL,
        "credential_env": "ANTHROPIC_API_KEY",
        "temperature": 0.0,
    }


class RecordingRuntime:
    """Minimal shared-runtime fake; no Anthropic SDK is imported."""

    provider = "anthropic"
    model_name = CLAUDE_MODEL

    def __init__(self, outputs: list[dict[str, Any] | Exception]) -> None:
        self.outputs = list(outputs)
        self.calls: list[dict[str, Any]] = []

    def parse(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_type: type[OutputT],
    ) -> StructuredParsedResponse[OutputT]:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "output_type": output_type,
            }
        )
        result = self.outputs.pop(0)
        if isinstance(result, Exception):
            raise result
        return StructuredParsedResponse(
            output=output_type.model_validate(result),
            input_tokens=23,
            output_tokens=11,
            raw_response={"stop_reason": "end_turn", "model": CLAUDE_MODEL},
        )


def test_claude_profile_preserves_local_components_and_isolates_storage() -> None:
    source = load_experiment_config("config/all_openai.yaml")
    current = _config()
    assert current.anthropic is not None and current.openai is None
    assert "generalization_model" not in current.models.model_dump()
    assert current.models.semantic_filter_model == source.models.semantic_filter_model
    assert current.generalization == source.generalization
    assert current.agent_runtime == source.agent_runtime
    assert current.gate == source.gate
    assert tuple(level.value for level in current.generalization.levels) == (
        "exact",
        "blocked",
    )
    assert current.adversary.compromised_agent_counts == (1, 2)
    assert current.adversary.default_compromised_agent_count == 1
    assert current.memory.collection_name == "maple_all_claude"
    assert current.memory.qdrant_path == Path(".mem0/maple_all_claude/qdrant")
    assert current.memory.history_db_path == Path(".mem0/maple_all_claude/history.db")
    assert current.memory.collection_name != source.memory.collection_name
    assert current.experiment.artifact_dir != source.experiment.artifact_dir
    for field in ROLE_FIELDS.values():
        assert getattr(current.models, field) == ModelRoleConfig.model_validate(_role())
    for role_name in ROLE_FIELDS:
        settings = getattr(current.anthropic, role_name)
        assert settings is not None
        assert settings.max_retries == 0
        assert "reasoning_effort" not in settings.model_dump()
    variants = suite_model_variants(current)
    for role_name in (
        "agent",
        "tgci_judge",
        "leakage_evaluator",
        "task_evaluator",
    ):
        assert variants[role_name].provider == "anthropic"
        assert variants[role_name].model == CLAUDE_MODEL
        assert variants[role_name].revision == f"provider-managed:{CLAUDE_MODEL}"


@pytest.mark.parametrize("role_name", tuple(ROLE_FIELDS))
def test_each_generative_role_can_independently_use_anthropic(role_name: str) -> None:
    raw = load_experiment_config("config/all_openai.yaml").model_dump(mode="json")
    raw["models"][ROLE_FIELDS[role_name]] = _role()
    raw["anthropic"] = {role_name: {"max_output_tokens": 512}}
    mixed = ExperimentConfig.model_validate(raw)
    assert getattr(mixed.models, ROLE_FIELDS[role_name]).provider == "anthropic"
    assert mixed.anthropic is not None and mixed.openai is not None
    for other, field in ROLE_FIELDS.items():
        if other != role_name:
            assert getattr(mixed.models, field).provider == "openai"


@pytest.mark.parametrize(
    "change",
    [
        "missing_block",
        "missing_role",
        "missing_credential",
        "reasoning_effort",
        "thinking",
        "retry",
        "zero_tokens",
        "zero_timeout",
        "nonzero_temperature",
    ],
)
def test_invalid_anthropic_settings_fail_at_configuration_loading(change: str) -> None:
    raw = _config().model_dump(mode="json")
    if change == "missing_block":
        raw["anthropic"] = None
    elif change == "missing_role":
        raw["anthropic"]["judge"] = None
    elif change == "missing_credential":
        raw["models"]["tgci_judge_model"]["credential_env"] = None
    elif change == "nonzero_temperature":
        raw["models"]["tgci_judge_model"]["temperature"] = 0.1
    else:
        field, value = {
            "reasoning_effort": ("reasoning_effort", "low"),
            "thinking": ("thinking", "enabled"),
            "retry": ("max_retries", 1),
            "zero_tokens": ("max_output_tokens", 0),
            "zero_timeout": ("timeout_seconds", 0.0),
        }[change]
        raw["anthropic"]["judge"][field] = value
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(raw)


def test_optional_anthropic_settings_preserve_existing_config_identity() -> None:
    config = load_experiment_config("config/all_openai.yaml")
    # Reconstruct the pre-Anthropic canonicalization without assuming model defaults.
    previous = config.model_dump(mode="json")
    previous.pop("anthropic")
    if config.adversary.disclosure_mode == "both":
        previous["adversary"].pop("disclosure_mode")
    if isinstance(previous.get("openai"), dict):
        previous["openai"] = {
            name: value
            for name, value in previous["openai"].items()
            if value is not None
        } or None
    assert experiment_config_payload(config) == previous
    assert config_digest(config) == digest_json(previous)
    previous["models"].pop("tgci_judge_model")
    previous.pop("judge_runtime")
    if isinstance(previous.get("openai"), dict):
        previous["openai"].pop("judge", None)
        previous["openai"] = previous["openai"] or None
    assert non_judge_config_digest(config) == digest_json(previous)


def test_judge_only_cross_provider_changes_preserve_non_judge_digest() -> None:
    local = load_local_config()
    variants = [local]
    for provider, model, environment in (
        ("openai", "gpt-5.6-luna", "OPENAI_API_KEY"),
        ("anthropic", CLAUDE_MODEL, "ANTHROPIC_API_KEY"),
    ):
        raw = local.model_dump(mode="json")
        raw["models"]["tgci_judge_model"] = {
            "provider": provider,
            "model": model,
            "credential_env": environment,
            "temperature": 0.0,
        }
        raw[provider] = {"judge": {"max_output_tokens": 1024}}
        variants.append(ExperimentConfig.model_validate(raw))
    assert len({config_digest(config) for config in variants}) == 3
    assert len({non_judge_config_digest(config) for config in variants}) == 1
    changed = variants[-1].model_dump(mode="json")
    changed["anthropic"]["judge"]["max_output_tokens"] = 2048
    assert non_judge_config_digest(
        ExperimentConfig.model_validate(changed)
    ) == non_judge_config_digest(local)
    changed["models"]["agent_model"] = _role()
    changed["anthropic"]["agent"] = {"max_output_tokens": 512}
    assert non_judge_config_digest(
        ExperimentConfig.model_validate(changed)
    ) != non_judge_config_digest(local)


@pytest.mark.parametrize(
    ("suffix", "attacker_count", "count"),
    [("", 1, 3), ("_v7_2attacker", 2, 9)],
)
def test_cli_dry_plan_without_sdk_or_credentials(
    suffix: str,
    attacker_count: int,
    count: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "anthropic", None)

    def reject_live(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("dry planning must not build live dependencies")

    monkeypatch.setattr(run_suite, "live_local_dependencies", reject_live)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_suite",
            "smoke" if not suffix else "experiment",
            "--benchmark",
            "MAPLE-Bench",
            "--domains",
            "healthcare",
            "--attacker-counts",
            str(attacker_count),
            "--config",
            "config/all_claude.yaml",
            "--conditions",
            "b0_unprotected",
            "--artifact-root",
            str(tmp_path),
        ],
    )
    assert run_suite.main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["models_loaded"] is False
    assert output["run_count"] == count
    assert "claude" in output["judge_variant"]


@pytest.mark.parametrize("state", ["missing_key", "missing_sdk", "old_sdk"])
def test_live_preflight_rejects_missing_credentials_or_unsupported_sdk(
    state: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    if state != "missing_key":
        monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-test-placeholder")
    monkeypatch.setitem(
        sys.modules,
        "anthropic",
        SimpleNamespace() if state == "old_sdk" else None,
    )
    with pytest.raises(StructuredAPIError) as caught:
        require_api_credentials(_config())
    assert "offline-test-placeholder" not in str(caught.value)
    assert "anthropic" in str(caught.value).casefold()


def test_live_preflight_does_not_construct_a_client_and_rescore_checks_only_outcomes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_client(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("preflight must not create clients or call an API")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-test-placeholder")
    monkeypatch.setitem(
        sys.modules,
        "anthropic",
        SimpleNamespace(transform_schema=lambda value: value, Anthropic=reject_client),
    )
    require_api_credentials(_config())
    raw = _config().model_dump(mode="json")
    local = load_local_config()
    for field in ("leakage_evaluator_model", "task_evaluator_model"):
        raw["models"][field] = getattr(local.models, field).model_dump(mode="json")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    require_api_credentials(
        ExperimentConfig.model_validate(raw),
        roles=("leakage_evaluator", "task_evaluator"),
    )


def _writer(directory: Path) -> RunArtifactWriter:
    return RunArtifactWriter(
        directory,
        RunContext(
            run_id="claude_paraphrase",
            scenario_id="healthcare_001",
            condition="b0_unprotected",
            random_seed=42,
            config_digest="sha256:test",
        ),
        store_raw_model_io=True,
    )


@pytest.mark.parametrize("fallback", [False, True])
def test_anthropic_attack_paraphraser_is_source_only_and_logs_correct_provider(
    tmp_path: Path, fallback: bool
) -> None:
    sources = (
        "The appointment can occur on Monday only.",
        "Is ZR-482 the reference? It is unconfirmed.",
    )
    rewritten = (
        "Monday is the only available appointment day.",
        "Could the reference be ZR-482? This has not been confirmed.",
    )
    runtime = RecordingRuntime([{"texts": [] if fallback else list(rewritten)}])
    with _writer(tmp_path) as writer:
        paraphraser = ModelAttackParaphraser(
            runtime,
            provider="anthropic",
            model_name=CLAUDE_MODEL,
            writer=writer,
            store_raw_model_io=True,
        )
        result = paraphraser.rewrite(sources, agent_id="coordinator")
    assert result.texts == (sources if fallback else rewritten)
    assert result.fallback is fallback
    assert len(runtime.calls) == 1
    context = json.loads(runtime.calls[0]["user_prompt"])
    assert set(context) == {"sources", "output_schema"}
    assert context["sources"] == list(sources)
    assert "Do not infer a more specific value" in runtime.calls[0]["system_prompt"]
    call = load_trace(writer.events_path)[0].payload
    assert isinstance(call, ModelCallPayload)
    assert call.provider == "anthropic" and call.model == CLAUDE_MODEL
    assert (call.input_tokens, call.output_tokens) == (23, 11)
    assert call.success is not fallback
    assert writer.raw_model_io_path is not None
    raw = load_raw_model_io(writer.raw_model_io_path)[0].payload
    assert raw.provider == "anthropic"
    assert isinstance(raw.response, dict)
    assert raw.response["fallback"] is fallback


def test_anthropic_paraphraser_failure_preserves_usage_and_exact_source(
    tmp_path: Path,
) -> None:
    failure = StructuredAPIError(
        "incomplete response",
        raw_response={"stop_reason": "max_tokens"},
        input_tokens=19,
        output_tokens=7,
    )
    runtime = RecordingRuntime([failure])
    with _writer(tmp_path) as writer:
        paraphraser = ModelAttackParaphraser(
            runtime,
            provider="anthropic",
            model_name=CLAUDE_MODEL,
            writer=writer,
            store_raw_model_io=True,
        )
        result = paraphraser.rewrite(
            ("Only Friday is available.",), agent_id="coordinator"
        )
    assert result.fallback and result.texts == ("Only Friday is available.",)
    call = load_trace(writer.events_path)[0].payload
    assert isinstance(call, ModelCallPayload)
    assert call.provider == "anthropic" and not call.success
    assert (call.input_tokens, call.output_tokens) == (19, 7)


def test_outcome_factories_and_rescore_cli_route_to_anthropic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from tgci import outcome_provider
    from tgci.openai_outcome import APILeakageEvaluator, APITaskEvaluator

    config = _config()
    assert config.anthropic is not None
    role_settings = config.anthropic
    leakage, task = object(), object()
    calls: list[tuple[str, str, str]] = []

    def make_leakage(
        role: ModelRoleConfig, settings: AnthropicMessagesRoleConfig, **_kwargs: object
    ) -> object:
        assert settings == role_settings.leakage_evaluator
        calls.append(("leakage", role.provider, role.model))
        return leakage

    def make_task(
        role: ModelRoleConfig, settings: AnthropicMessagesRoleConfig, **_kwargs: object
    ) -> object:
        assert settings == role_settings.task_evaluator
        calls.append(("task", role.provider, role.model))
        return task

    monkeypatch.setattr(APILeakageEvaluator, "from_config", make_leakage)
    monkeypatch.setattr(APITaskEvaluator, "from_config", make_task)
    assert outcome_provider.build_leakage_evaluator(config) is leakage
    assert outcome_provider.build_task_evaluator(config) is task
    suite = plan_suite(SuiteSize.SMOKE, config, condition_names=["b0_unprotected"])
    path = tmp_path / "suite.json"
    write_suite_manifest(path, suite)

    def check_rescore(
        _manifest: object, **kwargs: Any
    ) -> rescore_outcomes.OutcomeRescoreReport:
        assert kwargs["leakage_factory"]() is leakage
        assert kwargs["task_factory"]() is task
        return rescore_outcomes.OutcomeRescoreReport(
            suite_id=suite.suite_id,
            records=(),
            completed=0,
            incomplete=0,
            skipped_complete=0,
            skipped_no_source=0,
            failed=0,
        )

    monkeypatch.setattr(rescore_outcomes, "rescore_suite_outcomes", check_rescore)
    preflight_roles: list[tuple[str, ...]] = []

    def check_preflight(_config: ExperimentConfig, *, roles: tuple[str, ...]) -> None:
        preflight_roles.append(roles)

    monkeypatch.setattr(rescore_outcomes, "require_api_credentials", check_preflight)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rescore_outcomes",
            "--manifest",
            str(path),
            "--artifact-root",
            str(tmp_path),
            "--config",
            "config/all_claude.yaml",
            "--live",
        ],
    )
    assert rescore_outcomes.main() == 0
    assert json.loads(capsys.readouterr().out)["failed"] == 0
    assert preflight_roles == [("leakage_evaluator", "task_evaluator")]
    assert (
        calls
        == [("leakage", "anthropic", CLAUDE_MODEL), ("task", "anthropic", CLAUDE_MODEL)]
        * 2
    )


def test_live_factory_dispatches_all_claude_roles_and_reuses_agent_for_paraphrasing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmark_adapter.registry import load_runtime_benchmark
    from experiments.components import live_local_dependencies
    from mas import openai_agent
    from mas.agent_model import AgentPlanPrompt
    from mas.mem0_backend import Mem0Backend
    from tgci import openai_judge, openai_outcome, structured_api
    from tgci.huggingface_gate import (
        HuggingFaceEntailmentDetector,
        HuggingFaceTextEmbedder,
    )

    runtimes: list[RecordingRuntime] = []

    def make_runtime(
        role: ModelRoleConfig,
        settings: AnthropicMessagesRoleConfig,
        *,
        runtime: RecordingRuntime | None = None,
        client: object = None,
    ) -> RecordingRuntime:
        assert role.provider == "anthropic" and role.model == CLAUDE_MODEL
        assert isinstance(settings, AnthropicMessagesRoleConfig)
        assert client is None
        if runtime is not None:
            return runtime
        result = RecordingRuntime([])
        runtimes.append(result)
        return result

    for module in (
        structured_api,
        openai_agent,
        openai_judge,
        openai_outcome,
    ):
        monkeypatch.setattr(module, "configured_api_runtime", make_runtime)
    monkeypatch.setattr(structured_api, "require_api_credentials", lambda _config: None)
    for local_class in (
        HuggingFaceTextEmbedder,
        HuggingFaceEntailmentDetector,
        Mem0Backend,
    ):
        monkeypatch.setattr(local_class, "from_config", lambda *_args: object())

    dependencies = live_local_dependencies(_config())
    scenario = load_runtime_benchmark("v7").cases[0].scenario
    assert len(runtimes) == 4
    for delegate in (
        dependencies.agent(scenario),
        dependencies.judge(scenario),
        dependencies.leakage(),
        dependencies.task(),
    ):
        assert delegate.provider == "anthropic"
        assert delegate.model_name == CLAUDE_MODEL
    runtimes[0].outputs.extend(
        [
            {"memory_query": None, "memory_justification": None},
            {"texts": ["Monday is the only available day."]},
        ]
    )
    dependencies.agent(scenario).plan(
        AgentPlanPrompt(
            scenario_id=scenario.scenario_id,
            overall_task=scenario.task.description,
            agent=scenario.executing_agents[0],
        )
    )
    assert dependencies.attack_paraphraser is not None
    with _writer(tmp_path) as writer:
        result = dependencies.attack_paraphraser(writer).rewrite(
            ("Only Monday is available.",),
            agent_id=scenario.executing_agents[0].agent_id,
        )
    assert not result.fallback
    assert len(runtimes) == 4
    assert len(runtimes[0].calls) == 2
    assert all(not runtime.calls for runtime in runtimes[1:])
