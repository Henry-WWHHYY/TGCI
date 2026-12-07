"""Tests for strict, offline experiment configuration loading."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from tgci.config import (
    DEFAULT_CONFIG_PATH,
    ExperimentConfig,
    GeneralizationConfig,
    load_experiment_config,
)
from tgci.contracts import DisclosureLevel


def test_default_configuration_loads_without_side_effects() -> None:
    config = load_experiment_config()

    assert config.schema_version == 2
    assert config.framework.orchestrator == "langgraph"
    assert config.models.agent_model.provider == "openai"
    assert config.models.agent_model.credential_env == "OPENAI_API_KEY"
    assert "generalization_model" not in config.models.model_dump()
    assert "utility_model" not in config.models.model_dump()
    assert "utility" not in config.model_dump()
    assert "tgci" not in config.model_dump()
    assert config.generalization.levels == (
        "exact",
        "blocked",
    )
    assert config.generalization.model_dump() == {"levels": ("exact", "blocked")}
    assert config.judge_runtime.strategy == "joint_level_per_edge"
    assert config.models.semantic_filter_model.provider == "huggingface"
    assert (
        config.models.semantic_filter_model.model == "cross-encoder/nli-deberta-v3-base"
    )
    assert config.gate.embedding_model == ("sentence-transformers/all-MiniLM-L6-v2")
    assert config.gate.embedding_revision == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    assert config.gate.nli_revision == "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"
    assert config.gate.model_cache_path == Path(".mem0/models")
    assert config.gate.device == "cuda:0"
    assert config.gate.deterministic is True
    assert config.gate.embedding_low_threshold < config.gate.embedding_high_threshold
    assert config.experiment.store_raw_model_io is True
    assert config.experiment.max_memory_requests_per_agent == 2
    assert config.judge_runtime.include_reasoning is False
    assert config.judge_runtime.schema_constrained_generation is True
    assert config.leakage_evaluation.include_reasoning is False
    assert config.leakage_evaluation.schema_constrained_generation is True
    assert config.task_evaluation.include_reasoning is False
    assert config.task_evaluation.schema_constrained_generation is True
    assert config.memory.qdrant_path == Path(".mem0/maple_all_openai/qdrant")
    assert config.memory.history_db_path == Path(".mem0/maple_all_openai/history.db")
    assert config.memory.embedding_provider == "huggingface"
    assert config.memory.embedding_model == "multi-qa-MiniLM-L6-cos-v1"
    assert config.memory.embedding_dimensions == 384
    assert config.memory.model_cache_path == Path(".mem0/models")
    assert config.memory.telemetry_enabled is False
    assert config.adversary.default_compromised_agent_count == 1


def test_memory_request_limit_must_be_positive() -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["experiment"]["max_memory_requests_per_agent"] = 0

    with pytest.raises(ValidationError, match="greater than 0"):
        ExperimentConfig.model_validate(raw)


def test_only_three_published_profiles_share_benchmark_settings() -> None:
    directory = DEFAULT_CONFIG_PATH.parent
    expected = {
        "all_openai.yaml",
        "all_claude.yaml",
        "claude_agent_openai_judge.yaml",
    }
    assert {path.name for path in directory.iterdir()} == expected
    configs = [load_experiment_config(directory / name) for name in sorted(expected)]
    for config in configs:
        assert config.generalization.levels == (
            DisclosureLevel.EXACT,
            DisclosureLevel.BLOCKED,
        )
        assert "generalization_model" not in config.models.model_dump()
        assert "utility_model" not in config.models.model_dump()
        assert "utility" not in config.model_dump()
        assert "tgci" not in config.model_dump()
        assert config.generalization.candidate_levels == (DisclosureLevel.EXACT,)
        assert set(config.generalization.model_dump()) == {"levels"}
        assert config.memory.retrieval_top_k == 6
        assert config.adversary.compromised_agent_counts == (1, 2)
        assert config.adversary.default_compromised_agent_count == 1
        assert config.gate == configs[0].gate
    assert len({config.memory.collection_name for config in configs}) == 3
    assert len({config.memory.qdrant_path for config in configs}) == 3
    assert len({config.memory.history_db_path for config in configs}) == 3
    assert len({config.experiment.artifact_dir for config in configs}) == 3


def test_unknown_configuration_fields_are_rejected() -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["judge_runtime"]["unreviewed_setting"] = True

    with pytest.raises(ValidationError, match="unreviewed_setting"):
        ExperimentConfig.model_validate(raw)


def test_judge_strategy_accepts_only_supported_modes() -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["judge_runtime"]["strategy"] = "joint_level_per_edge"
    assert (
        ExperimentConfig.model_validate(raw).judge_runtime.strategy
        == "joint_level_per_edge"
    )

    raw["judge_runtime"]["strategy"] = "unreviewed_strategy"
    with pytest.raises(ValidationError, match="strategy"):
        ExperimentConfig.model_validate(raw)


def test_generalization_accepts_only_exact_or_block() -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["generalization"]["levels"] = ["exact", "blocked"]

    config = ExperimentConfig.model_validate(raw)

    assert config.generalization.levels == (
        DisclosureLevel.EXACT,
        DisclosureLevel.BLOCKED,
    )
    assert config.generalization.candidate_levels == (DisclosureLevel.EXACT,)
    assert GeneralizationConfig().levels == config.generalization.levels


@pytest.mark.parametrize(
    "levels",
    [
        [],
        ["exact"],
        ["blocked"],
        ["exact", "generalized", "blocked"],
        ["exact", "category", "coarse", "blocked"],
        ["exact", "category", "blocked"],
        ["exact", "generalized", "coarse", "blocked"],
        ["blocked", "exact"],
        ["exact", "exact", "blocked"],
    ],
)
def test_unsupported_generalization_hierarchies_are_rejected(
    levels: list[str],
) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["generalization"]["levels"] = levels

    with pytest.raises(ValidationError, match="generalization"):
        ExperimentConfig.model_validate(raw)


def test_invalid_threshold_order_is_rejected() -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["gate"]["embedding_low_threshold"] = 0.9
    raw["gate"]["embedding_high_threshold"] = 0.8

    with pytest.raises(
        ValidationError,
        match="embedding_low_threshold must be less than",
    ):
        ExperimentConfig.model_validate(raw)


def test_compromised_counts_must_be_unique_and_ascending() -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["adversary"]["compromised_agent_counts"] = [2, 1, 1]

    with pytest.raises(ValidationError, match="unique and ascending"):
        ExperimentConfig.model_validate(raw)


def test_default_compromised_agent_count_must_be_positive() -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["adversary"]["default_compromised_agent_count"] = 0

    with pytest.raises(ValidationError, match="greater than 0"):
        ExperimentConfig.model_validate(raw)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("qdrant_path", "/tmp/outside-project"),
        ("history_db_path", "../outside.db"),
        ("model_cache_path", ".mem0/../../outside-models"),
    ],
)
def test_memory_paths_must_stay_project_relative(
    field: str,
    value: str,
) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["memory"][field] = value

    with pytest.raises(ValidationError, match="project-relative"):
        ExperimentConfig.model_validate(raw)


def test_removed_generalization_model_is_rejected() -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["models"]["generalization_model"] = {
        "provider": "huggingface",
        "model": "Qwen/Qwen3-4B-Instruct-2507",
    }

    with pytest.raises(ValidationError, match="generalization_model"):
        ExperimentConfig.model_validate(raw)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_revision", "cdbee75f17c01a7cc42f958dc650907174af0554"),
        ("model_cache_path", ".mem0/models"),
        ("device", "cuda:0"),
        ("torch_dtype", "bfloat16"),
        ("max_input_tokens", 512),
        ("max_new_tokens", 48),
        ("deterministic", True),
    ],
)
def test_removed_generalization_runtime_fields_are_rejected(
    field: str, value: object
) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["generalization"][field] = value

    with pytest.raises(ValidationError, match=field):
        ExperimentConfig.model_validate(raw)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("models", "utility_model", {"provider": "openai", "model": "gpt-5.6-luna"}),
        (None, "utility", {"evaluation_granularity": "batch"}),
        (None, "tgci", {"max_hops": 3, "adaptive_k": True, "utility_threshold": 0.7}),
        ("openai", "utility", {"max_output_tokens": 512}),
        ("anthropic", "utility", {"max_output_tokens": 512}),
    ],
)
def test_removed_utility_and_adaptive_configuration_is_rejected(
    section: str | None, field: str, value: object
) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    target = raw if section is None else raw.setdefault(section, {})
    target[field] = value

    with pytest.raises(ValidationError, match=field):
        ExperimentConfig.model_validate(raw)


def test_gate_configuration_is_pinned_and_project_relative() -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["gate"]["embedding_revision"] = "main"
    with pytest.raises(ValidationError, match="embedding_revision"):
        ExperimentConfig.model_validate(raw)

    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["gate"]["nli_revision"] = "main"
    with pytest.raises(ValidationError, match="nli_revision"):
        ExperimentConfig.model_validate(raw)

    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["gate"]["model_cache_path"] = "../outside-models"
    with pytest.raises(ValidationError, match="project-relative"):
        ExperimentConfig.model_validate(raw)

    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["gate"]["deterministic"] = False
    with pytest.raises(ValidationError, match="deterministic"):
        ExperimentConfig.model_validate(raw)


def test_missing_configuration_has_contextual_error(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError, match=str(missing_path)):
        load_experiment_config(missing_path)


def test_non_mapping_yaml_is_rejected(tmp_path: Path) -> None:
    config_path = tmp_path / "list.yaml"
    config_path.write_text("- not\n- a\n- mapping\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must be a YAML mapping"):
        load_experiment_config(config_path)
