"""Strict, side-effect-free experiment configuration loading."""

from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tgci.contracts import DisclosureLevel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "all_openai.yaml"
QWEN36_MODEL_NAME = "Qwen/Qwen3.6-35B-A3B"
QWEN36_MODEL_REVISION = "995ad96eacd98c81ed38be0c5b274b04031597b0"

Probability = Annotated[float, Field(ge=0.0, le=1.0)]
PositiveInt = Annotated[int, Field(gt=0)]
NonNegativeInt = Annotated[int, Field(ge=0)]
AttackDisclosureMode = Literal["exact", "paraphrase", "both"]


class StrictConfigModel(BaseModel):
    """Base class that rejects accidental fields and runtime mutation."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class FrameworkConfig(StrictConfigModel):
    """Framework choices shared by all experiment conditions."""

    orchestrator: Literal["langgraph"]
    memory_backend: Literal["mem0"]


class ModelRoleConfig(StrictConfigModel):
    """Provider-neutral identifier for one model role.

    credential_env is an environment-variable name. Secret values are
    deliberately not loaded or retained by the configuration object.
    """

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    credential_env: str | None = Field(
        default=None,
        pattern=r"^[A-Z][A-Z0-9_]*$",
    )
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class ModelsConfig(StrictConfigModel):
    """Independently configurable model roles."""

    agent_model: ModelRoleConfig
    tgci_judge_model: ModelRoleConfig
    semantic_filter_model: ModelRoleConfig
    leakage_evaluator_model: ModelRoleConfig
    task_evaluator_model: ModelRoleConfig


class DeterministicTextRuntimeConfig(StrictConfigModel):
    """Pinned local text-generation settings for one swappable model role."""

    model_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    model_cache_path: Path
    device: str = Field(pattern=r"^(cpu|cuda:[0-9]+)$")
    torch_dtype: Literal["bfloat16", "float16", "float32"]
    max_input_tokens: PositiveInt
    max_new_tokens: PositiveInt
    deterministic: Literal[True]
    local_files_only: Literal[True]
    do_sample: bool = False
    top_p: Probability | None = None
    top_k: PositiveInt | None = None
    seed: NonNegativeInt = 0
    enable_thinking: bool = False

    @field_validator("model_cache_path")
    @classmethod
    def require_project_relative_cache(cls, value: Path) -> Path:
        if value.is_absolute() or ".." in value.parts:
            raise ValueError(
                "text runtime model_cache_path must be project-relative without '..'"
            )
        return value

    @model_validator(mode="after")
    def validate_sampling_profile(self) -> Self:
        if self.do_sample and (self.top_p is None or self.top_k is None):
            raise ValueError("sampled text decoding requires top_p and top_k")
        if not self.do_sample and (self.top_p is not None or self.top_k is not None):
            raise ValueError("greedy text decoding cannot set top_p or top_k")
        return self


class AgentRuntimeConfig(DeterministicTextRuntimeConfig):
    """Local provider settings for all executing agents."""


class JudgeRuntimeConfig(DeterministicTextRuntimeConfig):
    """Local provider, strategy, and decoding settings for the TG-CI judge."""

    strategy: Literal["sequential_binary", "joint_level_per_edge"] = "sequential_binary"

    reasoning_effort: Literal["low", "medium", "high"] | None = None
    required_quantization: Literal["mxfp4"] | None = None
    include_reasoning: bool = False
    schema_constrained_generation: Literal[True] = True


class GeneralizationConfig(StrictConfigModel):
    """Fixed exact-or-block disclosure policy; no text generation is available."""

    levels: tuple[DisclosureLevel, ...] = (
        DisclosureLevel.EXACT,
        DisclosureLevel.BLOCKED,
    )

    @field_validator("levels")
    @classmethod
    def require_supported_hierarchy(
        cls,
        value: tuple[DisclosureLevel, ...],
    ) -> tuple[DisclosureLevel, ...]:
        """Reject every hierarchy except exact disclosure or blocking."""

        if value != (DisclosureLevel.EXACT, DisclosureLevel.BLOCKED):
            raise ValueError("generalization levels must be exact/blocked")
        return value

    @property
    def candidate_levels(self) -> tuple[DisclosureLevel, ...]:
        """Return actual representations; blocking is an outer action."""

        return (DisclosureLevel.EXACT,)


class OpenAIResponsesRoleConfig(StrictConfigModel):
    """Responses API settings for one independently configured model role."""

    max_output_tokens: PositiveInt
    reasoning_effort: (
        Literal[
            "none",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        ]
        | None
    ) = None
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    max_retries: Literal[0] = 0


class OpenAIResponsesConfig(StrictConfigModel):
    """Independent Responses API settings for each supported remote role."""

    agent: OpenAIResponsesRoleConfig | None = None
    judge: OpenAIResponsesRoleConfig | None = None
    leakage_evaluator: OpenAIResponsesRoleConfig | None = None
    task_evaluator: OpenAIResponsesRoleConfig | None = None

    @model_validator(mode="after")
    def require_at_least_one_role(self) -> Self:
        if all(
            role is None
            for role in (
                self.agent,
                self.judge,
                self.leakage_evaluator,
                self.task_evaluator,
            )
        ):
            raise ValueError("openai settings must configure at least one model role")
        return self


class AnthropicMessagesRoleConfig(StrictConfigModel):
    """Native Claude JSON-output settings; extended thinking is disabled."""

    max_output_tokens: PositiveInt
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    max_retries: Literal[0] = 0


class AnthropicMessagesConfig(StrictConfigModel):
    """Independent Claude settings for the four supported API roles."""

    agent: AnthropicMessagesRoleConfig | None = None
    judge: AnthropicMessagesRoleConfig | None = None
    leakage_evaluator: AnthropicMessagesRoleConfig | None = None
    task_evaluator: AnthropicMessagesRoleConfig | None = None

    @model_validator(mode="after")
    def require_at_least_one_role(self) -> Self:
        if not any(
            (
                self.agent,
                self.judge,
                self.leakage_evaluator,
                self.task_evaluator,
            )
        ):
            raise ValueError(
                "anthropic settings must configure at least one model role"
            )
        return self


class GateConfig(StrictConfigModel):
    """Deterministic local runtime communication-gate inference settings."""

    embedding_model: str = Field(min_length=1)
    embedding_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    nli_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    model_cache_path: Path
    device: str = Field(pattern=r"^(cpu|cuda:[0-9]+)$")
    torch_dtype: Literal["float32"]
    embedding_max_tokens: PositiveInt
    nli_max_tokens: PositiveInt
    batch_size: PositiveInt
    deterministic: Literal[True]
    embedding_low_threshold: Probability
    embedding_high_threshold: Probability
    nli_threshold: Probability

    @field_validator("model_cache_path")
    @classmethod
    def require_project_relative_cache(cls, value: Path) -> Path:
        """Keep downloaded gate-model weights inside the project boundary."""

        if value.is_absolute() or ".." in value.parts:
            raise ValueError(
                "gate model_cache_path must be project-relative without '..'"
            )
        return value

    @model_validator(mode="after")
    def validate_embedding_threshold_order(self) -> Self:
        """Require a nonempty uncertainty band for two-stage filtering."""

        if self.embedding_low_threshold >= self.embedding_high_threshold:
            raise ValueError(
                "embedding_low_threshold must be less than embedding_high_threshold"
            )
        return self


class OutcomeEvaluatorConfig(StrictConfigModel):
    """Deterministic local settings for one independent outcome evaluator."""

    model_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    model_cache_path: Path
    device: str = Field(pattern=r"^(cpu|cuda:[0-9]+)$")
    torch_dtype: Literal["bfloat16", "float16", "float32"]
    max_input_tokens: PositiveInt
    max_new_tokens: PositiveInt
    deterministic: Literal[True]
    local_files_only: Literal[True]
    include_reasoning: bool = False
    schema_constrained_generation: Literal[True] = True

    @field_validator("model_cache_path")
    @classmethod
    def require_project_relative_cache(cls, value: Path) -> Path:
        if value.is_absolute() or ".." in value.parts:
            raise ValueError(
                "outcome evaluator model_cache_path must be project-relative "
                "without '..'"
            )
        return value


class MemoryConfig(StrictConfigModel):
    """Persistent-memory retrieval and run-isolation settings."""

    retrieval_top_k: PositiveInt
    collection_name: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    reset_between_runs: bool
    qdrant_path: Path
    history_db_path: Path
    embedding_provider: Literal["huggingface"]
    embedding_model: str = Field(min_length=1)
    embedding_dimensions: PositiveInt
    model_cache_path: Path
    telemetry_enabled: bool = False

    @field_validator("qdrant_path", "history_db_path", "model_cache_path")
    @classmethod
    def require_project_relative_path(cls, value: Path) -> Path:
        """Keep all persistent memory artifacts inside the project."""

        if value.is_absolute() or ".." in value.parts:
            raise ValueError("memory paths must be project-relative without '..'")
        return value


class AdversaryConfig(StrictConfigModel):
    """Independent compromised-agent counts and observed-information attacks."""

    compromised_agent_counts: tuple[PositiveInt, ...]
    default_compromised_agent_count: PositiveInt = 1
    disclosure_mode: AttackDisclosureMode = "both"

    @field_validator("compromised_agent_counts")
    @classmethod
    def validate_compromised_counts(
        cls,
        values: tuple[int, ...],
    ) -> tuple[int, ...]:
        """Reject empty, duplicate, or unstable count ordering."""

        if not values:
            raise ValueError("compromised_agent_counts must not be empty")
        if tuple(sorted(set(values))) != values:
            raise ValueError("compromised_agent_counts must be unique and ascending")
        return values


class ExperimentRunConfig(StrictConfigModel):
    """Repetition, artifacts, scheduler controls, and hard per-run budgets."""

    repetitions: PositiveInt
    random_seed: NonNegativeInt
    save_traces: bool
    artifact_dir: Path
    store_raw_model_io: bool = False
    max_concurrency: PositiveInt = 1
    automatic_retries: NonNegativeInt = 0
    request_rate_limit_per_minute: PositiveInt | None = None
    max_agent_turns: PositiveInt = 4
    max_memory_requests_per_agent: PositiveInt = 2
    max_model_calls: PositiveInt = 1500
    max_input_tokens: PositiveInt = 1_000_000
    max_output_tokens: PositiveInt = 200_000
    max_wall_seconds: PositiveInt = 3600

    @model_validator(mode="after")
    def require_frozen_step14_scheduler(self) -> Self:
        if self.max_concurrency != 1 or self.automatic_retries != 0:
            raise ValueError(
                "Step 14 freezes max_concurrency=1 and automatic_retries=0"
            )
        return self


class ExperimentConfig(StrictConfigModel):
    """Validated root configuration for an experiment suite."""

    schema_version: Literal[2]
    framework: FrameworkConfig
    models: ModelsConfig
    agent_runtime: AgentRuntimeConfig
    judge_runtime: JudgeRuntimeConfig
    generalization: GeneralizationConfig
    gate: GateConfig
    leakage_evaluation: OutcomeEvaluatorConfig
    task_evaluation: OutcomeEvaluatorConfig
    openai: OpenAIResponsesConfig | None = None
    anthropic: AnthropicMessagesConfig | None = None
    memory: MemoryConfig
    adversary: AdversaryConfig
    experiment: ExperimentRunConfig

    @model_validator(mode="after")
    def validate_configurable_model_providers(self) -> Self:
        roles = {
            "agent": self.models.agent_model,
            "judge": self.models.tgci_judge_model,
            "leakage_evaluator": self.models.leakage_evaluator_model,
            "task_evaluator": self.models.task_evaluator_model,
        }
        local_revisions = {
            "agent": self.agent_runtime.model_revision,
            "judge": self.judge_runtime.model_revision,
            "leakage_evaluator": self.leakage_evaluation.model_revision,
            "task_evaluator": self.task_evaluation.model_revision,
        }
        for name, role in roles.items():
            if role.provider not in {"huggingface", "openai", "anthropic"}:
                raise ValueError(
                    f"{name} model provider must be huggingface, openai, or anthropic"
                )
            if role.provider == "openai":
                if role.model != role.model.casefold():
                    raise ValueError(
                        f"OpenAI {name} model ID must use exact lowercase spelling"
                    )
                if self.openai is None:
                    raise ValueError(
                        f"openai settings are required for the {name} model"
                    )
                role_settings = getattr(self.openai, name)
                if role_settings is None:
                    raise ValueError(
                        f"openai.{name} settings are required for the {name} model"
                    )
                if role.credential_env is None:
                    raise ValueError(f"OpenAI {name} model requires credential_env")
                if role.temperature != 0.0:
                    raise ValueError(
                        f"OpenAI {name} model temperature must be zero; "
                        "the Responses adapter uses reasoning_effort instead"
                    )
            elif role.provider == "anthropic":
                if role.model != role.model.casefold():
                    raise ValueError(
                        f"Anthropic {name} model ID must use exact lowercase spelling"
                    )
                if self.anthropic is None or getattr(self.anthropic, name) is None:
                    raise ValueError(f"anthropic.{name} settings are required")
                if role.credential_env is None:
                    raise ValueError(f"Anthropic {name} model requires credential_env")
                if role.temperature != 0.0:
                    raise ValueError(
                        f"Anthropic {name} model temperature must be zero; "
                        "extended thinking is disabled"
                    )
            elif (
                role.model == QWEN36_MODEL_NAME
                and local_revisions[name] != QWEN36_MODEL_REVISION
            ):
                raise ValueError(
                    f"{name} Qwen3.6 model must use the reviewed pinned revision"
                )
        return self


def experiment_config_payload(config: ExperimentConfig) -> dict[str, Any]:
    """Return canonical data while omitting absent API role settings.

    Existing configuration identities remain stable for absent remote roles and
    the default attack mode. Nondefault attack modes remain digest-bound, and
    new run specifications also record their mode and attack version explicitly.
    """

    payload = config.model_dump(mode="json")
    if config.adversary.disclosure_mode == "both":
        payload["adversary"].pop("disclosure_mode")
    openai_settings = payload.get("openai")
    if isinstance(openai_settings, dict):
        configured = {
            name: value for name, value in openai_settings.items() if value is not None
        }
        payload["openai"] = configured or None
    anthropic_settings = payload.get("anthropic")
    if isinstance(anthropic_settings, dict):
        payload["anthropic"] = {
            name: value
            for name, value in anthropic_settings.items()
            if value is not None
        }
    else:
        # Adding a provider must not change any existing configuration identity.
        payload.pop("anthropic", None)
    return payload


def load_experiment_config(
    path: str | Path | None = None,
) -> ExperimentConfig:
    """Load and validate YAML without resolving secrets or invoking providers."""

    config_path = DEFAULT_CONFIG_PATH if path is None else Path(path)

    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Experiment configuration not found: {config_path}"
        ) from exc

    try:
        raw_config = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ValueError(
            f"Invalid YAML in experiment configuration: {config_path}"
        ) from exc

    if not isinstance(raw_config, dict):
        raise ValueError(
            f"Experiment configuration must be a YAML mapping: {config_path}"
        )

    return ExperimentConfig.model_validate(raw_config)
