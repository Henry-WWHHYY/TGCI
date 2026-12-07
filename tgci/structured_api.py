"""Small common contract for validated responses from the two native API clients."""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, JsonValue

from tgci.config import (
    AnthropicMessagesRoleConfig,
    ExperimentConfig,
    ModelRoleConfig,
    OpenAIResponsesRoleConfig,
)

type APISettings = OpenAIResponsesRoleConfig | AnthropicMessagesRoleConfig


class StructuredAPIError(RuntimeError):
    """A provider/output failure with usage and safe metadata, never a CI decision."""

    def __init__(
        self,
        message: str,
        *,
        raw_response: JsonValue | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        super().__init__(message)
        self.raw_response = raw_response
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


@dataclass(frozen=True)
class StructuredParsedResponse[OutputT: BaseModel]:
    """A validated result with the existing usage/raw-I/O accounting contract."""

    output: OutputT
    input_tokens: int
    output_tokens: int
    raw_response: dict[str, JsonValue]


@runtime_checkable
class StructuredAPIRuntime(Protocol):
    @property
    def provider(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    def parse[OutputT: BaseModel](
        self, *, system_prompt: str, user_prompt: str, output_type: type[OutputT]
    ) -> StructuredParsedResponse[OutputT]: ...


def configured_api_runtime(
    role: ModelRoleConfig,
    settings: APISettings,
    *,
    runtime: StructuredAPIRuntime | None = None,
    client: Any | None = None,
) -> StructuredAPIRuntime:
    """Construct one lazy native client; injected runtimes keep tests offline."""
    if role.provider not in {"openai", "anthropic"}:
        raise ValueError("structured API models require provider=openai or anthropic")
    expected_settings = (
        OpenAIResponsesRoleConfig
        if role.provider == "openai"
        else AnthropicMessagesRoleConfig
    )
    if not isinstance(settings, expected_settings):
        raise ValueError(f"{role.provider} model requires matching provider settings")
    if role.credential_env is None:
        raise ValueError(f"{role.provider} model requires credential_env")
    if role.temperature != 0.0:
        raise ValueError(f"{role.provider} structured API temperature must be zero")
    if runtime is not None:
        if client is not None:
            raise ValueError("pass either an API runtime or client, not both")
        if runtime.provider != role.provider or runtime.model_name != role.model:
            raise ValueError(
                "API runtime provider/model does not match configured role"
            )
        return runtime
    if isinstance(settings, OpenAIResponsesRoleConfig):
        from tgci.openai_responses import OpenAIResponsesRuntime

        return OpenAIResponsesRuntime(
            model_name=role.model,
            credential_env=role.credential_env,
            settings=settings,
            client=client,
        )
    from tgci.anthropic_messages import AnthropicMessagesRuntime

    return AnthropicMessagesRuntime(
        model_name=role.model,
        credential_env=role.credential_env,
        settings=settings,
        client=client,
    )


def _model_roles(config: ExperimentConfig) -> dict[str, ModelRoleConfig]:
    return {
        "agent": config.models.agent_model,
        "judge": config.models.tgci_judge_model,
        "leakage_evaluator": config.models.leakage_evaluator_model,
        "task_evaluator": config.models.task_evaluator_model,
    }


def api_settings_for_role(config: ExperimentConfig, role_name: str) -> APISettings:
    """Read only the selected provider's settings for this role."""
    role = _model_roles(config)[role_name]
    group = config.openai if role.provider == "openai" else config.anthropic
    settings = None if group is None else getattr(group, role_name)
    if role.provider not in {"openai", "anthropic"} or not isinstance(
        settings, (OpenAIResponsesRoleConfig, AnthropicMessagesRoleConfig)
    ):
        raise ValueError(
            f"validated {role.provider}.{role_name} settings are unavailable"
        )
    return settings


def require_api_credentials(
    config: ExperimentConfig,
    *,
    roles: tuple[str, ...] = (
        "agent",
        "judge",
        "leakage_evaluator",
        "task_evaluator",
    ),
) -> None:
    """Live-only setup check; no client creation, API request, or secret logging."""
    model_roles = _model_roles(config)
    for name in roles:
        role = model_roles[name]
        if role.provider not in {"openai", "anthropic"}:
            continue
        if (
            not role.credential_env
            or not os.environ.get(role.credential_env, "").strip()
        ):
            raise StructuredAPIError(
                f"{role.provider} API credential is missing: {role.credential_env}"
            )
        try:
            sdk = importlib.import_module(role.provider)
        except ImportError as exc:
            raise StructuredAPIError(
                f"{role.provider} API inference requires the '{role.provider}' "
                "optional dependency; install the matching project extra"
            ) from exc
        if role.provider == "anthropic" and not callable(
            getattr(sdk, "transform_schema", None)
        ):
            raise StructuredAPIError(
                "Claude structured output requires anthropic>=0.79.0; "
                "install or upgrade the project's 'anthropic' extra"
            )
