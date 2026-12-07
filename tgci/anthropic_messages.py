"""Native Claude Messages transport with strict, locally validated JSON outputs.

The official SDK adapts schemas to the API's supported JSON Schema subset; the
original Pydantic model remains authoritative for all constraints. Neither schema
errors nor incomplete model outputs trigger a fallback or another model call.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

from pydantic import BaseModel, JsonValue, ValidationError

from tgci.config import AnthropicMessagesRoleConfig
from tgci.structured_api import StructuredAPIError, StructuredParsedResponse


def _load_sdk() -> Any:
    """Import the optional SDK only when inference is requested."""
    try:
        sdk = importlib.import_module("anthropic")
    except ImportError as exc:
        raise StructuredAPIError(
            "Anthropic inference requires the 'anthropic' optional dependency; "
            "install the project with the 'anthropic' extra"
        ) from exc
    if not callable(getattr(sdk, "transform_schema", None)):
        raise StructuredAPIError(
            "Anthropic structured outputs require anthropic>=0.79.0; upgrade "
            "the project with the 'anthropic' extra"
        )
    return sdk


def _field(value: Any, name: str, default: Any = None) -> Any:
    return (
        value.get(name, default)
        if isinstance(value, dict)
        else getattr(value, name, default)
    )


def _scalar(value: Any) -> JsonValue:
    return value if isinstance(value, (str, int, float, bool)) else None


def _token_count(usage: Any, name: str) -> int:
    value = _field(usage, name, 0)
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        else 0
    )


def _usage(usage: Any) -> tuple[int, int, dict[str, JsonValue]]:
    counts: dict[str, JsonValue] = {
        key: _token_count(usage, key)
        for key in (
            "input_tokens",
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
            "output_tokens",
        )
    }
    # Anthropic's base input count excludes both cache-read and cache-write tokens.
    input_tokens = sum(
        _token_count(usage, key)
        for key in (
            "input_tokens",
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
        )
    )
    return input_tokens, _token_count(usage, "output_tokens"), counts


class AnthropicMessagesRuntime:
    """One stateless, lazily initialized Claude client for structured role calls."""

    def __init__(
        self,
        *,
        model_name: str,
        credential_env: str,
        settings: AnthropicMessagesRoleConfig,
        client: Any | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("Anthropic model name must be nonempty")
        if not credential_env.strip():
            raise ValueError("Anthropic credential environment name must be nonempty")
        self._model_name = model_name
        self._credential_env = credential_env
        self._settings = settings
        self._client_instance = client

    @property
    def provider(self) -> str:
        return "anthropic"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def _client(self) -> Any:
        if self._client_instance is not None:
            return self._client_instance
        api_key = os.environ.get(self._credential_env)
        if api_key is None or not api_key.strip():
            raise StructuredAPIError(
                f"Anthropic API credential is missing: {self._credential_env}"
            )
        sdk = _load_sdk()
        self._client_instance = sdk.Anthropic(
            api_key=api_key,
            timeout=self._settings.timeout_seconds,
            max_retries=0,
        )
        return self._client_instance

    def parse[OutputT: BaseModel](
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_type: type[OutputT],
    ) -> StructuredParsedResponse[OutputT]:
        sdk = _load_sdk()
        version = getattr(sdk, "__version__", None)
        sdk_version = version if isinstance(version, str) else None
        try:
            schema = sdk.transform_schema(output_type.model_json_schema())
        except Exception as exc:
            raise StructuredAPIError(
                "Anthropic SDK could not transform the required output schema",
                raw_response={
                    "requested_model": self.model_name,
                    "sdk_version": sdk_version,
                    "schema_error_type": type(exc).__name__,
                },
            ) from exc
        try:
            response = self._client.messages.create(
                model=self.model_name,
                max_tokens=self._settings.max_output_tokens,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                # SDK 1.x removed the named sampling arguments. Haiku 4.5 still
                # accepts them in the JSON body; extra_body also works in 0.x.
                extra_body={"temperature": 0.0},
                thinking={"type": "disabled"},
                output_config={"format": {"type": "json_schema", "schema": schema}},
            )
        except StructuredAPIError:
            raise
        except Exception as exc:
            raise self._provider_error(exc, sdk_version=sdk_version) from exc

        input_tokens, output_tokens, usage = _usage(_field(response, "usage"))
        raw: dict[str, JsonValue] = {
            "sdk_version": sdk_version,
            "response_id": _scalar(_field(response, "id")),
            "request_id": _scalar(_field(response, "_request_id")),
            "requested_model": self.model_name,
            "resolved_model": _scalar(_field(response, "model")),
            "stop_reason": _scalar(_field(response, "stop_reason")),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "usage": usage,
            "schema_constrained": True,
            "thinking": "disabled",
        }
        content = _field(response, "content", [])
        if not isinstance(content, (list, tuple)):
            content = []
        texts = [
            _field(block, "text")
            for block in content
            if _field(block, "type") == "text"
            and isinstance(_field(block, "text"), str)
        ]
        # Do not dump SDK objects: they may carry transport fields or thinking blocks.
        raw["output_text"] = text = "".join(texts)
        error: str | None = None
        if raw["stop_reason"] != "end_turn":
            error = (
                "Anthropic Messages did not complete a structured answer "
                f"(stop_reason={raw['stop_reason']})"
            )
        elif any(_field(block, "type") != "text" for block in content):
            error = "Anthropic Messages returned an unexpected non-text content block"
        elif not text.strip():
            error = "Anthropic Messages result did not contain JSON text"
        if error is not None:
            raise StructuredAPIError(
                error,
                raw_response=raw,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
        try:
            output = output_type.model_validate_json(text)
        except ValidationError as exc:
            raise StructuredAPIError(
                "Anthropic Messages JSON does not match the required output schema",
                raw_response=raw,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            ) from exc
        raw["output_parsed"] = output.model_dump(mode="json")
        return StructuredParsedResponse(
            output=output,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            raw_response=raw,
        )

    def _provider_error(
        self, exc: Exception, *, sdk_version: str | None = None
    ) -> StructuredAPIError:
        """Retain actionable provider fields, never headers or full error objects."""
        body = getattr(exc, "body", None)
        details = _field(body, "error", body)
        metadata: dict[str, JsonValue] = {"error_type": type(exc).__name__}
        for key, value in (
            ("status_code", getattr(exc, "status_code", None)),
            ("type", _field(details, "type")),
            ("message", _field(details, "message")),
            ("request_id", getattr(exc, "request_id", _field(body, "request_id"))),
        ):
            if value is not None:
                metadata[key] = _scalar(value)
        if isinstance(exc, TypeError) and "message" not in metadata:
            # TypeError text can include serialized requests or credentials.
            # Recognize only Python's fixed argument-binding diagnostic, using
            # known SDK methods and our own request/client argument names.
            for argument in (
                "model",
                "max_tokens",
                "system",
                "messages",
                "temperature",
                "thinking",
                "output_config",
                "extra_body",
                "api_key",
                "timeout",
                "max_retries",
            ):
                if str(exc) in (
                    f"{method}() got an unexpected keyword argument '{argument}'"
                    for method in ("Messages.create", "Anthropic.__init__")
                ):
                    metadata["message"] = (
                        f"SDK does not accept request keyword '{argument}'"
                    )
                    break
        input_tokens, output_tokens, usage = _usage(
            getattr(exc, "usage", _field(body, "usage"))
        )
        message = f"Anthropic Messages request failed: {type(exc).__name__}"
        if sdk_version is not None:
            message += f" (anthropic SDK {sdk_version})"
        if metadata.get("status_code") is not None:
            message += f" (status={metadata['status_code']})"
        if isinstance(metadata.get("message"), str):
            message += f": {metadata['message']}"
        return StructuredAPIError(
            message,
            raw_response={
                "requested_model": self.model_name,
                "sdk_version": sdk_version,
                "provider_error": metadata,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "usage": usage,
            },
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
