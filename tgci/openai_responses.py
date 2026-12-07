"""Small, injectable wrapper around OpenAI Responses structured parsing."""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, JsonValue, ValidationError

from tgci.config import OpenAIResponsesRoleConfig
from tgci.structured_api import StructuredAPIError, StructuredParsedResponse


class OpenAIResponsesError(StructuredAPIError):
    """Responses API failure with safe usage and response metadata."""


@dataclass(frozen=True)
class OpenAIParsedResponse[OutputT: BaseModel](StructuredParsedResponse[OutputT]):
    """One validated structured result and auditable, secret-free metadata."""


class OpenAIResponsesRuntime:
    """Lazy OpenAI SDK client using the Responses API and Pydantic parsing."""

    def __init__(
        self,
        *,
        model_name: str,
        credential_env: str,
        settings: OpenAIResponsesRoleConfig,
        client: Any | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("OpenAI model name must be nonempty")
        if not credential_env.strip():
            raise ValueError("OpenAI credential environment name must be nonempty")
        if settings.max_retries != 0:
            raise ValueError("OpenAI experiment retries must remain disabled")
        self._model_name = model_name
        self._credential_env = credential_env
        self._settings = settings
        self._client_instance = client

    @property
    def provider(self) -> str:
        return "openai"

    @property
    def model_name(self) -> str:
        return self._model_name

    def parse[OutputT: BaseModel](
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        output_type: type[OutputT],
    ) -> OpenAIParsedResponse[OutputT]:
        request: dict[str, Any] = {
            "model": self._model_name,
            "input": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "text_format": output_type,
            "max_output_tokens": self._settings.max_output_tokens,
            "store": False,
        }
        if self._settings.reasoning_effort is not None:
            request["reasoning"] = {
                "effort": self._settings.reasoning_effort,
            }

        try:
            response = self._client.responses.parse(**request)
        except OpenAIResponsesError:
            raise
        except Exception as exc:
            raise self._provider_error(exc) from exc

        usage = getattr(response, "usage", None)
        input_tokens = self._usage_value(usage, "input_tokens")
        output_tokens = self._usage_value(usage, "output_tokens")
        raw_response: dict[str, JsonValue] = {
            "response_id": self._safe_scalar(getattr(response, "id", None)),
            "status": self._safe_scalar(getattr(response, "status", None)),
            "resolved_model": self._safe_scalar(getattr(response, "model", None)),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "schema_constrained": True,
            "store": False,
        }
        parsed = getattr(response, "output_parsed", None)
        if parsed is None:
            raise OpenAIResponsesError(
                "OpenAI Responses result did not contain parsed output",
                raw_response=raw_response,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
        try:
            output = output_type.model_validate(parsed)
        except ValidationError as exc:
            raise OpenAIResponsesError(
                "OpenAI Responses parsed output does not match the required schema",
                raw_response=raw_response,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            ) from exc
        raw_response["output_parsed"] = output.model_dump(mode="json")
        return OpenAIParsedResponse(
            output=output,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            raw_response=raw_response,
        )

    @property
    def _client(self) -> Any:
        if self._client_instance is not None:
            return self._client_instance
        api_key = os.environ.get(self._credential_env)
        if api_key is None or not api_key.strip():
            raise OpenAIResponsesError(
                f"OpenAI API credential is missing: {self._credential_env}"
            )
        if importlib.util.find_spec("openai") is None:
            raise OpenAIResponsesError(
                "OpenAI API inference requires the 'openai' optional dependency; "
                "install the project with the 'openai' extra"
            )
        from openai import OpenAI

        self._client_instance = OpenAI(
            api_key=api_key,
            timeout=self._settings.timeout_seconds,
            max_retries=self._settings.max_retries,
        )
        return self._client_instance

    @classmethod
    def _provider_error(cls, exc: Exception) -> OpenAIResponsesError:
        """Retain safe provider diagnostics without headers or credentials."""

        details: dict[str, JsonValue] = {"error_type": type(exc).__name__}
        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int):
            details["status_code"] = status_code

        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            nested = body.get("error")
            error_body = nested if isinstance(nested, dict) else body
            for field in ("code", "param", "type", "message"):
                value = cls._safe_scalar(error_body.get(field))
                if value is not None:
                    details[field] = value[:1000]

        provider_message = details.get("message")
        if not isinstance(provider_message, str):
            provider_message = (str(exc).strip() or "provider rejected request")[:1000]
            details["message"] = provider_message

        labels: list[str] = []
        if isinstance(status_code, int):
            labels.append(f"status={status_code}")
        code = details.get("code")
        if isinstance(code, str):
            labels.append(f"code={code}")
        parameter = details.get("param")
        if isinstance(parameter, str):
            labels.append(f"param={parameter}")
        context = " (" + ", ".join(labels) + ")" if labels else ""
        return OpenAIResponsesError(
            f"OpenAI Responses request failed: {type(exc).__name__}{context}: "
            f"{provider_message}",
            raw_response={"provider_error": details},
        )

    @staticmethod
    def _usage_value(usage: Any, name: str) -> int:
        if usage is None:
            return 0
        if isinstance(usage, dict):
            value = usage.get(name, 0)
        else:
            value = getattr(usage, name, 0)
        return int(value or 0)

    @staticmethod
    def _safe_scalar(value: Any) -> str | None:
        if value is None:
            return None
        return str(value)
