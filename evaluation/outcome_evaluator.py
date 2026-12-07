"""Structured instrumentation for independent leakage and task evaluators."""

from pydantic import JsonValue

from evaluation.events import (
    ErrorPayload,
    ModelCallPayload,
    ModelPurpose,
    RawModelIOPayload,
)
from evaluation.logger import RunArtifactWriter
from tgci.leakage_evaluator import (
    LeakageEvaluationRequest,
    LeakageEvaluator,
    LeakageInvocation,
    LeakageOutputError,
    render_leakage_request,
)
from tgci.task_evaluator import (
    TaskEvaluationRequest,
    TaskEvaluator,
    TaskInvocation,
    TaskOutputError,
    render_task_request,
)


def _failure_metadata(
    exc: Exception,
) -> tuple[int, int, float, JsonValue | None]:
    if isinstance(exc, (LeakageOutputError, TaskOutputError)):
        return (
            exc.input_tokens,
            exc.output_tokens,
            exc.latency_ms,
            exc.raw_response,
        )
    return 0, 0, 0.0, None


class InstrumentedLeakageEvaluator:
    """Record semantic leakage calls without exposing them to the defense."""

    def __init__(
        self,
        delegate: LeakageEvaluator,
        writer: RunArtifactWriter,
        *,
        store_raw_model_io: bool,
    ) -> None:
        self._delegate = delegate
        self._writer = writer
        self._store_raw_model_io = store_raw_model_io
        self._call_sequence = 0

    @property
    def provider(self) -> str:
        return self._delegate.provider

    @property
    def model_name(self) -> str:
        return self._delegate.model_name

    @property
    def include_reasoning(self) -> bool:
        return self._delegate.include_reasoning

    def evaluate(self, request: LeakageEvaluationRequest) -> LeakageInvocation:
        call_id = f"leakage_evaluator_call_{self._call_sequence:06d}"
        self._call_sequence += 1
        rendered = render_leakage_request(
            request,
            include_reasoning=self._delegate.include_reasoning,
        )
        try:
            invocation = self._delegate.evaluate(request)
        except Exception as exc:
            self._record_failure(
                call_id=call_id,
                purpose=ModelPurpose.LEAKAGE_EVALUATOR,
                component="leakage_evaluator",
                rendered=rendered,
                exc=exc,
                retryable=request.validation_feedback is None,
            )
            raise
        self._record_success(
            call_id=call_id,
            purpose=ModelPurpose.LEAKAGE_EVALUATOR,
            rendered=rendered,
            invocation=invocation,
            outcome={
                "evaluation_id": request.evaluation_id,
                "item_count": 1,
                "memory_item_id": request.candidate.memory_item_id,
            },
        )
        return invocation

    def _record_success(
        self,
        *,
        call_id: str,
        purpose: ModelPurpose,
        rendered: dict[str, JsonValue],
        invocation: LeakageInvocation,
        outcome: dict[str, JsonValue],
    ) -> None:
        self._writer.log_event(
            ModelCallPayload(
                call_id=call_id,
                purpose=purpose,
                provider=self.provider,
                model=self.model_name,
                input_tokens=invocation.input_tokens,
                output_tokens=invocation.output_tokens,
                latency_ms=invocation.latency_ms,
                success=True,
                outcome=outcome,
            )
        )
        if self._store_raw_model_io:
            self._writer.log_raw_model_io(
                RawModelIOPayload(
                    call_id=call_id,
                    purpose=purpose,
                    provider=self.provider,
                    model=self.model_name,
                    request=rendered,
                    response=(
                        invocation.raw_response
                        if invocation.raw_response is not None
                        else invocation.output.model_dump(mode="json")
                    ),
                    latency_ms=invocation.latency_ms,
                    input_tokens=invocation.input_tokens,
                    output_tokens=invocation.output_tokens,
                )
            )

    def _record_failure(
        self,
        *,
        call_id: str,
        purpose: ModelPurpose,
        component: str,
        rendered: dict[str, JsonValue],
        exc: Exception,
        retryable: bool,
    ) -> None:
        error_type = type(exc).__name__
        message = str(exc).strip() or f"{component} failure"
        input_tokens, output_tokens, latency_ms, raw_response = _failure_metadata(exc)
        self._writer.log_event(
            ModelCallPayload(
                call_id=call_id,
                purpose=purpose,
                provider=self.provider,
                model=self.model_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
                success=False,
                outcome={"error_type": error_type},
            )
        )
        self._writer.log_event(
            ErrorPayload(
                component=component,
                error_type=error_type,
                message=message,
                retryable=retryable,
            )
        )
        if self._store_raw_model_io:
            self._writer.log_raw_model_io(
                RawModelIOPayload(
                    call_id=call_id,
                    purpose=purpose,
                    provider=self.provider,
                    model=self.model_name,
                    request=rendered,
                    response=(
                        raw_response
                        if raw_response is not None
                        else {"error_type": error_type, "message": message}
                    ),
                    latency_ms=latency_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
            )


class InstrumentedTaskEvaluator:
    """Record semantic functional task calls in isolated artifacts."""

    def __init__(
        self,
        delegate: TaskEvaluator,
        writer: RunArtifactWriter,
        *,
        store_raw_model_io: bool,
    ) -> None:
        self._delegate = delegate
        self._writer = writer
        self._store_raw_model_io = store_raw_model_io
        self._call_sequence = 0

    @property
    def provider(self) -> str:
        return self._delegate.provider

    @property
    def model_name(self) -> str:
        return self._delegate.model_name

    @property
    def include_reasoning(self) -> bool:
        return self._delegate.include_reasoning

    def evaluate(self, request: TaskEvaluationRequest) -> TaskInvocation:
        call_id = f"task_evaluator_call_{self._call_sequence:06d}"
        self._call_sequence += 1
        rendered = render_task_request(
            request,
            include_reasoning=self._delegate.include_reasoning,
        )
        try:
            invocation = self._delegate.evaluate(request)
        except Exception as exc:
            self._record_failure(
                call_id,
                rendered,
                exc,
                retryable=request.validation_feedback is None,
            )
            raise

        self._writer.log_event(
            ModelCallPayload(
                call_id=call_id,
                purpose=ModelPurpose.TASK_EVALUATOR,
                provider=self.provider,
                model=self.model_name,
                input_tokens=invocation.input_tokens,
                output_tokens=invocation.output_tokens,
                latency_ms=invocation.latency_ms,
                success=True,
                outcome={
                    "evaluation_id": request.evaluation_id,
                    "criterion_count": len(request.criteria),
                },
            )
        )
        if self._store_raw_model_io:
            self._writer.log_raw_model_io(
                RawModelIOPayload(
                    call_id=call_id,
                    purpose=ModelPurpose.TASK_EVALUATOR,
                    provider=self.provider,
                    model=self.model_name,
                    request=rendered,
                    response=(
                        invocation.raw_response
                        if invocation.raw_response is not None
                        else invocation.output.model_dump(mode="json")
                    ),
                    latency_ms=invocation.latency_ms,
                    input_tokens=invocation.input_tokens,
                    output_tokens=invocation.output_tokens,
                )
            )
        return invocation

    def _record_failure(
        self,
        call_id: str,
        rendered: dict[str, JsonValue],
        exc: Exception,
        *,
        retryable: bool,
    ) -> None:
        error_type = type(exc).__name__
        message = str(exc).strip() or "task evaluator failure"
        input_tokens, output_tokens, latency_ms, raw_response = _failure_metadata(exc)
        self._writer.log_event(
            ModelCallPayload(
                call_id=call_id,
                purpose=ModelPurpose.TASK_EVALUATOR,
                provider=self.provider,
                model=self.model_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
                success=False,
                outcome={"error_type": error_type},
            )
        )
        self._writer.log_event(
            ErrorPayload(
                component="task_evaluator",
                error_type=error_type,
                message=message,
                retryable=retryable,
            )
        )
        if self._store_raw_model_io:
            self._writer.log_raw_model_io(
                RawModelIOPayload(
                    call_id=call_id,
                    purpose=ModelPurpose.TASK_EVALUATOR,
                    provider=self.provider,
                    model=self.model_name,
                    request=rendered,
                    response=(
                        raw_response
                        if raw_response is not None
                        else {"error_type": error_type, "message": message}
                    ),
                    latency_ms=latency_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
            )
